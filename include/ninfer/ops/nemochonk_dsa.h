// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// NemoChonk's DSA mixer (tools/nemochonk/reference.py, class DSA): DeepSeek-style sparse attention, MQA with NoPE
// (16 query heads of 256 sharing one KV head of 256, no positional encoding), whose keys are chosen per query by a
// lightning indexer (4 heads of 128, top 2048). One sequence: query t of a call that starts at position `start`
// sees keys 0 .. start + t.
//
// A layer runs, after its projections:
//   dsa_store      codes the T new tokens' k, v and indexer key into the layer's DsaCache at start .. start+T-1;
//   dsa_select     scores every visible key for each query and keeps the top_k (indices + counts);
//   dsa_attention  softmax attention of the 16 heads over the selected keys.
// The indexer's LayerNorms (query input norm over D = 3072, key norm over 128, eps 1e-6, weight and bias BF16)
// are ops::layer_norm (include/ninfer/ops/layer_norm.h): BF16 in and out, FP32 statistics, the same math as the
// reference's layer_norm (biased variance). Its BF16 output is what dsa_store / the Wq_b projection read.

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::nemochonk {

inline constexpr int kDsaHeadDim     = 256;  // K = V = query head width
inline constexpr int kDsaHeads       = 16;   // query heads (one KV head)
inline constexpr int kDsaIndexDim    = 128;  // indexer head width
inline constexpr int kDsaIndexHeads  = 4;    // indexer query heads (one indexer key per token)
inline constexpr int kDsaQuantBlock  = 128;  // values per FP8 scale
inline constexpr int kDsaMaxTopK     = 4096; // the model uses 2048

/**
 * One DSA layer's KV and indexer-key store for one sequence, `capacity` tokens. Position p's values are column p
 * (ne[0] fastest, as every activation). Two codings, chosen by dtype:
 *
 *   FP8 (kv_fp8; the model's DSA layers): k, v are FP8_E4M3FN [256, capacity]; k_scale, v_scale FP32 [2, capacity]
 *   hold one scale per 128 values (k_scale[b, p] covers k[128 b .. 128 b + 127, p]). The stored value is
 *   e4m3(code) * scale, exactly the reference's block_fake_quant(x, 128): scale = 2^ceil(log2(amax / 448)) with
 *   amax the block's largest |x| (amax = 0 gives 2^-127), code = e4m3fn(x / scale) rounded to nearest, ties to
 *   even, saturating at +-448.
 *   BF16 (the MTP layer, fp8_kv_cache off): k, v are BF16 [256, capacity], stored as given; k_scale and v_scale are
 *   unused (may be empty).
 *
 *   index_k is FP8_E4M3FN [128, capacity] with index_scale FP32 [capacity] (one scale per token, the same coding
 *   with amax floored at FP32(1e-10)), or BF16 [128, capacity] stored as given (index_scale unused).
 *
 * Bytes per token: FP8 KV 512 + 16, BF16 KV 1024; FP8 indexer 128 + 4, BF16 indexer 256. All tensors contiguous
 * device memory; nothing needs initialising (positions are written by dsa_store before they are read).
 */
struct DsaCache {
    Tensor k;
    Tensor v;
    Tensor k_scale;
    Tensor v_scale;
    Tensor index_k;
    Tensor index_scale;
};

/**
 * Codes T new tokens into positions start .. start+T-1 of `cache` (as DsaCache describes):
 *
 *   k, v     BF16 [256, T]  the Wk / Wv projections (one KV head)
 *   index_k  BF16 [128, T]  the indexer key, LayerNorm(Wk_idx x; k_norm) already applied (eps 1e-6, with bias)
 *
 * Each input may have a padded token stride (nb[1] >= its row bytes, even) but contiguous values (nb[0] = 2).
 * 0 <= start and start + T <= capacity. T = 0 does nothing. The coding is exact (bit-identical to the reference's
 * FP8 rounding for BF16 inputs); other positions are untouched. No workspace.
 */
void dsa_store(const Tensor& k, const Tensor& v, const Tensor& index_k, std::int32_t start, DsaCache& cache,
               cudaStream_t stream);

/** dsa_select's workspace for selecting `rows` queries at once over up to `keys` (= start + T) keys. */
std::size_t dsa_select_workspace_bytes(std::int32_t rows, std::int32_t keys);

/**
 * The lightning indexer's top-k for T queries whose keys (positions 0 .. start+T-1) are already in `cache`:
 *
 *   qi      BF16 [128, 4, T]  Wq_b(LayerNorm(x; q_input_norm)), contiguous
 *   wi      BF16 [4, T]       weights_proj x (unscaled), padded token stride allowed (nb[1] >= 8, even)
 *   indices I32 [top_k, T]    out: query t's selected positions in column t, ascending, then -1 padding
 *   counts  I32 [T]           out: min(start + t + 1, top_k)
 *
 * When the cache's indexer is FP8, qi is coded per head exactly like the keys (one power-of-two scale per 128
 * values, amax floored at FP32(1e-10)), as the reference's block_fake_quant(qi, 128, 1e-10). Then
 *
 *   score(t, s) = sum_h wi[h, t] / sqrt(512) * relu(qi[h, t] . ki[s])     for s = 0 .. start + t
 *
 * in FP32 (dot products of the codes, times the two scales). Query t keeps all its visible keys when
 * start + t + 1 <= top_k, otherwise the top_k largest scores. Ties: equal scores keep the lower position first
 * (a total order on (score desc, position asc); -0 equals +0). torch.topk, which the reference calls, may break an
 * exact tie differently, and FP32 rounding can reorder scores that agree to ~1e-6 relative. The order of selected
 * positions does not matter to attention; this op writes them in ascending position order, deterministically.
 *
 * 1 <= top_k <= kDsaMaxTopK. `workspace` is U8 device memory of at least dsa_select_workspace_bytes(1, start + T)
 * bytes, 256-byte aligned; queries are processed in groups as large as it allows (dsa_select_workspace_bytes(T,
 * start + T) does them all at once). Its contents are scratch. Keys up to 2^31 - 1 positions are supported;
 * scoring reads the visible indexer keys once per group of 8 queries.
 */
void dsa_select(const Tensor& qi, const Tensor& wi, const DsaCache& cache, std::int32_t start, std::int32_t top_k,
                Tensor& workspace, Tensor& indices, Tensor& counts, cudaStream_t stream);

/** dsa_attention's workspace for T queries with top_k = indices.ne[0] (0 when no split is used). */
std::size_t dsa_attention_workspace_bytes(std::int32_t tokens, std::int32_t top_k);

/**
 * Sparse MQA over the selected keys, for each query t and head h:
 *
 *   o[h, t] = sum_{j < counts[t]} p_j v[indices[j, t]],   p = softmax_j(q[h, t] . k[indices[j, t]] / 16)
 *
 *   q        BF16 [256, 16, T]  contiguous
 *   indices  I32 [top_k, T], counts I32 [T]: dsa_select's output (any order, distinct positions < cache capacity
 *            that dsa_store has written; counts[t] <= top_k)
 *   out      BF16 [256 * 16, T] contiguous: out[256 h + d, t]
 *
 * K and V are read dequantized (exact) from the cache; logits, softmax (expf) and the weighted sum are FP32, the
 * result rounded to BF16. counts[t] = 0 gives zeros. `workspace` is U8 of at least
 * dsa_attention_workspace_bytes(T, top_k) bytes (256-byte aligned): small T splits the keys over several blocks and
 * combines them. 1 <= top_k <= kDsaMaxTopK.
 */
void dsa_attention(const Tensor& q, const DsaCache& cache, const Tensor& indices, const Tensor& counts,
                   Tensor& workspace, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::nemochonk
