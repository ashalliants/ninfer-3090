// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// NemoChonk's DSA mixer (tools/nemochonk/reference.py, class DSA): DeepSeek-style sparse attention, MQA with NoPE
// (16 query heads of 256 sharing one KV head of 256, no positional encoding), whose keys are chosen per query by a
// lightning indexer (4 heads of 128, top 2048).
//
// Batched: a call processes T columns (tokens). Column t belongs to lane slot col_slot[t] and sits at absolute
// position col_pos[t] of that lane's sequence; it sees keys 0 .. col_pos[t] of its slot (its own key included:
// dsa_store runs before dsa_select). Columns of one call may mix slots (B decode rows of different lanes, each
// with its own length, and/or a prefill row). col_slot and col_pos are I32 [T] device tensors (contiguous).
//
// CUDA graphs: grid sizes, workspace layouts and launch counts depend only on host values (T, top_k, max_keys,
// the cache capacity and slot count, the workspace size), never on the contents of col_slot / col_pos, so one
// captured graph replays correctly as positions grow. Blocks for keys beyond a column's col_pos exit early.
//
// A layer runs, after its projections:
//   dsa_store      codes the T new tokens' k, v and indexer key into (col_slot[t], col_pos[t]) of the DsaCache;
//   dsa_select     scores every visible key for each column and keeps the top_k (indices + counts);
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
 * One DSA layer's KV and indexer-key store for `slots` lanes of `capacity` tokens each. Position p of slot l is
 * column (p, l) (ne[0] fastest, as every activation; slot is the last dimension). Two codings, chosen by dtype:
 *
 *   FP8 (kv_fp8; the model's DSA layers): k, v are FP8_E4M3FN [256, capacity, slots]; k_scale, v_scale FP32
 *   [2, capacity, slots] hold one scale per 128 values (k_scale[b, p, l] covers k[128 b .. 128 b + 127, p, l]). The
 *   stored value is e4m3(code) * scale, exactly the reference's block_fake_quant(x, 128): scale = 2^ceil(log2(amax
 *   / 448)) with amax the block's largest |x| (amax = 0 gives 2^-127), code = e4m3fn(x / scale) rounded to
 *   nearest, ties to even, saturating at +-448.
 *   BF16 (the MTP layer, fp8_kv_cache off): k, v are BF16 [256, capacity, slots], stored as given; k_scale and
 *   v_scale are unused (may be empty).
 *
 *   index_k is FP8_E4M3FN [128, capacity, slots] with index_scale FP32 [capacity, slots] (one scale per token, the
 *   same coding with amax floored at FP32(1e-10)), or BF16 [128, capacity, slots] stored as given (index_scale
 *   unused).
 *
 * Bytes per token: FP8 KV 512 + 16, BF16 KV 1024; FP8 indexer 128 + 4, BF16 indexer 256. All tensors contiguous
 * device memory; nothing needs initialising (positions are written by dsa_store before they are read, and a new
 * sequence in a slot simply overwrites from position 0). capacity * slots < 2^31.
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
 * Codes T new tokens into the cache (as DsaCache describes), column t at position col_pos[t] of slot col_slot[t]:
 *
 *   k, v     BF16 [256, T]  the Wk / Wv projections (one KV head)
 *   index_k  BF16 [128, T]  the indexer key, LayerNorm(Wk_idx x; k_norm) already applied (eps 1e-6, with bias)
 *   col_slot, col_pos  I32 [T] device
 *
 * Each input may have a padded token stride (nb[1] >= its row bytes, even) but contiguous values (nb[0] = 2).
 * Columns must name distinct (slot, position) pairs with 0 <= slot < slots and 0 <= position < capacity; a column
 * outside the cache is skipped (nothing written; the contents are not checked on the host). T = 0 does nothing.
 * The coding is exact (bit-identical to the reference's FP8 rounding for BF16 inputs); other positions are
 * untouched. No workspace. One launch.
 */
void dsa_store(const Tensor& k, const Tensor& v, const Tensor& index_k, const Tensor& col_slot, const Tensor& col_pos,
               DsaCache& cache, cudaStream_t stream);

/**
 * dsa_select's workspace for scoring `rows` columns at once with max_keys keys per column. dsa_select works through
 * its T columns in groups as large as its workspace allows: dsa_select_workspace_bytes(T, max_keys) does them all
 * in one group, dsa_select_workspace_bytes(1, max_keys) is the minimum. About rows * max_keys * 4 bytes.
 */
std::size_t dsa_select_workspace_bytes(std::int32_t rows, std::int32_t max_keys);

/**
 * The lightning indexer's top-k for T columns whose keys are already in `cache` (dsa_store ran first):
 *
 *   qi      BF16 [128, 4, T]  Wq_b(LayerNorm(x; q_input_norm)), contiguous
 *   wi      BF16 [4, T]       weights_proj x (unscaled), padded token stride allowed (nb[1] >= 8, even)
 *   col_slot, col_pos  I32 [T] device: column t sees keys 0 .. col_pos[t] of slot col_slot[t]
 *   max_keys  host upper bound of every col_pos[t] + 1, at most the capacity (pass the capacity in a CUDA graph
 *             whose positions grow between replays). Grids and the workspace layout are sized from it.
 *   indices I32 [top_k, T]    out: column t's selected positions in column t, ascending, then -1 padding
 *   counts  I32 [T]           out: min(col_pos[t] + 1, top_k)
 *
 * When the cache's indexer is FP8, qi is coded per head exactly like the keys (one power-of-two scale per 128
 * values, amax floored at FP32(1e-10)), as the reference's block_fake_quant(qi, 128, 1e-10). Then, with n_t =
 * col_pos[t] + 1 and ki the keys of slot col_slot[t],
 *
 *   score(t, s) = sum_h wi[h, t] / sqrt(512) * relu(qi[h, t] . ki[s])     for s = 0 .. n_t - 1
 *
 * in FP32 (dot products of the codes, times the two scales; the order of the FP32 additions is unspecified: with
 * many columns the products may be summed by tensor cores, which hold every product of two E4M3 or BF16 values
 * exactly). Column t keeps all its visible keys when n_t <= top_k, otherwise the top_k largest scores, selected
 * exactly with respect to the scores as computed. Ties: equal scores keep the lower position first (a total order
 * on (score desc, position asc); -0 equals +0). torch.topk, which the reference calls, may break an exact tie
 * differently, and FP32 rounding can reorder scores that agree to ~1e-6 relative. The order of selected positions
 * does not matter to attention; this op writes them in ascending position order, deterministically.
 *
 * 1 <= top_k <= kDsaMaxTopK; 1 <= max_keys <= capacity. Column positions beyond max_keys - 1 are clamped to it.
 * `workspace` is U8 device memory of at least dsa_select_workspace_bytes(1, max_keys) bytes, 256-byte aligned; its
 * contents are scratch. Keys are read once per group for every run of consecutive columns of the same slot (a
 * prefill row's queries share each key read). Five launches per group of columns.
 *
 * column_order: every column's scores have the bits a call of that column alone gives (the tensor cores are not used).
 */
void dsa_select(const Tensor& qi, const Tensor& wi, const DsaCache& cache, const Tensor& col_slot,
                const Tensor& col_pos, std::int32_t top_k, std::int32_t max_keys, Tensor& workspace, Tensor& indices,
                Tensor& counts, cudaStream_t stream, bool column_order = false);

/** dsa_attention's workspace for T columns with top_k = indices.ne[0] (0 when no split is used); column_order as the call's. */
std::size_t dsa_attention_workspace_bytes(std::int32_t T, std::int32_t top_k, bool column_order = false);

/**
 * Sparse MQA over the selected keys, for each column t and head h (K, V of slot col_slot[t]):
 *
 *   o[h, t] = sum_{j < counts[t]} p_j v[indices[j, t]],   p = softmax_j(q[h, t] . k[indices[j, t]] / 16)
 *
 *   q        BF16 [256, 16, T]  contiguous
 *   col_slot I32 [T] device
 *   indices  I32 [top_k, T], counts I32 [T]: dsa_select's output (any order, distinct positions < cache capacity
 *            that dsa_store has written; counts[t] <= top_k)
 *   out      BF16 [256 * 16, T] contiguous: out[256 h + d, t]
 *
 * K and V are read dequantized (exact) from the cache; logits, softmax (expf) and the weighted sum are FP32, the
 * result rounded to BF16. counts[t] = 0 gives zeros. `workspace` is U8 of at least
 * dsa_attention_workspace_bytes(T, top_k) bytes (256-byte aligned): small T splits the keys over several blocks and
 * combines them. 1 <= top_k <= kDsaMaxTopK.
 *
 * How many keys a block sums depends on T, so a column's last bits depend on how many columns run with it. With
 * column_order every column is summed as a call of that column alone sums it, whatever T is: decode and verify calls
 * use it, so that a token's logits do not depend on the lanes or drafts beside it.
 */
void dsa_attention(const Tensor& q, const DsaCache& cache, const Tensor& col_slot, const Tensor& indices,
                   const Tensor& counts, Tensor& workspace, Tensor& out, cudaStream_t stream, bool column_order = false);

} // namespace ninfer::ops::nemochonk
