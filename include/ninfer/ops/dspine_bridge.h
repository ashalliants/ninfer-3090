#pragma once

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * DSpine code bridge (Tencent DSpine draft head for Qwen3.8-27B; arXiv 2609.36173).
 *
 * After every draft layer the bridge lets each block position read a gated message from the one
 * before it. These Ops are the pieces; the draft schedule alternates them with dense BF16
 * projections (dspine_linear). The arithmetic mirrors dspine_mlx/bridge.py rounding point by
 * rounding point (BF16 between steps, FP32 inside a step), so the draft head sees what Tencent
 * trained against. The draft only decides which tokens the target is asked to verify.
 *
 * Shapes: H=5120 hidden, C=1024 code, R=512 rank. A block of `width` columns per batch row holds
 * the anchor at position 0; column c belongs to batch row c/width and block position c%width. All
 * activations are contiguous BF16 [feature, columns] unless stated.
 */

/// out[N,T] = w[N,K] x[K,T], BF16 in and out, FP32 accumulation. K must be a multiple of 256, N a
/// multiple of 8, T in [1,128]. Reads the weight once per 16 or 32 columns; for the draft's block
/// widths (up to 8 x 16 columns) it is memory bound.
void dspine_linear(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream);

/// normalized[H,N] = bf16(f / (rms + eps)) with rms = sqrt(max(mean(f^2), FLT_MIN)), f = raw as
/// FP32; rms[N] FP32 is the per-column rms.
void dspine_read_normalize(const Tensor& raw, float eps, Tensor& normalized, Tensor& rms,
                           cudaStream_t stream);

/// codes[C,N]: a non-anchor column is bf16(sqrt(C) * p / (|p| + eps)) with p the projected column
/// (FP32), an anchor column (position 0 of batch row b) is bf16(sqrt(C) * codebook[anchors[b]]).
/// codebook is BF16 [C, vocab]; anchors is I32 [batch].
void dspine_code(const Tensor& projected, const Tensor& anchors, const Tensor& codebook,
                 std::int32_t width, float eps, Tensor& codes, cudaStream_t stream);

/// message[R,N]: zero in anchor columns; otherwise bf16(sigmoid(q[:,c] + s[:,c-1] + bias) *
/// v[:,c-1]) (FP32 inside). q, s, v are BF16 [R,N]; gate_bias is BF16 [R].
void dspine_message(const Tensor& q, const Tensor& s, const Tensor& v, const Tensor& gate_bias,
                    std::int32_t width, Tensor& message, cudaStream_t stream);

/// Applies one layer's write and the next layer's input norm.
///   out[:,c]    = bf16(f + rms[c] * delta[:,c])   non-anchor columns (anchor columns: raw)
///   normed[:,c] = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * next_norm) with x = out as FP32
/// `out` may alias `raw`. With pack_tail the normed columns exclude position 0 of every batch row
/// (normed is then [H, N - batch]); soft_scale[N] (FP32, optional) receives sqrt(mean(x^2) + eps).
void dspine_write(const Tensor& raw, const Tensor& rms, const Tensor& delta,
                  const Tensor& next_norm, std::int32_t width, float eps, bool pack_tail,
                  Tensor& out, Tensor& normed, Tensor* soft_scale, cudaStream_t stream);

/**
 * Serial proposal walk for one block per batch row (replaces candidate_selector_path).
 *
 * For mask position i in [1,K] with sender token j (the anchor for i=1, otherwise the token chosen
 * for i-1) and candidate k (candidate_ids[k,i-1,b]):
 *
 *   m_j       = bf16(sigmoid(q[:,c] + tsv[j][0:R] + bias) * tsv[j][R:2R])
 *   edge[k]   = unary[k,i-1,b] + (rms[c] / soft_scale[c]) * dot(tg[cand_k], m_j - message_soft[:,c])
 *
 * with c = b*width + i. tg and tsv are the BF16 [R,vocab] and [2R,vocab] tables built from the
 * target head and the codebook (tools/convert/dspine_tables.py). A row with temperature<=0 takes the
 * lowest-rank maximum; a positive-temperature row draws from softmax(edge/temperature) with the
 * counter key (seed, base_positions[b]+i-1, kSamplePurposeDFlash2Proposal). proposal_q FP32
 * [16,K,B] holds the exact distribution that was used; drafts I32 [K,B] the chosen global ids.
 */
void dspine_selector(const Tensor& candidate_ids, const Tensor& unary_scores, const Tensor& q,
                     const Tensor& message_soft, const Tensor& rms, const Tensor& soft_scale,
                     const Tensor& anchors, const Tensor& tg, const Tensor& tsv,
                     const Tensor& gate_bias, const Tensor& base_positions,
                     const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                     cudaStream_t stream);

} // namespace ninfer::ops
