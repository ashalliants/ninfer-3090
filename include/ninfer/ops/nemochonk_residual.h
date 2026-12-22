// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// Mistral 5 NemoChonk's wide residual (tools/nemochonk/reference.py: wide_read, wide_write, Model.hidden): the
// residual is S parallel FP32 streams (S = 3 in the model). Each sublayer reads a sigmoid-weighted mix of the
// streams through its own RMSNorm and writes its output back to every stream with a per-stream write gain and
// retention. The final readout before the LM head is the same read (wide_read with the readout logits and the
// final norm).
//
// Layout: streams is a contiguous FP32 [D, S, T] tensor (ne[0] = D, ne[1] = S, ne[2] = T): value d of stream s
// for token t sits at d + D * (s + S * t). Tokens are one sequence's T tokens in order.

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/** Largest D and S the wide-residual ops accept. */
inline constexpr int kNemochonkResidualMaxDim     = 16384;
inline constexpr int kNemochonkResidualMaxStreams = 16;

/**
 * Starts the wide residual from the token embeddings (wide_embedding = false): every stream is the embedding,
 *
 *   streams[d, s, t] = float(embedding[d, t])     for every s.
 *
 * embedding is contiguous BF16 [D, T]; streams contiguous FP32 [D, S, T] with the same D and T. 1 <= D <= 16384,
 * 1 <= S <= 16. The values are exact (BF16 widens to FP32 without rounding). No workspace or state.
 */
void nemochonk_wide_init(const Tensor& embedding, Tensor& streams, cudaStream_t stream);

/**
 * A read of the streams, for each token t:
 *
 *   mix[d]    = sum_{s=0..S-1} sigmoid(read_logit[s]) * streams[d, s, t]       (s in increasing order)
 *   out[d, t] = BF16( mix[d] * rsqrt((1/D) * sum_d mix[d]^2 + eps) * norm_weight[d] ).
 *
 * All arithmetic is FP32 (expf for the sigmoid, rsqrtf for the norm); the BF16 result is rounded to nearest.
 * streams is contiguous FP32 [D, S, T]; read_logit contiguous BF16 [S]; norm_weight contiguous BF16 [D]; out
 * contiguous BF16 [D, T] and must not overlap streams. 1 <= D <= 16384, 1 <= S <= 16, eps positive and finite.
 * streams is unchanged. One block per token; the mix is recomputed in the norm's second pass, bit for bit the
 * same as the first. No workspace or state.
 */
void nemochonk_wide_read(const Tensor& streams, const Tensor& read_logit, const Tensor& norm_weight, float eps,
                         Tensor& out, cudaStream_t stream);

/**
 * A write into the streams, in place, for every d, s, t:
 *
 *   retention_s       = 1 - max_forget * sigmoid(-retention_logit[s])      in (1 - max_forget, 1)
 *   write_s           = 2 * sigmoid(write_logit[s])                        in (0, 2)
 *   streams[d, s, t]  = retention_s * streams[d, s, t] + write_s * float(update[d, t]).
 *
 * FP32 arithmetic (expf sigmoids; the product-sum is two roundings, no FMA contraction is promised). streams is
 * contiguous FP32 [D, S, T]; update contiguous BF16 or FP32 [D, T] (same D and T) and must not overlap streams;
 * write_logit and retention_logit contiguous BF16 [S]. 1 <= D <= 16384, 1 <= S <= 16, max_forget finite in
 * [0, 1]. No workspace or state.
 */
void nemochonk_wide_write(Tensor& streams, const Tensor& update, const Tensor& write_logit,
                          const Tensor& retention_logit, float max_forget, cudaStream_t stream);

/**
 * Column copies chosen by device indices (so a captured graph may copy other columns on each replay; the MTP layer
 * gathers its inputs and keeps each slot's last hidden this way). For i in [0, n):
 *
 *   dst[:, dst_index ? dst_index[i] : i] = src_index[i] >= 0 ? a[:, src_index[i]] : b[:, -1 - src_index[i]].
 *
 * a, b and dst are contiguous BF16 [D, *] with one D; src_index (and dst_index when given) contiguous I32 [n],
 * n >= 1. An index outside its tensor's columns stops the kernel (trap). dst must not overlap a, b or the indices,
 * and no two i may name one dst column. Exact copies; no workspace or state.
 */
void nemochonk_copy_columns(const Tensor& a, const Tensor& b, const Tensor& src_index, const Tensor* dst_index, Tensor& dst,
                            cudaStream_t stream);

/**
 * How sure a draft head is of its picks: probability[t] = softmax(logits[:, t])[ids[t]] in FP32.
 *
 *   logits  FP32 [V, T] contiguous; ids I32 [T], each in [0, V) (outside: trap); probability FP32 [T] contiguous
 *
 * One block per column; no workspace or state. A column with a non-finite logit gives NaN or 0.
 */
void nemochonk_pick_probability(const Tensor& logits, const Tensor& ids, Tensor& probability, cudaStream_t stream);

} // namespace ninfer::ops
