#pragma once

// Muse Glimmer 1.5's elementwise and row ops (docs/maintainer/glimmer-model.md): the weightless RMS
// normalization of its embedding and query/key heads, the sandwich post-norms that join the residual,
// and the final logit softcap.

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Weightless RMS normalization over the fastest dimension D = ne[0], for each row r:
 *
 *   ideal[d,r] = x[d,r] / sqrt((1/D) * sum_d x[d,r]^2 + eps).
 *
 * x and out are same-shaped BF16 tensors with contiguous rows (a padded row stride is allowed for x and out
 * alike: rows are ne[0] values apart by stride nb[1]); out may be x itself (in place) but must not partially
 * overlap it. D is even and at most 16384, rows and strides 4-byte aligned, and eps positive and finite. The sum of squares accumulates in FP32; the
 * BF16 result is the round-to-nearest of the FP32 product. No workspace or state.
 */
void rms_normalize(const Tensor& x, float eps, Tensor& out, cudaStream_t stream);

/**
 * The sandwich post-norm joining the residual stream, for each row r of D = ne[0] values:
 *
 *   n[d,r]     = BF16(y[d,r] / sqrt((1/D) * sum_d y[d,r]^2 + eps) * (1 + weight[d]))
 *   x[d,r]     = BF16(x[d,r] + n[d,r]).
 *
 * The normed value is rounded to BF16 before the add, as transformers' centred RMSNorm returns BF16 and the
 * residual add is a BF16 add. y and x are same-shaped contiguous BF16 [D, rows] tensors that do not overlap;
 * weight is contiguous BF16 [D]. D is even and at most 16384 and every tensor 4-byte aligned. x is updated in
 * place; y is unchanged.
 */
void rmsnorm_residual_add(const Tensor& y, const Tensor& weight, float eps, Tensor& x, cudaStream_t stream);

/**
 * rmsnorm_residual_add, then the next sublayer's centred pre-norm of the updated residual, in one pass:
 *
 *   x[d,r]   = rmsnorm_residual_add's update (post_weight, post_eps)
 *   out[d,r] = BF16(x[d,r] * inv_r * (1 + pre_weight[d])),  inv_r = rsqrt((1/D) * sum_d x[d,r]^2 + pre_eps)
 *
 * where the second norm reads the updated BF16 x. Its sum of squares is taken in FP32 in the order of rmsnorm's
 * 256-thread row route (each thread's pairs d/2 = t + 256 k in order, then the block), which is the route
 * rmsnorm takes at Glimmer's D = 6656: there the result is bit-identical to rmsnorm_residual_add followed by
 * rmsnorm(x, pre_weight, pre_eps, unit_offset = true, out). y, x and out are same-shaped contiguous BF16
 * [D, rows] tensors that do not overlap; both weights are contiguous BF16 [D]. D is even and at most 16384 and
 * every tensor 4-byte aligned. x is updated in place; y is unchanged. No workspace or state.
 */
void rmsnorm_residual_add_rmsnorm(const Tensor& y, const Tensor& post_weight, float post_eps, Tensor& x,
                                  const Tensor& pre_weight, float pre_eps, Tensor& out, cudaStream_t stream);

/**
 * The attention heads' weightless RMS normalization and, when `positions` is given, rotate-half RoPE over the
 * whole 128-wide head, for q [128, Hq, T] and k [128, Hk, T] (contiguous BF16) into qn and kn (same shapes, may
 * not alias the other input):
 *
 *   n[d]          = BF16(x[d] / sqrt((1/128) * sum_d x[d]^2 + eps))
 *   out[i]        = BF16(n[i] * cos(a_i) - n[i+64] * sin(a_i)),  out[i+64] = BF16(n[i+64] * cos(a_i) + n[i] * sin(a_i))
 *   a_i           = positions[t] * theta^(-2i/128)   for i in [0, 64)
 *
 * Without positions out = n (the same result as rms_normalize). positions is contiguous I32 [T]; theta positive
 * and finite. The norm is rms_normalize's and the angle the rope op's (FP32 powf and sincosf), so it equals
 * rms_normalize followed by ops::rope at head_dim 128, rotary_dim 128, one axis.
 */
void qk_rms_normalize_rope(const Tensor& q, const Tensor& k, const Tensor* positions, float theta, float eps,
                           Tensor& qn, Tensor& kn, cudaStream_t stream);

/**
 * In place, every element z of the logits: z = cap * tanh(z * multiplier / cap). logits is contiguous FP32
 * or BF16 (any shape); multiplier and cap are positive and finite. tanh runs in FP32 (tanhf); a BF16 result
 * is rounded to nearest. A row's order is unchanged (tanh is increasing), so its argmax is the same token.
 */
void logit_softcap(Tensor& logits, float multiplier, float cap, cudaStream_t stream);

} // namespace ninfer::ops
