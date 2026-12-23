#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Ops: rotate_values, unrotate_output
 *
 * The two ends of a KV cache that stores centred values in a rotated basis. With H the order-256
 * Sylvester Walsh-Hadamard matrix scaled by 2^-4 (orthonormal, symmetric, its own inverse), for
 * every head h and column t of x [256, heads, T...]:
 *
 *   rotate_values:    x[:, h, t] = H (x[:, h, t] + bias[:, h])
 *   unrotate_output:  x[:, h, t] = H x[:, h, t] + bias[:, h]
 *
 * With bias = -mu on the values and +mu on the output, attention over the stored values gives the
 * attention over the raw ones: H is linear and the softmax weights of a query row sum to one.
 *
 * Numeric:
 *   x and bias are contiguous BF16, bias is [256 * heads]. The oracle is the definition in FP64
 *   from the represented inputs; the arithmetic is FP32 with one BF16 rounding of the result.
 *
 * Effects:
 *   Updates x in place; bias is preserved and must not overlap x. No workspace.
 */
void rotate_values(const Tensor& bias, Tensor& x, cudaStream_t stream);
void unrotate_output(const Tensor& bias, Tensor& x, cudaStream_t stream);

} // namespace ninfer::ops
