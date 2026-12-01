#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Per-column sigmoid-gated residual update:
 *
 *   g[t]        = sum_k gate[k] * x[k, t]
 *   ideal[n, t] = residual[n, t] + delta[n, t] / (1 + exp(-g[t])).
 *
 * The gate of a Qwen3.5 / 3.6 MoE shared expert (its output is sigmoid(gate . x) times the expert's
 * own output), applied to an update computed outside the fused sparse-MoE Op: the shared expert's
 * LoRA (models/qwen3_5/execution/lora.h).
 *
 * x is BF16 [K, T], delta and residual BF16 [N, T], all contiguous; gate is a contiguous BF16 [K]
 * (one row of a weight plane is accepted). K and N are positive; T may be zero. residual is
 * updated in place; x, gate and delta are read only and must not overlap residual. An element whose
 * delta is exactly zero is left bit for bit unchanged (a column no adapter selects).
 *
 * The oracle evaluates g and ideal in FP64 from the represented inputs; the updated BF16 residual
 * is compared directly with it, so its one output rounding belongs to the criterion. The order of
 * the dot product's accumulation is private. Columns are independent. No workspace.
 */
void sigmoid_gated_add(const Tensor& x, const Tensor& gate, const Tensor& delta, Tensor& residual,
                       cudaStream_t stream);

} // namespace ninfer::ops
