// Implements: include/ninfer/ops/sigmoid_gated_add.h
#include "ops/launcher/sigmoid_gated_add.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/sigmoid_gated_add.cuh"

namespace ninfer::ops::detail {

void sigmoid_gated_add_launch(const Tensor& x, const Tensor& gate, const Tensor& delta, Tensor& residual,
                              cudaStream_t stream) {
    const int columns = x.ne[1];
    sigmoid_gated_add_kernel<<<columns, kSigmoidGatedAddThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(gate.data),
        static_cast<const __nv_bfloat16*>(delta.data), static_cast<__nv_bfloat16*>(residual.data), x.ne[0],
        delta.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
