#include "ops/launcher/rmsnorm_pack_tail.h"

#include "core/device.h"
#include "ops/kernel/rmsnorm_pack_tail.cuh"

namespace ninfer::ops::detail {

namespace {

template <int Rows, int Threads>
void launch(const Tensor& input, const Tensor& weight, Tensor& output, cudaStream_t stream) {
    const dim3 grid(input.ne[1] - 1, input.ne[2]);
    rmsnorm_pack_tail_kernel<Rows, Threads>
        <<<grid, Threads, 0, stream>>>(static_cast<const __nv_bfloat162*>(input.data),
                                       static_cast<const __nv_bfloat162*>(weight.data),
                                       static_cast<__nv_bfloat162*>(output.data), input.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void rmsnorm_pack_tail_launch(const Tensor& input, const Tensor& weight, Tensor& output,
                              cudaStream_t stream) {
    // 2560 pairs split evenly over 512 threads; 6656's 3328 pairs (2^8 * 13) do not, so that
    // size takes 256 threads with 13 pairs each.
    if (input.ne[0] == 6656) return launch<6656, 256>(input, weight, output, stream);
    launch<5120, 512>(input, weight, output, stream);
}

} // namespace ninfer::ops::detail
