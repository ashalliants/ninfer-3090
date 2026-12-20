#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_kernels.h"
#include "core/device.h"
#include <cuda_bf16.h>

namespace ninfer::ops::detail {
namespace {
// Hidden is 5120 or 6656: G = Hidden / 16 groups and Hidden / 4 coefficient rows.
template <int Hidden, int Capacity>
__global__ __launch_bounds__(Capacity * 16, 4) void dynamic_grouped_conv_prepare_reduce_kernel(
    const __nv_bfloat16* base, const float* partial, __nv_bfloat16* prepared, __nv_bfloat16* finish,
    int width, int batch_size, int splits) {
    constexpr int kGroups = Hidden / 16, kCoefficientRows = Hidden / 4;
    __shared__ float projected[4][Capacity];
    __shared__ float normalized[Capacity][16];
    const int tid = threadIdx.x, group = blockIdx.x, batch = blockIdx.y;
    const int tokens = width * batch_size;
    if (tid < 4 * Capacity && tid % Capacity < width) {
        const int coefficient = tid / Capacity, position = tid % Capacity,
                  row = coefficient * kGroups + group;
        float sum     = 0;
        for (int split = 0; split < splits; ++split)
            sum += partial[(static_cast<std::int64_t>(split) * tokens + batch * width + position) *
                               kCoefficientRows +
                           row];
        projected[coefficient][position] = sum;
    }
    const int position = tid / 16, channel = tid % 16, hidden = group * 16 + channel;
    const std::int64_t offset =
        static_cast<std::int64_t>(batch * width + position) * Hidden + hidden;
    if (position < width) { normalized[position][channel] = __bfloat162float(prepared[offset]); }
    __syncthreads();
    if (tid < 2 * Capacity && tid % Capacity < width) {
        const int tap = tid / Capacity, pos = tid % Capacity;
        finish[((batch * width + pos) * 2 + tap) * kGroups + group] =
            __float2bfloat16_rn(projected[2 + tap][pos]);
    }
    if (position < width) {
        float value = (__bfloat162float(base[hidden]) + projected[0][position]) *
                      normalized[position][channel];
        if (position > 0)
            value = fmaf(__bfloat162float(base[Hidden + hidden]) + projected[1][position],
                         normalized[position - 1][channel], value);
        prepared[offset] = __float2bfloat16_rn(value);
    }
}

template <int Hidden, int Capacity>
void launch(DynamicConvPrepareRoute route, const Tensor& base, const float* partial,
            Tensor& prepared, Tensor& finish, cudaStream_t stream) {
    const dim3 grid(Hidden / 16, prepared.ne[2]);
    dynamic_grouped_conv_prepare_reduce_kernel<Hidden, Capacity>
        <<<grid, Capacity * 16, 0, stream>>>(static_cast<const __nv_bfloat16*>(base.data), partial,
                                             static_cast<__nv_bfloat16*>(prepared.data),
                                             static_cast<__nv_bfloat16*>(finish.data),
                                             prepared.ne[1], prepared.ne[2], route.split_k);
    CUDA_CHECK(cudaGetLastError());
}

template <int Hidden>
void launch_width(DynamicConvPrepareRoute route, const Tensor& base, const float* partial,
                  Tensor& prepared, Tensor& finish, cudaStream_t stream) {
    // Capacity determines the CTA layout; width determines every public tensor address.
    if (prepared.ne[1] <= 8)
        launch<Hidden, 8>(route, base, partial, prepared, finish, stream);
    else
        launch<Hidden, 16>(route, base, partial, prepared, finish, stream);
}
} // namespace

void bf16_dynamic_grouped_conv_prepare_reduce_launch(DynamicConvPrepareRoute route,
                                                     const Tensor& base, const float* partial,
                                                     Tensor& prepared, Tensor& finish,
                                                     cudaStream_t stream) {
    if (prepared.ne[0] == 6656)
        launch_width<6656>(route, base, partial, prepared, finish, stream);
    else
        launch_width<5120>(route, base, partial, prepared, finish, stream);
}
} // namespace ninfer::ops::detail
