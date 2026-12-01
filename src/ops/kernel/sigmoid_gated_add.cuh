#pragma once

// Implements: include/ninfer/ops/sigmoid_gated_add.h
// One block per column: the block reduces gate . x[:, t] in FP32, then scales and adds the column.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kSigmoidGatedAddThreads = 256;

__launch_bounds__(kSigmoidGatedAddThreads) __global__
    void sigmoid_gated_add_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate,
                                  const __nv_bfloat16* __restrict__ delta, __nv_bfloat16* __restrict__ residual,
                                  int k, int n) {
    __shared__ float partial[kSigmoidGatedAddThreads / 32];
    __shared__ float scale;
    const std::int64_t column = blockIdx.x;
    const __nv_bfloat16* xc   = x + column * k;
    float sum                 = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < k; i += kSigmoidGatedAddThreads) {
        sum = fmaf(__bfloat162float(gate[i]), __bfloat162float(xc[i]), sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xffffffffU, sum, offset); }
    const int warp = static_cast<int>(threadIdx.x) / 32;
    if ((threadIdx.x & 31U) == 0) { partial[warp] = sum; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < kSigmoidGatedAddThreads / 32; ++w) { total += partial[w]; }
        scale = 1.0f / (1.0f + expf(-total));
    }
    __syncthreads();
    const float s           = scale;
    const __nv_bfloat16* dc = delta + column * n;
    __nv_bfloat16* rc       = residual + column * n;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kSigmoidGatedAddThreads) {
        const float d = __bfloat162float(dc[i]);
        if (d != 0.0f) { rc[i] = __float2bfloat16_rn(fmaf(s, d, __bfloat162float(rc[i]))); }
    }
}

} // namespace ninfer::ops
