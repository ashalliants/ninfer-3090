#pragma once

#include "ops/kv_cache/hadamard_d256.cuh"

namespace ninfer::ops {

inline constexpr float kHadamardD128Scale = 0.08838834764831844f; // 128^-1/2

// The normalized Sylvester H128 of one row held by a full warp: lane l carries dimensions
// 4l..4l+3 in values (the k8i4 append's layout). H128 is its own inverse.
__device__ __forceinline__ void normalized_hadamard_d128_inplace(float (&values)[4], int lane) {
    hadamard_d32_columns_inplace(values, lane);
    const float a = __fadd_rn(values[0], values[1]), b = __fsub_rn(values[0], values[1]);
    const float c = __fadd_rn(values[2], values[3]), d = __fsub_rn(values[2], values[3]);
    values[0]     = __fmul_rn(__fadd_rn(a, c), kHadamardD128Scale);
    values[1]     = __fmul_rn(__fadd_rn(b, d), kHadamardD128Scale);
    values[2]     = __fmul_rn(__fsub_rn(a, c), kHadamardD128Scale);
    values[3]     = __fmul_rn(__fsub_rn(b, d), kHadamardD128Scale);
}

// The same normalized H128 for the rk4v4 append/lane layout: lane l carries dimensions
// l + 32*r (bits 0-4 in lane, bits 5-6 in r). The transform is its own inverse.
__device__ __forceinline__ void normalized_hadamard_d128_strided_inplace(float (&values)[4],
                                                                         int lane) {
    hadamard_d32_columns_inplace(values, lane);
    const float a0 = __fadd_rn(values[0], values[1]);
    const float b0 = __fsub_rn(values[0], values[1]);
    const float a1 = __fadd_rn(values[2], values[3]);
    const float b1 = __fsub_rn(values[2], values[3]);
    values[0]      = __fmul_rn(__fadd_rn(a0, a1), kHadamardD128Scale);
    values[1]      = __fmul_rn(__fadd_rn(b0, b1), kHadamardD128Scale);
    values[2]      = __fmul_rn(__fsub_rn(a0, a1), kHadamardD128Scale);
    values[3]      = __fmul_rn(__fsub_rn(b0, b1), kHadamardD128Scale);
}

// The same transform with one dimension per thread: threads 128r..128r+127 hold row r. Every
// thread of the block calls it; `shared` holds one float per thread and must be idle on entry.
__device__ __forceinline__ float normalized_hadamard_d128_threads(float value, float* shared) {
    const int tid = threadIdx.x, lane = tid & 31, warp = (tid >> 5) & 3, row = tid & ~127;
    float column[1] = {value};
    hadamard_d32_columns_inplace(column, lane);
    __syncthreads();
    shared[tid] = column[0];
    __syncthreads();
    const float x0 = shared[row + lane], x1 = shared[row + lane + 32];
    const float x2 = shared[row + lane + 64], x3 = shared[row + lane + 96];
    const float y0  = (warp & 1) == 0 ? __fadd_rn(x0, x1) : __fsub_rn(x0, x1);
    const float y1  = (warp & 1) == 0 ? __fadd_rn(x2, x3) : __fsub_rn(x2, x3);
    const float out = (warp & 2) == 0 ? __fadd_rn(y0, y1) : __fsub_rn(y0, y1);
    return __fmul_rn(out, kHadamardD128Scale);
}

} // namespace ninfer::ops
