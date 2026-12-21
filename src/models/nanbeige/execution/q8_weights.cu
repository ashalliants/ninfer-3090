// Written for NInfer-3090. See q8_weights.h.

#include "models/nanbeige/execution/q8_weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace ninfer::models::nanbeige {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;

// One warp per (row, 32-block): lane l reads element l, warp-reduces absmax, writes the block.
__global__ void quantize_q8_0_kernel(const __nv_bfloat16* __restrict__ src, std::int32_t blocks_per_row,
                                     std::int64_t total_blocks, unsigned char* __restrict__ dst) {
    const int lane  = threadIdx.x & 31;
    const int warp0 = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int stride = gridDim.x * kWarps;
    for (std::int64_t item = warp0; item < total_blocks; item += stride) {
        const std::int64_t row  = item / blocks_per_row;
        const std::int64_t blk  = item - row * blocks_per_row;
        const __nv_bfloat16* srow = src + row * (blocks_per_row * 32) + blk * 32;
        const float v = fabsf(__bfloat162float(srow[lane]));
        float mx = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        const float scale = mx > 0.f ? mx / 127.f : 0.f;
        unsigned char* d = dst + item * 34;
        if (lane == 0) *reinterpret_cast<__half*>(d) = __float2half(scale);
        const float inv = scale > 0.f ? 1.f / scale : 0.f;
        d[2 + lane] = static_cast<unsigned char>(static_cast<std::int8_t>(lrintf(__bfloat162float(srow[lane]) * inv)));
    }
}

} // namespace

void quantize_bf16_to_q8_0(const void* src_bf16, std::int32_t rows, std::int32_t k, void* dst, cudaStream_t stream) {
    const std::int32_t blocks_per_row = k / 32;
    const std::int64_t total_blocks   = static_cast<std::int64_t>(rows) * blocks_per_row;
    if (total_blocks == 0) { return; }
    const std::int64_t blocks = (total_blocks + kWarps - 1) / kWarps;
    const unsigned int grid = static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
    quantize_q8_0_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), blocks_per_row, total_blocks,
        static_cast<unsigned char*>(dst));
}

} // namespace ninfer::models::nanbeige
