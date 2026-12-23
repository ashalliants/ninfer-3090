#include "ninfer/ops/value_rotation.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kHeadDim = 256;
constexpr int kWarps   = 8;

// One warp per row; lane l holds dimensions l + 32r.
template <bool BiasFirst>
__global__ void rotate_rows_kernel(const __nv_bfloat16* __restrict__ bias,
                                   __nv_bfloat16* __restrict__ x, int heads, std::int64_t rows) {
    const std::int64_t row =
        static_cast<std::int64_t>(blockIdx.x) * kWarps + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows) { return; }
    x += row * kHeadDim;
    bias += (row % heads) * kHeadDim;
    float values[8], offset[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        offset[r] = __bfloat162float(bias[lane + 32 * r]);
        values[r] = __bfloat162float(x[lane + 32 * r]);
        if constexpr (BiasFirst) { values[r] += offset[r]; }
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if constexpr (!BiasFirst) { values[r] += offset[r]; }
        x[lane + 32 * r] = __float2bfloat16(values[r]);
    }
}

template <bool BiasFirst>
void launch(const char* op, const Tensor& bias, Tensor& x, cudaStream_t stream) {
    const auto refuse = [&](const char* why) {
        throw std::invalid_argument(std::string(op) + ": " + why);
    };
    if (bias.dtype != DType::BF16 || x.dtype != DType::BF16) { refuse("bias and x must be BF16"); }
    if (x.ne[0] != kHeadDim || x.ne[1] < 1 || bias.numel() != bias.ne[0] ||
        bias.ne[0] != static_cast<std::int64_t>(kHeadDim) * x.ne[1]) {
        refuse("x must be [256, heads, ...] and bias [256 * heads]");
    }
    if (!bias.is_contiguous() || !x.is_contiguous()) { refuse("bias and x must be contiguous"); }
    const std::int64_t rows = x.numel() / kHeadDim;
    if (rows == 0) { return; }
    if (bias.data == nullptr || x.data == nullptr) { refuse("bias and x need data"); }
    const std::int64_t blocks = div_up(rows, static_cast<std::int64_t>(kWarps));
    if (blocks > std::numeric_limits<int>::max()) { refuse("too many rows"); }
    rotate_rows_kernel<BiasFirst><<<static_cast<int>(blocks), kWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(bias.data), static_cast<__nv_bfloat16*>(x.data),
        x.ne[1], rows);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void rotate_values(const Tensor& bias, Tensor& x, cudaStream_t stream) {
    launch<true>("rotate_values", bias, x, stream);
}

void unrotate_output(const Tensor& bias, Tensor& x, cudaStream_t stream) {
    launch<false>("unrotate_output", bias, x, stream);
}

} // namespace ninfer::ops
