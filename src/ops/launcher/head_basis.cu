#include "ninfer/ops/head_basis.h"

#include "core/device.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kDim = 256;

// Eight warps, two 16-row tiles each. A block transforms up to Columns vectors of one group.
// One launch serves several tensors: each block finds its tensor by its index.
struct Jobs {
    HeadBasisJob job[3];
    int vectors[3];
    int first_block[4];
};

template <int Columns>
__global__ void head_basis_kernel(const Jobs jobs, const int groups) {
    constexpr int Tiles = Columns / 8;
    __shared__ alignas(16) std::uint16_t stage[Columns][kDim];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    int which = 0;
    while (blockIdx.x >= static_cast<unsigned>(jobs.first_block[which + 1])) { ++which; }
    const auto* matrices = static_cast<const uint4*>(jobs.job[which].matrices);
    const float* offsets = jobs.job[which].offsets;
    auto* x              = static_cast<__nv_bfloat16*>(jobs.job[which].x);
    const int heads = jobs.job[which].heads, vectors = jobs.vectors[which];
    const int block = blockIdx.x - jobs.first_block[which];
    const int group = block % groups, first = (block / groups) * Columns, per = heads / groups;
    const auto column = [&](int i) {
        const int v = first + i;
        return static_cast<std::int64_t>((v / per) * heads + group * per + v % per) * kDim;
    };
    auto* words = reinterpret_cast<std::uint16_t*>(x);
    // 32 threads x 16 bytes cover one vector; the 8 warps share the columns.
    for (int i = warp; i < Columns; i += 8) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (first + i < vectors) { v = reinterpret_cast<const uint4*>(words + column(i))[lane]; }
        reinterpret_cast<uint4*>(stage[i])[lane] = v;
    }
    __syncthreads();
    float c[2][Tiles][4] = {};
    const uint4* a = matrices + static_cast<std::int64_t>(group) * (kDim * kDim / 8) + warp * 2 * 16 * 32 + lane;
    for (int step = 0; step < 16; ++step) {
        const uint4 a0 = a[step * 32], a1 = a[(16 + step) * 32];
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
            const auto* b  = reinterpret_cast<const unsigned*>(stage[n * 8 + g] + step * 16);
            const unsigned b0 = b[t], b1 = b[4 + t];
            mma_bf16(c[0][n][0], c[0][n][1], c[0][n][2], c[0][n][3], a0.x, a0.y, a0.z, a0.w, b0, b1);
            mma_bf16(c[1][n][0], c[1][n][1], c[1][n][2], c[1][n][3], a1.x, a1.y, a1.z, a1.w, b0, b1);
        }
    }
    __syncthreads();
    const float* bias = offsets + group * kDim;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row = warp * 32 + m * 16 + g;
        const float low = bias[row], high = bias[row + 8];
#pragma unroll
        for (int n = 0; n < Tiles; ++n) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto* out    = reinterpret_cast<__nv_bfloat16*>(stage[n * 8 + 2 * t + j]);
                out[row]     = __float2bfloat16(c[m][n][j] + low);
                out[row + 8] = __float2bfloat16(c[m][n][2 + j] + high);
            }
        }
    }
    __syncthreads();
    for (int i = warp; i < Columns; i += 8) {
        if (first + i < vectors) {
            reinterpret_cast<uint4*>(words + column(i))[lane] = reinterpret_cast<const uint4*>(stage[i])[lane];
        }
    }
}

} // namespace

void apply_head_basis(const HeadBasisJob* list, int count, int groups, cudaStream_t stream) {
    if (count < 1 || count > 3 || groups < 1) { throw std::invalid_argument("apply_head_basis: bad job list"); }
    Jobs jobs{};
    int most = 0;
    for (int i = 0; i < count; ++i) {
        if (list[i].heads % groups != 0) { throw std::invalid_argument("apply_head_basis: bad head count"); }
        jobs.job[i]     = list[i];
        jobs.vectors[i] = list[i].heads / groups * list[i].tokens;
        most            = jobs.vectors[i] > most ? jobs.vectors[i] : most;
    }
    const auto launch = [&]<int Columns>() {
        for (int i = 0; i < 3; ++i) {
            jobs.first_block[i + 1] = jobs.first_block[i] + (jobs.vectors[i] + Columns - 1) / Columns * groups;
        }
        if (jobs.first_block[3] != 0) {
            head_basis_kernel<Columns><<<jobs.first_block[3], 256, 0, stream>>>(jobs, groups);
        }
    };
    if (most <= 8) {
        launch.operator()<8>();
    } else if (most <= 128) {
        launch.operator()<16>();
    } else {
        launch.operator()<64>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
