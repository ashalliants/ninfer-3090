#pragma once

// sm_70 tensor-core form of the T2G128 x int8 small-T GEMM, for the speculative-verify widths
// (t2_small_t_dp4a.cuh's cost grows with T: one dp4a per four weights and column; here
// mma.sync.m8n8k4 FP16 takes all eight columns of a tile for the same issue cost).
//
// Operands: the activation is A (row-major, M = 8 tokens), the weight is B (column-major, N = 8
// rows per quadpair), as in stream_hmma.cuh: lane position p = (lane & 3) + 4 * ((lane >> 4) & 1)
// of quadpair q supplies token p and weight row q * 8 + p of the warp's 32-row tile.
//
// Weight decode, exact and two instructions per FP16 pair: a code's two bits shifted to bits 15:14
// of a half and masked with 0xC000 give the binary16 patterns 0x0000 (00 -> 0), 0x4000 (01 -> +2)
// and 0xC000 (11 -> -2): twice the ternary value, exactly. (w << 2n) & 0xC000C000 takes codes
// 7 - n and 15 - n of a 16-code word, n = 0..7, so a word is four MMAs with k slots
// {7,15,6,14}, {5,13,4,12}, {3,11,2,10}, {1,9,0,8}.
//
// Activation: the s8 codes of the small-T quantiser (exact in FP16) in a plane the quantiser writes
// alongside them, laid out for those k slots: per 8-column tile, 16-k word and half (MMAs 0-1 /
// 2-3), 8 columns x 8 halves, so one 128-k step of a tile is 2 KB contiguous. Columns past T are
// zero, so they add nothing to the others. Each warp copies its step's 2 KB (1 KB at T <= 4) into
// its own shared-memory slice and reads the A fragments from there: fetched per MMA from global
// memory the fragments cost about 8 SM cycles per warp load in L1TEX and held the kernel near
// 260 GB/s; staged, 330-400 GB/s on the wide shapes, flat in T.
//
// Numerics: each 64-k group's products are small integers summed exactly in FP32 by the MMA
// (|sum| <= 64 * 2 * 127), then rescaled by (row scale of its 128-k group) x (column scale of its
// 64-k group) x 1/2 into the FP32 accumulator, group after group in k order inside a warp; a tile's
// KSplit warps (each taking every KSplit-th 128-k step) are summed in warp order through shared
// memory. A column's result therefore depends only on K and the shape's KSplit, never on T or on
// which columns share the launch: every verify width reproduces the same per-column bits.

#include "ops/linear/t2/t2_rowsplit_storage.cuh"
#include "ops/linear/t2/t2_small_t_i8.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kT2HmmaTileRows = 32;
inline constexpr int kT2HmmaStepK    = 128; // one row scale, 32 code bytes per row
inline constexpr int kT2HmmaColumns  = 8;

// Halves of the FP16 activation plane per 8-column tile.
__host__ __device__ constexpr std::int64_t t2_hmma_plane_tile_halves(std::int32_t k) {
    return static_cast<std::int64_t>(k) * kT2HmmaColumns;
}

// Position (in halves) of activation (column c of its tile, k) inside the tile's plane.
__host__ __device__ constexpr std::int64_t t2_hmma_plane_index(std::int32_t c, std::int32_t k) {
    const int w16  = k >> 4;
    const int j    = k & 15;
    const int n    = j < 8 ? 7 - j : 15 - j; // shift pair of the decode
    const int hi   = j < 8 ? 0 : 1;          // high half of the pair
    const int mma  = n >> 1;
    const int slot = (n & 1) * 2 + hi;
    const int hp   = mma >> 1;
    const int in   = (mma & 1) * 4 + slot;
    return ((static_cast<std::int64_t>(w16) * 2 + hp) * kT2HmmaColumns + c) * 8 + in;
}

__device__ __forceinline__ void t2_hmma_m8n8k4(float (&d)[8], unsigned a0, unsigned a1,
                                               unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}

// CTA = Tiles x KSplit warps: Tiles 32-row tiles, each with KSplit warps splitting its K.
template <int Tiles, int KSplit>
struct T2HmmaSchedule {
    static constexpr int kTiles   = Tiles;
    static constexpr int kKSplit  = KSplit;
    static constexpr int kWarps   = Tiles * KSplit;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kRows    = Tiles * kT2HmmaTileRows;
    static_assert(kWarps >= 1 && kWarps <= 16, "T2 HMMA CTA of 1..16 warps");
};

// One launch covers the 8-column tile `tile` of the plane: columns col0 = 8 * tile ..
// col0 + cols - 1 of the output.
template <class Schedule, class Epilogue>
__global__ __launch_bounds__(Schedule::kThreads) void t2_small_t_hmma_kernel(
    const __half* __restrict__ x_plane, const __half* __restrict__ x_scales,
    const __grid_constant__ T2I8Parents<Epilogue> parents, std::int32_t k, std::int32_t col0,
    std::int32_t cols) {
    constexpr int kKSplit = Schedule::kKSplit;
    __shared__ float partial[kKSplit > 1 ? Schedule::kWarps * 32 * 8 : 1];
    __shared__ uint4 stage[Schedule::kWarps][128];

    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int tile   = warp / kKSplit;
    const int split  = warp % kKSplit;
    const bool second = static_cast<int>(blockIdx.x) >= parents.first_blocks;
    const int block  = static_cast<int>(blockIdx.x) - (second ? parents.first_blocks : 0);
    const int row0   = (block * Schedule::kTiles + tile) * kT2HmmaTileRows;
    const std::uint8_t* __restrict__ codes  = parents.codes[second ? 1 : 0];
    const auto* __restrict__ w_scales =
        reinterpret_cast<const __half*>(parents.scales[second ? 1 : 0]);
    const Epilogue& epilogue = parents.epilogue[second ? 1 : 0];

    const int quad   = (lane >> 2) & 3;
    const int pos    = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int my_row = row0 + quad * 8 + pos;
    const bool odd   = (lane & 1) != 0;
    // Accumulator i holds token (i & 2) | t0 and quadpair row (i & 1) | r0 | 4 * (i >> 2).
    const int r0 = ((lane >> 1) & 1) << 1;
    const int t0 = (((lane >> 4) & 1) << 2) | (lane & 1);
    const auto owner = [&](int c) { return (c & 3) | ((c & 4) << 2) | (quad << 2); };
    const int src0   = owner(r0);
    const int src1   = owner(r0 + 1);
    const int src4   = owner(r0 + 4);
    const int src5   = owner(r0 + 5);

    const std::int64_t row_bytes  = k / T2RowSplitStorage::kCodesPerByte;
    const int scale_row           = k / T2RowSplitStorage::kGroupK;
    // The lane pair (lane, lane ^ 1) reads 32 contiguous bytes of each of its two rows, one 16-byte
    // half of each per lane, then swaps halves, so every load instruction reads whole sectors.
    const auto* even_codes =
        reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(my_row & ~1) * row_bytes);
    const auto* odd_codes =
        reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(my_row | 1) * row_bytes);
    const __half* my_scales = w_scales + static_cast<std::int64_t>(my_row) * scale_row;
    const auto* plane       = reinterpret_cast<const uint4*>(x_plane);
    const int ca            = col0 + t0;
    const int cb            = col0 + t0 + 2;
    const bool live_a       = t0 < cols;
    const bool live_b       = t0 + 2 < cols;

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i] = 0.0F; }

    const int steps = k / kT2HmmaStepK;
    int step        = split;
    uint4 from_even = make_uint4(0u, 0u, 0u, 0u);
    uint4 from_odd  = make_uint4(0u, 0u, 0u, 0u);
    __half pend_scale = __float2half(0.0F);
    uint4* my_stage = stage[warp];
    const bool narrow = cols <= 4;
    // lane l stages uint4 l + 32 j of the step's 2 KB; with T <= 4 only the entries of columns 0..3
    const bool st_live = !narrow || (lane & 4) == 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) my_stage[lane + 32 * j] = make_uint4(0u, 0u, 0u, 0u);
    uint4 pa[4];
    if (step < steps) {
#pragma unroll
        for (int j = 0; j < 4; ++j) pa[j] = st_live ? __ldg(plane + step * 128 + lane + 32 * j) : make_uint4(0u, 0u, 0u, 0u);
        from_even  = __ldg(even_codes + 2 * step + (odd ? 1 : 0));
        from_odd   = __ldg(odd_codes + 2 * step + (odd ? 1 : 0));
        pend_scale = my_scales[step];
    }
    for (; step < steps; step += kKSplit) {
        // This lane's row: 32 bytes = two 64-k groups of four words.
        uint4 lo;
        uint4 hi;
        {
            const uint4 send = odd ? from_even : from_odd;
            uint4 recv;
            recv.x = __shfl_xor_sync(0xffffffffu, send.x, 1);
            recv.y = __shfl_xor_sync(0xffffffffu, send.y, 1);
            recv.z = __shfl_xor_sync(0xffffffffu, send.z, 1);
            recv.w = __shfl_xor_sync(0xffffffffu, send.w, 1);
            lo     = odd ? recv : from_even;
            hi     = odd ? from_odd : recv;
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) if (st_live) my_stage[lane + 32 * j] = pa[j];
        __syncwarp();
        const float own = __half2float(pend_scale) * 0.5F;
        const int next  = step + kKSplit;
        if (next < steps) {
            from_even  = __ldg(even_codes + 2 * next + (odd ? 1 : 0));
            from_odd   = __ldg(odd_codes + 2 * next + (odd ? 1 : 0));
            pend_scale = my_scales[next];
#pragma unroll
            for (int j = 0; j < 4; ++j) pa[j] = st_live ? __ldg(plane + next * 128 + lane + 32 * j) : make_uint4(0u, 0u, 0u, 0u);
        }
        const float s0 = __shfl_sync(0xffffffffu, own, src0);
        const float s1 = __shfl_sync(0xffffffffu, own, src1);
        const float s4 = __shfl_sync(0xffffffffu, own, src4);
        const float s5 = __shfl_sync(0xffffffffu, own, src5);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int group = step * 2 + g; // 64-k group
            const std::uint32_t words[4] = {g == 0 ? lo.x : hi.x, g == 0 ? lo.y : hi.y,
                                            g == 0 ? lo.z : hi.z, g == 0 ? lo.w : hi.w};
            const float xa = live_a ? __half2float(x_scales[group * kT2I8MaxColumns + ca]) : 0.0F;
            const float xb = live_b ? __half2float(x_scales[group * kT2I8MaxColumns + cb]) : 0.0F;
            uint4 a[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int hp = 0; hp < 2; ++hp) {
                    a[w * 2 + hp] = my_stage[(((g * 4 + w) * 2 + hp) * kT2HmmaColumns + pos)];
                }
            }
            float d[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { d[i] = 0.0F; }
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const std::uint32_t word = words[w];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const unsigned b0 = (word << (4 * m)) & 0xC000C000u;
                    const unsigned b1 = (word << (4 * m + 2)) & 0xC000C000u;
                    const uint4& av   = a[w * 2 + (m >> 1)];
                    const unsigned a0 = (m & 1) ? av.z : av.x;
                    const unsigned a1 = (m & 1) ? av.w : av.y;
                    t2_hmma_m8n8k4(d, a0, a1, b0, b1);
                }
            }
            const float fa0 = s0 * xa, fa1 = s1 * xa, fa4 = s4 * xa, fa5 = s5 * xa;
            const float fb0 = s0 * xb, fb1 = s1 * xb, fb4 = s4 * xb, fb5 = s5 * xb;
            acc[0] = fmaf(d[0], fa0, acc[0]);
            acc[1] = fmaf(d[1], fa1, acc[1]);
            acc[2] = fmaf(d[2], fb0, acc[2]);
            acc[3] = fmaf(d[3], fb1, acc[3]);
            acc[4] = fmaf(d[4], fa4, acc[4]);
            acc[5] = fmaf(d[5], fa5, acc[5]);
            acc[6] = fmaf(d[6], fb4, acc[6]);
            acc[7] = fmaf(d[7], fb5, acc[7]);
        }
    }

    if constexpr (kKSplit > 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { partial[(warp * 32 + lane) * 8 + i] = acc[i]; }
        __syncthreads();
        if (split != 0) { return; }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[i];
#pragma unroll
            for (int s = 1; s < kKSplit; ++s) { v += partial[((warp + s) * 32 + lane) * 8 + i]; }
            acc[i] = v;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row   = row0 + quad * 8 + ((i & 1) | r0 | ((i >> 2) << 2));
        const int token = (i & 2) | t0;
        if (token < cols) { epilogue(row, col0 + token, acc[i]); }
    }
}

// t2_small_t_i8_quantize_kernel plus the FP16 plane of t2_small_t_hmma_kernel: the same codes and
// scales bit for bit, and each code also as a binary16 at its plane position (columns from `tokens`
// up to the next multiple of 8 written as zeros; the grid covers them).
__global__ void t2_small_t_hmma_quantize_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t k,
                                                std::int32_t tokens, std::int8_t* __restrict__ codes,
                                                __half* __restrict__ scales,
                                                __half* __restrict__ plane) {
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int group  = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                       (static_cast<int>(threadIdx.x) >> 5);
    const int token  = static_cast<int>(blockIdx.y);
    const int groups = k / kT2I8ActivationK;
    if (group >= groups) { return; }
    __half* tile = plane + static_cast<std::int64_t>(token / kT2HmmaColumns) *
                               t2_hmma_plane_tile_halves(k);
    const int kk = group * kT2I8ActivationK + 2 * lane;
    const int c  = token % kT2HmmaColumns;
    __half* scale = scales + group * kT2I8MaxColumns + token;
    if (token >= tokens) {
        if (lane == 0) { *scale = __float2half(0.0F); }
        tile[t2_hmma_plane_index(c, kk)]     = __float2half(0.0F);
        tile[t2_hmma_plane_index(c, kk + 1)] = __float2half(0.0F);
        return;
    }
    const std::int64_t offset = static_cast<std::int64_t>(token) * k + kk;
    const float2 value = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + offset));
    float amax         = fmaxf(fabsf(value.x), fabsf(value.y));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    amax            = fmaxf(amax, 1.0e-20F);
    const float inv = 127.0F / amax;
    const int low   = max(-127, min(127, __float2int_rn(value.x * inv)));
    const int high  = max(-127, min(127, __float2int_rn(value.y * inv)));
    *reinterpret_cast<std::uint16_t*>(codes + offset) =
        static_cast<std::uint16_t>((low & 0xFF) | ((high & 0xFF) << 8));
    tile[t2_hmma_plane_index(c, kk)]     = __int2half_rn(low);
    tile[t2_hmma_plane_index(c, kk + 1)] = __int2half_rn(high);
    if (lane == 0) { *scale = __float2half(amax / 127.0F); }
}

} // namespace ninfer::ops::detail
