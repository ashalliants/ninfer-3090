// The small-T GGML Q4_K linear: 2..16 columns (speculative verify widths) on the int8 tensor cores,
// reading every weight byte once.
//
// The dp4a GEMV (ggml_mmvq.cuh) is the decode route: at T=1 it streams the matrix near the
// card's bandwidth, but its cost grows with the column count (every lane multiplies its codes by
// every column, and above a few columns of a wide K the Q8_1 activation no longer fits its shared
// memory, so the matrix is read once per column chunk). The wide MMQ route is tiled for prefill
// widths. At Muse Glimmer's verify widths both cost 1.9-3.3x a T=1 step (docs/maintainer/
// glimmer-model.md). Here one warp owns 32 rows (two m16 tiles) of a K slice and every column at
// once (one n8 tile for T <= 8, two for T <= 16), so each code byte feeds T columns through one
// mma.m16n8k32.s8 per 32-value sub-block, and a CTA's eight warps split K by 64-value sub-block
// pairs, balanced for K = 6656 (104 pairs, 13 per warp), and reduce through shared memory.
//
// Activations are the Q8_1 cast of the GGML routes (quantize_q8_1_group: per 32 values one FP32
// scale d and int8 codes a), written once to caller workspace with d * sum(a) beside d, and read
// from L2 by every CTA. Q4_K sub-block s of a row is d * sc_s * q - dmin * m_s (q in 0..15), so a
// sub-block's dot product with column c is
//
//   d * sc_s * xd_c * sum(q a) - dmin * m_s * xd_c * sum(a),
//
// the integer sum from the tensor cores and the rest in FP32, in the order the GEMV applies it.
// Columns do not depend on one another, but a column's FP32 sum is taken in another order than the
// GEMV's, so its bits differ from a T=1 step's (as the MMQ route's already do).
//
// Fragment mapping. Within a sub-block, the MMA's 32 k slots may take the values in any order that
// A and B share. Lane (g, l) = (lane / 4, lane % 4) loads the eight code bytes qs[32 j + 8 l..+7]
// of each of its rows for sub-block pair j: their low nibbles are values 8 l..8 l+7 of sub-block
// 2 j and their high nibbles the same values of sub-block 2 j + 1. Values 8 l..8 l+3 fill k slots
// 4 l..4 l+3 (A registers a0/a1, B register b0) and 8 l+4..8 l+7 fill slots 16+4 l..16+4 l+3
// (a2/a3, b1), so B's two registers are the eight activation bytes at the same offset.

#include "core/arena.h"
#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/ggml/ggml_blocks.cuh"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

constexpr int kWarps        = 8;
constexpr int kThreads      = kWarps * 32;
constexpr int kRowsPerCta   = 32;
constexpr int kBlockBytes   = 144;
constexpr int kQuantThreads = 256;

__global__ void __launch_bounds__(kQuantThreads)
    q4k_small_t_quantize_kernel(const __nv_bfloat16* __restrict__ x, int groups,
                                std::int8_t* __restrict__ xq, float2* __restrict__ xs) {
    const int g = static_cast<int>(blockIdx.x) * kQuantThreads + static_cast<int>(threadIdx.x);
    if (g >= groups) return;
    const std::size_t offset = static_cast<std::size_t>(g) * ggml::kSubValues;
    int words[8];
    const float d = ggml::quantize_q8_1_group(x + offset, words);
    int sum       = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum = __dp4a(words[w], 0x01010101, sum);
    xs[g]     = make_float2(d, d * static_cast<float>(sum));
    auto* dst = reinterpret_cast<int4*>(xq + offset);
    dst[0]    = make_int4(words[0], words[1], words[2], words[3]);
    dst[1]    = make_int4(words[4], words[5], words[6], words[7]);
}

// One m16n8k32 int8 product into a fresh accumulator, through the helper that has a Volta form.
__device__ __forceinline__ void mma_s8_fresh(int (&c)[4], const int (&a)[4], int b0, int b1) {
    c[0] = c[1] = c[2] = c[3] = 0;
    ops::mma_s8(c[0], c[1], c[2], c[3], static_cast<unsigned>(a[0]), static_cast<unsigned>(a[1]),
                static_cast<unsigned>(a[2]), static_cast<unsigned>(a[3]), static_cast<unsigned>(b0),
                static_cast<unsigned>(b1));
}

// d * sc and dmin * m of sub-blocks 2 j and 2 j + 1 from a block's 16-byte header (get_scale_min_k4).
__device__ __forceinline__ void pair_scales(uint4 header, int j, float (&scale)[2],
                                            float (&offset)[2]) {
    const float d    = __half2float(__ushort_as_half(static_cast<unsigned short>(header.x & 0xFFFFU)));
    const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(header.x >> 16)));
    const std::uint32_t s0 = header.y, s1 = header.z, s2 = header.w; // scale bytes 0-3, 4-7, 8-11
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int ib = 2 * j + h;
        const int i  = ib & 3;
        const int a0 = static_cast<int>((s0 >> (8 * i)) & 0xFFU);
        const int a1 = static_cast<int>((s1 >> (8 * i)) & 0xFFU);
        const int a2 = static_cast<int>((s2 >> (8 * i)) & 0xFFU);
        const int sc = ib < 4 ? (a0 & 63) : ((a2 & 0x0F) | ((a0 >> 6) << 4));
        const int m  = ib < 4 ? (a1 & 63) : ((a2 >> 4) | ((a1 >> 6) << 4));
        scale[h]     = d * static_cast<float>(sc);
        offset[h]    = dmin * static_cast<float>(m);
    }
}

// One sub-block pair's operands for a lane: its four rows' codes and block headers, and the
// activation codes and scales of both sub-blocks for every column tile.
template <int NT>
struct Activations {
    int b[NT][2][2];     // [tile][sub-block][register]
    float2 xs[NT][2][2]; // [tile][sub-block][column 2 l / 2 l + 1]
};

template <int NT>
struct Stage {
    uint2 codes[2][2];  // [m tile][row half]
    uint4 header[2][2]; // [m tile][row half]
    Activations<NT> act;
};

// The activation codes and scales of sub-blocks sub0 and sub0 + 1 for every column tile.
template <int NT>
__device__ __forceinline__ void load_activations(Activations<NT>& act, const std::int8_t* __restrict__ xq,
                                                 const float2* __restrict__ xs, int sub0, int k,
                                                 int groups, int g, int l, const bool (&b_live)[NT],
                                                 const bool (&c_live)[NT][2]) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (b_live[nt]) {
                const uint2 v = *reinterpret_cast<const uint2*>(
                    xq + static_cast<std::size_t>(8 * nt + g) * k + 32 * (sub0 + h) + 8 * l);
                act.b[nt][h][0] = static_cast<int>(v.x);
                act.b[nt][h][1] = static_cast<int>(v.y);
            } else {
                act.b[nt][h][0] = act.b[nt][h][1] = 0;
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                act.xs[nt][h][c] = c_live[nt][c]
                                       ? xs[static_cast<std::size_t>(8 * nt + 2 * l + c) * groups + sub0 + h]
                                       : make_float2(0.0F, 0.0F);
            }
        }
}

template <int NT>
__device__ __forceinline__ void load_stage(Stage<NT>& st, const std::uint8_t* const (&rows)[2][2],
                                           const std::int8_t* __restrict__ xq,
                                           const float2* __restrict__ xs, int u, int k, int groups,
                                           int g, int l, const bool (&b_live)[NT],
                                           const bool (&c_live)[NT][2]) {
    const int block = u >> 2, j = u & 3;
    const int sub0  = 8 * block + 2 * j;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint8_t* blk = rows[m][h] + static_cast<std::size_t>(block) * kBlockBytes;
            st.header[m][h]         = *reinterpret_cast<const uint4*>(blk);
            st.codes[m][h]          = *reinterpret_cast<const uint2*>(blk + 16 + 32 * j + 8 * l);
        }
    load_activations(st.act, xq, xs, sub0, k, groups, g, l, b_live, c_live);
}

template <int NT>
__device__ __forceinline__ void compute_stage(const Stage<NT>& st, int j, float (&acc)[2][NT][4]) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        float scale[2][2], offset[2][2]; // [row half][sub-block]
#pragma unroll
        for (int h = 0; h < 2; ++h) pair_scales(st.header[m][h], j, scale[h], offset[h]);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int shift = 4 * s;
            const int a[4]  = {
                static_cast<int>((st.codes[m][0].x >> shift) & 0x0F0F0F0FU),
                static_cast<int>((st.codes[m][1].x >> shift) & 0x0F0F0F0FU),
                static_cast<int>((st.codes[m][0].y >> shift) & 0x0F0F0F0FU),
                static_cast<int>((st.codes[m][1].y >> shift) & 0x0F0F0F0FU),
            };
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int c[4];
                mma_s8_fresh(c, a, st.act.b[nt][s][0], st.act.b[nt][s][1]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int h      = i >> 1; // row g (c0, c1) or g + 8 (c2, c3)
                    const float2 col = st.act.xs[nt][s][i & 1];
                    acc[m][nt][i] += scale[h][s] * (col.x * static_cast<float>(c[i]));
                    acc[m][nt][i] -= offset[h][s] * col.y;
                }
            }
        }
    }
}

// NT n8 tiles (T <= 8 * NT). Grid: N / 32 CTAs of eight warps; out is BF16 [T][N].
template <int NT>
__global__ void __launch_bounds__(kThreads)
    q4k_small_t_kernel(const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
                       const float2* __restrict__ xs, __nv_bfloat16* __restrict__ out, int n,
                       int k, int t, bool residual) {
    __shared__ float partial[kWarps][kRowsPerCta][8 * NT];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, l = lane % 4;
    const int row0 = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int blocks = k / 256;
    const int units  = blocks * 4;
    const int groups = k / 32;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * kBlockBytes;

    // This lane's four rows: tile m's rows row0 + 16 m + g and row0 + 16 m + 8 + g.
    const std::uint8_t* rows[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) rows[m][h] = w + (row0 + 16 * m + 8 * h + g) * row_bytes;

    float acc[2][NT][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nt][i] = 0.0F;

    // Column g of tile nt feeds B; columns 2 l and 2 l + 1 of tile nt meet the C fragment.
    bool b_live[NT], c_live[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b_live[nt]    = 8 * nt + g < t;
        c_live[nt][0] = 8 * nt + 2 * l < t;
        c_live[nt][1] = 8 * nt + 2 * l + 1 < t;
    }

    // The CTA's warps take consecutive sub-block pairs (pair u goes to warp u % 8), so together they
    // read each row's blocks front to back. One tile keeps one stage: its registers leave room for
    // more resident CTAs, which hides latency better than a second stage (measured on an RTX 3090).
    // Two tiles load the next pair while the current one runs through the tensor cores, in two named
    // stages unrolled by two so both stay in registers.
    if constexpr (NT == 1) {
        for (int u = warp; u < units; u += kWarps) {
            Stage<NT> st;
            load_stage(st, rows, xq, xs, u, k, groups, g, l, b_live, c_live);
            compute_stage(st, u & 3, acc);
        }
    } else {
        Stage<NT> even, odd;
        int u = warp;
        if (u < units) load_stage(even, rows, xq, xs, u, k, groups, g, l, b_live, c_live);
        for (; u < units; u += 2 * kWarps) {
            if (u + kWarps < units) {
                load_stage(odd, rows, xq, xs, u + kWarps, k, groups, g, l, b_live, c_live);
            }
            compute_stage(even, u & 3, acc);
            if (u + kWarps >= units) break;
            if (u + 2 * kWarps < units) {
                load_stage(even, rows, xq, xs, u + 2 * kWarps, k, groups, g, l, b_live, c_live);
            }
            compute_stage(odd, (u + kWarps) & 3, acc);
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                partial[warp][16 * m + 8 * (i >> 1) + g][8 * nt + 2 * l + (i & 1)] = acc[m][nt][i];
    __syncthreads();
    for (int e = static_cast<int>(threadIdx.x); e < kRowsPerCta * 8 * NT; e += kThreads) {
        const int r = e / (8 * NT), c = e % (8 * NT);
        if (c >= t) continue;
        float sum = 0.0F;
#pragma unroll
        for (int v = 0; v < kWarps; ++v) sum += partial[v][r][c];
        __nv_bfloat16* dst = out + static_cast<std::size_t>(c) * n + row0 + r;
        if (residual) sum += __bfloat162float(*dst);
        *dst = __float2bfloat16_rn(sum);
    }
}


// The staged form, for long K in whole block pairs: the CTA copies its 32 rows' next two blocks
// per stage into shared memory with cp.async, kStages - 1 stages ahead, in 16-byte chunks shared
// by every thread, and each of the eight warps then takes one of the stage's eight sub-block
// pairs. The per-lane form above issues small dependent loads and leaves the card latency-bound
// (57% of DRAM bandwidth on the 3090); the copy keeps whole blocks in flight. Three stages let
// three one-tile CTAs share an SM (27 KB each), which measured faster than two CTAs with four.
constexpr int kStageBlocks = 2;
constexpr int kStages      = 3;
constexpr int kStageRowBytes = kStageBlocks * kBlockBytes;            // 288
constexpr int kStageBytes    = kRowsPerCta * kStageRowBytes;          // 9216
constexpr int kStageChunks   = kStageBytes / 16;                      // 576


template <int NT>
__global__ void __launch_bounds__(kThreads, NT == 1 ? 3 : 2)
    q4k_small_t_staged_kernel(const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
                              const float2* __restrict__ xs, __nv_bfloat16* __restrict__ out, int n,
                              int k, int t, bool residual, float* __restrict__ split_sums) {
    __shared__ alignas(16) unsigned char stage_bytes[kStages * kStageBytes];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, l = lane % 4;
    const int row0   = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int blocks = k / 256;
    // Split z of gridDim.z takes stages [first, last) of the row tile's K; with more than one split
    // each writes FP32 sums to split_sums [z][t][n] for q4k_small_t_reduce_kernel.
    const int all_stages = blocks / kStageBlocks;
    const int split      = static_cast<int>(blockIdx.z);
    const int first      = split * all_stages / static_cast<int>(gridDim.z);
    const int stages     = (split + 1) * all_stages / static_cast<int>(gridDim.z) - first;
    const int groups = k / 32;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * kBlockBytes;
    const std::uint8_t* cta_rows = w + static_cast<std::size_t>(row0) * row_bytes +
                                   static_cast<std::size_t>(first) * kStageRowBytes;

    const auto issue = [&](int stage) {
        unsigned char* dst      = stage_bytes + (stage % kStages) * kStageBytes;
        const std::size_t first = static_cast<std::size_t>(stage) * kStageRowBytes;
        for (int c = static_cast<int>(threadIdx.x); c < kStageChunks; c += kThreads) {
            const int r = c / (kStageRowBytes / 16), o = 16 * (c % (kStageRowBytes / 16));
            ops::cp_async<16, Cache::cg>(dst + r * kStageRowBytes + o, cta_rows + r * row_bytes + first + o);
        }
    };

    float acc[2][NT][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nt][i] = 0.0F;
    bool b_live[NT], c_live[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        b_live[nt]    = 8 * nt + g < t;
        c_live[nt][0] = 8 * nt + 2 * l < t;
        c_live[nt][1] = 8 * nt + 2 * l + 1 < t;
    }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < stages) issue(s);
        cp_commit();
    }
    const int local_block = warp / 4, j = warp % 4; // this warp's pair within every stage
    // The activations a stage needs depend only on its index, so they are loaded one stage ahead,
    // into registers, while the stage before computes: loaded when needed, they were the
    // kernel's main stall (an L2 round trip per stage, ncu's long scoreboard).
    Activations<NT> next;
    if (stages > 0) {
        load_activations(next, xq, xs, 8 * (first * kStageBlocks + local_block) + 2 * j, k, groups, g, l,
                         b_live, c_live);
    }
    for (int s = 0; s < stages; ++s) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (s + kStages - 1 < stages) issue(s + kStages - 1);
        cp_commit();

        Stage<NT> st;
        st.act = next;
        if (s + 1 < stages) {
            load_activations(next, xq, xs, 8 * ((first + s + 1) * kStageBlocks + local_block) + 2 * j, k,
                             groups, g, l, b_live, c_live);
        }
        const unsigned char* base = stage_bytes + (s % kStages) * kStageBytes + local_block * kBlockBytes;
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned char* blk = base + (16 * m + 8 * h + g) * kStageRowBytes;
                st.header[m][h]          = *reinterpret_cast<const uint4*>(blk);
                st.codes[m][h]           = *reinterpret_cast<const uint2*>(blk + 16 + 32 * j + 8 * l);
            }
        compute_stage(st, j, acc);
    }
    cp_wait<0>();
    __syncthreads();

    // The stages are free: reduce the warps' partial sums through the same shared memory.
    auto* partial = reinterpret_cast<float(*)[kRowsPerCta][8 * NT]>(stage_bytes);
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                partial[warp][16 * m + 8 * (i >> 1) + g][8 * nt + 2 * l + (i & 1)] = acc[m][nt][i];
    __syncthreads();
    for (int e = static_cast<int>(threadIdx.x); e < kRowsPerCta * 8 * NT; e += kThreads) {
        const int r = e / (8 * NT), c = e % (8 * NT);
        if (c >= t) continue;
        float sum = 0.0F;
#pragma unroll
        for (int v = 0; v < kWarps; ++v) sum += partial[v][r][c];
        if (gridDim.z > 1) {
            split_sums[(static_cast<std::size_t>(split) * t + c) * n + row0 + r] = sum;
            continue;
        }
        __nv_bfloat16* dst = out + static_cast<std::size_t>(c) * n + row0 + r;
        if (residual) sum += __bfloat162float(*dst);
        *dst = __float2bfloat16_rn(sum);
    }
}

// The K splits' sums, added in split order, then the residual and the BF16 rounding.
__global__ void __launch_bounds__(256)
    q4k_small_t_reduce_kernel(const float* __restrict__ split_sums, __nv_bfloat16* __restrict__ out,
                              int n, int t, int splits, bool residual) {
    const int e = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (e >= n * t) return;
    float sum = 0.0F;
    for (int z = 0; z < splits; ++z) sum += split_sums[static_cast<std::size_t>(z) * n * t + e];
    if (residual) sum += __bfloat162float(out[e]);
    out[e] = __float2bfloat16_rn(sum);
}

// Which form runs, measured on an RTX 3090 at Muse Glimmer's shapes. The staged form needs K in
// whole block pairs and pays a pipeline prologue of kStages - 1 stages, so short K (the attention
// output's 8 stages) keeps the per-lane form. Long K over few row tiles (down: 208 tiles of 39
// stages) splits K for enough CTAs to fill about four waves of three per SM, at least eight
// stages per split; a split of short K costs more in its reduce than it gains (attention input, output).
bool use_staged(std::int32_t k) { return (k / 256) % kStageBlocks == 0 && k / 256 / kStageBlocks >= 12; }

int staged_splits(std::int32_t n, std::int32_t k) {
    constexpr int kTargetCtas = 4 * 3 * 82;
    const int tiles  = n / kRowsPerCta;
    const int stages = k / 256 / kStageBlocks;
    if (stages < 24) return 1;
    int splits = 1;
    while (tiles * splits < kTargetCtas && stages / (splits + 1) >= 8) ++splits;
    return splits;
}

static_assert(kWarps * kRowsPerCta * 16 * sizeof(float) <= kStages * kStageBytes,
              "the partial sums reuse the stage buffer");

} // namespace

std::size_t ggml_q4k_small_t_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t t) {
    // The codes, the (d, d * sum) pairs and the K splits' FP32 sums, each from its own 256-byte
    // aligned allocation (and its slack).
    const std::size_t codes = static_cast<std::size_t>(t) * k;
    const std::size_t pairs = static_cast<std::size_t>(t) * (k / 32) * sizeof(float2);
    const int splits        = use_staged(k) ? staged_splits(n, k) : 1;
    const std::size_t sums  = splits > 1 ? static_cast<std::size_t>(splits) * t * n * sizeof(float) : 0;
    return (codes + 255) / 256 * 256 + (pairs + 255) / 256 * 256 + (sums + 255) / 256 * 256 + 768;
}

bool ggml_q4k_small_t_supported(std::int32_t n, std::int32_t k, std::int32_t t) {
    static_assert([] {
        for (const auto& shape : kGgmlQ4kSmallTShapes) {
            if (shape.n % kRowsPerCta != 0 || shape.k % 256 != 0) { return false; }
        }
        return true;
    }(), "every small-T shape is whole 32-row tiles of whole Q4_K blocks");
    return t >= 2 && t <= kGgmlQ4kSmallTMaxTokens && ggml_q4k_small_t_registered(n, k);
}

void ggml_q4k_small_t_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                             std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                             WorkspaceArena& workspace, cudaStream_t stream) {
    if (!ggml_q4k_small_t_supported(n, k, t)) {
        throw std::invalid_argument("ggml Q4_K small-T linear: unsupported shape");
    }
    auto scope = workspace.scope();
    auto* xq   = static_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t) * k, 256).data);
    auto* xs   = static_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t) * (k / 32) * sizeof(float2), 256).data);
    const int groups = t * (k / 32);
    q4k_small_t_quantize_kernel<<<(groups + kQuantThreads - 1) / kQuantThreads, kQuantThreads, 0,
                                  stream>>>(x, groups, xq, reinterpret_cast<float2*>(xs));
    const dim3 grid(static_cast<unsigned>(n / kRowsPerCta));
    if (use_staged(k)) {
        const int splits = staged_splits(n, k);
        float* sums      = splits > 1 ? static_cast<float*>(workspace
                                                           .alloc_bytes(static_cast<std::size_t>(splits) * t *
                                                                            n * sizeof(float),
                                                                        256)
                                                           .data)
                                      : nullptr;
        const dim3 staged_grid(static_cast<unsigned>(n / kRowsPerCta), 1, static_cast<unsigned>(splits));
        if (t <= 8) {
            q4k_small_t_staged_kernel<1><<<staged_grid, kThreads, 0, stream>>>(
                w, xq, reinterpret_cast<const float2*>(xs), out, n, k, t, residual, sums);
        } else {
            q4k_small_t_staged_kernel<2><<<staged_grid, kThreads, 0, stream>>>(
                w, xq, reinterpret_cast<const float2*>(xs), out, n, k, t, residual, sums);
        }
        if (splits > 1) {
            q4k_small_t_reduce_kernel<<<(n * t + 255) / 256, 256, 0, stream>>>(sums, out, n, t, splits,
                                                                              residual);
        }
    } else if (t <= 8) {
        q4k_small_t_kernel<1><<<grid, kThreads, 0, stream>>>(
            w, xq, reinterpret_cast<const float2*>(xs), out, n, k, t, residual);
    } else {
        q4k_small_t_kernel<2><<<grid, kThreads, 0, stream>>>(
            w, xq, reinterpret_cast<const float2*>(xs), out, n, k, t, residual);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
