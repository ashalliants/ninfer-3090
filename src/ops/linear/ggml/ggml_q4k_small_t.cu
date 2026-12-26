// The small-T GGML Q4_K linear: 2..64 columns (speculative verify widths, and several requests' rounds)
// on the int8 tensor cores, reading every weight byte once.
//
// The dp4a GEMV (ggml_mmvq.cuh) is the decode route: at T=1 it streams the matrix near the
// card's bandwidth, but its cost grows with the column count (every lane multiplies its codes by
// every column, and above a few columns of a wide K the Q8_1 activation no longer fits its shared
// memory, so the matrix is read once per column chunk). The wide MMQ route is tiled for prefill
// widths. At Muse Glimmer's verify widths both cost 1.9-3.3x a T=1 step (docs/maintainer/
// glimmer-model.md). Here one warp owns 32 rows (two m16 tiles) of a K slice and every column at
// once (one n8 tile for T <= 8, two for T <= 16), so each code byte feeds T columns through one
// mma.m16n8k32.s8 per 32-value sub-block. A CTA holds 64 rows as two groups of eight warps; a
// group's warps split each two-block stage of K by 64-value sub-block pair and reduce through
// shared memory.
//
// Activations are the Q8_1 cast of the GGML routes (quantize_q8_1_group: per 32 values one FP32
// scale d and int8 codes a), written once to caller workspace with d * sum(a) beside d. Every
// stage's weights and activations reach shared memory by cp.async, a few stages ahead. Q4_K sub-block s of a row is d * sc_s * q - dmin * m_s (q in 0..15), so a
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
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/smem_limit.h"
#include "ops/common/mma.cuh"
#include "ops/linear/ggml/ggml_blocks.cuh"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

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

// An int32 product sum as FP32, exactly, on the integer and FP32 pipes rather than the conversion
// unit (a quarter of their rate on sm_86, where it bounded the wide column tiles): for |v| < 2^22,
// the float with bits 0x4B400000 + v is 1.5 * 2^23 + v. A sub-block's sum is at most 32 * 15 * 127
// in magnitude, so the result equals static_cast<float>(v) bit for bit.
__device__ __forceinline__ float exact_float(int v) {
    return __int_as_float(0x4B400000 + v) - 12582912.0F;
}

// One sub-block pair of a lane's rows (g and g + 8 of each of its M m16 tiles) for one column tile:
// the stage's codes (as A fragments), the rows' d * sc and dmin * m ([m tile][row half][sub-block])
// and the tile's activations, in the GEMV's FP32 order.
template <int M>
__device__ __forceinline__ void compute_tile(const int (&a)[M][2][4], const float (&scale)[M][2][2],
                                             const float (&offset)[M][2][2], const int (&b)[2][2],
                                             const float2 (&xs)[2][2], float (&acc)[M][4]) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            int c[4];
            mma_s8_fresh(c, a[m][s], b[s][0], b[s][1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int h      = i >> 1;
                const float2 col = xs[s][i & 1];
                acc[m][i] += scale[m][h][s] * (col.x * exact_float(c[i]));
                acc[m][i] -= offset[m][h][s] * col.y;
            }
        }
}

// A CTA is 16 warps. Each owns 16 * MTiles rows (MTiles m16 tiles) and one 64-value sub-block pair
// of every stage, for every column at once: a stage of StageBlocks Q4_K blocks has 4 * StageBlocks pairs, so
// that many warps form a row group and 16 / (4 * StageBlocks) groups stack their rows. A stage is
// the CTA's rows of weights and every column's activation codes and (d, d * sum) pairs for those
// values, all cp.async copies issued Stages - 1 stages ahead.
//
// Two configurations, measured on an RTX 3090 at Muse Glimmer's shapes:
// - up to 16 columns (NT <= 2): two-block stages, 64 rows. Against a 32-row CTA that loaded the
//   activations from L2 into registers one stage ahead (with 32 rows a CTA reads as many activation
//   bytes per stage as weight bytes, and at 16 columns that wait left it latency-bound): gate_up
//   219 -> 198 us at 16 columns, 8 columns 194 -> 186 us.
// - 17 to 32 columns (NT = 4): one-block stages, 128 rows, so a stage's activations (which grow
//   with the columns, and are read by every CTA) stay within shared memory and are shared by twice
//   the rows. The prefill GEMM these widths ran on before is tiled for 128 columns and cost the
//   same at 17 as at 128 (gate_up 968 us; here 258-271 us).
// - 33 to 64 columns (NT = 8): one-block stages and one m16 tile a warp (64 rows), whose
//   accumulators fit the 128 registers a 512-thread CTA allows; with two m tiles they spilled.
template <int StageBlocks, int MTiles>
struct TileConfig {
    static constexpr int kMTiles        = MTiles;
    static constexpr int kPairs         = 4 * StageBlocks;         // warps per row group
    static constexpr int kWarpsTotal    = 16;
    static constexpr int kThreads       = kWarpsTotal * 32;        // 512
    static constexpr int kGroups        = kWarpsTotal / kPairs;    // 2 or 4
    static constexpr int kWarpRows      = 16 * MTiles;
    static constexpr int kRows          = kGroups * kWarpRows;     // 64 or 128
    static constexpr int kRowBytes      = StageBlocks * kBlockBytes;
    // A row's stage in shared memory: two blocks (288 bytes, 72 words) put a quad group's rows on
    // distinct banks; one block (36 words) would not, so it is padded to 40 words.
    static constexpr int kRowStride     = StageBlocks == 2 ? kRowBytes : kRowBytes + 16;
    static constexpr int kWeightBytes   = kRows * kRowStride;
    static constexpr int kSubBlocks     = 8 * StageBlocks;
    // A column's codes for a stage, plus 32 bytes of padding that put the eight columns a quad group
    // reads (lane g takes column g) on different banks.
    static constexpr int kCodeBytes     = 32 * kSubBlocks;
    static constexpr int kCodeStride    = kCodeBytes + 32;
    // One float2 per sub-block, plus 16 bytes that put the four columns a lane quad reads (2 l,
    // 2 l + 1 of each tile) on different banks.
    static constexpr int kScaleBytes    = 8 * kSubBlocks;
    static constexpr int kScaleStride   = kScaleBytes + 16;
    template <int NT>
    static constexpr int kStageBytes = kWeightBytes + 8 * NT * (kCodeStride + kScaleStride);
};

template <int NT>
using ConfigFor = TileConfig<NT <= 2 ? 2 : 1, NT <= 4 ? 2 : 1>;

template <int NT, int Stages, typename Out>
__device__ __forceinline__ void q4k_small_t_tile_body(
    const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
    const float2* __restrict__ xs, Out* __restrict__ out, int n, int k, int t, bool residual,
    float* __restrict__ split_sums, int row_tile, int split, int splits,
    unsigned char* __restrict__ tile_bytes) {
    using C                    = ConfigFor<NT>;
    constexpr int kStageBlocks = C::kRowBytes / kBlockBytes;
    constexpr int M            = C::kMTiles;
    constexpr int kCols        = 8 * NT;
    constexpr int kStage       = C::template kStageBytes<NT>;
    constexpr int kCodesAt     = C::kWeightBytes;
    constexpr int kScalesAt    = kCodesAt + kCols * C::kCodeStride;
    constexpr int kRowChunks   = C::kRowBytes / 16;
    constexpr int kWeightChunks = C::kRows * kRowChunks;
    constexpr int kCodeChunks   = kCols * C::kCodeBytes / 16;
    constexpr int kScaleChunks  = kCols * C::kScaleBytes / 16;
    constexpr int kAllChunks    = kWeightChunks + kCodeChunks + kScaleChunks;
    constexpr int kChunks       = (kAllChunks + C::kThreads - 1) / C::kThreads;

    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, l = lane % 4;
    const int group = warp / C::kPairs, gw = warp % C::kPairs;
    const int row0   = row_tile * C::kRows;
    const int blocks = k / 256;
    const int all_stages = blocks / kStageBlocks;
    const int first      = split * all_stages / splits;
    const int stages     = (split + 1) * all_stages / splits - first;
    const int groups = k / 32;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * kBlockBytes;

    // This thread's chunks (chunk threadIdx.x + kThreads c), addressed once: a stage moves a weight
    // chunk kRowBytes along its row, a code chunk kCodeBytes along its column and a scale chunk
    // kSubBlocks pairs along its column. A column past t is zero-filled without a read (its sums are
    // never stored): copying a live column there sent every CTA's dead columns to the same L2 lines,
    // and 9 columns ran a third slower than 16.
    const std::uint8_t* chunk_src[kChunks];
    int chunk_dst[kChunks], chunk_step[kChunks], chunk_bytes[kChunks];
    bool chunk_live[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        int chunk     = static_cast<int>(threadIdx.x) + C::kThreads * c;
        chunk_live[c] = chunk < kAllChunks;
        if (!chunk_live[c]) chunk = 0;
        if (chunk < kWeightChunks) {
            const int r = chunk / kRowChunks, o = 16 * (chunk % kRowChunks);
            chunk_src[c]  = w + static_cast<std::size_t>(row0 + r) * row_bytes +
                           static_cast<std::size_t>(first) * C::kRowBytes + o;
            chunk_dst[c]   = r * C::kRowStride + o;
            chunk_step[c]  = C::kRowBytes;
            chunk_bytes[c] = 16;
        } else if (chunk < kWeightChunks + kCodeChunks) {
            const int e = chunk - kWeightChunks;
            const int col = e / (C::kCodeBytes / 16), o = 16 * (e % (C::kCodeBytes / 16));
            const int live = min(col, t - 1);
            chunk_src[c]  = reinterpret_cast<const std::uint8_t*>(xq) + static_cast<std::size_t>(live) * k +
                           static_cast<std::size_t>(first) * C::kCodeBytes + o;
            chunk_dst[c]   = kCodesAt + col * C::kCodeStride + o;
            chunk_step[c]  = C::kCodeBytes;
            chunk_bytes[c] = col < t ? 16 : 0;
        } else {
            const int e = chunk - kWeightChunks - kCodeChunks;
            const int col = e / (C::kScaleBytes / 16), o = 16 * (e % (C::kScaleBytes / 16));
            const int live = min(col, t - 1);
            chunk_src[c]  = reinterpret_cast<const std::uint8_t*>(xs + static_cast<std::size_t>(live) * groups) +
                           static_cast<std::size_t>(first) * C::kScaleBytes + o;
            chunk_dst[c]   = kScalesAt + col * C::kScaleStride + o;
            chunk_step[c]  = C::kScaleBytes;
            chunk_bytes[c] = col < t ? 16 : 0;
        }
    }
    const auto issue = [&](int stage) {
        unsigned char* dst = tile_bytes + (stage % Stages) * kStage;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            if (chunk_live[c]) {
                ops::cp_async_zfill<16, Cache::cg>(
                    dst + chunk_dst[c], chunk_src[c] + static_cast<std::size_t>(stage) * chunk_step[c],
                    chunk_bytes[c]);
            }
        }
    };

    float acc[NT][M][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][m][i] = 0.0F;

#pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        if (s < stages) issue(s);
        cp_commit();
    }
    const int local_block = gw / 4, j = gw % 4; // this warp's pair within every stage
    const int sub_local   = 8 * local_block + 2 * j;
    for (int s = 0; s < stages; ++s) {
        cp_wait<Stages - 2>();
        __syncthreads();
        if (s + Stages - 1 < stages) issue(s + Stages - 1);
        cp_commit();

        const unsigned char* stage = tile_bytes + (s % Stages) * kStage;
        const unsigned char* base  = stage + group * C::kWarpRows * C::kRowStride + local_block * kBlockBytes;
        // The pair's codes as A fragments (lane (g, l) reads eight code bytes of rows g, g + 8 of each
        // m tile; low nibbles are sub-block 2 j, high nibbles 2 j + 1).
        int a[M][2][4];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            uint2 codes[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                codes[h] = *reinterpret_cast<const uint2*>(base + (16 * m + 8 * h + g) * C::kRowStride + 16 +
                                                           32 * j + 8 * l);
            }
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const int shift = 4 * sb;
                a[m][sb][0]     = static_cast<int>((codes[0].x >> shift) & 0x0F0F0F0FU);
                a[m][sb][1]     = static_cast<int>((codes[1].x >> shift) & 0x0F0F0F0FU);
                a[m][sb][2]     = static_cast<int>((codes[0].y >> shift) & 0x0F0F0F0FU);
                a[m][sb][3]     = static_cast<int>((codes[1].y >> shift) & 0x0F0F0F0FU);
            }
        }
        float own_scale[2], own_offset[2];
        // Lane L decodes row L's header (rows L and L + 8 share banks, so a quad taking its own four
        // rows conflicted four ways; with one m tile lanes L and L + 16 decode the same row) and each
        // lane fetches its rows' scales from their lanes.
        pair_scales(*reinterpret_cast<const uint4*>(base + (lane % C::kWarpRows) * C::kRowStride), j, own_scale,
                    own_offset);
        float scale[M][2][2], offset[M][2][2];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    scale[m][h][sb]  = __shfl_sync(0xFFFFFFFFU, own_scale[sb], 16 * m + 8 * h + g);
                    offset[m][h][sb] = __shfl_sync(0xFFFFFFFFU, own_offset[sb], 16 * m + 8 * h + g);
                }
        // Each column tile's activations are read just before its products, so the registers they
        // take do not grow with the columns.
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int b[2][2];
            float2 cols[2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint2 v = *reinterpret_cast<const uint2*>(stage + kCodesAt + (8 * nt + g) * C::kCodeStride +
                                                                32 * (sub_local + h) + 8 * l);
                b[h][0] = static_cast<int>(v.x);
                b[h][1] = static_cast<int>(v.y);
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float4 v = *reinterpret_cast<const float4*>(
                    stage + kScalesAt + (8 * nt + 2 * l + c) * C::kScaleStride + 8 * sub_local);
                cols[0][c] = make_float2(v.x, v.y);
                cols[1][c] = make_float2(v.z, v.w);
            }
            compute_tile(a, scale, offset, b, cols, acc[nt]);
        }
    }
    cp_wait<0>();
    __syncthreads();

    // The stages are free: reduce each group's warps through the same shared memory, in warp order
    // (the order of their K slices within a stage), up to 16 columns at a time.
    constexpr int kChunkTiles = NT < 2 ? NT : 2;
    constexpr int kChunkCols  = 8 * kChunkTiles;
    auto* partial = reinterpret_cast<float(*)[C::kPairs][C::kWarpRows][kChunkCols]>(tile_bytes);
#pragma unroll
    for (int chunk = 0; chunk < NT / kChunkTiles; ++chunk) {
        if (chunk > 0) __syncthreads();
#pragma unroll
        for (int ct = 0; ct < kChunkTiles; ++ct)
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    partial[group][gw][16 * m + 8 * (i >> 1) + g][8 * ct + 2 * l + (i & 1)] =
                        acc[chunk * kChunkTiles + ct][m][i];
        __syncthreads();
        for (int e = static_cast<int>(threadIdx.x); e < C::kRows * kChunkCols; e += C::kThreads) {
            const int r = e / kChunkCols, c = chunk * kChunkCols + e % kChunkCols;
            if (c >= t) continue;
            const int rg = r / C::kWarpRows, rr = r % C::kWarpRows;
            float sum = 0.0F;
#pragma unroll
            for (int v = 0; v < C::kPairs; ++v) sum += partial[rg][v][rr][c - chunk * kChunkCols];
            if (splits > 1) {
                split_sums[(static_cast<std::size_t>(split) * t + c) * n + row0 + r] = sum;
                continue;
            }
            Out* dst = out + static_cast<std::size_t>(c) * n + row0 + r;
            if (residual) {
                if constexpr (std::is_same_v<Out, float>) { sum += *dst; }
                else { sum += __bfloat162float(*dst); }
            }
            if constexpr (std::is_same_v<Out, float>) { *dst = sum; }
            else { *dst = __float2bfloat16_rn(sum); }
        }
    }
}

template <int NT, int Stages, typename Out>
__global__ void __launch_bounds__(512, 1)
    q4k_small_t_tile_kernel(const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
                            const float2* __restrict__ xs, Out* __restrict__ out, int n,
                            int k, int t, bool residual, float* __restrict__ split_sums) {
    extern __shared__ __align__(16) unsigned char tile_bytes[];
    q4k_small_t_tile_body<NT, Stages, Out>(
        w, xq, xs, out, n, k, t, residual, split_sums, static_cast<int>(blockIdx.x),
        static_cast<int>(blockIdx.z), static_cast<int>(gridDim.z), tile_bytes);
}

template <typename Out>
struct Q4kSmallTGroupTileParams {
    const std::uint8_t* w[4];
    Out* out[4];
    float* sums[4];
    int n[4];
    int splits[4];
    int offsets[5];
    int count;
};

template <int NT, int Stages, typename Out>
__global__ void __launch_bounds__(512, 1)
    q4k_small_t_group_tile_kernel(const Q4kSmallTGroupTileParams<Out> p,
                                  const std::int8_t* __restrict__ xq,
                                  const float2* __restrict__ xs, int k, int t) {
    extern __shared__ __align__(16) unsigned char tile_bytes[];
    const int flat = static_cast<int>(blockIdx.x);
    int entry = 0;
    while (entry + 1 < p.count && flat >= p.offsets[entry + 1]) ++entry;
    const int local = flat - p.offsets[entry];
    const int tiles = p.n[entry] / ConfigFor<NT>::kRows;
    const int split = local / tiles;
    const int row_tile = local - split * tiles;
    q4k_small_t_tile_body<NT, Stages, Out>(
        p.w[entry], xq, xs, p.out[entry], p.n[entry], k, t, false, p.sums[entry], row_tile,
        split, p.splits[entry], tile_bytes);
}

// The K splits' sums, added in split order, then the residual and the BF16 rounding.
template <typename Out>
__global__ void __launch_bounds__(256)
    q4k_small_t_reduce_kernel(const float* __restrict__ split_sums, Out* __restrict__ out,
                              int n, int t, int splits, bool residual) {
    const int e = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (e >= n * t) return;
    float sum = 0.0F;
    for (int z = 0; z < splits; ++z) sum += split_sums[static_cast<std::size_t>(z) * n * t + e];
    if (residual) {
        if constexpr (std::is_same_v<Out, float>) { sum += out[e]; }
        else { sum += __bfloat162float(out[e]); }
    }
    if constexpr (std::is_same_v<Out, float>) { out[e] = sum; }
    else { out[e] = __float2bfloat16_rn(sum); }
}

// How a shape runs. Long K over few row tiles (down: 104 tiles of 39 stages) splits K for about
// four waves of CTAs, at least eight stages a split (3 splits: 135 -> 115 us at 16 columns); a split
// of a shorter K costs more in its reduce than it gains. Short K (the attention output's 8 stages)
// pipelines two stages, the rest three. Measured on an RTX 3090 at 16 columns; the wide
// configurations keep the rule in blocks.
struct TilePlan {
    int splits;
    int stages;
};

int multiprocessor_count() {
    static std::atomic<int> cached[64];
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        int count = 0;
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            count > 0) return count;
        return 82;
    }
    int count = cached[device].load(std::memory_order_relaxed);
    if (count > 0) return count;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        count <= 0) {
        count = 82;
    }
    cached[device].store(count, std::memory_order_relaxed);
    return count;
}

template <int NT>
TilePlan tile_plan(std::int32_t n, std::int32_t k) {
    using C                = ConfigFor<NT>;
    constexpr int kBlocks  = C::kRowBytes / kBlockBytes; // a stage's blocks
    // Both wide configurations split K alike (by 128-row tiles), so a column's sums, and bits, are
    // the same at every width from 17 to 64.
    const int tiles        = n / (NT <= 2 ? C::kRows : ConfigFor<4>::kRows);
    const int stages       = k / 256 / kBlocks;
    const int sm_count     = multiprocessor_count();
    // Choose the K split that minimises the wave makespan on this device's SM count (a long-K
    // shape on a small GPU tiles poorly without splitting; the same split on a large GPU only adds
    // reduce work), with a small fixed penalty for the reduce pass.
    int splits             = 1;
    float best_cost        = static_cast<float>(stages) * static_cast<float>((tiles + sm_count - 1) / sm_count);
    // At least two stages per split; the fixed 7-stage-equivalent penalty covers the partial-sum
    // write/reduce launch (empirically tuned: large shapes stay unsplit on 28-SM cards, long-K
    // down splits 3x on 82-SM cards, and the 256-row k/v projection splits 5x on both).
    const int max_splits   = std::min(8, std::max(1, stages / 2));
    for (int s = 2; s <= max_splits; ++s) {
        const int max_len = (stages + s - 1) / s;
        const int waves   = (tiles * s + sm_count - 1) / sm_count;
        const float cost  = static_cast<float>(max_len * waves) + 7.0F;
        if (cost + 1e-4F < best_cost) {
            best_cost = cost;
            splits    = s;
        }
    }
    // Two stages of the widest tile fill what one SM's shared memory allows.
    int pipeline = NT >= 8 ? 2 : (stages < 24 / kBlocks ? 2 : 3);
    if constexpr (NT == 1) {
        // A narrow tile has enough shared memory headroom that three stages also pay off at
        // eight stages of K (Muse's 6656x4096 attention output), where the wide rule used two.
        pipeline = stages < 8 ? 2 : 3;
    }
    return {splits, pipeline};
}

template <int NT, int Stages, typename Out>
void launch_tile(dim3 grid, const std::uint8_t* w, const std::int8_t* xq, const float2* xs,
                 Out* out, int n, int k, int t, bool residual, float* sums, cudaStream_t stream) {
    using C             = ConfigFor<NT>;
    constexpr int bytes = Stages * C::template kStageBytes<NT>;
    static_assert(bytes <= 99 * 1024, "a tile's stages fit one SM's shared memory");
    static_assert(C::kGroups * C::kPairs * C::kWarpRows * 16 * sizeof(float) <= bytes,
                  "the partial sums reuse the stage buffers");
    // Above 48 KB of dynamic shared memory a kernel must opt in, per function and device (the
    // lambda's type is this instantiation's own, so configure_cuda_device_once keys it per NT and
    // Stages as well).
    configure_cuda_device_once([] {
        return cudaFuncSetAttribute(q4k_small_t_tile_kernel<NT, Stages, Out>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    bytes);
    });
    q4k_small_t_tile_kernel<NT, Stages, Out>
        <<<grid, C::kThreads, bytes, stream>>>(w, xq, xs, out, n, k, t, residual, sums);
}

template <int NT, typename Out>
void launch_planned(const std::uint8_t* w, const std::int8_t* xq, const float2* xs, Out* out, int n,
                    int k, int t, bool residual, WorkspaceArena& workspace, cudaStream_t stream) {
    using C             = ConfigFor<NT>;
    const TilePlan plan = tile_plan<NT>(n, k);
    float* sums         = plan.splits > 1
                              ? static_cast<float*>(workspace
                                                        .alloc_bytes(static_cast<std::size_t>(plan.splits) * t *
                                                                         n * sizeof(float),
                                                                     256)
                                                        .data)
                              : nullptr;
    const dim3 grid(static_cast<unsigned>(n / C::kRows), 1, static_cast<unsigned>(plan.splits));
    if constexpr (NT >= 8) {
        launch_tile<NT, 2, Out>(grid, w, xq, xs, out, n, k, t, residual, sums, stream);
    } else {
        if (plan.stages == 2) launch_tile<NT, 2, Out>(grid, w, xq, xs, out, n, k, t, residual, sums, stream);
        else launch_tile<NT, 3, Out>(grid, w, xq, xs, out, n, k, t, residual, sums, stream);
    }
    if (plan.splits > 1) {
        q4k_small_t_reduce_kernel<Out><<<(n * t + 255) / 256, 256, 0, stream>>>(sums, out, n, t, plan.splits,
                                                                          residual);
    }
}

template <int NT, int Stages>
void launch_group_tile(const Q4kSmallTGroupTileParams<__nv_bfloat16>& params,
                       const std::int8_t* xq, const float2* xs, int k, int t, int total_blocks,
                       cudaStream_t stream) {
    using C             = ConfigFor<NT>;
    constexpr int bytes = Stages * C::template kStageBytes<NT>;
    static_assert(bytes <= 99 * 1024, "a tile stages fit one SM shared memory");
    static_assert(C::kGroups * C::kPairs * C::kWarpRows * 16 * sizeof(float) <= bytes,
                  "the partial sums reuse the stage buffers");
    configure_cuda_device_once([] {
        return cudaFuncSetAttribute(q4k_small_t_group_tile_kernel<NT, Stages, __nv_bfloat16>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    });
    q4k_small_t_group_tile_kernel<NT, Stages, __nv_bfloat16>
        <<<static_cast<unsigned>(total_blocks), C::kThreads, bytes, stream>>>(params, xq, xs, k, t);
}

template <int NT>
void launch_group_planned(const Q4kSmallTGroupTileParams<__nv_bfloat16>& params,
                          const std::int8_t* xq, const float2* xs, int k, int t,
                          int total_blocks, int stages, cudaStream_t stream) {
    if constexpr (NT >= 8) {
        launch_group_tile<NT, 2>(params, xq, xs, k, t, total_blocks, stream);
    } else if (stages == 2) {
        launch_group_tile<NT, 2>(params, xq, xs, k, t, total_blocks, stream);
    } else {
        launch_group_tile<NT, 3>(params, xq, xs, k, t, total_blocks, stream);
    }
}

int tile_columns(std::int32_t t) { return t <= 8 ? 1 : (t <= 16 ? 2 : (t <= 32 ? 4 : 8)); }

int splits_for(std::int32_t n, std::int32_t k, std::int32_t t) {
    switch (tile_columns(t)) {
    case 1: return tile_plan<1>(n, k).splits;
    case 2: return tile_plan<2>(n, k).splits;
    case 4: return tile_plan<4>(n, k).splits;
    default: return tile_plan<8>(n, k).splits;
    }
}

} // namespace

std::size_t ggml_q4k_small_t_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t t) {
    // The codes, the (d, d * sum) pairs and the K splits' FP32 sums, each from its own 256-byte
    // aligned allocation (and its slack). The splits depend on the configuration, so the sums take
    // the larger of the widest call and the widest narrow-configuration call.
    const std::size_t codes = static_cast<std::size_t>(t) * k;
    const std::size_t pairs = static_cast<std::size_t>(t) * (k / 32) * sizeof(float2);
    std::size_t sums        = 0;
    for (const std::int32_t width : {std::min<std::int32_t>(t, 16), t}) {
        const int splits = splits_for(n, k, width);
        if (splits > 1) sums = std::max(sums, static_cast<std::size_t>(splits) * width * n * sizeof(float));
    }
    return (codes + 255) / 256 * 256 + (pairs + 255) / 256 * 256 + (sums + 255) / 256 * 256 + 768;
}

bool ggml_q4k_small_t_supported(std::int32_t n, std::int32_t k, std::int32_t t) {
    static_assert([] {
        for (const auto& shape : kGgmlQ4kSmallTShapes) {
            if (shape.n % ConfigFor<2>::kRows != 0 || shape.k % 512 != 0) { return false; }
        }
        return true;
    }(), "every small-T shape is whole 64-row tiles of whole two-block stages");
    if (t < 2 || t > kGgmlQ4kSmallTMaxTokens || !ggml_q4k_small_t_registered(n, k)) { return false; }
    // Beyond 16 columns the tiles are 128 rows: the vocabulary head (1578.5 of them) keeps MMQ there.
    return t <= 16 || (n % ConfigFor<4>::kRows == 0 && n % ConfigFor<8>::kRows == 0);
}

template <typename Out>
void ggml_q4k_small_t_launch_impl(const std::uint8_t* w, const __nv_bfloat16* x, Out* out,
                                  std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                                  WorkspaceArena& workspace, cudaStream_t stream) {
    if (!ggml_q4k_small_t_supported(n, k, t)) {
        throw std::invalid_argument("ggml Q4_K small-T linear: unsupported shape");
    }
    auto scope = workspace.scope();
    auto* xq   = static_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t) * k, 256).data);
    auto* xs   = static_cast<float2*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t) * (k / 32) * sizeof(float2), 256).data);
    const int groups = t * (k / 32);
    q4k_small_t_quantize_kernel<<<(groups + kQuantThreads - 1) / kQuantThreads, kQuantThreads, 0,
                                  stream>>>(x, groups, xq, xs);
    switch (tile_columns(t)) {
    case 1: launch_planned<1, Out>(w, xq, xs, out, n, k, t, residual, workspace, stream); break;
    case 2: launch_planned<2, Out>(w, xq, xs, out, n, k, t, residual, workspace, stream); break;
    case 4: launch_planned<4, Out>(w, xq, xs, out, n, k, t, residual, workspace, stream); break;
    default: launch_planned<8, Out>(w, xq, xs, out, n, k, t, residual, workspace, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_q4k_small_t_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                             std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                             WorkspaceArena& workspace, cudaStream_t stream) {
    ggml_q4k_small_t_launch_impl(w, x, out, n, k, t, residual, workspace, stream);
}

void ggml_q4k_small_t_launch_fp32(const std::uint8_t* w, const __nv_bfloat16* x, float* out,
                                  std::int32_t n, std::int32_t k, std::int32_t t,
                                  WorkspaceArena& workspace, cudaStream_t stream) {
    ggml_q4k_small_t_launch_impl(w, x, out, n, k, t, false, workspace, stream);
}

bool ggml_q4k_small_t_group_supported(const GgmlQ4kSmallTGroupEntry* entries, std::int32_t count,
                                      std::int32_t k, std::int32_t t) {
    if (entries == nullptr || count <= 0 || k <= 0 || t < 2 || t > kGgmlQ4kSmallTMaxTokens) {
        return false;
    }
    for (std::int32_t i = 0; i < count; ++i) {
        const Weight* weight = entries[i].weight;
        if (weight == nullptr || entries[i].out == nullptr || weight->qtype != QType::GGML_Q4_K ||
            weight->k != k || weight->qdata == nullptr ||
            !ggml_q4k_small_t_supported(weight->n, k, t)) {
            return false;
        }
    }
    return true;
}

std::size_t ggml_q4k_small_t_group_workspace_bytes(const GgmlQ4kSmallTGroupEntry* entries,
                                                   std::int32_t count, std::int32_t k,
                                                   std::int32_t t) {
    if (!ggml_q4k_small_t_group_supported(entries, count, k, t)) {
        throw std::invalid_argument("ggml Q4_K small-T group: unsupported group");
    }
    // One shared activation quantisation plus every entry's K-split sums, which stay live until
    // the combined tile kernel has finished and the per-entry reductions run.
    const auto align256 = [](std::size_t v) { return (v + 255) / 256 * 256; };
    std::size_t capacity = align256(static_cast<std::size_t>(t) * k) +
                           align256(static_cast<std::size_t>(t) * (k / 32) * sizeof(float2));
    for (std::int32_t i = 0; i < count; ++i) {
        const int splits = splits_for(entries[i].weight->n, k, t);
        if (splits > 1) {
            capacity += align256(static_cast<std::size_t>(splits) * t * entries[i].weight->n *
                                 sizeof(float));
        }
    }
    return capacity + static_cast<std::size_t>(count + 2) * 256;
}

void ggml_q4k_small_t_group_launch(const __nv_bfloat16* x,
                                   const GgmlQ4kSmallTGroupEntry* entries, std::int32_t count,
                                   std::int32_t k, std::int32_t t, WorkspaceArena& workspace,
                                   cudaStream_t stream) {
    if (x == nullptr || !ggml_q4k_small_t_group_supported(entries, count, k, t)) {
        throw std::invalid_argument("ggml Q4_K small-T group: unsupported group");
    }
    auto scope = workspace.scope();
    auto* xq   = static_cast<std::int8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t) * k, 256).data);
    auto* xs = static_cast<float2*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t) * (k / 32) * sizeof(float2), 256).data);
    const int groups = t * (k / 32);
    q4k_small_t_quantize_kernel<<<(groups + kQuantThreads - 1) / kQuantThreads, kQuantThreads, 0,
                                  stream>>>(x, groups, xq, xs);
    const int columns = tile_columns(t);
    TilePlan plans[4];
    bool flat_ok = count <= 4;
    int stages = 0;
    for (std::int32_t i = 0; i < count; ++i) {
        const int n = entries[i].weight->n;
        switch (columns) {
        case 1: plans[i] = tile_plan<1>(n, k); break;
        case 2: plans[i] = tile_plan<2>(n, k); break;
        case 4: plans[i] = tile_plan<4>(n, k); break;
        default: plans[i] = tile_plan<8>(n, k); break;
        }
        if (i == 0) stages = plans[i].stages;
        else if (plans[i].stages != stages) flat_ok = false;
    }
    if (flat_ok) {
        Q4kSmallTGroupTileParams<__nv_bfloat16> params{};
        params.count = count;
        int total_blocks = 0;
        for (std::int32_t i = 0; i < count; ++i) {
            const int n = entries[i].weight->n;
            const int splits = plans[i].splits;
            const int tiles = n / (columns <= 2 ? ConfigFor<2>::kRows
                                                : (columns <= 4 ? ConfigFor<4>::kRows
                                                                : ConfigFor<8>::kRows));
            params.w[i]      = static_cast<const std::uint8_t*>(entries[i].weight->qdata);
            params.out[i]    = entries[i].out;
            params.n[i]      = n;
            params.splits[i] = splits;
            params.offsets[i] = total_blocks;
            params.sums[i]   = splits > 1
                                   ? static_cast<float*>(workspace
                                                             .alloc_bytes(static_cast<std::size_t>(splits) * t *
                                                                              n * sizeof(float),
                                                                          256)
                                                             .data)
                                   : nullptr;
            total_blocks += tiles * splits;
        }
        params.offsets[count] = total_blocks;
        switch (columns) {
        case 1: launch_group_planned<1>(params, xq, xs, k, t, total_blocks, stages, stream); break;
        case 2: launch_group_planned<2>(params, xq, xs, k, t, total_blocks, stages, stream); break;
        case 4: launch_group_planned<4>(params, xq, xs, k, t, total_blocks, stages, stream); break;
        default: launch_group_planned<8>(params, xq, xs, k, t, total_blocks, stages, stream); break;
        }
        for (std::int32_t i = 0; i < count; ++i) {
            if (plans[i].splits > 1) {
                q4k_small_t_reduce_kernel<__nv_bfloat16>
                    <<<(params.n[i] * t + 255) / 256, 256, 0, stream>>>(
                        params.sums[i], params.out[i], params.n[i], t, plans[i].splits, false);
            }
        }
    } else {
        for (std::int32_t i = 0; i < count; ++i) {
            auto entry_scope = workspace.scope();
            const Weight& weight = *entries[i].weight;
            const auto* wdata    = static_cast<const std::uint8_t*>(weight.qdata);
            switch (columns) {
            case 1:
                launch_planned<1, __nv_bfloat16>(wdata, xq, xs, entries[i].out, weight.n, k, t,
                                                 false, workspace, stream);
                break;
            case 2:
                launch_planned<2, __nv_bfloat16>(wdata, xq, xs, entries[i].out, weight.n, k, t,
                                                 false, workspace, stream);
                break;
            case 4:
                launch_planned<4, __nv_bfloat16>(wdata, xq, xs, entries[i].out, weight.n, k, t,
                                                 false, workspace, stream);
                break;
            default:
                launch_planned<8, __nv_bfloat16>(wdata, xq, xs, entries[i].out, weight.n, k, t,
                                                 false, workspace, stream);
                break;
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// Fused small-T Q4_K SwiGLU: the gate/up parent [2 * output_rows, k] is read once; gate and up
// accumulators share each staged activation tile, and the final reduction rounds gate/up to BF16
// and writes silu(gate) * up exactly as the separate linear + silu_mul pair does (same bits).
// Used for decode/verify widths 2..16 (NT 1..2).
template <int NT, int Stages>
__device__ __forceinline__ void q4k_small_t_swiglu_tile_body(
    const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
    const float2* __restrict__ xs, __nv_bfloat16* __restrict__ out, int output_rows, int k,
    int t, int row_tile, unsigned char* __restrict__ tile_bytes) {
    using C                    = ConfigFor<NT>;
    constexpr int kStageBlocks = C::kRowBytes / kBlockBytes;
    constexpr int M            = C::kMTiles;
    constexpr int kCols        = 8 * NT;
    constexpr int kHalfBytes   = C::kWeightBytes;
    constexpr int kStage       = 2 * kHalfBytes + 8 * NT * (C::kCodeStride + C::kScaleStride);
    constexpr int kCodesAt     = 2 * kHalfBytes;
    constexpr int kScalesAt    = kCodesAt + kCols * C::kCodeStride;
    constexpr int kRowChunks   = C::kRowBytes / 16;
    constexpr int kWeightHalf  = C::kRows * kRowChunks;
    constexpr int kCodeChunks  = kCols * C::kCodeBytes / 16;
    constexpr int kScaleChunks = kCols * C::kScaleBytes / 16;
    constexpr int kAllChunks   = 2 * kWeightHalf + kCodeChunks + kScaleChunks;
    constexpr int kChunks      = (kAllChunks + C::kThreads - 1) / C::kThreads;

    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, l = lane % 4;
    const int group = warp / C::kPairs, gw = warp % C::kPairs;
    const int row0   = row_tile * C::kRows;
    const int blocks = k / 256;
    const int groups = k / 32;
    const int all_stages = blocks / kStageBlocks;
    const int first      = 0;
    const int stages     = all_stages;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * kBlockBytes;

    const std::uint8_t* chunk_src[kChunks];
    int chunk_dst[kChunks], chunk_step[kChunks], chunk_bytes[kChunks];
    bool chunk_live[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        int chunk     = static_cast<int>(threadIdx.x) + C::kThreads * c;
        chunk_live[c] = chunk < kAllChunks;
        if (!chunk_live[c]) chunk = 0;
        if (chunk < 2 * kWeightHalf) {
            const int half = chunk / kWeightHalf;
            const int e    = chunk - half * kWeightHalf;
            const int r = e / kRowChunks, o = 16 * (e % kRowChunks);
            const std::size_t weight_row =
                static_cast<std::size_t>(half * output_rows + row0 + r);
            chunk_src[c]  = w + weight_row * row_bytes +
                           static_cast<std::size_t>(first) * C::kRowBytes + o;
            chunk_dst[c]   = half * kHalfBytes + r * C::kRowStride + o;
            chunk_step[c]  = C::kRowBytes;
            chunk_bytes[c] = 16;
        } else if (chunk < 2 * kWeightHalf + kCodeChunks) {
            const int e = chunk - 2 * kWeightHalf;
            const int col = e / (C::kCodeBytes / 16), o = 16 * (e % (C::kCodeBytes / 16));
            const int live = min(col, t - 1);
            chunk_src[c]  = reinterpret_cast<const std::uint8_t*>(xq) +
                           static_cast<std::size_t>(live) * k +
                           static_cast<std::size_t>(first) * C::kCodeBytes + o;
            chunk_dst[c]   = kCodesAt + col * C::kCodeStride + o;
            chunk_step[c]  = C::kCodeBytes;
            chunk_bytes[c] = col < t ? 16 : 0;
        } else {
            const int e = chunk - 2 * kWeightHalf - kCodeChunks;
            const int col = e / (C::kScaleBytes / 16), o = 16 * (e % (C::kScaleBytes / 16));
            const int live = min(col, t - 1);
            chunk_src[c]  = reinterpret_cast<const std::uint8_t*>(xs +
                               static_cast<std::size_t>(live) * groups) +
                           static_cast<std::size_t>(first) * C::kScaleBytes + o;
            chunk_dst[c]   = kScalesAt + col * C::kScaleStride + o;
            chunk_step[c]  = C::kScaleBytes;
            chunk_bytes[c] = col < t ? 16 : 0;
        }
    }
    const auto issue = [&](int stage) {
        unsigned char* dst = tile_bytes + (stage % Stages) * kStage;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            if (chunk_live[c]) {
                ops::cp_async_zfill<16, Cache::cg>(
                    dst + chunk_dst[c],
                    chunk_src[c] + static_cast<std::size_t>(stage) * chunk_step[c],
                    chunk_bytes[c]);
            }
        }
    };

    float acc_g[NT][M][4], acc_u[NT][M][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc_g[nt][m][i] = acc_u[nt][m][i] = 0.0F;

#pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        if (s < stages) issue(s);
        cp_commit();
    }
    const int local_block = gw / 4, j = gw % 4;
    const int sub_local   = 8 * local_block + 2 * j;
    for (int s = 0; s < stages; ++s) {
        cp_wait<Stages - 2>();
        __syncthreads();
        if (s + Stages - 1 < stages) issue(s + Stages - 1);
        cp_commit();

        const unsigned char* stage = tile_bytes + (s % Stages) * kStage;
        const unsigned char* base_g =
            stage + group * C::kWarpRows * C::kRowStride + local_block * kBlockBytes;
        const unsigned char* base_u = base_g + kHalfBytes;

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int b[2][2];
            float2 cols[2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint2 v = *reinterpret_cast<const uint2*>(
                    stage + kCodesAt + (8 * nt + g) * C::kCodeStride + 32 * (sub_local + h) +
                    8 * l);
                b[h][0] = static_cast<int>(v.x);
                b[h][1] = static_cast<int>(v.y);
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float4 v = *reinterpret_cast<const float4*>(
                    stage + kScalesAt + (8 * nt + 2 * l + c) * C::kScaleStride + 8 * sub_local);
                cols[0][c] = make_float2(v.x, v.y);
                cols[1][c] = make_float2(v.z, v.w);
            }
            const auto compute_weight = [&](const unsigned char* base,
                                            float (&acc)[NT][M][4]) {
                int a[M][2][4];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    uint2 codes[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        codes[h] = *reinterpret_cast<const uint2*>(
                            base + (16 * m + 8 * h + g) * C::kRowStride + 16 + 32 * j + 8 * l);
                    }
#pragma unroll
                    for (int sb = 0; sb < 2; ++sb) {
                        const int shift = 4 * sb;
                        a[m][sb][0] = static_cast<int>((codes[0].x >> shift) & 0x0F0F0F0FU);
                        a[m][sb][1] = static_cast<int>((codes[1].x >> shift) & 0x0F0F0F0FU);
                        a[m][sb][2] = static_cast<int>((codes[0].y >> shift) & 0x0F0F0F0FU);
                        a[m][sb][3] = static_cast<int>((codes[1].y >> shift) & 0x0F0F0F0FU);
                    }
                }
                float own_scale[2], own_offset[2];
                pair_scales(*reinterpret_cast<const uint4*>(
                                base + (lane % C::kWarpRows) * C::kRowStride),
                            j, own_scale, own_offset);
                float scale[M][2][2], offset[M][2][2];
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int sb = 0; sb < 2; ++sb) {
                            scale[m][h][sb]  = __shfl_sync(0xFFFFFFFFU, own_scale[sb], 16 * m + 8 * h + g);
                            offset[m][h][sb] = __shfl_sync(0xFFFFFFFFU, own_offset[sb], 16 * m + 8 * h + g);
                        }
                compute_tile(a, scale, offset, b, cols, acc[nt]);
            };
            compute_weight(base_g, acc_g);
            compute_weight(base_u, acc_u);
        }
    }
    cp_wait<0>();
    __syncthreads();

    constexpr int kChunkCols = kCols; // NT <= 2: one reduction chunk
    constexpr std::size_t kPartialFloats =
        static_cast<std::size_t>(C::kGroups) * C::kPairs * C::kWarpRows * kChunkCols;
    static_assert(2 * kPartialFloats * sizeof(float) <= Stages * kStage);
    auto* partial_g = reinterpret_cast<float(*)[C::kPairs][C::kWarpRows][kChunkCols]>(tile_bytes);
    auto* partial_u = reinterpret_cast<float(*)[C::kPairs][C::kWarpRows][kChunkCols]>(
        tile_bytes + kPartialFloats * sizeof(float));
#pragma unroll
    for (int ct = 0; ct < NT; ++ct)
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = 16 * m + 8 * (i >> 1) + g;
                const int cc = 8 * ct + 2 * l + (i & 1);
                partial_g[group][gw][rr][cc] = acc_g[ct][m][i];
                partial_u[group][gw][rr][cc] = acc_u[ct][m][i];
            }
    __syncthreads();
    for (int e = static_cast<int>(threadIdx.x); e < C::kRows * kCols; e += C::kThreads) {
        const int r = e / kCols, c = e % kCols;
        if (c >= t) continue;
        const int rg = r / C::kWarpRows, rr = r % C::kWarpRows;
        float sg = 0.0F, su = 0.0F;
#pragma unroll
        for (int v = 0; v < C::kPairs; ++v) {
            sg += partial_g[rg][v][rr][c];
            su += partial_u[rg][v][rr][c];
        }
        const __nv_bfloat16 gb = __float2bfloat16_rn(sg);
        const __nv_bfloat16 ub = __float2bfloat16_rn(su);
        const float gf = __bfloat162float(gb), uf = __bfloat162float(ub);
        out[static_cast<std::size_t>(c) * output_rows + row0 + r] =
            __float2bfloat16_rn(silu(gf) * uf);
    }
}

template <int NT, int Stages>
__global__ void __launch_bounds__(ConfigFor<NT>::kThreads, 1)
    q4k_small_t_swiglu_kernel(const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
                              const float2* __restrict__ xs, __nv_bfloat16* __restrict__ out,
                              int output_rows, int k, int t) {
    extern __shared__ __align__(16) unsigned char tile_bytes[];
    q4k_small_t_swiglu_tile_body<NT, Stages>(w, xq, xs, out, output_rows, k, t,
                                             static_cast<int>(blockIdx.x), tile_bytes);
}

template <int NT>
void launch_swiglu(const std::uint8_t* w, const std::int8_t* xq, const float2* xs,
                   __nv_bfloat16* out, int output_rows, int k, int t, cudaStream_t stream) {
    using C                    = ConfigFor<NT>;
    constexpr int kStageBytes  = 2 * C::kWeightBytes + 8 * NT * (C::kCodeStride + C::kScaleStride);
    constexpr int kSharedBytes = 2 * kStageBytes;
    static_assert(kSharedBytes <= kMaxDynamicSharedBytes);
    configure_cuda_device_once([] {
        return cudaFuncSetAttribute(q4k_small_t_swiglu_kernel<NT, 2>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
    });
    const dim3 grid(static_cast<unsigned>(output_rows / C::kRows), 1, 1);
    q4k_small_t_swiglu_kernel<NT, 2>
        <<<grid, C::kThreads, kSharedBytes, stream>>>(w, xq, xs, out, output_rows, k, t);
}

bool ggml_q4k_small_t_swiglu_supported(const Weight& weight, std::int32_t t) {
    if (weight.qtype != QType::GGML_Q4_K || weight.layout != QuantLayout::GgmlBlocks ||
        weight.ndim != 2 || weight.qdata == nullptr || weight.scales != nullptr ||
        weight.qhigh != nullptr || weight.n <= 0 || weight.n % 2 != 0 || weight.k <= 0 ||
        weight.k % 512 != 0 || weight.shape[0] != weight.n || weight.shape[1] != weight.k ||
        weight.padded_shape[0] != weight.n || weight.padded_shape[1] != weight.k ||
        reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 != 0) {
        return false;
    }
    if (t < 2 || t > 16 || !ggml_q4k_small_t_supported(weight.n, weight.k, t)) { return false; }
    const int output_rows = weight.n / 2;
    if (tile_columns(t) > 2) { return false; }
    const int c_rows = ConfigFor<2>::kRows;
    if (output_rows % c_rows != 0) { return false; }
    const TilePlan plan = tile_columns(t) == 1 ? tile_plan<1>(output_rows, weight.k)
                                                : tile_plan<2>(output_rows, weight.k);
    return plan.splits == 1;
}

std::size_t ggml_q4k_small_t_swiglu_workspace_bytes(const Weight& weight, std::int32_t t) {
    if (!ggml_q4k_small_t_swiglu_supported(weight, t)) {
        throw std::invalid_argument("ggml Q4_K small-T SwiGLU: unsupported shape or width");
    }
    const std::size_t codes = static_cast<std::size_t>(t) * weight.k;
    const std::size_t pairs = static_cast<std::size_t>(t) * (weight.k / 32) * sizeof(float2);
    return (codes + 255) / 256 * 256 + (pairs + 255) / 256 * 256 + 768;
}

void ggml_q4k_small_t_swiglu_launch(const std::uint8_t* w, const __nv_bfloat16* x,
                                    __nv_bfloat16* out, std::int32_t gate_up_n, std::int32_t k,
                                    std::int32_t t, WorkspaceArena& workspace,
                                    cudaStream_t stream) {
    if (w == nullptr || x == nullptr || out == nullptr || t < 2 || t > 16 ||
        !ggml_q4k_small_t_supported(gate_up_n, k, t)) {
        throw std::invalid_argument("ggml Q4_K small-T SwiGLU: unsupported call");
    }
    const int output_rows = gate_up_n / 2;
    auto scope = workspace.scope();
    auto* xq   = static_cast<std::int8_t*>(workspace.alloc_bytes(
        static_cast<std::size_t>(t) * k, 256).data);
    auto* xs = static_cast<float2*>(workspace.alloc_bytes(
        static_cast<std::size_t>(t) * (k / 32) * sizeof(float2), 256).data);
    const int groups = t * (k / 32);
    q4k_small_t_quantize_kernel<<<(groups + kQuantThreads - 1) / kQuantThreads, kQuantThreads, 0,
                                  stream>>>(x, groups, xq, xs);
    if (tile_columns(t) == 1) {
        launch_swiglu<1>(w, xq, xs, out, output_rows, k, t, stream);
    } else {
        launch_swiglu<2>(w, xq, xs, out, output_rows, k, t, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
