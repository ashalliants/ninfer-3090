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

constexpr int kWarps        = 8;  // per row group
constexpr int kRowsPerCta   = 32; // per row group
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

// The activation codes and (d, d * sum) pairs of a sub-block pair, for every column tile.
template <int NT>
struct Activations {
    int b[NT][2][2];     // [tile][sub-block][register]
    float2 xs[NT][2][2]; // [tile][sub-block][column 2 l / 2 l + 1]
};

// One sub-block pair of a lane's four rows: the stage's codes, the rows' d * sc and dmin * m
// ([m tile][row half][sub-block]) and the activations, in the GEMV's FP32 order.
template <int NT>
__device__ __forceinline__ void compute_pair(const uint2 (&codes)[2][2], const float (&scale)[2][2][2],
                                             const float (&offset)[2][2][2], const Activations<NT>& act,
                                             float (&acc)[2][NT][4]) {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int shift = 4 * s;
            const int a[4]  = {
                static_cast<int>((codes[m][0].x >> shift) & 0x0F0F0F0FU),
                static_cast<int>((codes[m][1].x >> shift) & 0x0F0F0F0FU),
                static_cast<int>((codes[m][0].y >> shift) & 0x0F0F0F0FU),
                static_cast<int>((codes[m][1].y >> shift) & 0x0F0F0F0FU),
            };
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int c[4];
                mma_s8_fresh(c, a, act.b[nt][s][0], act.b[nt][s][1]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int h      = i >> 1;
                    const float2 col = act.xs[nt][s][i & 1];
                    acc[m][nt][i] += scale[m][h][s] * (col.x * static_cast<float>(c[i]));
                    acc[m][nt][i] -= offset[m][h][s] * col.y;
                }
            }
        }
}

// A stage is two Q4_K blocks of K: the CTA's 64 rows of weights, and every column's activation
// codes and (d, d * sum) pairs for those 512 values, all cp.async copies issued Stages - 1 stages
// ahead. Measured on an RTX 3090 at Muse Glimmer's shapes, against a 32-row CTA that loaded the
// activations from L2 into registers one stage ahead: with 32 rows a CTA reads as many activation
// bytes per stage as weight bytes, and at 16 columns that wait (ncu's long scoreboard) left the
// kernel latency-bound (gate_up 219 us, 682 GB/s; now 198 us, 757 GB/s; 8 columns 194 -> 186 us).
constexpr int kStageBlocks   = 2;
constexpr int kStageRowBytes = kStageBlocks * kBlockBytes; // 288
constexpr int kTileGroups      = 2;
constexpr int kTileRows        = kTileGroups * kRowsPerCta;       // 64
constexpr int kTileWarps       = kTileGroups * kWarps;            // 16
constexpr int kTileThreads     = kTileWarps * 32;                 // 512
constexpr int kTileWeightBytes = kTileRows * kStageRowBytes;      // 18432
constexpr int kTileSubBlocks   = 8 * kStageBlocks;                // 16 per stage
// A column's codes for a stage are 512 bytes; 32 more of padding put the eight columns a quad
// group reads (lane g takes column g) on different banks.
constexpr int kTileCodeBytes   = 32 * kTileSubBlocks;             // 512
constexpr int kTileCodeStride  = kTileCodeBytes + 32;             // 544
constexpr int kTileScaleBytes  = kTileSubBlocks * 8;              // 128: one float2 per sub-block
// 16 more put the four columns a lane quad reads (2 l, 2 l + 1 of each tile) on different banks.
constexpr int kTileScaleStride = kTileScaleBytes + 16;            // 144

template <int NT>
inline constexpr int kTileStageBytes = kTileWeightBytes + 8 * NT * (kTileCodeStride + kTileScaleStride);

template <int NT, int Stages>
__global__ void __launch_bounds__(kTileThreads, 1)
    q4k_small_t_tile_kernel(const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
                            const float2* __restrict__ xs, __nv_bfloat16* __restrict__ out, int n,
                            int k, int t, bool residual, float* __restrict__ split_sums) {
    constexpr int kCols        = 8 * NT;
    constexpr int kStage       = kTileStageBytes<NT>;
    constexpr int kCodesAt     = kTileWeightBytes;
    constexpr int kScalesAt    = kCodesAt + kCols * kTileCodeStride;
    constexpr int kWeightChunks = kTileWeightBytes / 16;          // 1152
    constexpr int kCodeChunks   = kCols * kTileCodeBytes / 16;    // 32 per column
    constexpr int kScaleChunks  = kCols * kTileScaleBytes / 16;   // 8 per column
    constexpr int kAllChunks    = kWeightChunks + kCodeChunks + kScaleChunks;
    constexpr int kChunks       = (kAllChunks + kTileThreads - 1) / kTileThreads;
    extern __shared__ __align__(16) unsigned char tile_bytes[];

    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int g = lane / 4, l = lane % 4;
    const int group = warp / kWarps, gw = warp % kWarps;
    const int row0   = static_cast<int>(blockIdx.x) * kTileRows;
    const int blocks = k / 256;
    const int all_stages = blocks / kStageBlocks;
    const int split      = static_cast<int>(blockIdx.z);
    const int first      = split * all_stages / static_cast<int>(gridDim.z);
    const int stages     = (split + 1) * all_stages / static_cast<int>(gridDim.z) - first;
    const int groups = k / 32;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * kBlockBytes;

    // This thread's chunks (chunk threadIdx.x + kTileThreads c), addressed once: a stage moves a
    // weight chunk kStageRowBytes along its row, a code chunk kTileCodeBytes along its column and
    // a scale chunk kTileSubBlocks pairs along its column. A column past t is zero-filled without
    // a read (its sums are never stored): copying a live column there sent every CTA's dead
    // columns to the same L2 lines, and 9 columns ran a third slower than 16.
    const std::uint8_t* chunk_src[kChunks];
    int chunk_dst[kChunks], chunk_step[kChunks], chunk_bytes[kChunks];
    bool chunk_live[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        int chunk     = static_cast<int>(threadIdx.x) + kTileThreads * c;
        chunk_live[c] = chunk < kAllChunks;
        if (!chunk_live[c]) chunk = 0;
        if (chunk < kWeightChunks) {
            const int r = chunk / (kStageRowBytes / 16), o = 16 * (chunk % (kStageRowBytes / 16));
            chunk_src[c]  = w + static_cast<std::size_t>(row0 + r) * row_bytes +
                           static_cast<std::size_t>(first) * kStageRowBytes + o;
            chunk_dst[c]   = r * kStageRowBytes + o;
            chunk_step[c]  = kStageRowBytes;
            chunk_bytes[c] = 16;
        } else if (chunk < kWeightChunks + kCodeChunks) {
            const int e = chunk - kWeightChunks;
            const int col = e / (kTileCodeBytes / 16), o = 16 * (e % (kTileCodeBytes / 16));
            const int live = min(col, t - 1);
            chunk_src[c]  = reinterpret_cast<const std::uint8_t*>(xq) + static_cast<std::size_t>(live) * k +
                           static_cast<std::size_t>(first) * kTileCodeBytes + o;
            chunk_dst[c]   = kCodesAt + col * kTileCodeStride + o;
            chunk_step[c]  = kTileCodeBytes;
            chunk_bytes[c] = col < t ? 16 : 0;
        } else {
            const int e = chunk - kWeightChunks - kCodeChunks;
            const int col = e / (kTileScaleBytes / 16), o = 16 * (e % (kTileScaleBytes / 16));
            const int live = min(col, t - 1);
            chunk_src[c]  = reinterpret_cast<const std::uint8_t*>(xs + static_cast<std::size_t>(live) * groups) +
                           static_cast<std::size_t>(first) * kTileScaleBytes + o;
            chunk_dst[c]   = kScalesAt + col * kTileScaleStride + o;
            chunk_step[c]  = kTileScaleBytes;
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

    float acc[2][NT][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nt][i] = 0.0F;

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
        const unsigned char* base  = stage + group * kRowsPerCta * kStageRowBytes + local_block * kBlockBytes;
        Activations<NT> act;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint2 v = *reinterpret_cast<const uint2*>(stage + kCodesAt + (8 * nt + g) * kTileCodeStride +
                                                                32 * (sub_local + h) + 8 * l);
                act.b[nt][h][0] = static_cast<int>(v.x);
                act.b[nt][h][1] = static_cast<int>(v.y);
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float4 v = *reinterpret_cast<const float4*>(
                    stage + kScalesAt + (8 * nt + 2 * l + c) * kTileScaleStride + 8 * sub_local);
                act.xs[nt][0][c] = make_float2(v.x, v.y);
                act.xs[nt][1][c] = make_float2(v.z, v.w);
            }
        }
        uint2 codes[2][2];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                codes[m][h] = *reinterpret_cast<const uint2*>(base + (16 * m + 8 * h + g) * kStageRowBytes +
                                                              16 + 32 * j + 8 * l);
            }
        float own_scale[2], own_offset[2];
        // Lane L decodes row L's header (rows L and L + 8 share banks, so a quad taking its own four
        // rows conflicted four ways) and each lane fetches its four rows' scales from their lanes.
        pair_scales(*reinterpret_cast<const uint4*>(base + lane * kStageRowBytes), j, own_scale, own_offset);
        float scale[2][2][2], offset[2][2][2];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    scale[m][h][sb]  = __shfl_sync(0xFFFFFFFFU, own_scale[sb], 16 * m + 8 * h + g);
                    offset[m][h][sb] = __shfl_sync(0xFFFFFFFFU, own_offset[sb], 16 * m + 8 * h + g);
                }
        compute_pair(codes, scale, offset, act, acc);
    }
    cp_wait<0>();
    __syncthreads();

    // The stages are free: reduce each group's warps through the same shared memory, in
    // warp order (the order of their K slices within a stage).
    auto* partial = reinterpret_cast<float(*)[kWarps][kRowsPerCta][kCols]>(tile_bytes);
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                partial[group][gw][16 * m + 8 * (i >> 1) + g][8 * nt + 2 * l + (i & 1)] = acc[m][nt][i];
    __syncthreads();
    for (int e = static_cast<int>(threadIdx.x); e < kTileRows * kCols; e += kTileThreads) {
        const int r = e / kCols, c = e % kCols;
        if (c >= t) continue;
        const int rg = r / kRowsPerCta, rr = r % kRowsPerCta;
        float sum = 0.0F;
#pragma unroll
        for (int v = 0; v < kWarps; ++v) sum += partial[rg][v][rr][c];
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

// How a shape runs, measured on an RTX 3090 at Muse Glimmer's shapes. Long K over few row tiles
// (down: 104 tiles of 39 stages) splits K for about four waves of CTAs, at least eight stages a
// split (3 splits: 135 -> 115 us at 16 columns); a split of a shorter K costs more in its reduce
// than it gains. Short K (the attention output's 8 stages) pipelines two stages, the rest three.
struct TilePlan {
    int splits;
    int stages;
};

TilePlan tile_plan(std::int32_t n, std::int32_t k) {
    const int tiles  = n / kTileRows;
    const int stages = k / 256 / kStageBlocks;
    int splits       = 1;
    if (stages >= 24) {
        while (tiles * (splits + 1) <= 4 * 82 && stages / (splits + 1) >= 8) ++splits;
    }
    return {splits, stages < 12 ? 2 : 3};
}

template <int NT, int Stages>
void launch_tile(dim3 grid, const std::uint8_t* w, const std::int8_t* xq, const float2* xs,
                 __nv_bfloat16* out, int n, int k, int t, bool residual, float* sums, cudaStream_t stream) {
    constexpr int bytes = Stages * kTileStageBytes<NT>;
    // Above 48 KB of dynamic shared memory a kernel must opt in, once per device. The
    // attribute is per function and idempotent, so setting it on every call would also be
    // correct; the flag only saves the driver call.
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(q4k_small_t_tile_kernel<NT, Stages>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        return true;
    }();
    (void)configured;
    q4k_small_t_tile_kernel<NT, Stages>
        <<<grid, kTileThreads, bytes, stream>>>(w, xq, xs, out, n, k, t, residual, sums);
}

static_assert(kTileGroups * kWarps * kRowsPerCta * 16 * sizeof(float) <= 2 * kTileStageBytes<1>,
              "the partial sums reuse the stage buffers");

} // namespace

std::size_t ggml_q4k_small_t_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t t) {
    // The codes, the (d, d * sum) pairs and the K splits' FP32 sums, each from its own 256-byte
    // aligned allocation (and its slack).
    const std::size_t codes = static_cast<std::size_t>(t) * k;
    const std::size_t pairs = static_cast<std::size_t>(t) * (k / 32) * sizeof(float2);
    const int splits        = tile_plan(n, k).splits;
    const std::size_t sums  = splits > 1 ? static_cast<std::size_t>(splits) * t * n * sizeof(float) : 0;
    return (codes + 255) / 256 * 256 + (pairs + 255) / 256 * 256 + (sums + 255) / 256 * 256 + 768;
}

bool ggml_q4k_small_t_supported(std::int32_t n, std::int32_t k, std::int32_t t) {
    static_assert([] {
        for (const auto& shape : kGgmlQ4kSmallTShapes) {
            if (shape.n % kTileRows != 0 || shape.k % (256 * kStageBlocks) != 0) { return false; }
        }
        return true;
    }(), "every small-T shape is whole 64-row tiles of whole two-block stages");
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
    auto* xs   = static_cast<float2*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t) * (k / 32) * sizeof(float2), 256).data);
    const int groups = t * (k / 32);
    q4k_small_t_quantize_kernel<<<(groups + kQuantThreads - 1) / kQuantThreads, kQuantThreads, 0,
                                  stream>>>(x, groups, xq, xs);
    const TilePlan plan = tile_plan(n, k);
    float* sums         = plan.splits > 1
                              ? static_cast<float*>(workspace
                                                        .alloc_bytes(static_cast<std::size_t>(plan.splits) * t *
                                                                         n * sizeof(float),
                                                                     256)
                                                        .data)
                              : nullptr;
    const dim3 grid(static_cast<unsigned>(n / kTileRows), 1, static_cast<unsigned>(plan.splits));
    if (t <= 8) {
        if (plan.stages == 2) launch_tile<1, 2>(grid, w, xq, xs, out, n, k, t, residual, sums, stream);
        else launch_tile<1, 3>(grid, w, xq, xs, out, n, k, t, residual, sums, stream);
    } else {
        if (plan.stages == 2) launch_tile<2, 2>(grid, w, xq, xs, out, n, k, t, residual, sums, stream);
        else launch_tile<2, 3>(grid, w, xq, xs, out, n, k, t, residual, sums, stream);
    }
    if (plan.splits > 1) {
        q4k_small_t_reduce_kernel<<<(n * t + 255) / 256, 256, 0, stream>>>(sums, out, n, t, plan.splits,
                                                                          residual);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
