// Adapted from Infernix a3edb450 src/ops/hyper_connection/hyper_connection_mix_fused.cu
// (Apache-2.0).
// Adapted from Basalt 8d73a39 src/kernels/cuda/hc_fused.cu (MIT, third_party/basalt/LICENSE).
// Modified for NInfer-3090: BF16 contiguous weights (Infernix's Q8 codec is dropped; Basalt's int8
// copies take its place, below), its no-L1-allocate weight load kept private to the Op
// (hyper_connection_mix_kernels.cuh), the norm weight is the stored FP32 multiplier
// (Rn = R * inv * w), and the namespaces and includes are NInfer's. Re-fitted to the
// RTX 3090's 82 SMs: K1a stages 4 columns per pass (40 KiB) at two CTAs per SM, and K1b spreads a
// warp's S * rank / 8 W_up chunks over all lanes (5 per lane at rank 320, where Infernix's layout
// left 24 of 32 lanes idle on the second chunk) at two 512-thread CTAs per SM, so each kernel's
// 164 / 160 CTAs run in one wave instead of two. K1b's summation order changes accordingly.
//
// The fused route of hyper_connection_mix: two kernels instead of norm, the down projection,
// gates, the up projection and collapse.
//
// K1a hc_down_partials: one CTA per (stream s, kDownRows rows of W_down), a row per warp. The CTA stages
// its stream's slice of R for up to 4 columns per pass, reduces each column's sum of squares in a fixed
// order (per-thread sums over its elements in index order, a warp butterfly, warps in order),
// forms Rn = R * inv * w in FP32 shared memory and computes the slice's dot products in the
// lane-chunk order (lane l owns weights k = 8l + 256m, fmaf in k order, a warp butterfly).
// Outputs: FP32 partial[s][row][t]; the row-group-0 CTA of each stream writes inv[s][t].
//
// K1b hc_up_collapse: one CTA per 16 features d, a warp per d. Every CTA sums the partials in the
// fixed order s = 0..S-1 into z, forms m = SiLU(z / S) in FP32 shared memory (CTA 0 also writes
// inject = 2 sigmoid(z[rank + s] / S)), computes the S rows (s*H + d) of W_up against m (per
// lane, each of its chunks' eight products in k order added to that stream's sum in chunk order,
// then a warp butterfly per stream), and lane 0 writes x[d] = bf16((1/S) * sum_s sigmoid(u_s) * Rn_s) with Rn_s
// formed in FP32 from R, inv and w. On Volta (kUpScatter) m is stored in two planes, the four
// butterflies are one reduce-scatter of the same pairs and the four sigmoids run on four lanes;
// the bits are the plain kernel's.
//
// No intermediate is rounded to BF16: Rn, z, m and u stay FP32. Each column is computed
// independently in a fixed order, so a column's result does not depend on how many columns share
// the call.
//
// --hc-int8 adds Int8Codec, a K1a instance over the int8 down copy: each chunk's eight codes share
// one binary16 scale and decode exactly to q * s, so the same FP32 fmaf chain runs on the
// represented weights. The BF16 instances are unchanged; the int8 K1b is in
// hyper_connection_mix_int8.cu. --hc-fused-read adds a Fold instance of the int8 K1a (the previous
// block's inject applied as the slice is read; hc_fused_read.cu).

#include "ops/hyper_connection/hyper_connection_mix_fused.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/hyper_connection/hyper_connection_mix_kernels.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams     = 4;
constexpr int kHidden      = 2560;
// Qwen4-35B-A3B's mixers have hidden 2048 (kHiddenQwen4): the BF16 kernels take the hidden size as a template
// parameter H (default kHidden), the int8 and fused-read routes included.
constexpr int kHiddenQwen4 = 2048;
constexpr int kMaxRank     = 512;
// Rows of W_down per CTA (a row per warp). Volta: 9, so Flash-Next's 324 rows x 4 streams make 144
// CTAs, one wave on 80 SMs at two per SM (8 made 164, a second wave of 4). The sums of squares
// are always taken by the first kSumThreads threads, so their order does not depend on kDownRows.
#if defined(NINFER_SM70)
constexpr int kDownRows = 9;
#else
constexpr int kDownRows = 8;
#endif
constexpr int kSumThreads = 8 * 32;
constexpr int kDownThreads = kDownRows * 32;
constexpr int kPassColumns = 4; // 40 KiB of Rn: two CTAs per SM
constexpr int kUpFeatures  = 16; // features d per CTA (a d per warp)
constexpr int kUpMinBlocks = 2; // 160 CTAs in one wave on 82 SMs
// K1b's Volta form (hc_up_collapse_kernel, Scatter). There the column loop is bound by instruction
// issue and shared-memory reads: per column, the four butterflies, lane 0's four sigmoids (an
// IEEE division each) and the lanes' two-way bank-conflicted float4 reads of m. Measured in the
// model on the V100 (Flash-Next code request, 110 calls a round): 27.2 -> 24.3 us a call, 0.32 ms a
// round. Elsewhere the plain form, not measured.
#if defined(NINFER_SM70)
constexpr bool kUpScatter = true;
#else
constexpr bool kUpScatter = false;
#endif
// Qwen4's mixers (H = 2048, rank 256 + 4 inject rows) as one wave on the V100's 80 SMs at 1 CTA/SM:
// - K1a: 13 rows/CTA -> 20 x 4 = 80 CTAs (1 wave, 416 threads/CTA); 4 columns/pass (32 KiB SMEM leaves
//   64 KiB L1 cache and keeps code size inside Volta's 12 KiB L1 I-cache; 8 columns regressed +124 ms).
// - K1b: 26 features/CTA -> 79 CTAs (1 wave, 832 threads/CTA, REG:55 STACK:0 with hoisted wv_aligned).
// Doubling CTAs to 2/SM regressed HC by +152 ms in CUPTI due to 2x redundant CTA staging/reduction traffic.
template <int H>
constexpr int kDownRowsOf = H == kHiddenQwen4 ? 13 : kDownRows;
template <int H>
constexpr int kDownThreadsOf = kDownRowsOf<H> * 32;
template <int H>
constexpr int kDownMinBlocksOf = H == kHiddenQwen4 ? 1 : 2;
template <int H>
constexpr int kPassColumnsOf = kPassColumns;
template <int H>
constexpr int kUpFeaturesOf = H == kHiddenQwen4 ? 26 : kUpFeatures;
template <int H>
constexpr int kUpThreadsOf = kUpFeaturesOf<H> * 32;
template <int H>
constexpr int kUpMinBlocksOf = H == kHiddenQwen4 ? 1 : kUpMinBlocks;
template <int H = kHidden>
constexpr std::size_t kDownSharedBytes = static_cast<std::size_t>(kPassColumnsOf<H>) * H * sizeof(float);

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

// Fixed-order block sum: warp butterflies, then the warps' sums in warp order.
template <int Threads>
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    value          = warp_sum(value);
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

// Where feature i of a column sits in K1a's shared Rn: the first four values of every 8-value chunk
// in one plane, the last four in the other, so lane l's float4 reads of chunk l are contiguous
// across the warp (16 bytes apart) instead of 32 bytes apart, a two-way bank conflict.
template <int H>
__device__ __forceinline__ int rn_slot(int i) { // i % 4 == 0
    return (i & 4) * (H / 8) + (i >> 3) * 4;
}

// Four-plane layout for 16-byte Int8Codec chunks (H == 2048): plane p = (i >> 2) & 3 at p * (H / 4),
// so a warp's 32 lanes reading 16 consecutive weights (4 float4s) hit 32 distinct SMEM banks per load.
template <int H>
__device__ __forceinline__ int rn_slot16(int i) { // i % 4 == 0
    return ((i >> 2) & 3) * (H / 4) + (i >> 4) * 4;
}

// block_sum for N values at once, each in the same order, under one barrier pair. Only the first
// Threads threads contribute; every thread of the block must call it.
template <int Threads, int N, bool TailSync = true>
__device__ __forceinline__ void block_sums(float (&value)[N], float* scratch, int pass = N) { // scratch: [N][Threads / 32]
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (n < pass) {
            value[n] = warp_sum(value[n]);
            if (lane == 0 && warp < Threads / 32) { scratch[n * (Threads / 32) + warp] = value[n]; }
        }
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (n < pass) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < Threads / 32; ++w) { total += scratch[n * (Threads / 32) + w]; }
            value[n] = total;
        }
    }
    if constexpr (TailSync) { __syncthreads(); }
}

// BF16 contiguous: rows of `stride` elements.
struct Bf16Codec {
    struct Params {
        const bf16* data;
        int stride;
    };
    struct Chunk {
        uint4 bits;
    };
    __device__ static Chunk load(const Params& p, std::int64_t row, int k) {
        return {ld_nc_na_16(p.data + row * p.stride + k)};
    }
    // An opaque use: the bits are unchanged, but the compiler cannot move their decode above it.
    // (Volta only: measured there; elsewhere a no-op.)
    __device__ static void pin(Chunk& c) {
#if defined(NINFER_SM70)
        asm volatile("" : "+r"(c.bits.x), "+r"(c.bits.y), "+r"(c.bits.z), "+r"(c.bits.w));
#else
        (void)c;
#endif
    }
    __device__ static void decode(const Chunk& c, float (&w)[8]) {
        const float2 a = bf16x2_bits_to_float2(c.bits.x), b = bf16x2_bits_to_float2(c.bits.y);
        const float2 d = bf16x2_bits_to_float2(c.bits.z), e = bf16x2_bits_to_float2(c.bits.w);
        w[0] = a.x, w[1] = a.y, w[2] = b.x, w[3] = b.y, w[4] = d.x, w[5] = d.y, w[6] = e.x,
        w[7] = e.y;
    }
};

// Int8 copies (--hc-int8): rows of `stride` codes and `scale_stride` binary16 scales, one per 32
// values. A chunk starts at a multiple of 8, so its eight codes share one scale; each decodes to
// q * s, exact in FP32.
struct Int8Codec {
    struct Params {
        const std::int8_t* codes;
        const unsigned short* scales;
        int stride, scale_stride;
    };

    struct Chunk {
        uint2 bits;
        unsigned short scale;
    };

    __device__ static Chunk load(const Params& p, std::int64_t row, int k) {
        return {ld_nc_na_8(p.codes + row * p.stride + k),
                __ldg(p.scales + row * p.scale_stride + k / 32)};
    }

    __device__ static void pin(Chunk& c) {
#if defined(NINFER_SM70)
        asm volatile("" : "+r"(c.bits.x), "+r"(c.bits.y), "+h"(c.scale));
#else
        (void)c;
#endif
    }
    __device__ static void decode(const Chunk& c, float (&w)[8]) {
        const float s  = __half2float(__ushort_as_half(c.scale));
        const float4 a = i8x4_to_float4(c.bits.x), b = i8x4_to_float4(c.bits.y);
        w[0] = a.x * s, w[1] = a.y * s, w[2] = a.z * s, w[3] = a.w * s, w[4] = b.x * s,
        w[5] = b.y * s, w[6] = b.z * s, w[7] = b.w * s;
    }
};

// Fold (hc_fused_read): the slice read is R' = bf16(R + g y) with g = fold_inject[t][s] and
// y = fold_y[t][d], the bits hyper_connection_inject writes (one FP32 fma, rounded once to
// BF16), and the rest runs on R' unchanged; R is not written here. Without Fold the fold
// arguments are unused.
#if defined(NINFER_SM70)
// Volta form (volta-revival port): 16-byte int8 chunks, the inverse norm factored out of Rn on
// H = 2048 (Fold included) and the reduce-scatter epilogue. Other cards keep the form below.
template <class Codec, bool Fold, int H = kHidden>
__global__ __launch_bounds__(kDownThreadsOf<H>, kDownMinBlocksOf<H>) void hc_down_partials_kernel(
    const bf16* __restrict__ residual, const float* __restrict__ norm_weight,
    typename Codec::Params down, int rows, int columns, float eps, float* __restrict__ partial,
    float* __restrict__ inv_out, const bf16* __restrict__ fold_y,
    const float* __restrict__ fold_inject) {
    constexpr int kPassCols = kPassColumnsOf<H>;
    extern __shared__ __align__(16) float rn[]; // [kPassCols][H], features at rn_slot
    __shared__ float scratch[kPassCols * (kSumThreads / 32)];
    __shared__ float inv[kPassCols];
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const int s    = static_cast<int>(blockIdx.y);
    const int row  = static_cast<int>(blockIdx.x) * kDownRowsOf<H> + warp;
    const bool live     = row < rows;
    constexpr int width = kStreams * H;

    // 1. Weights first: this warp's row of the stream's K slice, before any activation.
    //    For Int8Codec on Qwen4 (H = 2048, stride % 16 == 0), load 16-byte chunks (4 loads instead of 8,
    //    4 half-scales instead of 8 — every 16 consecutive codes share one 32-value scale group).
    constexpr bool kInt8Wide =
#if defined(NINFER_SM70)
        std::is_same_v<Codec, Int8Codec> && H == kHiddenQwen4;
#else
        false;
#endif
    struct Int8WideChunk {
        uint4 bits;
        unsigned short scale;
    };
    const std::int64_t source = live ? row : 0;
    Int8WideChunk chunk16[kInt8Wide ? (H / 512) : 1];
    typename Codec::Chunk chunk[kInt8Wide ? 1 : (H / 256)];
    if constexpr (kInt8Wide) {
#pragma unroll
        for (int m = 0; m < (H / 512); ++m) {
            const int k      = s * H + m * 512 + lane * 16;
            chunk16[m].bits  = ld_nc_na_16(down.codes + source * down.stride + k);
            chunk16[m].scale = __ldg(down.scales + source * down.scale_stride + (k >> 5));
        }
    } else {
#pragma unroll
        for (int m = 0; m < (H / 256); ++m) {
            chunk[m] = Codec::load(down, source, s * H + m * 256 + lane * 8);
        }
    }
    const float* w = norm_weight + static_cast<std::int64_t>(s) * H;
    // Hoist norm_weight loads across passes for H == kHiddenQwen4.
    float4 w0_hoisted = make_float4(0.0F, 0.0F, 0.0F, 0.0F), w1_hoisted = w0_hoisted;
    if constexpr (H == kHiddenQwen4) {
        if (static_cast<int>(threadIdx.x) < kSumThreads) {
            const int i = static_cast<int>(threadIdx.x) * 8;
            w0_hoisted  = __ldg(reinterpret_cast<const float4*>(w + i));
            w1_hoisted  = __ldg(reinterpret_cast<const float4*>(w + i + 4));
        }
    }

#pragma unroll 1
    for (int c0 = 0; c0 < columns; c0 += kPassCols) {
        const int pass = min(kPassCols, columns - c0);
        // 2. Stage the pass's slices in FP32 and reduce each column's sum of squares in a fixed
        //    order. The columns' loads are issued together and their sums reduced under one barrier
        //    pair (each column's order is unchanged).
        float sum[kPassCols];
#pragma unroll
        for (int c = 0; c < kPassCols; ++c) { sum[c] = 0.0F; }
        if constexpr (H == kHiddenQwen4) {
            // H = 2048: factor inv_c out of the linear dot product so each thread writes v * w
            // directly into rn[c] once, avoiding holding 8 columns live across block_sums (zero
            // spills, -38 regs, single __syncthreads() per 8-column pass, and no 2nd BF16 decode).
            static_assert(H == 8 * kSumThreads);
            const int i     = static_cast<int>(threadIdx.x) * 8;
            const bool sums = static_cast<int>(threadIdx.x) < kSumThreads;
            const int slot0 = kInt8Wide ? rn_slot16<H>(i) : rn_slot<H>(i);
            const int slot1 = kInt8Wide ? rn_slot16<H>(i + 4) : rn_slot<H>(i + 4);
            const float4 w0 = w0_hoisted, w1 = w1_hoisted;
            if (sums) {
#pragma unroll
                for (int c = 0; c < kPassCols; ++c) {
                    if (c < pass) {
                        const uint4 values =
                            load_ldg<uint4>(residual + static_cast<std::int64_t>(c0 + c) * width +
                                            static_cast<std::int64_t>(s) * H + i);
                        const float2 v0 = bf16x2_bits_to_float2(values.x), v1 = bf16x2_bits_to_float2(values.y);
                        const float2 v2 = bf16x2_bits_to_float2(values.z), v3 = bf16x2_bits_to_float2(values.w);
                        float vf[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
                        if constexpr (Fold) {
                            const std::int64_t t = c0 + c;
                            const uint4 ys       = load_ldg<uint4>(fold_y + t * H + i);
                            const float g        = fold_inject[t * kStreams + s];
                            const float2 y0 = bf16x2_bits_to_float2(ys.x), y1 = bf16x2_bits_to_float2(ys.y);
                            const float2 y2 = bf16x2_bits_to_float2(ys.z), y3 = bf16x2_bits_to_float2(ys.w);
                            const float y[8] = {y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y};
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                vf[j] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(g, y[j], vf[j])));
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) { sum[c] += vf[j] * vf[j]; }
                        *reinterpret_cast<float4*>(rn + c * H + slot0) =
                            make_float4(vf[0] * w0.x, vf[1] * w0.y, vf[2] * w0.z, vf[3] * w0.w);
                        *reinterpret_cast<float4*>(rn + c * H + slot1) =
                            make_float4(vf[4] * w1.x, vf[5] * w1.y, vf[6] * w1.z, vf[7] * w1.w);
                    }
                }
                // Only warps 0..7 contribute to scratch; warps 8..12 skip all warp_sums.
#pragma unroll
                for (int c = 0; c < kPassCols; ++c) {
                    if (c < pass) {
                        const float ws = warp_sum(sum[c]);
                        if (lane == 0) { scratch[c * (kSumThreads / 32) + warp] = ws; }
                    }
                }
            }
            // Single barrier publishes BOTH rn[0..pass-1] and scratch[0..pass-1] to all warps!
            __syncthreads();
        } else {
        for (int i = static_cast<int>(threadIdx.x) * 8; i < H && static_cast<int>(threadIdx.x) < kSumThreads;
             i += kSumThreads * 8) {
#pragma unroll
            for (int c = 0; c < kPassCols; ++c) {
                if (c < pass) {
                    const bf16* r = residual + static_cast<std::int64_t>(c0 + c) * width +
                                    static_cast<std::int64_t>(s) * H;
                    const uint4 values = load_ldg<uint4>(r + i);
                    const float2 v0 = bf16x2_bits_to_float2(values.x), v1 = bf16x2_bits_to_float2(values.y);
                    const float2 v2 = bf16x2_bits_to_float2(values.z), v3 = bf16x2_bits_to_float2(values.w);
                    float v[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
                    if constexpr (Fold) {
                        const std::int64_t t = c0 + c;
                        const uint4 ys       = load_ldg<uint4>(fold_y + t * H + i);
                        const float g        = fold_inject[t * kStreams + s];
                        const float2 y0 = bf16x2_bits_to_float2(ys.x), y1 = bf16x2_bits_to_float2(ys.y);
                        const float2 y2 = bf16x2_bits_to_float2(ys.z), y3 = bf16x2_bits_to_float2(ys.w);
                        const float y[8] = {y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y};
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            v[j] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(g, y[j], v[j])));
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sum[c] += v[j] * v[j]; }
                    *reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i))     = make_float4(v[0], v[1], v[2], v[3]);
                    *reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i + 4)) = make_float4(v[4], v[5], v[6], v[7]);
                }
            }
        }
        block_sums<kSumThreads>(sum, scratch);
        if (threadIdx.x == 0) {
#pragma unroll
            for (int c = 0; c < kPassCols; ++c) {
                if (c < pass) { inv[c] = rsqrtf(sum[c] / static_cast<float>(H) + eps); }
            }
        }
        __syncthreads();
        // Rn = R * inv * w, FP32: four features a step, w read once for every column.
        for (int i = static_cast<int>(threadIdx.x) * 4; i < H; i += kDownThreadsOf<H> * 4) {
            const float4 wi = make_float4(__ldg(w + i), __ldg(w + i + 1), __ldg(w + i + 2), __ldg(w + i + 3));
#pragma unroll
            for (int c = 0; c < kPassCols; ++c) {
                if (c < pass) {
                    float4* p = reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i));
                    float4 r  = *p;
                    r.x = r.x * inv[c] * wi.x, r.y = r.y * inv[c] * wi.y, r.z = r.z * inv[c] * wi.z,
                    r.w = r.w * inv[c] * wi.w;
                    *p = r;
                }
            }
        }
        if (blockIdx.x == 0 && static_cast<int>(threadIdx.x) < pass) {
            inv_out[static_cast<std::int64_t>(s) * columns + c0 + static_cast<int>(threadIdx.x)] =
                inv[threadIdx.x];
        }
        __syncthreads();
        }
        // 3. The row's dot products: the lane-chunk order, then a warp butterfly. The chunks are
        //    pinned here: their decode is the same every pass, and hoisted above the pass loop it held
        //    80 unpacked weights live through the staging (spilled under the 96-register bound).
        float acc[kPassCols];
#pragma unroll
        for (int c = 0; c < kPassCols; ++c) { acc[c] = 0.0F; }
        if constexpr (kInt8Wide) {
#pragma unroll
            for (int m = 0; m < (H / 512); ++m) {
                asm volatile("" : "+r"(chunk16[m].bits.x), "+r"(chunk16[m].bits.y), "+r"(chunk16[m].bits.z),
                                  "+r"(chunk16[m].bits.w), "+h"(chunk16[m].scale));
            }
#pragma unroll
            for (int m = 0; m < (H / 512); ++m) {
                const int kk   = m * 512 + lane * 16;
                const float sc = __half2float(__ushort_as_half(chunk16[m].scale));
                const float4 w0 = i8x4_to_float4(chunk16[m].bits.x);
                const float4 w1 = i8x4_to_float4(chunk16[m].bits.y);
                const float4 w2 = i8x4_to_float4(chunk16[m].bits.z);
                const float4 w3 = i8x4_to_float4(chunk16[m].bits.w);
                const int s0 = rn_slot16<H>(kk), s1 = rn_slot16<H>(kk + 4);
                const int s2 = rn_slot16<H>(kk + 8), s3 = rn_slot16<H>(kk + 12);
#pragma unroll
                for (int c = 0; c < kPassCols; ++c) {
                    if (c < pass) {
                        const float* rnc = rn + c * H;
                        const float4 a0  = *reinterpret_cast<const float4*>(rnc + s0);
                        const float4 a1  = *reinterpret_cast<const float4*>(rnc + s1);
                        const float4 a2  = *reinterpret_cast<const float4*>(rnc + s2);
                        const float4 a3  = *reinterpret_cast<const float4*>(rnc + s3);
                        float p          = w0.x * a0.x;
                        p                = fmaf(w0.y, a0.y, p);
                        p                = fmaf(w0.z, a0.z, p);
                        p                = fmaf(w0.w, a0.w, p);
                        p                = fmaf(w1.x, a1.x, p);
                        p                = fmaf(w1.y, a1.y, p);
                        p                = fmaf(w1.z, a1.z, p);
                        p                = fmaf(w1.w, a1.w, p);
                        p                = fmaf(w2.x, a2.x, p);
                        p                = fmaf(w2.y, a2.y, p);
                        p                = fmaf(w2.z, a2.z, p);
                        p                = fmaf(w2.w, a2.w, p);
                        p                = fmaf(w3.x, a3.x, p);
                        p                = fmaf(w3.y, a3.y, p);
                        p                = fmaf(w3.z, a3.z, p);
                        p                = fmaf(w3.w, a3.w, p);
                        acc[c]           = fmaf(sc, p, acc[c]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < (H / 256); ++m) { Codec::pin(chunk[m]); }
#pragma unroll
            for (int m = 0; m < (H / 256); ++m) {
                const int kk = m * 256 + lane * 8;
                float wv[8];
                Codec::decode(chunk[m], wv);
#pragma unroll
                for (int c = 0; c < kPassCols; ++c) {
                    if (c < pass) {
                        const float4 a = *reinterpret_cast<const float4*>(rn + c * H + rn_slot<H>(kk));
                        const float4 b = *reinterpret_cast<const float4*>(rn + c * H + rn_slot<H>(kk + 4));
                        acc[c]         = fmaf(wv[0], a.x, acc[c]);
                        acc[c]         = fmaf(wv[1], a.y, acc[c]);
                        acc[c]         = fmaf(wv[2], a.z, acc[c]);
                        acc[c]         = fmaf(wv[3], a.w, acc[c]);
                        acc[c]         = fmaf(wv[4], b.x, acc[c]);
                        acc[c]         = fmaf(wv[5], b.y, acc[c]);
                        acc[c]         = fmaf(wv[6], b.z, acc[c]);
                        acc[c]         = fmaf(wv[7], b.w, acc[c]);
                    }
                }
            }
        }
        auto column_inv = [&](int c) -> float {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < kSumThreads / 32; ++w) {
                total += scratch[c * (kSumThreads / 32) + w];
            }
            return rsqrtf(total / static_cast<float>(H) + eps);
        };
        if constexpr (kPassCols == 4 || kPassCols == 8) {
            if (pass == 1) {
                const float total = warp_sum(acc[0]);
                if (lane == 0) {
                    float out = total;
                    if constexpr (H == kHiddenQwen4) {
                        const float q = column_inv(0);
                        if (blockIdx.x == 0 && warp == 0) {
                            inv_out[static_cast<std::int64_t>(s) * columns + c0] = q;
                        }
                        out *= q;
                    }
                    if (live) {
                        partial[(static_cast<std::int64_t>(s) * rows + row) * columns + c0] = out;
                    }
                }
            } else {
                // Reduce-scatter 4 columns at a time in 6 shuffles instead of 20 (bit-identical to warp_sum).
                const int half = (lane >> 4) & 1, quarter = (lane >> 3) & 1;
                const auto scatter4 = [&](int base_c) {
                    const float send0 = half ? acc[base_c + 0] : acc[base_c + 2];
                    const float send1 = half ? acc[base_c + 1] : acc[base_c + 3];
                    const float keep0 = half ? acc[base_c + 2] : acc[base_c + 0];
                    const float keep1 = half ? acc[base_c + 3] : acc[base_c + 1];
                    const float pair0 = keep0 + __shfl_xor_sync(0xFFFFFFFFU, send0, 16);
                    const float pair1 = keep1 + __shfl_xor_sync(0xFFFFFFFFU, send1, 16);
                    const float send  = quarter ? pair0 : pair1;
                    float total_c     = (quarter ? pair1 : pair0) + __shfl_xor_sync(0xFFFFFFFFU, send, 8);
                    total_c += __shfl_xor_sync(0xFFFFFFFFU, total_c, 4);
                    total_c += __shfl_xor_sync(0xFFFFFFFFU, total_c, 2);
                    total_c += __shfl_xor_sync(0xFFFFFFFFU, total_c, 1);
                    if ((lane & 7) == 0) {
                        const int c = base_c + (lane >> 3);
                        if (c < pass) {
                            if constexpr (H == kHiddenQwen4) {
                                const float q = column_inv(c);
                                if (blockIdx.x == 0 && warp == 0) {
                                    inv_out[static_cast<std::int64_t>(s) * columns + c0 + c] = q;
                                }
                                total_c *= q;
                            }
                            if (live) {
                                partial[(static_cast<std::int64_t>(s) * rows + row) * columns + c0 + c] = total_c;
                            }
                        }
                    }
                };
                scatter4(0);
                if constexpr (kPassCols == 8) {
                    if (pass > 4) { scatter4(4); }
                }
            }
        } else {
            static_assert(H != kHiddenQwen4, "H == kHiddenQwen4 requires kPassCols == 4 or 8");
#pragma unroll
            for (int c = 0; c < kPassCols; ++c) {
                if (c < pass) {
                    const float total = warp_sum(acc[c]);
                    if (lane == 0 && live) {
                        partial[(static_cast<std::int64_t>(s) * rows + row) * columns + c0 + c] = total;
                    }
                }
            }
        }
        if (c0 + kPassCols < columns) { __syncthreads(); } // the next pass overwrites rn and scratch
    }
}
#else
template <class Codec, bool Fold, int H = kHidden>
__global__ __launch_bounds__(kDownThreadsOf<H>, kDownMinBlocksOf<H>) void hc_down_partials_kernel(
    const bf16* __restrict__ residual, const float* __restrict__ norm_weight,
    typename Codec::Params down, int rows, int columns, float eps, float* __restrict__ partial,
    float* __restrict__ inv_out, const bf16* __restrict__ fold_y,
    const float* __restrict__ fold_inject) {
    extern __shared__ __align__(16) float rn[]; // [kPassColumns][H], features at rn_slot
    __shared__ float scratch[kPassColumns * (kSumThreads / 32)];
    __shared__ float inv[kPassColumns];
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const int s    = static_cast<int>(blockIdx.y);
    const int row  = static_cast<int>(blockIdx.x) * kDownRowsOf<H> + warp;
    const bool live     = row < rows;
    constexpr int width = kStreams * H;

    // 1. Weights first: this warp's row of the stream's K slice, before any activation.
    const std::int64_t source = live ? row : 0;
    typename Codec::Chunk chunk[(H / 256)];
#pragma unroll
    for (int m = 0; m < (H / 256); ++m) {
        chunk[m] = Codec::load(down, source, s * H + m * 256 + lane * 8);
    }
    const float* w = norm_weight + static_cast<std::int64_t>(s) * H;

#pragma unroll 1
    for (int c0 = 0; c0 < columns; c0 += kPassColumns) {
        const int pass = min(kPassColumns, columns - c0);
        // 2. Stage the pass's slices in FP32 and reduce each column's sum of squares in a fixed
        //    order. The columns' loads are issued together and their sums reduced under one barrier
        //    pair (each column's order is unchanged).
        float sum[kPassColumns];
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) { sum[c] = 0.0F; }
        if constexpr (H == kHiddenQwen4 && !Fold) {
            // H = 2048: one 8-value chunk of each column per summing thread, kept in registers with
            // its norm weights, so Rn is formed (the same R * inv * w) and stored once, after the
            // sums, with every thread taking inv from the block sums itself: two barriers and a
            // read-back of the staged slice fewer than the form below. Same bits.
            static_assert(H == 8 * kSumThreads);
            const int i     = static_cast<int>(threadIdx.x) * 8;
            const bool sums = static_cast<int>(threadIdx.x) < kSumThreads;
            float v[kPassColumns][8];
            float4 w0 = make_float4(0.0F, 0.0F, 0.0F, 0.0F), w1 = w0;
            if (sums) {
                w0 = __ldg(reinterpret_cast<const float4*>(w + i));
                w1 = __ldg(reinterpret_cast<const float4*>(w + i + 4));
            }
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                uint4 values = make_uint4(0U, 0U, 0U, 0U);
                if (sums && c < pass) {
                    values = load_ldg<uint4>(residual + static_cast<std::int64_t>(c0 + c) * width +
                                             static_cast<std::int64_t>(s) * H + i);
                }
                const float2 v0 = bf16x2_bits_to_float2(values.x), v1 = bf16x2_bits_to_float2(values.y);
                const float2 v2 = bf16x2_bits_to_float2(values.z), v3 = bf16x2_bits_to_float2(values.w);
                v[c][0] = v0.x, v[c][1] = v0.y, v[c][2] = v1.x, v[c][3] = v1.y;
                v[c][4] = v2.x, v[c][5] = v2.y, v[c][6] = v3.x, v[c][7] = v3.y;
#pragma unroll
                for (int j = 0; j < 8; ++j) { sum[c] += v[c][j] * v[c][j]; }
            }
            block_sums<kSumThreads>(sum, scratch);
            float inv_c[kPassColumns];
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                inv_c[c] = c < pass ? rsqrtf(sum[c] / static_cast<float>(H) + eps) : 0.0F;
            }
            if (blockIdx.x == 0 && threadIdx.x == 0) {
#pragma unroll
                for (int c = 0; c < kPassColumns; ++c) {
                    if (c < pass) { inv_out[static_cast<std::int64_t>(s) * columns + c0 + c] = inv_c[c]; }
                }
            }
            if (sums) {
#pragma unroll
                for (int c = 0; c < kPassColumns; ++c) {
                    if (c < pass) {
                        const float q = inv_c[c];
                        *reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i)) =
                            make_float4(v[c][0] * q * w0.x, v[c][1] * q * w0.y, v[c][2] * q * w0.z, v[c][3] * q * w0.w);
                        *reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i + 4)) =
                            make_float4(v[c][4] * q * w1.x, v[c][5] * q * w1.y, v[c][6] * q * w1.z, v[c][7] * q * w1.w);
                    }
                }
            }
            __syncthreads();
        } else {
        for (int i = static_cast<int>(threadIdx.x) * 8; i < H && static_cast<int>(threadIdx.x) < kSumThreads;
             i += kSumThreads * 8) {
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                if (c < pass) {
                    const bf16* r = residual + static_cast<std::int64_t>(c0 + c) * width +
                                    static_cast<std::int64_t>(s) * H;
                    const uint4 values = load_ldg<uint4>(r + i);
                    const float2 v0 = bf16x2_bits_to_float2(values.x), v1 = bf16x2_bits_to_float2(values.y);
                    const float2 v2 = bf16x2_bits_to_float2(values.z), v3 = bf16x2_bits_to_float2(values.w);
                    float v[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
                    if constexpr (Fold) {
                        const std::int64_t t = c0 + c;
                        const uint4 ys       = load_ldg<uint4>(fold_y + t * H + i);
                        const float g        = fold_inject[t * kStreams + s];
                        const float2 y0 = bf16x2_bits_to_float2(ys.x), y1 = bf16x2_bits_to_float2(ys.y);
                        const float2 y2 = bf16x2_bits_to_float2(ys.z), y3 = bf16x2_bits_to_float2(ys.w);
                        const float y[8] = {y0.x, y0.y, y1.x, y1.y, y2.x, y2.y, y3.x, y3.y};
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            v[j] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(g, y[j], v[j])));
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sum[c] += v[j] * v[j]; }
                    *reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i))     = make_float4(v[0], v[1], v[2], v[3]);
                    *reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i + 4)) = make_float4(v[4], v[5], v[6], v[7]);
                }
            }
        }
        block_sums<kSumThreads>(sum, scratch);
        if (threadIdx.x == 0) {
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                if (c < pass) { inv[c] = rsqrtf(sum[c] / static_cast<float>(H) + eps); }
            }
        }
        __syncthreads();
        // Rn = R * inv * w, FP32: four features a step, w read once for every column.
        for (int i = static_cast<int>(threadIdx.x) * 4; i < H; i += kDownThreadsOf<H> * 4) {
            const float4 wi = make_float4(__ldg(w + i), __ldg(w + i + 1), __ldg(w + i + 2), __ldg(w + i + 3));
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                if (c < pass) {
                    float4* p = reinterpret_cast<float4*>(rn + c * H + rn_slot<H>(i));
                    float4 r  = *p;
                    r.x = r.x * inv[c] * wi.x, r.y = r.y * inv[c] * wi.y, r.z = r.z * inv[c] * wi.z,
                    r.w = r.w * inv[c] * wi.w;
                    *p = r;
                }
            }
        }
        if (blockIdx.x == 0 && static_cast<int>(threadIdx.x) < pass) {
            inv_out[static_cast<std::int64_t>(s) * columns + c0 + static_cast<int>(threadIdx.x)] =
                inv[threadIdx.x];
        }
        __syncthreads();
        }
        // 3. The row's dot products: the lane-chunk order, then a warp butterfly. The chunks are
        //    pinned here: their decode is the same every pass, and hoisted above the pass loop it held
        //    80 unpacked weights live through the staging (spilled under the 96-register bound).
#pragma unroll
        for (int m = 0; m < (H / 256); ++m) { Codec::pin(chunk[m]); }
        float acc[kPassColumns];
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) { acc[c] = 0.0F; }
#pragma unroll
        for (int m = 0; m < (H / 256); ++m) {
            const int kk = m * 256 + lane * 8;
            float wv[8];
            Codec::decode(chunk[m], wv);
#pragma unroll
            for (int c = 0; c < kPassColumns; ++c) {
                if (c < pass) {
                    const float4 a = *reinterpret_cast<const float4*>(rn + c * H + rn_slot<H>(kk));
                    const float4 b = *reinterpret_cast<const float4*>(rn + c * H + rn_slot<H>(kk + 4));
                    acc[c]         = fmaf(wv[0], a.x, acc[c]);
                    acc[c]         = fmaf(wv[1], a.y, acc[c]);
                    acc[c]         = fmaf(wv[2], a.z, acc[c]);
                    acc[c]         = fmaf(wv[3], a.w, acc[c]);
                    acc[c]         = fmaf(wv[4], b.x, acc[c]);
                    acc[c]         = fmaf(wv[5], b.y, acc[c]);
                    acc[c]         = fmaf(wv[6], b.z, acc[c]);
                    acc[c]         = fmaf(wv[7], b.w, acc[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kPassColumns; ++c) {
            if (c < pass) {
                const float total = warp_sum(acc[c]);
                if (lane == 0 && live) {
                    partial[(static_cast<std::int64_t>(s) * rows + row) * columns + c0 + c] = total;
                }
            }
        }
        __syncthreads(); // the next pass overwrites rn
    }
}
#endif // NINFER_SM70

// Where value k of a column sits in K1b's shared m. With Planes, as K1a's rn_slot: the first four
// values of every 8-value chunk in one plane and the last four in the other (rank / 2 apart, a
// multiple of 4), so a warp's float4 reads of its lanes' chunks are 16 bytes apart instead of 32.
template <bool Planes>
__device__ __forceinline__ int m_slot(int k, int rank) {
    if constexpr (Planes) {
        return (k & 4 ? rank / 2 : 0) + (k >> 3) * 4 + (k & 3);
    } else {
        (void)rank;
        return k;
    }
}

// A warp's S rows (s*H + d) of W_up hold S * rank / 8 chunks of 8 weights; lane l owns chunks
// l, l + 32, ... of that list (chunk j is stream j / (rank / 8), weights 8 (j % (rank / 8)) on), so
// a lane carries at most PerLane of them and, for rank 320, no lane idles.
//
// Aligned (rank 256, Qwen4's): S * rank / 8 = 128 chunks, so lane l's chunk i is stream i, weights
// 8 l on. The column loop then needs no chunk-to-stream division or per-chunk stream select: each
// stream's sum starts at its one product, which is what adding it to 0 gave (but for the sign of an
// exact zero, which no later step can tell apart).
template <class Codec, int PerLane, bool Scatter, int H = kHidden, bool Aligned = false, bool Read = false>
__global__ __launch_bounds__(kUpThreadsOf<H>, kUpMinBlocksOf<H>) void hc_up_collapse_kernel(
    const float* __restrict__ partial, const float* __restrict__ inv_in,
    const bf16* __restrict__ residual, const float* __restrict__ norm_weight,
    typename Codec::Params up, int rank, int down_rows, int columns, unsigned col_magic,
    float* __restrict__ inject, bf16* __restrict__ x, HcMixReadTail read) {
    constexpr int kMMaxRank  = Aligned ? 256 : kMaxRank;
    constexpr int kFeat      = kUpFeaturesOf<H>;
    // Volta only (volta-revival port): other cards keep master's per-lane residual and norm loads.
#if defined(NINFER_SM70)
    constexpr bool kCoalesce = !Read && H == kHiddenQwen4;
#else
    constexpr bool kCoalesce = false;
#endif
    __shared__ __align__(16) float m[kHcMixFusedMaxColumns * kMMaxRank]; // [T][rank]
    __shared__ float inv[kStreams * kHcMixFusedMaxColumns];              // [S][T]
    __shared__ bf16 res_s[kCoalesce ? kHcMixFusedMaxColumns : 1][kCoalesce ? kStreams : 1][kCoalesce ? kFeat : 1];
    __shared__ float nw_s[kCoalesce ? kStreams : 1][kCoalesce ? kFeat : 1];
    __shared__ bf16 x_s[kCoalesce ? kHcMixFusedMaxColumns : 1][kCoalesce ? kFeat : 1];
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const int d0   = static_cast<int>(blockIdx.x) * kFeat;
    const int d    = d0 + warp;
    static_assert(!Aligned || PerLane == kStreams, "Aligned: one chunk per stream per lane");
    const bool live     = d < H;
    constexpr int width = kStreams * H;
    const int chunks    = rank / 8;
    const int total     = kStreams * chunks;
    if constexpr (Read) {
        if (blockIdx.x == 0 && static_cast<int>(threadIdx.x) < read.counter_words) {
            read.counters[threadIdx.x] = 0U;
        }
    }

    // 1. Weights first: this lane's chunks of the S rows (s*H + d) of W_up.
    typename Codec::Chunk chunk[PerLane];
    if constexpr (Aligned) {
        const int row_d = live ? d : 0;
#pragma unroll
        for (int i = 0; i < kStreams; ++i) {
            chunk[i] = Codec::load(up, static_cast<std::int64_t>(i) * H + row_d, lane * 8);
        }
    } else {
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            const int j = lane + 32 * i;
            if (j < total) {
                const int s = j / chunks, c = j - s * chunks;
                chunk[i] = Codec::load(up, static_cast<std::int64_t>(s) * H + (live ? d : 0), c * 8);
            } else {
                chunk[i] = typename Codec::Chunk{};
            }
        }
    }

    // The collapse's residual values, eight columns at a time: with Scatter, lane 8*s + (t % 8)
    // holds stream s of column t so lane 8*s fetches its own stream's rn in 1 shuffle (3 shuffles
    // total instead of 8). Without Scatter, lane s + 4*(t % 8) holds stream s of column t.
    // For kCoalesce (!Read && Qwen4), stage norm_weight and residual cooperatively in coalesced
    // warp loads before the existing sync barrier (0 extra barriers, eliminates 32x uncoalesced loads).
    const int lane_stream = Scatter ? (lane >> 3) : (lane & 3);
    const int lane_column = Scatter ? (lane & 7) : (lane >> 2);
    float lane_residual   = 0.0F;
    float lane_norm       = 0.0F;
    const auto load_residual = [&](int t0) {
        const int t = t0 + lane_column;
        if (!(live && t < columns)) { return 0.0F; }
        if constexpr (kCoalesce) {
            return __bfloat162float(res_s[t][lane_stream][warp]);
        } else {
            const std::int64_t at = static_cast<std::int64_t>(t) * width +
                                    static_cast<std::int64_t>(lane_stream) * H + d;
            if constexpr (Read) {
                const float g     = read.inject[static_cast<std::int64_t>(t) * kStreams + lane_stream];
                const float yv    = __bfloat162float(read.y[static_cast<std::int64_t>(t) * H + d]);
                const float old   = __bfloat162float(read.residual[at]);
                const bf16 folded = __float2bfloat16_rn(__fmaf_rn(g, yv, old));
                read.residual[at] = folded;
                return __bfloat162float(folded);
            } else {
                return __bfloat162float(residual[at]);
            }
        }
    };
    if constexpr (kCoalesce) {
        if (warp < kStreams && lane < kFeat && d0 + lane < H) {
            nw_s[warp][lane] = __ldg(norm_weight + static_cast<std::int64_t>(warp) * H + d0 + lane);
        }
        const int res_rows = columns * kStreams;
        for (int row = warp; row < res_rows; row += kFeat) {
            if (lane < kFeat && d0 + lane < H) {
                const int t       = row >> 2;
                const int s       = row & 3;
                res_s[t][s][lane] = __ldg(residual + static_cast<std::int64_t>(t) * width +
                                          static_cast<std::int64_t>(s) * H + d0 + lane);
            }
        }
    } else {
        lane_residual = load_residual(0);
        lane_norm     = live ? norm_weight[static_cast<std::int64_t>(lane_stream) * H + d] : 0.0F;
    }

    // 2. z = sum_s partial[s] in order s = 0..S-1; m = SiLU(z / S); CTA 0 writes the injects.
    const float inv_streams = 1.0F / static_cast<float>(kStreams);
    for (int i = static_cast<int>(threadIdx.x); i < down_rows * columns; i += kUpThreadsOf<H>) {
        const int k = columns == 1 ? i : static_cast<int>(__umulhi(static_cast<unsigned>(i), col_magic));
        const int t = columns == 1 ? 0 : i - k * columns;
        float z     = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            z += partial[(static_cast<std::int64_t>(s) * down_rows + k) * columns + t];
        }
        const float v = z * inv_streams;
        if (k < rank) {
            m[t * rank + m_slot<Scatter>(k, rank)] = v * sigmoidf(v);
        } else if (inject != nullptr && blockIdx.x == 0) {
            inject[static_cast<std::int64_t>(t) * kStreams + (k - rank)] = 2.0F * sigmoidf(v);
        }
    }
    for (int i = static_cast<int>(threadIdx.x); i < kStreams * columns; i += kUpThreadsOf<H>) {
        inv[i] = inv_in[i];
    }
    __syncthreads();
    if constexpr (!kCoalesce) {
        if (!live) { return; }
    } else if (live) {
        lane_norm     = nw_s[lane_stream][warp];
        lane_residual = load_residual(0);
    }

    // 3. u_s = W_up[s*H + d] . m: per lane, each chunk's eight products in k order, added to its
    //    stream's sum in chunk order; a warp butterfly per stream, then the collapse in lane 0.
    //    For Aligned (rank 256), hoist Int8Codec::decode outside the column loop so the 32 weights
    //    are unpacked once per call instead of once per column (bit-identical, cuts ALU by ~60%).
    if (live) {
        float wv_aligned[Aligned ? kStreams : 1][8];
        if constexpr (Aligned) {
#pragma unroll
            for (int i = 0; i < kStreams; ++i) { Codec::decode(chunk[i], wv_aligned[i]); }
        }
        float lane_rn = 0.0F; // Rn_s of column t for lane s + 4 (t % 8)
        // j / chunks as a multiply-high by ceil(2^32 / chunks): only needed for !Aligned.
        const unsigned magic = Aligned
                                   ? 0U
                                   : static_cast<unsigned>((0x100000000ULL + chunks - 1) / static_cast<unsigned>(chunks));
#pragma unroll 1
        for (int t = 0; t < columns; ++t) {
            if (t % 8 == 0) {
                if (t > 0) { lane_residual = load_residual(t); }
                const int tc = t + lane_column;
                lane_rn      = tc < columns ? lane_residual * inv[lane_stream * columns + tc] * lane_norm : 0.0F;
            }
            const float* mt = m + t * rank;
            float acc[kStreams];
            if constexpr (Aligned) {
                const int k    = lane * 8;
                const float4 a = *reinterpret_cast<const float4*>(mt + m_slot<Scatter>(k, rank));
                const float4 b = *reinterpret_cast<const float4*>(mt + m_slot<Scatter>(k + 4, rank));
#pragma unroll
                for (int i = 0; i < kStreams; ++i) {
                    const float* wv = wv_aligned[i];
                    float p         = wv[0] * a.x;
                    p               = fmaf(wv[1], a.y, p);
                    p               = fmaf(wv[2], a.z, p);
                    p               = fmaf(wv[3], a.w, p);
                    p               = fmaf(wv[4], b.x, p);
                    p               = fmaf(wv[5], b.y, p);
                    p               = fmaf(wv[6], b.z, p);
                    p               = fmaf(wv[7], b.w, p);
                    acc[i]          = p;
                }
            } else {
#pragma unroll
                for (int s = 0; s < kStreams; ++s) { acc[s] = 0.0F; }
#pragma unroll
                for (int i = 0; i < PerLane; ++i) {
                    const int j = lane + 32 * i;
                    if (j < total) {
                        const int s    = static_cast<int>(__umulhi(static_cast<unsigned>(j), magic));
                        const int k    = (j - s * chunks) * 8;
                        const float4 a = *reinterpret_cast<const float4*>(mt + m_slot<Scatter>(k, rank));
                        const float4 b = *reinterpret_cast<const float4*>(mt + m_slot<Scatter>(k + 4, rank));
                        float wv[8];
                        Codec::decode(chunk[i], wv);
                        float p = wv[0] * a.x;
                        p       = fmaf(wv[1], a.y, p);
                        p       = fmaf(wv[2], a.z, p);
                        p       = fmaf(wv[3], a.w, p);
                        p       = fmaf(wv[4], b.x, p);
                        p       = fmaf(wv[5], b.y, p);
                        p       = fmaf(wv[6], b.z, p);
                        p       = fmaf(wv[7], b.w, p);
#pragma unroll
                        for (int q = 0; q < kStreams; ++q) {
                            if (q == s) { acc[q] += p; }
                        }
                    }
                }
            }
            if constexpr (Scatter) {
                const int half = (lane >> 4) & 1, quarter = (lane >> 3) & 1;
                const float send0 = half ? acc[0] : acc[2], send1 = half ? acc[1] : acc[3];
                const float keep0 = half ? acc[2] : acc[0], keep1 = half ? acc[3] : acc[1];
                const float pair0 = keep0 + __shfl_xor_sync(0xFFFFFFFFU, send0, 16);
                const float pair1 = keep1 + __shfl_xor_sync(0xFFFFFFFFU, send1, 16);
                const float send  = quarter ? pair0 : pair1;
                float total_s     = (quarter ? pair1 : pair0) + __shfl_xor_sync(0xFFFFFFFFU, send, 8);
                total_s += __shfl_xor_sync(0xFFFFFFFFU, total_s, 4);
                total_s += __shfl_xor_sync(0xFFFFFFFFU, total_s, 2);
                total_s += __shfl_xor_sync(0xFFFFFFFFU, total_s, 1);
                const float gate = (lane & 7) == 0 ? sigmoidf(total_s) : 0.0F;
                const float rn_s = __shfl_sync(0xFFFFFFFFU, lane_rn, (lane & 24) | (t & 7));
                float prod       = (lane & 7) == 0 ? gate * rn_s : 0.0F;
                prod += __shfl_xor_sync(0xFFFFFFFFU, prod, 16);
                prod += __shfl_xor_sync(0xFFFFFFFFU, prod, 8);
                if (lane == 0) {
                    const bf16 out_val = __float2bfloat16_rn(prod * inv_streams);
                    if constexpr (kCoalesce) {
                        x_s[t][warp] = out_val;
                    } else {
                        x[static_cast<std::int64_t>(t) * H + d] = out_val;
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < kStreams; ++s) { acc[s] = warp_sum(acc[s]); }
                float rn[kStreams];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) { rn[s] = __shfl_sync(0xFFFFFFFFU, lane_rn, s + 4 * (t % 8)); }
                if (lane == 0) {
                    float sum = 0.0F;
#pragma unroll
                    for (int s = 0; s < kStreams; ++s) { sum += sigmoidf(acc[s]) * rn[s]; }
                    const bf16 out_val = __float2bfloat16_rn(sum * inv_streams);
                    if constexpr (kCoalesce) {
                        x_s[t][warp] = out_val;
                    } else {
                        x[static_cast<std::int64_t>(t) * H + d] = out_val;
                    }
                }
            }
        }
    }
    if constexpr (kCoalesce) {
        __syncthreads();
        if (warp < columns && lane < kFeat && d0 + lane < H) {
            x[static_cast<std::int64_t>(warp) * H + d0 + lane] = x_s[warp][lane];
        }
    }
}

template <class Codec, int PerLane, int H = kHidden, bool Aligned = false, bool Read = false>
void launch_up(const float* partial, const float* inv, const bf16* residual,
               const float* norm_weight, typename Codec::Params up, int rank, int down_rows,
               int columns, float* inject, bf16* x, HcMixReadTail read, cudaStream_t stream) {
    const unsigned col_magic =
        columns > 1 ? static_cast<unsigned>((0x100000000ULL + static_cast<unsigned>(columns) - 1U) /
                                            static_cast<unsigned>(columns))
                    : 0U;
    hc_up_collapse_kernel<Codec, PerLane, kUpScatter, H, Aligned, Read>
        <<<(H + kUpFeaturesOf<H> - 1) / kUpFeaturesOf<H>, kUpThreadsOf<H>, 0, stream>>>(
            partial, inv, residual, norm_weight, up, rank, down_rows, columns, col_magic, inject, x, read);
}

int bf16_stride(const Weight& w) noexcept {
    return w.padded_shape[1] >= w.k ? w.padded_shape[1] : w.k;
}

bool bf16_contiguous(const Weight& w) noexcept {
    return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.qdata != nullptr &&
           reinterpret_cast<std::uintptr_t>(w.qdata) % 16 == 0 && bf16_stride(w) % 8 == 0;
}

Bf16Codec::Params bf16_params(const Weight& w) {
    return {static_cast<const bf16*>(w.qdata), bf16_stride(w)};
}

template <class Codec, int H = kHidden>
void launch(const Tensor& residual, const Tensor& norm_weight, typename Codec::Params down,
            typename Codec::Params up, int down_rows, int rank, int streams, float eps, Tensor& x,
            Tensor* inject, void* partials, cudaStream_t stream, const HcMixReadTail* read = nullptr) {
    const bool fold = read != nullptr;
    if (fold) {
        const bool configured = cuda_device_value_once([] {
            cudaError_t error = cudaFuncSetAttribute(
                hc_down_partials_kernel<Codec, true, H>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kDownSharedBytes<H>));
            if (error == cudaSuccess && kDownSharedBytes<H> > 48 * 1024) {
                error = cudaFuncSetAttribute(hc_down_partials_kernel<Codec, true, H>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared);
            }
            if (error != cudaSuccess) {
                throw std::runtime_error(std::string("hyper_connection_mix: shared memory: ") +
                                         cudaGetErrorString(error));
            }
            return true;
        });
        (void)configured;
    } else {
        const bool configured = cuda_device_value_once([] {
            cudaError_t error = cudaFuncSetAttribute(
                hc_down_partials_kernel<Codec, false, H>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kDownSharedBytes<H>));
            if (error == cudaSuccess && kDownSharedBytes<H> > 48 * 1024) {
                error = cudaFuncSetAttribute(hc_down_partials_kernel<Codec, false, H>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared);
            }
            if (error != cudaSuccess) {
                throw std::runtime_error(std::string("hyper_connection_mix: shared memory: ") +
                                         cudaGetErrorString(error));
            }
            return true;
        });
        (void)configured;
    }
    const int columns = residual.ne[1];
    auto* partial     = static_cast<float*>(partials);
    const std::size_t at = hc_mix_fused_inv_offset(down_rows, streams, columns);
    auto* inv            = reinterpret_cast<float*>(static_cast<std::byte*>(partials) + at);
    auto* down_kernel    = fold ? hc_down_partials_kernel<Codec, true, H>
                                : hc_down_partials_kernel<Codec, false, H>;
    down_kernel<<<dim3((down_rows + kDownRowsOf<H> - 1) / kDownRowsOf<H>, streams), kDownThreadsOf<H>,
                  kDownSharedBytes<H>, stream>>>(
        static_cast<const bf16*>(residual.data), static_cast<const float*>(norm_weight.data), down,
        down_rows, columns, eps, partial, inv, fold ? read->y : nullptr, fold ? read->inject : nullptr);
    check_mix_launch(fold ? "down partials (fold)" : "down partials");
    using UpLaunch = void (*)(const float*, const float*, const bf16*, const float*,
                              typename Codec::Params, int, int, int, float*, bf16*, HcMixReadTail,
                              cudaStream_t);
    // Chunks per lane: ceil(S * rank / 8 / 32), 1..8 for rank 8..512.
    constexpr UpLaunch kUp[] = {launch_up<Codec, 1, H>, launch_up<Codec, 2, H>, launch_up<Codec, 3, H>,
                                launch_up<Codec, 4, H>, launch_up<Codec, 5, H>, launch_up<Codec, 6, H>,
                                launch_up<Codec, 7, H>, launch_up<Codec, 8, H>};
    constexpr UpLaunch kUpRead[] = {
        launch_up<Codec, 1, H, false, true>, launch_up<Codec, 2, H, false, true>,
        launch_up<Codec, 3, H, false, true>, launch_up<Codec, 4, H, false, true>,
        launch_up<Codec, 5, H, false, true>, launch_up<Codec, 6, H, false, true>,
        launch_up<Codec, 7, H, false, true>, launch_up<Codec, 8, H, false, true>};
    const int per_lane = (kStreams * (rank / 8) + 31) / 32;
    const UpLaunch up_launch =
        H == kHiddenQwen4 && rank == 256
            ? (fold ? launch_up<Codec, kStreams, H, true, true>
                    : launch_up<Codec, kStreams, H, true, false>)
            : (fold ? kUpRead[per_lane - 1] : kUp[per_lane - 1]);
    up_launch(partial, inv, fold ? nullptr : static_cast<const bf16*>(residual.data),
              static_cast<const float*>(norm_weight.data), up, rank, down_rows, columns,
              inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
              static_cast<bf16*>(x.data), fold ? *read : HcMixReadTail{}, stream);
    check_mix_launch(fold ? "up collapse (read)" : "up collapse");
}

} // namespace

bool hc_mix_fused_supported(const Weight& down, const Weight& up, std::int32_t hidden,
                            std::int32_t streams, std::int32_t rank,
                            std::int32_t columns) noexcept {
    return bf16_contiguous(down) && bf16_contiguous(up) && columns >= 1 &&
           columns <= kHcMixFusedMaxColumns && (hidden == kHidden || hidden == kHiddenQwen4) &&
           streams == kStreams && rank > 0 && rank % 8 == 0 && rank <= kMaxRank &&
           down.k == kStreams * hidden && (down.n == rank || down.n == rank + kStreams) &&
           up.n == kStreams * hidden && up.k == rank;
}

std::size_t hc_mix_fused_workspace_bytes(std::int32_t down_rows, std::int32_t streams,
                                         std::int32_t columns) noexcept {
    return hc_mix_fused_inv_offset(down_rows, streams, columns) +
           (static_cast<std::size_t>(streams) * columns * sizeof(float) + 255) / 256 * 256;
}

void hc_mix_fused(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                  const Weight& up, std::int32_t streams, std::int32_t rank, float eps, Tensor& x,
                  Tensor* inject, void* partials, cudaStream_t stream) {
    if (!hc_mix_fused_supported(down, up, x.ne[0], streams, rank, residual.ne[1]) ||
        reinterpret_cast<std::uintptr_t>(residual.data) % 16 != 0) {
        throw std::invalid_argument("hyper_connection_mix: the fused route does not serve this problem");
    }
    if (inject != nullptr && down.n != rank + streams) {
        throw std::invalid_argument(
            "hyper_connection_mix: injects need the down projection's injection rows");
    }
    if (x.ne[0] == kHiddenQwen4) {
        launch<Bf16Codec, kHiddenQwen4>(residual, norm_weight, bf16_params(down), bf16_params(up), down.n, rank,
                                        streams, eps, x, inject, partials, stream);
        return;
    }
    launch<Bf16Codec>(residual, norm_weight, bf16_params(down), bf16_params(up), down.n, rank,
                      streams, eps, x, inject, partials, stream);
}

void hc_mix_int8_qwen4_fused(const Tensor& residual, const Tensor& norm_weight,
                             const HcInt8Weights& down, const HcInt8Weights& up,
                             std::int32_t streams, std::int32_t rank, float eps, Tensor& x,
                             Tensor* inject, void* partials, cudaStream_t stream,
                             const HcMixReadTail* read) {
    const Int8Codec::Params dp{down.codes, down.scales, down.k, down.k / kHcInt8Group};
    const Int8Codec::Params up_p{up.codes, up.scales, up.k, up.k / kHcInt8Group};
    launch<Int8Codec, kHiddenQwen4>(residual, norm_weight, dp, up_p, down.n, rank, streams, eps, x,
                                    inject, partials, stream, read);
}

namespace {

template <int H>
void launch_down_partials_int8(const Tensor& residual, const Tensor& norm_weight, const HcInt8Weights& down,
                               std::int32_t streams, float eps, void* partials, cudaStream_t stream,
                               const void* fold_y, const float* fold_inject) {
    const auto configure = [](auto kernel) {
        const cudaError_t error = cudaFuncSetAttribute(kernel,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(kDownSharedBytes<H>));
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string("hyper_connection_mix: shared memory: ") +
                                     cudaGetErrorString(error));
        }
        return true;
    };
    const bool fold = fold_y != nullptr;
    if (fold) {
        const bool configured = cuda_device_value_once(
            [&] { return configure(hc_down_partials_kernel<Int8Codec, true, H>); });
        (void)configured;
    } else {
        const bool configured = cuda_device_value_once(
            [&] { return configure(hc_down_partials_kernel<Int8Codec, false, H>); });
        (void)configured;
    }
    const int columns = residual.ne[1];
    auto* inv         = reinterpret_cast<float*>(static_cast<std::byte*>(partials) +
                                                 hc_mix_fused_inv_offset(down.n, streams, columns));
    const Int8Codec::Params params{down.codes, down.scales, down.k, down.k / kHcInt8Group};
    auto* kernel = fold ? hc_down_partials_kernel<Int8Codec, true, H>
                        : hc_down_partials_kernel<Int8Codec, false, H>;
    kernel<<<dim3((down.n + kDownRowsOf<H> - 1) / kDownRowsOf<H>, streams), kDownThreadsOf<H>, kDownSharedBytes<H>,
             stream>>>(static_cast<const bf16*>(residual.data),
                       static_cast<const float*>(norm_weight.data), params, down.n, columns, eps,
                       static_cast<float*>(partials), inv, static_cast<const bf16*>(fold_y),
                       fold_inject);
    check_mix_launch(fold ? "int8 down partials (fold)" : "int8 down partials");
}

} // namespace

// The hidden size is the residual's per-stream width: Flash-Next's 2560 or Qwen4-35B-A3B's 2048.
void hc_mix_down_partials_int8(const Tensor& residual, const Tensor& norm_weight,
                               const HcInt8Weights& down, std::int32_t streams, float eps,
                               void* partials, cudaStream_t stream, const void* fold_y,
                               const float* fold_inject) {
    if (residual.ne[0] == static_cast<std::int64_t>(streams) * kHiddenQwen4) {
        launch_down_partials_int8<kHiddenQwen4>(residual, norm_weight, down, streams, eps, partials, stream, fold_y,
                                                fold_inject);
        return;
    }
    launch_down_partials_int8<kHidden>(residual, norm_weight, down, streams, eps, partials, stream, fold_y,
                                       fold_inject);
}

} // namespace ninfer::ops::detail
