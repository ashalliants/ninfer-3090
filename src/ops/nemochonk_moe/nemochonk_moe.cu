// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Implements: include/ninfer/ops/nemochonk_moe.h
//
// The routed experts take one of two paths, chosen on the host by T.
//
// T = 1 (single-lane decode), three launches:
//   up      grid (pairs, I/128): one warp per 32 rows of W1 (one MXFP8 group of h), 4 warps per block. The
//           block codes q(z_t) into shared memory first; each warp streams its 32 rows' codes once, decodes
//           them to BF16 in registers and multiplies on the tensor cores (m16n8k16, the token in column 0),
//           then applies the clamped ReLU^2 and q over its 32 outputs and stores g as BF16.
//   down    grid (pairs, L/32): 4 warps per 32 rows of W2, two 16-row tiles x two halves of K, joined in
//           shared memory; writes weight * (W2 g) per pair.
//   combine sums the top_k pairs of each token in slot order.
// Two kernels rather than one with a grid-wide sync: the down projection needs all of g (every W1 row) for
// a pair, and a cooperative launch would cap the grid at the resident blocks and force both phases into one
// block shape; g is 8 KB per pair and stays in L2 between the launches, and the launches are graph-captured
// by the model. At decode (T = 1, top 10) the up kernel runs 320 blocks and the down kernel 240, each reading
// the 1.67 MB halves of 10 records once: about 33 MB, memory-bound.
//
// T >= 2 (batched decode, prefill), grouped by expert, four launches:
//   group   one block groups the (token, slot) pairs by expert into tiles of up to 32 pairs of one expert (a
//           tile list sized from T, top_k and E only, unused entries empty, so the grid is graph-safe); the
//           other blocks code q(z) for every token once into xq.
//   up      grid (tiles, I/128): per tile, 4 warps x 32 rows of the tile's expert's W1, the tile's pairs as the
//           MMA's N (4 column tiles of 8); the codes stream from the record once per (tile, row block) and each
//           K step's activations are staged in shared memory for the four warps. Epilogue as the T = 1 kernel.
//   down    grid (tiles, L/128): the same for W2 and g, writing weight * (W2 g) per pair.
//   combine as above.
// An expert named by n pairs is read ceil(n / 32) times per call instead of n times: at T = 2048, top 10 and
// E = 512 at most 832 record reads instead of 20,480 (the tiles of one expert are adjacent in the grid and run
// together, so the repeat reads can hit L2; not measured yet). Each pair's rows keep the T = 1 path's K order,
// so a token's output is bit-identical whichever path, T or batch it runs in.
//
// Tensor-core layout. The MMA's K order is free as long as A and B agree, so each lane c (= lane % 4) of a
// row owns a whole MX group G = 4q + c of that row: one 16-byte load of 32 codes. Word i of the load holds
// elements 8i..8i+7 (nibble k = element 8i + k); pair (i, j) is the BF16x2 (element 8i + j, element 8i + j + 4),
// which one shift and mask place for all four j. MMA tile t uses pairs (t/2, 2(t%2)) at K slots 2c, 2c+1 and
// (t/2, 2(t%2) + 1) at slots 2c+8, 2c+9. The activations are stored permuted the same way (pair p = 4i + j at
// BF16 positions 2p, 2p+1), so lane c of column 0 reads its group's 16 B-operand words with four 16-byte loads.
// The weight scale 2^(s-127) is folded into A (exact in BF16) and the activation scale into B, so a row's
// accumulator runs over the whole K without a per-group epilogue.

#include "ninfer/ops/nemochonk_moe.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/mma.cuh"
#include "ops/common/score_id_order.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// ------------------------------------------------------------------------------------------------ shared maths

// 2^k as FP32 for k in [-149, 127] (exact; subnormal below -126).
__device__ __forceinline__ float pow2f(int k) {
    return k >= -126 ? __int_as_float((k + 127) << 23) : __int_as_float(1 << (k + 149));
}

// The MXFP8 scale exponent: the smallest e with amax / 2^e <= 448, from the FP64 quotient (exact), clamped to
// [-127, 127]; amax 0 gives -127.
__device__ __forceinline__ int mx_scale_exponent(float amax) {
    if (!(amax > 0.0f)) { return -127; }
    int e          = 0;
    const double m = frexp(static_cast<double>(amax) / 448.0, &e);
    if (m == 0.5) { --e; }
    return min(max(e, -127), 127);
}

// e4m3(x / 2^e) * 2^e: round to nearest even, saturating. Exact in FP32.
__device__ __forceinline__ float mx_code(float x, int e) {
    const __nv_fp8_storage_t code = __nv_cvt_float_to_fp8(x * pow2f(-e), __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3))) * pow2f(e);
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset)); }
    return v;
}

__device__ __forceinline__ float relu2_clamp_f(float x, float clamp) {
    const float r = fmaxf(clamp * tanhf(x / clamp), 0.0f);
    return r * r;
}

// Position of element e (0..31) of an MX group in the permuted activation order (pair p = 4i + j holds
// elements 8i + j and 8i + j + 4 at positions 2p and 2p + 1).
__device__ __forceinline__ int pair_position(int e) {
    return 2 * (4 * (e >> 3) + (e & 3)) + ((e >> 2) & 1);
}

// ------------------------------------------------------------------------------------------------ router

// log(sigmoid(x)) without overflow or underflow for finite x.
__device__ __forceinline__ float log_sigmoid(float x) {
    return x < 0.0f ? x - log1pf(expf(x)) : -log1pf(expf(-x));
}

constexpr int kRouteThreads = 256;

__global__ void __launch_bounds__(kRouteThreads)
    route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int experts, int top_k,
                 float routed_scale, std::int32_t* __restrict__ ids, float* __restrict__ weights) {
    __shared__ float sig[kNemochonkMoeMaxExperts];
    __shared__ float key[kNemochonkMoeMaxExperts];
    __shared__ unsigned char taken[kNemochonkMoeMaxExperts];
    __shared__ unsigned long long warp_best[kRouteThreads / 32];
    __shared__ std::int32_t chosen[kNemochonkMoeMaxTopK];
    const int t          = blockIdx.x;
    const float* row     = logits + static_cast<std::int64_t>(t) * experts;
    for (int e = threadIdx.x; e < experts; e += kRouteThreads) {
        const float s = 1.0f / (1.0f + expf(-row[e]));
        sig[e]        = s;
        key[e]        = s + bias[e];
        taken[e]      = 0;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int j = 0; j < top_k; ++j) {
        unsigned long long best = 0;
        for (int e = threadIdx.x; e < experts; e += kRouteThreads) {
            if (!taken[e]) {
                const unsigned long long k = score_id_order_key(key[e], e);
                best                       = k > best ? k : best;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_xor_sync(0xffffffffu, best, offset);
            best                           = other > best ? other : best;
        }
        if (lane == 0) { warp_best[warp] = best; }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long b = warp_best[0];
            for (int w = 1; w < kRouteThreads / 32; ++w) { b = warp_best[w] > b ? warp_best[w] : b; }
            const std::int32_t id = id_from_order_key(b);
            chosen[j]             = id;
            if (id >= 0 && id < experts) { taken[id] = 1; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum = 0.0f, low = INFINITY;
        for (int j = 0; j < top_k; ++j) {
            if (chosen[j] < experts) {
                sum += sig[chosen[j]];
                low = fminf(low, sig[chosen[j]]);
            }
        }
        // A selected logit below about -87 has a subnormal or zero FP32 s (expf(-logit) overflows below -88.7), so
        // s / sum would lose its precision, or be 0 / 0 when every selected s is 0. Then the weights come from
        // log s = logit - log1p(e^logit) (or -log1p(e^-logit) for logit >= 0) instead: exp(log s - max log s),
        // normalised. The same ratio, with no underflow.
        const bool tiny = !(low >= FLT_MIN);
        float top       = -INFINITY;
        if (tiny) {
            for (int j = 0; j < top_k; ++j) { top = chosen[j] < experts ? fmaxf(top, log_sigmoid(row[chosen[j]])) : top; }
            sum = 0.0f;
            for (int j = 0; j < top_k; ++j) { sum += chosen[j] < experts ? expf(log_sigmoid(row[chosen[j]]) - top) : 0.0f; }
        }
        for (int j = 0; j < top_k; ++j) {
            const std::int32_t id = chosen[j];
            const float s         = id < experts ? (tiny ? expf(log_sigmoid(row[id]) - top) : sig[id]) : 0.0f;
            ids[static_cast<std::int64_t>(t) * top_k + j]     = id;
            weights[static_cast<std::int64_t>(t) * top_k + j] = id < experts ? s / sum * routed_scale : 0.0f;
        }
    }
}

// ------------------------------------------------------------------------------------------------ experts

constexpr int kWarps   = 4;
constexpr int kThreads = kWarps * 32;

struct RecordArgs {
    const long long* records; // I64 [E]
    int experts;
    int latent;
    int inter;
    unsigned long long up_code, up_scale, down_code, down_scale;
};

// The record of `pair`'s expert; traps on a contract violation the host cannot see.
__device__ __forceinline__ const unsigned char* record_of(const RecordArgs& r, const std::int32_t* ids, int pair) {
    const std::int32_t id = ids[pair];
    if (id < 0 || id >= r.experts) { __trap(); }
    const auto address = static_cast<unsigned long long>(r.records[id]);
    if (address == 0 || (address & 15ull) != 0) { __trap(); }
    return reinterpret_cast<const unsigned char*>(address);
}

// E2M1 x 2^(s - 127) as BF16 for a scale byte s <= 252 (s = 0 is the subnormal 2^-127).
__device__ __forceinline__ __nv_bfloat162 scale_pair(unsigned s) {
    const unsigned bits = s ? (s << 7) : 0x0040u;
    return __halves2bfloat162(__ushort_as_bfloat16(static_cast<unsigned short>(bits)),
                              __ushort_as_bfloat16(static_cast<unsigned short>(bits)));
}

// Pair (i, j) of a code word w (nibble k = element 8i + k): BF16x2 (element 8i + j, element 8i + j + 4), times
// the group scale. The nibble's magnitude bits go to BF16 bits 6..8 (exponent low bits and mantissa top bit)
// and its sign to bit 15, which is e2m1 * 2^-126 exactly (code 1 is the subnormal 2^-127); two exact BF16
// multiplies then apply 2^126 and the scale.
__device__ __forceinline__ unsigned decode_pair(unsigned w, int j, __nv_bfloat162 scale) {
    const unsigned mag  = (j <= 1 ? (w << (6 - 4 * j)) : (w >> (4 * j - 6))) & 0x01C001C0u;
    const unsigned sign = (w << (12 - 4 * j)) & 0x80008000u;
    unsigned bits       = mag | sign;
    __nv_bfloat162 v;
    std::memcpy(&v, &bits, sizeof(v));
    const __nv_bfloat162 two126 = __halves2bfloat162(__ushort_as_bfloat16(0x7E80), __ushort_as_bfloat16(0x7E80));
    v                           = __hmul2(__hmul2(v, two126), scale);
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ unsigned word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// One K step (four MX groups, one per lane c) of `Rows` rows: the lane's codes, scales and B words.
template <int Rows> struct Stage {
    uint4 codes[Rows];
    __nv_bfloat162 scale[Rows];
    uint4 b[4];
};

// Loads lane c's group G of rows row[0..Rows) and, for column-0 lanes, its 32 activations (permuted BF16).
template <int Rows>
__device__ __forceinline__ void load_stage(Stage<Rows>& st, const unsigned char* codes, const unsigned char* scales,
                                           const int (&row)[Rows], int code_row_bytes, int groups, int group,
                                           bool b_lane, const __nv_bfloat16* act) {
    const bool valid = group < groups;
#pragma unroll
    for (int k = 0; k < Rows; ++k) {
        if (valid) {
            st.codes[k] = *reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(row[k]) * code_row_bytes +
                                                          static_cast<std::int64_t>(group) * 16);
            st.scale[k] = scale_pair(scales[static_cast<std::int64_t>(row[k]) * groups + group]);
        } else {
            st.codes[k] = make_uint4(0, 0, 0, 0);
            st.scale[k] = scale_pair(127);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        st.b[k] = valid && b_lane ? reinterpret_cast<const uint4*>(act + 32 * group)[k] : make_uint4(0, 0, 0, 0);
    }
}

// The 8 MMA tiles of one stage for Rows / 2 row tiles (rows 2m and 2m + 1 of the stage are row r and r + 8 of
// tile m).
template <int Rows>
__device__ __forceinline__ void mma_stage(const Stage<Rows>& st, float (&acc)[Rows / 2][4]) {
    const unsigned bw[16] = {st.b[0].x, st.b[0].y, st.b[0].z, st.b[0].w, st.b[1].x, st.b[1].y, st.b[1].z, st.b[1].w,
                             st.b[2].x, st.b[2].y, st.b[2].z, st.b[2].w, st.b[3].x, st.b[3].y, st.b[3].z, st.b[3].w};
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int i = t >> 1, j = (t & 1) * 2;
#pragma unroll
        for (int m = 0; m < Rows / 2; ++m) {
            const unsigned w0 = word_of(st.codes[2 * m], i), w1 = word_of(st.codes[2 * m + 1], i);
            mma_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], decode_pair(w0, j, st.scale[2 * m]),
                     decode_pair(w1, j, st.scale[2 * m + 1]), decode_pair(w0, j + 1, st.scale[2 * m]),
                     decode_pair(w1, j + 1, st.scale[2 * m + 1]), bw[2 * t], bw[2 * t + 1]);
        }
    }
}

// Streams K steps q = q0, q0 + step, ... (four groups each) of `Rows` rows, double buffered.
template <int Rows>
__device__ __forceinline__ void run_rows(const unsigned char* codes, const unsigned char* scales,
                                         const int (&row)[Rows], int code_row_bytes, int groups, int q0, int step,
                                         bool b_lane, const __nv_bfloat16* act, float (&acc)[Rows / 2][4]) {
    const int c     = threadIdx.x & 3;
    const int steps = (groups + 3) / 4;
    if (q0 >= steps) { return; }
    Stage<Rows> cur, next;
    load_stage(next, codes, scales, row, code_row_bytes, groups, 4 * q0 + c, b_lane, act);
    for (int q = q0; q < steps; q += step) {
        cur = next;
        if (q + step < steps) {
            load_stage(next, codes, scales, row, code_row_bytes, groups, 4 * (q + step) + c, b_lane, act);
        }
        mma_stage(cur, acc);
    }
}

// q(z_t) (or z_t) in shared memory, permuted; then W1 rows, the activation and q(h) into g (permuted BF16).
__global__ void __launch_bounds__(kThreads)
    mxfp4_up_kernel(const __nv_bfloat16* __restrict__ z, const std::int32_t* __restrict__ ids, int top_k,
                    RecordArgs rec, float clamp, bool act_mxfp8, __nv_bfloat16* __restrict__ g) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* x        = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    const int pair = blockIdx.x, t = pair / top_k;
    const int L = rec.latent, I = rec.inter, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const __nv_bfloat16* zt = z + static_cast<std::int64_t>(t) * L;
    for (int group = warp; group < L / 32; group += kWarps) {
        float v = __bfloat162float(zt[32 * group + lane]);
        if (act_mxfp8) { v = mx_code(v, mx_scale_exponent(warp_max(fabsf(v)))); }
        x[32 * group + pair_position(lane)] = __float2bfloat16_rn(v); // exact (see the header)
    }
    __syncthreads();

    const int base = (blockIdx.y * kWarps + warp) * 32;
    if (base >= I) { return; }
    const unsigned char* record = record_of(rec, ids, pair);
    const int r = lane >> 2, c = lane & 3;
    const int row[4] = {base + r, base + r + 8, base + 16 + r, base + 24 + r};
    float acc[2][4]  = {};
    run_rows<4>(record + rec.up_code, record + rec.up_scale, row, L / 2, L / 32, 0, 1, lane < 4, x, acc);

    // Column 0 (lanes c == 0) holds rows r, r + 8 (tile 0) and 16 + r, 24 + r (tile 1): one MX group of h.
    float h[4] = {relu2_clamp_f(acc[0][0], clamp), relu2_clamp_f(acc[0][2], clamp), relu2_clamp_f(acc[1][0], clamp),
                  relu2_clamp_f(acc[1][2], clamp)};
    if (act_mxfp8) {
        const float local = c == 0 ? fmaxf(fmaxf(h[0], h[1]), fmaxf(h[2], h[3])) : 0.0f;
        const int e       = mx_scale_exponent(warp_max(local));
#pragma unroll
        for (int k = 0; k < 4; ++k) { h[k] = mx_code(h[k], e); }
    }
    if (c == 0) {
        __nv_bfloat16* out  = g + static_cast<std::int64_t>(pair) * I + base;
        const int within[4] = {r, r + 8, 16 + r, 24 + r};
#pragma unroll
        for (int k = 0; k < 4; ++k) { out[pair_position(within[k])] = __float2bfloat16_rn(h[k]); }
    }
}

// weight * (W2 g) for 32 rows: warp w takes row tile w & 1 and K half w >> 1.
__global__ void __launch_bounds__(kThreads)
    mxfp4_down_kernel(const __nv_bfloat16* __restrict__ g, const std::int32_t* __restrict__ ids,
                      const float* __restrict__ weights, RecordArgs rec, float* __restrict__ partial) {
    __shared__ float half_sum[2][16];
    const int pair = blockIdx.x, L = rec.latent, I = rec.inter;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = warp & 1, khalf = warp >> 1;
    const int r = lane >> 2, c = lane & 3;
    const int base   = blockIdx.y * 32 + tile * 16;
    const int row[2] = {base + r, base + r + 8};
    const unsigned char* record = record_of(rec, ids, pair);
    float acc[1][4] = {};
    run_rows<2>(record + rec.down_code, record + rec.down_scale, row, I / 2, I / 32, khalf, 2, lane < 4,
                g + static_cast<std::int64_t>(pair) * I, acc);
    if (khalf == 1 && c == 0) {
        half_sum[tile][r]     = acc[0][0];
        half_sum[tile][r + 8] = acc[0][2];
    }
    __syncthreads();
    if (khalf == 0 && c == 0) {
        const float w = weights[pair];
        float* out    = partial + static_cast<std::int64_t>(pair) * L;
        out[row[0]]   = (acc[0][0] + half_sum[tile][r]) * w;
        out[row[1]]   = (acc[0][2] + half_sum[tile][r + 8]) * w;
    }
}

__global__ void combine_kernel(const float* __restrict__ partial, int latent, int top_k, std::int64_t total,
                               float* __restrict__ out) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t t = i / latent, m = i % latent;
        const float* p       = partial + t * top_k * latent + m;
        float sum            = 0.0f;
        for (int j = 0; j < top_k; ++j) { sum += p[static_cast<std::int64_t>(j) * latent]; }
        out[i] = sum;
    }
}

// ------------------------------------------------------------------------------------------------ grouped experts

constexpr int kTileTokens   = 32;                     // pairs per tile: the grouped GEMM's N
constexpr int kTileNt       = kTileTokens / 8;        // m16n8 column tiles per warp
constexpr int kStepChunks   = kTileTokens * 16;       // 16-byte B chunks per K step (4 groups x 64 B per pair)
constexpr int kChunksPerThr = kStepChunks / kThreads; // B chunks each thread stages per step
constexpr int kGroupThreads = 1024;
static_assert(kNemochonkMoeMaxExperts % kGroupThreads == 0, "the scan gives each thread whole experts");
static_assert(kStepChunks % kThreads == 0 && kThreads % 16 == 0, "B staging covers the step exactly");

// Where chunk k (0..3) of MX group `group` (0..3 within the step) of tile pair n sits in the step's shared B tile:
// pair n's 64-byte groups in order, the chunks of a group XOR-swizzled so the 8 lanes of a 16-byte load phase
// (pairs n, n + 1 of one column tile x the four groups) hit 8 different 16-byte bank quads.
__host__ __device__ __forceinline__ int b_chunk(int n, int group, int k) {
    return n * 16 + 4 * group + (k ^ ((group >> 1) | ((n & 1) << 1)));
}

// Block 0 groups the pairs by expert; blocks 1.. code the activations.
//
// Grouping: count[e] = pairs naming e; the pairs are scattered into `sorted` by expert (ascending ids; the order of
// one expert's pairs is unspecified: every pair is a column of its own, so it changes no result), and `tiles`
// gets one entry {expert, first index into sorted, pairs (1..32), 0} per 32 pairs of an expert, ascending, then
// {0, 0, 0, 0} up to max_tiles. sum_e ceil(n_e / 32) <= min(E, P) + P / 32 = max_tiles, so the list always fits.
//
// Coding: xq[t] = q(z[:, t]) (or z) as BF16, permuted per MX group as the T = 1 up kernel stores it in shared
// memory, one warp per group of 32.
__global__ void __launch_bounds__(kGroupThreads)
    group_quant_kernel(const std::int32_t* __restrict__ ids, int pairs, int experts, int max_tiles,
                       std::int32_t* __restrict__ sorted, int4* __restrict__ tiles,
                       const __nv_bfloat16* __restrict__ z, std::int64_t z_groups, bool act_mxfp8,
                       __nv_bfloat16* __restrict__ xq) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (blockIdx.x > 0) {
        const std::int64_t stride = static_cast<std::int64_t>(gridDim.x - 1) * (kGroupThreads / 32);
        for (std::int64_t group = static_cast<std::int64_t>(blockIdx.x - 1) * (kGroupThreads / 32) + warp;
             group < z_groups; group += stride) {
            float v = __bfloat162float(z[group * 32 + lane]);
            if (act_mxfp8) { v = mx_code(v, mx_scale_exponent(warp_max(fabsf(v)))); }
            xq[group * 32 + pair_position(lane)] = __float2bfloat16_rn(v); // exact (see the header)
        }
        return;
    }

    __shared__ int count[kNemochonkMoeMaxExperts];
    __shared__ int cursor[kNemochonkMoeMaxExperts];
    __shared__ int2 warp_total[kGroupThreads / 32];
    for (int e = threadIdx.x; e < kNemochonkMoeMaxExperts; e += kGroupThreads) { count[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += kGroupThreads) {
        const std::int32_t id = ids[p];
        if (id < 0 || id >= experts) { __trap(); }
        atomicAdd(&count[id], 1);
    }
    __syncthreads();

    // Exclusive scan of (pairs, tiles) per expert; thread i owns experts kPer * i .. kPer * i + kPer - 1.
    constexpr int kPer = kNemochonkMoeMaxExperts / kGroupThreads;
    const int e0       = threadIdx.x * kPer;
    int n[kPer];
    int2 local = make_int2(0, 0);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        n[i] = count[e0 + i];
        local.x += n[i];
        local.y += (n[i] + kTileTokens - 1) / kTileTokens;
    }
    int2 incl = local;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, incl.x, offset), y = __shfl_up_sync(0xffffffffu, incl.y, offset);
        if (lane >= offset) {
            incl.x += x;
            incl.y += y;
        }
    }
    if (lane == 31) { warp_total[warp] = incl; }
    __syncthreads();
    if (warp == 0) {
        int2 v = warp_total[lane];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, v.x, offset), y = __shfl_up_sync(0xffffffffu, v.y, offset);
            if (lane >= offset) {
                v.x += x;
                v.y += y;
            }
        }
        warp_total[lane] = v;
    }
    __syncthreads();
    int2 start = make_int2(incl.x - local.x, incl.y - local.y);
    if (warp > 0) {
        start.x += warp_total[warp - 1].x;
        start.y += warp_total[warp - 1].y;
    }
    const int used_tiles = warp_total[kGroupThreads / 32 - 1].y;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        cursor[e0 + i] = start.x;
        for (int k = 0; k * kTileTokens < n[i]; ++k) {
            tiles[start.y + k] = make_int4(e0 + i, start.x + k * kTileTokens, min(kTileTokens, n[i] - k * kTileTokens), 0);
        }
        start.x += n[i];
        start.y += (n[i] + kTileTokens - 1) / kTileTokens;
    }
    for (int t = used_tiles + threadIdx.x; t < max_tiles; t += kGroupThreads) { tiles[t] = make_int4(0, 0, 0, 0); }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += kGroupThreads) { sorted[atomicAdd(&cursor[ids[p]], 1)] = p; }
}

// Lane c's MX group of one K step for its four rows (as load_stage, without the activations).
struct AStage {
    uint4 codes[4];
    __nv_bfloat162 scale[4];
};

__device__ __forceinline__ void load_a(AStage& st, const unsigned char* codes, const unsigned char* scales,
                                       const int (&row)[4], int code_row_bytes, int groups, int group, bool valid) {
    valid = valid && group < groups;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (valid) {
            st.codes[k] = *reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(row[k]) * code_row_bytes +
                                                          static_cast<std::int64_t>(group) * 16);
            st.scale[k] = scale_pair(scales[static_cast<std::int64_t>(row[k]) * groups + group]);
        } else {
            st.codes[k] = make_uint4(0, 0, 0, 0);
            st.scale[k] = scale_pair(127);
        }
    }
}

// The 8 MMA tiles of one K step for the warp's 32 rows (two m16 tiles) and every used column tile. Lane (r, c)
// takes the B operand of tile pair nt * 8 + r, group c: the same K slots as its A operand (see the file comment).
// Each accumulator sees tiles t = 0..7 in order, as mma_stage does.
__device__ __forceinline__ void mma_step_grouped(const AStage& a, const uint4* bsm, int r, int c, int count,
                                                 float (&acc)[2][kTileNt][4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 bv[kTileNt];
#pragma unroll
        for (int nt = 0; nt < kTileNt; ++nt) { bv[nt] = bsm[b_chunk(nt * 8 + r, c, i)]; }
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * jj;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const unsigned w0 = word_of(a.codes[2 * m], i), w1 = word_of(a.codes[2 * m + 1], i);
                const unsigned a0 = decode_pair(w0, j, a.scale[2 * m]), a1 = decode_pair(w1, j, a.scale[2 * m + 1]);
                const unsigned a2 = decode_pair(w0, j + 1, a.scale[2 * m]);
                const unsigned a3 = decode_pair(w1, j + 1, a.scale[2 * m + 1]);
#pragma unroll
                for (int nt = 0; nt < kTileNt; ++nt) {
                    if (nt * 8 < count) { // block-uniform
                        mma_bf16(acc[m][nt][0], acc[m][nt][1], acc[m][nt][2], acc[m][nt][3], a0, a1, a2, a3,
                                 word_of(bv[nt], 2 * jj), word_of(bv[nt], 2 * jj + 1));
                    }
                }
            }
        }
    }
}

// One tile (an expert and up to 32 of its pairs) x 128 rows of the expert's up (kUp: W1, K = L, B = xq of the
// pairs' tokens, out g) or down matrix (W2, K = I, B = g of the pairs, out weight * W2 g into partial). The
// expert's codes stream from its record once per tile and row block (double buffered in registers); the B
// operand of each K step is staged in shared memory (double buffered) for the four warps.
//
// Every output row runs the same K order as the T = 1 kernels (up: steps in order; down: even steps and odd
// steps in two accumulators, summed at the end, as the down kernel's two K halves), so a pair's result does not
// depend on which tile or column it lands in, nor on T.
template <bool kUp>
__global__ void __launch_bounds__(kThreads)
    grouped_kernel(const __nv_bfloat16* __restrict__ act, const std::int32_t* __restrict__ sorted,
                   const int4* __restrict__ tiles, int top_k, RecordArgs rec, const float* __restrict__ weights,
                   float clamp, bool act_mxfp8, __nv_bfloat16* __restrict__ g, float* __restrict__ partial) {
    __shared__ __align__(16) uint4 bsm[2][kStepChunks];
    const int4 tile  = tiles[blockIdx.x];
    const int count  = tile.z;
    if (count == 0) { return; } // an unused tile entry (block-uniform)
    const int L = rec.latent, I = rec.inter;
    const int K = kUp ? L : I, rows = kUp ? I : L;
    const int groups = K / 32, steps = (groups + 3) / 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = lane >> 2, c = lane & 3;
    const int base    = (blockIdx.y * kWarps + warp) * 32;
    const bool active = base < rows; // warp-uniform; inactive warps still stage B and join the barriers

    const auto address = static_cast<unsigned long long>(rec.records[tile.x]);
    if (address == 0 || (address & 15ull) != 0) { __trap(); }
    const auto* record          = reinterpret_cast<const unsigned char*>(address);
    const unsigned char* codes  = record + (kUp ? rec.up_code : rec.down_code);
    const unsigned char* scales = record + (kUp ? rec.up_scale : rec.down_scale);
    const int row[4]            = {base + r, base + r + 8, base + 16 + r, base + 24 + r};

    // This thread stages chunk sk of group sg of pairs n = threadIdx.x / 16 + 8 s, s = 0..kChunksPerThr - 1.
    const int sg = (threadIdx.x >> 2) & 3, sk = threadIdx.x & 3;
    const __nv_bfloat16* src[kChunksPerThr];
#pragma unroll
    for (int s = 0; s < kChunksPerThr; ++s) {
        const int n = (threadIdx.x >> 4) + (kThreads / 16) * s;
        src[s]      = nullptr;
        if (n < count) {
            const std::int32_t pair = sorted[tile.y + n];
            src[s] = kUp ? act + static_cast<std::int64_t>(pair / top_k) * L : act + static_cast<std::int64_t>(pair) * I;
        }
    }
    const auto load_b = [&](int q, uint4 (&v)[kChunksPerThr]) {
        const int group = 4 * q + sg;
#pragma unroll
        for (int s = 0; s < kChunksPerThr; ++s) {
            v[s] = src[s] != nullptr && group < groups ? reinterpret_cast<const uint4*>(src[s] + 32 * group)[sk]
                                                       : make_uint4(0, 0, 0, 0);
        }
    };
    const auto store_b = [&](uint4* buf, const uint4 (&v)[kChunksPerThr]) {
#pragma unroll
        for (int s = 0; s < kChunksPerThr; ++s) { buf[b_chunk((threadIdx.x >> 4) + (kThreads / 16) * s, sg, sk)] = v[s]; }
    };

    float acc[kUp ? 1 : 2][2][kTileNt][4] = {};
    AStage a_next;
    uint4 b_next[kChunksPerThr];
    load_a(a_next, codes, scales, row, K / 2, groups, c, active);
    load_b(0, b_next);
    store_b(bsm[0], b_next);
    __syncthreads();
    for (int q = 0; q < steps; ++q) {
        const AStage a_cur = a_next;
        const bool more    = q + 1 < steps;
        if (more) {
            load_a(a_next, codes, scales, row, K / 2, groups, 4 * (q + 1) + c, active);
            load_b(q + 1, b_next);
        }
        if (active) {
            if constexpr (kUp) {
                mma_step_grouped(a_cur, bsm[q & 1], r, c, count, acc[0]);
            } else {
                if ((q & 1) == 0) { mma_step_grouped(a_cur, bsm[0], r, c, count, acc[0]); }
                else { mma_step_grouped(a_cur, bsm[1], r, c, count, acc[1]); }
            }
        }
        if (more) { store_b(bsm[(q + 1) & 1], b_next); }
        __syncthreads();
    }
    if (!active) { return; }

    // Accumulator (m, nt): c0, c1 = rows (r, r + 8 of m-tile m), column 2c, 2c + 1 ... as the MMA lays them out:
    // element col of column pair 2c + col is acc[..][col] (row r) and acc[..][2 + col] (row r + 8).
    const int within[4] = {r, r + 8, 16 + r, 24 + r};
#pragma unroll
    for (int nt = 0; nt < kTileNt; ++nt) {
        if (nt * 8 >= count) { break; } // block-uniform
#pragma unroll
        for (int col = 0; col < 2; ++col) {
            const int n = nt * 8 + 2 * c + col;
            if constexpr (kUp) {
                // The warp's 32 rows are one MX group of h for each column: lanes with the same c hold it.
                float h[4] = {relu2_clamp_f(acc[0][0][nt][col], clamp), relu2_clamp_f(acc[0][0][nt][2 + col], clamp),
                              relu2_clamp_f(acc[0][1][nt][col], clamp), relu2_clamp_f(acc[0][1][nt][2 + col], clamp)};
                if (act_mxfp8) {
                    float amax = fmaxf(fmaxf(h[0], h[1]), fmaxf(h[2], h[3]));
#pragma unroll
                    for (int offset = 4; offset < 32; offset <<= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
                    }
                    const int e = mx_scale_exponent(amax);
#pragma unroll
                    for (int k = 0; k < 4; ++k) { h[k] = mx_code(h[k], e); }
                }
                if (n < count) {
                    __nv_bfloat16* out = g + static_cast<std::int64_t>(sorted[tile.y + n]) * I + base;
#pragma unroll
                    for (int k = 0; k < 4; ++k) { out[pair_position(within[k])] = __float2bfloat16_rn(h[k]); }
                }
            } else {
                if (n < count) {
                    const std::int32_t pair = sorted[tile.y + n];
                    const float w           = weights[pair];
                    float* out              = partial + static_cast<std::int64_t>(pair) * L + base;
                    out[within[0]]          = (acc[0][0][nt][col] + acc[1][0][nt][col]) * w;
                    out[within[1]]          = (acc[0][0][nt][2 + col] + acc[1][0][nt][2 + col]) * w;
                    out[within[2]]          = (acc[0][1][nt][col] + acc[1][1][nt][col]) * w;
                    out[within[3]]          = (acc[0][1][nt][2 + col] + acc[1][1][nt][2 + col]) * w;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ elementwise

template <class T> __device__ __forceinline__ float load_value(const T* p, std::int64_t i);
template <> __device__ __forceinline__ float load_value<float>(const float* p, std::int64_t i) { return p[i]; }
template <> __device__ __forceinline__ float load_value<__nv_bfloat16>(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}
__device__ __forceinline__ void store_value(float* p, std::int64_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_value(__nv_bfloat16* p, std::int64_t i, float v) {
    p[i] = __float2bfloat16_rn(v);
}

template <class In, class Out>
__global__ void relu2_clamp_kernel(const In* x, std::int64_t n, float clamp, Out* out) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        store_value(out, i, relu2_clamp_f(load_value(x, i), clamp));
    }
}

// One warp per group of 32 (n % 32 == 0, so every warp is full).
template <class In, class Out>
__global__ void mxfp8_kernel(const In* x, std::int64_t groups, Out* out) {
    const std::int64_t warps = static_cast<std::int64_t>(gridDim.x) * (blockDim.x / 32);
    const int lane           = threadIdx.x & 31;
    for (std::int64_t group = blockIdx.x * static_cast<std::int64_t>(blockDim.x / 32) + (threadIdx.x >> 5);
         group < groups; group += warps) {
        const std::int64_t i = group * 32 + lane;
        const float v        = load_value(x, i);
        store_value(out, i, mx_code(v, mx_scale_exponent(warp_max(fabsf(v)))));
    }
}

// ------------------------------------------------------------------------------------------------ host

void require(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool shape_is(const Tensor& t, std::int64_t n0, std::int64_t n1) {
    return t.ne[0] == n0 && t.ne[1] == n1 && t.ne[2] == 1 && t.ne[3] == 1;
}

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

unsigned grid_for(std::int64_t items, int per_block) {
    const std::int64_t blocks = (items + per_block - 1) / per_block;
    return static_cast<unsigned>(blocks < 4096 ? (blocks > 0 ? blocks : 1) : 4096);
}

void check_geometry(const NemochonkMxfp4RecordGeometry& g, const char* op) {
    for (const int d : {g.latent, g.intermediate}) {
        require(d >= 32 && d <= kNemochonkMoeMaxDim && d % 32 == 0, op, "L and I must be multiples of 32 in [32, 16384]");
    }
    for (const auto off : {g.up_code_offset, g.up_scale_offset, g.down_code_offset, g.down_scale_offset}) {
        require(off % 16 == 0, op, "record part offsets must be 16-byte aligned");
    }
}

template <class In, class Out, class Launch> void dispatch_dtypes(const Tensor& x, Tensor& out, Launch&& launch) {
    launch(static_cast<const In*>(x.data), static_cast<Out*>(out.data));
}

template <class Launch> void dispatch(const Tensor& x, Tensor& out, Launch&& launch) {
    if (x.dtype == DType::FP32 && out.dtype == DType::FP32) { dispatch_dtypes<float, float>(x, out, launch); }
    else if (x.dtype == DType::FP32) { dispatch_dtypes<float, __nv_bfloat16>(x, out, launch); }
    else if (out.dtype == DType::FP32) { dispatch_dtypes<__nv_bfloat16, float>(x, out, launch); }
    else { dispatch_dtypes<__nv_bfloat16, __nv_bfloat16>(x, out, launch); }
}

void check_elementwise(const Tensor& x, const Tensor& out, const char* op) {
    require((x.dtype == DType::BF16 || x.dtype == DType::FP32) && (out.dtype == DType::BF16 || out.dtype == DType::FP32),
            op, "x and out must be BF16 or FP32");
    require(x.is_contiguous() && out.is_contiguous(), op, "x and out must be contiguous");
    require(x.numel() == out.numel(), op, "x and out must have the same element count");
    require(x.numel() == 0 || (x.data != nullptr && out.data != nullptr), op, "data must be non-null");
    require(x.data != out.data || x.dtype == out.dtype, op, "in place needs the same dtype");
    if (x.data != out.data && x.numel() > 0) {
        const auto* xb = static_cast<const char*>(x.data);
        const auto* ob = static_cast<const char*>(out.data);
        require(xb + x.bytes() <= ob || ob + out.bytes() <= xb, op, "x and out must not partially overlap");
    }
}

} // namespace

void nemochonk_moe_route(const Tensor& logits, const Tensor& bias, int top_k, float routed_scale, Tensor& ids,
                         Tensor& weights, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_moe_route";
    require(logits.dtype == DType::FP32 && bias.dtype == DType::FP32, op, "logits and bias must be FP32");
    require(ids.dtype == DType::I32 && weights.dtype == DType::FP32, op, "ids must be I32 and weights FP32");
    for (const Tensor* t : {&logits, &bias, static_cast<const Tensor*>(&ids), static_cast<const Tensor*>(&weights)}) {
        require(t->is_contiguous(), op, "every tensor must be contiguous");
    }
    const int experts = logits.ne[0], tokens = logits.ne[1];
    require(logits.ne[2] == 1 && logits.ne[3] == 1, op, "logits must be [E, T]");
    require(experts >= 1 && experts <= kNemochonkMoeMaxExperts, op, "E must be in [1, 4096]");
    require(shape_is(bias, experts, 1), op, "bias must be [E]");
    require(top_k >= 1 && top_k <= experts && top_k <= kNemochonkMoeMaxTopK, op, "top_k must be in [1, min(E, 64)]");
    require(shape_is(ids, top_k, tokens) && shape_is(weights, top_k, tokens), op, "ids and weights must be [top_k, T]");
    require(std::isfinite(routed_scale), op, "routed_scale must be finite");
    if (tokens == 0) { return; }
    require(logits.data && bias.data && ids.data && weights.data, op, "data must be non-null");
    route_kernel<<<static_cast<unsigned>(tokens), kRouteThreads, 0, stream>>>(
        static_cast<const float*>(logits.data), static_cast<const float*>(bias.data), experts, top_k, routed_scale,
        static_cast<std::int32_t*>(ids.data), static_cast<float*>(weights.data));
    CUDA_CHECK(cudaGetLastError());
}

NemochonkMxfp4RecordGeometry nemochonk_mxfp4_record_geometry(const WeightGeometry& bank) {
    constexpr const char* op = "nemochonk_mxfp4_record_geometry";
    require(bank.format == QType::MXFP4 && bank.layout == QuantLayout::Mxfp4UpDownRecord && bank.shape.size() == 3, op,
            "bank must be mxfp4 in the mxfp4_up_down_record_v1 layout, shape [E, L, I]");
    const auto up   = mxfp4_record_part(bank, 0, ExpertPart::Up);
    const auto down = mxfp4_record_part(bank, 0, ExpertPart::Down);
    require(bank.shape[1] <= kNemochonkMoeMaxDim && bank.shape[2] <= kNemochonkMoeMaxDim, op, "L and I must be <= 16384");
    NemochonkMxfp4RecordGeometry g;
    g.latent            = static_cast<std::int32_t>(bank.shape[1]);
    g.intermediate      = static_cast<std::int32_t>(bank.shape[2]);
    g.up_code_offset    = up.code_offset;
    g.up_scale_offset   = up.scale_offset;
    g.down_code_offset  = down.code_offset;
    g.down_scale_offset = down.scale_offset;
    require(up.rows == bank.shape[2] && up.k == bank.shape[1] && down.rows == bank.shape[1] && down.k == bank.shape[2],
            op, "unexpected record part shapes");
    check_geometry(g, op);
    return g;
}

std::size_t nemochonk_mxfp4_experts_workspace_bytes(int latent, int intermediate, int top_k, int tokens) {
    require(latent > 0 && intermediate > 0 && top_k > 0 && tokens >= 0, "nemochonk_mxfp4_experts_workspace_bytes",
            "sizes must be positive");
    const auto pairs = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(tokens);
    std::size_t bytes = align256(pairs * intermediate * sizeof(__nv_bfloat16)) + align256(pairs * latent * sizeof(float));
    if (tokens >= 2) { // the grouped path: xq, the sorted pairs and the tile list (min(E, P) <= P bounds the tiles)
        bytes += align256(static_cast<std::size_t>(tokens) * latent * sizeof(__nv_bfloat16)) +
                 align256(pairs * sizeof(std::int32_t)) + align256((pairs + pairs / kTileTokens) * sizeof(int4));
    }
    return bytes;
}

void nemochonk_mxfp4_experts(const Tensor& z, const Tensor& ids, const Tensor& weights, const Tensor& record_ptrs,
                             const NemochonkMxfp4RecordGeometry& geometry, float clamp, bool act_mxfp8, Tensor& out,
                             WorkspaceArena& work, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_mxfp4_experts";
    check_geometry(geometry, op);
    const int L = geometry.latent, I = geometry.intermediate;
    require(z.dtype == DType::BF16 && ids.dtype == DType::I32 && weights.dtype == DType::FP32 &&
                record_ptrs.dtype == DType::I64 && out.dtype == DType::FP32,
            op, "dtypes must be z BF16, ids I32, weights FP32, record_ptrs I64, out FP32");
    for (const Tensor* t : {&z, &ids, &weights, &record_ptrs, static_cast<const Tensor*>(&out)}) {
        require(t->is_contiguous(), op, "every tensor must be contiguous");
    }
    const int tokens = z.ne[1], top_k = ids.ne[0], experts = record_ptrs.ne[0];
    require(shape_is(z, L, tokens), op, "z must be [L, T] with L = geometry.latent");
    require(top_k >= 1 && top_k <= kNemochonkMoeMaxTopK, op, "top_k must be in [1, 64]");
    require(shape_is(ids, top_k, tokens) && shape_is(weights, top_k, tokens), op, "ids and weights must be [top_k, T]");
    require(shape_is(record_ptrs, experts, 1) && experts >= 1 && experts <= kNemochonkMoeMaxExperts, op,
            "record_ptrs must be [E], 1 <= E <= 4096");
    require(shape_is(out, L, tokens), op, "out must be [L, T]");
    require(std::isfinite(clamp) && clamp > 0, op, "clamp must be positive and finite");
    if (tokens == 0) { return; }
    require(z.data && ids.data && weights.data && record_ptrs.data && out.data, op, "data must be non-null");

    const std::int64_t pairs = static_cast<std::int64_t>(top_k) * tokens;
    require(pairs <= INT_MAX / 2, op, "top_k * T must be below 2^30");
    auto scope        = work.scope();
    const auto g_span = work.alloc_bytes(align256(static_cast<std::size_t>(pairs) * I * sizeof(__nv_bfloat16)));
    const auto p_span = work.alloc_bytes(align256(static_cast<std::size_t>(pairs) * L * sizeof(float)));
    auto* g           = static_cast<__nv_bfloat16*>(g_span.data);
    auto* partial     = static_cast<float*>(p_span.data);

    const RecordArgs rec{static_cast<const long long*>(record_ptrs.data), experts, L, I, geometry.up_code_offset,
                         geometry.up_scale_offset, geometry.down_code_offset, geometry.down_scale_offset};
    const auto* ids_p = static_cast<const std::int32_t*>(ids.data);

    const auto* weights_p = static_cast<const float*>(weights.data);
    if (tokens >= 2) {
        const auto x_span     = work.alloc_bytes(align256(static_cast<std::size_t>(tokens) * L * sizeof(__nv_bfloat16)));
        const auto s_span     = work.alloc_bytes(align256(static_cast<std::size_t>(pairs) * sizeof(std::int32_t)));
        const int max_tiles   = static_cast<int>(std::min<std::int64_t>(experts, pairs) + pairs / kTileTokens);
        const auto t_span     = work.alloc_bytes(align256(static_cast<std::size_t>(max_tiles) * sizeof(int4)));
        auto* xq              = static_cast<__nv_bfloat16*>(x_span.data);
        auto* sorted          = static_cast<std::int32_t*>(s_span.data);
        auto* tiles           = static_cast<int4*>(t_span.data);
        const std::int64_t zg = static_cast<std::int64_t>(tokens) * (L / 32);
        const auto zblocks    = static_cast<unsigned>(std::min<std::int64_t>((zg + 31) / 32, 1024));
        group_quant_kernel<<<1 + zblocks, kGroupThreads, 0, stream>>>(ids_p, static_cast<int>(pairs), experts, max_tiles,
                                                                       sorted, tiles,
                                                                       static_cast<const __nv_bfloat16*>(z.data), zg,
                                                                       act_mxfp8, xq);
        CUDA_CHECK(cudaGetLastError());
        const unsigned row_blocks_up = static_cast<unsigned>((I + 32 * kWarps - 1) / (32 * kWarps));
        grouped_kernel<true><<<dim3(static_cast<unsigned>(max_tiles), row_blocks_up), kThreads, 0, stream>>>(
            xq, sorted, tiles, top_k, rec, nullptr, clamp, act_mxfp8, g, nullptr);
        CUDA_CHECK(cudaGetLastError());
        const unsigned row_blocks_down = static_cast<unsigned>((L + 32 * kWarps - 1) / (32 * kWarps));
        grouped_kernel<false><<<dim3(static_cast<unsigned>(max_tiles), row_blocks_down), kThreads, 0, stream>>>(
            g, sorted, tiles, top_k, rec, weights_p, clamp, act_mxfp8, nullptr, partial);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const dim3 up_grid(static_cast<unsigned>(pairs), static_cast<unsigned>((I + 32 * kWarps - 1) / (32 * kWarps)));
        mxfp4_up_kernel<<<up_grid, kThreads, static_cast<std::size_t>(L) * sizeof(__nv_bfloat16), stream>>>(
            static_cast<const __nv_bfloat16*>(z.data), ids_p, top_k, rec, clamp, act_mxfp8, g);
        CUDA_CHECK(cudaGetLastError());
        const dim3 down_grid(static_cast<unsigned>(pairs), static_cast<unsigned>(L / 32));
        mxfp4_down_kernel<<<down_grid, kThreads, 0, stream>>>(g, ids_p, weights_p, rec, partial);
        CUDA_CHECK(cudaGetLastError());
    }
    const std::int64_t total = static_cast<std::int64_t>(L) * tokens;
    combine_kernel<<<grid_for(total, 256), 256, 0, stream>>>(partial, L, top_k, total, static_cast<float*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_relu2_clamp(const Tensor& x, float clamp, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_relu2_clamp";
    check_elementwise(x, out, op);
    require(std::isfinite(clamp) && clamp > 0, op, "clamp must be positive and finite");
    const std::int64_t n = x.numel();
    if (n == 0) { return; }
    dispatch(x, out, [&](const auto* in, auto* o) {
        relu2_clamp_kernel<<<grid_for(n, 256), 256, 0, stream>>>(in, n, clamp, o);
    });
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_mxfp8_fake_quant(const Tensor& x, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_mxfp8_fake_quant";
    check_elementwise(x, out, op);
    for (int i = 0; i < 4; ++i) { require(x.ne[i] == out.ne[i], op, "x and out must have the same shape"); }
    require(x.ne[0] % 32 == 0, op, "ne[0] must be a multiple of 32");
    const std::int64_t groups = x.numel() / 32;
    if (groups == 0) { return; }
    dispatch(x, out, [&](const auto* in, auto* o) {
        mxfp8_kernel<<<grid_for(groups, 8), 256, 0, stream>>>(in, groups, o);
    });
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kFaultThreads = 512;
constexpr unsigned long long kFaultTimeoutNs = 30ULL * 1000 * 1000 * 1000;

__device__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// One block: mark the routed experts, list those with a null entry, and if any, post them and wait for the reply.
__global__ void __launch_bounds__(kFaultThreads) expert_faults_kernel(const std::int32_t* __restrict__ ids, int count, int bank, int experts,
                                                                       std::uint64_t* table, NemochonkExpertFaultMailbox* box,
                                                                       std::uint32_t* sequence) {
    __shared__ unsigned long long routed[kNemochonkMoeMaxExperts / 64];
    __shared__ std::uint32_t missing[kNemochonkMoeMaxExperts];
    __shared__ int n;
    __shared__ std::uint32_t updates;
    const int words = (experts + 63) / 64;
    for (int w = threadIdx.x; w < words; w += blockDim.x) { routed[w] = 0; }
    if (threadIdx.x == 0) { n = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < experts) { atomicOr(&routed[e / 64], 1ULL << (e % 64)); }
    }
    __syncthreads();
    const std::uint64_t* row = table + static_cast<std::size_t>(bank) * experts;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        if (((routed[e / 64] >> (e % 64)) & 1ULL) != 0 && row[e] == 0) { missing[atomicAdd(&n, 1)] = static_cast<std::uint32_t>(e); }
    }
    __syncthreads();
    if (n == 0) { return; } // the common case: every routed record has a place
    volatile NemochonkExpertFaultMailbox* b = box;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { b->experts[j] = missing[j]; }
    for (int w = threadIdx.x; w < words; w += blockDim.x) { b->routed[w] = routed[w]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        b->bank  = static_cast<std::uint32_t>(bank);
        b->count = static_cast<std::uint32_t>(n);
        const std::uint32_t seq = *sequence + 1;
        *sequence               = seq;
        __threadfence_system();
        b->request = seq;
        __threadfence_system();
        const unsigned long long start = global_ns();
        while (b->reply != seq) {
            __nanosleep(256);
            if (global_ns() - start > kFaultTimeoutNs) { __trap(); } // the host never answered
        }
        __threadfence_system();
        if (b->failed != 0) { __trap(); }
        updates = b->updates;
    }
    __syncthreads();
    for (std::uint32_t j = threadIdx.x; j < updates; j += blockDim.x) { table[b->update_keys[j]] = b->update_records[j]; }
}

} // namespace

void nemochonk_expert_faults(const Tensor& ids, int bank, int experts, Tensor& table, NemochonkExpertFaultMailbox* mailbox,
                             std::uint32_t* sequence, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_expert_faults";
    require(ids.dtype == DType::I32 && table.dtype == DType::I64, op, "ids must be I32 and the table I64");
    require(ids.is_contiguous() && table.is_contiguous(), op, "ids and the table must be contiguous");
    require(experts >= 1 && experts <= kNemochonkMoeMaxExperts, op, "E must be in [1, 4096]");
    require(bank >= 0 && table.numel() % experts == 0 && std::int64_t(bank) < table.numel() / experts, op, "bank must be a row of the [banks * E] table");
    require(mailbox != nullptr && sequence != nullptr, op, "the mailbox and the sequence counter must be set");
    const std::int64_t count = ids.numel();
    require(count <= INT_MAX, op, "too many routed ids");
    if (count == 0) { return; }
    require(ids.data && table.data, op, "data must be non-null");
    expert_faults_kernel<<<1, kFaultThreads, 0, stream>>>(static_cast<const std::int32_t*>(ids.data), static_cast<int>(count), bank, experts,
                                                          static_cast<std::uint64_t*>(table.data), mailbox, sequence);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kStageThreads     = 512;
constexpr int kStageCopyThreads = 256;
constexpr int kStageUnroll      = 4;

// One block: the routed experts of the call, each staged when its entry is a RAM address and a slot is left.
__global__ void __launch_bounds__(kStageThreads) stage_plan_kernel(const std::int32_t* __restrict__ ids, int count, int experts,
                                                                   const std::uint64_t* __restrict__ table, NemochonkStaging staging,
                                                                   std::uint64_t* __restrict__ out_table) {
    __shared__ unsigned char routed[kNemochonkMoeMaxExperts];
    __shared__ int wanted;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) { routed[e] = 0; }
    if (threadIdx.x == 0) { wanted = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int id = ids[i];
        if (id >= 0 && id < experts) { routed[id] = 1; }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        const std::uint64_t address = table[e];
        std::uint64_t out           = address;
        if (routed[e] != 0) {
            bool in_ram = false;
            for (int r = 0; r < staging.host_range_count; ++r) {
                in_ram = in_ram || (address >= staging.host_ranges[2 * r] && address < staging.host_ranges[2 * r + 1]);
            }
            if (in_ram) {
                const int slot = atomicAdd(&wanted, 1);
                if (slot < staging.capacity) {
                    staging.sources[slot] = address;
                    out = reinterpret_cast<std::uint64_t>(staging.records) + std::uint64_t(slot) * staging.record_bytes;
                }
            }
        }
        out_table[e] = out;
    }
    __syncthreads();
    if (threadIdx.x == 0) { *staging.staged = static_cast<std::uint32_t>(min(wanted, staging.capacity)); }
}

// The staged records' bytes, 16 at a time, kStageUnroll loads in flight a thread.
__global__ void __launch_bounds__(kStageCopyThreads) stage_copy_kernel(NemochonkStaging staging) {
    const std::uint64_t per    = staging.record_bytes / 16;
    const std::uint64_t total  = std::uint64_t(*staging.staged) * per;
    const std::uint64_t stride = std::uint64_t(gridDim.x) * blockDim.x;
    auto* const out            = reinterpret_cast<uint4*>(staging.records);
    for (std::uint64_t base = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; base < total; base += stride * kStageUnroll) {
        uint4 v[kStageUnroll];
#pragma unroll
        for (int u = 0; u < kStageUnroll; ++u) {
            const std::uint64_t i = base + std::uint64_t(u) * stride;
            if (i < total) { v[u] = reinterpret_cast<const uint4*>(staging.sources[i / per])[i % per]; }
        }
#pragma unroll
        for (int u = 0; u < kStageUnroll; ++u) {
            const std::uint64_t i = base + std::uint64_t(u) * stride;
            if (i < total) { out[i] = v[u]; }
        }
    }
}

} // namespace

void nemochonk_stage_misses(const Tensor& ids, const Tensor& table, const NemochonkStaging& staging, Tensor& out_table, int copy_blocks,
                            cudaStream_t stream) {
    constexpr const char* op = "nemochonk_stage_misses";
    require(ids.dtype == DType::I32 && table.dtype == DType::I64 && out_table.dtype == DType::I64, op, "ids must be I32 and the tables I64");
    require(ids.is_contiguous() && table.is_contiguous() && out_table.is_contiguous(), op, "ids and the tables must be contiguous");
    const std::int64_t experts = table.numel();
    require(experts >= 1 && experts <= kNemochonkMoeMaxExperts && out_table.numel() == experts, op, "the tables must be I64 [E], E in [1, 4096]");
    require(staging.capacity >= 1 && staging.records && staging.sources && staging.staged, op, "the staging slots and scratch must be set");
    require(staging.record_bytes != 0 && staging.record_bytes % 16 == 0, op, "record_bytes must be a nonzero multiple of 16");
    require(staging.host_range_count >= 0 && (staging.host_range_count == 0 || staging.host_ranges), op, "the host ranges must be set");
    require(copy_blocks >= 1, op, "copy_blocks must be positive");
    const std::int64_t count = ids.numel();
    require(count <= INT_MAX, op, "too many routed ids");
    require(ids.data && table.data && out_table.data, op, "data must be non-null");
    stage_plan_kernel<<<1, kStageThreads, 0, stream>>>(static_cast<const std::int32_t*>(ids.data), static_cast<int>(count), static_cast<int>(experts),
                                                       static_cast<const std::uint64_t*>(table.data), staging, static_cast<std::uint64_t*>(out_table.data));
    CUDA_CHECK(cudaGetLastError());
    stage_copy_kernel<<<copy_blocks, kStageCopyThreads, 0, stream>>>(staging);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kCacheThreads      = 512;
constexpr int kCacheFramesThread = kNemochonkCacheMaxFrames / kCacheThreads;
constexpr unsigned long long kNoFrame = ~0ULL;
static_assert(kNemochonkCacheMaxFrames == 1 << 13);

// One block: the step's bookkeeping (counts, victims, table) and the list of copies for cache_copy_kernel.
// kGuess: nemochonk_cache_guess's plan.
template <bool kGuess>
__global__ void __launch_bounds__(kCacheThreads) cache_plan_kernel(const std::int32_t* __restrict__ ids, int count, int bank, int experts,
                                                                   NemochonkExpertCache cache) {
    __shared__ unsigned char routed[kNemochonkMoeMaxExperts];
    __shared__ std::uint16_t missing[kNemochonkMoeMaxExperts];
    __shared__ int wanted, present;
    __shared__ unsigned long long lowest, highest, spare_home;
    for (int e = threadIdx.x; e < experts; e += kCacheThreads) { routed[e] = 0; }
    if (threadIdx.x == 0) {
        wanted  = 0;
        present = 0;
        lowest  = kNoFrame;
        highest = 0;
        if (!kGuess) { *cache.clock += 1; }
    }
    __syncthreads();
    const std::uint32_t step = *static_cast<volatile std::uint32_t*>(cache.clock);
    for (int i = threadIdx.x; i < count; i += kCacheThreads) {
        const int id = ids[i];
        if (id >= 0 && id < experts) { routed[id] = 1; }
    }
    __syncthreads();
    const int base = bank * experts;
    for (int e = threadIdx.x; e < experts; e += kCacheThreads) {
        if (routed[e] == 0) { continue; }
        const int key    = base + e;
        if (kGuess) {
            if (cache.table[key] == cache.home[key]) { missing[atomicAdd(&wanted, 1)] = static_cast<std::uint16_t>(e); }
            continue;
        }
        cache.count[key] = cache.count[key] * exp2f(-static_cast<float>(step - cache.used[key]) / cache.half_life) + 1.0f;
        cache.used[key]  = step;
        if (cache.table[key] == cache.home[key]) {
            missing[atomicAdd(&wanted, 1)] = static_cast<std::uint16_t>(e);
        } else {
            atomicAdd(&present, 1);
        }
    }
    __syncthreads();
    const int n = wanted;
    if (threadIdx.x == 0) {
        *cache.copy_count = static_cast<std::uint32_t>(n);
        if (kGuess) {
            cache.stats[3] += static_cast<std::uint64_t>(n);
        } else {
            cache.stats[0] += static_cast<std::uint64_t>(n + present);
            cache.stats[1] += static_cast<std::uint64_t>(present);
        }
    }
    if (n == 0) { return; } // block-uniform
    // This thread's frames, each as (score bits, record, frame): non-negative floats order as their bits, and a tie
    // goes to the lower record, since which frame a record holds may depend on thread timing.
    unsigned long long mine[kCacheFramesThread];
    unsigned long long best = kNoFrame;
    unsigned fresh          = 0; // of this thread's frames, those filled by this step (their records' homes are being read)
    for (int i = 0; i < kCacheFramesThread; ++i) {
        const int f = threadIdx.x + i * kCacheThreads;
        mine[i]     = kNoFrame;
        if (f >= cache.frame_count) { continue; }
        const int key = cache.frame_key[f];
        unsigned score = 0; // a free frame: before any record, whose score may be zero too
        if (key >= 0) {
            if (key >= base && key < base + experts && routed[key - base] != 0) { continue; }
            if (kGuess && (cache.used[key] == step || cache.home[key] == 0)) { continue; } // being read, or nowhere to go
            const float age = static_cast<float>(step - cache.used[key]);
            score           = max(__float_as_uint(cache.count[key] * exp2f(-age / cache.half_life) / age), 1u); // age >= 1: not used by this step
        }
        mine[i] = (static_cast<unsigned long long>(score) << 32) | (static_cast<unsigned long long>(max(key, 0)) << 13) | static_cast<unsigned>(f);
        best    = min(best, mine[i]);
    }
    for (int j = 0; j < n; ++j) {
        unsigned long long low = best;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) { low = min(low, __shfl_xor_sync(0xffffffffu, low, offset)); }
        if ((threadIdx.x & 31) == 0) { atomicMin(&lowest, low); }
        __syncthreads();
        const unsigned long long victim = lowest;
        if (victim == kNoFrame) {
            if (!kGuess) { __trap(); } // frame_count >= experts leaves a frame for every missing record
            if (threadIdx.x == 0) {
                *cache.copy_count = static_cast<std::uint32_t>(j);
                cache.stats[3] -= static_cast<std::uint64_t>(n - j);
            }
            return; // block-uniform
        }
        const int f     = static_cast<int>(victim & (kNemochonkCacheMaxFrames - 1));
        const int old   = cache.frame_key[f];
        const bool swap = !kGuess && old >= 0 && cache.home[old] == 0; // block-uniform
        __syncthreads();
        if (threadIdx.x == 0) { lowest = kNoFrame; }
        if (swap) {
            unsigned long long giver = 0;
            for (int i = 0; i < kCacheFramesThread; ++i) {
                const int g = threadIdx.x + i * kCacheThreads;
                if (g >= cache.frame_count || g == f || ((fresh >> i) & 1u) != 0) { continue; }
                const int k = cache.frame_key[g];
                if (k < 0 || cache.home[k] == 0) { continue; }
                const float uses = cache.count[k] * exp2f(-static_cast<float>(step - cache.used[k]) / cache.half_life);
                giver = max(giver, (1ULL << 63) | (static_cast<unsigned long long>(__float_as_uint(uses)) << 32) | static_cast<unsigned>(k));
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) { giver = max(giver, __shfl_xor_sync(0xffffffffu, giver, offset)); }
            if ((threadIdx.x & 31) == 0) { atomicMax(&highest, giver); }
            __syncthreads();
            if (threadIdx.x == 0) {
                if (highest == 0) { __trap(); } // too many records without a home
                const auto k     = static_cast<std::uint32_t>(highest & 0xffffffffu);
                spare_home       = cache.home[k];
                cache.home[k]    = 0;
                cache.home[old]  = spare_home;
                highest          = 0;
                cache.stats[2] += 1;
            }
            __syncthreads();
        }
        if (victim == best) {
            const int key = base + missing[j];
            if (old >= 0) { cache.table[old] = cache.home[old]; }
            cache.frame_key[f]          = key;
            cache.table[key]            = cache.frames[f];
            cache.copies[j]             = cache.home[key];
            cache.copies[experts + j]   = cache.frames[f];
            cache.copies[2 * experts + j] = swap ? spare_home : 0;
            fresh |= 1u << (f / kCacheThreads);
            mine[f / kCacheThreads]     = kNoFrame;
            best                        = kNoFrame;
            for (int i = 0; i < kCacheFramesThread; ++i) { best = min(best, mine[i]); }
        }
        __syncthreads();
    }
}

// The step's records, home -> frame, 16 bytes at a time, kStageUnroll loads in flight a thread; what a frame held goes to
// its new home first, when it had none.
__global__ void __launch_bounds__(kStageCopyThreads) cache_copy_kernel(const std::uint64_t* __restrict__ sources, const std::uint64_t* __restrict__ targets,
                                                                       const std::uint64_t* __restrict__ evicted, const std::uint32_t* __restrict__ copy_count,
                                                                       std::uint64_t record_bytes) {
    const std::uint64_t per    = record_bytes / 16;
    const std::uint64_t total  = std::uint64_t(*copy_count) * per;
    const std::uint64_t stride = std::uint64_t(gridDim.x) * blockDim.x;
    for (std::uint64_t base = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; base < total; base += stride * kStageUnroll) {
        uint4 v[kStageUnroll];
#pragma unroll
        for (int u = 0; u < kStageUnroll; ++u) {
            const std::uint64_t i = base + std::uint64_t(u) * stride;
            if (i < total) { v[u] = reinterpret_cast<const uint4*>(sources[i / per])[i % per]; }
        }
#pragma unroll
        for (int u = 0; u < kStageUnroll; ++u) {
            const std::uint64_t i = base + std::uint64_t(u) * stride;
            if (i < total) {
                auto* const frame = reinterpret_cast<uint4*>(targets[i / per]) + i % per;
                if (evicted[i / per] != 0) { reinterpret_cast<uint4*>(evicted[i / per])[i % per] = *frame; }
                *frame = v[u];
            }
        }
    }
}

} // namespace

namespace {

template <bool kGuess>
void cache_step(const char* op, const Tensor& ids, int bank, int banks, int experts, const NemochonkExpertCache& cache, int copy_blocks,
                cudaStream_t stream) {
    require(ids.dtype == DType::I32 && ids.is_contiguous(), op, "ids must be contiguous I32");
    require(experts >= 1 && experts <= kNemochonkMoeMaxExperts, op, "E must be in [1, 4096]");
    require(bank >= 0 && bank < banks && banks <= (1 << 19) / experts, op, "bank must be one of the cache's banks, at most 2^19 records in all");
    require(cache.frame_count >= experts && cache.frame_count <= kNemochonkCacheMaxFrames, op, "frame_count must be in [E, 8192]");
    require(cache.record_bytes != 0 && cache.record_bytes % 16 == 0, op, "record_bytes must be a nonzero multiple of 16");
    require(std::isfinite(cache.half_life) && cache.half_life > 0, op, "half_life must be positive and finite");
    require(cache.table && cache.home && cache.frames && cache.frame_key && cache.count && cache.used && cache.clock && cache.copies &&
                cache.copy_count && cache.stats, op, "every cache pointer must be set");
    require(copy_blocks >= 1, op, "copy_blocks must be positive");
    const std::int64_t count = ids.numel();
    require(count <= INT_MAX, op, "too many routed ids");
    if (count == 0) { return; }
    require(ids.data != nullptr, op, "data must be non-null");
    cache_plan_kernel<kGuess><<<1, kCacheThreads, 0, stream>>>(static_cast<const std::int32_t*>(ids.data), static_cast<int>(count), bank, experts, cache);
    CUDA_CHECK(cudaGetLastError());
    cache_copy_kernel<<<copy_blocks, kStageCopyThreads, 0, stream>>>(cache.copies, cache.copies + experts, cache.copies + 2 * experts, cache.copy_count,
                                                                     cache.record_bytes);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void nemochonk_cache_experts(const Tensor& ids, int bank, int banks, int experts, const NemochonkExpertCache& cache, int copy_blocks,
                             cudaStream_t stream) {
    cache_step<false>("nemochonk_cache_experts", ids, bank, banks, experts, cache, copy_blocks, stream);
}

void nemochonk_cache_guess(const Tensor& ids, int bank, int banks, int experts, const NemochonkExpertCache& cache, int copy_blocks,
                           cudaStream_t stream) {
    cache_step<true>("nemochonk_cache_guess", ids, bank, banks, experts, cache, copy_blocks, stream);
}

} // namespace ninfer::ops
