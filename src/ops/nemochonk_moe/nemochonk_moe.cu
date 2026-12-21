// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Implements: include/ninfer/ops/nemochonk_moe.h
//
// The routed experts run as three launches per call:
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
    return align256(pairs * intermediate * sizeof(__nv_bfloat16)) + align256(pairs * latent * sizeof(float));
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
    require(shape_is(record_ptrs, experts, 1) && experts >= 1, op, "record_ptrs must be [E], E >= 1");
    require(shape_is(out, L, tokens), op, "out must be [L, T]");
    require(std::isfinite(clamp) && clamp > 0, op, "clamp must be positive and finite");
    if (tokens == 0) { return; }
    require(z.data && ids.data && weights.data && record_ptrs.data && out.data, op, "data must be non-null");

    const std::int64_t pairs = static_cast<std::int64_t>(top_k) * tokens;
    require(pairs <= INT_MAX, op, "top_k * T must fit in int");
    auto scope        = work.scope();
    const auto g_span = work.alloc_bytes(align256(static_cast<std::size_t>(pairs) * I * sizeof(__nv_bfloat16)));
    const auto p_span = work.alloc_bytes(align256(static_cast<std::size_t>(pairs) * L * sizeof(float)));
    auto* g           = static_cast<__nv_bfloat16*>(g_span.data);
    auto* partial     = static_cast<float*>(p_span.data);

    const RecordArgs rec{static_cast<const long long*>(record_ptrs.data), experts, L, I, geometry.up_code_offset,
                         geometry.up_scale_offset, geometry.down_code_offset, geometry.down_scale_offset};
    const auto* ids_p = static_cast<const std::int32_t*>(ids.data);

    const dim3 up_grid(static_cast<unsigned>(pairs), static_cast<unsigned>((I + 32 * kWarps - 1) / (32 * kWarps)));
    mxfp4_up_kernel<<<up_grid, kThreads, static_cast<std::size_t>(L) * sizeof(__nv_bfloat16), stream>>>(
        static_cast<const __nv_bfloat16*>(z.data), ids_p, top_k, rec, clamp, act_mxfp8, g);
    CUDA_CHECK(cudaGetLastError());
    const dim3 down_grid(static_cast<unsigned>(pairs), static_cast<unsigned>(L / 32));
    mxfp4_down_kernel<<<down_grid, kThreads, 0, stream>>>(g, ids_p, static_cast<const float*>(weights.data), rec,
                                                          partial);
    CUDA_CHECK(cudaGetLastError());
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

} // namespace ninfer::ops
