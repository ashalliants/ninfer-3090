// See sm70_tensor_core.h.
#include "ops/linear/common/sm70_tensor_core.h"
#include "ops/common/bf16_round.cuh"

#include "core/device.h" // CUDA_CHECK

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads     = 256;

void check_blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("sm_70 tensor-core route: ") + what + " failed: " +
                                 std::to_string(static_cast<int>(status)));
    }
}

// One cuBLAS handle per device (a handle belongs to the device current when it was created),
// created on first use there. Each is published only once fully configured, and created under a
// mutex, so threads racing to a device's first call share one handle.
constexpr int kMaxDevices = 64;
std::atomic<cublasHandle_t> g_handles[kMaxDevices]{};
std::mutex g_handle_mutex;

int current_device() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("sm_70 tensor-core route: device " + std::to_string(device) +
                                 " is past the route's handle table");
    }
    return device;
}

// The current device's handle, or null before its first create.
cublasHandle_t existing_handle(int device) {
    return g_handles[device].load(std::memory_order_acquire);
}

cublasHandle_t handle() {
    const int device = current_device();
    cublasHandle_t h = existing_handle(device);
    if (h != nullptr) { return h; }
    std::lock_guard<std::mutex> lock(g_handle_mutex);
    h = g_handles[device].load(std::memory_order_relaxed);
    if (h == nullptr) {
        check_blas(cublasCreate(&h), "cublasCreate");
        const cublasStatus_t mode = cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
        if (mode != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            check_blas(mode, "cublasSetMathMode");
        }
        g_handles[device].store(h, std::memory_order_release);
    }
    return h;
}


__device__ __forceinline__ float block_absmax(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, o)); }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { red[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        v = lane < kThreads / 32 ? red[lane] : 0.0F;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, o)); }
        if (lane == 0) { red[0] = v; }
    }
    __syncthreads();
    return red[0];
}

// One block per token: X16 = FP16(x 2^e), absmax(x) 2^e in [2^14, 2^15); inverse = 2^-e.
// k % 8 == 0 (sm70_tensor_core_admits): 16-byte loads of eight values, held in registers between
// the absmax and the conversion for rows of up to kTokenVectors * 8 * kThreads values.
constexpr int kTokenVectors = 8;
__device__ __forceinline__ uint4 eight_to_f16(uint4 v, int e, float scale, bool fast_scale) {
    const __nv_bfloat162* in = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 r;
    __half2* out = reinterpret_cast<__half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(in[i]);
        const float a  = fast_scale ? (f.x * scale) : ldexpf(f.x, e);
        const float b  = fast_scale ? (f.y * scale) : ldexpf(f.y, e);
        out[i]         = __floats2half2_rn(a, b);
    }
    return r;
}
__device__ __forceinline__ float eight_absmax(uint4 v, float m) {
    const __nv_bfloat162* in = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(in[i]);
        m              = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    return m;
}
__device__ __forceinline__ void fast_pow2_scale(float m, int& e, float& scale, float& inv_scale, bool& fast_scale) {
    e          = 0;
    fast_scale = true;
    scale      = 1.0F;
    inv_scale  = 1.0F;
    if (m > 0.0F && isfinite(m)) {
        const unsigned bits = __float_as_uint(m);
        const int exp_raw   = static_cast<int>((bits >> 23) & 0xFFU);
        if (exp_raw >= 1 && exp_raw <= 254) {
            // Normal float: frexpf returns x = exp_raw - 126, so e = 15 - x = 141 - exp_raw.
            e = 141 - exp_raw;
            if (e >= -126 && e <= 126) {
                scale     = __uint_as_float(static_cast<unsigned>(e + 127) << 23);
                inv_scale = __uint_as_float(static_cast<unsigned>(-e + 127) << 23);
                return;
            }
        }
        int x = 0;
        (void)frexpf(m, &x);
        e          = 15 - x;
        fast_scale = (e >= -126 && e <= 126);
        scale      = fast_scale ? ldexpf(1.0F, e) : 0.0F;
        inv_scale  = ldexpf(1.0F, -e);
    }
}

__global__ void __launch_bounds__(kThreads)
    tokens_to_f16_vec(const __nv_bfloat16* __restrict__ src, int k, __half* __restrict__ dst,
                      float* __restrict__ inverse) {
    __shared__ float red[kThreads / 32];
    const uint4* row = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(blockIdx.x) * k);
    uint4* out       = reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(blockIdx.x) * k);
    const int vectors = k / 8;
    if (vectors <= kThreads) {
        const int i   = static_cast<int>(threadIdx.x);
        const uint4 v = i < vectors ? __ldg(row + i) : make_uint4(0U, 0U, 0U, 0U);
        const float m = block_absmax(i < vectors ? eight_absmax(v, 0.0F) : 0.0F, red);
        int e;
        float scale, inv_scale;
        bool fast_scale;
        fast_pow2_scale(m, e, scale, inv_scale, fast_scale);
        if (i < vectors) { out[i] = eight_to_f16(v, e, scale, fast_scale); }
        if (i == 0) { inverse[blockIdx.x] = inv_scale; }
        return;
    }
    uint4 held[kTokenVectors];
    float m = 0.0F;
#pragma unroll
    for (int j = 0; j < kTokenVectors; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i < vectors) {
            held[j] = __ldg(row + i);
            m       = eight_absmax(held[j], m);
        }
    }
    for (int i = threadIdx.x + kTokenVectors * kThreads; i < vectors; i += kThreads) {
        m = eight_absmax(__ldg(row + i), m);
    }
    m = block_absmax(m, red);
    int e;
    float scale, inv_scale;
    bool fast_scale;
    fast_pow2_scale(m, e, scale, inv_scale, fast_scale);
#pragma unroll
    for (int j = 0; j < kTokenVectors; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i < vectors) { out[i] = eight_to_f16(held[j], e, scale, fast_scale); }
    }
    for (int i = threadIdx.x + kTokenVectors * kThreads; i < vectors; i += kThreads) {
        out[i] = eight_to_f16(__ldg(row + i), e, scale, fast_scale);
    }
    if (threadIdx.x == 0) { inverse[blockIdx.x] = inv_scale; }
}

[[maybe_unused]] __global__ void __launch_bounds__(kThreads)
    tokens_to_f16(const __nv_bfloat16* __restrict__ src, int k, __half* __restrict__ dst, float* __restrict__ inverse) {
    __shared__ float red[kThreads / 32];
    const __nv_bfloat16* row = src + static_cast<std::size_t>(blockIdx.x) * k;
    __half* out              = dst + static_cast<std::size_t>(blockIdx.x) * k;
    float m = 0.0F;
    for (int i = threadIdx.x; i < k; i += kThreads) { m = fmaxf(m, fabsf(__bfloat162float(row[i]))); }
    m = block_absmax(m, red);
    int e = 0;
    if (m > 0.0F && isfinite(m)) {
        int x = 0;
        (void)frexpf(m, &x);
        e = 15 - x;
    }
    for (int i = threadIdx.x; i < k; i += kThreads) { out[i] = __float2half_rn(ldexpf(__bfloat162float(row[i]), e)); }
    if (threadIdx.x == 0) { inverse[blockIdx.x] = ldexpf(1.0F, -e); }
}

// Four rows of one token per thread (blockIdx.y = token): the same per-element arithmetic as
// finish below, with 16-byte accumulator loads and no 64-bit division. rows % 4 == 0.
// Eight rows of one token per thread (single coalesced 16-byte uint4 store): halves store
// transactions vs finish_rows4 and uses 128 threads when rows <= 1024 to avoid idle warps.
template <bool kResidual>
__global__ void __launch_bounds__(kThreads)
    finish_rows8(const float* __restrict__ c, int rows, const float* __restrict__ row_inverse,
                 const float* __restrict__ token_inverse, __nv_bfloat16* __restrict__ out) {
    const int m = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    if (m >= rows) { return; }
    const int t         = static_cast<int>(blockIdx.y);
    const std::size_t i = static_cast<std::size_t>(t) * rows + m;
    const float4 acc0   = __ldg(reinterpret_cast<const float4*>(c + i));
    const float4 acc1   = __ldg(reinterpret_cast<const float4*>(c + i + 4));
    const float4 inv0   = __ldg(reinterpret_cast<const float4*>(row_inverse + m));
    const float4 inv1   = __ldg(reinterpret_cast<const float4*>(row_inverse + m + 4));
    const float tinv    = __ldg(token_inverse + t);
    float v[8]          = {acc0.x * inv0.x * tinv, acc0.y * inv0.y * tinv, acc0.z * inv0.z * tinv, acc0.w * inv0.w * tinv,
                           acc1.x * inv1.x * tinv, acc1.y * inv1.y * tinv, acc1.z * inv1.z * tinv, acc1.w * inv1.w * tinv};
    if constexpr (kResidual) {
        const uint4 r_raw       = *reinterpret_cast<const uint4*>(out + i);
        const __nv_bfloat162* r = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 rf = __bfloat1622float2(r[q]);
            v[2 * q] += rf.x;
            v[2 * q + 1] += rf.y;
        }
    }
    uint4 packed;
    auto* h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int q = 0; q < 4; ++q) { h2[q] = bf16x2_rn(v[2 * q], v[2 * q + 1]); }
    *reinterpret_cast<uint4*>(out + i) = packed;
}

template <bool kResidual>
__global__ void __launch_bounds__(kThreads)
    finish_rows4(const float* __restrict__ c, int rows, const float* __restrict__ row_inverse,
                 const float* __restrict__ token_inverse, __nv_bfloat16* __restrict__ out) {
    const int m = (blockIdx.x * kThreads + threadIdx.x) * 4;
    if (m >= rows) { return; }
    const int t           = blockIdx.y;
    const std::size_t i   = static_cast<std::size_t>(t) * rows + m;
    const float4 acc      = __ldg(reinterpret_cast<const float4*>(c + i));
    const float4 inv      = __ldg(reinterpret_cast<const float4*>(row_inverse + m));
    const float tinv      = __ldg(token_inverse + t);
    float v[4]            = {acc.x * inv.x * tinv, acc.y * inv.y * tinv, acc.z * inv.z * tinv,
                             acc.w * inv.w * tinv};
    __nv_bfloat162* dst2  = reinterpret_cast<__nv_bfloat162*>(out + i);
    if constexpr (kResidual) {
        const float2 r0 = __bfloat1622float2(dst2[0]);
        const float2 r1 = __bfloat1622float2(dst2[1]);
        v[0] += r0.x;
        v[1] += r0.y;
        v[2] += r1.x;
        v[3] += r1.y;
    }
    const __nv_bfloat162 h0 = bf16x2_rn(v[0], v[1]);
    const __nv_bfloat162 h1 = bf16x2_rn(v[2], v[3]);
    uint2 packed;
    packed.x = *reinterpret_cast<const unsigned*>(&h0);
    packed.y = *reinterpret_cast<const unsigned*>(&h1);
    *reinterpret_cast<uint2*>(out + i) = packed;
}

template <bool kResidual>
__global__ void __launch_bounds__(kThreads)
    finish(const float* __restrict__ c, int rows, int tokens, const float* __restrict__ row_inverse,
           const float* __restrict__ token_inverse, __nv_bfloat16* __restrict__ out) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * tokens) { return; }
    const int t = static_cast<int>(i / rows), m = static_cast<int>(i % rows);
    float v = c[i] * row_inverse[m] * token_inverse[t];
    if constexpr (kResidual) { v += __bfloat162float(out[i]); }
    out[i] = bf16_rn(v);
}

// One warp (32 threads) per token, 8 tokens per 256-thread block: ZERO __syncthreads(), ZERO SMEM!
// Handles k = 512 (kVecs=2), 1024 (kVecs=4), 2048 (kVecs=8) at near-peak HBM2 bandwidth.
template <int kVecs>
__global__ void __launch_bounds__(kThreads, kVecs == 8 ? 3 : 4)
    tokens_to_f16_warp(const __nv_bfloat16* __restrict__ src, int tokens, __half* __restrict__ dst,
                       float* __restrict__ inverse) {
    constexpr int kWarpsPerBlock = kThreads / 32;
    constexpr int kElems         = kVecs * 32 * 8;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const int tok                = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (tok >= tokens) { return; }
    const uint4* row = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(tok) * kElems);
    uint4* out       = reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(tok) * kElems);
    uint4 held[kVecs];
    float m = 0.0F;
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        held[j] = __ldg(row + j * 32 + lane);
        m       = eight_absmax(held[j], m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o)); }
    int e;
    float scale, inv_scale;
    bool fast_scale;
    fast_pow2_scale(m, e, scale, inv_scale, fast_scale);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        out[j * 32 + lane] = eight_to_f16(held[j], e, scale, fast_scale);
    }
    if (lane == 0) { inverse[tok] = inv_scale; }
}

// Two warps (64 threads) per token, 4 tokens per 256-thread block: single __syncthreads(), handles k = 4096.
__global__ void __launch_bounds__(kThreads, 3)
    tokens_to_f16_k4096(const __nv_bfloat16* __restrict__ src, int tokens, __half* __restrict__ dst,
                        float* __restrict__ inverse) {
    constexpr int kVecs = 8;
    constexpr int kToks = kThreads / 64; // 4
    __shared__ float red[kToks][2];
    const int sub_tok = static_cast<int>(threadIdx.x) >> 6; // 0..3
    const int t64     = static_cast<int>(threadIdx.x) & 63;
    const int w2      = t64 >> 5;
    const int lane    = t64 & 31;
    const int tok     = static_cast<int>(blockIdx.x) * kToks + sub_tok;
    const bool live   = tok < tokens;
    const uint4* row  = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(live ? tok : 0) * 4096);
    uint4* out        = reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(live ? tok : 0) * 4096);
    uint4 held[kVecs];
    float m = 0.0F;
    if (live) {
#pragma unroll
        for (int j = 0; j < kVecs; ++j) {
            held[j] = __ldg(row + j * 64 + t64);
            m       = eight_absmax(held[j], m);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o)); }
    if (lane == 0) { red[sub_tok][w2] = m; }
    __syncthreads();
    if (!live) { return; }
    m = fmaxf(red[sub_tok][0], red[sub_tok][1]);
    int e;
    float scale, inv_scale;
    bool fast_scale;
    fast_pow2_scale(m, e, scale, inv_scale, fast_scale);
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        out[j * 64 + t64] = eight_to_f16(held[j], e, scale, fast_scale);
    }
    if (t64 == 0) { inverse[tok] = inv_scale; }
}

void launch_tokens_to_f16(const __nv_bfloat16* src, int k, int tokens, __half* dst, float* inverse,
                          cudaStream_t stream) {
    if (tokens <= 0) { return; }
    if (k == 2048) {
        tokens_to_f16_warp<8><<<(tokens + 7) / 8, kThreads, 0, stream>>>(src, tokens, dst, inverse);
    } else if (k == 4096) {
        tokens_to_f16_k4096<<<(tokens + 3) / 4, kThreads, 0, stream>>>(src, tokens, dst, inverse);
    } else if (k == 512) {
        tokens_to_f16_warp<2><<<(tokens + 7) / 8, kThreads, 0, stream>>>(src, tokens, dst, inverse);
    } else if (k == 1024) {
        tokens_to_f16_warp<4><<<(tokens + 7) / 8, kThreads, 0, stream>>>(src, tokens, dst, inverse);
    } else {
        tokens_to_f16_vec<<<tokens, kThreads, 0, stream>>>(src, k, dst, inverse);
    }
    CUDA_CHECK(cudaGetLastError());
}

// FP16-accum finish: reads 16 B (8 FP16) instead of 32 B (8 FP32), processes 2 tokens/thread to reuse
// row_inverse across both tokens and double memory-level parallelism.
template <bool kResidual>
__global__ void __launch_bounds__(kThreads)
    finish_rows8_f16(const __half* __restrict__ c, int rows, int tokens, float inv_alpha,
                     const float* __restrict__ row_inverse, const float* __restrict__ token_inverse,
                     __nv_bfloat16* __restrict__ out) {
    const int m = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    if (m >= rows) { return; }
    const int t0      = static_cast<int>(blockIdx.y) * 2;
    const float4 inv0 = __ldg(reinterpret_cast<const float4*>(row_inverse + m));
    const float4 inv1 = __ldg(reinterpret_cast<const float4*>(row_inverse + m + 4));
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int t = t0 + dt;
        if (t >= tokens) { break; }
        const std::size_t i = static_cast<std::size_t>(t) * rows + m;
        const uint4 c_raw   = __ldg(reinterpret_cast<const uint4*>(c + i));
        const __half2* ch2  = reinterpret_cast<const __half2*>(&c_raw);
        const float tinv    = __ldg(token_inverse + t) * inv_alpha;
        const float2 f0     = __half22float2(ch2[0]);
        const float2 f1     = __half22float2(ch2[1]);
        const float2 f2     = __half22float2(ch2[2]);
        const float2 f3     = __half22float2(ch2[3]);
        float v[8]          = {f0.x * inv0.x * tinv, f0.y * inv0.y * tinv, f1.x * inv0.z * tinv, f1.y * inv0.w * tinv,
                               f2.x * inv1.x * tinv, f2.y * inv1.y * tinv, f3.x * inv1.z * tinv, f3.y * inv1.w * tinv};
        if constexpr (kResidual) {
            const uint4 r_raw       = *reinterpret_cast<const uint4*>(out + i);
            const __nv_bfloat162* r = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 rf = __bfloat1622float2(r[q]);
                v[2 * q] += rf.x;
                v[2 * q + 1] += rf.y;
            }
        }
        uint4 packed;
        auto* h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
        for (int q = 0; q < 4; ++q) { h2[q] = bf16x2_rn(v[2 * q], v[2 * q + 1]); }
        *reinterpret_cast<uint4*>(out + i) = packed;
    }
}

// Fused split epilogue for paired linears stacked into one [rows_a + rows_b, tokens] FP16 GEMM.
__global__ void __launch_bounds__(kThreads)
    finish_rows8_f16_split(const __half* __restrict__ c, int rows_a, int rows_b, int tokens, float inv_alpha,
                           const float* __restrict__ row_inverse, const float* __restrict__ token_inverse,
                           __nv_bfloat16* __restrict__ out_a, __nv_bfloat16* __restrict__ out_b) {
    const int total_rows = rows_a + rows_b;
    const int m = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    if (m >= total_rows) { return; }
    const bool is_b   = m >= rows_a;
    const int dst_m   = is_b ? (m - rows_a) : m;
    const int dst_ld  = is_b ? rows_b : rows_a;
    auto* dst_base    = is_b ? out_b : out_a;
    const int t0      = static_cast<int>(blockIdx.y) * 2;
    const float4 inv0 = __ldg(reinterpret_cast<const float4*>(row_inverse + m));
    const float4 inv1 = __ldg(reinterpret_cast<const float4*>(row_inverse + m + 4));
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int t = t0 + dt;
        if (t >= tokens) { break; }
        const std::size_t ci = static_cast<std::size_t>(t) * total_rows + m;
        const std::size_t di = static_cast<std::size_t>(t) * dst_ld + dst_m;
        const uint4 c_raw    = __ldg(reinterpret_cast<const uint4*>(c + ci));
        const __half2* ch2   = reinterpret_cast<const __half2*>(&c_raw);
        const float tinv     = __ldg(token_inverse + t) * inv_alpha;
        const float2 f0      = __half22float2(ch2[0]);
        const float2 f1      = __half22float2(ch2[1]);
        const float2 f2      = __half22float2(ch2[2]);
        const float2 f3      = __half22float2(ch2[3]);
        uint4 packed;
        auto* h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
        h2[0]    = bf16x2_rn(f0.x * inv0.x * tinv, f0.y * inv0.y * tinv);
        h2[1]    = bf16x2_rn(f1.x * inv0.z * tinv, f1.y * inv0.w * tinv);
        h2[2]    = bf16x2_rn(f2.x * inv1.x * tinv, f2.y * inv1.y * tinv);
        h2[3]    = bf16x2_rn(f3.x * inv1.z * tinv, f3.y * inv1.w * tinv);
        *reinterpret_cast<uint4*>(dst_base + di) = packed;
    }
}

bool fp16_out_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_SM70_TC_FP16_OUT");
        return v == nullptr || *v == '\0' || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// Guaranteed overflow-free power-of-2 output scale for FP16 staging:
// |sum_k W16[m,k] * X16[t,k]| <= k * 2^30 -> alpha = 2^-(15 + ceil_log2(k)) keeps |alpha * sum| <= 32768 < 65504.
int fp16_out_shift(int k) noexcept {
    int p = 15;
    for (int kk = 1; kk < k; kk <<= 1) { ++p; }
    return p;
}

cublasGemmAlgo_t select_sm70_gemm_algo(int rows, int n, int k, bool accum_f16) noexcept {
    if (!accum_f16) { return CUBLAS_GEMM_DEFAULT_TENSOR_OP; }
    if (rows <= 96 && n >= 4096) { return CUBLAS_GEMM_ALGO0_TENSOR_OP; }
    if (rows == 2048 && (k == 4096 || k == 512) && n >= 4096 && (n % 8 == 0)) { return CUBLAS_GEMM_ALGO3_TENSOR_OP; }
    return CUBLAS_GEMM_DEFAULT_TENSOR_OP;
}

void run_cublas_gemm(cublasHandle_t h, const Sm70Staging& st, int rows, int n, int k, const __half* acts,
                     float& inv_alpha_out) {
    const float zero = 0.0F;
    if (st.accum_f16) {
        // cuBLAS 12.8 split-K algorithms write unscaled FP16 partials to workspace (overflowing at
        // |W16*X16| ~ 2^28 > 65504). Disable workspace on small tiles / tail slices so split-K cannot fire.
        const bool forbid_split_k =
            (n < 512) || (static_cast<long long>(rows) * n < (2LL << 20)) || (k > 4096);
        check_blas(cublasSetWorkspace(h, forbid_split_k ? nullptr : st.cublas_workspace,
                                      forbid_split_k ? 0 : kSm70CublasWorkspaceBytes),
                   "cublasSetWorkspace");
        const int shift   = fp16_out_shift(k);
        const float alpha = std::ldexp(1.0F, -shift);
        inv_alpha_out     = std::ldexp(1.0F, shift);
        const cublasGemmAlgo_t algo = select_sm70_gemm_algo(rows, n, k, true);
        cublasStatus_t status =
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &alpha, st.weight, CUDA_R_16F, k, acts, CUDA_R_16F, k,
                         &zero, st.accum, CUDA_R_16F, rows, CUBLAS_COMPUTE_32F, algo);
        if (status != CUBLAS_STATUS_SUCCESS && algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP) {
            status = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &alpha, st.weight, CUDA_R_16F, k, acts,
                                  CUDA_R_16F, k, &zero, st.accum, CUDA_R_16F, rows, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        check_blas(status, "cublasGemmEx(f16_out)");
    } else {
        const float one = 1.0F;
        inv_alpha_out   = 1.0F;
        check_blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, st.weight, CUDA_R_16F, k, acts,
                                CUDA_R_16F, k, &zero, st.accum, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                   "cublasGemmEx");
    }
}

void launch_finish(const Sm70Staging& st, int rows, int n, float inv_alpha, const float* token_inverse,
                   __nv_bfloat16* dst, bool residual, cudaStream_t stream) {
    if (st.accum_f16) {
        const int threads = rows <= 1024 ? 128 : kThreads;
        const dim3 grid(static_cast<unsigned>((rows / 8 + threads - 1) / threads), static_cast<unsigned>((n + 1) / 2));
        const auto* c16 = static_cast<const __half*>(st.accum);
        if (residual) {
            finish_rows8_f16<true><<<grid, threads, 0, stream>>>(c16, rows, n, inv_alpha, st.weight_inverse,
                                                                 token_inverse, dst);
        } else {
            finish_rows8_f16<false><<<grid, threads, 0, stream>>>(c16, rows, n, inv_alpha, st.weight_inverse,
                                                                  token_inverse, dst);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto* c32         = static_cast<const float*>(st.accum);
    const std::size_t count = static_cast<std::size_t>(rows) * n;
    const auto blocks       = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    if (rows % 8 == 0) {
        const int threads = rows <= 1024 ? 128 : kThreads;
        const dim3 grid(static_cast<unsigned>((rows / 8 + threads - 1) / threads), static_cast<unsigned>(n));
        if (residual) {
            finish_rows8<true><<<grid, threads, 0, stream>>>(c32, rows, st.weight_inverse, token_inverse, dst);
        } else {
            finish_rows8<false><<<grid, threads, 0, stream>>>(c32, rows, st.weight_inverse, token_inverse, dst);
        }
    } else if (rows % 4 == 0) {
        const dim3 grid(static_cast<unsigned>((rows / 4 + kThreads - 1) / kThreads), static_cast<unsigned>(n));
        if (residual) {
            finish_rows4<true><<<grid, kThreads, 0, stream>>>(c32, rows, st.weight_inverse, token_inverse, dst);
        } else {
            finish_rows4<false><<<grid, kThreads, 0, stream>>>(c32, rows, st.weight_inverse, token_inverse, dst);
        }
    } else if (residual) {
        finish<true><<<blocks, kThreads, 0, stream>>>(c32, rows, n, st.weight_inverse, token_inverse, dst);
    } else {
        finish<false><<<blocks, kThreads, 0, stream>>>(c32, rows, n, st.weight_inverse, token_inverse, dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool sm70_tensor_cores_enabled() noexcept {
#if defined(NINFER_SM70)
    static const bool on = [] {
        const char* v = std::getenv("NINFER_SM70_TENSOR_CORES");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
#else
    return false;
#endif
}

namespace {
std::atomic<std::uint64_t> g_sm70_fallbacks{0};
} // namespace

bool sm70_tensor_core_can_launch(cudaStream_t stream) {
    // The handle of the device this call runs on: another device's handle cannot serve it.
    if (existing_handle(current_device()) != nullptr) { return true; }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) { return false; }
    (void)handle();
    return true;
}

bool sm70_staging(WorkspaceArena* arena, int rows, int k, int tokens, Sm70Staging& out) {
    if (!sm70_tensor_core_admits(rows, k, tokens)) { return false; }
    const bool use_f16        = (rows % 8 == 0) && (tokens >= 512) && fp16_out_enabled();
    const auto aligned        = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::size_t r       = static_cast<std::size_t>(rows), kk = static_cast<std::size_t>(k);
    const std::size_t accum_b = use_f16 ? 2 : 4;
    std::size_t slice         = static_cast<std::size_t>(std::min(tokens, kSm70TensorCoreSliceTokens));
    const std::size_t need = aligned(r * kk * 2) + aligned(r * 4) + aligned(slice * kk * 2) +
                             aligned(slice * r * accum_b) + aligned(slice * 4) + kSm70CublasWorkspaceBytes + 6 * 256;
    if (arena == nullptr || arena->capacity() - arena->used() < need) {
        g_sm70_fallbacks.fetch_add(1, std::memory_order_relaxed); // ops::sm70_tensor_core_fallbacks
        return false;
    }
    const std::size_t room      = arena->capacity() - arena->used() - need;
    const std::size_t per_token = kk * 2 + r * accum_b + 4;
    const std::size_t widest    = static_cast<std::size_t>(std::min(tokens, kSm70TensorCoreMaxSliceTokens));
    if (widest > slice) { slice = std::min(widest, slice + room / per_token / 64 * 64); }
    out.slice            = static_cast<int>(slice);
    out.accum_f16        = use_f16;
    out.weight           = static_cast<__half*>(arena->alloc_bytes(r * kk * 2).data);
    out.weight_inverse   = static_cast<float*>(arena->alloc_bytes(r * 4).data);
    out.acts             = static_cast<__half*>(arena->alloc_bytes(slice * kk * 2).data);
    out.accum            = arena->alloc_bytes(slice * r * accum_b).data;
    out.token_inverse    = static_cast<float*>(arena->alloc_bytes(slice * 4).data);
    out.cublas_workspace = arena->alloc_bytes(kSm70CublasWorkspaceBytes).data;
    return true;
}

bool sm70_staging_precast(WorkspaceArena* arena, int rows, int k, int tokens, Sm70Staging& out) {
    if (!sm70_tensor_core_admits(rows, k, tokens) || arena == nullptr) { return false; }
    const bool use_f16        = (rows % 8 == 0) && (tokens >= 512) && fp16_out_enabled();
    const auto aligned        = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::size_t r       = static_cast<std::size_t>(rows), kk = static_cast<std::size_t>(k);
    const std::size_t accum_b = use_f16 ? 2 : 4;
    std::size_t slice         = static_cast<std::size_t>(std::min(tokens, kSm70TensorCoreSliceTokens));
    const std::size_t need =
        aligned(r * kk * 2) + aligned(r * 4) + aligned(slice * r * accum_b) + kSm70CublasWorkspaceBytes + 4 * 256;
    if (arena->capacity() - arena->used() < need) { return false; }
    const std::size_t room      = arena->capacity() - arena->used() - need;
    const std::size_t per_token = r * accum_b;
    const std::size_t widest    = static_cast<std::size_t>(std::min(tokens, kSm70TensorCoreMaxSliceTokens));
    if (widest > slice && per_token > 0) { slice = std::min(widest, slice + room / per_token / 64 * 64); }
    out.slice            = static_cast<int>(slice);
    out.accum_f16        = use_f16;
    out.weight           = static_cast<__half*>(arena->alloc_bytes(r * kk * 2).data);
    out.weight_inverse   = static_cast<float*>(arena->alloc_bytes(r * 4).data);
    out.acts             = nullptr;
    out.accum            = arena->alloc_bytes(slice * r * accum_b).data;
    out.token_inverse    = nullptr;
    out.cublas_workspace = arena->alloc_bytes(kSm70CublasWorkspaceBytes).data;
    return true;
}

void sm70_tensor_core_cast_x(const void* x, int k, int tokens, __half* acts, float* token_inverse,
                             cudaStream_t stream) {
    launch_tokens_to_f16(static_cast<const __nv_bfloat16*>(x), k, tokens, acts, token_inverse, stream);
}

void sm70_tensor_core_gemm(const Sm70Staging& st, int rows, int k, const void* x, int tokens, void* out,
                           bool residual, cudaStream_t stream) {
    const int slice  = std::min(tokens, st.slice);
    cublasHandle_t h = handle();
    check_blas(cublasSetStream(h, stream), "cublasSetStream");
    // After the stream: cublasSetStream resets the workspace to the handle's default pool.
    check_blas(cublasSetWorkspace(h, st.cublas_workspace, kSm70CublasWorkspaceBytes), "cublasSetWorkspace");
    const auto* xs = static_cast<const __nv_bfloat16*>(x);
    auto* ys       = static_cast<__nv_bfloat16*>(out);
    for (int t0 = 0; t0 < tokens; t0 += slice) {
        const int n = tokens - t0 < slice ? tokens - t0 : slice;
        launch_tokens_to_f16(xs + static_cast<std::size_t>(t0) * k, k, n, st.acts, st.token_inverse, stream);
        float inv_alpha = 1.0F;
        run_cublas_gemm(h, st, rows, n, k, st.acts, inv_alpha);
        auto* dst = ys + static_cast<std::size_t>(t0) * rows;
        launch_finish(st, rows, n, inv_alpha, st.token_inverse, dst, residual, stream);
    }
}

void sm70_tensor_core_gemm_precast(const Sm70Staging& st, int rows, int k, const __half* acts,
                                   const float* token_inverse, int tokens, void* out, bool residual,
                                   cudaStream_t stream) {
    const int slice  = std::min(tokens, st.slice);
    cublasHandle_t h = handle();
    check_blas(cublasSetStream(h, stream), "cublasSetStream");
    check_blas(cublasSetWorkspace(h, st.cublas_workspace, kSm70CublasWorkspaceBytes), "cublasSetWorkspace");
    auto* ys = static_cast<__nv_bfloat16*>(out);
    for (int t0 = 0; t0 < tokens; t0 += slice) {
        const int n     = tokens - t0 < slice ? tokens - t0 : slice;
        float inv_alpha = 1.0F;
        run_cublas_gemm(h, st, rows, n, k, acts + static_cast<std::size_t>(t0) * k, inv_alpha);
        auto* dst = ys + static_cast<std::size_t>(t0) * rows;
        launch_finish(st, rows, n, inv_alpha, token_inverse + t0, dst, residual, stream);
    }
}

void sm70_tensor_core_gemm_split(const Sm70Staging& st, int rows_a, int rows_b, int k, const void* x, int tokens,
                                 void* out_a, void* out_b, cudaStream_t stream) {
    const int total_rows = rows_a + rows_b;
    const int slice      = std::min(tokens, st.slice);
    cublasHandle_t h     = handle();
    check_blas(cublasSetStream(h, stream), "cublasSetStream");
    check_blas(cublasSetWorkspace(h, st.cublas_workspace, kSm70CublasWorkspaceBytes), "cublasSetWorkspace");
    const auto* xs = static_cast<const __nv_bfloat16*>(x);
    auto* ya       = static_cast<__nv_bfloat16*>(out_a);
    auto* yb       = static_cast<__nv_bfloat16*>(out_b);
    for (int t0 = 0; t0 < tokens; t0 += slice) {
        const int n = tokens - t0 < slice ? tokens - t0 : slice;
        launch_tokens_to_f16(xs + static_cast<std::size_t>(t0) * k, k, n, st.acts, st.token_inverse, stream);
        float inv_alpha = 1.0F;
        run_cublas_gemm(h, st, total_rows, n, k, st.acts, inv_alpha);
        auto* dsta        = ya + static_cast<std::size_t>(t0) * rows_a;
        auto* dstb        = yb + static_cast<std::size_t>(t0) * rows_b;
        const int threads = total_rows <= 1024 ? 128 : kThreads;
        const dim3 grid(static_cast<unsigned>((total_rows / 8 + threads - 1) / threads),
                        static_cast<unsigned>((n + 1) / 2));
        finish_rows8_f16_split<<<grid, threads, 0, stream>>>(
            static_cast<const __half*>(st.accum), rows_a, rows_b, n, inv_alpha, st.weight_inverse, st.token_inverse,
            dsta, dstb);
        CUDA_CHECK(cudaGetLastError());
    }
}

void sm70_gemm_f16_f32_tn(const __half* a, const __half* b, float* c, int m, int n, int k, cudaStream_t stream) {
    cublasHandle_t h = handle();
    check_blas(cublasSetStream(h, stream), "cublasSetStream");
    const float one = 1.0F, zero = 0.0F;
    check_blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, a, CUDA_R_16F, k, b, CUDA_R_16F, k, &zero, c,
                            CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "cublasGemmEx");
}

void sm70_gemm_f16_f16_tn(const __half* a, const __half* b, __half* c, int m, int n, int k, float alpha,
                          cudaStream_t stream) {
    cublasHandle_t h = handle();
    check_blas(cublasSetStream(h, stream), "cublasSetStream");
    if (n < 512 || static_cast<long long>(m) * n < (2LL << 20) || k > 4096) {
        check_blas(cublasSetWorkspace(h, nullptr, 0), "cublasSetWorkspace");
    }
    const float zero = 0.0F;
    check_blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, a, CUDA_R_16F, k, b, CUDA_R_16F, k, &zero, c,
                            CUDA_R_16F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "cublasGemmEx(f16_f16)");
}

} // namespace ninfer::ops::detail

namespace ninfer::ops {

std::uint64_t sm70_tensor_core_fallbacks() noexcept {
    return detail::g_sm70_fallbacks.load(std::memory_order_relaxed);
}

} // namespace ninfer::ops
