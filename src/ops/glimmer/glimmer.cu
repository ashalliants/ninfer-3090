// Implements: include/ninfer/ops/glimmer.h
#include "ninfer/ops/glimmer.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <initializer_list>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kBlock = 256;
constexpr int kMaxRow = 16384;

__device__ float block_sum(float v, float* shared) {
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, offset); }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { shared[warp] = v; }
    __syncthreads();
    v = threadIdx.x < (kBlock / 32) ? shared[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, offset); }
        if (lane == 0) { shared[0] = v; }
    }
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
}

// One block of kBlock threads per row; each thread keeps its kMaxPairs BF16 pairs (pair p = threadIdx.x + k *
// kBlock) in registers across the reduction, so in place is safe: a thread writes only the pairs it read.
constexpr int kMaxPairs = kMaxRow / 2 / kBlock;

__global__ void __launch_bounds__(kBlock) rms_normalize_kernel(const __nv_bfloat162* __restrict__ x, std::int64_t x_stride,
                                                               __nv_bfloat162* out, std::int64_t out_stride, int pairs,
                                                               float eps) {
    __shared__ float shared[kBlock / 32];
    const __nv_bfloat162* row = x + blockIdx.x * x_stride;
    __nv_bfloat162* dst       = out + blockIdx.x * out_stride;
    float2 values[kMaxPairs];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxPairs; ++k) {
        const int p = static_cast<int>(threadIdx.x) + k * kBlock;
        values[k]   = p < pairs ? __bfloat1622float2(row[p]) : make_float2(0.0f, 0.0f);
        sum += values[k].x * values[k].x + values[k].y * values[k].y;
    }
    const float inv = rsqrtf(block_sum(sum, shared) / static_cast<float>(2 * pairs) + eps);
#pragma unroll
    for (int k = 0; k < kMaxPairs; ++k) {
        const int p = static_cast<int>(threadIdx.x) + k * kBlock;
        if (p < pairs) { dst[p] = __floats2bfloat162_rn(values[k].x * inv, values[k].y * inv); }
    }
}

__global__ void __launch_bounds__(kBlock) rmsnorm_residual_add_kernel(const __nv_bfloat162* __restrict__ y,
                                                                      const __nv_bfloat162* __restrict__ w,
                                                                      __nv_bfloat162* __restrict__ x, int pairs,
                                                                      float eps) {
    __shared__ float shared[kBlock / 32];
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * pairs;
    float2 values[kMaxPairs];
    __nv_bfloat162 residual[kMaxPairs];
    __nv_bfloat162 weight[kMaxPairs];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxPairs; ++k) {
        const int p = static_cast<int>(threadIdx.x) + k * kBlock;
        if (p < pairs) {
            values[k]   = __bfloat1622float2(y[base + p]);
            residual[k] = x[base + p];
            weight[k]   = w[p];
        } else {
            values[k] = make_float2(0.0f, 0.0f);
        }
        sum += values[k].x * values[k].x + values[k].y * values[k].y;
    }
    const float inv = rsqrtf(block_sum(sum, shared) / static_cast<float>(2 * pairs) + eps);
#pragma unroll
    for (int k = 0; k < kMaxPairs; ++k) {
        const int p = static_cast<int>(threadIdx.x) + k * kBlock;
        if (p < pairs) {
            const float2 g = __bfloat1622float2(weight[k]);
            const float2 r = __bfloat1622float2(residual[k]);
            // The normed value rounds to BF16 before the BF16 residual add (the contract's two roundings).
            const float2 n = __bfloat1622float2(
                __floats2bfloat162_rn(values[k].x * inv * (1.0f + g.x), values[k].y * inv * (1.0f + g.y)));
            x[base + p] = __floats2bfloat162_rn(r.x + n.x, r.y + n.y);
        }
    }
}

// rmsnorm_residual_add_kernel, then the pre-norm of the updated row while it is still in registers. The second
// sum is rmsnorm_cta_bf16x2_kernel's (Block 256): each thread's pairs in order, then block_reduce_sum, and its
// epilogue the same x * inv * (1 + w), so at D = 6656 (where rmsnorm takes that route) the bits are the same.
template <int MaxPairs>
__global__ void __launch_bounds__(kBlock)
    rmsnorm_residual_add_rmsnorm_kernel(const __nv_bfloat162* __restrict__ y, const __nv_bfloat162* __restrict__ post_w,
                                        __nv_bfloat162* __restrict__ x, const __nv_bfloat162* __restrict__ pre_w,
                                        __nv_bfloat162* __restrict__ out, int pairs, float post_eps, float pre_eps) {
    __shared__ float shared[kBlock / 32];
    __shared__ float warp_sums[kBlock / 32];
    __shared__ float inv_shared;
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * pairs;
    // Both weights are loaded with the row, so neither trip to memory waits on a reduction.
    float2 values[MaxPairs];
    __nv_bfloat162 row[MaxPairs];
    __nv_bfloat162 post[MaxPairs];
    __nv_bfloat162 pre[MaxPairs];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < MaxPairs; ++k) {
        const int p = static_cast<int>(threadIdx.x) + k * kBlock;
        if (p < pairs) {
            values[k] = __bfloat1622float2(y[base + p]);
            row[k]    = x[base + p];
            post[k]   = post_w[p];
            pre[k]    = pre_w[p];
        } else {
            values[k] = make_float2(0.0f, 0.0f);
        }
        sum += values[k].x * values[k].x + values[k].y * values[k].y;
    }
    const float inv = rsqrtf(block_sum(sum, shared) / static_cast<float>(2 * pairs) + post_eps);
    float squares   = 0.0f;
#pragma unroll
    for (int k = 0; k < MaxPairs; ++k) {
        const int p = static_cast<int>(threadIdx.x) + k * kBlock;
        if (p < pairs) {
            const float2 g = __bfloat1622float2(post[k]);
            const float2 r = __bfloat1622float2(row[k]);
            const float2 n = __bfloat1622float2(
                __floats2bfloat162_rn(values[k].x * inv * (1.0f + g.x), values[k].y * inv * (1.0f + g.y)));
            row[k]      = __floats2bfloat162_rn(r.x + n.x, r.y + n.y);
            x[base + p] = row[k];
            const float2 u = __bfloat1622float2(row[k]);
            squares += u.x * u.x + u.y * u.y;
        }
    }
    const float total = block_reduce_sum<kBlock>(squares, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(total / static_cast<float>(2 * pairs) + pre_eps); }
    __syncthreads();
    const float pre_inv = inv_shared;
#pragma unroll
    for (int k = 0; k < MaxPairs; ++k) {
        const int p = static_cast<int>(threadIdx.x) + k * kBlock;
        if (p < pairs) {
            const float2 u = __bfloat1622float2(row[k]);
            const float2 w = __bfloat1622float2(pre[k]);
            out[base + p]  = __floats2bfloat162_rn(u.x * pre_inv * (w.x + 1.0f), u.y * pre_inv * (w.y + 1.0f));
        }
    }
}

// One warp per 128-wide head: lane l holds the pairs (2l, 2l+1) and (64+2l, 65+2l), so each rotate-half partner
// (i, i+64) sits in the same thread. The normed values round to BF16 (as rms_normalize stores them), then
// rotate in FP32 with the rope op's angle, frequency theta^(-2i/128).
constexpr int kHeadDim      = 128;
constexpr int kWarpsPerHead = 8; // warps (heads) per block

__global__ void __launch_bounds__(32 * kWarpsPerHead)
    qk_norm_rope_kernel(const __nv_bfloat162* __restrict__ q, const __nv_bfloat162* __restrict__ k,
                        __nv_bfloat162* qn, __nv_bfloat162* kn, const std::int32_t* __restrict__ positions,
                        int q_heads, int k_heads, int tokens, float theta, float eps) {
    const int lane            = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t head   = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerHead + (threadIdx.x >> 5);
    const int heads_per_token = q_heads + k_heads;
    if (head >= static_cast<std::int64_t>(heads_per_token) * tokens) { return; }
    const int token = static_cast<int>(head / heads_per_token);
    const int h     = static_cast<int>(head % heads_per_token);
    const bool is_q = h < q_heads;
    const std::int64_t row =
        is_q ? (static_cast<std::int64_t>(token) * q_heads + h) : (static_cast<std::int64_t>(token) * k_heads + h - q_heads);
    const __nv_bfloat162* src = (is_q ? q : k) + row * (kHeadDim / 2);
    __nv_bfloat162* dst       = (is_q ? qn : kn) + row * (kHeadDim / 2);
    float2 lo = __bfloat1622float2(src[lane]);
    float2 hi = __bfloat1622float2(src[32 + lane]);
    float sum = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, offset); }
    const float inv = rsqrtf(sum / static_cast<float>(kHeadDim) + eps);
    lo = __bfloat1622float2(__floats2bfloat162_rn(lo.x * inv, lo.y * inv));
    hi = __bfloat1622float2(__floats2bfloat162_rn(hi.x * inv, hi.y * inv));
    if (positions != nullptr) {
        const float position = static_cast<float>(positions[token]);
        float s0, c0, s1, c1;
        sincosf(position * powf(theta, -2.0F * static_cast<float>(2 * lane) / static_cast<float>(kHeadDim)), &s0, &c0);
        sincosf(position * powf(theta, -2.0F * static_cast<float>(2 * lane + 1) / static_cast<float>(kHeadDim)), &s1,
                &c1);
        const float2 a = lo, b = hi;
        lo = make_float2(a.x * c0 - b.x * s0, a.y * c1 - b.y * s1);
        hi = make_float2(b.x * c0 + a.x * s0, b.y * c1 + a.y * s1);
    }
    dst[lane]      = __floats2bfloat162_rn(lo.x, lo.y);
    dst[32 + lane] = __floats2bfloat162_rn(hi.x, hi.y);
}

__device__ inline float load_logit(const float* z, std::int64_t i) { return z[i]; }
__device__ inline float load_logit(const __nv_bfloat16* z, std::int64_t i) { return __bfloat162float(z[i]); }
__device__ inline void store_logit(float* z, std::int64_t i, float v) { z[i] = v; }
__device__ inline void store_logit(__nv_bfloat16* z, std::int64_t i, float v) { z[i] = __float2bfloat16_rn(v); }

template <class T>
__global__ void logit_softcap_kernel(T* z, std::int64_t n, float scale, float cap) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        store_logit(z, i, cap * tanhf(load_logit(z, i) * scale));
    }
}

void require(bool ok, const char* op, const char* what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

std::int64_t rows_of(const Tensor& t) {
    return static_cast<std::int64_t>(t.ne[1]) * t.ne[2] * t.ne[3];
}

bool finite_positive(float v) { return std::isfinite(v) && v > 0; }

} // namespace

void rms_normalize(const Tensor& x, float eps, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "rms_normalize";
    require(x.dtype == DType::BF16 && out.dtype == DType::BF16, op, "x/out must be BF16");
    for (int i = 0; i < 4; ++i) { require(x.ne[i] == out.ne[i], op, "x/out shapes must match"); }
    require(x.ne[0] > 0 && x.ne[0] <= kMaxRow, op, "row width must be in [1, 16384]");
    require(finite_positive(eps), op, "eps must be positive and finite");
    const std::int64_t rows = rows_of(x);
    if (rows == 0) { return; }
    const auto element = static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    require(x.nb[0] == element && out.nb[0] == element, op, "rows must be contiguous");
    // Rows ne[0] apart, or a padded row stride nb[1] with the higher dimensions packed after it.
    for (const Tensor* t : std::initializer_list<const Tensor*>{&x, &out}) {
        require(t->nb[2] == t->nb[1] * t->ne[1] && t->nb[3] == t->nb[2] * t->ne[2], op,
                "only the row stride may be padded");
        require(t->nb[1] % element == 0 && t->nb[1] >= t->ne[0] * element, op, "invalid row stride");
    }
    require(x.data != nullptr && out.data != nullptr, op, "data must be non-null");
    require(x.data == out.data ? x.nb[1] == out.nb[1] : true, op, "in place needs the same row stride");
    require(x.ne[0] % 2 == 0 && x.nb[1] % 4 == 0 && out.nb[1] % 4 == 0 &&
                reinterpret_cast<std::uintptr_t>(x.data) % 4 == 0 && reinterpret_cast<std::uintptr_t>(out.data) % 4 == 0,
            op, "rows must be an even number of 4-byte-aligned BF16 values");
    rms_normalize_kernel<<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x.data), x.nb[1] / 4, static_cast<__nv_bfloat162*>(out.data),
        out.nb[1] / 4, static_cast<int>(x.ne[0] / 2), eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_residual_add(const Tensor& y, const Tensor& weight, float eps, Tensor& x, cudaStream_t stream) {
    constexpr const char* op = "rmsnorm_residual_add";
    require(y.dtype == DType::BF16 && x.dtype == DType::BF16 && weight.dtype == DType::BF16, op,
            "y/weight/x must be BF16");
    for (int i = 0; i < 4; ++i) { require(x.ne[i] == y.ne[i], op, "y/x shapes must match"); }
    require(x.ne[0] > 0 && x.ne[0] <= kMaxRow, op, "row width must be in [1, 16384]");
    require(weight.numel() == x.ne[0] && weight.is_contiguous(), op, "weight must be contiguous [D]");
    require(x.is_contiguous() && y.is_contiguous(), op, "y/x must be contiguous");
    require(finite_positive(eps), op, "eps must be positive and finite");
    require(x.data != nullptr && y.data != nullptr && weight.data != nullptr, op, "data must be non-null");
    require(x.data != y.data, op, "y and x must not overlap");
    const std::int64_t rows = rows_of(x);
    if (rows == 0) { return; }
    require(x.ne[0] % 2 == 0 && reinterpret_cast<std::uintptr_t>(x.data) % 4 == 0 &&
                reinterpret_cast<std::uintptr_t>(y.data) % 4 == 0 && reinterpret_cast<std::uintptr_t>(weight.data) % 4 == 0,
            op, "rows must be an even number of 4-byte-aligned BF16 values");
    rmsnorm_residual_add_kernel<<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(y.data), static_cast<const __nv_bfloat162*>(weight.data),
        static_cast<__nv_bfloat162*>(x.data), static_cast<int>(x.ne[0] / 2), eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_residual_add_rmsnorm(const Tensor& y, const Tensor& post_weight, float post_eps, Tensor& x,
                                  const Tensor& pre_weight, float pre_eps, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "rmsnorm_residual_add_rmsnorm";
    for (const Tensor* t : std::initializer_list<const Tensor*>{&y, &post_weight, &x, &pre_weight, &out}) {
        require(t->dtype == DType::BF16 && t->is_contiguous() && t->data != nullptr &&
                    reinterpret_cast<std::uintptr_t>(t->data) % 4 == 0,
                op, "every tensor must be contiguous, 4-byte-aligned BF16");
    }
    for (int i = 0; i < 4; ++i) { require(x.ne[i] == y.ne[i] && x.ne[i] == out.ne[i], op, "y/x/out shapes must match"); }
    require(x.ne[0] > 0 && x.ne[0] <= kMaxRow && x.ne[0] % 2 == 0, op, "row width must be even and in [2, 16384]");
    require(post_weight.numel() == x.ne[0] && pre_weight.numel() == x.ne[0], op, "weights must be [D]");
    require(finite_positive(post_eps) && finite_positive(pre_eps), op, "eps must be positive and finite");
    const auto bytes   = static_cast<std::size_t>(x.numel()) * 2;
    const auto overlap = [bytes](const Tensor& a, const Tensor& b) {
        const auto* pa = static_cast<const char*>(a.data);
        const auto* pb = static_cast<const char*>(b.data);
        return pa < pb + bytes && pb < pa + bytes;
    };
    require(!overlap(x, y) && !overlap(x, out) && !overlap(y, out), op, "y, x and out must not overlap");
    const std::int64_t rows = rows_of(x);
    if (rows == 0) { return; }
    const int pairs = static_cast<int>(x.ne[0] / 2);
    const auto* yp  = static_cast<const __nv_bfloat162*>(y.data);
    const auto* gp  = static_cast<const __nv_bfloat162*>(post_weight.data);
    auto* xp        = static_cast<__nv_bfloat162*>(x.data);
    const auto* wp  = static_cast<const __nv_bfloat162*>(pre_weight.data);
    auto* op_out    = static_cast<__nv_bfloat162*>(out.data);
    if (pairs <= 16 * kBlock) {
        rmsnorm_residual_add_rmsnorm_kernel<16><<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
            yp, gp, xp, wp, op_out, pairs, post_eps, pre_eps);
    } else {
        rmsnorm_residual_add_rmsnorm_kernel<kMaxPairs><<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
            yp, gp, xp, wp, op_out, pairs, post_eps, pre_eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qk_rms_normalize_rope(const Tensor& q, const Tensor& k, const Tensor* positions, float theta, float eps,
                           Tensor& qn, Tensor& kn, cudaStream_t stream) {
    constexpr const char* op = "qk_rms_normalize_rope";
    for (const Tensor* t : std::initializer_list<const Tensor*>{&q, &k, &qn, &kn}) {
        require(t->dtype == DType::BF16 && t->is_contiguous() && t->data != nullptr &&
                    reinterpret_cast<std::uintptr_t>(t->data) % 4 == 0,
                op, "q/k/qn/kn must be contiguous 4-byte-aligned BF16");
        require(t->ne[0] == kHeadDim && t->ne[3] == 1, op, "heads must be [128, heads, T]");
    }
    for (int i = 0; i < 3; ++i) {
        require(q.ne[i] == qn.ne[i] && k.ne[i] == kn.ne[i], op, "outputs must match their inputs");
    }
    require(q.ne[2] == k.ne[2] && q.ne[1] > 0 && k.ne[1] > 0, op, "q and k must cover the same tokens");
    require(q.data != k.data && q.data != kn.data && k.data != qn.data, op, "q and k must not alias");
    require(finite_positive(eps), op, "eps must be positive and finite");
    const int tokens = q.ne[2];
    if (positions != nullptr) {
        require(positions->dtype == DType::I32 && positions->is_contiguous() && positions->numel() == tokens &&
                    positions->data != nullptr,
                op, "positions must be contiguous I32 [T]");
        require(finite_positive(theta), op, "theta must be positive and finite");
    }
    if (tokens == 0) { return; }
    const std::int64_t heads  = static_cast<std::int64_t>(q.ne[1] + k.ne[1]) * tokens;
    const auto blocks         = static_cast<unsigned>((heads + kWarpsPerHead - 1) / kWarpsPerHead);
    qk_norm_rope_kernel<<<blocks, 32 * kWarpsPerHead, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(q.data), static_cast<const __nv_bfloat162*>(k.data),
        static_cast<__nv_bfloat162*>(qn.data), static_cast<__nv_bfloat162*>(kn.data),
        positions != nullptr ? static_cast<const std::int32_t*>(positions->data) : nullptr, q.ne[1], k.ne[1], tokens,
        theta, eps);
    CUDA_CHECK(cudaGetLastError());
}

void logit_softcap(Tensor& logits, float multiplier, float cap, cudaStream_t stream) {
    constexpr const char* op = "logit_softcap";
    require(logits.dtype == DType::FP32 || logits.dtype == DType::BF16, op, "logits must be FP32 or BF16");
    require(logits.is_contiguous(), op, "logits must be contiguous");
    require(finite_positive(multiplier) && finite_positive(cap), op, "multiplier/cap must be positive and finite");
    const std::int64_t n = logits.numel();
    if (n == 0) { return; }
    require(logits.data != nullptr, op, "data must be non-null");
    const int grid = static_cast<int>(std::min<std::int64_t>(4096, (n + kBlock - 1) / kBlock));
    if (logits.dtype == DType::FP32) {
        logit_softcap_kernel<<<grid, kBlock, 0, stream>>>(static_cast<float*>(logits.data), n, multiplier / cap, cap);
    } else {
        logit_softcap_kernel<<<grid, kBlock, 0, stream>>>(static_cast<__nv_bfloat16*>(logits.data), n,
                                                         multiplier / cap, cap);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
