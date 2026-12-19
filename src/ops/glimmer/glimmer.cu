// Implements: include/ninfer/ops/glimmer.h
#include "ninfer/ops/glimmer.h"

#include "core/device.h" // CUDA_CHECK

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

// One block per row. In place is safe: every thread reads its own values before the reduction's barrier and
// writes only those values after it.
__global__ void rms_normalize_kernel(const __nv_bfloat16* __restrict__ x, std::int64_t x_stride,
                                     __nv_bfloat16* out, std::int64_t out_stride, int d, float eps) {
    __shared__ float shared[kBlock / 32];
    const __nv_bfloat16* row = x + blockIdx.x * x_stride;
    __nv_bfloat16* dst       = out + blockIdx.x * out_stride;
    float values[kMaxRow / kBlock];
    float sum = 0.0f;
    int n     = 0;
    for (int i = threadIdx.x; i < d; i += kBlock, ++n) {
        values[n] = __bfloat162float(row[i]);
        sum += values[n] * values[n];
    }
    const float inv = rsqrtf(block_sum(sum, shared) / static_cast<float>(d) + eps);
    n = 0;
    for (int i = threadIdx.x; i < d; i += kBlock, ++n) { dst[i] = __float2bfloat16_rn(values[n] * inv); }
}

__global__ void rmsnorm_residual_add_kernel(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ w,
                                            __nv_bfloat16* __restrict__ x, int d, float eps) {
    __shared__ float shared[kBlock / 32];
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * d;
    float values[kMaxRow / kBlock];
    float sum = 0.0f;
    int n     = 0;
    for (int i = threadIdx.x; i < d; i += kBlock, ++n) {
        values[n] = __bfloat162float(y[base + i]);
        sum += values[n] * values[n];
    }
    const float inv = rsqrtf(block_sum(sum, shared) / static_cast<float>(d) + eps);
    n = 0;
    for (int i = threadIdx.x; i < d; i += kBlock, ++n) {
        const float normed = __bfloat162float(__float2bfloat16_rn(values[n] * inv * (1.0f + __bfloat162float(w[i]))));
        x[base + i]        = __float2bfloat16_rn(__bfloat162float(x[base + i]) + normed);
    }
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
    rms_normalize_kernel<<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), x.nb[1] / element, static_cast<__nv_bfloat16*>(out.data),
        out.nb[1] / element, static_cast<int>(x.ne[0]), eps);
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
    rmsnorm_residual_add_kernel<<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(y.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(x.data), static_cast<int>(x.ne[0]), eps);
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
