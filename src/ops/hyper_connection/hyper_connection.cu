// Adapted from Infernix a3edb450 src/ops/hyper_connection/hyper_connection.cu (Apache-2.0).
// Modified for NInfer-3090: the composed route's norm multiplies by the stored FP32 norm weight
// (no unit offset), the namespaces and includes are NInfer's, and the int8 form (--hc-int8) runs
// the int8 fused route (T <= 16 only).

#include "ninfer/ops/hyper_connection.h"

#include "ops/hyper_connection/hyper_connection_mix_fused.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

// The int8 form exists only on the fused route: the public cap is that route's.
static_assert(kHcInt8MaxColumns == detail::kHcMixFusedMaxColumns,
              "--hc-int8 serves exactly the columns the fused route serves");

namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 256;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("hyper_connection: ") + message); }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hyper_connection ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

bool contiguous_2d(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[2] == 1 &&
           t.ne[3] == 1;
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFU, value, offset);
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < blockDim.x / 32; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

// One CTA per (stream, column). Each thread loads its elements d = tid, tid + 256, ... and their
// weights before any arithmetic and keeps the same per-thread order and block reduction.
// hidden <= 6144 (Qwen4-27B: 5120). Out-of-range slots add nothing, so the sums of narrower
// streams are unchanged.
constexpr int kNormPerThread = 24;
__global__ void __launch_bounds__(kThreads)
    norm_kernel(const bf16* __restrict__ residual, const float* __restrict__ weight, int hidden,
                int width, float eps, bf16* __restrict__ out) {
    __shared__ float scratch[kThreads / 32];
    const int s = blockIdx.x, t = blockIdx.y;
    const bf16* x =
        residual + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
    bf16* y = out + static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
    const float* w = weight + static_cast<std::size_t>(s) * hidden;
    bf16 xs[kNormPerThread];
    float ws[kNormPerThread];
#pragma unroll
    for (int i = 0; i < kNormPerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (d < hidden) {
            xs[i] = x[d];
            ws[i] = w[d];
        }
    }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kNormPerThread; ++i) {
        if (threadIdx.x + i * kThreads < hidden) {
            const float v = __bfloat162float(xs[i]);
            sum += v * v;
        }
    }
    const float inv = rsqrtf(block_sum(sum, scratch) / static_cast<float>(hidden) + eps);
#pragma unroll
    for (int i = 0; i < kNormPerThread; ++i) {
        const int d = threadIdx.x + i * kThreads;
        if (d < hidden) { y[d] = __float2bfloat16_rn(__bfloat162float(xs[i]) * inv * ws[i]); }
    }
}

__global__ void gates_kernel(const bf16* __restrict__ z, int rows, int rank, int streams,
                             int columns, bf16* __restrict__ mix, float* __restrict__ inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= rows || t >= columns) { return; }
    const float scale = 1.0F / static_cast<float>(streams);
    const float v     = __bfloat162float(z[static_cast<std::size_t>(t) * rows + i]) * scale;
    if (i < rank) {
        mix[static_cast<std::size_t>(t) * rank + i] = __float2bfloat16_rn(v * sigmoidf(v));
    } else if (inject != nullptr) {
        inject[static_cast<std::size_t>(t) * streams + (i - rank)] = 2.0F * sigmoidf(v);
    }
}

__global__ void collapse_kernel(const bf16* __restrict__ logits, const bf16* __restrict__ normalized,
                                int hidden, int streams, int columns, bf16* __restrict__ out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    float sum               = 0.0F;
    for (int s = 0; s < streams; ++s) {
        const std::size_t i =
            static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d;
        sum += sigmoidf(__bfloat162float(logits[i])) * __bfloat162float(normalized[i]);
    }
    out[static_cast<std::size_t>(t) * hidden + d] =
        __float2bfloat16_rn(sum / static_cast<float>(streams));
}

// r + inject * v compiles to one FFMA (nvcc's default --fmad=true contraction; cuobjdump shows
// FFMA). hc_fused_read's fold computes __fmaf_rn(inject, v, r) and its bitwise equality with this
// kernel depends on that contraction; writing __fmaf_rn here changes this kernel's SASS, so it is
// left as is (ninfer_hyper_connection_test compares the two bitwise).
__global__ void inject_kernel(const bf16* __restrict__ y, const float* __restrict__ inject,
                              int hidden, int streams, int columns, bf16* __restrict__ residual) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const float v           = __bfloat162float(y[static_cast<std::size_t>(t) * hidden + d]);
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int s = 0; s < streams; ++s) {
        bf16& r = residual[static_cast<std::size_t>(t) * width +
                           static_cast<std::size_t>(s) * hidden + d];
        r       = __float2bfloat16_rn(__bfloat162float(r) +
                                      inject[static_cast<std::size_t>(t) * streams + s] * v);
    }
}

// Wide prefill inject (streams == 4, columns > 16): reads y once and updates all 4 residual
// streams per thread with 256 threads/CTA (32x fewer CTAs and 4x fewer y reads; bit-identical).
__global__ void __launch_bounds__(256)
    inject_vec8_wide4_kernel(const bf16* __restrict__ y, const float* __restrict__ inject, int hidden,
                             int columns, bf16* __restrict__ residual) {
    const int d = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    const int t = static_cast<int>(blockIdx.y);
    if (d >= hidden || t >= columns) { return; }
    const uint4 yv = __ldg(reinterpret_cast<const uint4*>(y + static_cast<std::size_t>(t) * hidden + d));
    const std::uint32_t ybits[4] = {yv.x, yv.y, yv.z, yv.w};
    float y_arr[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y_arr[2 * i]     = __uint_as_float(ybits[i] << 16);
        y_arr[2 * i + 1] = __uint_as_float(ybits[i] & 0xFFFF0000U);
    }
    const std::size_t rbase = static_cast<std::size_t>(t) * (4 * static_cast<std::size_t>(hidden)) + d;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float g = __ldg(inject + static_cast<std::size_t>(t) * 4 + s);
        auto* rp      = reinterpret_cast<uint4*>(residual + rbase + static_cast<std::size_t>(s) * hidden);
        const uint4 rv = *rp;
        const std::uint32_t rbits[4] = {rv.x, rv.y, rv.z, rv.w};
        bf16 out_r[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float r0   = __uint_as_float(rbits[i] << 16);
            const float r1   = __uint_as_float(rbits[i] & 0xFFFF0000U);
            out_r[2 * i]     = __float2bfloat16_rn(r0 + g * y_arr[2 * i]);
            out_r[2 * i + 1] = __float2bfloat16_rn(r1 + g * y_arr[2 * i + 1]);
        }
        *rp = *reinterpret_cast<const uint4*>(out_r);
    }
}

// Vectorized 8-BF16 (16-byte) inject_kernel: 32 threads/CTA and 1 stream/CTA (blockIdx.z = s)
// spreads decode/verify calls across all 80 SMs (e.g. T=4 -> 128 CTAs vs 16), bit-for-bit identical.
__global__ void __launch_bounds__(32)
    inject_vec8_kernel(const bf16* __restrict__ y, const float* __restrict__ inject, int hidden,
                       int streams, int columns, bf16* __restrict__ residual) {
    const int d = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 8;
    const int t = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    if (d >= hidden || t >= columns || s >= streams) { return; }
    const float g  = inject[static_cast<std::size_t>(t) * streams + s];
    const uint4 yv = __ldg(reinterpret_cast<const uint4*>(y + static_cast<std::size_t>(t) * hidden + d));
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    auto* rp = reinterpret_cast<uint4*>(residual + static_cast<std::size_t>(t) * width +
                                        static_cast<std::size_t>(s) * hidden + d);
    const uint4 rv = *rp;
    const std::uint32_t ybits[4] = {yv.x, yv.y, yv.z, yv.w};
    const std::uint32_t rbits[4] = {rv.x, rv.y, rv.z, rv.w};
    bf16 out_r[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float y0   = __uint_as_float(ybits[i] << 16);
        const float y1   = __uint_as_float(ybits[i] & 0xFFFF0000U);
        const float r0   = __uint_as_float(rbits[i] << 16);
        const float r1   = __uint_as_float(rbits[i] & 0xFFFF0000U);
        out_r[2 * i]     = __float2bfloat16_rn(r0 + g * y0);
        out_r[2 * i + 1] = __float2bfloat16_rn(r1 + g * y1);
    }
    *rp = *reinterpret_cast<const uint4*>(out_r);
}

__global__ void expand_kernel(const bf16* __restrict__ x, int hidden, int streams, int columns,
                              bf16* __restrict__ residual) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    const bf16 v            = x[static_cast<std::size_t>(t) * hidden + d];
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    for (int s = 0; s < streams; ++s) {
        residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d] =
            v;
    }
}

// The composed route's steps (private to hyper_connection_mix).
void hyper_connection_norm(const Tensor& residual, const Tensor& weight, std::int32_t streams,
                           float eps, Tensor& out, cudaStream_t stream) {
    const int width = residual.ne[0], columns = residual.ne[1];
    require(width / streams <= kThreads * kNormPerThread, "norm streams are wider than 6144");
    norm_kernel<<<dim3(streams, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(residual.data), static_cast<const float*>(weight.data),
        width / streams, width, eps, static_cast<bf16*>(out.data));
    check_launch("norm");
}

void hyper_connection_gates(const Tensor& z, std::int32_t rank, std::int32_t streams, Tensor& mix,
                            Tensor* inject, cudaStream_t stream) {
    const int columns = z.ne[1];
    const int rows    = z.ne[0];
    gates_kernel<<<dim3((rows + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(z.data), rows, rank, streams, columns,
        static_cast<bf16*>(mix.data), inject != nullptr ? static_cast<float*>(inject->data) : nullptr);
    check_launch("gates");
}

void hyper_connection_collapse(const Tensor& mix_logits, const Tensor& normalized,
                               std::int32_t streams, Tensor& out, cudaStream_t stream) {
    const int columns = mix_logits.ne[1], hidden = out.ne[0];
    collapse_kernel<<<dim3((hidden + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(mix_logits.data), static_cast<const bf16*>(normalized.data),
        hidden, streams, columns, static_cast<bf16*>(out.data));
    check_launch("collapse");
}

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The composed route's intermediates: Rn, z, m and u in BF16, then the projections' own workspace.
std::size_t composed_bytes(const Weight& down, const Weight& up, LinearPolicy policy,
                           std::int32_t rank, std::int32_t max_tokens) {
    const auto width = static_cast<std::size_t>(up.n);
    const auto T     = static_cast<std::size_t>(max_tokens);
    return align256(width * T * 2) + align256(static_cast<std::size_t>(down.n) * T * 2) +
           align256(static_cast<std::size_t>(rank) * T * 2) + align256(width * T * 2) +
           std::max(
               linear_workspace_capacity_bytes(down.qtype, down.n, down.k, policy, 1, max_tokens),
               linear_workspace_capacity_bytes(up.qtype, up.n, up.k, policy, 1, max_tokens));
}

bool int8_weights(const HcInt8Weights& w) {
    const auto aligned = [](const void* p) {
        return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
    };
    return w.codes != nullptr && w.scales != nullptr && aligned(w.codes) && aligned(w.scales) &&
           w.n > 0 && w.k > 0 && w.k % kHcInt8Group == 0;
}

} // namespace

namespace {

// hyper_connection_mix, optionally after hyper_connection_inject(*inject_y, *inject_gates, residual): the route that
// can applies the inject where it reads the residual, the others run it first.
void mix_after_inject(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight& up,
                      LinearPolicy policy, std::int32_t streams, std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                      WorkspaceArena& workspace, cudaStream_t stream, const Tensor* inject_y,
                      const Tensor* inject_gates) {
    require(contiguous_2d(residual, DType::BF16) && contiguous_2d(x, DType::BF16) &&
                norm_weight.data != nullptr && norm_weight.dtype == DType::FP32 &&
                norm_weight.is_contiguous() && streams > 0 && rank > 0,
            "mix requires contiguous BF16 residual and x and an FP32 norm weight");
    // The fused route reads each stream's slice of residual with 16-byte loads.
    require(reinterpret_cast<std::uintptr_t>(residual.data) % 16 == 0,
            "mix residual must be 16-byte aligned");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden && hidden % 8 == 0 &&
                norm_weight.numel() == residual.ne[0] && down.k == residual.ne[0] &&
                up.n == residual.ne[0] && up.k == rank &&
                down.n == rank + (inject != nullptr ? streams : 0),
            "mix shapes disagree");
    require(down.qtype == QType::BF16 && up.qtype == QType::BF16 &&
                down.layout == QuantLayout::Contiguous && up.layout == QuantLayout::Contiguous,
            "mix weights must be contiguous BF16");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams &&
                    inject->ne[1] == T,
                "mix inject output must be FP32 [S, T]");
    }
    require(eps > 0, "mix epsilon must be positive");
    // Checked before the route choice: the fused route never reaches linear()'s own check.
    require(valid_dense_linear_policy(policy),
            "mix requires a valid LinearPolicy (not AllowA8GgmlDecodeMma, which is for GGML weights)");
    auto scope = workspace.scope();
    const bool fused = detail::hc_mix_fused_supported(down, up, hidden, streams, rank, T);
    const bool sm70  = !fused && detail::hc_mix_sm70_supported(down, up, norm_weight.data, hidden, streams, rank, T);
    const bool inject_in_stats =
        inject_y != nullptr && sm70 && detail::hc_mix_sm70_inject_supported(hidden, streams) &&
        reinterpret_cast<std::uintptr_t>(inject_y->data) % 16 == 0;
    if (inject_y != nullptr && !inject_in_stats) {
        Tensor target = residual; // a view of the same storage
        hyper_connection_inject(*inject_y, *inject_gates, target, stream);
    }
    if (fused) {
        const DeviceSpan partials =
            workspace.alloc_bytes(detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
        detail::hc_mix_fused(residual, norm_weight, down, up, streams, rank, eps, x, inject,
                             partials.data, stream);
        return;
    }
    if (sm70) {
        const DeviceSpan scratch =
            workspace.alloc_bytes(detail::hc_mix_sm70_workspace_bytes(down.n, streams, rank, T, hidden));
        detail::hc_mix_sm70(residual, norm_weight, down, up, streams, rank, eps, x, inject, scratch.data, stream,
                            inject_in_stats ? inject_y : nullptr, inject_in_stats ? inject_gates : nullptr);
        return;
    }
    Tensor normalized = workspace.alloc(DType::BF16, {residual.ne[0], T});
    hyper_connection_norm(residual, norm_weight, streams, eps, normalized, stream);
    Tensor z = workspace.alloc(DType::BF16, {down.n, T});
    linear(normalized, down, z, policy, workspace, stream);
    Tensor m = workspace.alloc(DType::BF16, {rank, T});
    hyper_connection_gates(z, rank, streams, m, inject, stream);
    Tensor u = workspace.alloc(DType::BF16, {up.n, T});
    linear(m, up, u, policy, workspace, stream);
    hyper_connection_collapse(u, normalized, streams, x, stream);
}

} // namespace

void hyper_connection_mix(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                          const Weight& up, LinearPolicy policy, std::int32_t streams,
                          std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    mix_after_inject(residual, norm_weight, down, up, policy, streams, rank, eps, x, inject, workspace, stream, nullptr,
                     nullptr);
}

void hyper_connection_inject_mix(const Tensor& y, const Tensor& gates, Tensor& residual, const Tensor& norm_weight,
                                 const Weight& down, const Weight& up, LinearPolicy policy, std::int32_t streams,
                                 std::int32_t rank, float eps, Tensor& x, Tensor* inject, WorkspaceArena& workspace,
                                 cudaStream_t stream) {
    require(contiguous_2d(y, DType::BF16) && contiguous_2d(gates, DType::FP32) && contiguous_2d(residual, DType::BF16) &&
                streams > 0 && residual.ne[0] == streams * y.ne[0] && y.ne[1] == residual.ne[1] &&
                gates.ne[0] == streams && gates.ne[1] == residual.ne[1],
            "inject_mix requires BF16 y [H, T], FP32 gates [S, T] and a BF16 residual [S*H, T]");
    mix_after_inject(residual, norm_weight, down, up, policy, streams, rank, eps, x, inject, workspace, stream, &y,
                     &gates);
}

std::size_t hyper_connection_mix_workspace_capacity_bytes(const Weight& down, const Weight& up,
                                                          LinearPolicy policy,
                                                          std::int32_t streams, std::int32_t rank,
                                                          std::int32_t max_tokens) {
    require(max_tokens > 0 && streams > 0 && rank > 0,
            "mix workspace needs positive T, streams and rank");
    require(valid_dense_linear_policy(policy),
            "mix requires a valid LinearPolicy (not AllowA8GgmlDecodeMma, which is for GGML weights)");
    std::size_t bytes = composed_bytes(down, up, policy, rank, max_tokens);
    // The sm_70 tensor-core route's bytes grow with T: its widest call bounds every narrower one.
    bytes = std::max(bytes, detail::hc_mix_sm70_workspace_bytes(down.n, streams, rank, max_tokens, up.n / streams));
    for (std::int32_t T = 1; T <= std::min(max_tokens, detail::kHcMixFusedMaxColumns); ++T) {
        bytes = std::max(bytes, detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
    }
    return bytes;
}

void hyper_connection_mix(const Tensor& residual, const Tensor& norm_weight,
                          const HcInt8Weights& down, const HcInt8Weights& up, std::int32_t streams,
                          std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    require(contiguous_2d(residual, DType::BF16) && contiguous_2d(x, DType::BF16) &&
                norm_weight.data != nullptr && norm_weight.dtype == DType::FP32 &&
                norm_weight.is_contiguous() && streams > 0 && rank > 0,
            "mix requires contiguous BF16 residual and x and an FP32 norm weight");
    require(reinterpret_cast<std::uintptr_t>(residual.data) % 16 == 0,
            "mix residual must be 16-byte aligned");
    const std::int32_t T = residual.ne[1], hidden = x.ne[0];
    require(T > 0 && x.ne[1] == T && residual.ne[0] == streams * hidden && hidden % 8 == 0 &&
                norm_weight.numel() == residual.ne[0] && down.k == residual.ne[0] &&
                up.n == residual.ne[0] && up.k == rank &&
                down.n == rank + (inject != nullptr ? streams : 0),
            "mix shapes disagree");
    require(int8_weights(down) && int8_weights(up),
            "mix int8 weights need 16-byte aligned codes and scales and K a multiple of 32");
    if (inject != nullptr) {
        require(contiguous_2d(*inject, DType::FP32) && inject->ne[0] == streams &&
                    inject->ne[1] == T,
                "mix inject output must be FP32 [S, T]");
    }
    require(eps > 0, "mix epsilon must be positive");
    require(detail::hc_mix_int8_fused_supported(down, up, hidden, streams, rank, T),
            "the int8 mix serves S = 4, H = 2560, rank a multiple of 32 up to 512 and 1..16 "
            "columns (wider calls use the BF16 weights)");
    auto scope                = workspace.scope();
    const DeviceSpan partials =
        workspace.alloc_bytes(detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
    detail::hc_mix_int8_fused(residual, norm_weight, down, up, streams, rank, eps, x, inject,
                              partials.data, stream);
}

std::size_t hyper_connection_mix_workspace_capacity_bytes(const HcInt8Weights& down,
                                                          const HcInt8Weights& up,
                                                          std::int32_t streams, std::int32_t rank,
                                                          std::int32_t max_tokens) {
    require(max_tokens > 0 && max_tokens <= kHcInt8MaxColumns && streams > 0 && rank > 0 &&
                down.n > 0 && up.n > 0,
            "int8 mix workspace needs T in [1, 16] and positive streams and rank");
    std::size_t bytes = 0;
    for (std::int32_t T = 1; T <= max_tokens; ++T) {
        bytes = std::max(bytes, detail::hc_mix_fused_workspace_bytes(down.n, streams, T));
    }
    return bytes;
}

void hyper_connection_inject(const Tensor& y, const Tensor& inject, Tensor& residual,
                             cudaStream_t stream) {
    require(contiguous_2d(y, DType::BF16) && contiguous_2d(inject, DType::FP32) &&
                contiguous_2d(residual, DType::BF16),
            "inject requires contiguous tensors");
    const int hidden = y.ne[0], columns = y.ne[1], streams = inject.ne[0];
    require(inject.ne[1] == columns && residual.ne[0] == streams * hidden &&
                residual.ne[1] == columns && columns > 0,
            "inject shapes disagree");
#if defined(NINFER_SM70)
    // Volta (volta-revival port): the 16-byte forms. Other cards keep inject_kernel (same bits).
    const auto aligned16 = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; };
    if (hidden % 8 == 0 && aligned16(y.data) && aligned16(residual.data) && columns <= 65535 && streams <= 65535) {
        const int vecs = hidden / 8;
        if (columns > 16 && streams == 4) {
            inject_vec8_wide4_kernel<<<dim3((vecs + 255) / 256, columns), 256, 0, stream>>>(
                static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data), hidden, columns,
                static_cast<bf16*>(residual.data));
            check_launch("inject vec8 wide4");
            return;
        }
        inject_vec8_kernel<<<dim3((vecs + 31) / 32, columns, streams), 32, 0, stream>>>(
            static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data), hidden, streams,
            columns, static_cast<bf16*>(residual.data));
        check_launch("inject vec8");
        return;
    }
#endif
    inject_kernel<<<dim3((hidden + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(y.data), static_cast<const float*>(inject.data), hidden, streams,
        columns, static_cast<bf16*>(residual.data));
    check_launch("inject");
}

void hyper_connection_expand(const Tensor& x, std::int32_t streams, Tensor& residual,
                             cudaStream_t stream) {
    require(contiguous_2d(x, DType::BF16) && contiguous_2d(residual, DType::BF16) && streams > 0,
            "expand requires contiguous BF16 tensors");
    const int hidden = x.ne[0], columns = x.ne[1];
    require(residual.ne[0] == streams * hidden && residual.ne[1] == columns && columns > 0,
            "expand shapes disagree");
    expand_kernel<<<dim3((hidden + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(x.data), hidden, streams, columns,
        static_cast<bf16*>(residual.data));
    check_launch("expand");
}

} // namespace ninfer::ops
