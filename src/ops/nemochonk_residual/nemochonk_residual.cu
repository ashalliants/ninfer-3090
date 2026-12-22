// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Implements: include/ninfer/ops/nemochonk_residual.h
#include "ninfer/ops/nemochonk_residual.h"

#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kBlock = 256;

// Sum over the block, broadcast to every thread. `shared` holds kBlock / 32 floats.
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

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void wide_init_kernel(const __nv_bfloat16* __restrict__ embedding, float* __restrict__ streams, int dim,
                                 int nstreams, std::int64_t tokens) {
    const std::int64_t total = static_cast<std::int64_t>(dim) * tokens;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t t = i / dim;
        const int d          = static_cast<int>(i - t * dim);
        const float e        = __bfloat162float(embedding[i]);
        float* row           = streams + t * nstreams * static_cast<std::int64_t>(dim) + d;
        for (int s = 0; s < nstreams; ++s) { row[static_cast<std::int64_t>(s) * dim] = e; }
    }
}

// One block per token. The mix is computed twice with the same fmaf chain (once for the sum of squares, once
// for the output), so both passes see the same FP32 value without holding up to 16384 values on chip.
__global__ void __launch_bounds__(kBlock) wide_read_kernel(const float* __restrict__ streams,
                                                           const __nv_bfloat16* __restrict__ read_logit,
                                                           const __nv_bfloat16* __restrict__ norm_weight,
                                                           __nv_bfloat16* __restrict__ out, int dim, int nstreams,
                                                           float eps) {
    __shared__ float gain[kNemochonkResidualMaxStreams];
    __shared__ float shared[kBlock / 32];
    if (threadIdx.x < nstreams) { gain[threadIdx.x] = sigmoidf(__bfloat162float(read_logit[threadIdx.x])); }
    __syncthreads();
    const float* token = streams + static_cast<std::int64_t>(blockIdx.x) * nstreams * dim;
    float sum          = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kBlock) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) { mix = fmaf(gain[s], token[static_cast<std::int64_t>(s) * dim + d], mix); }
        sum = fmaf(mix, mix, sum);
    }
    const float inv = rsqrtf(block_sum(sum, shared) / static_cast<float>(dim) + eps);
    __nv_bfloat16* dst = out + static_cast<std::int64_t>(blockIdx.x) * dim;
    for (int d = threadIdx.x; d < dim; d += kBlock) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) { mix = fmaf(gain[s], token[static_cast<std::int64_t>(s) * dim + d], mix); }
        dst[d] = __float2bfloat16_rn(mix * inv * __bfloat162float(norm_weight[d]));
    }
}

__device__ __forceinline__ float load_update(const __nv_bfloat16* p, std::int64_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ float load_update(const float* p, std::int64_t i) { return p[i]; }

template <class U>
__global__ void __launch_bounds__(kBlock) wide_write_kernel(float* __restrict__ streams, const U* __restrict__ update,
                                                            const __nv_bfloat16* __restrict__ write_logit,
                                                            const __nv_bfloat16* __restrict__ retention_logit,
                                                            float max_forget, int dim, int nstreams,
                                                            std::int64_t tokens) {
    __shared__ float write[kNemochonkResidualMaxStreams];
    __shared__ float retention[kNemochonkResidualMaxStreams];
    if (threadIdx.x < nstreams) {
        write[threadIdx.x]     = 2.0f * sigmoidf(__bfloat162float(write_logit[threadIdx.x]));
        retention[threadIdx.x] = 1.0f - max_forget * sigmoidf(-__bfloat162float(retention_logit[threadIdx.x]));
    }
    __syncthreads();
    const std::int64_t total = static_cast<std::int64_t>(dim) * tokens;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t t = i / dim;
        const int d          = static_cast<int>(i - t * dim);
        const float u        = load_update(update, i);
        float* row           = streams + t * nstreams * static_cast<std::int64_t>(dim) + d;
        for (int s = 0; s < nstreams; ++s) {
            float& x = row[static_cast<std::int64_t>(s) * dim];
            x        = __fadd_rn(__fmul_rn(retention[s], x), __fmul_rn(write[s], u));
        }
    }
}

__global__ void copy_columns_kernel(const __nv_bfloat16* __restrict__ a, int a_cols, const __nv_bfloat16* __restrict__ b,
                                    int b_cols, const std::int32_t* __restrict__ src_index,
                                    const std::int32_t* __restrict__ dst_index, __nv_bfloat16* __restrict__ dst, int dst_cols,
                                    int dim) {
    const int i   = blockIdx.x;
    const int src = src_index[i];
    const int to  = dst_index != nullptr ? dst_index[i] : i;
    const __nv_bfloat16* from;
    if (src >= 0) {
        if (src >= a_cols) { __trap(); }
        from = a + static_cast<std::int64_t>(src) * dim;
    } else {
        if (-1 - src >= b_cols) { __trap(); }
        from = b + static_cast<std::int64_t>(-1 - src) * dim;
    }
    if (to < 0 || to >= dst_cols) { __trap(); }
    __nv_bfloat16* out = dst + static_cast<std::int64_t>(to) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) { out[d] = from[d]; }
}

constexpr int kProbabilityThreads = 1024;

__global__ void __launch_bounds__(kProbabilityThreads)
    pick_probability_kernel(const float* __restrict__ logits, int vocab, const std::int32_t* __restrict__ ids, float* __restrict__ probability) {
    __shared__ float part[kProbabilityThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x / 32;
    const float* x = logits + static_cast<std::int64_t>(blockIdx.x) * vocab;
    const int id   = ids[blockIdx.x];
    if (id < 0 || id >= vocab) { __trap(); }
    // The block's reduction of every thread's v, for all threads.
    const auto reduce = [&](float v, auto op) {
        for (int offset = 16; offset > 0; offset >>= 1) { v = op(v, __shfl_xor_sync(0xffffffffu, v, offset)); }
        __syncthreads();
        if (lane == 0) { part[warp] = v; }
        __syncthreads();
        v = part[0];
        for (int w = 1; w < warps; ++w) { v = op(v, part[w]); }
        return v;
    };
    float top = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) { top = fmaxf(top, x[i]); }
    top       = reduce(top, [](float a, float b) { return fmaxf(a, b); });
    float sum = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) { sum += expf(x[i] - top); }
    sum = reduce(sum, [](float a, float b) { return a + b; });
    if (threadIdx.x == 0) { probability[blockIdx.x] = expf(x[id] - top) / sum; }
}

void require(bool ok, const char* op, const char* what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool contiguous_vector(const Tensor& t, DType dtype, std::int64_t n) {
    return t.dtype == dtype && t.data != nullptr && t.numel() == n && t.is_contiguous();
}

// streams [D, S, T] FP32 contiguous; returns T.
std::int64_t check_streams(const Tensor& streams, const char* op) {
    require(streams.dtype == DType::FP32, op, "streams must be FP32");
    require(streams.ne[3] == 1, op, "streams must be 3-D [D, S, T]");
    require(streams.ne[0] >= 1 && streams.ne[0] <= kNemochonkResidualMaxDim, op, "D must be in [1, 16384]");
    require(streams.ne[1] >= 1 && streams.ne[1] <= kNemochonkResidualMaxStreams, op, "S must be in [1, 16]");
    require(streams.ne[2] >= 1, op, "T must be positive");
    require(streams.is_contiguous(), op, "streams must be contiguous [D, S, T]");
    require(streams.data != nullptr, op, "streams data must be non-null");
    return streams.ne[2];
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto* a0 = static_cast<const unsigned char*>(a.data);
    const auto* b0 = static_cast<const unsigned char*>(b.data);
    return a0 < b0 + b.bytes() && b0 < a0 + a.bytes();
}

unsigned grid_for(std::int64_t total) {
    return static_cast<unsigned>(std::min<std::int64_t>((total + kBlock - 1) / kBlock, 4096));
}

} // namespace

void nemochonk_wide_init(const Tensor& embedding, Tensor& streams, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_wide_init";
    const std::int64_t tokens = check_streams(streams, op);
    const int dim = streams.ne[0], nstreams = streams.ne[1];
    require(embedding.dtype == DType::BF16 && embedding.is_contiguous(), op, "embedding must be contiguous BF16");
    require(embedding.ne[0] == dim && embedding.ne[1] == tokens && embedding.ne[2] == 1 && embedding.ne[3] == 1, op,
            "embedding must be [D, T] with the streams' D and T");
    require(embedding.data != nullptr, op, "embedding data must be non-null");
    require(!overlaps(embedding, streams), op, "embedding must not overlap streams");
    wide_init_kernel<<<grid_for(dim * tokens), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(embedding.data), static_cast<float*>(streams.data), dim, nstreams, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_wide_read(const Tensor& streams, const Tensor& read_logit, const Tensor& norm_weight, float eps,
                         Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_wide_read";
    const std::int64_t tokens = check_streams(streams, op);
    const int dim = streams.ne[0], nstreams = streams.ne[1];
    require(contiguous_vector(read_logit, DType::BF16, nstreams), op, "read_logit must be contiguous BF16 [S]");
    require(contiguous_vector(norm_weight, DType::BF16, dim), op, "norm_weight must be contiguous BF16 [D]");
    require(std::isfinite(eps) && eps > 0.0f, op, "eps must be positive and finite");
    require(out.dtype == DType::BF16 && out.is_contiguous(), op, "out must be contiguous BF16");
    require(out.ne[0] == dim && out.ne[1] == tokens && out.ne[2] == 1 && out.ne[3] == 1, op,
            "out must be [D, T] with the streams' D and T");
    require(out.data != nullptr, op, "out data must be non-null");
    require(!overlaps(out, streams), op, "out must not overlap streams");
    require(tokens <= 0x7fffffff, op, "too many tokens");
    wide_read_kernel<<<static_cast<unsigned>(tokens), kBlock, 0, stream>>>(
        static_cast<const float*>(streams.data), static_cast<const __nv_bfloat16*>(read_logit.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data), static_cast<__nv_bfloat16*>(out.data), dim, nstreams,
        eps);
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_wide_write(Tensor& streams, const Tensor& update, const Tensor& write_logit,
                          const Tensor& retention_logit, float max_forget, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_wide_write";
    const std::int64_t tokens = check_streams(streams, op);
    const int dim = streams.ne[0], nstreams = streams.ne[1];
    require((update.dtype == DType::BF16 || update.dtype == DType::FP32) && update.is_contiguous(), op,
            "update must be contiguous BF16 or FP32");
    require(update.ne[0] == dim && update.ne[1] == tokens && update.ne[2] == 1 && update.ne[3] == 1, op,
            "update must be [D, T] with the streams' D and T");
    require(contiguous_vector(write_logit, DType::BF16, nstreams), op, "write_logit must be contiguous BF16 [S]");
    require(contiguous_vector(retention_logit, DType::BF16, nstreams), op,
            "retention_logit must be contiguous BF16 [S]");
    require(std::isfinite(max_forget) && max_forget >= 0.0f && max_forget <= 1.0f, op,
            "max_forget must be finite and in [0, 1]");
    require(update.data != nullptr, op, "update data must be non-null");
    require(!overlaps(update, streams), op, "update must not overlap streams");
    const auto* wl = static_cast<const __nv_bfloat16*>(write_logit.data);
    const auto* rl = static_cast<const __nv_bfloat16*>(retention_logit.data);
    auto* s        = static_cast<float*>(streams.data);
    const unsigned grid = grid_for(dim * tokens);
    if (update.dtype == DType::BF16) {
        wide_write_kernel<<<grid, kBlock, 0, stream>>>(s, static_cast<const __nv_bfloat16*>(update.data), wl, rl,
                                                       max_forget, dim, nstreams, tokens);
    } else {
        wide_write_kernel<<<grid, kBlock, 0, stream>>>(s, static_cast<const float*>(update.data), wl, rl, max_forget,
                                                       dim, nstreams, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_copy_columns(const Tensor& a, const Tensor& b, const Tensor& src_index, const Tensor* dst_index, Tensor& dst,
                            cudaStream_t stream) {
    constexpr const char* op = "nemochonk_copy_columns";
    const auto matrix = [&](const Tensor& t, const char* what) {
        require(t.dtype == DType::BF16 && t.data != nullptr && t.is_contiguous() && t.ne[2] == 1 && t.ne[3] == 1, op, what);
        require(t.ne[0] == dst.ne[0], op, "a, b and dst must have one D");
    };
    matrix(dst, "dst must be contiguous BF16 [D, columns]");
    matrix(a, "a must be contiguous BF16 [D, columns]");
    matrix(b, "b must be contiguous BF16 [D, columns]");
    const std::int64_t n = src_index.ne[0];
    require(n >= 1 && n <= 65535 && contiguous_vector(src_index, DType::I32, n), op, "src_index must be contiguous I32 [n], 1 <= n <= 65535");
    require(dst_index == nullptr || contiguous_vector(*dst_index, DType::I32, n), op, "dst_index must be contiguous I32 [n]");
    require(!overlaps(dst, a) && !overlaps(dst, b) && !overlaps(dst, src_index) && (dst_index == nullptr || !overlaps(dst, *dst_index)), op,
            "dst must not overlap a, b or the indices");
    copy_columns_kernel<<<static_cast<unsigned>(n), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.data), a.ne[1], static_cast<const __nv_bfloat16*>(b.data), b.ne[1],
        static_cast<const std::int32_t*>(src_index.data), dst_index != nullptr ? static_cast<const std::int32_t*>(dst_index->data) : nullptr,
        static_cast<__nv_bfloat16*>(dst.data), dst.ne[1], dst.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_pick_probability(const Tensor& logits, const Tensor& ids, Tensor& probability, cudaStream_t stream) {
    constexpr const char* op   = "nemochonk_pick_probability";
    const std::int64_t columns = logits.ne[1];
    require(logits.dtype == DType::FP32 && logits.data != nullptr && logits.is_contiguous() && logits.ne[2] == 1 && logits.ne[3] == 1, op,
            "logits must be contiguous FP32 [V, T]");
    require(logits.ne[0] >= 1 && columns >= 1 && columns <= 65535, op, "V must be positive and T in [1, 65535]");
    require(contiguous_vector(ids, DType::I32, columns), op, "ids must be contiguous I32 [T]");
    require(contiguous_vector(probability, DType::FP32, columns), op, "probability must be contiguous FP32 [T]");
    require(!overlaps(probability, logits) && !overlaps(probability, ids), op, "probability must not overlap the inputs");
    pick_probability_kernel<<<static_cast<unsigned>(columns), kProbabilityThreads, 0, stream>>>(
        static_cast<const float*>(logits.data), logits.ne[0], static_cast<const std::int32_t*>(ids.data), static_cast<float*>(probability.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
