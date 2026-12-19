// Written for NInfer-3090.

#include "models/nanbeige/execution/verify_argmax.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::models::nanbeige {
namespace {

struct Candidate {
    float value;
    std::int32_t index;
};

__device__ Candidate better(Candidate a, Candidate b) {
    // First strict maximum: larger value wins; equal values keep the smaller index.
    if (b.value > a.value) {
        return b;
    }
    if (a.value > b.value) {
        return a;
    }
    return (b.index < a.index) ? b : a;
}

__global__ void verify_argmax_kernel(const float* logits, std::int32_t* ids, std::int32_t* finite,
                                     std::int32_t vocab, std::int32_t cols) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= cols) {
        return;
    }
    Candidate best{-INFINITY, vocab};
    const float* column = logits + static_cast<std::size_t>(col) * vocab;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < vocab; v += blockDim.x) {
        best = better(best, Candidate{column[v], v});
    }
    __shared__ Candidate partial[256];
    partial[threadIdx.x] = best;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (static_cast<std::int32_t>(threadIdx.x) < step) {
            partial[threadIdx.x] = better(partial[threadIdx.x], partial[threadIdx.x + step]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const Candidate winner = partial[0];
        ids[col]               = winner.index;
        finite[col]            = std::isfinite(winner.value) ? 1 : 0;
    }
}

} // namespace

void verify_argmax_launch(const Tensor& logits, Tensor& ids, Tensor& finite, cudaStream_t stream) {
    if (logits.dtype != DType::FP32 || ids.dtype != DType::I32 || finite.dtype != DType::I32) {
        throw std::invalid_argument("verify_argmax: logits FP32, ids/finite I32");
    }
    const std::int32_t vocab = logits.ne[0];
    const std::int32_t cols  = logits.ne[1];
    if (ids.ne[0] < cols || finite.ne[0] < cols) {
        throw std::invalid_argument("verify_argmax: output buffers narrower than the logits");
    }
    verify_argmax_kernel<<<static_cast<unsigned>(cols), 256, 0, stream>>>(
        static_cast<const float*>(logits.data), static_cast<std::int32_t*>(ids.data),
        static_cast<std::int32_t*>(finite.data), vocab, cols);
}

} // namespace ninfer::models::nanbeige
