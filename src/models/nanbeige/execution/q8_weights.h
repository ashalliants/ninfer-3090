#pragma once

// Written for NInfer-3090.
//
// Load-time BF16 -> GGML Q8_0 requantization for the Nanbeige projections (NB-015). The Q8_0
// block format is the standard ggml one: per row of K values, K/32 blocks of
// {fp16 scale; int8 qs[32]} (34 bytes), scale = maxabs/127 over the block.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::nanbeige {

// Device-side Q8_0 codes for a BF16 [K, N] weight (dim0-fastest, row = one output channel).
// `dst` must hold rows * (k / 32) * 34 bytes, k a multiple of 32.
void quantize_bf16_to_q8_0(const void* src_bf16, std::int32_t rows, std::int32_t k, void* dst, cudaStream_t stream);

} // namespace ninfer::models::nanbeige
