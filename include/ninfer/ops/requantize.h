#pragma once

// ninfer::ops - requantizing GGML weights on the device.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// `rows` GGML Q8_0 rows of K values at `src` (K / 32 * 34 bytes each) written to `dst` as IQ4_XS rows
// (K / 256 * 136 bytes each). Lossy: for weights whose rounding costs only speed, such as a draft
// head (verification decides the output). K a multiple of 256; src and dst must not overlap.
void requantize_q8_0_to_iq4_xs(const void* src, void* dst, std::int32_t rows, std::int32_t k, cudaStream_t stream);

} // namespace ninfer::ops
