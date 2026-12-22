#pragma once

// Written for NInfer-3090 (NemoChonk's dense weights in fewer bytes, the same values).
//
// BF16 matrices re-encoded exactly at load, and the kernels that multiply by them:
//
//   Mxfp8  E4M3 codes and one E8M0 scale per 32 values of a row: 8.25 bits a weight. For the matrices that hold MXFP8
//          values in BF16 (docs/maintainer/nemochonk-model.md, "Conversion").
//          Planes: codes U8 [N][K], then scales U8 [N][K / 32].
//   Bf16c  a BF16 word as its low byte and a 4-bit code: 12.5 bits a weight, any BF16 values whose blocks fit. With U the upper
//          7 bits of a word's 8 exponent bits, a block of 256 values of a row stores B = max(max(U) - 7, 0), and the code is
//          the sign above U - B in 3 bits. A word with U < B is an exception, its U listed in the block's header (at
//          most 7 a block). The format is ninfer-all's bf16_c12_g256 (its docs/maintainer/tensor-formats.md, 3.7) with its own layout.
//          Planes: low bytes U8 [N][K], then codes [N][K / 2] (value 2i in the low nibble of byte i), then headers
//          U16 [N][K / 256][8]: B, then the exceptions, index | U << 9, unused ones 0xFFFF.
//
// The values are the BF16 matrix's bit for bit, and so are the products: nemochonk_coded_linear decodes a tile to
// the BF16 words and then runs the BF16 tile's instructions.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

enum class NemochonkCode : std::uint8_t { Mxfp8, Bf16c };

inline constexpr std::int32_t kNemochonkCodeBlock = 256; // K is a multiple of this
// The most columns nemochonk_coded_linear and nemochonk_coded_head take.
inline constexpr std::int32_t kNemochonkCodedColumns = 16;

struct NemochonkCodedMatrix {
    NemochonkCode code       = NemochonkCode::Bf16c;
    const std::uint8_t* data = nullptr; // 16-byte aligned, nemochonk_coded_bytes(code, n, k)
    std::int32_t n = 0, k = 0;
};

[[nodiscard]] std::size_t nemochonk_coded_bytes(NemochonkCode code, std::int32_t n, std::int32_t k);

/// Whether ops::linear runs the wide decode tile for BF16 [n, k], so that nemochonk_coded_linear gives its bits.
[[nodiscard]] bool nemochonk_coded_linear_supports(std::int32_t n, std::int32_t k);
/// The same for nemochonk_coded_head and projection_fp32.
[[nodiscard]] bool nemochonk_coded_head_supports(std::int32_t n, std::int32_t k);

/// Encodes `count` BF16 rows [k] at `rows` as rows first... of m, into m.data's bytes at `out` (m.data itself, writable), and adds the values that do
/// not decode to the same BF16 word to the device counter *inexact (a zero's sign counts too). A matrix with any must be kept as BF16.
void nemochonk_encode(const void* rows, std::int32_t first, std::int32_t count, const NemochonkCodedMatrix& m, std::uint8_t* out,
                      unsigned long long* inexact, cudaStream_t stream);

/// The BF16 matrix [k, n] a coded one stands for (the calls wider than kNemochonkCodedColumns multiply by it).
void nemochonk_decode(const NemochonkCodedMatrix& m, Tensor& out, cudaStream_t stream);

/// out BF16 [n, T] = m by x BF16 [k, T], 1 <= T <= 16: the bits ops::linear gives for the BF16 matrix on NemoChonk's
/// shapes with n >= 1536 (src/ops/linear/bf16/shapes/nemochonk_ladder.cuh, the wide decode tile). n a multiple of 16.
/// Graph capturable. Not on sm_70, whose ladder is another.
void nemochonk_coded_linear(const Tensor& x, const NemochonkCodedMatrix& m, Tensor& out, cudaStream_t stream);

/// out FP32 [n, T] = m by x BF16 [k, T], 1 <= T <= 16, k = 3072, Bf16c only: the bits of projection_fp32's head route.
void nemochonk_coded_head(const Tensor& x, const NemochonkCodedMatrix& m, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
