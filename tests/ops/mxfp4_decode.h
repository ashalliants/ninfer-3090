#pragma once

// Exact host decoder for `mxfp4` (docs/maintainer/tensor-formats.md Section 3.7) and its
// `mxfp4_up_down_record_v1` expert banks (storage-layouts.md Section 8), the oracle MXFP4 Ops are
// qualified against.
//
// Element 2j of a row is the low nibble of code byte j and 2j + 1 the high nibble; each group of 32
// elements has one E8M0 scale byte s, worth 2^(s - 127). W = e2m1(code) * 2^(s - 127) is one FP32
// product, exact for every admitted scale (0..252); larger scale bytes are rejected.

#include "core/weight.h"
#include "core/weight_view.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::test::mxfp4 {

// E2M1 by code: sign in bit 3, magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
[[nodiscard]] inline float e2m1(std::uint8_t code) {
    static constexpr float kMagnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float magnitude = kMagnitude[code & 0x7];
    return (code & 0x8) ? -magnitude : magnitude;
}

// 2^(s - 127), exact in FP32 (2^-127 is subnormal). Throws above kMxfp4MaxScaleWord.
[[nodiscard]] inline float e8m0(std::uint8_t scale) {
    if (scale > kMxfp4MaxScaleWord) {
        throw std::invalid_argument("MXFP4 scale word above 252 (FP32 overflow or NaN)");
    }
    return std::ldexp(1.0f, static_cast<int>(scale) - 127);
}

// Values of a [rows, k] MXFP4 matrix from its code rows (k / 2 bytes each) and scale rows (k / 32
// bytes each), in C order.
inline void decode_matrix(std::span<const std::byte> codes, std::span<const std::byte> scales,
                          std::uint64_t rows, std::uint64_t k, std::span<float> out) {
    if (k % kMxfp4GroupSize || codes.size() != rows * k / 2 ||
        scales.size() != rows * k / kMxfp4GroupSize || out.size() != rows * k) {
        throw std::invalid_argument("MXFP4 matrix sizes differ from [rows, k]");
    }
    for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t g = 0; g < k / kMxfp4GroupSize; ++g) {
            const float scale = e8m0(std::to_integer<std::uint8_t>(scales[r * (k / kMxfp4GroupSize) + g]));
            for (std::uint64_t j = 0; j < kMxfp4GroupSize / 2; ++j) {
                const auto element = g * kMxfp4GroupSize + 2 * j;
                const auto byte     = std::to_integer<std::uint8_t>(codes[r * (k / 2) + element / 2]);
                out[r * k + element]     = e2m1(byte & 0xF) * scale;
                out[r * k + element + 1] = e2m1(byte >> 4) * scale;
            }
        }
    }
}

// Every value of one expert's up ([intermediate, hidden]) or down ([hidden, intermediate]) matrix in
// a complete Mxfp4UpDownRecord payload. Checks that the gap after each of the part's two planes is
// zero, as storage-layouts.md Section 8 requires of a reader.
[[nodiscard]] inline std::vector<float> decode_record_part(const WeightGeometry& geometry,
                                                           std::span<const std::byte> payload,
                                                           std::uint64_t expert, ExpertPart part) {
    if (payload.size() != geometry.bytes) {
        throw std::invalid_argument("MXFP4 record payload size differs from its geometry");
    }
    const auto p           = mxfp4_record_part(geometry, expert, part);
    const auto code_bytes  = p.rows * p.code_row_bytes;
    const auto scale_bytes = p.rows * p.scale_row_bytes;
    const auto base        = expert * geometry.record_stride;
    const bool is_down     = part == ExpertPart::Down;
    const auto code_end    = base + (is_down ? geometry.record_down_scale_offset
                                             : geometry.record_up_scale_offset);
    const auto scale_end   = is_down ? base + geometry.record_stride
                                     : base + geometry.record_down_offset;
    const auto zero        = [&](std::uint64_t begin, std::uint64_t end) {
        for (auto i = begin; i < end; ++i) {
            if (payload[i] != std::byte{0}) {
                throw std::invalid_argument("mxfp4_up_down_record_v1 gap is not zero");
            }
        }
    };
    zero(p.code_offset + code_bytes, code_end);
    zero(p.scale_offset + scale_bytes, scale_end);
    std::vector<float> out(p.rows * p.k);
    decode_matrix(payload.subspan(p.code_offset, code_bytes),
                  payload.subspan(p.scale_offset, scale_bytes), p.rows, p.k, out);
    return out;
}

} // namespace ninfer::test::mxfp4
