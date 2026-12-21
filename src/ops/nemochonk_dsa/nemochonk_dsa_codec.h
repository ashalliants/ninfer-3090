// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// The FP8 E4M3 coding of NemoChonk's DSA KV and indexer stores (include/ninfer/ops/nemochonk_dsa.h), shared by the
// kernels and, compiled as plain C++, by the host-only oracle test (tests/ops/nemochonk_dsa_reference_test.cpp),
// which checks it exhaustively against the brute-force oracle in tests/ops/nemochonk_dsa_ref.h. No CUDA headers.
//
// The coding is tools/nemochonk/reference.py's block_fake_quant: per block of values with largest magnitude amax
// (after max(amax, floor)), e = ceil(log2(amax / 448)) clamped to [-127, 127] (amax = 0 gives -127), s = 2^e, and
// each value is coded as e4m3fn(clamp(x / s, -448, 448)), round to nearest, ties to even.

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define NINFER_NC_HD __host__ __device__ __forceinline__
#else
#define NINFER_NC_HD inline
#endif

namespace ninfer::ops::nemochonk_dsa_codec {

inline constexpr float kE4m3Max         = 448.0f;
inline constexpr std::uint8_t kE4m3MaxCode = 0x7e; // +448; 0x7f is NaN in e4m3fn
inline constexpr float kIndexerAmaxFloor = 1e-10f; // the reference's clamp_min(1e-10) on an FP32 tensor

NINFER_NC_HD float bits_to_float(std::uint32_t bits) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

NINFER_NC_HD std::uint32_t float_to_bits(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
#endif
}

// ceil(log2(amax / 448)) clamped to [-127, 127]; amax <= 0 gives -127. amax must be finite. Exact: with
// amax = m * 2^ea (m in [0.5, 1)) and 448 = 0.875 * 2^9, amax / 448 <= 2^e holds first at e = ea - 9 when
// m <= 0.875 and at e = ea - 8 otherwise. frexp runs in FP64 so a subnormal amax is never flushed.
NINFER_NC_HD int block_exponent(float amax) {
    if (!(amax > 0.0f)) { return -127; }
    int ea         = 0;
    const double m = frexp(static_cast<double>(amax), &ea);
    int e          = ea - 9 + (m > 0.875 ? 1 : 0);
    e              = e < -127 ? -127 : e;
    return e > 127 ? 127 : e;
}

// 2^e as an FP32 (2^-127 is the subnormal 0x00400000).
NINFER_NC_HD float exponent_scale(int e) {
    return e >= -126 ? bits_to_float(static_cast<std::uint32_t>(e + 127) << 23) : bits_to_float(0x00400000u);
}

// The e4m3fn code of x / 2^e: clamp to +-448, round to nearest, ties to even. x finite. The division by the power
// of two is done exactly in FP64. A value that rounds to zero keeps its sign (code 0x80 for negative), as torch's
// conversion does.
NINFER_NC_HD std::uint8_t encode_e4m3(float x, int e) {
    const double v           = ldexp(static_cast<double>(x), -e);
    const std::uint8_t sign  = (float_to_bits(x) & 0x80000000u) != 0 ? 0x80 : 0x00;
    const double a           = fabs(v);
    if (a >= 448.0) { return static_cast<std::uint8_t>(sign | kE4m3MaxCode); }
    int ex = 0;
    (void)frexp(a, &ex);                    // a in [2^(ex-1), 2^ex); a = 0 gives ex = 0
    const int ue    = ex - 1 < -6 ? -6 : ex - 1; // e4m3 exponent, -6 for the subnormal range
    const double r  = rint(ldexp(a, 3 - ue)); // the value in units of the code's step 2^(ue-3): 0..16
    if (r == 0.0) { return sign; }
    // Codes are monotone in magnitude: code = (ue + 6) * 8 + r for r in [8, 16] (r = 16 carries into the next
    // exponent) and code = r in the subnormal range (ue = -6, r in [0, 16]).
    return static_cast<std::uint8_t>(sign | ((ue + 6) * 8 + static_cast<int>(r)));
}

// The value of an e4m3fn code (exact in FP32). 0x7f / 0xff (NaN) never occur in a store.
NINFER_NC_HD float decode_e4m3(std::uint8_t code) {
    const std::uint32_t sign = static_cast<std::uint32_t>(code & 0x80) << 24;
    const std::uint32_t e    = (code >> 3) & 0xf;
    const std::uint32_t m    = code & 0x7;
    if (e == 0) {
        const float mag = static_cast<float>(m) * 0.001953125f; // m * 2^-9
        return bits_to_float(float_to_bits(mag) | sign);
    }
    return bits_to_float(sign | ((e + 120) << 23) | (m << 20));
}

// A total order on FP32 scores as unsigned keys (larger score, larger key). -0 is folded into +0 so equal scores
// have equal keys. NaN is not expected (it would sort as the largest or smallest key depending on its sign bit).
NINFER_NC_HD std::uint32_t order_key(float score) {
    const std::uint32_t bits = score == 0.0f ? 0u : float_to_bits(score);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
}

} // namespace ninfer::ops::nemochonk_dsa_codec

#undef NINFER_NC_HD
