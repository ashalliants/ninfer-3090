#pragma once

// Device decoders of the GGML block formats and the Q8_1 activation cast, shared by the decode
// (MMVQ) and wide (MMQ) routes of the GGML linears.
//
// Adapted from Strata src/kernels/cuda/native_mmvq.cu and src/kernels/cuda/iq_kernels.cu (Strata
// commit 99f3dbd, MIT, Copyright (c) 2026 Niko1221 and the Strata contributors; notice in
// third_party/strata/LICENSE; iq_kernels.cu carries an attribution line only). Both transcribe
// llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,
// common.cuh}. native_mmvq.cu's notice follows verbatim.
//
// Modified for NInfer: each format is split into a decoder that turns one 32-value sub-block into
// eight words of four signed int8 values plus its FP32 scale(s), so the dp4a GEMV and the int8 MMA
// GEMM share one decode; the Q8_1 cast keeps its scale in FP32, multiplies by the reciprocal of
// the scale and rounds ties to even (ggml divides and rounds ties away), and carries no sum term;
// the affine K-quants (Q4_K, Q5_K), whose sub-blocks have an offset, take the sum of each group's
// codes from the routes instead (AffineSubBlock below).
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "core/weight.h"
#include "ops/common/canonical_ggml.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// The device copy of ggml's lookup tables (third_party/ggml/ggml-common-tables.h is the one table
// set; tests read the same header as host arrays). Static per translation unit.
#define NINFER_GGML_TABLE_BEGIN(type, name, size) static __device__ const type name[size] = {
#define NINFER_GGML_TABLE_END() };
#include "ggml-common-tables.h"

namespace ninfer::ops::ggml {

inline constexpr int kSubValues = 32;

// One decoded 32-value sub-block: v[w] packs values 4w..4w+3 as signed bytes (little endian).
// scale[0] multiplies values 0..15 and scale[1] values 16..31; they differ only for Q6_K and
// IQ2_XS.
struct SubBlock {
    int v[8];
    float scale[2];
};

// Tables a format needs in registers or shared memory. kv holds ggml's IQ4_NL codebook as four
// words for the byte-permute lookup; iq3s points at a shared-memory copy of iq3s_grid.
struct Tables {
    std::uint32_t kv[4];
    const std::uint32_t* iq3s;
};

__device__ __forceinline__ std::uint32_t load_u16(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint16_t*>(p);
}

// Four bytes from a two-byte aligned address (ggml's get_int_b2).
__device__ __forceinline__ int load_i32_b2(const std::uint8_t* p) {
    return static_cast<int>(load_u16(p) | (load_u16(p + 2) << 16));
}

__device__ __forceinline__ int load_i32_b4(const std::uint8_t* p) {
    return *reinterpret_cast<const int*>(p);
}

__device__ __forceinline__ float load_half(const std::uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// ggml's get_int_from_table_16: eight 4-bit codes -> two words of codebook bytes (low nibbles in
// .x, high nibbles in .y).
__device__ __forceinline__ int2 iq4_lookup(int q4, const std::uint32_t (&table)[4]) {
    std::uint32_t tmp[2];
    const std::uint32_t select = 0x32103210U | ((static_cast<std::uint32_t>(q4) & 0x88888888U) >> 1);
#pragma unroll
    for (std::uint32_t i = 0; i < 2; ++i) {
        const std::uint32_t shift = 16 * i;
        const std::uint32_t low   = __byte_perm(table[0], table[1], static_cast<std::uint32_t>(q4) >> shift);
        const std::uint32_t high  = __byte_perm(table[2], table[3], static_cast<std::uint32_t>(q4) >> shift);
        tmp[i]                    = __byte_perm(low, high, select >> shift);
    }
    return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420)),
                     static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531)));
}

template <QType F>
struct Format;

// Q8_0: {fp16 d; int8 qs[32]}.
template <>
struct Format<QType::GGML_Q8_0> {
    static constexpr int kBlockValues = 32, kBlockBytes = 34;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables&, SubBlock& out) {
        const std::uint8_t* b = row + s * kBlockBytes;
        out.scale[0] = out.scale[1] = load_half(b);
#if defined(NINFER_SM70)
        // Volta: the 32 values in eight aligned 4-byte loads (and a ninth when they sit at 2 mod 4, as in every
        // other 34-byte block) and a funnel shift, instead of sixteen 2-byte loads: the same bytes, so the same
        // values. The ninth word ends 2 bytes past the values, inside the next block's scale, or for a row's last
        // block inside the 4-byte word that holds its final bytes.
        const auto qs        = reinterpret_cast<std::uintptr_t>(b + 2);
        const auto* w        = reinterpret_cast<const std::uint32_t*>(qs & ~std::uintptr_t{3});
        const unsigned shift = static_cast<unsigned>(qs & 2U) * 8U;
        std::uint32_t words[9];
#pragma unroll
        for (int i = 0; i < 8; ++i) words[i] = w[i];
        words[8] = shift != 0U ? w[8] : 0U;
#pragma unroll
        for (int i = 0; i < 8; ++i) out.v[i] = static_cast<int>(__funnelshift_r(words[i], words[i + 1], shift));
#else
#pragma unroll
        for (int w = 0; w < 8; ++w) out.v[w] = load_i32_b2(b + 2 + 4 * w);
#endif
    }
};

// IQ4_NL: {fp16 d; u8 qs[16]}; value j = kvalues[qs[j] & 15], value j + 16 = kvalues[qs[j] >> 4].
template <>
struct Format<QType::GGML_IQ4_NL> {
    static constexpr int kBlockValues = 32, kBlockBytes = 18;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables& t, SubBlock& out) {
        const std::uint8_t* b = row + s * kBlockBytes;
        out.scale[0] = out.scale[1] = load_half(b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = iq4_lookup(load_i32_b2(b + 2 + 4 * j), t.kv);
            out.v[j]     = v.x;
            out.v[4 + j] = v.y;
        }
    }
};

// IQ4_XS: {fp16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]} per 256 values. Sub-block ib has
// scale d * (ls - 32) with the 6-bit ls split across scales_l and scales_h.
template <>
struct Format<QType::GGML_IQ4_XS> {
    static constexpr int kBlockValues = 256, kBlockBytes = 136;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables& t, SubBlock& out) {
        const std::uint8_t* b = row + (s >> 3) * kBlockBytes;
        const int ib          = s & 7;
#if defined(NINFER_SM70)
        // The block's 8-byte header (d, scales_h, scales_l) in one load: Volta's load queue
        // throttled on the three small loads a sub-block issued. Same bytes.
        const uint2 header    = *reinterpret_cast<const uint2*>(b);
        const std::uint32_t h = header.x >> 16;
        const int ls          = ((header.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0x0F) |
                       (static_cast<int>((h >> (2 * ib)) & 3) << 4);
        out.scale[0] = out.scale[1] =
            __half2float(__ushort_as_half(static_cast<unsigned short>(header.x & 0xFFFFU))) *
            static_cast<float>(ls - 32);
#else
        const std::uint32_t h = load_u16(b + 2);
        const int ls          = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) |
                       (static_cast<int>((h >> (2 * ib)) & 3) << 4);
        out.scale[0] = out.scale[1] = load_half(b) * static_cast<float>(ls - 32);
#endif
        // Blocks are 136 bytes, so the codes of an 8-byte aligned row are 8-byte aligned.
        const auto* qs = reinterpret_cast<const uint2*>(b + 8 + 16 * ib);
        const uint2 q01 = qs[0];
        const uint2 q23 = qs[1];
        const int words[4] = {static_cast<int>(q01.x), static_cast<int>(q01.y),
                              static_cast<int>(q23.x), static_cast<int>(q23.y)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = iq4_lookup(words[j], t.kv);
            out.v[j]     = v.x;
            out.v[4 + j] = v.y;
        }
    }
};

// Q2_0: {fp16 d; u8 qs[16]} per 64 values; code j = (qs[j / 4] >> 2 (j % 4)) & 3, value (code - 1) d.
// The byte permute maps codes {0,1,2,3} to {-1,0,1,2} (vec_dot_q2_0_q8_1).
template <>
struct Format<QType::GGML_Q2_0> {
    static constexpr int kBlockValues = 64, kBlockBytes = 18;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables&, SubBlock& out) {
        const std::uint8_t* b = row + (s >> 1) * kBlockBytes;
        out.scale[0] = out.scale[1] = load_half(b);
        const std::uint8_t* qs      = b + 2 + 8 * (s & 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t q  = load_u16(qs + 2 * j);
            const std::uint32_t qe = __byte_perm(0x020100FFU, 0x020100FFU, q >> 0);
            const std::uint32_t qo = __byte_perm(0x020100FFU, 0x020100FFU, q >> 2);
            out.v[2 * j]     = static_cast<int>(__byte_perm(qe, qo, 0x5140));
            out.v[2 * j + 1] = static_cast<int>(__byte_perm(qe, qo, 0x7362));
        }
    }
};

// IQ3_S: {fp16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]} per 256 values. Sub-block ib
// reads qs[8 ib..], qh[ib], signs[4 ib..] and scale nibble ib; its scale is d (1 + 2 nibble).
template <>
struct Format<QType::GGML_IQ3_S> {
    static constexpr int kBlockValues = 256, kBlockBytes = 110;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables& t, SubBlock& out) {
        const std::uint8_t* b = row + (s >> 3) * kBlockBytes;
        const int ib          = s & 7;
        const int nibble      = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F;
        out.scale[0] = out.scale[1] = load_half(b) * static_cast<float>(1 + 2 * nibble);
        const int qs_packed[2] = {load_i32_b2(b + 2 + 8 * ib), load_i32_b2(b + 6 + 8 * ib)};
        const auto* qs         = reinterpret_cast<const std::uint8_t*>(qs_packed);
        const int qh           = b[66 + ib];
        const int signs_packed = load_i32_b2(b + 74 + 4 * ib);
        const auto* signs      = reinterpret_cast<const std::uint8_t*>(&signs_packed);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int g1 = static_cast<int>(t.iq3s[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)]);
            const int g2 = static_cast<int>(t.iq3s[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)]);
            const int sg = signs[l];
            const int m1 = static_cast<int>(__vcmpne4(((sg & 0x03) << 7) | ((sg & 0x0C) << 21), 0));
            const int m2 = static_cast<int>(__vcmpne4(((sg & 0x30) << 3) | ((sg & 0xC0) << 17), 0));
            out.v[2 * l]     = static_cast<int>(__vsub4(g1 ^ m1, m1));
            out.v[2 * l + 1] = static_cast<int>(__vsub4(g2 ^ m2, m2));
        }
    }
};

// ksigns_iq2xs[v & 127] in each byte of a word: the 7-bit selector with bit 7 set to its parity
// (ggml's unpack_ksigns). Bit 7 of the given byte may hold another selector's bit: the parity of all
// eight bits, xored into bit 7, cancels it. Bit j of a byte negates value j of its eight. The one
// copy of the GGML linears and offloaded_sparse_moe's expert decoders (expert_decode.cuh).
__device__ __forceinline__ std::uint32_t ksigns_word(std::uint32_t v) {
    v &= 0xFFU;
    const std::uint32_t p = __popc(v) & 1U;
    const std::uint32_t s = v ^ (p << 7);
    return s * 0x01010101U;
}

// Eight grid magnitudes (two words of four bytes) with the signs of `signs` applied.
__device__ __forceinline__ void signed_grid(std::uint32_t g0, std::uint32_t g1, std::uint32_t signs,
                                            int& v0, int& v1) {
    const int m0 = static_cast<int>(__vcmpne4(signs & 0x08040201U, 0));
    const int m1 = static_cast<int>(__vcmpne4(signs & 0x80402010U, 0));
    v0           = static_cast<int>(__vsub4(static_cast<int>(g0) ^ m0, m0));
    v1           = static_cast<int>(__vsub4(static_cast<int>(g1) ^ m1, m1));
}

// IQ2_XS: {fp16 d; u16 qs[32]; u8 scales[8]} per 256 values. Code qs[4 ib + l] holds a 9-bit
// iq2xs_grid index and a 7-bit sign selector for values 8 l..8 l + 7 of sub-block ib; values 0..15
// have scale d (0.5 + (scales[ib] & 15)) / 4 and values 16..31 d (0.5 + (scales[ib] >> 4)) / 4,
// formed as ggml's dequantize_row_iq2_xs forms db. No GGML linear instance takes it yet (no
// registered problem is IQ2_XS); the grid is read from global memory.
template <>
struct Format<QType::GGML_IQ2_XS> {
    static constexpr int kBlockValues = 256, kBlockBytes = 74;
    static constexpr bool kSplitScale = true;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables&, SubBlock& out) {
        const std::uint8_t* b = row + (s >> 3) * kBlockBytes;
        const int ib          = s & 7;
        const float d         = load_half(b);
        const int sc          = b[66 + ib];
        out.scale[0]          = d * (0.5F + static_cast<float>(sc & 0x0F)) * 0.25F;
        out.scale[1]          = d * (0.5F + static_cast<float>(sc >> 4)) * 0.25F;
        const std::uint32_t codes[2] = {static_cast<std::uint32_t>(load_i32_b2(b + 2 + 8 * ib)),
                                        static_cast<std::uint32_t>(load_i32_b2(b + 6 + 8 * ib))};
        const auto* grid_table = reinterpret_cast<const uint2*>(ggml_tables::iq2xs_grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t code = (codes[l >> 1] >> (16 * (l & 1))) & 0xFFFFU;
            const uint2 grid         = grid_table[code & 511U];
            signed_grid(grid.x, grid.y, ksigns_word(code >> 9), out.v[2 * l], out.v[2 * l + 1]);
        }
    }
};

// IQ3_XXS: {fp16 d; u8 qs[64]; u32 scales_and_signs[8]} per 256 values. Sub-block ib reads
// qs[8 ib..8 ib + 7] (one iq3xxs_grid index per four values) and word ib: four 7-bit sign selectors
// (one per eight values) and a 4-bit scale ls in bits 28..31; its scale is d (0.5 + ls) / 2, formed
// as ggml's dequantize_row_iq3_xxs forms db. No GGML linear instance takes it yet (no registered
// problem is IQ3_XXS); the grid is read from global memory.
template <>
struct Format<QType::GGML_IQ3_XXS> {
    static constexpr int kBlockValues = 256, kBlockBytes = 98;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables&, SubBlock& out) {
        const std::uint8_t* b     = row + (s >> 3) * kBlockBytes;
        const int ib              = s & 7;
        const std::uint32_t aux32 = static_cast<std::uint32_t>(load_i32_b2(b + 66 + 4 * ib));
        const float db            = load_half(b) * (0.5F + static_cast<float>(aux32 >> 28)) * 0.5F;
        out.scale[0] = out.scale[1] = db;
        const std::uint8_t* qs = b + 2 + 8 * ib;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            signed_grid(ggml_tables::iq3xxs_grid[qs[2 * l + 0]],
                        ggml_tables::iq3xxs_grid[qs[2 * l + 1]], ksigns_word(aux32 >> (7 * l)),
                        out.v[2 * l], out.v[2 * l + 1]);
        }
    }
};

#if defined(NINFER_SM70)
// Volta: a Q6_K sub-block's eight code words from ql and qh (both at the block's address mod 4, 0 or 2) in nine
// aligned 4-byte loads each and a funnel shift, instead of sixteen 2-byte loads; the ninth word stays inside the
// block either way (it ends at most at b + 132 or b + 196). Signed: codes less 32 by bits (x ^ 0x20 is x - 32 when
// bit 5 is set, else x + 32, and the high bits 0xC0 make that x - 32 in two's complement), the bytes __vsubss4
// gives, which sm_70 emulates. Unsigned: the codes 0..63 themselves.
template <bool Signed>
__device__ __forceinline__ void q6_k_words(const std::uint8_t* ql, const std::uint8_t* qh, int low_shift, int high_shift,
                                           int (&v)[8]) {
    const auto ql_addr   = reinterpret_cast<std::uintptr_t>(ql);
    const auto* lw       = reinterpret_cast<const std::uint32_t*>(ql_addr & ~std::uintptr_t{3});
    const auto* hw       = reinterpret_cast<const std::uint32_t*>(reinterpret_cast<std::uintptr_t>(qh) & ~std::uintptr_t{3});
    const unsigned shift = static_cast<unsigned>(ql_addr & 2U) * 8U;
    std::uint32_t lo[9], hi[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        lo[i] = lw[i];
        hi[i] = hw[i];
    }
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const std::uint32_t l = (__funnelshift_r(lo[w], lo[w + 1], shift) >> low_shift) & 0x0F0F0F0FU;
        const std::uint32_t h = ((__funnelshift_r(hi[w], hi[w + 1], shift) >> high_shift) & 0x03030303U) << 4;
        const std::uint32_t x = l | h;
        v[w] = static_cast<int>(Signed ? (x ^ 0x20202020U) | ((~x & 0x20202020U) * 6U) : x);
    }
}
#endif

// Q6_K: {u8 ql[128]; u8 qh[64]; int8 scales[16]; fp16 d} per 256 values. Sub-block ib = 4 h + qd
// reads ql[64 h + 32 (qd & 1) + l] (nibble qd >> 1) and qh[32 h + l] (bits 2 qd), values q - 32;
// values 16 g .. 16 g + 15 of the block use scales[g].
template <>
struct Format<QType::GGML_Q6_K> {
    static constexpr int kBlockValues = 256, kBlockBytes = 210;
    static constexpr bool kSplitScale = true;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables&, SubBlock& out) {
        const std::uint8_t* b  = row + (s >> 3) * kBlockBytes;
        const int ib           = s & 7;
        const int h            = ib >> 2;
        const int qd           = ib & 3;
        const std::uint8_t* ql = b + 64 * h + 32 * (qd & 1);
        const std::uint8_t* qh = b + 128 + 32 * h;
        const float d          = load_half(b + 208);
        const std::uint32_t sc = load_u16(b + 192 + 2 * ib);
        out.scale[0]           = d * static_cast<float>(static_cast<std::int8_t>(sc & 0xFFU));
        out.scale[1]           = d * static_cast<float>(static_cast<std::int8_t>(sc >> 8));
        const int low_shift    = 4 * (qd >> 1);
        const int high_shift   = 2 * qd;
#if defined(NINFER_SM70)
        q6_k_words<true>(ql, qh, low_shift, high_shift, out.v);
#else
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int vl = (load_i32_b2(ql + 4 * w) >> low_shift) & 0x0F0F0F0F;
            const int vh = ((load_i32_b2(qh + 4 * w) >> high_shift) & 0x03030303) << 4;
            out.v[w]     = static_cast<int>(__vsubss4(vl | vh, 0x20202020));
        }
#endif
    }
};

// The affine K-quants: value l of a sub-block is scale[0] * v_l - offset (v unsigned, at most 31),
// so its dot product with Q8_1 codes a (scale xd) is xd * (scale[0] * sum(v a) - offset * sum(a)).
// The routes add -offset * xm with xm = xd * float(sum(a)) after the scale term; the other formats
// decode to a plain SubBlock and their instances are unchanged.
struct AffineSubBlock : SubBlock {
    float offset;
};

template <QType F>
inline constexpr bool kAffine = F == QType::GGML_Q4_K || F == QType::GGML_Q5_K;

template <QType F>
using SubBlockOf = std::conditional_t<kAffine<F>, AffineSubBlock, SubBlock>;

// The scale d * sc and offset dmin * m of sub-block ib of a Q4_K/Q5_K block (ggml's d1 and m1):
// get_scale_min_k4 over the 12 scale bytes at b + 4, without a branch on ib.
__device__ __forceinline__ void k_quant_scales(const std::uint8_t* b, int ib, AffineSubBlock& out) {
    const int i   = ib & 3;
    const int a0  = b[4 + i];
    const int a1  = b[8 + i];
    const int a2  = b[12 + i];
    const int sc  = ib < 4 ? (a0 & 63) : ((a2 & 0x0F) | ((a0 >> 6) << 4));
    const int m   = ib < 4 ? (a1 & 63) : ((a2 >> 4) | ((a1 >> 6) << 4));
    out.scale[0]  = out.scale[1] = load_half(b) * static_cast<float>(sc);
    out.offset    = load_half(b + 2) * static_cast<float>(m);
}

// Q4_K: {fp16 d; fp16 dmin; u8 scales[12]; u8 qs[128]} per 256 values. Sub-block ib takes the low
// (even ib) or high (odd ib) nibbles of qs[32 (ib / 2)..+31]. Rows are 16-byte aligned
// (ggml_dispatch.cpp) and blocks 144 bytes, so the codes are 16-byte aligned.
template <>
struct Format<QType::GGML_Q4_K> {
    static constexpr int kBlockValues = 256, kBlockBytes = 144;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables&, AffineSubBlock& out) {
        const std::uint8_t* b = row + (s >> 3) * kBlockBytes;
        const int ib          = s & 7;
        k_quant_scales(b, ib, out);
        const auto* qs     = reinterpret_cast<const uint4*>(b + 16 + 32 * (ib >> 1));
        const uint4 q0     = qs[0];
        const uint4 q1     = qs[1];
        const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const int shift    = 4 * (ib & 1);
#pragma unroll
        for (int w = 0; w < 8; ++w) out.v[w] = static_cast<int>((words[w] >> shift) & 0x0F0F0F0FU);
    }
};

// Q5_K: {fp16 d; fp16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]} per 256 values: Q4_K's nibble
// plus 16 times bit ib of qh[l]. 176-byte blocks keep qh and qs 16-byte aligned in an aligned row.
template <>
struct Format<QType::GGML_Q5_K> {
    static constexpr int kBlockValues = 256, kBlockBytes = 176;
    static constexpr bool kSplitScale = false;
    __device__ static void decode(const std::uint8_t* row, int s, const Tables&, AffineSubBlock& out) {
        const std::uint8_t* b = row + (s >> 3) * kBlockBytes;
        const int ib          = s & 7;
        k_quant_scales(b, ib, out);
        const auto* qh     = reinterpret_cast<const uint4*>(b + 16);
        const auto* qs     = reinterpret_cast<const uint4*>(b + 48 + 32 * (ib >> 1));
        const uint4 h0 = qh[0], h1 = qh[1], q0 = qs[0], q1 = qs[1];
        const std::uint32_t high[8]  = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const int shift = 4 * (ib & 1);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            out.v[w] = static_cast<int>(((words[w] >> shift) & 0x0F0F0F0FU) | (((high[w] >> ib) & 0x01010101U) << 4));
        }
    }
};

template <QType F>
inline constexpr bool kNeedsIq3sGrid = F == QType::GGML_IQ3_S;

template <QType F>
inline constexpr bool kNeedsIq4Codebook = F == QType::GGML_IQ4_NL || F == QType::GGML_IQ4_XS;

// Fills `tables` for format F. A format that reads the IQ3_S grid copies it into `grid_smem`
// (512 words) with the whole block; the caller synchronizes before the first decode.
template <QType F>
__device__ __forceinline__ void load_tables(Tables& tables, std::uint32_t* grid_smem) {
    if constexpr (kNeedsIq4Codebook<F>) {
        const auto* kv = reinterpret_cast<const std::uint8_t*>(ggml_tables::kvalues_iq4nl);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            tables.kv[i] = static_cast<std::uint32_t>(kv[4 * i]) |
                           (static_cast<std::uint32_t>(kv[4 * i + 1]) << 8) |
                           (static_cast<std::uint32_t>(kv[4 * i + 2]) << 16) |
                           (static_cast<std::uint32_t>(kv[4 * i + 3]) << 24);
        }
    }
    if constexpr (kNeedsIq3sGrid<F>) {
        for (int i = static_cast<int>(threadIdx.x); i < 512; i += static_cast<int>(blockDim.x)) {
            grid_smem[i] = ggml_tables::iq3s_grid[i];
        }
        tables.iq3s = grid_smem;
    } else {
        tables.iq3s = nullptr;
    }
}

// The Q8_1 activation cast of one 32-value group (linear.h), the only implementation both routes
// use. It is the canonical A8 cast (ops/common/canonical_ggml.h, shared with offloaded_sparse_moe's
// CPU and GPU routes): a = max|x|, d = a / 127, q = rint(x * (127 / a)) with ties to even, saturated
// to [-127, 127], q = 0 when a = 0 (tiny a is pre-scaled by a power of two so 127 / a stays finite).
// `x` is 16-byte aligned; q lands in `words` (values 4w..4w+3 in word w) and d is returned.
__device__ __forceinline__ float quantize_q8_1_group(const __nv_bfloat16* x, int (&words)[8]) {
    std::uint32_t bits[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 raw  = *reinterpret_cast<const uint4*>(x + 8 * i);
        bits[4 * i + 0]  = raw.x;
        bits[4 * i + 1]  = raw.y;
        bits[4 * i + 2]  = raw.z;
        bits[4 * i + 3]  = raw.w;
    }
    float value[32];
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        value[2 * i]     = __uint_as_float(bits[i] << 16);
        value[2 * i + 1] = __uint_as_float(bits[i] & 0xFFFF0000U);
        amax             = canon::a8_amax_step(canon::a8_amax_step(amax, value[2 * i]), value[2 * i + 1]);
    }
    const float prescale = canon::a8_prescale(amax);
    const float inverse  = canon::a8_inverse(amax);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        std::uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = canon::a8_code(value[4 * w + j], prescale, inverse);
            word |= (static_cast<std::uint32_t>(q) & 0xFFU) << (8 * j);
        }
        words[w] = static_cast<int>(word);
    }
    return canon::a8_scale(amax);
}

// quantize_q8_1_group split over Lanes adjacent lanes (an aligned group of a warp): the lane at
// position p of the group holds values 32 / Lanes * p onward and gets their code words; every lane
// gets d. amax is the group's maximum of the lanes' a8_amax_step runs (a maximum of non-NaN values,
// so its bits do not depend on the order), and each code is the same a8_code of the same operands,
// so the result is the per-thread form's. The per-thread form unrolls all 32 values (~700
// instructions), which matters to a decode GEMV that runs with cold instruction caches
// (ggml_mmvq.cuh). Every lane of the warp must call it.
template <int Lanes>
__device__ __forceinline__ float quantize_q8_1_part(const float (&value)[32 / Lanes], int (&words)[8 / Lanes]) {
    static_assert(Lanes == 1 || Lanes == 2 || Lanes == 4 || Lanes == 8);
    float amax = 0.0F;
#pragma unroll
    for (int j = 0; j < 32 / Lanes; ++j) amax = canon::a8_amax_step(amax, value[j]);
#pragma unroll
    for (int offset = Lanes / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
        amax              = other > amax ? other : amax;
    }
    const float prescale = canon::a8_prescale(amax);
    const float inverse  = canon::a8_inverse(amax);
#pragma unroll
    for (int w = 0; w < 8 / Lanes; ++w) {
        std::uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = canon::a8_code(value[4 * w + j], prescale, inverse);
            word |= (static_cast<std::uint32_t>(q) & 0xFFU) << (8 * j);
        }
        words[w] = static_cast<int>(word);
    }
    return canon::a8_scale(amax);
}

} // namespace ninfer::ops::ggml
