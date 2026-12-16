#pragma once

// Device decoders of the GGML expert formats for offloaded_sparse_moe's narrow and wide routes: one
// 32-value sub-block into eight words of four signed int8 weights, its two integer half multipliers
// and its FP32 scale (canonical_ggml.h step 2), the same integers the host decoder
// (cpu/expert_cpu.cpp) produces. Each format names the table its decode reads (Table, from table()
// once per kernel): a grid in global memory, or the IQ4_NL codebook in registers.
//
// Adapted from Strata src/kernels/cuda/iq_kernels.cu (Strata commit 99f3dbd, MIT, Copyright (c)
// 2026 Niko1221 and the Strata contributors; notice in third_party/strata/LICENSE; that file
// carries an attribution line only), which transcribes llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
// ggml/src/ggml-cuda/vecdotq.cuh (MIT, Copyright (c) 2023-2026 The ggml authors; full notice in
// src/ops/linear/ggml/ggml_blocks.cuh and third_party/ggml/LICENSE).
//
// Modified for NInfer: Strata's decode-once `Split<>::load` of IQ2_XXS, IQ2_S and IQ1_M, with
// ggml's integer scale steps (sumi * ls / 8, (sumi0 ls0 + sumi1 ls1 + ...) / 4) replaced by exact
// half multipliers 2 ls + 1 and the factor 1/8 folded into the FP32 scale, and IQ1_M's float delta
// replaced by integer weights 8 grid +- 1. Q2_0, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS and IQ4_NL reuse the
// GGML linears' decoders for their values, with the exact multipliers and scale formed here (IQ4_XS's
// multiplier ls - 32 is signed).

#include "ops/linear/ggml/ggml_blocks.cuh"

#include <cstdint>

namespace ninfer::ops::offloaded_moe::device {

struct Sub {
    int v[8]; // values 4w..4w+3 as signed bytes
    int m0, m1;
    float c;
    float o; // the offset of an affine format (Q4_K, Q5_K): W = c m w - o; set by those decoders only
};

// Q4_K and Q5_K sub-blocks carry an offset (canonical_ggml.h step 4b): their consumers add it after the scale term.
template <QType F>
inline constexpr bool kAffineExpert = F == QType::GGML_Q4_K || F == QType::GGML_Q5_K;

__device__ __forceinline__ float half_scale(const std::uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

#if defined(NINFER_SM70)
// Four grid magnitudes g (bytes in 1..127) with sign bits `nibble` (bit j: byte j) applied. The
// multiply spreads bit j to bit 8 j (the shifted copies are 7 bits apart, so a 4-bit nibble's never
// overlap or carry), and -g of a byte is ~g + 1, which cannot carry because ~g is at most 0xFE.
// The same bytes as the __vcmpne4 / __vsub4 form, which Volta emulates in about ten operations
// per word against seven here.
__device__ __forceinline__ int apply_signs4(std::uint32_t g, std::uint32_t nibble) {
    const std::uint32_t lsb = (nibble * 0x00204081U) & 0x01010101U;
    return static_cast<int>((g ^ (lsb * 0xFFU)) + lsb);
}
#endif

template <QType F>
struct ExpertFormat;

// IQ2_XXS: 66 bytes per 256 values.
template <>
struct ExpertFormat<QType::GGML_IQ2_XXS> {
    using Table = const uint2*;
    __device__ static Table table() { return reinterpret_cast<const uint2*>(ggml_tables::iq2xxs_grid); }
    __device__ static Sub decode(const std::uint8_t* row, int s, Table grid_table) {
        const std::uint8_t* b     = row + (s >> 3) * 66;
        const int ib              = s & 7;
        const int q2              = ggml::load_i32_b2(b + 2 + 8 * ib);
        const std::uint32_t aux32 = static_cast<std::uint32_t>(ggml::load_i32_b2(b + 6 + 8 * ib));
        Sub out;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const auto index = static_cast<std::uint32_t>(q2 >> (8 * l)) & 0xFFU;
            const uint2 grid = grid_table[index];
            // ggml::signed_grid's arithmetic written out: calling it compiles these kernels with
            // commuted LOP3 operands, so their SASS would no longer match the shipped build's.
#if defined(NINFER_SM70)
            const std::uint32_t v  = (aux32 >> (7 * l)) & 0x7FU;
            const std::uint32_t sb = v ^ ((__popc(v) & 1U) << 7); // ksigns_word's byte
            out.v[2 * l]           = apply_signs4(grid.x, sb & 0xFU);
            out.v[2 * l + 1]       = apply_signs4(grid.y, sb >> 4);
#else
            const std::uint32_t signs = ggml::ksigns_word(aux32 >> (7 * l));
            const int s0 = static_cast<int>(__vcmpne4(signs & 0x08040201U, 0));
            const int s1 = static_cast<int>(__vcmpne4(signs & 0x80402010U, 0));
            out.v[2 * l]     = static_cast<int>(__vsub4(static_cast<int>(grid.x) ^ s0, s0));
            out.v[2 * l + 1] = static_cast<int>(__vsub4(static_cast<int>(grid.y) ^ s1, s1));
#endif
        }
        out.m0 = out.m1 = 2 * static_cast<int>(aux32 >> 28) + 1;
        out.c           = __fmul_rn(half_scale(b), 0.125F);
        return out;
    }
};

// IQ2_S: 82 bytes per 256 values.
template <>
struct ExpertFormat<QType::GGML_IQ2_S> {
    using Table = const uint2*;
    __device__ static Table table() { return reinterpret_cast<const uint2*>(ggml_tables::iq2s_grid); }
    __device__ static Sub decode(const std::uint8_t* row, int s, Table grid_table) {
        const std::uint8_t* b = row + (s >> 3) * 82;
        const int ib          = s & 7;
        const int qs_packed   = ggml::load_i32_b2(b + 2 + 4 * ib);
        const int signs_packed = ggml::load_i32_b2(b + 34 + 4 * ib);
        const int qh          = b[66 + ib];
        const int scale       = b[74 + ib];
        Sub out;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int index = ((qs_packed >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
            const uint2 grid = grid_table[index];
#if defined(NINFER_SM70)
            const auto signs = static_cast<std::uint32_t>(signs_packed) >> (8 * l);
            out.v[2 * l]     = apply_signs4(grid.x, signs & 0xFU);
            out.v[2 * l + 1] = apply_signs4(grid.y, (signs >> 4) & 0xFU);
#else
            const int sb     = (signs_packed >> (8 * l)) & 0xFF;
            const int s0 = static_cast<int>(__vcmpne4(((sb & 0x03) << 7) | ((sb & 0x0C) << 21), 0));
            const int s1 = static_cast<int>(__vcmpne4(((sb & 0x30) << 3) | ((sb & 0xC0) << 17), 0));
            out.v[2 * l]     = static_cast<int>(__vsub4(static_cast<int>(grid.x) ^ s0, s0));
            out.v[2 * l + 1] = static_cast<int>(__vsub4(static_cast<int>(grid.y) ^ s1, s1));
#endif
        }
        out.m0 = 2 * (scale & 0xF) + 1;
        out.m1 = 2 * (scale >> 4) + 1;
        out.c  = __fmul_rn(half_scale(b), 0.125F);
        return out;
    }
};

// IQ1_M: 56 bytes per 256 values; weights 8 grid +- 1.
template <>
struct ExpertFormat<QType::GGML_IQ1_M> {
    using Table = const uint2*;
    __device__ static Table table() { return reinterpret_cast<const uint2*>(ggml_tables::iq1s_grid); }
    __device__ static Sub decode(const std::uint8_t* row, int s, Table grid_table) {
        const std::uint8_t* b = row + (s >> 3) * 56;
        const int ib          = s & 7;
        const int qs_packed   = ggml::load_i32_b2(b + 4 * ib);
        const std::uint32_t qh = ggml::load_u16(b + 32 + 2 * ib);
        Sub out;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t qhl = qh >> (4 * l); // l = 0, 1: first qh byte; 2, 3: second
            const int index  = ((qs_packed >> (8 * l)) & 0xFF) | static_cast<int>((qhl & 7U) << 8);
            const uint2 grid = grid_table[index];
            const std::uint32_t delta = (qhl & 0x08U) != 0 ? 0xFFFFFFFFU : 0x01010101U;
            out.v[2 * l]     = static_cast<int>(__vadd4((grid.x & 0x1F1F1F1FU) << 3, delta));
            out.v[2 * l + 1] = static_cast<int>(__vadd4((grid.y & 0x1F1F1F1FU) << 3, delta));
        }
        const std::uint32_t sc0 = ggml::load_u16(b + 48), sc1 = ggml::load_u16(b + 50);
        const std::uint32_t sc2 = ggml::load_u16(b + 52), sc3 = ggml::load_u16(b + 54);
        const auto d16 = static_cast<unsigned short>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0U) | ((sc2 >> 4) & 0x0F00U) |
                                                     (sc3 & 0xF000U));
        const std::uint32_t sc = ggml::load_u16(b + 48 + 2 * (ib >> 1));
        const int shift        = 6 * (ib & 1);
        out.m0 = 2 * static_cast<int>((sc >> shift) & 7U) + 1;
        out.m1 = 2 * static_cast<int>((sc >> (shift + 3)) & 7U) + 1;
        out.c  = __fmul_rn(__half2float(__ushort_as_half(d16)), 0.125F);
        return out;
    }
};

// Q2_0: 18 bytes per 64 values; weights code - 1.
template <>
struct ExpertFormat<QType::GGML_Q2_0> {
    using Table = const uint2*;
    __device__ static Table table() { return nullptr; }
    __device__ static Sub decode(const std::uint8_t* row, int s, Table) {
        ggml::SubBlock block;
        const ggml::Tables none{};
        ggml::Format<QType::GGML_Q2_0>::decode(row, s, none, block);
        Sub out;
#pragma unroll
        for (int w = 0; w < 8; ++w) { out.v[w] = block.v[w]; }
        out.m0 = out.m1 = 1;
        out.c           = block.scale[0];
        return out;
    }
};

// The formats below take their values from the GGML linears' decoders (ggml_blocks.cuh) with the
// tables those read: the IQ4_NL codebook in registers (IQ4_XS, IQ4_NL) or the IQ3_S grid, here in
// global memory; IQ2_XS and IQ3_XXS read their grids from global memory themselves.
__device__ __forceinline__ Sub from_linear(const ggml::SubBlock& block, int m0, int m1, float c) {
    Sub out;
#pragma unroll
    for (int w = 0; w < 8; ++w) { out.v[w] = block.v[w]; }
    out.m0 = m0;
    out.m1 = m1;
    out.c  = c;
    out.o  = 0.0F;
    return out;
}

// IQ2_XS: 74 bytes per 256 values; scale byte ib holds the halves' ls (multipliers 2 ls + 1), and
// c = d / 8.
template <>
struct ExpertFormat<QType::GGML_IQ2_XS> {
    using Table = ggml::Tables;
    __device__ static Table table() { return Table{{}, nullptr}; }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::SubBlock block;
        ggml::Format<QType::GGML_IQ2_XS>::decode(row, s, tables, block);
        const std::uint8_t* b = row + (s >> 3) * 74;
        const int scale       = b[66 + (s & 7)];
        return from_linear(block, 2 * (scale & 0xF) + 1, 2 * (scale >> 4) + 1, __fmul_rn(half_scale(b), 0.125F));
    }
};

// IQ3_XXS: 98 bytes per 256 values; the sub-block's word holds ls in bits 28..31 (multiplier
// 2 ls + 1 for both halves), and c = d / 4.
template <>
struct ExpertFormat<QType::GGML_IQ3_XXS> {
    using Table = ggml::Tables;
    __device__ static Table table() { return Table{{}, nullptr}; }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::SubBlock block;
        ggml::Format<QType::GGML_IQ3_XXS>::decode(row, s, tables, block);
        const std::uint8_t* b     = row + (s >> 3) * 98;
        const std::uint32_t aux32 = static_cast<std::uint32_t>(ggml::load_i32_b2(b + 66 + 4 * (s & 7)));
        const int m               = 2 * static_cast<int>(aux32 >> 28) + 1;
        return from_linear(block, m, m, __fmul_rn(half_scale(b), 0.25F));
    }
};

// IQ3_S: 110 bytes per 256 values; scale nibble ib gives the multiplier 1 + 2 nibble, and c = d.
template <>
struct ExpertFormat<QType::GGML_IQ3_S> {
    using Table = ggml::Tables;
    __device__ static Table table() { return Table{{}, ggml_tables::iq3s_grid}; }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::SubBlock block;
        ggml::Format<QType::GGML_IQ3_S>::decode(row, s, tables, block);
        const std::uint8_t* b = row + (s >> 3) * 110;
        const int ib          = s & 7;
        const int m           = 1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F);
        return from_linear(block, m, m, half_scale(b));
    }
};

// The IQ4_NL codebook as four words in registers (ggml::load_tables), for IQ4_XS and IQ4_NL.
__device__ __forceinline__ ggml::Tables iq4_tables() {
    ggml::Tables tables;
    ggml::load_tables<QType::GGML_IQ4_NL>(tables, nullptr);
    return tables;
}

// IQ4_XS: 136 bytes per 256 values; the sub-block's 6-bit ls gives the signed multiplier ls - 32
// in [-32, 31] for both halves, and c = d.
template <>
struct ExpertFormat<QType::GGML_IQ4_XS> {
    using Table = ggml::Tables;
    __device__ static Table table() { return iq4_tables(); }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::SubBlock block;
        ggml::Format<QType::GGML_IQ4_XS>::decode(row, s, tables, block);
        const std::uint8_t* b = row + (s >> 3) * 136;
        const int ib          = s & 7;
        const int ls          = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F) |
                       (static_cast<int>((ggml::load_u16(b + 2) >> (2 * ib)) & 3U) << 4);
        return from_linear(block, ls - 32, ls - 32, half_scale(b));
    }
};

// IQ4_NL: 18 bytes per 32 values (one block per sub-block); multiplier 1, c = d.
template <>
struct ExpertFormat<QType::GGML_IQ4_NL> {
    using Table = ggml::Tables;
    __device__ static Table table() { return iq4_tables(); }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::SubBlock block;
        ggml::Format<QType::GGML_IQ4_NL>::decode(row, s, tables, block);
        return from_linear(block, 1, 1, half_scale(row + s * 18));
    }
};

// Q8_0: 34 bytes per 32 values (one block per sub-block), the int8 values themselves; multiplier 1, c = d.
// Takes the IQ4_NL table only to share its Table type; the decode reads none.
template <>
struct ExpertFormat<QType::GGML_Q8_0> {
    using Table = ggml::Tables;
    __device__ static Table table() { return iq4_tables(); }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::SubBlock block;
        ggml::Format<QType::GGML_Q8_0>::decode(row, s, tables, block); // aligned loads on Volta (ggml_blocks.cuh)
        return from_linear(block, 1, 1, half_scale(row + s * 34));
    }
};

// The K-quants (ggml's linear decoders for the codes; the multipliers and scales formed here as canonical_ggml.h
// defines them, the same integers the host decoder produces).
//
// Q4_K and Q5_K: 144 and 176 bytes per 256 values; c = d, m = sc (6 bits), w = the 4- or 5-bit code, and the offset
// o = dmin mn (exact in binary32). get_scale_min_k4 over the 12 scale bytes at b + 4, without a branch on ib.
__device__ __forceinline__ void k_quant_integers(const std::uint8_t* b, int ib, int& sc, int& mn) {
    const int i  = ib & 3;
    const int a0 = b[4 + i], a1 = b[8 + i], a2 = b[12 + i];
    sc           = ib < 4 ? (a0 & 63) : ((a2 & 0x0F) | ((a0 >> 6) << 4));
    mn           = ib < 4 ? (a1 & 63) : ((a2 >> 4) | ((a1 >> 6) << 4));
}

template <>
struct ExpertFormat<QType::GGML_Q4_K> {
    using Table = ggml::Tables;
    __device__ static Table table() { return Table{{}, nullptr}; }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::AffineSubBlock block;
        ggml::Format<QType::GGML_Q4_K>::decode(row, s, tables, block);
        const std::uint8_t* b = row + (s >> 3) * 144;
        int sc, mn;
        k_quant_integers(b, s & 7, sc, mn);
        Sub out = from_linear(block, sc, sc, half_scale(b));
        out.o   = __fmul_rn(half_scale(b + 2), static_cast<float>(mn));
        return out;
    }
};

template <>
struct ExpertFormat<QType::GGML_Q5_K> {
    using Table = ggml::Tables;
    __device__ static Table table() { return Table{{}, nullptr}; }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::AffineSubBlock block;
        ggml::Format<QType::GGML_Q5_K>::decode(row, s, tables, block);
        const std::uint8_t* b = row + (s >> 3) * 176;
        int sc, mn;
        k_quant_integers(b, s & 7, sc, mn);
        Sub out = from_linear(block, sc, sc, half_scale(b));
        out.o   = __fmul_rn(half_scale(b + 2), static_cast<float>(mn));
        return out;
    }
};

// Q6_K: 210 bytes per 256 values; c = d, the two 16-value halves' multipliers are their int8 scales, and
// w = code - 32 in [-32, 31]. Rows of a K = 512 down are 420 bytes, so only 2-byte alignment is assumed (the
// linear decoder's loads).
template <>
struct ExpertFormat<QType::GGML_Q6_K> {
    using Table = ggml::Tables;
    __device__ static Table table() { return Table{{}, nullptr}; }
    __device__ static Sub decode(const std::uint8_t* row, int s, const Table& tables) {
        ggml::SubBlock block;
        ggml::Format<QType::GGML_Q6_K>::decode(row, s, tables, block);
        const std::uint8_t* b = row + (s >> 3) * 210;
        const int ib          = s & 7;
        const std::uint32_t sc = ggml::load_u16(b + 192 + 2 * ib);
        return from_linear(block, static_cast<std::int8_t>(sc & 0xFFU), static_cast<std::int8_t>(sc >> 8),
                           half_scale(b + 208));
    }
#if defined(NINFER_SM70)
    // decode() with v the codes 0..63 (kOffsetCodes): the dot product subtracts 32 times the activation sum.
    // Keep branchless ggml::q6_k_words<false> (uniform warp execution, zero MIO __shfl_sync stalls);
    // cooperative warp-shuffle decoding regressed Q6_K gate_up/down by ~9-25% at 1053 MHz HBM2.
    __device__ static Sub decode_codes(const std::uint8_t* row, int s, const Table&) {
        const std::uint8_t* b = row + (s >> 3) * 210;
        const int ib = s & 7, h = ib >> 2, qd = ib & 3;
        Sub out;
        ggml::q6_k_words<false>(b + 64 * h + 32 * (qd & 1), b + 128 + 32 * h, 4 * (qd >> 1), 2 * qd, out.v);
        const std::uint32_t sc = ggml::load_u16(b + 192 + 2 * ib);
        out.m0 = static_cast<std::int8_t>(sc & 0xFFU);
        out.m1 = static_cast<std::int8_t>(sc >> 8);
        out.c  = half_scale(b + 208);
        out.o  = 0.0F;
        return out;
    }
#endif
};

// Formats whose Volta decode kernels take unsigned codes (ExpertFormat::decode_codes) and subtract 32 times each
// 16-value half's activation sum from its integer dot product: the same integers as signed codes, with the
// per-row unpack shorter and the sums shared by every row a lane decodes.
template <QType F>
inline constexpr bool kOffsetCodes =
#if defined(NINFER_SM70)
    F == QType::GGML_Q6_K;
#else
    false;
#endif

template <QType F>
__device__ __forceinline__ Sub decode_dot_codes(const std::uint8_t* row, int s, const typename ExpertFormat<F>::Table& t) {
    if constexpr (kOffsetCodes<F>) {
        return ExpertFormat<F>::decode_codes(row, s, t);
    } else {
        return ExpertFormat<F>::decode(row, s, t);
    }
}

} // namespace ninfer::ops::offloaded_moe::device
