#pragma once

#include "core/dtype.h"

#include <cstdint>

namespace ninfer {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    // ggml's block types, stored as ggml's own block structs (tensor-formats.md Section 3.5).
    GGML_Q8_0    = 9,
    GGML_Q6_K    = 10,
    GGML_IQ2_XXS = 11,
    GGML_IQ4_NL  = 12,
    GGML_IQ3_S   = 13,
    GGML_IQ2_S   = 14,
    GGML_IQ4_XS  = 15,
    GGML_IQ1_M   = 16,
    GGML_Q2_0    = 17,
    // One routed expert per record: gate and up rows in the first GGML type, down rows in the
    // second (tensor-formats.md Section 3.6). Only the GgmlExpertRecord layout holds them.
    GGML_REC_IQ2_S_Q2_0   = 18,
    GGML_REC_IQ2_XXS_Q2_0 = 19,
    GGML_REC_IQ1_M_Q2_0   = 20,
    // The MTP drafter's experts: Q2_0 gate, up and down.
    GGML_REC_Q2_0_Q2_0    = 21,
    // Ternary codes {-1, 0, +1} as two-bit two's complement (0b10 unused), four per byte in
    // column order, one binary16 multiplier per 128 columns. Row-split only.
    T2_G128_FP16 = 22,
    // More of ggml's block types (tensor-formats.md Section 3.5), numbered after the formats above.
    GGML_IQ2_XS  = 23,
    GGML_IQ3_XXS = 24,
    // More expert records (tensor-formats.md Section 3.6): the gate/up and down pairs of the
    // GSQ-RCO IQ3_XXS and IQ3_S packs, whose downs are Q2_0 or IQ4_NL.
    GGML_REC_IQ2_XS_Q2_0    = 25,
    GGML_REC_IQ2_XS_IQ4_NL  = 26,
    GGML_REC_IQ2_XXS_IQ4_NL = 27,
    GGML_REC_IQ2_S_IQ4_NL   = 28,
    GGML_REC_IQ3_XXS_Q2_0   = 29,
    GGML_REC_IQ3_XXS_IQ4_NL = 30,
    GGML_REC_IQ3_S_Q2_0     = 31,
    GGML_REC_IQ3_S_IQ4_NL   = 32,
    GGML_REC_IQ4_XS_IQ4_NL  = 33,
    // ggml's affine K-quants (tensor-formats.md Section 3.5): the dense projections and output head
    // of the GSQ-RCO IQ3 packs.
    GGML_Q4_K = 34,
    GGML_Q5_K = 35,
    // The pairs of the GSQ-RCO V4.1-Flash IQ2_XXS build (docs/maintainer/dsv4-flash-plan.md), which picks a
    // type per layer for gate/up and for down independently. Registered so an artifact can hold and
    // describe them; the expert kernels run only the pairs above until milestone 5.
    GGML_REC_IQ1_M_IQ1_M = 36,
    GGML_REC_IQ2_XXS_IQ1_M = 37,
    GGML_REC_IQ2_XXS_IQ2_XXS = 38,
    GGML_REC_IQ2_XS_IQ1_M = 39,
    GGML_REC_IQ2_XXS_IQ2_XS = 40,
    GGML_REC_IQ1_M_IQ2_XXS = 41,
    GGML_REC_IQ2_XS_IQ2_XXS = 42,
    GGML_REC_IQ2_XS_IQ2_XS = 43,
    // ggml's NVFP4 (type 40): four UE4M3 scales per 64 values, then E2M1 nibbles. Not NVFP4 above, which has
    // another layout and a per-tensor divisor. Inkling-2-Mini's experts (docs/maintainer/inkling2-model.md).
    GGML_NVFP4           = 44,
    GGML_REC_NVFP4_NVFP4 = 45,
    // Q8_0 gate/up and down: Unsloth's Qwen4-35B-A3B Q8_0 GGUF (and its MTP drafter's experts).
    GGML_REC_Q8_0_Q8_0 = 46,
    // Unsloth's UD-Q4_K_XL Qwen4-35B-A3B GGUF picks a K-quant per layer for gate/up and for down.
    GGML_REC_Q4_K_Q5_K = 47,
    GGML_REC_Q5_K_Q6_K = 48,
    GGML_REC_Q4_K_Q6_K = 49,
    GGML_REC_Q5_K_Q5_K = 50,
    // Unsloth's other Qwen4-35B-A3B mixes (UD-IQ2_S to UD-Q6_K_XL): IQ3 and IQ4 types, Q4_K, Q5_K or Q6_K
    // per layer for gate/up and for down, and the NextN drafter's Q4_K or Q6_K throughout.
    GGML_REC_IQ2_S_IQ3_XXS = 51,
    GGML_REC_IQ2_S_IQ3_S = 52,
    GGML_REC_IQ3_XXS_IQ3_S = 53,
    GGML_REC_IQ3_XXS_IQ4_XS = 54,
    GGML_REC_IQ3_S_IQ4_XS = 55,
    GGML_REC_IQ3_S_Q4_K = 56,
    GGML_REC_IQ4_XS_Q4_K = 57,
    GGML_REC_Q4_K_Q4_K = 58,
    GGML_REC_IQ4_XS_Q5_K = 59,
    GGML_REC_Q6_K_Q6_K = 60,
    // OCP MX MXFP4 (tensor-formats.md Section 3.7): E2M1 codes, two per byte with the even K element in the low
    // nibble, and one E8M0 scale byte per 32 K values. NemoChonk-Nano-95B-A7B's gateless routed experts; only the
    // Mxfp4UpDownRecord layout holds it.
    MXFP4 = 61,
};

// MXFP4's scale group along K, and its largest admitted E8M0 scale word: every code times 2^(s - 127)
// is a finite FP32 up to s = 252 (6 * 2^125); 253 and 254 overflow for some codes, 255 is NaN.
inline constexpr std::uint32_t kMxfp4GroupSize    = 32;
inline constexpr std::uint8_t kMxfp4MaxScaleWord = 252;

// One GGML block: `values` consecutive K values encoded in `bytes` bytes, scales included.
struct GgmlBlock {
    std::uint32_t values = 0;
    std::uint32_t bytes  = 0;
};

// {0, 0} for a format that is not a GGML block format.
[[nodiscard]] constexpr GgmlBlock ggml_block(QType format) noexcept {
    switch (format) {
    case QType::GGML_Q8_0:
        return {32, 34};
    case QType::GGML_Q6_K:
        return {256, 210};
    case QType::GGML_IQ2_XXS:
        return {256, 66};
    case QType::GGML_IQ4_NL:
        return {32, 18};
    case QType::GGML_IQ3_S:
        return {256, 110};
    case QType::GGML_IQ2_S:
        return {256, 82};
    case QType::GGML_IQ4_XS:
        return {256, 136};
    case QType::GGML_IQ1_M:
        return {256, 56};
    case QType::GGML_Q2_0:
        return {64, 18};
    case QType::GGML_IQ2_XS:
        return {256, 74};
    case QType::GGML_IQ3_XXS:
        return {256, 98};
    case QType::GGML_Q4_K:
        return {256, 144};
    case QType::GGML_Q5_K:
        return {256, 176};
    case QType::GGML_NVFP4:
        return {64, 36};
    default:
        return {};
    }
}

[[nodiscard]] constexpr bool is_ggml_block(QType format) noexcept {
    return ggml_block(format).values != 0;
}

// The GGML block formats of an expert record's parts: gate and up share `gate_up`.
struct GgmlRecordParts {
    QType gate_up = QType::BF16;
    QType down    = QType::BF16;
};

// {BF16, BF16} for a format that is not a GGML expert record format.
[[nodiscard]] constexpr GgmlRecordParts ggml_record_parts(QType format) noexcept {
    switch (format) {
    case QType::GGML_REC_IQ2_S_Q2_0:
        return {QType::GGML_IQ2_S, QType::GGML_Q2_0};
    case QType::GGML_REC_IQ2_XXS_Q2_0:
        return {QType::GGML_IQ2_XXS, QType::GGML_Q2_0};
    case QType::GGML_REC_IQ1_M_Q2_0:
        return {QType::GGML_IQ1_M, QType::GGML_Q2_0};
    case QType::GGML_REC_Q2_0_Q2_0:
        return {QType::GGML_Q2_0, QType::GGML_Q2_0};
    case QType::GGML_REC_IQ2_XS_Q2_0:
        return {QType::GGML_IQ2_XS, QType::GGML_Q2_0};
    case QType::GGML_REC_IQ2_XS_IQ4_NL:
        return {QType::GGML_IQ2_XS, QType::GGML_IQ4_NL};
    case QType::GGML_REC_IQ2_XXS_IQ4_NL:
        return {QType::GGML_IQ2_XXS, QType::GGML_IQ4_NL};
    case QType::GGML_REC_IQ2_S_IQ4_NL:
        return {QType::GGML_IQ2_S, QType::GGML_IQ4_NL};
    case QType::GGML_REC_IQ3_XXS_Q2_0:
        return {QType::GGML_IQ3_XXS, QType::GGML_Q2_0};
    case QType::GGML_REC_IQ3_XXS_IQ4_NL:
        return {QType::GGML_IQ3_XXS, QType::GGML_IQ4_NL};
    case QType::GGML_REC_IQ3_S_Q2_0:
        return {QType::GGML_IQ3_S, QType::GGML_Q2_0};
    case QType::GGML_REC_IQ3_S_IQ4_NL:
        return {QType::GGML_IQ3_S, QType::GGML_IQ4_NL};
    case QType::GGML_REC_IQ4_XS_IQ4_NL:
        return {QType::GGML_IQ4_XS, QType::GGML_IQ4_NL};
    case QType::GGML_REC_Q8_0_Q8_0:
        return {QType::GGML_Q8_0, QType::GGML_Q8_0};
    case QType::GGML_REC_Q4_K_Q5_K:
        return {QType::GGML_Q4_K, QType::GGML_Q5_K};
    case QType::GGML_REC_Q5_K_Q6_K:
        return {QType::GGML_Q5_K, QType::GGML_Q6_K};
    case QType::GGML_REC_Q4_K_Q6_K:
        return {QType::GGML_Q4_K, QType::GGML_Q6_K};
    case QType::GGML_REC_Q5_K_Q5_K:
        return {QType::GGML_Q5_K, QType::GGML_Q5_K};
    case QType::GGML_REC_IQ2_S_IQ3_XXS:
        return {QType::GGML_IQ2_S, QType::GGML_IQ3_XXS};
    case QType::GGML_REC_IQ2_S_IQ3_S:
        return {QType::GGML_IQ2_S, QType::GGML_IQ3_S};
    case QType::GGML_REC_IQ3_XXS_IQ3_S:
        return {QType::GGML_IQ3_XXS, QType::GGML_IQ3_S};
    case QType::GGML_REC_IQ3_XXS_IQ4_XS:
        return {QType::GGML_IQ3_XXS, QType::GGML_IQ4_XS};
    case QType::GGML_REC_IQ3_S_IQ4_XS:
        return {QType::GGML_IQ3_S, QType::GGML_IQ4_XS};
    case QType::GGML_REC_IQ3_S_Q4_K:
        return {QType::GGML_IQ3_S, QType::GGML_Q4_K};
    case QType::GGML_REC_IQ4_XS_Q4_K:
        return {QType::GGML_IQ4_XS, QType::GGML_Q4_K};
    case QType::GGML_REC_Q4_K_Q4_K:
        return {QType::GGML_Q4_K, QType::GGML_Q4_K};
    case QType::GGML_REC_IQ4_XS_Q5_K:
        return {QType::GGML_IQ4_XS, QType::GGML_Q5_K};
    case QType::GGML_REC_Q6_K_Q6_K:
        return {QType::GGML_Q6_K, QType::GGML_Q6_K};
    case QType::GGML_REC_IQ1_M_IQ1_M:
        return {QType::GGML_IQ1_M, QType::GGML_IQ1_M};
    case QType::GGML_REC_NVFP4_NVFP4:
        return {QType::GGML_NVFP4, QType::GGML_NVFP4};
    case QType::GGML_REC_IQ2_XXS_IQ1_M:
        return {QType::GGML_IQ2_XXS, QType::GGML_IQ1_M};
    case QType::GGML_REC_IQ2_XXS_IQ2_XXS:
        return {QType::GGML_IQ2_XXS, QType::GGML_IQ2_XXS};
    case QType::GGML_REC_IQ2_XS_IQ1_M:
        return {QType::GGML_IQ2_XS, QType::GGML_IQ1_M};
    case QType::GGML_REC_IQ2_XXS_IQ2_XS:
        return {QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS};
    case QType::GGML_REC_IQ1_M_IQ2_XXS:
        return {QType::GGML_IQ1_M, QType::GGML_IQ2_XXS};
    case QType::GGML_REC_IQ2_XS_IQ2_XXS:
        return {QType::GGML_IQ2_XS, QType::GGML_IQ2_XXS};
    case QType::GGML_REC_IQ2_XS_IQ2_XS:
        return {QType::GGML_IQ2_XS, QType::GGML_IQ2_XS};
    default:
        return {};
    }
}

[[nodiscard]] constexpr bool is_ggml_record(QType format) noexcept {
    return is_ggml_block(ggml_record_parts(format).gate_up);
}

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    // RowSplit's bytes, permuted so that the code records of kRowSplitPanelRows consecutive rows
    // for one k-group are contiguous. Same size, same bytes, same scales: a block streaming a row
    // tile reads whole cache lines instead of one 32-byte record per row per group. Device-only --
    // it is produced by a load-time permute, never stored in a `.ninfer`.
    RowSplitPanel = 4,
    // A GGML block format's rows of K / values_per_block consecutive blocks, rows in C order, no
    // padding: a GGUF tensor's bytes unchanged (storage-layouts.md Section 6).
    GgmlBlocks = 5,
    // A routed-expert bank [experts, hidden, intermediate] of one GGML expert record per expert:
    // gate, up and down rows, each part on a 256-byte boundary (storage-layouts.md Section 7).
    GgmlExpertRecord = 6,
    // A gateless MXFP4 routed-expert bank [experts, hidden, intermediate], one record per expert: up codes,
    // up scales, down codes, down scales, each part on a 256-byte boundary (storage-layouts.md Section 8).
    Mxfp4UpDownRecord = 7,
};

// Rows per stored panel. Four 32-byte records is exactly one 128-byte line, which is all the
// prefill kernels need (measured flat from 2 to 64 in tools/w4a8_marlin_probe.cu), and it is the
// least disruptive value for the GEMV decode kernels, whose blocks own four consecutive rows.
inline constexpr int kRowSplitPanelRows  = 4;
inline constexpr int kRowSplitPanelShift = 2;
static_assert((1 << kRowSplitPanelShift) == kRowSplitPanelRows,
              "the panel row count is addressed by shifting, so it must be a power of two");

// Kernels address both layouts with one expression, where a shift of zero collapses the panel form
// to the row-major one. Nothing but this decides which a kernel reads.
[[nodiscard]] constexpr int row_split_panel_shift(QuantLayout layout) {
    return layout == QuantLayout::RowSplitPanel ? kRowSplitPanelShift : 0;
}

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
};

} // namespace ninfer
