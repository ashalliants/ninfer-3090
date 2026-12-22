#include "artifact/formats.h"

#include "artifact/schema.h"

#include <array>

namespace ninfer::artifact {
namespace {

constexpr std::array kFormats = {
    std::pair{QType::BF16, std::string_view{"bf16"}},
    std::pair{QType::FP32, std::string_view{"fp32"}},
    std::pair{QType::INT32, std::string_view{"int32"}},
    std::pair{QType::Q4_G64_FP16, std::string_view{"q4_g64_fp16"}},
    std::pair{QType::Q5_G64_FP16, std::string_view{"q5_g64_fp16"}},
    std::pair{QType::Q6_G64_FP16, std::string_view{"q6_g64_fp16"}},
    std::pair{QType::Q8_G32_FP16, std::string_view{"q8_g32_fp16"}},
    std::pair{QType::T2_G128_FP16, std::string_view{"t2_g128_fp16"}},
    std::pair{QType::NVFP4, std::string_view{"nvfp4"}},
    std::pair{QType::FP8_E4M3FN_ROW_BF16, std::string_view{"fp8_e4m3fn_row_bf16"}},
    std::pair{QType::GGML_Q8_0, std::string_view{"ggml_q8_0"}},
    std::pair{QType::GGML_Q6_K, std::string_view{"ggml_q6_k"}},
    std::pair{QType::GGML_IQ2_XXS, std::string_view{"ggml_iq2_xxs"}},
    std::pair{QType::GGML_IQ4_NL, std::string_view{"ggml_iq4_nl"}},
    std::pair{QType::GGML_IQ3_S, std::string_view{"ggml_iq3_s"}},
    std::pair{QType::GGML_IQ2_S, std::string_view{"ggml_iq2_s"}},
    std::pair{QType::GGML_IQ4_XS, std::string_view{"ggml_iq4_xs"}},
    std::pair{QType::GGML_IQ1_M, std::string_view{"ggml_iq1_m"}},
    std::pair{QType::GGML_Q2_0, std::string_view{"ggml_q2_0"}},
    std::pair{QType::GGML_IQ2_XS, std::string_view{"ggml_iq2_xs"}},
    std::pair{QType::GGML_IQ3_XXS, std::string_view{"ggml_iq3_xxs"}},
    std::pair{QType::GGML_Q4_K, std::string_view{"ggml_q4_k"}},
    std::pair{QType::GGML_Q5_K, std::string_view{"ggml_q5_k"}},
    std::pair{QType::GGML_NVFP4, std::string_view{"ggml_nvfp4"}},
    std::pair{QType::GGML_REC_IQ2_S_Q2_0, std::string_view{"ggml_rec_iq2_s_q2_0"}},
    std::pair{QType::GGML_REC_IQ2_XXS_Q2_0, std::string_view{"ggml_rec_iq2_xxs_q2_0"}},
    std::pair{QType::GGML_REC_IQ1_M_Q2_0, std::string_view{"ggml_rec_iq1_m_q2_0"}},
    std::pair{QType::GGML_REC_Q2_0_Q2_0, std::string_view{"ggml_rec_q2_0_q2_0"}},
    std::pair{QType::GGML_REC_IQ2_XS_Q2_0, std::string_view{"ggml_rec_iq2_xs_q2_0"}},
    std::pair{QType::GGML_REC_IQ2_XS_IQ4_NL, std::string_view{"ggml_rec_iq2_xs_iq4_nl"}},
    std::pair{QType::GGML_REC_IQ2_XXS_IQ4_NL, std::string_view{"ggml_rec_iq2_xxs_iq4_nl"}},
    std::pair{QType::GGML_REC_IQ2_S_IQ4_NL, std::string_view{"ggml_rec_iq2_s_iq4_nl"}},
    std::pair{QType::GGML_REC_IQ3_XXS_Q2_0, std::string_view{"ggml_rec_iq3_xxs_q2_0"}},
    std::pair{QType::GGML_REC_IQ3_XXS_IQ4_NL, std::string_view{"ggml_rec_iq3_xxs_iq4_nl"}},
    std::pair{QType::GGML_REC_IQ3_S_Q2_0, std::string_view{"ggml_rec_iq3_s_q2_0"}},
    std::pair{QType::GGML_REC_IQ3_S_IQ4_NL, std::string_view{"ggml_rec_iq3_s_iq4_nl"}},
    std::pair{QType::GGML_REC_IQ4_XS_IQ4_NL, std::string_view{"ggml_rec_iq4_xs_iq4_nl"}},
    std::pair{QType::GGML_REC_IQ1_M_IQ1_M, std::string_view{"ggml_rec_iq1_m_iq1_m"}},
    std::pair{QType::GGML_REC_IQ2_XXS_IQ1_M, std::string_view{"ggml_rec_iq2_xxs_iq1_m"}},
    std::pair{QType::GGML_REC_IQ2_XXS_IQ2_XXS, std::string_view{"ggml_rec_iq2_xxs_iq2_xxs"}},
    std::pair{QType::GGML_REC_IQ2_XS_IQ1_M, std::string_view{"ggml_rec_iq2_xs_iq1_m"}},
    std::pair{QType::GGML_REC_IQ2_XXS_IQ2_XS, std::string_view{"ggml_rec_iq2_xxs_iq2_xs"}},
    std::pair{QType::GGML_REC_IQ1_M_IQ2_XXS, std::string_view{"ggml_rec_iq1_m_iq2_xxs"}},
    std::pair{QType::GGML_REC_IQ2_XS_IQ2_XXS, std::string_view{"ggml_rec_iq2_xs_iq2_xxs"}},
    std::pair{QType::GGML_REC_IQ2_XS_IQ2_XS, std::string_view{"ggml_rec_iq2_xs_iq2_xs"}},
    std::pair{QType::GGML_REC_NVFP4_NVFP4, std::string_view{"ggml_rec_nvfp4_nvfp4"}},
    std::pair{QType::GGML_REC_Q8_0_Q8_0, std::string_view{"ggml_rec_q8_0_q8_0"}},
    std::pair{QType::GGML_REC_Q4_K_Q5_K, std::string_view{"ggml_rec_q4_k_q5_k"}},
    std::pair{QType::GGML_REC_Q5_K_Q6_K, std::string_view{"ggml_rec_q5_k_q6_k"}},
    std::pair{QType::GGML_REC_Q4_K_Q6_K, std::string_view{"ggml_rec_q4_k_q6_k"}},
    std::pair{QType::GGML_REC_Q5_K_Q5_K, std::string_view{"ggml_rec_q5_k_q5_k"}},
    std::pair{QType::GGML_REC_IQ2_S_IQ3_XXS, std::string_view{"ggml_rec_iq2_s_iq3_xxs"}},
    std::pair{QType::GGML_REC_IQ2_S_IQ3_S, std::string_view{"ggml_rec_iq2_s_iq3_s"}},
    std::pair{QType::GGML_REC_IQ3_XXS_IQ3_S, std::string_view{"ggml_rec_iq3_xxs_iq3_s"}},
    std::pair{QType::GGML_REC_IQ3_XXS_IQ4_XS, std::string_view{"ggml_rec_iq3_xxs_iq4_xs"}},
    std::pair{QType::GGML_REC_IQ3_S_IQ4_XS, std::string_view{"ggml_rec_iq3_s_iq4_xs"}},
    std::pair{QType::GGML_REC_IQ3_S_Q4_K, std::string_view{"ggml_rec_iq3_s_q4_k"}},
    std::pair{QType::GGML_REC_IQ4_XS_Q4_K, std::string_view{"ggml_rec_iq4_xs_q4_k"}},
    std::pair{QType::GGML_REC_Q4_K_Q4_K, std::string_view{"ggml_rec_q4_k_q4_k"}},
    std::pair{QType::GGML_REC_IQ4_XS_Q5_K, std::string_view{"ggml_rec_iq4_xs_q5_k"}},
    std::pair{QType::GGML_REC_Q6_K_Q6_K, std::string_view{"ggml_rec_q6_k_q6_k"}},
    std::pair{QType::MXFP4, std::string_view{"mxfp4"}},
};
constexpr std::array kLayouts = {
    std::pair{QuantLayout::Contiguous, std::string_view{"contiguous_le_v1"}},
    std::pair{QuantLayout::RowSplit, std::string_view{"row_split_k128_v1"}},
    std::pair{QuantLayout::RowScale, std::string_view{"row_scale_v1"}},
    std::pair{QuantLayout::BlockScaleK16M128x4, std::string_view{"block_scale_k16_m128x4_v1"}},
    std::pair{QuantLayout::GgmlBlocks, std::string_view{"ggml_blocks_v1"}},
    std::pair{QuantLayout::GgmlExpertRecord, std::string_view{"ggml_expert_record_v1"}},
    std::pair{QuantLayout::Mxfp4UpDownRecord, std::string_view{"mxfp4_up_down_record_v1"}},
};

// Layouts a device may hold but an artifact may never declare. They are produced by a load-time
// permute, so `parse_layout` deliberately does not see them: a `.ninfer` claiming one would be
// describing bytes the writer could not have produced.
constexpr std::array kDeviceLayouts = {
    std::pair{QuantLayout::RowSplitPanel, std::string_view{"row_split_panel4_v1"}},
};

} // namespace

QType parse_format(std::string_view name) {
    for (const auto& [format, spelling] : kFormats) {
        if (spelling == name) { return format; }
    }
    throw ArtifactError("unknown tensor format: " + std::string(name));
}

QuantLayout parse_layout(std::string_view name) {
    for (const auto& [layout, spelling] : kLayouts) {
        if (spelling == name) { return layout; }
    }
    throw ArtifactError("unknown tensor layout: " + std::string(name));
}

std::string_view format_name(QType format) noexcept {
    for (const auto& [value, spelling] : kFormats) {
        if (value == format) { return spelling; }
    }
    return {};
}

std::string_view layout_name(QuantLayout layout) noexcept {
    for (const auto& [value, spelling] : kLayouts) {
        if (value == layout) { return spelling; }
    }
    for (const auto& [value, spelling] : kDeviceLayouts) {
        if (value == layout) { return spelling; }
    }
    return {};
}

} // namespace ninfer::artifact
