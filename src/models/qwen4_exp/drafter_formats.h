#pragma once

// The expert record formats a Qwen4Exp MTP drafter bank may hold (header only, so the loader's rule
// is testable without a device).

#include "core/weight.h"

#include <cstdint>

namespace ninfer::models::qwen4_exp {

// Strata's drafter (Flash-Next) has Q2_0 records. Qwen4-35B-A3B's NextN drafter keeps its GGUF's Q8_0,
// or one K-quant throughout: Q4_K (Unsloth's UD-IQ2_S to UD-Q3_K_XL), Q5_K (UD-IQ4_XS to UD-Q4_K_XL)
// or Q6_K (UD-Q5_K_S to UD-Q5_K_XL). The narrow route serves those only at hidden 2048.
[[nodiscard]] constexpr bool drafter_expert_format_supported(QType format, std::uint64_t hidden_size) noexcept {
    if (format == QType::GGML_REC_Q2_0_Q2_0) { return true; }
    const bool kept = format == QType::GGML_REC_Q8_0_Q8_0 || format == QType::GGML_REC_Q4_K_Q4_K ||
                      format == QType::GGML_REC_Q5_K_Q5_K || format == QType::GGML_REC_Q6_K_Q6_K;
    return kept && hidden_size == 2048;
}

} // namespace ninfer::models::qwen4_exp
