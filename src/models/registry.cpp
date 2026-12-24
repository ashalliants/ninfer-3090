#include "models/registry.h"

#include <stdexcept>
#include <string>

namespace ninfer::models {

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
        return Architecture::Qwen3_5;
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
        return Architecture::Qwen3_5Moe;
    }
    if (architecture == "Qwen4ExpForCausalLM" && model_type == "qwen4_exp_text") {
        return Architecture::Qwen4Exp;
    }
    if (architecture == "MuseGlimmerForCausalLM" && model_type == "muse_glimmer_text") {
        return Architecture::Glimmer;
    }
    if (architecture == "NemoChonkForCausalLM" && model_type == "nemochonk_text") {
        return Architecture::NemoChonk;
    }
    if (architecture == "NanbeigeForCausalLM" && model_type == "nanbeige_text") {
        return Architecture::Nanbeige;
    }
    if (architecture == "MiniCPM5MoEForCausalLM" && model_type == "minicpm5_text") {
        return Architecture::MiniCPM5;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    case Architecture::Qwen4Exp:
        return "Qwen4ExpForCausalLM";
    case Architecture::Dsv4:
        return "deepseek41";
    case Architecture::Glimmer:
        return "MuseGlimmerForCausalLM";
    case Architecture::NemoChonk:
        return "NemoChonkForCausalLM";
    case Architecture::Nanbeige:
        return "NanbeigeForCausalLM";
    case Architecture::MiniCPM5:
        return "MiniCPM5MoEForCausalLM";
    }
    return {};
}

} // namespace ninfer::models
