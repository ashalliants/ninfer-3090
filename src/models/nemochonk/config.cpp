// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/config.cpp.

#include "models/nemochonk/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::nemochonk {
namespace {

using artifact::ArtifactError;
using artifact::Json;

constexpr const char* kArchitecture = "NemoChonkForCausalLM";
constexpr const char* kModelType    = "nemochonk_text";

std::uint32_t dimension(const Json& config, const char* name) {
    const auto n = artifact::require_u64(config.at(name), name, true);
    if (n > std::numeric_limits<std::uint32_t>::max()) { throw ArtifactError(std::string(name) + ": exceeds u32"); }
    return static_cast<std::uint32_t>(n);
}

float real(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) { throw ArtifactError(std::string(name) + " must be finite and positive"); }
    return result;
}

bool flag(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_boolean()) { throw ArtifactError(std::string(name) + " must be true or false"); }
    return value.get<bool>();
}

TextConfig text(const Json& value) {
    const auto& architectures = value.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1 || architectures.at(0) != kArchitecture ||
        value.at("model_type") != kModelType) {
        throw ArtifactError("text component is not NemoChonk");
    }
    TextConfig out;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = real(value, "rms_norm_eps");
    out.unembedding_fp32        = flag(value, "unembedding_fp32");

    const auto& wide = value.at("wide_residual");
    out.streams      = dimension(wide, "streams");
    out.max_forget   = real(wide, "max_forget");
    if (out.max_forget > 1) { throw ArtifactError("wide_residual.max_forget must be at most 1"); }

    const auto& gdp     = value.at("gdp");
    out.gdp.heads       = dimension(gdp, "heads");
    out.gdp.key_dim     = dimension(gdp, "key_dim");
    out.gdp.value_dim   = dimension(gdp, "value_dim");
    out.gdp.conv_kernel = dimension(gdp, "conv_kernel");
    out.gdp.householder = dimension(gdp, "householder");
    if (out.gdp.conv_kernel < 2) { throw ArtifactError("gdp.conv_kernel must be at least 2"); }

    const auto& attention   = value.at("attention");
    out.attention.heads     = dimension(attention, "heads");
    out.attention.head_dim  = dimension(attention, "head_dim");
    out.attention.kv_fp8    = flag(attention, "kv_fp8");
    const auto& indexer     = value.at("indexer");
    out.indexer.heads       = dimension(indexer, "heads");
    out.indexer.head_dim    = dimension(indexer, "head_dim");
    out.indexer.top_k       = dimension(indexer, "top_k");
    out.indexer.norm_eps    = real(indexer, "norm_eps");
    out.indexer.fp8         = flag(indexer, "fp8");
    // The trunk was trained with FP8 K, V and indexer keys, and the attention kernels store only those forms.
    if (!out.attention.kv_fp8 || !out.indexer.fp8) {
        throw ArtifactError("DSA with BF16 K/V or indexer keys is not implemented (the trunk stores them FP8)");
    }

    const auto& ffn      = value.at("ffn");
    out.ffn_intermediate = dimension(ffn, "intermediate_size");
    out.relu2_clamp      = real(ffn, "relu2_clamp");

    const auto& moe             = value.at("moe");
    out.moe.experts             = dimension(moe, "experts");
    out.moe.top_k               = dimension(moe, "top_k");
    out.moe.routed_scale        = real(moe, "routed_scale");
    out.moe.expert_intermediate = dimension(moe, "expert_intermediate");
    out.moe.latent              = dimension(moe, "latent");
    if (out.moe.top_k > out.moe.experts) { throw ArtifactError("moe.top_k exceeds moe.experts"); }
    if (!out.unembedding_fp32) { throw ArtifactError("BF16 logits are not implemented (unembedding_fp32 must be true)"); }
    if (value.contains("mtp")) {
        const auto& mtp     = value.at("mtp");
        out.mtp.layers      = dimension(mtp, "layers");
        out.mtp.depth       = dimension(mtp, "depth");
        out.mtp.kv_fp8      = flag(mtp, "kv_fp8");
        out.mtp.indexer_fp8 = flag(mtp, "indexer_fp8");
        if (out.mtp.layers > 1) { throw ArtifactError("mtp: one MTP layer is implemented"); }
    }

    const auto& blocks = value.at("blocks");
    if (!blocks.is_array() || blocks.empty()) { throw ArtifactError("blocks must be a non-empty list"); }
    std::uint32_t gdp_seen = 0, dsa_seen = 0, moe_seen = 0;
    for (const auto& b : blocks) {
        BlockPlan plan;
        const auto& mixer = b.at("mixer");
        const auto& f     = b.at("ffn");
        if (mixer == "gdp") {
            plan.mixer       = Mixer::Gdp;
            plan.mixer_index = gdp_seen++;
        } else if (mixer == "dsa") {
            plan.mixer       = Mixer::Dsa;
            plan.mixer_index = dsa_seen++;
        } else {
            throw ArtifactError("block " + std::to_string(out.blocks.size()) + ": unknown mixer " + mixer.dump());
        }
        if (f == "none") {
            plan.ffn = Ffn::None;
        } else if (f == "dense") {
            plan.ffn = Ffn::Dense;
        } else if (f == "moe") {
            plan.ffn       = Ffn::Moe;
            plan.moe_index = moe_seen++;
        } else {
            throw ArtifactError("block " + std::to_string(out.blocks.size()) + ": unknown ffn " + f.dump());
        }
        out.blocks.push_back(plan);
    }
    return out;
}

} // namespace

bool is_nemochonk_config(const artifact::Directory& directory) {
    if (!directory.components.contains("text")) { return false; }
    const auto& config = directory.component("text").config;
    return config.contains("model_type") && config.at("model_type") == kModelType;
}

TextConfig parse_config(const artifact::Json& config) {
    try {
        return text(config);
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("NemoChonk config: ") + error.what());
    }
}

TextConfig parse_config(const artifact::Directory& directory) { return parse_config(directory.component("text").config); }

} // namespace ninfer::models::nemochonk
