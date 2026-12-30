// Written for NInfer-3090. The pattern follows src/models/dsv4/config.cpp.

#include "models/nanbeige/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::nanbeige {
namespace {

using artifact::ArtifactError;
using artifact::Json;

constexpr const char* kModelType = "nanbeige_text";

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) { throw ArtifactError(std::string(label) + ": exceeds u32"); }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) { return integer(config.at(name), name); }

float real(const Json& config, const char* name, bool positive = true) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || (positive ? result <= 0 : result < 0)) {
        throw ArtifactError(std::string(name) + " must be finite" + (positive ? " and positive" : " and non-negative"));
    }
    return result;
}

bool as_bool(const Json& value, std::string_view label) {
    if (!value.is_boolean()) { throw ArtifactError(std::string(label) + " must be a boolean"); }
    return value.get<bool>();
}

TextConfig text(const Json& v) {
    if (v.at("model_type") != kModelType) {
        throw ArtifactError("text component is not Nanbeige");
    }
    TextConfig c;
    c.hidden_size             = dimension(v, "hidden_size");
    c.num_hidden_layers       = dimension(v, "num_hidden_layers");
    c.num_loops               = dimension(v, "num_loops");
    c.num_layer_visits        = dimension(v, "num_layer_visits");
    c.vocab_size              = dimension(v, "vocab_size");
    c.unpadded_vocab_size     = dimension(v, "unpadded_vocab_size");
    c.max_position_embeddings = dimension(v, "max_position_embeddings");
    c.rms_norm_eps            = real(v, "rms_norm_eps");
    c.rope_theta              = real(v.at("rope_parameters"), "rope_theta");
    c.heads                   = dimension(v, "num_attention_heads");
    c.kv_heads                = dimension(v, "num_key_value_heads");
    c.head_dim                = dimension(v, "head_dim");
    c.intermediate_size       = dimension(v, "intermediate_size");
    c.skip_loop_final_norm    = as_bool(v.at("skip_loop_final_norm"), "skip_loop_final_norm");

    if (c.num_layer_visits != std::uint64_t(c.num_hidden_layers) * c.num_loops) {
        throw ArtifactError("num_layer_visits differs from num_hidden_layers * num_loops");
    }
    // Loops add visits, each with a KV cache of its own, without adding a tensor the file would have to hold.
    if (c.num_layer_visits > 1024) { throw ArtifactError("num_layer_visits exceeds 1024"); }
    if (c.unpadded_vocab_size > c.vocab_size) { throw ArtifactError("unpadded_vocab_size exceeds vocab_size"); }
    if (c.heads % c.kv_heads) { throw ArtifactError("query heads are not a multiple of KV heads"); }
    if (c.head_dim != 128) { throw ArtifactError("Nanbeige heads must be 128 wide"); }
    return c;
}

} // namespace

bool is_nanbeige_config(const artifact::Directory& directory) {
    if (!directory.components.contains("text")) { return false; }
    const auto& config = directory.component("text").config;
    return config.contains("model_type") && config.at("model_type") == kModelType;
}

TextConfig parse_config(const Json& config) {
    try {
        return text(config);
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Nanbeige config: ") + error.what());
    }
}

TextConfig parse_config(const artifact::Directory& directory) { return parse_config(directory.component("text").config); }

} // namespace ninfer::models::nanbeige
