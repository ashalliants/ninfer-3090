#include "models/qwen3_5/config.h"
#include "models/qwen3_5/vision_config.h"

#include "artifact/schema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <string>

namespace ninfer::models::qwen3_5 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

std::string architecture(const Json& config) {
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    return artifact::require_id(names[0], "architecture");
}

const artifact::Component& companion(const artifact::Directory& directory, std::string_view name) {
    const auto& component = directory.component(name);
    if (component.target != "text") {
        throw ArtifactError(std::string(name) + ": target must be text");
    }
    return component;
}

AttentionConfig attention(const Json& value) {
    AttentionConfig out{dimension(value, "num_attention_heads"),
                        dimension(value, "num_key_value_heads"), dimension(value, "head_dim")};
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    return out;
}

RopeConfig rope(const Json& value, std::uint32_t head_dim) {
    require_members(value, {"rope_theta", "partial_rotary_factor", "mrope_section"}, {},
                    "text RoPE");
    RopeConfig out;
    out.rope_theta            = positive_float(value, "rope_theta");
    out.partial_rotary_factor = positive_float(value, "partial_rotary_factor");
    if (out.partial_rotary_factor > 1) { throw ArtifactError("partial_rotary_factor exceeds one"); }
    out.rotary_dim = static_cast<std::uint32_t>(double(head_dim) * out.partial_rotary_factor);
    if (!out.rotary_dim || out.rotary_dim % 2) {
        throw ArtifactError("rotary dimension must be positive and even");
    }
    const auto& sections = value.at("mrope_section");
    if (!sections.is_array() || sections.size() != 3) {
        throw ArtifactError("MRoPE requires three sections");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] = integer(sections[i], "MRoPE section", false);
        sum += out.mrope_section[i];
    }
    if (sum != out.rotary_dim / 2) {
        throw ArtifactError("MRoPE sections differ from the rotary width");
    }
    std::array<std::uint32_t, 3> counts{};
    for (std::uint32_t pair = 0; pair < out.rotary_dim / 2; ++pair) {
        const std::uint8_t axis = pair % 3 == 1 && pair < 3ULL * out.mrope_section[1]   ? 1
                                  : pair % 3 == 2 && pair < 3ULL * out.mrope_section[2] ? 2
                                                                                        : 0;
        out.pair_axes.push_back(axis);
        ++counts[axis];
    }
    if (counts != out.mrope_section) {
        throw ArtifactError("MRoPE sections exceed interleaved axis ranges");
    }
    return out;
}

// Muse Glimmer 1.5 (tools/convert/glimmer.py text_config): sliding and full attention layers, a Dense FFN.
TextConfig glimmer_text(const Json& value, bool mtp) {
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "post_norm_eps", "layer_types",
         "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "sliding_window",
         "rope_theta", "qk_scale_factor", "output_multiplier", "final_logit_softcapping"},
        {}, "Glimmer text config");
    if (mtp) { throw ArtifactError("Muse Glimmer has no MTP head"); }
    TextConfig out;
    out.architecture            = Architecture::Glimmer;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (value.at("tie_word_embeddings") != false) { throw ArtifactError("Glimmer embeddings are untied"); }
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    GlimmerConfig glimmer;
    for (const auto& layer : layers) {
        if (layer != "full_attention" && layer != "sliding_attention") {
            throw ArtifactError("unknown Glimmer layer_type");
        }
        out.layer_types.push_back(MixerKind::FullAttention);
        out.compact_layer_indices.push_back(out.full_attention_layers++);
        glimmer.sliding.push_back(layer == "sliding_attention");
    }
    out.attention = attention(value);
    if (out.attention->head_dim % 2) { throw ArtifactError("head dimension must be even"); }
    out.ffn = DenseConfig{dimension(value, "intermediate_size")};
    glimmer.sliding_window          = dimension(value, "sliding_window");
    glimmer.rope_theta              = positive_float(value, "rope_theta");
    glimmer.post_norm_eps           = positive_float(value, "post_norm_eps");
    glimmer.qk_scale_factor         = positive_float(value, "qk_scale_factor");
    glimmer.output_multiplier       = positive_float(value, "output_multiplier");
    glimmer.final_logit_softcapping = positive_float(value, "final_logit_softcapping");
    out.glimmer = glimmer;
    return out;
}

// MiniCPM5-15B-A2.5B (tools/convert/minicpm5.py text_config): full attention every layer, the first
// layers dense, the rest MoE with sigmoid+bias routing and an ungated shared expert.
TextConfig minicpm5_text(const Json& value, bool mtp) {
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types",
         "num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
         "intermediate_size", "moe_intermediate_size", "n_routed_experts", "num_experts_per_tok",
         "n_shared_experts", "first_k_dense_replace", "routed_scaling_factor"},
        {}, "MiniCPM5 text config");
    if (mtp) { throw ArtifactError("MiniCPM5 has no MTP head"); }
    TextConfig out;
    out.architecture            = Architecture::MiniCPM5;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (value.at("tie_word_embeddings") != false) { throw ArtifactError("MiniCPM5 embeddings are untied"); }
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        if (layer != "full_attention") { throw ArtifactError("unknown MiniCPM5 layer_type"); }
        out.layer_types.push_back(MixerKind::FullAttention);
        out.compact_layer_indices.push_back(out.full_attention_layers++);
    }
    out.attention = attention(value);
    if (out.attention->head_dim % 2) { throw ArtifactError("head dimension must be even"); }
    out.rope_parameters = rope(value.at("rope_parameters"), out.attention->head_dim);
    MiniCPM5Config minicpm5;
    minicpm5.dense_intermediate_size = dimension(value, "intermediate_size");
    minicpm5.first_k_dense_replace   = integer(value.at("first_k_dense_replace"),
                                               "first_k_dense_replace", false);
    if (minicpm5.first_k_dense_replace >= out.num_hidden_layers) {
        throw ArtifactError("MiniCPM5 needs at least one sparse layer");
    }
    minicpm5.routed_scaling_factor = positive_float(value, "routed_scaling_factor");
    if (dimension(value, "n_shared_experts") != 1) {
        throw ArtifactError("MiniCPM5 carries exactly one shared expert");
    }
    MoeConfig moe{dimension(value, "n_routed_experts"), dimension(value, "num_experts_per_tok"),
                  dimension(value, "moe_intermediate_size"),
                  dimension(value, "moe_intermediate_size")};
    if (moe.num_experts_per_tok > moe.num_experts) {
        throw ArtifactError("selected experts exceed expert count");
    }
    out.ffn      = moe;
    out.minicpm5 = minicpm5;
    return out;
}

TextConfig text(const Json& value, bool mtp) {
    if (value.contains("architectures") && value.contains("model_type") &&
        resolve_architecture(architecture(value), artifact::require_id(value.at("model_type"), "model_type")) ==
            Architecture::Glimmer) {
        return glimmer_text(value, mtp);
    }
    if (value.contains("architectures") && value.contains("model_type") &&
        resolve_architecture(architecture(value), artifact::require_id(value.at("model_type"), "model_type")) ==
            Architecture::MiniCPM5) {
        return minicpm5_text(value, mtp);
    }
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types"},
        {"num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
         "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
         "linear_value_head_dim", "linear_conv_kernel_dim", "intermediate_size", "num_experts",
         "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"},
        "text config");
    TextConfig out;
    out.architecture = resolve_architecture(
        architecture(value), artifact::require_id(value.at("model_type"), "model_type"));
    if (out.architecture == Architecture::Qwen4Exp) {
        throw ArtifactError("a Qwen4Exp (Qwen3.8-Flash-Next) artifact is not a Qwen3.5 model");
    }
    out.hidden_size           = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (!value.at("tie_word_embeddings").is_boolean()) {
        throw ArtifactError("tie_word_embeddings must be boolean");
    }
    out.tie_word_embeddings = value.at("tie_word_embeddings").get<bool>();
    const auto& layers      = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(MixerKind::FullAttention);
            out.compact_layer_indices.push_back(out.full_attention_layers++);
        } else if (layer == "linear_attention") {
            out.layer_types.push_back(MixerKind::LinearAttention);
            out.compact_layer_indices.push_back(out.linear_attention_layers++);
        } else {
            throw ArtifactError("unknown text layer_type");
        }
    }
    if (out.full_attention_layers || mtp || value.contains("head_dim") ||
        value.contains("rope_parameters") || value.contains("num_attention_heads") ||
        value.contains("num_key_value_heads")) {
        out.attention       = attention(value);
        out.rope_parameters = rope(value.at("rope_parameters"), out.attention->head_dim);
    }
    if (out.linear_attention_layers || value.contains("linear_num_key_heads") ||
        value.contains("linear_key_head_dim") || value.contains("linear_num_value_heads") ||
        value.contains("linear_value_head_dim") || value.contains("linear_conv_kernel_dim")) {
        GdnConfig gdn{
            dimension(value, "linear_num_key_heads"), dimension(value, "linear_key_head_dim"),
            dimension(value, "linear_num_value_heads"), dimension(value, "linear_value_head_dim"),
            dimension(value, "linear_conv_kernel_dim")};
        if (gdn.linear_num_value_heads % gdn.linear_num_key_heads) {
            throw ArtifactError("GDN value heads must be divisible by key heads");
        }
        (void)gdn.conv_channels();
        out.gdn = gdn;
    }
    if (out.architecture == Architecture::Qwen3_5Moe) {
        if (value.contains("intermediate_size")) {
            throw ArtifactError("MoE config carries Dense FFN width");
        }
        MoeConfig moe{dimension(value, "num_experts"), dimension(value, "num_experts_per_tok"),
                      dimension(value, "moe_intermediate_size"),
                      dimension(value, "shared_expert_intermediate_size")};
        if (moe.num_experts_per_tok > moe.num_experts) {
            throw ArtifactError("selected experts exceed expert count");
        }
        out.ffn = moe;
    } else {
        for (const auto* key : {"num_experts", "num_experts_per_tok", "moe_intermediate_size",
                                "shared_expert_intermediate_size"}) {
            if (value.contains(key)) { throw ArtifactError("Dense config carries MoE fields"); }
        }
        out.ffn = DenseConfig{dimension(value, "intermediate_size")};
    }
    return out;
}

// Muse Glimmer 1.5's tower, written by tools/convert/glimmer.py.
VisionConfig glimmer_vision(const Json& value) {
    require_members(value,
                    {"model_type", "depth", "hidden_size", "intermediate_size", "num_heads",
                     "patch_size", "temporal_patch_size", "spatial_merge_size",
                     "num_position_embeddings", "layer_norm_eps", "rope_theta", "layer_types",
                     "projector_hidden_size", "projector_norm_eps", "max_image_tokens"},
                    {}, "vision config");
    VisionConfig out;
    out.layer_norm_eps       = positive_float(value, "layer_norm_eps");
    out.rope_theta           = positive_float(value, "rope_theta");
    out.patch_embedding_bias = false;
    out.pre_norm             = true;
    out.exact_gelu           = true;
    out.swapped_rope_axes    = true;
    out.position_sampling    = VisionPositionSampling::SwappedHalfPixelZeros;
    out.adapter = VisionAdapterConfig{.hidden_size = dimension(value, "projector_hidden_size"),
                                      .norm_eps    = positive_float(value, "projector_norm_eps")};
    out.max_item_tokens = dimension(value, "max_image_tokens");
    const Json& kinds = value.at("layer_types");
    if (!kinds.is_array()) { throw ArtifactError("Vision layer_types must be an array"); }
    for (const Json& kind : kinds) {
        if (kind != "full_attention" && kind != "window_attention") {
            throw ArtifactError("unknown Vision layer type");
        }
        out.full_attention.push_back(kind == "full_attention");
    }
    return out;
}

VisionConfig vision(const Json& value) {
    const bool glimmer = value.is_object() && value.value("model_type", Json{}) == "muse_glimmer_vision";
    if (!glimmer) {
        require_members(value,
                        {"model_type", "depth", "hidden_size", "intermediate_size", "num_heads",
                         "patch_size", "temporal_patch_size", "spatial_merge_size",
                         "num_position_embeddings"},
                        {}, "vision config");
        if (value.at("model_type") != "qwen3_5_vision" &&
            value.at("model_type") != "qwen3_5_moe_vision") {
            throw ArtifactError("unknown Vision model_type");
        }
    }
    VisionConfig out            = glimmer ? glimmer_vision(value) : VisionConfig{};
    out.depth                   = dimension(value, "depth");
    out.hidden_size             = dimension(value, "hidden_size");
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_heads               = dimension(value, "num_heads");
    out.patch_size              = dimension(value, "patch_size");
    out.temporal_patch_size     = dimension(value, "temporal_patch_size");
    out.spatial_merge_size      = dimension(value, "spatial_merge_size");
    out.num_position_embeddings = dimension(value, "num_position_embeddings");
    out.position_grid_side =
        static_cast<std::uint32_t>(std::sqrt(double(out.num_position_embeddings)));
    if (out.hidden_size % out.num_heads || (out.hidden_size / out.num_heads) % 4 ||
        std::uint64_t(out.position_grid_side) * out.position_grid_side !=
            out.num_position_embeddings) {
        throw ArtifactError("invalid Vision head or square position geometry");
    }
    if (glimmer) {
        // The windows are the position table's extent.
        out.window_side = out.position_grid_side;
        if (out.full_attention.size() != out.depth || out.window_side % out.spatial_merge_size != 0) {
            throw ArtifactError("Vision layer_types or window geometry is invalid");
        }
    }
    (void)out.patch_width();
    (void)out.merger_width();
    return out;
}

DraftConfig draft(const Json& value, const TextConfig& target, bool dflash2) {
    require_members(value,
                    {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "num_hidden_layers",
                     "max_position_embeddings", "rms_norm_eps", "rope_parameters", "layer_types",
                     "dflash_config"},
                    {"sliding_window"}, "draft config");
    if (architecture(value) != (dflash2 ? "DFlash2DraftModel" : "DFlashDraftModel") ||
        value.at("model_type") != "qwen3") {
        throw ArtifactError("draft architecture/model_type mismatch");
    }
    DraftConfig out;
    out.attention = attention(value);
    if (out.attention.head_dim % 2) { throw ArtifactError("draft head dimension must be even"); }
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    require_members(value.at("rope_parameters"), {"rope_theta"}, {}, "draft RoPE");
    out.rope_theta     = positive_float(value.at("rope_parameters"), "rope_theta");
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("draft layer_types length mismatch");
    }
    bool sliding = false;
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(DraftAttentionKind::FullAttention);
        } else if (layer == "sliding_attention") {
            out.layer_types.push_back(DraftAttentionKind::SlidingAttention);
            sliding = true;
        } else {
            throw ArtifactError("unknown draft layer_type");
        }
    }
    if (sliding || value.contains("sliding_window")) {
        out.sliding_window = dimension(value, "sliding_window");
    }
    const auto& config = value.at("dflash_config");
    if (dflash2) {
        require_members(config,
                        {"target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size",
                         "selector_rank", "selector_top_k"},
                        {}, "DFlash2 config");
    } else {
        require_members(config, {"target_layer_ids", "mask_token_id"}, {}, "DFlash config");
    }
    const auto& taps = config.at("target_layer_ids");
    if (!taps.is_array() || taps.empty()) {
        throw ArtifactError("target_layer_ids must be nonempty");
    }
    std::set<std::uint32_t> unique;
    for (const auto& tap : taps) {
        const auto index = integer(tap, "target layer index", false);
        if (index >= target.num_hidden_layers || !unique.insert(index).second) {
            throw ArtifactError("invalid target layer index");
        }
        out.target_layer_ids.push_back(index);
    }
    out.mask_token_id = integer(config.at("mask_token_id"), "mask token", false);
    if (out.mask_token_id >= target.vocab_size) {
        throw ArtifactError("mask token exceeds target embedding rows");
    }
    if (dflash2) {
        DFlash2Config extra{
            dimension(config, "conv_kernel_size"), dimension(config, "conv_group_size"),
            dimension(config, "selector_rank"), dimension(config, "selector_top_k")};
        if (target.hidden_size % extra.conv_group_size) {
            throw ArtifactError("DFlash2 conv group does not divide hidden width");
        }
        out.dflash2 = extra;
    }
    return out;
}

} // namespace

std::uint64_t GdnConfig::conv_channels() const {
    return artifact::checked_add(artifact::checked_mul(2, key_width(), "GDN key width"),
                                 value_width(), "GDN convolution channels");
}

std::uint64_t VisionConfig::patch_width() const {
    return artifact::checked_mul(artifact::checked_mul(3, temporal_patch_size, "patch channels"),
                                 std::uint64_t(patch_size) * patch_size, "patch width");
}

std::uint64_t VisionConfig::merger_width() const {
    return artifact::checked_mul(std::uint64_t(spatial_merge_size) * spatial_merge_size,
                                 hidden_size, "merger width");
}

std::uint64_t VisionConfig::projector_width() const {
    return adapter ? adapter->hidden_size : merger_width();
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.purpose == EnginePurpose::CausalScoring &&
            (options.vision || options.speculative != SpeculativeBackend::None)) {
            throw ArtifactError("CausalScoring loads the Text backbone only");
        }
        if (options.speculative != SpeculativeBackend::None &&
            options.speculative_component().empty()) {
            throw ArtifactError("unknown speculative backend");
        }
        if (options.proposal_head != ProposalHead::Full &&
            options.proposal_head != ProposalHead::Optimized) {
            throw ArtifactError("unknown proposal head selection");
        }
        Config out;
        out.mtp  = options.speculative == SpeculativeBackend::Mtp;
        out.text = text(directory.component("text").config, out.mtp);
        if (out.text.architecture == Architecture::Glimmer) {
            // What the Glimmer path implements (docs/maintainer/glimmer-model.md): text, optionally Vision and DFlash2,
            // the artifact's own head and table, one device.
            if (options.speculative != SpeculativeBackend::None &&
                options.speculative != SpeculativeBackend::DFlash2) {
                throw ArtifactError("Muse Glimmer speculates with DFlash2 only");
            }
            if (options.lm_head_q4 || options.lm_head_q6 || options.embedding_q4 || options.embedding_q6 ||
                options.hot_embedding_rows != 0) {
                throw ArtifactError("Muse Glimmer keeps its stored head and token table (no --lm-head-q*, "
                                    "--embedding-q* or --hot-embedding-rows)");
            }
            if (options.ranks > 1) { throw ArtifactError("Muse Glimmer runs on one device"); }
        }
        if (out.text.architecture == Architecture::MiniCPM5) {
            // What the MiniCPM5 path implements: text on one device, plain (non-speculative) rounds.
            if (options.vision) { throw ArtifactError("MiniCPM5's vision tower is not supported"); }
            if (options.speculative != SpeculativeBackend::None) {
                throw ArtifactError("MiniCPM5 does not support a speculative backend");
            }
            if (options.ranks > 1) { throw ArtifactError("MiniCPM5 runs on one device"); }
        }
        if (options.vision) { out.vision = vision(companion(directory, "vision").config); }
        if (out.mtp) {
            const auto& config = companion(directory, "mtp").config;
            require_members(config, {"architectures"}, {}, "MTP config");
            if (architecture(config) != (out.text.architecture == Architecture::Qwen3_5Moe
                                             ? "Qwen3_5MoeMTP"
                                             : "Qwen3_5MTP")) {
                throw ArtifactError("MTP architecture differs from target mathematics");
            }
        }
        if (options.speculative == SpeculativeBackend::DFlash ||
            options.speculative == SpeculativeBackend::DFlash2) {
            out.draft = draft(companion(directory, options.speculative_component()).config,
                              out.text, options.speculative == SpeculativeBackend::DFlash2);
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Qwen3.5 config: ") + error.what());
    }
}

// Declared in models/qwen3_5/vision_config.h.
VisionConfig parse_vision_component(const artifact::Directory& directory) {
    try {
        return vision(companion(directory, "vision").config);
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Qwen3.5 Vision config: ") + error.what());
    }
}

} // namespace ninfer::models::qwen3_5
