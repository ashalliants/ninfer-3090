#pragma once

#include "models/load_options.h"
#include "models/registry.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::qwen3_5 {

enum class MixerKind { FullAttention, LinearAttention };
enum class DraftAttentionKind { FullAttention, SlidingAttention };

struct AttentionConfig {
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

struct RopeConfig {
    float rope_theta            = 0;
    float partial_rotary_factor = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    std::uint32_t rotary_dim = 0;
    std::vector<std::uint8_t> pair_axes;
};

struct GdnConfig {
    std::uint32_t linear_num_key_heads   = 0;
    std::uint32_t linear_key_head_dim    = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_value_head_dim  = 0;
    std::uint32_t linear_conv_kernel_dim = 0;

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(linear_num_key_heads) * linear_key_head_dim;
    }

    [[nodiscard]] std::uint64_t value_width() const noexcept {
        return std::uint64_t(linear_num_value_heads) * linear_value_head_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const;
};

struct DenseConfig {
    std::uint32_t intermediate_size = 0;
};

struct MoeConfig {
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;
};

// Muse Glimmer 1.5's own constants (docs/maintainer/glimmer-model.md). Every Glimmer layer is a softmax
// attention layer (MixerKind::FullAttention, with its own paged KV); `sliding[layer]` marks the ones that see
// only the last sliding_window positions and rotate the whole head (rotate-half, rope_theta). The others
// carry no position encoding. Every norm is centred, x * (1 + w), except the final one (x * w) and the
// weightless embedding and query/key norms.
struct GlimmerConfig {
    std::vector<bool> sliding;
    std::uint32_t sliding_window  = 0;
    float rope_theta              = 0;
    float post_norm_eps           = 0; // the attention-output and FFN-output norms; the others rms_norm_eps
    float qk_scale_factor         = 0; // multiplies the normed query, beside the usual 1/sqrt(head_dim)
    float output_multiplier       = 0; // logits = softcap * tanh(head(h) * output_multiplier / softcap)
    float final_logit_softcapping = 0;
};

// MiniCPM5-15B-A2.5B constants (tools/convert/minicpm5.py text_config): full attention every layer
// with the Qwen3.5 gated-attention epilogue and no QK norm, the first `first_k_dense_replace` layers
// dense, the rest sparse with sigmoid+bias routing (routed_scaling_factor) and an ungated shared
// expert. The per-sparse-layer widths live in MoeConfig (TextConfig::ffn).
struct MiniCPM5Config {
    std::uint32_t dense_intermediate_size = 0;
    std::uint32_t first_k_dense_replace   = 0;
    float routed_scaling_factor           = 0;
};

struct TextConfig {
    Architecture architecture             = Architecture::Qwen3_5;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 0;
    std::vector<MixerKind> layer_types;
    std::vector<std::uint32_t> compact_layer_indices;
    std::uint32_t full_attention_layers   = 0;
    std::uint32_t linear_attention_layers = 0;
    std::optional<AttentionConfig> attention;
    std::optional<RopeConfig> rope_parameters;
    std::optional<GdnConfig> gdn;
    std::variant<DenseConfig, MoeConfig> ffn;
    std::optional<GlimmerConfig> glimmer; // set exactly when architecture is Glimmer
    std::optional<MiniCPM5Config> minicpm5; // set exactly when architecture is MiniCPM5
};

// How a tower reads its learned position table for a patch grid of another size.
enum class VisionPositionSampling : std::uint8_t {
    // Qwen3.5: bilinear, the table's corners on the grid's corners.
    AlignCorners,
    // Muse Glimmer: grid_sample's half-pixel bilinear with zeros outside the table, the table
    // indexed by a w x h grid in the raster order of the h x w patches (its reference's order).
    SwappedHalfPixelZeros,
};

// Muse Glimmer's projector: the merged patches through two bias-free GELU layers of `hidden_size`,
// a bias-free projection to the text width and a weightless RMS norm.
struct VisionAdapterConfig {
    std::uint32_t hidden_size = 0;
    float norm_eps            = 0;
};

// One tower for every model of the family. The defaults are Qwen3.5's; what another tower does
// differently is a field here, and the loader, the encoder, its workspace plan, the overlay groups
// and the host control all read it.
struct VisionConfig {
    std::uint32_t depth                   = 0;
    std::uint32_t hidden_size             = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_heads               = 0;
    std::uint32_t patch_size              = 0;
    std::uint32_t temporal_patch_size     = 0;
    std::uint32_t spatial_merge_size      = 0;
    std::uint32_t num_position_embeddings = 0;
    std::uint32_t position_grid_side      = 0;
    float layer_norm_eps                  = 1.0e-6F;
    float rope_theta                      = 10'000.0F;
    bool patch_embedding_bias             = true;
    // A layer norm between the patch embedding and the first block.
    bool pre_norm = false;
    // The blocks' MLP activation: exact GELU instead of its tanh approximation.
    bool exact_gelu = false;
    // The rotary axes are (x + 1, y + 1) instead of (y, x).
    bool swapped_rope_axes = false;
    VisionPositionSampling position_sampling = VisionPositionSampling::AlignCorners;
    // Patches along a side of an attention window, a multiple of the merge size; 0: no windows. The
    // blocks named in `full_attention` attend their whole frame, the others their window.
    std::uint32_t window_side = 0;
    // The most Vision tokens one item takes, which bounds the encode workspace.
    std::uint32_t max_item_tokens = 16'384;
    std::vector<bool> full_attention;
    std::optional<VisionAdapterConfig> adapter; // set exactly when window_side is
    [[nodiscard]] std::uint64_t patch_width() const;
    [[nodiscard]] std::uint64_t merger_width() const;
    // Width of the projector's hidden layers.
    [[nodiscard]] std::uint64_t projector_width() const;
    [[nodiscard]] bool windowed(std::size_t layer) const {
        return window_side != 0 && !full_attention.at(layer);
    }
};

struct DFlash2Config {
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_group_size  = 0;
    std::uint32_t selector_rank    = 0;
    std::uint32_t selector_top_k   = 0;
};

struct DraftConfig {
    AttentionConfig attention;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;
    std::vector<DraftAttentionKind> layer_types;
    std::optional<std::uint32_t> sliding_window;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t mask_token_id = 0;
    std::optional<DFlash2Config> dflash2;

    [[nodiscard]] std::uint32_t local_layer_count() const noexcept {
        return static_cast<std::uint32_t>(std::count(layer_types.begin(), layer_types.end(),
                                                     DraftAttentionKind::SlidingAttention));
    }

    [[nodiscard]] std::uint32_t full_layer_count() const noexcept {
        return num_hidden_layers - local_layer_count();
    }

    [[nodiscard]] std::uint32_t compact_layer_index(std::uint32_t layer) const {
        const auto kind = layer_types.at(layer);
        return static_cast<std::uint32_t>(
            std::count(layer_types.begin(), layer_types.begin() + layer, kind));
    }
};

struct Config {
    TextConfig text;
    std::optional<VisionConfig> vision;
    bool mtp = false;
    std::optional<DraftConfig> draft;
};

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// Whether the load binds the reduced proposal head. Selecting a speculative backend implies it
// (product::apply_speculative_defaults), but Muse Glimmer ships none: its DFlash2 drafter reads the
// Text output head, as the reference drafter does.
[[nodiscard]] inline bool binds_proposal_head(const LoadOptions& options,
                                              Architecture architecture) noexcept {
    return options.proposal_enabled() && architecture != Architecture::Glimmer &&
           architecture != Architecture::MiniCPM5;
}

} // namespace ninfer::models::qwen3_5
