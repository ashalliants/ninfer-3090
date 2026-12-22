#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/config.h.
//
// NemoChonk-Nano-95B-A7B (Mistral 5 Nano) instance configuration as the converter records it
// (tools/convert/nemochonk.py `text_config`, model_type nemochonk_text). The mathematics is fixed by
// tools/nemochonk/reference.py and docs/maintainer/nemochonk-model.md; the config supplies the
// dimensions and each block's structure (its mixer and its FFN, if any).

#include "artifact/schema.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::nemochonk {

enum class Mixer : std::uint8_t { Gdp, Dsa };
enum class Ffn : std::uint8_t { None, Dense, Moe };

struct BlockPlan {
    Mixer mixer = Mixer::Gdp;
    Ffn ffn     = Ffn::None;
    // This block's index among the blocks of its mixer kind (its GDP or DSA state) and, for a MoE block,
    // among the MoE blocks (its expert bank); 0 where it has none.
    std::uint32_t mixer_index = 0;
    std::uint32_t moe_index   = 0;
};

struct GdpConfig {
    std::uint32_t heads       = 0;
    std::uint32_t key_dim     = 0;
    std::uint32_t value_dim   = 0;
    std::uint32_t conv_kernel = 0;
    std::uint32_t householder = 0;

    [[nodiscard]] std::uint64_t query_rows() const noexcept { return std::uint64_t(heads) * key_dim; }
    [[nodiscard]] std::uint64_t key_rows() const noexcept { return std::uint64_t(heads) * householder * key_dim; }
    [[nodiscard]] std::uint64_t value_rows() const noexcept { return std::uint64_t(heads) * householder * value_dim; }
    [[nodiscard]] std::uint64_t output_rows() const noexcept { return std::uint64_t(heads) * value_dim; }
    // The conv's channels, q | k | v.
    [[nodiscard]] std::uint64_t conv_channels() const noexcept { return query_rows() + key_rows() + value_rows(); }
};

struct AttentionConfig {
    std::uint32_t heads    = 0; // query heads over the one KV head (MQA, NoPE)
    std::uint32_t head_dim = 0; // also the value width
    bool kv_fp8            = false;

    [[nodiscard]] std::uint64_t query_rows() const noexcept { return std::uint64_t(heads) * head_dim; }
};

struct IndexerConfig {
    std::uint32_t heads    = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t top_k    = 0;
    float norm_eps         = 0;
    bool fp8               = false;
};

struct MoeConfig {
    std::uint32_t experts             = 0;
    std::uint32_t top_k               = 0;
    float routed_scale                = 0;
    std::uint32_t expert_intermediate = 0;
    std::uint32_t latent              = 0;
};

// The MTP draft layer (params.json mtp): `depth` is how often it was trained to be applied in a row. Its
// attention's K/V were trained BF16 (kv_fp8 false); the forward stores them FP8 as the trunk's, which only moves
// the drafts (every drafted token is verified by the trunk).
struct MtpConfig {
    std::uint32_t layers = 0; // 0: the config names no MTP layer
    std::uint32_t depth  = 0;
    bool kv_fp8          = false;
    bool indexer_fp8     = false;
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;

    std::uint32_t streams = 0; // wide-residual streams
    float max_forget      = 0;

    GdpConfig gdp;
    AttentionConfig attention;
    IndexerConfig indexer;
    std::uint32_t ffn_intermediate = 0;
    float relu2_clamp              = 0;
    MoeConfig moe;
    // The shared expert's width: not in the config record (the converter takes it from the checkpoint's shape);
    // plan_load sets it from the artifact's moe/shared_up rows (0 before that, and without MoE blocks).
    std::uint32_t shared_intermediate = 0;
    // The largest matrix held in fewer bytes than BF16, as BF16 (plan_load sets it; 0 without any): calls too wide for
    // the coded kernels decode one into the workspace.
    std::uint64_t coded_scratch_bytes = 0;
    bool unembedding_fp32 = false;
    MtpConfig mtp;

    std::vector<BlockPlan> blocks;

    [[nodiscard]] std::uint32_t gdp_blocks() const noexcept { return count(Mixer::Gdp); }
    [[nodiscard]] std::uint32_t dsa_blocks() const noexcept { return count(Mixer::Dsa); }
    [[nodiscard]] std::uint32_t moe_blocks() const noexcept {
        std::uint32_t n = 0;
        for (const auto& b : blocks) { n += b.ffn == Ffn::Moe ? 1U : 0U; }
        return n;
    }

private:
    [[nodiscard]] std::uint32_t count(Mixer m) const noexcept {
        std::uint32_t n = 0;
        for (const auto& b : blocks) { n += b.mixer == m ? 1U : 0U; }
        return n;
    }
};

// True when the artifact's text component names NemoChonk (model_type nemochonk_text).
[[nodiscard]] bool is_nemochonk_config(const artifact::Directory& directory);

// Throws artifact::ArtifactError naming what is wrong or not implemented.
[[nodiscard]] TextConfig parse_config(const artifact::Directory& directory);
[[nodiscard]] TextConfig parse_config(const artifact::Json& text);

} // namespace ninfer::models::nemochonk
