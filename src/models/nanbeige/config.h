#pragma once

// Written for NInfer-3090. Nanbeige's text config as the converter writes it (tools/convert/nanbeige.py
// text_config): a dense, post-norm transformer with plain RoPE GQA attention (no query/key/value norm,
// no attention gate) and a dense SiLU (SwiGLU) MLP, folded into a `num_loops`-wide native loop of its
// layers. The pattern follows src/models/dsv4/config.cpp.

#include "artifact/schema.h"

#include <cstdint>

namespace ninfer::models::nanbeige {

struct TextConfig {
    std::uint32_t hidden_size = 0, num_hidden_layers = 0, num_layer_visits = 0, num_loops = 0;
    std::uint32_t vocab_size = 0, unpadded_vocab_size = 0, max_position_embeddings = 0;
    float rms_norm_eps = 0, rope_theta = 0;
    std::uint32_t heads = 0, kv_heads = 0, head_dim = 0;
    std::uint32_t intermediate_size = 0;
    bool skip_loop_final_norm = false;

    // The physical layer whose weights visit `visit` applies, and the loop pass of a visit.
    [[nodiscard]] std::uint32_t physical(std::uint32_t visit) const noexcept { return visit % num_hidden_layers; }
    [[nodiscard]] std::uint32_t pass(std::uint32_t visit) const noexcept { return visit / num_hidden_layers; }
    // A visit runs the final norm when it is the last layer of its pass and the config doesn't skip it.
    [[nodiscard]] bool final_norm_at(std::uint32_t visit) const noexcept {
        return !skip_loop_final_norm && physical(visit) == num_hidden_layers - 1;
    }
};

[[nodiscard]] bool is_nanbeige_config(const artifact::Directory& directory);
[[nodiscard]] TextConfig parse_config(const artifact::Json& config);
[[nodiscard]] TextConfig parse_config(const artifact::Directory& directory);

} // namespace ninfer::models::nanbeige
