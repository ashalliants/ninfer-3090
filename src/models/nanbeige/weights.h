#pragma once

// Written for NInfer-3090. Nanbeige parameters as the converter names them (tools/convert/nanbeige.py
// build_model): a dense, post-norm transformer with plain RoPE GQA attention (no query/key/value norm,
// no attention gate) and a dense SiLU (SwiGLU) MLP, folded into a `num_loops`-wide native loop of its
// layers. Every weight is stored [output, input] (the converter's layout); the forward declares each
// `weight_tensor(view, {K, N})` (input, output) as the ops read it. The pattern follows
// src/models/dsv4/weights.h.

#include "core/weight_view.h"
#include "ninfer/ops/linear.h"

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace ninfer::models::nanbeige {

struct WeightId {
    std::size_t index = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<std::size_t>::max(); }
};

struct BoundWeight {
    std::string name;
    WeightView view;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only; // of the parameter's one Use, if any
};

// One layer's dense attention block: the q/k/v projections (and the output projection that reads their
// attention output), plus the layer's two norms (input before attention, post-attention before the MLP).
struct AttentionWeights {
    WeightId input_norm;
    WeightId query;
    WeightId key;
    WeightId value;
    WeightId output;
    WeightId post_attention_norm;
};

// One layer's dense SiLU (SwiGLU) MLP: gate, up and down projections.
struct MlpWeights {
    WeightId gate;
    WeightId up;
    WeightId down;
};

// One layer's weights: the attention block and the MLP.
struct LayerWeights {
    AttentionWeights attention;
    MlpWeights mlp;
};

struct TextWeights {
    WeightId token_embedding;
    WeightId output_head;
    WeightId final_norm;
    std::vector<LayerWeights> layers;
};

} // namespace ninfer::models::nanbeige
