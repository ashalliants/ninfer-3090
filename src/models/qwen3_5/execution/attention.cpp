#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/rotation.h"

#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"

#include <cstdlib>
#include <string>

#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {
namespace {

void require_rope_axes(const Tensor& positions, const RopeConfig& config) {
    if (positions.ne[1] != 3) { return; }
    for (std::size_t i = 0; i < config.pair_axes.size(); ++i) {
        if (config.pair_axes[i] != i % 3) {
            throw std::invalid_argument("text RoPE: this MRoPE axis mapping has no native route");
        }
    }
}

} // namespace

std::size_t attention_projection_workspace_bytes(const AttentionParameters& parameters,
                                                 std::int32_t first, std::int32_t last,
                                                 bool prefill) {
    // The policy attention_projection() runs with (prefill: ops::prefill_phase_policy).
    const auto policy = [&](ops::LinearPolicy own) {
        return prefill ? ops::prefill_phase_policy(own) : own;
    };
    if (first <= 0 || last < first) {
        throw std::invalid_argument("attention projection: invalid column interval");
    }
    const Tensor& signs = projection_signs(parameters.projection);
    if (const auto* single = std::get_if<LinearParameters>(&parameters.projection)) {
        const auto& weight = single->weight;
        return rotated_workspace_bytes(
            signs, weight.k, last,
            ops::attn_input_proj_workspace_capacity_bytes(weight.qtype, weight.n, weight.k,
                                                          policy(single->policy), first, last));
    }
    const auto& pair = std::get<ops::PairedProjectionWeights>(parameters.projection);
    return rotated_workspace_bytes(signs, pair.first.k, last,
                                   ops::attn_input_proj_split_workspace_capacity_bytes(
                                       pair.first.qtype, pair.first.n, pair.second.qtype,
                                       pair.second.n, pair.first.k, policy(pair.policy), first,
                                       last));
}

void attention_projection(const Tensor& hidden, const AttentionParameters& parameters,
                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                          WorkspaceArena& workspace, cudaStream_t stream, InputBasis basis,
                          bool prefill) {
    auto scope = workspace.scope();
    const Tensor x =
        rotated_input(hidden, projection_signs(parameters.projection), workspace, stream, basis);
    const auto policy = [&](ops::LinearPolicy own) {
        return prefill ? ops::prefill_phase_policy(own) : own;
    };
    if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        ops::attn_input_proj(x, pair->first, pair->second, query, gate, key, value,
                             policy(pair->policy), workspace, stream);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.projection);
        ops::attn_input_proj(x, single.weight, query, gate, key, value, policy(single.policy),
                             workspace, stream);
    }
}

void text_rope(const Tensor& positions, const RopeConfig& config, Tensor& query,
               DeviceExecutionView execution) {
    require_rope_axes(positions, config);
    ops::rope(positions, dimension(config.rotary_dim), config.rope_theta, query, execution);
}

void text_rope(const Tensor& positions, const RopeConfig& config, Tensor& query, Tensor& key,
               DeviceExecutionView execution) {
    require_rope_axes(positions, config);
    ops::rope(positions, dimension(config.rotary_dim), config.rope_theta, query, key, execution);
}

void text_qk_norm_rope(const Tensor& query, const Tensor& query_norm, Tensor& normalized_query,
                       const Tensor& key, const Tensor& key_norm, Tensor& normalized_key, float eps,
                       const Tensor& positions, const RopeConfig& config,
                       DeviceExecutionView execution) {
    static const bool fused = [] {
        const char* value = std::getenv("NINFER_QK_NORM_ROPE_FUSED");
        return value == nullptr || std::string(value) != "0";
    }();
    if (!fused) {
        ops::rmsnorm(query, query_norm, eps, true, normalized_query, execution.stream);
        ops::rmsnorm(key, key_norm, eps, true, normalized_key, execution.stream);
        text_rope(positions, config, normalized_query, normalized_key, execution);
        return;
    }
    require_rope_axes(positions, config);
    ops::rmsnorm_pair_rope(query, query_norm, normalized_query, key, key_norm, normalized_key, eps,
                           positions, dimension(config.rotary_dim), config.rope_theta, execution);
}

} // namespace ninfer::models::qwen3_5::execution
