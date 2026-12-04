#pragma once

#include "core/device.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"

namespace ninfer::models::qwen3_5::execution {

[[nodiscard]] std::size_t
attention_projection_workspace_bytes(const AttentionParameters& parameters, std::int32_t first,
                                     std::int32_t last, bool prefill = false);
void attention_projection(const Tensor& hidden, const AttentionParameters& parameters,
                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                          WorkspaceArena& workspace, cudaStream_t stream,
                          InputBasis basis = InputBasis::Primal, bool prefill = false);

void text_rope(const Tensor& positions, const RopeConfig& config, Tensor& query,
               DeviceExecutionView execution);
void text_rope(const Tensor& positions, const RopeConfig& config, Tensor& query, Tensor& key,
               DeviceExecutionView execution);
// The query/key head norms (unit offset) and their RoPE: one launch (ops::rmsnorm_pair_rope, the same
// bits as rmsnorm + rmsnorm + text_rope) instead of three; NINFER_QK_NORM_ROPE_FUSED=0 keeps the
// three calls.
void text_qk_norm_rope(const Tensor& query, const Tensor& query_norm, Tensor& normalized_query,
                       const Tensor& key, const Tensor& key_norm, Tensor& normalized_key, float eps,
                       const Tensor& positions, const RopeConfig& config,
                       DeviceExecutionView execution);

} // namespace ninfer::models::qwen3_5::execution
