#pragma once

#include "ops/softmax_attention/dense/causal_cache/bf16/operands.h"
#include "ninfer/ops/softmax_attention.h"

namespace ninfer::ops::detail {

// sliding_window: 0 for global causal attention; otherwise a query at p sees keys
// [max(0, p - sliding_window + 1), p]. Only the [128,32,2] geometry has windowed instances.
void bf16_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale, std::uint32_t sliding_window,
                              PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution,
                              const unsigned long long* tree_masks = nullptr);
void bf16_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              std::uint32_t sliding_window, const PagedKVLayerView& cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution);

} // namespace ninfer::ops::detail
