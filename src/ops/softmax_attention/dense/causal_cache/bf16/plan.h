#pragma once

#include "ninfer/ops/softmax_attention.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/instances.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"

namespace ninfer::ops::detail {

struct Bf16KvCausalPlan {
    Bf16KvInstance instance;
    // Carries the sliding window for both grouped and tiled plans; a tiled plan uses no split.
    Bf16KvPartition partition;
    int query_heads;
    int width;
    int batch;
    CausalAttentionExecutionEnvelope envelope;

    bool grouped() const { return bf16_kv_instance_description(instance).grouped; }

    bool windowed() const { return partition.sliding_window > 0; }
};

// Registered BF16 head geometries, keyed by query heads: 24 -> [256,24,4], 16 -> [256,16,2],
// 32 -> [128,32,2], 48 -> [128,48,8]. Returns 0 for any other count.
constexpr int bf16_kv_head_dim(int query_heads) {
    return query_heads == 24 || query_heads == 16 ? 256
           : query_heads == 32 || query_heads == 48 ? 128
                                                     : 0;
}

constexpr int bf16_kv_kv_heads(int query_heads) {
    return query_heads == 24 ? 4
           : query_heads == 16 || query_heads == 32 ? 2
           : query_heads == 48                       ? 8
                                                     : 0;
}

// sliding_window: 0 for global causal attention, otherwise the window in keys (see
// Bf16KvPartition). The envelope keeps its meaning (the largest live position + 1); the plan
// sizes the split partition from the windowed key range.
Bf16KvCausalPlan make_bf16_kv_causal_plan(int query_heads, int width, int batch,
                                          CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count, int sliding_window = 0);
std::size_t bf16_kv_workspace_bytes(int query_heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope,
                                    int multiprocessor_count, int sliding_window = 0);

} // namespace ninfer::ops::detail
