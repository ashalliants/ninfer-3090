#pragma once

// Private workspace layout shared by token sampling and stochastic speculative acceptance.
// The same builder supplies the public sizing query and launcher-side binding.

#include "core/layout.h"
#include "ninfer/types.h"
#include "ops/common/math.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kSamplerBlock               = 256;
inline constexpr int kSamplerTileItems           = 256;
inline constexpr int kSamplerItemsPerThread      = 2;
inline constexpr int kSamplerPartialTileItems    = kSamplerBlock * kSamplerItemsPerThread;
inline constexpr int kSamplerGroupBlock          = 256;
inline constexpr int kSamplerGroupItemsPerThread = 2;
inline constexpr int kSamplerGroupTileItems      = kSamplerGroupBlock * kSamplerGroupItemsPerThread;
// The candidate domain: a row keeps at most this many tokens (its top_k, capped here).
inline constexpr int kSamplerCandidateCap = kMaximumTopK;
// Up to this cap a tile's candidates are picked by a warp merge of its warps' sorted runs, whose
// cost grows with the cap; above it, by one block-wide sort, whose cost does not.
inline constexpr int kSamplerWarpSelectMaxCap = 20;
// The single-block fallback merges its threads' candidate lists 32 threads at a time, as runs of
// kSamplerCandidateCap keys beside the running best.
inline constexpr int kSamplerFallbackMergeThreads = 32;
inline constexpr int kSamplerFallbackMergeKeys    = (1 + kSamplerFallbackMergeThreads) * kSamplerCandidateCap;
inline constexpr int kSamplerMaxColumns           = 16;
// Arrival counters a column's merge tree uses at most (see sampler_tree_counters).
inline constexpr int kSamplerMergeCounters = 16;

static_assert(kSamplerCandidateCap <= 64, "a partial tile's warp sort keeps 64 keys per warp");
static_assert(kSamplerGroupTileItems / kSamplerCandidateCap >= 2, "a merge node joins at least two lists");

// The merge tree. Level 0 is the partial tiles, each holding its best `cap` keys; a node of the
// next level merges up to sampler_tree_fan(cap) lists of the level below (one 512-key tile) into
// that level's best `cap`, until one list is left. At top_k 20 that is 25 partials a group and
// one final node, at 64 eight a group and two more levels.
__host__ __device__ inline int sampler_tree_fan(int cap) { return kSamplerGroupTileItems / cap; }

// Level 1's node count for a row of this cap; the launch and workspace hold the widest cap's.
__host__ __device__ inline int sampler_active_groups(int partial_blocks, int cap) {
    return div_up(partial_blocks, sampler_tree_fan(cap));
}

__host__ __device__ inline int sampler_group_count(int partial_blocks) {
    return sampler_active_groups(partial_blocks, kSamplerCandidateCap);
}

// Output slots of every level above the partials, at the widest cap (the most nodes).
__host__ __device__ inline int sampler_tree_nodes(int partial_blocks) {
    const int fan = sampler_tree_fan(kSamplerCandidateCap);
    int nodes     = 0;
    for (int n = partial_blocks; n > 1;) {
        n = div_up(n, fan);
        nodes += n;
    }
    return nodes;
}

// Arrival counters: one per node that merges level-1-or-higher lists, at the widest cap.
__host__ __device__ inline int sampler_tree_counters(int partial_blocks) {
    const int fan = sampler_tree_fan(kSamplerCandidateCap);
    int counters  = 0;
    for (int n = div_up(partial_blocks, fan); n > 1;) {
        n = div_up(n, fan);
        counters += n;
    }
    return counters;
}

// The multi-block route is deliberately finite: the merge tree's counters fit
// kSamplerMergeCounters (vocabularies up to 320,000 tokens) and the registered sampling/speculative
// routes use at most sixteen columns.
__host__ __device__ inline bool sampler_multiblock_ok(int vocab, int cols, int partial_blocks,
                                                      int group_count) {
    return vocab > kSamplerTileItems && cols > 0 && cols <= kSamplerMaxColumns &&
           partial_blocks > 0 && group_count > 0 &&
           sampler_tree_counters(partial_blocks) <= kSamplerMergeCounters;
}

struct SamplingWorkspace {
    unsigned long long* partial_keys         = nullptr;
    std::int32_t* dist_idx                   = nullptr;
    float* dist_prob                         = nullptr;
    std::int32_t* dist_support               = nullptr;
    std::int32_t* group_done                 = nullptr;
    std::int32_t* speculative_finalize_count = nullptr;
    std::int32_t partial_stride              = 0;
};

struct SamplingWorkspaceLayout {
    TensorRegion partial_keys;
    TensorRegion dist_idx;
    TensorRegion dist_prob;
    TensorRegion dist_support;
    TensorRegion group_done;
    TensorRegion speculative_finalize_count;
    std::size_t bytes           = 0;
    std::int32_t partial_stride = 0;
    bool multiblock             = false;

    [[nodiscard]] SamplingWorkspace bind(DeviceSpan backing) const {
        if (!multiblock) { return {}; }
        return {
            static_cast<unsigned long long*>(partial_keys.bind(backing).data),
            static_cast<std::int32_t*>(dist_idx.bind(backing).data),
            static_cast<float*>(dist_prob.bind(backing).data),
            static_cast<std::int32_t*>(dist_support.bind(backing).data),
            static_cast<std::int32_t*>(group_done.bind(backing).data),
            static_cast<std::int32_t*>(speculative_finalize_count.bind(backing).data),
            partial_stride,
        };
    }
};

inline SamplingWorkspaceLayout make_sampling_workspace_layout(std::int32_t token_domain,
                                                              std::int32_t columns) {
    SamplingWorkspaceLayout out;
    if (token_domain <= 0 || columns <= 0) { return out; }

    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    if (!sampler_multiblock_ok(token_domain, columns, partial_blocks, groups)) { return out; }

    out.multiblock     = true;
    out.partial_stride = partial_blocks + sampler_tree_nodes(partial_blocks);

    LayoutBuilder layout;
    out.partial_keys =
        layout.add_tensor(DType::I64, {kSamplerCandidateCap, out.partial_stride, columns}, 256,
                          "sampling partial keys");
    out.dist_idx  = layout.add_tensor(DType::I32, {kSamplerCandidateCap, columns}, 256,
                                      "sampling speculative distribution indices");
    out.dist_prob = layout.add_tensor(DType::FP32, {kSamplerCandidateCap, columns}, 256,
                                      "sampling speculative distribution probabilities");
    out.dist_support =
        layout.add_tensor(DType::I32, {columns}, 256, "sampling speculative support sizes");
    out.group_done = layout.add_tensor(DType::I32, {kSamplerMergeCounters, columns}, 256,
                                       "sampling merge-tree counters");
    out.speculative_finalize_count =
        layout.add_tensor(DType::I32, {1}, 256, "sampling speculative finalize counter");
    // Speculative acceptance replicates this complete layout once per batch row. Preserve the
    // strongest member alignment in the row stride so every replicated partial-key array remains
    // correctly aligned.
    out.bytes = layout.finish(256, "sampling workspace");
    return out;
}

} // namespace ninfer::ops
