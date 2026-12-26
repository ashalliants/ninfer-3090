#pragma once
#include "ninfer/ops/draft_tree.h"
#include <cuda_bf16.h>

namespace ninfer::ops::detail {

struct DraftTreeLinearizeArgs {
    const std::int32_t* tree_rows;
    const std::int32_t* parents;
    const std::int32_t* extents;
    std::int32_t* drafts;
    std::int32_t* targets;
    std::int32_t* path;
    std::int32_t token_domain;
    int k;
};

struct DraftTreeCompactArgs {
    const std::int32_t* path;
    const std::int32_t* rows;
    void* values;
    std::int64_t elements;     // per column
    std::int64_t column_bytes; // column stride
    std::int64_t row_bytes;    // row stride
    int width;
};

inline constexpr int kKvCompactMaximumLayers = 64;

struct KvCompactTreeArgs {
    __nv_bfloat16* keys[kKvCompactMaximumLayers];
    __nv_bfloat16* values[kKvCompactMaximumLayers];
    // One block table per layer: the paged pool's row for a paged layer, the sliding ring's
    // constant table for a ring layer. Each has its own stride (its logical page count).
    const std::int32_t* tables[kKvCompactMaximumLayers];
    const std::int32_t* table_rows;
    const std::int32_t* base_positions;
    const std::int32_t* path;
    int table_strides[kKvCompactMaximumLayers];
    int width;
};

void draft_tree_linearize_launch(const DraftTreeLinearizeArgs& args, int batch, cudaStream_t stream);
void draft_tree_compact_launch(const DraftTreeCompactArgs& args, int batch, bool vector,
                               cudaStream_t stream);
void kv_cache_compact_tree_launch(const KvCompactTreeArgs& args, int layers, int batch,
                                  cudaStream_t stream);

} // namespace ninfer::ops::detail
