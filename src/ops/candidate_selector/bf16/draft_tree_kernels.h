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

// Every layer shares one storage: BF16 K/V planes, or k8i4's code planes with their scale planes.
struct KvCompactTreeArgs {
    void* keys[kKvCompactMaximumLayers];
    void* values[kKvCompactMaximumLayers];
    void* key_scales[kKvCompactMaximumLayers];   // k8i4 only
    void* value_scales[kKvCompactMaximumLayers]; // k8i4 only
    const std::int32_t* tables;
    const std::int32_t* table_rows;
    const std::int32_t* base_positions;
    const std::int32_t* path;
    int table_stride;
    int width;
};

void draft_tree_linearize_launch(const DraftTreeLinearizeArgs& args, int batch, cudaStream_t stream);
void draft_tree_compact_launch(const DraftTreeCompactArgs& args, int batch, bool vector,
                               cudaStream_t stream);
void kv_cache_compact_tree_launch(const KvCompactTreeArgs& args, bool k8i4, int layers, int batch,
                                  cudaStream_t stream);

} // namespace ninfer::ops::detail
