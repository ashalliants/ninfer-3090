#pragma once
#include "ninfer/ops/draft_tree.h"
#include <cuda_bf16.h>

namespace ninfer::ops::detail {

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
    const std::int32_t* tables;
    const std::int32_t* table_rows;
    const std::int32_t* positions; // [W,B]: positions[0,b] is the row's base
    const std::int32_t* path;
    int table_stride;
    int width;
};

void draft_tree_compact_launch(const DraftTreeCompactArgs& args, int batch, bool vector,
                               cudaStream_t stream);
void kv_cache_compact_tree_launch(const KvCompactTreeArgs& args, int layers, int batch,
                                  cudaStream_t stream);

} // namespace ninfer::ops::detail
