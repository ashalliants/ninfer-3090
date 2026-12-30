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

// The caches a tree's rows can be compacted in.
enum class KvCompactStorage {
    Bf16D128,  // [128, 2 KV heads], BF16 planes
    K8i4D128,  // [128, 2 KV heads], INT8 keys, packed INT4 values, their FP16 scales
    Rk4v4D256, // [256, 4 KV heads], packed 4-bit keys and values, their FP16 scales
};

// Every layer shares one KvCompactStorage.
struct KvCompactTreeArgs {
    void* keys[kKvCompactMaximumLayers];
    void* values[kKvCompactMaximumLayers];
    void* key_scales[kKvCompactMaximumLayers];   // quantized caches only
    void* value_scales[kKvCompactMaximumLayers]; // quantized caches only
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
void kv_cache_compact_tree_launch(const KvCompactTreeArgs& args, KvCompactStorage storage,
                                  int layers, int batch, cudaStream_t stream);

inline constexpr int kReplayCompactPlanes = 4;

// A layer's and row's columns are contiguous in every plane, at outer index layer * capacity + row.
struct ReplayCompactTreeArgs {
    void* planes[kReplayCompactPlanes];
    std::int32_t column_units[kReplayCompactPlanes]; // 16-byte units a column
    const std::int32_t* path;
    int width;
    int record_capacity;
};

void gdn_replay_compact_tree_launch(const ReplayCompactTreeArgs& args, int layers, int batch,
                                    cudaStream_t stream);

} // namespace ninfer::ops::detail
