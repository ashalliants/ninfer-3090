#pragma once

#include "ops/softmax_attention/common/context_query.cuh"

#include <math_constants.h>

namespace ninfer::ops {

struct ContextAttentionPolicy {
    static constexpr bool PageMapped = true;

    const std::int32_t* block_table;
    int physical_pages;
    int logical_pages;
    int table_group     = -1;
    int table_lane_page = 0;

    __device__ __forceinline__ int context_count(int value) const { return value; }

    __device__ __forceinline__ int query_position(int) const { return 0; }

    __device__ __forceinline__ bool allow_context(int, int) const { return true; }

    __device__ __forceinline__ std::int64_t context_tile(int kv_head, int key0,
                                                         int physical_page) const {
        constexpr int Page = 64;
        return static_cast<std::int64_t>(kContextQueryHeadDim) *
               ((key0 & (Page - 1)) + Page * (physical_page + physical_pages * kv_head));
    }

    __device__ __forceinline__ std::int64_t context_index(std::int64_t tile, int d, int,
                                                          int row) const {
        return tile + d + static_cast<std::int64_t>(kContextQueryHeadDim) * row;
    }

    template <int Tokens, int KeyBlock>
    __device__ __forceinline__ void prime(int context_tile_count, int context_start, int tile_begin,
                                          int lane) {
        if constexpr (Tokens == 4) {
            if (context_tile_count > 0) {
                const int first_logical_page = (context_start + tile_begin * KeyBlock) >> 6;
                const int first_group        = first_logical_page & ~3;
                const int table_index        = first_group + lane;
                if (lane < 4 && table_index < logical_pages) {
                    table_lane_page = __ldg(block_table + table_index);
                }
                table_group = first_group;
            }
        }
    }

    template <int Tokens>
    __device__ __forceinline__ int page(int key0, int lane, unsigned mask) {
        const int logical_page = key0 >> 6;
        if constexpr (Tokens == 4) {
            const int group = logical_page & ~3;
            if (group != table_group) {
                const int table_index = group + lane;
                if (lane < 4 && table_index < logical_pages) {
                    table_lane_page = __ldg(block_table + table_index);
                }
                table_group = group;
            }
            return __shfl_sync(mask, table_lane_page, logical_page - group);
        } else {
            const int physical_page = lane == 0 ? __ldg(block_table + logical_page) : 0;
            return __shfl_sync(mask, physical_page, 0);
        }
    }
};

template <int Tokens, int WarpsPerCta, int KeyBlock, bool DirectOutput>
__launch_bounds__(WarpsPerCta * 32, 2) __global__ void context_attention_split_partial_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
    const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ context_length,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
    const __nv_bfloat16* __restrict__ context_k, const __nv_bfloat16* __restrict__ context_v,
    const std::int32_t* __restrict__ block_tables, int physical_pages, int logical_pages,
    int max_context, int split_capacity, float scale, __nv_bfloat16* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l, __nv_bfloat16* __restrict__ out) {
    const int batch = static_cast<int>(blockIdx.z);
    ContextAttentionPolicy policy{
        .block_table = block_tables + static_cast<std::int64_t>(logical_pages) * table_rows[batch],
        .physical_pages = physical_pages,
        .logical_pages  = logical_pages,
    };
    context_query_split_partial_body<ContextAttentionPolicy, Tokens, WarpsPerCta, KeyBlock,
                                     DirectOutput>(
        q, query_k, query_v, valid_columns, context_k, context_v, policy, context_length[batch],
        max_context, split_capacity, scale, partial_acc, partial_m, partial_l, out);
}

template <int Tokens, int KeyBlock>
__launch_bounds__(128, 2) __global__
    void context_attention_reduce_kernel(const __nv_bfloat16* __restrict__ partial_acc,
                                         const float* __restrict__ partial_m,
                                         const float* __restrict__ partial_l,
                                         const std::int32_t* __restrict__ context_length,
                                         const std::int32_t* __restrict__ valid_columns,
                                         int max_context, int split_capacity,
                                         __nv_bfloat16* __restrict__ out) {
    const int length = context_length[static_cast<int>(blockIdx.z)];
    context_query_reduce_body<Tokens, KeyBlock>(partial_acc, partial_m, partial_l, length, length,
                                                valid_columns, max_context, split_capacity, out);
}

// ---- [128,32,2] (group 16) route -------------------------------------------------
// One warp owns one query row (token, q_head) of its KV head; lanes own feature lanes
// lane, lane+32, lane+64, lane+96. Context keys are split into contiguous chunks across
// splits; the last active split also owns every live temporary query K/V row, so each
// live query attends the complete non-causal set [0,L) ++ [0,V).

inline constexpr int kContextG16QHeads   = 32;
inline constexpr int kContextG16KVHeads  = 2;
inline constexpr int kContextG16Group    = 16;
inline constexpr int kContextG16MaxSplit = 32;

__device__ __forceinline__ int context_g16_active_splits(int length, int split_capacity) {
    if (length <= 0) { return 1; }
    const int chunk = (length + split_capacity - 1) / split_capacity;
    return min(split_capacity, (length + chunk - 1) / chunk);
}

template <int Tokens>
__device__ __forceinline__ std::int64_t
context_g16_partial_index(int q_head, int d, int token, int split, int split_capacity,
                          int batch) {
    constexpr std::int64_t QueryElements =
        static_cast<std::int64_t>(kContextQueryHeadDim) * kContextG16QHeads * Tokens;
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kContextQueryHeadDim) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(kContextG16QHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split)) +
           QueryElements * split_capacity * batch;
}

template <int Tokens>
__device__ __forceinline__ std::int64_t context_g16_stat_index(int q_head, int token, int split,
                                                               int split_capacity, int batch) {
    constexpr std::int64_t StatElements = static_cast<std::int64_t>(kContextG16QHeads) * Tokens;
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(kContextG16QHeads) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split) +
           StatElements * split_capacity * batch;
}

template <int Tokens>
__launch_bounds__(32) __global__ void context_attention_g16_split_partial_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
    const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ context_length,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
    const __nv_bfloat16* __restrict__ context_k, const __nv_bfloat16* __restrict__ context_v,
    const std::int32_t* __restrict__ block_tables, int physical_pages, int logical_pages,
    int max_context, int split_capacity, float scale, __nv_bfloat16* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l) {
    static_assert(Tokens >= 1 && Tokens <= 7);
    constexpr int D           = kContextQueryHeadDim;
    constexpr int RowsPerKv   = Tokens * kContextG16Group;
    constexpr std::int64_t QueryElements =
        static_cast<std::int64_t>(D) * kContextG16QHeads * Tokens;
    constexpr std::int64_t QueryKvElements =
        static_cast<std::int64_t>(D) * kContextG16KVHeads * Tokens;

    // One block per query row keeps the two KV heads from limiting the grid to two CTAs.
    const int kv_head = static_cast<int>(blockIdx.x) / RowsPerKv;
    const int split   = static_cast<int>(blockIdx.y);
    const int batch   = static_cast<int>(blockIdx.z);
    const int row     = static_cast<int>(blockIdx.x) % RowsPerKv;
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    const int length = context_length[batch];
    const int valid  = valid_columns[batch];
    if (kv_head >= kContextG16KVHeads || length < 0 || length > max_context || valid < 0 ||
        valid > Tokens) {
        return;
    }
    const int active  = context_g16_active_splits(length, split_capacity);
    if (split >= active) { return; }
    const bool owns_query = split == active - 1;
    int key_begin = 0;
    int key_end   = 0;
    if (length > 0) {
        const int chunk = (length + split_capacity - 1) / split_capacity;
        key_begin       = split * chunk;
        key_end         = min(length, key_begin + chunk);
    }
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(logical_pages) * table_rows[batch];
    const __nv_bfloat16* q_batch     = q + QueryElements * batch;
    const __nv_bfloat16* qk_batch    = query_k + QueryKvElements * batch;
    const __nv_bfloat16* qv_batch    = query_v + QueryKvElements * batch;

    {
        const int token  = row / kContextG16Group;
        if (token >= valid) { return; }
        const int q_head = kv_head * kContextG16Group + (row - token * kContextG16Group);
        float qv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = __bfloat162float(
                q_batch[context_query_q_index(q_head, lane + 32 * i, token)]);
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m      = -CUDART_INF_F;
        float l      = 0.0f;
        auto attend  = [&](const __nv_bfloat16* k_row, const __nv_bfloat16* v_row) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += qv[i] * __bfloat162float(k_row[lane + 32 * i]);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            const float score = dot * scale;
            const float next_m = fmaxf(m, score);
            const float alpha  = m == -CUDART_INF_F ? 0.0f : expf(m - next_m);
            const float p      = expf(score - next_m);
            l                  = l * alpha + p;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] = acc[i] * alpha + p * __bfloat162float(v_row[lane + 32 * i]);
            }
            m = next_m;
        };
        for (int key = key_begin; key < key_end; ++key) {
            const int physical_page = __ldg(block_table + (key >> 6));
            const std::int64_t offset =
                static_cast<std::int64_t>(D) *
                ((key & 63) + 64 * (physical_page + physical_pages * kv_head));
            attend(context_k + offset, context_v + offset);
        }
        if (owns_query) {
            for (int t = 0; t < valid; ++t) {
                const std::int64_t offset =
                    static_cast<std::int64_t>(D) * (kv_head + kContextG16KVHeads * t);
                attend(qk_batch + offset, qv_batch + offset);
            }
        }
        if (lane == 0) {
            const auto stat = context_g16_stat_index<Tokens>(q_head, token, split, split_capacity,
                                                             batch);
            partial_m[stat] = m;
            partial_l[stat] = l;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            partial_acc[context_g16_partial_index<Tokens>(q_head, lane + 32 * i, token, split,
                                                          split_capacity, batch)] =
                __float2bfloat16(acc[i]);
        }
    }
}

template <int Tokens>
__launch_bounds__(128) __global__ void context_attention_g16_reduce_kernel(
    const __nv_bfloat16* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ context_length,
    const std::int32_t* __restrict__ valid_columns, int max_context, int split_capacity,
    __nv_bfloat16* __restrict__ out) {
    static_assert(Tokens >= 1 && Tokens <= 7);
    constexpr int D = kContextQueryHeadDim;
    constexpr std::int64_t QueryElements =
        static_cast<std::int64_t>(D) * kContextG16QHeads * Tokens;
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    __nv_bfloat16* out_batch = out + QueryElements * batch;
    if (q_head >= kContextG16QHeads || token >= Tokens) { return; }
    const int length = context_length[batch];
    if (length < 0 || length > max_context || token >= valid_columns[batch]) {
        if (tid < D) { out_batch[context_query_q_index(q_head, tid, token)] = __float2bfloat16(0.0f); }
        return;
    }
    const int active     = context_g16_active_splits(length, split_capacity);
    __shared__ float reduce[128];
    float local_m        = -CUDART_INF_F;
    for (int split = tid; split < active; split += blockDim.x) {
        local_m = fmaxf(local_m,
                        partial_m[context_g16_stat_index<Tokens>(q_head, token, split,
                                                                 split_capacity, batch)]);
    }
    reduce[tid] = local_m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]); }
        __syncthreads();
    }
    const float global_m = reduce[0];
    __syncthreads();
    float local_l = 0.0f;
    for (int split = tid; split < active; split += blockDim.x) {
        const auto idx = context_g16_stat_index<Tokens>(q_head, token, split, split_capacity, batch);
        local_l += partial_l[idx] * expf(partial_m[idx] - global_m);
    }
    reduce[tid] = local_l;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] += reduce[tid + stride]; }
        __syncthreads();
    }
    const float global_l = reduce[0];
    if (tid < D) {
        float numerator = 0.0f;
        for (int split = 0; split < active; ++split) {
            const auto stat    = context_g16_stat_index<Tokens>(q_head, token, split, split_capacity,
                                                                batch);
            const float weight = expf(partial_m[stat] - global_m);
            numerator += __bfloat162float(partial_acc[context_g16_partial_index<Tokens>(
                               q_head, tid, token, split, split_capacity, batch)]) *
                         weight;
        }
        out_batch[context_query_q_index(q_head, tid, token)] =
            __float2bfloat16(global_l > 0.0f ? numerator / global_l : 0.0f);
    }
}

} // namespace ninfer::ops
