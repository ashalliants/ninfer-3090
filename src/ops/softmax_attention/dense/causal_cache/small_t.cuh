#pragma once

// Quantized-cache split-KV scaffolding: layout helpers, split policies and the
// INT8 reducer. BF16 templates own their geometry, policy and merge in bf16/.

#include "ninfer/card_profile.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/dense/causal_cache/geometry.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kCausalHeadDim = 256;

struct CausalAppendInput {
    static constexpr bool writes_cache = true;
    static constexpr bool tree         = false;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
};

// An append whose columns are a draft tree's (CausalAttentionTree): column j attends the keys before
// the block and the block columns ancestor_masks [W,B] marks.
struct CausalTreeAppendInput {
    static constexpr bool writes_cache = true;
    static constexpr bool tree         = true;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const unsigned long long* ancestor_masks;
};

struct CausalCachedInput {
    static constexpr bool writes_cache = false;
    static constexpr bool tree         = false;
};

template <typename Geometry>
__device__ __forceinline__ std::int64_t causal_q_index(int q_head, int d, int token = 0) {
    return static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kCausalHeadDim) *
                                              (static_cast<std::int64_t>(q_head) +
                                               static_cast<std::int64_t>(Geometry::QHeads) * token);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_int8_new_index(int kv_head, int d, int token = 0) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kCausalHeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t causal_partial_acc_index(int q_head, int d, int token,
                                                                 int split, int tokens) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kCausalHeadDim) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(Geometry::QHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(tokens) * split));
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t causal_partial_stat_index(int q_head, int token, int split,
                                                                  int tokens) {
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(Geometry::QHeads) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(tokens) * split);
}

template <typename Geometry>
__device__ __forceinline__ bool causal_valid_q_head(int kv_head, int q_head) {
    return kv_head >= 0 && kv_head < Geometry::KVHeads && q_head >= kv_head * Geometry::GroupSize &&
           q_head < (kv_head + 1) * Geometry::GroupSize && q_head < Geometry::QHeads;
}

// Keys per split of the small-T partial kernel's default tiers, by window (before the geometry's
// split scale). One table for the device policy below and the host's launch capacity
// (causal_small_t_split_upper_bound in small_t.cu), which must agree.
//
// sm_70 halves every tier. There the partial kernel's QK runs on emulated mma in one producer warp
// per CTA while the other warps wait at a barrier, so a CTA's time is set by that serial chain and
// shorter splits (more CTAs, each with less of it) win until the grid fills the card.
inline constexpr int kCausalSmallTSplitDivisor = kCardProfile.small_t_split_divisor;
struct CausalSmallTSplitTiers {
    static constexpr int kKeysUpTo4096   = 64 / kCausalSmallTSplitDivisor;
    static constexpr int kKeysUpTo8198   = 128 / kCausalSmallTSplitDivisor;
    static constexpr int kKeysUpTo16390  = 256 / kCausalSmallTSplitDivisor;
    static constexpr int kKeysBeyond     = 480 / kCausalSmallTSplitDivisor;
};

// The small-T partial kernels (small_t_i8/fp8/k8v4/nvfp4.cuh) stage their split's physical page
// ids in a shared table of kCausalSmallTPageIds entries. The table cannot grow (the INT8 kernel is
// 64 bytes under the 48 KB static shared limit), and reading pages past it inside the kernels'
// loops costs 1.5-2% at every length (more spills at 128 registers). So no split carries more than
// kCausalSmallTSplitKeys keys. A split starts at most 64 - KeyBlock keys into a page and spans
// at most kCausalSmallTSplitKeys + KeyBlock keys (fewer, when it is not tile-aligned), so it
// touches at most 64 pages. Past SmallTMaximumSplits x 4,032 keys (165,312 for the 27B's 41 splits, 330,624
// for the 35B's 82) the split count steps to whole multiples of the cap, which keep the grid's
// waves full; below that the split counts, and the kernels, are unchanged.
inline constexpr int kCausalSmallTPageIds   = 64;
inline constexpr int kCausalSmallTSplitKeys = 4032;
static_assert((kPagedKVPageSize + kCausalSmallTSplitKeys + kPagedKVPageSize - 1) /
                  kPagedKVPageSize <=
              kCausalSmallTPageIds);

static_assert(CausalSmallTSplitTiers::kKeysBeyond <= kCausalSmallTSplitKeys);

// The policy's split count with that bound applied.
__host__ __device__ constexpr int causal_small_t_page_floor(int splits, int window) {
    if (window <= splits * kCausalSmallTSplitKeys) { return splits; }
    return splits * ((window + splits * kCausalSmallTSplitKeys - 1) /
                     (splits * kCausalSmallTSplitKeys));
}

template <typename Geometry>
__device__ __forceinline__ int causal_small_t_default_splits(int window) {
    using Tiers               = CausalSmallTSplitTiers;
    int target_keys_per_split = Tiers::kKeysBeyond / Geometry::SmallTSplitScale;
    if (window <= 4096) {
        target_keys_per_split = Tiers::kKeysUpTo4096 / Geometry::SmallTSplitScale;
    } else if (window <= 8198) {
        target_keys_per_split = Tiers::kKeysUpTo8198 / Geometry::SmallTSplitScale;
    } else if (window <= 16390) {
        target_keys_per_split = Tiers::kKeysUpTo16390 / Geometry::SmallTSplitScale;
    }
    constexpr int kMinSplits = 4 * Geometry::SmallTSplitScale;
    int splits               = div_up(window, target_keys_per_split);
    splits                   = splits > kMinSplits ? splits : kMinSplits;
    // causal_small_t_page_floor with a compile-time divisor: below the cap the window is already
    // within the cap's span (tiers carry far fewer than kCausalSmallTSplitKeys keys per split).
    constexpr int kSpan = Geometry::SmallTMaximumSplits * kCausalSmallTSplitKeys;
    const int capped =
        splits < Geometry::SmallTMaximumSplits ? splits : Geometry::SmallTMaximumSplits;
    return window > kSpan ? capped * ((window + kSpan - 1) / kSpan) : capped;
}

template <typename Geometry, bool Int8>
__device__ __forceinline__ int causal_small_t_active_splits(int window, int launch_capacity,
                                                            int tokens) {
    if (window <= 0) { return launch_capacity; }
    int splits = 0;
    if constexpr (Int8) {
        if (tokens == 5 && window > 128 && window <= 512) {
            splits = div_up(window, 32 / Geometry::SmallTSplitScale);
        } else if (tokens >= 6 && window > 128 && window <= 160) {
            constexpr int kKeysPerSplit = Geometry::SmallTSplitScale == 2 ? 17 : 24;
            splits                      = div_up(window, kKeysPerSplit);
        } else if (tokens >= 6 && window > 5000 && window <= 8198) {
            splits             = div_up(window, 192 / Geometry::SmallTSplitScale);
            constexpr int kMin = 4 * Geometry::SmallTSplitScale;
            constexpr int kMax = 42 * Geometry::SmallTSplitScale;
            splits             = splits > kMin ? splits : kMin;
            splits             = splits < kMax ? splits : kMax;
        } else {
            splits = causal_small_t_default_splits<Geometry>(window);
        }
    } else {
        splits = causal_small_t_default_splits<Geometry>(window);
    }
    return splits < launch_capacity ? splits : launch_capacity;
}

// Resident CTAs (four warps each) of the rk4v4 long-window kernel, by its 16-row query tiles: one,
// two or three. Each tile adds 32 accumulators a lane, and one more CTA than this spilled: it cost
// 9-22% at four rows of T=3..5, and 2-39% at T=6..8 with one to four rows (one exception: T=8,
// two rows of 82K, 3% the other way).
__host__ __device__ constexpr int causal_rk4_ctas_per_sm(int tokens) {
    return tokens <= 2 ? 4 : tokens <= 5 ? 3 : 2;
}

// Splits of the rk4v4 long-window kernel (small_t_rk4.cuh). The launch capacity fills the device's
// waves, and a long window uses all of it. A shorter one uses fewer: each split pays for its own
// query rotation and a partial to merge. Measured on the 3090 (one row, T=4 and 8): 128 keys a
// split is best up to about 4K keys, some 32 splits from there to 16K, and 512 keys a split beyond.
__host__ __device__ constexpr int causal_small_t_rk4_active_splits(int window,
                                                                   int launch_capacity) {
    const int shortest = div_up(window, 128);
    const int longest  = div_up(window, 512);
    const int wanted   = longest > 32 ? longest : (shortest < 32 ? shortest : 32);
    return wanted < launch_capacity ? wanted : launch_capacity;
}

// Quantized storages take the plain default tier. This used to ask for SmallTMaximumSplits at
// tokens==1 and window>8198 while the host granted that capacity to fp8 only, so nvfp4 and k8v4
// silently ran fewer splits than this function returned and the two sides disagreed about intent.
// Measurement said the host's default was the better number for all of them (see
// causal_small_t_split_count in small_t.cu), so the request is gone rather than the grant
// extended, and this now agrees with the host by construction.
template <typename Geometry>
__device__ __forceinline__ int
causal_small_t_quantized_active_splits(int window, int launch_capacity, int tokens) {
    (void)tokens;
    const int splits = causal_small_t_default_splits<Geometry>(window);
    return splits < launch_capacity ? splits : launch_capacity;
}

__device__ __forceinline__ int causal_small_t_tc_swz(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

template <typename Byte>
__device__ __forceinline__ void causal_small_t_store_byte_swizzled(Byte* tile, int row, int d,
                                                                   int d_b16_stride, Byte code) {
    const int col_b16 = d >> 1;
    const int byte    = d & 1;
    const int off     = (row * d_b16_stride + causal_small_t_tc_swz(row, col_b16)) * 2 + byte;
    tile[off]         = code;
}

// Swizzle for a [rows][Bc] FP16 tile read by ldmatrix (the P tile): XOR the 16-byte chunk index so
// the eight rows of one ldmatrix phase land in eight different 16-byte bank groups. A Bc=64 row is
// one 128-byte bank line, so the chunk takes row & 7. A Bc=32 row is half a line and rows 2r and
// 2r+1 share one, so the chunk (four per row) takes (row >> 1) & 3; XOR-ing with row & 3 instead
// left rows r and r+4 on the same banks, a 2-way conflict on every P load and store.
template <int Bc>
__device__ __forceinline__ int causal_small_t_p_swz(int row, int col) {
    static_assert(Bc == 32 || Bc == 64);
    const int key = Bc == 64 ? (row & 7) : ((row >> 1) & 3);
    return (((col >> 3) ^ key) << 3) | (col & 7);
}

// Signed int8 QK MMA, k=32 contraction. A = 16x32 s8 (4 regs/thread, 4 s8 each),
// B = 8x32 s8 col-major (2 regs/thread), D = 16x8 s32 (4 regs/thread). The A/B
// register byte layout is identical to the m16n8k16 bf16 fragments loaded by
// ldmatrix_x4/x2 over a d-contiguous int8 tile reinterpreted as
// b16 (two packed int8 per 16-bit lane), so the same ldmatrix helpers and XOR
// swizzle feed this MMA. The s32 accumulator layout matches the bf16 f32
// accumulator (c0/c1 -> row groupID, c2/c3 -> row groupID+8), so score
// consumption is unchanged; only per-64-group scale rescale differs.
template <typename Geometry>
__device__ __forceinline__ void causal_small_t_tc_row_to_qt(int row, int tokens, int kv_head,
                                                            int& q_head, int& token) {
    token             = row / Geometry::GroupSize;
    const int local_q = row - token * Geometry::GroupSize;
    q_head            = kv_head * Geometry::GroupSize + local_q;
}

// Merge one query/head's split statistics once per CTA. Published scalars are separate
// from the reduction/weight storage, so later writes cannot race another warp's scalar read.
template <class Geometry>
__device__ __forceinline__ float
causal_merge_split_statistics(const float* partial_m, const float* partial_l, int q_head, int token,
                              int tokens, int splits, float* weights, float* warp_sums,
                              float* scalars) {
    static_assert(Geometry::SmallTMaximumSplits <= 256);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto index   = causal_partial_stat_index<Geometry>(q_head, token, tid, tokens);
    const float m      = tid < splits ? partial_m[index] : -CUDART_INF_F;
    const float warp_m = warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(tid < 8 ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? partial_l[index] : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? expf(m - maximum) : 0.0f;
    const float denominator = block_reduce_sum<256>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

template <typename Geometry, int DChunk, bool Int8, bool MultiBatch, bool Masked, bool Offset>
__launch_bounds__(256) __global__ void causal_attention_small_t_reduce_output_kernel(
    const float* partial_acc, const float* partial_m, const float* partial_l,
    const std::int32_t* positions, const std::int32_t* valid_columns, std::int32_t tokens,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t batch_size,
    std::int32_t split_count, bool rk4_splits, __nv_bfloat16* out) {
    static_assert(DChunk > 0 && DChunk <= kCausalHeadDim);

    const int q_head      = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * DChunk;
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid = threadIdx.x;
    if (q_head >= Geometry::QHeads || token >= tokens) { return; }
    if constexpr (MultiBatch) {
        if (batch >= batch_size) { return; }
    }

    if constexpr (Offset) { positions += column_begin; }
    if constexpr (MultiBatch) { positions += batch * full_width; }
    const int last_pos = positions[tokens - 1];
    int output_column  = token;
    if constexpr (Offset) { output_column += column_begin; }
    if constexpr (MultiBatch) { output_column += batch * full_width; }
    if constexpr (Masked) {
        const int absolute_column = token + (Offset ? column_begin : 0);
        if (absolute_column >= valid_columns[batch]) {
            if (tid < DChunk && d_start + tid < kCausalHeadDim)
                out[causal_q_index<Geometry>(q_head, d_start + tid, output_column)] =
                    __float2bfloat16(0.0f);
            return;
        }
    }


    if constexpr (MultiBatch) {
        const std::int64_t partial_acc_row = static_cast<std::int64_t>(batch) * kCausalHeadDim *
                                             Geometry::QHeads * tokens * split_count;
        const std::int64_t partial_stat_row =
            static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_acc += partial_acc_row;
        partial_m += partial_stat_row;
        partial_l += partial_stat_row;
    }

    const int window = last_pos + 1;
    const int active_split_count =
        rk4_splits ? causal_small_t_rk4_active_splits(window, split_count)
                   : causal_small_t_active_splits<Geometry, Int8>(window, split_count, tokens);

    __shared__ float weights[256], warp_sums[8], scalars[2];
    const float head_l =
        causal_merge_split_statistics<Geometry>(partial_m, partial_l, q_head, token, tokens,
                                                active_split_count, weights, warp_sums, scalars);
    const int d = d_start + tid;
    if (tid >= DChunk || d >= kCausalHeadDim) return;
    float numerator = 0.0f;
    for (int split = 0; split < active_split_count; ++split) {
        if (weights[split] != 0.0f)
            numerator +=
                partial_acc[causal_partial_acc_index<Geometry>(q_head, d, token, split, tokens)] *
                weights[split];
    }

    const float value = (head_l > 0.0f) ? numerator / head_l : 0.0f;
    out[causal_q_index<Geometry>(q_head, d, output_column)] = __float2bfloat16(value);
}

} // namespace ninfer::ops
