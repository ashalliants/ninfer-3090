#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/append/geometry.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include "ops/kv_cache/hadamard_d128.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

template <typename Geometry>
__device__ __forceinline__ void
kv_cache_append_full_fp8_row(const __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ v,
                             std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
                             __half* __restrict__ scale_k, __half* __restrict__ scale_v, int token,
                             int kv_head, int physical_page, int page_off, int lane) {
    constexpr unsigned FullMask = 0xffffffffU;
    float values[8];
    float local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        values[r]   = __bfloat162float(k[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (float value : values) { local_absmax = fmaxf(local_absmax, fabsf(value)); }
    const auto k_quant = kv_cache_fp8_quant_params(warp_max(local_absmax, FullMask));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        cache_k[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_off)] =
            kv_cache_fp8_quant_code(values[r], k_quant.inverse_scale);
    }
    if (lane == 0) {
        scale_k[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_off)] =
            k_quant.scale;
    }

    local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d  = lane + 32 * r;
        values[r]    = __bfloat162float(v[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
        local_absmax = fmaxf(local_absmax, fabsf(values[r]));
    }
    const auto v_quant = kv_cache_fp8_quant_params(warp_max(local_absmax, FullMask));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        cache_v[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_off)] =
            kv_cache_fp8_quant_code(values[r], v_quant.inverse_scale);
    }
    if (lane == 0) {
        scale_v[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_off)] =
            v_quant.scale;
    }
}

template <typename Geometry, typename Metadata>
__global__ void kv_cache_append_full_bf16_kernel(const __nv_bfloat16* __restrict__ k,
                                                 const __nv_bfloat16* __restrict__ v,
                                                 const std::int32_t* __restrict__ positions,
                                                 Metadata metadata,
                                                 __nv_bfloat16* __restrict__ cache_k,
                                                 __nv_bfloat16* __restrict__ cache_v,
                                                 std::int32_t width) {
    constexpr int VecElems = 8;
    const int tokens       = metadata.valid_tokens(width);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                           (Geometry::kHeadDim / VecElems);
    if (idx >= n) return;

    const int vec      = static_cast<int>(idx % (Geometry::kHeadDim / VecElems));
    const int tmp      = static_cast<int>(idx / (Geometry::kHeadDim / VecElems));
    const int kv_head  = tmp % Geometry::KVHeads;
    const int token    = tmp / Geometry::KVHeads;
    const int d        = vec * VecElems;
    const int position = positions[0] + token;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    const std::int64_t src_off =
        static_cast<std::int64_t>(d) + static_cast<std::int64_t>(Geometry::kHeadDim) *
                                           (kv_head + Geometry::KVHeads * token);
    const int4 k_value = load_vec<int4>(&k[src_off]);
    const int4 v_value = load_vec<int4>(&v[src_off]);
    physical_page      = __shfl_sync(0xffffffffu, physical_page, 0);
    const std::int64_t cache_off =
        paged_kv_element_offset<Geometry::kHeadDim, Geometry::KVHeads>(
            physical_page, kv_head, position & kPagedKVPageMask, d);
    store_vec(&cache_k[cache_off], k_value);
    store_vec(&cache_v[cache_off], v_value);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_kernel(const __nv_bfloat16* __restrict__ k,
                                         const __nv_bfloat16* __restrict__ v,
                                         const std::int32_t* __restrict__ positions,
                                         Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                         std::uint8_t* __restrict__ cache_v,
                                         __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                                         std::int32_t width) {
    constexpr int Warps         = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_fp8_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                           physical_page, position & kPagedKVPageMask, lane);
}

// Independent request rows share physical planes, but select separate input and table rows.
template <typename Geometry, bool Masked>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_batch_kernel(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                               const std::int32_t* positions,
                                               PagedKVBatchMetadata<Masked> metadata,
                                               std::uint8_t* cache_k, std::uint8_t* cache_v,
                                               __half* scale_k, __half* scale_v,
                                               std::int32_t width) {
    const int batch = blockIdx.z;
    metadata.table_rows += batch;
    if constexpr (Masked) metadata.valid_columns += batch;
    const int tokens = metadata.valid_tokens(width);
    const int unit   = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (unit >= tokens * Geometry::KVHeads) return;
    const int token         = unit / Geometry::KVHeads;
    const int kv_head       = unit % Geometry::KVHeads;
    const int lane          = threadIdx.x & 31;
    const auto input_offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
    const int position      = positions[batch * width] + token;
    const auto* table       = metadata.block_table();
    int page                = lane == 0 ? paged_kv_physical_page(table, position) : 0;
    page                    = __shfl_sync(0xffffffffU, page, 0);
    kv_cache_append_full_fp8_row<Geometry>(k + input_offset, v + input_offset, cache_k, cache_v,
                                           scale_k, scale_v, token, kv_head, page,
                                           position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_page_kernel(const __nv_bfloat16* __restrict__ k,
                                              const __nv_bfloat16* __restrict__ v,
                                              const std::int32_t* __restrict__ positions,
                                              Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                              std::uint8_t* __restrict__ cache_v,
                                              __half* __restrict__ scale_k,
                                              __half* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int tile_delta        = static_cast<int>(blockIdx.x);
    const int base_position     = positions[0];
    const int tile_position     = (base_position / TokensPerTile + tile_delta) * TokensPerTile;
    const int logical_page      = tile_position >> kPagedKVPageShift;
    const int token_begin       = max(0, tile_position - base_position);
    const int token_end         = min(tokens, tile_position + TokensPerTile - base_position);
    if (token_begin >= token_end) return;

    const int token = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? block_table[logical_page] : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    const int position              = base_position + token;
    kv_cache_append_full_fp8_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                           physical_page, position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata, bool PackedValues = false, bool PackedKeys = false,
          bool MultiBatch = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_i8_kernel(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        const std::int32_t* __restrict__ positions,
                                        Metadata metadata, std::int8_t* __restrict__ cache_k,
                                        std::int8_t* __restrict__ cache_v,
                                        __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                                        std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = 8;
    constexpr unsigned FullMask = 0xffffffffu;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int page                        = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    const int page_off              = position & kPagedKVPageMask;
    page                            = __shfl_sync(FullMask, page, 0);

    float k_values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        k_values[r] =
            __bfloat162float(k[kv_cache_int8_quant_src_index<Geometry>(kv_head, d, token)]);
    }
    normalized_hadamard_d256_inplace(k_values, lane);

#pragma unroll
    for (int group = 0; group < kKVCacheInt8Groups; ++group) {
        const int d0                 = group * kKVCacheInt8Group + lane;
        const int d1                 = d0 + 32;
        const float k0               = k_values[2 * group];
        const float k1               = k_values[2 * group + 1];
        const std::int64_t src0      = kv_cache_int8_quant_src_index<Geometry>(kv_head, d0, token);
        const std::int64_t src1      = kv_cache_int8_quant_src_index<Geometry>(kv_head, d1, token);
        const float v0               = __bfloat162float(v[src0]);
        const float v1               = __bfloat162float(v[src1]);
        kv_cache_i8_family_store_key_group<Geometry, PackedKeys>(cache_k, scale_k, page, kv_head,
                                                                  group, page_off, lane, k0, k1);
        kv_cache_i8_family_store_value_group<Geometry, PackedValues>(
            cache_v, scale_v, page, kv_head, group, page_off, lane, v0, v1);
    }
}

// PackedValues selects the rk8v4 value coding: two signed 4-bit codes per byte in a half-width V
// plane. The key path is identical in both instantiations, so a cache written by either is
// consumable by the same rotated-INT8 key reader. PackedKeys selects the rk4v4 Lloyd-Max key
// coding instead (see kv_cache_i8_family_store_key_group).
template <typename Geometry, typename Metadata, bool PackedValues = false, bool PackedKeys = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_i8_page_kernel(const __nv_bfloat16* __restrict__ k,
                                             const __nv_bfloat16* __restrict__ v,
                                             const std::int32_t* __restrict__ positions,
                                             Metadata metadata, std::int8_t* __restrict__ cache_k,
                                             std::int8_t* __restrict__ cache_v,
                                             __half* __restrict__ scale_k,
                                             __half* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffu;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int tile_delta        = static_cast<int>(blockIdx.x);
    const int base_position     = positions[0];
    const int tile_position     = (base_position / TokensPerTile + tile_delta) * TokensPerTile;
    const int logical_page      = tile_position >> kPagedKVPageShift;
    const int token_begin       = max(0, tile_position - base_position);
    const int token_end         = min(tokens, tile_position + TokensPerTile - base_position);
    if (token_begin >= token_end) return;

    const int token = token_begin + warp;
    if (token >= token_end) return;

    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? block_table[logical_page] : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);

    const int position = base_position + token;
    const int page_off = position & kPagedKVPageMask;

    float k_values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        k_values[r] =
            __bfloat162float(k[kv_cache_int8_quant_src_index<Geometry>(kv_head, d, token)]);
    }
    normalized_hadamard_d256_inplace(k_values, lane);

#pragma unroll
    for (int group = 0; group < kKVCacheInt8Groups; ++group) {
        const int d0                 = group * kKVCacheInt8Group + lane;
        const int d1                 = d0 + 32;
        const float k0               = k_values[2 * group];
        const float k1               = k_values[2 * group + 1];
        const std::int64_t src0      = kv_cache_int8_quant_src_index<Geometry>(kv_head, d0, token);
        const std::int64_t src1      = kv_cache_int8_quant_src_index<Geometry>(kv_head, d1, token);
        const float v0               = __bfloat162float(v[src0]);
        const float v1               = __bfloat162float(v[src1]);
        kv_cache_i8_family_store_key_group<Geometry, PackedKeys>(
            cache_k, scale_k, physical_page, kv_head, group, page_off, lane, k0, k1);
        kv_cache_i8_family_store_value_group<Geometry, PackedValues>(
            cache_v, scale_v, physical_page, kv_head, group, page_off, lane, v0, v1);
    }
}

// k8i4 append (D128 only): one warp per (token, KV head); each lane owns 4 dims. Keys are plain
// INT8 over group-64 scales (16 lanes per group), values packed signed INT4 over group-32
// scales (8 lanes per group). Values are stored in the normalized-Hadamard basis, which spreads
// each row's outliers over its groups; the readers score against plain keys and rotate the
// attention output back once.
template <typename Geometry, typename Metadata, bool MultiBatch = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_k8i4_kernel(const __nv_bfloat16* __restrict__ k,
                                          const __nv_bfloat16* __restrict__ v,
                                          const std::int32_t* __restrict__ positions,
                                          Metadata metadata, std::int8_t* __restrict__ cache_k,
                                          std::uint8_t* __restrict__ cache_v,
                                          __half* __restrict__ scale_k,
                                          __half* __restrict__ scale_v, std::int32_t width) {
    static_assert(Geometry::kHeadDim == 128 && Geometry::KVHeads == 2,
                  "k8i4 append is registered only for the D128/Kv2 geometry");
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset =
            static_cast<std::int64_t>(batch) * width * Geometry::kHeadDim * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int D             = Geometry::kHeadDim;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * 8 + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;
    const int kv_head = unit % Geometry::KVHeads;
    const int token   = unit / Geometry::KVHeads;
    const int position = positions[token];
    const std::int32_t* block_table = metadata.block_table();
    int page = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    page     = __shfl_sync(FullMask, page, 0);
    const int slot = position & kPagedKVPageMask;
    const int d0   = lane * 4;
    { // Keys: INT8, group 64 (lanes 0-15 / 16-31).
        const __nv_bfloat16* base = k + d0 + D * (kv_head + Geometry::KVHeads * token);
        float x[4];
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = __bfloat162float(base[j]);
            amax = fmaxf(amax, fabsf(x[j]));
        }
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(FullMask, amax, off));
        const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
        std::uint32_t packed = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = max(-127, min(127, static_cast<int>(rintf(x[j] * inv))));
            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(code)) << (8 * j);
        }
        *reinterpret_cast<std::uint32_t*>(
            cache_k + paged_kv_element_offset<D, Geometry::KVHeads>(page, kv_head, slot, d0)) = packed;
        if (lane == 0 || lane == 16) {
            scale_k[paged_kv_element_offset<D / 64, Geometry::KVHeads>(page, kv_head, slot, lane >> 4)] =
                __float2half(amax * (1.0F / 127.0F));
        }
    }
    { // Values: packed INT4, group 32 (8 lanes per group).
        const __nv_bfloat16* base = v + d0 + D * (kv_head + Geometry::KVHeads * token);
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(base[j]);
        normalized_hadamard_d128_inplace(x, lane);
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(x[j]));
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(FullMask, amax, off));
        const float inv = amax > 0.0F ? 7.0F / amax : 0.0F;
        unsigned packed = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = max(-7, min(7, static_cast<int>(rintf(x[j] * inv))));
            packed |= static_cast<unsigned>(code & 0xF) << (4 * j);
        }
        *reinterpret_cast<std::uint16_t*>(
            cache_v + paged_kv_element_offset<D / 2, Geometry::KVHeads>(page, kv_head, slot, d0 / 2)) =
            static_cast<std::uint16_t>(packed);
        if ((lane & 7) == 0) {
            scale_v[paged_kv_element_offset<D / 32, Geometry::KVHeads>(page, kv_head, slot, lane >> 3)] =
                __float2half(amax * (1.0F / 7.0F));
        }
    }
}

// rk4v4 append (D128/H32/Kv2 only): one warp per (token, KV head). Keys are normalized-H128
// rotated, encoded as Lloyd-Max G64 indices packed two per byte; values are raw (not rotated)
// packed signed-INT4 G32 codes. The Y = H128 K basis is undone in the attention readers by
// rotating Q with the same H128 (H128 is symmetric and orthonormal), so the score scale stays
// the decoder's.
template <typename Geometry, typename Metadata, bool MultiBatch = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_rk4v4_d128_kernel(const __nv_bfloat16* __restrict__ k,
                                                const __nv_bfloat16* __restrict__ v,
                                                const std::int32_t* __restrict__ positions,
                                                Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                                std::uint8_t* __restrict__ cache_v,
                                                __half* __restrict__ scale_k,
                                                __half* __restrict__ scale_v, std::int32_t width) {
    static_assert(Geometry::kHeadDim == 128 && Geometry::KVHeads == 2,
                  "rk4v4 append is registered only for the D128/Kv2 geometry");
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset =
            static_cast<std::int64_t>(batch) * width * Geometry::kHeadDim * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int D             = Geometry::kHeadDim;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * 8 + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;
    const int kv_head  = unit % Geometry::KVHeads;
    const int token    = unit / Geometry::KVHeads;
    const int position = positions[token];
    const std::int32_t* block_table = metadata.block_table();
    int page = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    page     = __shfl_sync(FullMask, page, 0);
    const int slot = position & kPagedKVPageMask;
    const __nv_bfloat16* k_base = k + D * (kv_head + Geometry::KVHeads * token);
    const __nv_bfloat16* v_base = v + D * (kv_head + Geometry::KVHeads * token);

    float kv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) kv[r] = __bfloat162float(k_base[lane + 32 * r]);
    normalized_hadamard_d128_strided_inplace(kv, lane);
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        const auto encoded = kv_cache_lloyd4_encode_group(kv[2 * group], kv[2 * group + 1]);
        const int partner0 = __shfl_down_sync(FullMask, encoded.index0, 1);
        const int partner1 = __shfl_down_sync(FullMask, encoded.index1, 1);
        if ((lane & 1) == 0) {
            const int packed0 = group * 32 + (lane >> 1);
            cache_k[paged_kv_element_offset<D / 2, Geometry::KVHeads>(page, kv_head, slot,
                                                                         packed0)] =
                static_cast<std::uint8_t>((encoded.index0 & 0xF) | ((partner0 & 0xF) << 4));
            cache_k[paged_kv_element_offset<D / 2, Geometry::KVHeads>(page, kv_head, slot,
                                                                         packed0 + 16)] =
                static_cast<std::uint8_t>((encoded.index1 & 0xF) | ((partner1 & 0xF) << 4));
        }
        if (lane == 0) {
            scale_k[paged_kv_element_offset<D / 64, Geometry::KVHeads>(page, kv_head, slot,
                                                                         group)] = encoded.scale;
        }
    }

#pragma unroll
    for (int group = 0; group < 4; ++group) {
        const float value = __bfloat162float(v_base[lane + 32 * group]);
        float amax        = fabsf(value);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(FullMask, amax, off));
        const auto q = kv_cache_int4_quant_params(amax);
        const std::int8_t code = kv_cache_int4_quant_code(value, q.inverse_scale);
        const int partner      = __shfl_down_sync(FullMask, static_cast<int>(code), 1);
        if ((lane & 1) == 0) {
            const int packed_dim = group * 16 + (lane >> 1);
            cache_v[paged_kv_element_offset<D / 2, Geometry::KVHeads>(page, kv_head, slot,
                                                                         packed_dim)] =
                kv_cache_int4_pack(code, static_cast<std::int8_t>(partner));
        }
        if (lane == 0) {
            scale_v[paged_kv_element_offset<D / 32, Geometry::KVHeads>(page, kv_head, slot,
                                                                         group)] = q.scale;
        }
    }
}

inline constexpr int kKVCacheAppendPrefixHeadDim = 128;
inline constexpr int kKVCacheAppendPrefixHeads   = 8;
inline constexpr int kKVCacheAppendPrefixPage    = 64;

__device__ __forceinline__ void kv_cache_append_prefix_copy_cyclic_unit(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ cache_k, __nv_bfloat16* __restrict__ cache_v, int token,
    int unit_in_token,
    int slot, int padded_capacity) {
    constexpr int ElementsPerUnit = 8;
    constexpr int UnitsPerHead    = kKVCacheAppendPrefixHeadDim / ElementsPerUnit;
    const int kv_head             = unit_in_token / UnitsPerHead;
    const int d                   = (unit_in_token - kv_head * UnitsPerHead) * ElementsPerUnit;
    const std::int64_t src =
        static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kKVCacheAppendPrefixHeadDim) *
                                           (kv_head + kKVCacheAppendPrefixHeads * token);
    const std::int64_t dst = static_cast<std::int64_t>(d) +
                             static_cast<std::int64_t>(kKVCacheAppendPrefixHeadDim) *
                                 (slot + static_cast<std::int64_t>(padded_capacity) * kv_head);

    const int4 key   = *reinterpret_cast<const int4*>(&k[src]);
    const int4 value = *reinterpret_cast<const int4*>(&v[src]);
    *reinterpret_cast<int4*>(&cache_k[dst]) = key;
    *reinterpret_cast<int4*>(&cache_v[dst]) = value;
}

template <int Heads>
__device__ __forceinline__ void kv_cache_append_prefix_copy_paged_unit(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ cache_k, __nv_bfloat16* __restrict__ cache_v, int token,
    int unit_in_token,
    int page_offset, int physical_page, int physical_pages) {
    constexpr int ElementsPerUnit = 16;
    constexpr int UnitsPerHead    = kKVCacheAppendPrefixHeadDim / ElementsPerUnit;
    const int kv_head             = unit_in_token / UnitsPerHead;
    const int d                   = (unit_in_token - kv_head * UnitsPerHead) * ElementsPerUnit;
    const std::int64_t src =
        static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kKVCacheAppendPrefixHeadDim) *
                                           (kv_head + Heads * token);
    const std::int64_t dst =
        static_cast<std::int64_t>(d) +
        static_cast<std::int64_t>(kKVCacheAppendPrefixHeadDim) *
            (page_offset + kKVCacheAppendPrefixPage * (physical_page + physical_pages * kv_head));

    const int4 k0 = *reinterpret_cast<const int4*>(&k[src]);
    const int4 v0 = *reinterpret_cast<const int4*>(&v[src]);
    *reinterpret_cast<int4*>(&cache_k[dst]) = k0;
    *reinterpret_cast<int4*>(&cache_v[dst]) = v0;
    const int4 k1                           = *reinterpret_cast<const int4*>(&k[src + 8]);
    const int4 v1 = *reinterpret_cast<const int4*>(&v[src + 8]);
    *reinterpret_cast<int4*>(&cache_k[dst + 8]) = k1;
    *reinterpret_cast<int4*>(&cache_v[dst + 8]) = v1;
}

template <int Capacity, int Threads>
__global__ void kv_cache_append_prefix_cyclic_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ lanes, __nv_bfloat16* __restrict__ cache_k,
    __nv_bfloat16* __restrict__ cache_v, int min_count, int max_count, int width, int padded_capacity) {
    static_assert(Capacity == 2048 || Capacity == 4096);
    static_assert((Capacity & (Capacity - 1)) == 0);
    constexpr int UnitsPerToken = kKVCacheAppendPrefixHeads * kKVCacheAppendPrefixHeadDim / 8;
    const int unit              = static_cast<int>(blockIdx.x) * Threads + threadIdx.x;
    const int token             = unit / UnitsPerToken;
    const int unit_in_token     = unit % UnitsPerToken;
    const int batch             = static_cast<int>(blockIdx.y);
    const int count             = counts[batch];
    if (count < min_count || count > max_count || token >= count) return;

    constexpr std::int64_t ElementsPerToken =
        kKVCacheAppendPrefixHeadDim * kKVCacheAppendPrefixHeads;
    const std::int64_t input_offset = ElementsPerToken * width * batch;
    const std::int64_t cache_offset =
        ElementsPerToken * static_cast<std::int64_t>(padded_capacity) * lanes[batch];
    k += input_offset;
    v += input_offset;
    positions += static_cast<std::int64_t>(width) * batch;
    cache_k += cache_offset;
    cache_v += cache_offset;

    const int position = positions[token];
    const int slot     = position & (Capacity - 1);
    kv_cache_append_prefix_copy_cyclic_unit(k, v, cache_k, cache_v, token, unit_in_token, slot,
                                            padded_capacity);
}

template <int Heads>
__global__ void kv_cache_append_prefix_paged_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ table_rows, __nv_bfloat16* __restrict__ cache_k,
    __nv_bfloat16* __restrict__ cache_v, const std::int32_t* __restrict__ block_tables,
    int physical_pages,
    int logical_pages, int min_count, int max_count, int width) {
    constexpr int UnitsPerToken  = Heads * 8;
    constexpr int TokensPerBlock = 256 / UnitsPerToken;
    static_assert(TokensPerBlock * UnitsPerToken == 256);
    const int batch = static_cast<int>(blockIdx.y);
    const int count = counts[batch];
    if (count < min_count || count > max_count) return;

    constexpr std::int64_t ElementsPerToken =
        kKVCacheAppendPrefixHeadDim * Heads;
    const std::int64_t input_offset = ElementsPerToken * width * batch;
    k += input_offset;
    v += input_offset;
    positions += static_cast<std::int64_t>(width) * batch;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(logical_pages) * table_rows[batch];

    const int local         = static_cast<int>(threadIdx.x);
    const int local_token   = local / UnitsPerToken;
    const int unit_in_token = local - local_token * UnitsPerToken;
    // D128/H2 packs two tokens per warp. Each needs its own position and page.
    constexpr int Group = Heads == 2 ? 16 : 32;
    const int lane = local % Group;
    const int token         = static_cast<int>(blockIdx.x) * TokensPerBlock + local_token;
    int position            = 0;
    int physical_page       = 0;
    if (lane == 0 && token < count) {
        position      = positions[token];
        physical_page = block_table[position >> 6];
    }
    position      = __shfl_sync(0xffffffffu, position, 0, Group);
    physical_page = __shfl_sync(0xffffffffu, physical_page, 0, Group);
    if (token < count) {
        kv_cache_append_prefix_copy_paged_unit<Heads>(k, v, cache_k, cache_v, token, unit_in_token,
                                               position & (kKVCacheAppendPrefixPage - 1),
                                               physical_page, physical_pages);
    }
}

} // namespace ninfer::ops
