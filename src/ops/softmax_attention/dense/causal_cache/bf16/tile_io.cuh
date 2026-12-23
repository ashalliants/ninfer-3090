#pragma once
#include "ops/softmax_attention/common/causal_tile_io.cuh"

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/schedule.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/operands.h"

namespace ninfer::ops::detail {

template <class G>
__device__ __forceinline__ std::int64_t bf16_kv_cache_index(int page, int head, int d, int offset) {
    return paged_kv_element_offset<G::kHeadDim, G::KVHeads>(page, head, offset, d);
}

// Stage one [Bc, D] K or V tile from the per-kv-head contiguous cache into the
// swizzled smem buffer. Keys beyond max_query_abs (which the causal mask always
// drops) are zeroed so the padded/uninitialized cache tail never feeds NaNs into
// the tensor cores. Mirrors FA's predicated K/V cp.async + Clear_OOB path.
//
// Windowed: keys below min_key (the tile's smallest window start) are zeroed the same way, so a
// key tile that straddles a window start reads no row outside every query's window.
template <typename Geometry, class Schedule, bool Windowed = false, typename Element>
__device__ __forceinline__ void bf16_kv_stage_tile(Element* dst, const Element* cache, int kv_head,
                                                   int k0, int max_query_abs, int physical_page,
                                                   int tid, int min_key = 0) {
    constexpr int D         = Geometry::kHeadDim;
    constexpr int Bc        = Schedule::kKeyRows;
    constexpr int Threads   = Schedule::kThreads;
    constexpr int VecPerRow = D / 8; // 8 two-byte elements per 16B cp.async
    const bool full_tile    = (k0 + Bc - 1) <= max_query_abs && (!Windowed || k0 >= min_key);
    // Block base pointer computed once (int64); per-element offsets stay 32-bit.
    const Element* cache_block =
        cache + paged_kv_element_offset<Geometry::kHeadDim, Geometry::KVHeads>(
                    physical_page, kv_head, k0 & kPagedKVPageMask, 0);
    if (full_tile) {
#pragma unroll
        for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
            const int key_l = chunk / VecPerRow;       // / VecPerRow
            const int d     = (chunk % VecPerRow) * 8; // feature offset
            Element* p      = &dst[key_l * D + causal_swizzle(key_l, d)];
            cp_async<16, Cache::cg>(p, &cache_block[key_l * D + d]);
        }
    } else {
#pragma unroll
        for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
            const int key_l = chunk / VecPerRow;       // / VecPerRow
            const int d     = (chunk % VecPerRow) * 8; // feature offset
            Element* p      = &dst[key_l * D + causal_swizzle(key_l, d)];
            if ((k0 + key_l) <= max_query_abs && (!Windowed || k0 + key_l >= min_key)) {
                cp_async<16, Cache::cg>(p, &cache_block[key_l * D + d]);
            } else {
                store_vec(p, make_int4(0, 0, 0, 0));
            }
        }
    }
}

// INT8 keys (group 64): one 16-wide chunk of codes scaled by its group's FP16 scale, stored
// as two swizzled 8-wide BF16 chunks. Synchronous loads + smem stores; the callers'
// cp_wait/__syncthreads points publish the tile exactly as for the cp.async BF16 path.
__device__ __forceinline__ void i8_kv_dequant16(__nv_bfloat16* dst0, __nv_bfloat16* dst1,
                                                const std::int8_t* codes, float scale) {
    const int4 packed = load_vec<int4>(codes);
    const unsigned words[4] = {static_cast<unsigned>(packed.x), static_cast<unsigned>(packed.y),
                               static_cast<unsigned>(packed.z), static_cast<unsigned>(packed.w)};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        __nv_bfloat16 out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx   = half * 8 + j;
            const auto byte = static_cast<std::uint8_t>(words[idx >> 2] >> ((idx & 3) * 8));
            const float v   = static_cast<float>(static_cast<std::int8_t>(byte)) * scale;
            out[j]          = __float2bfloat16_rn(v);
        }
        store_vec(reinterpret_cast<int4*>(half == 0 ? dst0 : dst1), load_vec<int4>(out));
    }
}

// Packed INT4 values (group 32): 16 codes are 8 bytes (two per byte, low nibble = even dim,
// signed symmetric) over one group-32 scale.
__device__ __forceinline__ void i4_kv_dequant16(__nv_bfloat16* dst0, __nv_bfloat16* dst1,
                                                const std::int8_t* codes, float scale) {
    const uint2 packed = *reinterpret_cast<const uint2*>(codes);
    const unsigned words[2] = {packed.x, packed.y};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        __nv_bfloat16 out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned nib = (words[half] >> (4 * j)) & 0xFu;
            out[j] = __float2bfloat16_rn(static_cast<float>(static_cast<int>(nib ^ 8u) - 8) * scale);
        }
        store_vec(reinterpret_cast<int4*>(half == 0 ? dst0 : dst1), load_vec<int4>(out));
    }
}

// Dequantizing stage of bf16_kv_stage_tile: rows outside [min_key, max_query_abs] are zeroed
// the same way (min_key is the tile's smallest window start, 0 unless Windowed).
template <typename Geometry, class Schedule, int Bits = 8, bool Windowed = false>
__device__ __forceinline__ void bf16_kv_stage_tile_i8(__nv_bfloat16* dst, const std::int8_t* codes,
                                                      const __half* scales, int kv_head, int k0,
                                                      int max_query_abs, int physical_page, int tid,
                                                      int min_key = 0) {
    constexpr int D         = Geometry::kHeadDim;
    constexpr int Bc        = Schedule::kKeyRows;
    constexpr int Threads   = Schedule::kThreads;
    constexpr int VecPerRow = D / 16; // 16 codes per chunk
    constexpr int RowBytes  = Bits == 4 ? D / 2 : D;
    constexpr int Group     = Bits == 4 ? 32 : 64;
    const std::int8_t* cache_block =
        codes + paged_kv_element_offset<RowBytes, Geometry::KVHeads>(physical_page, kv_head,
                                                                     k0 & kPagedKVPageMask, 0);
#pragma unroll
    for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
        const int key_l = chunk / VecPerRow;
        const int d     = (chunk % VecPerRow) * 16;
        __nv_bfloat16* p0 = &dst[key_l * D + causal_swizzle(key_l, d)];
        __nv_bfloat16* p1 = &dst[key_l * D + causal_swizzle(key_l, d + 8)];
        const int key = k0 + key_l;
        if (key <= max_query_abs && (!Windowed || key >= min_key)) {
            const int slot = key & kPagedKVPageMask;
            const float sc = __half2float(scales[paged_kv_element_offset<D / Group, Geometry::KVHeads>(
                physical_page, kv_head, slot, d / Group)]);
            if constexpr (Bits == 4) {
                i4_kv_dequant16(p0, p1, cache_block + key_l * RowBytes + d / 2, sc);
            } else {
                i8_kv_dequant16(p0, p1, cache_block + key_l * D + d, sc);
            }
        } else {
            store_vec(reinterpret_cast<int4*>(p0), make_int4(0, 0, 0, 0));
            store_vec(reinterpret_cast<int4*>(p1), make_int4(0, 0, 0, 0));
        }
    }
}

} // namespace ninfer::ops::detail
