#pragma once
#include "ops/softmax_attention/common/causal_tile_io.cuh"

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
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
// Values are packed directly from the register words into bf16x2 stores (no local array, so
// the wide grouped tiles compile without spilling).
__device__ __forceinline__ std::uint32_t i8_kv_pair(std::uint32_t word, int shift0, int shift1,
                                                    float scale) {
    const int lo = static_cast<int>(static_cast<std::int8_t>((word >> shift0) & 0xffu));
    const int hi = static_cast<int>(static_cast<std::int8_t>((word >> shift1) & 0xffu));
    return pack_bf16x2(static_cast<float>(lo) * scale, static_cast<float>(hi) * scale);
}

__device__ __forceinline__ std::uint32_t i4_kv_pair(std::uint32_t word, int shift, float scale) {
    const unsigned byte = (word >> shift) & 0xffu;
    const int lo        = static_cast<int>((byte & 0x0fu) ^ 8u) - 8;
    const int hi        = static_cast<int>(((byte >> 4) & 0x0fu) ^ 8u) - 8;
    return pack_bf16x2(static_cast<float>(lo) * scale, static_cast<float>(hi) * scale);
}

__device__ __forceinline__ void i8_kv_dequant16(__nv_bfloat16* dst0, __nv_bfloat16* dst1,
                                                const std::int8_t* codes, float scale) {
    const int4 packed = load_vec<int4>(codes);
    const std::uint32_t words[4] = {static_cast<std::uint32_t>(packed.x),
                                    static_cast<std::uint32_t>(packed.y),
                                    static_cast<std::uint32_t>(packed.z),
                                    static_cast<std::uint32_t>(packed.w)};
    const int4 lo = make_int4(static_cast<int>(i8_kv_pair(words[0], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[0], 16, 24, scale)),
                              static_cast<int>(i8_kv_pair(words[1], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[1], 16, 24, scale)));
    const int4 hi = make_int4(static_cast<int>(i8_kv_pair(words[2], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[2], 16, 24, scale)),
                              static_cast<int>(i8_kv_pair(words[3], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[3], 16, 24, scale)));
    store_vec(reinterpret_cast<int4*>(dst0), lo);
    store_vec(reinterpret_cast<int4*>(dst1), hi);
}

// Packed INT4 values (group 32): 16 codes are 8 bytes (two per byte, low nibble = even dim,
// signed symmetric) over one group-32 scale.
__device__ __forceinline__ void i4_kv_dequant16(__nv_bfloat16* dst0, __nv_bfloat16* dst1,
                                                const std::int8_t* codes, float scale) {
    const uint2 packed = *reinterpret_cast<const uint2*>(codes);
    const int4 lo = make_int4(static_cast<int>(i4_kv_pair(packed.x, 0, scale)),
                              static_cast<int>(i4_kv_pair(packed.x, 8, scale)),
                              static_cast<int>(i4_kv_pair(packed.x, 16, scale)),
                              static_cast<int>(i4_kv_pair(packed.x, 24, scale)));
    const int4 hi = make_int4(static_cast<int>(i4_kv_pair(packed.y, 0, scale)),
                              static_cast<int>(i4_kv_pair(packed.y, 8, scale)),
                              static_cast<int>(i4_kv_pair(packed.y, 16, scale)),
                              static_cast<int>(i4_kv_pair(packed.y, 24, scale)));
    store_vec(reinterpret_cast<int4*>(dst0), lo);
    store_vec(reinterpret_cast<int4*>(dst1), hi);
}

// Packed Lloyd-Max 4-bit keys (group 64): 16 codes are 8 bytes (two indices per byte, low
// nibble = even dimension), expanded through the Lloyd-Max table to signed INT8 codes.
__device__ __forceinline__ void rloy4_kv_dequant16(__nv_bfloat16* dst0, __nv_bfloat16* dst1,
                                                   const std::int8_t* codes, float scale) {
    const uint2 packed  = load_vec<uint2>(codes);
    const int4 expanded = kv_cache_lloyd4_expand16(packed);
    const std::uint32_t words[4] = {static_cast<std::uint32_t>(expanded.x),
                                    static_cast<std::uint32_t>(expanded.y),
                                    static_cast<std::uint32_t>(expanded.z),
                                    static_cast<std::uint32_t>(expanded.w)};
    const int4 lo = make_int4(static_cast<int>(i8_kv_pair(words[0], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[0], 16, 24, scale)),
                              static_cast<int>(i8_kv_pair(words[1], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[1], 16, 24, scale)));
    const int4 hi = make_int4(static_cast<int>(i8_kv_pair(words[2], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[2], 16, 24, scale)),
                              static_cast<int>(i8_kv_pair(words[3], 0, 8, scale)),
                              static_cast<int>(i8_kv_pair(words[3], 16, 24, scale)));
    store_vec(reinterpret_cast<int4*>(dst0), lo);
    store_vec(reinterpret_cast<int4*>(dst1), hi);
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

template <typename Geometry, class Schedule, int Quantized, bool Key, bool Windowed = false>
__device__ __forceinline__ void bf16_kv_stage_tile_quant(
    __nv_bfloat16* dst, const std::int8_t* codes, const __half* scales, int kv_head, int k0,
    int max_query_abs, int physical_page, int tid, int min_key = 0) {
    if constexpr (Quantized == kQuantizedK8I4Code) {
        bf16_kv_stage_tile_i8<Geometry, Schedule, Key ? 8 : 4, Windowed>(
            dst, codes, scales, kv_head, k0, max_query_abs, physical_page, tid, min_key);
    } else if constexpr (Quantized == kQuantizedRk4V4Code) {
        constexpr int D         = Geometry::kHeadDim;
        constexpr int Bc        = Schedule::kKeyRows;
        constexpr int Threads   = Schedule::kThreads;
        constexpr int VecPerRow = D / 16;
        constexpr int RowBytes  = D / 2;
        constexpr int Group     = Key ? 64 : 32;
        const std::int8_t* cache_block =
            codes + paged_kv_element_offset<RowBytes, Geometry::KVHeads>(
                        physical_page, kv_head, k0 & kPagedKVPageMask, 0);
        const __half* scale_block =
            scales + paged_kv_element_offset<D / Group, Geometry::KVHeads>(
                         physical_page, kv_head, k0 & kPagedKVPageMask, 0);
#pragma unroll
        for (int chunk = tid; chunk < Bc * VecPerRow; chunk += Threads) {
            const int row = chunk / VecPerRow;
            const int d   = (chunk % VecPerRow) * 16;
            auto* p0      = dst + row * D + causal_swizzle(row, d);
            auto* p1      = dst + row * D + causal_swizzle(row, d + 8);
            const int key = k0 + row;
            if (key <= max_query_abs && (!Windowed || key >= min_key)) {
                const float sc = __half2float(scale_block[row * (D / Group) + d / Group]);
                if constexpr (Key) {
                    rloy4_kv_dequant16(p0, p1, cache_block + row * RowBytes + d / 2, sc);
                } else {
                    i4_kv_dequant16(p0, p1, cache_block + row * RowBytes + d / 2, sc);
                }
            } else {
                store_vec(reinterpret_cast<int4*>(p0), make_int4(0, 0, 0, 0));
                store_vec(reinterpret_cast<int4*>(p1), make_int4(0, 0, 0, 0));
            }
        }
    } else {
        static_assert(Quantized != 0, "bf16_kv_stage_tile_quant needs a quantized route");
    }
}

} // namespace ninfer::ops::detail
