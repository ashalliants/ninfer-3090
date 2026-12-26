#pragma once

#include "ops/common/smem_limit.h"
#include "ops/kv_cache/hadamard_d128.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/epilogue.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"

#include <type_traits>

namespace ninfer::ops::detail {

// rk4v4 grouped decode stores the raw packed K/V codes and scales of one key tile in a staging
// buffer that the next tile is prefetched into while the current tile runs its MMA/softmax
// work. Per key: K codes 64 B, V codes 64 B, K scores 2 halves (4 B), V scales 4 halves (8 B).
template <class G, class S>
struct alignas(16) Bf16KvGroupedQuantizedStorage : Bf16KvGroupedStorage<G, S> {
    static constexpr int kKeyBytes = G::kHeadDim / 2;
    static constexpr int kValueBytes = G::kHeadDim / 2;
    static constexpr int kKeyScaleBytes = (G::kHeadDim / 64) * 2;
    static constexpr int kValueScaleBytes = (G::kHeadDim / 32) * 2;
    static constexpr int kPrefetchBytes =
        S::kKeyRows * (kKeyBytes + kValueBytes + kKeyScaleBytes + kValueScaleBytes);
    alignas(16) unsigned char prefetch[kPrefetchBytes];
};

template <class G, class S, bool Windowed>
__device__ __forceinline__ void bf16_kv_prefetch_grouped_rk4v4(
    unsigned char* raw, const std::int8_t* k_codes, const std::int8_t* v_codes,
    const __half* k_scales, const __half* v_scales, int page, int head, int begin, int end,
    int lower, int tid) {
    constexpr int D = G::kHeadDim, N = S::kKeyRows, Threads = S::kThreads;
    auto* rk = reinterpret_cast<std::int8_t*>(raw);
    auto* rv = rk + N * (D / 2);
    auto* rks = reinterpret_cast<__half*>(rv + N * (D / 2));
    auto* rvs = rks + N * (D / 64);
    constexpr int ChunksPerRow = (D / 2) / 16;
#pragma unroll 1
    for (int i = tid; i < N * ChunksPerRow; i += Threads) {
        const int row = i / ChunksPerRow;
        const int ch  = i % ChunksPerRow;
        const int key = begin + row;
        const int bytes = (key < end && (!Windowed || key >= lower)) ? 16 : 0;
        const int slot  = key & kPagedKVPageMask;
        const auto kbase = paged_kv_element_offset<D / 2, G::KVHeads>(page, head, slot, 0);
        const auto vbase = paged_kv_element_offset<D / 2, G::KVHeads>(page, head, slot, 0);
        cp_async_zfill<16>(rk + row * (D / 2) + ch * 16, k_codes + kbase + ch * 16, bytes);
        cp_async_zfill<16>(rv + row * (D / 2) + ch * 16, v_codes + vbase + ch * 16, bytes);
    }
#pragma unroll 1
    for (int i = tid; i < N; i += Threads) {
        const int key = begin + i;
        const bool ok = key < end && (!Windowed || key >= lower);
        const int slot  = key & kPagedKVPageMask;
        const auto kbase = paged_kv_element_offset<D / 64, G::KVHeads>(page, head, slot, 0);
        const auto vbase = paged_kv_element_offset<D / 32, G::KVHeads>(page, head, slot, 0);
        cp_async_zfill<4>(rks + i * (D / 64), k_scales + kbase, ok ? 4 : 0);
        cp_async_zfill<8>(rvs + i * (D / 32), v_scales + vbase, ok ? 8 : 0);
    }
}

template <class G, class S, bool Windowed>
__device__ __forceinline__ void bf16_kv_dequant_grouped_rk4v4(
    __nv_bfloat16* k_s, __nv_bfloat16* v_s, const unsigned char* raw, int begin, int end,
    int lower, int tid) {
    constexpr int D = G::kHeadDim, N = S::kKeyRows, Threads = S::kThreads;
    const auto* rk = reinterpret_cast<const std::int8_t*>(raw);
    const auto* rv = rk + N * (D / 2);
    const auto* rks = reinterpret_cast<const __half*>(rv + N * (D / 2));
    const auto* rvs = rks + N * (D / 64);
    constexpr int ChunksPerRow = D / 16;
#pragma unroll 1
    for (int i = tid; i < N * ChunksPerRow; i += Threads) {
        const int row = i / ChunksPerRow;
        const int d   = (i % ChunksPerRow) * 16;
        const int key = begin + row;
        auto* kd0     = k_s + row * D + causal_swizzle(row, d);
        auto* kd1     = k_s + row * D + causal_swizzle(row, d + 8);
        auto* vd0     = v_s + row * D + causal_swizzle(row, d);
        auto* vd1     = v_s + row * D + causal_swizzle(row, d + 8);
        if (key >= end || (Windowed && key < lower)) {
            store_vec(reinterpret_cast<int4*>(kd0), make_int4(0, 0, 0, 0));
            store_vec(reinterpret_cast<int4*>(kd1), make_int4(0, 0, 0, 0));
            store_vec(reinterpret_cast<int4*>(vd0), make_int4(0, 0, 0, 0));
            store_vec(reinterpret_cast<int4*>(vd1), make_int4(0, 0, 0, 0));
            continue;
        }
        const float ks = __half2float(rks[row * (D / 64) + d / 64]);
        const float vs = __half2float(rvs[row * (D / 32) + d / 32]);
        rloy4_kv_dequant16(kd0, kd1, rk + row * (D / 2) + d / 2, ks);
        i4_kv_dequant16(vd0, vd1, rv + row * (D / 2) + d / 2, vs);
    }
}


// Rows outside [lower, end) are staged as zero: no query of the tile sees them, and a zero row
// cannot carry a non-finite cache value into the P*V product (lower is 0 unless Windowed).
template <class G, class S, bool Windowed, class Input>
__device__ __forceinline__ void
bf16_kv_load_grouped_tile(__nv_bfloat16* key_tile, __nv_bfloat16* value_tile,
                          const __nv_bfloat16* keys, const __nv_bfloat16* values, Input input,
                          int page, int head, int begin, int end, int lower, int first_position,
                          int tid) {
    constexpr int D       = G::kHeadDim;
    const auto cache_base = bf16_kv_cache_index<G>(page, head, 0, begin & kPagedKVPageMask);
    // Small query tiles need enough outstanding loads to hide memory latency.
#pragma unroll 1
    for (int i = tid; i < S::kKeyRows * (D / 8); i += S::kThreads) {
        const int row = i / (D / 8), d = i % (D / 8) * 8, key = begin + row;
        const auto offset = row * D + causal_swizzle(row, d);
        auto* kd          = key_tile + offset;
        auto* vd          = value_tile + offset;
        if (key >= end || (Windowed && key < lower)) {
            store_vec(kd, make_int4(0, 0, 0, 0));
            store_vec(vd, make_int4(0, 0, 0, 0));
        } else {
            if constexpr (Input::writes_cache) {
                if (key >= first_position) {
                    const auto index = causal_new_index<G>(head, d, key - first_position);
                    cp_async<16>(kd, input.k + index);
                    // V is pure BF16 in the cache (this fork's KV-plane typing), staged raw.
                    store_vec(vd, load_vec<int4>(input.v + index));
                    continue;
                }
            }
            const auto index = cache_base + row * D + d;
            cp_async<16>(kd, keys + index);
            cp_async<16>(vd, values + index);
        }
    }
}

// k8i4 grouped-tile load: dequantize K and V tiles (see bf16_kv_stage_tile_i8). New keys are
// never read here: the quantized route appends via the standalone append kernel first and
// enters with a cached input, so every row comes from the cache planes.
template <class G, class S, int KBits, int VBits, bool Windowed>
__device__ __forceinline__ void
bf16_kv_load_grouped_tile_i8(__nv_bfloat16* key_tile, __nv_bfloat16* value_tile,
                             const std::int8_t* k_codes, const std::int8_t* v_codes,
                             const __half* k_scales, const __half* v_scales, int page, int head,
                             int begin, int end, int lower, int tid) {
    constexpr int D      = G::kHeadDim;
    constexpr int KRow   = KBits == 4 ? D / 2 : D, VRow = VBits == 4 ? D / 2 : D;
    constexpr int KGroup = KBits == 4 ? 32 : 64, VGroup = VBits == 4 ? 32 : 64;
    const auto k_base    = paged_kv_element_offset<KRow, G::KVHeads>(page, head, begin & kPagedKVPageMask, 0);
    const auto v_base    = paged_kv_element_offset<VRow, G::KVHeads>(page, head, begin & kPagedKVPageMask, 0);
#pragma unroll 1
    for (int i = tid; i < S::kKeyRows * (D / 16); i += S::kThreads) {
        const int row = i / (D / 16), d = i % (D / 16) * 16, key = begin + row;
        auto* kd      = key_tile + row * D + causal_swizzle(row, d);
        auto* kd2     = key_tile + row * D + causal_swizzle(row, d + 8);
        auto* vd      = value_tile + row * D + causal_swizzle(row, d);
        auto* vd2     = value_tile + row * D + causal_swizzle(row, d + 8);
        if (key >= end || (Windowed && key < lower)) {
            store_vec(reinterpret_cast<int4*>(kd), make_int4(0, 0, 0, 0));
            store_vec(reinterpret_cast<int4*>(kd2), make_int4(0, 0, 0, 0));
            store_vec(reinterpret_cast<int4*>(vd), make_int4(0, 0, 0, 0));
            store_vec(reinterpret_cast<int4*>(vd2), make_int4(0, 0, 0, 0));
        } else {
            const int slot = key & kPagedKVPageMask;
            const float ks = __half2float(k_scales[paged_kv_element_offset<D / KGroup, G::KVHeads>(
                page, head, slot, d / KGroup)]);
            const float vs = __half2float(v_scales[paged_kv_element_offset<D / VGroup, G::KVHeads>(
                page, head, slot, d / VGroup)]);
            if constexpr (KBits == 4) {
                i4_kv_dequant16(kd, kd2, k_codes + k_base + row * KRow + d / 2, ks);
            } else {
                i8_kv_dequant16(kd, kd2, k_codes + k_base + row * D + d, ks);
            }
            if constexpr (VBits == 4) {
                i4_kv_dequant16(vd, vd2, v_codes + v_base + row * VRow + d / 2, vs);
            } else {
                i8_kv_dequant16(vd, vd2, v_codes + v_base + row * D + d, vs);
            }
        }
    }
}

// Packed-query tiles and KV partitions are independent grid axes. Each KV row
// has one append owner; all query CTAs read new rows from the immutable inputs.
//
// Windowed: query position p sees keys [max(0, p - partition.sliding_window + 1), p]. The row's
// partition starts at its first query's window start (Bf16KvPartition::row_range), and each CTA
// starts at its own first query's window start, so key tiles before a window are never read.
//
// Tree verification (tree_masks non-null, one 64-bit mask per column): column j's new keys are the
// block columns i with bit i of tree_masks[j] set (its ancestors and itself) rather than every
// column up to j, and its depth, popcount - 1, places it at position positions[0] + depth for the
// window. A shallow column can sit at a later slot than its position, so each CTA starts at the
// block's first window instead of its own first query's.
template <class G, class S, bool MultiBatch, bool Masked, class Input, bool Windowed = false,
          int Quantized = 0>
__launch_bounds__(S::kLaunchBoundThreads, S::kMinBlocks) __global__
    void bf16_kv_grouped_mma_kernel(const __nv_bfloat16* q, Input input, const int* positions,
                                    typename Bf16KvCacheView<Input::writes_cache>::Key* cache_k,
                                    typename Bf16KvCacheView<Input::writes_cache>::Value* cache_v,
                                    const std::int8_t* cache_k_i8, const std::int8_t* cache_v_i8,
                                    const __half* cache_k_scales, const __half* cache_v_scales,
                                    const int* tables, const int* validity, const int* table_rows,
                                    int table_stride, int runtime_width, float scale,
                                    Bf16KvPartition partition, CausalPartialView partial,
                                    const unsigned long long* tree_masks) {
    const int width = S::kFixedWidth ? S::kFixedWidth : runtime_width;
    constexpr int D = G::kHeadDim, M = S::kQueryRows, N = S::kKeyRows;
    constexpr int NK = N / S::kWarpsKV, QKNt = NK / 8, QKKs = D / 16;
    constexpr int PVNt = D / 8, PVKs = NK / 16;
    using Storage = std::conditional_t<Quantized == kQuantizedRk4V4Code,
                                       Bf16KvGroupedQuantizedStorage<G, S>,
                                       Bf16KvGroupedStorage<G, S>>;
    static_assert(sizeof(Storage) <= kMaxDynamicSharedBytes);
    Storage* storage;
    if constexpr (sizeof(Storage) <= 48 * 1024) {
        __shared__ Storage fixed;
        storage = &fixed;
    } else {
        extern __shared__ __align__(16) unsigned char dynamic[];
        storage = reinterpret_cast<Storage*>(dynamic);
    }
    auto* k_s     = reinterpret_cast<__nv_bfloat16*>(storage->qkv);
    auto* v_s     = reinterpret_cast<__nv_bfloat16*>(storage->qkv + N * D);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_q = warp % S::kWarpsQ, warp_kv = warp / S::kWarpsQ;
    const int head  = S::kFixedWidth ? blockIdx.x : blockIdx.x % G::KVHeads;
    const int tile  = S::kFixedWidth ? 0 : blockIdx.x / G::KVHeads;
    const int split = blockIdx.y, batch = MultiBatch ? blockIdx.z : 0;
    const int row_begin = tile * M, packed_rows = width * G::GroupSize;
    // validity[batch] is caller-supplied and not bounds-checked by the public validator (only its
    // dtype/shape are), so clamp it here the same way PagedKVBatchMetadata::valid_tokens does for
    // the tiled path -- an out-of-range value would otherwise drive positions[live - 1] and the
    // KV-append loop below past the supplied position/K/V tensors.
    const int live = Masked ? min(max(validity[batch], 0), width) : width;
    q += static_cast<std::int64_t>(batch) * width * D * G::QHeads;
    positions += batch * width;
    if (tree_masks) tree_masks += batch * width;
    if constexpr (Input::writes_cache) {
        input.k += static_cast<std::int64_t>(batch) * width * D * G::KVHeads;
        input.v += static_cast<std::int64_t>(batch) * width * D * G::KVHeads;
    }
    {
        partial.acc +=
            static_cast<std::int64_t>(batch) * width * G::QHeads * D * partition.capacity;
        partial.maximum +=
            static_cast<std::int64_t>(batch) * width * G::QHeads * partition.capacity;
        partial.sum += static_cast<std::int64_t>(batch) * width * G::QHeads * partition.capacity;
    }
    const auto neutral = [&]() {
        for (int i = tid; i < M * (D / 2); i += S::kThreads) {
            const int row = row_begin + i / (D / 2), d = i % (D / 2) * 2;
            if (row < packed_rows) {
                const int token = row / G::GroupSize;
                const int h     = head * G::GroupSize + row % G::GroupSize;
                bf16_kv_store_pair<G, true>(partial, nullptr, h, token, d, width, split, 0.0f, 0.0f,
                                            -CUDART_INF_F, 0.0f);
            }
        }
    };
    if (row_begin >= live * G::GroupSize) return;
    const int first = positions[0];
    const auto range =
        Windowed ? partition.row_range(first, positions[live - 1])
                 : Bf16KvKeyRange{0, positions[live - 1] + 1};
    const auto work = partition.live(range.length);
    if (split >= work.splits) return;
    const int start     = range.begin + split * work.keys_per_split;
    const int stop      = min(range.begin + range.length, start + work.keys_per_split);
    const int table_row = table_rows ? table_rows[batch] : 0;
    const int* table    = tables + static_cast<std::int64_t>(table_row) * table_stride;
    // Quantized launches pre-append through the standalone kernel and enter cached, so the
    // fused BF16 append write (which would land in the code planes) never runs for them.
    if constexpr (Input::writes_cache && Quantized == 0) {
        if (tile == 0) {
            for (int i = tid; i < live * (D / 8); i += S::kThreads) {
                const int token = i / (D / 8), d = i % (D / 8) * 8, key = positions[token];
                if (key >= start && key < stop) {
                    const auto src = causal_new_index<G>(head, d, token);
                    const auto dst = bf16_kv_cache_index<G>(table[key >> kPagedKVPageShift], head,
                                                            d, key & kPagedKVPageMask);
                    store_vec(cache_k + dst, load_vec<int4>(input.k + src));
                    store_vec(cache_v + dst, load_vec<int4>(input.v + src));
                }
            }
        }
    }
    const int last_token = min(live, div_up(row_begin + M, G::GroupSize)) - 1;
    const int end        = min(stop, positions[last_token] + 1);
    // The smallest key any query of this tile sees, and the key-tile-aligned first tile to read.
    // start is key-tile aligned (row_range and keys_per_split both are), so begin stays aligned
    // and a tile never straddles a page.
    int lower = 0, begin = start;
    if constexpr (Windowed) {
        lower = max(0, positions[tree_masks ? 0 : row_begin / G::GroupSize] -
                           partition.sliding_window + 1);
        begin = max(start, lower - lower % N);
    }
    if (begin >= end) {
        neutral();
        return;
    }
    for (int i = tid; i < M * (D / 8); i += S::kThreads) {
        const int row = i / (D / 8), d = i % (D / 8) * 8, packed = row_begin + row;
        const int token = packed / G::GroupSize, h = head * G::GroupSize + packed % G::GroupSize;
        auto* dst = k_s + row * D + causal_swizzle(row, d);
        if (token < live)
            cp_async<16>(dst, q + causal_q_index<G>(h, d, token));
        else
            store_vec(dst, make_int4(0, 0, 0, 0));
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    if constexpr (kv_rotates_keys(Quantized)) {
        constexpr int QWarps = S::kThreads / 32;
        for (int row = warp; row < M; row += QWarps) {
            float values[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int d = lane + 32 * r;
                values[r]   = __bfloat162float(k_s[row * D + causal_swizzle(row, d)]);
            }
            normalized_hadamard_d128_strided_inplace(values, lane);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int d = lane + 32 * r;
                k_s[row * D + causal_swizzle(row, d)] = __float2bfloat16(values[r]);
            }
        }
        __syncthreads();
    }
    unsigned q_frag[QKKs][4];
    const int a_row = warp_q * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int k = 0; k < QKKs; ++k) {
        const int d = k * 16 + (lane >> 4) * 8;
        ldmatrix_x4(q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3],
                    smem_addr(k_s + a_row * D + causal_swizzle(a_row, d)));
    }
    __syncthreads();
    float acc[PVNt][4] = {};
    Bf16KvSoftmaxRow state[2];
    const float scale_log2 = scale * kLog2E;
    const int gid = lane >> 2, lid = lane & 3;
    const int rows[2]   = {row_begin + warp_q * 16 + gid, row_begin + warp_q * 16 + gid + 8};
    const int tokens[2] = {rows[0] / G::GroupSize, rows[1] / G::GroupSize};
    const int qabs[2]   = {tokens[0] < live ? positions[tokens[0]] : -1,
                         tokens[1] < live ? positions[tokens[1]] : -1};
    const unsigned long long qtree[2] = {tree_masks && tokens[0] < live ? tree_masks[tokens[0]] : 0ull,
                                         tree_masks && tokens[1] < live ? tree_masks[tokens[1]] : 0ull};
    // A tree column's window is measured from its position, first + depth, not from its slot.
    const int qpos[2] = {tree_masks ? first + __popcll(qtree[0]) - 1 : qabs[0],
                         tree_masks ? first + __popcll(qtree[1]) - 1 : qabs[1]};
    [[maybe_unused]] const int qlow[2] = {qpos[0] - partition.sliding_window + 1,
                                          qpos[1] - partition.sliding_window + 1};
    int page_window = -Storage::kPageWindow;
    bool prefetch_started = false;
    for (int k0 = begin; k0 < end; k0 += N) {
        bool loaded_prefetch = false;
        if constexpr (Quantized == kQuantizedRk4V4Code) {
            auto* raw = storage->prefetch;
            const auto load_pages = [&](int key_start) {
                const int logical_page = key_start >> kPagedKVPageShift;
                if (logical_page >= page_window + Storage::kPageWindow) {
                    page_window = logical_page;
                    const int page_count =
                        min(Storage::kPageWindow, div_up(end, kPagedKVPageSize) - page_window);
                    for (int i = tid; i < page_count; i += S::kThreads)
                        storage->pages[i] = table[page_window + i];
                    __syncthreads();
                }
                return logical_page - page_window;
            };
            if (!prefetch_started) {
                const int lp = load_pages(k0);
                bf16_kv_prefetch_grouped_rk4v4<G, S, Windowed>(
                    raw, cache_k_i8, cache_v_i8, cache_k_scales, cache_v_scales,
                    storage->pages[lp], head, k0, end, lower, tid);
                cp_commit();
                prefetch_started = true;
            }
            cp_wait<0>();
            __syncthreads();
            bf16_kv_dequant_grouped_rk4v4<G, S, Windowed>(k_s, v_s, raw, k0, end, lower, tid);
            __syncthreads();
            const int next = k0 + N;
            if (next < end) {
                const int lp = load_pages(next);
                bf16_kv_prefetch_grouped_rk4v4<G, S, Windowed>(
                    raw, cache_k_i8, cache_v_i8, cache_k_scales, cache_v_scales,
                    storage->pages[lp], head, next, end, lower, tid);
                cp_commit();
            }
            loaded_prefetch = true;
        }
        if (!loaded_prefetch) {
            const int logical_page = k0 >> kPagedKVPageShift;
            if (logical_page >= page_window + Storage::kPageWindow) {
                page_window = logical_page;
                const int page_count =
                    min(Storage::kPageWindow, div_up(end, kPagedKVPageSize) - page_window);
                for (int i = tid; i < page_count; i += S::kThreads)
                    storage->pages[i] = table[page_window + i];
                __syncthreads();
            }
            if constexpr (Quantized) {
                bf16_kv_load_grouped_tile_i8<G, S, kv_key_bits(Quantized), kv_value_bits(Quantized),
                                             Windowed>(
                    k_s, v_s, cache_k_i8, cache_v_i8, cache_k_scales, cache_v_scales,
                    storage->pages[logical_page - page_window], head, k0, end, lower, tid);
            } else {
                bf16_kv_load_grouped_tile<G, S, Windowed>(k_s, v_s, cache_k, cache_v, input,
                                                          storage->pages[logical_page - page_window],
                                                          head, k0, end, lower, first, tid);
            }
            cp_commit();
            cp_wait<0>();
            __syncthreads();
        }
        float score[QKNt][4] = {};
        // Q and O already occupy 192 registers per lane at D=256. Keep one
        // K fragment live at a time; double buffering all N fragments spills.
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                unsigned bf[2];
                const int row = warp_kv * NK + n * 8 + (lane & 7);
                const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(bf[0], bf[1], smem_addr(k_s + row * D + causal_swizzle(row, d)));
                mma_bf16(score[n][0], score[n][1], score[n][2], score[n][3], q_frag[k][0],
                         q_frag[k][1], q_frag[k][2], q_frag[k][3], bf[0], bf[1]);
            }
        }
        float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = k0 + warp_kv * NK + n * 8 + 2 * lid + (j & 1);
                if (key >= end || key > qabs[j / 2] || (Windowed && key < qlow[j / 2]) ||
                    (tree_masks && key >= first && !((qtree[j / 2] >> (key - first)) & 1ull)))
                    score[n][j] = -CUDART_INF_F;
                maximum[j / 2] = fmaxf(maximum[j / 2], score[n][j]);
            }
        }
        const float alpha[2] = {state[0].update(warp_max<4>(maximum[0], 0xffffffffu), scale_log2),
                                state[1].update(warp_max<4>(maximum[1], 0xffffffffu), scale_log2)};
        unsigned pf[PVKs][4];
        float tile_sum[2] = {};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
            const float p0 = state[0].probability(score[n][0], scale_log2);
            const float p1 = state[0].probability(score[n][1], scale_log2);
            const float p2 = state[1].probability(score[n][2], scale_log2);
            const float p3 = state[1].probability(score[n][3], scale_log2);
            tile_sum[0] += p0 + p1;
            tile_sum[1] += p2 + p3;
            pf[n / 2][(n % 2) * 2]     = pack_bf16x2(p0, p1);
            pf[n / 2][(n % 2) * 2 + 1] = pack_bf16x2(p2, p3);
        }
        state[0].accumulate(alpha[0], tile_sum[0]);
        state[1].accumulate(alpha[1], tile_sum[1]);
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha[0];
            acc[n][1] *= alpha[0];
            acc[n][2] *= alpha[1];
            acc[n][3] *= alpha[1];
        }
        // Batched and read-only wide tiles benefit from paired V loads. Single-row
        // fused append uses scalar fragments to leave room for its input state.
        if constexpr (S::kWarpsQ >= 4 && (MultiBatch || !Input::writes_cache)) {
            unsigned vf[2][4];
            const auto load_v = [&](int i, int slot) {
                const int k = i / (PVNt / 2), n = i % (PVNt / 2) * 2;
                const int row = warp_kv * NK + k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                const int d   = n * 8 + (lane >> 4) * 8;
                ldmatrix_x4_t(vf[slot][0], vf[slot][1], vf[slot][2], vf[slot][3],
                              smem_addr(v_s + row * D + causal_swizzle(row, d)));
            };
            load_v(0, 0);
#pragma unroll
            for (int i = 0; i < PVKs * (PVNt / 2); ++i) {
                const int k = i / (PVNt / 2), n = i % (PVNt / 2) * 2, slot = i & 1;
                if (i + 1 < PVKs * (PVNt / 2)) load_v(i + 1, slot ^ 1);
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1], pf[k][2],
                         pf[k][3], vf[slot][0], vf[slot][1]);
                mma_bf16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3], pf[k][0],
                         pf[k][1], pf[k][2], pf[k][3], vf[slot][2], vf[slot][3]);
            }
        } else {
            // Limit live V fragments too; the grouped path is bandwidth-bound.
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
#pragma unroll
                for (int k = 0; k < PVKs; ++k) {
                    unsigned vf[2];
                    const int row = warp_kv * NK + k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                    const int d   = n * 8;
                    ldmatrix_x2_t(vf[0], vf[1], smem_addr(v_s + row * D + causal_swizzle(row, d)));
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1],
                             pf[k][2], pf[k][3], vf[0], vf[1]);
                }
            }
        }
        __syncthreads();
    }
    state[0].finish();
    state[1].finish();
    float m[2]    = {state[0].maximum * scale_log2, state[1].maximum * scale_log2};
    float sums[2] = {state[0].sum, state[1].sum};
    if constexpr (S::kWarpsKV > 1) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = warp_kv * M + warp_q * 16 + gid + j * 8;
            if (lid == 0) {
                storage->maximum[row] = m[j];
                storage->sum[row]     = sums[j];
            }
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d = n * 8 + 2 * lid;
                *reinterpret_cast<float2*>(storage->reduction + row * D + d) =
                    make_float2(acc[n][j * 2], acc[n][j * 2 + 1]);
            }
        }
        __syncthreads();
        if (warp_kv != 0) return;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = warp_q * 16 + gid + j * 8;
            m[j]          = -CUDART_INF_F;
            sums[j]       = 0;
#pragma unroll
            for (int w = 0; w < S::kWarpsKV; ++w) m[j] = fmaxf(m[j], storage->maximum[w * M + row]);
            float weights[S::kWarpsKV];
#pragma unroll
            for (int w = 0; w < S::kWarpsKV; ++w) {
                weights[w] = bf16_kv_state_weight(storage->maximum[w * M + row],
                                                  storage->sum[w * M + row], m[j]);
                sums[j] += weights[w] * storage->sum[w * M + row];
            }
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                float a = 0, b = 0;
#pragma unroll
                for (int w = 0; w < S::kWarpsKV; ++w) {
                    const auto x = *reinterpret_cast<const float2*>(
                        storage->reduction + (w * M + row) * D + n * 8 + 2 * lid);
                    a += weights[w] * x.x;
                    b += weights[w] * x.y;
                }
                acc[n][2 * j]     = a;
                acc[n][2 * j + 1] = b;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (tokens[j] < width) {
            const int h = head * G::GroupSize + rows[j] % G::GroupSize;
#pragma unroll
            for (int n = 0; n < PVNt; ++n)
                bf16_kv_store_pair<G, true>(partial, nullptr, h, tokens[j], n * 8 + 2 * lid, width,
                                            split, acc[n][2 * j], acc[n][2 * j + 1], m[j], sums[j]);
        }
    }
}

} // namespace ninfer::ops::detail
