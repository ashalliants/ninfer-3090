#pragma once

// ninfer::ops - split-KV causal small-T attention, rk4v4 partial kernel for long windows.
//
// It produces the partials of causal_attention_small_t_i8_tiled_kernel (small_t_i8.cuh), merged by
// the same reducer, from the same math: int8 QK on m16n8k32 tensor cores, an online softmax, FP16
// PV with FP32 accumulation. What differs is that no key or value passes through shared memory:
//
//   * Every lane loads from the cache exactly the bytes of its own tensor-core operands, and
//     expands them in registers. That works because the contraction order of QK and the column
//     order of PV are free: Q is stored permuted to match (QKColumn), and the PV columns are
//     mapped back when the partials are written (pv_dim).
//   * All warps do the same work. Warp w scores keys [8w, 8w + 8) of a 32-key tile against every
//     query row and accumulates output dimensions [64w, 64w + 64). The only exchange is the tile's
//     softmax weights, in two alternating buffers, so a tile costs one barrier.
//   * The softmax is relative to a running reference per row, not to the running maximum. The
//     reference moves only when a score exceeds it by more than kSlackLog2, so nearly every tile
//     skips the cross-warp maximum and the accumulator rescale. Any reference gives the same
//     quotient; the slack keeps the weights inside FP16.
//   * The next tile's keys are requested once this tile's are consumed, and the next values
//     likewise, so each load has about half a tile of other work to arrive behind.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include "ops/common/memory.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/small_t.cuh"

#include <cstdint>

namespace ninfer::ops {

// Two signed 4-bit codes, one in bits 6..9 of each half of `bits` once shifted there, as FP16
// 24 + code: 16 + (code + 8), with the offset code as the top of the mantissa.
__device__ __forceinline__ __half2 causal_rk4_offset_codes(unsigned bits) {
    const unsigned packed = (bits & 0x03C003C0u) ^ 0x4E004E00u;
    return load_vec<__half2>(&packed);
}

template <typename Geometry, int TokenTile, int MinBlocksPerSm, bool MultiBatch, bool Masked,
          typename CacheInput>
__launch_bounds__(128, MinBlocksPerSm) __global__ void causal_attention_small_t_rk4_kernel(
    const __nv_bfloat16* q, CacheInput input, const std::int32_t* pos, std::int8_t* cache_k,
    std::int8_t* cache_v, __half* cache_k_scale, __half* cache_v_scale,
    const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t full_width,
    std::int32_t column_begin, std::int32_t logical_capacity, float scale, float* partial_acc,
    float* partial_m, float* partial_l) {
    constexpr int Warps         = 4;
    constexpr int Threads       = Warps * 32;
    constexpr int Bc            = 32;
    constexpr int D             = kCausalHeadDim;
    constexpr int DB16          = D / 2;
    constexpr int Groups        = kKVCacheInt8Groups;
    constexpr int RowCount      = TokenTile * Geometry::GroupSize;
    constexpr int RowTiles      = (RowCount + 15) / 16;
    constexpr int Br            = RowTiles * 16;
    constexpr int PVBlocks      = D / Warps / 8;
    constexpr int PackedRow     = D / 2;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr float Ln2         = 0.6931471805599453094f;
    constexpr float kSlackLog2  = 8.0f;
    constexpr float kNoReference = -1.0e30f;
    static_assert(RowTiles >= 1 && RowTiles <= 3);

    __shared__ __align__(16) std::int8_t q_s[Br * D];
    __shared__ __align__(16) __half p_s[2][Br * Bc];
    __shared__ __align__(16) __half v_scale_s[Warps][2][Bc];
    __shared__ float row_s[Warps][Br];
    // Per row tile, group and lane group: the scales of the two rows a lane scores, so that one
    // 8-byte load per tile returns both. Kept in registers they made the T=4 kernel spill.
    __shared__ float2 q_scale_s[RowTiles][Groups][8];
    __shared__ int rescale_s[2];
    __shared__ std::int32_t physical_pages_s[kCausalSmallTPageIds];

    const int kv_head     = static_cast<int>(blockIdx.x);
    const int split       = static_cast<int>(blockIdx.y);
    const int batch       = MultiBatch ? static_cast<int>(blockIdx.z) : 0;
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int gid         = lane >> 2;
    const int lid         = lane & 3;

    int valid_tokens = TokenTile;
    if constexpr (Masked) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < TokenTile ? remaining : TokenTile);
    }
    std::int64_t column_base = column_begin;
    if constexpr (MultiBatch) { column_base += static_cast<std::int64_t>(batch) * full_width; }
    q += static_cast<std::int64_t>(D) * Geometry::QHeads * column_base;
    pos += column_base;
    if constexpr (CacheInput::writes_cache) {
        input.k += static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
        input.v += static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
    }
    if constexpr (CacheInput::tree) { input.ancestor_masks += column_base; }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        const std::int64_t rows =
            static_cast<std::int64_t>(batch) * Geometry::QHeads * TokenTile * split_count;
        partial_acc += rows * D;
        partial_m += rows;
        partial_l += rows;
    }

    const auto stat_index = [&](int row) {
        int q_head = 0, token = 0;
        causal_small_t_tc_row_to_qt<Geometry>(row, TokenTile, kv_head, q_head, token);
        return causal_partial_stat_index<Geometry>(q_head, token, split, TokenTile);
    };
    const auto write_neutral = [&]() {
        for (int row = tid; row < RowCount; row += Threads) {
            partial_m[stat_index(row)] = -CUDART_INF_F;
            partial_l[stat_index(row)] = 0.0f;
        }
        for (int idx = tid; idx < RowCount * D; idx += Threads) {
            partial_acc[stat_index(idx / D) * D + idx % D] = 0.0f;
        }
    };

    if (valid_tokens == 0) {
        write_neutral();
        return;
    }
    const std::int32_t first_pos = pos[0];
    const std::int32_t last_pos  = pos[TokenTile - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }
    const int window        = last_pos + 1;
    const int active_splits = causal_small_t_rk4_active_splits(window, split_count);
    if (split >= active_splits) { return; }
    const int keys_per_split = div_up(div_up(window, Bc), active_splits) * Bc;
    const int split_start    = split * keys_per_split;
    const int split_limit    = split_start + keys_per_split;
    const int split_end      = split_limit < window ? split_limit : window;
    if (split_start >= split_end) {
        write_neutral();
        return;
    }
    const int tiles      = div_up(split_end - split_start, Bc);
    const int first_page = split_start >> kPagedKVPageShift;
    const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    for (int page = tid; page < page_count; page += Threads) {
        physical_pages_s[page] = block_table[first_page + page];
    }
    for (int i = tid; i < RowTiles * Groups * 8; i += Threads) {
        (&q_scale_s[0][0][0])[i] = make_float2(0.0f, 0.0f);
    }
    for (int i = tid; i < Br * D / 16; i += Threads) {
        store_vec(&q_s[i * 16], make_int4(0, 0, 0, 0));
    }
    if (tid < 2) { rescale_s[tid] = 0; }
    __syncthreads();

    if constexpr (CacheInput::writes_cache) {
        for (int token = warp; token < valid_tokens; token += Warps) {
            const int position = pos[token];
            if (position < split_start || position >= split_end) { continue; }
            const int page   = physical_pages_s[(position >> kPagedKVPageShift) - first_page];
            const int offset = position & kPagedKVPageMask;
            float k_values[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                k_values[r] = __bfloat162float(
                    input.k[kv_cache_int8_new_index<Geometry>(kv_head, lane + 32 * r, token)]);
            }
            normalized_hadamard_d256_inplace(k_values, lane);
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const int d = g * kKVCacheInt8Group + lane;
                const float v0 =
                    __bfloat162float(input.v[kv_cache_int8_new_index<Geometry>(kv_head, d, token)]);
                const float v1 = __bfloat162float(
                    input.v[kv_cache_int8_new_index<Geometry>(kv_head, d + 32, token)]);
                kv_cache_i8_family_store_key_group<Geometry, true>(cache_k, cache_k_scale, page,
                                                                   kv_head, g, offset, lane,
                                                                   k_values[2 * g],
                                                                   k_values[2 * g + 1]);
                kv_cache_i8_family_store_value_group<Geometry, true>(
                    cache_v, cache_v_scale, page, kv_head, g, offset, lane, v0, v1);
            }
        }
    }

    // Q in the column order the key fragments need: lane `lid` reads sixteen consecutive dimensions
    // of a group, which are four consecutive dimensions in each of the four positions (two k32
    // chunks, two halves) its B registers cover.
    for (int row = warp; row < RowCount; row += Warps) {
        int q_head = 0, token = 0;
        causal_small_t_tc_row_to_qt<Geometry>(row, TokenTile, kv_head, q_head, token);
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            values[r] = __bfloat162float(q[causal_q_index<Geometry>(q_head, lane + 32 * r, token)]);
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const float amax = warp_max(fmaxf(fabsf(values[2 * g]), fabsf(values[2 * g + 1])));
            const float qs   = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv  = qs > 0.0f ? 1.0f / qs : 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int d      = g * kKVCacheInt8Group + lane + 32 * half;
                const int column = (d & 0xC3) | ((d & 0x0C) << 2) | ((d & 0x30) >> 2);
                causal_small_t_store_byte_swizzled(
                    q_s, row, column, DB16, kv_cache_int8_quant_code(values[2 * g + half], inv));
            }
            if (lane == 0) { // in log2 units of the scaled score
                float2& pair = q_scale_s[row >> 4][g][row & 7];
                ((row & 8) != 0 ? pair.y : pair.x) = qs * scale * Log2E;
            }
        }
    }
    __syncthreads(); // Q, and the appended rows, before any read of them

    const int mat      = lane >> 3;
    const int a_row    = (lane & 7) + ((mat & 1) << 3);
    const int a_column = (mat >> 1) << 3;

    float acc[RowTiles][PVBlocks][4];
    float reference[RowTiles][2], total[RowTiles][2];
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
        for (int n = 0; n < PVBlocks; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[r][n][i] = 0.0f; }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row   = r * 16 + gid + 8 * h;
            reference[r][h] = row < RowCount ? kNoReference : 0.0f;
            total[r][h]     = 0.0f;
        }
    }

    // The next tile's operands. Plain loads: this launch may have appended some of these rows.
    uint2 k_codes[Groups], k_scales[2];
    unsigned v_codes[8], v_scales;
    const auto load_keys = [&](int k0) {
        const int page    = physical_pages_s[(k0 >> kPagedKVPageShift) - first_page];
        const int offset  = k0 & kPagedKVPageMask;
        const auto* codes = reinterpret_cast<const std::uint8_t*>(cache_k) +
                            kv_cache_int4_value_code_index<Geometry>(page, kv_head, 0, offset) +
                            (warp * 8 + gid) * PackedRow + lid * 8;
#pragma unroll
        for (int g = 0; g < Groups; ++g) { k_codes[g] = load_vec<uint2>(codes + 32 * g); }
        const __half* scales =
            cache_k_scale +
            kv_cache_int8_quant_scale_index<Geometry>(page, kv_head, 0, offset) +
            (warp * 8 + 2 * lid) * Groups;
        k_scales[0] = load_vec<uint2>(scales);
        k_scales[1] = load_vec<uint2>(scales + Groups);
    };
    const auto load_values = [&](int k0) {
        const int page    = physical_pages_s[(k0 >> kPagedKVPageShift) - first_page];
        const int offset  = k0 & kPagedKVPageMask;
        const auto* codes = reinterpret_cast<const std::uint8_t*>(cache_v) +
                            kv_cache_int4_value_code_index<Geometry>(page, kv_head, 0, offset) +
                            2 * lid * PackedRow + warp * (PackedRow / Warps) + gid * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v_codes[i] = load_vec<unsigned>(codes + ((i >> 1) * 8 + (i & 1)) * PackedRow);
        }
        v_scales = load_vec<unsigned>(
            cache_v_scale + kv_cache_int4_value_scale_index<Geometry>(page, kv_head, 2 * warp, offset) +
            lane * kKVCacheInt4ValueGroups);
    };
    load_keys(split_start);
    load_values(split_start);

    for (int tile = 0; tile < tiles; ++tile) {
        const int k0     = split_start + tile * Bc;
        const int buffer = tile & 1;
        const bool more  = tile + 1 < tiles;

        // QK: this warp's eight keys against every row.
        float score[RowTiles][4];
#pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { score[r][i] = 0.0f; }
        }
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const unsigned b[4] = {
                kv_cache_lloyd4_expand4(k_codes[g].x), kv_cache_lloyd4_expand4(k_codes[g].x >> 16),
                kv_cache_lloyd4_expand4(k_codes[g].y), kv_cache_lloyd4_expand4(k_codes[g].y >> 16)};
            const unsigned scale0 = g < 2 ? k_scales[0].x : k_scales[0].y;
            const unsigned scale1 = g < 2 ? k_scales[1].x : k_scales[1].y;
            const float2 pair0    = __half22float2(load_vec<__half2>(&scale0));
            const float2 pair1    = __half22float2(load_vec<__half2>(&scale1));
            const float ks0       = (g & 1) != 0 ? pair0.y : pair0.x;
            const float ks1       = (g & 1) != 0 ? pair1.y : pair1.x;
#pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
                int c[4] = {0, 0, 0, 0};
#pragma unroll
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const int row    = r * 16 + a_row;
                    const int column = (2 * g + chunk) * 16 + a_column;
                    unsigned a[4];
                    ldmatrix_x4(a[0], a[1], a[2], a[3],
                                smem_addr(reinterpret_cast<const __half*>(q_s) + row * DB16 +
                                          causal_small_t_tc_swz(row, column)));
                    mma_s8(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[2 * chunk],
                           b[2 * chunk + 1]);
                }
                const float2 qs = q_scale_s[r][g][gid];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    score[r][i] = fmaf(static_cast<float>(c[i]),
                                       (i < 2 ? qs.x : qs.y) * ((i & 1) != 0 ? ks1 : ks0),
                                       score[r][i]);
                }
            }
        }
        if (more) { load_keys(k0 + Bc); }

        // Only a split's last tiles can hold keys a row may not see.
        if (k0 + Bc > split_end || k0 + Bc > first_pos) {
#pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = r * 16 + gid + 8 * (i >> 1);
                    const int key = k0 + warp * 8 + 2 * lid + (i & 1);
                    bool sees     = key < split_end && row < RowCount;
                    if (sees && key >= first_pos) {
                        const int token = row / Geometry::GroupSize;
                        if constexpr (CacheInput::tree) {
                            sees = ((input.ancestor_masks[token] >> (key - first_pos)) & 1ULL) != 0;
                        } else {
                            sees = key <= pos[token];
                        }
                    }
                    if (!sees) { score[r][i] = -CUDART_INF_F; }
                }
            }
        }

        const auto store_weights = [&](float(&sums)[RowTiles][2]) {
            float top = -CUDART_INF_F;
#pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float e0 = score[r][2 * h] - reference[r][h];
                    const float e1 = score[r][2 * h + 1] - reference[r][h];
                    top            = fmaxf(top, fmaxf(e0, e1));
                    const float p0 = exp2_approx_ftz(e0);
                    const float p1 = exp2_approx_ftz(e1);
                    sums[r][h]     = p0 + p1;
                    const int row  = r * 16 + gid + 8 * h;
                    store_vec(&p_s[buffer][row * Bc + causal_small_t_p_swz<Bc>(
                                                          row, warp * 8 + 2 * lid)],
                              pack_f16x2(p0, p1));
                }
            }
            return top;
        };
        float sums[RowTiles][2];
        const float top = store_weights(sums);
        if (__any_sync(kFullWarpMask, top > kSlackLog2)) {
            if (lane == 0) { rescale_s[buffer] = 1; }
        }
        __syncthreads(); // the tile's weights, and nobody still reads the other buffer

        if (rescale_s[buffer] != 0) {
            // A row outgrew its reference: move every row's to its maximum so far.
#pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float top_row = warp_max<4>(fmaxf(score[r][2 * h], score[r][2 * h + 1]));
                    if (lid == 0) { row_s[warp][r * 16 + gid + 8 * h] = top_row; }
                }
            }
            __syncthreads();
            if (tid == 0) { rescale_s[buffer] = 0; }
#pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float next = reference[r][h];
#pragma unroll
                    for (int w = 0; w < Warps; ++w) {
                        next = fmaxf(next, row_s[w][r * 16 + gid + 8 * h]);
                    }
                    const float alpha = exp2_approx_ftz(reference[r][h] - next);
                    reference[r][h]   = next;
                    total[r][h] *= alpha;
#pragma unroll
                    for (int n = 0; n < PVBlocks; ++n) {
                        acc[r][n][2 * h] *= alpha;
                        acc[r][n][2 * h + 1] *= alpha;
                    }
                }
            }
            store_weights(sums);
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < RowTiles; ++r) {
            total[r][0] += sums[r][0];
            total[r][1] += sums[r][1];
        }

        // PV: every row against this warp's 64 dimensions of all 32 keys. The staged scales are
        // regrouped through shared memory so that one load returns a key pair's; a key outside the
        // split gets a zero scale, since its row may never have been written.
        {
            const bool live       = k0 + lane < split_end;
            const unsigned scales = live ? v_scales : 0u;
            const __half2 pair    = load_vec<__half2>(&scales);
            v_scale_s[warp][0][lane] = __low2half(pair);
            v_scale_s[warp][1][lane] = __high2half(pair);
            __syncwarp();
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            unsigned p[RowTiles][4];
#pragma unroll
            for (int r = 0; r < RowTiles; ++r) {
                const int row = r * 16 + a_row;
                ldmatrix_x4(p[r][0], p[r][1], p[r][2], p[r][3],
                            smem_addr(&p_s[buffer][row * Bc + causal_small_t_p_swz<Bc>(
                                                                  row, k * 16 + a_column)]));
            }
            unsigned low[2], high[2];
            __half2 step[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const unsigned first  = v_codes[4 * k + 2 * half];
                const unsigned second = v_codes[4 * k + 2 * half + 1];
                low[half]             = __byte_perm(first, second, 0x5410);
                high[half]            = __byte_perm(first, second, 0x7632);
                step[half]            = load_vec<__half2>(
                    &v_scale_s[warp][gid >> 2][k * 16 + half * 8 + 2 * lid]);
            }
#pragma unroll
            for (int n = 0; n < PVBlocks; ++n) {
                unsigned v[2];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const unsigned word  = n < 4 ? low[half] : high[half];
                    const int nibble     = n & 3;
                    const unsigned moved = nibble == 0   ? word << 6
                                           : nibble == 1 ? word << 2
                                           : nibble == 2 ? word >> 2
                                                         : word >> 6;
                    // Two steps, because 24 * step is not an FP16 value: folding it into one FMA
                    // leaves a bias every key of a group shares.
                    const __half2 code =
                        __hadd2(causal_rk4_offset_codes(moved), __float2half2_rn(-24.0f));
                    const __half2 value = __hmul2(code, step[half]);
                    v[half] = load_vec<unsigned>(&value);
                }
#pragma unroll
                for (int r = 0; r < RowTiles; ++r) {
                    mma_f16(acc[r][n][0], acc[r][n][1], acc[r][n][2], acc[r][n][3], p[r][0], p[r][1],
                            p[r][2], p[r][3], v[0], v[1]);
                }
            }
        }
        if (more) { load_values(k0 + Bc); }
    }

#pragma unroll
    for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float sum = warp_sum<4>(total[r][h]);
            if (lid == 0) { row_s[warp][r * 16 + gid + 8 * h] = sum; }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RowTiles; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = r * 16 + gid + 8 * h;
            if (row >= RowCount) { continue; }
            const std::int64_t stat = stat_index(row);
            if (warp == 0 && lid == 0) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) { sum += row_s[w][row]; }
                partial_m[stat] = sum > 0.0f ? reference[r][h] * Ln2 : -CUDART_INF_F;
                partial_l[stat] = sum;
            }
            // Column 2 lid (+1) of block n is dimension 64 warp + 8 (2 lid (+1)) + n.
            float* dst = partial_acc + stat * D + warp * 64 + 16 * lid;
#pragma unroll
            for (int n = 0; n < PVBlocks; n += 4) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    store_vec(dst + 8 * i + n,
                              make_float4(acc[r][n][2 * h + i], acc[r][n + 1][2 * h + i],
                                          acc[r][n + 2][2 * h + i], acc[r][n + 3][2 * h + i]));
                }
            }
        }
    }
}

} // namespace ninfer::ops
