#pragma once

#include "ops/softmax_attention/dense/causal_cache/bf16/epilogue.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"

namespace ninfer::ops::detail {

// Use spare partial slots for shorter splits on small live rows. A narrow
// reservation may have only enough space for the standard partition. Both
// producer and merge use this decision on device during graph replay.
struct K8i4DecodePartition : Bf16KvPartition {
    __device__ int query_splits(int position) const { return live(position + 1).splits; }

    __host__ __device__ Bf16KvLivePartition live(int visible) const {
        if (visible <= 512 && ceil_div(visible, 16) <= capacity)
            return {ceil_div(visible, 16), 16};
        if (visible <= 1024 && ceil_div(visible, 32) <= capacity)
            return {ceil_div(visible, 32), 32};
        // The reservation covers the final live position. An earlier query
        // can need more splits at a tile rounding boundary.
        auto work = Bf16KvPartition::live(visible);
        if (work.splits > capacity) {
            const int keys = ceil_div(ceil_div(visible, capacity), 16) * 16;
            return {ceil_div(visible, keys), keys};
        }
        return work;
    }
};

// Adjacent query heads share a KV head. A warp scores four keys, then
// broadcasts each score across the 128 value dimensions. The two softmax
// accumulators stay independent throughout the split.
template <int Warps, int Heads>
__global__ void k8i4_decode_sm70(CausalAttentionOperands p, Bf16KvReadView cache,
                                 K8i4DecodePartition partition, CausalPartialView partial) {
    using G                   = CausalD128H32Kv2;
    constexpr int lanesPerKey = 8;
    constexpr int keysPerWarp = 32 / lanesPerKey;
    constexpr int keyDims     = 128 / lanesPerKey;
    static_assert(G::GroupSize % Heads == 0 && Heads * 64 == Warps * 32);
    const int token = blockIdx.z;
    if (cache.valid_columns && token >= cache.valid_columns[0]) return;
    const int visible = p.positions[token] + 1;
    const auto work   = partition.live(visible);
    if (blockIdx.y >= work.splits) return;

    const int head = blockIdx.x * Heads, kv = head / G::GroupSize;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int kd = (lane % lanesPerKey) * keyDims, vd = lane * 4;
    const int row     = cache.table_rows ? cache.table_rows[0] : 0;
    const auto* table = cache.tables + static_cast<std::int64_t>(row) * cache.table_stride;
    float query[Heads][keyDims];
#pragma unroll
    for (int h = 0; h < Heads; ++h)
#pragma unroll
        for (int j = 0; j < keyDims; ++j)
            query[h][j] = __bfloat162float(p.q[(token * G::QHeads + head + h) * 128 + kd + j]);
    __shared__ __align__(16) float acc[Heads][Warps][128];
    __shared__ float maxima[Heads][Warps], sums[Heads][Warps];
    const float scale_log2e = p.scale * kLog2E;
    // A bounded grid avoids launching thousands of empty blocks when the
    // graph is replayed on a short sequence with a large context reservation.
    for (int split = blockIdx.y; split < work.splits; split += gridDim.y) {
        const int start = split * work.keys_per_split;
        const int stop  = min(visible, start + work.keys_per_split);
        float maximum[Heads], sum[Heads] = {};
#pragma unroll
        for (int h = 0; h < Heads; ++h) maximum[h] = -CUDART_INF_F;
        float value[Heads][4] = {};
        // Split boundaries are multiples of 16, so a four-row group never
        // straddles a physical page even on the last, incomplete tile.
        for (int base = start + warp * keysPerWarp; base < stop; base += Warps * keysPerWarp) {
            const int page    = table[base >> kPagedKVPageShift];
            const auto offset = paged_kv_element_offset<1, 2>(page, kv, base & kPagedKVPageMask, 0);
            const int key     = lane / lanesPerKey;
            const bool valid  = base + key < stop;
            const auto krow   = offset + key;
            // Issue this group's V loads before the K dot and softmax shuffles:
            // they depend only on base/vd, so their latency overlaps the score
            // work instead of stalling the value loop after the weights exist.
            // Load addresses, guards and accumulation order are unchanged.
            unsigned vbits[keysPerWarp] = {};
            float vscales[keysPerWarp]  = {};
#pragma unroll
            for (int j = 0; j < keysPerWarp; ++j) {
                if (base + j < stop) {
                    const auto vrow = offset + j;
                    vbits[j]        = *reinterpret_cast<const unsigned short*>(
                        cache.v_codes + vrow * 64 + vd / 2);
                    vscales[j] = __half2float(cache.v_scales[vrow * 4 + vd / 32]);
                }
            }
            float dot[Heads]  = {};
            if (valid) {
                const float scale      = __half2float(cache.k_scales[krow * 2 + kd / 64]);
                const uint4 codes      = load_vec<uint4>(cache.k_codes + krow * 128 + kd);
                const unsigned words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
                for (int j = 0; j < keyDims; ++j) {
                    const auto c  = static_cast<std::int8_t>(words[j / 4] >> (8 * (j % 4)));
                    const float k = float(c) * scale;
#pragma unroll
                    for (int h = 0; h < Heads; ++h) dot[h] = fmaf(query[h][j], k, dot[h]);
                }
            }
            float weight[Heads];
#pragma unroll
            for (int h = 0; h < Heads; ++h) {
                const float score = warp_sum<lanesPerKey>(dot[h], kFullWarpMask) * scale_log2e;
                // score is uniform within each lanesPerKey group (valid is too),
                // so the xor 1/2/4 steps of a full warp_max only exchange equal
                // values. Keep the descending 16-then-8 combines of the four
                // per-key scores: same fmax result in every lane, fewer shuffles.
                const float key_score = valid ? score : -CUDART_INF_F;
                float warp_maximum =
                    fmaxf(key_score, __shfl_xor_sync(kFullWarpMask, key_score, 16));
                warp_maximum = fmaxf(warp_maximum, __shfl_xor_sync(kFullWarpMask, warp_maximum, 8));
                const float next = fmaxf(maximum[h], warp_maximum);
                const float rescale = exp2_approx(maximum[h] - next);
                weight[h]           = valid ? exp2_approx(score - next) : 0.f;
                sum[h] *= rescale;
#pragma unroll
                for (auto& v : value[h]) v *= rescale;
                maximum[h] = next;
            }
#pragma unroll
            for (int j = 0; j < keysPerWarp; ++j) {
                if (base + j < stop) {
                    const unsigned bits = vbits[j];
                    const float scale   = vscales[j];
#pragma unroll
                    for (int h = 0; h < Heads; ++h) {
                        const float w = __shfl_sync(kFullWarpMask, weight[h], j * lanesPerKey);
                        sum[h] += w;
#pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const int c = int(((bits >> (d * 4)) & 15u) ^ 8u) - 8;
                            value[h][d] = fmaf(w, float(c) * scale, value[h][d]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            if (lane == 0) {
                maxima[h][warp] = maximum[h];
                sums[h][warp]   = sum[h];
            }
            *reinterpret_cast<float4*>(&acc[h][warp][vd]) =
                make_float4(value[h][0], value[h][1], value[h][2], value[h][3]);
        }
        __syncthreads();
        // One half-block per head, two output dimensions per thread.
        {
            const int h = tid / 64, d = (tid % 64) * 2;
            float m = maxima[h][0];
#pragma unroll
            for (int i = 1; i < Warps; ++i) m = fmaxf(m, maxima[h][i]);
            float a = 0, b = 0, l = 0;
#pragma unroll
            for (int i = 0; i < Warps; ++i) {
                float w = exp2_approx(maxima[h][i] - m);
                l += w * sums[h][i];
                a += w * acc[h][i][d];
                b += w * acc[h][i][d + 1];
            }
            bf16_kv_store_pair<G, true>(partial, nullptr, head + h, token, d, p.width, split, a, b, m, l);
        }
        // Shared partials are only rewritten by a following split iteration.
        if (split + gridDim.y < work.splits) __syncthreads();
    }
}
} // namespace ninfer::ops::detail
