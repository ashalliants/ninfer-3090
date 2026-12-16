#pragma once

// Adapted from Infernix a3edb450 src/ops/offloaded_sparse_moe/cuda/moe_layer.cu (Apache-2.0).
// Modified for NInfer-3090: one column's MoE routing (moe_route's device code), moved out of
// moe_layer.cu unchanged so hc_fused_read's routing kernel runs the same code. Private to the Ops.

#include "ops/common/warp.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::moe_routing {

__device__ __forceinline__ float negative_infinity() { return __int_as_float(static_cast<int>(0xFF800000U)); }

// One column's routing by one warp: exact top-k by repeated arg-max with lower-id ties, then the
// weights. The values stay in registers (their loops are unrolled, so every index is a compile-time
// constant); the k rounds are a rolled loop and lane k keeps the k-th pick, so the kernel is a few KiB
// of code instead of 57 KiB of unrolled rounds. A routing call is one warp, so on Volta the unrolled
// form spent most of its ~27 us fetching cold instructions. The selection, the softmax order and
// therefore every output bit are the unrolled form's: lane 0 sums the picks' exponentials in pick
// order and lane k divides its own. route_kernel and route_dispatch_kernel (moe_layer.cu) and
// hc_fused_read's routing kernel (ops/hyper_connection/hc_fused_read.cu) all run this code.
// The sm_70 form (route_column dispatches here below sm_80). kPerLane values per lane cover 32 * kPerLane experts.
template <int kPerLane = 16>
__device__ __forceinline__ int route_column_shuffle(const float* __restrict__ logits, int experts, int top_k, int warp,
                                                    int lane, std::int32_t* __restrict__ ids,
                                                    float* __restrict__ weights, float* __restrict__ shared_gate) {
    const float* column = logits + static_cast<std::size_t>(warp) * (experts + 1);
    float values[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        values[i]   = e < experts ? column[e] : negative_infinity();
    }
    const float score = lane == 0 ? column[experts] : 0.0F;
    // Lazy single-winner rescan: compute each lane's initial (local_best, local_id) once before
    // the top_k loop; on each round only the 1 winning lane ((best_id & 31) == lane) masks out
    // best_id and rescans its kPerLane registers while the other 31 lanes keep their cached max.
    // 100% bit-for-bit identical (including -inf and exact ties).
    float local_best = negative_infinity();
    int local_id     = 0x7FFFFFFF;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        if (e < experts && (values[i] > local_best || (values[i] == local_best && e < local_id))) {
            local_best = values[i];
            local_id   = e;
        }
    }
    float picked  = negative_infinity(); // lane k: the k-th selected logit
    int picked_id = 0;
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        float best  = local_best;
        int best_id = local_id;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other  = __shfl_xor_sync(0xFFFFFFFFU, best, offset);
            const int other_id = __shfl_xor_sync(0xFFFFFFFFU, best_id, offset);
            if (other > best || (other == best && other_id < best_id)) {
                best    = other;
                best_id = other_id;
            }
        }
        if (lane == k) {
            picked    = best;
            picked_id = best_id;
        }
        if (k + 1 < top_k && (best_id & 31) == lane) {
            local_best = negative_infinity();
            local_id   = 0x7FFFFFFF;
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                const int e = lane + 32 * i;
                if (e == best_id) { values[i] = negative_infinity(); }
                if (e < experts && (values[i] > local_best || (values[i] == local_best && e < local_id))) {
                    local_best = values[i];
                    local_id   = e;
                }
            }
        }
    }
    // softmax over all experts then renormalized over the selected ones equals the softmax of the
    // selected logits.
    const float top = __shfl_sync(0xFFFFFFFFU, picked, 0);
#if defined(NINFER_SM70)
    const float ex = lane < top_k ? expf(picked - top) : 0.0F;
#else
    const float ex = lane < top_k ? expf(picked - top) : 0.0F;
#endif
    float sum = 0.0F;
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) { sum += __shfl_sync(0xFFFFFFFFU, ex, k); }
    if (lane < top_k) {
        ids[static_cast<std::size_t>(warp) * top_k + lane] = picked_id;
#if defined(NINFER_SM70)
        weights[static_cast<std::size_t>(warp) * top_k + lane] = ex / sum;
#else
        weights[static_cast<std::size_t>(warp) * top_k + lane] = ex / sum;
#endif
    }
    if (lane == 0) {
#if defined(NINFER_SM70)
        shared_gate[warp] = 1.0F / (1.0F + expf(-score));
#else
        shared_gate[warp] = 1.0F / (1.0F + expf(-score));
#endif
    }
    return picked_id;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// The total order the selection uses as one unsigned key: larger value first, NaN never (0, as out-of-range experts).
// Zeros of either sign compare equal, as floats do, so both map to +0's key.
__device__ __forceinline__ unsigned order_key(float v) {
    if (v != v) { return 0U; }
    const unsigned u = v == 0.0F ? 0U : __float_as_uint(v);
    return (u & 0x80000000U) != 0U ? ~u : (u | 0x80000000U);
}

// route_column on sm_80 and newer: the same picks in the same order (the k-th pick is the k-th element of the order
// value descending, lower id first, over the candidates; a picked expert becomes -inf and stays a candidate), so the
// same bits. Each lane keeps its own best (the lowest index among its equal keys, so the lowest id); a round is two
// warp reductions (__reduce_max_sync over the keys, __reduce_min_sync over the ids holding that key) and the winning
// lane's rescan of its PerLane values, where the shuffle form compared all 16 values in every lane and ran a 10-shuffle
// butterfly. On an RTX 3090 a routing call is a serial chain of one warp, so the round's latency is the call's cost.
template <int PerLane>
__device__ __forceinline__ void route_column_redux(const float* __restrict__ column, int experts, int top_k, int lane,
                                                   float& picked, int& picked_id) {
    constexpr unsigned kNegInf = 0x007FFFFFU; // order_key(-inf)
    float values[PerLane];
    unsigned keys[PerLane];
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e = lane + 32 * i;
        values[i]   = e < experts ? column[e] : negative_infinity();
        keys[i]     = e < experts ? order_key(values[i]) : 0U;
    }
    unsigned best_key = 0U;
    float best_value  = negative_infinity();
    int best_index    = 0;
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        if (keys[i] > best_key) {
            best_key   = keys[i];
            best_value = values[i];
            best_index = i;
        }
    }
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        const unsigned top = masked_reduce_max(0xFFFFFFFFU, best_key);
        float value        = negative_infinity();
        int id             = 0x7FFFFFFF;
        if (top != 0U) { // else no candidate: the shuffle form's (-inf, 0x7FFFFFFF)
            const int mine = best_key == top ? lane + 32 * best_index : 0x7FFFFFFF;
            id             = static_cast<int>(masked_reduce_min(0xFFFFFFFFU, static_cast<unsigned>(mine)));
            value          = __shfl_sync(0xFFFFFFFFU, best_value, id & 31);
            if (lane == (id & 31)) { // the winner: its pick becomes -inf, then its best again
#pragma unroll
                for (int i = 0; i < PerLane; ++i) {
                    if (i == best_index) {
                        keys[i]   = kNegInf;
                        values[i] = negative_infinity();
                    }
                }
                best_key = 0U;
#pragma unroll
                for (int i = 0; i < PerLane; ++i) {
                    if (keys[i] > best_key) {
                        best_key   = keys[i];
                        best_value = values[i];
                        best_index = i;
                    }
                }
            }
        }
        if (lane == k) {
            picked    = value;
            picked_id = id;
        }
    }
}
#endif

// One column's routing by one warp (the outputs as route_column_shuffle writes them; on sm_80 and newer the picks come
// from route_column_redux, the same picks). Returns this lane's pick (lanes below top_k). kPerLane bounds the experts
// at 32 * kPerLane.
template <int kPerLane = 16>
__device__ __forceinline__ int route_column(const float* __restrict__ logits, int experts, int top_k, int warp,
                                            int lane, std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                            float* __restrict__ shared_gate) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return route_column_shuffle<kPerLane>(logits, experts, top_k, warp, lane, ids, weights, shared_gate);
#else
    const float* column = logits + static_cast<std::size_t>(warp) * (experts + 1);
    const float score   = lane == 0 ? column[experts] : 0.0F;
    float picked        = negative_infinity(); // lane k: the k-th selected logit
    int picked_id       = 0;
    if (kPerLane <= 8 || experts <= 256) {
        route_column_redux<8>(column, experts, top_k, lane, picked, picked_id);
    } else {
        route_column_redux<16>(column, experts, top_k, lane, picked, picked_id);
    }
    const float top = __shfl_sync(0xFFFFFFFFU, picked, 0);
    const float ex  = lane < top_k ? expf(picked - top) : 0.0F;
    float sum       = 0.0F;
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) { sum += __shfl_sync(0xFFFFFFFFU, ex, k); }
    if (lane < top_k) {
        ids[static_cast<std::size_t>(warp) * top_k + lane]     = picked_id;
        weights[static_cast<std::size_t>(warp) * top_k + lane] = ex / sum;
    }
    if (lane == 0) { shared_gate[warp] = 1.0F / (1.0F + expf(-score)); }
    return picked_id;
#endif
}

} // namespace ninfer::ops::moe_routing
