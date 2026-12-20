#pragma once

// Implements: include/ninfer/ops/sampling.h
// Match: contiguous BF16 logits, physical stride >= token domain, and at most
// sixteen columns on the multi-block route.
// Algorithm assumptions: 256-thread/2-item partial tiles keep their best top-k (at most
// kSamplerCandidateCap) in caller-owned workspace, and a merge tree of 512-key nodes
// (sampling_workspace.h) reduces them to one list; unsupported finite geometries use the
// semantically identical single-block fallback.

#include "ops/kernel/sampling_device.cuh"

namespace ninfer::ops {

__launch_bounds__(kSamplerBlock) __global__
    void sample_row_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                           const SamplingConfig* configs, const std::int32_t* logical_positions,
                           std::int32_t purpose, std::int32_t token_domain,
                           std::int32_t physical_rows) {
    const int row            = static_cast<int>(blockIdx.x);
    const std::int64_t base  = static_cast<std::int64_t>(row) * physical_rows;
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = configs[row];

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];

    // Without penalties or a token mask this remains the exact raw-logit argmax route.
    if (!(cfg.temperature > 0.0f)) {
        float bv = -CUDART_INF_F;
        int bi   = INT_MAX;
        if (sampling_uses_raw_logits(cfg)) {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = __bfloat162float(logits[base + v]);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        } else {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_adjusted_logit(__bfloat162float(logits[base + v]), v, cfg);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        }
        red_val[tid] = bv;
        red_idx[tid] = bi;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s &&
                sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
                red_val[tid] = red_val[tid + s];
                red_idx[tid] = red_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int picked = red_idx[0];
            if (!sampling_selected_logit_is_finite(logits, base, picked) ||
                !sampling_token_licensed(cfg, 0, picked)) {
                out[row] = kSamplerNonFiniteToken;
            } else {
                out[row] = picked;
                if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
            }
        }
        return;
    }

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    // No-op when the scratch/group path owns this shape (see sample_batch_launch).
    if (sampler_multiblock_ok(token_domain, static_cast<int>(gridDim.x), partial_blocks,
                              group_count)) {
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ unsigned long long merge_keys[kSamplerFallbackMergeKeys];

    if (token_domain <= kSamplerTileItems) {
        sampling_build_truncated_small(logits, base, token_domain, cfg, red_val, red_idx, cand_val,
                                       cand_idx, prob, &n_support);
    } else {
        sampling_build_truncated_block_fast(logits, base, token_domain, cfg, merge_keys,
                                            cand_val, cand_idx, prob, &n_support);
    }

    if (tid != 0) { return; }
    const int support = n_support;
    const float u     = sampling_uniform(cfg.seed, logical_positions[row], purpose, 0u);
    float acc         = 0.0f;
    int picked        = cand_idx[support - 1];
    for (int j = 0; j < support; ++j) {
        acc += prob[j]; // prob is normalized: goal == u
        if (u < acc) {
            picked = cand_idx[j];
            break;
        }
    }
    if (!sampling_selected_logit_is_finite(logits, base, picked) ||
        !sampling_token_licensed(cfg, 0, picked)) {
        out[row] = kSamplerNonFiniteToken;
        return;
    }
    out[row] = picked;
    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
}

__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const __nv_bfloat16* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int partial        = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = cfg_ptr[col];
    if (partial == 0 && threadIdx.x < kSamplerMergeCounters) {
        *sampling_merge_counter(workspace, col, static_cast<int>(threadIdx.x)) = 0;
    }

    __shared__ SamplingTileTopKStorage partial_storage;
    __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
    unsigned long long keys[kSamplerItemsPerThread];

    const bool greedy       = !(cfg.temperature > 0.0f);
    const bool adjusted     = !sampling_uses_raw_logits(cfg);
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_start    = partial * kSamplerPartialTileItems;
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int v = tile_start + item * blockDim.x + threadIdx.x;
        if (v < token_domain) {
            const float raw = __bfloat162float(logits[base + v]);
            const float x   = adjusted ? sampling_adjusted_logit(raw, v, cfg) : raw;
            keys[item]      = sampling_sort_key(x, v);
        } else {
            keys[item] = 0ull;
        }
    }
    if (greedy) {
        unsigned long long best = keys[0];
#pragma unroll
        for (int item = 1; item < kSamplerItemsPerThread; ++item) {
            if (keys[item] > best) { best = keys[item]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            const int off               = sampling_partial_offset(workspace, col, partial, 0);
            workspace.partial_keys[off] = best;
        }
        return;
    }
    // The bitonic top 64 beats a full sort of the tile at every cap (and the warp merge too, here).
    sampling_store_tile_wide(keys, cap, workspace, col, partial, partial_storage);
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_group_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t partial_blocks,
    std::int32_t group_count, SamplingWorkspace workspace) {
    const int group          = static_cast<int>(blockIdx.x);
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = cfg_ptr[col];
    __shared__ SamplingMergeStorage merge_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_last;
    __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];

    const bool greedy = !(cfg.temperature > 0.0f);
    const int cap     = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes the column's merge counters, so caller-owned
    // workspace does not rely on prior contents or a separate memset launch.

    // The launch holds the widest cap's level-1 nodes; a row of a smaller cap packs more partials
    // into each and leaves the rest idle.
    const int per_group = sampler_tree_fan(cap);
    const int active    = sampler_active_groups(partial_blocks, cap);
    if (group >= active) { return; }
    (void)group_count; // the launch's widest-cap count; the row's own is computed just above
    const int group_begin = group * per_group;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials > per_group) { group_partials = per_group; }

    if (greedy) {
        unsigned long long best = 0ull;
        for (int p = tid; p < group_partials; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, group_begin + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int out_off = sampling_partial_offset(workspace, col, partial_blocks + group, 0);
            workspace.partial_keys[out_off] = best;
            __threadfence();
            const int done = atomicAdd(sampling_merge_counter(workspace, col, 0), 1) + 1;
            is_last        = (done == active) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) { return; }

        best = 0ull;
        for (int p = tid; p < active; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, partial_blocks + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int picked = sampling_key_index(best);
            // This kernel never sees the logits, so the winner's own ordered value carries the
            // check. An empty key (0ull) decodes to NaN, which is the same rejection; a mask with
            // no licensed token leaves a -inf winner and is rejected the same way.
            if (picked == INT_MAX || !sampling_value_is_finite(sampling_key_float(best))) {
                out[col] = kSamplerNonFiniteToken;
            } else {
                out[col] = picked;
                if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
            }
            *sampling_merge_counter(workspace, col, 0) = 0;
        }
        return;
    }

    const int root = sampling_tree_merge(workspace, col, partial_blocks, cap, group, merge_storage, &is_last);
    if (root < 0) { return; }
    if (tid < cap) {
        const unsigned long long key = workspace.partial_keys[sampling_partial_offset(workspace, col, root, tid)];
        cand_val[tid]                = sampling_key_float(key);
        cand_idx[tid]                = sampling_key_index(key);
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col], purpose, 0u);
        float acc         = 0.0f;
        int picked        = cand_idx[support - 1];
        float picked_val  = cand_val[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                picked     = cand_idx[j];
                picked_val = cand_val[j];
                break;
            }
        }
        // The candidate's own adjusted value stands in for the logit: this kernel is fed by the
        // partial/group workspace and never receives the logits themselves.
        if (!sampling_value_is_finite(picked_val)) {
            out[col] = kSamplerNonFiniteToken;
        } else {
            out[col] = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        }
        sampling_clear_merge_counters(workspace, col);
    }
}

} // namespace ninfer::ops
