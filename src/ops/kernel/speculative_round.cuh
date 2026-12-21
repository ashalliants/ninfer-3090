#pragma once

// Implements: include/ninfer/ops/speculative_round.h
// Match: contiguous request-major state and BF16 verification logits.
// Algorithm assumptions: small vocabularies use one cooperative block; the
// registered full-vocabulary stochastic route uses the sampling partial/group
// pipeline and caller-owned workspace. Sparse acceptance and emission use one warp per request.

#include "ops/common/relaxed_accept.h"
#include "ops/common/warp.cuh"
#include "ops/kernel/sampling_device.cuh"
#include "ninfer/ops/speculative_round.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kSparseSpeculativeCandidates = 16;

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchors,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_positions,
                                                         const std::int32_t* current_extents,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    int extent    = current_extents[row];
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; j < T;
         j += blockDim.x * gridDim.x) {
        const int off = row * T + j;
        verify_ids[off] =
            j == 0 ? anchors[row] : (j <= extent ? drafts[row * k + j - 1] : anchors[row]);
        if (positions != nullptr) {
            positions[off] = base_positions[row] + (j <= extent ? j : extent);
        }
    }
}

// One block per row. A flagged row takes the copy as its drafts and, with sparse planes, the
// one-hot law of each copied token over 16 distinct candidate ids.
__global__ void speculative_overlay_copy_proposals_kernel(
    const std::int32_t* copy_rows, const std::int32_t* copy_drafts, std::int32_t* drafts,
    std::int32_t* candidates, float* proposal_q, std::int32_t k, std::int32_t token_domain) {
    const int row = static_cast<int>(blockIdx.x);
    if (copy_rows[row] == 0) { return; }
    const std::int32_t* source = copy_drafts + static_cast<std::size_t>(row) * k;
    for (int j = static_cast<int>(threadIdx.x); j < k; j += static_cast<int>(blockDim.x)) {
        drafts[static_cast<std::size_t>(row) * k + j] = source[j];
    }
    if (candidates == nullptr) { return; }
    const int planes = k * kSparseSpeculativeCandidates;
    for (int i = static_cast<int>(threadIdx.x); i < planes; i += static_cast<int>(blockDim.x)) {
        const int step      = i / kSparseSpeculativeCandidates;
        const int slot      = i - step * kSparseSpeculativeCandidates;
        std::int32_t id     = source[step] + slot;
        id                  = id >= token_domain ? id - token_domain : id;
        const std::size_t o = static_cast<std::size_t>(row) * planes + i;
        candidates[o]       = id;
        proposal_q[o]       = slot == 0 ? 1.0F : 0.0F;
    }
}

template <typename T>
__device__ inline T* speculative_workspace_offset(T* ptr, std::size_t byte_offset) {
    return ptr == nullptr
               ? nullptr
               : reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(ptr) + byte_offset);
}

__device__ inline SamplingWorkspace
speculative_workspace_row(SamplingWorkspace workspace, std::size_t row_stride, std::int32_t row) {
    const std::size_t offset = static_cast<std::size_t>(row) * row_stride;
    workspace.partial_keys   = speculative_workspace_offset(workspace.partial_keys, offset);
    workspace.dist_idx       = speculative_workspace_offset(workspace.dist_idx, offset);
    workspace.dist_prob      = speculative_workspace_offset(workspace.dist_prob, offset);
    workspace.dist_support   = speculative_workspace_offset(workspace.dist_support, offset);
    workspace.group_done     = speculative_workspace_offset(workspace.group_done, offset);
    workspace.speculative_finalize_count =
        speculative_workspace_offset(workspace.speculative_finalize_count, offset);
    return workspace;
}

// selection_is_finite has no default on purpose. A diverged forward pass gives the selected column
// an all-NaN logit row, which makes the acceptance comparisons meaningless as well as the
// correction token, and the round must fail rather than license plausible-looking garbage. The
// check used to be open-coded at each call site, so upstream's refactor into this helper silently
// dropped it from every one; making it a required argument means a new call site cannot compile
// without stating what it checked. Callers with no numeric in scope must pass true explicitly and
// say why.
template <bool UpdateTokenCounts>
__device__ __forceinline__ void
speculative_store_accept_result(const std::int32_t* row_drafts, std::int32_t k, std::int32_t row,
                                std::int32_t accepted_count, std::int32_t terminal_token,
                                std::int32_t* lengths, std::int32_t* anchors,
                                std::int32_t* row_tokens, std::int32_t* licensed_counts,
                                std::int32_t* accepted, const SamplingConfig* config,
                                bool selection_is_finite) {
    if (!selection_is_finite) {
        for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
        row_tokens[0]        = kSamplerNonFiniteToken;
        licensed_counts[row] = 1;
        accepted[row]        = 0;
        anchors[row]         = kSamplerNonFiniteToken;
        lengths[row] += 1;
        return;
    }
    for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { row_tokens[i] = row_drafts[i]; }
    row_tokens[accepted_count] = terminal_token;

    const int produced   = accepted_count + 1;
    licensed_counts[row] = produced;
    accepted[row]        = accepted_count;
    anchors[row]         = terminal_token;
    lengths[row] += produced;
    if constexpr (UpdateTokenCounts) {
        if (config->token_counts != nullptr) {
            for (int i = 0; i < produced; ++i) {
                atomicAdd(&config->token_counts[row_tokens[i]], 1);
            }
        }
    }
}

// Every column a greedy round commits from must be finite, not only the terminal.
//
// Columns before the divergence point are accepted *because* the target's argmax matched the
// draft. If such a column's logits are all NaN, that argmax is arbitrary, so the match is
// meaningless and the round licenses a token the target never actually endorsed -- and then
// advances past it, because a finite terminal further along still passes a terminal-only check.
// Testing the whole committed span [0, accepted_count] closes that: the span is exactly the set of
// columns whose verdicts the round is about to act on.
//
// `column_token(i)` returns the token this round would license at column i, so the caller decides
// where that comes from -- target ids for the target-token routes, workspace.dist_idx for the
// sampling-workspace ones.
template <typename ColumnToken>
__device__ __forceinline__ bool
speculative_commit_span_is_finite(const __nv_bfloat16* row_logits, std::int32_t accepted_count,
                                  std::int32_t physical_rows, ColumnToken column_token,
                                  const SamplingConfig* mask_config = nullptr) {
    for (int column = 0; column <= accepted_count; ++column) {
        const std::int32_t token = column_token(column);
        if (!sampling_selected_logit_is_finite(
                row_logits, static_cast<std::int64_t>(column) * physical_rows, token)) {
            return false;
        }
        // A token mask that licensed nothing at this position leaves an unlicensed winner.
        if (mask_config != nullptr && !sampling_token_licensed(*mask_config, column, token)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ float speculative_sparse_probability(const std::int32_t* candidate_ids,
                                                                const float* proposal_q,
                                                                std::int32_t token) {
    float probability = 0.0f;
#pragma unroll
    for (int candidate = 0; candidate < kSparseSpeculativeCandidates; ++candidate) {
        if (candidate_ids[candidate] == token) {
            probability = proposal_q[candidate];
            break;
        }
    }
    return probability;
}

// One warp owns a request. Each draft's acceptance event is independent given the provided
// path and its conditional p/q distributions; the first failed event determines the prefix.
// selection_is_finite has no default, for the same reason speculative_store_accept_result does not:
// a diverged forward pass gives the selected column an all-NaN row, and a round that licenses a
// plausible-looking token from it is worse than one that fails. Requiring the argument means a new
// caller cannot compile without stating what it checked.
// lane_token is lane i's accepted draft (read for i < accepted_count only).
__device__ __forceinline__ void speculative_sparse_warp_store(int lane_token, int k, int row,
                                                              int accepted_count, int terminal,
                                                              int* lengths, int* anchors,
                                                              int* licensed_tokens,
                                                              int* licensed_counts, int* accepted,
                                                              bool selection_is_finite) {
    const int lane = threadIdx.x & 31;
    if (!selection_is_finite) {
        // Same sentinel shape as the dense path: one licensed token, nothing accepted, the length
        // still advances by one so the caller's frontier stays consistent.
        if (lane <= k) {
            licensed_tokens[row * (k + 1) + lane] = lane == 0 ? kSamplerNonFiniteToken : 0;
        }
        if (lane == 0) {
            licensed_counts[row] = 1;
            accepted[row]        = 0;
            anchors[row]         = kSamplerNonFiniteToken;
            lengths[row] += 1;
        }
        return;
    }
    if (lane <= k)
        licensed_tokens[row * (k + 1) + lane] = lane < accepted_count    ? lane_token
                                                : lane == accepted_count ? terminal
                                                                         : 0;
    if (lane == 0) {
        licensed_counts[row] = accepted_count + 1;
        accepted[row]        = accepted_count;
        anchors[row]         = terminal;
        lengths[row] += accepted_count + 1;
    }
}

// The draft tree of a tree-verified round (see speculative_round.h). rows == nullptr: no tree, every
// row is a chain. Lane i of a row's warp handles column i, so a tree has at most 31 nodes here.
struct SparseDraftTree {
    const int* parents = nullptr;
    const int* rows    = nullptr;
    int* path          = nullptr;
};

__device__ __forceinline__ int speculative_tree_row_kind(const SparseDraftTree& tree, int row) {
    return tree.rows != nullptr ? tree.rows[row] : kDraftTreeChainRow;
}

// Writes the row's accepted path: lane i <= a holds the column of the path's i-th node in
// path_column, and every later column keeps its place. No tree: nothing to write.
__device__ __forceinline__ void speculative_tree_store_path(const SparseDraftTree& tree, int row,
                                                            int k, int a, int path_column) {
    const int lane = threadIdx.x & 31;
    if (tree.path != nullptr && lane <= k) tree.path[row * (k + 1) + lane] = lane <= a ? path_column : lane;
}

// One warp draws an entry from up to 64 weights, two a lane (entry lane and entry lane + 32), as
// one CDF in entry order: the first entry whose CDF passes u * mass; rounding past the end takes
// the last positive entry, and no mass (a NaN column) takes entry 0. Returns the entry's token
// and writes the mass.
__device__ __forceinline__ int speculative_warp_draw(const int (&token)[2], const float (&weight)[2],
                                                     int n, float u, float* mass_out) {
    const int lane = threadIdx.x & 31;
    float cdf[2]   = {weight[0], weight[1]};
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float earlier = __shfl_up_sync(0xffffffffU, cdf[half], offset);
            if (lane >= offset) cdf[half] += earlier;
        }
    }
    cdf[1] += __shfl_sync(0xffffffffU, cdf[0], 31);
    const float mass = __shfl_sync(0xffffffffU, cdf[1], 31);
    const float goal = u * mass;
    unsigned positive[2], candidates[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const bool live  = lane + 32 * half < n && weight[half] > 0.0f;
        positive[half]   = __ballot_sync(0xffffffffU, live);
        candidates[half] = __ballot_sync(0xffffffffU, live && goal < cdf[half]);
    }
    const int selected = !(mass > 0.0f)  ? 0
                         : candidates[0] ? __ffs(candidates[0]) - 1
                         : candidates[1] ? 32 + __ffs(candidates[1]) - 1
                         : positive[1]   ? 32 + 31 - __clz(positive[1])
                         : positive[0]   ? 31 - __clz(positive[0])
                                         : 0;
    *mass_out = mass;
    return __shfl_sync(0xffffffffU, selected < 32 ? token[0] : token[1], selected & 31);
}

// `logits` is the same verify-logit block the dense greedy path checks, laid out
// [row][column][physical_rows]; `physical_rows` is its innermost stride. It is read only to test
// the committed span for finiteness, so the greedy routes all refuse a NaN column alike.
// A greedy tree row walks its tree instead of the chain: from column 0, to the lowest child column
// whose draft is the current column's target token, while there is one.
__device__ __forceinline__ void speculative_sparse_warp_greedy(
    const int* target_tokens, const __nv_bfloat16* logits, const int* drafts, int* lengths,
    int* anchors, int* licensed_tokens, int* licensed_counts, int* accepted, int row, int extent,
    int k, int physical_rows, SparseDraftTree tree) {
    const int lane          = threadIdx.x & 31;
    const int* row_targets  = target_tokens + row * (k + 1);
    const int* row_drafts   = drafts + row * k;
    // Lane i's path column; columns past the accepted span keep their own.
    int path_column = lane;
    int a           = 0;
    if (speculative_tree_row_kind(tree, row) == kDraftTreeGreedyRow) {
        const bool node   = lane >= 1 && lane <= extent;
        const int parent  = node ? tree.parents[row * k + lane - 1] : -1;
        const int token   = node ? row_drafts[lane - 1] : -1;
        int current       = 0;
        while (a < extent) {
            const unsigned match =
                __ballot_sync(0xffffffffU, node && parent == current && token == row_targets[current]);
            if (match == 0U) break;
            current = __ffs(match) - 1;
            ++a;
            if (lane == a) path_column = current;
        }
    } else {
        const bool reject   = lane < extent && row_targets[lane] != row_drafts[lane];
        const unsigned mask = __ballot_sync(0xffffffffU, reject);
        a                   = mask ? __ffs(mask) - 1 : extent;
    }
    // `a` and `terminal` are warp-uniform -- `a` comes from a ballot, `terminal` from a uniform
    // load -- so every lane computes the same answer here. That is deliberate: the alternative is
    // computing it on one lane and shuffling, which costs more than the redundant load.
    const int terminal = row_targets[__shfl_sync(0xffffffffU, path_column, a)];
    const __nv_bfloat16* row_logits =
        logits + static_cast<std::int64_t>(row) * (k + 1) * physical_rows;
    // One lane per column of the committed span, so the whole span costs a single ballot rather
    // than the sequential loop the single-threaded routes need. `a <= extent <= k <= 15`, so the
    // span always fits inside the warp.
    const bool lane_is_non_finite =
        lane <= a && !sampling_selected_logit_is_finite(
                         row_logits, static_cast<std::int64_t>(path_column) * physical_rows,
                         row_targets[path_column]);
    const bool span_is_finite = __ballot_sync(0xffffffffU, lane_is_non_finite) == 0u;
    // Lane i's accepted draft is the draft of the path's (i + 1)-th column.
    const int next_column = __shfl_down_sync(0xffffffffU, path_column, 1);
    const int lane_token  = lane < a ? row_drafts[next_column - 1] : 0;
    speculative_sparse_warp_store(lane_token, k, row, a, terminal, lengths, anchors, licensed_tokens,
                                  licensed_counts, accepted, span_is_finite);
    speculative_tree_store_path(tree, row, k, span_is_finite ? a : 0, path_column);
}

__global__ __launch_bounds__(256) void speculative_accept_sparse_warp_greedy_kernel(
    const int* target_tokens, const __nv_bfloat16* logits, const int* drafts,
    const int* current_extents, int* lengths, int* anchors, int* licensed_tokens,
    int* licensed_counts, int* accepted, int k, int physical_rows, SparseDraftTree tree) {
    const int row    = threadIdx.x / 32;
    const int extent = min(k, max(0, current_extents[row]));
    speculative_sparse_warp_greedy(target_tokens, logits, drafts, lengths, anchors, licensed_tokens,
                                   licensed_counts, accepted, row, extent, k, physical_rows, tree);
}

// A sampled tree row (kDraftTreeSampledRow): recursive rejection sampling down the tree. At node n
// (column n, depth d) the target distribution r starts as column n's p; node n's children, in
// column order, were drawn from q_n without replacement (q_n is proposal_q[:, n] over
// candidate_ids[:, d]). Child x is accepted with probability min(1, r(x) / q(x)); on its rejection
// r becomes normalize(max(r - q, 0)) and q loses x and is renormalized. An accepted child is the
// next node; with no child accepted (or none at all) the terminal token is drawn from r.
// Uniforms: the j-th child tested at depth d takes (old length + d + 1, accept, j); the terminal
// takes (old length + A + 1, correction or, at a node without children, bonus, 0), so a tree
// whose nodes each have one child draws exactly as the chain does.
__device__ __forceinline__ void speculative_sparse_warp_tree_sample(
    SamplingWorkspace workspace, const int* drafts, const int* candidate_ids,
    const float* proposal_q, const SamplingConfig& cfg, int k, int row, int extent, int* lengths,
    int* anchors, int* licensed_tokens, int* licensed_counts, int* accepted, SparseDraftTree tree) {
    const int lane       = threadIdx.x & 31;
    const int old_length = lengths[row];
    const bool node      = lane >= 1 && lane <= extent;
    const int parent     = node ? tree.parents[row * k + lane - 1] : -1;
    const int draft      = node ? drafts[row * k + lane - 1] : -1;
    int path_column      = lane;
    int current = 0, depth = 0, terminal = 0;
    float mass = 0.0f;
    // Every column the walk reads must be finite: a NaN column's residual clamps to zero mass,
    // which alone would pass for a finite draw.
    bool columns_finite = true;
    while (true) {
        const int n     = workspace.dist_support[current];
        int token[2]    = {0, 0};
        float weight[2] = {0.0f, 0.0f};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int entry = lane + 32 * half;
            if (entry < n) {
                token[half]  = workspace.dist_idx[sampling_dist_offset(current, entry)];
                weight[half] = workspace.dist_prob[sampling_dist_offset(current, entry)];
            }
        }
        columns_finite = columns_finite && sampling_value_is_finite(warp_sum(weight[0] + weight[1]));
        unsigned children   = __ballot_sync(0xffffffffU, node && parent == current);
        const bool branches = children != 0U;
        int q_id            = -1;
        float q             = 0.0f;
        if (branches && lane < kSparseSpeculativeCandidates) {
            q_id = candidate_ids[(row * k + depth) * kSparseSpeculativeCandidates + lane];
            q    = proposal_q[(row * k + current) * kSparseSpeculativeCandidates + lane];
        }
        int next = 0;
        for (int tested = 0; children != 0U; ++tested) {
            const int child = __ffs(children) - 1;
            children &= children - 1U;
            const int x        = __shfl_sync(0xffffffffU, draft, child);
            const float r_mass = warp_sum(weight[0] + weight[1]);
            const float r_x =
                warp_sum((token[0] == x ? weight[0] : 0.0f) + (token[1] == x ? weight[1] : 0.0f));
            const unsigned at = __ballot_sync(0xffffffffU, q_id == x);
            const float q_x   = __shfl_sync(0xffffffffU, q, at ? __ffs(at) - 1 : 0);
            const float p_x   = r_mass > 0.0f ? r_x / r_mass : 0.0f;
            const float u     = sampling_uniform(cfg.seed, old_length + depth + 1,
                                                 kSamplePurposeSpeculativeAccept,
                                                 static_cast<unsigned>(tested));
            if (at != 0U && (p_x >= q_x || u * q_x < p_x)) {
                next = child;
                break;
            }
            // Rejected: r <- max(r / mass - q, 0), then q without x, renormalized.
            float q_token[2] = {0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < kSparseSpeculativeCandidates; ++c) {
                const int id    = __shfl_sync(0xffffffffU, q_id, c);
                const float val = __shfl_sync(0xffffffffU, q, c);
                if (token[0] == id) q_token[0] = val;
                if (token[1] == id) q_token[1] = val;
            }
            const float inverse = r_mass > 0.0f ? 1.0f / r_mass : 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half)
                weight[half] = fmaxf(weight[half] * inverse - q_token[half], 0.0f);
            if (q_id == x) q = 0.0f;
            const float q_mass = warp_sum(q);
            q                  = q_mass > 0.0f ? q / q_mass : 0.0f;
        }
        if (next != 0) {
            current = next;
            ++depth;
            if (lane == depth) path_column = current;
            continue;
        }
        const int purpose =
            branches ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
        const float u = sampling_uniform(cfg.seed, old_length + depth + 1, purpose, 0);
        terminal      = speculative_warp_draw(token, weight, n, u, &mass);
        break;
    }
    // mass is what the terminal drew from; a NaN column makes it NaN (see the chain's guard).
    const bool finite     = columns_finite && sampling_value_is_finite(mass);
    const int next_column = __shfl_down_sync(0xffffffffU, path_column, 1);
    const int lane_token  = lane < depth ? drafts[row * k + next_column - 1] : 0;
    speculative_sparse_warp_store(lane_token, k, row, depth, terminal, lengths, anchors,
                                  licensed_tokens, licensed_counts, accepted, finite);
    speculative_tree_store_path(tree, row, k, finite ? depth : 0, path_column);
}

// Relaxed (relaxed drafting) adds the threshold keep to the sampled rule and has lane 0 write
// relaxed_kept[row]; the false instance ignores relaxed_kept.
template <bool Relaxed>
__device__ __forceinline__ void speculative_sparse_warp_accept(
    SamplingWorkspace workspace, const __nv_bfloat16* logits, const int* drafts,
    const int* candidate_ids, const float* proposal_q, const SamplingConfig& cfg, int k, int row,
    int extent, bool greedy, int* lengths, int* anchors, int* licensed_tokens, int* licensed_counts,
    int* accepted, int physical_rows, int* relaxed_kept, SparseDraftTree tree) {
    const int lane = threadIdx.x & 31;
    if (!greedy && speculative_tree_row_kind(tree, row) == kDraftTreeSampledRow) {
        // A sampled tree row has no relaxed threshold (candidate_selector_tree's eligibility).
        speculative_sparse_warp_tree_sample(workspace, drafts, candidate_ids, proposal_q, cfg, k, row,
                                            extent, lengths, anchors, licensed_tokens,
                                            licensed_counts, accepted, tree);
        if constexpr (Relaxed) {
            if (lane == 0) relaxed_kept[row] = 0;
        }
        return;
    }
    const int old_length = lengths[row];
    bool reject          = false;
    // Relaxed only: lane i may relax when drafts[0..i] hold no added token (a ballot over the
    // window, then the lanes up to and including this one), and records whether it did.
    bool relax_eligible = false;
    bool relaxed_lane   = false;
    if constexpr (Relaxed) {
        const bool special =
            lane < extent && !relaxed_draft_ordinary(drafts[row * k + lane], cfg.added_token_floor);
        const unsigned specials = __ballot_sync(0xffffffffU, special);
        const unsigned through  = (2U << lane) - 1U; // lanes 0..lane (lane 31: every lane)
        relax_eligible          = (specials & through) == 0U;
    }
    if (lane < extent) {
        const int d = drafts[row * k + lane];
        if (greedy)
            reject = workspace.dist_idx[sampling_dist_offset(lane, 0)] != d;
        else {
            const int support = workspace.dist_support[lane];
            float pd          = 0.0f;
            for (int j = 0; j < support; ++j) {
                const int at = sampling_dist_offset(lane, j);
                if (workspace.dist_idx[at] == d) {
                    pd = workspace.dist_prob[at];
                    break;
                }
            }
            const int at   = (row * k + lane) * kSparseSpeculativeCandidates;
            const float qd = speculative_sparse_probability(candidate_ids + at, proposal_q + at, d);
            const float u  = sampling_uniform(cfg.seed, old_length + lane + 1,
                                              kSamplePurposeSpeculativeAccept, 0);
            if constexpr (Relaxed) {
                const bool exact = exact_accept(pd, qd, u);
                const bool keep  = relaxed_keep(pd, cfg.relaxed_threshold, relax_eligible);
                reject           = !(exact || keep);
                relaxed_lane     = !exact && keep;
            } else {
                reject = !(pd >= qd || u * qd < pd);
            }
        }
    }
    const unsigned failures = __ballot_sync(0xffffffffU, reject);
    const int a             = failures ? __ffs(failures) - 1 : extent;
    unsigned relaxed_lanes  = 0U;
    if constexpr (Relaxed) { relaxed_lanes = __ballot_sync(0xffffffffU, relaxed_lane); }
    int terminal;
    // Whether the commit is backed by a finite selection. Tracked as a bool, not as the weight
    // itself, because the greedy branch has no weight to carry: its producer writes only
    // dist_idx (see the greedy store in the SparseProposal finalize kernel), so dist_prob at
    // this offset is caller-owned scratch that this round never wrote. Reading it would make the
    // guard depend on stale memory and could reject a perfectly good terminal -- worse than the
    // gap it closes. Per-row greedy inside a mixed batch is a supported route, not a corner.
    //
    // The greedy branch instead tests the raw verify logit of the token it is about to license,
    // which is the same source every other greedy route uses. This route is reached with penalties
    // applied to the selecting score; the underlying logit is unaffected by that and is still what
    // says whether the forward pass diverged.
    bool terminal_is_finite;
    if (greedy) {
        terminal = workspace.dist_idx[sampling_dist_offset(a, 0)];
        const __nv_bfloat16* row_logits =
            logits + static_cast<std::int64_t>(row) * (k + 1) * physical_rows;
        // The whole committed span, one lane per column, for the reason given at
        // speculative_commit_span_is_finite: a matched column whose logits are all NaN matched by
        // accident. The tokens come from dist_idx here rather than from target ids, because that
        // is what this route's acceptance comparison above reads.
        // A token mask that licensed nothing leaves an unlicensed winner; it is refused the same
        // way.
        const int lane_token = lane <= a ? workspace.dist_idx[sampling_dist_offset(lane, 0)] : 0;
        const bool lane_is_non_finite =
            lane <= a && (!sampling_selected_logit_is_finite(
                              row_logits, static_cast<std::int64_t>(lane) * physical_rows,
                              lane_token) ||
                          !sampling_token_licensed(cfg, lane, lane_token));
        terminal_is_finite = __ballot_sync(0xffffffffU, lane_is_non_finite) == 0u;
    } else {
        // The support holds up to kSamplerCandidateCap = 64 entries, two a lane.
        static_assert(kSamplerCandidateCap == 64, "two support entries a lane");
        const int n     = workspace.dist_support[a];
        int token[2]    = {0, 0};
        float weight[2] = {0.0f, 0.0f};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int entry = lane + 32 * half;
            if (entry < n) {
                const int at = sampling_dist_offset(a, entry);
                token[half]  = workspace.dist_idx[at];
                weight[half] = workspace.dist_prob[at];
                if (a < extent) {
                    const int q_at = (row * k + a) * kSparseSpeculativeCandidates;
                    weight[half]   = fmaxf(weight[half] - speculative_sparse_probability(
                                                              candidate_ids + q_at,
                                                              proposal_q + q_at, token[half]),
                                           0.0f);
                }
            }
        }
        const int purpose =
            a < extent ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
        const float u = sampling_uniform(cfg.seed, old_length + a + 1, purpose, 0);
        float mass    = 0.0f;
        terminal      = speculative_warp_draw(token, weight, n, u, &mass);
        // mass is the residual probability the selection drew from, and the stochastic branch does
        // write dist_prob, so this one is real. A NaN column makes mass NaN, and the draw then
        // takes entry 0 -- committing that token would be exactly the
        // arbitrary licence this guard exists to prevent.
        terminal_is_finite = sampling_value_is_finite(mass);
    }
    speculative_sparse_warp_store(lane < k ? drafts[row * k + lane] : 0, k, row, a, terminal,
                                  lengths, anchors, licensed_tokens, licensed_counts, accepted,
                                  terminal_is_finite);
    speculative_tree_store_path(tree, row, k, 0, lane);
    if constexpr (Relaxed) {
        // Only the accepted prefix counts: a <= extent <= 15, so the mask fits.
        if (lane == 0) {
            relaxed_kept[row] =
                terminal_is_finite ? __popc(relaxed_lanes & ((1U << a) - 1U)) : 0;
        }
    }
}

// Commits the round's accepted tokens plus one correction/bonus token, then
// advances the target length. The greedy branch
// (config temperature <= 0) is bit-identical to the original argmax accept: keep
// the longest draft prefix whose target argmax matches, then take the target
// argmax at the divergence column. The sampling branch (temperature > 0) runs
// distribution-correct speculative rejection sampling over the verify logits with
// a one-hot (greedy) draft: accept drafts[i] with probability p_i(drafts[i]) under
// the truncated target distribution, resample from the masked residual on the
// first rejection, and draw a bonus from the last column when every draft accepts.
// The draft-proposal path stays greedy, so q is one-hot and the accept test
// collapses to `u < p_i(drafts[i])`. Launch with a single block of kSamplerBlock
// threads; only thread 0 performs the sequential accept/commit while the whole
// block cooperates on the per-column truncated-distribution build.
// Relaxed (relaxed drafting, see speculative_round.h) adds the threshold keep to the sampling
// branch and writes relaxed_kept[row]; the false instance ignores relaxed_kept and is the exact Op.
template <bool Relaxed>
__launch_bounds__(kSamplerBlock) __global__ void speculative_accept_greedy_drafts_kernel(
    const std::int32_t* target_tokens, const __nv_bfloat16* logits, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, std::int32_t* relaxed_kept) {
    const int tid                   = threadIdx.x;
    const int row                   = static_cast<int>(blockIdx.x);
    const int cols                  = k + 1;
    int extent                      = current_extents[row];
    extent                          = extent < 0 ? 0 : (extent > k ? k : extent);
    const SamplingConfig cfg        = configs[row];
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    const __nv_bfloat16* row_logits =
        logits + static_cast<std::int64_t>(row) * cols * physical_rows;

    if (!(cfg.temperature > 0.0f) && sampling_uses_raw_logits(cfg)) {
        if (tid == 0) {
            int a = 0;
            while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }
            const int t_star = row_targets[a];

            const std::int64_t t_star_base = static_cast<std::int64_t>(a) * physical_rows;
            speculative_store_accept_result<true>(
                row_drafts, k, row, a, t_star, lengths, anchors, row_tokens, licensed_counts,
                accepted, &cfg,
                sampling_selected_logit_is_finite(row_logits, t_star_base, t_star));
            if constexpr (Relaxed) { relaxed_kept[row] = 0; }
        }
        return;
    }

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ unsigned long long merge_keys[kSamplerFallbackMergeKeys];
    __shared__ int n_support;
    __shared__ int a_sh;
    __shared__ int done_sh;
    __shared__ int tstar_sh;
    __shared__ int L_sh;
    // Set when any column of the committed span selected a non-finite logit -- see
    // speculative_commit_span_is_finite. Accumulated as the greedy loop below walks the columns,
    // which is cheaper than a second pass over the same logits.
    __shared__ int span_non_finite_sh;

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    // No-op when the scratch/group path owns this shape.
    if (sampler_multiblock_ok(token_domain, cols, partial_blocks, group_count)) { return; }

    if (tid == 0) {
        a_sh               = 0;
        done_sh            = 0;
        tstar_sh           = 0;
        L_sh               = lengths[row];
        span_non_finite_sh = 0;
    }
    __syncthreads();

    if (!(cfg.temperature > 0.0f)) {
        for (int i = 0; i <= extent; ++i) {
            const std::int64_t base = static_cast<std::int64_t>(i) * physical_rows;
            float best_value        = -CUDART_INF_F;
            int best_index          = INT_MAX;
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float value = sampling_adjusted_logit(__bfloat162float(row_logits[base + v]),
                                                            v, cfg, row_drafts, i);
                if (sampling_better(value, v, best_value, best_index)) {
                    best_value = value;
                    best_index = v;
                }
            }
            red_val[tid] = best_value;
            red_idx[tid] = best_index;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride && sampling_better(red_val[tid + stride], red_idx[tid + stride],
                                                    red_val[tid], red_idx[tid])) {
                    red_val[tid] = red_val[tid + stride];
                    red_idx[tid] = red_idx[tid + stride];
                }
                __syncthreads();
            }
            if (tid == 0) {
                const int selected = red_idx[0];
                // Every column this loop visits is part of the committed span: the ones that match
                // are accepted, and the one that does not becomes the terminal. A NaN column's
                // argmax is arbitrary, so a match against it is meaningless -- record it here
                // rather than testing only the terminal after the loop.
                if (!sampling_selected_logit_is_finite(row_logits, base, selected) ||
                    !sampling_token_licensed(cfg, i, selected)) {
                    span_non_finite_sh = 1;
                }
                if (i < extent && selected == row_drafts[i]) {
                    a_sh = i + 1;
                } else {
                    tstar_sh = selected;
                    done_sh  = 1;
                }
            }
            __syncthreads();
            if (done_sh) { break; }
        }

        if (tid == 0) {
            const int a     = a_sh;
            const int tstar = tstar_sh;
            speculative_store_accept_result<true>(
                row_drafts, k, row, a, tstar, lengths, anchors, row_tokens, licensed_counts,
                accepted, &cfg, span_non_finite_sh == 0);
            if constexpr (Relaxed) { relaxed_kept[row] = 0; }
        }
        return;
    }

    // Relaxed only, thread 0's: whether the window so far holds no added token, and the drafts the
    // threshold kept that the exact rule rejected.
    bool relax_open = cfg.relaxed_threshold > 0.0f;
    int relaxed     = 0;
    for (int i = 0; i <= extent; ++i) {
        // Column i is only reached when drafts[0..i-1] were all accepted, so the
        // round-local penalty overlay for this column is exactly those i drafts.
        const std::int64_t base = static_cast<std::int64_t>(i) * physical_rows;
        if (token_domain <= kSamplerTileItems) {
            sampling_build_truncated_small(row_logits, base, token_domain, cfg, red_val, red_idx,
                                           cand_val, cand_idx, prob, &n_support, row_drafts, i);
        } else {
            sampling_build_truncated_block_fast(row_logits, base, token_domain, cfg, merge_keys, cand_val, cand_idx, prob, &n_support,
                                                row_drafts, i);
        }
        if (tid == 0 && done_sh == 0) {
            const int L = L_sh;
            if (i < extent) {
                const int d = row_drafts[i];
                float pd    = 0.0f;
                for (int j = 0; j < n_support; ++j) {
                    if (cand_idx[j] == d) {
                        pd = prob[j];
                        break;
                    }
                }
                const float u =
                    sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                bool keep = u < pd;
                if constexpr (Relaxed) {
                    relax_open = relax_open && relaxed_draft_ordinary(d, cfg.added_token_floor);
                    if (!keep && relaxed_keep(pd, cfg.relaxed_threshold, relax_open)) {
                        keep = true;
                        ++relaxed;
                    }
                }
                if (keep) {
                    a_sh = i + 1; // accept drafts[i], keep verifying
                } else {
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar_sh       = sampling_pick_from_support(cand_idx, prob, n_support, d, ur);
                    done_sh        = 1;
                }
            } else {
                // Every draft accepted: bonus token from the last verify column.
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar_sh = sampling_pick_from_support(cand_idx, prob, n_support, -1, u);
                done_sh  = 1;
            }
        }
        __syncthreads();
        if (done_sh) { break; }
    }

    if (tid == 0) {
        const int a     = a_sh;
        const int tstar = tstar_sh;
        const std::int64_t tstar_base = static_cast<std::int64_t>(a) * physical_rows;
        const bool finite = sampling_selected_logit_is_finite(row_logits, tstar_base, tstar);
        speculative_store_accept_result<true>(row_drafts, k, row, a, tstar, lengths, anchors,
                                              row_tokens, licensed_counts, accepted, &cfg, finite);
        if constexpr (Relaxed) { relaxed_kept[row] = finite ? relaxed : 0; }
    }
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const __nv_bfloat16* logits, const std::int32_t* drafts, const std::int32_t* current_extents,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t cols, std::int32_t k, SamplingWorkspace workspace,
    std::size_t workspace_row_stride) {
    const int row     = static_cast<int>(blockIdx.z);
    const int col     = static_cast<int>(blockIdx.y);
    const int partial = static_cast<int>(blockIdx.x);
    int extent        = current_extents[row];
    extent            = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = configs[row];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool raw_scores    = sampling_uses_raw_logits(cfg);
    if ((greedy && raw_scores) || token_domain <= kSamplerTileItems) { return; }
    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);
    if (partial == 0 && threadIdx.x < kSamplerMergeCounters) {
        *sampling_merge_counter(workspace, col, static_cast<int>(threadIdx.x)) = 0;
        if (col == 0 && threadIdx.x == 0) { *workspace.speculative_finalize_count = 0; }
    }

    __shared__ SamplingPartialTopKStorage topk_storage;
    __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];

    const int cap                  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base        = (static_cast<std::int64_t>(row) * cols + col) * physical_rows;
    const std::int32_t* row_drafts = drafts + row * k;
    const int tile_start           = partial * kSamplerPartialTileItems;
    if (raw_scores) {
        unsigned int keys[kSamplerItemsPerThread];
#pragma unroll
        for (int item = 0; item < kSamplerItemsPerThread; ++item) {
            const int tile_index = item * blockDim.x + threadIdx.x;
            const int v          = tile_start + tile_index;
            // raw_scores: no token mask and no penalty, so the BF16 logits are the scores.
            keys[item] =
                v < token_domain ? sampling_bf16_tile_sort_key(logits[base + v], tile_index) : 0u;
        }
        if (cap <= kSamplerWarpSelectMaxCap) {
            sampling_store_bf16_tile_topk(keys, cap, tile_start, workspace, col, partial, topk_storage.bf16);
            return;
        }
        unsigned long long wide[kSamplerItemsPerThread];
#pragma unroll
        for (int item = 0; item < kSamplerItemsPerThread; ++item) {
            wide[item] = sampling_expand_bf16_tile_sort_key(keys[item], tile_start);
        }
        sampling_store_tile_wide(wide, cap, workspace, col, partial, topk_storage.fp32);
        return;
    }

    unsigned long long keys[kSamplerItemsPerThread];
    // Column col's penalty overlay is the first `col` drafts (see accept loop), and its token mask
    // is the col-th mask; applying both before top-k selection lets them change the candidate set,
    // not just the post-truncation probabilities.
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int v = tile_start + item * blockDim.x + threadIdx.x;
        if (v < token_domain) {
            const __nv_bfloat16 raw = logits[base + v];
            keys[item]              = sampling_sort_key(
                sampling_adjusted_logit(__bfloat162float(raw), v, cfg, row_drafts, col), v);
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
    if (cap <= kSamplerWarpSelectMaxCap) {
        sampling_store_tile_topk(keys, cap, workspace, col, partial, topk_storage.fp32);
    } else {
        sampling_store_tile_wide(keys, cap, workspace, col, partial, topk_storage.fp32);
    }
}

// Relaxed (relaxed drafting, see speculative_round.h) adds the threshold keep to the sampled rule
// and writes relaxed_kept[row]; the false instances ignore relaxed_kept and are the exact Op.
template <bool SparseProposal, bool Relaxed>
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const __nv_bfloat16* logits, const std::int32_t* drafts,
    const std::int32_t* candidate_ids, const float* proposal_q, const std::int32_t* current_extents,
    std::int32_t* lengths, std::int32_t* anchors, std::int32_t* licensed_tokens,
    std::int32_t* licensed_counts, std::int32_t* accepted, const SamplingConfig* configs,
    std::int32_t token_domain, std::int32_t cols, std::int32_t partial_blocks,
    std::int32_t group_count, std::int32_t physical_rows, SamplingWorkspace workspace,
    std::size_t workspace_row_stride, std::int32_t* relaxed_kept, SparseDraftTree tree) {
    const int row   = static_cast<int>(blockIdx.z);
    const int group = static_cast<int>(blockIdx.x);
    const int col   = static_cast<int>(blockIdx.y);
    const int tid   = threadIdx.x;
    const int k     = cols - 1;
    int extent      = current_extents[row];
    extent          = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg        = configs[row];
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    if (token_domain <= kSamplerTileItems) { return; }
    const bool greedy = !(cfg.temperature > 0.0f);

    if (greedy && sampling_uses_raw_logits(cfg)) {
        if constexpr (SparseProposal) {
            if (tid < 32 && col == 0 && group == 0)
                speculative_sparse_warp_greedy(target_tokens, logits, drafts, lengths, anchors,
                                               licensed_tokens, licensed_counts, accepted, row,
                                               extent, k, physical_rows, tree);
            if constexpr (Relaxed) {
                if (tid == 0 && col == 0 && group == 0) { relaxed_kept[row] = 0; }
            }
        } else {

            if (tid == 0 && col == 0 && group == 0) {
                int a = 0;
                while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }
                const int t_star = row_targets[a];
                // Dense only: this statement lives in the else of `if constexpr (SparseProposal)`, so it
                // is instantiated with SparseProposal == false and token counts are updated.
                // Spelled `true` rather than `!SparseProposal` because the double negative
                // reads as if it could disable the counts here, which it cannot.
                static_assert(!SparseProposal, "dense finalize path only");
                const __nv_bfloat16* row_logits =
                    logits + static_cast<std::int64_t>(row) * cols * physical_rows;
                speculative_store_accept_result<true>(
                    row_drafts, k, row, a, t_star, lengths, anchors, row_tokens, licensed_counts,
                    accepted, &cfg,
                    speculative_commit_span_is_finite(
                        row_logits, a, physical_rows,
                        [&](std::int32_t column) { return row_targets[column]; }));
                if constexpr (Relaxed) { relaxed_kept[row] = 0; }
            }
        }
        return;
    }


    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);

    __shared__ SamplingMergeStorage merge_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int arrived;

    const int cap = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes all caller-owned counters. CUDA
    // stream ordering makes those writes visible before this launch begins.

    // The launch holds the widest cap's level-1 nodes; a row of a smaller cap uses fewer.
    if (group >= sampler_active_groups(partial_blocks, cap)) { return; }
    (void)group_count; // the launch's widest-cap count; the row's own is computed just above
    const int root = sampling_tree_merge(workspace, col, partial_blocks, cap, group, merge_storage, &arrived);
    if (root < 0) { return; }
    if (tid < cap) {
        const unsigned long long key = workspace.partial_keys[sampling_partial_offset(workspace, col, root, tid)];
        cand_val[tid]                = sampling_key_float(key);
        cand_idx[tid]                = sampling_key_index(key);
    }
    __syncthreads();

    if constexpr (SparseProposal) {
        __shared__ int last_column;
        if (greedy) {
            if (tid == 0) {
                workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
                sampling_clear_merge_counters(workspace, col);
                __threadfence();
                last_column = atomicAdd(workspace.speculative_finalize_count, 1) + 1 == extent + 1;
            }
            __syncthreads();
            if (last_column && tid < 32)
                speculative_sparse_warp_accept<Relaxed>(
                    workspace, logits, drafts, candidate_ids, proposal_q, cfg, k, row, extent,
                    true, lengths, anchors, licensed_tokens, licensed_counts, accepted,
                    physical_rows, relaxed_kept, tree);
            if (last_column && tid == 0) *workspace.speculative_finalize_count = 0;
            return;
        }
        sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
        if (tid == 0) {
            workspace.dist_support[col] = n_support;
            for (int j = 0; j < n_support; ++j) {
                const int at            = sampling_dist_offset(col, j);
                workspace.dist_idx[at]  = cand_idx[j];
                workspace.dist_prob[at] = prob[j];
            }
            sampling_clear_merge_counters(workspace, col);
            __threadfence();
            last_column = atomicAdd(workspace.speculative_finalize_count, 1) + 1 == extent + 1;
        }
        __syncthreads();
        if (last_column && tid < 32)
            speculative_sparse_warp_accept<Relaxed>(workspace, logits, drafts, candidate_ids,
                                                    proposal_q, cfg, k, row, extent, false, lengths,
                                                    anchors, licensed_tokens, licensed_counts,
                                                    accepted, physical_rows, relaxed_kept, tree);
        if (last_column && tid == 0) *workspace.speculative_finalize_count = 0;
        return;
    } else {

        if (greedy) {
            if (tid == 0) {
                workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
                sampling_clear_merge_counters(workspace, col);
                __threadfence();
                const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
                if (done_cols == extent + 1) {
                    int a     = 0;
                    int tstar = 0;
                    for (int i = 0; i <= extent; ++i) {
                        const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                        if (i < extent && selected == row_drafts[i]) {
                            a = i + 1;
                            continue;
                        }
                        tstar = selected;
                        break;
                    }
                    // This is the penalized greedy route: presence/frequency penalties changed the
                    // score that selected tstar, but the raw verify logit is still what says
                    // whether the forward pass diverged, and a NaN row is NaN before any penalty is
                    // applied. The greedy branch writes only dist_idx, so there is no probability
                    // to test -- but the logits themselves are in scope, which is what the
                    // no-penalty route above tests too.
                    // Dense only: this statement lives in the else of `if constexpr (SparseProposal)`, so it
                    // is instantiated with SparseProposal == false and token counts are updated.
                    // Spelled `true` rather than `!SparseProposal` because the double negative
                    // reads as if it could disable the counts here, which it cannot.
                    static_assert(!SparseProposal, "dense finalize path only");
                    const __nv_bfloat16* row_logits =
                        logits + static_cast<std::int64_t>(row) * cols * physical_rows;
                    speculative_store_accept_result<true>(
                        row_drafts, k, row, a, tstar, lengths, anchors, row_tokens, licensed_counts,
                        accepted, &cfg,
                        speculative_commit_span_is_finite(
                            row_logits, a, physical_rows,
                            [&](std::int32_t column) {
                                return workspace.dist_idx[sampling_dist_offset(column, 0)];
                            },
                            &cfg));
                    if constexpr (Relaxed) { relaxed_kept[row] = 0; }
                    *workspace.speculative_finalize_count = 0;
                }
            }
            return;
        }

        sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

        if (tid == 0) {
            workspace.dist_support[col] = n_support;
            for (int j = 0; j < n_support; ++j) {
                const int off            = sampling_dist_offset(col, j);
                workspace.dist_idx[off]  = cand_idx[j];
                workspace.dist_prob[off] = prob[j];
            }
            sampling_clear_merge_counters(workspace, col);
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == extent + 1) {
                const int L      = lengths[row];
                int a            = 0;
                int tstar        = 0;
                float tstar_prob = 0.0f;
                // Relaxed only: whether the window so far holds no added token, and the drafts
                // the threshold kept that the exact rule rejected.
                bool relax_open = cfg.relaxed_threshold > 0.0f;
                int relaxed     = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int n            = workspace.dist_support[i];
                    const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                    const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                    if (i < extent) {
                        const int d = row_drafts[i];
                        float pd    = 0.0f;
                        for (int j = 0; j < n; ++j) {
                            if (dist_idx[j] == d) {
                                pd = dist_prob[j];
                                break;
                            }
                        }
                        const float u           = sampling_uniform(cfg.seed, L + i + 1,
                                                                   kSamplePurposeSpeculativeAccept, 0u);
                        bool accept_draft = u < pd;
                        if constexpr (Relaxed) {
                            relax_open =
                                relax_open && relaxed_draft_ordinary(d, cfg.added_token_floor);
                            if (!accept_draft &&
                                relaxed_keep(pd, cfg.relaxed_threshold, relax_open)) {
                                accept_draft = true;
                                ++relaxed;
                            }
                        }
                        if (accept_draft) {
                            a = i + 1;
                            continue;
                        }
                        const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                          kSamplePurposeSpeculativeCorrection, 0u);

                        tstar      = sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                        tstar_prob = dist_prob[0];

                        break;
                    }
                    const float u = sampling_uniform(cfg.seed, L + extent + 1,
                                                     kSamplePurposeSpeculativeBonus, 0u);
                    tstar         = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
                    tstar_prob    = dist_prob[0];
                }
                // Dense only: this statement lives in the else of `if constexpr (SparseProposal)`, so it
                // is instantiated with SparseProposal == false and token counts are updated.
                // Spelled `true` rather than `!SparseProposal` because the double negative
                // reads as if it could disable the counts here, which it cannot.
                static_assert(!SparseProposal, "dense finalize path only");
                const bool finite = sampling_value_is_finite(tstar_prob);
                speculative_store_accept_result<true>(row_drafts, k, row, a, tstar, lengths,
                                                      anchors, row_tokens, licensed_counts,
                                                      accepted, &cfg, finite);
                if constexpr (Relaxed) { relaxed_kept[row] = finite ? relaxed : 0; }
                *workspace.speculative_finalize_count = 0;
            }
        }
        return;
    }

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        sampling_clear_merge_counters(workspace, col);
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            const int L = lengths[row];
            int a       = 0;
            int tstar   = 0;
            float tstar_prob = 0.0f;
            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (i < extent) {
                    const int d = row_drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar          = sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    tstar_prob     = dist_prob[0];
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar      = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
                tstar_prob = dist_prob[0];
            }
            speculative_store_accept_result<true>(row_drafts, k, row, a, tstar, lengths, anchors,
                                                  row_tokens, licensed_counts, accepted, &cfg,
                                                  sampling_value_is_finite(tstar_prob));
            *workspace.speculative_finalize_count = 0;
        }
    }
}

__global__ void speculative_select_accepted_hidden_kernel(const __nv_bfloat16* hidden,
                                                          const std::int32_t* selectors,
                                                          __nv_bfloat16* out, std::int32_t rows,
                                                          std::int32_t cols) {
    const int batch = static_cast<int>(blockIdx.y);
    const int row   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const int col = selectors[batch];
    if (col < 0 || col >= cols) { return; }
    out[static_cast<std::int64_t>(batch) * rows + row] =
        hidden[(static_cast<std::int64_t>(batch) * cols + col) * rows + row];
}

__global__ void proposal_remap_token_ids_kernel(std::int32_t* proposal_tokens,
                                                std::int32_t proposal_count,
                                                const std::int32_t* id_map, std::int32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= proposal_count) { return; }
    const int idx = proposal_tokens[i];
    if (idx >= 0 && idx < n) { proposal_tokens[i] = id_map[idx]; }
}

} // namespace ninfer::ops
