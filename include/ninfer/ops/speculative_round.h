#pragma once

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

struct SpeculativeAcceptExecutionEnvelope {
    // Execution promise: every row has temperature<=0, both penalties disabled and no token mask.
    // When false, the general route remains valid for any supported mixture of greedy and
    // stochastic rows.
    bool all_rows_greedy_without_penalties = false;
};

// How a row of a tree-verified round was drafted (SpeculativeDraftTree::rows, written by
// candidate_selector_tree in ninfer/ops/draft_tree.h).
inline constexpr std::int32_t kDraftTreeChainRow   = 0; // the chain: column i + 1 follows column i
inline constexpr std::int32_t kDraftTreeGreedyRow  = 1; // a tree, accepted by the target argmax
inline constexpr std::int32_t kDraftTreeSampledRow = 2; // a tree, accepted by rejection sampling

// A round whose drafts form a tree over the verify columns (see speculative_accept_sparse_drafts).
// parents I32 [K,B]: parents[n-1,b] is the column of node n's parent, below n. rows I32 [B]: each
// row's kDraftTree*Row. path I32 [K+1,B]: written, the accepted path's columns.
struct SpeculativeDraftTree {
    Tensor parents;
    Tensor rows;
    Tensor path;
};

// Caller-owned transient capacity for every draft-count and batch-size pair in the inclusive
// domains. token_domain is the fixed sampling profile; invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_prepare_verify_inputs
 *
 * Math / indexing:
 *   For row b and 0<=j<=K:
 *     verify_ids[j,b] = anchors[b]                         when j=0
 *                       drafts[j-1,b]                     when 0<j<=Pcur[b]
 *                       anchors[b]                        otherwise;
 *     positions[j,b]  = base_positions[b] + min(j,Pcur[b]).
 *
 * Logical shapes:
 *   All tensors are contiguous I32. anchors/base_positions/current_extents are [B], drafts is
 *   [K,B] with K>=1 and B>=1, and verify_ids/positions are [K+1,B]. Each current extent is in
 *   [0,K]. Inputs and outputs do not overlap.
 *
 * Effects:
 *   Writes every physical output element, including safe invalid-tail values. Inputs remain
 *   unchanged.
 *
 * Workspace:
 *   None.
 */
void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream);

/**
 * Prepare only the target verification ids when the caller already owns the matching position
 * matrix. Shapes and id semantics are identical to speculative_prepare_verify_inputs; the
 * existing positions remain untouched.
 */
void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream);

/**
 * Op: speculative_overlay_copy_proposals
 *
 * Math / indexing:
 *   For each row b with copy_rows[b] != 0 and 0<=j<K, let t = copy_drafts[j,b]:
 *     drafts[j,b]       = t;
 *     candidates[s,j,b] = (t + s) mod token_domain        for 0<=s<16, when the sparse planes are
 *     proposal_q[s,j,b] = 1 when s == 0, otherwise 0       present.
 *   That is the deterministic proposal t written as a one-hot sparse law: candidate 0 is t with
 *   q = 1, and the other 15 candidates are distinct ids different from t with q = 0, which is
 *   the sparse verifier's representation of an exact draft. Rows with copy_rows[b] == 0 are left
 *   unchanged.
 *
 * Logical shapes:
 *   All tensors are contiguous. copy_rows is I32 [B]; copy_drafts and drafts are I32 [K,B];
 *   candidates is I32 [16,K,B] and proposal_q is FP32 [16,K,B], or both are empty (a verifier
 *   without sparse planes). K>=1 and B in [1,8]. With sparse planes, token_domain >= 16 and every
 *   copy_drafts value of a flagged row is in [0,token_domain). Inputs and outputs do not overlap.
 *
 * Effects:
 *   Exact element writes; inputs remain unchanged. The row selection is read on the device, so one
 *   captured launch serves any mixture of copied and unchanged rows.
 *
 * Workspace:
 *   None.
 */
void speculative_overlay_copy_proposals(const Tensor& copy_rows, const Tensor& copy_drafts,
                                        Tensor& drafts, Tensor& candidates, Tensor& proposal_q,
                                        std::int32_t token_domain, cudaStream_t stream);

/*
 * Relaxed drafting (both accept Ops; opt-in, CHANGES THE OUTPUT DISTRIBUTION). With a non-null
 * relaxed_kept the Op runs its relaxed instance: at a live sampled position i of row b, the draft
 * d is also accepted when relaxed_keep(p_i(d), configs[b].relaxed_threshold, eligible_i)
 * (src/ops/common/relaxed_accept.h), where eligible_i holds when drafts[0..i,b] are all in
 * [0, configs[b].added_token_floor). p is the same final target probability the exact rule reads,
 * and the accept draw u, the correction and the bonus are those of the exact rule, so a row with
 * threshold 0 gives the exact Op's results bit for bit. Greedy rows never relax. relaxed_kept is
 * I32 [B]; relaxed_kept[b] receives how many of the A accepted drafts the exact rule rejected and
 * the threshold kept. With a null relaxed_kept every row takes the exact rule whatever its
 * threshold (the default instances).
 */

/**
 * Op: speculative_accept_greedy_drafts
 *
 * Algorithm:
 *   Independently for each row b, greedy mode accepts the longest available draft prefix matching
 *   the per-column penalty-adjusted argmax and commits that argmax at the first mismatch (or the
 *   bonus column). With both penalties disabled, target_tokens is the exact raw-logit fast path.
 *   Sampling mode applies configs[b] to each valid verification column, accepts draft i with
 *   target probability p_i(draft_i), samples from the residual distribution on first rejection,
 *   and samples a bonus from column Pcur[b] when every available draft is accepted. The draft
 *   proposal distribution is one-hot at each greedy draft token.
 *   RNG domains are the speculative accept/correction/bonus SamplePurpose values and logical
 *   positions derived from the old length.
 *
 * Logical shapes:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B], drafts is
 *   I32 [K,B], logits is BF16 [physical_rows,K+1,B], and current_extents/lengths/anchors/
 *   licensed_counts/accepted are I32 [B]. token_domain is in [1,physical_rows], K>=1, B>=1, and
 *   configs points to a device-resident SamplingConfig[B]. Tensor arguments, configs, and
 *   configs[b].token_counts do not overlap except for the explicitly mutated objects.
 *
 * Numeric:
 *   Sampling filtering, penalties, normalization, and RNG semantics are those of sampling.h.
 *
 * Effects:
 *   For each row, let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives
 *   accepted drafts, licensed_tokens[A,b] receives the correction/bonus token, and the remaining
 *   physical slots are zero. licensed_counts[b]=L; accepted[b]=A; anchors[b] becomes the
 *   correction/bonus token; lengths[b]+=L. In every mode, each produced token increments
 *   configs[b].token_counts when that pointer is non-null. current_extents and all other inputs
 *   remain unchanged. Request statistics are
 *   deliberately outside this Op.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_greedy_drafts_workspace_capacity_bytes().
 */
void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream,
                                      Tensor* relaxed_kept = nullptr);

// Caller-owned transient capacity over the inclusive draft-count and batch intervals.
// The raw-greedy execution envelope requires no workspace.
[[nodiscard]] std::size_t speculative_accept_sparse_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, SpeculativeAcceptExecutionEnvelope envelope, std::int32_t min_drafts,
    std::int32_t max_drafts, std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_accept_sparse_drafts
 *
 * Algorithm:
 *   This is the variable-K, 16-candidate form of speculative rejection sampling.
 *   For row b, let P=clamp(current_extents[b],0,K). Only target columns 0..P are live.
 *   Greedy rows accept the longest prefix matching the penalty-adjusted target argmax,
 *   then emit that argmax as correction/bonus. Positive-temperature rows construct p
 *   using sampling.h penalties and filters. A live draft d is accepted with probability
 *   min(1,p(d)/q(d)); first rejection samples normalized max(p-q,0). After accepting all
 *   P drafts, the terminal token is sampled from target column P.
 *
 * Logical shapes and registered profile:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B].
 *   logits is BF16 [R,K+1,B]; drafts is I32 [K,B]; candidate_ids is I32 [16,K,B];
 *   proposal_q is FP32 [16,K,B]. current_extents, round_lengths, round_anchors,
 *   licensed_counts, and accepted_drafts are I32 [B].
 *   The registered vocabularies are Qwen3.5's, R=248320 with token_domain=248077, and Muse
 *   Glimmer's, R=202048 with token_domain in [16,202048]; K=1..15, B=1..8. Each live draft
 *   position has distinct global candidate ids in [0,token_domain). proposal_q is the
 *   normalized FP32 distribution used to draw that draft; the draft occurs with positive q.
 *   For greedy rows without penalties, live target_tokens are the unpenalized target argmax
 *   over the valid token domain, with lower ids breaking ties.
 *
 * Numeric:
 *   proposal_q is consumed directly; it is not reconstructed from selector scores or expanded to
 *   a dense vocabulary distribution. Target logits are interpreted through sampling.h. Column i's
 *   penalty overlay is drafts[0..i-1], because the column is consumed only after that prefix was
 *   accepted. RNG purposes are the existing speculative accept/correction/bonus domains and use
 *   logical positions derived from the old round length.
 *
 * Effects:
 *   Let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives accepted drafts,
 *   licensed_tokens[A,b] receives the correction/bonus token, and the physical tail is zero.
 *   licensed_counts[b]=L, accepted_drafts[b]=A, round_anchors[b] becomes the correction/bonus
 *   token, and round_lengths[b]+=L. These length/anchor values are provisional round buffers.
 *   configs and configs[b].token_counts are read-only; persistent token counts and model state are
 *   committed only after the caller chooses a final prefix of the licensed output. All other
 *   inputs remain unchanged.
 *
 * Draft tree (tree != nullptr):
 *   Column n >= 1 is node n of a tree rooted at column 0: drafts[n-1,b] is its token,
 *   tree->parents[n-1,b] its parent column, and column n's logits condition on the path to it.
 *   Column n's children are the nodes whose parent is n, taken in increasing column order.
 *   - kDraftTreeChainRow: the chain rule above; tree->path[i,b] = i.
 *   - kDraftTreeGreedyRow (a greedy row without penalties or mask): from column 0, move to the
 *     lowest child whose draft equals the current column's target token while there is one; the
 *     terminal is the last column's target token.
 *   - kDraftTreeSampledRow (a positive-temperature row without penalties or mask, threshold 0):
 *     recursive rejection sampling. At node n of depth d, r starts as column n's p; n's children
 *     were drawn from q_n = proposal_q[:,n,b] over candidate_ids[:,d,b] without replacement, in
 *     column order. Child x is accepted with probability min(1, r(x)/q(x)) under uniform
 *     (old length + d + 1, accept, j) for the j-th child tested; on its rejection r becomes
 *     normalize(max(r - q, 0)) and q drops x and is renormalized. The accepted child is the next
 *     node; with none, the terminal is drawn from r under (old length + A + 1, correction, or
 *     bonus at a node without children, 0). Its output distribution is the target's, whatever
 *     the tree's shape, when the children's order and count do not depend on the unseen
 *     children's tokens.
 *   Effects as above, with A the path's depth and the accepted drafts the path's tokens; and
 *   tree->path[i,b] = the path's i-th column for i <= A, i above it (and i throughout for a
 *   non-finite round). A tree has at most 31 nodes (K <= 15 here). Copy rows, penalised or
 *   masked rows, and relaxed thresholds take kDraftTreeChainRow.
 *
 * Execution:
 *   all_rows_greedy_without_penalties=true promises the matching device configs and enables the
 *   raw target_tokens route. A false flag selects the general route and supports mixed rows.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_sparse_drafts_workspace_capacity_bytes().
 */
void speculative_accept_sparse_drafts(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    SpeculativeAcceptExecutionEnvelope envelope, WorkspaceArena& workspace, cudaStream_t stream,
    Tensor* relaxed_kept = nullptr, const SpeculativeDraftTree* tree = nullptr);

/**
 * Op: speculative_select_accepted_hidden
 *
 * Math / indexing:
 *   out[:,b] = hidden[:,selectors[b],b].
 *
 * Shape / numeric / effects:
 *   hidden is contiguous BF16 [D,T,B], selectors is contiguous I32 [B] with every value in [0,T),
 *   and out is distinct contiguous BF16 [D,B]. The Op exactly copies BF16 bits, writes all of out,
 *   and uses no workspace or other state.
 */
void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream);

/**
 * Op: proposal_remap_token_ids
 *
 * Math / indexing:
 *   proposal_tokens[i]' = id_map[proposal_tokens[i]] for every proposal token.
 *
 * Effects:
 *   Updates the contiguous non-empty I32 proposal_tokens vector in place; every input id is in
 *   [0,count), and id_map is a distinct device I32 array [count]. There is no workspace or other
 *   state side effect.
 */
void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map,
                              std::int32_t count, cudaStream_t stream);

} // namespace ninfer::ops
