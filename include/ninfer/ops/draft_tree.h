#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <span>

// Tree verification for DFlash2. The draft model proposes 16 candidates at each of K positions and
// the candidate selector scores each (predecessor, candidate) pair; instead of verifying the one
// path the selector walks, a round verifies a tree of the K most probable nodes of that lattice in
// the same K + 1 target columns. A chain is the degenerate tree, so a row that cannot take a tree
// keeps its path and every Op below is the identity on it.
//
// Columns. Column 0 is the anchor; column n in [1, K] holds a node whose parent column is smaller
// than n. ancestor_masks[n] marks n's ancestors and n itself (bit i for column i); a node at
// lattice position i has depth i + 1, its tree position base + depth. Verification runs the K + 1
// columns at their cache slots base + n with those masks (CausalAttentionTree) and RoPE positions;
// speculative_accept_sparse_drafts (with a SpeculativeDraftTree) walks the tree and licenses the
// path it accepts, writing that path's columns; then draft_tree_compact_columns and
// kv_cache_compact_tree move the path's verify columns and cache rows to the chain's places, so
// publication and the host see a chain.
//
// A row takes a tree when its sampling reads the raw logits (no penalties, no token mask). A greedy
// row's tree is the best first by summed log q and is accepted by the target's argmax. A sampled
// row's tree perturbs each child's log q with Gumbel noise, so a node's children are draws from q
// without replacement, and is accepted by recursive rejection sampling, which keeps the target's
// distribution exactly. Relaxed-threshold rows keep the chain.

namespace ninfer::ops {

inline constexpr std::int32_t kDraftTreeMaximumColumns = 64;

/**
 * Op: candidate_selector_tree
 *
 * Inputs are those of candidate_selector_path (the same candidate_ids, unary_scores,
 * projected_hidden, anchors, codebooks and configs, K in [1,15], B in [1,8]), plus base_positions
 * I32 [B] (each row's anchor position F) and current_extents I32 [B] (P in [0,K], the columns the
 * round can verify). For every row, edge_i[p,c] is the selector's score of candidate c at position
 * i after predecessor p (the anchor at i = 0, candidate rank p of position i - 1 after it), and
 * log q_i(c | p) its log-softmax over the 16 candidates.
 *
 * A tree row (configs[b]: both penalties 0 and no mask; if temperature > 0, relaxed_threshold
 * <= 0) takes N = P nodes best first: starting from the anchor's 16 children, repeatedly the open
 * node of largest value (ties to the earlier opened, then the lower rank), opening its 16 children
 * at the next position while that position is below P. A child's value is its parent's plus
 *   - greedy (temperature <= 0): log q_i(c | p);
 *   - sampled: log q_i(c | p) at the row's temperature T (the log-softmax of edge / T) plus Gumbel
 *     noise -log(-log u), u = sampling_uniform(seed, F + i, kSamplePurposeDraftTree,
 *     16 * parent column + c) + 2^-25. Siblings then open in the order of draws from q without
 *     replacement, and the Op writes proposal_q[:, n] = q_i(. | rank of n) (over
 *     candidate_ids[:, i]) for each node n whose children it opened.
 * Node n is column n. The Op writes, for that row: drafts[n-1] = the node's token, parents[n-1] =
 * its parent column, ancestor_masks[n] its mask (ancestor_masks[0] = 1), rope_positions[n] = F +
 * depth (rope_positions[0] = F), tree_rows[b] = kDraftTreeGreedyRow or kDraftTreeSampledRow.
 * Columns above N keep the sequential mask (bits 0..n) and RoPE position F + P.
 * Any other row gets tree_rows[b] = kDraftTreeChainRow, parents[n-1] = n-1 and the sequential
 * masks; its drafts, proposal_q and rope_positions are left as they are.
 *
 * drafts/parents I32 [K,B], proposal_q FP32 [16,K,B], ancestor_masks I64 [K+1,B], rope_positions
 * I32 [K+1,B] (each contiguous over its leading K or K+1 elements a row), tree_rows I32 [B].
 * Workspace:
 * candidate_selector_tree_workspace_bytes(K, B).
 */
[[nodiscard]] std::size_t candidate_selector_tree_workspace_bytes(std::int32_t k,
                                                                  std::int32_t batch);
void candidate_selector_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const Tensor& current_extents,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                             Tensor& parents, Tensor& ancestor_masks, Tensor& rope_positions,
                             Tensor& tree_rows, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: draft_tree_compact_columns
 *
 * Moves each row's accepted verify columns to the chain's places, in place: for row b (stored at
 * index rows[b] of the tensor's third axis when rows is given, else b) and i = 1..W-1 in order,
 * column i takes column path[i,b] when they differ. path is speculative_accept_sparse_drafts' tree
 * path (increasing, path[i] >= i), so no column is overwritten before it is read. values is a 2-byte-element tensor
 * [D,W',R] with W' >= W whose columns are D contiguous elements, at any column and row strides;
 * path is I32 [W,B]; rows, when non-empty, is I32 [B]. No workspace.
 */
void draft_tree_compact_columns(const Tensor& path, const Tensor& rows, Tensor& values,
                                cudaStream_t stream);

/**
 * Op: kv_cache_compact_tree
 *
 * The same move for the cache rows the round appended: with F = positions[0,b] (the round's
 * first cache position, its anchor's), for every layer, row b and i = 1..W-1 in order with
 * path[i,b] != i, the K and V rows at position F + path[i,b] move to F + i, through block-table row
 * kv_table_rows[b]. Every layer is a BF16 cache of the same head geometry (D = 128, 2 KV heads) and
 * table matrix, all on one device; at most 64 layers. path and positions (the verify's cache
 * positions) I32 [W,B], kv_table_rows I32 [B]. No workspace.
 */
void kv_cache_compact_tree(std::span<const PagedKVBatchLayerView> layers, const Tensor& path,
                           const Tensor& positions, const Tensor& kv_table_rows,
                           cudaStream_t stream);

} // namespace ninfer::ops
