#pragma once

#include "core/arena.h"
#include "core/gdn_replay_records.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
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
// columns at their cache slots base + n with those masks (CausalAttentionTree) and RoPE positions,
// then draft_tree_resolve settles the token each column would emit, and draft_tree_linearize walks
// those tokens down the tree and rewrites the round as the
// chain of the path it accepted, so speculative acceptance, publication and the host see a chain.
// draft_tree_compact_columns and kv_cache_compact_tree move the path's verify columns and cache
// rows to the chain's places.
//
// Every row takes a tree but a relaxed one (relaxed drafting is defined on the walked window).
//
// Sampled rows stay exact. A column is given its law q (the drafter's, for its children's position)
// before anything is drawn for it, then a token drawn from q, and the target keeps that token with
// probability min(1, p/q) or replaces it by one from normalized max(p-q, 0): the emitted token follows p
// whatever the tree holds. Each column has its own random numbers, keyed by the round's frontier and the
// column. The tree only decides whether a column for the emitted token exists, so the walk can go
// on: the drawn token, or a sibling a correction lands on. A column that cannot have children (the
// last one, or one at the last position) has no q and draws from p.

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
 * The Op replaces candidate_selector_path for a tree round, from one lattice: every row first gets
 * that Op's walked drafts and proposal_q, as its lattice route writes them (any K); then each tree
 * row's drafts are replaced as below.
 *
 * A tree row (every row but one with a token mask, or with a positive temperature and relaxed_threshold) takes N = P nodes
 * best first: starting from the anchor's 16 children, repeatedly the open node of largest summed log
 * weight along its path (ties to the earlier opened, then the lower rank), opening its 16 children at the
 * next position while that position is below P. Node n is column n. The Op writes, for that row:
 * drafts[n-1] = the node's token, parents[n-1] = its parent column, ancestor_masks[n] its mask
 * (ancestor_masks[0] = 1), rope_positions[n] = R + depth, tree_rows[b] = 1, where R is
 * rope_positions[0] as given: the anchor's RoPE position (F plus the sequence's position offset),
 * left as it is. Columns above N keep the sequential mask (bits 0..n) and RoPE position R + P.
 * A greedy row's weight is q. A sampled row's q is the softmax of edge / temperature; opening column
 * n's children draws one of them, d_n, from q with the uniform (seed, F, kSamplePurposeDFlash2Proposal,
 * counter n + 1), and a child weighs q/2, plus 1/2 when it is d_n. For that row slot n of
 * candidate_ids and proposal_q (n in [0,K)) becomes column n's law over its children's position, and
 * proposal_q is zero for a column without one (n >= P, or a column at position P).
 * Any other row gets tree_rows[b] = 0, parents[n-1] = n-1 and the sequential masks, and keeps the
 * walked drafts; its rope_positions are left as they are.
 *
 * drafts/parents I32 [K,B], proposal_q FP32 [16,K,B], ancestor_masks I64 [K+1,B], rope_positions
 * I32 [K+1,B] (each contiguous over its leading K or K+1 elements a row), tree_rows I32 [B].
 * Workspace:
 * candidate_selector_tree_workspace_bytes(K, B).
 */
[[nodiscard]] std::size_t candidate_selector_tree_workspace_bytes(std::int32_t k,
                                                                  std::int32_t batch);
void candidate_selector_tree(Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const Tensor& current_extents,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                             Tensor& parents, Tensor& ancestor_masks, Tensor& rope_positions,
                             Tensor& tree_rows, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: draft_tree_resolve
 *
 * target_tokens[n,b] = the token column n <= P emits, for every tree row that is sampled or
 * penalised; other rows are unchanged (a plain greedy tree row's token is the raw argmax already there).
 * p_n is sampling.h's filtered law of logits[:,n,b], with penalties that
 * count the committed tokens and column n's own branch (its ancestors' drafts and its own). A greedy
 * row takes its argmax. A sampled row with a law in slot n repeats the draw d_n of
 * candidate_selector_tree, keeps it with probability min(1, p_n(d_n) / q_n(d_n)), and otherwise draws
 * from normalized max(p_n - q_n, 0); without a law it draws from p_n. The uniforms are keyed (seed,
 * frontiers[b], the speculative accept/correction/bonus purpose, counter n + 1). A non-finite column
 * gives kSamplerNonFiniteToken.
 *
 * Shapes are candidate_selector_tree's and speculative_accept_sparse_drafts' (frontiers I32 [B]), with
 * that Op's registered vocabularies and its general-route workspace. configs and token counts are read
 * only.
 */
void draft_tree_resolve(const Tensor& logits, const Tensor& drafts, const Tensor& tree_rows,
                        const Tensor& parents, const Tensor& candidate_ids, const Tensor& proposal_q,
                        const Tensor& current_extents, const Tensor& frontiers, Tensor& target_tokens,
                        std::int32_t token_domain, const SamplingConfig* configs,
                        WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: draft_tree_linearize
 *
 * For a tree row (tree_rows[b] != 0) with P = clamp(current_extents[b], 0, K): starting at column
 * 0, while the current column c has a child column whose token equals target_tokens[c] (the
 * lowest such column), move to it. With A steps along columns path[1..A], the Op rewrites the row
 * as that chain: target_tokens[i] = old target_tokens[path[i]] for i <= A, drafts[i] = old
 * drafts[path[i+1] - 1] for i < A, and when A < K, drafts[A] = (target_tokens[A] + 1) mod
 * token_domain, so a greedy acceptance of the chain accepts exactly A drafts and commits the target
 * token of column path[A] (when A = K there is no draft to replace). path[i] is the path's column for
 * i <= A and i above it. A chain row gets
 * path[i] = i and is otherwise unchanged.
 *
 * tree_rows I32 [B], parents/drafts I32 [K,B], target_tokens/path I32 [K+1,B], current_extents
 * I32 [B]; K in [1, kDraftTreeMaximumColumns - 1], B in [1,8]. No workspace.
 */
void draft_tree_linearize(const Tensor& tree_rows, const Tensor& parents,
                          const Tensor& current_extents, Tensor& drafts, Tensor& target_tokens,
                          Tensor& path, std::int32_t token_domain, cudaStream_t stream);

/**
 * Op: draft_tree_compact_columns
 *
 * Moves each row's accepted verify columns to the chain's places, in place: for row b (stored at
 * index rows[b] of the tensor's third axis when rows is given, else b) and i = 1..W-1 in order,
 * column i takes column path[i,b] when they differ. path is draft_tree_linearize's (increasing,
 * path[i] >= i), so no column is overwritten before it is read. values is a 2-byte-element tensor
 * [D,W',R] with W' >= W whose columns are D contiguous elements, at any column and row strides;
 * path is I32 [W,B]; rows, when non-empty, is I32 [B]. No workspace.
 */
void draft_tree_compact_columns(const Tensor& path, const Tensor& rows, Tensor& values,
                                cudaStream_t stream);

/**
 * Op: kv_cache_compact_tree
 *
 * The same move for the cache rows the round appended: for every layer, row b and i = 1..W-1 in
 * order with path[i,b] != i, the K and V rows at position base_positions[b] + path[i,b] move to
 * base_positions[b] + i, through block-table row kv_table_rows[b]. The layers share one storage and
 * head geometry (BF16 or k8i4 with D = 128 and 2 KV heads, or rk4v4 with D = 256 and 4; scales move
 * with their codes) and one table matrix, all on one device; at most 64 layers. path I32 [W,B],
 * base_positions/kv_table_rows I32 [B]. No workspace.
 */
void kv_cache_compact_tree(std::span<const PagedKVBatchLayerView> layers, const Tensor& path,
                           const Tensor& base_positions, const Tensor& kv_table_rows,
                           cudaStream_t stream);

/**
 * Op: gdn_replay_compact_tree
 *
 * The same move for a round's ReplaySSM records (core/gdn_replay_records.h): in every plane, layer
 * and row b, column i takes column path[i,b] for i = 1..W-1 in order when they differ, so
 * gdn_replay_fold commits the path as it would a chain. path I32 [W,B] with W the records' width and
 * B at most their row capacity. No workspace.
 */
void gdn_replay_compact_tree(const GdnReplayRecords& records, const Tensor& path,
                             cudaStream_t stream);

} // namespace ninfer::ops
