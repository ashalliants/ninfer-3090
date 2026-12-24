#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/// Routing descriptor carried by SparseMoeWeights (set by the weight-preparation recipes in
/// weight_input.h). The defaults are the Qwen3.5-MoE contract: 256 experts, softmax top-8 over the
/// raw router logits, and a sigmoid-gated shared expert whose score is the router plane's last row.
struct SparseMoeRouting {
    std::int32_t experts        = 256;
    std::int32_t top_k          = 8;
    float routed_scale          = 1.0f;
    bool sigmoid_routing        = false;
    bool shared_gated           = true;
};

struct SparseMoeWeights {
    Weight router_shared_gate;
    Weight routed_gate_up;
    Weight routed_down;
    Weight shared_gate_up;
    Weight shared_down;
    /// FP32 [experts] selection bias, read only when sigmoid_routing is set (empty otherwise).
    Tensor router_bias;
    std::int32_t experts        = 256;
    std::int32_t top_k          = 8;
    float routed_scale          = 1.0f;
    bool sigmoid_routing        = false;
    bool shared_gated           = true;
};

enum class SparseMoeEpilogue : std::uint8_t {
    AddResidual,
};

/**
 * Optional per-call execution hints. Every field is a pure cache hint with no numeric effect:
 * the same call with a default-constructed SparseMoeHints produces bit-identical output.
 *
 * next_weight_prefetch names a weight span the next decode-step consumer will stream; the decode
 * D4 epilogue issues fire-and-forget L2 prefetches over its first bytes. The span is caller-owned
 * and read once, inside the call: the Op keeps no state between calls, and no hidden channel
 * carries it.
 */
struct SparseMoeHints {
    const void* next_weight_prefetch       = nullptr;
    std::size_t next_weight_prefetch_bytes = 0;
};

/**
 * Returns the transient capacity required by SparseMoe for every T in the inclusive
 * [min_tokens,max_tokens] interval. The routed QTypes are the fixed implementation profile.
 * Invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up,
                                                              QType routed_down,
                                                              std::int32_t top_k,
                                                              std::int32_t experts,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/**
 * Sparse MoE for Qwen3.5 and MiniCPM5.
 *
 * For contiguous BF16 x [2048,T] and destination [2048,T] with T>0, E experts, top-K
 * selection, and one always-on shared expert, this Op owns router projection and selection,
 * selected routed and shared SwiGLU projections, down projections, their merge, and the
 * AddResidual epilogue independently for every token column. At an exact top-K boundary tie the
 * lower expert id wins. destination is the only observable mutation: its incoming value is the
 * residual and its outgoing value is the BF16 sparse-MoE result plus that residual.
 *
 * The complete mathematical oracle starts from represented BF16 inputs, exact stored-weight
 * decode, and evaluates the logical formula naively in FP32/FP64. Scores, route weights, expert
 * activations, workspace representation, reduction association, and scale placement are private
 * execution choices rather than semantic rounding boundaries.
 *
 * Qwen uses E=256 and K=8 with softmax over selected logits and a sigmoid shared gate.
 * MiniCPM5 uses E=160 and K=16. Rank by sigmoid(logit) plus the FP32 correction bias,
 * normalize the selected unbiased sigmoids to sum to routed_scale, then add the
 * ungated shared expert. The bias affects selection only.
 *
 * BF16 router [E + shared_gated,2048], routed gate/up [E*1024,2048],
 * routed down [E*2048,512], shared gate/up [1024,2048], and shared down
 * [2048,512]. Admitted codec profiles are Q4+Q5, Q4+Q6, and Q8+Q8 for the two routed banks; both
 * shared banks are Q8. Expert e directly selects its stored row spans; no selected-weight gather
 * or repack occurs.
 *
 * Every positive T is supported.
 *
 * x, destination, all weight planes, and live workspace must be pairwise non-overlapping.
 * Execution is enqueued on execution.stream without host synchronization. The positive physical
 * SM count in execution selects the persistent prefill grid. Workspace is caller-owned,
 * graph-stable transient storage and carries no state beyond the call; its capacity does not
 * depend on the grid.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, DeviceExecutionView execution);

/**
 * The same Op with caller-supplied execution hints. Semantics, workspace requirement and output
 * are exactly those of the overload above; hints only steer cache warming.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, const SparseMoeHints& hints, WorkspaceArena& workspace,
                DeviceExecutionView execution);

/**
 * Evaluate 1..8 independent columns with the same arithmetic as individual decode calls.
 * Input and residual contracts are those of sparse_moe above. Size the arena with
 * sparse_moe_decode_columns_workspace_bytes for the selected profile. The verifier
 * needs decode rounding even when several candidate tokens are ready together.
 */
[[nodiscard]] std::size_t sparse_moe_decode_columns_workspace_bytes(
    const SparseMoeWeights& weights, std::int32_t columns);

void sparse_moe_decode_columns(const Tensor& x, const SparseMoeWeights& weights,
                               Tensor& destination, const SparseMoeHints& hints,
                               WorkspaceArena& workspace, DeviceExecutionView execution);

} // namespace ninfer::ops
