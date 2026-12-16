#pragma once

// Written for NInfer-3090. A DFlash2 drafter (release.h) on the device, for any target that lends it its token
// embedding and output head: five sliding-window layers over the committed positions' fused taps, each wrapped in a
// two-tap dynamic convolution, then the target head's top 16 per draft position and a rank-256 selector that picks
// each draft given the one before it. Block attention is causal or not as the release says (Qwen4's is, Inkling-2's
// is not). FP32 state and sums; the matrices are re-encoded to 8 bits at load, lossy for the drafts only: the target
// verifies every draft.
//
// Users: Inkling-2-Mini (models/inkling2/program/dflash2_program.h wraps it as a Drafter) and Qwen4-35B-A3B
// (models/qwen4_exp/program/program.cpp).

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/tensor.h"
#include "models/dflash2/release.h"
#include "ninfer/ops/dspark_fp32.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::models::dflash2 {

// What the drafter borrows from its target.
struct TargetHooks {
    // out FP32 [hidden, n] = the block's input embedding of ids I32 [n] (device): the target's token embedding, with
    // whatever the release's block applies to it (Inkling-2: its embedding norm; Qwen4: nothing). `work` is scratch
    // the call may allocate from.
    std::function<void(const Tensor& ids, Tensor& out, DeviceArena& work, cudaStream_t stream)> embed;
    // logits FP32 [vocab, n] of the drafter's final states x FP32 [hidden, n] (n <= block - 1), through the target's
    // head (or a copy of it), before any softcap. `work` is scratch the call may allocate from.
    std::function<void(const Tensor& x, Tensor& logits, DeviceArena& work, cudaStream_t stream)> head;
    // Optional reduced draft-vocab head: if head_vocab_size > 0, `head` outputs [head_vocab_size, n] and
    // head_id_map (device I32 [head_vocab_size]) remaps each top-K compact index back to its public token id.
    std::int32_t head_vocab_size     = 0;
    const std::int32_t* head_id_map  = nullptr;
};

class Program {
public:
    // The positions the rings hold: [first, position), the last sliding-window of them.
    struct State {
        std::int64_t position = 0, first = 0;
    };

    // release: read here once (its matrices re-encoded on the device); it need not outlive the Program. max_chunk is
    // the most positions one extend() takes (at most the sliding window). kv_fp16: FP16 context rings. workspace:
    // borrowed scratch of workspace_bytes() (empty: the Program allocates its own).
    Program(const Release& release, const Target& target, TargetHooks hooks, std::int32_t max_chunk, cudaStream_t stream,
            bool kv_fp16 = false, DeviceSpan workspace = {}, bool allow_draft_graph = false);
    [[nodiscard]] static std::size_t workspace_bytes(const Config& config, const Target& target, std::int32_t max_chunk);
    // Every device byte the constructor allocates (its weights, state and, without a borrowed one, its workspace) at
    // its peak (with the staging buffer it re-encodes matrices through), rounded up per allocation.
    [[nodiscard]] static std::size_t device_bytes(const Config& config, const Target& target, std::int32_t max_chunk, bool kv_fp16,
                                                  bool borrowed_workspace);
    ~Program();
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    // Forgets every position: the next extend() commits position 0.
    void reset() noexcept { state_ = {}; }
    // Forgets every position and starts at `position` with an empty context (a target that restored a prefix the
    // drafter never saw): drafts see only the positions committed from here on.
    void restart(std::int64_t position) noexcept { state_ = {position, position}; }
    // Goes back to `position` (<= position()), keeping the context before it that the rings still hold: positions
    // written after it overwrote the slots of the window's oldest. The caller checks those positions' tokens are the
    // ones it continues from.
    void rewind(std::int64_t position) noexcept;
    [[nodiscard]] std::int64_t position() const noexcept { return state_.position; }
    [[nodiscard]] const State& state() const noexcept { return state_; }
    [[nodiscard]] std::int32_t max_chunk() const noexcept { return max_chunk_; }
    // The most drafts one round proposes.
    [[nodiscard]] std::int32_t max_drafts() const noexcept { return static_cast<std::int32_t>(config_.block_size) - 1; }

    // Commits the next n positions: tap i is the target's hidden state for target_visits[i] at them, FP32
    // [hidden, >= n] (columns 0 .. n - 1 are used, columns nb[1] apart). fused = rmsnorm(fc [taps], hidden_norm);
    // each layer's context K (k_norm, RoPE at the position) and V of it go into its rings.
    void extend(std::span<const Tensor> taps, std::int32_t n);
    // Commits the next n positions (any number) when the taps hold only the last k = min(n, sliding window) of them
    // (columns 0 .. k - 1, as extend's): the earlier ones would leave the window before any draft read them. Extends
    // in pieces of max_chunk.
    void extend_last(std::span<const Tensor> taps, std::int64_t n);
    // The first `n` (1 .. max_drafts()) tokens drafted after `anchor`, the target's token at position() (>= 1
    // committed). Greedy drafts are the selector's argmax. A sampled pick draws each draft over its 16 candidates with
    // the request's processors and the target's uniform for that position (ops::dflash2_select), so a draft is the
    // target's own draw wherever the two distributions agree. probs, when not null: the selector's probability of each
    // draft.
    std::vector<std::int32_t> draft(std::int32_t anchor, std::int32_t n, const ops::DraftPick* pick = nullptr,
                                    std::span<const double> canonical = {}, std::vector<float>* probs = nullptr);

    // Snapshots (prefix reuse): every layer's ring, as the positions [max(first, position - window), position) it holds.
    [[nodiscard]] std::size_t snapshot_bytes() const;
    void save(PinnedHostBuffer& memory);
    // The copy on `copy` while the drafter's stream goes on; extend(), restore() and the next save wait for it.
    void save_async(PinnedHostBuffer& memory, cudaStream_t copy);
    void restore(const PinnedHostBuffer& memory, const State& state);

private:
    struct Layer {
        ops::DenseMatrix q, k, v, output, gate, up, down, attention_conv, mlp_conv; // Q8_G32_FP16
        Tensor input_norm, post_norm, q_norm, k_norm;                               // FP32
        Tensor attention_base, mlp_base;                                            // FP32 [H, 4]
        Tensor k_ring, v_ring;                                                      // [kv_heads * head_dim, window]
    };

    Config config_;
    Target target_;
    TargetHooks hooks_;
    std::int32_t max_chunk_;
    cudaStream_t stream_;
    std::vector<DeviceBuffer> weight_memory_; // one per device weight
    DeviceBuffer state_memory_;
    DeviceArena workspace_;
    std::vector<Layer> layers_;
    ops::DenseMatrix fc_{}, selector_{};
    Tensor hidden_norm_, output_norm_, predecessor_, successor_; // FP32 [H]; BF16 [256, V]
    Tensor masks_;  // FP32 [hidden, block]: column 0 unused, the rest the mask token's block embedding
    Tensor tokens_; // I32 [block]: the anchor, then the drafts
    Tensor probs_;  // FP32 [block]
    Tensor draws_;  // FP64 [block] (as I32 [2 * block]): a sampled round's uniforms
    Tensor graph_context_; // DSparkBlockContext updated before each replay
    State state_;
    // save_async: the copy's events and descriptors.
    PinnedHostBuffer copy_descriptors_;
    cudaEvent_t copy_done_ = nullptr;
    bool copy_pending_     = false;
    DecodeGraphExecutable draft_graph_;
    std::int32_t draft_graph_limit_ = 0;
    bool draft_graph_enabled_ = false, draft_graph_warmed_ = false;
    Tensor make_rope_table(std::int32_t columns, const std::int64_t* device_start = nullptr);
    void submit_draft(std::int32_t n_drafts, const ops::DraftPick* pick, bool sampled, bool return_probs,
                      int captured_context_limit = 0);
    bool replay_draft_graph(std::int32_t n_drafts);
    void wait_copy();
    template <class F> void ring_rows(const Tensor& ring, F&& f) const;
};

} // namespace ninfer::models::dflash2
