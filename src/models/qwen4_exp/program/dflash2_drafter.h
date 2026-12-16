#pragma once

// Written for NInfer-3090. Qwen4-35B-A3B's DFlash2 drafter (--spec dflash2 --draft-model DIR;
// RadixArk/Qwen4-35B-A3B-Dflash2; docs/maintainer/qwen4-exp-model.md, "DFlash2 drafter"): the shared
// dflash2::Program, fed from the forward's taps and lent the model's Q8_0 token embedding and output head.
//
// Taps. The release's target_layer_ids (19, 23, 27, 31, 35) name layer outputs; with four hyper-connection streams
// a layer's output is the streams, and the drafter reads one collapsed state per layer: the next layer's mixed
// attention input (the attn_hc mix of those streams, normed). Measured offline against the release (12 greedy
// replies, 2026-12-04): this tap accepted 4.1 drafts a round on code where the summed streams accepted 2.4 and any
// single stream at most 1.3. So tap i is layer target_layer_ids[i] + 1's xa (execution::DrafterTaps).
//
// The drafter follows one sequence: it commits the positions each forward call settles (a prefill chunk, a plain
// round's position, a verification's accepted prefix) and keeps their tokens. A call that continues another history
// (a restored prefix, another lane) rewinds onto the part of the window it shares, or restarts with an empty context
// at the call's first position; drafts are offered only when the drafter holds the history right up to the anchor.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/dflash2/program.h"
#include "models/dflash2/release.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/execution/forward.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp {

class DFlash2Drafter {
public:
    // token_domain: the tokens a draft may be (the program's public tokens). The forward writes the taps from here on.
    DFlash2Drafter(const dflash2::Release& release, const TextConfig& config, std::int32_t token_domain,
                   execution::Forward& forward, cudaStream_t stream, bool use_cuda_graph);
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&)            = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Checks the release drafts for this model (its taps are layers the model has); throws std::invalid_argument.
    static void check(const dflash2::Config& release, const TextConfig& config);
    // Every device byte the constructor allocates: the program's and the taps'.
    [[nodiscard]] static std::size_t device_bytes(const dflash2::Config& release, const TextConfig& config, std::int32_t token_domain);

    // The most drafts one round proposes (7).
    [[nodiscard]] std::int32_t max_drafts() const noexcept { return program_->max_drafts(); }
    [[nodiscard]] std::int32_t window() const noexcept { return window_; }

    // After a forward call over positions [begin, begin + width) of `history`: commits its first `count` of them
    // (count < width: a verification's accepted prefix). The taps hold the call's last min(width, window) columns.
    void commit(std::span<const std::int32_t> history, std::int64_t begin, std::int32_t width, std::int32_t count);
    // After a token committed with no forward of its own (an exact cache hit, the first token after a prefill): if the
    // drafter followed this history up to its anchor (the same prompt again), rewind onto it, so the next round drafts.
    // Otherwise nothing; the next forward call's commit restarts it.
    void resume(std::span<const std::int32_t> history);
    // Whether the drafter holds `history` up to its last token (the anchor), so a draft can follow it.
    [[nodiscard]] bool ready(std::span<const std::int32_t> history) const;
    // The first n (1 .. max_drafts()) greedy drafts after history.back(); requires ready(history). probs, when not
    // null: the selector's probability of each draft.
    std::vector<std::int32_t> draft(std::span<const std::int32_t> history, std::int32_t n, std::vector<float>* probs = nullptr);

private:
    execution::Forward& forward_;
    std::int32_t hidden_, window_;
    DeviceBuffer tap_memory_;
    execution::DrafterTaps taps_;
    std::unique_ptr<dflash2::Program> program_;
    std::vector<std::int32_t> tokens_; // the committed positions' tokens, [0, program_->position())
};

} // namespace ninfer::models::qwen4_exp
