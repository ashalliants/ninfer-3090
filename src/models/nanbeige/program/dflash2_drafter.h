#pragma once

// Written for NInfer-3090. Nanbeige's DFlash2 drafter adapter (NB-017): the shared
// dflash2::Program fed from the Forward's taps (hidden states after the release's
// target_layer_ids visits, written by Forward when ForwardOptions.drafter_tap_visits names
// them) and lent the model's token embedding and output head, mirroring qwen4_exp's adapter.
//
// The drafter follows one sequence: it commits the positions each forward call settles (a
// prefill chunk, a plain decode step, a verification's accepted prefix) and keeps their tokens.
// A call that continues another history (a restored prefix) rewinds onto the part of the window
// it shares, or restarts with an empty context at the call's first position; drafts are offered
// only when the drafter holds the history right up to its anchor.

#include "core/tensor.h"
#include "models/dflash2/program.h"
#include "models/dflash2/release.h"
#include "models/nanbeige/config.h"
#include "models/nanbeige/execution/forward.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::nanbeige {

class DFlash2Drafter {
public:
    // token_domain: the tokens a draft may be (the program's public tokens). The forward's
    // taps must already be configured (ForwardOptions.drafter_tap_visits = the release's).
    DFlash2Drafter(const dflash2::Release& release, const TextConfig& config,
                   std::int32_t token_domain, Forward& forward, const Model& model,
                   cudaStream_t stream, bool use_cuda_graph, std::uint32_t slot = 0);
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&)            = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Checks the release drafts for this model (its taps are visits the model has).
    static void check(const dflash2::Config& release, const TextConfig& config);
    // Every device byte the constructor allocates (the program's; taps live in the Forward).
    [[nodiscard]] static std::size_t device_bytes(const dflash2::Config& release,
                                                  const TextConfig& config,
                                                  std::int32_t token_domain);

    // The most drafts one round proposes (block_size - 1).
    [[nodiscard]] std::int32_t max_drafts() const noexcept { return program_->max_drafts(); }
    [[nodiscard]] std::int32_t window() const noexcept { return window_; }

    // After a forward call over positions [begin, begin + width) of `history` (whose taps the
    // call wrote): commits its first `count` of them (count < width: a verification's accepted
    // prefix). The taps hold the call's last min(width, window) columns.
    void commit(std::span<const std::int32_t> history, std::int64_t begin, std::int32_t width,
                std::int32_t count);
    // After a token committed with no forward of its own (a restored prefix): if the drafter
    // followed this history up to its anchor (the same prompt again), rewinds onto it, so the
    // next round drafts. Otherwise nothing; the next forward call's commit restarts it.
    void resume(std::span<const std::int32_t> history);
    // Whether the drafter holds `history` up to its last token (the anchor), so a draft can follow it.
    [[nodiscard]] bool ready(std::span<const std::int32_t> history) const;
    // The first `n` drafts after the anchor; greedy (the selector's argmax). probs, when not
    // null: the selector's probability of each draft.
    [[nodiscard]] std::vector<std::int32_t> draft(std::span<const std::int32_t> history,
                                                  std::int32_t n,
                                                  std::vector<float>* probs = nullptr);

private:
    Forward& forward_;
    std::uint32_t slot_ = 0; // KV slot whose taps this drafter commits (NB-026)
    const Model& model_;
    std::int32_t hidden_, window_;
    std::unique_ptr<dflash2::Program> program_;
    std::vector<std::int32_t> tokens_; // committed tokens, [0, program position)
};

} // namespace ninfer::models::nanbeige
