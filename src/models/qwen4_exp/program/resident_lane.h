#pragma once

// Written for NInfer-3090. Host only, header only: resident resume (ProgramOptions::resident_resume,
// --no-resident-resume turns it off). When a request finishes and its endpoint checkpoint is
// captured, the lane's device state (its KV pages, recurrent state and drafter residual) is exactly
// that checkpoint's contents. The lane remembers which checkpoint it holds and on which pool pages,
// and a later binding of the same lane to that checkpoint skips the Host-to-Device restore: the
// copy would write the bytes already there. Nothing is reserved while parked: the pages go back to
// the pool as before, and any binding that takes one of them, or binds the lane to anything else,
// forgets the parked state, so the next resume restores from the Host tier as it always did.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp {

// Pool pages a checkpoint at `frontier` covers: ceil(frontier / page_tokens).
[[nodiscard]] constexpr std::uint32_t resident_pages(std::uint32_t frontier, std::uint32_t page_tokens) noexcept {
    return page_tokens == 0 ? 0U : (frontier + page_tokens - 1) / page_tokens;
}

// One lane's parked state. `Handle` is the context cache's checkpoint handle (equality compares its
// slot and generation, so a released and reused slot never matches).
template <class Handle>
class ResidentLane {
public:
    // The lane's state now equals `checkpoint`, captured at `frontier`; `lane_pages` is the lane's
    // block table column (logical page i on pool page lane_pages[i]). Parks only when the lane's
    // pages cover the checkpoint; otherwise forgets.
    void park(Handle checkpoint, std::span<const std::uint32_t> lane_pages, std::uint32_t frontier,
              std::uint32_t page_tokens) {
        clear();
        const std::uint32_t count = resident_pages(frontier, page_tokens);
        if (frontier == 0 || count > lane_pages.size()) { return; }
        pages_.assign(lane_pages.begin(), lane_pages.begin() + count);
        checkpoint_ = checkpoint;
    }

    void clear() noexcept {
        checkpoint_.reset();
        pages_.clear();
    }

    [[nodiscard]] bool parked() const noexcept { return checkpoint_.has_value(); }
    [[nodiscard]] bool holds(Handle checkpoint) const noexcept { return checkpoint_ && *checkpoint_ == checkpoint; }
    [[nodiscard]] std::span<const std::uint32_t> pages() const noexcept { return pages_; }

    // Whether a binding of this lane to `source` whose block table is `taken` resumes in place: the
    // lane holds that checkpoint and the binding's leading logical pages are the pool pages holding
    // it, in the same order (the forward reads the KV through the block table).
    [[nodiscard]] bool resumes(std::optional<Handle> source, std::span<const std::uint32_t> taken) const noexcept {
        if (!source || !holds(*source) || taken.size() < pages_.size()) { return false; }
        return std::equal(pages_.begin(), pages_.end(), taken.begin());
    }

    // Whether another binding's `taken` pages include one of the parked ones (it will overwrite it).
    [[nodiscard]] bool overlaps(std::span<const std::uint32_t> taken) const noexcept {
        if (!checkpoint_) { return false; }
        return std::any_of(taken.begin(), taken.end(), [&](std::uint32_t page) {
            return std::find(pages_.begin(), pages_.end(), page) != pages_.end();
        });
    }

private:
    std::optional<Handle> checkpoint_;
    std::vector<std::uint32_t> pages_;
};

// The parked lanes' bookkeeping at a binding of lane `lane` to `source` on pool pages `taken`
// (after the pages were taken, before the lane's state is touched). Returns whether the binding
// resumes in place; every parked state the binding invalidates is forgotten: the lane's own (it is
// rebound either way, and a resume consumes it) and any other lane's whose pages it takes.
// `enabled` false (the option off, or more than one lane) forgets them all and never resumes.
template <class Handle>
[[nodiscard]] bool bind_resident(std::span<ResidentLane<Handle>> lanes, std::uint32_t lane, std::optional<Handle> source,
                                 std::span<const std::uint32_t> taken, bool enabled) {
    bool resumes = false;
    if (enabled && lane < lanes.size()) { resumes = lanes[lane].resumes(source, taken); }
    for (std::uint32_t other = 0; other < lanes.size(); ++other) {
        if (!enabled || other == lane || lanes[other].overlaps(taken)) { lanes[other].clear(); }
    }
    return resumes;
}

} // namespace ninfer::models::qwen4_exp
