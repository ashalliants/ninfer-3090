#pragma once

// Written for NInfer-3090. Host only, header only: how the Nanbeige DFlash2 drafter
// (dflash2_drafter.h) decides whether its rings continue a call's history. `kept` is the
// drafter's committed tokens, [0, position); its rings hold the positions [first, position),
// the last sliding window of them. Mirrors qwen4_exp's helper (same generic logic).

#include <algorithm>
#include <cstdint>
#include <span>

namespace ninfer::models::nanbeige::dflash2_history {

// Whether kept and history agree on the positions [from, to). False when the range is reversed
// (to lies before the rings' first position, so they share nothing) or runs past either sequence.
inline bool shares(std::span<const std::int32_t> kept, std::span<const std::int32_t> history,
                   std::int64_t from, std::int64_t to) {
    if (from < 0 || from > to) { return false; }
    if (to > static_cast<std::int64_t>(history.size()) || to > static_cast<std::int64_t>(kept.size())) {
        return false;
    }
    return std::equal(kept.begin() + from, kept.begin() + to, history.begin() + from);
}

// Whether a call starting at `begin` can rewind onto the rings: begin is within what they hold,
// and the window of positions before it (all that attention reads) is the same history.
// Otherwise the drafter restarts at begin.
inline bool can_rewind(std::span<const std::int32_t> kept, std::span<const std::int32_t> history,
                       std::int64_t first, std::int64_t position, std::int64_t begin,
                       std::int64_t window) {
    return begin <= position && shares(kept, history, std::max(first, begin - window), begin);
}

// Whether the rings hold `history` right up to its last token (the anchor), so a block can be
// drafted after it.
inline bool ready(std::span<const std::int32_t> kept, std::span<const std::int32_t> history,
                  std::int64_t first, std::int64_t position, std::int64_t window) {
    const std::int64_t anchor = static_cast<std::int64_t>(history.size()) - 1;
    return anchor >= 1 && position == anchor &&
           shares(kept, history, std::max(first, anchor - window), anchor);
}

} // namespace ninfer::models::nanbeige::dflash2_history
