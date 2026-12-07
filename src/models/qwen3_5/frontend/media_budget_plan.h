#pragma once

// Which media items a request over its vision budget shrinks (header only, links no kernel).
//
// A long agent session re-sends every earlier screenshot, so the summed vision tokens outgrow the
// budget even when each image is fine. The Processor then shrinks images to a small ceiling,
// oldest first; a shrink event stops at a low-water mark below the budget so the next few turns
// have room to grow, and the newest item stays sharp unless nothing else is left to shrink.
//
// The plan must be prefix-stable: a request that appends an item must make the same decisions
// for the earlier items as the request before it, or the earlier items' Vision tokens change and
// every checkpoint past the first changed one stops matching (the next turn re-encodes every
// image and re-prefills from the start of the first changed image). So the plan does not look
// at the whole request at once. It replays the items in order, as if each had arrived in its own
// turn: the state after items [0, n) is exactly what a request ending at item n - 1 decided, and
// appending item n changes an earlier decision only when it pushes the running total over the
// budget (a shrink event, about once per 40% of the budget of new vision tokens).
//
// Deciding from the whole request instead (shrink oldest until the full-size total is under the
// low water) shrank one more earlier image on every turn that added one once the session was past
// the budget: the hysteresis was never remembered, so every image turn of a 180K-token agent
// session resumed at its first checkpoint before the images (2.5 minutes TTFT instead of < 1 s).

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

// A shrink event stops at this fraction of the budget.
inline constexpr std::uint64_t kVisionLowWaterNumerator   = 3;
inline constexpr std::uint64_t kVisionLowWaterDenominator = 5;

struct VisionShrinkPlan {
    std::vector<bool> shrunk;          // parallel to the items
    std::vector<bool> dropped;         // replaced by a text note of `note_tokens` tokens
    std::vector<std::uint64_t> tokens; // each item's tokens after the plan
    std::uint64_t total = 0;           // their sum; may still exceed the budget (unshrinkable items)
};

// `full` is each item's vision tokens at its normal size, `floor` its tokens shrunk (equal to
// `full` for an item that cannot shrink: a video, or an image already that small). `droppable`
// marks the items that may be replaced by a text note costing `note_tokens` when even shrunk
// items do not fit (images; empty means none may be). Dropping follows the same replay as
// shrinking: once every older item is shrunk, a drop event replaces the oldest images with notes
// down to the low water, so appending an image does not drop one more earlier image every turn.
inline VisionShrinkPlan plan_vision_shrinks(std::span<const std::uint64_t> full,
                                            std::span<const std::uint64_t> floor,
                                            std::uint64_t budget,
                                            std::span<const bool> droppable = {},
                                            std::uint64_t note_tokens       = 0) {
    if (full.size() != floor.size() || (!droppable.empty() && droppable.size() != full.size())) {
        throw std::invalid_argument("vision shrink plan: sizes, floors and droppable differ in length");
    }
    VisionShrinkPlan plan;
    plan.shrunk.assign(full.size(), false);
    plan.dropped.assign(full.size(), false);
    plan.tokens.assign(full.begin(), full.end());
    const std::uint64_t low_water = budget / kVisionLowWaterDenominator * kVisionLowWaterNumerator;
    const auto shrink             = [&](std::size_t i) {
        if (plan.shrunk[i] || plan.dropped[i] || floor[i] >= plan.tokens[i]) { return; }
        plan.total -= plan.tokens[i] - floor[i];
        plan.tokens[i] = floor[i];
        plan.shrunk[i] = true;
    };
    const auto drop = [&](std::size_t i) {
        if (droppable.empty() || !droppable[i] || plan.dropped[i] || plan.tokens[i] <= note_tokens) {
            return;
        }
        plan.total -= plan.tokens[i] - note_tokens;
        plan.tokens[i]  = note_tokens;
        plan.dropped[i] = true;
        plan.shrunk[i]  = false;
    };
    // Items before `oldest` are shrunk or cannot shrink, items before `oldest_kept` are dropped or
    // cannot be: both passes only move forward. `sharp` is the newest item that can shrink or be dropped
    // (the newest image): the passes stop before it, so a video after the last image does not cost that image
    // its detail. The items between it and the newest can neither shrink nor drop, so the passes lose
    // nothing.
    std::size_t oldest = 0, oldest_kept = 0, sharp = 0;
    for (std::size_t newest = 0; newest < full.size(); ++newest) {
        const bool image = floor[newest] < full[newest] || (!droppable.empty() && droppable[newest]);
        if (image || newest == 0) { sharp = newest; }
        plan.total += plan.tokens[newest];
        if (plan.total <= budget) { continue; }
        // A shrink event: oldest first down to the low water, the newest image kept sharp.
        for (; oldest < sharp && plan.total > low_water; ++oldest) { shrink(oldest); }
        if (plan.total <= budget) { continue; }
        // Still over with every older item shrunk: a drop event, oldest first down to the low water.
        for (; oldest_kept < sharp && plan.total > low_water; ++oldest_kept) { drop(oldest_kept); }
        // Nothing older is left: the newest image and item themselves.
        for (const std::size_t i : {sharp, newest}) {
            if (plan.total > budget) { shrink(i); }
        }
        for (const std::size_t i : {sharp, newest}) {
            if (plan.total > budget) { drop(i); }
        }
    }
    return plan;
}

} // namespace ninfer::models::qwen3_5::frontend
