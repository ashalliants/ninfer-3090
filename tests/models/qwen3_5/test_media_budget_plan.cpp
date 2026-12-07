// Which images a request over its Vision budget shrinks, and that appending one keeps the earlier
// decisions (header only, links no kernel).
#include "models/qwen3_5/frontend/media_budget_plan.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::models::qwen3_5::frontend::plan_vision_shrinks;
using ninfer::models::qwen3_5::frontend::VisionShrinkPlan;

constexpr std::uint64_t kBudget = 32'768;
// A full-size screenshot and its 64-token-ceiling form (the production session's sizes).
constexpr std::uint64_t kShot   = 1'302;
constexpr std::uint64_t kShrunk = 54;

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

VisionShrinkPlan plan_for(const std::vector<std::uint64_t>& full,
                          const std::vector<std::uint64_t>& floor) {
    return plan_vision_shrinks(full, floor, kBudget);
}

// The first earlier item whose tokens differ, or -1.
int first_change(const VisionShrinkPlan& before, const VisionShrinkPlan& after) {
    for (std::size_t i = 0; i < before.tokens.size(); ++i) {
        if (before.tokens[i] != after.tokens[i]) { return static_cast<int>(i); }
    }
    return -1;
}

void test_under_budget_shrinks_nothing() {
    const std::vector<std::uint64_t> full(20, kShot);
    const std::vector<std::uint64_t> floor(20, kShrunk);
    const auto plan = plan_for(full, floor);
    for (const bool shrunk : plan.shrunk) { require(!shrunk, "an image under budget was shrunk"); }
    require(plan.total == 20 * kShot, "the total of an under-budget request changed");
}

// The production session: a screenshot per turn, past the budget. On master every image turn
// after the first shrink event shrank one more earlier image (the oldest still sharp), so every
// checkpoint past it stopped matching and the turn re-prefilled from there (2.5 minutes TTFT at
// 180K tokens). Replayed in order, an append changes an earlier image only on a shrink event.
void test_append_keeps_earlier_decisions() {
    std::vector<std::uint64_t> full;
    std::vector<std::uint64_t> floor;
    VisionShrinkPlan previous;
    std::size_t events          = 0;
    std::size_t turns_past_first = 0;
    for (std::size_t n = 1; n <= 80; ++n) {
        full.push_back(kShot);
        floor.push_back(kShrunk);
        const auto plan = plan_for(full, floor);
        require(plan.total <= kBudget, "a request that can fit by shrinking is over budget");
        require(!plan.shrunk.back(), "the newest image was shrunk while older ones could be");
        if (n > 1) {
            const int changed = first_change(previous, plan);
            if (changed >= 0) {
                ++events;
                require(previous.total + kShot > kBudget,
                        "an append that fits the budget changed an earlier image (turn " +
                            std::to_string(n) + ", image " + std::to_string(changed) + ")");
                require(plan.total <= kBudget / 5 * 3, "a shrink event did not reach the low water");
            } else {
                require(plan.total == previous.total + kShot,
                        "an unchanged prefix changed the total");
            }
            if (events != 0) { ++turns_past_first; }
        }
        previous = plan;
    }
    // 80 screenshots of 1,302 tokens: the first event at image 26, then one per about 10 images
    // (master shrank an earlier image on every one of the 55 image turns after the first event).
    require(events >= 4 && events <= 8,
            "unexpected number of shrink events: " + std::to_string(events));
    require(turns_past_first >= 50, "the session did not run past the budget");
}

// Earlier shrink decisions do not depend on later images, whatever their size.
void test_decisions_depend_only_on_the_prefix() {
    std::vector<std::uint64_t> full;
    std::vector<std::uint64_t> floor;
    for (std::size_t i = 0; i < 60; ++i) {
        full.push_back(300 + (i * 977) % 2'400);
        floor.push_back(i % 7 == 3 ? full.back() : 40 + i % 25); // some cannot shrink (videos)
    }
    const auto whole = plan_for(full, floor);
    for (std::size_t n = 1; n < full.size(); ++n) {
        const std::vector<std::uint64_t> prefix_full(full.begin(), full.begin() + n);
        const std::vector<std::uint64_t> prefix_floor(floor.begin(), floor.begin() + n);
        const auto prefix = plan_for(prefix_full, prefix_floor);
        const auto next   = plan_for(std::vector<std::uint64_t>(full.begin(), full.begin() + n + 1),
                                     std::vector<std::uint64_t>(floor.begin(), floor.begin() + n + 1));
        if (prefix.total + full[n] <= kBudget) {
            require(first_change(prefix, next) == -1,
                    "an append under budget changed an earlier decision at " + std::to_string(n));
        }
        for (std::size_t i = 0; i < n; ++i) {
            // A decision once made is never undone by later images.
            require(!prefix.shrunk[i] || whole.shrunk[i], "a later image un-shrank an earlier one");
        }
    }
}

void test_newest_shrinks_only_when_nothing_else_is_left() {
    // Two huge images: the older shrinks first; if that is not enough the newest shrinks too.
    const auto plan = plan_for({40'000, 40'000}, {64, 64});
    require(plan.shrunk[0] && plan.shrunk[1], "two images over budget were not both shrunk");
    const auto fits = plan_for({30'000, 20'000}, {64, 64});
    require(fits.shrunk[0] && !fits.shrunk[1], "the newest image was shrunk although it fits");
    // An unshrinkable item (a video) stays as it is and the plan reports the overflow.
    const auto video = plan_for({40'000}, {40'000});
    require(!video.shrunk[0] && video.total == 40'000, "an unshrinkable item changed");
}

// Past the point where shrinking is enough (about 600 screenshots at 54 tokens), images become
// text notes. On master the drop step took the oldest images down to exactly the budget, so every
// later image turn replaced one more earlier image with a note and broke the prefix again. Drops
// now follow the same replay: an append changes an earlier item only on an event.
void test_drops_keep_earlier_decisions() {
    constexpr std::uint64_t kNote = 12;
    std::vector<std::uint64_t> full;
    std::vector<std::uint64_t> floor;
    std::vector<char> images;
    VisionShrinkPlan previous;
    std::size_t far_events = 0, dropped_at_end = 0;
    const auto plan_with_drops = [&] {
        std::vector<bool> flags(images.begin(), images.end());
        const auto array = std::make_unique<bool[]>(flags.size());
        for (std::size_t i = 0; i < flags.size(); ++i) { array[i] = flags[i]; }
        return plan_vision_shrinks(full, floor, kBudget,
                                   std::span<const bool>(array.get(), flags.size()), kNote);
    };
    for (std::size_t n = 1; n <= 2'000; ++n) {
        full.push_back(kShot);
        floor.push_back(kShrunk);
        images.push_back(1);
        const auto plan = plan_with_drops();
        require(plan.total <= kBudget, "a request that can fit by dropping is over budget");
        require(!plan.dropped.back() && !plan.shrunk.back(), "the newest image was not kept sharp");
        if (n > 1) {
            const int changed = first_change(previous, plan);
            if (changed >= 0) {
                // A change within the last few turns re-prefills only those turns.
                if (n - 1 - static_cast<std::size_t>(changed) > 50) { ++far_events; }
                require(previous.total + kShot > kBudget,
                        "an append that fits the budget changed an earlier image (turn " +
                            std::to_string(n) + ", image " + std::to_string(changed) + ")");
            }
            for (std::size_t i = 0; i + 1 < n; ++i) {
                require(!previous.dropped[i] || plan.dropped[i], "a dropped image came back");
            }
        }
        previous = plan;
    }
    for (const bool d : previous.dropped) { dropped_at_end += d ? 1 : 0; }
    require(dropped_at_end > 0, "2,000 screenshots never reached the drop step");
    // Shrink events reach back about 10 images (the images since the last event), so they cost a
    // few turns of prefill. Only drop events reach far back: 7 in 2,000 turns (master reached back
    // to the oldest sharp, then the oldest kept, image on every turn past the budget).
    require(far_events <= 10, "too many events reaching far back: " + std::to_string(far_events));
}

// A request with no droppable items keeps the old behaviour: shrinks only, overflow reported.
void test_no_droppable_items_only_shrink() {
    const auto plan = plan_for({40'000, 40'000}, {40'000, 40'000});
    require(!plan.dropped[0] && !plan.dropped[1] && plan.total == 80'000,
            "unshrinkable, undroppable items changed");
}

// A video after the last image: the shrink event must not take the newest image's detail while older
// ones can give it (review on #756: budget 100, {120, 10, 10, 80} with the 80 a video).
void test_video_after_the_newest_image_keeps_it_sharp() {
    const std::vector<std::uint64_t> full{120, 10, 10, 80};
    const std::vector<std::uint64_t> floor{1, 1, 1, 80};
    const auto plan = plan_vision_shrinks(full, floor, 100);
    require(!plan.shrunk[2], "the newest image was shrunk although a video came after it");
    require(plan.total <= 100, "the request does not fit");
    const auto before = plan_vision_shrinks(std::vector<std::uint64_t>{120, 10, 10},
                                            std::vector<std::uint64_t>{1, 1, 1}, 100);
    require(!before.shrunk[2], "the newest image was shrunk with room to spare");
}

// Images already at their floor can still be dropped (review on #756): six 20-token images that
// cannot shrink, budget 100, a 12-token note. Every older image must be open to the drop pass.
void test_images_at_their_floor_still_drop() {
    const std::vector<std::uint64_t> full(6, 20);
    const bool droppable[6] = {true, true, true, true, true, true};
    const auto plan = plan_vision_shrinks(full, full, 100, std::span<const bool>(droppable, 6), 12);
    require(plan.total <= 100, "images at their floor were not dropped: total " + std::to_string(plan.total));
    require(!plan.dropped[5], "the newest image was dropped while older ones could be");
}

} // namespace

int main() {
    try {
        test_under_budget_shrinks_nothing();
        test_append_keeps_earlier_decisions();
        test_decisions_depend_only_on_the_prefix();
        test_newest_shrinks_only_when_nothing_else_is_left();
        test_drops_keep_earlier_decisions();
        test_no_droppable_items_only_shrink();
        test_video_after_the_newest_image_keeps_it_sharp();
        test_images_at_their_floor_still_drop();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "media budget plan tests passed\n";
    return 0;
}
