// Resident resume's bookkeeping (CPU only, header only; program/resident_lane.h): when a binding of a
// lane resumes in place (no restore), and which parked states a binding forgets. Resuming in place
// when the lane no longer holds the checkpoint's bytes would continue from the wrong state, so every
// way the device state can go stale must fall back to the restore.
#include "models/qwen4_exp/program/resident_lane.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using ninfer::models::qwen4_exp::bind_resident;
using ninfer::models::qwen4_exp::resident_pages;
using ninfer::models::qwen4_exp::ResidentLane;

namespace {

// A checkpoint handle as the context cache's: a slot and the generation that guards its reuse.
struct Handle {
    std::uint32_t index      = 0;
    std::uint64_t generation = 0;
    friend bool operator==(Handle, Handle) noexcept = default;
};

constexpr std::uint32_t kPage = 64;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::vector<std::uint32_t> range(std::uint32_t first, std::uint32_t count) {
    std::vector<std::uint32_t> out(count);
    for (std::uint32_t i = 0; i < count; ++i) { out[i] = first + i; }
    return out;
}

void page_count() {
    require(resident_pages(0, kPage) == 0, "no tokens cover no page");
    require(resident_pages(1, kPage) == 1, "one token covers one page");
    require(resident_pages(64, kPage) == 1, "a full page is one page");
    require(resident_pages(65, kPage) == 2, "a token past a full page needs a second");
    require(resident_pages(111'985, kPage) == 1'750, "the 112K turn's endpoint covers 1,750 pages");
}

void parks_only_the_covered_pages() {
    ResidentLane<Handle> lane;
    const auto pages = range(0, 1'760); // the request's extent: prompt and output budget
    lane.park({3, 7}, pages, 111'985, kPage);
    require(lane.parked() && lane.holds({3, 7}), "a captured endpoint parks");
    require(lane.pages().size() == 1'750, "only the pages holding the endpoint's KV stay parked");
    require(!lane.holds({3, 8}), "a reused slot (a later generation) is another checkpoint");

    ResidentLane<Handle> short_lane;
    short_lane.park({1, 1}, range(0, 2), 200, kPage);
    require(!short_lane.parked(), "a lane whose pages do not cover the frontier does not park");
    short_lane.park({1, 1}, range(0, 4), 0, kPage);
    require(!short_lane.parked(), "an empty state does not park");
}

void the_next_turn_resumes_in_place() {
    std::array<ResidentLane<Handle>, 1> lanes;
    lanes[0].park({5, 2}, range(0, 1'760), 111'985, kPage);
    // The next turn's prompt is longer, so its extent takes more pages; one lane alone gets the
    // lowest free pages, the same leading ones.
    const auto taken = range(0, 1'800);
    require(bind_resident<Handle>(lanes, 0, Handle{5, 2}, taken, true), "the conversation's next turn resumes in place");
    require(!lanes[0].parked(), "a resume consumes the parked state (the lane is now that request's)");
    require(!bind_resident<Handle>(lanes, 0, Handle{5, 2}, taken, true), "a consumed state never resumes twice");
}

void every_mismatch_restores() {
    const auto taken = range(0, 1'800);
    const auto parked = [] {
        std::array<ResidentLane<Handle>, 1> lanes;
        lanes[0].park({5, 2}, range(0, 1'760), 111'985, kPage);
        return lanes;
    };
    {
        auto lanes = parked();
        require(!bind_resident<Handle>(lanes, 0, Handle{4, 2}, taken, true), "another checkpoint restores");
        require(!lanes[0].parked(), "binding the lane to anything else forgets its parked state");
    }
    {
        auto lanes = parked();
        require(!bind_resident<Handle>(lanes, 0, std::nullopt, taken, true), "a root binding prefills");
        require(!lanes[0].parked(), "a root binding forgets the parked state (it zeroes the lane)");
    }
    {
        auto lanes = parked();
        require(!bind_resident<Handle>(lanes, 0, Handle{5, 2}, taken, false), "the option off always restores");
        require(!lanes[0].parked(), "the option off keeps nothing parked");
    }
    {
        auto lanes = parked();
        auto moved = taken;
        std::swap(moved[3], moved[4]);
        require(!bind_resident<Handle>(lanes, 0, Handle{5, 2}, moved, true),
                "a block table that maps the KV elsewhere restores (the forward reads through it)");
    }
    {
        auto lanes = parked();
        require(!bind_resident<Handle>(lanes, 0, Handle{5, 2}, range(0, 100), true),
                "a binding with fewer pages than the parked KV restores");
    }
    {
        auto lanes = parked();
        require(!bind_resident<Handle>(lanes, 0, Handle{5, 2}, range(1, 1'800), true),
                "a binding whose pages start elsewhere restores");
    }
}

void other_lanes_forget_only_what_is_taken() {
    std::array<ResidentLane<Handle>, 3> lanes;
    lanes[1].park({1, 1}, range(100, 10), 600, kPage);
    lanes[2].park({2, 1}, range(200, 10), 600, kPage);
    // Lane 0 binds pages that include one of lane 2's: lane 2's KV will be overwritten.
    auto taken = range(0, 20);
    taken.push_back(205);
    require(!bind_resident<Handle>(lanes, 0, std::nullopt, taken, true), "a root binding does not resume");
    require(lanes[1].parked(), "a lane whose pages were not taken stays parked");
    require(!lanes[2].parked(), "a lane one of whose pages was taken is forgotten");
    require(bind_resident<Handle>(lanes, 1, Handle{1, 1}, range(100, 12), true), "the untouched lane still resumes");
}

} // namespace

int main() {
    try {
        page_count();
        parks_only_the_covered_pages();
        the_next_turn_resumes_in_place();
        every_mismatch_restores();
        other_lanes_forget_only_what_is_taken();
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("qwen4_exp resident lane checks passed\n");
    return 0;
}
