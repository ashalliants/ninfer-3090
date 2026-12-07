// Keeping a conversation's endpoint checkpoint in a full Host tier (CPU only, header only;
// program/endpoint_room.h): which capture groups a prompt's tail folds together, and which of the
// conversation's own points the endpoint displaces. In the router session of 2026-12-06, 64 of 151
// Qwen4 turns skipped their endpoint: the prompt's own checkpoint 3 tokens short of the prompt's
// end held the tier's last image, and the next turn prefilled ~1,650 tokens again.
#include "models/qwen4_exp/program/endpoint_room.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using ninfer::models::qwen4_exp::EndpointRoomCandidate;
using ninfer::models::qwen4_exp::fold_close_anchors;
using ninfer::models::qwen4_exp::kAnchorFoldTokens;
using ninfer::models::qwen4_exp::plan_endpoint_room;
using ninfer::runtime::CheckpointRole;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Group {
    std::uint32_t frontier = 0;
    std::vector<CheckpointRole> roles;
};

std::vector<std::uint32_t> frontiers(const std::vector<Group>& groups) {
    std::vector<std::uint32_t> out;
    for (const auto& group : groups) { out.push_back(group.frontier); }
    return out;
}

bool has(const Group& group, CheckpointRole role) {
    for (const auto r : group.roles) {
        if (r == role) { return true; }
    }
    return false;
}

// The router's chat prompt of 112,008 tokens: the input-replay point at the end of the last
// message's content (112,001) and the prompt-end anchor after its closing tokens (112,004).
void chat_tail_anchor_folds_into_the_input_point() {
    std::vector<Group> groups{{.frontier = 20'000, .roles = {CheckpointRole::SharedPrefix}},
                              {.frontier = 112'001, .roles = {CheckpointRole::InputReplay}},
                              {.frontier = 112'004, .roles = {CheckpointRole::LongAnchor}}};
    fold_close_anchors(groups);
    require(frontiers(groups) == std::vector<std::uint32_t>{20'000, 112'001}, "the tail anchor is not folded");
    require(has(groups[1], CheckpointRole::InputReplay) && has(groups[1], CheckpointRole::LongAnchor) &&
                groups[1].roles.size() == 2,
            "the folded group must carry both roles");
    require(groups[0].roles.size() == 1, "the shared prefix is untouched");
}

void folding_keeps_what_it_must() {
    // Far enough apart: two captures.
    std::vector<Group> apart{{.frontier = 1'000, .roles = {CheckpointRole::InputReplay}},
                             {.frontier = 1'000 + kAnchorFoldTokens, .roles = {CheckpointRole::LongAnchor}}};
    fold_close_anchors(apart);
    require(apart.size() == 2, "an anchor kAnchorFoldTokens above the input point is kept");
    // An input-replay point is never moved, even right above an anchor (a raw prompt's exact hit).
    std::vector<Group> input_above{{.frontier = 4'092, .roles = {CheckpointRole::LongAnchor}},
                                   {.frontier = 4'096, .roles = {CheckpointRole::InputReplay}}};
    fold_close_anchors(input_above);
    require(input_above.size() == 2, "an input point above an anchor must stay at its frontier");
    // A shared prefix neither absorbs an anchor nor moves.
    std::vector<Group> shared{{.frontier = 3'000, .roles = {CheckpointRole::SharedPrefix}},
                              {.frontier = 3'010, .roles = {CheckpointRole::LongAnchor}}};
    fold_close_anchors(shared);
    require(shared.size() == 2, "an anchor is not folded into a shared prefix");
    // A group with an anchor and another role is not folded away.
    std::vector<Group> mixed{{.frontier = 5'000, .roles = {CheckpointRole::InputReplay}},
                             {.frontier = 5'003, .roles = {CheckpointRole::LongAnchor, CheckpointRole::SharedPrefix}}};
    fold_close_anchors(mixed);
    require(mixed.size() == 2, "a group with a shared role keeps its frontier");
    // Anchors chain onto the kept group only (each measured from the group they would join).
    std::vector<Group> chain{{.frontier = 9'000, .roles = {CheckpointRole::InputReplay}},
                             {.frontier = 9'010, .roles = {CheckpointRole::LongAnchor}},
                             {.frontier = 9'070, .roles = {CheckpointRole::LongAnchor}}};
    fold_close_anchors(chain);
    require(frontiers(chain) == std::vector<std::uint32_t>{9'000, 9'070}, "the anchor 70 tokens up must stay");
    std::vector<Group> empty;
    fold_close_anchors(empty);
    require(empty.empty(), "no groups, nothing folded");
}

// A Host tier: each checkpoint's slabs, and slabs something else (the lane's mirror) references.
struct Tier {
    std::map<int, std::set<int>> slabs;
    std::set<int> mirrored;
    std::size_t slab_bytes = 1;

    std::size_t released(std::span<const int> set) const {
        std::map<int, int> held;
        std::map<int, int> total;
        for (const auto& [handle, owned] : slabs) {
            for (const int slab : owned) { ++total[slab]; }
        }
        std::set<int> unique(set.begin(), set.end());
        for (const int handle : unique) {
            for (const int slab : slabs.at(handle)) { ++held[slab]; }
        }
        std::size_t out = 0;
        for (const auto& [slab, count] : held) {
            if (!mirrored.contains(slab) && total[slab] == count) { out += slab_bytes; }
        }
        return out;
    }
};

std::vector<int> plan(const Tier& tier, std::vector<EndpointRoomCandidate<int>> candidates, std::size_t shortage) {
    return plan_endpoint_room(std::move(candidates), shortage,
                              [&](std::span<const int> set) { return tier.released(set); });
}

// Pages 0..9 are the mirror's; each checkpoint holds pages and its own 4-slab image.
Tier conversation() {
    Tier tier;
    for (int page = 0; page < 10; ++page) { tier.mirrored.insert(page); }
    tier.slabs[1] = {0, 1, 2, 100, 101, 102, 103};          // an older turn's anchor at 200
    tier.slabs[2] = {0, 1, 2, 3, 4, 110, 111, 112, 113};     // an older turn's anchor at 300
    tier.slabs[3] = {0, 1, 2, 3, 4, 5, 6, 120, 121, 122, 123}; // this prompt's input point at 600
    tier.slabs[4] = tier.slabs[3];                            // and its anchor role (same group)
    return tier;
}

void older_turns_go_first() {
    const Tier tier = conversation();
    const std::vector<EndpointRoomCandidate<int>> all{
        {.handle = 3, .frontier = 600}, {.handle = 4, .frontier = 600}, {.handle = 1, .frontier = 200}, {.handle = 2, .frontier = 300}};
    require(plan(tier, all, 4) == std::vector<int>{1}, "one image: the oldest turn's anchor goes");
    require(plan(tier, all, 8) == std::vector<int>{1, 2}, "two images: both older anchors, this prompt's point stays");
    const auto three = plan(tier, all, 12);
    require(three == std::vector<int>{1, 2, 3, 4}, "three images: this prompt's group goes whole (both roles)");
    require(plan(tier, all, 13).empty(), "more than every point frees: release nothing");
    require(plan(tier, all, 0).empty(), "no shortage: release nothing");
}

void the_input_point_alone() {
    // The skipped-endpoint case: the conversation's only point is this prompt's group.
    const Tier tier = conversation();
    const std::vector<EndpointRoomCandidate<int>> own{{.handle = 3, .frontier = 600}, {.handle = 4, .frontier = 600}};
    require(plan(tier, own, 4) == std::vector<int>{3, 4}, "the group's image frees only with both its records");
    const std::vector<EndpointRoomCandidate<int>> half{{.handle = 3, .frontier = 600}};
    require(plan(tier, half, 1).empty(), "one record of a group frees nothing: release nothing");
}

void unneeded_members_are_kept() {
    // The shallowest frees nothing (its image is shared with a record outside the candidates), so
    // the set must not take it along.
    Tier tier = conversation();
    tier.slabs[5] = {100, 101, 102, 103}; // another holder of the oldest anchor's image
    const std::vector<EndpointRoomCandidate<int>> all{
        {.handle = 1, .frontier = 200}, {.handle = 2, .frontier = 300}, {.handle = 3, .frontier = 600}, {.handle = 4, .frontier = 600}};
    require(plan(tier, all, 4) == std::vector<int>{2}, "a member that frees nothing is not released");
}

} // namespace

int main() {
    try {
        chat_tail_anchor_folds_into_the_input_point();
        folding_keeps_what_it_must();
        older_turns_go_first();
        the_input_point_alone();
        unneeded_members_are_kept();
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("qwen4_exp endpoint room checks passed\n");
    return 0;
}
