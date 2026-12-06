#pragma once

// Written for NInfer-3090. Host only, header only: two context-cache policies of the Qwen3.8-Flash-Next
// Program that keep a conversation's endpoint checkpoint when the Host tier is full.
//
// - fold_close_anchors: a private long anchor a few tokens above a shallower private capture group
//   (a chat prompt's anchor after the last message, 3 tokens above its input-replay point at the end
//   of that message's content) joins that group instead of capturing a second state image.
// - plan_endpoint_room: which of the conversation's own points, all prefixes of the endpoint, to
//   release so the endpoint fits. The endpoint is what the conversation's next turn resumes from;
//   without it, that turn resumes from the prompt's checkpoint and prefills the output again.

#include "runtime/contract/resources.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp {

// A long anchor this close above a shallower private group is folded into it. Any request that
// matches the deeper frontier matches the shallower one, so the separate capture saves a later
// resume at most this many tokens of prefill (part of one prefill call), for a second state image
// (the router logs ~64 MiB per endpoint on Qwen4-35B-A3B), a ~20 ms capture and one more prefill
// call splitting the prompt's tail.
inline constexpr std::uint32_t kAnchorFoldTokens = 64;

// `groups` ascending by frontier, one per frontier (each has `frontier` and `roles`). A group whose
// only role is LongAnchor, less than `distance` tokens above the previous kept group whose roles are
// all private (InputReplay or LongAnchor), adds its role to that group and is dropped. An
// input-replay point is never moved: it is where a retry of the prompt resumes, and at the prompt's
// end it is the exact hit with the last position's logits. Shared prefixes are never moved either:
// other conversations match them at their own frontier.
template <class Group>
void fold_close_anchors(std::vector<Group>& groups, std::uint32_t distance = kAnchorFoldTokens) {
    using runtime::CheckpointRole;
    const auto anchor_only = [](const Group& group) {
        return group.roles.size() == 1 && group.roles.front() == CheckpointRole::LongAnchor;
    };
    const auto private_only = [](const Group& group) {
        return !group.roles.empty() && std::all_of(group.roles.begin(), group.roles.end(), [](CheckpointRole role) {
                   return role == CheckpointRole::InputReplay || role == CheckpointRole::LongAnchor;
               });
    };
    std::vector<Group> kept;
    kept.reserve(groups.size());
    for (auto& group : groups) {
        if (!kept.empty() && anchor_only(group) && private_only(kept.back()) &&
            group.frontier - kept.back().frontier < distance) {
            auto& roles = kept.back().roles;
            if (std::find(roles.begin(), roles.end(), CheckpointRole::LongAnchor) == roles.end()) {
                roles.push_back(CheckpointRole::LongAnchor);
            }
            continue;
        }
        kept.push_back(std::move(group));
    }
    groups = std::move(kept);
}

// One of the conversation's points the endpoint supersedes: a prefix of the endpoint below the
// prompt's end, unpinned.
template <class Handle>
struct EndpointRoomCandidate {
    Handle handle;
    std::uint32_t frontier = 0;
};

// The points to release so `shortage` Host bytes come free, or none when releasing all of them would
// not: never a release that does not let the endpoint in. Older turns' points (the shallowest) go
// first and the deepest last, since it is the one a retry of this prompt resumes from; then any
// member the set does not need is kept, deepest first. `released(set)` is the Host bytes erasing
// exactly that set frees (a slab another holder still references, such as a page the lane's mirror
// holds, frees nothing; the records of one capture group share their image, so it frees only with
// all of them).
template <class Handle, class Released>
[[nodiscard]] std::vector<Handle> plan_endpoint_room(std::vector<EndpointRoomCandidate<Handle>> candidates,
                                                     std::size_t shortage, Released&& released) {
    if (shortage == 0 || candidates.empty()) { return {}; }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
    std::vector<Handle> set;
    set.reserve(candidates.size());
    bool enough = false;
    for (const auto& candidate : candidates) {
        set.push_back(candidate.handle);
        if (released(std::span<const Handle>(set)) >= shortage) {
            enough = true;
            break;
        }
    }
    if (!enough) { return {}; }
    for (std::size_t i = set.size(); i-- > 0;) {
        if (set.size() == 1) { break; }
        auto without = set;
        without.erase(without.begin() + static_cast<std::ptrdiff_t>(i));
        if (released(std::span<const Handle>(without)) >= shortage) { set = std::move(without); }
    }
    return set;
}

} // namespace ninfer::models::qwen4_exp
