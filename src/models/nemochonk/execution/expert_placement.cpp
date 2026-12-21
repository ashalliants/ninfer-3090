// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). See expert_placement.h.

#include "models/nemochonk/execution/expert_placement.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::nemochonk {

std::uint32_t ExpertPlacement::slots_needed(std::uint32_t keys, std::uint32_t frames, std::uint32_t spare_slots) noexcept {
    const std::uint32_t outside = keys > frames ? keys - frames : 0;
    // Every record in a frame leaves nothing to move out of the frames, so no spare slot is needed then.
    return outside + (outside != 0 ? spare_slots : 0);
}

ExpertPlacement::ExpertPlacement(const ExpertPlacementOptions& options)
    : banks_(options.banks), experts_(options.experts), options_(options),
      policy_(options.banks * options.experts, std::min(options.frames, options.banks * options.experts), options.halving_period) {
    if (banks_ == 0 || experts_ == 0) { throw std::invalid_argument("nemochonk expert placement: no banks or experts"); }
    const std::uint32_t keys = banks_ * experts_;
    frames_                  = std::min(options.frames, keys);
    if (frames_ < keys && frames_ != 0 && options.spare_slots == 0) {
        throw std::invalid_argument("nemochonk expert placement: moving records between frames and slots needs a spare slot");
    }
    slots_ = slots_needed(keys, frames_, options.spare_slots);
    frame_of_.assign(keys, -1);
    slot_of_.assign(keys, -1);
    moving_.assign(keys, 0);
    seen_.assign(experts_, 0);

    // The frames spread evenly over the banks (each bank's lowest ids), the other records in key order in the slots.
    std::vector<std::uint32_t> resident;
    std::int32_t frame = 0, slot = 0;
    for (std::uint32_t b = 0; b < banks_; ++b) {
        const std::uint32_t here = frames_ / banks_ + (b < frames_ % banks_ ? 1 : 0);
        for (std::uint32_t e = 0; e < experts_; ++e) {
            const std::uint32_t key = b * experts_ + e;
            if (e < here) {
                frame_of_[key] = frame++;
                resident.push_back(key);
            } else {
                slot_of_[key] = slot++;
            }
        }
    }
    for (std::uint32_t s = static_cast<std::uint32_t>(slot); s < slots_; ++s) { free_slots_.push_back(s); }
    std::reverse(free_slots_.begin(), free_slots_.end()); // the lowest spare slot is used first
    policy_.seed(resident, {});
}

void ExpertPlacement::observe(std::span<const std::int32_t> ids, std::size_t stride, std::size_t count) {
    ++stats_.observed_calls;
    std::size_t budget = options_.admissions_per_call;
    for (std::uint32_t b = 0; b < banks_; ++b) {
        if (static_cast<std::size_t>(b) * stride + count > ids.size()) { throw std::invalid_argument("nemochonk expert placement: route log too short"); }
        group_.clear();
        for (std::size_t i = 0; i < count; ++i) {
            const std::int32_t e = ids[static_cast<std::size_t>(b) * stride + i];
            if (e < 0 || static_cast<std::uint32_t>(e) >= experts_ || seen_[static_cast<std::size_t>(e)] != 0) { continue; }
            seen_[static_cast<std::size_t>(e)] = 1;
            group_.push_back(b * experts_ + static_cast<std::uint32_t>(e));
        }
        for (const std::uint32_t key : group_) {
            seen_[key - b * experts_] = 0;
            ++stats_.routed;
            if (in_frame(key)) { ++stats_.hits; }
        }
        if (frames_ == 0 || frames_ == keys() || group_.empty()) { continue; } // nothing can move
        policy_.step(group_, step_, budget);
        budget -= std::min(budget, step_.admitted.size());
        want_frame_.insert(want_frame_.end(), step_.admitted.begin(), step_.admitted.end());
        want_slot_.insert(want_slot_.end(), step_.victims.begin(), step_.victims.end());
    }
    // Stale candidates are dropped when planned; if they pile up (many admitted and evicted again before a move),
    // rebuild the lists from the placement itself.
    if (want_frame_.size() + want_slot_.size() > 2ULL * keys()) {
        want_frame_.clear();
        want_slot_.clear();
        for (std::uint32_t key = 0; key < keys(); ++key) {
            if (!moving(key)) { recheck(key); }
        }
    }
}

void ExpertPlacement::recheck(std::uint32_t key) {
    if (wanted(key) && !in_frame(key)) { want_frame_.push_back(key); }
    if (!wanted(key) && in_frame(key)) { want_slot_.push_back(key); }
}

void ExpertPlacement::plan(std::vector<Move>& out) {
    std::uint32_t started = 0;
    while (started < options_.moves_per_call && !want_frame_.empty() && !free_frames_.empty()) {
        const std::uint32_t key = want_frame_.front();
        want_frame_.pop_front();
        if (!wanted(key) || moving(key) || in_frame(key)) { continue; } // stale (completion re-checks a moving one)
        const std::uint32_t to = free_frames_.back();
        free_frames_.pop_back();
        moving_[key] = 1;
        out.push_back({Kind::Promote, key, slot(key), to});
        ++started;
    }
    started = 0;
    while (started < options_.moves_per_call && !want_slot_.empty() && !free_slots_.empty()) {
        const std::uint32_t key = want_slot_.front();
        want_slot_.pop_front();
        if (wanted(key) || moving(key) || !in_frame(key)) { continue; }
        const std::uint32_t to = free_slots_.back();
        free_slots_.pop_back();
        moving_[key] = 1;
        out.push_back({Kind::Demote, key, frame(key), to});
        ++started;
    }
}

void ExpertPlacement::complete(const Move& move) {
    const std::uint32_t key = move.key;
    if (key >= keys() || moving_[key] == 0) { throw std::logic_error("nemochonk expert placement: completing a move that was not planned"); }
    moving_[key] = 0;
    if (move.kind == Kind::Promote) {
        frame_of_[key] = static_cast<std::int32_t>(move.to);
        slot_of_[key]  = -1;
        free_slots_.push_back(move.from);
        ++stats_.promotions;
    } else {
        slot_of_[key]  = static_cast<std::int32_t>(move.to);
        frame_of_[key] = -1;
        free_frames_.push_back(move.from);
        ++stats_.demotions;
    }
    recheck(key);
}

} // namespace ninfer::models::nemochonk
