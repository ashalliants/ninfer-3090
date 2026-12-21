// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). See expert_placement.h.

#include "models/nemochonk/execution/expert_placement.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::nemochonk {

std::uint32_t ExpertPlacement::slots_needed(std::uint32_t keys, std::uint32_t frames, std::uint32_t spare_slots) noexcept {
    const std::uint32_t outside = keys > frames ? keys - frames : 0;
    // Every record in a frame leaves nothing to move out of the frames, so no spare slot is needed then.
    return outside + (outside != 0 ? spare_slots : 0);
}

std::uint32_t ExpertPlacement::min_partial_slots(std::uint32_t experts, std::uint32_t moves_per_call, std::uint32_t spare_slots) noexcept {
    // A fault may not evict the calling bank's routed records (at most every expert of the bank) nor take a slot the
    // moves hold: a promotion's source, a demotion's destination, or one freed and not yet settled, which plan() keeps
    // within spare_slots + 4 * moves_per_call in a partial placement (room for about two boundaries of each). One
    // more is the victim.
    return experts + kHeldMoves * moves_per_call + spare_slots + 1;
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
    if (options.slots != 0 && options.slots < slots_) {
        if (options.slots < min_partial_slots(experts_, options.moves_per_call, options.spare_slots)) {
            throw std::invalid_argument("nemochonk expert placement: " + std::to_string(options.slots) + " slots are too few to fault records in (" +
                                        std::to_string(min_partial_slots(experts_, options.moves_per_call, options.spare_slots)) + " at least)");
        }
        slots_   = options.slots;
        partial_ = true;
    }
    frame_of_.assign(keys, -1);
    slot_of_.assign(keys, -1);
    moving_.assign(keys, 0);
    seen_.assign(experts_, 0);
    slot_key_.assign(slots_, -1);
    referenced_.assign(slots_, 0);

    // The frames spread evenly over the banks (each bank's lowest ids), then the slots (each bank's next ids): every
    // other record, or in a partial placement one slot at a time to each bank that has records left, in turn.
    std::vector<std::uint32_t> in_frames(banks_), in_slots(banks_);
    for (std::uint32_t b = 0; b < banks_; ++b) {
        in_frames[b] = frames_ / banks_ + (b < frames_ % banks_ ? 1 : 0);
        in_slots[b]  = partial_ ? 0 : experts_ - in_frames[b];
    }
    for (std::uint32_t left = partial_ ? slots_ - options.spare_slots : 0, b = 0; left > 0; b = b + 1 == banks_ ? 0 : b + 1) {
        if (in_frames[b] + in_slots[b] < experts_) {
            ++in_slots[b];
            --left;
        }
    }
    std::vector<std::uint32_t> resident;
    std::int32_t frame = 0, slot = 0;
    for (std::uint32_t b = 0; b < banks_; ++b) {
        for (std::uint32_t e = 0; e < experts_; ++e) {
            const std::uint32_t key = b * experts_ + e;
            if (e < in_frames[b]) {
                frame_of_[key] = frame++;
                resident.push_back(key);
            } else if (e < in_frames[b] + in_slots[b]) {
                slot_key_[static_cast<std::size_t>(slot)] = static_cast<std::int32_t>(key);
                slot_of_[key]                             = slot++;
            }
        }
    }
    for (std::uint32_t s = static_cast<std::uint32_t>(slot); s < slots_; ++s) { free_slots_.push_back(s); }
    settled_.assign(slots_, 1); // the spare slots: never read by any call
    released_.assign(slots_, 0);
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
            if (in_slot(key)) { referenced_[static_cast<std::size_t>(slot_of_[key])] = 1; }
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
    // A partial placement's faults evict from the slots no move holds. Promotions are what free slots (on completion),
    // so they wait while the slots held by moves are at the bound min_partial_slots() assumes; demotions and drops
    // only take free slots or none.
    const std::uint32_t held_bound = options_.spare_slots + kHeldMoves * options_.moves_per_call;
    const auto room                = [&] { return !partial_ || promoting_ + demoting_ + unsettled_ < held_bound; };
    std::uint32_t started          = 0;
    while (started < options_.moves_per_call && !want_frame_.empty() && !free_frames_.empty() && room()) {
        const std::uint32_t key = want_frame_.front();
        want_frame_.pop_front();
        // Stale (completion re-checks a moving record, a fault an absent one).
        if (!wanted(key) || moving(key) || !in_slot(key)) { continue; }
        const std::uint32_t to = free_frames_.back();
        free_frames_.pop_back();
        moving_[key] = 1;
        out.push_back({Kind::Promote, key, slot(key), to});
        ++promoting_;
        ++started;
    }
    started = 0;
    // Demotions while a slot is free; a partial placement drops the rest to the file.
    while (started < options_.moves_per_call && !want_slot_.empty() && (!free_slots_.empty() || partial_)) {
        const std::uint32_t key = want_slot_.front();
        want_slot_.pop_front();
        if (wanted(key) || moving(key) || !in_frame(key)) { continue; }
        moving_[key] = 1;
        if (free_slots_.empty() || !room()) { // a partial placement's moves may not hold more slots: to the file
            out.push_back({Kind::Drop, key, frame(key), 0});
        } else {
            const std::uint32_t to = free_slots_.back();
            free_slots_.pop_back();
            if (settled_[to] == 0) { --unsettled_; } // still held, now by the demotion
            settled_[to] = 0;
            out.push_back({Kind::Demote, key, frame(key), to});
            ++demoting_;
        }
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
        slot_key_[move.from] = -1;
        free_slots_.push_back(move.from);
        settled_[move.from] = 0; // calls before this boundary may still read it
        ++released_[move.from];
        ++unsettled_;
        --promoting_;
        ++stats_.promotions;
    } else if (move.kind == Kind::Demote) {
        slot_of_[key]      = static_cast<std::int32_t>(move.to);
        slot_key_[move.to] = static_cast<std::int32_t>(key);
        frame_of_[key]     = -1;
        free_frames_.push_back(move.from);
        --demoting_;
        ++stats_.demotions;
    } else {
        frame_of_[key] = -1;
        free_frames_.push_back(move.from);
        ++stats_.drops;
    }
    recheck(key);
}

ExpertPlacement::Fault ExpertPlacement::fault(std::uint32_t key, std::span<const std::uint64_t> routed) {
    if (key >= keys() || !absent(key)) { throw std::logic_error("nemochonk expert placement: faulting a record that is not in the file"); }
    if (routed.size() * 64 < experts_) { throw std::invalid_argument("nemochonk expert placement: the routed mask is shorter than a bank"); }
    const std::uint32_t bank = key / experts_;
    // A settled free slot: nothing to evict. The demotions need about spare_slots free, so a fault takes one only
    // beyond those, or when nothing can be evicted.
    const auto take_free = [&]() -> std::int64_t {
        for (std::size_t i = free_slots_.size(); i-- > 0;) {
            const std::uint32_t s = free_slots_[i];
            if (settled_[s] == 0) { continue; }
            free_slots_.erase(free_slots_.begin() + static_cast<std::ptrdiff_t>(i));
            settled_[s]    = 0;
            slot_of_[key]  = static_cast<std::int32_t>(s);
            slot_key_[s]   = static_cast<std::int32_t>(key);
            referenced_[s] = 1;
            ++stats_.faults;
            recheck(key);
            return s;
        }
        return -1;
    };
    if (free_slots_.size() > options_.spare_slots) {
        if (const std::int64_t s = take_free(); s >= 0) { return {static_cast<std::uint32_t>(s), kNoEviction}; }
    }
    // Two turns of the hand: the first clears the reference bits it passes, so the second finds a victim unless
    // every slot is free, in transit or routed by this call.
    for (std::uint64_t step = 0; step < 2ULL * slots_; ++step) {
        const std::uint32_t s = hand_;
        hand_                 = hand_ + 1 == slots_ ? 0 : hand_ + 1;
        const std::int32_t victim = slot_key_[s];
        if (victim < 0 || moving_[static_cast<std::size_t>(victim)] != 0) { continue; }
        const auto v = static_cast<std::uint32_t>(victim);
        const std::uint32_t e = v % experts_;
        if (v / experts_ == bank && ((routed[e / 64] >> (e % 64)) & 1U) != 0) { continue; }
        if (referenced_[s] != 0) {
            referenced_[s] = 0;
            continue;
        }
        slot_of_[v]    = -1;
        slot_of_[key]  = static_cast<std::int32_t>(s);
        slot_key_[s]   = static_cast<std::int32_t>(key);
        referenced_[s] = 1;
        ++stats_.faults;
        recheck(key);
        return {s, v};
    }
    if (const std::int64_t s = take_free(); s >= 0) { return {static_cast<std::uint32_t>(s), kNoEviction}; }
    throw std::runtime_error("nemochonk expert placement: no slot to fault a record into (every slot is free, in transit or routed)");
}

void ExpertPlacement::settle(std::uint32_t slot, std::uint32_t release) {
    if (slot >= slots_) { throw std::logic_error("nemochonk expert placement: settling a slot that does not exist"); }
    if (release != released_[slot] || settled_[slot] != 0) { return; } // freed again since, or settled
    if (std::find(free_slots_.begin(), free_slots_.end(), slot) == free_slots_.end()) { return; } // taken meanwhile
    settled_[slot] = 1;
    --unsettled_;
}

} // namespace ninfer::models::nemochonk
