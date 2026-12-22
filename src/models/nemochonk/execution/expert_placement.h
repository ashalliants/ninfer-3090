#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// Where each routed-expert record lives in resident expert mode (resident_experts.h), as host bookkeeping with no
// CUDA: every record (key = bank * experts + expert) is in at most one place, a device frame or a pinned RAM slot,
// and the experts kernel reads it there through a per-bank address table. Nothing is kept twice: the frames hold the
// hottest records, the slots the rest, plus a few spare slots.
//
// When the RAM cannot be pinned for every record (options.slots below slots_needed: partial residency), the records
// that fit in neither stay in the artifact file (absent: a null table entry). A call that routes one faults it in
// (fault(): a slot taken from the least recently used record in a slot, by a clock over the slots, which goes back to
// the file) before the experts read it. The slots a fault takes are only ever its own evictions, never the spare
// slots the moves below use (resident_experts.h says why).
//
// Which records should be in frames is qwen4_exp's LFRU policy (program/expert_cache/expert_cache.h, LfruPolicy, used
// as it is; model-independent host code): its resident set, of capacity = frames, is the wanted set. One step per
// bank per observed call (the bank's distinct routed experts), with a small admission budget per call so a new
// record enters only when it outranks the one it replaces, and the wanted set moves no faster than the copies.
//
// Moves make the physical placement follow the wanted set, between forward calls:
//   promote  a wanted record in a slot -> a free frame   (host-to-device copy; frees the slot when it completes)
//   demote   an unwanted record in a frame -> a free slot (device-to-host copy; frees the frame when it completes)
//   drop     an unwanted record in a frame -> the file, when no slot is free (partial residency; no copy; frees the
//            frame when it is published, as a demotion does)
// A wanted record that is absent is not promoted until a fault has brought it into a slot.
// A record keeps its old place, and the table its old address, until its move completes; then the table switches
// (publish) and the old place is free. So a frame or slot is written only while no table entry names it, and a move
// is planned only into a place that was freed at an earlier boundary. resident_experts.cpp orders the GPU side
// (the copies wait for every call enqueued before the boundary; a move is published once its copy has completed).
// A record in transit is not moved again; when its move completes the placement re-checks it against the wanted set.
//
// Initial placement (before any route is seen): the frames are spread evenly over the banks (each bank's lowest
// expert ids); so are the slots (each bank's next ids; every other record when they all fit), the spare slots last.

#include "models/qwen4_exp/program/expert_cache/expert_cache.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <vector>

namespace ninfer::models::nemochonk {

struct ExpertPlacementOptions {
    std::uint32_t banks   = 0;
    std::uint32_t experts = 0; // per bank
    std::uint32_t frames  = 0; // device frames (clamped to the key count)
    std::uint32_t spare_slots = 16; // RAM slots beyond one per record not in a frame (room for demotions)
    std::uint32_t moves_per_call = 8; // promotions, and separately demotions, started per boundary
    std::uint32_t admissions_per_call = 8; // records the policy may newly want per observed call (all banks)
    std::uint32_t halving_period = 0; // LfruPolicy's count halving (0: never)
    // RAM slots when fewer than slots_needed(keys, frames, spare_slots) can be pinned (partial residency; spare
    // slots included). 0: slots_needed, every record has a place. A partial placement needs at least
    // min_partial_slots(): a fault must find a record to evict outside the calling bank's routed experts and the
    // slots the moves hold (plan() keeps those within spare_slots + kHeldMoves * moves_per_call).
    std::uint32_t slots = 0;
};

class ExpertPlacement {
public:
    enum class Kind : std::uint8_t { Promote, Demote, Drop };
    struct Move {
        Kind kind;
        std::uint32_t key;
        std::uint32_t from; // the frame (demote, drop) or slot (promote) it leaves
        std::uint32_t to;   // the slot (demote) or frame (promote) it enters; unused for a drop
    };
    struct Stats {
        std::uint64_t observed_calls = 0;
        std::uint64_t routed = 0; // distinct (bank, expert) uses observed
        std::uint64_t hits   = 0; // of those, in a frame when observed
        std::uint64_t promotions = 0, demotions = 0, drops = 0; // moves completed
        std::uint64_t faults = 0; // records brought in from the file, each evicting one in a slot
    };
    // A fault's outcome: the record's slot, and the record that left it for the file.
    static constexpr std::uint32_t kNoEviction = 0xFFFFFFFFU;
    // Slots a partial placement's moves may hold, in moves_per_call (min_partial_slots, plan()).
    static constexpr std::uint32_t kHeldMoves = 4;
    struct Fault {
        std::uint32_t slot    = 0;
        std::uint32_t evicted = kNoEviction; // the record sent to the file, or kNoEviction when a settled free slot was used
    };

    explicit ExpertPlacement(const ExpertPlacementOptions& options);

    [[nodiscard]] std::uint32_t keys() const noexcept { return banks_ * experts_; }
    [[nodiscard]] std::uint32_t frames() const noexcept { return frames_; }
    // Slots: one per record that starts outside a frame, plus the spare ones.
    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    // RAM slots a placement of `frames` frames over `keys` records needs (the pinned memory of resident mode).
    [[nodiscard]] static std::uint32_t slots_needed(std::uint32_t keys, std::uint32_t frames, std::uint32_t spare_slots) noexcept;
    // The fewest slots a partial placement takes: one bank's experts (a call may route them all, and none of them
    // may be evicted for another), the records that may be in transit, the spare slots and one to evict.
    [[nodiscard]] static std::uint32_t min_partial_slots(std::uint32_t experts, std::uint32_t moves_per_call, std::uint32_t spare_slots) noexcept;
    // The inclusive placement (resident_experts.h): the most records that may lack a home in RAM and stay in frames: half
    // of the frames, which keeps room for the records that come and go, and never so many that a block's experts do not fit.
    [[nodiscard]] static constexpr std::uint32_t max_homeless(std::uint32_t frames, std::uint32_t experts) noexcept {
        if (frames <= experts) { return 0; }
        return frames / 2 < frames - experts ? frames / 2 : frames - experts;
    }
    // Whether some records stay in the file (fewer slots than slots_needed).
    [[nodiscard]] bool partial() const noexcept { return partial_; }

    // Where `key` is now (the address its table entry names).
    [[nodiscard]] bool in_frame(std::uint32_t key) const noexcept { return frame_of_[key] >= 0; }
    [[nodiscard]] bool in_slot(std::uint32_t key) const noexcept { return slot_of_[key] >= 0; }
    [[nodiscard]] bool absent(std::uint32_t key) const noexcept { return frame_of_[key] < 0 && slot_of_[key] < 0; }
    [[nodiscard]] std::uint32_t frame(std::uint32_t key) const noexcept { return static_cast<std::uint32_t>(frame_of_[key]); }
    [[nodiscard]] std::uint32_t slot(std::uint32_t key) const noexcept { return static_cast<std::uint32_t>(slot_of_[key]); }
    [[nodiscard]] bool moving(std::uint32_t key) const noexcept { return moving_[key] != 0; }
    [[nodiscard]] bool wanted(std::uint32_t key) const noexcept { return policy_.resident(key); }
    [[nodiscard]] std::uint32_t free_frames() const noexcept { return static_cast<std::uint32_t>(free_frames_.size()); }
    [[nodiscard]] std::uint32_t free_slots() const noexcept { return static_cast<std::uint32_t>(free_slots_.size()); }

    // One forward call's routes: `ids` holds bank b's routed ids at ids[b * stride .. b * stride + count) (entries
    // outside [0, experts) are ignored). Steps the policy once per bank.
    void observe(std::span<const std::int32_t> ids, std::size_t stride, std::size_t count);
    // Starts moves (appended to `out`): up to moves_per_call promotions of wanted records in slots into free frames,
    // and as many demotions of unwanted records in frames into free slots. The records are then in transit.
    void plan(std::vector<Move>& out);
    // A planned move's copy has completed: the record is in its new place and its old place is free.
    void complete(const Move& move);
    // A slot a completed promotion freed is free for the moves at once (their copies follow every earlier call), but a
    // fault writes it from the host while calls run: only once every call that could read it has finished does the
    // owner settle() it, naming the release (release_serial() when complete() freed it): a slot taken and freed again
    // since is left for its newer release's notice.
    void settle(std::uint32_t slot, std::uint32_t release);
    [[nodiscard]] std::uint32_t release_serial(std::uint32_t slot) const noexcept { return released_[slot]; }
    // Slots no fault may take while the moves hold them (in transit, or freed and not settled); a partial placement
    // keeps them within spare_slots + kHeldMoves * moves_per_call.
    [[nodiscard]] std::uint32_t held_slots() const noexcept { return promoting_ + demoting_ + unsettled_; }
    [[nodiscard]] const ExpertPlacementOptions& options() const noexcept { return options_; }
    // An absent record routed by bank `bank`'s call (`routed`: that call's experts, one bit each, experts / 64 words
    // rounded up): takes the slot of the least recently used record in a slot that is not in transit and not one of
    // `routed` (a clock over the slots: a record observed or faulted since the hand last passed gets another round),
    // and sends that record to the file. Throws std::logic_error for a record that is not absent, std::runtime_error
    // when every slot is in transit or routed (min_partial_slots prevents it).
    [[nodiscard]] Fault fault(std::uint32_t key, std::span<const std::uint64_t> routed);

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] const qwen4_exp::expert_cache::LfruPolicy& policy() const noexcept { return policy_; }

private:
    void recheck(std::uint32_t key);

    std::uint32_t banks_ = 0, experts_ = 0, frames_ = 0, slots_ = 0;
    bool partial_ = false;
    ExpertPlacementOptions options_;
    qwen4_exp::expert_cache::LfruPolicy policy_;
    qwen4_exp::expert_cache::LfruPolicy::Step step_;
    std::vector<std::int32_t> frame_of_, slot_of_; // per key: -1 when not there
    std::vector<std::int32_t> slot_key_;           // per slot: its record, -1 when free
    std::vector<std::uint8_t> referenced_;         // per slot: observed or faulted since the clock hand passed
    std::uint32_t hand_ = 0;
    std::vector<std::uint8_t> moving_;
    // Promotions (each holding its source slot) and demotions (each holding its destination) planned, not completed;
    // free slots that calls before their release may still read (see settle()).
    std::uint32_t promoting_ = 0, demoting_ = 0, unsettled_ = 0;
    std::vector<std::uint8_t> settled_;   // per free slot: no call can read it any more (a fault may take it)
    std::vector<std::uint32_t> released_; // per slot: promotions that have freed it
    std::vector<std::uint32_t> free_frames_, free_slots_;
    std::deque<std::uint32_t> want_frame_, want_slot_; // candidates for promotion and demotion, re-checked when planned
    std::vector<std::uint8_t> seen_;
    std::vector<std::uint32_t> group_;
    Stats stats_;
};

} // namespace ninfer::models::nemochonk
