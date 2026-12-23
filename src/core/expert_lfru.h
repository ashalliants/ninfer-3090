#pragma once

// Adapted from Infernix a3edb450 src/models/qwen4_exp/program/expert_cache/expert_cache.h (Apache-2.0).
// Modified for NInfer-3090: moved to core, since every offloaded MoE can use it; distinct_expert_keys.

// Which routed experts of an offloaded MoE a cache keeps: the LFRU policy, the keys that refill free
// places, and the grouping of a routed layer call into distinct keys (key = layer * experts + expert).
// Pure host logic with no CUDA dependency.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer {

// Zhang (arXiv 2608.07911): score = f / (now - last + 1) with f a global use count that is never
// reset on eviction; the clock advances once per routed layer call. Victims are the lowest
// (score, key) residents outside the current group, scores compared as IEEE binary64, which is
// what tools/expert_cache_replay's LFRU does, decision for decision.
class LfruPolicy {
public:
    // Which missing keys may be admitted (the SSD tier: only keys with a host copy can be loaded).
    // Every routed key counts as used either way.
    using Admissible = std::function<bool(std::uint32_t)>;

    // halving_period > 0 halves every count each that many ticks (design §9.3, untested default).
    LfruPolicy(std::uint32_t num_keys, std::uint32_t capacity, std::uint32_t halving_period = 0);

    struct Step {
        std::vector<std::uint32_t> hits;
        std::vector<std::uint32_t> misses;   // every routed key that was not resident
        std::vector<std::uint32_t> admitted; // misses made resident by this step
        std::vector<std::uint32_t> victims;  // residents evicted to make room
    };

    // One routed layer call: `group` holds its distinct keys (the union over the round's columns).
    // `admission_budget` limits how many misses become resident (the DRAM/PCIe token bucket);
    // the highest-score misses are admitted first, and only if they outrank the victim they
    // replace. An unlimited budget reproduces the replay tool's on-demand LFRU exactly. With
    // `admissible`, misses it rejects stay non-resident (out.misses still lists them). With
    // `evictable` (an eviction gate: the SSD tier's, or partial RAM residency's write-back slots)
    // admission is always the budgeted one-victim loop, whose victim is the lowest (score, key)
    // resident outside the group that the gate approves: residents it refuses are skipped for the
    // rest of the step, and admission stops when no approved resident scores below the newcomer.
    // The candidates are min-heaps built once per step (scores do not change within it). With gate
    // classes (set_gate_classes) a refusal refuses the refused key's whole class for the step: its
    // heap is no longer consulted and its keys are skipped without a gate call, so a step costs
    // O(residents) plus O(classes) per victim and at most one gate call per victim and per class.
    void step(std::span<const std::uint32_t> group, Step& out,
              std::size_t admission_budget = static_cast<std::size_t>(-1), const Admissible* admissible = nullptr,
              const Admissible* evictable = nullptr);

    // Gate classes: `classify` maps a key to a class below `count` such that the eviction gate refuses
    // either every key of a class or none of them for the rest of a step (partial RAM residency: a
    // layer's experts held only in VRAM, whose layer has no slot to give, versus the rest). A key's
    // class may change within the step; the gate is asked with its class at that moment.
    using Classifier = std::function<std::uint32_t(std::uint32_t)>;
    void set_gate_classes(Classifier classify, std::uint32_t count);

    // Promote a non-resident key (for example a staged prefetch whose frame changes role).
    // Returns the victim, or nothing when the pool still has room.
    std::optional<std::uint32_t> promote(std::uint32_t key, std::span<const std::uint32_t> protect);

    [[nodiscard]] bool resident(std::uint32_t key) const { return slot_[key] != kNone; }
    [[nodiscard]] std::size_t resident_count() const { return residents_.size(); }
    [[nodiscard]] std::uint32_t capacity() const { return capacity_; }
    [[nodiscard]] std::uint64_t now() const { return now_; }
    [[nodiscard]] double score(std::uint32_t key) const;
    [[nodiscard]] std::uint32_t count(std::uint32_t key) const { return count_[key]; }
    [[nodiscard]] std::uint32_t num_keys() const { return static_cast<std::uint32_t>(count_.size()); }
    [[nodiscard]] std::span<const std::uint32_t> residents() const { return residents_; }

    // Seeds residency and counts, for example from a saved state or a shipped profile.
    void seed(std::span<const std::uint32_t> resident_keys, std::span<const std::uint32_t> counts);

    // Changes the capacity (the frame pool grew or shrank). Shrinking evicts the lowest-score
    // residents, wherever their frames are, into `victims`; uses keep their counts.
    void set_capacity(std::uint32_t capacity, std::vector<std::uint32_t>& victims);
    // Makes a resident key non-resident (its frame is lent); its count is kept.
    void evict(std::uint32_t key);

    // Work counters of the gated victim search (tests bound them): candidate heaps built, gate calls.
    [[nodiscard]] std::uint64_t gate_heaps() const noexcept { return gate_heaps_; }
    [[nodiscard]] std::uint64_t gate_calls() const noexcept { return gate_calls_; }

private:
    static constexpr std::uint32_t kNone = 0xFFFFFFFFU;
    void insert(std::uint32_t key);
    void erase(std::uint32_t key);
    void select_victims(std::size_t need, std::span<const std::uint32_t> protect,
                        std::vector<std::uint32_t>& out);
    // The lowest (score, key) resident outside `protect` that `gate` approves and that `newcomer`
    // outranks, from the step's candidate heap (built on first use); refused ones leave the heap.
    std::optional<std::uint32_t> evictable_victim(std::span<const std::uint32_t> protect, std::uint32_t newcomer,
                                                  const Admissible& gate);

    std::uint32_t capacity_;
    std::uint32_t halving_period_;
    std::uint64_t now_ = 0;
    std::vector<std::uint32_t> count_;
    std::vector<std::uint64_t> last_;
    std::vector<std::uint32_t> slot_;      // index into residents_, or kNone
    std::vector<std::uint32_t> residents_; // dense list of resident keys
    // count_ and last_ of residents_[i] at i, as doubles, so a victim search is one contiguous
    // floating-point loop. Both are integers below 2^53, so they and now_ - last_ + 1 are exact in
    // binary64 and every score equals score()'s.
    std::vector<double> resident_count_;
    std::vector<double> resident_last_;
    std::vector<std::uint8_t> mark_;       // scratch: keys of the current group
    std::vector<std::pair<double, std::uint32_t>> scratch_;
    std::vector<double> scores_;           // scratch: residents' scores, in residents_ order
    std::vector<std::uint32_t> candidates_;
    std::vector<std::uint32_t> ranked_; // scratch: budgeted admission's candidates, best first
    std::vector<std::uint32_t> victim_; // scratch: one victim at a time
    std::vector<std::vector<std::pair<double, std::uint32_t>>> gate_heaps_by_class_; // min-heaps
    std::vector<std::uint8_t> class_refused_;
    Classifier classify_;
    std::uint32_t classes_   = 1;
    bool gate_heap_built_    = false;
    std::uint64_t gate_heaps_ = 0, gate_calls_ = 0;
};

// Which experts to load into `room` free frames: `first` that is not resident, then the best other
// used experts that are not resident, each group by LFRU score best first (ties to the lower key);
// with `unused_too`, then experts no use has scored yet, in key order. Never repeats a key or
// names a resident one. With `eligible`, only keys it accepts are chosen (partial RAM residency: an
// expert whose only copy is on the card has no RAM home to load from).
std::vector<std::uint32_t> select_refill_keys(const LfruPolicy& policy, std::size_t room,
                                              std::span<const std::uint32_t> first, bool unused_too,
                                              const std::function<bool(std::uint32_t)>& eligible = {});

// Fills `out` with the distinct keys of one layer's routed `ids`, in order of first occurrence: a cache
// admits in that order, so it decides which frame each expert gets. Ids outside [0, experts) are padding
// and skipped. `seen` is scratch of `experts` zeros, left zeroed.
void distinct_expert_keys(std::span<const std::int32_t> ids, std::uint32_t layer, std::uint32_t experts,
                          std::span<std::uint8_t> seen, std::vector<std::uint32_t>& out);

} // namespace ninfer
