// Adapted from Infernix a3edb450 src/models/qwen4_exp/program/expert_cache/expert_cache.cpp (Apache-2.0).
// Modified for NInfer-3090: see expert_lfru.h.

#include "core/expert_lfru.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer {

LfruPolicy::LfruPolicy(std::uint32_t num_keys, std::uint32_t capacity, std::uint32_t halving_period)
    : capacity_(capacity), halving_period_(halving_period), count_(num_keys, 0), last_(num_keys, 0),
      slot_(num_keys, kNone), mark_(num_keys, 0) {
    residents_.reserve(capacity);
    resident_count_.reserve(capacity);
    resident_last_.reserve(capacity);
}

double LfruPolicy::score(std::uint32_t key) const {
    return static_cast<double>(count_[key]) / static_cast<double>(now_ - last_[key] + 1);
}

void LfruPolicy::insert(std::uint32_t key) {
    slot_[key] = static_cast<std::uint32_t>(residents_.size());
    residents_.push_back(key);
    resident_count_.push_back(static_cast<double>(count_[key]));
    resident_last_.push_back(static_cast<double>(last_[key]));
}

void LfruPolicy::erase(std::uint32_t key) {
    const std::uint32_t at   = slot_[key];
    const std::uint32_t tail = residents_.back();
    residents_[at]           = tail;
    resident_count_[at]      = resident_count_.back();
    resident_last_[at]       = resident_last_.back();
    slot_[tail]              = at;
    residents_.pop_back();
    resident_count_.pop_back();
    resident_last_.pop_back();
    slot_[key] = kNone;
}

void LfruPolicy::select_victims(std::size_t need, std::span<const std::uint32_t> protect,
                                std::vector<std::uint32_t>& out) {
    // Every resident's score, computed exactly as score() does, from the arrays parallel to
    // residents_ (contiguous loads; the loop vectorizes). Protected residents score +infinity and
    // are skipped below.
    const std::size_t n = residents_.size();
    scores_.resize(n);
    const double* counts = resident_count_.data();
    const double* lasts  = resident_last_.data();
    double* scores       = scores_.data();
    const double next    = static_cast<double>(now_) + 1.0;
    for (std::size_t i = 0; i < n; ++i) { scores[i] = counts[i] / (next - lasts[i]); }
    constexpr double kProtected = std::numeric_limits<double>::infinity();
    std::size_t protected_residents = 0;
    for (std::uint32_t k : protect) {
        if (slot_[k] != kNone && scores[slot_[k]] != kProtected) {
            scores[slot_[k]] = kProtected;
            ++protected_residents;
        }
    }
    need = std::min(need, n - protected_residents);
    if (need == 0) { return; }
    if (need == 1) {
        // The lowest (score, key) outside `protect`, as the partial sort below would order them: the
        // minimum score, then the lowest key holding it (finite scores never equal +infinity).
        double best = kProtected;
        for (std::size_t i = 0; i < n; ++i) { best = std::min(best, scores[i]); }
        std::uint32_t victim = kNone;
        for (std::size_t i = 0; i < n; ++i) {
            if (scores[i] == best && residents_[i] < victim) { victim = residents_[i]; }
        }
        out.push_back(victim);
        return;
    }
    scratch_.clear();
    for (std::size_t i = 0; i < n; ++i) {
        if (scores[i] != kProtected) { scratch_.emplace_back(scores[i], residents_[i]); }
    }
    std::partial_sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(need), scratch_.end());
    for (std::size_t i = 0; i < need; ++i) { out.push_back(scratch_[i].second); }
}

void LfruPolicy::step(std::span<const std::uint32_t> group, Step& out, std::size_t admission_budget,
                      const Admissible* admissible, const Admissible* evictable) {
    out.hits.clear();
    out.misses.clear();
    out.admitted.clear();
    out.victims.clear();
    gate_heap_built_ = false;
    ++now_;
    if (halving_period_ != 0 && now_ % halving_period_ == 0) {
        for (auto& c : count_) { c /= 2; }
        for (std::size_t i = 0; i < residents_.size(); ++i) { resident_count_[i] = static_cast<double>(count_[residents_[i]]); }
    }
    for (std::uint32_t k : group) {
        ++count_[k];
        last_[k] = now_;
        if (resident(k)) {
            resident_count_[slot_[k]] = static_cast<double>(count_[k]);
            resident_last_[slot_[k]]  = static_cast<double>(now_);
            out.hits.push_back(k);
        } else {
            out.misses.push_back(k);
        }
    }
    if (out.misses.empty()) { return; }
    // The misses that may become resident.
    const std::vector<std::uint32_t>* misses = &out.misses;
    if (admissible != nullptr) {
        candidates_.clear();
        for (std::uint32_t k : out.misses) {
            if ((*admissible)(k)) { candidates_.push_back(k); }
        }
        if (candidates_.empty()) { return; }
        misses = &candidates_;
    }
    if (admission_budget >= misses->size() && evictable == nullptr) {
        const std::size_t total = residents_.size() + misses->size();
        if (total > capacity_) { select_victims(total - capacity_, group, out.victims); }
        for (std::uint32_t v : out.victims) { erase(v); }
        for (std::uint32_t k : *misses) {
            if (residents_.size() < capacity_) {
                insert(k);
                out.admitted.push_back(k);
            }
        }
        return;
    }
    // Budgeted admission: best candidates first, each only if it outranks the victim it replaces.
    ranked_.assign(misses->begin(), misses->end());
    std::sort(ranked_.begin(), ranked_.end(), [this](std::uint32_t a, std::uint32_t b) {
        const double sa = score(a), sb = score(b);
        return sa != sb ? sa > sb : a < b;
    });
    for (std::uint32_t k : ranked_) {
        if (out.admitted.size() >= admission_budget) { break; }
        if (residents_.size() >= capacity_) {
            std::uint32_t victim = kNone;
            if (evictable != nullptr) {
                const auto chosen = evictable_victim(group, k, *evictable);
                if (!chosen) { break; } // no approved resident ranks below the newcomer
                victim = *chosen;
            } else {
                victim_.clear();
                select_victims(1, group, victim_);
                if (victim_.empty() || !(score(k) > score(victim_[0]))) { break; }
                victim = victim_[0];
            }
            erase(victim);
            out.victims.push_back(victim);
        }
        insert(k);
        out.admitted.push_back(k);
    }
    gate_heap_built_ = false;
}

void LfruPolicy::set_gate_classes(Classifier classify, std::uint32_t count) {
    if (count == 0) { throw std::invalid_argument("LFRU: no gate classes"); }
    classify_        = std::move(classify);
    classes_         = classify_ ? count : 1;
    gate_heap_built_ = false;
}

std::optional<std::uint32_t> LfruPolicy::evictable_victim(std::span<const std::uint32_t> protect, std::uint32_t newcomer,
                                                          const Admissible& gate) {
    using Candidate = std::pair<double, std::uint32_t>;
    const auto by_class = [&](std::uint32_t key) {
        if (!classify_) { return 0U; }
        const std::uint32_t c = classify_(key);
        if (c >= classes_) { throw std::logic_error("LFRU: a gate class out of range"); }
        return c;
    };
    if (!gate_heap_built_) {
        // Every resident outside `protect` with score()'s value; the step's only score changes are
        // the group's, which is protected, so one set of heaps serves the whole step.
        mark_.resize(count_.size(), 0);
        for (std::uint32_t k : protect) { mark_[k] = 1; }
        gate_heaps_by_class_.resize(classes_);
        for (auto& heap : gate_heaps_by_class_) { heap.clear(); }
        class_refused_.assign(classes_, 0);
        const double next = static_cast<double>(now_) + 1.0;
        for (std::size_t i = 0; i < residents_.size(); ++i) {
            const std::uint32_t key = residents_[i];
            if (mark_[key]) { continue; }
            gate_heaps_by_class_[by_class(key)].emplace_back(resident_count_[i] / (next - resident_last_[i]), key);
        }
        for (std::uint32_t k : protect) { mark_[k] = 0; }
        for (auto& heap : gate_heaps_by_class_) { std::make_heap(heap.begin(), heap.end(), std::greater<Candidate>()); }
        gate_heap_built_ = true;
        ++gate_heaps_;
    }
    const double bar = score(newcomer);
    for (;;) {
        // The lowest (score, key) top of the classes not refused (tops evicted this step dropped).
        std::vector<Candidate>* best = nullptr;
        for (std::uint32_t c = 0; c < classes_; ++c) {
            auto& heap = gate_heaps_by_class_[c];
            if (class_refused_[c]) { continue; }
            while (!heap.empty() && !resident(heap.front().second)) {
                std::pop_heap(heap.begin(), heap.end(), std::greater<Candidate>());
                heap.pop_back();
            }
            if (!heap.empty() && (best == nullptr || heap.front() < best->front())) { best = &heap; }
        }
        if (best == nullptr || !(bar > best->front().first)) { return std::nullopt; }
        const std::uint32_t key = best->front().second;
        std::pop_heap(best->begin(), best->end(), std::greater<Candidate>());
        best->pop_back();
        const std::uint32_t now_class = by_class(key); // it may have changed (a reclaimed copy)
        if (class_refused_[now_class]) { continue; }
        ++gate_calls_;
        if (gate(key)) { return key; }
        // Refused: with classes its whole class is refused for the step; without, only this key.
        if (classify_) { class_refused_[now_class] = 1; }
    }
}

std::optional<std::uint32_t> LfruPolicy::promote(std::uint32_t key, std::span<const std::uint32_t> protect) {
    if (resident(key)) { return std::nullopt; }
    std::optional<std::uint32_t> victim;
    if (residents_.size() >= capacity_) {
        victim_.clear();
        select_victims(1, protect, victim_);
        if (victim_.empty()) { throw std::logic_error("LFRU: every resident is protected"); }
        erase(victim_[0]);
        victim = victim_[0];
    }
    insert(key);
    return victim;
}

void LfruPolicy::seed(std::span<const std::uint32_t> resident_keys, std::span<const std::uint32_t> counts) {
    if (!counts.empty()) {
        if (counts.size() != count_.size()) { throw std::invalid_argument("LFRU seed: count size mismatch"); }
        std::copy(counts.begin(), counts.end(), count_.begin());
        for (std::size_t i = 0; i < residents_.size(); ++i) { resident_count_[i] = static_cast<double>(count_[residents_[i]]); }
    }
    for (std::uint32_t k : resident_keys) {
        if (!resident(k) && residents_.size() < capacity_) { insert(k); }
    }
}

void LfruPolicy::evict(std::uint32_t key) {
    if (resident(key)) { erase(key); }
}

void LfruPolicy::set_capacity(std::uint32_t capacity, std::vector<std::uint32_t>& victims) {
    if (residents_.size() > capacity) {
        const std::size_t first = victims.size();
        select_victims(residents_.size() - capacity, {}, victims);
        for (std::size_t i = first; i < victims.size(); ++i) { erase(victims[i]); }
    }
    capacity_ = capacity;
}

std::vector<std::uint32_t> select_refill_keys(const LfruPolicy& policy, std::size_t room,
                                              std::span<const std::uint32_t> first, bool unused_too,
                                              const std::function<bool(std::uint32_t)>& eligible) {
    const auto ok = [&](std::uint32_t key) { return !eligible || eligible(key); };
    const auto order = [&](std::vector<std::pair<double, std::uint32_t>>& ranked, std::size_t take) {
        std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(take), ranked.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    };
    std::vector<std::uint32_t> keys;
    std::vector<std::pair<double, std::uint32_t>> ranked;
    std::vector<std::uint8_t> chosen(policy.num_keys(), 0);
    for (const std::uint32_t key : first) {
        if (key < policy.num_keys() && !policy.resident(key) && !chosen[key] && ok(key)) {
            chosen[key] = 1;
            ranked.emplace_back(policy.score(key), key);
        }
    }
    std::size_t take = std::min(room, ranked.size());
    order(ranked, take);
    for (std::size_t i = 0; i < take; ++i) { keys.push_back(ranked[i].second); }
    room -= take;
    // Keys of `first` that did not fit stay unchosen for the passes below.
    std::fill(chosen.begin(), chosen.end(), std::uint8_t{0});
    for (const std::uint32_t key : keys) { chosen[key] = 1; }
    if (room != 0) {
        ranked.clear();
        for (std::uint32_t key = 0; key < policy.num_keys(); ++key) {
            if (!chosen[key] && !policy.resident(key) && policy.count(key) > 0 && ok(key)) {
                ranked.emplace_back(policy.score(key), key);
            }
        }
        take = std::min(room, ranked.size());
        order(ranked, take);
        for (std::size_t i = 0; i < take; ++i) {
            keys.push_back(ranked[i].second);
            chosen[ranked[i].second] = 1;
        }
        room -= take;
        for (std::uint32_t key = 0; unused_too && room != 0 && key < policy.num_keys(); ++key) {
            if (!chosen[key] && !policy.resident(key) && ok(key)) {
                keys.push_back(key);
                --room;
            }
        }
    }
    return keys;
}

void distinct_expert_keys(std::span<const std::int32_t> ids, std::uint32_t layer, std::uint32_t experts,
                          std::span<std::uint8_t> seen, std::vector<std::uint32_t>& out) {
    out.clear();
    for (const std::int32_t id : ids) {
        const auto expert = static_cast<std::uint32_t>(id); // a negative id lands past `experts`
        if (expert >= experts || seen[expert] != 0) { continue; }
        seen[expert] = 1;
        out.push_back(layer * experts + expert);
    }
    for (const std::uint32_t key : out) { seen[key - layer * experts] = 0; }
}

} // namespace ninfer
