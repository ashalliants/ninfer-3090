// Adapted from Infernix a3edb450 tests/models/qwen4_exp/test_expert_cache.cpp (Apache-2.0).
// Modified for NInfer-3090: its LFRU cases on their own, with those of distinct_expert_keys.

// The expert LFRU policy (core/expert_lfru.h): its decisions equal tools/expert_cache_replay step for
// step, budgeted and gated admission, the choice of refill keys, and the grouping of routed ids.

#include "core/expert_lfru.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

void test_lfru_conformance() {
    const std::string path = std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/expert_cache/lfru_conformance.txt";
    std::ifstream in(path);
    if (!in) {
        check(false, "conformance fixture readable");
        return;
    }
    std::string line;
    std::getline(in, line);
    unsigned keys = 0, capacity = 0;
    long hits = 0, misses = 0;
    std::sscanf(line.c_str(), "# keys %u capacity %u hits %ld misses %ld", &keys, &capacity, &hits, &misses);
    LfruPolicy policy(keys, capacity);
    LfruPolicy::Step step;
    long got_hits = 0, got_misses = 0, groups = 0, mismatches = 0;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string token;
        s >> token; // "G"
        std::vector<std::uint32_t> group, victims;
        bool after_bar = false;
        while (s >> token) {
            if (token == "|") {
                after_bar = true;
                continue;
            }
            (after_bar ? victims : group).push_back(static_cast<std::uint32_t>(std::stoul(token)));
        }
        policy.step(group, step);
        got_hits += static_cast<long>(step.hits.size());
        got_misses += static_cast<long>(step.misses.size());
        if (step.victims != victims) { ++mismatches; }
        ++groups;
    }
    std::printf("LFRU conformance: %ld groups, %ld mismatching steps\n", groups, mismatches);
    check(groups > 1000 && mismatches == 0, "LFRU victims equal the replay tool's, step for step");
    check(got_hits == hits && got_misses == misses, "LFRU hit and miss totals equal the replay tool's");
}

void test_budgeted_admission() {
    std::mt19937 rng(4);
    LfruPolicy policy(1024, 100);
    LfruPolicy::Step step;
    for (int i = 0; i < 5000; ++i) {
        std::set<std::uint32_t> g;
        while (g.size() < 10) { g.insert(static_cast<std::uint32_t>(rng() % (i % 500 < 250 ? 300 : 1024))); }
        const std::vector<std::uint32_t> group(g.begin(), g.end());
        const std::size_t budget = i % 3;
        policy.step(group, step, budget);
        check(step.admitted.size() <= std::max<std::size_t>(budget, 0) || budget >= step.misses.size(), "budget respected");
        check(policy.resident_count() <= policy.capacity(), "capacity respected");
        for (std::uint32_t v : step.victims) { check(!g.count(v), "current group never evicted"); }
        // With one admission, the victim is the lowest (score, key) resident outside the group, as
        // a full sort of the residents would order them (scores of other keys are unchanged by
        // the eviction).
        if (budget == 1 && step.victims.size() == 1) {
            const std::uint32_t v = step.victims[0];
            for (std::uint32_t r : policy.residents()) {
                if (g.count(r) || std::find(step.admitted.begin(), step.admitted.end(), r) != step.admitted.end()) {
                    continue;
                }
                const double sr = policy.score(r), sv = policy.score(v);
                check(sr > sv || (sr == sv && r > v), "the single victim is the lowest (score, key) resident");
            }
        }
        if (g_failures) { return; }
    }
    // The cost of one budgeted step at production size (9,000 residents of 24,576 keys), reported
    // for comparison; no bound is asserted.
    LfruPolicy big(24576, 9000);
    std::mt19937 rng2(5);
    for (int i = 0; i < 9000 / 8 + 200; ++i) {
        std::set<std::uint32_t> g;
        while (g.size() < 8) { g.insert(static_cast<std::uint32_t>(rng2() % 24576)); }
        big.step(std::vector<std::uint32_t>(g.begin(), g.end()), step);
    }
    const auto start = std::chrono::steady_clock::now();
    constexpr int kSteps = 2000;
    for (int i = 0; i < kSteps; ++i) {
        std::set<std::uint32_t> g;
        while (g.size() < 8) { g.insert(static_cast<std::uint32_t>(rng2() % 24576)); }
        big.step(std::vector<std::uint32_t>(g.begin(), g.end()), step, 1);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    // The previous selection (a (score, key) pair per resident, partially sorted) on the same
    // residents, for the comparison; it must name the same key as a scan.
    std::vector<std::pair<double, std::uint32_t>> pairs;
    std::uint32_t named = 0;
    const auto start_sort = std::chrono::steady_clock::now();
    for (int i = 0; i < kSteps; ++i) {
        pairs.clear();
        for (std::uint32_t k : big.residents()) { pairs.emplace_back(big.score(k), k); }
        std::partial_sort(pairs.begin(), pairs.begin() + 1, pairs.end());
        named = pairs[0].second;
    }
    const double us_sort = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start_sort).count();
    std::uint32_t scanned = big.residents()[0];
    for (std::uint32_t k : big.residents()) {
        const double s = big.score(k), b = big.score(scanned);
        if (s < b || (s == b && k < scanned)) { scanned = k; }
    }
    check(named == scanned, "a scan names the partial sort's first resident");
    std::printf("budgeted LFRU step at 9,000 residents: %.2f us; one sort-based victim selection: %.2f us\n",
                us / kSteps, us_sort / kSteps);
}

// The admission filter and the eviction gate of a step (design §19.3.7).
void test_gates() {
    LfruPolicy policy(16, 2);
    LfruPolicy::Step step;
    const LfruPolicy::Admissible only_even = [](std::uint32_t key) { return key % 2 == 0; };
    const std::uint32_t first[] = {0, 1, 2};
    policy.step(first, step, static_cast<std::size_t>(-1), &only_even);
    check(policy.resident(0) && policy.resident(2) && !policy.resident(1) && step.misses.size() == 3,
          "a key without a host copy counts as used but is not admitted");
    // A hotter key would replace the coldest resident, but the gate refuses that victim.
    for (int i = 0; i < 5; ++i) {
        const std::uint32_t hot[] = {4};
        const LfruPolicy::Admissible refuse = [](std::uint32_t) { return false; };
        policy.step(hot, step, static_cast<std::size_t>(-1), nullptr, &refuse);
        check(step.victims.empty() && !policy.resident(4), "a refused victim stops the admission");
    }
    const std::uint32_t hot[] = {4};
    const LfruPolicy::Admissible allow = [](std::uint32_t) { return true; };
    policy.step(hot, step, static_cast<std::size_t>(-1), nullptr, &allow);
    check(policy.resident(4) && step.victims.size() == 1, "an allowed victim makes room");
}

void test_select_refill_keys() {
    // 8 keys; 1 and 6 resident; key 3 used 5 times, key 4 used once, the rest never.
    LfruPolicy policy(8, 4);
    const std::vector<std::uint32_t> resident{1, 6};
    const std::vector<std::uint32_t> counts{0, 1, 0, 5, 1, 0, 1, 0};
    policy.seed(resident, counts);
    const auto none = std::span<const std::uint32_t>{};
    const auto has_dup = [](const std::vector<std::uint32_t>& v) { return std::set<std::uint32_t>(v.begin(), v.end()).size() != v.size(); };

    // Fresh start: nothing used, nothing resident; unused keys fill in key order.
    LfruPolicy fresh(8, 8);
    check(select_refill_keys(fresh, 3, none, true) == std::vector<std::uint32_t>({0, 1, 2}), "fresh start fills by key order");
    check(select_refill_keys(fresh, 3, none, false).empty(), "fresh start without unused_too stays empty");
    check(select_refill_keys(fresh, 20, none, true).size() == 8, "room above the key count fills each key once");
    check(select_refill_keys(fresh, 0, none, true).empty(), "no room selects nothing");

    // Mixed: used keys first by score (3 then 4), residents never chosen, then unused by key.
    const auto mixed = select_refill_keys(policy, 5, none, true);
    check(mixed == std::vector<std::uint32_t>({3, 4, 0, 2, 5}), "used by score, then unused in key order");
    check(!has_dup(mixed), "mixed selection has no duplicates");
    check(select_refill_keys(policy, 5, none, false) == std::vector<std::uint32_t>({3, 4}), "used only without unused_too");

    // Limited room keeps LFRU order for used keys.
    check(select_refill_keys(policy, 1, none, true) == std::vector<std::uint32_t>({3}), "limited room takes the best used key");

    // `first` leads, is deduplicated, and skips residents and out-of-range keys.
    const std::vector<std::uint32_t> first{7, 7, 1, 99, 2};
    const auto led = select_refill_keys(policy, 5, first, true);
    check(!has_dup(led), "first with duplicates yields no duplicates");
    check(led.size() == 5 && (led[0] == 2 || led[0] == 7) && (led[1] == 2 || led[1] == 7), "first keys lead");
    check(std::find(led.begin(), led.end(), 1) == led.end() && std::find(led.begin(), led.end(), 6) == led.end(), "residents are never chosen");
    // `first` that does not fit in the room is not lost to the later passes as a duplicate.
    const auto tight = select_refill_keys(policy, 1, first, true);
    check(tight.size() == 1 && (tight[0] == 2 || tight[0] == 7), "tight room takes first before used keys");
}

void test_distinct_expert_keys() {
    using Keys = std::vector<std::uint32_t>;
    std::vector<std::uint8_t> seen(8, 0);
    Keys keys{123}; // cleared by the call
    const std::vector<std::int32_t> ids{5, 2, -1, 5, 7, 8, 0, 2, 2147483647};
    distinct_expert_keys(ids, 0, 8, seen, keys);
    check(keys == Keys({5, 2, 7, 0}), "distinct ids in order of first occurrence, without the ones out of range");
    distinct_expert_keys(ids, 3, 8, seen, keys);
    check(keys == Keys({29, 26, 31, 24}), "the next layer finds the scratch clean and offsets its keys");
    check(seen == std::vector<std::uint8_t>(8, 0), "the scratch is left zeroed");
    distinct_expert_keys({}, 3, 8, seen, keys);
    check(keys.empty(), "no ids, no keys");
}

} // namespace

int main() {
    test_lfru_conformance();
    test_budgeted_admission();
    test_gates();
    test_select_refill_keys();
    test_distinct_expert_keys();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all expert LFRU checks passed\n");
    return 0;
}
