#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk MTP).
//
// When a decode round should draft. A speculative round costs more than a plain one, and what it buys depends on
// the content: NemoChonk's verify columns route their own experts, and on the RTX 3090 most of those are read from
// pinned RAM over PCIe, so on broad content three columns cost more than twice one (2026-12-22: 65 ms a round for
// 1.7 tokens against 27 ms for one), while on concentrated content they cost little more and nearly every draft is
// accepted (2.8 tokens in 35 ms against one in 19 ms). Neither the cost nor the acceptance is known in advance, so
// the policy measures both: for each row count it keeps a moving average of each kind of round's time and tokens,
// runs the kind that gives more tokens per millisecond, and every `explore_every` rounds runs the other kind once
// so its estimate follows the content; an exploring round clearly faster than the chosen kind's estimate (by
// `explore_again`: single rounds vary by a third either way) is followed at once by another, so a change of content
// switches within a few rounds. The first round of each kind and row count is not
// counted (a CUDA graph capture or a first touch of the experts). Each kind is tried before the comparison starts,
// drafting first.

#include <array>
#include <cstdint>

#include "ninfer/types.h"

namespace ninfer::models::dsv4 {

class DraftPolicy {
public:
    struct Options {
        std::uint32_t explore_every = 32;   // rounds of the chosen kind between two of the other
        double explore_again        = 1.15; // an exploring round this much faster than the chosen kind explores again
        double weight               = 0.2;  // the moving averages' weight of the newest round
    };

    DraftPolicy() = default;
    explicit DraftPolicy(Options options) : options_(options) {}

    // Whether the next round of `rows` rows (1 .. kMaximumConcurrency) drafts.
    [[nodiscard]] bool draft(std::size_t rows) {
        Pair& p = pairs_[rows];
        if (p.speculative.counted == 0) { return true; }
        if (p.plain.counted == 0) { return false; }
        const bool better = p.speculative.rate() > p.plain.rate();
        if (++p.since_explore >= options_.explore_every) {
            p.since_explore = 0;
            return !better;
        }
        return better;
    }

    // A round of `rows` rows that drafted (or not) took `ms` and licensed `tokens` tokens in all.
    void observe(std::size_t rows, bool drafted, double ms, double tokens) {
        Pair& p          = pairs_[rows];
        Estimate& e      = drafted ? p.speculative : p.plain;
        const Estimate& other = drafted ? p.plain : p.speculative;
        // An exploring round (the kind the estimates do not favour) that beats the favoured kind: explore again next.
        if (e.counted != 0 && other.counted != 0 && e.rate() < other.rate() && ms > 0.0 &&
            tokens / ms > options_.explore_again * other.rate()) {
            p.since_explore = options_.explore_every;
        }
        if (!e.warm) {
            e.warm = true; // the first round is not counted
            return;
        }
        if (ms <= 0.0) { return; }
        if (e.counted == 0) {
            e.ms     = ms;
            e.tokens = tokens;
        } else {
            e.ms += options_.weight * (ms - e.ms);
            e.tokens += options_.weight * (tokens - e.tokens);
        }
        ++e.counted;
    }

    // The estimates (tokens per millisecond; 0 before a counted round), for the statistics and tests.
    [[nodiscard]] double plain_rate(std::size_t rows) const { return pairs_[rows].plain.rate(); }
    [[nodiscard]] double speculative_rate(std::size_t rows) const { return pairs_[rows].speculative.rate(); }

private:
    struct Estimate {
        bool warm             = false;
        std::uint64_t counted = 0;
        double ms             = 0.0;
        double tokens         = 0.0;
        [[nodiscard]] double rate() const { return counted == 0 || ms <= 0.0 ? 0.0 : tokens / ms; }
    };
    struct Pair {
        Estimate plain, speculative;
        std::uint32_t since_explore = 0;
    };

    Options options_;
    std::array<Pair, kMaximumConcurrency + 1> pairs_{};
};

} // namespace ninfer::models::dsv4
