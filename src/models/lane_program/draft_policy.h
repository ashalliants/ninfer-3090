#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk MTP).
//
// When a decode round should draft. A speculative round costs more than a plain one, and what it buys depends on the
// content and on how many rows decode together: every verified column routes its own experts, and those not in VRAM
// come over PCIe. On the RTX 3090 (2026-12-22, two drafts, greedy) one row gained between -6% and +14% over four
// prompts. Neither the cost nor the acceptance is known in advance, so the policy measures
// both, in bursts: for each row count it runs the kind that gave more tokens per millisecond and, every so often, a
// burst of the other kind. Single rounds of the other kind would mislead: they find their experts evicted (the draft
// layer's above all), so a burst's first rounds are not counted, and one round varies by a third either way.
//
// While the other kind keeps losing the bursts grow rarer, up to `longest_wait` rounds apart; new content
// (content_changed(): a request was admitted) brings the next one forward again.

#include <algorithm>
#include <array>
#include <cstdint>

#include "ninfer/types.h"

namespace ninfer::models::lane_program {

class DraftPolicy {
public:
    struct Options {
        std::uint32_t burst        = 14;  // rounds of the other kind in a row
        std::uint32_t settling     = 3;   // a burst's first rounds, not counted
        std::uint32_t wait         = 48;  // rounds of the chosen kind between two bursts
        std::uint32_t longest_wait = 192; // the most the wait grows to while the other kind loses
        double weight              = 0.5; // a burst's weight against its kind's estimate
    };

    DraftPolicy() = default;
    explicit DraftPolicy(Options options) : options_(options) { content_changed(); }

    // Whether the next round of `rows` rows (1 .. kMaximumConcurrency) drafts.
    [[nodiscard]] bool draft(std::size_t rows) const { return pairs_[rows].running; }

    // A round of `rows` rows that drafted (or not) took `ms` and licensed `tokens` tokens in all.
    void observe(std::size_t rows, bool drafted, double ms, double tokens) {
        Pair& p = pairs_[rows];
        if (drafted != p.running || ms <= 0.0) { return; } // a round that could not draft says nothing about drafting
        if (++p.rounds > options_.settling) {
            p.ms += ms;
            p.tokens += tokens;
        }
        const bool trying          = p.running != p.chosen || p.rate(!p.running) == 0.0; // a burst, or the first two
        const std::uint32_t length = trying ? std::max(options_.burst, options_.settling + 1) : std::max(p.wait, options_.settling + 1);
        if (p.rounds < length) { return; }
        double& rate       = p.rates[p.running ? 1 : 0];
        const double fresh = p.tokens / p.ms;
        rate               = rate == 0.0 || !trying ? fresh : rate + options_.weight * (fresh - rate); // a long run stands alone
        p.rounds           = 0;
        p.ms = p.tokens = 0.0;
        if (p.rate(!p.running) == 0.0 || !trying) {
            p.running = !p.running; // the other kind's burst
            return;
        }
        const bool better = p.rate(true) > p.rate(false);
        p.wait            = better == p.chosen && p.compared ? std::min(p.wait * 2, options_.longest_wait) : options_.wait;
        p.compared        = true;
        p.chosen = p.running = better;
    }

    // The rows decode something new from here (a request was admitted): compare the two kinds again soon.
    void content_changed() {
        for (Pair& p : pairs_) { p.wait = options_.wait; }
    }

    // The estimates (tokens per millisecond; 0 before a measured burst), for the statistics and tests.
    [[nodiscard]] double plain_rate(std::size_t rows) const { return pairs_[rows].rate(false); }
    [[nodiscard]] double speculative_rate(std::size_t rows) const { return pairs_[rows].rate(true); }

private:
    struct Pair {
        bool running  = true; // the kind of the next round: drafting is tried first
        bool chosen   = true; // the kind that measured faster
        bool compared = false;
        std::uint32_t rounds = 0; // of the running kind since it started
        std::uint32_t wait   = Options{}.wait;
        double ms = 0.0, tokens = 0.0; // its counted rounds
        std::array<double, 2> rates{}; // plain, speculative
        [[nodiscard]] double rate(bool speculative) const { return rates[speculative ? 1 : 0]; }
    };

    Options options_;
    std::array<Pair, kMaximumConcurrency + 1> pairs_{};
};

} // namespace ninfer::models::lane_program
