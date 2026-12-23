#pragma once

// Written for NInfer-3090.
//
// The pure part of starting Nanbeige: the shared single-lane rules (single_lane_plan.h) and its n-gram copy drafts.
// Nanbeige is dense, so it has no expert cache.

#include "runtime/engine/single_lane_plan.h"

namespace ninfer::runtime {

inline constexpr std::string_view kNanbeigeName = "Nanbeige";
// The most n-gram drafts a round verifies (below the shared Program's kMaxRowTokens).
inline constexpr std::uint32_t kNanbeigeMaxNgramDrafts = 15;

struct NanbeigePlan : SingleLanePlan {
    // N-gram copy drafting: drafts per speculative round (0: off), and the tail tokens a copy must match.
    std::uint32_t ngram_draft_tokens = 0;
    std::uint32_t ngram_min_match    = 12;
};

inline NanbeigePlan plan_nanbeige_options(const EngineOptions& options) {
    const SpeculativeOptions& spec = options.speculative;
    const NanbeigePlan plan{plan_single_lane_options(options, {.model = kNanbeigeName, .ngram_drafts = true}), spec.ngram_draft_tokens,
                            spec.ngram_min_match};
    if (spec.ngram_min_match < 4 || spec.ngram_min_match > 64) { throw std::invalid_argument("Nanbeige: --ngram-min-match must be in [4, 64]"); }
    if (spec.ngram_draft_tokens > kNanbeigeMaxNgramDrafts) {
        throw std::invalid_argument("Nanbeige: --ngram-draft-tokens is at most " + std::to_string(kNanbeigeMaxNgramDrafts));
    }
    return plan;
}

} // namespace ninfer::runtime
