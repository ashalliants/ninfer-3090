#pragma once

#include "ninfer/card_profile.h"
#include "ninfer/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none") { return SpeculativeBackend::None; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    if (value == "dspark") { return SpeculativeBackend::DSpark; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    case SpeculativeBackend::DSpark:
        return "dspark";
    }
    return "unknown";
}

// --mtp-batch-drafts auto|off|N[,N...]: "auto" keeps the measured table (an empty list), "off" drafts draft_tokens at
// every width, and a list gives the drafts for one, two, ... requests decoding together (the last entry repeats).
// The entries' range against draft_tokens is checked at startup, where both are known.
inline void parse_mtp_batch_drafts(std::string_view value, SpeculativeOptions& options) {
    options.mtp_batch_drafts.clear();
    options.mtp_batch_drafts_off   = false;
    options.mtp_batch_drafts_given = true;
    if (value == "auto") { return; }
    if (value == "off") {
        options.mtp_batch_drafts_off = true;
        return;
    }
    constexpr std::size_t kMaximumEntries = 16;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = value.find(',', start);
        const std::string_view entry =
            value.substr(start, comma == std::string_view::npos ? std::string_view::npos : comma - start);
        if (entry.empty() || entry.size() > 2 ||
            entry.find_first_not_of("0123456789") != std::string_view::npos) {
            throw std::invalid_argument("--mtp-batch-drafts takes auto, off or a comma list of draft counts, got " +
                                        std::string(value));
        }
        options.mtp_batch_drafts.push_back(static_cast<std::uint32_t>(std::stoul(std::string(entry))));
        if (options.mtp_batch_drafts.size() > kMaximumEntries) {
            throw std::invalid_argument("--mtp-batch-drafts takes at most 16 entries");
        }
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
}

// The optimized proposal head is what MTP and DFlash are built and tuned around, so selecting any
// speculative backend implies it. `--lm-head-draft` remains accepted for compatibility.
inline void apply_speculative_defaults(SpeculativeOptions& options) noexcept {
    if (options.backend != SpeculativeBackend::None) {
        options.proposal_head = ProposalHead::Optimized;
    }
}

// The n-gram copy window the product offers. A copy round verifies 16 columns, the widest every
// verification Op supports today; 31 and 63 need those Ops extended first.
inline constexpr std::uint32_t kProductNgramDraftTokens = 15;

// The narrow window adaptive drafting captures beside the configured one when the flag gives no
// other. The cost of a round is close to flat in the draft count, so two points take most of the
// spread (TODO.md, "Adaptive draft window"); 3 is where the 27B's measured low-acceptance workload
// peaks. A model whose verify cost steps up at a column count (Muse Glimmer's small-T linears take
// 8 columns per tile) pairs its windows at the step instead, e.g. 15 and 7.
inline constexpr std::uint32_t kProductAdaptiveDraftTokens = 3;

inline void validate_adaptive_cli_options(const SpeculativeOptions& options) {
    if (options.adaptive_draft_tokens == 0) { return; }
    if (options.backend != SpeculativeBackend::DFlash2) {
        throw std::invalid_argument(
            "--adaptive-draft-tokens switches DFlash2 draft windows and requires --spec dflash2");
    }
    if (options.draft_tokens <= options.adaptive_draft_tokens) {
        throw std::invalid_argument("--adaptive-draft-tokens " +
                                    std::to_string(options.adaptive_draft_tokens) +
                                    " needs --draft-tokens above it (the wide window it falls back from)");
    }
}

inline void validate_ngram_cli_options(const SpeculativeOptions& options) {
    if (options.ngram_min_match < 4 || options.ngram_min_match > 64) {
        throw std::invalid_argument("--ngram-min-match must be in [4,64]");
    }
    if (options.ngram_draft_tokens == 0) { return; }
    if (options.backend == SpeculativeBackend::None && options.ngram_draft_tokens >= 2 &&
        options.ngram_draft_tokens <= 7) {
        return;
    }
    if (options.ngram_draft_tokens != kProductNgramDraftTokens) {
        throw std::invalid_argument("--ngram-draft-tokens must be 0 (off), 2..7 (standalone "
                                    "MiniCPM5) or 15; wider copy windows (31, 63) are not "
                                    "built yet");
    }
    if (options.backend != SpeculativeBackend::DFlash2 && options.backend != SpeculativeBackend::Mtp) {
        throw std::invalid_argument(
            "--ngram-draft-tokens copies beside DFlash2 or MTP and requires --spec dflash2 or --spec mtp");
    }
}

// --spec dspark without --draft-tokens: the most drafts a round verifies. sm_70 builds: 7. With the candidate picks
// (a draft step scores ~800 candidates, not the vocabulary) a wider round costs little to draft, and the adaptive
// width, timed by the columns it verifies, narrows chat rounds itself: on a V100 structured output +18% against 3,
// chats -0.7%, Lapilli's conv prompt -2.4% (docs/maintainer/inkling2-model.md, "Candidate picks"). Elsewhere 3, the
// measured best before them (the RTX 3090 is not measured at 7).
inline constexpr std::uint32_t kDSparkDefaultDraftTokens = kCardProfile.dspark_draft_tokens;
// --spec dspark without --draft-min-p or --dspark-adaptive: drafts stop under a drafter probability of 0.5 and each
// round picks its draft count (+8.4% over a fixed 3 on 12 serve chats, ABBA on a V100;
// docs/maintainer/inkling2-model.md, "Draft floor and adaptive width").
inline constexpr float kDSparkDefaultDraftMinP = 0.5F;
// --speed fast (Inkling-2, lossy): up to 7 drafts a round, a greedy round keeping a draft at a tenth or more of the
// top token's probability, and prompt lookup on 3 matching tokens (docs/maintainer/inkling2-model.md, "Speed fast").
inline constexpr std::uint32_t kSpeedFastDraftTokens = 7;
inline constexpr float kSpeedFastGreedyKeep = 0.1F;
inline constexpr std::uint32_t kSpeedFastLookupMatch = 3;

// What the command line set explicitly (an omitted value may take a default).
struct SpeculativeCliGiven {
    bool backend         = false; // --spec, `none` included
    bool draft_tokens    = false;
    bool draft_min_p     = false;
    bool dspark_adaptive = false;
};

// Only an omitted value takes the default; an explicit 0 stays 0 (for validation to refuse, for --draft-tokens).
inline void apply_speculative_cli_defaults(SpeculativeOptions& options, const SpeculativeCliGiven& given) {
    if (!is_block_drafter(options)) { return; }
    if (!given.draft_tokens) { options.draft_tokens = kDSparkDefaultDraftTokens; }
    if (!given.draft_min_p) { options.draft_min_p = kDSparkDefaultDraftMinP; }
    if (!given.dspark_adaptive) { options.dspark_adaptive = true; }
}

// `given`: what the command line set, so an explicit --draft-min-p 0 or --dspark-adaptive off without --spec dspark is
// refused like any other value rather than accepted and ignored.
inline void validate_speculative_cli_options(const SpeculativeOptions& options, const SpeculativeCliGiven& given = {}) {
    if (!(options.draft_min_p >= 0.0F && options.draft_min_p < 1.0F)) {
        throw std::invalid_argument("--draft-min-p takes a probability in [0,1)");
    }
    if ((options.draft_min_p != 0.0F || options.dspark_adaptive || given.draft_min_p || given.dspark_adaptive) &&
        !is_block_drafter(options)) {
        throw std::invalid_argument("--draft-min-p and --dspark-adaptive need --spec dspark, or --spec dflash2 --draft-model (Inkling-2, Qwen4-35B-A3B)");
    }
    if (!options.draft_model.empty() && options.backend != SpeculativeBackend::DFlash2) {
        throw std::invalid_argument("--draft-model is a DFlash2 drafter's release (Inkling-2, Qwen4-35B-A3B) and needs --spec dflash2");
    }
    validate_ngram_cli_options(options);
    validate_adaptive_cli_options(options);
    if (options.dspark_window_explicit && options.backend != SpeculativeBackend::DSpark) {
        throw std::invalid_argument("--dspark-window requires --spec dspark (Inkling-2)");
    }
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "--draft-tokens and --lm-head-draft require --spec mtp|dflash|dflash2");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DFlash2:
        if (!options.draft_model.empty()) { // Inkling-2's DFlash2: DSpark's rounds (a block of 8)
            if (options.draft_tokens == 0 || options.draft_tokens > 7) {
                throw std::invalid_argument("--spec dflash2 --draft-model takes --draft-tokens in [1,7] (default " +
                                            std::to_string(kDSparkDefaultDraftTokens) + ")");
            }
            // N-gram copies are the model's to accept: Qwen4-35B-A3B drafts them beside its DFlash2 drafter, Inkling-2
            // refuses them (engine.cpp).
            if (options.adaptive_draft_tokens != 0) {
                throw std::invalid_argument("--spec dflash2 --draft-model takes no adaptive draft window");
            }
            return;
        }
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash2 requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DSpark:
        if (options.draft_tokens == 0 || options.draft_tokens > 7) {
            throw std::invalid_argument("--spec dspark takes --draft-tokens in [1,7] (default " + std::to_string(kDSparkDefaultDraftTokens) + ")");
        }
        if (options.ngram_draft_tokens != 0 || options.adaptive_draft_tokens != 0) {
            throw std::invalid_argument("--spec dspark takes no n-gram or adaptive draft windows");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

} // namespace ninfer::product
