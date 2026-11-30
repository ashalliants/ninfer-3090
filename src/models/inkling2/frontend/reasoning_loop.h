#pragma once

#include "models/qwen3_5/frontend/reasoning_loop.h"
#include "ninfer/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2 {

// The reasoning-loop guard (ThinkingControlOptions::loop) on Inkling-2: the measure and thresholds are Qwen's
// (models/qwen3_5/frontend/reasoning_loop.h). It reads the decoder's reasoning text, so the turn's control tokens and
// tool-call markup never count as words; it checks once per kLoopCheckTokens model-origin thinking tokens.
class LoopWatch {
public:
    explicit LoopWatch(ReasoningLoopAction action) : action_(action) {}

    // After a model-origin token committed while the reasoning stays open: true once, when the reasoning repeats.
    [[nodiscard]] bool fired(const std::string& reasoning, std::uint32_t thinking_tokens) {
        namespace loop = qwen3_5;
        if (action_ == ReasoningLoopAction::Off || fired_) { return false; }
        if (reasoning.size() > seen_) {
            loop::append_words(std::string_view(reasoning).substr(seen_), partial_, words_);
            seen_ = reasoning.size();
        }
        if (words_.size() > 2 * loop::kLoopHistoryWords) {
            words_.erase(words_.begin(), words_.end() - static_cast<std::ptrdiff_t>(loop::kLoopHistoryWords));
        }
        if (thinking_tokens < next_check_) { return false; }
        next_check_ = (thinking_tokens / loop::kLoopCheckTokens + 1U) * loop::kLoopCheckTokens;
        const std::size_t keep = std::min(words_.size(), loop::kLoopHistoryWords);
        coverage_ = loop::repeated_passage_coverage(std::span<const std::uint64_t>(words_).last(keep));
        fired_    = coverage_ >= loop::kLoopCoverage;
        return fired_;
    }
    // What the core does after a model-origin thinking token, the guard's whole decision. `generated` counts the
    // output tokens so far, this one included; `limit` is the request's output limit; `close_tokens` the close the
    // core injects; `context_fits` whether forwarding this token and the close still fits the context. Conclude
    // where the close and one answer token fit the limit exactly or with room; Stop where they do not, or under
    // ReasoningLoopAction::Stop.
    enum class Step : std::uint8_t { Continue, Conclude, Stop };
    [[nodiscard]] Step after_token(const std::string& reasoning, std::uint32_t thinking_tokens, std::size_t generated,
                                   std::uint32_t limit, std::uint32_t close_tokens, bool context_fits) {
        if (!fired(reasoning, thinking_tokens)) { return Step::Continue; }
        const bool close_and_answer_fit = generated + close_tokens + 1U <= limit;
        return action_ == ReasoningLoopAction::Conclude && close_and_answer_fit && context_fits ? Step::Conclude : Step::Stop;
    }
    [[nodiscard]] ReasoningLoopAction action() const noexcept { return action_; }
    [[nodiscard]] double coverage() const noexcept { return coverage_; }

private:
    ReasoningLoopAction action_;
    std::string partial_;
    std::vector<std::uint64_t> words_;
    std::size_t seen_         = 0;
    std::uint32_t next_check_ = qwen3_5::kLoopCheckTokens;
    double coverage_          = 0.0;
    bool fired_               = false;
};

} // namespace ninfer::models::inkling2
