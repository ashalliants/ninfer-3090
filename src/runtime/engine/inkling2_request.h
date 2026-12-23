#pragma once

// Written for NInfer-3090.
//
// What one Inkling-2 request makes of its tokens: each chosen token is committed here, whichever path of Inkling2Core
// chose it (plain, a DSpark round, a batched column), and this decides whether the request goes on. The core keeps what
// needs the device or the consumer: sampling, statistics, events. Templated on the decoder so a test runs it alone.

#include "models/inkling2/frontend/reasoning_loop.h"
#include "models/inkling2/frontend/tokens.h"
#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

namespace ninfer::runtime::inkling2 {

// <|end_message|><|message_model|><|content_text|>: what a thinking budget or the loop guard injects to close the
// reasoning and open the answer.
inline constexpr std::uint32_t kCloseTokens = 3;

template <class Decoder> class RequestOutput {
public:
    // `options` must outlive this.
    RequestOutput(Decoder decoder, const ResolvedRequestOptions& options, std::uint32_t max_context)
        : decoder_(std::move(decoder)), options_(options), max_context_(max_context), stop_ids_(options.stop.token_ids),
          loop_(options.execution.thinking.loop) {
        if (options.stop.include_model_defaults) { stop_ids_.push_back(models::inkling2::token::kEndSampling); }
    }

    [[nodiscard]] bool is_stop(TokenId id) const { return std::find(stop_ids_.begin(), stop_ids_.end(), id) != stop_ids_.end(); }

    // The rest of an injected close: its tokens are committed in place of sampled ones.
    [[nodiscard]] bool injecting() const noexcept { return !close_.empty(); }
    [[nodiscard]] std::optional<TokenId> take_injected() {
        if (close_.empty()) { return std::nullopt; }
        const TokenId next = close_.front();
        close_.pop_front();
        return next;
    }

    // Commits `next`, chosen from the logits after `position` forwarded tokens. False when it ends the request
    // (out.finish_reason says why). emit(std::vector<OutputDelta>) receives the text it releases.
    template <class Emit> [[nodiscard]] bool commit(TokenId next, bool injected, std::int64_t position, GenerationResult& out, Emit&& emit) {
        out.generated_token_ids.push_back(next);
        if (!injected && is_stop(next)) {
            out.finish_reason = FinishReason::StopToken;
            return false;
        }
        const bool reasoning_before    = decoder_.in_reasoning();
        const std::size_t calls_before = decoder_.tool_calls().size();
        auto step                      = decoder_.push(next);
        emit(std::move(step.deltas));
        if (!options_.tool_choice.parallel && decoder_.tool_calls().size() > calls_before) {
            // parallel_tool_calls false: the first complete call ends the turn, as the model's end token would.
            out.finish_reason = FinishReason::StopToken;
            return false;
        }
        if (reasoning_before && !injected) { ++thinking_tokens_; }
        if (step.stop) {
            out.finish_reason       = FinishReason::StopString;
            out.matched_stop_string = decoder_.matched_stop();
            return false;
        }
        const auto& exec            = options_.execution;
        const std::size_t generated = out.generated_token_ids.size();
        // The close also comes early when only it and one answer token still fit (a longer opening than the budget
        // allowed for).
        const bool no_room = generated + kCloseTokens + 1 >= exec.requested_output_tokens;
        // Forwarding this token and the close must fit; the answer token after them is only sampled.
        const bool close_fits = position + 1 + kCloseTokens <= static_cast<std::int64_t>(max_context_);
        const auto can_close  = [&] { return decoder_.in_reasoning() && close_.empty() && !out.thinking.applied; };
        if (exec.thinking.effective_budget && can_close() && (thinking_tokens_ >= *exec.thinking.effective_budget || no_room) && close_fits) {
            close_reasoning(out);
        }
        using Loop      = models::inkling2::LoopWatch::Step;
        const Loop loop = !injected && can_close() ? loop_.after_token(decoder_.reasoning(), thinking_tokens_, generated,
                                                                       exec.requested_output_tokens, kCloseTokens, close_fits)
                                                   : Loop::Continue;
        if (loop != Loop::Continue) {
            out.thinking.loop_detected        = true;
            out.thinking.loop_thinking_tokens = thinking_tokens_;
            out.thinking.loop_coverage        = static_cast<float>(loop_.coverage());
            if (loop == Loop::Stop) {
                out.finish_reason = FinishReason::OutputLimit;
                return false;
            }
            close_reasoning(out);
        }
        return true;
    }

    // Whether the token just committed at `position` is the last the limits allow (out.finish_reason then says which).
    // Forwarding it needs one more position; a full context still yields the token sampled from it.
    [[nodiscard]] bool at_limit(std::int64_t position, GenerationResult& out) const {
        if (out.generated_token_ids.size() >= options_.execution.requested_output_tokens) {
            out.finish_reason = FinishReason::OutputLimit;
            return true;
        }
        if (position + 1 > static_cast<std::int64_t>(max_context_)) {
            out.finish_reason = FinishReason::ContextCapacity;
            return true;
        }
        return false;
    }

    // The request ended (also by cancellation): the held text goes out and the output into the result.
    template <class Emit> void finish(GenerationResult& out, Emit&& emit) {
        emit(decoder_.finish());
        if (decoder_.matched_stop() && out.finish_reason != FinishReason::StopString) {
            // A stop string inside an unfinished call's text, which finish() publishes as content.
            out.finish_reason       = FinishReason::StopString;
            out.matched_stop_string = decoder_.matched_stop();
        }
        out.content                        = decoder_.content();
        out.reasoning                      = decoder_.reasoning();
        out.tool_calls                     = decoder_.tool_calls();
        out.tool_call_parse                = decoder_.tool_call_parse();
        out.reasoning_tokens               = decoder_.reasoning_tokens();
        out.thinking.model_thinking_tokens = thinking_tokens_;
    }

private:
    void close_reasoning(GenerationResult& out) {
        namespace token      = models::inkling2::token;
        close_               = {token::kEndMessage, token::kMessageModel, token::kContentText};
        out.thinking.applied = true;
        out.thinking.injected_tokens += kCloseTokens;
    }

    Decoder decoder_;
    const ResolvedRequestOptions& options_;
    std::uint32_t max_context_;
    std::vector<TokenId> stop_ids_;
    std::deque<TokenId> close_;
    std::uint32_t thinking_tokens_ = 0; // model-origin, while the reasoning was open
    models::inkling2::LoopWatch loop_;
};

} // namespace ninfer::runtime::inkling2
