// Written for NInfer-3090.
//
// How an Inkling-2 request ends and when its reasoning is closed for it (runtime/engine/inkling2_request.h), with a
// decoder driven by the token ids: every finish reason, the output and context limits at the exact fit and one less,
// the thinking budget's and the loop guard's injected close, and what finish() leaves in the result.

#include "runtime/engine/inkling2_request.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace token = ninfer::models::inkling2::token;
using ninfer::FinishReason;
using ninfer::GenerationResult;
using ninfer::OutputDelta;
using ninfer::ReasoningLoopAction;
using ninfer::TokenId;
using ninfer::runtime::ResolvedRequestOptions;
using ninfer::runtime::inkling2::kCloseTokens;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr TokenId kText = 1, kCall = 2, kStopString = 3, kCallerStop = 4;

// Inkling-2's channel tokens switch the channel, kCall completes a tool call, kStopString completes a stop string, and
// any other token is a line of text.
struct FakeDecoder {
    struct Step {
        std::vector<OutputDelta> deltas;
        bool stop = false;
    };
    bool reasoning_open     = false;
    bool stop_in_held_text  = false; // finish() finds a stop string
    std::string content_, reasoning_;
    std::vector<ninfer::GeneratedToolCall> calls_;
    ninfer::ToolCallParseDiagnostics parse_;
    std::optional<std::string> matched_;
    std::uint32_t reasoning_tokens_ = 0;

    Step push(TokenId id) {
        if (id == token::kContentThinking) { reasoning_open = true; return {}; }
        if (id == token::kEndMessage) { reasoning_open = false; return {}; }
        if (id == token::kMessageModel || id == token::kContentText) { return {}; }
        if (id == kCall) { calls_.push_back({.name = "f", .arguments_json = "{}"}); return {}; }
        if (id == kStopString) { matched_ = "stop"; return {.deltas = {}, .stop = true}; }
        if (reasoning_open) { ++reasoning_tokens_; }
        const std::string text = "Need the beam to rotate around the lighthouse top.\n";
        (reasoning_open ? reasoning_ : content_) += text;
        return {.deltas = {{.channel = reasoning_open ? ninfer::OutputChannel::Reasoning : ninfer::OutputChannel::Content, .text = text}}};
    }
    std::vector<OutputDelta> finish() {
        if (stop_in_held_text) { matched_ = "held"; }
        return {{.channel = ninfer::OutputChannel::Content, .text = "tail"}};
    }
    bool in_reasoning() const { return reasoning_open; }
    std::uint32_t reasoning_tokens() const { return reasoning_tokens_; }
    const std::string& content() const { return content_; }
    const std::string& reasoning() const { return reasoning_; }
    const std::vector<ninfer::GeneratedToolCall>& tool_calls() const { return calls_; }
    const ninfer::ToolCallParseDiagnostics& tool_call_parse() const { return parse_; }
    const std::optional<std::string>& matched_stop() const { return matched_; }
};
using Output = ninfer::runtime::inkling2::RequestOutput<FakeDecoder>;

constexpr std::int32_t kPrompt = 10;

ResolvedRequestOptions request(std::uint32_t limit) {
    ResolvedRequestOptions o;
    o.execution.requested_output_tokens = limit;
    return o;
}

// The core's loop: an injected token goes before a chosen one, and each committed token is forwarded, so the n-th is
// committed at position prompt + n.
struct Run {
    GenerationResult out;
    std::vector<OutputDelta> deltas;
    bool ended = false;

    Run(const ResolvedRequestOptions& options, std::uint32_t max_context, const std::vector<TokenId>& chosen, FakeDecoder decoder = {}) {
        Output output(std::move(decoder), options, max_context);
        const auto emit = [&](std::vector<OutputDelta> d) { deltas.insert(deltas.end(), d.begin(), d.end()); };
        for (std::size_t next = 0; !ended;) {
            const auto position = static_cast<std::int64_t>(kPrompt + out.generated_token_ids.size());
            const auto injected = output.take_injected();
            if (!injected && next == chosen.size()) { break; }
            const TokenId id = injected ? *injected : chosen[next++];
            ended = !output.commit(id, injected.has_value(), position, out, emit) || output.at_limit(position, out);
        }
        output.finish(out, emit);
    }
};

std::vector<TokenId> thinking(std::size_t tokens) {
    std::vector<TokenId> t{token::kMessageModel, token::kContentThinking};
    t.insert(t.end(), tokens, kText);
    return t;
}

const std::vector<TokenId> kClose{token::kEndMessage, token::kMessageModel, token::kContentText};

bool ends_with(const std::vector<TokenId>& tokens, const std::vector<TokenId>& tail) {
    return tokens.size() >= tail.size() && std::equal(tail.rbegin(), tail.rend(), tokens.rbegin());
}

void stop_tokens() {
    auto o           = request(100);
    o.stop.token_ids = {kCallerStop};
    for (const TokenId stop : {TokenId{kCallerStop}, token::kEndSampling}) {
        const Run r(o, 1000, {kText, stop, kText});
        check(r.ended && r.out.finish_reason == FinishReason::StopToken, "a stop token ends the request");
        check(r.out.generated_token_ids == std::vector<TokenId>{kText, stop}, "the stop token is the last generated token");
        check(r.deltas.size() == 2, "the stop token is not decoded: one line, then finish()'s tail");
    }
    o.stop.include_model_defaults = false;
    check(!Run(o, 1000, {token::kEndSampling}).ended, "the model's end is a stop token only with the defaults");
}

void decoder_stops() {
    auto o = request(100);
    {
        const Run r(o, 1000, {kText, kStopString, kText});
        check(r.ended && r.out.finish_reason == FinishReason::StopString && r.out.matched_stop_string == "stop", "a stop string ends the request");
    }
    check(!Run(o, 1000, {kCall, kText}).ended, "parallel calls: a call does not end the turn");
    o.tool_choice.parallel = false;
    {
        const Run r(o, 1000, {kText, kCall, kText});
        check(r.ended && r.out.finish_reason == FinishReason::StopToken && r.out.tool_calls.size() == 1, "one call at a time: the first ends the turn");
    }
    // A stop string in the text finish() releases counts, whatever ended the request.
    const Run r(request(1), 1000, {kText}, FakeDecoder{.stop_in_held_text = true});
    check(r.out.finish_reason == FinishReason::StopString && r.out.matched_stop_string == "held", "a stop string in the held text");
}

void limits() {
    const std::vector<TokenId> five(5, kText);
    {
        const Run r(request(5), 1000, five);
        check(r.ended && r.out.finish_reason == FinishReason::OutputLimit && r.out.generated_token_ids.size() == 5, "the output limit's last token");
        check(!Run(request(6), 1000, five).ended, "one token under the output limit goes on");
    }
    // The fifth token is chosen at position kPrompt + 4: in a context of that size it is the last, one more takes it.
    {
        const Run r(request(100), kPrompt + 4, five);
        check(r.ended && r.out.finish_reason == FinishReason::ContextCapacity && r.out.generated_token_ids.size() == 5, "a full context still yields a token");
        check(!Run(request(100), kPrompt + 5, five).ended, "one more position goes on");
    }
    check(Run(request(5), kPrompt + 4, five).out.finish_reason == FinishReason::OutputLimit, "both limits at once report the output limit");
}

void thinking_budget() {
    auto o                                 = request(100);
    o.execution.thinking.effective_budget = 4;
    {
        const Run r(o, 1000, thinking(4));
        check(!r.ended && r.out.thinking.applied && r.out.thinking.injected_tokens == kCloseTokens, "the budget closes the reasoning once");
        check(ends_with(r.out.generated_token_ids, kClose) && r.out.generated_token_ids.size() == 2 + 4 + 3, "the close follows the budget's last token");
        check(r.out.thinking.model_thinking_tokens == 4, "the opening and the close are not thinking tokens");
        check(!Run(o, 1000, thinking(3)).out.thinking.applied, "one token under the budget leaves the reasoning open");
    }
    // The injected close is not the model's: a caller's stop token among it does not end the request.
    {
        auto stops           = o;
        stops.stop.token_ids = {token::kEndMessage};
        const Run r(stops, 1000, thinking(4));
        check(!r.ended && ends_with(r.out.generated_token_ids, kClose), "an injected stop token does not stop");
    }
    // Reopened reasoning is not closed a second time.
    {
        auto tokens = thinking(4);
        const auto again = thinking(6);
        tokens.insert(tokens.end(), again.begin(), again.end());
        check(Run(o, 1000, tokens).out.thinking.injected_tokens == kCloseTokens, "one close a request");
    }
    // The output limit: with 2 + t tokens out, the close and one answer token fit a limit of 2 + t + 4 exactly.
    o.execution.thinking.effective_budget = 50;
    o.execution.requested_output_tokens   = 2 + 3 + kCloseTokens + 1;
    {
        auto tokens = thinking(3);
        tokens.push_back(kText); // the answer
        const Run r(o, 1000, tokens);
        check(r.out.thinking.applied && r.out.content.size() > 0 && r.out.finish_reason == FinishReason::OutputLimit, "an early close leaves one answer token");
        check(!Run(o, 1000, thinking(2)).out.thinking.applied, "and comes no earlier");
    }
    // The context: the budget's last token is chosen at kPrompt + 5; it and the close need three positions more after it.
    o = request(100);
    o.execution.thinking.effective_budget = 4;
    check(Run(o, kPrompt + 5 + 1 + kCloseTokens, thinking(4)).out.thinking.applied, "a close that just fits the context");
    check(!Run(o, kPrompt + 5 + kCloseTokens, thinking(4)).out.thinking.applied, "a close one position too long is not injected");
}

void loop_guard() {
    // The guard checks at 512 thinking tokens; the fake's reasoning repeats one line.
    const std::size_t at = 512;
    auto o = request(1000);
    check(!Run(o, 5000, thinking(at)).out.thinking.loop_detected, "off: no loop is looked for");
    o.execution.thinking.loop = ReasoningLoopAction::Conclude;
    const auto conclude = [&](std::uint32_t limit, std::uint32_t context) {
        o.execution.requested_output_tokens = limit;
        return Run(o, context, thinking(at));
    };
    const auto exact = static_cast<std::uint32_t>(2 + at + kCloseTokens + 1);
    {
        const Run r = conclude(exact, 5000);
        check(!r.ended && r.out.thinking.loop_detected && r.out.thinking.applied && ends_with(r.out.generated_token_ids, kClose), "conclude injects the close");
        check(r.out.thinking.loop_thinking_tokens == at && r.out.thinking.loop_coverage > 0.0F, "the loop is reported");
    }
    {
        const Run r = conclude(exact - 1, 5000);
        check(r.ended && r.out.finish_reason == FinishReason::OutputLimit && r.out.thinking.loop_detected && !r.out.thinking.applied,
              "a close that does not fit the output limit stops");
    }
    const auto fits = static_cast<std::uint32_t>(kPrompt + 2 + at - 1 + 1 + kCloseTokens);
    check(!conclude(1000, fits).ended, "a close that just fits the context");
    check(conclude(1000, fits - 1).ended, "one position less stops");
    o.execution.thinking.loop = ReasoningLoopAction::Stop;
    const Run r = conclude(1000, 5000);
    check(r.ended && r.out.finish_reason == FinishReason::OutputLimit && r.out.generated_token_ids.size() == 2 + at, "stop ends the request there");
}

void result() {
    const Run r(request(100), 1000, {token::kMessageModel, token::kContentThinking, kText, token::kEndMessage, token::kMessageModel, token::kContentText, kText, kCall});
    check(!r.out.reasoning.empty() && !r.out.content.empty() && r.out.tool_calls.size() == 1 && r.out.reasoning_tokens == 1, "the result holds every channel");
    check(r.deltas.size() == 3 && r.deltas[0].channel == ninfer::OutputChannel::Reasoning && r.deltas[2].text == "tail", "the text is emitted in order, the held text last");
}

} // namespace

int main() {
    stop_tokens();
    decoder_stops();
    limits();
    thinking_budget();
    loop_guard();
    result();
    if (failures != 0) {
        std::fprintf(stderr, "FAIL: %d checks\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
