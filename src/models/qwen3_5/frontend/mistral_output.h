#pragma once

// Written for NInfer-3090. Mistral 5 (NemoChonk) output format (docs/maintainer/nemochonk-model.md, "Frontend").
//
// A reply is `[THINK]reasoning[/THINK]answer`, then optionally one or more tool calls `[TOOL_CALLS]name[ARGS]{json}`,
// and the turn ends with `</s>` (the stop token). Every marker is one special token: [THINK] (34) and [/THINK] (35)
// are not control tokens (mistral_common shows them in decoded text), [TOOL_CALLS] (9) and [ARGS] (32) are. The
// decoder reads them by id, so quoted marker text in the answer is only text; vLLM's Mistral parser
// (vllm/parser/mistral.py) does the same, and its rules are followed here:
//
//   - a reply starts in the answer: the model opens [THINK] itself, and may skip it (reasoning_effort low);
//   - [/THINK] returns to the answer; a [TOOL_CALLS] inside the reasoning ends it too; a repeated [THINK] inside
//     the reasoning and a stray [/THINK] in the answer are dropped;
//   - whitespace that ends the reasoning is dropped, as is whitespace between the answer and a tool call (the
//     answer keeps the rest, a line break after [/THINK] included);
//   - a call's name runs to [ARGS] (or to a `{`, vLLM's fallback for `name{json}`), its arguments to the next
//     [TOOL_CALLS] or the end of the turn.
//
// Calls are published when the turn ends, as the other decoders do. A call is kept when its name is valid (and
// declared, when the request declares tools) and its arguments are one JSON object; the arguments are the model's
// JSON text, trimmed. A call that is not (cut by a limit, malformed, undeclared, text after its JSON) is published
// as content, verbatim with its markers, as the Qwen decoder restores a malformed region; the calls around it are
// kept. vLLM differs there: it returns a cut call's partial JSON, an undeclared name, `{}` for a call without
// [ARGS], and drops text after the JSON. With tools off (none declared, or tool_choice none) [TOOL_CALLS] and
// [ARGS] are answer text.

#include "models/qwen3_5/frontend/framed_output.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_contract.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

// The markers, looked up by their text in the tokenizer's added tokens.
struct MistralControlTokens {
    TokenId think      = -1; // [THINK]
    TokenId think_end  = -1; // [/THINK]
    TokenId tool_calls = -1; // [TOOL_CALLS]
    TokenId args       = -1; // [ARGS]

    // Throws std::invalid_argument when the tokenizer lacks one of them as an added token.
    [[nodiscard]] static MistralControlTokens find(const Tokenizer& tokenizer);
};

class MistralOutputDecoder final : public FramedOutputDecoder {
public:
    // `prompt` is the whole prompt; its last marker decides where the reply starts: in the answer (a new turn,
    // after [/INST] or [/TOOL_RESULTS]), inside an open [THINK] (a continued reasoning) or inside a call (a
    // continued [TOOL_CALLS]; the prompt's part of it is kept, so the call comes back whole). `tools` null: tools
    // are off. `preserve_special`: control tokens other than the markers are published as their text.
    MistralOutputDecoder(std::shared_ptr<const Tokenizer> tokenizer, std::span<const TokenId> prompt,
                         std::shared_ptr<const ToolCallOutputContract> tools, std::size_t max_tool_name_length,
                         bool preserve_special);
    MistralOutputDecoder(const MistralOutputDecoder&)            = default;
    MistralOutputDecoder& operator=(const MistralOutputDecoder&) = default;

    [[nodiscard]] std::unique_ptr<FramedOutputDecoder> clone() const override {
        return std::make_unique<MistralOutputDecoder>(*this);
    }
    void feed(TokenId token, std::vector<OutputSegment>& out) override;
    [[nodiscard]] bool in_reasoning() const noexcept override { return phase_ == Phase::Reasoning; }
    // Whether a call has been opened (its parse is held until the turn ends).
    [[nodiscard]] bool in_tool_region() const noexcept { return diagnostics_.marker_seen; }
    [[nodiscard]] FramedOutputTerminal finish() override;

private:
    enum class Phase : std::uint8_t { Content, Reasoning, ToolName, ToolArgs };

    void open_call(std::string_view marker);
    void close_call(std::vector<OutputSegment>& out);
    // Bytes of the open phase: the channel's text, or the open call's.
    void text(std::string_view bytes, std::vector<OutputSegment>& out);
    // Channel bytes through the UTF-8 hold, then the whitespace rules.
    void channel_text(OutputChannel channel, std::string_view bytes, std::vector<OutputSegment>& out);
    void emit(OutputChannel channel, std::string text, std::vector<OutputSegment>& out);
    // Publishes a code point the hold still has open (as U+FFFD when it never completed).
    void flush_utf8(std::vector<OutputSegment>& out);
    // Leaves the open channel: its held whitespace is published (`keep`) or dropped.
    void leave_channel(bool keep, std::vector<OutputSegment>& out);
    void publish(OutputChannel channel, std::string_view bytes, std::vector<OutputSegment>& out);

    std::shared_ptr<const Tokenizer> tokenizer_;
    std::shared_ptr<const ToolCallOutputContract> tools_;
    MistralControlTokens markers_;
    std::size_t max_tool_name_length_ = 0;
    bool preserve_special_            = false;

    Phase phase_ = Phase::Content;
    // Bytes of a code point cut between tokens, and the channel they belong to.
    std::string utf8_pending_;
    OutputChannel utf8_channel_ = OutputChannel::Content;
    // Trailing whitespace of the open channel, published only when more text of that channel follows it.
    std::string held_whitespace_;
    bool content_written_ = false;
    // The open call: its name and argument bytes, and its text as the model wrote it (markers included).
    std::string name_;
    std::string args_;
    std::string verbatim_;
    bool saw_args_ = false;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

// One call's name and argument text (between [TOOL_CALLS] and [ARGS], and after [ARGS]) to a call, or the reason
// it is not one. `saw_args` false: the name text holds `name{json}` or is malformed.
struct MistralToolCallParse {
    std::optional<GeneratedToolCall> call;
    ToolCallParseFallbackReason fallback = ToolCallParseFallbackReason::None;
    std::uint32_t schema_mismatch_arguments = 0;
};
[[nodiscard]] MistralToolCallParse parse_mistral_tool_call(std::string_view name, std::string_view args,
                                                           bool saw_args, const ToolCallOutputContract* contract,
                                                           std::size_t max_tool_name_length);

} // namespace ninfer::models::qwen3_5::frontend
