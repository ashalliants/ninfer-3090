#pragma once

// Written for NInfer-3090. Muse Glimmer 1.5's output format (docs/maintainer/glimmer-model.md, "Frontend").
//
// A Glimmer reply is a run of messages, each `<|start|>assistant to=RECIPIENT<|message|>BODY` closed by
// `<|eom|>` (more follows) or `<|eot|>` (the turn ends; a stop token). The chat template's generation prompt
// is `<|start|>assistant`, so the model writes the first header itself: ` to=self<|message|>...`. Recipients:
//
//   self        private reasoning                       -> the Reasoning channel
//   commentary  a user-visible update before more work   -> Content
//   user        the final answer                         -> Content
//   NAME        a call to tool NAME, its body an `<atem:function_calls>` block -> GeneratedToolCall
//
// Consecutive messages of one channel are joined by a blank line. Tool calls are published when the turn
// ends, as the Qwen decoder does; a tool message that does not parse (or names an undeclared tool, or comes
// when tools are off) is published as content text instead.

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

// The control tokens the format is made of, looked up by their text in the tokenizer's added tokens.
struct GlimmerControlTokens {
    TokenId start       = -1; // <|start|>
    TokenId message     = -1; // <|message|>
    TokenId end_message = -1; // <|eom|>: the message ends, the turn goes on
    TokenId end_turn    = -1; // <|eot|>: the message and the turn end
    TokenId end_of_text = -1; // <|end_of_text|>

    // Throws std::invalid_argument when the tokenizer lacks one of them as a special added token.
    [[nodiscard]] static GlimmerControlTokens find(const Tokenizer& tokenizer);
};

using GlimmerSegment = OutputSegment;

struct GlimmerToolCallParse {
    std::vector<GeneratedToolCall> calls;
    ToolCallParseFallbackReason fallback = ToolCallParseFallbackReason::None;
    std::uint32_t schema_mismatch_arguments     = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t duplicate_parameters_repaired = 0;
};

// Parses one tool message's body:
//
//   <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="K">VALUE</atem:parameter>\n...
//   </atem:invoke>\n</atem:function_calls>
//
// The wrapper may be missing (the checkpoint's own response parser keys on the invokes alone), whitespace
// between tags is free, and one block may hold several invokes. VALUE runs to the first
// `</atem:parameter>` and is not trimmed: the template writes strings as they are ("spaces for string values
// are not stripped") and everything else as JSON. A parameter the tool's schema declares as a string keeps
// VALUE verbatim; any other declared type takes VALUE as JSON (case-insensitive true/false accepted for a
// boolean), and a value that does not fit is kept and counted in schema_mismatch_arguments. An undeclared
// parameter, or any parameter of a tool without a contract, is VALUE as JSON when it parses as JSON and the
// string VALUE otherwise: the checkpoint's own parser (tokenizer_config.json response_template, value_parser
// json with allow_non_json and no strip). Names are attribute values: the template escapes & " ' < > as
// entities, which are decoded. A constrained request's strict tool (glimmer_grammar.h) says how each value was
// written: a raw string, or JSON, whose strings may hold `</atem:parameter>`. A null `contract`, or one that
// declares no tools, accepts any valid name; otherwise the name must be declared, or be a declared tool's name with
// a suffix the model added (`Read.Read`, `Read.call`), which is returned as the declared name unless declared tools
// share the `Read.` namespace.
[[nodiscard]] GlimmerToolCallParse parse_glimmer_tool_calls(std::string_view body,
                                                            const ToolCallOutputContract* contract,
                                                            std::size_t max_tool_name_length);

// One request's generated tokens to channels and tool calls. Copyable: the output session previews a
// round on a copy and keeps it only when the round commits.
class GlimmerOutputDecoder final : public FramedOutputDecoder {
public:
    // `prompt` is the whole prompt; its tail decides where the reply starts: after `<|start|>assistant`
    // (a new turn: the model writes the header), inside an assistant message's body (a continued
    // message), between messages, or outside any assistant message (a raw prompt: all text is content
    // until the model opens a message). `tools` null: tool messages stay content text (no tools
    // declared, or tool_choice none). `preserve_special`: special tokens other than the format's own
    // control tokens are published as their text.
    GlimmerOutputDecoder(std::shared_ptr<const Tokenizer> tokenizer, std::span<const TokenId> prompt,
                         std::shared_ptr<const ToolCallOutputContract> tools,
                         std::size_t max_tool_name_length, bool preserve_special);

    GlimmerOutputDecoder(const GlimmerOutputDecoder&)            = default;
    GlimmerOutputDecoder& operator=(const GlimmerOutputDecoder&) = default;

    [[nodiscard]] std::unique_ptr<FramedOutputDecoder> clone() const override {
        return std::make_unique<GlimmerOutputDecoder>(*this);
    }
    // One generated token. A stop token is not fed: finish() closes the message it ends.
    void feed(TokenId token, std::vector<GlimmerSegment>& out) override;
    // Whether the next body token is reasoning (the open message is addressed to self).
    [[nodiscard]] bool in_reasoning() const noexcept override;
    // Whether a tool message has been opened (its call is held until the turn ends).
    [[nodiscard]] bool in_tool_region() const noexcept { return tool_seen_; }

    using Terminal = FramedOutputTerminal;
    // The turn ended (a stop token, a stop string, a limit). The open message is closed: a tool message
    // is parsed like one closed by `<|eom|>`, so one cut by a limit keeps its calls only when every invoke
    // in it closed, and is content text otherwise. Returns the held text and every structured call.
    [[nodiscard]] Terminal finish() override;

private:
    enum class Phase : std::uint8_t { Text, Between, Header, Body };
    enum class Kind : std::uint8_t { Reasoning, Visible, Tool };

    void open_header(std::string seed);
    void enter_body();
    void close_message(std::vector<GlimmerSegment>& out);
    void emit(OutputChannel channel, std::string_view bytes, std::vector<GlimmerSegment>& out);
    void flush_utf8(std::vector<GlimmerSegment>& out);
    void publish(OutputChannel channel, std::string text, std::vector<GlimmerSegment>& out);

    std::shared_ptr<const Tokenizer> tokenizer_;
    std::shared_ptr<const ToolCallOutputContract> tools_;
    GlimmerControlTokens control_;
    std::size_t max_tool_name_length_ = 0;
    bool preserve_special_            = false;

    Phase phase_ = Phase::Text;
    Kind kind_   = Kind::Visible;
    // Append-only text whose copies share one buffer, so the session's per-round copy of this decoder does
    // not copy a long tool message. A copy that appends past another's length first cuts the buffer back to
    // its own length: only one copy appends at a time (the previewed round's), and a discarded preview's
    // bytes lie past every other copy's length.
    class SharedText {
    public:
        void append(std::string_view bytes);
        [[nodiscard]] std::string_view view() const noexcept {
            return buffer_ ? std::string_view(*buffer_).substr(0, size_) : std::string_view{};
        }
        void reset() noexcept {
            buffer_.reset();
            size_ = 0;
        }

    private:
        std::shared_ptr<std::string> buffer_;
        std::size_t size_ = 0;
    };

    std::string header_;   // after <|start|>, up to <|message|>
    SharedText tool_body_; // the open tool message's body
    std::string utf8_pending_;
    OutputChannel utf8_channel_ = OutputChannel::Content;
    // Per channel: whether text was published, and whether the open message has published any yet
    // (the blank line between messages goes before a message's first byte).
    bool channel_written_[2]  = {false, false};
    bool message_written_     = false;
    bool tool_seen_           = false;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

} // namespace ninfer::models::qwen3_5::frontend
