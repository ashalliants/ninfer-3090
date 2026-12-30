#pragma once

// Written for NInfer-3090. Constrained output for Muse Glimmer 1.5: a JSON, grammar, choice or regex answer, and
// constrained tool calls (docs/maintainer/glimmer-model.md, "Constrained output").
//
// The grammar covers the whole reply, message frame included (glimmer_output.h describes the format), so one
// matcher follows the reasoning, the headers and the answer, and a speculative round may cross from one into the
// next. The frame is made of control tokens, which carry no text. The grammar's vocabulary gives each a marker
// string starting with the byte 0xFF. That byte occurs in no UTF-8 text, so no reasoning, answer or argument can
// reach a control token, and only the frame's own rules name one.

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_contract.h"
#include "ninfer/types.h"
#include "text/grammar.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

// Puts the frame's markers into the grammar vocabulary (an empty entry forbids its token) and forbids the ordinary
// tokens that contain the byte 0xFF. Returns the marked ids, for text::GrammarCompiler's frame tokens.
[[nodiscard]] std::vector<TokenId> mark_glimmer_frame(const Tokenizer& tokenizer,
                                                      std::vector<std::string>& vocabulary);

// Where a prompt leaves the reply.
enum class GlimmerReplyStart : std::uint8_t {
    Message, // after `<|start|>assistant`: the model writes the header, and any reasoning first
    Text,    // inside an answer's body, or a raw prompt with no message at all: text follows
    Other,   // inside a header, a reasoning or tool message, or between messages
};

[[nodiscard]] GlimmerReplyStart glimmer_reply_start(const Tokenizer& tokenizer, std::span<const TokenId> prompt);

// The matcher of one request. `tools` null: no tool may be called. `body`: the answer's constraint, beside which
// `tools` leaves the model the choice between the answer and calls, unless they are required. `continuation`: the
// answer's text the prompt already holds (GlimmerReplyStart::Text only). Throws RequestError for a constraint that
// does not compile or does not fit the start.
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_glimmer_grammar(text::GrammarCompiler& compiler, GlimmerReplyStart start,
                        const ToolCallOutputContract* tools, const std::optional<OutputConstraint>& body,
                        std::string_view continuation);

} // namespace ninfer::models::qwen3_5::frontend
