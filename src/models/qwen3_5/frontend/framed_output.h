#pragma once

// Written for NInfer-3090. Output formats framed by control tokens rather than by text markers: Muse Glimmer's
// messages (glimmer_output.h) and Mistral 5's [THINK]/[TOOL_CALLS] (mistral_output.h). The output session runs one
// of these decoders in place of its `</think>` scan and Qwen tool-call parser: it previews each round on a copy
// (clone) and keeps the copy only when the round commits.

#include "models/qwen3_5/frontend/tokenizer.h"
#include "ninfer/types.h"

#include <memory>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

// Text a decoder publishes, in order: consecutive segments of one channel may be merged by the caller.
struct OutputSegment {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// What the decoder held when the turn ended, and every structured call of the turn.
struct FramedOutputTerminal {
    std::vector<OutputSegment> segments;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

class FramedOutputDecoder {
public:
    virtual ~FramedOutputDecoder() = default;

    // A copy for a previewed round.
    [[nodiscard]] virtual std::unique_ptr<FramedOutputDecoder> clone() const = 0;
    // One generated token. A stop token is not fed: finish() ends the turn it ends.
    virtual void feed(TokenId token, std::vector<OutputSegment>& out) = 0;
    // Whether the next text token is reasoning.
    [[nodiscard]] virtual bool in_reasoning() const noexcept = 0;
    // The turn ended (a stop token, a stop string, a limit): the held text and every structured call.
    [[nodiscard]] virtual FramedOutputTerminal finish() = 0;

protected:
    FramedOutputDecoder()                                      = default;
    FramedOutputDecoder(const FramedOutputDecoder&)            = default;
    FramedOutputDecoder& operator=(const FramedOutputDecoder&) = default;
};

// The complete code points at the front of `pending`, which are removed from it; an invalid byte becomes U+FFFD
// (one per maximal subpart) and an incomplete trailing sequence stays in `pending`.
[[nodiscard]] std::string take_complete_utf8(std::string& pending);

} // namespace ninfer::models::qwen3_5::frontend
