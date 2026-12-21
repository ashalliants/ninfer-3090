#pragma once
#include "ninfer/types.h"
#include "runtime/contract/request.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::text {
class GrammarSession;
}

namespace ninfer::models::qwen3_5 {
namespace frontend {
class Tokenizer;
class FramedOutputDecoder;
struct ToolCallOutputContract;
} // namespace frontend
class Frontend;

// One round's published text, in order: a delta per channel transition. Qwen's `</think>` makes at most
// one transition a round; Muse Glimmer's messages (and Mistral 5's markers) can make several (a reasoning message, an update, more
// reasoning) when a round accepts many tokens.
class PublishedOutput {
public:
    using iterator       = std::vector<OutputDelta>::iterator;
    using const_iterator = std::vector<OutputDelta>::const_iterator;

    PublishedOutput()                                  = default;
    PublishedOutput(const PublishedOutput&)            = default;
    PublishedOutput& operator=(const PublishedOutput&) = default;
    PublishedOutput(PublishedOutput&& other) noexcept;
    PublishedOutput& operator=(PublishedOutput&& other) noexcept;

    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }

    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }

    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }

    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }

    [[nodiscard]] iterator end() noexcept { return values_.end(); }

    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }

    [[nodiscard]] OutputDelta& back() noexcept { return values_.back(); }

    [[nodiscard]] const OutputDelta& back() const noexcept { return values_.back(); }

    void clear() noexcept;
    void push_back(OutputDelta value);

private:
    std::vector<OutputDelta> values_;
};

class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview();
    [[nodiscard]] bool constrained() const noexcept;
    void observe_constraint(bool timings, double prepare_seconds) noexcept;
    void constraint_uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const;
    [[nodiscard]] std::uint32_t grammar_masks(std::span<const TokenId> drafts,
                                              std::span<std::uint32_t> words);
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept;
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    class Impl;
    OutputSession(std::shared_ptr<const frontend::Tokenizer> tokenizer, StopPolicy policy,
                  OutputOptions output, bool starts_in_reasoning, ThinkingControlOptions thinking,
                  std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
                  std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output,
                  std::unique_ptr<text::GrammarSession> grammar = {},
                  std::string_view continuation = {}, bool combined = false,
                  std::unique_ptr<frontend::FramedOutputDecoder> framed = {});
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
    friend class OutputSessionTestAccess;
};

// Tests only: an output session over a tokenizer without a Frontend. `format` Glimmer or Mistral selects Muse
// Glimmer's message decoder (glimmer_output.h) or Mistral 5's (mistral_output.h), built over `prompt`, `tools`
// and `output` (raw output gets none, as from the Frontend); Qwen is the `</think>` session, with `tools` its
// tool-call contract.
class OutputSessionTestAccess {
public:
    enum class Format : std::uint8_t { Qwen, Glimmer, Mistral };

    [[nodiscard]] static OutputSession
    make(std::shared_ptr<const frontend::Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
         std::span<const TokenId> prompt, std::shared_ptr<const frontend::ToolCallOutputContract> tools,
         Format format, ThinkingControlOptions thinking = {});
};

} // namespace ninfer::models::qwen3_5
