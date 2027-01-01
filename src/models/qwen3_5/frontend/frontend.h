#pragma once

#include "ninfer/types.h"
#include "models/qwen3_5/frontend/graft.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/registry.h"
#include "runtime/contract/request.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5 {

[[nodiscard]] ModelSamplingDefaults default_sampling(Architecture architecture);

struct FrontendOptions {
    std::filesystem::path chat_template_path;
    std::size_t grammar_cache_bytes        = 256ULL * 1024 * 1024;
    Architecture architecture              = Architecture::Qwen3_5;
    bool vision_enabled                    = true;
    std::uint32_t max_context              = 2'048;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    // Largest merged-token count one media item may occupy; larger media is downscaled at
    // preprocessing instead of being rejected. Zero leaves the artifact's pixel ceilings.
    std::uint32_t vision_max_merged_tokens = 16384;
    // Hidden prompt prefixes a request may select through PromptOptions::graft.
    std::vector<PromptGraft> grafts;
    // Names a request may select through PromptOptions::graft that name a control vector rather
    // than a prompt (every --graft of Qwen3.8-Flash-Next; a GGUF --graft of a dense model): a
    // request's selection becomes PreparedPromptData::steering, the name's index here. Disjoint
    // from `grafts`' names. PromptOptions::graft names one entry of either list, or one of each
    // joined by '+' (a prompt graft other than prefill_kv cannot be combined with a vector).
    std::vector<std::string> steering_names;
    // The loaded LoRA adapters' names in slot order (EngineOptions::loras): a request's
    // PromptOptions::lora becomes PreparedPromptData::lora, the name's index here.
    std::vector<std::string> lora_names;
    // Build each prepared prompt's n-gram copy index, sized from max_context, over its tokens and
    // the de-numbered runs of its tool results, on the preparing thread.
    bool ngram_index = false;
};

struct FrontendResources;
struct PreparedPromptData;
class Frontend;
class FrontendTestAccess;
class PreparedPromptAccess;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class FrontendTestAccess;
    friend class PreparedPromptAccess;
};

class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    // The raw bytes the artifact tokenizer decodes one vocabulary token to (not necessarily valid
    // UTF-8 alone). Special tokens keep their text. Throws on an id outside the vocabulary.
    [[nodiscard]] std::string token_bytes(TokenId token) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output                       = {},
                        const ThinkingControlOptions& thinking            = {},
                        const std::optional<OutputConstraint>& constraint = {},
                        const ToolChoice& tool_choice                     = {}) const;
    // Compiles the tool grammar's shared rules, which the first constrained tool request otherwise
    // waits about two seconds for; later tool lists reuse them. Safe beside requests. Does
    // nothing for the token-framed formats, whose free tool calls use no grammar.
    void warm_tool_grammar() const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    [[nodiscard]] const std::vector<PromptGraft>& grafts() const noexcept;
    [[nodiscard]] std::uint32_t thinking_control_token_count() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    // make_output_session for the token-framed formats, Muse Glimmer (Architecture::Glimmer) and Mistral 5
    // (Architecture::NemoChonk): the format's decoder (framed_output.h). `policy` is `caller_stop` merged with the
    // model's own stops. Mistral 5 takes no constraints.
    [[nodiscard]] OutputSession
    make_framed_output_session(const PreparedPrompt& prompt, StopPolicy policy, const StopPolicy& caller_stop,
                               const OutputOptions& output,
                               const ThinkingControlOptions& thinking,
                               const std::optional<OutputConstraint>& constraint,
                               const ToolChoice& tool_choice) const;
    std::shared_ptr<const Impl> impl_;

    friend class FrontendTestAccess;
    friend Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);

} // namespace ninfer::models::qwen3_5
