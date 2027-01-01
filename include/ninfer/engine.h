#pragma once

#include "ninfer/types.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer {

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept;

    // Blocks until a Streaming request starts or is refused, for at most `limit`. Consumes nothing:
    // wait() still delivers every event, or the refusal.
    [[nodiscard]] GenerationStartState
    wait_for_start(std::chrono::milliseconds limit, const CancellationView& cancellation = {}) const;

    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

// What Engine::flush_context_store did.
struct ContextStoreFlushReport {
    std::uint64_t written = 0;  // conversations written to the store during the flush
    std::uint64_t unsaved = 0;  // retained conversations still not stored when it ended
    bool uploaded         = true; // the bucket's upload queue drained (true without a bucket)
    double seconds        = 0.0;
};

// Receives the logits of each scored target from Engine::score_tokens in the Decode phase.
// `position` is the target's index i in [first_target, tokens.size()); `logits` are the FP32
// values of the BF16 logits that predict it, over the public token domain [0, public tokens). Rows
// arrive in position order, each exactly once, on the Engine's scoring thread while score_tokens
// blocks; the span is valid only during the call. An exception from row() aborts the scoring
// call and is rethrown by score_tokens. row() must not call back into the Engine (score, submit,
// cancel or anything else): it runs inside the scoring call, which holds the Engine's thread.
class ScoreRowSink {
public:
    virtual ~ScoreRowSink()                                                 = default;
    virtual void row(std::int64_t position, std::span<const float> logits) = 0;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;

    // Raw token input is retained for repeatable correctness and performance measurement.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;

    // Artifact-tokenizer raw-text encoding. No chat template or implicit special token is added.
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;

    // Returns log p(tokens[i] | tokens[0..i)) for i in [first_target,tokens.size()).
    [[nodiscard]] std::vector<float> score_tokens(std::vector<TokenId> tokens,
                                                  std::uint32_t first_target);
    // The same, through the phase `options` selects (see ScoringOptions). With the Decode phase a
    // non-null sink receives every target's logits as well. The two-argument form is the Prefill
    // phase without a sink. Throws std::invalid_argument for a window outside its domain, a Decode
    // window wider than EngineOptions::scoring_decode_window, or a sink with the Prefill phase.
    [[nodiscard]] std::vector<float> score_tokens(std::vector<TokenId> tokens,
                                                  std::uint32_t first_target,
                                                  const ScoringOptions& options,
                                                  ScoreRowSink* sink);

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    // Establishes queue membership synchronously with a fixed output consumer mode. Destroying an
    // unconsumed handle cancels its request; wait() owns result consumption and may run
    // independently from GPU execution. Streaming mode requires a non-null sink in wait() and
    // publishes one exact GenerationStart before output deltas; Aggregate mode requires a null
    // sink. Observation options request protocol-neutral publication facts without changing the
    // execution request.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputConsumerMode consumer_mode                       = OutputConsumerMode::Aggregate,
           GenerationObservationOptions observation               = {},
           std::chrono::steady_clock::time_point pending_deadline = {});

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] LoadSummary load_summary() const;
    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    // Prepares what the first constrained tool call would otherwise wait about two seconds for.
    // Host work only, safe beside requests; a model whose tool calls use no grammar returns at once.
    void warm_tool_grammar() const;
    [[nodiscard]] bool is_available() const;
    // The Engine failed Engine-wide and never recovers: only constructing it again serves requests.
    [[nodiscard]] bool has_failed() const;

    // Model residency (EngineOptions::suspend; throws std::invalid_argument when it is off). A
    // suspend gives the model's device memory back to the GPU while the Engine is idle and refuses
    // (RequestError Overloaded) otherwise, also when the model is already suspended and the call
    // would only change `auto_resume`; it never cancels work. A resume maps the memory again at
    // the same addresses and restores weights and retained state. A generation request that
    // arrives while suspended resumes the model first, unless `auto_resume` is false (then it fails
    // as Unavailable). `auto_resume` left empty takes EngineOptions::suspend.auto_resume.
    ResidencyStatus suspend(std::optional<bool> auto_resume = std::nullopt);
    ResidencyStatus resume();
    [[nodiscard]] ResidencyStatus residency() const;

    // Writes every retained conversation the context store does not hold as it is now, then
    // uploads whatever waits for the bucket, within `budget`, while the Engine keeps serving: for
    // a gateway about to drain the box or move conversations to another. Conversations are
    // written one a second between units, as idle writes are. Throws std::invalid_argument
    // without a context store.
    ContextStoreFlushReport flush_context_store(std::chrono::milliseconds budget);

    void reset_memory_peaks() noexcept;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

// Whether the model in `artifact` takes video input once loaded with vision (LoadSummary::takes_video), read from
// the artifact without loading it, for discovery that answers before a load. False for Inkling-2.
[[nodiscard]] bool artifact_takes_video(const std::filesystem::path& artifact) noexcept;

// Whether the model in `artifact` can be suspended (EngineOptions::suspend), read from the artifact without loading it.
// True for an artifact it cannot read: loading it says what is wrong.
[[nodiscard]] bool artifact_supports_suspend(const std::filesystem::path& artifact) noexcept;

// The lanes (EngineOptions::max_concurrency) a front end should ask for when its user names none, read from the artifact
// without loading it: 4 for NemoChonk, which batches decode across lanes; 1 for every other model, and for an
// artifact it cannot read.
[[nodiscard]] std::uint32_t artifact_default_max_concurrency(const std::filesystem::path& artifact) noexcept;

// The MTP drafts a round a server should ask for when its user names no speculation (SpeculativeOptions with
// backend_by_default), read from the artifact without loading it: 2 for NemoChonk serving one request at a time, when the
// artifact has its MTP layer; 0 (none) otherwise, for every other model, and for an artifact it cannot read.
[[nodiscard]] std::uint32_t artifact_default_mtp_drafts(const std::filesystem::path& artifact, std::uint32_t max_concurrency) noexcept;

} // namespace ninfer
