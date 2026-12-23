#include "ninfer/engine.h"
#include "ninfer/kv_format.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include "models/qwen3_5/program/lossy/lossy_flow.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/compaction/summary_strategy.h"
#include "runtime/engine/context_store/store_memory.h"
#include "runtime/engine/context_store/store_writer_room.h"
#include "runtime/engine/context_store_binding.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/host_cache.h"
#include "runtime/engine/inkling2_core.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/model_program.h"
#include "runtime/engine/validate_options.h"
#include "runtime/engine/dsv4_instance.h"
#include "runtime/engine/nemochonk_instance.h"
#include "runtime/engine/nemochonk_plan.h"
#include "runtime/engine/nanbeige_instance.h"
#include "runtime/engine/qwen4_exp_instance.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer {
namespace {

DeviceContext initialize_device(const EngineOptions& options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    if (options.devices.empty()) {
        DeviceContext device(options.device);
        phase.complete();
        return device;
    }
#ifdef _WIN32
    // Multi-GPU execution is a Linux feature. Repeating one device id still works on Windows, which
    // exercises the whole stage path on a single card.
    for (const int id : options.devices) {
        if (id != options.devices.front()) {
            throw std::invalid_argument(
                "multi-GPU execution is supported on Linux only; repeat one device id "
                "(for example --devices 0,0) to test the pipeline on a single GPU");
        }
    }
#endif
    DeviceContext device{std::span<const int>(options.devices)};
    phase.complete();
    return device;
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options,
                                                        std::optional<float> relaxed_drafting) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling, relaxed_drafting);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.execution.logprobs_top_k          = options.execution.logprobs_top_k;
    if (const auto top_k = options.execution.logprobs_top_k) {
        if (*top_k > kMaxLogprobsTopK) {
            throw std::invalid_argument("logprobs_top_k must be at most " +
                                        std::to_string(kMaxLogprobsTopK));
        }
        if (options.execution.thinking.budget ||
            options.execution.thinking.loop != ReasoningLoopAction::Off) {
            // The Engine inserts control tokens when a thinking budget or loop guard closes the
            // reasoning; no model distribution produced them, so they have no log-probability.
            throw RequestError(
                RequestErrorKind::LogprobsNotSupported,
                "logprobs cannot be combined with a thinking budget or a reasoning-loop guard");
        }
    }
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = options.constraint;
    resolved.tool_choice                       = std::move(options.tool_choice);
    return resolved;
}

std::string context_capacity_error(std::size_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

// The summary strategy's reuse probe waits at most this long for the worker to answer it between
// cycles: a decode cycle is far shorter, a prefill step (about 1.5 s at chunk 4096) longer. An
// unanswered probe counts as warm and as a timeout (docs/maintainer/lossy-long-prefill.md,
// "Alternative strategy").
constexpr std::chrono::milliseconds kSummaryProbeWait{250};

// What the writer thread may hold (the queue's own limits and the RAM budget) is one rule, shared
// by the question asked before an export and the queue itself: context_store/store_writer_room.h.
using runtime::StoreWrite;
// The writer keeps the buffer of the last image it wrote for the next export: a fresh one of a
// session's size is several hundred ms of page faults on the Engine worker (690 ms for 1.6 GB on a
// Linux RTX 3090 box, against 90 ms to copy into one already mapped). One buffer, at most this
// large, released once the writer has been idle this long.
constexpr std::size_t kMaximumSpareExportBytes = std::size_t{8} << 30U;
constexpr auto kSpareExportBufferIdle          = std::chrono::seconds(30);

// The store keeps up to this share of the volume's free space when no limit is configured.
constexpr std::uint64_t kAutomaticStoreShareDivisor = 2;
constexpr std::uint64_t kFallbackStoreBytes         = std::uint64_t{64} << 30U;

std::uint64_t directory_bytes(const std::filesystem::path& directory) noexcept {
    std::uint64_t total = 0;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator it(directory, error), end;
         !error && it != end; it.increment(error)) {
        std::error_code size_error;
        if (it->is_regular_file(size_error)) {
            const auto size = it->file_size(size_error);
            if (!size_error) { total += size; }
        }
    }
    return total;
}

} // namespace

class PreparedPrompt::Impl {
public:
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         models::qwen3_5::PreparedPrompt prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}
    // An Inkling-2 prompt (its own frontend's); `value` stays empty.
    explicit Impl(models::inkling2::PreparedPrompt prepared)
        : summary(prepared.summary), prepare(prepared.stats),
          sampling_mode(prepared.thinking ? SamplingMode::Thinking : SamplingMode::NonThinking),
          inkling2(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    models::qwen3_5::PreparedPrompt value;
    std::optional<models::inkling2::PreparedPrompt> inkling2;
    // Summary strategy: what it did for this prompt (summary_strategy.h); unset when it did not
    // look at it (off, or too short to probe).
    std::optional<runtime::compaction::SummaryRecord> summary_record;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
        virtual std::optional<std::uint32_t> effective_thinking_budget() const noexcept       = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

        std::optional<std::uint32_t> effective_thinking_budget() const noexcept override {
            return submission_.effective_thinking_budget();
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

    [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept {
        return state_->effective_thinking_budget();
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

std::optional<std::uint32_t> GenerationHandle::effective_thinking_budget() const noexcept {
    return impl_ != nullptr ? impl_->effective_thinking_budget() : std::nullopt;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

namespace {
using runtime::ModelProgram;

// Inkling-2 keeps its context cache in its own host pool (Inkling2Core, "Prefix reuse"), sized by host_capacity_bytes
// alone: the slot count and the Qwen host tier's other knobs have nothing to size there, so setting one is refused
// (before normalization fills the slot count in).
EngineOptions refuse_inkling2_cache_tiers(EngineOptions options, ModelProgram program) {
    if (program != ModelProgram::Inkling2) { return options; }
    const ContextCacheOptions defaults;
    const auto& cache = options.context_cache;
    std::string set;
    for (const auto& [name, is_set] : {std::pair{"device_state_slots", cache.device_state_slots.has_value()},
                                       std::pair{"auto_host_cache", cache.auto_host_cache},
                                       std::pair{"host_pause_reserve_bytes", cache.host_pause_reserve_bytes != 0},
                                       std::pair{"host_cache_reserve_bytes", cache.host_cache_reserve_bytes != defaults.host_cache_reserve_bytes},
                                       std::pair{"host_cache_max_bytes", cache.host_cache_max_bytes.has_value()},
                                       std::pair{"host_cache_percent", cache.host_cache_percent.has_value()}}) {
        if (is_set) { set += std::string(set.empty() ? "" : ", ") + name; }
    }
    if (!set.empty()) {
        throw std::invalid_argument("Inkling-2 sizes its context cache with --host-context-mib only: no state slots or other host cache options (" +
                                    set + ")");
    }
    return options;
}

// DSpark's own options (and --mtp-batch-drafts) are refused off their route, not ignored. This runs before normalize_engine_options, which clears
// a CausalScoring Engine's speculative options: those values would otherwise vanish without a refusal there too.
EngineOptions refuse_off_route_dspark_options(EngineOptions options, ModelProgram program) {
    const auto& spec = options.speculative;
    // MTP drafts by batch width shape generation rounds only; scoring would clear the setting below.
    if (options.purpose != EnginePurpose::Generation && mtp_batch_drafts_requested(spec)) {
        throw std::invalid_argument("--mtp-batch-drafts applies to generation with --spec mtp only");
    }
    // A DFlash2 release directory serves Inkling-2 and Qwen4 generation only (scoring would clear it below).
    if (!spec.draft_model.empty() &&
        !(options.purpose == EnginePurpose::Generation && spec.backend == SpeculativeBackend::DFlash2 &&
          runtime::model_traits(program).draft_model)) {
        throw std::invalid_argument("--draft-model applies to Inkling-2 or Qwen4 generation with --spec dflash2 only");
    }
    if (!spec.dspark_window_explicit && spec.draft_min_p == 0.0F && !spec.dspark_adaptive) { return options; }
    const bool inkling2 = program == ModelProgram::Inkling2;
    // Qwen4 reads --draft-min-p (and ignores --dspark-adaptive, which shapes DSpark's rounds; set by default).
    const bool on_route = options.purpose == EnginePurpose::Generation && is_block_drafter(spec) && (inkling2 || !spec.draft_model.empty());
    if ((!on_route || !inkling2) && spec.dspark_window_explicit) {
        throw std::invalid_argument("--dspark-window applies to Inkling-2 generation with --spec dspark only");
    }
    if (!on_route) {
        throw std::invalid_argument("--draft-min-p and --dspark-adaptive apply to Inkling-2 generation with --spec dspark only");
    }
    return options;
}
// --draft-tree on is refused, not ignored, off the one route that builds draft trees: generation on the Qwen3.5
// Program with --spec dflash2 (its planner then refuses a model or setup other than Muse Glimmer's, see
// draft_tree_enabled). Like the check above, this runs before normalize_engine_options clears a scoring Engine's
// speculative options.
EngineOptions refuse_off_route_draft_tree(EngineOptions options, ModelProgram program) {
    if (options.speculative.draft_tree != SpeculativeOptions::DraftTree::On) { return options; }
    if (options.purpose != EnginePurpose::Generation || options.speculative.backend != SpeculativeBackend::DFlash2 ||
        program != ModelProgram::Qwen3_5) {
        throw std::invalid_argument("--draft-tree on needs Muse Glimmer generation with --spec dflash2");
    }
    return options;
}

EngineOptions prepare_options(EngineOptions options, ModelProgram program) {
    options = refuse_inkling2_cache_tiers(std::move(options), program);
    options = refuse_off_route_dspark_options(std::move(options), program);
    options = refuse_off_route_draft_tree(std::move(options), program);
    return runtime::normalize_engine_options(std::move(options), program);
}
} // namespace

class Engine::Impl {
public:
    using GenerationCore = runtime::EngineCore<runtime::ModelInstance>;
    using ScoringCore    = runtime::CausalScoreCore<runtime::ModelInstance>;
    // Qwen3.8-Flash-Next: the common core over its own Program.
    using Qwen4ExpCore = runtime::EngineCore<runtime::Qwen4ExpInstance>;
    // Lossy long-prompt prefill: the Qwen3.5 Program runs it; qwen4_exp refuses the option at
    // startup. Usage counts prompt_tokens from the client's prepared prompt (PromptSummary) and
    // cached tokens in its terms (RequestBasePlan::reported_frontier), whatever the Program kept.
    static_assert(GenerationCore::kLossyCapable,
                  "the Qwen3.5 Program must provide the lossy prefill contract the Engine uses");
    static_assert(!Qwen4ExpCore::kLossyCapable);
    // Token log-probabilities: the Qwen3.5 and qwen4_exp Programs carry them.
    static_assert(GenerationCore::kLogprobsCapable);
    static_assert(Qwen4ExpCore::kLogprobsCapable);
    // Inkling-2: its own core and frontend (runtime/engine/inkling2_core.h).
    using Inkling2Core = runtime::Inkling2Core;
    // DeepSeek-V4.1-Flash: the common core over its own (minimal) Program; neither is provided.
    using Dsv4Core = runtime::EngineCore<runtime::Dsv4Instance>;
    static_assert(!Dsv4Core::kLossyCapable);
    static_assert(!Dsv4Core::kLogprobsCapable);
    // NemoChonk: the common core over DeepSeek-V4's Program (its own batched forward, one to eight lanes).
    using NemochonkCore = runtime::EngineCore<runtime::NemochonkInstance>;
    static_assert(!NemochonkCore::kLossyCapable);
    static_assert(!NemochonkCore::kLogprobsCapable);
    // Nanbeige: the common core over its minimal Program; neither lossy prefill nor logprobs.
    using NanbeigeCore = runtime::EngineCore<runtime::NanbeigeInstance>;
    static_assert(!NanbeigeCore::kLossyCapable);
    static_assert(!NanbeigeCore::kLogprobsCapable);
    using Core = std::variant<std::monostate, std::unique_ptr<GenerationCore>,
                              std::unique_ptr<ScoringCore>, std::unique_ptr<Qwen4ExpCore>,
                              std::unique_ptr<Inkling2Core>, std::unique_ptr<Dsv4Core>,
                              std::unique_ptr<NemochonkCore>, std::unique_ptr<NanbeigeCore>>;

    explicit Impl(EngineOptions engine_options)
        : program(runtime::identify_model_program(engine_options.artifact_path)),
          options(prepare_options(std::move(engine_options), program)),
          device(initialize_device(options)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        if (options.dense_q8 != DenseQ8::Off && program != ModelProgram::Inkling2) {
            throw std::invalid_argument("--dense-q8 re-encodes Inkling-2's dense weights; this model has its own weight options");
        }
        if (options.experts_mxfp8 != ExpertsMxfp8::Auto && program != ModelProgram::Inkling2) {
            throw std::invalid_argument("--mxfp8-experts selects how Inkling-2 holds its BF16 experts; this model has its own weight options");
        }
        if (!options.speculative.draft_model.empty() && !runtime::model_traits(program).draft_model) {
            throw std::invalid_argument("--draft-model is Inkling-2's or Qwen4's DFlash2 drafter; this model's DFlash2 drafter is in its artifact");
        }
        if (!options.split_attention && program != ModelProgram::Inkling2) {
            throw std::invalid_argument("--no-split-attention selects Inkling-2's attention kernel; this model has its own");
        }
        if (program == ModelProgram::Inkling2 && (options.kv_cache != KvCacheStorage::BFloat16 || options.kv_cache_explicit)) {
            // Opt-in, lossy: the global visits' rings in a low-bit coding (int8, rk8v4, rk4v4), the sliding ones FP16.
            const bool lowbit = options.kv_cache == KvCacheStorage::Int8Group64 || options.kv_cache == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
                                options.kv_cache == KvCacheStorage::RotatedLloyd4KeyInt4Value;
            if (!lowbit || options.kv_rings == KvRings::FP32) {
                throw std::invalid_argument("--kv-dtype: Inkling-2 takes fp16 (default), fp32, or the opt-in lossy global rings int8, rk8v4 or rk4v4");
            }
        }
        // KV value centring on Inkling-2 centres the int4 values of its rk8v4 and rk4v4 global rings; elsewhere a
        // means file would be read for nothing.
        if (program == ModelProgram::Inkling2 && options.kv_value_means != "auto" && options.kv_value_means != "off" &&
            options.kv_cache != KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 && options.kv_cache != KvCacheStorage::RotatedLloyd4KeyInt4Value) {
            throw std::invalid_argument("--kv-value-means FILE centres int4 KV values: Inkling-2 needs --kv-dtype rk8v4 or rk4v4");
        }
        if (options.prefill_math != PrefillMath::Default && program != ModelProgram::Inkling2) {
            throw std::invalid_argument("--prefill-math selects Inkling-2's prefill arithmetic; this model has its own prefill options");
        }
        if (options.kv_rings != KvRings::Default && program != ModelProgram::Inkling2) {
            throw std::invalid_argument("--kv-dtype fp16|fp32 are Inkling-2's KV ring forms; this model takes " + kv_format_names());
        }
        if (!options.kv_layers.empty() && program != ModelProgram::Qwen3_5) {
            throw std::invalid_argument("--kv-dtype: a per-layer KV spec (e.g. rk4v4x8,int8x8) is for Qwen3.5-family models; this model takes one KV dtype");
        }
        switch (program) {
        case ModelProgram::Qwen4Exp: construct_qwen4_exp(); return;
        case ModelProgram::Inkling2: construct_inkling2(); return;
        case ModelProgram::Dsv4: construct_dsv4(); return;
        case ModelProgram::NemoChonk: construct_nemochonk(); return;
        case ModelProgram::Nanbeige: construct_nanbeige(); return;
        case ModelProgram::Qwen3_5: construct_qwen3_5(); return;
        }
    }

    void construct_qwen3_5() {
        auto constructed    = runtime::construct_model(options, device);
        active              = std::move(constructed.instance);
        load                = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults   = active->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        if (options.purpose == EnginePurpose::CausalScoring) {
            core = std::make_unique<ScoringCore>(*active, device);
        } else {
            auto generation = std::make_unique<GenerationCore>(
                *active, device, options, std::move(constructed.context_cost));
            if (options.context_store.enabled()) {
                if (!options.context_cache.enabled) {
                    throw std::invalid_argument(
                        "the context store requires the context cache to be enabled");
                }
                if (active->program->physical_usage().capacity.host_bytes == 0) {
                    throw std::invalid_argument(
                        "the context store restores sessions into the Host context cache; give it "
                        "a nonzero Host budget (--host-context-mib or --auto-host-cache)");
                }
                attach_context_store(*generation);
            }
            core = std::move(generation);
            if (store) { restore_from_store(); }
        }
        finalize_phase.complete();
    }

    ~Impl() noexcept {
        device.bind_to_current_thread_noexcept();
        // Queued writes are older than what the final flush writes: drain them first, so none
        // lands after it and replaces a newer image.
        if (store) {
            const auto deadline =
                std::chrono::steady_clock::now() + options.context_store.flush_budget;
            stop_writer(deadline);
            flush_context_store(deadline);
            // Everything written is queued for upload by now (the writer is stopped, so nothing
            // else is written); give the uploads their budget.
            (void)store->flush_remote(std::chrono::steady_clock::now() +
                                          options.context_store.remote_flush_budget,
                                      true);
            // Then cut the bucket off before the core goes: a request-time listing or fetch
            // still running on its readers fails at once, so joining them does not wait out a
            // stalled transfer. The store is not used for the bucket after this.
            if (options.context_store.remote) { options.context_store.remote->interrupt(); }
        }
        core.emplace<std::monostate>();
        try {
            device.synchronize();
        } catch (...) {}
    }

    // Adds the context store's counters to a RuntimeStats snapshot (zero when it is off).
    void add_store_stats(RuntimeStats& out) const {
        if (!store) { return; }
        const runtime::ContextStore::Stats s = store->stats();
        out.context_store_images          = s.images;
        out.context_store_used_bytes      = s.used_bytes;
        out.context_store_logical_bytes   = s.logical_bytes;
        out.context_store_shared_bytes    = s.shared_bytes;
        out.context_store_writes          = s.puts;
        out.context_store_write_failures  = s.put_failures;
        out.context_store_dropped         = store_dropped.load(std::memory_order_relaxed);
        out.context_store_bytes_written   = s.bytes_written;
        out.context_store_bytes_stored    = s.bytes_stored;
        out.context_store_bytes_reused    = s.bytes_reused;
        out.context_store_evicted         = s.evicted_for_space + s.expired + s.superseded;
        out.context_store_corrupt         = s.corrupt_removed;
        out.context_store_corrupt_startup  = s.corrupt_startup;
        out.context_store_corrupt_manifest = s.corrupt_manifest;
        out.context_store_corrupt_chunk    = s.corrupt_chunk;
        out.context_store_corrupt_remote   = s.corrupt_remote;
        out.context_store_restored        = restored_sessions;
        out.context_store_restored_bytes  = restored_bytes;
        out.context_store_foreign         = foreign_images;
        out.context_store_restore_seconds = restore_seconds;
        out.context_store_remote_images            = s.remote_images;
        out.context_store_remote_uploads           = s.remote_uploads;
        out.context_store_remote_upload_bytes      = s.remote_upload_bytes;
        out.context_store_remote_upload_failures   = s.remote_upload_failures;
        out.context_store_remote_downloads         = s.remote_downloads;
        out.context_store_remote_download_bytes    = s.remote_download_bytes;
        out.context_store_remote_download_failures = s.remote_download_failures;
        out.context_store_remote_download_failures_transfer = s.remote_download_failures_transfer;
        out.context_store_remote_download_failures_missing  = s.remote_download_failures_missing;
        out.context_store_remote_download_failures_damaged  = s.remote_download_failures_damaged;
        out.context_store_remote_download_failures_install  = s.remote_download_failures_install;
        out.context_store_remote_download_failures_listing  = s.remote_download_failures_listing;
        out.context_store_remote_manifest_downloads      = s.remote_manifest_downloads;
        out.context_store_remote_manifest_download_bytes = s.remote_manifest_download_bytes;
        out.context_store_remote_retired                 = s.remote_retired;
        out.context_store_remote_uploads_skipped         = s.remote_uploads_skipped;
        out.context_store_remote_uploads_dropped         = s.remote_uploads_dropped;
        out.context_store_remote_only_dropped            = s.remote_only_dropped;
        out.context_store_peer_images        = s.peer_images;
        out.context_store_peer_bytes_linked  = s.peer_bytes_linked;
        out.context_store_peer_skipped       = s.peer_skipped;
        out.context_store_peer_link_failures = s.peer_link_failures;
    }

    using CheckpointImage = runtime::ModelInstance::ModelContract::CheckpointImage;

    [[nodiscard]] const models::qwen3_5::Frontend& frontend() const {
        if (inkling2 != nullptr) { throw std::logic_error("an Inkling-2 Engine has no Qwen3.5 frontend"); }
        if (dsv4 != nullptr) { return dsv4->frontend; }
        if (nemochonk != nullptr) { return nemochonk->frontend; }
        if (nanbeige != nullptr) { return nanbeige->frontend; }
        return qwen4 != nullptr ? qwen4->frontend : active->frontend;
    }

    [[nodiscard]] bool returns_logprobs() const {
        return inkling2 == nullptr && dsv4 == nullptr && nemochonk == nullptr && nanbeige == nullptr;
    }

    [[nodiscard]] std::uint32_t capacity() const {
        if (inkling2 != nullptr) { return options.max_context; }
        if (dsv4 != nullptr) { return dsv4->capacity; }
        if (nemochonk != nullptr) { return nemochonk->capacity; }
        if (nanbeige != nullptr) { return nanbeige->capacity; }
        return qwen4 != nullptr ? qwen4->capacity : active->capacity;
    }

    // ---- lossy prefill, summary strategy (runtime/engine/compaction/summary_strategy.h) ----

    // The prepare operations the strategy runs on: the Frontend, and the reuse probe.
    struct SummaryOps {
        const Impl& impl;
        const PreparationControl& control;
        using Prepared = models::qwen3_5::PreparedPrompt;

        Prepared prepare(PromptInput input) const {
            return impl.frontend().prepare(std::move(input), control);
        }
        static std::uint32_t tokens(const Prepared& prompt) { return prompt.summary().prompt_tokens; }
        static std::uint32_t exact_end(const Prepared& prompt) {
            return models::qwen3_5::detail::lossy_planned_exact_end(
                models::qwen3_5::PreparedPromptAccess::view(prompt).context_cache);
        }
        static bool eligible(const Prepared& prompt) {
            const auto& data = models::qwen3_5::PreparedPromptAccess::view(prompt);
            return !data.has_media() && data.external_prefix_tokens == 0 &&
                   !data.context_cache.product_prompt_unbounded;
        }
        LossySummaryProbe probe_reuse(const Prepared& prompt) const {
            return impl.has_private_reuse(prompt, exact_end(prompt));
        }
        static std::span<const TokenId> token_ids(const Prepared& prompt) {
            return models::qwen3_5::PreparedPromptAccess::view(prompt).token_ids;
        }
    };

    // The options the strategy decision reads: the configured ones for a Qwen3.5 generation core,
    // off for anything else (Flash-Next refuses lossy prefill at startup; scoring never generates).
    [[nodiscard]] LossyPrefillOptions summary_lossy_options() const {
        const auto* generation = std::get_if<std::unique_ptr<GenerationCore>>(&core);
        return generation != nullptr && *generation != nullptr ? options.lossy_prefill
                                                               : LossyPrefillOptions{};
    }

    [[nodiscard]] runtime::compaction::SummaryStrategyConfig summary_config() const {
        return {.min_tokens   = options.lossy_prefill.min_tokens,
                .budget_chars = runtime::compaction::summary_budget_chars(
                    options.max_context, options.lossy_prefill.summary_max_tokens)};
    }

    // Warm when a private (conversation) record, in the cache or the context store, would be
    // reused by this prompt, so it is not summarised. Thread-safe (Engine::prepare runs on caller
    // threads): the probe is posted to the worker and waits at most kSummaryProbeWait; Timeout,
    // or any doubt, is treated as warm.
    [[nodiscard]] LossySummaryProbe has_private_reuse(const models::qwen3_5::PreparedPrompt& prompt,
                                                      std::uint32_t exact_end) const {
        const auto* generation = std::get_if<std::unique_ptr<GenerationCore>>(&core);
        if (generation == nullptr || *generation == nullptr) { return LossySummaryProbe::Warm; }
        try {
            auto execution = resolve_request_options(sampling_defaults, SamplingMode::Thinking, {},
                                                     options.relaxed_drafting)
                                 .execution;
            execution.requested_output_tokens = 1;
            return (*generation)
                ->has_private_reuse(models::qwen3_5::PreparedPromptAccess::copy(prompt), execution,
                                    exact_end, kSummaryProbeWait);
        } catch (...) { return LossySummaryProbe::Warm; }
    }

    const ModelProgram program; // set first: preparing the options reads it
    EngineOptions options;
    DeviceContext device;
    std::unique_ptr<runtime::ModelInstance> active;
    // Set instead of `active` for a Qwen3.8-Flash-Next artifact.
    std::unique_ptr<runtime::Qwen4ExpInstance> qwen4;
    // Set (and owned by `core`) instead of either for an Inkling-2 artifact.
    runtime::Inkling2Core* inkling2 = nullptr;
    // Set instead of `active` for a DeepSeek-V4.1-Flash artifact.
    std::unique_ptr<runtime::Dsv4Instance> dsv4;
    // Set instead of `active` for a NemoChonk artifact.
    std::unique_ptr<runtime::NemochonkInstance> nemochonk;
    // Set instead of `active` for a Nanbeige artifact.
    std::unique_ptr<runtime::NanbeigeInstance> nanbeige;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    // Declared before `core`: the worker holds hooks that reach the store and the writer queue,
    // so they must outlive it.
    std::unique_ptr<runtime::ContextStore> store;
    std::string store_binding;
    // The moment the start-up restore budget runs out, fixed when open_context_store() begins the
    // bucket refresh: one absolute cutoff covers the refresh and the restore, however long the gap
    // between them is.
    std::chrono::steady_clock::time_point startup_deadline{};
    std::uint64_t restored_sessions = 0;
    std::uint64_t restored_bytes    = 0;
    std::uint64_t foreign_images    = 0;
    double restore_seconds          = 0.0;
    std::atomic<std::uint64_t> store_dropped{0};
    std::atomic<std::uint64_t> store_write_failures{0};
    std::mutex writer_mutex;
    std::condition_variable writer_cv;
    // An image on its way to the disk, with the charge for its memory.
    struct QueuedImage : CheckpointImage {
        explicit QueuedImage(CheckpointImage&& image) : CheckpointImage(std::move(image)) {}
        runtime::StoreMemory::Charge charge;
    };
    struct PendingWrite {
        // Shared with a request reading the image back before it is on disk (read_queued_image).
        std::shared_ptr<QueuedImage> image;
        bool shared = false;
        std::string id; // the store id the image is written under
    };
    std::deque<PendingWrite> pending_writes;
    bool writer_active = false;
    std::string active_write_id; // the write in progress, while writer_active
    std::shared_ptr<const CheckpointImage> active_write_image;
    std::mutex store_flush_mutex; // one Engine::flush_context_store at a time
    // Set by a flush for the moment between its final check and its count of unsaved sessions:
    // an idle or shared-prefix write offered then is refused, so its session counts as unsaved;
    // an eviction write (its session's last chance) is queued and noted in
    // store_write_during_close, which makes the flush report the bucket incomplete. Under
    // writer_mutex.
    bool store_writes_closed      = false;
    bool store_write_during_close = false;

    // Engine::flush_context_store. One flush at a time: each turns the core's flush on and off.
    ContextStoreFlushReport flush_store(std::chrono::milliseconds budget) {
        if (!store) { throw std::invalid_argument("the context store is off (--context-store)"); }
        std::scoped_lock flushing(store_flush_mutex);
        const auto started  = std::chrono::steady_clock::now();
        const auto deadline = started + budget;
        const auto puts     = store->stats().puts;
        // A write that fails during the flush may be an evicted session's, whose owner is gone
        // already: nothing would count it as unsaved, so a failure makes the bucket incomplete.
        const auto failures = store_write_failures.load(std::memory_order_acquire);
        ContextStoreFlushReport report;
        with_generation([&](auto& generation) {
            generation.set_store_flush(true);
            struct Off {
                decltype(generation)& core;
                ~Off() { core.set_store_flush(false); }
            } const off{generation};
            for (;;) {
                report.unsaved = generation.unsaved_store_sessions();
                if ((report.unsaved == 0 && store_queue_idle()) ||
                    std::chrono::steady_clock::now() >= deadline) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
        // Every image the bucket may lack goes now: those still waiting out their delay, and any
        // whose upload was given up when the queue was full. Serving goes on meanwhile, and a write
        // (an eviction's, say) can land while the uploads run: those are uploaded too, a pass at a
        // time, until a pass ends with the writer idle. The answer describes the store as of that
        // moment; a write that starts after it is not this flush's (the gateway stops routing to
        // the box first).
        for (;;) {
            while (!store_queue_idle() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            // Writes the store has completed: one that lands during the pass (queued and written
            // after the scan, so the writer looks idle again) shows as a change here.
            const auto puts_before = store->stats().puts;
            report.uploaded        = store->upload_unpublished(store_binding, deadline);
            bool settled           = false;
            {
                // The check and the close are one step: a write offered after it is refused
                // until the count below, so it shows as unsaved instead of slipping between them.
                std::scoped_lock lock(writer_mutex);
                settled = pending_writes.empty() && !writer_active &&
                          store->stats().puts == puts_before;
                store_writes_closed = settled;
            }
            if (settled || std::chrono::steady_clock::now() >= deadline) {
                // A write still queued, in progress or landed since the scan has not reached the
                // bucket.
                report.uploaded = report.uploaded && settled;
                break;
            }
        }
        struct Reopen {
            Impl& impl;
            bool written_during_close = false;
            void now() {
                std::scoped_lock lock(impl.writer_mutex);
                written_during_close          = impl.store_write_during_close;
                impl.store_writes_closed      = false;
                impl.store_write_during_close = false;
            }
            ~Reopen() { now(); }
        } reopen{*this};
        // As things stand at the close: a session whose write was refused meanwhile counts here.
        with_generation([&](auto& generation) { report.unsaved = generation.unsaved_store_sessions(); });
        reopen.now();
        // An eviction write queued during the close is on its way to the store, not in the bucket.
        if (reopen.written_during_close) { report.uploaded = false; }
        if (store_write_failures.load(std::memory_order_acquire) != failures) {
            report.uploaded = false;
        }
        report.written  = store->stats().puts - puts;
        report.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return report;
    }

    std::vector<std::uint8_t> spare_export_buffer; // see kMaximumSpareExportBytes
    // The limit on all RAM the store holds while serving (store_memory.h), set by
    // open_context_store; under writer_mutex, the charges of the spare buffer and of the image
    // being copied out.
    std::shared_ptr<runtime::StoreMemory> store_memory;
    runtime::StoreMemory::Charge spare_export_charge;
    runtime::StoreMemory::Charge export_charge;
    // The capacity of the image the writer is writing, under writer_mutex (writer_load_locked).
    std::uint64_t active_write_bytes = 0;
    // Set by store_put_streamed when its source stopped (worker only).
    bool store_stream_abandoned = false;
    // Ids of queued writes that failed since the core last took them. Bounded: beyond it the
    // oldest go and `failed_write_ids_lost` says so, and the core then retries every continuation
    // whose image the store does not hold.
    std::deque<std::string> failed_write_ids;
    bool failed_write_ids_lost = false;
    static constexpr std::size_t kMaximumFailedWriteIds = 4096;
    bool writer_stop   = false;
    std::optional<std::chrono::steady_clock::time_point> drain_deadline;
    std::thread writer;
    // The summaries the summary strategy wrote, so later turns render the same ones.
    mutable runtime::compaction::SummaryRegistry summary_registry;
    Core core;

private:
    // Qwen3.8-Flash-Next (models/qwen4_exp): the common EngineCore over its Program. Its context
    // cache keeps checkpoints in a pinned Host tier the RAM ledger sizes (0: prefix reuse off); the
    // resolved size replaces the requested one, as for the other models.
    void construct_qwen4_exp() {
        auto constructed    = runtime::construct_qwen4_exp(options, device);
        // A RAM shortfall left no context cache for the store to restore into: the RAM ledger
        // decided (before the weights loaded) to run without the store this time, and load.warnings
        // says so. The store is off for this Engine's life; its directory is untouched.
        if (!constructed.context_store_on) {
            constructed.load.context_store_off_for_run = options.context_store.directory.string();
            constructed.load.context_store_off_reason =
                models::qwen4_exp::context_store_off_summary(constructed.context_store_off_cause);
            options.context_store.directory.clear();
        }
        // The writer's RAM budget is what the ledger planned for it.
        options.context_store.buffer_bytes = constructed.context_store_buffer_bytes;
        qwen4               = std::move(constructed.instance);
        load                = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults   = qwen4->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        options.context_cache.auto_host_cache     = false;
        options.context_cache.host_capacity_bytes = qwen4->program->physical_usage().capacity.host_bytes;
        options.context_cache.enabled = options.context_cache.enabled && *options.context_cache.host_capacity_bytes != 0;
        // Source ranking prices restores against recomputation: this card's measured transfer costs
        // and the generic prefill estimate (no Flash-Next prefill calibration exists yet).
        auto context_cost = runtime::resolve_context_machine_cost(
            {.hardware_class    = runtime::context_cost_hardware_class(device.props.name, device.props.major,
                                                                       device.props.minor),
             .prefill_signature = "qwen4exp"},
            options.context_cost.preset_path);
        load.context_cost = std::move(context_cost.summary);
        auto generation   = std::make_unique<Qwen4ExpCore>(*qwen4, device, options, std::move(context_cost.model));
        if (options.context_store.enabled() && !options.context_cache.enabled) {
            // The RAM ledger saw a cache the Program then could not open (a tier that failed to pin,
            // say; its context cache line says why): the same rule as a shortfall at the ledger, the
            // store is off for this run, not a failed start after the weights loaded.
            const std::string warning = models::qwen4_exp::context_store_off_after_setup(
                "its tiers did not open; see the context cache line above");
            load.warnings.push_back(warning);
            load.context_store_off_for_run = options.context_store.directory.string();
            load.context_store_off_reason =
                models::qwen4_exp::context_store_off_summary(models::qwen4_exp::ContextStoreOff::TierSetupFailed);
            options.context_store.directory.clear();
        }
        if (options.context_store.enabled()) { attach_context_store(*generation); }
        core = std::move(generation);
        if (store) { restore_from_store(); }
        finalize_phase.complete();
    }

    void construct_inkling2() {
        runtime::validate_engine_options(options, program); // the bounds every model's route shares
        // LoRA adapters and grafts are the Inkling-2 forms models/inkling2/program/adapters.h reads (a wo_ud LoRA, a
        // per-visit ablation); Inkling2Core refuses any other with the reason.
        if (options.context_store.enabled() || options.devices.size() > 1 || options.suspend.enabled) {
            throw std::invalid_argument("Inkling-2 runs on one device with no context store or model suspend");
        }
        // The context cache is the core's host pool (Inkling2Core, "Prefix reuse"; the other host-tier options were
        // refused before normalization): no device state images, one snapshot per slot pinned up front, the rest of
        // host_capacity_bytes as it fills. Resolved below from what the core sized.
        options.context_cache.device_state_slots = options.context_cache.enabled ? std::max(1U, options.max_concurrency) : 0U;
        // max_concurrency requests run at once (1: one at a time, the drafter's; more: batched decode, each in its
        // own slot of the text Program); the rest wait in the max_pending_requests queue.
        // A release directory is read only by --spec dflash2: with any other backend it would be silently unused.
        if (!options.speculative.draft_model.empty() && options.speculative.backend != SpeculativeBackend::DFlash2) {
            throw std::invalid_argument("--draft-model names a DFlash2 release: use it with --spec dflash2");
        }
        if (options.speculative.backend != SpeculativeBackend::None && !is_block_drafter(options.speculative)) {
            throw std::invalid_argument("Inkling-2 speculates with its DSpark drafter (--spec dspark) or a DFlash2 release "
                                        "(--spec dflash2 --draft-model DIR)");
        }
        // The CLI's range, checked before the load (the core also bounds it by the artifact's block).
        if (is_block_drafter(options.speculative) &&
            (options.speculative.draft_tokens < 1 || options.speculative.draft_tokens > 7)) {
            throw std::invalid_argument("--spec dspark and --spec dflash2 --draft-model take --draft-tokens 1 to 7");
        }
        // Plain decode takes no draft count, draft floor or adaptive width.
        if (options.speculative.backend == SpeculativeBackend::None &&
            (options.speculative.draft_tokens != 0 || options.speculative.draft_min_p != 0.0F || options.speculative.dspark_adaptive)) {
            throw std::invalid_argument("--draft-tokens, --draft-min-p and --dspark-adaptive need --spec dspark");
        }
        if (!(options.speculative.draft_min_p >= 0.0F && options.speculative.draft_min_p < 1.0F)) {
            throw std::invalid_argument("--draft-min-p takes a probability in [0,1)");
        }
        // DSpark verifies its rows exactly (greedy, or sampled with the plain sampler's draws) and drafts from its own
        // head: the Qwen drafting options have no meaning, so they are refused, not ignored, with or without DSpark. The proposal head is the exception under DSpark:
        // ninfer serve sets it for every backend (product::apply_speculative_defaults), and DSpark never reads it.
        const SpeculativeOptions defaults;
        const auto& spec = options.speculative;
        if (options.relaxed_drafting || options.draft_context_rows != 0 || spec.ngram_draft_tokens != 0 ||
            spec.adaptive_draft_tokens != 0 || spec.ngram_min_match != defaults.ngram_min_match ||
            mtp_batch_drafts_requested(spec) ||
            (!is_block_drafter(spec) && spec.proposal_head != defaults.proposal_head)) {
            throw std::invalid_argument("Inkling-2 takes no relaxed drafting, draft-context rows, n-gram or adaptive "
                                        "draft windows, MTP batch drafts, n-gram match lengths or proposal heads");
        }
        auto generation   = std::make_unique<Inkling2Core>(options, device);
        // With several slots the core may have fitted a smaller context per request: every limit follows it.
        if (generation->max_context() != options.max_context) {
            options.max_context = generation->max_context();
            options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
        }
        options.max_concurrency = generation->max_concurrency();
        // Resolved like every other route's options (the request log's server-start record reads it).
        options.context_cache.host_capacity_bytes = generation->host_cache_bytes();
        // The KV is shared: one pool of pages every request's global KV grows into (--kv-capacity), or max_concurrency
        // rings of max_context each (the memory summary's kv_capacity).
        if (const std::uint32_t pooled = generation->kv_pool_tokens(); pooled != 0) {
            options.kv_capacity = KvCapacityPolicy::explicit_capacity(pooled);
        } else if (options.max_concurrency > 1) {
            options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_concurrency * options.max_context);
        }
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        load              = generation->load_summary();
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults = generation->frontend().sampling_defaults();
        inkling2          = generation.get();
        core              = std::move(generation);
        finalize_phase.complete();
    }

    // DeepSeek-V4.1-Flash (models/dsv4): the common EngineCore over its minimal Program. It has no
    // context cache, so nothing is ever checkpointed and the context store cannot be used.
    void construct_dsv4() {
        auto constructed    = runtime::construct_dsv4(options, device);
        dsv4                = std::move(constructed.instance);
        load                = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults   = dsv4->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        options.context_cache.auto_host_cache     = false;
        options.context_cache.host_capacity_bytes = 0;
        options.context_cache.enabled             = false;
        options.context_cache.device_state_slots  = 0U; // no state images: the lane's own state is the Forward's
        auto context_cost = runtime::resolve_context_machine_cost(
            {.hardware_class    = runtime::context_cost_hardware_class(device.props.name, device.props.major,
                                                                       device.props.minor),
             .prefill_signature = "dsv4"},
            options.context_cost.preset_path);
        load.context_cost = std::move(context_cost.summary);
        core              = std::make_unique<Dsv4Core>(*dsv4, device, options, std::move(context_cost.model));
        finalize_phase.complete();
    }

    // NemoChonk (models/nemochonk): the common EngineCore over DeepSeek-V4's Program (one lane per forward slot), set up as
    // construct_dsv4 sets it up (no context cache, nothing checkpointed into the context store).
    void construct_nemochonk() {
        auto constructed    = runtime::construct_nemochonk(options, device);
        nemochonk           = std::move(constructed.instance);
        // options() carries what runs: default drafts that startup dropped are not reported by the metrics and logs.
        if (options.speculative.backend_by_default && nemochonk->forward->max_drafts() == 0) { options.speculative = {}; }
        load                = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults   = nemochonk->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        options.context_cache.auto_host_cache     = false;
        options.context_cache.host_capacity_bytes = 0;
        options.context_cache.enabled             = false;
        options.context_cache.device_state_slots  = 0U; // no state images: the lane's own state is the Forward's
        auto context_cost = runtime::resolve_context_machine_cost(
            {.hardware_class    = runtime::context_cost_hardware_class(device.props.name, device.props.major,
                                                                       device.props.minor),
             .prefill_signature = "nemochonk"},
            options.context_cost.preset_path);
        load.context_cost = std::move(context_cost.summary);
        core              = std::make_unique<NemochonkCore>(*nemochonk, device, options, std::move(context_cost.model));
        finalize_phase.complete();
    }

    // Nanbeige (models/nanbeige): the common EngineCore over its minimal Program. It has no
    // context cache, so nothing is ever checkpointed and the context store cannot be used.
    void construct_nanbeige() {
        auto constructed    = runtime::construct_nanbeige(options, device);
        nanbeige            = std::move(constructed.instance);
        load                = std::move(constructed.load);
        load.cuda_sync_mode = device.sync_mode();
        sampling_defaults   = nanbeige->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        options.context_cache.auto_host_cache     = false;
        options.context_cache.host_capacity_bytes = 0;
        options.context_cache.enabled             = false;
        options.context_cache.device_state_slots  = 0U; // no state images: the lane's own state is the Forward's
        auto context_cost = runtime::resolve_context_machine_cost(
            {.hardware_class    = runtime::context_cost_hardware_class(device.props.name, device.props.major,
                                                                       device.props.minor),
             .prefill_signature = "nanbeige"},
            options.context_cost.preset_path);
        load.context_cost = std::move(context_cost.summary);
        core              = std::make_unique<NanbeigeCore>(*nanbeige, device, options, std::move(context_cost.model));
        finalize_phase.complete();
    }

    // Opens the context store and hands the generation core its hooks (both cores: the Qwen3.5
    // models' and Qwen3.8-Flash-Next's).
    template <class GenerationCoreT>
    void attach_context_store(GenerationCoreT& generation) {
        open_context_store();
        using Hooks = typename GenerationCoreT::ContextStoreHooks;
        generation.set_context_store(Hooks{
            .store   = store.get(),
            .binding = store_binding,
            .sink    = [this](CheckpointImage&& image) {
                return enqueue_store_write(std::move(image), StoreWrite::Idle);
            },
            .evict_sink = [this](CheckpointImage&& image) {
                return enqueue_store_write(std::move(image), StoreWrite::Eviction);
            },
            .shared_sink = [this](CheckpointImage&& image) {
                return enqueue_store_write(std::move(image), StoreWrite::SharedPrefix);
            },
            .ready   =[this] { return store_queue_idle(); },
            .queued  = [this](const std::string& id) { return store_write_queued(id); },
            .for_each_queued =
                [this](const typename Hooks::VisitQueued& visit) { for_each_queued_image(visit); },
            .read_queued = [this](const std::string& id, std::vector<std::uint8_t>& bytes) {
                return read_queued_image(id, bytes);
            },
            .failures = [this] { return store_write_failures.load(std::memory_order_relaxed); },
            .failed_writes =
                [this] {
                    typename GenerationCoreT::FailedStoreWrites reported;
                    take_failed_writes(reported.ids, reported.lost);
                    return reported;
                },
            .export_buffer = [this] { return take_export_buffer(); },
            .idle_persist =
                std::chrono::duration_cast<std::chrono::milliseconds>(options.context_store.idle_persist),
            .stream_put = [this](const runtime::ContextStore::Description& description,
                                 runtime::ContextStore::Source& source,
                                 std::span<const runtime::ContextStore::Region> regions) {
                using Result = typename Hooks::StreamResult;
                return store_put_streamed(description, source, regions) ? Result::Stored
                       : store_stream_abandoned                         ? Result::Abandoned
                                                                        : Result::Failed;
            },
            .may_buffer = [this](std::uint64_t bytes, StoreWrite kind) { return may_buffer_export(bytes, kind); },
            .export_dropped = [this] { drop_export_charge(); },
            .memory = store_memory,
            .release_export_buffer = [this] { release_export_buffer(); },
            .quiet = std::chrono::duration_cast<std::chrono::milliseconds>(options.context_store.quiet),
            .hydration_budget =
                std::chrono::duration_cast<std::chrono::milliseconds>(options.context_store.restore_budget),
            .remote = options.context_store.remote != nullptr,
            .hydration_listener = options.context_store.hydration_listener,
        });
    }

    // Runs `f` on the generation core (either kind); nothing for a scoring engine.
    template <class F>
    void with_generation(F&& f) {
        if (auto* generation = std::get_if<std::unique_ptr<GenerationCore>>(&core); generation && *generation) {
            f(**generation);
        } else if (auto* next = std::get_if<std::unique_ptr<Qwen4ExpCore>>(&core); next && *next) {
            f(**next);
        } else if (auto* v4 = std::get_if<std::unique_ptr<Dsv4Core>>(&core); v4 && *v4) {
            f(**v4);
        } else if (auto* nc = std::get_if<std::unique_ptr<NemochonkCore>>(&core); nc && *nc) {
            f(**nc);
        } else if (auto* nb = std::get_if<std::unique_ptr<NanbeigeCore>>(&core); nb && *nb) {
            f(**nb);
        }
    }

    void open_context_store() {
        const ContextStoreOptions& config = options.context_store;
        // A model that planned the writer's RAM at start-up left the rest to its other tables: the
        // machine has little available then, by design, and only the limit applies.
        const bool planned = qwen4 != nullptr;
        store_memory       = std::make_shared<runtime::StoreMemory>(
            config.memory_bytes.value_or(runtime::kDefaultStoreMemoryBytes),
            planned ? std::function<std::optional<std::uint64_t>()>{}
                          : [] { return runtime::available_host_memory_bytes(); });
        std::error_code error;
        std::filesystem::create_directories(config.directory, error);
        if (!std::filesystem::is_directory(config.directory)) {
            throw std::invalid_argument("the context store directory is not usable: " +
                                        config.directory.string());
        }
        std::uint64_t max_bytes = config.max_bytes;
        if (max_bytes == 0) {
            const std::filesystem::space_info space =
                std::filesystem::space(config.directory, error);
            // If the volume cannot be queried, fall back to a bounded default rather than no limit.
            max_bytes = error ? kFallbackStoreBytes
                              : (space.available + directory_bytes(config.directory)) /
                                    kAutomaticStoreShareDivisor;
        }
        runtime::ContextStore::Options store_options;
        store_options.directory = config.directory;
        store_options.max_bytes = max_bytes;
        store_options.ttl       = config.ttl;
        store_options.compress_chunks = config.compress_chunks;
        store_options.peers           = config.peers;
        store_options.peer_poll       = config.peer_poll;
        store_binding = context_store_binding(options, load);
        store_options.remote        = config.remote;
        store_options.remote_prefix = config.remote_prefix + remote_binding_scope(store_binding);
        store_options.remote_upload_delay = config.remote_upload_delay;
        store         = std::make_unique<runtime::ContextStore>(std::move(store_options));
        if (config.remote) {
            // Images other engines left in the bucket are known before the first request, which
            // can then find its session there. Only the manifests are read, not the sessions.
            startup_deadline = std::chrono::steady_clock::now() + config.restore_budget;
            (void)store->refresh_remote(startup_deadline);
        }
    }

    // The bucket keys of one model and configuration sit under their own folder, named by a hash
    // of the binding: an engine lists only sessions it could use, and sessions of another model,
    // configuration or release are never listed, downloaded or offered.
    static std::string remote_binding_scope(const std::string& binding) {
        const auto digest = runtime::ContextStore::hash(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(binding.data()), binding.size()));
        char text[24];
        std::snprintf(text, sizeof(text), "b%016llx/", static_cast<unsigned long long>(digest[0]));
        return text;
    }

    // The image's endpoint key (runtime/engine/context_store/image_id.h).
    static std::string image_id(const CheckpointImage& image, bool shared) {
        const auto& key = image.keys.front();
        return runtime::context_store_image_id(key.digests, key.frontier, key.identity_tag, shared);
    }

    // Writes one image to the store. On the writer thread, or at shutdown.
    void store_put(const CheckpointImage& image, bool shared) {
        runtime::ContextStore::Description description;
        description.id      = image_id(image, shared);
        description.shared  = shared;
        description.binding = store_binding;
        description.tokens  = image.tokens;
        description.checkpoints.reserve(image.keys.size());
        for (const auto& key : image.keys) {
            description.checkpoints.push_back(runtime::ContextStore::CheckpointKey{
                .frontier = key.frontier, .digests = key.digests, .identity_tag = key.identity_tag});
        }
        description.prefix_digests = image.prefix_digests;
        std::vector<runtime::ContextStore::Region> regions;
        regions.reserve(image.regions.size());
        for (const auto& region : image.regions) {
            regions.push_back({.offset = region.offset, .length = region.length});
        }
        (void)store->put(description, image.bytes, regions);
    }

    // Writes one image to the store straight from a stream, on the calling thread (the Engine
    // worker, while the writer is idle, or shutdown). True when it is stored; false with
    // store_stream_abandoned set when the source stopped for a request, otherwise a failure, which
    // the listener is told about like a failed background write.
    bool store_put_streamed(const runtime::ContextStore::Description& description,
                            runtime::ContextStore::Source& source,
                            std::span<const runtime::ContextStore::Region> regions) {
        store_stream_abandoned = false;
        ContextStoreWriteEvent event;
        event.id           = description.id;
        event.tokens       = description.tokens;
        event.bytes        = source.size();
        const auto started = std::chrono::steady_clock::now();
        try {
            (void)store->put(description, source, regions);
        } catch (const runtime::ContextStore::Aborted&) {
            store_stream_abandoned = true;
            return false;
        } catch (const std::exception& error) {
            event.error = error.what();
        } catch (...) { event.error = "unknown context store write failure"; }
        event.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        notify(event);
        return event.error.empty();
    }

    // Restores the most recently used stored sessions into the empty cache, within the configured
    // time and the free Host capacity. Anything that cannot be restored stays in the store.
    void restore_from_store() noexcept {
        const auto started = std::chrono::steady_clock::now();
        try {
            with_generation([&](auto& generation) {
                // Without a bucket there was no refresh, and the budget starts here.
                const auto deadline = options.context_store.remote
                                          ? startup_deadline
                                          : started + options.context_store.restore_budget;
                auto images         = store->list();
                // By value when not everything fits: shared prefixes first (each serves every
                // conversation that starts with it), then conversations by recomputation time
                // saved per byte of Host tier they take, the most recently used first among equals.
                std::vector<double> density(images.size());
                for (std::size_t i = 0; i < images.size(); ++i) {
                    density[i] =
                        static_cast<double>(generation.prefill_estimate_ns(images[i].tokens)) /
                        static_cast<double>(std::max<std::uint64_t>(1, images[i].image_bytes));
                }
                std::vector<std::size_t> order(images.size());
                for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                    if (images[a].shared != images[b].shared) { return images[a].shared; }
                    if (density[a] != density[b]) { return density[a] > density[b]; }
                    return images[a].last_used_ms > images[b].last_used_ms;
                });
                {
                    std::vector<runtime::ContextStore::Info> sorted;
                    sorted.reserve(images.size());
                    for (const auto i : order) { sorted.push_back(std::move(images[i])); }
                    images = std::move(sorted);
                }
                // Sessions written under another model, configuration or image format are never read;
                // counted once here so the start-up summary says why they were not restored.
                foreign_images = static_cast<std::uint64_t>(
                    std::count_if(images.begin(), images.end(),
                                  [&](const auto& info) { return info.binding != store_binding; }));
                std::vector<std::uint8_t> spare;
                for (const runtime::ContextStore::Info& info : images) {
                    if (std::chrono::steady_clock::now() >= deadline) { break; }
                    if (info.binding != store_binding || info.tokens > options.max_context) {
                        continue;
                    }
                    // Only what the directory holds: a session only the bucket has is fetched when
                    // a request asks for it, not at start-up on the chance one might.
                    if (!info.local) { continue; }
                    // The payload is nearly all of an image: one larger than the free Host space
                    // cannot fit, and reading it would only spend the budget.
                    if (info.image_bytes > generation.free_host_bytes()) { continue; }
                    const auto read_started = std::chrono::steady_clock::now();
                    // One buffer serves every image restored: each read reuses the last one's.
                    // The deadline reaches the bucket too: a chunk the directory lacks (a repair)
                    // is abandoned at the end of the budget, not waited for.
                    std::optional<std::vector<std::uint8_t>> bytes =
                        store->load(info.id, false, nullptr, deadline, std::move(spare));
                    if (!bytes) { continue; }
                    const auto read_ns = static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - read_started)
                            .count());
                    if (generation.restore_image(*bytes, read_ns)) {
                        store->touch(info.id);
                        ++restored_sessions;
                        restored_bytes += bytes->size();
                    }
                    spare = std::move(*bytes);
                }
            });
        } catch (...) {}
        restore_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    // At shutdown: everything the store does not hold in its current state, most recently used
    // first, within the flush budget.
    void flush_context_store(std::chrono::steady_clock::time_point deadline) noexcept {
        try {
            with_generation([&](auto& generation) {
                (void)generation.persist_all(
                    [this](CheckpointImage&& image, bool shared) {
                        try {
                            store_put(image, shared);
                            return true;
                        } catch (...) { return false; }
                    },
                    deadline);
            });
        } catch (...) {}
    }

    [[nodiscard]] bool store_queue_idle() {
        std::scoped_lock lock(writer_mutex);
        return pending_writes.empty() && !writer_active;
    }

    // Whether the image `id` is queued for the writer or being written now.
    [[nodiscard]] bool store_write_queued(const std::string& id) {
        std::scoped_lock lock(writer_mutex);
        if (writer_active && active_write_id == id) { return true; }
        return std::any_of(pending_writes.begin(), pending_writes.end(),
                           [&](const PendingWrite& pending) { return pending.id == id; });
    }

    // The images the writer still holds: a conversation is offered from here until the store has it.
    void for_each_queued_image(
        const std::function<void(const std::string&, const CheckpointImage&)>& visit) {
        std::scoped_lock lock(writer_mutex);
        if (active_write_image) { visit(active_write_id, *active_write_image); }
        for (const auto& pending : pending_writes) { visit(pending.id, *pending.image); }
    }

    // Copies the image `id` into `bytes` if the writer still holds it; the copy, seconds for the
    // deepest, is made without the lock.
    [[nodiscard]] bool read_queued_image(const std::string& id, std::vector<std::uint8_t>& bytes) {
        std::shared_ptr<const CheckpointImage> image;
        {
            std::scoped_lock lock(writer_mutex);
            if (active_write_image && active_write_id == id) { image = active_write_image; }
            for (const auto& pending : pending_writes) {
                if (pending.id == id) { image = pending.image; }
            }
        }
        if (!image) { return false; }
        bytes.assign(image->bytes.begin(), image->bytes.end());
        return true;
    }

    // The ids of writes that failed since the last call. Under writer_mutex.
    void record_failed_write_locked(std::string id) {
        if (failed_write_ids.size() >= kMaximumFailedWriteIds) {
            failed_write_ids.pop_front();
            failed_write_ids_lost = true;
        }
        failed_write_ids.push_back(std::move(id));
    }

    // The writer's RAM budget: what was configured, or what a model with a RAM ledger planned for
    // it. Unset for the other models, whose images are copied out whole and cannot be streamed: a
    // budget nobody asked for would leave every session deeper than it out of the store for good.
    [[nodiscard]] std::optional<std::uint64_t> store_buffer_budget() const noexcept {
        return options.context_store.buffer_bytes;
    }

    // What the writer holds: queued images, the one being written and the spare buffer. Under
    // writer_mutex.
    [[nodiscard]] runtime::StoreWriterLoad writer_load_locked() const noexcept {
        runtime::StoreWriterLoad load{.queued_images = pending_writes.size(),
                                      .active_bytes  = active_write_bytes,
                                      .spare_bytes   = spare_export_buffer.capacity()};
        for (const auto& pending : pending_writes) { load.queued_bytes += pending.image->bytes.capacity(); }
        return load;
    }

    // Whether an image of `bytes` may be copied out for the writer. A yes is one enqueue_store_write
    // honours: both ask store_writer_room.h.
    // The image's memory is charged here and handed to it when it is queued.
    [[nodiscard]] bool may_buffer_export(std::uint64_t bytes, StoreWrite kind) {
        std::vector<std::uint8_t> released; // freed outside the lock
        std::scoped_lock lock(writer_mutex);
        export_charge   = {};
        const bool room = runtime::store_writer_has_room(writer_load_locked(), kind, bytes, store_buffer_budget(),
                                              kind == StoreWrite::Eviction
                                                  ? runtime::available_host_memory_bytes().value_or(0)
                                                  : 0);
        if (!room) { return false; }
        if (spare_export_buffer.capacity() != 0 && spare_export_buffer.capacity() >= bytes) {
            export_charge = std::move(spare_export_charge); // the export takes that buffer next
            return true;
        }
        released            = std::exchange(spare_export_buffer, {});
        spare_export_charge = {};
        auto charge         = store_memory->charge(bytes);
        if (!charge) { return false; }
        export_charge = std::move(*charge);
        return true;
    }

    void drop_export_charge() {
        std::scoped_lock lock(writer_mutex);
        export_charge = {};
    }

    void release_export_buffer() {
        std::vector<std::uint8_t> released; // freed outside the lock
        std::scoped_lock lock(writer_mutex);
        released            = std::exchange(spare_export_buffer, {});
        spare_export_charge = {};
    }

    // The spare buffer for the next export, if the writer holds one.
    [[nodiscard]] std::vector<std::uint8_t> take_export_buffer() {
        std::scoped_lock lock(writer_mutex);
        if (spare_export_charge.bytes() > export_charge.bytes()) { export_charge = std::move(spare_export_charge); }
        spare_export_charge = {};
        return std::exchange(spare_export_buffer, {});
    }

    // Keeps a written image's buffer for the next export when it is the larger of the two and not
    // too large. Under writer_mutex; whatever it does not keep is freed by the caller's `bytes`.
    void keep_export_buffer_locked(QueuedImage& image) noexcept {
        auto& bytes       = image.bytes;
        const auto load   = writer_load_locked();
        const auto budget = store_buffer_budget();
        if (bytes.capacity() <= load.spare_bytes || bytes.capacity() > kMaximumSpareExportBytes ||
            (budget && load.held() - load.spare_bytes + bytes.capacity() > *budget)) {
            return;
        }
        std::swap(spare_export_buffer, bytes);
        std::swap(spare_export_charge, image.charge);
    }

    // Hands over the failed writes not yet taken, and whether some were lost.
    void take_failed_writes(std::vector<std::string>& ids, bool& lost) {
        std::scoped_lock lock(writer_mutex);
        ids.assign(failed_write_ids.begin(), failed_write_ids.end());
        lost = std::exchange(failed_write_ids_lost, false);
        failed_write_ids.clear();
    }

    // Queues an image for the writer thread. Never blocks: when the queue is full the image is
    // not written now; an idle continuation is tried again later, an evicted one is lost to the
    // store as it would be without write-on-evict.
    bool enqueue_store_write(CheckpointImage&& image, StoreWrite kind) {
        std::unique_lock lock(writer_mutex);
        auto charge = std::exchange(export_charge, {});
        if (writer_stop) { return false; } // shutting down: the final flush writes it instead
        // A flush is counting what is unsaved: this session counts, and is written after it. An
        // evicted session has no later chance, so it is queued, and the flush told it missed one.
        if (store_writes_closed) {
            if (kind != StoreWrite::Eviction) { return false; }
            store_write_during_close = true;
        }
        // The memory it takes: a reused export buffer can be larger than its image. The worker asked
        // may_buffer_export before copying the image out, so a refusal here is not expected.
        bool taken = runtime::store_writer_takes(writer_load_locked(), kind, image.bytes.capacity(),
                                                 store_buffer_budget());
        if (taken && charge.bytes() < image.bytes.capacity()) {
            charge   = {};
            auto now = store_memory->charge(image.bytes.capacity());
            taken    = now.has_value();
            if (now) { charge = std::move(*now); }
        }
        if (!taken) {
            store_dropped.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (!writer.joinable()) { writer = std::thread([this] { writer_loop(); }); }
        const bool shared = kind == StoreWrite::SharedPrefix;
        std::string id    = image_id(image, shared);
        charge.arrived();
        auto queued    = std::make_shared<QueuedImage>(std::move(image));
        queued->charge = std::move(charge);
        pending_writes.push_back({std::move(queued), shared, std::move(id)});
        lock.unlock();
        writer_cv.notify_one();
        return true;
    }

    void writer_loop() noexcept {
        for (;;) {
            PendingWrite write;
            std::vector<std::uint8_t> released; // freed outside the lock
            {
                std::unique_lock lock(writer_mutex);
                const auto woken = [&] { return writer_stop || !pending_writes.empty(); };
                // Idle with a spare export buffer: let it go once nothing was written for a while,
                // so an Engine that stopped writing does not keep a session's worth of memory.
                while (!woken() && !spare_export_buffer.empty()) {
                    if (!writer_cv.wait_for(lock, kSpareExportBufferIdle, woken)) {
                        released            = std::exchange(spare_export_buffer, {});
                        spare_export_charge = {};
                    }
                }
                if (!woken()) {
                    lock.unlock();
                    released = {};
                    lock.lock();
                    writer_cv.wait(lock, woken);
                }
                if (pending_writes.empty() ||
                    (writer_stop && drain_deadline &&
                     std::chrono::steady_clock::now() >= *drain_deadline)) {
                    return;
                }
                write = std::move(pending_writes.front());
                pending_writes.pop_front();
                active_write_bytes = write.image->bytes.capacity();
                active_write_image = write.image;
                writer_active      = true;
                active_write_id    = write.id;
            }
            ContextStoreWriteEvent event;
            event.id           = write.id;
            event.tokens       = write.image->tokens;
            event.bytes        = write.image->bytes.size();
            const auto started = std::chrono::steady_clock::now();
            try {
                store_put(*write.image, write.shared);
            } catch (const std::exception& error) {
                event.error = error.what();
            } catch (...) { event.error = "unknown context store write failure"; }
            {
                std::scoped_lock lock(writer_mutex);
                writer_active      = false;
                active_write_bytes = 0;
                active_write_id.clear();
                active_write_image.reset();
                // The continuation was counted as stored when it was queued; have it written
                // again. The id goes with the failure, so the core retries exactly this image
                // whatever it concluded about it meanwhile.
                if (!event.error.empty()) {
                    record_failed_write_locked(write.id);
                    store_write_failures.fetch_add(1, std::memory_order_relaxed);
                }
                // Nobody new can come to share it now; a request still copying it keeps it.
                if (write.image.use_count() == 1) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    keep_export_buffer_locked(*write.image);
                }
            }
            event.seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            notify(event);
        }
    }

    // Reports one background write to the configured listener; its exceptions are ignored.
    void notify(const ContextStoreWriteEvent& event) const noexcept {
        if (!options.context_store.listener) { return; }
        try {
            options.context_store.listener(event);
        } catch (...) {}
    }

    // Lets the writer finish the queued images until `deadline`, then stops it.
    void stop_writer(std::chrono::steady_clock::time_point deadline) noexcept {
        {
            std::scoped_lock lock(writer_mutex);
            writer_stop    = true;
            drain_deadline = deadline;
        }
        writer_cv.notify_all();
        if (writer.joinable()) { writer.join(); }
        std::scoped_lock lock(writer_mutex);
        // Images abandoned at the deadline were marked stored when they were queued; count them
        // as failed writes so the final flush clears those marks and writes them again.
        if (!pending_writes.empty()) {
            for (PendingWrite& pending : pending_writes) {
                record_failed_write_locked(std::move(pending.id));
            }
            store_write_failures.fetch_add(pending_writes.size(), std::memory_order_relaxed);
        }
        pending_writes.clear();
    }
};

Engine::Engine(EngineOptions options) {
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->inkling2 != nullptr) {
        return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
            impl_->inkling2->frontend().prepare(std::move(input), control)));
    }
    // Lossy prefill's summary strategy may replace the middle of a cold long conversation with a
    // summary (or substitute one recorded for an earlier turn); otherwise one ordinary prepare.
    Impl::SummaryOps ops{*impl_, control};
    auto strategy = runtime::compaction::prepare_for_strategy(
        std::move(input), impl_->summary_lossy_options(), impl_->summary_config(),
        impl_->summary_registry, ops);
    auto prepared      = std::move(strategy.prepared);
    PromptSummary info = prepared.summary();
    const SamplingMode sampling_mode =
        info.starts_in_reasoning ? SamplingMode::Thinking : SamplingMode::NonThinking;
    if (info.prompt_tokens > impl_->capacity()) {
        throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
    }
    // Usage and max_context count the client's prompt; the Program runs the submitted one.
    if (strategy.rewrite) { info.prompt_tokens = strategy.rewrite->original_tokens; }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    auto impl = std::make_unique<PreparedPrompt::Impl>(info, preparation, sampling_mode,
                                                       std::move(prepared));
    if (strategy.probe || strategy.rewrite) {
        impl->summary_record = runtime::compaction::SummaryRecord{
            .probe         = strategy.probe,
            .rewrite       = strategy.rewrite,
            .prompt_tokens = impl->value.summary().prompt_tokens};
    }
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (token_ids.size() > impl_->capacity()) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           context_capacity_error(token_ids.size(), impl_->capacity()));
    }
    if (impl_->inkling2 != nullptr) {
        return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
            impl_->inkling2->frontend().prepare_tokens(std::move(token_ids))));
    }
    auto prepared =
        impl_->frontend().prepare_tokens(std::move(token_ids), allow_prefix_identity);
    PromptSummary info = prepared.summary();
    if (info.prompt_tokens > impl_->capacity()) {
        throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
    }
    const PromptPreparationStats preparation = prepared.preparation_stats();
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        info, preparation, SamplingMode::Thinking, std::move(prepared)));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->inkling2 != nullptr) { return impl_->inkling2->frontend().tokenize_text(text); }
    return impl_->frontend().tokenize_text(text);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    return score_tokens(std::move(tokens), first_target, ScoringOptions{}, nullptr);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                        const ScoringOptions& options, ScoreRowSink* sink) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (options.window < 1 ||
        static_cast<std::uint32_t>(options.window) > kMaximumScoringDecodeWindow) {
        throw std::invalid_argument("score_tokens window must be in [1,16]");
    }
    if (options.phase == ScoringOptions::Phase::Decode &&
        static_cast<std::uint32_t>(options.window) > impl_->options.scoring_decode_window) {
        throw std::invalid_argument(
            "score_tokens Decode window exceeds EngineOptions::scoring_decode_window");
    }
    if (options.phase == ScoringOptions::Phase::Prefill && sink != nullptr) {
        throw std::invalid_argument("score_tokens row sink requires the Decode phase");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    std::vector<float> result  = std::visit(
        [&](auto& core) -> std::vector<float> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                return core->score(std::move(prompt.impl_->value), first_target, options, sink);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.size() != expected) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->inkling2 != nullptr) {
        return impl_->inkling2->frontend().count_tokens(std::move(input), control);
    }
    return impl_->frontend().count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options =
        resolve_request_options(impl_->sampling_defaults, prompt.impl_->sampling_mode,
                                std::move(options), impl_->options.relaxed_drafting);
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;
    // Checked here, ahead of the zero-output shortcut below, so a model that cannot return
    // logprobs refuses the request whatever its output budget.
    if (resolved_options.execution.logprobs_top_k && !impl_->returns_logprobs()) {
        throw RequestError(RequestErrorKind::LogprobsNotSupported,
                           "this model does not return token log-probabilities");
    }

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt.impl_->inkling2.has_value() != (impl_->inkling2 != nullptr)) {
        throw std::invalid_argument("PreparedPrompt was prepared by another model's Engine");
    }
    if (const auto external = prompt.impl_->inkling2
                                  ? 0U
                                  : models::qwen3_5::PreparedPromptAccess::view(prompt.impl_->value)
                                        .external_prefix_tokens;
        external != 0 && (!resolved_options.execution.allow_prefix_reuse ||
                          external >= prompt_summary.prompt_tokens)) {
        // A direct graft exists only as its installed checkpoint, which only reuse can bind.
        throw std::invalid_argument(
            "a request selecting a direct prompt graft must allow prefix reuse and add tokens "
            "after the graft");
    }
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_capacity_error(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (impl_->inkling2 != nullptr) { impl_->inkling2->check_request(resolved_options); }
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }

            [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept {
                return result.thinking.effective_budget;
            }
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt                    = prompt_summary;
        immediate.result.finish_reason             = FinishReason::OutputLimit;
        immediate.result.thinking.requested_budget = resolved_options.execution.thinking.budget;
        // No output is licensed, so the cap never binds: effective equals requested.
        immediate.result.thinking.effective_budget = resolved_options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds   = prepare_seconds;
        immediate.result.timings.total_seconds     = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else if constexpr (std::is_same_v<CoreState, std::unique_ptr<Impl::Inkling2Core>>) {
                auto submission = core->submit(std::move(*prompt.impl_->inkling2), prompt_summary,
                                               prepare_seconds, std::move(resolved_options), consumer_mode,
                                               std::move(observation), pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            } else {
                auto submission =
                    core->submit(std::move(prompt.impl_->value), prompt_summary, prepare_seconds,
                                 std::move(resolved_options), consumer_mode, std::move(observation),
                                 pending_deadline, prompt.impl_->summary_record);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> MemorySummary {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->memory_summary();
            }
        },
        impl_->core);
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->inkling2 != nullptr) { return {}; }
    return impl_->frontend().media_cache_summary();
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    RuntimeStats stats = std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
    impl_->add_store_stats(stats);
    return stats;
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

ContextStoreFlushReport Engine::flush_context_store(std::chrono::milliseconds budget) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->flush_store(budget);
}

ResidencyStatus Engine::suspend(std::optional<bool> auto_resume) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& core) -> ResidencyStatus {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                throw std::invalid_argument("model suspend is not available for this Engine");
            } else {
                return core->suspend(auto_resume);
            }
        },
        impl_->core);
}

ResidencyStatus Engine::resume() {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& core) -> ResidencyStatus {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                throw std::invalid_argument("model suspend is not available for this Engine");
            } else {
                return core->resume();
            }
        },
        impl_->core);
}

ResidencyStatus Engine::residency() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& core) -> ResidencyStatus {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate> ||
                          std::is_same_v<CoreState, std::unique_ptr<Impl::ScoringCore>>) {
                return ResidencyStatus{};
            } else {
                return core->residency();
            }
        },
        impl_->core);
}

bool Engine::has_failed() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate> ||
                          std::is_same_v<CoreState, std::unique_ptr<Engine::Impl::ScoringCore>>) {
                return false;
            } else {
                return core != nullptr && core->has_failed();
            }
        },
        impl_->core);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_memory_peaks();
            }
        },
        impl_->core);
}

bool artifact_takes_video(const std::filesystem::path& artifact) noexcept {
    return runtime::model_traits(runtime::identify_model_program(artifact)).takes_video;
}

std::uint32_t artifact_default_max_concurrency(const std::filesystem::path& artifact) noexcept {
    return runtime::model_traits(runtime::identify_model_program(artifact)).default_concurrency;
}

std::uint32_t artifact_default_mtp_drafts(const std::filesystem::path& artifact, std::uint32_t max_concurrency) noexcept {
    const std::uint32_t drafts = runtime::nemochonk_default_drafts(max_concurrency);
    const bool supported       = drafts != 0 && runtime::identify_model_program(artifact) == runtime::ModelProgram::NemoChonk &&
                                 runtime::nemochonk_artifact_has_mtp(artifact);
    return supported ? drafts : 0U;
}

} // namespace ninfer
