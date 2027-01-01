#include <charconv>
#include "serve/generation_service.h"

#include "product/media_acquire/acquire.h"
#include "product/object_store/s3_object_store.h"
#include "serve/console_log.h"
#include "serve/translate.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

ApiError request_error_to_api_error(const ninfer::RequestError& exception,
                                    std::string_view constraint_param,
                                    std::span<const std::string> tool_schema_params) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    const auto tool_param = [&] {
        const std::string_view pointer = exception.pointer();
        const auto split               = pointer.find('/', 1);
        std::size_t index              = 0;
        if (pointer.starts_with('/') && split != std::string_view::npos) {
            const auto number = pointer.substr(1, split - 1);
            const auto parsed =
                std::from_chars(number.data(), number.data() + number.size(), index);
            if (parsed.ec == std::errc{} && parsed.ptr == number.data() + number.size() &&
                index < tool_schema_params.size() && !tool_schema_params[index].empty() &&
                (pointer.substr(split) == "/parameters" ||
                 pointer.substr(split).starts_with("/parameters/")))
                return tool_schema_params[index] + std::string(pointer.substr(split + 11));
        }
        return "tools" + exception.pointer();
    };
    switch (exception.kind()) {
    case ninfer::RequestErrorKind::InvalidToolConstraint:
        error.status = 400;
        error.code   = "invalid_tool_constraint";
        error.param  = tool_param();
        break;
    case ninfer::RequestErrorKind::InvalidGrammar:
    case ninfer::RequestErrorKind::InvalidChoice:
    case ninfer::RequestErrorKind::InvalidRegex:
    case ninfer::RequestErrorKind::ConstraintDeadEnd:
        error.status = 400;
        error.param  = constraint_param;
        error.code =
            exception.kind() == ninfer::RequestErrorKind::InvalidGrammar  ? "invalid_grammar"
            : exception.kind() == ninfer::RequestErrorKind::InvalidChoice ? "invalid_choice"
            : exception.kind() == ninfer::RequestErrorKind::InvalidRegex  ? "invalid_regex"
                                                                          : "constraint_dead_end";
        break;
    case ninfer::RequestErrorKind::InvalidJsonSchema:
    case ninfer::RequestErrorKind::UnsupportedJsonSchema:
    case ninfer::RequestErrorKind::UnsatisfiableJsonSchema:
        error.status = 400;
        error.param  = exception.source() == RequestErrorSource::Tools
                           ? tool_param()
                           : std::string(constraint_param) + exception.pointer();
        error.code = exception.kind() == ninfer::RequestErrorKind::InvalidJsonSchema
                         ? "invalid_json_schema"
                     : exception.kind() == ninfer::RequestErrorKind::UnsupportedJsonSchema
                         ? "unsupported_json_schema"
                         : "unsatisfiable_json_schema";
        break;
    case ninfer::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        break;
    case ninfer::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::RequestErrorKind::InvalidMedia:
        error.status = 400;
        error.code   = "invalid_media";
        break;
    case ninfer::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case ninfer::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::RequestErrorKind::Cancelled:
        error.param.clear();
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case ninfer::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    case ninfer::RequestErrorKind::LogprobsNotSupported:
        error.status = 400;
        error.param  = "logprobs";
        error.code   = "logprobs_not_supported";
        break;
    case ninfer::RequestErrorKind::NumericalFailure:
        error.param.clear();
        error.status = 500;
        error.type   = "server_error";
        error.code   = "numerical_failure";
        break;
    }
    return error;
}

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const ninfer::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninfer::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninfer::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninfer::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception, const char* code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

ninfer::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                 const std::function<bool()>& is_cancelled,
                                 std::size_t& remaining_bytes) {
    if (remaining_bytes == 0) {
        throw_media_error(ninfer::product::media_acquire::Error(
            ninfer::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    ninfer::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = ninfer::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const ninfer::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_media");
    }

    remaining_bytes -= source_bytes.size();
    ninfer::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninfer::MediaKind::Image : ninfer::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case ninfer::product::media_acquire::SourceKind::Path:
    case ninfer::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case ninfer::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case ninfer::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes               = std::move(source_bytes);
    media.image_resize_policy = part.image_resize_policy;
    return media;
}

void trim_cache_markers(std::vector<ninfer::PromptCacheMarker>& markers, std::uint32_t maximum) {
    std::vector<ninfer::PromptCacheMarker> unique;
    unique.reserve(markers.size());
    for (const ninfer::PromptCacheMarker& marker : markers) {
        if (std::find(unique.begin(), unique.end(), marker) == unique.end()) {
            unique.push_back(marker);
        }
    }
    if (unique.size() > maximum) {
        unique.erase(unique.begin(), unique.end() - static_cast<std::ptrdiff_t>(maximum));
    }
    markers = std::move(unique);
}

[[noreturn]] void
throw_request_error(const ninfer::RequestError& exception,
                    std::string_view constraint_param               = "structured_outputs.grammar",
                    std::span<const std::string> tool_schema_params = {}) {
    throw ApiException(request_error_to_api_error(exception, constraint_param, tool_schema_params));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(ninfer::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

class ServiceOutputSink final : public ninfer::OutputSink {
public:
    explicit ServiceOutputSink(const StreamSink& sink) : sink_(&sink) {}

    void start(ninfer::GenerationStart start) override {
        deliver([&] {
            if (sink_->on_start) { sink_->on_start(start); }
        });
    }

    void progress(ninfer::PromptProgress progress) override {
        deliver([&] {
            if (sink_->on_progress) { sink_->on_progress(progress); }
        });
    }

    void timing(ninfer::GenerationTimingObservation timing) override {
        deliver([&] {
            if (sink_->on_timing) { sink_->on_timing(timing); }
        });
    }

    void publish(ninfer::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        deliver([&] {
            if (delta.channel == ninfer::OutputChannel::Reasoning) {
                if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
            } else if (delta.channel == ninfer::OutputChannel::ToolCall) {
                if (sink_->on_tool_call) { sink_->on_tool_call(delta); }
            } else {
                if (sink_->on_content) { sink_->on_content(delta.text); }
            }
        });
    }

    [[nodiscard]] bool disconnected() const noexcept { return disconnected_; }

private:
    template <class Callback>
    void deliver(Callback&& callback) {
        if (disconnected_) { return; }
        try {
            callback();
        } catch (const ClientDisconnected&) { disconnected_ = true; }
    }

    const StreamSink* sink_ = nullptr;
    bool disconnected_      = false;
};

} // namespace

ninfer::EngineOptions make_engine_options(const ServeOptions& options) {
    ninfer::EngineOptions engine_options;
    engine_options.artifact_path            = options.artifact_path;
    engine_options.chat_template_path       = options.chat_template_path;
    engine_options.device                   = options.device;
    engine_options.max_context              = options.max_context;
    engine_options.kv_capacity              = options.kv_capacity;
    engine_options.fit_context_floor        = options.fit_context_floor;
    engine_options.max_concurrency          = options.max_concurrency;
    // NemoChonk batches decode across lanes, so without --max-concurrency it serves several requests at once.
    if (!options.max_concurrency_given) {
        engine_options.max_concurrency = std::max(options.max_concurrency, ninfer::artifact_default_max_concurrency(options.artifact_path));
    }
    engine_options.max_pending_requests     = options.max_pending_requests;
    engine_options.pending_timeout_ms       = options.pending_timeout_ms;
    engine_options.prefill_chunk            = options.prefill_chunk;
    engine_options.progress_anchor_tokens   = options.progress_anchor_tokens;
    engine_options.progress_anchors_shared  = options.progress_anchors_shared;
    engine_options.kv_cache                = options.kv_cache;
    engine_options.kv_layers               = options.kv_layers;
    engine_options.kv_value_means          = options.kv_value_means;
    engine_options.dense_q8                = options.dense_q8;
    engine_options.experts_mxfp8           = options.experts_mxfp8;
    engine_options.split_attention         = options.split_attention;
    engine_options.kv_rings                = options.kv_rings;
    engine_options.kv_cache_explicit       = options.kv_cache_explicit;
    engine_options.prefill_math            = options.prefill_math;
    engine_options.prefill_chunk_auto      = !options.prefill_chunk_explicit; // --prefill-chunk omitted
    engine_options.enable_vision            = options.enable_vision;
    engine_options.grafts                   = options.grafts;
    engine_options.loras                    = options.loras;
    engine_options.vision_residency         = options.vision_residency;
    engine_options.vision_max_merged_tokens = options.vision_max_merged_tokens;
    engine_options.use_cuda_graph           = options.use_cuda_graph;
    engine_options.flash_next               = options.flash_next;
    engine_options.lm_head_q4               = options.lm_head_q4;
    engine_options.lm_head_q6               = options.lm_head_q6;
    engine_options.embedding_q4             = options.embedding_q4;
    engine_options.embedding_q6             = options.embedding_q6;
    engine_options.mtp_experts_q4           = options.mtp_experts_q4;
    engine_options.gdn_state_fp16           = options.gdn_state_fp16;
    engine_options.numeric_tripwire.enabled   = options.numeric_tripwire;
    engine_options.numeric_tripwire.abs_limit = options.numeric_tripwire_limit;
    engine_options.admission_fit_check      = options.admission_fit_check;
    engine_options.admission_affinity       = options.admission_affinity;
    engine_options.suspend                  = options.suspend;
    engine_options.mlp_a8_decode            = options.mlp_a8_decode;
    engine_options.verify_a8                = options.verify_a8;
    engine_options.prefill_a8               = options.prefill_a8;
    engine_options.prefill_cublas           = options.prefill_cublas;
    engine_options.prefill_cublas_projections = options.prefill_cublas_projections;
    engine_options.speculative              = options.speculative;
    // Without --spec, a model that decodes one request faster with its own MTP layer drafts with it (NemoChonk).
    if (!options.spec_given && options.speculative.backend == SpeculativeBackend::None) {
        if (const std::uint32_t drafts = ninfer::artifact_default_mtp_drafts(options.artifact_path, engine_options.max_concurrency); drafts != 0) {
            engine_options.speculative.backend            = SpeculativeBackend::Mtp;
            engine_options.speculative.backend_by_default = true;
            engine_options.speculative.draft_tokens       = drafts;
            engine_options.speculative.proposal_head      = ProposalHead::Optimized;
        }
    }
    engine_options.relaxed_drafting         = options.relaxed_drafting;
    engine_options.draft_context_rows       = options.draft_context_rows;
    engine_options.context_cache            = options.context_cache;
    engine_options.prefill_schedule         = options.prefill_schedule;
    engine_options.lossy_prefill            = options.lossy_prefill;
    engine_options.context_store.directory  = options.context_store_path;
    engine_options.context_store.max_bytes =
        options.context_store_max_gib ? *options.context_store_max_gib << 30U : 0U;
    engine_options.context_store.ttl = std::chrono::hours(options.context_store_ttl_hours);
    engine_options.context_store.idle_persist =
        std::chrono::seconds(options.context_store_idle_seconds);
    engine_options.context_store.quiet = std::chrono::seconds(options.context_store_quiet_seconds);
    if (options.context_store_buffer_mib) {
        engine_options.context_store.buffer_bytes = *options.context_store_buffer_mib << 20U;
    }
    if (options.context_store_memory_mib) {
        engine_options.context_store.memory_bytes = *options.context_store_memory_mib << 20U;
    }
    engine_options.context_store.restore_budget =
        std::chrono::seconds(options.context_store_restore_seconds);
    engine_options.context_store.flush_budget =
        std::chrono::seconds(options.context_store_flush_seconds);
    engine_options.context_store.compress_chunks = options.context_store_compress;
    engine_options.context_store.peers           = options.context_store_peers;
    engine_options.context_store.peer_poll =
        std::chrono::milliseconds(options.context_store_peer_poll_ms);
    if (!options.context_store_s3_endpoint.empty()) {
        const auto environment = [](const char* primary, const char* fallback) {
            for (const char* name : {primary, fallback}) {
                if (const char* value = std::getenv(name); value != nullptr && *value != '\0') {
                    return std::string(value);
                }
            }
            return std::string();
        };
        product::S3Config s3;
        s3.endpoint      = options.context_store_s3_endpoint;
        s3.bucket        = options.context_store_s3_bucket;
        s3.region        = options.context_store_s3_region;
        s3.access_key    = environment("NINFER_S3_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID");
        s3.secret_key    = environment("NINFER_S3_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY");
        s3.session_token = environment("NINFER_S3_SESSION_TOKEN", "AWS_SESSION_TOKEN");
        if (s3.access_key.empty() || s3.secret_key.empty()) {
            throw std::invalid_argument(
                "--context-store-s3-endpoint needs NINFER_S3_ACCESS_KEY_ID and "
                "NINFER_S3_SECRET_ACCESS_KEY (or AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY) in "
                "the environment");
        }
        engine_options.context_store.remote        = product::make_s3_object_store(std::move(s3));
        engine_options.context_store.remote_prefix = options.context_store_s3_prefix;
        engine_options.context_store.remote_upload_delay =
            std::chrono::seconds(options.context_store_s3_upload_delay_seconds);
    }
    engine_options.devices                  = options.devices;
    engine_options.stage_layers             = options.stage_layers;
    engine_options.context_cost.preset_path = options.context_cost_presets;
    engine_options.media_cache_bytes        = options.media_cache_bytes;
    engine_options.media_live_bytes         = options.media_live_bytes;
    engine_options.media_preprocess_threads = options.media_preprocess_threads;
    return engine_options;
}

GenerationService::GenerationService(
    ServeOptions options, StartupObserver startup_observer,
    std::function<void(const ninfer::ContextStoreWriteEvent&)> store_listener,
    std::function<void(const ninfer::EngineFaultEvent&)> fault_listener,
    std::function<void(const ninfer::ContextStoreHydrationEvent&)> hydration_listener,
    std::function<void(const ninfer::NumericTripwireEvent&)> tripwire_listener)
    : options_(std::move(options)) {
    // Inline ECC on GDDR6X GeForce cards reserves ~6.25% of VRAM for checksums and taxes
    // memory bandwidth on every access. Decode is bandwidth-bound, so an ECC-enabled card
    // silently loses a large share of its published throughput and KV capacity while looking
    // exactly like an engine regression. ECC is off by default on GeForce; warn loudly when
    // someone (or some tool) left it on.
    {
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, options_.device) == cudaSuccess &&
            props.ECCEnabled != 0) {
            write_console_log(ConsoleLogLevel::Warning,
                              std::string("ECC is ENABLED on ") + props.name +
                                  ": GDDR6X stores ECC checksums in VRAM, costing ~6.25% of "
                                  "capacity (23,028 vs 24,564 MiB on a 24 GB card) and ~12% of "
                                  "memory bandwidth (measured 803 vs 902 GB/s on an RTX 3090 Ti). "
                                  "KV capacity and prefill suffer accordingly. ECC is off by "
                                  "default on GeForce; if this is not a deliberate reliability "
                                  "choice, disable it with `nvidia-smi -e 0` and reboot.");
        }
    }
    ninfer::EngineOptions engine_options = make_engine_options(options_);
    engine_options.startup_observer      = std::move(startup_observer);
    engine_options.context_store.listener = std::move(store_listener);
    engine_options.context_store.hydration_listener = std::move(hydration_listener);
    engine_options.fault_listener         = std::move(fault_listener);
    engine_options.numeric_tripwire.listener = std::move(tripwire_listener);
    engine_           = std::make_unique<ninfer::Engine>(std::move(engine_options));
    validate_route_defaults(options_, engine_->load_summary().architecture);
    // A context fit may have lowered the context; every request limit follows what was resolved.
    options_.max_context = engine_->options().max_context;
    options_.kv_capacity = engine_->options().kv_capacity;
    // So does admission: a model may run fewer requests at once than asked (Inkling-2 runs one).
    options_.max_concurrency = engine_->options().max_concurrency;
    request_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
    start_idle_sleeper();
}

GenerationService::GenerationService(ServeOptions options, NoEngine)
    : options_(std::move(options)) {}

void GenerationService::start_idle_sleeper() {
    if (options_.sleep_idle_seconds != 0) {
        idle_sleeper_ = std::thread([this] { idle_sleep_loop(); });
    }
}

void GenerationService::stop_idle_sleeper() {
    {
        std::lock_guard lock(idle_mutex_);
        idle_stop_ = true;
    }
    idle_cv_.notify_all();
    if (idle_sleeper_.joinable()) { idle_sleeper_.join(); }
}

GenerationService::~GenerationService() { stop_idle_sleeper(); }

// The one gate for every suspend (the /suspend route and the idle sleeper). A request counts in
// `request_capacity_->active` from acquire_request_lifetime, before it reaches the Engine (media and
// prompt preparation come in between), so the Engine's own idle check cannot see it yet. Holding the
// capacity mutex across the check and the suspend makes the two atomic with admission: a request
// arriving meanwhile waits for the suspend to finish and then sees a suspended model, exactly like
// one that arrived just after it. Lock order: capacity mutex, then the Engine's mutexes; the Engine
// never takes the capacity mutex.
ninfer::ResidencyStatus GenerationService::suspend(std::optional<bool> auto_resume) {
    std::lock_guard admission(request_capacity_->mutex);
    // Every suspend is refused while a request is admitted, whatever the residency state: a repeat
    // of /suspend on a suspended model would otherwise change auto_resume under a request that is
    // still preparing and then fails it at submit(). With active != 0 resident and suspended both
    // refuse (409 model_busy); a suspend or resume in flight holds the Engine's execution mutex,
    // which Engine::suspend waits for. With active == 0 the Engine decides: resident suspends,
    // suspended only updates auto_resume. The idle sleeper skips an already suspended model itself.
    if (request_capacity_->active != 0) {
        throw ninfer::RequestError(ninfer::RequestErrorKind::Overloaded,
                                   "model suspend requires an idle server");
    }
    return engine_->suspend(auto_resume);
}

ninfer::ResidencyStatus GenerationService::resume() { return engine_->resume(); }

ninfer::ContextStoreFlushReport
GenerationService::flush_context_store(std::chrono::milliseconds budget) {
    {
        std::lock_guard admission(request_capacity_->mutex);
        ++request_capacity_->active;
    }
    struct Release {
        RequestCapacity& capacity;
        ~Release() {
            std::lock_guard admission(capacity.mutex);
            --capacity.active;
        }
    } const release{*request_capacity_};
    // Without a store there is nothing to flush: answer so before waking a suspended model.
    if (!engine_->options().context_store.enabled()) {
        throw std::invalid_argument("the context store is off (--context-store)");
    }
    const auto residency = engine_->residency();
    if (residency.enabled && residency.state == ninfer::ModelResidency::Suspended) {
        (void)engine_->resume();
    }
    return engine_->flush_context_store(budget);
}

ninfer::ResidencyStatus GenerationService::residency() const { return engine_->residency(); }

// --sleep-idle-seconds: gives the model's device memory back once no request has been admitted for
// that long. suspend() checks admission and suspends under one lock, so a request that slips in
// between the sampling above and the call makes it refuse (not idle), and the next poll tries again.
void GenerationService::idle_sleep_loop() {
    const auto idle_for = std::chrono::seconds(options_.sleep_idle_seconds);
    auto idle_since     = Clock::now();
    std::unique_lock lock(idle_mutex_);
    while (!idle_stop_) {
        idle_cv_.wait_for(lock, std::chrono::milliseconds(250), [this] { return idle_stop_; });
        if (idle_stop_) { break; }
        if (admitted_requests() != 0) {
            idle_since = Clock::now();
            continue;
        }
        if (Clock::now() - idle_since < idle_for) { continue; }
        lock.unlock();
        try {
            if (residency().state != ninfer::ModelResidency::Suspended) {
                (void)suspend(std::nullopt);
            }
        } catch (const ninfer::RequestError&) {
            // Not idle after all: wait for the next quiet period.
        } catch (const std::exception&) {
            // A suspend that failed leaves the model resident; try again later.
        }
        lock.lock();
        idle_since = Clock::now();
    }
}

std::size_t GenerationService::admitted_requests() const {
    std::lock_guard lock(request_capacity_->mutex);
    return request_capacity_->active;
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_request_lifetime(DeadlinePolicy deadline_policy) const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(request_capacity_->mutex);
        if (request_capacity_->active >= request_capacity_->maximum) {
            throw_request_error(ninfer::RequestError(RequestErrorKind::Overloaded,
                                                     "inference request queue is full"));
        }
        ++request_capacity_->active;
    }
    try {
        const Clock::time_point deadline =
            deadline_policy == DeadlinePolicy::UnboundedStartup
                ? Clock::time_point::max()
                : started + std::chrono::milliseconds(options_.pending_timeout_ms);
        return std::make_shared<RequestLifetime>(request_capacity_, started, deadline);
    } catch (...) {
        std::lock_guard lock(request_capacity_->mutex);
        --request_capacity_->active;
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           GenerationConsumerMode consumer_mode,
                                           ninfer::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled,
                                           ContextCacheHints context_cache) const {
    return prepare_impl(request, consumer_mode, std::move(observation), std::move(is_cancelled),
                        std::move(context_cache),
                        options_.allow_prefix_reuse ? CacheParticipation::ReadWrite
                                                    : CacheParticipation::Disabled,
                        DeadlinePolicy::ClientPendingTimeout);
}

PreparedRequest GenerationService::prepare_impl(const GenerationRequest& request,
                                                GenerationConsumerMode consumer_mode,
                                                ninfer::GenerationObservationOptions observation,
                                                std::function<bool()> is_cancelled,
                                                ContextCacheHints context_cache,
                                                CacheParticipation cache_participation,
                                                DeadlinePolicy deadline_policy) const {
    PreparedRequest prepared;
    prepared.constraint_param               = request.constraint_param;
    for (const auto& tool : request.tools) prepared.tool_schema_params.push_back(tool.schema_param);
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    ninfer::RequestOptions request_options  = to_request_options(
        request, options_, semantics, cache_participation == CacheParticipation::ReadWrite);
    prepared.thinking_budget             = request_options.execution.thinking.budget;
    prepared.reasoning_effort            = semantics.reasoning_effort;
    prepared.requested_reasoning_effort  = semantics.requested_reasoning_effort;
    prepared.preserve_thinking           = semantics.preserve_thinking;
    prepared.requested_preserve_thinking = semantics.requested_preserve_thinking;
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    prepared.lifetime = acquire_request_lifetime(deadline_policy);

    try {
        const auto acquisition_started = Clock::now();
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                     remaining_media_bytes);
            });
        std::vector<PromptCacheMarker> protocol_markers = std::move(input.context_cache.markers);
        const bool protocol_allows_engine_automatic =
            input.context_cache.allow_engine_automatic_shared_prefixes;
        input.context_cache = std::move(context_cache);
        input.context_cache.markers.insert(input.context_cache.markers.end(),
                                           std::make_move_iterator(protocol_markers.begin()),
                                           std::make_move_iterator(protocol_markers.end()));
        input.context_cache.allow_engine_automatic_shared_prefixes =
            input.context_cache.allow_engine_automatic_shared_prefixes &&
            protocol_allows_engine_automatic;
        // Duplicate or surplus protocol markers are trimmed rather than rejected by the Frontend.
        trim_cache_markers(input.context_cache.markers,
                           static_cast<std::uint32_t>(ninfer::kMaximumExplicitPromptCacheMarkers));
        prepared.acquisition_seconds =
            std::chrono::duration<double>(Clock::now() - acquisition_started).count();
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        ninfer::PreparedPrompt prompt = engine_->prepare(std::move(input), control);
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        if (options_.lossy_prefill.enabled() && prompt.summary().product_prompt_unbounded &&
            !warned_unbounded_product_prompt_.exchange(true, std::memory_order_relaxed)) {
            write_console_log(ConsoleLogLevel::Warning,
                              "lossy prefill: a prompt declares tools but neither a system message "
                              "nor the end of its tool declarations could be located in the chat "
                              "template's output, so the product prompt's end is unknown; such "
                              "prompts prefill in full (shown once)");
        }
        prepared.enable_thinking = prompt.summary().starts_in_reasoning;
        if (request.logprobs_top_k && prepared.enable_thinking) {
            // The first token of a thinking request is reasoning, not an answer a caller can score.
            ApiError error;
            error.message = "logprobs are available only when thinking is disabled "
                            "(chat_template_kwargs.enable_thinking=false or reasoning_effort=none)";
            error.param   = "logprobs";
            error.code    = "logprobs_not_supported";
            throw ApiException(std::move(error));
        }
        if (!prepared.enable_thinking) {
            request_options.execution.thinking.budget.reset();
            request_options.execution.thinking.loop = ninfer::ReasoningLoopAction::Off;
            prepared.thinking_budget.reset();
            prepared.effective_thinking_budget.reset();
        }
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        if (request.derive_output_budget) {
            // The Engine reserves KV per execution unit and pauses a younger request when
            // concurrent growth exhausts the pool, so an omitted limit runs to the end of the
            // context: the same bound the Engine applies to any larger request.
            const std::uint32_t prompt_tokens = prompt.summary().prompt_tokens;
            request_options.execution.requested_output_tokens =
                prompt_tokens <= options_.max_context ? options_.max_context - prompt_tokens + 1U
                                                      : 1U;
        }
        request_options.execution.requested_output_tokens = bounded_output_budget(
            request_options.execution.requested_output_tokens, options_.max_output_tokens);
        prepared.requested_output_tokens =
            static_cast<int>(request_options.execution.requested_output_tokens);
        prepared.preparation             = prompt.preparation_stats();
        prepared.service_prepare_seconds = std::max(
            0.0, std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count() -
                     prepared.preparation.seconds);
        if (observation.first_token) {
            observation.first_token = [callback = std::move(observation.first_token),
                                       seconds  = prepared.service_prepare_seconds](
                                          ninfer::GenerationFirstTokenObservation first) {
                first.prepare_seconds += seconds;
                callback(first);
            };
        }
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              consumer_mode == GenerationConsumerMode::Streaming
                                                  ? ninfer::OutputConsumerMode::Streaming
                                                  : ninfer::OutputConsumerMode::Aggregate,
                                              std::move(observation), prepared.lifetime->deadline);
        prepared.sampling                  = prepared.generation.resolved_sampling();
        prepared.effective_thinking_budget = prepared.generation.effective_thinking_budget();
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception, request.constraint_param, prepared.tool_schema_params);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    return prepared;
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const Clock::time_point deadline =
        Clock::now() + std::chrono::milliseconds(options_.pending_timeout_ms);
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    try {
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninfer::kMaximumPromptMediaBytes);
        ninfer::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes);
            });
        check_preparation_control(deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(engine_->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

bool GenerationService::refused_before_start(const PreparedRequest& prepared,
                                             std::function<bool()> is_cancelled) const {
    return prepared.generation.wait_for_start(
               kStreamStartHold, ninfer::CancellationView(std::move(is_cancelled))) ==
           ninfer::GenerationStartState::Refused;
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) { output_sink = std::make_unique<ServiceOutputSink>(*sink); }
    ninfer::OutputSink* public_sink = output_sink.get();
    ninfer::CancellationView cancellation;
    if (is_cancelled || sink != nullptr) {
        cancellation = ninfer::CancellationView(
            [external = std::move(is_cancelled), sink, observed = output_sink.get()]() {
                return (observed && observed->disconnected()) || (external && external()) ||
                       (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
            });
    }

    ninfer::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const ninfer::RequestError& exception) {
        throw_request_error(exception, prepared.constraint_param, prepared.tool_schema_params);
    }
    GenerationOutcome outcome;
    outcome.text                = std::move(result.content);
    outcome.reasoning           = std::move(result.reasoning);
    outcome.prompt_tokens       = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens   = static_cast<int>(result.generated_token_ids.size());
    outcome.generated_token_ids = std::move(result.generated_token_ids);
    outcome.token_logprobs      = std::move(result.token_logprobs);
    outcome.reasoning_tokens    = static_cast<int>(result.reasoning_tokens);
    outcome.thinking            = result.thinking;
    outcome.constraint          = result.constraint;
    outcome.finish_reason       = result.finish_reason;
    outcome.matched_stop_string = std::move(result.matched_stop_string);

    outcome.metrics.prepare_seconds =
        prepared.service_prepare_seconds + result.timings.prepare_seconds;
    outcome.metrics.ttft_seconds =
        outcome.metrics.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds  = result.timings.vision_seconds;
    outcome.metrics.overlay_windows           = result.timings.overlay_windows;
    outcome.metrics.overlay_exclusive_windows = result.timings.overlay_exclusive_windows;
    outcome.metrics.overlay_ahead_windows     = result.timings.overlay_ahead_windows;
    outcome.metrics.overlay_window_seconds  = result.timings.overlay_window_seconds;
    outcome.metrics.overlay_evict_seconds   = result.timings.overlay_evict_seconds;
    outcome.metrics.overlay_restore_seconds = result.timings.overlay_restore_seconds;
    outcome.metrics.overlay_evicted_bytes   = result.timings.overlay_evicted_bytes;
    outcome.metrics.overlay_staged_bytes    = result.timings.overlay_staged_bytes;
    outcome.metrics.prefill_seconds         = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds          = result.timings.decode_seconds;
    outcome.metrics.prompt_wall_seconds     = result.timings.prompt_wall_seconds;
    outcome.metrics.generation_wall_seconds = result.timings.generation_wall_seconds;
    outcome.metrics.total_seconds = prepared.service_prepare_seconds + result.timings.total_seconds;
    outcome.metrics.engine_timing = result.engine_timing;
    outcome.metrics.first_output_timing         = std::move(result.first_output_timing);
    outcome.metrics.scheduling                  = result.scheduling;
    outcome.metrics.admission                   = result.admission;
    outcome.metrics.engine_request_id           = result.engine_request_id;
    outcome.metrics.computed_prefill_tokens     = result.computed_prefill_tokens;
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.lossy_prefill               = result.lossy_prefill;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);
    outcome.metrics.speculative_ngram_draft_tokens    = result.speculative.ngram_draft_tokens;
    outcome.metrics.speculative_ngram_rounds          = result.speculative.ngram_rounds;
    outcome.metrics.speculative_ngram_drafted_tokens  = result.speculative.ngram_drafted_tokens;
    outcome.metrics.speculative_ngram_accepted_tokens = result.speculative.ngram_accepted_tokens;
    outcome.metrics.speculative_adaptive_draft_tokens = result.speculative.adaptive_draft_tokens;
    outcome.metrics.speculative_adaptive_low_rounds   = result.speculative.adaptive_low_rounds;

    outcome.tool_calls      = std::move(result.tool_calls);
    outcome.tool_call_parse = result.tool_call_parse;
    return outcome;
}

void GenerationService::warmup() {
    // On its own thread, so it does not delay readiness. An error is not reported here: the first
    // request that needs the grammar compiles it again and answers with that error.
    tool_grammar_warmup_ =
        std::async(std::launch::async, [engine = engine_.get()] { engine->warm_tool_grammar(); });
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    ContentPart content;
    content.kind     = ContentKind::Text;
    content.text     = "hi";
    content.type_raw = "text";
    turn.content.push_back(std::move(content));
    request.messages.push_back(std::move(turn));
    request.max_tokens = 4;
    // Warmup runs outside the context cache, and a direct --default-graft exists only as a cached
    // checkpoint, so it opts out of the default graft.
    request.graft = std::string();
    // Warmup exercises the base model's graphs; a --default-lora would make it run eagerly.
    request.lora = std::string();
    PreparedRequest prepared =
        prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {}, {},
                     CacheParticipation::Disabled, DeadlinePolicy::UnboundedStartup);
    run(prepared, nullptr);
}

} // namespace ninfer::serve
