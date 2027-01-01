#include "serve/history_recorder.h"

#include "serve/generation_pace.h"

#include <algorithm>
#include <utility>

namespace ninfer::serve {
namespace {

std::int64_t unix_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// A counter below its last reading restarted with its Engine.
template <typename Value>
Value increase(Value now, Value before) {
    return now >= before ? now - before : now;
}

std::uint64_t count(int value) { return static_cast<std::uint64_t>(std::max(value, 0)); }

std::string outcome_name(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::Cancelled:
        return "cancelled";
    case ninfer::FinishReason::OutputLimit:
    case ninfer::FinishReason::ContextCapacity:
        return "length";
    default:
        return "stop";
    }
}

template <typename Context>
HistoryRequest describe(const Context& context, const std::string& model) {
    HistoryRequest out;
    out.finished_ms = unix_ms();
    out.model       = model;
    out.protocol    = context.protocol;
    out.media_items = context.media_item_count;
    out.tools       = context.tool_count;
    return out;
}

} // namespace

HistoryRecorder::HistoryRecorder(std::shared_ptr<HistoryStore> store, std::string model, int device,
                                 Stats stats, Gpu gpu)
    : store_(std::move(store)), model_(std::move(model)), device_(device), stats_(std::move(stats)),
      gpu_(std::move(gpu)), last_(stats_()), metered_(last_), last_energy_(gpu_().energy_joules),
      last_time_(std::chrono::steady_clock::now()) {}

HistoryRecorder::~HistoryRecorder() { stop(); }

void HistoryRecorder::done(const RequestLogContext& context, const GenerationOutcome& outcome) {
    const GenerationMetrics& metrics = outcome.metrics;
    HistoryRequest out               = describe(context, model_);
    out.outcome                      = outcome_name(outcome.finish_reason);
    out.prompt_tokens                = count(outcome.prompt_tokens);
    out.cached_tokens                = metrics.prefix_cache_hit_tokens;
    out.output_tokens                = count(outcome.completion_tokens);
    out.thinking_tokens              = count(outcome.reasoning_tokens);
    out.queue_seconds                = metrics.engine_timing.queue_wait_seconds;
    out.first_token_seconds          = metrics.ttft_seconds;
    out.total_seconds                = metrics.total_seconds;
    const GenerationPace pace{.completion_tokens = static_cast<std::uint32_t>(out.output_tokens),
                              .generation_wall_seconds = metrics.generation_wall_seconds};
    if (pace.inter_token_seconds() > 0.0) {
        out.tokens_per_second = 1.0 / pace.inter_token_seconds();
    }
    out.drafted_tokens  = metrics.speculative_draft_tokens;
    out.accepted_tokens = metrics.speculative_accepted_tokens;
    store_->add(std::move(out));
}

void HistoryRecorder::failed(const RequestLogContext& context, const RequestFailure& failure) {
    HistoryRequest out = describe(context, model_);
    const bool left    = failure.classification == RequestFailureClass::ClientDisconnected;
    out.outcome        = left ? "cancelled" : "failed";
    if (!left) { out.error = failure.error_code.empty() ? failure.error_type : failure.error_code; }
    out.total_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - context.started_at)
            .count();
    store_->add(std::move(out));
}

void HistoryRecorder::rejected(const RequestRejectionLogContext& context) {
    HistoryRequest out = describe(context, model_);
    out.outcome        = "rejected";
    out.error          = context.error.code.empty() ? context.error.type : context.error.code;
    store_->add(std::move(out));
}

void HistoryRecorder::start(std::chrono::milliseconds interval) {
    thread_ = std::thread([this, interval] {
        std::unique_lock lock(mutex_);
        // Energy is read every second: the closer the reading, the less of what the card did before
        // and after a request is counted with it.
        const auto step = std::min<std::chrono::milliseconds>(interval, std::chrono::seconds(1));
        while (!changed_.wait_for(lock, step, [this] { return stopping_; })) {
            if (std::chrono::steady_clock::now() - last_time_ >= interval) {
                sample();
            } else {
                meter(stats_(), gpu_());
            }
        }
        sample();
    });
}

void HistoryRecorder::stop() {
    if (!thread_.joinable()) { return; }
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

void HistoryRecorder::meter(const ninfer::RuntimeStats& now, const ninfer::GpuSample& gpu) {
    const bool worked = now.running_requests != 0 || metered_.running_requests != 0 ||
                        now.computed_prefill_tokens != metered_.computed_prefill_tokens ||
                        now.generated_tokens != metered_.generated_tokens;
    if (gpu.energy_joules && last_energy_) {
        // The store hears of a counter that went back even between requests.
        const bool reset = *gpu.energy_joules < *last_energy_;
        if (worked || reset) {
            const double joules = store_->claim_energy(device_, *last_energy_, *gpu.energy_joules);
            if (worked) { energy_ = energy_.value_or(0.0) + joules; }
        }
    }
    metered_     = now;
    last_energy_ = gpu.energy_joules;
}

void HistoryRecorder::sample() {
    const ninfer::RuntimeStats now = stats_();
    const ninfer::GpuSample gpu    = gpu_();
    const auto time                = std::chrono::steady_clock::now();
    meter(now, gpu);

    HistorySample out;
    out.at_ms           = unix_ms();
    out.model           = model_;
    out.seconds         = std::chrono::duration<double>(time - last_time_).count();
    out.prefill_tokens  = increase(now.computed_prefill_tokens, last_.computed_prefill_tokens);
    out.prefill_seconds = increase(now.prefill_seconds_total, last_.prefill_seconds_total);
    out.output_tokens   = increase(now.generated_tokens, last_.generated_tokens);
    out.decode_tokens   = increase(now.committed_decode_tokens, last_.committed_decode_tokens);
    out.decode_seconds  = increase(now.decode_seconds_total, last_.decode_seconds_total);
    out.drafted_tokens  = increase(now.speculative_draft_tokens, last_.speculative_draft_tokens);
    out.accepted_tokens =
        increase(now.speculative_accepted_tokens, last_.speculative_accepted_tokens);
    out.rounds     = increase(now.decode_rounds, last_.decode_rounds);
    out.row_rounds = increase(now.decode_row_rounds, last_.decode_row_rounds);
    out.energy_joules = energy_;
    if (gpu.temperature_celsius) { out.temperature_celsius = *gpu.temperature_celsius; }
    out.memory_used_bytes = gpu.memory_used_bytes;
    last_                 = now;
    last_time_            = time;
    // Idle time is left out, and energy taken without any count moving waits for the next sample.
    if (out.prefill_tokens != 0 || out.output_tokens != 0 || out.decode_seconds > 0.0) {
        energy_.reset();
        store_->add(std::move(out));
    }
}

} // namespace ninfer::serve
