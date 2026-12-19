// Written for NInfer-3090. See program.h.

#include "models/nanbeige/program/program.h"

#include "models/nanbeige/program/dflash2_drafter.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::nanbeige {

namespace {

// Accounting unit for the KV pages the Engine's ledgers count (the forward owns the real layout).
constexpr std::uint32_t kPageTokens = 256;

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string("nanbeige program: ") + what + ": " + cudaGetErrorString(error)); }
}

double seconds_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t elapsed_ns(std::chrono::steady_clock::time_point since) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - since).count());
}

} // namespace

struct RequestBasePlan::Impl {
    runtime::RequestPlanSummary summary;
    qwen3_5::PreparedContextCache context_cache;
    ResolvedSamplingParameters sampling;
    std::vector<TokenId> prompt;
    bool reuse = false; // the request may start from a held sequence and leaves checkpoints behind
};

RequestBasePlan::RequestBasePlan(std::shared_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }
const qwen3_5::PreparedContextCache& RequestBasePlan::context_cache() const noexcept { return impl_->context_cache; }

Program::Program(Forward& forward, DeviceContext& device, ProgramOptions options)
    : forward_(forward), device_(device), options_(options) {
    if (options_.max_context == 0 || options_.prefill_chunk == 0 || options_.token_domain == 0) {
        throw std::invalid_argument("nanbeige program: max_context, prefill_chunk and token_domain must be nonzero");
    }
    host_logits_.resize(options_.token_domain);
    mask_words_.resize((options_.token_domain + 31U) / 32U);
}

Program::~Program() noexcept {
    // Nothing of the forward's work may still be reading the buffers the Engine frees after this.
    (void)cudaStreamSynchronize(device_.stream);
}

// ---------------------------------------------------------------------------------------- admission
RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    auto data = qwen3_5::PreparedPromptAccess::take(std::move(prompt));
    if (data.token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (data.token_ids.size() > options_.max_context) { throw std::invalid_argument("prompt exceeds configured context capacity"); }
    if (data.has_media()) { throw std::invalid_argument("Nanbeige takes text only in this release"); }
    if (data.external_prefix_tokens != 0 || data.steering >= 0 || data.lora >= 0) {
        throw std::invalid_argument("Nanbeige has no prompt grafts, steering vectors or LoRA adapters");
    }
    for (const TokenId id : data.token_ids) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= options_.token_domain) {
            throw std::invalid_argument("prompt contains token outside the public token domain");
        }
    }
    auto base                              = std::make_shared<RequestBasePlan::Impl>();
    const auto n                           = static_cast<std::uint32_t>(data.token_ids.size());
    base->summary.prompt_tokens            = n;
    base->summary.reported_prompt_tokens   = n;
    base->summary.requested_output_tokens  = options.requested_output_tokens;
    const std::uint32_t capacity_output    = options_.max_context - n + 1U;
    base->summary.effective_output_tokens  = std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason   = options.requested_output_tokens <= capacity_output ? FinishReason::OutputLimit
                                                                                                 : FinishReason::ContextCapacity;
    base->summary.publish_continuation     = false; // no context cache: nothing is published, only held
    base->reuse                            = options.allow_prefix_reuse && data.identity.reusable;
    base->context_cache                    = data.context_cache;
    base->sampling                         = options.sampling;
    base->prompt                           = std::move(data.token_ids);
    return RequestBasePlan(std::move(base));
}

CheckpointHandle Program::install_external_checkpoint(const qwen3_5::PromptGraft&) {
    throw std::invalid_argument("Nanbeige has no prompt grafts (they need the context cache)");
}

std::optional<SourceCandidate> Program::inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> checkpoint, bool,
                                                       std::span<const CheckpointHandle>, std::span<const CheckpointHandle>) const {
    if (checkpoint) { return std::nullopt; } // no checkpoint handle exists
    SourceCandidate out;
    out.reused_tokens  = plan_reuse(*base.impl_).tokens;
    out.remaining_work = prefill_work(base, out.reused_tokens, base.summary().prompt_tokens);
    return out;
}

PrefixReuse Program::plan_reuse(const RequestBasePlan::Impl& base) const {
    if (!base.reuse || held_.empty() || held_.size() != static_cast<std::size_t>(forward_.position())) { return {}; }
    std::vector<std::uint32_t> positions;
    positions.reserve(checkpoints_.size());
    for (const auto& checkpoint : checkpoints_) { positions.push_back(checkpoint.position); }
    return plan_prefix_reuse(base.prompt, held_, positions);
}

void Program::drop_held() noexcept {
    held_.clear();
    checkpoints_.clear();
}

void Program::capture_checkpoint(std::uint32_t position) noexcept {
    if (position == 0 || forward_.position() != static_cast<std::int32_t>(position)) { return; }
    for (const auto& checkpoint : checkpoints_) {
        if (checkpoint.position == position) { return; }
    }
    try {
        HeldCheckpoint slot;
        if (checkpoints_.size() >= kMaxCheckpoints) { // the oldest goes; its storage serves the new one
            slot = std::move(checkpoints_.front());
            checkpoints_.erase(checkpoints_.begin());
        }
        forward_.capture(slot.state);
        slot.position = position;
        checkpoints_.push_back(std::move(slot));
    } catch (const std::exception&) {
        // No room for a few MiB: this request leaves no checkpoint, which only costs a later request its reuse.
    }
}

qwen3_5::PrefixShortlistKey Program::checkpoint_key(CheckpointHandle, std::uint32_t) const {
    throw std::logic_error("Nanbeige has no context cache");
}
CheckpointSummary Program::checkpoint_summary(CheckpointHandle) const { throw std::logic_error("Nanbeige has no context cache"); }
CheckpointMetadata Program::checkpoint_metadata(CheckpointHandle) const { throw std::logic_error("Nanbeige has no context cache"); }

runtime::PrefillWork Program::prefill_work(const RequestBasePlan&, std::uint32_t begin, std::uint32_t end) const {
    return runtime::make_prefill_work(begin, end > begin ? end - begin : 0, 0, 0, options_.prefill_chunk);
}

BindingReservation Program::start_binding(const RequestBasePlan& plan, runtime::LaneId lane, const SourceCandidate& source,
                                          ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    BindingReservation out;
    if (resume != nullptr || source.checkpoint) {
        out.source_valid = false; // nothing is ever paused or stored here
        return out;
    }
    if (lane.value != 0 || lane_.phase != Phase::Free || binding_ || pending_ != 0) {
        throw std::logic_error("Nanbeige: binding on a busy lane (it serves one request at a time)");
    }
    const auto& base  = *plan.impl_;
    PrefixReuse reuse = plan_reuse(base);
    // The Engine priced the source when the held sequence was what it is now; a different one is not the source
    // it chose (the Engine asks again).
    if (source.reused_tokens != reuse.tokens) {
        out.source_valid = false;
        return out;
    }
    lane_            = Lane{};
    lane_.reuse      = reuse;
    lane_.phase      = Phase::Binding;
    lane_.base       = plan.impl_;
    lane_.extent     = std::min(options_.max_context, base.summary.prompt_tokens + base.summary.effective_output_tokens);
    lane_.admitted   = Clock::now();
    ++epoch_;
    binding_     = true;
    out.reserved = true;
    return out;
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    ContextProgress out;
    out.kind = ContextOperationKind::Bind;
    if (!binding_) { return out; }
    binding_     = false;
    out.advanced = true;
    out.complete = true;
    if (cancellation.requested()) {
        release_lane();
        return out; // not published: the Engine completes the request as cancelled
    }
    const auto& base   = *lane_.base;
    lane_.history      = base.prompt;
    // N-gram copy index for this request (NB-014): built over the prompt, caught up lazily with
    // committed tokens at each proposal. No boundary tokens (verification licenses every token,
    // so a copy spanning a special token costs throughput only, never correctness).
    ngram_index_.reset();
    if (options_.ngram_draft_tokens > 0) {
        ngram_index_.emplace(qwen3_5::detail::ngram_index_capacity(options_.max_context),
                             std::vector<TokenId>{});
        ngram_index_->index_prompt(lane_.history, 0, {});
    }
    lane_.prompt_tokens = base.summary.prompt_tokens;
    lane_.state_tokens = lane_.reuse.tokens;
    if (lane_.reuse.tokens != 0) { // the forward's state is brought to the reused position
        try {
            if (lane_.reuse.checkpoint) { forward_.restore(checkpoints_.at(*lane_.reuse.checkpoint).state); }
        } catch (...) {
            drop_held();
            release_lane();
            throw;
        }
        held_.resize(lane_.reuse.tokens);
        if (drafter_ != nullptr) {
            drafter_->resume(std::span<const std::int32_t>(
                lane_.history.data(), lane_.reuse.tokens + 1));
        }
    }
    lane_.rng.seed(base.sampling.seed != 0 ? base.sampling.seed : entropy_seed());
    lane_.begin = {.prompt_tokens        = lane_.prompt_tokens,
                   .reused_prompt_tokens = lane_.reuse.tokens,
                   .prefix_reuse_path    = lane_.reuse.tokens != 0 ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
    lane_.phase = Phase::Prefill;
    out.published = true;
    out.sequence  = handle();
    return out;
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    for (const auto& unit : units) {
        require_sequence(unit.sequence);
        if (unit.kind == ExecutionUnitKind::Replay) { throw std::logic_error("Nanbeige does not pause, so it never replays"); }
    }
    return {.reserved = true}; // the whole extent belongs to the one lane
}

// ---------------------------------------------------------------------------------------- execution
SequenceHandle Program::handle() const noexcept {
    SequenceHandle out;
    out.owner_ = this;
    out.epoch_ = epoch_;
    return out;
}

bool Program::valid(SequenceHandle sequence) const noexcept {
    return sequence.owner_ == this && sequence.epoch_ == epoch_ && lane_.phase != Phase::Free;
}

void Program::require_sequence(SequenceHandle sequence) const {
    if (!valid(sequence)) { throw std::logic_error("Nanbeige: unknown or released sequence"); }
}

void Program::release_lane() noexcept {
    if (lane_.base && !lane_.base->reuse) { drop_held(); } // an opt-out request leaves nothing for a later one
    lane_ = Lane{};
    spec_rounds_ = spec_drafted_ = spec_accepted_ = spec_fallback_ = 0;
    ngram_rounds_ = ngram_drafted_ = ngram_accepted_ = 0;
    spec_accepted_per_position_.clear();
    ++epoch_; // handles to the released request go stale
    binding_ = false;
}

void Program::run_forward(std::size_t from, std::size_t to) {
    // Running from `from` rewrites the state after it: checkpoints of later positions are no longer the sequence's.
    std::erase_if(checkpoints_, [&](const HeldCheckpoint& checkpoint) { return checkpoint.position > from; });
    if (from == 0) { drop_held(); }
    held_.resize(std::min(held_.size(), from));
    std::size_t at = from;
    try {
        while (at < to) {
            const std::size_t width = std::min<std::size_t>(to - at, options_.prefill_chunk);
            logits_ = &forward_.run(std::span<const std::int32_t>(lane_.history.data() + at, width), static_cast<std::int32_t>(at));
            if (drafter_ != nullptr) {
                drafter_->commit(lane_.history, static_cast<std::int64_t>(at),
                                 static_cast<std::int32_t>(width), static_cast<std::int32_t>(width));
            }
            held_.insert(held_.end(), lane_.history.begin() + static_cast<std::ptrdiff_t>(at),
                         lane_.history.begin() + static_cast<std::ptrdiff_t>(at + width));
            at += width;
        }
        cuda_ok(cudaStreamSynchronize(device_.stream), "forward");
    } catch (...) {
        drop_held(); // the state is partly advanced
        throw;
    }
    lane_.state_tokens = static_cast<std::uint32_t>(to);
}

TokenId Program::sample_next(runtime::TokenMaskProvider* masks, bool& constraint_failed, bool& numerical_failure) {
    // The forward's logits are the last call's (run() returns the same device tensor every time).
    if (logits_ == nullptr) { throw std::logic_error("nanbeige program: sampling before any forward call"); }
    cuda_ok(cudaMemcpyAsync(host_logits_.data(), logits_->data, host_logits_.size() * sizeof(float), cudaMemcpyDeviceToHost, device_.stream),
            "logits download");
    cuda_ok(cudaStreamSynchronize(device_.stream), "logits sync");
    std::span<const std::uint32_t> mask;
    constraint_failed = false;
    numerical_failure = false;
    if (masks != nullptr && masks->constrained(0)) {
        const std::uint32_t dead = masks->fill(0, {}, std::span<std::uint32_t>(mask_words_));
        masks->uploaded(0, mask_words_.size() * 4);
        constraint_failed = (dead & 1U) != 0;
        mask              = mask_words_;
    }
    const TokenId token = sample_host(host_logits_, lane_.base->sampling, lane_.generated, mask, lane_.rng);
    if (token == kNonFiniteLogit) {
        numerical_failure = true; // the Engine ends the request with a numerical failure
        return 0;
    }
    if (token < 0) {
        // Nothing licensed. The grammar's own dead-end bit (already in constraint_failed) says the mask left no
        // legal token; otherwise a legal token existed and every licensed logit was -infinity: a numerical fault.
        if (!constraint_failed) { numerical_failure = true; }
        return 0;
    }
    return token;
}

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing,
                                         runtime::TokenMaskProvider* masks, std::uint32_t, std::uint32_t) {
    const auto start = Clock::now();
    require_sequence(sequence);
    if (lane_.phase != Phase::Prefill || pending_ != 0) { throw std::logic_error("Nanbeige: prefill on a lane that is not prefilling"); }
    PrefillProgress out;
    out.summary = lane_.begin;
    try {
        const std::uint32_t remaining = lane_.prompt_tokens - lane_.state_tokens;
        std::uint32_t width           = std::min(remaining, options_.prefill_chunk);
        // A later request that agrees with this prompt up to its last token (a follow-up turn whose template
        // rewrites the end of this one, or a retry) restarts there: the chunk stops one token short of the end and
        // the state at that position is saved. The single token that follows is one decode-sized step.
        const std::uint32_t last = lane_.prompt_tokens - 1;
        const bool keep_last     = lane_.base->reuse && last != 0;
        if (keep_last && lane_.state_tokens < last && lane_.state_tokens + width > last) { width = last - lane_.state_tokens; }
        if (keep_last && lane_.state_tokens == last) { capture_checkpoint(last); }
        out.processed_prompt_tokens   = width;
        out.complete                  = width == remaining;
        const auto wait               = Clock::now();
        run_forward(lane_.state_tokens, lane_.state_tokens + width);
        out.timing.device_wait_ns = elapsed_ns(wait);
        if (keep_last && lane_.state_tokens == last) { capture_checkpoint(last); }
        if (out.complete) {
            bool failed = false, numerical = false;
            pending_tokens_.assign(1, sample_next(masks, failed, numerical));
            pending_          = ++transaction_;
            lane_.phase       = Phase::Pending;
            PendingBatch batch;
            batch.owner_              = this;
            batch.transaction_        = pending_;
            batch.tokens_             = pending_tokens_;
            batch.row_counts_         = {1};
            batch.row_stride_         = 1;
            batch.constraint_failed_  = failed;
            batch.token_domain_failed_ = numerical;
            batch.timing_             = out.timing;
            out.pending.emplace(std::move(batch));
        }
        out.timing.submit_host_ns = elapsed_ns(start) - std::min(elapsed_ns(start), out.timing.device_wait_ns);
        lane_.prefill_seconds += seconds_between(start, Clock::now());
        return out;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        release_lane();
        throw;
    }
}

ReplayProgress Program::advance_replay(SequenceHandle, runtime::ExecutionTiming*) {
    throw std::logic_error("Nanbeige does not pause, so it never replays");
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    if (sequences.size() != 1 || budgets.size() != 1) { throw std::invalid_argument("Nanbeige: a decode round has one row (one lane)"); }
    require_sequence(sequences[0]);
    if (lane_.phase != Phase::Decode || pending_ != 0 || lane_.history.size() != lane_.state_tokens + 1ULL) {
        throw std::logic_error("Nanbeige: decode row is not at a committed frontier");
    }
    try {
        runtime::ExecutionTiming timing;
        // N-gram speculative round (NB-014): greedy requests only (temperature 0, no penalties,
        // no grammar mask -- the conditions under which sample_host is a plain argmax, which is
        // what verification compares drafts against). The proposer copies from committed
        // history; one multi-token forward verifies every draft; the accepted prefix plus the
        // bonus token at the first mismatch is licensed. Rejected rows are dead KV (rewound).
        const auto& sampling = lane_.base->sampling;
        const bool greedy    = sampling.temperature <= 0.0F && sampling.presence_penalty == 0.0F &&
                               sampling.frequency_penalty == 0.0F;
        // DFlash2 speculative round (NB-017): greedy only, like the n-gram round below.
        // The drafter proposes a block after the anchor; one multi-token forward verifies it
        // (taps written by that call commit the accepted prefix); the bonus token at the first
        // mismatch is licensed. Takes precedence over the n-gram round when both are enabled.
        if (drafter_ != nullptr && masks == nullptr && greedy &&
            drafter_->ready(std::span<const TokenId>(lane_.history))) {
            const std::uint32_t pos = lane_.state_tokens;
            std::uint32_t room      = pos + 1 < options_.max_context
                                          ? options_.max_context - (pos + 1)
                                          : 0;
            std::uint32_t kmax      = std::min({static_cast<std::uint32_t>(drafter_->max_drafts()),
                                                room,
                                                budgets[0].generated_tokens_remaining > 0
                                                    ? budgets[0].generated_tokens_remaining - 1
                                                    : 0U,
                                                options_.prefill_chunk > 0
                                                    ? options_.prefill_chunk - 1
                                                    : 0U,
                                                static_cast<std::uint32_t>(
                                                    Forward::kMaxMultiLogitsColumns) -
                                                    1});
            if (kmax > 0) {
                std::vector<std::int32_t> drafts =
                    drafter_->draft(std::span<const TokenId>(lane_.history),
                                    static_cast<std::int32_t>(kmax));
                if (!drafts.empty()) {
                    std::vector<std::int32_t> verify;
                    verify.reserve(drafts.size() + 1);
                    verify.push_back(lane_.history.back());
                    verify.insert(verify.end(), drafts.begin(), drafts.end());
                    const Tensor& all = forward_.run_all_logits(
                        verify, static_cast<std::int32_t>(pos));
                    const std::size_t width = verify.size();
                    host_logits_multi_.assign(
                        static_cast<std::size_t>(options_.token_domain) * width, 0.0F);
                    cuda_ok(cudaMemcpyAsync(host_logits_multi_.data(), all.data,
                                            host_logits_multi_.size() * sizeof(float),
                                            cudaMemcpyDeviceToHost, device_.stream),
                            "dflash2 verify logits download");
                    cuda_ok(cudaStreamSynchronize(device_.stream), "dflash2 verify logits sync");
                    const auto column_argmax = [&](std::size_t col, bool& finite) {
                        const float* column = host_logits_multi_.data() +
                                              col * options_.token_domain;
                        std::int32_t best   = 0;
                        for (std::uint32_t v = 1; v < options_.token_domain; ++v) {
                            if (column[v] > column[best]) { best = static_cast<std::int32_t>(v); }
                        }
                        finite = std::isfinite(column[best]);
                        return best;
                    };
                    bool finite              = true;
                    std::uint32_t accepted   = 0;
                    while (accepted < drafts.size()) {
                        bool col_finite = false;
                        const std::int32_t best = column_argmax(accepted, col_finite);
                        if (!col_finite) { finite = false; break; }
                        if (best != drafts[accepted]) { break; }
                        ++accepted;
                    }
                    bool bonus_finite        = false;
                    const std::int32_t bonus = finite ? column_argmax(accepted, bonus_finite) : 0;
                    if (finite && bonus_finite) {
                        const std::uint32_t frontier = pos + accepted + 1;
                        forward_.rewind_to(static_cast<std::int32_t>(frontier));
                        std::erase_if(checkpoints_, [&](const HeldCheckpoint& checkpoint) {
                            return checkpoint.position > frontier;
                        });
                        // Commit the settled positions (anchor + accepted drafts) to the drafter:
                        // their taps are the verify call's first accepted+1 columns.
                        std::vector<std::int32_t> ext_history = lane_.history;
                        ext_history.insert(ext_history.end(), drafts.begin(),
                                           drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                        drafter_->commit(ext_history, static_cast<std::int64_t>(pos),
                                         static_cast<std::int32_t>(width),
                                         static_cast<std::int32_t>(accepted + 1));
                        held_.push_back(lane_.history.back());
                        held_.insert(held_.end(), drafts.begin(),
                                     drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                        lane_.state_tokens = frontier;
                        pending_tokens_.assign(drafts.begin(),
                                               drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                        pending_tokens_.push_back(bonus);
                        ++spec_rounds_;
                        spec_drafted_  += drafts.size();
                        spec_accepted_ += accepted;
                        if (spec_accepted_per_position_.size() < drafts.size()) {
                            spec_accepted_per_position_.resize(drafts.size(), 0);
                        }
                        for (std::uint32_t i = 0; i < accepted; ++i) {
                            ++spec_accepted_per_position_[i];
                        }
                        pending_       = ++transaction_;
                        lane_.phase    = Phase::Pending;
                        timing.submit_host_ns = elapsed_ns(start);
                        lane_.decode_seconds += seconds_between(start, Clock::now());
                        PendingBatch batch;
                        batch.owner_              = this;
                        batch.transaction_        = pending_;
                        batch.tokens_             = pending_tokens_;
                        batch.row_counts_         = {static_cast<std::int32_t>(pending_tokens_.size())};
                        batch.row_stride_         = static_cast<std::uint32_t>(pending_tokens_.size());
                        batch.constraint_failed_  = false;
                        batch.token_domain_failed_ = false;
                        batch.timing_             = timing;
                        return batch;
                    }
                    ++spec_fallback_;
                    forward_.rewind_to(static_cast<std::int32_t>(pos)); // fall through to plain/ngram
                }
            }
        }
        if (options_.ngram_draft_tokens > 0 && ngram_index_.has_value() && masks == nullptr && greedy) {
            const std::uint32_t pos = lane_.state_tokens;
            std::uint32_t room      = pos + 1 < options_.max_context ? options_.max_context - (pos + 1) : 0;
            std::uint32_t kmax      = std::min({options_.ngram_draft_tokens, room,
                                                budgets[0].generated_tokens_remaining > 0
                                                    ? budgets[0].generated_tokens_remaining - 1
                                                    : 0U,
                                                options_.prefill_chunk > 0 ? options_.prefill_chunk - 1 : 0U,
                                                static_cast<std::uint32_t>(Forward::kMaxMultiLogitsColumns) - 1});
            if (kmax > 0) {
                auto match = ngram_index_->propose_for_round(std::span<const TokenId>(lane_.history), kmax, 0,
                                                             options_.ngram_min_match);
                if (!match.tokens.empty()) {
                    std::vector<std::int32_t> verify;
                    verify.reserve(match.tokens.size() + 1);
                    verify.push_back(lane_.history.back());
                    verify.insert(verify.end(), match.tokens.begin(), match.tokens.end());
                    const Tensor& all = forward_.run_all_logits(verify, static_cast<std::int32_t>(pos));
                    const std::size_t width = static_cast<std::size_t>(verify.size());
                    host_logits_multi_.assign(static_cast<std::size_t>(options_.token_domain) * width, 0.0F);
                    cuda_ok(cudaMemcpyAsync(host_logits_multi_.data(), all.data,
                                            host_logits_multi_.size() * sizeof(float),
                                            cudaMemcpyDeviceToHost, device_.stream),
                            "verify logits download");
                    cuda_ok(cudaStreamSynchronize(device_.stream), "verify logits sync");
                    const auto column_argmax = [&](std::size_t col, bool& finite) {
                        const float* column = host_logits_multi_.data() + col * options_.token_domain;
                        std::int32_t best   = 0;
                        for (std::uint32_t v = 1; v < options_.token_domain; ++v) {
                            if (column[v] > column[best]) { best = static_cast<std::int32_t>(v); }
                        }
                        finite = std::isfinite(column[best]);
                        return best;
                    };
                    bool finite = true;
                    std::uint32_t accepted = 0;
                    while (accepted < match.tokens.size()) {
                        bool col_finite = false;
                        const std::int32_t best = column_argmax(accepted, col_finite);
                        if (!col_finite) { finite = false; break; }
                        if (best != match.tokens[accepted]) { break; }
                        ++accepted;
                    }
                    bool bonus_finite = false;
                    const std::int32_t bonus = finite ? column_argmax(accepted, bonus_finite) : 0;
                    if (finite && bonus_finite) {
                        const std::uint32_t frontier = pos + accepted + 1;
                        forward_.rewind_to(static_cast<std::int32_t>(frontier));
                        std::erase_if(checkpoints_, [&](const HeldCheckpoint& checkpoint) {
                            return checkpoint.position > frontier;
                        });
                        held_.push_back(lane_.history.back());
                        held_.insert(held_.end(), match.tokens.begin(),
                                     match.tokens.begin() + static_cast<std::ptrdiff_t>(accepted));
                        lane_.state_tokens = frontier;
                        pending_tokens_.assign(match.tokens.begin(),
                                               match.tokens.begin() + static_cast<std::ptrdiff_t>(accepted));
                        pending_tokens_.push_back(bonus);
                        ++spec_rounds_;
                        spec_drafted_  += match.tokens.size();
                        spec_accepted_ += accepted;
                        ++ngram_rounds_;
                        ngram_drafted_  += match.tokens.size();
                        ngram_accepted_ += accepted;
                        pending_       = ++transaction_;
                        lane_.phase    = Phase::Pending;
                        timing.submit_host_ns = elapsed_ns(start);
                        lane_.decode_seconds += seconds_between(start, Clock::now());
                        PendingBatch batch;
                        batch.owner_              = this;
                        batch.transaction_        = pending_;
                        batch.tokens_             = pending_tokens_;
                        batch.row_counts_         = {static_cast<std::int32_t>(pending_tokens_.size())};
                        batch.row_stride_         = static_cast<std::uint32_t>(pending_tokens_.size());
                        batch.constraint_failed_  = false;
                        batch.token_domain_failed_ = false;
                        batch.timing_             = timing;
                        return batch;
                    }
                    forward_.rewind_to(static_cast<std::int32_t>(pos)); // fall through to the plain step
                }
            }
        }
        const auto wait = Clock::now();
        run_forward(lane_.state_tokens, lane_.state_tokens + 1); // the last committed token is the input
        timing.device_wait_ns = elapsed_ns(wait);
        bool failed = false, numerical = false;
        pending_tokens_.assign(1, sample_next(masks, failed, numerical));
        pending_              = ++transaction_;
        lane_.phase           = Phase::Pending;
        timing.submit_host_ns = elapsed_ns(start) - std::min(elapsed_ns(start), timing.device_wait_ns);
        lane_.decode_seconds += seconds_between(start, Clock::now());
        PendingBatch batch;
        batch.owner_             = this;
        batch.transaction_       = pending_;
        batch.tokens_            = pending_tokens_;
        batch.row_counts_        = {1};
        batch.row_stride_        = 1;
        batch.constraint_failed_ = failed;
        batch.token_domain_failed_ = numerical;
        batch.timing_            = timing;
        return batch;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        release_lane();
        throw;
    }
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                                       std::uint32_t stride, std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming* failed_timing) {
    const auto start = Clock::now();
    if (sequences.size() != 1 || stride == 0 || tokens.size() != stride) {
        throw std::invalid_argument("Nanbeige: forced tokens do not match their row");
    }
    require_sequence(sequences[0]);
    if (lane_.phase != Phase::Decode || pending_ != 0 || lane_.history.size() != lane_.state_tokens + 1ULL ||
        lane_.state_tokens + stride > options_.max_context) {
        throw std::logic_error("Nanbeige: forced tokens on a lane that is not at a committed frontier");
    }
    for (const TokenId token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= options_.token_domain) { throw std::invalid_argument("forced token outside the domain"); }
    }
    try {
        // The model reads the pending input token and every forced token but the last, which becomes the
        // next decode input.
        lane_.history.insert(lane_.history.end(), tokens.begin(), tokens.end());
        for (const TokenId token : tokens) { ++lane_.generated[token]; }
        run_forward(lane_.state_tokens, lane_.state_tokens + stride);
        runtime::ExecutionTiming timing;
        timing.submit_host_ns = elapsed_ns(start);
        lane_.decode_seconds += seconds_between(start, Clock::now());
        return timing;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        release_lane();
        throw;
    }
}

GenerationTimings Program::timings() const {
    GenerationTimings out;
    out.prefill_seconds     = lane_.prefill_seconds;
    out.decode_seconds      = lane_.decode_seconds;
    out.first_token_seconds = lane_.first_token_seconds;
    return out;
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions, runtime::CommitObservation,
                             runtime::ExecutionTiming*) {
    const auto start = Clock::now();
    if (pending.owner_ != this || pending.transaction_ != pending_ || pending_ == 0) {
        throw std::logic_error("Nanbeige: commit of a foreign or stale pending batch");
    }
    if (decisions.size() != 1) { throw std::logic_error("Nanbeige: commit decisions are not row aligned"); }
    const auto& d                = decisions[0];
    const bool constraint_failed = pending.constraint_failed_ || pending.token_domain_failed_;
    pending.owner_               = nullptr;
    pending_                     = 0;
    CommitResult out;
    out.row_count = 1;
    if (d.cancelled || d.failed) {
        if ((d.cancelled && d.failed) || (!d.cancelled && d.failed != constraint_failed) || d.accepted_tokens != 0 || !d.terminal) {
            release_lane();
            throw std::logic_error("Nanbeige: pending decision is invalid");
        }
        out.rows[0].timings     = timings();
        out.rows[0].disposition = d.failed ? runtime::CommitDisposition::FailedReleased : runtime::CommitDisposition::CancelledReleased;
        release_lane();
    } else {
        const std::size_t count = pending.tokens_.size();
        if (d.accepted_tokens == 0 || d.accepted_tokens > count) {
            release_lane();
            throw std::logic_error("Nanbeige: commit decision outside the pending row");
        }
        if (lane_.history.size() == lane_.prompt_tokens) { lane_.first_token_seconds = seconds_between(lane_.admitted, Clock::now()); }
        for (std::size_t i = 0; i < d.accepted_tokens; ++i) {
            lane_.history.push_back(pending.tokens_[i]);
            ++lane_.generated[pending.tokens_[i]];
        }
        if (static_cast<std::size_t>(d.accepted_tokens) < count) {
            // The licensed prefix is shorter than the verified round (budget or stop cut in):
            // rewind the forward frontier to the committed history's last unrun token.
            const std::uint32_t target = lane_.state_tokens - static_cast<std::uint32_t>(count - d.accepted_tokens);
            forward_.rewind_to(static_cast<std::int32_t>(target));
            lane_.state_tokens = target;
            held_.resize(target);
            std::erase_if(checkpoints_, [&](const HeldCheckpoint& checkpoint) {
                return checkpoint.position > target;
            });
        }
        auto& counters                 = out.rows[0].speculative_counters;
        counters.rounds                = spec_rounds_;
        counters.drafted_tokens        = spec_drafted_;
        counters.accepted_tokens       = spec_accepted_;
        counters.fallback_steps        = spec_fallback_;
        counters.ngram_rounds          = ngram_rounds_;
        counters.ngram_drafted_tokens  = ngram_drafted_;
        counters.ngram_accepted_tokens = ngram_accepted_;
        lane_.phase             = d.terminal ? Phase::Finishable : Phase::Decode;
        out.rows[0].disposition = d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
        out.rows[0].timings     = timings();
    }
    out.timing.post_host_ns = elapsed_ns(start);
    return out;
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    DiscardResult out;
    if (pending.owner_ != this || pending.transaction_ != pending_) { return out; }
    pending.owner_ = nullptr;
    pending_       = 0;
    out.row_count  = 1;
    release_lane();
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

SpeculativeStats Program::speculative_snapshot() const noexcept {
    SpeculativeStats stats;
    stats.enabled       = drafter_ != nullptr || options_.ngram_draft_tokens > 0;
    stats.backend       = drafter_ != nullptr ? SpeculativeBackend::DFlash2
                                              : SpeculativeBackend::None;
    stats.draft_window  = drafter_ != nullptr
                              ? static_cast<std::uint32_t>(drafter_->max_drafts())
                              : options_.ngram_draft_tokens;
    stats.rounds        = spec_rounds_;
    stats.drafted_tokens  = spec_drafted_;
    stats.accepted_tokens = spec_accepted_;
    stats.fallback_steps  = spec_fallback_;
    stats.accepted_per_position = spec_accepted_per_position_;
    stats.ngram_draft_tokens    = options_.ngram_draft_tokens;
    stats.ngram_rounds          = ngram_rounds_;
    stats.ngram_drafted_tokens  = ngram_drafted_;
    stats.ngram_accepted_tokens = ngram_accepted_;
    return stats;
}

FinishResult Program::finish(SequenceHandle sequence) noexcept {
    FinishResult out;
    if (!valid(sequence) || lane_.phase != Phase::Finishable || pending_ != 0) { return out; }
    out.timings = timings();
    out.speculative = speculative_snapshot();
    release_lane();
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

AbortResult Program::abort(SequenceHandle sequence) noexcept {
    AbortResult out;
    if (!valid(sequence) || pending_ != 0) { return out; }
    out.timings = timings();
    out.speculative = speculative_snapshot();
    (void)cudaStreamSynchronize(device_.stream);
    release_lane();
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

void Program::fail_all_cleanup() noexcept {
    (void)cudaStreamSynchronize(device_.stream);
    drop_held();
    pending_ = 0;
    release_lane();
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    out.capacity.state_slots   = 1;
    out.capacity.main_kv_pages = (options_.max_context + kPageTokens - 1) / kPageTokens;
    if (lane_.phase != Phase::Free) {
        out.occupied.state_slots   = 1;
        out.occupied.main_kv_pages = (std::max(lane_.extent, 1U) + kPageTokens - 1) / kPageTokens;
    }
    return out;
}

MemorySummary Program::memory_summary() const noexcept {
    MemorySummary out;
    out.device                      = device_.device;
    out.max_context                 = options_.max_context;
    out.kv_capacity                 = options_.max_context;
    out.kv_capacity_page_groups     = (options_.max_context + kPageTokens - 1) / kPageTokens;
    out.kv_capacity_max_page_groups = out.kv_capacity_page_groups;
    out.kv_cache                    = forward_.kv_storage();
    out.kv_payload_bytes            = forward_.device_bytes();
    for (const auto& checkpoint : checkpoints_) { out.kv_payload_bytes += checkpoint.state.device_bytes(); }
    return out;
}

CheckpointImage Program::export_checkpoints(std::span<const CheckpointHandle>, const std::optional<PreparedSessionKey>&, std::string_view,
                                            std::vector<std::uint8_t>) const {
    throw std::logic_error("Nanbeige has no context store");
}
std::size_t Program::checkpoint_image_host_bytes(std::span<const std::uint8_t>, std::string_view) const {
    throw std::invalid_argument("Nanbeige has no context store");
}
std::optional<ImportedCheckpoints> Program::import_checkpoints(std::span<const std::uint8_t>, std::string_view) {
    throw std::invalid_argument("Nanbeige has no context store");
}

} // namespace ninfer::models::nanbeige
