// Written for NInfer-3090. See program.h.

#include "models/nanbeige/program/program.h"

#include "models/nanbeige/program/dflash2_drafter.h"
#include "models/nanbeige/execution/verify_argmax.h"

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
    const std::uint32_t n_lanes = std::max<std::uint32_t>(options_.max_concurrency, 1);
    if (n_lanes > kMaximumConcurrency) {
        throw std::invalid_argument("nanbeige program: max_concurrency above the lane cap");
    }
    lanes_.resize(n_lanes);
    for (std::uint32_t i = 0; i < n_lanes; ++i) { lanes_[i].slot = i; }
    cur_ = &lanes_.front();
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
    if (lanes_.size() != 1) { return {}; } // held/checkpoint state exists only on the classic path
    const LaneState& state = lanes_.front();
    if (!base.reuse || state.held.empty() || state.held.size() != static_cast<std::size_t>(forward_.position())) { return {}; }
    std::vector<std::uint32_t> positions;
    positions.reserve(state.checkpoints.size());
    for (const auto& checkpoint : state.checkpoints) { positions.push_back(checkpoint.position); }
    return plan_prefix_reuse(base.prompt, state.held, positions);
}

void Program::drop_held() noexcept {
    cur_->held.clear();
    cur_->checkpoints.clear();
}

void Program::capture_checkpoint(std::uint32_t position) noexcept {
    if (lanes_.size() != 1 || position == 0 || forward_.position() != static_cast<std::int32_t>(position)) { return; }
    for (const auto& checkpoint : cur_->checkpoints) {
        if (checkpoint.position == position) { return; }
    }
    try {
        HeldCheckpoint slot;
        if (cur_->checkpoints.size() >= kMaxCheckpoints) { // the oldest goes; its storage serves the new one
            slot = std::move(cur_->checkpoints.front());
            cur_->checkpoints.erase(cur_->checkpoints.begin());
        }
        forward_.capture(slot.state);
        slot.position = position;
        cur_->checkpoints.push_back(std::move(slot));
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
    if (lane.value >= lanes_.size() || binding_ || pending_ != 0) {
        throw std::logic_error("Nanbeige: binding on a busy lane");
    }
    LaneState& state = lanes_[lane.value];
    if (state.lane.phase != Phase::Free) {
        throw std::logic_error("Nanbeige: binding on a busy lane (it serves one request at a time)");
    }
    cur_ = &state;
    const auto& base  = *plan.impl_;
    PrefixReuse reuse = plan_reuse(base);
    // The Engine priced the source when the held sequence was what it is now; a different one is not the source
    // it chose (the Engine asks again).
    if (source.reused_tokens != reuse.tokens) {
        out.source_valid = false;
        return out;
    }
    reset_lane(state);
    state.lane.reuse      = reuse;
    state.lane.phase      = Phase::Binding;
    state.lane.base       = plan.impl_;
    state.lane.extent     = std::min(options_.max_context, base.summary.prompt_tokens + base.summary.effective_output_tokens);
    state.lane.admitted   = Clock::now();
    state.epoch           = ++epoch_;
    binding_              = true;
    binding_lane_         = lane.value;
    out.reserved = true;
    return out;
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    ContextProgress out;
    out.kind = ContextOperationKind::Bind;
    if (!binding_) { return out; }
    cur_ = &lanes_[binding_lane_];
    binding_     = false;
    out.advanced = true;
    out.complete = true;
    if (cancellation.requested()) {
        release_lane(*cur_);
        return out; // not published: the Engine completes the request as cancelled
    }
    const auto& base   = *cur_->lane.base;
    cur_->lane.history      = base.prompt;
    // N-gram copy index for this request (NB-014): built over the prompt, caught up lazily with
    // committed tokens at each proposal. No boundary tokens (verification licenses every token,
    // so a copy spanning a special token costs throughput only, never correctness).
    cur_->ngram_index.reset();
    if (options_.ngram_draft_tokens > 0) {
        cur_->ngram_index.emplace(qwen3_5::detail::ngram_index_capacity(options_.max_context),
                             std::vector<TokenId>{});
        cur_->ngram_index->index_prompt(cur_->lane.history, 0, {});
    }
    cur_->lane.prompt_tokens = base.summary.prompt_tokens;
    cur_->lane.state_tokens = cur_->lane.reuse.tokens;
    if (cur_->lane.reuse.tokens != 0) { // the forward's state is brought to the reused position
        try {
            if (cur_->lane.reuse.checkpoint) { forward_.restore(cur_->checkpoints.at(*cur_->lane.reuse.checkpoint).state); }
        } catch (...) {
            drop_held();
            release_lane(*cur_);
            throw;
        }
        cur_->held.resize(cur_->lane.reuse.tokens);
        if (cur_->drafter != nullptr) {
            cur_->drafter->resume(std::span<const std::int32_t>(
                cur_->lane.history.data(), cur_->lane.reuse.tokens + 1));
        }
    }
    cur_->lane.rng.seed(base.sampling.seed != 0 ? base.sampling.seed : entropy_seed());
    cur_->lane.begin = {.prompt_tokens        = cur_->lane.prompt_tokens,
                   .reused_prompt_tokens = cur_->lane.reuse.tokens,
                   .prefix_reuse_path    = cur_->lane.reuse.tokens != 0 ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
    cur_->lane.phase = Phase::Prefill;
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
    out.epoch_ = cur_ != nullptr ? cur_->epoch : 0;
    return out;
}

bool Program::valid(SequenceHandle sequence) const noexcept {
    if (sequence.owner_ != this) { return false; }
    for (const auto& state : lanes_) {
        if (state.epoch == sequence.epoch_ && state.lane.phase != Phase::Free) { return true; }
    }
    return false;
}

void Program::require_sequence(SequenceHandle sequence) const {
    if (!valid(sequence)) { throw std::logic_error("Nanbeige: unknown or released sequence"); }
    for (auto& state : lanes_) {
        if (state.epoch == sequence.epoch_) { cur_ = &state; return; }
    }
}

Program::LaneState& Program::lane_state(SequenceHandle sequence) const {
    require_sequence(sequence);
    return *cur_;
}

void Program::reset_lane(LaneState& state) noexcept {
    if (state.lane.base && !state.lane.base->reuse) {
        state.held.clear();
        state.checkpoints.clear();
    }
    state.lane = Lane{};
    state.spec_rounds = state.spec_drafted = state.spec_accepted = state.spec_fallback = 0;
    state.ngram_rounds = state.ngram_drafted = state.ngram_accepted = 0;
    state.spec_accepted_per_position.clear();
    state.ngram_index.reset();
    state.logits = nullptr;
}

void Program::release_lane(LaneState& state) noexcept {
    reset_lane(state);
    state.epoch = ++epoch_; // handles to the released request go stale
    if (cur_ == &state) { cur_ = &lanes_.front(); }
    if (binding_lane_ == state.slot) { binding_ = false; }
}

void Program::run_forward(std::size_t from, std::size_t to) {
    // Running from `from` rewrites the state after it: checkpoints of later positions are no longer the sequence's.
    std::erase_if(cur_->checkpoints, [&](const HeldCheckpoint& checkpoint) { return checkpoint.position > from; });
    if (from == 0) { drop_held(); }
    cur_->held.resize(std::min(cur_->held.size(), from));
    std::size_t at = from;
    try {
        while (at < to) {
            const std::size_t width = std::min<std::size_t>(to - at, options_.prefill_chunk);
            cur_->logits = &forward_.run_in_slot(cur_->slot, std::span<const std::int32_t>(cur_->lane.history.data() + at, width), static_cast<std::int32_t>(at));
            if (cur_->drafter != nullptr) {
                cur_->drafter->commit(cur_->lane.history, static_cast<std::int64_t>(at),
                                 static_cast<std::int32_t>(width), static_cast<std::int32_t>(width));
            }
            cur_->held.insert(cur_->held.end(), cur_->lane.history.begin() + static_cast<std::ptrdiff_t>(at),
                         cur_->lane.history.begin() + static_cast<std::ptrdiff_t>(at + width));
            at += width;
        }
        cuda_ok(cudaStreamSynchronize(device_.stream), "forward");
    } catch (...) {
        drop_held(); // the state is partly advanced
        throw;
    }
    cur_->lane.state_tokens = static_cast<std::uint32_t>(to);
}

TokenId Program::sample_next(runtime::TokenMaskProvider* masks, std::uint32_t row, bool& constraint_failed,
                             bool& numerical_failure) {
    // The forward's logits are the last call's (run() returns the same device tensor every time).
    if (cur_->logits == nullptr) { throw std::logic_error("nanbeige program: sampling before any forward call"); }
    cuda_ok(cudaMemcpyAsync(host_logits_.data(), cur_->logits->data, host_logits_.size() * sizeof(float), cudaMemcpyDeviceToHost, device_.stream),
            "logits download");
    cuda_ok(cudaStreamSynchronize(device_.stream), "logits sync");
    std::span<const std::uint32_t> mask;
    constraint_failed = false;
    numerical_failure = false;
    if (masks != nullptr && masks->constrained(row)) {
        const std::uint32_t dead = masks->fill(row, {}, std::span<std::uint32_t>(mask_words_));
        masks->uploaded(row, mask_words_.size() * 4);
        constraint_failed = (dead & 1U) != 0;
        mask              = mask_words_;
    }
    const TokenId token = sample_host(host_logits_, cur_->lane.base->sampling, cur_->lane.generated, mask, cur_->lane.rng);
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
    if (cur_->lane.phase != Phase::Prefill || pending_ != 0) { throw std::logic_error("Nanbeige: prefill on a lane that is not prefilling"); }
    PrefillProgress out;
    out.summary = cur_->lane.begin;
    try {
        const std::uint32_t remaining = cur_->lane.prompt_tokens - cur_->lane.state_tokens;
        std::uint32_t width           = std::min(remaining, options_.prefill_chunk);
        // A later request that agrees with this prompt up to its last token (a follow-up turn whose template
        // rewrites the end of this one, or a retry) restarts there: the chunk stops one token short of the end and
        // the state at that position is saved. The single token that follows is one decode-sized step.
        const std::uint32_t last = cur_->lane.prompt_tokens - 1;
        const bool keep_last     = cur_->lane.base->reuse && last != 0;
        if (keep_last && cur_->lane.state_tokens < last && cur_->lane.state_tokens + width > last) { width = last - cur_->lane.state_tokens; }
        if (keep_last && cur_->lane.state_tokens == last) { capture_checkpoint(last); }
        out.processed_prompt_tokens   = width;
        out.complete                  = width == remaining;
        const auto wait               = Clock::now();
        run_forward(cur_->lane.state_tokens, cur_->lane.state_tokens + width);
        out.timing.device_wait_ns = elapsed_ns(wait);
        if (keep_last && cur_->lane.state_tokens == last) { capture_checkpoint(last); }
        if (out.complete) {
            bool failed = false, numerical = false;
            std::vector<TokenId> first{sample_next(masks, 0, failed, numerical)};
            pending_          = ++transaction_;
            pending_lanes_    = {cur_->slot};
            cur_->lane.phase       = Phase::Pending;
            PendingBatch batch;
            batch.owner_              = this;
            batch.transaction_        = pending_;
            batch.tokens_             = std::move(first);
            batch.row_counts_         = {1};
            batch.row_stride_         = 1;
            batch.constraint_failed_  = failed;
            batch.token_domain_failed_ = numerical;
            batch.timing_             = out.timing;
            out.pending.emplace(std::move(batch));
        }
        out.timing.submit_host_ns = elapsed_ns(start) - std::min(elapsed_ns(start), out.timing.device_wait_ns);
        cur_->lane.prefill_seconds += seconds_between(start, Clock::now());
        return out;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        release_lane(*cur_);
        throw;
    }
}

ReplayProgress Program::advance_replay(SequenceHandle, runtime::ExecutionTiming*) {
    throw std::logic_error("Nanbeige does not pause, so it never replays");
}

Program::VerifyOutcome Program::verify_round(const Tensor& all_logits, std::size_t width,
                                               std::span<const std::int32_t> drafts) {
    if (verify_ids_.bytes == 0) {
        verify_ids_   = DeviceBuffer(static_cast<std::size_t>(Forward::kMaxMultiLogitsColumns) * 4);
        verify_finite_ = DeviceBuffer(static_cast<std::size_t>(Forward::kMaxMultiLogitsColumns) * 4);
    }
    // The logits may be a padded batched slice (NB-026): reduce every real column, but the
    // acceptance loop below only ever reads the first `width` (drafts bound it).
    const std::size_t cols = static_cast<std::size_t>(all_logits.ne[1]);
    Tensor ids(verify_ids_.p, DType::I32, {static_cast<std::int32_t>(cols)});
    Tensor finite_flags(verify_finite_.p, DType::I32, {static_cast<std::int32_t>(cols)});
    verify_argmax_launch(all_logits, ids, finite_flags, device_.stream);
    host_verify_ids_.assign(cols, 0);
    host_verify_finite_.assign(cols, 0);
    cuda_ok(cudaMemcpyAsync(host_verify_ids_.data(), verify_ids_.p, cols * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, device_.stream),
            "verify argmax download");
    cuda_ok(cudaMemcpyAsync(host_verify_finite_.data(), verify_finite_.p, cols * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, device_.stream),
            "verify finite download");
    cuda_ok(cudaStreamSynchronize(device_.stream), "verify argmax sync");
    VerifyOutcome out;
    while (out.accepted < drafts.size()) {
        if (host_verify_finite_[out.accepted] == 0) { out.finite = false; break; }
        if (host_verify_ids_[out.accepted] != drafts[out.accepted]) { break; }
        ++out.accepted;
    }
    if (out.finite) {
        out.bonus        = host_verify_ids_[out.accepted];
        out.bonus_finite = host_verify_finite_[out.accepted] != 0;
    }
    return out;
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    if (sequences.empty() || sequences.size() != budgets.size() || sequences.size() > lanes_.size()) {
        throw std::invalid_argument("Nanbeige: decode round does not match the lane set");
    }
    if (pending_ != 0) {
        throw std::logic_error("Nanbeige: decode while a batch is pending");
    }
    // Per-lane work for this round. Speculative lanes draft first (cheap, per-lane), then every
    // speculative lane verifies in ONE batched forward (NB-026: projections share one dequant
    // pass); plain lanes step in one batched last-logits forward.
    struct Work {
        LaneState* st = nullptr;
        std::uint32_t budget = 0;
        bool dflash = false;
        std::vector<std::int32_t> drafts;
        std::vector<std::int32_t> verify; // anchor + drafts (speculative lanes)
        std::uint32_t pos = 0;
        std::vector<TokenId> row; // pending tokens once settled
        bool settled = false;
    };
    std::vector<Work> works;
    works.reserve(sequences.size());
    std::vector<LaneState*> involved;
    try {
        for (std::size_t i = 0; i < sequences.size(); ++i) {
            LaneState& st = lane_state(sequences[i]);
            involved.push_back(&st);
            if (st.lane.phase != Phase::Decode || st.lane.history.size() != st.lane.state_tokens + 1ULL) {
                throw std::logic_error("Nanbeige: decode row is not at a committed frontier");
            }
            Work work;
            work.st     = &st;
            work.budget = budgets[i].generated_tokens_remaining;
            work.pos    = st.lane.state_tokens;
            const auto& sampling = st.lane.base->sampling;
            const bool greedy    = sampling.temperature <= 0.0F && sampling.presence_penalty == 0.0F &&
                                   sampling.frequency_penalty == 0.0F;
            if (st.drafter != nullptr && masks == nullptr && greedy &&
                st.drafter->ready(std::span<const TokenId>(st.lane.history))) {
                std::uint32_t room = work.pos + 1 < options_.max_context
                                         ? options_.max_context - (work.pos + 1)
                                         : 0;
                std::uint32_t kmax = std::min({static_cast<std::uint32_t>(st.drafter->max_drafts()), room,
                                               work.budget > 0 ? work.budget - 1 : 0U,
                                               options_.prefill_chunk > 0 ? options_.prefill_chunk - 1 : 0U,
                                               static_cast<std::uint32_t>(Forward::kMaxMultiLogitsColumns) - 1});
                if (kmax > 0) {
                    work.drafts = st.drafter->draft(std::span<const TokenId>(st.lane.history),
                                                    static_cast<std::int32_t>(kmax));
                }
                work.dflash = true;
            }
            if (work.drafts.empty() && options_.ngram_draft_tokens > 0 && st.ngram_index.has_value() &&
                masks == nullptr && greedy) {
                std::uint32_t room = work.pos + 1 < options_.max_context
                                         ? options_.max_context - (work.pos + 1)
                                         : 0;
                std::uint32_t kmax = std::min({options_.ngram_draft_tokens, room,
                                               work.budget > 0 ? work.budget - 1 : 0U,
                                               options_.prefill_chunk > 0 ? options_.prefill_chunk - 1 : 0U,
                                               static_cast<std::uint32_t>(Forward::kMaxMultiLogitsColumns) - 1});
                if (kmax > 0) {
                    auto match = st.ngram_index->propose_for_round(
                        std::span<const TokenId>(st.lane.history), kmax, 0, options_.ngram_min_match);
                    work.drafts = std::move(match.tokens);
                    work.dflash = false;
                }
            }
            if (!work.drafts.empty()) {
                work.verify.reserve(work.drafts.size() + 1);
                work.verify.push_back(st.lane.history.back());
                work.verify.insert(work.verify.end(), work.drafts.begin(), work.drafts.end());
            }
            works.push_back(std::move(work));
        }

        runtime::ExecutionTiming timing;
        bool constraint_failed = false;
        bool numerical_failed = false;

        // --- speculative lanes: one batched verification forward ---
        std::vector<Work*> spec;
        for (auto& work : works) {
            if (!work.verify.empty()) { spec.push_back(&work); }
        }
        if (spec.size() == 1 && spec[0]->st->slot == 0 && lanes_.size() == 1) {
            // Single-lane fast path (NB-025): graphed all-positions forward, no padding.
            Work& work = *spec[0];
            const Tensor& all = forward_.run_all_logits(work.verify, static_cast<std::int32_t>(work.pos));
            const VerifyOutcome outcome = verify_round(all, work.verify.size(), work.drafts);
            cur_ = work.st;
            if (outcome.finite && outcome.bonus_finite) {
                const std::uint32_t accepted = outcome.accepted;
                const std::uint32_t frontier = work.pos + accepted + 1;
                forward_.rewind_slot(0, static_cast<std::int32_t>(frontier));
                std::erase_if(work.st->checkpoints, [&](const HeldCheckpoint& checkpoint) {
                    return checkpoint.position > frontier;
                });
                if (work.dflash) {
                    std::vector<std::int32_t> ext_history = work.st->lane.history;
                    ext_history.insert(ext_history.end(), work.drafts.begin(),
                                       work.drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                    work.st->drafter->commit(ext_history, static_cast<std::int64_t>(work.pos),
                                             static_cast<std::int32_t>(work.verify.size()),
                                             static_cast<std::int32_t>(accepted + 1));
                }
                work.st->held.push_back(work.st->lane.history.back());
                work.st->held.insert(work.st->held.end(), work.drafts.begin(),
                                     work.drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                work.st->lane.state_tokens = frontier;
                work.row.assign(work.drafts.begin(),
                                work.drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                work.row.push_back(outcome.bonus);
                ++work.st->spec_rounds;
                work.st->spec_drafted += work.drafts.size();
                work.st->spec_accepted += accepted;
                if (work.dflash) {
                    if (work.st->spec_accepted_per_position.size() < work.drafts.size()) {
                        work.st->spec_accepted_per_position.resize(work.drafts.size(), 0);
                    }
                    for (std::uint32_t i = 0; i < accepted; ++i) { ++work.st->spec_accepted_per_position[i]; }
                } else {
                    ++work.st->ngram_rounds;
                    work.st->ngram_drafted += work.drafts.size();
                    work.st->ngram_accepted += accepted;
                }
                work.settled = true;
            } else {
                if (work.dflash) { ++work.st->spec_fallback; }
                forward_.rewind_slot(0, static_cast<std::int32_t>(work.pos));
            }
        } else if (!spec.empty()) {
            std::uint32_t width = 0;
            for (const Work* work : spec) { width = std::max(width, static_cast<std::uint32_t>(work->verify.size())); }
            std::vector<std::vector<std::int32_t>> padded(spec.size());
            std::vector<Forward::BatchedRun> runs;
            runs.reserve(spec.size());
            for (std::size_t si = 0; si < spec.size(); ++si) {
                Work& work = *spec[si];
                padded[si] = work.verify;
                while (padded[si].size() < width) { padded[si].push_back(padded[si].back()); }
                runs.push_back(Forward::BatchedRun{std::span<const std::int32_t>(padded[si]),
                                                   static_cast<std::int32_t>(work.pos), work.st->slot});
            }
            const Tensor& all = forward_.run_batched(runs, true);
            const std::int32_t vocab = all.ne[0];
            for (std::size_t si = 0; si < spec.size(); ++si) {
                Work& work = *spec[si];
                LaneState& st = *work.st;
                cur_ = &st;
                Tensor slice(static_cast<char*>(all.data) + static_cast<std::size_t>(si) * width * vocab * 4,
                             DType::FP32, {vocab, static_cast<std::int32_t>(width)});
                const VerifyOutcome outcome = verify_round(slice, work.verify.size(), work.drafts);
                const std::uint32_t accepted = outcome.accepted;
                if (outcome.finite && outcome.bonus_finite) {
                    const std::uint32_t frontier = work.pos + accepted + 1;
                    forward_.rewind_slot(st.slot, static_cast<std::int32_t>(frontier));
                    std::erase_if(st.checkpoints, [&](const HeldCheckpoint& checkpoint) {
                        return checkpoint.position > frontier;
                    });
                    if (work.dflash) {
                        std::vector<std::int32_t> ext_history = st.lane.history;
                        ext_history.insert(ext_history.end(), work.drafts.begin(),
                                           work.drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                        st.drafter->commit(ext_history, static_cast<std::int64_t>(work.pos),
                                           static_cast<std::int32_t>(work.verify.size()),
                                           static_cast<std::int32_t>(accepted + 1));
                    }
                    st.held.push_back(st.lane.history.back());
                    st.held.insert(st.held.end(), work.drafts.begin(),
                                   work.drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                    st.lane.state_tokens = frontier;
                    work.row.assign(work.drafts.begin(),
                                    work.drafts.begin() + static_cast<std::ptrdiff_t>(accepted));
                    work.row.push_back(outcome.bonus);
                    ++st.spec_rounds;
                    st.spec_drafted += work.drafts.size();
                    st.spec_accepted += accepted;
                    if (work.dflash) {
                        if (st.spec_accepted_per_position.size() < work.drafts.size()) {
                            st.spec_accepted_per_position.resize(work.drafts.size(), 0);
                        }
                        for (std::uint32_t i = 0; i < accepted; ++i) { ++st.spec_accepted_per_position[i]; }
                    } else {
                        ++st.ngram_rounds;
                        st.ngram_drafted += work.drafts.size();
                        st.ngram_accepted += accepted;
                    }
                    work.settled = true;
                } else {
                    if (work.dflash) { ++st.spec_fallback; }
                    forward_.rewind_slot(st.slot, static_cast<std::int32_t>(work.pos));
                }
            }
        }

        // --- plain lanes (incl. speculative fallbacks): one batched step ---
        std::vector<Work*> plain;
        std::vector<std::size_t> row_of;
        for (std::size_t wi = 0; wi < works.size(); ++wi) {
            if (!works[wi].settled) { plain.push_back(&works[wi]); row_of.push_back(wi); }
        }
        if (plain.size() == 1 && plain[0]->st->slot == 0 && lanes_.size() == 1) {
            Work& work = *plain[0];
            LaneState& st = *work.st;
            cur_ = &st;
            const std::array<std::int32_t, 1> step_token{work.st->lane.history.back()};
            st.logits = &forward_.run(step_token, static_cast<std::int32_t>(work.pos));
            st.lane.state_tokens = work.pos + 1;
            st.held.push_back(st.lane.history.back());
            if (st.drafter != nullptr) {
                st.drafter->commit(st.lane.history, static_cast<std::int64_t>(work.pos), 1, 1);
            }
            bool failed = false, numerical = false;
            work.row.assign(1, sample_next(masks, 0, failed, numerical));
            constraint_failed = constraint_failed || failed;
            numerical_failed = numerical_failed || numerical;
            work.settled = true;
        } else if (!plain.empty()) {
            std::vector<std::array<std::int32_t, 1>> step_tokens(plain.size());
            std::vector<Forward::BatchedRun> runs;
            runs.reserve(plain.size());
            for (std::size_t si = 0; si < plain.size(); ++si) {
                Work& work = *plain[si];
                step_tokens[si] = {work.st->lane.history.back()};
                runs.push_back(Forward::BatchedRun{std::span<const std::int32_t>(step_tokens[si]),
                                                   static_cast<std::int32_t>(work.pos), work.st->slot});
            }
            const Tensor& all = forward_.run_batched(runs, false);
            const std::int32_t vocab = all.ne[0];
            for (std::size_t pi = 0; pi < plain.size(); ++pi) {
                Work* work = plain[pi];
                LaneState& st = *work->st;
                cur_ = &st;
                st.logits_slice = Tensor(static_cast<char*>(all.data) +
                                             static_cast<std::size_t>(st.slot) * vocab * 4,
                                         DType::FP32, {vocab, 1});
                st.logits       = &st.logits_slice;
                st.lane.state_tokens = work->pos + 1;
                st.held.push_back(st.lane.history.back());
                if (st.drafter != nullptr) {
                    st.drafter->commit(st.lane.history, static_cast<std::int64_t>(work->pos), 1, 1);
                }
                bool failed = false, numerical = false;
                work->row.assign(1, sample_next(masks, static_cast<std::uint32_t>(row_of[pi]), failed, numerical));
                constraint_failed = constraint_failed || failed;
                numerical_failed = numerical_failed || numerical;
                work->settled = true;
            }
        }

        // --- assemble the pending batch ---
        std::uint32_t stride = 1;
        for (const Work& work : works) { stride = std::max(stride, static_cast<std::uint32_t>(work.row.size())); }
        PendingBatch batch;
        batch.owner_       = this;
        batch.transaction_ = ++transaction_;
        pending_           = batch.transaction_;
        batch.tokens_.assign(static_cast<std::size_t>(works.size()) * stride, 0);
        batch.row_counts_.reserve(works.size());
        pending_lanes_.clear();
        for (std::size_t i = 0; i < works.size(); ++i) {
            Work& work = works[i];
            std::copy(work.row.begin(), work.row.end(), batch.tokens_.begin() + static_cast<std::ptrdiff_t>(i * stride));
            batch.row_counts_.push_back(static_cast<std::int32_t>(work.row.size()));
            pending_lanes_.push_back(work.st->slot);
            work.st->lane.phase = Phase::Pending;
            work.st->lane.decode_seconds += seconds_between(start, Clock::now());
        }
        batch.row_stride_         = stride;
        batch.constraint_failed_  = constraint_failed;
        batch.token_domain_failed_ = numerical_failed;
        timing.submit_host_ns = elapsed_ns(start);
        batch.timing_         = timing;
        return batch;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        for (LaneState* state : involved) { release_lane(*state); }
        pending_ = 0;
        pending_lanes_.clear();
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
    if (cur_->lane.phase != Phase::Decode || pending_ != 0 || cur_->lane.history.size() != cur_->lane.state_tokens + 1ULL ||
        cur_->lane.state_tokens + stride > options_.max_context) {
        throw std::logic_error("Nanbeige: forced tokens on a lane that is not at a committed frontier");
    }
    for (const TokenId token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= options_.token_domain) { throw std::invalid_argument("forced token outside the domain"); }
    }
    try {
        // The model reads the pending input token and every forced token but the last, which becomes the
        // next decode input.
        cur_->lane.history.insert(cur_->lane.history.end(), tokens.begin(), tokens.end());
        for (const TokenId token : tokens) { ++cur_->lane.generated[token]; }
        run_forward(cur_->lane.state_tokens, cur_->lane.state_tokens + stride);
        runtime::ExecutionTiming timing;
        timing.submit_host_ns = elapsed_ns(start);
        cur_->lane.decode_seconds += seconds_between(start, Clock::now());
        return timing;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        release_lane(*cur_);
        throw;
    }
}

GenerationTimings Program::timings() const {
    GenerationTimings out;
    out.prefill_seconds     = cur_->lane.prefill_seconds;
    out.decode_seconds      = cur_->lane.decode_seconds;
    out.first_token_seconds = cur_->lane.first_token_seconds;
    return out;
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions, runtime::CommitObservation,
                             runtime::ExecutionTiming*) {
    const auto start = Clock::now();
    if (pending.owner_ != this || pending.transaction_ != pending_ || pending_ == 0) {
        throw std::logic_error("Nanbeige: commit of a foreign or stale pending batch");
    }
    if (decisions.size() != pending_lanes_.size()) { throw std::logic_error("Nanbeige: commit decisions are not row aligned"); }
    const bool constraint_failed = pending.constraint_failed_ || pending.token_domain_failed_;
    pending.owner_               = nullptr;
    pending_                     = 0;
    const std::vector<std::uint32_t> rows_lanes = pending_lanes_;
    pending_lanes_.clear();
    CommitResult out;
    out.row_count = rows_lanes.size();
    const std::uint32_t stride = pending.row_stride_;
    for (std::size_t row = 0; row < rows_lanes.size(); ++row) {
        LaneState& st = lanes_[rows_lanes[row]];
        cur_ = &st;
        const auto& d = decisions[row];
        auto& counters_row = out.rows[row];
        if (d.cancelled || d.failed) {
            if ((d.cancelled && d.failed) || (!d.cancelled && d.failed != constraint_failed) || d.accepted_tokens != 0 || !d.terminal) {
                release_lane(st);
                throw std::logic_error("Nanbeige: pending decision is invalid");
            }
            counters_row.timings     = timings();
            counters_row.disposition = d.failed ? runtime::CommitDisposition::FailedReleased : runtime::CommitDisposition::CancelledReleased;
            release_lane(st);
            continue;
        }
        const std::size_t count = static_cast<std::size_t>(pending.row_counts_[row]);
        if (d.accepted_tokens == 0 || d.accepted_tokens > count) {
            release_lane(st);
            throw std::logic_error("Nanbeige: commit decision outside the pending row");
        }
        const TokenId* row_tokens = pending.tokens_.data() + row * stride;
        if (st.lane.history.size() == st.lane.prompt_tokens) { st.lane.first_token_seconds = seconds_between(st.lane.admitted, Clock::now()); }
        for (std::size_t i = 0; i < d.accepted_tokens; ++i) {
            st.lane.history.push_back(row_tokens[i]);
            ++st.lane.generated[row_tokens[i]];
        }
        if (static_cast<std::size_t>(d.accepted_tokens) < count) {
            // The licensed prefix is shorter than the verified round (budget or stop cut in):
            // rewind the forward frontier to the committed history's last unrun token.
            const std::uint32_t target = st.lane.state_tokens - static_cast<std::uint32_t>(count - d.accepted_tokens);
            forward_.rewind_slot(st.slot, static_cast<std::int32_t>(target));
            st.lane.state_tokens = target;
            st.held.resize(target);
            std::erase_if(st.checkpoints, [&](const HeldCheckpoint& checkpoint) {
                return checkpoint.position > target;
            });
        }
        auto& counters                 = counters_row.speculative_counters;
        counters.rounds                = st.spec_rounds;
        counters.drafted_tokens        = st.spec_drafted;
        counters.accepted_tokens       = st.spec_accepted;
        counters.fallback_steps        = st.spec_fallback;
        counters.ngram_rounds          = st.ngram_rounds;
        counters.ngram_drafted_tokens  = st.ngram_drafted;
        counters.ngram_accepted_tokens = st.ngram_accepted;
        st.lane.phase             = d.terminal ? Phase::Finishable : Phase::Decode;
        counters_row.disposition = d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
        counters_row.timings     = timings();
    }
    out.timing.post_host_ns = elapsed_ns(start);
    return out;
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    DiscardResult out;
    if (pending.owner_ != this || pending.transaction_ != pending_) { return out; }
    pending.owner_ = nullptr;
    pending_       = 0;
    out.row_count  = pending_lanes_.size();
    for (const std::uint32_t lane : pending_lanes_) { release_lane(lanes_[lane]); }
    pending_lanes_.clear();
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

SpeculativeStats Program::speculative_snapshot() const noexcept {
    SpeculativeStats stats;
    stats.enabled       = cur_->drafter != nullptr || options_.ngram_draft_tokens > 0;
    stats.backend       = cur_->drafter != nullptr ? SpeculativeBackend::DFlash2
                                              : SpeculativeBackend::None;
    stats.draft_window  = cur_->drafter != nullptr
                              ? static_cast<std::uint32_t>(cur_->drafter->max_drafts())
                              : options_.ngram_draft_tokens;
    stats.rounds        = cur_->spec_rounds;
    stats.drafted_tokens  = cur_->spec_drafted;
    stats.accepted_tokens = cur_->spec_accepted;
    stats.fallback_steps  = cur_->spec_fallback;
    stats.accepted_per_position = cur_->spec_accepted_per_position;
    stats.ngram_draft_tokens    = options_.ngram_draft_tokens;
    stats.ngram_rounds          = cur_->ngram_rounds;
    stats.ngram_drafted_tokens  = cur_->ngram_drafted;
    stats.ngram_accepted_tokens = cur_->ngram_accepted;
    return stats;
}

FinishResult Program::finish(SequenceHandle sequence) noexcept {
    FinishResult out;
    if (!valid(sequence) || pending_ != 0) { return out; }
    require_sequence(sequence);
    if (cur_->lane.phase != Phase::Finishable) { return out; }
    out.timings = timings();
    out.speculative = speculative_snapshot();
    release_lane(*cur_);
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

AbortResult Program::abort(SequenceHandle sequence) noexcept {
    AbortResult out;
    if (!valid(sequence) || pending_ != 0) { return out; }
    require_sequence(sequence);
    out.timings = timings();
    out.speculative = speculative_snapshot();
    (void)cudaStreamSynchronize(device_.stream);
    release_lane(*cur_);
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

void Program::fail_all_cleanup() noexcept {
    (void)cudaStreamSynchronize(device_.stream);
    pending_ = 0;
    pending_lanes_.clear();
    binding_ = false;
    for (auto& state : lanes_) { release_lane(state); }
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    out.capacity.state_slots   = static_cast<std::uint32_t>(lanes_.size());
    out.capacity.main_kv_pages = (options_.max_context + kPageTokens - 1) / kPageTokens;
    for (const auto& state : lanes_) {
        if (state.lane.phase != Phase::Free) {
            out.occupied.state_slots += 1;
            out.occupied.main_kv_pages += (std::max(state.lane.extent, 1U) + kPageTokens - 1) / kPageTokens;
        }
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
    for (const auto& checkpoint : cur_->checkpoints) { out.kv_payload_bytes += checkpoint.state.device_bytes(); }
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
