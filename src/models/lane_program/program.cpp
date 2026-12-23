// Written for NInfer-3090. See program.h.
//
// No CUDA here: the forward owns its stream, and the Program reaches the device only through BatchedForward
// (run, read_logits, synchronize). The one-slot adapter over a SequenceForward and the constructor that takes a
// DeviceContext are in program_device.cpp, so the lane logic builds and is tested without a GPU.

#include "models/lane_program/program.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::lane_program {

namespace {

// Accounting unit for the KV pages the Engine's ledgers count (the forward owns the real layout).
constexpr std::uint32_t kPageTokens = 256;

std::uint32_t pages(std::uint32_t tokens) { return (tokens + kPageTokens - 1) / kPageTokens; }

// Runs a forward call that reports CUDA errors as "program: <what>: <error>" and names the route in front of it, the
// prefix every other Program error uses.
template <typename Call> void named(const std::string& model_name, Call&& call) {
    try {
        call();
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(model_name + " " + error.what());
    }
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

Program::Program(BatchedForward& forward, ProgramOptions options) : Program(nullptr, &forward, std::move(options)) {}

Program::Program(std::unique_ptr<BatchedForward> owned, BatchedForward* forward, ProgramOptions options)
    : owned_forward_(std::move(owned)), forward_(forward != nullptr ? forward : owned_forward_.get()), options_(std::move(options)) {
    if (forward_ == nullptr) { throw std::invalid_argument("program: no forward"); }
    if (options_.max_context == 0 || options_.prefill_chunk == 0 || options_.token_domain == 0) {
        throw std::invalid_argument(options_.model_name + " program: max_context, prefill_chunk and token_domain must be nonzero");
    }
    const std::int32_t lanes = forward_->slots();
    if (lanes < 1 || lanes > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument(options_.model_name + " program: the forward must hold 1 to " + std::to_string(kMaximumConcurrency) +
                                    " sequences");
    }
    slots_.resize(static_cast<std::size_t>(lanes));
    draft_tokens_ = options_.draft_tokens;
    if (draft_tokens_ > forward_->max_drafts() || draft_tokens_ + 1 > kMaxRowTokens) {
        throw std::invalid_argument(options_.model_name + " program: " + std::to_string(draft_tokens_) + " drafts a round, but the forward takes " +
                                    std::to_string(std::min(forward_->max_drafts(), kMaxRowTokens - 1)));
    }
    if (const std::uint32_t copies = options_.ngram_draft_tokens; copies != 0) {
        if (!single() || draft_tokens_ != 0 || forward_->max_drafts() == 0 || copies + 1 > kMaxRowTokens) {
            throw std::invalid_argument(options_.model_name + " program: n-gram copies need one lane, a forward that verifies drafts, no draft layer in use, and at most " +
                                        std::to_string(kMaxRowTokens - 1) + " drafts a round");
        }
    }
    row_stride_ = std::max(draft_tokens_, options_.ngram_draft_tokens) + 1;
    host_logits_.resize(static_cast<std::size_t>(options_.token_domain) * slots_.size() * row_stride_);
    mask_words_.resize((options_.token_domain + 31U) / 32U);
}

Program::~Program() noexcept {
    // Nothing of the forward's work may still be reading the buffers the Engine frees after this.
    try {
        forward_->synchronize();
    } catch (...) {
    }
}

// ---------------------------------------------------------------------------------------- admission
RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    auto data = qwen3_5::PreparedPromptAccess::take(std::move(prompt));
    if (data.token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (data.token_ids.size() > options_.max_context) { throw std::invalid_argument("prompt exceeds configured context capacity"); }
    if (data.has_media()) { throw std::invalid_argument(options_.model_name + " takes text only in this release"); }
    if (data.external_prefix_tokens != 0 || data.steering >= 0 || data.lora >= 0) {
        throw std::invalid_argument(options_.model_name + " has no prompt grafts, steering vectors or LoRA adapters");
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
    throw std::invalid_argument(options_.model_name + " has no prompt grafts (they need the context cache)");
}

std::optional<SourceCandidate> Program::inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> checkpoint, bool,
                                                       std::span<const CheckpointHandle>, std::span<const CheckpointHandle>) const {
    if (checkpoint) { return std::nullopt; } // no checkpoint handle exists
    SourceCandidate out;
    const auto chosen  = choose_slot(*base.impl_);
    out.reused_tokens  = chosen ? chosen->second.tokens : 0;
    out.remaining_work = prefill_work(base, out.reused_tokens, base.summary().prompt_tokens);
    return out;
}

PrefixReuse Program::plan_reuse(const RequestBasePlan::Impl& base, std::uint32_t slot) const {
    const Slot& s = slots_[slot];
    if (!base.reuse || s.held.empty() || s.held.size() != static_cast<std::size_t>(forward_->position(static_cast<std::int32_t>(slot)))) {
        return {};
    }
    std::vector<std::uint32_t> positions;
    positions.reserve(s.checkpoints.size());
    for (const auto& checkpoint : s.checkpoints) { positions.push_back(checkpoint.position); }
    return plan_prefix_reuse(base.prompt, s.held, positions);
}

std::optional<std::pair<std::uint32_t, PrefixReuse>> Program::choose_slot(const RequestBasePlan::Impl& base) const {
    std::optional<std::pair<std::uint32_t, PrefixReuse>> best;
    for (std::uint32_t slot = 0; slot < lanes(); ++slot) {
        const Slot& s = slots_[slot];
        if (s.lane.phase != Phase::Free || binding_ == slot) { continue; }
        PrefixReuse reuse = plan_reuse(base, slot);
        if (!best) {
            best.emplace(slot, reuse);
            continue;
        }
        const Slot& b = slots_[best->first];
        // The most reused tokens; then (equal reuse, so nothing of either is kept beyond it) the slot whose held
        // sequence is worth least to a later request: an empty one, else the one released longest ago.
        bool better = false;
        if (reuse.tokens != best->second.tokens) {
            better = reuse.tokens > best->second.tokens;
        } else if (s.held.empty() != b.held.empty()) {
            better = s.held.empty();
        } else {
            better = s.released < b.released;
        }
        if (better) { best.emplace(slot, reuse); }
    }
    return best;
}

void Program::drop_held(std::uint32_t slot) noexcept {
    slots_[slot].held.clear();
    slots_[slot].checkpoints.clear();
}

void Program::capture_checkpoint(std::uint32_t slot, std::uint32_t position) noexcept {
    Slot& s = slots_[slot];
    if (position == 0 || options_.checkpoints_per_lane == 0 || forward_->position(static_cast<std::int32_t>(slot)) != static_cast<std::int32_t>(position)) {
        return;
    }
    for (const auto& checkpoint : s.checkpoints) {
        if (checkpoint.position == position) { return; }
    }
    try {
        HeldCheckpoint held;
        if (s.checkpoints.size() >= options_.checkpoints_per_lane) { // the oldest goes; its storage serves the new one
            held = std::move(s.checkpoints.front());
            s.checkpoints.erase(s.checkpoints.begin());
        }
        forward_->capture(static_cast<std::int32_t>(slot), held.state);
        held.position = position;
        s.checkpoints.push_back(std::move(held));
    } catch (const std::exception&) {
        // No room for the copy: this request leaves no checkpoint, which only costs a later request its reuse.
    }
}

qwen3_5::PrefixShortlistKey Program::checkpoint_key(CheckpointHandle, std::uint32_t) const {
    throw std::logic_error(options_.model_name + " has no context cache");
}
CheckpointSummary Program::checkpoint_summary(CheckpointHandle) const { throw std::logic_error(options_.model_name + " has no context cache"); }
CheckpointMetadata Program::checkpoint_metadata(CheckpointHandle) const { throw std::logic_error(options_.model_name + " has no context cache"); }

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
    const auto& base   = *plan.impl_;
    const auto chosen  = binding_ || pending_ != 0 || lane.value >= lanes() ? std::nullopt : choose_slot(base);
    if (!chosen) {
        throw std::logic_error(single() ? options_.model_name + ": binding on a busy lane (it serves one request at a time)"
                                        : options_.model_name + ": binding with every lane busy");
    }
    const auto [slot, reuse] = *chosen;
    // The Engine priced the source when the held sequences were what they are now; a different reuse is not the
    // source it chose (the Engine asks again).
    if (source.reused_tokens != reuse.tokens) {
        out.source_valid = false;
        return out;
    }
    Lane& l    = slots_[slot].lane;
    l          = Lane{};
    l.reuse    = reuse;
    l.phase    = Phase::Binding;
    l.base     = plan.impl_;
    l.extent   = std::min(options_.max_context, base.summary.prompt_tokens + base.summary.effective_output_tokens);
    l.admitted = Clock::now();
    draft_policy_.content_changed();
    l.epoch    = ++epoch_;
    binding_     = slot;
    out.reserved = true;
    return out;
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    ContextProgress out;
    out.kind = ContextOperationKind::Bind;
    if (!binding_) { return out; }
    const std::uint32_t slot = *binding_;
    binding_                 = std::nullopt;
    out.advanced             = true;
    out.complete             = true;
    if (cancellation.requested()) {
        release_slot(slot);
        return out; // not published: the Engine completes the request as cancelled
    }
    Slot& s             = slots_[slot];
    Lane& l             = s.lane;
    const auto& base    = *l.base;
    l.history           = base.prompt;
    l.prompt_tokens     = base.summary.prompt_tokens;
    l.state_tokens      = l.reuse.tokens;
    if (l.reuse.tokens != 0) { // the slot's state is brought to the reused position
        try {
            if (l.reuse.checkpoint) { forward_->restore(static_cast<std::int32_t>(slot), s.checkpoints.at(*l.reuse.checkpoint).state); }
        } catch (...) {
            drop_held(slot);
            release_slot(slot);
            throw;
        }
        s.held.resize(l.reuse.tokens);
    }
    if (options_.ngram_draft_tokens != 0) {
        // No boundary tokens: every draft is verified, so a copy across a special token costs time only.
        l.ngram_index.emplace(qwen3_5::detail::ngram_index_capacity(options_.max_context), std::vector<TokenId>{});
        l.ngram_index->index_prompt(l.history, 0, {});
    }
    l.rng.seed(base.sampling.seed != 0 ? base.sampling.seed : entropy_seed());
    l.begin = {.prompt_tokens        = l.prompt_tokens,
               .reused_prompt_tokens = l.reuse.tokens,
               .prefix_reuse_path    = l.reuse.tokens != 0 ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
    l.phase       = Phase::Prefill;
    out.published = true;
    out.sequence  = handle(slot);
    return out;
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    for (const auto& unit : units) {
        require_sequence(unit.sequence);
        if (unit.kind == ExecutionUnitKind::Replay) { throw std::logic_error(options_.model_name + " does not pause, so it never replays"); }
    }
    return {.reserved = true}; // each lane's whole extent belongs to it
}

// ---------------------------------------------------------------------------------------- execution
SequenceHandle Program::handle(std::uint32_t slot) const noexcept {
    SequenceHandle out;
    out.owner_ = this;
    out.epoch_ = slots_[slot].lane.epoch;
    out.slot_  = slot;
    return out;
}

bool Program::valid(SequenceHandle sequence) const noexcept {
    if (sequence.owner_ != this || sequence.slot_ >= lanes()) { return false; }
    const Lane& l = slots_[sequence.slot_].lane;
    return l.phase != Phase::Free && l.epoch == sequence.epoch_;
}

void Program::require_sequence(SequenceHandle sequence) const {
    if (!valid(sequence)) { throw std::logic_error(options_.model_name + ": unknown or released sequence"); }
}

bool Program::in_pending(std::uint32_t slot) const noexcept {
    if (pending_ == 0) { return false; }
    return std::find(pending_slots_.begin(), pending_slots_.begin() + static_cast<std::ptrdiff_t>(pending_rows_), slot) !=
           pending_slots_.begin() + static_cast<std::ptrdiff_t>(pending_rows_);
}

void Program::release_slot(std::uint32_t slot) noexcept {
    Slot& s = slots_[slot];
    if (s.lane.base && !s.lane.base->reuse) { drop_held(slot); } // an opt-out request leaves nothing for a later one
    s.lane     = Lane{}; // epoch 0: handles to the released request go stale
    s.released = ++release_clock_;
    if (binding_ == slot) { binding_ = std::nullopt; }
}

void Program::run_forward(std::span<const SlotRun> runs) {
    for (const SlotRun& run : runs) {
        Slot& s = slots_[run.slot];
        // Running from `from` rewrites the slot's state after it: checkpoints of later positions are no longer its
        // sequence's.
        std::erase_if(s.checkpoints, [&](const HeldCheckpoint& checkpoint) { return checkpoint.position > run.from; });
        if (run.from == 0) { drop_held(run.slot); }
        s.held.resize(std::min(s.held.size(), run.from));
    }
    try {
        if (runs.size() == 1) {
            // One sequence: chunks of up to prefill_chunk tokens, one call each.
            const SlotRun& run = runs.front();
            Lane& l            = slots_[run.slot].lane;
            std::size_t at     = run.from;
            while (at < run.to) {
                const std::size_t width = std::min<std::size_t>(run.to - at, options_.prefill_chunk);
                const ForwardRow row{.slot   = static_cast<std::int32_t>(run.slot),
                                     .start  = static_cast<std::int32_t>(at),
                                     .tokens = std::span<const std::int32_t>(l.history.data() + at, width)};
                (void)forward_->run(std::span<const ForwardRow>(&row, 1));
                slots_[run.slot].held.insert(slots_[run.slot].held.end(), l.history.begin() + static_cast<std::ptrdiff_t>(at),
                                             l.history.begin() + static_cast<std::ptrdiff_t>(at + width));
                at += width;
            }
        } else if (!runs.empty()) {
            // Several sequences: one call, one row each (the caller keeps the rows within one call's width).
            std::array<ForwardRow, kMaximumConcurrency> rows{};
            for (std::size_t r = 0; r < runs.size(); ++r) {
                const Lane& l = slots_[runs[r].slot].lane;
                rows[r]       = {.slot   = static_cast<std::int32_t>(runs[r].slot),
                                 .start  = static_cast<std::int32_t>(runs[r].from),
                                 .tokens = std::span<const std::int32_t>(l.history.data() + runs[r].from, runs[r].to - runs[r].from)};
            }
            (void)forward_->run(std::span<const ForwardRow>(rows.data(), runs.size()));
            for (const SlotRun& run : runs) {
                const Lane& l = slots_[run.slot].lane;
                slots_[run.slot].held.insert(slots_[run.slot].held.end(), l.history.begin() + static_cast<std::ptrdiff_t>(run.from),
                                             l.history.begin() + static_cast<std::ptrdiff_t>(run.to));
            }
        }
        named(options_.model_name, [&] { forward_->synchronize(); });
    } catch (...) {
        for (const SlotRun& run : runs) { drop_held(run.slot); } // the states are partly advanced
        throw;
    }
    for (const SlotRun& run : runs) { slots_[run.slot].lane.state_tokens = static_cast<std::uint32_t>(run.to); }
}

TokenId Program::sample_row(std::uint32_t slot, std::size_t row, std::size_t column, const TokenCounts& generated,
                            runtime::TokenMaskProvider* masks, bool& constraint_failed, bool& numerical_failure) {
    Lane& l = slots_[slot].lane;
    std::span<const std::uint32_t> mask;
    constraint_failed = false;
    numerical_failure = false;
    if (masks != nullptr && masks->constrained(row)) {
        const std::uint32_t dead = masks->fill(row, {}, std::span<std::uint32_t>(mask_words_));
        masks->uploaded(row, mask_words_.size() * 4);
        constraint_failed = (dead & 1U) != 0;
        mask              = mask_words_;
    }
    const std::span<const float> logits(host_logits_.data() + column * options_.token_domain, options_.token_domain);
    const TokenId token = sample_host(logits, l.base->sampling, generated, mask, l.rng);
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

PendingBatch Program::open_pending(std::span<const std::uint32_t> slots, std::span<const TokenId> tokens, std::span<const bool> constraint_failed,
                                   std::span<const bool> numerical, runtime::ExecutionTiming timing, std::uint32_t stride,
                                   std::span<const std::int32_t> counts) {
    pending_      = ++transaction_;
    pending_rows_ = slots.size();
    PendingBatch batch;
    batch.owner_       = this;
    batch.transaction_ = pending_;
    batch.rows_        = slots.size();
    batch.stride_      = stride;
    batch.timing_      = timing;
    std::copy(tokens.begin(), tokens.end(), batch.tokens_.begin());
    for (std::size_t r = 0; r < slots.size(); ++r) {
        const std::size_t count       = counts.empty() ? 1 : static_cast<std::size_t>(counts[r]);
        pending_slots_[r]             = slots[r];
        batch.slots_[r]               = slots[r];
        batch.counts_[r]              = static_cast<std::int32_t>(count);
        batch.constraint_failed_[r]   = constraint_failed[r];
        batch.token_domain_failed_[r] = numerical[r];
        Lane& l                       = slots_[slots[r]].lane;
        l.pending_tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(r * stride),
                                tokens.begin() + static_cast<std::ptrdiff_t>(r * stride + count));
        l.phase = Phase::Pending;
    }
    return batch;
}

PendingBatch Program::decode_speculative(std::span<const std::uint32_t> slots, std::span<const runtime::RoundBudget> budgets,
                                         runtime::TokenMaskProvider* masks, Clock::time_point start) {
    const std::uint32_t K = draft_tokens_;
    const std::size_t B   = slots.size();
    // Each row's drafts: none under a grammar (its masks would have to follow the drafts) or when the budget or the
    // context leaves room for one token only.
    std::array<std::uint32_t, kMaximumConcurrency> depth{};
    std::array<std::int32_t, kMaximumConcurrency> draft_slots{}, draft_next{};
    std::size_t drafting = 0;
    // The draft call takes one depth for all its rows: what the deepest row wants, but no more than the context leaves
    // every row, since the forward runs each step for each row.
    std::uint32_t wanted = 0, fits = K;
    for (std::size_t r = 0; r < B; ++r) {
        const Lane& l       = slots_[slots[r]].lane;
        const auto room     = static_cast<std::uint32_t>(options_.max_context - std::min<std::size_t>(options_.max_context, l.state_tokens + 1ULL));
        const bool grammar  = masks != nullptr && masks->constrained(r);
        depth[r]            = grammar ? 0 : std::min({K, budgets[r].generated_tokens_remaining - 1, room});
        if (depth[r] != 0) {
            draft_slots[drafting] = static_cast<std::int32_t>(slots[r]);
            draft_next[drafting]  = l.history.back();
            ++drafting;
            wanted = std::max(wanted, depth[r]);
            fits   = std::min(fits, room);
        }
    }
    const std::uint32_t steps = std::min(wanted, fits);
    for (std::uint32_t& d : depth) { d = std::min(d, steps); }
    std::array<std::int32_t, kMaximumConcurrency * kMaxRowTokens> drafts{};
    std::array<float, kMaximumConcurrency * kMaxRowTokens> probability{};
    const std::uint64_t warmups = forward_->warmup_calls();
    const auto wait             = Clock::now();
    if (drafting != 0) {
        named(options_.model_name, [&] {
            forward_->draft(std::span<const std::int32_t>(draft_slots.data(), drafting), std::span<const std::int32_t>(draft_next.data(), drafting),
                            static_cast<std::int32_t>(steps), drafts.data(), probability.data());
        });
    }
    VerifyRows row_tokens;
    for (std::size_t r = 0, d = 0; r < B; ++r) {
        row_tokens[r].assign(1, slots_[slots[r]].lane.history.back());
        if (depth[r] == 0) { continue; }
        float joint        = 1.0F;
        std::uint32_t kept = 0;
        while (kept < depth[r] && (joint *= probability[d * steps + kept]) >= options_.draft_min_joint) { ++kept; }
        row_tokens[r].insert(row_tokens[r].end(), drafts.begin() + static_cast<std::ptrdiff_t>(d * steps),
                             drafts.begin() + static_cast<std::ptrdiff_t>(d * steps + kept));
        ++d;
    }
    PendingBatch batch = verify_rows(slots, row_tokens, DraftSource::DraftLayer, masks, start, wait);
    if (drafting != 0 && forward_->warmup_calls() == warmups) {
        double licensed = 0;
        for (const std::int32_t count : batch.row_counts()) { licensed += count; }
        draft_policy_.observe(B, true, seconds_between(start, Clock::now()) * 1e3, licensed);
    }
    return batch;
}

std::vector<TokenId> Program::ngram_drafts(std::uint32_t slot, const runtime::RoundBudget& budget, runtime::TokenMaskProvider* masks) {
    Lane& l              = slots_[slot].lane;
    const auto& sampling = l.base->sampling;
    const bool greedy    = sampling.temperature <= 0.0F && sampling.presence_penalty == 0.0F && sampling.frequency_penalty == 0.0F;
    if (!l.ngram_index || !greedy || (masks != nullptr && masks->constrained(0))) { return {}; }
    const auto room          = static_cast<std::uint32_t>(options_.max_context - std::min<std::size_t>(options_.max_context, l.state_tokens + 1ULL));
    const std::uint32_t most = std::min({options_.ngram_draft_tokens, forward_->max_drafts(), budget.generated_tokens_remaining - 1, room});
    if (most == 0) { return {}; }
    return l.ngram_index->propose_for_round(l.history, most, 0, options_.ngram_min_match).tokens;
}

PendingBatch Program::verify_rows(std::span<const std::uint32_t> slots, const VerifyRows& row_tokens, DraftSource source,
                                  runtime::TokenMaskProvider* masks, Clock::time_point start, Clock::time_point wait) {
    const std::uint32_t stride = row_stride_;
    const std::size_t B        = slots.size();
    runtime::ExecutionTiming timing;
    std::array<ForwardRow, kMaximumConcurrency> rows{};
    std::size_t columns = 0;
    for (std::size_t r = 0; r < B; ++r) {
        Slot& s = slots_[slots[r]];
        Lane& l = s.lane;
        // As run_forward: running from the frontier rewrites the state after it.
        std::erase_if(s.checkpoints, [&](const HeldCheckpoint& checkpoint) { return checkpoint.position > l.state_tokens; });
        s.held.resize(std::min<std::size_t>(s.held.size(), l.state_tokens));
        rows[r]     = {.slot = static_cast<std::int32_t>(slots[r]), .start = static_cast<std::int32_t>(l.state_tokens), .tokens = row_tokens[r]};
        l.verifying = true;
        columns += row_tokens[r].size();
    }
    named(options_.model_name, [&] {
        (void)forward_->verify(std::span<const ForwardRow>(rows.data(), B));
        forward_->read_logits(columns, options_.token_domain, host_logits_.data());
    });
    timing.device_wait_ns = elapsed_ns(wait);
    // Each row's columns in order: accept the next draft while the sample equals it.
    std::array<TokenId, kMaximumConcurrency * kMaxRowTokens> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> counts{};
    std::array<bool, kMaximumConcurrency> failed{}, numerical{};
    for (std::size_t r = 0, column = 0; r < B; ++r) {
        Lane& l              = slots_[slots[r]].lane;
        const auto depth     = static_cast<std::uint32_t>(row_tokens[r].size() - 1);
        TokenCounts counted  = depth != 0 ? l.generated : TokenCounts{};
        const TokenCounts& g = depth != 0 ? counted : l.generated;
        std::uint32_t taken  = 0;
        for (std::uint32_t c = 0; c <= depth; ++c) {
            const TokenId token = sample_row(slots[r], r, column + c, g, masks, failed[r], numerical[r]);
            tokens[r * stride + c] = token;
            ++taken;
            if (failed[r] || numerical[r] || c == depth || token != row_tokens[r][c + 1]) { break; }
            ++counted[token];
        }
        counts[r] = static_cast<std::int32_t>(taken);
        column += row_tokens[r].size();
        if (depth == 0) { continue; }
        ++l.spec_rounds;
        l.spec_drafted += depth;
        l.spec_accepted += taken - 1;
        if (source == DraftSource::NgramCopy) {
            ++l.ngram_rounds;
            l.ngram_drafted += depth;
            l.ngram_accepted += taken - 1;
        } else {
            if (l.accepted_per_position.size() < draft_tokens_) { l.accepted_per_position.resize(draft_tokens_); }
            for (std::uint32_t k = 0; k + 1 < taken; ++k) { ++l.accepted_per_position[k]; }
        }
    }
    timing.submit_host_ns = elapsed_ns(start) - std::min(elapsed_ns(start), timing.device_wait_ns);
    const double seconds  = seconds_between(start, Clock::now());
    for (const std::uint32_t slot : slots) { slots_[slot].lane.decode_seconds += seconds; }
    return open_pending(slots, std::span<const TokenId>(tokens.data(), B * stride), std::span<const bool>(failed.data(), B),
                        std::span<const bool>(numerical.data(), B), timing, stride, std::span<const std::int32_t>(counts.data(), B));
}

void Program::keep_verified(std::uint32_t slot, std::uint32_t kept) {
    Slot& s = slots_[slot];
    Lane& l = s.lane;
    if (!l.verifying) { return; }
    l.verifying = false;
    try {
        named(options_.model_name, [&] { forward_->keep(static_cast<std::int32_t>(slot), static_cast<std::int32_t>(kept)); });
    } catch (...) {
        drop_held(slot);
        throw;
    }
    // The kept columns' inputs: the last committed token and the accepted drafts before the last licensed token.
    s.held.insert(s.held.end(), l.history.begin() + static_cast<std::ptrdiff_t>(l.state_tokens),
                  l.history.begin() + static_cast<std::ptrdiff_t>(l.state_tokens + kept));
    l.state_tokens += kept;
}

SpeculativeStats Program::speculative(std::uint32_t slot) const {
    const Lane& l = slots_[slot].lane;
    SpeculativeStats out;
    if (row_stride_ == 1) { return out; }
    out.backend               = draft_tokens_ != 0 ? SpeculativeBackend::Mtp : SpeculativeBackend::None;
    out.enabled               = true;
    out.draft_window          = draft_tokens_;
    out.rounds                = l.spec_rounds;
    out.drafted_tokens        = l.spec_drafted;
    out.accepted_tokens       = l.spec_accepted;
    out.accepted_per_position = l.accepted_per_position;
    out.ngram_draft_tokens    = options_.ngram_draft_tokens;
    out.ngram_rounds          = l.ngram_rounds;
    out.ngram_drafted_tokens  = l.ngram_drafted;
    out.ngram_accepted_tokens = l.ngram_accepted;
    return out;
}

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing,
                                         runtime::TokenMaskProvider* masks, std::uint32_t max_tokens, std::uint32_t) {
    const auto start = Clock::now();
    require_sequence(sequence);
    const std::uint32_t slot = sequence.slot_;
    Slot& s                  = slots_[slot];
    Lane& l                  = s.lane;
    if (l.phase != Phase::Prefill || pending_ != 0) { throw std::logic_error(options_.model_name + ": prefill on a lane that is not prefilling"); }
    PrefillProgress out;
    out.summary = l.begin;
    try {
        const std::uint32_t remaining = l.prompt_tokens - l.state_tokens;
        std::uint32_t width           = std::min(remaining, options_.prefill_chunk);
        // The Engine's pacing cap (a step that would stall the decoding lanes too long is cut down).
        if (max_tokens != 0 && max_tokens < width) {
            width           = max_tokens;
            out.cap_applied = true;
        }
        // A later request that agrees with this prompt up to its last token (a follow-up turn whose template
        // rewrites the end of this one, or a retry) restarts there: the chunk stops one token short of the end and
        // the state at that position is saved. The single token that follows is one decode-sized step.
        const std::uint32_t last = l.prompt_tokens - 1;
        const bool keep_last     = l.base->reuse && last != 0;
        if (keep_last && l.state_tokens < last && l.state_tokens + width > last) {
            width           = last - l.state_tokens;
            out.cap_applied = false; // the checkpoint, not the cap, ended this step
        }
        if (keep_last && l.state_tokens == last) { capture_checkpoint(slot, last); }
        out.processed_prompt_tokens = width;
        out.complete                = width == remaining;
        const auto wait             = Clock::now();
        const SlotRun run{.slot = slot, .from = l.state_tokens, .to = l.state_tokens + width};
        run_forward(std::span<const SlotRun>(&run, 1));
        out.timing.device_wait_ns = elapsed_ns(wait);
        if (keep_last && l.state_tokens == last) { capture_checkpoint(slot, last); }
        if (out.complete) {
            named(options_.model_name, [&] { forward_->read_logits(1, options_.token_domain, host_logits_.data()); });
            bool failed = false, numerical = false;
            const TokenId token = sample_row(slot, 0, 0, l.generated, masks, failed, numerical);
            out.pending.emplace(open_pending(std::span<const std::uint32_t>(&slot, 1), std::span<const TokenId>(&token, 1),
                                             std::span<const bool>(&failed, 1), std::span<const bool>(&numerical, 1), out.timing));
        }
        out.timing.submit_host_ns = elapsed_ns(start) - std::min(elapsed_ns(start), out.timing.device_wait_ns);
        l.prefill_seconds += seconds_between(start, Clock::now());
        return out;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        if (pending_ != 0 && in_pending(slot)) { pending_ = 0; }
        release_slot(slot);
        throw;
    }
}

ReplayProgress Program::advance_replay(SequenceHandle, runtime::ExecutionTiming*) {
    throw std::logic_error(options_.model_name + " does not pause, so it never replays");
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    if (single() && (sequences.size() != 1 || budgets.size() != 1)) {
        throw std::invalid_argument(options_.model_name + ": a decode round has one row (one lane)");
    }
    if (sequences.empty() || sequences.size() != budgets.size() || sequences.size() > lanes()) {
        throw std::invalid_argument(options_.model_name + ": a decode round has one row per decoding lane, 1 to " + std::to_string(lanes()));
    }
    std::array<SlotRun, kMaximumConcurrency> runs{};
    std::array<std::uint32_t, kMaximumConcurrency> row_slots{};
    for (std::size_t r = 0; r < sequences.size(); ++r) {
        require_sequence(sequences[r]);
        const std::uint32_t slot = sequences[r].slot_;
        const Lane& l            = slots_[slot].lane;
        if (l.phase != Phase::Decode || pending_ != 0 || l.history.size() != l.state_tokens + 1ULL) {
            throw std::logic_error(options_.model_name + ": decode row is not at a committed frontier");
        }
        if (std::find(row_slots.begin(), row_slots.begin() + static_cast<std::ptrdiff_t>(r), slot) != row_slots.begin() + static_cast<std::ptrdiff_t>(r)) {
            throw std::invalid_argument(options_.model_name + ": a decode round names a lane twice");
        }
        row_slots[r] = slot;
        runs[r]      = {.slot = slot, .from = l.state_tokens, .to = l.state_tokens + 1ULL}; // the last committed token is the input
    }
    const std::span<const std::uint32_t> slots(row_slots.data(), sequences.size());
    try {
        if (draft_tokens_ != 0 && (!options_.adaptive_drafting || (slots.size() <= options_.drafting_rows && draft_policy_.draft(slots.size())))) {
            return decode_speculative(slots, budgets, masks, start);
        }
        if (options_.ngram_draft_tokens != 0) {
            if (const std::vector<TokenId> copy = ngram_drafts(slots[0], budgets[0], masks); !copy.empty()) {
                VerifyRows row;
                row[0].assign(1, slots_[slots[0]].lane.history.back());
                row[0].insert(row[0].end(), copy.begin(), copy.end());
                return verify_rows(slots, row, DraftSource::NgramCopy, masks, start, Clock::now());
            }
        }
        runtime::ExecutionTiming timing;
        const auto wait             = Clock::now();
        const std::uint64_t warmups = forward_->warmup_calls();
        run_forward(std::span<const SlotRun>(runs.data(), sequences.size()));
        named(options_.model_name, [&] { forward_->read_logits(sequences.size(), options_.token_domain, host_logits_.data()); });
        timing.device_wait_ns = elapsed_ns(wait);
        std::array<TokenId, kMaximumConcurrency> tokens{};
        std::array<bool, kMaximumConcurrency> failed{}, numerical{};
        for (std::size_t r = 0; r < slots.size(); ++r) {
            tokens[r] = sample_row(slots[r], r, r, slots_[slots[r]].lane.generated, masks, failed[r], numerical[r]);
        }
        timing.submit_host_ns = elapsed_ns(start) - std::min(elapsed_ns(start), timing.device_wait_ns);
        const double seconds  = seconds_between(start, Clock::now());
        for (const std::uint32_t slot : slots) { slots_[slot].lane.decode_seconds += seconds; }
        if (draft_tokens_ != 0 && forward_->warmup_calls() == warmups) {
            draft_policy_.observe(slots.size(), false, seconds * 1e3, static_cast<double>(slots.size()));
        }
        return open_pending(slots, std::span<const TokenId>(tokens.data(), slots.size()), std::span<const bool>(failed.data(), slots.size()),
                            std::span<const bool>(numerical.data(), slots.size()), timing);
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        pending_ = 0;
        for (const std::uint32_t slot : slots) {
            if (slots_[slot].lane.verifying) { drop_held(slot); } // the forward ran past the held sequence
            release_slot(slot);
        }
        throw;
    }
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                                       std::uint32_t stride, std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming* failed_timing) {
    const auto start = Clock::now();
    if (sequences.empty() || sequences.size() > lanes() || stride == 0 || tokens.size() != std::size_t{stride} * sequences.size() ||
        (single() && sequences.size() != 1)) {
        throw std::invalid_argument(options_.model_name + ": forced tokens do not match their row");
    }
    std::array<SlotRun, kMaximumConcurrency> runs{};
    std::array<std::uint32_t, kMaximumConcurrency> row_slots{};
    for (std::size_t r = 0; r < sequences.size(); ++r) {
        require_sequence(sequences[r]);
        const std::uint32_t slot = sequences[r].slot_;
        const Lane& l            = slots_[slot].lane;
        if (l.phase != Phase::Decode || pending_ != 0 || l.history.size() != l.state_tokens + 1ULL ||
            l.state_tokens + stride > options_.max_context) {
            throw std::logic_error(options_.model_name + ": forced tokens on a lane that is not at a committed frontier");
        }
        if (std::find(row_slots.begin(), row_slots.begin() + static_cast<std::ptrdiff_t>(r), slot) != row_slots.begin() + static_cast<std::ptrdiff_t>(r)) {
            throw std::invalid_argument(options_.model_name + ": forced tokens name a lane twice");
        }
        row_slots[r] = slot;
        runs[r]      = {.slot = slot, .from = l.state_tokens, .to = l.state_tokens + std::size_t{stride}};
    }
    for (const TokenId token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= options_.token_domain) { throw std::invalid_argument("forced token outside the domain"); }
    }
    const std::span<const std::uint32_t> slots(row_slots.data(), sequences.size());
    try {
        // The model reads the pending input token and every forced token but the last, which becomes the
        // next decode input.
        for (std::size_t r = 0; r < slots.size(); ++r) {
            Lane& l         = slots_[slots[r]].lane;
            const auto row = tokens.subspan(r * stride, stride);
            l.history.insert(l.history.end(), row.begin(), row.end());
            for (const TokenId token : row) { ++l.generated[token]; }
        }
        if (std::size_t{stride} * slots.size() <= options_.prefill_chunk) {
            run_forward(std::span<const SlotRun>(runs.data(), slots.size()));
        } else {
            for (std::size_t r = 0; r < slots.size(); ++r) { run_forward(std::span<const SlotRun>(&runs[r], 1)); }
        }
        runtime::ExecutionTiming timing;
        timing.submit_host_ns = elapsed_ns(start);
        const double seconds  = seconds_between(start, Clock::now());
        for (const std::uint32_t slot : slots) { slots_[slot].lane.decode_seconds += seconds; }
        return timing;
    } catch (...) {
        if (failed_timing != nullptr) { failed_timing->submit_host_ns += elapsed_ns(start); }
        for (const std::uint32_t slot : slots) { release_slot(slot); }
        throw;
    }
}

GenerationTimings Program::timings(std::uint32_t slot) const {
    const Lane& l = slots_[slot].lane;
    GenerationTimings out;
    out.prefill_seconds     = l.prefill_seconds;
    out.decode_seconds      = l.decode_seconds;
    out.first_token_seconds = l.first_token_seconds;
    return out;
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions, runtime::CommitObservation,
                             runtime::ExecutionTiming*) {
    const auto start = Clock::now();
    if (pending.owner_ != this || pending.transaction_ != pending_ || pending_ == 0) {
        throw std::logic_error(options_.model_name + ": commit of a foreign or stale pending batch");
    }
    const std::size_t rows = pending.rows_;
    if (decisions.size() != rows) { throw std::logic_error(options_.model_name + ": commit decisions are not row aligned"); }
    pending.owner_ = nullptr;
    pending_       = 0;
    const auto release_all = [&] {
        for (std::size_t r = 0; r < rows; ++r) { release_slot(pending.slots_[r]); }
    };
    for (std::size_t r = 0; r < rows; ++r) {
        const auto& d                = decisions[r];
        const bool constraint_failed = pending.constraint_failed_[r] || pending.token_domain_failed_[r];
        if (d.cancelled || d.failed) {
            if ((d.cancelled && d.failed) || (!d.cancelled && d.failed != constraint_failed) || d.accepted_tokens != 0 || !d.terminal) {
                release_all();
                throw std::logic_error(options_.model_name + ": pending decision is invalid");
            }
        } else if (d.accepted_tokens < 1 || d.accepted_tokens > slots_[pending.slots_[r]].lane.pending_tokens.size()) {
            release_all();
            throw std::logic_error(options_.model_name + ": a row commits 1 to its licensed tokens");
        }
    }
    CommitResult out;
    out.row_count = rows;
    for (std::size_t r = 0; r < rows; ++r) {
        const auto& d            = decisions[r];
        const std::uint32_t slot = pending.slots_[r];
        Lane& l                  = slots_[slot].lane;
        out.rows[r].speculative_counters.rounds          = l.spec_rounds;
        out.rows[r].speculative_counters.drafted_tokens  = l.spec_drafted;
        out.rows[r].speculative_counters.accepted_tokens = l.spec_accepted;
        out.rows[r].speculative_counters.ngram_rounds          = l.ngram_rounds;
        out.rows[r].speculative_counters.ngram_drafted_tokens  = l.ngram_drafted;
        out.rows[r].speculative_counters.ngram_accepted_tokens = l.ngram_accepted;
        if (d.cancelled || d.failed) {
            // The verify row's state keeps only its first column (the committed token it ran), so the slot's held
            // sequence stays usable; a device fault there drops it instead.
            try {
                keep_verified(slot, 1);
            } catch (...) {
            }
            out.rows[r].speculative = speculative(slot);
            out.rows[r].timings     = timings(slot);
            out.rows[r].disposition = d.failed ? runtime::CommitDisposition::FailedReleased : runtime::CommitDisposition::CancelledReleased;
            release_slot(slot);
            continue;
        }
        if (l.history.size() == l.prompt_tokens) { l.first_token_seconds = seconds_between(l.admitted, Clock::now()); }
        for (std::uint32_t t = 0; t < d.accepted_tokens; ++t) {
            l.history.push_back(l.pending_tokens[t]);
            ++l.generated[l.pending_tokens[t]];
        }
        try {
            keep_verified(slot, d.accepted_tokens);
        } catch (...) {
            release_all();
            throw;
        }
        l.phase                 = d.terminal ? Phase::Finishable : Phase::Decode;
        out.rows[r].disposition = d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
        out.rows[r].timings     = timings(slot);
    }
    out.timing.post_host_ns = elapsed_ns(start);
    return out;
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    DiscardResult out;
    if (pending.owner_ != this || pending.transaction_ != pending_ || pending_ == 0) { return out; }
    pending.owner_ = nullptr;
    pending_       = 0;
    out.row_count  = pending.rows_;
    for (std::size_t r = 0; r < pending.rows_; ++r) {
        // A verify row the forward was not cut back from: the slot's state is past its held sequence.
        if (slots_[pending.slots_[r]].lane.verifying) { drop_held(pending.slots_[r]); }
        release_slot(pending.slots_[r]);
    }
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

FinishResult Program::finish(SequenceHandle sequence) noexcept {
    FinishResult out;
    if (!valid(sequence) || slots_[sequence.slot_].lane.phase != Phase::Finishable || in_pending(sequence.slot_)) { return out; }
    out.timings     = timings(sequence.slot_);
    out.speculative = speculative(sequence.slot_);
    release_slot(sequence.slot_);
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

AbortResult Program::abort(SequenceHandle sequence) noexcept {
    AbortResult out;
    if (!valid(sequence) || in_pending(sequence.slot_)) { return out; }
    out.timings     = timings(sequence.slot_);
    out.speculative = speculative(sequence.slot_);
    try {
        forward_->synchronize();
    } catch (...) {
        drop_held(sequence.slot_); // a device fault: the slot's state is not what its held tokens say
    }
    release_slot(sequence.slot_);
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

void Program::fail_all_cleanup() noexcept {
    try {
        forward_->synchronize();
    } catch (...) {
    }
    pending_  = 0;
    binding_  = std::nullopt;
    for (std::uint32_t slot = 0; slot < lanes(); ++slot) {
        drop_held(slot);
        release_slot(slot);
    }
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    out.capacity.state_slots   = lanes();
    out.capacity.main_kv_pages = pages(options_.max_context) * lanes();
    for (const Slot& s : slots_) {
        if (s.lane.phase == Phase::Free) { continue; }
        ++out.occupied.state_slots;
        out.occupied.main_kv_pages += pages(std::max(s.lane.extent, 1U));
    }
    return out;
}

MemorySummary Program::memory_summary() const noexcept {
    MemorySummary out;
    out.device                      = options_.device;
    out.max_context                 = options_.max_context;
    out.kv_capacity                 = options_.max_context * lanes();
    out.kv_capacity_page_groups     = pages(options_.max_context) * lanes();
    out.kv_capacity_max_page_groups = out.kv_capacity_page_groups;
    out.kv_cache                    = KvCacheStorage::BFloat16;
    out.kv_payload_bytes            = forward_->device_bytes();
    for (const Slot& s : slots_) {
        for (const auto& checkpoint : s.checkpoints) { out.kv_payload_bytes += checkpoint.state.device_bytes(); }
    }
    return out;
}

CheckpointImage Program::export_checkpoints(std::span<const CheckpointHandle>, const std::optional<PreparedSessionKey>&, std::string_view,
                                            std::vector<std::uint8_t>) const {
    throw std::logic_error(options_.model_name + " has no context store");
}
std::size_t Program::checkpoint_image_host_bytes(std::span<const std::uint8_t>, std::string_view) const {
    throw std::invalid_argument(options_.model_name + " has no context store");
}
std::optional<ImportedCheckpoints> Program::import_checkpoints(std::span<const std::uint8_t>, std::string_view) {
    throw std::invalid_argument(options_.model_name + " has no context store");
}

} // namespace ninfer::models::lane_program
