#pragma once

// Written for NInfer-3090.
//
// The Program DeepSeek-V4.1-Flash, NemoChonk and Nanbeige share: the smallest implementation of the execution contract
// EngineCore drives (the surface of models/qwen4_exp/program/program.h) over a BatchedForward (sequence_forward.h).
// NemoChonk's models/nemochonk/execution/forward.h is one, with one slot per lane; DeepSeek-V4's and Nanbeige's are
// SequenceForwards, served as a one-slot BatchedForward (one lane: a second request waits in the Engine's queue).
// Each model passes its own ProgramOptions::model_name for every message. The whole request's extent is reserved at
// admission, the forward runs synchronously, sampling is on the host over the FP32 logits.
//
// Lanes. The Program has one lane per forward slot. The Engine's lane id only says a lane is free; the Program picks
// which slot serves the request (below), so a slot keeps its held sequence across requests. A decode round runs
// every decoding lane's next token as one forward call of one-token rows, and samples each row; a prefill step runs
// one lane's next chunk (the Engine interleaves: each worker cycle runs a decode round over the decoding lanes and
// then one prefill step, which honours the Engine's step cap). There is no pausing, so a lane holds its slot from
// admission to the end of its request.
//
// Prefix reuse: each slot's state belongs to one sequence, and the Program keeps that sequence's tokens (the slot's
// `held`, the positions the state covers) after the request ends, plus up to checkpoints_per_lane
// ForwardCheckpoints of earlier positions of it, the last one always at the prompt's end less its last token. A
// request whose prompt starts with a slot's whole held sequence continues from its end; one that agrees with it
// only up to a checkpoint's position restores that checkpoint (prefix_reuse.h has the rule and the chat shapes it
// serves). Admission takes the free slot that skips the most prompt tokens; with no reuse anywhere it takes an empty
// slot, else the one released longest ago, so the other slots keep their sessions. The Engine hears of it as a root
// source with `reused_tokens` (no CheckpointHandle: nothing is shared or stored, so there is no context cache, no
// capture and no context store), counts the skipped prompt tokens as reused and runs only the rest of the prefill. A
// request with allow_prefix_reuse off runs from position 0 and takes no checkpoint (it leaves its slot empty).
//
// Speculation (ProgramOptions::draft_tokens, a forward with a draft layer: NemoChonk's MTP). Each decode round
// first drafts up to draft_tokens tokens after every lane's last token, then runs each lane's row [last token,
// drafts...] as one verify call and samples its columns in order under the lane's own sampling: a column whose
// sample equals the next draft accepts it and goes on, the first that differs ends the row with its own sample.
// The drafts are argmax picks, so taking the target's sample where they differ keeps sampling exact. A row's
// licensed tokens are its accepted drafts and that last sample; the forward keeps the columns the Engine commits.
// A lane under a grammar, or with one token of budget left, drafts nothing that round. With adaptive_drafting (the
// default) only a round of at most drafting_rows rows drafts, and only while drafting measures faster
// (draft_policy.h); otherwise every round drafts. Drafts unlikely to be accepted are not verified (draft_min_joint).
//
// N-gram copies (ProgramOptions::ngram_draft_tokens, one lane, a forward that verifies: Nanbeige). A greedy round with no
// grammar whose last tokens occurred earlier in the request drafts what followed them there and verifies it the same
// way; a round with no such match is a plain one.
//
// Not here, each refused or reported as absent the way qwen4_exp's Program does for what it lacks: the
// context cache and the context store (a stored or shared prefix), pausing, vision, prompt grafts,
// log-probabilities. docs/maintainer/dsv4-flash-plan.md, docs/maintainer/nemochonk-model.md ("Runtime").

#include "models/lane_program/draft_policy.h"
#include "models/lane_program/sequence_forward.h"
#include "models/lane_program/prefix_reuse.h"
#include "models/host_sampling.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/graft.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/program.h"
#include "models/qwen3_5/program/speculative/ngram_proposer.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/request.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/timing.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::models::lane_program {

using PreparedPrompt      = qwen3_5::PreparedPrompt;
using Frontend            = qwen3_5::Frontend;
using OutputSession       = qwen3_5::OutputSession;
using PublishedOutput     = qwen3_5::PublishedOutput;
using PreparedSessionKey  = qwen3_5::PreparedSessionKey;
using CheckpointHandle    = qwen3_5::CheckpointHandle;
using CheckpointMetadata  = qwen3_5::CheckpointMetadata;
using CheckpointSummary   = qwen3_5::CheckpointSummary;
using CheckpointImage     = qwen3_5::CheckpointImage;
using ImportedCheckpoints = qwen3_5::ImportedCheckpoints;
using SourceCandidate     = qwen3_5::SourceCandidate;
using BindingReservation  = qwen3_5::BindingReservation;
using CapturePreparation  = qwen3_5::CapturePreparation;
using ContextOperationKind = qwen3_5::ContextOperationKind;
using ExecutionUnitKind   = qwen3_5::ExecutionUnitKind;

class Program;

class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();
    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;
    [[nodiscard]] const qwen3_5::PreparedContextCache& context_cache() const noexcept;
    // No context cache: no capture frontiers, no shared prefixes.
    [[nodiscard]] std::vector<std::uint32_t> capture_frontiers() const { return {}; }
    [[nodiscard]] std::vector<std::uint32_t> shared_prefix_frontiers() const { return {}; }
    [[nodiscard]] std::optional<qwen3_5::PrefixShortlistKey> prefix_shortlist_key(std::uint32_t) const noexcept {
        return std::nullopt;
    }

    struct Impl;

private:
    explicit RequestBasePlan(std::shared_ptr<Impl> impl) noexcept;
    std::shared_ptr<Impl> impl_;
    friend class Program;
};

class SequenceHandle {
public:
    SequenceHandle() noexcept                                       = default;
    SequenceHandle(const SequenceHandle&) noexcept                  = default;
    SequenceHandle& operator=(const SequenceHandle&) noexcept       = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;

private:
    const void* owner_ = nullptr;
    std::uint64_t epoch_ = 0;
    std::uint32_t slot_  = 0;
    friend class Program;
};

struct ContextDemotion {
    std::vector<CheckpointHandle> sources;
    std::size_t host_bytes     = 0;
    std::size_t host_placeable = 0;
    runtime::ContextResourceUsage released;
};

struct ContextRelease {
    std::vector<CheckpointHandle> sources;
    runtime::ContextResourceUsage released;
};

class ContextDemotionBatch {
public:
    [[nodiscard]] bool append(const ContextDemotion&) { return false; }
    [[nodiscard]] bool covers(const ContextRelease&) const { return false; }
    [[nodiscard]] std::optional<ContextDemotion> finish() const { return std::nullopt; }
};

struct ContextReclaimPlan {
    std::vector<ContextDemotion> demotions;
    std::vector<ContextRelease> releases;

    [[nodiscard]] ContextDemotionBatch begin_kv_batch(runtime::ContextResourceUsage) const { return {}; }
    [[nodiscard]] std::uint64_t recovery_loss(std::span<const CheckpointHandle>, std::span<const CheckpointHandle>) const {
        return 0;
    }
};

// A paused request. This Program never pauses; the type exists for the contract.
class ResumeState {
public:
    ResumeState() noexcept = default;
    [[nodiscard]] bool has_snapshot() const noexcept { return false; }
    [[nodiscard]] std::optional<CheckpointHandle> snapshot_handle() const noexcept { return std::nullopt; }
    [[nodiscard]] std::uint32_t frontier() const noexcept { return 0; }
};

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    // Decode: remaining output budget. Control: exact forced span. Other kinds: zero.
    std::uint32_t tokens = 0;
};

// The tokens one model unit sampled (one per row: a decode round's lanes, or the lane whose prefill finished),
// awaiting the Engine's commit decision.
// The most tokens a row carries: a verify row's last token and its drafts (draft_tokens or ngram_draft_tokens, + 1).
inline constexpr std::uint32_t kMaxRowTokens = 16;

class PendingBatch {
public:
    PendingBatch() noexcept = default;
    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), transaction_(std::exchange(other.transaction_, 0)),
          rows_(std::exchange(other.rows_, 0)), stride_(other.stride_), slots_(other.slots_), tokens_(other.tokens_),
          counts_(other.counts_),
          timing_(std::exchange(other.timing_, {})), constraint_failed_(other.constraint_failed_),
          token_domain_failed_(other.token_domain_failed_) {}
    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return owner_ != nullptr ? rows_ : 0; }
    // Row r's tokens at r * row_stride(), its first row_counts()[r] licensed (one each when row_counts() is empty).
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return {tokens_.data(), row_count() * stride_}; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept {
        return stride_ == 1 ? std::span<const std::int32_t>{} : std::span<const std::int32_t>(counts_.data(), row_count());
    }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return stride_; }
    [[nodiscard]] bool constraint_failed(std::size_t row) const noexcept { return row < rows_ && constraint_failed_[row]; }
    [[nodiscard]] bool token_domain_failed(std::size_t row) const noexcept { return row < rows_ && token_domain_failed_[row]; }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

private:
    const void* owner_         = nullptr;
    std::uint64_t transaction_ = 0;
    std::size_t rows_          = 0;
    std::uint32_t stride_      = 1;
    std::array<std::uint32_t, kMaximumConcurrency> slots_{}; // each row's slot
    std::array<TokenId, kMaximumConcurrency * kMaxRowTokens> tokens_{};
    std::array<std::int32_t, kMaximumConcurrency> counts_{};
    runtime::ExecutionTiming timing_;
    std::array<bool, kMaximumConcurrency> constraint_failed_{};
    std::array<bool, kMaximumConcurrency> token_domain_failed_{}; // a licensed logit was not finite: the row fails numerically
    friend class Program;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    bool partial                          = false;
    bool cap_applied                      = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    bool capture_ready = false;
    std::vector<runtime::ContextTransferObservation> landed_transfers;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;

    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
        std::uint64_t fallback_steps  = 0;
        std::uint64_t ngram_rounds          = 0;
        std::uint64_t ngram_drafted_tokens  = 0;
        std::uint64_t ngram_accepted_tokens = 0;
        std::uint64_t relaxed_kept          = 0;
    } speculative_counters;
};

struct CommitResult {
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
    std::array<bool, kMaximumConcurrency> capture_ready{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::optional<CheckpointHandle> checkpoint;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ReplayProgress {
    bool capture_ready             = false;
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    runtime::ExecutionTiming timing;
};

struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool advanced             = false;
    bool complete             = false;
    bool published            = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    bool replaying = false;
    std::vector<CheckpointHandle> private_points;
    std::vector<CheckpointHandle> retired_checkpoints;
    std::vector<CheckpointHandle> captured_checkpoints;
    std::vector<runtime::ContextTransferObservation> transfers;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
    std::size_t host_reserved_bytes      = 0;
    std::size_t host_peak_occupied_bytes = 0;
    std::uint32_t host_state_slots       = 0;
    std::size_t host_kv_bytes            = 0;
    std::size_t host_free_extents        = 0;
    std::uint64_t host_geometry_failures = 0;
    std::uint64_t host_shortage_failures = 0;
    std::size_t host_pause_reserve_bytes          = 0;
    std::size_t host_pause_reserve_occupied_bytes = 0;
};

struct ProgramOptions {
    std::uint32_t max_context   = 0;
    // The most prompt tokens one forward call takes (Forward's max_chunk).
    std::uint32_t prefill_chunk = 512;
    // The public vocabulary: sampled tokens and grammar masks cover [0, token_domain).
    std::uint32_t token_domain = 0;
    // The model's name in every message the Program throws.
    std::string model_name;
    // The checkpoints each lane keeps of its held sequence (each one forward checkpoint_bytes() on the device).
    std::uint32_t checkpoints_per_lane = 4;
    // The device memory_summary() reports (the SequenceForward constructor takes it from the DeviceContext).
    int device = 0;
    // Speculation: the drafts a decode round verifies after each lane's last token, 0 (off) to the forward's
    // max_drafts() (and below kMaxRowTokens).
    std::uint32_t draft_tokens = 0;
    // Draft only while it measures faster (DraftPolicy); off: every decode round drafts.
    bool adaptive_drafting = true;
    // With adaptive_drafting, the most rows a drafting round has. More rows already share the experts they load, so a
    // column costs them nearly as much as a token gains: on the RTX 3090 four rows lost
    // (two and three are not measured cleanly yet).
    std::uint32_t drafting_rows = 1;
    // A row's drafts end before the first whose chance of being reached and accepted, the product of the draft layer's
    // probabilities so far, is below this (0: every draft is verified). Only speed changes, never the output. A wasted
    // column costs about half a plain round on the RTX 3090, a wasted later one less.
    float draft_min_joint = 0.4F;
    // N-gram copies: the most drafts of a copy round (0: off; below kMaxRowTokens, and a round takes no more than the
    // forward's max_drafts()), and the tokens a copy's source must match before it. One lane, without draft_tokens.
    std::uint32_t ngram_draft_tokens = 0;
    std::uint32_t ngram_min_match    = 12;
};

class Program {
public:
    // `forward` must outlive the Program. `device` supplies the stream the forward runs on. One lane.
    Program(SequenceForward& forward, DeviceContext& device, ProgramOptions options);
    // `forward` must outlive the Program. One lane per forward slot (at most kMaximumConcurrency).
    Program(BatchedForward& forward, ProgramOptions options);
    ~Program() noexcept;
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] CheckpointHandle install_external_checkpoint(const qwen3_5::PromptGraft&);
    [[nodiscard]] std::optional<SourceCandidate>
    inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> checkpoint, bool consume_source = false,
                   std::span<const CheckpointHandle> private_points = {},
                   std::span<const CheckpointHandle> retired_points = {}) const;
    [[nodiscard]] qwen3_5::PrefixShortlistKey checkpoint_key(CheckpointHandle, std::uint32_t) const;
    [[nodiscard]] runtime::ContextResourceUsage checkpoint_footprint(std::span<const CheckpointHandle>) const { return {}; }
    [[nodiscard]] CheckpointSummary checkpoint_summary(CheckpointHandle) const;
    [[nodiscard]] CheckpointMetadata checkpoint_metadata(CheckpointHandle) const;
    [[nodiscard]] bool checkpoint_matches(CheckpointHandle, const RequestBasePlan&) const { return false; }
    [[nodiscard]] runtime::PrefillWork prefill_work(const RequestBasePlan& base, std::uint32_t begin, std::uint32_t end) const;
    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(CheckpointHandle, const RequestBasePlan&, std::uint32_t) const {
        return 0;
    }
    [[nodiscard]] std::uint64_t checkpoint_recovery_loss(std::span<const CheckpointHandle>, std::span<const CheckpointHandle>) const {
        return 0;
    }
    [[nodiscard]] bool valid_checkpoint(CheckpointHandle) const noexcept { return false; }
    [[nodiscard]] bool release_checkpoint(CheckpointHandle) noexcept { return false; }
    [[nodiscard]] bool revoke_snapshot(ResumeState&) noexcept { return false; }
    [[nodiscard]] runtime::ContextResourceUsage snapshot_resources(const ResumeState&) const { return {}; }
    [[nodiscard]] std::size_t host_bytes_released(std::span<const CheckpointHandle>) const { return 0; }
    [[nodiscard]] std::optional<std::size_t> pause_host_bytes(SequenceHandle) const { return std::nullopt; }
    [[nodiscard]] std::size_t pause_state_image_unplaced(SequenceHandle) const { return 0; }
    [[nodiscard]] bool pause_snapshot_fits(SequenceHandle) const { return false; }
    [[nodiscard]] std::size_t release_redundant_host(std::span<const CheckpointHandle>, std::optional<SequenceHandle> = std::nullopt) {
        return 0;
    }
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    [[nodiscard]] bool reclaim_capture_reservation(runtime::ContextResourceUsage) { return false; }
    void release_units(std::span<const SequenceHandle>) noexcept {}
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane, const SourceCandidate& source,
                                                   ResumeState* resume = nullptr,
                                                   ExecutionUnitKind resume_kind = ExecutionUnitKind::Decode,
                                                   std::uint32_t resume_tokens   = 1);
    [[nodiscard]] bool prompt_fits_beside_residents(const RequestBasePlan&, const SourceCandidate&) const { return true; }
    [[nodiscard]] bool start_capture(SequenceHandle) { return false; }
    [[nodiscard]] bool capture_is_input(SequenceHandle) const { return false; }
    [[nodiscard]] std::optional<CapturePreparation> prepare_capture(SequenceHandle) { return std::nullopt; }
    void skip_capture(SequenceHandle) {}
    [[nodiscard]] ContextReclaimPlan plan_reclaim(std::span<const CheckpointHandle>, std::span<const CheckpointHandle>,
                                                  runtime::ContextResourceUsage) const {
        return {};
    }
    [[nodiscard]] std::vector<ContextRelease> plan_releases(std::span<const CheckpointHandle>, std::span<const CheckpointHandle>,
                                                            runtime::ContextResourceUsage) const {
        return {};
    }
    [[nodiscard]] bool start_demote(const ContextDemotion&) { return false; }
    [[nodiscard]] bool start_pause(SequenceHandle, bool, runtime::ExecutionTiming* = nullptr, bool = false) { return false; }
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool has_context_transaction() const noexcept { return binding_.has_value(); }
    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept { return false; }
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept { return false; }
    [[nodiscard]] runtime::ResourceReservation reserve_vision_window(SequenceHandle) { return {.reserved = true}; }
    [[nodiscard]] bool vision_pending(SequenceHandle) const noexcept { return false; }
    bool poll_vision() { return false; }
    bool drain_vision_window() { return false; }
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing = nullptr,
                                                  runtime::TokenMaskProvider* masks = nullptr, std::uint32_t max_tokens = 0,
                                                  std::uint32_t layer_slices = 0);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing = nullptr,
                                      runtime::TokenMaskProvider* masks       = nullptr);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences, std::span<const TokenId> row_major_tokens,
                         std::uint32_t row_stride, std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                                      runtime::CommitObservation observation  = runtime::CommitObservation::AllRows,
                                      runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept {}
    [[nodiscard]] CheckpointImage export_checkpoints(std::span<const CheckpointHandle>, const std::optional<PreparedSessionKey>&,
                                                     std::string_view, std::vector<std::uint8_t> = {}) const;
    [[nodiscard]] std::size_t checkpoint_image_host_bytes(std::span<const std::uint8_t>, std::string_view) const;
    [[nodiscard]] std::optional<ImportedCheckpoints> import_checkpoints(std::span<const std::uint8_t>, std::string_view);

    // The lanes (forward slots).
    [[nodiscard]] std::uint32_t lanes() const noexcept { return static_cast<std::uint32_t>(slots_.size()); }

private:
    using Clock = std::chrono::steady_clock;
    enum class Phase : std::uint8_t { Free, Binding, Prefill, Pending, Decode, Finishable };

    // The request a lane serves.
    struct Lane {
        Phase phase = Phase::Free;
        std::uint64_t epoch = 0; // the bound request's handle epoch (unique across the Program's life)
        std::shared_ptr<RequestBasePlan::Impl> base;
        std::vector<TokenId> history; // the prompt, then every committed token
        std::uint32_t state_tokens  = 0; // history tokens the forward has consumed
        std::uint32_t prompt_tokens = 0;
        std::uint32_t extent        = 0;
        PrefixReuse reuse; // what binding chose: applied when the binding completes
        // The sampled tokens awaiting commit (a decode row's licensed tokens), and whether its row ran as a verify
        // row the forward has not yet cut back (keep()).
        std::vector<TokenId> pending_tokens;
        bool verifying = false;
        TokenCounts generated;
        // Speculation: rounds that drafted, drafts verified and accepted, and how often draft k was accepted.
        std::uint64_t spec_rounds   = 0;
        std::uint64_t spec_drafted  = 0;
        std::uint64_t spec_accepted = 0;
        std::vector<std::uint64_t> accepted_per_position; // the draft layer's rounds only
        // The part of the three counts above that n-gram copies made.
        std::uint64_t ngram_rounds   = 0;
        std::uint64_t ngram_drafted  = 0;
        std::uint64_t ngram_accepted = 0;
        std::optional<qwen3_5::detail::NgramRequestIndex> ngram_index;
        std::mt19937_64 rng;
        runtime::BeginSummary begin;
        Clock::time_point admitted;
        double first_token_seconds = 0.0;
        double prefill_seconds     = 0.0;
        double decode_seconds      = 0.0;
    };
    struct HeldCheckpoint {
        std::uint32_t position = 0;
        ForwardCheckpoint state;
    };
    // One forward slot: the request it serves, and for prefix reuse the tokens of the sequence its state holds and
    // checkpoints of positions of it.
    struct Slot {
        Lane lane;
        std::vector<TokenId> held;
        std::vector<HeldCheckpoint> checkpoints;
        std::uint64_t released = 0; // when its last request ended (a counter): the oldest is replaced first

        // Move-only, said explicitly: MSVC instantiates an implicit copy constructor of std::vector<HeldCheckpoint>
        // (move-only checkpoints) and fails to compile it, where GCC and Clang leave it unused.
        Slot()                       = default;
        Slot(Slot&&)                 = default;
        Slot& operator=(Slot&&)      = default;
        Slot(const Slot&)            = delete;
        Slot& operator=(const Slot&) = delete;
    };
    // A slot's next forward rows: tokens history[from, to) of its lane.
    struct SlotRun {
        std::uint32_t slot = 0;
        std::size_t from   = 0;
        std::size_t to     = 0;
    };

    // `forward` null: the owned forward is the one the Program runs.
    Program(std::unique_ptr<BatchedForward> owned, BatchedForward* forward, ProgramOptions options);
    [[nodiscard]] bool single() const noexcept { return slots_.size() == 1; }
    void require_sequence(SequenceHandle sequence) const;
    [[nodiscard]] SequenceHandle handle(std::uint32_t slot) const noexcept;
    [[nodiscard]] bool valid(SequenceHandle sequence) const noexcept;
    [[nodiscard]] bool in_pending(std::uint32_t slot) const noexcept;
    void release_slot(std::uint32_t slot) noexcept;
    // Runs each slot's history[from, to) through the forward from position `from` and waits for it: one call per
    // chunk when a single slot runs (up to prefill_chunk tokens), one call of all rows otherwise (each row's tokens
    // together within prefill_chunk). The last call's logits then hold one column per run, in order. Each slot's
    // held sequence follows its state; a failure drops the held sequences of every slot that ran.
    void run_forward(std::span<const SlotRun> runs);
    // The reuse a request would get from `slot` now (nothing when its plan allows none, or the slot's state does
    // not match its held sequence).
    [[nodiscard]] PrefixReuse plan_reuse(const RequestBasePlan::Impl& base, std::uint32_t slot) const;
    // The free slot a request would bind to now and its reuse there (no slot when every lane is busy).
    [[nodiscard]] std::optional<std::pair<std::uint32_t, PrefixReuse>> choose_slot(const RequestBasePlan::Impl& base) const;
    // Forgets a slot's held sequence and its checkpoints: the slot's state no longer matches any tokens.
    void drop_held(std::uint32_t slot) noexcept;
    // Saves a slot's state at `position` (the slot must stand there) unless a checkpoint already covers it.
    // Best effort: a device without room for the copy just has no checkpoint.
    void capture_checkpoint(std::uint32_t slot, std::uint32_t position) noexcept;
    // Picks row `row`'s next token (the logits read back by read_logits) under its lane's sampling and the grammar
    // mask the Engine supplies for that row.
    // Engine row `row`, logit column `column` (of the last read_logits), under `generated` as the penalties' counts.
    TokenId sample_row(std::uint32_t slot, std::size_t row, std::size_t column, const TokenCounts& generated,
                       runtime::TokenMaskProvider* masks, bool& constraint_failed, bool& numerical_failure);
    // Each lane's verify row: its last committed token, then its drafts.
    using VerifyRows = std::array<std::vector<std::int32_t>, kMaximumConcurrency>;
    enum class DraftSource : std::uint8_t { DraftLayer, NgramCopy };
    // A speculative decode round of the draft layer (draft_tokens_ > 0).
    [[nodiscard]] PendingBatch decode_speculative(std::span<const std::uint32_t> slots, std::span<const runtime::RoundBudget> budgets,
                                                  runtime::TokenMaskProvider* masks, Clock::time_point start);
    // The lone lane's copy of what followed its last tokens before (none: nothing matches, or the round may not copy).
    [[nodiscard]] std::vector<TokenId> ngram_drafts(std::uint32_t slot, const runtime::RoundBudget& budget, runtime::TokenMaskProvider* masks);
    // One verify call of the rows, each row's columns sampled in order. `wait`: when the round's device work began.
    [[nodiscard]] PendingBatch verify_rows(std::span<const std::uint32_t> slots, const VerifyRows& row_tokens, DraftSource source,
                                           runtime::TokenMaskProvider* masks, Clock::time_point start, Clock::time_point wait);
    // Slot `slot`'s verify row keeps its first `kept` columns: the forward cuts back, the held sequence follows.
    void keep_verified(std::uint32_t slot, std::uint32_t kept);
    [[nodiscard]] SpeculativeStats speculative(std::uint32_t slot) const;
    [[nodiscard]] GenerationTimings timings(std::uint32_t slot) const;
    // `tokens` row-major at `stride` (1: one token a row); `counts` each row's licensed tokens (empty: one each).
    [[nodiscard]] PendingBatch open_pending(std::span<const std::uint32_t> slots, std::span<const TokenId> tokens,
                                            std::span<const bool> constraint_failed, std::span<const bool> numerical,
                                            runtime::ExecutionTiming timing, std::uint32_t stride = 1,
                                            std::span<const std::int32_t> counts = {});

    std::unique_ptr<BatchedForward> owned_forward_; // the one-slot adapter over a SequenceForward
    BatchedForward* forward_ = nullptr;
    ProgramOptions options_;

    std::vector<Slot> slots_;
    std::uint64_t epoch_       = 0;
    std::uint64_t transaction_ = 0;
    std::uint64_t release_clock_ = 0;
    std::uint64_t pending_     = 0; // the open pending batch's transaction, or 0
    std::array<std::uint32_t, kMaximumConcurrency> pending_slots_{};
    std::size_t pending_rows_ = 0;
    std::optional<std::uint32_t> binding_; // the slot whose binding the next poll_context completes
    std::uint32_t draft_tokens_ = 0;
    DraftPolicy draft_policy_;
    std::uint32_t row_stride_ = 1;   // a verify row's most tokens
    std::vector<float> host_logits_; // token_domain per column: row_stride_ per lane
    std::vector<std::uint32_t> mask_words_;
};

// The common EngineCore is instantiated once for this model.
struct RuntimeTypes {
    using Frontend          = lane_program::Frontend;
    using PreparedPrompt    = lane_program::PreparedPrompt;
    using OutputSession     = lane_program::OutputSession;
    using PublishedOutput   = lane_program::PublishedOutput;
    using RequestBasePlan   = lane_program::RequestBasePlan;
    using SequenceHandle    = lane_program::SequenceHandle;
    using CheckpointHandle  = lane_program::CheckpointHandle;
    using CheckpointSummary = lane_program::CheckpointSummary;
    using SourceCandidate   = lane_program::SourceCandidate;
    using ResumeState       = lane_program::ResumeState;
    using ExecutionUnit     = lane_program::ExecutionUnit;
    using ExecutionUnitKind = lane_program::ExecutionUnitKind;
    using ContextProgress   = lane_program::ContextProgress;
    using PendingBatch      = lane_program::PendingBatch;
    using PrefillProgress   = lane_program::PrefillProgress;
    using ReplayProgress    = lane_program::ReplayProgress;
    using CommitResult      = lane_program::CommitResult;
    using DiscardResult     = lane_program::DiscardResult;
    using FinishResult      = lane_program::FinishResult;
    using AbortResult       = lane_program::AbortResult;
    using Program           = lane_program::Program;
    using CacheSessionKey   = lane_program::PreparedSessionKey;
    using CheckpointImage   = lane_program::CheckpointImage;
};

} // namespace ninfer::models::lane_program
