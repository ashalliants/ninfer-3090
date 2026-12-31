#pragma once
#include "core/device_snapshot.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/host_placement.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/recovery_loss.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer {
struct DeviceContext;
class ScoreRowSink;
}

namespace ninfer::models::qwen3_5 {
namespace execution {
class Parameters;
}

namespace detail {
struct SequencePlanImpl;
struct SequencePlannerImpl;
struct RequestBasePlanImpl;
struct ResumeStateImpl;
struct DemotionPlan;
struct ReleasePlan;
struct ReclaimPlan;
struct DemotionBatch;
class ProgramImpl;
struct ContractAccess;
} // namespace detail
class SequencePlanner;
class Program;

struct GraphExecutionProfile {
    std::uint32_t min            = 0;
    std::uint32_t max            = 0;
    std::uint32_t topology_class = 0;
};
enum class TextPhase { Prefill, Verify };

struct PrefixShortlistKey {
    std::array<std::uint64_t, 2> digests{};
    std::uint32_t frontier                                                  = 0;
    std::uint32_t identity_tag                                              = 0;
    friend bool operator==(PrefixShortlistKey, PrefixShortlistKey) noexcept = default;
};

class SequencePlan {
public:
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();

    SequencePlan(const SequencePlan&)            = delete;
    SequencePlan& operator=(const SequencePlan&) = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    // What each further pipeline-stage device reserves (device 1 first). Empty on one device.
    [[nodiscard]] std::span<const std::size_t> extra_rank_reservation_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;
    [[nodiscard]] std::size_t host_capacity_bytes() const noexcept;

private:
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl> impl_;

    friend class SequencePlanner;

    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&);
};

class SequencePlanner {
public:
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();

    SequencePlanner(const SequencePlanner&)            = delete;
    SequencePlanner& operator=(const SequencePlanner&) = delete;

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    [[nodiscard]] SequencePlan finalize(std::uint32_t main_page_groups) &&;

private:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlannerImpl> impl_;

    friend SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                 const EngineOptions&);
};

// A request the lossy long-prompt prefill can take (docs/maintainer/lossy-long-prefill.md): the
// Program has the scout scratch, and the prompt is text only, has no installed graft and was not
// rewritten onto a lossy lineage. `exact_end` is the planned end of the product prompt, the deepest
// SharedStablePrefix opportunity (0 without one); the request's M is
// max(exact_end, reuse frontier), and the trigger compares prompt_tokens - M with the threshold.
struct LossyPlan {
    std::uint32_t exact_end = 0;
};

class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();

    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;
    [[nodiscard]] const PreparedContextCache& context_cache() const noexcept;
    [[nodiscard]] std::vector<std::uint32_t> capture_frontiers() const;
    // The capture frontiers that publish a SharedPrefix checkpoint, the only role another request
    // can use while the capturing request is still running.
    [[nodiscard]] std::vector<std::uint32_t> shared_prefix_frontiers() const;
    [[nodiscard]] std::optional<PrefixShortlistKey>
    prefix_shortlist_key(std::uint32_t frontier) const noexcept;
    // Set when the request may take the lossy prefill path; see LossyPlan.
    [[nodiscard]] std::optional<LossyPlan> lossy() const noexcept;
    // `frontier` of this plan's prompt in the client's prompt tokens: unchanged unless the prompt
    // was rewritten onto, or compacted into, a lossy lineage (gap maps), where dropped tokens count
    // again. Usage and prompt progress report in these terms.
    [[nodiscard]] std::uint32_t reported_frontier(std::uint32_t frontier) const noexcept;

private:
    explicit RequestBasePlan(std::shared_ptr<detail::RequestBasePlanImpl> impl) noexcept;
    std::shared_ptr<detail::RequestBasePlanImpl> impl_;

    friend class detail::ProgramImpl;
};

class SequenceHandle {
public:
    SequenceHandle() noexcept                                       = default;
    SequenceHandle(const SequenceHandle&) noexcept                  = default;
    SequenceHandle& operator=(const SequenceHandle&) noexcept       = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;

private:
    const void* owner_ = nullptr;
    runtime::LaneId lane_{};
    std::uint64_t epoch_ = 0;

    friend struct detail::ContractAccess;
};

// One complete immutable state/KV coverage record. Generation protects reused descriptors.
struct CheckpointHandle {
    const void* owner                                                   = nullptr;
    std::uint32_t index                                                 = 0;
    std::uint64_t generation                                            = 0;
    friend bool operator==(CheckpointHandle, CheckpointHandle) noexcept = default;
};

struct CheckpointMetadata {
    std::uint32_t frontier       = 0;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    bool leased                  = false;
};

struct CheckpointSummary {
    PrefixShortlistKey key;
    std::uint32_t frontier       = 0;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    bool leased                  = false;
    // Resources relevant to eviction; shared optional aliases are counted per record.
    runtime::ContextResourceUsage evictable_resources;
};

struct SourceCandidate {
    std::optional<CheckpointHandle> checkpoint;
    std::uint32_t reused_tokens = 0;
    runtime::PrefillWork remaining_work;
    std::vector<runtime::ContextTransferRequirement> transfers;
    bool consume_source = false;
    bool take_private   = false;
    bool move_state     = false;
    bool move_history   = false;
    bool split_state    = false;
    bool backup_state   = false;
    // Compatible carry intent. Binding may consume the selected point if its State slot
    // is necessary for execution and no preservation destination can be obtained.
    std::vector<CheckpointHandle> private_points;
    // Authorized retirement, applied only after binding capacity has been checked.
    std::vector<CheckpointHandle> retired_points;
};

struct BindingReservation {
    bool reserved          = false;
    bool source_valid      = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    std::vector<CheckpointHandle> retired_points;
    std::optional<CheckpointHandle> consumed_source;

    explicit operator bool() const noexcept { return reserved; }
};

struct ContextDemotion {
    std::vector<CheckpointHandle> sources;
    std::size_t host_bytes = 0;
    // Host bytes this quote's allocations could take from the free runs now: whole KV pages, or
    // one contiguous state image. Free bytes in runs too short for one are not counted (#402).
    std::size_t host_placeable = 0;
    // The size the destination is placed in: one KV page, or the state image. Victim selection
    // asks whether the free runs left by a release still hold `host_bytes` of whole units (#406).
    std::size_t host_unit = 0;
    runtime::ContextResourceUsage released;
    std::shared_ptr<const detail::DemotionPlan> impl;
};

struct ContextRelease {
    std::vector<CheckpointHandle> sources;
    // Guaranteed release in the queried shortage pool; other quantities are not inventoried.
    runtime::ContextResourceUsage released;
    std::shared_ptr<const detail::ReleasePlan> impl;
};

class ContextDemotionBatch {
public:
    ContextDemotionBatch(ContextDemotionBatch&&) noexcept;
    ContextDemotionBatch& operator=(ContextDemotionBatch&&) noexcept;
    ~ContextDemotionBatch();
    ContextDemotionBatch(const ContextDemotionBatch&)            = delete;
    ContextDemotionBatch& operator=(const ContextDemotionBatch&) = delete;

    [[nodiscard]] bool append(const ContextDemotion&);
    [[nodiscard]] bool covers(const ContextRelease&) const;
    [[nodiscard]] std::optional<ContextDemotion> finish() const;

private:
    explicit ContextDemotionBatch(std::unique_ptr<detail::DemotionBatch>);
    std::unique_ptr<detail::DemotionBatch> impl_;
    friend struct ContextReclaimPlan;
};

// Recovery loss of releasing a set (first span) from a prepared retained set, with further
// checkpoints (second span) also gone but not counted as lost (runtime::RecoveryLossTable).
using PreparedRecoveryLoss = runtime::PreparedRecoveryLoss<CheckpointHandle>;

// Read-only facts for one synchronous evaluation. Discard before any Native mutation or yield.
// start_demote independently revalidates the selected quote before reserving destinations.
struct ContextReclaimPlan {
    std::vector<ContextDemotion> demotions;
    std::vector<ContextRelease> releases;

    [[nodiscard]] ContextDemotionBatch begin_kv_batch(runtime::ContextResourceUsage shortage) const;
    [[nodiscard]] std::uint64_t recovery_loss(std::span<const CheckpointHandle> removed,
                                              std::span<const CheckpointHandle> surviving) const;
    // recovery_loss against `retained` less the removed set, prepared once for many queries.
    [[nodiscard]] PreparedRecoveryLoss
    prepare_recovery_loss(std::span<const CheckpointHandle> retained) const;

private:
    std::shared_ptr<detail::ReclaimPlan> impl_;
    friend class detail::ProgramImpl;
};

class ResumeState {
public:
    ResumeState(ResumeState&&) noexcept;
    ResumeState& operator=(ResumeState&&) noexcept;
    ~ResumeState();
    ResumeState(const ResumeState&)            = delete;
    ResumeState& operator=(const ResumeState&) = delete;
    [[nodiscard]] bool has_snapshot() const noexcept;
    [[nodiscard]] std::optional<CheckpointHandle> snapshot_handle() const noexcept;
    [[nodiscard]] std::uint32_t frontier() const noexcept;

private:
    explicit ResumeState(std::unique_ptr<detail::ResumeStateImpl>) noexcept;
    std::unique_ptr<detail::ResumeStateImpl> impl_;

    friend class detail::ProgramImpl;
};
enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    // Decode: remaining output budget. Control: exact forced span. Other kinds: zero.
    std::uint32_t tokens = 0;
};

class PendingBatch {
public:
    PendingBatch() noexcept = default;
    ~PendingBatch()         = default;

    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          transaction_(std::exchange(other.transaction_, 0)), rows_(other.rows_),
          row_count_(std::exchange(other.row_count_, 0)), tokens_(other.tokens_),
          row_counts_(other.row_counts_), row_stride_(other.row_stride_), timing_(other.timing_),
          constraint_failed_(other.constraint_failed_),
          token_domain_failed_(other.token_domain_failed_),
          token_logprobs_(std::move(other.token_logprobs_)) {
        other.tokens_     = {};
        other.row_counts_ = {};
        other.row_stride_ = 0;
        other.timing_     = {};
    }

    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }

    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }

    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return row_counts_; }

    [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }

    [[nodiscard]] bool constraint_failed(std::size_t row) const {
        return constraint_failed_.at(row);
    }

    // The row's sampled or licensed token left the public vocabulary: its request ends with a
    // numerical failure, the Engine and the other rows go on.
    [[nodiscard]] bool token_domain_failed(std::size_t row) const {
        return token_domain_failed_.at(row);
    }

    // The log-probabilities of the row's licensed tokens, in order, when its request asked for
    // them; empty otherwise. The Engine takes the entries of the tokens it commits.
    [[nodiscard]] std::span<const runtime::TokenLogprobs> token_logprobs(std::size_t row) const {
        return token_logprobs_.at(row);
    }

    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

private:
    const void* owner_         = nullptr;
    std::uint64_t transaction_ = 0;
    std::array<SequenceHandle, kMaximumConcurrency> rows_{};
    std::size_t row_count_ = 0;
    std::span<const TokenId> tokens_;
    std::span<const std::int32_t> row_counts_;
    std::uint32_t row_stride_ = 0;
    runtime::ExecutionTiming timing_;
    std::array<bool, kMaximumConcurrency> constraint_failed_{};
    std::array<bool, kMaximumConcurrency> token_domain_failed_{};
    std::array<std::vector<runtime::TokenLogprobs>, kMaximumConcurrency> token_logprobs_;

    friend struct detail::ContractAccess;
};

// How a lossy prefill's selection came out, reported once, by the step that ends the scout.
struct LossyOutcome {
    std::uint32_t exact_end       = 0; // M
    std::uint32_t uncached_tokens = 0; // |U| = original prompt tokens - M
    std::uint32_t kept_tokens     = 0; // of U; equals uncached_tokens when skipped
    bool skipped                  = false; // nothing dropped: Main prefills all of U, no gap map
    double scout_seconds          = 0.0;
    // The request reached M while another lane held the Program's one scout: it took no lossy path
    // and prefilled all of U (skipped is set too, kept_tokens == uncached_tokens, no scout ran).
    bool declined = false;
    // The kept offsets of U as maximal [begin, end) runs: all of U when skipped, none when
    // declined. The request log reports them under --request-log-lossy-detail.
    std::vector<std::array<std::uint32_t, 2>> kept_runs;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    // Lossy prefill only: prompt tokens this step scouted (its processed_prompt_tokens is then 0;
    // the cursor stays at M during the scout).
    std::uint32_t scouted_tokens = 0;
    // Lossy prefill only, on the step that ends the scout: the request's prompt_tokens from now on
    // (the compacted length; unchanged when skipped), the selection's outcome and, when the prompt
    // was compacted, the plan that now describes the request (summary, capture frontiers and
    // identity). The caller replaces its own plan with it: binding a resumed request to one of its
    // later checkpoints, for one, matches against the compacted identity.
    std::optional<std::uint32_t> compacted_prompt_tokens;
    std::optional<RequestBasePlan> compacted_plan;
    std::optional<LossyOutcome> lossy;
    bool complete                         = false;
    // Some layers of the step's chunk ran and the rest wait for the next call (layer_slices).
    bool partial = false;
    bool cap_applied                      = false; // see runtime::PrefillStepResult
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    bool capture_ready = false;
    // Main KV restored from the Host under this lane's first pass, measured once it landed.
    std::vector<runtime::ContextTransferObservation> landed_transfers;
};

// Program::advance_prefill_batch's result: one progress per member, in input order, and one Begin
// transaction over the members that finished their prompts (their progress carries none), in input
// order. The caller resolves every member's progress first, then commits the transaction.
struct PrefillBatchProgress {
    std::vector<PrefillProgress> members;
    std::optional<PendingBatch> pending;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;

    // Fixed-size cumulative observation, including active rows without copying per-position data.
    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens       = 0;
        std::uint64_t fallback_steps        = 0;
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

struct CapturePreparation {
    std::uint32_t frontier = 0;
    bool reserved          = false;
    runtime::ContextResourceUsage shortage;
    std::size_t host_bytes = 0;
    // A state image placed on the Host tier when the Device state pool is full takes one
    // contiguous run of `host_unit` bytes; `host_placeable` is the free bytes in runs that hold
    // one. The Engine then picks Host victims by the runs they leave, not by the bytes they free
    // (#731). 0: `host_bytes` may take any free bytes.
    std::size_t host_unit      = 0;
    std::size_t host_placeable = 0;
};
enum class ContextOperationKind : std::uint8_t { Bind, Capture, Demote, Pause };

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

// The durable byte image of a set of retained checkpoints (one continuation's recovery points): the
// union of their KV pages once, each point's StateImage, and the exact identity and shortlist keys
// that make them findable again. Byte order is the host's; an image binds to the Program
// configuration and the caller's model binding that produced it.
struct CheckpointImage {
    struct Region {
        std::uint64_t offset = 0;
        std::uint64_t length = 0;
    };

    std::vector<std::uint8_t> bytes;
    // The large payload ranges (KV pages, StateImages); everything else is a small header.
    std::vector<Region> regions;
    // One key per point, deepest first.
    std::vector<PrefixShortlistKey> keys;
    // The deepest point's shortlist digest at every frontier 0..tokens.
    std::vector<std::array<std::uint64_t, 2>> prefix_digests;
    std::uint32_t tokens = 0;
};

// A checkpoint image produced front to back, so the context store can write it without the image
// ever being held whole (runtime::ContextStore::Source). Its tables are taken from the cache when it
// is created and its payload is read from the cache as it is consumed: it must be read to its end, or
// dropped, before the Program captures, releases or imports anything (any of those may reuse the
// slabs it reads). A read finding one of its points gone throws std::logic_error.
class CheckpointImageStream {
public:
    virtual ~CheckpointImageStream() = default;
    // As CheckpointImage's fields.
    std::vector<CheckpointImage::Region> regions;
    std::vector<PrefixShortlistKey> keys;
    std::vector<std::array<std::uint64_t, 2>> prefix_digests;
    std::uint32_t tokens = 0;
    // The image's length in bytes, known before any of the payload is read.
    [[nodiscard]] virtual std::uint64_t size() const = 0;
    // The next out.size() bytes of the image.
    virtual void read(std::span<std::uint8_t> out) = 0;
    // Host memory the stream holds while it is read (its staging buffers), not counting the image.
    [[nodiscard]] virtual std::uint64_t buffer_bytes() const = 0;

    // The whole image as a CheckpointImage, from a stream nothing has been read from yet, in
    // `buffer` (its capacity, and the pages behind it, reused).
    [[nodiscard]] CheckpointImage take(std::vector<std::uint8_t> buffer) {
        CheckpointImage image;
        image.bytes = std::move(buffer);
        // Exactly the image, or the buffer handed in: growing a used buffer by resize alone can
        // take twice its size, and the writer's RAM budget counts capacity.
        image.bytes.clear();
        image.bytes.reserve(static_cast<std::size_t>(size()));
        image.bytes.resize(static_cast<std::size_t>(size()));
        read(image.bytes);
        image.regions        = std::move(regions);
        image.keys           = std::move(keys);
        image.prefix_digests = std::move(prefix_digests);
        image.tokens         = tokens;
        return image;
    }
};

struct ImportedCheckpoints {
    // Host-resident restored points, in the order the image lists them (deepest first).
    std::vector<CheckpointHandle> points;
    std::optional<PreparedSessionKey> session;
};

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
    std::size_t host_reserved_bytes      = 0;
    std::size_t host_peak_occupied_bytes = 0;
    std::uint32_t host_state_slots       = 0;
    std::size_t host_kv_bytes            = 0;
    // Host allocator health: free runs now, and allocations that found none (monotonic), split
    // into runs too small although enough bytes were free (geometry) and not enough bytes.
    std::size_t host_free_extents          = 0;
    std::uint64_t host_geometry_failures   = 0;
    std::uint64_t host_shortage_failures   = 0;
    // The pause snapshot reserve (ContextCacheOptions::host_pause_reserve_bytes) and the bytes in it
    // now. `occupied`/`capacity` above cover only the rest, which is what the context cache plans with.
    std::size_t host_pause_reserve_bytes          = 0;
    std::size_t host_pause_reserve_occupied_bytes = 0;
};

class Program {
public:
    ~Program() noexcept;
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&)                 = delete;
    Program& operator=(Program&&)      = delete;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    // Engine::score_tokens' work; `sink` may be non-null only in the Decode phase.
    [[nodiscard]] std::vector<float> causal_score(PreparedPrompt&& prompt,
                                                  std::uint32_t first_target,
                                                  const ScoringOptions& options,
                                                  ScoreRowSink* sink);
    // Installs a direct_kv or softprompt_kv graft's attention K/V and Gated DeltaNet state as an
    // immutable SharedPrefix checkpoint whose identity is the graft's placeholder ids at [0, n).
    // A request that selects the graft carries those ids and binds this checkpoint as an exact
    // source. The checkpoint holds a permanent lease: no release, demotion, reclaim plan or
    // consuming bind can select it. Draft context over the graft (MTP KV, DFlash features) is
    // zero-filled. Requires an idle Program: no request lane and no context or pending transaction.
    [[nodiscard]] CheckpointHandle install_external_checkpoint(const PromptGraft& graft);
    // Prefill cost features for prompt positions [begin, end) of a planned request.
    [[nodiscard]] runtime::PrefillWork prefill_work(const RequestBasePlan& base, std::uint32_t begin,
                                                   std::uint32_t end) const;
    [[nodiscard]] std::optional<SourceCandidate>
    inspect_source(const RequestBasePlan& base, std::optional<CheckpointHandle> checkpoint,
                   bool consume_source                              = false,
                   std::span<const CheckpointHandle> private_points = {},
                   std::span<const CheckpointHandle> retired_points = {}) const;
    // The transfers inspect_source would report for a checkpoint at `frontier` imported from a
    // stored image (import_checkpoints), found from this Program's geometry before the image is
    // read: the State image and every Main (and draft) KV page up to the frontier copied from the
    // Host tier, as one Host run per KV table, which is what the import lays out when the Host tier
    // has the room (a fragmented one splits it into more copies), and the partial tail page's
    // device copy. The Engine prices a hydration's upload with it, so a checkpoint is priced on
    // its own bytes rather than on the whole image's.
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    stored_checkpoint_transfers(std::uint32_t frontier) const;
    [[nodiscard]] PrefixShortlistKey checkpoint_key(CheckpointHandle, std::uint32_t frontier) const;
    [[nodiscard]] runtime::ContextResourceUsage
        checkpoint_footprint(std::span<const CheckpointHandle>) const;
    [[nodiscard]] CheckpointSummary checkpoint_summary(CheckpointHandle checkpoint) const;
    [[nodiscard]] CheckpointMetadata checkpoint_metadata(CheckpointHandle checkpoint) const;
    [[nodiscard]] bool checkpoint_matches(CheckpointHandle checkpoint,
                                          const RequestBasePlan& base) const;
    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(CheckpointHandle retained,
                                                             const RequestBasePlan& base,
                                                             std::uint32_t target) const;
    [[nodiscard]] std::uint64_t
    checkpoint_recovery_loss(std::span<const CheckpointHandle> removed,
                             std::span<const CheckpointHandle> surviving) const;
    [[nodiscard]] PreparedRecoveryLoss
    prepare_checkpoint_recovery_loss(std::span<const CheckpointHandle> retained) const;
    [[nodiscard]] bool valid_checkpoint(CheckpointHandle checkpoint) const noexcept;
    [[nodiscard]] bool release_checkpoint(CheckpointHandle checkpoint) noexcept;
    [[nodiscard]] bool revoke_snapshot(ResumeState& paused) noexcept;
    [[nodiscard]] runtime::ContextResourceUsage snapshot_resources(const ResumeState& paused) const;
    // Exact Host bytes freed by deleting this fixed set, with physical sharing counted once.
    [[nodiscard]] std::size_t
    host_bytes_released(std::span<const CheckpointHandle> checkpoints) const;
    // Host bytes of the whole state images releasing these checkpoints frees. Each such image
    // leaves a run that fits any other, which scattered KV bytes do not.
    [[nodiscard]] std::size_t
    host_state_bytes_released(std::span<const CheckpointHandle> checkpoints) const;
    // The Host allocator's free runs as they would stand after deleting this fixed set (#406).
    // Freed bytes only add up to a run when they sit next to each other or next to free ones.
    [[nodiscard]] runtime::HostFreeRuns
    host_free_runs_after_release(std::span<const CheckpointHandle> checkpoints) const;
    [[nodiscard]] std::optional<std::size_t> pause_host_bytes(SequenceHandle sequence) const;
    // Bytes of state image a pause could not place in one contiguous Host run right now; 0 when it
    // is already on the Host or a run exists.
    [[nodiscard]] std::size_t pause_state_image_unplaced(SequenceHandle sequence) const;
    // Whether a pause of `sequence` would save its snapshot to the Host as things stand, without
    // evicting or releasing anything: its bytes fit the free Host bytes (the pause snapshot reserve
    // included) and its state image has a run. Exact for mixed KV strides: the placement the pause
    // makes is replayed on a copy of the arena's free runs.
    [[nodiscard]] bool pause_snapshot_fits(SequenceHandle sequence) const;
    [[nodiscard]] std::size_t
    release_redundant_host(std::span<const CheckpointHandle> excluded,
                           std::optional<SequenceHandle> pending_backup = std::nullopt);
    // Reservations stay owned by their lane through commit. Failure leaves prior permits intact.
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    [[nodiscard]] bool reclaim_capture_reservation(runtime::ContextResourceUsage shortage);
    void release_units(std::span<const SequenceHandle> sequences) noexcept;
    // Whether this fresh prompt's whole KV need can ever fit beside the pages the resident
    // requests hold now (cached checkpoints are reclaimable and not counted). A prompt that
    // cannot would fill the pool, be paused, and recompute its history.
    [[nodiscard]] bool prompt_fits_beside_residents(const RequestBasePlan& base,
                                                    const SourceCandidate& source) const;
    [[nodiscard]] BindingReservation
    start_binding(const RequestBasePlan& base, runtime::LaneId lane, const SourceCandidate& source,
                  ResumeState* resume           = nullptr,
                  ExecutionUnitKind resume_kind = ExecutionUnitKind::Decode,
                  std::uint32_t resume_tokens   = 1);
    [[nodiscard]] bool start_capture(SequenceHandle sequence);
    [[nodiscard]] bool capture_is_input(SequenceHandle sequence) const;
    [[nodiscard]] std::optional<CapturePreparation> prepare_capture(SequenceHandle sequence);
    // Adds a SharedPrefix capture to `sequence`, whose prompt (`base`) is still being prefilled, at
    // the last KV page boundary within the prompt's first `common` tokens: requests that part from
    // it a few tokens apart mostly share one checkpoint, and publishing it copies no tail page.
    // Returns the frontier, or nullopt when prefill has passed it or cannot stop there.
    [[nodiscard]] std::optional<std::uint32_t>
    add_shared_capture(RequestBasePlan& base, SequenceHandle sequence, std::uint32_t common);
    void skip_capture(SequenceHandle sequence);
    // Finite physical actions, each including every optional holder needed for its release.
    [[nodiscard]] ContextReclaimPlan plan_reclaim(std::span<const CheckpointHandle> allowed,
                                                  std::span<const CheckpointHandle> excluded,
                                                  runtime::ContextResourceUsage shortage) const;
    [[nodiscard]] std::vector<ContextRelease>
    plan_releases(std::span<const CheckpointHandle> allowed,
                  std::span<const CheckpointHandle> excluded,
                  runtime::ContextResourceUsage shortage) const;
    [[nodiscard]] bool start_demote(const ContextDemotion& plan);
    // Starts copying one Device-only checkpoint state image to a free Host slot while keeping its
    // Device copy (no eviction anywhere), as a context transaction the caller polls like a
    // demotion. For an idle engine: a later demotion of that image is then a free drop instead
    // of a copy on the next request's critical path. False when nothing qualifies, a context
    // transaction is in flight, or the Host tier has no free slot.
    [[nodiscard]] bool start_state_writeback();
    // `require_snapshot` makes the pause all-or-nothing for a caller that only serves the queue: it is
    // refused, with nothing changed, where the progress could not be saved (a replaying lane, a
    // chunk part-way through a Vision item, a snapshot whose Host copy does not fit, or a
    // masked-draft Normalize unit with no Device pages). A backup that still fails after those
    // checks passed is a broken invariant: the pause completes without a snapshot (the request
    // replays, output stays correct) and the Engine counts and logs it.
    [[nodiscard]] bool start_pause(SequenceHandle sequence, bool save_snapshot,
                                   runtime::ExecutionTiming* timing = nullptr,
                                   bool require_snapshot = false);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool has_context_transaction() const noexcept;
    // Model suspend, for a Program over a Model materialized suspendable. The Program must be idle:
    // no admitted sequence and no context transaction. Suspend copies the live part of every
    // rank's persistent state into `snapshot` and releases the device memory behind persistent
    // state and workspace; resume maps fresh memory at the same addresses and copies the state
    // back, emptying the snapshot. Captured CUDA Graphs stay valid throughout. A failed resume
    // leaves the memory released and the snapshot intact, so it may be retried.
    [[nodiscard]] bool device_state_suspendable() const noexcept;
    [[nodiscard]] std::uint64_t device_state_backing_bytes() const noexcept;
    // Every rank's persistent state: the largest snapshot a suspend can take.
    [[nodiscard]] std::uint64_t persistent_capacity_bytes() const noexcept;
    DeviceSnapshot::Stats suspend_device_state(DeviceSnapshot& snapshot);
    DeviceSnapshot::Stats resume_device_state(DeviceSnapshot& snapshot);
    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept;
    // Turns on the lossy prefill path for a freshly bound request whose plan has lossy() set, before
    // its first prefill step (docs/maintainer/lossy-long-prefill.md). Its next steps then prefill
    // exactly up to M = max(lossy()->exact_end, reuse frontier), scout [M, end), select and
    // compact, and prefill the kept tokens; PrefillProgress reports scouted_tokens and, once,
    // compacted_prompt_tokens. Scout steps are reserved as Prefill units, honour max_tokens and are
    // never layer-sliced. While the scout runs the lane cannot be paused (start_pause returns
    // false) or captured; abort is always allowed. Returns false, with nothing changed, for a
    // request it cannot take: no scout scratch (lossy prefill off, MoE or split model), a plan
    // without lossy(), a multimodal request, one already advanced or already on the path, or M at
    // the prompt end. A request paused in Exact keeps the path: its saved control carries the phase
    // and M, so its restore goes on to M and scouts without another call.
    // The Program runs one scout at a time: a request that reaches M while another lane scouts
    // declines (LossyOutcome::declined) and prefills normally. The trigger's other conditions --
    // the threshold, and a reuse source that is none or a SharedPrefix checkpoint, never a private
    // conversation record -- are the Engine's to check before calling this.
    [[nodiscard]] bool enable_lossy(SequenceHandle sequence);
    // Ends a running lossy scout part-way: the lane is restored to M exactly as the scout found
    // it (end_scout) and the request goes on as an ordinary prefill of all of U, with no
    // selection. It can then be paused. The Engine calls this where it must pause a scouting lane
    // under memory pressure (start_pause refuses while the scout runs). False, with nothing
    // changed, when the lane is not scouting.
    [[nodiscard]] bool abort_lossy_scout(SequenceHandle sequence);
    // What a scout costs as a share of an ordinary prefill of the same tokens: the layers below
    // the filter layer and the filter layer itself out of all of them. 0 without lossy prefill.
    // The Engine's backlog prediction uses it.
    [[nodiscard]] double lossy_scout_share() const noexcept;
    // A resumed binding retains its complete recovery capacity until committed new progress.
    [[nodiscard]] bool recovery_pending(SequenceHandle sequence) const noexcept;
    // Overlay Vision residency; every call is a no-op for a resident or text-only Program.
    // The optional Vision requirement of a licensed Prefill unit: when its next chunk consumes a
    // media item that is not encoded yet, opens a window on free Main KV pages and starts the
    // encode on the Vision stream, so it overlaps other lanes' units. A shortage names the Main KV
    // pages reclaiming cached content would have to free; a refusal without one leaves the item to
    // the unit's own synchronous window.
    [[nodiscard]] runtime::ResourceReservation reserve_vision_window(SequenceHandle sequence);
    // True while the sequence's submitted item is still encoding: it must not run a prefill unit.
    [[nodiscard]] bool vision_pending(SequenceHandle sequence) const noexcept;
    // Returns the pages of every window whose encode has finished. Returns whether one closed.
    bool poll_vision();
    // Waits for an open window's encode and returns its pages; the embeddings stay with the
    // sequence. Called before any shortage is answered by eviction or preemption.
    bool drain_vision_window();
    // Runs one prefill step. `max_tokens` (0: none) caps the step below the planned chunk, in the
    // caller's choice of multiple of 128; a step that has to cover a media item ignores it.
    // The unit's reservation was made for the whole chunk, so a shorter step simply leaves part of
    // it unused, as a step cut at a capture frontier does.
    // `layer_slices` (0 or 1: none) runs a full chunk as that many slices of consecutive layers, and
    // a shorter step as proportionally fewer (runtime::prefill_step_slices), one per call: every call but the last returns `partial` with nothing processed, and the
    // caller may run other lanes' units before the next. The slice count is fixed by the call that
    // starts the chunk. A lane mid-chunk must be advanced again before it can be paused or captured
    // (the Program refuses both until the chunk completes); aborting it is always allowed. Only
    // text-only chunks without a DFlash tap on a single device are sliced; any other runs whole.
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing = nullptr,
                                                  runtime::TokenMaskProvider* masks = nullptr,
                                                  std::uint32_t max_tokens = 0,
                                                  std::uint32_t layer_slices = 0);
    // How many prompt tokens the sequence's next prefill step would run at most if it joined a
    // batched step (advance_prefill_batch); 0 when it cannot: its step is not a whole-remaining-
    // prompt text step that fits one prefill chunk, or it needs a solo-only feature (Vision, lossy
    // prefill, a pending MTP bridge, logprobs, LoRA, a control vector, a DFlash backend, a split
    // model, a chunk begun in layer slices). Grammar-constrained requests are the caller's to keep
    // out: the batched step samples without masks.
    [[nodiscard]] std::uint32_t batchable_prefill_tokens(SequenceHandle sequence) const noexcept;
    // One prefill step for each of several sequences (each holding its Prefill unit, each
    // batchable, their batchable tokens together within one prefill chunk), run as one pass over
    // the layers: each layer's projections and FFN once over all their tokens, its attention and
    // GDN recurrence per sequence (TextContext::prefill_batch). Each member runs what its solo step would, up to its next
    // capture or rewrite frontier or its prompt's end. The first token of a member that finishes
    // is sampled from the same logits a solo step computes, to rounding: the batch's total width
    // picks the projection and FFN kernels' routes, so results match a solo step's to rounding,
    // not bit for bit.
    [[nodiscard]] PrefillBatchProgress
    advance_prefill_batch(std::span<const SequenceHandle> sequences,
                          runtime::ExecutionTiming* failed_timing = nullptr);
    // Batched prefill sets this: a prompt's last prefill call runs through its pending capture's
    // frontier and writes the checkpoint on the way, rather than ending there and running the few
    // tokens after it as a step of their own (see merge_capture_split in capture.cpp). Batched
    // output already matches solo prefill to rounding rather than bit for bit, which is the one
    // thing merging gives up, and the short extra steps cost a batch more than they save.
    void set_merge_capture_splits(bool on) noexcept;
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle sequence,
                                                runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing = nullptr,
                                      runtime::TokenMaskProvider* masks       = nullptr);
    // Forced control contributes to counts once. Replay does not call this operation.
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] CommitResult
    commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
           runtime::CommitObservation observation  = runtime::CommitObservation::AllRows,
           runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept;
    // Writes the checkpoints' byte image. Device-only contents are copied through the caller's
    // memory, never by pinning more Host context. Requires no open context transaction. An image
    // holds either one conversation's private points or exactly one SharedPrefix point with no
    // session; import rebuilds the points with the roles they were exported with. `buffer`, when
    // given, is reused for the image's bytes (an earlier image's, so its pages are already
    // mapped and the copy does not fault them in).
    [[nodiscard]] CheckpointImage
    export_checkpoints(std::span<const CheckpointHandle> points,
                       const std::optional<PreparedSessionKey>& session,
                       std::string_view binding, std::vector<std::uint8_t> buffer = {}) const;
    // The size of the image export_checkpoints would write for the same arguments, found without
    // copying any page or state (only the image's header is built), so a caller can refuse an image
    // too large for its memory before any of it exists. Same requirements and errors as the export.
    [[nodiscard]] std::uint64_t checkpoint_image_bytes(std::span<const CheckpointHandle> points,
                                                       const std::optional<PreparedSessionKey>& session,
                                                       std::string_view binding) const;
    // Host bytes importing `image` needs. Throws std::invalid_argument when the image was not
    // produced for this Program configuration and binding, or is damaged.
    [[nodiscard]] std::size_t checkpoint_image_host_bytes(std::span<const std::uint8_t> image,
                                                          std::string_view binding) const;
    // Builds Host-resident checkpoints from `image`. nullopt, with nothing changed, when the Host
    // tier or the descriptor pools cannot hold it now; throws as checkpoint_image_host_bytes does.
    [[nodiscard]] std::optional<ImportedCheckpoints>
    import_checkpoints(std::span<const std::uint8_t> image, std::string_view binding);
private:
    explicit Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept;
    std::unique_ptr<detail::ProgramImpl> impl_;
    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&);
};

[[nodiscard]] SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                    const EngineOptions&);
// Overlay Vision residency: sizes one encode window for these options, checks that the evictable
// weight tail can fund it, and captures the tail's pinned mirror. Returns the window bytes, or zero
// for any other residency. Call once, after load and before the sequence planner.
[[nodiscard]] std::size_t prepare_vision_overlay(const execution::Parameters& parameters,
                                                 DeviceContext& device,
                                                 const EngineOptions& options);
[[nodiscard]] std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                      DeviceContext&, const StartupObserver&);
} // namespace ninfer::models::qwen3_5
