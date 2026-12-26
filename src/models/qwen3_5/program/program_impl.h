#pragma once
#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/chunked_reservation.h"
#include "core/gdn_replay_records.h"
#include "core/device_snapshot.h"
#include "core/host_arena_model.h"
#include "core/host_kv_arena.h"
#include "core/vmm_region.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/sampling.h"
#include "core/decode_graph.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "runtime/contract/host_placement.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include "models/qwen3_5/program/context_rows.h"
#include "models/qwen3_5/program/lossy/gap_map.h"
#include "models/qwen3_5/program/lossy/lossy_flow.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/speculative/draft_window_policy.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "core/host_kv_store.h"
#include "core/kv_address_space.h"
#include "models/qwen3_5/program/storage/state_store.h"
#include "models/qwen3_5/program/prefix_identity.h"
#include "core/host_context_arena.h"
#include "models/qwen3_5/execution/numeric_tripwire.h"
#include "models/qwen3_5/execution/numeric_tripwire_report.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer {
class ScoreRowSink;
} // namespace ninfer

namespace ninfer::models::qwen3_5::execution {
struct PrefillContext;
} // namespace ninfer::models::qwen3_5::execution

namespace ninfer::models::qwen3_5::detail {
using execution::dimension;
using PreparedPromptData = qwen3_5::PreparedPromptData;

struct PreparedCaptureBacking {
    PrefixShortlistDigests digests;
    std::vector<TokenId> ledger;
    qwen3_5::detail::ResidentPrefixIdentity prefix_identity;
};

struct CaptureGroup {
    std::shared_ptr<const PreparedCaptureBacking> identity;
    PrefixShortlistKey key;
    std::uint32_t frontier = 0;
    std::vector<runtime::CheckpointRole> roles;
};

enum class MtpBridgeMode : std::uint8_t {
    None,
    BeforeSuffix,
    AfterExactHit,
};

struct RequestBasePlanImpl {
    std::shared_ptr<const PreparedPromptData> prompt;
    runtime::RequestPlanSummary summary;
    qwen3_5::PreparedContextCache context_cache;
    ops::SamplingConfig sampling;
    // Return the first generated token's log-probabilities, with this many alternatives.
    std::optional<std::uint32_t> logprobs_top_k;
    std::shared_ptr<const VisionControlPlan> vision_control_plan;
    std::vector<CaptureGroup> capture_groups;
    std::shared_ptr<const PreparedCaptureBacking> capture_backing;
    PrefixShortlistDigests prefix_digests;
    std::uint32_t prefix_identity_tag = 0;
    bool allow_prefix_reuse           = false;
    // The lossy lineage planning rewrote the prompt with (empty: the prompt is the client's), and
    // whether the request may take the lossy path (see LossyPlan).
    GapMapSet gap_maps;
    std::optional<LossyPlan> lossy;
    // The prepared n-gram copy index, moved out of the prompt at planning and into the request's
    // control by its one fresh binding; a resumed binding carries the control's own. Only the
    // Engine worker touches it after planning.
    mutable std::unique_ptr<NgramRequestIndex> ngram_index;

    [[nodiscard]] bool accepts_capture(std::uint32_t frontier) const noexcept;
    [[nodiscard]] CaptureGroup capture_group(std::uint32_t frontier) const;
};
enum class PendingKind : std::uint8_t { None, Begin, Ordinary, Speculative };

struct PendingCandidate {
    PendingKind kind            = PendingKind::None;
    std::uint32_t base_E        = 0;
    std::uint32_t base_S        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t produced      = 0;
    // Speculative only: the round family's verify_drafts. Every row of a round shares it, and the
    // round's egress and ReplaySSM records are laid out at verify_drafts + 1 columns per row.
    std::uint32_t verify_drafts = 0;
};
enum class Lifecycle : std::uint8_t {
    Empty,
    Binding,
    Prefilling,
    Replaying,
    Active,
    Pending,
    Finishable,
    Pausing
};

struct UnitDemand {
    ExecutionUnitKind kind         = ExecutionUnitKind::Decode;
    std::uint32_t tokens           = 0;
    std::uint32_t main_frontier    = 0;
    std::uint32_t backend_frontier = 0;
};

struct RecoveryPermit {
    // The active KV addresses hold the physical reservation through this coverage.
    // These frontiers distinguish reconstructed work from committed new progress.
    UnitDemand coverage;
    std::uint32_t frontier    = 0;
    std::size_t ledger_tokens = 0;
};

struct SequenceKVBundle {
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
};

// One mutable KV directory shared by the internal recovery points of a private history.
// Independent public/branch views own a different history and share only physical prefix pages.
struct KVHistory {
    ProgramImpl* owner = nullptr;
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
    ~KVHistory();
};

struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    DecodeGraphDefinition definition;
};

struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
};

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
    DecodeGraphProfile& select(std::uint32_t batch_size, std::uint32_t frontier);
    DecodeGraphExecutable& install(DecodeGraphProfile& profile);
};

// A speculative round family (see SpeculativeRoundShape) and its captured Forward/Finish graphs,
// which are empty without CUDA Graphs. With LoRA adapters loaded, lora_forward holds the Forward
// graphs of rounds with an adapted row (ExecutionCore::lora_round), at the same profiles; Finish
// runs no target layer, so both Forward variants pair with the one Finish family.
struct SpeculativeRoundFamily {
    SpeculativeRoundShape shape;
    DecodeGraphFamily forward;
    DecodeGraphFamily finish;
    DecodeGraphFamily lora_forward;
};

// ReplaySSM records viewed densely at a family narrower than the widest, with the fold that reads
// them. The view aliases the native records; only one round is pending at a time.
struct NarrowReplayView {
    GdnReplayRecords records;
    ops::GdnReplayFoldPlan fold;
};

// A Forward stage publishes these IDs before target execution finishes. Program owns the
// pinned storage and external event together; both outlive the graphs that reference them.
struct DFlashDraftHandoff {
    PinnedHostBuffer ids;
    CudaCompletionEvent ready;

    DFlashDraftHandoff(const DeviceContext& device, std::size_t count)
        : ids(count * sizeof(TokenId)), ready(device) {}

    [[nodiscard]] std::span<TokenId> tokens() const noexcept {
        return {static_cast<TokenId*>(ids.data()), ids.size() / sizeof(TokenId)};
    }
};

struct SequenceState {
    std::shared_ptr<KVHistory> kv;
    ActiveStateBinding state;
    Tensor tail_hidden;
    std::uint32_t lane = 0;

    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    qwen3_5::detail::ResidentPrefixIdentity prefix_identity;
    qwen3_5::detail::PrefixShortlistDigests prefix_digests;
    std::int32_t rope_delta               = 0;
    std::uint32_t text_kv_valid           = 0;
    std::uint32_t mtp_kv_valid            = 0;
    std::uint32_t dflash_context_frontier = 0;
    std::array<TokenId, qwen3_5::kMtpDecodeMaximumDrafts> mtp_drafts{};
    std::uint32_t mtp_draft_count = 0;
    bool tail_hidden_valid        = false;
    bool endpoint_valid           = false;
    // The lossy lineage of the ledger (lineage order): the maps from the original prompts to it.
    // Every checkpoint taken from the sequence past a map's begin carries that map.
    GapMapSet gap_maps;
    // The LoRA adapter slot every target pass of this sequence runs with (PreparedPromptData::
    // lora), -1 for the base model. Fixed for the sequence's life: its identity tag carries it.
    std::int32_t lora = -1;
    // The control vector every target pass of this sequence runs with (PreparedPromptData::
    // steering), -1 for none. Fixed for the sequence's life: its identity tag carries it.
    std::int32_t steering = -1;
};

struct CaptureReservation {
    ProgramImpl* owner = nullptr;
    std::vector<std::pair<CheckpointHandle, runtime::CheckpointRole>> points;
    StateImageHandle state;
    std::optional<HostContextAllocation> host;
    std::optional<DeviceKVPageReservation> main_tail;
    std::optional<DeviceKVPageReservation> backend_tail;
    std::uint32_t frontier = 0;
    ~CaptureReservation();
};

struct RequestControl {
    Lifecycle lifecycle = Lifecycle::Empty;
    PendingCandidate pending;
    ops::SamplingConfig sampling_host;
    GenerationTimings timings;
    SpeculativeStats speculative_stats;
    std::shared_ptr<const RequestBasePlanImpl> base;
    std::optional<UnitDemand> permit;
    std::optional<RecoveryPermit> recovery;
    std::unique_ptr<CaptureReservation> capture_reservation;
    std::uint32_t replay_target = 0;
    std::uint32_t replay_cursor = 0;
    Lifecycle resume_lifecycle  = Lifecycle::Empty;
    bool publish_continuation   = true;
    std::vector<CaptureGroup> capture_groups;
    std::size_t next_capture = 0;
    bool capture_pending     = false;
    // The pending capture's image was written by the prefill call that ran past its frontier
    // (ProgramImpl::merge_capture_split): capture_reservation's state holds it, and the lane's
    // own state moved on to the call's end.
    bool capture_prefilled = false;
    // This request's n-gram copy index (null unless the Frontend builds them). It lives with the
    // control, which a pause moves into the ResumeState together with the ledger it indexes.
    std::unique_ptr<NgramRequestIndex> ngram;
    // How much longer a match this request's next copy needs after missed copies.
    NgramCopyBackoff ngram_backoff;
    // How much more two-lane copy-round widening by its partner this request can absorb.
    NgramPartnerBalance ngram_partner;
    // Recent per-draft acceptance of this request's neural rounds, which the adaptive draft window
    // reads. Copy rounds are not counted: a copy's acceptance says nothing about the draft model.
    DraftAcceptanceEstimate draft_acceptance;

    struct Prefill {
        PreparedPromptData prompt;
        std::optional<VisionPrefillPlan> vision_plan;
        std::unique_ptr<execution::VisionPrefillSession> vision;
        std::uint32_t base               = 0;
        std::uint32_t cursor             = 0;
        std::uint32_t prompt_tokens      = 0;
        std::uint32_t initial_mtp_extent = 0;
        double elapsed_seconds           = 0.0;
        double retired_vision_seconds    = 0.0;
        bool prepare_mtp                 = false;
        // Whether every prompt position from base on is index + rope_delta, so text prefill derives
        // RoPE from the KV slot. False for a compacted lossy prompt (gapped original positions),
        // whose chunks pass the stored positions instead.
        bool regular_text_positions      = true;
        PrefixReusePath reuse            = PrefixReusePath::Root;
        MtpBridgeMode mtp_bridge         = MtpBridgeMode::None;
        // A chunk run in slices (execution::PrefillSliceState): where it stands, and how many
        // tokens it covers, so a call that resumes it finishes the same chunk.
        execution::PrefillSliceState slice;
        std::uint32_t slice_tokens = 0;
    // Whether the stall cap narrowed this chunk when its first slice was planned; reported by the last.
    bool slice_cap_applied = false;
    };

    std::optional<Prefill> prefill;
    std::optional<Prefill> replay;

    // A request on the lossy prefill path (enable_lossy): its phase (lossy_flow.h) and M.
    struct Lossy {
        LossyPhase phase                     = LossyPhase::Exact;
        std::uint32_t exact_end              = 0;
        double scout_seconds                 = 0.0;
    };
    std::optional<Lossy> lossy;
};

struct CheckpointState {
    std::shared_ptr<KVHistory> kv;
    runtime::CheckpointRole role = runtime::CheckpointRole::Continuation;
    StateImageHandle state;
    std::shared_ptr<const PreparedCaptureBacking> identity;
    PrefixShortlistKey key;
    std::uint32_t frontier         = 0;
    std::uint32_t backend_frontier = 0;
    std::int32_t rope_delta        = 0;
    bool tail_hidden_valid         = false;
    // The lossy lineage of the identity: the maps whose kept tokens it holds (begin < frontier).
    GapMapSet gap_maps;
};

struct CheckpointSlot {
    std::optional<CheckpointState> value;
    std::uint64_t generation = 1;
    std::uint32_t pins       = 0;
    bool reserved            = false;
    // Installed external context (a direct graft). Its permanent lease is one of `pins`.
    bool external = false;
};

struct ResumeStateImpl {
    ProgramImpl* owner = nullptr;
    std::optional<CheckpointHandle> snapshot;
    SequenceState sequence;
    RequestControl control;
    std::uint32_t frontier = 0;
    ~ResumeStateImpl();
};

class ProgramImpl {
public:
    ProgramImpl(const execution::Parameters&, const SequencePlanImpl&, DeviceContext&,
                const StartupObserver&);
    ~ProgramImpl() noexcept;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPromptData&&,
                                               const runtime::ResolvedExecutionOptions&);
    [[nodiscard]] CheckpointHandle install_external_checkpoint(const PromptGraft&);
    [[nodiscard]] std::uint32_t prefix_identity_tag() const noexcept;
    // The tag of a request that runs LoRA slot `lora` (-1: the base tag above). An adapter changes
    // every activation, so its requests share cached context only with requests of the same
    // adapter: the base tag mixed with the adapter's content digest, never equal to the base tag.
    [[nodiscard]] std::uint32_t prefix_identity_tag(std::int32_t lora) const;
    // The tag of a request that runs control vector `steering` on top of `tag` (-1: `tag` itself).
    // A vector changes every activation after its first steered layer, so its requests share
    // cached context only with requests of the same vector: the tag mixed with the vector's
    // content digest, never equal to `tag`.
    [[nodiscard]] std::uint32_t steered_identity_tag(std::uint32_t tag, std::int32_t steering) const;
    // The control-vector selection of one sequence's prefill call (ExecutionCore::steering).
    [[nodiscard]] Tensor steering_rows(const SequenceState& sequence) const;
    [[nodiscard]] std::vector<float> causal_score(PreparedPromptData&&, std::uint32_t first_target,
                                                  const ScoringOptions& options,
                                                  ScoreRowSink* sink);
    // Prefill cost features for prompt positions [begin, end) of a planned request.
    [[nodiscard]] runtime::PrefillWork prefill_work(const RequestBasePlan&, std::uint32_t begin,
                                                   std::uint32_t end) const;
    [[nodiscard]] std::optional<SourceCandidate>
    inspect_source(const RequestBasePlan&, std::optional<CheckpointHandle>, bool = false,
                   std::span<const CheckpointHandle> = {},
                   std::span<const CheckpointHandle> = {}) const;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    stored_checkpoint_transfers(std::uint32_t frontier) const;
    [[nodiscard]] PrefixShortlistKey checkpoint_key(CheckpointHandle, std::uint32_t frontier) const;
    [[nodiscard]] runtime::ContextResourceUsage
        checkpoint_footprint(std::span<const CheckpointHandle>) const;
    [[nodiscard]] CheckpointSummary checkpoint_summary(CheckpointHandle) const;
    [[nodiscard]] CheckpointMetadata checkpoint_metadata(CheckpointHandle) const;
    [[nodiscard]] bool checkpoint_matches(CheckpointHandle, const RequestBasePlan&) const;
    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(CheckpointHandle,
                                                             const RequestBasePlan&,
                                                             std::uint32_t target) const;
    [[nodiscard]] std::uint64_t checkpoint_recovery_loss(std::span<const CheckpointHandle>,
                                                         std::span<const CheckpointHandle>) const;
    [[nodiscard]] PreparedRecoveryLoss
    prepare_checkpoint_recovery_loss(std::span<const CheckpointHandle> retained) const;
    [[nodiscard]] bool can_release_checkpoint(CheckpointHandle) const noexcept;
    [[nodiscard]] std::optional<runtime::ContextResourceUsage>
        checkpoint_release_resources(std::span<const CheckpointHandle>,
                                     runtime::ContextResourceUsage) const;
    [[nodiscard]] bool release_checkpoint(CheckpointHandle) noexcept;
    void refresh_history_requirements(const std::shared_ptr<KVHistory>&, bool trim_unused = false);
    [[nodiscard]] bool revoke_snapshot(ResumeState&) noexcept;
    [[nodiscard]] runtime::ContextResourceUsage snapshot_resources(const ResumeState& paused) const;
    // Exact Host bytes freed by deleting this fixed set, with physical sharing counted once; with
    // state_images_only, only those of the whole Host state images it frees.
    // The Host replicas a release frees, by identity, for the allocator simulation.
    struct HostReleaseSet {
        std::vector<StateImageHandle> states;
        std::vector<LogicalKVPageHandle> main, backend;
    };
    [[nodiscard]] std::size_t host_bytes_released(std::span<const CheckpointHandle> checkpoints,
                                                  bool state_images_only         = false,
                                                  HostReleaseSet* released_set = nullptr) const;
    // The Host arena's free runs after releasing these checkpoints (#406).
    [[nodiscard]] runtime::HostFreeRuns
    host_free_runs_after_release(std::span<const CheckpointHandle> checkpoints) const;
    // Host bytes a pause snapshot places; with `need`, also what it places in each allocation.
    [[nodiscard]] std::optional<std::size_t> pause_host_bytes(SequenceHandle sequence,
                                                              PauseHostNeed* need = nullptr) const;
    [[nodiscard]] std::size_t pause_state_image_unplaced(SequenceHandle sequence) const;
    [[nodiscard]] bool pause_snapshot_fits(SequenceHandle sequence) const;
    // Whether a snapshot pause of `lane` could reserve its masked-draft Normalize unit (the draft
    // context appended up to the frontier before the snapshot), counting what the pause releases
    // first. True when the lane has nothing to normalize.
    [[nodiscard]] bool pause_normalization_fits(std::uint32_t lane) const;
    // General-budget Host bytes that allocations of whole `unit`s could take now.
    [[nodiscard]] std::size_t host_placeable_bytes(std::size_t unit) const noexcept;
    [[nodiscard]] std::size_t
    release_redundant_host(std::span<const CheckpointHandle> excluded,
                           std::optional<SequenceHandle> pending_backup = std::nullopt);
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>);
    [[nodiscard]] bool reclaim_capture_reservation(runtime::ContextResourceUsage shortage);
    void release_units(std::span<const SequenceHandle>) noexcept;
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan&, runtime::LaneId,
                                                   const SourceCandidate&, ResumeState*,
                                                   ExecutionUnitKind, std::uint32_t);
    [[nodiscard]] bool prompt_fits_beside_residents(const RequestBasePlan&,
                                                    const SourceCandidate&) const;
    [[nodiscard]] bool start_capture(SequenceHandle);
    [[nodiscard]] bool capture_is_input(SequenceHandle) const;
    [[nodiscard]] std::optional<CapturePreparation> prepare_capture(SequenceHandle);
    void skip_capture(SequenceHandle);
    [[nodiscard]] ContextReclaimPlan plan_reclaim(std::span<const CheckpointHandle>,
                                                  std::span<const CheckpointHandle>,
                                                  runtime::ContextResourceUsage) const;
    [[nodiscard]] std::vector<ContextRelease> plan_releases(std::span<const CheckpointHandle>,
                                                            std::span<const CheckpointHandle>,
                                                            runtime::ContextResourceUsage) const;
    [[nodiscard]] bool start_demote(const ContextDemotion&);
    [[nodiscard]] bool start_state_writeback();
    // Frees one Device state slot held by an unpinned checkpoint whose image also has a current
    // Host copy (what a demotion of it would do, minus the copy). False when none qualifies.
    [[nodiscard]] bool drop_redundant_device_state() noexcept;
    [[nodiscard]] bool start_pause(SequenceHandle, bool save_snapshot, runtime::ExecutionTiming*,
                                   bool require_snapshot = false);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView);

    [[nodiscard]] bool has_context_transaction() const noexcept {
        return context_transaction_.has_value();
    }
    // False for a model without Linear Attention layers (Muse Glimmer): it has no recurrent state,
    // so a verify or scoring forward records nothing and an accepted prefix folds nothing.
    [[nodiscard]] bool has_linear_attention() const noexcept {
        return parameters.model.config().text.linear_attention_layers != 0;
    }

    // Model suspend (see Program::suspend_device_state).
    [[nodiscard]] std::uint64_t device_state_backing_bytes() const noexcept;
    [[nodiscard]] std::uint64_t persistent_capacity_bytes() const noexcept;
    DeviceSnapshot::Stats suspend_device_state(DeviceSnapshot& snapshot);
    DeviceSnapshot::Stats resume_device_state(DeviceSnapshot& snapshot);
    [[nodiscard]] std::vector<DeviceSnapshot::Range> live_persistent_ranges() const;
    void release_device_state_backing();
    void restore_device_state_backing();

    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept;
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept;
    // Overlay Vision residency (no-ops otherwise); see Program.
    [[nodiscard]] runtime::ResourceReservation reserve_vision_window(SequenceHandle);
    [[nodiscard]] bool vision_pending(SequenceHandle) const noexcept;
    bool poll_vision();
    bool drain_vision_window();
    [[nodiscard]] std::unique_ptr<execution::VisionPrefillSession>
    make_vision_session(const PreparedPromptData& prompt, const VisionPrefillPlan& plan);

    // ---- Lossy-prefill scout (docs/maintainer/lossy-long-prefill.md, "Scout pass") ----
    // Present only when the plan has the scout scratch (lossy prefill on, one device).
    //
    // begin_scout opens a scout over U = [cursor, prompt end) of a Prefilling text lane whose
    // cursor sits at the end of its cached prefix C. When the lane writes the state its main pass
    // reads (no fork pending), the GDN conv and recurrent states of the layers below the filter
    // layer are copied to the scout's saved slot. advance_scout runs the next scout chunk
    // (TextContext::scout_chunk) at most `max_tokens` (0: the prefill chunk) wide: its KV goes to
    // the lane's own pages past the committed frontier (mapped from the free pool; `reserved` is
    // false and nothing runs when the pool is short), its GDN states advance in place, and the
    // lane's cursor, ledger, frontier and fork are left alone. The chunk that ends the prompt
    // scores U (scout_scores). end_scout, after the last chunk or to abort part-way, copies the
    // saved states back, releases the scout's pages and restores the lane's growth reservation,
    // so the lane is exactly as begin_scout found it. A lane cleared while scouting drops the
    // scout. One scout at a time. The lane must not be settled (settle_unit truncates mapped
    // pages) between begin_scout and end_scout.
    struct ScoutStep {
        std::uint32_t processed_tokens = 0;
        bool complete                  = false; // U is scored
        bool reserved                  = true;  // false: too few free KV pages, nothing ran
        runtime::ExecutionTiming timing;
    };
    void begin_scout(SequenceHandle);
    [[nodiscard]] ScoutStep advance_scout(SequenceHandle, std::uint32_t max_tokens = 0);
    // Per-token key mass of U, in prompt order. Only after the scout's last chunk.
    [[nodiscard]] std::vector<float> scout_scores() const;
    void end_scout(SequenceHandle);
    [[nodiscard]] bool scout_active(SequenceHandle) const noexcept;
    // ---- Lossy prefill phases (lossy_flow.h; see Program::enable_lossy) ----
    [[nodiscard]] bool enable_lossy(SequenceHandle);
    [[nodiscard]] bool abort_lossy_scout(SequenceHandle);
    [[nodiscard]] double lossy_scout_share() const noexcept;
    // Whether the lane is a lossy request that may not pause or capture now (lossy_flow.h).
    [[nodiscard]] bool lane_refuses_pause(std::uint32_t lane) const noexcept;
    [[nodiscard]] bool lane_holds_captures(std::uint32_t lane) const noexcept;
    // One Scout step (EnterScout or Scout in lossy_step); the step that scores U also selects,
    // compacts and moves the request to Main.
    [[nodiscard]] PrefillProgress advance_lossy_scout(std::uint32_t lane, runtime::ExecutionTiming*,
                                                      std::uint32_t max_tokens);
    void finish_lossy_scout(std::uint32_t lane, PrefillProgress& progress);
    void install_compacted_prompt(std::uint32_t lane, PreparedPromptData&& compacted,
                                  std::shared_ptr<const GapMap> map);
    // The live maps of the registry, pruning expired ones.
    [[nodiscard]] GapMapSet live_gap_maps();
    // The tail of plan_request shared with a lossy compaction: the prompt's digests, identity and
    // capture groups.
    void finish_request_plan(RequestBasePlanImpl& base, PreparedPromptData&& prompt) const;

    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle, runtime::ExecutionTiming*,
                                                  runtime::TokenMaskProvider*,
                                                  std::uint32_t max_tokens   = 0,
                                                  std::uint32_t layer_slices = 0);
    [[nodiscard]] std::uint32_t batchable_prefill_tokens(SequenceHandle) const noexcept;
    [[nodiscard]] PrefillBatchProgress advance_prefill_batch(std::span<const SequenceHandle>,
                                                             runtime::ExecutionTiming*);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming*);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle>,
                                      std::span<const runtime::RoundBudget>,
                                      runtime::ExecutionTiming*, runtime::TokenMaskProvider*);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle>, std::span<const TokenId>, std::uint32_t,
                         std::span<const std::optional<std::uint32_t>>, runtime::ExecutionTiming*);
    [[nodiscard]] CommitResult commit(PendingBatch&&, std::span<const runtime::CommitDecision>,
                                      runtime::CommitObservation, runtime::ExecutionTiming*);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&&) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept;
    [[nodiscard]] CheckpointImage export_checkpoints(std::span<const CheckpointHandle>,
                                                     const std::optional<PreparedSessionKey>&,
                                                     std::string_view binding,
                                                     std::vector<std::uint8_t> buffer = {}) const;
    // The size of the image export_checkpoints would write, without copying any page or state.
    [[nodiscard]] std::uint64_t checkpoint_image_bytes(std::span<const CheckpointHandle>,
                                                       const std::optional<PreparedSessionKey>&,
                                                       std::string_view binding) const;
    [[nodiscard]] CheckpointImage export_or_size(std::span<const CheckpointHandle>,
                                                 const std::optional<PreparedSessionKey>&, std::string_view binding,
                                                 std::vector<std::uint8_t> buffer, std::uint64_t* size_only) const;
    [[nodiscard]] std::size_t checkpoint_image_host_bytes(std::span<const std::uint8_t>,
                                                          std::string_view binding) const;
    [[nodiscard]] std::optional<ImportedCheckpoints>
    import_checkpoints(std::span<const std::uint8_t>, std::string_view binding);

    const execution::Parameters& parameters;
    DeviceContext& device;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const ContextCacheOptions context_cache;
    const std::uint32_t prefill_chunk;
    // Program::set_merge_capture_splits (batched prefill): merge_capture_split runs whatever
    // NINFER_MERGE_CAPTURE_SPLIT says.
    bool merge_capture_splits = false;
    // See SequencePlanImpl::prefill_tail_floor.
    const std::uint32_t prefill_tail_floor;
    // Spacing of private progress anchors on long prefills (0 off), see plan_request.
    const std::uint32_t progress_anchor_tokens;
    // Anchors are SharedPrefix (survive a cancellation) rather than private LongAnchor.
    const bool progress_anchors_shared;
    // The draft model's own proposal width.
    const std::uint32_t draft_window;
    // The widest round family's verify_drafts; per-round buffers are allocated at it.
    const std::uint32_t max_verify_drafts;
    // N-gram copy drafting: the copy family's window (0 when off) and the tail match a copy needs.
    const std::uint32_t ngram_draft_tokens;
    const std::uint32_t ngram_min_match;
    // The adaptive draft window's narrow neural window (0 when off).
    const std::uint32_t adaptive_draft_tokens;
    // MTP: each batch width's drafts (entry B - 1 for B requests; see SpeculativeOptions::mtp_batch_drafts).
    const std::array<std::uint32_t, kMaximumConcurrency> mtp_batch_window;
    const SpeculativeBackend speculative_backend;
    // EngineOptions::relaxed_drafting is set: verification runs the relaxed acceptance instances,
    // with the tokenizer facts below (found at startup; empty when off).
    const bool relaxed_drafting;
    frontend::RelaxedDraftingTokens relaxed_tokens;
    const KvCacheStorage kv_storage;
    // EngineOptions::kv_layers: the text cache's per-layer storages (empty: kv_storage).
    const std::vector<KvCacheStorage> kv_layers;
    const ProposalHead proposal_head;
    const bool vision_enabled;
    const bool use_cuda_graph;
    const bool causal_scoring;
    const std::size_t kv_payload_bytes;
    const std::size_t graph_allowance_bytes;
    const WorkspacePlan workspace_plan;

    // Overlay Vision residency only: the persistent arena is VMM-backed so free Main KV granules
    // can fund an encode window. Declared before `persistent`, which borrows its mapping.
    std::unique_ptr<EvictableKVPool> kv_arena;
    // Model suspend only (the Model was materialized suspendable): fixed-address memory behind the
    // persistent state and workspace of every rank, which a suspend releases and a resume maps
    // again. Empty otherwise, where the arenas below own plain allocations; declared before them,
    // which only view it.
    struct SuspendableStorage {
        std::optional<VmmRegion> persistent;
        std::vector<VmmRegion> persistent_by_rank; // ranks 1..
        std::optional<VmmRegion> workspace;
        std::vector<VmmRegion> workspace_by_rank; // ranks 1..
        bool enabled = false;
    };
    SuspendableStorage suspendable;
    DeviceArena persistent;
    // Pipeline stages only: the persistent state of each further device -- its layers' KV planes,
    // block-table copy, recurrent state and replay records -- allocated in that device's memory.
    std::vector<DeviceArena> persistent_by_rank;
    DeviceArena workspace_storage;
    // Pipeline stages only: scratch for each further device, in that device's memory. `work`
    // borrows a slice of each and switches between them as the layer loop walks stages, so every
    // workspace call site keeps using one arena object.
    std::vector<DeviceArena> workspace_storage_by_rank;
    WorkspaceArena work;
    // Overlay Vision residency only: the one-window broker and the per-session pinned result
    // slots. Declared before `requests`, whose Vision sessions reference them.
    std::optional<execution::VisionResidencyBroker> vision_broker;
    std::optional<execution::PinnedResultPool> vision_results;
    // Every rank's compute and transfer stream, rank 0 first. Objects whose memory spans ranks (KV
    // planes and block tables, StateImage shards) issue each rank's copy on that rank's stream.
    RankStreams compute_streams;
    RankStreams transfer_streams;
    std::unique_ptr<qwen3_5::DecoderState> decoder;
    std::unique_ptr<HostContextArena> host_context_arena;
    std::unique_ptr<HostKVArena> host_kv_arena;
    std::unique_ptr<LogicalKVPageStore> text_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> text_kv_addresses;
    std::unique_ptr<LogicalKVPageStore> backend_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> backend_kv_addresses;
    std::unique_ptr<HostKVExtentStore> host_kv_extents;
    std::size_t text_host_kv_page_stride    = 0;
    std::size_t backend_host_kv_page_stride = 0;
    std::unique_ptr<qwen3_5::StateImageDevicePool> state_images;
    std::unique_ptr<qwen3_5::HostStatePool> host_state_images;
    std::unique_ptr<StateImageStore> state_store;
    // ReplaySSM records and their fold for the first state shard; the further shards', each on its
    // own device, are in the `extra_` vectors (shard 1 first).
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdnReplayFoldPlan> replay_fold;
    std::vector<std::unique_ptr<GdnReplayRecords>> extra_replay_records;
    std::vector<std::unique_ptr<ops::GdnReplayFoldPlan>> extra_replay_fold;
    // First-shard views for each family narrower than the widest.
    std::vector<NarrowReplayView> narrow_replay_views;
    [[nodiscard]] const GdnReplayRecords* round_replay_records(std::uint32_t verify_drafts) const;
    [[nodiscard]] const ops::GdnReplayFoldPlan&
    round_replay_fold(std::uint32_t verify_drafts) const;
    // Only when the model is split over several devices: the state shards, replay records and
    // links a forward pass crosses.
    std::unique_ptr<execution::StageRuntime> stage_runtime;
    std::optional<DFlashPersistentState> dflash;
    qwen3_5::RoundState io;
    Tensor prefill_hidden;
    // The scout's scratch (see begin_scout), bound from the persistent layout's ScoutLayout.
    struct ScoutBuffers {
        execution::ScoutScratch scratch;
        // The saved GDN states of the layers below the filter layer, one slot. Null when no GDN
        // layer lies below it.
        std::unique_ptr<LinearAttentionStatePool> gdn_saved;
        std::uint32_t filter_layer = 0;
        // --lossy-prefill-scout-a4: the int4 scout's layer parameters (execution::scout_a4_layers),
        // which scratch.a4_layers views. Empty for the int8 scout.
        std::vector<execution::BlockParameters> a4_layers;
    };
    std::optional<ScoutBuffers> scout_buffers;
    struct ScoutSession {
        std::uint32_t lane          = 0;
        std::uint32_t u_begin       = 0;
        std::uint32_t prompt_tokens = 0;
        std::uint32_t cursor        = 0;
        // The lane's GDN slots when the scout began; see scout_chunk_slots.
        std::int32_t state_source      = 0;
        std::int32_t state_destination = 0;
        bool restore_state             = false;
        // The lane's KV growth reservation when the scout began, put back by end_scout.
        std::uint32_t growth_pages = 0;
        std::uint32_t mapped_pages = 0;
        bool scored                = false;
    };
    std::optional<ScoutSession> scout_session;
    [[nodiscard]] std::uint32_t scout_lane(SequenceHandle) const;
    // Lossy prefill: the options, the tokenizer's special and added token ids (sorted; always kept
    // by selection) and every gap map some sequence or checkpoint still holds.
    LossyPrefillOptions lossy_options;
    std::vector<TokenId> lossy_special_tokens;
    // <|im_start|>: the role name after it is forced too (lossy_forced_tokens).
    std::optional<TokenId> lossy_turn_start;
    // <|im_end|>: with lossy_turn_start, finds the generation opener a gap map ends before.
    std::optional<TokenId> lossy_turn_end;
    std::vector<std::weak_ptr<const GapMap>> gap_map_registry;
    std::optional<Tensor> score_hidden;
    Tensor sampling_config;
    // Token log-probabilities (ops::top_logprobs) for the requests that asked. A step or round that
    // produces tokens for such a request enqueues the Op on the logits it just used and reads the
    // result back once it has synchronized; the entries wait in round_logprobs, by row, until
    // wrap_pending hands them to the PendingBatch.
    DeviceBuffer logprobs_scratch;
    std::array<std::vector<runtime::TokenLogprobs>, kMaximumConcurrency> round_logprobs;
    // Views over the scratch for `columns` columns of `k` alternatives; grows it on first need.
    [[nodiscard]] qwen3_5::LogprobsOutput logprobs_views(std::uint32_t columns, std::uint32_t k);
    // The largest top-k any of the lanes' requests asked for; empty when none did.
    [[nodiscard]] std::optional<std::uint32_t>
    round_logprobs_top_k(std::span<const std::uint32_t> lanes) const;
    // Enqueues the Op over `columns` leading columns of `logits` for the sampled/licensed `tokens`.
    void enqueue_logprobs(const Tensor& logits, const Tensor& tokens,
                          const qwen3_5::LogprobsOutput& output);
    // After the round has synchronized: row r's first counts[r] columns, from column r * stride (a
    // null `counts` means one each), into round_logprobs[r] for the rows whose request asked.
    void read_logprobs(std::span<const std::uint32_t> lanes, const qwen3_5::LogprobsOutput& output,
                       std::uint32_t stride, const std::int32_t* counts);
    Tensor grammar_masks_device;
    std::optional<PinnedHostBuffer> grammar_masks_host;
    std::optional<DFlashDraftHandoff> dflash_draft_handoff;
    std::array<std::uint32_t, kMaximumConcurrency> grammar_dead_positions{};
    // Rows of the round whose sampled or licensed tokens left the public domain (set by the
    // collect_* paths, row order of the round). wrap_pending reports them; the request fails, the
    // Engine and the other rows go on.
    std::array<bool, kMaximumConcurrency> token_domain_faults{};
    ops::SamplingMask bind_grammar_mask(runtime::TokenMaskProvider*, std::size_t row);
    // Relaxed drafting's request-lifetime config fields: the added-token floor, and threshold 0
    // when the Program runs without it.
    void apply_relaxed_drafting(ops::SamplingConfig& config) const;
    // A verification row's relaxed drafting threshold: the request's, or 0 for a constrained row
    // (`mask` set) and for a request whose committed ids end inside a tool call.
    [[nodiscard]] float round_relaxed_threshold(const SequenceState& sequence,
                                                const RequestControl& request,
                                                const ops::SamplingMask& mask) const;
    ops::SamplingMask fill_grammar_mask(runtime::TokenMaskProvider*, std::size_t row,
                                        std::span<const TokenId> drafts);
    Tensor token_counts;
    // --draft-context-rows (all empty when off): the ids the lanes' ledgers hold that the proposal
    // head's subset lacks, how many of each lane's ledger tokens are noted, and the pinned copy
    // the last upload to io.draft_context_rows read, with its completion and the set version it
    // holds.
    std::optional<ContextRowSet> draft_context_rows;
    std::array<std::size_t, kMaximumConcurrency> draft_context_rows_noted{};
    std::optional<PinnedHostBuffer> draft_context_rows_host;
    std::optional<CudaCompletionEvent> draft_context_rows_uploaded;
    std::uint64_t draft_context_rows_version = 0;
    // Notes the ledger tokens of `lanes` not noted yet and, when the set changed, uploads it on the
    // compute stream ahead of the work that drafts with it. Graphs read the device ids at replay,
    // so nothing is recaptured.
    void refresh_draft_context_rows(std::span<const std::uint32_t> lanes);

    VisionHandoffState vision_handoff;
    std::array<SequenceState, kMaximumConcurrency> sequences;
    std::array<RequestControl, kMaximumConcurrency> requests;
    std::array<std::uint64_t, kMaximumConcurrency> lane_epochs{};
    std::vector<CheckpointSlot> checkpoints;

    std::optional<PinnedHostBuffer> round_host;
    std::optional<PinnedHostBuffer> score_logprobs_host;
    // Decode scoring only (EngineOptions::scoring_decode_window): the window's ingress and
    // log-probabilities, and its BF16 logits for a row sink.
    std::optional<PinnedHostBuffer> score_decode_host;
    std::optional<PinnedHostBuffer> score_decode_logits_host;
    TokenId* host_tokens = nullptr;
    std::optional<PinnedHostBuffer> ordinary_host;
    qwen3_5::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    qwen3_5::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    qwen3_5::MtpDecodeIngress* mtp_host_ingress = nullptr;
    qwen3_5::MtpDecodeEgress* mtp_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> dflash_host;
    qwen3_5::DFlashDecodeIngress* dflash_host_ingress          = nullptr;
    qwen3_5::DFlashDecodeEgress* dflash_host_egress            = nullptr;
    qwen3_5::DFlashPrefillIngress* dflash_prefill_host_ingress     = nullptr;
    // Second pinned ingress slot and the per-slot copy events of the staged prefill pipeline.
    qwen3_5::DFlashPrefillIngress* dflash_prefill_host_ingress_alt = nullptr;
    std::vector<CudaCompletionEvent> prefill_ingress_copied_;

    // The staged prefill pipeline: the previous chunk's finish half (rank-0 feature relays and
    // DFlash context append) is enqueued after the next chunk's forward half, so the stage 0 of
    // one chunk overlaps the last stage of the chunk before it.
    struct PrefillPipelinePending {
        bool active = false;
        std::uint32_t lane = 0;
        execution::PrefillPipelineRecord record{};
        std::int32_t state_source_slot      = 0;
        std::int32_t state_destination_slot = 0;
        std::int32_t dflash_kv_table_row    = 0;
        std::uint32_t text_kv_base          = 0;
        std::uint32_t ingress_slot          = 0;
    };
    PrefillPipelinePending prefill_pipeline_;

    std::size_t workspace_logical_peak_bytes = 0;
    std::size_t vision_handoff_peak_bytes    = 0;

    struct PendingTransaction {
        std::uint64_t id = 0;
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<std::uint64_t, kMaximumConcurrency> epochs{};
        std::size_t size = 0;
    };

    std::optional<PendingTransaction> pending_transaction_;
    std::uint64_t next_transaction_id_ = 1;

    struct KVTransfer {
        LogicalKVPageStore* pages              = nullptr;
        runtime::ContextResourceClass resource = runtime::ContextResourceClass::MainKV;
        std::vector<LogicalKVPageHandle> logical;
        std::vector<DeviceKVPageHandle> physical;
        std::optional<HostKVExtentReservation> host_destination;
        std::optional<DeviceKVPageReservation> device_reservation;
        bool restore     = false;
        bool drop_device = false;
    };

    struct ContextTransaction {
        ContextOperationKind kind = ContextOperationKind::Bind;
        std::uint32_t lane        = 0;
        std::uint64_t epoch       = 0;
        std::optional<CheckpointHandle> source;
        std::vector<std::pair<CheckpointHandle, runtime::CheckpointRole>> capture_points;
        std::vector<CheckpointHandle> carried_points;
        std::vector<CheckpointHandle> carried_pins;
        std::vector<std::pair<CheckpointHandle, CheckpointHandle>> carried_clones;
        std::vector<CheckpointHandle> retired_points;
        std::shared_ptr<const RequestBasePlanImpl> base;
        ResumeState* resume  = nullptr;
        bool resume_snapshot = false;
        std::optional<ResumeState> paused;
        std::optional<StateImageTransfer> state_transfer;
        std::vector<KVTransfer> kv_transfers;
        std::optional<KVPrefixForkReservation> text_fork;
        std::optional<KVPrefixForkReservation> backend_fork;
        std::optional<KVActivationReservation> text_activation;
        std::optional<KVActivationReservation> backend_activation;
        std::optional<KVActivePrefixViewReservation> text_view;
        std::optional<KVActivePrefixViewReservation> backend_view;
        std::optional<StateImageHandle> reserved_state;
        std::optional<DeviceKVPageReservation> main_growth;
        std::optional<DeviceKVPageReservation> backend_growth;
        bool binding_prepared          = false;
        std::uint32_t reuse_frontier   = 0;
        std::uint32_t backend_frontier = 0;
        UnitDemand first_unit;
        UnitDemand reservation_demand;
        std::optional<RecoveryPermit> recovery;
        std::optional<SequenceKVBundle> reserved_kv;
        std::shared_ptr<KVHistory> binding_history;
        std::shared_ptr<KVHistory> source_history;
        std::vector<runtime::ContextTransferRequirement> transfers;
        std::vector<runtime::ContextTransferObservation> observations;
        runtime::ContextOperationCounts operations;
        bool submitted             = false;
        bool preserve_state_device = true;
        bool consume_source        = false;
        bool take_private          = false;
        bool split_state           = false;
        bool backup_state          = false;
        bool adopted               = false;
        bool borrow_text           = false;
        bool borrow_backend        = false;
        bool borrow_state          = false;
        bool source_tail_hidden    = false;
        // A Main KV restore planned at reservation and copied per layer after the prelude
        // (enqueue_layered_restore), with a private partial tail copied per layer behind it.
        bool layered_restore = false;
        struct LayeredRun {
            LogicalKVPageStore* pages = nullptr;
            HostKVAllocationConstView host;
            std::vector<DeviceKVPageHandle> destination;
        };
        std::vector<LayeredRun> layered_runs;
        std::uint32_t layered_pages = 0;
        std::optional<std::pair<DeviceKVPageHandle, DeviceKVPageHandle>> layered_tail;
    };

    std::optional<ContextTransaction> context_transaction_;
    // A Bind's Main KV restore that lands after its binding completed, one event per full-attention
    // layer on rank 0's transfer stream. The lane's first prefill pass waits for each layer just
    // before it (`take_restore_layers`); any other compute work is ordered behind the last layer
    // first (`order_after_restores`). A released lane and CPU writes into Host memory wait for the
    // copies to land.
    struct LandingRestore {
        std::uint32_t lane = 0;
        std::vector<cudaEvent_t> events;
        CudaEventTimer timer;
        TransferWork work;
        TransferWork tail_work;
        std::uint32_t page_count = 0;
        bool ordered             = false;
        // The layers' gather descriptors, read by the kernels until the restore has landed.
        std::optional<PinnedHostBuffer> descriptors;
        // The history a consuming Bind restored from. Its Host pages are the gather kernels'
        // source, so it outlives the binding transaction and is released only after the landing
        // has landed (the binding then never waits for the restore to reclaim it).
        std::vector<std::shared_ptr<KVHistory>> sources;
    };
    std::vector<LandingRestore> landing_restores_;
    std::vector<cudaEvent_t> spare_restore_events_;
    std::vector<PinnedHostBuffer> spare_descriptor_buffers_;
    // Landed restore observations, reported with the owner's prefill progress.
    std::vector<runtime::ContextTransferObservation> landed_transfers_;
    [[nodiscard]] std::span<const cudaEvent_t> take_restore_layers(std::uint32_t lane);
    void order_after_restores();
    void land_restores();
    // Waits for every in-flight landing, ignoring errors: the Host extent release fence.
    void land_restores_quietly() noexcept;
    void complete_landing(std::uint32_t lane);
    void retire_landing(std::uint32_t lane) noexcept;
    // Returns a landing's events and descriptor buffer to the spare pools, or destroys them if the
    // pools cannot grow. Call only once nothing queued still reads or signals them.
    void recycle_landing_resources(LandingRestore&) noexcept;
    void enqueue_layered_restore(ContextTransaction&);
    // One event per rank: a context transaction copies on every rank's transfer stream, after that
    // rank's compute stream, and is complete only when every rank's copies are.
    RankFenceSet context_source_ready_;
    RankFenceSet context_completion_;
    std::array<CudaEventTimer, 3> context_transfer_timers_;
    CudaEventTimer prefill_gpu_timer_;

    // Numeric tripwire (--numeric-tripwire): null unless asked for, in which case no probe is
    // launched and no graph carries a node for it. Graphs capture its device
    // record and pinned host copy, so it is declared before them and destroyed after them.
    std::unique_ptr<execution::NumericTripwire> tripwire;
    std::function<void(const NumericTripwireEvent&)> tripwire_listener;
    execution::TripwireReportThrottle tripwire_throttle;

    // Captured transfers and external events reference the buffers and events declared above.
    // Families are destroyed first, including when startup throws.
    DecodeGraphFamily ordinary_graphs;
    DecodeGraphFamily lookup_graphs;
    std::int32_t lookup_count = 0;
    // The ordinary rounds with an adapted row (ExecutionCore::lora_round); empty without adapters.
    DecodeGraphFamily ordinary_lora_graphs;
    std::vector<SpeculativeRoundFamily> round_families;
    // Chooses the neural family of each round (always the wide one when adaptation is off), with
    // the measured round time of each family by batch size, which refines its cost prior.
    DraftWindowSelector draft_window_selector;
    // The lanes (one bit each) that shared the rounds the selector last chose for; it starts over
    // when they change.
    std::uint64_t draft_window_lane_set = 0;
    std::array<RoundCostEstimate, kMaximumConcurrency + 1> narrow_round_cost;
    std::array<RoundCostEstimate, kMaximumConcurrency + 1> wide_round_cost;
    // The narrowest family of `kind` that verifies at least `drafts`.
    [[nodiscard]] SpeculativeRoundFamily& round_family(SpeculativeRoundKind kind,
                                                       std::uint32_t drafts);

    [[nodiscard]] std::uint32_t initial_mtp_extent(const RequestBasePlanImpl&) const;
    [[nodiscard]] UnitDemand prefill_unit(std::uint32_t prompt, std::uint32_t cursor,
                                          std::uint32_t mtp_extent) const;
    // The demand of a prompt's last prefill chunk: its frontiers are the whole prompt's.
    [[nodiscard]] UnitDemand prompt_end_unit(std::uint32_t prompt, std::uint32_t mtp_extent) const;
    [[nodiscard]] UnitDemand next_unit(const SequenceState&, const RequestControl&,
                                       ExecutionUnitKind, std::uint32_t tokens) const;
    void require_unit(std::uint32_t lane, ExecutionUnitKind, std::uint32_t tokens = 0) const;
    void settle_unit(std::uint32_t lane) noexcept;
    [[nodiscard]] bool valid_sequence(SequenceHandle) const noexcept;
    [[nodiscard]] bool valid_pending(const PendingBatch&) const noexcept;
    [[nodiscard]] bool valid_checkpoint(CheckpointHandle) const noexcept;
    [[nodiscard]] CheckpointState& checkpoint(CheckpointHandle);
    [[nodiscard]] const CheckpointState& checkpoint(CheckpointHandle) const;
    [[nodiscard]] std::optional<CheckpointHandle> reserve_checkpoint();
    [[nodiscard]] std::optional<CheckpointHandle> detach_checkpoint(SequenceState&);
    void abort_context() noexcept;
    // Drains every rank's transfer stream; CUDA failures are ignored, as on any cleanup path.
    void synchronize_transfer_streams() const noexcept;
    void enqueue_context_transfers(ContextTransaction&);
    void enqueue_state_backup(ContextTransaction&);
    void copy_local_for_context(ContextTransaction&, std::int32_t source, std::int32_t destination);
    void copy_context_tail(ContextTransaction&, LogicalKVPageStore&, DeviceKVPageHandle source,
                           DeviceKVPageHandle destination, runtime::ContextResourceClass);
    void publish_context_transfers(ContextTransaction&);
    [[nodiscard]] bool prepare_backup(ContextTransaction&, CheckpointState&, bool shared_device);
    // Reserves Host extents for `pages`, splitting across free runs when one run is too small,
    // and appends one device-to-host KVTransfer per extent.
    [[nodiscard]] bool reserve_host_kv_transfers(ContextTransaction&, LogicalKVPageStore&,
                                                 runtime::ContextResourceClass,
                                                 std::span<const LogicalKVPageHandle> pages);
    void install_binding(ContextTransaction&);
    void prepare_binding(ContextTransaction&);
    void complete_binding(ContextTransaction&, ContextProgress&);
    void publish_capture(ContextTransaction&);
    [[nodiscard]] bool reserve_capture_destination(std::uint32_t lane, std::uint32_t frontier);
    // Whether the prompt's last prefill call runs through the pending capture's frontier and writes
    // its image on the way (TextContext::set_prefill_state_split) rather than ending there; true
    // with a Device destination reserved. See capture.cpp.
    [[nodiscard]] bool merge_capture_split(const SequenceState& sequence, RequestControl& request,
                                           std::uint32_t frontier, std::uint32_t prompt_tokens);
    void prepare_capture_boundary(std::uint32_t lane);
    [[nodiscard]] ResumeState complete_pause(ContextTransaction&);
    void install_resume_sampling(SequenceState&, RequestControl&);
    void initialize_prefill(std::uint32_t lane, std::uint32_t base);
    void initialize_captures(std::uint32_t lane, std::uint32_t from, std::uint32_t through);
    [[nodiscard]] SequenceHandle sequence_handle(std::uint32_t lane) const noexcept;
    void invalidate_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] SequenceState& active_sequence(std::uint32_t lane);
    [[nodiscard]] const SequenceState& active_sequence(std::uint32_t lane) const;
    void clear_lane(SequenceState&, RequestControl&) noexcept;
    void clear_execution_failure_lanes(std::span<const std::uint32_t>) noexcept;
    void ordered_reset(SequenceState&);
    void refresh_state_views(SequenceState&);
    [[nodiscard]] StateImageSelectors state_selectors(const SequenceState&) const;
    // The LoRA adapter selection of one sequence's prefill call.
    [[nodiscard]] static ops::LoraColumns lora_columns(const SequenceState& sequence) noexcept;
    // Whether some row of a round selects an adapter: the round then runs its adapted variant
    // (ExecutionCore::lora_round), which reads each row's slot from the round's ingress.
    [[nodiscard]] bool adapted_round(std::span<const std::uint32_t> lanes) const;
    void settle_state_fork(SequenceState&);
    void release_sequence_state(SequenceState&) noexcept;
    void release_sequence_kv(SequenceState&) noexcept;
    void ensure_sequence_kv_mapped(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    void trim_sequence_kv(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    void commit_sequence_kv(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    [[nodiscard]] PagedKVCache* backend_kv_cache() noexcept;
    [[nodiscard]] const PagedKVCache* backend_kv_cache() const noexcept;
    [[nodiscard]] std::uint32_t backend_kv_valid(const SequenceState&) const noexcept;
    [[nodiscard]] PagedKVCacheView text_kv_view(const SequenceState&) const;
    [[nodiscard]] PagedKVCacheView mtp_kv_view(const SequenceState&) const;
    [[nodiscard]] PrefillProgress wrap_prefill(std::uint32_t lane, runtime::PrefillStepResult);
    [[nodiscard]] PendingBatch wrap_pending(std::span<const std::uint32_t>,
                                            const runtime::BatchedGeneratedRound&);
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_raw(std::uint32_t,
                                                                 runtime::ExecutionTiming*,
                                                                 std::uint32_t max_tokens,
                                                                 std::uint32_t layer_slices);
    [[nodiscard]] runtime::ExecutionTiming resolve_prefill_raw(std::uint32_t, bool,
                                                               runtime::ExecutionTiming*);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_pending_raw(std::span<const std::uint32_t>, std::span<const std::uint32_t>,
                        std::span<const std::uint8_t>, std::span<const std::uint8_t>,
                        std::span<const std::optional<std::uint32_t>>, runtime::ExecutionTiming*);
    void start_context_transfer_timer(runtime::ContextResourceClass);
    void stop_context_transfer_timer(runtime::ContextResourceClass);
    [[nodiscard]] runtime::ContextTransferObservation
        context_transfer_observation(runtime::ContextResourceClass,
                                     runtime::ContextTransferDirection, TransferWork, std::uint32_t,
                                     std::uint64_t) const;
    [[nodiscard]] runtime::BatchedGeneratedRound decode_raw(std::span<const std::uint32_t>,
                                                            std::span<const runtime::RoundBudget>,
                                                            runtime::ExecutionTiming*,
                                                            runtime::TokenMaskProvider*);
    void prepare_graphs();
    // After a decode round's synchronisation: hands what the numeric tripwire saw to its listener.
    void report_numeric_tripwire() noexcept;
    // On a failed round: drops whatever the probes recorded, so the next round starts clean.
    void discard_numeric_tripwire() noexcept;
    void install_sampling(SequenceState& sequence, RequestControl& request,
                          const ops::SamplingConfig& config);
    void set_device_i32(Tensor& tensor, std::int32_t value);
    void copy_tail(SequenceState& sequence, const Tensor& source);
    void copy_round_token();
    void
    commit_generated_prefix_identity(SequenceState& sequence, std::uint32_t base_ledger_frontier,
                                     std::span<const TokenId> accepted_tokens,
                                     std::optional<std::uint32_t> prefix_execution_split_after);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_non_speculative_pending(SequenceState& sequence, RequestControl& request,
                                    std::uint32_t accepted_tokens, bool terminal,
                                    std::optional<std::uint32_t> prefix_execution_split_after,
                                    runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill(SequenceState& sequence, RequestControl& request,
                    runtime::ExecutionTiming* failed_timing, std::uint32_t max_tokens,
                    std::uint32_t layer_slices);
    // The pieces of a prefill step that the solo and batched steps share. The context of a prefill
    // call for the sequence at its cursor (sampling, KV views, state slots, MTP extent, steering).
    [[nodiscard]] execution::PrefillContext prefill_context(SequenceState&, RequestControl&,
                                                            const StateImageSelectors&, Tensor*);
    // Staged prefill pipeline helpers.
    [[nodiscard]] bool prefill_pipeline_eligible(const RequestControl& request,
                                                 const execution::PrefillContext& state,
                                                 std::uint32_t nominal, std::uint32_t max_tokens,
                                                 std::uint32_t layer_slices) const noexcept;
    [[nodiscard]] execution::PrefillContext
    prefill_pipeline_flush_context(std::uint32_t lane, const PrefillPipelinePending& pending);
    void flush_prefill_pipeline(std::uint32_t lane);
    void drain_prefill_pipeline(std::uint32_t lane);
    [[nodiscard]] qwen3_5::DFlashPrefillIngress*
    prefill_ingress_host(std::uint32_t slot) const noexcept;
    // Commits one prefill call's `processed_tokens`: the cursor, KV frontiers, the state fork and
    // the tail hidden state from `last_hidden` (the call's last column).
    void commit_prefill_chunk(SequenceState&, RequestControl&, std::uint32_t processed_tokens,
                              const Tensor& last_hidden, bool write_tail = true);
    // Takes a finished prompt's first token (`*token`, licensed in place; row `row` of the Begin
    // transaction) and initial MTP drafts into the sequence and moves the request to Pending.
    [[nodiscard]] runtime::PrefillStepResult
    complete_prefill(SequenceState&, RequestControl&, const runtime::BeginSummary&,
                     std::uint32_t processed_prompt_tokens, std::size_t row, TokenId* token,
                     std::span<const TokenId> drafts,
                     std::chrono::steady_clock::time_point started,
                     runtime::ExecutionTimingRecorder& timing);
    void enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                       std::span<const std::uint32_t> starts,
                                       std::span<const std::uint32_t> counts);
    void validate_licensed_tokens(std::span<const TokenId> tokens) const;
    // Whether every token is inside the public domain. A token outside it is replaced with 0, so
    // nothing downstream sees an out-of-range id; the caller marks the row in token_domain_faults.
    [[nodiscard]] bool license_tokens(std::span<TokenId> tokens) const noexcept;
    void mark_workspace_usage(std::size_t phase_bytes) noexcept;
    // causal_score's Decode phase: prefill [0, first_target - 1), then teacher-force the targets
    // through the ordinary step (window 1) or the verify forward and ReplaySSM commit (wider).
    [[nodiscard]] std::vector<float> causal_score_decode(const PreparedPromptData& prompt,
                                                         std::uint32_t first_target,
                                                         std::uint32_t window, ScoreRowSink* sink);
    // `mtp_plain`: a plain round of an MTP Program (its batch width drafts nothing), which also
    // advances the MTP head over each row's sampled token.
    [[nodiscard]] runtime::BatchedGeneratedRound decode_ordinary_batch(
        std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
        runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks,
        bool mtp_plain = false);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_plain_batch(std::span<const std::uint32_t> lanes,
                           std::span<const runtime::RoundBudget> budgets,
                           runtime::ExecutionTiming* failed_timing,
                           runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_batch(std::span<const std::uint32_t> lanes,
                     std::span<const runtime::RoundBudget> budgets,
                     runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_dflash_batch(std::span<const std::uint32_t> lanes,
                        std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);
};
} // namespace ninfer::models::qwen3_5::detail
