#pragma once

#include <array>
#include "models/qwen3_5/program/internal.h"

#include "core/cyclic_kv_cache.h"
#include "core/dtype.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/state/state_image.h"
#include "models/load_options.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

using TensorLayout                              = TensorRegion;
inline constexpr std::uint32_t kCausalScoreTile = 1024;

struct DFlashPersistentLayout {
    std::optional<qwen3_5::PagedKVCacheLayout> full;
    TensorLayout prefill_features;
    TensorLayout prefill_positions;
    // The second DFlash prefill feature slot: the staged prefill pipeline overlaps chunk k's
    // context append (reading slot k % 2) with chunk k + 1's tap capture into the other slot.
    TensorLayout prefill_features_alt;
    TensorLayout prefill_positions_alt;
    TensorLayout pending_features;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept {
        return full ? full->payload_bytes() : 0;
    }
};

// The lossy-prefill scout's scratch (TextContext::scout_chunk), planned only when lossy prefill is
// enabled on a single device. The keys and scores hold every token of the Program's capacity; the
// GDN state is one slot of the layers below the filter layer.
struct ScoutLayout {
    std::uint32_t filter_layer = 0;
    std::uint32_t gdn_layers   = 0;
    TensorLayout filter_keys;
    TensorLayout last_queries;
    TensorLayout scores;
    std::optional<LinearAttentionStatePoolLayout> gdn_state;
};

struct PersistentLayout {
    qwen3_5::DecoderStateLayout decoder;
    qwen3_5::StateImageDeviceLayout state_images;
    // ReplaySSM records, one layout per state shard: the first here, the rest in `extra`.
    std::optional<GdnReplayRecordLayout> replay_records;
    std::vector<GdnReplayRecordLayout> extra_replay_records;
    std::optional<DFlashPersistentLayout> dflash;
    qwen3_5::RoundStateLayout round;
    TensorLayout prefill_hidden;
    std::optional<TensorLayout> score_hidden;
    std::optional<TensorLayout> token_counts;
    std::optional<TensorLayout> sampling_config;
    std::optional<TensorLayout> grammar_masks;
    std::optional<ScoutLayout> scout;
    std::size_t bytes            = 0;
    // Persistent bytes on each further device (device 1 first): the KV planes, block-table copy and
    // recurrent state of the layers that stage owns. Empty on one device.
    std::vector<std::size_t> extra_rank_bytes;
    std::size_t kv_payload_bytes = 0;
    // Arena offset just past the last page-major Main KV plane. Everything an overlay Vision window
    // may borrow from free KV pages lies below it; stores interleaved there are never selected.
    std::size_t lendable_kv_end_bytes = 0;
};

struct VisionWorkspacePlan {
    std::int32_t output_hidden         = 0;
    std::uint32_t max_merged_tokens    = 0;
    std::size_t general_capacity_bytes = 0;
    std::size_t encode_peak_bytes      = 0;
    std::size_t handoff_offset_bytes   = 0;
    std::size_t handoff_capacity_bytes = 0;
    std::size_t capacity_bytes         = 0;
};

struct WorkspacePlan {
    std::size_t text_prefill     = 0;
    std::size_t ordinary_round   = 0;
    std::size_t mtp_prefill      = 0;
    std::size_t mtp_round        = 0;
    std::size_t dflash_context   = 0;
    std::size_t dflash_round     = 0;
    std::size_t causal_score     = 0;
    // A lossy-prefill scout chunk (0 unless the scout scratch is planned).
    std::size_t scout_prefill    = 0;
    // Teacher-forced decode scoring: the widest of the T=1 ordinary step and the verify forwards
    // up to the planned window, each with its output head. Zero without decode scoring.
    std::size_t score_decode     = 0;
    std::size_t general_capacity = 0;
    // Resident: the encode workspace, folded into capacity after the general region. Overlay: the
    // per-window encode plan, borrowed per item; only the MTP bridge column lives in this workspace.
    std::optional<VisionWorkspacePlan> vision;
    bool vision_resident = true;
    // Overlay only: the staged visual column of a multimodal MTP bridge, past the general region.
    std::size_t vision_bridge_offset = 0;
    std::size_t vision_bridge_bytes  = 0;
    std::size_t capacity             = 0;
};

struct SequencePlanningInputs {
    const execution::Parameters* parameters = nullptr;
    std::uint32_t capacity                  = 0;
    std::uint32_t max_concurrency           = 1;
    std::uint32_t prefill_chunk             = 0;
    // A prefill remainder narrower than this is avoided by shortening the step before it (0: no
    // floor). Set to the cuBLAS prefill route's width gate when that route is on: a remainder
    // below the gate would take the narrow routes -- emulated mma on sm_70, ~8x slower there --
    // and the route itself does not care about 128-alignment.
    std::uint32_t prefill_tail_floor        = 0;
    std::uint32_t progress_anchor_tokens    = 0;
    bool progress_anchors_shared            = false;
    std::uint32_t draft_window              = 0;
    // N-gram copy drafting: the copy window (0 when off) and the tail match it requires.
    std::uint32_t ngram_draft_tokens        = 0;
    std::uint32_t ngram_min_match           = 0;
    // The narrow neural window of the adaptive draft window (0 when off).
    std::uint32_t adaptive_draft_tokens     = 0;
    // DFlash2 tree verification is on (Muse Glimmer, BF16 cache, one device).
    bool draft_tree                         = false;
    // EngineOptions::kv_sliding_ring: sliding-window layers keep a cyclic ring cache.
    bool sliding_ring                       = false;
    // MTP: each batch width's drafts (entry B - 1 for B requests), resolved from
    // SpeculativeOptions::mtp_batch_drafts; every entry is draft_window when the option is off.
    std::array<std::uint32_t, kMaximumConcurrency> mtp_batch_window{};
    SpeculativeBackend speculative_backend  = SpeculativeBackend::None;
    // EngineOptions::relaxed_drafting is set: verification runs the relaxed acceptance instances.
    bool relaxed_drafting                   = false;
    // EngineOptions::draft_context_rows: the drafters' context-row capacity (0: off).
    std::uint32_t draft_context_rows        = 0;
    KvCacheStorage kv_storage               = KvCacheStorage::BFloat16;
    // EngineOptions::kv_layers: the text cache's per-layer storages (empty: kv_storage).
    std::vector<KvCacheStorage> kv_layers;
    ProposalHead proposal_head              = ProposalHead::Full;
    models::LoadOptions features;
    NumericTripwireOptions numeric_tripwire;
    bool use_cuda_graph               = true;
    bool causal_scoring               = false;
    // EngineOptions::scoring_decode_window: zero, or the widest decode scoring window.
    std::uint32_t scoring_decode_window = 0;
    int device                        = 0;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    LossyPrefillOptions lossy_prefill;
};

struct SequencePlanImpl;
// MTP with a batch width that decodes without drafting (a zero in mtp_batch_window).
[[nodiscard]] bool mtp_plain_rounds(const SequencePlanImpl&) noexcept;

struct SequencePlanImpl {
    const execution::Parameters* parameters = nullptr;
    std::uint32_t capacity                  = 0;
    std::uint32_t kv_capacity               = 0;
    std::uint32_t main_page_groups          = 0;
    std::uint32_t max_concurrency           = 1;
    std::uint32_t prefill_chunk             = 0;
    // See SequencePlanningInputs::prefill_tail_floor.
    std::uint32_t prefill_tail_floor        = 0;
    std::uint32_t progress_anchor_tokens    = 0;
    bool progress_anchors_shared            = false;
    std::uint32_t draft_window              = 0;
    // N-gram copy drafting: the copy window (0 when off) and the tail match it requires.
    std::uint32_t ngram_draft_tokens        = 0;
    std::uint32_t ngram_min_match           = 0;
    // The narrow neural window of the adaptive draft window (0 when off).
    std::uint32_t adaptive_draft_tokens     = 0;
    // DFlash2 tree verification is on (Muse Glimmer, BF16 cache, one device).
    bool draft_tree                         = false;
    // EngineOptions::kv_sliding_ring: sliding-window layers keep a cyclic ring cache.
    bool sliding_ring                       = false;
    // MTP: each batch width's drafts (entry B - 1 for B requests), resolved from
    // SpeculativeOptions::mtp_batch_drafts; every entry is draft_window when the option is off.
    std::array<std::uint32_t, kMaximumConcurrency> mtp_batch_window{};
    SpeculativeBackend speculative_backend  = SpeculativeBackend::None;
    // EngineOptions::relaxed_drafting is set: verification runs the relaxed acceptance instances.
    bool relaxed_drafting                   = false;
    // EngineOptions::draft_context_rows: the drafters' context-row capacity (0: off).
    std::uint32_t draft_context_rows        = 0;
    KvCacheStorage kv_storage               = KvCacheStorage::BFloat16;
    // EngineOptions::kv_layers: the text cache's per-layer storages (empty: kv_storage).
    std::vector<KvCacheStorage> kv_layers;
    ProposalHead proposal_head              = ProposalHead::Full;
    models::LoadOptions features;
    NumericTripwireOptions numeric_tripwire;
    bool use_cuda_graph               = true;
    bool causal_scoring               = false;
    // EngineOptions::scoring_decode_window: zero, or the widest decode scoring window.
    std::uint32_t scoring_decode_window = 0;
    int device                        = 0;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    LossyPrefillOptions lossy_prefill;
    std::vector<SpeculativeRoundShape> round_shapes;
    PersistentLayout persistent;
    WorkspacePlan workspace;
    std::size_t graph_allowance_bytes    = 0;
    std::size_t device_reservation_bytes = 0;
    // What each further device reserves (device 1 first): its persistent state, the scratch its
    // stage runs in, and its share of the graph allowance. Empty on one device.
    std::vector<std::size_t> extra_rank_reservation_bytes;
};

// Columns of the ReplaySSM records a Program plans: a speculative backend records its widest
// verify round (verify_drafts + 1); decode scoring records its window from two columns up (one
// column is the ordinary step, which records nothing); otherwise zero, no records.
[[nodiscard]] constexpr std::uint32_t
replay_record_width(SpeculativeBackend backend, std::uint32_t verify_drafts, bool causal_scoring,
                    std::uint32_t scoring_decode_window) noexcept {
    if (backend != SpeculativeBackend::None) { return verify_drafts + 1U; }
    return causal_scoring && scoring_decode_window >= 2 ? scoring_decode_window : 0U;
}

// Standalone lookup uses the ordinary frame and has no speculative round shapes.
[[nodiscard]] inline std::uint32_t standalone_lookup_width(const SequencePlanImpl& plan) noexcept {
    return plan.speculative_backend == SpeculativeBackend::None && plan.ngram_draft_tokens != 0
               ? plan.ngram_draft_tokens + 1U
               : 0U;
}

// The widest forward pass a pipeline stage boundary carries: prefill columns, or every lane's
// verification columns. Sizes the boundary links and the scratch each stage needs around its layers.
[[nodiscard]] inline std::uint64_t stage_boundary_columns(const SequencePlanImpl& plan) noexcept {
    const auto width = std::max(max_verify_drafts(plan.round_shapes) + 1U, standalone_lookup_width(plan));
    return std::max<std::uint64_t>(std::min(plan.prefill_chunk, plan.capacity),
                                   static_cast<std::uint64_t>(plan.max_concurrency) * width);
}

// How many of the masked draft's feature layers pipeline stage `stage` owns. Zero for stage 0, which
// captures straight into rank 0's buffers, and for a Program without a masked draft.
[[nodiscard]] std::size_t stage_feature_layer_count(const SequencePlanImpl& plan,
                                                    std::size_t stage);

struct SequencePlannerImpl {
    SequencePlanningInputs inputs;
    runtime::SequenceCapacityCurve curve;
    std::unique_ptr<SequencePlanImpl> minimum;
};

// Largest merged-token count one media item may occupy under these startup options.
[[nodiscard]] std::uint32_t vision_item_token_bound(std::uint32_t capacity, const VisionConfig& vision,
                                                    const models::LoadOptions& features);

[[nodiscard]] std::unique_ptr<qwen3_5::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::Parameters& parameters, DeviceContext& device,
                           const EngineOptions& options);
[[nodiscard]] std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_5::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups);

} // namespace ninfer::models::qwen3_5::detail
