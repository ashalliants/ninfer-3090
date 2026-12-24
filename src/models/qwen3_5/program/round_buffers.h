#pragma once

#include "core/layout.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer::models::qwen3_5 {

inline constexpr std::uint32_t kMtpDecodeMaximumDrafts    = 15;
inline constexpr std::uint32_t kMtpDecodeMaximumWidth     = kMtpDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashDecodeMaximumDrafts = 15;
inline constexpr std::uint32_t kDFlashDecodeMaximumWidth  = kDFlashDecodeMaximumDrafts + 1;

struct RoundStateSpec {
    std::int32_t hidden          = 0;
    std::int32_t output_rows     = 0;
    std::uint32_t batch_capacity = 1;
    // The widest round family's drafts; a speculative frame is allocated at draft_window + 1
    // columns per row and each round views it at its own width.
    std::uint32_t draft_window   = 0;
    SpeculativeBackend backend   = SpeculativeBackend::None;
    bool causal_scoring          = false;
    // Causal scoring only: the widest teacher-forced decode window (EngineOptions::
    // scoring_decode_window), or zero for prefill-only scoring, which plans no decode frame.
    std::uint32_t score_decode_width = 0;
    // EngineOptions::draft_context_rows: the drafters' context-row ids, one I32 per slot, or zero
    // for none (the layout is then exactly the one without the option).
    std::uint32_t draft_context_rows = 0;
    // MTP: some batch width decodes without drafting (SpeculativeOptions::mtp_batch_drafts), so the
    // ordinary decode frame is allocated beside the MTP one.
    bool mtp_plain_rounds = false;
    // DFlash2 tree verification (ninfer/ops/draft_tree.h): the tree's parents, ancestor masks,
    // accepted path and tree-row flags are allocated beside the frame.
    bool draft_tree = false;
    // A single MiniCPM5 lane can reuse the ordinary buffers for a copy window.
    std::uint32_t lookup_width = 0;
};

inline constexpr std::uint32_t kScoreDecodeMaximumWidth = 16;

// Stable pinned/device transfer format of one teacher-forced scoring window, copied once per
// forward. Columns past the window's live count repeat its last live token and position.
struct ScoreDecodeIngress {
    std::array<TokenId, kScoreDecodeMaximumWidth> tokens{};
    std::array<std::int32_t, kScoreDecodeMaximumWidth> cache_positions{};
    std::array<std::int32_t, kScoreDecodeMaximumWidth> rope_positions{};
    std::array<TokenId, kScoreDecodeMaximumWidth> targets{};
    std::int32_t valid_columns          = 0;
    std::int32_t text_kv_table_row      = 0;
    std::int32_t state_source_slot      = 0;
    std::int32_t state_destination_slot = 0;
};

struct PrefillRoundHost {
    TokenId sampled_token = 0;
    ops::SamplingConfig sampling;
    // A batched prefill call's (Program::advance_prefill_batch) first tokens, one per member that
    // finished its prompt, in the order of its Begin transaction, and each member's initial MTP
    // drafts by batch row.
    std::array<TokenId, kMaximumConcurrency> batch_tokens{};
    std::array<std::array<TokenId, kMtpDecodeMaximumDrafts>, kMaximumConcurrency> batch_drafts{};
};

// -1 in every row: the per-row selections a round carries in its ingress (a LoRA adapter slot, a
// control vector) default to none, so a reset ingress (`= {}`) or a capture representative never selects slot 0.
constexpr std::array<std::int32_t, kMaximumConcurrency> unselected_rows() {
    std::array<std::int32_t, kMaximumConcurrency> rows{};
    for (std::int32_t& row : rows) { row = -1; }
    return rows;
}

// Stable pinned/device transfer format for ordinary decode. The full fixed-size object is copied
// once per round; only its exact-B prefixes are consumed by the model schedule.
struct OrdinaryDecodeIngress {
    std::int32_t lookup_width = 0;
    std::array<TokenId, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> cache_positions{};
    std::array<std::int32_t, kMaximumConcurrency> rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    // Each row's LoRA adapter slot (Parameters::lora), or -1 for the base model. Read only by a
    // round with an adapted row (ExecutionCore::lora_round), through its graph or eagerly.
    std::array<std::int32_t, kMaximumConcurrency> lora = unselected_rows();
    // Each row's control vector (Parameters::steering), or -1 for none (TextContext::set_steering).
    std::array<std::int32_t, kMaximumConcurrency> steering = unselected_rows();
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
};

struct OrdinaryDecodeEgress {
    std::array<TokenId, kMaximumConcurrency> sampled_tokens{};
};

// Stable pinned/device transfer formats for concurrent MTP decode. The arrays use the maximum
// product domain; RoundState binds only the configured [K,C] and [K+1,C] prefixes.
struct MtpDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> base_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> remaining_budgets{};
    std::array<std::int32_t, kMaximumConcurrency> current_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts> current_drafts{};
    std::array<std::int32_t, kMaximumConcurrency * kMtpDecodeMaximumWidth> target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> mtp_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<std::int32_t, kMaximumConcurrency> rope_deltas{};
    // Each row's LoRA adapter slot (Parameters::lora), or -1 for the base model. Read only by a
    // round with an adapted row (ExecutionCore::lora_round), through its graph or eagerly.
    std::array<std::int32_t, kMaximumConcurrency> lora = unselected_rows();
    // Each row's control vector (Parameters::steering), or -1 for none (TextContext::set_steering).
    std::array<std::int32_t, kMaximumConcurrency> steering = unselected_rows();
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
};

struct MtpDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Step-major: all B rows for proposal step 0, followed by all B rows for step 1, etc.
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts> next_drafts{};
    std::array<std::int32_t, kMaximumConcurrency> next_extents{};
    // Relaxed drafting only (else never written): the accepted drafts the threshold kept.
    std::array<std::int32_t, kMaximumConcurrency> relaxed_kept{};
};

// Prefill binds the current chunk independently of the compact decode batch.
struct DFlashPrefillIngress {
    std::int32_t append_count           = 0;
    std::int32_t state_destination_slot = 0;
    std::int32_t full_kv_table_row      = 0;
};

// Stable pinned/device transfer formats for one exact-B DFlash transaction. The proposal is
// produced and verified in the same round, so no draft state crosses the round boundary.
struct DFlashDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> execution_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> context_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_valid_columns{};
    // DFlash uses logical positions for its own attention. Target verification carries a separate
    // continuation RoPE position so multimodal rows retain their per-sequence rope_delta.
    std::array<std::int32_t, kMaximumConcurrency * kDFlashDecodeMaximumWidth>
        target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> dflash_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> active_lanes{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    // Each row's LoRA adapter slot (Parameters::lora), or -1 for the base model. Read only by a
    // round with an adapted row (ExecutionCore::lora_round), through its graph or eagerly.
    std::array<std::int32_t, kMaximumConcurrency> lora = unselected_rows();
    // Each row's control vector (Parameters::steering), or -1 for none (TextContext::set_steering).
    std::array<std::int32_t, kMaximumConcurrency> steering = unselected_rows();
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // N-gram copy rounds only; the other rounds transfer the fields above and stop here. Rows
    // flagged in copy_rows verify copy_drafts, laid out [k, B] at the round's k, instead of a
    // draft model proposal.
    std::array<std::int32_t, kMaximumConcurrency> copy_rows{};
    std::array<TokenId, kMaximumConcurrency * kDFlashDecodeMaximumDrafts> copy_drafts{};
};

// The leading bytes of DFlashDecodeIngress a round without copies transfers.
inline constexpr std::size_t kDFlashDecodeIngressNeuralBytes =
    offsetof(DFlashDecodeIngress, copy_rows);

struct DFlashDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kDFlashDecodeMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Relaxed drafting only (else never written): the accepted drafts the threshold kept.
    std::array<std::int32_t, kMaximumConcurrency> relaxed_kept{};
};

struct OrdinaryDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion logits;
    TensorRegion hidden;
};

struct ScoreDecodeStateLayout {
    LayoutRegion ingress;
    TensorRegion logits;
    TensorRegion hidden;
    TensorRegion target_tokens;
    TensorRegion logprobs;
};

struct MtpPrefillStateLayout {
    TensorRegion position;
    TensorRegion ar_hidden;
    TensorRegion draft_tokens;
    TensorRegion target_input_ids;
    TensorRegion target_positions;
};

struct DFlashPrefillStateLayout {
    LayoutRegion ingress;
    TensorRegion local_append_count;
};

struct MtpDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion verify_ids;
    TensorRegion target_positions;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    TensorRegion proposal_logits;
    TensorRegion alignment_ids;
    TensorRegion alignment_hidden;
    TensorRegion ar_hidden;
    TensorRegion next_hidden;
    TensorRegion ar_positions;
    TensorRegion ar_rope_positions;
    TensorRegion ar_valid_columns;
};

struct DFlashDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion proposal_ids;
    TensorRegion proposal_positions;
    TensorRegion verify_positions;
    std::optional<TensorRegion> candidate_ids;
    std::optional<TensorRegion> proposal_q;
    TensorRegion append_positions;
    TensorRegion append_counts;
    TensorRegion draft_tokens;
    TensorRegion verify_ids;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    std::optional<TensorRegion> tree_parents;
    std::optional<TensorRegion> tree_masks;
    std::optional<TensorRegion> tree_path;
    std::optional<TensorRegion> tree_rows;
};

struct RoundStateLayout {
    RoundStateSpec spec;
    std::optional<OrdinaryDecodeStateLayout> ordinary;
    std::optional<ScoreDecodeStateLayout> score_decode;
    TensorRegion token;
    TensorRegion pos;
    TensorRegion rope_pos;
    TensorRegion rope_delta;
    TensorRegion logits;
    TensorRegion text_kv_table_row;
    TensorRegion backend_kv_table_row;
    std::optional<MtpPrefillStateLayout> mtp;
    std::optional<DFlashPrefillStateLayout> dflash_prefill;
    std::optional<MtpDecodeStateLayout> mtp_decode;
    std::optional<DFlashDecodeStateLayout> dflash_decode;
    // I32 [draft_context_rows], after the round state's other regions; absent without context
    // rows.
    std::optional<TensorRegion> draft_context_rows;
    bool complete = false;
};

struct OrdinaryDecodeState {
    Tensor lookup_width;
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor tokens;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor text_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor lora; // the ingress `lora` [B]
    Tensor steering;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor sampled_tokens;
    Tensor logits;
    Tensor hidden;

    OrdinaryDecodeState() = default;
    OrdinaryDecodeState(DeviceSpan backing, const OrdinaryDecodeStateLayout& layout,
                        std::uint32_t batch_capacity);
};

// One teacher-forced scoring frame at the planned width W. Every tensor is [W] (or [rows, W]); a
// window views its leading columns.
struct ScoreDecodeState {
    DeviceSpan ingress;
    Tensor tokens;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor targets;
    Tensor valid_columns;
    Tensor text_kv_table_row;
    Tensor state_source_slot;
    Tensor state_destination_slot;
    Tensor logits;
    Tensor hidden;
    Tensor target_tokens;
    Tensor logprobs;

    ScoreDecodeState() = default;
    ScoreDecodeState(DeviceSpan backing, const ScoreDecodeStateLayout& layout,
                     std::uint32_t width);
};

// The two planning calls expose one deliberate exact-target extension seam after scalar logits.
// This lets a target retain its schedule-sized prefill activation at the established physical
// address without making that activation part of the family round contract.
[[nodiscard]] RoundStateLayout begin_round_state_layout(LayoutBuilder& builder,
                                                        const RoundStateSpec& spec);
void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout);

struct MtpPrefillState {
    Tensor position;
    Tensor ar_hidden;
    Tensor draft_tokens;
    Tensor target_input_ids;
    Tensor target_positions;

    MtpPrefillState() = default;
    MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout);
};

struct DFlashPrefillState {
    DeviceSpan ingress;
    Tensor append_count;
    Tensor state_destination_slot;
    Tensor full_kv_table_row;
    // Oversized chunks retain only their tail locally; full KV still uses append_count.
    Tensor local_append_count;

    DFlashPrefillState() = default;
    DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout);
};

struct MtpDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor base_frontiers;
    Tensor remaining_budgets;
    Tensor current_extents;
    Tensor target_valid_columns;
    Tensor current_drafts;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor mtp_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor rope_deltas;
    Tensor lora; // the ingress `lora` [B]
    Tensor steering;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor next_drafts;
    Tensor next_extents;
    // Empty (no data) when the Program runs without relaxed drafting.
    Tensor relaxed_kept;
    Tensor verify_ids;
    Tensor target_positions;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    Tensor proposal_logits;
    Tensor alignment_ids;
    Tensor alignment_hidden;
    Tensor ar_hidden;
    Tensor next_hidden;
    Tensor ar_positions;
    Tensor ar_rope_positions;
    Tensor ar_valid_columns;

    MtpDecodeState() = default;
    MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                   std::uint32_t batch_capacity, std::uint32_t draft_window);

    // The same storage viewed for a round of k drafts (1..draft_window), each width-carrying
    // tensor contiguous at k + 1 columns (k drafts, k - 1 AR steps, at least one) a row. The host
    // stages and reads such a round at those strides; nothing in the frame outlives its round.
    [[nodiscard]] MtpDecodeState narrowed(std::uint32_t k) const;
    // The same, for a round that verifies `verify_drafts` drafts (verify_drafts + 1 columns) and
    // proposes `proposal_drafts` for the next round: an n-gram copy round verifies the copy
    // window and proposes the batch's MTP window. narrowed(k) is verification_view(k, k).
    [[nodiscard]] MtpDecodeState verification_view(std::uint32_t verify_drafts,
                                                   std::uint32_t proposal_drafts) const;
};

struct DFlashDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor execution_frontiers;
    Tensor context_frontiers;
    Tensor proposal_extents;
    Tensor target_valid_columns;
    Tensor proposal_valid_columns;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor dflash_kv_table_rows;
    Tensor active_lanes;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor lora; // the ingress `lora` [B]
    Tensor steering;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor copy_rows;
    Tensor copy_drafts;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    // Empty (no data) when the Program runs without relaxed drafting.
    Tensor relaxed_kept;
    Tensor proposal_ids;
    Tensor proposal_positions;
    Tensor verify_positions;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor append_positions;
    Tensor append_counts;
    Tensor draft_tokens;
    Tensor verify_ids;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    // Tree verification only (empty otherwise): parents I32 [K,B], ancestor masks I64 [K+1,B],
    // the accepted path I32 [K+1,B] and the rows that took a tree I32 [B].
    Tensor tree_parents;
    Tensor tree_masks;
    Tensor tree_path;
    Tensor tree_rows;

    DFlashDecodeState() = default;
    DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                      std::uint32_t batch_capacity, std::uint32_t draft_window);

    // The same storage viewed densely as a round of `k` drafts: every per-column tensor becomes
    // [k+1 or k, batch_capacity] over its leading elements, matching host ingress/egress indexed
    // at row * (k + 1). Append positions too: a round's context catch-up runs at its own width,
    // so a wider previous round is caught up before a narrower one (see decode_dflash_batch).
    [[nodiscard]] DFlashDecodeState narrowed(std::uint32_t k) const;
};

// Where token log-probabilities go (ops::top_logprobs), for a request that asked for them: device
// tensors the Program owns and reads back once the round has synchronized. chosen is FP32
// [columns], top_ids I32 [k,columns] and top_logprobs FP32 [k,columns].
struct LogprobsOutput {
    std::int32_t k       = 0;
    std::int32_t columns = 0;
    Tensor chosen;
    Tensor top_ids;
    Tensor top_logprobs;
};

struct RoundState {
    std::optional<OrdinaryDecodeState> ordinary;
    std::optional<ScoreDecodeState> score_decode;
    Tensor token;
    Tensor pos;
    Tensor rope_pos;
    Tensor rope_delta;
    Tensor logits;
    Tensor text_kv_table_row;
    Tensor backend_kv_table_row;
    std::optional<MtpPrefillState> mtp;
    std::optional<DFlashPrefillState> dflash_prefill;
    std::optional<MtpDecodeState> mtp_decode;
    std::optional<DFlashDecodeState> dflash_decode;
    // The drafters' context-row ids (-1: an empty slot), uploaded by the Program before a round
    // that drafts; empty (no data) without --draft-context-rows.
    Tensor draft_context_rows;

    RoundState() = default;
    RoundState(DeviceSpan backing, const RoundStateLayout& layout);
};

} // namespace ninfer::models::qwen3_5
