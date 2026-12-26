#pragma once
#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "models/qwen3_5/execution/stage_runtime.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace ninfer::models::qwen3_5::execution {

using qwen3_5::PreparedPromptData;
using detail::DFlashPersistentState;
using qwen3_5::PromptModality;

struct ExecutionCore {
    DeviceContext& device;
    const execution::Parameters& parameters;
    WorkspaceArena& work;
    // Null when the model has no Linear Attention layer (Muse Glimmer).
    LinearAttentionStatePool* linear_attention;
    const GdnReplayRecords* replay_records;
    qwen3_5::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    ProposalHead proposal_head;
    // Null on one device; see StageRuntime.
    StageRuntime* stages = nullptr;
    // Numeric tripwire probes and the drain that hands their record to the host; set only for the
    // decode rounds (ordinary, MTP, DFlash) and their graphs, and only under --numeric-tripwire.
    NumericTripwire* tripwire = nullptr;
    // The LoRA adapter slot of the sequence a prefill call runs (TextContext::set_lora); slot -1
    // runs the base model. Decode rounds leave it empty and set lora_round instead.
    ops::LoraColumns lora{};
    // A decode, MTP or DFlash round with an adapted row: its target passes read each row's slot
    // from the round frame's ingress `lora` (execution::lora_round_columns), which is what lets
    // the round run as a captured graph. False runs the round without any LoRA work.
    bool lora_round = false;
    // The control-vector selection of a prefill call (TextContext::set_steering): an I32 [1] view
    // of Parameters::steering's selector for the sequence's vector, or empty (no data) for none.
    Tensor steering{};
};

struct PrefillContext {
    ExecutionCore execution;
    qwen3_5::PagedKVCacheView text_kv;
    qwen3_5::PagedKVCacheView mtp_kv;
    const qwen3_5::PagedKVCache& text_cache;
    const qwen3_5::PagedKVCache* mtp_cache;
    DFlashPersistentState* dflash;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    std::int32_t state_source_slot                             = 0;
    std::int32_t state_destination_slot                        = 0;
    std::uint32_t mtp_proposal_extent                          = 0;
    std::int32_t dflash_kv_table_row                           = 0;
    qwen3_5::DFlashPrefillIngress* dflash_prefill_host_ingress = nullptr;
    // Set by the pipelined prefill path: recorded after each host-to-device ingress copy so the
    // host does not overwrite its pinned ingress slot while that copy is still pending.
    CudaCompletionEvent* dflash_prefill_ingress_copied = nullptr;
    std::int32_t rope_delta                                    = 0;
    CudaEventTimer* prefill_gpu_timer                          = nullptr;
    // Set when this request asked for the first token's log-probabilities.
    const LogprobsOutput* logprobs = nullptr;
    // A Host restore still landing: one event per full-attention layer, waited by the next layer
    // pass just before that layer. Empty when the lane's KV is already resident.
    std::span<const cudaEvent_t> layer_ready;
    // A checkpoint inside the chunk that does not end it (TextContext::set_prefill_state_split):
    // its absolute frontier, -1 for none, and the state slot it is written to.
    std::int64_t state_split_frontier                          = -1;
    std::int32_t state_split_slot                              = 0;
    // Positions the GDN layers decompose the chunk at besides the checkpoint (the rewrite
    // execution frontiers a split prompt would have ended its calls at).
    std::span<const std::uint32_t> state_split_boundaries{};
};

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    qwen3_5::OrdinaryDecodeState& frame;
    const qwen3_5::OrdinaryDecodeIngress& host_ingress;
    qwen3_5::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::int32_t lookup_width = 0;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    const qwen3_5::PagedKVCache& mtp_cache;
    qwen3_5::MtpDecodeState& frame;
    const qwen3_5::MtpDecodeIngress& host_ingress;
    qwen3_5::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
};

// A plain round of an MTP Program (a batch width that drafts nothing): the ordinary decode step,
// then the MTP head over each row's sampled token, so its cache stays complete for later drafting
// rounds. The MTP frame supplies each row's MTP KV row and a valid count of one.
struct MtpPlainBatchContext {
    OrdinaryBatchContext ordinary;
    const qwen3_5::PagedKVCache& mtp_cache;
    qwen3_5::MtpDecodeState& mtp_frame;
    const qwen3_5::MtpDecodeIngress& mtp_host_ingress;
};

struct DFlashBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    DFlashPersistentState& dflash;
    qwen3_5::DFlashDecodeState& frame;
    const qwen3_5::DFlashDecodeIngress& host_ingress;
    qwen3_5::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::span<TokenId> host_drafts;
    CudaCompletionEvent& drafts_ready;
    // An n-gram copy round: the rows flagged in the ingress verify their copies as one-hot
    // proposals. At batch one the draft model does not run; above it the draft model proposes its
    // own `neural_drafts` for every row and a flagged row's copy replaces them. Context catch-up
    // always runs.
    bool copy_round             = false;
    std::uint32_t neural_drafts = 0;
};

struct DFlashAppendContext {
    ExecutionCore execution;
    DFlashPersistentState& dflash;
};

struct MtpCausalAttentionEnvelopes {
    ops::CausalAttentionExecutionEnvelope target_verify;
    ops::CausalAttentionExecutionEnvelope batch;
    std::array<ops::CausalAttentionExecutionEnvelope, kMtpDecodeMaximumDrafts - 1> ar;
};

struct DFlashEnvelopes {
    ops::SlidingWindowAttentionExecutionEnvelope local;
    ops::ContextAttentionExecutionEnvelope full;
    ops::KVCacheAppendPrefixExecutionEnvelope append;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor target_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    // Relaxed drafting's per-row count, or empty: no data selects the exact acceptance instances.
    Tensor relaxed_kept;
    Tensor selected_hidden;
    const GdnReplayRecords* replay_records = nullptr;
    const ops::SamplingConfig* sampling    = nullptr;
    DFlashFeatureSink* feature_sink        = nullptr;
};

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent);
void target_verify_forward(ExecutionCore&, TextContext&, TargetVerifyFrameView,
                           ops::CausalAttentionExecutionEnvelope);
void target_accept(ExecutionCore&, Tensor& continuation_hidden_store, TargetVerifyFrameView);

// `rope_positions`: the prompt's axis-0 RoPE positions, or empty for slot + rope_delta.
[[nodiscard]] PrefillChunkResult
prefill_text_chunk(PrefillContext& state, std::span<const TokenId> ids,
                   std::uint32_t nominal_length, std::optional<std::uint32_t> split_frontier,
                   bool finalize_at_end,
                   PrefillSliceState* slice                     = nullptr,
                   std::span<const std::int32_t> rope_positions = {});

// One sequence of prefill_text_batch: its prefill context (as for prefill_text_chunk, without
// logprobs, a DFlash sink or a GPU timer), the call's tokens from state->text_kv_base on, and its
// own window of the Program's prefill hidden buffer.
struct PrefillBatchRequest {
    PrefillContext* state = nullptr;
    std::span<const TokenId> ids;
    std::uint32_t length = 0;
    std::optional<std::uint32_t> split_frontier;
    bool finalize_at_end = false;
    Tensor prefill_hidden;
    std::int32_t kv_table_row = 0;
    std::int32_t backend_kv_table_row = -1; // the MTP KV row; -1 without one
    TokenId* host_token       = nullptr;
    TokenId* host_drafts      = nullptr;
};

// Several sequences' text prefill calls as one pass over the layers (TextContext::prefill_batch).
[[nodiscard]] runtime::ExecutionTiming prefill_text_batch(std::span<PrefillBatchRequest> members);

[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                         VisionPrefillSession& vision, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> split_frontier, bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    std::int32_t position         = 0;
    std::array<std::int32_t, 3> rope_position{};
};

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose);
void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding = nullptr);
void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge);

// Executes one exact-B ordinary decode traversal. All request rows enter through the stable
// ordinary ingress, share one model schedule, publish continuation hidden by selector, and leave
// through one compact egress transfer.
void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable);

// Executes one exact-B MTP verification/alignment/proposal transaction. Each row may carry a
// different current and next proposal extent while the model traversal remains batched.
enum class SpeculativePhase { Forward, Finish };

// `k` drafts are verified (state.frame is viewed at k, MtpDecodeState::verification_view) and
// `proposal_k` proposed for the next round; they differ in an n-gram copy round.
void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              std::uint32_t proposal_k, MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition, SpeculativePhase phase);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                      std::uint32_t proposal_k, MtpCausalAttentionEnvelopes envelopes,
                      DecodeGraphExecutable* executable, SpeculativePhase phase);

void capture_mtp_plain_decode_batch(MtpPlainBatchContext& state, std::int32_t batch_size,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    DecodeGraphDefinition& definition);
void mtp_plain_decode_batch(MtpPlainBatchContext& state, std::int32_t batch_size,
                            ops::CausalAttentionExecutionEnvelope envelope,
                            DecodeGraphExecutable* executable);

[[nodiscard]] DFlashFeatureSink
dflash_feature_sink(PrefillContext& state, DFlashFeatureSink::PrefillConsumer consume_prefill = {},
                    std::uint32_t prefill_slot = 0, std::uint32_t initial_captured_mask = 0);
void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition, SpeculativePhase phase);
void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable, SpeculativePhase phase);

} // namespace ninfer::models::qwen3_5::execution
