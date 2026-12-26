#pragma once
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/execution/state_cuts.h"


#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/sparse_moe.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/execution/stage_runtime.h"
#include "ninfer/ops/lora.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

using Phase = qwen3_5::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

struct NullTap {
    static constexpr bool enabled = false;
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
    // A sliced chunk that has run some of its layers and not yet all: nothing is processed, and
    // the next call with the same PrefillSliceState runs the next slice.
    bool partial = false;
    runtime::ExecutionTiming timing;
};

// One text prefill chunk run as `count` slices of consecutive layers, so work for other lanes can
// run between them. The first slice embeds the chunk, the last takes the final norm, the head, the
// sampler and the MTP tail, and between slices the residual stream waits in
// `prefill_hidden` (which no layer touches: only the tail writes it). Everything else a slice reads
// is rebuilt at its start (positions, the control tensors the layers read), because a decode round
// in between reuses the workspace. The Program owns the state between calls. Nothing else may use
// `prefill_hidden` while a chunk is part-way: the Engine finishes the chunk before it runs a replay
// or a forced-token control batch, the only other writers.
struct PrefillSliceState {
    std::uint32_t count = 1; // slices per chunk; 1 runs the chunk whole
    std::uint32_t index = 0; // the next slice to run
    // GPU time of the slices run so far, each measured on its own so that the sibling decode
    // rounds queued between slice calls are not counted as prefill.
    std::uint64_t gpu_ns = 0;
};

// One chunk of a pipelined multi-stage prefill: its forward work (stage 0 and every later stage,
// ending with the last stage's feature transfer and, for the chunk that ends the prompt, its
// residual) is enqueued without rank 0's return/feature post work; finish_prefill_pipeline enqueues
// that post work later, so stage 0 of the next chunk can overlap the current chunk's last stage.
struct PrefillPipelineRecord {
    std::uint32_t slot          = 0; // StageLink slot the chunk's transfers use
    std::uint32_t sink_slot     = 0; // DFlash prefill sink slot (0 or 1)
    std::uint32_t tokens        = 0; // chunk width
    std::uint32_t text_base     = 0; // chunk's first KV slot
    std::uint32_t captured_mask = 0; // DFlash tap layers captured by the forward half
    bool returns_residual       = false; // last stage sends the residual back to rank 0
    bool dflash                 = false;
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    using PrefillConsumer         = std::function<void(const Tensor&, const Tensor&, bool)>;

    Tensor features;
    Tensor positions;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const std::uint32_t> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    // Stages the chunk positions into the sink without checking the layer mask yet: the staged
    // prefill pipeline does this in its forward half, before the later stages' taps are captured.
    void stage_positions(const Tensor& source, cudaStream_t stream);
    // Asserts every tap layer was captured (the check capture_positions also makes).
    void verify_captured() const;
    void consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint);
};

// The lossy-prefill scout's device scratch (docs/maintainer/lossy-long-prefill.md, "Scout pass").
// The Program owns it; TextContext::scout_chunk fills it.
struct ScoutScratch {
    Tensor filter_keys;  // BF16 [head_dim, kv_heads, capacity], rows [0, |U|)
    Tensor last_queries; // BF16 [head_dim, q_heads, query_rows]
    Tensor scores;       // F32 [capacity]
    // The int4 scout's layers [0, filter_layer] (scout_a4_layers); empty runs the int8 scout on
    // the model's own parameters. Only scout_chunk reads them.
    std::span<const BlockParameters> a4_layers;
};

class VisionPrefillSession;
class NumericTripwire;
struct LoraBlock; // execution/lora.h

class TextContext {
public:
    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
        // Axis-0 RoPE positions over the whole prompt (at least begin + the chunk's tokens). Empty
        // means slot + rope_delta. Text only, so layer slices stay allowed.
        std::span<const std::int32_t> rope_positions;
    };

    TextContext(DeviceContext& ctx, const execution::Parameters& weights, WorkspaceArena& work,
                qwen3_5::PagedKVCacheView kv, LinearAttentionStatePool* state,
                qwen3_5::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                qwen3_5::PagedKVCacheView mtp_kv           = qwen3_5::PagedKVCacheView(),
                const qwen3_5::PagedKVCache* batch_text_kv = nullptr,
                const qwen3_5::PagedKVCache* batch_mtp_kv  = nullptr);
    ~TextContext();

    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const LinearParameters* weight, const std::int32_t* ids,
                           int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_rope_delta(std::int32_t delta) noexcept { rope_delta_ = delta; }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    // When set, a prefill chunk that samples the first token also writes that token's
    // log-probabilities here, from the same logits.
    void set_logprobs(const LogprobsOutput* output) noexcept { logprobs_ = output; }

    // Present when the model is split over several devices; see StageRuntime.
    void set_stage_runtime(StageRuntime* runtime) noexcept { stage_runtime_ = runtime; }

    // Debug probes for NaN/Inf/overflow (--numeric-tripwire). Null, the default, launches nothing.
    void set_lookup_verification() noexcept { lookup_verification_ = true; }
    void set_tripwire(NumericTripwire* tripwire) noexcept { tripwire_ = tripwire; }
    // A verification batch over a draft tree (ninfer/ops/draft_tree.h): the ancestor masks I64
    // [W,B] its attention applies; null for the sequential block.
    void set_tree_masks(const Tensor* masks) noexcept { active_tree_masks_ = masks; }

    // The control vector of each sequence row of the next target passes (Parameters::steering):
    // device I32 [R], a set or -1, with a pass's T columns grouped into R rows of T / R
    // consecutive columns (a prefill chunk is one row; a decode or verification round has one row
    // per sequence). The kernels read it from device memory, so a captured graph sees each replay's
    // selection. Unset (no data), or a model without vectors, launches no steering at all.
    void set_steering(const Tensor& rows) noexcept { steering_rows_ = rows; }

    void set_prefill_gpu_timer(CudaEventTimer* timer) noexcept { prefill_gpu_timer_ = timer; }

    // The LoRA adapter slot of each sequence of the next target passes (Parameters::lora): a
    // prefill chunk is one row; a decode or verify batch is one row per sequence, in batch order.
    // Unset, or a model without adapters, runs no LoRA work at all. A host selection (prefill) is
    // passed to the kernels by value and skips every site its adapters leave alone. A device
    // selection (lora_round_columns: a decode round's ingress) is read by the kernels, so a graph
    // captured with it serves any selection; it runs every site some loaded adapter adapts, and
    // the adapted FFN route wherever one adapts the FFN, for all rows of the pass.
    void set_lora(const ops::LoraColumns& columns) noexcept { lora_ = columns; }

    // One event per full-attention layer (compact index) of a Host restore still landing. The next
    // layer pass waits for each one just before that layer's attention; later passes are
    // stream-ordered behind it.
    void set_layer_ready(std::span<const cudaEvent_t> events) noexcept { layer_ready_ = events; }

    void set_prefill_split_frontier(std::int64_t position) noexcept {
        prefill_split_frontier_ = position;
    }

    // A checkpoint inside the next prefill chunk without ending the chunk there: at absolute
    // position `position` the GDN layers write their conv and recurrent state into state slot
    // `slot` and go on from it, the remaining columns publishing to the destination slot as usual;
    // the hidden state of the column before `position` goes to the rewrite checkpoint hidden
    // output. `boundaries` (absolute, ascending) are further positions where the GDN layers
    // decompose the chunk without a checkpoint -- the rewrite execution frontiers the separate
    // calls would have ended at. Every stateful step is the one the split calls would run; the
    // projections run once over the whole chunk. -1 (the default, reset after each chunk) is off.
    // The span must outlive the next prefill_chunk call.
    void set_prefill_state_split(std::int64_t position, std::int32_t slot,
                                 std::span<const std::uint32_t> boundaries = {}) noexcept {
        prefill_state_split_frontier_   = position;
        prefill_state_split_slot_       = slot;
        prefill_state_split_boundaries_ = boundaries;
    }

    // Runs the next prefill chunk in slices (PrefillSliceState). Text-only, single-device chunks
    // only; any other chunk runs whole whatever this holds.
    void set_prefill_slice(PrefillSliceState* slice) noexcept { prefill_slice_ = slice; }

    void set_rewrite_checkpoint_hidden_output(Tensor* output) noexcept {
        rewrite_checkpoint_hidden_output_ = output;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    void set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot);
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);

    [[nodiscard]] const LinearParameters* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    // `rope_positions` is the whole prompt's axis-0 RoPE positions (text positions are equal on
    // every axis). Empty means slot + rope_delta. A lossy prompt keeps its tokens at their
    // original, gapped positions while its KV slots stay contiguous, so it passes them here.
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(std::span<const int> full_ids, std::uint32_t begin, std::uint32_t nominal_length,
                  bool finalize_at_end, std::span<const std::int32_t> rope_positions = {});
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(std::span<const int> full_ids, std::uint32_t begin, std::uint32_t nominal_length,
                  bool finalize_at_end, DFlashFeatureSink& sink,
                  std::span<const std::int32_t> rope_positions = {});
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen3_5::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   VisionPrefillSession& vision,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    // Staged prefill pipeline: enqueue this chunk's forward work (embedding, all stages, taps and
    // the last stage's feature transfer and optional residual send) without rank 0's return/feature
    // post work, then complete it later with finish_prefill_pipeline.
    [[nodiscard]] PrefillChunkResult
    prefill_chunk_pipelined(std::span<const int> full_ids, std::uint32_t begin,
                            std::uint32_t nominal_length, PrefillPipelineRecord& record,
                            std::span<const std::int32_t> rope_positions = {});
    [[nodiscard]] PrefillChunkResult
    prefill_chunk_pipelined(std::span<const int> full_ids, std::uint32_t begin,
                            std::uint32_t nominal_length, DFlashFeatureSink& sink,
                            PrefillPipelineRecord& record,
                            std::span<const std::int32_t> rope_positions = {});
    [[nodiscard]] PrefillChunkResult finish_prefill_pipeline(PrefillPipelineRecord& record,
                                                             bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult finish_prefill_pipeline(DFlashFeatureSink& sink,
                                                             PrefillPipelineRecord& record,
                                                             bool finalize_at_end);
    // One lossy-prefill scout chunk over prompt.token_ids[begin, begin + len) (at most the prefill
    // chunk; the result says how many ran). Runs layers [0, filter_layer) as an ordinary text
    // prefill does: their KV is written to the sequence's own pages at slots begin.., their GDN
    // states advance from the slots set_linear_state_slots names. At the filter layer it runs only
    // the input norm, the attention input projection, the q/k norms and RoPE, and writes the K rows
    // to scratch.filter_keys at [begin - u_begin, +len) and the rows that fall in the prompt's last
    // min(query_rows, |U|) tokens to scratch.last_queries. A chunk that ends the prompt then runs
    // attention_key_mass into scratch.scores[0, |U|) and reports `finalized`. No DFlash tap, no MTP
    // alignment, no final norm or LM head, no layer slices; prefill_hidden and the round's logits
    // and token are not touched. The context's text_kv_base must be `begin`.
    [[nodiscard]] PrefillChunkResult scout_chunk(const TextPrefill& prompt, std::uint32_t u_begin,
                                                 std::uint32_t begin, std::uint32_t len,
                                                 std::uint32_t filter_layer,
                                                 ScoutScratch& scratch);
    // One sequence of a batched prefill call (prefill_batch). `card` is configured exactly as its
    // own prefill_chunk call would be (its KV views, state slots, sampling, MTP extent, rope delta,
    // split frontiers, restore events), with its own prefill_hidden window of at least `length`
    // columns. The call runs prompt_ids[card's text_kv_base, + length): text only, at slot +
    // rope_delta positions, ending at or before the card's split frontier.
    struct PrefillBatchMember {
        TextContext* card = nullptr;
        std::span<const int> prompt_ids;
        std::uint32_t length         = 0;
        bool finalize_at_end         = false;
        std::int32_t kv_table_row    = 0;
        // The member's MTP (backend) KV row, or -1 without one. The round's io_ holds one such row
        // for every card, so the MTP prompt tail sets it before each member's turn.
        std::int32_t backend_kv_table_row = -1;
        // Pinned host destinations, filled when the call has synchronized: the sampled token (a
        // finalizing member) and the card's MTP proposal extent of drafts (one with MTP).
        std::int32_t* host_token  = nullptr;
        std::int32_t* host_drafts = nullptr;
    };

    // Several sequences' prefill chunks as one pass over the layers. Each layer runs every
    // member's mixer (attention or GDN, its projections included) on that member's columns with
    // its own card, which is the single-sequence code at the member's width, then the layer's FFN
    // once over all members' columns, so the FFN weights (on a MoE model, most of a layer's bytes)
    // are read once for the batch instead of once per sequence. Each member then takes its own
    // final norm, head, sample and MTP prompt alignment, as its solo call does.
    //
    // The FFN's arithmetic on a column does not depend on the other columns in exact arithmetic,
    // but its kernels choose their routes (and so their rounding) by total width: a member's
    // result matches its solo call to rounding, not bit for bit. The members share the first
    // card's device, workspace, parameters and round buffers; their total length fits one prefill
    // chunk. No layer slices, pipeline stages, DFlash feature tap, LoRA, control vectors, logprobs,
    // vision or explicit RoPE positions. Returns the call's timing, which every member reports.
    [[nodiscard]] static runtime::ExecutionTiming
    prefill_batch(std::span<const PrefillBatchMember> members);

    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_source_slots,
                               const Tensor& linear_state_destination_slots,
                               ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                               Tensor& logits);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens, DFlashFeatureSink& sink);
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  Tensor& mtp_hidden);
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens);
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::CausalAttentionExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
private:
    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    // The attention input of one full-attention layer for the residual `x`: input norm, the
    // fused Q/gate/K/V projection, the q/k norms and RoPE at the active positions. The tensors are
    // workspace views allocated in the caller's scope.
    struct AttentionInputs {
        Tensor gate; // [query_width, T]
        Tensor value;
        Tensor query; // normalized, rotated [head_dim, q_heads, T]
        Tensor key;   // normalized, rotated [head_dim, kv_heads, T]
        Tensor attention; // the attention output's workspace root [query_width, T]
        Tensor output;    // Glimmer: the output projection's root [hidden, T], normed before the residual
    };
    // `prefill` marks a prefill-phase call (ops::prefill_phase_policy for the input projection).
    // `layer` is the text layer (Glimmer rotates only its sliding layers; Qwen3.5 ignores it).
    [[nodiscard]] AttentionInputs attention_inputs(const BlockParameters& weights, Tensor& x,
                                                   bool prefill = false, int layer = -1);
    void attn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase);
    void gdn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase);
    // attn_mix in its three stages, which prefill_batch runs apart: the inputs and the output
    // work column by column, so one call covers every member; the core attends one sequence's
    // columns (this card's bindings) to its own cache. `a` is the core's output [head_dim,
    // q_heads, T], which attention_output gates, projects and adds to the residual `x`.
    // Return true when the merge consumed the gate before the output projection.
    bool attention_core(int index, Tensor query, Tensor key, Tensor value, Tensor a,
                        const Tensor* gate = nullptr);
    // attention_core's causal attention over the cache, without value centring.
    bool attention_core_cached(int index, Tensor query, Tensor key, Tensor value, Tensor a, int T,
                               const Tensor* gate);
    void attention_output(const BlockParameters& weights, Tensor gate, Tensor a, Tensor& x,
                          Phase phase, Tensor output = Tensor{});
    // Glimmer (docs/maintainer/glimmer-model.md): the weightless norm after the embedding gather, the
    // attention scale (qk_scale_factor / sqrt(head_dim)) and window of a layer, and the FFN with its
    // output norm joining the residual.
    void glimmer_embedding_norm(Tensor& x, cudaStream_t stream) const;
    [[nodiscard]] float attention_scale() const;
    [[nodiscard]] std::uint32_t attention_window(int layer) const;
    // `next_input_norm` is the next layer's input norm when that layer runs next in this loop: the FFN's
    // post-norm then also writes its pre-norm into glimmer_hidden_ (null: the residual add alone).
    void glimmer_mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase, const Tensor* next_input_norm);
    // The Glimmer layer loop's normed hidden (workspace::glimmer_layer_hidden), set for the length of a loop,
    // and whether it already holds the next attention's input norm of the current residual.
    Tensor glimmer_hidden_{};
    bool glimmer_hidden_normed_ = false;
    class GlimmerLoop {
    public:
        GlimmerLoop(TextContext& text, WorkspaceArena& work, std::int32_t tokens);
        ~GlimmerLoop();
        GlimmerLoop(const GlimmerLoop&)            = delete;
        GlimmerLoop& operator=(const GlimmerLoop&) = delete;

    private:
        TextContext& text_;
        WorkspaceArena::Scope scope_;
    };
    // Glimmer: the next layer's input norm if the FFN of `layer` may write its pre-norm (the next layer runs
    // next in this loop, and no control vector edits the residual in between); null otherwise.
    [[nodiscard]] const Tensor* glimmer_next_input_norm(std::uint32_t layer, std::uint32_t run_end) const;
    // A prefill or decode gdn_mix in the same three stages: gdn_columns runs the input norm, the
    // gates and the projections over every column; gdn_sequence runs this card's convolution and
    // recurrence over its own columns (its state slots and checkpoint cuts); gdn_output runs the
    // gated norm and the output projection. The tensors are workspace views in the caller's scope.
    struct GdnColumns {
        Tensor g;      // [v_heads, T] FP32
        Tensor beta;   // [v_heads, T] FP32
        Tensor qkv;    // the projection before the convolution [conv_channels, T]
        Tensor query;  // the convolution's outputs [key_width, T]
        Tensor key;
        Tensor value;  // [value_width, T]
        Tensor gate;   // z [v_head_dim, v_heads, T]
        Tensor output; // the recurrence's output [v_head_dim, v_heads, T]
        // Columns [first, first + count): one member's share of a batched call.
        [[nodiscard]] GdnColumns slice(std::int32_t first, std::int32_t count) const;
    };
    [[nodiscard]] GdnColumns gdn_columns(const BlockParameters& weights, const Tensor& x,
                                         Phase phase);
    void gdn_sequence(const GdnParameters& parameters, int index, GdnColumns& columns);
    void gdn_output(const BlockParameters& weights, Tensor output, Tensor gate, Tensor& x,
                    int index, Phase phase);
    void mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                  const ops::SparseMoeHints& hints, const Tensor* glimmer_next_input_norm = nullptr);
    [[nodiscard]] ops::SparseMoeHints next_projection_hints(int layer) const;
    void run_layers(Tensor& x, Phase phase);
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    // The layers one stage owns, on the device that stage's context is currently bound to.
    // `first`/`last` (stage-relative defaults: the whole stage) run only layers [first, last).
    template <class Tap>
    void run_stage_layers(std::size_t stage, Tensor& x, Phase phase, Tap& tap,
                          std::uint32_t first = UINT32_MAX, std::uint32_t last = UINT32_MAX);
    // The whole layer stack across pipeline stages, ending with the residual back on rank 0. A
    // feature tap receives every layer it names, wherever that layer ran.
    // `defer_tail` leaves the rank-0 return and feature post work for finish_staged_tail;
    // `return_residual` says whether the last stage sends the residual back (`slot_out` receives
    // the StageLink slot the pass used).
    template <class Tap>
    void run_staged(Tensor& x, Phase phase, Tap& tap, bool defer_tail = false,
                    bool return_residual = true, std::uint32_t* slot_out = nullptr);
    // The post half of a staged pass enqueued with defer_tail: the optional residual return and
    // the later stages' feature blocks, captured into `tap`.
    template <class Tap>
    void finish_staged_tail(Tensor* residual, Tap& tap, std::uint32_t slot, bool return_residual);
    // The Linear Attention state pool holding GDN layer `layer`, and its index within that pool.
    struct GdnStateRef {
        LinearAttentionStatePool* pool;
        std::uint32_t local;
    };
    [[nodiscard]] GdnStateRef gdn_state(std::uint32_t layer) const;
    // The shard holding GDN layer `layer` and the layer's index within it.
    struct GdnShard {
        std::size_t shard;
        std::uint32_t local;
    };
    [[nodiscard]] GdnShard gdn_shard(std::uint32_t layer) const;
    // ReplaySSM record storage for GDN layer `layer`, from the shard that holds it.
    [[nodiscard]] GdnReplayRecordLayer replay_layer(std::uint32_t layer, std::int32_t batch) const;
    template <class Tap>
    void target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                  const Tensor& rope_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows,
                                  const Tensor& linear_state_source_slots,
                                  ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                                  Tensor& logits, Tensor& target_tokens, Tap& tap);

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);
    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                          const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::CausalAttentionExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* logits, Tensor* draft_token);
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens);
    // A prompt's last column: the head over `last_hidden` [hidden, 1], the first token sampled (or
    // argmaxed) into io_.token at absolute position `position`, with its log-probabilities when
    // asked for; io_.pos and io_.rope_pos are left at that position.
    void sample_prompt_end(const Tensor& last_hidden, std::int32_t position);
    // A prefill chunk's MTP prompt alignment: the MTP layer's KV over the chunk and, for the
    // prompt's last chunk with a proposal extent, its first drafts into io_.mtp->draft_tokens
    // (the first from the chunk's last column, the rest autoregressively from `end_position`).
    void mtp_prompt_tail(const Tensor& mtp_ids, const Tensor& hidden,
                         const Tensor* input_embeddings, const Tensor& positions,
                         const Tensor& rope_positions,
                         ops::CausalAttentionExecutionEnvelope envelope, bool is_last,
                         std::int32_t end_position);
    // The chunk-local cuts of the card's state split (set_prefill_state_split) for a chunk of
    // `length` columns from absolute `chunk_begin`: sets active_state_split_column_ and the cuts.
    void bind_state_split(std::int64_t chunk_begin, std::int32_t length);

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end,
                 PrefillPipelineRecord* pipeline = nullptr);
    template <class Tap>
    [[nodiscard]] PrefillChunkResult finish_prefill_pipeline_impl(Tap& tap,
                                                                  PrefillPipelineRecord& record,
                                                                  bool finalize_at_end);
    DeviceContext& ctx_;
    const Parameters& parameters_;
    const TextConfig& config_;
    WorkspaceArena& work_;
    qwen3_5::PagedKVCacheView kv_;
    qwen3_5::PagedKVCacheView mtp_kv_;
    const qwen3_5::PagedKVCache* batch_text_kv_ = nullptr;
    const qwen3_5::PagedKVCache* batch_mtp_kv_  = nullptr;
    LinearAttentionStatePool* state_; // null without Linear Attention layers
    qwen3_5::RoundState& io_;
    Tensor& prefill_hidden_;
    // Borrowed from Program; every measured chunk retires before this pair is reused.
    CudaEventTimer* prefill_gpu_timer_ = nullptr;
    std::span<const cudaEvent_t> layer_ready_;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                                          = nullptr;
    const Tensor* active_rope_positions_                                           = nullptr;
    const Tensor* active_kv_table_rows_                                            = nullptr;
    const Tensor* active_linear_state_source_slots_                                = nullptr;
    const Tensor* active_linear_state_destination_slots_                           = nullptr;
    const Tensor* active_valid_columns_                                            = nullptr;
    const Tensor* active_tree_masks_                                               = nullptr;
    const Tensor* active_backend_kv_table_rows_                                    = nullptr;
    const ops::CausalAttentionExecutionEnvelope* active_causal_attention_envelope_ = nullptr;
    std::int32_t active_sequence_batch_                                            = 0;
    std::int32_t active_sequence_width_                                            = 0;
    std::int32_t rope_delta_                                                       = 0;
    std::int32_t linear_state_source_slot_                                         = 0;
    std::int32_t linear_state_destination_slot_                                    = 0;
    GdnStateAction gdn_state_action_          = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_   = nullptr;
    std::int64_t prefill_split_frontier_      = -1;
    std::int64_t prefill_state_split_frontier_ = -1;
    std::int32_t prefill_state_split_slot_     = 0;
    std::span<const std::uint32_t> prefill_state_split_boundaries_{};
    // The current prefill chunk's checkpoint column, -1 when none (set_prefill_state_split), and
    // every column the GDN layers decompose it at (the checkpoint's and the boundaries', ascending;
    // prefill_state_cuts). The vector keeps its capacity between chunks.
    std::int32_t active_state_split_column_ = -1;
    std::vector<std::int32_t> active_state_cuts_;
    std::int32_t active_state_cut_count_ = 0;
    // Calls fn(first, count, from_split, into_split, from_source) for each piece of a T-column chunk
    // between the active state cuts: the first piece reads the source state, a piece ending at the
    // checkpoint column writes the checkpoint's slot, the next one reads it, and every other piece
    // reads and writes the destination.
    template <typename Fn>
    void for_each_state_piece(std::int32_t T, Fn&& fn) const {
        std::int32_t first    = 0;
        bool from_split       = false;
        for (std::int32_t i = 0; i <= active_state_cut_count_; ++i) {
            const std::int32_t end =
                i < active_state_cut_count_ ? active_state_cuts_[static_cast<std::size_t>(i)] : T;
            const bool into_split = end == active_state_split_column_;
            fn(first, end - first, from_split, into_split, first == 0);
            from_split = into_split;
            first      = end;
        }
    }
    // The int4 scout's layer parameters while scout_chunk runs (ScoutScratch::a4_layers); empty
    // everywhere else, so every other pass reads the model's own parameters.
    std::span<const BlockParameters> scout_layers_{};
    // set_lora's selection, and the text layer the current mixer / FFN call belongs to.
    ops::LoraColumns lora_{};
    std::uint32_t lora_layer_ = 0;
    // The LoRA block of lora_layer_ when this pass applies an adapter, else null; and the column
    // map of a T-column call.
    [[nodiscard]] const LoraBlock* lora_block() const;
    [[nodiscard]] ops::LoraColumns lora_columns(std::int32_t columns) const;
    // set_steering's selection.
    Tensor steering_rows_{};
    PrefillSliceState* prefill_slice_         = nullptr;
    Tensor* rewrite_checkpoint_hidden_output_ = nullptr;
    std::uint32_t mtp_proposal_extent_        = 0;

    const TokenEmbedding* embed_                = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const LinearParameters* lm_head_            = nullptr;
    const LinearParameters* proposal_head_      = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    const LogprobsOutput* logprobs_             = nullptr;
    const MtpParameters* mtp_                   = nullptr;
    StageRuntime* stage_runtime_                = nullptr;
    bool lookup_verification_                   = false;
    NumericTripwire* tripwire_                  = nullptr;
};

} // namespace ninfer::models::qwen3_5::execution
