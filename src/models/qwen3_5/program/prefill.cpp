#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/execution/linear.h"
#include "core/device.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/top_logprobs.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

DFlashFeatureSink make_dflash_prefill_sink(PrefillContext& state, std::uint32_t prefill_slot = 0,
                                           std::uint32_t initial_captured_mask = 0) {
    if (!state.execution.io.dflash_prefill || state.dflash_prefill_host_ingress == nullptr) {
        throw std::logic_error("DFlash prefill controls are unavailable");
    }
    return dflash_feature_sink(
        state,
        [&state](const Tensor& features, const Tensor& positions, bool rewrite_checkpoint) {
            auto& frame = *state.execution.io.dflash_prefill;
            // A deferred append's pinned ingress slot may still be read by an earlier chunk's
            // host-to-device copy; wait for that copy before overwriting it.
            if (state.dflash_prefill_ingress_copied != nullptr &&
                !state.dflash_prefill_ingress_copied->ready()) {
                state.dflash_prefill_ingress_copied->synchronize();
            }
            // Target execution and draft append use the same chunk bindings. Decode may have
            // used another compact row, or a checkpoint may have forked the destination slot.
            *state.dflash_prefill_host_ingress = {
                .append_count           = features.ne[1],
                .state_destination_slot = state.state_destination_slot,
                .full_kv_table_row      = state.dflash_kv_table_row,
            };
            CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, state.dflash_prefill_host_ingress,
                                       sizeof(qwen3_5::DFlashPrefillIngress),
                                       cudaMemcpyHostToDevice, state.execution.device.stream));
            if (state.dflash_prefill_ingress_copied != nullptr) {
                state.dflash_prefill_ingress_copied->record(state.execution.device.stream);
            }
            const auto exact = static_cast<std::uint32_t>(features.ne[1]);
            dflash_append_context(state, features, positions, frame.append_count,
                                  frame.state_destination_slot, frame.full_kv_table_row,
                                  {exact, exact});
            (void)rewrite_checkpoint;
        },
        prefill_slot, initial_captured_mask);
}

} // namespace

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent) {
    card.set_stage_runtime(execution.stages);
    card.set_lora(execution.lora);
    card.set_steering(execution.steering);
    card.set_sampling(sampling);
    card.set_linear_state_slots(state_source_slot, state_destination_slot);
    card.set_gdn_state_action(GdnStateAction::UpdateInPlace, nullptr);
    card.set_mtp_proposal_extent(mtp_proposal_extent);
    if (execution.proposal_head == ProposalHead::Full) {
        card.set_proposal_head(nullptr, nullptr, 0);
        return;
    }
    if (card.proposal_head() == nullptr || card.proposal_head_n() <= 0) {
        throw std::runtime_error("optimized proposal head is unavailable");
    }
}

PrefillChunkResult prefill_text_chunk(PrefillContext& state, std::span<const TokenId> ids,
                                      std::uint32_t nominal_length,
                                      std::optional<std::uint32_t> split_frontier,
                                      bool finalize_at_end, PrefillSliceState* slice,
                                      std::span<const std::int32_t> rope_positions) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_prefill_gpu_timer(state.prefill_gpu_timer);
    card.set_logprobs(state.logprobs);
    card.set_rope_delta(state.rope_delta);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    card.set_prefill_state_split(state.state_split_frontier, state.state_split_slot,
                                 state.state_split_boundaries);
    card.set_layer_ready(state.layer_ready);
    card.set_prefill_slice(slice);
    const std::span<const int> prompt(ids.data(), ids.size());
    if (state.dflash != nullptr) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end,
                                  sink, rope_positions);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end,
                              rope_positions);
}

// Forward half of one chunk of a pipelined multi-stage prefill (see PrefillPipelineRecord).
PrefillChunkResult prefill_text_chunk_pipelined(PrefillContext& state, std::span<const TokenId> ids,
                                                std::uint32_t nominal_length,
                                                bool returns_residual, std::uint32_t sink_slot,
                                                PrefillPipelineRecord& record,
                                                std::span<const std::int32_t> rope_positions = {}) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_prefill_gpu_timer(nullptr);
    card.set_logprobs(nullptr);
    card.set_rope_delta(state.rope_delta);
    card.set_rewrite_checkpoint_hidden_output(nullptr);
    card.set_prefill_split_frontier(-1);
    card.set_prefill_state_split(-1, 0, {});
    card.set_layer_ready(state.layer_ready);
    card.set_prefill_slice(nullptr);
    record.sink_slot        = sink_slot;
    record.returns_residual = returns_residual;
    const std::span<const int> prompt(ids.data(), ids.size());
    if (state.dflash != nullptr) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state, sink_slot, 0);
        return card.prefill_chunk_pipelined(prompt, state.text_kv_base, nominal_length, sink,
                                            record, rope_positions);
    }
    return card.prefill_chunk_pipelined(prompt, state.text_kv_base, nominal_length, record,
                                        rope_positions);
}

// Finish half of one chunk of a pipelined multi-stage prefill: rank-0 feature relays and the
// DFlash context append (plus, for the chunk that ends the prompt, the residual return, the final
// norm, the sampled first token and a device synchronisation).
PrefillChunkResult prefill_text_chunk_pipeline_finish(PrefillContext& state,
                                                      PrefillPipelineRecord& record,
                                                      bool finalize_at_end,
                                                      std::span<const std::int32_t> rope_positions = {}) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_prefill_gpu_timer(finalize_at_end ? state.prefill_gpu_timer : nullptr);
    card.set_logprobs(finalize_at_end ? state.logprobs : nullptr);
    card.set_rope_delta(state.rope_delta);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(-1);
    card.set_prefill_state_split(-1, 0, {});
    card.set_layer_ready({});
    card.set_prefill_slice(nullptr);
    (void)rope_positions;
    if (record.dflash) {
        DFlashFeatureSink sink =
            make_dflash_prefill_sink(state, record.sink_slot, record.captured_mask);
        sink.active_tokens = static_cast<std::int32_t>(record.tokens);
        return card.finish_prefill_pipeline(sink, record, finalize_at_end);
    }
    return card.finish_prefill_pipeline(record, finalize_at_end);
}

runtime::ExecutionTiming prefill_text_batch(std::span<PrefillBatchRequest> members) {
    if (members.empty() || members.size() > kMaximumConcurrency) {
        throw std::invalid_argument("batched prefill needs one to eight members");
    }
    std::vector<std::unique_ptr<TextContext>> cards;
    std::vector<TextContext::PrefillBatchMember> batch;
    cards.reserve(members.size());
    batch.reserve(members.size());
    for (PrefillBatchRequest& member : members) {
        if (member.state == nullptr || member.state->dflash != nullptr ||
            member.state->logprobs != nullptr) {
            throw std::logic_error("batched prefill member has a solo-only prefill context");
        }
        PrefillContext& state = *member.state;
        auto card             = std::make_unique<TextContext>(
            state.execution.device, state.execution.parameters, state.execution.work,
            state.text_kv, state.execution.linear_attention, state.execution.io,
            member.prefill_hidden, state.execution.prefill_chunk, state.text_kv_base,
            state.mtp_kv, &state.text_cache, state.mtp_cache);
        configure_text_card(*card, state.execution, state.sampling, state.state_source_slot,
                            state.state_destination_slot, state.mtp_proposal_extent);
        card->set_rope_delta(state.rope_delta);
        card->set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
        card->set_prefill_split_frontier(
            member.split_frontier ? static_cast<std::int64_t>(*member.split_frontier) : -1);
        card->set_prefill_state_split(state.state_split_frontier, state.state_split_slot,
                                      state.state_split_boundaries);
        card->set_layer_ready(state.layer_ready);
        batch.push_back({.card            = card.get(),
                         .prompt_ids      = std::span<const int>(member.ids.data(), member.ids.size()),
                         .length          = member.length,
                         .finalize_at_end = member.finalize_at_end,
                         .kv_table_row    = member.kv_table_row,
                         .backend_kv_table_row = member.backend_kv_table_row,
                         .host_token      = member.host_token,
                         .host_drafts     = member.host_drafts});
        cards.push_back(std::move(card));
    }
    return TextContext::prefill_batch(batch);
}

PrefillChunkResult prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                                            VisionPrefillSession& vision,
                                            std::uint32_t nominal_length,
                                            std::optional<std::uint32_t> split_frontier,
                                            bool finalize_at_end) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_prefill_gpu_timer(state.prefill_gpu_timer);
    card.set_logprobs(state.logprobs);
    card.set_rope_delta(state.rope_delta);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    card.set_layer_ready(state.layer_ready);
    if (state.dflash != nullptr) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision,
                                  finalize_at_end, sink);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision, finalize_at_end);
}

void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge) {
    if (!state.mtp_kv.valid() || bridge.previous_hidden == nullptr || state.text_kv_base == 0 ||
        bridge.position < 0 ||
        static_cast<std::uint32_t>(bridge.position) + 1 != state.text_kv_base) {
        throw std::logic_error("multimodal MTP bridge does not match the reusable frontier");
    }

    Tensor bridge_token = state.execution.io.mtp->target_input_ids.slice(0, 0, 1);
    const TokenId token = prompt.token_ids[state.text_kv_base];
    CUDA_CHECK(cudaMemcpyAsync(bridge_token.data, &token, sizeof(token), cudaMemcpyHostToDevice,
                               state.execution.device.stream));

    Tensor visual_embedding;
    const Tensor* composed_embedding = nullptr;
    if (prompt.token_types[state.text_kv_base] != 0) {
        const VisionChunk chunk = vision.prepare_chunk(state.text_kv_base, 1);
        if (chunk.control == nullptr) {
            throw std::logic_error("visual MTP bridge has no encoded Vision item");
        }
        const auto& scatter = chunk.control->scatter_indices;
        const auto column   = std::lower_bound(scatter.begin(), scatter.end(),
                                               static_cast<std::int32_t>(state.text_kv_base));
        if (column == scatter.end() || *column != static_cast<std::int32_t>(state.text_kv_base) ||
            static_cast<std::uint8_t>(chunk.control->modality) !=
                prompt.token_types[state.text_kv_base]) {
            throw std::logic_error("visual MTP bridge does not match Vision scatter metadata");
        }
        visual_embedding =
            vision.bridge_column(chunk, static_cast<std::int32_t>(column - scatter.begin()));
        composed_embedding = &visual_embedding;
    }

    mtp_bridge_and_propose(state, bridge_token, *bridge.previous_hidden, bridge.position,
                           bridge.rope_position, false, composed_embedding);
}

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose) {
    if (hidden.dtype != DType::BF16 ||
        hidden.ne[0] != dimension(state.execution.parameters.model.config().text.hidden_size) ||
        hidden.ne[1] != 1 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || hidden.data == nullptr) {
        throw std::invalid_argument("sample_from_hidden requires BF16 [hidden,1]");
    }
    state.execution.work.reset();
    Tensor logits = state.execution.io.logits.slice(1, 0, 1);
    project_logits(hidden, state.execution.parameters.text.output_head,
                   state.execution.parameters.model.config().text, logits, state.execution.work,
                   state.execution.device.stream);
    CUDA_CHECK(cudaMemcpyAsync(state.execution.io.pos.data, &absolute_position,
                               sizeof(absolute_position), cudaMemcpyHostToDevice,
                               state.execution.device.stream));
    ops::sample(logits, state.execution.io.token,
                dimension(state.execution.parameters.model.resources().public_token_count),
                state.sampling, state.execution.io.pos, purpose, state.execution.work,
                state.execution.device.stream);
    if (state.logprobs != nullptr) {
        Tensor chosen       = state.logprobs->chosen;
        Tensor top_ids      = state.logprobs->top_ids;
        Tensor top_logprobs = state.logprobs->top_logprobs;
        ops::top_logprobs(
            logits, state.execution.io.token,
            dimension(state.execution.parameters.model.resources().public_token_count),
            state.logprobs->k, chosen, top_ids, top_logprobs, state.execution.device.stream);
    }
    state.execution.work.reset();
}

} // namespace ninfer::models::qwen3_5::execution

namespace ninfer::models::qwen3_5::detail {

namespace {

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token);

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token) {
    const std::size_t tokens = prompt.token_ids.size();
    if (token >= tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("MTP bridge position is outside prepared prompt metadata");
    }
    return {prompt.positions[token], prompt.positions[tokens + token],
            prompt.positions[2 * tokens + token]};
}

} // namespace

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle handle,
                                             runtime::ExecutionTiming* timing,
                                             runtime::TokenMaskProvider* masks,
                                             std::uint32_t max_tokens,
                                             std::uint32_t layer_slices) {
    if (!valid_sequence(handle)) { throw std::logic_error("prefill has a stale lane"); }
    const auto lane = ContractAccess::lane(handle).value;
    require_unit(lane, ExecutionUnitKind::Prefill);
    std::optional<LossyOutcome> declined;
    if (auto& lossy = requests[lane].lossy; lossy && requests[lane].prefill) {
        const auto& staged    = *requests[lane].prefill;
        const bool scout_busy = scout_session && scout_session->lane != lane;
        const LossyStep step  = lossy_step(lossy->phase, staged.cursor, lossy->exact_end, scout_busy);
        if (step == LossyStep::Decline) {
            // The one scout is taken: this request prefills all of U as an ordinary request.
            lossy->phase = LossyPhase::Main;
            declined     = LossyOutcome{.exact_end       = lossy->exact_end,
                                        .uncached_tokens = staged.prompt_tokens - lossy->exact_end,
                                        .kept_tokens     = staged.prompt_tokens - lossy->exact_end,
                                        .skipped         = true,
                                        .declined        = true};
        } else if (step != LossyStep::Ordinary) {
            // A scout step maps its own pages past the committed frontier and keeps them between
            // steps; settle_unit leaves them mapped while the scout runs.
            auto progress = advance_lossy_scout(lane, timing, max_tokens);
            settle_unit(lane);
            return progress;
        }
    }
    const std::uint32_t declined_prompt_tokens =
        declined ? requests[lane].prefill->prompt_tokens : 0U;
    auto& state = sequences[lane];
    prepare_capture_boundary(lane);
    const auto permit = *requests[lane].permit;
    ensure_sequence_kv_mapped(state, permit.main_frontier, permit.backend_frontier);
    set_device_i32(io.text_kv_table_row, text_kv_addresses->bound_row(state.kv->text));
    if (state.kv->backend) {
        set_device_i32(io.backend_kv_table_row,
                       backend_kv_addresses->bound_row(*state.kv->backend));
    }
    grammar_dead_positions[0] = 0;
    token_domain_faults[0]    = false;
    if (requests[lane].prefill && permit.main_frontier >= requests[lane].prefill->prompt_tokens &&
        masks && masks->constrained(0)) {
        auto& config       = static_cast<qwen3_5::PrefillRoundHost*>(round_host->data())->sampling;
        config             = requests[lane].sampling_host;
        config.mask        = fill_grammar_mask(masks, 0, {});
        Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(lane), 1);
        CUDA_CHECK(cudaMemcpyAsync(config_lane.data, &config, sizeof(config),
                                   cudaMemcpyHostToDevice, device.stream));
    }
    auto progress = wrap_prefill(lane, advance_prefill_raw(lane, timing, max_tokens, layer_slices));
    // A partial slice keeps its permit: the chunk's KV growth is mapped and its earlier layers have
    // already written into it, but the frontier only commits with the last slice. Settling now would
    // truncate those pages to the old frontier, and the next slice would remap fresh ones that the
    // earlier layers never wrote (or that a sibling took in between). Reserving the same unit again
    // while the permit is held is a no-op, so the lane simply continues.
    if (!progress.complete && !progress.partial) { settle_unit(lane); }
    if (declined) {
        progress.compacted_prompt_tokens = declined_prompt_tokens;
        progress.lossy                   = declined;
    }
    return progress;
}

runtime::PrefillStepResult
ProgramImpl::advance_prefill_raw(std::uint32_t lane, runtime::ExecutionTiming* failed_timing,
                                 std::uint32_t max_tokens, std::uint32_t layer_slices) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    return advance_prefill(active_sequence(lane), requests[lane], failed_timing, max_tokens,
                           layer_slices);
}

runtime::ExecutionTiming ProgramImpl::resolve_prefill_raw(std::uint32_t lane, bool terminal,
                                                          runtime::ExecutionTiming* failed_timing) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (requests[lane].pending.kind != PendingKind::Begin) {
        throw std::logic_error("prefill resolution requires a pending prefill token");
    }
    return resolve_non_speculative_pending(active_sequence(lane), requests[lane], 1, terminal,
                                           std::nullopt, failed_timing);
}

runtime::ExecutionTiming ProgramImpl::resolve_pending_raw(
    std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
    std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> discarded,
    std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (lanes.empty() || lanes.size() > max_concurrency || accepted_tokens.size() != lanes.size() ||
        terminal.size() != lanes.size() || discarded.size() != lanes.size() ||
        prefix_execution_splits.size() != lanes.size()) {
        throw std::invalid_argument("pending batch resolution has inconsistent membership");
    }

    // A Begin transaction: one prefill step's first token, or a batched step's (one row per member
    // that finished its prompt). Each row resolves on its own.
    const auto begin_row = [&](std::uint32_t lane) {
        return lane < max_concurrency && requests[lane].pending.kind == PendingKind::Begin;
    };
    if (begin_row(lanes.front())) {
        if (!std::all_of(lanes.begin(), lanes.end(), begin_row)) {
            throw std::logic_error("a Begin transaction mixes in another pending kind");
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (requests[lane].lifecycle != Lifecycle::Pending) {
                throw std::logic_error("prefill pending token no longer matches Program state");
            }
            if (discarded[row]) {
                if (accepted_tokens[row] != 0 || !terminal[row]) {
                    throw std::logic_error("discarded prefill pending decision is invalid");
                }
                clear_lane(active_sequence(lane), requests[lane]);
            } else {
                timing.pause();
                timing.include(resolve_non_speculative_pending(
                    active_sequence(lane), requests[lane], accepted_tokens[row], terminal[row] != 0,
                    prefix_execution_splits[row], failed_timing));
                timing.resume_post();
            }
        }
        return timing.finish();
    }

    // An ordinary batch: a Program without speculation, or an MTP Program's plain round (a batch
    // width that drafts nothing), which committed its head's cache with the round.
    const bool ordinary_batch = ((speculative_backend == SpeculativeBackend::None ||
                                  speculative_backend == SpeculativeBackend::Mtp) &&
                                 lanes.front() < max_concurrency &&
                                 requests[lanes.front()].pending.kind == PendingKind::Ordinary);
    if (ordinary_batch) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
                requests[lane].pending.kind != PendingKind::Ordinary) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
            if (discarded[row]) {
                clear_lane(active_sequence(lane), requests[lane]);
            } else {
                timing.pause();
                timing.include(resolve_non_speculative_pending(
                    active_sequence(lane), requests[lane], accepted_tokens[row], terminal[row] != 0,
                    prefix_execution_splits[row], failed_timing));
                timing.resume_post();
            }
        }
        return timing.finish();
    }

    if (has_linear_attention() && !replay_fold) {
        throw std::logic_error("speculative pending batch has no ReplaySSM records");
    }

    std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> fold_rows{};
    std::array<std::int32_t, kMaximumConcurrency> hidden_selectors{};
    bool needs_hidden_correction = false;
    // One round produced the whole batch, so its egress, frame and ReplaySSM records are laid out
    // at that round family's width.
    const std::uint32_t verify_drafts =
        lanes.front() < max_concurrency ? requests[lanes.front()].pending.verify_drafts : 0U;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
            requests[lane].pending.kind != PendingKind::Speculative ||
            requests[lane].pending.verify_drafts != verify_drafts) {
            throw std::logic_error("speculative pending batch no longer matches Program state");
        }
        const PendingCandidate& pending = requests[lane].pending;
        const SequenceState& sequence   = active_sequence(lane);
        if (sequence.execution_frontier != pending.base_E ||
            sequence.ledger_frontier != pending.base_S ||
            sequence.ledger.size() != pending.base_S ||
            sequence.prefix_identity.size() != pending.base_S ||
            sequence.prefix_digests.size() != pending.base_S ||
            sequence.text_kv_valid != pending.base_E ||
            (speculative_backend == SpeculativeBackend::Mtp &&
             sequence.mtp_kv_valid != pending.base_E) ||
            (is_masked_draft_backend(speculative_backend) &&
             sequence.dflash_context_frontier != pending.base_E)) {
            throw std::logic_error("speculative pending row is not at its recorded base");
        }
        const std::uint32_t committed = discarded[row] ? 0U : accepted_tokens[row];
        if ((discarded[row] && accepted_tokens[row] != 0) ||
            (!discarded[row] && (committed == 0 || committed > pending.produced ||
                                 (!terminal[row] && committed != pending.produced)))) {
            throw std::logic_error("speculative pending row has an invalid committed prefix");
        }
        const StateImageSelectors selectors = state_selectors(sequence);
        fold_rows[row] =
            ops::GdnReplayFoldRow{.source_state_slot      = selectors.source,
                                  .destination_state_slot = selectors.destination,
                                  .commit_columns         = static_cast<std::int32_t>(committed)};
        const bool partial_terminal =
            !discarded[row] && terminal[row] && committed < pending.produced;
        hidden_selectors[row] =
            static_cast<std::int32_t>(partial_terminal ? committed - 1U : pending.produced - 1U);
        needs_hidden_correction = needs_hidden_correction || partial_terminal;
    }

    const auto tail_started = Clock::now();
    try {
        timing.resume_submit();
        const std::span<const ops::GdnReplayFoldRow> fold_span(fold_rows.data(), lanes.size());
        // Each StateImage shard folds its own layers on the stream of the device that holds it.
        if (has_linear_attention()) {
            const RankBinding bind(device, state_images->shard(0).rank);
            round_replay_fold(verify_drafts)
                .execute(fold_span, compute_streams[state_images->shard(0).rank]);
        }
        for (std::size_t shard = 1; shard < state_images->shard_count(); ++shard) {
            const std::size_t rank = state_images->shard(shard).rank;
            const RankBinding bind(device, rank);
            extra_replay_fold[shard - 1]->execute(fold_span, compute_streams[rank]);
        }

        // Sparse acceptance reads counts. Publish only the prefix licensed by the Frontend.
        if (speculative_backend == SpeculativeBackend::DFlash2) {
            const Tensor licensed = io.dflash_decode->narrowed(verify_drafts).licensed_tokens;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (discarded[row] || !requests[lanes[row]].sampling_host.token_counts) {
                    continue;
                }
                const auto count = static_cast<std::int32_t>(accepted_tokens[row]);
                Tensor ids       = licensed.slice(1, static_cast<std::int32_t>(row), 1)
                                 .slice(0, 0, count)
                                 .view({count});
                Tensor counts =
                    token_counts.slice(1, static_cast<std::int32_t>(lanes[row]), 1)
                        .view({dimension(parameters.model.resources().public_token_count)});
                ops::increment_token_counts(ids, counts, device.stream);
            }
        }

        if (speculative_backend == SpeculativeBackend::None) {
            // A lookup round has no neural drafter or recurrent state. Only the frontend
            // knows where a stop inside the accepted prefix leaves the continuation.
            if (!discarded[0]) {
                auto hidden =
                    io.ordinary->hidden.slice(1, static_cast<int>(accepted_tokens[0] - 1), 1);
                ops::scatter(hidden, io.ordinary->state_destination_slots.slice(0, 0, 1),
                             state_images->continuation_hidden_store(), device.stream);
            }
        } else if (needs_hidden_correction) {
            const auto batch = static_cast<std::int32_t>(lanes.size());
            Tensor selector_tensor;
            Tensor hidden;
            Tensor selected;
            Tensor destinations;
            if (speculative_backend == SpeculativeBackend::Mtp && io.mtp_decode) {
                const qwen3_5::MtpDecodeState frame = io.mtp_decode->narrowed(verify_drafts);
                selector_tensor                = frame.current_extents.slice(0, 0, batch);
                hidden                         = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else if (is_masked_draft_backend(speculative_backend) && io.dflash_decode) {
                const qwen3_5::DFlashDecodeState frame = io.dflash_decode->narrowed(verify_drafts);
                selector_tensor                        = frame.proposal_extents.slice(0, 0, batch);
                hidden                                 = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else {
                throw std::logic_error("partial speculative commit has no target frame");
            }
            CUDA_CHECK(cudaMemcpyAsync(selector_tensor.data, hidden_selectors.data(),
                                       lanes.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       device.stream));
            ops::speculative_select_accepted_hidden(hidden, selector_tensor, selected,
                                                    device.stream);
            ops::scatter(selected, destinations, state_images->continuation_hidden_store(),
                         device.stream);
        }

        if (is_masked_draft_backend(speculative_backend)) {
            std::array<std::uint32_t, kMaximumConcurrency> append_lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> append_starts{};
            std::array<std::uint32_t, kMaximumConcurrency> append_counts{};
            std::size_t append_size = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (!discarded[row] && terminal[row]) {
                    append_lanes[append_size]  = lanes[row];
                    append_starts[append_size] = requests[lanes[row]].pending.base_E;
                    append_counts[append_size] = accepted_tokens[row];
                    ++append_size;
                }
            }
            if (append_size != 0) {
                enqueue_dflash_context_append(
                    std::span<const std::uint32_t>(append_lanes.data(), append_size),
                    std::span<const std::uint32_t>(append_starts.data(), append_size),
                    std::span<const std::uint32_t>(append_counts.data(), append_size));
            }
        }

        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        work.reset();
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        clear_execution_failure_lanes(lanes);
        throw;
    }

    const double tail_seconds = std::chrono::duration<double>(Clock::now() - tail_started).count();
    const std::uint32_t width = verify_drafts + 1U;
    try {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence = active_sequence(lanes[row]);
            RequestControl& request = requests[lanes[row]];
            if (discarded[row]) {
                clear_lane(sequence, request);
                continue;
            }

            const PendingCandidate pending = request.pending;
            const std::uint32_t committed  = accepted_tokens[row];
            settle_state_fork(sequence);
            const TokenId* token_base =
                speculative_backend == SpeculativeBackend::None
                    ? ordinary_host_egress->sampled_tokens.data()
                : speculative_backend == SpeculativeBackend::Mtp
                    ? mtp_host_egress->licensed_tokens.data() + row * width
                    : dflash_host_egress->licensed_tokens.data() + row * width;
            sequence.ledger.insert(sequence.ledger.end(), token_base, token_base + committed);
            commit_generated_prefix_identity(sequence, pending.base_S,
                                             std::span<const TokenId>(token_base, committed),
                                             prefix_execution_splits[row]);
            sequence.execution_frontier = pending.base_E + committed;
            sequence.ledger_frontier    = pending.base_S + committed;
            sequence.text_kv_valid      = sequence.execution_frontier;
            sequence.tail_hidden_valid  = true;

            if (speculative_backend == SpeculativeBackend::Mtp) {
                sequence.mtp_kv_valid = sequence.execution_frontier;
                if (terminal[row]) {
                    sequence.mtp_draft_count = 0;
                } else {
                    const std::int32_t next  = mtp_host_egress->next_extents[row];
                    sequence.mtp_draft_count = static_cast<std::uint32_t>(next);
                    for (std::uint32_t step = 0; step < sequence.mtp_draft_count; ++step) {
                        sequence.mtp_drafts[step] =
                            mtp_host_egress->next_drafts[step * max_concurrency + row];
                    }
                }
            } else if (is_masked_draft_backend(speculative_backend)) {
                sequence.dflash_context_frontier =
                    terminal[row] ? sequence.execution_frontier : pending.base_E;
            }

            commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            if (terminal[row]) {
                request.lifecycle = Lifecycle::Finishable;
            } else {
                request.lifecycle = Lifecycle::Active;
            }
            request.pending = {};
            request.timings.decode_seconds += tail_seconds;
        }
    } catch (...) {
        clear_execution_failure_lanes(lanes);
        throw;
    }
    return timing.finish();
}

qwen3_5::DFlashPrefillIngress* ProgramImpl::prefill_ingress_host(std::uint32_t slot) const noexcept {
    if (slot == 0) { return dflash_prefill_host_ingress; }
    if (slot == 1) { return dflash_prefill_host_ingress_alt; }
    return nullptr;
}

bool ProgramImpl::prefill_pipeline_eligible(const RequestControl& request,
                                            const execution::PrefillContext& state,
                                            std::uint32_t nominal, std::uint32_t max_tokens,
                                            std::uint32_t layer_slices) const noexcept {
    try {
        // NINFER_PREFILL_PIPELINE=0 turns the staged prefill pipeline off (A/B and debugging).
        static const bool pipeline_enabled = [] {
            const char* value = std::getenv("NINFER_PREFILL_PIPELINE");
            return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
        }();
        if (!pipeline_enabled) { return false; }
        if (max_tokens != 0 || layer_slices != 0 || max_concurrency != 1) { return false; }
        if (!request.prefill || request.capture_pending || request.lossy) { return false; }
        if (parameters.text.rank_count != 2 || !parameters.text.split_execution() ||
            state.execution.stages == nullptr || state.execution.stages->forward.empty() ||
            state.execution.stages->forward.front().slots() != 2) {
            return false;
        }
        if (has_linear_attention() || speculative_backend == SpeculativeBackend::Mtp ||
            parameters.steering != nullptr || state.execution.lora.any() ||
            !landing_restores_.empty()) {
            return false;
        }
        if (request.next_capture < request.capture_groups.size()) { return false; }
        const auto& staged = *request.prefill;
        if (staged.vision || staged.prepare_mtp || staged.mtp_bridge != MtpBridgeMode::None ||
            !staged.regular_text_positions || staged.slice.index != 0 ||
            !staged.prompt.identity.rewrite_execution_frontiers.empty()) {
            return false;
        }
        if (request.base && request.base->logprobs_top_k.value_or(0) != 0) { return false; }
        if (state.execution.io.mtp.has_value()) { return false; }
        return nominal != 0 && staged.prompt_tokens != 0 && staged.cursor < staged.prompt_tokens;
    } catch (...) { return false; }
}

execution::PrefillContext ProgramImpl::prefill_pipeline_flush_context(
    std::uint32_t lane, const PrefillPipelinePending& pending) {
    auto& sequence                = sequences[lane];
    auto& request                 = requests[lane];
    StateImageSelectors selectors = state_selectors(sequence);
    execution::PrefillContext state = prefill_context(sequence, request, selectors, nullptr);
    state.text_kv_base                = pending.text_kv_base;
    state.state_source_slot           = pending.state_source_slot;
    state.state_destination_slot      = pending.state_destination_slot;
    state.dflash_kv_table_row         = pending.dflash_kv_table_row;
    state.dflash_prefill_host_ingress = prefill_ingress_host(pending.ingress_slot);
    state.dflash_prefill_ingress_copied =
        pending.ingress_slot < prefill_ingress_copied_.size()
            ? &prefill_ingress_copied_[pending.ingress_slot]
            : nullptr;
    state.rewrite_checkpoint_hidden = nullptr;
    state.state_split_frontier      = -1;
    state.state_split_slot          = 0;
    state.state_split_boundaries    = {};
    state.layer_ready               = {};
    state.logprobs                  = nullptr;
    state.prefill_gpu_timer         = nullptr;
    return state;
}

void ProgramImpl::flush_prefill_pipeline(std::uint32_t lane) {
    if (!prefill_pipeline_.active) { return; }
    if (prefill_pipeline_.lane != lane) {
        throw std::logic_error("prefill pipeline pending chunk belongs to another lane");
    }
    PrefillPipelinePending pending = prefill_pipeline_;
    execution::PrefillContext state = prefill_pipeline_flush_context(lane, pending);
    (void)execution::prefill_text_chunk_pipeline_finish(state, pending.record, false);
    prefill_pipeline_.active = false;
}

void ProgramImpl::drain_prefill_pipeline(std::uint32_t lane) {
    (void)lane;
    if (!prefill_pipeline_.active) { return; }
    flush_prefill_pipeline(prefill_pipeline_.lane);
    device.synchronize();
}

runtime::PrefillStepResult ProgramImpl::advance_prefill(SequenceState& sequence,
                                                        RequestControl& request,
                                                        runtime::ExecutionTiming* failed_timing,
                                                        std::uint32_t max_tokens,
                                                        std::uint32_t layer_slices) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
        throw std::logic_error("staged prefill step requires an active concurrent request");
    }

    RequestControl::Prefill& staged = *request.prefill;
    if (request.capture_pending) {
        throw std::logic_error("prefill cannot advance while a capture is pending");
    }
    if (prefill_pipeline_.active && prefill_pipeline_.lane != sequence.lane) {
        drain_prefill_pipeline(prefill_pipeline_.lane);
    }
    const runtime::BeginSummary summary{.prompt_tokens        = staged.prompt_tokens,
                                        .reused_prompt_tokens = staged.base,
                                        .prefix_reuse_path    = staged.reuse};
    std::uint32_t processed_prompt_tokens = 0;
    const auto started                    = Clock::now();
    try {
        // The prompt's own ids are context rows for the drafts MTP proposes from its last chunk.
        if (staged.prepare_mtp) {
            const std::uint32_t lane = sequence.lane;
            refresh_draft_context_rows({&lane, 1});
        }
        StateImageSelectors selectors = state_selectors(sequence);
        Tensor rewrite_capture_hidden;
        Tensor* rewrite_capture_hidden_ptr = nullptr;
        if (request.next_capture < request.capture_groups.size()) {
            rewrite_capture_hidden = state_images->continuation_hidden_slot(selectors.destination);
            rewrite_capture_hidden_ptr = &rewrite_capture_hidden;
        }
        execution::PrefillContext schedule_state =
            prefill_context(sequence, request, selectors, rewrite_capture_hidden_ptr);
        schedule_state.layer_ready       = take_restore_layers(sequence.lane);
        // The first token's log-probabilities, for a request that asked: the sampling sites write
        // them to the Program's one scratch buffer and they are read back once the step has
        // synchronized. Only one prefill step runs at a time, so the buffer is never shared.
        std::optional<qwen3_5::LogprobsOutput> logprobs_output;
        if (request.base->logprobs_top_k) {
            logprobs_output.emplace(logprobs_views(1, *request.base->logprobs_top_k));
            schedule_state.logprobs = &*logprobs_output;
        }
        if (staged.cursor >= staged.prompt_tokens) {
            // An exact hit runs no prefill chunk, so nothing waits for the restored layers before
            // the tail hidden state is sampled and later compute reads Main KV. Wait for the
            // landing here and retire it, as the first chunk would have.
            schedule_state.layer_ready = {};
            complete_landing(sequence.lane);
        }

        if (staged.mtp_bridge == MtpBridgeMode::BeforeSuffix) {
            if (staged.cursor != staged.base || staged.base == 0 ||
                staged.cursor >= staged.prompt_tokens) {
                throw std::logic_error("staged MTP bridge is outside the reusable suffix");
            }
            mark_workspace_usage(workspace_plan.mtp_prefill);
            const Tensor& previous_hidden = sequence.tail_hidden;
            const execution::MtpBridgeInput bridge{
                .previous_hidden = &previous_hidden,
                .position        = checked_i32(staged.base - 1, "MTP bridge position"),
                .rope_position   = prompt_rope_position(staged.prompt, staged.base - 1),
            };
            if (staged.vision) {
                execution::mtp_bridge_multimodal(schedule_state, staged.prompt, *staged.vision,
                                                 bridge);
            } else {
                Tensor bridge_token = io.mtp->target_input_ids.slice(0, 0, 1);
                const TokenId token = staged.prompt.token_ids[staged.base];
                CUDA_CHECK(cudaMemcpyAsync(bridge_token.data, &token, sizeof(token),
                                           cudaMemcpyHostToDevice, device.stream));
                execution::mtp_bridge_and_propose(schedule_state, bridge_token, previous_hidden,
                                                  bridge.position, bridge.rope_position, false);
            }
            sequence.mtp_kv_valid = staged.base;
            commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
            staged.mtp_bridge = MtpBridgeMode::None;
        }

        if (staged.cursor < staged.prompt_tokens) {
            std::uint32_t nominal = std::min(prefill_chunk, staged.prompt_tokens - staged.cursor);
            // Leave no segment narrower than the floor (the cuBLAS route's width gate when it is
            // on) before the next point the loop below must stop at: a context-cache capture or a
            // rewrite frontier, else the prompt's end. Shorten this step so that segment is exactly
            // the floor, as long as this step stays at least as wide. With a capture four tokens
            // before the end, 1,150 tokens at chunk 1,024 run as 1,017 + 129 + 4 instead of
            // 1,024 + 122 + 4, whose 122 would take the narrow routes -- emulated mma on sm_70,
            // ~8x slower there. The capture's own few tokens go to the small-T routes, as before.
            // Text-only, exact-phase prompts: media spans and lossy phase boundaries decide their
            // own steps.
            if (prefill_tail_floor != 0 && !staged.vision && !request.lossy) {
                std::uint32_t boundary = staged.prompt_tokens;
                if (request.next_capture < request.capture_groups.size()) {
                    const std::uint32_t frontier =
                        request.capture_groups[request.next_capture].frontier;
                    if (frontier > staged.cursor) { boundary = std::min(boundary, frontier); }
                }
                const auto& rewrites = staged.prompt.identity.rewrite_execution_frontiers;
                const auto rewrite = std::upper_bound(rewrites.begin(), rewrites.end(), staged.cursor);
                if (rewrite != rewrites.end()) { boundary = std::min<std::uint32_t>(boundary, *rewrite); }
                const std::uint32_t span = boundary - staged.cursor;
                if (nominal < span) {
                    const std::uint32_t rest = span - nominal;
                    if (rest < prefill_tail_floor &&
                        nominal >= prefill_tail_floor + (prefill_tail_floor - rest)) {
                        nominal -= prefill_tail_floor - rest;
                    }
                }
            }
            // A lossy request's Exact phase stops at M, where its scout begins.
            if (request.lossy) {
                nominal = std::min(nominal, lossy_step_limit(request.lossy->phase, staged.cursor,
                                                             request.lossy->exact_end));
                if (nominal == 0) { throw std::logic_error("lossy prefill step at M is a scout step"); }
            }
            // A cap shortens the step only; the planned chunk and its reservation stay as they
            // were. A media item's span decides its own step, so a prompt with media keeps the plan.
            const std::uint32_t uncapped_nominal = nominal;
            if (max_tokens != 0 && !staged.vision) { nominal = std::min(nominal, max_tokens); }
            const bool cap_shortened = nominal < uncapped_nominal;
            // A chunk begun in slices is finished at the size it began, whatever cap the caller
            // passes now, and keeps the slice count its first call chose.
            const bool resuming = staged.slice.index != 0;
            if (resuming) { nominal = staged.slice_tokens; }
            const bool sliced_call =
                resuming || (layer_slices > 1 && !staged.vision &&
                             !is_masked_draft_backend(speculative_backend) &&
                             prefill_hidden.data != nullptr && !parameters.text.split_execution());
            if (!resuming && sliced_call) {
                staged.slice        = execution::PrefillSliceState{.count = layer_slices, .index = 0};
                staged.slice_tokens = nominal;
                staged.slice_cap_applied = cap_shortened;
            }
            mark_workspace_usage(staged.prepare_mtp ? workspace_plan.mtp_prefill
                                                    : workspace_plan.text_prefill);
            if (is_masked_draft_backend(speculative_backend)) {
                mark_workspace_usage(workspace_plan.dflash_context);
            }
            std::uint32_t remaining          = nominal;
            std::uint32_t final_chunk_tokens = 0;
            bool finalized                   = false;
            while (remaining != 0) {
                schedule_state.text_kv_base           = staged.cursor;
                selectors                             = state_selectors(sequence);
                schedule_state.state_source_slot      = selectors.source;
                schedule_state.state_destination_slot = selectors.destination;
                schedule_state.dflash_kv_table_row =
                    sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend)
                                         : 0;
                if (request.next_capture < request.capture_groups.size()) {
                    rewrite_capture_hidden =
                        state_images->continuation_hidden_slot(selectors.destination);
                    schedule_state.rewrite_checkpoint_hidden = &rewrite_capture_hidden;
                } else {
                    schedule_state.rewrite_checkpoint_hidden = nullptr;
                }

                const bool final_candidate = staged.cursor + remaining == staged.prompt_tokens;
                const std::optional<std::uint32_t> capture_frontier =
                    request.next_capture < request.capture_groups.size()
                        ? std::optional<std::uint32_t>(
                              request.capture_groups[request.next_capture].frontier)
                        : std::nullopt;
                std::optional<std::uint32_t> split_frontier = capture_frontier;
                const auto rewrite_split                    = std::upper_bound(
                    staged.prompt.identity.rewrite_execution_frontiers.begin(),
                    staged.prompt.identity.rewrite_execution_frontiers.end(), staged.cursor);
                if (rewrite_split != staged.prompt.identity.rewrite_execution_frontiers.end() &&
                    (!split_frontier || *rewrite_split < *split_frontier)) {
                    split_frontier = *rewrite_split;
                }
                // The prompt's last call takes its checkpoint without ending there
                // (merge_capture_split): one pass over the weights instead of one per piece.
                schedule_state.state_split_frontier   = -1;
                schedule_state.state_split_boundaries = {};
                bool merged_capture                   = false;
                if (final_candidate && capture_frontier && !staged.vision && !sliced_call &&
                    merge_capture_split(sequence, request, *capture_frontier,
                                        staged.prompt_tokens)) {
                    merged_capture = true;
                    split_frontier.reset();
                    // The rewrite execution frontiers this call now runs through stay GDN
                    // decomposition points (TextContext::set_prefill_state_split), so a resumed
                    // request and a cold one still decompose the recurrent state alike.
                    schedule_state.state_split_boundaries = std::span<const std::uint32_t>(
                        rewrite_split, staged.prompt.identity.rewrite_execution_frontiers.end());
                    const std::int32_t slot =
                        state_store->physical_slot(request.capture_reservation->state);
                    schedule_state.state_split_frontier = *capture_frontier;
                    schedule_state.state_split_slot     = slot;
                    rewrite_capture_hidden = state_images->continuation_hidden_slot(slot);
                    schedule_state.rewrite_checkpoint_hidden = &rewrite_capture_hidden;
                }
                execution::PrefillChunkResult result;
                timing.pause();
                const bool pipeline_candidate =
                    !staged.vision && !split_frontier.has_value() && !merged_capture &&
                    !sliced_call &&
                    prefill_pipeline_eligible(request, schedule_state, remaining, max_tokens,
                                              layer_slices);
                bool pipelined_chunk = false;
                if (pipeline_candidate) {
                    const std::uint32_t sink_slot = static_cast<std::uint32_t>(
                        schedule_state.execution.stages->next_slot & 1U);
                    execution::PrefillPipelineRecord record;
                    const auto prompt_ids =
                        std::span<const TokenId>(staged.prompt.token_ids);
                    auto forward = execution::prefill_text_chunk_pipelined(
                        schedule_state, prompt_ids, remaining, final_candidate, sink_slot, record);
                    if ((record.slot & 1U) != record.sink_slot) {
                        throw std::logic_error(
                            "pipelined prefill link slot does not match its feature sink");
                    }
                    if (prefill_pipeline_.active) { flush_prefill_pipeline(sequence.lane); }
                    if (final_candidate) {
                        schedule_state.dflash_prefill_host_ingress =
                            prefill_ingress_host(record.sink_slot);
                        schedule_state.dflash_prefill_ingress_copied =
                            record.sink_slot < prefill_ingress_copied_.size()
                                ? &prefill_ingress_copied_[record.sink_slot]
                                : nullptr;
                        result = execution::prefill_text_chunk_pipeline_finish(schedule_state,
                                                                              record, true);
                    } else {
                        auto& pending                  = prefill_pipeline_;
                        pending.active                 = true;
                        pending.lane                   = sequence.lane;
                        pending.record                 = record;
                        pending.state_source_slot      = schedule_state.state_source_slot;
                        pending.state_destination_slot = schedule_state.state_destination_slot;
                        pending.dflash_kv_table_row    = schedule_state.dflash_kv_table_row;
                        pending.text_kv_base           = schedule_state.text_kv_base;
                        pending.ingress_slot           = record.sink_slot;
                        result                         = std::move(forward);
                        pipelined_chunk                = true;
                    }
                } else {
                    if (prefill_pipeline_.active) {
                        drain_prefill_pipeline(prefill_pipeline_.lane);
                    }
                    if (staged.vision) {
                        if (!workspace_plan.vision) {
                            throw std::logic_error("active Vision prefill lost its workspace plan");
                        }
                        mark_workspace_usage(workspace_plan.vision->capacity_bytes);
                        result = execution::prefill_multimodal_chunk(schedule_state, staged.prompt,
                                                                     *staged.vision, remaining,
                                                                     split_frontier,
                                                                     final_candidate);
                    } else {
                        // Axis 0 of the prompt's positions; empty when slot + rope_delta gives them.
                        const auto rope_positions =
                            staged.regular_text_positions
                                ? std::span<const std::int32_t>{}
                                : std::span<const std::int32_t>(staged.prompt.positions.data(),
                                                                staged.prompt.token_ids.size());
                        result = execution::prefill_text_chunk(
                            schedule_state, std::span<const TokenId>(staged.prompt.token_ids),
                            remaining, split_frontier, final_candidate,
                            sliced_call ? &staged.slice : nullptr, rope_positions);
                    }
                }
                timing.include(result.timing);
                timing.resume_post();
                if (result.partial) {
                    // Some layers ran. Nothing is committed and the cursor stays. Each call reports
                    // its own time; the caller adds a step's slices up.
                    staged.elapsed_seconds +=
                        std::chrono::duration<double>(Clock::now() - started).count();
                    return runtime::PrefillStepResult{
                        .summary                 = summary,
                        .processed_prompt_tokens = 0,
                        .partial                 = true,
                        .timing                  = timing.finish(),
                    };
                }
                // A chunk waits for every restored layer and synchronizes: a restore landing
                // under this lane has landed.
                schedule_state.layer_ready = {};
                complete_landing(sequence.lane);
                if (result.processed_tokens == 0 || result.processed_tokens > remaining) {
                    throw std::logic_error("ordinary prefill chunk made invalid progress");
                }
                processed_prompt_tokens += result.processed_tokens;
                remaining -= result.processed_tokens;
                final_chunk_tokens = result.processed_tokens;
                commit_prefill_chunk(
                    sequence, request, result.processed_tokens,
                    prefill_hidden.slice(1, static_cast<std::int32_t>(result.processed_tokens) - 1,
                                         1),
                    !pipelined_chunk);
                if (merged_capture) {
                    if (staged.cursor <= *capture_frontier) {
                        throw std::logic_error("merged capture call stopped before its frontier");
                    }
                    request.capture_prefilled = true;
                }
                const bool reached_capture = capture_frontier && staged.cursor == *capture_frontier;
                if (reached_capture) {
                    if (result.finalized) {
                        // The prompt-frontier state becomes publishable only after the generated
                        // Begin token is committed. commit() marks this capture group ready.
                    } else {
                        staged.elapsed_seconds +=
                            std::chrono::duration<double>(Clock::now() - started).count();

                        request.capture_pending = true;
                        return runtime::PrefillStepResult{
                            .summary                 = summary,
                            .processed_prompt_tokens = processed_prompt_tokens,
                            .timing                  = timing.finish(),
                        };
                    }
                }

                finalized = result.finalized;
                // A sliced chunk ends its call: the next chunk, if any, starts a call of its own.
                if (finalized || remaining == 0 || sliced_call) { break; }
            }

            if (!finalized) {
                if (staged.cursor == staged.prompt_tokens) {
                    throw std::logic_error("staged prefill reached the prompt without sampling");
                }
                staged.elapsed_seconds +=
                    std::chrono::duration<double>(Clock::now() - started).count();
                // A step that ran its whole (capped) width without meeting a capture frontier was
                // narrowed by the cap; one a frontier ended would have ended there anyway.
                return runtime::PrefillStepResult{
                    .summary                 = summary,
                    .processed_prompt_tokens = processed_prompt_tokens,
                    .cap_applied             = (resuming ? staged.slice_cap_applied : cap_shortened) &&
                                       remaining == 0,
                    .timing                  = timing.finish(),
                };
            }
            if (staged.cursor != staged.prompt_tokens) {
                throw std::logic_error("staged prefill sampled before the prompt frontier");
            }
            timing.resume_submit();
            copy_tail(sequence, prefill_hidden.slice(
                                    1, static_cast<std::int32_t>(final_chunk_tokens) - 1, 1));
        } else {
            mark_workspace_usage(workspace_plan.ordinary_round);
            if (!sequence.tail_hidden_valid) {
                throw std::logic_error("zero-suffix reuse has no target tail hidden");
            }
            execution::sample_from_hidden(schedule_state, sequence.tail_hidden,
                                          checked_i32(staged.prompt_tokens, "sample position"),
                                          ops::kSamplePurposePrefill);
            set_device_i32(io.rope_pos, checked_i32(staged.prompt_tokens, "rope position") +
                                            sequence.rope_delta);
            if (staged.prepare_mtp) {
                if (staged.mtp_bridge != MtpBridgeMode::AfterExactHit) {
                    throw std::logic_error("zero-suffix MTP reuse has no exact-hit bridge");
                }
                mark_workspace_usage(workspace_plan.mtp_prefill);
                const auto bridge_rope =
                    prompt_rope_position(staged.prompt, staged.prompt_tokens - 1);
                execution::mtp_bridge_and_propose(
                    schedule_state, io.token, sequence.tail_hidden,
                    checked_i32(staged.prompt_tokens - 1, "MTP full-prefix bridge position"),
                    bridge_rope, staged.initial_mtp_extent != 0);
                sequence.mtp_kv_valid = staged.prompt_tokens;
                commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
                staged.mtp_bridge = MtpBridgeMode::None;
            }
        }

        copy_round_token();
        std::array<TokenId, qwen3_5::kMtpDecodeMaximumDrafts> initial_drafts{};
        if (staged.prepare_mtp && staged.initial_mtp_extent != 0) {
            CUDA_CHECK(cudaMemcpyAsync(initial_drafts.data(), io.mtp->draft_tokens.data,
                                       staged.initial_mtp_extent * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, device.stream));
        }
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        if (logprobs_output) {
            const std::uint32_t lane = sequence.lane;
            read_logprobs(std::span<const std::uint32_t>(&lane, 1), *logprobs_output, 1, nullptr);
        }
        return complete_prefill(sequence, request, summary, processed_prompt_tokens, 0, host_tokens,
                                initial_drafts, started, timing);
    } catch (...) {
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        const std::uint32_t lane = sequence.lane;
        clear_execution_failure_lanes(std::span<const std::uint32_t>(&lane, 1));
        throw;
    }
}


execution::PrefillContext ProgramImpl::prefill_context(SequenceState& sequence,
                                                       RequestControl& request,
                                                       const StateImageSelectors& selectors,
                                                       Tensor* rewrite_capture_hidden_ptr) {
    RequestControl::Prefill& staged = *request.prefill;
    execution::PrefillContext schedule_state{
        {device, parameters, work, state_images->linear_or_null(0),
         replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
         proposal_head, stage_runtime.get(), nullptr, lora_columns(sequence)},
        text_kv_view(sequence),
        mtp_kv_view(sequence),
        decoder->text_kv,
        decoder->mtp_cache(),
        dflash ? &*dflash : nullptr,
        staged.cursor,
        static_cast<const ops::SamplingConfig*>(
            sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1).data),
        rewrite_capture_hidden_ptr,
        selectors.source,
        selectors.destination,
        staged.initial_mtp_extent,
        0,
        dflash_prefill_host_ingress,
        nullptr,
        sequence.rope_delta};
    schedule_state.prefill_gpu_timer = &prefill_gpu_timer_;
    schedule_state.execution.steering = steering_rows(sequence);
    return schedule_state;
}

void ProgramImpl::commit_prefill_chunk(SequenceState& sequence, RequestControl& request,
                                       std::uint32_t processed_tokens, const Tensor& last_hidden,
                                       bool write_tail) {
    RequestControl::Prefill& staged = *request.prefill;
    staged.cursor += processed_tokens;
    sequence.text_kv_valid = staged.cursor;
    if (staged.prepare_mtp) { sequence.mtp_kv_valid = staged.cursor; }
    if (is_masked_draft_backend(speculative_backend)) {
        sequence.dflash_context_frontier = staged.cursor;
    }
    commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));

    // Prompt transitions are canonical immediately. If this was the first write after an
    // immutable source, close the Fork before potentially freezing a new rewrite.
    settle_state_fork(sequence);
    if (write_tail) {
        copy_tail(sequence, last_hidden);
        sequence.tail_hidden_valid = true;
    } else {
        // A pipelined chunk's final norm runs in its later finish half; only the chunk ending
        // the prompt has a tail hidden to keep.
        sequence.tail_hidden_valid = false;
    }
}

runtime::PrefillStepResult ProgramImpl::complete_prefill(
    SequenceState& sequence, RequestControl& request, const runtime::BeginSummary& summary,
    std::uint32_t processed_prompt_tokens, std::size_t row, TokenId* token,
    std::span<const TokenId> drafts, Clock::time_point started,
    runtime::ExecutionTimingRecorder& timing) {
    RequestControl::Prefill& staged = *request.prefill;
    staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
    const double vision_seconds = staged.retired_vision_seconds +
                                  (staged.vision ? staged.vision->elapsed_seconds() : 0.0);
    const std::uint32_t prompt_tokens = staged.prompt_tokens;

    if (!license_tokens(std::span<TokenId>(token, 1))) { token_domain_faults[row] = true; }
    if (sequence.ledger.size() != prompt_tokens) {
        throw std::logic_error("candidate token ledger does not match prompt length");
    }
    sequence.ledger.push_back(*token);
    sequence.prefix_identity.append_generated(1, sequence.rope_delta);
    sequence.prefix_digests.append_generated(std::span<const TokenId>(token, 1),
                                             sequence.rope_delta);
    sequence.text_kv_valid = prompt_tokens;
    if (staged.prepare_mtp) {
        if (sequence.mtp_kv_valid != prompt_tokens) {
            throw std::logic_error("staged MTP prefill did not reach the prompt frontier");
        }
        sequence.mtp_draft_count = staged.initial_mtp_extent;
        std::copy_n(drafts.begin(), staged.initial_mtp_extent,
                    sequence.mtp_drafts.begin());
    } else if (is_masked_draft_backend(speculative_backend) &&
               sequence.dflash_context_frontier != prompt_tokens) {
        throw std::logic_error("staged DFlash prefill did not reach the prompt frontier");
    }
    sequence.tail_hidden_valid = true;
    request.timings.vision_seconds += vision_seconds;
    request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
    if (staged.vision) {
        const execution::VisionOverlayWindowStats overlay = staged.vision->overlay_stats();
        request.timings.overlay_windows += overlay.windows;
        request.timings.overlay_exclusive_windows += overlay.exclusive_windows;
        request.timings.overlay_ahead_windows += overlay.ahead_windows;
        request.timings.overlay_window_seconds += overlay.window_seconds;
        request.timings.overlay_evict_seconds += overlay.evict_seconds;
        request.timings.overlay_restore_seconds += overlay.restore_seconds;
        request.timings.overlay_evicted_bytes += overlay.evicted_bytes;
        request.timings.overlay_staged_bytes += overlay.staged_bytes;
        staged.vision->retire_handoff();
    }

    // A merged capture (merge_capture_split) is published after the Begin commit too.
    const bool prompt_frontier_capture =
        request.next_capture < request.capture_groups.size() &&
        (request.capture_groups[request.next_capture].frontier == prompt_tokens ||
         request.capture_prefilled);
    if (!prompt_frontier_capture) { request.prefill.reset(); }
    request.pending   = PendingCandidate{.kind          = PendingKind::Begin,
                                         .base_E        = 0,
                                         .base_S        = 0,
                                         .prompt_tokens = prompt_tokens,
                                         .produced      = 1};
    request.lifecycle = Lifecycle::Pending;
    return runtime::PrefillStepResult{
        .summary = summary,
        .round   = runtime::GeneratedRound{.tokens = std::span<const TokenId>(token, 1)},
        .processed_prompt_tokens = processed_prompt_tokens,
        .complete                = true,
        .timing                  = timing.finish(),
    };
}


std::uint32_t ProgramImpl::batchable_prefill_tokens(SequenceHandle handle) const noexcept {
    if (!valid_sequence(handle)) { return 0; }
    const std::uint32_t lane       = ContractAccess::lane(handle).value;
    const RequestControl& request  = requests[lane];
    const SequenceState& sequence  = sequences[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill || request.capture_pending ||
        request.lossy || (request.base && request.base->logprobs_top_k) ||
        is_masked_draft_backend(speculative_backend) || parameters.text.split_execution() ||
        lora_columns(sequence).any() || (parameters.steering != nullptr && sequence.steering >= 0)) {
        return 0;
    }
    const RequestControl::Prefill& staged = *request.prefill;
    if (staged.vision || !staged.regular_text_positions ||
        staged.mtp_bridge != MtpBridgeMode::None || staged.slice.index != 0 ||
        staged.cursor >= staged.prompt_tokens) {
        return 0;
    }
    const std::uint32_t remaining = staged.prompt_tokens - staged.cursor;
    return remaining <= prefill_chunk ? remaining : 0;
}

PrefillBatchProgress ProgramImpl::advance_prefill_batch(std::span<const SequenceHandle> handles,
                                                        runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (handles.empty() || handles.size() > max_concurrency || pending_transaction_ ||
        prefill_hidden.data == nullptr || round_host == std::nullopt) {
        throw std::invalid_argument("batched prefill membership is invalid");
    }
    if (prefill_pipeline_.active) { drain_prefill_pipeline(prefill_pipeline_.lane); }
    const std::size_t count = handles.size();
    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    std::uint64_t total = 0;
    for (std::size_t row = 0; row < count; ++row) {
        const std::uint32_t tokens = batchable_prefill_tokens(handles[row]);
        if (tokens == 0) { throw std::logic_error("batched prefill member is not batchable"); }
        lanes[row] = ContractAccess::lane(handles[row]).value;
        if (std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lanes[row]) !=
            lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("batched prefill membership is duplicate");
        }
        require_unit(lanes[row], ExecutionUnitKind::Prefill);
        total += tokens;
    }
    if (total > prefill_chunk) { throw std::invalid_argument("batched prefill exceeds one chunk"); }
    // A chunk begun in layer slices parks its residual in prefill_hidden, which the batch writes.
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (requests[lane].prefill && requests[lane].prefill->slice.index != 0) {
            throw std::logic_error("batched prefill would overwrite a sliced chunk's residual");
        }
    }
    const auto lane_span = std::span<const std::uint32_t>(lanes.data(), count);

    // What each member's step runs, and what its solo step would have kept between its call and
    // its commit.
    struct Member {
        std::optional<execution::PrefillContext> context;
        Tensor rewrite_hidden;
        std::optional<std::uint32_t> capture_frontier;
        std::optional<std::uint32_t> split_frontier;
        std::uint32_t offset = 0;
        std::uint32_t length = 0;
        bool merged_capture  = false;
        runtime::BeginSummary summary;
    };
    std::array<Member, kMaximumConcurrency> members;
    auto& host = *static_cast<qwen3_5::PrefillRoundHost*>(round_host->data());
    const auto started = Clock::now();
    PrefillBatchProgress out;
    out.members.resize(count);
    try {
        std::array<execution::PrefillBatchRequest, kMaximumConcurrency> batch{};
        std::uint32_t offset = 0;
        for (std::size_t row = 0; row < count; ++row) {
            const std::uint32_t lane   = lanes[row];
            SequenceState& sequence    = sequences[lane];
            RequestControl& request    = requests[lane];
            RequestControl::Prefill& staged = *request.prefill;
            Member& member             = members[row];
            member.summary = runtime::BeginSummary{.prompt_tokens        = staged.prompt_tokens,
                                                   .reused_prompt_tokens = staged.base,
                                                   .prefix_reuse_path    = staged.reuse};
            // What the solo step's SequenceHandle entry does before the step itself.
            prepare_capture_boundary(lane);
            const auto permit = *request.permit;
            ensure_sequence_kv_mapped(sequence, permit.main_frontier, permit.backend_frontier);
            if (staged.prepare_mtp) { refresh_draft_context_rows({&lane, 1}); }

            const StateImageSelectors selectors = state_selectors(sequence);
            Tensor* rewrite_hidden_ptr          = nullptr;
            if (request.next_capture < request.capture_groups.size()) {
                member.rewrite_hidden = state_images->continuation_hidden_slot(selectors.destination);
                rewrite_hidden_ptr    = &member.rewrite_hidden;
                member.capture_frontier = request.capture_groups[request.next_capture].frontier;
            }
            member.context.emplace(prefill_context(sequence, request, selectors, rewrite_hidden_ptr));
            execution::PrefillContext& context = *member.context;
            context.prefill_gpu_timer          = nullptr;
            context.layer_ready                = take_restore_layers(lane);

            // The step's stopping point, as the solo step's call picks it.
            member.split_frontier = member.capture_frontier;
            const auto& rewrites  = staged.prompt.identity.rewrite_execution_frontiers;
            const auto rewrite    = std::upper_bound(rewrites.begin(), rewrites.end(), staged.cursor);
            if (rewrite != rewrites.end() &&
                (!member.split_frontier || *rewrite < *member.split_frontier)) {
                member.split_frontier = *rewrite;
            }
            if (member.capture_frontier &&
                merge_capture_split(sequence, request, *member.capture_frontier,
                                    staged.prompt_tokens)) {
                member.merged_capture = true;
                member.split_frontier.reset();
                context.state_split_boundaries =
                    std::span<const std::uint32_t>(rewrite, rewrites.end());
                const std::int32_t slot =
                    state_store->physical_slot(request.capture_reservation->state);
                context.state_split_frontier = *member.capture_frontier;
                context.state_split_slot     = slot;
                member.rewrite_hidden        = state_images->continuation_hidden_slot(slot);
                context.rewrite_checkpoint_hidden = &member.rewrite_hidden;
            }
            std::uint32_t end = staged.prompt_tokens;
            if (member.split_frontier && *member.split_frontier > staged.cursor) {
                end = std::min(end, *member.split_frontier);
            }
            member.offset = offset;
            member.length = end - staged.cursor;
            offset += member.length;
            mark_workspace_usage(staged.prepare_mtp ? workspace_plan.mtp_prefill
                                                    : workspace_plan.text_prefill);
            grammar_dead_positions[row] = 0;
            token_domain_faults[row]    = false;
            batch[row] = execution::PrefillBatchRequest{
                .state           = &context,
                .ids             = std::span<const TokenId>(staged.prompt.token_ids),
                .length          = member.length,
                .split_frontier  = member.split_frontier,
                .finalize_at_end = end == staged.prompt_tokens,
                .prefill_hidden  = prefill_hidden.slice(1, static_cast<std::int32_t>(member.offset),
                                                        static_cast<std::int32_t>(member.length)),
                .kv_table_row    = text_kv_addresses->bound_row(sequence.kv->text),
                .backend_kv_table_row =
                    sequence.kv->backend
                        ? static_cast<std::int32_t>(backend_kv_addresses->bound_row(*sequence.kv->backend))
                        : -1,
                .host_token      = &host.batch_tokens[row],
                .host_drafts     = host.batch_drafts[row].data(),
            };
        }

        timing.pause();
        timing.include(execution::prefill_text_batch(std::span(batch.data(), count)));
        timing.resume_post();

        std::array<std::uint32_t, kMaximumConcurrency> complete_lanes{};
        std::size_t complete_count = 0;
        for (std::size_t row = 0; row < count; ++row) {
            const std::uint32_t lane = lanes[row];
            SequenceState& sequence  = sequences[lane];
            RequestControl& request  = requests[lane];
            Member& member           = members[row];
            PrefillProgress& progress = out.members[row];
            // The batch waited for every restored layer and synchronized.
            complete_landing(lane);
            progress.landed_transfers = std::move(landed_transfers_);
            landed_transfers_.clear();
            const Tensor last_hidden = prefill_hidden.slice(
                1, static_cast<std::int32_t>(member.offset + member.length) - 1, 1);
            commit_prefill_chunk(sequence, request, member.length, last_hidden);
            RequestControl::Prefill& staged = *request.prefill;
            if (member.merged_capture) {
                if (staged.cursor <= *member.capture_frontier) {
                    throw std::logic_error("merged capture call stopped before its frontier");
                }
                request.capture_prefilled = true;
            }
            progress.summary                 = member.summary;
            progress.processed_prompt_tokens = member.length;
            if (staged.cursor == staged.prompt_tokens) {
                // The Begin transaction's rows are the finished members, in batch order.
                host.batch_tokens[complete_count] = host.batch_tokens[row];
                grammar_dead_positions[complete_count] = 0;
                token_domain_faults[complete_count]    = false;
                runtime::ExecutionTimingRecorder member_timing(runtime::ExecutionTimingPhase::Post,
                                                               nullptr);
                const runtime::PrefillStepResult step = complete_prefill(
                    sequence, request, member.summary, member.length, complete_count,
                    &host.batch_tokens[complete_count],
                    std::span<const TokenId>(host.batch_drafts[row].data(),
                                             kMtpDecodeMaximumDrafts),
                    started, member_timing);
                progress.complete = step.complete;
                complete_lanes[complete_count++] = lane;
                continue;
            }
            staged.elapsed_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
            if (member.capture_frontier && staged.cursor == *member.capture_frontier) {
                request.capture_pending = true;
                progress.capture_ready  = true;
            }
            settle_unit(lane);
        }
        const runtime::ExecutionTiming step_timing = timing.finish();
        for (PrefillProgress& progress : out.members) { progress.timing = step_timing; }
        if (complete_count != 0) {
            const std::array<std::uint32_t, kMaximumConcurrency>& rows = complete_lanes;
            out.pending.emplace(wrap_pending(
                std::span<const std::uint32_t>(rows.data(), complete_count),
                runtime::BatchedGeneratedRound{
                    .tokens     = std::span<const TokenId>(host.batch_tokens.data(), complete_count),
                    .row_counts = {},
                    .row_stride = 1,
                }));
        }
        return out;
    } catch (...) {
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        landed_transfers_.clear();
        clear_execution_failure_lanes(lane_span);
        throw;
    }
}


} // namespace ninfer::models::qwen3_5::detail
