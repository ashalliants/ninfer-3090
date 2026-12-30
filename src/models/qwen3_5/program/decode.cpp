#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/program/graph_execution.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "core/nvtx.h"
#include "models/qwen3_5/execution/lora.h"
#include "models/qwen3_5/execution/numeric_tripwire.h"
#include "models/qwen3_5/execution/numeric_tripwire_report.h"
#include "core/device.h"
#include "ops/common/relaxed_accept.h"
#include "ninfer/ops/prepare_ragged_prefix.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/top_logprobs.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

// `mtp` (a plain round of an MTP Program) also advances the MTP head over each row's sampled token.
auto ordinary_batch_body(OrdinaryBatchContext& state, std::int32_t batch_size,
                         ops::CausalAttentionExecutionEnvelope envelope,
                         MtpPlainBatchContext* mtp = nullptr) {
    return [&state, batch_size, envelope, mtp] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency)) {
            throw std::logic_error("ordinary decode batch state is incomplete");
        }

        qwen3_5::OrdinaryDecodeState& ordinary = state.frame;
        CUDA_CHECK(cudaMemcpyAsync(ordinary.ingress.data, &state.host_ingress,
                                   sizeof(qwen3_5::OrdinaryDecodeIngress), cudaMemcpyHostToDevice,
                                   state.execution.device.stream));
        if (mtp != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(mtp->mtp_frame.ingress.data, &mtp->mtp_host_ingress,
                                       sizeof(qwen3_5::MtpDecodeIngress), cudaMemcpyHostToDevice,
                                       state.execution.device.stream));
        }

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, mtp != nullptr ? &mtp->mtp_cache : nullptr);
        card.set_stage_runtime(state.execution.stages);
        card.set_tripwire(state.execution.tripwire);
        // An adapted round reads each row's slot from the ingress, so its graph serves any selection.
        card.set_lora(state.execution.lora_round
                          ? lora_round_columns(ordinary.lora.slice(0, 0, batch_size))
                          : state.execution.lora);
        if (state.execution.parameters.steering != nullptr) {
            card.set_steering(ordinary.steering.slice(0, 0, batch_size));
        }

        if (const int width = state.lookup_width) {
            card.set_lookup_verification();
            auto hidden = ordinary.hidden.view({ordinary.hidden.ne[0], width, 1});
            auto logits = ordinary.logits.view({ordinary.logits.ne[0], width, 1});
            auto target = ordinary.sampled_tokens.view({width, 1});
            card.target_verify_batch(
                ordinary.tokens.view({width, 1}), ordinary.cache_positions.view({width, 1}),
                ordinary.rope_positions.view({width, 1}), ordinary.lookup_width,
                ordinary.text_kv_table_rows.slice(0, 0, 1),
                ordinary.state_source_slots.slice(0, 0, 1),
                ordinary.state_destination_slots.slice(0, 0, 1), envelope, hidden, logits, target);
            CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, ordinary.egress.data,
                                       sizeof(qwen3_5::OrdinaryDecodeEgress),
                                       cudaMemcpyDeviceToHost, state.execution.device.stream));
            if (state.execution.tripwire) {
                state.execution.tripwire->drain(state.execution.device.stream);
            }
            return;
        }
        Tensor tokens             = ordinary.tokens.slice(0, 0, batch_size);
        Tensor cache_positions    = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor rope_positions     = ordinary.rope_positions.slice(0, 0, batch_size);
        Tensor kv_rows            = ordinary.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor state_sources      = ordinary.state_source_slots.slice(0, 0, batch_size);
        Tensor state_destinations = ordinary.state_destination_slots.slice(0, 0, batch_size);
        Tensor hidden             = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits             = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled            = ordinary.sampled_tokens.slice(0, 0, batch_size);

        card.ordinary_decode_batch(tokens, cache_positions, rope_positions, kv_rows, state_sources,
                                   state_destinations, envelope, hidden, logits);
        ops::scatter(hidden, state_destinations, state.continuation_hidden_store,
                     state.execution.device.stream);
        ops::sample(logits, sampled,
                    dimension(state.execution.parameters.model.resources().public_token_count),
                    ordinary.sampling, cache_positions, ops::kSamplePurposeDecode,
                    state.execution.work, state.execution.device.stream);
        if (mtp != nullptr) {
            // The head appends its cache at each row's position from the target's hidden and the
            // sampled token, as an MTP round's alignment does for an accepted column; it proposes
            // nothing. Its scratch starts after the target step's, which the stream has finished.
            state.execution.work.reset();
            const auto hidden_size = hidden.ne[0];
            qwen3_5::MtpDecodeState& frame = mtp->mtp_frame;
            Tensor mtp_hidden = Tensor(frame.alignment_hidden.data, DType::BF16,
                                       {hidden_size, 1, batch_size});
            card.mtp_forward_decode_batch(
                sampled.view({1, batch_size}), hidden.view({hidden_size, 1, batch_size}),
                cache_positions.view({1, batch_size}), rope_positions.view({1, batch_size}),
                frame.target_valid_columns.slice(0, 0, batch_size),
                frame.mtp_kv_table_rows.slice(0, 0, batch_size), envelope, mtp_hidden);
        }
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, ordinary.egress.data,
                                   sizeof(qwen3_5::OrdinaryDecodeEgress), cudaMemcpyDeviceToHost,
                                   state.execution.device.stream));
        if (state.execution.tripwire != nullptr) {
            state.execution.tripwire->drain(state.execution.device.stream);
        }
    };
}

} // namespace

void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    capture_graph(state, definition, body);
}

void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    run_prepared(state, executable, body);
}

void capture_mtp_plain_decode_batch(MtpPlainBatchContext& state, std::int32_t batch_size,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body(state.ordinary, batch_size, envelope, &state);
    capture_graph(state.ordinary, definition, body);
}

void mtp_plain_decode_batch(MtpPlainBatchContext& state, std::int32_t batch_size,
                            ops::CausalAttentionExecutionEnvelope envelope,
                            DecodeGraphExecutable* executable) {
    auto body = ordinary_batch_body(state.ordinary, batch_size, envelope, &state);
    run_prepared(state.ordinary, executable, body);
}

} // namespace ninfer::models::qwen3_5::execution

namespace ninfer::models::qwen3_5::detail {

namespace {

// A row's relaxed keeps from the round egress: a subset of its accepted drafts.
std::uint64_t checked_relaxed_kept(std::int32_t kept, std::int32_t accepted) {
    if (kept < 0 || kept > accepted) {
        throw std::runtime_error("speculative batch returned an invalid relaxed drafting count");
    }
    return static_cast<std::uint64_t>(kept);
}

} // namespace

void ProgramImpl::discard_numeric_tripwire() noexcept {
    if (!tripwire) { return; }
    try {
        tripwire->clear(device.stream);
        device.synchronize();
    } catch (...) {}
}

void ProgramImpl::report_numeric_tripwire() noexcept {
    if (!tripwire) { return; }
    try {
        const std::optional<ops::NumericTripwireFinding> finding = tripwire->collect();
        if (!finding) { return; }
        const std::optional<std::uint32_t> suppressed = tripwire_throttle.admit(finding->site);
        if (!suppressed || !tripwire_listener) { return; }
        const execution::TripwireGeometry geometry{
            .vocab_size  = parameters.model.config().text.vocab_size,
            .hidden_size = parameters.model.config().text.hidden_size};
        NumericTripwireEvent event;
        event.site               = execution::describe_tripwire_site(finding->site);
        event.element_index      = finding->element_index;
        event.value              = finding->value;
        event.offending_elements = finding->offending_count;
        event.message = execution::format_tripwire_message(*finding, tripwire->abs_limit(), geometry,
                                                           *suppressed);
        tripwire_listener(event);
    } catch (...) {
        // A diagnostic must never fail a decode round.
    }
}

const GdnReplayRecords* ProgramImpl::round_replay_records(std::uint32_t verify_drafts) const {
    if (!replay_records) { return nullptr; }
    if (verify_drafts == max_verify_drafts) { return &*replay_records; }
    for (const NarrowReplayView& view : narrow_replay_views) {
        if (view.records.spec.width == static_cast<std::int32_t>(verify_drafts + 1U)) {
            return &view.records;
        }
    }
    return nullptr;
}

const ops::GdnReplayFoldPlan& ProgramImpl::round_replay_fold(std::uint32_t verify_drafts) const {
    if (!replay_fold) { throw std::logic_error("speculative round has no ReplaySSM fold"); }
    if (verify_drafts == max_verify_drafts) { return *replay_fold; }
    for (const NarrowReplayView& view : narrow_replay_views) {
        if (view.records.spec.width == static_cast<std::int32_t>(verify_drafts + 1U)) {
            return view.fold;
        }
    }
    throw std::logic_error("speculative round width has no ReplaySSM fold");
}

SpeculativeRoundFamily& ProgramImpl::round_family(SpeculativeRoundKind kind, std::uint32_t drafts) {
    SpeculativeRoundFamily* best = nullptr;
    for (SpeculativeRoundFamily& family : round_families) {
        if (family.shape.kind != kind || family.shape.verify_drafts < drafts) { continue; }
        if (best == nullptr || family.shape.verify_drafts < best->shape.verify_drafts) {
            best = &family;
        }
    }
    if (best == nullptr) { throw std::logic_error("no speculative round family holds the round"); }
    return *best;
}

void ProgramImpl::install_sampling(SequenceState& sequence, RequestControl& request,
                                   const ops::SamplingConfig& config) {
    Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(sequence.lane), 1)
                        .view({dimension(parameters.model.resources().public_token_count)});
    request.sampling_host     = config;
    apply_relaxed_drafting(request.sampling_host);
    request.speculative_stats = SpeculativeStats{
        .backend      = speculative_backend,
        .enabled      = speculative_backend != SpeculativeBackend::None || ngram_draft_tokens != 0,
        .draft_window = draft_window,
        .accepted_per_position = std::vector<std::uint64_t>(draft_window, 0),
        .ngram_draft_tokens    = ngram_draft_tokens,
        .adaptive_draft_tokens = adaptive_draft_tokens,
    };
    request.draft_acceptance = {};
    const bool penalties = request.sampling_host.presence_penalty != 0.0F ||
                           request.sampling_host.frequency_penalty != 0.0F;
    if (penalties) { CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream)); }
    request.sampling_host.token_counts =
        penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    CUDA_CHECK(cudaMemcpyAsync(config_lane.data, &request.sampling_host,
                               sizeof(request.sampling_host), cudaMemcpyHostToDevice,
                               device.stream));
}

void ProgramImpl::apply_relaxed_drafting(ops::SamplingConfig& config) const {
    // The tokenizer's added-token floor; zero, which relaxes nothing, without relaxed drafting.
    config.added_token_floor = relaxed_tokens.added_token_floor;
    if (!relaxed_drafting) { config.relaxed_threshold = 0.0F; }
}

float ProgramImpl::round_relaxed_threshold(const SequenceState& sequence,
                                           const RequestControl& request,
                                           const ops::SamplingMask& mask) const {
    const ops::SamplingConfig& config = request.sampling_host;
    if (!relaxed_drafting || !(config.relaxed_threshold > 0.0F) || !(config.temperature > 0.0F) ||
        mask.words != nullptr) {
        return 0.0F;
    }
    // A tool call's name and arguments are sampled exactly.
    if (ops::ledger_in_tool_call(sequence.ledger, relaxed_tokens.tool_call_open,
                                 relaxed_tokens.tool_call_close)) {
        return 0.0F;
    }
    return config.relaxed_threshold;
}

void ProgramImpl::refresh_draft_context_rows(std::span<const std::uint32_t> lanes) {
    if (!draft_context_rows) { return; }
    for (const std::uint32_t lane : lanes) {
        const std::vector<TokenId>& ledger = active_sequence(lane).ledger;
        std::size_t& noted                 = draft_context_rows_noted[lane];
        // A ledger rewound below what was noted notes its new tail; the ids it no longer holds
        // stay until the lane is released.
        noted = std::min(noted, ledger.size());
        draft_context_rows->note(static_cast<int>(lane),
                                 std::span<const TokenId>(ledger).subspan(noted));
        noted = ledger.size();
    }
    if (draft_context_rows->version() == draft_context_rows_version) { return; }
    // The previous upload has to have read the pinned copy before it is rewritten.
    draft_context_rows_uploaded->synchronize();
    const std::span<const std::int32_t> slots = draft_context_rows->slots();
    std::memcpy(draft_context_rows_host->data(), slots.data(), slots.size_bytes());
    CUDA_CHECK(cudaMemcpyAsync(io.draft_context_rows.data, draft_context_rows_host->data(),
                               slots.size_bytes(), cudaMemcpyHostToDevice, device.stream));
    draft_context_rows_uploaded->record(device.stream);
    draft_context_rows_version = draft_context_rows->version();
}

void ProgramImpl::copy_tail(SequenceState& sequence, const Tensor& source) {
    if (source.dtype != DType::BF16 ||
        source.ne[0] != dimension(parameters.model.config().text.hidden_size) ||
        source.ne[1] != 1) {
        throw std::logic_error("target tail hidden has an invalid shape");
    }
    CUDA_CHECK(cudaMemcpyAsync(sequence.tail_hidden.data, source.data, sequence.tail_hidden.bytes(),
                               cudaMemcpyDeviceToDevice, device.stream));
    sequence.tail_hidden_valid = true;
}

void ProgramImpl::copy_round_token() {
    CUDA_CHECK(cudaMemcpyAsync(host_tokens, io.token.data, sizeof(TokenId), cudaMemcpyDeviceToHost,
                               device.stream));
}

void ProgramImpl::mark_workspace_usage(std::size_t phase_bytes) noexcept {
    workspace_logical_peak_bytes = std::max(workspace_logical_peak_bytes, phase_bytes);
}

void ProgramImpl::enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                                std::span<const std::uint32_t> starts,
                                                std::span<const std::uint32_t> counts) {
    if (!is_masked_draft_backend(speculative_backend) || !dflash || !io.dflash_decode ||
        lanes.empty() || lanes.size() > max_concurrency || starts.size() != lanes.size() ||
        counts.size() != lanes.size()) {
        throw std::logic_error("DFlash context append has invalid membership");
    }

    // A terminal round appends at most its own verified columns; pending features and append
    // positions are allocated at the widest family.
    const std::uint32_t append_width = max_verify_drafts + 1U;
    std::uint32_t minimum_count      = append_width;
    std::uint32_t maximum_count      = 0;
    *dflash_host_ingress             = {};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || counts[row] == 0 || counts[row] > append_width ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("DFlash context append contains an invalid row");
        }
        SequenceState& sequence   = active_sequence(lane);
        dflash_host_ingress->steering[row] = sequence.steering;
        const std::uint32_t start = starts[row];
        const std::uint64_t end64 = static_cast<std::uint64_t>(start) + counts[row];
        const std::uint32_t end   = static_cast<std::uint32_t>(end64);
        if (!sequence.kv || text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            (backend_kv_cache() && (!sequence.kv->backend ||
                                    backend_kv_addresses->bound_row(*sequence.kv->backend) < 0)) ||
            end64 > capacity) {
            throw std::logic_error("DFlash context append is outside retained target storage");
        }
        dflash_host_ingress->context_frontiers[row] =
            checked_i32(start, "DFlash append context frontier");
        dflash_host_ingress->execution_frontiers[row] =
            checked_i32(end, "DFlash append target frontier");
        dflash_host_ingress->dflash_kv_table_rows[row] =
            sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
        dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(lane);
        const StateImageSelectors selectors               = state_selectors(sequence);
        dflash_host_ingress->state_source_slots[row]      = selectors.source;
        dflash_host_ingress->state_destination_slots[row] = selectors.destination;
        // Context append writes only the draft caches. Target execution owns Main KV
        // coverage, including any uncommitted suffix that survives until the round is settled.
        // DFlash2 has only fixed cyclic state; DFlash also grows its Full backend KV here.
        if (sequence.kv->backend) {
            backend_kv_addresses->ensure_mapped_to_tokens(*sequence.kv->backend, end,
                                                          compute_streams);
        }
        minimum_count = std::min(minimum_count, counts[row]);
        maximum_count = std::max(maximum_count, counts[row]);
    }

    qwen3_5::DFlashDecodeState& frame = *io.dflash_decode;
    CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, dflash_host_ingress,
                               qwen3_5::kDFlashDecodeIngressNeuralBytes, cudaMemcpyHostToDevice,
                               device.stream));
    const auto batch                = static_cast<std::int32_t>(lanes.size());
    Tensor active_lane_tensor       = frame.active_lanes.slice(0, 0, batch);
    Tensor state_destination_tensor = frame.state_destination_slots.slice(0, 0, batch);
    Tensor device_starts            = frame.context_frontiers.slice(0, 0, batch);
    Tensor device_ends              = frame.execution_frontiers.slice(0, 0, batch);
    Tensor table_rows               = frame.dflash_kv_table_rows.slice(0, 0, batch);
    Tensor positions                = frame.append_positions.slice(1, 0, batch);
    Tensor device_counts            = frame.append_counts.slice(0, 0, batch);

    work.reset();
    Tensor features =
        work.alloc(DType::BF16, {dimension(parameters.draft->feature_projection.weight.k),
                                 static_cast<std::int32_t>(append_width), batch});
    ops::prepare_ragged_prefix(dflash->pending_features, active_lane_tensor, device_starts,
                               device_ends, features, positions, device_counts, device.stream);

    execution::DFlashAppendContext state{{device, parameters, work, state_images->linear_or_null(0),
                                          replay_records ? &*replay_records : nullptr, io,
                                          prefill_hidden, prefill_chunk, proposal_head, stage_runtime.get()},
                                         *dflash};
    mark_workspace_usage(workspace_plan.dflash_context);
    execution::dflash_append_context(state, features, positions, device_counts,
                                     state_destination_tensor, table_rows,
                                     {minimum_count, maximum_count});
}

void ProgramImpl::validate_licensed_tokens(std::span<const TokenId> tokens) const {
    for (const TokenId token : tokens) {
        if (token < 0 || token >= dimension(parameters.model.resources().public_token_count)) {
            throw std::runtime_error("target returned a token outside the public token domain");
        }
    }
}

bool ProgramImpl::license_tokens(std::span<TokenId> tokens) const noexcept {
    const std::int64_t limit = dimension(parameters.model.resources().public_token_count);
    bool inside              = true;
    for (TokenId& token : tokens) {
        if (token < 0 || token >= limit) {
            token  = 0;
            inside = false;
        }
    }
    return inside;
}

runtime::BatchedGeneratedRound ProgramImpl::decode_ordinary_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks, bool mtp_plain) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeOrdinaryRound, nvtx::Category::Decode,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (mtp_plain ? speculative_backend != SpeculativeBackend::Mtp || !io.ordinary ||
                        !io.mtp_decode || decoder->mtp_cache() == nullptr
                  : speculative_backend != SpeculativeBackend::None) {
        throw std::logic_error("ordinary batch execution requires the ordinary backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("ordinary batch membership is invalid");
    }

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("ordinary batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.prefix_digests.size() != sequence.ledger_frontier ||
            (mtp_plain && (!sequence.kv->backend ||
                           backend_kv_addresses->bound_row(*sequence.kv->backend) < 0 ||
                           sequence.mtp_kv_valid != sequence.execution_frontier))) {
            throw std::logic_error("ordinary batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto start = Clock::now();
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode,
                             static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* executable = nullptr;
        ops::CausalAttentionExecutionEnvelope envelope{maximum_frontier + 1, maximum_frontier + 1};
        // A round with an adapted row runs the adapted graphs, which read each row's slot from
        // the ingress; a base round runs the base graphs, which carry no LoRA work.
        const bool adapted = adapted_round(lanes);
        NgramMatch copy;
        // A window cannot cross a plain decode graph tier: the next tier may
        // accumulate the same keys in a different order.
        const auto tier_end =
            use_cuda_graph && ngram_draft_tokens && !mtp_plain
                ? ordinary_graphs.select(1, maximum_frontier).max_execution_frontier
                : capacity - 1;
        if (!mtp_plain && ngram_draft_tokens && !adapted && !parameters.steering &&
            !(masks && masks->constrained(0)) && !round_logprobs_top_k(lanes) &&
            budgets[0].generated_tokens_remaining > ngram_draft_tokens &&
            tier_end - maximum_frontier >= ngram_draft_tokens) {
            auto& request = requests[lanes.front()];
            if (request.ngram && request.sampling_host.temperature <= 0 &&
                !request.sampling_host.token_counts) {
                // Require the full window. An incomplete match or short budget takes the
                // ordinary graph, so no padded column can append a cache row.
                copy = request.ngram->propose_for_round(
                    active_sequence(lanes.front()).ledger, ngram_draft_tokens, ngram_draft_tokens,
                    request.ngram_backoff.required_match(ngram_min_match));
            }
        }
        const auto width = static_cast<std::uint32_t>(copy.tokens.size() + 1);
        if (width > 1) {
            envelope = {maximum_frontier + 1, maximum_frontier + width};
            if (use_cuda_graph) {
                auto& profile = lookup_graphs.select(1, maximum_frontier);
                envelope = {profile.min_execution_frontier + 1, profile.max_execution_frontier + 1};
                executable = &lookup_graphs.install(profile);
            }
        } else if (use_cuda_graph) {
            DecodeGraphFamily& graphs = adapted ? ordinary_lora_graphs : ordinary_graphs;
            DecodeGraphProfile& profile =
                graphs.select(static_cast<std::uint32_t>(lanes.size()), maximum_frontier);
            executable = &graphs.install(profile);
            envelope   = {profile.min_execution_frontier + 1, profile.max_execution_frontier + 1};
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence            = active_sequence(lanes[row]);
            const RequestControl& request      = requests[lanes[row]];
            const std::uint32_t frontier       = sequence.execution_frontier;
            ordinary_host_ingress->tokens[row] = sequence.ledger.back();
            ordinary_host_ingress->cache_positions[row] =
                checked_i32(frontier, "ordinary batch position");
            ordinary_host_ingress->rope_positions[row] =
                checked_i32(frontier, "ordinary batch RoPE position") + sequence.rope_delta;
            ordinary_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            const StateImageSelectors selectors                 = state_selectors(sequence);
            ordinary_host_ingress->state_source_slots[row]      = selectors.source;
            ordinary_host_ingress->state_destination_slots[row] = selectors.destination;
            ordinary_host_ingress->lora[row]                    = sequence.lora;
            ordinary_host_ingress->steering[row]                = sequence.steering;
            ordinary_host_ingress->sampling[row]                = request.sampling_host;
            ordinary_host_ingress->sampling[row].mask           = fill_grammar_mask(masks, row, {});
            if (mtp_plain) {
                mtp_host_ingress->mtp_kv_table_rows[row] =
                    backend_kv_addresses->bound_row(*sequence.kv->backend);
                mtp_host_ingress->target_valid_columns[row] = 1;
            }
            if (width > 1) {
                ordinary_host_ingress->lookup_width = static_cast<std::int32_t>(width);
                for (std::uint32_t i = 1; i < width; ++i) {
                    ordinary_host_ingress->tokens[i] = copy.tokens[i - 1];
                    ordinary_host_ingress->cache_positions[i] =
                        checked_i32(frontier + i, "copy position");
                    ordinary_host_ingress->rope_positions[i] =
                        ordinary_host_ingress->cache_positions[i] + sequence.rope_delta;
                }
            }
            ensure_sequence_kv_mapped(sequence, frontier + width, mtp_plain ? frontier + 1 : 0);
        }

        execution::OrdinaryBatchContext schedule_state{
            {device, parameters, work, state_images->linear_or_null(0),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, stage_runtime.get(), tripwire.get(), {}, adapted},
            decoder->text_kv,
            *io.ordinary,
            *ordinary_host_ingress,
            *ordinary_host_egress,
            state_images->continuation_hidden_store()};

        if (width > 1) schedule_state.lookup_width = static_cast<std::int32_t>(width);
        mark_workspace_usage(workspace_plan.ordinary_round);
        if (mtp_plain) {
            execution::MtpPlainBatchContext plain{schedule_state, *decoder->mtp_cache(),
                                                  *io.mtp_decode, *mtp_host_ingress};
            execution::mtp_plain_decode_batch(plain, static_cast<std::int32_t>(lanes.size()),
                                              envelope, executable);
        } else {
            execution::ordinary_decode_batch(schedule_state,
                                             static_cast<std::int32_t>(lanes.size()), envelope,
                                             executable);
        }
        // Token log-probabilities for the rows that asked, from the logits the sampler just read.
        std::optional<qwen3_5::LogprobsOutput> logprobs;
        if (const auto top_k = round_logprobs_top_k(lanes)) {
            const auto batch = static_cast<std::int32_t>(lanes.size());
            logprobs.emplace(logprobs_views(static_cast<std::uint32_t>(batch), *top_k));
            enqueue_logprobs(io.ordinary->logits.slice(1, 0, batch),
                             io.ordinary->sampled_tokens.slice(0, 0, batch), *logprobs);
        }
        submit_range.reset();
        timing.begin_wait();
        {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        }
        timing.end_wait();
        report_numeric_tripwire();
        if (logprobs) { read_logprobs(lanes, *logprobs, 1, nullptr); }

        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence    = active_sequence(lanes[row]);
            RequestControl& request    = requests[lanes[row]];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            if (width > 1) {
                // Each target column predicts the next ID. Publish the matched prefix and
                // the first correction (or the bonus after a complete match).
                auto& ids              = ordinary_host_egress->sampled_tokens;
                std::uint32_t accepted = 0;
                while (accepted < width - 1 && ids[accepted] == copy.tokens[accepted]) ++accepted;
                const auto produced = accepted + 1;
                std::span<TokenId> licensed(ids.data(), produced);
                if (!license_tokens(licensed)) token_domain_faults[row] = true;
                lookup_count = static_cast<std::int32_t>(produced);
                auto& stats  = request.speculative_stats;
                ++stats.rounds;
                ++stats.ngram_rounds;
                stats.ngram_drafted_tokens += width - 1;
                stats.drafted_tokens += width - 1;
                stats.ngram_accepted_tokens += accepted;
                stats.accepted_tokens += accepted;
                request.ngram_backoff.record(width - 1, accepted);
                request.pending   = PendingCandidate{.kind          = PendingKind::Speculative,
                                                     .base_E        = base_E,
                                                     .base_S        = base_S,
                                                     .produced      = produced,
                                                     .verify_drafts = width - 1};
                request.lifecycle = Lifecycle::Pending;
                request.timings.decode_seconds += seconds;
                return {.tokens     = std::span<const TokenId>(ids.data(), width),
                        .row_counts = std::span<const std::int32_t>(&lookup_count, 1),
                        .row_stride = width,
                        .timing     = timing.finish()};
            }
            if (!mtp_plain && ngram_draft_tokens) ++request.speculative_stats.fallback_steps;
            TokenId& token             = ordinary_host_egress->sampled_tokens[row];
            if (!license_tokens(std::span<TokenId>(&token, 1))) { token_domain_faults[row] = true; }
            sequence.text_kv_valid = base_E + 1;
            if (mtp_plain) {
                // The head advanced over the round's token; the round drafted nothing.
                sequence.mtp_kv_valid    = base_E + 1;
                sequence.mtp_draft_count = 0;
                request.speculative_stats.fallback_steps += 1;
            }
            commit_sequence_kv(sequence, sequence.text_kv_valid,
                               mtp_plain ? sequence.mtp_kv_valid : 0);
            sequence.tail_hidden_valid = true;
            sequence.ledger.push_back(token);
            sequence.prefix_identity.append_generated(1, sequence.rope_delta);
            sequence.prefix_digests.append_generated(std::span<const TokenId>(&token, 1),
                                                     sequence.rope_delta);
            request.pending   = PendingCandidate{.kind          = PendingKind::Ordinary,
                                                 .base_E        = base_E,
                                                 .base_S        = base_S,
                                                 .prompt_tokens = 0,
                                                 .produced      = 1};
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens =
                std::span<const TokenId>(ordinary_host_egress->sampled_tokens.data(), lanes.size()),
            .timing = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        } catch (...) {}
        discard_numeric_tripwire();
        timing.end_wait();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_mtp_plain_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    return decode_ordinary_batch(lanes, budgets, failed_timing, masks, true);
}

// Mixed speculation (an n-gram copy beside --spec mtp), runtime knobs. NINFER_MTP_COPY_OFF=1 stops
// the copy proposals (the round is then the neural family's, as without --ngram-draft-tokens);
// NINFER_MTP_COPY_MIN=N sets the fewest copied drafts that turn a round into a copy round (a
// copy round verifies the copy window's columns, so a short copy costs more than it saves).
static bool mixed_speculation_disabled() {
    static const bool off = [] {
        const char* value = std::getenv("NINFER_MTP_COPY_OFF");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return off;
}

static std::size_t mixed_speculation_minimum_copy() {
    static const std::size_t minimum = [] {
        const char* value = std::getenv("NINFER_MTP_COPY_MIN");
        const long parsed = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
        return static_cast<std::size_t>(parsed > 0 ? parsed : 4);
    }();
    return minimum;
}

runtime::BatchedGeneratedRound ProgramImpl::decode_mtp_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    if (lanes.empty() || lanes.size() > max_concurrency) {
        throw std::invalid_argument("MTP batch membership is invalid");
    }
    // The round's drafts follow its batch width (mtp_batch_window): a wide batch verifies fewer
    // columns a row, so its routed experts cover less of the bank. A width that drafts nothing
    // runs the plain step, which still advances the MTP head.
    const std::uint32_t window = mtp_batch_window[lanes.size() - 1U];
    if (window == 0) { return decode_mtp_plain_batch(lanes, budgets, failed_timing, masks); }
    nvtx::ScopedRange round_range(nvtx::Name::DecodeMtpRound, nvtx::Category::Mtp,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (speculative_backend != SpeculativeBackend::Mtp || !io.mtp_decode ||
        decoder->mtp_cache() == nullptr) {
        throw std::logic_error("MTP batch execution requires the MTP backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("MTP batch membership is invalid");
    }

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("MTP batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv || !sequence.kv->backend ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            backend_kv_addresses->bound_row(*sequence.kv->backend) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.mtp_kv_valid != sequence.execution_frontier ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.prefix_digests.size() != sequence.ledger_frontier ||
            sequence.mtp_draft_count > draft_window) {
            throw std::logic_error("MTP batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto started = Clock::now();
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeMtpSubmit, nvtx::Category::Mtp,
                             static_cast<std::uint64_t>(lanes.size()));
        // Mixed speculation (--ngram-draft-tokens beside --spec mtp): a lone row whose committed
        // tail already occurred in its request proposes the copy that followed it there; a round
        // with a long enough copy verifies it at the copy family's width (the copy replaces the
        // MTP proposal for that round; the MTP head still proposes the next round's drafts from
        // the verified state). Otherwise the round is the neural family's, unchanged.
        std::array<NgramMatch, kMaximumConcurrency> copies{};
        bool copy_round = false;
        if (ngram_draft_tokens != 0 && lanes.size() == 1 && !mixed_speculation_disabled()) {
            const TokenId domain = dimension(parameters.model.resources().public_token_count);
            RequestControl& request = requests[lanes[0]];
            if (request.ngram) {
                copies[0] = request.ngram->propose_for_round(
                    active_sequence(lanes[0]).ledger, ngram_draft_tokens, window,
                    request.ngram_backoff.required_match(ngram_min_match));
                std::vector<TokenId>& tokens = copies[0].tokens;
                tokens.erase(std::find_if(tokens.begin(), tokens.end(),
                                          [domain](TokenId token) {
                                              return token < 0 || token >= domain;
                                          }),
                             tokens.end());
                copy_round = tokens.size() >= mixed_speculation_minimum_copy();
            }
        }
        const auto copies_row = [&](std::size_t row) {
            return copy_round && !copies[row].tokens.empty();
        };
        SpeculativeRoundFamily& family =
            copy_round ? round_family(SpeculativeRoundKind::Copy, ngram_draft_tokens)
                       : round_family(SpeculativeRoundKind::Neural, window);
        const std::uint32_t verify_drafts = family.shape.verify_drafts;
        const std::uint32_t width         = verify_drafts + 1U;

        DecodeGraphExecutable* forward = nullptr;
        DecodeGraphExecutable* finish  = nullptr;
        execution::MtpCausalAttentionEnvelopes envelopes =
            mtp_causal_attention_envelopes(maximum_frontier, verify_drafts, window, capacity);
        // A round with an adapted row runs the adapted Forward graphs (the target verification
        // reads each row's slot from the ingress); Finish runs no target layer and is shared.
        const bool adapted = adapted_round(lanes);
        if (use_cuda_graph) {
            DecodeGraphFamily& forwards = adapted ? family.lora_forward : family.forward;
            const auto batch = static_cast<std::uint32_t>(lanes.size());
            auto& profile    = forwards.select(batch, maximum_frontier);
            auto& completion = family.finish.select(batch, maximum_frontier);
            forward          = &forwards.install(profile);
            finish           = &family.finish.install(completion);
            envelopes = mtp_causal_attention_envelopes(profile.max_execution_frontier,
                                                       verify_drafts, window, capacity);
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = active_sequence(lanes[row]);
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                    ? budgets[row].generated_tokens_remaining - 1
                                                    : 0;
            const std::uint32_t extent = std::min(
                {copies_row(row) ? static_cast<std::uint32_t>(copies[row].tokens.size())
                                 : std::min(sequence.mtp_draft_count, window),
                 verify_drafts, max_by_budget, capacity - sequence.execution_frontier - 1});
            mtp_host_ingress->anchors[row]        = sequence.ledger.back();
            mtp_host_ingress->base_frontiers[row] = checked_i32(frontier, "MTP batch frontier");
            mtp_host_ingress->remaining_budgets[row] =
                checked_i32(budgets[row].generated_tokens_remaining, "MTP batch remaining budget");
            mtp_host_ingress->current_extents[row]      = static_cast<std::int32_t>(extent);
            mtp_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1);
            for (std::uint32_t j = 0; j < verify_drafts; ++j) {
                mtp_host_ingress->current_drafts[row * verify_drafts + j] =
                    j < extent ? (copies_row(row) ? copies[row].tokens[j] : sequence.mtp_drafts[j])
                               : sequence.ledger.back();
            }
            for (std::uint32_t j = 0; j < width; ++j) {
                const std::uint32_t position = frontier + std::min(j, extent);
                mtp_host_ingress->target_rope_positions[row * width + j] =
                    checked_i32(position, "MTP batch RoPE position") + sequence.rope_delta;
            }
            mtp_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            mtp_host_ingress->mtp_kv_table_rows[row] =
                backend_kv_addresses->bound_row(*sequence.kv->backend);
            const StateImageSelectors selectors            = state_selectors(sequence);
            mtp_host_ingress->state_source_slots[row]      = selectors.source;
            mtp_host_ingress->state_destination_slots[row] = selectors.destination;
            mtp_host_ingress->rope_deltas[row]             = sequence.rope_delta;
            mtp_host_ingress->lora[row]                    = sequence.lora;
            mtp_host_ingress->steering[row]                = sequence.steering;
            mtp_host_ingress->sampling[row]                = request.sampling_host;
            mtp_host_ingress->sampling[row].mask           = bind_grammar_mask(masks, row);
            mtp_host_ingress->sampling[row].relaxed_threshold =
                round_relaxed_threshold(sequence, request, mtp_host_ingress->sampling[row].mask);
            ensure_sequence_kv_mapped(sequence, frontier + extent + 1,
                                      std::min(capacity, frontier + extent + draft_window));
        }
        refresh_draft_context_rows(lanes);

        qwen3_5::MtpDecodeState frame = io.mtp_decode->verification_view(verify_drafts, window);
        execution::MtpBatchContext schedule_state{{device, parameters, work, state_images->linear_or_null(0),
                                                   round_replay_records(verify_drafts), io,
                                                   prefill_hidden, prefill_chunk, proposal_head, stage_runtime.get(),
                                                   tripwire.get(), {}, adapted},
                                                  decoder->text_kv,
                                                  *decoder->mtp_cache(),
                                                  frame,
                                                  *mtp_host_ingress,
                                                  *mtp_host_egress,
                                                  state_images->continuation_hidden_store()};

        mark_workspace_usage(workspace_plan.mtp_round);
        const auto batch = static_cast<std::int32_t>(lanes.size());
        execution::mtp_decode_batch(schedule_state, batch, verify_drafts, window, envelopes,
                                    forward, execution::SpeculativePhase::Forward);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const auto extent = static_cast<std::size_t>(mtp_host_ingress->current_extents[row]);
            (void)fill_grammar_mask(masks, row,
                                    {copies_row(row) ? copies[row].tokens.data()
                                                     : active_sequence(lanes[row]).mtp_drafts.data(),
                                     extent});
        }
        execution::mtp_decode_batch(schedule_state, batch, verify_drafts, window, envelopes,
                                    finish, execution::SpeculativePhase::Finish);
        // Token log-probabilities for the rows that asked: the target's verify logits, one column
        // per licensed position (row-major, `width` columns a row).
        std::optional<qwen3_5::LogprobsOutput> logprobs;
        if (const auto top_k = round_logprobs_top_k(lanes)) {
            const std::int32_t columns = static_cast<std::int32_t>(width) * batch;
            logprobs.emplace(logprobs_views(static_cast<std::uint32_t>(columns), *top_k));
            enqueue_logprobs(Tensor(frame.target_logits.data, DType::BF16,
                                    {frame.target_logits.ne[0],
                                     frame.target_logits.ne[1] * frame.target_logits.ne[2]})
                                 .slice(1, 0, columns),
                             Tensor(frame.licensed_tokens.data, DType::I32,
                                    {frame.licensed_tokens.ne[0] * frame.licensed_tokens.ne[1]})
                                 .slice(0, 0, columns),
                             *logprobs);
        }
        submit_range.reset();
        timing.begin_wait();
        {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeMtpWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        }
        timing.end_wait();
        report_numeric_tripwire();
        if (logprobs) {
            read_logprobs(lanes, *logprobs, width, mtp_host_egress->licensed_counts.data());
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = active_sequence(lanes[row]);
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = mtp_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = mtp_host_egress->accepted_drafts[row];
            const std::int32_t next_i     = mtp_host_egress->next_extents[row];
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || next_i < 0 ||
                next_i > static_cast<std::int32_t>(window) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("MTP batch returned invalid row metadata");
            }
            const std::span<TokenId> row_tokens(mtp_host_egress->licensed_tokens.data() +
                                                    row * width,
                                                static_cast<std::size_t>(count_i));
            if (!license_tokens(row_tokens)) { token_domain_faults[row] = true; }
            const std::uint32_t pcur =
                static_cast<std::uint32_t>(mtp_host_ingress->current_extents[row]);
            if (pcur == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += pcur;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                if (copies_row(row)) {
                    request.speculative_stats.ngram_rounds += 1;
                    request.speculative_stats.ngram_drafted_tokens += pcur;
                    request.speculative_stats.ngram_accepted_tokens +=
                        static_cast<std::uint32_t>(accepted_i);
                    request.ngram_backoff.record(pcur, static_cast<std::uint32_t>(accepted_i));
                } else {
                    for (std::int32_t i = 0; i < accepted_i; ++i) {
                        request.speculative_stats
                            .accepted_per_position[static_cast<std::size_t>(i)] += 1;
                    }
                }
                if (relaxed_drafting) {
                    request.speculative_stats.relaxed_kept +=
                        checked_relaxed_kept(mtp_host_egress->relaxed_kept[row], accepted_i);
                }
            }
            request.pending = PendingCandidate{
                .kind          = PendingKind::Speculative,
                .base_E        = base_E,
                .base_S        = base_S,
                .prompt_tokens = 0,
                .produced      = static_cast<std::uint32_t>(count_i),
                .verify_drafts = verify_drafts,
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(mtp_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeMtpWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        } catch (...) {}
        discard_numeric_tripwire();
        timing.end_wait();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_dflash_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeDFlashRound, nvtx::Category::DFlash,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (!is_masked_draft_backend(speculative_backend) || !io.dflash_decode || !dflash) {
        throw std::logic_error("DFlash batch execution requires the DFlash backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("DFlash batch membership is invalid");
    }

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("DFlash batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            (backend_kv_cache() && (!sequence.kv->backend ||
                                    backend_kv_addresses->bound_row(*sequence.kv->backend) < 0)) ||
            sequence.execution_frontier >= capacity ||
            sequence.text_kv_valid != sequence.execution_frontier ||
            sequence.dflash_context_frontier > sequence.execution_frontier ||
            // Catch-up covers the previous round's verified columns, from any family.
            sequence.execution_frontier - sequence.dflash_context_frontier >
                max_verify_drafts + 1U ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.prefix_digests.size() != sequence.ledger_frontier) {
            throw std::logic_error("DFlash batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto started = Clock::now();
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeDFlashSubmit, nvtx::Category::DFlash,
                             static_cast<std::uint64_t>(lanes.size()));
        // N-gram copies: a row whose committed tail already occurred in its request proposes what
        // followed it there. A round with a copy verifies at the copy family's width; at batch one
        // the draft model does not run, above it the draft model proposes for the rows without a
        // copy. Otherwise the round is the neural family's. A copy is sized by its window and the
        // context room, never by the output budget, so a budget-limited round runs the same family,
        // and therefore the same arithmetic, as an unlimited one (Infernix 53489da2).
        std::array<NgramMatch, kMaximumConcurrency> copies{};
        bool copy_round = false;
        if (ngram_draft_tokens != 0 && lanes.size() <= copy_round_batch_limit(draft_window)) {
            const TokenId domain = dimension(parameters.model.resources().public_token_count);
            std::uint32_t longest = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                RequestControl& request = requests[lanes[row]];
                if (!request.ngram) { continue; }
                copies[row] = request.ngram->propose_for_round(
                    active_sequence(lanes[row]).ledger, ngram_draft_tokens, draft_window,
                    request.ngram_backoff.required_match(ngram_min_match));
                // Sources are tokenized text, so a copy stays in the public token domain; one that
                // leaves it ends there.
                std::vector<TokenId>& tokens = copies[row].tokens;
                tokens.erase(std::find_if(tokens.begin(), tokens.end(),
                                          [domain](TokenId token) {
                                              return token < 0 || token >= domain;
                                          }),
                             tokens.end());
                longest = std::max(longest, static_cast<std::uint32_t>(tokens.size()));
            }
            copy_round =
                longest >= copy_round_minimum_drafts(static_cast<std::uint32_t>(lanes.size()));
            // Beside a partner, the round widens only rows that can absorb it: a row without a
            // copy must have the balance for the wider round (NgramPartnerBalance).
            if (copy_round && lanes.size() > 1) {
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    if (copies[row].tokens.empty() && !requests[lanes[row]].ngram_partner.can_widen()) {
                        copy_round = false;
                    }
                }
            }
        }
        // A neural round runs the wide family, or with the adaptive draft window whichever of the
        // two the rows' recent acceptance favours. The choice depends only on past rounds'
        // outcomes, never on the output budget, so a budget-limited round runs the family an
        // unlimited one would. Every row is verified by the target at the round's own width, so the
        // window changes speed and never which drafts are accepted.
        std::uint32_t neural_window = draft_window;
        if (!copy_round && draft_window_selector.enabled()) {
            std::array<DraftAcceptanceEstimate, kMaximumConcurrency> estimates;
            // The selector's dwell belongs to one set of lanes sharing rounds: a different set
            // (another batch size, a lane's request finishing or being replaced) or a request
            // that has not yet had a neural round starts again on the configured window.
            std::uint64_t lane_set = 0;
            bool fresh_request     = false;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                estimates[row] = requests[lanes[row]].draft_acceptance;
                lane_set |= std::uint64_t{1} << lanes[row];
                fresh_request = fresh_request || estimates[row].rounds() == 0;
            }
            if (fresh_request || lane_set != draft_window_lane_set) {
                // The round that starts over runs the configured window outright: choose() would
                // recompute both candidates and a cheap measured narrow round can win even on
                // the zero-history prior.
                draft_window_selector.reset();
                draft_window_lane_set = lane_set;
            } else {
                neural_window = draft_window_selector.choose(
                    std::span<const DraftAcceptanceEstimate>(estimates.data(), lanes.size()),
                    narrow_round_cost[lanes.size()], wide_round_cost[lanes.size()]);
            }
        }
        // Every row of a round verifies at its family's width; the frame, egress and ReplaySSM
        // records are viewed at it.
        SpeculativeRoundFamily& family =
            copy_round ? round_family(SpeculativeRoundKind::Copy, ngram_draft_tokens)
                       : round_family(SpeculativeRoundKind::Neural, neural_window);
        const std::uint32_t verify_drafts = family.shape.verify_drafts;
        const std::uint32_t width         = verify_drafts + 1U;
        // In a copy round a row without a copy verifies the draft model's neural window.
        const auto copies_row = [&](std::size_t row) {
            return copy_round && !copies[row].tokens.empty();
        };
        const auto row_extent = [&](std::size_t row) {
            const std::uint32_t remaining     = budgets[row].generated_tokens_remaining;
            const std::uint32_t max_by_budget = remaining > 1 ? remaining - 1U : 0U;
            const std::uint32_t proposed =
                copies_row(row) ? static_cast<std::uint32_t>(copies[row].tokens.size())
                                : std::min(verify_drafts, draft_window);
            return std::min({proposed, max_by_budget,
                             capacity - active_sequence(lanes[row]).execution_frontier - 1U});
        };
        std::uint32_t maximum_target_tokens = 1;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            maximum_target_tokens =
                std::max(maximum_target_tokens,
                         active_sequence(lanes[row]).execution_frontier + row_extent(row) + 1U);
        }
        // A round catches its rows' draft context up at its own width. A row whose previous round
        // verified more columns than that (a copy round before a neural one) is caught up first,
        // so a round that never follows a copy pays no copy-width work.
        {
            std::array<std::uint32_t, kMaximumConcurrency> behind_lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> behind_starts{};
            std::array<std::uint32_t, kMaximumConcurrency> behind_counts{};
            std::size_t behind = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const SequenceState& sequence = active_sequence(lanes[row]);
                const std::uint32_t gap =
                    sequence.execution_frontier - sequence.dflash_context_frontier;
                if (gap > width) {
                    behind_lanes[behind]  = lanes[row];
                    behind_starts[behind] = sequence.dflash_context_frontier;
                    behind_counts[behind] = gap;
                    ++behind;
                }
            }
            if (behind != 0) {
                enqueue_dflash_context_append(std::span(behind_lanes.data(), behind),
                                              std::span(behind_starts.data(), behind),
                                              std::span(behind_counts.data(), behind));
                // The append's ingress transfer reads the pinned host ingress this round rewrites.
                device.synchronize();
                for (std::size_t row = 0; row < behind; ++row) {
                    SequenceState& sequence          = active_sequence(behind_lanes[row]);
                    sequence.dflash_context_frontier = sequence.execution_frontier;
                }
            }
        }
        bool constrained = false;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            grammar_dead_positions[row] = 0;
            constrained |= masks && masks->constrained(row);
        }
        DecodeGraphExecutable* forward       = nullptr;
        DecodeGraphExecutable* finish        = nullptr;
        execution::DFlashEnvelopes envelopes = dflash_envelopes(maximum_frontier, verify_drafts);
        ops::CausalAttentionExecutionEnvelope target_envelope{1, maximum_target_tokens};
        // A round with an adapted row runs the adapted Forward graphs (the target verification
        // reads each row's slot from the ingress); Finish runs no target layer and is shared.
        const bool adapted = adapted_round(lanes);
        if (use_cuda_graph) {
            DecodeGraphFamily& forwards = adapted ? family.lora_forward : family.forward;
            const auto batch = static_cast<std::uint32_t>(lanes.size());
            auto& profile    = forwards.select(batch, maximum_frontier);
            auto& completion = family.finish.select(batch, maximum_frontier);
            forward          = &forwards.install(profile);
            finish           = &family.finish.install(completion);
            envelopes        = dflash_envelopes(profile.max_execution_frontier, verify_drafts);
            target_envelope = {
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(profile.max_execution_frontier) +
                                     verify_drafts + 1ULL))};
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = active_sequence(lanes[row]);
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t extent        = row_extent(row);
            dflash_host_ingress->anchors[row] = sequence.ledger.back();
            dflash_host_ingress->execution_frontiers[row] =
                checked_i32(frontier, "DFlash batch frontier");
            dflash_host_ingress->context_frontiers[row] =
                checked_i32(sequence.dflash_context_frontier, "DFlash context frontier");
            // The draft model always proposes its own block, also beside copies; the narrow neural
            // family proposes at its own width.
            dflash_host_ingress->proposal_valid_columns[row] =
                static_cast<std::int32_t>(std::min(draft_window, verify_drafts) + 1U);
            dflash_host_ingress->proposal_extents[row]       = static_cast<std::int32_t>(extent);
            dflash_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1U);
            for (std::uint32_t column = 0; column < width; ++column) {
                const std::uint32_t position = frontier + std::min(column, extent);
                dflash_host_ingress->target_rope_positions[row * width + column] =
                    checked_i32(position, "DFlash target RoPE position") + sequence.rope_delta;
            }
            dflash_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            dflash_host_ingress->dflash_kv_table_rows[row] =
                sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
            dflash_host_ingress->active_lanes[row]       = static_cast<std::int32_t>(sequence.lane);
            const StateImageSelectors selectors          = state_selectors(sequence);
            dflash_host_ingress->state_source_slots[row] = selectors.source;
            dflash_host_ingress->state_destination_slots[row] = selectors.destination;
            dflash_host_ingress->lora[row]                    = sequence.lora;
            dflash_host_ingress->steering[row]                = sequence.steering;
            dflash_host_ingress->sampling[row]                = request.sampling_host;
            dflash_host_ingress->sampling[row].mask           = bind_grammar_mask(masks, row);
            dflash_host_ingress->sampling[row].relaxed_threshold = round_relaxed_threshold(
                sequence, request, dflash_host_ingress->sampling[row].mask);
            if (copy_round) {
                // The copy at the round's [k, B] layout; columns past it hold the anchor, which
                // verification never reads.
                const std::vector<TokenId>& copy    = copies[row].tokens;
                dflash_host_ingress->copy_rows[row] = copies_row(row) ? 1 : 0;
                for (std::uint32_t step = 0; step < verify_drafts; ++step) {
                    dflash_host_ingress->copy_drafts[row * verify_drafts + step] =
                        step < copy.size() ? copy[step] : sequence.ledger.back();
                }
            }
            ensure_sequence_kv_mapped(sequence, frontier + extent + 1U,
                                      backend_kv_cache() ? frontier : 0U);
        }
        refresh_draft_context_rows(lanes);

        execution::DFlashBatchContext schedule_state{
            {device, parameters, work, state_images->linear_or_null(0), round_replay_records(verify_drafts),
             io, prefill_hidden, prefill_chunk, proposal_head, stage_runtime.get(),
             tripwire.get(), {}, adapted},
            decoder->text_kv,
            *dflash,
            *io.dflash_decode,
            *dflash_host_ingress,
            *dflash_host_egress,
            state_images->continuation_hidden_store(),
            dflash_draft_handoff->tokens(),
            dflash_draft_handoff->ready,
            copy_round,
            draft_window};

        mark_workspace_usage(workspace_plan.dflash_round);
        const auto batch = static_cast<std::int32_t>(lanes.size());
        execution::dflash_decode_batch(schedule_state, batch, verify_drafts, envelopes,
                                       target_envelope, forward,
                                       execution::SpeculativePhase::Forward);
        if (constrained) {
            // The forward graph signals draft readiness before running the target model. A copy
            // round hands off its copies the same way, so masks follow whatever is verified.
            timing.begin_constraint_wait();
            dflash_draft_handoff->ready.synchronize();
            timing.end_constraint_wait();
            timing.resume_submit();
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const auto extent =
                    static_cast<std::size_t>(dflash_host_ingress->proposal_extents[row]);
                (void)fill_grammar_mask(
                    masks, row, schedule_state.host_drafts.subspan(row * verify_drafts, extent));
            }
        }
        execution::dflash_decode_batch(schedule_state, batch, verify_drafts, envelopes,
                                       target_envelope, finish,
                                       execution::SpeculativePhase::Finish);
        // Token log-probabilities for the rows that asked: the target's verify logits, one column
        // per licensed position (row-major, `width` columns a row) at this round's width.
        std::optional<qwen3_5::LogprobsOutput> logprobs;
        if (const auto top_k = round_logprobs_top_k(lanes)) {
            const std::int32_t columns = static_cast<std::int32_t>(width) * batch;
            const auto frame           = io.dflash_decode->narrowed(verify_drafts);
            logprobs.emplace(logprobs_views(static_cast<std::uint32_t>(columns), *top_k));
            enqueue_logprobs(Tensor(frame.target_logits.data, DType::BF16,
                                    {frame.target_logits.ne[0],
                                     frame.target_logits.ne[1] * frame.target_logits.ne[2]})
                                 .slice(1, 0, columns),
                             Tensor(frame.licensed_tokens.data, DType::I32,
                                    {frame.licensed_tokens.ne[0] * frame.licensed_tokens.ne[1]})
                                 .slice(0, 0, columns),
                             *logprobs);
        }
        submit_range.reset();
        timing.begin_wait();
        {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeDFlashWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        }
        timing.end_wait();
        report_numeric_tripwire();
        if (logprobs) {
            read_logprobs(lanes, *logprobs, width, dflash_host_egress->licensed_counts.data());
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        if (!copy_round && draft_window_selector.enabled()) {
            RoundCostEstimate& cost = verify_drafts == adaptive_draft_tokens
                                          ? narrow_round_cost[lanes.size()]
                                          : wide_round_cost[lanes.size()];
            cost.observe(seconds);
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = active_sequence(lanes[row]);
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = dflash_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = dflash_host_egress->accepted_drafts[row];
            const std::uint32_t extent =
                static_cast<std::uint32_t>(dflash_host_ingress->proposal_extents[row]);
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || accepted_i > static_cast<std::int32_t>(extent) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("DFlash batch returned invalid row metadata");
            }
            const std::span<TokenId> row_tokens(dflash_host_egress->licensed_tokens.data() +
                                                    row * width,
                                                static_cast<std::size_t>(count_i));
            if (!license_tokens(row_tokens)) { token_domain_faults[row] = true; }
            if (extent == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += extent;
                request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted_i);
                if (relaxed_drafting) {
                    request.speculative_stats.relaxed_kept +=
                        checked_relaxed_kept(dflash_host_egress->relaxed_kept[row], accepted_i);
                }
                if (copies_row(row)) {
                    request.speculative_stats.ngram_rounds += 1;
                    request.speculative_stats.ngram_drafted_tokens += extent;
                    request.speculative_stats.ngram_accepted_tokens +=
                        static_cast<std::uint32_t>(accepted_i);
                    request.ngram_backoff.record(extent, static_cast<std::uint32_t>(accepted_i));
                    if (lanes.size() > 1) {
                        request.ngram_partner.copied(static_cast<std::uint32_t>(count_i),
                                                     draft_window + 1U);
                    }
                } else {
                    request.draft_acceptance.observe(extent,
                                                     static_cast<std::uint32_t>(accepted_i));
                    if (draft_window_selector.enabled() && !copy_round &&
                        verify_drafts == adaptive_draft_tokens) {
                        request.speculative_stats.adaptive_low_rounds += 1;
                    }
                    if (lanes.size() > 1 && lanes.size() <= copy_round_batch_limit(draft_window) &&
                        ngram_draft_tokens != 0) {
                        if (copy_round) {
                            request.ngram_partner.widened();
                        } else {
                            request.ngram_partner.neural_round();
                        }
                    }
                    for (std::int32_t i = 0; i < accepted_i; ++i) {
                        request.speculative_stats
                            .accepted_per_position[static_cast<std::size_t>(i)] += 1;
                    }
                }
            }
            sequence.dflash_context_frontier = base_E;
            request.pending                  = PendingCandidate{
                                 .kind          = PendingKind::Speculative,
                                 .base_E        = base_E,
                                 .base_S        = base_S,
                                 .prompt_tokens = 0,
                                 .produced      = static_cast<std::uint32_t>(count_i),
                                 .verify_drafts = verify_drafts,
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(dflash_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(dflash_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeDFlashWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            device.synchronize();
        } catch (...) {}
        discard_numeric_tripwire();
        timing.end_wait();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_raw(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    token_domain_faults.fill(false);
    for (auto& entries : round_logprobs) { entries.clear(); }
    if (speculative_backend == SpeculativeBackend::None) {
        return decode_ordinary_batch(lanes, budgets, failed_timing, masks);
    }
    if (speculative_backend == SpeculativeBackend::Mtp) {
        return decode_mtp_batch(lanes, budgets, failed_timing, masks);
    }
    return decode_dflash_batch(lanes, budgets, failed_timing, masks);
}

runtime::ExecutionTiming ProgramImpl::resolve_non_speculative_pending(
    SequenceState& sequence, RequestControl& request, std::uint32_t accepted_tokens, bool terminal,
    std::optional<std::uint32_t> prefix_execution_split_after,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (request.lifecycle != Lifecycle::Pending) {
        throw std::logic_error("pending resolution requires a pending generated round");
    }
    if ((request.pending.kind != PendingKind::Begin &&
         request.pending.kind != PendingKind::Ordinary) ||
        request.pending.produced != 1 || accepted_tokens != 1) {
        throw std::logic_error("non-speculative pending round must commit its single token");
    }

    const std::uint32_t base_ledger_frontier = request.pending.kind == PendingKind::Begin
                                                   ? request.pending.prompt_tokens
                                                   : request.pending.base_S;
    commit_generated_prefix_identity(
        sequence, base_ledger_frontier,
        std::span<const TokenId>(sequence.ledger).subspan(base_ledger_frontier, accepted_tokens),
        prefix_execution_split_after);

    switch (request.pending.kind) {
    case PendingKind::Begin:
        sequence.execution_frontier = request.pending.prompt_tokens;
        sequence.ledger_frontier    = request.pending.prompt_tokens + 1;
        break;
    case PendingKind::Ordinary:
        sequence.execution_frontier = request.pending.base_E + request.pending.produced;
        sequence.ledger_frontier    = request.pending.base_S + request.pending.produced;
        break;
    case PendingKind::Speculative:
    case PendingKind::None:
        throw std::logic_error("non-speculative pending round has an invalid kind");
    }
    if (sequence.ledger_frontier != sequence.execution_frontier + 1 ||
        sequence.ledger.size() != sequence.ledger_frontier ||
        sequence.prefix_identity.size() != sequence.ledger_frontier ||
        sequence.prefix_digests.size() != sequence.ledger_frontier) {
        throw std::logic_error("resolved round did not establish a valid frontier");
    }
    // Begin publishes a sampled token but does not execute it through the target. An exact-hit
    // Fork therefore still names an immutable read source and an unwritten destination here; the
    // first state-mutating decode commit closes it. A suffix prefill already closed its Fork at
    // the committed prefill frontier.
    if (request.pending.kind == PendingKind::Begin && terminal && sequence.state.fork_pending) {
        const StateImageSelectors selectors = state_selectors(sequence);
        timing.resume_submit();
        state_images->copy_slot(selectors.source, selectors.destination, compute_streams);
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        settle_state_fork(sequence);
    } else if (request.pending.kind == PendingKind::Ordinary) {
        settle_state_fork(sequence);
    }
    trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
    if (terminal) { sequence.mtp_draft_count = 0; }
    request.lifecycle = terminal ? Lifecycle::Finishable : Lifecycle::Active;
    request.pending   = {};
    return timing.finish();
}


} // namespace ninfer::models::qwen3_5::detail
