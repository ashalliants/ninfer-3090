#include "models/qwen3_5/program/graph_execution.h"
#include "models/qwen3_5/execution/linear.h"
#include <cmath>
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/execution/workspace.h"

#include "core/nvtx.h"
#include "ops/linear/common/draft_a8.h"
#include "models/qwen3_5/execution/lora.h"
#include "models/qwen3_5/execution/numeric_tripwire.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/rmsnorm_pack_tail.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/draft_tree.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_rows.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/prepare_ragged_prefix.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/speculative_round.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

using detail::DFlashPersistentState;

void require_dflash_state(const PrefillContext& state) {
    if (state.dflash == nullptr || !state.execution.parameters.draft.has_value()) {
        throw std::logic_error("masked draft schedule requires its weights and state");
    }
}

DFlashPersistentState& dflash_state(PrefillContext& state) {
    require_dflash_state(state);
    return *state.dflash;
}

DFlashPersistentState& dflash_state(DFlashBatchContext& state) { return state.dflash; }

DFlashPersistentState& dflash_state(DFlashAppendContext& state) { return state.dflash; }

DFlashFeatureSink prefill_feature_sink_impl(PrefillContext& state,
                                            DFlashFeatureSink::PrefillConsumer consume_prefill,
                                            std::uint32_t prefill_slot,
                                            std::uint32_t initial_captured_mask) {
    {
        require_dflash_state(state);
        const auto& target = state.execution.parameters.model.config().text;
        const auto& config = *state.execution.parameters.model.config().draft;
        DFlashFeatureSink sink{
            .features        = dflash_state(state).prefill_feature_slot(prefill_slot),
            .positions       = dflash_state(state).prefill_position_slot(prefill_slot),
            .layers          = std::span<const std::uint32_t>(config.target_layer_ids),
            .consume_prefill = std::move(consume_prefill),
        };
        sink.captured_mask = initial_captured_mask;
        return sink;
    }
}

// `features` is the [D, width, lanes] logical view of the widest pending-feature buffer (slice
// dimension 1; it keeps the allocated lane and column strides).
DFlashFeatureSink batch_feature_sink_impl(DFlashBatchContext& state, Tensor& features,
                                          const Tensor& lanes, const Tensor& valid_columns,
                                          std::int32_t width, std::int32_t batch_size) {
    {
        const auto& target = state.execution.parameters.model.config().text;
        const auto& config = *state.execution.parameters.model.config().draft;
        return DFlashFeatureSink{
            .batch_features      = &features,
            .batch_lanes         = &lanes,
            .batch_valid_columns = &valid_columns,
            .batch_width         = width,
            .batch_size          = batch_size,
            .layers              = std::span<const std::uint32_t>(config.target_layer_ids),
        };
    }
}

template <class Context>
void append_context_impl(Context& state, const Tensor& features, const Tensor& positions,
                         const Tensor& commit_counts, const Tensor& lanes, const Tensor& table_rows,
                         ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    {
        const auto& target         = state.execution.parameters.model.config().text;
        const auto& config         = *state.execution.parameters.model.config().draft;
        const std::int32_t width   = features.ne[1];
        const std::int32_t batch   = features.ne[2];
        const std::int32_t columns = width * batch;
        nvtx::ScopedRange append_range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash,
                                       static_cast<std::uint64_t>(columns));
        if (width <= 0 || batch <= 0 || features.dtype != DType::BF16 ||
            features.ne[0] !=
                dimension(target.hidden_size * std::uint64_t(config.target_layer_ids.size())) ||
            features.ne[3] != 1 || positions.dtype != DType::I32 || positions.ne[0] != width ||
            positions.ne[1] != batch || commit_counts.dtype != DType::I32 ||
            commit_counts.ne[0] != batch || lanes.dtype != DType::I32 || lanes.ne[0] != batch ||
            table_rows.dtype != DType::I32 || table_rows.ne[0] != batch) {
            throw std::invalid_argument("DFlash context append inputs are invalid");
        }
        const bool replace_local_window =
            batch == 1 && width > dimension(config.sliding_window.value_or(0));
        if (replace_local_window && (envelope.min_count != static_cast<std::uint32_t>(width) ||
                                     envelope.max_count != static_cast<std::uint32_t>(width))) {
            throw std::invalid_argument(
                "DFlash oversized local append requires an exact full-prefix commit");
        }
        const int local_offset =
            replace_local_window ? width - dimension(config.sliding_window.value_or(0)) : 0;
        const int local_width =
            replace_local_window ? dimension(config.sliding_window.value_or(0)) : width;
        const ops::KVCacheAppendPrefixExecutionEnvelope local_envelope{
            replace_local_window
                ? static_cast<std::uint32_t>(dimension(config.sliding_window.value_or(0)))
                : envelope.min_count,
            replace_local_window
                ? static_cast<std::uint32_t>(dimension(config.sliding_window.value_or(0)))
                : envelope.max_count,
        };
        Tensor local_counts = commit_counts;
        if (replace_local_window) {
            if (!state.execution.io.dflash_prefill) {
                throw std::logic_error("DFlash prefill count storage is unavailable");
            }
            local_counts = state.execution.io.dflash_prefill->local_append_count;
            ops::set_i32_scalar(local_counts, dimension(config.sliding_window.value_or(0)),
                                state.execution.device.stream);
        }

        const int projected_width = config.dflash2.has_value() ? local_width : width;
        const Tensor input        = config.dflash2.has_value() && replace_local_window
                                        ? features.slice(1, local_offset, local_width)
                                        : features;
        const auto roots          = workspace::dflash_context(state.execution.work, target, config,
                                                              projected_width * batch);
        Tensor projected          = roots.projected;
        Tensor context            = roots.normalized;
        project(input.view(
                    {dimension(target.hidden_size * std::uint64_t(config.target_layer_ids.size())),
                     projected_width * batch}),
                state.execution.parameters.draft->feature_projection, projected,
                state.execution.work, state.execution.device.stream);
        ops::rmsnorm(projected, state.execution.parameters.draft->context_norm, config.rms_norm_eps,
                     false, context, state.execution.device.stream);

        if (config.dflash2) {
            std::array<ops::ContextKVMaterializeLayerView, ops::kContextKVMaterializeLayers> layers;
            const auto rope_profile = ops::draft_rope_profile(config.rms_norm_eps, config.rope_theta);
            if (config.num_hidden_layers != layers.size() ||
                config.local_layer_count() != layers.size() || !rope_profile) {
                throw std::invalid_argument(
                    "masked draft context: config is outside the fused materialization contract");
            }
            for (int layer = 0; layer < dimension(config.num_hidden_layers); ++layer) {
                const auto& weights = state.execution.parameters.draft->layers[layer];
                layers[layer]       = {weights.context_key.weight, weights.context_value.weight,
                                       weights.key_norm, dflash_state(state).local_layer(layer)};
            }
            const Tensor local_positions =
                replace_local_window ? positions.slice(0, local_offset, local_width) : positions;
            ops::context_kv_materialize(
                context.view({dimension(target.hidden_size), local_width, batch}), local_positions,
                local_counts, lanes, layers, {local_envelope.min_count, local_envelope.max_count},
                state.execution.work, state.execution.device.stream, *rope_profile);
        } else {
            for (int layer = 0; layer < dimension(config.num_hidden_layers); ++layer) {
                auto layer_scope = state.execution.work.scope();
                const auto& weight =
                    state.execution.parameters.draft->layers.at(static_cast<std::size_t>(layer));
                const bool local_layer =
                    config.layer_types[layer] == DraftAttentionKind::SlidingAttention;
                const int layer_width   = local_layer ? local_width : width;
                const int layer_columns = layer_width * batch;
                Tensor layer_context    = local_layer && replace_local_window
                                              ? context.slice(1, local_offset, local_width)
                                              : context;
                Tensor layer_positions  = local_layer && replace_local_window
                                              ? positions.slice(0, local_offset, local_width)
                                              : positions;
                auto layer_roots = workspace::dflash_context_layer(state.execution.work, target,
                                                                   config, layer_columns);
                Tensor key_raw   = layer_roots.key_raw.view(
                    {dimension(config.attention.head_dim),
                       dimension(config.attention.num_key_value_heads), layer_columns});
                Tensor value = layer_roots.value.view(
                    {dimension(config.attention.head_dim),
                     dimension(config.attention.num_key_value_heads), layer_columns});
                Tensor key_flat =
                    key_raw.view({dimension(config.attention.key_width()), layer_columns});
                Tensor value_flat =
                    value.view({dimension(config.attention.key_width()), layer_columns});
                ops::linear_pair(layer_context, weight.context_key.weight,
                                 weight.context_value.weight, key_flat, value_flat,
                                 state.execution.device.stream);
                Tensor key = layer_roots.key.view({dimension(config.attention.head_dim),
                                                   dimension(config.attention.num_key_value_heads),
                                                   layer_columns});
                ops::rmsnorm(key_raw, weight.key_norm, config.rms_norm_eps, false, key,
                             state.execution.device.stream);
                ops::rope(layer_positions.view({layer_columns}),
                          dimension(config.attention.head_dim), config.rope_theta, key,
                          state.execution.device.execution_view());
                Tensor key_batch =
                    key.view({dimension(config.attention.head_dim),
                              dimension(config.attention.num_key_value_heads), layer_width, batch});
                Tensor value_batch    = value.view({dimension(config.attention.head_dim),
                                                    dimension(config.attention.num_key_value_heads),
                                                    layer_width, batch});
                Tensor position_batch = layer_positions.view({layer_width, batch});
                if (local_layer) {
                    ops::kv_cache_append_prefix(
                        key_batch, value_batch, position_batch, local_counts, lanes, local_envelope,
                        dflash_state(state).local_layer(config.compact_layer_index(layer)),
                        state.execution.device.stream);
                } else {
                    ops::kv_cache_append_prefix(
                        key_batch, value_batch, position_batch, commit_counts, table_rows, envelope,
                        dflash_state(state).full_batch_layer(config.compact_layer_index(layer)),
                        state.execution.device.stream);
                }
            }
        }
    }
}

void prepare_dynamic_branch(ExecutionCore& execution, const Tensor& residual, const Tensor& norm,
                            float eps, const DynamicConvParameters& weights,
                            workspace::DFlash2BranchRoots& branch) {
    auto scope      = execution.work.scope();
    const int width = residual.ne[1], batch = residual.ne[2];
    WorkspaceArena scratch(execution.work.alloc_bytes(
        ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
            width, width, batch, batch, residual.ne[0])));
    ops::rmsnorm_dynamic_grouped_conv_prepare(
        residual, norm, eps, weights.base_kernel, weights.kernel_projection.weight, branch.prepared,
        branch.finish_delta, scratch, execution.device.stream);
}

void finish_dynamic_branch(ExecutionCore& execution, const Tensor& input,
                           const LinearParameters& projection, const DynamicConvParameters& weights,
                           const Tensor& finish_delta, Tensor& residual) {
    auto scope      = execution.work.scope();
    const int width = input.ne[1], batch = input.ne[2];
    WorkspaceArena scratch(
        execution.work.alloc_bytes(ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
            projection.weight.qtype, projection.policy, input.ne[0], width, width, batch, batch,
            residual.ne[0])));
    ops::linear_dynamic_grouped_conv_add(input, projection.weight, projection.policy,
                                         weights.base_kernel, finish_delta, residual, scratch,
                                         execution.device.stream);
}

// --draft-context-rows: the rows' scores from the Text output head for every column of the primal
// `hidden`, FP32 [C, columns] in the caller's workspace scope.
Tensor score_context_rows(ExecutionCore& execution, const Tensor& hidden) {
    const Tensor& row_ids = execution.io.draft_context_rows;
    const auto& head      = execution.parameters.text.output_head;
    Tensor scores         = execution.work.alloc(DType::FP32, {row_ids.ne[0], hidden.ne[1]});
    auto scope            = execution.work.scope();
    const Tensor input =
        rotated_input(hidden, head.hadamard_signs, execution.work, execution.device.stream);
    ops::linear_rows(input, head.weight, row_ids, scores, execution.device.stream);
    return scores;
}

void propose_dflash2_batch(DFlashBatchContext& state, qwen3_5::DFlashDecodeState& frame, int batch,
                           int k, DFlashEnvelopes envelopes) {
    if (state.execution.parameters.model.config().draft->dflash2) {
        const auto& target = state.execution.parameters.model.config().text;
        const auto& config = *state.execution.parameters.model.config().draft;
        const auto rope_profile = ops::draft_rope_profile(config.rms_norm_eps, config.rope_theta);
        if (!rope_profile) {
            throw std::invalid_argument(
                "DFlash2: fused norm/RoPE requires a registered (epsilon, theta) profile");
        }

        // The drafter's own linears on int8 activations where that is the faster route (sm_70 by
        // default; NINFER_DRAFT_A8=0 turns it off): the target still verifies every draft.
        const ops::ScopedDraftA8 draft_a8;
        const int width                = k + 1;
        const int columns              = width * batch;
        const int mask_columns         = k * batch;
        auto& work                     = state.execution.work;
        const cudaStream_t stream      = state.execution.device.stream;
        const DraftParameters& weights = *state.execution.parameters.draft;
        Tensor anchors                 = frame.anchors.slice(0, 0, batch);
        Tensor frontiers               = frame.execution_frontiers.slice(0, 0, batch);
        Tensor valid_columns           = frame.proposal_valid_columns.slice(0, 0, batch);
        Tensor state_slots             = frame.state_destination_slots.slice(0, 0, batch);
        Tensor ids                     = frame.proposal_ids.slice(1, 0, batch);
        Tensor positions               = frame.proposal_positions.slice(1, 0, batch);
        work.reset();
        ops::prepare_masked_block(anchors, frontiers, valid_columns,
                                  dimension(config.mask_token_id), ids, positions, stream);
        Tensor residual = work.alloc(DType::BF16, {dimension(target.hidden_size), width, batch});
        Tensor flat_residual = residual.view({dimension(target.hidden_size), columns});
        embed_tokens(ids.view({columns}), state.execution.parameters.text.token_embedding,
                     flat_residual, stream);
        for (std::size_t layer_index = 0; layer_index < weights.layers.size(); ++layer_index) {
            const auto& layer = weights.layers[layer_index];
            nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash,
                                          layer_index);
            {
                auto scope  = work.scope();
                auto branch = workspace::dflash2_branch(work, target, config, width, batch);
                prepare_dynamic_branch(state.execution, residual, layer.input_norm,
                                       config.rms_norm_eps, *layer.attention_conv, branch);
                Tensor query = work.alloc(
                    DType::BF16, {dimension(config.attention.head_dim),
                                  dimension(config.attention.num_attention_heads), width, batch});
                Tensor key = work.alloc(
                    DType::BF16, {dimension(config.attention.head_dim),
                                  dimension(config.attention.num_key_value_heads), width, batch});
                Tensor value = work.alloc(
                    DType::BF16, {dimension(config.attention.head_dim),
                                  dimension(config.attention.num_key_value_heads), width, batch});
                Tensor query_flat =
                    query.view({dimension(config.attention.query_width()), columns});
                Tensor key_flat   = key.view({dimension(config.attention.key_width()), columns});
                Tensor value_flat = value.view({dimension(config.attention.key_width()), columns});
                ops::attn_input_proj(branch.prepared.view({dimension(target.hidden_size), columns}),
                                     layer.query_key_value.weight, query_flat, key_flat, value_flat,
                                     stream);
                ops::rmsnorm_rope(positions, layer.query_norm, layer.key_norm, query, key, stream,
                                  *rope_profile);
                Tensor attention = work.alloc(
                    DType::BF16, {dimension(config.attention.head_dim),
                                  dimension(config.attention.num_attention_heads), width, batch});
                ops::sliding_window_attention(
                    query, key, value, positions, valid_columns, state_slots,
                    {dimension(config.attention.head_dim),
                     dimension(config.attention.num_attention_heads),
                     dimension(config.attention.num_key_value_heads)},
                    dimension(config.sliding_window.value_or(0)),
                    static_cast<float>(1.0 / std::sqrt(double(config.attention.head_dim))),
                    state.dflash.local_layer(static_cast<std::uint32_t>(layer_index)),
                    envelopes.local, work, attention, stream);
                finish_dynamic_branch(
                    state.execution,
                    attention.view({dimension(config.attention.query_width()), width, batch}),
                    layer.output, *layer.attention_conv, branch.finish_delta, residual);
            }
            {
                auto scope  = work.scope();
                auto branch = workspace::dflash2_branch(work, target, config, width, batch);
                prepare_dynamic_branch(state.execution, residual, layer.post_attention_norm,
                                       config.rms_norm_eps, *layer.mlp_conv, branch);
                Tensor intermediate =
                    work.alloc(DType::BF16, {dimension(config.intermediate_size), width, batch});
                Tensor intermediate_flat =
                    intermediate.view({dimension(config.intermediate_size), columns});
                project_swiglu(branch.prepared.view({dimension(target.hidden_size), columns}),
                               layer.mlp.gate_up, intermediate_flat, work, stream);
                finish_dynamic_branch(state.execution, intermediate, layer.mlp.down,
                                      *layer.mlp_conv, branch.finish_delta, residual);
            }
        }
        Tensor hidden = work.alloc(DType::BF16, {dimension(target.hidden_size), mask_columns});
        ops::rmsnorm_pack_tail(residual, weights.final_norm, hidden, stream);
        Tensor candidates = frame.candidate_ids.slice(2, 0, batch);
        Tensor ids_flat =
            candidates.view({dimension(config.dflash2->selector_top_k), mask_columns});
        Tensor scores =
            work.alloc(DType::FP32, {dimension(config.dflash2->selector_top_k), mask_columns});
        // A rotated head reads its own copy: the selector projection below takes the primal hidden.
        if (state.execution.proposal_head == ProposalHead::Full) {
            const auto& head        = state.execution.parameters.draft->output_head;
            const Tensor head_input = rotated_input(hidden, head.hadamard_signs, work, stream);
            ops::linear_topk(
                head_input, head.weight,
                dimension(state.execution.parameters.model.resources().public_token_count),
                ids_flat, scores, work, stream);
        } else {
            const auto& head        = *state.execution.parameters.proposal;
            const Tensor head_input = rotated_input(hidden, head.head.hadamard_signs, work, stream);
            if (head.token_ids) {
                ops::linear_topk(head_input, head.head.weight, *head.token_ids, ids_flat, scores,
                                 work, stream);
            } else {
                ops::linear_topk(
                    head_input, head.head.weight,
                    dimension(state.execution.parameters.model.resources().public_token_count),
                    ids_flat, scores, work, stream);
            }
            if (state.execution.io.draft_context_rows.data != nullptr) {
                // The rows the subset lacks compete for the sixteen candidates.
                auto rows_scope         = work.scope();
                const Tensor row_scores = score_context_rows(state.execution, hidden);
                ops::merge_row_topk(row_scores, state.execution.io.draft_context_rows, ids_flat,
                                    scores, stream);
            }
        }
        Tensor projected =
            work.alloc(DType::BF16, {dimension(config.dflash2->selector_rank), mask_columns});
        project(hidden, weights.selector->hidden_projection, projected, work, stream);
        Tensor drafts     = frame.draft_tokens.slice(1, 0, batch);
        Tensor proposal_q = frame.proposal_q.slice(2, 0, batch);
        if (frame.tree_masks.data != nullptr && !state.copy_round) {
            // Greedy rows replace the walked path with the best-first tree of the same lattice; the
            // Op walks every row's path first, so it stands in for candidate_selector_path.
            Tensor parents   = frame.tree_parents.slice(1, 0, batch);
            Tensor masks     = frame.tree_masks.slice(1, 0, batch);
            Tensor rope      = frame.target_rope_positions.slice(1, 0, batch);
            Tensor tree_rows = frame.tree_rows.slice(0, 0, batch);
            ops::candidate_selector_tree(
                candidates, scores.view({dimension(config.dflash2->selector_top_k), k, batch}),
                projected.view({dimension(config.dflash2->selector_rank), k, batch}), anchors,
                weights.selector->predecessor_codebook, weights.selector->successor_codebook,
                frontiers, frame.proposal_extents.slice(0, 0, batch), frame.sampling, drafts,
                proposal_q, parents, masks, rope, tree_rows, work, stream);
        } else {
            ops::candidate_selector_path(
                candidates, scores.view({dimension(config.dflash2->selector_top_k), k, batch}),
                projected.view({dimension(config.dflash2->selector_rank), k, batch}), anchors,
                weights.selector->predecessor_codebook, weights.selector->successor_codebook,
                frontiers, frame.sampling, drafts, proposal_q, work, stream);
        }
        work.reset();
    }
}

void propose_batch_impl(DFlashBatchContext& state, qwen3_5::DFlashDecodeState& frame,
                        std::int32_t batch_size, std::uint32_t k, DFlashEnvelopes envelopes) {
    if (state.execution.parameters.model.config().draft->dflash2) {
        nvtx::ScopedRange proposal_range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                                         static_cast<std::uint64_t>(k + 1U) * batch_size);
        propose_dflash2_batch(state, frame, batch_size, k, envelopes);
    } else {
        const auto& target         = state.execution.parameters.model.config().text;
        const auto& config         = *state.execution.parameters.model.config().draft;
        const std::int32_t width   = static_cast<std::int32_t>(k) + 1;
        const std::int32_t columns = width * batch_size;
        nvtx::ScopedRange proposal_range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                                         static_cast<std::uint64_t>(columns));
        Tensor anchors            = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers          = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor valid_columns      = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor state_destinations = frame.state_destination_slots.slice(0, 0, batch_size);
        Tensor full_rows          = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
        Tensor ids                = frame.proposal_ids.slice(1, 0, batch_size);
        Tensor positions          = frame.proposal_positions.slice(1, 0, batch_size);
        Tensor drafts             = frame.draft_tokens.slice(1, 0, batch_size);

        state.execution.work.reset();
        ops::prepare_masked_block(anchors, frontiers, valid_columns,
                                  dimension(config.mask_token_id), ids, positions,
                                  state.execution.device.stream);
        Tensor residual =
            state.execution.work.alloc(DType::BF16, {dimension(target.hidden_size), columns});
        embed_tokens(ids.view({columns}), state.execution.parameters.text.token_embedding,
                     residual,
                     state.execution.device.stream);

        for (int layer = 0; layer < dimension(config.num_hidden_layers); ++layer) {
            nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash,
                                          static_cast<std::uint64_t>(layer));
            const auto& weight =
                state.execution.parameters.draft->layers.at(static_cast<std::size_t>(layer));
            {
                nvtx::ScopedRange attention_range(nvtx::Name::DFlashAttention,
                                                  nvtx::Category::Attention,
                                                  static_cast<std::uint64_t>(layer));
                auto attention_scope = state.execution.work.scope();
                auto roots =
                    workspace::dflash_attention(state.execution.work, target, config, columns);
                ops::rmsnorm(residual, weight.input_norm, config.rms_norm_eps, false, roots.hidden,
                             state.execution.device.stream);
                Tensor query_raw = roots.query_raw.view(
                    {dimension(config.attention.head_dim),
                     dimension(config.attention.num_attention_heads), columns});
                Tensor key_raw =
                    roots.key_raw.view({dimension(config.attention.head_dim),
                                        dimension(config.attention.num_key_value_heads), columns});
                Tensor value =
                    roots.value.view({dimension(config.attention.head_dim),
                                      dimension(config.attention.num_key_value_heads), columns});
                Tensor query_flat =
                    query_raw.view({dimension(config.attention.query_width()), columns});
                Tensor key_flat = key_raw.view({dimension(config.attention.key_width()), columns});
                Tensor value_flat = value.view({dimension(config.attention.key_width()), columns});
                ops::attn_input_proj(roots.hidden, weight.query_key_value.weight, query_flat,
                                     key_flat, value_flat, state.execution.device.stream);
                Tensor query =
                    roots.query.view({dimension(config.attention.head_dim),
                                      dimension(config.attention.num_attention_heads), columns});
                Tensor key =
                    roots.key.view({dimension(config.attention.head_dim),
                                    dimension(config.attention.num_key_value_heads), columns});
                ops::rmsnorm(query_raw, weight.query_norm, config.rms_norm_eps, false, query,
                             state.execution.device.stream);
                ops::rmsnorm(key_raw, weight.key_norm, config.rms_norm_eps, false, key,
                             state.execution.device.stream);
                ops::rope(positions.view({columns}), dimension(config.attention.head_dim),
                          config.rope_theta, query, key, state.execution.device.execution_view());
                Tensor query_batch = query.view({dimension(config.attention.head_dim),
                                                 dimension(config.attention.num_attention_heads),
                                                 width, batch_size});
                Tensor key_batch =
                    key.view({dimension(config.attention.head_dim),
                              dimension(config.attention.num_key_value_heads), width, batch_size});
                Tensor value_batch     = value.view({dimension(config.attention.head_dim),
                                                     dimension(config.attention.num_key_value_heads),
                                                     width, batch_size});
                Tensor attention_batch = roots.attention.view(
                    {dimension(config.attention.head_dim),
                     dimension(config.attention.num_attention_heads), width, batch_size});
                if (config.layer_types[layer] == DraftAttentionKind::SlidingAttention) {
                    ops::sliding_window_attention(
                        query_batch, key_batch, value_batch, positions, valid_columns,
                        state_destinations,
                        {dimension(config.attention.head_dim),
                         dimension(config.attention.num_attention_heads),
                         dimension(config.attention.num_key_value_heads)},
                        dimension(config.sliding_window.value_or(0)),
                        static_cast<float>(1.0 / std::sqrt(double(config.attention.head_dim))),
                        dflash_state(state).local_layer(config.compact_layer_index(layer)),
                        envelopes.local, state.execution.work, attention_batch,
                        state.execution.device.stream);
                } else {
                    ops::context_softmax_attention(
                        query_batch, key_batch, value_batch, frontiers, valid_columns, full_rows,
                        {dimension(config.attention.head_dim),
                         dimension(config.attention.num_attention_heads),
                         dimension(config.attention.num_key_value_heads)},
                        static_cast<float>(1.0 / std::sqrt(double(config.attention.head_dim))),
                        dflash_state(state).full_batch_layer(config.compact_layer_index(layer)),
                        envelopes.full, state.execution.work, attention_batch,
                        state.execution.device.stream);
                }
                project_add(
                    roots.attention.view({dimension(config.attention.query_width()), columns}),
                    weight.output, residual, state.execution.work, state.execution.device.stream);
            }
            {
                nvtx::ScopedRange mlp_range(nvtx::Name::DFlashMlp, nvtx::Category::PostMixer,
                                            static_cast<std::uint64_t>(layer));
                auto mlp_scope = state.execution.work.scope();
                auto roots = workspace::dflash_mlp(state.execution.work, target, config, columns);
                ops::rmsnorm(residual, weight.post_attention_norm, config.rms_norm_eps, false,
                             roots.hidden, state.execution.device.stream);
                project_swiglu(roots.hidden, weight.mlp.gate_up, roots.intermediate,
                               state.execution.work, state.execution.device.stream);
                project_add(roots.intermediate, weight.mlp.down, residual, state.execution.work,
                            state.execution.device.stream);
            }
        }

        Tensor packed =
            state.execution.work.alloc(DType::BF16, {dimension(target.hidden_size),
                                                     static_cast<std::int32_t>(k) * batch_size});
        const std::size_t element_bytes = dtype_size(DType::BF16);
        const std::size_t row_bytes     = static_cast<std::size_t>(dimension(target.hidden_size)) *
                                      static_cast<std::size_t>(k) * element_bytes;
        const std::size_t source_pitch =
            static_cast<std::size_t>(dimension(target.hidden_size)) * width * element_bytes;
        const auto* source =
            static_cast<const std::byte*>(residual.data) +
            static_cast<std::size_t>(dimension(target.hidden_size)) * element_bytes;
        CUDA_CHECK(cudaMemcpy2DAsync(packed.data, row_bytes, source, source_pitch, row_bytes,
                                     static_cast<std::size_t>(batch_size), cudaMemcpyDeviceToDevice,
                                     state.execution.device.stream));
        Tensor proposal_hidden =
            state.execution.work.alloc(DType::BF16, {dimension(target.hidden_size),
                                                     static_cast<std::int32_t>(k) * batch_size});
        ops::rmsnorm(packed, state.execution.parameters.draft->final_norm, config.rms_norm_eps,
                     false, proposal_hidden, state.execution.device.stream);
        Tensor flat_drafts = drafts.view({static_cast<std::int32_t>(k) * batch_size});
        if (state.execution.proposal_head == ProposalHead::Full) {
            Tensor logits = state.execution.work.alloc(
                DType::BF16,
                {dimension(target.vocab_size), static_cast<std::int32_t>(k) * batch_size});
            project(proposal_hidden, state.execution.parameters.draft->output_head, logits,
                    state.execution.work, state.execution.device.stream);
            ops::argmax(logits, flat_drafts,
                        dimension(state.execution.parameters.model.resources().public_token_count),
                        state.execution.device.stream);
        } else {
            if (!state.execution.parameters.proposal.has_value()) {
                throw std::logic_error("optimized DFlash proposal head is unavailable");
            }
            const auto& proposal = *state.execution.parameters.proposal;
            Tensor logits        = state.execution.work.alloc(
                DType::BF16, {dimension(proposal.rows), static_cast<std::int32_t>(k) * batch_size});
            project(proposal_hidden, proposal.head, logits, state.execution.work,
                    state.execution.device.stream);
            ops::argmax(
                logits, flat_drafts,
                proposal.token_ids
                    ? dimension(proposal.rows)
                    : dimension(state.execution.parameters.model.resources().public_token_count),
                state.execution.device.stream);
            if (state.execution.io.draft_context_rows.data != nullptr) {
                // The rows the subset lacks compete with its argmax.
                auto rows_scope         = state.execution.work.scope();
                const Tensor row_scores = score_context_rows(state.execution, proposal_hidden);
                ops::merge_row_argmax(logits, proposal.token_ids ? &*proposal.token_ids : nullptr,
                                      row_scores, state.execution.io.draft_context_rows,
                                      flat_drafts, state.execution.device.stream);
            } else if (proposal.token_ids) {
                ops::proposal_remap_token_ids(
                    flat_drafts, static_cast<const std::int32_t*>(proposal.token_ids->data),
                    dimension(proposal.rows), state.execution.device.stream);
            }
        }
        state.execution.work.reset();
    }
}

// Copies `rows` rows of `from_steps` dense steps of `step_bytes` each to the leading steps of rows
// of `to_steps`. Both views share the frame's storage, so the rows pass through a workspace copy.
void spread_proposal_plane(WorkspaceArena& work, const void* from, void* to, std::size_t step_bytes,
                           std::uint32_t from_steps, std::uint32_t to_steps, std::int32_t rows,
                           cudaStream_t stream) {
    const std::size_t from_row = step_bytes * from_steps;
    const std::size_t to_row   = step_bytes * to_steps;
    const DeviceSpan staging   = work.alloc_bytes(from_row * static_cast<std::size_t>(rows));
    CUDA_CHECK(
        cudaMemcpyAsync(staging.data, from, staging.bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpy2DAsync(to, to_row, staging.data, from_row, from_row,
                                 static_cast<std::size_t>(rows), cudaMemcpyDeviceToDevice, stream));
}

// The draft model's block of `state.neural_drafts` for every row, laid out as the `k`-draft round
// `frame` reads it: row r's proposal in its leading columns, the rest unread (each row's extent
// bounds verification). At equal width the proposal is written straight into the frame.
void propose_beside_copies(DFlashBatchContext& state, qwen3_5::DFlashDecodeState& frame,
                           std::int32_t batch_size, std::uint32_t k, DFlashEnvelopes envelopes) {
    const std::uint32_t neural = state.neural_drafts;
    if (neural == 0 || neural > k) {
        throw std::logic_error("a batched copy round needs a neural block within its width");
    }
    if (neural == k) {
        // A copy family as wide as the neural window: the proposal already fills the frame.
        propose_batch_impl(state, frame, batch_size, k, envelopes);
        return;
    }
    qwen3_5::DFlashDecodeState proposal = state.frame.narrowed(neural);
    propose_batch_impl(state, proposal, batch_size, neural, envelopes);
    auto& work                = state.execution.work;
    const cudaStream_t stream = state.execution.device.stream;
    work.reset();
    spread_proposal_plane(work, proposal.draft_tokens.data, frame.draft_tokens.data,
                          sizeof(TokenId), neural, k, batch_size, stream);
    if (frame.candidate_ids.data) {
        const auto candidates = static_cast<std::size_t>(frame.candidate_ids.ne[0]);
        spread_proposal_plane(work, proposal.candidate_ids.data, frame.candidate_ids.data,
                              candidates * sizeof(TokenId), neural, k, batch_size, stream);
        spread_proposal_plane(work, proposal.proposal_q.data, frame.proposal_q.data,
                              candidates * sizeof(float), neural, k, batch_size, stream);
    }
    work.reset();
}

// The tree round's KV compaction moves each accepted path column's rows into the chain's places,
// layer by layer. A split keeps the layers on several ranks: rank 0 compacts its own layers from
// the round's tensors, and the three small int32 control tensors (the path [W,B], the base
// positions [B] and the table rows [B]) travel to each later rank in the next control-link slot,
// where that rank compacts the layers whose KV lives on it.
void compact_tree_kv_staged(DFlashBatchContext& state, const Tensor& path,
                            const Tensor& base_positions, const Tensor& kv_table_rows,
                            std::int32_t batch_size) {
    StageRuntime& runtime    = *state.execution.stages;
    DeviceContext& device    = state.execution.device;
    WorkspaceArena& work     = state.execution.work;
    const std::size_t stages = device.size();
    const std::int32_t width = path.ne[0];
    if (runtime.control.size() + 1 != stages || width < 1 || path.ne[1] != batch_size ||
        base_positions.ne[0] != batch_size || kv_table_rows.ne[0] != batch_size) {
        throw std::logic_error("a split tree round's compaction inputs do not match the model");
    }
    const std::int64_t columns = static_cast<std::int64_t>(width) * batch_size;
    const std::int64_t units   = columns + 2 * static_cast<std::int64_t>(batch_size);
    const auto compact_rank    = [&](std::size_t rank, const Tensor& path_view,
                                     const Tensor& positions, const Tensor& rows,
                                     cudaStream_t stream) {
        std::vector<PagedKVBatchLayerView> layers;
        for (std::uint32_t layer = 0; layer < state.text_cache.layers(); ++layer) {
            if (state.text_cache.layer_rank(layer) == rank) {
                layers.push_back(state.text_cache.batch_layer_view(layer));
            }
        }
        if (layers.empty()) { return; }
        ops::kv_cache_compact_tree(layers, path_view, positions, rows, stream);
    };
    compact_rank(0, path, base_positions, kv_table_rows, device.stream);

    const std::uint32_t slot  = runtime.next_slot;
    const std::uint32_t slots = static_cast<std::uint32_t>(runtime.control.front().slots());
    runtime.next_slot         = (slot + 1U) % slots;
    const std::size_t payload_bytes = static_cast<std::size_t>(units) * sizeof(std::int32_t);
    {
        auto scope = work.scope();
        Tensor pack = work.alloc(DType::I32, {static_cast<std::int32_t>(units)});
        CUDA_CHECK(cudaMemcpyAsync(pack.data, path.data, path.bytes(), cudaMemcpyDeviceToDevice,
                                   device.stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(pack.data) + columns,
                                   base_positions.data, base_positions.bytes(),
                                   cudaMemcpyDeviceToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(pack.data) + columns + batch_size,
                                   kv_table_rows.data, kv_table_rows.bytes(),
                                   cudaMemcpyDeviceToDevice, device.stream));
        for (std::size_t stage = 1; stage < stages; ++stage) {
            runtime.control[stage - 1].send(pack.data, payload_bytes, slot, device.stream);
        }
    }
    for (std::size_t rank = 1; rank < stages; ++rank) {
        {
            ScopedDeviceRank rank_guard(device, rank);
            ScopedArenaRank arena_guard(work, rank);
            auto scope = work.scope();
            Tensor local = work.alloc(DType::I32, {static_cast<std::int32_t>(units)});
            runtime.control[rank - 1].recv(local.data, payload_bytes, slot, device.stream);
            Tensor path_view =
                local.slice(0, 0, static_cast<std::int32_t>(columns)).view({width, batch_size});
            Tensor positions = local.slice(0, static_cast<std::int32_t>(columns), batch_size);
            Tensor rows =
                local.slice(0, static_cast<std::int32_t>(columns) + batch_size, batch_size);
            compact_rank(rank, path_view, positions, rows, device.stream);
            // A pass captured into one graph has to join the later rank's stream back into the
            // capturing stream; eagerly this also orders the pass after the compaction.
            CUDA_CHECK(cudaEventRecord(device.fence_for_rank(rank), device.stream));
        }
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, device.fence_for_rank(rank), 0));
    }
}

auto dflash_decode_batch_body(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              DFlashEnvelopes envelopes,
                              ops::CausalAttentionExecutionEnvelope target_envelope,
                              SpeculativePhase phase, bool capturing) {
    return [&state, batch_size, k, envelopes, target_envelope, phase, capturing] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency) ||
            k == 0 || k > kDFlashDecodeMaximumDrafts) {
            throw std::logic_error("DFlash decode batch state is incomplete");
        }
        state.execution.work.reset();
        // Forward and Finish derive the same view of the frame at the round's width, so Finish
        // reads what Forward wrote.
        qwen3_5::DFlashDecodeState frame = state.frame.narrowed(k);
        const std::int32_t width         = static_cast<std::int32_t>(k) + 1;
        if (phase == SpeculativePhase::Forward) {
            // Only a copy round transfers the copy fields at the ingress tail.
            const std::size_t ingress_bytes = state.copy_round
                                                  ? sizeof(qwen3_5::DFlashDecodeIngress)
                                                  : qwen3_5::kDFlashDecodeIngressNeuralBytes;
            CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &state.host_ingress, ingress_bytes,
                                       cudaMemcpyHostToDevice, state.execution.device.stream));
        }

        Tensor anchors            = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers          = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor context_starts     = frame.context_frontiers.slice(0, 0, batch_size);
        Tensor extents            = frame.proposal_extents.slice(0, 0, batch_size);
        Tensor valid_columns      = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor target_rope        = frame.target_rope_positions.slice(1, 0, batch_size);
        Tensor text_rows          = frame.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor dflash_rows        = frame.dflash_kv_table_rows.slice(0, 0, batch_size);
        Tensor active_lanes       = frame.active_lanes.slice(0, 0, batch_size);
        Tensor state_sources      = frame.state_source_slots.slice(0, 0, batch_size);
        Tensor state_destinations = frame.state_destination_slots.slice(0, 0, batch_size);
        Tensor append_positions   = frame.append_positions.slice(1, 0, batch_size);
        Tensor append_counts      = frame.append_counts.slice(0, 0, batch_size);
        Tensor drafts             = frame.draft_tokens.slice(1, 0, batch_size);
        Tensor verify_ids         = frame.verify_ids.slice(1, 0, batch_size);
        Tensor target_positions   = frame.verify_positions.slice(1, 0, batch_size);
        Tensor target_tokens      = frame.target_argmax.slice(1, 0, batch_size);
        Tensor target_logits      = frame.target_logits.slice(2, 0, batch_size);
        Tensor target_hidden      = frame.target_hidden.slice(2, 0, batch_size);
        Tensor selected_hidden    = frame.target_continuation_hidden.slice(1, 0, batch_size);
        Tensor licensed_tokens    = frame.licensed_tokens.slice(1, 0, batch_size);
        Tensor licensed_counts    = frame.licensed_counts.slice(0, 0, batch_size);
        Tensor accepted           = frame.accepted_drafts.slice(0, 0, batch_size);

        if (phase == SpeculativePhase::Forward) {
            state.execution.work.reset();
            // Catch-up appends the previous round's columns at this round's width; a wider previous
            // round was caught up before this one started.
            const std::int32_t append_width = frame.append_positions.ne[0];
            Tensor compact_features         = state.execution.work.alloc(
                DType::BF16,
                {dimension(state.execution.parameters.draft->feature_projection.weight.k),
                         append_width, batch_size});
            ops::prepare_ragged_prefix(
                dflash_state(state).pending_features.slice(1, 0, append_width), active_lanes,
                context_starts, frontiers, compact_features, append_positions, append_counts,
                state.execution.device.stream);
            append_context_impl(state, compact_features, append_positions, append_counts,
                                state_destinations, dflash_rows, envelopes.append);

            if (state.copy_round) {
                // A copy round verifies each flagged row's copy instead of a proposal; DFlash2's
                // sparse verifier reads it as a one-hot law. At batch one the draft model does
                // not run. Above it the draft model proposes its own block for every row
                // (Infernix 760d09b0), which is spread into the leading columns of the wider
                // frame, and the copies then replace the flagged rows.
                if (batch_size > 1) {
                    propose_beside_copies(state, frame, batch_size, k, envelopes);
                }
                Tensor copy_rows   = frame.copy_rows.slice(0, 0, batch_size);
                Tensor copy_drafts = frame.copy_drafts.slice(1, 0, batch_size);
                Tensor candidates  = frame.candidate_ids.data
                                         ? frame.candidate_ids.slice(2, 0, batch_size)
                                         : Tensor{};
                Tensor proposal_q =
                    frame.proposal_q.data ? frame.proposal_q.slice(2, 0, batch_size) : Tensor{};
                ops::speculative_overlay_copy_proposals(
                    copy_rows, copy_drafts, drafts, candidates, proposal_q,
                    dimension(state.execution.parameters.model.resources().public_token_count),
                    state.execution.device.stream);
            } else {
                propose_batch_impl(state, frame, batch_size, k, envelopes);
            }
            const auto draft_count = static_cast<std::size_t>(k) * batch_size;
            if (state.host_drafts.size() < draft_count) {
                throw std::logic_error("DFlash host draft buffer is too small");
            }
            CUDA_CHECK(cudaMemcpyAsync(state.host_drafts.data(), drafts.data,
                                       draft_count * sizeof(TokenId), cudaMemcpyDeviceToHost,
                                       state.execution.device.stream));
            if (capturing) {
                state.drafts_ready.record_external(state.execution.device.stream);
            } else {
                state.drafts_ready.record(state.execution.device.stream);
            }
            // A tree round too: column n's input is node n's own token (drafts[n-1]), whose logits
            // score node n's children. The prefix comes from attention: frame.tree_masks lets
            // column n see only its ancestors' columns, and frame.target_rope_positions puts it at
            // its depth. Feeding a node its parent's token instead would evaluate the parent twice.
            ops::speculative_prepare_verify_inputs(anchors, drafts, frontiers, extents, verify_ids,
                                                   target_positions, state.execution.device.stream);
        }

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache);
        card.set_stage_runtime(state.execution.stages);
        card.set_tripwire(state.execution.tripwire);
        // An adapted round reads each row's slot from the ingress, so its graph serves any selection.
        card.set_lora(state.execution.lora_round
                          ? lora_round_columns(frame.lora.slice(0, 0, batch_size))
                          : state.execution.lora);
        if (state.execution.parameters.steering != nullptr) {
            card.set_steering(frame.steering.slice(0, 0, batch_size));
        }
        // pending_features stays allocated at the widest round (catch-up reads it at that width);
        // a narrower round captures into the leading `width` columns of each lane.
        Tensor pending_features = dflash_state(state).pending_features.slice(1, 0, width);
        DFlashFeatureSink sink  = batch_feature_sink_impl(state, pending_features, active_lanes,
                                                          valid_columns, width, batch_size);
        // A neural round with tree verification attends each column's ancestors only.
        const bool tree    = frame.tree_masks.data != nullptr && !state.copy_round;
        Tensor tree_masks  = tree ? frame.tree_masks.slice(1, 0, batch_size) : Tensor{};
        if (tree) card.set_tree_masks(&tree_masks);
        {
            nvtx::ScopedRange target_range(nvtx::Name::DecodeDFlashTarget, nvtx::Category::DFlash,
                                           static_cast<std::uint64_t>(width) * batch_size);
            TargetVerifyFrameView verify{
                .ids                     = verify_ids,
                .cache_positions         = target_positions,
                .rope_positions          = target_rope,
                .valid_columns           = valid_columns,
                .kv_table_rows           = text_rows,
                .state_source_slots      = state_sources,
                .state_destination_slots = state_destinations,
                .target_hidden           = target_hidden,
                .target_logits           = target_logits,
                .target_tokens           = target_tokens,
                .drafts                  = drafts,
                .current_extents         = extents,
                .candidate_ids           = frame.candidate_ids.data
                                               ? frame.candidate_ids.slice(2, 0, batch_size)
                                               : Tensor{},
                .proposal_q =
                    frame.proposal_q.data ? frame.proposal_q.slice(2, 0, batch_size) : Tensor{},
                .frontiers       = frontiers,
                .anchors         = anchors,
                .licensed_tokens = licensed_tokens,
                .licensed_counts = licensed_counts,
                .accepted_drafts = accepted,
                .relaxed_kept    = frame.relaxed_kept.data
                                       ? frame.relaxed_kept.slice(0, 0, batch_size)
                                       : Tensor{},
                .selected_hidden = selected_hidden,
                .replay_records  = state.execution.replay_records,
                .sampling        = frame.sampling,
                .feature_sink    = &sink,
            };
            if (phase == SpeculativePhase::Forward) {
                target_verify_forward(state.execution, card, verify, target_envelope);
                return;
            }
            if (tree) {
                // Rewrite each tree row as the chain of the path its target accepts, and move
                // that path's columns (logits, hidden, drafter features, cache rows) into the
                // chain's places; acceptance and publication then see an ordinary chain.
                Tensor path = frame.tree_path.slice(1, 0, batch_size);
                ops::draft_tree_linearize(
                    frame.tree_rows.slice(0, 0, batch_size), frame.tree_parents.slice(1, 0, batch_size),
                    extents, drafts, target_tokens, path,
                    dimension(state.execution.parameters.model.resources().public_token_count),
                    state.execution.device.stream);
                ops::draft_tree_compact_columns(path, Tensor{}, target_logits,
                                                state.execution.device.stream);
                ops::draft_tree_compact_columns(path, Tensor{}, target_hidden,
                                                state.execution.device.stream);
                ops::draft_tree_compact_columns(path, active_lanes, pending_features,
                                                state.execution.device.stream);
                if (state.execution.stages == nullptr) {
                    std::vector<PagedKVBatchLayerView> layers;
                    layers.reserve(state.text_cache.layers());
                    for (std::uint32_t layer = 0; layer < state.text_cache.layers(); ++layer) {
                        layers.push_back(state.text_cache.batch_layer_view(layer));
                    }
                    ops::kv_cache_compact_tree(layers, path, frontiers, text_rows,
                                               state.execution.device.stream);
                } else {
                    compact_tree_kv_staged(state, path, frontiers, text_rows, batch_size);
                }
            }
            target_accept(state.execution, state.continuation_hidden_store, verify);
        }
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, frame.egress.data,
                                   sizeof(qwen3_5::DFlashDecodeEgress), cudaMemcpyDeviceToHost,
                                   state.execution.device.stream));
        if (state.execution.tripwire != nullptr) {
            state.execution.tripwire->drain(state.execution.device.stream);
        }
    };
}

} // namespace

DFlashFeatureSink dflash_feature_sink(PrefillContext& state,
                                      DFlashFeatureSink::PrefillConsumer consume_prefill,
                                      std::uint32_t prefill_slot,
                                      std::uint32_t initial_captured_mask) {
    return prefill_feature_sink_impl(state, std::move(consume_prefill), prefill_slot,
                                     initial_captured_mask);
}

void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    append_context_impl(state, features, positions, commit_counts, lanes, table_rows, envelope);
}

void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    append_context_impl(state, features, positions, commit_counts, lanes, table_rows, envelope);
}

void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition, SpeculativePhase phase) {
    auto body =
        dflash_decode_batch_body(state, batch_size, k, envelopes, target_envelope, phase, true);
    capture_graph(state, definition, body);
}

void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable, SpeculativePhase phase) {
    auto body =
        dflash_decode_batch_body(state, batch_size, k, envelopes, target_envelope, phase, false);
    run_prepared(state, executable, body);
}

} // namespace ninfer::models::qwen3_5::execution
