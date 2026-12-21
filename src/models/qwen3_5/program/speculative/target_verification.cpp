#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/execution_context.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"

namespace ninfer::models::qwen3_5::execution {

void target_verify_forward(ExecutionCore& execution, TextContext& card, TargetVerifyFrameView frame,
                           ops::CausalAttentionExecutionEnvelope envelope) {
    // A model without Linear Attention layers (Muse Glimmer) has no recurrent state to record.
    if (execution.linear_attention != nullptr) {
        if (frame.replay_records == nullptr) {
            throw std::logic_error("speculative target verify has no ReplaySSM record storage");
        }
        card.set_gdn_state_action(GdnStateAction::RecordForReplay, frame.replay_records);
    }
    if (frame.feature_sink != nullptr) {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.state_source_slots,
                                 envelope, frame.target_hidden, frame.target_logits,
                                 frame.target_tokens, *frame.feature_sink);
    } else {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.state_source_slots,
                                 envelope, frame.target_hidden, frame.target_logits,
                                 frame.target_tokens);
    }
}

void target_accept_tokens(ExecutionCore& execution, TargetVerifyFrameView frame,
                          const ops::SpeculativeDraftTree* tree) {
    // Relaxed drafting: a relaxed_kept output selects the Ops' relaxed instances.
    Tensor* const relaxed_kept = frame.relaxed_kept.data != nullptr ? &frame.relaxed_kept : nullptr;
    if (frame.proposal_q.data != nullptr) {
        ops::speculative_accept_sparse_drafts(
            frame.target_tokens, frame.target_logits, frame.drafts, frame.candidate_ids,
            frame.proposal_q, frame.current_extents, frame.frontiers, frame.anchors,
            frame.licensed_tokens, frame.licensed_counts, frame.accepted_drafts,
            dimension(execution.parameters.model.resources().public_token_count), frame.sampling,
            {false}, execution.work, execution.device.stream, relaxed_kept, tree);
    } else {
        if (tree != nullptr) {
            throw std::logic_error("tree verification needs the sparse proposal acceptance");
        }
        ops::speculative_accept_greedy_drafts(
            frame.target_tokens, frame.target_logits, frame.drafts, frame.current_extents,
            frame.frontiers, frame.anchors, frame.licensed_tokens, frame.licensed_counts,
            frame.accepted_drafts,
            dimension(execution.parameters.model.resources().public_token_count), frame.sampling,
            execution.work, execution.device.stream, relaxed_kept);
    }
}

void target_accept_hidden(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TargetVerifyFrameView frame) {
    ops::speculative_select_accepted_hidden(frame.target_hidden, frame.accepted_drafts,
                                            frame.selected_hidden, execution.device.stream);
    ops::scatter(frame.selected_hidden, frame.state_destination_slots, continuation_hidden_store,
                 execution.device.stream);
}

void target_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                   TargetVerifyFrameView frame) {
    target_accept_tokens(execution, frame, nullptr);
    target_accept_hidden(execution, continuation_hidden_store, frame);
}


} // namespace ninfer::models::qwen3_5::execution
