// Contract of the speculative round families and the per-round views of round storage.
//
// A Program captures one Forward/Finish graph family per SpeculativeRoundShape. Without n-gram
// drafting the set must stay exactly one neural family at the configured draft window, so the
// captured executables, graph allowance and round buffers match a single-width Program. N-gram
// copy drafting adds exactly one copy family at its window, which runs at batch one and two only.
// Round storage is allocated at the widest family and viewed densely at each round's width, the
// catch-up append positions included: the views must alias the allocated storage and keep the
// batch capacity, because host ingress/egress index every row at row * (k + 1).

#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace qwen = ninfer::models::qwen3_5;
using qwen::detail::SpeculativeRoundKind;
using qwen::detail::SpeculativeRoundShape;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

// Layout binding only computes addresses, so a 256-byte aligned host block stands in for the
// device arena; nothing here dereferences a bound tensor.
struct HostBacking {
    std::vector<std::byte> storage;
    ninfer::DeviceSpan span;

    explicit HostBacking(std::size_t bytes) : storage(bytes + 256) {
        void* data        = storage.data();
        std::size_t space = storage.size();
        span              = {std::align(256, bytes, data, space), bytes};
    }
};

bool same_shape(const ninfer::Tensor& tensor, std::initializer_list<std::int32_t> shape) {
    std::int32_t expected[4] = {1, 1, 1, 1};
    std::size_t index        = 0;
    for (const std::int32_t extent : shape) { expected[index++] = extent; }
    for (std::size_t dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected[dim]) { return false; }
    }
    return true;
}

void check_round_shapes() {
    using ninfer::SpeculativeBackend;
    expect(qwen::detail::speculative_round_shapes(SpeculativeBackend::None, 0, 0, 0).empty(),
           "no speculative backend has no round families");
    for (const auto backend :
         {SpeculativeBackend::Mtp, SpeculativeBackend::DFlash, SpeculativeBackend::DFlash2}) {
        for (const std::uint32_t k : {1U, 3U, 7U, 15U}) {
            const auto shapes = qwen::detail::speculative_round_shapes(backend, k, 0, 0);
            const std::string label =
                "backend " + std::to_string(static_cast<int>(backend)) + " K" + std::to_string(k);
            expect(shapes == std::vector<SpeculativeRoundShape>{{SpeculativeRoundKind::Neural, k}},
                   label + ": exactly one neural family at the draft window");
            expect(qwen::detail::max_verify_drafts(shapes) == k,
                   label + ": widest family is the draft window");
        }
    }
    for (const std::uint32_t k : {1U, 7U, 15U}) {
        const auto shapes =
            qwen::detail::speculative_round_shapes(SpeculativeBackend::DFlash2, k, 15, 0);
        const std::string label = "DFlash2 K" + std::to_string(k) + " NG15";
        expect(shapes == std::vector<SpeculativeRoundShape>{{SpeculativeRoundKind::Neural, k},
                                                            {SpeculativeRoundKind::Copy, 15}},
               label + ": the neural family plus exactly one copy family at the copy window");
        expect(qwen::detail::max_verify_drafts(shapes) == 15,
               label + ": round storage is allocated at the copy window");
    }
    // The adaptive draft window adds one narrow neural family after the wide one and before any copy
    // family; round storage stays at the widest.
    {
        const auto adaptive =
            qwen::detail::speculative_round_shapes(SpeculativeBackend::DFlash2, 7, 0, 3);
        expect(adaptive == std::vector<SpeculativeRoundShape>{{SpeculativeRoundKind::Neural, 7},
                                                              {SpeculativeRoundKind::Neural, 3}},
               "adaptive drafting captures a narrow neural family beside the wide one");
        expect(qwen::detail::max_verify_drafts(adaptive) == 7, "narrow family adds no storage");
        const auto both =
            qwen::detail::speculative_round_shapes(SpeculativeBackend::DFlash2, 7, 15, 3);
        expect(both == std::vector<SpeculativeRoundShape>{{SpeculativeRoundKind::Neural, 7},
                                                          {SpeculativeRoundKind::Neural, 3},
                                                          {SpeculativeRoundKind::Copy, 15}},
               "adaptive and copy families coexist");
    }
    expect(qwen::detail::max_verify_drafts({}) == 0, "no families verify no drafts");
    const std::vector<SpeculativeRoundShape> mixed{{SpeculativeRoundKind::Neural, 7},
                                                   {SpeculativeRoundKind::Neural, 15}};
    expect(qwen::detail::max_verify_drafts(mixed) == 15, "widest of several families");

    // A copy round widens every row of its batch, so the copy family stops at batch two, and a
    // batch of two needs a long copy before it pays for its neural partner.
    const SpeculativeRoundShape neural{SpeculativeRoundKind::Neural, 7};
    const SpeculativeRoundShape copy{SpeculativeRoundKind::Copy, 15};
    for (const std::uint32_t lanes : {1U, 2U, 3U, 8U}) {
        expect(qwen::detail::round_family_batch_limit(neural, lanes, 7) == lanes,
               "the neural family captures every batch up to " + std::to_string(lanes));
        expect(qwen::detail::round_family_batch_limit(copy, lanes, 7) == std::min(lanes, 2U),
               "the copy family captures batches up to two of " + std::to_string(lanes));
        // The two-lane copy round was calibrated at K = 7 only: any other window keeps batch one.
        for (const std::uint32_t window : {1U, 3U, 6U, 8U, 15U}) {
            expect(qwen::detail::round_family_batch_limit(neural, lanes, window) == lanes,
                   "the neural family is unchanged at window " + std::to_string(window));
            expect(qwen::detail::round_family_batch_limit(copy, lanes, window) == 1U,
                   "the copy family captures batch one only at window " + std::to_string(window));
        }
    }
    expect(qwen::detail::copy_round_batch_limit(7) == 2,
           "the measured window copies at one and two lanes");
    expect(qwen::detail::copy_round_batch_limit(7) == qwen::detail::kMaximumCopyRoundBatch,
           "the measured window's limit is the maximum copy batch");
    expect(qwen::detail::copy_round_batch_limit(3) == 1 &&
               qwen::detail::copy_round_batch_limit(15) == 1,
           "other windows copy at one lane only");
    expect(qwen::detail::copy_round_minimum_drafts(1) == 1,
           "at batch one any offered copy takes the round");
    expect(qwen::detail::copy_round_minimum_drafts(2) == 12,
           "at batch two a copy of at least 12 drafts takes the round");
    expect(qwen::detail::copy_round_minimum_drafts(3) > 15 &&
               qwen::detail::copy_round_minimum_drafts(8) > 15,
           "above batch two no copy takes the round");
}

void check_dflash_frame_views() {
    constexpr std::uint32_t kBatch = 3;
    constexpr std::uint32_t kWide  = 15;
    ninfer::LayoutBuilder builder;
    auto layout = qwen::begin_round_state_layout(
        builder, qwen::RoundStateSpec{.hidden         = 64,
                                      .output_rows    = 96,
                                      .batch_capacity = kBatch,
                                      .draft_window   = kWide,
                                      .backend        = ninfer::SpeculativeBackend::DFlash2});
    qwen::complete_round_state_layout(builder, layout);
    HostBacking backing(builder.finish(256));
    const qwen::RoundState round(backing.span, layout);
    const qwen::DFlashDecodeState& frame = *round.dflash_decode;

    const auto native = frame.narrowed(kWide);
    expect(native.verify_ids.data == frame.verify_ids.data &&
               same_shape(native.verify_ids, {16, kBatch}) &&
               same_shape(native.candidate_ids, {16, 15, kBatch}),
           "a round at the allocated width views the frame unchanged");

    const auto narrow = frame.narrowed(7);
    for (const auto& [view, base, name] :
         {std::tuple{&narrow.target_rope_positions, &frame.target_rope_positions, "rope"},
          std::tuple{&narrow.licensed_tokens, &frame.licensed_tokens, "licensed"},
          std::tuple{&narrow.proposal_ids, &frame.proposal_ids, "proposal ids"},
          std::tuple{&narrow.proposal_positions, &frame.proposal_positions, "proposal positions"},
          std::tuple{&narrow.verify_positions, &frame.verify_positions, "verify positions"},
          std::tuple{&narrow.verify_ids, &frame.verify_ids, "verify ids"},
          std::tuple{&narrow.target_argmax, &frame.target_argmax, "argmax"}}) {
        expect(view->data == base->data && same_shape(*view, {8, kBatch}),
               std::string(name) + " is a dense [8,C] view of its storage");
        // A narrowed round repacks the leading bytes of the widest storage: rows are packed at
        // the round width (every reader and writer of the round uses that width) and the view
        // never extends past the allocation.
        expect(view->is_contiguous() && view->nb[1] == 8 * view->nb[0] &&
                   view->bytes() <= base->bytes(),
               std::string(name) + " is packed at the round width within its allocation");
    }
    expect(narrow.draft_tokens.data == frame.draft_tokens.data &&
               same_shape(narrow.draft_tokens, {7, kBatch}),
           "drafts are a dense [7,C] view");
    expect(native.copy_drafts.data == frame.copy_drafts.data &&
               same_shape(native.copy_drafts, {15, kBatch}) &&
               narrow.copy_drafts.data == frame.copy_drafts.data &&
               same_shape(narrow.copy_drafts, {7, kBatch}) &&
               same_shape(frame.copy_rows, {kBatch}),
           "copies are a dense [k,C] view of the ingress tail");
    expect(qwen::kDFlashDecodeIngressNeuralBytes < sizeof(qwen::DFlashDecodeIngress) &&
               static_cast<const std::byte*>(frame.copy_rows.data) ==
                   static_cast<const std::byte*>(frame.ingress.data) +
                       qwen::kDFlashDecodeIngressNeuralBytes,
           "a round without copies transfers the ingress up to the copy fields only");
    expect(same_shape(narrow.target_hidden, {64, 8, kBatch}) &&
               same_shape(narrow.target_logits, {96, 8, kBatch}),
           "target hidden/logits are dense [*,8,C] views");
    expect(same_shape(narrow.candidate_ids, {16, 7, kBatch}) &&
               same_shape(narrow.proposal_q, {16, 7, kBatch}),
           "sparse proposal planes are dense [16,7,C] views");
    expect(narrow.append_positions.data == frame.append_positions.data &&
               same_shape(narrow.append_positions, {8, kBatch}) &&
               same_shape(native.append_positions, {16, kBatch}),
           "catch-up append positions are a dense view at the round width");
    expect(narrow.ingress.data == frame.ingress.data && narrow.egress.data == frame.egress.data,
           "ingress and egress are shared");

    bool threw = false;
    try {
        (void)frame.narrowed(kWide + 1);
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "a round wider than the frame is rejected");
}

// MTP batch widths: each width's drafts resolve from the option (auto, off or a list), and the
// Program captures one neural family per distinct nonzero window, widest first.
void check_mtp_batch_windows() {
    using ninfer::SpeculativeBackend;
    using Windows = std::array<std::uint32_t, ninfer::kMaximumConcurrency>;
    const std::vector<std::uint32_t> none;
    Windows k3;
    k3.fill(3);
    expect(qwen::detail::mtp_batch_windows(none, false, false, 3) == k3,
           "auto without a measured table drafts the window at every width");
    expect(qwen::detail::mtp_batch_windows(none, true, true, 3) == k3,
           "off drafts the window at every width, measured table or not");
    expect(qwen::detail::mtp_batch_windows(none, false, true, 3) ==
               Windows{3, 3, 1, 1, 0, 0, 0, 0},
           "auto on the measured target takes the measured table");
    expect(qwen::detail::mtp_batch_windows(none, false, true, 2) ==
               Windows{2, 2, 1, 1, 0, 0, 0, 0},
           "the measured table never drafts past the configured window");
    const std::vector<std::uint32_t> list{3, 2, 0};
    expect(qwen::detail::mtp_batch_windows(list, false, false, 3) ==
               Windows{3, 2, 0, 0, 0, 0, 0, 0},
           "a list's last entry repeats for wider batches");
    bool threw = false;
    try {
        (void)qwen::detail::mtp_batch_windows(std::vector<std::uint32_t>{4}, false, false, 3);
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "an entry above the draft window is rejected");

    const Windows table{3, 3, 1, 1, 0, 0, 0, 0};
    expect(qwen::detail::speculative_round_shapes(SpeculativeBackend::Mtp, 3, 0, 0, table) ==
               std::vector<SpeculativeRoundShape>{{SpeculativeRoundKind::Neural, 3},
                                                  {SpeculativeRoundKind::Neural, 1}},
           "MTP adds one narrower family per distinct nonzero window, widest first");
    const Windows mixed{3, 2, 2, 1, 1, 1, 0, 0};
    expect(qwen::detail::speculative_round_shapes(SpeculativeBackend::Mtp, 3, 0, 0, mixed) ==
               std::vector<SpeculativeRoundShape>{{SpeculativeRoundKind::Neural, 3},
                                                  {SpeculativeRoundKind::Neural, 2},
                                                  {SpeculativeRoundKind::Neural, 1}},
           "every distinct window gets exactly one family");
    expect(qwen::detail::speculative_round_shapes(SpeculativeBackend::DFlash2, 7, 0, 0, table) ==
               std::vector<SpeculativeRoundShape>{{SpeculativeRoundKind::Neural, 7}},
           "the batch-width table applies to MTP only");
}

// The MTP frame viewed at a narrower round: dense views of the allocated storage at k + 1
// columns, step-major proposals and AR positions as a prefix, and the ordinary frame allocated
// beside it only when a width runs plain rounds.
void check_mtp_frame_views() {
    constexpr std::uint32_t kBatch = 8;
    constexpr std::uint32_t kWide  = 15;
    const auto build = [&](bool plain) {
        auto builder = std::make_unique<ninfer::LayoutBuilder>();
        auto layout  = qwen::begin_round_state_layout(
            *builder, qwen::RoundStateSpec{.hidden           = 64,
                                            .output_rows      = 96,
                                            .batch_capacity   = kBatch,
                                            .draft_window     = kWide,
                                            .backend          = ninfer::SpeculativeBackend::Mtp,
                                            .mtp_plain_rounds = plain});
        qwen::complete_round_state_layout(*builder, layout);
        return std::pair{std::move(builder), std::move(layout)};
    };
    auto [builder, layout] = build(true);
    HostBacking backing(builder->finish(256));
    const qwen::RoundState round(backing.span, layout);
    expect(round.ordinary.has_value(), "plain MTP rounds allocate the ordinary frame");
    auto [builder_without, layout_without] = build(false);
    expect(!layout_without.ordinary.has_value(),
           "an MTP Program that always drafts allocates no ordinary frame");

    const qwen::MtpDecodeState& frame = *round.mtp_decode;
    for (const int proposal : {1, 3}) {
        const int steps  = proposal == 1 ? 1 : proposal - 1;
        const auto mixed = frame.verification_view(kWide, proposal);
        expect(same_shape(mixed.current_drafts, {kWide, kBatch}) &&
                   same_shape(mixed.verify_ids, {kWide + 1, kBatch}) &&
                   same_shape(mixed.alignment_ids, {kWide + 1, kBatch}) &&
                   same_shape(mixed.target_logits, {96, kWide + 1, kBatch}) &&
                   same_shape(mixed.next_drafts, {kBatch, proposal}) &&
                   same_shape(mixed.ar_positions, {kBatch, steps}) &&
                   same_shape(mixed.ar_rope_positions, {kBatch, steps}) &&
                   same_shape(mixed.ar_valid_columns, {kBatch, steps}) &&
                   mixed.next_drafts.data == frame.next_drafts.data &&
                   mixed.target_logits.data == frame.target_logits.data,
               "mixed MTP keeps the wide verification frame and narrows only the proposal");
    }
    const auto native = frame.narrowed(kWide);
    expect(native.verify_ids.data == frame.verify_ids.data &&
               same_shape(native.verify_ids, {kWide + 1, kBatch}),
           "an MTP round at the allocated width views the frame unchanged");
    const auto narrow = frame.narrowed(1);
    for (const auto& [view, base, name] :
         {std::tuple{&narrow.target_rope_positions, &frame.target_rope_positions, "rope"},
          std::tuple{&narrow.licensed_tokens, &frame.licensed_tokens, "licensed"},
          std::tuple{&narrow.verify_ids, &frame.verify_ids, "verify ids"},
          std::tuple{&narrow.target_positions, &frame.target_positions, "target positions"},
          std::tuple{&narrow.target_argmax, &frame.target_argmax, "argmax"},
          std::tuple{&narrow.alignment_ids, &frame.alignment_ids, "alignment ids"}}) {
        expect(view->data == base->data && same_shape(*view, {2, kBatch}) &&
                   view->is_contiguous() && view->bytes() <= base->bytes(),
               std::string("MTP ") + name + " is a dense [2,B] view within its storage");
    }
    expect(same_shape(narrow.current_drafts, {1, kBatch}) &&
               narrow.current_drafts.data == frame.current_drafts.data,
           "MTP drafts are a dense [1,B] view");
    expect(same_shape(narrow.next_drafts, {kBatch, 1}) && narrow.next_drafts.nb[1] ==
                                                               frame.next_drafts.nb[1],
           "MTP proposals stay step-major at the same row stride");
    expect(same_shape(narrow.ar_positions, {kBatch, 1}) &&
               narrow.ar_positions.nb[1] == frame.ar_positions.nb[1],
           "MTP AR positions keep at least one step at the same stride");
    expect(same_shape(narrow.target_hidden, {64, 2, kBatch}) &&
               same_shape(narrow.target_logits, {96, 2, kBatch}) &&
               same_shape(narrow.alignment_hidden, {64, 2, kBatch}),
           "MTP hidden/logits are dense [*,2,B] views");
    const auto two = frame.narrowed(2);
    expect(same_shape(two.ar_positions, {kBatch, 1}) && same_shape(two.next_drafts, {kBatch, 2}),
           "two drafts take one AR step and two proposal steps");
    bool threw = false;
    try {
        (void)frame.narrowed(0);
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "a drafting round of zero drafts is rejected (plain rounds use the ordinary frame)");
}

void check_replay_record_views() {
    const ninfer::GdnReplayRecordSpec spec{.layers          = 3,
                                           .record_capacity = 2,
                                           .width           = 16,
                                           .conv_channels   = 32,
                                           .qk_heads        = 2,
                                           .value_heads     = 4,
                                           .key_dim         = 8,
                                           .value_dim       = 8};
    ninfer::LayoutBuilder builder;
    const auto layout = ninfer::plan_gdn_replay_records(builder, spec);
    HostBacking backing(builder.finish(256));
    const ninfer::GdnReplayRecords records(backing.span, layout);

    const auto narrow = records.narrowed(8);
    expect(narrow.spec.width == 8 && narrow.spec.layers == 3 && narrow.spec.record_capacity == 2,
           "narrowed records carry the round width");
    expect(narrow.conv.data == records.conv.data && same_shape(narrow.conv, {32, 8, 6}) &&
               narrow.key.data == records.key.data && same_shape(narrow.key, {8, 2, 8, 6}) &&
               narrow.value.data == records.value.data && same_shape(narrow.value, {8, 4, 8, 6}) &&
               narrow.gate.data == records.gate.data && same_shape(narrow.gate, {2, 4, 8, 6}),
           "narrowed planes are dense views of the native planes over layers x rows");
    const auto layer = narrow.layer(1, 2);
    expect(same_shape(layer.conv, {32, 8, 2}) && same_shape(layer.key, {8, 2, 8, 2}),
           "a narrowed layer slice has the round width");

    for (const std::int32_t width : {0, 17}) {
        bool threw = false;
        try {
            (void)records.narrowed(width);
        } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "narrowed width " + std::to_string(width) + " is rejected");
    }
}

void check_lookup_stage_columns() {
    qwen::detail::SequencePlanImpl plan;
    plan.capacity = 8192;
    plan.prefill_chunk = 1;
    expect(stage_boundary_columns(plan) == 1, "plain decode needs one column");
    plan.ngram_draft_tokens = 7;
    expect(stage_boundary_columns(plan) == 8, "a pipeline link must fit the entire lookup round");
    plan.prefill_chunk = 256;
    expect(stage_boundary_columns(plan) == 256, "wider prefill still determines the stage capacity");
}

} // namespace

int main() {
    try {
        check_round_shapes();
        check_lookup_stage_columns();
        check_dflash_frame_views();
        check_mtp_batch_windows();
        check_mtp_frame_views();
        check_replay_record_views();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " speculative round-family contract violation(s)\n";
        return 1;
    }
    std::cout << "speculative round families and per-round views hold\n";
    return 0;
}
