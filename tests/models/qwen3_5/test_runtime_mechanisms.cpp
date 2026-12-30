#include "core/layout.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/program/speculative/mtp_alignment.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/program/vision_control.h"

#include "models/qwen3_5/program/prefix_identity.h"
#include "runtime/contract/timing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace q36 = ninfer::models::qwen3_5;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void test_execution_timing_domains() {
    using namespace ninfer::runtime;
    ExecutionTimingRecorder recorder(ExecutionTimingPhase::Paused);
    recorder.include(
        {.submit_host_ns = 10, .device_wait_ns = 20, .post_host_ns = 30, .gpu_elapsed_ns = 100});
    recorder.include(
        {.submit_host_ns = 4, .device_wait_ns = 5, .post_host_ns = 6, .gpu_elapsed_ns = 80});
    const auto timing = recorder.finish();
    expect(timing.gpu_elapsed_ns == 180 && timing.host_ns() == 50 && timing.elapsed_ns() == 75,
           "overlapping GPU intervals must accumulate separately from Host and wall phases");
    const auto repeated = recorder.finish();
    expect(repeated.gpu_elapsed_ns == timing.gpu_elapsed_ns &&
               repeated.elapsed_ns() == timing.elapsed_ns(),
           "reading a completed execution timing must not accumulate its work again");
}

q36::DecoderStateSpec decoder_spec(ninfer::KvCacheStorage storage, bool mtp) {
    return q36::DecoderStateSpec{
        .full_attention_layers     = 2,
        .mtp_layers                = 1,
        .capacity                  = 129,
        .kv_heads                  = 2,
        .attention_head_dim        = 256,
        .kv_storage                = storage,
        .enable_mtp                = mtp,
        .text_physical_page_groups = 5,
        .mtp_physical_page_groups  = mtp ? 4U : 0U,
    };
}

void test_decoder_layout() {
    ninfer::LayoutBuilder bf16_builder;
    const q36::DecoderStateLayout bf16 = q36::plan_decoder_state(
        bf16_builder, decoder_spec(ninfer::KvCacheStorage::BFloat16, false));
    (void)bf16_builder.finish(256);
    expect(bf16.text_kv.pages.planes.size() == 4, "BF16 Text KV has K/V planes per layer");
    expect(bf16.text_kv.pages.spec.page_group_count == 5 &&
               bf16.text_kv.execution_tables.front().spec.logical_page_capacity == 3 &&
               bf16.text_kv.execution_tables.front().spec.table_rows == 1,
           "Text KV separates five physical pages from three logical pages");
    expect(std::all_of(bf16.text_kv.pages.planes.begin(), bf16.text_kv.pages.planes.end(),
                       [](const ninfer::DeviceKVPlaneLayout& plane) {
                           return plane.geometry.dtype == ninfer::DType::BF16;
                       }),
           "BF16 KV has no scale planes");
    expect(!bf16.mtp_kv.has_value(), "disabled MTP omits KV storage");
    expect(bf16.kv_payload_bytes() == bf16.text_kv.payload_bytes(), "BF16 KV payload accounting");

    ninfer::LayoutBuilder int8_builder;
    const q36::DecoderStateLayout int8 = q36::plan_decoder_state(
        int8_builder, decoder_spec(ninfer::KvCacheStorage::Int8Group64, true));
    (void)int8_builder.finish(256);
    expect(int8.text_kv.pages.planes.size() == 8 &&
               int8.text_kv.pages.planes[2].geometry.dtype == ninfer::DType::FP16 &&
               int8.text_kv.pages.planes[3].geometry.dtype == ninfer::DType::FP16,
           "INT8 Text KV has code and scale planes per layer");
    expect(int8.mtp_kv.has_value() && int8.mtp_kv->layers == 1 &&
               int8.mtp_kv->pages.planes.size() == 4 &&
               int8.mtp_kv->pages.spec.page_group_count == 4 &&
               int8.mtp_kv->execution_tables.front().spec.logical_page_capacity == 3,
           "enabled MTP has one paged KV layer");
    expect(int8.mtp_kv && int8.mtp_kv->pages.planes[2].geometry.dtype == ninfer::DType::FP16 &&
               int8.mtp_kv->pages.planes[3].geometry.dtype == ninfer::DType::FP16,
           "INT8 MTP KV has scale planes");
    expect(int8.kv_payload_bytes() == int8.text_kv.payload_bytes() + int8.mtp_kv->payload_bytes(),
           "INT8 Text/MTP KV payload accounting");

    q36::DecoderStateSpec fp8_spec = decoder_spec(ninfer::KvCacheStorage::Fp8E4M3Row256, true);
    ninfer::LayoutBuilder fp8_builder;
    const q36::DecoderStateLayout fp8 = q36::plan_decoder_state(fp8_builder, fp8_spec);
    (void)fp8_builder.finish(256);
    expect(fp8.text_kv.pages.planes.size() == 8 &&
               fp8.text_kv.pages.planes[0].geometry.dtype == ninfer::DType::FP8_E4M3FN &&
               fp8.text_kv.pages.planes[2].geometry.dtype == ninfer::DType::FP16 &&
               fp8.text_kv.pages.planes[2].geometry.leading_extent == 1,
           "FP8 Text KV has row-scaled code and scale planes per layer");
    expect(fp8.mtp_kv && fp8.mtp_kv->pages.planes.size() == 4 &&
               fp8.mtp_kv->pages.planes[0].geometry.dtype == ninfer::DType::FP8_E4M3FN &&
               fp8.mtp_kv->pages.planes[2].geometry.leading_extent == 1,
           "FP8 MTP KV has row-scaled code and scale planes");
    expect(fp8.kv_payload_bytes() == fp8.text_kv.payload_bytes() + fp8.mtp_kv->payload_bytes(),
           "FP8 Text/MTP KV payload accounting");

    ninfer::LayoutBuilder rk8v4_builder;
    const q36::DecoderStateLayout rk8v4 = q36::plan_decoder_state(
        rk8v4_builder, decoder_spec(ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, true));
    (void)rk8v4_builder.finish(256);
    expect(rk8v4.text_kv.pages.planes.size() == 8 &&
               rk8v4.text_kv.pages.planes[0].geometry.dtype == ninfer::DType::I8 &&
               rk8v4.text_kv.pages.planes[0].geometry.leading_extent == 256 &&
               rk8v4.text_kv.pages.planes[1].geometry.dtype == ninfer::DType::U8 &&
               rk8v4.text_kv.pages.planes[1].geometry.leading_extent == 128,
           "rk8v4 Text KV has a rotated INT8 key plane and a packed int4 value plane");
    expect(rk8v4.kv_payload_bytes() ==
               rk8v4.text_kv.payload_bytes() + rk8v4.mtp_kv->payload_bytes(),
           "rk8v4 Text/MTP KV payload accounting");

    ninfer::LayoutBuilder rk4v4_builder;
    const q36::DecoderStateLayout rk4v4 =
        q36::plan_decoder_state(rk4v4_builder, decoder_spec(ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value, true));
    (void)rk4v4_builder.finish(256);
    expect(rk4v4.text_kv.pages.planes.size() == 8 &&
               rk4v4.text_kv.pages.planes[0].geometry.dtype == ninfer::DType::U8 &&
               rk4v4.text_kv.pages.planes[0].geometry.leading_extent == 128 &&
               rk4v4.text_kv.pages.planes[1].geometry.dtype == ninfer::DType::U8 &&
               rk4v4.text_kv.pages.planes[1].geometry.leading_extent == 128,
           "rk4v4 Text KV has packed Lloyd-Max key and packed int4 value planes");
    expect(rk4v4.kv_payload_bytes() * 1000 < rk8v4.kv_payload_bytes() * 700,
           "rk4v4 KV is at least 30% smaller than rk8v4");

    ninfer::LayoutBuilder nvfp4_builder;
    const q36::DecoderStateLayout nvfp4 = q36::plan_decoder_state(
        nvfp4_builder, decoder_spec(ninfer::KvCacheStorage::Nvfp4Group16, true));
    (void)nvfp4_builder.finish(256);
    expect(nvfp4.text_kv.pages.planes.size() == 8 &&
               nvfp4.text_kv.pages.planes[0].geometry.dtype == ninfer::DType::U8 &&
               nvfp4.text_kv.pages.planes[0].geometry.leading_extent == 128 &&
               nvfp4.text_kv.pages.planes[1].geometry.dtype == ninfer::DType::U8 &&
               nvfp4.text_kv.pages.planes[1].geometry.leading_extent == 128 &&
               nvfp4.text_kv.pages.planes[2].geometry.dtype == ninfer::DType::U8 &&
               nvfp4.text_kv.pages.planes[2].geometry.leading_extent == 16 &&
               nvfp4.text_kv.pages.planes[3].geometry.dtype == ninfer::DType::U8 &&
               nvfp4.text_kv.pages.planes[3].geometry.leading_extent == 16,
           "NVFP4 Text KV has packed e2m1 key/value planes and raw-byte group-16 scale planes");
    expect(nvfp4.kv_payload_bytes() ==
               nvfp4.text_kv.payload_bytes() + nvfp4.mtp_kv->payload_bytes(),
           "NVFP4 Text/MTP KV payload accounting");

    ninfer::LayoutBuilder k8v4_builder;
    const q36::DecoderStateLayout k8v4 = q36::plan_decoder_state(
        k8v4_builder, decoder_spec(ninfer::KvCacheStorage::Fp8KeyNvfp4Value, true));
    (void)k8v4_builder.finish(256);
    expect(k8v4.text_kv.pages.planes.size() == 8 &&
               k8v4.text_kv.pages.planes[0].geometry.dtype == ninfer::DType::FP8_E4M3FN &&
               k8v4.text_kv.pages.planes[0].geometry.leading_extent == 256 &&
               k8v4.text_kv.pages.planes[1].geometry.dtype == ninfer::DType::U8 &&
               k8v4.text_kv.pages.planes[1].geometry.leading_extent == 128 &&
               k8v4.text_kv.pages.planes[2].geometry.dtype == ninfer::DType::FP16 &&
               k8v4.text_kv.pages.planes[2].geometry.leading_extent == 1 &&
               k8v4.text_kv.pages.planes[3].geometry.dtype == ninfer::DType::U8 &&
               k8v4.text_kv.pages.planes[3].geometry.leading_extent == 16,
           "K8V4 Text KV has an FP8 key plane and a packed e2m1 value plane with mismatched "
           "scale codings");
    expect(k8v4.kv_payload_bytes() ==
               k8v4.text_kv.payload_bytes() + k8v4.mtp_kv->payload_bytes(),
           "K8V4 Text/MTP KV payload accounting");

    // A per-layer cache: layer 0 rk4v4, layer 1 int8. Each layer's planes are its own format's,
    // the text payload is the two uniform payloads' mean, and the MTP cache keeps kv_storage.
    q36::DecoderStateSpec mixed_spec = decoder_spec(ninfer::KvCacheStorage::Int8Group64, true);
    mixed_spec.text_layer_storage = {ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value,
                                     ninfer::KvCacheStorage::Int8Group64};
    ninfer::LayoutBuilder mixed_builder;
    const q36::DecoderStateLayout mixed = q36::plan_decoder_state(mixed_builder, mixed_spec);
    (void)mixed_builder.finish(256);
    const auto& planes = mixed.text_kv.pages.planes;
    expect(planes.size() == 8 && mixed.text_kv.layer_storage == mixed_spec.text_layer_storage &&
               planes[0].geometry == rk4v4.text_kv.pages.planes[0].geometry &&
               planes[1].geometry == rk4v4.text_kv.pages.planes[1].geometry &&
               planes[4].geometry == int8.text_kv.pages.planes[4].geometry &&
               planes[5].geometry == int8.text_kv.pages.planes[5].geometry,
           "a per-layer Text KV lays out each layer in its own format");
    expect(2 * mixed.text_kv.payload_bytes() ==
               rk4v4.text_kv.payload_bytes() + int8.text_kv.payload_bytes(),
           "a per-layer Text KV holds each layer's own bytes");
    expect(mixed.mtp_kv && mixed.mtp_kv->layer_storage.empty() &&
               mixed.mtp_kv->payload_bytes() == int8.mtp_kv->payload_bytes(),
           "a per-layer cache keeps the MTP layer at kv_storage");
    const auto refuses = [](q36::DecoderStateSpec spec) {
        ninfer::LayoutBuilder builder;
        try {
            (void)q36::plan_decoder_state(builder, spec);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    q36::DecoderStateSpec short_spec = mixed_spec;
    short_spec.text_layer_storage.pop_back();
    q36::DecoderStateSpec fp8_mix = mixed_spec;
    fp8_mix.text_layer_storage[0] = ninfer::KvCacheStorage::Fp8E4M3Row256;
    q36::DecoderStateSpec bf16_base = mixed_spec;
    bf16_base.kv_storage = ninfer::KvCacheStorage::BFloat16;
    expect(refuses(short_spec) && refuses(fp8_mix) && refuses(bf16_base),
           "a per-layer cache refuses a short list or a format outside the INT8 family");

    // Layer 0 lives in the StateImage's sliding KV ring, so the text pages hold layer 1 alone.
    q36::DecoderStateSpec ring_spec = decoder_spec(ninfer::KvCacheStorage::Int8Group64, true);
    ring_spec.text_ring_layers      = {true, false};
    ninfer::LayoutBuilder ring_builder;
    const q36::DecoderStateLayout ring = q36::plan_decoder_state(ring_builder, ring_spec);
    (void)ring_builder.finish(256);
    expect(ring.text_kv.pages.planes.size() == 4 && ring.text_kv.layers == 2 &&
               2 * ring.text_kv.payload_bytes() == int8.text_kv.payload_bytes() &&
               ring.mtp_kv && ring.mtp_kv->payload_bytes() == int8.mtp_kv->payload_bytes(),
           "a ringed layer takes no page of the text cache");
    q36::DecoderStateSpec short_ring = ring_spec;
    short_ring.text_ring_layers.pop_back();
    q36::DecoderStateSpec all_ring = ring_spec;
    all_ring.text_ring_layers      = {true, true};
    q36::DecoderStateSpec mixed_ring = ring_spec;
    mixed_ring.text_layer_storage    = mixed_spec.text_layer_storage;
    expect(refuses(short_ring) && refuses(all_ring) && refuses(mixed_ring),
           "a ring refuses a short list, a cache with no paged layer, or a per-layer format");
}

void test_round_layout() {
    ninfer::LayoutBuilder builder;
    q36::RoundStateLayout round = q36::begin_round_state_layout(
        builder, q36::RoundStateSpec{.hidden       = 32,
                                     .output_rows  = 128,
                                     .draft_window = 5,
                                     .backend      = ninfer::SpeculativeBackend::Mtp});
    (void)builder.add_tensor(ninfer::DType::BF16, {32, 16}, 256, "exact prefill hidden");
    q36::complete_round_state_layout(builder, round);
    (void)builder.finish(256);
    expect(round.complete, "round layout completes");
    expect(round.logits.shape[0] == 128 && round.logits.shape[1] == 1, "round logits shape");
    expect(round.mtp.has_value() && round.mtp->draft_tokens.shape[0] == 5 &&
               round.mtp->target_input_ids.shape[0] == 6,
           "MTP prefill scratch shapes");
    expect(round.mtp.has_value() && round.mtp->position.shape[0] == 1,
           "MTP prefill scratch is explicit");
    expect(round.mtp_decode.has_value() && round.mtp_decode->alignment_ids.shape[0] == 6 &&
               round.mtp_decode->alignment_ids.shape[1] == 1,
           "MTP decode frame is explicit");

    ninfer::LayoutBuilder speculative_builder;
    q36::RoundStateLayout dflash = q36::begin_round_state_layout(
        speculative_builder, q36::RoundStateSpec{.hidden       = 32,
                                                 .output_rows  = 128,
                                                 .draft_window = 15,
                                                 .backend = ninfer::SpeculativeBackend::DFlash});
    q36::complete_round_state_layout(speculative_builder, dflash);
    (void)speculative_builder.finish(256);
    expect(dflash.logits.shape[1] == 1 && dflash.dflash_prefill.has_value() &&
               dflash.dflash_prefill->local_append_count.shape[0] == 1 &&
               dflash.dflash_decode.has_value() &&
               dflash.dflash_decode->draft_tokens.shape[0] == 15,
           "K=15 DFlash storage is backend-owned");
    expect(!dflash.mtp.has_value() && !dflash.mtp_decode.has_value(),
           "DFlash layout does not allocate MTP storage");

    ninfer::LayoutBuilder scoring_builder;
    auto scoring = q36::begin_round_state_layout(
        scoring_builder, {.hidden = 32, .output_rows = 128, .causal_scoring = true});
    q36::complete_round_state_layout(scoring_builder, scoring);
    expect(scoring.rope_delta.region.bytes != 0 && scoring.text_kv_table_row.region.bytes != 0,
           "scoring keeps its Text prefill controls");
    expect(!scoring.ordinary && !scoring.mtp_decode && !scoring.dflash_decode &&
               scoring.token.region.bytes == 0 && scoring.logits.region.bytes == 0,
           "scoring does not reserve generation frames or sampled output");
    expect(!scoring.score_decode, "prefill-only scoring plans no decode frame");

    // Decode scoring (EngineOptions::scoring_decode_window) plans one frame at its widest window.
    ninfer::LayoutBuilder decode_builder;
    auto decode = q36::begin_round_state_layout(
        decode_builder,
        {.hidden = 32, .output_rows = 128, .causal_scoring = true, .score_decode_width = 4});
    q36::complete_round_state_layout(decode_builder, decode);
    (void)decode_builder.finish(256);
    expect(decode.score_decode.has_value(), "decode scoring plans its frame");
    if (decode.score_decode) {
        const q36::ScoreDecodeStateLayout& frame = *decode.score_decode;
        expect(frame.ingress.bytes == sizeof(q36::ScoreDecodeIngress),
               "the decode frame ingress holds one ScoreDecodeIngress");
        expect(frame.logits.shape[0] == 128 && frame.logits.shape[1] == 4 &&
                   frame.logits.dtype == ninfer::DType::BF16,
               "the decode frame logits are [vocab, width] BF16");
        expect(frame.hidden.shape[0] == 32 && frame.hidden.shape[1] == 4,
               "the decode frame hidden is [hidden, width]");
        expect(frame.target_tokens.shape[0] == 4 && frame.logprobs.shape[0] == 4 &&
                   frame.logprobs.dtype == ninfer::DType::FP32,
               "the decode frame argmax and log-probabilities are [width]");
    }
    expect(!decode.ordinary && decode.token.region.bytes == 0,
           "decode scoring still reserves no generation frame");
    const auto refused = [](q36::RoundStateSpec spec) {
        ninfer::LayoutBuilder builder;
        try {
            (void)q36::begin_round_state_layout(builder, spec);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    expect(!round.draft_context_rows && !dflash.draft_context_rows,
           "without --draft-context-rows no context-row ids are planned");

    // --draft-context-rows plans one I32 id per slot after the rest of the round state, and
    // leaves every other region where the layout without it puts it.
    for (const auto backend : {ninfer::SpeculativeBackend::Mtp, ninfer::SpeculativeBackend::DFlash2}) {
        const q36::RoundStateSpec off{.hidden = 32, .output_rows = 128, .draft_window = 7,
                                      .backend = backend};
        q36::RoundStateSpec on = off;
        on.draft_context_rows  = 512;
        ninfer::LayoutBuilder off_builder;
        ninfer::LayoutBuilder on_builder;
        auto without = q36::begin_round_state_layout(off_builder, off);
        auto with    = q36::begin_round_state_layout(on_builder, on);
        q36::complete_round_state_layout(off_builder, without);
        q36::complete_round_state_layout(on_builder, with);
        const std::size_t off_bytes = off_builder.finish(256);
        const std::size_t on_bytes  = on_builder.finish(256);
        expect(with.draft_context_rows.has_value() &&
                   with.draft_context_rows->dtype == ninfer::DType::I32 &&
                   with.draft_context_rows->shape[0] == 512 &&
                   with.draft_context_rows->region.bytes == 512 * sizeof(std::int32_t),
               "context-row ids are I32 [C]");
        expect(with.draft_context_rows && with.draft_context_rows->region.offset >= off_bytes &&
                   on_bytes == off_bytes + 512 * sizeof(std::int32_t),
               "context-row ids are the one term the option adds, after the round state");
        expect(with.logits.region.offset == without.logits.region.offset,
               "context rows move no other round-state region");
    }
    expect(refused({.hidden = 32, .output_rows = 128, .draft_context_rows = 512}),
           "context rows without a speculative backend are refused");
    expect(refused({.hidden = 32, .output_rows = 128, .draft_window = 3,
                    .backend = ninfer::SpeculativeBackend::Mtp, .draft_context_rows = 2049}),
           "more than 2048 context rows are refused");
    expect(refused({.hidden = 32, .output_rows = 128, .score_decode_width = 4}),
           "a decode scoring frame without causal scoring is refused");
    expect(refused({.hidden = 32, .output_rows = 128, .causal_scoring = true,
                    .score_decode_width = 17}),
           "a decode scoring frame wider than the verify domain is refused");
}

void test_scoring_replay_records() {
    using ninfer::SpeculativeBackend;
    // Speculative generation records its widest round; decode scoring records its window from two
    // columns up (one column is the ordinary step, which records nothing); otherwise none.
    expect(q36::detail::replay_record_width(SpeculativeBackend::Mtp, 3, false, 0) == 4,
           "MTP records its widest verify round");
    expect(q36::detail::replay_record_width(SpeculativeBackend::None, 0, false, 0) == 0,
           "ordinary generation records nothing");
    expect(q36::detail::replay_record_width(SpeculativeBackend::None, 0, true, 0) == 0,
           "prefill-only scoring records nothing");
    expect(q36::detail::replay_record_width(SpeculativeBackend::None, 0, true, 1) == 0,
           "T=1 decode scoring records nothing");
    expect(q36::detail::replay_record_width(SpeculativeBackend::None, 0, true, 3) == 3,
           "T=3 decode scoring records three columns");
    expect(q36::detail::replay_record_width(SpeculativeBackend::None, 0, true, 16) == 16,
           "the widest decode scoring window records sixteen columns");
}

void test_mtp_alignment() {
    const std::vector<std::int32_t> scatter{2, 4, 7};
    const q36::MtpAlignmentWindow first = q36::plan_mtp_alignment_window(8, 0, 4);
    expect(first.hidden_begin == 0 && first.position_begin == 0 &&
               first.shifted_embedding_begin == 1 && first.columns == 4 &&
               !first.final_column_uses_generated_token,
           "non-final MTP alignment window");
    const q36::MtpVisualOverlap first_visual = q36::shifted_visual_overlap(scatter, 8, first);
    expect(first_visual.source_begin == 0 &&
               first_visual.destination_columns == std::vector<std::int32_t>({1, 3}),
           "non-final shifted visual overlap");

    const q36::MtpAlignmentWindow final = q36::plan_mtp_alignment_window(8, 4, 4);
    expect(final.shifted_embedding_begin == 5 && final.final_column_uses_generated_token,
           "final MTP alignment window");
    const q36::MtpVisualOverlap final_visual = q36::shifted_visual_overlap(scatter, 8, final);
    expect(final_visual.source_begin == 2 &&
               final_visual.destination_columns == std::vector<std::int32_t>({2}),
           "final shifted visual overlap excludes generated-token column");
}

void test_vision_control() {
    q36::PreparedPromptData prompt;
    prompt.token_ids.resize(7);
    prompt.token_types           = {0, static_cast<std::uint8_t>(q36::PromptModality::Image),
                                    0, static_cast<std::uint8_t>(q36::PromptModality::Video),
                                    0, static_cast<std::uint8_t>(q36::PromptModality::Video),
                                    0};
    prompt.prepare.media_items   = 2;
    prompt.prepare.raw_patches   = 12;
    prompt.prepare.vision_tokens = 3;
    prompt.vision_items          = {
        q36::VisionItem{.modality    = q36::PromptModality::Image,
                                 .grid        = {.temporal = 1, .height = 2, .width = 2},
                                 .patch_begin = 0,
                                 .patch_count = 4,
                                 .token_spans = {{.begin = 1, .count = 1}}},
        q36::VisionItem{.modality    = q36::PromptModality::Video,
                                 .grid        = {.temporal = 2, .height = 2, .width = 2},
                                 .patch_begin = 4,
                                 .patch_count = 8,
                                 .token_spans = {{.begin = 3, .count = 1}, {.begin = 5, .count = 1}}},
    };

    const q36::VisionControlPlan plan =
        q36::plan_vision_control(prompt, {.spatial_merge_size = 2, .position_grid_side = 48});
    const q36::VisionControl control = q36::build_vision_control(prompt, plan, 0);
    expect(control.items.size() == 2, "Vision per-item control count");
    expect(control.items[0].patch_begin == 0 && control.items[0].patch_count == 4 &&
               control.items[0].merged_count == 1 && control.items[0].segment_length == 4 &&
               control.items[0].segment_count == 1 &&
               control.items[0].scatter_indices == std::vector<std::int32_t>({1}) &&
               control.items[0].position_ids.size() == 8 &&
               control.items[0].position_table_indices.size() == 16 &&
               control.items[0].position_table_weights.size() == 16,
           "image item control offsets");
    expect(control.items[1].patch_begin == 4 && control.items[1].patch_count == 8 &&
               control.items[1].merged_count == 2 && control.items[1].segment_length == 4 &&
               control.items[1].segment_count == 2 &&
               control.items[1].scatter_indices == std::vector<std::int32_t>({3, 5}) &&
               control.items[1].position_ids.size() == 16 &&
               control.items[1].position_table_indices.size() == 32 &&
               control.items[1].position_table_weights.size() == 32,
           "video item control offsets");

    const q36::VisionControl suffix = q36::build_vision_control(prompt, plan, 1);
    expect(suffix.prepared_item_begin == 1 && suffix.items.size() == 1 &&
               suffix.items[0].patch_begin == control.items[1].patch_begin &&
               suffix.items[0].scatter_indices == control.items[1].scatter_indices &&
               suffix.items[0].position_ids == control.items[1].position_ids,
           "Vision suffix control contents");
}

// A windowed tower (Muse Glimmer): window order, its positions and the reference's position-table
// reads, on a 6 x 4 patch grid with windows of 4 x 4 patches and a 4 x 4 table.
void test_windowed_vision_control() {
    q36::PreparedPromptData prompt;
    prompt.token_ids.resize(6);
    prompt.token_types.assign(6, static_cast<std::uint8_t>(q36::PromptModality::Image));
    prompt.prepare.media_items   = 1;
    prompt.prepare.raw_patches   = 24;
    prompt.prepare.vision_tokens = 6;
    const auto control_of = [&](std::int32_t height, std::int32_t width) {
        prompt.vision_items = {q36::VisionItem{.modality    = q36::PromptModality::Image,
                                               .grid        = {.temporal = 1, .height = height, .width = width},
                                               .patch_begin = 0,
                                               .patch_count = 24,
                                               .token_spans = {{.begin = 0, .count = 6}}}};
        q36::VisionConfig config;
        config.spatial_merge_size = 2;
        config.position_grid_side = 4;
        config.window_side        = 4;
        config.swapped_rope_axes  = true;
        config.position_sampling  = q36::VisionPositionSampling::SwappedHalfPixelZeros;
        return q36::build_vision_control(prompt, q36::plan_vision_control(prompt, config), 0).items.at(0);
    };
    // Wide: 2 x 3 merge blocks; the first window takes the left 2 x 2, the second the last column.
    const auto wide = control_of(4, 6);
    expect(wide.window_blocks == std::vector<std::int32_t>({0, 1, 3, 4, 2, 5}) &&
               wide.window_slots == std::vector<std::int32_t>({0, 1, 4, 2, 3, 5}) &&
               wide.window_offsets == std::vector<std::int32_t>({0, 16, 24}) && wide.segment_length == 24,
           "Vision window order and bounds");
    // Slot 4 is merge block 2, patches (0..1, 4..5); the axes are x + 1 then y + 1.
    expect(std::vector<std::int32_t>(wide.position_ids.begin() + 16, wide.position_ids.begin() + 20) ==
                   std::vector<std::int32_t>({5, 6, 5, 6}) &&
               std::vector<std::int32_t>(wide.position_ids.begin() + 40, wide.position_ids.begin() + 44) ==
                   std::vector<std::int32_t>({1, 1, 2, 2}),
           "Vision window positions");
    // Tall: patch (1, 0) has raster index 4, which the reference decodes in rows of h = 6 as (0, 4) of
    // a w x h = 4 x 6 grid: row (0.5 * 4/4 - 0.5) = 0, column 4.5 * 4/6 - 0.5 = 2.5.
    const auto tall = control_of(6, 4);
    const auto taps = [&](std::size_t patch) {
        std::vector<float> table(16, 0.0F);
        for (std::size_t i = 0; i < 4; ++i) {
            table[static_cast<std::size_t>(tall.position_table_indices[patch * 4 + i])] +=
                tall.position_table_weights[patch * 4 + i];
        }
        return table;
    };
    const auto close = [](float a, float b) { return std::abs(a - b) < 1.0e-6F; };
    // Prepared order is by merge block, so patch (1, 0) is the third.
    const auto second = taps(2);
    expect(close(second[2], 0.5F) && close(second[3], 0.5F), "Vision half-pixel position taps");
    // Patch (0, 0): column 0.5 * 4/6 - 0.5 = -1/6, whose tap outside the table counts zero.
    const auto corner = taps(0);
    float sum         = 0.0F;
    for (const float weight : corner) { sum += weight; }
    expect(close(corner[0], 5.0F / 6.0F) && close(sum, 5.0F / 6.0F), "Vision position taps past the table's edge");
}

q36::PreparedPromptData identity_prompt(std::uint8_t digest_byte = 1) {
    q36::PreparedPromptData prompt;
    prompt.token_ids   = {10, 248056, 248056, 11};
    prompt.token_types = {0, static_cast<std::uint8_t>(q36::PromptModality::Image),
                          static_cast<std::uint8_t>(q36::PromptModality::Image), 0};
    prompt.positions   = {0, 1, 1, 3, 0, 1, 1, 3, 0, 1, 2, 3};
    prompt.rope_delta  = 0;
    q36::VisionItem item{.modality    = q36::PromptModality::Image,
                         .grid        = {.temporal = 1, .height = 2, .width = 4},
                         .patch_begin = 0,
                         .patch_count = 8,
                         .token_spans = {{.begin = 1, .count = 2}}};
    item.content_digest.fill(digest_byte);
    prompt.vision_items.push_back(std::move(item));
    return prompt;
}

void append_text_token(q36::PreparedPromptData& prompt, ninfer::TokenId token,
                       std::int32_t position) {
    const std::size_t old_tokens = prompt.token_ids.size();
    std::vector<std::int32_t> positions;
    positions.reserve(3 * (old_tokens + 1));
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto begin =
            prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * old_tokens);
        positions.insert(positions.end(), begin, begin + static_cast<std::ptrdiff_t>(old_tokens));
        positions.push_back(position);
    }
    prompt.token_ids.push_back(token);
    prompt.token_types.push_back(0);
    prompt.positions = std::move(positions);
}

void test_prefix_identity() {
    q36::PreparedPromptData original    = identity_prompt();
    std::vector<ninfer::TokenId> ledger = original.token_ids;
    q36::detail::ResidentPrefixIdentity resident;
    q36::detail::PrefixShortlistDigests digests;
    resident.reserve(16);
    resident.assign(original);
    digests.reserve(16);
    digests.assign(original);

    expect(q36::detail::prefix_matches(original, ledger, resident, original.token_ids.size()),
           "identical multimodal prefix identity");

    q36::PreparedPromptData changed_media = identity_prompt(2);
    expect(!q36::detail::prefix_matches(changed_media, ledger, resident,
                                        changed_media.token_ids.size()),
           "different media content must not reuse placeholder tokens");
    expect(q36::detail::prefix_matches(changed_media, ledger, resident, 1),
           "media wholly after the frontier does not affect prefix identity");
    expect(!q36::detail::prefix_matches(original, ledger, resident, 2),
           "frontier must not divide one Vision item");

    q36::PreparedPromptData changed_position = identity_prompt();
    changed_position.positions[0] += 1;
    expect(!q36::detail::prefix_matches(changed_position, ledger, resident,
                                        changed_position.token_ids.size()),
           "different MRoPE positions must not reuse resident state");

    q36::PreparedPromptData changed_decomposition              = identity_prompt();
    changed_decomposition.identity.rewrite_execution_frontiers = {1};
    expect(!q36::detail::prefix_matches(changed_decomposition, ledger, resident,
                                        changed_decomposition.token_ids.size()),
           "different GDN execution decomposition must not reuse resident state");
    changed_decomposition.identity.rewrite_execution_frontiers = {4};
    expect(q36::detail::prefix_matches(changed_decomposition, ledger, resident, 3),
           "execution decomposition wholly after the frontier changed prefix identity");

    q36::PreparedPromptData resident_future              = identity_prompt();
    resident_future.identity.rewrite_execution_frontiers = {1, 4};
    q36::detail::ResidentPrefixIdentity resident_with_future;
    resident_with_future.assign(resident_future);
    q36::PreparedPromptData incoming_future              = identity_prompt();
    incoming_future.identity.rewrite_execution_frontiers = {1, 3};
    expect(q36::detail::prefix_matches(incoming_future, ledger, resident_with_future, 1),
           "resident execution decomposition after the frontier changed prefix identity");
    expect(!q36::detail::prefix_matches(incoming_future, ledger, resident_with_future, 3),
           "different execution decomposition inside the frontier reused resident state");

    q36::detail::PrefixShortlistDigests future_digest;
    future_digest.assign(resident_future);
    q36::detail::PrefixShortlistDigests incoming_digest;
    incoming_digest.assign(incoming_future);
    expect(future_digest.at(1) == incoming_digest.at(1),
           "future execution boundaries changed an earlier content shortlist");
    expect(future_digest.at(3) != incoming_digest.at(3),
           "different in-prefix execution boundaries shared a shortlist digest");

    resident.append_generated(1, original.rope_delta);
    ledger.push_back(12);
    const std::array<ninfer::TokenId, 1> generated{12};
    digests.append_generated(generated, original.rope_delta);
    append_text_token(original, 12, 4);
    q36::detail::PrefixShortlistDigests rebuilt;
    rebuilt.assign(original);
    expect(digests.at(ledger.size()) == rebuilt.at(ledger.size()),
           "incremental generated-token shortlist diverged from a full rebuild");
    expect(q36::detail::prefix_matches(original, ledger, resident, ledger.size()),
           "generated multimodal continuation identity");

    q36::PreparedPromptData accepted_rebuild = identity_prompt();
    const std::array<ninfer::TokenId, 3> proposed{20, 21, 22};
    const std::span<const ninfer::TokenId> accepted(proposed.data(), 2);
    std::vector<ninfer::TokenId> accepted_ledger = accepted_rebuild.token_ids;
    accepted_ledger.insert(accepted_ledger.end(), accepted.begin(), accepted.end());
    q36::detail::ResidentPrefixIdentity accepted_resident;
    q36::detail::PrefixShortlistDigests accepted_digests;
    accepted_resident.assign(accepted_rebuild);
    accepted_digests.assign(accepted_rebuild);
    accepted_resident.append_generated(accepted.size(), accepted_rebuild.rope_delta, 1);
    accepted_digests.append_generated(accepted, accepted_rebuild.rope_delta, 1);
    append_text_token(accepted_rebuild, accepted[0], 4);
    append_text_token(accepted_rebuild, accepted[1], 5);
    accepted_rebuild.identity.rewrite_execution_frontiers = {5};
    q36::detail::PrefixShortlistDigests rebuilt_accepted_digests;
    rebuilt_accepted_digests.assign(accepted_rebuild);
    expect(q36::detail::prefix_matches(accepted_rebuild, accepted_ledger, accepted_resident,
                                       accepted_ledger.size()) &&
               accepted_digests.at(accepted_ledger.size()) ==
                   rebuilt_accepted_digests.at(accepted_ledger.size()),
           "accepted generated prefix and rebuilt history formed different cache identities");

    const q36::PreparedPromptData prompt_only = identity_prompt();
    resident.truncate(prompt_only.token_ids.size());
    digests.truncate(prompt_only.token_ids.size());
    ledger.resize(prompt_only.token_ids.size());
    q36::detail::PrefixShortlistDigests prompt_digest;
    prompt_digest.assign(prompt_only);
    expect(digests.at(ledger.size()) == prompt_digest.at(ledger.size()),
           "truncated shortlist did not restore the original frontier digest");
    expect(q36::detail::prefix_matches(prompt_only, ledger, resident, ledger.size()),
           "truncated multimodal continuation identity");
}

void test_regular_prefix_identity() {
    const auto prompt = [](std::size_t count, std::int32_t origin = 0) {
        q36::PreparedPromptData value;
        value.token_ids.assign(count, 12);
        value.token_types.assign(count, 0);
        value.positions.resize(3 * count);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            for (std::size_t i = 0; i < count; ++i) {
                value.positions[axis * count + i] = origin + static_cast<std::int32_t>(i);
            }
        }
        return value;
    };
    auto original = prompt(128, 7);
    q36::detail::ResidentPrefixIdentity left, right;
    left.assign(original);
    right.assign(original);
    expect(left.equals(right), "independently prepared regular position identities differ");
    const auto check_against_input = [&](const auto& value, const auto& identity) {
        // matches reads the stored arrays against the public input, without the prefix shortcut.
        for (std::size_t count = 0; count <= value.token_ids.size(); ++count) {
            expect(left.prefix_equals(identity, count) == left.matches(value, count),
                   "resident identity comparison disagrees with the prepared input");
        }
    };
    for (std::size_t axis = 0; axis < 3; ++axis) {
        auto changed = original;
        changed.positions[axis * 128 + 64] += 1;
        right.assign(changed);
        check_against_input(changed, right);
    }
    auto changed            = original;
    changed.token_types[64] = 1;
    right.assign(changed);
    check_against_input(changed, right);
    changed = prompt(128, 8);
    right.assign(changed);
    check_against_input(changed, right);
    changed                                      = original;
    changed.identity.rewrite_execution_frontiers = {64};
    right.assign(changed);
    check_against_input(changed, right);

    left.append_generated(2, 7);
    right.assign(prompt(130, 7));
    expect(left.equals(right), "regular generated positions differ from a full rebuild");
    left.append_generated(1, 8);
    right.assign(prompt(131, 7));
    expect(left.prefix_equals(right, 130) && !left.equals(right),
           "a changed generated position was ignored");
    left.truncate(128);
    left.append_generated(3, 7);
    expect(left.equals(right), "truncation retained discarded position differences");

    left.truncate(0);
    left.append_generated(3, -4);
    right.assign(prompt(3, -4));
    expect(left.equals(right), "empty truncated identity retained an old position origin");
    q36::detail::ResidentPrefixIdentity saved = left;
    right.assign(prompt(3, 11));
    left.swap(right);
    expect(right.equals(saved) && !left.equals(saved), "swap lost the exact position identity");
    left.clear();
    left.append_generated(3, -4);
    expect(left.equals(saved), "cleared identity retained its prior position metadata");
    auto moved = std::move(left);
    left.append_generated(1, 0);
    left.append_generated(1, 1);
    right.assign(prompt(2));
    expect(moved.equals(saved) && left.prefix_equals(right, 1) && !left.equals(right),
           "reusing a moved-from identity ignored a new position difference");

    auto vision       = identity_prompt();
    auto other_vision = identity_prompt(2);
    left.assign(vision);
    right.assign(other_vision);
    check_against_input(other_vision, right);
}

} // namespace

int main() {
    test_execution_timing_domains();
    test_decoder_layout();
    test_round_layout();
    test_scoring_replay_records();
    test_mtp_alignment();
    test_vision_control();
    test_windowed_vision_control();
    test_prefix_identity();
    test_regular_prefix_identity();
    if (failures != 0) {
        std::cerr << failures << " Qwen3.6 runtime mechanism checks failed\n";
        return 1;
    }
    std::cout << "Qwen3.6 runtime mechanism checks passed\n";
    return 0;
}
