#include "artifact/binder.h"
#include "artifact/file_io.h"
#include "artifact/framing.h"
#include "artifact/reader.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;

void file_set_and_bindings() {
    Fixture fixture;
    fixture.write(true);
    Reader reader(fixture.entry);
    const auto bytes = reader.read_object(reader.find("q5"));
    require(bytes.size() == 528 &&
                std::equal(bytes.begin(), bytes.end(), fixture.payload.begin() + 256),
            "cross-file parent bytes changed");
    require(reader.read_range(1344, 0).empty(), "empty terminal range failed");
    rejects([&] { (void)reader.read_range(1344, 1); }, "out-of-range read accepted");
    rejects([&] { (void)reader.geometry(reader.find("unused")); },
            "unknown selected encoding accepted");
    rejects([&] { (void)reader.read_range(1280, 64); }, "required missing part accepted");

    Binder binder(reader);
    const auto full = binder.parameter("matrix", {2, 130});
    const auto row  = binder.parameter("row", {1, 130});
    require(full.binding.parts[0].object == row.binding.parts[0].object, "shared parent lost");
    rejects([&] { (void)binder.parameter("matrix", {1, 260}); },
            "whole-object shape was silently reshaped");
    const auto reshaped = binder.parameter("row", {130});
    require(reshaped.binding.elements == 130, "Part reshape changed logical elements");
    const auto context =
        binder.values(binder.use("row", "context").auxiliaries.at("input_divisor"));
    const auto query = binder.values(binder.use("row", "query").auxiliaries.at("input_divisor"));
    require(std::bit_cast<std::uint32_t>(query.scalar_f32()) == 0x40000000 &&
                std::bit_cast<std::uint32_t>(context.scalar_f32()) == 0x40400000,
            "Use values were mixed");
    require(binder.use("row", "query").activation_policy == ActivationPolicy::AllowA4 &&
                binder.use("row", "context").activation_policy == ActivationPolicy::AllowA8,
            "Use policy changed");
    (void)binder.resource("text", "tokenizer.json");
    auto plan = std::move(binder).finish();
    require(plan.device_objects.size() == 1 && plan.device_capacity(0) == 528 &&
                plan.host_objects.size() == 1,
            "selected parent deduplication or residency failed");
}

// The context store binds stored conversations to the artifact's id, so every copy of one artifact
// must report the same id however its file time differs: a download stamps the copy with when it
// finished, and machines sharing a bucket must still agree.
void artifact_id_ignores_file_time() {
    Fixture fixture;
    fixture.write(true);
    const auto written = artifact_id_hex(Reader(fixture.entry).artifact_id());
    require(written == "71" + std::string(30, '0'), "artifact id is not its 16 header bytes in hex");
    std::filesystem::last_write_time(fixture.entry, std::filesystem::last_write_time(fixture.entry) -
                                                        std::chrono::hours(24 * 365));
    require(artifact_id_hex(Reader(fixture.entry).artifact_id()) == written,
            "the file's modification time changed the artifact id");
}

void geometry_and_views() {
    const std::array<std::uint16_t, 12> direct_words{
        0, 0x8000, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x4110, 0x4120};
    const auto* direct_bytes = reinterpret_cast<const std::byte*>(direct_words.data());
    const WeightParent direct_parent{weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                                     std::array<std::uint64_t, 3>{2, 2, 3}),
                                     direct_bytes};
    const WeightView direct_view{{2, 3}, {{&direct_parent, 3, 6}, {&direct_parent, 6, 9}}};
    const auto direct = native_weight(direct_view);
    require(direct.n == 2 && direct.k == 3 && direct.padded_shape[1] == 3 &&
                direct.qdata == direct_bytes + 6 && direct.payload == direct_bytes &&
                direct.payload_bytes == sizeof(direct_words),
            "Direct reshape lost its logical shape, element offset or owning parent");
    Fixture fixture;
    WeightParent parent{weight_geometry(QType::Q5_G64_FP16, QuantLayout::RowSplit,
                                        std::array<std::uint64_t, 2>{2, 130}),
                        fixture.payload.data() + 256};
    const WeightView row{{1, 130}, {{&parent, 130, 260}}};
    const auto planes = weight_row_planes(row.parts.front());
    require(parent.geometry.bytes == 528 && planes.codes == parent.data + 128 &&
                planes.high == parent.data + 288 && planes.scales == parent.data + 520,
            "Q5 view was interpreted as a standalone payload");
    const auto weight = native_weight(row);
    rejects<std::invalid_argument>([&] { (void)native_weight(WeightView{{2, 65}, row.parts}); },
                                   "quantized view changed K without preserving encoding groups");
    require(weight.qdata == planes.codes && weight.qhigh == planes.high &&
                weight.scales == planes.scales,
            "native RowSplit view lost its planes");
    require(std::to_integer<int>(planes.codes[0]) == 0x52 &&
                std::to_integer<int>(planes.scales[1]) == 0x40,
            "row view selected the wrong represented values");

    std::vector<std::byte> fp8(16896);
    WeightParent fp8_parent{weight_geometry(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                                            std::array<std::uint64_t, 2>{256, 64}),
                            fp8.data()};
    WeightView fp8_rows{{128, 64}, {{&fp8_parent, 0, 128 * 64}}};
    require(weight_row_planes(fp8_rows.parts.front()).scales == fp8.data() + 16384,
            "FP8 view recomputed the parent scale base");
    rejects<std::invalid_argument>([&] { (void)native_weight(fp8_rows); },
                                   "complete-parent ABI accepted an FP8 submatrix");

    std::vector<std::byte> nvfp4(4612);
    WeightParent nv_parent{weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                           std::array<std::uint64_t, 2>{128, 64}),
                           nvfp4.data(), 2.0F};
    require(weight_scale_offset(nv_parent.geometry, 31, 0) == 4096 + 496 &&
                weight_scale_offset(nv_parent.geometry, 32, 0) == 4096 + 4,
            "NVFP4 parent swizzle origin was lost");
    const auto nv_rows = weight_row_planes({&nv_parent, 31 * 64, 33 * 64});
    require(nv_rows.swizzled_scales && nv_rows.row_begin == 31 &&
                nv_rows.scales == nvfp4.data() + 4096,
            "NVFP4 submatrix lost its parent coordinates");
    const WeightView complete{{128, 64}, {{&nv_parent, 0, 128 * 64}}};
    const auto query   = native_weight(complete, 3.0F);
    const auto context = native_weight(complete, 4.0F);
    require(query.weight_scale_divisor == 2 && query.input_scale_divisor == 3 &&
                context.input_scale_divisor == 4 && nv_parent.weight_scale_divisor == 2,
            "per-use native parameters changed the parent");
}

/// GGML block geometry, at the real shapes it must hold: the dense matrices, the 51.2 G-value
// n-gram table (whose element count and byte offsets overflow 32 bits) and the expert records.
void ggml_geometry() {
    constexpr std::array names = {"ggml_q8_0",   "ggml_q6_k",   "ggml_iq2_xxs", "ggml_iq4_nl",
                                  "ggml_iq3_s",  "ggml_iq2_s",  "ggml_iq4_xs",  "ggml_iq1_m",
                                  "ggml_q2_0",   "ggml_iq2_xs", "ggml_iq3_xxs", "ggml_q4_k",
                                  "ggml_q5_k",   "ggml_nvfp4"};
    for (const auto* name : names) {
        const auto format = parse_format(name);
        require(is_ggml_block(format) && !is_ggml_record(format) && format_name(format) == name,
                "GGML format name does not round-trip");
    }
    require(parse_layout("ggml_blocks_v1") == QuantLayout::GgmlBlocks &&
                layout_name(QuantLayout::GgmlBlocks) == "ggml_blocks_v1",
            "GGML layout name does not round-trip");
    rejects([] { (void)parse_layout("ggml_rows_page4k_v1"); },
            "the superseded paged layout is still accepted");

    // A GGML block matrix: 512 x 1280 rows of 2560 IQ2_S values.
    const auto bank = weight_geometry(QType::GGML_IQ2_S, QuantLayout::GgmlBlocks,
                                      std::array<std::uint64_t, 2>{512 * 1280, 2560});
    require(bank.bytes == 537395200 && bank.code_bytes_per_row == 820 &&
                ggml_row_offset(bank, 1280) == 1049600 && bank.alignment == 256 &&
                bank.group_size == 256 && bank.scale_bytes == 0,
            "GGML block geometry differs from 820 B rows");
    require(weight_geometry(QType::GGML_IQ2_S, QuantLayout::GgmlBlocks,
                            std::array<std::uint64_t, 3>{512, 1280, 2560})
                    .bytes == bank.bytes &&
                weight_geometry(QType::GGML_Q6_K, QuantLayout::GgmlBlocks,
                                std::array<std::uint64_t, 1>{256})
                        .bytes == 210,
            "GGML block geometry depends on how the leading axes are split");

    // The n-gram (PLE) table as one matrix: 320,001,536 rows of 160 IQ4_NL values.
    const std::array<std::uint64_t, 2> ple{320001536, 160};
    const auto flat = weight_geometry(QType::GGML_IQ4_NL, QuantLayout::GgmlBlocks, ple);
    require(flat.elements == 51200245760ULL && flat.bytes == 28800138240ULL &&
                ggml_row_offset(flat, 320001535) == 28800138150ULL,
            "PLE geometry overflowed");
    rejects<std::invalid_argument>([&] { (void)ggml_row_offset(flat, 320001536); },
                                   "a row past the table was addressed");

    // The native Weight ABI is int32 per axis: the whole table still fits, a 2^31-row matrix
    // is refused rather than truncated.
    std::array<std::byte, 90> row{};
    const WeightParent table{flat, row.data()};
    const auto native = native_weight(WeightView{{320001536, 160}, {{&table, 0, flat.elements}}});
    require(native.n == 320001536 && native.k == 160 && native.qdata == row.data() &&
                native.scales == nullptr && native.group == 32 &&
                native.qtype == QType::GGML_IQ4_NL && native.layout == QuantLayout::GgmlBlocks,
            "GGML native Weight lost its rows or block size");
    const WeightParent wide{weight_geometry(QType::GGML_Q8_0, QuantLayout::GgmlBlocks,
                                            std::array<std::uint64_t, 2>{1ULL << 31, 32}),
                            row.data()};
    rejects<std::invalid_argument>(
        [&] { (void)native_weight(WeightView{{1ULL << 31, 32}, {{&wide, 0, 1ULL << 36}}}); },
        "a row count beyond int32 reached the native Weight");
    rejects<std::invalid_argument>([&] { (void)weight_scale_offset(flat, 0, 0); },
                                   "a GGML parent reported a separate scale plane");

    // Expert records of one qwen4exp layer: [512 experts, hidden 2560, intermediate 640]. Every
    // part is a multiple of 256 B, so records are back to back (spec section 2.1 byte counts).
    struct RecordCase {
        const char* name;
        QType format;
        QType gate_up;
        QType down;
        std::uint64_t gate_bytes;
        std::uint64_t record_bytes;
    };
    // The IQ2_XS pack's three, the MTP drafter's bank (not one of the 48 text layers), then the
    // further pairs of the GSQ-RCO IQ3_XXS and IQ3_S packs (IQ4_NL down rows are 360 B).
    constexpr std::array records = {
        RecordCase{"ggml_rec_iq2_s_q2_0", QType::GGML_REC_IQ2_S_Q2_0, QType::GGML_IQ2_S,
                   QType::GGML_Q2_0, 524800, 1510400},
        RecordCase{"ggml_rec_iq2_xxs_q2_0", QType::GGML_REC_IQ2_XXS_Q2_0, QType::GGML_IQ2_XXS,
                   QType::GGML_Q2_0, 422400, 1305600},
        RecordCase{"ggml_rec_iq1_m_q2_0", QType::GGML_REC_IQ1_M_Q2_0, QType::GGML_IQ1_M,
                   QType::GGML_Q2_0, 358400, 1177600},
        RecordCase{"ggml_rec_q2_0_q2_0", QType::GGML_REC_Q2_0_Q2_0, QType::GGML_Q2_0,
                   QType::GGML_Q2_0, 460800, 1382400},
        RecordCase{"ggml_rec_iq2_xs_q2_0", QType::GGML_REC_IQ2_XS_Q2_0, QType::GGML_IQ2_XS,
                   QType::GGML_Q2_0, 473600, 1408000},
        RecordCase{"ggml_rec_iq2_xs_iq4_nl", QType::GGML_REC_IQ2_XS_IQ4_NL, QType::GGML_IQ2_XS,
                   QType::GGML_IQ4_NL, 473600, 1868800},
        RecordCase{"ggml_rec_iq2_xxs_iq4_nl", QType::GGML_REC_IQ2_XXS_IQ4_NL, QType::GGML_IQ2_XXS,
                   QType::GGML_IQ4_NL, 422400, 1766400},
        RecordCase{"ggml_rec_iq2_s_iq4_nl", QType::GGML_REC_IQ2_S_IQ4_NL, QType::GGML_IQ2_S,
                   QType::GGML_IQ4_NL, 524800, 1971200},
        RecordCase{"ggml_rec_iq3_xxs_q2_0", QType::GGML_REC_IQ3_XXS_Q2_0, QType::GGML_IQ3_XXS,
                   QType::GGML_Q2_0, 627200, 1715200},
        RecordCase{"ggml_rec_iq3_xxs_iq4_nl", QType::GGML_REC_IQ3_XXS_IQ4_NL, QType::GGML_IQ3_XXS,
                   QType::GGML_IQ4_NL, 627200, 2176000},
        RecordCase{"ggml_rec_iq3_s_q2_0", QType::GGML_REC_IQ3_S_Q2_0, QType::GGML_IQ3_S,
                   QType::GGML_Q2_0, 704000, 1868800},
        RecordCase{"ggml_rec_iq3_s_iq4_nl", QType::GGML_REC_IQ3_S_IQ4_NL, QType::GGML_IQ3_S,
                   QType::GGML_IQ4_NL, 704000, 2329600},
        RecordCase{"ggml_rec_iq4_xs_iq4_nl", QType::GGML_REC_IQ4_XS_IQ4_NL, QType::GGML_IQ4_XS,
                   QType::GGML_IQ4_NL, 870400, 2662400},
        // Inkling-2-Mini's NVFP4 experts: 36 B per 64 values in every part.
        RecordCase{"ggml_rec_nvfp4_nvfp4", QType::GGML_REC_NVFP4_NVFP4, QType::GGML_NVFP4,
                   QType::GGML_NVFP4, 921600, 2764800},
    };
    require(parse_layout("ggml_expert_record_v1") == QuantLayout::GgmlExpertRecord &&
                layout_name(QuantLayout::GgmlExpertRecord) == "ggml_expert_record_v1",
            "expert record layout name does not round-trip");
    const std::array<std::uint64_t, 3> layer{512, 2560, 640};
    std::uint64_t model_bytes = 0;
    for (const auto& item : records) {
        require(parse_format(item.name) == item.format && format_name(item.format) == item.name &&
                    is_ggml_record(item.format) && !is_ggml_block(item.format) &&
                    ggml_record_parts(item.format).gate_up == item.gate_up &&
                    ggml_record_parts(item.format).down == item.down,
                "expert record format does not round-trip");
        const auto g = weight_geometry(item.format, QuantLayout::GgmlExpertRecord, layer);
        require(g.record_up_offset == item.gate_bytes &&
                    g.record_down_offset == 2 * item.gate_bytes &&
                    g.record_bytes == item.record_bytes && g.record_stride == item.record_bytes &&
                    g.bytes == 512 * item.record_bytes && g.alignment == 256 &&
                    g.elements == 512ULL * 2560 * 640,
                (std::string(item.name) + ": record geometry differs from the GGUF").c_str());
        const auto down = ggml_record_part(g, 511, ExpertPart::Down);
        require(down.format == item.down && down.rows == 2560 && down.k == 640 &&
                    down.row_bytes == (item.down == QType::GGML_Q2_0 ? 180U : 360U) &&
                    down.offset == 511 * item.record_bytes + 2 * item.gate_bytes &&
                    down.offset + down.rows * down.row_bytes == g.bytes,
                "the last expert's down part is not the end of the bank");
        const auto up = ggml_record_part(g, 3, ExpertPart::Up);
        require(up.format == item.gate_up && up.rows == 640 && up.k == 2560 &&
                    up.row_bytes * 640 == item.gate_bytes &&
                    up.offset == 3 * item.record_bytes + item.gate_bytes,
                "the up part is not after the gate part");
        rejects<std::invalid_argument>([&] { (void)ggml_record_part(g, 512, ExpertPart::Gate); },
                                       "an expert past the bank was addressed");
        rejects<std::invalid_argument>([&] { (void)weight_scale_offset(g, 0, 0); },
                                       "an expert record reported a separate scale plane");
        const WeightParent parent{g, row.data()};
        rejects<std::invalid_argument>(
            [&] { (void)native_weight(WeightView{{512, 2560, 640}, {{&parent, 0, g.elements}}}); },
            "an expert bank reached the native Weight");
        model_bytes += (item.format == QType::GGML_REC_IQ2_S_Q2_0     ? 34
                        : item.format == QType::GGML_REC_IQ2_XXS_Q2_0 ? 11
                        : item.format == QType::GGML_REC_IQ1_M_Q2_0   ? 3
                                                                       : 0) *
                       g.bytes;
    }
    require(model_bytes == 35454976000ULL, "the 48 banks differ from the GGUF's expert bytes");
    // Parts that are not 256 B multiples are padded: 64 IQ2_XXS rows of 66 B are 4224 B.
    const auto padded = weight_geometry(QType::GGML_REC_IQ2_XXS_Q2_0, QuantLayout::GgmlExpertRecord,
                                        std::array<std::uint64_t, 3>{3, 256, 64});
    require(padded.record_up_offset == 4352 && padded.record_down_offset == 8704 &&
                padded.record_bytes == 8704 + 256 * 18 && padded.record_stride == 13312 &&
                padded.bytes == 3 * 13312,
            "record parts are not on 256-byte boundaries");

    const auto invalid = [](QType format, QuantLayout layout, std::vector<std::uint64_t> shape) {
        rejects<std::invalid_argument>([&] { (void)weight_geometry(format, layout, shape); },
                                       "invalid GGML geometry accepted");
    };
    invalid(QType::GGML_Q6_K, QuantLayout::GgmlBlocks, {4, 128}); // K % 256
    invalid(QType::GGML_Q8_0, QuantLayout::RowSplit, {2, 128});
    invalid(QType::GGML_Q8_0, QuantLayout::Contiguous, {2, 32});
    invalid(QType::BF16, QuantLayout::GgmlBlocks, {2, 32});
    invalid(QType::GGML_REC_IQ2_S_Q2_0, QuantLayout::GgmlBlocks, {2, 256, 64});
    invalid(QType::GGML_IQ2_S, QuantLayout::GgmlExpertRecord, {2, 256, 64});
    invalid(QType::GGML_REC_IQ2_S_Q2_0, QuantLayout::GgmlExpertRecord, {512, 2560});   // rank 3
    invalid(QType::GGML_REC_IQ2_S_Q2_0, QuantLayout::GgmlExpertRecord, {2, 640, 640});  // H % 256
    invalid(QType::GGML_REC_IQ1_M_Q2_0, QuantLayout::GgmlExpertRecord, {2, 2560, 96}); // I % 64
    invalid(QType::GGML_REC_IQ1_M_Q2_0, QuantLayout::RowSplit, {2, 2560});

    // The object record must carry the layout's size.
    TensorObject object{"bank", {2, 256, 64}, "ggml_rec_iq2_xxs_q2_0", "ggml_expert_record_v1",
                        512, 2 * 13312};
    require(describe_tensor(object).record_stride == 13312, "record object was not described");
    object.bytes = 2 * 13312 - 256;
    rejects([&] { (void)describe_tensor(object); }, "a bank without its last record's tail accepted");
}

// The V4.1-Flash IQ2_XXS build's eight expert record pairs at its real bank shape [384 experts,
// hidden 5120, intermediate 2304]. Down rows are K-quant blocks here (2304 = 9 x 256), so each part
// is rows x (K / 256) x block bytes (IQ1_M 56, IQ2_XXS 66, IQ2_XS 74); every part is a multiple of
// 256 B, so records are back to back.
void v41_flash_records() {
    const auto block = [](QType format) -> std::uint64_t {
        return format == QType::GGML_IQ1_M ? 56 : format == QType::GGML_IQ2_XXS ? 66 : 74;
    };
    struct Pair {
        const char* name;
        QType format;
        QType gate_up;
        QType down;
    };
    constexpr std::array pairs = {
        Pair{"ggml_rec_iq1_m_iq1_m", QType::GGML_REC_IQ1_M_IQ1_M, QType::GGML_IQ1_M, QType::GGML_IQ1_M},
        Pair{"ggml_rec_iq2_xxs_iq1_m", QType::GGML_REC_IQ2_XXS_IQ1_M, QType::GGML_IQ2_XXS, QType::GGML_IQ1_M},
        Pair{"ggml_rec_iq2_xxs_iq2_xxs", QType::GGML_REC_IQ2_XXS_IQ2_XXS, QType::GGML_IQ2_XXS, QType::GGML_IQ2_XXS},
        Pair{"ggml_rec_iq2_xs_iq1_m", QType::GGML_REC_IQ2_XS_IQ1_M, QType::GGML_IQ2_XS, QType::GGML_IQ1_M},
        Pair{"ggml_rec_iq2_xxs_iq2_xs", QType::GGML_REC_IQ2_XXS_IQ2_XS, QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS},
        Pair{"ggml_rec_iq1_m_iq2_xxs", QType::GGML_REC_IQ1_M_IQ2_XXS, QType::GGML_IQ1_M, QType::GGML_IQ2_XXS},
        Pair{"ggml_rec_iq2_xs_iq2_xxs", QType::GGML_REC_IQ2_XS_IQ2_XXS, QType::GGML_IQ2_XS, QType::GGML_IQ2_XXS},
        Pair{"ggml_rec_iq2_xs_iq2_xs", QType::GGML_REC_IQ2_XS_IQ2_XS, QType::GGML_IQ2_XS, QType::GGML_IQ2_XS},
    };
    const std::array<std::uint64_t, 3> layer{384, 5120, 2304};
    for (const auto& item : pairs) {
        require(parse_format(item.name) == item.format && format_name(item.format) == item.name &&
                    is_ggml_record(item.format) && !is_ggml_block(item.format) &&
                    ggml_record_parts(item.format).gate_up == item.gate_up &&
                    ggml_record_parts(item.format).down == item.down,
                (std::string(item.name) + ": format does not round-trip").c_str());
        const std::uint64_t gate_bytes = 2304 * (5120 / 256) * block(item.gate_up);
        const std::uint64_t down_row   = (2304 / 256) * block(item.down);
        const std::uint64_t record     = 2 * gate_bytes + 5120 * down_row;
        const auto g = weight_geometry(item.format, QuantLayout::GgmlExpertRecord, layer);
        require(g.record_up_offset == gate_bytes && g.record_down_offset == 2 * gate_bytes &&
                    g.record_bytes == record && g.record_stride == record && g.bytes == 384 * record &&
                    g.alignment == 256,
                (std::string(item.name) + ": record geometry differs from the GGUF").c_str());
        const auto down = ggml_record_part(g, 383, ExpertPart::Down);
        require(down.format == item.down && down.rows == 5120 && down.k == 2304 &&
                    down.row_bytes == down_row && down.offset + down.rows * down.row_bytes == g.bytes,
                (std::string(item.name) + ": the last expert's down part is not the end of the bank").c_str());
    }
    // The IQ2_XXS build's smallest expert (IQ1_M everywhere) is the 7.74 MB the plan quotes.
    require(weight_geometry(QType::GGML_REC_IQ1_M_IQ1_M, QuantLayout::GgmlExpertRecord, layer).record_bytes ==
                7'741'440,
            "the all-IQ1_M expert is not 7.74 MB");
    // A down type of 256-value blocks needs the intermediate size to be a multiple of 256.
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::GGML_REC_IQ2_XXS_IQ2_XXS, QuantLayout::GgmlExpertRecord,
                                  std::array<std::uint64_t, 3>{2, 5120, 640});
        },
        "a K-quant down over an intermediate size of 640 was accepted");
}

// Several threads read one InputFile at once, buffered and direct, at random offsets: every read returns
// exactly its own bytes. On Windows both handles are overlapped and each request waits on its own event;
// a request that woke on another's completion would return a wrong count or bytes not yet read.
void concurrent_reads() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer_concurrent_reads_" + std::to_string(std::random_device{}()) + ".bin");
    constexpr std::size_t kBytes = 16U << 20U;
    const auto byte_at           = [](std::uint64_t offset) {
        return static_cast<std::byte>((offset * 2654435761ULL) >> 24U);
    };
    {
        std::vector<std::byte> data(kBytes);
        for (std::size_t i = 0; i < kBytes; ++i) { data[i] = byte_at(i); }
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(kBytes));
        require(out.good(), "could not write the concurrent-read file");
    }
    std::atomic<int> failures{0};
    {
        const InputFile file(path);
        require(file.bytes() == kBytes, "concurrent-read file has the wrong size");
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < 8; ++t) {
            threads.emplace_back([&, t] {
                std::mt19937_64 random(t + 1);
                // Direct reads need an aligned buffer: over-allocate and align by hand.
                std::vector<std::byte> storage((1U << 20U) + kPayloadAlignment);
                auto* aligned = reinterpret_cast<std::byte*>(
                    (reinterpret_cast<std::uintptr_t>(storage.data()) + kPayloadAlignment - 1) &
                    ~std::uintptr_t{kPayloadAlignment - 1});
                for (int i = 0; i < 200 && failures.load() == 0; ++i) {
                    const bool direct = (i % 2) == 1;
                    std::size_t count = 0;
                    std::uint64_t offset = 0;
                    if (direct) {
                        const std::uint64_t blocks = kBytes / kPayloadAlignment;
                        count  = kPayloadAlignment * (1 + random() % 256);
                        offset = kPayloadAlignment * (random() % (blocks - count / kPayloadAlignment + 1));
                    } else {
                        count  = 1 + random() % (1U << 20U);
                        offset = random() % (kBytes - count + 1);
                    }
                    const std::span<std::byte> destination(aligned, count);
                    std::fill(destination.begin(), destination.end(), std::byte{0x5A});
                    try {
                        if (direct) {
                            if (file.read_direct(offset, destination) != count) { ++failures; }
                        } else {
                            file.read_exact(offset, destination);
                        }
                    } catch (const std::exception&) {
                        ++failures;
                        continue;
                    }
                    for (std::size_t k = 0; k < count; ++k) {
                        if (destination[k] != byte_at(offset + k)) {
                            ++failures;
                            break;
                        }
                    }
                }
            });
        }
        for (auto& thread : threads) { thread.join(); }
    }
    std::filesystem::remove(path);
    require(failures.load() == 0, "a concurrent read returned the wrong bytes or count");
}

void invalid_directories() {
    Fixture fixture;
    const auto bad = [&](auto mutate) {
        Json root = fixture.root;
        mutate(root);
        rejects([&] { (void)parse_directory(root, "model.ninfer"); }, "invalid directory accepted");
    };
    bad([](Json& root) { root["bindings"]["row"]["parts"][0]["range"] = {129, 261}; });
    bad([](Json& root) { root["uses"].push_back(root["uses"][0]); });
    bad([](Json& root) { root["objects"][1]["offset"] = 4; });
    bad([](Json& root) { root["objects"][2]["id"] = "q5"; });
    bad([](Json& root) { root["files"][1]["path"] = "../other"; });
    bad([](Json& root) { root["files"][1]["payload_bytes"] = 1.5; });
    bad([](Json& root) { root["components"]["text"]["resources"]["tokenizer.json"] = "q5"; });
    rejects([] { (void)parse_json("{\"a\":{\"x\":1,\"x\":2}}", "duplicate"); },
            "duplicate JSON key accepted");
    rejects([] { (void)parse_json("{\"x\":1,\"x\":2}", "duplicate"); },
            "top-level duplicate JSON key accepted");
    rejects([] { (void)parse_json("{\"a\":[{\"x\":1},{\"y\":1,\"y\":2}]}", "duplicate"); },
            "duplicate JSON key inside an array accepted");
    rejects([] { (void)parse_json("{\"a\":1", "truncated"); }, "truncated JSON accepted");
    rejects([] { (void)parse_json(std::string(65, '[') + std::string(65, ']'), "deep"); }, "deep JSON accepted");
    (void)parse_json(std::string(64, '[') + std::string(64, ']'), "deep");
    {
        // The same key in sibling or nested objects is not a duplicate, and the SAX handler must
        // build exactly the tree Json::parse does, for every value type.
        const std::string text =
            R"({"a":{"x":1},"b":{"x":[1,-2,3.5,"s",true,null,{"x":{}},[]]},"c":18446744073709551615})";
        if (parse_json(text, "same") != Json::parse(text)) {
            throw std::runtime_error("parse_json built a different tree than Json::parse");
        }
    }
    fixture.write();
    {
        std::fstream file(fixture.entry, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(7);
        file.put(2);
    }
    rejects([&] { Reader reader(fixture.entry); }, "v2 magic accepted");
    fixture.write();
    {
        std::fstream file(fixture.directory / "weights-second.bin",
                          std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(16);
        file.put(0);
    }
    Reader wrong_part(fixture.entry);
    rejects([&] { (void)wrong_part.read_object(wrong_part.find("q5")); },
            "foreign continuation accepted");
    fixture.write();
    Reader shortened(fixture.entry);
    std::filesystem::resize_file(fixture.entry, std::filesystem::file_size(fixture.entry) - 1);
    rejects([&] { (void)shortened.read_range(499, 1); }, "premature EOF accepted");
}

} // namespace

#ifndef _WIN32
// Direct reads open the path a second time: a file put there since is refused, not read.
void a_replaced_file_is_refused() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer_replaced_file_" + std::to_string(std::random_device{}()) + ".bin");
    const auto write = [](const std::filesystem::path& target) {
        std::ofstream out(target, std::ios::binary);
        out << std::string(kPayloadAlignment, 'x');
        require(out.good(), "could not write the replaced-file fixture");
    };
    write(path);
    alignas(kPayloadAlignment) static std::byte buffer[kPayloadAlignment];
    {
        const InputFile same(path);
        require(same.read_direct(0, buffer) == kPayloadAlignment, "the same file is read directly");
        const InputFile file(path);
        const std::filesystem::path other = path.string() + ".new";
        write(other);
        std::filesystem::rename(other, path);
        std::string refusal;
        try {
            (void)file.read_direct(0, buffer);
        } catch (const ArtifactError& error) { refusal = error.what(); }
        require(refusal.find("was replaced") != std::string::npos, "a replaced file was read");
    }
    std::filesystem::remove(path);
}
#endif

int main(int argc, char** argv) {
    try {
        file_set_and_bindings();
        artifact_id_ignores_file_time();
        geometry_and_views();
        ggml_geometry();
        v41_flash_records();
        invalid_directories();
        concurrent_reads();
#ifndef _WIN32
        a_replaced_file_is_refused();
#endif
        // Optional production-writer fixture or explicitly selected real artifact.
        if (argc == 2) {
            Reader reader(argv[1]);
            std::uint64_t bytes = 0;
            for (std::size_t i = 0; i < reader.directory().objects.size(); ++i) {
                reader.validate_object({i});
                bytes =
                    checked_add(bytes, object_bytes(reader.directory().objects[i]), "object bytes");
            }
            std::cout << "v3 objects=" << reader.directory().objects.size() << " bytes=" << bytes
                      << '\n';
        }
        std::cout << "artifact reader and binding checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
