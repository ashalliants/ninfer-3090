// The `mxfp4` format and its `mxfp4_up_down_record_v1` expert banks on the C++ side: names, the
// record geometry at NemoChonk-Nano-95B-A7B's shape, part addressing, refusals, and the exact host
// decoder (tests/ops/mxfp4_decode.h) against the committed fixture.
//
// tests/fixtures/mxfp4/bank_2x64x32.bin is a complete [2, 64, 32] bank whose code parts hold every
// byte value and whose scale parts hold every admitted E8M0 word; bank_2x64x32.f32 holds its values
// by the scalar rule of tensor-formats.md Section 3.7 (tools/artifact/gen_mxfp4_fixture.py), which
// tests/artifact/test_mxfp4.py also checks the Python codec against. Equality is bit for bit.

#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "artifact/schema.h"
#include "core/weight_view.h"
#include "ops/mxfp4_decode.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;
namespace mx = ninfer::test::mxfp4;

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "cannot open the MXFP4 fixture");
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    std::vector<std::byte> out(bytes.size());
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

void names() {
    require(parse_format("mxfp4") == QType::MXFP4 && format_name(QType::MXFP4) == "mxfp4",
            "mxfp4 name does not round-trip");
    require(parse_layout("mxfp4_up_down_record_v1") == QuantLayout::Mxfp4UpDownRecord &&
                layout_name(QuantLayout::Mxfp4UpDownRecord) == "mxfp4_up_down_record_v1",
            "MXFP4 record layout name does not round-trip");
    require(!is_ggml_block(QType::MXFP4) && !is_ggml_record(QType::MXFP4),
            "mxfp4 was taken for a GGML format");
}

// NemoChonk: [512 experts, latent 768, intermediate 4096]. Every part is a multiple of 256 B, so
// the records carry no padding (storage-layouts.md Section 8).
void nemochonk_geometry() {
    const std::array<std::uint64_t, 3> layer{512, 768, 4096};
    const auto g = weight_geometry(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, layer);
    require(g.record_up_offset == 0 && g.record_up_scale_offset == 1572864 &&
                g.record_down_offset == 1671168 && g.record_down_scale_offset == 3244032 &&
                g.record_bytes == 3342336 && g.record_stride == 3342336 &&
                g.bytes == 512ULL * 3342336 && g.alignment == 256 && g.group_size == 32 &&
                g.elements == 512ULL * 768 * 4096,
            "NemoChonk MXFP4 record geometry differs");
    const auto up = mxfp4_record_part(g, 3, ExpertPart::Up);
    require(up.rows == 4096 && up.k == 768 && up.code_row_bytes == 384 && up.scale_row_bytes == 24 &&
                up.code_offset == 3 * 3342336ULL && up.scale_offset == 3 * 3342336ULL + 1572864,
            "the up part is not the checkpoint's w1 [4096, 384] + [4096, 24]");
    const auto down = mxfp4_record_part(g, 511, ExpertPart::Down);
    require(down.rows == 768 && down.k == 4096 && down.code_row_bytes == 2048 &&
                down.scale_row_bytes == 128 && down.code_offset == 511 * 3342336ULL + 1671168 &&
                down.scale_offset + down.rows * down.scale_row_bytes == g.bytes,
            "the last expert's down scales are not the end of the bank");
    rejects<std::invalid_argument>([&] { (void)mxfp4_record_part(g, 0, ExpertPart::Gate); },
                                   "a gate part was addressed in a gateless bank");
    rejects<std::invalid_argument>([&] { (void)mxfp4_record_part(g, 512, ExpertPart::Up); },
                                   "an expert past the bank was addressed");
    rejects<std::invalid_argument>([&] { (void)weight_scale_offset(g, 0, 0); },
                                   "an MXFP4 bank reported a matrix scale plane");
    std::array<std::byte, 16> byte{};
    const WeightParent parent{g, byte.data()};
    rejects<std::invalid_argument>(
        [&] { (void)native_weight(WeightView{{512, 768, 4096}, {{&parent, 0, g.elements}}}); },
        "an MXFP4 bank reached the native Weight");

    // The artifact's encoded size and alignment are checked against this geometry.
    TensorObject object{"experts", {512, 768, 4096}, "mxfp4", "mxfp4_up_down_record_v1", 4096,
                        512ULL * 3342336};
    require(describe_tensor(object).bytes == object.bytes, "describe_tensor lost the MXFP4 bank");
    object.bytes -= 256;
    rejects([&] { (void)describe_tensor(object); }, "a short MXFP4 bank was accepted");
    object.bytes += 256;
    object.offset = 4096 + 128;
    rejects([&] { (void)describe_tensor(object); }, "a misaligned MXFP4 bank was accepted");
    object.offset = 0;
    object.layout = "ggml_expert_record_v1";
    rejects([&] { (void)describe_tensor(object); }, "mxfp4 was accepted in a GGML record layout");
}

void invalid_geometry() {
    const auto invalid = [](QType format, QuantLayout layout, std::vector<std::uint64_t> shape) {
        rejects<std::invalid_argument>([&] { (void)weight_geometry(format, layout, shape); },
                                       "invalid MXFP4 geometry accepted");
    };
    invalid(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, {512, 768});          // rank 3
    invalid(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, {2, 760, 4096});      // H % 32
    invalid(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, {2, 768, 4080});      // I % 32
    invalid(QType::MXFP4, QuantLayout::Contiguous, {2, 64});
    invalid(QType::MXFP4, QuantLayout::BlockScaleK16M128x4, {128, 64});
    invalid(QType::MXFP4, QuantLayout::RowSplit, {2, 128});
    invalid(QType::MXFP4, QuantLayout::GgmlExpertRecord, {2, 256, 64});
    invalid(QType::NVFP4, QuantLayout::Mxfp4UpDownRecord, {2, 64, 64});
    invalid(QType::GGML_REC_NVFP4_NVFP4, QuantLayout::Mxfp4UpDownRecord, {2, 64, 64});
}

void scalar_decoder() {
    constexpr std::array<float, 8> magnitudes = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int s = 0; s <= kMxfp4MaxScaleWord; ++s) {
        const double scale = std::ldexp(1.0, s - 127);
        require(static_cast<double>(mx::e8m0(static_cast<std::uint8_t>(s))) == scale,
                "E8M0 is not 2^(s - 127)");
        for (int code = 0; code < 16; ++code) {
            const double want = (code & 8 ? -1.0 : 1.0) * magnitudes[code & 7] * scale;
            const float got   = mx::e2m1(static_cast<std::uint8_t>(code)) *
                              mx::e8m0(static_cast<std::uint8_t>(s));
            require(std::isfinite(got) && static_cast<double>(got) == want &&
                        std::signbit(got) == static_cast<bool>(code & 8),
                    "an MXFP4 product is not the exact value");
        }
    }
    for (const int bad : {253, 254, 255}) {
        rejects<std::invalid_argument>([&] { (void)mx::e8m0(static_cast<std::uint8_t>(bad)); },
                                       "an unrepresentable MXFP4 scale was decoded");
    }
}

void fixture_decode() {
    const std::filesystem::path dir = std::filesystem::path(NINFER_SOURCE_DIR) / "tests/fixtures/mxfp4";
    const auto payload  = read_file(dir / "bank_2x64x32.bin");
    const auto expected = read_file(dir / "bank_2x64x32.f32");
    const std::array<std::uint64_t, 3> shape{2, 64, 32};
    const auto g = weight_geometry(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, shape);
    require(g.record_up_scale_offset == 1024 && g.record_down_offset == 1280 &&
                g.record_down_scale_offset == 2304 && g.record_bytes == 2368 &&
                g.record_stride == 2560 && g.bytes == payload.size(),
            "fixture geometry differs from the Python layout");
    // Two matrices per expert: the logical shape [E, H, I] counts one of them.
    require(expected.size() == 4 * 2 * g.elements, "fixture value count differs");
    std::size_t index = 0, negative_zero = 0, subnormal = 0;
    for (std::uint64_t expert = 0; expert < 2; ++expert) {
        for (const auto part : {ExpertPart::Up, ExpertPart::Down}) {
            for (const float value : mx::decode_record_part(g, payload, expert, part)) {
                std::uint32_t want = 0;
                std::memcpy(&want, expected.data() + 4 * index++, 4);
                require(std::bit_cast<std::uint32_t>(value) == want,
                        "C++ MXFP4 decode differs from the fixture");
                negative_zero += want == 0x80000000U;
                subnormal += std::fpclassify(value) == FP_SUBNORMAL;
            }
        }
    }
    require(index == 2 * g.elements && negative_zero > 0 && subnormal > 0,
            "the fixture no longer reaches signed zeros and subnormal values");

    auto broken = payload;
    broken[1024 + 64] = std::byte{1}; // the gap after expert 0's up scales
    rejects<std::invalid_argument>(
        [&] { (void)mx::decode_record_part(g, broken, 0, ExpertPart::Up); },
        "a nonzero MXFP4 record gap was accepted");
    broken = payload;
    broken[2560 + 2304] = std::byte{253}; // expert 1's first down scale
    rejects<std::invalid_argument>(
        [&] { (void)mx::decode_record_part(g, broken, 1, ExpertPart::Down); },
        "an MXFP4 scale above 252 was decoded");
    std::cout << "mxfp4: " << index << " fixture values bit-exact\n";
}

} // namespace

int main() {
    try {
        names();
        nemochonk_geometry();
        invalid_geometry();
        scalar_decoder();
        fixture_decode();
        std::cout << "MXFP4 format and record layout checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
