#include "ops/linear/common/draft_a8.h"
#include "core/weight.h"
#include "ninfer/ops/linear_topk.h"

#include "core/device.h"
#include "ops/ggml_linear_emulation.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr std::int32_t kHidden    = 5120;
constexpr std::int32_t kFullRows  = 248320;
constexpr std::int32_t kValidRows = 248077;
constexpr std::int32_t kShortRows = 131072;
constexpr std::int32_t kTopK      = 16;
constexpr int kMaxColumns         = 257;
// Muse Glimmer's GGML Q4_K full head: [202048,6656], every row a candidate unless valid_rows is
// smaller. A Q4_K super-block holds 256 values in 144 bytes.
constexpr std::int32_t kGgmlHidden    = 6656;
constexpr std::int32_t kGgmlRows      = 202048;
constexpr std::size_t kQ4KBlockBytes  = 144;
constexpr std::size_t kQ4KRowBytes    = kGgmlHidden / 256 * kQ4KBlockBytes;
// Factors index the base-score table; 0 is an all-zero row, 32 and 64 the decoy rows.
constexpr int kGgmlFactorSlots        = 65;

constexpr ReductionCriterion kA16ScoreCriterion{
    /*relative_l2=*/1.0 / 256.0,
    /*gross_absolute=*/1.0 / 256.0,
    /*gross_relative_to_max_reference=*/2.0 / 256.0,
};

struct FixtureWeight {
    DeviceBuffer payload;
    Weight weight;
    std::uint64_t scale_offset = 0;
};

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

std::int32_t rowsplit_group(QType qtype) {
    return qtype == QType::Q8_G32_FP16 ? 32 : qtype == QType::T2_G128_FP16 ? 128 : 64;
}

std::size_t rowsplit_code_row_bytes(QType qtype) {
    return qtype == QType::Q8_G32_FP16    ? static_cast<std::size_t>(kHidden)
           : qtype == QType::T2_G128_FP16 ? static_cast<std::size_t>(kHidden) / 4
                                          : static_cast<std::size_t>(kHidden) / 2;
}

FixtureWeight make_rowsplit(QType qtype, std::int32_t rows) {
    const std::int32_t group         = rowsplit_group(qtype);
    const std::uint64_t groups       = static_cast<std::uint64_t>(rows) * (kHidden / group);
    const std::uint64_t code_bytes =
        static_cast<std::uint64_t>(rows) * rowsplit_code_row_bytes(qtype);
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t scale_bytes  = groups * sizeof(std::uint16_t);
    FixtureWeight result{
        DeviceBuffer(static_cast<std::size_t>(scale_offset + scale_bytes)), {}, scale_offset};
    result.payload.fill(0);
    result.weight.payload          = result.payload.p;
    result.weight.payload_bytes    = result.payload.bytes;
    result.weight.high_plane_bytes = 0;
    result.weight.qtype            = qtype;
    result.weight.group_size       = group;
    result.weight.shape[0]         = rows;
    result.weight.shape[1]         = kHidden;
    result.weight.padded_shape[0]  = rows;
    result.weight.padded_shape[1]  = kHidden;
    result.weight.ndim             = 2;
    result.weight.qdata            = result.payload.p;
    result.weight.qhigh            = nullptr;
    result.weight.scales           = static_cast<std::uint8_t*>(result.payload.p) + scale_offset;
    result.weight.n                = rows;
    result.weight.k                = kHidden;
    result.weight.group            = group;
    result.weight.layout           = QuantLayout::RowSplit;
    result.weight.scale_dtype      = DType::FP16;
    return result;
}

FixtureWeight make_fp8() {
    const std::uint64_t code_bytes   = static_cast<std::uint64_t>(kFullRows) * kHidden;
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t scale_bytes  = static_cast<std::uint64_t>(kFullRows) * 2;
    FixtureWeight result{
        DeviceBuffer(static_cast<std::size_t>(scale_offset + scale_bytes)), {}, scale_offset};
    result.payload.fill(0);
    result.weight.payload          = result.payload.p;
    result.weight.payload_bytes    = result.payload.bytes;
    result.weight.high_plane_bytes = 0;
    result.weight.qtype            = QType::FP8_E4M3FN_ROW_BF16;
    result.weight.group_size       = kHidden;
    result.weight.shape[0]         = kFullRows;
    result.weight.shape[1]         = kHidden;
    result.weight.padded_shape[0]  = kFullRows;
    result.weight.padded_shape[1]  = kHidden;
    result.weight.ndim             = 2;
    result.weight.qdata            = result.payload.p;
    result.weight.qhigh            = nullptr;
    result.weight.scales           = static_cast<std::uint8_t*>(result.payload.p) + scale_offset;
    result.weight.n                = kFullRows;
    result.weight.k                = kHidden;
    result.weight.group            = kHidden;
    result.weight.layout           = QuantLayout::RowScale;
    result.weight.scale_dtype      = DType::BF16;
    result.weight.scale_ne[0]      = kFullRows;
    result.weight.scale_nb[0]      = 2;
    result.weight.scale_nb[1]      = static_cast<std::int64_t>(kFullRows) * 2;
    result.weight.scale_nb[2]      = result.weight.scale_nb[1];
    result.weight.scale_nb[3]      = result.weight.scale_nb[1];
    return result;
}

const std::array<std::int32_t, 17> kFullWinnerRows{
    3,     127,   511,   512,   1023,   4095,   8191,   15872,  16383,
    16384, 16895, 32767, 65535, 131071, 196607, 247808, 248076,
};

const std::array<std::int32_t, 17> kShortWinnerRows{
    3,     127,   511,   512,   1023,  4095,  8191,   15872,  16383,
    16384, 16895, 32767, 32768, 65535, 65536, 130560, 131071,
};

float factor_for(std::size_t index) { return index >= 15 ? 17.0F : static_cast<float>(index + 1); }

float group_base_scale(std::int32_t group) {
    return 0.0137F + static_cast<float>(group % 7) * 0.0071F;
}

std::int32_t rowsplit_code(QType qtype, std::int32_t k) {
    if (qtype == QType::T2_G128_FP16) {
        const int value = k % 3 == 0 ? 0 : 1;
        return k % 5 == 0 ? -value : value;
    }
    const int value = 1 + k % (qtype == QType::Q8_G32_FP16 ? 113 : 7);
    return k % 5 == 0 ? -value : value;
}

std::uint8_t fp8_code(std::int32_t k) {
    constexpr std::uint8_t codes[]{0x30, 0x32, 0x34, 0x38}; // 0.5, 0.625, 0.75, 1.0
    return codes[k & 3] | (k % 5 == 0 ? 0x80 : 0);
}

void patch_rowsplit_row(FixtureWeight& fixture, QType qtype, std::int32_t row, float factor) {
    const std::size_t code_row_bytes = rowsplit_code_row_bytes(qtype);
    std::vector<std::uint8_t> codes(code_row_bytes);
    if (qtype == QType::Q8_G32_FP16) {
        for (std::int32_t k = 0; k < kHidden; ++k) {
            codes[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(rowsplit_code(qtype, k));
        }
    } else if (qtype == QType::T2_G128_FP16) {
        // Two's-complement fields: 0 -> 00, +1 -> 01, -1 -> 11.
        for (std::int32_t k = 0; k < kHidden; ++k) {
            const std::int32_t code  = rowsplit_code(qtype, k);
            const std::uint8_t field = code == 0 ? 0 : (code > 0 ? 1 : 3);
            codes[static_cast<std::size_t>(k / 4)] |=
                static_cast<std::uint8_t>(field << (2 * (k % 4)));
        }
    } else {
        for (std::int32_t pair = 0; pair < kHidden / 2; ++pair) {
            const std::uint8_t low  = static_cast<std::uint8_t>(rowsplit_code(qtype, pair * 2));
            const std::uint8_t high = static_cast<std::uint8_t>(rowsplit_code(qtype, pair * 2 + 1));
            codes[static_cast<std::size_t>(pair)] =
                static_cast<std::uint8_t>((low & 15) | (high << 4));
        }
    }
    fixture.payload.copy_from_host(codes.data(), codes.size(),
                                   static_cast<std::size_t>(row) * code_row_bytes);
    const std::int32_t groups = kHidden / rowsplit_group(qtype);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(groups));
    for (std::int32_t group = 0; group < groups; ++group) {
        scales[static_cast<std::size_t>(group)] =
            quantized_weight::detail::f32_to_f16(factor * group_base_scale(group));
    }
    fixture.payload.copy_from_host(scales.data(), scales.size() * sizeof(std::uint16_t),
                                   static_cast<std::size_t>(fixture.scale_offset) +
                                       static_cast<std::size_t>(row) * groups *
                                           sizeof(std::uint16_t));
}

void patch_fp8_row(FixtureWeight& fixture, std::int32_t row, float factor) {
    std::vector<std::uint8_t> codes(kHidden);
    for (std::int32_t k = 0; k < kHidden; ++k) { codes[static_cast<std::size_t>(k)] = fp8_code(k); }
    fixture.payload.copy_from_host(codes.data(), codes.size(),
                                   static_cast<std::size_t>(row) * kHidden);
    const std::uint16_t scale = f32_to_bf16(factor);
    fixture.payload.copy_from_host(&scale, sizeof(scale),
                                   static_cast<std::size_t>(fixture.scale_offset) +
                                       static_cast<std::size_t>(row) * sizeof(scale));
}

std::vector<std::uint16_t> make_hidden(std::int32_t rows = kHidden) {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * kMaxColumns);
    for (std::int32_t column = 0; column < kMaxColumns; ++column) {
        for (std::int32_t k = 0; k < rows; ++k) {
            const float source = 0.25F + static_cast<float>(k & 7) * 0.125F +
                                 static_cast<float>(column % 17) * 0.0625F;
            const std::uint16_t bits                            = f32_to_bf16(source);
            hidden[static_cast<std::size_t>(column) * rows + k] = bits;
        }
    }
    return hidden;
}

// Decode the actual represented signed code and stored scale, without staging BF16 casts.
std::vector<double> base_scores(QType qtype, const std::vector<std::uint16_t>& hidden) {
    std::vector<double> scores(18 * kMaxColumns);
    for (int factor = 1; factor <= 17; ++factor)
        for (int column = 0; column < kMaxColumns; ++column) {
            double sum = 0;
            for (int k = 0; k < kHidden; ++k) {
                double weight;
                if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
                    weight =
                        quantized_weight::detail::decode_e4m3fn(fp8_code(k)) *
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(factor))));
                } else {
                    const int group = k / rowsplit_group(qtype);
                    const auto scale =
                        quantized_weight::detail::f32_to_f16(factor * group_base_scale(group));
                    weight = static_cast<double>(rowsplit_code(qtype, k)) *
                             quantized_weight::detail::f16_to_f32(scale);
                }
                sum += weight * bf16_to_f32(hidden[static_cast<std::size_t>(column) * kHidden + k]);
            }
            scores[factor * kMaxColumns + column] = sum;
        }
    return scores;
}

template <std::size_t N>
std::vector<std::pair<float, std::int32_t>>
expected_order(const std::array<std::int32_t, N>& rows, const std::vector<std::int32_t>* id_map) {
    std::vector<std::pair<float, std::int32_t>> candidates;
    candidates.reserve(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        const std::int32_t id = id_map == nullptr ? rows[index] : (*id_map)[rows[index]];
        candidates.emplace_back(factor_for(index), id);
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    });
    candidates.resize(kTopK);
    return candidates;
}

int verify_invocation(const char* profile, std::int32_t columns, const Tensor& ids_tensor,
                      const Tensor& scores_tensor, const std::vector<double>& base_score,
                      const std::vector<std::pair<float, std::int32_t>>& expected) {
    const std::size_t count = static_cast<std::size_t>(kTopK) * columns;
    const auto ids          = from_device<std::int32_t>(ids_tensor.data, count);
    const auto scores       = from_device<float>(scores_tensor.data, count);
    std::vector<double> actual_scores(count);
    std::vector<double> reference_scores(count);
    int failures = 0;
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t rank = 0; rank < kTopK; ++rank) {
            const std::size_t offset       = static_cast<std::size_t>(column) * kTopK + rank;
            const std::int32_t expected_id = expected[rank].second;
            const double expected_score =
                base_score[static_cast<int>(expected[rank].first) * kMaxColumns + column];
            if (ids[offset] != expected_id) {
                std::cerr << profile << " U=" << columns << " column=" << column << " rank=" << rank
                          << " id got=" << ids[offset] << " expected=" << expected_id << '\n';
                ++failures;
            }
            actual_scores[offset]    = static_cast<double>(scores[offset]);
            reference_scores[offset] = expected_score;
        }
    }
    failures += verify_reduction(std::string(profile) + " U=" + std::to_string(columns) + " scores",
                                 actual_scores, reference_scores,
                                 with_stream_a8_allowance(kA16ScoreCriterion));
    return failures;
}

template <class Launch>
void replay_graph_twice(Launch&& launch, cudaStream_t stream) {
    cudaGraph_t graph         = nullptr;
    cudaGraphExec_t execution = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
               "linear_topk begin capture");
    launch(stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "linear_topk end capture");
    cuda_check(cudaGraphInstantiate(&execution, graph, 0), "linear_topk instantiate graph");
    cuda_check(cudaGraphLaunch(execution, stream), "linear_topk first graph replay");
    cuda_check(cudaGraphLaunch(execution, stream), "linear_topk second graph replay");
    cuda_synchronize(stream);
    cuda_check(cudaGraphExecDestroy(execution), "linear_topk destroy graph execution");
    cuda_check(cudaGraphDestroy(graph), "linear_topk destroy graph");
}

std::vector<int> test_columns() {
    std::vector<int> result;
    for (int n = 1; n <= 120; ++n) result.push_back(n);
    for (int n : {121, 127, 128, 129, 257}) result.push_back(n);
    return result;
}

int verify_zero_ties(const FixtureWeight& fixture, const Tensor* id_map,
                     const std::vector<std::int32_t>* host_map) {
    constexpr int columns = 3;
    DeviceBuffer hidden(static_cast<std::size_t>(kHidden) * columns * 2);
    hidden.fill(0);
    GuardedDeviceBuffer ids(kTopK * columns * 4), scores(kTopK * columns * 4);
    Tensor x(hidden.p, DType::BF16, {kHidden, columns});
    Tensor out_ids(ids.data(), DType::I32, {kTopK, columns});
    Tensor out_scores(scores.data(), DType::FP32, {kTopK, columns});
    WorkspaceArena workspace(ops::linear_topk_workspace_capacity_bytes(
        fixture.weight.qtype, fixture.weight.n, kHidden, columns, columns));
    if (id_map)
        ops::linear_topk(x, fixture.weight, *id_map, out_ids, out_scores, workspace, nullptr);
    else
        ops::linear_topk(x, fixture.weight, kValidRows, out_ids, out_scores, workspace, nullptr);
    cuda_synchronize();
    std::vector<int> expected;
    if (host_map) {
        expected = *host_map;
        std::sort(expected.begin(), expected.end());
        expected.resize(kTopK);
    } else
        for (int rank = 0; rank < kTopK; ++rank) expected.push_back(rank);
    const auto got_ids    = from_device<int>(ids.data(), kTopK * columns);
    const auto got_scores = from_device<float>(scores.data(), kTopK * columns);
    int failures          = 0;
    for (int i = 0; i < kTopK * columns; ++i)
        if (got_ids[i] != expected[i % kTopK] || got_scores[i] != 0) ++failures;
    if (failures) std::cerr << "linear_topk full-vocabulary zero tie failure\n";
    return failures + ids.verify_guards("zero-tie ids") + scores.verify_guards("zero-tie scores");
}

int run_full(QType qtype, const char* profile, const DeviceBuffer& hidden,
             const std::vector<double>& base_score) {
    const bool fp8        = qtype == QType::FP8_E4M3FN_ROW_BF16;
    FixtureWeight fixture = fp8 ? make_fp8() : make_rowsplit(qtype, kFullRows);
    for (std::size_t index = 0; index < kFullWinnerRows.size(); ++index) {
        if (fp8) {
            patch_fp8_row(fixture, kFullWinnerRows[index], factor_for(index));
        } else {
            patch_rowsplit_row(fixture, qtype, kFullWinnerRows[index], factor_for(index));
        }
    }
    if (fp8) {
        patch_fp8_row(fixture, kFullRows - 1, 64.0F);
    } else {
        patch_rowsplit_row(fixture, qtype, kFullRows - 1, 64.0F);
    }

    const auto expected = expected_order(kFullWinnerRows, nullptr);
    const std::size_t capacity =
        ops::linear_topk_workspace_capacity_bytes(qtype, kFullRows, kHidden, 1, kMaxColumns);
    GuardedDeviceBuffer graph_scratch(capacity);
    WorkspaceArena workspace(DeviceSpan{graph_scratch.data(), graph_scratch.bytes()});
    DeviceBuffer ids(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(std::int32_t));
    DeviceBuffer scores(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(float));
    int failures = 0;
    for (int columns : test_columns()) {
        GuardedDeviceBuffer x(static_cast<std::size_t>(kHidden) * columns * 2);
        GuardedDeviceBuffer out_ids(static_cast<std::size_t>(kTopK) * columns * 4);
        GuardedDeviceBuffer out_scores(static_cast<std::size_t>(kTopK) * columns * 4);
        cuda_check(cudaMemcpy(x.data(), hidden.p, x.bytes(), cudaMemcpyDeviceToDevice),
                   "copy input fixture");
        const auto before = from_device<std::uint16_t>(x.data(), x.bytes() / 2);
        const auto exact  = ops::linear_topk_workspace_capacity_bytes(
            fixture.weight.qtype, fixture.weight.n, kHidden, columns, columns);
        GuardedDeviceBuffer scratch(exact);
        WorkspaceArena point_workspace(DeviceSpan{scratch.data(), exact});
        Tensor hidden_tensor(x.data(), DType::BF16, {kHidden, columns});
        Tensor ids_tensor(out_ids.data(), DType::I32, {kTopK, columns});
        Tensor scores_tensor(out_scores.data(), DType::FP32, {kTopK, columns});
        out_ids.fill(0xcd);
        out_scores.fill(0xff);
        ops::linear_topk(hidden_tensor, fixture.weight, kValidRows, ids_tensor, scores_tensor,
                         point_workspace, nullptr);
        cuda_synchronize();
        failures +=
            verify_invocation(profile, columns, ids_tensor, scores_tensor, base_score, expected);
        failures += out_ids.verify_guards("ids tail");
        failures += out_scores.verify_guards("scores tail");
        failures += scratch.verify_guards("workspace tail");
        failures += x.verify_guards("hidden guards");
        if (from_device<std::uint16_t>(x.data(), x.bytes() / 2) != before) {
            std::cerr << "linear_topk modified hidden\n";
            ++failures;
        }
        if (point_workspace.used() != 0 || point_workspace.peak_used() > exact) {
            std::cerr << "linear_topk workspace scope/peak failure\n";
            ++failures;
        }
    }

    for (int graph_columns : {1,  8,  9,  16, 17, 24, 25, 32,  33,  48,  49, 64,
                              65, 80, 81, 88, 89, 96, 97, 112, 113, 120, 129}) {
        Tensor graph_hidden(hidden.p, DType::BF16, {kHidden, graph_columns});
        Tensor graph_ids(ids.p, DType::I32, {kTopK, graph_columns});
        Tensor graph_scores(scores.p, DType::FP32, {kTopK, graph_columns});
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "linear_topk create graph stream");
        replay_graph_twice(
            [&](cudaStream_t captured_stream) {
                ops::linear_topk(graph_hidden, fixture.weight, kValidRows, graph_ids, graph_scores,
                                 workspace, captured_stream);
            },
            stream);
        cuda_check(cudaStreamDestroy(stream), "linear_topk destroy graph stream");
        failures += verify_invocation(profile, graph_columns, graph_ids, graph_scores, base_score,
                                      expected);
    }
    failures += graph_scratch.verify_guards("graph workspace tail");
    failures += verify_zero_ties(fixture, nullptr, nullptr);
    return failures;
}

// An indexed head: the Q4 proposal head, or a T2 shortlist of the same row count.
int run_indexed(QType qtype, const char* profile, const DeviceBuffer& hidden,
                const std::vector<double>& base_score) {
    FixtureWeight fixture = make_rowsplit(qtype, kShortRows);
    for (std::size_t index = 0; index < kShortWinnerRows.size(); ++index) {
        patch_rowsplit_row(fixture, qtype, kShortWinnerRows[index], factor_for(index));
    }
    std::vector<std::int32_t> host_map(kShortRows);
    for (std::int32_t row = 0; row < kShortRows; ++row) { host_map[row] = kValidRows - 1 - row; }
    DeviceBuffer map(host_map.size() * sizeof(std::int32_t));
    map.copy_from_host(host_map.data(), map.bytes);
    const auto expected = expected_order(kShortWinnerRows, &host_map);

    const std::size_t capacity =
        ops::linear_topk_workspace_capacity_bytes(qtype, kShortRows, kHidden, 1, kMaxColumns);
    GuardedDeviceBuffer graph_scratch(capacity);
    WorkspaceArena workspace(DeviceSpan{graph_scratch.data(), graph_scratch.bytes()});
    DeviceBuffer ids(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(std::int32_t));
    DeviceBuffer scores(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(float));
    Tensor map_tensor(map.p, DType::I32, {kShortRows});
    int failures = 0;
    for (int columns : test_columns()) {
        GuardedDeviceBuffer x(static_cast<std::size_t>(kHidden) * columns * 2);
        GuardedDeviceBuffer out_ids(static_cast<std::size_t>(kTopK) * columns * 4);
        GuardedDeviceBuffer out_scores(static_cast<std::size_t>(kTopK) * columns * 4);
        cuda_check(cudaMemcpy(x.data(), hidden.p, x.bytes(), cudaMemcpyDeviceToDevice),
                   "copy input fixture");
        const auto before = from_device<std::uint16_t>(x.data(), x.bytes() / 2);
        const auto exact  = ops::linear_topk_workspace_capacity_bytes(
            fixture.weight.qtype, fixture.weight.n, kHidden, columns, columns);
        GuardedDeviceBuffer scratch(exact);
        WorkspaceArena point_workspace(DeviceSpan{scratch.data(), exact});
        Tensor hidden_tensor(x.data(), DType::BF16, {kHidden, columns});
        Tensor ids_tensor(out_ids.data(), DType::I32, {kTopK, columns});
        Tensor scores_tensor(out_scores.data(), DType::FP32, {kTopK, columns});
        out_ids.fill(0xcd);
        out_scores.fill(0xff);
        ops::linear_topk(hidden_tensor, fixture.weight, map_tensor, ids_tensor, scores_tensor,
                         point_workspace, nullptr);
        cuda_synchronize();
        failures +=
            verify_invocation(profile, columns, ids_tensor, scores_tensor, base_score, expected);
        failures += out_ids.verify_guards("ids tail");
        failures += out_scores.verify_guards("scores tail");
        failures += scratch.verify_guards("workspace tail");
        failures += x.verify_guards("hidden guards");
        if (from_device<std::uint16_t>(x.data(), x.bytes() / 2) != before) {
            std::cerr << "linear_topk modified hidden\n";
            ++failures;
        }
        if (point_workspace.used() != 0 || point_workspace.peak_used() > exact) {
            std::cerr << "linear_topk workspace scope/peak failure\n";
            ++failures;
        }
    }

    for (int graph_columns : {1,  8,  9,  16, 17, 24, 25, 32,  33,  48,  49, 64,
                              65, 80, 81, 88, 89, 96, 97, 112, 113, 120, 129}) {
        Tensor graph_hidden(hidden.p, DType::BF16, {kHidden, graph_columns});
        Tensor graph_ids(ids.p, DType::I32, {kTopK, graph_columns});
        Tensor graph_scores(scores.p, DType::FP32, {kTopK, graph_columns});
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "linear_topk create graph stream");
        replay_graph_twice(
            [&](cudaStream_t captured_stream) {
                ops::linear_topk(graph_hidden, fixture.weight, map_tensor, graph_ids, graph_scores,
                                 workspace, captured_stream);
            },
            stream);
        cuda_check(cudaStreamDestroy(stream), "linear_topk destroy graph stream");
        failures += verify_invocation((std::string(profile) + " graph").c_str(), graph_columns,
                                      graph_ids, graph_scores, base_score, expected);
    }
    failures += graph_scratch.verify_guards("graph workspace tail");
    failures += verify_zero_ties(fixture, &map_tensor, &host_map);
    if (from_device<std::int32_t>(map.p, host_map.size()) != host_map) {
        std::cerr << "linear_topk modified id map\n";
        ++failures;
    }
    return failures;
}

// ---- Muse Glimmer's GGML Q4_K full head ------------------------------------------------------
//
// A patched row's super-blocks all carry d = dmin = FP16(factor * 2^-12 * 0.8), sub-block j scale
// sc_j = 8 + j and min m_j = 2 + j % 5, and code q = (k * 5 + k / 32) % 16 at value k of the row,
// so every value d * sc * q - dmin * m averages well above zero and a row's scores grow with its
// factor. The fixture packs those parameters into ggml's block bytes; the oracle dequantizes from
// the parameters themselves (two FP32 operations, as ggml's dequantize_row_q4_K), so a packing
// mistake shows up as a mismatch rather than agreeing with itself.

std::uint16_t q4k_scale_bits(float factor) {
    return quantized_weight::detail::f32_to_f16(factor * (0.8F / 4096.0F));
}
int q4k_sub_scale(int sub) { return 8 + sub; }
int q4k_sub_min(int sub) { return 2 + sub % 5; }
int q4k_code(std::int32_t k) { return (k * 5 + k / 32) % 16; }

// ggml's FP32 dequantization of value k of a row patched with `factor`.
float q4k_value(float factor, std::int32_t k) {
    const float d    = quantized_weight::detail::f16_to_f32(q4k_scale_bits(factor));
    const int sub    = (k % 256) / 32;
    const float d1   = d * static_cast<float>(q4k_sub_scale(sub));
    const float m1   = d * static_cast<float>(q4k_sub_min(sub));
    return d1 * static_cast<float>(q4k_code(k)) - m1;
}

std::vector<std::uint8_t> q4k_row_bytes(float factor) {
    std::vector<std::uint8_t> row(kQ4KRowBytes, 0);
    const std::uint16_t d = q4k_scale_bits(factor);
    for (std::int32_t block = 0; block < kGgmlHidden / 256; ++block) {
        std::uint8_t* b = row.data() + static_cast<std::size_t>(block) * kQ4KBlockBytes;
        b[0] = b[2] = static_cast<std::uint8_t>(d & 0xff);
        b[1] = b[3] = static_cast<std::uint8_t>(d >> 8);
        // get_scale_min_k4's packing: sub-blocks 0..3 in the low six bits of bytes 4..11, 4..7
        // split between the nibbles of bytes 12..15 and the top two bits of bytes 4..11.
        std::uint8_t* scales = b + 4;
        for (int j = 0; j < 4; ++j) {
            const int sc_hi = q4k_sub_scale(j + 4), m_hi = q4k_sub_min(j + 4);
            scales[j]     = static_cast<std::uint8_t>(q4k_sub_scale(j) | ((sc_hi >> 4) << 6));
            scales[j + 4] = static_cast<std::uint8_t>(q4k_sub_min(j) | ((m_hi >> 4) << 6));
            scales[j + 8] = static_cast<std::uint8_t>((sc_hi & 0xF) | ((m_hi & 0xF) << 4));
        }
        // Sub-blocks 2i and 2i + 1 share qs[32 i .. 32 i + 31], low nibble then high.
        for (int sub = 0; sub < 8; ++sub) {
            for (int l = 0; l < 32; ++l) {
                const int code = q4k_code(block * 256 + sub * 32 + l);
                b[16 + 32 * (sub / 2) + l] |= static_cast<std::uint8_t>(sub % 2 ? code << 4 : code);
            }
        }
    }
    return row;
}

FixtureWeight make_ggml_q4k() {
    FixtureWeight result{DeviceBuffer(static_cast<std::size_t>(kGgmlRows) * kQ4KRowBytes), {}, 0};
    result.payload.fill(0); // An all-zero super-block has d = dmin = 0: every value is zero.
    Weight& w        = result.weight;
    w.payload        = result.payload.p;
    w.payload_bytes  = result.payload.bytes;
    w.qtype          = QType::GGML_Q4_K;
    w.layout         = QuantLayout::GgmlBlocks;
    w.ndim           = 2;
    w.n = w.shape[0] = w.padded_shape[0] = kGgmlRows;
    w.k = w.shape[1] = w.padded_shape[1] = kGgmlHidden;
    w.qdata          = result.payload.p;
    w.qhigh          = nullptr;
    w.group = w.group_size = 256;
    return result;
}

void patch_q4k_row(FixtureWeight& fixture, std::int32_t row, float factor) {
    const auto bytes = q4k_row_bytes(factor);
    fixture.payload.copy_from_host(bytes.data(), bytes.size(),
                                   static_cast<std::size_t>(row) * kQ4KRowBytes);
}

// The Linear contract's ideal for GGML formats (linear.h): FP32Dequant(w) against the Q8_1 cast of
// the represented activation, accumulated naively in FP64. Indexed [factor * kMaxColumns + column].
std::vector<double> ggml_base_scores(const std::vector<std::uint16_t>& hidden) {
    const auto cast = ggml_linear::cast_q81(hidden, kGgmlHidden, kMaxColumns);
    std::vector<double> scores(static_cast<std::size_t>(kGgmlFactorSlots) * kMaxColumns, 0.0);
    std::vector<double> weight(kGgmlHidden);
    for (int factor = 1; factor < kGgmlFactorSlots; ++factor) {
        for (std::int32_t k = 0; k < kGgmlHidden; ++k)
            weight[static_cast<std::size_t>(k)] = q4k_value(static_cast<float>(factor), k);
        for (int column = 0; column < kMaxColumns; ++column) {
            double sum = 0;
            for (std::int32_t k = 0; k < kGgmlHidden; ++k) {
                const std::size_t at = static_cast<std::size_t>(column) * kGgmlHidden + k;
                sum += weight[static_cast<std::size_t>(k)] * static_cast<double>(cast.q[at]) *
                       static_cast<double>(cast.d[at / 32]);
            }
            scores[static_cast<std::size_t>(factor) * kMaxColumns + column] = sum;
        }
    }
    return scores;
}

// Winner rows below the 200001 cut, factors as kFullWinnerRows'; row 200000 is the last candidate
// at valid_rows 200001. Decoys: row 200001 (factor 32) is the first excluded row at that cut and
// the last physical row (factor 64) the first excluded row of any smaller valid_rows.
const std::array<std::int32_t, 17> kGgmlWinnerRows{
    3,     127,   511,   512,   1023,   4095,   8191,   15872,  16383,
    16384, 16895, 32767, 65535, 131071, 196607, 199999, 200000,
};
constexpr std::int32_t kGgmlCut         = 200001;
constexpr std::int32_t kGgmlCutDecoy    = 200001;
constexpr std::int32_t kGgmlLastRowDecoy = kGgmlRows - 1;

// The participating patched rows at `valid_rows`, as (factor, id) in rank order, padded with the
// lowest-id zero rows: the top sixteen.
std::vector<std::pair<float, std::int32_t>> ggml_expected(std::int32_t valid_rows) {
    std::vector<std::pair<float, std::int32_t>> candidates;
    std::vector<std::int32_t> patched;
    const auto add = [&](std::int32_t row, float factor) {
        patched.push_back(row);
        if (row < valid_rows) candidates.emplace_back(factor, row);
    };
    for (std::size_t index = 0; index < kGgmlWinnerRows.size(); ++index)
        add(kGgmlWinnerRows[index], factor_for(index));
    add(kGgmlCutDecoy, 32.0F);
    add(kGgmlLastRowDecoy, 64.0F);
    for (std::int32_t row = 0; row < valid_rows && candidates.size() < 64; ++row)
        if (std::find(patched.begin(), patched.end(), row) == patched.end())
            candidates.emplace_back(0.0F, row);
    std::sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    });
    candidates.resize(kTopK);
    return candidates;
}

int expect_refusal(const char* label, const auto& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "linear_topk ggml: " << label << " was admitted\n";
    return 1;
}

int run_ggml_full(const DeviceBuffer& hidden, const std::vector<double>& base_score) {
    FixtureWeight fixture = make_ggml_q4k();
    for (std::size_t index = 0; index < kGgmlWinnerRows.size(); ++index)
        patch_q4k_row(fixture, kGgmlWinnerRows[index], factor_for(index));
    patch_q4k_row(fixture, kGgmlCutDecoy, 32.0F);
    patch_q4k_row(fixture, kGgmlLastRowDecoy, 64.0F);
    const Weight& head = fixture.weight;

    const std::size_t capacity = ops::linear_topk_workspace_capacity_bytes(
        QType::GGML_Q4_K, kGgmlRows, kGgmlHidden, 1, kMaxColumns);
    GuardedDeviceBuffer graph_scratch(capacity);
    WorkspaceArena workspace(DeviceSpan{graph_scratch.data(), graph_scratch.bytes()});
    DeviceBuffer ids(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(std::int32_t));
    DeviceBuffer scores(static_cast<std::size_t>(kTopK) * kMaxColumns * sizeof(float));
    int failures = 0;
    // Every row; a cut whose last candidate and first excluded row are both patched; the minimum.
    for (const std::int32_t valid_rows : {kGgmlRows, kGgmlCut, kTopK}) {
        const auto expected = ggml_expected(valid_rows);
        const std::string profile = "ggml-q4k-full valid_rows=" + std::to_string(valid_rows);
        // The dense head projects 16-column chunks; T <= 8 takes the GGML decode route, 9..16
        // the wide one, and wider calls loop over chunks with a partial tail.
        for (int columns : {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 129}) {
            GuardedDeviceBuffer x(static_cast<std::size_t>(kGgmlHidden) * columns * 2);
            GuardedDeviceBuffer out_ids(static_cast<std::size_t>(kTopK) * columns * 4);
            GuardedDeviceBuffer out_scores(static_cast<std::size_t>(kTopK) * columns * 4);
            cuda_check(cudaMemcpy(x.data(), hidden.p, x.bytes(), cudaMemcpyDeviceToDevice),
                       "copy ggml input fixture");
            const auto before = from_device<std::uint16_t>(x.data(), x.bytes() / 2);
            const auto exact  = ops::linear_topk_workspace_capacity_bytes(
                QType::GGML_Q4_K, kGgmlRows, kGgmlHidden, columns, columns);
            GuardedDeviceBuffer scratch(exact);
            WorkspaceArena point_workspace(DeviceSpan{scratch.data(), exact});
            Tensor hidden_tensor(x.data(), DType::BF16, {kGgmlHidden, columns});
            Tensor ids_tensor(out_ids.data(), DType::I32, {kTopK, columns});
            Tensor scores_tensor(out_scores.data(), DType::FP32, {kTopK, columns});
            out_ids.fill(0xcd);
            out_scores.fill(0xff);
            ops::linear_topk(hidden_tensor, head, valid_rows, ids_tensor, scores_tensor,
                             point_workspace, nullptr);
            cuda_synchronize();
            failures += verify_invocation(profile.c_str(), columns, ids_tensor, scores_tensor,
                                          base_score, expected);
            failures += out_ids.verify_guards("ggml ids tail");
            failures += out_scores.verify_guards("ggml scores tail");
            failures += scratch.verify_guards("ggml workspace tail");
            failures += x.verify_guards("ggml hidden guards");
            if (from_device<std::uint16_t>(x.data(), x.bytes() / 2) != before) {
                std::cerr << "linear_topk ggml modified hidden\n";
                ++failures;
            }
            if (point_workspace.used() != 0 || point_workspace.peak_used() > exact) {
                std::cerr << "linear_topk ggml workspace scope/peak failure\n";
                ++failures;
            }
        }
        for (int graph_columns : {1, 8, 9, 16, 17, 33}) {
            Tensor graph_hidden(hidden.p, DType::BF16, {kGgmlHidden, graph_columns});
            Tensor graph_ids(ids.p, DType::I32, {kTopK, graph_columns});
            Tensor graph_scores(scores.p, DType::FP32, {kTopK, graph_columns});
            cudaStream_t stream = nullptr;
            cuda_check(cudaStreamCreate(&stream), "linear_topk ggml create graph stream");
            replay_graph_twice(
                [&](cudaStream_t captured_stream) {
                    ops::linear_topk(graph_hidden, head, valid_rows, graph_ids, graph_scores,
                                     workspace, captured_stream);
                },
                stream);
            cuda_check(cudaStreamDestroy(stream), "linear_topk ggml destroy graph stream");
            failures += verify_invocation((profile + " graph").c_str(), graph_columns, graph_ids,
                                          graph_scores, base_score, expected);
        }
    }
    failures += graph_scratch.verify_guards("ggml graph workspace tail");

    // A zero activation scores every row 0: the lowest sixteen ids, all rows participating.
    {
        constexpr int columns = 3;
        DeviceBuffer zero(static_cast<std::size_t>(kGgmlHidden) * columns * 2);
        zero.fill(0);
        GuardedDeviceBuffer out_ids(kTopK * columns * 4), out_scores(kTopK * columns * 4);
        Tensor x(zero.p, DType::BF16, {kGgmlHidden, columns});
        Tensor ids_tensor(out_ids.data(), DType::I32, {kTopK, columns});
        Tensor scores_tensor(out_scores.data(), DType::FP32, {kTopK, columns});
        ops::linear_topk(x, head, kGgmlRows, ids_tensor, scores_tensor, workspace, nullptr);
        cuda_synchronize();
        const auto got_ids    = from_device<int>(out_ids.data(), kTopK * columns);
        const auto got_scores = from_device<float>(out_scores.data(), kTopK * columns);
        int ties = 0;
        for (int i = 0; i < kTopK * columns; ++i)
            if (got_ids[i] != i % kTopK || got_scores[i] != 0) ++ties;
        if (ties) std::cerr << "linear_topk ggml zero tie failure\n";
        failures += ties + out_ids.verify_guards("ggml zero-tie ids") +
                    out_scores.verify_guards("ggml zero-tie scores");
    }

    // Admission: valid_rows outside [16,202048], a 5120-row activation, and the indexed overload.
    {
        constexpr int columns = 1;
        DeviceBuffer narrow(static_cast<std::size_t>(kHidden) * 2);
        DeviceBuffer map(static_cast<std::size_t>(kGgmlRows) * sizeof(std::int32_t));
        Tensor x(hidden.p, DType::BF16, {kGgmlHidden, columns});
        Tensor x_narrow(narrow.p, DType::BF16, {kHidden, columns});
        Tensor ids_tensor(ids.p, DType::I32, {kTopK, columns});
        Tensor scores_tensor(scores.p, DType::FP32, {kTopK, columns});
        Tensor map_tensor(map.p, DType::I32, {kGgmlRows});
        failures += expect_refusal("valid_rows 15", [&] {
            ops::linear_topk(x, head, kTopK - 1, ids_tensor, scores_tensor, workspace, nullptr);
        });
        failures += expect_refusal("valid_rows 202049", [&] {
            ops::linear_topk(x, head, kGgmlRows + 1, ids_tensor, scores_tensor, workspace,
                             nullptr);
        });
        failures += expect_refusal("a 5120-row activation", [&] {
            ops::linear_topk(x_narrow, head, kGgmlRows, ids_tensor, scores_tensor, workspace,
                             nullptr);
        });
        failures += expect_refusal("the indexed overload", [&] {
            ops::linear_topk(x, head, map_tensor, ids_tensor, scores_tensor, workspace, nullptr);
        });
        cuda_synchronize();
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const ninfer::ops::ScopedDraftA8 draft_a8(ninfer::test::draft_a8_forced());
    try {
        const std::vector<std::uint16_t> host_hidden = make_hidden();
        DeviceBuffer hidden(host_hidden.size() * sizeof(std::uint16_t));
        hidden.copy_from_host(host_hidden.data(), hidden.bytes);

        int failures = 0;
        failures += run_full(QType::Q8_G32_FP16, "q8-full", hidden,
                             base_scores(QType::Q8_G32_FP16, host_hidden));
        failures += run_full(QType::FP8_E4M3FN_ROW_BF16, "fp8-full", hidden,
                             base_scores(QType::FP8_E4M3FN_ROW_BF16, host_hidden));
        failures += run_full(QType::T2_G128_FP16, "t2-full", hidden,
                             base_scores(QType::T2_G128_FP16, host_hidden));
        failures += run_indexed(QType::Q4_G64_FP16, "q4-optimized", hidden,
                                base_scores(QType::Q4_G64_FP16, host_hidden));
        failures += run_indexed(QType::T2_G128_FP16, "t2-indexed", hidden,
                                base_scores(QType::T2_G128_FP16, host_hidden));
        {
            const std::vector<std::uint16_t> ggml_hidden = make_hidden(kGgmlHidden);
            DeviceBuffer ggml_device(ggml_hidden.size() * sizeof(std::uint16_t));
            ggml_device.copy_from_host(ggml_hidden.data(), ggml_device.bytes);
            failures += run_ggml_full(ggml_device, ggml_base_scores(ggml_hidden));
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " linear_topk\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "linear_topk: " << error.what() << '\n';
        return 1;
    }
}
