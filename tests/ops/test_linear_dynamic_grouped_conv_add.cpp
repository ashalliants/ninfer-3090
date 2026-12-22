#include "ops/linear/common/draft_a8.h"
#include "core/weight.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "core/decode_graph.h"

#include "ops/ggml_blocks_decode.h"
#include "ops/input_projection_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// The hidden size under test, set by run_profile(): 5120 (Qwen3.8-27B's drafter, G = 320) or
// 6656 (Muse Glimmer 1.5 30B's, G = 416).
std::int32_t g_hidden                = 5120;
std::int32_t g_groups                = 320;
constexpr std::int32_t kMaximumWidth = 16;
constexpr std::int32_t kTaps         = 2;
constexpr std::int32_t kSides        = 2;
constexpr std::int32_t kMaximumBatch = 8;
constexpr std::int32_t kMaximumCols  = kMaximumWidth * kMaximumBatch;

constexpr std::array<std::int32_t, 27> kSampledRows5120{
    0,   7,   8,   15,  16,   17,   31,   32,   63,   64,   127,  128,  255, 256,
    319, 320, 639, 640, 1023, 1024, 2047, 2048, 2559, 2560, 4095, 4096, 5119};
// 6656 also samples rows past 5120: group 320 (the first beyond 5120's range), group and 512-row
// tile boundaries, and the last group (415).
constexpr std::array<std::int32_t, 9> kSampledRows6656Extra{5120, 5135, 5136, 5631, 5632,
                                                            6143, 6144, 6640, 6655};
std::vector<std::int32_t> g_sampled_rows(kSampledRows5120.begin(), kSampledRows5120.end());

void set_hidden(std::int32_t hidden) {
    g_hidden = hidden;
    g_groups = hidden / 16;
    g_sampled_rows.assign(kSampledRows5120.begin(), kSampledRows5120.end());
    if (hidden == 6656)
        g_sampled_rows.insert(g_sampled_rows.end(), kSampledRows6656Extra.begin(),
                              kSampledRows6656Extra.end());
}
constexpr ReductionCriterion kCriterion{/*relative_l2=*/3.2e-3,
                                        /*gross_absolute=*/1.0e-3,
                                        /*gross_relative=*/kBf16GrossRelativeFloor};

std::uint32_t mix32(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float signed_pattern(std::uint32_t index, std::uint32_t seed, float scale) {
    const std::uint32_t mixed = mix32(index ^ (seed * 0x9e3779b9U));
    int centered              = static_cast<int>((mixed >> 8) & 0xffU) - 128;
    if (centered == 0) { centered = (index & 1U) == 0 ? 1 : -1; }
    return static_cast<float>(centered) * scale;
}

std::vector<float> make_activation(std::int32_t input_rows) {
    std::vector<float> result(static_cast<std::size_t>(input_rows) * kMaximumCols);
    for (std::int32_t col = 0; col < kMaximumCols; ++col) {
        for (std::int32_t row = 0; row < input_rows; ++row) {
            result[static_cast<std::size_t>(col) * input_rows + row] = signed_pattern(
                static_cast<std::uint32_t>(static_cast<std::uint64_t>(col) * input_rows + row),
                101U + static_cast<std::uint32_t>(input_rows), 1.0F / 32768.0F);
        }
    }
    round_to_bf16(result);
    return result;
}

std::vector<std::uint16_t> make_base_kernel() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(g_hidden) * kTaps * kSides);
    for (std::int32_t side = 0; side < kSides; ++side) {
        for (std::int32_t tap = 0; tap < kTaps; ++tap) {
            for (std::int32_t row = 0; row < g_hidden; ++row) {
                const float center =
                    side == 1 ? (tap == 0 ? 0.375F : -0.15625F) : (tap == 0 ? -0.25F : 0.0625F);
                const float variation = signed_pattern(
                    static_cast<std::uint32_t>((side * kTaps + tap) * g_hidden + row), 211U,
                    1.0F / 32768.0F);
                result[static_cast<std::size_t>(side * kTaps + tap) * g_hidden + row] =
                    f32_to_bf16(center + variation);
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> make_finish_delta() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(g_groups) * kTaps * kMaximumCols);
    for (std::int32_t col = 0; col < kMaximumCols; ++col) {
        for (std::int32_t tap = 0; tap < kTaps; ++tap) {
            for (std::int32_t group = 0; group < g_groups; ++group) {
                const float center    = tap == 0 ? 0.046875F : -0.03125F;
                const float variation = signed_pattern(
                    static_cast<std::uint32_t>((col * kTaps + tap) * g_groups + group), 307U,
                    1.0F / 65536.0F);
                result[(static_cast<std::size_t>(col) * kTaps + tap) * g_groups + group] =
                    f32_to_bf16(center + variation);
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> make_residual() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(g_hidden) * kMaximumCols);
    for (std::int32_t col = 0; col < kMaximumCols; ++col) {
        for (std::int32_t row = 0; row < g_hidden; ++row) {
            const float value = signed_pattern(
                static_cast<std::uint32_t>(static_cast<std::uint64_t>(col) * g_hidden + row), 401U,
                1.0F / 4096.0F);
            result[static_cast<std::size_t>(col) * g_hidden + row] = f32_to_bf16(value);
        }
    }
    return result;
}

std::vector<double> projection_oracle(const quantized_weight::PackedWeight& weight,
                                      const std::vector<float>& activation,
                                      std::int32_t input_rows) {
    std::vector<double> projection(g_sampled_rows.size() * kMaximumCols);
    for (std::size_t sample = 0; sample < g_sampled_rows.size(); ++sample) {
        for (std::int32_t col = 0; col < kMaximumCols; ++col) {
            projection[sample * kMaximumCols + col] = quantized_weight::dot_fp64(
                weight, g_sampled_rows[sample],
                activation.data() + static_cast<std::size_t>(col) * input_rows, input_rows);
        }
    }
    return projection;
}

std::vector<double> result_oracle(const std::vector<double>& projection,
                                  const std::vector<std::uint16_t>& base_kernel,
                                  const std::vector<std::uint16_t>& finish_delta,
                                  const std::vector<std::uint16_t>& residual, std::int32_t width,
                                  std::int32_t batch_size) {
    const std::int32_t cols = width * batch_size;
    std::vector<double> result;
    result.reserve(g_sampled_rows.size() * static_cast<std::size_t>(cols));
    for (std::size_t sample = 0; sample < g_sampled_rows.size(); ++sample) {
        const std::int32_t row   = g_sampled_rows[sample];
        const std::int32_t group = row / 16;
        for (std::int32_t col = 0; col < cols; ++col) {
            const std::size_t residual_offset = static_cast<std::size_t>(col) * g_hidden + row;
            const std::size_t delta0_offset =
                (static_cast<std::size_t>(col) * kTaps) * g_groups + group;
            const double current_coefficient =
                static_cast<double>(bf16_to_f32(base_kernel[2 * g_hidden + row])) +
                static_cast<double>(bf16_to_f32(finish_delta[delta0_offset]));
            double value = static_cast<double>(bf16_to_f32(residual[residual_offset])) +
                           current_coefficient * projection[sample * kMaximumCols + col];
            if ((col % width) != 0) {
                const double previous_coefficient =
                    static_cast<double>(bf16_to_f32(base_kernel[3 * g_hidden + row])) +
                    static_cast<double>(bf16_to_f32(finish_delta[delta0_offset + g_groups]));
                value += previous_coefficient * projection[sample * kMaximumCols + col - 1];
            }
            result.push_back(value);
        }
    }
    return result;
}

std::vector<double> gather_actual(const void* device, std::int32_t width, std::int32_t batch_size) {
    const std::int32_t cols = width * batch_size;
    const std::vector<double> full =
        from_device_bf16(device, static_cast<std::size_t>(g_hidden) * cols);
    std::vector<double> result;
    result.reserve(g_sampled_rows.size() * static_cast<std::size_t>(cols));
    for (const std::int32_t row : g_sampled_rows) {
        for (std::int32_t col = 0; col < cols; ++col) {
            result.push_back(full[static_cast<std::size_t>(col) * g_hidden + row]);
        }
    }
    return result;
}

int verify_preserved(std::string_view label, const DeviceBuffer& device,
                     std::span<const std::uint16_t> expected) {
    const std::string owned(label);
    return verify_exact(owned.c_str(), from_device<std::uint16_t>(device, expected.size()),
                        std::vector<std::uint16_t>(expected.begin(), expected.end()));
}

// Every W x B profile of one projection: `projection` holds its FP64 products at the sampled rows
// for all kMaximumCols columns of `activation`.
int run_widths(const std::string& format, const Weight& weight, ops::LinearPolicy policy,
               const std::vector<float>& activation, const std::vector<double>& projection,
               const ReductionCriterion& criterion) {
    const std::int32_t input_rows = weight.k;
    std::vector<std::uint16_t> activation_bits(activation.size());
    std::transform(activation.begin(), activation.end(), activation_bits.begin(), f32_to_bf16);
    const std::vector<std::uint16_t> base_kernel  = make_base_kernel();
    const std::vector<std::uint16_t> finish_delta = make_finish_delta();
    const std::vector<std::uint16_t> residual     = make_residual();

    DeviceBuffer activation_device = to_device(activation_bits);
    DeviceBuffer base_device       = to_device(base_kernel);
    DeviceBuffer delta_device      = to_device(finish_delta);
    const std::size_t capacity     = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
        weight.qtype, policy, input_rows, 2, 16, 1, kMaximumBatch, g_hidden);
    if (weight.qtype == QType::Q8_G32_FP16 &&
        capacity != ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                        input_rows, 2, 16, 1, kMaximumBatch, g_hidden))
        throw std::runtime_error("Q8 capacity differs between the two queries");

    Tensor base(base_device.p, DType::BF16, {g_hidden, kTaps, kSides});
    int failures = 0;
    for (int width = 2; width <= 16; ++width)
        for (int batch_size = 1; batch_size <= 8; ++batch_size) {
            const std::size_t bytes =
                static_cast<std::size_t>(g_hidden) * width * batch_size * sizeof(std::uint16_t);
            const auto exact = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                weight.qtype, policy, input_rows, width, width, batch_size, batch_size, g_hidden);
            if (exact > capacity)
                throw std::runtime_error("workspace interval does not cover exact shape");
            GuardedDeviceBuffer scratch(exact);
            WorkspaceArena workspace(DeviceSpan{scratch.data(), exact});
            GuardedDeviceBuffer residual_device(bytes);
            Tensor x(activation_device.p, DType::BF16, {input_rows, width, batch_size});
            Tensor delta(delta_device.p, DType::BF16, {g_groups, kTaps, width, batch_size});
            Tensor residual_view(residual_device.data(), DType::BF16,
                                 {g_hidden, width, batch_size});
            const auto expected =
                result_oracle(projection, base_kernel, finish_delta, residual, width, batch_size);
            const bool graph_case =
                (width == 3 && batch_size == 3) || (width == 13 && batch_size == 5) ||
                (width == 11 && batch_size == 7) || (width == 14 && batch_size == 6) ||
                (width == 15 && batch_size == 6) || (width == 16 && batch_size == 8);
            for (int replay = 0; replay < (graph_case ? 2 : 1); ++replay) {
                residual_device.copy_from_host(residual.data(), bytes);
                workspace.reset_peak();
                const auto launch = [&](cudaStream_t stream) {
                    ops::linear_dynamic_grouped_conv_add(x, weight, policy, base, delta,
                                                         residual_view, workspace, stream);
                };
                if (replay) {
                    cudaStream_t stream = nullptr;
                    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                               "create stream");
                    {
                        DecodeGraphDefinition definition;
                        DecodeGraphExecutable executable;
                        definition.capture(stream, [&] { launch(stream); });
                        executable.instantiate(definition);
                        for (int iteration = 0; iteration < 2; ++iteration) {
                            cuda_check(cudaMemcpyAsync(residual_device.data(), residual.data(),
                                                       bytes, cudaMemcpyHostToDevice, stream),
                                       "reset graph residual");
                            executable.launch(stream);
                            cuda_check(cudaStreamSynchronize(stream), "graph synchronize");
                        }
                    }
                    cuda_check(cudaStreamDestroy(stream), "destroy stream");
                } else
                    launch(nullptr);
                cuda_synchronize();
                const std::string label =
                    "dynamic conv add " + format + " H=" + std::to_string(g_hidden) +
                    " C=" + std::to_string(input_rows) + " W=" + std::to_string(width) +
                    " B=" + std::to_string(batch_size) + " graph=" + std::to_string(replay);
                failures += verify_reduction(
                    label, gather_actual(residual_device.data(), width, batch_size), expected,
                    criterion);
                failures += residual_device.verify_guards(label);
                failures += scratch.verify_guards(label + " workspace");
                // Linear's routes need not use their whole interval's scratch at every width.
                if (workspace.used() != 0 || workspace.peak_used() > exact ||
                    (weight.qtype == QType::Q8_G32_FP16 && workspace.peak_used() != exact)) {
                    std::cerr << label << ": workspace mismatch\n";
                    ++failures;
                }
            }
        }

    failures +=
        verify_preserved("linear dynamic grouped conv add x", activation_device, activation_bits);
    failures += verify_preserved("linear dynamic grouped conv add base", base_device, base_kernel);
    failures +=
        verify_preserved("linear dynamic grouped conv add delta", delta_device, finish_delta);
    return failures;
}

// Q8 takes the fused routes; Q4 and Q5 (a compressed drafter) go through Linear into the same BF16
// plane and the shared finish.
int run_profile(std::int32_t hidden, std::int32_t input_rows, QType qtype) {
    set_hidden(hidden);
    const std::vector<float> activation = make_activation(input_rows);
    quantized_weight::PatternedWeightOptions weight_options;
    weight_options.row_split_scale = quantized_weight::RowSplitScalePattern::Tiny;
    weight_options.row_split_codes = quantized_weight::RowSplitCodePattern::Hashed;
    input_projection::DevicePackedWeight projection_weight(quantized_weight::make_patterned_weight(
        qtype, g_hidden, input_rows, 503U + static_cast<std::uint32_t>(input_rows),
        weight_options));
    const std::string format = qtype == QType::Q8_G32_FP16   ? "Q8"
                               : qtype == QType::Q5_G64_FP16 ? "Q5"
                                                             : "Q4";
    int failures = run_widths(format, projection_weight.view(), ops::LinearPolicy::A16Only,
                              activation, projection_oracle(projection_weight.host, activation,
                                                            input_rows),
                              with_stream_a8_allowance(kCriterion));
    failures += projection_weight.verify_preserved("linear dynamic grouped conv add weight");
    return failures;
}

// GGML Q4_K (Muse Glimmer 1.5's drafter) goes through Linear under AllowA8: its small-T int8 route
// up to 16 columns, the wider GGML routes beyond. Random codes with small binary16 d and dmin; the
// oracle decodes each sampled row exactly as ggml and takes its FP64 product. The int8 routes cast
// the activation to Q8_1, so the criterion is the GGML linear test's.
int run_ggml_q4_k_profile(std::int32_t hidden, std::int32_t input_rows) {
    set_hidden(hidden);
    constexpr std::size_t kBlockBytes  = 144;
    constexpr std::int32_t kBlockValues = 256;
    const std::size_t row_bytes = static_cast<std::size_t>(input_rows) / kBlockValues * kBlockBytes;
    std::vector<std::byte> blocks(static_cast<std::size_t>(g_hidden) * row_bytes);
    std::mt19937 rng(911U + static_cast<std::uint32_t>(input_rows));
    for (auto& b : blocks) b = static_cast<std::byte>(rng());
    for (std::size_t offset = 0; offset < blocks.size(); offset += kBlockBytes) {
        for (int field = 0; field < 2; ++field) { // d, then dmin: 2^-14..2^-11, either sign
            const auto h = static_cast<std::uint16_t>(((rng() & 1U) << 15) |
                                                      ((1U + rng() % 4U) << 10) | (rng() & 0x3FFU));
            std::memcpy(&blocks[offset + 2U * static_cast<unsigned>(field)], &h, 2);
        }
    }
    const std::vector<float> activation = make_activation(input_rows);
    std::vector<double> projection(g_sampled_rows.size() * kMaximumCols);
    std::vector<float> decoded(static_cast<std::size_t>(input_rows));
    for (std::size_t sample = 0; sample < g_sampled_rows.size(); ++sample) {
        test::ggml::decode_blocks(
            QType::GGML_Q4_K,
            std::span<const std::byte>(blocks).subspan(
                static_cast<std::size_t>(g_sampled_rows[sample]) * row_bytes, row_bytes),
            decoded);
        for (std::int32_t col = 0; col < kMaximumCols; ++col) {
            double sum = 0.0;
            for (std::int32_t row = 0; row < input_rows; ++row)
                sum += static_cast<double>(decoded[static_cast<std::size_t>(row)]) *
                       activation[static_cast<std::size_t>(col) * input_rows + row];
            projection[sample * kMaximumCols + col] = sum;
        }
    }
    DeviceBuffer storage = to_device(blocks);
    Weight weight;
    weight.payload       = storage.p;
    weight.qdata         = storage.p;
    weight.payload_bytes = blocks.size();
    weight.qtype         = QType::GGML_Q4_K;
    weight.layout        = QuantLayout::GgmlBlocks;
    weight.ndim          = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = g_hidden;
    weight.k = weight.shape[1] = weight.padded_shape[1] = input_rows;
    weight.group = weight.group_size = kBlockValues;
    constexpr ReductionCriterion kQ81Criterion{1.0 / 256.0, 0.0, kBf16GrossRelativeFloor};
    int failures = run_widths("GGML Q4_K", weight, ops::LinearPolicy::AllowA8, activation,
                              projection, kQ81Criterion);
    failures += verify_exact("linear dynamic grouped conv add GGML weight",
                             from_device<std::byte>(storage, blocks.size()), blocks);
    return failures;
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        const ninfer::ops::ScopedDraftA8 draft_a8(ninfer::test::draft_a8_forced());
        const int failures =
            run_profile(5120, 4096, QType::Q8_G32_FP16) +
            run_profile(5120, 17408, QType::Q8_G32_FP16) +
            run_profile(5120, 4096, QType::Q4_G64_FP16) +
            run_profile(5120, 17408, QType::Q4_G64_FP16) +
            run_profile(5120, 17408, QType::Q5_G64_FP16) +
            // Muse Glimmer 1.5 30B: output projection [6656,4096] and down [6656,19968].
            run_profile(6656, 4096, QType::Q8_G32_FP16) +
            run_profile(6656, 19968, QType::Q8_G32_FP16) +
            run_ggml_q4_k_profile(6656, 4096) + run_ggml_q4_k_profile(6656, 19968);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " linear_dynamic_grouped_conv_add\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "linear_dynamic_grouped_conv_add test: " << error.what() << '\n';
        return 1;
    }
}
