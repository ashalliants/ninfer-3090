// Muse Glimmer 1.5's vision tower on the real artifact against transformers' own FP32 forward
// (tools/glimmer/vision_golden.py): whole and partial attention windows on square and non-square
// grids, up to the largest image. NINFER_TEST_ARTIFACT names an artifact with the tower,
// NINFER_GLIMMER_VISION_GOLDEN the golden directory.

#include "core/device.h"
#include "guarded_main.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/vision_control.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace qwen = ninfer::models::qwen3_5;

template <class T>
std::vector<T> read_file(const std::filesystem::path& path, std::size_t count) {
    std::vector<T> out(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in || in.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error(path.string() + " does not hold " + std::to_string(count) + " values");
    }
    return out;
}

int run() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    const char* golden   = std::getenv("NINFER_GLIMMER_VISION_GOLDEN");
    if (!artifact || !*artifact || !golden || !*golden) { return 77; }
    ninfer::DeviceContext device;
    ninfer::models::LoadOptions options;
    options.vision   = true;
    const auto model = qwen::load_model(artifact, options, device);
    const qwen::execution::Parameters parameters(*model);
    const auto& config = model->config().vision.value();

    const std::filesystem::path root(golden);
    std::ifstream cases(root / "cases.txt");
    std::string name;
    std::int32_t rows = 0, cols = 0;
    double bf16_error = 0;
    int failures = 0, checked = 0;
    while (cases >> name >> rows >> cols >> bf16_error) {
        const auto patches = static_cast<std::size_t>(rows) * cols;
        const auto tokens  = patches / 4;
        const auto input = read_file<std::uint16_t>(root / (name + ".patches"), patches * config.patch_width());

        qwen::PreparedPromptData prompt;
        prompt.token_ids.resize(tokens);
        prompt.token_types.assign(tokens, static_cast<std::uint8_t>(qwen::PromptModality::Image));
        prompt.prepare.media_items   = 1;
        prompt.prepare.raw_patches   = patches;
        prompt.prepare.vision_tokens = tokens;
        prompt.vision_items.push_back(qwen::VisionItem{
            .modality    = qwen::PromptModality::Image,
            .grid        = {.temporal = 1, .height = rows, .width = cols},
            .patch_begin = 0,
            .patch_count = patches,
            .token_spans = {{.begin = 0, .count = tokens}},
        });
        const auto control =
            qwen::build_vision_control(prompt, qwen::plan_vision_control(prompt, config), 0);
        const auto plan = qwen::execution::VisionContext::plan_workspace(
            config, *parameters.vision, static_cast<std::uint32_t>(tokens), 256);
        ninfer::DeviceBuffer workspace(plan.capacity_bytes);
        const ninfer::DeviceSpan backing{workspace.p, workspace.bytes};
        ninfer::Tensor output = qwen::execution::VisionContext::bind_output(backing, plan, tokens);
        const qwen::execution::VisionContext vision(device, parameters);
        const auto encode = [&] {
            vision.encode({.patches = input, .control = &control.items.at(0)}, output, backing, plan);
            device.synchronize();
        };
        encode();
        const auto started = std::chrono::steady_clock::now();
        encode();
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        const auto width = static_cast<std::size_t>(output.ne[0]);
        std::vector<std::uint16_t> got(tokens * width);
        CUDA_CHECK(cudaMemcpy(got.data(), output.data, output.bytes(), cudaMemcpyDeviceToHost));
        const auto expected = read_file<float>(root / (name + ".expected"), tokens * width);

        double error = 0, norm = 0, worst = 1, sum = 0;
        for (std::size_t t = 0; t < tokens; ++t) {
            double dot = 0, a = 0, b = 0;
            for (std::size_t d = 0; d < width; ++d) {
                const double x = std::bit_cast<float>(std::uint32_t{got[t * width + d]} << 16);
                const double y = expected[t * width + d];
                dot += x * y;
                a += x * x;
                b += y * y;
                error += (x - y) * (x - y);
            }
            const double cosine = dot / std::sqrt(a * b);
            norm += b;
            sum += cosine;
            worst = std::isfinite(cosine) ? std::min(worst, cosine) : -1.0;
        }
        const double relative = std::sqrt(error / norm);
        const double mean     = sum / static_cast<double>(tokens);
        std::cout << name << " " << rows << "x" << cols << ": relative error " << relative
                  << " (transformers in BF16: " << bf16_error << "), cosine min " << worst << " mean " << mean << ", " << ms << " ms, workspace "
                  << (plan.capacity_bytes >> 20) << " MiB\n";
        // The tower's activations are large enough that BF16 alone moves the output by a fifth, so the bound is
        // what transformers loses in BF16. Reading the position table unswapped gives 0.55 to 0.61 on the grids
        // that are not square.
        if (!(relative <= 1.25 * bf16_error)) {
            std::cerr << "FAILED: " << name << " differs from the reference tower\n";
            ++failures;
        }
        ++checked;
    }
    if (checked == 0) { throw std::runtime_error("the golden directory lists no cases"); }
    return failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
