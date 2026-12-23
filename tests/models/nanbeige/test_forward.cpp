// Written for NInfer-3090.
//
// The whole Nanbeige forward on the tiny converted fixture against an independent FP32 reference
// (NINFER_NANBEIGE_FIXTURE: the directory tools/nanbeige/make_runtime_fixture.py writes, tiny.ninfer and golden.json;
// skips with 77 without it). Two layers run twice, so the layer visits, the hidden-state swap at each pass's final
// norm, the two-slice down projection and the output head all shape the logits. Checks:
//   * TextProgram (one shot): every position's logits;
//   * Forward (the engine's): the prompt, then one-token steps, eager and as the captured graph;
//   * Forward in two chunks, rewound, and with every position's logits (speculative verification).
// Needs NINFER_NANBEIGE_Q8=0 (CTest sets it): the Q8_0 kernels exist only at the real model's sizes.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/nanbeige/execution/forward.h"
#include "models/nanbeige/model.h"
#include "models/nanbeige/program/text_program.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace nb = ninfer::models::nanbeige;
using ninfer::artifact::Json;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// Absolute, on logits whose standard deviation is about 1: BF16 rounding at every projection the reference keeps in
// FP32.
constexpr double kTolerance = 0.06;

using Rows = std::vector<std::vector<float>>; // one row of logits per position

Rows download(const ninfer::Tensor& logits, cudaStream_t stream) {
    const auto vocab = static_cast<std::size_t>(logits.ne[0]);
    const auto count = static_cast<std::size_t>(logits.ne[1]);
    std::vector<float> flat(vocab * count);
    CUDA_CHECK(cudaMemcpyAsync(flat.data(), logits.data, flat.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    Rows out;
    for (std::size_t t = 0; t < count; ++t) {
        out.emplace_back(flat.begin() + static_cast<std::ptrdiff_t>(t * vocab),
                         flat.begin() + static_cast<std::ptrdiff_t>((t + 1) * vocab));
    }
    return out;
}

// `got` against the reference rows of positions first, first + 1, ...
void compare(const Rows& got, const Rows& reference, std::size_t first, const std::string& what) {
    double worst = 0;
    bool finite  = true;
    for (std::size_t t = 0; t < got.size(); ++t) {
        const auto& want = reference.at(first + t);
        if (got[t].size() != want.size()) {
            check(false, what + ": vocabulary size");
            return;
        }
        for (std::size_t i = 0; i < want.size(); ++i) {
            finite = finite && std::isfinite(got[t][i]);
            worst  = std::max(worst, std::abs(double(got[t][i]) - double(want[i])));
        }
    }
    std::printf("%-52s max |diff| %.5f\n", what.c_str(), worst);
    check(finite, what + ": finite logits");
    check(worst <= kTolerance, what + ": within tolerance");
}

} // namespace

int run_checks() {
    const char* dir = std::getenv("NINFER_NANBEIGE_FIXTURE");
    if (dir == nullptr || dir[0] == '\0') {
        std::printf("SKIP: NINFER_NANBEIGE_FIXTURE is not set\n");
        return 77;
    }
    const std::filesystem::path root(dir);
    std::ifstream golden_file(root / "golden.json");
    const Json golden = Json::parse(golden_file);
    const auto prompt = golden.at("prompt").get<std::vector<std::int32_t>>();
    const auto decode = golden.at("decode").get<std::vector<std::int32_t>>();
    const auto want   = golden.at("logits").get<Rows>();
    std::vector<std::int32_t> all = prompt;
    all.insert(all.end(), decode.begin(), decode.end());
    const std::span<const std::int32_t> tokens(all);
    const std::size_t n = prompt.size();

    ninfer::artifact::Reader reader(root / "tiny.ninfer");
    ninfer::DeviceContext device(0);
    const auto model    = nb::materialize_model(nb::plan_load(reader), device);
    cudaStream_t stream = device.stream;

    {
        nb::TextProgram program(*model, {.max_context = 64}, stream);
        compare(download(program.forward(tokens), stream), want, 0, "TextProgram, every position");
    }

    nb::Forward forward(*model, {.limits = {.max_context = 128, .max_chunk = 64}}, stream);
    compare(download(forward.run(tokens.first(n), 0), stream), want, n - 1, "Forward, prompt in one chunk");
    // The first one-token step runs eagerly; the later ones replay the graph captured by the second.
    for (std::size_t i = n; i < all.size(); ++i) {
        compare(download(forward.run(tokens.subspan(i, 1), forward.position()), stream), want, i,
                "Forward, one-token step " + std::to_string(i - n + 1));
    }
    check(forward.position() == static_cast<std::int32_t>(all.size()), "the position counts every token");

    // A verify call has every position's logits; the rows it does not keep are dead and the next run replaces them.
    (void)forward.run(tokens.first(n), 0);
    ninfer::models::lane_program::ForwardCheckpoint after_prompt;
    forward.capture(after_prompt);
    std::vector<std::int32_t> wrong(all.begin() + static_cast<std::ptrdiff_t>(n), all.end());
    wrong.back() = 7;
    (void)forward.verify(wrong, forward.position());
    forward.keep(static_cast<std::int32_t>(wrong.size()) - 1);
    check(forward.position() == static_cast<std::int32_t>(all.size()) - 1, "keep moves the position back to the kept tokens");
    compare(download(forward.run(tokens.last(1), forward.position()), stream), want, all.size() - 1, "Forward, cut back and rerun");
    forward.restore(after_prompt);
    compare(download(forward.verify(tokens.subspan(n), forward.position()), stream), want, n, "Forward, restored, every position's logits");

    (void)forward.run(tokens.first(5), 0);
    compare(download(forward.run(tokens.subspan(5, n - 5), 5), stream), want, n - 1, "Forward, prompt in two chunks");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nanbeige forward: all checks passed\n");
    return 0;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        return run_checks();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "nanbeige forward: %s\n", error.what());
        return 1;
    }
}
