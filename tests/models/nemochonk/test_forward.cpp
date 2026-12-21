// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// The whole NemoChonk forward on the tiny converted fixture against tools/nemochonk/reference.py's FP32 logits
// (NINFER_NEMOCHONK_FIXTURE: the directory tools/nemochonk/make_runtime_fixture.py writes, tiny.ninfer and
// golden.json; skips with 77 without it). Checks, all with the experts served from the artifact file:
//   * the prompt's last logits and three forced decode steps against the reference;
//   * the prompt in two chunks gives the same logits as in one;
//   * a checkpoint restored after a decode step replays that step exactly;
//   * the device expert tier serves the same logits as the pinned RAM records;
//   * a 72-token prompt in one call (the tensor-core linears) against the same prompt in chunks of 16 (the exact
//     FP32 linears).
// The tolerances are those of BF16 rounding at every projection the reference keeps in FP32; they were set before
// the test first ran on a GPU and may need calibrating.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/dsv4/execution/expert_source.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace nc   = ninfer::models::nemochonk;
namespace dsv4 = ninfer::models::dsv4;
using ninfer::artifact::Json;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

constexpr double kTolerance = 0.04; // absolute, on logits whose spread is about 0.4
constexpr double kClearGap  = 0.08; // the reference's top-1 must match where it leads by this much

std::vector<float> download(const ninfer::Tensor& logits, cudaStream_t stream) {
    std::vector<float> out(static_cast<std::size_t>(logits.ne[0]));
    cudaMemcpyAsync(out.data(), logits.data, out.size() * 4, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    return out;
}

int argmax(const std::vector<float>& v) { return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin()); }

void compare(const std::vector<float>& got, const std::vector<float>& want, double tolerance, const std::string& what) {
    if (got.size() != want.size()) {
        check(false, what + ": vocabulary size");
        return;
    }
    double worst = 0;
    bool finite  = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        finite = finite && std::isfinite(got[i]);
        worst  = std::max(worst, std::abs(double(got[i]) - double(want[i])));
    }
    std::vector<float> sorted = want;
    std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<>());
    const bool clear = double(sorted[0]) - double(sorted[1]) >= kClearGap;
    std::printf("%-48s max |diff| %.5f, top-1 %d (reference %d)\n", what.c_str(), worst, argmax(got), argmax(want));
    check(finite, what + ": finite logits");
    check(worst <= tolerance, what + ": within tolerance");
    if (clear) { check(argmax(got) == argmax(want), what + ": the reference's clear top-1"); }
}

std::vector<float> floats(const Json& row) {
    std::vector<float> out;
    for (const auto& v : row) { out.push_back(v.get<float>()); }
    return out;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* dir = std::getenv("NINFER_NEMOCHONK_FIXTURE");
    if (dir == nullptr || dir[0] == '\0') {
        std::printf("SKIP: NINFER_NEMOCHONK_FIXTURE is not set\n");
        return 77;
    }
    const std::filesystem::path root(dir);
    std::ifstream golden_file(root / "golden.json");
    std::stringstream text;
    text << golden_file.rdbuf();
    const Json golden = Json::parse(text.str());
    const std::vector<std::int32_t> prompt = golden.at("prompt").get<std::vector<std::int32_t>>();
    const std::vector<std::int32_t> decode = golden.at("decode").get<std::vector<std::int32_t>>();

    ninfer::artifact::Reader reader(root / "tiny.ninfer");
    auto plan        = nc::plan_load(reader);
    const auto banks = plan.file_banks();
    ninfer::DeviceContext device(0);
    auto model          = nc::materialize_model(std::move(plan), device, nullptr);
    const auto& config  = model->config();
    cudaStream_t stream = device.stream;

    constexpr std::uint32_t kChunk = 80;
    dsv4::FileExpertOptions options;
    options.cache_bytes   = 64ULL << 20;
    options.staging_slots = 1;
    options.max_entries   = static_cast<std::int32_t>(config.moe.top_k * kChunk);
    dsv4::FileExpertSource experts(reader, model->expert_banks(), config.moe.experts, options);
    nc::Forward forward(*model, experts, {.max_context = 128, .max_chunk = kChunk}, stream);

    // The reference: the prompt, then each decode token.
    const std::vector<float> prefill = download(forward.run(prompt, 0), stream);
    compare(prefill, floats(golden.at("prefill_logits")), kTolerance, "prompt (one chunk)");
    std::vector<std::vector<float>> steps;
    for (std::size_t i = 0; i < decode.size(); ++i) {
        const std::int32_t token = decode[i];
        steps.push_back(download(forward.run({&token, 1}, forward.position()), stream));
        compare(steps.back(), floats(golden.at("decode_logits").at(i)), kTolerance, "decode step " + std::to_string(i + 1));
    }
    check(forward.position() == static_cast<std::int32_t>(prompt.size() + decode.size()), "the position counts every token");

    // Two chunks: the GDP and DSA state carry across calls.
    const std::size_t split = 5;
    (void)forward.run({prompt.data(), split}, 0);
    const std::vector<float> chunked = download(forward.run({prompt.data() + split, prompt.size() - split}, static_cast<std::int32_t>(split)), stream);
    compare(chunked, prefill, 1e-3, "prompt (5 + 7) against one chunk");

    // A checkpoint after the prompt replays the first decode step exactly.
    dsv4::ForwardCheckpoint checkpoint;
    forward.capture(checkpoint);
    const std::int32_t first = decode[0];
    const std::vector<float> once = download(forward.run({&first, 1}, forward.position()), stream);
    forward.restore(checkpoint);
    const std::vector<float> again = download(forward.run({&first, 1}, forward.position()), stream);
    compare(again, once, 1e-5, "decode after restore against before");

    // The device tier serves the same records.
    experts.set_device_cache_bytes(16ULL << 20);
    (void)forward.run(prompt, 0); // fills the tier
    const std::vector<float> tiered = download(forward.run(prompt, 0), stream);
    std::printf("device frames: %u; VRAM hits %llu\n", experts.device_frames(), static_cast<unsigned long long>(experts.stats().vram_hits));
    compare(tiered, prefill, 1e-3, "prompt with the device tier");

    // 72 tokens: one call runs the tensor-core linears, chunks of 16 the FP32 ones.
    std::vector<std::int32_t> long_prompt;
    for (int i = 0; i < 72; ++i) { long_prompt.push_back(prompt[std::size_t(i) % prompt.size()] + (i / 12)); }
    const std::vector<float> wide = download(forward.run(long_prompt, 0), stream);
    std::vector<float> narrow;
    for (std::size_t s = 0; s < long_prompt.size(); s += 16) {
        const std::size_t n = std::min<std::size_t>(16, long_prompt.size() - s);
        narrow = download(forward.run({long_prompt.data() + s, n}, static_cast<std::int32_t>(s)), stream);
    }
    compare(wide, narrow, kTolerance, "72 tokens: tensor cores against FP32 linears");

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nemochonk forward: all checks passed\n");
    return 0;
}
