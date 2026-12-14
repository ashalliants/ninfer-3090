// The lm_head LoRA site of the Qwen4Exp models (--lora on an adapter with target_modules
// ["lm_head"], such as LPFchan's Qwen4-35B-A3B Multilingual-Fix adapter) at Qwen4-35B-A3B's head
// shape: hidden 2048, vocabulary 248,320. Two synthetic PEFT adapters written to disk (r=37 alpha=37,
// as published, and r=16 alpha=32) go through the loader (models/qwen4_exp/lora.h), the device table
// (execution::load_lora_table: rank padding, BF16 packing) and the forward's head call
// (execution::apply_lora on the head site, with the decode rounds' device selection). Each selected
// column's FP32 logits must move by exactly (alpha / r) * B (A h), evaluated in FP64 from the PEFT
// file's own values, and an unselected column (a base request in the same round) keeps its logits
// bit for bit. Decode rows (one column each) and a verification round (rows of W columns), eagerly
// and from a captured graph replayed with another selection.
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/execution/lora.h"
#include "models/qwen4_exp/lora.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

namespace q  = ninfer::models::qwen4_exp;
namespace fs = std::filesystem;
using ninfer::DType;
using ninfer::Tensor;

constexpr std::uint32_t kHidden = 2048, kVocab = 248320;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

int pid() noexcept {
#ifdef _WIN32
    return ::_getpid();
#else
    return ::getpid();
#endif
}

std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

float from_bf16(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16U;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

// Uniform values in [-bound, bound), rounded to BF16 (what the adapter file stores).
std::vector<float> bf16_values(std::size_t count, std::uint32_t seed, float bound) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-bound, bound);
    std::vector<float> out(count);
    for (float& v : out) { v = from_bf16(to_bf16(d(rng))); }
    return out;
}

struct HeadAdapter {
    std::int32_t rank = 0;
    float alpha       = 0;
    std::vector<float> a; // [rank, hidden]
    std::vector<float> b; // [vocab, rank]
};

// A PEFT directory: adapter_config.json and a BF16 adapter_model.safetensors of the head's two halves.
fs::path write_adapter(const fs::path& dir, const HeadAdapter& adapter) {
    fs::create_directories(dir);
    std::ofstream(dir / "adapter_config.json")
        << "{\"peft_type\": \"LORA\", \"r\": " << adapter.rank << ", \"lora_alpha\": " << adapter.alpha
        << ", \"bias\": \"none\", \"target_modules\": [\"lm_head\"]}";
    const std::uint64_t a_bytes = adapter.a.size() * 2, b_bytes = adapter.b.size() * 2;
    std::string header = "{\"base_model.model.lm_head.lora_A.weight\":{\"dtype\":\"BF16\",\"shape\":[" +
                         std::to_string(adapter.rank) + "," + std::to_string(kHidden) + "],\"data_offsets\":[0," +
                         std::to_string(a_bytes) + "]},\"base_model.model.lm_head.lora_B.weight\":{\"dtype\":\"BF16\","
                         "\"shape\":[" + std::to_string(kVocab) + "," + std::to_string(adapter.rank) +
                         "],\"data_offsets\":[" + std::to_string(a_bytes) + "," + std::to_string(a_bytes + b_bytes) +
                         "]}}";
    while (header.size() % 8 != 0) { header += ' '; }
    std::ofstream out(dir / "adapter_model.safetensors", std::ios::binary);
    const std::uint64_t size = header.size();
    out.write(reinterpret_cast<const char*>(&size), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto* values : {&adapter.a, &adapter.b}) {
        std::vector<std::uint16_t> bits(values->size());
        for (std::size_t i = 0; i < bits.size(); ++i) { bits[i] = to_bf16((*values)[i]); }
        out.write(reinterpret_cast<const char*>(bits.data()), static_cast<std::streamsize>(bits.size() * 2));
    }
    return dir;
}

// Qwen4-35B-A3B's text geometry, as far as the LoRA loader and table read it.
q::TextConfig model() {
    q::TextConfig text;
    text.hidden_size        = kHidden;
    text.vocab_size         = kVocab;
    text.num_hidden_layers  = 4;
    text.layer_types        = {q::MixerKind::Gdn, q::MixerKind::Gdn, q::MixerKind::Gdn, q::MixerKind::Attention};
    text.gdn.key_heads      = 16;
    text.gdn.key_head_dim   = 128;
    text.gdn.value_heads    = 32;
    text.gdn.value_head_dim = 128;
    text.attention.heads    = 16;
    text.attention.head_dim = 256;
    text.moe.emplace();
    text.moe->shared_intermediate = 512;
    return text;
}

// One call of `rows` sequences of `width` columns, the sequences selecting `selection`'s slots
// (-1: none), captured once and replayed with `replay` as well when `graph`.
void run_call(const q::execution::LoraTable& table, const std::vector<HeadAdapter>& adapters,
              const std::vector<std::int32_t>& selection, std::int32_t width, std::uint32_t seed,
              const std::vector<std::int32_t>* replay) {
    const auto rows = static_cast<std::int32_t>(selection.size());
    const std::int32_t T = rows * width;
    const std::string label = "rows " + std::to_string(rows) + " width " + std::to_string(width);
    std::vector<float> h = bf16_values(static_cast<std::size_t>(kHidden) * T, seed, 4.0f);
    std::vector<float> logits(static_cast<std::size_t>(kVocab) * T);
    {
        std::mt19937 rng(seed + 1);
        std::uniform_real_distribution<float> d(-25.0f, 25.0f);
        for (float& v : logits) { v = d(rng); }
    }
    std::vector<std::uint16_t> h_bits(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) { h_bits[i] = to_bf16(h[i]); }

    ninfer::DeviceBuffer dh(h_bits.size() * 2), dlogits(logits.size() * 4), dslots(64 * 4);
    dh.copy_from_host(h_bits.data(), dh.bytes);
    ninfer::DeviceArena workspace(table.site_workspace_bytes(T) + 4096);
    const Tensor x(dh.p, DType::BF16, {static_cast<std::int32_t>(kHidden), T});
    Tensor y(dlogits.p, DType::FP32, {static_cast<std::int32_t>(kVocab), T});
    const Tensor slots(dslots.p, DType::I32, {rows});
    const q::execution::LoraCall call = q::execution::lora_call(slots, width);

    // The reference of one selection: logits + (alpha / r) * B (A h) per selected column, in FP64 from
    // the PEFT values.
    const auto check = [&](const std::vector<std::int32_t>& chosen, const std::string& how) {
        const auto got = [&] {
            std::vector<float> out(logits.size());
            dlogits.copy_to_host(out.data(), out.size() * 4);
            return out;
        }();
        double worst = 0;
        for (std::int32_t t = 0; t < T; ++t) {
            const std::int32_t s = chosen[static_cast<std::size_t>(t / width)];
            const float* column  = got.data() + static_cast<std::size_t>(t) * kVocab;
            const float* before  = logits.data() + static_cast<std::size_t>(t) * kVocab;
            if (s < 0) {
                expect(std::memcmp(column, before, 4ULL * kVocab) == 0,
                       label + " " + how + ": an unselected column keeps its logits bit for bit");
                continue;
            }
            const HeadAdapter& adapter = adapters[static_cast<std::size_t>(s)];
            std::vector<double> u(static_cast<std::size_t>(adapter.rank), 0.0);
            for (std::int32_t j = 0; j < adapter.rank; ++j) {
                for (std::uint32_t i = 0; i < kHidden; ++i) {
                    u[j] += static_cast<double>(adapter.a[static_cast<std::size_t>(j) * kHidden + i]) *
                            h[static_cast<std::size_t>(t) * kHidden + i];
                }
            }
            const double scale = static_cast<double>(adapter.alpha) / adapter.rank;
            bool moved         = false;
            for (std::uint32_t v = 0; v < kVocab; ++v) {
                double delta = 0;
                for (std::int32_t j = 0; j < adapter.rank; ++j) {
                    delta += static_cast<double>(adapter.b[static_cast<std::size_t>(v) * adapter.rank + j]) * u[j];
                }
                const double expected = static_cast<double>(before[v]) + scale * delta;
                // FP32 accumulation over K = 2048 and the rank, and the sum's FP32 rounding.
                const double limit = 2.0e-5 + 2.0e-6 * std::abs(expected);
                const double error = std::abs(static_cast<double>(column[v]) - expected);
                worst              = std::max(worst, error / limit);
                moved              = moved || column[v] != before[v];
            }
            expect(moved, label + " " + how + ": a selected column's logits move");
        }
        expect(worst <= 1.0, label + " " + how + ": logits = base + (alpha / r) * B (A h) (worst error " +
                                 std::to_string(worst) + " of the criterion)");
    };

    const auto upload = [&](const std::vector<std::int32_t>& chosen) {
        dslots.copy_from_host(chosen.data(), chosen.size() * 4);
        dlogits.copy_from_host(logits.data(), dlogits.bytes);
    };
    upload(selection);
    q::execution::apply_lora(table.head, x, y, call, workspace, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(selection, "eager");
    if (replay == nullptr) { return; }

    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    q::execution::apply_lora(table.head, x, y, call, workspace, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (const auto* chosen : {replay, &selection}) {
        upload(*chosen);
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check(*chosen, "graph replay");
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    const fs::path root = fs::temp_directory_path() / ("ninfer_qwen4_exp_lora_head_" + std::to_string(pid()));
    fs::remove_all(root);
    try {
        // As published (r=37, alpha=37: scale 1), and a second adapter of another rank and scale 2.
        std::vector<HeadAdapter> adapters(2);
        adapters[0] = {37, 37.0f, bf16_values(37ULL * kHidden, 11, 0.03f), bf16_values(37ULL * kVocab, 12, 0.05f)};
        adapters[1] = {16, 32.0f, bf16_values(16ULL * kHidden, 21, 0.03f), bf16_values(16ULL * kVocab, 22, 0.05f)};
        const q::TextConfig text = model();
        std::vector<std::shared_ptr<const q::LoraAdapter>> loaded;
        for (std::size_t i = 0; i < adapters.size(); ++i) {
            const fs::path dir = write_adapter(root / std::to_string(i), adapters[i]);
            loaded.push_back(std::make_shared<const q::LoraAdapter>(
                q::load_lora_adapter({.name = "head" + std::to_string(i), .path = dir}, text)));
        }
        expect(loaded[0]->head && loaded[0]->adapted_modules == 1 && loaded[0]->scale == 1.0f,
               "the published form loads as one head module at scale 1");
        const auto table = q::execution::load_lora_table(loaded, text);
        expect(table->rank == 40, "the rank is the largest (37) rounded up to 8");
        expect(table->device_bytes() >= 2ULL * 40 * (kHidden + kVocab) * 2, "both heads are on the device");

        // Decode rows: one adapted by each adapter and a base row in the same round.
        const std::vector<std::int32_t> replay_rows{-1, 0, 1};
        run_call(*table, adapters, {0, -1, 1}, 1, 31, &replay_rows);
        // A single sequence (prefill's last column, or a one-lane decode).
        run_call(*table, adapters, {1}, 1, 41, nullptr);
        // Verification: two rows of an MTP3 round's four columns, one adapted and one not.
        const std::vector<std::int32_t> replay_verify{1, 0};
        run_call(*table, adapters, {0, -1}, 4, 51, &replay_verify);
        // A DFlash2 round's 16 columns on one sequence (the wide expand route).
        run_call(*table, adapters, {0}, 16, 61, nullptr);
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        ++failures;
    }
    fs::remove_all(root);
    std::printf("%s qwen4_exp lora head\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
