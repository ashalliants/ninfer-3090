// KV value centring on the real dense model (GPU). NINFER_TEST_ARTIFACT is a Qwen3.8-27B artifact;
// skipped (77) without it.
//
//   zero       A means file of zeros: centring then subtracts and adds exactly zero, so an rk4v4
//              Engine's greedy tokens must equal the uncentred Engine's bit for bit, on the plain
//              decode route and under MTP (the verify forward). This pins the wiring: every write
//              of the text cache and every read of the output goes through it, under CUDA graphs.
//   bundled    "auto" on rk4v4 finds the means shipped for qwen3.8-27b and reports them; CUDA
//              graphs on and off give the same tokens; an int8 cache is not centred.
//   refusals   A means file of another geometry, and a means file beside a capture, are refused.
//   capture    A CausalScoring Engine with kv_value_means_capture writes a means file of the
//              model's geometry over the tokens it scored.
#include "ninfer/engine.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kLayers  = 16;
constexpr std::uint32_t kKvHeads = 4;
constexpr std::uint32_t kHeadDim = 256;

const std::string kPrompt =
    "Write a short paragraph about why lighthouses were built on rocky coasts, and what replaced "
    "their keepers.";

struct TempDir {
    fs::path path;
    TempDir()
        : path(fs::temp_directory_path() /
               ("ninfer_value_centring_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    TempDir(const TempDir&)            = delete;
    TempDir& operator=(const TempDir&) = delete;
};

void put_u32(std::ofstream& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) { out.put(static_cast<char>(value >> (8 * i))); }
}

// A means file (execution/value_centring.h) of the given geometry, every mean equal to `value`.
fs::path write_means(const fs::path& path, std::uint32_t layers, float value) {
    std::ofstream out(path, std::ios::binary);
    out.write("NKVMEAN1", 8);
    put_u32(out, layers);
    put_u32(out, kKvHeads);
    put_u32(out, kHeadDim);
    put_u32(out, 0);
    put_u32(out, 1);
    put_u32(out, 0);
    const std::vector<float> values(static_cast<std::size_t>(layers) * kKvHeads * kHeadDim, value);
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    return path;
}

ninfer::EngineOptions options(const char* artifact, ninfer::KvCacheStorage kv, std::string means,
                              bool mtp = false, bool graphs = true) {
    ninfer::EngineOptions o;
    o.artifact_path                    = artifact;
    o.max_context                      = 2048;
    o.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(2048);
    o.prefill_chunk                    = 512;
    o.enable_vision                    = false;
    o.max_concurrency                  = 1;
    o.max_pending_requests             = 1;
    o.use_cuda_graph                   = graphs;
    o.context_cache.device_state_slots = 2;
    o.kv_cache                         = kv;
    o.kv_value_means                   = std::move(means);
    if (mtp) {
        o.speculative.backend       = ninfer::SpeculativeBackend::Mtp;
        o.speculative.draft_tokens  = 3;
        o.speculative.proposal_head = ninfer::ProposalHead::Optimized;
    }
    return o;
}

ninfer::PromptInput prompt(const std::string& text) {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
    input.messages.push_back(std::move(user));
    return input;
}

std::vector<ninfer::TokenId> run(ninfer::Engine& engine, std::uint32_t tokens = 48) {
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    return engine.generate(engine.prepare(prompt(kPrompt)), request).generated_token_ids;
}

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

bool notes_mention(const ninfer::LoadSummary& load, const std::string& text) {
    for (const std::string& note : load.notes) {
        if (note.find(text) != std::string::npos) { return true; }
    }
    return false;
}

template <class Construct>
bool refuses(Construct&& construct) {
    try {
        construct();
    } catch (const std::invalid_argument& error) {
        std::cout << "refused as expected: " << error.what() << '\n';
        return true;
    }
    return false;
}

int zero_scenario(const char* artifact, const fs::path& zero) {
    int failures = 0;
    for (const bool mtp : {false, true}) {
        const char* label = mtp ? " under MTP" : "";
        std::vector<ninfer::TokenId> plain;
        {
            ninfer::Engine engine(
                options(artifact, ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value, "off", mtp));
            failures += check(engine.load_summary().kv_value_means_digest.empty(),
                              "an uncentred Engine reported a means digest");
            plain = run(engine);
        }
        ninfer::Engine engine(options(artifact, ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value,
                                      zero.string(), mtp));
        const ninfer::LoadSummary load = engine.load_summary();
        failures += check(!load.kv_value_means_digest.empty(),
                          std::string("a centred Engine reported no means digest") + label);
        failures += check(notes_mention(load, "KV value centring: 16 attention layers"),
                          std::string("the startup notes do not report the centring") + label);
        failures += check(run(engine) == plain,
                          std::string("zero means changed the greedy tokens") + label);
    }
    return failures;
}

int bundled_scenario(const char* artifact) {
    int failures = 0;
    std::vector<ninfer::TokenId> graphed;
    std::string digest;
    {
        ninfer::Engine engine(
            options(artifact, ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value, "auto"));
        const ninfer::LoadSummary load = engine.load_summary();
        digest                         = load.kv_value_means_digest;
        failures += check(!digest.empty(), "auto found no bundled means for the artifact");
        failures += check(notes_mention(load, "bundled qwen3.8-27b"),
                          "the startup notes do not name the bundled means");
        failures += check(engine.memory_summary().kv_value_centred_layers == kLayers,
                          "the memory summary does not report 16 centred layers");
        graphed = run(engine);
    }
    {
        ninfer::Engine engine(options(artifact, ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value,
                                      "auto", false, false));
        failures += check(engine.load_summary().kv_value_means_digest == digest,
                          "the bundled means digest changed between Engines");
        failures += check(run(engine) == graphed,
                          "centred tokens differ between CUDA graphs on and off");
    }
    {
        ninfer::Engine engine(options(artifact, ninfer::KvCacheStorage::Int8Group64, "auto"));
        failures += check(engine.load_summary().kv_value_means_digest.empty(),
                          "an int8 cache was centred");
    }
    return failures;
}

int refusal_scenario(const char* artifact, const TempDir& dir) {
    int failures = 0;
    const fs::path wrong = write_means(dir.path / "wrong.kvmeans", kLayers - 1, 0.0F);
    failures += check(refuses([&] {
                          ninfer::Engine engine(options(
                              artifact, ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value,
                              wrong.string()));
                      }),
                      "a means file of another geometry was accepted");
    failures += check(refuses([&] {
                          ninfer::EngineOptions o =
                              options(artifact, ninfer::KvCacheStorage::BFloat16, wrong.string());
                          o.purpose                = ninfer::EnginePurpose::CausalScoring;
                          o.kv_value_means_capture = (dir.path / "never.kvmeans").string();
                          ninfer::Engine engine(std::move(o));
                      }),
                      "a capture beside a means file was accepted");
    return failures;
}

int capture_scenario(const char* artifact, const TempDir& dir) {
    int failures         = 0;
    const fs::path path  = dir.path / "captured.kvmeans";
    ninfer::EngineOptions o = options(artifact, ninfer::KvCacheStorage::BFloat16, "auto");
    o.purpose                = ninfer::EnginePurpose::CausalScoring;
    o.kv_value_means_capture = path.string();
    ninfer::Engine engine(std::move(o));
    failures += check(engine.load_summary().kv_value_means_digest.empty(),
                      "a capturing Engine centred its cache");
    std::vector<ninfer::TokenId> tokens = engine.tokenize_text(kPrompt + " " + kPrompt);
    const std::size_t scored            = tokens.size();
    (void)engine.score_tokens(tokens, 1);
    std::ifstream in(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::size_t values = static_cast<std::size_t>(kLayers) * kKvHeads * kHeadDim;
    failures += check(bytes.size() == 32 + values * sizeof(float),
                      "the captured means file has the wrong size");
    if (bytes.size() != 32 + values * sizeof(float)) { return failures + 1; }
    failures += check(std::memcmp(bytes.data(), "NKVMEAN1", 8) == 0,
                      "the captured means file has no header");
    std::uint32_t geometry[3];
    std::memcpy(geometry, bytes.data() + 8, sizeof(geometry));
    failures += check(geometry[0] == kLayers && geometry[1] == kKvHeads && geometry[2] == kHeadDim,
                      "the captured means file has the wrong geometry");
    std::uint64_t counted = 0;
    std::memcpy(&counted, bytes.data() + 24, sizeof(counted));
    // Causal scoring prefills every token but the last (the last only has a target).
    failures += check(counted == scored - 1, "the capture counted " + std::to_string(counted) +
                                                 " tokens, expected " + std::to_string(scored - 1));
    std::vector<float> means(values);
    std::memcpy(means.data(), bytes.data() + 32, values * sizeof(float));
    bool finite  = true;
    bool nonzero = false;
    for (const float m : means) {
        finite  = finite && std::isfinite(m);
        nonzero = nonzero || m != 0.0F;
    }
    failures += check(finite && nonzero, "the captured means are not finite and nonzero");
    return failures;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    int failures = 0;
    try {
        const TempDir dir;
        const fs::path zero = write_means(dir.path / "zero.kvmeans", kLayers, 0.0F);
        failures += zero_scenario(artifact, zero);
        failures += bundled_scenario(artifact);
        failures += refusal_scenario(artifact, dir);
        failures += capture_scenario(artifact, dir);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "value centring real: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
