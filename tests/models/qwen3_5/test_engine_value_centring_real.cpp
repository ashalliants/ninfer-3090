// KV value centring on the real dense model (GPU). NINFER_TEST_ARTIFACT is a Qwen3.8-27B artifact;
// skipped (77) without it.
//
//   wiring     A centred rk4v4 cache, with zero means and with the bundled ones, scores a text like a
//              BF16 cache does on the prefill, decode and verify routes: every write of the text
//              cache and every read of the output goes through the mapping.
//   transform  The same with a KV transform (execution/kv_transform.h) whose matrices are not symmetric, and
//              CUDA graphs on and off give the same tokens with MTP.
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

const std::string kScoredText =
    "Lighthouses were built on rocky coasts because ships could not see the rocks at night or in "
    "fog. A keeper lived in the tower, trimmed the lamp, wound the clockwork that turned the lens "
    "and wrote down the weather. In the twentieth century electric lamps, automatic fog signals "
    "and radio beacons did that work without anyone there, and satellite navigation later told "
    "every ship its own position. Many of the towers are still lit, but few people live in them.";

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

// A KV transform file with exact inverses that no transpose or swapped kind would pass: K = V = I + E, where E
// adds half of each odd coordinate to the even one before it, so the query takes I - E^T and the output I - E.
fs::path write_transform(const fs::path& path) {
    enum { kQuery, kKey, kValue, kOutput };
    constexpr std::size_t kMatrix = std::size_t{kHeadDim} * kHeadDim;
    const std::size_t heads       = std::size_t{kLayers} * 4 * kKvHeads;
    std::vector<std::uint16_t> matrices(heads * kMatrix);
    std::vector<float> offsets(heads * kHeadDim);
    for (std::size_t head = 0; head < heads; ++head) {
        const auto kind = head / kKvHeads % 4;
        for (std::size_t i = 0; i < kHeadDim; ++i) {
            matrices[head * kMatrix + i * kHeadDim + i] = 0x3f80; // 1
            offsets[head * kHeadDim + i] =
                kind == kQuery ? 0.0F : kind == kOutput ? 0.25F : i % 2 == 0 ? -0.375F : -0.25F;
            if (i % 2 != 0) { continue; }
            const std::size_t row = kind == kQuery ? i + 1 : i, column = kind == kQuery ? i : i + 1;
            matrices[head * kMatrix + row * kHeadDim + column] =
                kind == kKey || kind == kValue ? 0x3f00 : 0xbf00; // +-0.5
        }
    }
    std::ofstream out(path, std::ios::binary);
    out.write("NKVBASE1", 8);
    for (const std::uint32_t value : {kLayers, kKvHeads, kHeadDim, 0U, 1U, 0U}) { put_u32(out, value); }
    out.write(reinterpret_cast<const char*>(matrices.data()), static_cast<std::streamsize>(matrices.size() * 2));
    out.write(reinterpret_cast<const char*>(offsets.data()), static_cast<std::streamsize>(offsets.size() * 4));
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

// The scores of `tokens` by every way the text layers run: the prefill pass, the decode step, and
// the speculative verify forward.
std::vector<std::vector<float>> scores(const char* artifact, ninfer::KvCacheStorage kv,
                                       const std::string& means, int& failures) {
    constexpr std::uint32_t kWindow = 4;
    ninfer::EngineOptions o         = options(artifact, kv, means);
    o.purpose                       = ninfer::EnginePurpose::CausalScoring;
    o.scoring_decode_window         = kWindow;
    ninfer::Engine engine(std::move(o));
    const ninfer::LoadSummary load = engine.load_summary();
    const bool centred             = means != "off";
    failures += check(load.kv_value_means_digest.empty() != centred,
                      "the means digest does not say whether the cache is centred");
    failures += check((notes_mention(load, "KV value centring: 16 attention layers") ||
                       notes_mention(load, "KV transform: 16 attention layers")) == centred,
                      "the startup notes do not say whether the cache is centred");
    const std::vector<ninfer::TokenId> tokens = engine.tokenize_text(kScoredText);
    using Phase = ninfer::ScoringOptions::Phase;
    std::vector<std::vector<float>> out;
    for (const ninfer::ScoringOptions& route :
         {ninfer::ScoringOptions{Phase::Prefill, 1}, ninfer::ScoringOptions{Phase::Decode, 1},
          ninfer::ScoringOptions{Phase::Decode, static_cast<int>(kWindow)}}) {
        out.push_back(engine.score_tokens(tokens, 16, route, nullptr));
    }
    return out;
}

// A centred rk4v4 cache scores like a full-size one, on every route and with any means: the
// stored values and the output are mapped by exact inverses, so a write or a read that missed the
// mapping would score nonsense, not differ by a rounding.
int wiring_scenario(const char* artifact, const fs::path& zero, const fs::path& transform) {
    int failures        = 0;
    const auto expected = scores(artifact, ninfer::KvCacheStorage::BFloat16, "off", failures);
    for (const std::string& means : {zero.string(), std::string("auto"), transform.string()}) {
        const auto got = scores(artifact, ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value, means,
                                failures);
        for (std::size_t route = 0; route < expected.size(); ++route) {
            double error = 0.0;
            for (std::size_t i = 0; i < expected[route].size(); ++i) {
                error += std::abs(got[route][i] - expected[route][i]);
            }
            error /= static_cast<double>(expected[route].size());
            std::cout << "route " << route << ", means " << means << ": mean |dlogp| " << error
                      << '\n';
            failures += check(error < 0.15, "a centred cache scores unlike a full-size one");
        }
    }
    return failures;
}

int transform_scenario(const char* artifact, const fs::path& transform) {
    constexpr auto kRk4v4 = ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value;
    // One Engine at a time: the card holds one copy of the weights.
    const auto generate = [&](bool graphs) {
        ninfer::Engine engine(options(artifact, kRk4v4, transform.string(), true, graphs));
        return run(engine);
    };
    const auto tokens = generate(true);
    return check(!tokens.empty() && generate(false) == tokens,
                 "transformed tokens differ between CUDA graphs on and off");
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
        const fs::path transform = write_transform(dir.path / "sheared.kvbasis");
        failures += wiring_scenario(artifact, zero, transform);
        failures += transform_scenario(artifact, transform);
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
