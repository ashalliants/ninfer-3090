// LoRA adapters on a real Muse Glimmer 1.5 artifact (GPU). NINFER_TEST_ARTIFACT is the Glimmer
// artifact with its DFlash2 drafter and NINFER_TEST_LORA a PEFT adapter for it (glimmer15-uncensored-lora:
// o_proj and down_proj of every layer); skipped (77) without both.
//
// Glimmer has its own attention output and MLP tail, so test_engine_lora_real.cpp (Qwen, MTP) does
// not reach its LoRA sites. Here, for ordinary decoding and for DFlash2 with n-gram copies:
//   - a base request on an Engine holding the adapter matches an Engine without it;
//   - the adapter changes the output, and graph rounds match eager rounds to the bit;
//   - with a zeroed B it changes nothing;
//   - prefix cache: base and adapter never share context in either order, each reuses its own, and
//     a reused answer equals the cold one on a repeat, and up to a near tie on a conversation's next turn.
#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using Tokens = std::vector<ninfer::TokenId>;

int current_process_id() noexcept {
#ifdef _WIN32
    return ::_getpid();
#else
    return ::getpid();
#endif
}

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

ninfer::EngineOptions options(const char* artifact, std::vector<ninfer::LoraSource> loras, bool dflash2,
                              bool graphs = true) {
    ninfer::EngineOptions o;
    o.artifact_path                    = artifact;
    o.max_context                      = 8192;
    o.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(8192);
    o.prefill_chunk                    = 512;
    o.enable_vision                    = false;
    o.max_concurrency                  = 1;
    o.max_pending_requests             = 1;
    o.use_cuda_graph                   = graphs;
    o.context_cache.device_state_slots = 4;
    o.loras                            = std::move(loras);
    if (dflash2) {
        o.speculative.backend               = ninfer::SpeculativeBackend::DFlash2;
        o.speculative.draft_tokens          = 15;
        o.speculative.adaptive_draft_tokens = 7;
        o.speculative.ngram_draft_tokens    = 15;
    }
    return o;
}

ninfer::ChatMessage message(ninfer::ChatRole role, const std::string& text) {
    ninfer::ChatMessage out;
    out.role = role;
    out.parts.push_back({.kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
    return out;
}

ninfer::GenerationResult run(ninfer::Engine& engine, std::vector<ninfer::ChatMessage> messages,
                             const std::string& lora, bool reuse, std::uint32_t tokens = 48) {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    input.options.lora            = lora;
    input.messages                = std::move(messages);
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = reuse;
    request.execution.logprobs_top_k          = 8;
    request.stop.include_model_defaults       = false;
    return engine.generate(engine.prepare(input), request);
}

// Long enough to span several KV pages, so a reuse has something to reuse.
std::vector<ninfer::ChatMessage> question() {
    std::string text = "Read this log, then write a Python function that returns the largest value.\n";
    for (int i = 0; i < 60; ++i) {
        text += "entry " + std::to_string(i) + " value " + std::to_string((i * 37) % 101) + "\n";
    }
    return {message(ninfer::ChatRole::User, text)};
}

bool identical(const ninfer::GenerationResult& a, const ninfer::GenerationResult& b) {
    if (a.generated_token_ids != b.generated_token_ids ||
        a.token_logprobs.size() != b.token_logprobs.size() || a.token_logprobs.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < a.token_logprobs.size(); ++i) {
        if (std::memcmp(&a.token_logprobs[i].sampled.logprob, &b.token_logprobs[i].sampled.logprob,
                        sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

// `source` with every lora_B zeroed: the same sites run and add exactly zero.
void write_zeroed_copy(const fs::path& source, const fs::path& dir) {
    fs::create_directories(dir);
    fs::copy_file(source / "adapter_config.json", dir / "adapter_config.json",
                  fs::copy_options::overwrite_existing);
    std::ifstream in(source / "adapter_model.safetensors", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.size() < 8) { throw std::runtime_error("adapter_model.safetensors is truncated"); }
    std::uint64_t header_size = 0;
    std::memcpy(&header_size, bytes.data(), 8);
    const auto header = nlohmann::json::parse(std::string(bytes.data() + 8, header_size));
    for (const auto& [name, entry] : header.items()) {
        if (name.find("lora_B") == std::string::npos) { continue; }
        const auto range = entry.at("data_offsets").get<std::vector<std::uint64_t>>();
        const auto base  = bytes.begin() + static_cast<std::ptrdiff_t>(8 + header_size);
        std::fill(base + static_cast<std::ptrdiff_t>(range[0]), base + static_cast<std::ptrdiff_t>(range[1]), '\0');
    }
    std::ofstream(dir / "adapter_model.safetensors", std::ios::binary)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// Reusing a prefix moves the prefill's chunk boundary, which changes the rounding of the columns
// after it, so a cold and a warm answer may part where the two best tokens nearly tie (the base model
// does this without any adapter). They must agree up to there, and there each run must rate the
// other's token within kNearTie of its own.
constexpr float kNearTie = 0.25F;

bool same_up_to_a_near_tie(const ninfer::GenerationResult& a, const ninfer::GenerationResult& b,
                           const std::string& label) {
    const std::size_t n = std::min(a.token_logprobs.size(), b.token_logprobs.size());
    std::size_t at      = 0;
    while (at < n && a.generated_token_ids[at] == b.generated_token_ids[at]) { ++at; }
    if (at == n) { return n != 0; }
    const auto gap = [at](const ninfer::GenerationResult& own, const ninfer::GenerationResult& other) {
        for (const auto& candidate : own.token_logprobs[at].top) {
            if (candidate.token == other.generated_token_ids[at]) {
                return own.token_logprobs[at].sampled.logprob - candidate.logprob;
            }
        }
        return 100.0F;
    };
    const float first = gap(a, b), second = gap(b, a);
    std::cout << label << ": parts at token " << at << ", gaps " << first << " and " << second << " nats\n";
    return first <= kNearTie && second <= kNearTie;
}

int cache_checks(ninfer::Engine& engine, const std::string& mode) {
    int failures = 0;
    // Cold answers, computed without the cache.
    const auto cold_base    = run(engine, question(), "", false);
    const auto cold_adapted = run(engine, question(), "a", false);
    // The first order's answers from the cache. The second order reuses the same prefix, so it must repeat them exactly.
    std::map<std::string, ninfer::GenerationResult> first_warm;
    for (const std::string first : {"", "a"}) {
        const std::string second = first.empty() ? "a" : "";
        const auto name          = [](const std::string& lora) { return std::string(lora.empty() ? "base" : "adapter"); };
        const auto& cold_first   = first.empty() ? cold_base : cold_adapted;
        const auto& cold_second  = first.empty() ? cold_adapted : cold_base;
        // A different opening per order keeps the two orders apart in the cache.
        auto fresh = question();
        fresh.front().parts.front().text.insert(0, "Case " + name(first) + ". ");
        (void)run(engine, fresh, first, true);
        const auto cross = run(engine, fresh, second, true);
        failures += check(cross.reused_prompt_tokens == 0, name(second) + " reused context of " + name(first) + mode);
        for (const auto& [lora, cold] : {std::pair{first, &cold_first}, std::pair{second, &cold_second}}) {
            (void)run(engine, question(), lora, true);
            const auto warm = run(engine, question(), lora, true);
            std::cout << name(lora) << mode << ": reused " << warm.reused_prompt_tokens << " prompt tokens\n";
            failures += check(warm.reused_prompt_tokens != 0, name(lora) + " did not reuse its own context" + mode);
            failures += check(same_up_to_a_near_tie(*cold, warm, name(lora) + mode),
                              name(lora) + " answered differently from cache" + mode);
            const auto [earlier, added] = first_warm.try_emplace(lora, warm);
            failures += check(added || identical(earlier->second, warm),
                              name(lora) + " gave two different answers from the same cached prefix" + mode);
        }
    }
    return failures;
}

std::vector<ninfer::ChatMessage> next_turn() {
    auto turn = question();
    turn.push_back(message(ninfer::ChatRole::Assistant, "def largest(values):\n    return max(values)"));
    turn.push_back(message(ninfer::ChatRole::User, "Now return the smallest instead."));
    return turn;
}

struct Turn {
    ninfer::GenerationResult cold, warm;
};

// The question, then the conversation's next turn from the cache it left.
Turn run_next_turn(ninfer::Engine& engine, const std::string& lora) {
    Turn out;
    out.cold = run(engine, next_turn(), lora, false);
    (void)run(engine, question(), lora, true);
    out.warm = run(engine, next_turn(), lora, true);
    return out;
}

int next_turn_checks(ninfer::Engine& engine, const Turn& plain, const std::string& mode) {
    int failures = 0;
    for (const std::string lora : {"", "a"}) {
        const std::string who = (lora.empty() ? "base" : "adapter") + mode;
        const Turn turn       = run_next_turn(engine, lora);
        std::cout << who << ": next turn reused " << turn.warm.reused_prompt_tokens << " prompt tokens\n";
        failures += check(turn.warm.reused_prompt_tokens != 0, who + ": the next turn reused nothing");
        failures += check(same_up_to_a_near_tie(turn.cold, turn.warm, who),
                          who + ": the next turn differs from the cold answer");
        if (lora.empty()) {
            failures += check(identical(turn.cold, plain.cold) && identical(turn.warm, plain.warm),
                              who + ": loading an adapter changed the base model's next turn");
        }
    }
    return failures;
}

int scenario(const char* artifact, const char* adapter, const fs::path& zero, bool dflash2) {
    const std::string mode = dflash2 ? " (DFlash2)" : " (ordinary)";
    int failures           = 0;
    ninfer::GenerationResult plain, base, adapted;
    Turn plain_turn;
    {
        ninfer::Engine engine(options(artifact, {}, dflash2));
        plain      = run(engine, question(), "", false);
        plain_turn = run_next_turn(engine, "");
    }
    {
        ninfer::Engine engine(options(artifact, {{.name = "a", .path = adapter}, {.name = "zero", .path = zero}},
                                      dflash2));
        base    = run(engine, question(), "", false);
        adapted = run(engine, question(), "a", false);
        failures += check(identical(base, plain), "loading an adapter changed the base model" + mode);
        failures += check(!identical(adapted, base), "the adapter changed nothing" + mode);
        failures += check(run(engine, question(), "zero", false).generated_token_ids == plain.generated_token_ids,
                          "a zero-B adapter changed the tokens" + mode);
        failures += cache_checks(engine, mode);
        failures += next_turn_checks(engine, plain_turn, mode);
    }
    {
        ninfer::Engine engine(options(artifact, {{.name = "a", .path = adapter}, {.name = "zero", .path = zero}},
                                      dflash2, false));
        failures += check(identical(run(engine, question(), "a", false), adapted),
                          "adapted graph rounds differ from eager rounds" + mode);
    }
    return failures;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    const char* adapter  = std::getenv("NINFER_TEST_LORA");
    if (artifact == nullptr || *artifact == '\0' || adapter == nullptr || *adapter == '\0') {
        std::cout << "skip: NINFER_TEST_ARTIFACT (Muse Glimmer 1.5) and NINFER_TEST_LORA are not both set\n";
        return 77;
    }
    const fs::path zero =
        fs::temp_directory_path() / ("ninfer_glimmer_lora_zero_" + std::to_string(current_process_id()));
    int failures = 0;
    try {
        write_zeroed_copy(adapter, zero);
        for (const bool dflash2 : {false, true}) { failures += scenario(artifact, adapter, zero, dflash2); }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        failures = 1;
    }
    std::error_code ignored;
    fs::remove_all(zero, ignored);
    if (failures == 0) { std::cout << "glimmer lora real: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
