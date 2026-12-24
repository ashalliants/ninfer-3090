// N-gram copy rounds beside DFlash2 or MTP on the real artifact.
//
//   copy        "return this file exactly": with the file in the prompt, and only as a `cat -n`
//               numbered tool result (so only its de-numbered source can match), the output equals
//               non-speculative greedy output token for token, with CUDA Graphs on and off, and
//               copies were accepted
//   lifecycle   a stop token inside a copy round, an output budget ending mid-copy and a
//               cancellation mid-copy each leave a prefix of that output; the Engine then
//               reproduces it whole
//   restore     a follow-up turn bound from its retained session copies again and matches the same
//               turn prefilled from scratch, and so does one restored from the context store after
//               an Engine restart
//   constrained a JSON-schema answer copying a JSON record from a tool result equals
//               non-speculative greedy output under the same schema, reproduces the record's
//               strings, accepted copies, and the record's number, which the schema makes a
//               string, never leaks
//   lanes       two lanes, one copying the file while the other writes free text: the copying lane
//               equals non-speculative greedy output (its copies verified beside the other lane's
//               draft-model proposal, at the copy width), and the other lane is a valid, varied
//               answer of its own (cross-lane identity with one lane is not required)
//   preemption  two copying lanes in a KV capacity that cannot hold both to the end: a lane is
//               paused while copying and resumed from its snapshot, and again without Host memory
//               by replay, and both outputs still equal non-speculative greedy output
//
// Arguments: [mtp] [kv-dtype (default rk4v4)]. `mtp` drafts with MTP instead of DFlash2 and runs the
// one-lane cases only: MTP copies need one lane.
#include "ninfer/kv_format.h"
#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// A realistic source file with enough distinct lines that the model has to copy it.
std::string source_file() {
    std::ostringstream out;
    out << "#include \"pump/controller.h\"\n\n#include <algorithm>\n#include <cstdint>\n\n"
        << "namespace plant::pump {\n\n";
    const char* names[] = {"inlet",  "outlet", "bypass", "drain",  "relief",
                           "intake", "filter", "return", "header", "spare"};
    for (int i = 0; i < 10; ++i) {
        out << "// Reads the " << names[i] << " sensor and clamps it to its rated range.\n"
            << "double read_" << names[i] << "_pressure(const Controller& controller) {\n"
            << "    const double raw = controller.sensor(" << i * 3 + 1 << ").sample();\n"
            << "    return std::clamp(raw * " << 0.25 * (i + 1) << ", " << 10 * i << ".0, "
            << 400 + 35 * i << ".0);\n"
            << "}\n\n";
    }
    out << "} // namespace plant::pump\n";
    return out.str();
}

// The `cat -n` layout an agent's Read tool returns.
std::string numbered(const std::string& text) {
    std::ostringstream out;
    std::istringstream in(text);
    std::string line;
    int number = 0;
    while (std::getline(in, line)) {
        std::string label = std::to_string(++number);
        out << std::string(6 - label.size(), ' ') << label << '\t' << line << '\n';
    }
    return out.str();
}

ninfer::ChatMessage message(ninfer::ChatRole role, std::string text) {
    ninfer::ChatMessage result;
    result.role = role;
    result.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    return result;
}

constexpr const char* kReturnFile =
    "Return the file exactly as it is: no commentary, no code fences and no line numbers.";

ninfer::PromptInput copy_prompt(bool numbered_tool_result) {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    if (numbered_tool_result) {
        input.messages.push_back(
            message(ninfer::ChatRole::User, std::string("Read src/pump/pressure.cpp. ") + kReturnFile));
        input.messages.push_back(message(ninfer::ChatRole::Tool, numbered(source_file())));
    } else {
        input.messages.push_back(message(ninfer::ChatRole::User,
                                         "Here is src/pump/pressure.cpp:\n\n" + source_file() +
                                             "\n" + kReturnFile));
    }
    return input;
}

ninfer::RequestOptions greedy(std::uint32_t tokens, bool reuse = false) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    return options;
}

// `backend` drafts beside the copies; None decodes without speculation, for the reference outputs.
ninfer::EngineOptions engine_options(const char* artifact, ninfer::KvCacheStorage kv,
                                     ninfer::SpeculativeBackend backend, bool graph, std::uint32_t lanes = 1,
                                     std::uint32_t capacity = 8192) {
    ninfer::EngineOptions options;
    options.artifact_path   = artifact;
    options.max_context     = std::min<std::uint32_t>(capacity, 8192);
    options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(capacity);
    options.prefill_chunk   = 2048;
    options.max_concurrency = lanes;
    options.kv_cache        = kv;
    options.use_cuda_graph  = graph;
    if (backend != ninfer::SpeculativeBackend::None) {
        options.speculative.backend            = backend;
        options.speculative.draft_tokens       = backend == ninfer::SpeculativeBackend::Mtp ? 3 : 7;
        options.speculative.proposal_head      = ninfer::ProposalHead::Optimized;
        options.speculative.ngram_draft_tokens = 15;
    }
    return options;
}

std::size_t first_divergence(const std::vector<ninfer::TokenId>& a,
                             const std::vector<ninfer::TokenId>& b) {
    std::size_t index = 0;
    while (index < a.size() && index < b.size() && a[index] == b[index]) { ++index; }
    return index;
}

void require_same(const ninfer::GenerationResult& got, const std::vector<ninfer::TokenId>& expected,
                  const std::string& label) {
    const std::size_t at = first_divergence(got.generated_token_ids, expected);
    require(at == expected.size() && got.generated_token_ids.size() == expected.size(),
            label + ": output diverges from non-speculative greedy at token " + std::to_string(at) +
                " of " + std::to_string(expected.size()));
}

void require_prefix(const ninfer::GenerationResult& got,
                    const std::vector<ninfer::TokenId>& expected, const std::string& label) {
    require(got.generated_token_ids.size() <= expected.size() &&
                first_divergence(got.generated_token_ids, expected) ==
                    got.generated_token_ids.size(),
            label + ": output is not a prefix of the uninterrupted output");
}

// Requests cancellation once some content has been published.
class CancelAfter final : public ninfer::OutputSink {
public:
    explicit CancelAfter(std::size_t bytes) : bytes_(bytes) {}
    void start(ninfer::GenerationStart) override {}
    void progress(ninfer::PromptProgress) override {}
    void timing(ninfer::GenerationTimingObservation) override {}
    void publish(ninfer::OutputDelta delta) override {
        seen_ += delta.text.size();
        if (seen_ >= bytes_) { requested_ = true; }
    }
    [[nodiscard]] bool requested() const { return requested_.load(); }

private:
    std::size_t bytes_ = 0;
    std::size_t seen_  = 0;
    std::atomic<bool> requested_{false};
};

// A tool result holding a JSON record, which the answer returns under a schema. The record is
// serialized compactly in the schema's property order, so the answer can copy it run by run. The
// grammar licenses any layout of the same value (insignificant whitespace, runs of at most 32), so
// a copy is no longer forced to be compact; this fixture is the layout most likely to be copied.
nlohmann::ordered_json pump_record() {
    return nlohmann::ordered_json{
        {"name", "inlet pump"},
        {"pressure", 101325},
        {"unit", "Pa"},
        {"serial", "PX-4471-B"},
        {"location", "north header, bay 7"},
        {"maintenance",
         "replace the shaft seal and check the impeller clearance against the drawing, then flush "
         "the suction line, torque the casing bolts in a star pattern to the value on the "
         "nameplate, refit the coupling guard, run the pump for ten minutes at half speed while "
         "watching the seal for drips, and record the discharge pressure, the motor current and "
         "the bearing temperature in the maintenance log before handing the unit back to "
         "operations"}};
}

ninfer::PromptInput constrained_prompt() {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back(message(
        ninfer::ChatRole::User,
        "Read the pump record and return it as JSON with the same keys and values."));
    input.messages.push_back(message(ninfer::ChatRole::Tool, pump_record().dump()));
    return input;
}

ninfer::RequestOptions constrained_options() {
    auto options = greedy(512);
    // Every property is a string in the record's order. "pressure" is a bare number in the record,
    // so a copy proposes a token the grammar rejects there.
    nlohmann::ordered_json properties = nlohmann::ordered_json::object();
    nlohmann::ordered_json required   = nlohmann::ordered_json::array();
    const nlohmann::ordered_json record = pump_record();
    for (const auto& item : record.items()) {
        properties[item.key()] = {{"type", "string"}};
        required.push_back(item.key());
    }
    options.constraint = ninfer::OutputConstraint::json_schema(
        nlohmann::ordered_json{{"type", "object"},
                               {"properties", properties},
                               {"required", required},
                               {"additionalProperties", false}}
            .dump());
    return options;
}

struct Reference {
    std::vector<ninfer::TokenId> plain;
    std::vector<ninfer::TokenId> numbered;
    std::vector<ninfer::TokenId> constrained;
};

Reference reference_outputs(const char* artifact, ninfer::KvCacheStorage kv, std::uint32_t budget) {
    ninfer::Engine engine(engine_options(artifact, kv, ninfer::SpeculativeBackend::None, true));
    Reference reference;
    reference.plain = engine.generate(engine.prepare(copy_prompt(false)), greedy(budget))
                          .generated_token_ids;
    reference.numbered = engine.generate(engine.prepare(copy_prompt(true)), greedy(budget))
                             .generated_token_ids;
    reference.constrained =
        engine.generate(engine.prepare(constrained_prompt()), constrained_options())
            .generated_token_ids;
    return reference;
}

void check_copies(ninfer::Engine& engine, const Reference& reference, std::uint32_t budget,
                  const std::string& label) {
    for (const bool numbered_source : {false, true}) {
        const std::string name = label + (numbered_source ? " numbered" : " plain");
        const auto& expected   = numbered_source ? reference.numbered : reference.plain;
        const auto result =
            engine.generate(engine.prepare(copy_prompt(numbered_source)), greedy(budget));
        require_same(result, expected, name);
        require(result.speculative.ngram_draft_tokens == 15 &&
                    result.speculative.ngram_accepted_tokens > 0 &&
                    result.speculative.ngram_rounds <= result.speculative.rounds &&
                    result.speculative.ngram_accepted_tokens <=
                        result.speculative.accepted_tokens,
                name + ": no copy was accepted, or the copy counters are not a subset");
        std::cout << name << ": " << expected.size() << " tokens, rounds "
                  << result.speculative.rounds << ", copy rounds "
                  << result.speculative.ngram_rounds << ", copies accepted "
                  << result.speculative.ngram_accepted_tokens << '/'
                  << result.speculative.ngram_drafted_tokens << '\n';
    }
}

void check_lifecycle(ninfer::Engine& engine, const Reference& reference, std::uint32_t budget,
                     const auto& prepare) {
    const auto& expected = reference.plain;
    require(expected.size() > 80, "reference copy is too short for the lifecycle cases");
    // A stop token deep inside the copy: the first occurrence of a token not seen before it.
    std::optional<std::size_t> stop_at;
    for (std::size_t i = 60; i < expected.size() && !stop_at; ++i) {
        if (std::find(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(i),
                      expected[i]) == expected.begin() + static_cast<std::ptrdiff_t>(i)) {
            stop_at = i;
        }
    }
    require(stop_at.has_value(), "no unique token to stop at");
    auto stopping = greedy(budget);
    stopping.stop.token_ids.push_back(expected[*stop_at]);
    const auto stopped = engine.generate(prepare(), stopping);
    require(stopped.finish_reason == ninfer::FinishReason::StopToken &&
                stopped.generated_token_ids.size() == *stop_at + 1,
            "a stop token inside a copy did not end the output at that token");
    require_prefix(stopped, expected, "stop token");

    for (const std::uint32_t limit : {37U, 61U}) {
        const auto limited = engine.generate(prepare(), greedy(limit));
        require(limited.finish_reason == ninfer::FinishReason::OutputLimit &&
                    limited.generated_token_ids.size() == limit,
                "an output budget ending mid-copy was not honored");
        require_prefix(limited, expected, "output budget " + std::to_string(limit));
    }

    CancelAfter sink(120);
    const auto cancelled =
        engine.generate(prepare(), greedy(budget), &sink,
                        ninfer::CancellationView([&sink] { return sink.requested(); }));
    require(cancelled.finish_reason == ninfer::FinishReason::Cancelled,
            "cancellation mid-copy did not cancel");
    require_prefix(cancelled, expected, "cancellation");
    const auto after = engine.generate(prepare(), greedy(budget));
    require_same(after, expected, "after cancellation");
    std::cout << "lifecycle: stop at " << *stop_at << ", cancelled after "
              << cancelled.generated_token_ids.size() << " tokens\n";
}

ninfer::PromptInput follow_up(const std::string& reply) {
    ninfer::PromptInput input = copy_prompt(false);
    input.messages.push_back(message(ninfer::ChatRole::Assistant, reply));
    input.messages.push_back(message(
        ninfer::ChatRole::User, "Now return the same file again, exactly as before."));
    input.context_cache.allow_engine_automatic_shared_prefixes = false;
    return input;
}

// A session the context cache retained from the previous turn: the follow-up turn binds from that
// checkpoint instead of prefilling, and its copies come from the prompt's index all the same.
void check_restore(ninfer::Engine& engine, std::uint32_t budget) {
    ninfer::PromptInput first = copy_prompt(false);
    first.context_cache.allow_engine_automatic_shared_prefixes = false;
    const std::string reply = engine.generate(engine.prepare(first), greedy(budget, true)).content;
    const auto restored = engine.generate(engine.prepare(follow_up(reply)), greedy(budget, true));
    require(restored.reused_prompt_tokens > 0,
            "the follow-up turn did not restore its retained session");
    require(restored.speculative.ngram_accepted_tokens > 0, "the restored turn accepted no copies");
    const auto fresh = engine.generate(engine.prepare(follow_up(reply)), greedy(budget));
    require(fresh.reused_prompt_tokens == 0, "the control turn reused a session");
    require_same(restored, fresh.generated_token_ids, "restored copy");
    std::cout << "restore: reused " << restored.reused_prompt_tokens << " tokens, copies accepted "
              << restored.speculative.ngram_accepted_tokens << '\n';
}

// The same follow-up after an Engine restart: the first Engine writes the session to the context
// store at shutdown and a second restores it at start-up. The restored request builds its copy index
// from its own prompt as any other does, copies again and matches the turn prefilled from scratch.
void check_store_restore(const char* artifact, ninfer::KvCacheStorage kv,
                         ninfer::SpeculativeBackend backend, std::uint32_t budget) {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "ninfer-ngram-store-real";
    std::filesystem::remove_all(directory);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } const cleanup{directory};
    auto options = engine_options(artifact, kv, backend, true);
    options.context_cache.host_capacity_bytes = std::size_t{1} << 30U;
    options.context_store.directory           = directory;
    options.context_store.idle_persist        = std::chrono::seconds(0);
    ninfer::PromptInput first = copy_prompt(false);
    first.context_cache.allow_engine_automatic_shared_prefixes = false;
    std::string reply;
    {
        ninfer::Engine engine(options);
        reply = engine.generate(engine.prepare(first), greedy(budget, true)).content;
    }
    ninfer::Engine engine(options);
    require(engine.runtime_stats().context_store_restored == 1,
            "the restarted Engine did not restore the stored session");
    const auto restored = engine.generate(engine.prepare(follow_up(reply)), greedy(budget, true));
    require(restored.reused_prompt_tokens > 0, "the follow-up turn did not use the stored session");
    require(restored.speculative.ngram_accepted_tokens > 0,
            "the turn restored from the store accepted no copies");
    const auto fresh = engine.generate(engine.prepare(follow_up(reply)), greedy(budget));
    require(fresh.reused_prompt_tokens == 0, "the control turn reused a session");
    require_same(restored, fresh.generated_token_ids, "store-restored copy");
    std::cout << "store restore: reused " << restored.reused_prompt_tokens
              << " tokens after a restart, copies accepted "
              << restored.speculative.ngram_accepted_tokens << '/'
              << restored.speculative.ngram_drafted_tokens << '\n';
}

void check_constrained(ninfer::Engine& engine, const Reference& reference) {
    const auto result =
        engine.generate(engine.prepare(constrained_prompt()), constrained_options());
    require_same(result, reference.constrained, "constrained copy");
    const auto parsed = nlohmann::ordered_json::parse(result.content);
    const auto record = pump_record();
    require(parsed.at("pressure").is_string(),
            "the record's bare number leaked into the string the schema requires: " +
                result.content);
    for (const char* key : {"name", "unit", "serial", "location", "maintenance"}) {
        require(parsed.at(key) == record.at(key),
                std::string("the constrained answer did not reproduce the record's ") + key +
                    ": " + result.content);
    }
    require(result.speculative.ngram_rounds > 0 && result.speculative.ngram_accepted_tokens > 0,
            "the constrained answer accepted no copies: " + result.content);
    std::cout << "constrained: " << reference.constrained.size() << " tokens, copy rounds "
              << result.speculative.ngram_rounds << ", copies accepted "
              << result.speculative.ngram_accepted_tokens << '/'
              << result.speculative.ngram_drafted_tokens << ", pressure "
              << parsed.at("pressure").dump() << '\n';
}

// Free text with little to copy, long enough to share every round with the copying lane.
ninfer::PromptInput free_prompt() {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back(message(
        ninfer::ChatRole::User,
        "Write a long, original story about a lighthouse keeper who finds a stranded whale. "
        "Use plain prose with no lists and no headings."));
    return input;
}

// Runs two prepared requests at once and returns their results in order.
std::array<ninfer::GenerationResult, 2> run_pair(ninfer::Engine& engine, ninfer::PromptInput first,
                                                 ninfer::PromptInput second,
                                                 std::array<std::uint32_t, 2> budgets) {
    auto first_handle  = engine.submit(engine.prepare(std::move(first)), greedy(budgets[0]));
    auto second_handle = engine.submit(engine.prepare(std::move(second)), greedy(budgets[1]));
    std::array<ninfer::GenerationResult, 2> results;
    std::exception_ptr error;
    std::thread waiter([&] {
        try {
            results[1] = second_handle.wait();
        } catch (...) { error = std::current_exception(); }
    });
    results[0] = first_handle.wait();
    waiter.join();
    if (error) { std::rethrow_exception(error); }
    return results;
}

// A degenerate answer repeats a few tokens; a varied one uses many distinct ones.
bool varied(const std::vector<ninfer::TokenId>& tokens) {
    std::vector<ninfer::TokenId> distinct = tokens;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    return tokens.size() >= 200 && distinct.size() * 4 >= tokens.size();
}

void check_lanes(const char* artifact, ninfer::KvCacheStorage kv, const Reference& reference,
                 std::uint32_t budget) {
    ninfer::Engine engine(
        engine_options(artifact, kv, ninfer::SpeculativeBackend::DFlash2, true, 2));
    const auto before  = engine.runtime_stats();
    const auto results = run_pair(engine, copy_prompt(false), free_prompt(), {budget, budget});
    const auto after   = engine.runtime_stats();
    const auto& copy   = results[0];
    const auto& prose  = results[1];
    require_same(copy, reference.plain, "copying lane beside a drafting lane");
    require(copy.speculative.ngram_accepted_tokens > 0, "the copying lane accepted no copies");
    require(prose.speculative.rounds > 0 && prose.speculative.ngram_rounds == 0 &&
                varied(prose.generated_token_ids),
            "the free lane copied, did not draft, or degenerated beside the copying lane");
    // Both lanes decoded in the same rounds for most of the copy.
    require(after.decode_row_rounds - before.decode_row_rounds >
                after.decode_rounds - before.decode_rounds + copy.speculative.ngram_rounds / 2,
            "the two lanes rarely shared a round");
    std::cout << "lanes: copy " << copy.generated_token_ids.size() << " tokens, copy rounds "
              << copy.speculative.ngram_rounds << ", copies accepted "
              << copy.speculative.ngram_accepted_tokens << '/'
              << copy.speculative.ngram_drafted_tokens << "; free lane "
              << prose.generated_token_ids.size() << " tokens in " << prose.speculative.rounds
              << " rounds; shared row-rounds " << after.decode_row_rounds - before.decode_row_rounds
              << " of " << after.decode_rounds - before.decode_rounds << " rounds\n";
}

// Each copy request needs its prompt (about 600 and 900 tokens) plus about 700 output tokens; this
// capacity holds both prompts and their first rounds, not both complete requests, so growth pauses
// one of them while it copies. With Host memory the paused lane resumes from its snapshot; without
// it, by replaying its prompt and committed output.
void check_preemption(const char* artifact, ninfer::KvCacheStorage kv, const Reference& reference,
                      bool snapshot) {
    constexpr std::uint32_t kCapacity = 2560;
    constexpr std::uint32_t kBudget   = 1024;
    require(reference.plain.size() < kBudget && reference.numbered.size() < kBudget,
            "the reference copies do not fit the preemption budget");
    auto options =
        engine_options(artifact, kv, ninfer::SpeculativeBackend::DFlash2, true, 2, kCapacity);
    if (!snapshot) {
        options.context_cache.enabled             = false;
        options.context_cache.device_state_slots  = 0;
        options.context_cache.host_capacity_bytes = 0;
    }
    ninfer::Engine engine(options);
    const auto results =
        run_pair(engine, copy_prompt(false), copy_prompt(true), {kBudget, kBudget});
    const std::string label = snapshot ? "snapshot preemption" : "replay preemption";
    require_same(results[0], reference.plain, label + " plain");
    require_same(results[1], reference.numbered, label + " numbered");
    std::uint64_t preemptions = 0;
    std::uint64_t restores    = 0;
    std::uint64_t replays     = 0;
    for (const auto& result : results) {
        preemptions += result.scheduling.preemptions;
        restores += result.scheduling.snapshot_restores + result.scheduling.replay_restores;
        replays += result.scheduling.replay_restores;
        require(result.speculative.ngram_accepted_tokens > 0,
                "a preempted lane accepted no copies");
    }
    require(preemptions != 0 && restores == preemptions && (snapshot || replays == preemptions),
            label +
                ": growth pressure never paused a copying lane, or it was not restored that way");
    std::cout << label << ": " << preemptions << " preemptions, "
              << results[0].scheduling.snapshot_restores + results[1].scheduling.snapshot_restores
              << " snapshot and "
              << results[0].scheduling.replay_restores + results[1].scheduling.replay_restores
              << " replay restores; copies accepted "
              << results[0].speculative.ngram_accepted_tokens << " and "
              << results[1].speculative.ngram_accepted_tokens << '\n';
}

// The standalone path loads the same target twice, with no draft component.
template <class Storage = ninfer::KvCacheStorage>
void check_minicpm_lookup(const char* artifact) {
    if constexpr (!requires { Storage::Int8KeyInt4Value; }) {
        throw std::runtime_error("MiniCPM5 lookup requires K8I4");
    } else {
        constexpr std::uint32_t budget = 192;
        auto options = engine_options(artifact, Storage::Int8KeyInt4Value,
                                      ninfer::SpeculativeBackend::None, true);
        options.prefill_chunk = 256;
        // A rejected JSON copy exposes changes to the attention split at short contexts.
        const auto json = [](ninfer::Engine& engine) {
            auto ids = engine.tokenize_text(
                "We need to list the planets of the solar system as a JSON array of objects "
                "with keys: name, diameter_km, moons, orbital_period_days.\n We must only output JSON.");
            require(ids.size() >= 32, "short JSON lookup fixture");
            ids.resize(32);
            auto request = greedy(128);
            request.stop.include_model_defaults = false;
            request.output.raw = true;
            request.output.preserve_special_tokens = true;
            return engine.generate(engine.prepare_tokens(ids, false), request);
        };
        // Seed the answer with a source suffix so the test exercises copying even
        // if the chat template produces a long reasoning preamble.
        const auto continuation = [](ninfer::Engine& target) {
            const auto file = source_file();
            const auto text = "<|im_start|>user\n" + file + "\n" + kReturnFile +
                              "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" +
                              file.substr(0, file.find("double read_inlet"));
            return target.prepare_tokens(target.tokenize_text(text), false);
        };
        std::vector<ninfer::TokenId> expected_json, expected_chat;
        Reference reference;
        {
            ninfer::Engine plain(options);
            expected_json = json(plain).generated_token_ids;
            expected_chat =
                plain.generate(plain.prepare(copy_prompt(false)), greedy(budget)).generated_token_ids;
            reference.plain = plain.generate(continuation(plain), greedy(budget)).generated_token_ids;
        }
        options.speculative.ngram_draft_tokens = 3;
        ninfer::Engine engine(options);
        require_same(json(engine), expected_json, "MiniCPM5 rejected JSON lookup");
        const auto chat = engine.generate(engine.prepare(copy_prompt(false)), greedy(budget));
        require_same(chat, expected_chat, "MiniCPM5 chat file request");
        const auto copy = engine.generate(continuation(engine), greedy(budget));
        require_same(copy, reference.plain, "MiniCPM5 standalone lookup");
        std::cout << "chat rounds " << chat.speculative.ngram_rounds << ", seeded rounds "
                  << copy.speculative.ngram_rounds << ", accepted "
                  << copy.speculative.ngram_accepted_tokens << '\n';
        const auto& stats = copy.speculative;
        require(stats.enabled && stats.ngram_accepted_tokens > 0 &&
                    stats.drafted_tokens == 3 * stats.ngram_rounds &&
                    stats.rounds == stats.ngram_rounds &&
                    stats.accepted_tokens == stats.ngram_accepted_tokens,
                "MiniCPM5 copy rounds missing or miscounted");
        check_lifecycle(engine, reference, budget, [&] { return continuation(engine); });
        auto sampled                           = greedy(48);
        sampled.execution.sampling.temperature = 0.1F;
        const auto fallback = engine.generate(continuation(engine), sampled);
        require(fallback.speculative.ngram_rounds == 0 && fallback.speculative.fallback_steps > 0,
                "sampled requests must use ordinary decoding");
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        if (argc > 1 && std::string(argv[1]) == "minicpm5") {
            check_minicpm_lookup(artifact);
            return 0;
        }
        const bool mtp     = argc > 1 && std::string(argv[1]) == "mtp";
        const int arg      = mtp ? 2 : 1;
        const auto backend =
            mtp ? ninfer::SpeculativeBackend::Mtp : ninfer::SpeculativeBackend::DFlash2;
        const auto kv      = ninfer::parse_kv_format(argc > arg ? argv[arg] : "rk4v4");
        constexpr std::uint32_t kBudget = 1536;
        const Reference reference       = reference_outputs(artifact, kv, kBudget);
        require(reference.plain.size() > 400 && reference.numbered.size() > 400,
                "the non-speculative reference did not copy the file");
        for (const bool graph : {true, false}) {
            ninfer::Engine engine(engine_options(artifact, kv, backend, graph));
            check_copies(engine, reference, kBudget, graph ? "graphs" : "eager");
            if (graph) {
                check_lifecycle(engine, reference, kBudget,
                                [&] { return engine.prepare(copy_prompt(false)); });
                check_constrained(engine, reference);
                check_restore(engine, kBudget);
            }
        }
        check_store_restore(artifact, kv, backend, kBudget);
        if (!mtp) {
            check_lanes(artifact, kv, reference, kBudget);
            check_preemption(artifact, kv, reference, true);
            check_preemption(artifact, kv, reference, false);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
