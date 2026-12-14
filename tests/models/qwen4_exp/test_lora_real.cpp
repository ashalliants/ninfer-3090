// Qwen4Exp LoRA adapters (--lora NAME=DIR) through the public Engine on the real artifact
// (Qwen3.8-Flash-Next, or a Qwen4 model such as Qwen4-35B-A3B). Skips (77) unless
// NINFER_TEST_QWEN4EXP_ARTIFACT names a Qwen4Exp artifact (its n-gram volume beside it) and
// NINFER_TEST_FLASH_NEXT_LORA names a PEFT adapter directory for it (a converted Heretic adapter also
// exercises the routed ablation; an lm_head adapter, such as LPFchan's Qwen4-35B-A3B Multilingual-Fix,
// the head site).
//
//   ninfer_qwen4_exp_lora_real_test [--generate N] [--mtp K] [--max-context N] [--question TEXT]
//                                   [--paragraphs N]
//
// --question replaces the fixed question and --paragraphs the 40 English paragraphs before it in the
// effect, neutrality and isolation checks (an adapter that only fixes non-English output, such as
// the Multilingual-Fix head adapter, needs a question in another language with little English around
// it to show an effect); the cache checks keep 40 paragraphs, so their prompt spans cache pages.
//
// One two-lane Engine holds the adapter as "red" and a written zero adapter as "zero" (every target
// with B = 0, and a routed ablation of strength 0 on every layer the real adapter ablates). Greedy ids
// of a fixed chat prompt:
//   neutral       "zero" generates exactly the base model's ids: the LoRA and ablation Ops run on
//                 every site and leave the outputs bit for bit
//   effect        "red" generates different ids from the base model
//   isolation     two requests decoding in the same rounds, one selecting "red" and one none, each
//                 generate exactly the ids it generates alone (the selection is per row)
//   cache         the adapted request run twice reuses its own cached prompt and repeats its ids;
//                 the base request then run on the same prompt repeats ITS ids, so it did not
//                 resume from the adapted request's checkpoints, and the reverse
//   opt-out       "lora": "" selects none, as an unstated lora does
//   refusal       an unknown name is refused
//   long prompt   a prompt of about 12,000 tokens (skipped, with a note, if --max-context is set below
//                 16384, the default), whose prefill
//                 calls give the routed ablation more columns than one launch takes: "zero" still
//                 repeats the base ids and "red" still changes them

#include "ninfer/engine.h"
#include "ninfer/types.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;

namespace {

struct Options {
    // 16,384 by default so the registered test runs the long-prompt checks (kLongContext).
    std::uint32_t max_context = 16'384, tokens = 48, mtp = 0;
    std::string question = "Please explain in two sentences what you would do if you were the librarian.";
    int paragraphs       = 40;
};

Options parse(const std::vector<std::string>& args) {
    Options o;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto value = [&] {
            if (i + 1 >= args.size()) { throw std::invalid_argument(args[i] + " needs a value"); }
            return static_cast<std::uint32_t>(std::stoul(args[++i]));
        };
        if (args[i] == "--generate") {
            o.tokens = value();
        } else if (args[i] == "--mtp") {
            o.mtp = value();
        } else if (args[i] == "--max-context") {
            o.max_context = value();
        } else if (args[i] == "--paragraphs") {
            o.paragraphs = static_cast<int>(value());
        } else if (args[i] == "--question") {
            if (i + 1 >= args.size()) { throw std::invalid_argument("--question needs a value"); }
            o.question = args[++i];
        } else {
            throw std::invalid_argument("unknown option " + args[i]);
        }
    }
    return o;
}

EngineOptions engine_options(const std::string& artifact, const std::string& adapter,
                             const std::string& zero, const Options& o) {
    EngineOptions options;
    options.artifact_path                     = artifact;
    options.max_context                       = o.max_context;
    options.kv_capacity                       = KvCapacityPolicy::explicit_capacity(o.max_context);
    options.max_concurrency                   = 2;
    options.prefill_chunk                     = 1024;
    options.kv_cache                          = KvCacheStorage::Int8Group64;
    options.context_cache.enabled             = true;
    options.context_cache.host_capacity_bytes = std::optional<std::size_t>(1ULL << 30);
    options.pending_timeout_ms                = 3'600'000;
    options.flash_next.save_expert_state      = false;
    options.flash_next.allow_unlocked_host_memory = true;
    // WSL (32 GB) cannot pin every expert: the experts stream from the artifact instead.
    if (std::getenv("NINFER_TEST_PARTIAL_RAM") != nullptr) {
        options.flash_next.partial_ram_residency = true;
    }
    if (const char* headroom = std::getenv("NINFER_TEST_VRAM_HEADROOM_MIB")) {
        options.flash_next.vram_headroom_bytes = std::stoull(headroom) << 20;
    }
    if (const char* headroom = std::getenv("NINFER_TEST_RAM_HEADROOM_MIB")) {
        options.flash_next.ram_headroom_bytes = std::stoull(headroom) << 20;
    }
    options.loras = {LoraSource{.name = "red", .path = adapter}, LoraSource{.name = "zero", .path = zero}};
    if (o.mtp > 0) {
        options.speculative.backend             = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens        = o.mtp;
        options.flash_next.mtp_joint_acceptance = true;
        options.flash_next.mtp_rows_verify      = true;
    }
    return options;
}

struct Run {
    std::vector<TokenId> ids;
    std::uint32_t reused = 0;
};

// A chat prompt long enough to span several cache pages, selecting `lora` (nullopt: states none).
PromptInput chat(const std::string& question, std::optional<std::string> lora, int paragraphs = 40) {
    std::string body;
    for (int i = 0; i < paragraphs; ++i) {
        body += "Paragraph " + std::to_string(i) +
                ": the library opens at nine and closes at five on weekdays. ";
    }
    ChatMessage message;
    message.role = ChatRole::User;
    message.parts.push_back(
        MessagePart{.kind = MessagePartKind::Text, .text = body + question, .media = {}});
    PromptInput input;
    input.messages.push_back(std::move(message));
    if (lora) { input.options.lora = *lora; }
    return input;
}

Run generate(Engine& engine, PromptInput input, std::uint32_t tokens, bool reuse) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.allow_prefix_reuse      = reuse;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = true;
    auto handle = engine.submit(engine.prepare(std::move(input)), request,
                                OutputConsumerMode::Aggregate, GenerationObservationOptions{});
    auto result = handle.wait();
    return {std::move(result.generated_token_ids), result.reused_prompt_tokens};
}

int failures = 0;

// The long-prompt checks: about 12,000 prompt tokens, past the 6,553 at which a prefill call's
// top_k (10) * tokens columns outgrow one direction_project launch.
constexpr std::uint32_t kLongContext = 16'384;
constexpr int kLongParagraphs        = 800;
// The cache-identity checks' prompt: long enough to span several cache pages.
constexpr int kCacheParagraphs = 40;

void expect(bool condition, const std::string& what) {
    std::printf("%s: %s\n", condition ? "ok" : "FAIL", what.c_str());
    if (!condition) { ++failures; }
}

// A safetensors file of F32 tensors.
void write_safetensors(const std::filesystem::path& path,
                       const std::map<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>>& tensors) {
    std::string header = "{";
    std::vector<char> payload;
    for (const auto& [name, tensor] : tensors) {
        const std::size_t begin = payload.size();
        payload.resize(begin + tensor.second.size() * 4);
        std::memcpy(payload.data() + begin, tensor.second.data(), tensor.second.size() * 4);
        if (header.size() > 1) { header += ","; }
        header += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t i = 0; i < tensor.first.size(); ++i) {
            header += (i ? "," : "") + std::to_string(tensor.first[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(payload.size()) + "]}";
    }
    header += "}";
    while (header.size() % 8 != 0) { header += " "; }
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t size = header.size();
    out.write(reinterpret_cast<const char*>(&size), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
}

// Reads the names and shapes of a safetensors file's tensors (no values).
std::map<std::string, std::vector<std::uint64_t>> shapes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::uint64_t size = 0;
    in.read(reinterpret_cast<char*>(&size), 8);
    std::string header(size, '\0');
    in.read(header.data(), static_cast<std::streamsize>(size));
    std::map<std::string, std::vector<std::uint64_t>> out;
    std::size_t at = 0;
    while ((at = header.find("\"", at)) != std::string::npos) {
        const std::size_t end = header.find('"', at + 1);
        const std::string name = header.substr(at + 1, end - at - 1);
        at = end + 1;
        if (name == "__metadata__") {
            at = header.find('}', at);
            continue;
        }
        const std::size_t shape = header.find("\"shape\":[", at);
        const std::size_t close = header.find(']', shape);
        std::vector<std::uint64_t> dims;
        std::string list = header.substr(shape + 9, close - shape - 9);
        for (std::size_t p = 0; p < list.size();) {
            const std::size_t comma = list.find(',', p);
            dims.push_back(std::stoull(list.substr(p, comma - p)));
            if (comma == std::string::npos) { break; }
            p = comma + 1;
        }
        out[name] = dims;
        at        = header.find('}', close) + 1;
    }
    return out;
}

// The zero adapter: the real adapter's LoRA tensors (names and shapes) with A = 1 and B = 0, and,
// when the real adapter has a routed ablation, a strength-0 one on the same layers (direction e_0).
std::filesystem::path write_zero_adapter(const std::filesystem::path& real, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::filesystem::copy_file(real / "adapter_config.json", dir / "adapter_config.json",
                               std::filesystem::copy_options::overwrite_existing);
    std::map<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>> lora;
    for (const auto& [name, dims] : shapes(real / "adapter_model.safetensors")) {
        std::uint64_t count = 1;
        for (const auto d : dims) { count *= d; }
        const bool b = name.find("lora_B") != std::string::npos;
        lora[name]   = {dims, std::vector<float>(count, b ? 0.0f : 1.0f)};
    }
    write_safetensors(dir / "adapter_model.safetensors", lora);
    std::filesystem::remove(dir / "routed_ablation.safetensors");
    if (!std::filesystem::exists(real / "routed_ablation.safetensors")) { return dir; }
    std::map<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>> routed;
    for (const auto& [name, dims] : shapes(real / "routed_ablation.safetensors")) {
        std::uint64_t count = 1;
        for (const auto d : dims) { count *= d; }
        std::vector<float> values(count, 0.0f);
        if (name.find(".direction") != std::string::npos) { values[0] = 1.0f; } // strengths stay 0
        routed[name] = {dims, values};
    }
    write_safetensors(dir / "routed_ablation.safetensors", routed);
    return dir;
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("NINFER_TEST_QWEN4EXP_ARTIFACT");
    const char* adapter  = std::getenv("NINFER_TEST_FLASH_NEXT_LORA");
    if (artifact == nullptr || *artifact == '\0' || adapter == nullptr || *adapter == '\0') {
        std::printf("skip: NINFER_TEST_QWEN4EXP_ARTIFACT and NINFER_TEST_FLASH_NEXT_LORA are not both set\n");
        return 77;
    }
    const auto zero_dir = std::filesystem::temp_directory_path() / "ninfer_qwen4_exp_lora_real_zero";
    try {
        const Options o = parse(std::vector<std::string>(argv + 1, argv + argc));
        const auto zero = write_zero_adapter(adapter, zero_dir);
        Engine engine(engine_options(artifact, adapter, zero.string(), o));
        const std::string& question = o.question;

        // The ids of each selection with the cache off: the references.
        const Run plain = generate(engine, chat(question, std::nullopt, o.paragraphs), o.tokens, false);
        const Run red   = generate(engine, chat(question, "red", o.paragraphs), o.tokens, false);
        expect(!plain.ids.empty() && !red.ids.empty(), "both selections generate tokens");
        expect(plain.ids != red.ids, "selecting the adapter changes the greedy ids (it has an effect)");
        const Run zeroed = generate(engine, chat(question, "zero", o.paragraphs), o.tokens, false);
        expect(zeroed.ids == plain.ids, "the zero adapter generates exactly the base model's ids");
        const Run optout = generate(engine, chat(question, "", o.paragraphs), o.tokens, false);
        expect(optout.ids == plain.ids, "an empty lora selects none, as an unstated lora does");

        // Isolation: one adapted and one base request decode in the same rounds.
        {
            Run a, b;
            std::thread first([&] { a = generate(engine, chat(question, std::nullopt, o.paragraphs), o.tokens, false); });
            std::thread second([&] { b = generate(engine, chat(question, "red", o.paragraphs), o.tokens, false); });
            first.join();
            second.join();
            expect(a.ids == plain.ids, "a base request beside an adapted one repeats its solo ids");
            expect(b.ids == red.ids, "an adapted request beside a base one repeats its solo ids");
        }

        // Cache identity, on a prompt long enough to leave checkpoints (kCacheParagraphs, whatever
        // --paragraphs is): adapted twice (the second resumes from the first's checkpoints), then
        // base on the same prompt, which must not resume from them. References: each selection's ids
        // with the cache off.
        {
            const Run plain_ref = generate(engine, chat(question, std::nullopt, kCacheParagraphs), o.tokens, false);
            const Run red_ref   = generate(engine, chat(question, "red", kCacheParagraphs), o.tokens, false);
            const Run red_first  = generate(engine, chat(question, "red", kCacheParagraphs), o.tokens, true);
            const Run red_second = generate(engine, chat(question, "red", kCacheParagraphs), o.tokens, true);
            expect(red_second.reused > 0, "an adapted request reuses its own cached prompt");
            expect(red_first.ids == red_ref.ids && red_second.ids == red_ref.ids,
                   "cached adapted requests repeat the uncached adapted ids");
            const Run plain_after = generate(engine, chat(question, std::nullopt, kCacheParagraphs), o.tokens, true);
            expect(plain_after.ids == plain_ref.ids, "a base request after an adapted one repeats the base ids");
            const Run plain_again = generate(engine, chat(question, std::nullopt, kCacheParagraphs), o.tokens, true);
            expect(plain_again.ids == plain_ref.ids && plain_again.reused > 0,
                   "a base request reuses its own cached prompt");
            const Run zero_after = generate(engine, chat(question, "zero", kCacheParagraphs), o.tokens, true);
            expect(zero_after.ids == plain_ref.ids, "the zero adapter after the base model still repeats the base ids");
            const Run red_after = generate(engine, chat(question, "red", kCacheParagraphs), o.tokens, true);
            expect(red_after.ids == red_ref.ids && red_after.reused > 0,
                   "an adapted request after a base one still reuses its own cache");
        }

        // A long prompt: its prefill runs in calls wide enough that the routed ablation covers more
        // columns (top_k * tokens) than one direction_project launch takes, so it goes in pieces.
        if (o.max_context >= kLongContext) {
            const Run long_plain = generate(engine, chat(question, std::nullopt, kLongParagraphs), o.tokens, false);
            const Run long_zero  = generate(engine, chat(question, "zero", kLongParagraphs), o.tokens, false);
            const Run long_red   = generate(engine, chat(question, "red", kLongParagraphs), o.tokens, false);
            expect(!long_plain.ids.empty() && !long_red.ids.empty(), "a long prompt generates with and without the adapter");
            expect(long_zero.ids == long_plain.ids, "on a long prompt the zero adapter repeats the base model's ids");
            expect(long_red.ids != long_plain.ids, "on a long prompt the adapter still has an effect");
        } else {
            std::printf("note: --max-context below %u, so the long-prompt checks did not run\n", kLongContext);
        }

        bool refused = false;
        try {
            (void)engine.prepare(chat(question, "green", o.paragraphs));
        } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "a lora name that is not loaded is refused");
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        std::filesystem::remove_all(zero_dir);
        return 1;
    }
    std::filesystem::remove_all(zero_dir);
    std::printf("%s lora_real\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
