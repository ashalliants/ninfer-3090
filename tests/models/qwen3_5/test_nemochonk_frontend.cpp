// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// The Frontend for Architecture::NemoChonk, end to end on the host: it loads the converted tokenizer files with
// tools/chat_templates/mistral5.jinja (and refuses a tokenizer_config.json that would add a second BOS), samples
// with the model card's defaults (temperature 1.0, top_p 1.0, min_p 0.005, no top-k), stops at </s>, has no
// thinking early-close control, prepares chats to exactly mistral_common's ids (one <s>, written by the template;
// tests/fixtures/nemochonk/chat_template_golden.json, every case), and gives output sessions that decode Mistral 5's
// [THINK]/[TOOL_CALLS] format, refuse constrained output with a clear message, and keep raw output raw.
//
// Runs with a toy Tekken-shaped tokenizer, and with the real converted files when NINFER_NEMOCHONK_TOKENIZER_DIR
// names them (tools/convert/tekken.py's write()); the golden ids are checked only with the real files.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace q  = ninfer::models::qwen3_5;
namespace fi = q::frontend;
using ninfer::ChatRole;
using ninfer::FinishReason;
using ninfer::OutputChannel;
using ninfer::TokenId;
using Json = nlohmann::json;

int g_failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++g_failures;
    }
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::stringstream raw;
    raw << in.rdbuf();
    return raw.str();
}

struct Files {
    std::string name;
    std::string tokenizer_json, tokenizer_config_json, generation_config_json;
    TokenId bos = -1, eos = -1;
    bool real   = false;
};

std::array<std::string, 256> byte_alphabet() {
    std::array<std::string, 256> out;
    std::uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible     = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::uint32_t cp = visible ? static_cast<std::uint32_t>(b) : next++;
        std::string s;
        if (cp < 0x80) {
            s += static_cast<char>(cp);
        } else {
            s += static_cast<char>(0xc0 | (cp >> 6));
            s += static_cast<char>(0x80 | (cp & 0x3f));
        }
        out[static_cast<std::size_t>(b)] = s;
    }
    return out;
}

// One token per byte, then the specials the template writes as added tokens ([THINK]/[/THINK] not special).
Files toy_files() {
    const auto alphabet = byte_alphabet();
    Json vocab          = Json::object();
    for (int b = 0; b < 256; ++b) { vocab[alphabet[static_cast<std::size_t>(b)]] = b; }
    Json added = Json::array();
    int id     = 256;
    for (const char* special : {"<s>", "</s>", "<unk>", "<pad>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]",
                                "[THINK]", "[/THINK]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[SYSTEM_PROMPT]",
                                "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]",
                                "[/MODEL_SETTINGS]"}) {
        const bool control = std::string_view(special).find("THINK]") == std::string_view::npos;
        added.push_back({{"id", id++}, {"content", special}, {"single_word", false}, {"lstrip", false},
                         {"rstrip", false}, {"normalized", false}, {"special", control}});
    }
    Files files;
    files.name           = "toy";
    files.tokenizer_json = Json{{"version", "1.0"}, {"added_tokens", added},
                                {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}}
                               .dump();
    // What tools/convert/tekken.py writes.
    files.tokenizer_config_json = Json{{"bos_token", "<s>"}, {"eos_token", "</s>"}, {"unk_token", "<unk>"},
                                       {"pad_token", "<pad>"}, {"add_bos_token", false}, {"add_eos_token", false}}
                                      .dump();
    files.generation_config_json = Json{{"bos_token_id", 256}, {"eos_token_id", Json::array({257})}}.dump();
    files.bos                    = 256;
    files.eos                    = 257;
    return files;
}

std::optional<Files> real_files() {
    const char* dir = std::getenv("NINFER_NEMOCHONK_TOKENIZER_DIR");
    if (dir == nullptr || *dir == '\0') return std::nullopt;
    const std::string root = dir;
    Files files;
    files.name                   = "tekken";
    files.tokenizer_json         = read_text(root + "/tokenizer.json");
    files.tokenizer_config_json  = read_text(root + "/tokenizer_config.json");
    files.generation_config_json = read_text(root + "/generation_config.json");
    files.bos                    = 1;
    files.eos                    = 2;
    files.real                   = true;
    return files;
}

const std::string& template_source() {
    static const std::string source = read_text(NINFER_SOURCE_DIR "/tools/chat_templates/mistral5.jinja");
    return source;
}

q::Frontend make(const Files& files, std::string_view tokenizer_config) {
    q::FrontendResources resources{files.tokenizer_json, tokenizer_config, template_source(),
                                   files.generation_config_json, {}, {}};
    resources.tokenizer = std::make_shared<const fi::Tokenizer>(
        fi::TokenizerResources{files.tokenizer_json, tokenizer_config, files.generation_config_json});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    q::FrontendOptions options;
    options.architecture   = ninfer::models::Architecture::NemoChonk;
    options.vision_enabled = false;
    options.max_context    = 1U << 20;
    return q::make_frontend(resources, options);
}

ninfer::ChatMessage text_message(ChatRole role, std::string text) {
    ninfer::ChatMessage message;
    message.role = role;
    message.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    return message;
}

ninfer::PromptInput user_prompt(std::string text) {
    ninfer::PromptInput input;
    input.messages.push_back(text_message(ChatRole::User, std::move(text)));
    return input;
}

std::string token_text(const q::Frontend& frontend, const std::vector<TokenId>& ids) {
    std::string out;
    for (const TokenId id : ids) out += frontend.token_bytes(id);
    return out;
}

void loads_with_the_model_defaults(const Files& files) {
    const q::Frontend frontend = make(files, files.tokenizer_config_json);
    const ninfer::SamplingPreset& preset = frontend.sampling_defaults().thinking;
    expect(preset.temperature == 1.0F && preset.top_k == 0 && preset.top_p == 1.0F && preset.min_p == 0.005F &&
               preset.presence_penalty == 0.0F && preset.frequency_penalty == 0.0F,
           files.name + ": the model card's sampling");
    const ninfer::SamplingPreset& plain = frontend.sampling_defaults().non_thinking;
    expect(plain.temperature == 1.0F && plain.top_p == 1.0F && plain.min_p == 0.005F,
           files.name + ": both modes sample alike");
    expect(frontend.default_stop_policy().token_ids == std::vector<TokenId>{files.eos}, files.name + ": stops at </s>");
    expect(frontend.thinking_control_token_count() == 0, files.name + ": no early-close control");

    // A tokenizer_config.json that would add its own BOS (or names another) is refused.
    for (const char* bad : {R"({"bos_token": "<s>", "add_bos_token": true})", R"({"bos_token": "<|begin|>"})"}) {
        bool threw = false;
        try {
            (void)make(files, bad);
        } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, files.name + ": refused tokenizer_config.json " + bad);
    }
}

void prompts_have_one_bos(const Files& files) {
    const q::Frontend frontend = make(files, files.tokenizer_config_json);
    ninfer::PromptInput input  = user_prompt("Hi");
    input.options.reasoning_effort = ninfer::ReasoningEffort::Low;
    const q::PreparedPrompt prompt = frontend.prepare(std::move(input));
    const std::vector<TokenId>& ids = q::FrontendTestAccess::inspect(prompt).token_ids;
    expect(!ids.empty() && ids.front() == files.bos && std::count(ids.begin(), ids.end(), files.bos) == 1,
           files.name + ": the prompt starts with one <s>");
    const std::string text = token_text(frontend, ids);
    expect(text == "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
           files.name + ": the prompt text: " + text);
    expect(!q::FrontendTestAccess::inspect(prompt).starts_in_reasoning, files.name + ": a new turn is the answer");
}

void prompts_match_mistral_common(const Files& files) {
    if (!files.real) return;
    const q::Frontend frontend = make(files, files.tokenizer_config_json);
    // Ordered: a tool declaration is rendered with its keys in the order given.
    using Ordered        = nlohmann::ordered_json;
    const Ordered golden = Ordered::parse(read_text(NINFER_SOURCE_DIR "/tests/fixtures/nemochonk/chat_template_golden.json"));
    std::size_t checked = 0;
    for (const Ordered& item : golden.at("cases")) {
        const std::string name = item.at("name").get<std::string>();
        ninfer::PromptInput input;
        for (const Ordered& m : item.at("messages")) {
            const std::string role = m.at("role").get<std::string>();
            ninfer::ChatMessage message = text_message(
                role == "system" ? ChatRole::System : role == "developer" ? ChatRole::Developer
                : role == "user" ? ChatRole::User : role == "assistant" ? ChatRole::Assistant : ChatRole::Tool,
                m.value("content", std::string{}));
            if (!m.contains("content")) message.parts.clear();
            message.reasoning_content = m.value("reasoning_content", std::string{});
            message.tool_call_id      = m.value("tool_call_id", std::string{});
            if (m.contains("tool_calls")) {
                for (const Ordered& call : m.at("tool_calls")) {
                    message.tool_calls.push_back(ninfer::ToolCall{.id             = call.at("id").get<std::string>(),
                                                                  .name           = call.at("name").get<std::string>(),
                                                                  .arguments_json = call.at("arguments").get<std::string>()});
                }
            }
            input.messages.push_back(std::move(message));
        }
        if (item.at("continuation").get<bool>()) {
            input.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        }
        input.options.chat_template_kwargs_json = item.at("chat_template_kwargs").dump();
        if (item.contains("enable_thinking")) input.options.enable_thinking = item.at("enable_thinking").get<bool>();
        if (item.contains("reasoning_effort")) {
            const std::string effort = item.at("reasoning_effort").get<std::string>();
            using E                  = ninfer::ReasoningEffort;
            input.options.reasoning_effort = effort == "none" ? E::None : effort == "minimal" ? E::Minimal
                                             : effort == "low" ? E::Low : effort == "medium" ? E::Medium
                                             : effort == "high" ? E::High : effort == "xhigh" ? E::XHigh : E::Max;
        }
        for (const Ordered& tool : item.at("tools")) input.options.tool_jsons.push_back(tool.dump());
        try {
            const q::PreparedPrompt prompt = frontend.prepare(std::move(input));
            const auto& ids                = q::FrontendTestAccess::inspect(prompt).token_ids;
            expect(ids == item.at("ids").get<std::vector<TokenId>>(), "tekken " + name + ": ids differ from mistral_common's");
        } catch (const std::exception& error) {
            expect(false, "tekken " + name + " threw: " + error.what());
        }
        ++checked;
    }
    expect(checked == golden.at("count").get<std::size_t>(), "tekken: every golden conversation was prepared");
}

struct Run {
    std::string reasoning, content;
    FinishReason finish = FinishReason::None;
    std::vector<ninfer::GeneratedToolCall> calls;
};

Run run(q::OutputSession& session, const std::vector<TokenId>& tokens) {
    Run out;
    const auto decision = session.preview_model(tokens, 100000, FinishReason::OutputLimit);
    for (const ninfer::OutputDelta& delta : session.commit_preview()) {
        (delta.channel == OutputChannel::Reasoning ? out.reasoning : out.content) += delta.text;
    }
    out.finish = decision.finish_reason;
    out.calls  = session.take_tool_calls();
    return out;
}

void output_sessions_decode_mistral(const Files& files) {
    const q::Frontend frontend = make(files, files.tokenizer_config_json);
    ninfer::PromptInput input  = user_prompt("Weather in Paris?");
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})");
    const q::PreparedPrompt prompt = frontend.prepare(std::move(input));
    const std::vector<TokenId> reply =
        frontend.tokenize_text("[THINK]Use the tool.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>");

    q::OutputSession session = frontend.make_output_session(prompt, {});
    const Run decoded        = run(session, reply);
    expect(decoded.finish == FinishReason::StopToken && decoded.reasoning == "Use the tool." &&
               decoded.content == "Checking." && decoded.calls.size() == 1 && decoded.calls[0].name == "get_weather" &&
               decoded.calls[0].arguments_json == "{\"city\": \"Paris\"}",
           files.name + ": the Frontend's session decodes reasoning, answer and call: \"" + decoded.reasoning +
               "\" / \"" + decoded.content + "\"");

    // tool_choice none: the call is answer text.
    ninfer::ToolChoice none;
    none.mode                 = ninfer::ToolChoiceMode::None;
    q::OutputSession no_tools = frontend.make_output_session(prompt, {}, {}, {}, {}, none);
    const Run text            = run(no_tools, reply);
    expect(text.calls.empty() && text.content == "Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
           files.name + ": with tool_choice none the call is text: \"" + text.content + "\"");

    // Raw output: every token's text, the stop token included.
    q::OutputSession raw = frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.raw = true});
    const Run raw_run    = run(raw, reply);
    expect(raw_run.reasoning.empty() && raw_run.calls.empty() &&
               raw_run.content ==
                   "[THINK]Use the tool.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>",
           files.name + ": raw output: \"" + raw_run.content + "\"");

    // Constraints are refused, with a message that names the model.
    const auto refused = [&](auto&& make_session, const std::string& label) {
        try {
            (void)make_session();
            expect(false, files.name + ": " + label + " was accepted");
        } catch (const ninfer::RequestError& error) {
            expect(std::string(error.what()).find("Mistral 5") != std::string::npos,
                   files.name + ": " + label + " message: " + error.what());
        }
    };
    refused([&] {
        return frontend.make_output_session(prompt, {}, {}, {},
                                            ninfer::OutputConstraint{.kind = ninfer::OutputConstraintKind::JsonObject});
    }, "a JSON constraint");
    ninfer::ToolChoice required;
    required.mode = ninfer::ToolChoiceMode::Required;
    refused([&] { return frontend.make_output_session(prompt, {}, {}, {}, {}, required); }, "tool_choice required");
}

void run_all(const Files& files) {
    loads_with_the_model_defaults(files);
    prompts_have_one_bos(files);
    prompts_match_mistral_common(files);
    output_sessions_decode_mistral(files);
}

} // namespace

int main() {
    try {
        run_all(toy_files());
        if (const std::optional<Files> real = real_files()) {
            run_all(*real);
        } else {
            std::cout << "nemochonk_frontend: NINFER_NEMOCHONK_TOKENIZER_DIR not set; the real-tokenizer run is "
                         "skipped\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAILED: threw " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "nemochonk_frontend: ok\n";
    return 0;
}
