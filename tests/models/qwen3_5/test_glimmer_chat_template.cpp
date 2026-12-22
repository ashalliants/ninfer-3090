// Written for NInfer-3090 (Muse Glimmer 1.5 bring-up).
//
// The Frontend's chat-template path (CompiledChatTemplate over the checkpoint's own chat_template.jinja) renders
// Muse Glimmer conversations byte for byte as transformers' apply_chat_template does: single and multi-turn chats,
// system and developer prompts (first and mid-conversation), every reasoning effort and the default, thinking
// disabled, tools with and without namespaces (deferred ones too), assistant tool calls with every JSON value type,
// tool results, prior reasoning, no generation prompt, and a continued final assistant message
// (tests/fixtures/glimmer/chat_template_golden.json, from tools/glimmer/frontend_golden.py). It also reads the
// rendered layout: a new turn starts in reasoning, a continued answer does not.

#include "models/qwen3_5/frontend/chat_template.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fi = ninfer::models::qwen3_5::frontend;
using ninfer::ChatRole;
using ninfer::ReasoningEffort;
using Json = nlohmann::ordered_json;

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

fi::CompiledChatTemplate compile() {
    // What compile_chat_template (frontend.cpp) passes from the checkpoint's tokenizer_config.json.
    nlohmann::ordered_json tokens = {{"bos_token", "<|begin_of_text|>"},
                                     {"eos_token", "<|end_of_text|>"},
                                     {"pad_token", "<|finetune_right_pad|>"}};
    return fi::CompiledChatTemplate::resolve(read_text(NINFER_SOURCE_DIR "/tests/fixtures/glimmer/chat_template.jinja"),
                                             "glimmer:chat_template.jinja", std::move(tokens));
}

ChatRole role(const std::string& name) {
    if (name == "system") return ChatRole::System;
    if (name == "developer") return ChatRole::Developer;
    if (name == "user") return ChatRole::User;
    if (name == "assistant") return ChatRole::Assistant;
    if (name == "tool") return ChatRole::Tool;
    throw std::invalid_argument("unknown role " + name);
}

ReasoningEffort effort(const std::string& name) {
    if (name == "none") return ReasoningEffort::None;
    if (name == "minimal") return ReasoningEffort::Minimal;
    if (name == "low") return ReasoningEffort::Low;
    if (name == "medium") return ReasoningEffort::Medium;
    if (name == "high") return ReasoningEffort::High;
    if (name == "xhigh") return ReasoningEffort::XHigh;
    if (name == "max") return ReasoningEffort::Max;
    throw std::invalid_argument("unknown effort " + name);
}

std::vector<fi::ChatMessage> messages_of(const Json& items) {
    std::vector<fi::ChatMessage> out;
    for (const Json& item : items) {
        fi::ChatMessage message;
        message.role = role(item.at("role").get<std::string>());
        if (item.contains("content")) message.parts.push_back(fi::ChatPart::text_part(item.at("content").get<std::string>()));
        message.reasoning_content = item.value("reasoning_content", std::string{});
        message.tool_call_id      = item.value("tool_call_id", std::string{});
        if (item.contains("tool_calls")) {
            for (const Json& call : item.at("tool_calls")) {
                message.tool_calls.push_back(fi::ToolCall{.id             = call.at("id").get<std::string>(),
                                                          .name           = call.at("name").get<std::string>(),
                                                          .arguments_json = call.at("arguments").get<std::string>()});
            }
        }
        out.push_back(std::move(message));
    }
    return out;
}

fi::ChatRenderOptions options_of(const Json& item) {
    fi::ChatRenderOptions options;
    options.continuation = item.at("continuation").get<bool>() ? ninfer::PromptContinuationMode::ContinueFinalAssistant
                                                               : ninfer::PromptContinuationMode::NewAssistantTurn;
    options.add_generation_prompt     = item.at("add_generation_prompt").get<bool>();
    options.chat_template_kwargs_json = item.at("chat_template_kwargs").dump();
    if (item.contains("reasoning_effort")) options.reasoning_effort = effort(item.at("reasoning_effort").get<std::string>());
    if (item.contains("enable_thinking")) options.enable_thinking = item.at("enable_thinking").get<bool>();
    for (const Json& tool : item.at("tools")) options.tool_jsons.push_back(tool.dump());
    return options;
}

std::string first_difference(const std::string& got, const std::string& want) {
    std::size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    const std::size_t from = at > 60 ? at - 60 : 0;
    return "at byte " + std::to_string(at) + ": got \"" + got.substr(from, 120) + "\" want \"" +
           want.substr(from, 120) + "\"";
}

void renders_like_transformers(const fi::CompiledChatTemplate& chat_template) {
    const Json golden = Json::parse(read_text(NINFER_SOURCE_DIR "/tests/fixtures/glimmer/chat_template_golden.json"));
    std::size_t checked = 0;
    for (const Json& item : golden.at("cases")) {
        const std::string name = item.at("name").get<std::string>();
        try {
            const fi::RenderedChat rendered = chat_template.render(messages_of(item.at("messages")), options_of(item));
            const std::string want          = item.at("expected").get<std::string>();
            expect(rendered.text == want, name + " differs " + first_difference(rendered.text, want));
            const bool new_turn = item.at("add_generation_prompt").get<bool>();
            expect(rendered.starts_in_reasoning == new_turn,
                   name + ": a new turn starts in reasoning, anything else does not");
            if (item.at("continuation").get<bool>()) {
                expect(rendered.continuation_content == "One, two,", name + ": the continued answer is exposed");
            }
        } catch (const std::exception& error) {
            expect(false, name + " threw: " + error.what());
        }
        ++checked;
    }
    expect(checked >= 20, "every golden conversation ran");
}

std::vector<fi::ChatMessage> hello() {
    fi::ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(fi::ChatPart::text_part("Hello!"));
    return {user};
}

void default_date_is_today(const fi::CompiledChatTemplate& chat_template) {
    // Without current_date the template asks strftime_now for the local date, as transformers does.
    const std::string text = chat_template.render(hello(), {}).text;
    const std::time_t now  = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char today[16];
    std::strftime(today, sizeof today, "%Y-%m-%d", &local);
    expect(text.find(std::string("\n\nCurrent date: ") + today + ".\n\n") != std::string::npos,
           "the default system prompt carries today's local date");
    expect(text.find("Reasoning strength: 512.") != std::string::npos, "the default effort is xhigh (512)");
    expect(text.starts_with("<|begin_of_text|><|start|>system<|message|>") && text.ends_with("<|start|>assistant"),
           "BOS, system message, generation prompt");
}

void bad_effort_is_refused(const fi::CompiledChatTemplate& chat_template) {
    fi::ChatRenderOptions options;
    options.chat_template_kwargs_json = R"({"reasoning_effort": "extreme"})";
    bool refused = false;
    try {
        (void)chat_template.render(hello(), options);
    } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "an effort outside the protocol's vocabulary is refused");
}

// Glimmer always reasons, so a request to turn thinking off is reported as one it cannot honour (#816).
void thinking_off_is_reported() {
    const auto unsupported = [](const fi::CompiledChatTemplate& chat_template, std::optional<bool> thinking,
                                std::optional<ninfer::ReasoningEffort> effort) {
        fi::ChatRenderOptions options;
        options.enable_thinking  = thinking;
        options.reasoning_effort = effort;
        return chat_template.render(hello(), options).thinking_off_unsupported;
    };
    using Effort       = ninfer::ReasoningEffort;
    const auto glimmer = compile();
    expect(unsupported(glimmer, false, {}), "Glimmer: enable_thinking false is unsupported");
    expect(unsupported(glimmer, {}, Effort::None), "Glimmer: effort none is unsupported");
    expect(!unsupported(glimmer, {}, {}), "Glimmer: the default asks for nothing unsupported");
    expect(!unsupported(glimmer, {}, Effort::Low), "Glimmer: effort low is supported");

    const std::string turn = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
                             "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
    const auto toggle = fi::CompiledChatTemplate::resolve(turn + "{%- if enable_thinking is false -%}<think>\n\n</think>\n\n{%- endif -%}");
    expect(!unsupported(toggle, false, {}), "a template that reads enable_thinking supports it");
    const auto effort = fi::CompiledChatTemplate::resolve("{%- set e = reasoning_effort | default('high') -%}" + turn);
    expect(!unsupported(effort, {}, Effort::None), "a template that reads the effort is given none");
    expect(unsupported(effort, false, {}), "a template that reads only the effort does not see enable_thinking");
    expect(unsupported(fi::CompiledChatTemplate::resolve(turn), false, {}), "a template with neither cannot turn thinking off");

    // Qwen4's vocabulary spells none as off, so a template that reads only the effort can still honour it.
    const auto qwen4 = fi::CompiledChatTemplate::resolve(
        "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
        "{{ raise_exception('Supported efforts are xhigh, high, low and off.') }}{%- endif -%}" + turn);
    expect(!unsupported(qwen4, {}, Effort::None), "Qwen4's vocabulary: effort none is supported as off");
    // Mistral 5's has no off either.
    const auto mistral5 = fi::CompiledChatTemplate::resolve(
        "{%- if reasoning_effort not in ('low', 'high', 'max') -%}"
        "{{ raise_exception('Expected one of: low, high, max.') }}{%- endif -%}" + turn);
    expect(unsupported(mistral5, {}, Effort::None), "Mistral 5's vocabulary: effort none is unsupported");
    // Naming the variables without reading them does not make them switches.
    const auto named = fi::CompiledChatTemplate::resolve(
        "{# enable_thinking and reasoning_effort #}{%- set note = 'enable_thinking reasoning_effort' -%}" + turn);
    expect(unsupported(named, {}, Effort::None), "a comment or string that names the variables does not read them");
}

void history_boundaries_are_found(const fi::CompiledChatTemplate& chat_template) {
    // [system, user, assistant(reasoning + answer), user]: the prefix renders give every message boundary.
    std::vector<fi::ChatMessage> messages(4);
    messages[0].role = ChatRole::System;
    messages[0].parts.push_back(fi::ChatPart::text_part("Be brief."));
    messages[1].role = ChatRole::User;
    messages[1].parts.push_back(fi::ChatPart::text_part("2+2?"));
    messages[2].role              = ChatRole::Assistant;
    messages[2].reasoning_content = "Four.";
    messages[2].parts.push_back(fi::ChatPart::text_part("4"));
    messages[3].role = ChatRole::User;
    messages[3].parts.push_back(fi::ChatPart::text_part("3+3?"));
    fi::ChatRenderOptions options;
    options.chat_template_kwargs_json = R"({"current_date": "2026-12-19"})";
    options.cache_markers.push_back(ninfer::PromptCacheMarker{
        .after_message_count = 3,
        .kind                = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary});
    const fi::RenderedChat rendered = chat_template.render(messages, options);
    const std::string answer        = "<|start|>assistant to=user<|message|>4<|eot|>";
    const std::size_t after_answer  = rendered.text.find(answer) + answer.size();
    expect(rendered.cache_boundaries.size() == 1 && rendered.cache_boundaries[0] == after_answer,
           "the boundary after the assistant turn is the end of its answer message");
    expect(rendered.message_boundaries[2].has_value() &&
               rendered.text.substr(0, *rendered.message_boundaries[2]).ends_with("<|start|>user<|message|>2+2?<|eot|>"),
           "the boundary after the first user message is its <|eot|>");
}

} // namespace

int main() {
    try {
        const fi::CompiledChatTemplate chat_template = compile();
        renders_like_transformers(chat_template);
        default_date_is_today(chat_template);
        bad_effort_is_refused(chat_template);
        history_boundaries_are_found(chat_template);
        thinking_off_is_reported();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures == 0) { std::cout << "glimmer_chat_template: passed\n"; }
    return g_failures == 0 ? 0 : 1;
}
