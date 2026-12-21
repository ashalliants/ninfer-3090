// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// The Frontend's chat-template path (CompiledChatTemplate over tools/chat_templates/mistral5.jinja) renders Mistral 5
// conversations byte for byte as mistral_common's InstructTokenizerV15 does: single and multi-turn chats, system and
// developer prompts, consecutive user messages, tools (declared, called, answered; every JSON value type in the
// arguments), prior reasoning, a continued final assistant message, and every protocol reasoning effort mapped onto
// Mistral 5's low, high and max (tests/fixtures/nemochonk/chat_template_golden.json, from
// tools/nemochonk/frontend_golden.py). It also reads the rendered layout: message boundaries, a new turn that does
// not start in reasoning (the model writes [THINK] itself), and a system message after the first turn, which the
// template keeps in place (mistral_common refuses it, so there is no oracle).

#include "models/qwen3_5/frontend/chat_template.h"

#include <nlohmann/json.hpp>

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
    // What compile_chat_template (frontend.cpp) passes from the converted tokenizer_config.json.
    nlohmann::ordered_json tokens = {{"bos_token", "<s>"}, {"eos_token", "</s>"}, {"unk_token", "<unk>"},
                                     {"pad_token", "<pad>"}};
    return fi::CompiledChatTemplate::resolve(read_text(NINFER_SOURCE_DIR "/tools/chat_templates/mistral5.jinja"),
                                             "mistral5.jinja", std::move(tokens));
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

void renders_like_mistral_common(const fi::CompiledChatTemplate& chat_template) {
    const Json golden = Json::parse(read_text(NINFER_SOURCE_DIR "/tests/fixtures/nemochonk/chat_template_golden.json"));
    std::size_t checked = 0;
    for (const Json& item : golden.at("cases")) {
        const std::string name = item.at("name").get<std::string>();
        try {
            const fi::RenderedChat rendered = chat_template.render(messages_of(item.at("messages")), options_of(item));
            std::string want                = item.at("expected").get<std::string>();
            if (item.at("continuation").get<bool>()) {
                // mistral_common's prefix message ends where the continued text does.
                expect(rendered.continuation_content == "One, two,", name + ": the continued answer is exposed");
            }
            expect(rendered.text == want, name + " differs " + first_difference(rendered.text, want));
            expect(!rendered.starts_in_reasoning, name + ": the reply does not start in reasoning");
        } catch (const std::exception& error) {
            expect(false, name + " threw: " + error.what());
        }
        ++checked;
    }
    expect(checked == golden.at("count").get<std::size_t>() && checked >= 20, "every golden conversation ran");
}

fi::ChatMessage text_message(ChatRole r, std::string text) {
    fi::ChatMessage message;
    message.role = r;
    message.parts.push_back(fi::ChatPart::text_part(std::move(text)));
    return message;
}

void history_boundaries_are_found(const fi::CompiledChatTemplate& chat_template) {
    // [system, user, assistant(reasoning + answer), user]: each block's end is a message boundary.
    std::vector<fi::ChatMessage> messages = {text_message(ChatRole::System, "Be brief."),
                                             text_message(ChatRole::User, "2+2?"),
                                             text_message(ChatRole::Assistant, "4"),
                                             text_message(ChatRole::User, "3+3?")};
    messages[2].reasoning_content = "Four.";
    fi::ChatRenderOptions options;
    options.cache_markers.push_back(ninfer::PromptCacheMarker{
        .after_message_count = 3,
        .kind                = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary});
    const fi::RenderedChat rendered = chat_template.render(messages, options);
    const std::string answer        = "[THINK]Four.[/THINK]4</s>";
    const std::size_t after_answer  = rendered.text.find(answer) + answer.size();
    expect(rendered.text.ends_with("[INST]3+3?[/INST]"), "the generation prompt is the end of the user block");
    expect(rendered.cache_boundaries.size() == 1 && rendered.cache_boundaries[0] == after_answer,
           "the boundary after the assistant turn is its </s>");
    expect(rendered.message_boundaries[2].has_value() &&
               rendered.text.substr(0, *rendered.message_boundaries[2]).ends_with("[INST]2+2?[/INST]"),
           "the boundary after the first user message is its [/INST]");
    expect(rendered.rewrite_checkpoint.has_value(), "a new turn has a rewrite checkpoint");
}

void later_system_message_stays_in_place(const fi::CompiledChatTemplate& chat_template) {
    const std::vector<fi::ChatMessage> messages = {
        text_message(ChatRole::User, "a"), text_message(ChatRole::Assistant, "b"),
        text_message(ChatRole::System, "New rules."), text_message(ChatRole::User, "c")};
    const std::string text = chat_template.render(messages, {}).text;
    expect(text == "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST]b</s>"
                   "[SYSTEM_PROMPT]New rules.[/SYSTEM_PROMPT][INST]c[/INST]",
           "a system message after the first turn is its own block where it was sent: " + text);
}

void bad_effort_is_refused(const fi::CompiledChatTemplate& chat_template) {
    fi::ChatRenderOptions options;
    options.chat_template_kwargs_json = R"({"reasoning_effort": "extreme"})";
    bool refused                      = false;
    try {
        (void)chat_template.render({text_message(ChatRole::User, "Hi")}, options);
    } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "an effort outside the protocol's vocabulary is refused");
}

} // namespace

int main() {
    try {
        const fi::CompiledChatTemplate chat_template = compile();
        renders_like_mistral_common(chat_template);
        history_boundaries_are_found(chat_template);
        later_system_message_stays_in_place(chat_template);
        bad_effort_is_refused(chat_template);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures == 0) { std::cout << "mistral5_chat_template: passed\n"; }
    return g_failures == 0 ? 0 : 1;
}
