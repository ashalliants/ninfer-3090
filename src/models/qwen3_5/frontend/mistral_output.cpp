// Written for NInfer-3090. Mistral 5's output format; mistral_output.h describes it.

#include "models/qwen3_5/frontend/mistral_output.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json       = nlohmann::ordered_json;
using Contract   = ToolCallOutputContract;
using SchemaType = Contract::SchemaType;

constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

constexpr bool is_space(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string_view trim(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    while (begin < end && is_space(text[begin])) ++begin;
    while (end > begin && is_space(text[end - 1])) --end;
    return text.substr(begin, end - begin);
}

bool valid_tool_name(std::string_view name, std::size_t max_length) {
    if (name.empty() || name.size() > max_length) return false;
    return std::none_of(name.begin(), name.end(), [](char c) {
        const auto byte = static_cast<unsigned char>(c);
        return byte < 0x20 || byte == 0x7f || c == ' ' || c == '"' || c == '{' || c == '[';
    });
}

constexpr bool admits(Contract::TypeSet types, SchemaType type) {
    return (types.bits & static_cast<std::uint8_t>(type)) != 0;
}

bool admits_value(Contract::TypeSet types, const Json& value) {
    if (value.is_string()) return admits(types, SchemaType::String);
    if (value.is_boolean()) return admits(types, SchemaType::Boolean);
    if (value.is_null()) return admits(types, SchemaType::Null);
    if (value.is_object()) return admits(types, SchemaType::Object);
    if (value.is_array()) return admits(types, SchemaType::Array);
    // JSON Schema classifies numbers by value: 2.0 is an integer too.
    const bool integer = value.is_number_integer() || value.is_number_unsigned() ||
                         (value.is_number_float() && std::floor(value.get<double>()) == value.get<double>());
    return admits(types, SchemaType::Number) || (integer && admits(types, SchemaType::Integer));
}

// Where the object `text` starts with ends (one past its closing brace), or npos: braces are counted outside
// strings.
std::size_t object_end(std::string_view text) {
    if (!text.starts_with('{')) return std::string_view::npos;
    std::size_t depth = 0;
    bool in_string    = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (c == '\\') ++i;
            else if (c == '"') in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if ((c == '}' || c == ']') && --depth == 0) {
            return i + 1;
        }
    }
    return std::string_view::npos;
}

// A code point the bytes leave open at their end becomes U+FFFD.
std::string complete_utf8(std::string bytes) {
    std::string text = take_complete_utf8(bytes);
    if (!bytes.empty()) text.append(kUtf8Replacement);
    return text;
}

} // namespace

MistralControlTokens MistralControlTokens::find(const Tokenizer& tokenizer) {
    MistralControlTokens tokens;
    const std::pair<std::string_view, TokenId*> wanted[] = {{"[THINK]", &tokens.think},
                                                            {"[/THINK]", &tokens.think_end},
                                                            {"[TOOL_CALLS]", &tokens.tool_calls},
                                                            {"[ARGS]", &tokens.args}};
    for (const AddedToken& added : tokenizer.added_tokens()) {
        for (const auto& [text, id] : wanted) {
            if (added.content == text) *id = added.id;
        }
    }
    for (const auto& [text, id] : wanted) {
        if (*id < 0) {
            throw std::invalid_argument("Mistral 5 tokenizer lacks the added token " + std::string(text));
        }
    }
    return tokens;
}

MistralToolCallParse parse_mistral_tool_call(std::string_view name, std::string_view args, bool saw_args,
                                             const ToolCallOutputContract* contract,
                                             std::size_t max_tool_name_length) {
    MistralToolCallParse result;
    if (!saw_args) {
        // vLLM's fallback: `name{json}`, the brace opening the arguments.
        const std::size_t brace = name.find('{');
        if (brace == std::string_view::npos) {
            result.fallback = ToolCallParseFallbackReason::MalformedStructure;
            return result;
        }
        args = name.substr(brace);
        name = name.substr(0, brace);
    }
    name = trim(name);
    if (!valid_tool_name(name, max_tool_name_length)) {
        result.fallback = ToolCallParseFallbackReason::InvalidToolName;
        return result;
    }
    const Contract::Tool* tool = nullptr;
    if (contract != nullptr) {
        const auto it = std::find_if(contract->tools.begin(), contract->tools.end(),
                                     [&](const Contract::Tool& t) { return t.name == name; });
        if (it != contract->tools.end()) tool = &*it;
        if (!contract->tools.empty() && tool == nullptr) {
            result.fallback = ToolCallParseFallbackReason::UndeclaredTool;
            return result;
        }
    }
    args = trim(args);
    if (args.empty() || !Json::accept(args)) {
        // One JSON object with text after it, or no JSON object.
        const std::size_t end = object_end(args);
        result.fallback = end != std::string_view::npos && Json::accept(args.substr(0, end))
                              ? ToolCallParseFallbackReason::TrailingContent
                              : ToolCallParseFallbackReason::MalformedStructure;
        return result;
    }
    const Json parsed = Json::parse(args);
    if (!parsed.is_object()) {
        result.fallback = ToolCallParseFallbackReason::MalformedStructure;
        return result;
    }
    if (tool != nullptr) {
        // Kept as written, and counted: an undeclared argument, or one whose declared type does not admit it.
        for (const auto& [key, value] : parsed.items()) {
            const auto parameter = std::find_if(tool->parameters.begin(), tool->parameters.end(),
                                                [&](const Contract::Parameter& p) { return p.name == key; });
            if (parameter == tool->parameters.end() ||
                (parameter->policy == Contract::NormalizationPolicy::DeclaredTypes &&
                 !admits_value(parameter->types, value))) {
                ++result.schema_mismatch_arguments;
            }
        }
    }
    result.call = GeneratedToolCall{.name = std::string(name), .arguments_json = std::string(args)};
    return result;
}

MistralOutputDecoder::MistralOutputDecoder(std::shared_ptr<const Tokenizer> tokenizer, std::span<const TokenId> prompt,
                                           std::shared_ptr<const ToolCallOutputContract> tools,
                                           std::size_t max_tool_name_length, bool preserve_special)
    : tokenizer_(std::move(tokenizer)), tools_(std::move(tools)), markers_(MistralControlTokens::find(*tokenizer_)),
      max_tool_name_length_(max_tool_name_length), preserve_special_(preserve_special) {
    // Where the prompt leaves off: its last marker, or the control token that closed its last block.
    std::size_t index = prompt.size();
    while (index > 0) {
        const TokenId token = prompt[index - 1];
        if (token == markers_.think || token == markers_.think_end || token == markers_.tool_calls ||
            token == markers_.args || tokenizer_->decoded_token(token).special) {
            break;
        }
        --index;
    }
    if (index == 0) return; // no marker: the answer (a raw prompt)
    const TokenId last = prompt[index - 1];
    const auto bytes   = [&](std::size_t from, std::size_t to) {
        std::string out;
        for (std::size_t i = from; i < to; ++i) out.append(tokenizer_->decoded_token(prompt[i]).bytes);
        return out;
    };
    if (last == markers_.think) {
        phase_ = Phase::Reasoning;
    } else if (tools_ != nullptr && last == markers_.tool_calls) {
        open_call("[TOOL_CALLS]");
        name_ = bytes(index, prompt.size());
        verbatim_ += name_;
    } else if (tools_ != nullptr && last == markers_.args) {
        // A continued call's arguments: its name runs back to the [TOOL_CALLS] that opened it.
        std::size_t open = index - 1;
        while (open > 0 && prompt[open - 1] != markers_.tool_calls) --open;
        if (open == 0) return; // [ARGS] with no call: the answer
        open_call("[TOOL_CALLS]");
        name_     = bytes(open, index - 1);
        args_     = bytes(index, prompt.size());
        saw_args_ = true;
        phase_    = Phase::ToolArgs;
        verbatim_ += name_ + "[ARGS]" + args_;
    }
    // Otherwise the answer: a new turn (after [/INST] or [/TOOL_RESULTS]), or a continued answer, whose text so
    // far is the prompt's, already published by the caller.
}

void MistralOutputDecoder::publish(OutputChannel channel, std::string_view bytes, std::vector<OutputSegment>& out) {
    if (bytes.empty()) return;
    if (channel == OutputChannel::Content) content_written_ = true;
    if (!out.empty() && out.back().channel == channel) {
        out.back().text.append(bytes);
    } else {
        out.push_back(OutputSegment{.channel = channel, .text = std::string(bytes)});
    }
}

void MistralOutputDecoder::emit(OutputChannel channel, std::string text, std::vector<OutputSegment>& out) {
    if (text.empty()) return;
    std::size_t end = text.size();
    while (end > 0 && is_space(text[end - 1])) --end;
    if (end == 0) {
        held_whitespace_ += text;
        return;
    }
    publish(channel, held_whitespace_, out);
    publish(channel, std::string_view(text).substr(0, end), out);
    held_whitespace_.assign(text, end, std::string::npos);
}

void MistralOutputDecoder::flush_utf8(std::vector<OutputSegment>& out) {
    if (utf8_pending_.empty()) return;
    emit(utf8_channel_, complete_utf8(std::exchange(utf8_pending_, {})), out);
}

void MistralOutputDecoder::channel_text(OutputChannel channel, std::string_view bytes,
                                        std::vector<OutputSegment>& out) {
    if (bytes.empty()) return;
    if (!utf8_pending_.empty() && utf8_channel_ != channel) flush_utf8(out);
    utf8_channel_ = channel;
    utf8_pending_.append(bytes);
    emit(channel, take_complete_utf8(utf8_pending_), out);
}

void MistralOutputDecoder::leave_channel(bool keep, std::vector<OutputSegment>& out) {
    flush_utf8(out);
    if (keep) publish(utf8_channel_, held_whitespace_, out);
    held_whitespace_.clear();
}

void MistralOutputDecoder::text(std::string_view bytes, std::vector<OutputSegment>& out) {
    switch (phase_) {
    case Phase::Content:
        channel_text(OutputChannel::Content, bytes, out);
        return;
    case Phase::Reasoning:
        channel_text(OutputChannel::Reasoning, bytes, out);
        return;
    case Phase::ToolName:
        name_.append(bytes);
        verbatim_.append(bytes);
        return;
    case Phase::ToolArgs:
        args_.append(bytes);
        verbatim_.append(bytes);
        return;
    }
}

void MistralOutputDecoder::open_call(std::string_view marker) {
    phase_ = Phase::ToolName;
    name_.clear();
    args_.clear();
    verbatim_.assign(marker);
    saw_args_                = false;
    diagnostics_.marker_seen = true;
}

void MistralOutputDecoder::close_call(std::vector<OutputSegment>& out) {
    const MistralToolCallParse parsed =
        parse_mistral_tool_call(name_, args_, saw_args_, tools_.get(), max_tool_name_length_);
    if (parsed.call) {
        diagnostics_.schema_mismatch_arguments += parsed.schema_mismatch_arguments;
        calls_.push_back(*parsed.call);
    } else {
        // Not a call this request can return: the text the model wrote, as content.
        if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
            diagnostics_.fallback_reason = parsed.fallback;
        }
        publish(OutputChannel::Content, complete_utf8(verbatim_), out);
    }
    phase_ = Phase::Content;
    name_.clear();
    args_.clear();
    verbatim_.clear();
    saw_args_ = false;
}

void MistralOutputDecoder::feed(TokenId token, std::vector<OutputSegment>& out) {
    const bool in_call = phase_ == Phase::ToolName || phase_ == Phase::ToolArgs;
    if (tools_ != nullptr && token == markers_.tool_calls) {
        if (in_call) {
            close_call(out);
        } else {
            // Whitespace before a call, and at the end of the reasoning, is dropped.
            leave_channel(false, out);
        }
        open_call(tokenizer_->decoded_token(token).bytes);
        return;
    }
    if (!in_call) {
        if (token == markers_.think) {
            if (phase_ == Phase::Content) {
                leave_channel(content_written_, out);
                phase_ = Phase::Reasoning;
            }
            return; // a repeated [THINK] inside the reasoning is dropped
        }
        if (token == markers_.think_end) {
            if (phase_ == Phase::Reasoning) {
                leave_channel(false, out);
                phase_ = Phase::Content;
            }
            return; // a stray [/THINK] in the answer is dropped
        }
    }
    if (tools_ != nullptr && token == markers_.args && phase_ == Phase::ToolName) {
        saw_args_ = true;
        verbatim_.append(tokenizer_->decoded_token(token).bytes);
        phase_ = Phase::ToolArgs;
        return;
    }
    const DecodedTokenView decoded = tokenizer_->decoded_token(token);
    // Inside a call every token is its text (a call that does not parse comes back verbatim). With tools off the
    // call markers are answer text: the client sees the call the model tried to make.
    const bool shown = !decoded.special || preserve_special_ || in_call ||
                       (tools_ == nullptr && (token == markers_.tool_calls || token == markers_.args));
    if (shown) text(decoded.bytes, out);
}

FramedOutputTerminal MistralOutputDecoder::finish() {
    FramedOutputTerminal terminal;
    if (phase_ == Phase::ToolName || phase_ == Phase::ToolArgs) {
        close_call(terminal.segments);
    } else {
        // The answer keeps its trailing whitespace; a reasoning cut off does not.
        leave_channel(phase_ == Phase::Content, terminal.segments);
    }
    terminal.tool_calls = std::move(calls_);
    calls_.clear();
    terminal.diagnostics                       = diagnostics_;
    terminal.diagnostics.structured_call_count = static_cast<std::uint32_t>(terminal.tool_calls.size());
    return terminal;
}

} // namespace ninfer::models::qwen3_5::frontend
