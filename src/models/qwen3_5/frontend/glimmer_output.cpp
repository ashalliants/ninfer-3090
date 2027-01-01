// Written for NInfer-3090. Muse Glimmer 1.5's output format; glimmer_output.h describes it.

#include "models/qwen3_5/frontend/glimmer_output.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json       = nlohmann::json;
using Contract   = ToolCallOutputContract;
using SchemaType = Contract::SchemaType;

constexpr std::string_view kWrapperOpen   = "<atem:function_calls>";
constexpr std::string_view kWrapperClose  = "</atem:function_calls>";
constexpr std::string_view kInvokeOpen    = "<atem:invoke";
constexpr std::string_view kInvokeClose   = "</atem:invoke>";
constexpr std::string_view kParamOpen     = "<atem:parameter";
constexpr std::string_view kParamClose    = "</atem:parameter>";
constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";
// A header is a role and a recipient; one this long without its <|message|> is not a header.
constexpr std::size_t kMaxHeaderBytes = 512;

constexpr bool is_space(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

void skip_space(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && is_space(text[pos])) ++pos;
}

bool consume(std::string_view text, std::size_t& pos, std::string_view token) {
    if (text.substr(pos, token.size()) != token) return false;
    pos += token.size();
    return true;
}

std::string_view trim(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    while (begin < end && is_space(text[begin])) ++begin;
    while (end > begin && is_space(text[end - 1])) --end;
    return text.substr(begin, end - begin);
}

// The template's esc_attr, undone: &amp; &quot; &#39; &lt; &gt;.
std::string decode_attribute(std::string_view value) {
    static constexpr std::pair<std::string_view, char> kEntities[] = {
        {"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}};
    std::string out;
    out.reserve(value.size());
    for (std::size_t i = 0; i < value.size();) {
        bool decoded = false;
        if (value[i] == '&') {
            for (const auto& [entity, byte] : kEntities) {
                if (value.substr(i, entity.size()) == entity) {
                    out.push_back(byte);
                    i += entity.size();
                    decoded = true;
                    break;
                }
            }
        }
        if (!decoded) out.push_back(value[i++]);
    }
    return out;
}

// `<TAG name="VALUE">` from `pos` (just past TAG): the decoded VALUE, or nullopt when malformed.
std::optional<std::string> name_attribute(std::string_view text, std::size_t& pos) {
    const std::size_t start = pos;
    skip_space(text, pos);
    if (pos == start || !consume(text, pos, "name=\"")) return std::nullopt;
    const std::size_t close = text.find('"', pos);
    if (close == std::string_view::npos) return std::nullopt;
    const std::string_view raw = text.substr(pos, close - pos);
    pos = close + 1;
    skip_space(text, pos);
    if (!consume(text, pos, ">")) return std::nullopt;
    return decode_attribute(raw);
}

bool valid_tool_name(std::string_view name, std::size_t max_length) {
    if (name.empty() || name.size() > max_length) return false;
    return std::none_of(name.begin(), name.end(), [](char c) {
        const auto byte = static_cast<unsigned char>(c);
        return byte < 0x20 || byte == 0x7f || c == ' ' || c == '<' || c == '>' || c == '"';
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
    const bool integer = value.is_number_integer() ||
                         (value.is_number_float() && std::floor(value.get<double>()) == value.get<double>());
    return admits(types, SchemaType::Number) || (integer && admits(types, SchemaType::Integer));
}

std::string json_string(std::string_view value) { return Json(std::string(value)).dump(); }

bool ascii_case_equal(std::string_view text, std::string_view lowercase) {
    if (text.size() != lowercase.size()) return false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != lowercase[i]) return false;
    }
    return true;
}

enum class Disposition : std::uint8_t { Emitted, Omitted, Mismatch };

struct Normalized {
    Disposition disposition = Disposition::Emitted;
    std::string json;
};

Normalized normalize(std::string_view value, const Contract::Parameter* parameter) {
    // A strict tool's string (an enum without a type, a reference): the grammar wrote it raw.
    if (parameter != nullptr && parameter->encoding == Contract::Encoding::RawString) {
        return {.json = json_string(value)};
    }
    if (parameter == nullptr || parameter->policy != Contract::NormalizationPolicy::DeclaredTypes) {
        // The checkpoint's response parser: JSON when it parses, the raw text otherwise.
        const std::string_view json = trim(value);
        if (!json.empty() && Json::accept(json)) return {.json = std::string(json)};
        return {.json = json_string(value)};
    }
    if (admits(parameter->types, SchemaType::String)) {
        // Strings are written bare, so a string-or-null parameter's null is the bare word.
        if (value == "null" && admits(parameter->types, SchemaType::Null)) return {.json = "null"};
        return {.json = json_string(value)};
    }
    const std::string_view json = trim(value);
    if (json.empty()) return {.disposition = Disposition::Omitted};
    if (Json::accept(json)) {
        const Json parsed = Json::parse(json);
        return {.disposition = admits_value(parameter->types, parsed) ? Disposition::Emitted : Disposition::Mismatch,
                .json        = std::string(json)};
    }
    if (admits(parameter->types, SchemaType::Boolean)) {
        if (ascii_case_equal(json, "true")) return {.json = "true"};
        if (ascii_case_equal(json, "false")) return {.json = "false"};
    }
    return {.disposition = Disposition::Mismatch, .json = json_string(value)};
}

// Where the value starting at `pos` ends: its first closing tag. A strict tool's JSON value may quote the tag inside
// a string, so there it is the first one outside a string.
std::size_t parameter_close(std::string_view body, std::size_t pos, const Contract::Parameter* parameter) {
    if (parameter == nullptr || parameter->encoding != Contract::Encoding::Json) return body.find(kParamClose, pos);
    bool quoted = false;
    for (; pos < body.size(); ++pos) {
        if (quoted) {
            if (body[pos] == '\\') {
                ++pos;
            } else if (body[pos] == '"') {
                quoted = false;
            }
        } else if (body[pos] == '"') {
            quoted = true;
        } else if (body.substr(pos, kParamClose.size()) == kParamClose) {
            return pos;
        }
    }
    return std::string_view::npos;
}

const Contract::Tool* find_tool(const Contract* contract, std::string_view name) {
    if (contract == nullptr) return nullptr;
    const auto it = std::find_if(contract->tools.begin(), contract->tools.end(),
                                 [&](const Contract::Tool& tool) { return tool.name == name; });
    return it == contract->tools.end() ? nullptr : &*it;
}

// The declared tool a generated name calls. The system prompt's examples write names as `NAMESPACE.FUNCTION`,
// so the model sometimes calls a plain tool `Read` as `Read.Read` or `Read.call` (#885). When the name itself
// is not declared, its part before the first '.' is the tool if that part is declared, and either the name
// doubles it or no declared tool lives under `HEAD.` (there, an unknown member stays unknown).
const Contract::Tool* resolve_tool(const Contract* contract, std::string_view name) {
    if (const Contract::Tool* exact = find_tool(contract, name)) return exact;
    const std::size_t dot = name.find('.');
    if (contract == nullptr || dot == std::string_view::npos) return nullptr;
    const std::string_view head = name.substr(0, dot);
    const Contract::Tool* tool  = find_tool(contract, head);
    if (tool == nullptr || name.substr(dot + 1) == head) return tool;
    const std::string_view space = name.substr(0, dot + 1);
    const bool namespaced = std::any_of(contract->tools.begin(), contract->tools.end(),
                                        [&](const Contract::Tool& t) { return t.name.starts_with(space); });
    return namespaced ? nullptr : tool;
}

} // namespace

GlimmerControlTokens GlimmerControlTokens::find(const Tokenizer& tokenizer) {
    GlimmerControlTokens tokens;
    const std::pair<std::string_view, TokenId*> wanted[] = {
        {"<|start|>", &tokens.start},       {"<|message|>", &tokens.message},
        {"<|eom|>", &tokens.end_message},   {"<|eot|>", &tokens.end_turn},
        {"<|end_of_text|>", &tokens.end_of_text}};
    for (const AddedToken& added : tokenizer.added_tokens()) {
        for (const auto& [text, id] : wanted) {
            if (added.content == text && added.special) *id = added.id;
        }
    }
    for (const auto& [text, id] : wanted) {
        if (*id < 0) {
            throw std::invalid_argument("Muse Glimmer tokenizer lacks the special token " + std::string(text));
        }
    }
    return tokens;
}

GlimmerToolCallParse parse_glimmer_tool_calls(std::string_view body, const ToolCallOutputContract* contract,
                                              std::size_t max_tool_name_length) {
    GlimmerToolCallParse result;
    const auto fail = [&](ToolCallParseFallbackReason reason) {
        result.calls.clear();
        result.schema_mismatch_arguments     = 0;
        result.empty_arguments_omitted       = 0;
        result.duplicate_parameters_repaired = 0;
        result.fallback                      = reason;
        return result;
    };
    std::size_t pos = 0;
    skip_space(body, pos);
    const bool wrapped = consume(body, pos, kWrapperOpen);
    for (;;) {
        skip_space(body, pos);
        if (wrapped && consume(body, pos, kWrapperClose)) break;
        if (pos == body.size()) break; // complete invokes whose wrapper never closed
        if (!consume(body, pos, kInvokeOpen)) {
            return fail(result.calls.empty() ? ToolCallParseFallbackReason::MalformedStructure
                                             : ToolCallParseFallbackReason::TrailingContent);
        }
        const std::optional<std::string> name = name_attribute(body, pos);
        if (!name) return fail(ToolCallParseFallbackReason::MalformedStructure);
        if (!valid_tool_name(*name, max_tool_name_length)) return fail(ToolCallParseFallbackReason::InvalidToolName);
        const Contract::Tool* tool = resolve_tool(contract, *name);
        if (contract != nullptr && !contract->tools.empty() && tool == nullptr) {
            return fail(ToolCallParseFallbackReason::UndeclaredTool);
        }

        std::vector<std::pair<std::string, std::string>> arguments; // name, JSON text; in first-seen order
        for (;;) {
            skip_space(body, pos);
            if (consume(body, pos, kInvokeClose)) break;
            if (!consume(body, pos, kParamOpen)) return fail(ToolCallParseFallbackReason::MalformedStructure);
            const std::optional<std::string> key = name_attribute(body, pos);
            if (!key || key->empty()) return fail(ToolCallParseFallbackReason::MalformedStructure);
            const Contract::Parameter* parameter = nullptr;
            if (tool != nullptr) {
                const auto it = std::find_if(tool->parameters.begin(), tool->parameters.end(),
                                             [&](const Contract::Parameter& p) { return p.name == *key; });
                if (it != tool->parameters.end()) parameter = &*it;
            }
            const std::size_t close = parameter_close(body, pos, parameter);
            if (close == std::string_view::npos) return fail(ToolCallParseFallbackReason::MalformedStructure);
            const std::string_view value = body.substr(pos, close - pos);
            pos = close + kParamClose.size();
            Normalized normalized = normalize(value, parameter);
            if (tool != nullptr && parameter == nullptr) normalized.disposition = Disposition::Mismatch;
            if (normalized.disposition == Disposition::Omitted) {
                ++result.empty_arguments_omitted;
                continue;
            }
            if (normalized.disposition == Disposition::Mismatch) ++result.schema_mismatch_arguments;
            const auto existing = std::find_if(arguments.begin(), arguments.end(),
                                               [&](const auto& entry) { return entry.first == *key; });
            if (existing != arguments.end()) {
                ++result.duplicate_parameters_repaired;
                existing->second = std::move(normalized.json);
            } else {
                arguments.emplace_back(*key, std::move(normalized.json));
            }
        }
        std::string json = "{";
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            if (i != 0) json.push_back(',');
            json += json_string(arguments[i].first);
            json.push_back(':');
            json += arguments[i].second;
        }
        json.push_back('}');
        result.calls.push_back(GeneratedToolCall{.name = tool != nullptr ? tool->name : *name, .arguments_json = std::move(json)});
    }
    skip_space(body, pos);
    if (pos != body.size()) return fail(ToolCallParseFallbackReason::TrailingContent);
    if (result.calls.empty()) return fail(ToolCallParseFallbackReason::MalformedStructure);
    return result;
}

GlimmerOutputDecoder::GlimmerOutputDecoder(std::shared_ptr<const Tokenizer> tokenizer, std::span<const TokenId> prompt,
                                           std::shared_ptr<const ToolCallOutputContract> tools,
                                           std::size_t max_tool_name_length, bool preserve_special)
    : tokenizer_(std::move(tokenizer)), tools_(std::move(tools)), control_(GlimmerControlTokens::find(*tokenizer_)),
      max_tool_name_length_(max_tool_name_length), preserve_special_(preserve_special) {
    // Where the prompt leaves off: the last message it opens.
    const auto start = std::find(prompt.rbegin(), prompt.rend(), control_.start);
    if (start == prompt.rend()) return; // no message: free text
    const auto tail = prompt.subspan(static_cast<std::size_t>(prompt.rend() - start));
    std::string header;
    std::size_t index = 0;
    for (; index < tail.size() && tail[index] != control_.message; ++index) {
        const DecodedTokenView decoded = tokenizer_->decoded_token(tail[index]);
        if (!decoded.special) header.append(decoded.bytes);
    }
    open_header(std::move(header));
    if (index == tail.size()) return; // the header is open: the model writes the rest of it
    enter_body();
    for (++index; index < tail.size(); ++index) {
        const TokenId token = tail[index];
        if (token == control_.end_message || token == control_.end_turn || token == control_.end_of_text) {
            // A closed message: the model opens the next one.
            phase_ = Phase::Between;
            header_.clear();
            tool_body_.reset();
            return;
        }
        const DecodedTokenView decoded = tokenizer_->decoded_token(token);
        if (kind_ == Kind::Tool && (!decoded.special || preserve_special_)) tool_body_.append(decoded.bytes);
    }
    // A continued message: its body so far is the prompt's, already published by the caller.
    message_written_ = true;
}

void GlimmerOutputDecoder::SharedText::append(std::string_view bytes) {
    if (!buffer_) buffer_ = std::make_shared<std::string>();
    if (buffer_->size() != size_) buffer_->resize(size_); // a discarded copy's bytes
    buffer_->append(bytes);
    size_ = buffer_->size();
}

void GlimmerOutputDecoder::open_header(std::string seed) {
    phase_  = Phase::Header;
    header_ = std::move(seed);
    tool_body_.reset();
    message_written_ = false;
}

void GlimmerOutputDecoder::enter_body() {
    // "assistant to=self", "assistant to=functions.get_weather", "tool get_weather", ...
    const std::string_view header = trim(header_);
    const std::size_t role_end    = std::min(header.find_first_of(" \t\r\n"), header.size());
    const std::string_view role   = header.substr(0, role_end);
    std::string_view recipient;
    for (std::size_t pos = role_end; pos < header.size();) {
        while (pos < header.size() && is_space(header[pos])) ++pos;
        const std::size_t end = std::min(header.find_first_of(" \t\r\n", pos), header.size());
        const std::string_view word = header.substr(pos, end - pos);
        if (word.starts_with("to=")) recipient = word.substr(3);
        pos = end;
    }
    phase_ = Phase::Body;
    if (role == "assistant" && recipient == "self") {
        kind_ = Kind::Reasoning;
    } else if (role == "assistant" && !recipient.empty() && recipient != "user" && recipient != "commentary" &&
               tools_ != nullptr) {
        kind_      = Kind::Tool;
        tool_seen_ = true;
        diagnostics_.marker_seen = true;
    } else {
        // The answer, an update, a message to a tool when tools are off, or a turn for another role:
        // visible text.
        kind_ = Kind::Visible;
    }
}

void GlimmerOutputDecoder::publish(OutputChannel channel, std::string text, std::vector<GlimmerSegment>& out) {
    if (text.empty()) return;
    channel_written_[channel == OutputChannel::Reasoning ? 1 : 0] = true;
    if (!out.empty() && out.back().channel == channel) {
        out.back().text += text;
    } else {
        out.push_back(GlimmerSegment{.channel = channel, .text = std::move(text)});
    }
}

void GlimmerOutputDecoder::flush_utf8(std::vector<GlimmerSegment>& out) {
    if (utf8_pending_.empty()) return;
    std::string text = take_complete_utf8(utf8_pending_);
    if (!utf8_pending_.empty()) {
        // A message ended inside a code point.
        utf8_pending_.clear();
        text.append(kUtf8Replacement);
    }
    publish(utf8_channel_, std::move(text), out);
}

void GlimmerOutputDecoder::emit(OutputChannel channel, std::string_view bytes, std::vector<GlimmerSegment>& out) {
    if (bytes.empty()) return;
    if (!utf8_pending_.empty() && utf8_channel_ != channel) flush_utf8(out);
    if (!message_written_) {
        message_written_ = true;
        if (channel_written_[channel == OutputChannel::Reasoning ? 1 : 0]) publish(channel, "\n\n", out);
    }
    utf8_channel_ = channel;
    utf8_pending_.append(bytes);
    publish(channel, take_complete_utf8(utf8_pending_), out);
}

void GlimmerOutputDecoder::close_message(std::vector<GlimmerSegment>& out) {
    flush_utf8(out);
    if (phase_ == Phase::Body && kind_ == Kind::Tool) {
        GlimmerToolCallParse parsed = parse_glimmer_tool_calls(tool_body_.view(), tools_.get(), max_tool_name_length_);
        diagnostics_.schema_mismatch_arguments += parsed.schema_mismatch_arguments;
        diagnostics_.empty_arguments_omitted += parsed.empty_arguments_omitted;
        diagnostics_.duplicate_parameters_repaired += parsed.duplicate_parameters_repaired;
        if (parsed.fallback == ToolCallParseFallbackReason::None) {
            diagnostics_.structured_call_count += static_cast<std::uint32_t>(parsed.calls.size());
            for (GeneratedToolCall& call : parsed.calls) calls_.push_back(std::move(call));
        } else {
            // Not a call this request can return: the text the model wrote, as content.
            if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
                diagnostics_.fallback_reason = parsed.fallback;
            }
            emit(OutputChannel::Content, tool_body_.view(), out);
            flush_utf8(out);
        }
    }
    // A header the model never finished (no <|message|>) is dropped.
    phase_ = Phase::Between;
    header_.clear();
    tool_body_.reset();
    message_written_ = false;
}

void GlimmerOutputDecoder::feed(TokenId token, std::vector<GlimmerSegment>& out) {
    if (token == control_.start) {
        if (phase_ == Phase::Body || phase_ == Phase::Header) close_message(out);
        flush_utf8(out);
        open_header({});
        return;
    }
    if (token == control_.message) {
        if (phase_ == Phase::Header) enter_body();
        return;
    }
    if (token == control_.end_message || token == control_.end_turn || token == control_.end_of_text) {
        if (phase_ == Phase::Body || phase_ == Phase::Header) close_message(out);
        return;
    }
    const DecodedTokenView decoded = tokenizer_->decoded_token(token);
    if (decoded.special && !preserve_special_) return;
    switch (phase_) {
    case Phase::Text:
    case Phase::Between:
        // Text outside any message (a raw prompt, or the model skipping a header): visible.
        emit(OutputChannel::Content, decoded.bytes, out);
        return;
    case Phase::Header:
        header_.append(decoded.bytes);
        if (header_.size() > kMaxHeaderBytes) {
            // Not a header after all: the text is the model's, shown as it is.
            std::string text = std::move(header_);
            phase_ = Phase::Text;
            header_.clear();
            emit(OutputChannel::Content, text, out);
        }
        return;
    case Phase::Body:
        switch (kind_) {
        case Kind::Reasoning:
            emit(OutputChannel::Reasoning, decoded.bytes, out);
            return;
        case Kind::Visible:
            emit(OutputChannel::Content, decoded.bytes, out);
            return;
        case Kind::Tool:
            tool_body_.append(decoded.bytes);
            return;
        }
    }
}

bool GlimmerOutputDecoder::in_reasoning() const noexcept {
    return phase_ == Phase::Body && kind_ == Kind::Reasoning;
}

GlimmerOutputDecoder::Terminal GlimmerOutputDecoder::finish() {
    Terminal terminal;
    if (phase_ == Phase::Body || phase_ == Phase::Header) {
        close_message(terminal.segments);
    } else {
        flush_utf8(terminal.segments);
    }
    terminal.tool_calls  = std::move(calls_);
    calls_.clear();
    terminal.diagnostics = diagnostics_;
    terminal.diagnostics.structured_call_count = static_cast<std::uint32_t>(terminal.tool_calls.size());
    return terminal;
}

} // namespace ninfer::models::qwen3_5::frontend
