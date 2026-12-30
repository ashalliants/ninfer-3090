// Written for NInfer-3090.
//
// Muse Glimmer 1.5's constrained output (glimmer_grammar.h) through the Frontend: a JSON, grammar, choice or regex
// constraint covers the body of the `to=user` message only, after any reasoning; a required, named, single or strict
// tool call covers the `<atem:function_calls>` message; the control tokens are allowed exactly where the format has
// them, and no text, argument or request grammar can reach one. Every reply is fed one token at a time against the
// mask, then again in one round, as a speculative round does. A toy tokenizer has one token per byte.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/registry.h"

#include <nlohmann/json.hpp>

#include <array>
#include <fstream>
#include <functional>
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
using ninfer::OutputConstraint;
using ninfer::RequestErrorKind;
using ninfer::TokenId;
using ninfer::ToolChoice;
using ninfer::ToolChoiceMode;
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

constexpr TokenId kEndOfText = 257, kEom = 258, kEot = 259, kStart = 260, kMessage = 261, kPatch = 262;

const q::Frontend& frontend() {
    static const q::Frontend instance = [] {
        Json vocab         = Json::object();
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
            vocab[s] = b;
        }
        Json added = Json::array();
        int id     = 256;
        for (const char* special : {"<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>",
                                    "<|message|>", "<|patch|>"}) {
            added.push_back({{"id", id++}, {"content", special}, {"single_word", false}, {"lstrip", false},
                             {"rstrip", false}, {"normalized", false}, {"special", true}});
        }
        static const std::string tokenizer = Json{{"version", "1.0"}, {"added_tokens", added},
                                                  {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}}
                                                 .dump();
        static const std::string config     = R"({"bos_token":"<|begin_of_text|>"})";
        static const std::string generation = Json{{"eos_token_id", Json::array({kEndOfText, kEot})}}.dump();
        static const std::string chat = read_text(NINFER_SOURCE_DIR "/tests/fixtures/glimmer/chat_template.jinja");
        q::FrontendResources resources{tokenizer, config, chat, generation, {}, {}};
        resources.tokenizer =
            std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{tokenizer, config, generation});
        resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
        q::FrontendOptions options;
        options.architecture   = ninfer::models::Architecture::Glimmer;
        options.vision_enabled = false;
        options.max_context    = 1U << 16;
        return q::make_frontend(resources, options);
    }();
    return instance;
}

ninfer::ChatMessage message(ChatRole role, std::string text) {
    ninfer::ChatMessage out;
    out.role = role;
    out.parts.push_back({.kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    return out;
}

Json object(const Json& properties, const Json& required) {
    return {{"type", "object"}, {"properties", properties}, {"required", required}, {"additionalProperties", false}};
}

std::string tool(const std::string& name, const Json& parameters, bool strict = false) {
    return Json{{"type", "function"}, {"function", {{"name", name}, {"parameters", parameters}, {"strict", strict}}}}
        .dump();
}

// A request: its tools, constraint, tool choice, and optionally an answer to continue.
struct Request {
    std::vector<std::string> tools;
    std::optional<OutputConstraint> constraint;
    ToolChoice choice;
    std::string continued;
    ninfer::StopPolicy stop;

    [[nodiscard]] q::OutputSession session() const {
        ninfer::PromptInput input;
        input.messages.push_back(message(ChatRole::User, "Hi"));
        if (!continued.empty()) {
            input.messages.push_back(message(ChatRole::Assistant, continued));
            input.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        }
        input.options.tool_jsons = tools;
        return frontend().make_output_session(frontend().prepare(std::move(input)), stop, {}, {}, constraint, choice);
    }
};

struct Reply {
    std::size_t rejected_at = std::string::npos; // the first token its mask forbids
    bool may_end            = false;             // <|eot|> is allowed after it
    std::string reasoning, content;
    std::vector<ninfer::GeneratedToolCall> calls;
    FinishReason finish = FinishReason::None;
};

bool allowed(const std::vector<std::uint32_t>& words, std::size_t row, std::size_t width, TokenId token) {
    const auto id = static_cast<std::size_t>(token);
    return (words[row * width + id / 32] & (1U << (id % 32))) != 0;
}

void take(Reply& out, q::OutputSession& session) {
    for (const ninfer::OutputDelta& delta : session.commit_preview()) {
        (delta.channel == OutputChannel::Reasoning ? out.reasoning : out.content) += delta.text;
    }
}

// Feeds `tokens`, and <|eot|> when it may follow, one token at a time while the mask allows it.
Reply feed(const Request& request, const std::vector<TokenId>& tokens) {
    q::OutputSession session = request.session();
    Reply out;
    expect(session.constrained(), "the request has a grammar");
    if (!session.constrained()) return out;
    const std::size_t width = (static_cast<std::size_t>(kPatch) + 1 + 31) / 32;
    std::vector<std::uint32_t> words(width);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        (void)session.grammar_masks({}, words);
        if (!allowed(words, 0, width, tokens[i])) {
            out.rejected_at = i;
            return out;
        }
        (void)session.preview_model(std::span(&tokens[i], 1), 100000, FinishReason::OutputLimit);
        take(out, session);
    }
    (void)session.grammar_masks({}, words);
    out.may_end = allowed(words, 0, width, kEot);
    if (out.may_end) {
        const TokenId end = kEot;
        out.finish = session.preview_model(std::span(&end, 1), 100000, FinishReason::OutputLimit).finish_reason;
        take(out, session);
        out.calls = session.take_tool_calls();
    }
    return out;
}

// The same reply in rounds of `round` tokens: every draft's mask admits it, one preview is discarded and redone, and
// the text is the same.
void rounds_agree(const Request& request, const std::string& text, const Reply& single, std::size_t round) {
    q::OutputSession session    = request.session();
    std::vector<TokenId> tokens = frontend().tokenize_text(text);
    tokens.push_back(kEot);
    const std::size_t width = (static_cast<std::size_t>(kPatch) + 1 + 31) / 32;
    Reply out;
    for (std::size_t at = 0; at < tokens.size(); at += round) {
        const std::size_t count = std::min(round, tokens.size() - at);
        const auto window       = std::span(tokens).subspan(at, count);
        std::vector<std::uint32_t> words(width * count);
        const std::uint32_t dead = session.grammar_masks(window.first(count - 1), words);
        for (std::size_t i = 0; i < count; ++i) {
            expect(allowed(words, i, width, window[i]), "a drafted window's mask refuses token " + std::to_string(at + i));
        }
        expect(dead == 0, "a drafted window has no dead end");
        (void)session.preview_model(window, 100000, FinishReason::OutputLimit);
        session.discard_preview();
        out.finish = session.preview_model(window, 100000, FinishReason::OutputLimit).finish_reason;
        take(out, session);
    }
    out.calls = session.take_tool_calls();
    expect(out.reasoning == single.reasoning && out.content == single.content && out.finish == single.finish &&
               out.calls.size() == single.calls.size(),
           "rounds of " + std::to_string(round) + " give the same reply: " + text);
}

Reply accepts(const Request& request, const std::string& text, const std::string& what) {
    const Reply out = feed(request, frontend().tokenize_text(text));
    expect(out.rejected_at == std::string::npos, what + ": refused at token " + std::to_string(out.rejected_at) + " of " + text);
    expect(out.may_end && out.finish == FinishReason::StopToken, what + ": the turn cannot end after " + text);
    if (out.may_end) {
        rounds_agree(request, text, out, 7);
        rounds_agree(request, text, out, 31);
    }
    return out;
}

// The reply is refused somewhere, or cannot end where it does.
void refuses(const Request& request, const std::string& text, const std::string& what) {
    const Reply out = feed(request, frontend().tokenize_text(text));
    expect(out.rejected_at != std::string::npos || !out.may_end, what + ": accepted " + text);
}

void throws(const Request& request, RequestErrorKind kind, const std::string& what) {
    try {
        (void)request.session();
        expect(false, what + ": accepted");
    } catch (const ninfer::RequestError& error) {
        expect(error.kind() == kind, what + ": the wrong error: " + error.what());
    }
}

const std::string kThink = " to=self<|message|>Hmm, {\"a\": 日本</think>.<|eom|><|start|>assistant";
const std::string kUser  = " to=user<|message|>";
const std::string kNext  = "<|eom|><|start|>assistant";

std::string call(const std::string& name, const std::string& parameters) {
    return " to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n" + parameters +
           "</atem:invoke>\n</atem:function_calls>";
}

std::string parameter(const std::string& name, const std::string& value) {
    return "<atem:parameter name=\"" + name + "\">" + value + "</atem:parameter>\n";
}

// The issue's request (#889): a strict JSON schema.
void json_covers_the_answer_only() {
    Request request;
    request.constraint = OutputConstraint::json_schema(
        object({{"action", {{"type", "string"}}}, {"say", {{"type", "string"}}}}, {"action", "say"}).dump());
    const std::string json = R"({"action": "time", "say": "It is 13:05 <|eot|>-free."})";
    const std::string text = R"({"action": "time", "say": "It is 13:05."})";
    const Reply plain      = accepts(request, kUser + text, "a schema answer");
    expect(plain.content == text && plain.reasoning.empty(), "the answer is the JSON alone: " + plain.content);
    const Reply thought = accepts(request, kThink + kThink + kUser + text, "a schema answer after reasoning");
    expect(thought.content == text && thought.reasoning == "Hmm, {\"a\": 日本</think>.\n\nHmm, {\"a\": 日本</think>.",
           "the reasoning is free text: " + thought.reasoning);

    refuses(request, kUser + json, "a control token inside a JSON string");
    refuses(request, kUser + R"({"action": "time"})", "a missing property");
    refuses(request, kUser + "It is 13:05.", "text");
    refuses(request, kUser + text + kNext + kUser + text, "a second answer");
    refuses(request, " to=commentary<|message|>Wait.<|eom|><|start|>assistant" + kUser + text, "an update before JSON");
    refuses(request, " to=self<|message|>Only thinking.", "a turn that ends in its reasoning");
    refuses(request, text, "an answer without its header");
    refuses(request, " to=get_weather<|message|>{}", "a message to a tool");
    std::vector<TokenId> byte = frontend().tokenize_text(kUser + "{\"action\": \"");
    byte.push_back(0xff); // the frame's marker byte, as an ordinary token
    expect(feed(request, byte).rejected_at == byte.size() - 1, "the marker byte is forbidden in a string");
    byte = frontend().tokenize_text(" to=self<|message|>");
    byte.push_back(0xff);
    expect(feed(request, byte).rejected_at == byte.size() - 1, "the marker byte is forbidden in reasoning");

    Request object_request;
    object_request.constraint = OutputConstraint::json_object();
    accepts(object_request, kThink + kUser + R"({"any": [1, null]})", "JSON mode");
}

void every_constraint_kind_works() {
    Request request;
    request.constraint = OutputConstraint::choice({"yes", "no"});
    accepts(request, kThink + kUser + "no", "a choice");
    refuses(request, kUser + "maybe", "another choice");
    request.constraint = OutputConstraint::regex("(BUG|TASK)-[0-9]{4}");
    accepts(request, kUser + "BUG-0042", "a regex");
    refuses(request, kUser + "BUG-42", "a short regex match");
    request.constraint = OutputConstraint::grammar("root ::= \" \" word+\nword ::= [a-c]");
    expect(accepts(request, kUser + " abc", "a grammar").content == " abc", "the answer's leading space is kept");
    refuses(request, kUser + " abd", "text outside the grammar");
}

// A request's own grammar cannot reach the frame, whichever way it is written.
void request_grammars_cannot_name_the_frame() {
    Request request;
    for (const char* source : {"root ::= [^a]*", "root ::= ExcludeToken(97)*", "root ::= \"\\xffE\" | [b-z]*"}) {
        request.constraint = OutputConstraint::grammar(source);
        accepts(request, kUser + "bcd", std::string("text under ") + source);
        refuses(request, kUser + "b" + kNext + kUser + "b", std::string("a new message under ") + source);
        for (const char* token : {"<|eom|>", "<|start|>", "<|message|>", "<|patch|>"}) {
            refuses(request, kUser + token, std::string(token) + " under " + source);
        }
    }
    request.constraint = OutputConstraint::grammar("root ::= Token(" + std::to_string(kStart) + ")");
    throws(request, RequestErrorKind::InvalidGrammar, "a grammar that names a control token");
    request.constraint = OutputConstraint::grammar("root ::= Token(98)");
    accepts(request, kUser + "b", "a grammar that names a text token");
}

void a_continued_answer_is_constrained_from_its_start() {
    Request request;
    request.continued  = R"({"a": )";
    request.constraint = OutputConstraint::json_schema(object({{"a", {{"type", "integer"}}}}, {"a"}).dump());
    const Reply out    = accepts(request, "12}", "the rest of a continued answer");
    expect(out.content == "12}", "only the new text is published: " + out.content);
    refuses(request, "\"x\"}", "a wrong value in a continued answer");
    request.continued = "Sure: ";
    throws(request, RequestErrorKind::InvalidJsonSchema, "a continued answer outside the schema");
    request.constraint.reset();
    request.tools       = {tool("f", object(Json::object(), Json::array()))};
    request.choice.mode = ToolChoiceMode::Required;
    throws(request, RequestErrorKind::InvalidToolConstraint, "a required call after answer text");
    request.choice = {.parallel = false};
    accepts(request, "of course.", "a continued answer beside tools");
}

const Json kCity = object({{"city", {{"type", "string"}}}, {"days", {{"type", "integer"}}}}, {"city"});

void tool_choice_is_enforced() {
    Request request;
    request.tools       = {tool("get_weather", kCity), tool("web.search", object({{"q", {{"type", "string"}}}}, {"q"}))};
    request.choice.mode = ToolChoiceMode::Required;
    const std::string weather = call("get_weather", parameter("city", " Paris\n") + parameter("days", "3"));
    const std::string search  = call("web.search", parameter("q", "a < b"));
    const Reply both = accepts(request, kThink + weather + kNext + search, "two required calls");
    expect(both.calls.size() == 2 && both.calls[0].arguments_json == R"({"city":" Paris\n","days":3})" &&
               both.calls[1].name == "web.search" && both.content.empty(),
           "the calls are returned");
    refuses(request, kUser + "No.", "an answer when a call is required");
    refuses(request, call("get_wether", ""), "an undeclared tool");
    refuses(request, call("get_weather.get_weather", ""), "a suffixed tool name");
    refuses(request, " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"web.search\">\n",
            "a body that calls another tool than its header");

    request.choice = {.mode = ToolChoiceMode::Required, .allowed_names = {{"get_weather"}}, .parallel = false};
    accepts(request, weather, "a named call");
    refuses(request, search, "a call to another tool than the named one");
    refuses(request, weather + kNext + weather, "a second call when one is allowed");

    request.choice = {.parallel = false};
    accepts(request, kThink + kUser + "Sunny.", "an answer when a call is optional");
    const Reply update =
        accepts(request, " to=commentary<|message|>Looking.<|eom|><|start|>assistant" + weather, "an update, then a call");
    expect(update.content == "Looking." && update.calls.size() == 1, "the update is content");
    refuses(request, weather + kNext + weather, "two calls when parallel calls are off");

    // Ordinary tool requests stay free, as the server's basic protection is for other models' formats.
    request.choice = {};
    expect(!request.session().constrained(), "ordinary tool_choice auto generates freely");
    request.choice.mode = ToolChoiceMode::None;
    expect(!request.session().constrained(), "tool_choice none generates freely");

    request.choice = {.mode = ToolChoiceMode::Required};
    request.tools  = {tool("user", kCity)};
    throws(request, RequestErrorKind::InvalidToolConstraint, "a tool named like a recipient");
}

void strict_arguments_match_their_schema() {
    Request request;
    const Json schema = object(
        {{"text", {{"type", "string"}}},
         {"kind", {{"enum", {"1", "two"}}}},
         {"a&\"b'", {{"type", "integer"}}},
         {"options", object({{"tag", {{"type", "string"}}}, {"list", {{"type", "array"}, {"items", {{"type", "integer"}}}}}},
                            {"tag"})}},
        {"text", "kind"});
    request.tools = {tool("save", schema, true)};
    const Reply out = accepts(
        request,
        call("save", parameter("text", "line\n</parameter> \"<b>\"") + parameter("kind", "1") +
                         parameter("a&amp;&quot;b&#39;", "7") +
                         parameter("options", R"({"tag": "</atem:parameter>\"", "list": [1, 2]})")),
        "strict arguments");
    expect(out.calls.size() == 1 && Json::parse(out.calls[0].arguments_json) ==
                                        Json{{"text", "line\n</parameter> \"<b>\""},
                                             {"kind", "1"},
                                             {"a&\"b'", 7},
                                             {"options", {{"tag", "</atem:parameter>\""}, {"list", {1, 2}}}}},
           "strict arguments are read as the schema says: " + (out.calls.empty() ? "none" : out.calls[0].arguments_json));
    accepts(request, kUser + "Done.", "an answer beside a strict tool");
    refuses(request, call("save", parameter("text", "x")), "a missing argument");
    refuses(request, call("save", parameter("text", "x") + parameter("kind", "3")), "a value outside the enum");
    refuses(request, call("save", parameter("text", "x") + parameter("kind", "1") + parameter("more", "1")),
            "an undeclared argument");
}

// Without a strict schema the model picks the argument names, and they are read back unescaped like declared ones.
void free_argument_names_are_escaped() {
    Request request;
    request.tools       = {tool("save", kCity)};
    request.choice.mode = ToolChoiceMode::Required;
    const Reply out     = accepts(request, call("save", parameter("a&amp;&quot;b&#39;&lt;c&gt;", "x") + parameter("a&amp;amp;b", "y")),
                                  "escaped argument names");
    expect(out.calls.size() == 1 &&
               Json::parse(out.calls[0].arguments_json) == Json{{"a&\"b'<c>", "x"}, {"a&amp;b", "y"}},
           "free argument names are unescaped once: " + (out.calls.empty() ? "none" : out.calls[0].arguments_json));
    refuses(request, call("save", parameter("a&b", "x")), "a bare ampersand in an argument name");
    refuses(request, call("save", parameter("a&nbsp;b", "x")), "an entity the reader does not know");
    refuses(request, call("save", parameter("it's", "x")), "a bare quote in an argument name");
}

void json_and_tools_share_a_turn() {
    Request request;
    request.tools      = {tool("get_weather", kCity)};
    request.constraint = OutputConstraint::json_schema(object({{"ok", {{"type", "boolean"}}}}, {"ok"}).dump());
    accepts(request, kThink + kUser + R"({"ok": true})", "JSON beside tools");
    const Reply called = accepts(request, kThink + call("get_weather", parameter("city", "Rome")), "a call beside JSON");
    expect(called.calls.size() == 1 && called.content.empty(), "the call is returned");
    refuses(request, kUser + "Sunny.", "text beside JSON");
    // Updates are published as content, so one before the answer would leave the client content that is not JSON.
    const std::string update = " to=commentary<|message|>Looking.<|eom|><|start|>assistant";
    refuses(request, update + kUser + R"({"ok": true})", "an update before JSON beside tools");
    request.choice.parallel = false;
    refuses(request, update + kUser + R"({"ok": true})", "an update before JSON beside single calls");
    accepts(request, kThink + kUser + R"({"ok": true})", "JSON beside single calls");
    refuses(request, call("get_wether", ""), "an undeclared tool beside JSON");
    request.choice.mode = ToolChoiceMode::None;
    refuses(request, call("get_weather", parameter("city", "Rome")), "a call with tool_choice none");
    request.choice     = {};
    request.constraint = OutputConstraint::choice({"a"});
    throws(request, RequestErrorKind::InvalidChoice, "a choice beside tools");
}

void unusable_requests_are_refused() {
    Request request;
    request.constraint   = OutputConstraint::json_object();
    request.stop.strings = {ninfer::StopString{.text = "x"}};
    throws(request, RequestErrorKind::InvalidJsonSchema, "a stop string beside a constraint");
    request.stop       = {};
    request.constraint = OutputConstraint::grammar("root ::= ");
    throws(request, RequestErrorKind::InvalidGrammar, "a broken grammar");
}

} // namespace

int main() {
    try {
        json_covers_the_answer_only();
        every_constraint_kind_works();
        request_grammars_cannot_name_the_frame();
        a_continued_answer_is_constrained_from_its_start();
        tool_choice_is_enforced();
        strict_arguments_match_their_schema();
    free_argument_names_are_escaped();
        json_and_tools_share_a_turn();
        unusable_requests_are_refused();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures == 0) std::cout << "glimmer constraint checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
