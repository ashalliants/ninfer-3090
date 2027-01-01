// Written for NInfer-3090 (Muse Glimmer 1.5 bring-up).
//
// Muse Glimmer's replies to channels and tool calls (glimmer_output.h): self -> reasoning, commentary and user ->
// content (a blank line between messages), tool messages -> structured calls checked against the declarations, or
// content text when they do not parse; header bytes never reach the client; a reply split anywhere between tokens
// gives the same text; the prompt's tail decides where a reply starts. The checkpoint's own response parser
// (tests/fixtures/glimmer/response_golden.json) reads the same calls. Through the output session: `<|eot|>` ends
// the request and `<|eom|>` does not, rounds of many tokens may change channel several times, stop strings and
// limits end it, and a discarded preview leaves no trace.

#include "models/qwen3_5/frontend/glimmer_output.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_contract.h"

#include <nlohmann/json.hpp>

#include <array>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace q  = ninfer::models::qwen3_5;
namespace fi = q::frontend;
using ninfer::FinishReason;
using ninfer::GeneratedToolCall;
using ninfer::OutputChannel;
using ninfer::TokenId;
using ninfer::ToolCallParseFallbackReason;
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

std::array<std::string, 256> byte_alphabet() {
    std::array<std::string, 256> out;
    std::uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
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

// One token per byte, and Glimmer's control tokens (plus <|patch|>, a special token that is not one of them).
constexpr TokenId kBos = 256, kEndOfText = 257, kEom = 258, kEot = 259, kStart = 260, kMessage = 261, kPatch = 262;

std::shared_ptr<const fi::Tokenizer> make_tokenizer() {
    static const std::shared_ptr<const fi::Tokenizer> tokenizer = [] {
        const auto alphabet = byte_alphabet();
        Json vocab          = Json::object();
        for (int b = 0; b < 256; ++b) { vocab[alphabet[static_cast<std::size_t>(b)]] = b; }
        Json added = Json::array();
        int id     = kBos;
        for (const char* special : {"<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>",
                                    "<|message|>", "<|patch|>"}) {
            added.push_back({{"id", id++}, {"content", special}, {"single_word", false}, {"lstrip", false},
                             {"rstrip", false}, {"normalized", false}, {"special", true}});
        }
        const Json root = {{"version", "1.0"}, {"added_tokens", added},
                           {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}};
        const std::string tokenizer_json = root.dump();
        const std::string generation     = Json{{"eos_token_id", Json::array({kEndOfText, kEot})}}.dump();
        return std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{tokenizer_json, "{}", generation});
    }();
    return tokenizer;
}

std::vector<TokenId> encode(std::string_view text) { return make_tokenizer()->encode(text); }

const std::string kNewTurn = "<|begin_of_text|><|start|>user<|message|>Hi<|eot|><|start|>assistant";

std::shared_ptr<const fi::ToolCallOutputContract> declared_tools() {
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}})",
        R"({"type":"function","function":{"name":"web_search","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"number"},"filters":{"type":"object"},"exact":{"type":"boolean"}}}}})"};
    return fi::build_tool_call_output_contract(tools);
}

struct Decoded {
    std::string reasoning, content;
    std::vector<std::pair<OutputChannel, std::string>> order; // the segments as published, merged per channel run
    std::vector<GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diagnostics;
};

void collect(Decoded& out, const std::vector<fi::GlimmerSegment>& segments) {
    for (const auto& segment : segments) {
        (segment.channel == OutputChannel::Reasoning ? out.reasoning : out.content) += segment.text;
        if (!out.order.empty() && out.order.back().first == segment.channel) {
            out.order.back().second += segment.text;
        } else {
            out.order.emplace_back(segment.channel, segment.text);
        }
    }
}

// The reply token by token through a fresh decoder; the stop token (if the reply ends with one) is not fed.
Decoded decode_tokens(const std::string& prompt, const std::vector<TokenId>& reply,
                      std::shared_ptr<const fi::ToolCallOutputContract> tools = declared_tools(),
                      bool preserve_special = false) {
    const std::vector<TokenId> prompt_ids = encode(prompt);
    fi::GlimmerOutputDecoder decoder(make_tokenizer(), prompt_ids, std::move(tools), 128, preserve_special);
    Decoded out;
    std::vector<fi::GlimmerSegment> segments;
    for (const TokenId token : reply) {
        if (token == kEot || token == kEndOfText) break;
        segments.clear();
        decoder.feed(token, segments);
        collect(out, segments);
    }
    fi::GlimmerOutputDecoder::Terminal terminal = decoder.finish();
    collect(out, terminal.segments);
    out.calls       = std::move(terminal.tool_calls);
    out.diagnostics = terminal.diagnostics;
    return out;
}

Decoded decode(const std::string& prompt, const std::string& reply,
               std::shared_ptr<const fi::ToolCallOutputContract> tools = declared_tools(),
               bool preserve_special = false) {
    return decode_tokens(prompt, encode(reply), std::move(tools), preserve_special);
}

bool same_json(const std::string& got, const Json& want) {
    try {
        return Json::parse(got) == want;
    } catch (const std::exception&) { return false; }
}

void channels_follow_recipients() {
    Decoded d = decode(kNewTurn, " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Answer.<|eot|>");
    expect(d.reasoning == "Think." && d.content == "Answer.", "self is reasoning, user is the answer");
    expect(d.order.size() == 2 && d.order[0].first == OutputChannel::Reasoning, "reasoning comes first");
    expect(d.calls.empty() && !d.diagnostics.marker_seen, "no tool message");

    d = decode(kNewTurn, " to=self<|message|>A<|eom|><|start|>assistant to=commentary<|message|>Looking it up.<|eom|>"
                         "<|start|>assistant to=self<|message|>B<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>");
    expect(d.reasoning == "A\n\nB", "reasoning messages are joined by a blank line: \"" + d.reasoning + "\"");
    expect(d.content == "Looking it up.\n\nDone.", "commentary and the answer are content, a blank line apart");
    expect(d.order.size() == 4, "reasoning, content, reasoning, content in order");

    d = decode(kNewTurn, " to=user<|message|>Direct.<|eot|>");
    expect(d.reasoning.empty() && d.content == "Direct.", "an answer without reasoning");
}

void text_is_split_safely() {
    // Every byte is its own token here, so 日本 and 😀 arrive a byte at a time.
    const Decoded d = decode(kNewTurn, " to=self<|message|>日本😀<|eom|><|start|>assistant to=user<|message|>é<|eot|>");
    expect(d.reasoning == "日本😀" && d.content == "é", "code points split over tokens are reassembled");
    // A message cut inside a code point ends with U+FFFD.
    std::vector<TokenId> cut_tokens = encode(" to=user<|message|>a\xe6\x97\xa5");
    cut_tokens.pop_back();
    const Decoded cut = decode_tokens(kNewTurn, cut_tokens);
    expect(cut.content == "a\xef\xbf\xbd", "an incomplete code point at the end becomes U+FFFD");
}

void tool_calls_are_parsed() {
    const Decoded d = decode(
        kNewTurn,
        " to=self<|message|>Weather.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\"> Paris </atem:parameter>\n<atem:parameter name=\"days\"> 3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>");
    expect(d.reasoning == "Weather." && d.content == "Checking.", "the tool XML is not content");
    expect(d.calls.size() == 1 && d.calls[0].name == "get_weather" &&
               same_json(d.calls[0].arguments_json, Json{{"city", " Paris "}, {"days", 3}}),
           "a declared string keeps its spaces, an integer is JSON");
    expect(d.diagnostics.marker_seen && d.diagnostics.structured_call_count == 1 &&
               d.diagnostics.fallback_reason == ToolCallParseFallbackReason::None,
           "diagnostics count the call");

    const std::vector<std::string> optional{
        R"({"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":["string","null"]},"b":{"type":"string"}}}}})"};
    const Decoded null = decode(
        kNewTurn, " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"
                  "<atem:parameter name=\"a\">null</atem:parameter>\n<atem:parameter name=\"b\">null</atem:parameter>\n"
                  "</atem:invoke>\n</atem:function_calls>",
        fi::build_tool_call_output_contract(optional));
    expect(null.calls.size() == 1 &&
               same_json(null.calls[0].arguments_json, Json{{"a", nullptr}, {"b", "null"}}),
           "only a parameter that may be null reads the bare word as null");

    const Decoded types = decode(
        kNewTurn, " to=web_search<|message|><atem:function_calls>\n<atem:invoke name=\"web_search\">\n"
                  "<atem:parameter name=\"query\">true</atem:parameter>\n<atem:parameter name=\"limit\">many</atem:parameter>\n"
                  "<atem:parameter name=\"exact\">TRUE</atem:parameter>\n<atem:parameter name=\"other\">[1]</atem:parameter>\n"
                  "<atem:parameter name=\"query\">final</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    expect(types.calls.size() == 1 &&
               same_json(types.calls[0].arguments_json,
                         Json{{"query", "final"}, {"limit", "many"}, {"exact", true}, {"other", Json::array({1})}}),
           "declared types decide strings, mismatches are kept, a repeated parameter keeps its last value: " +
               (types.calls.empty() ? std::string("no call") : types.calls[0].arguments_json));
    expect(types.diagnostics.schema_mismatch_arguments == 2 && types.diagnostics.duplicate_parameters_repaired == 1,
           "a number that is not one and an undeclared parameter are mismatches");

    const Decoded parallel = decode(
        kNewTurn, " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                  "<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
                  "<|start|>assistant to=get_weather<|message|><atem:invoke name=\"get_weather\">"
                  "<atem:parameter name=\"city\">Oslo</atem:parameter></atem:invoke>"
                  "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Bern</atem:parameter></atem:invoke><|eot|>");
    expect(parallel.calls.size() == 3 && parallel.calls[2].arguments_json == R"({"city":"Bern"})",
           "calls in consecutive messages, without the wrapper, and several in one block");
}

void unusable_tool_messages_are_content() {
    const std::string body = "<atem:function_calls>\n<atem:invoke name=\"delete_all\">\n</atem:invoke>\n</atem:function_calls>";
    Decoded d = decode(kNewTurn, " to=delete_all<|message|>" + body + "<|eot|>");
    expect(d.calls.empty() && d.content == body &&
               d.diagnostics.fallback_reason == ToolCallParseFallbackReason::UndeclaredTool,
           "a call to an undeclared tool is content text");

    d = decode(kNewTurn, " to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\">oops<|eot|>");
    expect(d.calls.empty() && d.content == "<atem:function_calls><atem:invoke name=\"get_weather\">oops" &&
               d.diagnostics.fallback_reason == ToolCallParseFallbackReason::MalformedStructure,
           "a malformed call is content text");

    d = decode(kNewTurn, " to=user<|message|>Hi.<|eom|><|start|>assistant to=get_weather<|message|>" + body + "<|eot|>",
               nullptr);
    expect(d.calls.empty() && d.content == "Hi.\n\n" + body && !d.diagnostics.marker_seen,
           "with tools off (none declared, or tool_choice none) a tool message is content text");

    d = decode(kNewTurn, " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                         "<atem:parameter name=\"city\">Par");
    expect(d.calls.empty() && d.content.ends_with("<atem:parameter name=\"city\">Par"),
           "a call cut by a limit inside a value is content text, never a call with a cut value");
    d = decode(kNewTurn, " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                         "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n");
    expect(d.calls.size() == 1 && d.content.empty(), "a call cut after its last invoke closed is kept");

    d = decode(kNewTurn, " to=a&amp;b<|message|><atem:invoke name=\"a&amp;b\"></atem:invoke><|eot|>", nullptr);
    expect(d.calls.empty(), "tools off: no call even for a well-formed message");
    const auto parsed = fi::parse_glimmer_tool_calls("<atem:invoke name=\"ns.a&amp;b&#39;\"></atem:invoke>", nullptr, 128);
    expect(parsed.calls.size() == 1 && parsed.calls[0].name == "ns.a&b'" && parsed.calls[0].arguments_json == "{}",
           "attribute entities are decoded; no contract accepts any name");
    expect(fi::parse_glimmer_tool_calls("<atem:invoke name=\"two words\"></atem:invoke>", nullptr, 128).fallback ==
               ToolCallParseFallbackReason::InvalidToolName,
           "a name with a space is not a tool name");
    expect(fi::parse_glimmer_tool_calls("<atem:invoke name=\"f\"></atem:invoke> trailing", nullptr, 128).fallback ==
               ToolCallParseFallbackReason::TrailingContent,
           "text after the calls is refused");
}

// The model adds a namespace the tool does not have: `get_weather.get_weather`, `get_weather.call` (#885).
void a_suffixed_tool_name_is_the_declared_tool() {
    const auto contract = [](std::vector<std::string> names) {
        std::vector<std::string> tools;
        for (const std::string& name : names) {
            tools.push_back(Json{{"type", "function"},
                                 {"function", {{"name", name},
                                               {"parameters", {{"type", "object"},
                                                               {"properties", {{"n", {{"type", "string"}}}}}}}}}}
                                .dump());
        }
        return fi::build_tool_call_output_contract(tools);
    };
    const auto call = [](const std::string& name, const std::shared_ptr<const fi::ToolCallOutputContract>& tools) {
        return fi::parse_glimmer_tool_calls("<atem:invoke name=\"" + name + "\"><atem:parameter name=\"n\">1</atem:parameter></atem:invoke>",
                                            tools.get(), 128);
    };
    const auto resolves = [&](const std::string& name, const std::shared_ptr<const fi::ToolCallOutputContract>& tools,
                              const std::string& want) {
        const auto parsed = call(name, tools);
        // The declared string parameter keeps "1" a string only when the call uses the tool's own schema.
        return parsed.calls.size() == 1 && parsed.calls[0].name == want &&
               parsed.calls[0].arguments_json == R"({"n":"1"})";
    };
    const auto undeclared = [&](const std::string& name,
                                const std::shared_ptr<const fi::ToolCallOutputContract>& tools) {
        const auto parsed = call(name, tools);
        return parsed.calls.empty() && parsed.fallback == ToolCallParseFallbackReason::UndeclaredTool;
    };
    const auto plain = contract({"Read", "Write"});
    expect(resolves("Read.Read", plain, "Read"), "a doubled name is the tool");
    expect(resolves("Read.call", plain, "Read"), "a made-up member of a plain tool is the tool");
    expect(undeclared("Edit.Edit", plain) && undeclared("Edit.Read", plain), "an undeclared head stays undeclared");
    expect(undeclared("Read_file", plain), "only a '.' separates the suffix");

    const auto spaced = contract({"files", "files.read"});
    expect(resolves("files.read", spaced, "files.read"), "a declared dotted name is itself");
    expect(resolves("files.files", spaced, "files"), "a doubled name is the tool even beside a namespace");
    expect(undeclared("files.delete", spaced), "an unknown member of a declared namespace stays undeclared");

    const Decoded d = decode(kNewTurn, " to=get_weather.get_weather<|message|><atem:function_calls>\n"
                                       "<atem:invoke name=\"get_weather.get_weather\">\n"
                                       "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n"
                                       "</atem:function_calls><|eot|>");
    expect(d.calls.size() == 1 && d.calls[0].name == "get_weather" && d.content.empty(),
           "the whole message is a call, not text");
}

void the_prompt_decides_the_start() {
    Decoded d = decode("<|start|>user<|message|>Count.<|eot|><|start|>assistant to=user<|message|>One, two,", " three.");
    expect(d.content == " three." && d.reasoning.empty(), "a continued answer goes on as content, with no blank line");
    d = decode("<|start|>assistant to=self<|message|>Hmm", " more<|eom|><|start|>assistant to=user<|message|>X");
    expect(d.reasoning == " more" && d.content == "X", "a continued reasoning message goes on as reasoning");
    d = decode("<|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|>R<|eom|>",
               "<|start|>assistant to=user<|message|>Y");
    expect(d.content == "Y" && d.reasoning.empty(), "after a closed message the model opens the next");
    d = decode("Once upon a time", " there was<|eot|>");
    expect(d.content == " there was", "a raw prompt's continuation is content");
    d = decode(kNewTurn, " to=user<|message|>a<|patch|>b");
    expect(d.content == "ab", "other special tokens are dropped");
    d = decode(kNewTurn, " to=user<|message|>a<|patch|>b", declared_tools(), true);
    expect(d.content == "a<|patch|>b", "or kept when special tokens are preserved");
}

void the_checkpoint_parser_agrees() {
    const Json golden = Json::parse(read_text(NINFER_SOURCE_DIR "/tests/fixtures/glimmer/response_golden.json"));
    std::size_t checked = 0;
    for (const Json& item : golden.at("cases")) {
        const std::string text = item.at("text").get<std::string>();
        const Json& parsed     = item.at("parsed");
        // Tools on, no schema: the checkpoint's parser knows none (values are JSON when they parse).
        const Decoded d = decode(kNewTurn, text, std::make_shared<fi::ToolCallOutputContract>());
        expect(d.reasoning == parsed.value("reasoning_content", std::string{}), "reasoning differs on: " + text);
        expect(d.content == parsed.value("content", std::string{}) || parsed.contains("tool_calls"),
               "content differs on: " + text);
        // With the tools declared as in the golden, the calls must match what the checkpoint's parser reads.
        std::vector<std::string> tools;
        for (const Json& tool : golden.at("tools")) tools.push_back(tool.dump());
        const Decoded declared = decode(kNewTurn, text, fi::build_tool_call_output_contract(tools));
        const Decoded free     = decode(kNewTurn, text, std::make_shared<fi::ToolCallOutputContract>());
        const Json calls       = parsed.value("tool_calls", Json::array());
        expect(free.calls.size() == calls.size() && declared.calls.size() == calls.size(),
               "call count differs on: " + text);
        for (std::size_t i = 0; i < std::min(free.calls.size(), calls.size()); ++i) {
            const Json& want = calls[i].at("function");
            expect(free.calls[i].name == want.at("name").get<std::string>() &&
                       same_json(free.calls[i].arguments_json, want.at("arguments")),
                   "call " + std::to_string(i) + " differs on: " + text + " got " + free.calls[i].arguments_json);
        }
        ++checked;
    }
    expect(checked >= 6, "every golden reply ran");
}

// ---------------------------------------------------------------- through the output session

struct SessionRun {
    std::string reasoning, content;
    std::size_t transitions = 0;
    FinishReason finish     = FinishReason::None;
    std::vector<GeneratedToolCall> calls;
    std::uint32_t reasoning_tokens = 0;
};

ninfer::StopPolicy stop_policy() {
    ninfer::StopPolicy policy;
    policy.token_ids               = {kEndOfText, kEot};
    policy.model_default_token_ids = policy.token_ids;
    return policy;
}

q::OutputSession session(const std::string& prompt, ninfer::StopPolicy policy = stop_policy(),
                         std::shared_ptr<const fi::ToolCallOutputContract> tools = declared_tools()) {
    const std::vector<TokenId> ids = encode(prompt);
    return q::OutputSessionTestAccess::make(make_tokenizer(), std::move(policy), {}, ids, std::move(tools),
                                            q::OutputSessionTestAccess::Format::Glimmer);
}

void take(SessionRun& run, q::PublishedOutput output) {
    for (const ninfer::OutputDelta& delta : output) {
        (delta.channel == OutputChannel::Reasoning ? run.reasoning : run.content) += delta.text;
        ++run.transitions;
    }
}

// `reply` in rounds of `round` tokens with `budget` tokens allowed in all.
SessionRun run_session(q::OutputSession& s, const std::string& reply, std::size_t round, std::uint32_t budget = 100000) {
    SessionRun run;
    const std::vector<TokenId> tokens = encode(reply);
    std::size_t at = 0;
    while (at < tokens.size() && run.finish == FinishReason::None) {
        const std::size_t n = std::min({round, tokens.size() - at, static_cast<std::size_t>(budget)});
        const auto decision = s.preview_model(std::span(tokens).subspan(at, n), budget, FinishReason::OutputLimit);
        take(run, s.commit_preview());
        at += decision.accepted_tokens;
        budget -= decision.accepted_tokens;
        run.finish = decision.finish_reason;
    }
    run.calls            = s.take_tool_calls();
    run.reasoning_tokens = s.reasoning_tokens();
    return run;
}

const std::string kReply =
    " to=self<|message|>Plan.<|eom|><|start|>assistant to=commentary<|message|>On it.<|eom|>"
    "<|start|>assistant to=self<|message|>More.<|eom|><|start|>assistant to=get_weather<|message|>"
    "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls><|eot|>ignored after the stop";

void the_session_ends_on_eot() {
    for (const std::size_t round : {std::size_t{1}, std::size_t{7}, std::size_t{1000}}) {
        q::OutputSession s = session(kNewTurn);
        const SessionRun run = run_session(s, kReply, round);
        const std::string label = " (rounds of " + std::to_string(round) + ")";
        expect(run.finish == FinishReason::StopToken, "<|eot|> ends the request; <|eom|> does not" + label);
        expect(run.reasoning == "Plan.\n\nMore." && run.content == "On it.", "channels" + label + ": \"" + run.reasoning +
                                                                               "\" / \"" + run.content + "\"");
        expect(run.calls.size() == 1 && run.calls[0].arguments_json == R"({"city":"Paris"})", "the call" + label);
        expect(run.reasoning_tokens == 10, "reasoning tokens are the self messages' body tokens" + label + ": " +
                                               std::to_string(run.reasoning_tokens));
        if (round == 1000) expect(run.transitions == 3, "one round publishes three channel runs");
    }
}

void stop_strings_and_limits_end_it() {
    ninfer::StopPolicy policy = stop_policy();
    policy.strings.push_back(ninfer::StopString{.text = "STOP"});
    q::OutputSession s = session(kNewTurn, policy);
    SessionRun run     = run_session(s, " to=self<|message|>no STOP here<|eom|><|start|>assistant to=user<|message|>yes STOP no<|eot|>", 3);
    expect(run.finish == FinishReason::StopString && run.content == "yes " && run.reasoning == "no STOP here",
           "a content stop string ends the answer, not the reasoning");

    q::OutputSession limited = session(kNewTurn);
    run = run_session(limited, " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                               "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                      5, 40);
    expect(run.finish == FinishReason::OutputLimit && run.calls.empty() && !run.content.empty(),
           "a call cut by the output limit comes back as text");
}

void a_discarded_preview_leaves_no_trace() {
    q::OutputSession s = session(kNewTurn);
    const std::vector<TokenId> head = encode(" to=get_weather<|message|><atem:invoke name=\"get_weather\">"
                                             "<atem:parameter name=\"city\">");
    (void)s.preview_model(head, 1000, FinishReason::OutputLimit);
    (void)s.commit_preview();
    const std::vector<TokenId> wrong = encode("Lima</atem:parameter></atem:invoke><|eot|>");
    (void)s.preview_model(wrong, 1000, FinishReason::OutputLimit);
    s.discard_preview();
    const std::vector<TokenId> right = encode("Oslo</atem:parameter></atem:invoke><|eot|>");
    const auto decision = s.preview_model(right, 1000, FinishReason::OutputLimit);
    (void)s.commit_preview();
    const auto calls = s.take_tool_calls();
    expect(decision.finish_reason == FinishReason::StopToken && calls.size() == 1 &&
               calls[0].arguments_json == R"({"city":"Oslo"})",
           "the committed call is the kept round's");
}

// A tool declaration a client sends is refused, not followed, when it nests too deeply or describes far more
// alternatives than its text has.
void hostile_tool_declarations_are_refused() {
    const auto refused = [](const std::string& parameters, bool strict) {
        const std::vector<std::string> tools{R"({"type":"function","function":{"name":"f","strict":)" +
                                             std::string(strict ? "true" : "false") + R"(,"parameters":)" +
                                             parameters + "}}"};
        try {
            (void)fi::select_tool_call_contract(fi::build_tool_call_output_contract(tools), {});
        } catch (const ninfer::RequestError&) { return true; }
        return false;
    };
    std::string deep = R"({"type":"string"})";
    for (int i = 0; i < 20'000; ++i) deep = R"({"anyOf":[)" + deep + "]}";
    expect(refused(R"({"type":"object","properties":{"x":)" + deep + "}}", false), "a deep declaration is refused");

    const auto doubling = [](int levels) {
        Json defs = Json::object();
        for (int i = 0; i < levels; ++i) {
            const Json next{{"$ref", "#/$defs/d" + std::to_string(i + 1)}};
            defs["d" + std::to_string(i)] = {{"anyOf", Json::array({next, next})}};
        }
        defs["d" + std::to_string(levels)] = {{"type", "integer"}};
        return Json{{"type", "object"},
                    {"additionalProperties", false},
                    {"properties", {{"x", {{"$ref", "#/$defs/d0"}}}}},
                    {"$defs", defs}}
            .dump();
    };
    expect(!refused(doubling(3), true), "a few alternatives by reference are accepted");
    expect(refused(doubling(24), true), "alternatives that double at every reference are refused");
}

} // namespace

int main() {
    try {
        hostile_tool_declarations_are_refused();
        channels_follow_recipients();
        text_is_split_safely();
        tool_calls_are_parsed();
        unusable_tool_messages_are_content();
        a_suffixed_tool_name_is_the_declared_tool();
        the_prompt_decides_the_start();
        the_checkpoint_parser_agrees();
        the_session_ends_on_eot();
        stop_strings_and_limits_end_it();
        a_discarded_preview_leaves_no_trace();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures == 0) { std::cout << "glimmer_output: passed\n"; }
    return g_failures == 0 ? 0 : 1;
}
