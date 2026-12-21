// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// Mistral 5's replies to channels and tool calls (mistral_output.h): [THINK]reasoning[/THINK] -> the Reasoning
// channel, the rest -> Content, [TOOL_CALLS]name[ARGS]{json} -> structured calls when they parse, content text
// (verbatim, markers included) when they do not. vLLM's Mistral parser reads the same replies
// (tests/fixtures/nemochonk/output_golden.json, from tools/nemochonk/output_golden.py) to the same reasoning,
// content and calls. Text streams token by token and gives the same result however the reply is cut into rounds;
// a reply without [THINK] is all answer; the prompt's last marker decides where a reply starts. Through the
// output session: </s> ends the request, limits and stop strings end it mid-reasoning or mid-call, raw output
// keeps every marker, and a discarded preview leaves no trace.
//
// The replies are decoded with a toy tokenizer (one token per byte, Mistral's markers as added tokens) and, when
// NINFER_NEMOCHONK_TOKENIZER_DIR names the converted files (tools/convert/tekken.py's write()), also with the
// real Tekken tokenizer and the golden's own token ids.

#include "models/qwen3_5/frontend/mistral_output.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_contract.h"

#include <nlohmann/json.hpp>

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
using ninfer::FinishReason;
using ninfer::GeneratedToolCall;
using ninfer::OutputChannel;
using ninfer::TokenId;
using ninfer::ToolCallParseFallbackReason;
using Json   = nlohmann::json;
using Format = q::OutputSessionTestAccess::Format;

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

// A tokenizer, its marker ids, and how a reply's text becomes tokens.
struct Tok {
    std::string name;
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    fi::MistralControlTokens markers;
    TokenId eos  = -1;
    bool real    = false;

    // Text with markers matched as tokens (prompts and replies written with them).
    [[nodiscard]] std::vector<TokenId> encode(std::string_view text) const { return tokenizer->encode(text); }
    // Text only: marker spellings in it stay text (the toy spells every byte; the real tokenizer is given no
    // marker text here).
    [[nodiscard]] std::vector<TokenId> plain(std::string_view text) const {
        if (real) return tokenizer->encode(text);
        std::vector<TokenId> out;
        for (const char c : text) out.push_back(static_cast<unsigned char>(c));
        return out;
    }
    [[nodiscard]] TokenId marker(std::string_view text) const {
        if (text == "[THINK]") return markers.think;
        if (text == "[/THINK]") return markers.think_end;
        if (text == "[TOOL_CALLS]") return markers.tool_calls;
        if (text == "[ARGS]") return markers.args;
        return -1;
    }
    [[nodiscard]] std::vector<TokenId> pieces(const Json& list) const {
        std::vector<TokenId> out;
        for (const Json& piece : list) {
            const std::string text = piece.get<std::string>();
            if (const TokenId id = marker(text); id >= 0) {
                out.push_back(id);
            } else {
                const auto ids = plain(text);
                out.insert(out.end(), ids.begin(), ids.end());
            }
        }
        return out;
    }
};

// One token per byte, then Mistral's specials as added tokens ([THINK] and [/THINK] not special, as in Tekken).
constexpr TokenId kToyEos = 257;

Tok make_toy() {
    const auto alphabet = byte_alphabet();
    Json vocab          = Json::object();
    for (int b = 0; b < 256; ++b) { vocab[alphabet[static_cast<std::size_t>(b)]] = b; }
    Json added = Json::array();
    int id     = 256;
    for (const char* special : {"<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
                                "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[CALL_ID]"}) {
        const bool control = std::string_view(special).find("THINK") == std::string_view::npos;
        added.push_back({{"id", id++}, {"content", special}, {"single_word", false}, {"lstrip", false},
                         {"rstrip", false}, {"normalized", false}, {"special", control}});
    }
    const Json root = {{"version", "1.0"}, {"added_tokens", added},
                       {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}};
    const std::string generation = Json{{"eos_token_id", Json::array({kToyEos})}}.dump();
    Tok tok;
    tok.name      = "toy";
    tok.tokenizer = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{root.dump(), "{}", generation});
    tok.markers   = fi::MistralControlTokens::find(*tok.tokenizer);
    tok.eos       = kToyEos;
    return tok;
}

std::optional<Tok> make_real() {
    const char* dir = std::getenv("NINFER_NEMOCHONK_TOKENIZER_DIR");
    if (dir == nullptr || *dir == '\0') return std::nullopt;
    const std::string root = dir;
    static const std::string tokenizer_json = read_text(root + "/tokenizer.json");
    static const std::string config         = read_text(root + "/tokenizer_config.json");
    static const std::string generation     = read_text(root + "/generation_config.json");
    Tok tok;
    tok.name      = "tekken";
    tok.tokenizer = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{tokenizer_json, config, generation});
    tok.markers   = fi::MistralControlTokens::find(*tok.tokenizer);
    tok.eos       = 2;
    tok.real      = true;
    return tok;
}

std::shared_ptr<const fi::ToolCallOutputContract> declared_tools() {
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}})",
        R"({"type":"function","function":{"name":"web_search","parameters":{"type":"object","properties":{"query":{"type":"string"},"filters":{"type":"object"}}}}})"};
    return fi::build_tool_call_output_contract(tools);
}

const std::string kNewTurn = "<s>[INST]What is the weather?[/INST]";

struct Decoded {
    std::string reasoning, content;
    std::string streamed_reasoning, streamed_content; // published by feed(), before the turn ended
    std::vector<GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diagnostics;
};

void collect(Decoded& out, const std::vector<fi::OutputSegment>& segments, bool streamed) {
    for (const auto& segment : segments) {
        const bool reasoning = segment.channel == OutputChannel::Reasoning;
        (reasoning ? out.reasoning : out.content) += segment.text;
        if (streamed) (reasoning ? out.streamed_reasoning : out.streamed_content) += segment.text;
    }
}

// The reply token by token through a fresh decoder; a stop token ends it and is not fed.
Decoded decode_tokens(const Tok& tok, const std::vector<TokenId>& prompt, const std::vector<TokenId>& reply,
                      std::shared_ptr<const fi::ToolCallOutputContract> tools = declared_tools(),
                      bool preserve_special = false) {
    fi::MistralOutputDecoder decoder(tok.tokenizer, prompt, std::move(tools), 128, preserve_special);
    Decoded out;
    std::vector<fi::OutputSegment> segments;
    for (const TokenId token : reply) {
        if (token == tok.eos) break;
        segments.clear();
        decoder.feed(token, segments);
        collect(out, segments, true);
    }
    fi::FramedOutputTerminal terminal = decoder.finish();
    collect(out, terminal.segments, false);
    out.calls       = std::move(terminal.tool_calls);
    out.diagnostics = terminal.diagnostics;
    return out;
}

Decoded decode(const Tok& tok, const std::string& reply,
               std::shared_ptr<const fi::ToolCallOutputContract> tools = declared_tools(),
               const std::string& prompt = kNewTurn, bool preserve_special = false) {
    return decode_tokens(tok, tok.encode(prompt), tok.encode(reply), std::move(tools), preserve_special);
}

std::string calls_text(const std::vector<GeneratedToolCall>& calls) {
    std::string out;
    for (const auto& call : calls) out += call.name + " " + call.arguments_json + "; ";
    return out;
}

// ---------------------------------------------------------------- through the output session

struct SessionRun {
    std::string reasoning, content;
    FinishReason finish = FinishReason::None;
    std::vector<GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diagnostics;
    std::uint32_t reasoning_tokens = 0;
};

ninfer::StopPolicy stop_policy(const Tok& tok) {
    ninfer::StopPolicy policy;
    policy.token_ids               = {tok.eos};
    policy.model_default_token_ids = policy.token_ids;
    return policy;
}

q::OutputSession session(const Tok& tok, ninfer::StopPolicy policy, ninfer::OutputOptions output = {},
                         std::shared_ptr<const fi::ToolCallOutputContract> tools = declared_tools(),
                         const std::string& prompt = kNewTurn) {
    const std::vector<TokenId> ids = tok.encode(prompt);
    return q::OutputSessionTestAccess::make(tok.tokenizer, std::move(policy), output, ids, std::move(tools),
                                            Format::Mistral);
}

// `tokens` in rounds of `round` with `budget` tokens allowed in all.
SessionRun run_session(q::OutputSession& s, const std::vector<TokenId>& tokens, std::size_t round,
                       std::uint32_t budget = 100000) {
    SessionRun run;
    std::size_t at = 0;
    while (at < tokens.size() && run.finish == FinishReason::None) {
        const std::size_t n = std::min({round, tokens.size() - at, static_cast<std::size_t>(budget)});
        const auto decision = s.preview_model(std::span(tokens).subspan(at, n), budget, FinishReason::OutputLimit);
        for (const ninfer::OutputDelta& delta : s.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? run.reasoning : run.content) += delta.text;
        }
        at += decision.accepted_tokens;
        budget -= decision.accepted_tokens;
        run.finish = decision.finish_reason;
    }
    run.calls            = s.take_tool_calls();
    run.diagnostics      = s.tool_call_parse_diagnostics();
    run.reasoning_tokens = s.reasoning_tokens();
    return run;
}

// ---------------------------------------------------------------- the checks

void vllm_reads_the_same(const Tok& tok) {
    const Json golden = Json::parse(read_text(NINFER_SOURCE_DIR "/tests/fixtures/nemochonk/output_golden.json"));
    std::size_t checked = 0;
    for (const Json& item : golden.at("cases")) {
        const std::string label = tok.name + " " + item.at("name").get<std::string>();
        // The real tokenizer decodes the golden's own ids; the toy spells the same pieces.
        std::vector<TokenId> ids = tok.real ? item.at("ids").get<std::vector<TokenId>>() : tok.pieces(item.at("pieces"));
        const std::vector<TokenId> prompt = tok.encode(kNewTurn);
        const Decoded d                   = decode_tokens(tok, prompt, ids);
        const std::string want_reasoning  = item.at("reasoning").get<std::string>();
        const std::string want_content    = item.at("content").get<std::string>();
        expect(d.reasoning == want_reasoning, label + ": reasoning \"" + d.reasoning + "\" want \"" + want_reasoning + "\"");
        expect(d.content == want_content, label + ": content \"" + d.content + "\" want \"" + want_content + "\"");
        const Json& want_calls = item.at("calls");
        bool calls_match       = d.calls.size() == want_calls.size();
        for (std::size_t i = 0; calls_match && i < d.calls.size(); ++i) {
            calls_match = d.calls[i].name == want_calls[i].at("name").get<std::string>() &&
                          d.calls[i].arguments_json == want_calls[i].at("arguments").get<std::string>();
        }
        expect(calls_match, label + ": calls " + calls_text(d.calls));
        expect(d.diagnostics.fallback_reason == ToolCallParseFallbackReason::None &&
                   d.diagnostics.structured_call_count == d.calls.size() &&
                   d.diagnostics.marker_seen == !want_calls.empty(),
               label + ": diagnostics");

        // The same reply through the output session, in rounds of 1, 3 and all its tokens, ended by </s>.
        ids.push_back(tok.eos);
        for (const std::size_t round : {std::size_t{1}, std::size_t{3}, ids.size()}) {
            q::OutputSession s   = session(tok, stop_policy(tok));
            const SessionRun run = run_session(s, ids, round);
            const std::string at = label + " (session, rounds of " + std::to_string(round) + ")";
            expect(run.finish == FinishReason::StopToken, at + ": </s> ends the request");
            expect(run.reasoning == want_reasoning && run.content == want_content,
                   at + ": channels \"" + run.reasoning + "\" / \"" + run.content + "\"");
            bool same = run.calls.size() == d.calls.size();
            for (std::size_t i = 0; same && i < run.calls.size(); ++i) {
                same = run.calls[i].name == d.calls[i].name && run.calls[i].arguments_json == d.calls[i].arguments_json;
            }
            expect(same, at + ": calls " + calls_text(run.calls));
        }
        ++checked;
    }
    expect(checked == golden.at("count").get<std::size_t>() && checked >= 10, tok.name + ": every golden reply ran");
}

void text_streams_token_by_token(const Tok& tok) {
    const Decoded d = decode(tok, "[THINK]First, the plan.\n\n[/THINK]Hello world, again.\n</s>");
    expect(d.reasoning == "First, the plan." && d.content == "Hello world, again.\n", tok.name + ": channels");
    expect(d.streamed_reasoning == d.reasoning, tok.name + ": the reasoning was published as it came");
    expect(d.streamed_content == "Hello world, again.",
           tok.name + ": the answer was published as it came (only its trailing whitespace waited): \"" +
               d.streamed_content + "\"");

    // A call's JSON streams in pieces and is held: nothing of it is published before the turn ends.
    const Decoded call = decode(tok, "Looking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Kraków\", \"days\": 2}</s>");
    expect(call.streamed_content == "Looking." && call.content == "Looking." && call.calls.size() == 1 &&
               call.calls[0].arguments_json == "{\"city\": \"Kraków\", \"days\": 2}",
           tok.name + ": a call is held whole until the turn ends");

    if (tok.real) return;
    // The toy spells every byte, so 日本, 😀 and é arrive a byte at a time.
    const Decoded utf8 = decode(tok, "[THINK]日本😀[/THINK]é</s>");
    expect(utf8.reasoning == "日本😀" && utf8.content == "é", "code points split over tokens are reassembled");
    std::vector<TokenId> cut = tok.encode("[THINK]a\xe6\x97\xa5");
    cut.pop_back();
    const Decoded cut_reasoning = decode_tokens(tok, tok.encode(kNewTurn), cut);
    expect(cut_reasoning.reasoning == "a\xef\xbf\xbd", "a code point cut by the end becomes U+FFFD");
}

void marker_text_is_only_text(const Tok& tok) {
    if (tok.real) return; // the real tokenizer always encodes the spelling as the marker
    // The markers spelt byte by byte, as a model writes them when it quotes them, change nothing.
    std::vector<TokenId> reply     = tok.encode("[THINK]");
    const auto quoted              = tok.plain("see [/THINK] and [TOOL_CALLS]x[ARGS]{}");
    reply.insert(reply.end(), quoted.begin(), quoted.end());
    reply.push_back(tok.markers.think_end);
    const auto answer = tok.plain("ok [THINK] fine");
    reply.insert(reply.end(), answer.begin(), answer.end());
    const Decoded d = decode_tokens(tok, tok.encode(kNewTurn), reply);
    expect(d.reasoning == "see [/THINK] and [TOOL_CALLS]x[ARGS]{}" && d.content == "ok [THINK] fine" && d.calls.empty(),
           "quoted marker text stays text: \"" + d.reasoning + "\" / \"" + d.content + "\"");
}

void reasoning_is_optional(const Tok& tok) {
    // reasoning_effort low may skip [THINK]: the whole reply is the answer.
    const Decoded d = decode(tok, "Paris.</s>");
    expect(d.reasoning.empty() && d.content == "Paris.", tok.name + ": a reply without [THINK] is the answer");
    q::OutputSession s   = session(tok, stop_policy(tok));
    const SessionRun run = run_session(s, tok.encode("Paris.</s>"), 2);
    expect(run.reasoning.empty() && run.content == "Paris." && run.reasoning_tokens == 0,
           tok.name + ": no reasoning tokens without [THINK]");

    // A repeated [THINK] inside the reasoning and a stray [/THINK] in the answer are dropped.
    const Decoded odd = decode(tok, "[THINK]a[THINK]b[/THINK]c[/THINK]d</s>");
    expect(odd.reasoning == "ab" && odd.content == "cd", tok.name + ": stray markers are dropped");
    // A blank before [THINK] is not an answer.
    const Decoded lead = decode(tok, "\n[THINK]r[/THINK]x</s>");
    expect(lead.reasoning == "r" && lead.content == "x", tok.name + ": whitespace before [THINK] is dropped");
}

void reasoning_tokens_are_counted() {
    const Tok tok        = make_toy();
    q::OutputSession s   = session(tok, stop_policy(tok));
    const SessionRun run = run_session(s, tok.encode("[THINK]abc[/THINK]xy</s>"), 4);
    expect(run.reasoning_tokens == 3, "reasoning tokens are the tokens inside [THINK]: " +
                                          std::to_string(run.reasoning_tokens));
}

void calls_that_do_not_parse_are_content(const Tok& tok) {
    const auto tools = declared_tools();
    struct Case {
        const char* reply;
        std::string content;
        std::size_t calls;
        ToolCallParseFallbackReason reason;
    };
    const Case cases[] = {
        {"[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa", 0,
         ToolCallParseFallbackReason::MalformedStructure},
        {"[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]web_search[ARGS]{\"query\": \"x",
         "[TOOL_CALLS]web_search[ARGS]{\"query\": \"x", 1, ToolCallParseFallbackReason::MalformedStructure},
        {"[TOOL_CALLS]delete_everything[ARGS]{}", "[TOOL_CALLS]delete_everything[ARGS]{}", 0,
         ToolCallParseFallbackReason::UndeclaredTool},
        {"[TOOL_CALLS]get_weather</s>", "[TOOL_CALLS]get_weather", 0, ToolCallParseFallbackReason::MalformedStructure},
        {"[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"} and more</s>",
         "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"} and more", 0, ToolCallParseFallbackReason::TrailingContent},
        {"[TOOL_CALLS]get_weather[ARGS][1, 2]</s>", "[TOOL_CALLS]get_weather[ARGS][1, 2]", 0,
         ToolCallParseFallbackReason::MalformedStructure},
        {"[TOOL_CALLS]get weather[ARGS]{}</s>", "[TOOL_CALLS]get weather[ARGS]{}", 0,
         ToolCallParseFallbackReason::InvalidToolName},
    };
    for (const Case& c : cases) {
        const Decoded d = decode(tok, c.reply, tools);
        expect(d.content == c.content && d.calls.size() == c.calls && d.diagnostics.fallback_reason == c.reason &&
                   d.diagnostics.marker_seen,
               tok.name + ": " + c.reply + " -> \"" + d.content + "\" with " + std::to_string(d.calls.size()) +
                   " calls");
    }
    // Arguments the declaration does not admit are kept, and counted.
    const Decoded types = decode(tok, "[TOOL_CALLS]get_weather[ARGS]{\"city\": 3, \"days\": 2, \"extra\": true}</s>");
    expect(types.calls.size() == 1 && types.diagnostics.schema_mismatch_arguments == 2,
           tok.name + ": schema mismatches are counted: " + std::to_string(types.diagnostics.schema_mismatch_arguments));
    // With tools off the call is answer text, markers and all.
    const Decoded off = decode(tok, "[THINK]t[/THINK]Sure.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>", nullptr);
    expect(off.calls.empty() && off.content == "Sure.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}" &&
               !off.diagnostics.marker_seen,
           tok.name + ": with tools off a call is text: \"" + off.content + "\"");
}

void limits_and_stop_strings_end_it(const Tok& tok) {
    // Cut mid-reasoning by the output limit.
    std::vector<TokenId> reply = tok.encode("[THINK]A long chain of thought that goes on[/THINK]Answer.</s>");
    {
        q::OutputSession s   = session(tok, stop_policy(tok));
        const SessionRun run = run_session(s, reply, 2, static_cast<std::uint32_t>(reply.size() / 2));
        expect(run.finish == FinishReason::OutputLimit && !run.reasoning.empty() && run.content.empty() &&
                   std::string("A long chain of thought that goes on").starts_with(run.reasoning),
               tok.name + ": a reply cut mid-reasoning keeps its reasoning: \"" + run.reasoning + "\"");
    }
    // Cut mid-JSON: the call is not returned, its text is.
    reply = tok.encode("Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}</s>");
    {
        q::OutputSession s   = session(tok, stop_policy(tok));
        const SessionRun run = run_session(s, reply, 3, static_cast<std::uint32_t>(reply.size() - 4));
        expect(run.finish == FinishReason::OutputLimit && run.calls.empty() &&
                   run.content.starts_with("Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\"") &&
                   run.diagnostics.fallback_reason == ToolCallParseFallbackReason::MalformedStructure,
               tok.name + ": a call cut mid-JSON comes back as text: \"" + run.content + "\"");
    }
    // A limit that falls right after a complete call keeps it.
    reply = tok.encode("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}");
    {
        q::OutputSession s   = session(tok, stop_policy(tok));
        const SessionRun run = run_session(s, reply, 5, static_cast<std::uint32_t>(reply.size()));
        expect(run.finish == FinishReason::OutputLimit && run.calls.size() == 1 && run.content.empty(),
               tok.name + ": a complete call at the limit is kept");
    }
    // A stop string in the answer ends it; the same text in the reasoning does not.
    ninfer::StopPolicy policy = stop_policy(tok);
    policy.strings.push_back(ninfer::StopString{.text = "STOP"});
    q::OutputSession s   = session(tok, policy);
    const SessionRun run = run_session(s, tok.encode("[THINK]no STOP here[/THINK]yes STOP no</s>"), 3);
    expect(run.finish == FinishReason::StopString && run.reasoning == "no STOP here" && run.content == "yes ",
           tok.name + ": a content stop string ends the answer, not the reasoning");
}

void raw_and_special_output(const Tok& tok) {
    const std::string text = "[THINK]r[/THINK]a[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}</s>";
    ninfer::StopPolicy policy = stop_policy(tok);
    policy.publish_stop_token = true; // what the Frontend's raw output sets
    q::OutputSession raw      = session(tok, policy, ninfer::OutputOptions{.raw = true});
    const SessionRun run      = run_session(raw, tok.encode(text), 4);
    expect(run.finish == FinishReason::StopToken && run.reasoning.empty() && run.content == text && run.calls.empty(),
           tok.name + ": raw output is every token's text: \"" + run.content + "\"");

    // Other control tokens are dropped, or shown with preserve_special_tokens.
    const Decoded dropped = decode(tok, "[THINK]r[/THINK]a[INST]b</s>");
    const Decoded shown   = decode(tok, "[THINK]r[/THINK]a[INST]b</s>", declared_tools(), kNewTurn, true);
    expect(dropped.content == "ab" && shown.content == "a[INST]b" && shown.reasoning == "r",
           tok.name + ": control tokens follow preserve_special_tokens");
}

void the_prompt_decides_the_start(const Tok& tok) {
    const std::string history = "<s>[INST]Weather?[/INST]";
    // A continued reasoning.
    Decoded d = decode(tok, "still thinking[/THINK]Done.</s>", declared_tools(), history + "[THINK]Let me");
    expect(d.reasoning == "still thinking" && d.content == "Done.", tok.name + ": an open [THINK] continues");
    // A continued answer, after a closed reasoning.
    d = decode(tok, " more.</s>", declared_tools(), history + "[THINK]r[/THINK]Partial");
    expect(d.reasoning.empty() && d.content == " more.", tok.name + ": a continued answer stays the answer");
    // A continued call's name, and its arguments: the call comes back whole.
    d = decode(tok, "ther[ARGS]{\"city\": \"Rome\"}</s>", declared_tools(), history + "[TOOL_CALLS]get_wea");
    expect(d.calls.size() == 1 && d.calls[0].name == "get_weather" && d.calls[0].arguments_json == "{\"city\": \"Rome\"}",
           tok.name + ": a continued call name: " + calls_text(d.calls));
    d = decode(tok, " \"Rome\"}</s>", declared_tools(), history + "[TOOL_CALLS]get_weather[ARGS]{\"city\":");
    expect(d.calls.size() == 1 && d.calls[0].arguments_json == "{\"city\": \"Rome\"}",
           tok.name + ": continued arguments: " + calls_text(d.calls));
    // A new turn after tool results starts in the answer; the earlier turn's markers do not matter.
    d = decode(tok, "[THINK]ok[/THINK]Sunny.</s>", declared_tools(),
               history + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}</s>[TOOL_RESULTS]sunny[/TOOL_RESULTS]");
    expect(d.reasoning == "ok" && d.content == "Sunny." && d.calls.empty(), tok.name + ": a turn after tool results");
    // A raw prompt with no marker at all.
    d = decode_tokens(tok, tok.plain("just text"), tok.encode("[THINK]r[/THINK]x"));
    expect(d.reasoning == "r" && d.content == "x", tok.name + ": a raw prompt");
}

void a_discarded_preview_leaves_no_trace(const Tok& tok) {
    q::OutputSession s = session(tok, stop_policy(tok));
    (void)s.preview_model(tok.encode("[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": "), 1000,
                          FinishReason::OutputLimit);
    (void)s.commit_preview();
    (void)s.preview_model(tok.encode("\"Lima\"}</s>"), 1000, FinishReason::OutputLimit);
    s.discard_preview();
    const auto decision = s.preview_model(tok.encode("\"Oslo\"}</s>"), 1000, FinishReason::OutputLimit);
    (void)s.commit_preview();
    const auto calls = s.take_tool_calls();
    expect(decision.finish_reason == FinishReason::StopToken && calls.size() == 1 &&
               calls[0].arguments_json == "{\"city\": \"Oslo\"}",
           tok.name + ": the committed call is the kept round's");
}

void markers_are_found() {
    // A tokenizer without Mistral's markers is refused.
    const auto alphabet = byte_alphabet();
    Json vocab          = Json::object();
    for (int b = 0; b < 256; ++b) { vocab[alphabet[static_cast<std::size_t>(b)]] = b; }
    const Json added = Json::array({Json{{"id", 256}, {"content", "</s>"}, {"single_word", false}, {"lstrip", false},
                                         {"rstrip", false}, {"normalized", false}, {"special", true}}});
    const Json root  = {{"version", "1.0"}, {"added_tokens", added},
                        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}};
    const fi::Tokenizer bare(fi::TokenizerResources{root.dump(), "{}", R"({"eos_token_id": [256]})"});
    bool threw = false;
    try {
        (void)fi::MistralControlTokens::find(bare);
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "a tokenizer without [THINK] is refused");
}

void real_markers_have_mistral_ids(const Tok& tok) {
    expect(tok.markers.think == 34 && tok.markers.think_end == 35 && tok.markers.tool_calls == 9 &&
               tok.markers.args == 32,
           "tekken.json's markers: [THINK] 34, [/THINK] 35, [TOOL_CALLS] 9, [ARGS] 32");
    expect(tok.tokenizer->default_stop_token_ids() == std::vector<int>{2}, "the turn ends at </s> (2)");
    expect(!tok.tokenizer->is_special_token(34) && !tok.tokenizer->is_special_token(35) &&
               tok.tokenizer->is_special_token(9) && tok.tokenizer->is_special_token(32),
           "[THINK]/[/THINK] are text tokens, [TOOL_CALLS]/[ARGS] control tokens");
}

void run_all(const Tok& tok) {
    vllm_reads_the_same(tok);
    text_streams_token_by_token(tok);
    marker_text_is_only_text(tok);
    reasoning_is_optional(tok);
    calls_that_do_not_parse_are_content(tok);
    limits_and_stop_strings_end_it(tok);
    raw_and_special_output(tok);
    the_prompt_decides_the_start(tok);
    a_discarded_preview_leaves_no_trace(tok);
}

} // namespace

int main() {
    try {
        markers_are_found();
        reasoning_tokens_are_counted();
        run_all(make_toy());
        if (const std::optional<Tok> real = make_real()) {
            real_markers_have_mistral_ids(*real);
            run_all(*real);
        } else {
            std::cout << "mistral5_output: NINFER_NEMOCHONK_TOKENIZER_DIR not set; the real-tokenizer run is skipped\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAILED: threw " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "mistral5_output: ok\n";
    return 0;
}
