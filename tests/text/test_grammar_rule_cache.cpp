// The grammar compiler's crossing-grammar token mask cache (xgrammar's RuleLevelCache, keyed by
// GrammarFSMHasher) and mutually recursive rules. Qwen's XML string argument excludes its closing
// delimiter with a 13-rule automaton whose rules all reference each other. The hasher used to
// leave such a group unhashed, so every copy of it was compiled from scratch: one copy per strict
// tool, each about 1.5 s against Qwen's 248K-token vocabulary, and again for the next tool set
// (NInfer-3090 #538). The reasoning prefix automaton was never shared between grammars either.
#include "compiled_grammar_impl.h"
#include "grammar_builder.h"
#include "grammar_functor.h"
#include "grammar_impl.h"
#include "json_schema_converter.h"

#include <xgrammar/xgrammar.h>

#include <nlohmann/json.hpp>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Json = nlohmann::ordered_json;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// A strict tool of the shape most tool tables use: free-form strings, an enum and a boolean.
std::string tool_schema(int tool) {
    Json schema{{"type", "object"}, {"properties", Json::object()}, {"required", Json::array()},
                {"additionalProperties", false}};
    for (const char* name : {"text_0", "text_1"}) {
        schema["properties"][name] = {{"type", "string"},
                                      {"description", "tool " + std::to_string(tool)}};
        schema["required"].push_back(name);
    }
    schema["properties"]["mode"] = {{"type", "string"}, {"enum", {"fast", "slow"}}};
    schema["properties"]["flag"] = {{"type", "boolean"}};
    schema["required"].push_back("mode");
    schema["required"].push_back("flag");
    return schema.dump();
}

// Composed like src/models/qwen3_5/frontend/tool_grammar.cpp: one converted sub-grammar per tool.
xgrammar::Grammar tool_grammar(int tools) {
    xgrammar::GrammarBuilder builder;
    std::vector<int32_t> choices;
    for (int tool = 0; tool < tools; ++tool) {
        const auto body = xgrammar::SubGrammarAdder::Apply(
            &builder, xgrammar::JSONSchemaToGrammar(
                          tool_schema(tool), false, std::nullopt,
                          std::pair<std::string, std::string>{", ", ": "}, false, std::nullopt,
                          false, xgrammar::JSONFormat::kQwenXML, {}));
        choices.push_back(builder.AddSequence(
            {builder.AddByteString("\n<function=tool_" + std::to_string(tool) + ">\n"),
             builder.AddRuleRef(body), builder.AddByteString("</function>\n</tool_call>")}));
    }
    const auto call_body = builder.AddRuleWithHint("call_body", builder.AddChoices(choices));
    const auto root      = builder.AddSequence(
        {builder.AddByteString("<tool_call>"), builder.AddRuleRef(call_body)});
    return xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
}

// The grammar as the compiler hashes it.
xgrammar::Grammar hashed(const xgrammar::Grammar& source) {
    auto grammar = xgrammar::GrammarOptimizer::Apply(source);
    xgrammar::GrammarFSMHasher::Apply(&grammar);
    return grammar;
}

bool fully_hashed(const xgrammar::Grammar& grammar, int rule) {
    return grammar->per_rule_fsm_hashes[rule].has_value() &&
           !grammar->per_rule_fsm_hash_is_partial[rule];
}

int unhashed_rules(const xgrammar::Grammar& grammar) {
    int count = 0;
    for (int rule = 0; rule < grammar->NumRules(); ++rule) count += !fully_hashed(grammar, rule);
    return count;
}

std::set<uint64_t> rule_hashes(const xgrammar::Grammar& grammar, bool skip_root) {
    std::set<uint64_t> hashes;
    for (int rule = 0; rule < grammar->NumRules(); ++rule) {
        if (skip_root && rule == grammar->GetRootRuleId()) continue;
        if (fully_hashed(grammar, rule)) hashes.insert(*grammar->per_rule_fsm_hashes[rule]);
    }
    return hashes;
}

std::vector<std::string> vocabulary() {
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    for (const char* token :
         {"xy", "xx", "yx", "xz", "zx", "<x", "<<", "ab", "ax", "xa", "y<", "<tool_call>",
          "\n<function=", "tool_1", ">\n", "<parameter=", "</parameter>", "\n</parameter>\n",
          "\n</", "</par", "ameter>", "\n\n", "hi", "fast", "true", "</function>",
          "</tool_call>", "\n<", "</", "text_0", "text_1"})
        vocab.emplace_back(token);
    vocab.emplace_back(); // the stop token's slot
    return vocab;
}

// Walks `text` byte by byte and requires the cached compilation's masks to equal the masks
// compiled without any cache at every position.
void same_masks(const xgrammar::CompiledGrammar& cached, const xgrammar::CompiledGrammar& fresh,
                int vocab, const std::string& text, const std::string& label) {
    xgrammar::GrammarMatcher a(cached), b(fresh);
    const int words = (vocab + 31) / 32;
    std::vector<int32_t> mask_a(words), mask_b(words);
    std::int64_t shape[] = {1, words};
    DLTensor tensor_a{mask_a.data(), {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, nullptr, 0};
    DLTensor tensor_b{mask_b.data(), {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, nullptr, 0};
    for (std::size_t position = 0; position <= text.size(); ++position) {
        a.FillNextTokenBitmask(&tensor_a);
        b.FillNextTokenBitmask(&tensor_b);
        check(mask_a == mask_b, label + ": a mask from the rule cache differs at byte " +
                                    std::to_string(position) + " of \"" + text + "\"");
        if (position == text.size()) break;
        const int token = static_cast<unsigned char>(text[position]);
        check(a.AcceptToken(token) && b.AcceptToken(token),
              label + ": the test text left the grammar at byte " + std::to_string(position));
    }
}
} // namespace

int main() {
    try {
        // 1. Every rule of a strict tool's grammar is hashed, so a repeated tool adds no rule that
        //    compiles on its own: its masks come from the first copy.
        const auto one   = hashed(tool_grammar(1));
        const auto eight = hashed(tool_grammar(8));
        std::printf("rules without a crossing-cache hash: 1 tool %d, 8 tools %d\n",
                    unhashed_rules(one), unhashed_rules(eight));
        check(unhashed_rules(eight) <= unhashed_rules(one),
              "each strict tool adds rules without a hash (" + std::to_string(unhashed_rules(one)) +
                  " for one tool, " + std::to_string(unhashed_rules(eight)) +
                  " for eight), so its token masks are compiled once per tool");

        // 2. Mutually recursive groups: a renamed copy shares its hashes, a group that differs in
        //    one character shares none.
        const std::string group =
            "a ::= \"\" | [^xy] a | \"x\" b\n"
            "b ::= \"\" | [^xy] a | \"x\" b | \"y\" a\n";
        const std::string differs =
            "a ::= \"\" | [^xz] a | \"x\" b\n"
            "b ::= \"\" | [^xz] a | \"x\" b | \"z\" a\n";
        const std::string renamed =
            "p ::= \"\" | [^xy] p | \"x\" q\n"
            "q ::= \"\" | [^xy] p | \"x\" q | \"y\" p\n";
        const auto g1 = xgrammar::Grammar::FromEBNF("root ::= \"<\" a\n" + group);
        const auto g2 = xgrammar::Grammar::FromEBNF("root ::= \"<\" a\n" + differs);
        const auto g3 = xgrammar::Grammar::FromEBNF("root ::= \"<\" \"<\" p\n" + renamed);
        const auto h1 = rule_hashes(hashed(g1), true), h2 = rule_hashes(hashed(g2), true),
                   h3 = rule_hashes(hashed(g3), true);
        check(h1.size() == 2 && h1 == h3, "a renamed copy of a recursive group has other hashes");
        for (const auto hash : h2)
            check(!h1.contains(hash), "a recursive group that differs shares a hash");

        // 3. Masks taken from the cache are the masks the rule compiles to. The cached compiler
        //    sees every grammar in turn, so later ones reuse earlier ones' entries.
        const auto vocab = vocabulary();
        const int size   = static_cast<int>(vocab.size());
        const xgrammar::TokenizerInfo tokenizer(vocab, xgrammar::VocabType::RAW, size,
                                                std::vector<int32_t>{size - 1});
        xgrammar::GrammarCompiler cached(tokenizer, 1, true, -1);
        xgrammar::GrammarCompiler fresh(tokenizer, 1, false, -1);
        const std::string call = "<tool_call>\n<function=tool_1>\n"
                                 "<parameter=text_0>\nhi</par\n</paramete\n</parameter>\n"
                                 "<parameter=text_1>\n\n</parameter>\n"
                                 "<parameter=mode>\nfast\n</parameter>\n"
                                 "<parameter=flag>\ntrue\n</parameter>\n</function>\n</tool_call>";
        const std::vector<std::pair<xgrammar::Grammar, std::vector<std::string>>> cases = {
            {tool_grammar(2), {call}},
            {g1, {"<", "<abxyxxyaxb", "<xxxyx"}},
            {g2, {"<", "<abxzxxzaxb", "<xxxzxy"}},
            {g3, {"<<", "<<abxyxxyaxb", "<<xxxyx"}},
            {tool_grammar(3), {call}},
        };
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const auto with_cache    = cached.CompileGrammar(cases[i].first);
            const auto without_cache = fresh.CompileGrammar(cases[i].first);
            for (const auto& text : cases[i].second)
                same_masks(with_cache, without_cache, size, text, "grammar " + std::to_string(i));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("grammar rule cache checks passed\n");
    return 0;
}
