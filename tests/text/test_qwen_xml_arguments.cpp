// Qwen XML tool arguments (xgrammar's kQwenXML converter, third_party/xgrammar). Every free-form
// string argument shares one raw-string rule. One rule per parameter made the grammar compiler
// build the same token masks once per string parameter: about 0.87 s each for Qwen's vocabulary
// on the first request carrying a strict tool set (NInfer-3090 #538, 31 s for 19 tools).
#include "text/grammar.h"

#include "grammar_impl.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Json = nlohmann::ordered_json;

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// A tool's parameters: `count` properties of `property`, each with its own description (the
// description is part of the converter's rule cache key, so it does not deduplicate them).
std::string parameters(int count, const Json& property) {
    Json schema{{"type", "object"}, {"properties", Json::object()}, {"required", Json::array()},
                {"additionalProperties", false}};
    for (int i = 0; i < count; ++i) {
        auto value           = property;
        value["description"] = "argument " + std::to_string(i);
        const auto name      = "arg_" + std::to_string(i);
        schema["properties"][name] = value;
        schema["required"].push_back(name);
    }
    return schema.dump();
}

int rules(const std::string& schema) {
    const auto grammar = xgrammar::JSONSchemaToGrammar(
        schema, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
        std::nullopt, false, xgrammar::JSONFormat::kQwenXML, {});
    return grammar->NumRules();
}

int added_per_property(const Json& property) {
    const int one   = rules(parameters(1, property));
    const int eight = rules(parameters(8, property));
    return (eight - one) / 7;
}

// Accepts `value` as the one argument of a tool whose parameter is `property`.
bool accepts(ninfer::text::GrammarCompiler& compiler, const Json& property, const std::string& value) {
    const auto schema = parameters(1, property);
    auto session      = compiler.compile_model(
        "qwen_xml_arguments:" + schema,
        [&] {
            return xgrammar::JSONSchemaToGrammar(
                schema, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
                std::nullopt, false, xgrammar::JSONFormat::kQwenXML, {});
        },
        {}, {});
    const std::string text = "<parameter=arg_0>\n" + value + "\n</parameter>\n";
    std::vector<std::uint32_t> words(session->mask_words());
    for (unsigned char c : text) {
        if (session->masks({}, words) || !(words[c / 32] & (1u << (c % 32)))) return false;
        session->accept(c);
        session->confirm();
    }
    return session->masks({}, words) == 0 && (words[256 / 32] & 1u);
}
} // namespace

int main() {
    try {
        const Json free_string{{"type", "string"}};
        const Json boolean{{"type", "boolean"}};
        const int per_string  = added_per_property(free_string);
        const int per_boolean = added_per_property(boolean);
        std::printf("grammar rules added per property: free-form string %d, boolean %d\n", per_string,
                    per_boolean);
        check(per_string <= per_boolean,
              "a free-form string argument adds its own rule (" + std::to_string(per_string) +
                  " per property against " + std::to_string(per_boolean) +
                  " for a boolean), so its token masks are built once per parameter");
        // Bounded or patterned strings keep their own automaton.
        check(added_per_property({{"type", "string"}, {"maxLength", 4}}) > per_boolean,
              "a bounded string lost its own rule");

        // The shared rule is the same language: any text without the closing delimiter,
        // including an empty value and one that only starts like the delimiter.
        std::vector<std::string> vocabulary;
        for (int i = 0; i < 256; ++i) vocabulary.emplace_back(1, static_cast<char>(i));
        vocabulary.emplace_back();
        ninfer::text::GrammarCompiler compiler(std::move(vocabulary), {256}, 8 * 1024 * 1024);
        for (const std::string value : {"", "hello world", "  你好\n", "a\n</param", "x</parameter>"})
            check(accepts(compiler, free_string, value), "a free-form string rejected \"" + value + "\"");
        check(!accepts(compiler, free_string, "a\n</parameter>\nb"),
              "a free-form string admitted the closing delimiter");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("qwen xml argument checks passed\n");
    return 0;
}
