#pragma once

#include "models/qwen3_5/frontend/tool_contract.h"
#include "text/grammar.h"

#include <string>

namespace xgrammar {
enum class JSONFormat : int;
} // namespace xgrammar

namespace ninfer::models::qwen3_5::frontend {
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::string_view reasoning_close, std::string_view continuation,
                     const std::optional<OutputConstraint>& body = {});

// One tool's argument list in `format`: its parameter schema when it is strict, any named text values otherwise.
// A schema that does not compile throws RequestError naming the tool.
[[nodiscard]] xgrammar::Grammar tool_arguments_grammar(const ToolCallOutputContract::Tool& tool,
                                                       xgrammar::JSONFormat format);
// What a tool grammar depends on, for the compiler's cache. Throws RequestError for a `body` that is not JSON.
[[nodiscard]] std::string tool_grammar_identity(const ToolCallOutputContract& contract,
                                                const std::optional<OutputConstraint>& body);
} // namespace ninfer::models::qwen3_5::frontend
