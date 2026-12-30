// Written for NInfer-3090. Muse Glimmer 1.5's constrained output; glimmer_grammar.h describes it.

#include "models/qwen3_5/frontend/glimmer_grammar.h"

#include "models/qwen3_5/frontend/glimmer_output.h"
#include "models/qwen3_5/frontend/tool_grammar.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <algorithm>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Contract = ToolCallOutputContract;

// The control tokens' entries in the grammar vocabulary.
constexpr std::string_view kStart      = "\xffS"; // <|start|>
constexpr std::string_view kMessage    = "\xffM"; // <|message|>
constexpr std::string_view kEndMessage = "\xff"
                                         "E"; // <|eom|>; <|eot|> is the grammar's EOS

// The reply's rules. Every message after the first is opened by `<|eom|><|start|>assistant`.
class Frame {
public:
    explicit Frame(xgrammar::GrammarBuilder& builder) : builder_(builder) {
        // Any Unicode text; a control token is not text.
        text_ = builder_.AddRuleWithHint(
            "text", builder_.AddCharacterClassStar({{0, 0xd7ff}, {0xe000, 0x10ffff}}));
    }

    [[nodiscard]] std::int32_t bytes(std::string_view value) { return builder_.AddByteString(std::string(value)); }
    [[nodiscard]] std::int32_t text() { return builder_.AddRuleRef(text_); }

    [[nodiscard]] std::int32_t message(std::string_view recipient, std::int32_t body) {
        return builder_.AddSequence({bytes(" to=" + std::string(recipient) + std::string(kMessage)), body});
    }
    [[nodiscard]] std::int32_t next() {
        return bytes(std::string(kEndMessage) + std::string(kStart) + "assistant");
    }
    // Any number of messages to `recipients`, each followed by the next message's opening.
    [[nodiscard]] std::int32_t leading(std::initializer_list<std::string_view> recipients) {
        std::vector<std::int32_t> choices;
        for (const std::string_view recipient : recipients) {
            choices.push_back(builder_.AddSequence({message(recipient, text()), next()}));
        }
        return builder_.AddRepeatFromExpr("leading", builder_.AddChoices(choices), 0, -1);
    }

    [[nodiscard]] std::int32_t calls(const Contract& tools) {
        std::vector<std::int32_t> choices;
        std::optional<std::int32_t> open_arguments; // the arguments of every tool that is not strict
        for (const Contract::Tool& tool : tools.tools) {
            std::int32_t arguments = 0;
            if (tool.strict || !open_arguments) {
                arguments = xgrammar::SubGrammarAdder::Apply(
                    &builder_, tool_arguments_grammar(tool, xgrammar::JSONFormat::kGlimmerXML));
                if (!tool.strict) open_arguments = arguments;
            } else {
                arguments = *open_arguments;
            }
            const std::int32_t block = builder_.AddSequence(
                {bytes("<atem:function_calls>\n<atem:invoke name=\"" + tool.name + "\">\n"),
                 builder_.AddRuleRef(arguments), bytes("</atem:invoke>\n</atem:function_calls>")});
            choices.push_back(message(tool.name, block));
        }
        const std::int32_t call = builder_.AddRuleWithHint("call", builder_.AddChoices(choices));
        if (!tools.parallel) return builder_.AddRuleRef(call);
        const std::int32_t more = builder_.AddSequence({next(), builder_.AddRuleRef(call)});
        return builder_.AddSequence(
            {builder_.AddRuleRef(call), builder_.AddRepeatFromExpr("more_calls", more, 0, -1)});
    }

    [[nodiscard]] xgrammar::Grammar finish(std::int32_t root) {
        return xgrammar::GrammarNormalizer::Apply(builder_.Get(builder_.AddRuleWithHint("root", root)));
    }

private:
    xgrammar::GrammarBuilder& builder_;
    std::int32_t text_ = 0;
};

// Reasoning, then the answer.
xgrammar::Grammar answer_grammar(const xgrammar::Grammar& body) {
    xgrammar::GrammarBuilder builder;
    Frame frame(builder);
    const std::int32_t answer = builder.AddRuleRef(xgrammar::SubGrammarAdder::Apply(&builder, body));
    return frame.finish(builder.AddSequence({frame.leading({"self"}), frame.message("user", answer)}));
}

// Reasoning, then calls; or, when no call is required, the answer: the constrained `body`, or free text, before
// which (and before calls) the model may also write updates to the user. Not beside `body`: updates are published as
// content, which must stay the constrained answer alone.
xgrammar::Grammar tool_grammar(const Contract& tools, const std::optional<OutputConstraint>& body) {
    xgrammar::GrammarBuilder builder;
    Frame frame(builder);
    const std::int32_t calls = frame.calls(tools);
    if (tools.required) return frame.finish(builder.AddSequence({frame.leading({"self"}), calls}));
    if (body) {
        const std::int32_t answer = builder.AddRuleRef(
            xgrammar::SubGrammarAdder::Apply(&builder, text::build_json_grammar(*body)));
        return frame.finish(builder.AddSequence(
            {frame.leading({"self"}), builder.AddChoices({frame.message("user", answer), calls})}));
    }
    return frame.finish(
        builder.AddSequence({frame.leading({"self", "commentary"}),
                             builder.AddChoices({frame.message("user", frame.text()), calls})}));
}

// Free text to the end of the turn: a continued answer beside tools that no longer can be called.
xgrammar::Grammar text_grammar() {
    xgrammar::GrammarBuilder builder;
    Frame frame(builder);
    return frame.finish(frame.text());
}

void check_tool_name(const std::string& name) {
    const bool plain = !name.empty() && std::all_of(name.begin(), name.end(), [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
               c == '.';
    });
    // The other recipients (glimmer_output.h): a message to one of them is text, not a call.
    if (!plain || name == "self" || name == "user" || name == "commentary") {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool name cannot be constrained for this model: " + name);
    }
}

} // namespace

std::vector<TokenId> mark_glimmer_frame(const Tokenizer& tokenizer, std::vector<std::string>& vocabulary) {
    for (std::string& entry : vocabulary) {
        if (entry.find('\xff') != std::string::npos) entry.clear();
    }
    const GlimmerControlTokens control = GlimmerControlTokens::find(tokenizer);
    std::vector<TokenId> marked;
    for (const auto& [id, marker] : {std::pair{control.start, kStart}, std::pair{control.message, kMessage},
                                     std::pair{control.end_message, kEndMessage}}) {
        vocabulary.at(static_cast<std::size_t>(id)) = marker;
        marked.push_back(id);
    }
    return marked;
}

GlimmerReplyStart glimmer_reply_start(const Tokenizer& tokenizer, std::span<const TokenId> prompt) {
    const GlimmerControlTokens control = GlimmerControlTokens::find(tokenizer);
    const auto start = std::find(prompt.rbegin(), prompt.rend(), control.start);
    if (start == prompt.rend()) return GlimmerReplyStart::Text;
    const auto tail = prompt.subspan(static_cast<std::size_t>(prompt.rend() - start));
    std::string header;
    std::size_t index = 0;
    for (; index < tail.size() && tail[index] != control.message; ++index) {
        header.append(tokenizer.decoded_token(tail[index]).bytes);
    }
    if (index == tail.size()) return header == "assistant" ? GlimmerReplyStart::Message : GlimmerReplyStart::Other;
    const bool open = std::none_of(tail.begin() + static_cast<std::ptrdiff_t>(index), tail.end(), [&](TokenId token) {
        return token == control.end_message || token == control.end_turn || token == control.end_of_text;
    });
    return open && header == "assistant to=user" ? GlimmerReplyStart::Text : GlimmerReplyStart::Other;
}

std::unique_ptr<text::GrammarSession>
compile_glimmer_grammar(text::GrammarCompiler& compiler, GlimmerReplyStart start, const Contract* tools,
                        const std::optional<OutputConstraint>& body, std::string_view continuation) {
    if (tools != nullptr && tools->tools.empty()) tools = nullptr;
    const RequestErrorKind error_kind = tools != nullptr ? RequestErrorKind::InvalidToolConstraint
                                        : body           ? text::constraint_error_kind(body->kind)
                                                         : RequestErrorKind::InvalidToolConstraint;
    if (start == GlimmerReplyStart::Other) {
        throw RequestError(error_kind, "constraints need a prompt that ends where the assistant's reply or answer "
                                       "text begins");
    }
    if (tools != nullptr) {
        for (const Contract::Tool& tool : tools->tools) check_tool_name(tool.name);
    }
    if (start == GlimmerReplyStart::Text) {
        // Text already belongs to the answer, so no call can follow in this message.
        if (tools != nullptr && tools->required) {
            throw RequestError(error_kind, "a required tool call cannot continue an answer");
        }
        if (body) return compiler.compile(*body, {}, continuation);
        return compiler.compile_model("glimmer_text", text_grammar, {}, continuation);
    }
    if (tools == nullptr) {
        if (!body) throw std::invalid_argument("a Glimmer grammar needs a constraint or tools");
        const text::OutputFrame frame{.identity = "glimmer", .wrap = answer_grammar};
        return compiler.compile(*body, {}, {}, &frame);
    }
    return compiler.compile_model("glimmer_tools" + tool_grammar_identity(*tools, body),
                                  [&] { return tool_grammar(*tools, body); }, {}, {});
}

} // namespace ninfer::models::qwen3_5::frontend
