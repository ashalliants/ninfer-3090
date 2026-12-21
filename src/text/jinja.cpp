#include "text/jinja.h"

#include "text/unicode.h"

#include <jinja/parser.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::text {
namespace {

// Interpreter error decoration must not change request cancellation/deadline errors.
struct Interrupted {
    std::exception_ptr error;
};

std::string pointer_component(std::string value) {
    jinja::string_replace_all(value, "~", "~0");
    jinja::string_replace_all(value, "/", "~1");
    return value;
}

jinja::value convert(const nlohmann::ordered_json& input, const std::string& pointer,
                     const std::unordered_map<std::string, std::uint32_t>& tags, bool literal) {
    using namespace jinja;
    value result;
    if (input.is_null())
        result = mk_val<value_none>();
    else if (input.is_boolean())
        result = mk_val<value_bool>(input.get<bool>());
    else if (input.is_number_float())
        result = mk_val<value_float>(input.get<double>());
    else if (input.is_number_unsigned()) {
        const auto number = input.get<std::uint64_t>();
        if (number > INT64_MAX) throw std::invalid_argument("Template integer exceeds int64");
        result = mk_val<value_int>(static_cast<std::int64_t>(number));
    } else if (input.is_number_integer())
        result = mk_val<value_int>(input.get<std::int64_t>());
    else if (input.is_string())
        result = mk_val<value_string>(string(input.get<std::string>(), 0, literal));
    else if (input.is_array()) {
        auto array = mk_val<value_array>();
        for (std::size_t i = 0; i < input.size(); ++i) {
            array->push_back(convert(input[i], pointer + "/" + std::to_string(i), tags, literal));
        }
        result = std::move(array);
    } else if (input.is_object()) {
        auto object = mk_val<value_object>();
        for (const auto& item : input.items()) {
            object->insert(mk_val<value_string>(string(item.key(), 0, literal)),
                           convert(item.value(), pointer + "/" + pointer_component(item.key()),
                                   tags, literal));
        }
        result = std::move(object);
    } else
        throw std::invalid_argument("Unsupported template JSON value");
    if (const auto it = tags.find(pointer); it != tags.end()) {
        result->origin = it->second;
        if (is_val<value_string>(result)) result->val_str.tag(it->second);
    }
    return result;
}

// Collects the names a template reads from its input: every variable read that no earlier assignment, loop variable
// or macro parameter binds. Scopes follow the interpreter's: a for, macro or call body has its own, and an if, set or
// filter block shares the one around it. A name bound in only one branch of an if may still come from the input.
class InputReads {
public:
    using Names = std::unordered_set<std::string>;

    static Names of(const jinja::program& program) {
        InputReads reads;
        reads.visit_all(program.body);
        return std::move(reads.read_);
    }

private:
    InputReads() {
        context_.visitor = [this](bool, jinja::statement*, const std::vector<jinja::visitor_pair>& children) {
            for (const auto& child : children) {
                for (auto* node : child.second) visit(node);
            }
        };
    }

    void visit_all(const jinja::statements& nodes) {
        for (const auto& node : nodes) visit(node.get());
    }

    void visit(jinja::statement* node) {
        using namespace jinja;
        if (node == nullptr) return;
        if (const auto* name = dynamic_cast<const identifier*>(node)) {
            if (!bound_.contains(name->val)) read_.insert(name->val);
        } else if (const auto* member = dynamic_cast<const member_expression*>(node)) {
            visit(member->object.get());
            if (member->computed) visit(member->property.get());
        } else if (const auto* keyword = dynamic_cast<const keyword_argument_expression*>(node)) {
            visit(keyword->val.get());
        } else if (const auto* filter = dynamic_cast<const filter_expression*>(node)) {
            visit(filter->operand.get());
            visit_operation(filter->filter.get());
        } else if (const auto* test = dynamic_cast<const test_expression*>(node)) {
            visit(test->operand.get());
            visit_operation(test->test.get());
        } else if (const auto* block = dynamic_cast<const filter_statement*>(node)) {
            visit_all(block->body);
            visit_operation(block->filter.get());
        } else if (const auto* set = dynamic_cast<const set_statement*>(node)) {
            visit(set->val.get());
            visit_all(set->body);
            bind(set->assignee.get());
        } else if (const auto* branch = dynamic_cast<const if_statement*>(node)) {
            visit(branch->test.get());
            const Names before = bound_;
            visit_all(branch->body);
            const Names taken = std::exchange(bound_, before);
            visit_all(branch->alternate);
            std::erase_if(bound_, [&](const std::string& name) { return !taken.contains(name); });
        } else if (const auto* loop = dynamic_cast<const for_statement*>(node)) {
            visit_loop(*loop);
        } else if (const auto* macro = dynamic_cast<const macro_statement*>(node)) {
            bind(macro->name.get());
            visit_callable(macro->args, macro->body);
        } else if (const auto* call = dynamic_cast<const call_statement*>(node)) {
            visit(call->call.get());
            visit_callable(call->caller_args, call->body);
        } else {
            node->visit(context_);
        }
    }

    // A filter or test: its name is not a variable, its arguments may read some.
    void visit_operation(jinja::statement* node) {
        if (const auto* call = dynamic_cast<const jinja::call_expression*>(node)) visit_all(call->args);
    }

    void visit_loop(const jinja::for_statement& loop) {
        const auto* select = dynamic_cast<const jinja::select_expression*>(loop.iterable.get());
        visit(select ? select->lhs.get() : loop.iterable.get());
        const Names outer = bound_;
        bind(loop.loopvar.get());
        if (select) visit(select->test.get());
        bound_.insert("loop");
        visit_all(loop.body);
        bound_ = outer;
        visit_all(loop.default_block);
        bound_ = outer;
    }

    void visit_callable(const jinja::statements& parameters, const jinja::statements& body) {
        const Names outer = bound_;
        for (const auto& parameter : parameters) {
            const auto* keyword = dynamic_cast<const jinja::keyword_argument_expression*>(parameter.get());
            if (keyword) visit(keyword->val.get());
            bind(keyword ? keyword->key.get() : parameter.get());
        }
        visit_all(body);
        bound_ = outer;
    }

    void bind(jinja::statement* target) {
        if (const auto* name = dynamic_cast<const jinja::identifier*>(target)) {
            bound_.insert(name->val);
        } else if (const auto* tuple = dynamic_cast<const jinja::tuple_literal*>(target)) {
            for (const auto& item : tuple->val) bind(item.get());
        } else {
            visit(target); // {% set object.name = ... %} reads the object
        }
    }

    jinja::context context_;
    Names bound_;
    Names read_;
};

} // namespace

struct JinjaTemplate::Impl {
    std::string source_name;
    std::string source;
    jinja::program program;
    std::unordered_set<std::string> variables;

    Impl(std::string text, std::string name) : source_name(std::move(name)) {
        try {
            unicode_internal::utf8_codepoints(text, "chat template");
            auto tokens   = jinja::lexer().tokenize(text);
            source        = std::move(tokens.source);
            tokens.source = source;
            program       = jinja::parse_from_tokens(tokens);
            variables     = InputReads::of(program);
        } catch (const std::exception& error) {
            throw std::invalid_argument(source_name + ": " + error.what());
        }
    }
};

JinjaTemplate::JinjaTemplate(std::string source, std::string source_name)
    : impl_(std::make_shared<Impl>(std::move(source), std::move(source_name))) {}

bool JinjaTemplate::reads_variable(const std::string& name) const { return impl_->variables.contains(name); }

TemplateOutput JinjaTemplate::render(const nlohmann::ordered_json& input,
                                     const TemplateRenderOptions& options) const {
    if (!input.is_object()) throw std::invalid_argument("Template context must be an object");
    if (options.checkpoint) options.checkpoint();
    try {
        jinja::context context(impl_->source);
        context.current_time = options.timestamp;
        std::size_t steps    = 0;
        if (options.checkpoint) {
            context.checkpoint = [&] {
                if ((++steps & 255) != 0) return;
                try {
                    options.checkpoint();
                } catch (...) { throw Interrupted{std::current_exception()}; }
            };
        }
        std::unordered_map<std::string, std::uint32_t> tags;
        for (const auto& region : options.regions) tags.emplace(region.pointer, region.tag);
        for (const auto& item : input.items()) {
            const bool literal =
                std::find(options.control_variables.begin(), options.control_variables.end(),
                          item.key()) == options.control_variables.end();
            context.set_val(item.key(), convert(item.value(), "/" + pointer_component(item.key()),
                                                tags, literal));
        }
        jinja::runtime runtime(context);
        const auto rendered = jinja::runtime::gather_string_parts(runtime.execute(impl_->program));
        TemplateOutput result;
        for (const auto& part : rendered->val_str.parts) {
            const auto begin = result.text.size();
            if (part.collapsed_source_end) {
                result.boundary_mappings.push_back(
                    {part.origin, *part.source_offset, *part.collapsed_source_end, begin});
                continue;
            }
            result.text += part.val;
            if (part.literal && !part.val.empty()) {
                if (!result.literal_spans.empty() && result.literal_spans.back().end == begin)
                    result.literal_spans.back().end = result.text.size();
                else
                    result.literal_spans.push_back({begin, result.text.size()});
            }
            if (part.origin)
                result.regions.push_back(
                    {part.origin, begin, result.text.size(), part.source_offset});
        }
        if (context.checkpoint) {
            try {
                options.checkpoint();
            } catch (...) { throw Interrupted{std::current_exception()}; }
        }
        return result;
    } catch (const Interrupted& interrupted) {
        std::rethrow_exception(interrupted.error);
    } catch (const std::exception& error) {
        throw std::invalid_argument(impl_->source_name + ": " + error.what());
    }
}

} // namespace ninfer::text
