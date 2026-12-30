#pragma once

#include <nlohmann/json.hpp>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text {
// Whether `source` nests arrays and objects deeper than any request, schema or tool call needs. Parsing is not
// recursive, but copying, writing and rendering the parsed tree is, so text from a client or the model is checked
// first: deep enough nesting would run the thread out of stack. Works on any text, valid JSON or not.
inline bool json_too_deep(std::string_view source) noexcept {
    constexpr std::size_t kMaximumDepth = 256;
    std::size_t depth                   = 0;
    bool string                         = false;
    for (std::size_t i = 0; i < source.size(); ++i) {
        const char c = source[i];
        if (string) {
            if (c == '\\') {
                ++i;
            } else if (c == '"') {
                string = false;
            }
        } else if (c == '"') {
            string = true;
        } else if (c == '[' || c == '{') {
            if (++depth > kMaximumDepth) return true;
        } else if ((c == ']' || c == '}') && depth > 0) {
            --depth;
        }
    }
    return false;
}

struct ParsedJsonNumbers {
    nlohmann::ordered_json value;
    std::vector<std::string> inexact_numbers;
};

// Build the ordinary ordered DOM in one pass, retaining locations whose numeric spelling
// would change value. Consumers apply the precision contract only to active schemas.
// Throws std::invalid_argument when json_too_deep, and nlohmann's exception for invalid JSON.
ParsedJsonNumbers parse_json_numbers(std::string_view source);
std::optional<std::string> inexact_schema_number(const ParsedJsonNumbers& parsed,
                                                 const std::string& schema_pointer = {});
} // namespace ninfer::text
