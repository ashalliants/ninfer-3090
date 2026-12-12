#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>
#include <string_view>
#include <utility>

namespace ninfer::serve {

namespace {

std::string chat_identifier(std::string_view prefix) {
    static thread_local std::mt19937_64 random{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> distribution;
    std::array<char, 32> buffer{};
    std::snprintf(buffer.data(), buffer.size(), "%016llx",
                  static_cast<unsigned long long>(distribution(random)));
    return std::string(prefix) + buffer.data();
}

std::string responses_identifier(std::string_view prefix) {
    static thread_local std::mt19937_64 random{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> distribution;
    std::array<char, 48> buffer{};
    std::snprintf(buffer.data(), buffer.size(), "%016llx%016llx",
                  static_cast<unsigned long long>(distribution(random)),
                  static_cast<unsigned long long>(distribution(random)));
    return std::string(prefix) + "_" + buffer.data();
}

} // namespace

using Json = nlohmann::json;

bool is_hosted_openai_tool_type(std::string_view type) noexcept {
    // OpenAI versions some of these with a dated suffix (web_search_preview_2025_03_11), so match
    // the family by prefix rather than pinning every spelling.
    static constexpr std::string_view kHostedPrefixes[] = {
        "web_search", "code_interpreter", "file_search",
        "image_generation", "computer_use", "mcp",
    };
    for (const std::string_view prefix : kHostedPrefixes) {
        if (type.size() >= prefix.size() && type.substr(0, prefix.size()) == prefix) {
            return true;
        }
    }
    return false;
}

std::string custom_tool_input_schema_json(const std::optional<CustomToolGrammar>& grammar) {
    std::string description =
        "The tool's complete free-form input, passed to it exactly as written (not JSON).";
    if (grammar) {
        description +=
            " It must match this " + grammar->syntax + " grammar:\n" + grammar->definition;
    }
    // Insertion order is the rendered order of the tool's parameters in the prompt.
    return RequestJson{
        {"type", "object"},
        {"properties",
         RequestJson{{kCustomToolInputParameter,
                      RequestJson{{"type", "string"}, {"description", std::move(description)}}}}},
        {"required", RequestJson::array({kCustomToolInputParameter})},
        {"additionalProperties", false}}
        .dump();
}

std::string custom_tool_arguments_json(const std::string& input) {
    return RequestJson{{kCustomToolInputParameter, input}}.dump();
}

void require_representable_custom_tool_input(const std::string& input, const std::string& param) {
    if (input.find("\n</parameter>") != std::string::npos) {
        bad_request("custom tool call input cannot contain a line break followed by </parameter>, "
                    "which is the tool format's value delimiter",
                    param, "invalid_tool_history");
    }
}

std::string custom_tool_input(const ninfer::GeneratedToolCall& call) {
    const Json arguments = Json::parse(call.arguments_json, nullptr, false);
    if (arguments.is_object() && arguments.size() == 1) {
        if (const auto input = arguments.find(kCustomToolInputParameter);
            input != arguments.end() && input->is_string()) {
            return input->get<std::string>();
        }
    }
    throw std::logic_error("custom tool '" + call.name +
                           "' call does not carry exactly one string input argument");
}

bool parse_openai_prompt_cache_breakpoint(const RequestJson& value, std::string_view param) {
    if (!value.contains("prompt_cache_breakpoint") ||
        value.at("prompt_cache_breakpoint").is_null()) {
        return false;
    }
    const RequestJson& breakpoint = value.at("prompt_cache_breakpoint");
    if (!breakpoint.is_object() || !breakpoint.contains("mode") ||
        !breakpoint.at("mode").is_string() ||
        breakpoint.at("mode").get<std::string>() != "explicit") {
        bad_request("prompt_cache_breakpoint must be {mode:'explicit'}", std::string(param),
                    "invalid_cache_breakpoint");
    }
    return true;
}

OpenAIPromptCachePolicy parse_openai_prompt_cache_policy(const RequestJson& body) {
    auto require_string_hint = [&](const char* field, std::optional<std::size_t> maximum = {}) {
        if (!body.contains(field) || body.at(field).is_null()) { return; }
        if (!body.at(field).is_string()) {
            bad_request(std::string(field) + " must be a string", field);
        }
        if (maximum && body.at(field).get_ref<const std::string&>().size() > *maximum) {
            bad_request(std::string(field) + " must be at most " + std::to_string(*maximum) +
                            " characters",
                        field);
        }
    };
    // Same bound the Responses parser applies when it keeps the key as a session name; a client or
    // gateway that namespaces a key per user easily passes 64 bytes.
    require_string_hint("prompt_cache_key", ninfer::kMaximumContextCacheSessionKeyBytes);
    require_string_hint("safety_identifier", 128U);
    require_string_hint("user");

    if (body.contains("prompt_cache_retention") && !body.at("prompt_cache_retention").is_null()) {
        if (!body.at("prompt_cache_retention").is_string()) {
            bad_request("prompt_cache_retention must be a string", "prompt_cache_retention");
        }
        const std::string value = body.at("prompt_cache_retention").get<std::string>();
        if (value != "in_memory" && value != "24h") {
            bad_request("prompt_cache_retention must be 'in_memory' or '24h'",
                        "prompt_cache_retention");
        }
    }

    OpenAIPromptCachePolicy policy;
    if (!body.contains("prompt_cache_options") || body.at("prompt_cache_options").is_null()) {
        return policy;
    }
    const RequestJson& options = body.at("prompt_cache_options");
    if (!options.is_object()) {
        bad_request("prompt_cache_options must be an object", "prompt_cache_options");
    }
    policy.automatic = OpenAIPromptCacheAutomatic::Requested;
    if (options.contains("mode") && !options.at("mode").is_null()) {
        if (!options.at("mode").is_string()) {
            bad_request("prompt_cache_options.mode must be a string", "prompt_cache_options");
        }
        const std::string mode = options.at("mode").get<std::string>();
        if (mode == "explicit") {
            policy.automatic = OpenAIPromptCacheAutomatic::Disabled;
        } else if (mode != "implicit") {
            bad_request("prompt_cache_options.mode must be 'implicit' or 'explicit'",
                        "prompt_cache_options");
        }
    }
    if (options.contains("ttl") && !options.at("ttl").is_null() &&
        (!options.at("ttl").is_string() || options.at("ttl").get<std::string>() != "30m")) {
        bad_request("prompt_cache_options.ttl must be '30m'", "prompt_cache_options");
    }
    return policy;
}

namespace {
// NINFER_OPENAI_SHARED_PREFIX=structural: a request that leaves prompt_cache_options out gets no
// default implicit candidate at its latest boundary; the Engine's structural candidates (after the
// tools, after the leading system/developer messages) stay enabled. A request that asks for implicit
// caching still gets its candidate. Unset, or any other value, keeps the default.
bool openai_shared_prefix_structural_only() {
    const char* value = std::getenv("NINFER_OPENAI_SHARED_PREFIX");
    return value != nullptr && std::string_view(value) == "structural";
}
} // namespace

void apply_openai_prompt_cache_policy(GenerationRequest& request, OpenAIPromptCachePolicy policy) {
    const OpenAIPromptCacheAutomatic requested_automatic = policy.automatic;
    if (policy.automatic == OpenAIPromptCacheAutomatic::Default &&
        openai_shared_prefix_structural_only()) {
        policy.automatic = OpenAIPromptCacheAutomatic::Disabled;
    }
    std::vector<std::optional<CacheBoundary>*> explicit_boundaries;
    for (ToolDefinition& tool : request.tools) {
        if (tool.cache_boundary_after) {
            explicit_boundaries.push_back(&tool.cache_boundary_after);
        }
    }
    for (ChatTurn& turn : request.messages) {
        for (ContentPart& part : turn.content) {
            if (part.cache_boundary_after) {
                explicit_boundaries.push_back(&part.cache_boundary_after);
            }
        }
        if (turn.cache_boundary_after) {
            explicit_boundaries.push_back(&turn.cache_boundary_after);
        }
    }

    std::optional<CacheBoundary>* automatic_target = nullptr;
    for (auto turn = request.messages.rbegin(); turn != request.messages.rend(); ++turn) {
        if (!turn->tool_calls.empty()) {
            automatic_target = &turn->cache_boundary_after;
            break;
        }
        if (!turn->content.empty()) {
            automatic_target = &turn->content.back().cache_boundary_after;
            break;
        }
    }
    if (automatic_target == nullptr && !request.tools.empty()) {
        automatic_target = &request.tools.back().cache_boundary_after;
    }

    const bool automatic_enabled =
        policy.automatic != OpenAIPromptCacheAutomatic::Disabled && automatic_target != nullptr &&
        (automatic_target->has_value() ||
         explicit_boundaries.size() < kMaximumExplicitPromptCacheMarkers);
    const bool automatic_merges_explicit   = automatic_enabled && automatic_target->has_value();
    const std::size_t explicit_write_slots = !automatic_enabled || automatic_merges_explicit
                                                 ? kMaximumExplicitPromptCacheMarkers
                                                 : kMaximumExplicitPromptCacheMarkers - 1U;
    const std::size_t first_selected       = explicit_boundaries.size() > explicit_write_slots
                                                 ? explicit_boundaries.size() - explicit_write_slots
                                                 : 0U;
    for (std::size_t index = 0; index < explicit_boundaries.size(); ++index) {
        if (index < first_selected) {
            explicit_boundaries[index]->reset();
        } else {
            explicit_boundaries[index]->value().kind =
                ninfer::PromptCacheMarkerKind::SharedStablePrefix;
            explicit_boundaries[index]->value().evidence =
                ninfer::SharedCandidateEvidence::ExplicitBoundary;
        }
    }

    if (automatic_enabled) {
        const ninfer::SharedCandidateEvidence evidence =
            policy.automatic == OpenAIPromptCacheAutomatic::Default
                ? ninfer::SharedCandidateEvidence::DefaultAutomatic
                : ninfer::SharedCandidateEvidence::RequestedAutomatic;
        if (*automatic_target) {
            automatic_target->value().evidence |= evidence;
        } else {
            *automatic_target = CacheBoundary{.evidence = evidence};
        }
    }
    // In default and implicit mode OpenAI's policy governs one boundary: the automatic marker this
    // function just placed at the end of the prompt. It says nothing about where a prompt's
    // structure already exposes a reusable prefix, so the Engine's structural boundaries stay
    // enabled. Disabling them left a request whose only shared candidate sat at the end of its own
    // prompt, which no differing request can ever match: ten identical-preamble requests each
    // recomputed their whole prompt. Explicit mode is the client taking every write decision, so
    // there the Engine adds none of its own.
    // Judged on what the request asked for: the structural-only mode above drops the default
    // implicit candidate, not the Engine's structural ones.
    request.allow_engine_automatic_shared_prefixes =
        requested_automatic != OpenAIPromptCacheAutomatic::Disabled;
}

namespace {

Json model_json(const ModelDescription& model, std::int64_t created) {
    // No client ecosystem agrees on one name for the context limit: max_model_len is
    // vLLM/llama.cpp's discovery field, context_window is Anthropic's Models API field, and
    // context_length is the OpenRouter/Ollama convention. OpenAI's own /v1/models spec has none of
    // them. Mirror the same value under all three so whichever a client reads, it gets the
    // configured context limit.
    //
    // Modalities follow the OpenRouter `architecture` object, which llama.cpp's router-mode
    // /models also emits: clients that gate image attachments on it see image input only when the
    // server was started with --vision, and video too when the model takes it (not Inkling-2).
    Json input = Json::array({"text"});
    if (model.vision) {
        input.push_back("image");
        if (model.video) { input.push_back("video"); }
    }
    return Json{{"id", model.id},
                {"object", "model"},
                {"created", created},
                {"owned_by", "ninfer"},
                {"max_model_len", model.max_model_len},
                {"context_window", model.max_model_len},
                {"context_length", model.max_model_len},
                {"architecture",
                 Json{{"input_modalities", std::move(input)},
                      {"output_modalities", Json::array({"text"})}}}};
}

} // namespace

std::string make_models_list(const ModelDescription& model, std::int64_t created) {
    return Json{{"object", "list"}, {"data", Json::array({model_json(model, created)})}}.dump();
}

std::string make_model_object(const ModelDescription& model, std::int64_t created) {
    return model_json(model, created).dump();
}

std::string make_error_body(const ApiError& error) {
    Json rendered     = {{"message", error.message}, {"type", error.type}};
    rendered["param"] = error.param.empty() ? Json(nullptr) : Json(error.param);
    rendered["code"]  = error.code.empty() ? Json(nullptr) : Json(error.code);
    return Json{{"error", std::move(rendered)}}.dump();
}

std::int64_t unix_time_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void validate_openai_model(std::string_view requested, std::string_view available) {
    if (requested == available) { return; }
    ApiError error;
    error.status  = 404;
    error.type    = "invalid_request_error";
    error.param   = "model";
    error.code    = "model_not_found";
    error.message = "model '" + std::string(requested) + "' not found";
    throw ApiException(std::move(error));
}

std::string new_openai_chat_completion_id() { return chat_identifier("chatcmpl-"); }

std::string new_openai_chat_tool_call_id() { return chat_identifier("call_"); }

std::string new_openai_request_id() { return responses_identifier("req"); }

std::string new_openai_response_id() { return responses_identifier("resp"); }

std::string new_openai_response_item_id(std::string_view prefix) {
    return responses_identifier(prefix);
}

namespace {

// A token's text for the wire. A token can end inside a multi-byte character, so its bytes alone
// are not always valid UTF-8: such a stretch becomes U+FFFD here, and `bytes` carries the exact
// value (OpenAI does the same).
std::string utf8_or_replacement(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size());
    std::size_t i = 0;
    while (i < bytes.size()) {
        const auto lead   = static_cast<unsigned char>(bytes[i]);
        std::size_t width = lead < 0x80           ? 1
                            : (lead >> 5) == 0x6  ? 2
                            : (lead >> 4) == 0xe  ? 3
                            : (lead >> 3) == 0x1e ? 4
                                                  : 0;
        bool valid        = width != 0 && i + width <= bytes.size();
        for (std::size_t j = 1; valid && j < width; ++j) {
            valid = (static_cast<unsigned char>(bytes[i + j]) & 0xc0) == 0x80;
        }
        // Overlong forms, surrogates and values past U+10FFFF are not UTF-8.
        if (valid && width == 2) { valid = lead >= 0xc2; }
        if (valid && width == 3) {
            const auto second = static_cast<unsigned char>(bytes[i + 1]);
            valid = !(lead == 0xe0 && second < 0xa0) && !(lead == 0xed && second >= 0xa0);
        }
        if (valid && width == 4) {
            const auto second = static_cast<unsigned char>(bytes[i + 1]);
            valid             = lead <= 0xf4 && !(lead == 0xf0 && second < 0x90) &&
                    !(lead == 0xf4 && second >= 0x90);
        }
        if (valid) {
            out.append(bytes.substr(i, width));
            i += width;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

nlohmann::json token_logprob_json(const ninfer::TokenLogprobEntry& entry) {
    nlohmann::json bytes = nlohmann::json::array();
    for (const char byte : entry.bytes) { bytes.push_back(static_cast<unsigned char>(byte)); }
    return nlohmann::json{{"token", utf8_or_replacement(entry.bytes)},
                          {"logprob", entry.logprob},
                          {"bytes", std::move(bytes)}};
}

} // namespace

nlohmann::json openai_logprob_entries(const std::vector<ninfer::TokenLogprob>& tokens) {
    nlohmann::json content = nlohmann::json::array();
    for (const ninfer::TokenLogprob& token : tokens) {
        nlohmann::json entry  = token_logprob_json(token.sampled);
        entry["top_logprobs"] = nlohmann::json::array();
        for (const ninfer::TokenLogprobEntry& alternative : token.top) {
            entry["top_logprobs"].push_back(token_logprob_json(alternative));
        }
        content.push_back(std::move(entry));
    }
    return content;
}

} // namespace ninfer::serve
