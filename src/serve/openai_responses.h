#pragma once

// OpenAI Responses protocol adapter. Request parsing, state normalization, response encoding and
// HTTP transport live in separate translation units; only wire-independent GenerationRequest is
// passed to GenerationService.

#include "serve/openai_common.h"
#include "serve/openai_responses_store.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::serve {

struct GenerationOutcome;

struct OpenAIResponsesPromptRequest {
    std::string model;
    GenerationRequest generation;
    OpenAIPromptCachePolicy cache_policy;
    std::vector<ChatTurn> input_turns;
    std::vector<nlohmann::json> input_items;
    std::optional<std::string> instructions;
    std::optional<std::string> previous_response_id;
    // Client-supplied cache bucketing hint (OpenAI's prompt_cache_key). Independent of `store`:
    // it identifies a client-managed conversation lineage for cache retention purposes even when
    // the caller never wants a retrievable Response object.
    std::optional<std::string> prompt_cache_key;
};

struct OpenAIResponsesCreateRequest {
    OpenAIResponsesPromptRequest prompt;
    nlohmann::json text_format = {{"type", "text"}};
    nlohmann::json metadata    = nlohmann::json::object();
    nlohmann::json tools       = nlohmann::json::array();
    nlohmann::json tool_choice = "auto";
    // Responses beta namespace tools are flattened for the Engine and restored only at the wire
    // boundary. Never infer a namespace by splitting an Engine function name.
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity> tool_identities;
    std::optional<int> requested_max_output_tokens;
    std::optional<int> max_tool_calls;
    bool parallel_tool_calls = true;
    bool store               = true;
    bool stream              = false;
    // include=["reasoning.encrypted_content"]: reasoning Items also carry `encrypted_content`.
    bool include_reasoning_encrypted_content = false;
};

struct OpenAIResponsesResolvedPrompt {
    GenerationRequest generation;
    OpenAIResponseContext parent;
    // The parent chain's Engine tool name -> client identity map (empty without a parent).
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity> parent_tool_identities;
    std::optional<std::string> session_key;
    ContextCacheHints cache_hints;
    bool preserve_thinking_semantic_change = false;
};

struct OpenAIResponsesRuntimeValues {
    float temperature       = 1.0F;
    float top_p             = 1.0F;
    int cached_input_tokens = 0;
};

struct BuiltOpenAIResponse {
    nlohmann::json body;
    std::vector<nlohmann::json> output_items;
    std::vector<ChatTurn> output_history;
};

OpenAIResponsesCreateRequest parse_openai_responses_create_request(const RequestJson& body,
                                                                   const RequestLimits& limits);

OpenAIResponsesPromptRequest
parse_openai_responses_input_tokens_request(const RequestJson& body, const RequestLimits& limits);

// Merges the current request's Engine-name -> client-identity map into the parent chain's, and
// throws a 400 duplicate_tool_name when one Engine name would stand for two client tools.
std::unordered_map<std::string, OpenAIResponsesFunctionIdentity>
merge_openai_responses_tool_identities(
    const std::unordered_map<std::string, OpenAIResponsesFunctionIdentity>& parent,
    const std::unordered_map<std::string, OpenAIResponsesFunctionIdentity>& current);

OpenAIResponsesResolvedPrompt
resolve_openai_responses_prompt(const OpenAIResponsesPromptRequest& request,
                                OpenAIResponsesStore& store, std::optional<std::string> response_id,
                                bool store_response);

BuiltOpenAIResponse make_openai_response_object(const std::string& id, std::int64_t created_at,
                                                const OpenAIResponsesCreateRequest& request,
                                                const OpenAIResponsesRuntimeValues& runtime,
                                                const GenerationOutcome& outcome);

// The opaque `encrypted_content` token for a reasoning Item. This server keeps the model's raw
// reasoning and has nothing to hide from the client, so the token is a versioned encoding of that
// text, not encryption and not a signature: anyone can build one for any text, exactly as they can
// already send that text as `content`. It exists so a client that replays only `encrypted_content`
// (the OpenAI store=false convention) restores the reasoning. Decoding accepts only this format;
// a token in another provider's format, or a damaged one, restores nothing.
std::string encode_reasoning_token(const std::string& reasoning_text);
// True when `token` claims to be in this server's format (whether or not it is intact).
bool has_reasoning_token_prefix(const std::string& token);
std::optional<std::string> decode_reasoning_token(const std::string& token);

std::string make_openai_response_input_tokens_body(int input_tokens);

struct OpenAIResponsesStreamFinish {
    BuiltOpenAIResponse response;
    std::vector<std::string> events_before_terminal;
};

class OpenAIResponsesEventStream {
public:
    OpenAIResponsesEventStream(std::string response_id, std::int64_t created_at,
                               OpenAIResponsesCreateRequest request,
                               OpenAIResponsesRuntimeValues runtime);
    ~OpenAIResponsesEventStream();
    OpenAIResponsesEventStream(OpenAIResponsesEventStream&&) noexcept;
    OpenAIResponsesEventStream& operator=(OpenAIResponsesEventStream&&) noexcept;

    OpenAIResponsesEventStream(const OpenAIResponsesEventStream&)            = delete;
    OpenAIResponsesEventStream& operator=(const OpenAIResponsesEventStream&) = delete;

    std::vector<std::string> start();
    std::vector<std::string> reasoning_delta(const std::string& text);
    std::vector<std::string> content_delta(const std::string& text);
    // A custom tool's input is not JSON, so finish() sends those calls whole.
    std::vector<std::string> tool_call_delta(const ninfer::OutputDelta& delta);
    OpenAIResponsesStreamFinish finish(const GenerationOutcome& outcome);
    std::string terminal(const BuiltOpenAIResponse& response);
    std::string failed(const ApiError& error);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::serve
