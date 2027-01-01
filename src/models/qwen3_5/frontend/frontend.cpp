#include "models/qwen3_5/frontend/frontend.h"

#include "models/qwen3_5/frontend/bundled_templates.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/glimmer_grammar.h"
#include "models/qwen3_5/frontend/glimmer_output.h"
#include "models/qwen3_5/frontend/mistral_output.h"
#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/ngram_sources.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_contract.h"
#include "models/qwen3_5/frontend/tool_grammar.h"
#include "text/unicode.h"
#include "text/grammar.h"
#include "runtime/contract/request.h"
#include <mutex>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {
namespace {

using Json   = nlohmann::json;
using Clock  = std::chrono::steady_clock;
namespace fi = frontend;

constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kThinkingControl =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n</think>\n\n";
static_assert(kThinkingControl.ends_with(fi::kCanonicalReasoningCloseSerialization));
// Qwen4 closes its reasoning with a bare marker ("<think>...</think>answer"): the same control text,
// with no line breaks around the marker.
constexpr std::string_view kThinkingControlBare =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.</think>";
constexpr std::string_view reasoning_close_for(fi::Pipeline pipeline) noexcept {
    return pipeline == fi::Pipeline::Qwen4 ? kThinkClose : fi::kCanonicalReasoningCloseSerialization;
}
constexpr double kRescaleFactor = 1.0 / 255.0;
constexpr double kVideoFps      = 2.0;
constexpr int kVideoMinFrames   = 4;
constexpr int kVideoMaxFrames   = 768;

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::int64_t require_integer(const Json& object, std::string_view field,
                             std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an integer");
    }
    return object.at(key).get<std::int64_t>();
}

double require_number(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be a number");
    }
    return object.at(key).get<double>();
}

double number_or_default(const Json& object, std::string_view field, std::string_view resource,
                         double default_value) {
    const std::string key(field);
    return object.contains(key) ? require_number(object, field, resource) : default_value;
}

std::int64_t integer_or_default(const Json& object, std::string_view field,
                                std::string_view resource, std::int64_t default_value) {
    const std::string key(field);
    return object.contains(key) ? require_integer(object, field, resource) : default_value;
}

const Json& require_object(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_object()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an object");
    }
    return object.at(key);
}

std::uint64_t positive_u64(std::int64_t value, std::string_view field) {
    if (value <= 0) { throw std::invalid_argument(std::string(field) + " must be positive"); }
    return static_cast<std::uint64_t>(value);
}

void validate_pixel_pipeline(const Json& config, std::string_view resource,
                             const fi::MediaProfile& profile) {
    for (const char* flag : {"do_resize", "do_rescale", "do_normalize", "do_convert_rgb"}) {
        if (config.contains(flag) && (!config[flag].is_boolean() || !config[flag].get<bool>())) {
            throw std::invalid_argument(std::string(resource) + "." + flag +
                                        " must be enabled for the compiled pixel pipeline");
        }
    }
    // Pillow's codes: 1 Lanczos, 3 bicubic.
    if (config.contains("resample") &&
        (!config["resample"].is_number_integer() ||
         config["resample"].get<int>() != (profile.lanczos ? 1 : 3))) {
        throw std::invalid_argument(std::string(resource) + ".resample must select " +
                                    (profile.lanczos ? "Lanczos" : "bicubic") + " interpolation");
    }
    if (require_integer(config, "patch_size", resource) != profile.patch ||
        require_integer(config, "temporal_patch_size", resource) != 2 ||
        require_integer(config, "merge_size", resource) != 2) {
        throw std::invalid_argument(std::string(resource) +
                                    " does not match the compiled Vision patch geometry");
    }
    const auto require_half_triplet = [&](std::string_view field) {
        const std::string key(field);
        if (!config.contains(key) || !config.at(key).is_array() || config.at(key).size() != 3) {
            throw std::invalid_argument(std::string(resource) + "." + key +
                                        " must contain three values");
        }
        for (const Json& value : config.at(key)) {
            if (!value.is_number() || value.get<double>() != 0.5) {
                throw std::invalid_argument(std::string(resource) + "." + key +
                                            " does not match the compiled normalization");
            }
        }
    };
    require_half_triplet("image_mean");
    require_half_triplet("image_std");
    if (number_or_default(config, "rescale_factor", resource, kRescaleFactor) != kRescaleFactor) {
        throw std::invalid_argument(std::string(resource) +
                                    ".rescale_factor does not match the compiled normalization");
    }
}

fi::ProcessorOptions processor_options(const FrontendResources& resources,
                                       Architecture architecture) {
    fi::ProcessorOptions options;
    if (architecture == Architecture::Glimmer) {
        options.profile = fi::MediaProfile::muse_glimmer();
    }
    const Json image =
        parse_resource_json(resources.preprocessor_config_json, "preprocessor_config.json");
    const Json video = parse_resource_json(resources.video_preprocessor_config_json,
                                           "video_preprocessor_config.json");
    validate_pixel_pipeline(image, "preprocessor_config.json", options.profile);
    validate_pixel_pipeline(video, "video_preprocessor_config.json", options.profile);
    if (architecture == Architecture::Glimmer) {
        // Muse Glimmer bounds an image in tokens; it has no pixel limits of its own.
        const auto factor = static_cast<std::uint64_t>(options.profile.factor());
        const std::uint64_t tokens =
            positive_u64(require_integer(image, "max_image_tokens", "preprocessor_config.json"),
                         "max_image_tokens");
        if (tokens > kMaximumVisionItemTokens) {
            throw std::invalid_argument(
                "preprocessor_config.json.max_image_tokens exceeds the Vision execution capacity");
        }
        options.image_min_pixels = 1;
        options.image_max_pixels = tokens * factor * factor;
        options.video_min_pixels = 1;
        options.video_max_pixels = options.image_max_pixels;
        return options;
    }

    const Json& image_size = require_object(image, "size", "preprocessor_config.json");
    const Json& video_size = require_object(video, "size", "video_preprocessor_config.json");

    options.image_min_pixels =
        positive_u64(require_integer(image_size, "shortest_edge", "preprocessor_config.json.size"),
                     "image shortest_edge");
    options.image_max_pixels =
        positive_u64(require_integer(image_size, "longest_edge", "preprocessor_config.json.size"),
                     "image longest_edge");
    options.video_min_pixels = positive_u64(
        require_integer(video_size, "shortest_edge", "video_preprocessor_config.json.size"),
        "video shortest_edge");
    options.video_max_pixels = positive_u64(
        require_integer(video_size, "longest_edge", "video_preprocessor_config.json.size"),
        "video longest_edge");
    options.video_fps =
        number_or_default(video, "fps", "video_preprocessor_config.json", kVideoFps);
    options.video_min_frames = static_cast<int>(
        integer_or_default(video, "min_frames", "video_preprocessor_config.json", kVideoMinFrames));
    options.video_max_frames = static_cast<int>(
        integer_or_default(video, "max_frames", "video_preprocessor_config.json", kVideoMaxFrames));
    if (options.video_fps != kVideoFps || options.video_min_frames != kVideoMinFrames ||
        options.video_max_frames != kVideoMaxFrames) {
        throw std::invalid_argument(
            "video_preprocessor_config.json does not match registered sampling defaults");
    }

    return options;
}

void validate_tokenizer_config(const FrontendResources& resources, Architecture architecture) {
    const Json tokenizer_config =
        parse_resource_json(resources.tokenizer_config_json, "tokenizer_config.json");
    if (architecture == Architecture::Dsv4) {
        // DeepSeek-V4: its template writes the BOS itself and its byte-level pipeline has no prefix space.
        if (tokenizer_config.value("add_bos_token", true)) {
            throw std::invalid_argument("tokenizer_config.json must set add_bos_token false: the chat template writes the BOS");
        }
        return;
    }
    if (architecture == Architecture::Glimmer) {
        // Muse Glimmer: the chat template writes bos_token; the tokenizer's BOS post-processor is not run.
        if (tokenizer_config.value("bos_token", std::string{}) != "<|begin_of_text|>") {
            throw std::invalid_argument("tokenizer_config.json must name <|begin_of_text|> as the Muse Glimmer BOS");
        }
        return;
    }
    if (architecture == Architecture::NemoChonk) {
        // Mistral 5: the chat template writes bos_token (<s>) itself, and the Tekken tokenizer.json has no
        // post-processor, so nothing else adds one.
        if (tokenizer_config.value("add_bos_token", true) ||
            tokenizer_config.value("bos_token", std::string{}) != "<s>") {
            throw std::invalid_argument(
                "tokenizer_config.json must name <s> as the Mistral 5 BOS and set add_bos_token false: the chat "
                "template writes the BOS");
        }
        return;
    }
    if (architecture == Architecture::Nanbeige) {
        // Nanbeige: Metaspace pipeline (prepend_scheme=first) with byte fallback; the HF
        // add_bos_token/add_prefix_space flags do not describe ninfer's native tokenizer
        // semantics. The invariant is the <unk> pad token.
        if (!tokenizer_config.contains("pad_token") || !tokenizer_config.at("pad_token").is_string() ||
            tokenizer_config.at("pad_token").get<std::string>() != "<unk>") {
            throw std::invalid_argument("tokenizer_config.json does not use the <unk> pad token");
        }
        return;
    }
    if (architecture == Architecture::MiniCPM5) {
        // MiniCPM5: the chat template writes bos_token (<s>) itself; pad is </s>.
        if (tokenizer_config.value("bos_token", std::string{}) != "<s>") {
            throw std::invalid_argument("tokenizer_config.json must name <s> as the MiniCPM5 BOS");
        }
        return;
    }
    if (tokenizer_config.value("add_bos_token", true) ||
        tokenizer_config.value("add_prefix_space", true)) {
        throw std::invalid_argument(
            "tokenizer_config.json does not match Qwen3.5 tokenizer prefix semantics");
    }
    if (!tokenizer_config.contains("pad_token") || !tokenizer_config.at("pad_token").is_string() ||
        tokenizer_config.at("pad_token").get<std::string>() != "<|endoftext|>") {
        throw std::invalid_argument(
            "tokenizer_config.json does not use the official <|endoftext|> pad token");
    }
}

fi::CompiledChatTemplate compile_chat_template(const FrontendResources& resources,
                                               const std::filesystem::path& override_path, Architecture architecture) {
    validate_tokenizer_config(resources, architecture);
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    const auto config             = nlohmann::ordered_json::parse(resources.tokenizer_config_json);
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    std::string source(resources.chat_template_jinja);
    std::string name = "artifact:chat_template.jinja";
    if (override_path.empty()) {
        if (auto bundled = bundled_template_for_stock(source)) {
            source = std::move(*bundled);
            name   = "bundled:chat_template.jinja (artifact carries the stock Qwen template)";
        }
    } else {
        name = override_path.string();
        std::ifstream file(override_path, std::ios::binary | std::ios::ate);
        if (!file) throw std::invalid_argument("cannot read chat template: " + name);
        const auto size = file.tellg();
        if (size <= 0 || size > 16 * 1024 * 1024) {
            throw std::invalid_argument(
                "chat template must be a nonempty UTF-8 source file up to 16 MiB: " + name);
        }
        source.resize(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(source.data(), static_cast<std::streamsize>(source.size()))) {
            throw std::invalid_argument("cannot read chat template: " + name);
        }
    }
    return fi::CompiledChatTemplate::resolve(source, std::move(name), std::move(tokens));
}

[[noreturn]] void throw_processor_error(const fi::ProcessorError& error) {
    switch (error.kind()) {
    case fi::ProcessorErrorKind::BudgetExceeded:
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
    case fi::ProcessorErrorKind::ContextLengthExceeded:
        throw RequestError(RequestErrorKind::ContextLengthExceeded, error.what());
    case fi::ProcessorErrorKind::InvalidMedia:
        throw RequestError(RequestErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown Qwen3.5 processor error kind");
}

[[noreturn]] void throw_context_length_exceeded(std::size_t tokens, std::uint32_t max_context,
                                                bool exact = true) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       runtime::context_length_message(tokens, max_context, exact));
}

std::vector<fi::ChatMessage> convert_messages(std::vector<ChatMessage> messages) {
    std::vector<fi::ChatMessage> result;
    result.reserve(messages.size());
    for (ChatMessage& source : messages) {
        fi::ChatMessage target;
        target.role              = source.role;
        target.reasoning_content = std::move(source.reasoning_content);
        target.tool_call_id      = std::move(source.tool_call_id);
        target.tool_calls.reserve(source.tool_calls.size());
        for (ToolCall& call : source.tool_calls) {
            target.tool_calls.push_back(
                fi::ToolCall{.id             = std::move(call.id),
                             .name           = std::move(call.name),
                             .arguments_json = std::move(call.arguments_json)});
        }
        target.parts.reserve(source.parts.size());
        for (MessagePart& part : source.parts) {
            switch (part.kind) {
            case MessagePartKind::Text:
                target.parts.push_back(fi::ChatPart::text_part(std::move(part.text)));
                break;
            case MessagePartKind::Media: {
                if (part.media.bytes.empty()) {
                    throw std::invalid_argument("frontend media input contains no owning bytes");
                }
                fi::MediaData media;
                media.source_name         = std::move(part.media.source_name);
                media.media_type          = std::move(part.media.media_type);
                media.bytes               = std::move(part.media.bytes);
                media.image_resize_policy = part.media.image_resize_policy;
                switch (part.media.kind) {
                case MediaKind::Image:
                    target.parts.push_back(fi::ChatPart::image(std::move(media)));
                    break;
                case MediaKind::Video:
                    target.parts.push_back(fi::ChatPart::video(std::move(media)));
                    break;
                default:
                    throw std::invalid_argument("frontend media kind is invalid");
                }
                break;
            }
            default:
                throw std::invalid_argument("frontend message-part kind is invalid");
            }
        }
        result.push_back(std::move(target));
    }
    return result;
}

fi::ChatRenderOptions render_options(const PromptOptions& options,
                                     std::span<const PromptCacheMarker> cache_markers = {}) {
    fi::ChatRenderOptions rendered{.continuation              = options.continuation,
                                   .enable_thinking           = options.enable_thinking,
                                   .reasoning_effort          = options.reasoning_effort,
                                   .preserve_thinking         = options.preserve_thinking,
                                   .chat_template_kwargs_json = options.chat_template_kwargs_json,
                                   .add_vision_id             = options.add_vision_id,
                                   .tool_jsons                = options.tool_jsons};
    rendered.cache_markers.assign(cache_markers.begin(), cache_markers.end());
    return rendered;
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

void assign_text_positions(PreparedPromptData& prompt) {
    const std::size_t count = prompt.token_ids.size();
    prompt.token_types.assign(count, 0);
    prompt.positions.resize(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t index = 0; index < count; ++index) {
            if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("prepared prompt position exceeds int32 range");
            }
            prompt.positions[axis * count + index] = static_cast<std::int32_t>(index);
        }
    }
    prompt.rope_delta = 0;
}

// The request's n-gram copy index over its final prompt tokens and proposal-only sources, built on
// the preparing thread so the Engine worker only moves it into the bound request.
void build_ngram_index(PreparedPromptData& prompt, std::uint32_t max_context,
                       const std::vector<TokenId>& boundaries) {
    auto index = std::make_unique<detail::NgramRequestIndex>(
        detail::ngram_index_capacity(max_context), boundaries);
    index->index_prompt(prompt.token_ids, prompt.external_prefix_tokens, prompt.ngram_sources);
    prompt.ngram_index.index = std::move(index);
}

// Returns the number of context positions a graft occupies.
std::uint32_t graft_context_slots(const PromptGraft& graft) {
    if (graft.kind == GraftKind::PrefillKV) {
        return static_cast<std::uint32_t>(graft.tokens.size());
    }
    return graft.n_slots;
}

// Places a graft's tokens at positions [0, n) and shifts everything the rendered prompt produced by
// n. Text-only positions advance by one per token on every M-RoPE axis, so a text prefix moves each
// later position -- Vision grids included -- by exactly n and leaves rope_delta unchanged.
//
// A prefill_kv graft contributes its replay ids, which prefill computes like any prompt text. A
// direct_kv or softprompt_kv graft contributes its placeholder ids: its state is installed at
// startup as a pinned checkpoint whose identity is exactly these ids, so a request binds to it
// as an exact source, and the prompt records that the prefix must never be prefilled.
void prepend_graft(const PromptGraft& graft, PreparedPromptData& prompt,
                   std::vector<std::optional<std::uint32_t>>& message_boundaries,
                   std::vector<std::optional<std::uint32_t>>& cache_boundaries) {
    const std::vector<TokenId>& tokens =
        graft.kind == GraftKind::PrefillKV ? graft.tokens : graft.placeholder_ids;
    const std::size_t shift = tokens.size();
    const std::size_t count = prompt.token_ids.size();
    const auto shifted      = [shift](std::uint32_t frontier) {
        return static_cast<std::uint32_t>(frontier + shift);
    };

    prompt.token_ids.insert(prompt.token_ids.begin(), tokens.begin(), tokens.end());
    prompt.token_types.insert(prompt.token_types.begin(), shift, 0);
    std::vector<std::int32_t> positions((count + shift) * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        std::int32_t* out = positions.data() + axis * (count + shift);
        for (std::size_t index = 0; index < shift; ++index) {
            out[index] = static_cast<std::int32_t>(index);
        }
        for (std::size_t index = 0; index < count; ++index) {
            out[shift + index] = prompt.positions[axis * count + index] +
                                 static_cast<std::int32_t>(shift);
        }
    }
    prompt.positions = std::move(positions);
    for (VisionItem& item : prompt.vision_items) {
        for (TokenSpan& span : item.token_spans) { span.begin += shift; }
    }
    if (prompt.identity.rewrite_checkpoint) {
        prompt.identity.rewrite_checkpoint->frontier =
            shifted(prompt.identity.rewrite_checkpoint->frontier);
        prompt.identity.rewrite_checkpoint->recovery_frontier =
            shifted(prompt.identity.rewrite_checkpoint->recovery_frontier);
    }
    for (std::uint32_t& frontier : prompt.identity.rewrite_execution_frontiers) {
        frontier = shifted(frontier);
    }
    for (std::optional<std::uint32_t>& boundary : message_boundaries) {
        if (boundary) { boundary = shifted(*boundary); }
    }
    for (std::optional<std::uint32_t>& boundary : cache_boundaries) {
        if (boundary) { boundary = shifted(*boundary); }
    }
    if (graft.kind != GraftKind::PrefillKV) {
        prompt.external_prefix_tokens = static_cast<std::uint32_t>(shift);
    }
}

VisionItem convert_vision_item(fi::VisionItem item) {
    VisionItem result;
    result.modality =
        item.modality == fi::Modality::Image ? PromptModality::Image : PromptModality::Video;
    result.grid = VisionGrid{.temporal = item.grid.t, .height = item.grid.h, .width = item.grid.w};
    result.patch_begin    = item.patch_begin;
    result.patch_count    = item.patch_count;
    result.content_digest = item.content_digest;
    result.timestamps     = std::move(item.timestamps);
    result.token_spans.reserve(item.token_spans.size());
    for (const fi::TokenSpan span : item.token_spans) {
        result.token_spans.push_back(TokenSpan{.begin = span.begin, .count = span.count});
    }
    return result;
}

StopPolicy merge_stop_policy(const fi::Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.include_model_defaults = caller.include_model_defaults;
    result.publish_stop_token     = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                          std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }
    // A default the caller also listed is the caller's stop, not only the checkpoint's.
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) {
            if (std::find(caller.token_ids.begin(), caller.token_ids.end(), token) ==
                caller.token_ids.end()) {
                result.model_default_token_ids.push_back(token);
            }
        }
    }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)ninfer::text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

std::optional<std::uint32_t> leading_instruction_boundary(std::span<const ChatRole> roles) {
    std::uint32_t leading = 0;
    while (leading < roles.size() &&
           (roles[leading] == ChatRole::System || roles[leading] == ChatRole::Developer)) {
        ++leading;
    }
    return leading != 0 ? std::optional<std::uint32_t>(leading) : std::nullopt;
}

bool exact_vision_frontier(std::uint32_t frontier, std::span<const VisionItem> items) {
    for (const VisionItem& item : items) {
        if (item.token_spans.empty()) { return false; }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        if (last.count > std::numeric_limits<std::size_t>::max() - last.begin) { return false; }
        const std::size_t end = last.begin + last.count;
        if (first.begin < frontier && frontier < end) { return false; }
    }
    return true;
}

PreparedContextCache
prepare_context_cache(ContextCacheHints hints, std::size_t message_count,
                      std::span<const std::optional<std::uint32_t>> message_boundaries,
                      std::span<const PromptCacheMarker> rendered_markers,
                      std::span<const std::optional<std::uint32_t>> cache_boundaries,
                      std::span<const VisionItem> vision_items,
                      std::optional<std::size_t> engine_tool_marker_index,
                      std::optional<std::uint32_t> leading_boundary,
                      std::optional<std::uint32_t> history_boundary, std::uint32_t graft_frontier) {
    if (hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    if (cache_boundaries.size() != rendered_markers.size()) {
        throw std::logic_error("rendered cache marker count changed during preparation");
    }

    PreparedContextCache out;
    out.automatic_shared_prefixes = hints.allow_engine_automatic_shared_prefixes;
    if (hints.session_key) {
        if (hints.session_key->empty() || hints.session_key->size() > kPreparedSessionKeyCapacity) {
            throw std::invalid_argument("context cache session_key must contain 1 to 256 bytes");
        }
        PreparedSessionKey key;
        key.size = static_cast<std::uint16_t>(hints.session_key->size());
        std::copy(hints.session_key->begin(), hints.session_key->end(), key.bytes.begin());
        out.session_key = key;
    }
    out.update_session_index = hints.update_session_index;

    for (const PromptCacheMarker marker : hints.markers) {
        switch (marker.kind) {
        case PromptCacheMarkerKind::SharedStablePrefix:
        case PromptCacheMarkerKind::PrivateLongAnchor:
            break;
        default:
            throw std::invalid_argument("context cache marker kind is invalid");
        }
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count > message_count ||
                marker.leading_instruction_bytes != 0 || marker.after_tool_count != 0 ||
                marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache message marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count == 0 || marker.after_message_count > message_count ||
                marker.after_message_part_count == 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count != 0) {
                throw std::invalid_argument("context cache message-part marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes == 0 ||
                marker.after_tool_count != 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache leading-instruction marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count == 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache tool marker is invalid");
            }
            break;
        default:
            throw std::invalid_argument("context cache marker location is invalid");
        }
        if (marker.kind == PromptCacheMarkerKind::SharedStablePrefix &&
            marker.evidence == SharedCandidateEvidence::None) {
            throw std::invalid_argument("shared context cache marker evidence is empty");
        }
    }

    out.opportunities.reserve(8U);
    const auto add_opportunity = [&](PromptCacheMarkerKind kind, SharedCandidateEvidence evidence,
                                     std::uint32_t frontier, std::uint32_t input_order) {
        if (frontier == 0 || !exact_vision_frontier(frontier, vision_items)) { return; }
        const auto duplicate = std::find_if(
            out.opportunities.begin(), out.opportunities.end(), [&](const auto& existing) {
                return existing.kind == kind && existing.frontier == frontier;
            });
        if (duplicate == out.opportunities.end()) {
            out.opportunities.push_back(PreparedCacheOpportunity{.kind        = kind,
                                                                 .evidence    = evidence,
                                                                 .frontier    = frontier,
                                                                 .input_order = input_order});
        } else if (kind == PromptCacheMarkerKind::SharedStablePrefix) {
            duplicate->evidence |= evidence;
        }
    };

    for (std::size_t index = 0; index < hints.markers.size(); ++index) {
        const PromptCacheMarker marker = hints.markers[index];
        const auto resolved            = cache_boundaries[index];
        if (!resolved) { continue; }
        add_opportunity(marker.kind, marker.evidence, *resolved, static_cast<std::uint32_t>(index));
    }

    // The product prompt: graft, leading System/Developer messages and tools, and any marker
    // inside them. Message boundaries past the leading messages never extend it.
    const std::uint32_t leading_messages = leading_boundary.value_or(0U);
    std::uint32_t product_end            = graft_frontier;
    const auto extend_product            = [&](std::optional<std::uint32_t> frontier) {
        if (frontier && exact_vision_frontier(*frontier, vision_items)) {
            product_end = std::max(product_end, *frontier);
        }
    };
    const bool tools_located = engine_tool_marker_index &&
                               *engine_tool_marker_index < cache_boundaries.size() &&
                               cache_boundaries[*engine_tool_marker_index].has_value();
    const bool leading_located = leading_boundary && *leading_boundary < message_boundaries.size() &&
                                 message_boundaries[*leading_boundary].has_value();
    if (tools_located) { extend_product(cache_boundaries[*engine_tool_marker_index]); }
    if (leading_located) { extend_product(message_boundaries[*leading_boundary]); }
    out.product_prompt_unbounded = engine_tool_marker_index && !tools_located && !leading_located;
    for (std::size_t index = 0; index < hints.markers.size(); ++index) {
        const PromptCacheMarker marker = hints.markers[index];
        bool inside                    = false;
        switch (marker.location) {
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
        case PromptCacheMarkerLocation::ToolBoundary:
            inside = true;
            break;
        case PromptCacheMarkerLocation::MessageBoundary:
        case PromptCacheMarkerLocation::MessagePartBoundary:
            inside = marker.after_message_count <= leading_messages;
            break;
        }
        if (inside) { extend_product(cache_boundaries[index]); }
    }
    out.product_prompt_end = product_end;

    std::uint32_t engine_order = static_cast<std::uint32_t>(hints.markers.size());
    // Every request selecting a graft starts with the same tokens, so the end of the graft is a
    // prefix other requests will match whatever the protocol's own cache policy says. Publishing it
    // is what makes a graft cost one replay instead of one per conversation.
    if (graft_frontier != 0) {
        add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                        SharedCandidateEvidence::EngineStructural, graft_frontier, engine_order++);
    }
    if (hints.allow_engine_automatic_shared_prefixes) {
        if (engine_tool_marker_index && *engine_tool_marker_index < cache_boundaries.size() &&
            cache_boundaries[*engine_tool_marker_index]) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineStructural,
                            *cache_boundaries[*engine_tool_marker_index], engine_order++);
        }
        if (leading_boundary && *leading_boundary < message_boundaries.size() &&
            message_boundaries[*leading_boundary]) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineStructural,
                            *message_boundaries[*leading_boundary], engine_order++);
        }
        // The history before the final user message: what separate questions about one document,
        // a regenerated or edited last message, and parallel requests over one conversation share.
        // Each such request's own prompt ends past it, so without this boundary none of them could
        // resume where another left off: each re-read the whole history (a 260K-token document,
        // 51 s per question). It comes from the prompt alone, as every boundary here does, so the
        // calls it splits do not depend on what the cache holds.
        if (history_boundary && *history_boundary > leading_messages &&
            *history_boundary < message_boundaries.size() && message_boundaries[*history_boundary]) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineStructural,
                            *message_boundaries[*history_boundary], engine_order++);
        }
    }
    return out;
}

} // namespace

ModelSamplingDefaults default_sampling(Architecture architecture) {
    ModelSamplingDefaults sampling;
    if (architecture == Architecture::Dsv4) {
        // DeepSeek's recommendation for V4: temperature 1.0, no nucleus cut, no penalties, and no top-k.
        // The default keeps the best 20 (a speculative round accepts more drafts from a narrower target);
        // a request's top_k 0 takes the whole candidate domain (kMaximumTopK).
        sampling.thinking     = {.temperature = 1.0F, .top_k = 20, .top_p = 1.0F};
        sampling.non_thinking = sampling.thinking;
        return sampling;
    }
    if (architecture == Architecture::Glimmer) {
        // Muse Glimmer 1.5's generation_config.json, exactly: temperature 1.0, top_p 0.95, top_k 64. Its
        // effort only changes the system prompt, so both modes sample alike.
        static_assert(kMaximumTopK >= 64, "Glimmer's published top_k is 64");
        sampling.thinking     = {.temperature = 1.0F, .top_k = 64, .top_p = 0.95F};
        sampling.non_thinking = sampling.thinking;
        return sampling;
    }
    if (architecture == Architecture::NemoChonk) {
        // The NemoChonk model card: temperature 1.0, top_p 1.0, min_p 0.005, and no top-k (top_k 0 takes the
        // whole candidate domain, kMaximumTopK). Its effort only changes [MODEL_SETTINGS], so both modes sample
        // alike.
        sampling.thinking     = {.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F};
        sampling.non_thinking = sampling.thinking;
        return sampling;
    }
    sampling.thinking     = {.temperature      = 1.0F,
                             .top_k            = 20,
                             .top_p            = 0.95F,
                             .min_p            = 0.0F,
                             .presence_penalty = architecture == Architecture::Qwen3_5Moe ? 1.5F : 0.0F,
                             .frequency_penalty = 0.0F};
    sampling.non_thinking = {.temperature       = 0.7F,
                             .top_k             = 20,
                             .top_p             = 0.80F,
                             .min_p             = 0.0F,
                             .presence_penalty  = 1.5F,
                             .frequency_penalty = 0.0F};
    return sampling;
}

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, FrontendOptions options)
        : chat_template(compile_chat_template(resources, options.chat_template_path, options.architecture)),
          tokenizer(resources.tokenizer),
          processor(options.vision_enabled ? processor_options(resources, options.architecture)
                                           : fi::ProcessorOptions{}),
          vision_enabled(options.vision_enabled), max_context(options.max_context),
          grafts(std::move(options.grafts)), steering_names(std::move(options.steering_names)),
          lora_names(std::move(options.lora_names)), architecture(options.architecture) {
        fi::bound_merged_tokens(processor, options.vision_max_merged_tokens);
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        // A prompt's media may take its whole context; past it the prompt is refused, never shrunk.
        processor.max_vision_tokens = options.max_context;
        processor.max_raw_patches   = std::uint64_t{options.max_context} * kRawPatchesPerVisionToken;
        if (vision_enabled) {
            // Items are prepared and encoded one at a time, so the live capacity must hold one
            // item at the configured pixel ceilings (--vision-max-merged lowers them); a prompt
            // whose items together need more than it holds is refused.
            const std::uint64_t minimum_live =
                fi::nominal_item_vision_tokens(processor) *
                processor.profile.patch_bytes_per_token();
            if (minimum_live > options.media_live_bytes) {
                throw std::invalid_argument(
                    "media live-byte capacity (--media-live-mib) cannot hold one Vision item at "
                    "the configured size: it needs at least " +
                    std::to_string((minimum_live + (1U << 20) - 1) >> 20) +
                    " MiB (lower --vision-max-merged or raise --media-live-mib)");
            }
            media_cache = std::make_shared<fi::MediaPreprocessCache>(
                options.media_cache_bytes, options.media_live_bytes,
                options.media_preprocess_threads, static_cast<std::size_t>(minimum_live));
        }
        if (!tokenizer || resources.public_token_count != tokenizer->vocab_size()) {
            throw std::invalid_argument(
                "Frontend requires the parsed model tokenizer and public token domain");
        }
        ngram_index = options.ngram_index;
        if (ngram_index) {
            for (int id = 0; id < static_cast<int>(tokenizer->vocab_size()); ++id) {
                if (tokenizer->is_special_token(id)) { ngram_boundaries.push_back(id); }
            }
        }
        sampling            = default_sampling(options.architecture);
        grammar_cache_bytes = options.grammar_cache_bytes;
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        if (architecture == Architecture::Glimmer) {
            // Muse Glimmer's reasoning is its self-addressed messages, not a `</think>` span: there is no
            // canonical early-close suffix (thinking_control_token_count() is 0), and the control tokens its
            // output decoder reads must exist.
            (void)fi::GlimmerControlTokens::find(*tokenizer);
        } else if (architecture == Architecture::NemoChonk) {
            // Mistral 5 marks its reasoning with [THINK]/[/THINK] tokens its output decoder reads; there is no
            // early-close control either.
            (void)fi::MistralControlTokens::find(*tokenizer);
        } else if (architecture == Architecture::Nanbeige) {
            // Nanbeige carries no canonical Qwen thinking-control suffix (its own chat template
            // owns reasoning markup); thinking_control_tokens stays null, which consumers already
            // tolerate (the token-count query returns 0).
        } else {
            init_thinking_control();
        }
        validate_grafts(options.max_context);
    }

    void init_thinking_control() {
        const std::string_view control =
            tokenizer->pipeline() == fi::Pipeline::Qwen4 ? kThinkingControlBare : kThinkingControl;
        std::vector<TokenId> encoded = tokenizer->encode(control);
        if (encoded.empty()) {
            throw std::invalid_argument(
                "Qwen tokenizer cannot encode the canonical thinking control suffix");
        }
        const std::string exact =
            tokenizer->decode(encoded, fi::DecodeOptions{.skip_special_tokens = false});
        const std::string presented =
            tokenizer->decode(encoded, fi::DecodeOptions{.skip_special_tokens = true});
        if (exact != control || presented.find(kThinkClose) == std::string::npos) {
            throw std::invalid_argument(
                "Qwen tokenizer cannot present the canonical thinking control suffix");
        }
        for (const TokenId token : encoded) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument(
                    "canonical thinking control suffix contains a default terminal token");
            }
        }
        thinking_control_tokens = std::make_shared<const std::vector<TokenId>>(std::move(encoded));
    }

    void validate_grafts(std::uint32_t max_context) const {
        for (const PromptGraft& graft : grafts) {
            const std::uint32_t slots = graft_context_slots(graft);
            if (slots == 0 || slots >= max_context) {
                throw std::invalid_argument("graft '" + graft.name +
                                            "' leaves no room for a prompt within max_context");
            }
            if (graft.kind != GraftKind::PrefillKV && graft.placeholder_ids.size() != slots) {
                throw std::invalid_argument("graft '" + graft.name +
                                            "' has no placeholder id for every injected slot");
            }
            const std::vector<TokenId>& tokens =
                graft.kind == GraftKind::PrefillKV ? graft.tokens : graft.placeholder_ids;
            for (const TokenId token : tokens) {
                if (!tokenizer->is_valid_token(token)) {
                    throw std::invalid_argument("graft '" + graft.name +
                                                "' contains a token outside the vocabulary");
                }
            }
        }
    }

    // The steering vector named `name` (an index into steering_names), or -1 when no vector has
    // that name.
    [[nodiscard]] std::int32_t find_steering(std::string_view name) const {
        for (std::size_t i = 0; i < steering_names.size(); ++i) {
            if (steering_names[i] == name) { return static_cast<std::int32_t>(i); }
        }
        return -1;
    }

    // The LoRA slot a request names, or -1 for the base model (an empty name).
    [[nodiscard]] std::int32_t find_lora(const std::string& name) const {
        if (name.empty()) { return -1; }
        for (std::size_t i = 0; i < lora_names.size(); ++i) {
            if (lora_names[i] == name) { return static_cast<std::int32_t>(i); }
        }
        throw std::invalid_argument("unknown LoRA adapter '" + name + "'");
    }

    // The LoRA slot a request names (find_lora), after checking it may be combined with the
    // request's graft. prepare() and count_tokens() both resolve it here, so a count is refused
    // exactly when generation would be. An installed graft is the base model's K/V and recurrent
    // state; under an adapter every layer computes differently, so it would be the wrong context.
    // A prefill_kv graft is replayed and so computed with the adapter like any prompt text.
    [[nodiscard]] std::int32_t find_lora_for(const PromptOptions& options,
                                             const PromptGraft* graft) const {
        const std::int32_t lora = find_lora(options.lora);
        if (lora >= 0 && graft && graft->kind != GraftKind::PrefillKV) {
            throw std::invalid_argument("graft '" + graft->name +
                                        "' holds base-model state and cannot be combined with LoRA "
                                        "adapter '" + options.lora + "'");
        }
        return lora;
    }

    // What a request's PromptOptions::graft selects: one loaded name, or several joined by '+',
    // at most one of them a prompt graft and at most one a control vector. Empty selects nothing.
    struct GraftSelection {
        const PromptGraft* graft = nullptr;
        std::int32_t steering    = -1;
    };

    [[nodiscard]] GraftSelection select_grafts(const std::string& spec) const {
        GraftSelection out;
        if (spec.empty()) { return out; }
        std::size_t begin = 0;
        while (true) {
            const std::size_t plus      = spec.find('+', begin);
            const std::string_view name = std::string_view(spec).substr(
                begin, plus == std::string::npos ? std::string::npos : plus - begin);
            if (name.empty()) {
                throw std::invalid_argument("graft selection '" + spec + "' has an empty name");
            }
            if (const std::int32_t steering = find_steering(name); steering >= 0) {
                if (out.steering >= 0) {
                    throw std::invalid_argument("graft selection '" + spec +
                                                "' names two control vectors; a request runs at most one");
                }
                out.steering = steering;
            } else {
                const auto graft = std::find_if(grafts.begin(), grafts.end(),
                                                [&](const PromptGraft& g) { return g.name == name; });
                if (graft == grafts.end()) {
                    throw std::invalid_argument("unknown graft '" + std::string(name) + "'");
                }
                if (out.graft != nullptr) {
                    throw std::invalid_argument("graft selection '" + spec +
                                                "' names two prompt grafts; a request runs at most one");
                }
                out.graft = &*graft;
            }
            if (plus == std::string::npos) { break; }
            begin = plus + 1;
        }
        // An installed graft is the base model's K/V and recurrent state; under a control vector
        // every layer past the first steered one computes differently, so it would be the wrong
        // context. A prefill_kv graft is replayed, and so computed with the vector like any prompt.
        if (out.graft != nullptr && out.steering >= 0 && out.graft->kind != GraftKind::PrefillKV) {
            throw std::invalid_argument("graft '" + out.graft->name +
                                        "' holds base-model state and cannot be combined with "
                                        "control vector '" +
                                        steering_names[static_cast<std::size_t>(out.steering)] + "'");
        }
        return out;
    }

    fi::CompiledChatTemplate chat_template;
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    fi::ProcessorOptions processor;
    std::shared_ptr<fi::MediaPreprocessCache> media_cache;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool vision_enabled             = true;
    std::uint32_t max_context       = 0;
    std::size_t grammar_cache_bytes = 0;
    std::vector<PromptGraft> grafts;
    std::vector<std::string> steering_names;
    std::vector<std::string> lora_names;
    Architecture architecture = Architecture::Qwen3_5;
    bool ngram_index = false;
    // Special tokens: n-gram copy spans end at them.
    std::vector<TokenId> ngram_boundaries;
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            std::vector<std::string> vocab(tokenizer->vocab_size());
            for (std::size_t id = 0; id < vocab.size(); ++id) {
                if (!tokenizer->is_valid_token(static_cast<TokenId>(id))) { continue; }
                const auto decoded = tokenizer->decoded_token(static_cast<TokenId>(id));
                if (!decoded.special) { vocab[id] = decoded.bytes; }
            }
            std::vector<TokenId> frame;
            if (architecture == Architecture::Glimmer) frame = fi::mark_glimmer_frame(*tokenizer, vocab);
            grammar_compiler = std::make_unique<text::GrammarCompiler>(
                std::move(vocab), defaults.token_ids, grammar_cache_bytes, std::move(frame));
        });
        return *grammar_compiler;
    }
};

std::span<const std::int32_t> PreparedPromptData::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != token_ids.size() * 3) {
        throw std::out_of_range("invalid prepared-prompt position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * token_ids.size(), token_ids.size());
}

PreparedPrompt::PreparedPrompt() noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    PromptSummary summary{.starts_in_reasoning = data_->starts_in_reasoning,
                          .prompt_tokens       = checked_token_count(data_->token_ids.size()),
                          .has_media           = data_->has_media()};
    summary.product_prompt_unbounded = data_->context_cache.product_prompt_unbounded;
    summary.thinking_off_unsupported = data_->thinking_off_unsupported;
    summary.vision_items = static_cast<std::uint32_t>(data_->vision_items.size());
    for (const auto& item : data_->vision_items) { summary.vision_patches += item.patch_count; }
    return summary;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    if (data_ == nullptr) { return {}; }
    const PrepareStats& stats = data_->prepare;
    return PromptPreparationStats{
        .seconds                       = stats.seconds,
        .media_preprocess_seconds      = stats.media_preprocess_seconds,
        .media_preprocess_work_seconds = stats.media_preprocess_work_seconds,
        .tokenize_seconds              = stats.tokenize_seconds,
        .media_items                   = stats.media_items,
        .media_bytes                   = stats.media_bytes,
        .raw_patches                   = stats.raw_patches,
        .vision_tokens                 = stats.vision_tokens,
        .patch_bytes                   = stats.patch_bytes,
        .media_cache_hits              = stats.media_cache_hits,
        .media_cache_misses            = stats.media_cache_misses,
        .media_singleflight_waits      = stats.media_singleflight_waits,
        .built_patch_bytes             = stats.built_patch_bytes,
        .reused_patch_bytes            = stats.reused_patch_bytes,
    };
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

Frontend make_frontend(const FrontendResources& resources, FrontendOptions options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, std::move(options)));
}

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

PreparedPrompt PreparedPromptAccess::copy(const PreparedPrompt& prompt) {
    return PreparedPrompt(std::make_unique<PreparedPromptData>(view(prompt)));
}

const PreparedPromptData& FrontendTestAccess::inspect(const PreparedPrompt& prompt) {
    return PreparedPromptAccess::view(prompt);
}

PreparedPromptData& FrontendTestAccess::edit(PreparedPrompt& prompt) {
    if (!prompt.data_) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const auto start              = Clock::now();
    const PromptOptions options   = input.options;
    ContextCacheHints cache_hints = std::move(input.context_cache);
    if (cache_hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    const Impl::GraftSelection selection = impl_->select_grafts(options.graft);
    const PromptGraft* graft             = selection.graft;
    const std::int32_t lora              = impl_->find_lora_for(options, graft);
    // The rendered prompt gets whatever context the graft leaves.
    const std::uint32_t prompt_context =
        impl_->max_context - (graft ? graft_context_slots(*graft) : 0U);
    std::vector<ChatRole> message_roles;
    message_roles.reserve(input.messages.size());
    for (const ChatMessage& message : input.messages) { message_roles.push_back(message.role); }
    // Loaded-on-demand tools are callable but not rendered in the system prompt (see
    // PromptOptions::loaded_tool_jsons), so only the parser and grammar contract sees them.
    std::vector<std::string> callable_tool_jsons = options.tool_jsons;
    callable_tool_jsons.insert(callable_tool_jsons.end(), options.loaded_tool_jsons.begin(),
                               options.loaded_tool_jsons.end());
    const auto tool_call_output = fi::build_tool_call_output_contract(callable_tool_jsons);
    const std::optional<std::uint32_t> leading_boundary =
        leading_instruction_boundary(message_roles);
    // The messages before a final user message (prepare_context_cache).
    const std::optional<std::uint32_t> history_boundary =
        message_roles.size() >= 2 && message_roles.back() == ChatRole::User
            ? std::optional<std::uint32_t>(static_cast<std::uint32_t>(message_roles.size() - 1))
            : std::nullopt;
    std::vector<PromptCacheMarker> rendered_markers = cache_hints.markers;
    std::optional<std::size_t> engine_tool_marker_index;
    // The tool boundary is always resolved: it bounds the product prompt (lossy prefill's M) even
    // when the protocol's own cache policy keeps it from becoming a shared opportunity. A resolved
    // boundary only records a token frontier; it does not change tokenization.
    if (!options.tool_jsons.empty()) {
        engine_tool_marker_index = rendered_markers.size();
        rendered_markers.push_back(PromptCacheMarker{
            .kind             = PromptCacheMarkerKind::SharedStablePrefix,
            .evidence         = SharedCandidateEvidence::EngineStructural,
            .location         = PromptCacheMarkerLocation::ToolBoundary,
            .after_tool_count = static_cast<std::uint32_t>(options.tool_jsons.size()),
        });
    }
    const std::size_t message_count       = input.messages.size();
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }

    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.tool_call_output    = tool_call_output;
    if (impl_->ngram_index) {
        // Only tool results feed proposal sources, and only their de-numbered runs; together
        // they are bounded by the context capacity.
        std::size_t remaining = impl_->max_context;
        for (const auto& message : messages) {
            if (remaining == 0) { break; }
            if (message.role != ChatRole::Tool) { continue; }
            for (const auto& part : message.parts) {
                if (remaining == 0) { break; }
                if (part.kind != fi::ChatPartKind::Text) { continue; }
                fi::check_preparation_control(control, "n-gram proposal sources");
                fi::for_each_ngram_numbered_source(part.text, [&](std::string&& source) {
                    if (remaining == 0) { return false; }
                    auto tokens = impl_->tokenizer->encode(source, {.max_tokens = remaining});
                    fi::check_preparation_control(control, "n-gram proposal sources");
                    remaining -= tokens.size();
                    result.ngram_sources.push_back(std::move(tokens));
                    return remaining != 0;
                });
            }
        }
    }
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    if (has_media) {
        fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                                impl_->media_cache);
        fi::ProcessedInput processed;
        try {
            processed =
                processor.process(std::move(messages), render_options(options, rendered_markers),
                                  control, prompt_context);
        } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
        result.token_ids.assign(processed.input_ids.begin(), processed.input_ids.end());
        result.starts_in_reasoning  = processed.starts_in_reasoning;
        result.thinking_off_unsupported = processed.thinking_off_unsupported;
        result.continuation_content = std::move(processed.continuation_content);
        result.token_types          = std::move(processed.token_types);
        result.positions            = std::move(processed.positions);
        result.rope_delta           = processed.rope_delta;
        result.media_payloads       = std::move(processed.media_payloads);
        result.vision_items.reserve(processed.vision_items.size());
        for (fi::VisionItem& item : processed.vision_items) {
            result.vision_items.push_back(convert_vision_item(std::move(item)));
        }
        result.prepare.media_items              = processed.stats.media_items;
        result.prepare.media_bytes              = processed.stats.media_bytes;
        result.prepare.raw_patches              = processed.stats.raw_patches;
        result.prepare.vision_tokens            = processed.stats.vision_tokens;
        result.prepare.attention_pairs          = processed.stats.attention_pairs;
        result.prepare.patch_bytes              = processed.stats.patch_bytes;
        result.prepare.media_cache_hits         = processed.stats.media_cache_hits;
        result.prepare.media_cache_misses       = processed.stats.media_cache_misses;
        result.prepare.media_singleflight_waits = processed.stats.media_singleflight_waits;
        result.prepare.built_patch_bytes        = processed.stats.built_patch_bytes;
        result.prepare.reused_patch_bytes       = processed.stats.reused_patch_bytes;
        result.prepare.media_preprocess_seconds = processed.stats.media_preprocess_seconds;
        result.prepare.media_preprocess_work_seconds =
            processed.stats.media_preprocess_work_seconds;
        result.prepare.tokenize_seconds    = processed.stats.tokenize_seconds;
        result.identity.rewrite_checkpoint = processed.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(processed.rewrite_execution_frontiers);
        message_boundaries = std::move(processed.message_boundaries);
        cache_boundaries   = std::move(processed.cache_boundaries);
    } else {
        const fi::RenderedChat rendered = impl_->chat_template.render(
            messages, render_options(options, rendered_markers), control);
        result.starts_in_reasoning  = rendered.starts_in_reasoning;
        result.thinking_off_unsupported = rendered.thinking_off_unsupported;
        result.continuation_content = rendered.continuation_content;
        const auto tokenize_started = Clock::now();
        fi::EncodedChat encoded     = fi::encode_rendered_chat(
            *impl_->tokenizer, rendered, static_cast<std::size_t>(prompt_context) + 1U);
        result.prepare.tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - tokenize_started).count();
        fi::check_preparation_control(control, "tokenization");
        if (encoded.input_ids.size() > prompt_context) {
            // The encode above stopped one token past the limit: count on to say how long it is.
            const std::size_t limit = runtime::context_length_count_limit(impl_->max_context);
            const std::size_t count =
                impl_->tokenizer
                    ->encode_with_boundaries(rendered.text, {}, {.max_tokens = limit},
                                             rendered.literal_spans)
                    .input_ids.size();
            const std::size_t graft_tokens = impl_->max_context - prompt_context;
            throw_context_length_exceeded(count + graft_tokens, impl_->max_context, count < limit);
        }
        result.token_ids                   = std::move(encoded.input_ids);
        result.identity.rewrite_checkpoint = encoded.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(encoded.rewrite_execution_frontiers);
        message_boundaries = std::move(encoded.message_boundaries);
        cache_boundaries   = std::move(encoded.cache_boundaries);
        assign_text_positions(result);
    }
    (void)checked_token_count(result.token_ids.size());
    if (graft) { prepend_graft(*graft, result, message_boundaries, cache_boundaries); }
    result.steering          = selection.steering;
    result.lora              = lora;
    result.identity.reusable = true;
    // A replayed graft's end is published as a shared prefix, so the graft is prefilled once. A
    // direct graft already is a pinned checkpoint at that frontier and publishes nothing there.
    result.context_cache = prepare_context_cache(
        std::move(cache_hints), message_count, message_boundaries, rendered_markers,
        cache_boundaries, result.vision_items, engine_tool_marker_index, leading_boundary,
        history_boundary, graft && graft->kind == GraftKind::PrefillKV ? graft_context_slots(*graft) : 0U);
    if (impl_->ngram_index) {
        fi::check_preparation_control(control, "n-gram index");
        build_ngram_index(result, impl_->max_context, impl_->ngram_boundaries);
    }
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const PromptOptions options           = input.options;
    const PromptGraft* graft              = impl_->select_grafts(options.graft).graft;
    (void)impl_->find_lora_for(options, graft);
    const std::size_t graft_tokens        = graft ? graft_context_slots(*graft) : 0U;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (!has_media) {
        const fi::RenderedChat rendered =
            impl_->chat_template.render(messages, render_options(options), control);
        const std::uint32_t count = checked_token_count(
            graft_tokens + fi::encode_rendered_chat(*impl_->tokenizer, rendered).input_ids.size());
        fi::check_preparation_control(control, "tokenization");
        return count;
    }

    fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                            impl_->media_cache);
    try {
        return checked_token_count(
            graft_tokens +
            processor.count_tokens(std::move(messages), render_options(options), control));
    } catch (const fi::ProcessorError& error) { throw_processor_error(error); }
}

MediaCacheSummary Frontend::media_cache_summary() const {
    if (impl_ == nullptr || !impl_->media_cache) { return {}; }
    const fi::MediaCacheStats stats = impl_->media_cache->stats();
    return MediaCacheSummary{
        .capacity_bytes      = stats.capacity_bytes,
        .live_capacity_bytes = stats.live_capacity_bytes,
        .retained_bytes      = stats.retained_bytes,
        .live_bytes          = stats.live_bytes,
        .entries             = stats.entries,
        .inflight            = stats.inflight,
        .queued_tasks        = stats.queued_tasks,
        .active_tasks        = stats.active_tasks,
        .preprocess_threads  = stats.preprocess_threads,
        .hits                = stats.hits,
        .misses              = stats.misses,
        .singleflight_waits  = stats.singleflight_waits,
        .evictions           = stats.evictions,
        .oversize_bypasses   = stats.oversize_bypasses,
    };
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(token_ids.size(), impl_->max_context);
    }
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.token_ids           = std::move(token_ids);
    assign_text_positions(result);
    result.identity.reusable                  = allow_prefix_identity;
    result.context_cache.update_session_index = false;
    if (impl_->ngram_index) {
        build_ngram_index(result, impl_->max_context, impl_->ngram_boundaries);
    }
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->encode(text);
}

std::string Frontend::token_bytes(TokenId token) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return std::string(impl_->tokenizer->decode_token_bytes(token, false));
}

namespace {

// A constrained reply ends where its grammar does, at the model's own EOS, and is published as text.
void require_constrainable(const StopPolicy& defaults, const StopPolicy& caller_stop, const OutputOptions& output,
                           RequestErrorKind kind) {
    if (defaults.token_ids.empty() || !caller_stop.token_ids.empty() || !caller_stop.strings.empty() ||
        !caller_stop.include_model_defaults || caller_stop.publish_stop_token || output.raw ||
        output.preserve_special_tokens) {
        throw RequestError(kind, "constraints require default EOS, text output, no custom stops, and "
                                 "one output language");
    }
}

void require_json_beside_tools(const OutputConstraint& constraint) {
    if (constraint.kind != OutputConstraintKind::JsonObject && constraint.kind != OutputConstraintKind::JsonSchema) {
        throw RequestError(text::constraint_error_kind(constraint.kind),
                           "active tools can be combined with JSON output constraints");
    }
}

} // namespace

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    if (impl_->architecture == Architecture::Glimmer || impl_->architecture == Architecture::NemoChonk) {
        return make_framed_output_session(prompt, std::move(policy), caller_stop, output, thinking,
                                          constraint, tool_choice);
    }
    auto tool_contract = fi::select_tool_call_contract(prompt.data_->tool_call_output, tool_choice);
    if (constraint && tool_contract && tool_contract->tools.empty()) tool_contract.reset();
    const bool combined = constraint && tool_contract && !tool_contract->tools.empty();
    if (combined) {
        require_json_beside_tools(*constraint);
        if (!tool_contract->constrained) {
            auto structured         = std::make_shared<fi::ToolCallOutputContract>(*tool_contract);
            structured->constrained = true;
            tool_contract           = std::move(structured);
        }
    }
    const bool tool_constraint = tool_contract && tool_contract->constrained;
    std::unique_ptr<text::GrammarSession> matcher;
    if (constraint || tool_constraint) {
        require_constrainable(impl_->defaults, caller_stop, output,
                              tool_constraint ? RequestErrorKind::InvalidToolConstraint
                                              : text::constraint_error_kind(constraint->kind));
        try {
            const auto close = prompt.data_->starts_in_reasoning
                                   ? reasoning_close_for(impl_->tokenizer->pipeline())
                                   : std::string_view{};
            if (tool_constraint) {
                for (const auto& tool : tool_contract->tools) {
                    if (tool.name.size() > output.tool_name_max_length ||
                        !std::all_of(tool.name.begin(), tool.name.end(), [](unsigned char c) {
                            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                   (c >= '0' && c <= '9') || c == '_' || c == '-';
                        }))
                        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                                           "tool name is outside the output contract: " +
                                               tool.name);
                }
                matcher = fi::compile_tool_grammar(impl_->grammars(), *tool_contract, close,
                                                   prompt.data_->continuation_content, constraint);
            } else {
                matcher = impl_->grammars().compile(*constraint, close,
                                                    prompt.data_->continuation_content);
            }
        } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
            throw RequestError(tool_constraint ? RequestErrorKind::InvalidToolConstraint
                                               : text::constraint_error_kind(constraint->kind),
                               error.what());
        }
    }
    return OutputSession(impl_->tokenizer, std::move(policy), output,
                         prompt.data_->starts_in_reasoning, thinking,
                         impl_->thinking_control_tokens, std::move(tool_contract),
                         std::move(matcher), prompt.data_->continuation_content, combined);
}

void Frontend::warm_tool_grammar() const {
    if (impl_->architecture == Architecture::Glimmer ||
        impl_->architecture == Architecture::NemoChonk) {
        return;
    }
    const std::vector<std::string> tools{
        R"({"type":"function","function":{"name":"warm","parameters":{"type":"object","properties":{}}}})"};
    ToolChoice choice;
    choice.constraints = ToolConstraintMode::Basic;
    const auto contract =
        fi::select_tool_call_contract(fi::build_tool_call_output_contract(tools), choice);
    (void)fi::compile_tool_grammar(impl_->grammars(), *contract,
                                   reasoning_close_for(impl_->tokenizer->pipeline()), {});
}

OutputSession Frontend::make_framed_output_session(const PreparedPrompt& prompt, StopPolicy policy,
                                                   const StopPolicy& caller_stop,
                                                   const OutputOptions& output,
                                                   const ThinkingControlOptions& thinking,
                                                   const std::optional<OutputConstraint>& constraint,
                                                   const ToolChoice& tool_choice) const {
    // Basic tool protection is only the server's default for free tool calls. These formats generate such calls
    // freely, and their decoders check them against the declarations. A constraint the client asked for (a required
    // or named tool, parallel_tool_calls false, a strict tool) needs a grammar over the format's control tokens:
    // Muse Glimmer has one (glimmer_grammar.h), Mistral 5 ([THINK]/[/THINK], [TOOL_CALLS]/[ARGS]) does not.
    const bool glimmer = impl_->architecture == Architecture::Glimmer;
    if (constraint && !glimmer) {
        throw RequestError(text::constraint_error_kind(constraint->kind),
                           "Mistral 5 has no constrained output: its reasoning and tool calls are framed by special "
                           "tokens the output grammar cannot express");
    }
    std::shared_ptr<const fi::ToolCallOutputContract> tools;
    if (tool_choice.mode != ToolChoiceMode::None) {
        ToolChoice free_choice   = tool_choice;
        free_choice.constraints  = ToolConstraintMode::Automatic;
        tools = fi::select_tool_call_contract(prompt.data_->tool_call_output, free_choice);
        if (tools && tools->constrained && !glimmer) {
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "Mistral 5 has no constrained tool calls: a required or named tool_choice, "
                               "parallel_tool_calls false and strict tools are not supported");
        }
    }
    if (tools && tools->tools.empty()) tools.reset(); // an empty allowed_tools list: no tool may be called
    std::unique_ptr<text::GrammarSession> matcher;
    if (constraint || (tools && tools->constrained)) {
        const RequestErrorKind kind = tools ? RequestErrorKind::InvalidToolConstraint
                                            : text::constraint_error_kind(constraint->kind);
        require_constrainable(impl_->defaults, caller_stop, output, kind);
        if (tools) {
            if (constraint) require_json_beside_tools(*constraint);
            for (const auto& tool : tools->tools) {
                if (tool.name.size() > output.tool_name_max_length)
                    throw RequestError(kind, "tool name is outside the output contract: " + tool.name);
            }
        }
        try {
            matcher = fi::compile_glimmer_grammar(
                impl_->grammars(), fi::glimmer_reply_start(*impl_->tokenizer, prompt.data_->token_ids),
                tools.get(), constraint, prompt.data_->continuation_content);
        } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
            throw RequestError(kind, error.what());
        }
    }
    if (output.raw) {
        // Raw output is the tokens' text, specials included, in one channel: no decoder, and no reasoning
        // phase for the session's `</think>` tracking to watch.
        return OutputSession(impl_->tokenizer, std::move(policy), output, false, thinking, nullptr, nullptr);
    }
    std::unique_ptr<fi::FramedOutputDecoder> decoder;
    if (glimmer) {
        decoder = std::make_unique<fi::GlimmerOutputDecoder>(impl_->tokenizer, prompt.data_->token_ids, tools,
                                                             output.tool_name_max_length,
                                                             output.preserve_special_tokens);
    } else {
        decoder = std::make_unique<fi::MistralOutputDecoder>(impl_->tokenizer, prompt.data_->token_ids, tools,
                                                             output.tool_name_max_length,
                                                             output.preserve_special_tokens);
    }
    return OutputSession(impl_->tokenizer, std::move(policy), output, prompt.data_->starts_in_reasoning,
                         thinking, nullptr, nullptr, std::move(matcher), prompt.data_->continuation_content,
                         false, std::move(decoder));
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const std::vector<PromptGraft>& Frontend::grafts() const noexcept { return impl_->grafts; }

std::uint32_t Frontend::thinking_control_token_count() const noexcept {
    // Zero when the template has no early-close control; the caller then plans for a bare close.
    if (!impl_->thinking_control_tokens) { return 0U; }
    return static_cast<std::uint32_t>(impl_->thinking_control_tokens->size());
}

} // namespace ninfer::models::qwen3_5
