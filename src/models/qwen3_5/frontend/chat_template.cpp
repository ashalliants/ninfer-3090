#include "models/qwen3_5/frontend/chat_template.h"

#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/prompt_layout.h"
#include "text/json_input.h"
#include "text/unicode.h"

#include <algorithm>
#include <atomic>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

bool instruction(ChatRole role) { return role == ChatRole::System || role == ChatRole::Developer; }

struct ContentSource {
    std::uint32_t tag = 0;
    std::vector<std::size_t> part_ends;
    std::vector<std::uint32_t> part_tags;
    std::vector<std::optional<std::size_t>> part_media;
    std::uint32_t reasoning_tag = 0;
};

void merge_option(Json& context, std::string_view key, const Json& value) {
    const std::string name(key);
    if (context.contains(name) && !context[name].is_null() && context[name] != value) {
        throw std::invalid_argument("conflicting chat template parameter: " + name);
    }
    context[name] = value;
}

// Qwen4's template knows four efforts (xhigh, high, low, off; high is its default). The protocol's
// seven map onto them: none -> off, minimal and low -> low, medium and high -> high, xhigh and max -> xhigh.
void map_four_efforts(Json& context) {
    if (!context.contains("reasoning_effort")) return;
    const std::string effort = context["reasoning_effort"].get<std::string>();
    if (effort == "none") {
        context["reasoning_effort"] = "off";
    } else if (effort == "minimal" || effort == "low") {
        context["reasoning_effort"] = "low";
    } else if (effort == "medium" || effort == "high") {
        context["reasoning_effort"] = "high";
    } else {
        context["reasoning_effort"] = "xhigh";
    }
}

// Muse Glimmer's template knows low, medium, high and xhigh and has no way to turn reasoning off. The protocol's
// none and minimal map to low, max to xhigh; a request that disables thinking without naming an effort gets low
// rather than the template's xhigh default.
void map_glimmer_efforts(Json& context) {
    if (!context.contains("reasoning_effort")) {
        if (context.contains("enable_thinking") && context["enable_thinking"] == false) {
            context["reasoning_effort"] = "low";
        }
        return;
    }
    const std::string effort = context["reasoning_effort"].get<std::string>();
    if (effort == "none" || effort == "minimal") {
        context["reasoning_effort"] = "low";
    } else if (effort == "max") {
        context["reasoning_effort"] = "xhigh";
    }
}

// Mistral 5's template knows low, high and max (high is its default) and has no way to turn reasoning off.
void map_mistral5_efforts(Json& context) {
    if (!context.contains("reasoning_effort")) {
        if (context.contains("enable_thinking") && context["enable_thinking"] == false) {
            context["reasoning_effort"] = "low";
        }
        return;
    }
    const std::string effort = context["reasoning_effort"].get<std::string>();
    if (effort == "none" || effort == "minimal" || effort == "low") {
        context["reasoning_effort"] = "low";
    } else if (effort == "medium" || effort == "high") {
        context["reasoning_effort"] = "high";
    } else {
        context["reasoning_effort"] = "max";
    }
}

using EffortVocabulary = CompiledChatTemplate::EffortVocabulary;

Json template_parameters(const ChatRenderOptions& options, const Json& special_tokens,
                         EffortVocabulary efforts) {
    Json context = options.chat_template_kwargs_json.empty()
                       ? Json::object()
                       : Json::parse(options.chat_template_kwargs_json);
    if (!context.is_object()) throw std::invalid_argument("chat_template_kwargs must be an object");
    for (const auto& item : context.items()) {
        const auto& key = item.key();
        if (key == "messages" || key == "tools" || key == "add_generation_prompt" ||
            key == "continue_final_message" || key == "bos_token" || key == "eos_token" ||
            key == "pad_token" || key == "unk_token" || key == "sep_token" || key == "cls_token" ||
            key == "mask_token" || key == "additional_special_tokens" ||
            special_tokens.contains(key)) {
            throw std::invalid_argument("chat_template_kwargs cannot override " + key);
        }
    }
    for (const char* name :
         {"enable_thinking", "preserve_thinking", "reasoning_effort", "add_vision_id"}) {
        if (context.contains(name) && context[name].is_null()) context.erase(name);
    }
    if (options.enable_thinking) merge_option(context, "enable_thinking", *options.enable_thinking);
    if (options.preserve_thinking)
        merge_option(context, "preserve_thinking", *options.preserve_thinking);
    if (options.reasoning_effort) {
        const auto name = reasoning_effort_name(*options.reasoning_effort);
        if (name.empty()) throw std::invalid_argument("invalid reasoning effort");
        merge_option(context, "reasoning_effort", name);
    }
    if (options.add_vision_id) merge_option(context, "add_vision_id", true);
    for (const char* name : {"enable_thinking", "preserve_thinking", "add_vision_id"}) {
        if (context.contains(name) && !context[name].is_boolean()) {
            throw std::invalid_argument(std::string(name) + " must be a boolean");
        }
    }
    if (context.contains("reasoning_effort")) {
        const auto& effort = context["reasoning_effort"];
        if (!effort.is_string() ||
            (effort != "none" && effort != "minimal" && effort != "low" && effort != "medium" &&
             effort != "high" && effort != "xhigh" && effort != "max")) {
            throw std::invalid_argument("invalid reasoning_effort template parameter");
        }
        const bool thinking = effort != "none";
        if (context.contains("enable_thinking") && context["enable_thinking"] != thinking) {
            throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
        }
        // The protocol's 'none' is an explicit disable. Other efforts retain template defaults.
        if (!thinking) context["enable_thinking"] = false;
        if (efforts == EffortVocabulary::Qwen4) map_four_efforts(context);
    }
    if (efforts == EffortVocabulary::Glimmer) map_glimmer_efforts(context);
    if (efforts == EffortVocabulary::Mistral5) map_mistral5_efforts(context);
    context.update(special_tokens);
    return context;
}

// A call in the history as the object templates iterate. Clients replay whatever a model once wrote,
// so what is wrong and where has to reach them as an invalid request, not a server error.
Json history_arguments(const ToolCall& call) {
    if (call.arguments_json.empty()) return Json::object();
    const auto invalid = [&](const std::string& reason) {
        return std::invalid_argument("the arguments of tool call '" + call.id + "' (" + call.name +
                                     ") in the message history " + reason);
    };
    Json arguments;
    try {
        arguments = Json::parse(call.arguments_json);
    } catch (const Json::parse_error& error) {
        throw invalid("are not valid JSON at byte " + std::to_string(error.byte));
    } catch (const Json::exception& error) {
        throw invalid("cannot be read: " + std::string(error.what()));
    }
    // Some clients send null for a call without arguments.
    if (arguments.is_null()) return Json::object();
    if (!arguments.is_object()) throw invalid("must be a JSON object");
    return arguments;
}

std::optional<std::size_t> containing_message(const PromptLayout& layout, text::ByteSpan region) {
    for (std::size_t i = 0; i < layout.messages.size(); ++i) {
        const auto& message = layout.messages[i];
        if (region.begin >= message.content_begin && region.end <= message.content_end) return i;
    }
    return std::nullopt;
}

// Equal text alone does not prove equal control-token interpretation.
bool same_prefix(const text::TemplateOutput& lhs, const text::TemplateOutput& rhs,
                 std::size_t size) {
    if (lhs.text.size() < size || rhs.text.size() < size ||
        std::string_view(lhs.text).substr(0, size) != std::string_view(rhs.text).substr(0, size))
        return false;
    for (std::size_t i = 0;; ++i) {
        const bool left  = i < lhs.literal_spans.size() && lhs.literal_spans[i].begin < size;
        const bool right = i < rhs.literal_spans.size() && rhs.literal_spans[i].begin < size;
        if (!left || !right) return left == right;
        const auto a = lhs.literal_spans[i];
        const auto b = rhs.literal_spans[i];
        if (a.begin != b.begin || std::min(a.end, size) != std::min(b.end, size)) return false;
    }
}

bool real_user(const ChatMessage& message) {
    if (message.role != ChatRole::User) return false;
    if (message.has_media()) return true;
    std::string content;
    for (const auto& part : message.parts) content += part.text;
    const auto bytes = text::unicode_internal::trim_utf8(
        content, true, true, text::unicode_internal::is_whitespace, "message content");
    const auto body = std::string_view(content).substr(bytes.begin, bytes.end - bytes.begin);
    return !(body.starts_with("<tool_response>") && body.ends_with("</tool_response>"));
}

} // namespace

bool ChatMessage::has_media() const noexcept {
    return std::any_of(parts.begin(), parts.end(),
                       [](const ChatPart& part) { return part.kind != ChatPartKind::Text; });
}

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source, std::string source_name,
                                                   Json special_tokens) {
    EffortVocabulary efforts = EffortVocabulary::Protocol;
    if (source.find("Supported efforts are xhigh, high, low and off") != std::string_view::npos) {
        efforts = EffortVocabulary::Qwen4;
    } else if (source.find("Expected one of: low, medium, high, xhigh.") != std::string_view::npos) {
        efforts = EffortVocabulary::Glimmer;
    } else if (source.find("Expected one of: low, high, max.") != std::string_view::npos) {
        efforts = EffortVocabulary::Mistral5;
    }
    return CompiledChatTemplate(text::JinjaTemplate(std::string(source), std::move(source_name)),
                                std::move(special_tokens), efforts);
}

RenderedChat CompiledChatTemplate::render(const std::vector<ChatMessage>& messages,
                                          ChatRenderOptions options,
                                          const PreparationControl& control) const {
    if (messages.empty()) throw std::invalid_argument("chat requires at least one message");
    check_preparation_control(control, "chat template");
    const bool continuation =
        options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    Json context = template_parameters(options, special_tokens_, efforts_);
    if (continuation) {
        const auto& final = messages.back();
        if (final.role != ChatRole::Assistant || final.has_media() ||
            !final.reasoning_content.empty() || !final.tool_calls.empty() ||
            context.value("enable_thinking", false)) {
            throw std::invalid_argument("assistant continuation requires a final text-only "
                                        "assistant message and disabled thinking");
        }
    }
    // Thinking was asked off, and nothing the template reads says so. An effort of none reaches the template as
    // "none" (the protocol's vocabulary) or "off" (Qwen4's); Glimmer's and Mistral 5's get "low" instead.
    const bool effort_has_off = efforts_ == EffortVocabulary::Protocol || efforts_ == EffortVocabulary::Qwen4;
    const bool thinking_off_unsupported =
        context.contains("enable_thinking") && context["enable_thinking"] == false && !reads_enable_thinking_ &&
        !(effort_has_off && reads_effort_ && context.contains("reasoning_effort"));
    context["continue_final_message"] = continuation;
    context["messages"]               = Json::array();
    context["add_generation_prompt"]  = !continuation && options.add_generation_prompt;
    std::vector<text::TemplateInputRegion> regions;
    std::uint32_t next_tag = 1;
    const auto tag         = [&](std::string pointer) {
        const auto id = next_tag++;
        regions.push_back({std::move(pointer), id});
        return id;
    };
    std::vector<ContentSource> sources(messages.size());
    std::vector<Modality> media;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& message = messages[i];
        if (instruction(message.role) &&
            (message.has_media() || !message.reasoning_content.empty() ||
             !message.tool_calls.empty() || !message.tool_call_id.empty())) {
            throw std::invalid_argument("system and developer messages may contain only text");
        }
        Json value{{"role", role_name(message.role)}};
        const auto pointer = "/messages/" + std::to_string(i);
        auto& origin       = sources[i];
        if (!message.has_media()) {
            std::string content;
            for (const auto& part : message.parts) {
                content += part.text;
                origin.part_ends.push_back(content.size());
            }
            value["content"] = std::move(content);
            origin.tag       = tag(pointer + "/content");
        } else {
            value["content"] = Json::array();
            for (std::size_t j = 0; j < message.parts.size(); ++j) {
                const auto& part = message.parts[j];
                const auto item  = pointer + "/content/" + std::to_string(j);
                if (part.kind == ChatPartKind::Text) {
                    value["content"].push_back({{"type", "text"}, {"text", part.text}});
                    origin.part_tags.push_back(tag(item + "/text"));
                    origin.part_media.push_back(std::nullopt);
                } else {
                    const bool image = part.kind == ChatPartKind::Image;
                    value["content"].push_back({{"type", image ? "image" : "video"}});
                    origin.part_media.push_back(media.size());
                    media.push_back(image ? Modality::Image : Modality::Video);
                    origin.part_tags.push_back(0);
                }
            }
        }
        if (!message.reasoning_content.empty()) {
            value["reasoning_content"] = message.reasoning_content;
            origin.reasoning_tag       = tag(pointer + "/reasoning_content");
        }
        if (!message.tool_calls.empty()) {
            value["tool_calls"] = Json::array();
            for (const auto& call : message.tool_calls) {
                if (text::json_too_deep(call.arguments_json))
                    throw std::invalid_argument("tool call arguments are nested too deeply");
                Json arguments = history_arguments(call);
                value["tool_calls"].push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function",
                      {{"name", call.name}, {"arguments", std::move(arguments)}}}});
            }
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = message.tool_call_id;
        context["messages"].push_back(std::move(value));
    }
    std::vector<std::uint32_t> tool_tags;
    if (!options.tool_jsons.empty()) {
        context["tools"] = Json::array();
        for (std::size_t i = 0; i < options.tool_jsons.size(); ++i) {
            context["tools"].push_back(Json::parse(options.tool_jsons[i]));
            tool_tags.push_back(tag("/tools/" + std::to_string(i)));
        }
    }
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens_.items()) control_variables.push_back(item.key());
    text::TemplateRenderOptions execution{
        .checkpoint        = [&] { check_preparation_control(control, "chat template"); },
        .regions           = regions,
        .control_variables = control_variables};
    // A new assistant turn needs two more renders of the whole conversation besides the prompt:
    // the history alone (where the generation prompt starts) and the history followed by an empty
    // user turn (whether the open turn survives into the next request). Each costs as much as the
    // prompt (about 15 ms for a 300 KiB agentic chat), and neither depends on the prompt's output,
    // so a long conversation renders them on two more threads while this one renders the prompt.
    // They do not call the request's cancellation checkpoint (it may not be callable off this
    // thread); this thread checks it, and stops the probes if it throws. Short chats (below
    // ChatRenderOptions::parallel_probe_bytes, where a render takes a few milliseconds) render
    // them in turn, as before.
    const bool new_turn = !continuation && options.add_generation_prompt;
    std::size_t input_bytes = 0;
    for (const auto& message : messages) {
        input_bytes += message.reasoning_content.size();
        for (const auto& part : message.parts) input_bytes += part.text.size();
    }
    using Probe = std::optional<text::TemplateOutput>;
    std::future<Probe> history_probe;
    std::future<Probe> next_turn_probe;
    // The request's own checkpoint may not be callable off this thread, so the probes poll this
    // flag instead. It is raised when this frame unwinds (cancellation, deadline or any other
    // throw), before the futures' destructors join the probes, so abandoned probes stop early
    // rather than rendering the whole conversation. It is declared after the futures so it
    // is destroyed first; on the normal path both probes were already consumed or are unused.
    const auto abandon = std::make_shared<std::atomic<bool>>(false);
    struct AbandonOnExit {
        std::atomic<bool>& flag;
        ~AbandonOnExit() { flag.store(true, std::memory_order_relaxed); }
    } abandon_on_exit{*abandon};
    // Process-wide cap on probe threads, so a burst of long requests cannot oversubscribe the CPU.
    // When the cap is reached the probe is simply not started and renders serially below.
    static std::atomic<int> probe_threads{0};
    const int probe_cap = static_cast<int>(std::max(2u, std::thread::hardware_concurrency() / 2));
    struct ProbeSlot {
        explicit ProbeSlot(std::atomic<int>& n) : count(&n) {}
        ProbeSlot(ProbeSlot&& o) noexcept : count(std::exchange(o.count, nullptr)) {}
        ~ProbeSlot() {
            if (count) count->fetch_sub(1, std::memory_order_relaxed);
        }
        std::atomic<int>* count;
    };
    const auto try_acquire_probe_slot = [&]() -> std::optional<ProbeSlot> {
        if (probe_threads.fetch_add(1, std::memory_order_relaxed) >= probe_cap) {
            probe_threads.fetch_sub(1, std::memory_order_relaxed);
            return std::nullopt;
        }
        return ProbeSlot{probe_threads};
    };
    const auto launch_probe = [&](Json probe, std::span<const text::TemplateInputRegion> probe_regions,
                                  ProbeSlot slot) {
        auto probe_execution       = execution;
        probe_execution.checkpoint = [abandon] {
            if (abandon->load(std::memory_order_relaxed))
                throw std::runtime_error("chat template probe abandoned");
        };
        probe_execution.regions    = probe_regions;
        return std::async(std::launch::async,
                          [this, probe = std::move(probe), probe_execution, slot = std::move(slot)]() mutable -> Probe {
                              try {
                                  return compiled_.render(probe, probe_execution);
                              } catch (const std::invalid_argument&) { return std::nullopt; }
                          });
    };
    // Waits for a probe on this thread, polling the request's checkpoint so a cancellation or
    // deadline that arrives mid-wait throws here (raising `abandon` as the frame unwinds) instead
    // of blocking until the probe has rendered the whole conversation.
    const auto await_probe = [&](std::future<Probe>& probe) {
        while (probe.wait_for(std::chrono::milliseconds(5)) != std::future_status::ready)
            check_preparation_control(control, "chat template");
        return probe.get();
    };
    if (new_turn && input_bytes >= options.parallel_probe_bytes) {
        Json history                     = context;
        history["add_generation_prompt"] = false;
        Json next_turn                   = history;
        next_turn["messages"].push_back({{"role", "user"}, {"content", ""}});
        try {
            if (auto slot = try_acquire_probe_slot())
                history_probe = launch_probe(std::move(history), regions, std::move(*slot));
            if (auto slot = try_acquire_probe_slot())
                next_turn_probe = launch_probe(std::move(next_turn), {}, std::move(*slot));
        } catch (const std::system_error&) {
            // No thread to start: whichever probe has none renders in turn below.
        }
    }
    // The probes read this frame's regions and control variables; if anything below throws, the
    // futures' destructors (std::async's) still join them before those go.
    auto output = compiled_.render(context, execution);
    auto layout = inspect_prompt_layout(output, media);
    std::string continuation_content;
    if (continuation) {
        const auto content = unique_output_region(output, sources.back().tag);
        if (!content || layout.messages.empty())
            throw std::invalid_argument(
                "chat template does not expose the final assistant content for continuation");
        const auto& final = layout.messages.back();
        if (final.role != ChatRole::Assistant || content->begin < final.content_begin ||
            content->end > final.content_end) {
            throw std::invalid_argument(
                "chat template cannot continue the final assistant content unambiguously");
        }
        continuation_content = output.text.substr(content->begin, content->end - content->begin);
        output.text.resize(content->end);
        std::erase_if(output.regions,
                      [&](const auto& region) { return region.begin > output.text.size(); });
        for (auto& region : output.regions) region.end = std::min(region.end, output.text.size());
        std::erase_if(output.literal_spans,
                      [&](auto span) { return span.begin >= output.text.size(); });
        if (!output.literal_spans.empty())
            output.literal_spans.back().end =
                std::min(output.literal_spans.back().end, output.text.size());
        layout = inspect_prompt_layout(output, media);
    }
    RenderedChat result;
    result.continuation_content         = std::move(continuation_content);
    result.starts_in_reasoning          = layout.starts_in_reasoning;
    result.thinking_off_unsupported     = thinking_off_unsupported;
    result.media_placeholders           = layout.media_placeholders;
    result.rewrite_execution_boundaries = layout.execution_boundaries;
    result.message_boundaries.resize(messages.size() + 1);
    result.cache_boundaries.resize(options.cache_markers.size());

    // Only requested/structural boundaries need proof, independent of history length.
    std::map<std::size_t, std::optional<std::size_t>> prefix_cache;
    auto prefix = [&](std::size_t count) -> std::optional<std::size_t> {
        if (count > messages.size()) return std::nullopt;
        if (const auto it = prefix_cache.find(count); it != prefix_cache.end()) return it->second;
        std::optional<std::size_t> boundary;
        if (count == messages.size() && history_probe.valid()) {
            const Probe rendered = await_probe(history_probe);
            check_preparation_control(control, "chat template");
            if (rendered && same_prefix(output, *rendered, rendered->text.size()))
                boundary = rendered->text.size();
            prefix_cache.emplace(count, boundary);
            result.message_boundaries[count] = boundary;
            return boundary;
        }
        Json probe = context;
        probe["messages"].erase(probe["messages"].begin() + static_cast<std::ptrdiff_t>(count),
                                probe["messages"].end());
        probe["add_generation_prompt"] = false;
        try {
            const auto rendered = compiled_.render(probe, execution);
            if (same_prefix(output, rendered, rendered.text.size()))
                boundary = rendered.text.size();
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument&) { /* This subset has no independent serialization. */
        }
        prefix_cache.emplace(count, boundary);
        result.message_boundaries[count] = boundary;
        return boundary;
    };
    // Associate actual input regions with complete ChatML blocks. Several tool results may
    // share one user block; their individual closing tags provide the intermediate boundaries.
    std::vector<std::optional<std::size_t>> message_blocks(messages.size());
    std::vector<std::optional<text::ByteSpan>> content_regions(messages.size());
    std::vector<std::size_t> block_users(layout.messages.size());
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const auto& origin = sources[i];
        std::optional<text::ByteSpan> extent;
        const auto include = [&](text::ByteSpan bytes) {
            if (!extent)
                extent = bytes;
            else {
                extent->begin = std::min(extent->begin, bytes.begin);
                extent->end   = std::max(extent->end, bytes.end);
            }
        };
        for (const auto& region : output.regions) {
            if (region.tag == origin.tag || region.tag == origin.reasoning_tag ||
                std::find(origin.part_tags.begin(), origin.part_tags.end(), region.tag) !=
                    origin.part_tags.end()) {
                include({region.begin, region.end});
            }
        }
        for (const auto index : origin.part_media) {
            if (index) include(layout.media_placeholders[*index].bytes);
        }
        content_regions[i] = extent;
        if (extent) message_blocks[i] = containing_message(layout, *extent);
        if (message_blocks[i]) ++block_users[*message_blocks[i]];
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (!message_blocks[i]) continue;
        const auto& block = layout.messages[*message_blocks[i]];
        if (block.closed && block_users[*message_blocks[i]] == 1)
            result.message_boundaries[i + 1] = block.end;
        if (messages[i].role == ChatRole::Tool && content_regions[i]) {
            constexpr std::string_view close = "\n</tool_response>";
            const auto pos                   = output.text.find(close, content_regions[i]->end);
            if (pos != std::string::npos && pos + close.size() <= block.content_end) {
                const auto end = pos + close.size();
                const bool sourced =
                    text::overlaps(output.literal_spans, content_regions[i]->end, end);
                if (!sourced)
                    result.message_boundaries[i + 1] =
                        end == block.content_end && block.closed ? block.end : end;
            }
        }
    }
    if (instruction(messages.front().role) && !result.message_boundaries[1]) (void)prefix(1);

    const auto generation_begin = continuation
                                      ? std::optional<std::size_t>(layout.messages.back().begin)
                                  : options.add_generation_prompt ? prefix(messages.size())
                                                                  : std::nullopt;
    if (!options.add_generation_prompt && !continuation)
        result.message_boundaries.back() = output.text.size();
    std::optional<std::size_t> first_tail_assistant;
    if (!continuation) {
        std::optional<std::size_t> query_message;
        for (std::size_t i = messages.size(); i > 0; --i) {
            if (real_user(messages[i - 1])) {
                query_message = i - 1;
                break;
            }
            // Imported history may begin with a tool result after its user turn was removed.
            if (!query_message && messages[i - 1].role == ChatRole::Tool) query_message = i - 1;
        }
        if (query_message && message_blocks[*query_message]) {
            for (std::size_t j = *message_blocks[*query_message] + 1; j < layout.messages.size();
                 ++j) {
                if (layout.messages[j].role == ChatRole::Assistant) {
                    first_tail_assistant = j;
                    break;
                }
            }
        }
    }
    // Select a recovery point from the template's observed serialization. A single ordinary
    // next-turn probe distinguishes retained history from a rewritten open turn, including
    // templates whose defaults or aliases differ from the typed request hint. This only chooses
    // the checkpoint to retain: subsequent requests still require exact token/state identity.
    bool retain_open_turn = context.value("preserve_thinking", false);
    if (first_tail_assistant && layout.messages[*first_tail_assistant].closed &&
        next_turn_probe.valid()) {
        const Probe next_turn = await_probe(next_turn_probe);
        check_preparation_control(control, "chat template");
        const auto history_bytes = generation_begin.value_or(output.text.size());
        retain_open_turn         = next_turn && same_prefix(*next_turn, output, history_bytes);
    } else if (first_tail_assistant && layout.messages[*first_tail_assistant].closed) {
        Json probe = context;
        probe["messages"].push_back({{"role", "user"}, {"content", ""}});
        probe["add_generation_prompt"] = false;
        auto probe_options             = execution;
        probe_options.regions          = {};
        try {
            const auto next_turn     = compiled_.render(probe, probe_options);
            const auto history_bytes = generation_begin.value_or(output.text.size());
            retain_open_turn         = same_prefix(next_turn, output, history_bytes);
        } catch (const RequestError&) { throw; } catch (const std::invalid_argument&) {
            retain_open_turn = false;
        }
    }
    if (generation_begin && *generation_begin > 0) {
        result.rewrite_checkpoint = RewriteCheckpointByteSpec{
            .kind   = continuation || retain_open_turn ? RewriteCheckpointKind::ResponseReplay
                                                       : RewriteCheckpointKind::TurnClosure,
            .offset = *generation_begin,
            .recovery_offset = *generation_begin};
    }
    if (!continuation && !retain_open_turn && first_tail_assistant) {
        const auto begin = layout.messages[*first_tail_assistant].begin;
        if (begin > 0)
            result.rewrite_checkpoint =
                RewriteCheckpointByteSpec{.kind            = RewriteCheckpointKind::TurnClosure,
                                          .offset          = begin,
                                          .recovery_offset = begin};
    }
    const auto part_boundary = [&](std::size_t message,
                                   std::size_t part) -> std::optional<std::size_t> {
        const auto& origin = sources[message];
        if (part < origin.part_ends.size())
            return source_boundary(output, origin.tag, origin.part_ends[part]);
        if (part < origin.part_tags.size()) {
            if (origin.part_tags[part]) {
                if (const auto region = unique_output_region(output, origin.part_tags[part]))
                    return region->end;
            } else if (origin.part_media[part]) {
                return layout.media_placeholders[*origin.part_media[part]].part_end;
            }
        }
        return std::nullopt;
    };
    if (result.rewrite_checkpoint) {
        auto& checkpoint = *result.rewrite_checkpoint;
        for (std::size_t i = 0; i < messages.size(); ++i) {
            const auto& message = messages[i];
            if ((message.role != ChatRole::User && !instruction(message.role)) ||
                message.parts.empty() || !message_blocks[i]) {
                continue;
            }
            const auto block_index = *message_blocks[i];
            const auto& block      = layout.messages[block_index];
            if (!block.closed || block_users[block_index] != 1 || block.end != checkpoint.offset) {
                continue;
            }
            const auto content_end = part_boundary(i, message.parts.size() - 1U);
            if (content_end && *content_end > block.content_begin &&
                *content_end == block.content_end &&
                !text::overlaps(output.literal_spans, *content_end, block.end)) {
                checkpoint.recovery_offset = *content_end;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < options.cache_markers.size(); ++i) {
        const auto& marker = options.cache_markers[i];
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count < result.message_boundaries.size()) {
                auto& boundary = result.message_boundaries[marker.after_message_count];
                if (!boundary) boundary = prefix(marker.after_message_count);
                result.cache_boundaries[i] = boundary;
                const bool automatic =
                    has_shared_candidate_evidence(
                        marker.evidence, SharedCandidateEvidence::DefaultAutomatic |
                                             SharedCandidateEvidence::RequestedAutomatic) &&
                    !has_shared_candidate_evidence(marker.evidence,
                                                   SharedCandidateEvidence::ExplicitBoundary);
                if (!boundary && automatic && marker.after_message_count) {
                    // Some templates have no independently serializable message closing.
                    // An automatic hint can still retain the proven content prefix.
                    const auto message = marker.after_message_count - 1U;
                    if (!messages[message].parts.empty())
                        result.cache_boundaries[i] =
                            part_boundary(message, messages[message].parts.size() - 1U);
                }
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (instruction(messages.front().role))
                result.cache_boundaries[i] =
                    source_boundary(output, sources.front().tag, marker.leading_instruction_bytes);
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_tool_count && marker.after_tool_count <= tool_tags.size()) {
                if (const auto region =
                        unique_output_region(output, tool_tags[marker.after_tool_count - 1]))
                    result.cache_boundaries[i] = region->end;
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count && marker.after_message_count <= sources.size() &&
                marker.after_message_part_count) {
                result.cache_boundaries[i] = part_boundary(marker.after_message_count - 1U,
                                                           marker.after_message_part_count - 1U);
            }
            break;
        }
    }
    result.text          = std::move(output.text);
    result.literal_spans = std::move(output.literal_spans);
    return result;
}

} // namespace ninfer::models::qwen3_5::frontend
