#include "models/qwen3_5/frontend/prompt_layout.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::models::qwen3_5::frontend {
namespace {

constexpr std::string_view kStart       = "<|im_start|>";
constexpr std::string_view kEnd         = "<|im_end|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";
// DeepSeek-V4 templates open the model's turn with the assistant marker and, in thinking mode, `<think>`
// (no ChatML markers anywhere), so the opener is the last bytes of the prompt.
constexpr std::string_view kDeepseekAssistant = "<｜Assistant｜><think>";
// Muse Glimmer 1.5's message markers (`<|eom|>` and `<|eot|>` have the same length).
constexpr std::string_view kGlimmerStart      = "<|start|>";
constexpr std::string_view kGlimmerMessage    = "<|message|>";
constexpr std::string_view kGlimmerEndMessage = "<|eom|>";
constexpr std::string_view kGlimmerEndTurn    = "<|eot|>";
static_assert(kGlimmerEndMessage.size() == kGlimmerEndTurn.size());

bool template_bytes(const text::TemplateOutput& output, std::size_t begin, std::size_t end) {
    return !text::overlaps(output.literal_spans, begin, end);
}

std::size_t find_marker(const text::TemplateOutput& output, std::string_view marker,
                        std::size_t begin) {
    for (auto pos = output.text.find(marker, begin); pos != std::string::npos;
         pos      = output.text.find(marker, pos + marker.size())) {
        if (template_bytes(output, pos, pos + marker.size())) return pos;
    }
    return std::string::npos;
}

std::optional<ChatRole> parse_role(std::string_view role) {
    if (role == "assistant") return ChatRole::Assistant;
    if (role == "user") return ChatRole::User;
    if (role == "system") return ChatRole::System;
    if (role == "developer") return ChatRole::Developer;
    if (role == "tool") return ChatRole::Tool;
    return std::nullopt;
}

// Muse Glimmer 1.5 (glimmer_output.h): `<|start|>ROLE[ HEADER]<|message|>BODY` closed by `<|eom|>` or
// `<|eot|>`; an assistant turn is several such messages. The generation prompt is a bare
// `<|start|>assistant`: the model writes its header, and its first message is usually its reasoning, so the
// reply starts in reasoning. A continued message (its body open at the end) starts in reasoning only when it is
// addressed to self.
void inspect_glimmer_messages(const text::TemplateOutput& output, PromptLayout& result) {
    const std::string_view source = output.text;
    for (auto pos = find_marker(output, kGlimmerStart, 0); pos != std::string::npos;) {
        const auto header_begin = pos + kGlimmerStart.size();
        const auto next         = find_marker(output, kGlimmerStart, header_begin);
        const auto limit        = next == std::string::npos ? source.size() : next;
        const auto message      = find_marker(output, kGlimmerMessage, header_begin);
        const auto header_end   = message == std::string::npos || message > limit ? limit : message;
        const auto header       = source.substr(header_begin, header_end - header_begin);
        const auto role         = parse_role(header.substr(0, std::min(header.find(' '), header.size())));
        if (!role) {
            pos = next;
            continue;
        }
        if (header_end == limit) {
            // An open header: only the generation prompt ends this way.
            if (next == std::string::npos && *role == ChatRole::Assistant) result.starts_in_reasoning = true;
            pos = next;
            continue;
        }
        const auto content_begin = header_end + kGlimmerMessage.size();
        auto close               = find_marker(output, kGlimmerEndMessage, content_begin);
        const auto end_turn      = find_marker(output, kGlimmerEndTurn, content_begin);
        if (end_turn != std::string::npos && (close == std::string::npos || end_turn < close)) close = end_turn;
        const bool closed      = close != std::string::npos && close < limit;
        const auto content_end = closed ? close : limit;
        const auto end         = closed ? close + kGlimmerEndTurn.size() : content_end;
        result.messages.push_back({*role, pos, content_begin, content_end, end, closed});
        if (*role == ChatRole::Assistant) {
            result.execution_boundaries.push_back(content_begin);
            if (!closed && next == std::string::npos) {
                result.starts_in_reasoning = header.find(" to=self") != std::string_view::npos;
            }
        }
        pos = next;
    }
}

// Mistral 5 (tools/chat_templates/mistral5.jinja): `[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]`, `[INST]..[/INST]` and
// `[TOOL_RESULTS]..[/TOOL_RESULTS]` blocks, and the assistant's turn between an `[/INST]` or `[/TOOL_RESULTS]`
// and its `</s>`. The generation prompt is the bare end of a user or tool block: the model writes `[THINK]`
// itself, so a new turn does not start in reasoning; a continued turn does only when its `[THINK]` is open.
constexpr std::string_view kMistralSystem      = "[SYSTEM_PROMPT]";
constexpr std::string_view kMistralSystemClose = "[/SYSTEM_PROMPT]";
constexpr std::string_view kMistralUser        = "[INST]";
constexpr std::string_view kMistralUserClose   = "[/INST]";
constexpr std::string_view kMistralTool        = "[TOOL_RESULTS]";
constexpr std::string_view kMistralToolClose   = "[/TOOL_RESULTS]";
constexpr std::string_view kMistralEos         = "</s>";
constexpr std::string_view kMistralThink       = "[THINK]";
constexpr std::string_view kMistralThinkClose  = "[/THINK]";

void inspect_mistral_messages(const text::TemplateOutput& output, PromptLayout& result) {
    const std::string_view source = output.text;
    struct Block {
        std::string_view open;
        std::string_view close;
        ChatRole role;
    };
    constexpr Block kBlocks[] = {{kMistralSystem, kMistralSystemClose, ChatRole::System},
                                 {kMistralUser, kMistralUserClose, ChatRole::User},
                                 {kMistralTool, kMistralToolClose, ChatRole::Tool}};
    const auto next_block = [&](std::size_t from) {
        std::size_t best = std::string::npos;
        const Block* kind = nullptr;
        for (const Block& block : kBlocks) {
            const auto at = find_marker(output, block.open, from);
            if (at < best) {
                best = at;
                kind = &block;
            }
        }
        return std::pair{best, kind};
    };
    // The assistant turn that follows a user or tool block ending at `from`, if any.
    const auto assistant_after = [&](std::size_t from, std::size_t next) {
        const auto limit = next == std::string::npos ? source.size() : next;
        const auto eos   = find_marker(output, kMistralEos, from);
        const bool closed = eos != std::string::npos && eos < limit;
        if (!closed && next != std::string::npos) return; // a tool block straight after: no assistant text
        const auto content_end = closed ? eos : limit;
        const auto end         = closed ? eos + kMistralEos.size() : content_end;
        result.messages.push_back({ChatRole::Assistant, from, from, content_end, end, closed});
        result.execution_boundaries.push_back(from);
        const auto body       = source.substr(from, content_end - from);
        const bool opens      = body.starts_with(kMistralThink) && template_bytes(output, from, from + kMistralThink.size());
        const auto think_end  = opens ? find_marker(output, kMistralThinkClose, from) : std::string::npos;
        const bool think_done = think_end != std::string::npos && think_end < content_end;
        if (think_done) result.execution_boundaries.push_back(think_end + kMistralThinkClose.size());
        if (!closed) result.starts_in_reasoning = opens && !think_done;
    };
    for (auto [pos, kind] = next_block(0); kind != nullptr;) {
        const auto content_begin = pos + kind->open.size();
        const auto close         = find_marker(output, kind->close, content_begin);
        auto [next, next_kind]   = next_block(content_begin);
        const bool closed        = close != std::string::npos && (next == std::string::npos || close < next);
        const auto content_end   = closed ? close : next == std::string::npos ? source.size() : next;
        const auto end           = closed ? close + kind->close.size() : content_end;
        result.messages.push_back({kind->role, pos, content_begin, content_end, end, closed});
        if (closed && kind->role != ChatRole::System) {
            // After a user or tool block, the text up to the next block (or the end) is the assistant's turn.
            if (next_kind == nullptr || next > end) assistant_after(end, next);
        }
        pos  = next;
        kind = next_kind;
    }
}

} // namespace

std::optional<text::ByteSpan> unique_output_region(const text::TemplateOutput& output,
                                                   std::uint32_t tag) {
    std::optional<text::ByteSpan> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag) continue;
        if (result) return std::nullopt;
        result = text::ByteSpan{region.begin, region.end};
    }
    return result;
}

std::optional<std::size_t> source_boundary(const text::TemplateOutput& output, std::uint32_t tag,
                                           std::size_t offset) {
    std::optional<std::size_t> result;
    for (const auto& region : output.regions) {
        if (region.tag != tag || !region.source_offset) continue;
        const auto begin = *region.source_offset;
        if (offset < begin || offset - begin > region.end - region.begin) continue;
        const auto mapped = region.begin + offset - begin;
        if (result && *result != mapped) return std::nullopt;
        result = mapped;
    }
    for (const auto& mapping : output.boundary_mappings) {
        if (mapping.tag != tag || offset < mapping.source_begin || offset > mapping.source_end)
            continue;
        if (result && *result != mapping.offset) return std::nullopt;
        result = mapping.offset;
    }
    return result;
}

PromptLayout inspect_prompt_layout(const text::TemplateOutput& output,
                                   std::span<const Modality> media) {
    PromptLayout result;
    const std::string_view source = output.text;
    for (auto pos = find_marker(output, kStart, 0); pos != std::string::npos;) {
        const auto header_end = source.find('\n', pos + kStart.size());
        if (header_end == std::string::npos) break;
        const auto role = source.substr(pos + kStart.size(), header_end - pos - kStart.size());
        ChatRole parsed;
        if (role == "assistant")
            parsed = ChatRole::Assistant;
        else if (role == "user")
            parsed = ChatRole::User;
        else if (role == "system")
            parsed = ChatRole::System;
        else if (role == "developer")
            parsed = ChatRole::Developer;
        else if (role == "tool")
            parsed = ChatRole::Tool;
        else {
            pos = find_marker(output, kStart, header_end + 1);
            continue;
        }
        const auto next  = find_marker(output, kStart, header_end + 1);
        const auto close = find_marker(output, kEnd, header_end + 1);
        const bool closed =
            close != std::string::npos && (next == std::string::npos || close < next);
        const auto content_end = closed ? close : next == std::string::npos ? source.size() : next;
        auto end               = closed ? close + kEnd.size() : content_end;
        if (closed && end < source.size() && source[end] == '\n') ++end;
        result.messages.push_back({parsed, pos, header_end + 1, content_end, end, closed});
        if (parsed == ChatRole::Assistant) {
            result.execution_boundaries.push_back(header_end + 1);
            constexpr std::string_view open = "<think>\n";
            const auto body = source.substr(header_end + 1, content_end - header_end - 1);
            if (body.starts_with(open) &&
                template_bytes(output, header_end + 1, header_end + 1 + open.size())) {
                result.execution_boundaries.push_back(header_end + 1 + open.size());
                const auto reasoning_close = find_marker(
                    output, kCanonicalReasoningCloseSerialization, header_end + 1 + open.size());
                if (reasoning_close != std::string::npos && reasoning_close < content_end) {
                    result.execution_boundaries.push_back(
                        reasoning_close + kCanonicalReasoningCloseSerialization.size());
                }
            }
            if (!closed && next == std::string::npos) {
                // Only the final assistant prefix controls the initial output channel.
                const auto open_end =
                    body.starts_with("<think>") &&
                            template_bytes(output, header_end + 1, header_end + 1 + 7)
                        ? header_end + 1 + 7
                        : std::string::npos;
                const auto close_think = open_end == std::string::npos
                                             ? std::string::npos
                                             : find_marker(output, "</think>", open_end);
                result.starts_in_reasoning =
                    open_end != std::string::npos && close_think == std::string::npos;
            }
        }
        pos = next;
    }

    if (result.messages.empty() && source.ends_with(kDeepseekAssistant) &&
        template_bytes(output, source.size() - kDeepseekAssistant.size(), source.size())) {
        result.starts_in_reasoning = true;
    }
    if (result.messages.empty()) inspect_glimmer_messages(output, result);
    if (result.messages.empty()) inspect_mistral_messages(output, result);

    // Each media input contributes one complete placeholder in input order: a pad inside the
    // template's own vision wrapper (Qwen), or a bare pad whose wrapper the processor writes with
    // the item's tokens (Muse Glimmer).
    struct Pad {
        std::string_view token;
        Modality modality;
        std::string_view open, close;
    };
    constexpr std::array kPads{
        Pad{"<|image_pad|>", Modality::Image, kVisionStart, kVisionEnd},
        Pad{"<|video_pad|>", Modality::Video, kVisionStart, kVisionEnd},
        Pad{"<|patch|>", Modality::Image, {}, {}},
        Pad{"<|video|>", Modality::Video, {}, {}},
    };
    // A bare pad is only a placeholder in Muse Glimmer's own prompt format.
    const bool bare_pads = find_marker(output, kGlimmerMessage, 0) != std::string::npos;
    for (std::size_t pos = 0; pos < source.size();) {
        std::size_t pad  = std::string::npos;
        const Pad* found = nullptr;
        for (const Pad& candidate : kPads) {
            if (candidate.open.empty() && !bare_pads) continue;
            const auto at = find_marker(output, candidate.token, pos);
            if (at < pad) {
                pad   = at;
                found = &candidate;
            }
        }
        if (found == nullptr) break;
        const auto modality     = found->modality;
        const auto token        = found->token;
        const auto [open, close] = std::pair{found->open, found->close};
        if (pad < open.size() || source.substr(pad - open.size(), open.size()) != open ||
            source.substr(pad + token.size(), close.size()) != close ||
            !template_bytes(output, pad - open.size(), pad + token.size() + close.size())) {
            throw std::invalid_argument(
                "chat template media pad requires a complete Qwen vision wrapper");
        }
        const auto index = result.media_placeholders.size();
        if (index >= media.size() || media[index] != modality) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back(
            {{pad, pad + token.size()}, modality, index, pad + token.size() + close.size()});
        pos = pad + token.size();
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

} // namespace ninfer::models::qwen3_5::frontend
