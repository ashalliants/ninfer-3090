#pragma once

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

class MediaPreprocessCache;

enum class ProcessorErrorKind {
    BudgetExceeded,
    ContextLengthExceeded,
    InvalidMedia,
};

class ProcessorError final : public std::runtime_error {
public:
    ProcessorError(ProcessorErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] ProcessorErrorKind kind() const noexcept { return kind_; }

private:
    ProcessorErrorKind kind_;
};

struct VisionGrid {
    int t = 0;
    int h = 0;
    int w = 0;
};

struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct VisionItem {
    Modality modality = Modality::Image;
    VisionGrid grid;
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    std::array<std::uint8_t, 32> content_digest{};
    std::vector<double> timestamps;
    std::vector<TokenSpan> token_spans;
};

struct PreprocessStats {
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::uint64_t attention_pairs        = 0;
    std::size_t prompt_tokens            = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;

    [[nodiscard]] std::string summary() const;
};

// What a model's prompt and pixels look like around the shared media pipeline. The defaults are
// Qwen3.5's; muse_glimmer() is Muse Glimmer 1.5's. The model's processor configuration is checked
// against the profile when the Frontend is built.
struct MediaProfile {
    // Pixels along a patch's side; a Vision token covers 2 x 2 patches.
    int patch = 16;
    // The grid nearest the image's own shape within the token limit, with no lower size limit and
    // no aspect limit, instead of Qwen's rounded, area-scaled one.
    bool nearest_aspect_grid = false;
    // Lanczos resampling instead of bicubic.
    bool lanczos = false;
    std::string_view image_pad = "<|image_pad|>";
    std::string_view video_pad = "<|video_pad|>";
    // Text the processor writes around an image's token run. Qwen's template writes its own.
    std::string_view image_open, image_close;
    // Every token advances the position by one, media tokens included, instead of Qwen's
    // three-axis media positions.
    bool sequential_positions = false;
    bool video                = true;

    [[nodiscard]] static MediaProfile muse_glimmer();

    [[nodiscard]] int factor() const noexcept { return patch * 2; }
    [[nodiscard]] std::size_t patch_features() const noexcept {
        return std::size_t{3} * 2 * static_cast<std::size_t>(patch) *
               static_cast<std::size_t>(patch);
    }
    [[nodiscard]] std::uint64_t patch_bytes_per_token() const noexcept {
        return kRawPatchesPerVisionToken * patch_features() * sizeof(std::uint16_t);
    }
};

struct ProcessorOptions {
    MediaProfile profile;
    std::uint64_t image_min_pixels = 32ULL * 32ULL;
    std::uint64_t image_max_pixels = 1024ULL * 1024ULL;
    std::uint64_t video_min_pixels = 128ULL * 32ULL * 32ULL;
    std::uint64_t video_max_pixels = 4ULL * 1024ULL * 1024ULL;
    // Encoded bytes are aggregate per prompt. Decode limits are per item; the fixed worker pool
    // bounds concurrently decoded media.
    std::size_t max_encoded_media_bytes    = kMaximumPromptMediaBytes;
    std::uint64_t max_decoded_pixels       = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t max_decoded_video_pixels = 128ULL * 1024ULL * 1024ULL;
    int max_video_source_frames            = 100'000;
    double max_video_duration_seconds      = 600.0;
    // A prompt's media is bounded by its context, not by a cap of its own: the Frontend sets these
    // from max_context. The defaults leave a Processor built without one unbounded.
    std::uint64_t max_raw_patches   = std::uint64_t{std::numeric_limits<std::uint32_t>::max()} *
                                    kRawPatchesPerVisionToken;
    std::uint64_t max_vision_tokens = std::numeric_limits<std::uint32_t>::max();
    double video_fps                       = 2.0;
    int video_min_frames                   = 4;
    int video_max_frames                   = 768;
};

// Vision tokens of one media item at the configured pixel ceilings (the artifact's, lowered by
// --vision-max-merged), at most kMaximumVisionItemTokens and the context. What one item normally
// takes: the least the live capacity must hold. Resize rounding can take an unusual item a little
// past it; such an item is measured, and refused only if the request then does not fit.
[[nodiscard]] std::uint64_t nominal_item_vision_tokens(const ProcessorOptions& options);

// Clamps the smart-resize pixel ceilings so one image, or one two-frame video group, never
// exceeds merged_tokens after resizing; oversized media downscales instead of being rejected.
void bound_merged_tokens(ProcessorOptions& options, std::uint64_t merged_tokens);

struct ProcessedInput {
    bool starts_in_reasoning      = false;
    bool thinking_off_unsupported = false;
    std::string continuation_content;
    std::vector<int> input_ids;
    std::vector<std::uint8_t> token_types;
    // Axis-major [3, input_ids.size()] in temporal, height, width order.
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    std::vector<VisionItem> vision_items;
    // One immutable row-major [raw_patches, profile.patch_features()] payload per Vision item.
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> media_payloads;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<std::uint32_t> rewrite_execution_frontiers;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    PreprocessStats stats;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;
};

struct EncodedChat {
    std::vector<int> input_ids;

    struct MediaTokenRun {
        TokenSpan tokens;
        Modality modality       = Modality::Image;
        std::size_t item_index  = 0;
        std::size_t frame_index = 0;
    };

    std::vector<MediaTokenRun> media_token_runs;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<std::uint32_t> rewrite_execution_frontiers;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
};

EncodedChat
encode_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered,
                     std::size_t maximum_tokens = std::numeric_limits<std::size_t>::max(),
                     const MediaProfile& profile = {});

class Processor {
public:
    Processor(const Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
              ProcessorOptions options, std::shared_ptr<MediaPreprocessCache> media_cache);

    [[nodiscard]] std::size_t count_tokens(std::vector<ChatMessage> messages,
                                           ChatRenderOptions render_options  = {},
                                           const PreparationControl& control = {}) const;

    ProcessedInput
    process(std::vector<ChatMessage> messages, ChatRenderOptions render_options = {},
            const PreparationControl& control = {},
            std::size_t maximum_prompt_tokens = std::numeric_limits<std::size_t>::max()) const;

private:
    const Tokenizer& tokenizer_;
    const CompiledChatTemplate& chat_template_;
    ProcessorOptions options_;
    std::shared_ptr<MediaPreprocessCache> media_cache_;
};

} // namespace ninfer::models::qwen3_5::frontend
