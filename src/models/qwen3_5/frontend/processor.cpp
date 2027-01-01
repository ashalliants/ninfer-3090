#include "models/qwen3_5/frontend/processor.h"

#include "media/decode/decode.h"
#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/media_cache.h"
#include "runtime/contract/request.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {
namespace {

[[noreturn]] void throw_decode_error(const media::decode::Error& error) {
    switch (error.kind()) {
    case media::decode::ErrorKind::BudgetExceeded:
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded, error.what());
    case media::decode::ErrorKind::InvalidInput:
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown media decode error kind");
}

using Clock = std::chrono::steady_clock;

constexpr int kTemporal                           = 2;
constexpr int kMerge                              = 2;
constexpr std::uint64_t kMinimumRawPatchesPerItem = kMerge * kMerge;
constexpr std::string_view kVisionStart           = "<|vision_start|>";
constexpr std::string_view kVisionEnd             = "<|vision_end|>";

struct Size {
    int h = 0;
    int w = 0;
};

struct Prepared {
    VisionItem item;
    std::shared_ptr<qwen3_5::PreparedMediaPayload> payload;
};

static_assert(kRawPatchesPerVisionToken == kMerge * kMerge);

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " overflow");
    }
    return a * b;
}

int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }

// Muse Glimmer's grid: of the grids around the image's own size in tokens (scaled down to
// `max_tokens` when it is larger), the one whose shape is nearest the image's. Two grids can be
// equally near (every square image has two); the reference then takes whichever its hash set yields
// first, this takes the larger.
Size nearest_aspect_resize(int height, int width, int factor, std::uint64_t max_tokens) {
    double rows = static_cast<double>(height) / factor;
    double cols = static_cast<double>(width) / factor;
    if (rows * cols > static_cast<double>(max_tokens)) {
        const double ratio = cols / rows;
        rows               = std::sqrt(static_cast<double>(max_tokens) / ratio);
        cols               = rows * ratio;
    }
    const double target = static_cast<double>(height) / width;
    Size best;
    double best_distance = std::numeric_limits<double>::infinity();
    for (const double h : {std::ceil(rows), std::floor(rows)}) {
        for (const double w : {std::ceil(cols), std::floor(cols)}) {
            if (h < 1.0 || w < 1.0 || h * w > static_cast<double>(max_tokens)) { continue; }
            const double distance = std::abs(h / w - target);
            if (distance < best_distance) {
                best_distance = distance;
                best          = {static_cast<int>(h), static_cast<int>(w)};
            }
        }
    }
    if (best.h == 0) {
        // One side is under a token and the other already at the limit.
        const auto limit = static_cast<int>(max_tokens);
        best             = {std::clamp(round_even(rows), 1, limit), std::clamp(round_even(cols), 1, limit)};
    }
    return {best.h * factor, best.w * factor};
}

Size smart_resize_image(int height, int width, const ProcessorOptions& options) {
    const std::uint64_t min_pixels = options.image_min_pixels;
    const std::uint64_t max_pixels = options.image_max_pixels;
    const int factor              = options.profile.factor();
    if (height > 0 && width > 0 && options.profile.nearest_aspect_grid) {
        return nearest_aspect_resize(height, width, factor,
                                     std::max<std::uint64_t>(
                                         1, max_pixels / (std::uint64_t(factor) * factor)));
    }
    if (height <= 0 || width <= 0 || min_pixels == 0 || max_pixels < min_pixels) {
        throw std::invalid_argument("invalid image resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("image aspect ratio must be at most 200");
    }
    int h                    = round_even(static_cast<double>(height) / factor) * factor;
    int w                    = round_even(static_cast<double>(width) / factor) * factor;
    const std::uint64_t area = checked_mul(std::max(h, 0), std::max(w, 0), "image area");
    if (area > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (area < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * beta / factor)) * factor;
        w = static_cast<int>(std::ceil(width * beta / factor)) * factor;
    }
    return {h, w};
}

Size smart_resize_video(int frames, int height, int width, const ProcessorOptions& options) {
    const std::uint64_t min_pixels = options.video_min_pixels;
    const std::uint64_t max_pixels = options.video_max_pixels;
    const int factor              = options.profile.factor();
    if (frames <= 0 || height < factor || width < factor || min_pixels == 0 ||
        max_pixels < min_pixels) {
        throw std::invalid_argument("invalid video resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("video aspect ratio must be at most 200");
    }
    int h                      = round_even(static_cast<double>(height) / factor) * factor;
    int w                      = round_even(static_cast<double>(width) / factor) * factor;
    const int padded_frames    = ((frames + kTemporal - 1) / kTemporal) * kTemporal;
    const std::uint64_t volume = checked_mul(
        static_cast<std::uint64_t>(padded_frames),
        checked_mul(static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(w), "video area"),
        "video pixels");
    // Both rescales count the padded frames, as the volume test above does: an odd last frame is
    // duplicated into a full temporal group, so its patches are paid for. Counting the raw frames
    // (as the Hugging Face processor does) let an odd-frame video's padded volume pass max_pixels,
    // up to twice it for a single frame, so one item could take twice --vision-max-merged.
    if (volume > max_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(padded_frames) * height * width / max_pixels);
        h = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
        w = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (volume < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(padded_frames) * height * width));
        h                 = static_cast<int>(std::ceil(height * beta / factor)) * factor;
        w                 = static_cast<int>(std::ceil(width * beta / factor)) * factor;
    }
    return {h, w};
}

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

double lanczos3(double x) {
    // Pillow's LANCZOS: sinc(x) sinc(x / 3) over three lobes.
    constexpr double pi = 3.14159265358979323846;
    x                   = std::abs(x);
    if (x >= 3.0) { return 0.0; }
    if (x == 0.0) { return 1.0; }
    const double a = pi * x;
    return 3.0 * std::sin(a) * std::sin(a / 3.0) / (a * a);
}

struct Filter {
    double (*kernel)(double);
    double support;
};

Filter resize_filter(const MediaProfile& profile) {
    return profile.lanczos ? Filter{lanczos3, 3.0} : Filter{cubic, 2.0};
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output, const Filter& filter) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output + 1));
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = filter.support * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = filter.kernel((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("image resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

void resize_image(media::decode::Image& input, Size size, const Filter& filter,
                  const PreparationControl& control) {
    if (input.width == size.w && input.height == size.h) { return; }
    const Coefficients horizontal = coefficients(input.width, size.w, filter);
    const Coefficients vertical   = coefficients(input.height, size.h, filter);
    std::vector<std::uint8_t> temp(static_cast<std::size_t>(input.height) * size.w * 3);
    for (int y = 0; y < input.height; ++y) {
        if (y % 16 == 0) { check_preparation_control(control); }
        for (int x = 0; x < size.w; ++x) {
            const int first        = horizontal.offsets[static_cast<std::size_t>(x)];
            const int last         = horizontal.offsets[static_cast<std::size_t>(x + 1)];
            const int source_begin = horizontal.starts[static_cast<std::size_t>(x)];
            std::array<float, 3> value{};
            const std::uint8_t* source =
                input.rgb.data() + (static_cast<std::size_t>(y) * input.width + source_begin) * 3;
            for (int i = first; i < last; ++i, source += 3) {
                const float weight = horizontal.weights[static_cast<std::size_t>(i)];
                value[0] += weight * source[0];
                value[1] += weight * source[1];
                value[2] += weight * source[2];
            }
            std::uint8_t* destination =
                temp.data() + (static_cast<std::size_t>(y) * size.w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                destination[c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255));
            }
        }
    }

    media::decode::Image out;
    out.width  = size.w;
    out.height = size.h;
    out.rgb.resize(static_cast<std::size_t>(size.h) * size.w * 3);
    for (int y = 0; y < size.h; ++y) {
        if (y % 16 == 0) { check_preparation_control(control); }
        const int first        = vertical.offsets[static_cast<std::size_t>(y)];
        const int last         = vertical.offsets[static_cast<std::size_t>(y + 1)];
        const int source_begin = vertical.starts[static_cast<std::size_t>(y)];
        for (int x = 0; x < size.w; ++x) {
            std::array<float, 3> value{};
            const std::uint8_t* source =
                temp.data() + (static_cast<std::size_t>(source_begin) * size.w + x) * 3;
            for (int i = first; i < last; ++i, source += static_cast<std::size_t>(size.w) * 3) {
                const float weight = vertical.weights[static_cast<std::size_t>(i)];
                value[0] += weight * source[0];
                value[1] += weight * source[1];
                value[2] += weight * source[2];
            }
            std::uint8_t* destination =
                out.rgb.data() + (static_cast<std::size_t>(y) * size.w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                destination[c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255));
            }
        }
    }
    input = std::move(out);
}

std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

const std::array<std::uint16_t, 256>& normalization_lut() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t value = 0; value < out.size(); ++value) {
            out[value] = to_bf16(static_cast<float>(value) / 127.5f - 1.0f);
        }
        return out;
    }();
    return values;
}

void append_patch(const std::vector<const media::decode::Image*>& frames, int grid_y, int grid_x,
                  int patch, std::span<std::uint16_t> out, std::size_t& cursor) {
    if (cursor > out.size() ||
        out.size() - cursor < std::size_t{3} * kTemporal * patch * patch) {
        throw std::logic_error("Vision patch writer exceeded its allocation");
    }
    const auto& lut            = normalization_lut();
    std::uint16_t* destination = out.data() + cursor;
    std::size_t local          = 0;
    for (int channel = 0; channel < 3; ++channel) {
        for (int temporal = 0; temporal < kTemporal; ++temporal) {
            const media::decode::Image& frame = *frames[static_cast<std::size_t>(temporal)];
            for (int y = 0; y < patch; ++y) {
                const std::uint8_t* source =
                    frame.rgb.data() +
                    (static_cast<std::size_t>(grid_y * patch + y) * frame.width +
                     grid_x * patch) *
                        3 +
                    channel;
                for (int x = 0; x < patch; ++x) {
                    destination[local++] = lut[source[static_cast<std::size_t>(x) * 3]];
                }
            }
        }
    }
    cursor += local;
}

void add_budget(PreprocessStats& stats, const VisionItem& item);
void enforce_media_item_resource_limits(const PreprocessStats& stats);
void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options);

// Miss builders run concurrently. Claim their aggregate extent before allocating the retained
// patch payload, so a prompt past its context stops before it decodes more. The live bytes the
// payloads take are the request's reservation (MediaPreprocessCache::acquire_request), made from
// the same extents before any builder started.
class ConcurrentMediaBudget {
public:
    explicit ConcurrentMediaBudget(const ProcessorOptions& options) : options_(options) {}

    void claim(const VisionItem& item) {
        std::lock_guard lock(mutex_);
        add_budget(stats_, item);
        enforce_media_resource_limits(stats_, options_);
    }

private:
    const ProcessorOptions& options_;
    std::mutex mutex_;
    PreprocessStats stats_;
};

Prepared prepare_image(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                       const media::decode::Policy& policy, MediaPreprocessCache& cache,
                       ConcurrentMediaBudget& request_budget, const PreparationControl& control) {
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    const Size size = smart_resize_image(image.height, image.width, options);
    const int patch = options.profile.patch;
    const int gh    = size.h / patch;
    const int gw    = size.w / patch;
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    const std::size_t elements = static_cast<std::size_t>(gh) * gw * options.profile.patch_features();
    out.payload                = cache.allocate_payload(elements, control);
    resize_image(image, size, resize_filter(options.profile), control);
    std::size_t cursor = 0;
    const std::vector<const media::decode::Image*> frames{&image, &image};
    for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
        check_preparation_control(control);
        for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
            for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                    append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                 patch, out.payload->mutable_span(), cursor);
                }
            }
        }
    }
    if (cursor != elements) { throw std::logic_error("Vision patch writer left a short payload"); }
    return out;
}

std::vector<double> video_timestamps(std::span<const int> indices, int temporal_groups,
                                     double fps) {
    std::vector<int> padded(indices.begin(), indices.end());
    if (padded.size() % kTemporal != 0) { padded.push_back(padded.back()); }
    if (temporal_groups < 0 ||
        static_cast<std::size_t>(temporal_groups) > padded.size() / kTemporal) {
        throw std::logic_error("sampled video indices do not cover the temporal grid");
    }
    std::vector<double> timestamps;
    timestamps.reserve(static_cast<std::size_t>(temporal_groups));
    for (int t = 0; t < temporal_groups; ++t) {
        timestamps.push_back(static_cast<double>(padded[2 * t] + padded[2 * t + 1]) / (2.0 * fps));
    }
    return timestamps;
}

Prepared prepare_video(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                       const media::decode::Policy& policy, MediaPreprocessCache& cache,
                       ConcurrentMediaBudget& request_budget, const PreparationControl& control) {
    media::decode::Video video = media::decode::decode_video(
        bytes, policy, options.video_fps, options.video_min_frames, options.video_max_frames);
    const Size size =
        smart_resize_video(static_cast<int>(video.frames.size()), video.height, video.width,
                           options);
    const int patch        = options.profile.patch;
    const bool pad_temporal = video.frames.size() % kTemporal != 0;
    const int gt            = static_cast<int>((video.frames.size() + kTemporal - 1) / kTemporal);
    const int gh            = size.h / patch;
    const int gw            = size.w / patch;
    Prepared out;
    out.item.modality = Modality::Video;
    out.item.grid     = {gt, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    const std::size_t elements = static_cast<std::size_t>(gt) * gh * gw * options.profile.patch_features();
    out.payload                = cache.allocate_payload(elements, control);
    for (media::decode::Image& frame : video.frames) {
        resize_image(frame, size, resize_filter(options.profile), control);
    }
    if (pad_temporal) { video.frames.push_back(video.frames.back()); }
    out.item.timestamps = video_timestamps(video.indices, gt, video.fps);
    std::size_t cursor  = 0;
    for (int t = 0; t < gt; ++t) {
        check_preparation_control(control);
        const std::vector<const media::decode::Image*> frames{
            &video.frames[static_cast<std::size_t>(2 * t)],
            &video.frames[static_cast<std::size_t>(2 * t + 1)]};
        for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
            for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
                for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                    for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                        append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                     patch, out.payload->mutable_span(), cursor);
                    }
                }
            }
        }
    }
    if (cursor != elements) { throw std::logic_error("Vision patch writer left a short payload"); }
    return out;
}

std::vector<ChatPart*> media_parts(std::vector<ChatMessage>& messages) {
    std::vector<ChatPart*> out;
    for (ChatMessage& message : messages) {
        if (message.role == ChatRole::System || message.role == ChatRole::Developer) {
            if (message.has_media()) {
                throw std::invalid_argument(
                    "system and developer messages cannot contain images or videos");
            }
            continue;
        }
        if (message.role != ChatRole::User && message.role != ChatRole::Assistant &&
            message.role != ChatRole::Tool) {
            throw std::invalid_argument("unsupported chat role value");
        }
        for (ChatPart& part : message.parts) {
            if (part.kind != ChatPartKind::Text) { out.push_back(&part); }
        }
    }
    return out;
}

// Even at the smallest grid every item costs a fixed number of patches, so this many items can
// never fit.
void validate_media_item_count(std::span<ChatPart* const> parts, const ProcessorOptions& options) {
    const std::uint64_t maximum_items_from_extents =
        std::min(options.max_raw_patches / kMinimumRawPatchesPerItem, options.max_vision_tokens);
    if (std::cmp_greater(parts.size(), maximum_items_from_extents)) {
        throw ProcessorError(
            ProcessorErrorKind::ContextLengthExceeded,
            runtime::context_length_message(
                std::max<std::uint64_t>(parts.size(), options.max_vision_tokens + 1U),
                options.max_vision_tokens, /*exact=*/false) +
                ": its " + std::to_string(parts.size()) +
                " media items need at least one Vision token each");
    }
}

std::size_t validate_media_inputs(std::span<ChatPart* const> parts,
                                  const ProcessorOptions& options) {
    if (!options.profile.video &&
        std::any_of(parts.begin(), parts.end(),
                    [](const ChatPart* part) { return part->kind == ChatPartKind::Video; })) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                             "this model's video input is not supported: send images instead, for "
                             "example frames taken from the video");
    }
    std::size_t remaining = options.max_encoded_media_bytes;
    for (const ChatPart* part : parts) {
        if (part->media.bytes.size() > remaining) {
            throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                                 "request media bytes exceed processor budget");
        }
        remaining -= part->media.bytes.size();
    }
    return options.max_encoded_media_bytes - remaining;
}

VisionItem image_item_for_extent(int height, int width, const ProcessorOptions& options) {
    const Size size  = smart_resize_image(height, width, options);
    const int patch = options.profile.patch;
    VisionItem item;
    item.modality = Modality::Image;
    item.grid     = {1, size.h / patch, size.w / patch};
    return item;
}

VisionItem inspect_video_item(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                              const media::decode::Policy& policy) {
    const media::decode::VideoInfo video = media::decode::inspect_video(
        bytes, policy, options.video_fps, options.video_min_frames, options.video_max_frames);
    const Size size = smart_resize_video(video.sampled_frames, video.height, video.width,
                                         options);
    const int patch = options.profile.patch;
    const int gt    = (video.sampled_frames + kTemporal - 1) / kTemporal;
    VisionItem item;
    item.modality   = Modality::Video;
    item.grid       = {gt, size.h / patch, size.w / patch};
    item.timestamps = video_timestamps(video.indices, gt, video.fps);
    return item;
}

std::uint64_t item_vision_tokens(const VisionItem& item) {
    return static_cast<std::uint64_t>(item.grid.t) * static_cast<std::uint64_t>(item.grid.h) *
           static_cast<std::uint64_t>(item.grid.w) / (kMerge * kMerge);
}

// Width and height of an image, remembered by content digest so a repeated image is not probed
// again (a header read for common still formats, otherwise a decode). Two requests that miss at
// the same moment may both probe: the result is the same, and the probes run under the
// preparation gate, so the duplicate work stays bounded.
// Each media part's SHA-256, computed once per request: the budget plan's extent probe and the
// preparation cache key both need it, and hashing every screenshot of a long chat twice a turn
// was measurable. Keyed by the part, whose bytes do not change while the request is prepared.
class PartDigests {
public:
    const Sha256Digest& of(const ChatPart& part, const std::function<void()>& checkpoint) {
        const auto found = digests_.find(&part);
        if (found != digests_.end()) { return found->second; }
        return digests_.emplace(&part, sha256(part.media.bytes, checkpoint)).first->second;
    }

private:
    std::unordered_map<const ChatPart*, Sha256Digest> digests_;
};

std::pair<int, int> probe_image_extent(const ChatPart& part, MediaPreprocessCache& cache,
                                       const media::decode::Policy& policy, PartDigests& digests) {
    const auto& digest = digests.of(part, policy.checkpoint ? policy.checkpoint
                                                            : std::function<void()>{});
    if (const auto known = cache.image_extent(digest)) { return *known; }
    const media::decode::ImageInfo info = media::decode::inspect_image(part.media.bytes, policy);
    cache.remember_image_extent(digest, info.width, info.height);
    return {info.width, info.height};
}

// Refuses an image the client asked not to have shrunk (oversized_image: error) when it is larger
// than the native Vision geometry. Its extent comes from the same digest-keyed cache the budget
// plan uses, so a long chat's images are not probed again on every turn.
void enforce_image_resize_policy(const ChatPart& part, const ProcessorOptions& options,
                                 const media::decode::Policy& policy, MediaPreprocessCache& cache,
                                 PartDigests& digests) {
    if (part.kind != ChatPartKind::Image ||
        part.media.image_resize_policy != ImageResizePolicy::RejectOversized) {
        return;
    }
    const auto [width, height] = probe_image_extent(part, cache, policy, digests);
    const int factor          = options.profile.factor();
    const int aligned_h        = round_even(static_cast<double>(height) / factor) * factor;
    const int aligned_w        = round_even(static_cast<double>(width) / factor) * factor;
    const std::uint64_t area =
        checked_mul(std::max(aligned_h, 0), std::max(aligned_w, 0), "image area");
    if (area > options.image_max_pixels) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                             "image exceeds the native Vision geometry and oversized_image is "
                             "set to 'error'");
    }
}

// What a request's media will cost before any of it is decoded: the images' Vision tokens (from
// their extents, remembered across turns) and the prepared-patch bytes the request holds at once.
// Images and videos differ in one way only: a video's grid is known once it is scanned, the
// expensive part of preparing one, so it is not scanned here unless it has to be. Until then its
// tokens are a lower bound (one each: it expands to at least one token) for the context check,
// which must never refuse a prompt that fits, and its bytes an upper bound (the most an item can
// take) for the live reservation, which must cover what is built. The final context check after
// preparation counts every item exactly.
struct MediaDemand {
    std::size_t images          = 0;
    std::size_t videos          = 0;
    std::uint64_t image_tokens  = 0;
    std::uint64_t video_tokens  = 0; // exact when scanned, else a lower bound
    bool videos_scanned         = false;
    std::uint64_t patch_bytes   = 0;

    [[nodiscard]] std::size_t placeholders() const noexcept { return images + videos; }
};

MediaDemand measure_media(std::span<ChatPart* const> parts, const ProcessorOptions& options,
                          const media::decode::Policy& policy, MediaPreprocessCache& cache,
                          PartDigests& digests) {
    // The most any item can take: the per-item enforcement holds every item to 16,384 tokens and
    // the request's aggregate claim to its context, before any payload is allocated.
    const std::uint64_t largest_item_bytes =
        std::min(kMaximumVisionItemRawPatches, options.max_raw_patches) * options.profile.patch_features() *
        sizeof(std::uint16_t);
    MediaDemand demand;
    for (const ChatPart* part : parts) {
        if (part->kind != ChatPartKind::Image) {
            demand.patch_bytes += largest_item_bytes;
            demand.video_tokens += 1;
            ++demand.videos;
            continue;
        }
        const auto [width, height] = probe_image_extent(*part, cache, policy, digests);
        const std::uint64_t tokens = item_vision_tokens(image_item_for_extent(height, width, options));
        demand.image_tokens += tokens;
        demand.patch_bytes += tokens * options.profile.patch_bytes_per_token();
        ++demand.images;
    }
    // When that worst case would not fit the live capacity (a small --media-live-mib beside a small
    // per-item bound), scan the videos for their real grids instead of refusing the request.
    if (demand.videos != 0 && demand.patch_bytes > cache.live_capacity_bytes()) {
        demand.patch_bytes -= demand.videos * largest_item_bytes;
        demand.video_tokens = 0;
        for (const ChatPart* part : parts) {
            if (part->kind == ChatPartKind::Image) { continue; }
            const std::uint64_t tokens =
                item_vision_tokens(inspect_video_item(part->media.bytes, options, policy));
            demand.video_tokens += tokens;
            demand.patch_bytes += tokens * options.profile.patch_bytes_per_token();
        }
        demand.videos_scanned = true;
    }
    return demand;
}

std::string mib_text(std::uint64_t bytes) { return std::to_string((bytes + (1U << 20) - 1) >> 20); }

// Media within the context goes in at full detail: nothing is shrunk or dropped to make a prompt
// fit, because changing an earlier image changes the prompt from that image on and the next turn
// re-prefills everything after it. A prompt whose media and text exceed the context is refused
// like a text prompt that does, and the client compacts the conversation. `text_tokens` counts one
// placeholder token for every image and video, which the item's own expansion replaces; the
// expansion is never shorter than the item's Vision tokens, so this is a lower bound on the
// prepared prompt and refuses only prompts that cannot fit.
void check_media_fits_context(const MediaDemand& demand, std::size_t prompt_context,
                              std::size_t text_tokens) {
    if (prompt_context == std::numeric_limits<std::size_t>::max()) { return; }
    const std::uint64_t placeholders = demand.placeholders();
    const std::uint64_t text = text_tokens > placeholders ? text_tokens - placeholders : 0;
    if (text + demand.image_tokens + demand.video_tokens <= prompt_context) { return; }
    std::string media = std::to_string(demand.images) + " image(s) take " +
                        std::to_string(demand.image_tokens) + " tokens";
    if (demand.videos != 0) {
        media += " and its " + std::to_string(demand.videos) + " video(s) " +
                 (demand.videos_scanned ? "" : "at least ") + std::to_string(demand.video_tokens);
    }
    throw ProcessorError(ProcessorErrorKind::ContextLengthExceeded,
                         runtime::context_length_message(
                             text + demand.image_tokens + demand.video_tokens, prompt_context,
                             /*exact=*/false) +
                             ": its " + media + " beside " + std::to_string(text) +
                             " tokens of text. Images and videos are never shrunk or dropped to "
                             "fit; compact the conversation or send less media");
}

// All of a request's prepared payloads are held at once, so they must fit the live capacity
// (--media-live-mib) together, or the request would wait on itself.
void check_media_fits_live(const MediaDemand& demand, const MediaPreprocessCache& cache) {
    if (demand.patch_bytes <= cache.live_capacity_bytes()) { return; }
    throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                         "the request's media needs " + mib_text(demand.patch_bytes) +
                             " MiB of prepared patches at once, more "
                             "than the server's media live capacity of " +
                             mib_text(cache.live_capacity_bytes()) +
                             " MiB (--media-live-mib): send less media, or raise "
                             "--media-live-mib");
}

void append_repeated(std::string& out, std::string_view value, std::uint64_t count) {
    if (count > (std::numeric_limits<std::size_t>::max() - out.size()) / value.size()) {
        throw std::invalid_argument("vision placeholder expansion is too large");
    }
    for (std::uint64_t i = 0; i < count; ++i) { out += value; }
}

void append_media_token_run(std::string& out, std::string_view pad, std::uint64_t count,
                            Modality modality, std::size_t item_index, std::size_t frame_index,
                            std::vector<MediaTokenRunByteSpec>& runs) {
    const std::size_t begin = out.size();
    append_repeated(out, pad, count);
    runs.push_back(MediaTokenRunByteSpec{
        .bytes       = text::ByteSpan{begin, out.size()},
        .modality    = modality,
        .item_index  = item_index,
        .frame_index = frame_index,
    });
}

void append_placeholder(std::string& out, const VisionItem& item, std::size_t item_index,
                        const MediaProfile& profile,
                        std::vector<MediaTokenRunByteSpec>& runs) {
    const std::uint64_t frame_tokens =
        static_cast<std::uint64_t>(item.grid.h / kMerge) * (item.grid.w / kMerge);
    if (item.modality == Modality::Image) {
        out += profile.image_open;
        append_media_token_run(out, profile.image_pad, frame_tokens, Modality::Image, item_index, 0,
                               runs);
        out += profile.image_close;
        return;
    }
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.t)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
    for (std::size_t frame = 0; frame < item.timestamps.size(); ++frame) {
        std::ostringstream time;
        time << '<' << std::fixed << std::setprecision(1) << item.timestamps[frame] << " seconds>";
        out += time.str();
        out += kVisionStart;
        append_media_token_run(out, profile.video_pad, frame_tokens, Modality::Video, item_index, frame,
                               runs);
        out += kVisionEnd;
    }
}

struct PlaceholderExpansion {
    std::size_t source_begin = 0;
    std::size_t source_end   = 0;
    std::size_t rendered_end = 0;
};

std::size_t map_expanded_boundary(std::size_t boundary, std::size_t source_size,
                                  std::span<const PlaceholderExpansion> expansions,
                                  std::string_view kind) {
    if (boundary > source_size) {
        throw std::logic_error(std::string(kind) + " byte offset exceeds rendered chat");
    }
    const auto first_incomplete =
        std::upper_bound(expansions.begin(), expansions.end(), boundary,
                         [](std::size_t value, const PlaceholderExpansion& expansion) {
                             return value < expansion.source_end;
                         });
    if (first_incomplete != expansions.end() && first_incomplete->source_begin < boundary) {
        throw std::logic_error(std::string(kind) + " intersects a media placeholder");
    }
    if (first_incomplete == expansions.begin()) { return boundary; }
    const PlaceholderExpansion& completed = *std::prev(first_incomplete);
    return completed.rendered_end + boundary - completed.source_end;
}

RenderedChat expand_placeholders(RenderedChat rendered, const std::vector<VisionItem>& items,
                                 const MediaProfile& profile) {
    if (!rendered.media_token_runs.empty()) {
        throw std::logic_error("rendered chat media placeholders were already expanded");
    }
    if (rendered.media_placeholders.size() != items.size()) {
        throw std::invalid_argument("chat media count does not match rendered placeholders");
    }
    std::string source = std::move(rendered.text);
    std::string expanded;
    expanded.reserve(source.size());
    std::vector<PlaceholderExpansion> expansions;
    expansions.reserve(items.size());
    std::size_t source_cursor = 0;
    for (std::size_t index = 0; index < items.size(); ++index) {
        const VisionItem& item                     = items[index];
        const MediaPlaceholderByteSpec placeholder = rendered.media_placeholders[index];
        if (placeholder.item_index != index || placeholder.modality != item.modality) {
            throw std::invalid_argument("chat media order does not match rendered placeholders");
        }
        const std::string_view needle = item.modality == Modality::Image ? profile.image_pad
                                                                          : profile.video_pad;
        if (placeholder.bytes.begin < source_cursor || placeholder.bytes.end > source.size() ||
            placeholder.bytes.end - placeholder.bytes.begin != needle.size() ||
            source.compare(placeholder.bytes.begin, needle.size(), needle) != 0) {
            throw std::logic_error("rendered media placeholder metadata does not match its text");
        }
        expanded.append(source, source_cursor, placeholder.bytes.begin - source_cursor);
        append_placeholder(expanded, item, index, profile, rendered.media_token_runs);
        const std::size_t source_end = placeholder.bytes.end;
        expansions.push_back(PlaceholderExpansion{.source_begin = placeholder.bytes.begin,
                                                  .source_end   = source_end,
                                                  .rendered_end = expanded.size()});
        source_cursor = source_end;
    }
    expanded.append(source, source_cursor, source.size() - source_cursor);

    const auto map_boundary = [&](std::size_t boundary, std::string_view kind) {
        return map_expanded_boundary(boundary, source.size(), expansions, kind);
    };
    for (auto& span : rendered.literal_spans) {
        span.begin = map_boundary(span.begin, "literal span");
        span.end   = map_boundary(span.end, "literal span");
    }
    if (rendered.rewrite_checkpoint) {
        rendered.rewrite_checkpoint->offset =
            map_boundary(rendered.rewrite_checkpoint->offset, "rewrite checkpoint");
        rendered.rewrite_checkpoint->recovery_offset =
            map_boundary(rendered.rewrite_checkpoint->recovery_offset, "input recovery");
    }
    for (std::size_t& boundary : rendered.rewrite_execution_boundaries) {
        boundary = map_boundary(boundary, "rewrite execution boundary");
    }
    for (std::optional<std::size_t>& boundary : rendered.message_boundaries) {
        if (boundary) { *boundary = map_boundary(*boundary, "message boundary"); }
    }
    for (std::optional<std::size_t>& boundary : rendered.cache_boundaries) {
        if (boundary) { *boundary = map_boundary(*boundary, "cache boundary"); }
    }
    rendered.media_placeholders.clear();
    rendered.text = std::move(expanded);
    return rendered;
}

void add_budget(PreprocessStats& stats, const VisionItem& item) {
    const std::uint64_t spatial =
        checked_mul(static_cast<std::uint64_t>(item.grid.h), item.grid.w, "vision spatial grid");
    const std::uint64_t patches =
        checked_mul(static_cast<std::uint64_t>(item.grid.t), spatial, "vision raw patches");
    stats.raw_patches += patches;
    stats.vision_tokens += patches / (kMerge * kMerge);
    stats.attention_pairs += checked_mul(static_cast<std::uint64_t>(item.grid.t),
                                         checked_mul(spatial, spatial, "vision attention pairs"),
                                         "vision attention pairs");
}

void enforce_media_item_resource_limits(const PreprocessStats& stats) {
    if (stats.raw_patches > kMaximumVisionItemRawPatches) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "single media item raw patches exceed Vision execution capacity");
    }
    if (stats.vision_tokens > kMaximumVisionItemTokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "single media item tokens exceed Vision execution capacity");
    }
}

// The aggregate media limits are the context (the Frontend sets them from max_context), so going
// past them is a context overflow, reported like one: context_length_exceeded, not a media budget.
void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options) {
    if (stats.raw_patches > options.max_raw_patches ||
        stats.vision_tokens > options.max_vision_tokens) {
        throw ProcessorError(ProcessorErrorKind::ContextLengthExceeded,
                             runtime::context_length_message(
                                 std::max(stats.vision_tokens, options.max_vision_tokens + 1U),
                                 options.max_vision_tokens, /*exact=*/false) +
                                 ": its media takes " + std::to_string(stats.vision_tokens) +
                                 " Vision tokens. Media is never shrunk or dropped to fit; "
                                 "compact the conversation or send less media");
    }
}

void assign_positions(ProcessedInput& output,
                      std::span<const EncodedChat::MediaTokenRun> media_runs,
                      const MediaProfile& profile) {
    const std::size_t length = output.input_ids.size();
    output.positions.assign(length * 3, 0);
    output.token_types.assign(length, 0);
    auto set = [&](int axis, std::size_t index, std::int32_t value) {
        output.positions[static_cast<std::size_t>(axis) * length + index] = value;
    };
    std::vector<std::size_t> next_frame(output.vision_items.size(), 0);
    std::int32_t current   = 0;
    std::int32_t maximum   = 0;
    std::size_t cursor     = 0;
    const auto assign_text = [&](std::size_t begin, std::size_t end) {
        for (std::size_t index = begin; index < end; ++index) {
            const std::int32_t position = current + static_cast<std::int32_t>(index - begin);
            for (int axis = 0; axis < 3; ++axis) { set(axis, index, position); }
            maximum = std::max(maximum, position);
        }
        current += static_cast<std::int32_t>(end - begin);
    };

    for (const EncodedChat::MediaTokenRun& run : media_runs) {
        if (run.tokens.begin < cursor || run.tokens.begin > length || run.tokens.count == 0 ||
            run.tokens.count > length - run.tokens.begin) {
            throw std::logic_error("encoded media token runs are not ordered disjoint spans");
        }
        assign_text(cursor, run.tokens.begin);
        if (run.item_index >= output.vision_items.size()) {
            throw std::logic_error("encoded media token run references no Vision item");
        }
        VisionItem& item = output.vision_items[run.item_index];
        if (item.modality != run.modality || run.frame_index != next_frame[run.item_index]) {
            throw std::logic_error("encoded media token run identity is inconsistent");
        }
        const std::size_t expected_frames = item.modality == Modality::Image ? 1 : item.grid.t;
        if (run.frame_index >= expected_frames) {
            throw std::logic_error("encoded media token run exceeds its temporal grid");
        }
        ++next_frame[run.item_index];

        const int gh               = item.grid.h / kMerge;
        const int gw               = item.grid.w / kMerge;
        const std::size_t expected = static_cast<std::size_t>(gh) * gw;
        if (run.tokens.count != expected) {
            throw std::invalid_argument("vision placeholder run does not match media grid");
        }
        item.token_spans.push_back(run.tokens);
        const std::size_t end = run.tokens.begin + run.tokens.count;
        std::fill(output.token_types.begin() + static_cast<std::ptrdiff_t>(run.tokens.begin),
                  output.token_types.begin() + static_cast<std::ptrdiff_t>(end),
                  static_cast<std::uint8_t>(run.modality));
        cursor = end;
        if (profile.sequential_positions) {
            assign_text(run.tokens.begin, end);
            continue;
        }
        std::size_t index = run.tokens.begin;
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x, ++index) {
                set(0, index, current);
                set(1, index, current + y);
                set(2, index, current + x);
                maximum = std::max({maximum, current, current + y, current + x});
            }
        }
        current += std::max(gh, gw);
    }
    assign_text(cursor, length);

    for (std::size_t index = 0; index < output.vision_items.size(); ++index) {
        const VisionItem& item     = output.vision_items[index];
        const std::size_t expected = item.modality == Modality::Image ? 1 : item.grid.t;
        if (next_frame[index] != expected || item.token_spans.size() != expected) {
            throw std::invalid_argument("media grid count does not match placeholder runs");
        }
    }
    output.rope_delta = maximum + 1 - static_cast<std::int32_t>(length);
}

int media_token_id(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1) {
        throw std::invalid_argument("Vision placeholder must encode to one tokenizer token: " +
                                    std::string(text));
    }
    return ids.front();
}

} // namespace

MediaProfile MediaProfile::muse_glimmer() {
    MediaProfile out;
    out.patch                = 14;
    out.nearest_aspect_grid  = true;
    out.lanczos              = true;
    out.image_pad            = "<|patch|>";
    out.video_pad            = "<|video|>";
    out.image_open           = "<|image_start|>";
    out.image_close          = "<|image_end|>";
    out.sequential_positions = true;
    out.video                = false;
    return out;
}

std::string PreprocessStats::summary() const {
    std::ostringstream out;
    out << "media=" << media_items << " media_bytes=" << media_bytes
        << " patches=" << raw_patches
        << " vision_tokens=" << vision_tokens << " attention_pairs=" << attention_pairs
        << " prompt_tokens=" << prompt_tokens << " patch_bytes=" << patch_bytes;
    return out.str();
}

std::span<const std::int32_t> ProcessedInput::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != input_ids.size() * 3) {
        throw std::out_of_range("invalid processed position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * input_ids.size(), input_ids.size());
}

EncodedChat encode_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered,
                                 std::size_t maximum_tokens, const MediaProfile& profile) {
    if (!rendered.media_placeholders.empty()) {
        throw std::logic_error("rendered chat contains unexpanded media placeholders");
    }
    EncodedChat encoded;
    std::vector<std::size_t> byte_boundaries;
    byte_boundaries.reserve((rendered.rewrite_checkpoint ? 2U : 0U) +
                            rendered.rewrite_execution_boundaries.size() +
                            rendered.message_boundaries.size() + rendered.cache_boundaries.size() +
                            rendered.media_token_runs.size() * 2U);
    if (rendered.rewrite_checkpoint) {
        byte_boundaries.push_back(rendered.rewrite_checkpoint->offset);
        byte_boundaries.push_back(rendered.rewrite_checkpoint->recovery_offset);
    }
    byte_boundaries.insert(byte_boundaries.end(), rendered.rewrite_execution_boundaries.begin(),
                           rendered.rewrite_execution_boundaries.end());
    for (const std::optional<std::size_t> boundary : rendered.message_boundaries) {
        if (boundary) { byte_boundaries.push_back(*boundary); }
    }
    for (const std::optional<std::size_t> boundary : rendered.cache_boundaries) {
        if (boundary) { byte_boundaries.push_back(*boundary); }
    }
    for (const MediaTokenRunByteSpec& run : rendered.media_token_runs) {
        byte_boundaries.push_back(run.bytes.begin);
        byte_boundaries.push_back(run.bytes.end);
    }

    BoundaryEncodedText tokenized = tokenizer.encode_with_boundaries(
        rendered.text, byte_boundaries, EncodeOptions{.max_tokens = maximum_tokens},
        rendered.literal_spans);
    encoded.input_ids = std::move(tokenized.input_ids);
    if (encoded.input_ids.size() == maximum_tokens) { return encoded; }
    std::size_t boundary_index = 0;
    const auto to_frontier     = [](std::size_t frontier, std::string_view kind) {
        if (frontier > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error(std::string(kind) + " token frontier exceeds uint32");
        }
        return static_cast<std::uint32_t>(frontier);
    };
    if (rendered.rewrite_checkpoint) {
        const TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
        const TokenBoundaryResult& recovery = tokenized.boundaries.at(boundary_index++);
        if (boundary.exact_frontier && *boundary.exact_frontier > 0) {
            const auto frontier = to_frontier(*boundary.exact_frontier, "rewrite checkpoint");
            encoded.rewrite_checkpoint = RewriteCheckpointSpec{
                .kind              = rendered.rewrite_checkpoint->kind,
                .frontier          = frontier,
                .recovery_frontier = recovery.exact_frontier && *recovery.exact_frontier > 0 &&
                                             *recovery.exact_frontier <= frontier
                                         ? to_frontier(*recovery.exact_frontier, "input recovery")
                                         : frontier};
        }
    }
    encoded.rewrite_execution_frontiers.reserve(rendered.rewrite_execution_boundaries.size());
    for (std::size_t remaining = rendered.rewrite_execution_boundaries.size(); remaining != 0;
         --remaining) {
        const TokenBoundaryResult& result = tokenized.boundaries.at(boundary_index++);
        const std::optional<std::uint32_t> frontier =
            result.exact_frontier ? std::optional<std::uint32_t>(to_frontier(
                                        *result.exact_frontier, "rewrite execution boundary"))
                                  : std::nullopt;
        if (frontier && *frontier != 0 &&
            (encoded.rewrite_execution_frontiers.empty() ||
             encoded.rewrite_execution_frontiers.back() != *frontier)) {
            encoded.rewrite_execution_frontiers.push_back(*frontier);
        }
    }
    encoded.message_boundaries.resize(rendered.message_boundaries.size());
    for (std::size_t index = 0; index < rendered.message_boundaries.size(); ++index) {
        if (rendered.message_boundaries[index]) {
            const TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
            if (boundary.exact_frontier) {
                encoded.message_boundaries[index] =
                    to_frontier(*boundary.exact_frontier, "message boundary");
            }
        }
    }
    encoded.cache_boundaries.resize(rendered.cache_boundaries.size());
    for (std::size_t index = 0; index < rendered.cache_boundaries.size(); ++index) {
        if (rendered.cache_boundaries[index]) {
            const TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
            if (boundary.exact_frontier)
                encoded.cache_boundaries[index] =
                    to_frontier(*boundary.exact_frontier, "cache boundary");
        }
    }
    encoded.media_token_runs.reserve(rendered.media_token_runs.size());
    for (const MediaTokenRunByteSpec& run : rendered.media_token_runs) {
        const TokenBoundaryResult& begin = tokenized.boundaries.at(boundary_index++);
        const TokenBoundaryResult& end   = tokenized.boundaries.at(boundary_index++);
        if (!begin.exact_frontier || !end.exact_frontier ||
            *begin.exact_frontier >= *end.exact_frontier) {
            throw std::logic_error("media token run is not an exact nonempty token span");
        }
        const std::size_t token_begin = *begin.exact_frontier;
        const std::size_t token_end   = *end.exact_frontier;
        const int expected_token =
            media_token_id(tokenizer, run.modality == Modality::Image ? profile.image_pad
                                                                      : profile.video_pad);
        if (!std::all_of(encoded.input_ids.begin() + static_cast<std::ptrdiff_t>(token_begin),
                         encoded.input_ids.begin() + static_cast<std::ptrdiff_t>(token_end),
                         [expected_token](int token) { return token == expected_token; })) {
            throw std::logic_error("media token run contains a non-media token");
        }
        encoded.media_token_runs.push_back(EncodedChat::MediaTokenRun{
            .tokens      = TokenSpan{.begin = token_begin, .count = token_end - token_begin},
            .modality    = run.modality,
            .item_index  = run.item_index,
            .frame_index = run.frame_index,
        });
    }
    if (boundary_index != tokenized.boundaries.size()) {
        throw std::logic_error("rendered token boundary result count changed during encoding");
    }
    return encoded;
}

namespace {

// Refuses a prompt past the context, saying how long it is. The caller's own count stopped one
// token past the limit, so this counts on. `complete` is false while media placeholders are
// unexpanded.
[[noreturn]] void throw_prompt_too_long(const Tokenizer& tokenizer, const RenderedChat& rendered,
                                        std::size_t max_context, bool complete) {
    const std::size_t limit = runtime::context_length_count_limit(max_context);
    const std::size_t count =
        tokenizer
            .encode_with_boundaries(rendered.text, {}, EncodeOptions{.max_tokens = limit},
                                    rendered.literal_spans)
            .input_ids.size();
    throw ProcessorError(
        ProcessorErrorKind::ContextLengthExceeded,
        runtime::context_length_message(count, max_context, complete && count < limit));
}

} // namespace

Processor::Processor(const Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
                     ProcessorOptions options, std::shared_ptr<MediaPreprocessCache> media_cache)
    : tokenizer_(tokenizer), chat_template_(chat_template), options_(std::move(options)),
      media_cache_(std::move(media_cache)) {
    if (options_.max_encoded_media_bytes == 0 || options_.max_decoded_pixels == 0 ||
        options_.max_decoded_video_pixels == 0 || options_.max_raw_patches == 0 ||
        options_.max_vision_tokens == 0 || options_.image_min_pixels == 0 ||
        options_.image_max_pixels < options_.image_min_pixels || options_.video_min_pixels == 0 ||
        options_.video_max_pixels < options_.video_min_pixels || !(options_.video_fps > 0.0) ||
        options_.video_min_frames <= 0 || options_.video_max_frames < options_.video_min_frames ||
        options_.max_video_source_frames < options_.video_max_frames ||
        !(options_.max_video_duration_seconds > 0.0)) {
        throw std::invalid_argument("processor budgets must be positive");
    }
    if (!media_cache_) { throw std::invalid_argument("processor media cache must not be null"); }
    (void)media_token_id(tokenizer_, options_.profile.image_pad);
    if (options_.profile.video) { (void)media_token_id(tokenizer_, options_.profile.video_pad); }
    for (const std::string_view wrapper :
         {options_.profile.image_open, options_.profile.image_close}) {
        if (!wrapper.empty()) { (void)media_token_id(tokenizer_, wrapper); }
    }
}

std::size_t Processor::count_tokens(std::vector<ChatMessage> messages,
                                    ChatRenderOptions render_options,
                                    const PreparationControl& control) const {
    check_preparation_control(control);
    std::vector<ChatPart*> parts = media_parts(messages);
    (void)validate_media_inputs(parts, options_);
    const media::decode::Policy policy{
        .max_bytes                  = options_.max_encoded_media_bytes,
        .max_decoded_pixels         = options_.max_decoded_pixels,
        .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
        .max_video_source_frames    = options_.max_video_source_frames,
        .max_video_duration_seconds = options_.max_video_duration_seconds,
        .checkpoint                 = [&control] { check_preparation_control(control); },
    };
    // Probing decodes media, so it runs under the same bounded request gate as preparation.
    MediaPreparationPermit request_permit = media_cache_->acquire_request(control);
    PartDigests digests;
    try {
        for (const ChatPart* part : parts) {
            enforce_image_resize_policy(*part, options_, policy, *media_cache_, digests);
        }
        validate_media_item_count(parts, options_);
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options), control);
    std::vector<VisionItem> items;
    items.reserve(parts.size());
    PreprocessStats stats;
    try {
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const ChatPart* part = parts[i];
            check_preparation_control(control);
            VisionItem item =
                part->kind == ChatPartKind::Image
                    ? [&] {
                          const auto [width, height] = probe_image_extent(*part, *media_cache_, policy, digests);
                          return image_item_for_extent(height, width, options_);
                      }()
                    : inspect_video_item(part->media.bytes, options_, policy);
            PreprocessStats item_stats;
            add_budget(item_stats, item);
            enforce_media_item_resource_limits(item_stats);
            add_budget(stats, item);
            enforce_media_resource_limits(stats, options_);
            items.push_back(std::move(item));
        }
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    rendered                = expand_placeholders(std::move(rendered), items, options_.profile);
    const std::size_t count = encode_rendered_chat(tokenizer_, rendered, std::numeric_limits<std::size_t>::max(),
                             options_.profile)
            .input_ids.size();
    check_preparation_control(control, "tokenization");
    return count;
}

std::uint64_t nominal_item_vision_tokens(const ProcessorOptions& options) {
    const auto factor                    = static_cast<std::uint64_t>(options.profile.factor());
    const std::uint64_t pixels_per_token = factor * factor;
    const std::uint64_t image = (options.image_max_pixels + pixels_per_token - 1) / pixels_per_token;
    const std::uint64_t video = (options.video_max_pixels + pixels_per_token * kTemporal - 1) /
                                (pixels_per_token * kTemporal);
    return std::min({kMaximumVisionItemTokens, options.max_vision_tokens, std::max(image, video)});
}

void bound_merged_tokens(ProcessorOptions& options, std::uint64_t merged_tokens) {
    if (merged_tokens == 0) { return; }
    const auto factor        = static_cast<std::uint64_t>(options.profile.factor());
    const auto factor_pixels = factor * factor;
    if (merged_tokens > std::numeric_limits<std::uint64_t>::max() / (factor_pixels * kTemporal)) {
        return;
    }
    const std::uint64_t image_pixels = merged_tokens * factor_pixels;
    const std::uint64_t video_pixels = image_pixels * static_cast<std::uint64_t>(kTemporal);
    options.image_max_pixels         = std::min(options.image_max_pixels, image_pixels);
    options.video_max_pixels         = std::min(options.video_max_pixels, video_pixels);
    options.image_min_pixels         = std::min(options.image_min_pixels, options.image_max_pixels);
    options.video_min_pixels         = std::min(options.video_min_pixels, options.video_max_pixels);
}

ProcessedInput Processor::process(std::vector<ChatMessage> messages,
                                  ChatRenderOptions render_options,
                                  const PreparationControl& control,
                                  std::size_t maximum_prompt_tokens) const {
    check_preparation_control(control);
    std::vector<ChatPart*> parts  = media_parts(messages);
    const std::size_t media_bytes = validate_media_inputs(parts, options_);
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options), control);
    const std::size_t encode_limit =
        maximum_prompt_tokens == std::numeric_limits<std::size_t>::max()
            ? maximum_prompt_tokens
            : maximum_prompt_tokens + 1U;
    double preliminary_tokenize_seconds = 0.0;
    std::size_t preliminary_tokens      = 0;
    if (maximum_prompt_tokens != std::numeric_limits<std::size_t>::max()) {
        const auto preliminary_started = Clock::now();
        preliminary_tokens =
            tokenizer_
                .encode_with_boundaries(rendered.text, {},
                                        EncodeOptions{.max_tokens = encode_limit},
                                        rendered.literal_spans)
                .input_ids.size();
        preliminary_tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - preliminary_started).count();
        check_preparation_control(control, "tokenization");
        if (preliminary_tokens > maximum_prompt_tokens) {
            throw_prompt_too_long(tokenizer_, rendered, maximum_prompt_tokens, parts.empty());
        }
    }
    // Measure the media before decoding any of it: refuse a prompt past the context, or one whose
    // payloads cannot all be live at once, then reserve those bytes for the whole preparation.
    // Probing decodes image headers, so it runs under the smallest reservation.
    PartDigests digests;
    MediaDemand demand;
    {
        const media::decode::Policy plan_policy{
            .max_bytes                  = options_.max_encoded_media_bytes,
            .max_decoded_pixels         = options_.max_decoded_pixels,
            .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
            .max_video_source_frames    = options_.max_video_source_frames,
            .max_video_duration_seconds = options_.max_video_duration_seconds,
            .checkpoint                 = [&control] { check_preparation_control(control); },
        };
        const MediaPreparationPermit probe_permit = media_cache_->acquire_request(control);
        try {
            for (const ChatPart* part : parts) {
                enforce_image_resize_policy(*part, options_, plan_policy, *media_cache_, digests);
            }
            validate_media_item_count(parts, options_);
            demand = measure_media(parts, options_, plan_policy, *media_cache_, digests);
        } catch (const media::decode::Error& error) { throw_decode_error(error); }
    }
    check_media_fits_context(demand, maximum_prompt_tokens, preliminary_tokens);
    check_media_fits_live(demand, *media_cache_);
    MediaPreparationPermit request_permit =
        media_cache_->acquire_request(control, static_cast<std::size_t>(demand.patch_bytes));
    std::atomic<bool> stop_preparation{false};
    const PreparationControl worker_control{
        .deadline     = control.deadline,
        .cancellation = CancellationView(
            [&stop_preparation] { return stop_preparation.load(std::memory_order_relaxed); }),
    };
    const media::decode::Policy policy{
        .max_bytes                  = options_.max_encoded_media_bytes,
        .max_decoded_pixels         = options_.max_decoded_pixels,
        .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
        .max_video_source_frames    = options_.max_video_source_frames,
        .max_video_duration_seconds = options_.max_video_duration_seconds,
        .checkpoint = [&worker_control] { check_preparation_control(worker_control); },
    };
    ProcessedInput output;
    std::vector<VisionItem> items;
    items.reserve(parts.size());
    PreprocessStats stats;
    stats.media_items          = parts.size();
    stats.media_bytes          = media_bytes;
    stats.tokenize_seconds = preliminary_tokenize_seconds;

    std::vector<PendingMedia> pending_items;
    pending_items.reserve(parts.size());
    ConcurrentMediaBudget request_budget(options_);
    std::exception_ptr preparation_error;
    const auto media_phase_started = Clock::now();
    for (std::size_t part_index = 0; part_index < parts.size(); ++part_index) {
        ChatPart* part = parts[part_index];
        try {
            check_preparation_control(control);
            const Sha256Digest digest =
                digests.of(*part, [&control] { check_preparation_control(control); });
            const ChatPartKind kind = part->kind;
            const MediaCacheKey key{
                .digest     = digest,
                .modality   = kind == ChatPartKind::Image ? Modality::Image : Modality::Video,
                .max_pixels = kind == ChatPartKind::Image ? options_.image_max_pixels : 0,
            };
            PendingMedia pending = media_cache_->begin_prepare(
                key, worker_control,
                [this, part, kind, digest, &policy, &request_budget,
                 &worker_control]() {
                    Prepared built =
                        kind == ChatPartKind::Image
                            ? prepare_image(part->media.bytes, options_, policy, *media_cache_,
                                            request_budget, worker_control)
                            : prepare_video(part->media.bytes, options_, policy, *media_cache_,
                                            request_budget, worker_control);
                    built.item.content_digest = digest;
                    return PreparedMedia{std::move(built.item), std::move(built.payload)};
                });
            pending_items.push_back(std::move(pending));
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            break;
        }
    }
    MediaCacheRequestStats cache_stats;
    std::size_t patch_cursor = 0;
    for (PendingMedia& pending : pending_items) {
        PreparedMedia media;
        try {
            media = media_cache_->await(pending, preparation_error ? PreparationControl{} : control,
                                        cache_stats);
        } catch (...) {
            if (!preparation_error) {
                preparation_error = std::current_exception();
                stop_preparation.store(true, std::memory_order_relaxed);
            }
            MediaCacheRequestStats discarded;
            try {
                (void)media_cache_->await(pending, {}, discarded);
            } catch (...) {}
            continue;
        }
        if (preparation_error) { continue; }
        if (!media.payload || media.payload->patch_elements % options_.profile.patch_features() != 0) {
            preparation_error = std::make_exception_ptr(
                std::logic_error("preprocessed patch buffer is not row aligned"));
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        VisionItem item  = media.item;
        item.patch_begin = patch_cursor;
        item.patch_count = media.payload->patch_elements / options_.profile.patch_features();
        patch_cursor += item.patch_count;
        try {
            PreprocessStats item_stats;
            add_budget(item_stats, item);
            enforce_media_item_resource_limits(item_stats);
            add_budget(stats, item);
            enforce_media_resource_limits(stats, options_);
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        stats.patch_bytes += media.payload->patch_elements * sizeof(std::uint16_t);
        items.push_back(std::move(item));
        output.media_payloads.push_back(std::move(media.payload));
    }
    for (ChatPart* part : parts) { std::vector<std::uint8_t>().swap(part->media.bytes); }
    if (preparation_error) {
        try {
            std::rethrow_exception(preparation_error);
        } catch (const media::decode::Error& error) { throw_decode_error(error); }
    }
    if (patch_cursor != stats.raw_patches || output.media_payloads.size() != items.size()) {
        throw std::logic_error("preprocessed patch count does not match processor budget");
    }
    const double media_preprocess_seconds =
        std::chrono::duration<double>(Clock::now() - media_phase_started).count();
    request_permit.reset();

    check_preparation_control(control);
    rendered                    = expand_placeholders(std::move(rendered), items, options_.profile);
    const auto tokenize_started = Clock::now();
    EncodedChat encoded         = encode_rendered_chat(tokenizer_, rendered, encode_limit, options_.profile);
    stats.tokenize_seconds +=
        std::chrono::duration<double>(Clock::now() - tokenize_started).count();
    check_preparation_control(control, "tokenization");
    if (encoded.input_ids.size() > maximum_prompt_tokens) {
        throw_prompt_too_long(tokenizer_, rendered, maximum_prompt_tokens, /*complete=*/true);
    }
    output.starts_in_reasoning         = rendered.starts_in_reasoning;
    output.thinking_off_unsupported    = rendered.thinking_off_unsupported;
    output.continuation_content        = rendered.continuation_content;
    output.input_ids                   = std::move(encoded.input_ids);
    output.rewrite_checkpoint          = encoded.rewrite_checkpoint;
    output.rewrite_execution_frontiers = std::move(encoded.rewrite_execution_frontiers);
    output.message_boundaries          = std::move(encoded.message_boundaries);
    output.cache_boundaries            = std::move(encoded.cache_boundaries);
    stats.prompt_tokens                = output.input_ids.size();
    enforce_media_resource_limits(stats, options_);

    stats.media_cache_hits              = cache_stats.hits;
    stats.media_cache_misses            = cache_stats.misses;
    stats.media_singleflight_waits      = cache_stats.singleflight_waits;
    stats.built_patch_bytes             = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes            = cache_stats.reused_patch_bytes;
    stats.media_preprocess_seconds      = media_preprocess_seconds;
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    output.vision_items                 = std::move(items);
    assign_positions(output, encoded.media_token_runs, options_.profile);
    check_preparation_control(control);
    output.stats = stats;
    return output;
}

} // namespace ninfer::models::qwen3_5::frontend
