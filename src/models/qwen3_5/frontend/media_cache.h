#pragma once

#include "models/qwen3_5/frontend/processor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <string_view>

namespace ninfer::models::qwen3_5::frontend {

struct MediaCacheKey {
    std::array<std::uint8_t, 32> digest{};
    Modality modality = Modality::Image;
    // Pixel ceiling the payload was resized under (images only; 0 for video). The same bytes
    // built under a smaller ceiling are a different payload.
    std::uint64_t max_pixels = 0;

    [[nodiscard]] bool operator==(const MediaCacheKey&) const noexcept = default;
};

struct PreparedMedia {
    VisionItem item;
    std::shared_ptr<const qwen3_5::PreparedMediaPayload> payload;
};

struct MediaCacheFlight;
struct MediaPreparationGate;

class MediaPreparationPermit {
public:
    MediaPreparationPermit() noexcept = default;
    ~MediaPreparationPermit();
    MediaPreparationPermit(MediaPreparationPermit&&) noexcept;
    MediaPreparationPermit& operator=(MediaPreparationPermit&&) noexcept;

    MediaPreparationPermit(const MediaPreparationPermit&)            = delete;
    MediaPreparationPermit& operator=(const MediaPreparationPermit&) = delete;

    void reset() noexcept { release(); }

private:
    MediaPreparationPermit(std::shared_ptr<MediaPreparationGate> gate, std::size_t bytes) noexcept;
    void release() noexcept;
    std::shared_ptr<MediaPreparationGate> gate_;
    std::size_t bytes_ = 0;

    friend class MediaPreprocessCache;
};

enum class MediaCacheDisposition : std::uint8_t {
    Hit,
    Producer,
    SingleflightWaiter,
};

struct PendingMedia {
    MediaCacheDisposition disposition = MediaCacheDisposition::Hit;
    PreparedMedia ready;
    std::shared_ptr<MediaCacheFlight> flight;
};

struct MediaCacheRequestStats {
    std::size_t hits               = 0;
    std::size_t misses             = 0;
    std::size_t singleflight_waits = 0;
    std::size_t built_patch_bytes  = 0;
    std::size_t reused_patch_bytes = 0;
    double build_seconds           = 0.0;
};

struct MediaCacheStats {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

class MediaPreprocessCache {
public:
    using Builder = std::function<PreparedMedia()>;

    // `maximum_request_bytes` is one largest media item's payload: the least a preparing request
    // reserves (0: a request reserves the whole live capacity, one at a time).
    MediaPreprocessCache(std::size_t capacity_bytes, std::size_t live_capacity_bytes,
                         std::uint32_t preprocess_threads  = 0,
                         std::size_t maximum_request_bytes = 0);
    ~MediaPreprocessCache();

    MediaPreprocessCache(const MediaPreprocessCache&)            = delete;
    MediaPreprocessCache& operator=(const MediaPreprocessCache&) = delete;

    [[nodiscard]] std::shared_ptr<qwen3_5::PreparedMediaPayload>
    allocate_payload(std::size_t elements, const PreparationControl& control);

    // Waits until `bytes` of prepared patches (at least one largest item's) can be reserved out of
    // the live capacity, and holds them until the permit is released. A request reserves what all
    // of its items' payloads take together, since it holds them all until the Program has them.
    [[nodiscard]] MediaPreparationPermit acquire_request(const PreparationControl& control,
                                                         std::size_t bytes = 0) const;
    [[nodiscard]] std::size_t live_capacity_bytes() const noexcept;

    [[nodiscard]] PendingMedia begin_prepare(const MediaCacheKey& key,
                                             const PreparationControl& control, Builder builder);
    [[nodiscard]] PreparedMedia get_or_prepare(const MediaCacheKey& key,
                                               const PreparationControl& control, Builder builder,
                                               MediaCacheRequestStats& request_stats);
    [[nodiscard]] PreparedMedia await(const PendingMedia& pending,
                                      const PreparationControl& control,
                                      MediaCacheRequestStats& request_stats) const;

    [[nodiscard]] MediaCacheStats stats() const;

    // Width and height of an image already probed, by content digest. Sizing a request needs
    // every image's extent; remembering it means a repeated screenshot is decoded once, not on
    // every turn. Bounded: the memo is dropped whole when it fills. Not single-flight: requests
    // that miss together may each probe, which is harmless and bounded by the request gate.
    [[nodiscard]] std::optional<std::pair<int, int>>
    image_extent(const std::array<std::uint8_t, 32>& digest) const;
    void remember_image_extent(const std::array<std::uint8_t, 32>& digest, int width,
                               int height) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void check_preparation_control(const PreparationControl& control,
                               std::string_view stage = "preparation");

} // namespace ninfer::models::qwen3_5::frontend
