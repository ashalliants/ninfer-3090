#pragma once

// What the context store's background writer may hold in RAM, as one rule asked twice: before the
// Engine worker copies an image out of the cache, and again when the copy is queued. The two must
// agree. An image that is let through the first and refused by the second has cost the worker a
// multi-GiB copy, with every lane waiting, for nothing, and is offered again (v0.26.0 and v0.27.0:
// the first asked about an image's size, the second about its buffer's capacity, which a growing
// vector rounds up to as much as twice the size).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::runtime {

enum class StoreWrite : std::uint8_t { Idle, Eviction, SharedPrefix };

// The writer queues at most this many idle or shared images, so a slow disk never accumulates them.
inline constexpr std::size_t kMaximumPendingStoreWrites = 2;
// Evicted sessions have no later chance (a dropped one is prefilled again, minutes for a deep one
// with every lane waiting), so they queue by bytes instead: this many always, and up to the maximum
// while the machine keeps the reserve free. Four 100K-150K sessions evicted for one request do not
// fit in the first.
inline constexpr std::uint64_t kPendingEvictionBytes        = std::uint64_t{4} << 30U;
inline constexpr std::uint64_t kMaximumPendingEvictionBytes = std::uint64_t{16} << 30U;
inline constexpr std::uint64_t kEvictionMemoryReserve       = std::uint64_t{8} << 30U;

// The memory the writer holds now: buffer capacities, not image sizes.
struct StoreWriterLoad {
    std::size_t queued_images  = 0;
    std::uint64_t queued_bytes = 0;
    std::uint64_t active_bytes = 0; // the image being written
    std::uint64_t spare_bytes  = 0; // the buffer kept for the next export

    [[nodiscard]] std::uint64_t held() const noexcept { return queued_bytes + active_bytes + spare_bytes; }
};

// Whether a buffer of `capacity` bytes may join the queue. `budget` bounds everything the writer
// holds; without one only the queue's own limits apply, and one image may be any size.
[[nodiscard]] inline bool store_writer_takes(const StoreWriterLoad& load, StoreWrite kind, std::uint64_t capacity,
                                             std::optional<std::uint64_t> budget) noexcept {
    const bool full = kind == StoreWrite::Eviction
                          ? load.queued_images != 0 && load.queued_bytes + capacity > kMaximumPendingEvictionBytes
                          : load.queued_images >= kMaximumPendingStoreWrites;
    return !full && (!budget || load.held() + capacity <= *budget);
}

// The same question before an image of `size` bytes is copied out. The export takes the spare
// buffer, so the copy occupies the larger of the two. Between this and store_writer_takes the
// writer can only finish work (the Engine worker is the only producer), so a yes here stays a yes
// provided the export's buffer is exactly that large: exports reserve it before they write.
// `available_memory` (what the host can still give, 0 when unknown) is asked about only here: once
// the copy is made it is already spent.
[[nodiscard]] inline bool store_writer_has_room(StoreWriterLoad load, StoreWrite kind, std::uint64_t size,
                                                std::optional<std::uint64_t> budget,
                                                std::uint64_t available_memory) noexcept {
    const std::uint64_t capacity = std::max(size, load.spare_bytes);
    if (kind == StoreWrite::Eviction && load.queued_images != 0 &&
        load.queued_bytes + capacity > kPendingEvictionBytes &&
        available_memory < kEvictionMemoryReserve + (capacity - load.spare_bytes)) {
        return false;
    }
    load.spare_bytes = 0;
    return store_writer_takes(load, kind, capacity, budget);
}

// Whether a session the writer refused as `refused` is, during its back-off, not to be offered as
// `asked`. An idle write's refusal does not hold back an eviction: that has more room in the queue
// and no later chance.
[[nodiscard]] constexpr bool store_refusal_applies(StoreWrite refused, StoreWrite asked) noexcept {
    return asked != StoreWrite::Eviction || refused == StoreWrite::Eviction;
}

} // namespace ninfer::runtime
