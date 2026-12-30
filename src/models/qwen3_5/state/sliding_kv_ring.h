#pragma once

#include "core/arena.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "core/transfer_work.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::qwen3_5 {

/**
 * The target's sliding-window attention layers (Muse Glimmer: 39 of its 52), held as one ring of KV pages per
 * StateImage slot instead of as pages that grow with the context. The idea of ringing these layers is dnllln's
 * (pull request 886); keeping the ring in the StateImage slot is what lets a checkpoint, and so prompt reuse,
 * carry it.
 *
 * Logical page p of slot s is physical page s * pages_per_slot + p % pages_per_slot. The attention Ops see an
 * ordinary paged cache: the planes, and a constant block table with one row per slot.
 */
struct SlidingKVRingSpec {
    std::uint32_t layers   = 0;
    std::uint32_t window   = 0; // keys a query sees, its own included
    std::uint32_t pass     = 0; // the most tokens one forward pass appends
    std::uint32_t capacity = 0; // the context, in tokens
    std::int32_t slots     = 0;
    std::int32_t kv_heads  = 0;
    std::int32_t head_dim  = 0;
    KvCacheStorage storage = KvCacheStorage::BFloat16;

    // Pages `tokens` consecutive positions can touch, wherever the first one falls in its page.
    [[nodiscard]] static std::uint32_t pages_spanned(std::uint32_t tokens) noexcept;
    // A pass reads window - 1 earlier tokens and writes its own, so nothing it needs is overwritten.
    [[nodiscard]] std::uint32_t pages_per_slot() const noexcept;
    // The pages a checkpoint must keep: the window - 1 tokens before its frontier.
    [[nodiscard]] std::uint32_t live_pages() const noexcept;
    [[nodiscard]] std::uint32_t logical_pages() const noexcept;

    friend bool operator==(const SlidingKVRingSpec&, const SlidingKVRingSpec&) noexcept = default;
};

// One slot's Host copy: its frontier, then the live pages of every layer, plane by plane, in logical order.
struct SlidingKVRingHostLayout {
    std::vector<std::size_t> plane_page_bytes;
    std::vector<std::size_t> plane_offset;
    std::size_t bytes = 0;
};

struct SlidingKVRingLayout {
    SlidingKVRingSpec spec;
    std::vector<TensorRegion> planes; // K, V and, for a scaled storage, their scales: every layer's pages
    TensorRegion block_tables;        // [logical pages, slots]
    TensorRegion slot_indices;        // [slots]: 0, 1, ...

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
};

[[nodiscard]] SlidingKVRingHostLayout plan_sliding_kv_ring_host(const SlidingKVRingSpec& spec);
[[nodiscard]] SlidingKVRingLayout plan_sliding_kv_ring(LayoutBuilder& builder,
                                                       const SlidingKVRingSpec& spec);
// The work of one slot's Host copy, and of a copy between slots.
[[nodiscard]] TransferWork sliding_kv_ring_host_work(const SlidingKVRingSpec& spec);
[[nodiscard]] TransferWork sliding_kv_ring_slot_work(const SlidingKVRingSpec& spec);

class SlidingKVRing {
public:
    // Uploads the constant tables, so the device must be current.
    SlidingKVRing(DeviceSpan backing, const SlidingKVRingLayout& layout);

    [[nodiscard]] const SlidingKVRingSpec& spec() const noexcept { return spec_; }

    // `layer` counts the sliding layers alone. The table rows are StateImage slots.
    [[nodiscard]] PagedKVBatchLayerView batch_layer_view(std::uint32_t layer) const;
    // The one-element I32 table-row selector of `slot`.
    [[nodiscard]] Tensor slot_index(std::int32_t slot) const;

    // The tokens before `frontier` are what a Host copy of the slot keeps.
    void set_frontier(std::int32_t slot, std::uint32_t frontier);

    void zero_slot(std::int32_t slot, cudaStream_t stream);
    void copy_slot(std::int32_t source, std::int32_t destination, cudaStream_t stream);
    // `host` is pinned memory of plan_sliding_kv_ring_host(spec()).bytes. The frontier is written, and read,
    // by the calling thread; the pages move on the stream.
    void copy_to_host(std::int32_t slot, std::byte* host, cudaStream_t stream) const;
    void copy_from_host(const std::byte* host, std::int32_t slot, cudaStream_t stream);

private:
    // A run of pages contiguous both in the ring and in the Host copy.
    struct Run {
        std::uint32_t ring_page = 0;
        std::uint32_t host_page = 0;
        std::uint32_t pages     = 0;
    };
    [[nodiscard]] std::vector<Run> live_runs(std::uint32_t frontier) const;
    void check_slot(std::int32_t slot) const;
    [[nodiscard]] std::byte* page(std::size_t plane, std::int32_t slot, std::uint32_t page) const;
    [[nodiscard]] std::size_t layer_pitch(std::size_t plane) const;

    SlidingKVRingSpec spec_;
    SlidingKVRingHostLayout host_;
    std::vector<Tensor> planes_;
    Tensor block_tables_;
    Tensor slot_indices_;
    std::vector<std::int64_t> frontiers_; // -1: not a checkpoint's slot
};

} // namespace ninfer::models::qwen3_5
