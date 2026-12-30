#pragma once

#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "models/qwen3_5/state/sliding_kv_ring.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5 {

struct DecoderStateSpec {
    std::uint32_t full_attention_layers     = 0;
    std::uint32_t mtp_layers                = 0;
    std::uint32_t capacity                  = 0;
    std::int32_t kv_heads                   = 0;
    std::int32_t attention_head_dim         = 0;
    KvCacheStorage kv_storage                = KvCacheStorage::BFloat16;
    // A per-layer text cache (EngineOptions::kv_layers): one INT8-family storage per full-attention
    // layer, which the text cache stores instead of kv_storage (itself INT8-family; the MTP cache
    // keeps it). Empty: every layer stores kv_storage.
    std::vector<KvCacheStorage> text_layer_storage;
    bool enable_mtp                         = false;
    std::int32_t kv_table_rows              = 1;
    std::uint32_t text_physical_page_groups = 0;
    std::uint32_t mtp_physical_page_groups  = 0;
    // The rank holding each full-attention layer's KV planes; empty puts every layer on rank 0. The
    // MTP cache always lives on rank 0.
    std::vector<std::size_t> text_layer_rank;
    // Per full-attention layer, whether its text KV lives in the StateImage's sliding KV ring, so the text
    // cache keeps no planes for it. Empty: every layer is paged. One rank only.
    std::vector<bool> text_ring_layers;
};

struct PagedKVCacheLayout {
    DeviceKVPagePoolLayout pages;
    // One copy of the block tables per rank that runs attention layers of this cache.
    std::vector<KVExecutionTableLayout> execution_tables;
    std::uint32_t layers      = 0;
    std::uint32_t max_context = 0;
    std::int32_t kv_heads     = 0;
    std::int32_t head_dim     = 0;
    KvCacheStorage storage    = KvCacheStorage::BFloat16;
    // Per-layer storages of a mixed cache (DecoderStateSpec::text_layer_storage); empty: `storage`.
    std::vector<KvCacheStorage> layer_storage;
    // DecoderStateSpec::text_ring_layers; `layers` counts these too.
    std::vector<bool> ring_layers;

    [[nodiscard]] std::size_t payload_bytes() const noexcept { return pages.payload_bytes(); }
};

class PagedKVCache;

class PagedKVCacheView {
public:
    PagedKVCacheView() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return cache_ != nullptr; }

    [[nodiscard]] std::uint32_t max_context() const noexcept;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer) const;

private:
    friend class PagedKVCache;
    PagedKVCacheView(const PagedKVCache& cache, KVExecutionRowHandle row) noexcept;

    const PagedKVCache* cache_ = nullptr;
    // The row, not a tensor: each layer reads the copy of its row held by the layer's own rank.
    KVExecutionRowHandle row_;
};

class PagedKVCache {
public:
    // `backings[r]` is rank r's persistent device memory.
    PagedKVCache(std::span<const DeviceSpan> backings, const PagedKVCacheLayout& layout);
    // Every plane and table on rank 0.
    PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout);

    PagedKVCache(const PagedKVCache&)            = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;
    PagedKVCache(PagedKVCache&&)                 = delete;
    PagedKVCache& operator=(PagedKVCache&&)      = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }

    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

    [[nodiscard]] DeviceKVPagePool& page_pool() noexcept { return pages_; }

    [[nodiscard]] const DeviceKVPagePool& page_pool() const noexcept { return pages_; }

    [[nodiscard]] KVExecutionTablePool& execution_tables() noexcept { return execution_tables_; }

    [[nodiscard]] const KVExecutionTablePool& execution_tables() const noexcept {
        return execution_tables_;
    }

    [[nodiscard]] PagedKVCacheView execution_view(const KVExecutionRowLease& row) const;

    [[nodiscard]] PagedKVBatchLayerView batch_layer_view(std::uint32_t layer) const;
    // The rank holding this layer's KV planes, which is also the rank whose block table it reads.
    [[nodiscard]] std::size_t layer_rank(std::uint32_t layer) const;
    // Layers held in a sliding KV ring instead of this cache's pages. batch_layer_view answers for them from
    // the attached ring, whose block-table rows are StateImage slots, not this cache's table rows.
    void attach_ring(const SlidingKVRing& ring);
    [[nodiscard]] bool ring_layer(std::uint32_t layer) const;
    [[nodiscard]] const SlidingKVRing& ring() const;
    // The planes of one layer in the page pool; empty for a ring layer.
    struct PlaneRange {
        std::size_t begin = 0;
        std::size_t end   = 0;
    };
    [[nodiscard]] PlaneRange layer_planes(std::uint32_t layer) const;
    // The storage one layer's planes hold.
    [[nodiscard]] KvCacheStorage layer_storage(std::uint32_t layer) const;

private:
    friend class PagedKVCacheView;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer,
                                              const KVExecutionRowHandle* row) const;

    DeviceKVPagePool pages_;
    KVExecutionTablePool execution_tables_;
    std::uint32_t layers_      = 0;
    std::uint32_t max_context_ = 0;
    std::int32_t kv_heads_     = 0;
    std::int32_t head_dim_     = 0;
    KvCacheStorage storage_    = KvCacheStorage::BFloat16;
    std::vector<KvCacheStorage> layer_storage_;
    std::vector<bool> ring_layers_;
    // Each layer's index among the paged layers, or among the ring's.
    std::vector<std::uint32_t> layer_index_;
    const SlidingKVRing* ring_ = nullptr;
};


struct DecoderStateLayout {
    PagedKVCacheLayout text_kv;
    std::optional<PagedKVCacheLayout> mtp_kv;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
};

[[nodiscard]] DecoderStateLayout plan_decoder_state(LayoutBuilder& builder,
                                                    const DecoderStateSpec& spec);
// One layout builder per rank: each layer's planes and each rank's block-table copy are laid out in
// that rank's own backing.
[[nodiscard]] DecoderStateLayout plan_decoder_state(std::span<LayoutBuilder* const> builders,
                                                    const DecoderStateSpec& spec);

struct DecoderState {
    PagedKVCache text_kv;
    std::optional<PagedKVCache> mtp_kv;

    DecoderState(std::span<const DeviceSpan> backings, const DecoderStateLayout& layout);
    DecoderState(DeviceSpan backing, const DecoderStateLayout& layout);

    [[nodiscard]] PagedKVCache* mtp_cache() noexcept;
    [[nodiscard]] const PagedKVCache* mtp_cache() const noexcept;
};

} // namespace ninfer::models::qwen3_5
