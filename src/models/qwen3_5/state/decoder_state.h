#pragma once

#include "core/layout.h"
#include "core/paged_kv_cache.h"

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
    // Sliding-window ring cache (EngineOptions::kv_sliding_ring): one flag per full-attention
    // layer, true where the layer keeps its KV in a cyclic ring instead of growing through the
    // paged pool. Empty: every layer grows. A ring layer's window is text_sliding_window tokens
    // and one pass can add text_prefill_chunk tokens beside it.
    std::vector<std::uint8_t> text_sliding_layers;
    std::uint32_t text_sliding_window = 0;
    std::uint32_t text_prefill_chunk  = 0;
};

// The sliding-window ring cache (EngineOptions::kv_sliding_ring): a sliding-window attention
// layer keeps its KV in a cyclic ring of pages_per_row pages per table row instead of growing
// through the paged pool. Its planes (key, value[, key scale, value scale] per layer, the paged
// pool's order) hold 'pages' pages each -- pages_per_row per table row -- and its block table is
// constant: entry L of row r is r * pages_per_row + L % pages_per_row, so absolute position p
// lives at page r * pages_per_row + (p / 64) % pages_per_row, slot p % 64. One ring page covers 64
// tokens, so a live pass of at most pages_per_row * 64 tokens (the window and the tokens of a full
// prefill chunk beside it) maps every position it reads without aliasing.
struct PagedKVSlidingRingLayout {
    std::uint32_t pages_per_row = 0;
    std::uint32_t pages         = 0;
    // The model's sliding-window full-attention layer indices, ascending, one plane set each.
    std::vector<std::uint32_t> layers;
    struct Plane {
        std::uint32_t layer = 0; // model layer index
        std::size_t rank    = 0;
        TensorRegion storage;
    };
    // Key, value[, key scale, value scale] of each layer of 'layers', in that order.
    std::vector<Plane> planes;
    // One constant table per rank that holds sliding layers: [logical_pages, table_rows].
    std::vector<KVExecutionTableLayout> tables;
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
    // Present when sliding-window layers keep a cyclic ring; the paged pool then holds only the
    // other layers' planes.
    std::optional<PagedKVSlidingRingLayout> sliding_ring;

    [[nodiscard]] std::size_t payload_bytes() const noexcept {
        std::size_t total = pages.payload_bytes();
        if (sliding_ring) {
            for (const PagedKVSlidingRingLayout::Plane& plane : sliding_ring->planes) {
                total += plane.storage.region.bytes;
            }
        }
        return total;
    }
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
    // The storage one layer's planes hold.
    [[nodiscard]] KvCacheStorage layer_storage(std::uint32_t layer) const;

private:
    friend class PagedKVCacheView;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer,
                                              const KVExecutionRowHandle* row) const;

    [[nodiscard]] const Tensor& ring_table(std::size_t rank) const;

    DeviceKVPagePool pages_;
    KVExecutionTablePool execution_tables_;
    std::uint32_t layers_      = 0;
    std::uint32_t max_context_ = 0;
    std::int32_t kv_heads_     = 0;
    std::int32_t head_dim_     = 0;
    KvCacheStorage storage_    = KvCacheStorage::BFloat16;
    std::vector<KvCacheStorage> layer_storage_;
    // Per layer: its ring layer index (into ring_planes_, -1 when paged), its paged layer index
    // (into the pool's planes, -1 when a ring layer), and its KV rank.
    std::vector<std::int32_t> ring_slot_;
    std::vector<std::int32_t> paged_slot_;
    std::vector<std::size_t> layer_rank_;
    // The ring planes, per ring layer in layer order: key, value[, key scale, value scale].
    std::vector<Tensor> ring_planes_;
    // The constant ring tables with the rank whose backing holds each.
    std::vector<std::pair<std::size_t, Tensor>> ring_tables_;
    std::uint32_t ring_pages_per_row_ = 0;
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
