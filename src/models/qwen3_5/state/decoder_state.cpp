#include "models/qwen3_5/state/decoder_state.h"
#include "ninfer/kv_format.h"

#include "core/paged_kv_storage.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5 {
namespace {

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

PagedKVCacheLayout plan_cache(std::span<LayoutBuilder* const> builders,
                              std::span<const std::size_t> layer_rank, std::uint32_t layers,
                              std::uint32_t capacity, std::int32_t kv_heads, std::int32_t head_dim,
                              KvCacheStorage storage, std::span<const KvCacheStorage> layer_storage,
                              std::int32_t table_rows, std::uint32_t physical_page_groups,
                              std::span<const std::uint8_t> sliding_layers = {},
                              std::uint32_t sliding_window = 0, std::uint32_t prefill_chunk = 0) {
    if (layers == 0 ||
        layers > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        kv_heads <= 0 || head_dim <= 0 || table_rows <= 0) {
        throw std::invalid_argument("Paged KV cache geometry is invalid");
    }
    // The planes of each layer's storage at this head width (core/paged_kv_storage.h): BF16 at any width (Glimmer's
    // D128), the quantized families at D256 only, which the resolver refuses by name.
    const auto layout_of = [&](KvCacheStorage layer) {
        try {
            return paged_kv_storage_layout(layer, head_dim);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("Paged KV cache dtype or quantization is invalid at head dimension " +
                                        std::to_string(head_dim));
        }
    };
    const bool scaled = layout_of(storage).has_scales();
    if (!layer_storage.empty()) {
        // Mixing is for formats that share one plane set (four scaled planes) and kernel family.
        if (layer_storage.size() != layers) {
            throw std::invalid_argument("a per-layer KV spec names " + std::to_string(layer_storage.size()) +
                                        " layers; this model has " + std::to_string(layers) +
                                        " full-attention layers");
        }
        for (const KvCacheStorage layer : layer_storage) {
            if (!is_int8_family_kv_format(layer) || !is_int8_family_kv_format(storage)) {
                throw std::invalid_argument("a per-layer KV cache mixes only " + kv_format_names(", ", true));
            }
        }
    }
    const auto storage_of = [&](std::uint32_t layer) {
        return layer_storage.empty() ? storage : layer_storage[layer];
    };

    const std::uint32_t logical_pages = page_count(capacity);
    if (physical_page_groups < logical_pages) {
        throw std::invalid_argument("Paged KV physical pages are below logical capacity");
    }

    if (!layer_rank.empty() && layer_rank.size() != layers) {
        throw std::invalid_argument("Paged KV layer rank map does not cover every layer");
    }
    const auto rank_of = [&](std::uint32_t layer) {
        return layer_rank.empty() ? std::size_t{0} : layer_rank[layer];
    };
    const bool ring = !sliding_layers.empty();
    if (ring) {
        if (sliding_layers.size() != layers) {
            throw std::invalid_argument("a sliding-window KV ring names " +
                                        std::to_string(sliding_layers.size()) +
                                        " layers; this model has " + std::to_string(layers) +
                                        " full-attention layers");
        }
        if (sliding_window <= 1 || prefill_chunk == 0) {
            throw std::invalid_argument("a sliding-window KV ring needs a window and a prefill chunk");
        }
    }
    const auto sliding = [&](std::uint32_t layer) {
        return ring && sliding_layers[layer] != 0;
    };

    KVPageGeometry geometry;
    std::vector<std::size_t> plane_rank;
    const std::size_t planes_per_layer = scaled ? 4ULL : 2ULL;
    geometry.planes.reserve(static_cast<std::size_t>(layers) * planes_per_layer);
    plane_rank.reserve(static_cast<std::size_t>(layers) * planes_per_layer);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        const PagedKVStorageLayout planes = layout_of(storage_of(layer));
        if (planes.has_scales() != scaled) {
            throw std::invalid_argument("a per-layer KV spec mixes scaled and unscaled storage");
        }
        if (sliding(layer)) { continue; }
        geometry.planes.push_back({planes.key.data_dtype, planes.key.data_leading_extent, kv_heads, 256});
        geometry.planes.push_back({planes.value.data_dtype, planes.value.data_leading_extent, kv_heads, 256});
        if (scaled) {
            geometry.planes.push_back({planes.key.scale_dtype, planes.key.scale_leading_extent, kv_heads, 256});
            geometry.planes.push_back(
                {planes.value.scale_dtype, planes.value.scale_leading_extent, kv_heads, 256});
        }
        plane_rank.insert(plane_rank.end(), planes_per_layer, rank_of(layer));
    }

    // A block-table copy on every rank that runs attention layers of this cache, and always on
    // rank 0, which is where callers that address the tables directly look.
    std::vector<std::size_t> table_ranks{0};
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        const std::size_t rank = rank_of(layer);
        if (std::find(table_ranks.begin(), table_ranks.end(), rank) == table_ranks.end()) {
            table_ranks.push_back(rank);
        }
    }
    std::sort(table_ranks.begin(), table_ranks.end());

    PagedKVCacheLayout out{
        .pages = plan_device_kv_page_pool(
            builders, plane_rank,
            DeviceKVPagePoolSpec{.page_group_count = physical_page_groups,
                                 .geometry         = std::move(geometry)}),
        .execution_tables = {},
        .layers         = layers,
        .max_context    = capacity,
        .kv_heads       = kv_heads,
        .head_dim       = head_dim,
        .storage        = storage,
        .layer_storage  = std::vector<KvCacheStorage>(layer_storage.begin(), layer_storage.end()),
    };
    for (const std::size_t rank : table_ranks) {
        if (rank >= builders.size() || builders[rank] == nullptr) {
            throw std::invalid_argument("Paged KV layer names a rank with no layout builder");
        }
        out.execution_tables.push_back(plan_kv_execution_tables(
            *builders[rank],
            KVExecutionTableSpec{.logical_page_capacity = logical_pages, .table_rows = table_rows},
            rank));
    }
    if (ring) {
        PagedKVSlidingRingLayout sliding_ring;
        // The largest live span one pass reads: the window's history and the pass's own tokens.
        const std::uint64_t span = std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(sliding_window) - 1ULL + prefill_chunk);
        sliding_ring.pages_per_row = page_count(static_cast<std::uint32_t>(span));
        sliding_ring.pages =
            sliding_ring.pages_per_row * static_cast<std::uint32_t>(table_rows);
        std::vector<std::size_t> ring_ranks;
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            if (!sliding(layer)) { continue; }
            const std::size_t rank = rank_of(layer);
            if (rank >= builders.size() || builders[rank] == nullptr) {
                throw std::invalid_argument("Paged KV sliding ring layer names a rank with no layout builder");
            }
            sliding_ring.layers.push_back(layer);
            const PagedKVStorageLayout planes = layout_of(storage_of(layer));
            const auto add_plane = [&](DType dtype, std::int32_t leading) {
                PagedKVSlidingRingLayout::Plane plane;
                plane.layer   = layer;
                plane.rank    = rank;
                plane.storage = builders[rank]->add_tensor(
                    dtype,
                    {leading, kPagedKVPageSize, kv_heads,
                     static_cast<std::int32_t>(sliding_ring.pages)},
                    256, "Paged KV sliding ring plane");
                sliding_ring.planes.push_back(plane);
            };
            add_plane(planes.key.data_dtype, planes.key.data_leading_extent);
            add_plane(planes.value.data_dtype, planes.value.data_leading_extent);
            if (scaled) {
                add_plane(planes.key.scale_dtype, planes.key.scale_leading_extent);
                add_plane(planes.value.scale_dtype, planes.value.scale_leading_extent);
            }
            if (std::find(ring_ranks.begin(), ring_ranks.end(), rank) == ring_ranks.end()) {
                ring_ranks.push_back(rank);
            }
        }
        std::sort(ring_ranks.begin(), ring_ranks.end());
        for (const std::size_t rank : ring_ranks) {
            KVExecutionTableLayout table;
            table.spec = KVExecutionTableSpec{
                .logical_page_capacity = logical_pages,
                .table_rows            = table_rows};
            table.rank          = rank;
            table.block_tables  = builders[rank]->add_tensor(
                DType::I32,
                {static_cast<std::int32_t>(logical_pages), table_rows}, 256,
                "Paged KV sliding ring tables");
            sliding_ring.tables.push_back(std::move(table));
        }
        out.sliding_ring = std::move(sliding_ring);
    }
    return out;
}

} // namespace

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    LayoutBuilder* const builders[] = {&builder};
    return plan_decoder_state(builders, spec);
}

DecoderStateLayout plan_decoder_state(std::span<LayoutBuilder* const> builders,
                                      const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    layout.text_kv = plan_cache(builders, spec.text_layer_rank, spec.full_attention_layers,
                                spec.capacity, spec.kv_heads, spec.attention_head_dim,
                                spec.kv_storage, spec.text_layer_storage, spec.kv_table_rows,
                                spec.text_physical_page_groups, spec.text_sliding_layers,
                                spec.text_sliding_window, spec.text_prefill_chunk);
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_cache(builders.first(1), {}, spec.mtp_layers, spec.capacity,
                                   spec.kv_heads, spec.attention_head_dim, spec.kv_storage, {},
                                   spec.kv_table_rows, spec.mtp_physical_page_groups);
    }
    return layout;
}

PagedKVCache::PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout)
    : PagedKVCache(std::span<const DeviceSpan>(&backing, 1), layout) {}

PagedKVCache::PagedKVCache(std::span<const DeviceSpan> backings, const PagedKVCacheLayout& layout)
    : pages_(backings, layout.pages), execution_tables_(backings, layout.execution_tables, pages_),
      layers_(layout.layers), max_context_(layout.max_context), kv_heads_(layout.kv_heads),
      head_dim_(layout.head_dim), storage_(layout.storage), layer_storage_(layout.layer_storage) {
    const std::size_t stride = paged_kv_storage_layout(storage_, head_dim_).planes_per_layer();
    ring_slot_.assign(layers_, -1);
    paged_slot_.assign(layers_, -1);
    layer_rank_.assign(layers_, 0);
    if (layout.sliding_ring) {
        const PagedKVSlidingRingLayout& ring = *layout.sliding_ring;
        if (ring.pages_per_row == 0 || ring.pages == 0 ||
            ring.planes.size() != ring.layers.size() * stride) {
            throw std::invalid_argument("Paged KV sliding ring layout is invalid");
        }
        ring_pages_per_row_ = ring.pages_per_row;
        for (std::size_t slot = 0; slot < ring.layers.size(); ++slot) {
            const std::uint32_t layer = ring.layers[slot];
            if (layer >= layers_ || ring_slot_[layer] >= 0) {
                throw std::invalid_argument("Paged KV sliding ring names an invalid layer");
            }
            ring_slot_[layer] = static_cast<std::int32_t>(slot);
        }
        std::size_t paged = 0;
        for (std::uint32_t layer = 0; layer < layers_; ++layer) {
            if (ring_slot_[layer] < 0) { paged_slot_[layer] = static_cast<std::int32_t>(paged++); }
        }
        if (pages_.plane_count() != paged * stride) {
            throw std::invalid_argument("Paged KV pool planes do not cover its paged layers");
        }
        ring_planes_.reserve(ring.planes.size());
        for (std::size_t index = 0; index < ring.planes.size(); ++index) {
            const PagedKVSlidingRingLayout::Plane& plane = ring.planes[index];
            if (plane.rank >= backings.size()) {
                throw std::invalid_argument("Paged KV sliding ring plane names a rank with no backing");
            }
            ring_planes_.push_back(plane.storage.bind(backings[plane.rank]));
            if (index % stride == 0) { layer_rank_[plane.layer] = plane.rank; }
        }
        const std::int32_t logical = static_cast<std::int32_t>(
            1U + (max_context_ - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize));
        for (const KVExecutionTableLayout& table : ring.tables) {
            if (table.rank >= backings.size() ||
                table.spec.logical_page_capacity != static_cast<std::uint32_t>(logical) ||
                table.spec.table_rows <= 0) {
                throw std::invalid_argument("Paged KV sliding ring table does not match the cache");
            }
            const std::int32_t rows = table.spec.table_rows;
            Tensor bound = table.block_tables.bind(backings[table.rank]);
            std::vector<std::int32_t> host(
                static_cast<std::size_t>(logical) * static_cast<std::size_t>(rows));
            for (std::int32_t row = 0; row < rows; ++row) {
                for (std::int32_t page = 0; page < logical; ++page) {
                    host[static_cast<std::size_t>(row) * logical + page] =
                        row * static_cast<std::int32_t>(ring.pages_per_row) +
                        page % static_cast<std::int32_t>(ring.pages_per_row);
                }
            }
            CUDA_CHECK(cudaMemcpy(bound.data, host.data(), host.size() * sizeof(std::int32_t),
                                  cudaMemcpyDefault));
            ring_tables_.emplace_back(table.rank, std::move(bound));
        }
    } else {
        if (pages_.plane_count() != static_cast<std::size_t>(layers_) * stride) {
            throw std::invalid_argument("Paged KV pool planes do not cover its layers");
        }
        for (std::uint32_t layer = 0; layer < layers_; ++layer) {
            paged_slot_[layer] = static_cast<std::int32_t>(layer);
        }
    }
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        if (paged_slot_[layer] >= 0) {
            layer_rank_[layer] =
                pages_.plane_rank(static_cast<std::size_t>(paged_slot_[layer]) * stride);
        }
    }
}

const Tensor& PagedKVCache::ring_table(std::size_t rank) const {
    for (const auto& [table_rank, table] : ring_tables_) {
        if (table_rank == rank) { return table; }
    }
    throw std::logic_error("Paged KV sliding ring has no table on this rank");
}

PagedKVCacheView::PagedKVCacheView(const PagedKVCache& cache, KVExecutionRowHandle row) noexcept
    : cache_(&cache), row_(row) {}

std::uint32_t PagedKVCacheView::max_context() const noexcept {
    return cache_ == nullptr ? 0 : cache_->max_context();
}

PagedKVLayerView PagedKVCacheView::layer_view(std::uint32_t layer) const {
    if (cache_ == nullptr) { throw std::logic_error("Paged KV execution view is empty"); }
    return cache_->layer_view(layer, &row_);
}

PagedKVCacheView PagedKVCache::execution_view(const KVExecutionRowLease& row) const {
    if (!row.belongs_to(execution_tables_)) {
        throw std::invalid_argument("Paged KV execution row belongs to another cache");
    }
    return PagedKVCacheView(*this, row.handle());
}

std::size_t PagedKVCache::layer_rank(std::uint32_t layer) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    return layer_rank_[layer];
}

PagedKVLayerView PagedKVCache::layer_view(std::uint32_t layer,
                                          const KVExecutionRowHandle* row) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    const PagedKVStorageLayout planes = paged_kv_storage_layout(storage_, head_dim_);
    const bool scaled                 = planes.has_scales();
    if (ring_slot_[layer] >= 0) {
        const std::size_t base = static_cast<std::size_t>(ring_slot_[layer]) * planes.planes_per_layer();
        // A sliding layer reads its cyclic ring through the constant ring table of its rank.
        Tensor block_table;
        if (row != nullptr) {
            const Tensor& table = ring_table(layer_rank_[layer]);
            block_table = table.slice(1, row->row_index(), 1).view({table.ne[0]});
        }
        return PagedKVLayerView{
            .k_pages       = ring_planes_[base],
            .v_pages       = ring_planes_[base + 1],
            .k_scale_pages = scaled ? ring_planes_[base + 2] : Tensor(),
            .v_scale_pages = scaled ? ring_planes_[base + 3] : Tensor(),
            .block_table   = block_table,
            .head_dim      = head_dim_,
            .num_kv_heads  = kv_heads_,
            .storage       = layer_storage(layer),
        };
    }
    const std::size_t base = static_cast<std::size_t>(paged_slot_[layer]) * planes.planes_per_layer();
    // The layer reads the copy of the table on its own rank; a kernel cannot follow a pointer into
    // another device's memory.
    const Tensor block_table =
        row == nullptr ? Tensor() : execution_tables_.row(*row, layer_rank_[layer]);
    return PagedKVLayerView{
        .k_pages       = pages_.plane(base),
        .v_pages       = pages_.plane(base + 1),
        .k_scale_pages = scaled ? pages_.plane(base + 2) : Tensor(),
        .v_scale_pages = scaled ? pages_.plane(base + 3) : Tensor(),
        .block_table   = block_table,
        .head_dim      = head_dim_,
        .num_kv_heads  = kv_heads_,
        .storage       = layer_storage(layer),
    };
}

KvCacheStorage PagedKVCache::layer_storage(std::uint32_t layer) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    return layer_storage_.empty() ? storage_ : layer_storage_[layer];
}

PagedKVBatchLayerView PagedKVCache::batch_layer_view(std::uint32_t layer) const {
    const PagedKVLayerView direct = layer_view(layer, nullptr);
    const Tensor tables = ring_slot_[layer] >= 0 ? ring_table(layer_rank_[layer])
                                                 : execution_tables_.matrix(layer_rank_[layer]);
    return PagedKVBatchLayerView{
        .k_pages       = direct.k_pages,
        .v_pages       = direct.v_pages,
        .k_scale_pages = direct.k_scale_pages,
        .v_scale_pages = direct.v_scale_pages,
        .block_tables  = tables,
        .head_dim      = direct.head_dim,
        .num_kv_heads  = direct.num_kv_heads,
        .storage       = direct.storage,
    };
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}

DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout)
    : DecoderState(std::span<const DeviceSpan>(&backing, 1), layout) {}

DecoderState::DecoderState(std::span<const DeviceSpan> backings, const DecoderStateLayout& layout)
    : text_kv(backings, layout.text_kv) {
    if (layout.mtp_kv) { mtp_kv.emplace(backings, *layout.mtp_kv); }
}

PagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const PagedKVCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

} // namespace ninfer::models::qwen3_5
