#include "models/qwen3_5/state/sliding_kv_ring.h"

#include "core/device.h"
#include "core/paged_kv_storage.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen3_5 {
namespace {

constexpr std::size_t kAlignment = 256;

struct PlaneShape {
    DType dtype          = DType::BF16;
    std::int32_t leading = 0;
};

std::vector<PlaneShape> plane_shapes(const SlidingKVRingSpec& spec) {
    const PagedKVStorageLayout storage = paged_kv_storage_layout(spec.storage, spec.head_dim);
    std::vector<PlaneShape> out{{storage.key.data_dtype, storage.key.data_leading_extent},
                                {storage.value.data_dtype, storage.value.data_leading_extent}};
    if (storage.has_scales()) {
        out.push_back({storage.key.scale_dtype, storage.key.scale_leading_extent});
        out.push_back({storage.value.scale_dtype, storage.value.scale_leading_extent});
    }
    return out;
}

void validate(const SlidingKVRingSpec& spec) {
    if (spec.layers == 0 || spec.window < 2 || spec.pass == 0 || spec.capacity == 0 ||
        spec.slots <= 0 || spec.kv_heads <= 0 || spec.head_dim <= 0) {
        throw std::invalid_argument("sliding KV ring geometry is invalid");
    }
    const std::uint64_t pages = static_cast<std::uint64_t>(spec.layers) * spec.pages_per_slot() *
                                static_cast<std::uint64_t>(spec.slots);
    if (pages > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("sliding KV ring pages exceed int32");
    }
}

std::size_t page_bytes(const SlidingKVRingSpec& spec, const PlaneShape& shape) {
    return Tensor(nullptr, shape.dtype, {shape.leading, kPagedKVPageSize, spec.kv_heads}).bytes();
}

} // namespace

std::uint32_t SlidingKVRingSpec::pages_spanned(std::uint32_t tokens) noexcept {
    constexpr auto page = static_cast<std::uint32_t>(kPagedKVPageSize);
    return tokens == 0 ? 0U : (tokens - 1U + page - 1U) / page + 1U;
}

std::uint32_t SlidingKVRingSpec::pages_per_slot() const noexcept {
    return pages_spanned(window - 1U + pass);
}

std::uint32_t SlidingKVRingSpec::live_pages() const noexcept { return pages_spanned(window - 1U); }

std::uint32_t SlidingKVRingSpec::logical_pages() const noexcept {
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

std::size_t SlidingKVRingLayout::payload_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const TensorRegion& plane : planes) { bytes += plane.region.bytes; }
    return bytes;
}

SlidingKVRingHostLayout plan_sliding_kv_ring_host(const SlidingKVRingSpec& spec) {
    validate(spec);
    SlidingKVRingHostLayout out;
    LayoutBuilder builder;
    (void)builder.add(sizeof(std::uint64_t), kAlignment, "sliding KV ring host frontier");
    for (const PlaneShape& shape : plane_shapes(spec)) {
        const std::size_t bytes = page_bytes(spec, shape);
        out.plane_page_bytes.push_back(bytes);
        out.plane_offset.push_back(
            builder.add(bytes * spec.live_pages() * spec.layers, kAlignment,
                        "sliding KV ring host plane")
                .offset);
    }
    out.bytes = builder.finish(kAlignment, "sliding KV ring host copy");
    return out;
}

SlidingKVRingLayout plan_sliding_kv_ring(LayoutBuilder& builder, const SlidingKVRingSpec& spec) {
    validate(spec);
    SlidingKVRingLayout out{.spec = spec};
    const auto pages = static_cast<std::int32_t>(spec.layers * spec.pages_per_slot() *
                                                 static_cast<std::uint32_t>(spec.slots));
    for (const PlaneShape& shape : plane_shapes(spec)) {
        out.planes.push_back(builder.add_tensor(
            shape.dtype, {shape.leading, kPagedKVPageSize, spec.kv_heads, pages}, kAlignment,
            "sliding KV ring plane"));
    }
    out.block_tables = builder.add_tensor(
        DType::I32, {static_cast<std::int32_t>(spec.logical_pages()), spec.slots}, kAlignment,
        "sliding KV ring block tables");
    out.slot_indices =
        builder.add_tensor(DType::I32, {spec.slots}, kAlignment, "sliding KV ring slot indices");
    return out;
}

TransferWork sliding_kv_ring_host_work(const SlidingKVRingSpec& spec) {
    const SlidingKVRingHostLayout host = plan_sliding_kv_ring_host(spec);
    std::uint64_t bytes                = 0;
    for (const std::size_t page : host.plane_page_bytes) {
        bytes += static_cast<std::uint64_t>(page) * spec.live_pages() * spec.layers;
    }
    // A live window that wraps round the ring's end is two runs.
    return {.payload_bytes   = bytes,
            .copy_operations = static_cast<std::uint32_t>(2U * host.plane_page_bytes.size())};
}

TransferWork sliding_kv_ring_slot_work(const SlidingKVRingSpec& spec) {
    const SlidingKVRingHostLayout host = plan_sliding_kv_ring_host(spec);
    std::uint64_t bytes                = 0;
    for (const std::size_t page : host.plane_page_bytes) {
        bytes += static_cast<std::uint64_t>(page) * spec.pages_per_slot() * spec.layers;
    }
    return {.payload_bytes   = bytes,
            .copy_operations = static_cast<std::uint32_t>(host.plane_page_bytes.size())};
}

SlidingKVRing::SlidingKVRing(DeviceSpan backing, const SlidingKVRingLayout& layout)
    : spec_(layout.spec), host_(plan_sliding_kv_ring_host(layout.spec)),
      block_tables_(layout.block_tables.bind(backing)),
      slot_indices_(layout.slot_indices.bind(backing)),
      frontiers_(static_cast<std::size_t>(layout.spec.slots), -1) {
    if (layout.planes.size() != host_.plane_page_bytes.size()) {
        throw std::invalid_argument("sliding KV ring layout is inconsistent");
    }
    for (const TensorRegion& plane : layout.planes) { planes_.push_back(plane.bind(backing)); }

    const std::uint32_t logical = spec_.logical_pages();
    const std::uint32_t ring    = spec_.pages_per_slot();
    std::vector<std::int32_t> tables(static_cast<std::size_t>(logical) * frontiers_.size());
    std::vector<std::int32_t> slots(frontiers_.size());
    for (std::uint32_t slot = 0; slot < slots.size(); ++slot) {
        slots[slot] = static_cast<std::int32_t>(slot);
        for (std::uint32_t page = 0; page < logical; ++page) {
            tables[static_cast<std::size_t>(slot) * logical + page] =
                static_cast<std::int32_t>(slot * ring + page % ring);
        }
    }
    CUDA_CHECK(cudaMemcpy(block_tables_.data, tables.data(), tables.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slot_indices_.data, slots.data(), slots.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
}

PagedKVBatchLayerView SlidingKVRing::batch_layer_view(std::uint32_t layer) const {
    if (layer >= spec_.layers) { throw std::out_of_range("sliding KV ring layer is out of range"); }
    const auto pages =
        static_cast<std::int32_t>(spec_.pages_per_slot()) * spec_.slots; // one layer's
    const auto plane = [&](std::size_t index) {
        return index < planes_.size()
                   ? planes_[index].slice(3, static_cast<std::int32_t>(layer) * pages, pages)
                   : Tensor{};
    };
    return {.k_pages       = plane(0),
            .v_pages       = plane(1),
            .k_scale_pages = plane(2),
            .v_scale_pages = plane(3),
            .block_tables  = block_tables_,
            .head_dim      = spec_.head_dim,
            .num_kv_heads  = spec_.kv_heads,
            .storage       = spec_.storage};
}

void SlidingKVRing::check_slot(std::int32_t slot) const {
    if (slot < 0 || slot >= spec_.slots) {
        throw std::out_of_range("sliding KV ring slot is out of range");
    }
}

Tensor SlidingKVRing::slot_index(std::int32_t slot) const {
    check_slot(slot);
    return slot_indices_.slice(0, slot, 1);
}

void SlidingKVRing::set_frontier(std::int32_t slot, std::uint32_t frontier) {
    check_slot(slot);
    if (frontier > spec_.capacity) {
        throw std::invalid_argument("sliding KV ring frontier exceeds the context");
    }
    frontiers_[static_cast<std::size_t>(slot)] = frontier;
}

std::byte* SlidingKVRing::page(std::size_t plane, std::int32_t slot, std::uint32_t page) const {
    return static_cast<std::byte*>(planes_[plane].data) +
           host_.plane_page_bytes[plane] *
               (static_cast<std::size_t>(slot) * spec_.pages_per_slot() + page);
}

std::size_t SlidingKVRing::layer_pitch(std::size_t plane) const {
    return host_.plane_page_bytes[plane] * spec_.pages_per_slot() *
           static_cast<std::size_t>(spec_.slots);
}

void SlidingKVRing::zero_slot(std::int32_t slot, cudaStream_t stream) {
    check_slot(slot);
    for (std::size_t plane = 0; plane < planes_.size(); ++plane) {
        CUDA_CHECK(cudaMemset2DAsync(page(plane, slot, 0), layer_pitch(plane), 0,
                                     host_.plane_page_bytes[plane] * spec_.pages_per_slot(),
                                     spec_.layers, stream));
    }
}

void SlidingKVRing::copy_slot(std::int32_t source, std::int32_t destination, cudaStream_t stream) {
    check_slot(source);
    check_slot(destination);
    if (source == destination) { return; }
    for (std::size_t plane = 0; plane < planes_.size(); ++plane) {
        CUDA_CHECK(cudaMemcpy2DAsync(page(plane, destination, 0), layer_pitch(plane),
                                     page(plane, source, 0), layer_pitch(plane),
                                     host_.plane_page_bytes[plane] * spec_.pages_per_slot(),
                                     spec_.layers, cudaMemcpyDeviceToDevice, stream));
    }
}

std::vector<SlidingKVRing::Run> SlidingKVRing::live_runs(std::uint32_t frontier) const {
    std::vector<Run> out;
    if (frontier == 0) { return out; }
    constexpr auto tokens     = static_cast<std::uint32_t>(kPagedKVPageSize);
    const std::uint32_t ring  = spec_.pages_per_slot();
    const std::uint32_t first = (frontier - std::min(frontier, spec_.window - 1U)) / tokens;
    const std::uint32_t end   = (frontier - 1U) / tokens + 1U;
    for (std::uint32_t at = first; at < end;) {
        const std::uint32_t pages = std::min(end - at, ring - at % ring);
        out.push_back({.ring_page = at % ring, .host_page = at - first, .pages = pages});
        at += pages;
    }
    return out;
}

void SlidingKVRing::copy_to_host(std::int32_t slot, std::byte* host, cudaStream_t stream) const {
    check_slot(slot);
    const std::int64_t frontier = frontiers_[static_cast<std::size_t>(slot)];
    if (frontier < 0) { throw std::logic_error("sliding KV ring slot has no checkpoint frontier"); }
    const auto header = static_cast<std::uint64_t>(frontier);
    std::memset(host, 0, host_.plane_offset.front());
    std::memcpy(host, &header, sizeof(header));
    const std::vector<Run> runs = live_runs(static_cast<std::uint32_t>(frontier));
    // The context store writes the whole copy to disk, so the pages a short context does not fill are cleared:
    // Host memory is reused, and they would keep another conversation's.
    const std::uint32_t used = runs.empty() ? 0U : runs.back().host_page + runs.back().pages;
    if (used < spec_.live_pages()) {
        for (std::size_t plane = 0; plane < planes_.size(); ++plane) {
            const std::size_t bytes = host_.plane_page_bytes[plane];
            for (std::uint32_t layer = 0; layer < spec_.layers; ++layer) {
                std::memset(host + host_.plane_offset[plane] +
                                (static_cast<std::size_t>(layer) * spec_.live_pages() + used) * bytes,
                            0, (spec_.live_pages() - used) * bytes);
            }
        }
    }
    for (const Run& run : runs) {
        for (std::size_t plane = 0; plane < planes_.size(); ++plane) {
            const std::size_t bytes = host_.plane_page_bytes[plane];
            CUDA_CHECK(cudaMemcpy2DAsync(host + host_.plane_offset[plane] + run.host_page * bytes,
                                         bytes * spec_.live_pages(), page(plane, slot, run.ring_page),
                                         layer_pitch(plane), bytes * run.pages, spec_.layers,
                                         cudaMemcpyDeviceToHost, stream));
        }
    }
}

void SlidingKVRing::copy_from_host(const std::byte* host, std::int32_t slot, cudaStream_t stream) {
    check_slot(slot);
    std::uint64_t frontier = 0;
    std::memcpy(&frontier, host, sizeof(frontier));
    // A saved context's bytes come from a file.
    if (frontier > spec_.capacity) {
        throw std::invalid_argument("sliding KV ring host copy has an invalid frontier");
    }
    for (const Run& run : live_runs(static_cast<std::uint32_t>(frontier))) {
        for (std::size_t plane = 0; plane < planes_.size(); ++plane) {
            const std::size_t bytes = host_.plane_page_bytes[plane];
            CUDA_CHECK(cudaMemcpy2DAsync(page(plane, slot, run.ring_page), layer_pitch(plane),
                                         host + host_.plane_offset[plane] + run.host_page * bytes,
                                         bytes * spec_.live_pages(), bytes * run.pages, spec_.layers,
                                         cudaMemcpyHostToDevice, stream));
        }
    }
    frontiers_[static_cast<std::size_t>(slot)] = static_cast<std::int64_t>(frontier);
}

} // namespace ninfer::models::qwen3_5
