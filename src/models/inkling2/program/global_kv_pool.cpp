// Written for NInfer-3090. See global_kv_pool.h.

#include "models/inkling2/program/global_kv_pool.h"

#include "core/layout.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

constexpr std::size_t kAlignment = 256;

KVPageGeometry geometry(std::span<const GlobalKvPool::Plane> planes) {
    KVPageGeometry g;
    g.page_tokens        = static_cast<std::uint32_t>(kPagedKVPageSize);
    g.device_plane_order = PagedKVPlaneOrder::PageMajor;
    for (const auto& p : planes) {
        if (p.rows <= 0 || (p.dtype != DType::FP16 && p.dtype != DType::U8)) {
            throw std::invalid_argument("inkling2: a KV pool plane holds FP16 values or U8 codes, with rows");
        }
        // One position's whole row is the leading extent and the head extent is 1: a page is the ring's 64 columns.
        g.planes.push_back({.dtype = p.dtype, .leading_extent = p.rows, .head_extent = 1, .alignment = kAlignment});
    }
    return g;
}

std::uint32_t table_pages(std::int32_t max_context) {
    if (max_context <= 0) { throw std::invalid_argument("inkling2: a KV pool needs a positive max_context"); }
    return static_cast<std::uint32_t>((max_context + kPagedKVPageSize - 1) / kPagedKVPageSize);
}

struct Planned {
    DeviceKVPagePoolLayout pool;
    KVExecutionTableLayout tables;
    std::size_t bytes = 0;
};

Planned plan(std::span<const GlobalKvPool::Plane> planes, std::uint32_t pages, std::int32_t slots, std::int32_t max_context) {
    if (planes.empty() || pages == 0 || slots < 1) { throw std::invalid_argument("inkling2: an empty KV pool"); }
    LayoutBuilder builder;
    Planned p;
    p.pool   = plan_device_kv_page_pool(builder, {.page_group_count = pages, .geometry = geometry(planes)});
    p.tables = plan_kv_execution_tables(builder, {.logical_page_capacity = table_pages(max_context), .table_rows = slots});
    p.bytes  = builder.finish(kAlignment, "inkling2 KV pool");
    return p;
}

} // namespace

std::size_t GlobalKvPool::bytes(std::span<const Plane> planes, std::uint32_t pages, std::int32_t slots, std::int32_t max_context) {
    return plan(planes, pages, slots, max_context).bytes;
}

std::size_t GlobalKvPool::page_bytes(std::span<const Plane> planes) {
    std::size_t total = 0;
    for (const auto& p : planes) { total += std::size_t(p.rows) * kPagedKVPageSize * (p.dtype == DType::FP16 ? 2 : 1); }
    return total;
}

GlobalKvPool::GlobalKvPool(std::span<const Plane> planes, std::uint32_t pages, std::int32_t slots, std::int32_t max_context,
                           cudaStream_t stream)
    : max_context_(max_context), table_pages_(table_pages(max_context)), page_bytes_(page_bytes(planes)), stream_(stream) {
    const Planned p = plan(planes, pages, slots, max_context);
    memory_         = DeviceBuffer(p.bytes);
    const DeviceSpan backing{memory_.p, memory_.bytes};
    pool_      = std::make_unique<DeviceKVPagePool>(backing, p.pool);
    tables_    = std::make_unique<KVExecutionTablePool>(backing, p.tables, *pool_);
    logical_   = std::make_unique<LogicalKVPageStore>(*pool_, pool_->capacity_pages());
    addresses_ = std::make_unique<KVAddressSpaceStore>(*logical_, *tables_, static_cast<std::uint32_t>(slots), table_pages_);
    // The Ops index a plane as [rows, pages * 64]: page-major with one head, so the same bytes.
    for (std::size_t i = 0; i < planes.size(); ++i) {
        const Tensor& t = pool_->plane(i);
        planes_.emplace_back(t.data, t.dtype, std::initializer_list<std::int32_t>{planes[i].rows, static_cast<std::int32_t>(pages) * kPagedKVPageSize});
    }
    slots_.resize(static_cast<std::size_t>(slots));
}

GlobalKvPool::~GlobalKvPool() {
    for (std::int32_t s = 0; s < static_cast<std::int32_t>(slots_.size()); ++s) {
        try {
            release(s);
        } catch (...) { // a destructor must not throw; the memory goes with the pool anyway
        }
    }
}

Tensor GlobalKvPool::plane(std::size_t i) const { return planes_.at(i); }

ops::KvPages GlobalKvPool::pages(std::int32_t slot) const {
    (void)slot_state(slot);
    const Tensor& m = tables_->matrix();
    return {.tables = static_cast<const std::int32_t*>(m.data), .table_stride = static_cast<std::int32_t>(table_pages_), .row = slot};
}

const GlobalKvPool::Slot& GlobalKvPool::slot_state(std::int32_t slot) const {
    if (slot < 0 || slot >= static_cast<std::int32_t>(slots_.size())) { throw std::out_of_range("inkling2: no such KV pool slot"); }
    return slots_[static_cast<std::size_t>(slot)];
}

GlobalKvPool::Slot& GlobalKvPool::slot_state(std::int32_t slot) {
    return const_cast<Slot&>(static_cast<const GlobalKvPool*>(this)->slot_state(slot));
}

std::uint32_t GlobalKvPool::slot_pages(std::int32_t slot) const { return static_cast<std::uint32_t>(slot_state(slot).physical.size()); }

std::uint32_t GlobalKvPool::pages_needed(std::int32_t slot, std::int64_t tokens) const {
    if (tokens < 0 || tokens > max_context_) { throw std::invalid_argument("inkling2: KV pool positions past max_context"); }
    const auto target = static_cast<std::uint32_t>((tokens + kPagedKVPageSize - 1) / kPagedKVPageSize);
    const std::uint32_t have = slot_pages(slot);
    return target > have ? target - have : 0U;
}

void GlobalKvPool::refresh(Slot& s) {
    s.physical.clear();
    if (!s.address) { return; }
    const std::uint32_t mapped = addresses_->mapped_pages(*s.address);
    for (std::uint32_t page = 0; page < mapped; ++page) { s.physical.push_back(pool_->physical_index(addresses_->physical_page(*s.address, page))); }
}

bool GlobalKvPool::ensure(std::int32_t slot, std::int64_t tokens) {
    Slot& s = slot_state(slot);
    const std::uint32_t growth = pages_needed(slot, tokens);
    if (growth == 0) { return true; }
    if (!s.address) {
        if (pool_->available_pages() < growth) { return false; }
        s.address = addresses_->create_active(growth, slot, stream_);
        if (!s.address) { throw std::logic_error("inkling2: no KV address space left for a slot"); }
    } else {
        // The address's reservation is empty between units (ensure maps all of it), so `growth` is the whole ask.
        if (pool_->available_pages() < growth) { return false; }
        addresses_->reserve_growth(*s.address, growth);
    }
    addresses_->ensure_mapped_to_tokens(*s.address, static_cast<std::uint32_t>(tokens), stream_);
    addresses_->release_growth(*s.address);
    refresh(s);
    return true;
}

void GlobalKvPool::commit(std::int32_t slot, std::int64_t tokens) {
    Slot& s = slot_state(slot);
    if (!s.address) {
        if (tokens == 0) { return; }
        throw std::logic_error("inkling2: committing KV positions a slot has no pages for");
    }
    if (tokens > addresses_->committed_frontier(*s.address)) { addresses_->commit_frontier(*s.address, static_cast<std::uint32_t>(tokens)); }
}

void GlobalKvPool::truncate(std::int32_t slot, std::int64_t tokens) {
    Slot& s = slot_state(slot);
    if (!s.address) { return; }
    if (tokens <= 0) {
        release(slot);
        return;
    }
    const auto committed = static_cast<std::int64_t>(addresses_->committed_frontier(*s.address));
    addresses_->destructive_truncate(*s.address, static_cast<std::uint32_t>(std::min(tokens, committed)));
    // The pages truncate drops go to the address's growth reservation: back to the pool with it.
    addresses_->release_growth(*s.address);
    refresh(s);
}

void GlobalKvPool::release(std::int32_t slot) {
    Slot& s = slot_state(slot);
    if (!s.address) { return; }
    if (!addresses_->release_after_deactivate(*s.address)) { throw std::logic_error("inkling2: a slot's KV pages cannot be released"); }
    s.address.reset();
    s.physical.clear();
}

} // namespace ninfer::models::inkling2
