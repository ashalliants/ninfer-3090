#pragma once

// Written for NInfer-3090. Inkling-2's shared KV pool (opt-in, ProgramLimits::kv_pool_pages): the global layer
// visits' K and V of every slot in one DeviceKVPagePool, each slot's sequence mapped through its own execution-table
// row (row = slot), instead of a ring of max_context positions per slot. The sliding visits keep their per-slot rings.
//
// The bookkeeping is the shared paged-KV stores' (core/logical_kv_store.h, core/kv_address_space.h): a slot holds an
// active address space while it has positions; ensure() grows it page by page, truncate() and release() give pages
// back. A plane is one global visit's K or V: [ring row, pages * kPagedKVPageSize], so a page holds exactly what 64
// consecutive columns of that visit's ring would, and the attention Ops read it through ops::KvPages.

#include "core/arena.h"
#include "core/kv_address_space.h"
#include "core/logical_kv_store.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/relative_bias_attention.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <span>
#include <vector>

namespace ninfer::models::inkling2 {

// A forward needed pool pages the pool could not give (nothing ran): the Engine frees pages or waits.
struct KvPoolExhausted : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class GlobalKvPool {
public:
    // One plane per global visit and K or V, in the order the Program asks for them.
    struct Plane {
        DType dtype       = DType::FP16; // FP16 values, or U8 low-bit codes
        std::int32_t rows = 0;           // the ring's rows: elements (FP16) or bytes (U8) per position
    };

    // `pages` pages of kPagedKVPageSize positions; `slots` table rows; a slot maps at most `max_context` positions.
    GlobalKvPool(std::span<const Plane> planes, std::uint32_t pages, std::int32_t slots, std::int32_t max_context,
                 cudaStream_t stream);
    ~GlobalKvPool();
    GlobalKvPool(const GlobalKvPool&)            = delete;
    GlobalKvPool& operator=(const GlobalKvPool&) = delete;

    // Device bytes `pages` pages of these planes take, with `slots` table rows of `max_context` positions each.
    [[nodiscard]] static std::size_t bytes(std::span<const Plane> planes, std::uint32_t pages, std::int32_t slots,
                                           std::int32_t max_context);
    // Bytes one page of these planes takes (the pool's cost per kPagedKVPageSize positions).
    [[nodiscard]] static std::size_t page_bytes(std::span<const Plane> planes);

    // Plane i: [rows, capacity_pages() * kPagedKVPageSize] (the Ops' cache tensor).
    [[nodiscard]] Tensor plane(std::size_t i) const;
    // The table view the Ops read for `slot` (ColumnSequences columns read row slots[t] of the same tables).
    [[nodiscard]] ops::KvPages pages(std::int32_t slot) const;

    [[nodiscard]] std::uint32_t capacity_pages() const noexcept { return pool_->capacity_pages(); }
    // Device bytes one page of this pool's planes takes.
    [[nodiscard]] std::size_t bytes_per_page() const noexcept { return page_bytes_; }
    // Pages not mapped by any slot and not reserved.
    [[nodiscard]] std::uint32_t free_pages() const noexcept { return pool_->available_pages(); }
    [[nodiscard]] std::uint32_t slot_pages(std::int32_t slot) const;
    // Positions [0, mapped_tokens(slot)) of the slot have pages (a whole number of pages).
    [[nodiscard]] std::int64_t mapped_tokens(std::int32_t slot) const { return std::int64_t(slot_pages(slot)) * kPagedKVPageSize; }
    // Pages a slot would add to hold `tokens` positions.
    [[nodiscard]] std::uint32_t pages_needed(std::int32_t slot, std::int64_t tokens) const;
    [[nodiscard]] std::int32_t max_context() const noexcept { return max_context_; }

    // Maps pages so positions [0, tokens) of the slot have them. false, with nothing changed, when the pool has too
    // few free pages; throws past max_context.
    [[nodiscard]] bool ensure(std::int32_t slot, std::int64_t tokens);
    // Positions [0, tokens) now hold values (after the forward that wrote them).
    void commit(std::int32_t slot, std::int64_t tokens);
    // Keeps positions [0, tokens) (at most the committed ones) and returns the pages past them to the pool.
    void truncate(std::int32_t slot, std::int64_t tokens);
    // Returns every page of the slot.
    void release(std::int32_t slot);

    // Calls f(column, count) for the pool columns of the slot's positions [first, first + n), one call per page run
    // (positions must be mapped).
    template <class F> void columns(std::int32_t slot, std::int64_t first, std::int64_t n, F&& f) const {
        const auto& map = slot_state(slot).physical;
        while (n > 0) {
            const std::int64_t page = first / kPagedKVPageSize, offset = first % kPagedKVPageSize;
            const std::int64_t run  = std::min<std::int64_t>(n, kPagedKVPageSize - offset);
            f(std::int64_t(map.at(static_cast<std::size_t>(page))) * kPagedKVPageSize + offset, run);
            first += run, n -= run;
        }
    }

private:
    struct Slot {
        std::optional<KVAddressSpaceHandle> address;
        std::vector<std::int32_t> physical; // the mapped pages' ids, in position order (a host copy of the table row)
    };
    const Slot& slot_state(std::int32_t slot) const;
    Slot& slot_state(std::int32_t slot);
    void refresh(Slot& s);

    std::int32_t max_context_ = 0;
    std::uint32_t table_pages_ = 0;
    std::size_t page_bytes_    = 0;
    cudaStream_t stream_       = nullptr;
    DeviceBuffer memory_;
    std::unique_ptr<DeviceKVPagePool> pool_;
    std::unique_ptr<KVExecutionTablePool> tables_;
    std::unique_ptr<LogicalKVPageStore> logical_;
    std::unique_ptr<KVAddressSpaceStore> addresses_;
    std::vector<Tensor> planes_;
    std::vector<Slot> slots_;
};

} // namespace ninfer::models::inkling2
