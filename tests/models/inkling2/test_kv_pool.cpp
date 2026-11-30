// Written for NInfer-3090.
//
// Inkling-2's shared KV pool (models/inkling2/program/global_kv_pool.h), its bookkeeping alone (no artifact): pages
// map as slots grow and interleave, the device table row holds each slot's pages in position order, columns() splits a
// range at page edges onto those pages, truncate keeps whole pages of committed positions and returns the rest, release
// returns everything, and a request for more pages than are free changes nothing.

#include "core/paged_kv_cache.h"
#include "models/inkling2/program/global_kv_pool.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ink = ninfer::models::inkling2;
constexpr std::int64_t kPage = ninfer::kPagedKVPageSize;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The device table row of `slot`: its first `pages` entries.
std::vector<std::int32_t> row(const ink::GlobalKvPool& pool, std::int32_t slot, std::uint32_t pages, cudaStream_t stream) {
    const ninfer::ops::KvPages p = pool.pages(slot);
    std::vector<std::int32_t> out(pages);
    if (pages > 0 && (cudaMemcpyAsync(out.data(), p.tables + static_cast<std::ptrdiff_t>(p.row) * p.table_stride, pages * 4U, cudaMemcpyDeviceToHost,
                                      stream) != cudaSuccess ||
                      cudaStreamSynchronize(stream) != cudaSuccess)) {
        throw std::runtime_error("table download failed");
    }
    return out;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    try {
        cudaStream_t stream = nullptr;
        if (cudaStreamCreate(&stream) != cudaSuccess) { throw std::runtime_error("cannot create a stream"); }
        // Two planes like a global visit's FP16 K and a low-bit V row, 10 pages, 3 slots of at most 512 positions.
        const ink::GlobalKvPool::Plane planes[] = {{ninfer::DType::FP16, 256}, {ninfer::DType::U8, 144}};
        check(ink::GlobalKvPool::page_bytes(planes) == static_cast<std::size_t>(kPage) * (256 * 2 + 144), "page bytes");
        {
            ink::GlobalKvPool pool(planes, 10, 3, 512, stream);
            check(pool.capacity_pages() == 10 && pool.free_pages() == 10 && pool.bytes_per_page() == ink::GlobalKvPool::page_bytes(planes),
                  "a new pool is all free");
            check(pool.plane(0).ne[0] == 256 && pool.plane(0).ne[1] == 10 * kPage && pool.plane(1).dtype == ninfer::DType::U8,
                  "planes are [rows, pages * 64]");
            check(pool.pages_needed(0, 1) == 1 && pool.pages_needed(0, 64) == 1 && pool.pages_needed(0, 65) == 2, "pages needed");

            // Slots 0 and 1 grow in turn, so their pages interleave.
            check(pool.ensure(0, 100), "slot 0 maps 100 positions");
            pool.commit(0, 100);
            check(pool.ensure(1, 64), "slot 1 maps 64 positions");
            pool.commit(1, 64);
            check(pool.ensure(0, 200), "slot 0 grows to 200 positions");
            pool.commit(0, 200);
            check(pool.slot_pages(0) == 4 && pool.slot_pages(1) == 1 && pool.free_pages() == 5 && pool.mapped_tokens(0) == 4 * kPage,
                  "4 + 1 pages mapped, 5 free");
            const auto r0 = row(pool, 0, 4, stream), r1 = row(pool, 1, 1, stream);
            std::vector<std::int32_t> all(r0);
            all.push_back(r1[0]);
            bool distinct = true;
            for (std::size_t i = 0; i < all.size(); ++i) {
                distinct = distinct && all[i] >= 0 && all[i] < 10;
                for (std::size_t j = 0; j < i; ++j) { distinct = distinct && all[i] != all[j]; }
            }
            check(distinct, "the slots' pages are distinct pages of the pool");

            // columns(): [50, 50 + 100) of slot 0 is 14 positions in its page 0, 64 in page 1, 22 in page 2.
            std::vector<std::pair<std::int64_t, std::int64_t>> runs;
            pool.columns(0, 50, 100, [&](std::int64_t column, std::int64_t n) { runs.emplace_back(column, n); });
            check(runs.size() == 3 && runs[0] == std::make_pair(r0[0] * kPage + 50, std::int64_t{14}) &&
                      runs[1] == std::make_pair(r0[1] * kPage, kPage) && runs[2] == std::make_pair(r0[2] * kPage, std::int64_t{22}),
                  "columns() follows the table row, split at page edges");

            // More than is free: nothing changes.
            check(!pool.ensure(2, 6 * kPage) && pool.slot_pages(2) == 0 && pool.free_pages() == 5, "an ensure past the free pages changes nothing");
            check(pool.ensure(2, 5 * kPage) && pool.free_pages() == 0, "exactly the free pages");
            pool.release(2);
            check(pool.free_pages() == 5 && pool.slot_pages(2) == 0, "release returns every page");

            // truncate keeps the pages of the committed positions it keeps.
            pool.truncate(0, 70);
            check(pool.slot_pages(0) == 2 && pool.free_pages() == 7 && row(pool, 0, 2, stream) == std::vector<std::int32_t>(r0.begin(), r0.begin() + 2),
                  "truncate to 70 keeps the first 2 pages");
            pool.truncate(0, 0);
            check(pool.slot_pages(0) == 0 && pool.free_pages() == 9, "truncate to 0 releases the slot");
            check(pool.ensure(0, 512) && pool.slot_pages(0) == 8 && pool.free_pages() == 1, "a slot grows again after release");
            bool refused = false;
            try {
                (void)pool.ensure(1, 513);
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "past max_context is refused");
        }
        cudaStreamDestroy(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (failures == 0) { std::printf("PASS: Inkling-2 KV pool bookkeeping\n"); }
    return failures == 0 ? 0 : 1;
}
