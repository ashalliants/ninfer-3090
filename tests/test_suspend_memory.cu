// Adapted from NInfer-all 0dcb1da9 tests/test_suspend_memory.cu (Apache-2.0).
//
// Model suspend's memory primitives on a real device: a fixed-address region keeps its addresses
// and its captured graphs across a release and a restore; a device snapshot carries the live bytes
// of several ranges (including ranges longer than one staging slot) out to pageable or pinned host
// memory and back; a KV page pool reports exactly the bytes of its free pages.
//
// Fault injection (issue #325): each driver call a region makes, and each copy, event record and
// event wait a snapshot transfer makes, is failed on demand through the test seams in cuda_vmm.h
// and device_snapshot.h. After every injected failure the error surfaces, no physical allocation or
// mapping is left behind, no copy is still in flight, and the operation succeeds when retried.

#include "core/arena.h"
#include "core/cuda_vmm.h"
#include "core/device.h"
#include "core/device_snapshot.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/vmm_region.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

int failures = 0;

void expect(bool condition, const char* label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

__global__ void stamp(std::uint32_t* words, std::size_t count, std::uint32_t seed) {
    for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        words[index] = seed ^ static_cast<std::uint32_t>(index * 2654435761U);
    }
}

void fill(void* destination, std::size_t bytes, std::uint32_t seed, cudaStream_t stream = nullptr) {
    stamp<<<256, 256, 0, stream>>>(static_cast<std::uint32_t*>(destination), bytes / 4, seed);
    CUDA_CHECK(cudaGetLastError());
}

bool holds(const void* source, std::size_t bytes, std::uint32_t seed) {
    std::vector<std::uint32_t> words(bytes / 4);
    CUDA_CHECK(cudaMemcpy(words.data(), source, bytes, cudaMemcpyDeviceToHost));
    for (std::size_t index = 0; index < words.size(); ++index) {
        if (words[index] != (seed ^ static_cast<std::uint32_t>(index * 2654435761U))) {
            return false;
        }
    }
    return true;
}

void region_keeps_addresses_and_graphs() {
    constexpr std::size_t kBytes = 300ULL * 1024 * 1024; // spans two 256 MiB pieces
    ninfer::VmmRegion region(kBytes, ninfer::VmmRegion::Options{.device = 0});
    const ninfer::DeviceSpan before = region.span();
    expect(region.backed() && before.bytes == kBytes, "region starts backed");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    fill(before.data, kBytes, 0xA5A5U, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(holds(before.data, kBytes, 0xA5A5U), "graph wrote the region");

    size_t free_backed = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_backed, &total));
    region.release_backing();
    expect(!region.backed(), "release unbacks");
    size_t free_released = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_released, &total));
    expect(free_released >= free_backed + kBytes / 2, "release returns memory to the device");
    region.release_backing(); // idempotent
    region.restore_backing();
    expect(region.backed() && region.span().data == before.data, "restore keeps the address");

    CUDA_CHECK(cudaMemset(before.data, 0, kBytes));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(holds(before.data, kBytes, 0xA5A5U), "graph captured before the release still runs");

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

void region_moves_and_refuses_empty() {
    ninfer::VmmRegion moved;
    expect(!moved, "a default region is empty");
    {
        ninfer::VmmRegion region(8ULL << 20, ninfer::VmmRegion::Options{.device = 0});
        void* address = region.span().data;
        moved         = std::move(region);
        expect(!region && moved && moved.span().data == address, "a move transfers the region");
    }
    expect(moved.backed(), "the moved region stays backed");
    bool refused = false;
    try {
        ninfer::VmmRegion empty(0, ninfer::VmmRegion::Options{.device = 0});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    expect(refused, "an empty region is refused");
}

void snapshot_round_trip(ninfer::DeviceContext& device, ninfer::DeviceSnapshot::Memory memory) {
    constexpr std::size_t kBytes = 200ULL * 1024 * 1024;
    ninfer::VmmRegion region(kBytes, ninfer::VmmRegion::Options{.device = 0});
    auto* base = static_cast<std::byte*>(region.span().data);
    fill(base, kBytes, 0x1234U);
    CUDA_CHECK(cudaDeviceSynchronize());
    // Three live ranges, one longer than a staging slot; the holes between them are not kept.
    const std::vector<ninfer::DeviceSnapshot::Range> ranges{
        {0, base, 4096},
        {0, base + 1024 * 1024, 100ULL * 1024 * 1024},
        {0, base + 150ULL * 1024 * 1024, 50ULL * 1024 * 1024},
    };
    std::size_t live = 0;
    for (const auto& range : ranges) { live += range.bytes; }
    const std::size_t capacity = memory == ninfer::DeviceSnapshot::Memory::Pinned ? live : 0;
    ninfer::DeviceSnapshot snapshot(memory, capacity);
    const auto captured = snapshot.capture(device, ranges);
    expect(captured.bytes == live && snapshot.bytes() == live, "snapshot holds the live bytes");

    region.release_backing();
    region.restore_backing();
    CUDA_CHECK(cudaMemset(base, 0, kBytes));
    // The restore copies on the transfer stream, which does not wait for the legacy stream.
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto restored = snapshot.restore(device);
    expect(restored.bytes == live, "restore copies every live byte back");
    std::cout << (memory == ninfer::DeviceSnapshot::Memory::Pinned ? "pinned" : "pageable") << ": "
              << live / (1 << 20) << " MiB captured in " << captured.seconds * 1e3
              << " ms, restored in " << restored.seconds * 1e3 << " ms\n";
    // The kept ranges hold their original words again; check them through a whole-region read.
    std::vector<std::uint32_t> words(kBytes / 4);
    CUDA_CHECK(cudaMemcpy(words.data(), base, kBytes, cudaMemcpyDeviceToHost));
    bool kept       = true;
    bool holes_zero = true;
    for (std::size_t index = 0; index < words.size(); ++index) {
        const std::size_t offset = index * 4;
        bool live_word           = false;
        for (const auto& range : ranges) {
            const std::size_t begin = static_cast<std::byte*>(range.address) - base;
            live_word = live_word || (offset >= begin && offset < begin + range.bytes);
        }
        const std::uint32_t expected = 0x1234U ^ static_cast<std::uint32_t>(index * 2654435761U);
        if (live_word) {
            kept = kept && words[index] == expected;
        } else {
            holes_zero = holes_zero && words[index] == 0;
        }
    }
    expect(kept, "live ranges survive the release");
    expect(holes_zero, "holes are not restored");
    expect(!snapshot.empty(), "a restore keeps the host copy until cleared");
    snapshot.clear();
    expect(snapshot.empty() && snapshot.bytes() == 0, "clear empties the snapshot");
    if (memory == ninfer::DeviceSnapshot::Memory::Pinned) {
        bool refused = false;
        try {
            const std::vector<ninfer::DeviceSnapshot::Range> too_much{{0, base, live + 4096}};
            (void)snapshot.capture(device, too_much);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        expect(refused && snapshot.empty(), "a pinned snapshot refuses more than it reserved");
    }
}

void free_extents_cover_free_pages() {
    const ninfer::DeviceKVPagePoolSpec spec{
        .page_group_count = 8,
        .geometry =
            {
                .page_tokens        = static_cast<std::uint32_t>(ninfer::kPagedKVPageSize),
                .device_plane_order = ninfer::PagedKVPlaneOrder::PageMajor,
                .planes = {{.dtype = ninfer::DType::BF16, .leading_extent = 128, .head_extent = 2},
                           {.dtype = ninfer::DType::BF16, .leading_extent = 128, .head_extent = 2}},
            },
    };
    ninfer::LayoutBuilder builder;
    const auto layout = ninfer::plan_device_kv_page_pool(builder, spec);
    ninfer::DeviceArena storage(builder.finish(256));
    ninfer::DeviceKVPagePool pool(ninfer::DeviceSpan{storage.base(), storage.capacity()}, layout);
    auto all               = pool.free_extents();
    std::size_t free_bytes = 0;
    for (const auto& extent : all) { free_bytes += extent.bytes; }
    expect(all.size() == 2 && free_bytes == layout.payload_bytes(),
           "an empty pool's free extents are every plane whole");

    auto reservation = pool.reserve(3);
    expect(reservation.has_value(), "reserve three pages");
    std::vector<ninfer::DeviceKVPageLease> pages;
    pages.reserve(3); // materialize never allocates host memory
    pool.materialize(*reservation, 3, pages);
    const auto partial        = pool.free_extents();
    std::size_t partial_bytes = 0;
    for (const auto& extent : partial) { partial_bytes += extent.bytes; }
    const std::size_t page_bytes = layout.payload_bytes() / 8;
    expect(partial_bytes == 5 * page_bytes, "free extents shrink by the materialized pages");
    pool.dematerialize(*reservation, 0, pages);
}

// ---- Fault injection: VmmRegion -------------------------------------------------------------

// Counts what the region holds through the driver seam and fails the call named by its countdown:
// a countdown of n fails the nth call from now, once; zero never fails.
struct DriverFaults {
    int create  = 0;
    int map     = 0;
    int access  = 0;
    int unmap   = 0;
    int release = 0;
};

DriverFaults driver_faults;
long live_handles  = 0; // created and not yet released
long live_mappings = 0; // mapped and not yet unmapped

bool fires(int& countdown) { return countdown > 0 && --countdown == 0; }

ninfer::vmm::DriverOps counting_driver_ops() {
    return ninfer::vmm::DriverOps{
        .mem_create =
            [](CUmemGenericAllocationHandle* handle, std::size_t bytes,
               const CUmemAllocationProp* prop, unsigned long long flags) {
                if (fires(driver_faults.create)) { return CUDA_ERROR_OUT_OF_MEMORY; }
                const CUresult result = cuMemCreate(handle, bytes, prop, flags);
                if (result == CUDA_SUCCESS) { ++live_handles; }
                return result;
            },
        .mem_map =
            [](CUdeviceptr va, std::size_t bytes, std::size_t offset,
               CUmemGenericAllocationHandle handle, unsigned long long flags) {
                if (fires(driver_faults.map)) { return CUDA_ERROR_UNKNOWN; }
                const CUresult result = cuMemMap(va, bytes, offset, handle, flags);
                if (result == CUDA_SUCCESS) { ++live_mappings; }
                return result;
            },
        .mem_set_access =
            [](CUdeviceptr va, std::size_t bytes, const CUmemAccessDesc* desc, std::size_t count) {
                // WDDM's refusal to make a mapping resident, the realistic failure here.
                if (fires(driver_faults.access)) { return CUDA_ERROR_NOT_READY; }
                return cuMemSetAccess(va, bytes, desc, count);
            },
        .mem_unmap =
            [](CUdeviceptr va, std::size_t bytes) {
                if (fires(driver_faults.unmap)) { return CUDA_ERROR_UNKNOWN; }
                const CUresult result = cuMemUnmap(va, bytes);
                if (result == CUDA_SUCCESS) { --live_mappings; }
                return result;
            },
        .mem_release =
            [](CUmemGenericAllocationHandle handle) {
                if (fires(driver_faults.release)) { return CUDA_ERROR_UNKNOWN; }
                const CUresult result = cuMemRelease(handle);
                if (result == CUDA_SUCCESS) { --live_handles; }
                return result;
            },
    };
}

bool throws(const std::function<void()>& body) {
    try {
        body();
    } catch (const std::runtime_error&) { return true; }
    return false;
}

// Three 64 MiB pieces; the fault strikes the piece after the first, so the call fails part way.
constexpr std::size_t kFaultPiece  = 64ULL << 20;
constexpr std::size_t kFaultRegion = 3 * kFaultPiece;

// A region that has survived a fault still works: it can be backed, written and read at its
// address, released, and backed again.
bool region_usable(ninfer::VmmRegion& region, void* address, std::uint32_t seed) {
    region.restore_backing();
    if (!region.backed() || region.span().data != address) { return false; }
    fill(address, kFaultRegion, seed);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!holds(address, kFaultRegion, seed)) { return false; }
    region.release_backing();
    region.restore_backing();
    return region.backed();
}

void region_survives(const char* label, const std::function<void(ninfer::VmmRegion&)>& fault,
                     const std::function<void(ninfer::VmmRegion&)>& provoke) {
    driver_faults = {};
    live_handles  = 0;
    live_mappings = 0;
    {
        const ninfer::vmm::ScopedDriverOps counting(counting_driver_ops());
        {
            ninfer::VmmRegion region(
                kFaultRegion, ninfer::VmmRegion::Options{.device = 0, .piece_bytes = kFaultPiece});
            void* const address = region.span().data;
            fault(region);
            const bool failed = throws([&] { provoke(region); });
            driver_faults     = {};
            std::cerr << label << ": " << (failed ? "failed" : "did not fail") << " as injected, "
                      << live_handles << " handle(s) and " << live_mappings << " mapping(s) held\n";
            if (!failed) {
                std::cerr << "expectation failed: " << label << ": the injected fault surfaces\n";
                ++failures;
            }
            bool usable = false;
            try {
                usable = region_usable(region, address, 0xC0DEU);
            } catch (const std::exception& error) {
                std::cerr << label << ": retry threw: " << error.what() << '\n';
            }
            if (!usable) {
                std::cerr << "expectation failed: " << label
                          << ": the region is usable once the fault clears\n";
                ++failures;
            }
        }
        if (live_handles != 0 || live_mappings != 0) {
            std::cerr << "expectation failed: " << label << ": " << live_handles
                      << " physical allocation(s) and " << live_mappings
                      << " mapping(s) outlive the region\n";
            ++failures;
        }
    }
}

// A fault while the constructor maps the first backing: the constructor throws, and nothing it
// created stays mapped or allocated, though the object is never destroyed.
void region_construction_survives(const char* label, DriverFaults faults) {
    driver_faults = faults;
    live_handles  = 0;
    live_mappings = 0;
    bool failed   = false;
    {
        const ninfer::vmm::ScopedDriverOps counting(counting_driver_ops());
        failed = throws([] {
            ninfer::VmmRegion region(
                kFaultRegion, ninfer::VmmRegion::Options{.device = 0, .piece_bytes = kFaultPiece});
        });
    }
    driver_faults = {};
    if (!failed) {
        std::cerr << "expectation failed: " << label << ": the injected fault surfaces\n";
        ++failures;
    }
    if (live_handles != 0 || live_mappings != 0) {
        std::cerr << "expectation failed: " << label << ": " << live_handles
                  << " physical allocation(s) and " << live_mappings
                  << " mapping(s) outlive the failed constructor\n";
        ++failures;
    }
}

void region_fault_injection() {
    region_construction_survives("constructor, cuMemSetAccess refused", DriverFaults{.access = 2});
    region_construction_survives("constructor, cuMemSetAccess refused and cuMemUnmap fails",
                                 DriverFaults{.access = 2, .unmap = 1});
    const auto released = [](ninfer::VmmRegion& region) { region.release_backing(); };
    const auto restore  = [](ninfer::VmmRegion& region) { region.restore_backing(); };
    // Restore faults: the region starts released, the second piece's call fails.
    region_survives(
        "restore, cuMemCreate refused",
        [&](ninfer::VmmRegion& region) {
            released(region);
            driver_faults.create = 2;
        },
        restore);
    region_survives(
        "restore, cuMemMap fails",
        [&](ninfer::VmmRegion& region) {
            released(region);
            driver_faults.map = 2;
        },
        restore);
    region_survives(
        "restore, cuMemSetAccess refused",
        [&](ninfer::VmmRegion& region) {
            released(region);
            driver_faults.access = 2;
        },
        restore);
    // Issue #325 item 3: the access grant fails and so does the unmap that should undo the map.
    region_survives(
        "restore, cuMemSetAccess refused and cuMemUnmap fails",
        [&](ninfer::VmmRegion& region) {
            released(region);
            driver_faults.access = 2;
            driver_faults.unmap  = 1;
        },
        restore);
    // Release faults: the second piece's unmap or release fails.
    region_survives(
        "release, cuMemUnmap fails", [&](ninfer::VmmRegion&) { driver_faults.unmap = 2; },
        released);
    region_survives(
        "release, cuMemRelease fails", [&](ninfer::VmmRegion&) { driver_faults.release = 2; },
        released);
}

// ---- Fault injection: DeviceSnapshot --------------------------------------------------------

// Holds a stream busy for `nanoseconds`, so copies queued behind it are still in flight when the
// host call that queued them returns.
__global__ void hold_stream(unsigned long long nanoseconds) {
    unsigned long long start = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (;;) {
        unsigned long long now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start >= nanoseconds) { break; }
        __nanosleep(10000);
    }
}

struct TransferFaults {
    int copy   = 0;
    int record = 0;
    int wait   = 0;
};

TransferFaults transfer_faults;

// An injected failure leaves a real pending error in the runtime, as a failed runtime call does, so
// the cleanup after it runs in the state a production failure leaves behind.
cudaError_t injected_failure() {
    return cudaMemcpyAsync(nullptr, nullptr, 1, cudaMemcpyDeviceToHost, nullptr);
}

ninfer::SnapshotTransferOps faulty_transfer_ops() {
    return ninfer::SnapshotTransferOps{
        .memcpy_async =
            [](void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind,
               cudaStream_t stream) {
                if (fires(transfer_faults.copy)) { return injected_failure(); }
                return cudaMemcpyAsync(destination, source, bytes, kind, stream);
            },
        .event_record =
            [](cudaEvent_t event, cudaStream_t stream) {
                if (fires(transfer_faults.record)) { return injected_failure(); }
                return cudaEventRecord(event, stream);
            },
        .event_synchronize =
            [](cudaEvent_t event) {
                if (fires(transfer_faults.wait)) { return injected_failure(); }
                return cudaEventSynchronize(event);
            },
    };
}

enum class Direction { Capture, Restore };

// Injects `faults` into a capture or a restore whose earlier copies are held in flight behind a
// busy transfer stream, then checks that the failure surfaced with the stream drained (no buffer
// is freed or reused, and no memory released, under a live copy), that the snapshot is in its
// documented state, and that a retry carries the right bytes.
void snapshot_survives(ninfer::DeviceContext& device, ninfer::DeviceSnapshot::Memory memory,
                       Direction direction, TransferFaults faults, const char* label) {
    constexpr std::size_t kBytes = 200ULL * 1024 * 1024;
    ninfer::VmmRegion region(kBytes, ninfer::VmmRegion::Options{.device = 0});
    auto* base = static_cast<std::byte*>(region.span().data);
    fill(base, kBytes, 0x5EEDU);
    CUDA_CHECK(cudaDeviceSynchronize());
    // Three ranges; the long one fills two staging slots and part of a third.
    const std::vector<ninfer::DeviceSnapshot::Range> ranges{
        {0, base, 4096},
        {0, base + 1024 * 1024, 150ULL * 1024 * 1024},
        {0, base + 160ULL * 1024 * 1024, 30ULL * 1024 * 1024},
    };
    std::size_t live = 0;
    for (const auto& range : ranges) { live += range.bytes; }
    const std::size_t capacity = memory == ninfer::DeviceSnapshot::Memory::Pinned ? live : 0;
    ninfer::DeviceSnapshot snapshot(memory, capacity);
    const cudaStream_t transfer = device.transfer_stream_for_rank(0);

    const auto expect_case = [&](bool condition, const char* what) {
        if (condition) { return; }
        std::cerr << "expectation failed: " << label << ": " << what << '\n';
        ++failures;
    };
    const auto ranges_hold = [&] {
        bool kept = true;
        for (const auto& range : ranges) {
            const std::size_t begin = static_cast<std::byte*>(range.address) - base;
            std::vector<std::uint32_t> words(range.bytes / 4);
            CUDA_CHECK(
                cudaMemcpy(words.data(), range.address, range.bytes, cudaMemcpyDeviceToHost));
            for (std::size_t index = 0; index < words.size(); ++index) {
                const std::size_t word = begin / 4 + index;
                kept                   = kept &&
                       words[index] == (0x5EEDU ^ static_cast<std::uint32_t>(word * 2654435761U));
            }
        }
        return kept;
    };
    const auto wipe = [&] {
        region.release_backing();
        region.restore_backing();
        CUDA_CHECK(cudaMemset(base, 0, kBytes));
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    const auto faulted = [&](const std::function<void()>& call) {
        hold_stream<<<1, 1, 0, transfer>>>(300ULL * 1000 * 1000);
        CUDA_CHECK(cudaGetLastError());
        transfer_faults = faults;
        bool failed     = false;
        {
            const ninfer::ScopedSnapshotTransferOps faulty(faulty_transfer_ops());
            failed = throws(call);
        }
        transfer_faults        = {};
        const cudaError_t idle = cudaStreamQuery(transfer);
        expect_case(cudaGetLastError() == cudaSuccess,
                    "the failure leaves no pending runtime error behind");
        expect_case(failed, "the injected fault surfaces");
        expect_case(idle == cudaSuccess, "no copy is in flight once the call has failed");
        CUDA_CHECK(cudaStreamSynchronize(transfer));
    };

    if (direction == Direction::Capture) {
        faulted([&] { (void)snapshot.capture(device, ranges); });
        expect_case(snapshot.empty() && snapshot.bytes() == 0, "a failed capture leaves it empty");
        const auto captured = snapshot.capture(device, ranges);
        expect_case(captured.bytes == live, "a retried capture holds the live bytes");
        wipe();
        (void)snapshot.restore(device);
        expect_case(ranges_hold(), "the retried capture restores the right bytes");
    } else {
        (void)snapshot.capture(device, ranges);
        wipe();
        faulted([&] { (void)snapshot.restore(device); });
        expect_case(!snapshot.empty() && snapshot.bytes() == live,
                    "a failed restore keeps the host copy");
        CUDA_CHECK(cudaMemset(base, 0, kBytes));
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto restored = snapshot.restore(device);
        expect_case(restored.bytes == live && ranges_hold(),
                    "a retried restore carries the right bytes");
    }
}

void snapshot_fault_injection(ninfer::DeviceContext& device) {
    using Memory = ninfer::DeviceSnapshot::Memory;
    // Pageable: the third chunk copy fails after two full slots were queued; the second slot's
    // event record fails with both slots' copies queued; the first wait for a slot fails with every
    // slot still in flight.
    snapshot_survives(device, Memory::Pageable, Direction::Capture, {.copy = 3},
                      "pageable capture, third copy fails");
    snapshot_survives(device, Memory::Pageable, Direction::Capture, {.record = 2},
                      "pageable capture, second event record fails");
    snapshot_survives(device, Memory::Pageable, Direction::Capture, {.wait = 1},
                      "pageable capture, first slot wait fails");
    snapshot_survives(device, Memory::Pageable, Direction::Restore, {.copy = 3},
                      "pageable restore, third copy fails");
    snapshot_survives(device, Memory::Pageable, Direction::Restore, {.record = 2},
                      "pageable restore, second event record fails");
    snapshot_survives(device, Memory::Pageable, Direction::Restore, {.wait = 1},
                      "pageable restore, first slot wait fails");
    // Pinned: one copy per range, the second fails with the first queued.
    snapshot_survives(device, Memory::Pinned, Direction::Capture, {.copy = 2},
                      "pinned capture, second copy fails");
    snapshot_survives(device, Memory::Pinned, Direction::Restore, {.copy = 2},
                      "pinned restore, second copy fails");
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (!ninfer::VmmRegion::supported(0)) {
        std::cout << "SKIP: device 0 has no virtual memory management\n";
        return 77;
    }
    try {
        ninfer::DeviceContext device(0);
        region_keeps_addresses_and_graphs();
        region_moves_and_refuses_empty();
        snapshot_round_trip(device, ninfer::DeviceSnapshot::Memory::Pageable);
        snapshot_round_trip(device, ninfer::DeviceSnapshot::Memory::Pinned);
        free_extents_cover_free_pages();
        region_fault_injection();
        snapshot_fault_injection(device);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "suspend memory primitives: ok\n";
    return 0;
}
