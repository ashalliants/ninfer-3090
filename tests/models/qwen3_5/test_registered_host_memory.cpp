// The Qwen3.5 load path's large pinned Host buffers on RegisteredHostBuffer: the evictable pool's
// window mirror, the overlay Vision result slots and the pinned weight block. Each keeps its bytes,
// at the device's address for them as well as the Host's, both registered and on the cudaHostAlloc
// fallback (refused at link time, Linux only).

#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/evictable_weight_pool.h"
#include "core/host_gather.h"
#include "guarded_main.h"
#include "models/qwen3_5/execution/vision_overlay.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Calls {
    int host_allocs = 0, registers = 0; // successful ones
};

Calls calls;
bool refuse_register = false;

} // namespace

#ifdef NINFER_TEST_LINK_WRAP
// Link-time wrappers affect only this test executable. The production path has no fault hooks.
extern "C" {
cudaError_t CUDARTAPI __real_cudaHostAlloc(void**, std::size_t, unsigned int);
cudaError_t CUDARTAPI __real_cudaHostRegister(void*, std::size_t, unsigned int);

cudaError_t CUDARTAPI __wrap_cudaHostAlloc(void** pointer, std::size_t bytes, unsigned int flags) {
    const auto status = __real_cudaHostAlloc(pointer, bytes, flags);
    calls.host_allocs += status == cudaSuccess;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaHostRegister(void* pointer, std::size_t bytes,
                                              unsigned int flags) {
    const auto status = __real_cudaHostRegister(pointer, refuse_register ? 0 : bytes, flags);
    calls.registers += status == cudaSuccess;
    return status;
}
}
#endif

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;
using models::qwen3_5::execution::PinnedResultPool;

std::vector<std::byte> pattern(std::size_t bytes, unsigned seed) {
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        out[i] = std::byte((i * 31 + (i >> 12) + seed) & 255);
    }
    return out;
}

// The buffers `make` allocated came from the backing this run is about. `registers` says whether
// this system registers memory at all; without it both runs are fallback runs.
template <class Make>
auto expect_backing(int buffers, bool registers, const char* what, Make&& make) {
    calls       = {};
    auto result = make();
#ifdef NINFER_TEST_LINK_WRAP
    const bool registered = registers && !refuse_register;
    if (calls.registers != (registered ? buffers : 0) ||
        calls.host_allocs != (registered ? 0 : buffers)) {
        throw std::runtime_error(std::string(what) + ": " + std::to_string(calls.registers) +
                                 " registered and " + std::to_string(calls.host_allocs) +
                                 " cudaHostAlloc buffers, expected " + std::to_string(buffers) +
                                 (registered ? " registered" : " cudaHostAlloc"));
    }
#else
    (void)buffers, (void)registers, (void)what;
#endif
    return result;
}

void window_mirror(DeviceContext& device, bool registers) {
    constexpr std::size_t kChunk = EvictableWeightPool::kChunkBytes;
    const std::size_t bytes      = 3 * kChunk - 4096;
    EvictableWeightPool pool(device, {.arena_bytes = bytes, .evictable_tail_bytes = 2 * kChunk});
    const auto weights = pattern(bytes, 1);
    CUDA_CHECK(cudaMemcpy(pool.arena().data, weights.data(), bytes, cudaMemcpyHostToDevice));
    expect_backing(1, registers, "window mirror", [&] {
        pool.capture_window_mirror(2 * kChunk, device.transfer_stream);
        return 0;
    });
    // One chunk, whose bytes start inside the mirror, then the whole window.
    for (const std::size_t chunks : {1, 2}) {
        auto window = pool.evict(chunks * kChunk, device.stream);
        CUDA_CHECK(
            cudaMemsetAsync(window.leased().data, 0xC3, window.leased().bytes, device.stream));
        device.synchronize(); // the borrower's work ends before its window closes
        window.close();
        require(!pool.poisoned(), "restoring from the mirror failed");
        std::vector<std::byte> got(bytes);
        CUDA_CHECK(cudaMemcpy(got.data(), pool.arena().data, bytes, cudaMemcpyDeviceToHost));
        require(got == weights, "the mirror restored other bytes");
    }
}

void vision_results(DeviceContext& device, bool registers) {
    constexpr std::size_t kSlot = (std::size_t{3} << 20) + 512;
    auto pool                   = expect_backing(2, registers, "Vision result slots",
                                                 [&] { return std::make_unique<PinnedResultPool>(2, 3, kSlot); });
    std::vector<PinnedResultPool::Handle> slots;
    slots.push_back(pool->acquire());
    slots.push_back(pool->acquire());
    slots.push_back(expect_backing(1, registers, "Vision result slot on demand",
                                   [&] { return pool->acquire(); }));
    rejects<std::logic_error>([&] { (void)pool->acquire(); },
                              "a slot beyond the maximum was handed out");

    // An encode copies its output into the slot on one stream and a prefill reads part of it on
    // another.
    DeviceBuffer encoded(kSlot), staged(kSlot);
    std::vector<std::byte> got(kSlot);
    for (unsigned i = 0; i < slots.size(); ++i) {
        const auto want = pattern(kSlot, 7 * (i + 1));
        encoded.copy_from_host(want.data(), kSlot);
        CUDA_CHECK(cudaMemcpyAsync(slots[i].bytes().data(), encoded.p, kSlot,
                                   cudaMemcpyDeviceToHost, device.transfer_stream));
        CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
        require(std::memcmp(slots[i].bytes().data(), want.data(), kSlot) == 0,
                "a slot received other bytes");
    }
    for (unsigned i = 0; i < slots.size(); ++i) {
        const auto want              = pattern(kSlot, 7 * (i + 1));
        constexpr std::size_t kBegin = 5120;
        CUDA_CHECK(cudaMemcpyAsync(staged.p, slots[i].bytes().data() + kBegin, kSlot - kBegin,
                                   cudaMemcpyHostToDevice, device.stream));
        device.synchronize();
        staged.copy_to_host(got.data(), kSlot - kBegin);
        require(std::memcmp(got.data(), want.data() + kBegin, kSlot - kBegin) == 0,
                "a slot was read back as other bytes, or shares memory with another");
    }
}

void weight_block(DeviceContext& device, bool registers) {
    Fixture fixture;
    fixture.write();
    Reader reader(fixture.entry);
    const auto load = [&](const MaterializeOptions& options) {
        Binder binder(reader);
        (void)binder.parameter("row", {1, 130}, Residency::Pinned);
        return materialize(reader, std::move(binder).finish(), device, nullptr, nullptr, options);
    };
    const auto backing = expect_backing(1, registers, "weight block",
                                        [&] { return load({.registered_pinned_block = true}); });
    const auto block   = backing.pinned_block();
    const auto* want   = fixture.payload.data() + 256;
    require(block.size() == 528 && std::memcmp(block.data(), want, block.size()) == 0,
            "the registered block holds other bytes");
    require(backing.pinned_parent(reader.find("q5")).data == block.data(),
            "a pinned view is outside the block");

    // As the Vision weight stream reads it (a copy) and as the embedding gather does (a kernel,
    // through the device's address of an object inside the block).
    constexpr std::size_t kInside = 64;
    const std::size_t count       = block.size() - kInside;
    DeviceBuffer copied(count), gathered(count);
    CUDA_CHECK(cudaMemcpyAsync(copied.p, block.data() + kInside, count, cudaMemcpyHostToDevice,
                               device.stream));
    void* source = nullptr;
    CUDA_CHECK(
        cudaHostGetDevicePointer(&source, const_cast<std::byte*>(block.data()) + kInside, 0));
    PinnedHostBuffer list(sizeof(GatherCopy));
    auto* gather = static_cast<GatherCopy*>(list.data());
    *gather      = {.destination       = gathered.p,
                    .source            = source,
                    .destination_pitch = count,
                    .source_pitch      = count,
                    .width             = count,
                    .height            = 1};
    gather_copies({gather, 1}, device.stream);
    device.synchronize();
    std::vector<std::byte> got(count);
    for (const auto* read : {&copied, &gathered}) {
        read->copy_to_host(got.data(), count);
        require(std::memcmp(got.data(), want + kInside, count) == 0,
                "the device read other bytes from the block");
    }

    // Without the option the block keeps one address for Host and device: other models' kernels,
    // and Glimmer's embedding gather, read it at its Host address.
    calls              = {};
    const auto unasked = load({});
    require(calls.registers == 0, "the block was registered for a model that did not ask");
    require_identity_mapped(unasked.pinned_block().data());
}

} // namespace

int run() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    DeviceContext device(0);
    if (!EvictableWeightPool::supported(device)) {
        std::cout << "SKIP: device does not support CUDA virtual memory management\n";
        return 77;
    }
#ifdef NINFER_TEST_LINK_WRAP
    const bool registers = [] {
        std::vector<std::byte> page(1 << 16);
        const bool ok = __real_cudaHostRegister(page.data(), page.size(), cudaHostRegisterMapped) ==
                        cudaSuccess;
        if (ok) {
            CUDA_CHECK(cudaHostUnregister(page.data()));
        } else {
            (void)cudaGetLastError();
            std::cout << "this system refuses cudaHostRegister: testing the fallback only\n";
        }
        return ok;
    }();
    const std::vector<bool> refusals{false, true};
#else
    const bool registers = false;
    const std::vector<bool> refusals{false};
#endif
    for (const bool refuse : refusals) {
        refuse_register = refuse;
        window_mirror(device, registers);
        vision_results(device, registers);
        weight_block(device, registers);
    }
    std::cout << "registered host memory test passed\n";
    return 0;
}

NINFER_GUARDED_TEST_MAIN(run)
