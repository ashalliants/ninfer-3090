// RegisteredHostBuffer: what the device reads from it, what a refused step falls back to, and that it is released the
// way it was allocated. The refusals are injected at link time (Linux only).

#include "core/arena.h"
#include "core/device.h"
#include "core/host_context_arena.h"
#include "core/host_gather.h"
#include "core/registered_host_buffer.h"

#include <cuda_runtime.h>

#ifndef _WIN32
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using ninfer::PinnedHostBuffer;
using ninfer::RegisteredHostBuffer;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

struct Calls {
    int host_allocs = 0, host_frees = 0, registers = 0, unregisters = 0; // successful ones
    void* unmapped = nullptr;                                            // the last munmap
};
Calls calls;
bool refuse_register = false, refuse_host_alloc = false, refuse_unregister = false;
// A runtime call may return an earlier asynchronous error; makes cudaHostUnregister do so whenever one is pending.
bool return_pending_from_unregister = false;

} // namespace

#ifdef NINFER_TEST_LINK_WRAP
// Link-time wrappers affect only this test executable. The production path has no fault hooks.
extern "C" {
cudaError_t CUDARTAPI __real_cudaHostAlloc(void**, std::size_t, unsigned int);
cudaError_t CUDARTAPI __real_cudaFreeHost(void*);
cudaError_t CUDARTAPI __real_cudaHostRegister(void*, std::size_t, unsigned int);
cudaError_t CUDARTAPI __real_cudaHostUnregister(void*);
int __real_munmap(void*, std::size_t);

cudaError_t CUDARTAPI __wrap_cudaHostAlloc(void** pointer, std::size_t bytes, unsigned int flags) {
    if (refuse_host_alloc) { return cudaErrorMemoryAllocation; }
    const auto status = __real_cudaHostAlloc(pointer, bytes, flags);
    calls.host_allocs += status == cudaSuccess;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaFreeHost(void* pointer) {
    const auto status = __real_cudaFreeHost(pointer);
    calls.host_frees += status == cudaSuccess;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaHostRegister(void* pointer, std::size_t bytes, unsigned int flags) {
    // A real refusal, so that CUDA also records it as the thread's last error.
    const auto status = __real_cudaHostRegister(pointer, refuse_register ? 0 : bytes, flags);
    calls.registers += status == cudaSuccess;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaHostUnregister(void* pointer) {
    if (refuse_unregister) { return cudaErrorUnknown; }
    if (return_pending_from_unregister && cudaPeekAtLastError() != cudaSuccess) { return cudaGetLastError(); }
    const auto status = __real_cudaHostUnregister(pointer);
    calls.unregisters += status == cudaSuccess;
    return status;
}

int __wrap_munmap(void* address, std::size_t bytes) {
    calls.unmapped = address;
    return __real_munmap(address, bytes);
}
}
#endif

namespace {

constexpr std::size_t kBytes = (std::size_t{3} << 20) + 123; // not a whole number of pages

void* device_address(void* host) {
    void* mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
    return mapped;
}

// Copies the buffer to the device by copy engine and by gather kernel, and back over a cleared buffer.
void round_trip(ninfer::DeviceContext& device, RegisteredHostBuffer& host, const std::string& label) {
    auto* bytes = static_cast<std::uint8_t*>(host.data());
    std::vector<std::uint8_t> want(host.size()), got(host.size());
    for (std::size_t i = 0; i < want.size(); ++i) { want[i] = static_cast<std::uint8_t>(i * 31 + (i >> 12)); }
    std::memcpy(bytes, want.data(), want.size());

    ninfer::DeviceBuffer copied(host.size()), gathered(host.size());
    CUDA_CHECK(cudaMemcpyAsync(copied.p, bytes, host.size(), cudaMemcpyHostToDevice, device.stream));
    // Two pieces, the second from an address inside the buffer.
    const std::size_t half = host.size() / 2;
    PinnedHostBuffer list(2 * sizeof(ninfer::GatherCopy));
    auto* copies  = static_cast<ninfer::GatherCopy*>(list.data());
    const auto to = [&](std::size_t offset, std::size_t count) {
        return ninfer::GatherCopy{.destination       = static_cast<std::uint8_t*>(gathered.p) + offset,
                                  .source            = device_address(bytes + offset),
                                  .destination_pitch = count,
                                  .source_pitch      = count,
                                  .width             = count,
                                  .height            = 1};
    };
    copies[0] = to(0, half);
    copies[1] = to(half, host.size() - half);
    ninfer::gather_copies({copies, 2}, device.stream);
    device.synchronize();
    copied.copy_to_host(got.data(), got.size());
    expect(got == want, label + ": the copy engine read other bytes");
    gathered.copy_to_host(got.data(), got.size());
    expect(got == want, label + ": a gather kernel read other bytes");

    std::memset(bytes, 0, host.size());
    CUDA_CHECK(cudaMemcpyAsync(bytes, copied.p, host.size(), cudaMemcpyDeviceToHost, device.stream));
    device.synchronize();
    expect(std::memcmp(bytes, want.data(), want.size()) == 0, label + ": the device wrote other bytes");
}

// Whether this system lets CUDA register anonymous memory at all, asked without RegisteredHostBuffer: where it does,
// the buffer must register; where it does not, falling back is the right behavior and only that is checked.
bool system_registers() {
#ifdef _WIN32
    return false; // RegisteredHostBuffer never registers there
#else
    const std::size_t bytes = std::size_t{4} << 20;
    void* probe = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (probe == MAP_FAILED) { return false; }
    const bool registers = cudaHostRegister(probe, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
    if (registers) { CUDA_CHECK(cudaHostUnregister(probe)); }
    (void)cudaGetLastError();
    (void)munmap(probe, bytes);
    return registers;
#endif
}

void test_round_trip(ninfer::DeviceContext& device, bool registers) {
    RegisteredHostBuffer buffer(kBytes);
    expect(buffer.registered() == registers,
           registers ? "the memory was not registered" : "memory was registered where the system refuses it");
    expect(buffer.size() == kBytes, "wrong size");
    round_trip(device, buffer, "registered memory");
}

#ifndef _WIN32
// The /proc/self/maps line of the mapping that holds `address`; empty when nothing is mapped there.
std::string mapping_of(const void* address) {
    const auto at = reinterpret_cast<std::uintptr_t>(address);
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) {
        const std::size_t dash = line.find('-');
        const auto begin       = std::stoull(line.substr(0, dash), nullptr, 16);
        const auto end         = std::stoull(line.substr(dash + 1), nullptr, 16);
        if (at >= begin && at < end) { return line; }
    }
    return {};
}

bool private_anonymous(const void* address) {
    const std::string line = mapping_of(address);
    return line.find(" rw-p ") != std::string::npos && line.find('/') == std::string::npos;
}

void test_the_context_arena_is_private_memory() {
    ninfer::HostContextArena arena(kBytes, 256);
    const auto allocation = arena.allocate(4096);
    expect(allocation && private_anonymous(allocation->data()),
           "the Host context arena is not private anonymous memory");
}

// A child that shared the pages copy-on-write could leave this process on other pages than the device's.
void test_a_child_process_does_not_inherit_the_pages() {
    RegisteredHostBuffer buffer(kBytes);
    const pid_t child = fork();
    if (child == 0) {
        unsigned char resident = 0;
        const bool absent      = mincore(buffer.data(), 1, &resident) != 0 && errno == ENOMEM;
        _exit(absent ? 0 : 1);
    }
    int status = -1;
    expect(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
           "a child process inherited the pinned pages");
}
#endif

#ifdef NINFER_TEST_LINK_WRAP
void test_release() {
    calls         = {};
    void* address = nullptr;
    {
        RegisteredHostBuffer buffer(kBytes);
        address = buffer.data();
        expect(private_anonymous(address), "the memory is not private and anonymous");
    }
    expect(calls.registers == 1 && calls.unregisters == 1 && calls.host_allocs == 0 && calls.host_frees == 0,
           "registered memory was not released by unregistering it");
    expect(calls.unmapped == address, "registered memory was left mapped");
}

void test_an_earlier_error_does_not_refuse_the_registration() {
    void* none = nullptr;
    (void)cudaHostGetDevicePointer(&none, &failures, 0); // not pinned: fails and stays pending
    expect(cudaPeekAtLastError() != cudaSuccess, "fixture: no error is pending");
    RegisteredHostBuffer buffer(kBytes);
    expect(buffer.registered() && cudaGetLastError() == cudaSuccess,
           "an earlier call's error refused the registration or was left pending");
}

void test_an_earlier_error_does_not_refuse_the_release() {
    calls         = {};
    void* address = nullptr;
    {
        RegisteredHostBuffer buffer(kBytes);
        address    = buffer.data();
        void* none = nullptr;
        (void)cudaHostGetDevicePointer(&none, &failures, 0); // not pinned: fails and stays pending
        return_pending_from_unregister = true;
    }
    return_pending_from_unregister = false;
    expect(calls.unregisters == 1 && calls.unmapped == address, "an earlier call's error leaked the registered memory");
}

void test_a_refused_registration_falls_back(ninfer::DeviceContext& device) {
    calls           = {};
    refuse_register = true;
    {
        RegisteredHostBuffer buffer(kBytes);
        refuse_register = false;
        expect(cudaGetLastError() == cudaSuccess, "a refused registration left its error pending");
        expect(!buffer.registered() && calls.host_allocs == 1 && calls.registers == 0,
               "a refused registration did not fall back to cudaHostAlloc");
        expect(calls.unmapped != nullptr, "a refused registration left its mapping behind");
        ninfer::require_identity_mapped(buffer.data());
        round_trip(device, buffer, "fallback memory");
    }
    // The round trip pins a descriptor list of its own.
    expect(calls.host_frees == calls.host_allocs && calls.unregisters == 0, "fallback memory was not released by cudaFreeHost");
}

void test_both_routes_refused() {
    calls           = {};
    refuse_register = refuse_host_alloc = true;
    std::string message;
    try {
        RegisteredHostBuffer buffer(kBytes);
    } catch (const std::runtime_error& error) { message = error.what(); }
    refuse_register = refuse_host_alloc = false;
    // The launchers retry with a smaller Host context on this text.
    expect(message.find("cudaMallocHost failed to pin 4 MiB") != std::string::npos,
           "both routes refused: the error lost the text the launchers match");
    expect(cudaGetLastError() == cudaSuccess, "both routes refused: an error was left pending");
    expect(calls.host_allocs == 0 && calls.registers == 0, "fixture: an allocation got through");
}

void test_a_refused_unregister_keeps_the_mapping() {
    calls             = {};
    void* address     = nullptr;
    refuse_unregister = true;
    {
        RegisteredHostBuffer buffer(kBytes);
        address = buffer.data();
    }
    refuse_unregister = false;
    // CUDA still holds these addresses as pinned, so nothing else may be mapped there.
    expect(calls.unmapped == nullptr && private_anonymous(address), "pages CUDA still counts as registered were unmapped");
    expect(cudaHostUnregister(address) == cudaSuccess, "fixture: the pages were no longer registered");
    (void)munmap(address, kBytes);
}
#endif

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        ninfer::DeviceContext device(0);
        const bool registers = system_registers();
        test_round_trip(device, registers);
#ifdef NINFER_TEST_LINK_WRAP
        test_a_refused_registration_falls_back(device);
        test_both_routes_refused();
#endif
#ifndef _WIN32
        if (registers) {
            test_the_context_arena_is_private_memory();
            test_a_child_process_does_not_inherit_the_pages();
#ifdef NINFER_TEST_LINK_WRAP
            test_release();
            test_an_earlier_error_does_not_refuse_the_registration();
            test_an_earlier_error_does_not_refuse_the_release();
            test_a_refused_unregister_keeps_the_mapping();
#endif
        } else {
            std::cout << "NOTE: cudaHostRegister is refused here; checked the cudaHostAlloc fallback only\n";
        }
#endif
    } catch (const std::exception& error) {
        std::cerr << "registered host buffer test failed: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "OK registered host buffer\n";
    return 0;
}
