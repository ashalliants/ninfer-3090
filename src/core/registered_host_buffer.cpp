#include "core/registered_host_buffer.h"

#include <cuda_runtime_api.h>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#endif

namespace ninfer {

#ifdef _WIN32

RegisteredHostBuffer::RegisteredHostBuffer(std::size_t size_bytes) : size_(size_bytes) {
    fallback_.emplace(size_bytes);
}

RegisteredHostBuffer::~RegisteredHostBuffer() = default;

#else

namespace {

void report(std::size_t bytes, const char* what, const char* error) noexcept {
    std::fprintf(stderr, "ninfer: registered host memory (%zu bytes): %s: %s\n", bytes, what, error);
}

// An earlier call's pending error can be returned by the next runtime call, and so be taken for a refusal by it.
// Clear and report it, as PinnedHostBuffer does.
void clear_pending(std::size_t bytes) noexcept {
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess) {
        report(bytes, "cleared an unretrieved earlier CUDA error", cudaGetErrorName(pending));
    }
}

// Maps and registers `bytes` (whole pages). Null, with nothing left mapped or pending, when a step is refused.
// Nothing here throws, so no refusal can leave the mapping behind.
void* map_registered(std::size_t bytes) noexcept {
    void* mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
        report(bytes, "mmap refused, using cudaHostAlloc", std::strerror(errno));
        return nullptr;
    }
    // MADV_DONTFORK: after a fork, copy-on-write could move this process off the pages the device has pinned, and
    // the two would read different memory. No MADV_HUGEPAGE: building huge pages makes the kernel compact memory
    // while the buffer is being pinned.
    if (madvise(mapping, bytes, MADV_DONTFORK) != 0) {
        report(bytes, "madvise refused, using cudaHostAlloc", std::strerror(errno));
    } else {
        // Portable and mapped for the reasons in PinnedHostBuffer.
        const cudaError_t error = cudaHostRegister(mapping, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (error == cudaSuccess) { return mapping; }
        report(bytes, "cudaHostRegister refused, using cudaHostAlloc", cudaGetErrorName(error));
        // Not left pending: if the device is really gone, the cudaHostAlloc that follows says so.
        (void)cudaGetLastError();
    }
    (void)munmap(mapping, bytes);
    return nullptr;
}

} // namespace

RegisteredHostBuffer::RegisteredHostBuffer(std::size_t size_bytes) : size_(size_bytes) {
    clear_pending(size_bytes);
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    if (size_bytes != 0 && size_bytes <= std::numeric_limits<std::size_t>::max() - (page - 1)) {
        mapping_bytes_ = (size_bytes + page - 1) / page * page;
        mapping_       = map_registered(mapping_bytes_);
        if (mapping_ != nullptr) { return; }
    }
    fallback_.emplace(size_bytes);
}

RegisteredHostBuffer::~RegisteredHostBuffer() {
    if (mapping_ == nullptr) { return; }
    clear_pending(size_);
    const cudaError_t error = cudaHostUnregister(mapping_);
    if (error == cudaSuccess) {
        (void)munmap(mapping_, mapping_bytes_);
    } else {
        // CUDA still counts the range as pinned. If it were unmapped, a later mapping could reuse its addresses
        // while copies still went to the old pages.
        report(size_, "cudaHostUnregister failed, leaving the memory mapped", cudaGetErrorName(error));
    }
}

#endif

} // namespace ninfer
