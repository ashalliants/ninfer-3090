#pragma once

#include "core/arena.h"

#include <cstddef>
#include <optional>

namespace ninfer {

// Pinned Host memory for a large backing that lives as long as the process. On Linux it is private anonymous memory
// registered with cudaHostRegister rather than cudaHostAlloc's shared (/dev/zero) pages: the kernel's memory
// compaction skips pinned anonymous pages, but keeps unmapping pinned shared ones and failing to move them.
//
// CUDA gives registered memory a device address of its own. cudaMemcpy* takes the Host address as for any pinned
// memory; a kernel must read the memory through cudaHostGetDevicePointer. Code that needs one address for both
// (require_identity_mapped) uses PinnedHostBuffer.
//
// Where registration is refused, and always on Windows, this is a PinnedHostBuffer, with its errors.
class RegisteredHostBuffer {
public:
    explicit RegisteredHostBuffer(std::size_t size_bytes);
    ~RegisteredHostBuffer();

    RegisteredHostBuffer(const RegisteredHostBuffer&)            = delete;
    RegisteredHostBuffer& operator=(const RegisteredHostBuffer&) = delete;

    [[nodiscard]] void* data() const noexcept { return fallback_ ? fallback_->data() : mapping_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    // False when the memory came from PinnedHostBuffer.
    [[nodiscard]] bool registered() const noexcept { return !fallback_; }

private:
    void* mapping_             = nullptr;
    std::size_t mapping_bytes_ = 0; // whole pages
    std::size_t size_          = 0;
    std::optional<PinnedHostBuffer> fallback_;
};

} // namespace ninfer
