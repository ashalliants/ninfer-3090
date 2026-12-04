// Adapted from Infernix a3edb450 src/core/device.cu (upload_pinned) (Apache-2.0).
// Modified for NInfer-3090: its own translation unit and NInfer's namespace.

#include "core/pinned_upload.h"

#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer {
namespace {

__global__ void upload_pinned_kernel(void* __restrict__ dst, const void* __restrict__ src, std::size_t bytes) {
    const std::size_t thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool vectors = (reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) % 16 == 0;
    const std::size_t head = vectors ? bytes / 16 : 0;
    for (std::size_t i = thread; i < head; i += stride) {
        static_cast<uint4*>(dst)[i] = static_cast<const uint4*>(src)[i];
    }
    for (std::size_t i = head * 16 + thread; i < bytes; i += stride) {
        static_cast<unsigned char*>(dst)[i] = static_cast<const unsigned char*>(src)[i];
    }
}

struct Ranges {
    UploadRange range[kMaxUploadRanges];
};

// CTA r copies range r.
__global__ void upload_ranges_kernel(unsigned char* __restrict__ dst, const unsigned char* __restrict__ src, Ranges ranges) {
    const UploadRange r = ranges.range[blockIdx.x];
    const bool vectors  = ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | r.offset) % 16) == 0;
    const std::size_t head = vectors ? r.bytes / 16 : 0;
    for (std::size_t i = threadIdx.x; i < head; i += blockDim.x) {
        reinterpret_cast<uint4*>(dst + r.offset)[i] = reinterpret_cast<const uint4*>(src + r.offset)[i];
    }
    for (std::size_t i = head * 16 + threadIdx.x; i < r.bytes; i += blockDim.x) { dst[r.offset + i] = src[r.offset + i]; }
}

} // namespace

void upload_pinned_ranges(void* device_base, const void* pinned_base, const UploadRange* ranges, int count,
                          cudaStream_t stream) {
    if (count < 0 || count > kMaxUploadRanges) { throw std::invalid_argument("upload_pinned_ranges: 0 to 32 ranges"); }
    Ranges packed{};
    int n = 0;
    for (int i = 0; i < count; ++i) {
        if (ranges[i].bytes > 0) { packed.range[n++] = ranges[i]; }
    }
    if (n == 0) { return; }
    upload_ranges_kernel<<<static_cast<unsigned int>(n), 256, 0, stream>>>(
        static_cast<unsigned char*>(device_base), static_cast<const unsigned char*>(pinned_base), packed);
    CUDA_CHECK(cudaGetLastError());
}

void upload_pinned(void* device_dst, const void* pinned_src, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) { return; }
    static const bool unified = [] {
        int device = 0, value = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrUnifiedAddressing, device));
        return value != 0;
    }();
    if (!unified) { throw std::runtime_error("upload_pinned needs unified addressing"); }
    constexpr int kThreads = 256;
    // One 16-byte load per thread: every load of a call is in flight at once.
    const std::size_t blocks = std::min<std::size_t>((bytes / 16 + kThreads) / kThreads + 1, 64);
    upload_pinned_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(device_dst, pinned_src, bytes);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
