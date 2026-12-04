// upload_pinned_ranges: the listed byte ranges of a pinned block reach the device copy, aligned or
// not, and every other device byte keeps its value.

#include "core/arena.h"
#include "core/device.h"
#include "core/pinned_upload.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        ninfer::DeviceContext device(0);
        constexpr std::size_t kBytes = 64 * 1024;
        ninfer::PinnedHostBuffer host(kBytes);
        auto* src = static_cast<std::uint8_t*>(host.data());
        for (std::size_t i = 0; i < kBytes; ++i) { src[i] = static_cast<std::uint8_t>(i * 7 + 3); }
        void* dst = nullptr;
        CUDA_CHECK(cudaMalloc(&dst, kBytes));
        CUDA_CHECK(cudaMemset(dst, 0xEE, kBytes));
        // Aligned and unaligned offsets and lengths, a 16-byte multiple, one byte, and a range longer
        // than a CTA's 256 threads cover in one pass.
        const ninfer::UploadRange ranges[] = {{0, 48}, {256, 13}, {1031, 1}, {4096, 4096 + 7}, {40000, 0}, {60001, 999}};
        ninfer::upload_pinned_ranges(dst, src, ranges, static_cast<int>(std::size(ranges)), device.stream);
        device.synchronize();
        std::vector<std::uint8_t> got(kBytes);
        CUDA_CHECK(cudaMemcpy(got.data(), dst, kBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dst));
        std::vector<bool> inside(kBytes, false);
        for (const auto& r : ranges) {
            for (std::size_t i = 0; i < r.bytes; ++i) { inside[r.offset + i] = true; }
        }
        for (std::size_t i = 0; i < kBytes; ++i) {
            const std::uint8_t want = inside[i] ? src[i] : 0xEE;
            if (got[i] != want) {
                std::cerr << "upload_pinned_ranges: byte " << i << " is " << int(got[i]) << ", want " << int(want) << '\n';
                return 1;
            }
        }
        std::cout << "OK upload_pinned_ranges\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "pinned upload test failed: " << error.what() << '\n';
        return 1;
    }
}
