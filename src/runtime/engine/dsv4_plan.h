#pragma once

// Written for NInfer-3090.
//
// The pure part of starting DeepSeek-V4.1-Flash: which Engine options this release serves, and the
// byte arithmetic of the expert cache and the host and device fits. No device, no artifact: the real
// numbers (record strides, free memory) are passed in, so the refusals are testable on any machine.

#include "runtime/engine/single_lane_plan.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::runtime {

inline constexpr std::string_view kDsv4Name = "DeepSeek-V4.1-Flash";
// The expert cache is pinned host RAM that holds recently routed expert records read from the artifact
// file. 8 GiB by default (about a thousand of the IQ2_XXS build's records, 2.5 layers' worth of every
// expert); --expert-cache-mib changes it.
inline constexpr std::uint64_t kDsv4DefaultExpertCacheBytes = 8ULL << 30;
// Headroom left in host RAM beside the cache for the OS, the page cache of the artifact reads and
// the Engine's own memory.
inline constexpr std::uint64_t kDsv4HostReserveBytes = 4ULL << 30;
// Device memory left free beside the weights, the forward's state and workspace (CUDA context,
// display, kernels' scratch).
inline constexpr std::uint64_t kDsv4DeviceReserveBytes = 1ULL << 30;
// The expert records' device tier is sized last, from the device memory that is free once the weights, the
// forward's state and workspace, and the KV exist: it takes what is free less this headroom (the decode graphs
// and kernel scratch allocated on first use, the CUDA context's growth, the display), up to the cap (about 1700
// records of the IQ2_XXS build at 16 GiB). Nothing is taken when less than the headroom is free.
inline constexpr std::uint64_t kDsv4ExpertVramHeadroomBytes = 2ULL << 30;
inline constexpr std::uint64_t kDsv4ExpertVramMaxBytes      = 16ULL << 30;
struct Dsv4Plan : SingleLanePlan {
    std::uint64_t expert_cache_bytes = 0;
};

// The options DeepSeek-V4.1-Flash serves; its forward also reads --engram-dir.
inline Dsv4Plan plan_dsv4_options(const EngineOptions& options) {
    return {plan_single_lane_options(options, {.model = kDsv4Name, .expert_cache = true, .engram = true}),
            options.flash_next.expert_cache_bytes.value_or(kDsv4DefaultExpertCacheBytes)};
}

// The smallest expert cache the file-backed source accepts: one call routes to up to
// min(experts, 6 * chunk) distinct experts of one layer, and every one needs a slot of the largest
// layer's record stride.
inline std::uint64_t dsv4_min_expert_cache_bytes(std::span<const std::uint64_t> record_strides, std::uint32_t experts,
                                                 std::uint32_t chunk, std::uint32_t experts_per_token) {
    std::uint64_t largest = 0;
    for (const std::uint64_t stride : record_strides) { largest = std::max(largest, stride); }
    const std::uint64_t slots = std::min<std::uint64_t>(experts, static_cast<std::uint64_t>(experts_per_token) * chunk);
    return slots * largest;
}

// The device tier of the expert records for `free_device_bytes` free once everything else is allocated.
inline std::uint64_t dsv4_expert_vram_bytes(std::uint64_t free_device_bytes) {
    return free_device_bytes > kDsv4ExpertVramHeadroomBytes ? std::min(free_device_bytes - kDsv4ExpertVramHeadroomBytes, kDsv4ExpertVramMaxBytes) : 0;
}

inline std::string dsv4_gib(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f GiB", static_cast<double>(bytes) / static_cast<double>(1ULL << 30));
    return text;
}

// Throws std::runtime_error (with what to change) when the cache is below the minimum or the host
// cannot hold it beside its reserve.
inline void check_dsv4_host_fit(std::uint64_t cache_bytes, std::uint64_t minimum_cache_bytes, std::uint64_t available_host_bytes,
                                std::string_view model = kDsv4Name) {
    if (cache_bytes < minimum_cache_bytes) {
        throw std::invalid_argument(std::string(model) + ": the expert cache (" + dsv4_gib(cache_bytes) +
                                    ") is below the " + dsv4_gib(minimum_cache_bytes) +
                                    " one forward call needs: raise --expert-cache-mib or lower --prefill-chunk");
    }
    if (cache_bytes + kDsv4HostReserveBytes > available_host_bytes) {
        throw std::runtime_error(std::string(model) + ": the expert cache (" + dsv4_gib(cache_bytes) + " of pinned RAM) and a " +
                                 dsv4_gib(kDsv4HostReserveBytes) + " reserve do not fit in the " + dsv4_gib(available_host_bytes) +
                                 " of RAM available: lower --expert-cache-mib or free memory");
    }
}

// Throws std::runtime_error when the dense weights plus the reserve do not fit in free device memory.
// (The forward's state and workspace are allocated afterwards and refused by the allocator with the
// same advice.)
inline void check_dsv4_device_fit(std::uint64_t dense_bytes, std::uint64_t free_device_bytes,
                                  std::string_view model = kDsv4Name) {
    if (dense_bytes + kDsv4DeviceReserveBytes > free_device_bytes) {
        throw std::runtime_error(std::string(model) + " does not fit in device memory: the dense weights take " + dsv4_gib(dense_bytes) +
                                 " and only " + dsv4_gib(free_device_bytes) + " is free: free VRAM and start again");
    }
}

} // namespace ninfer::runtime
