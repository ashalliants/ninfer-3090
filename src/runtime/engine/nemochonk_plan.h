#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows dsv4_plan.h, whose single-lane option
// rules and expert-cache arithmetic it shares.
//
// The pure part of starting NemoChonk: the options version one serves, and the device memory plan (dense weights,
// the forward's state and workspace, the reserve) checked before anything is allocated. No device, no artifact: the
// byte counts are passed in, so the refusals are testable on any machine.

#include "ninfer/types.h"
#include "runtime/engine/dsv4_plan.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::runtime {

inline constexpr const char* kNemochonkName = "NemoChonk";
// The pinned RAM cache of routed-expert records read from the artifact: 8 GiB by default (about 2,570 of the
// 14,336 records of 3.3 MB); --expert-cache-mib changes it. One forward call needs every expert of a block
// (512 x 3.3 MB = 1.7 GB) once a chunk routes them all.
inline constexpr std::uint64_t kNemochonkDefaultExpertCacheBytes = 8ULL << 30;
// The largest prompt chunk one forward call takes (models/nemochonk/execution/forward.h kMaxChunk).
inline constexpr std::uint32_t kNemochonkMaxPrefillChunk = 2048;

// Throws std::invalid_argument naming the flag to change for every option NemoChonk's version one does not serve:
// the single-lane rules (plan_single_lane_options) and --engram-dir, which is DeepSeek-V4's.
inline Dsv4Plan plan_nemochonk_options(const EngineOptions& options) {
    if (!options.flash_next.engram_dir.empty()) {
        throw std::invalid_argument(std::string(kNemochonkName) + ": has no Engram layers: remove --engram-dir");
    }
    Dsv4Plan plan     = plan_single_lane_options(options, kNemochonkName, kNemochonkDefaultExpertCacheBytes);
    plan.prefill_chunk = std::min(plan.prefill_chunk, kNemochonkMaxPrefillChunk);
    return plan;
}

// The device memory NemoChonk needs before its expert tier: the dense weights, the forward's state (GDP states and
// the DSA stores, which grow with --max-context) and its workspace (which grows with --prefill-chunk), and the reserve.
struct NemochonkDeviceNeed {
    std::uint64_t dense     = 0;
    std::uint64_t state     = 0;
    std::uint64_t workspace = 0; // the forward's workspace and buffers, and the expert source's tables
    [[nodiscard]] std::uint64_t total() const noexcept { return dense + state + workspace + kDsv4DeviceReserveBytes; }
};

// Throws std::runtime_error, naming what to lower, when `need` does not fit in `free_device_bytes`.
inline void check_nemochonk_device_fit(const NemochonkDeviceNeed& need, std::uint64_t free_device_bytes) {
    if (need.total() <= free_device_bytes) { return; }
    std::string advice;
    if (need.dense + kDsv4DeviceReserveBytes > free_device_bytes) {
        advice = "the dense weights alone do not fit: free VRAM and start again";
    } else if (need.state >= need.workspace) {
        advice = "lower --max-context (the attention stores take " + dsv4_gib(need.state) + ")";
    } else {
        advice = "lower --prefill-chunk (the forward's workspace takes " + dsv4_gib(need.workspace) + ")";
    }
    throw std::runtime_error(std::string(kNemochonkName) + " does not fit in device memory: the dense weights take " + dsv4_gib(need.dense) +
                             ", the state for --max-context " + dsv4_gib(need.state) + ", the workspace " + dsv4_gib(need.workspace) +
                             " and the reserve " + dsv4_gib(kDsv4DeviceReserveBytes) + ", but only " + dsv4_gib(free_device_bytes) +
                             " is free: " + advice);
}

} // namespace ninfer::runtime
