#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows dsv4_plan.h, whose single-lane option
// rules and expert-cache arithmetic it shares.
//
// The pure part of starting NemoChonk: the options it serves (one to kNemochonkMaxLanes lanes, --max-concurrency),
// and the device memory plan (dense weights, every lane's state, the lanes' prefix-reuse checkpoints, the forward's
// workspace, the reserve) checked before anything is allocated. No device, no artifact: the byte counts are passed
// in, so the refusals are testable on any machine.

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
// The most lanes (requests served at once, --max-concurrency; the forward's slots, forward.h kMaxSlots).
inline constexpr std::uint32_t kNemochonkMaxLanes = 8;
// The lanes ninfer-serve gives NemoChonk when --max-concurrency is not given: several agent sessions at once (each
// lane's state is about 0.1 GB at the default 8,192-token context; the memory plan names the flag when they do not fit).
inline constexpr std::uint32_t kNemochonkDefaultLanes = 4;
// The prefix-reuse checkpoints each lane keeps (dsv4::ProgramOptions::checkpoints_per_lane). Each is one lane's GDP
// states (about 28 MB): the one at the last prompt's end less its last token serves a follow-up turn whose template
// drops the reply's reasoning, the older one a retry or an edit of the turn before.
inline constexpr std::uint32_t kNemochonkCheckpointsPerLane = 2;

struct NemochonkPlan : Dsv4Plan {
    std::uint32_t lanes = 1;
};

// Throws std::invalid_argument naming the flag to change for every option NemoChonk does not serve: more than
// kNemochonkMaxLanes lanes, the single-lane route's other rules (plan_single_lane_options: no speculation, no
// context cache or store, no vision, ...) and --engram-dir, which is DeepSeek-V4's. With more than one lane the
// prefill pacing between lanes (--prefill-stall-budget-ms, --prefill-decode-share, --prefill-order) is served: the
// Engine interleaves one lane's prefill steps with the other lanes' decode rounds and the Program honours its step
// cap. Pausing a prefill for the queue (--prefill-yield-remaining-ms) is not: NemoChonk never pauses a request.
inline NemochonkPlan plan_nemochonk_options(const EngineOptions& options) {
    const auto refuse = [](const std::string& why) { throw std::invalid_argument(std::string(kNemochonkName) + ": " + why); };
    if (!options.flash_next.engram_dir.empty()) { refuse("has no Engram layers: remove --engram-dir"); }
    if (options.max_concurrency < 1 || options.max_concurrency > kNemochonkMaxLanes) {
        refuse("serves 1 to " + std::to_string(kNemochonkMaxLanes) + " requests at once: set --max-concurrency between 1 and " +
               std::to_string(kNemochonkMaxLanes) + "; further requests wait in the queue");
    }
    EngineOptions single  = options;
    single.max_concurrency = 1; // the lanes are checked above; the rest are the single-lane route's rules
    if (options.max_concurrency > 1) {
        if (options.prefill_schedule.yield_remaining_ms != 0) {
            refuse("never pauses a request, so a prefill cannot yield to the queue: remove --prefill-yield-remaining-ms");
        }
        const PrefillScheduleOptions defaults{};
        single.prefill_schedule.stall_budget_ms      = defaults.stall_budget_ms;
        single.prefill_schedule.decode_share_percent = defaults.decode_share_percent;
        single.prefill_schedule.order                = defaults.order;
    }
    NemochonkPlan plan;
    static_cast<Dsv4Plan&>(plan) = plan_single_lane_options(single, kNemochonkName, kNemochonkDefaultExpertCacheBytes);
    plan.prefill_chunk           = std::min(plan.prefill_chunk, kNemochonkMaxPrefillChunk);
    plan.lanes                   = options.max_concurrency;
    return plan;
}

// The device memory NemoChonk needs before its expert tier: the dense weights, every lane's state (GDP states and the
// DSA stores, which grow with --max-context, times --max-concurrency) and its prefix-reuse checkpoints, the forward's
// workspace (which grows with --prefill-chunk), and the reserve.
struct NemochonkDeviceNeed {
    std::uint64_t dense       = 0;
    std::uint64_t state       = 0; // every lane's
    std::uint64_t checkpoints = 0; // every lane's
    std::uint64_t workspace   = 0; // the forward's workspace and buffers, and the expert source's tables
    std::uint32_t lanes       = 1;
    [[nodiscard]] std::uint64_t total() const noexcept { return dense + state + checkpoints + workspace + kDsv4DeviceReserveBytes; }
};

// The need for `lanes` lanes: `state` is the forward's state for all of them (forward_bytes(...).state), `checkpoint`
// one lane's checkpoint (forward_bytes(...).checkpoint), of which each lane keeps kNemochonkCheckpointsPerLane.
[[nodiscard]] inline NemochonkDeviceNeed nemochonk_device_need(std::uint64_t dense, std::uint64_t state, std::uint64_t checkpoint,
                                                               std::uint64_t workspace, std::uint32_t lanes) noexcept {
    return {.dense       = dense,
            .state       = state,
            .checkpoints = checkpoint * kNemochonkCheckpointsPerLane * lanes,
            .workspace   = workspace,
            .lanes       = lanes};
}

// Throws std::runtime_error, naming what to lower, when `need` does not fit in `free_device_bytes`.
inline void check_nemochonk_device_fit(const NemochonkDeviceNeed& need, std::uint64_t free_device_bytes) {
    if (need.total() <= free_device_bytes) { return; }
    std::string advice;
    const std::uint64_t lane_bytes = need.state + need.checkpoints;
    const std::string lanes        = std::to_string(need.lanes) + (need.lanes == 1 ? " lane" : " lanes");
    if (need.dense + kDsv4DeviceReserveBytes > free_device_bytes) {
        advice = "the dense weights alone do not fit: free VRAM and start again";
    } else if (lane_bytes >= need.workspace) {
        advice = need.lanes > 1 ? "lower --max-context or --max-concurrency (the " + lanes + "' attention stores and states take " + dsv4_gib(lane_bytes) + ")"
                                : "lower --max-context (the attention stores take " + dsv4_gib(lane_bytes) + ")";
    } else {
        advice = "lower --prefill-chunk (the forward's workspace takes " + dsv4_gib(need.workspace) + ")";
    }
    throw std::runtime_error(std::string(kNemochonkName) + " does not fit in device memory: the dense weights take " + dsv4_gib(need.dense) +
                             ", the state of " + lanes + " at --max-context " + dsv4_gib(lane_bytes) + ", the workspace " +
                             dsv4_gib(need.workspace) + " and the reserve " + dsv4_gib(kDsv4DeviceReserveBytes) + ", but only " +
                             dsv4_gib(free_device_bytes) + " is free: " + advice);
}

} // namespace ninfer::runtime
