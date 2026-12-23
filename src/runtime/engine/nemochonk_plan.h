#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows dsv4_plan.h, whose single-lane option
// rules and expert-cache arithmetic it shares.
//
// The pure part of starting NemoChonk: the options it serves (one to kNemochonkMaxLanes lanes, --max-concurrency),
// and the device memory plan (dense weights, every lane's state, the lanes' prefix-reuse checkpoints, the forward's
// workspace, the reserve) checked before anything is allocated. No device, no artifact: the byte counts are passed
// in, so the refusals are testable on any machine.

#include "models/nemochonk/execution/expert_placement.h"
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

// Resident expert mode (models/nemochonk/execution/resident_experts.h): every routed-expert record addressable from the
// device at once, the hottest in device frames and the rest in pinned RAM slots, so no expert id goes to the host
// during a forward call and decode rounds run as CUDA graphs. Fully resident, it pins RAM for every record no frame
// holds (about 33 GiB with 11 GiB of frames). When less RAM is available it is partial: it pins what fits less the
// headroom, and the coldest records stay in the artifact file, faulted in by the device when a call routes one. A
// pin the OS refuses part way (Windows locks only about its free memory less 7-10 GB) keeps what it got, less the
// headroom, the same way. Below ExpertPlacement::min_partial_slots the file-backed cache (FileExpertSource) serves
// the experts, synchronizing once per MoE block.
//
// NINFER_NEMOCHONK_EXPERTS picks the mode: auto (the default: resident, partial if need be, when the RAM allows it),
// resident (refused when not even a partial placement fits), file.
inline constexpr const char* kNemochonkExpertModeEnv = "NINFER_NEMOCHONK_EXPERTS";
enum class NemochonkExpertMode : std::uint8_t { Auto, Resident, File };
// RAM slots beyond one per record outside the frames: room for records leaving the frames (demotions) while the
// records taking their frames are still being copied. The moves run at about half this a call
// (ResidentExpertOptions: 256 keeps up with its 128 moves).
inline constexpr std::uint32_t kNemochonkSpareSlots = 256;
// Device memory one captured call graph is planned at (ForwardLimits::graphs() of them).
inline constexpr std::uint64_t kNemochonkGraphBytes = 16ULL << 20;
// VRAM left free once the expert frames are allocated, for the desktop and the driver: serving takes about 200 MiB more after
// that (graphs, kernel scratch; the checkpoints are counted apart), so about 1 GiB really stays free.
inline constexpr std::uint64_t kNemochonkExpertVramHeadroomBytes = 1536ULL << 20;
[[nodiscard]] inline std::uint64_t nemochonk_expert_vram_bytes(std::uint64_t free_device_bytes) noexcept {
    return free_device_bytes > kNemochonkExpertVramHeadroomBytes
               ? std::min(free_device_bytes - kNemochonkExpertVramHeadroomBytes, kDsv4ExpertVramMaxBytes) : 0;
}
// RAM left free beside the pinned records unless --ram-headroom-mib says otherwise (the OS, the artifact's page cache
// for the load, the Engine itself).
inline constexpr std::uint64_t kNemochonkResidentHeadroomBytes = kDsv4HostReserveBytes;

// --spec mtp --draft-tokens N: the most drafts a decode round verifies after each lane's last token (the forward's
// limit: models/nemochonk/execution/forward.h, kMaxDrafts).
inline constexpr std::uint32_t kNemochonkMaxDrafts = 4;
// The drafts a server takes when --spec is not given: 2 when it serves one request at a time, none otherwise. Only a lone
// request drafts, and the loaded MTP layer costs expert frames whether or not it does, so several lanes lose by it.
[[nodiscard]] inline constexpr std::uint32_t nemochonk_default_drafts(std::uint32_t lanes) noexcept { return lanes == 1 ? 2U : 0U; }

struct NemochonkPlan : Dsv4Plan {
    std::uint32_t lanes = 1;
    std::uint32_t drafts = 0; // --spec mtp: drafts a round (0: no speculation)
    bool drafts_by_default = false; // nobody asked for them: dropped where nemochonk_keep_default_drafts says so
    // Resident mode's RAM headroom (--ram-headroom-mib).
    std::uint64_t ram_headroom_bytes = kNemochonkResidentHeadroomBytes;
};

// Parses NINFER_NEMOCHONK_EXPERTS (null or empty: auto). Throws std::invalid_argument naming it for any other value.
inline NemochonkExpertMode parse_nemochonk_expert_mode(const char* value) {
    const std::string v = value != nullptr ? value : "";
    if (v.empty() || v == "auto") { return NemochonkExpertMode::Auto; }
    if (v == "resident") { return NemochonkExpertMode::Resident; }
    if (v == "file") { return NemochonkExpertMode::File; }
    throw std::invalid_argument(std::string(kNemochonkName) + ": " + kNemochonkExpertModeEnv + " must be auto, resident or file, not '" + v + "'");
}

// What resident mode takes for `keys` records of `slot_bytes` with `frames` of them in device frames.
struct NemochonkResidentFit {
    std::uint64_t records_bytes   = 0; // every record
    std::uint32_t frames          = 0; // records in device frames (at most every record)
    std::uint64_t frame_bytes     = 0;
    std::uint32_t slots           = 0; // RAM slots: every other record, plus the spare ones
    std::uint64_t pinned_bytes    = 0;
    std::uint64_t available_bytes = 0; // physical RAM available now
    std::uint64_t headroom_bytes  = 0;
    // A partial placement when the full one does not fit: the slots that fit in the available RAM less the headroom,
    // or 0 when that is below min_partial_slots (or the caller allows no partial placement).
    std::uint32_t partial_slots     = 0;
    std::uint32_t min_partial_slots = 0;
    // A home in RAM for every record, with the frames as a cache of them (ResidentExperts' inclusive placement).
    // All but max_homeless records may do, which then stay in frames. 0: it does not fit.
    std::uint32_t inclusive_slots = 0;
    std::uint64_t inclusive_bytes = 0;
    [[nodiscard]] bool fits_inclusive() const noexcept { return inclusive_slots != 0; }
    [[nodiscard]] bool fits() const noexcept { return pinned_bytes + headroom_bytes <= available_bytes; }
    [[nodiscard]] bool fits_partial() const noexcept { return !fits() && partial_slots != 0; }
};

// `min_partial_slots`: ExpertPlacement::min_partial_slots for the options in use; 0 considers no partial placement.
// `block_experts`: one MoE block's experts, the fewest frames an inclusive placement takes; 0 considers none.
[[nodiscard]] inline NemochonkResidentFit nemochonk_resident_fit(std::uint32_t keys, std::uint64_t slot_bytes, std::uint64_t frame_budget_bytes,
                                                                 std::uint64_t available_bytes, std::uint64_t headroom_bytes,
                                                                 std::uint32_t min_partial_slots = 0, std::uint32_t block_experts = 0) noexcept {
    NemochonkResidentFit fit;
    fit.records_bytes   = std::uint64_t(keys) * slot_bytes;
    fit.frames          = slot_bytes == 0 ? 0 : static_cast<std::uint32_t>(std::min<std::uint64_t>(keys, frame_budget_bytes / slot_bytes));
    fit.frame_bytes     = std::uint64_t(fit.frames) * slot_bytes;
    const std::uint32_t outside = keys - fit.frames;
    fit.slots           = outside + (outside != 0 ? kNemochonkSpareSlots : 0); // ExpertPlacement::slots_needed
    fit.pinned_bytes    = std::uint64_t(fit.slots) * slot_bytes;
    fit.available_bytes = available_bytes;
    fit.headroom_bytes  = headroom_bytes;
    fit.min_partial_slots = min_partial_slots;
    if (block_experts != 0 && slot_bytes != 0 && fit.frames >= block_experts && fit.frames < keys && available_bytes > headroom_bytes) {
        const auto homes = static_cast<std::uint32_t>(std::min<std::uint64_t>(keys, (available_bytes - headroom_bytes) / slot_bytes));
        if (keys - homes <= models::nemochonk::ExpertPlacement::max_homeless(fit.frames, block_experts)) {
            fit.inclusive_slots = homes;
            fit.inclusive_bytes = std::uint64_t(homes) * slot_bytes;
        }
    }
    if (min_partial_slots != 0 && slot_bytes != 0 && !fit.fits()) {
        const std::uint64_t room = available_bytes > headroom_bytes ? (available_bytes - headroom_bytes) / slot_bytes : 0;
        const auto slots         = static_cast<std::uint32_t>(std::min<std::uint64_t>(room, fit.slots));
        fit.partial_slots        = slots >= min_partial_slots ? slots : 0;
    }
    return fit;
}

// The device memory the expert frames can take, estimated before anything is allocated: what is free now less the
// weights, the lanes' state and checkpoints, the forward's workspace and `extra_bytes` (resident mode's tables and
// decode graphs), less the expert tier's headroom (dsv4_expert_vram_bytes, as the file-backed tier is sized).
[[nodiscard]] inline std::uint64_t nemochonk_expert_vram_estimate(std::uint64_t free_device_bytes, std::uint64_t dense, std::uint64_t state,
                                                                  std::uint64_t checkpoints, std::uint64_t workspace, std::uint64_t extra_bytes) noexcept {
    const std::uint64_t used = dense + state + checkpoints + workspace + extra_bytes;
    return nemochonk_expert_vram_bytes(free_device_bytes > used ? free_device_bytes - used : 0);
}

struct NemochonkExpertChoice {
    bool resident = false;
    bool inclusive = false;      // resident: a home in RAM for every record
    std::uint32_t max_slots = 0; // resident: the RAM slots to pin (0: every record outside the frames)
    std::string reason;          // for the startup log
};

// Picks the expert mode. Throws std::runtime_error, naming NINFER_NEMOCHONK_EXPERTS, --ram-headroom-mib and the memory
// numbers, when resident mode is forced and does not fit.
inline NemochonkExpertChoice choose_nemochonk_expert_mode(NemochonkExpertMode mode, const NemochonkResidentFit& fit) {
    const std::string numbers = "every record " + dsv4_gib(fit.records_bytes) + ", " + std::to_string(fit.frames) + " in VRAM (" +
                                dsv4_gib(fit.frame_bytes) + "), " + dsv4_gib(fit.pinned_bytes) + " of pinned RAM for the rest, " +
                                dsv4_gib(fit.headroom_bytes) + " RAM headroom, " + dsv4_gib(fit.available_bytes) + " of RAM available";
    if (mode == NemochonkExpertMode::File) {
        return {false, false, 0, std::string("file-backed (") + kNemochonkExpertModeEnv + "=file)"};
    }
    if (fit.fits_inclusive()) {
        return {true, true, fit.inclusive_slots,
                "resident, " + (fit.inclusive_bytes == fit.records_bytes ? std::string("every record") : std::to_string(fit.inclusive_slots) + " records") + " in pinned RAM (" +
                    dsv4_gib(fit.inclusive_bytes) + "), " + std::to_string(fit.frames) + " cached in VRAM (" +
                    dsv4_gib(fit.frame_bytes) + "), " + dsv4_gib(fit.headroom_bytes) + " RAM headroom, " + dsv4_gib(fit.available_bytes) +
                    " of RAM available" + (mode == NemochonkExpertMode::Resident ? "; forced" : "")};
    }
    if (fit.fits()) {
        return {true, false, 0, std::string("resident (") + numbers + (mode == NemochonkExpertMode::Resident ? "; forced" : "") + ")"};
    }
    if (fit.fits_partial()) {
        return {true, false, fit.partial_slots,
                "resident, partial: " + dsv4_gib(std::uint64_t(fit.partial_slots) * (fit.slots == 0 ? 0 : fit.pinned_bytes / fit.slots)) +
                    " of pinned RAM, the rest read from the artifact file when routed (" + numbers +
                    (mode == NemochonkExpertMode::Resident ? "; forced" : "") + ")"};
    }
    if (mode == NemochonkExpertMode::Resident) {
        throw std::runtime_error(std::string(kNemochonkName) + ": " + kNemochonkExpertModeEnv + "=resident does not fit: " + numbers +
                                 ". Free RAM, lower --ram-headroom-mib, or unset " + kNemochonkExpertModeEnv +
                                 " to read the experts from the artifact file instead");
    }
    return {false, false, 0, "file-backed: resident mode does not fit, not even partially (" + numbers + ")"};
}

// Throws std::invalid_argument naming the flag to change for every option NemoChonk does not serve: more than
// kNemochonkMaxLanes lanes, speculation other than its own MTP layer (--spec mtp, --draft-tokens 1 to
// kNemochonkMaxDrafts), the single-lane route's other rules (plan_single_lane_options: no context cache or store, no
// vision, ...) and --engram-dir, which is DeepSeek-V4's. With more than one lane the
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
    std::uint32_t drafts = 0;
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        drafts = options.speculative.draft_tokens;
        if (drafts < 1 || drafts > kNemochonkMaxDrafts) {
            refuse("drafts 1 to " + std::to_string(kNemochonkMaxDrafts) + " tokens a round with --spec mtp: set --draft-tokens 1 to " +
                   std::to_string(kNemochonkMaxDrafts));
        }
        if (options.speculative.ngram_draft_tokens != 0) { refuse("does not draft n-gram copies: remove --ngram-draft-tokens"); }
        if (options.speculative.mtp_batch_drafts_given || options.speculative.mtp_batch_drafts_off || !options.speculative.mtp_batch_drafts.empty()) {
            refuse("measures by itself how many requests at once drafting pays for: remove --mtp-batch-drafts");
        }
    } else if (options.speculative.backend != SpeculativeBackend::None) {
        refuse("drafts with its own MTP layer only: use --spec mtp, or remove --spec");
    } else if (options.speculative.draft_tokens != 0) {
        refuse("--draft-tokens sets the MTP drafts and needs --spec mtp");
    }
    EngineOptions single  = options;
    single.max_concurrency = 1; // the lanes are checked above; the rest are the single-lane route's rules
    single.speculative     = SpeculativeOptions{}; // checked above
    // --ram-headroom-mib is resident expert mode's RAM headroom.
    single.flash_next.ram_headroom_bytes     = FlashNextOptions{}.ram_headroom_bytes;
    single.flash_next.ram_headroom_bytes_set = false;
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
    plan.drafts                  = drafts;
    plan.drafts_by_default       = drafts != 0 && options.speculative.backend_by_default;
    if (options.flash_next.ram_headroom_bytes_set || options.flash_next.ram_headroom_bytes != FlashNextOptions{}.ram_headroom_bytes) {
        plan.ram_headroom_bytes = options.flash_next.ram_headroom_bytes;
    }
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

// Whether drafts nobody asked for stay on, from the startup plan that includes the MTP layer: only when every expert
// record, the MTP bank's too, has a home in RAM (otherwise the bank pushes other records out to VRAM or the artifact
// file) and the device memory holds it all (0 free bytes: not known).
[[nodiscard]] inline bool nemochonk_keep_default_drafts(const NemochonkExpertChoice& choice, const NemochonkDeviceNeed& need,
                                                        std::uint64_t free_device_bytes) noexcept {
    return choice.resident && choice.inclusive && (free_device_bytes == 0 || need.total() <= free_device_bytes);
}

// Runs `start(plan, default_drafting, dropped)`. Drafts nobody asked for must not fail a start: once `start` has set
// `default_drafting` (its plan kept them), any exception runs it once more without them, with why in `dropped`. That
// second failure, and every failure without default drafts, reaches the caller.
template <class Start>
auto start_nemochonk(const NemochonkPlan& plan, Start&& start) {
    bool default_drafting = false;
    std::string dropped;
    try {
        return start(plan, default_drafting, dropped);
    } catch (const std::exception& error) {
        if (!default_drafting) { throw; }
        dropped = std::string("it failed with the layer loaded (") + error.what() + ")";
    }
    NemochonkPlan plain = plan;
    plain.drafts        = 0;
    default_drafting    = false;
    return start(plain, default_drafting, dropped);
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

// The same check once the coded matrices are read: `fallback` more bytes of dense weights stay BF16, a value of theirs
// being outside the code (models/nemochonk/model.h, FallbackCheck).
inline void check_nemochonk_fallback_fit(NemochonkDeviceNeed need, std::uint64_t fallback, std::uint64_t free_device_bytes) {
    need.dense += fallback;
    check_nemochonk_device_fit(need, free_device_bytes);
}

} // namespace ninfer::runtime
