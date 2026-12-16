// Adapted from Infernix a3edb450 src/models/qwen4_exp/memory_plan.cpp (Apache-2.0).
// Modified for NInfer-3090: full mode (every expert pinned in RAM) by default; the SSD tier is not ported, so a ledger that cannot hold every expert refuses to start.
// Partial RAM residency's slot pool (plan_partial_ram) and the WDDM page-lock cap are NInfer-3090's.
// kv_growth_frames is Infernix's grow_kv arithmetic (program_impl.h) as a pure function.

#include "models/qwen4_exp/memory_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

std::uint64_t with_lock_overhead(std::uint64_t pinned, double fraction) {
    return pinned + static_cast<std::uint64_t>(std::ceil(static_cast<double>(pinned) * fraction));
}

std::uint64_t saturating_sub(std::uint64_t a, std::uint64_t b) { return a > b ? a - b : 0; }

double gib(std::uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(kLedgerGiB); }

} // namespace

HostMemoryLedger plan_host_memory(const HostMemorySnapshot& snapshot, const HostMemoryDemand& demand) {
    HostMemoryLedger out;
    out.snapshot = snapshot;
    out.demand   = demand;
    const std::uint64_t pinned_other =
        with_lock_overhead(demand.other_pinned + demand.later_pinned + demand.context_cache, demand.lock_overhead);
    out.planned   = pinned_other + demand.pageable + demand.load_staging + demand.process_growth;
    out.full_need = with_lock_overhead(demand.expert_banks, demand.lock_overhead) + demand.full_margin;
    // Physical memory: the reserve and everything planned come first.
    std::uint64_t room = saturating_sub(snapshot.available_physical, demand.reserve + out.planned);
    // Commit: every pin and the process's growth are committed too, and the reserve must survive.
    const std::uint64_t commit_room = saturating_sub(snapshot.available_commit, demand.reserve + out.planned);
    if (commit_room < room) {
        room               = commit_room;
        out.commit_limited = true;
    }
    out.expert_ram = std::min(room, out.full_need);
    out.fits       = out.expert_ram >= out.full_need;
    if (out.fits) { out.commit_limited = false; }
    // A finite Linux RLIMIT_MEMLOCK bounds every pinned byte, whatever memory is free.
    // The load staging is pinned too but freed before the later pins are made, so the peak is the larger of the two.
    out.pinned_total = demand.expert_banks + demand.other_pinned + demand.context_cache +
                       std::max(demand.later_pinned, demand.load_staging);
    if (snapshot.lock_limit && out.pinned_total > *snapshot.lock_limit) {
        out.lock_limited = true;
        // Advisory: cudaHostAlloc, not this estimate, is the real test, exactly as the Windows WDDM
        // pin_cap already only warns (memory_plan.h's PartialRamDemand::pin_cap). A pin that
        // genuinely cannot be made still fails loudly where it is made, never silently on unlocked
        // memory: cudaHostAlloc has no partial-success return.
        if (!demand.lock_limit_advisory) { out.fits = false; }
    }
    return out;
}

namespace {

// plan_partial_ram's slots and bytes for `vram` VRAM-only experts taken from `order`.
void partial_slots(const PartialRamDemand& d, std::span<const std::uint32_t> order, std::uint32_t vram,
                   PartialRamPlan& out) {
    const std::uint32_t layers = static_cast<std::uint32_t>(d.strides.size());
    std::vector<std::uint32_t> in_vram(layers, 0);
    out.vram_keys.assign(order.begin(), order.begin() + vram);
    for (const std::uint32_t key : out.vram_keys) { ++in_vram[key / d.experts]; }
    out.slots.assign(layers, 0);
    out.bytes = 0;
    for (std::uint32_t l = 0; l < layers; ++l) {
        out.slots[l] = std::min(d.experts, d.experts - in_vram[l] + d.spares_per_layer);
        out.bytes += static_cast<std::uint64_t>(out.slots[l]) * d.strides[l];
    }
}

} // namespace

std::uint64_t wddm_pin_cap(std::uint64_t total_physical) noexcept {
    return saturating_sub(total_physical / 2, 8 * kLedgerGiB);
}

PartialRamPlan plan_partial_ram(const PartialRamDemand& d) {
    if (d.experts == 0 || d.strides.empty() || d.frame_bytes == 0) {
        throw std::invalid_argument("partial RAM residency: no experts, banks or frames");
    }
    const std::uint32_t layers = static_cast<std::uint32_t>(d.strides.size());
    const std::uint32_t keys   = layers * d.experts;
    // The ranking, then every layer's experts in turn, each key once.
    std::vector<std::uint32_t> order;
    order.reserve(keys);
    std::vector<std::uint8_t> taken(keys, 0);
    const auto take = [&](std::uint32_t key) {
        if (key < keys && !taken[key]) {
            taken[key] = 1;
            order.push_back(key);
        }
    };
    for (const std::uint32_t key : d.ranked) { take(key); }
    for (std::uint32_t e = 0; e < d.experts; ++e) {
        for (std::uint32_t l = 0; l < layers; ++l) { take(l * d.experts + e); }
    }
    const auto margin = static_cast<std::uint32_t>((d.margin_bytes + d.frame_bytes - 1) / d.frame_bytes);
    const auto vram_for = [&](std::uint64_t frames) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(keys, frames > margin ? frames - margin : 0));
    };
    PartialRamPlan out;
    partial_slots(d, order, vram_for(d.frames), out);
    if (!d.pin_cap || out.bytes + d.other_pinned <= *d.pin_cap) { return out; }
    // The fewest frames whose pool fits the cap (the pool shrinks as frames grow), if any does.
    const auto fits = [&](std::uint64_t frames) {
        PartialRamPlan probe;
        partial_slots(d, order, vram_for(frames), probe);
        return probe.bytes + d.other_pinned <= *d.pin_cap;
    };
    std::uint64_t low = d.frames, high = static_cast<std::uint64_t>(keys) + margin;
    if (fits(high)) {
        while (high - low > 1) {
            const std::uint64_t mid = low + (high - low) / 2;
            (fits(mid) ? high : low) = mid;
        }
        out.frames_needed = static_cast<std::uint32_t>(high);
    }
    char line[800];
    const int used = std::snprintf(
        line, sizeof(line),
        "--partial-ram-residency pins %.1f GiB (%.1f GiB of expert slots for %u VRAM frames, %.1f GiB of "
        "other pins), above the %.1f GiB (half the RAM less 8 GiB) that Windows lets one process register "
        "with cudaHostRegister; NInfer pins with cudaHostAlloc, which may still succeed. If startup fails to "
        "pin: ",
        gib(out.bytes + d.other_pinned), gib(out.bytes), d.frames, gib(d.other_pinned), gib(*d.pin_cap));
    std::string advice;
    if (out.frames_needed == 0) {
        advice = "no expert cache size fits; use a smaller pack or a machine with more RAM";
    } else {
        const std::uint64_t extra = (static_cast<std::uint64_t>(out.frames_needed) - d.frames) * d.frame_bytes;
        const std::uint64_t cache_mib =
            (static_cast<std::uint64_t>(out.frames_needed) * d.frame_bytes + kLedgerMiB - 1) / kLedgerMiB;
        if (d.cache_limited) {
            advice = "the expert cache needs " + std::to_string(out.frames_needed) +
                     " frames: start with --expert-cache-mib " + std::to_string(cache_mib) + " or more";
        } else if (extra <= d.headroom) {
            advice = "the expert cache needs " + std::to_string(out.frames_needed) +
                     " frames: start with --vram-headroom-mib " + std::to_string((d.headroom - extra) / kLedgerMiB) +
                     " or less, or free VRAM";
        } else {
            advice = "the expert cache needs " + std::to_string(out.frames_needed) + " frames (" +
                     std::to_string(cache_mib) + " MiB), more than this GPU has free; free VRAM or use a smaller pack";
        }
    }
    const std::size_t prefix = used > 0 ? std::min<std::size_t>(static_cast<std::size_t>(used), sizeof(line) - 1) : 0;
    out.cap_warning          = std::string(line, prefix) + advice;
    return out;
}

HotEmbeddingPlan plan_hot_embedding(std::uint64_t vocab, std::uint64_t hidden, std::uint32_t hot_rows,
                                    QType format) {
    if (hot_rows == 0) { return {}; }
    if (hot_rows > vocab) {
        throw std::invalid_argument("--hot-embedding-rows " + std::to_string(hot_rows) + " exceeds the model's " +
                                    std::to_string(vocab) + " embedding rows: use at most " + std::to_string(vocab));
    }
    std::uint64_t block_values = 256;
    std::uint64_t block_bytes  = 0;
    if (format == QType::GGML_IQ4_XS) {
        block_bytes = 136;
    } else if (format == QType::GGML_Q6_K) {
        block_bytes = 210;
    } else if (format == QType::GGML_Q8_0) {
        block_values = 32;
        block_bytes  = 34;
    } else {
        throw std::invalid_argument("--hot-embedding-rows needs IQ4_XS, Q6_K or Q8_0 embedding rows");
    }
    if (hidden == 0 || hidden % block_values != 0) {
        throw std::invalid_argument("--hot-embedding-rows needs embedding rows of whole " +
                                    std::to_string(block_values) + "-value blocks");
    }
    HotEmbeddingPlan out;
    out.row_bytes = hidden / block_values * block_bytes;
    out.table     = vocab * out.row_bytes;
    out.hot       = static_cast<std::uint64_t>(hot_rows) * out.row_bytes;
    return out;
}

void require_hot_embedding_format(QType embedding, std::uint32_t hot_rows) {
    if (hot_rows != 0 && embedding != QType::GGML_IQ4_XS && embedding != QType::GGML_Q6_K &&
        embedding != QType::GGML_Q8_0) {
        throw std::invalid_argument("--hot-embedding-rows needs a GGML IQ4_XS, Q6_K or Q8_0 token embedding; this model's is " +
                                    std::string(embedding == QType::GGML_IQ3_S ? "ggml_iq3_s" : "another format") +
                                    " (start without --hot-embedding-rows)");
    }
}

void plan_pinned_weights(HostMemoryDemand& demand, std::uint64_t pinned_block, const HotEmbeddingPlan& hot) {
    if (pinned_block < hot.table) {
        throw std::logic_error("qwen4exp: the pinned block is smaller than the embedding it holds");
    }
    demand.expert_banks = pinned_block - hot.table;
    demand.other_pinned = hot.table;
}

std::uint64_t fit_ngram_ram(const HostMemorySnapshot& snapshot, const HostMemoryDemand& demand, std::uint64_t requested,
                            std::uint64_t margin) {
    if (requested == 0) { return 0; }
    const HostMemoryLedger with = plan_host_memory(snapshot, demand);
    if (!with.fits) { return 0; }
    const std::uint64_t floor_bytes = demand.reserve + with.planned + with.full_need + margin;
    const std::uint64_t spare       = std::min(saturating_sub(snapshot.available_physical, floor_bytes),
                                               saturating_sub(snapshot.available_commit, floor_bytes));
    return std::min(requested, spare);
}

ContextCacheFit fit_context_cache(const HostMemorySnapshot& snapshot, HostMemoryDemand demand, std::uint64_t requested,
                                  std::uint64_t minimum, std::uint64_t granule) {
    ContextCacheFit out;
    if (requested == 0 || granule == 0) {
        out.off = ContextCacheOff::NotRequested;
        return out;
    }
    demand.context_cache = 0;
    const HostMemoryLedger without = plan_host_memory(snapshot, demand);
    if (!without.fits) {
        out.shrunk = true;
        out.off    = ContextCacheOff::ExpertsDoNotFit;
        return out;
    }
    // What is left above the reserve, the planned allocations and the experts' full need (the
    // smaller of physical memory and the commit limit), and under a finite memory-lock limit.
    const std::uint64_t floor_bytes = demand.reserve + without.planned + without.full_need;
    std::uint64_t spare = std::min(saturating_sub(snapshot.available_physical, floor_bytes),
                                   saturating_sub(snapshot.available_commit, floor_bytes));
    // The cache's own lock bookkeeping comes out of the same room.
    spare = static_cast<std::uint64_t>(static_cast<double>(spare) / (1.0 + demand.lock_overhead));
    const std::uint64_t ram_spare = spare;
    if (snapshot.lock_limit && !demand.lock_limit_advisory) {
        spare = std::min(spare, saturating_sub(*snapshot.lock_limit, without.pinned_total));
    }
    out.spare           = spare;
    std::uint64_t bytes = std::min(requested, spare);
    bytes               = bytes / granule * granule;
    if (bytes < minimum) { bytes = 0; }
    const std::uint64_t candidate = bytes;
    // The ledger with the cache must still fit (rounding of the lock overhead).
    demand.context_cache = bytes;
    bool last_refusal_lock_limited = false;
    for (;;) {
        if (bytes == 0) { break; }
        const HostMemoryLedger with = plan_host_memory(snapshot, demand);
        if (with.fits) { break; }
        last_refusal_lock_limited = with.lock_limited;
        bytes                     = bytes > granule ? bytes - granule : 0;
        bytes                     = bytes < minimum ? 0 : bytes;
        demand.context_cache      = bytes;
    }
    out.bytes  = bytes;
    out.shrunk = bytes < requested;
    if (bytes == 0) {
        out.off = context_cache_off_cause(requested, minimum, granule, ram_spare, spare, candidate, last_refusal_lock_limited);
    }
    return out;
}

ContextCacheOff context_cache_off_cause(std::uint64_t requested, std::uint64_t minimum, std::uint64_t granule,
                                        std::uint64_t ram_spare, std::uint64_t spare, std::uint64_t candidate,
                                        bool final_check_lock_limited) noexcept {
    if (requested == 0) { return ContextCacheOff::NotRequested; }
    if (requested < minimum) { return ContextCacheOff::BelowMinimum; }
    if (candidate != 0) {
        // The spare rounded to a tier, and the final exact ledger check refused it: its verdict decides.
        return final_check_lock_limited ? ContextCacheOff::LockLimit : ContextCacheOff::Ram;
    }
    const auto rounded = [granule](std::uint64_t v) { return granule == 0 ? v : v / granule * granule; };
    if (rounded(ram_spare) < minimum) { return ContextCacheOff::Ram; }
    return rounded(spare) < minimum ? ContextCacheOff::LockLimit : ContextCacheOff::Ram;
}

namespace {

std::string mib_text(std::uint64_t bytes) { return std::to_string(bytes >> 20); }

constexpr const char* kStoreOff = "context store: off for this run: it restores sessions into the context cache, and ";
constexpr const char* kStoreOffEnd = " Sessions already saved stay on disk for the next start.";

} // namespace

std::string describe_nvme_issue(const NvmeTierStatus& status) {
    std::string out;
    switch (status.issue) {
    case NvmeTierIssue::None: return {};
    case NvmeTierIssue::FreeSpaceUnreadable: out = "its drive's free space could not be read, so it could not be capped"; break;
    case NvmeTierIssue::BelowMinimum: out = "it is under the NVMe tier's minimum once capped at half the drive's free space"; break;
    case NvmeTierIssue::TooSmall: out = "it cannot hold two checkpoints"; break;
    case NvmeTierIssue::FileFailed: out = "its file could not be created"; break;
    }
    if (!status.detail.empty()) { out += " (" + status.detail + ")"; }
    return out;
}

const char* context_store_off_summary(ContextStoreOff cause) noexcept {
    switch (cause) {
    case ContextStoreOff::None: return "";
    case ContextStoreOff::Ram: return "no RAM for the context cache it restores into";
    case ContextStoreOff::BelowMinimum: return "the context cache's Host budget is under its minimum";
    case ContextStoreOff::HostTooSmall: return "the context cache's Host tier cannot hold two checkpoints";
    case ContextStoreOff::LockLimit: return "the memory-lock limit cannot pin the context cache";
    case ContextStoreOff::NvmeUnusable: return "the context cache's NVMe tier cannot be used";
    case ContextStoreOff::TierSetupFailed: return "the context cache's tiers did not open";
    }
    return "";
}

ContextStoreStart decide_context_store(bool store_configured, std::uint64_t requested_cache, const ContextCacheFit& fit,
                                       bool host_holds_two_checkpoints, const NvmeTierStatus& nvme, std::uint64_t minimum) {
    ContextStoreStart out;
    const bool host_cache = fit.bytes != 0 && host_holds_two_checkpoints;
    if (!store_configured || host_cache || nvme.usable) { return out; }
    out.store_on = false;
    if (requested_cache == 0 && !nvme.configured) {
        out.refusal = "the context store restores sessions into the context cache, which is off: give it a Host "
                      "budget (--host-context-mib) or an NVMe tier (--context-nvme-mib)";
        return out;
    }
    std::string why;
    if (fit.bytes != 0) {
        out.cause = ContextStoreOff::HostTooSmall;
        why = "its " + mib_text(fit.bytes) + " MiB Host tier cannot hold two checkpoints. Raise --host-context-mib";
    } else {
        switch (fit.off) {
        case ContextCacheOff::BelowMinimum:
            out.cause = ContextStoreOff::BelowMinimum;
            why = "the " + mib_text(requested_cache) + " MiB Host budget configured for it is under the " +
                  mib_text(minimum) + " MiB minimum. Raise --host-context-mib to at least " + mib_text(minimum);
            break;
        case ContextCacheOff::LockLimit:
            out.cause = ContextStoreOff::LockLimit;
            why = "the memory-lock limit (RLIMIT_MEMLOCK) leaves only " + mib_text(fit.spare) +
                  " MiB to pin for it, too little for its " + mib_text(minimum) +
                  " MiB minimum. Raise the lock limit (ulimit -l unlimited, or memlock in limits.conf), or give "
                  "the cache an NVMe tier (--context-nvme-mib)";
            break;
        case ContextCacheOff::NotRequested:
            // Only an NVMe tier was asked for, and it cannot be used: its reason is the cause.
            out.cause = ContextStoreOff::NvmeUnusable;
            why = "its NVMe tier cannot be used: " + describe_nvme_issue(nvme) +
                  ". Fix the tier (--context-nvme-mib, --context-nvme-dir) or give the cache a Host budget "
                  "(--host-context-mib)";
            break;
        default: { // Ram, and ExpertsDoNotFit (startup refuses for the experts anyway)
            out.cause = ContextStoreOff::Ram;
            const std::uint64_t short_by = minimum > fit.spare ? minimum - fit.spare : 0;
            why = "the RAM ledger could spare only " + mib_text(fit.spare) + " MiB for that cache beside the experts, " +
                  (short_by != 0 ? mib_text(short_by) + " MiB short of its " + mib_text(minimum) + " MiB minimum"
                                 : std::string("too little for its ") + mib_text(minimum) +
                                       " MiB minimum once its page-lock bookkeeping is counted") +
                  ". To keep it on, free RAM (close other programs), lower --ram-headroom-mib, or give the cache an "
                  "NVMe tier (--context-nvme-mib)";
            break;
        }
        }
    }
    if (nvme.configured && !nvme.usable && out.cause != ContextStoreOff::NvmeUnusable) {
        why += "; its NVMe tier cannot be used either: " + describe_nvme_issue(nvme);
    }
    out.warning = std::string(kStoreOff) + why + "." + kStoreOffEnd;
    return out;
}

std::string context_store_off_after_setup(const std::string& cause) {
    return std::string(kStoreOff) + "the cache could not be set up (" + cause + ")." + kStoreOffEnd;
}

std::vector<std::uint32_t> host_tier_pin_attempts(std::uint32_t slabs, std::uint32_t minimum) {
    std::vector<std::uint32_t> out;
    if (minimum == 0 || slabs < minimum) { return out; }
    for (std::uint32_t size = slabs; size > minimum; size /= 2) { out.push_back(size); }
    out.push_back(minimum);
    return out;
}

std::string HostMemoryLedger::describe() const {
    char line[640];
    std::snprintf(line, sizeof(line),
                  "RAM ledger: available %.2f GiB of %.2f (commit %.2f); reserve %.2f; other pins %.2f; later pins "
                  "%.2f; context cache %.2f; caches %.2f; staging %.2f; growth %.2f -> experts %.2f GiB of %.2f "
                  "needed (banks %.2f + margin %.2f)%s; %s",
                  gib(snapshot.available_physical), gib(snapshot.total_physical), gib(snapshot.available_commit),
                  gib(demand.reserve), gib(demand.other_pinned), gib(demand.later_pinned), gib(demand.context_cache),
                  gib(demand.pageable),
                  gib(demand.load_staging), gib(demand.process_growth), gib(expert_ram), gib(full_need),
                  gib(demand.expert_banks), gib(demand.full_margin), commit_limited ? ", limited by the page file" : "",
                  lock_limited ? "the memory-lock limit is below the pinned total"
                  : fits        ? "every expert fits in RAM"
                                : "the experts do not fit");
    return line;
}

std::string HostMemoryLedger::summary() const {
    char line[960]; // the extreme-shortfall warning below is longer than the other branches
    if (lock_limited && !demand.lock_limit_advisory) {
        std::snprintf(line, sizeof(line),
                      "RAM: the memory-lock limit is %.1f GiB but %s pins %.1f GiB of experts and "
                      "weights. Raise it (ulimit -l unlimited, or LimitMEMLOCK=infinity for a service) and start "
                      "again",
                      gib(*snapshot.lock_limit), demand.model.c_str(), gib(pinned_total));
    } else if (lock_limited && fits) {
        // fits is required here: lock_limited is set whenever pinned_total exceeds the limit,
        // whether or not that is the (or the only) reason for the outcome. Advisory mode only
        // skips the memory-lock refusal specifically; a ledger that still does not fit for an
        // unrelated reason (reserve, commit, the experts' own need) falls through to the branch
        // below, which names that real reason instead of this one.
        //
        // A limit this far under what is pinned (under 1% of it; a measured 64 KiB limit against a
        // 33 GiB pin, ~500,000x, is the case this was written for) is not just "pin and hope": a
        // 2026-11-11 RTX 3090 session measured decode collapsing to a small fraction of its normal
        // speed under exactly this gap (kernel-side syscall and memory-accounting overhead, not the
        // GPU or the disk -- both measured independently fast). A milder shortfall (the limit some
        // way under the pin, not orders of magnitude) has not shown this; only the extreme case has.
        const bool severe = *snapshot.lock_limit < pinned_total / 100;
        std::snprintf(line, sizeof(line),
                      "RAM: the memory-lock limit is %.1f GiB, below the %.1f GiB %s pins. "
                      "Continuing anyway (--allow-unlocked-host-memory): a pin that genuinely cannot be made "
                      "will still fail loudly when it is made, not silently.%s",
                      gib(*snapshot.lock_limit), gib(pinned_total), demand.model.c_str(),
                      severe ? " WARNING: this shortfall is extreme (under 1% of what is needed) -- a measured "
                               "session saw decode collapse to a fraction of normal speed under exactly this gap. "
                               "This is very likely to be unusably slow; fix the host's memory-lock limit (or move "
                               "to one that has a sane limit) rather than rely on this flag here."
                             : "");
    } else if (fits) {
        std::snprintf(line, sizeof(line), "RAM: %.1f of %.1f GiB free; every expert fits in RAM (%.1f GiB pinned)",
                      gib(snapshot.available_physical), gib(snapshot.total_physical),
                      gib(demand.expert_banks + demand.other_pinned));
    } else {
        // What the reserve, every planned allocation and the experts need beyond what is available.
        const std::uint64_t need      = demand.reserve + planned + full_need;
        const std::uint64_t available = commit_limited ? snapshot.available_commit : snapshot.available_physical;
        const std::uint64_t short_by  = need > available ? need - available : 0;
#if defined(_WIN32)
        constexpr const char* kOthers = "Close other programs (WSL, Docker, browsers) and start again";
#else
        constexpr const char* kOthers =
            "Close other programs (other model servers, Docker containers, browsers) and start again";
#endif
        std::snprintf(line, sizeof(line),
                      "RAM: %.1f of %.1f GiB free, but %s pins %.1f GiB of experts and weights and keeps %.1f GiB "
                      "free for the system: %.1f GiB short%s. %s",
                      gib(snapshot.available_physical), gib(snapshot.total_physical), demand.model.c_str(),
                      gib(demand.expert_banks + demand.other_pinned), gib(demand.reserve), gib(short_by), commit_limited ? " (the page file is too small)" : "", kOthers);
    }
    return line;
}

std::uint32_t graph_bound(std::uint32_t lanes, std::uint32_t max_width, std::uint32_t mtp_draft_tokens) {
    std::uint32_t graphs = lanes;
    if (max_width > 1) { graphs += lanes * max_width; }
    if (mtp_draft_tokens > 0) { graphs += lanes * max_width + lanes * mtp_draft_tokens; }
    return graphs;
}

std::uint32_t rows_graph_pairs(std::uint32_t lanes) noexcept {
    if (lanes < 2) { return 0; }
    const std::uint64_t lists = (std::uint64_t{1} << std::min<std::uint32_t>(lanes, 32)) - lanes - 1; // two or more lanes
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(kRowsGraphPairs, lists));
}

std::uint64_t display_headroom(DisplayState display, bool elastic, std::optional<std::uint64_t> requested) {
    if (requested) { return *requested; }
    if (display == DisplayState::Headless) { return 256 * kLedgerMiB; }
    return (elastic ? 512 : 1024) * kLedgerMiB;
}

std::uint64_t internal_reserve(std::uint32_t graphs, std::uint64_t graph_bytes, bool elastic) {
    const std::uint64_t counted = elastic ? std::min<std::uint32_t>(graphs, 32) : graphs;
    return std::max(256 * kLedgerMiB, 128 * kLedgerMiB + graph_bytes * counted);
}

VramSizing size_expert_frames(const VramSnapshot& snapshot, const VramDemand& demand) {
    VramSizing out;
    out.snapshot = snapshot;
    out.demand   = demand;
    out.headroom = display_headroom(snapshot.display, demand.elastic, demand.headroom);
    out.reserve  = internal_reserve(demand.graphs, demand.graph_bytes, demand.elastic);
    const auto signed_bytes = [](std::uint64_t v) { return static_cast<std::int64_t>(v); };
    std::int64_t room = signed_bytes(snapshot.device_free) - signed_bytes(demand.fixed) - signed_bytes(out.headroom);
    if (snapshot.has_budget) {
        const std::int64_t budget = signed_bytes(snapshot.local_budget) - signed_bytes(snapshot.local_usage) -
                                    signed_bytes(demand.fixed) - signed_bytes(kVramBudgetMarginBytes);
        if (budget < room) {
            room               = budget;
            out.budget_limited = true;
        }
    }
    out.frame_bytes = room - signed_bytes(out.reserve);
    if (out.frame_bytes > 0 && demand.frame_bytes > 0) {
        const std::uint64_t frames = static_cast<std::uint64_t>(out.frame_bytes) / demand.frame_bytes;
        out.frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(frames, demand.max_frames));
    }
    return out;
}

std::uint32_t kv_growth_frames(std::uint64_t added, std::uint64_t spare, std::uint32_t frames, std::uint64_t frame_bytes,
                               std::uint64_t chunk_bytes) noexcept {
    if (added <= spare || frame_bytes == 0) { return 0; }
    const std::uint64_t take = (added - spare + chunk_bytes + frame_bytes - 1) / frame_bytes;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(take, frames));
}

VramControl::VramControl(const VramDemand& demand, std::uint64_t chunk_bytes, std::uint64_t usage,
                         std::uint64_t pool_bytes, double grow_delay_seconds)
    : demand_(demand), chunk_(chunk_bytes), usage_at_sizing_(usage), pool_at_sizing_(pool_bytes),
      grow_delay_(grow_delay_seconds) {
    demand_.elastic = true;
    demand_.fixed   = 0;
    if (chunk_ == 0 || demand_.frame_bytes == 0) { throw std::invalid_argument("VRAM control: empty chunks or frames"); }
}

std::uint64_t VramControl::headroom(DisplayState display) const {
    return display_headroom(display, true, demand_.headroom);
}

std::uint64_t VramControl::reserve_left(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    const std::uint64_t total = internal_reserve(demand_.graphs, demand_.graph_bytes, true);
    if (!snapshot.has_budget) { return total; }
    // This process's growth since sizing that is not the pool's (the budget usage counts CUDA).
    const auto grown = static_cast<std::int64_t>(snapshot.local_usage) - static_cast<std::int64_t>(usage_at_sizing_) -
                       (static_cast<std::int64_t>(pool_bytes) - static_cast<std::int64_t>(pool_at_sizing_));
    const std::uint64_t used = grown > 0 ? static_cast<std::uint64_t>(grown) : 0;
    return used >= total ? 0 : total - used;
}

std::int64_t VramControl::frame_bytes(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    const auto s = [](std::uint64_t v) { return static_cast<std::int64_t>(v); };
    std::int64_t room = s(snapshot.device_free) + s(pool_bytes) - s(headroom(snapshot.display));
    if (snapshot.has_budget) {
        room = std::min(room, s(snapshot.local_budget) - s(snapshot.local_usage) + s(pool_bytes) -
                                  s(kVramBudgetMarginBytes));
    }
    return room - s(reserve_left(snapshot, pool_bytes));
}

std::uint32_t VramControl::target(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const {
    const std::int64_t bytes = frame_bytes(snapshot, pool_bytes);
    if (bytes <= 0) { return 0; }
    // Whole chunks: the pool maps and releases in chunks.
    const std::uint64_t chunks = static_cast<std::uint64_t>(bytes) / chunk_;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(chunks * chunk_ / demand_.frame_bytes, demand_.max_frames));
}

VramControl::Decision VramControl::decide(const VramSnapshot& snapshot, std::uint64_t pool_bytes, std::uint32_t frames,
                                          double now_seconds, bool idle) {
    Decision out;
    out.frames = frames;
    const std::uint64_t headroom_bytes = headroom(snapshot.display);
    out.pressure = snapshot.device_free < headroom_bytes / 2 ||
                   (snapshot.has_budget && snapshot.local_usage > snapshot.local_budget);
    const std::int64_t bytes = frame_bytes(snapshot, pool_bytes);
    if (out.pressure) {
        grow_since_ = -1.0;
        // One chunk below the target, so the next reading does not shrink again.
        const std::int64_t chunks = bytes > 0 ? bytes / static_cast<std::int64_t>(chunk_) - 1 : 0;
        const std::uint64_t keep  = chunks > 0 ? static_cast<std::uint64_t>(chunks) * chunk_ : 0;
        const auto shrunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(keep / demand_.frame_bytes, demand_.max_frames));
        if (shrunk < frames) {
            out.frames = shrunk;
            out.shrink = true;
        }
        return out;
    }
    const std::uint32_t goal = target(snapshot, pool_bytes);
    const std::uint64_t goal_bytes = static_cast<std::uint64_t>(goal) * demand_.frame_bytes;
    if (goal <= frames || goal_bytes < pool_bytes + 2 * chunk_) {
        grow_since_ = -1.0;
        return out;
    }
    if (grow_since_ < 0.0) { grow_since_ = now_seconds; }
    if (now_seconds - grow_since_ < grow_delay_) { return out; }
    std::uint64_t grown = goal_bytes;
    if (!idle) { grown = std::min<std::uint64_t>(grown, (pool_bytes / chunk_ + 4) * chunk_); }
    out.frames = static_cast<std::uint32_t>(std::max<std::uint64_t>(frames, grown / demand_.frame_bytes));
    // The timer keeps running until the pool reaches the target, so the engine's boundaries and the
    // monitor's readings see the same decision.
    out.grow = out.frames > frames;
    return out;
}

std::string VramSizing::describe() const {
    const auto mib = [](std::uint64_t bytes) { return static_cast<unsigned long long>(bytes / kLedgerMiB); };
    const char* display = snapshot.display == DisplayState::Headless   ? "no display"
                          : snapshot.display == DisplayState::Attached ? "display attached"
                                                                       : "display unknown (treated as attached)";
    char budget[96] = "";
    if (snapshot.has_budget) {
        std::snprintf(budget, sizeof(budget), "; OS budget %llu MiB, used %llu", mib(snapshot.local_budget),
                      mib(snapshot.local_usage));
    }
    char line[512];
    std::snprintf(line, sizeof(line),
                  "VRAM sizing: free %llu of %llu MiB; %s%s; to allocate %llu; reserve %llu (%u graphs); headroom "
                  "%llu (%s) -> expert frames %u (%.2f GiB)%s%s",
                  mib(snapshot.device_free), mib(snapshot.device_total), display, budget, mib(demand.fixed),
                  mib(reserve), demand.graphs, mib(headroom), demand.headroom ? "set" : "auto", frames,
                  gib(static_cast<std::uint64_t>(frames) * demand.frame_bytes),
                  budget_limited ? ", limited by the OS budget" : "",
                  frame_bytes < 0 ? "; the fixed allocations do not fit" : "");
    return line;
}

} // namespace ninfer::models::qwen4_exp
