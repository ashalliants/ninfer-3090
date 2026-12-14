#pragma once

// Adapted from Infernix a3edb450 src/models/qwen4_exp/memory_plan.h (Apache-2.0).
// Modified for NInfer-3090: full mode (every expert pinned in RAM) by default; the SSD tier is not ported, so a ledger that cannot hold every expert refuses to start.
// Partial RAM residency (--partial-ram-residency, plan_partial_ram) pins only the experts the VRAM cache does not hold, plus spares.

// The startup memory plans of Qwen3.8-Flash-Next (docs/maintainer/qwen3_8-flash-next-design.md
// §19.3.7). Host RAM: what the experts may take once a reserve stays free for the system and every
// other allocation the engine will make is planned; one reserve covers every pinned allocation.
// Device memory: what the expert frames may take once the fixed allocations, a reserve for
// NInfer's own later allocations and a headroom for the display and other programs are left.

#include "core/host_memory.h"
#include "core/weight.h"
#include "core/vram_budget.h"
#include "ninfer/types.h"

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {

inline constexpr std::uint64_t kLedgerGiB = 1ULL << 30;
// Physical Host memory left free for the OS and other programs when no reserve is given.
inline constexpr std::uint64_t kDefaultRamHeadroomBytes = 2ULL << 30;

struct HostMemoryDemand {
    // Physical memory left free for the OS and other programs (EngineOptions::ram_headroom_bytes).
    std::uint64_t reserve = kDefaultRamHeadroomBytes;
    // Pinned expert banks (all layers).
    std::uint64_t expert_banks = 0;
    // The model's other pinned weights.
    std::uint64_t other_pinned = 0;
    // Pinned and mapped allocations made after the model loads (the Program's buffers).
    std::uint64_t later_pinned = 0;
    // The context cache's pinned Host tier (fit_context_cache sizes it).
    std::uint64_t context_cache = 0;
    // Large pageable allocations made after planning (the n-gram row cache).
    std::uint64_t pageable = 0;
    // Transient load staging (bounce and upload slots), freed when the load ends.
    std::uint64_t load_staging = 0;
    // The process's pageable growth after planning.
    std::uint64_t process_growth = kLedgerGiB;
    // Page-frame and lock bookkeeping, as a fraction of every pinned byte.
    double lock_overhead = 0.0025;
    // Beyond the banks, so the system is not run at the reserve's edge.
    std::uint64_t full_margin = kLedgerGiB;
    // --allow-unlocked-host-memory (EngineOptions::allow_unlocked_host_memory): the Linux
    // RLIMIT_MEMLOCK check below becomes a warning, like the Windows WDDM pin_cap already is, rather
    // than a startup refusal.
    bool lock_limit_advisory = false;
    // The model named in summary()'s lines (model_label: "Qwen4-35B-A3B", "Qwen3.8-Flash-Next", ...).
    std::string model = "the model";
};

struct HostMemoryLedger {
    HostMemorySnapshot snapshot;
    HostMemoryDemand demand;
    // Everything but the experts: other and later pins with their lock overhead, pageable caches,
    // staging and growth.
    std::uint64_t planned = 0;
    // What the experts may take (pinned bytes including their lock overhead), never more than
    // they need.
    std::uint64_t expert_ram = 0;
    // The experts' need: the banks with their lock overhead plus the margin.
    std::uint64_t full_need = 0;
    // The commit limit, not physical memory, bounded expert_ram (a small page file).
    bool commit_limited = false;
    // Every pinned byte (banks, other and later pins), compared with the Linux memory-lock limit.
    std::uint64_t pinned_total = 0;
    // The Linux RLIMIT_MEMLOCK is below pinned_total, so pinning would fail whatever is free.
    bool lock_limited = false;
    // Every expert fits in RAM. Without the SSD tier (not ported) startup refuses otherwise.
    bool fits = false;

    // One log line: the inputs and the outcome.
    [[nodiscard]] std::string describe() const;
    // One plain line for the console: free RAM and whether the experts fit.
    [[nodiscard]] std::string summary() const;
};

[[nodiscard]] HostMemoryLedger plan_host_memory(const HostMemorySnapshot& snapshot, const HostMemoryDemand& demand);

// --hot-embedding-rows N (FlashNextOptions::hot_embedding_rows): the token embedding, GGML IQ4_XS rows
// of hidden / 256 blocks of 136 bytes or GGML Q6_K rows of 210-byte blocks, is loaded whole into the
// pinned block (mapped, so the GPU reads its rows over PCIe) instead of device memory, and the Program
// copies its first N rows (the lowest ids, the most frequent tokens) to a device buffer. All zero when
// N is 0.
struct HotEmbeddingPlan {
    std::uint64_t row_bytes = 0; // one row
    // The whole table: it leaves the dense device weights (LoadPlan::device_bytes) and joins the
    // pinned block, planned as HostMemoryDemand::other_pinned.
    std::uint64_t table = 0;
    // The first N rows' device copy (ProgramDevicePlan::hot_embedding).
    std::uint64_t hot = 0;
};
// Refuses (std::invalid_argument naming --hot-embedding-rows) N above the vocabulary, a hidden
// size that is not a multiple of 256 when N is nonzero, and a `format` other than GGML IQ4_XS (the
// default, the IQ2_XS pack's embedding) or GGML Q6_K (Unsloth's UD-IQ3_XXS).
[[nodiscard]] HotEmbeddingPlan plan_hot_embedding(std::uint64_t vocab, std::uint64_t hidden, std::uint32_t hot_rows,
                                                  QType format = QType::GGML_IQ4_XS);
// The two planes are read by ops::embedding_split, which takes GGML IQ4_XS or Q6_K rows: refuses
// (std::invalid_argument naming --hot-embedding-rows) a token embedding in another format when N is
// nonzero (the GSQ-RCO IQ3_XXS pack's embedding is IQ3_S).
void require_hot_embedding_format(QType embedding, std::uint32_t hot_rows);
// The RAM ledger's terms for the load plan's pinned block of `pinned_block` bytes (LoadPlan::pinned_bytes):
// the hot-embedding table is other_pinned, the rest (the expert banks and, with --vision, the tower)
// expert_banks.
void plan_pinned_weights(HostMemoryDemand& demand, std::uint64_t pinned_block, const HotEmbeddingPlan& hot);

// The context cache's Host tier beside everything else the ledger plans: `requested` bytes when they
// fit with the experts (their full need and margin) above the reserve, else the most that fits in
// whole `granule`s; zero below `minimum` (too small to hold one long checkpoint) or when the experts
// do not fit at all. `demand.context_cache` is ignored (it is what this decides).
// Why fit_context_cache left the Host tier at zero bytes.
enum class ContextCacheOff : std::uint8_t {
    None,           // the tier got bytes
    NotRequested,   // no Host budget was asked for (--host-context-mib 0, --no-prefix-reuse)
    BelowMinimum,   // the budget asked for is under the minimum (raise --host-context-mib)
    Ram,            // physical memory or the commit limit could not spare the minimum
    LockLimit,      // RLIMIT_MEMLOCK could not lock the minimum, though RAM could spare it
    ExpertsDoNotFit // the experts themselves do not fit (startup refuses on its own)
};
struct ContextCacheFit {
    std::uint64_t bytes = 0;
    bool shrunk         = false; // less than requested
    // What the ledger could spare for the tier after the memory-lock limit and before the minimum
    // and the granule applied (0 when the experts do not fit at all): how far short of `minimum` an
    // off cache was.
    std::uint64_t spare = 0;
    ContextCacheOff off = ContextCacheOff::None;
};
// Why a Host tier came out at zero, from fit_context_cache's figures: `ram_spare` before the lock
// limit, `spare` after it; `candidate` the tier the spare rounded to, and whether the final exact
// ledger check then refused it and was lock-limited. The final check's verdict wins over the
// pre-check figures.
[[nodiscard]] ContextCacheOff context_cache_off_cause(std::uint64_t requested, std::uint64_t minimum, std::uint64_t granule,
                                                      std::uint64_t ram_spare, std::uint64_t spare, std::uint64_t candidate,
                                                      bool final_check_lock_limited) noexcept;
[[nodiscard]] ContextCacheFit fit_context_cache(const HostMemorySnapshot& snapshot, HostMemoryDemand demand,
                                                std::uint64_t requested, std::uint64_t minimum,
                                                std::uint64_t granule);

// Whether the context cache's NVMe tier (--context-nvme-mib) can serve as the cache: decided where
// the tier is planned, which also opens its file. `reason` says why a configured tier cannot.
// Why a configured NVMe tier cannot serve as the cache.
enum class NvmeTierIssue : std::uint8_t {
    None,
    FreeSpaceUnreadable, // its drive's free space could not be read, so it could not be capped
    BelowMinimum,        // under the tier minimum once capped at half the drive's free space
    TooSmall,            // cannot hold two checkpoints
    FileFailed           // its file could not be created
};
struct NvmeTierStatus {
    bool configured     = false;
    bool usable         = false;
    NvmeTierIssue issue = NvmeTierIssue::None;
    std::string detail; // the figures or the error, for the warning
};
// The NVMe tier's pinned bounce buffer the RAM ledger counts: only a usable tier allocates one, so a
// tier that turned out unusable charges nothing (its Host-only fallback does not need it).
[[nodiscard]] constexpr std::uint64_t nvme_bounce_demand(const NvmeTierStatus& status, std::uint64_t bounce_bytes) noexcept {
    return status.usable ? bounce_bytes : 0;
}
// The phrase for an NVMe issue, used by the startup lines and the store warning alike.
[[nodiscard]] std::string describe_nvme_issue(const NvmeTierStatus& status);

// The context store restores saved sessions into the context cache, so a store needs a cache: a
// Host tier that holds two checkpoints, or a usable NVMe tier. Decided with the RAM ledger, before
// any weight is read:
// - no store, or a cache exists: the store runs;
// - the configuration asks for no cache at all (no Host budget, no NVMe tier): `refusal`, the model
//   does not start (nothing is loaded first);
// - a cache was asked for but cannot be had this time (the cause in `fit.off`, or an NVMe tier that
//   cannot hold two checkpoints or be opened): the model starts with the store off for this run,
//   and `warning` gives the cause and the remedy that fits it. Sessions already on disk stay there
//   for a later start; output is unchanged, prompts are just prefilled in full.
// Why the context store is off for this run: one value, from which both the warning and the
// startup log's short reason are written (context_store_off_summary).
enum class ContextStoreOff : std::uint8_t {
    None,
    Ram,            // the RAM ledger could not spare the Host tier's minimum
    BelowMinimum,   // the Host budget configured is under the minimum
    HostTooSmall,   // the Host tier cannot hold two checkpoints
    LockLimit,      // RLIMIT_MEMLOCK could not pin the Host tier's minimum
    NvmeUnusable,   // no Host budget, and the NVMe tier configured cannot be used
    TierSetupFailed // a tier the ledger planned did not open (a pin failure, say)
};
[[nodiscard]] const char* context_store_off_summary(ContextStoreOff cause) noexcept;
struct ContextStoreStart {
    bool store_on         = true;
    ContextStoreOff cause = ContextStoreOff::None;
    std::string refusal;
    std::string warning;
};
[[nodiscard]] ContextStoreStart decide_context_store(bool store_configured, std::uint64_t requested_cache,
                                                     const ContextCacheFit& fit, bool host_holds_two_checkpoints,
                                                     const NvmeTierStatus& nvme, std::uint64_t minimum);
// The same rule after the Program opened its tiers: a store whose cache still came up off (a tier
// the ledger planned failed to pin, say) runs off for this run instead of failing the start. The
// warning for ContextStoreOff::TierSetupFailed.
[[nodiscard]] std::string context_store_off_after_setup(const std::string& cause);

// The Host tier sizes to pin, largest first: the planned `slabs`, then halves of it, down to
// `minimum` (two checkpoints) as the last try. A pin the RAM ledger allowed can still fail (Windows
// refused a 4 GiB cudaHostAlloc with 33.9 GiB of experts pinned and 48 GiB free, #503); a smaller
// tier keeps prefix reuse on where turning it off would prefill every turn in full. Empty when the
// plan is below the minimum.
[[nodiscard]] std::vector<std::uint32_t> host_tier_pin_attempts(std::uint32_t slabs, std::uint32_t minimum);

// Opens a Host tier at the sizes host_tier_pin_attempts gives, largest first: `open(slabs)` either
// returns the opened tier or throws (a refused cudaHostAlloc, say; an attempt that throws must
// release whatever it allocated). Returns the first tier opened and its size, or no tier and the
// first attempt's error when every size down to the minimum was refused.
template <class Tier>
struct PinnedTier {
    Tier tier{};
    std::uint32_t slabs = 0;
    std::string failure;
};
template <class Open>
[[nodiscard]] auto pin_host_tier(std::uint32_t slabs, std::uint32_t minimum, Open&& open) {
    PinnedTier<decltype(open(slabs))> out;
    for (const std::uint32_t attempt : host_tier_pin_attempts(slabs, minimum)) {
        try {
            out.tier  = open(attempt);
            out.slabs = attempt;
            return out;
        } catch (const std::exception& error) {
            if (out.failure.empty()) { out.failure = error.what(); }
        }
    }
    return out;
}

// --ngram-ram-mib: what the n-gram volume's RAM-held blocks (pageable) may take. They come last:
// the ledger's reserve, every planned allocation, the experts' full need and the context cache
// (`demand` as planned, its context_cache already fitted) come first, then `margin` more stays free
// for the system and other programs. At most `requested`; zero when that leaves nothing.
inline constexpr std::uint64_t kNgramRamMargin = 2 * kLedgerGiB;
[[nodiscard]] std::uint64_t fit_ngram_ram(const HostMemorySnapshot& snapshot, const HostMemoryDemand& demand,
                                          std::uint64_t requested, std::uint64_t margin = kNgramRamMargin);

// ---------------------------------------------------------------- partial RAM residency

// --partial-ram-residency (FlashNextOptions::partial_ram_residency; program/ram_slots.h): host RAM
// holds the routed experts the VRAM cache does not, plus spare slots, instead of every bank whole.
// The hottest experts are read from the artifact straight into frames at load and live only in VRAM;
// every other expert gets a RAM slot of its layer's record stride. Layer l's slots are
// min(E, E - N_l + spares), N_l its VRAM-only experts: with one stride s the pool is
// (E_total - vram_frames + spares) * s.
//
// Spares per layer: 2 x the most experts one round promotes in a layer (decode-width calls promote
// one per column, at most 8). Correctness never depends on them: an eviction without a free slot
// reclaims a copy, or waits for a later round.
inline constexpr std::uint32_t kPartialSparesPerLayer = 16;
// The frames the load leaves unfilled: the Program sizes the cache once the dense weights are loaded,
// and a cache smaller than the startup check predicted must still hold every VRAM-only expert. The
// unfilled frames serve as cache frames whose experts keep RAM copies.
inline constexpr std::uint64_t kPartialFrameMarginBytes = 512ULL << 20;
// The experts read into frames at startup go through a pinned bounce of two halves of this many
// records (ExpertResidency::place_partial), planned as a later pin.
inline constexpr std::uint32_t kPartialPlaceRecords = 16;
[[nodiscard]] constexpr std::uint64_t partial_place_bounce_bytes(std::uint64_t frame_bytes) noexcept {
    return 2ULL * kPartialPlaceRecords * frame_bytes;
}

struct PartialRamDemand {
    std::uint32_t experts = 0;          // per layer
    std::vector<std::uint64_t> strides; // per layer: the bank's record stride
    std::uint64_t frame_bytes = 0;      // one frame (the largest stride)
    std::uint32_t frames      = 0;      // the frames the VRAM sizing gives the cache
    std::uint32_t spares_per_layer = kPartialSparesPerLayer;
    std::uint64_t margin_bytes     = kPartialFrameMarginBytes;
    // Keys (layer * experts + expert) hottest first, the warm start's; the others follow expert by
    // expert, every layer in turn. Repeats and keys out of range are skipped.
    std::vector<std::uint32_t> ranked;
    // Windows WDDM: Basalt reports page-lock registration (cudaHostRegister) capped near RAM/2 -
    // 8 GiB (wddm_pin_cap). NInfer pins with cudaHostAlloc, which may still succeed above it, so the
    // cap only produces a warning: the slot pool and `other_pinned` (every other pin made at startup)
    // above it. Empty: no cap.
    std::optional<std::uint64_t> pin_cap;
    std::uint64_t other_pinned = 0;
    // For the warning's advice: the VRAM headroom the sizing kept, and whether --expert-cache-mib
    // bounded the frames.
    std::uint64_t headroom = 0;
    bool cache_limited     = false;
};

struct PartialRamPlan {
    // Read into frames at load (they live only in VRAM), hottest first.
    std::vector<std::uint32_t> vram_keys;
    std::vector<std::uint32_t> slots; // per layer
    std::uint64_t bytes = 0;          // the pinned slot pool: the sum of slots * stride
    // Over the cap: the fewest frames whose plan fits it (0: no frame count does), and the startup
    // warning naming the flag that would bring the pins under it. Empty: within the cap, or no cap.
    std::uint32_t frames_needed = 0;
    std::string cap_warning;
};

[[nodiscard]] PartialRamPlan plan_partial_ram(const PartialRamDemand& demand);
// Windows WDDM's page-lock registration cap for one process as Basalt reports it for
// cudaHostRegister: half the physical memory less 8 GiB (Basalt's docs/platforms.md); 0 when that is
// negative.
[[nodiscard]] std::uint64_t wddm_pin_cap(std::uint64_t total_physical) noexcept;

// ---------------------------------------------------------------- device memory

inline constexpr std::uint64_t kLedgerMiB = 1ULL << 20;
// The margin kept below the OS budget (Windows WDDM). The display headroom applies to device free
// memory only, so a budget below free memory is not stacked on it.
inline constexpr std::uint64_t kVramBudgetMarginBytes = 64 * kLedgerMiB;
// Device memory one CUDA graph executable may take once instantiated (graphs are captured lazily,
// after sizing).
inline constexpr std::uint64_t kGraphExecutableBytes = 4 * kLedgerMiB;

struct VramDemand {
    // --vram-headroom-mib; empty selects it from the display state.
    std::optional<std::uint64_t> headroom;
    // The frame pool shrinks at runtime when the display or another program needs memory. Without
    // that nothing absorbs their growth, so the automatic headroom and the graph reserve are larger.
    bool elastic = false;
    // CUDA graph executables the Program may instantiate after sizing, and what each may take.
    std::uint32_t graphs      = 0;
    std::uint64_t graph_bytes = kGraphExecutableBytes;
    // Device allocations still to be made besides the frames (taken from free memory and budget).
    std::uint64_t fixed = 0;
    // One expert frame, and the most frames the residency uses.
    std::uint64_t frame_bytes = 0;
    std::uint32_t max_frames  = 0;
};

struct VramSizing {
    VramSnapshot snapshot;
    VramDemand demand;
    std::uint64_t headroom = 0; // left free for the display and other programs
    std::uint64_t reserve  = 0; // for NInfer's own allocations after sizing (graph executables)
    // What the frames may take; negative when the fixed allocations alone do not fit.
    std::int64_t frame_bytes = 0;
    bool budget_limited      = false; // the OS budget, not free memory, bounded frame_bytes
    std::uint32_t frames     = 0;

    // One log line: the inputs and the outcome.
    [[nodiscard]] std::string describe() const;
};

// CUDA graph executables a Program instantiates at most: one decode graph per batch size, and with
// speculation a verification graph per batch size and width, and the MTP drafter's catch-up (per
// batch size and width) and draft graphs (per batch size and step). The count is per decode forward:
// a caller that splits one decode into several graphs (the front/back split) multiplies it by the
// number of parts, as the qwen4_exp Program's sizing does (2 * graph_bound(1, 1, 0)).
[[nodiscard]] std::uint32_t graph_bound(std::uint32_t lanes, std::uint32_t max_width, std::uint32_t mtp_draft_tokens);
// The qwen4_exp Program's plain rows round binds a list of lanes into its graphs, one front/back pair
// per list (with eight lanes, 247 lists of two or more). It keeps at most kRowsGraphPairs pairs, the
// least recently used evicted, so its graph reserve stays bounded: rows_graph_pairs is that count.
inline constexpr std::uint32_t kRowsGraphPairs = 16;
[[nodiscard]] std::uint32_t rows_graph_pairs(std::uint32_t lanes) noexcept;
// The headroom left for the display and other programs: the requested one, else 256 MiB without a
// display and, with one (or when unknown), 512 MiB for an elastic pool or 1 GiB for a fixed one.
[[nodiscard]] std::uint64_t display_headroom(DisplayState display, bool elastic, std::optional<std::uint64_t> requested);
// The reserve for graph executables instantiated after sizing: max(256 MiB, 128 MiB + one
// allowance per graph), the graph count capped at 32 for an elastic pool, which absorbs the rest.
[[nodiscard]] std::uint64_t internal_reserve(std::uint32_t graphs, std::uint64_t graph_bytes, bool elastic);
// frame_bytes = min(F - fixed - headroom, B - fixed - 64 MiB) - reserve, with F the device free
// memory and B the OS budget less this process's usage (no budget: F's bound alone); frames =
// clamp(frame_bytes / frame size, 0, max_frames).
[[nodiscard]] VramSizing size_expert_frames(const VramSnapshot& snapshot, const VramDemand& demand);

// The elastic KV pool's growth (design §19.3.11): the expert frames to release before the pool maps
// `added` bytes, so the growth never makes the device hold more than it did. `spare` is the memory
// the sizing function would give the frames anyway (free memory above the headroom and reserve);
// the rest comes out of the frames, one frame chunk over, because the frame pool releases whole
// chunks of `chunk_bytes` and keeps a partly used one: releasing f frames frees at least
// f * frame_bytes - chunk_bytes. Clamped to `frames`.
[[nodiscard]] std::uint32_t kv_growth_frames(std::uint64_t added, std::uint64_t spare, std::uint32_t frames,
                                             std::uint64_t frame_bytes, std::uint64_t chunk_bytes) noexcept;

// The runtime law of an elastic frame pool (design §19.3.7): from the latest snapshot, the pool's
// size and the time, the frame count it should have. Pure and single-threaded; the Program guards
// it. The reserve is spent only by NInfer's own allocations after sizing (graph executables): with
// an OS budget, the growth of this process's usage other than the pool's.
class VramControl {
public:
    // `demand` as sized at startup (elastic); `usage` and `pool_bytes` at that moment.
    VramControl(const VramDemand& demand, std::uint64_t chunk_bytes, std::uint64_t usage, std::uint64_t pool_bytes,
                double grow_delay_seconds = 30.0);

    struct Decision {
        std::uint32_t frames = 0; // the frame count to resize to (the current one: no change)
        bool shrink          = false;
        bool grow            = false;
        bool pressure        = false; // free memory below half the headroom, or the budget exceeded
    };
    // Shrinks at once when free memory falls below half the headroom or this process is over its
    // OS budget, to one chunk below the sizing function's target; grows toward the target once it
    // has stayed two chunks above the pool for the grow delay, by at most four chunks a boundary
    // while rounds run and all at once when `idle`.
    [[nodiscard]] Decision decide(const VramSnapshot& snapshot, std::uint64_t pool_bytes, std::uint32_t frames,
                                  double now_seconds, bool idle);
    // The frame count the sizing function gives now (no hysteresis).
    [[nodiscard]] std::uint32_t target(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;
    [[nodiscard]] std::uint64_t headroom(DisplayState display) const;
    [[nodiscard]] std::uint64_t reserve_left(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;
    // A fixed allocation grew (positive) or shrank by `bytes` since sizing (the elastic KV pool, design
    // §19.3.11): it is not the reserve's use.
    void account_fixed(std::int64_t bytes) noexcept {
        usage_at_sizing_ = static_cast<std::uint64_t>(static_cast<std::int64_t>(usage_at_sizing_) + bytes);
    }

private:
    [[nodiscard]] std::int64_t frame_bytes(const VramSnapshot& snapshot, std::uint64_t pool_bytes) const;

    VramDemand demand_;
    std::uint64_t chunk_;
    std::uint64_t usage_at_sizing_;
    std::uint64_t pool_at_sizing_;
    double grow_delay_;
    double grow_since_ = -1.0; // when the target first stood two chunks above the pool; < 0: not now
};

} // namespace ninfer::models::qwen4_exp
