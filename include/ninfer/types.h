#pragma once

#include "ninfer/object_store.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer {

using TokenId = std::int32_t;

// The most requests one Engine decodes at once. Qwen3.5-family generation takes up to this many only while
// every round above kMaximumDraftingConcurrency lanes drafts nothing (SpeculativeOptions::mtp_batch_drafts):
// a wide plain round verifies one column a lane, while a drafting round of more lanes would reach the
// cuBLAS prefill route's width gate. DeepSeek-V4.1-Flash takes kMaximumDraftingConcurrency, Flash-Next two.
inline constexpr std::uint32_t kMaximumConcurrency               = 16;
// The most lanes a speculative (drafting) round takes, and the most any route without wide plain rounds runs.
inline constexpr std::uint32_t kMaximumDraftingConcurrency = 8;
// Inkling-2's batched decode (Inkling2Core).
inline constexpr std::uint32_t kMaximumInkling2Concurrency = 16;
// The most lanes RuntimeStats reports: the widest route's.
inline constexpr std::uint32_t kMaximumReportedLanes = kMaximumInkling2Concurrency;
inline constexpr std::size_t kMaximumContextCacheSessionKeyBytes = 256;
inline constexpr std::size_t kMaximumExplicitPromptCacheMarkers  = 4;
// Aggregate encoded image/video payload retained by one prompt, independent of item count.
inline constexpr std::size_t kMaximumPromptMediaBytes = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes  = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes   = 2ULL << 30;
// Host memory `auto_host_cache` leaves unpinned for everything that runs after it is sized. The
// 27B server measured ~2 GiB of non-pinned growth after sizing (CUDA/cuBLAS host state, tokenizer,
// HTTP and Program setup; two requests added ~30 MB); this keeps a margin over that.
inline constexpr std::size_t kDefaultHostCacheReserveBytes = 3ULL << 30;

// Inkling-2's opt-in 8-bit re-encoding of its BF16 dense weights at load (the artifact is unchanged; Q8_0's values,
// 8.5 bits a weight). Head: the LM head. All: the head and every attention projection. Lossy: see
// docs/maintainer/inkling2-model.md, "Dense 8-bit re-encoding", for the measured KLD and speed.
enum class DenseQ8 : std::uint8_t { Off, Head, All };

// Inkling-2's layers 20-23 experts (--mxfp8-experts): the artifact stores them as BF16, which are the MXFP8 values
// of the checkpoint. On re-encodes them at load to MXFP8 (8.25 bits a weight instead of 16), exactly: every result
// is the same bits. Auto does so when the BF16 weights would leave less than 4 GiB of the device free (a 24 GB card),
// and keeps BF16 otherwise (the Tesla V100 32 GB). Off always keeps BF16. See docs/maintainer/inkling2-model.md,
// "MXFP8 experts".
enum class ExpertsMxfp8 : std::uint8_t { Auto, Off, On };

// Inkling-2's KV rings (--kv-dtype fp16|fp32): Default is FP16; FP32 reproduces the exact FP32 program.
enum class KvRings : std::uint8_t { Default, FP16, FP32 };
// Inkling-2's prefill arithmetic (--prefill-math tc|fp32): Default is TensorCores, or FP32 with KvRings::FP32 (so
// --kv-dtype fp32 alone stays the exact FP32 program); FP32 is the exact FP32 program.
enum class PrefillMath : std::uint8_t { Default, TensorCores, FP32 };

enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Int8Group64,
    Fp8E4M3Row256,
    // RotorQuant rk8v4: rotated INT8 keys with a packed signed int4 value plane over a group-32
    // scale. Ported onto the kv_cache_append Op that owns KV quantization, and opt-in through
    // --kv-dtype rk8v4. See docs/rtx-3090-windows.md.
    RotatedInt8KeyInt4ValueGroup64,
    // NVFP4 e2m1, group-16 scale, both K and V planes packed two codes per byte.
    Nvfp4Group16,
    // K8V4: FP8 E4M3 key plane (same coding as Fp8E4M3Row256) paired with an NVFP4 value plane.
    Fp8KeyNvfp4Value,
    // rk4v4 (this fork only): rotated keys as 4-bit indices into a Lloyd-Max codebook with a
    // group-64 FP16 scale, paired with rk8v4's packed signed int4 group-32 value plane. Opt-in
    // through --kv-dtype rk4v4.
    RotatedLloyd4KeyInt4Value,
    // k8i4: plain (unrotated) INT8 keys over group-64 FP16 scales with a packed signed int4
    // value plane over group-32 scales; D128 profiles only ([128,32,2] Muse Glimmer 1.5).
    // Opt-in through --kv-dtype k8i4.
    Int8KeyInt4Value,
};

// A per-layer KV cache (--kv-dtype rk4v4x8,int8x8): the storage of each full-attention layer of the
// text model, in model order, as runs of FORMATxCOUNT. Only the INT8 family (int8, rk8v4, rk4v4)
// mixes: its formats share one plane set and one kernel family. The MTP layer's cache stays int8.
// A spec whose layers all agree is that plain format (parse_kv_layer_spec returns one entry).
// Opt-in and lossy like its members; see docs/serving.md.
inline constexpr std::size_t kMaximumKvLayerSpecLayers = 1024;

[[nodiscard]] inline const char* kv_layer_format_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return "rk8v4";
    case KvCacheStorage::RotatedLloyd4KeyInt4Value: return "rk4v4";
    default: throw std::invalid_argument("a per-layer KV spec mixes only int8, rk8v4 and rk4v4");
    }
}

// True when text is a per-layer spec (it names a count), so callers can tell it from a plain dtype.
[[nodiscard]] inline bool is_kv_layer_spec(std::string_view text) {
    return text.find('x') != std::string_view::npos;
}

// The layers a per-layer spec names, one storage each, or a single entry when every layer agrees.
// Throws std::invalid_argument on anything else.
[[nodiscard]] inline std::vector<KvCacheStorage> parse_kv_layer_spec(std::string_view text) {
    const auto bad = [&](const char* why) {
        return std::invalid_argument("invalid per-layer --kv-dtype '" + std::string(text) + "': " + why +
                                     " (expected runs FORMATxCOUNT of int8, rk8v4 or rk4v4, e.g. rk4v4x8,int8x8)");
    };
    std::vector<KvCacheStorage> layers;
    std::string_view rest = text;
    while (true) {
        const std::size_t comma = rest.find(',');
        const std::string_view run = rest.substr(0, comma);
        const std::size_t x = run.rfind('x');
        if (x == std::string_view::npos || x == 0 || x + 1 == run.size()) { throw bad("a run is not FORMATxCOUNT"); }
        const std::string_view name = run.substr(0, x), count_text = run.substr(x + 1);
        KvCacheStorage storage;
        if (name == "int8") {
            storage = KvCacheStorage::Int8Group64;
        } else if (name == "rk8v4") {
            storage = KvCacheStorage::RotatedInt8KeyInt4ValueGroup64;
        } else if (name == "rk4v4") {
            storage = KvCacheStorage::RotatedLloyd4KeyInt4Value;
        } else {
            throw bad("only int8, rk8v4 and rk4v4 mix");
        }
        std::size_t count = 0;
        for (const char c : count_text) {
            if (c < '0' || c > '9') { throw bad("a count is not a number"); }
            count = count * 10U + static_cast<std::size_t>(c - '0');
            if (count > kMaximumKvLayerSpecLayers) { throw bad("too many layers"); }
        }
        if (count == 0) { throw bad("a count is zero"); }
        if (layers.size() + count > kMaximumKvLayerSpecLayers) { throw bad("too many layers"); }
        layers.insert(layers.end(), count, storage);
        if (comma == std::string_view::npos) { break; }
        rest = rest.substr(comma + 1);
    }
    for (const KvCacheStorage storage : layers) {
        if (storage != layers.front()) { return layers; }
    }
    return {layers.front()};
}

// The canonical spec of a per-layer list: maximal runs, e.g. "rk4v4x8,int8x8".
[[nodiscard]] inline std::string format_kv_layer_spec(const std::vector<KvCacheStorage>& layers) {
    std::string out;
    for (std::size_t i = 0; i < layers.size();) {
        std::size_t j = i;
        while (j < layers.size() && layers[j] == layers[i]) { ++j; }
        if (!out.empty()) { out += ','; }
        out += kv_layer_format_name(layers[i]);
        out += 'x';
        out += std::to_string(j - i);
        i = j;
    }
    return out;
}

enum class EnginePurpose : std::uint8_t {
    Generation,
    CausalScoring,
};

// Widest teacher-forced decode window a CausalScoring Engine can plan (the verify domain).
inline constexpr std::uint32_t kMaximumScoringDecodeWindow = 16;

// How Engine::score_tokens runs a window. Prefill scores every target from one prefill pass (the
// original route). Decode prefills positions [0, first_target - 1) and feeds the rest through the
// decode path, `window` tokens per forward: window 1 is the ordinary decode step, a wider window
// the speculative verify forward with every live column committed. window is in
// [1,kMaximumScoringDecodeWindow] and, for Decode, at most EngineOptions::scoring_decode_window.
struct ScoringOptions {
    enum class Phase : std::uint8_t { Prefill, Decode } phase = Phase::Prefill;
    int window = 1;
};

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

inline constexpr std::size_t kDefaultKvCapacityHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;
// EngineOptions::fit_context_floor: the device memory a fitted context leaves free beyond its plan,
// so a desktop that grows after startup (140-230 MB measured on a Windows desktop) does not push
// the card into paging, and the step between fitted contexts. --vram-headroom-mib replaces the
// headroom (see fit_context_headroom_bytes).
inline constexpr std::size_t kFitContextHeadroomBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kFitContextStepTokens  = 1024;
// PrefillScheduleOptions::stall_budget_ms: a minute is far past any step the engine runs.
inline constexpr std::uint32_t kMaximumPrefillStallBudgetMs = 60'000;
// PrefillScheduleOptions::yield_remaining_ms: an hour is past any prefill the context allows.
inline constexpr std::uint32_t kMaximumPrefillYieldRemainingMs = 3'600'000;
// PrefillScheduleOptions::decode_share_percent: beyond this decode would starve the prompt.
inline constexpr std::uint32_t kMaximumPrefillDecodeSharePercent = 90;
// PrefillScheduleOptions::layer_slices: more slices than this leaves a few layers per slice.
inline constexpr std::uint32_t kMaximumPrefillLayerSlices = 16;
inline constexpr std::uint32_t kMaximumPrefillBatchTokens = 65536;
// FlashNextOptions::ngram_keepalive_ms: keep-alive reads run for this long after the last request,
// and the period between them is at most this (a longer one would never fire).
inline constexpr std::uint32_t kNgramKeepaliveWindowMs = 60'000;

struct KvCapacityPolicy {
    KvCapacityMode mode                  = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens        = 2048;
    std::size_t automatic_headroom_bytes = 0;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens, 0};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy
    automatic(std::size_t headroom_bytes = kDefaultKvCapacityHeadroomBytes) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0, headroom_bytes};
    }
};

enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
};

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    DFlash2,
    // Inkling-2's DSpark block drafter (component "dspark"); greedy and sampled requests, draft_tokens 1..7.
    DSpark,
};

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    // Startup-fixed K: 1..15 for MTP, DFlash and DFlash2 (query width K+1).
    std::uint32_t draft_tokens = 0;
    // DSpark (--dspark-window auto|N): the drafter's global layer attends over only the last N context positions, kept
    // in a ring of N (0: the whole context). Only the drafts can change, never the output; at a long context it saves
    // most of the drafter's KV bytes. N is 0 or at least the drafter's sliding window. kDSparkWindowAuto: the whole
    // context when the programs fit beside max_context, else 32768, else 16384 (Inkling-2 picks at startup).
    static constexpr std::uint32_t kDSparkWindowAuto = 0xFFFFFFFFU;
    std::uint32_t dspark_window = kDSparkWindowAuto;
    // --dspark-window was given (auto included): it is refused unless the route is Inkling-2 with --spec dspark, so a
    // window is never accepted and then ignored.
    bool dspark_window_explicit = false;
    ProposalHead proposal_head = ProposalHead::Full;
    // N-gram copy drafting beside DFlash2: when the committed text's tail already occurred in the
    // request (its prompt, a tool result or its own output), a round verifies what followed it,
    // up to this many drafts, instead of the draft model's proposal. Verification licenses every
    // token, so a wrong copy costs throughput and never changes output. 0 disables it. The product
    // flags accept only 15; the Engine accepts 1..15 at least draft_tokens so benchmarks can measure
    // other verify widths. Requires DFlash2.
    std::uint32_t ngram_draft_tokens = 0;
    // Tail tokens a copy must match before it is proposed, 4..64.
    std::uint32_t ngram_min_match = 12;
    // Adaptive draft window beside DFlash2: a second, narrower neural round family of this many
    // drafts is captured next to the `draft_tokens` one, and each round runs whichever the
    // requests' recent acceptance favours. Only the captured window changes a round's cost (a
    // captured graph executes every column whatever the live extent), hence two graphs. 0 disables
    // it. Must be below `draft_tokens`; the product flag accepts 0 or 3. Requires DFlash2.
    std::uint32_t adaptive_draft_tokens = 0;
    // DFlash2 tree verification (--draft-tree): a greedy request's round verifies the best-first tree of the
    // drafter's candidate lattice, as many nodes as the chain had drafts, instead of the one path the selector
    // walked, and accepts the longest branch the target agrees with. The verify width and cost stay the same;
    // more drafts survive. Sampled, penalised and constrained requests and n-gram copy rounds keep the chain.
    // Auto turns it on where it is supported (Muse Glimmer, DFlash2, the BF16 KV cache, one device); On refuses
    // to start elsewhere; Off keeps the chain everywhere.
    enum class DraftTree : std::uint8_t { Auto, On, Off };
    DraftTree draft_tree = DraftTree::Auto;
    // MTP drafts per round by how many requests decode together (--mtp-batch-drafts): entry i is the round's drafts
    // when i + 1 requests share it, and the last entry repeats for wider batches. Each entry is 0..draft_tokens; 0
    // runs a plain step that still advances the MTP head, so the next drafting round drafts from full history. A
    // batch of B requests verifies B x (drafts + 1) columns, and the routed experts of many columns cover most of a
    // mixture-of-experts bank, so wide batches gain from fewer drafts. Only speed changes, never the output. Empty:
    // the measured table where there is one (Qwen3.6-35B-A3B on sm_70), else draft_tokens at every width.
    std::vector<std::uint32_t> mtp_batch_drafts;
    // --mtp-batch-drafts off: draft_tokens at every width, the measured table or not.
    bool mtp_batch_drafts_off = false;
    // --mtp-batch-drafts was given, even as `auto`: refused where it cannot apply (see mtp_batch_drafts_requested).
    bool mtp_batch_drafts_given = false;
    // DSpark (--draft-min-p P): a round's drafts stop before the first whose drafter probability is below P, in [0, 1)
    // (0: off). Only speed changes, never the output.
    float draft_min_p = 0.0F;
    // DSpark (--dspark-adaptive): each round drafts 1 .. draft_tokens, the count a request's recent acceptance and the
    // measured round costs favour. Only speed changes, never the output.
    bool dspark_adaptive = false;
    // DSpark, lossy (--speed fast; CHANGES THE OUTPUT): a greedy round keeps a draft whose target probability is at
    // least this fraction of the target's top token's, in place of the top token (0: exact). Never into or out of a
    // stop token, and never for sampled or constrained requests.
    float dspark_greedy_keep = 0.0F;
    // DSpark (--speed fast): when the drafter's drafts are the start of what followed the latest earlier occurrence of
    // the sequence's last N tokens (prompt or output), the round also verifies the rest of that copy, up to 7 drafts
    // (0: off). Only speed changes, never the output.
    std::uint32_t dspark_lookup_match = 0;
    // Inkling-2 with --spec dflash2 (--draft-model DIR): the DFlash2 drafter's release directory (config.json and
    // model.safetensors, incoai/Inkling-2-Mini-DFlash2), drafting in DSpark's place with the same round options
    // (--draft-tokens 1..7, --draft-min-p, --dspark-adaptive, --speed fast). Empty: no such drafter.
    std::string draft_model;
};

// Any --mtp-batch-drafts setting (auto, off or a list), whether from the command line or set directly.
inline bool mtp_batch_drafts_requested(const SpeculativeOptions& spec) noexcept {
    return spec.mtp_batch_drafts_given || spec.mtp_batch_drafts_off || !spec.mtp_batch_drafts.empty();
}

// Inkling-2's block drafters, which share the DSpark round options: DSpark (the artifact's component), or DFlash2 from
// its release directory (draft_model).
[[nodiscard]] inline bool is_block_drafter(const SpeculativeOptions& s) noexcept {
    return s.backend == SpeculativeBackend::DSpark || (s.backend == SpeculativeBackend::DFlash2 && !s.draft_model.empty());
}

enum class StartupPhase : std::uint8_t {
    EngineStartup,
    CudaInitialize,
    ArtifactInspect,
    TargetPlan,
    WeightsMaterialize,
    WeightsStagingPin,
    TargetFinalize,
    FrontendInitialize,
    ProgramInitialize,
    HostContextPin,
    CudaGraphPrepare,
    EngineFinalize,
    WeightsReencode, // weights read from the artifact and re-encoded at load (Inkling-2's MXFP8 experts)
};

enum class StartupStatus : std::uint8_t {
    Begin,
    Progress,
    Complete,
    Failed,
};

enum class StartupProgressUnit : std::uint8_t {
    None,
    Bytes,
};

struct StartupEvent {
    StartupPhase phase                = StartupPhase::EngineStartup;
    StartupStatus status              = StartupStatus::Begin;
    StartupProgressUnit progress_unit = StartupProgressUnit::None;
    std::uint64_t current             = 0;
    std::uint64_t total               = 0;
    std::uint64_t elapsed_ns          = 0;
};

struct StartupObserver {
    // Startup diagnostics never participate in Engine control flow. Callback exceptions are
    // ignored by the publishing boundary so a logging failure cannot invalidate model startup.
    std::function<void(const StartupEvent& event)> callback;
};

// One session written to the context store, reported from the writer thread.
struct ContextStoreWriteEvent {
    std::string id;
    std::uint32_t tokens = 0;
    std::uint64_t bytes  = 0;
    double seconds       = 0.0;
    // Empty on success.
    std::string error;
};

// Why a request that waited for a stored session did not resume from it.
enum class ContextStoreHydrationFailure : std::uint8_t {
    LoadMiss,          // the store could not read it back: gone, damaged, or the bucket failed
    Deadline,          // the read (or the download before it) did not finish within the wait
    HostCapacity,      // the Host tier could not make room for the image
    HostGeometry,      // room was made, but the image's states found no contiguous Host extents
    Adopt,             // imported, but the cache could not take ownership of the checkpoints
    NotCandidate,      // imported, but the cache did not offer it to the request as a source
    UnusedAtAdmission, // offered, but the request was admitted from something shallower
    InvalidImage,      // the image does not belong to this model or configuration
    Exception,         // anything else that failed while importing it
};
inline constexpr std::size_t kContextStoreHydrationFailureReasons = 9;

[[nodiscard]] inline constexpr const char*
context_store_hydration_failure_name(ContextStoreHydrationFailure reason) noexcept {
    switch (reason) {
    case ContextStoreHydrationFailure::LoadMiss:
        return "load_miss";
    case ContextStoreHydrationFailure::Deadline:
        return "deadline";
    case ContextStoreHydrationFailure::HostCapacity:
        return "host_capacity";
    case ContextStoreHydrationFailure::HostGeometry:
        return "host_geometry";
    case ContextStoreHydrationFailure::Adopt:
        return "adopt";
    case ContextStoreHydrationFailure::NotCandidate:
        return "not_candidate";
    case ContextStoreHydrationFailure::UnusedAtAdmission:
        return "unused_at_admission";
    case ContextStoreHydrationFailure::InvalidImage:
        return "invalid_image";
    case ContextStoreHydrationFailure::Exception:
        return "exception";
    }
    return "unknown";
}

// One failed hydration (a stored session a request waited for and did not resume from), reported
// from the Engine worker.
struct ContextStoreHydrationEvent {
    std::string id;
    ContextStoreHydrationFailure reason = ContextStoreHydrationFailure::LoadMiss;
    std::uint64_t bytes                 = 0; // the image's size
    std::uint64_t fetch_bytes           = 0; // what had to come from the bucket first
    std::uint32_t frontier              = 0; // the prompt position it would have resumed from
    double wait_seconds                 = 0.0;
};

// A durable store for retained sessions, so the context cache survives a restart or a crash.
// Disabled unless a directory is given; requires the context cache and a nonzero Host context
// budget. A retained session is written there when it has been idle for `idle_persist` and (all of
// them) when the Engine shuts down; at start-up the most recently used sessions are restored into
// the Host tier, and a request whose session was evicted reads it back. The store holds only changed
// pieces of each session (see ContextStore), so keeping a long conversation current is cheap.
struct ContextStoreOptions {
    std::filesystem::path directory;
    // Bytes the store may hold; the least recently used sessions are removed beyond it. 0 chooses
    // half of the free space on the volume when the Engine starts.
    std::uint64_t max_bytes = 0;
    // A session unused for this long is removed. Zero keeps sessions until space is needed.
    std::chrono::seconds ttl{std::chrono::hours(24 * 7)};
    // A retained session unused for this long, and not yet written in its current state, is written
    // in the background so a crash loses at most this much of a conversation. Zero disables it
    // (sessions are then written only at shutdown).
    std::chrono::seconds idle_persist{30};
    // Background writes (idle sessions, shared prefixes and write-on-evict) happen only once the
    // Engine has run no request for this long; write-on-evict is then off. Shutdown and unload
    // still write. Zero writes in the background whenever the rules above allow.
    std::chrono::seconds quiet{0};
    // Host RAM the background writer may hold: images queued for it, the one being written and the
    // buffer kept for the next export. An image that does not fit is not copied out (an idle one is
    // streamed once the Engine has nothing to run, which needs no such RAM). Unset: chosen by the
    // model (Qwen3.8-Flash-Next and Qwen4: what the RAM ledger spares, at most 2 GiB; others 2 GiB).
    std::optional<std::uint64_t> buffer_bytes;
    // Upper bound on the time spent restoring sessions into the cache at start-up, and on how long
    // a request waits for its stored session to be read back.
    std::chrono::seconds restore_budget{120};
    // Upper bound on the time spent writing sessions at shutdown.
    std::chrono::seconds flush_budget{60};
    // Write new chunks zstd-compressed (on disk and in the remote) when that saves at least 3 %.
    // Chunks of both forms are always read, so this can be switched either way on an existing store.
    bool compress_chunks = false;
    // A remote copy of the store (an S3-compatible bucket). The directory then caches it: sessions
    // are uploaded in the background, sessions other engines wrote appear in the store, and one
    // evicted from the directory stays available remotely. Null keeps the store local. Expiry
    // there is the bucket's lifecycle rule; `remote_prefix` is prepended to every key.
    std::shared_ptr<ObjectStore> remote;
    std::string remote_prefix;
    // How long shutdown waits for the uploads still queued.
    std::chrono::seconds remote_flush_budget{120};
    // How long a written session waits before it is uploaded. A conversation is written after every
    // turn and each write supersedes the last, so a burst of turns within this costs one upload.
    // A conversation that keeps going is still uploaded this often, and shutdown uploads at once.
    std::chrono::seconds remote_upload_delay{30};
    // Other engines' store directories on the same volume (read, never written): their sessions
    // are imported by hard link within `peer_poll`, so an engine on another GPU of the same box
    // resumes a conversation this one finished without a bucket round trip. See ContextStore.
    std::vector<std::filesystem::path> peers;
    std::chrono::milliseconds peer_poll{250};
    // Called on the writer thread after each session is written. Exceptions are ignored.
    std::function<void(const ContextStoreWriteEvent& event)> listener;
    // Called on the Engine worker for each failed hydration; must return promptly. Exceptions are
    // ignored.
    std::function<void(const ContextStoreHydrationEvent& event)> hydration_listener;

    [[nodiscard]] bool enabled() const noexcept { return !directory.empty(); }
};

// A host-side failure of the Engine worker, reported from the worker thread after the Engine has
// recovered from it or latched. `message` is the exception text, which is operator diagnostics
// and must not be forwarded to API clients.
struct EngineFaultEvent {
    std::string message;
    // The execution unit that threw: "boundary", "admission", "control", "prefill" or "decode".
    std::string unit;
    // The requests the failure was delivered to: the running lanes and the one materializing.
    std::vector<std::uint64_t> request_ids;
    std::vector<std::uint32_t> lanes;
    // Requests still queued that the latch fails as well; empty when the Engine recovered, since
    // recovery keeps the queue.
    std::vector<std::uint64_t> queued_request_ids;
    // True: the failure was confined to the one request being admitted (planned, or its binding
    // started), which alone received it. No other request was affected and the Engine neither
    // recovered nor counted the failure toward the latch.
    bool contained = false;
    // False: the Engine recovered and keeps serving. True: it is now permanently unavailable.
    bool latched = false;
    // Why recovery was refused; set only when latched.
    std::string latch_reason;
    // Failures in the current streak, this one included, and the count that latches.
    std::uint32_t consecutive_failures         = 0;
    std::uint32_t maximum_consecutive_failures = 0;
};

// One sighting of a NaN, an infinity or an out-of-range value by the numeric tripwire.
struct NumericTripwireEvent {
    // A finished, single-line, human-readable description; log this.
    std::string message;
    // Where the first bad value was found, e.g. "final logits (...)".
    std::string site;
    // Flat element index of the first bad value within the probed tensor, and the value itself.
    std::uint32_t element_index = 0;
    float value                 = 0.0F;
    // Bad elements counted this round across every probe.
    std::uint32_t offending_elements = 0;
};

// A debugging aid for the speed-for-quality trades: small probes at a few points of every decode
// round look for NaN, infinity and |x| above `abs_limit`, and report the first sighting through
// `listener`. Generation is never interrupted. Off by default; when off nothing is launched and
// the CUDA Graphs are unchanged. Qwen3.5-family models on a single device only.
struct NumericTripwireOptions {
    bool enabled = false;
    // FP16's largest finite value: a BF16 or FP32 activation beyond it would overflow an FP16 state.
    float abs_limit = 65504.0F;
    // Called on the worker thread, after the round's synchronisation, at most once per new site
    // and then once per 256 flagged rounds. Must be quick; exceptions are ignored.
    std::function<void(const NumericTripwireEvent& event)> listener;
};

struct ContextCacheOptions {
    // Controls cross-request history reads and writes. Request pause/replay resources remain
    // available when history is disabled.
    bool enabled = true;
    // Extra Device StateImage slots beyond max_concurrency. Defaults to max_concurrency.
    std::optional<std::uint32_t> device_state_slots;
    // Shared Host quota for StateImages, KV, pause snapshots and in-flight destinations. Native
    // startup defaults to 8 GiB plus eight Host StateImages using the model's actual layout.
    // This does not bound total process RAM.
    // Engine::options() returns both resolved capacities after construction.
    std::optional<std::size_t> host_capacity_bytes;
    // Sizes host_capacity_bytes from the host memory available once the model is loaded, and
    // refuses an explicit host_capacity_bytes. Engine::options() returns the resolved capacity
    // with this flag cleared.
    bool auto_host_cache = false;
    // Bytes of host_capacity_bytes that only pause snapshots may use (a pause for memory, or a
    // prefill yielding to the queue). Cached history never fills them, so a pause finds room
    // without evicting it. Zero (default): snapshots compete with cached history for the whole
    // budget. Must be smaller than host_capacity_bytes. Qwen3.5-family models only.
    std::size_t host_pause_reserve_bytes = 0;
    // Memory left unpinned beneath whatever is available when auto_host_cache sizes the tier.
    std::size_t host_cache_reserve_bytes = kDefaultHostCacheReserveBytes;
    // An upper bound on what auto_host_cache pins, applied after the reserve. Empty: no bound, so a
    // machine with a lot of free memory pins nearly all of it. Set it where memory is shared with
    // other tenants (a rented GPU box): the reserve only protects the memory still to be used, not
    // what a neighbour may want of the host's.
    std::optional<std::size_t> host_cache_max_bytes;
    // An upper bound on what auto_host_cache pins as a share (1-100) of the machine's total memory
    // (the smaller of physical memory and the container's cgroup limit). Unlike the reserve and the
    // cap it does not depend on what happens to be free at startup, so it is the predictable way to
    // share a box. It only lowers the budget: the reserve and the available memory still apply.
    std::optional<std::uint32_t> host_cache_percent;
};

// How a lossy prefill shortens a long cold prompt (docs/maintainer/lossy-long-prefill.md).
enum class LossyStrategy : std::uint8_t {
    // A scout pass scores blocks of the prompt and only the kept blocks are prefilled.
    Select,
    // Opt-in alternative: the middle of the conversation is replaced by one deterministic summary
    // message (the rule-based projector of hermes-vcc-engine) and the result is prefilled as an
    // ordinary exact prompt. Ignores the selection knobs below.
    Summary,
};

// The summary strategy's coldness probe for one long prompt: no private conversation record would
// serve it (cold: summarised), one would (warm), or the worker did not answer in time (timeout,
// treated as warm).
enum class LossySummaryProbe : std::uint8_t { Cold, Warm, Timeout };

// Lossy long-prompt prefill: past a threshold, a cheap scout pass scores blocks of the prompt and
// only the kept blocks are prefilled (the rest never enter the KV cache). Off by default. The
// selection defaults (filter layer 7, keep 0.3, block 64) are the fastest point that passed every
// gate of the 2026-10-25 sweep (docs/maintainer/lossy-long-prefill.md, "Results").
struct LossyPrefillOptions {
    // Prompts whose part after the product prompt (the leading System/Developer messages and tools)
    // has more than this many tokens are filtered. 0 (the default) is off.
    std::uint32_t min_tokens = 0;
    // Share of the filtered part's blocks to keep, in (0, 1].
    float keep_fraction = 0.3F;
    // Full-attention layer whose scores pick the blocks (checked against the model at startup).
    std::uint32_t filter_layer = 7;
    // Block size in tokens: a multiple of 16, at least 16.
    std::uint32_t block_tokens = 64;
    // Tokens at the end and at the start of the filtered part that are always kept.
    std::uint32_t recent_tokens = 4096;
    std::uint32_t head_tokens   = 256;
    // Trailing query rows that score the blocks, 1..256.
    std::uint32_t query_rows = 64;
    // Score pooling: each token's score becomes the max over a centred window of this many tokens
    // (odd; clamped at the ends) before blocks are summed, so a block next to a high-scoring token
    // ranks higher. 1 is no pooling.
    std::uint32_t pool_window = 33;
    // Skip rule: when the kept tokens (the forced and always-kept ones, or the keep budget if
    // larger) would exceed this share of the filtered part, keep everything (an ordinary full
    // prefill after the scout). In (0, 1], at least keep_fraction.
    float skip_fraction = 0.8F;
    // Run the scout GEMMs with int4 activations.
    bool scout_a4 = false;
    LossyStrategy strategy = LossyStrategy::Select;
    // Summary strategy: the summary's budget in tokens, min(0.06 x max_context, this), at least
    // 1,500.
    std::uint32_t summary_max_tokens = 8000;

    [[nodiscard]] bool enabled() const noexcept { return min_tokens > 0; }
};

// Which resident request's prefill takes the next prefill turn.
enum class PrefillOrder : std::uint8_t {
    // Prefilling lanes take turns in rotation, one step each.
    Rotate,
    // Shortest first, with aging: the lane with the earliest prefill deadline goes first, a
    // request's deadline being when it was submitted plus what its prefill costs alone (the cost
    // model's prediction at admission, a lossy prompt's as filtered). A short prompt gets an early
    // deadline and overtakes a long one; time spent waiting ages a long one, so a prompt submitted
    // later than a long one's deadline never overtakes it. The long one is never passed over for
    // good, but it waits for all the work submitted before its deadline, which is not capped.
    Shortest,
};

// How a long prefill shares the GPU with lanes that are already generating. Off by default.
struct PrefillScheduleOptions {
    // The Engine runs one prefill step per worker cycle, so a stream that decodes next to a prefill
    // is paused for a whole step (about 1.5 s at --prefill-chunk 4096 on a 3090). A nonzero budget
    // cuts a step's size, whenever another lane is decoding, so the cost model predicts it to take
    // at most this many milliseconds. Steps run in multiples of 128 tokens and never below 512.
    // A smaller step is slower per token (the cuBLAS prefill route's dequantise pass is
    // weight-sized), so this trades the prompt's own speed for the other streams' latency.
    // 0 (the default) always runs the planned --prefill-chunk. At most 60,000.
    std::uint32_t stall_budget_ms = 0;
    // A fresh request never preempts a resident one, so with every lane busy it waits for the
    // lane's request to finish: behind a 100,000-token prompt, about a minute. A nonzero value lets
    // the request at the head of the queue pause a prefill that still has at least this many
    // milliseconds of work left (as the cost model predicts it), when the newcomer's own prefill
    // costs at most a quarter of that. The paused prefill keeps its progress as a snapshot and
    // resumes behind the newcomer. A request is paused for this at most four times, a prompt with
    // media is never paused, and a pause that cannot save the prefill's progress is not made.
    // 0 (the default) never pauses a prefill for the queue. At most 3,600,000.
    std::uint32_t yield_remaining_ms = 0;
    // After each prefill step, while another lane is decoding, run decode rounds until they have
    // used this percent of the time the step took before the next step starts. At 50, a 1.5 s step
    // is followed by 1.5 s of decode rounds, so a stream gets a burst of tokens after every step
    // instead of one, and the prompt takes about twice as long while it lasts. It does not shorten
    // the longest gap between a stream's tokens (the step still runs whole); combine it with a
    // stall budget for that. Rounds shorter than the debt cannot starve the prompt: after 4,096
    // deferred turns in a row a step runs regardless. 0 (the default) keeps one round per step;
    // at most 90.
    std::uint32_t decode_share_percent = 0;
    // While another lane is decoding, run each text prefill chunk as this many slices of
    // consecutive layers and let that lane's decode round run between slices, so its next token
    // waits a slice (a step's time divided by this) instead of the whole step. The chunk keeps its
    // size, so the cuBLAS route's weight dequantise pass is still paid once per chunk: this is the
    // way to short gaps that does not slow the prompt down the way a small --prefill-chunk or a
    // stall budget does. It costs two copies of the residual stream per slice boundary (a few
    // dozen MB at 4096 tokens, well under a millisecond) and one extra decode round per boundary
    // while the neighbour lasts. A chunk with media, a DFlash backend or a pipeline split runs
    // whole. 0 or 1 (the default) never slices; at most 16.
    std::uint32_t layer_slices = 0;
    // Qwen3.5/3.6 models: run the prefill steps of several waiting prompts as one batched step of
    // at most this many prompt tokens (and at most one --prefill-chunk). Each layer's attention or
    // Linear Attention runs per prompt and its FFN once over all of them, so its weights are read
    // once per batch instead of once per prompt; on the MoE model, where they are most of a
    // layer's bytes, a burst of short prompts prefills faster. A prompt joins only with its whole
    // remaining text (no media, lossy prefill, logprobs, grammar, LoRA, control vector or DFlash
    // backend), so long prompts still prefill alone. Batched results match solo prefill to the FFN
    // kernels' rounding, not bit for bit: their routes depend on the batch's width. Not combined
    // with a stall budget, a decode share or layer slices. 0 (the default) never batches.
    std::uint32_t batch_tokens = 0;
    // Two prefills in rotation on one GPU finish no sooner than one after the other (a prefill
    // step already uses the whole card), so rotation only delays the first to finish. Shortest
    // runs them one at a time, shortest deadline first; see PrefillOrder. Rotate by default.
    PrefillOrder order = PrefillOrder::Rotate;
};

struct ContextCostOptions {
    // Empty selects generic defaults plus any matching values compiled into the binary. A
    // nonempty runtime preset independently overrides its matching machine transfer and
    // artifact-prefill components; absent entries retain the preceding numerical layer.
    std::filesystem::path preset_path;
};

enum class VisionResidency : std::uint8_t {
    Resident, // fixed Vision GPU allocations for the process lifetime
    Overlay,  // tower host-pinned; each image borrows device memory inside a bounded window
};

// A phantom-kv prompt graft: a hidden conversation prefix (e.g. a system turn plus an assistant
// acknowledgement) that sits in front of every request selecting it. `path` names the safetensors
// container; its metadata sidecar is the same path with a .json extension. The graft's tokens occupy
// positions [0, n) and the request's own rendered prompt starts at position n, exactly as if the
// hidden turn had been sent as text. They count toward max_context and the reported prompt tokens.
struct GraftSource {
    std::string name;
    std::filesystem::path path;
};

// A LoRA adapter (PEFT format) a request may select by name through PromptOptions::lora. `path`
// is the adapter directory holding adapter_config.json and adapter_model.safetensors (either file
// inside it is accepted too). The adapter is applied unmerged, y += (alpha / r) * B(A x), to the
// projections it targets, so one Engine serves the base model and every loaded adapter. Qwen3.5 /
// 3.6 / 3.8 dense text models only.
struct LoraSource {
    std::string name;
    std::filesystem::path path;
};

// Qwen3.8-Flash-Next (Qwen4ExpForCausalLM) only; a dense model refuses any of these that is set
// (runtime::validate_flash_next_options_unused) rather than ignoring it, except hot_embedding_rows.
struct FlashNextOptions {
    // DeepSeek-V4.1-Flash only (--engram-dir): the folder `python3 -m tools.convert.dsv4_engram_volume` wrote (the
    // Engram volume, the token map and engram.json). Empty falls back to NINFER_DSV4_ENGRAM_DIR, then to no Engram
    // (layers 1 and 14 then run without their injection, at reduced quality).
    std::filesystem::path engram_dir;
    // The per-layer n-gram embedding volume. Empty uses `<artifact>.ngram`.
    std::filesystem::path ngram_volume_path;
    // Milliseconds of volume idleness after which one 4 KiB block is read to keep the drive from
    // sleeping (SSDs drop into a slow power state after about 100 ms idle), for a minute after the
    // last request; 0 turns the keep-alive off. Changes timing only, never the output.
    std::uint32_t ngram_keepalive_ms = 40;
    // Presence bits for the options above and below whose default is a real value, so a flag typed
    // with that very value (--ngram-keepalive-ms 40) is still known to be set. The CLI parser sets
    // them; only the dense-model refusal reads them. They change nothing for Flash-Next.
    bool ngram_keepalive_ms_set   = false;
    bool ram_headroom_bytes_set   = false;
    bool cpu_verify_workers_set   = false;
    bool prefill_cpu_max_columns_set = false;
    // --ngram-ram-mib N|auto: hold up to this many bytes of the n-gram volume's blocks in RAM, so a
    // prompt's rows in them are copied instead of read from the drive (a cold prompt's read shrinks
    // by the held fraction). Only what the RAM ledger spares after the experts, the context cache,
    // every other planned allocation, the reserve and a further 2 GiB; kNgramRamAuto takes all of
    // that. 0 (the default) is off. Loaded in the background after startup. The same output.
    static constexpr std::uint64_t kNgramRamAuto = ~std::uint64_t{0};
    std::uint64_t ngram_ram_bytes = 0;
    // The VRAM expert cache's saved state: read at startup to fill the cache with the experts the
    // last session used most (warm start), written at shutdown and between requests every 10
    // minutes. Empty uses `<artifact>.expert-state`; `save_expert_state = false` neither reads nor
    // writes it.
    std::filesystem::path expert_state_path;
    bool save_expert_state = true;
    // A default expert state shipped beside the model, for a fresh install: read (never written)
    // only when the saved state above is missing or belongs to another artifact, and accepted for
    // any copy of the artifact because its identity is the artifact id. Empty uses
    // `<artifact>.expert-state.default`; no such file ships yet, and a missing one changes nothing.
    // `save_expert_state = false` reads it no more than the saved state.
    std::filesystem::path default_expert_state_path;
    // Device memory the expert cache leaves free for the display and other programs once every
    // fixed allocation is made. Empty: 512 MiB with a display attached, 256 MiB headless.
    std::optional<std::uint64_t> vram_headroom_bytes;
    // At most this much device memory for the expert cache (measurement; empty: what fits).
    std::optional<std::uint64_t> expert_cache_bytes;
    // Physical Host memory left free for Windows and other programs once every expert is pinned;
    // startup refuses when it cannot be kept.
    std::uint64_t ram_headroom_bytes = 2ULL << 30;
    // Linux only. Every expert and weight is pinned with cudaHostAlloc, which the Linux CUDA driver
    // may refuse once the process's RLIMIT_MEMLOCK is below the total pinned (a Windows host has no
    // such limit). Startup normally refuses up front with a clear message rather than a raw
    // cudaHostAlloc failure part-way through loading. Some containers (confirmed on a Vast.ai
    // rental, 2026-11-10) cap RLIMIT_MEMLOCK far below what any Flash-Next load needs and give no
    // way to raise it, even to root, from inside the container. This flag skips that preflight
    // refusal and lets the real cudaHostAlloc calls decide, the same way the Windows WDDM page-lock
    // cap is already only a warning (memory_plan.h's pin_cap): if a pin genuinely fails, it still
    // fails loudly there, with its own error, never by silently continuing on unlocked memory --
    // cudaHostAlloc has no partial-success return. Off by default: a clear preflight refusal reads
    // better than a raw allocator error on hosts where raising the limit is possible.
    bool allow_unlocked_host_memory = false;
    // Keep only the routed experts the VRAM expert cache does not hold in host RAM, plus spare slots
    // (--partial-ram-residency), instead of pinning every expert: the hottest are read from the
    // artifact straight into VRAM and live only there, and an expert evicted from VRAM is first
    // copied back into a RAM slot. Lets packs whose experts exceed RAM load (the IQ3 packs on 64 GB).
    // The same outputs, bit for bit. The expert cache keeps its startup size (no VRAM monitor), the
    // whole KV is mapped at startup, and prefill runs without the expert stream (slower long
    // prompts). Off: every expert is pinned, or startup refuses.
    bool partial_ram_residency = false;
    // Tokens of KV backed at startup; requests needing more borrow it from the expert cache (0:
    // 32,768). Measurement and tests.
    std::uint32_t kv_base_tokens = 0;
    // MTP speculation (--spec mtp): the draft-length policy's cost of one more verified column
    // relative to a plain round, and a measurement mode that always drafts --draft-tokens.
    double mtp_width_cost = 0.38;
    bool mtp_fixed_drafts = false;
    // MTP speculation for constrained requests (JSON schema, grammar, and every request that
    // offers tools, whose whole output follows the tool-call grammar), with one grammar mask per
    // verified position, as the Qwen3.5 path does. Unset: on whenever --spec mtp is.
    // --mtp-constrained sets it (and needs --spec mtp); --no-mtp-constrained turns it off, so a
    // constrained request decodes plain rounds.
    std::optional<bool> mtp_constrained;
    // Basalt's joint-acceptance draft length (--mtp-joint-acceptance; needs --spec mtp): each round
    // drafts --draft-tokens and verifies the longest prefix whose estimated chance of being accepted
    // whole, from each draft's probability, stays above a per-request adaptive threshold. Off: the
    // acceptance-estimate policy picks the count before drafting.
    bool mtp_joint_acceptance = false;
    // Drafts one step at a time under --mtp-joint-acceptance (--mtp-staged-drafts; needs it): a
    // round stops drafting once the joint chance of the drafts so far falls below the threshold,
    // since no later draft could then be verified. The verified drafts, and so the output, are the
    // same; a round pays a host sync per extra step instead of always running --draft-tokens steps.
    // Off: every round drafts --draft-tokens in one graph.
    bool mtp_staged_drafts = false;
    // The MTP drafter's reduced draft vocabulary (--mtp-draft-vocab PATH|auto|tokenizer|off;
    // Flash-Next with --spec mtp). The drafter scores only the listed rows of the output head and
    // proposes only those tokens; verification is unchanged, so output is the same token for token,
    // though acceptance drops where the list is thin. "tokenizer" derives the list from the
    // artifact's tokenizer (models::qwen4_exp::tokenizer_draft_vocab: every id below 65,536, the CJK
    // ids below 120,000 and the added tokens) on any card; "auto" (the default) means "tokenizer" for
    // Qwen4-35B-A3B on every card and for the other models on a Tesla V100 (sm_70), "off" elsewhere; a path reads that file of int32 token ids on any card
    // (startup fails when it does not load); "off" keeps the full head.
    std::string mtp_draft_vocab = "auto";
    // Batches a genuine draft-and-verify across every eligible row when two or more lanes decode
    // together (--mtp-rows-verify; needs --mtp-joint-acceptance), instead of always falling back to
    // a plain round. Off by default: a known bug (docs/maintainer/mtp-multi-row-lanes-design.md)
    // currently leaves one row's acceptance near zero once two rows speculate together, making
    // 2-lane aggregate decode slower than the plain-round fallback; correctness is unaffected.
    bool mtp_rows_verify = false;
    // Read the anchor column's n-gram rows into the volume's host cache while the draft graph runs
    // (--ngram-prefetch; needs --spec mtp), so verification's row read finds them cached. The rows
    // and the output are unchanged; only when the host reads them moves. Off: verification reads
    // them all.
    bool ngram_prefetch = false;
    // Run each MoE block's shared expert on a second CUDA stream beside the routed experts (high
    // priority in eager calls; graph replays ignore it), joined before they are combined
    // (--shared-expert-stream). Designed to give the same outputs, bit for bit (not yet checked on
    // a GPU); the workspace grows by the shared expert's Linear scratch at its widest call.
    bool shared_expert_stream = false;
    // Keep only the token embedding's first N rows (the lowest ids, the most frequent tokens) in VRAM
    // (--hot-embedding-rows N; Basalt keeps 8192): the whole table moves to the pinned host block,
    // the GPU reads the other rows over PCIe; the VRAM saved (Flash-Next ~311 MiB at 8192) goes to
    // the expert cache, on Qwen3.8-27B (Q4 table, one GPU; ~600 MiB) to the KV cache. The same
    // embedding values, bit for bit. 0: the table stays in VRAM. At most the vocabulary.
    std::uint32_t hot_embedding_rows = 0;
    // Read the GatedDeltaNet's 16 key heads for its 48 value heads in place, through the GGUF's tiled
    // head map (value head h reads key head h % 16), instead of copying them to one key head per value
    // head first (--gdn-head-map): 216 copies a decode token fewer, and MTP's GDN replay records hold
    // a third of the key heads. The same output, bit for bit.
    bool gdn_head_map = false;
    // Cast each routed-expert call's input to A8 once (--moe-precast-input) instead of in every one
    // of its gate/up thread blocks (40 per expert): the same codes, so the same output bit for bit;
    // the call's workspace grows by about 2.8 KiB a column.
    bool moe_precast_input = false;
    // Compute the routed experts' gate/up rows from registers (--moe-gate-up-registers): a grid that
    // stays resident loops over the rows, a warp loads one gate and one up row straight into
    // registers and splits their last sub-blocks across its two half-warps. The same arithmetic in
    // the same order, so the same output bit for bit. Reads the precast input, so it requires
    // moe_precast_input.
    bool moe_gate_up_registers = false;
    // Route and dispatch the routed experts of a call of at most 8 columns (decode, MTP rounds) in
    // one launch instead of two (--moe-fused-route), with each expert's columns in a fixed order. The
    // same routing and the same output, bit for bit.
    bool moe_fused_route = false;
    // Compute some of each MTP verification round's non-resident routed experts on the CPU
    // (--cpu-verify-misses; needs --spec mtp): per layer up to 4 misses, the fewest-column ones,
    // a third of them left on the GPU, computed by a worker team of cpu_verify_workers threads
    // (--cpu-verify-workers, 1..64) while the GPU runs the other experts and the shared expert,
    // instead of reading them over PCIe. The CPU's arithmetic equals the GPU's bit for bit, so the
    // same output. Plain decode and prefill are unchanged. cpu_verify_workers also sizes the team
    // of prefill_cpu_share (one CPU miss service serves both).
    bool cpu_verify_misses           = false;
    std::uint32_t cpu_verify_workers = 6;
    // In prefill and forced-token calls (--prefill-cpu-share F), of each layer's n non-resident
    // routed experts, round(F * n) (halves up), the ones with the fewest columns first and none of
    // more than 8, are computed by the CPU miss service's cpu_verify_workers threads while the GPU
    // stages and runs the others, instead of reading them over PCIe. A call that streams its experts
    // ahead of time (512 tokens or more) instead leaves the share F of each layer's experts with the
    // lowest expert-cache use counts out of the stream, and the CPU computes every one of those misses
    // with at most 8 columns. F = num / den in [0, 1];
    // num 0 (the default) is off; Basalt's default 0.6 is 3 / 5. The CPU's arithmetic equals the
    // GPU's bit for bit, so the same output. den is at most 32767.
    struct Fraction {
        std::uint32_t num = 0;
        std::uint32_t den = 1;
    };
    Fraction prefill_cpu_share{};
    // Prefill calls of at most this many columns hand the CPU every miss it can take (share 1),
    // whatever prefill_cpu_share is (--prefill-cpu-all-columns; needs a nonzero share). Their
    // missed experts are routed few tokens each, which the CPU computes faster than a slow PCIe link
    // copies the experts. 0 (the default) is off. The same output, bit for bit.
    std::uint32_t prefill_cpu_all_columns = 0;
    // The widest miss of a prefill call the CPU takes (--prefill-cpu-max-columns, 1..64; needs a
    // nonzero share). A miss wider than 8 columns goes as ceil(columns / 8) jobs of 8, so a cold
    // expert routed many tokens is computed beside the GPU instead of copied over PCIe inside its
    // layer. 8 (the default) keeps the CPU job width. The same output, bit for bit.
    std::uint32_t prefill_cpu_max_columns = 8;
    // Run an MTP verification commit's GDN replay fold (the accepted columns folded into the
    // recurrent state) on a stream of its own (--gdn-async-commit; needs --spec mtp), beside the
    // drafter's catch-up and next drafts and the host's work; the next round's forward waits for it.
    // A commit that ends the request folds before the round is reported. The same state, bit for bit.
    bool gdn_async_commit = false;
    // Int8 copies of every hyper-connection mixer's matrices (--hc-int8), made at startup from the
    // BF16 weights with one binary16 scale per 32 values; mixer calls of up to 16 columns (decode,
    // MTP drafts and verification, and prefill calls that short) read them, about 0.53x the bytes
    // per call; calls of more than 16 columns keep the BF16 weights, bit for bit. CHANGES THE
    // NUMERICS (the weights are rounded); the BF16 weights stay loaded, so it costs about 0.68 GB
    // of VRAM (fewer expert frames). Off: BF16, except for Qwen4-35B-A3B (hidden size 2048, routed
    // experts) on sm_80 and newer, where it and hc_fused_read are on unless no_hc_int8 whenever the
    // expert cache still holds 95% of the experts beside the copies (the Program checks at startup).
    bool hc_int8 = false;
    // Keep the BF16 mixers where the model turns hc_int8 and hc_fused_read on by default
    // (--no-hc-int8; Qwen4-35B-A3B). Refused beside hc_int8 or hc_fused_read.
    bool no_hc_int8 = false;
    // One fused read per decode-width routed-expert block input (--hc-fused-read; requires hc_int8):
    // the attention block's inject, the int8 mixer, the router with its top-10 and dispatch, and the
    // A8 cast of the mixer's output in three launches instead of five to seven. Bitwise the outputs
    // of hc_int8 alone. Off: the separate Ops.
    bool hc_fused_read = false;
    // Run a single-request decode round (and an MTP verification) as one CUDA graph instead of two
    // around the n-gram row read (--ngram-flag-wait): a one-thread kernel before the PLE layer spins
    // on a flag in mapped host memory until the host has read the round's rows into the pinned block
    // and raised it, then the graph copies them in and runs the rest. The same kernels on the same
    // data, so the same output bit for bit. A host that does not raise the flag within 1 s ends the
    // request with an error. Two-lane rounds and runs without CUDA graphs keep the two parts.
    bool ngram_flag_wait = false;
    // The dense GGML linears' int8 tensor-core decode route (--ggml-decode-mma): calls of at most 8
    // columns (decode, MTP drafts and verification, two-lane rows) compute 16 rows by 8 columns per
    // mma.sync instruction from weights staged in shared memory, instead of the dp4a GEMV. The same
    // A8 cast and the same exact integer products; the scale terms are summed in another fixed order,
    // so CHANGES THE NUMERICS slightly (FP32 rounding only; still independent of the batch width).
    // Prefill is unchanged. No memory. Off: the dp4a route.
    bool ggml_decode_mma = false;
    // The context cache's NVMe tier: a scratch file of up to this many bytes holds the checkpoints,
    // with the Host context budget as its RAM cache (a zero Host budget then reuses prefixes from
    // disk alone); 0: none. The file is created in `context_nvme_dir` (empty: beside the artifact),
    // grows with what is written, and is removed at exit. Its size is capped at half the volume's
    // free space at startup.
    std::uint64_t context_nvme_bytes = 0;
    std::filesystem::path context_nvme_dir;
    // Resident resume (on by default; --no-resident-resume turns it off): with one lane, a finished
    // request's state stays on the GPU, and the conversation's next turn, which the context cache
    // resumes from that request's endpoint checkpoint, continues from it without copying the
    // checkpoint back from the Host tier (about 430 ms at 112K tokens over a PCIe x4 link). Anything
    // else that binds the lane, or takes its KV pages, falls back to the restore. The same output,
    // bit for bit; no memory (the pages go back to the pool as before).
    bool resident_resume = true;
};

// Where a suspended model's retained device state waits in host memory.
enum class SuspendSnapshotMemory : std::uint8_t {
    // Ordinary memory allocated at suspend, sized to the live bytes, freed after the resume.
    Pageable,
    // One page-locked block reserved at startup for the largest snapshot: transfers at bus speed,
    // at the cost of that much host memory for the life of the Engine.
    Pinned,
};

// Where a resume takes the weights from.
enum class SuspendWeightSource : std::uint8_t {
    // Read again from the artifact the Engine loaded, whose files stay open while it runs.
    Artifact,
    // A host copy taken at suspend, kept in the snapshot memory: as much host memory as the device
    // weights while suspended, in exchange for a resume at bus speed.
    Host,
};

// Adapted from NInfer-all 0dcb1da9 include/ninfer/types.h (Apache-2.0).
struct ModelSuspendOptions {
    // Engine::suspend and Engine::resume: every device allocation the model owns sits at fixed
    // addresses whose physical memory a suspend gives back to the device while captured graphs and
    // tensor views stay valid. Needs CUDA virtual memory management on every device.
    bool enabled                          = false;
    SuspendSnapshotMemory snapshot_memory = SuspendSnapshotMemory::Pageable;
    SuspendWeightSource weights           = SuspendWeightSource::Artifact;
    // Default for a suspend that does not say: a generation request arriving while suspended
    // resumes the model and then runs, instead of failing as Unavailable.
    bool auto_resume = true;
};

// Whether EngineOptions::prefill_cublas starts on. On sm_70 builds the route runs in FP16 on the
// tensor cores with every group scale exact (ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu), so
// it is not a quality trade there -- +0.007% perplexity against the A16 reference on a V100, 7.6x
// faster -- and the integer routes it replaces run emulated mma; elsewhere it is the int8 trade
// and stays opt-in. Keyed on the build's target, which every in-tree consumer of this header shares.
#if defined(NINFER_SM70)
inline constexpr bool kPrefillCublasDefault = true;
#else
inline constexpr bool kPrefillCublasDefault = false;
#endif

// Whether EngineOptions::verify_a8 starts on: the int8-activation dp4a streaming GEMV exists only
// in sm_70 builds (ops/linear/common/stream_dp4a.cuh), where it keeps speculative verify widths at
// the cost of the weight stream; the setting is inert elsewhere.
#if defined(NINFER_SM70)
inline constexpr bool kVerifyA8Default = true;
#else
inline constexpr bool kVerifyA8Default = false;
#endif

struct EngineOptions {
    std::filesystem::path artifact_path;
    std::filesystem::path chat_template_path;
    std::size_t grammar_cache_bytes    = 256ULL * 1024 * 1024;
    EnginePurpose purpose              = EnginePurpose::Generation;
    int device                         = 0;
    // Empty or one entry keeps the single-device route and `device` selects it. Several entries
    // split the model's layers into that many pipeline stages, one per device, in the given order:
    // the first holds the embedding, head and round state. Matching compute capability is required
    // at construction; peer access is only probed and recorded as a capability -- boundary
    // transfers stage through pinned host memory when it is unavailable.
    std::vector<int> devices;
    // Layers per stage, one count per entry of `devices`. Empty lets the engine choose from each
    // device's free memory.
    std::vector<std::uint32_t> stage_layers;
    std::uint32_t max_context          = 2048; // Logical ceiling of one request or score window.
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    // Nonzero makes max_context a ceiling (Generation only; kv_capacity must be explicit and equal
    // to it): when the plan at max_context does not fit the device memory free after the weights
    // less kFitContextHeadroomBytes, construction lowers max_context and kv_capacity together to
    // the largest multiple of kFitContextStepTokens that does, never below this floor, and fails
    // with the missing amount when not even the floor fits. The options then hold the result.
    std::uint32_t fit_context_floor    = 0;
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    // Admission normally reserves only a fresh prompt's first prefill chunk. When on, a prompt
    // whose whole KV need cannot fit beside the pages resident requests hold waits in the queue
    // instead of starting: it would fill the pool, be paused, and (without a Host snapshot)
    // recompute its history. Off by default; a request is always admitted when none is resident.
    bool admission_fit_check           = false;
    // Cache-affinity overtake. When on, a waiting request whose prompt resumes a prefix already
    // held on the device (a reusable checkpoint it may take over or that its session left, with no
    // Host-to-device copy) may be admitted ahead of older waiters; each waiter can be passed this
    // way at most four times. Off by default (plain FIFO with the resource bypass allowance).
    bool admission_affinity            = false;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 1024;
    // Opt-in: Inkling-2 ignores prefill_chunk and picks the widest of 2048, 1024, 512 and 256 whose programs fit
    // beside max_context. Off, every route runs the prefill_chunk set here; the CLI and serve turn it on when
    // --prefill-chunk is omitted.
    bool prefill_chunk_auto            = false;
    // Zero (off), or a multiple of prefill_chunk: a long prefill leaves a private LongAnchor
    // checkpoint every this many tokens, so a request that loses its pause snapshot replays from
    // the nearest anchor instead of from the root. Needs the context cache; each owner keeps its
    // newest four anchors. Qwen3.5-family models only.
    std::uint32_t progress_anchor_tokens = 0;
    // With progress_anchor_tokens: publish the anchors as SharedPrefix checkpoints instead of private
    // ones, so a request that is cancelled part-way (a client timeout or disconnect) leaves its work
    // for the retry, or for any request with the same prefix. A request keeps its two newest anchors
    // and releases an older one unless something has reused it. Off by default.
    bool progress_anchors_shared = false;
    KvCacheStorage kv_cache            = KvCacheStorage::BFloat16;
    // A per-layer KV cache (--kv-dtype rk4v4x8,int8x8; see parse_kv_layer_spec): one INT8-family
    // storage per full-attention layer, in model order, with kv_cache Int8Group64 (the MTP layer's).
    // Empty: every layer stores kv_cache. Qwen3.5-family models only; it must name every
    // full-attention layer and mix at least two formats.
    std::vector<KvCacheStorage> kv_layers;
    // Value centring of the 4-bit KV value planes (rk8v4, rk4v4 layers; Qwen3.5-family models):
    // each attention layer's calibrated value mean is subtracted before the values are stored and
    // added back to the attention output. Exact in real arithmetic; it shrinks the int4 rounding
    // (docs/maintainer/kv-value-centring.md). "auto" uses the means shipped for the artifact's
    // model and does nothing for a model without them; "off" disables it; anything else is the
    // path of a means file (ninfer-perplexity --write-kv-value-means), which must match the model.
    std::string kv_value_means = "auto";
    // CausalScoring only: averages every full-attention layer's values over all scored tokens and
    // writes the means file here after each scored window. Centring is off while capturing.
    std::string kv_value_means_capture;
    SpeculativeOptions speculative;
    // Relaxed drafting (opt-in; CHANGES THE OUTPUT DISTRIBUTION). Under sampling, a draft whose
    // final target probability (after penalties, mask, top-k, min-p, top-p and temperature) is at
    // least P is kept even when the exact speculative rule would have rejected it, so that row is
    // greedy. nullopt keeps the exact acceptance kernels and refuses requests that ask for it; a
    // value in [0,1] selects the relaxed kernels and is the default P of requests that do not set
    // SamplingOverrides::relaxed_drafting (0: exact unless the request asks). Never applies to
    // greedy rows, constrained rows, tokens inside a tool call or drafted added tokens. Needs a
    // speculative backend.
    std::optional<float> relaxed_drafting;
    // Draft-head context rows (opt-in; 0 = off). The reduced proposal head scores only its
    // frequency-sorted token subset, so a name or identifier outside it can never be drafted. With
    // N > 0 the Qwen3.5 Program keeps up to N ids that the requests' prompts and generated text
    // hold and the subset lacks, scores them from the full output head and merges them into the
    // drafter's argmax (MTP, DFlash) or top sixteen (DFlash2). Drafts only: verification decides
    // every token, so output is unchanged. Needs a speculative backend with
    // ProposalHead::Optimized (--lm-head-draft, implied by --spec); at most
    // kMaximumDraftContextRows.
    std::uint32_t draft_context_rows = 0;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    // Zero selects a bounded worker count from the detected host concurrency.
    std::uint32_t media_preprocess_threads = 0;
    bool enable_vision                     = false;
    VisionResidency vision_residency       = VisionResidency::Resident;
    // Speed-for-quality trades, opt-in and off by default. Measured in
    // docs/maintainer/quality-trade-experiments.md: lm_head_q4 costs +0.69% perplexity for a
    // C8 decode gain (~3%, real chat prompts); gdn_state_fp16 is free within measurement noise
    // (bit-identical greedy output, unchanged perplexity) for a ~2% C8 gain and a halved
    // per-slot host state image.
    bool lm_head_q4                        = false;
    bool gdn_state_fp16                    = false;
    // Device-memory trades that store a W8 vocabulary matrix at a narrower group-64 width while
    // the weights load (the artifact is unchanged). lm_head_q6 saves ~26% of the output head for
    // +0.01% perplexity; embedding_q4 halves the token embedding with no measurable perplexity
    // change. lm_head_q4 and lm_head_q6 are mutually exclusive.
    bool lm_head_q6                        = false;
    bool embedding_q4                      = false;
    // Q6G64 token embedding: the narrower-model option where Q4 costs measurable perplexity
    // (the 35B-A3B's 2048-wide table). Mutually exclusive with embedding_q4.
    bool embedding_q6                      = false;
    // Inkling-2 only (other models refuse anything but Off): DenseQ8 above.
    DenseQ8 dense_q8                       = DenseQ8::Off;
    // Inkling-2 only (other models refuse anything but Auto): ExpertsMxfp8 above.
    ExpertsMxfp8 experts_mxfp8             = ExpertsMxfp8::Auto;
    // Inkling-2 only (other models refuse false): decode and verification forwards split each attention column's
    // keys into blocks of 256 (FP32, the softmax sums in another order). false (--no-split-attention): one block per
    // column and head, the earlier builds' bits.
    bool split_attention                   = true;
    // Inkling-2 only (other models refuse anything but Default): its KV rings, target and drafter. Default and FP16
    // (--kv-dtype fp16) round K and V to FP16 (lossy, at the noise floor of an FP32 reordering; half the bytes of
    // FP32, so about twice the context fits); FP32 (--kv-dtype fp32) keeps the exact FP32 program. Inkling-2
    // refuses every other kv_cache form.
    KvRings kv_rings                       = KvRings::Default;
    // kv_cache was chosen explicitly (--kv-dtype bf16|int8|...), BF16 included: Inkling-2, which has no BF16 rings,
    // refuses it rather than reading the default BF16 as "unset".
    bool kv_cache_explicit                 = false;
    // Inkling-2 only (other models refuse anything but Default): its prefill forwards of 64 or more columns. Default
    // (except with kv_rings FP32, where it means FP32) and TensorCores (--prefill-math tc) run the projections, the
    // experts and the attention on the FP16 tensor cores with FP32 accumulation (lossy, at the noise floor of an FP32
    // reordering; about five times the speed); FP32 (--prefill-math fp32) keeps the exact FP32 program. An explicit
    // TensorCores with kv_rings FP32 is allowed and is not exact. Decode and DSpark's verify are FP32 either way.
    PrefillMath prefill_math               = PrefillMath::Default;
    // Qwen3.6-35B-A3B only: the MTP draft layer's routed experts are stored W8 in the artifact;
    // transcode them to the text layers' formats (Q4 gate_up, Q6 down) at load. Drafts are
    // verified exactly, so this can change acceptance but never the output distribution.
    bool mtp_experts_q4                    = false;
    // Integer-activation MLP gate_up at decode and verify widths. Measured 4-6% off that Op from
    // sixteen columns up; see docs/maintainer/quality-trade-experiments.md.
    bool mlp_a8_decode                     = false;
    // sm_70 (V100) only, Qwen3.5-family models: Q4/Q5/Q6 linears at 1-8 tokens (decode, MTP and
    // DFlash verify, the LM head) round their activations to int8 per 32 values (absmax / 127) and
    // run dp4a, so a verify round costs about the weight stream at any width. Lossy at the noise
    // floor: on Qwen3.8-27B, KLD 7.2e-4 against the FP32 decode path and 98.9-99.2% same top-1
    // (docs/tesla-v100.md). A token's linear sums are the same at every width. Off returns these
    // calls to the FP32 SIMT kernels.
    bool verify_a8                         = kVerifyA8Default;
    // Integer-activation routes at full prefill tiles, on by default where a route is registered.
    // Clearing it returns prefill to the A16 routes, which is the only way to measure what the
    // integer routes are worth on a whole request rather than per Op.
    bool prefill_a8                        = true;
    // Hand wide prefill GEMMs to cuBLAS instead of this fork's integer mainloop: the weight is
    // materialised as int8 with one scale per row and the activations quantised per token, which
    // runs about twice as fast (ops/linear_swiglu/q4cublas/w4_cublas_prefill.h) and is a further
    // quality trade on top of prefill_a8 -- hence off by default. Its dequantise pass is
    // weight-sized, so it wants a large prefill_chunk to amortise; the two belong together.
    // On sm_70 it is FP16, exact in its scales, and on by default: see kPrefillCublasDefault.
    bool prefill_cublas                    = kPrefillCublasDefault;
    // Extends prefill_cublas to the attention and GDN input projections, which hold about a fifth
    // of the linear parameters. Worth +13% prefill for +0.071% perplexity on top of what the route
    // already costs, the GDN half carrying nearly all of both. Separable because that is a
    // different trade from the MLP one and an owner may want only the cheaper half.
    bool prefill_cublas_projections        = true;
    // Largest merged-token count one media item may occupy; larger media is downscaled at
    // preprocessing. Also bounds the overlay window.
    std::uint32_t vision_max_merged_tokens = 16384;
    bool use_cuda_graph                    = true;
    // CausalScoring only: the widest decode window ScoringOptions::Phase::Decode may use, in
    // [1,kMaximumScoringDecodeWindow]. Plans the decode frame, the decode workspace up to this
    // width and, from width two, the ReplaySSM records the verify forward writes. Zero plans no
    // decode scoring and leaves the scoring Program as before. One device only.
    std::uint32_t scoring_decode_window    = 0;
    ContextCacheOptions context_cache;
    ContextCostOptions context_cost;
    PrefillScheduleOptions prefill_schedule;
    LossyPrefillOptions lossy_prefill;
    // Prompt grafts a request may select by name through PromptOptions::graft. Each is loaded and
    // validated against the resident model at construction.
    std::vector<GraftSource> grafts;
    // LoRA adapters a request may select by name through PromptOptions::lora (at most eight). Each
    // is loaded, checked against the resident model and uploaded at construction.
    std::vector<LoraSource> loras;
    // Model suspend (Engine::suspend / Engine::resume). Off by default: a model that never suspends
    // keeps its ordinary device allocations.
    ModelSuspendOptions suspend;
    StartupObserver startup_observer;
    ContextStoreOptions context_store;
    FlashNextOptions flash_next;
    // Called on the worker thread for each host-side worker failure, after recovery or latch.
    // Must be quick; exceptions are ignored.
    std::function<void(const EngineFaultEvent& event)> fault_listener;
    NumericTripwireOptions numeric_tripwire;
};

// The device memory a context fit (EngineOptions::fit_context_floor) keeps spare: --vram-headroom-mib
// when given, else kFitContextHeadroomBytes.
inline std::size_t fit_context_headroom_bytes(const EngineOptions& options) {
    return options.flash_next.vram_headroom_bytes
               ? static_cast<std::size_t>(*options.flash_next.vram_headroom_bytes)
               : kFitContextHeadroomBytes;
}

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Relaxed drafting's threshold for `--relaxed-drafting` without a value and a request's
// `"relaxed_drafting": true`.
inline constexpr float kRelaxedDraftingDefault = 0.5F;

// The most draft-head context rows (EngineOptions::draft_context_rows, --draft-context-rows).
inline constexpr std::uint32_t kMaximumDraftContextRows = 2048;

// Public request-side overrides. std::nullopt means "use the registered model/mode default";
// explicit zero remains a real override (including temperature=0 for exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
    // Relaxed drafting threshold P in [0,1] for this request (0: exact); nullopt takes the Engine
    // default (EngineOptions::relaxed_drafting). Changes the output distribution; see there.
    std::optional<float> relaxed_drafting;
};

// The largest top_k the sampler keeps (the candidate domain of sampling and speculative
// acceptance). A request's top_k 0 means no explicit limit and takes this many.
inline constexpr std::int32_t kMaximumTopK = 64;

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 20;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
    // Relaxed drafting threshold in [0,1]; 0 is the exact speculative rule.
    float relaxed_drafting = 0.0F;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
    // Set by the frontend's merge: the stop ids in token_ids that only the checkpoint defaults
    // supplied (not also listed by the caller). Empty on a caller-built policy.
    std::vector<TokenId> model_default_token_ids;
};

// What the reasoning-loop guard does when the open thinking keeps repeating whole passages (every
// 512 thinking tokens, the share of the last 2,000 words inside a 12-word passage seen three times
// reaches 25 %).
enum class ReasoningLoopAction : std::uint8_t {
    Off,      // no check
    Stop,     // end the request there (FinishReason::OutputLimit)
    Conclude, // inject the thinking-close control (as a reached thinking budget does) and let the
              // model answer; Stop when early close is unavailable or the remaining output budget
              // cannot hold the control span and one more token
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the Qwen thinking phase remains open.
    // Omitted means unlimited. Injected target-control tokens consume the total output budget but
    // not this model-origin budget.
    std::optional<std::uint32_t> budget;
    // Effective thinking budget derived from capacity and control requirements.
    // When omitted, defaults to budget.
    std::optional<std::uint32_t> effective_budget;
    // Whether canonical early-close guidance and control tokens can be inserted.
    bool early_close_available = true;
    ReasoningLoopAction loop   = ReasoningLoopAction::Off;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    // Return the log-probability of each generated token and of its `*logprobs_top_k` most likely
    // alternatives (0 returns the generated token's alone), in GenerationResult::token_logprobs.
    // The distribution is the model's own: a softmax over the raw logits, before temperature,
    // penalties, filters and grammar masks. Every generated token gets an entry (the stop token
    // included), so the list lines up with generated_token_ids. Not available together with a
    // thinking budget or a reasoning-loop guard, whose inserted control tokens have none.
    // Max kMaxLogprobsTopK.
    std::optional<std::uint32_t> logprobs_top_k;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Presentation constraint supplied by the protocol adapter. It bounds only Qwen's emitted
    // function-name grammar; it does not require the name to match a currently declared tool.
    std::uint32_t tool_name_max_length = 128;
    // Repair Qwen tool-call markup the strict free parser rejects (`--tolerant-tool-calls`). Only
    // free tool output consults it; constrained tool contracts already admit only exact calls.
    // A call whose parameter value was cut is never kept.
    bool tolerant_tool_calls = false;
};

enum class OutputConstraintKind : std::uint8_t { Grammar, JsonObject, JsonSchema, Choice, Regex };

// Constrains generated content; Chat reasoning retains the model's framing. Source is owning
// GBNF, JSON Schema or regex text. Choice owns literal alternatives; JsonObject has no payload.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::Grammar;
    std::string source;
    std::vector<std::string> choices;

    [[nodiscard]] static OutputConstraint grammar(std::string source) {
        return {OutputConstraintKind::Grammar, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint json_object() {
        return {OutputConstraintKind::JsonObject, {}, {}};
    }

    [[nodiscard]] static OutputConstraint json_schema(std::string source) {
        return {OutputConstraintKind::JsonSchema, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint choice(std::vector<std::string> values) {
        return {OutputConstraintKind::Choice, {}, std::move(values)};
    }

    [[nodiscard]] static OutputConstraint regex(std::string pattern) {
        return {OutputConstraintKind::Regex, std::move(pattern), {}};
    }

    bool operator==(const OutputConstraint&) const = default;
};

enum class ToolChoiceMode : std::uint8_t { Auto, None, Required };
// Basic protects every tool call. Automatic applies constraints only for strict tools or an
// explicit selection/count policy.
enum class ToolConstraintMode : std::uint8_t { Automatic, Basic };

// Declarations belong to PromptOptions. Selection and cardinality affect this generation only.
struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::optional<std::vector<std::string>> allowed_names;
    bool parallel                  = true;
    ToolConstraintMode constraints = ToolConstraintMode::Basic;
};

struct RequestOptions {
    std::optional<OutputConstraint> constraint;
    ToolChoice tool_choice;
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

enum class ImageResizePolicy : std::uint8_t {
    Downsize,
    RejectOversized,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Model-origin structured output. Protocol adapters own any wire-level call identifier.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

// Diagnostics for model-origin tool-call markup. Free generation uses schema-guided value
// normalization and can return malformed markup as text. Constrained calls use the model's
// parameter encoding contract and publish only complete calls.
enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
    // Constrained `auto` output opened its call inside Markdown code: a quoted example, kept as text.
    QuotedInCode,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    case ToolCallParseFallbackReason::QuotedInCode:
        return "quoted_in_code";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    // Repeated parameter names in a published call; the last value is kept.
    std::uint32_t duplicate_parameters_repaired = 0;
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;
    // The structured calls came from free tool output whose turn ended inside unclosed thinking.
    bool recovered_from_reasoning = false;
    // Tolerant tool-call parsing repaired markup the strict parser rejects to produce the
    // structured calls: a discarded suffix or malformed later call, a repaired opener, a kept
    // undeclared name, or closing tags missing at the end of a turn the model ended itself.
    bool tolerant_recovered = false;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "none";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

enum class PromptContinuationMode : std::uint8_t {
    NewAssistantTurn,
    ContinueFinalAssistant,
};

struct PromptOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    // JSON object of template parameters. Unset typed fields leave template defaults intact.
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    // Tools the model may call that are NOT rendered in the system-prompt tool block, because the
    // conversation already carries their definition (tools loaded on demand, e.g. through
    // tool_reference blocks). They join tool_jsons in the tool-call parser and grammar, after it
    // and in this order, and never change the rendered prompt or the tool cache boundary.
    std::vector<std::string> loaded_tool_jsons;
    // Name of an EngineOptions::grafts entry to place in front of the rendered prompt; empty for
    // none. The rendered prompt should carry no system turn of its own: the graft already holds one.
    std::string graft;
    // Name of an EngineOptions::loras entry whose adapter this request runs with; empty for the base
    // model. Cached context computed with one adapter (or none) never serves another.
    std::string lora;
};

enum class PromptCacheMarkerKind : std::uint8_t {
    SharedStablePrefix,
    PrivateLongAnchor,
};

enum class SharedCandidateEvidence : std::uint8_t {
    None               = 0,
    ExplicitBoundary   = 1U << 0U,
    RequestedAutomatic = 1U << 1U,
    DefaultAutomatic   = 1U << 2U,
    EngineStructural   = 1U << 3U,
};

[[nodiscard]] constexpr SharedCandidateEvidence operator|(SharedCandidateEvidence left,
                                                          SharedCandidateEvidence right) noexcept {
    return static_cast<SharedCandidateEvidence>(static_cast<std::uint8_t>(left) |
                                                static_cast<std::uint8_t>(right));
}

constexpr SharedCandidateEvidence& operator|=(SharedCandidateEvidence& left,
                                              SharedCandidateEvidence right) noexcept {
    left = left | right;
    return left;
}

[[nodiscard]] constexpr bool has_shared_candidate_evidence(SharedCandidateEvidence value,
                                                           SharedCandidateEvidence evidence) {
    return (static_cast<std::uint8_t>(value) & static_cast<std::uint8_t>(evidence)) != 0;
}

enum class PromptCacheMarkerLocation : std::uint8_t {
    MessageBoundary,
    MessagePartBoundary,
    LeadingInstructionBoundary,
    ToolBoundary,
};

struct PromptCacheMarker {
    std::uint32_t after_message_count  = 0;
    PromptCacheMarkerKind kind         = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence   = SharedCandidateEvidence::ExplicitBoundary;
    PromptCacheMarkerLocation location = PromptCacheMarkerLocation::MessageBoundary;
    // Byte count within the untrimmed leading System/Developer message.
    std::uint32_t leading_instruction_bytes = 0;
    std::uint32_t after_tool_count          = 0;
    // For MessagePartBoundary, after_message_count identifies the containing message using a
    // one-based count and this value identifies the number of serialized parts within it.
    std::uint32_t after_message_part_count = 0;

    [[nodiscard]] friend constexpr bool operator==(PromptCacheMarker,
                                                   PromptCacheMarker) noexcept = default;
};

struct ContextCacheHints {
    std::optional<std::string> session_key;
    std::vector<PromptCacheMarker> markers;
    // Protocols with their own automatic/explicit write policy disable the Engine's structural
    // candidates. Exact reads from already-published shared prefixes remain enabled.
    bool allow_engine_automatic_shared_prefixes = true;
    // Advance the named session lineage when session_key is present. This does not require an
    // anonymous content-matched source to be retained.
    bool update_session_index = true;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
    ContextCacheHints context_cache;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidToolConstraint,
    InvalidGrammar,
    InvalidChoice,
    InvalidRegex,
    InvalidJsonSchema,
    UnsupportedJsonSchema,
    UnsatisfiableJsonSchema,
    ConstraintDeadEnd,
    ContextLengthExceeded,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
    NumericalFailure,
    // The request asked for token log-probabilities this model or request shape cannot return.
    LogprobsNotSupported,
};

enum class RequestErrorSource : std::uint8_t { OutputConstraint, Tools };

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message, std::string pointer = {},
                 RequestErrorSource source = RequestErrorSource::OutputConstraint)
        : std::invalid_argument(std::move(message)), kind_(kind), pointer_(std::move(pointer)),
          source_(source) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

    [[nodiscard]] RequestErrorSource source() const noexcept { return source_; }

    [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

private:
    RequestErrorKind kind_;
    std::string pointer_;
    RequestErrorSource source_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
    // Vision work the prompt will cost, for predicting its prefill time while it waits.
    std::uint32_t vision_items   = 0;
    std::uint64_t vision_patches = 0;
    // The prompt declares tools, but neither a leading system message nor the end of the tool
    // declarations could be located, so the end of the product prompt is unknown. Lossy prefill
    // does not take such a prompt (it would otherwise expose the tool schemas to selection).
    bool product_prompt_unbounded = false;
    // The request disabled thinking, but the chat template has no way to say so (Muse Glimmer 1.5 always reasons;
    // it runs at effort low instead), so the model may still reason (#816).
    bool thinking_off_unsupported = false;
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    // Images shrunk, or replaced by a text note, to fit the Vision budget. Logged only.
    std::size_t degraded_media_items     = 0;
    std::size_t dropped_media_items      = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// Exact prompt accounting selected at admission. Streaming consumers receive this once before any
// OutputDelta, after the prefix choice and materialization reservation are committed and before
// transfer/prefill execution.
struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

// Cumulative prompt frontier published only after the corresponding Program work has completed.
// The Engine owns the request-relative clock and accounting; protocol adapters choose names and
// units for the wire representation.
struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

// Cumulative timing snapshot at one stable output-commit boundary. Generated tokens count model
// and Engine-injected tokens accepted into the sequence, independently of whether the Frontend has
// enough visible bytes to publish an OutputDelta for that boundary.
struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

enum class GenerationSchedulingTransition : std::uint8_t {
    PauseStarted,
    Paused,
    RestoreStarted,
    Restored,
    ReplayComplete,
    RecoveryComplete,
    SnapshotRevoked,
    Terminal,
};

enum class GenerationRecoveryRoute : std::uint8_t { None, Snapshot, Replay };

// Sparse lifecycle observations captured by the Engine worker and delivered by wait() on the
// consumer thread. Counter deltas between boundaries, less the request's own deltas, measure
// other requests' completed work during recovery. Decode includes forced control tokens.
struct GenerationSchedulingObservation {
    GenerationSchedulingTransition transition = GenerationSchedulingTransition::PauseStarted;
    GenerationRecoveryRoute route             = GenerationRecoveryRoute::None;
    std::uint64_t engine_request_id           = 0;
    std::uint64_t steady_ns                   = 0;
    std::uint64_t elapsed_ns                  = 0;
    std::uint64_t preemption_index            = 0;
    std::uint64_t global_prefill_tokens       = 0;
    std::uint64_t global_decode_tokens        = 0;
    std::uint64_t global_replayed_tokens      = 0;
    std::uint64_t request_prefill_tokens      = 0;
    std::uint64_t request_decode_tokens       = 0;
    std::uint64_t request_replayed_tokens     = 0;
};

using GenerationSchedulingObserver = std::function<void(const GenerationSchedulingObservation&)>;

// Emitted once on the first accepted model/control token, delivered by wait() in either consumer
// mode. Submission elapsed includes queueing and binding; preparation is reported separately.
struct GenerationFirstTokenObservation {
    double prepare_seconds              = 0.0;
    double elapsed_since_submit_seconds = 0.0;
    double queue_wait_seconds           = 0.0;
};

using GenerationFirstTokenObserver = std::function<void(const GenerationFirstTokenObservation&)>;

// Observation affects only request publication. It never changes model execution, output
// semantics, scheduling, or cache selection. Live output timings and prompt progress require a
// Streaming consumer; phase timings and scheduling observations also support Aggregate consumers.
struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
    // Optional for either consumer mode. No scheduling events are retained when unset.
    GenerationSchedulingObserver scheduling;
    GenerationFirstTokenObserver first_token;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to all host-side prompt preparation work. Empty values mean
// unbounded preparation.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

// Request-stage wall timings retained for end-to-end latency/rate reporting. Prefill/decode are
// Program execution elapsed time and include Device completion waits; total also includes queueing
// and other request lifetime. They are not Host-work phases. GenerationEngineTiming below is the
// direct, mutually-exclusive Host observation contract.
struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    // Overlay vision residency: per-request sums over the image windows.
    std::uint32_t overlay_windows      = 0;
    double overlay_window_seconds      = 0.0;
    double overlay_evict_seconds       = 0.0;
    double overlay_restore_seconds     = 0.0;
    std::size_t overlay_evicted_bytes  = 0;
    std::size_t overlay_staged_bytes   = 0;
    // Windows that had to borrow the text weights, which stalls every other lane.
    std::uint32_t overlay_exclusive_windows = 0;
    // KV-funded windows whose encode started ahead of the request's prefill unit, beside other
    // lanes' work; the rest ran inside the unit.
    std::uint32_t overlay_ahead_windows = 0;
    double decode_seconds      = 0.0;
    // Prompt wall time begins at the successful initial binding attempt and ends at the first
    // accepted output token. Generation spans the first through last accepted output token and
    // therefore has N-1 token intervals.
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

// Wall elapsed time directly observed in Engine-owned regions. "Exposed" values are latency
// exposure: every active request delayed by one compact-batch unit observes that unit's full
// elapsed time, so values from concurrent requests must not be summed. Device wait is reported
// separately from Host-active work.
struct GenerationEngineTiming {
    double queue_wait_seconds                    = 0.0;
    double engine_boundary_exposed_seconds       = 0.0;
    double program_submit_exposed_seconds        = 0.0;
    double program_post_exposed_seconds          = 0.0;
    double engine_commit_output_exposed_seconds  = 0.0;
    double engine_maintenance_exposed_seconds    = 0.0;
    double device_wait_exposed_seconds           = 0.0;
    double constraint_draft_wait_exposed_seconds = 0.0;
    double decode_host_exposed_seconds           = 0.0;
    double decode_device_wait_exposed_seconds    = 0.0;
    std::uint64_t prefill_units                  = 0;
    std::uint64_t decode_rounds                  = 0;
    std::uint64_t control_units                  = 0;
};

// Request-owned scheduling observations. Restore counters count completed restorations;
// replayed_tokens counts tokens actually recomputed, including previously generated output;
// these tokens are separate from initial prompt prefill and delivered output. paused_ns covers
// pause preparation, waiting and binding restoration, excluding replay computation.
// Transfer bytes count request-owned payload submitted for binding, capture,
// pause and restore; background cache maintenance remains in the Engine-wide counters.
struct GenerationSchedulingStats {
    std::uint64_t preemptions          = 0;
    std::uint64_t snapshot_restores    = 0;
    std::uint64_t replay_restores      = 0;
    std::uint64_t replayed_tokens      = 0;
    std::uint64_t paused_ns            = 0;
    std::uint64_t device_to_host_bytes = 0;
    std::uint64_t host_to_device_bytes = 0;
};

// Request-owned execution work. GPU stream intervals overlap Host submission and completion
// waits; they are evidence about Device work, not an additional wall-time component.
struct GenerationWorkTiming {
    double submit_seconds = 0.0;
    double wait_seconds   = 0.0;
    double post_seconds   = 0.0;
    double gpu_seconds    = 0.0;
};

struct GenerationTransferTiming {
    std::uint64_t bytes = 0;
    double seconds      = 0.0;
};

// Frozen immediately before the first nonempty public output delta is published. This boundary
// differs from the first accepted model token and from the client's first HTTP output. Elapsed
// starts at Engine submission, excluding Frontend preparation. Initial queue, initial binding,
// paused time and the remaining resident interval partition this Engine wall time.
struct GenerationFirstOutputTiming {
    double elapsed_seconds         = 0.0;
    double initial_binding_seconds = 0.0;
    GenerationEngineTiming engine;
    GenerationWorkTiming prefill;
    GenerationWorkTiming replay;
    GenerationSchedulingStats scheduling;
    std::uint32_t computed_prefill_tokens = 0;
    // Resources: State, Main KV, Backend KV. Directions: D2H, H2D, D2D.
    // Completed request-owned transfers only; background reclamation remains Engine-wide.
    std::array<std::array<GenerationTransferTiming, 3>, 3> context_transfers{};
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    // Draft-model rounds only: how often draft position i was accepted. Copy rounds are counted
    // by the n-gram fields instead.
    std::vector<std::uint64_t> accepted_per_position;
    // N-gram copy drafting: the configured window (0 when off) and the copy rounds, which are a
    // subset of `rounds`, `drafted_tokens` and `accepted_tokens`.
    std::uint32_t ngram_draft_tokens    = 0;
    std::uint64_t ngram_rounds          = 0;
    std::uint64_t ngram_drafted_tokens  = 0;
    std::uint64_t ngram_accepted_tokens = 0;
    // Adaptive draft window: the narrow window (0 when off) and how many of `rounds` this request
    // ran at it; the remaining draft-model rounds ran at `draft_window`.
    std::uint32_t adaptive_draft_tokens = 0;
    std::uint64_t adaptive_low_rounds   = 0;
    // Relaxed drafting: accepted drafts the exact rule would have rejected and the threshold kept,
    // a subset of `accepted_tokens`. Zero unless the request ran with a threshold.
    std::uint64_t relaxed_kept = 0;
    // --mtp-rows-verify: rounds verified through the batched multi-row path (a subset of `rounds`).
    // Zero means every round of this request's MTP, if any, ran the single-row path or the plain
    // multi-row fallback -- useful for a test to assert the batched path was genuinely exercised,
    // since `rounds`/`drafted_tokens`/`accepted_tokens` count identically either way.
    std::uint64_t rows_rounds = 0;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> requested_budget;
    std::optional<std::uint32_t> effective_budget;
    // Model-origin tokens accepted while thinking remained open, with or without a budget.
    std::uint32_t model_thinking_tokens = 0;
    // Complete tokenizer-derived target-control suffix committed by Engine.
    std::uint32_t injected_tokens = 0;
    bool applied                  = false;
    // The reasoning-loop guard fired: after this many model-origin thinking tokens, at this
    // repeated-passage coverage (ThinkingControlOptions::loop decided the action; `applied` tells
    // whether it concluded).
    bool loop_detected                 = false;
    std::uint32_t loop_thinking_tokens = 0;
    float loop_coverage                = 0.0F;
};

enum class ConstraintCacheAccess : std::uint8_t { Hit, Built, Waited };
enum class ConstraintOutputBranch : std::uint8_t { Undecided, Content, Tools };

// State describes the committed output language, including an assistant continuation prefix.
// Work includes speculative lookahead that was subsequently rolled back. Times are subintervals
// of existing request timings, not extra latency to add to them.
struct ConstraintObservation {
    ConstraintOutputBranch branch   = ConstraintOutputBranch::Undecided;
    bool complete                   = false;
    bool terminated                 = false;
    ConstraintCacheAccess cache     = ConstraintCacheAccess::Hit;
    bool timings_collected          = false;
    double prepare_seconds          = 0.0;
    double mask_seconds             = 0.0;
    double matcher_seconds          = 0.0;
    std::uint64_t mask_positions    = 0;
    std::uint64_t mask_upload_bytes = 0;
};

enum class PrefixReusePath : std::uint8_t {
    Root,
    Checkpoint,
};

enum class AdmissionFallbackReason : std::uint8_t {
    None,
    SourceInvalid,
    SourceRevoked,
    CostChanged,
    CapacityLimit,
    IsolatedCapacity,
};

struct GenerationAdmissionStats {
    std::uint32_t preferred_reused_tokens = 0;
    // Subset of initial queue wait, not additional TTFT. Includes waiting for a lane
    // after a useful source has been selected.
    double source_wait_seconds              = 0.0;
    std::uint32_t revoked_checkpoints       = 0;
    AdmissionFallbackReason fallback_reason = AdmissionFallbackReason::None;
};

enum class LossyPrefillOutcome : std::uint8_t {
    Completed, // the selection dropped tokens and the kept ones were prefilled
    Skipped,   // the selection kept everything: the whole uncached part was prefilled
    Declined,  // another request held the one scout: prefilled in full, no scout ran
    Aborted,   // cancelled, or the scout ended for memory pressure, before the outcome
};

// A request that took the lossy prefill path (docs/maintainer/lossy-long-prefill.md,
// "Observability"). Token counts are of the uncached part U after the exact prefix.
struct LossyPrefillReport {
    LossyPrefillOutcome outcome   = LossyPrefillOutcome::Completed;
    std::uint32_t uncached_tokens = 0;
    std::uint32_t kept_tokens     = 0;
    std::uint32_t filter_layer    = 0;
    double scout_ms               = 0.0;
    // Prefill after the selection: the kept tokens (or all of U when nothing was dropped).
    double main_ms                = 0.0;
    // The kept offsets of the filtered part as [begin, end) runs, ascending: all of it when
    // skipped, none when declined or aborted. Serve logs them only under
    // --request-log-lossy-detail (the int4 scout's kept-block overlap gate reads them).
    std::vector<std::array<std::uint32_t, 2>> kept_runs;
    // Summary strategy: the token counts are of the whole prompt (uncached_tokens the client's
    // rendered prompt, kept_tokens the prompt as prefilled), filter_layer and the times are 0,
    // `summarized_messages` is the newest summarised range [first, last) in the client's message
    // indices, and `summary_reused` says a recorded summary was substituted (a later turn of a
    // summarised conversation) rather than written by this request. A long prompt the probe found
    // warm (or that timed out), and so left whole, is reported as skipped with both counts the
    // prompt's length. `summary_probe` is the probe's answer, unset when the prompt was not probed.
    LossyStrategy strategy = LossyStrategy::Select;
    std::optional<std::array<std::uint32_t, 2>> summarized_messages;
    bool summary_reused = false;
    std::optional<LossySummaryProbe> summary_probe;
};

// Largest ExecutionOptions::logprobs_top_k (OpenAI's top_logprobs limit).
inline constexpr std::uint32_t kMaxLogprobsTopK = 20;

// A token and its log-probability. `bytes` is the token's raw byte string, which is not always
// valid UTF-8 on its own.
struct TokenLogprobEntry {
    TokenId token = 0;
    float logprob = 0.0F;
    std::string bytes;
};

// The log-probabilities for one generated token: its own, and its most likely alternatives in
// descending order of probability (lower token id first among equals).
struct TokenLogprob {
    TokenLogprobEntry sampled;
    std::vector<TokenLogprobEntry> top;
};

struct GenerationResult {
    // Unique within this Engine instance; diagnostic correlation only.
    std::uint64_t engine_request_id = 0;
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    // One entry per generated token (aligned with generated_token_ids) when
    // ExecutionOptions::logprobs_top_k was set, else empty.
    std::vector<TokenLogprob> token_logprobs;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    // Completed initial prefill, excluding cached tokens and separately counted replay work.
    std::uint32_t computed_prefill_tokens = 0;
    PrefixReusePath prefix_reuse_path     = PrefixReusePath::Root;
    GenerationTimings timings;
    GenerationEngineTiming engine_timing;
    GenerationSchedulingStats scheduling;
    GenerationAdmissionStats admission;
    std::optional<GenerationFirstOutputTiming> first_output_timing;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
    std::optional<ConstraintObservation> constraint;
    // Set when the request took the lossy prefill path. prompt_tokens and reused_prompt_tokens
    // keep counting the client's prompt; the kept count is only here.
    std::optional<LossyPrefillReport> lossy_prefill;
};

enum class ModelResidency : std::uint8_t {
    Resident,
    Suspended,
};

// One suspend or resume, as it was carried out.
struct ResidencyTransition {
    double seconds = 0.0;
    // Device state copied to host memory (suspend) or back (resume).
    std::uint64_t state_bytes = 0;
    double state_seconds      = 0.0;
    // Weight bytes copied to host memory (suspend, Host weights), or uploaded again (resume).
    std::uint64_t weight_bytes = 0;
    double weight_seconds      = 0.0;
    // Payload read from the artifact by a resume.
    std::uint64_t artifact_read_bytes = 0;
};

struct ResidencyStatus {
    bool enabled         = false;
    ModelResidency state = ModelResidency::Resident;
    bool auto_resume     = true;
    // Device memory a suspend gives back: the model's fixed-address regions on every device.
    std::uint64_t releasable_device_bytes = 0;
    // Host memory held for the suspended model now: the retained state and any weight copy (the
    // pinned reservation counts while it exists, suspended or not).
    std::uint64_t host_snapshot_bytes = 0;
    std::uint64_t host_reserved_bytes = 0;
    std::uint64_t suspend_count       = 0;
    std::uint64_t resume_count        = 0;
    std::optional<ResidencyTransition> last_suspend;
    std::optional<ResidencyTransition> last_resume;
    // The last failed resume; cleared by the next successful one. The model stays suspended and a
    // later resume retries.
    std::string last_error;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

// Logical regions within the one physical workspace allocation. These byte values describe
// layout and live extents and must not be added to workspace.capacity_bytes.
struct VisionWorkspaceMemorySummary {
    std::uint32_t aggregate_prompt_tokens = 0;
    std::uint32_t max_item_tokens         = 0;
    std::size_t general_capacity_bytes    = 0;
    std::size_t encode_peak_bytes         = 0;
    std::size_t handoff_offset_bytes      = 0;
    std::size_t handoff_capacity_bytes    = 0;
    std::size_t handoff_active_bytes      = 0;
    std::size_t handoff_peak_bytes        = 0;
    VisionResidency residency             = VisionResidency::Resident;
    std::size_t window_capacity_bytes     = 0; // overlay: device bytes one window borrows
    std::size_t pinned_weight_bytes       = 0; // overlay: host-pinned tower bytes
    std::size_t mirror_bytes              = 0; // overlay: pinned mirror of the borrowable tail
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    // The max_context the Engine was asked for; larger than max_context when fit_context_floor
    // lowered it to what the device could hold.
    std::uint32_t requested_max_context       = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    // EngineOptions::kv_layers: empty unless the cache stores a per-layer mix.
    std::vector<KvCacheStorage> kv_layers;
    // KV value centring in effect: where the means came from ("bundled qwen3.8-27b" or a path) and
    // how many attention layers it centres. Empty and 0 when off.
    std::string kv_value_means;
    std::uint32_t kv_value_centred_layers = 0;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    std::optional<VisionWorkspaceMemorySummary> vision_workspace;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    // Pipeline stages (`devices`): the runtime reservation of each further stage's device (stage 1
    // first; the fields above are stage 0's), and the stage whose device bounded the resolved KV
    // capacity. Empty and 0 on one device.
    std::vector<std::size_t> stage_runtime_reservation_bytes;
    std::size_t kv_capacity_binding_stage = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    std::size_t cuda_graph_allowance_bytes        = 0;
    std::size_t kv_payload_bytes                  = 0;
    // One shared physical Host context backing. Reserved bytes are included in occupied bytes;
    // State/KV occupancy below is a breakdown and must not be added to this ledger again.
    std::size_t host_context_capacity_bytes = 0;
    std::size_t host_context_occupied_bytes = 0;
    std::size_t host_context_reserved_bytes = 0;
    std::uint32_t host_state_occupied_slots = 0;
    std::size_t host_kv_occupied_bytes      = 0;
};

// Worker-owned monotonic nanosecond counters. Top-level Host phases are mutually exclusive;
// device_wait_ns is blocked wall time and is intentionally excluded from their sum. Detail values
// are subsets of a top-level phase and must not be added to Host-active time again.
struct RuntimeHostWorkStats {
    std::uint64_t engine_boundary_ns       = 0;
    std::uint64_t program_submit_ns        = 0;
    std::uint64_t program_post_ns          = 0;
    std::uint64_t engine_commit_output_ns  = 0;
    std::uint64_t engine_maintenance_ns    = 0;
    std::uint64_t device_wait_ns           = 0;
    std::uint64_t constraint_draft_wait_ns = 0;

    std::uint64_t decode_host_ns         = 0;
    std::uint64_t decode_device_wait_ns  = 0;
    std::uint64_t prefill_host_ns        = 0;
    std::uint64_t prefill_device_wait_ns = 0;
    std::uint64_t control_host_ns        = 0;
    std::uint64_t control_device_wait_ns = 0;
    std::uint64_t prefill_units          = 0;
    std::uint64_t control_units          = 0;

    std::uint64_t stats_publication_ns          = 0;
    std::uint64_t stats_publication_invocations = 0;

    // Host-active time: every engine and program phase, device wait excluded.
    [[nodiscard]] std::uint64_t active_ns() const noexcept {
        return engine_boundary_ns + program_submit_ns + program_post_ns + engine_commit_output_ns +
               engine_maintenance_ns;
    }
};

// One execution lane as of the last published snapshot (GET /slots).
struct RuntimeLaneStats {
    // Prefill covers a lane rebuilding or prefilling its prompt (replay included); Decoding a lane
    // past its prompt, in or waiting for the decode batch.
    enum class State : std::uint8_t { Idle, Prefill, Decoding } state = State::Idle;
    std::uint64_t request_id = 0; // the Engine request id (the request log's engine_request_id)
    std::int64_t prompt_tokens = 0;
    // Prompt tokens prefill has evaluated, reused prefix tokens excluded.
    std::int64_t computed_prompt_tokens = 0;
    std::int64_t reused_prompt_tokens   = 0;
    std::int64_t generated_tokens       = 0;
    // Tokens the lane's sequence holds: reused + computed prompt tokens + generated tokens.
    std::int64_t context_tokens = 0;
    // Tokens after the first over the time since the first, 0 before the second token.
    double decode_tokens_per_second = 0.0;
    std::uint64_t drafted_tokens    = 0;
    std::uint64_t accepted_tokens   = 0;
    std::uint64_t relaxed_kept      = 0;
};

// One request waiting in the Engine FIFO for a lane.
struct RuntimeWaitingStats {
    std::uint64_t request_id   = 0;
    std::int64_t prompt_tokens = 0;
    double waited_seconds      = 0.0;
};

// RuntimeStats::waiting lists at most this many requests, oldest first, so publishing a snapshot
// stays cheap with a long queue; RuntimeStats::waiting_requests is the full count.
inline constexpr std::size_t kMaximumReportedWaitingRequests = 64;

// Monotonic execution counters, boundary-consistent current gauges, and explicitly named last
// decision observations. Consumers derive interval counters by subtracting two snapshots.
struct RuntimeStats {
    RuntimeHostWorkStats host_work;
    // Full prompt counted once when initial binding succeeds; includes reused tokens.
    std::uint64_t prompt_tokens = 0;
    // All committed output tokens, including the first token and Engine-injected control tokens.
    std::uint64_t generated_tokens = 0;
    // Native verification work, using the same acceptance semantics as SpeculativeStats.
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    // N-gram copy rounds, a subset of the speculative counters above.
    std::uint64_t speculative_ngram_rounds          = 0;
    std::uint64_t speculative_ngram_draft_tokens    = 0;
    std::uint64_t speculative_ngram_accepted_tokens = 0;
    // Relaxed drafting: accepted drafts kept by the threshold, a subset of the accepted tokens.
    std::uint64_t speculative_relaxed_kept = 0;
    // Initial prompt tokens evaluated by prefill. Reused checkpoint-prefix tokens and replay
    // recomputation are excluded; replayed_tokens separately counts that additional model work.
    std::uint64_t computed_prefill_tokens = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // Execution time of prefill units and decode rounds (host submission, device wait and host
    // post-processing). Advances per unit, so a scraper sees rates move during a long request.
    double prefill_seconds_total = 0.0;
    double decode_seconds_total  = 0.0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds             = 0;
    std::uint64_t decode_row_rounds         = 0;
    std::uint32_t running_requests          = 0;
    std::uint32_t prefilling_requests       = 0;
    std::uint32_t decode_ready_requests     = 0;
    std::uint32_t waiting_requests          = 0;
    // Prefill work still ahead of a caller, in seconds the context-cost model predicts: what the
    // resident prefills have left plus what the queued requests cost uncached. Paused and replaying
    // requests are not counted. A gauge, 0 when idle or when the model has no estimate.
    double prefill_backlog_seconds          = 0.0;
    std::uint32_t paused_requests           = 0;
    std::uint32_t replaying_requests        = 0;
    std::uint32_t materializing_requests    = 0;
    std::uint32_t capture_pending_requests  = 0;
    std::uint32_t terminal_pending_requests = 0;
    // Per lane, gauges like the counts above: lanes[0, lane_count) are the Engine's lanes.
    std::array<RuntimeLaneStats, kMaximumReportedLanes> lanes{};
    std::uint8_t lane_count = 0;
    // The first kMaximumReportedWaitingRequests waiting requests, oldest first.
    std::vector<RuntimeWaitingStats> waiting;
    std::uint64_t active_captures_completed = 0;
    std::uint64_t active_captures_aborted   = 0;
    std::uint64_t preemptions               = 0;
    // Fresh requests held back once because their whole prompt could not fit beside residents.
    std::uint64_t admission_fit_deferrals   = 0;
    // Fresh requests admitted ahead of older waiters because they resume a prefix held on the
    // device (EngineOptions::admission_affinity).
    std::uint64_t admission_overtakes       = 0;
    std::uint64_t snapshot_restores         = 0;
    std::uint64_t replay_restores           = 0;
    std::uint64_t replayed_tokens           = 0;

    // Requests that left the queue without being admitted, and the time they had waited: the
    // client gave up (cancelled) or the pending timeout fired (expired).
    std::uint64_t waiting_cancelled_requests = 0;
    std::uint64_t waiting_expired_requests   = 0;
    double waiting_abandoned_seconds         = 0.0;
    // Requests cancelled while their prompt was prefilling and the prompt tokens they had computed.
    std::uint64_t cancelled_prefills                = 0;
    std::uint64_t cancelled_prefill_computed_tokens = 0;
    // Prefill steps cut short by PrefillScheduleOptions::stall_budget_ms, and the prompt tokens
    // those steps left for later steps.
    std::uint64_t paced_prefill_steps               = 0;
    std::uint64_t paced_prefill_deferred_tokens     = 0;
    // Prefills paused so a short request at the head of the queue could be admitted
    // (PrefillScheduleOptions::yield_remaining_ms).
    std::uint64_t prefill_yields                    = 0;
    // Of those, pauses that completed without their snapshot although the Program had promised it
    // (a broken invariant: the request then recomputes the progress it had made). Expected zero.
    std::uint64_t prefill_yield_snapshot_losses     = 0;
    // Worker cycles that skipped their prefill step so decode rounds could use their share
    // (PrefillScheduleOptions::decode_share_percent).
    std::uint64_t deferred_prefill_turns            = 0;
    // Prefill steps run in layer slices and the boundaries between their slices
    // (PrefillScheduleOptions::layer_slices): each boundary is a point where a neighbour decoded.
    std::uint64_t sliced_prefill_steps              = 0;
    std::uint64_t prefill_slice_boundaries          = 0;
    // Batched prefill steps (PrefillScheduleOptions::batch_tokens) and the prompts they carried.
    std::uint64_t batched_prefill_steps             = 0;
    std::uint64_t batched_prefill_members           = 0;
    // Lossy long-prompt prefill (LossyPrefillOptions), one outcome per request that took the path:
    // its selection dropped tokens and the kept ones were prefilled (completed); the selection
    // kept everything, or the request found the one scout taken and prefilled in full (skipped);
    // it was cancelled, or its scout was ended for memory pressure, before that (aborted). Also
    // the prompt tokens the scouts scored, the tokens their selections kept, and follow-up prompts
    // rewritten onto a selected lineage (alias hits).
    std::uint64_t lossy_prefills_completed          = 0;
    std::uint64_t lossy_prefills_skipped            = 0;
    std::uint64_t lossy_prefills_aborted            = 0;
    std::uint64_t lossy_prefill_scouted_tokens      = 0;
    std::uint64_t lossy_prefill_kept_tokens         = 0;
    std::uint64_t lossy_prefill_alias_hits          = 0;
    // Summary strategy: admitted prompts whose middle this request summarised (new), and ones
    // that substituted a recorded summary (reused, a later turn of a summarised conversation).
    std::uint64_t lossy_prefill_summaries_new    = 0;
    std::uint64_t lossy_prefill_summaries_reused = 0;
    // Summary-strategy coldness probes the worker did not answer in time (the prompt was then
    // treated as warm and not summarised).
    std::uint64_t lossy_prefill_summary_probe_timeouts = 0;

    std::uint64_t root_selections               = 0;
    std::uint64_t checkpoint_selections         = 0;
    std::uint64_t reused_prompt_tokens          = 0;
    std::uint32_t last_selected_frontier_tokens = 0;

    std::uint64_t state_moves                 = 0;
    std::uint64_t state_forks                 = 0;
    std::uint64_t materialization_state_forks = 0;
    std::uint64_t state_restores              = 0;
    std::uint64_t state_d2h_count             = 0;
    std::uint64_t state_h2d_count             = 0;
    std::uint64_t state_d2d_count             = 0;
    std::uint64_t state_d2h_bytes             = 0;
    std::uint64_t state_h2d_bytes             = 0;
    std::uint64_t state_d2d_bytes             = 0;
    double state_d2h_seconds                  = 0.0;
    double state_h2d_seconds                  = 0.0;
    double state_d2d_seconds                  = 0.0;

    std::uint64_t main_kv_d2h_pages    = 0;
    std::uint64_t main_kv_h2d_pages    = 0;
    std::uint64_t main_kv_d2d_pages    = 0;
    std::uint64_t main_kv_d2h_bytes    = 0;
    std::uint64_t main_kv_h2d_bytes    = 0;
    std::uint64_t main_kv_d2d_bytes    = 0;
    double main_kv_d2h_seconds         = 0.0;
    double main_kv_h2d_seconds         = 0.0;
    double main_kv_d2d_seconds         = 0.0;
    std::uint64_t backend_kv_d2h_pages = 0;
    std::uint64_t backend_kv_h2d_pages = 0;
    std::uint64_t backend_kv_d2d_pages = 0;
    std::uint64_t backend_kv_d2h_bytes = 0;
    std::uint64_t backend_kv_h2d_bytes = 0;
    std::uint64_t backend_kv_d2d_bytes = 0;
    double backend_kv_d2h_seconds      = 0.0;
    double backend_kv_h2d_seconds      = 0.0;
    double backend_kv_d2d_seconds      = 0.0;

    std::uint64_t pressure_spill_pages             = 0;
    std::uint64_t partial_tail_cow_pages           = 0;
    std::uint32_t device_state_occupied_slots      = 0;
    std::uint32_t host_state_occupied_slots        = 0;
    std::uint32_t device_main_kv_occupied_pages    = 0;
    std::uint32_t device_backend_kv_occupied_pages = 0;
    std::size_t host_kv_occupied_bytes             = 0;
    // Unified physical Host context occupancy. Reserved destinations are included in occupied.
    std::size_t host_context_occupied_bytes = 0;
    std::size_t host_context_reserved_bytes = 0;
    // Allocator lifetime high-water mark, including reserved transfer destinations.
    std::size_t host_context_peak_occupied_bytes = 0;
    // Host allocator: free runs now, and allocations that found no run. A geometry failure had
    // enough free bytes in total but no single run that fit; a shortage failure had too few bytes.
    std::size_t host_context_free_extents          = 0;
    std::uint64_t host_context_geometry_failures   = 0;
    std::uint64_t host_context_shortage_failures   = 0;
    // Bytes in the pause snapshot reserve now (--host-pause-reserve-mib), a subset of occupied.
    std::size_t host_pause_reserve_occupied_bytes = 0;
    double actual_context_transfer_seconds       = 0.0;
    // Host-side failures the worker survived by failing the in-flight requests and clearing the
    // context cache instead of latching the Engine unavailable.
    std::uint64_t engine_recoveries = 0;

    // The durable context store (zero throughout when it is disabled).
    std::uint64_t context_store_images         = 0;
    std::uint64_t context_store_used_bytes     = 0; // what the cap is enforced against
    std::uint64_t context_store_logical_bytes  = 0; // directory size, hard-linked peer chunks in full
    std::uint64_t context_store_shared_bytes   = 0; // chunks also linked from a peer's directory
    std::uint64_t context_store_writes         = 0; // sessions written
    std::uint64_t context_store_write_failures = 0;
    std::uint64_t context_store_dropped        = 0; // sessions not written: write queue full
    std::uint64_t context_store_bytes_written  = 0; // new chunk bytes written (raw size)
    std::uint64_t context_store_bytes_stored   = 0; // what they took on disk after compression
    std::uint64_t context_store_bytes_reused   = 0; // chunk bytes already held, not rewritten
    std::uint64_t context_store_evicted        = 0; // removed for space, age or supersession
    std::uint64_t context_store_corrupt        = 0; // removed because they could not be read
    // context_store_corrupt by what was found: a chunk missing at start-up, a manifest that does
    // not parse or describe its image, a chunk whose bytes do not match (no bucket to repair it),
    // or the bucket's copy missing or damaged too.
    std::uint64_t context_store_corrupt_startup  = 0;
    std::uint64_t context_store_corrupt_manifest = 0;
    std::uint64_t context_store_corrupt_chunk    = 0;
    std::uint64_t context_store_corrupt_remote   = 0;
    std::uint64_t context_store_restored       = 0; // sessions restored into the cache at start-up
    std::uint64_t context_store_restored_bytes = 0;
    // Sessions found at start-up that were written under another model, configuration (KV,
    // recurrent state, speculative backend or draft window) or image format: never read, they age
    // out of the store.
    std::uint64_t context_store_foreign  = 0;
    double context_store_restore_seconds = 0.0;
    // Stored sessions brought back into the cache for a request that would otherwise have been
    // prefilled from further back, and the prompt tokens that bought.
    std::uint64_t context_store_hydrations         = 0;
    std::uint64_t context_store_hydrated_tokens    = 0;
    std::uint64_t context_store_hydration_failures = 0;
    // context_store_hydration_failures by reason, indexed by ContextStoreHydrationFailure.
    std::array<std::uint64_t, kContextStoreHydrationFailureReasons>
        context_store_hydration_failures_by_reason{};
    double context_store_hydration_seconds         = 0.0;
    // With a bucket: lookups of the bucket for a request that found nothing stored (and the time
    // requests spent waiting for them), those after which the store held a session ending on the
    // request's prompt, and the rate the store assumes for fetching missing chunks (downloaded,
    // verified and installed: the wait a fetch adds to a request).
    std::uint64_t context_store_lookups                = 0;
    std::uint64_t context_store_lookup_hits            = 0;
    double context_store_lookup_seconds                = 0.0;
    double context_store_remote_fetch_bytes_per_second = 0.0;
    // The rate the cost model currently assumes for reading a stored image back into the Host tier
    // (store read and import), learned from the reads observed so far; prices every hydration.
    double context_store_read_bytes_per_second = 0.0;
    // Idle writes: retained continuations queued for the store once unused for
    // ContextStoreOptions::idle_persist, and the Engine worker time spent copying their images out.
    std::uint64_t context_store_idle_writes            = 0;
    double context_store_idle_export_seconds           = 0.0;
    // Write-on-evict: continuations the cache was about to lose that were queued for the store
    // first, and the Engine worker time spent copying their images out.
    std::uint64_t context_store_eviction_writes        = 0;
    double context_store_eviction_export_seconds       = 0.0;
    // Public shared prefixes (system or tools prompts) written to the store, and the Engine
    // worker time spent copying them out.
    std::uint64_t context_store_shared_writes          = 0;
    double context_store_shared_export_seconds         = 0.0;
    // Images written straight from the cache to the store a chunk at a time while the Engine had
    // nothing else to run (idle, shared-prefix and shutdown writes; never held whole in RAM), and
    // those abandoned because a request arrived (written again later).
    std::uint64_t context_store_streamed_writes        = 0;
    std::uint64_t context_store_streams_abandoned      = 0;
    // Images not copied out for the writer because they would have taken the RAM held for it past
    // ContextStoreOptions::buffer_bytes (an idle one is streamed later instead; an evicted one is
    // recomputed if it comes back).
    std::uint64_t context_store_buffer_refusals        = 0;
    // With a remote: images only the remote holds, objects and bytes moved, and failures.
    std::uint64_t context_store_remote_images            = 0;
    std::uint64_t context_store_remote_uploads           = 0;
    std::uint64_t context_store_remote_upload_bytes      = 0;
    std::uint64_t context_store_remote_upload_failures   = 0;
    std::uint64_t context_store_remote_downloads         = 0;
    std::uint64_t context_store_remote_download_bytes    = 0;
    std::uint64_t context_store_remote_download_failures = 0;
    // context_store_remote_download_failures by cause: a transfer that failed, an object the
    // bucket did not have, one whose bytes did not match, a chunk that could not be installed in
    // the directory, or a listing (or the manifest reads of one) that failed.
    std::uint64_t context_store_remote_download_failures_transfer = 0;
    std::uint64_t context_store_remote_download_failures_missing  = 0;
    std::uint64_t context_store_remote_download_failures_damaged  = 0;
    std::uint64_t context_store_remote_download_failures_install  = 0;
    std::uint64_t context_store_remote_download_failures_listing  = 0;
    // Manifests a bucket refresh downloaded (not in remote_downloads), superseded sessions deleted
    // from the bucket, queued uploads a newer write of the conversation made unnecessary, and queued
    // uploads given up so their chunk files could leave a full directory.
    std::uint64_t context_store_remote_manifest_downloads      = 0;
    std::uint64_t context_store_remote_manifest_download_bytes = 0;
    std::uint64_t context_store_remote_retired                 = 0;
    std::uint64_t context_store_remote_uploads_skipped         = 0;
    std::uint64_t context_store_remote_uploads_dropped         = 0;
    // Remote-only manifests given up to keep them within their share of the directory's budget.
    std::uint64_t context_store_remote_only_dropped            = 0;
    // With peers: images imported from another engine's directory, the chunk bytes hard-linked
    // (not copied), images skipped, and links that failed.
    std::uint64_t context_store_peer_images        = 0;
    std::uint64_t context_store_peer_bytes_linked  = 0;
    std::uint64_t context_store_peer_skipped       = 0;
    std::uint64_t context_store_peer_link_failures = 0;
};

enum class ContextCostPresetSource : std::uint8_t {
    GenericDefault,
    CompiledDefault,
    External,
};

[[nodiscard]] inline constexpr const char*
context_cost_preset_source_name(ContextCostPresetSource source) noexcept {
    switch (source) {
    case ContextCostPresetSource::GenericDefault:
        return "generic-default";
    case ContextCostPresetSource::CompiledDefault:
        return "compiled-default";
    case ContextCostPresetSource::External:
        return "external";
    }
    return "unknown";
}

struct ContextCostSummary {
    ContextCostPresetSource transfer_source = ContextCostPresetSource::GenericDefault;
    ContextCostPresetSource prefill_source  = ContextCostPresetSource::GenericDefault;
    std::string hardware_class;
    std::string prefill_signature;
    std::filesystem::path preset_path;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    // The artifact's id (artifact::artifact_id_hex): the same for every copy of one conversion.
    std::string artifact_id;
    std::string cuda_sync_mode;
    std::vector<std::string> weight_formats;
    std::string prefill_signature;
    // KV value centring in effect (EngineOptions::kv_value_means): the means' digest as 16 hex
    // digits, empty when off. Part of the context-store binding.
    std::string kv_value_means_digest;
    // Conditions of this load the operator should know about (a model running with reduced quality,
    // say). The application's startup renderer logs each one as a warning once the engine is ready.
    std::vector<std::string> warnings;
    // Choices made at load the operator may want to see (Inkling-2's prefill chunk, say), logged as information.
    std::vector<std::string> notes;
    // The configured context store's directory when the store is off for this run (Qwen3.8-Flash-Next: the
    // RAM ledger could not spare the context cache it restores into; `warnings` says why). Empty otherwise.
    std::string context_store_off_for_run;
    // Why, in a few words (the same cause the warning names), for the startup context store line.
    std::string context_store_off_reason;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::uint64_t pinned_weight_bytes  = 0; // host-pinned weights (overlay vision tower)
    std::uint64_t overlay_window_bytes = 0; // device bytes one overlay vision window borrows
    std::size_t device_object_count    = 0;
    std::size_t host_object_count      = 0;
    // With vision on, whether the model also takes video (the Qwen models do; Inkling-2 takes images only).
    bool takes_video = true;
    ContextCostSummary context_cost;
};

} // namespace ninfer
