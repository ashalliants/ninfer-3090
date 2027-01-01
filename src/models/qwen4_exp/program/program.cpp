// Adapted from Infernix a3edb450 src/models/qwen4_exp/program/program.cpp and program_impl.h
// (Apache-2.0).
// Modified for NInfer-3090: the execution contract is NInfer's (see program.h); one lane over the
// single-sequence forward of PR 8; n-gram drafts, the CPU miss service, the SSD tier, landing
// frames, the layer walk and /v1/decide are not ported. Prefix reuse is NInfer's context cache
// contract (the Qwen3.5 Program's capture, binding and reclaim semantics) over a pinned Host tier,
// not Infernix's hybrid prefix cache; its MTP drafter rules follow Infernix's design §19.3.1
// (MR1-MR6). See docs/maintainer/flash-next-context-cache.md.
// Image input (PR 14) follows Infernix's vision_program.cpp and rope_positions: M-RoPE positions
// staged per call, the encode in frames lent by the expert cache, the handoff scattered over the
// image tokens of each prefill call and of the drafter's cells. Modified: the whole encode runs in
// the prompt's first prefill unit (one lane: Infernix's stepped placement L is not needed), item by
// item through Qwen3.5's streamed tower (execution/vision.h).
// MTP speculation (PR 13) follows Infernix's mtp_draft / verify / commit_verified / mtp_catch_up and
// choose_draft_length for one lane: chained drafter steps, a W-column verification whose records
// commit through the GDN replay fold, qsa_commit_tails and ple_conv_commit, then the drafter's
// committed cells. Modified: the round's tokens come back to the host twice (the drafts, for the
// n-gram rows the verification reads, and the licensed tokens), each graph is captured per width,
// and --mtp-fixed bypasses the draft-length policy (measurement).
// Kept from Infernix: the device plan and its spill checks, the elastic VMM KV pool that borrows
// from the expert frames (grow_kv's order: the frames release memory before the pool maps it), the
// expert cache (LFRU, decode promotion budget and cadence, warm-start state), the VRAM control law
// at round boundaries, the link probe, the power-throttling opt-out, the decode CUDA graph, and
// (PR 10) wide prefill calls whose workspace and expert-stream ring are frames lent by the expert
// cache, with the next call's n-gram rows read while one runs. Unlike Infernix, the pool shrinks at
// the next admission that needs less (one lane: no idle timer), not after 60 s idle, and a growth
// that does not fit fails the request instead of waiting for another lane.

#include "models/qwen4_exp/program/program.h"
#include "models/qwen4_exp/program/dflash2_drafter.h"
#include "models/qwen3_5/program/speculative/ngram_proposer.h"

#include "artifact/reader.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/host_flag_wait.h"
#include "core/host_gather.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/link_probe.h"
#include "core/nvtx.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "core/pinned_upload.h"
#include "core/power_throttling.h"
#include "core/tensor.h"
#include "core/vmm_arena.h"
#include "core/vram_budget.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/qwen4_exp/execution/forward.h"
#include "models/qwen4_exp/execution/parameters.h"
#include "models/qwen4_exp/execution/vision.h"
#include "models/qwen4_exp/frontend/ngram_hash.h"
#include "models/qwen4_exp/model.h"
#include "models/qwen4_exp/program/checkpoint_image.h"
#include "models/qwen4_exp/program/context_cache.h"
#include "models/qwen4_exp/program/constrained_window.h"
#include "models/qwen4_exp/program/cpu_error_word.h"
#include "ninfer/card_profile.h"
#include "ninfer/ops/requantize.h"
#include "models/qwen4_exp/program/draft_policy.h"
#include "models/qwen4_exp/program/expert_cache/expert_state.h"
#include "models/qwen4_exp/program/expert_residency.h"
#include "models/qwen4_exp/program/fold_stream.h"
#include "models/qwen4_exp/program/lazy_kv_extent.h"
#include "models/qwen4_exp/program/logprobs_rows.h"
#include "models/qwen4_exp/program/ngram_rows.h"
#include "models/qwen4_exp/program/ngram_volume.h"
#include "models/qwen4_exp/program/nvme_tier.h"
#include "models/qwen4_exp/program/endpoint_room.h"
#include "models/qwen4_exp/program/resident_lane.h"
#include "models/qwen4_exp/program/rope_positions.h"
#include "models/qwen4_exp/program/vram_monitor.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/rows.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/ple.h"
#include "ninfer/kv_format.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/top_logprobs.h"
#include "ops/offloaded_sparse_moe/cpu_share.h"
#include "ops/common/relaxed_accept.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <deque>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <system_error>
#include <utility>

namespace ninfer::models::qwen4_exp {

// The volta-revival port's host policies are on by default in sm_70 builds (measured there, with partial RAM
// residency) and off elsewhere, where the defaults are master's. env_switch reads a "0"/"1" override.
bool env_switch(const char* name, bool fallback) noexcept {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    return std::strcmp(value, "0") != 0;
}

constexpr bool kVoltaDefault = kCardProfile.volta_program_defaults;

// --spec dflash2: the most drafts an MTP round takes beside DFlash2, and the most rounds DFlash2 rests after one
// whose drafts it kept none of (program.cpp, try_speculate). Measured on a V100 (2026-12-04): rests capped at 4,
// 8, 16 or 32 rounds served the same; resting after rounds that verified fewer than 1, 2 or 3 drafts lost more on
// code and chat (-2 to -11%) than it won on prose (+2 to +6%).
constexpr std::int32_t kDFlash2MtpDrafts = 2;
constexpr std::int32_t kDFlash2MaxRest   = 8;
// --ngram-draft-tokens: the most tokens one copy round verifies. Every op in the sm_70 verification
// path is column-exact up to 16 columns (ggml_q8_hmma, ggml_mmvq chunked fallback, projection_direct_sm70,
// bf16_a16_gemv_columns, hc_int8, qsa_attention column-invariant, moe_route_dispatch, moe_experts_narrow,
// causal_conv1d, gdn_replay_record), so up to 15 copy drafts give bit-identical greedy output.
// NINFER_MAX_COPY_DRAFTS (1..15) overrides the cap for A/B testing.
constexpr std::uint32_t kMaxCopyDrafts = kCardProfile.max_copy_drafts;
// NINFER_MAX_COPY_DRAFTS when it holds 1..15; 0 when unset or invalid (the built-in caps apply).
inline std::uint32_t copy_drafts_override() noexcept {
    static const std::uint32_t value = [] {
        const char* env = std::getenv("NINFER_MAX_COPY_DRAFTS");
        if (env == nullptr || *env == '\0') { return 0U; }
        const int parsed = std::atoi(env);
        return parsed >= 1 && parsed <= 15 ? static_cast<std::uint32_t>(parsed) : 0U;
    }();
    return value;
}
inline std::uint32_t copy_drafts(const ProgramOptions& o) noexcept {
    const std::uint32_t override = copy_drafts_override();
    return std::min(o.ngram_draft_tokens, override != 0 ? override : kMaxCopyDrafts);
}
// A copy round's width when the VRAM expert cache holds under 95% of the routed experts (Flash-Next's
// IQ3 build on a Tesla V100): a 16-column round routes to several times the experts a 4-column MTP round
// does, and the misses cost more than the longer copy saves. Measured 2026-12-16 (Flash-Next, MTP3, 200 W,
// greedy, the n-gram table loaded): copy windows 15 / 7 / 3 gave 55 / 76 / 79 tok/s on an edited Python
// file and 88 / 122 / 99 on a shell script, against 71 and 87 without copies. A valid NINFER_MAX_COPY_DRAFTS
// wins (Program::copy_window_cap).
constexpr std::uint32_t kPartialCacheCopyDrafts = 7;
namespace detail {

using Clock = std::chrono::steady_clock;

struct BasePlanImpl {
    runtime::RequestPlanSummary summary;
    // --ngram-draft-tokens: the Frontend's copy index over the prompt and its proposal-only sources (the de-numbered
    // runs of its tool results), built on the preparing thread. The lane's first copy proposal takes it (a request
    // bound again after that builds a prompt-only index instead).
    mutable std::unique_ptr<qwen3_5::detail::NgramRequestIndex> ngram_index;
    qwen3_5::PreparedContextCache context_cache;
    ops::SamplingConfig sampling;
    // logprobs / top_logprobs: the alternatives the request asks for with each token's log-probability (0: the
    // token's own only); nullopt when it asks for none, and then no round computes them for it.
    std::optional<std::uint32_t> logprobs_top_k;
    std::shared_ptr<const std::vector<TokenId>> prompt;
    // A prompt with media: its M-RoPE positions ([3, prompt tokens] axis-major) and rope delta, the
    // control of every item (prompt order), their patches, the image tokens' positions (ascending;
    // handoff column c is token visual[c]) and the encode's plan.
    std::vector<std::int32_t> rope_positions;
    std::int32_t rope_delta = 0;
    std::shared_ptr<const qwen3_5::VisionControl> vision;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::vector<std::uint32_t> visual;
    execution::VisionPassPlan vision_plan;
    // The context cache (reuse: prefix reuse allowed and the cache on): the prompt's identity (its
    // checkpoints' tokens, positions, media and digests), the Program configuration's tag, and the
    // prompt frontiers it captures with their checkpoint roles, ascending (the Qwen3.5 Program's
    // capture groups).
    struct CaptureGroup {
        std::uint32_t frontier = 0;
        std::vector<runtime::CheckpointRole> roles;
    };
    bool reuse = false;
    std::shared_ptr<const CheckpointIdentity> identity;
    std::uint32_t identity_tag = 0;
    // The refusal-steering vector the request selected (an index into ProgramOptions::steering), or
    // -1: the forward removes its direction from this request's columns, and `identity_tag` is the
    // vector's, so only a request that selected the same vector reuses this one's context.
    std::int32_t steering = -1;
    // The LoRA adapter the request selected (an index into ProgramOptions::loras), or -1; with
    // `steering` it picks `identity_tag` (variant_tag).
    std::int32_t lora = -1;
    std::vector<CaptureGroup> captures;
    std::uint32_t recovery = 0; // the typed rewrite's recovery frontier (0: none)
    // The template closes this turn by rewriting it (RewriteCheckpointKind::TurnClosure): the next
    // turn's prompt does not extend this request's endpoint, so the endpoint never displaces the
    // prompt's own checkpoints (endpoint_room_victims).
    bool turn_closure = false;
    // The capture groups' and the typed rewrite's execution frontiers inside the prompt, ascending:
    // prefill calls end there whether or not the cache is on.
    std::vector<std::uint32_t> splits;
    // The prompt's media items, for pricing the prefill a source leaves (prefill_work_between).
    std::vector<MediaCost> media;
};

struct ResumeStateImpl {
    std::uint32_t frontier = 0;
};

struct ContractAccess {
    static SequenceHandle make_sequence(const void* owner, std::uint32_t lane, std::uint64_t epoch) noexcept {
        SequenceHandle out;
        out.owner_ = owner;
        out.lane_  = runtime::LaneId{lane};
        out.epoch_ = epoch;
        return out;
    }
    static const void* owner(const SequenceHandle& h) noexcept { return h.owner_; }
    static std::uint32_t lane(const SequenceHandle& h) noexcept { return h.lane_.value; }
    static std::uint64_t epoch(const SequenceHandle& h) noexcept { return h.epoch_; }

    static PendingBatch make_pending(const void* owner, std::uint64_t transaction, SequenceHandle row,
                                     std::span<const TokenId> tokens, runtime::ExecutionTiming timing,
                                     bool constraint_failed) {
        PendingBatch out;
        out.owner_                = owner;
        out.transaction_          = transaction;
        out.row_count_            = 1;
        out.rows_[0]              = row;
        out.tokens_               = tokens;
        out.timing_               = timing;
        out.constraint_failed_[0] = constraint_failed;
        return out;
    }
    // A verification round's batch: the row licenses `count` tokens of `tokens` (stride wide), or
    // fails when they run into a grammar dead end.
    static PendingBatch make_speculative(const void* owner, std::uint64_t transaction, SequenceHandle row,
                                         std::span<const TokenId> tokens, std::int32_t count, std::uint32_t stride,
                                         runtime::ExecutionTiming timing, bool constraint_failed) {
        PendingBatch out = make_pending(owner, transaction, row, tokens, timing, constraint_failed);
        out.counts_[0]   = count;
        out.stride_      = stride;
        out.speculative_ = true;
        return out;
    }
    // A plain round over several rows: one sampled token per row.
    static PendingBatch make_rows(const void* owner, std::uint64_t transaction, std::span<const SequenceHandle> rows,
                                  std::span<const TokenId> tokens, runtime::ExecutionTiming timing,
                                  std::span<const bool> constraint_failed) {
        PendingBatch out;
        out.owner_       = owner;
        out.transaction_ = transaction;
        out.row_count_   = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            out.rows_[i]              = rows[i];
            out.constraint_failed_[i] = constraint_failed[i];
        }
        out.tokens_ = tokens;
        out.timing_ = timing;
        return out;
    }
    // A verification round over several rows at once (docs/maintainer/mtp-multi-row-lanes-design.md):
    // row i licenses counts[i] tokens of tokens (stride wide, row-major -- row i's tokens start at
    // tokens[i * stride]).
    static PendingBatch make_speculative_rows(const void* owner, std::uint64_t transaction,
                                              std::span<const SequenceHandle> rows, std::span<const TokenId> tokens,
                                              std::span<const std::int32_t> counts, std::uint32_t stride,
                                              runtime::ExecutionTiming timing, std::span<const bool> constraint_failed) {
        PendingBatch out = make_rows(owner, transaction, rows, tokens, timing, constraint_failed);
        for (std::size_t i = 0; i < rows.size(); ++i) { out.counts_[i] = counts[i]; }
        out.stride_      = stride;
        out.speculative_ = true;
        return out;
    }
    static const void* owner(const PendingBatch& p) noexcept { return p.owner_; }
    static std::uint64_t transaction(const PendingBatch& p) noexcept { return p.transaction_; }
    static std::span<const SequenceHandle> rows(const PendingBatch& p) noexcept { return {p.rows_.data(), p.row_count_}; }
    static bool speculative(const PendingBatch& p) noexcept { return p.speculative_; }
    // The tokens row `row` licenses: its count in a verification round, else one.
    static std::int32_t licensed(const PendingBatch& p, std::size_t row) noexcept { return p.speculative_ ? p.counts_[row] : 1; }
    static void token_logprobs(PendingBatch& p, std::size_t row, std::vector<runtime::TokenLogprobs> logprobs) {
        p.token_logprobs_.at(row) = std::move(logprobs);
    }
    static void consume(PendingBatch& p) noexcept {
        p.owner_       = nullptr;
        p.transaction_ = 0;
        p.row_count_   = 0;
        p.tokens_      = {};
        p.speculative_ = false;
        p.stride_      = 1;
    }
};

namespace {

// An NVTX range named by a literal, in the ninfer domain, for the TTFT path's host-side steps that
// have no nvtx::Name of their own (restore, capture, the n-gram row read, a prefill call's host
// work). Free when no profiler is attached.
class HostRange {
public:
    explicit HostRange(const char* name) noexcept {
        nvtxEventAttributes_t attributes{};
        attributes.version            = NVTX_VERSION;
        attributes.size               = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
        attributes.category           = static_cast<std::uint32_t>(nvtx::Category::Runtime);
        attributes.colorType          = NVTX_COLOR_ARGB;
        attributes.color              = nvtx::color(nvtx::Category::Control);
        attributes.messageType        = NVTX_MESSAGE_TYPE_ASCII;
        attributes.message.ascii      = name;
        nvtxDomainRangePushEx(nvtx::domain(), &attributes);
    }
    ~HostRange() { nvtxDomainRangePop(nvtx::domain()); }
    HostRange(const HostRange&)            = delete;
    HostRange& operator=(const HostRange&) = delete;
};

inline std::uint64_t elapsed_ns(Clock::time_point start) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

inline std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }
inline std::size_t align(std::size_t v, std::size_t a = 256) { return (v + a - 1) / a * a; }

double seconds(std::uint64_t ns) { return static_cast<double>(ns) * 1e-9; }

// --gdn-async-commit: folds run on fold streams in this process (Program::process_async_gdn_folds).
std::atomic<std::uint64_t> g_async_gdn_folds{0};
// --ngram-flag-wait: plain rounds and verifications run as one graph waiting for their rows
// (Program::process_ngram_flag_rounds / process_ngram_flag_verifications).
std::atomic<std::uint64_t> g_ngram_flag_rounds{0};
std::atomic<std::uint64_t> g_ngram_flag_verifications{0};
// Resident resume: bindings that resumed in place, without a restore (Program::process_resident_resumes).
std::atomic<std::uint64_t> g_resident_resumes{0};
// The context cache: endpoints skipped for lack of Host room, and endpoints that fitted only once
// the conversation's superseded points went (Program::process_endpoints_skipped / _endpoint_room_releases).
std::atomic<std::uint64_t> g_endpoints_skipped{0};
std::atomic<std::uint64_t> g_endpoint_room_releases{0};
static_assert(kWaitFlagTimeoutNs == ops::offloaded_moe::kHeartbeatTimeoutNs,
              "the n-gram flag wait times out like the CPU-miss wait");

// CUDA_LAUNCH_BLOCKING=1 (which compute-sanitizer's serialization resembles): a launch returns only
// once its work is done, so a round graph whose flag the host raises after the launch would always
// time out.
bool launch_blocking() noexcept {
    const char* value = std::getenv("CUDA_LAUNCH_BLOCKING");
    return value != nullptr && std::string_view(value) == "1";
}

// The KV pool's chunk: the VMM allocation granularity of the RTX 3090 (2 MiB).
constexpr std::size_t kKvChunkBytes = 2ULL << 20;
// Infernix's elastic pool backs this many tokens at startup and grows above it.
constexpr std::uint32_t kKvBaseTokens = 32768;
// Growth unit (4,096 tokens).
constexpr std::uint32_t kKvGrowPages = 64;
constexpr std::uint32_t kKvGrowTokens = kKvGrowPages * static_cast<std::uint32_t>(kPagedKVPageSize);
// Misses staged per pass of a layer's experts.
constexpr std::int32_t kStagingSlots = 64;
// Lanes (requests decoded in the same rounds): up to the forward's row bound (kMaxForwardRows, 8).
constexpr std::uint32_t kMaximumLanes = static_cast<std::uint32_t>(execution::kMaxForwardRows);
static_assert(kMaximumLanes < 16, "run_rows_part keys a round's lanes 4 bits each");
// Wide prefill calls: their workspace and the expert stream's ring are frames lent by the expert
// cache for the prompt, so the static workspace stays sized for the configured chunk. A prompt
// shorter than kStreamMinColumns runs static calls without the stream.
// Width: kWideChunk (8,192) on a slow link (below kSlowLinkShare of the reference, measured at
// startup), kFastLinkWideChunk (4,096, Infernix's) otherwise. A call streams nearly every
// non-resident expert whatever its width, so on a slow link twice the columns halve the streamed
// bytes per token (V100 over a 3.3 GB/s link: 38K-token prompt 40.9-41.0 -> 37.5 s, 8K 9.1-9.5 ->
// 8.2 s, 10.7K 13.0 -> 12.45 s, the same output). A fast link has not been measured at 8,192, so it
// keeps 4,096. The plan (IO, the workspace cap, the CPU share's columns) is sized for kWideChunk
// either way; ProgramImpl::wide_call() picks the width once the link is known.
constexpr std::int32_t kWideChunk         = 8192;
constexpr std::int32_t kFastLinkWideChunk = 4096;
// sm_70 builds plan 16,384-column calls (NINFER_WIDE_CHUNK overrides): with the tensor-core expert and attention
// kernels a V100 call is short enough that the streamed experts dominate again (72.8K-token prompt 4.13k -> 4.74k
// tok/s, the router's config, 2026-12-15).
constexpr std::int32_t default_wide_chunk() noexcept { return kCardProfile.wide_chunk_multiple * kWideChunk; }
constexpr std::int32_t kStreamMinColumns = 512;
// Fewest ring frames a narrowed wide call is lent beside its workspace (staging takes the rest).
constexpr std::uint32_t kMinLendRing = 64;
// Ring frames per half: a layer's every expert, so every non-resident one streams and a wide call
// needs no staging pass (resident counts vary widely by layer: a 320-frame half left 29% of the
// misses to the staging kernel, 1.5 s of a 32K prompt).
// A layer call with at most this many misses reads them zero-copy instead of staging them: one or
// two misses stream over PCIe beside the resident experts' compute faster than a stage copy that
// precedes it (PR 11 measurements in flash-next-plan.md).
constexpr std::int32_t kZeroCopyMisses = 2;
// Promotions per layer call of a decode round (Infernix design section 19.2: one measured fastest).
constexpr std::size_t kDecodePromotionsPerLayer = 1;
// Once the frames are full, decode promotes only every interval-th round on the reference link.
constexpr std::uint64_t kDecodePromotionInterval = 4;
// Optional A/B override after initial cache warmup. Zero freezes the resident set.
std::optional<std::uint64_t> decode_promotion_interval_override() {
    static const std::optional<std::uint64_t> value = []() -> std::optional<std::uint64_t> {
        const char* text = std::getenv("NINFER_DECODE_PROMOTION_INTERVAL");
        if (!text || !*text) { return std::nullopt; }
        std::uint64_t interval = 0;
        const char* end = text + std::strlen(text);
        const auto result = std::from_chars(text, end, interval);
        if (result.ec != std::errc{} || result.ptr != end || interval > 1024) {
            throw std::invalid_argument("NINFER_DECODE_PROMOTION_INTERVAL must be an integer in [0, 1024]");
        }
        return interval;
    }();
    return value;
}

constexpr double kReferenceLinkBytesPerSecond    = 27.5e9;
// A link below this share of the reference fills a warm start's free frames in the background at
// startup (fill_free_frames_on_slow_link).
constexpr double kSlowLinkShare = 0.5;
// On such a link --cpu-verify-misses hands the CPU up to this many of a verification layer call's
// misses and keeps none back for the link (pcie_divisor 0), against the service's 4 and a third kept
// on a fast link: copying a 1.5 MB expert at ~3 GB/s costs more than the CPU computing its few
// columns. V100 on a 3.3 GB/s link, a prompt's first (cold-cache) MTP3 pass, story/code/zh/fr:
// 72.5/72.7/68.9/80.4 -> 77.8/85.9/70.7/81.8 tok/s (8 jobs: 76.9/84.3/70.6/81.8; 32: no better);
// warm passes unchanged; the same output (placement-invariant routes).
constexpr int kSlowLinkVerifyJobs    = 16;
constexpr int kSlowLinkPcieDivisor   = 0;
// Calls this narrow promote at the decode rate; wider prefill calls promote nothing.
constexpr std::int32_t kServedCallColumns = 8;
// A seeded count is capped, so an expert used heavily in an old session yields to new uses.
constexpr std::uint32_t kSeedCountCap = 16;
// The share of the frames a warm start fills.
constexpr double kSeedShare = 0.5;
constexpr std::chrono::minutes kExpertStateInterval{10};
// The context cache: the prompt's capture sets aside an endpoint's image and the pages of this many
// generated tokens, so finish() can capture it when the Host tier is otherwise full; the gather's
// row and per-block piece sizes for the Host copies.
constexpr std::uint32_t kEndpointReserveTokens = 2048;
// Prompt frontiers below this are not captured (see plan_request): about 0.2 s of prefill.
constexpr std::uint32_t kMinimumCaptureTokens = 512;
constexpr std::size_t kGatherRow               = 16 * 1024;
constexpr std::size_t kGatherPiece             = 64 * 1024;

ops::SamplingConfig translate(const ResolvedSamplingParameters& s) {
    if (!std::isfinite(s.temperature) || !std::isfinite(s.top_p) || !std::isfinite(s.min_p) ||
        !std::isfinite(s.presence_penalty) || !std::isfinite(s.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (s.top_p < 0.0F || s.top_p > 1.0F) { throw std::invalid_argument("top_p must be in [0,1]"); }
    if (s.min_p < 0.0F || s.min_p > 1.0F) { throw std::invalid_argument("min_p must be in [0,1]"); }
    ops::SamplingConfig out;
    out.temperature       = s.temperature;
    out.top_k             = s.top_k;
    out.top_p             = s.top_p;
    out.min_p             = s.min_p;
    out.presence_penalty  = s.presence_penalty;
    out.frequency_penalty = s.frequency_penalty;
    out.seed              = s.seed;
    out.relaxed_threshold = s.relaxed_drafting;
    return out;
}

// The paged KV of every attention layer and the block table, each plane page-major so pages [0, n)
// are a prefix of every plane: K and V codes, their FP16 group scales and the pooled
// index keys. Planes start on chunk boundaries, so the elastic pool maps each plane's prefix.
struct KvLayout {
    struct Plane {
        std::size_t offset     = 0;
        std::size_t page_bytes = 0;
    };
    PagedKVStorageLayout stored; // the format's planes, the same for every layer
    std::uint32_t pages = 0; // the pool's pages (every lane's extent comes out of them)
    std::vector<std::array<Plane, 5>> layers; // k, v, k scales, v scales, pooled keys
    std::size_t table       = 0;
    std::size_t table_bytes = 0; // one block table per lane
    std::size_t bytes       = 0;

    // `layers` attention layers: the text model's, plus the MTP drafter's when it runs. The block
    // tables take `table_words` entries (the lanes' tables, each as long as a lane's context).
    static KvLayout plan(const TextConfig& c, KvCacheStorage storage, std::uint32_t pages, std::uint32_t layers,
                         std::size_t table_words) {
        KvLayout out;
        out.pages  = pages;
        out.stored = paged_kv_storage_layout(storage, dim(c.attention.head_dim));
        const PagedKVStorageLayout& stored = out.stored;
        const std::size_t head_page = std::size_t(kPagedKVPageSize) * c.attention.kv_heads; // one page's vectors
        const std::size_t pooled = c.qsa.index_head_dim / c.qsa.compress_ratio;
        const std::size_t keys   = pooled * kPagedKVPageSize * 2;
        out.table_bytes          = table_words * 4;
        std::size_t at           = align(out.table_bytes, kKvChunkBytes);
        out.table                = 0;
        for (std::uint32_t l = 0; l < layers; ++l) {
            std::array<Plane, 5> planes{};
            const std::size_t per_page[5] = {stored.key.data_bytes() * head_page, stored.value.data_bytes() * head_page,
                                             stored.key.scale_bytes() * head_page, stored.value.scale_bytes() * head_page, keys};
            for (int p = 0; p < 5; ++p) {
                planes[p] = {at, per_page[p]};
                at        = align(at + per_page[p] * pages, kKvChunkBytes);
            }
            out.layers.push_back(planes);
        }
        out.bytes = at;
        return out;
    }

    // The chunks pages [0, pages) of every plane and the block table need.
    [[nodiscard]] std::vector<std::uint8_t> chunks(std::uint32_t backed) const {
        std::vector<std::uint8_t> need(bytes / kKvChunkBytes, 0);
        const auto mark = [&](std::size_t offset, std::size_t n) {
            if (n == 0) { return; }
            for (std::size_t c = offset / kKvChunkBytes; c <= (offset + n - 1) / kKvChunkBytes; ++c) { need[c] = 1; }
        };
        mark(table, table_bytes);
        for (const auto& planes : layers) {
            for (const auto& plane : planes) { mark(plane.offset, plane.page_bytes * backed); }
        }
        return need;
    }

    [[nodiscard]] std::size_t mapped_bytes(std::uint32_t backed) const {
        const auto need = chunks(backed);
        return static_cast<std::size_t>(std::count(need.begin(), need.end(), std::uint8_t{1})) * kKvChunkBytes;
    }
};

// Per-call inputs: one pinned host block uploaded by the SMs (upload_pinned) before each call.
// With MTP it also holds the drafter's cells of a prefill call (ids, cells, RoPE words per
// sub-chunk) and of a round (draft-step cells, their RoPE words and block starts); with vision the
// call's image columns and the drafter cells' image columns; the n-gram rows come last, so a call's
// inputs and its rows upload separately.
struct IoLayout {
    std::size_t ids = 0, positions = 0, rope = 0, block_rope = 0, logit_columns = 0;
    std::size_t mtp_ids = 0, mtp_cells = 0, mtp_rope = 0, mtp_block_rope = 0;
    std::size_t draft_cells = 0, draft_rope = 0, draft_block_rope = 0, draft_anchor = 0;
    std::size_t vision_columns = 0, mtp_vision_columns = 0;
    // A plain round over several lanes: the slot of each row, each row's RoPE words (3 per row)
    // and pooled-block start (3 per row); the ids, positions and [rows, 3] RoPE words are the call's.
    std::size_t rows_slots = 0, rows_rope = 0, rows_block = 0;
    // Refusal steering: each column's steering set (I32, -1 for none) for a call of up to `columns`
    // columns or one per lane, staged with the call's other inputs.
    std::size_t steer = 0;
    // LoRA: the call's adapter slot (one word) or each lane's (I32, -1 for none).
    std::size_t lora = 0;
    std::size_t ngram = 0, bytes = 0;

    static IoLayout plan(std::size_t columns, std::size_t row_bytes, std::size_t logits, std::size_t drafts,
                         bool vision, std::size_t lanes) {
        IoLayout out;
        out.positions     = align(4 * columns);
        out.rope          = align(out.positions + 4 * columns);
        out.block_rope    = align(out.rope + 12 * columns);
        out.logit_columns = align(out.block_rope + 12);
        std::size_t at    = align(out.logit_columns + 4 * logits);
        out.rows_slots    = at;
        out.rows_rope     = align(out.rows_slots + 4 * lanes);
        out.rows_block    = align(out.rows_rope + 12 * lanes);
        at                = align(out.rows_block + 12 * lanes);
        out.steer         = at;
        at                = align(at + 4 * std::max(columns, lanes));
        out.lora          = at;
        at                = align(at + 4 * std::max<std::size_t>(lanes, 1));
        if (vision) {
            out.vision_columns = at;
            at                 = align(at + 4 * columns);
            if (drafts > 0) {
                out.mtp_vision_columns = at;
                at                     = align(at + 4 * (columns + 1));
            }
        }
        if (drafts > 0) {
            // A batched prefill call's segments each may prepend one cell and start their own sub-chunks.
            const std::size_t cells     = columns + std::max<std::size_t>(lanes, 1);
            const std::size_t subchunks = (cells + execution::kMtpChunkColumns - 1) / execution::kMtpChunkColumns + lanes;
            out.mtp_ids          = at;
            out.mtp_cells        = align(out.mtp_ids + 4 * cells);
            out.mtp_rope         = align(out.mtp_cells + 4 * cells);
            out.mtp_block_rope   = align(out.mtp_rope + 12 * cells);
            out.draft_cells      = align(out.mtp_block_rope + 12 * subchunks);
            out.draft_rope       = align(out.draft_cells + 4 * drafts);
            out.draft_block_rope = align(out.draft_rope + 12 * drafts);
            out.draft_anchor     = align(out.draft_block_rope + 12 * drafts);
            at                   = align(out.draft_anchor + 4);
        }
        out.ngram = at;
        out.bytes = align(out.ngram + row_bytes * columns);
        return out;
    }

    // The ranges of the block before the n-gram rows that a call of `columns` columns (and up to
    // `columns` drafter cells, draft steps or lanes) can write: each region's first `cap` bytes, cap
    // 16 bytes a column (no region holds more than 12 a column, nor more than columns + 1 entries).
    // Empty when they would not be much smaller than the whole prefix (then upload that).
    std::vector<UploadRange> prefix_ranges(std::size_t columns) const {
        std::size_t starts[] = {ids, positions, rope, block_rope, logit_columns, rows_slots, rows_rope,
                                rows_block, steer, lora, vision_columns, mtp_vision_columns, mtp_ids, mtp_cells,
                                mtp_rope, mtp_block_rope, draft_cells, draft_rope, draft_block_rope, draft_anchor};
        std::sort(std::begin(starts), std::end(starts));
        const std::size_t cap = 16 * (columns + 2);
        std::vector<UploadRange> out;
        std::size_t total = 0;
        for (std::size_t i = 0; i < std::size(starts); ++i) {
            if (i > 0 && starts[i] == starts[i - 1]) { continue; } // regions a model lacks share a start
            std::size_t next = ngram;
            for (std::size_t j = i + 1; j < std::size(starts); ++j) {
                if (starts[j] > starts[i]) {
                    next = starts[j];
                    break;
                }
            }
            const std::size_t bytes = std::min(next - starts[i], cap);
            if (bytes > 0) { out.push_back({starts[i], bytes}); }
            total += bytes;
        }
        if (out.size() > static_cast<std::size_t>(kMaxUploadRanges) || 4 * total > ngram) { return {}; }
        return out;
    }
};

// MTP speculation's device memory (one allocation): the verification records (GDN replay
// records, PLE convolution inputs, the text layers' raw index keys and the drafter's), copies of the
// QSA tails a verification or draft pools from, the convolution's discarded window, the drafter's
// residuals (a round's W columns, the saved one, the draft chain), its ones and the round's words.
struct SpecLayout {
    std::int32_t width = 0, drafts = 0;
    GdnReplayRecordLayout gdn;
    std::size_t gdn_bytes = 0;
    std::size_t ple = 0, qsa_keys = 0, mtp_keys = 0, tails = 0, mtp_tail = 0, conv = 0, slot = 0;
    std::size_t residuals = 0, saved = 0, chain = 0, ones = 0, words = 0, bytes = 0;
    // The drafter's saved residual of each lane (`saved_stride` apart) and the PLE slot word of
    // each lane's verification (`slot`: a word per lane holding the lane's index).
    std::size_t saved_stride = 0;
    // Round words (I32): the drafts, verification targets, licensed tokens, then one word each.
    // w_relaxed: the relaxed drafting count of a round that ran the relaxed instance.
    std::size_t w_drafts = 0, w_target = 0, w_licensed = 0, w_counts = 0, w_accepted = 0, w_extents = 0,
                w_lengths = 0, w_anchors = 0, w_commit = 0, w_mtp_ids = 0, w_relaxed = 0, w_count = 0;

    // The N-row batched verify's own scratch (docs/maintainer/mtp-multi-row-lanes-design.md),
    // appended after the single-row region above and never shared with it: the single-row scratch
    // only ever serves one speculating lane at a time (verify_view), but several rows' scratch
    // must coexist in the same round. Sized for `lanes` rows regardless of how many are active in
    // any one round.
    GdnReplayRecordLayout rows_gdn;
    std::size_t rows_gdn_bytes = 0, rows_gdn_offset = 0;
    std::size_t rows_ple = 0;              // BF16 [w, W, lanes]
    std::size_t rows_qsa_keys = 0, rows_qsa_keys_stride = 0; // row b's [Di, W, layers] slab at
                                                              // rows_qsa_keys + b * rows_qsa_keys_stride
    std::size_t rows_tails = 0, rows_tails_layer_stride = 0; // layer l, row b's tail at
                                                              // rows_tails + l * rows_tails_layer_stride + b * tail_bytes
    // The round's exported final residual (the drafter's catch-up input): BF16 [w, lanes * width],
    // flat like rows_ple -- row b's W columns at offset b * W of the round's own T = B * W prefix
    // (T <= lanes * width always, since B <= lanes and W <= width).
    std::size_t rows_residuals = 0;

    static SpecLayout plan(const TextConfig& c, std::int32_t drafts, std::size_t tail_bytes, std::size_t conv_bytes,
                           std::size_t lanes, const ProgramOptions& o) {
        SpecLayout out;
        out.drafts = drafts;
        out.width  = drafts + 1;
        const std::size_t W = static_cast<std::size_t>(out.width), w = c.residual_width();
        const std::size_t di = c.qsa.index_head_dim;
        LayoutBuilder builder;
        out.gdn = plan_gdn_replay_records(builder, gdn_records_spec(c, out.width, o.gdn_head_map));
        // The records' share of the plan (what ninfer_qwen4_exp_program_plan_test checks); `drafts` is
        // o.mtp_draft_tokens.
        out.gdn_bytes = plan_gdn_record_bytes(o, c);
        std::size_t at = out.gdn_bytes;
        const auto take = [&](std::size_t bytes) {
            const std::size_t here = at;
            at                     = align(at + bytes);
            return here;
        };
        out.ple       = take(c.ple ? w * W * 2 : 0);
        out.qsa_keys  = take(di * W * c.attention_layers * 2);
        out.mtp_keys  = take(di * W * 2);
        out.tails     = take(align(tail_bytes) * c.attention_layers);
        out.mtp_tail  = take(tail_bytes);
        out.conv      = take(conv_bytes);
        out.slot      = take(4 * lanes);
        // A rows round exports one residual per row too: the widest round has at least `lanes` columns.
        out.residuals = take(w * std::max<std::size_t>(W, lanes) * 2);
        out.saved_stride = align(w * 2);
        out.saved     = take(out.saved_stride * lanes);
        out.chain     = take(w * 2);
        out.ones      = take(static_cast<std::size_t>(c.hc.streams) * execution::kMtpWideChunkColumns * 4);
        // Round words.
        out.w_drafts   = 0;
        out.w_target   = out.w_drafts + static_cast<std::size_t>(drafts);
        out.w_licensed = out.w_target + W;
        out.w_counts   = out.w_licensed + W;
        out.w_accepted = out.w_counts + 1;
        out.w_extents  = out.w_accepted + 1;
        out.w_lengths  = out.w_extents + 1;
        out.w_anchors  = out.w_lengths + 1;
        out.w_commit   = out.w_anchors + 1;
        out.w_mtp_ids  = out.w_commit + 1;
        out.w_relaxed  = out.w_mtp_ids + W;
        out.w_count    = out.w_relaxed + 1;
        out.words      = take(4 * out.w_count);
        // The N-row batched verify's own region (see the struct comment): a second, independent
        // GdnReplayRecords sized record_capacity = lanes, then the rest of its scratch, all appended
        // after the single-row region above via the same `take()` builder. try_speculate_rows()
        // immediately declines without --mtp-rows-verify, so this region is dead weight for every
        // other MTP program -- skip it so spec_backing_'s allocation (counted before
        // expert-residency sizing) doesn't cost VRAM/cache headroom a disabled flag never uses
        // (codepulse, PR #451).
        if (o.mtp_rows_verify) {
            GdnReplayRecordSpec rows_spec = gdn_records_spec(c, out.width, o.gdn_head_map);
            rows_spec.record_capacity     = static_cast<std::int32_t>(lanes);
            LayoutBuilder rows_builder;
            out.rows_gdn       = plan_gdn_replay_records(rows_builder, rows_spec);
            out.rows_gdn_bytes = align(out.rows_gdn.payload_bytes());
            out.rows_gdn_offset      = take(out.rows_gdn_bytes);
            out.rows_ple             = take(c.ple ? w * W * lanes * 2 : 0);
            out.rows_qsa_keys_stride = align(di * W * c.attention_layers * 2);
            out.rows_qsa_keys        = take(out.rows_qsa_keys_stride * lanes);
            out.rows_tails_layer_stride = align(tail_bytes * lanes);
            out.rows_tails              = take(out.rows_tails_layer_stride * c.attention_layers);
            out.rows_residuals          = take(w * static_cast<std::size_t>(out.width) * lanes * 2);
        }
        out.bytes      = at;
        return out;
    }
};

struct Layout {
    std::int32_t chunk = 0, wide_chunk = 0, columns = 0, token_domain = 0;
    // The most drafts MTP or DFlash2 verify a round (mtp_draft_tokens); `drafts` also covers n-gram copies.
    std::int32_t neural_drafts = 0;
    // The most columns one round routes through Forward::moe() -- `columns` under the plain and
    // single-row MTP paths, but a genuine --mtp-rows-verify round routes B * W, same bound as
    // io_columns below. ExpertResidency sizes its route log from this (table_bytes and the runtime
    // constructor's max_columns); using `columns` alone there let Forward::route_log() throw during
    // every routed layer of a round the rows eligibility check otherwise allowed (codepulse, PR
    // #451).
    std::int32_t expert_route_columns = 0;
    std::size_t wide_work = 0; // workspace of a wide call (in the lent frames)
    // pages: one lane's context; pool_pages: the KV pool every lane's extent comes out of.
    std::uint32_t lanes = 1, pages = 0, pool_pages = 0, base_pages = 0;
    KvLayout kv;
    IoLayout io;
    // One lane's state image (its sections below, the PLE slot word included) and the device
    // backing of every lane's, slot-minor: each section holds `lanes` copies of one lane's piece.
    struct StateSection {
        std::size_t at = 0;    // lane 0's copy in the backing
        std::size_t bytes = 0; // one lane's copy
        std::size_t image = 0; // the section's offset in a lane's state image
    };
    std::vector<StateSection> sections; // in image order; the slot word is not a section
    std::size_t state_total = 0, slots_at = 0;
    std::size_t state = 0, gdn_conv = 0, gdn_recurrent = 0, ple = 0, tail = 0;
    std::size_t work = 0, staging = 0, mask_words = 0;
    std::uint64_t frame_stride = 0;
    int sms                    = 0;
    bool vmm                   = false;
    // MTP speculation: the most drafts a round verifies (0: off) and the widest round, 1 + drafts.
    std::int32_t drafts = 0, max_width = 1;
    SpecLayout spec;
    ProgramDevicePlan bytes;
};

// The widest round the FP32/BF16 logits scratch must hold. A plain round needs at most `lanes`
// columns (one per lane); a single-row MTP verify needs at most `max_width`. --mtp-rows-verify
// batches every active lane's own `max_width` columns into one round (T = B * W, B <= lanes, W <=
// max_width), so with it on the scratch must be sized for the *product*, not just the larger of
// the two -- sizing it as max(max_width, lanes) let a 2-lane, W=4 round write 8 columns into a
// 4-column buffer, silently overrunning into the sampling scratch that follows it (bug 7).
std::size_t logit_columns_for(std::int32_t max_width, std::uint32_t lanes, bool mtp_rows_verify) noexcept {
    return mtp_rows_verify ? static_cast<std::size_t>(max_width) * lanes
                           : std::max<std::size_t>(static_cast<std::size_t>(max_width), lanes);
}

// The token log-probabilities' outputs (ops::top_logprobs) over `columns` logits columns at the Op's largest k:
// chosen FP32 [columns], top ids I32 and top log-probabilities FP32 [k, columns], each 256-aligned.
std::uint64_t logprobs_bytes(std::uint64_t columns) noexcept {
    const auto k = static_cast<std::uint64_t>(ops::kTopLogprobsMaxK);
    return (4ULL + 8ULL * k) * columns + 3ULL * 256;
}

// The bytes of one column's n-gram rows (every head's row of the PLE volume); 0 without a PLE layer.
std::size_t ngram_column_bytes(const TextConfig& c) {
    if (!c.ple) { return 0; }
    return static_cast<std::size_t>(c.ple->table.row_bytes) * NgramHash(c.ple->ngram, 0).heads();
}

// Options that act on parts the model does not have are refused rather than ignored: a dense model
// (no routed experts) has no expert cache, frames, CPU miss service or expert-specific kernels, and
// a model without a PLE layer reads no n-gram volume.
void refuse_absent_parts(const ProgramOptions& o, const TextConfig& c) {
    const auto refuse = [&c](const std::string& what) {
        throw std::invalid_argument(model_label(c) + ": " + what);
    };
    if (!c.moe) {
        const std::string dense = " acts on routed experts, which this dense model does not have: remove it";
        if (o.partial_ram_residency) { refuse("--partial-ram-residency" + dense); }
        if (o.cpu_verify_misses) { refuse("--cpu-verify-misses" + dense); }
        if (o.prefill_cpu_share_num != 0) { refuse("--prefill-cpu-share" + dense); }
        if (o.shared_expert_stream) { refuse("--shared-expert-stream" + dense); }
        if (o.moe_precast_input) { refuse("--moe-precast-input" + dense); }
        if (o.moe_gate_up_registers) { refuse("--moe-gate-up-registers" + dense); }
        if (o.moe_fused_route) { refuse("--moe-fused-route" + dense); }
        if (o.expert_cache_bytes) { refuse("--expert-cache-mib" + dense); }
        if (!o.expert_state.empty()) { refuse("--expert-state" + dense); }
        if (o.kv_base_tokens != 0) {
            refuse("kv_base_tokens: a dense model maps its whole KV pool at startup (there are no expert frames for "
                   "it to grow into): leave it at 0");
        }
        if (o.vision) {
            refuse("--vision encodes images in lent expert-cache frames, and this dense model has no expert cache: "
                   "remove --vision");
        }
    }
    // The CPU expert path (miss service, worker team) serves Qwen3.8-Flash-Next's experts [E, 2560, 640] and the
    // routed Qwen4-35B-A3B's [256, 2048, 512] (ops::offloaded_moe::kQwen4A3bShape, the narrow route), as is the
    // register gate/up variant; the int8 and fused-read mixer routes for hidden sizes 2560 and 2048.
    if (c.moe && (c.hidden_size != 2560 || c.moe->intermediate != 640)) {
        const std::string shape = " is built for Qwen3.8-Flash-Next's [E, 2560, 640] experts only, not this model's [" +
                                  std::to_string(c.moe->experts) + ", " + std::to_string(c.hidden_size) + ", " +
                                  std::to_string(c.moe->intermediate) + "]: remove it";
        const bool qwen4_a3b = c.hidden_size == ops::offloaded_moe::kQwen4A3bShape.hidden &&
                               c.moe->intermediate == ops::offloaded_moe::kQwen4A3bShape.intermediate;
        if (o.cpu_verify_misses && !qwen4_a3b) { refuse("--cpu-verify-misses" + shape); }
        if (o.prefill_cpu_share_num != 0 && !qwen4_a3b) { refuse("--prefill-cpu-share" + shape); }
        if (o.moe_gate_up_registers && !qwen4_a3b) { refuse("--moe-gate-up-registers" + shape); }
    }
    if (c.hidden_size != 2560 && c.hidden_size != 2048) {
        const std::string width = " is built for hidden sizes 2560 (Qwen3.8-Flash-Next) and 2048 (Qwen4-35B-A3B) only, not this model's " +
                                  std::to_string(c.hidden_size) + ": remove it";
        if (o.hc_fused_read && c.hidden_size != 2048) { refuse("--hc-fused-read" + width); }
        if (o.hc_int8 && c.hidden_size != 2048) { refuse("--hc-int8" + width); }
    }
    if (!ops::qsa_attention_reads(o.kv_cache)) {
        refuse(std::string("its attention does not read a ") + kv_format_name(o.kv_cache) + " KV cache on this build: use --kv-dtype int8");
    }
    if (!c.ple) {
        const std::string none = " reads the PLE n-gram volume, and this model has no PLE layer: remove it";
        if (!o.ngram_volume.empty()) { refuse("an n-gram volume was given (--ngram-volume), but this model has no PLE layer"); }
        if (o.ngram_ram_bytes != 0) { refuse("--ngram-ram-mib" + none); }
        if (o.ngram_prefetch) { refuse("--ngram-prefetch" + none); }
        if (o.ngram_flag_wait) { refuse("--ngram-flag-wait" + none); }
    }
}

CheckpointGeometry checkpoint_geometry(const Layout& plan, const TextConfig& c);

// Endpoint staging buffers (ProgramDevicePlan::endpoint_staging): a finish copies its lane's state
// image into one and the Host tier is written from it in the background, so the finish neither waits
// for the copy over the bus nor holds the compute stream for it (about 21 ms for the 63 MiB image over
// a Tesla V100's x4 link, once per request). Several lanes often finish in one round; a finish that
// finds every buffer still copying waits for the oldest.
std::uint32_t endpoint_staging_buffers(std::uint32_t lanes) noexcept { return lanes; }

Layout plan_layout(const ProgramOptions& o, const TextConfig& c, std::uint32_t public_tokens,
                   std::span<const std::uint64_t> strides) {
    const std::string M = model_label(c); // the model in messages
    if (o.max_concurrency < 1 || o.max_concurrency > kMaximumLanes) {
        throw std::invalid_argument(
            M + " serves 1 to " + std::to_string(kMaximumLanes) + " requests at once: use --max-concurrency 1.." +
            std::to_string(kMaximumLanes));
    }
    if (o.max_context == 0 || o.prefill_chunk == 0) {
        throw std::invalid_argument(M + ": max_context and prefill_chunk must be nonzero");
    }
    if (o.max_context > c.max_position_embeddings) {
        throw std::invalid_argument(M + ": max_context " + std::to_string(o.max_context) +
                                    " exceeds the model's " + std::to_string(c.max_position_embeddings) +
                                    " positions");
    }
    if (public_tokens == 0 || public_tokens > c.vocab_size) {
        throw std::invalid_argument(M + ": the tokenizer's domain exceeds the vocabulary");
    }
    if (o.mtp_draft_tokens > 7) {
        throw std::invalid_argument(M + " verifies at most 7 MTP drafts per round: use --draft-tokens 1..7");
    }
    if (o.ngram_draft_tokens != 0 && o.mtp_draft_tokens == 0) {
        throw std::invalid_argument(M + ": n-gram copy drafts (--ngram-draft-tokens) need MTP drafts");
    }
    if (o.ngram_draft_tokens != 0 && (o.ngram_min_match < 4 || o.ngram_min_match > 64)) {
        throw std::invalid_argument(M + ": --ngram-min-match must be in [4,64]");
    }
    if (o.mtp_joint_acceptance && o.mtp_fixed_drafts) {
        throw std::invalid_argument(M + ": --mtp-joint-acceptance chooses how many drafts each round "
                                    "verifies and --mtp-fixed always verifies --draft-tokens: use one of them");
    }
    if (o.dflash2) {
        if (o.mtp_draft_tokens == 0 || o.max_concurrency != 1) {
            throw std::invalid_argument(M + ": the DFlash2 drafter (--spec dflash2) needs MTP drafts and one lane (--max-concurrency 1)");
        }
        DFlash2Drafter::check(o.dflash2->config(), c);
        if (!(o.dflash2_min_p >= 0.0F && o.dflash2_min_p <= 1.0F)) { throw std::invalid_argument(M + ": --draft-min-p must be in [0, 1]"); }
    }
    if (o.cpu_verify_misses && o.mtp_draft_tokens == 0) {
        throw std::invalid_argument(M + ": --cpu-verify-misses computes MTP verification rounds' misses "
                                    "on the CPU and needs --spec mtp: add --spec mtp or remove --cpu-verify-misses");
    }
    if (o.cpu_verify_workers < 1 || o.cpu_verify_workers > 64) {
        throw std::invalid_argument(M + ": --cpu-verify-workers must be in [1, 64]");
    }
    if (o.prefill_cpu_share_den < 1 || o.prefill_cpu_share_den > 32767 ||
        o.prefill_cpu_share_num > o.prefill_cpu_share_den) {
        throw std::invalid_argument(
            M + ": --prefill-cpu-share must be a fraction in [0, 1] (denominator 1..32767)");
    }
    if (o.prefill_cpu_max_columns < 1 ||
        o.prefill_cpu_max_columns > static_cast<std::uint32_t>(ops::offloaded_moe::kMaxCpuSplitColumns)) {
        throw std::invalid_argument(M + ": --prefill-cpu-max-columns must be 1.." +
                                    std::to_string(ops::offloaded_moe::kMaxCpuSplitColumns));
    }
    if (o.gdn_async_commit && o.mtp_draft_tokens == 0) {
        throw std::invalid_argument(M + ": --gdn-async-commit folds MTP verification commits on a side "
                                    "stream and needs --spec mtp: add --spec mtp or remove --gdn-async-commit");
    }
    // Refused here too, not only by the serve parser and Qwen4ExpInstance: a Program built without
    // them would otherwise throw at its first MoE call, possibly inside a graph capture.
    if (o.moe_gate_up_registers && !o.moe_precast_input) {
        throw std::invalid_argument(M + ": --moe-gate-up-registers reads the input that "
                                    "--moe-precast-input casts once per call: add --moe-precast-input or remove "
                                    "--moe-gate-up-registers");
    }
    if (o.hc_fused_read && !o.hc_int8) {
        throw std::invalid_argument(M + ": --hc-fused-read reads the int8 mixer copies that --hc-int8 "
                                    "makes: add --hc-int8 or remove --hc-fused-read");
    }
    (void)plan_hot_embedding(c.vocab_size, c.hidden_size, o.hot_embedding_rows,
                             o.hot_embedding_format); // refuses N above the vocabulary
    if (o.partial_ram_residency && o.kv_base_tokens != 0) {
        throw std::invalid_argument(M + ": --partial-ram-residency maps the whole KV at startup (it "
                                    "takes no expert frames): leave kv_base_tokens at 0");
    }
    refuse_absent_parts(o, c);
    Layout d;
    d.neural_drafts = static_cast<std::int32_t>(o.mtp_draft_tokens);
    d.drafts        = std::max(d.neural_drafts, static_cast<std::int32_t>(copy_drafts(o)));
    d.max_width    = 1 + d.drafts;
    d.chunk        = static_cast<std::int32_t>(std::min(o.prefill_chunk, o.max_context));
    // The wide route uses configured_wide_chunk() (16,384 on sm_70, 8,192 elsewhere) whatever --prefill-chunk
    // is; the IO and residency tables are sized for the wider of the two routes.
    d.wide_chunk   = std::min(configured_wide_chunk(), static_cast<std::int32_t>(o.max_context));
    d.columns      = std::max(d.chunk, d.wide_chunk);
    d.token_domain = static_cast<std::int32_t>(public_tokens);
    d.lanes        = o.max_concurrency;
    d.pages        = (o.max_context + kPagedKVPageSize - 1) / kPagedKVPageSize;
    // Every lane may hold a full context: the pool's address range covers them all. What is backed
    // at startup is the pool's base (32,768 tokens by default), whatever the lane count.
    d.pool_pages   = d.pages * d.lanes;
    const std::uint32_t base_tokens = o.kv_base_tokens != 0 ? o.kv_base_tokens : kKvBaseTokens;
    d.base_pages = std::min(d.pool_pages, std::max(1U, base_tokens / kPagedKVPageSize));
    // Partial RAM residency backs the whole pool at startup: a growth would take frames whose
    // experts may live only in VRAM.
    // A dense model does too: it has no frames for the pool to grow into.
    // Partial RAM residency backs the whole KV pool at startup unless NINFER_PARTIAL_ELASTIC_KV is on
    // enables elastic VMM KV growth (writing evicted VRAM-only experts back to the full-KV-sized RAM
    // slot pool on demand).
    if ((o.partial_ram_residency && !partial_elastic_kv_enabled()) || !c.moe) { d.base_pages = d.pool_pages; }
    // The drafter's KV is one more attention layer through the same block table.
    d.kv         = KvLayout::plan(c, o.kv_cache, d.pool_pages, c.attention_layers + (d.drafts > 0 ? 1U : 0U),
                                  static_cast<std::size_t>(d.pages) * d.lanes);
    // stage_rows_verify_inputs writes B * W columns of ids/positions/rope/ngram (B <= lanes, W <=
    // max_width) into the same io.ids/io.positions/io.rope/io.ngram regions IoLayout::plan sizes
    // from `columns` -- with --mtp-rows-verify the IO arena must be sized for at least that product,
    // not just the prefill/wide-chunk width, or a small --max-context/--prefill-chunk configuration
    // with two lanes drafting several tokens each overruns the pinned host buffer and the device
    // upload past it.
    const std::size_t io_columns =
        o.mtp_rows_verify
            ? std::max<std::size_t>(static_cast<std::size_t>(d.columns),
                                    static_cast<std::size_t>(d.max_width) * d.lanes)
            : static_cast<std::size_t>(d.columns);
    d.expert_route_columns = static_cast<std::int32_t>(io_columns);
    d.io = IoLayout::plan(io_columns, ngram_column_bytes(c),
                          static_cast<std::size_t>(d.max_width), static_cast<std::size_t>(d.drafts), o.vision,
                          d.lanes);
    d.gdn_conv      = std::size_t(c.gdn.conv_channels()) * (c.gdn.conv_kernel - 1) * 2;
    d.gdn_recurrent = std::size_t(c.gdn.key_head_dim) * c.gdn.value_head_dim * c.gdn.value_heads * 4;
    d.ple           = c.ple ? std::size_t(c.residual_width()) * c.ple->conv_span() * 2 : 0;
    d.tail          = std::size_t(c.qsa.index_head_dim) * (c.qsa.compress_ratio - 1) * 2;
    // One lane's state image: GDN, PLE (a model with a PLE layer) and QSA tail state, the PLE slot
    // word, then (with MTP) the drafter's tail. The device backing holds every lane's copy of each piece next to each other
    // (the slotted Ops index the pieces by slot).
    {
        std::size_t image = 0, at = 0;
        // A piece's copies are `bytes` apart (the slotted Ops take them as one contiguous tensor
        // with a slot axis); each piece starts on a 256-byte boundary in the backing and the image.
        const auto section = [&](std::size_t bytes) {
            at = align(at);
            d.sections.push_back({at, bytes, image});
            at += d.lanes * bytes;
            image += align(bytes);
        };
        for (std::uint32_t l = 0; l < c.gdn_layers; ++l) {
            section(d.gdn_conv);
            section(d.gdn_recurrent);
        }
        if (c.ple) { section(d.ple); }
        for (std::uint32_t l = 0; l < c.attention_layers; ++l) { section(d.tail); }
        image += align(sizeof(std::int32_t)); // the slot word: not part of a lane's image
        if (d.drafts > 0) { section(d.tail); }
        d.state       = align(image);
        d.slots_at    = align(at);
        d.state_total = d.slots_at + align(4ULL * d.lanes);
    }
    if (d.drafts > 0) { d.spec = SpecLayout::plan(c, d.drafts, d.tail, d.gdn_conv, d.lanes, o); }
    for (const std::uint64_t stride : strides) { d.frame_stride = std::max(d.frame_stride, stride); }
    // A routed model has one expert bank per layer; a dense model has none (no frames, no staging).
    if (c.moe && d.frame_stride == 0) { throw std::invalid_argument(M + ": no expert banks"); }
    if (!c.moe && !strides.empty()) {
        throw std::invalid_argument("Qwen4Exp: a dense model has no expert banks, but expert strides were given");
    }
    d.staging    = static_cast<std::size_t>(kStagingSlots) * d.frame_stride;
    d.mask_words = (static_cast<std::size_t>(public_tokens) + 31) / 32;
    // The forward at the widest call, sampling and the logits cast; the static arena covers prefill
    // chunks too (no wide arena lent from the frames).
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, o.device) != cudaSuccess || sms <= 0) {
        throw std::runtime_error(M + ": cannot read the device's multiprocessor count");
    }
    // A rows round decodes and samples one row per lane, so neither a --prefill-chunk below the lane
    // count nor a one-row sampling profile may size the workspace below that round. Under
    // --mtp-rows-verify, run_rows_verify_front() can execute with T = B * W columns, bounded only by
    // try_speculate_rows()'s kMaxForwardRows gate -- the workspace must be sized for that bound too,
    // or a small --prefill-chunk/--max-context configuration plans a narrower arena than a genuine
    // batched round needs and overruns it (codepulse, PR #451).
    const std::int32_t widest =
        std::max({d.chunk, static_cast<std::int32_t>(d.lanes),
                  o.mtp_rows_verify ? execution::kMaxForwardRows : 0});
    d.work = execution::Forward::workspace_bytes(c, widest, d.pages * kPagedKVPageSize,
                                                 DeviceExecutionView{nullptr, sms}, o.moe_precast_input) +
             ops::sampling_workspace_capacity_bytes(d.token_domain, 1, static_cast<std::int32_t>(d.lanes)) +
             plan_hc_fused_read_workspace(o, c, widest);
    if (d.drafts > 0) {
        // A drafter step (one column and the head's logits), and a prefill call's drafter cells: a
        // sub-chunk's residual rows beside the call's residual. Acceptance's workspace.
        const std::size_t step = execution::Forward::mtp_workspace_bytes(c, 1, d.pages * kPagedKVPageSize,
                                                                         DeviceExecutionView{nullptr, sms},
                                                                         o.moe_precast_input) +
                                 plan_hc_fused_read_workspace(o, c, 1);
        d.work = std::max(d.work, step) +
                 std::size_t(c.residual_width()) * execution::mtp_chunk_columns(d.chunk) * 2 * 3 +
                 ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(d.token_domain, 1, d.drafts, 1, 1);
    }
    d.sms       = sms;
    d.wide_work = execution::Forward::workspace_bytes(c, d.wide_chunk, d.pages * kPagedKVPageSize,
                                                      DeviceExecutionView{nullptr, sms}, o.moe_precast_input) +
                  (o.shared_expert_stream ? execution::Forward::shared_expert_workspace_bytes(c, d.wide_chunk) : 0) +
                  execution::Forward::tensor_core_workspace_bytes(c, d.wide_chunk);
    d.vmm = VmmArena::supported(o.device);

    auto& b     = d.bytes;
    b.kv_pages  = d.pool_pages;
    b.kv_max    = d.kv.bytes;
    b.kv        = d.vmm ? d.kv.mapped_bytes(d.base_pages) : d.kv.bytes;
    b.workspace = d.work;
    b.shared_expert_workspace = plan_shared_expert_workspace(o, c);
    b.mtp_constrained_masks   = plan_mtp_constrained_masks(o, public_tokens);
    b.mtp_draft_probs         = plan_mtp_draft_probs(o);
    b.hot_embedding           = plan_hot_embedding(c.vocab_size, c.hidden_size, o.hot_embedding_rows,
                                                 o.hot_embedding_format).hot;
    b.cpu_misses              = plan_cpu_misses(o).device;
    b.hc_int8_bytes           = plan_hc_int8(o, c);
    b.mtp_draft_head          = plan_mtp_draft_head(o);
    b.dflash2                 = o.dflash2 ? DFlash2Drafter::device_bytes(o.dflash2->config(), c, static_cast<std::int32_t>(public_tokens)) : 0;
    b.steering                = plan_steering(o, c);
    b.lora                    = plan_lora(o, c, std::max(widest, d.wide_chunk));
    b.ngram_flag_wait         = plan_ngram_flag_wait(o).device;
    // --partial-ram-residency lends no expert frames, so images encode in a buffer of their own.
    b.vision_arena            = plan_vision_arena(o);
    b.staging   = d.staging;
    b.state     = d.state_total;
    // Only a Host tier uses the staging. An NVMe tier copies synchronously, so a configuration that
    // plans one reserves none (a Host tier it falls back to at startup then copies synchronously too).
    b.endpoint_staging = 0;
    if (o.context_cache_bytes != 0) {
        const CheckpointGeometry geometry = checkpoint_geometry(d, c);
        if (!geometry.holds_two_checkpoints(o.context_nvme_bytes)) {
            b.endpoint_staging = endpoint_staging_buffers(d.lanes) * static_cast<std::uint64_t>(align(geometry.image_bytes));
        }
    }
    // Logits of the widest round (FP32 and BF16; at least one column per lane), then the sampling
    // words (a config, the counts and a mask per lane).
    const std::uint64_t logit_columns = logit_columns_for(d.max_width, d.lanes, o.mtp_rows_verify);
    b.io        = d.io.bytes + (sizeof(float) + 2ULL) * c.vocab_size * logit_columns + 2ULL * c.vocab_size * d.lanes +
                  256 * 4 +
                  (sizeof(ops::SamplingConfig) + 4ULL * public_tokens + 4ULL * d.mask_words + 256) * d.lanes + 4096 +
                  logprobs_bytes(logit_columns);
    b.residency            = ExpertResidency::table_bytes(c, d.expert_route_columns, o.partial_ram_residency);
    b.speculation          = d.drafts > 0 ? d.spec.bytes : 0;
    b.expert_record_stride = d.frame_stride;
    b.max_frames           = ExpertResidency::max_frames(c);
    // Each lane's decode forward in two parts (and with MTP its verification forwards in two parts
    // per width, a draft graph per step count, a drafter catch-up per committed count and the
    // pending cell's), plus the plain rows round's two parts for each list of lanes it keeps
    // (rows_graph_pairs). --ngram-flag-wait's one graph per round replaces a round's two parts (they
    // then run only eagerly), so the bound holds. DFlash2 can also keep one proposal graph.
    b.graph_bound = d.lanes * (2 * graph_bound(1, 1, 0) +
                               (d.drafts > 0 ? static_cast<std::uint32_t>(2 * d.drafts + d.drafts + d.max_width + 1) : 0U)) +
                    2 * rows_graph_pairs(d.lanes) + (d.lanes > 1 && d.drafts > 0 ? d.lanes : 0U);
    if (o.use_cuda_graph && o.dflash2) { ++b.graph_bound; }
    return d;
}

// The context cache's slab layout (models::qwen4_exp::CheckpointGeometry) from the plan: a record
// is every attention layer's five KV planes of one page; the image is the lane's state, its MTP
// residual (with drafts) and its logits.
CheckpointGeometry checkpoint_geometry(const Layout& plan, const TextConfig& c) {
    CheckpointGeometry g;
    std::size_t at = 0;
    for (const auto& planes : plan.kv.layers) {
        std::array<std::size_t, 5> offsets{};
        for (std::size_t p = 0; p < 5; ++p) {
            offsets[p] = at;
            at         = align(at + planes[p].page_bytes);
            g.page_kv_bytes += planes[p].page_bytes;
        }
        g.record_planes.push_back(offsets);
    }
    g.record       = align(at, 4096);
    g.image_saved  = align(plan.state);
    g.image_logits = g.image_saved + (plan.drafts > 0 ? align(2ULL * c.residual_width()) : 0);
    g.image_bytes  = g.image_logits + 2ULL * c.vocab_size;
    g.image_slabs  = static_cast<std::uint32_t>((g.image_bytes + g.record - 1) / g.record);
    return g;
}

} // namespace

class ProgramImpl {
public:
    enum class Phase : std::uint8_t { Free, Binding, Prefill, Decode, Pending, Finishable };

    struct Lane {
        Phase phase         = Phase::Free;
        std::uint64_t epoch = 0;
        std::shared_ptr<const BasePlanImpl> base;
        runtime::BeginSummary begin;
        std::vector<TokenId> history; // prompt, then committed output
        std::uint32_t prompt_tokens = 0;
        std::uint32_t state_tokens  = 0; // positions already in the model state
        // The cold n-gram ramp (cold_ramp_first_width): where the next wide call starts if it continues this
        // prompt's calls, and that call's width cap (0: none).
        std::int32_t ramp_begin = -1, ramp_next = 0;
        std::uint32_t extent        = 0; // positions the lane's pages hold now
        std::uint32_t max_extent    = 0; // positions the request may ever hold (extent grows to it: grow_extent)
        ops::SamplingConfig sampling;
        bool permit = false;
        std::uint64_t prefill_ns = 0, decode_ns = 0;
        Clock::time_point admitted;
        double first_token_seconds = 0;
        ExpertResidency::Stats cache_at_admission;
        ExpertResidency::Stats cache_at_decode; // at the first token's commit: the decode phase's base
        NgramVolume::Counters ngram_at_decode;
        NgramVolume::Counters ngram_at_admission;
        // MTP (Infernix's Lane fields): drafter cells [0, mtp_cells) are written; the pending cell
        // is state_tokens - 1 (its residual is the saved one). mtp_accept is the running estimate
        // of each draft position's acceptance given the earlier ones were accepted.
        std::uint32_t mtp_cells = 0;
        bool mtp_live           = false;
        std::array<double, 16> mtp_accept{};
        std::uint64_t mtp_policy_rounds = 0;
        // Per draft position: rounds that drafted it, and rounds that accepted it.
        std::array<std::uint64_t, 16> mtp_offered{}, mtp_taken{};
        std::uint64_t dflash2_rounds = 0; // verification rounds whose drafts were DFlash2's (--spec dflash2)
        std::int32_t dflash2_backoff = 0, dflash2_rest = 0; // rounds DFlash2 rests after one that kept no draft
        // Online throughput-adaptive arbiter between DFlash2 and native MTP7 (--spec dflash2):
        // compares measured end-to-end tokens/sec (including drafting) per request, so code stays on
        // DFlash2 (~220+ tok/s) while math/prose automatically use full MTP7 (~190 / ~114 tok/s).
        bool last_neural_was_dflash2        = false;
        std::uint32_t df2_obs_rounds        = 0;
        std::uint32_t mtp_obs_rounds        = 0;
        double df2_ema_tps                  = 0.0;
        double mtp_ema_tps                  = 0.0;
        double df2_ema_tokens               = 0.0;
        std::int32_t arbiter_probe_left     = 0; // >0: force MTP probe; <0: force DFlash2 probe
        std::uint32_t arbiter_since_probe   = 0;
        std::uint32_t arbiter_probe_period  = 24;
        // --ngram-draft-tokens: the lane's copy index (built at its first proposal, from the history's prompt, then
        // caught up with each committed token) and how long a match its next copy needs.
        std::optional<qwen3_5::detail::NgramRequestIndex> ngram;
        qwen3_5::detail::NgramCopyBackoff ngram_backoff;
        // --mtp-joint-acceptance: the request's threshold, and the probabilities of the drafts the
        // pending verification offers (joint_offered of them; observed at its commit).
        JointAcceptanceThreshold joint_threshold;
        std::array<float, 16> joint_probs{};
        std::int32_t joint_offered = 0;
        SpeculativeStats speculative;
        // Image input: the lane's RoPE positions; the handoff of its encoded images (lent frames,
        // given back once the prompt's last call ran; with --partial-ram-residency the start of the
        // vision arena, held as long) and the encode's measurements.
        LaneRope rope;
        ExpertResidency::FrameLease vision_lease;
        bool vision_in_arena = false;
        Tensor vision_handoff;
        bool vision_encoded         = false;
        double vision_seconds       = 0;
        std::size_t vision_uploaded = 0;
        // The images this lane encodes (the prompt's items that end after `reused`: earlier ones are
        // in the restored KV), their image tokens in prompt order and the encode's plan.
        std::vector<std::size_t> vision_items;
        std::vector<std::uint32_t> visual;
        execution::VisionPassPlan vision_plan;
        // Prefix reuse. The binding's source checkpoint (pinned until its restore has landed),
        // whether the binding consumes it, and the private points it carries (pinned meanwhile).
        std::optional<CheckpointHandle> source;
        bool consume_source = false, take_private = false;
        std::vector<CheckpointHandle> carried, retired;
        std::uint32_t reused = 0;
        // Resident resume: the lane already holds the source's state (its endpoint was captured from
        // this lane and nothing has written the lane or its pages since), so the restore copies nothing.
        bool resident = false;
        // The Host pages equal to the device's leading full KV pages: one reference each, so a
        // capture copies only what follows them.
        std::vector<std::uint32_t> mirror;
        // The capture groups in (reused, prompt], the next one and whether it is offered; slabs
        // reserved for it (for the prompt's last group also the endpoint's) at reserved_frontier;
        // the deepest frontier this request captured; the reserved prefill unit's last position.
        std::vector<BasePlanImpl::CaptureGroup> captures;
        std::size_t next_capture = 0;
        bool capture_pending     = false;
        std::vector<std::uint32_t> reserved;
        std::uint32_t reserved_frontier = 0;
        std::vector<std::uint32_t> endpoint; // slabs set aside for the endpoint at finish()
        // The conversation's superseded points endpoint_room_victims offered for the endpoint (how
        // many, and the Host bytes they free), for capture_endpoint's log line.
        std::uint32_t endpoint_room_points = 0;
        std::size_t endpoint_room_bytes    = 0;
        std::uint32_t captured          = 0;
        std::uint32_t permit_frontier   = 0;
        // The KV pool pages of the lane's extent, in logical order (its block table's column).
        std::vector<std::uint32_t> pages;
    };

    ProgramImpl(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
        : parameters_(parameters), device_(device), c_(parameters.model.config()), options_(std::move(options)),
          plan_(plan_layout(options_, c_, parameters.model.resources().public_token_count, strides(parameters))) {
        exempt_process_from_power_throttling();
        // Relaxed drafting's tokenizer facts, refused here when the tokenizer cannot give them.
        if (options_.relaxed_drafting) {
            relaxed_tokens_ = qwen3_5::frontend::relaxed_drafting_tokens(*parameters.model.resources().tokenizer);
        }
        if (c_.ple) {
            // The PLE layer's n-gram volume (a model without a PLE layer reads none).
            volume_.emplace(options_.ngram_volume, c_.ple->table);
            hash_.emplace(c_.ple->ngram, 0);
            // A read after ngram_keepalive_ms of idleness within a minute of a request keeps the
            // volume's drive awake (a zero period leaves the keep-alive off).
            volume_->set_keepalive(std::chrono::milliseconds(options_.ngram_keepalive_ms),
                                   std::chrono::milliseconds(kNgramKeepaliveWindowMs));
            // --ngram-ram-mib: a prefix of the volume's blocks loads into RAM in the background.
            volume_->hold_in_ram(options_.ngram_ram_bytes);
        }
        vocab_ = dim(c_.vocab_size);

        // Every fixed allocation is checked against the plan and against device free memory (an
        // allocation the driver placed in system memory fails startup).
        vram_ = open_vram_budget_source(device_.device);
        SpillGuard guard(*vram_);
        guard.begin();
        std::uint64_t allocated = 0;

        state_backing_ = DeviceBuffer(plan_.bytes.state);
        allocated += plan_.bytes.state;
        {
            // The PLE slot of each lane: its own index, for the slotted Ops.
            std::vector<std::int32_t> slots(plan_.lanes);
            for (std::uint32_t s = 0; s < plan_.lanes; ++s) { slots[s] = static_cast<std::int32_t>(s); }
            CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(state_backing_.p) + plan_.slots_at, slots.data(),
                                  slots.size() * 4, cudaMemcpyHostToDevice));
        }
        if (plan_.vmm) {
            kv_vmm_ = std::make_unique<VmmRange>(device_.device, plan_.kv.bytes, kKvChunkBytes);
            kv_base_ = static_cast<std::byte*>(kv_vmm_->base());
            if (!map_kv(plan_.base_pages)) { throw std::runtime_error(model_label(c_) + ": the KV pool's base does not fit"); }
            allocated += kv_vmm_->mapped_bytes();
        } else {
            kv_backing_ = DeviceBuffer(plan_.kv.bytes);
            kv_backing_.fill(0);
            kv_base_ = static_cast<std::byte*>(kv_backing_.p);
            allocated += plan_.kv.bytes;
        }
        backed_pages_ = plan_.vmm ? plan_.base_pages : plan_.pool_pages;
        page_used_.assign(plan_.pool_pages, 0);
        drain_holds_.assign(plan_.pool_pages, 0);

        io_device_ = DeviceBuffer(plan_.bytes.io);
        allocated += plan_.bytes.io;
        io_host_ = PinnedHostBuffer(plan_.io.bytes);
        host_token_ = PinnedHostBuffer(64);
        // A grammar mask per lane, or with --mtp-constrained one per verified position when more.
        mask_host_  = PinnedHostBuffer(std::max<std::uint64_t>(4ULL * plan_.mask_words * plan_.lanes,
                                                               plan_.bytes.mtp_constrained_masks) +
                                       64);
        config_host_ = PinnedHostBuffer(sizeof(ops::SamplingConfig) * plan_.lanes + 64);
        auto* io = static_cast<std::byte*>(io_device_.p);
        std::size_t at = align(plan_.io.bytes);
        // One column's logits; a verification round reads the widest round's columns (and a round
        // over the lanes one per lane, or with --mtp-rows-verify every lane's own widest round at
        // once) from here on.
        const std::size_t logit_columns =
            logit_columns_for(plan_.max_width, plan_.lanes, options_.mtp_rows_verify);
        logits_capacity_columns_ = logit_columns;
        logits32_ = Tensor(io + at, DType::FP32, {vocab_, 1});
        at = align(at + sizeof(float) * c_.vocab_size * logit_columns);
        logits16_ = Tensor(io + at, DType::BF16, {vocab_, 1});
        at = align(at + 2ULL * c_.vocab_size * logit_columns);
        lane_logits_ = Tensor(io + at, DType::BF16, {vocab_, static_cast<std::int32_t>(plan_.lanes)});
        at = align(at + 2ULL * c_.vocab_size * plan_.lanes);
        sampled_ = Tensor(io + at, DType::I32, {1});
        at = align(at + 4ULL * plan_.lanes);
        sample_position_ = Tensor(io + at, DType::I32, {1});
        at = align(at + 4ULL * plan_.lanes);
        // A SamplingConfig per row of a round, the committed-token counts and the grammar mask of
        // each lane.
        configs_ = reinterpret_cast<ops::SamplingConfig*>(io + at);
        at = align(at + sizeof(ops::SamplingConfig) * plan_.lanes);
        token_counts_ = Tensor(io + at, DType::I32, {plan_.token_domain, static_cast<std::int32_t>(plan_.lanes)});
        at = align(at + 4ULL * plan_.token_domain * plan_.lanes);
        masks_ = reinterpret_cast<std::uint32_t*>(io + at);
        at = align(at + 4ULL * plan_.mask_words * plan_.lanes);
        // Token log-probabilities (ops::top_logprobs) of every logits column, for the requests that ask.
        logprobs_chosen_ = reinterpret_cast<float*>(io + at);
        at = align(at + sizeof(float) * logit_columns);
        logprobs_ids_ = reinterpret_cast<TokenId*>(io + at);
        at = align(at + sizeof(TokenId) * ops::kTopLogprobsMaxK * logit_columns);
        logprobs_values_ = reinterpret_cast<float*>(io + at);
        at = align(at + sizeof(float) * ops::kTopLogprobsMaxK * logit_columns);
        if (at > io_device_.bytes) { throw std::logic_error("Qwen3.8-Flash-Next: io layout exceeds its plan"); }
        if (plan_.bytes.mtp_constrained_masks != 0) {
            verify_masks_ = DeviceBuffer(plan_.bytes.mtp_constrained_masks);
            allocated += plan_.bytes.mtp_constrained_masks;
        }
        if (plan_.bytes.mtp_draft_probs != 0) {
            draft_probs_ = DeviceBuffer(plan_.bytes.mtp_draft_probs);
            allocated += plan_.bytes.mtp_draft_probs;
            draft_probs_host_ = PinnedHostBuffer(plan_.bytes.mtp_draft_probs);
        }
        if (plan_.bytes.hot_embedding != 0) {
            // --hot-embedding-rows: the token embedding is in the mapped pinned block (the forward reads
            // its rows through the device pointer); its first rows get a device copy.
            const Weight& table = parameters_.token_embedding;
            void* mapped        = nullptr;
            if (cudaHostGetDevicePointer(&mapped, const_cast<void*>(table.qdata), 0) != cudaSuccess ||
                mapped == nullptr) {
                (void)cudaGetLastError();
                throw std::runtime_error("--hot-embedding-rows: the token embedding is not in mapped pinned memory "
                                         "(load the model with its embedding in the pinned block)");
            }
            cold_embedding_ = mapped;
            hot_embedding_  = DeviceBuffer(plan_.bytes.hot_embedding);
            allocated += plan_.bytes.hot_embedding;
            CUDA_CHECK(cudaMemcpy(hot_embedding_.p, table.qdata, plan_.bytes.hot_embedding, cudaMemcpyHostToDevice));
        }
        if (plan_.bytes.mtp_draft_head != 0) {
            build_draft_head();
            allocated += plan_.bytes.mtp_draft_head;
        }

        // The shared expert's side-stream carve (when on) comes out of the same arena.
        work_ = std::make_unique<WorkspaceArena>(plan_.work + plan_.bytes.shared_expert_workspace);
        allocated += plan_.work + plan_.bytes.shared_expert_workspace;
        staging_ = DeviceBuffer(plan_.staging);
        allocated += plan_.staging;
        if (plan_.drafts > 0) {
            spec_backing_ = DeviceBuffer(plan_.spec.bytes);
            spec_backing_.fill(0);
            allocated += plan_.spec.bytes;
            spec_host_ = PinnedHostBuffer(4 * plan_.spec.w_count + 64);
            // --gdn-async-commit: a stream and two events, no device memory.
            if (options_.gdn_async_commit) { fold_stream_ = std::make_unique<GdnFoldStream>(); }
        }

        if (plan_.bytes.cpu_misses != 0 && !options_.partial_ram_residency) { start_cpu_misses(); }
        allocated += plan_.bytes.cpu_misses;
        if (plan_.bytes.ngram_flag_wait != 0) { start_ngram_flag(); }
        allocated += plan_.bytes.ngram_flag_wait;
        if (plan_.bytes.hc_int8_bytes != 0 && options_.hc_int8_auto && options_.expert_cache && c_.moe) {
            // The default int8 mixers (ProgramOptions::hc_int8_auto) are made only when the expert cache still
            // holds at least 95% of the experts beside them: the frames they cost are then the coldest experts'.
            // RTX 3090: UD-IQ4_XS with DFlash2 keeps 9,974 of 10,239 frames and gains 5%; UD-Q4_K_XL, at about
            // 73%, loses 165 frames to them and gains nothing measurable.
            VramDemand demand;
            demand.headroom    = options_.vram_headroom;
            demand.elastic     = options_.vram_monitor && !options_.partial_ram_residency;
            demand.graphs      = plan_.bytes.graph_bound;
            demand.fixed       = plan_.bytes.fixed_bytes() - allocated; // the int8 copies among them
            demand.frame_bytes = plan_.frame_stride;
            demand.max_frames  = plan_.bytes.max_frames;
            if (options_.expert_cache_bytes) {
                // --expert-cache-mib caps the cache the same way the allocation below does, so a cap under 95%
                // leaves the copies off.
                demand.max_frames = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(*options_.expert_cache_bytes / plan_.frame_stride, demand.max_frames));
            }
            const VramSizing room = size_expert_frames(vram_->query(), demand);
            if (static_cast<std::uint64_t>(room.frames) * 100 < static_cast<std::uint64_t>(plan_.bytes.max_frames) * 95) {
                diagnostic("int8 hyper-connection mixers off: with them the expert cache would hold " +
                           std::to_string(room.frames) + " of " + std::to_string(plan_.bytes.max_frames) +
                           " frames, under 95% (--hc-int8 makes them anyway)");
                plan_.bytes.hc_int8_bytes = 0;
                options_.hc_int8          = false;
                options_.hc_fused_read    = false;
            }
        }
        if (plan_.bytes.hc_int8_bytes != 0) {
            // --hc-int8: the int8 copies of every mixer the forward runs, made from the BF16 weights
            // (which stay loaded); the forward's mixers read them.
            hc_int8_ = std::make_unique<execution::HcInt8Copies>(
                execution::HcInt8Copies::mixers(parameters_.layers, parameters_.final_mixer,
                                                parameters_.mtp ? &*parameters_.mtp : nullptr),
                plan_.bytes.hc_int8_bytes, device_.stream);
        }
        allocated += plan_.bytes.hc_int8_bytes;
        if (plan_.bytes.steering != 0) { build_steering_table(); }
        allocated += plan_.bytes.steering;
        if (plan_.bytes.endpoint_staging != 0) {
            endpoint_staging_ = DeviceBuffer(plan_.bytes.endpoint_staging);
            allocated += plan_.bytes.endpoint_staging;
        }
        if (plan_.bytes.lora != 0) { build_lora_table(); }
        allocated += plan_.bytes.lora;
        if (plan_.bytes.vision_arena != 0) {
            vision_arena_ = DeviceBuffer(plan_.bytes.vision_arena);
            allocated += plan_.bytes.vision_arena;
        }

        if (c_.moe) {
            // A dense model has no routed experts: no residency, frames, expert cache or stream.
            std::vector<const std::uint8_t*> banks;
            std::vector<std::uint64_t> bank_strides;
            for (const auto& bank : parameters_.model.expert_banks()) {
                banks.push_back(bank.host_records);
                bank_strides.push_back(bank.record_stride);
            }
            residency_ = std::make_unique<ExpertResidency>(c_, std::move(banks), std::move(bank_strides),
                                                           plan_.expert_route_columns, device_.device, partial_setup());
        }
        allocated += plan_.bytes.residency;
        // Partial RAM residency: the CPU miss service reads the residency's host slot tables.
        if (options_.partial_ram_residency && plan_.bytes.cpu_misses != 0) { start_cpu_misses(); }
        // --spec dflash2: the drafter is built after the forward (it writes taps through it), so its VRAM is held
        // here, before the expert cache takes what is left, and handed back just before the drafter allocates it.
        if (plan_.bytes.dflash2 != 0) {
            dflash2_reserve_ = DeviceBuffer(plan_.bytes.dflash2);
            allocated += plan_.bytes.dflash2;
        }
        if (allocated != plan_.bytes.fixed_bytes()) {
            throw std::logic_error("Qwen3.8-Flash-Next: the Program's device allocations differ from its plan");
        }
        if (const std::uint64_t spilled = guard.end(allocated); spilled != 0) {
            throw std::runtime_error(std::to_string(spilled >> 20) +
                                     " MiB of NInfer's VRAM allocations were placed in shared system memory by the "
                                     "driver's sysmem fallback: free VRAM, or lower --max-context or --prefill-chunk");
        }
        measure_link();

        // The VRAM expert cache takes what the fixed allocations, the reserve for graph executables
        // and the display headroom leave.
        if (options_.expert_cache && residency_) {
            VramDemand demand;
            demand.headroom    = options_.vram_headroom;
            // Partial RAM residency keeps the pool's startup size: a shrink would evict experts held
            // only in VRAM without a round to write them back in.
            demand.elastic     = residency_->elastic() && options_.vram_monitor && !options_.partial_ram_residency;
            demand.graphs      = plan_.bytes.graph_bound;
            demand.frame_bytes = plan_.frame_stride;
            demand.max_frames  = residency_->frame_limit();
            if (options_.expert_cache_bytes) {
                // Bounded before the narrowing so a huge byte budget cannot truncate to a small count.
                demand.max_frames = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(*options_.expert_cache_bytes / plan_.frame_stride, demand.max_frames));
            }
            // The KV above the base comes out of the frames: keep room for the request's whole extent.
            const std::uint64_t kv_growth = plan_.vmm ? plan_.kv.mapped_bytes(plan_.pool_pages) - kv_vmm_->mapped_bytes() : 0;
            sizing_ = size_expert_frames(vram_->query(), demand);
            demand_ = demand;
            const auto grown = residency_->resize(sizing_.frames, device_.stream, *vram_);
            if (grown.spilled != 0 || grown.refused) {
                char reading[200] = "";
                if (grown.spilled != 0) {
                    std::snprintf(reading, sizeof(reading),
                                  " (%llu MiB of a chunk missing from free memory; then free %llu MiB, OS budget %llu, "
                                  "used %llu)",
                                  static_cast<unsigned long long>(grown.spilled >> 20),
                                  static_cast<unsigned long long>(grown.at_spill.device_free >> 20),
                                  static_cast<unsigned long long>(grown.at_spill.local_budget >> 20),
                                  static_cast<unsigned long long>(grown.at_spill.local_usage >> 20));
                }
                diagnostic(std::string("the GPU ") + (grown.spilled ? "placed part of the expert cache in system memory"
                                                                   : "refused expert-cache memory") +
                           reading + "; it starts with " + std::to_string(grown.frames) + " of " +
                           std::to_string(sizing_.frames) + " frames");
            }
            sizing_.frames = grown.frames;
            if (kv_growth > static_cast<std::uint64_t>(sizing_.frames) * plan_.frame_stride) {
                throw std::runtime_error(model_label(c_) + ": the KV of --max-context " + std::to_string(options_.max_context) +
                                         " does not fit beside the expert cache: lower --max-context or free VRAM");
            }
            frames_now_ = residency_->frames();
            pool_now_   = residency_->pool_bytes();
            startup_frames_ = frames_now_;
            if (demand.elastic && !options_.expert_cache_bytes) {
                control_.emplace(demand, ExpertResidency::kChunkBytes, vram_->query().local_usage, pool_now_,
                                 options_.vram_grow_delay_seconds);
                monitor_ = std::make_unique<VramMonitor>(device_.device, *vram_, [](const VramSnapshot&) {});
                vram_epoch_ = Clock::now();
            }
        }

        // The forward over the lanes' state, KV and the expert sources: one slot per lane; the
        // single-sequence calls act on the lane select_lane() chose.
        const std::int32_t slots = dim(plan_.lanes);
        execution::ForwardRowsState state;
        auto* backing = static_cast<std::byte*>(state_backing_.p);
        const std::int32_t di = dim(c_.qsa.index_head_dim), r = dim(c_.qsa.compress_ratio);
        {
            std::size_t next = 0;
            const auto piece = [&]() { return backing + plan_.sections.at(next++).at; };
            for (std::uint32_t l = 0; l < c_.gdn_layers; ++l) {
                state.gdn_conv.emplace_back(piece(), DType::BF16,
                                            std::initializer_list<std::int32_t>{dim(c_.gdn.conv_channels()),
                                                                                dim(c_.gdn.conv_kernel - 1), slots});
                state.gdn_recurrent.emplace_back(
                    piece(), DType::FP32,
                    std::initializer_list<std::int32_t>{dim(c_.gdn.key_head_dim), dim(c_.gdn.value_head_dim),
                                                        dim(c_.gdn.value_heads), slots});
            }
            if (c_.ple) {
                state.ple_conv =
                    Tensor(piece(), DType::BF16, {dim(c_.residual_width()), dim(c_.ple->conv_span()), slots});
            }
            for (std::uint32_t l = 0; l < c_.attention_layers; ++l) {
                state.qsa_tails.emplace_back(piece(), DType::BF16, std::initializer_list<std::int32_t>{di, r - 1, slots});
            }
            state.slot_ids = Tensor(backing + plan_.slots_at, DType::I32, {slots});
            if (plan_.drafts > 0) {
                mtp_tails_ = Tensor(piece(), DType::BF16, {di, r - 1, slots});
                if (parameters_.mtp == std::nullopt) {
                    throw std::invalid_argument("Qwen3.8-Flash-Next: MTP speculation needs the model's drafter loaded");
                }
            }
        }
        state_ = state;
        {
            // Layer l's tail of lane s: its section's base plus s tails; the sections of consecutive
            // layers sit one section apart.
            const std::size_t first_tail = 2ULL * c_.gdn_layers + (c_.ple ? 1 : 0);
            tail_layer_stride_ = c_.attention_layers > 1
                                     ? plan_.sections.at(first_tail + 1).at - plan_.sections.at(first_tail).at
                                     : plan_.tail;
        }

        const std::int32_t P = dim(plan_.pool_pages), D = dim(c_.attention.head_dim), Hkv = dim(c_.attention.kv_heads);
        execution::ForwardRowsKV kv;
        // Lane s's block table is column s: its logical pages' pool pages, written at its binding.
        kv.block_tables     = Tensor(kv_base_ + plan_.kv.table, DType::I32, {dim(plan_.pages), slots});
        kv.max_visible_keys = plan_.pages * kPagedKVPageSize;
        const PagedKVStorageLayout& stored = plan_.kv.stored;
        const auto plane = [&](std::size_t offset, DType dtype, std::int32_t extent) {
            return Tensor(kv_base_ + offset, dtype, {extent, kPagedKVPageSize, Hkv, P});
        };
        std::optional<execution::ForwardRowsMtp> drafter;
        for (const auto& planes : plan_.kv.layers) {
            PagedKVLayerView view;
            view.k_pages       = plane(planes[0].offset, stored.key.data_dtype, stored.key.data_leading_extent);
            view.v_pages       = plane(planes[1].offset, stored.value.data_dtype, stored.value.data_leading_extent);
            view.k_scale_pages = plane(planes[2].offset, stored.key.scale_dtype, stored.key.scale_leading_extent);
            view.v_scale_pages = plane(planes[3].offset, stored.value.scale_dtype, stored.value.scale_leading_extent);
            view.head_dim      = D;
            view.num_kv_heads  = Hkv;
            view.storage       = stored.storage;
            const Tensor pooled(kv_base_ + planes[4].offset, DType::BF16, {di / r, kPagedKVPageSize, 1, P});
            if (kv.layers.size() < c_.attention_layers) {
                kv.layers.push_back(view);
                kv.pooled.push_back(pooled);
                continue;
            }
            // The drafter's layer, after the text model's.
            const auto& s = plan_.spec;
            auto* spec    = static_cast<std::byte*>(spec_backing_.p);
            drafter.emplace(execution::ForwardRowsMtp{
                .kv     = view,
                .pooled = pooled,
                .tails  = mtp_tails_,
                .ones   = Tensor(spec + s.ones, DType::FP32, {dim(c_.hc.streams), execution::kMtpWideChunkColumns})});
        }
        if (plan_.drafts > 0) { bind_speculation(); }
        execution::ForwardExperts experts;
        if (residency_) {
        experts.frame_base    = residency_->frame_base();
        experts.frame_stride  = residency_->frame_stride();
        experts.route_log     = residency_->route_log();
        experts.route_stride  = residency_->route_stride();
        experts.staging_base  = static_cast<std::uint8_t*>(staging_.p);
        const bool full_cache_startup = residency_->frames() >= ExpertResidency::max_frames(c_);
        const bool force_stage = [] {
            const char* v = std::getenv("NINFER_FULL_CACHE_STAGE");
            // Unset: bypassed on Volta (volta-revival port); other cards keep it, as before the port.
            if (v == nullptr || *v == '\0') { return !kVoltaDefault; }
            return std::strcmp(v, "1") == 0;
        }();
        const bool can_skip_stage =
            full_cache_startup && !force_stage &&
            (c_.hidden_size == ops::offloaded_moe::kQwen4A3bShape.hidden || !residency_->partial());
        experts.staging_slots = can_skip_stage ? 0 : kStagingSlots;
        if (can_skip_stage) {
            diagnostic("expert staging: bypassed on full VRAM expert cache (zero-copy direct frame lookup; set NINFER_FULL_CACHE_STAGE=1 to force)");
        }
        experts.zero_copy_misses = kZeroCopyMisses;
        for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) { experts.frames.push_back(residency_->table(l)); }
        if (residency_->partial()) {
            for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
                experts.host_slots.push_back(residency_->host_slot_table(l));
            }
        }
        if (cpu_misses_) {
            // --cpu-verify-misses: verification calls hand misses to the service; --prefill-cpu-share:
            // prefill and forced-token calls hand it their share. A timed-out wait reports to the
            // error word, which every verification round and prefill call checks. Both channels use
            // the service's one buffer (layer calls run in stream order, each wait before the next
            // call's plan), each narrowed to its own jobs, columns and rule.
            const CpuMissPlan p  = plan_cpu_misses(options_);
            const bool slow_link = link_ > 0.0 && link_ < kSlowLinkShare * kReferenceLinkBytesPerSecond;
            if (slow_link && p.verify_jobs > 0) {
                char line[160];
                std::snprintf(line, sizeof(line),
                              "verification misses: up to %d per layer call on the CPU, none kept for the %.1f GB/s link",
                              p.verify_jobs_slow_link, link_ / 1e9);
                diagnostic(line);
            }
            experts.error        = cpu_error_device_;
            prefill_cpu_columns_ = p.prefill_columns;
            const bool force_cpu_verify = [] {
                const char* v = std::getenv("NINFER_FULL_CACHE_CPU_VERIFY");
                // Unset: dropped on Volta (volta-revival port); other cards keep the channel, as before the port.
                if (v == nullptr || *v == '\0') { return !kVoltaDefault; }
                return std::strcmp(v, "1") == 0;
            }();
            const bool enable_cpu_verify = p.verify_jobs > 0 && (!full_cache_startup || force_cpu_verify);
            if (full_cache_startup && p.verify_jobs > 0 && !force_cpu_verify) {
                diagnostic("verification misses: bypassed on full VRAM expert cache (avoids dead cpu_plan/cpu_wait launches; set NINFER_FULL_CACHE_CPU_VERIFY=1 to force)");
            }
            for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
                ops::MoeCpuChannel channel = cpu_misses_->channel(static_cast<int>(l));
                if (enable_cpu_verify) {
                    ops::MoeCpuChannel verify = channel;
                    verify.max_jobs           = slow_link ? p.verify_jobs_slow_link : p.verify_jobs;
                    verify.max_columns        = p.verify_columns;
                    verify.pcie_divisor       = slow_link ? kSlowLinkPcieDivisor : p.pcie_divisor;
                    experts.cpu.push_back(verify);
                }
                if (p.prefill_jobs > 0) {
                    ops::MoeCpuChannel prefill = channel;
                    prefill.max_jobs           = p.prefill_jobs;
                    prefill.max_columns        = p.prefill_columns;
                    prefill.share_num          = static_cast<std::int16_t>(p.share_num);
                    prefill.share_den          = static_cast<std::int16_t>(p.share_den);
                    prefill.max_job_columns    = static_cast<std::int32_t>(options_.prefill_cpu_max_columns);
                    experts.prefill_cpu.push_back(prefill);
                }
            }
        }
        // Full RAM residency streams through lent frames; partial RAM residency streams either
        // through lent frames (NINFER_PARTIAL_WIDE_LEND) or a dedicated tail ring
        // (NINFER_PARTIAL_STREAM_RING_FRAMES > 0).
        if (residency_->frames() > 0 && plan_.wide_work > 0 &&
            (!residency_->partial() || partial_wide_lend_enabled())) {
            std::vector<execution::ExpertStream::Bank> stream_banks;
            const auto& model_banks = parameters_.model.expert_banks();
            if (residency_->partial()) {
                for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
                    stream_banks.push_back({nullptr, model_banks[l].record_stride, residency_->cpu_slot_table(l)});
                }
            } else {
                for (const auto& bank : model_banks) {
                    stream_banks.push_back({bank.host_records, bank.record_stride});
                }
            }
            stream_ = std::make_unique<execution::ExpertStream>(c_.num_hidden_layers, c_.moe->experts, std::move(stream_banks),
                                                                const_cast<std::uint8_t*>(residency_->frame_base()),
                                                                residency_->frame_stride());
            experts.stream = stream_.get();
            if (residency_->partial()) {
                diagnostic("partial RAM residency: dynamic wide-prefill frame lending + async DMA stream active (wide_chunk " +
                           std::to_string(plan_.wide_chunk) + ")");
            }
        } else if (residency_->frames() > 0 && residency_->partial() && residency_->stream_ring_frames() >= 2) {
            std::vector<execution::ExpertStream::Bank> stream_banks;
            const auto& model_banks = parameters_.model.expert_banks();
            for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
                stream_banks.push_back({nullptr, model_banks[l].record_stride, residency_->cpu_slot_table(l)});
            }
            stream_ = std::make_unique<execution::ExpertStream>(c_.num_hidden_layers, c_.moe->experts, std::move(stream_banks),
                                                                const_cast<std::uint8_t*>(residency_->frame_base()),
                                                                residency_->frame_stride());
            partial_stream_tables_ = DeviceBuffer(stream_->table_bytes());
            experts.stream         = stream_.get();
            diagnostic("partial RAM residency: async DMA expert stream active (ring of " +
                       std::to_string(residency_->stream_ring_frames()) + " frames, " +
                       std::to_string(residency_->stream_ring_frames() / 2) + " per half)");
        }
        } // residency_
        // A model without a PLE layer reads no rows: a one-byte stand-in (a pinned buffer is never empty).
        for (auto& slot : ngram_next_) {
            slot.rows = PinnedHostBuffer(std::max<std::size_t>(1, plan_.io.bytes - plan_.io.ngram));
        }
        forward_ = std::make_unique<execution::Forward>(
            parameters_, device_, *work_, std::move(state), std::move(kv), std::move(experts), std::move(drafter),
            forward_options());
        // --spec dflash2: the drafter, and the taps every forward call writes for it from here on.
        if (options_.dflash2) {
            dflash2_reserve_ = DeviceBuffer();
            dflash2_ = std::make_unique<DFlash2Drafter>(*options_.dflash2, c_, plan_.token_domain, *forward_,
                                                      device_.stream, options_.use_cuda_graph);
        }
        if (options_.shared_expert_stream) {
            // The plan was made before the weights were read: refuse weights whose shared expert
            // Linears need more scratch than the static workspace or a wide call's lent arena hold.
            const std::uint32_t columns = shared_expert_columns(options_);
            require_shared_expert_workspace(forward_->max_shared_expert_scratch_bytes(static_cast<std::int32_t>(columns)),
                                            plan_.bytes.shared_expert_workspace, columns);
            if (plan_.wide_work > 0) {
                require_shared_expert_workspace(forward_->max_shared_expert_scratch_bytes(plan_.wide_chunk),
                                                execution::Forward::shared_expert_workspace_bytes(c_, plan_.wide_chunk),
                                                static_cast<std::uint32_t>(plan_.wide_chunk));
            }
        }
        lane_graphs_.resize(plan_.lanes);
        select_lane(0);
        warm_vision();
        warm_start_experts();
        if (options_.expert_cache && expert_frames() != 0 &&
            (!options_.partial_ram_residency || residency_->frames() >= ExpertResidency::max_frames(c_))) {
            fill_free_frames_on_slow_link();
            if (options_.partial_ram_residency) { residency_->drain(device_.stream); }
        }
        device_.synchronize();
        report_startup();
        if (options_.context_cache_bytes != 0 || options_.context_nvme_bytes != 0) { setup_context_cache(); }
    }

    ~ProgramImpl() noexcept {
        try {
            reap_page_drains(true); // a drain reads the KV pool until it is done
        } catch (...) {}
        try {
            join_rows_prefetch();
        } catch (...) {}
        if (volume_) { volume_->return_borrowed(); } // the residency's slots outlive no use of them
        settle_gdn_fold(); // the synchronization below then covers the fold in flight
        try {
            device_.synchronize();
        } catch (...) {}
        if (endpoint_stream_ != nullptr) {
            (void)cudaStreamSynchronize(endpoint_stream_);
            (void)cudaStreamDestroy(endpoint_stream_);
        }
        if (endpoint_staged_ != nullptr) { (void)cudaEventDestroy(endpoint_staged_); }
        if (cpu_misses_) {
            // The service outlives the forward (declared before it) and stops after this
            // synchronization, when no call can be waiting for it.
            try {
                diagnostic("cpu miss service: " + std::to_string(cpu_misses_->served_requests()) + " requests, " +
                           std::to_string(cpu_misses_->served_experts()) + " experts served on the CPU");
            } catch (...) {}
        }
        if (residency_ && residency_->partial()) {
            try {
                diagnostic("partial RAM residency: " + std::to_string(cache_stats().write_backs) +
                           " experts held only in VRAM were written back to RAM");
            } catch (...) {}
        }
        save_expert_state();
        monitor_.reset();
    }

    ProgramImpl(const ProgramImpl&)            = delete;
    ProgramImpl& operator=(const ProgramImpl&) = delete;

    // The forward's options; with --hot-embedding-rows its two embedding planes: the device copy of
    // the first rows and the whole table through its device pointer in the mapped pinned block.
    // Refusal steering: every vector's directions as one device table, FP32 [vectors][layers][hidden].
    // --mtp-draft-vocab: the listed rows of the output head, gathered once into device memory (an
    // exact copy of their GGML blocks, viewed as BF16 words), and the token id of each row.
    void build_draft_head() {
        const Weight& head            = parameters_.output_head;
        const auto& ids               = *options_.mtp_draft_vocab;
        const auto rows               = static_cast<std::int32_t>(ids.size());
        const std::uint64_t row_bytes = options_.mtp_draft_head_row_bytes;
        const GgmlBlock block         = ggml_block(head.qtype);
        if (block.values == 0 || row_bytes != static_cast<std::uint64_t>(head.k) / block.values * block.bytes) {
            throw std::logic_error("Qwen3.8-Flash-Next: the draft head's row bytes differ from the output head's");
        }
        draft_head_ = DeviceBuffer(plan_.bytes.mtp_draft_head);
        auto* base  = static_cast<std::byte*>(draft_head_.p);
        auto* map   = reinterpret_cast<std::int32_t*>(base + mtp_draft_head_ids_offset(options_));
        CUDA_CHECK(cudaMemcpy(map, ids.data(), 4ULL * ids.size(), cudaMemcpyHostToDevice));
        if (!options_.mtp_draft_head_iq4) {
            draft_head_weight_ = execution::gather_head_rows(head, map, rows, base, device_.stream);
        } else {
            // The rows gathered a chunk at a time into a scratch block and requantized from there
            // to IQ4_XS, each chunk's rows at their place in the head.
            if (head.qtype != QType::GGML_Q8_0 || head.k % 256 != 0) {
                throw std::logic_error("Qwen4: the IQ4_XS draft head needs a Q8_0 output head of K a multiple of 256");
            }
            constexpr std::int32_t kChunk = 8192;
            const std::uint64_t stored    = mtp_draft_head_stored_row_bytes(options_);
            DeviceBuffer scratch(static_cast<std::uint64_t>(std::min(kChunk, rows)) * row_bytes);
            for (std::int32_t first = 0; first < rows; first += kChunk) {
                const std::int32_t n = std::min(kChunk, rows - first);
                (void)execution::gather_head_rows(head, map + first, n, scratch.p, device_.stream);
                ops::requantize_q8_0_to_iq4_xs(scratch.p, base + static_cast<std::uint64_t>(first) * stored, n, head.k,
                                               device_.stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            draft_head_weight_                 = head;
            draft_head_weight_.qtype           = QType::GGML_IQ4_XS;
            draft_head_weight_.group           = 256;
            draft_head_weight_.payload         = base;
            draft_head_weight_.qdata           = base;
            draft_head_weight_.payload_bytes   = static_cast<std::uint64_t>(rows) * stored;
            draft_head_weight_.shape[0]        = rows;
            draft_head_weight_.padded_shape[0] = rows;
            draft_head_weight_.n               = rows;
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        draft_head_ids_ = map;
    }

    void build_steering_table() {
        const std::size_t sets = options_.steering.size(), layers = c_.num_hidden_layers, hidden = c_.hidden_size;
        std::vector<float> host(sets * layers * hidden, 0.0f);
        steering_table_.active.assign(layers, 0);
        for (std::size_t k = 0; k < sets; ++k) {
            const SteeringVector& vector = *options_.steering[k];
            if (vector.layers != static_cast<std::int32_t>(layers) || vector.hidden != static_cast<std::int32_t>(hidden)) {
                throw std::invalid_argument("Qwen3.8-Flash-Next: steering vector '" + vector.name +
                                            "' does not match the model's layers and hidden size");
            }
            std::copy(vector.directions.begin(), vector.directions.end(), host.begin() + k * layers * hidden);
            for (std::size_t l = 0; l < layers; ++l) {
                steering_table_.active[l] = static_cast<std::uint8_t>(steering_table_.active[l] | vector.active[l]);
            }
        }
        steering_backing_ = DeviceBuffer(plan_.bytes.steering);
        steering_backing_.copy_from_host(host.data(), steering_backing_.bytes);
        steering_table_.directions = static_cast<const float*>(steering_backing_.p);
        steering_table_.sets       = static_cast<std::int32_t>(sets);
        steering_table_.layers     = static_cast<std::int32_t>(layers);
        steering_table_.hidden     = static_cast<std::int32_t>(hidden);
        derive_variant_tags(); // the context cache's own call, once its tag exists, replaces these
    }

    // LoRA (--lora): every adapter's matrices and routed ablation as one device table, and the
    // workspace its sites share (plan_lora).
    void build_lora_table() {
        lora_table_ = execution::load_lora_table(options_.loras, c_);
        const std::size_t table = lora_table_->device_bytes();
        if (table > plan_.bytes.lora) {
            throw std::logic_error("Qwen3.8-Flash-Next: the LoRA table outgrew its plan");
        }
        lora_workspace_ = DeviceBuffer(std::max<std::size_t>(plan_.bytes.lora - table, 256));
        derive_variant_tags();
    }

    // A request that selects a steering vector or a LoRA adapter computes different activations, so
    // its checkpoints must never serve a request that selects another vector or adapter, or none.
    // The context cache keeps a tag with every checkpoint (it is part of the prefix index's key, of
    // the exact-reuse check and of a checkpoint image); each selection (steering vector, adapter)
    // other than (none, none) gets its own, derived from the configuration's tag and the selected
    // digests and made distinct from the configuration's and from every other selection's. A
    // vector alone keeps the tag it had before adapters existed (saved checkpoint images still match).
    void derive_variant_tags() {
        const std::size_t vectors = options_.steering.size(), adapters = options_.loras.size();
        variant_tags_.assign((vectors + 1) * (adapters + 1), identity_tag_);
        std::vector<std::uint32_t> taken_tags;
        for (std::size_t v = 0; v <= vectors; ++v) {
            for (std::size_t a = 0; a <= adapters; ++a) {
                if (v == 0 && a == 0) { continue; }
                std::uint64_t digest = 0;
                if (v > 0) { digest ^= options_.steering[v - 1]->digest; }
                if (a > 0) { digest ^= std::rotl(options_.loras[a - 1]->digest, 29) * 0x9e3779b97f4a7c15ULL; }
                std::uint64_t mixed = (static_cast<std::uint64_t>(identity_tag_) ^ digest) * 1099511628211ULL;
                auto tag            = static_cast<std::uint32_t>(mixed ^ (mixed >> 32));
                const auto taken    = [&](std::uint32_t candidate) {
                    return candidate == identity_tag_ ||
                           std::find(taken_tags.begin(), taken_tags.end(), candidate) != taken_tags.end();
                };
                while (taken(tag)) { ++tag; }
                taken_tags.push_back(tag);
                variant_tags_[v * (adapters + 1) + a] = tag;
            }
        }
        extra_tags_ = std::move(taken_tags);
    }

    // The context-cache tag of a request that selected steering vector `steering` and LoRA adapter
    // `lora` (-1: none).
    std::uint32_t request_tag(std::int32_t steering, std::int32_t lora) const {
        const std::size_t vectors = options_.steering.size(), adapters = options_.loras.size();
        if (steering >= static_cast<std::int32_t>(vectors) || lora >= static_cast<std::int32_t>(adapters)) {
            throw std::invalid_argument("prompt selects a steering vector or LoRA adapter this Program does not hold");
        }
        if (variant_tags_.empty()) { return identity_tag_; }
        return variant_tags_[static_cast<std::size_t>(steering + 1) * (adapters + 1) + static_cast<std::size_t>(lora + 1)];
    }

    execution::ForwardOptions forward_options() const {
        execution::ForwardOptions out{.shared_expert_stream = options_.shared_expert_stream,
                                      .gdn_head_map         = options_.gdn_head_map,
                                      .moe_precast_input    = options_.moe_precast_input,
                                      .moe_gate_up_registers = options_.moe_gate_up_registers,
                                      .moe_fused_route       = options_.moe_fused_route,
                                      .hc_int8               = hc_int8_.get(),
                                      .hc_fused_read         = options_.hc_fused_read,
                                      .ggml_decode_mma       = options_.ggml_decode_mma,
                                      .steering = steering_table_.directions != nullptr ? &steering_table_ : nullptr,
                                      .lora     = lora_table_.get(),
                                      .lora_workspace = lora_table_ ? DeviceSpan{lora_workspace_.p, lora_workspace_.bytes}
                                                                    : DeviceSpan{}};
        if (draft_head_ids_ != nullptr) {
            out.draft_head     = draft_head_weight_;
            out.draft_head_ids = draft_head_ids_;
        }
        if (plan_.bytes.hot_embedding == 0) { return out; }
        const Weight& table        = parameters_.token_embedding;
        const auto rows            = static_cast<std::int32_t>(options_.hot_embedding_rows);
        out.hot_embedding_rows     = rows;
        out.cold_embedding         = table;
        // Each plane's payload starts at its codes (ggml_blocks_v1 has no other plane), and its
        // payload_bytes count from there.
        const auto codes_at = static_cast<std::uint64_t>(static_cast<const std::byte*>(table.qdata) -
                                                         static_cast<const std::byte*>(table.payload));
        out.cold_embedding.payload       = cold_embedding_;
        out.cold_embedding.qdata         = cold_embedding_;
        out.cold_embedding.payload_bytes = table.payload_bytes - codes_at;
        out.hot_embedding          = table;
        out.hot_embedding.payload  = hot_embedding_.p;
        out.hot_embedding.qdata    = hot_embedding_.p;
        out.hot_embedding.payload_bytes   = plan_.bytes.hot_embedding;
        out.hot_embedding.shape[0]        = rows;
        out.hot_embedding.padded_shape[0] = rows;
        out.hot_embedding.n               = rows;
        return out;
    }

    // --cpu-verify-misses or --prefill-cpu-share: the CPU miss service over the text model's expert
    // banks (the CPU reads each bank's host address), its buffers sized for both uses, and the zeroed
    // error word, through its device address.
    void start_cpu_misses() {
        const CpuMissPlan p = plan_cpu_misses(options_);
        std::vector<ops::offloaded_moe::CpuMissService::Layer> layers;
        for (const auto& bank : parameters_.model.expert_banks()) {
            if (residency_ && residency_->partial()) {
                // Partial RAM residency: the experts without a frame each have a RAM slot, and the
                // GPU hands the CPU only those (frame -1), so every CPU job finds its record.
                const auto layer = static_cast<std::uint32_t>(layers.size());
                layers.push_back({nullptr, bank.record_stride, bank.format, residency_->cpu_slot_table(layer)});
                continue;
            }
            if (bank.host_records == nullptr) {
                throw std::logic_error("Qwen3.8-Flash-Next: the CPU miss service (--cpu-verify-misses, "
                                       "--prefill-cpu-share) needs every expert bank in host memory");
            }
            layers.push_back({bank.host_records, bank.record_stride, bank.format});
        }
        if (layers.size() != c_.num_hidden_layers) {
            throw std::logic_error("Qwen3.8-Flash-Next: the CPU miss service (--cpu-verify-misses, "
                                   "--prefill-cpu-share) needs one expert bank per layer");
        }
        ops::offloaded_moe::CpuMissService::Options o;
        o.workers     = p.workers;
        o.max_jobs    = p.max_jobs;
        o.max_columns = p.max_columns;
        o.shape       = {static_cast<std::int32_t>(c_.hidden_size), static_cast<std::int32_t>(c_.moe->intermediate)};
        cpu_error_.emplace(64);
        std::memset(cpu_error_->data(), 0, 64);
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, cpu_error_->data(), 0) != cudaSuccess || mapped == nullptr) {
            (void)cudaGetLastError();
            throw std::runtime_error("the CPU miss service's error word has no device address");
        }
        cpu_error_device_ = static_cast<std::uint32_t*>(mapped);
        cpu_error_word_   = CpuErrorWord(static_cast<std::uint32_t*>(cpu_error_->data()));
        cpu_misses_       = std::make_unique<ops::offloaded_moe::CpuMissService>(std::move(layers), o);
    }

    // --ngram-flag-wait: the mapped flag (line 0) and error word (line 1), zeroed, their device
    // addresses, and the waits' device counter (zero: the first replay wants 1, the host's first
    // raise).
    void start_ngram_flag() {
        const NgramFlagPlan p = plan_ngram_flag_wait(options_);
        ngram_flag_.emplace(p.pinned);
        std::memset(ngram_flag_->data(), 0, p.pinned);
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, ngram_flag_->data(), 0) != cudaSuccess || mapped == nullptr) {
            (void)cudaGetLastError();
            throw std::runtime_error("--ngram-flag-wait: the round flag has no device address");
        }
        ngram_flag_device_  = static_cast<std::uint32_t*>(mapped);
        ngram_error_device_ = ngram_flag_device_ + 16;
        ngram_sequence_     = DeviceBuffer(p.device);
        ngram_sequence_.fill(0);
        ngram_raised_ = 0;
        ngram_launch_blocking_ = launch_blocking();
        if (ngram_launch_blocking_) {
            diagnostic("ngram flag wait: CUDA_LAUNCH_BLOCKING=1 serializes launches, so a round graph waiting "
                       "for the host's n-gram rows would always time out; rounds keep their two parts");
        }
    }

    // --ngram-flag-wait: whether this round runs as one graph (the rule, with the launch mode).
    bool rows_in_graph(bool eager_done) const noexcept {
        return ngram_rows_in_graph(options_, eager_done, ngram_launch_blocking_);
    }

    // --ngram-flag-wait: one launch of a round graph that waits for its n-gram rows (the caller ran
    // its parts eagerly first, so the capture runs no kernel's one-time setup): captured on its first
    // use, then replayed, counted in `launched`. The error word is cleared first: a word an earlier
    // round left set must not fail this round.
    void launch_round(DecodeGraphDefinition& graph, DecodeGraphExecutable& exec, const std::function<void()>& body,
                      std::atomic<std::uint64_t>& launched) {
        if (!exec.ready()) {
            graph.capture(device_.stream, body);
            exec.instantiate(graph);
            exec.upload(device_.stream);
        }
        (void)take_ngram_flag_error();
        exec.launch(device_.stream);
        launched.fetch_add(1, std::memory_order_relaxed);
    }

    // The part of a round graph between the front and the back: the wait for this replay's flag
    // value, then the rows of `width` columns from the pinned block (where gather_rows reads them).
    void wait_for_rows(std::int32_t width) {
        const cudaStream_t s = device_.stream;
        wait_flag_sequence(ngram_flag_device_, static_cast<std::uint32_t*>(ngram_sequence_.p), ngram_error_device_,
                           s);
        const std::size_t rows = static_cast<std::size_t>(width) * ngram_column_bytes(c_);
        upload_pinned(static_cast<std::byte*>(io_device_.p) + plan_.io.ngram,
                      static_cast<std::byte*>(io_host_.data()) + plan_.io.ngram, rows, s);
    }

    // After a round graph's launch: reads its rows into the pinned block, then raises the flag to the
    // count of launches with a release store, so the device's acquire load sees the rows. The flag
    // is raised even when the read throws (the device must not spin for the timeout; the round fails
    // with the exception).
    void gather_rows(std::int32_t begin, std::int32_t width) {
        struct Raise {
            ProgramImpl* self;
            ~Raise() {
                std::atomic_ref<std::uint32_t>(*static_cast<std::uint32_t*>(self->ngram_flag_->data()))
                    .store(++self->ngram_raised_, std::memory_order_release);
            }
        } raise{this};
        (void)read_rows(begin, width);
    }

    // --ngram-flag-wait, after a round synchronized: a wait that timed out wrote kWaitFlagErrorTimeout
    // to the error word, and its round read rows the host had not finished, so the round throws (the
    // caller releases the lane; nothing is committed). take_ngram_flag_error reads and clears the
    // word (0 when off); throw_ngram_flag throws for a nonzero one.
    std::uint32_t take_ngram_flag_error() noexcept {
        if (!ngram_flag_) { return 0; }
        auto* word                 = static_cast<volatile std::uint32_t*>(ngram_flag_->data()) + 16;
        const std::uint32_t failed = *word;
        if (failed != 0) { *word = 0; }
        return failed;
    }
    void check_ngram_flag() { throw_ngram_flag(take_ngram_flag_error()); }
    static void throw_ngram_flag(std::uint32_t failed) {
        if (failed == 0) { return; }
        char code[16];
        std::snprintf(code, sizeof(code), "0x%04X", failed);
        throw std::runtime_error(std::string("Qwen3.8-Flash-Next: --ngram-flag-wait: the round's n-gram rows were not "
                                             "ready within 1 s (code ") +
                                 code + "); the request ends and nothing of this round is committed");
    }

    // --cpu-verify-misses, before a verification is drafted: whether its CPU leg can be served. A
    // service whose thread has failed never answers again (each layer's wait would time out), so
    // rounds decode plain from then on; the output is the same.
    bool cpu_verify_failed() noexcept {
        if (!options_.cpu_verify_misses || !cpu_misses_) { return false; }
        const std::string why = cpu_service_failure();
        if (why.empty()) { return false; }
        if (!cpu_verify_off_reported_) {
            cpu_verify_off_reported_ = true;
            diagnostic("cpu verify misses: the CPU miss service stopped (" + why +
                       "); MTP speculation is off for the rest of this run");
        }
        return true;
    }

    // --prefill-cpu-share, before a prefill or forced-token call: whether it hands its share to the
    // CPU. Once the service thread has failed (it never answers again) prefill stays on the GPU, with
    // the same output; a one-time diagnostic says so.
    bool prefill_cpu_share_live() noexcept {
        if (options_.prefill_cpu_share_num == 0 || !cpu_misses_) { return false; }
        const std::string why = cpu_service_failure();
        if (why.empty()) { return true; }
        if (!prefill_share_off_reported_) {
            prefill_share_off_reported_ = true;
            diagnostic("prefill cpu share: the CPU miss service stopped (" + why +
                       "); prefill stays on the GPU for the rest of this run");
        }
        return false;
    }

    // Why the CPU miss service's thread stopped serving; empty while it serves (or without one).
    std::string cpu_service_failure() const noexcept {
        if (!cpu_misses_) { return {}; }
        try {
            return cpu_misses_->failure();
        } catch (...) {
            return "unknown";
        }
    }

    // Before launching a call that may hand the CPU miss service jobs (a verification round, or a
    // prefill or forced-token call handing its share): clears the error word, so a code an earlier
    // call left when it threw before its check cannot fail this one (CpuErrorWord).
    void arm_cpu_error(bool prefill) {
        cpu_error_word_.arm(prefill, [this] { device_.synchronize(); });
    }

    // After a call that may have used the CPU miss service synchronized (`flag` names the option,
    // `call` the call): a layer whose CPU leg timed out wrote layer << 16 | code to the error word and
    // left its CPU outputs unwritten (later layers computed their misses on the GPU), so the call
    // throws: its lane is released, nothing is committed and the request ends with an error. The word
    // is cleared for the next call.
    void check_cpu_misses(const char* flag, const char* call) {
        if (!cpu_misses_) { return; }
        const std::uint32_t failed = cpu_error_word_.take();
        if (failed == 0) { return; }
        release_lane();
        const std::string why = cpu_service_failure();
        char code[64];
        std::snprintf(code, sizeof(code), "layer %u, code 0x%04X", failed >> 16U, failed & 0xFFFFU);
        throw std::runtime_error(std::string("Qwen3.8-Flash-Next: ") + flag +
                                 ": the CPU miss service did not answer " + call + " (" + code +
                                 (why.empty() ? std::string() : "; " + why) + ")");
    }
    void check_cpu_verify() { check_cpu_misses("--cpu-verify-misses", "a verification"); }
    // After a prefill or forced-token call: only a call that handed the service its share can have
    // set the word (a verification checks its own round).
    void check_cpu_prefill() {
        if (!cpu_error_word_.prefill_armed()) { return; }
        check_cpu_misses("--prefill-cpu-share", "a prefill call");
    }

    // The n-gram volume's counters (zero without a PLE layer).
    NgramVolume::Counters ngram_counters() const noexcept {
        try {
            join_rows_prefetch();
        } catch (...) {} // the read's error reaches the call that needs its rows
        return volume_ ? volume_->counters() : NgramVolume::Counters{};
    }

    // A call's n-gram rows, [row bytes, heads, columns] U8; empty without a PLE layer (the forward
    // reads none).
    Tensor ngram_rows_view(std::byte* at, std::int32_t columns) const {
        if (!hash_) { return {}; }
        return Tensor(at, DType::U8, {dim(c_.ple->table.row_bytes), dim(hash_->heads()), columns});
    }

    // The expert cache's counters and frames (zero for a dense model, which has no expert cache).
    ExpertResidency::Stats cache_stats() const noexcept { return residency_ ? residency_->stats() : ExpertResidency::Stats{}; }
    std::uint32_t expert_frames() const noexcept { return residency_ ? residency_->frames() : 0; }
    // A round's expert cache steps; a dense model's rounds have none.
    void cache_before_round(cudaStream_t s) {
        if (residency_) { residency_->before_round(s); }
    }
    void cache_route_download(cudaStream_t s, std::int32_t columns) {
        if (residency_) { residency_->enqueue_route_download(s, columns); }
    }
    void cache_after_round(cudaStream_t s, std::int32_t columns, std::size_t per_layer_budget) {
        if (residency_) { residency_->after_round(s, columns, per_layer_budget); }
    }

    const ProgramDevicePlan& device_plan() const noexcept { return plan_.bytes; }
    const VramSizing& vram_sizing() const noexcept { return sizing_; }

    Program::ExpertCacheCounters cache_counters() const noexcept {
        const auto& s = cache_stats();
        return {.routed = s.routed, .hits = s.hits, .promotions = s.promotions, .seeded = s.seeded,
                .frames = expert_frames()};
    }

    static ProgramDevicePlan plan_device(const ProgramOptions& options, const TextConfig& config,
                                         std::uint32_t public_tokens, std::span<const std::uint64_t> strides) {
        return plan_layout(options, config, public_tokens, strides).bytes;
    }

    static CheckpointGeometry plan_checkpoint(const ProgramOptions& options, const TextConfig& config,
                                              std::uint32_t public_tokens, std::span<const std::uint64_t> strides) {
        return checkpoint_geometry(plan_layout(options, config, public_tokens, strides), config);
    }

    // ---------------------------------------------------------------- admission
    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
        const HostRange range("qwen4.plan_request");
        auto data = qwen3_5::PreparedPromptAccess::take(std::move(prompt));
        if (data.token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
        if (data.token_ids.size() > options_.max_context) {
            throw std::invalid_argument("prompt exceeds configured context capacity");
        }
        auto base = std::make_shared<BasePlanImpl>();
        if (data.has_media()) { plan_vision(data, *base); }
        if (data.steering >= 0 && static_cast<std::size_t>(data.steering) >= options_.steering.size()) {
            throw std::invalid_argument("prompt selects a steering vector this Program does not hold");
        }
        if (data.lora >= 0 && static_cast<std::size_t>(data.lora) >= options_.loras.size()) {
            throw std::invalid_argument("prompt selects a LoRA adapter this Program does not hold");
        }
        base->steering     = data.steering;
        base->lora         = data.lora;
        if (options_.ngram_draft_tokens != 0) { base->ngram_index = std::move(data.ngram_index.index); }
        // Every record the lane captures carries its request's tag, not only a reusable prompt's.
        base->identity_tag = request_tag(data.steering, data.lora);
        if (data.external_prefix_tokens != 0) {
            throw std::invalid_argument("Qwen3.8-Flash-Next has no prompt grafts (they need the context cache)");
        }
        for (const TokenId id : data.token_ids) {
            if (id < 0 || id >= plan_.token_domain) {
                throw std::invalid_argument("prompt contains token outside the public token domain");
            }
        }
        base->summary.prompt_tokens          = static_cast<std::uint32_t>(data.token_ids.size());
        base->summary.reported_prompt_tokens = base->summary.prompt_tokens;
        base->summary.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t capacity_output  = options_.max_context - base->summary.prompt_tokens + 1U;
        base->summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                                    ? FinishReason::OutputLimit
                                                    : FinishReason::ContextCapacity;
        base->sampling      = translate(options.sampling);
        base->logprobs_top_k = options.logprobs_top_k;
        // The added-token floor relaxed drafting compares drafts against (zero relaxes nothing).
        base->sampling.added_token_floor = relaxed_tokens_.added_token_floor;
        if (!options_.relaxed_drafting) { base->sampling.relaxed_threshold = 0.0F; }
        base->context_cache = data.context_cache;
        // Prefix reuse (the Qwen3.5 Program's plan_request): the prompt's identity and its capture
        // groups, an InputReplay point at the typed recovery frontier (else the prompt's end) and the
        // Frontend's cache opportunities; none strictly inside an image.
        const auto n = static_cast<std::uint32_t>(data.token_ids.size());
        if (const auto& rewrite = data.identity.rewrite_checkpoint;
            rewrite && (rewrite->recovery_frontier == 0 || rewrite->recovery_frontier > rewrite->frontier ||
                        rewrite->frontier > n)) {
            throw std::invalid_argument("input recovery is outside its typed rewrite prefix");
        }
        base->reuse = cache_ != nullptr && options.allow_prefix_reuse && data.identity.reusable;
        base->summary.publish_continuation = base->reuse;
        // The groups' frontiers split prefill calls whether or not this request captures them, so
        // a prompt's greedy output does not depend on whether the cache is on (the forward's
        // numerics depend on where calls start), and a later request resuming at one of them runs
        // the calls a cold run of its prompt runs.
        const auto accepts = [&](std::uint32_t frontier) {
            // A checkpoint costs a 111 MiB state image (and a split prefill call when it falls
            // inside the prompt) for what it saves: below kMinimumCaptureTokens it saves less
            // prefill than it costs, so the group is not planned.
            if (frontier < kMinimumCaptureTokens || frontier > n) { return false; }
            for (const auto& item : data.vision_items) {
                if (item.token_spans.empty()) { continue; }
                const auto begin = item.token_spans.front().begin;
                const auto end   = item.token_spans.back().begin + item.token_spans.back().count;
                if (begin < frontier && frontier < end) { return false; }
            }
            return true;
        };
        std::vector<BasePlanImpl::CaptureGroup> groups;
        const auto add = [&](std::uint32_t frontier, runtime::CheckpointRole role) {
            if (!accepts(frontier)) { return; }
            auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& group) { return group.frontier == frontier; });
            if (it == groups.end()) {
                groups.push_back({.frontier = frontier, .roles = {}});
                it = std::prev(groups.end());
            }
            if (std::find(it->roles.begin(), it->roles.end(), role) == it->roles.end()) { it->roles.push_back(role); }
        };
        const auto& rewrite = data.identity.rewrite_checkpoint;
        base->recovery      = rewrite ? rewrite->recovery_frontier : 0;
        base->turn_closure  = rewrite && rewrite->kind == qwen3_5::RewriteCheckpointKind::TurnClosure;
        add(rewrite ? rewrite->recovery_frontier : n, runtime::CheckpointRole::InputReplay);
        for (const auto& opportunity : data.context_cache.opportunities) {
            add(opportunity.frontier, opportunity.kind == PromptCacheMarkerKind::PrivateLongAnchor
                                          ? runtime::CheckpointRole::LongAnchor
                                          : runtime::CheckpointRole::SharedPrefix);
        }
        std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
        // A prompt-end anchor a few tokens above the input-replay point joins it (endpoint_room.h).
        fold_close_anchors(groups);
        // Calls also end at the typed rewrite's execution frontiers (the Qwen3.5 Program's prefill
        // does the same): a resumed request and its cold run must decompose the recurrent state
        // there identically. The prefix identity already compares them.
        const auto& execution = data.identity.rewrite_execution_frontiers;
        for (std::uint32_t previous = 0; const std::uint32_t frontier : execution) {
            if (frontier <= previous || frontier > n) {
                throw std::invalid_argument("rewrite execution frontiers must be ordered prompt positions");
            }
            previous = frontier;
        }
        std::vector<std::uint32_t> capture_frontiers;
        capture_frontiers.reserve(groups.size());
        for (const auto& group : groups) { capture_frontiers.push_back(group.frontier); }
        base->splits = prefill_splits(capture_frontiers, execution, n);

        // What a source restoring before an image leaves to encode (inspect_source's pricing).
        for (const auto& item : data.vision_items) {
            MediaCost cost{.patches = item.patch_count};
            for (const auto& span : item.token_spans) {
                // Inside the prompt (checked by the frontend), so they fit 32 bits.
                cost.spans.emplace_back(static_cast<std::uint32_t>(span.begin), static_cast<std::uint32_t>(span.count));
            }
            base->media.push_back(std::move(cost));
        }
        if (base->reuse) {
            auto identity    = std::make_shared<CheckpointIdentity>();
            identity->ledger = data.token_ids;
            identity->prefix_identity.assign(data);
            identity->digests.assign(data);
            base->identity     = std::move(identity);
            base->captures     = std::move(groups);
        }
        base->prompt = std::make_shared<const std::vector<TokenId>>(std::move(data.token_ids));
        return RequestBasePlan(std::move(base));
    }

    static const BasePlanImpl& base_of(const RequestBasePlan& plan) {
        if (!plan.impl_) { throw std::logic_error("Qwen3.8-Flash-Next: empty request plan"); }
        return *plan.impl_;
    }

    // A source candidate (the Qwen3.5 Program's inspect_source): the root, or an exact-matching
    // checkpoint with the work left after it, its Host-to-Device transfer, the private points the
    // binding carries and the deeper ones it may retire. Checkpoints are only ever copied from, so a
    // consumed source is released once its restore has landed (no Move of state or history).
    std::optional<SourceCandidate> inspect_source(const RequestBasePlan& plan, std::optional<CheckpointHandle> handle,
                                                  bool consume, std::span<const CheckpointHandle> private_points,
                                                  std::span<const CheckpointHandle> retired_points) const {
        const auto& base = base_of(plan);
        if (handle && !matches(*handle, base)) { return std::nullopt; }
        SourceCandidate out;
        out.checkpoint    = handle;
        out.reused_tokens = handle ? cache_->at(*handle).frontier : 0;
        // An exact hit samples from the stored logits of the prompt's last position.
        if (handle && out.reused_tokens == base.summary.prompt_tokens && !cache_->at(*handle).logits) { return std::nullopt; }
        out.remaining_work = work_between(base, out.reused_tokens, base.summary.prompt_tokens);
        if (!handle) { return out; }
        const auto& record = cache_->at(*handle);
        out.consume_source = consume;
        out.take_private   = consume;
        for (const auto point : retired_points) {
            if (point == *handle || !cache_->valid(point) || cache_->pinned(point)) { return std::nullopt; }
            if (std::find(out.retired_points.begin(), out.retired_points.end(), point) == out.retired_points.end()) {
                out.retired_points.push_back(point);
            }
        }
        const std::uint32_t desired = base.recovery != 0 ? base.recovery : base.summary.prompt_tokens;
        for (const auto point : private_points) {
            if (!cache_->valid(point) ||
                std::find(out.retired_points.begin(), out.retired_points.end(), point) != out.retired_points.end() ||
                !matches(point, base)) {
                continue;
            }
            const auto& kept = cache_->at(point);
            if (kept.frontier > record.frontier) { continue; }
            const bool input = kept.role == runtime::CheckpointRole::InputReplay &&
                               (kept.frontier == desired || (point == *handle && kept.frontier >= desired));
            if (input || kept.role == runtime::CheckpointRole::LongAnchor) { out.private_points.push_back(point); }
        }
        // Resident resume: the lane holds this checkpoint's state, so binding it copies nothing (the
        // Engine ranks it as a prefix held on the device). A binding that finds otherwise restores.
        if (resident_enabled() && parked_[0].holds(*handle)) { return out; }
        out.transfers = host_restore_transfers(record.pages.size());
        return out;
    }

    // A Host checkpoint's restore: its state image and its `pages` KV pages, one copy each.
    std::vector<runtime::ContextTransferRequirement> host_restore_transfers(std::size_t pages) const {
        return {runtime::ContextTransferRequirement{
                    .resource  = runtime::ContextResourceClass::State,
                    .direction = runtime::ContextTransferDirection::HostToDevice,
                    .units     = 1,
                    .work      = {.payload_bytes = image_bytes_, .copy_operations = 1}},
                runtime::ContextTransferRequirement{
                    .resource   = runtime::ContextResourceClass::MainKV,
                    .direction  = runtime::ContextTransferDirection::HostToDevice,
                    .units      = pages * page_kv_bytes_,
                    .page_count = static_cast<std::uint32_t>(pages),
                    .work       = {.payload_bytes = pages * page_kv_bytes_, .copy_operations = 1}}};
    }

    // What inspect_source reports for a checkpoint at `frontier` imported from a stored image: it
    // holds one page per started page of its frontier (checkpoint_image.cpp).
    std::vector<runtime::ContextTransferRequirement> stored_checkpoint_transfers(std::uint32_t frontier) const {
        if (frontier == 0) { return {}; }
        return host_restore_transfers((frontier + static_cast<std::uint32_t>(kPagedKVPageSize) - 1U) /
                                      static_cast<std::uint32_t>(kPagedKVPageSize));
    }

    BindingReservation start_binding(const RequestBasePlan& plan, runtime::LaneId lane_id, const SourceCandidate& candidate,
                                     ResumeState* resume) {
        BindingReservation out;
        if (resume != nullptr) {
            out.source_valid = false;
            return out;
        }
        if (tx_ != Tx::None || lane_id.value >= plan_.lanes || lanes_[lane_id.value].phase != Phase::Free ||
            pending_ != 0) {
            throw std::logic_error("Qwen3.8-Flash-Next: binding on a busy lane");
        }
        select_lane(lane_id.value);
        const auto& base = base_of(plan);
        // The source is checked again: the quote may be older than a release since.
        std::optional<SourceCandidate> actual;
        if (candidate.checkpoint) {
            actual = inspect_source(plan, candidate.checkpoint, candidate.consume_source, candidate.private_points,
                                    candidate.retired_points);
            if (!actual) {
                out.source_valid = false;
                return out;
            }
        } else if (candidate.reused_tokens != 0) {
            out.source_valid = false;
            return out;
        }
        const std::uint32_t max_extent =
            std::min(options_.max_context, base.summary.prompt_tokens + base.summary.effective_output_tokens);
        // With several lanes the request's whole extent is taken from the pool and backed now, so its
        // units never meet a shortage: its pages are the lowest free ones. A lane alone takes its
        // prompt and one growth unit of output (pages [0, n)) and grows as decode reaches their end
        // (grow_extent), so a request that leaves max_tokens out does not back the whole context
        // before its first token (issue #765).
        const std::uint32_t extent =
            lazy_kv() ? lazy_initial_extent(base.summary.prompt_tokens, max_extent,
                                            plan_.base_pages * static_cast<std::uint32_t>(kPagedKVPageSize), kKvGrowTokens)
                      : max_extent;
        const std::uint32_t need_pages = (extent + kPagedKVPageSize - 1) / kPagedKVPageSize;
        std::vector<std::uint32_t> pages;
        if (!take_pages(need_pages, pages, out)) { return out; }
        // From here the lane is rebound: its parked state is consumed (resumed in place) or forgotten,
        // and so is any other lane's whose pages this binding took.
        const bool resident =
            bind_resident(std::span<ResidentLane<CheckpointHandle>>(parked_.data(), plan_.lanes), lane_id.value,
                          actual ? candidate.checkpoint : std::nullopt, pages, resident_enabled());
        drop_lane_cache();
        {
            const std::uint64_t epoch = L().epoch;
            L()                       = Lane{};
            L().epoch                 = epoch;
        }
        L().pages    = std::move(pages);
        L().phase    = Phase::Binding;
        L().epoch    = ++epoch_;
        L().base     = plan.impl_;
        L().extent   = extent;
        L().max_extent = max_extent;
        L().admitted = Clock::now();
        if (actual) {
            // Retirement first (the Qwen3.5 Program releases them before taking its reservations),
            // then reader leases on the source and every carried point until the restore landed.
            for (const auto point : actual->retired_points) {
                if (!cache_->erase(point)) { throw std::logic_error("Qwen3.8-Flash-Next: binding retirement changed"); }
            }
            L().source       = candidate.checkpoint;
            L().reused       = actual->reused_tokens;
            L().resident     = resident;
            L().carried      = actual->private_points;
            L().take_private = candidate.take_private;
            L().consume_source =
                actual->consume_source &&
                std::find(L().carried.begin(), L().carried.end(), *candidate.checkpoint) == L().carried.end();
            cache_->pin(*L().source);
            for (const auto point : L().carried) {
                if (point != *L().source) { cache_->pin(point); }
            }
            out.retired_points = actual->retired_points;
            L().retired      = actual->retired_points;
            if (L().consume_source) { out.consumed_source = candidate.checkpoint; }
        }
        tx_          = Tx::Bind;
        tx_lane_     = lane_id.value;
        out.reserved = true;
        return out;
    }

    ContextProgress poll_context(runtime::CancellationFlagView cancellation) {
        ContextProgress out;
        if (tx_ == Tx::None) {
            out.kind = ContextOperationKind::Bind;
            return out;
        }
        join_gdn_fold(); // a restore or a fresh lane's zeroing writes the state, a capture reads it
        select_lane(tx_lane_);
        if (tx_ == Tx::Capture) { return finish_capture(cancellation); }
        out.kind = ContextOperationKind::Bind;
        if (tx_ != Tx::Bind) { return out; }
        tx_          = Tx::None;
        out.advanced = true;
        out.complete = true;
        if (cancellation.requested()) {
            unpin_binding();
            drop_lane_cache();
            reset_lane();
            settle_idle(); // the same idle reconciliation a finished request gets
            return out; // not published: the Engine completes the request as cancelled
        }
        const auto& base    = *L().base;
        L().history       = *base.prompt;
        L().prompt_tokens = base.summary.prompt_tokens;
        L().rope          = LaneRope{base.rope_positions, L().prompt_tokens, base.rope_delta};
        // The restore first: a source the tier cannot read leaves the lane at the root (reused 0).
        if (L().source) {
            try {
                restore(out);
            } catch (...) {
                unpin_binding();
                drop_lane_cache();
                reset_lane();
                throw;
            }
        }
        if (L().reused == 0) {
            // A fresh sequence: zero its recurrent state (the KV is written before it is read).
            zero_lane_state();
        }
        L().begin = {.prompt_tokens        = L().prompt_tokens,
                     .reused_prompt_tokens = L().reused,
                     .prefix_reuse_path    = L().reused != 0 ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
        install_sampling(base.sampling);
        L().mtp_accept.fill(kAcceptancePrior);
        L().joint_threshold = JointAcceptanceThreshold{};
        L().joint_offered   = 0;
        L().mtp_live = plan_.drafts > 0;
        plan_lane_vision(base, L().reused);
        if (base.reuse) {
            // A shared prefix inside the prompt that saves fewer than kMinimumSharedGain tokens past the
            // checkpoint this request resumed from costs more than it saves: the next turn of one
            // conversation resumes a few tokens before the end of its history, where the Frontend's
            // history boundary falls. Its call split stays (base.splits); only the capture is left out.
            // The same rule as the Qwen3.5 Program's initialize_captures.
            constexpr std::uint32_t kMinimumSharedGain = 512;
            for (const auto& group : base.captures) {
                if (group.frontier <= L().reused) { continue; }
                const bool shared_only = std::all_of(group.roles.begin(), group.roles.end(), [](auto role) {
                    return role == runtime::CheckpointRole::SharedPrefix;
                });
                if (L().reused != 0 && shared_only && group.frontier < L().prompt_tokens &&
                    group.frontier - L().reused < kMinimumSharedGain) {
                    continue;
                }
                L().captures.push_back(group);
            }
        }
        L().cache_at_admission = cache_stats();
        L().ngram_at_admission = ngram_counters();
        L().phase              = Phase::Prefill;
        out.published            = true;
        out.sequence             = handle();
        return out;
    }

    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units) {
        for (const auto& unit : units) {
            require_sequence(unit.sequence);
            const std::uint32_t frontier =
                unit.kind == ExecutionUnitKind::Control ? L().state_tokens + 1 + unit.tokens : L().state_tokens + 1;
            if (unit.kind == ExecutionUnitKind::Replay) { throw std::logic_error("Qwen3.8-Flash-Next: no replay"); }
            if (frontier > options_.max_context + 1) { throw std::logic_error("Qwen3.8-Flash-Next: unit exceeds the context"); }
            L().permit = true;
            // How far a prefill unit's call can reach (prepare_capture reserves for a group there).
            L().permit_frontier =
                unit.kind == ExecutionUnitKind::Prefill
                    ? std::min(L().prompt_tokens, L().state_tokens + static_cast<std::uint32_t>(plan_.columns))
                    : L().state_tokens;
        }
        return {.reserved = true};
    }

    void release_units(std::span<const SequenceHandle> sequences) noexcept {
        for (const auto& s : sequences) {
            if (valid(s)) { lanes_[ContractAccess::lane(s)].permit = false; }
        }
    }

    // ---------------------------------------------------------------- execution
    PrefillProgress advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed, runtime::TokenMaskProvider* masks) {
        const auto start = Clock::now();
        require_sequence(sequence);
        if (L().phase != Phase::Prefill || pending_ != 0) {
            throw std::logic_error("Qwen3.8-Flash-Next: prefill on a lane that is not prefilling");
        }
        if (L().capture_pending) { throw std::logic_error("Qwen3.8-Flash-Next: prefill while a capture is pending"); }
        update_write_gate();
        const nvtx::ScopedRange range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        const std::int32_t begin     = static_cast<std::int32_t>(L().state_tokens);
        const std::int32_t remaining = static_cast<std::int32_t>(L().prompt_tokens) - begin;
        PrefillProgress out;
        out.summary = L().begin;
        try {
            join_gdn_fold();
            // An exact hit: the restored state is the prompt's, and its last position's logits
            // were restored with it. The first token is sampled from them as the prompt's last call
            // would (same logits, position and seed).
            if (remaining == 0) { return sample_exact_hit(start, masks, out); }
            // The prompt's images first: their frames are lent before the wide calls' lease. One
            // lane's handoff stays lent for the whole prompt, and leases go back in the order they
            // were lent, so a second lane's images wait (this turn does no work) until the first
            // prompt has run its last call.
            if (!L().vision_items.empty() && !L().vision_encoded && other_lane_holds_handoff()) {
                out.processed_prompt_tokens = 0;
                out.complete                = false;
                out.timing.submit_host_ns   = elapsed_ns(start);
                L().permit                  = false;
                return out;
            }
            encode_lane_vision();
            bool wide          = wide_ready(remaining);
            std::int32_t width = call_span(begin, wide);
            // A short call (a capture group's split, or a prompt's short tail) is served by the
            // static route even while the lease is held: the expert stream copies every
            // non-resident expert of each layer (~0.8 s per call measured), the static route only
            // the ones its few columns route to. Same output (the routes are placement invariant).
            if (wide && width < kStreamMinColumns) {
                wide  = false;
                width = call_span(begin, false);
            }
            // A prompt whose first wide call would wait on the n-gram volume starts with a short call and widens.
            if (wide) {
                if (begin != L().ramp_begin) { L().ramp_next = cold_ramp_first_width(begin, width); }
                if (L().ramp_next > 0 && L().ramp_next < width) {
                    width = L().ramp_next;
                } else {
                    L().ramp_next = 0;
                }
            }
            const bool last = width == remaining;
            out.processed_prompt_tokens = static_cast<std::uint32_t>(width);
            out.complete                = last;
            std::int32_t next_width = !last ? call_span(begin + width, wide) : 0;
            if (wide && L().ramp_next > 0) {
                L().ramp_next = cold_ramp_after(L().ramp_next);
                if (L().ramp_next > 0 && next_width > L().ramp_next) {
                    next_width = L().ramp_next; // the width the next call runs at, and so the rows to prefetch
                } else {
                    L().ramp_next = 0;
                }
            }
            L().ramp_begin = last ? -1 : begin + width;
            const auto t_run0 = Clock::now();
            if (!last && volume_) {
                // The next call's n-gram rows, read on a worker thread while the device runs this one: from
                // now if this call's rows were prefetched, else once read_rows has read them.
                const std::int32_t next = begin + width;
                if (const NextRows* own = prefetched(begin, width)) {
                    start_rows_prefetch(next, next_width, own);
                } else {
                    rows_deferred_ = {next, next_width};
                }
            }
            try {
                run_call(begin, width, wide);
            } catch (...) {
                rows_deferred_.begin = -1;
                throw;
            }
            rows_deferred_.begin = -1; // a call that read no rows starts nothing
            const auto t_run1 = Clock::now();
            // DFlash2 keeps a sliding ring of `window()` tokens; intermediate chunks strictly older
            // than the prompt's trailing window would be overwritten before decode starts.
            if (dflash2_ && (last || remaining - width < dflash2_->window())) {
                dflash2_->commit(L().history, begin, width, width);
            }
            const auto t_df1  = Clock::now();
            const auto t_pre1 = t_df1;
            const bool owns_lease = has_wide_lease() && lease_owner_ == cur_;
            L().state_tokens += static_cast<std::uint32_t>(width);
            skip_passed_captures();
            // A capture group at the end of this call (not the prompt's end, which the first token's
            // commit offers): the Engine captures before the next unit.
            if (!last && L().next_capture < L().captures.size() &&
                L().captures[L().next_capture].frontier == L().state_tokens) {
                L().capture_pending = true;
                out.capture_ready     = true;
            }
            // No promotion while any lease is held, whatever the call's width: a trailing short call
            // would evict residents after lend() recorded the displaced set, which give_back restores.
            const std::size_t promotions =
                !any_lease() && width <= kServedCallColumns ? decode_budget(static_cast<std::uint32_t>(width)) : 0;
            if (last) {
                const bool failed_constraint = sample(begin + width - 1, masks);
                const auto t_sample = Clock::now();
                cache_route_download(device_.stream, width);
                const auto wait = Clock::now();
                device_.synchronize();
                out.timing.device_wait_ns = elapsed_ns(wait);
                const auto t_sync = Clock::now();
                const TokenId token = sampled_token();
                cache_after_round(device_.stream, width, promotions);
                const auto t_cache = Clock::now();
                check_cpu_prefill(); // before anything of the call is kept
                if (owns_lease) { return_lease(); }
                return_vision();
                const auto t_lease = Clock::now();
                apply_vram_target(false);
                // The first token is sampled: the prompt's capture copies its pages now. After the lease's return
                // above, which frees device memory and with it waits for every stream.
                flush_deferred_pages();
                static const bool trace_last = [] {
                    const char* v = std::getenv("NINFER_PREFILL_TRACE");
                    return v != nullptr && v[0] == '1';
                }();
                if (trace_last) {
                    const auto ms = [](Clock::time_point a, Clock::time_point b) {
                        return std::chrono::duration<double, std::milli>(b - a).count();
                    };
                    char buf[320];
                    std::snprintf(buf, sizeof(buf),
                                  "prefill-trace last [%d+%d]: before=%.1fms run_call=%.1fms sample=%.1fms wait=%.1fms "
                                  "cache=%.1fms lease=%.1fms vram=%.1fms total=%.1fms",
                                  begin, width, ms(start, t_run0), ms(t_run0, t_run1), ms(t_run1, t_sample), ms(wait, t_sync),
                                  ms(t_sync, t_cache), ms(t_cache, t_lease), ms(t_lease, Clock::now()), ms(start, Clock::now()));
                    diagnostic(buf);
                }
                pending_token_ = token;
                pending_       = ++transaction_;
                L().phase    = Phase::Pending;
                out.timing.submit_host_ns = elapsed_ns(start) - out.timing.device_wait_ns;
                out.pending.emplace(with_logprobs(ContractAccess::make_pending(this, pending_, handle(), {&pending_token_, 1},
                                                                               out.timing, failed_constraint)));
            } else {
                cache_route_download(device_.stream, width);
                const auto wait = Clock::now();
                device_.synchronize();
                out.timing.device_wait_ns = elapsed_ns(wait);
                const auto t_sync1 = Clock::now();
                cache_after_round(device_.stream, width, promotions);
                check_cpu_prefill();
                apply_vram_target(false);
                out.timing.submit_host_ns = elapsed_ns(start) - out.timing.device_wait_ns;
                static const bool trace = [] {
                    const char* v = std::getenv("NINFER_PREFILL_TRACE");
                    return v != nullptr && v[0] == '1';
                }();
                if (trace) {
                    const auto ms = [](Clock::time_point a, Clock::time_point b) {
                        return std::chrono::duration<double, std::milli>(b - a).count();
                    };
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "prefill-trace [%d+%d]: run_call=%.1fms dflash=%.1fms prefetch=%.1fms wait=%.1fms after=%.1fms total=%.1fms",
                                  begin, width, ms(t_run0, t_run1), ms(t_run1, t_df1), ms(t_df1, t_pre1),
                                  ms(wait, t_sync1), ms(t_sync1, Clock::now()), ms(start, Clock::now()));
                    diagnostic(buf);
                }
            }
            L().prefill_ns += elapsed_ns(start);
            L().permit = false;
            return out;
        } catch (...) {
            if (failed != nullptr) { failed->submit_host_ns += elapsed_ns(start); }
            release_lane();
            throw;
        }
    }

    // ---------------------------------------------------------------- batched prefill
    // --prefill-batch-tokens: several lanes' next prefill calls as one forward (Engine::run_prefill_batch), the way
    // Qwen3.6 batches them. The projections, norms, experts and head run once over every member's columns, so the
    // experts' weights are read once for all of them; each member's PLE and GDN convolution, recurrence, KV, QSA tail,
    // attention and drafter cells run on its own slot (execution::ForwardSegment). Static-route calls only: no
    // streamed (leased) call, images, DFlash2 taps or LoRA. Results match a lone call to rounding (the routes pick
    // kernels by the call's width), as Qwen3.6's batches do.

    // A lane's next prefill call from `begin` on the static route: the chunk, the prompt's end or the next capture
    // group's frontier, whichever comes first (call_span for any lane).
    std::int32_t static_span(const Lane& lane, std::int32_t begin) const noexcept {
        const std::int32_t remaining = static_cast<std::int32_t>(lane.prompt_tokens) - begin;
        std::int32_t width = std::min(plan_.chunk, remaining);
        for (const std::uint32_t split : splits_for(lane, remaining)) {
            if (static_cast<std::int32_t>(split) > begin) {
                width = std::min(width, static_cast<std::int32_t>(split) - begin);
                break;
            }
        }
        return width;
    }

    // Whether a prompt with `remaining` tokens would stream its experts (wide_ready's lease): never batched.
    bool would_stream(std::int32_t remaining) const noexcept {
        return stream_ && plan_.wide_work != 0 && remaining >= kStreamMinColumns &&
               residency_->frames() < ExpertResidency::max_frames(c_);
    }

    std::uint32_t batchable_prefill_tokens(SequenceHandle sequence) const noexcept {
        if (!valid(sequence) || pending_ != 0 || dflash2_ || any_lease()) { return 0; }
        const Lane& lane = lanes_[ContractAccess::lane(sequence)];
        if (lane.phase != Phase::Prefill || lane.capture_pending || !lane.vision_items.empty() || lane.base == nullptr ||
            lane.base->lora >= 0) {
            return 0;
        }
        const auto begin     = static_cast<std::int32_t>(lane.state_tokens);
        const auto remaining = static_cast<std::int32_t>(lane.prompt_tokens) - begin;
        if (remaining <= 0 || would_stream(remaining)) { return 0; } // an exact hit samples alone
        return static_cast<std::uint32_t>(static_span(lane, begin));
    }

    // --prefill-batch-tokens: a prompt whose rest fits one step runs through its capture points and the typed
    // rewrite's execution frontiers, so a burst prefills in one batched step instead of that step and a short one
    // after each split (a thinking-off chat prompt has one two tokens before its end: every prompt took a second step
    // that read every expert's weights for two columns). The captures inside the step are skipped; the prompt's end
    // is still captured. A request resumed at a rewrite frontier then decomposes its recurrent state differently
    // from a cold one, which batching already allows (a batched step matches a lone call only to rounding).
    void set_merge_capture_splits(bool merge) noexcept { merge_capture_splits_ = merge; }
    // A merged step passed these capture groups' frontiers: the next one offered is the first at or after the state.
    void skip_passed_captures() noexcept {
        while (L().next_capture < L().captures.size() && L().captures[L().next_capture].frontier < L().state_tokens) {
            ++L().next_capture;
        }
    }
    std::span<const std::uint32_t> splits_for(const Lane& lane, std::int32_t remaining) const noexcept {
        if (merge_capture_splits_ && remaining <= plan_.chunk) { return {}; }
        return lane.base->splits;
    }

    PrefillBatchProgress advance_prefill_batch(std::span<const SequenceHandle> sequences, runtime::ExecutionTiming* failed) {
        const auto start = Clock::now();
        update_write_gate();
        const std::size_t n = sequences.size();
        if (n < 2 || n > plan_.lanes) { throw std::logic_error("Qwen3.8-Flash-Next: batched prefill membership is invalid"); }
        struct Member {
            std::uint32_t lane;
            std::int32_t begin, width;
            bool last;
        };
        std::array<Member, kMaximumLanes> members{};
        std::int32_t total = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (batchable_prefill_tokens(sequences[i]) == 0) {
                throw std::logic_error("Qwen3.8-Flash-Next: batched prefill of a lane that must prefill alone");
            }
            const std::uint32_t lane = ContractAccess::lane(sequences[i]);
            for (std::size_t j = 0; j < i; ++j) {
                if (members[j].lane == lane) { throw std::logic_error("Qwen3.8-Flash-Next: a lane twice in one batch"); }
            }
            const Lane& l   = lanes_[lane];
            const auto begin = static_cast<std::int32_t>(l.state_tokens);
            const std::int32_t width = static_span(l, begin);
            members[i] = {lane, begin, width, width == static_cast<std::int32_t>(l.prompt_tokens) - begin};
            total += width;
        }
        if (total > plan_.chunk) { throw std::logic_error("Qwen3.8-Flash-Next: a batched prefill wider than the chunk"); }
        // The finished members' segments first, so their logits are the first columns sample_rows reads.
        std::array<std::size_t, kMaximumLanes> order{};
        std::size_t finished = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (members[i].last) { order[finished++] = i; }
        }
        for (std::size_t i = 0, at = finished; i < n; ++i) {
            if (!members[i].last) { order[at++] = i; }
        }
        const nvtx::ScopedRange range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        PrefillBatchProgress out;
        out.members.resize(n);
        try {
            join_gdn_fold();
            const auto& io = plan_.io;
            auto* host     = static_cast<std::byte*>(io_host_.data());
            auto* device   = static_cast<std::byte*>(io_device_.p);
            auto* ids      = reinterpret_cast<std::int32_t*>(host + io.ids);
            auto* pos      = reinterpret_cast<std::int32_t*>(host + io.positions);
            auto* rope     = reinterpret_cast<std::int32_t*>(host + io.rope);
            auto* steer    = reinterpret_cast<std::int32_t*>(host + io.steer);
            auto* blocks   = reinterpret_cast<std::int32_t*>(host + io.rows_block);
            auto* columns  = reinterpret_cast<std::int32_t*>(host + io.logit_columns);
            reinterpret_cast<std::int32_t*>(host + io.lora)[0] = -1;
            std::int32_t column = 0, cells = 0, subchunks = 0;
            for (std::size_t k = 0; k < n; ++k) {
                const Member& m = members[order[k]];
                select_lane(m.lane);
                const std::int32_t selected = L().base->steering;
                for (std::int32_t t = 0; t < m.width; ++t) {
                    ids[column + t]   = L().history[static_cast<std::size_t>(m.begin + t)];
                    pos[column + t]   = m.begin + t;
                    steer[column + t] = selected;
                }
                const auto first = static_cast<std::uint32_t>(m.begin);
                stage_rope(L().rope, first, m.width, std::span<std::int32_t>(rope, 3ULL * total), total, column);
                stage_rope_value(block_start_rope(L().rope, first, c_.qsa.compress_ratio),
                                 std::span<std::int32_t>(blocks + 3 * k, 3), 1, 0);
                columns[k] = column + m.width - 1;
                execution::ForwardSegment& segment = batch_segments_[k];
                segment = {static_cast<std::int32_t>(m.lane), column, m.width,
                           Tensor(device + io.rows_block + 12 * k, DType::I32, {3}), nullptr};
                if (plan_.drafts > 0) {
                    std::int32_t used_cells = 0, used_subchunks = 0;
                    batch_mtp_[k] = mtp_chunk_at(m.begin, m.width, cells, subchunks, used_cells, used_subchunks);
                    cells += used_cells;
                    subchunks += used_subchunks;
                    segment.mtp_chunk = &batch_mtp_[k];
                }
                column += m.width;
            }
            mtp_chunk_.reset();
            call_vision_ = nullptr;
            upload_input_words(total);
            cache_before_round(device_.stream);
            execution::ForwardBatch b = batch(total);
            b.logit_columns = Tensor(device + io.logit_columns, DType::I32, {static_cast<std::int32_t>(n)});
            b.segments      = std::span<const execution::ForwardSegment>(batch_segments_.data(), n);
            b.cpu_share     = false;
            forward_->set_prefill_cpu_all(false);
            cpu_error_word_.skip();
            const std::uint32_t split = forward_->rows_layer();
            forward_->run_front(b, split);
            // Every member's n-gram rows at its columns, read while the front runs, then one upload.
            std::size_t row_bytes = 0;
            for (std::size_t k = 0; k < n; ++k) {
                const Member& m = members[order[k]];
                select_lane(m.lane);
                row_bytes += read_rows(m.begin, m.width, batch_segments_[k].column);
            }
            upload_pinned(device + io.ngram, host + io.ngram, row_bytes, device_.stream);
            Tensor logits32(logits32_.data, DType::FP32, {vocab_, static_cast<std::int32_t>(n)});
            Tensor logits16(logits16_.data, DType::BF16, {vocab_, static_cast<std::int32_t>(n)});
            forward_->run_back(b, split, logits32);
            ops::cast_fp32_to_bf16(logits32, logits16, device_.stream);
            std::array<std::uint32_t, kMaximumLanes> done_lanes{};
            std::array<SequenceHandle, kMaximumLanes> done_rows{};
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t i = order[k];
                CUDA_CHECK(cudaMemcpyAsync(lane_logits_ptr(members[i].lane),
                                           static_cast<const std::byte*>(logits16_.data) + 2ULL * static_cast<std::size_t>(vocab_) * k,
                                           2ULL * c_.vocab_size, cudaMemcpyDeviceToDevice, device_.stream));
                lanes_[members[i].lane].state_tokens += static_cast<std::uint32_t>(members[i].width);
                if (k < finished) {
                    done_lanes[k] = members[i].lane;
                    done_rows[k]  = sequences[i];
                }
            }
            std::array<bool, kMaximumLanes> constraint_failed{};
            if (finished > 0) { sample_rows({done_lanes.data(), finished}, nullptr, constraint_failed); }
            cache_route_download(device_.stream, total);
            const auto wait = Clock::now();
            device_.synchronize();
            runtime::ExecutionTiming timing;
            timing.device_wait_ns = elapsed_ns(wait);
            std::array<TokenId, kMaximumLanes> tokens{};
            for (std::size_t k = 0; k < finished; ++k) { tokens[k] = sampled_token(k); }
            if (finished > 0) { flush_deferred_pages(); } // a member's first token is out (as the last call of one lane)
            cache_after_round(device_.stream, total, 0); // promotions wait for decode (a prefill-width call)
            check_cpu_prefill();
            apply_vram_target(false);
            timing.submit_host_ns = elapsed_ns(start) - timing.device_wait_ns;
            for (std::size_t i = 0; i < n; ++i) {
                const Member& m = members[i];
                select_lane(m.lane);
                skip_passed_captures();
                PrefillProgress& progress        = out.members[i];
                progress.summary                 = L().begin;
                progress.processed_prompt_tokens = static_cast<std::uint32_t>(m.width);
                progress.complete                = m.last;
                progress.timing                  = timing;
                if (!m.last && L().next_capture < L().captures.size() &&
                    L().captures[L().next_capture].frontier == L().state_tokens) {
                    L().capture_pending    = true;
                    progress.capture_ready = true;
                }
                L().prefill_ns += elapsed_ns(start);
                L().permit = false;
                if (m.last) { L().phase = Phase::Pending; }
            }
            if (finished == 1) {
                select_lane(done_lanes[0]);
                pending_token_ = tokens[0];
                pending_       = ++transaction_;
                out.pending.emplace(with_logprobs(ContractAccess::make_pending(this, pending_, done_rows[0], {&pending_token_, 1},
                                                                               timing, constraint_failed[0])));
            } else if (finished > 1) {
                for (std::size_t k = 0; k < finished; ++k) {
                    round_tokens_[k]    = tokens[k];
                    round_catch_up_[k]  = false;
                }
                pending_ = ++transaction_;
                out.pending.emplace(with_logprobs(ContractAccess::make_rows(this, pending_, {done_rows.data(), finished},
                                                                            {round_tokens_.data(), finished}, timing,
                                                                            {constraint_failed.data(), finished})));
            }
            ++batched_prefills_;
            return out;
        } catch (...) {
            if (failed != nullptr) { failed->submit_host_ns += elapsed_ns(start); }
            for (std::size_t i = 0; i < n; ++i) {
                select_lane(members[i].lane);
                release_lane();
            }
            throw;
        }
    }

    PendingBatch decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming* failed, runtime::TokenMaskProvider* masks) {
        const auto start = Clock::now();
        if (sequences.empty() || sequences.size() != budgets.size() || sequences.size() > plan_.lanes) {
            throw std::invalid_argument("Qwen3.8-Flash-Next: a decode round has one row per lane");
        }
        if (pending_ != 0) { throw std::logic_error("Qwen3.8-Flash-Next: decode with a pending batch open"); }
        update_write_gate(); // a lane whose prompt is done no longer holds the background writes
        for (std::size_t row = 0; row < sequences.size(); ++row) {
            require_sequence(sequences[row]);
            const Lane& lane = lanes_[ContractAccess::lane(sequences[row])];
            for (std::size_t other = 0; other < row; ++other) {
                if (ContractAccess::lane(sequences[other]) == ContractAccess::lane(sequences[row])) {
                    throw std::logic_error("Qwen3.8-Flash-Next: a lane appears twice in a decode round");
                }
            }
            if (lane.phase != Phase::Decode || lane.history.size() != lane.state_tokens + 1ULL) {
                throw std::logic_error("Qwen3.8-Flash-Next: decode row is not at a committed frontier");
            }
        }
        // Several rows: a batched MTP verification round when every row is eligible for one
        // (try_speculate_rows, docs/maintainer/mtp-multi-row-lanes-design.md), else a plain round
        // (MTP drafts only when one row decodes otherwise: docs/maintainer/flash-next-lanes-spike.md).
        // One row runs the single-sequence round below.
        if (sequences.size() > 1) {
            join_gdn_fold();
            if (auto speculative = try_speculate_rows(sequences, budgets, masks, start)) { return std::move(*speculative); }
            return decode_rows(sequences, failed, masks, start);
        }
        const nvtx::ScopedRange range(nvtx::Name::DecodeOrdinaryRound, nvtx::Category::Decode);
        try {
            // The positions this round may write (a verification's drafts too) are the lane's first. A
            // round drafts at most one token fewer than the request may still emit
            // (generated_tokens_remaining), so the width is bounded by that budget too.
            grow_extent(decode_round_needs(L().state_tokens,
                                           round_width(static_cast<std::uint32_t>(plan_.max_width),
                                                       budgets[0].generated_tokens_remaining),
                                           L().max_extent));
            // With the MTP drafter, a verification round when the policy drafts.
            if (auto speculative = try_speculate(sequences[0], budgets[0], masks, start)) { return std::move(*speculative); }
            if (plan_.drafts > 0) {
                // A plain round keeps the drafter current: its pending cell first, the round's cell at
                // commit.
                mtp_write_pending();
                plain_round_ = L().mtp_live;
                ++L().speculative.fallback_steps;
            }
            const std::int32_t position = static_cast<std::int32_t>(L().state_tokens);
            // The layers before the PLE layer run while the host reads the round's n-gram rows from
            // the volume; the rest of the forward follows their upload (--ngram-flag-wait: in the
            // same graph, behind the flag the host raises once the rows are in the pinned block).
            upload_inputs(position, 1);
            cache_before_round(device_.stream);
            join_gdn_fold(); // the front reads and writes the recurrent state
            if (rows_in_graph(G().front_runs > 0 && G().back_runs > 0)) {
                run_decode_round();
                const nvtx::ScopedRange rows(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode);
                gather_rows(position, 1);
            } else {
                run_decode(Part::Front);
                {
                    const nvtx::ScopedRange rows(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode);
                    upload_rows(position, 1);
                }
                run_decode(Part::Back);
            }
            L().state_tokens += 1;
            const bool failed_constraint = sample(position, masks);
            cache_route_download(device_.stream, 1);
            const auto wait = Clock::now();
            {
                const nvtx::ScopedRange waiting(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Decode);
                device_.synchronize();
            }
            check_ngram_flag(); // before anything reads the round's outputs
            runtime::ExecutionTiming timing;
            timing.device_wait_ns = elapsed_ns(wait);
            pending_token_        = sampled_token();
            deferred_             = true; // the round's cache update runs at commit
            pending_              = ++transaction_;
            L().phase           = Phase::Pending;
            timing.submit_host_ns = elapsed_ns(start) - timing.device_wait_ns;
            L().decode_ns += elapsed_ns(start);
            ++decode_rounds_;
            return with_logprobs(ContractAccess::make_pending(this, pending_, sequences[0], {&pending_token_, 1}, timing,
                                                              failed_constraint));
        } catch (...) {
            if (failed != nullptr) { failed->submit_host_ns += elapsed_ns(start); }
            release_lane();
            throw;
        }
    }

    // The forced tokens of each row, one lane after another (each runs as its own call over its
    // lane's state).
    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                           std::uint32_t stride, runtime::ExecutionTiming* failed) {
        if (sequences.empty() || sequences.size() > plan_.lanes || stride == 0 ||
            tokens.size() != static_cast<std::size_t>(stride) * sequences.size()) {
            throw std::invalid_argument("Qwen3.8-Flash-Next: forced tokens do not match their rows");
        }
        runtime::ExecutionTiming total;
        for (std::size_t row = 0; row < sequences.size(); ++row) {
            const auto timing = append_forced_one(sequences[row], tokens.subspan(row * stride, stride), stride, failed);
            total.submit_host_ns += timing.submit_host_ns;
        }
        return total;
    }

    runtime::ExecutionTiming append_forced_one(SequenceHandle sequence, std::span<const TokenId> tokens,
                                               std::uint32_t stride, runtime::ExecutionTiming* failed) {
        const auto start = Clock::now();
        require_sequence(sequence);
        if (L().phase != Phase::Decode || pending_ != 0 || L().history.size() != L().state_tokens + 1ULL ||
            L().state_tokens + stride > options_.max_context) {
            throw std::logic_error("Qwen3.8-Flash-Next: forced tokens on a lane that is not at a committed frontier");
        }
        for (const TokenId token : tokens) {
            if (token < 0 || token >= plan_.token_domain) { throw std::invalid_argument("forced token outside the domain"); }
        }
        try {
            join_gdn_fold();
            grow_extent(L().state_tokens + stride);
            // The model reads the pending input token and every forced token but the last, which
            // becomes the next decode input.
            L().history.insert(L().history.end(), tokens.begin(), tokens.end());
            if (L().sampling.token_counts != nullptr) {
                upload_pinned_words(tokens);
                Tensor ids(io_device_.p, DType::I32, {static_cast<std::int32_t>(stride)});
                Tensor counts = lane_counts(cur_);
                ops::increment_token_counts(ids, counts, device_.stream);
                device_.synchronize(); // the staging below rewrites the pinned block the upload reads
            }
            std::int32_t begin = static_cast<std::int32_t>(L().state_tokens);
            const std::int32_t end = begin + static_cast<std::int32_t>(stride);
            while (begin < end) {
                const std::int32_t width = std::min(plan_.chunk, end - begin);
                run_call(begin, width, false);
                if (dflash2_) { dflash2_->commit(L().history, begin, width, width); }
                cache_route_download(device_.stream, width);
                device_.synchronize();
                cache_after_round(device_.stream, width, kDecodePromotionsPerLayer);
                check_cpu_prefill();
                L().state_tokens += static_cast<std::uint32_t>(width);
                begin += width;
            }
            apply_vram_target(false);
            L().permit = false;
            runtime::ExecutionTiming timing;
            timing.submit_host_ns = elapsed_ns(start);
            L().decode_ns += timing.submit_host_ns;
            return timing;
        } catch (...) {
            if (failed != nullptr) { failed->submit_host_ns += elapsed_ns(start); }
            release_lane();
            throw;
        }
    }

    CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions) {
        const auto start = Clock::now();
        if (ContractAccess::owner(pending) != this || ContractAccess::transaction(pending) != pending_ || pending_ == 0) {
            throw std::logic_error("Qwen3.8-Flash-Next: commit of a foreign or stale pending batch");
        }
        const auto rows = ContractAccess::rows(pending);
        if (rows.empty() || rows.size() != decisions.size()) {
            throw std::logic_error("Qwen3.8-Flash-Next: commit decisions are not row aligned");
        }
        for (const auto& row : rows) {
            if (!valid(row)) { throw std::logic_error("Qwen3.8-Flash-Next: commit decisions are not row aligned"); }
        }
        join_gdn_fold(); // none in flight after a decode round, which joined; kept for the rule
        if (rows.size() > 1) {
            std::array<bool, kMaximumLanes> constraint{};
            for (std::size_t row = 0; row < rows.size(); ++row) { constraint[row] = pending.constraint_failed(row); }
            std::array<SequenceHandle, kMaximumLanes> handles{};
            std::copy(rows.begin(), rows.end(), handles.begin());
            const std::size_t count   = rows.size();
            const bool speculative_rows = ContractAccess::speculative(pending);
            ContractAccess::consume(pending);
            pending_ = 0;
            if (speculative_rows) { return commit_speculative_rows({handles.data(), count}, decisions, constraint, start); }
            return commit_rows({handles.data(), count}, decisions, constraint, start);
        }
        select_lane(ContractAccess::lane(rows[0]));
        const auto& d = decisions[0];
        const bool constraint_failed = pending.constraint_failed(0);
        ContractAccess::consume(pending);
        pending_ = 0;
        if (round_width_ > 1) {
            CommitResult out        = commit_verified(d, constraint_failed);
            L().permit            = false;
            out.timing.post_host_ns = elapsed_ns(start);
            return out;
        }
        const bool catch_up = plain_round_;
        plain_round_        = false;
        CommitResult out;
        out.row_count = 1;
        if (d.cancelled || d.failed) {
            if ((d.cancelled && d.failed) || (!d.cancelled && d.failed != constraint_failed) || d.accepted_tokens != 0 ||
                !d.terminal) {
                release_lane();
                throw std::logic_error("Qwen3.8-Flash-Next: pending decision is invalid");
            }
            out.rows[0].timings     = timings();
            out.rows[0].speculative = speculative_stats();
            out.rows[0].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                               : runtime::CommitDisposition::CancelledReleased;
            settle_round();
            release_lane();
            settle_idle(); // a cancelled or failed request gets the idle reconciliation a finished one does
        } else {
            if (d.accepted_tokens != 1) {
                release_lane();
                throw std::logic_error("Qwen3.8-Flash-Next: a row commits exactly one token");
            }
            const bool first = L().history.size() == L().prompt_tokens;
            if (first) {
                L().first_token_seconds = std::chrono::duration<double>(Clock::now() - L().admitted).count();
                L().cache_at_decode     = cache_stats();
                L().ngram_at_decode     = ngram_counters();
            }
            L().history.push_back(pending_token_);
            // The drafter's cell of the round's position, from its exported residual.
            if (catch_up) { mtp_catch_up(static_cast<std::int32_t>(L().state_tokens) - 1, 1); }
            // DFlash2 the same: only a plain round ran a one-column forward whose taps are this position's. The first
            // token after a prefill (committed with its chunks) or an exact cache hit (no forward at all) has none; a
            // hit on the prompt the drafter just followed rewinds onto it instead.
            if (dflash2_) {
                if (catch_up) {
                    dflash2_->commit(L().history, static_cast<std::int32_t>(L().state_tokens) - 1, 1, 1);
                } else {
                    dflash2_->resume(L().history);
                }
            }
            L().phase = d.terminal ? Phase::Finishable : Phase::Decode;
            out.rows[0].disposition = d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
            // The prompt's last capture group is offered once its first token is committed (the
            // Qwen3.5 Program's Begin commit): the state is the prompt's, decode has not moved it.
            if (first && !d.terminal && L().next_capture < L().captures.size() &&
                L().captures[L().next_capture].frontier == L().prompt_tokens) {
                L().capture_pending = true;
                out.capture_ready[0]  = true;
            }
            out.rows[0].timings     = timings();
            out.rows[0].speculative = speculative_stats();
            out.rows[0].speculative_counters = speculative_counters();
            settle_round();
        }
        L().permit           = false;
        out.timing.post_host_ns = elapsed_ns(start);
        return out;
    }

    DiscardResult discard(PendingBatch&& pending) noexcept {
        DiscardResult out;
        if (ContractAccess::owner(pending) != this || ContractAccess::transaction(pending) != pending_) { return out; }
        const auto rows = ContractAccess::rows(pending);
        out.row_count   = rows.size();
        std::array<std::uint32_t, kMaximumLanes> lanes{};
        for (std::size_t row = 0; row < rows.size(); ++row) { lanes[row] = ContractAccess::lane(rows[row]); }
        const std::size_t count      = rows.size();
        const bool speculative_rows  = count > 1 && ContractAccess::speculative(pending);
        ContractAccess::consume(pending);
        pending_     = 0;
        settle_gdn_fold();
        // The round ran on the device: settle its cache update before the lanes go, as a commit
        // would. A speculative multi-row round columned B * round_width_ (not just B, which is only
        // right for a plain one-token-per-row round); using B alone here undercounted an aborted
        // rows-verify round's resource/cache accounting (codepulse, PR #451).
        try {
            const std::int32_t columns = speculative_rows ? static_cast<std::int32_t>(count) * round_width_
                                        : count > 1       ? static_cast<std::int32_t>(count)
                                                           : round_width_;
            settle_round(columns, 0);
        } catch (...) { deferred_ = false; }
        deferred_    = false;
        round_width_ = 1;
        plain_round_ = false;
        for (std::size_t row = 0; row < count; ++row) {
            select_lane(lanes[row]);
            release_lane();
        }
        settle_idle();
        out.status = runtime::ConsumeStatus::Consumed;
        return out;
    }

    FinishResult finish(SequenceHandle sequence) noexcept {
        FinishResult out;
        try {
            if (!valid(sequence)) { return out; }
            select_lane(ContractAccess::lane(sequence));
            if (L().phase != Phase::Finishable || pending_ != 0) { return out; }
            settle_gdn_fold(); // the endpoint capture reads the state
            out.timings     = timings();
            out.speculative = speculative_stats();
            out.checkpoint  = capture_endpoint();
            report_request();
            // Resident resume: the lane's state is the endpoint's until something rebinds it.
            if (out.checkpoint && resident_enabled()) {
                parked_[cur_].park(*out.checkpoint, L().pages, L().state_tokens,
                                   static_cast<std::uint32_t>(kPagedKVPageSize));
            }
            release_lane();
            apply_vram_target(true);
            maintain_expert_state();
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {}
        return out;
    }

    AbortResult abort(SequenceHandle sequence) noexcept {
        AbortResult out;
        try {
            if (!valid(sequence) || pending_ != 0) { return out; }
            select_lane(ContractAccess::lane(sequence));
            out.timings     = timings();
            out.speculative = speculative_stats();
            settle_gdn_fold();
            device_.synchronize();
            release_lane();
            apply_vram_target(true);
            maintain_expert_state();
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {}
        return out;
    }

    // Between requests, after the lane is gone: the idle VRAM target and the periodic expert state.
    void settle_idle() noexcept {
        try {
            apply_vram_target(true);
            maintain_expert_state();
        } catch (...) {}
    }

    void fail_all_cleanup() noexcept {
        settle_gdn_fold();
        (void)device_.synchronize_status();
        abandon_capture();
        tx_          = Tx::None;
        pending_     = 0;
        deferred_    = false;
        round_width_ = 1;
        plain_round_ = false;
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            select_lane(lane);
            release_lane();
            parked_[lane].clear(); // a failed unit may have written any lane's state
        }
        select_lane(0);
    }

    bool has_context_transaction() const noexcept { return tx_ != Tx::None; }

    PhysicalUsageSnapshot usage() const noexcept {
        PhysicalUsageSnapshot out;
        out.capacity.state_slots   = plan_.lanes;
        out.capacity.main_kv_pages = plan_.pool_pages;
        std::size_t reserved       = 0;
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            const Lane& ln = lanes_[lane];
            if (ln.phase == Phase::Free) { continue; }
            ++out.occupied.state_slots;
            out.occupied.main_kv_pages += (ln.extent + kPagedKVPageSize - 1) / kPagedKVPageSize;
            reserved += ln.reserved.size() + ln.endpoint.size();
        }
        if (cache_) {
            // One Host backing: reserved slabs and the lanes' mirrors are occupied as well.
            out.capacity.host_bytes      = cache_->capacity_bytes();
            out.occupied.host_bytes      = cache_->occupied_bytes();
            out.host_reserved_bytes      = reserved * cache_->slab_bytes();
            out.host_peak_occupied_bytes = cache_->peak_bytes();
            const auto split             = host_split();
            out.host_state_slots         = split.first;
            out.host_kv_bytes            = split.second;
        }
        return out;
    }

    // ---------------------------------------------------------------- context cache queries
    bool valid_checkpoint(CheckpointHandle handle) const noexcept { return cache_ && cache_->valid(handle); }

    bool release_checkpoint(CheckpointHandle handle) noexcept { return cache_ && cache_->erase(handle); }

    const HostCheckpoint& record(CheckpointHandle handle) const {
        if (!cache_) { throw std::logic_error("Qwen3.8-Flash-Next: the context cache is off"); }
        return cache_->at(handle);
    }

    qwen3_5::PrefixShortlistKey checkpoint_key(CheckpointHandle handle, std::uint32_t frontier) const {
        const auto& r = record(handle);
        if (frontier == 0 || frontier > r.frontier) { throw std::logic_error("checkpoint key is outside coverage"); }
        return {r.identity->digests.at(frontier), frontier, r.identity_tag};
    }

    runtime::ContextResourceUsage checkpoint_footprint(std::span<const CheckpointHandle> handles) const {
        if (handles.empty()) { return {}; }
        return {.host_bytes = cache_ ? cache_->footprint_bytes(handles) : 0};
    }

    CheckpointMetadata checkpoint_metadata(CheckpointHandle handle) const {
        const auto& r = record(handle);
        return {.frontier = r.frontier, .role = r.role, .leased = cache_->pinned(handle)};
    }

    CheckpointSummary checkpoint_summary(CheckpointHandle handle) const {
        const auto& r = record(handle);
        CheckpointSummary out{.key      = checkpoint_key(handle, r.frontier),
                              .frontier = r.frontier,
                              .role     = r.role,
                              .leased   = cache_->pinned(handle)};
        out.evictable_resources.host_bytes = cache_->released_bytes({&handle, 1});
        return out;
    }

    // Resident resume applies (ProgramOptions::resident_resume): one lane, so nothing but its own next
    // binding can write its state or its pages, and a context cache to name the parked state with.
    bool resident_enabled() const noexcept { return options_.resident_resume && plan_.lanes == 1 && cache_ != nullptr; }

    // Exact reuse: the checkpoint's tokens are a prefix of the prompt (digests first, then tokens,
    // three-axis positions and media items), under the same Program configuration.
    bool matches(CheckpointHandle handle, const BasePlanImpl& base) const {
        if (!cache_ || !base.reuse || !cache_->valid(handle)) { return false; }
        const auto& r = cache_->at(handle);
        if (r.frontier > base.summary.prompt_tokens || r.identity_tag != base.identity_tag ||
            r.identity->digests.at(r.frontier) != base.identity->digests.at(r.frontier)) {
            return false;
        }
        if (r.identity == base.identity) { return true; }
        const auto count = static_cast<std::ptrdiff_t>(r.frontier);
        return std::equal(r.identity->ledger.begin(), r.identity->ledger.begin() + count, base.identity->ledger.begin()) &&
               r.identity->prefix_identity.prefix_equals(base.identity->prefix_identity, r.frontier);
    }

    bool checkpoint_matches(CheckpointHandle handle, const RequestBasePlan& plan) const {
        return plan.impl_ && matches(handle, *plan.impl_);
    }

    std::uint32_t checkpoint_recovery_frontier(CheckpointHandle retained, const RequestBasePlan& plan,
                                               std::uint32_t target) const {
        if (!valid_checkpoint(retained) || cache_->at(retained).frontier > target || !checkpoint_matches(retained, plan)) {
            return 0;
        }
        return cache_->at(retained).frontier;
    }

    std::uint64_t checkpoint_recovery_loss(std::span<const CheckpointHandle> removed,
                                           std::span<const CheckpointHandle> surviving) const {
        return cache_ ? cache_->recovery_loss(removed, surviving) : 0;
    }

    qwen3_5::PreparedRecoveryLoss
    prepare_checkpoint_recovery_loss(std::span<const CheckpointHandle> retained) const {
        if (!cache_) {
            return [](std::span<const CheckpointHandle>, std::span<const CheckpointHandle>) {
                return std::uint64_t{0};
            };
        }
        return cache_->prepare_recovery_loss(retained);
    }

    std::size_t host_bytes_released(std::span<const CheckpointHandle> handles) const {
        return cache_ ? cache_->released_bytes(handles) : 0;
    }

    std::size_t release_redundant_host(std::optional<SequenceHandle> pending_backup) {
        if (!cache_) { return 0; }
        flush_deferred_pages(); // their slabs are held until the copies are issued
        const std::size_t before = cache_->occupied_bytes();
        // A page only mirrors hold (its checkpoints are gone) has as many references as mirrors
        // listing it; any more and a checkpoint still holds it, so dropping it frees nothing.
        std::unordered_map<std::uint32_t, std::uint32_t> mirrored;
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            for (const std::uint32_t slab : lanes_[lane].mirror) { ++mirrored[slab]; }
        }
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            auto& mirror = lanes_[lane].mirror;
            if (mirror.empty()) { continue; }
            // The lane a pending backup protects keeps its references.
            if (pending_backup && valid(*pending_backup) && ContractAccess::lane(*pending_backup) == lane) { continue; }
            // The mirror is the lane's leading pages, so it keeps the pages below the first one no
            // checkpoint holds: those still save the next capture their copies (an endpoint past a
            // 100K-token loop would otherwise copy all of it again, 1.6 GiB on Flash-Next).
            const auto first = std::find_if(mirror.begin(), mirror.end(), [&](std::uint32_t slab) {
                return cache_->references(slab) <= mirrored[slab];
            });
            if (first == mirror.end()) { continue; }
            // Each dropped reference leaves the count, so a later lane sharing a page a checkpoint
            // still holds sees that holder (references then still exceed the mirrors listing it).
            for (auto it = first; it != mirror.end(); ++it) { --mirrored[*it]; }
            cache_->release(std::span<const std::uint32_t>(&*first, static_cast<std::size_t>(mirror.end() - first)));
            mirror.erase(first, mirror.end());
        }
        return before - cache_->occupied_bytes();
    }

    // Program::endpoint_need: capture_endpoint()'s conditions and slab count, read without
    // selecting the lane.
    std::optional<Program::EndpointNeed> endpoint_need(SequenceHandle sequence) const {
        if (!cache_ || pending_ != 0 || !valid(sequence)) { return std::nullopt; }
        const Lane& lane = lanes_[ContractAccess::lane(sequence)];
        if (lane.phase != Phase::Finishable || !lane.base || !lane.base->reuse || lane.state_tokens == 0 ||
            lane.state_tokens <= lane.captured || lane.state_tokens < lane.prompt_tokens) {
            return std::nullopt;
        }
        const std::uint32_t need     = capture_slabs(lane, lane.state_tokens);
        const std::uint32_t reserved = std::min<std::uint32_t>(need, static_cast<std::uint32_t>(lane.endpoint.size()));
        return Program::EndpointNeed{.frontier   = lane.state_tokens,
                                     .host_bytes = static_cast<std::size_t>(need - reserved) * cache_->slab_bytes()};
    }

    // Program::endpoint_room_victims: of `points` (the request's continuation owner's points the
    // Engine may erase), those the lane's endpoint supersedes, to erase so `shortage` more Host bytes
    // come free (plan_endpoint_room's order and minimal set), or none when they cannot free enough.
    // Superseded: an unpinned prefix of the prompt below its end, when the template replays this
    // turn verbatim in the next one (not a TurnClosure rewrite), so the next turn resumes from the
    // endpoint and these points only serve a retry or an edit. A point at the prompt's end stays: it
    // alone serves an exact repeat of this prompt (a raw prompt's input-replay point).
    std::vector<CheckpointHandle> endpoint_room_victims(SequenceHandle sequence, std::span<const CheckpointHandle> points,
                                                        std::size_t shortage) {
        if (!cache_ || pending_ != 0 || shortage == 0 || !valid(sequence)) { return {}; }
        Lane& lane = lanes_[ContractAccess::lane(sequence)];
        if (lane.phase != Phase::Finishable || !lane.base || !lane.base->reuse || lane.base->turn_closure) { return {}; }
        std::vector<EndpointRoomCandidate<CheckpointHandle>> candidates;
        for (const auto handle : points) {
            if (!cache_->valid(handle) || cache_->pinned(handle) || !matches(handle, *lane.base)) { continue; }
            const std::uint32_t frontier = cache_->at(handle).frontier;
            if (frontier >= lane.prompt_tokens) { continue; }
            candidates.push_back({.handle = handle, .frontier = frontier});
        }
        auto out = plan_endpoint_room(std::move(candidates), shortage, [this](std::span<const CheckpointHandle> set) {
            return cache_->released_bytes(set);
        });
        lane.endpoint_room_points = static_cast<std::uint32_t>(out.size());
        lane.endpoint_room_bytes  = out.empty() ? 0 : cache_->released_bytes(out);
        return out;
    }

    // The prefill cost of prompt positions [begin, end): its tokens and calls (the wide route's
    // kWideChunk-token calls from `begin`, which is how a resumed prefill runs) and the images it
    // encodes again (any image with a token at or after `begin`: plan_lane_vision's set).
    runtime::PrefillWork work_between(const BasePlanImpl& base, std::uint32_t begin, std::uint32_t end) const {
        return prefill_work_between(begin, end, static_cast<std::uint32_t>(std::max(plan_.chunk, wide_call())),
                                    base.media);
    }

    std::vector<ContextRelease> plan_releases(std::span<const CheckpointHandle> allowed,
                                              std::span<const CheckpointHandle> excluded,
                                              runtime::ContextResourceUsage shortage) const {
        std::vector<ContextRelease> out;
        if (!cache_ || tx_ != Tx::None || shortage.host_bytes == 0) { return out; }
        std::vector<CheckpointHandle> eligible;
        for (const auto handle : allowed) {
            if (std::find(excluded.begin(), excluded.end(), handle) == excluded.end()) { eligible.push_back(handle); }
        }
        for (auto& set : cache_->release_sets(eligible)) {
            const std::size_t bytes = cache_->released_bytes(set);
            if (bytes == 0) { continue; }
            out.push_back(ContextRelease{.sources = std::move(set), .released = {.host_bytes = bytes}});
        }
        return out;
    }

    ContextReclaimPlan plan_reclaim(std::span<const CheckpointHandle> allowed, std::span<const CheckpointHandle> excluded,
                                    runtime::ContextResourceUsage shortage) const {
        ContextReclaimPlan out;
        out.owner_    = this;
        out.releases  = plan_releases(allowed, excluded, shortage);
        return out;
    }

    // ---------------------------------------------------------------- capture
    bool capture_is_input(SequenceHandle sequence) {
        require_sequence(sequence);
        if (L().next_capture >= L().captures.size()) { return false; }
        const auto& group = L().captures[L().next_capture];
        return std::find(group.roles.begin(), group.roles.end(), runtime::CheckpointRole::InputReplay) != group.roles.end() &&
               (L().capture_pending || (L().permit && group.frontier <= L().permit_frontier));
    }

    // Reserves the Host slabs of the next capture group the reserved unit reaches (the Qwen3.5
    // Program's prepare_capture): the pages past the lane's mirror and a state image; for the
    // prompt's last group also an endpoint's image and the pages from the group to up to
    // kEndpointReserveTokens generated tokens, which finish() uses (best effort: the capture alone is
    // reserved when both do not fit). A chat prompt's last group sits a few tokens before its end
    // (the end of the last message, before the generation prompt), so "last" is the deepest group
    // within kEndpointReserveTokens of the end. Only a group at the prompt's end asks the Engine to
    // evict for the endpoint too; for the others the endpoint's room comes from free slabs here, or
    // at finish (Program::endpoint_room_victims and the Engine's make_endpoint_room).
    std::optional<CapturePreparation> prepare_capture(SequenceHandle sequence) {
        require_sequence(sequence);
        if (!cache_ || !L().permit) { return std::nullopt; }
        while (L().next_capture < L().captures.size() && !L().capture_pending &&
               L().captures[L().next_capture].frontier <= L().state_tokens) {
            ++L().next_capture;
        }
        if (L().next_capture >= L().captures.size()) { return std::nullopt; }
        const std::uint32_t frontier = L().captures[L().next_capture].frontier;
        if (!L().reserved.empty() && L().reserved_frontier == frontier) {
            return CapturePreparation{.frontier = frontier, .reserved = true};
        }
        if (frontier > L().permit_frontier && !L().capture_pending) { return std::nullopt; }
        release_reservation();
        const std::uint32_t need  = capture_slabs(frontier);
        const bool at_end         = frontier == L().prompt_tokens;
        const bool last           = L().next_capture + 1 == L().captures.size() &&
                          L().prompt_tokens - frontier <= kEndpointReserveTokens;
        const std::uint32_t extra = at_end || last ? endpoint_reserve_slabs(frontier) : 0;
        for (const std::uint32_t count : {need + extra, need}) {
            if (auto slabs = cache_->allocate(count)) {
                L().reserved          = std::move(*slabs);
                L().reserved_frontier = frontier;
                return CapturePreparation{.frontier = frontier, .reserved = true};
            }
        }
        CapturePreparation out{.frontier = frontier};
        // Ask for the capture and the endpoint when the tier could hold both, else the capture.
        std::uint32_t ask = at_end && need + extra <= cache_->capacity_slabs() ? need + extra : need;
        if (ask > cache_->capacity_slabs()) { return out; } // never fits: the Engine skips it
        out.host_bytes            = static_cast<std::size_t>(ask) * cache_->slab_bytes();
        out.shortage.host_bytes   = static_cast<std::size_t>(ask - std::min(ask, cache_->free_slabs())) * cache_->slab_bytes();
        return out;
    }

    void skip_capture(SequenceHandle sequence) {
        require_sequence(sequence);
        release_reservation();
        if (!L().capture_pending) {
            if (L().next_capture < L().captures.size()) { ++L().next_capture; }
            return;
        }
        L().capture_pending = false;
        ++L().next_capture;
    }

    bool reclaim_capture_reservation(runtime::ContextResourceUsage shortage) {
        if (!cache_ || !shortage.host_bytes) { return false; }
        bool any = false;
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            Lane& ln = lanes_[lane];
            if (ln.reserved.empty() && ln.endpoint.empty()) { continue; }
            any = true;
            cache_->release(ln.reserved);
            ln.reserved.clear();
            ln.reserved_frontier = 0;
            cache_->release(ln.endpoint);
            ln.endpoint.clear();
        }
        return any;
    }

    // Captures the offered group at the lane's frontier into its reserved slabs (or free ones) and
    // opens the context transaction that publishes it (poll_context).
    bool start_capture(SequenceHandle sequence) {
        const HostRange range("qwen4.capture");
        if (tx_ != Tx::None || pending_ != 0 || !cache_ || cache_poisoned_) { return false; }
        require_sequence(sequence);
        if (!L().capture_pending || L().next_capture >= L().captures.size()) { return false; }
        const auto group = L().captures[L().next_capture];
        if (group.frontier != L().state_tokens || group.roles.empty()) { return false; }
        const std::uint32_t need = capture_slabs(group.frontier);
        // From here the capture's slabs are owned by `slabs` until a published record holds them:
        // any throw below releases them (and insert_group rolls back a partial publication).
        SlabRefs slabs(*cache_);
        if (L().reserved_frontier == group.frontier && L().reserved.size() >= need) {
            // The capture's part; what is left was reserved for the endpoint. Room first, so the
            // hand-over itself cannot throw halfway.
            slabs.reserve(need);
            L().endpoint.reserve(L().endpoint.size() + (L().reserved.size() - need));
            for (std::uint32_t i = 0; i < need; ++i) { slabs.adopt(L().reserved[i]); }
            L().endpoint.insert(L().endpoint.end(), L().reserved.begin() + need, L().reserved.end());
            L().reserved.clear();
            L().reserved_frontier = 0;
        } else {
            release_reservation();
            auto got = cache_->allocate(need);
            if (!got) { return false; }
            slabs = SlabRefs(*cache_, std::move(*got));
        }
        const auto start = Clock::now();
        std::optional<HostCheckpoint> captured;
        try {
            join_gdn_fold(); // the capture copies the lane's state
            captured = capture_record(std::move(slabs), true);
        } catch (const std::system_error& error) {
            // The tier could not store the bytes (an NVMe tier's I/O failure, a full disk): the
            // Engine skips the group, and a later request prefills what this checkpoint would have
            // saved.
            diagnostic(std::string("context cache: a capture failed (") + error.what() + "); skipped");
            return false;
        }
        auto r           = std::move(*captured);
        r.identity       = L().base->identity;
        captured_        = cache_->insert_group(std::move(r), group.roles);
        tx_              = Tx::Capture; // the transaction owns captured_ from here (abandon_capture)
        tx_lane_         = cur_;
        L().captured   = std::max(L().captured, group.frontier);
        record_capture(start, group.frontier);
        return true;
    }

    // ---------------------------------------------------------------- context store images
    CheckpointImage export_checkpoints(std::span<const CheckpointHandle> points,
                                       const std::optional<PreparedSessionKey>& session, std::string_view binding,
                                       std::vector<std::uint8_t> buffer) const {
        if (tx_ != Tx::None || pending_ != 0) {
            throw std::logic_error("checkpoints cannot be exported during a context transaction");
        }
        if (!cache_) { throw std::invalid_argument("Qwen3.8-Flash-Next: the context cache is off"); }
        // The image reads slabs: a capture's pages still to be copied go first (the tier orders the read after).
        const_cast<std::remove_const_t<std::remove_pointer_t<decltype(this)>>*>(this)->flush_deferred_pages();
        if (cache_poisoned_) { throw std::runtime_error("Qwen3.8-Flash-Next: the context cache's pages are not trusted"); }
        return export_checkpoint_image(*cache_, *tier_, layout_, points, session, binding, std::move(buffer));
    }

    std::unique_ptr<CheckpointImageStream> stream_checkpoints(std::span<const CheckpointHandle> points,
                                                              const std::optional<PreparedSessionKey>& session,
                                                              std::string_view binding) const {
        if (tx_ != Tx::None || pending_ != 0) {
            throw std::logic_error("checkpoints cannot be exported during a context transaction");
        }
        if (!cache_) { throw std::invalid_argument("Qwen3.8-Flash-Next: the context cache is off"); }
        return stream_checkpoint_image(*cache_, *tier_, layout_, points, session, binding);
    }

    std::size_t checkpoint_image_host_bytes(std::span<const std::uint8_t> image, std::string_view binding) const {
        if (!cache_) { throw std::invalid_argument("Qwen3.8-Flash-Next: the context cache is off"); }
        return checkpoint_image_slab_bytes(layout_, image, binding);
    }

    std::optional<ImportedCheckpoints> import_checkpoints(std::span<const std::uint8_t> image, std::string_view binding) {
        if (tx_ != Tx::None || pending_ != 0) {
            throw std::logic_error("checkpoints cannot be imported during a context transaction");
        }
        if (!cache_) { throw std::invalid_argument("Qwen3.8-Flash-Next: the context cache is off"); }
        const auto start = Clock::now();
        auto imported    = import_checkpoint_image(*cache_, *tier_, layout_, image, binding);
        char line[200];
        if (imported) {
            std::snprintf(line, sizeof(line), "context cache: imported %zu checkpoint(s) (%.0f MiB image) in %.1f ms",
                          imported->points.size(), static_cast<double>(image.size()) / (1 << 20),
                          static_cast<double>(elapsed_ns(start)) * 1e-6);
        } else {
            std::snprintf(line, sizeof(line), "context cache: a %.0f MiB image did not fit or could not be stored",
                          static_cast<double>(image.size()) / (1 << 20));
        }
        diagnostic(line);
        return imported;
    }

    MemorySummary memory() const noexcept {
        MemorySummary out;
        out.device                       = device_.device;
        out.max_context                  = options_.max_context;
        out.kv_capacity                  = plan_.pool_pages * kPagedKVPageSize;
        out.kv_capacity_page_groups      = plan_.pool_pages;
        out.kv_capacity_max_page_groups  = plan_.pool_pages;
        out.kv_cache                     = plan_.kv.stored.storage;
        out.kv_payload_bytes             = kv_vmm_ ? kv_vmm_->mapped_bytes() : kv_backing_.bytes;
        out.workspace_logical_peak_bytes = plan_.work + plan_.bytes.shared_expert_workspace;
        out.cuda_graph_allowance_bytes   = kGraphExecutableBytes * plan_.bytes.graph_bound;
        if (cache_) {
            const auto use                  = usage();
            out.host_context_capacity_bytes = use.capacity.host_bytes;
            out.host_context_occupied_bytes = use.occupied.host_bytes;
            out.host_context_reserved_bytes = use.host_reserved_bytes;
            out.host_state_occupied_slots   = use.host_state_slots;
            out.host_kv_occupied_bytes      = use.host_kv_bytes;
        }
        return out;
    }

private:
    static std::vector<std::uint64_t> strides(const execution::Parameters& parameters) {
        std::vector<std::uint64_t> out;
        for (const auto& bank : parameters.model.expert_banks()) { out.push_back(bank.record_stride); }
        return out;
    }

    // ---------------------------------------------------------------- lanes
    // The lane the single-lane helpers act on (L(), the forward's selected slot, the lane's views
    // of its state). Every entry point that names a sequence selects its lane first.
    void select_lane(std::uint32_t lane) {
        cur_ = lane;
        const auto s = static_cast<std::int32_t>(lane);
        forward_->select_row(s);
        tails_base_ = state_.qsa_tails.empty() ? nullptr
                                               : static_cast<std::byte*>(state_.qsa_tails.front().data) + lane * plan_.tail;
        ple_state_  = state_.ple_conv;
        ple_slot_   = state_.slot_ids.slice(0, s, 1);
        if (plan_.drafts > 0) {
            mtp_tail_ = mtp_tails_.slice(2, s, 1).view({dim(c_.qsa.index_head_dim), dim(c_.qsa.compress_ratio) - 1});
        }
    }

    // The committed-token counts of lane `lane` (the penalties' occurrence counts).
    Tensor lane_counts(std::uint32_t lane) const {
        return token_counts_.slice(1, static_cast<std::int32_t>(lane), 1).view({plan_.token_domain});
    }

    SequenceHandle handle() const noexcept { return ContractAccess::make_sequence(this, cur_, L().epoch); }

    bool valid(const SequenceHandle& s) const noexcept {
        if (ContractAccess::owner(s) != this || ContractAccess::lane(s) >= plan_.lanes) { return false; }
        const Lane& lane = lanes_[ContractAccess::lane(s)];
        return ContractAccess::epoch(s) == lane.epoch && lane.phase != Phase::Free && lane.phase != Phase::Binding;
    }

    // Validates a sequence and makes its lane the current one.
    void require_sequence(const SequenceHandle& s) {
        if (!valid(s)) { throw std::logic_error("Qwen3.8-Flash-Next: stale or foreign sequence"); }
        select_lane(ContractAccess::lane(s));
    }

    // Any lent run: promotions and pool resizes wait until every lease is back.
    bool any_lease() const noexcept {
        if (has_wide_lease()) { return true; }
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            if (lanes_[lane].vision_lease.valid()) { return true; }
        }
        return false;
    }

    // A lane holds an image handoff: lent frames, or the vision arena (--partial-ram-residency).
    static bool holds_handoff(const Lane& lane) noexcept { return lane.vision_lease.valid() || lane.vision_in_arena; }

    // Another lane's image handoff is held (until its prompt's last call ran).
    bool other_lane_holds_handoff() const noexcept {
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            if (lane != cur_ && holds_handoff(lanes_[lane])) { return true; }
        }
        return false;
    }

    // Takes `count` pool pages for the current lane, the lowest free ones, and backs the pool up to
    // the highest page in use (the frames release memory before the pool maps it). False, with
    // `out` describing a shortage another lane's progress can clear, when the pool cannot grow now.
    bool take_pages(std::uint32_t count, std::vector<std::uint32_t>& pages, BindingReservation& out) {
        if (!page_drains_.empty()) { reap_page_drains(false); }
        pages.clear();
        for (std::uint32_t page = 0; page < plan_.pool_pages && pages.size() < count; ++page) {
            if (!page_used_[page]) { pages.push_back(page); }
        }
        if (pages.size() < count && !page_drains_.empty()) {
            // Pages a finished request's checkpoint still drains from: its write ends on its own.
            reap_page_drains(true);
            return take_pages(count, pages, out);
        }
        if (pages.size() < count) {
            out.shortage.main_kv_pages = count - static_cast<std::uint32_t>(pages.size());
            out.capacity_possible      = true;
            pages.clear();
            return false;
        }
        std::uint32_t top = 0;
        for (std::uint32_t page = 0; page < plan_.pool_pages; ++page) {
            if (page_used_[page]) { top = page + 1; }
        }
        top = std::max(top, pages.back() + 1);
        // A growth moves the expert frames: no lent frame may be out (another lane's image handoff
        // stays lent for its whole prompt, so this binding waits for it).
        const bool grows = plan_.vmm && top > backed_pages_;
        if (grows && has_wide_lease()) { return_lease(); }
        if (grows && any_lease()) {
            out.shortage.main_kv_pages = count;
            out.capacity_possible      = true;
            pages.clear();
            return false;
        }
        try {
            ensure_kv(top);
        } catch (...) {
            // Another lane's progress may free the memory: wait for it. With none running the request
            // can never fit now, so it fails.
            bool others = false;
            for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
                others = others || (lane != cur_ && lanes_[lane].phase != Phase::Free);
            }
            if (!page_drains_.empty()) {
                // The drains' pages hold the pool up: once they are written it can shrink back, or grow less.
                pages.clear();
                reap_page_drains(true);
                return take_pages(count, pages, out);
            }
            if (!others) { throw; }
            diagnostic("no VRAM for this request's KV beside the other lane's: it waits for that request to finish");
            out.shortage.main_kv_pages = count;
            out.capacity_possible      = true;
            pages.clear();
            return false;
        }
        for (const std::uint32_t page : pages) { page_used_[page] = 1; }
        write_block_table(cur_, pages);
        return true;
    }

    // Whether a lane's KV grows as its request decodes (issue #765, program/lazy_kv_extent.h): an
    // elastic pool with one lane. With several, a growth part-way through a request could meet
    // another lane's lent frames or VRAM, so their whole extents are taken at admission.
    bool lazy_kv() const noexcept {
        return plan_.vmm && kv_vmm_ && residency_ && plan_.lanes == 1 && plan_.base_pages < plan_.pool_pages;
    }

    // At a round boundary, before a step that writes the current lane's positions below `needed`:
    // takes the pages it lacks (the lowest free ones) and backs the pool up to them, the frames
    // releasing the memory first (ensure_kv). A growth that finds no VRAM (another program took it
    // since admission) throws with the pool unchanged; the caller releases the lane, so the request
    // fails there as it would have at admission, and the next request starts from a consistent pool.
    void grow_extent(std::uint32_t needed) {
        const std::uint32_t target =
            grown_extent(L().extent, needed, L().max_extent, options_.max_context, kKvGrowTokens);
        if (target <= L().extent) { return; }
        const std::uint32_t need_pages = (target + kPagedKVPageSize - 1) / kPagedKVPageSize;
        if (need_pages > L().pages.size()) {
            join_gdn_fold(); // nothing of the last round runs on the side while the pool and table change
            const std::size_t count = need_pages - L().pages.size();
            std::vector<std::uint32_t> added;
            added.reserve(count);
            for (std::uint32_t page = 0; page < plan_.pool_pages && added.size() < count; ++page) {
                if (!page_used_[page]) { added.push_back(page); }
            }
            // The pool covers every lane's whole context, so a lane within its context always finds them.
            if (added.size() < count) { throw std::logic_error("Qwen3.8-Flash-Next: no free KV pages for a lane's growth"); }
            std::uint32_t top = added.back() + 1;
            for (std::uint32_t page = top; page < plan_.pool_pages; ++page) {
                if (page_used_[page]) { top = page + 1; }
            }
            if (plan_.vmm && top > backed_pages_) {
                // A growth moves the expert frames: none may be lent (a lone lane's wide-call lease
                // and image handoff are back once its prompt's last call ran).
                if (lease_.valid()) { return_lease(); }
                if (any_lease()) {
                    throw std::logic_error("Qwen3.8-Flash-Next: a lane's KV growth while expert frames are lent");
                }
                try {
                    ensure_kv(top);
                } catch (const std::exception& error) {
                    throw std::runtime_error(std::string(error.what()) + " (growing this request's KV past " +
                                             std::to_string(L().extent) + " tokens)");
                }
            }
            for (const std::uint32_t page : added) { page_used_[page] = 1; }
            // A parked state on those pages is overwritten from now on.
            for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
                if (parked_[lane].overlaps(added)) { parked_[lane].clear(); }
            }
            L().pages.insert(L().pages.end(), added.begin(), added.end());
            write_block_table(cur_, L().pages);
        }
        L().extent = target;
    }

    // Lane `lane`'s block table column: its logical pages' pool pages (the rest 0).
    void write_block_table(std::uint32_t lane, const std::vector<std::uint32_t>& pages) {
        std::vector<std::int32_t> table(plan_.pages, 0);
        for (std::size_t i = 0; i < pages.size() && i < table.size(); ++i) {
            table[i] = static_cast<std::int32_t>(pages[i]);
        }
        auto* column = static_cast<std::byte*>(kv_base_) + plan_.kv.table + static_cast<std::size_t>(lane) * plan_.pages * 4;
        device_.synchronize();
        CUDA_CHECK(cudaMemcpy(column, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    }

    // Zeroes the current lane's recurrent state, PLE history and index-key tails.
    void zero_lane_state() {
        auto* backing = static_cast<std::byte*>(state_backing_.p);
        for (const auto& section : plan_.sections) {
            CUDA_CHECK(cudaMemsetAsync(backing + section.at + cur_ * section.bytes, 0, section.bytes, device_.stream));
        }
    }

    // The current lane back to Free: its pool pages go back, its Host references are dropped by
    // the caller.
    void reset_lane() noexcept {
        flush_deferred_pages(); // a capture's pages are still to be copied from this lane's pool pages,
        settle_page_copy();     // or a background copy may still be reading them
        // A page a drain still reads stays out of the pool until the drain is done (reap_page_drains).
        for (const std::uint32_t page : L().pages) { page_used_[page] = drain_holds_[page] != 0 ? kPageDraining : 0; }
        const std::uint64_t epoch = L().epoch;
        L()                       = Lane{};
        L().epoch                 = epoch;
    }

    void release_lane() noexcept {
        flush_deferred_pages();
        settle_page_copy();
        const bool wide = has_wide_lease() && lease_owner_ == cur_;
        if (wide || holds_handoff(L())) {
            // Each step runs whatever the earlier ones did: a failed sync or lease return must not
            // leave the other lease lent (the lane is reset below, which would drop its only owner).
            auto sync   = [&] { device_.synchronize(); };
            auto lease  = [&] { if (wide) { return_lease(); } };
            auto vision = [&] { return_vision(); };
            try {
                run_all(sync, lease, vision);
            } catch (...) {}
        }
        call_vision_ = nullptr;
        try {
            join_rows_prefetch();
        } catch (...) {} // the lane is being released: its rows are dropped below, and this is noexcept
        for (auto& slot : ngram_next_) {
            if (slot.lane == cur_) { slot.begin = -1; }
        }
        unpin_binding();
        drop_lane_cache();
        reset_lane();
        if (tx_ == Tx::Bind && tx_lane_ == cur_) { tx_ = Tx::None; }
        try {
            if (!page_drains_.empty()) { reap_page_drains(false); }
        } catch (...) {}
        update_write_gate();
    }

    // ---------------------------------------------------------------- context cache: lane state
    // The lane's Host references: its mirror and reservations go back to the pool.
    void drop_lane_cache() noexcept {
        if (!cache_) { return; }
        flush_deferred_pages(); // before the mirror's references go: the copies write those slabs
        cache_->release(L().mirror);
        cache_->release(L().reserved);
        cache_->release(L().endpoint);
        L().mirror.clear();
        L().reserved.clear();
        L().endpoint.clear();
        L().reserved_frontier = 0;
    }

    void release_reservation() noexcept {
        if (!cache_) { return; }
        cache_->release(L().reserved);
        L().reserved.clear();
        L().reserved_frontier = 0;
    }

    // Ends the binding's reader leases (the source and the carried points).
    void unpin_binding() noexcept {
        if (!cache_ || !L().source) { return; }
        for (const auto point : L().carried) {
            if (point != *L().source) { cache_->unpin(point); }
        }
        cache_->unpin(*L().source);
        L().source.reset();
    }

    // A capture transaction that will not be polled (failure cleanup): its records were never
    // published, so they go.
    void abandon_capture() noexcept {
        if (cache_) {
            for (const auto handle : captured_) { (void)cache_->erase(handle); }
        }
        captured_.clear();
    }

    // Slabs a capture at `frontier` takes on this lane: KV pages past the mirror and a state image.
    std::uint32_t capture_slabs(std::uint32_t frontier) const { return capture_slabs(L(), frontier); }
    std::uint32_t capture_slabs(const Lane& lane, std::uint32_t frontier) const {
        const std::uint32_t pages    = (frontier + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const auto mirrored          = static_cast<std::uint32_t>(lane.mirror.size());
        return (pages > mirrored ? pages - mirrored : 0U) + image_slabs_;
    }

    // Set aside at the prompt's last capture (at `frontier`) for the endpoint: its image and the
    // pages of the prompt's tail past the group and of up to kEndpointReserveTokens generated tokens
    // (plus the partial pages).
    std::uint32_t endpoint_reserve_slabs(std::uint32_t frontier) const {
        const std::uint32_t output = std::min(L().base->summary.effective_output_tokens, kEndpointReserveTokens);
        const std::uint32_t tail   = L().prompt_tokens - std::min(frontier, L().prompt_tokens);
        return image_slabs_ + (tail + output + kPagedKVPageSize - 1) / kPagedKVPageSize + 2;
    }

    // Copies the lane's execution position at state_tokens into `slabs` (exactly capture_slabs()):
    // the KV pages past the mirror, then the state image (recurrent state, the drafter's saved
    // residual and, with `logits`, the last position's logits). The full pages it copied join the
    // mirror. The returned record holds one reference on each of its slabs (it must go to
    // HostCheckpointStore::insert_group, which always consumes them); on a throw every reference
    // `slabs` and this call took is released. Identity and role are the caller's.
    //
    // `staged` (an endpoint, with the staging set up): the KV pages still copy on the compute stream,
    // ordered before any later write to them, but the image is copied into a staging buffer there and
    // written to the tier on endpoint_stream_, and nothing waits. The Host tier orders every later
    // copy, read and write of its slabs after that write (HostTier::copy_async).
    HostCheckpoint capture_record(SlabRefs&& slabs, bool logits, bool staged = false) {
        SlabRefs own(std::move(slabs));
        const std::uint32_t frontier = L().state_tokens;
        const std::uint32_t limit    = plan_.drafts > 0 ? std::min(frontier, L().mtp_cells) : frontier;
        const std::uint32_t full     = limit / kPagedKVPageSize;
        const std::uint32_t pages    = (frontier + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const auto mirrored          = static_cast<std::uint32_t>(L().mirror.size());
        if (mirrored > full || own.size() != capture_slabs(frontier)) {
            throw std::logic_error("Qwen3.8-Flash-Next: a capture does not match the lane's KV");
        }
        const std::size_t copied = own.size();
        // The record's references: the mirror's pages (one more each), then the new slabs.
        SlabRefs held(*cache_);
        held.reserve(mirrored + own.size());
        for (const std::uint32_t slab : L().mirror) {
            cache_->retain(slab);
            held.adopt(slab);
        }
        for (const std::uint32_t slab : own.take()) { held.adopt(slab); }
        const auto& all = held.slabs();
        HostCheckpoint r;
        r.frontier     = frontier;
        r.identity_tag = L().base->identity_tag;
        r.full_pages   = full;
        r.mtp_cells    = plan_.drafts > 0 ? L().mtp_cells : 0;
        if (L().history.size() > frontier) { r.next_token = L().history[frontier]; }
        r.logits     = logits;
        r.rope_delta = L().base->rope_delta;
        r.pages.assign(all.begin(), all.begin() + pages);
        r.image.assign(all.begin() + pages, all.end());
        copies_.clear();
        add_page_copies(std::span<const std::uint32_t>(r.pages).subspan(mirrored), mirrored);
        if (staged && host_tier_ != nullptr) {
            run_copies(true);
            const std::size_t buffer = take_endpoint_buffer();
            auto* staging = static_cast<std::byte*>(endpoint_staging_.p) + buffer * endpoint_stride_;
            for_each_image_region([&](std::byte* device, std::size_t offset, std::size_t bytes) {
                CUDA_CHECK(cudaMemcpyAsync(staging + offset, device, bytes, cudaMemcpyDeviceToDevice, device_.stream));
            }, logits);
            CUDA_CHECK(cudaEventRecord(endpoint_staged_, device_.stream));
            CUDA_CHECK(cudaStreamWaitEvent(endpoint_stream_, endpoint_staged_, 0));
            host_tier_->copy_image_async(r.image, staging, logits ? image_bytes_ : image_logits_, buffer, endpoint_stream_);
        } else {
            bool staged_to_tier = false; // the NVMe branch below copied the image and pages itself
            // A capture inside a prompt (start_capture) waited for every KV page of the prompt, between the last
            // wide call and the calls that sample the first token: 68 ms for a 30K-token prompt, 123 ms at 60K,
            // 240 ms at 121K. The first token does not need them. Full pages no longer change (the lane only
            // appends, past them) and the lane's pool pages are its own until reset_lane, so with a Host tier
            // their copy is left for flush_deferred_pages(), which the prompt's last call issues once the first
            // token is sampled: here only the partial page and the state image, which the next call overwrites,
            // are copied and waited for. (Copying them beside the calls that follow instead gains nothing: those
            // calls then take as much longer, measured.) Until the flush the slabs hold nothing; every path that
            // reads them or frees the pages flushes first.
            // Only a capture strictly inside the prompt while it prefills: its last call follows and flushes. The
            // group at the prompt's end is captured after the first token, with nothing left to wait behind, and
            // copies its pages here as before.
            if (host_tier_ != nullptr && capture_pages_after() && logits && full > mirrored &&
                L().phase == Phase::Prefill && frontier < L().prompt_tokens && !cache_poisoned_) {
                flush_deferred_pages();
                copies_.clear();
                add_page_copies(std::span<const std::uint32_t>(r.pages).subspan(mirrored, full - mirrored), mirrored);
                // The copies hold a reference of their own on every slab they will write, until they are issued:
                // the record can be erased before that (a cancelled capture, an eviction), and the mirror's
                // references dropped (release_redundant_host), after which the slabs would be another
                // checkpoint's when the copies ran. Both lists are complete before either becomes the pending
                // set (the swaps cannot throw); a throw before that leaves nothing deferred.
                std::vector<SlabCopy> pending(copies_.begin(), copies_.end());
                SlabRefs refs(*cache_);
                refs.reserve(full - mirrored);
                for (std::uint32_t page = mirrored; page < full; ++page) {
                    cache_->retain(r.pages[page]);
                    refs.adopt(r.pages[page]);
                }
                deferred_slabs_ = refs.take();
                deferred_copies_.swap(pending);
                copies_.clear();
                add_page_copies(std::span<const std::uint32_t>(r.pages).subspan(full), full);
            } else if (nvme_split_drain() && nvme_ != nullptr && full > mirrored && !cache_poisoned_ &&
                       !nvme_->framed(copied)) {
                // Larger than half the NVMe tier's RAM frames. Written to the file here, as every such capture was
                // before, it held this request and every other for as long as the disk took (3.1 GB for a 260K-token
                // prompt: 8 s at the 400 MB/s a QLC drive writes past its cache, 77 s when it slowed to 40 MB/s).
                // Now the highest pool pages (a lane's pages ascend), the partial page and the state image go to
                // the frames that are free or clean now (a copy to RAM; the tier's writer writes them to the file),
                // leaving an eighth of the frames (at least two more images) for the captures that follow, which
                // then find frames at once. The lowest pages drain to the file in the background, read from the
                // lane's pool pages, which no longer change (the lane only appends, past them) and stay out of the
                // pool until the drain is done, even once the lane is reset; the pool can shrink back to the
                // expert cache above them. The drains hold at most kDrainHoldBytes of pool pages in all, as each
                // holds VRAM the expert cache would use. Only what neither takes is written to the file here.
                copies_.clear(); // the pages are split three ways below
                const std::uint32_t ready   = nvme_->frames_ready();
                const std::uint32_t reserve = std::max(2U * (image_slabs_ + 2U), nvme_->frame_count() / 8U);
                const std::uint32_t keep    = image_slabs_ + (pages > full ? 1U : 0U) + reserve;
                const std::uint32_t framed  = ready > keep ? std::min(full - mirrored, ready - keep) : 0U;
                const std::uint32_t split   = full - framed;
                const std::uint64_t held    = nvme_->draining_bytes();
                const std::uint32_t room    = held < kDrainHoldBytes
                                                  ? static_cast<std::uint32_t>((kDrainHoldBytes - held) / cache_->slab_bytes())
                                                  : 0U;
                const std::uint32_t drained_end = mirrored + std::min(split - mirrored, room);
                bool drained = false;
                if (drained_end > mirrored) {
                    add_page_copies(std::span<const std::uint32_t>(r.pages).subspan(mirrored, drained_end - mirrored), mirrored);
                    std::vector<SlabCopy> drain(copies_.begin(), copies_.end());
                    copies_.clear();
                    drained = start_page_drain(drain, std::span<const std::uint32_t>(r.pages), mirrored, drained_end);
                    if (!drained) { copies_ = std::move(drain); } // written here after all
                }
                if (split > drained_end) {
                    // The middle pages: to the file now (the drains already hold all they may).
                    add_page_copies(std::span<const std::uint32_t>(r.pages).subspan(drained_end, split - drained_end), drained_end);
                }
                if (!copies_.empty()) {
                    nvme_->copy_direct(copies_, device_.stream);
                    copies_.clear();
                }
                add_page_copies(std::span<const std::uint32_t>(r.pages).subspan(split), split);
                add_image_copies(r.image, logits);
                if (nvme_->copy_to_frames_now(copies_, device_.stream)) {
                    copies_.clear();
                } else {
                    run_copies(true); // frames taken meanwhile, or a slab still being written: the tier decides
                }
                device_.synchronize();
                (void)drained;
                staged_to_tier = true;
            }
            if (!staged_to_tier) {
                add_image_copies(r.image, logits);
                run_copies(true);
                device_.synchronize();
            }
        }
        // The full pages it copied join the mirror (their device KV equals them from now on).
        L().mirror.reserve(full);
        for (std::uint32_t page = mirrored; page < full; ++page) {
            cache_->retain(r.pages[page]);
            L().mirror.push_back(r.pages[page]);
        }
        captured_bytes_ += static_cast<std::uint64_t>(copied) * cache_->slab_bytes();
        (void)held.take(); // r owns them now
        return r;
    }

    // NINFER_CAPTURE_PAGES_AFTER=0: a capture inside a prompt waits for all of its KV pages, as before. Unset: on
    // on Volta (volta-revival port), off elsewhere.
    static bool capture_pages_after() noexcept {
        static const bool on = [] {
            const char* v = std::getenv("NINFER_CAPTURE_PAGES_AFTER");
            return v == nullptr || *v == '\0' ? kVoltaDefault : v[0] != '0';
        }();
        return on;
    }

    // NINFER_NVME_SPLIT_DRAIN: a capture too large for the NVMe tier's frames is split between the frames, a
    // background drain and the file (capture_record). Unset: on on Volta (volta-revival port), off elsewhere, where
    // the capture is written as before the port.
    static bool nvme_split_drain() noexcept {
        static const bool on = env_switch("NINFER_NVME_SPLIT_DRAIN", kVoltaDefault);
        return on;
    }

    // Issues the page copies a capture left for later (capture_record), on the endpoint stream. Called once the
    // prompt's first token is sampled, and before anything that could read those slabs or free those pages: a
    // restore (run_copies(false)), an export, the next capture, the lane's reset. The Host tier orders every later
    // copy, read and write of the slabs after this write (HostTier::copy_async).
    void flush_deferred_pages() noexcept {
        if (deferred_copies_.empty()) { return; }
        std::vector<SlabCopy> copies;
        copies.swap(deferred_copies_);
        // The copies' own references go back once the copies are issued (the tier orders a later owner's writes
        // after them), whichever way they were.
        struct Held {
            HostCheckpointStore* cache;
            std::vector<std::uint32_t> slabs;
            ~Held() {
                try {
                    if (cache != nullptr) { cache->release(slabs); }
                } catch (...) {}
            }
        } held{cache_ ? &*cache_ : nullptr, {}};
        held.slabs.swap(deferred_slabs_);
        try {
            settle_page_copy(); // one such copy at a time
            const std::size_t buffer = take_endpoint_buffer();
            CUDA_CHECK(cudaEventRecord(endpoint_staged_, device_.stream));
            CUDA_CHECK(cudaStreamWaitEvent(endpoint_stream_, endpoint_staged_, 0));
            // Pending from here: a throw after the gather was enqueued must still be waited for.
            page_copy_buffer_  = buffer;
            page_copy_pending_ = true;
            host_tier_->copy_async(copies, buffer, endpoint_stream_);
        } catch (...) {
            // The background route failed: the pages on the compute stream, waited for, as a capture copies them.
            try {
                settle_page_copy();
                tier_->copy(copies, true, device_.stream);
                device_.synchronize();
            } catch (...) {
                poison_cache("a capture's KV pages could not be copied to the Host tier");
            }
        }
    }

    // A published checkpoint's pages were not stored (flush_deferred_pages failed both ways, or its background
    // copy did): the Host tier's bytes can no longer be trusted, and nothing says which records share the slabs.
    // From here no checkpoint is restored or exported and none is captured: every request prefills its prompt.
    // Before the deferral such a failure threw out of the capture; this keeps a stale page from ever being read.
    void poison_cache(const char* why) noexcept {
        if (cache_poisoned_) { return; }
        cache_poisoned_ = true;
        try {
            diagnostic(std::string("context cache: ") + why + "; prefix reuse is off until the server restarts");
        } catch (...) {}
    }

    // Waits for the KV pages flush_deferred_pages left copying on the endpoint stream: before the lane's pool pages
    // can go to another sequence.
    void settle_page_copy() noexcept {
        if (!page_copy_pending_) { return; }
        page_copy_pending_ = false;
        try {
            if (host_tier_ != nullptr) { host_tier_->wait_async(page_copy_buffer_); }
        } catch (...) {
            poison_cache("a capture's background copy of KV pages failed");
        }
    }

    static constexpr std::uint8_t kPageDraining = 2;
    // The pool pages the NVMe tier's drains may hold at once (start_page_drain): each holds VRAM the expert
    // cache would use, for as long as the disk takes (two 500K-token checkpoints left 7.5 GB held, the cache
    // fell from 10,239 to 6,277 frames and the next requests decoded at 28 to 49 tok/s). 1 GiB made the
    // second of two back-to-back 500K prompts write 24 s of its checkpoint before the first token again.
    static constexpr std::uint64_t kDrainHoldBytes = 4ULL << 30;

    // Queues the drain of a capture's full pages (logical pages [first, end) of the lane) to the NVMe
    // tier; their pool pages are held until it is done. False when it cannot be queued (the caller
    // copies them itself).
    bool start_page_drain(std::span<const SlabCopy> copies, std::span<const std::uint32_t> record_pages,
                          std::uint32_t first, std::uint32_t end) {
        reap_page_drains(false);
        PageDrain drain;
        drain.pages.assign(L().pages.begin() + first, L().pages.begin() + end);
        drain.slabs.assign(record_pages.begin() + first, record_pages.begin() + end);
        drain.bytes = static_cast<std::uint64_t>(end - first) * cache_->slab_bytes();
        drain.start = Clock::now();
        try {
            drain.ticket = nvme_->write_async(copies, device_.stream);
        } catch (const std::exception& error) {
            diagnostic(std::string("context cache: a background write could not start (") + error.what() +
                       "); the capture waits for the disk");
            return false;
        }
        for (const std::uint32_t page : drain.pages) { ++drain_holds_[page]; }
        for (std::size_t i = 0; i < drain.slabs.size(); ++i) { draining_slab_page_[drain.slabs[i]] = drain.pages[i]; }
        page_drains_.push_back(std::move(drain));
        return true;
    }

    // Returns the pool pages of finished drains (with `wait`, of all of them, waiting for each).
    void reap_page_drains(bool wait) {
        while (!page_drains_.empty()) {
            PageDrain& drain = page_drains_.front();
            if (!nvme_->drained(drain.ticket)) {
                if (!wait) { return; }
                nvme_->wait_drained(drain.ticket);
            }
            for (std::size_t i = 0; i < drain.slabs.size(); ++i) {
                const auto it = draining_slab_page_.find(drain.slabs[i]);
                if (it != draining_slab_page_.end() && it->second == drain.pages[i]) { draining_slab_page_.erase(it); }
            }
            for (const std::uint32_t page : drain.pages) {
                if (--drain_holds_[page] == 0 && page_used_[page] == kPageDraining) { page_used_[page] = 0; }
            }
            try {
                char line[160];
                std::snprintf(line, sizeof(line), "context cache: %.0f MiB of KV pages written to the NVMe tier in the background in %.1f s",
                              static_cast<double>(drain.bytes) / (1 << 20), static_cast<double>(elapsed_ns(drain.start)) * 1e-9);
                diagnostic(line);
            } catch (...) {}
            page_drains_.pop_front();
        }
    }

    // The NVMe tier holds the writes large captures add while a lane binds or prefills a prompt
    // (NvmeTier::set_quiet): written during a prefill they compete with its n-gram reads (a 500K-token prompt went
    // from 94 to 138 s on a slow disk). They run beside decode: held until every lane was idle, a 3.5 GiB drain
    // kept its GPU pages for 21 to 144 s under steady traffic, and the next long request ran with about 1,500
    // fewer experts in VRAM (two 121K prompts 38.7 s and 75 tok/s each with writes beside decode, 42.0 s and 54
    // tok/s held until idle; decode itself unchanged, 2026-12-13).
    //
    // NINFER_NVME_WRITE_GATE overrides it: `prefill` (the default on Volta), `idle` (held while any lane runs a
    // request, the behaviour before 0.24.0-v100-qwen4.5), `never` (not held; the default on other cards). A restore that reads the tier holds them in
    // every mode.
    enum class WriteGate : std::uint8_t { Idle, Prefill, Never };
    static WriteGate write_gate_mode() noexcept {
        static const WriteGate mode = [] {
            const char* v = std::getenv("NINFER_NVME_WRITE_GATE");
            if (v != nullptr && std::strcmp(v, "idle") == 0) { return WriteGate::Idle; }
            if (v != nullptr && std::strcmp(v, "never") == 0) { return WriteGate::Never; }
            if (v != nullptr && std::strcmp(v, "prefill") == 0) { return WriteGate::Prefill; }
            // Unset: `prefill` on Volta (volta-revival port); `never` elsewhere, where writes were never held.
            return kVoltaDefault ? WriteGate::Prefill : WriteGate::Never;
        }();
        return mode;
    }
    void update_write_gate() noexcept {
        if (nvme_ == nullptr) { return; }
        const WriteGate mode = write_gate_mode();
        bool active = false;
        for (std::uint32_t lane = 0; lane < plan_.lanes && mode != WriteGate::Never; ++lane) {
            const Phase phase = lanes_[lane].phase;
            active = active || (mode == WriteGate::Idle ? phase != Phase::Free
                                                        : phase == Phase::Binding || phase == Phase::Prefill ||
                                                              phase == Phase::Pending);
        }
        try {
            nvme_->set_quiet(active);
        } catch (...) {}
    }

    // A restore into the current lane writes its pool pages: none may still be read by a drain.
    void settle_lane_drains() {
        if (page_drains_.empty()) { return; }
        for (const std::uint32_t page : L().pages) {
            if (drain_holds_[page] != 0) {
                reap_page_drains(true);
                return;
            }
        }
    }

    void record_capture(Clock::time_point start, std::uint32_t frontier) noexcept {
        const std::uint64_t ns = elapsed_ns(start);
        ++captures_;
        capture_ns_ += ns;
        try {
            char line[200];
            std::snprintf(line, sizeof(line), "context cache: captured %u tokens in %.1f ms; Host tier %.2f of %.2f GiB",
                          frontier, static_cast<double>(ns) * 1e-6,
                          static_cast<double>(cache_->occupied_bytes()) / (1ULL << 30),
                          static_cast<double>(cache_->capacity_bytes()) / (1ULL << 30));
            diagnostic(line);
        } catch (...) {} // a log line; the capture itself is published
    }

    // The capture transaction completes: its checkpoints are published (or dropped when the
    // request was cancelled meanwhile), and the group is done.
    ContextProgress finish_capture(runtime::CancellationFlagView cancellation) {
        ContextProgress out;
        out.kind     = ContextOperationKind::Capture;
        out.advanced = true;
        out.complete = true;
        tx_          = Tx::None;
        if (cancellation.requested()) {
            abandon_capture();
        } else {
            out.published            = true;
            out.captured_checkpoints = std::move(captured_);
            captured_.clear();
        }
        L().capture_pending = false;
        if (L().next_capture < L().captures.size()) { ++L().next_capture; }
        return out;
    }

    // The endpoint checkpoint at finish (Continuation role): the lane's frontier after the last
    // committed token, its identity the prompt plus the committed output. Best effort: skipped when
    // the Host tier has no room beyond what the prompt's capture set aside, or on any failure.
    std::optional<CheckpointHandle> capture_endpoint() noexcept {
        const HostRange range("qwen4.capture_endpoint");
        if (!cache_ || cache_poisoned_ || !L().base || !L().base->reuse || L().state_tokens == 0 ||
            L().state_tokens <= L().captured || L().state_tokens < L().prompt_tokens) {
            return std::nullopt;
        }
        try {
            const auto start = Clock::now();
            // MR3: the drafter's cell of the last position (its next token is the pending one), as
            // the next round would write it, so the endpoint carries every cell below it.
            if (plan_.drafts > 0) { mtp_write_pending(); }
            const std::uint32_t frontier = L().state_tokens;
            const std::uint32_t need     = capture_slabs(frontier);
            const std::uint32_t released = std::exchange(L().endpoint_room_points, 0U);
            const std::size_t released_bytes = std::exchange(L().endpoint_room_bytes, std::size_t{0});
            // The endpoint's slabs are owned by `slabs` from the moment they leave the lane's
            // reservation until the published record holds them (insert_group): every failure
            // below, including one in the catch's log line, releases them.
            SlabRefs slabs(*cache_);
            slabs.reserve(need);
            const auto take = std::min<std::size_t>(need, L().endpoint.size());
            for (std::size_t i = 0; i < take; ++i) { slabs.adopt(L().endpoint[i]); }
            L().endpoint.erase(L().endpoint.begin(), L().endpoint.begin() + static_cast<std::ptrdiff_t>(take));
            if (slabs.size() < need) {
                auto more = cache_->allocate(need - static_cast<std::uint32_t>(slabs.size()));
                if (!more) {
                    slabs = SlabRefs(*cache_); // releases what the reservation gave
                    ++endpoints_skipped_;
                    g_endpoints_skipped.fetch_add(1, std::memory_order_relaxed);
                    diagnostic("context cache: no Host room for this request's endpoint (" +
                               std::to_string((static_cast<std::uint64_t>(need) * cache_->slab_bytes()) >> 20) +
                               " MiB); the next turn resumes from the prompt's checkpoint");
                    return std::nullopt;
                }
                for (const std::uint32_t slab : *more) { slabs.adopt(slab); } // reserved: cannot throw
            }
            auto identity      = std::make_shared<CheckpointIdentity>(*L().base->identity);
            const auto prompt  = L().prompt_tokens;
            const auto added   = std::span<const TokenId>(L().history).subspan(prompt, frontier - prompt);
            identity->ledger.assign(L().history.begin(), L().history.begin() + frontier);
            identity->prefix_identity.append_generated(added.size(), L().base->rope_delta);
            identity->digests.append_generated(added, L().base->rope_delta);
            auto r         = capture_record(std::move(slabs), false, true);
            r.identity     = std::move(identity);
            constexpr runtime::CheckpointRole kRole[] = {runtime::CheckpointRole::Continuation};
            const auto out = cache_->insert_group(std::move(r), kRole);
            L().captured = frontier;
            if (released != 0) {
                g_endpoint_room_releases.fetch_add(1, std::memory_order_relaxed);
                diagnostic("context cache: released " + std::to_string(released) +
                           " superseded checkpoint(s) of this conversation (" + std::to_string(released_bytes >> 20) +
                           " MiB) for its endpoint");
            }
            record_capture(start, frontier);
            return out.front();
        } catch (...) {
            try {
                diagnostic("context cache: the endpoint capture failed; the next turn resumes from the prompt's checkpoint");
            } catch (...) {}
            return std::nullopt;
        }
    }

    // Restores the binding's source into the lane (pages, state image, the drafter's position,
    // the mirror) and settles its reader leases, the consumed source and the carried points. When
    // the tier cannot read the bytes (an NVMe tier's I/O failure) the lane starts from the root
    // instead (L().reused = 0): the request prefills its whole prompt.
    void restore(ContextProgress& out) {
        const HostRange range("qwen4.restore");
        const auto start             = Clock::now();
        const HostCheckpoint& source = cache_->at(*L().source);
        const std::uint32_t frontier = source.frontier;
        const auto before            = nvme_ != nullptr ? nvme_->stats() : NvmeTier::Stats{};
        const bool resident          = L().resident;
        std::uint32_t from_pool      = 0; // pages copied from pool pages still draining to the NVMe tier
        if (!resident) {
            copies_.clear();
            // Pages whose slabs are still draining to the NVMe tier are copied from the pool pages the drain reads
            // (they do not change until it is done), device to device; the tier would wait for the drain.
            if (draining_slab_page_.empty()) {
                add_page_copies(source.pages, 0);
            } else {
                settle_lane_drains();
                const auto pool_page = [&](std::uint32_t slab) -> std::int64_t {
                    const auto it = draining_slab_page_.find(slab);
                    return it == draining_slab_page_.end() ? -1 : static_cast<std::int64_t>(it->second);
                };
                const auto n = static_cast<std::uint32_t>(source.pages.size());
                if (n > L().pages.size()) { throw std::logic_error("Qwen3.8-Flash-Next: a checkpoint's pages exceed the lane's extent"); }
                for (std::uint32_t i = 0; i < n;) {
                    const std::int64_t first = pool_page(source.pages[i]);
                    std::uint32_t j = i + 1;
                    if (first < 0) {
                        while (j < n && pool_page(source.pages[j]) < 0) { ++j; }
                        add_page_copies(std::span<const std::uint32_t>(source.pages).subspan(i, j - i), i);
                    } else {
                        while (j < n && pool_page(source.pages[j]) == first + (j - i) && L().pages[j] == L().pages[i] + (j - i)) { ++j; }
                        for (const auto& layer : plan_.kv.layers) {
                            for (const auto& plane : layer) {
                                CUDA_CHECK(cudaMemcpyAsync(kv_base_ + plane.offset + L().pages[i] * plane.page_bytes,
                                                           kv_base_ + plane.offset + static_cast<std::size_t>(first) * plane.page_bytes,
                                                           (j - i) * plane.page_bytes, cudaMemcpyDeviceToDevice, device_.stream));
                            }
                        }
                        from_pool += j - i;
                    }
                    i = j;
                }
            }
            add_image_copies(source.image, source.logits);
            try {
                run_copies(false);
            } catch (const std::system_error& error) {
                copies_.clear();
                diagnostic(std::string("context cache: a restore could not be read (") + error.what() +
                           "); the request prefills its whole prompt");
                L().reused = 0;
                settle_source(out);
                return;
            }
            device_.synchronize();
        }
        const std::uint64_t ns = elapsed_ns(start);
        L().state_tokens     = frontier;
        L().captured         = frontier;
        // MR6: cell frontier - 1 encodes the token at frontier; it stays only when this prompt has
        // that token there (an exact hit's next token is not known yet).
        std::uint32_t cells = 0;
        if (plan_.drafts > 0) {
            cells = std::min(source.mtp_cells, frontier);
            if (cells == frontier &&
                (frontier >= L().prompt_tokens || !source.next_token || *source.next_token != L().history[frontier])) {
                cells = frontier - 1;
            }
            if (cells + 1 < frontier) { throw std::logic_error("Qwen3.8-Flash-Next: a checkpoint's drafter lags its frontier"); }
        }
        L().mtp_cells = cells;
        // The mirror: the source's full pages below the drafter's written cells (a rewritten cell's
        // page differs from the Host copy from then on).
        const std::uint32_t limit = plan_.drafts > 0 ? std::min(frontier, cells) : frontier;
        const std::uint32_t full  = std::min(limit / static_cast<std::uint32_t>(kPagedKVPageSize), source.full_pages);
        for (std::uint32_t page = 0; page < full; ++page) {
            cache_->retain(source.pages[page]);
            L().mirror.push_back(source.pages[page]);
        }
        const std::uint64_t kv_bytes = source.pages.size() * page_kv_bytes_;
        if (resident) {
            // Resident resume: the state, the drafter's position and the mirror are the restore's;
            // no bytes moved, so no transfer is reported.
            g_resident_resumes.fetch_add(1, std::memory_order_relaxed);
            settle_source(out);
            char line[300];
            std::snprintf(line, sizeof(line),
                          "context cache: resumed in place at %u of %u prompt tokens (%.0f MiB already on the GPU, no "
                          "restore; %.2f ms)",
                          frontier, L().prompt_tokens, static_cast<double>(image_bytes_ + kv_bytes) / (1 << 20),
                          static_cast<double>(ns) * 1e-6);
            diagnostic(line);
            return;
        }
        out.transfers.push_back({.resource   = runtime::ContextResourceClass::State,
                                 .direction  = runtime::ContextTransferDirection::HostToDevice,
                                 .units      = 1,
                                 .work       = {.payload_bytes = image_bytes_, .copy_operations = 1},
                                 .elapsed_ns = ns});
        out.transfers.push_back({.resource   = runtime::ContextResourceClass::MainKV,
                                 .direction  = runtime::ContextTransferDirection::HostToDevice,
                                 .units      = kv_bytes,
                                 .page_count = static_cast<std::uint32_t>(source.pages.size()),
                                 .work       = {.payload_bytes = kv_bytes, .copy_operations = 1},
                                 .elapsed_ns = ns});
        ++out.operations.state_restores;
        ++restores_;
        restore_ns_ += ns;
        restored_bytes_ += image_bytes_ + kv_bytes;
        std::string split;
        if (nvme_ != nullptr) {
            const auto after = nvme_->stats();
            const double slab = static_cast<double>(cache_->slab_bytes()) / (1 << 20);
            char text[160];
            std::snprintf(text, sizeof(text), "; %.0f MiB from RAM, %.0f MiB from NVMe, %.0f MiB from pages still being written",
                          static_cast<double>(after.slabs_from_ram - before.slabs_from_ram) * slab,
                          static_cast<double>(after.slabs_read - before.slabs_read) * slab,
                          static_cast<double>(from_pool) * slab);
            split = text;
        }
        settle_source(out);
        char line[300];
        std::snprintf(line, sizeof(line), "context cache: resumed at %u of %u prompt tokens (%.0f MiB restored in %.1f ms%s)",
                      frontier, L().prompt_tokens, static_cast<double>(image_bytes_ + kv_bytes) / (1 << 20),
                      static_cast<double>(ns) * 1e-6, split.c_str());
        diagnostic(line);
    }

    // The binding's bookkeeping once its restore was tried: the carried points (the same handles when
    // this request takes them over, else copies the new owner holds; the old owner keeps its own),
    // the reader leases, the retired points and the consumed source.
    void settle_source(ContextProgress& out) {
        const auto source_handle = *L().source;
        if (L().take_private) {
            out.private_points = L().carried;
        } else {
            // All or none: a failed copy erases the ones made before it.
            std::vector<CheckpointHandle> copies;
            try {
                copies.reserve(L().carried.size());
                for (const auto point : L().carried) { copies.push_back(cache_->clone(point)); }
            } catch (...) {
                for (const auto copy : copies) { (void)cache_->erase(copy); }
                throw;
            }
            out.private_points = std::move(copies);
        }
        unpin_binding();
        out.retired_checkpoints = L().retired;
        if (L().consume_source && cache_->erase(source_handle)) { out.retired_checkpoints.push_back(source_handle); }
    }

    // Host tier occupancy split for observation: checkpoints (as state images) and KV page bytes.
    std::pair<std::uint32_t, std::size_t> host_split() const {
        if (!cache_) { return {0, 0}; }
        std::vector<std::uint8_t> seen(cache_->capacity_slabs(), 0);
        std::uint32_t images = 0;
        std::size_t pages    = 0;
        for (const auto handle : cache_->handles()) {
            const auto& r = cache_->at(handle);
            if (!r.image.empty() && !seen[r.image.front()]) {
                ++images;
                for (const std::uint32_t slab : r.image) { seen[slab] = 1; }
            }
            for (const std::uint32_t slab : r.pages) {
                if (!seen[slab]) {
                    seen[slab] = 1;
                    ++pages;
                }
            }
        }
        for (std::uint32_t lane = 0; lane < plan_.lanes; ++lane) {
            for (const std::uint32_t slab : lanes_[lane].mirror) {
                if (!seen[slab]) {
                    seen[slab] = 1;
                    ++pages;
                }
            }
        }
        return {images, pages * cache_->slab_bytes()};
    }

    // ---------------------------------------------------------------- context cache: copies
    // Captures and restores describe their copies in slab terms (SlabCopy); the tier holding the
    // slabs (tier_, pinned RAM today) moves the bytes.

    // The copies of KV pages [first_page, first_page + slabs.size()) between the pool and the slabs
    // (one page record each), one 2D copy per plane over each run of consecutive slabs.
    void add_page_copies(std::span<const std::uint32_t> slabs, std::uint32_t first_page) {
        const std::size_t record = cache_->slab_bytes();
        // A lane's logical page p is pool page L().pages[p]: a run is consecutive in both the slabs
        // and the pool.
        const auto& physical = L().pages;
        for (std::size_t i = 0; i < slabs.size();) {
            if (first_page + slabs.size() > physical.size()) {
                throw std::logic_error("Qwen3.8-Flash-Next: a checkpoint's pages exceed the lane's extent");
            }
            std::size_t j = i + 1;
            while (j < slabs.size() && slabs[j] == slabs[j - 1] + 1 &&
                   physical[first_page + j] == physical[first_page + j - 1] + 1) {
                ++j;
            }
            const std::size_t page = physical[first_page + i];
            for (std::size_t l = 0; l < plan_.kv.layers.size(); ++l) {
                for (std::size_t p = 0; p < 5; ++p) {
                    const auto& plane = plan_.kv.layers[l][p];
                    copies_.push_back(SlabCopy{.slab         = slabs[i],
                                               .offset       = record_planes_[l][p],
                                               .slab_pitch   = record,
                                               .device       = kv_base_ + plane.offset + page * plane.page_bytes,
                                               .device_pitch = plane.page_bytes,
                                               .width        = plane.page_bytes,
                                               .rows         = j - i});
                }
            }
            i = j;
        }
    }

    // The copies of the state image: [0, state) the state block, then the saved residual (with
    // MTP), then (with `logits`) the last position's BF16 logits, laid over the image's slabs as
    // rows of kGatherRow bytes.
    // With `staged`, the image is read from that copy of it (laid out at the image's own offsets)
    // instead of the lane's state.
    void add_image_copies(std::span<const std::uint32_t> slabs, bool logits, std::byte* staged = nullptr) {
        const std::size_t slab_bytes = cache_->slab_bytes();
        const auto region = [&](std::byte* device, std::size_t offset, std::size_t bytes) {
            std::size_t done = 0;
            while (done < bytes) {
                const std::size_t at    = offset + done;
                const std::size_t index = at / slab_bytes, within = at % slab_bytes;
                const std::size_t chunk = std::min(bytes - done, slab_bytes - within);
                const std::size_t rows = chunk / kGatherRow, tail = chunk % kGatherRow;
                if (rows != 0) {
                    copies_.push_back(SlabCopy{.slab = slabs[index], .offset = within, .slab_pitch = kGatherRow,
                                               .device = device + done, .device_pitch = kGatherRow,
                                               .width = kGatherRow, .rows = rows});
                }
                if (tail != 0) {
                    copies_.push_back(SlabCopy{.slab = slabs[index], .offset = within + rows * kGatherRow,
                                               .slab_pitch = tail, .device = device + done + rows * kGatherRow,
                                               .device_pitch = tail, .width = tail, .rows = 1});
                }
                done += chunk;
            }
        };
        for_each_image_region([&](std::byte* device, std::size_t offset, std::size_t bytes) {
            region(staged != nullptr ? staged + offset : device, offset, bytes);
        }, logits);
    }

    // The lane's pieces of state as (device address, image offset, bytes), in image order (the slot
    // word is no part of the image).
    template <class F>
    void for_each_image_region(F&& f, bool logits) {
        auto* backing = static_cast<std::byte*>(state_backing_.p);
        for (const auto& section : plan_.sections) {
            f(backing + section.at + cur_ * section.bytes, section.image, section.bytes);
        }
        if (plan_.drafts > 0) {
            f(spec_base() + plan_.spec.saved + cur_ * plan_.spec.saved_stride, image_saved_, 2ULL * c_.residual_width());
        }
        if (logits) { f(lane_logits_ptr(cur_), image_logits_, 2ULL * c_.vocab_size); }
    }

    // A staging buffer free for the next endpoint: the first idle one from endpoint_next_, else
    // (every one still copying) the oldest, waited for.
    std::size_t take_endpoint_buffer() {
        const std::size_t buffers = host_tier_->async_buffers();
        for (std::size_t k = 0; k < buffers; ++k) {
            const std::size_t b = (endpoint_next_ + k) % buffers;
            if (host_tier_->async_idle(b)) {
                endpoint_next_ = (b + 1) % buffers;
                return b;
            }
        }
        const std::size_t b = endpoint_next_;
        host_tier_->wait_async(b);
        endpoint_next_ = (b + 1) % buffers;
        return b;
    }

    // The staged endpoint path (capture_record): the staging buffers planned for a Host tier, a
    // low-priority stream for their copies to the tier, and a descriptor set per buffer. Without the
    // staging (not planned, or an NVMe tier) every capture copies on the compute stream and waits.
    void setup_endpoint_staging(HostTier& tier, std::size_t descriptors) {
        if (plan_.bytes.endpoint_staging == 0) { return; }
        const std::uint32_t buffers = endpoint_staging_buffers(plan_.lanes);
        endpoint_stride_            = align(image_bytes_);
        if (static_cast<std::uint64_t>(buffers) * endpoint_stride_ > plan_.bytes.endpoint_staging) {
            throw std::logic_error("Qwen3.8-Flash-Next: the endpoint staging does not match the context cache's image");
        }
        tier.reserve_async(buffers, descriptors);
        int lowest = 0, highest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowest, &highest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&endpoint_stream_, cudaStreamNonBlocking, lowest));
        CUDA_CHECK(cudaEventCreateWithFlags(&endpoint_staged_, cudaEventDisableTiming));
        host_tier_ = &tier;
    }

    // Moves the staged copies on the compute stream (after every earlier kernel that wrote or reads
    // the lane's KV and state). The caller synchronizes before the slabs or descriptors are reused.
    void run_copies(bool to_tier) {
        if (!to_tier) {
            settle_lane_drains();
            flush_deferred_pages(); // a restore may read slabs a capture has not written yet
            if (cache_poisoned_) {
                throw std::system_error(std::make_error_code(std::errc::io_error), "the context cache's pages are not trusted");
            }
        }
        tier_->copy(copies_, to_tier, device_.stream);
        copies_.clear();
    }

    // Sizes and opens the tier: the page record (every attention layer's five planes of one page),
    // the state image, the slabs and the descriptor buffer; the NVMe tier when one is configured (its
    // RAM cache the Host bytes), else the pinned Host tier. An NVMe tier that cannot be opened falls
    // back to the Host tier; a Host tier that cannot be pinned is retried at halves of its size, and
    // only one that cannot pin two checkpoints leaves prefix reuse off. Each says so.
    void setup_context_cache() {
        // The layout the RAM ledger already checked the tiers against (checkpoint_geometry).
        CheckpointGeometry geometry = checkpoint_geometry(plan_, c_);
        page_kv_bytes_              = geometry.page_kv_bytes;
        record_planes_              = std::move(geometry.record_planes);
        const std::size_t record    = geometry.record;
        image_saved_                = geometry.image_saved;
        image_logits_               = geometry.image_logits;
        image_bytes_                = geometry.image_bytes;
        image_slabs_                = geometry.image_slabs;
        const auto ram_slabs        = geometry.slabs(options_.context_cache_bytes);
        const auto disk_slabs       = geometry.slabs(options_.context_nvme_bytes);
        const auto start = Clock::now();
        std::uint32_t slabs = 0;
        std::string where;
        if (geometry.holds_two_checkpoints(options_.context_nvme_bytes)) {
            try {
                NvmeTier::Options tier;
                tier.slabs        = disk_slabs;
                tier.slab_bytes   = record;
                tier.frames       = std::min(ram_slabs, disk_slabs); // frames past the file's slabs are unaddressable
                tier.bounce_slabs = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, options_.context_bounce_bytes / 2 / record));
                // The drain's halves: a quarter of the bounce bytes each (the RAM ledger counts them, nvme_bounce_demand).
                tier.drain_slabs  = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, options_.context_bounce_bytes / 4 / record));
                // The ledger opened the file where it planned the tier; open it here only without one.
                std::shared_ptr<TierFile> file = options_.context_nvme_file;
                if (!file) {
                    file = open_scratch_tier_file(options_.context_nvme_path, static_cast<std::uint64_t>(disk_slabs) * record);
                }
                auto nvme = std::make_unique<NvmeTier>(tier, std::move(file));
                nvme_     = nvme.get();
                tier_     = std::move(nvme);
                if (write_gate_mode() != (kVoltaDefault ? WriteGate::Prefill : WriteGate::Never)) {
                    diagnostic(std::string("context cache: background checkpoint writes held ") +
                               (write_gate_mode() == WriteGate::Idle    ? "until every lane is idle (NINFER_NVME_WRITE_GATE=idle)"
                                : write_gate_mode() == WriteGate::Never ? "never (NINFER_NVME_WRITE_GATE=never)"
                                                                        : "during prefill (NINFER_NVME_WRITE_GATE=prefill)"));
                }
                slabs     = disk_slabs;
                char line[400];
                std::snprintf(line, sizeof(line), "an NVMe tier of %.1f GiB (%s, removed at exit) behind %.2f GiB of pinned RAM",
                              static_cast<double>(disk_slabs) * record / (1ULL << 30), options_.context_nvme_path.string().c_str(),
                              static_cast<double>(tier.frames) * record / (1ULL << 30));
                where = line;
            } catch (const std::exception& error) {
                diagnostic(std::string("context cache: could not open its NVMe tier (") + error.what() +
                           "); checkpoints stay in RAM only");
            }
        } else if (options_.context_nvme_bytes != 0) {
            diagnostic("context cache: an NVMe tier of " + std::to_string(options_.context_nvme_bytes >> 20) +
                       " MiB cannot hold two checkpoints; checkpoints stay in RAM only");
        }
        if (!tier_) {
            if (!geometry.holds_two_checkpoints(options_.context_cache_bytes)) {
                if (options_.context_cache_bytes != 0) {
                    diagnostic("context cache: a Host tier of " + std::to_string(options_.context_cache_bytes >> 20) +
                               " MiB cannot hold two checkpoints; prefix reuse is off");
                }
                return;
            }
            // The gather descriptors of the largest copy: every page of the context, and an image.
            const std::size_t descriptors =
                static_cast<std::size_t>(plan_.pages) * plan_.kv.layers.size() * 5 + image_bytes_ / kGatherPiece + 8 * image_slabs_ +
                4 * plan_.sections.size() + 64;
            // A pin the ledger allowed can still be refused (#503); a smaller tier keeps prefix reuse on.
            auto pinned = pin_host_tier(ram_slabs, 2 * image_slabs_, [&](std::uint32_t attempt) {
                return std::make_unique<HostTier>(attempt, record, descriptors);
            });
            const std::string failure = std::move(pinned.failure);
            slabs                     = pinned.slabs;
            tier_                     = std::move(pinned.tier);
            if (!tier_) {
                diagnostic("context cache: could not pin its Host tier (" + failure + ", and every smaller size down to two "
                           "checkpoints); prefix reuse is off");
                return;
            }
            setup_endpoint_staging(static_cast<HostTier&>(*tier_), descriptors);
            char line[300];
            std::snprintf(line, sizeof(line), "%.2f GiB pinned Host tier", static_cast<double>(slabs) * record / (1ULL << 30));
            where = line;
            if (slabs < ram_slabs) {
                std::snprintf(line, sizeof(line),
                              "%.2f GiB pinned Host tier (the planned %.2f GiB could not be pinned: %s; "
                              "--host-context-mib sets the size)",
                              static_cast<double>(slabs) * record / (1ULL << 30),
                              static_cast<double>(ram_slabs) * record / (1ULL << 30), failure.c_str());
                where = line;
            }
        }
        cache_ = std::make_unique<HostCheckpointStore>(slabs, record);
        // A freed slab no longer belongs to the record a drain writes it for: a later record that takes it must
        // not be restored from the drain's pool page (restore).
        cache_->on_free([this, tier = tier_.get()](std::uint32_t slab) {
            draining_slab_page_.erase(slab);
            tier->discard(slab);
        });
        // The configuration a checkpoint belongs to: its page record and state image layout.
        std::uint64_t tag = 1469598103934665603ULL;
        for (const std::uint64_t v : {std::uint64_t{record}, std::uint64_t{plan_.state}, std::uint64_t{image_bytes_},
                                      std::uint64_t(plan_.drafts), std::uint64_t(plan_.kv.layers.size()),
                                      std::uint64_t(options_.vision)}) {
            tag = (tag ^ v) * 1099511628211ULL;
        }
        identity_tag_ = static_cast<std::uint32_t>(tag ^ (tag >> 32));
        derive_variant_tags();
        // What a checkpoint image must match (checkpoint_image.h).
        layout_               = CheckpointLayout{};
        layout_.extra_tags    = extra_tags_;
        layout_.slab_bytes    = record;
        layout_.plane_offsets = record_planes_;
        for (const auto& planes : plan_.kv.layers) {
            std::array<std::size_t, 5> bytes{};
            for (std::size_t p = 0; p < 5; ++p) { bytes[p] = planes[p].page_bytes; }
            layout_.plane_bytes.push_back(bytes);
        }
        layout_.state_bytes     = plan_.state;
        layout_.residual_offset = image_saved_;
        layout_.residual_bytes  = plan_.drafts > 0 ? 2ULL * c_.residual_width() : 0;
        layout_.logits_offset   = image_logits_;
        layout_.logits_bytes    = 2ULL * c_.vocab_size;
        layout_.image_slabs     = image_slabs_;
        layout_.vision          = options_.vision;
        layout_.identity_tag    = identity_tag_;
        layout_.capacity        = options_.max_context;
        layout_.vocabulary      = plan_.token_domain;
        char line[700];
        std::snprintf(line, sizeof(line),
                      "context cache: %s (%u slabs of %zu KiB, ready in %.1f s); a checkpoint is "
                      "%.0f MiB of state plus %.2f MiB per 64 tokens of KV (a 32K-token one %.0f MiB)",
                      where.c_str(), slabs, record >> 10, std::chrono::duration<double>(Clock::now() - start).count(),
                      static_cast<double>(image_slabs_) * record / (1 << 20), static_cast<double>(record) / (1 << 20),
                      (static_cast<double>(image_slabs_) + 512.0) * record / (1 << 20));
        diagnostic(line);
    }

    GenerationTimings timings() const {
        GenerationTimings out;
        out.prefill_seconds     = seconds(L().prefill_ns);
        out.decode_seconds      = seconds(L().decode_ns);
        out.first_token_seconds = L().first_token_seconds;
        // The image encode (inside the first prefill unit, so also counted in prefill_seconds) and
        // its one lent window, reported in the overlay fields.
        out.vision_seconds = L().vision_seconds;
        if (L().vision_encoded) {
            out.overlay_windows        = 1;
            out.overlay_window_seconds = L().vision_seconds;
            out.overlay_staged_bytes   = L().vision_uploaded;
        }
        return out;
    }

    void install_sampling(const ops::SamplingConfig& config) {
        L().sampling = config;
        const bool penalties = config.presence_penalty != 0.0F || config.frequency_penalty != 0.0F;
        if (penalties) {
            Tensor counts = lane_counts(cur_);
            CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device_.stream));
            L().sampling.token_counts = static_cast<std::int32_t*>(counts.data);
        } else {
            L().sampling.token_counts = nullptr;
        }
    }

    // Copies `tokens` (I32) to the head of the io block through pinned memory.
    void upload_pinned_words(std::span<const TokenId> tokens) {
        if (tokens.size() * 4 > plan_.io.positions) { throw std::logic_error("Qwen3.8-Flash-Next: too many forced tokens"); }
        std::memcpy(io_host_.data(), tokens.data(), tokens.size() * 4);
        upload_pinned(io_device_.p, io_host_.data(), tokens.size() * 4, device_.stream);
    }

    // Stages the inputs of positions [begin, begin + width) of the lane's history and uploads them,
    // all but the n-gram rows (the last part of the block): run_call reads those while the device
    // runs the layers before the PLE layer and the expert stream copies.
    void stage_inputs(std::int32_t begin, std::int32_t width) {
        write_inputs(begin, width);
        write_mtp_chunk(begin, width);
        call_vision_ = stage_vision(begin, width);
        upload_input_words(width);
    }

    // The same in two uploads, so the forward's front can start before the rows are read.
    void upload_inputs(std::int32_t begin, std::int32_t width) {
        write_inputs(begin, width);
        upload_input_words(width);
    }

    // The input words of a call of `width` columns: for a narrow call (decode, drafting,
    // verification) only the start of each region, not the whole prefix sized for the widest
    // prefill chunk (~360 KiB at 8192 columns: ~120 us of zero-copy reads a round on a V100's x4
    // link).
    void upload_input_words(std::int32_t width) {
        const auto columns = static_cast<std::size_t>(std::max({width, plan_.max_width, plan_.drafts + 1}));
        const std::vector<UploadRange> ranges = plan_.io.prefix_ranges(columns);
        if (ranges.empty()) {
            upload_pinned(io_device_.p, io_host_.data(), plan_.io.ngram, device_.stream);
        } else {
            upload_pinned_ranges(io_device_.p, io_host_.data(), ranges.data(), static_cast<int>(ranges.size()),
                                 device_.stream);
        }
    }
    void upload_rows(std::int32_t begin, std::int32_t width) {
        const HostRange range("qwen4.ngram_rows");
        const std::size_t rows = read_rows(begin, width);
        upload_pinned(static_cast<std::byte*>(io_device_.p) + plan_.io.ngram,
                      static_cast<std::byte*>(io_host_.data()) + plan_.io.ngram, rows, device_.stream);
    }

    // Writes the input words of the call to the pinned block: ids, positions, RoPE positions (the
    // lane's: a text token's every axis is its index plus the prompt's rope delta, an image token's
    // its grid position), the pooled-block start and the logit column.
    void write_inputs(std::int32_t begin, std::int32_t width) {
        const auto& io = plan_.io;
        auto* host     = static_cast<std::byte*>(io_host_.data());
        auto* ids      = reinterpret_cast<std::int32_t*>(host + io.ids);
        auto* pos      = reinterpret_cast<std::int32_t*>(host + io.positions);
        auto* rope     = reinterpret_cast<std::int32_t*>(host + io.rope);
        auto* block    = reinterpret_cast<std::int32_t*>(host + io.block_rope);
        auto* columns  = reinterpret_cast<std::int32_t*>(host + io.logit_columns);
        auto* steer    = reinterpret_cast<std::int32_t*>(host + io.steer);
        const std::int32_t selected = L().base != nullptr ? L().base->steering : -1;
        reinterpret_cast<std::int32_t*>(host + io.lora)[0] = L().base != nullptr ? L().base->lora : -1;
        for (std::int32_t t = 0; t < width; ++t) {
            ids[t]   = L().history[static_cast<std::size_t>(begin + t)];
            pos[t]   = begin + t;
            steer[t] = selected;
        }
        const auto first = static_cast<std::uint32_t>(begin);
        stage_rope(L().rope, first, width, std::span<std::int32_t>(rope, 3ULL * width), width, 0);
        stage_rope_value(block_start_rope(L().rope, first, c_.qsa.compress_ratio), std::span<std::int32_t>(block, 3), 1, 0);
        columns[0] = width - 1;
    }

    // Reads the n-gram rows each column reads into the pinned block; returns their bytes.
    std::size_t read_rows(std::int32_t begin, std::int32_t width, std::int32_t column = 0) {
        if (!volume_) { return 0; } // no PLE layer: no rows
        const auto& io = plan_.io;
        auto* host     = static_cast<std::byte*>(io_host_.data()) +
                     static_cast<std::size_t>(column) * hash_->heads() * c_.ple->table.row_bytes;
        // n-gram rows: the window of ngram_size - 1 earlier tokens, EOS-padded at the start.
        row_ids_.resize(static_cast<std::size_t>(width) * hash_->heads());
        ngram_window_rows(*hash_, L().history, {}, begin, width, ngram_window_, row_ids_);
        const std::size_t row_bytes = c_.ple->table.row_bytes;
        const std::size_t rows      = static_cast<std::size_t>(width) * hash_->heads() * row_bytes;
        if (NextRows* slot = prefetched(begin, width)) {
            if (slot == pending_slot_) { join_rows_prefetch(); } // this call's own read, still in flight
            std::memcpy(host + io.ngram, slot->rows.data(), rows);
            slot->begin = -1;
        } else {
            // Another lane's prefetched call stays for that lane's next call.
            volume_read(row_ids_, std::span<std::byte>(host + io.ngram, row_ids_.size() * row_bytes));
        }
        if (rows_deferred_.begin >= 0) {
            // A call whose rows were not prefetched (a prompt's first) starts the next call's read
            // once its own is done: the volume reads one call at a time.
            const Deferred next  = rows_deferred_;
            rows_deferred_.begin = -1;
            start_rows_prefetch(next.begin, next.width);
        }
        return rows;
    }

    // The n-gram rows of one decode column per row (the lane's token at its state position) into
    // the pinned block; returns their bytes.
    std::size_t read_rows_of(std::span<const std::uint32_t> rows_lanes) {
        if (!volume_) { return 0; } // no PLE layer: no rows
        const auto& io = plan_.io;
        auto* host     = static_cast<std::byte*>(io_host_.data());
        const std::size_t heads = hash_->heads();
        row_ids_.resize(rows_lanes.size() * heads);
        for (std::size_t b = 0; b < rows_lanes.size(); ++b) {
            const Lane& lane = lanes_[rows_lanes[b]];
            ngram_window_rows(*hash_, lane.history, {}, static_cast<std::int64_t>(lane.state_tokens), 1,
                              ngram_window_, std::span<std::uint32_t>(row_ids_).subspan(b * heads, heads));
        }
        const std::size_t row_bytes = c_.ple->table.row_bytes;
        volume_read(row_ids_, std::span<std::byte>(host + io.ngram, row_ids_.size() * row_bytes));
        return row_ids_.size() * row_bytes;
    }

    // A prefill call's n-gram rows read ahead (ngram_next_), and a read to start later (rows_deferred_).
    struct NextRows {
        PinnedHostBuffer rows{1};
        std::int32_t begin = -1, width = 0;
        std::uint32_t lane = 0; // the lane whose call the rows are for
    };
    struct Deferred {
        std::int32_t begin = -1, width = 0;
    };

    // The prefetched rows of the current lane's call [begin, begin + width), if any.
    NextRows* prefetched(std::int32_t begin, std::int32_t width) noexcept {
        for (auto& slot : ngram_next_) {
            if (slot.begin == begin && slot.width == width && slot.lane == cur_) { return &slot; }
        }
        return nullptr;
    }

    // Every read of the volume goes through here or the prefetch job: the volume reads one call at a time.
    void volume_read(std::span<const std::uint32_t> rows, std::span<std::byte> out) {
        join_rows_prefetch();
        volume_->read_rows(rows, out);
    }

    // Waits for the prefetch job, if one is in flight; rethrows its error.
    void join_rows_prefetch() const {
        if (!rows_job_.valid()) { return; }
        NextRows* const slot = std::exchange(pending_slot_, nullptr);
        try {
            rows_job_.get();
        } catch (...) {
            if (slot) { slot->begin = -1; } // a failed read leaves partial rows: never consumable
            throw;
        }
    }

    // Starts reading the n-gram rows of the current lane's call [begin, begin + width) on a worker thread, into the
    // slot the current call's rows are not in, so the read overlaps this whole call on the device instead of only
    // what is left of it after its launches (a 1,024-token call reads ~7,600 4 KiB blocks, 160-250 ms on the V100
    // host's drive, which outlasted the queued work and left the device idle ~110 ms a call). The row ids are
    // hashed here, so the job reads only the volume. `keep` is the slot holding the current call's rows, if any.
    void start_rows_prefetch(std::int32_t begin, std::int32_t width, const NextRows* keep = nullptr) {
        if (!volume_) { return; } // no PLE layer: nothing to read ahead
        join_rows_prefetch();
        // A slot that is free, or holds this lane's own stale rows; never another lane's prefetched call.
        NextRows* free_slot = nullptr;
        for (auto& candidate : ngram_next_) {
            if (&candidate != keep && (candidate.begin < 0 || candidate.lane == cur_)) { free_slot = &candidate; break; }
        }
        if (!free_slot) { return; } // both held by other lanes: this call reads its rows when it runs
        NextRows& slot = *free_slot;
        prefetch_ids_.resize(static_cast<std::size_t>(width) * hash_->heads());
        ngram_window_rows(*hash_, L().history, {}, begin, width, ngram_window_, prefetch_ids_);
        slot.begin    = begin;
        slot.width    = width;
        slot.lane     = cur_;
        pending_slot_ = &slot;
        const std::span<std::byte> out(static_cast<std::byte*>(slot.rows.data()),
                                       prefetch_ids_.size() * c_.ple->table.row_bytes);
        rows_job_ = std::async(std::launch::async, [this, out] { volume_->read_rows(prefetch_ids_, out); });
    }

    // --ngram-prefetch: reads the n-gram rows of the lane's anchor column (the token at the state
    // position, the first column verification reads) into the volume's host cache. They depend only
    // on the history, so this runs on the Program thread while the draft graph runs on the device;
    // the volume's read is not reentrant, so no other thread may do it.
    void prefetch_anchor_rows() {
        if (!volume_) { return; } // refused at startup without a PLE layer; kept safe here
        const std::vector<std::uint32_t> rows =
            ngram_window_rows(*hash_, L().history, {}, static_cast<std::int64_t>(L().state_tokens), 1);
        prefetch_sink_.resize(rows.size() * c_.ple->table.row_bytes);
        volume_read(rows, prefetch_sink_);
    }

    // The width of a prefill call. A half-width first call (to start the GPU after fewer n-gram
    // reads) measured slower: the extra call streams the non-resident experts once more.
    std::int32_t call_width(bool wide) const noexcept { return wide ? wide_call() : plan_.chunk; }

    // A wide call's columns: the planned kWideChunk on a slow link, kFastLinkWideChunk otherwise
    // (and before the link is measured, which then counts as fast).
    std::int32_t wide_call() const noexcept {
        const std::int32_t planned = wide_call_ > 0 ? wide_call_ : std::min(plan_.wide_chunk, kFastLinkWideChunk);
        return lease_width_ > 0 ? std::min(planned, lease_width_) : planned;
    }

    // The cold n-gram ramp. The PLE layer is the model's second, so a call's n-gram rows are on its critical path
    // unless they were prefetched behind the previous call, which a prompt's first call's cannot be: a cold 8,192-token
    // call waits for ~74,000 4 KiB reads, and the dev host's SSD served between 48,000 and 153,000 a second from one
    // run to the next (0.5 to 1.5 s). When the first wide call's uncached rows would take at least
    // cold_ramp_seconds() at the volume's measured rate, the prompt's first 8,192 tokens run as calls of 1,024,
    // 3,072 and 4,096: each call's rows are read while the previous, shorter one runs, and the calls after them
    // fall where they would have without the ramp (no short tail call). Short calls are less efficient, so a prompt
    // whose rows are mostly cached or RAM-held keeps its full first call. NINFER_NGRAM_COLD_RAMP=0 turns it off (it is
    // off by default off Volta).
    static constexpr std::int32_t kColdRampFirst = 1024;
    static constexpr std::int32_t kColdRampSpan  = 8192; // the ramp's calls together
    static constexpr std::int32_t cold_ramp_after(std::int32_t width) noexcept {
        return width == 1024 ? 3072 : width == 3072 ? 4096 : 0;
    }
    static double cold_ramp_seconds() noexcept {
        static const double seconds = [] {
            // On by default on Volta (volta-revival port), off elsewhere; NINFER_NGRAM_COLD_RAMP=0/1 overrides.
            if (!env_switch("NINFER_NGRAM_COLD_RAMP", kVoltaDefault)) { return -1.0; }
            const char* v = std::getenv("NINFER_NGRAM_COLD_RAMP_SECONDS");
            return v == nullptr || *v == '\0' ? 0.25 : std::max(0.0, std::atof(v));
        }();
        return seconds;
    }
    // The first width of a prompt's wide calls from `begin` under the ramp, or 0 for no ramp.
    std::int32_t cold_ramp_first_width(std::int32_t begin, std::int32_t width) {
        if (!volume_ || width < kColdRampSpan || cold_ramp_seconds() < 0.0) { return 0; }
        row_ids_.resize(static_cast<std::size_t>(width) * hash_->heads());
        ngram_window_rows(*hash_, L().history, {}, begin, width, ngram_window_, row_ids_);
        const double wait = static_cast<double>(volume_->uncached(row_ids_)) / volume_->read_rate();
        return wait >= cold_ramp_seconds() ? kColdRampFirst : 0;
    }

    // The prefill call from `begin`: the route's width, ending at the prompt's end or at the next
    // capture group's frontier, whichever comes first (a capture copies the state there).
    std::int32_t call_span(std::int32_t begin, bool wide) const noexcept {
        const std::int32_t remaining = static_cast<std::int32_t>(L().prompt_tokens) - begin;
        std::int32_t width = std::min(call_width(wide), remaining);
        for (const std::uint32_t split : wide ? std::span<const std::uint32_t>(L().base->splits) : splits_for(L(), remaining)) {
            if (static_cast<std::int32_t>(split) > begin) {
                width = std::min(width, static_cast<std::int32_t>(split) - begin);
                break;
            }
        }
        return width;
    }

    // An exact hit's first token: sampled from the restored logits of the prompt's last position,
    // with that position's sampling words, as the prompt's last call would.
    PrefillProgress sample_exact_hit(Clock::time_point start, runtime::TokenMaskProvider* masks, PrefillProgress& out) {
        const auto position          = static_cast<std::int32_t>(L().prompt_tokens) - 1;
        const Tensor restored(lane_logits_ptr(cur_), DType::BF16, {vocab_, 1});
        const bool failed_constraint = sample(position, masks, &restored);
        const auto wait              = Clock::now();
        device_.synchronize();
        out.timing.device_wait_ns   = elapsed_ns(wait);
        pending_token_              = sampled_token();
        pending_                    = ++transaction_;
        L().phase                 = Phase::Pending;
        out.processed_prompt_tokens = 0;
        out.complete                = true;
        out.timing.submit_host_ns   = elapsed_ns(start) - out.timing.device_wait_ns;
        out.pending.emplace(
            with_logprobs(ContractAccess::make_pending(this, pending_, handle(), {&pending_token_, 1}, out.timing,
                                                       failed_constraint)));
        L().prefill_ns += elapsed_ns(start);
        L().permit = false;
        return std::move(out);
    }

    [[nodiscard]] bool has_wide_lease() const noexcept {
        return lease_.valid() || direct_wide_buf_.p != nullptr;
    }

    // NINFER_DIRECT_WIDE_WORKSPACE: on by default on Volta (volta-revival port), off elsewhere.
    static bool direct_wide_enabled() noexcept {
        static const bool on = env_switch("NINFER_DIRECT_WIDE_WORKSPACE", kVoltaDefault);
        return on;
    }

    // Whether this prefill call runs wide (kWideChunk columns, the expert stream, the lent workspace):
    // the lease is held, or a prompt with at least kStreamMinColumns left takes one now.
    bool wide_ready(std::int32_t remaining) {
        if (has_wide_lease()) {
            if (lease_owner_ == cur_) { return true; }
            // Another lane's prompt holds the lent run, sized for its own widest call: give it
            // back (the device is idle between calls) and lend this prompt's.
            if (remaining < kStreamMinColumns) { return false; }
            device_.synchronize();
            return_lease();
        }
        if (!stream_ || (residency_->partial() && !partial_wide_lend_enabled()) || plan_.wide_work == 0 ||
            remaining < kStreamMinColumns) {
            return false;
        }
        const bool full_cache = residency_->frames() >= ExpertResidency::max_frames(c_);
        const std::uint32_t keys = plan_.pages * kPagedKVPageSize;
        // Zero-eviction free-VRAM wide workspace: when the cache already holds every expert and
        // CUDA has enough free VRAM for a wide call (either the whole remaining prompt if <= 4K,
        // or >= 6K chunks for longer prompts), allocate the temporary arena directly from free
        // VRAM without evicting, writing back, streaming, or refilling a single expert frame.
        if (full_cache && direct_wide_enabled() && remaining > plan_.chunk) {
            std::size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                constexpr std::size_t kDirectHeadroom = 128ULL << 20;
                if (free_bytes > kDirectHeadroom) {
                    const std::size_t budget = free_bytes - kDirectHeadroom;
                    const std::int32_t min_direct = remaining <= 4096 ? (plan_.chunk + 1) : 6144;
                    std::int32_t widest = 0;
                    std::size_t work    = 0;
                    const auto need = [&](std::int32_t w) {
                        return std::min<std::size_t>(
                            plan_.wide_work,
                            forward_->call_workspace_bytes(w, keys, DeviceExecutionView{nullptr, plan_.sms},
                                                           forward_->residual_outside(work_.get(), w)));
                    };
                    // The widest call the free VRAM holds, in steps of 512 columns; then the prompt's calls are
                    // made equal: the fewest calls of that width, each as narrow as that count allows (every
                    // call costs about 0.1 s of a 30K prompt in partly filled expert tiles and per-call work, so
                    // 3 x 10,240 beats 12,288 + 12,288 + 6,068 only by its smaller workspace, and 3 calls beat 4).
                    const std::int32_t top = std::min(wide_call(), remaining);
                    for (std::int32_t w = top; w >= min_direct; w = (w - 1) / 512 * 512) {
                        if (need(w) <= budget) {
                            widest = w;
                            break;
                        }
                    }
                    if (widest > 0) {
                        const std::int32_t calls = (remaining + widest - 1) / widest;
                        widest = std::min(widest, ((remaining + calls - 1) / calls + 255) / 256 * 256);
                        work   = need(widest);
                    }
                    if (widest > 0) {
                        try {
                            direct_wide_buf_ = DeviceBuffer(work);
                            wide_work_ = std::make_unique<WorkspaceArena>(DeviceSpan{direct_wide_buf_.p, work});
                            lease_owner_  = cur_;
                            lease_width_  = widest < wide_call() ? widest : 0;
                            lease_work_   = work;
                            stream_tables_ = nullptr;
                            ring_first_   = 0;
                            ring_frames_  = 0;
                            ++leases_;
                            if (static_cast<std::uint32_t>(widest) != last_direct_wide_) {
                                last_direct_wide_ = static_cast<std::uint32_t>(widest);
                                char line[200];
                                std::snprintf(line, sizeof(line),
                                              "prefill direct workspace (%.2f GiB from %.2f GiB free VRAM, %d-token calls, 0 experts evicted)",
                                              static_cast<double>(work) / (1ULL << 30),
                                              static_cast<double>(free_bytes) / (1ULL << 30), widest);
                                diagnostic(line);
                            }
                            return true;
                        } catch (...) {
                            wide_work_.reset();
                            direct_wide_buf_ = DeviceBuffer{};
                        }
                    }
                }
            }
        }
        // A cache that holds every expert it can (the whole bank but one, ExpertResidency::max_frames: a build that
        // fits the card, such as UD-Q4_K_XL on a 32 GB Tesla V100) has nothing to stream. Lending only evicts
        // resident experts that decode then promotes back over the link: a 340-token prompt measured 4.6 s with the
        // lease (4.5% of its experts hit) against 0.3 s through the static route. A long prompt still gains from
        // the wide calls (full_cache_wide_min).
        if (full_cache && (full_cache_wide_min() == 0 || remaining < full_cache_wide_min())) { return false; }
        // A full cache's lease displaces exactly the experts decode had: reload them when it comes back (2.1 GB,
        // ~0.3 s at 6.7 GB/s) rather than leave decode to promote them a few per round.
        // (Volta, volta-revival port: set on every lease. Other cards leave the link's policy as it was set, unless a
        // full cache lends, which only NINFER_FULL_CACHE_WIDE_MIN turns on there.)
        if (kVoltaDefault || full_cache) { residency_->set_refill_on_return(refill_on_return_ || full_cache); }
        // The workspace of this prompt's widest call (not the planned wide_chunk columns), replayed
        // from the Forward's own allocations (Forward::call_workspace_bytes: 0.86 GiB at 3.9K
        // columns, where the configuration-only bound said 1.67). The keys stay the planned
        // envelope: Forward::attention runs the QSA selection at kv_.max_visible_keys, whose
        // scratch grows with it, so a smaller figure here would under-allocate the lent arena.
        const std::uint64_t stride  = residency_->frame_stride();
        const std::size_t tables    = align(stream_->table_bytes());
        const std::uint32_t can     = residency_->lendable();
        lease_width_                = 0;
        std::int32_t widest         = 0;
        std::size_t work            = 0;
        std::uint32_t work_frames   = 0;
        if constexpr (kCardProfile.moe_lease_narrower_calls) {
            // The widest call whose workspace and a minimal ring fit what can be lent: with Elastic KV
            // grown and RAM slots tight, a narrower wide call still beats the 1K-column static route.
            for (const std::int32_t cap : {wide_call(), 8192, 6144, 4096, 2048}) {
                const std::int32_t w = std::min({cap, wide_call(), remaining});
                const std::size_t bytes = std::min<std::size_t>(
                    plan_.wide_work, forward_->call_workspace_bytes(w, keys, DeviceExecutionView{nullptr, plan_.sms},
                                                                    forward_->residual_outside(work_.get(), w)));
                const auto frames = static_cast<std::uint32_t>((tables + bytes + stride - 1) / stride);
                if (can >= frames + kMinLendRing) {
                    widest = w; work = bytes; work_frames = frames;
                    break;
                }
            }
            if (widest == 0) { // a small cache: static calls through staging
                if (!lend_refusal_reported_) {
                    lend_refusal_reported_ = true;
                    diagnostic("prefill lend: " + std::to_string(can) + " frames lendable, too few for a wide call; " +
                               residency_->lend_room_summary());
                }
                return false;
            }
            if (widest < wide_call()) { lease_width_ = widest; }
            lease_work_ = work;
        } else {
            // This prompt's widest call or none.
            widest = std::min(wide_call(), remaining);
            work   = std::min<std::size_t>(
                plan_.wide_work, forward_->call_workspace_bytes(widest, keys, DeviceExecutionView{nullptr, plan_.sms}));
            lease_work_ = work;
            work_frames = static_cast<std::uint32_t>((tables + work + stride - 1) / stride);
            if (can < work_frames + 2) { return false; } // a small cache: static calls through staging
        }
        const std::uint32_t ring =
            std::min({2 * c_.moe->experts, (can - work_frames) & ~1U, ring_need(widest, work_frames)});
        try {
            lease_ = residency_->lend(work_frames + ring, device_.stream);
        } catch (const std::runtime_error& e) {
            // lend() undid itself; this prompt prefills through the static route instead of failing.
            diagnostic(std::string("prefill lend of ") + std::to_string(work_frames + ring) +
                       " frames refused (" + e.what() + "); static prefill route");
            lease_width_ = 0;
            return false;
        }
        lease_owner_    = cur_;
        auto* base      = static_cast<std::byte*>(lease_.memory.data);
        stream_tables_  = reinterpret_cast<std::int32_t*>(base);
        try {
            wide_work_ = std::make_unique<WorkspaceArena>(
                DeviceSpan{base + tables, static_cast<std::size_t>(work_frames) * stride - tables});
        } catch (...) {
            // No half-built lease: run_call dereferences wide_work_ whenever the lease is held.
            return_lease();
            throw;
        }
        ring_first_  = lease_.first + work_frames;
        ring_frames_ = ring;
        ++leases_;
        if (lease_.count != last_lease_) { // its size follows the prompt: say when it changes
            last_lease_ = lease_.count;
            char line[200];
            std::snprintf(line, sizeof(line),
                          "prefill lends %u expert frames (%.2f GiB: %u for %d-token calls, a ring of %u for streamed experts)",
                          lease_.count, static_cast<double>(lease_.memory.bytes) / (1ULL << 30), work_frames, widest,
                          ring);
            diagnostic(line);
        }
        return true;
    }

    // The stream ring this prompt's calls need: twice the most experts a layer streams (the layer
    // parities take a half each). A layer streams its non-resident experts less the cold set its
    // call leaves to the CPU (run_call's share of the widest call, which streams the most: 1 when
    // the CPU takes every miss; prefill promotes nothing, so the residency the calls see is the one
    // before the lend less the lend's evictions), counted from the residency before the lend, plus a margin for the experts the lend itself evicts (it
    // spreads them over the layers: their mean, three standard deviations and 8). A layer needing
    // more than its half stages the rest, as before. Each frame not lent keeps an expert cached
    // through the prompt: a 3.9K-token prompt needed 382 frames instead of 1024.
    std::uint32_t ring_need(std::int32_t widest, std::uint32_t work_frames) {
        int num = 0, den = 1;
        if (widest <= prefill_cpu_columns_ && prefill_cpu_share_live()) {
            const bool all = widest <= static_cast<std::int32_t>(options_.prefill_cpu_all_columns);
            num = all ? 1 : static_cast<int>(options_.prefill_cpu_share_num);
            den = all ? 1 : static_cast<int>(options_.prefill_cpu_share_den);
        }
        const std::uint32_t E = c_.moe->experts, layers = c_.num_hidden_layers;
        const std::int32_t* table = residency_->host_table();
        std::uint32_t most = 0;
        for (std::uint32_t l = 0; l < layers; ++l) {
            std::uint32_t n = 0;
            for (std::uint32_t e = 0; e < E; ++e) { n += table[static_cast<std::size_t>(l) * E + e] < 0 ? 1U : 0U; }
            const auto cold = static_cast<std::uint32_t>(
                ops::offloaded_moe::cpu_share_take(static_cast<int>(n), static_cast<int>(n), num, den));
            most = std::max(most, n - cold);
        }
        // The lend evicts work_frames + the ring; a first estimate of the ring sizes the margin.
        const double mean   = static_cast<double>(work_frames + 2 * most) / std::max(1U, layers);
        const auto margin   = static_cast<std::uint32_t>(std::ceil(mean + 3.0 * std::sqrt(mean))) + 8;
        return 2 * std::min(E, most + margin);
    }

    // Runs every step even when an earlier one threw, then rethrows the first failure. Used where a
    // wait (a device sync, a stream drain) precedes handing a lent run back: a failed wait must not
    // skip the give-back, or the frames stay lent for good. The give-back itself orders its copies
    // behind the compute stream, so returning after a failed wait is safe on a device that still
    // accepts work, and on one that does not nothing more can be corrupted.
    template <class... Steps>
    static void run_all(Steps&&... steps) {
        std::exception_ptr first;
        const auto one = [&first](auto& step) {
            try {
                step();
            } catch (...) {
                if (!first) { first = std::current_exception(); }
            }
        };
        (one(steps), ...);
        if (first) { std::rethrow_exception(first); }
    }

    // Returns the lease (the device has finished with it) and refills its frames. The frames go back
    // even when draining the expert stream fails; the lease stays valid only while the controller
    // still has them lent.
    void return_lease() {
        lease_width_ = 0;
        if (!has_wide_lease()) { return; }
        const std::size_t peak = wide_work_ ? wide_work_->peak_used() : 0;
        wide_peak_ = std::max(wide_peak_, peak);
        if (peak > lease_work_ && !lease_work_reported_) {
            // The lent arena's frames round the estimate up, so the call still fit; but the replay
            // in Forward::call_workspace_bytes no longer matches the forward's allocations.
            lease_work_reported_ = true;
            char line[200];
            std::snprintf(line, sizeof(line), "prefill workspace: a call peaked at %zu bytes, above the %zu estimated",
                          peak, lease_work_);
            diagnostic(line);
        }
        // The forward must never keep pointing at the lent arena destroyed below.
        if (forward_) { forward_->use_workspace(*work_); }
        wide_work_.reset();
        if (direct_wide_buf_.p != nullptr) {
            direct_wide_buf_ = DeviceBuffer{};
            return;
        }
        // device_.synchronize() does not cover the expert copy stream: an aborted wide call can leave
        // its copies running into the ring frames give_back is about to hand to the cache.
        auto drain  = [&] { if (stream_) { stream_->drain(); } };
        auto give   = [&] { refilled_ += residency_->give_back(lease_, device_.stream); }; // a lease implies a residency
        auto frames = [&] { frames_now_ = residency_->frames(); };
        run_all(drain, give, frames);
    }

    // ---------------------------------------------------------------- image input
    // Adapted from Infernix a3edb450 src/models/qwen4_exp/program/vision_program.cpp (plan_vision,
    // vision_reserve, vision_step, vision_release, stage_vision, stage_mtp_vision). Modified for
    // NInfer-3090: every item encodes in the prompt's first prefill unit in one lent window, which
    // goes back right after; the handoff's frames stay lent until the prompt's last call ran.

    // A lent run that goes back on every exit: when the scope unwinds (a failed encode, a later
    // lend() that throws) the device is drained and the frames returned, and a throw from that is
    // swallowed so it cannot replace the failure that unwound. `give_back()` is the success path.
    class ScopedLease {
    public:
        ScopedLease(ExpertResidency& residency, DeviceContext& device, ExpertResidency::FrameLease lease)
            : residency_(residency), device_(device), lease_(lease) {}
        ScopedLease(const ScopedLease&)            = delete;
        ScopedLease& operator=(const ScopedLease&) = delete;
        ~ScopedLease() {
            if (!lease_.valid()) { return; }
            // The give-back runs even when the sync failed: the lease must not outlive this scope
            // lent. ExpertResidency::give_back hands the frames to the controller before anything
            // else can throw, so a failure here leaves them returned.
            auto sync = [&] { device_.synchronize(); };
            auto give = [&] { (void)residency_.give_back(lease_, device_.stream); };
            try {
                run_all(sync, give);
            } catch (...) {}
        }
        [[nodiscard]] const ExpertResidency::FrameLease& lease() const noexcept { return lease_; }
        std::uint32_t give_back() { return residency_.give_back(lease_, device_.stream); }

    private:
        ExpertResidency& residency_;
        DeviceContext& device_;
        ExpertResidency::FrameLease lease_;
    };

    std::uint32_t frames_for(std::size_t bytes) const {
        const std::uint64_t stride = residency_->frame_stride();
        return static_cast<std::uint32_t>((bytes + stride - 1) / stride);
    }

    // Admission of a prompt with media: its items' control, the image tokens and the encode's
    // memory, refused when the expert cache could never lend that memory.
    void plan_vision(const qwen3_5::PreparedPromptData& data, BasePlanImpl& base) const {
        const auto& model = parameters_.model;
        if (!parameters_.vision || !model.vision_config() || !model.vision_layout() || plan_.io.vision_columns == 0) {
            throw std::invalid_argument("Qwen3.8-Flash-Next: images need an Engine started with --vision on an artifact "
                                        "converted with --mmproj");
        }
        const auto& config  = *model.vision_config();
        const std::size_t n = data.token_ids.size();
        if (data.positions.size() != 3 * n) {
            throw std::invalid_argument("Qwen3.8-Flash-Next: a prompt with media needs its M-RoPE positions");
        }
        const auto control_plan = qwen3_5::plan_vision_control(data, config);
        auto control = std::make_shared<qwen3_5::VisionControl>(qwen3_5::build_vision_control(data, control_plan, 0));
        std::vector<std::size_t> merged;
        for (std::size_t k = 0; k < control->items.size(); ++k) {
            const auto& item    = control->items[k];
            const auto& payload = data.media_payloads.at(k);
            if (!payload || payload->patch_elements != item.patch_count * config.patch_width()) {
                throw std::invalid_argument("Qwen3.8-Flash-Next: an image's patches do not match its grid");
            }
            merged.push_back(item.merged_count);
            for (const std::int32_t token : item.scatter_indices) { base.visual.push_back(static_cast<std::uint32_t>(token)); }
        }
        if (!std::is_sorted(base.visual.begin(), base.visual.end())) {
            throw std::logic_error("Qwen3.8-Flash-Next: the image tokens are not in prompt order");
        }
        base.vision_plan = execution::plan_vision_pass(config, *parameters_.vision, *model.vision_layout(), merged);
        if (base.vision_plan.tokens != base.visual.size()) {
            throw std::logic_error("Qwen3.8-Flash-Next: the encode plan disagrees with the image tokens");
        }
        if (vision_arena_.p != nullptr) {
            // --partial-ram-residency: the arena, not lent frames. The frontend downscales each image
            // to fit it alone (vision_arena_item_tokens), so only several images together can overflow.
            const std::uint64_t need = execution::vision_arena_bytes(base.vision_plan);
            if (need > vision_arena_.bytes) {
                // A RequestError, so the server answers 400 (a client fault, not one to retry) rather
                // than 500.
                throw RequestError(
                    RequestErrorKind::MediaBudgetExceeded,
                    model_label(c_) + ": the images need " + std::to_string(need >> 20) +
                        " MiB of device memory to encode, more than the " + std::to_string(vision_arena_.bytes >> 20) +
                        " MiB image buffer of --partial-ram-residency holds (" + std::to_string(base.vision_plan.tokens) +
                        " image tokens): send fewer or smaller images in one request");
            }
        } else if (const std::uint32_t need = frames_for(base.vision_plan.window_bytes) + frames_for(base.vision_plan.handoff_bytes),
                   most = residency_->frames() - residency_->frames() / 4;
                   need > most) {
            throw RequestError(
                RequestErrorKind::MediaBudgetExceeded,
                model_label(c_) + ": the images need " +
                    std::to_string((static_cast<std::uint64_t>(need) * residency_->frame_stride()) >> 20) +
                    " MiB of device memory to encode, more than the expert cache can lend (" +
                    std::to_string((static_cast<std::uint64_t>(most) * residency_->frame_stride()) >> 20) +
                    " MiB): send fewer or smaller images");
        }
        base.rope_positions = data.positions;
        base.rope_delta     = data.rope_delta;
        base.vision         = std::move(control);
        base.payloads       = data.media_payloads;
    }

    // The prompt's images through the tower, before its first prefill call: the handoff and the
    // window are lent by the expert cache, the window goes back once the encode completes.
    // The images this lane encodes: those that end at or after `reused` (earlier ones are in the
    // restored KV; no checkpoint frontier falls inside an image), with their tokens and plan.
    void plan_lane_vision(const BasePlanImpl& base, std::uint32_t reused) {
        if (!base.vision) { return; }
        if (reused == 0) {
            for (std::size_t k = 0; k < base.vision->items.size(); ++k) { L().vision_items.push_back(k); }
            L().visual      = base.visual;
            L().vision_plan = base.vision_plan;
            return;
        }
        std::vector<std::size_t> merged;
        for (std::size_t k = 0; k < base.vision->items.size(); ++k) {
            const auto& item = base.vision->items[k];
            if (item.scatter_indices.empty() || static_cast<std::uint32_t>(item.scatter_indices.back()) < reused) { continue; }
            if (static_cast<std::uint32_t>(item.scatter_indices.front()) < reused) {
                throw std::logic_error("Qwen3.8-Flash-Next: a resumed frontier falls inside an image");
            }
            L().vision_items.push_back(k);
            merged.push_back(item.merged_count);
            for (const std::int32_t token : item.scatter_indices) { L().visual.push_back(static_cast<std::uint32_t>(token)); }
        }
        if (!L().vision_items.empty()) {
            const auto& model = parameters_.model;
            L().vision_plan =
                execution::plan_vision_pass(*model.vision_config(), *parameters_.vision, *model.vision_layout(), merged);
        }
    }

    void encode_lane_vision() {
        const auto& base = *L().base;
        if (L().vision_items.empty() || L().vision_encoded) { return; }
        const auto& plan  = L().vision_plan;
        const auto& model = parameters_.model;
        const nvtx::ScopedRange range(nvtx::Name::VisionEncode, nvtx::Category::Vision);
        // Leases go back in the order they were lent: another lane's wide run goes back first (its
        // next call lends again).
        if (lease_.valid()) {
            device_.synchronize();
            return_lease();
        }
        if (vision_arena_.p != nullptr) {
            encode_lane_vision_in_arena();
            return;
        }
        const std::uint32_t handoff_frames = frames_for(plan.handoff_bytes), window_frames = frames_for(plan.window_bytes);
        if (handoff_frames + window_frames > residency_->lendable()) {
            throw std::runtime_error("Qwen3.8-Flash-Next: the expert cache cannot lend the " +
                                     std::to_string((static_cast<std::uint64_t>(handoff_frames + window_frames) *
                                                     residency_->frame_stride()) >> 20) +
                                     " MiB the images need now (a long context holds the rest): send a smaller image");
        }
        // Everything that can throw without a lease is done first, so no lent frame is held across it.
        std::vector<execution::VisionEncodeItem> items;
        for (const std::size_t k : L().vision_items) {
            items.push_back({base.payloads.at(k)->span(), &base.vision->items[k]});
        }
        const auto start    = Clock::now();
        L().vision_lease = residency_->lend(handoff_frames, device_.stream); // release_lane returns it
        // The window goes back on every exit, including a throw from the encode or the sync.
        ScopedLease window(*residency_, device_, residency_->lend(window_frames, device_.stream));
        L().vision_handoff = Tensor(L().vision_lease.memory.data, DType::BF16,
                                      {plan.out, static_cast<std::int32_t>(plan.tokens)});
        L().vision_uploaded = execution::encode_vision(device_, *model.vision_config(), *parameters_.vision,
                                                         *model.vision_layout(), model.pinned_weights(), items, plan,
                                                         window.lease().memory, L().vision_handoff, device_.stream);
        device_.synchronize();
        L().vision_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        refilled_ += window.give_back();
        frames_now_          = residency_->frames();
        L().vision_encoded = true;
        char line[240];
        std::snprintf(line, sizeof(line),
                      "vision: %zu image(s), %u tokens encoded in %.1f ms (window %.0f MiB and handoff %.1f MiB lent "
                      "from %u expert frames, %.0f MiB of the tower streamed)",
                      items.size(), plan.tokens, L().vision_seconds * 1e3,
                      static_cast<double>(plan.window_bytes) / (1 << 20), static_cast<double>(plan.handoff_bytes) / (1 << 20),
                      handoff_frames + window_frames, static_cast<double>(L().vision_uploaded) / (1 << 20));
        diagnostic(line);
    }

    // The handoff and the window in the vision arena (--partial-ram-residency): the handoff at its
    // start, held until the prompt's last call ran (one lane at a time, as with lent frames), the
    // window after it. Nothing is lent, so the expert cache keeps every frame and its promotions.
    struct ArenaPass {
        DeviceSpan handoff, window;
    };
    ArenaPass arena_pass(const execution::VisionPassPlan& plan) const {
        const std::uint64_t need = execution::vision_arena_bytes(plan);
        if (need > vision_arena_.bytes) {
            throw std::runtime_error(model_label(c_) + ": the images need " + std::to_string(need >> 20) +
                                     " MiB to encode, more than the " + std::to_string(vision_arena_.bytes >> 20) +
                                     " MiB image buffer holds: send fewer or smaller images");
        }
        auto* const base             = static_cast<std::byte*>(vision_arena_.p);
        const std::uint64_t at       = need - plan.window_bytes; // the handoff, 256-aligned
        return {{base, plan.handoff_bytes}, {base + at, vision_arena_.bytes - at}};
    }

    void encode_lane_vision_in_arena() {
        const auto& base  = *L().base;
        const auto& plan  = L().vision_plan;
        const auto& model = parameters_.model;
        const ArenaPass pass = arena_pass(plan);
        std::vector<execution::VisionEncodeItem> items;
        for (const std::size_t k : L().vision_items) {
            items.push_back({base.payloads.at(k)->span(), &base.vision->items[k]});
        }
        const auto start    = Clock::now();
        L().vision_in_arena = true; // return_vision (release_lane on a throw) lets it go
        L().vision_handoff  = Tensor(pass.handoff.data, DType::BF16, {plan.out, static_cast<std::int32_t>(plan.tokens)});
        L().vision_uploaded = execution::encode_vision(device_, *model.vision_config(), *parameters_.vision,
                                                       *model.vision_layout(), model.pinned_weights(), items, plan,
                                                       pass.window, L().vision_handoff, device_.stream);
        device_.synchronize();
        L().vision_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        L().vision_encoded = true;
        char line[240];
        std::snprintf(line, sizeof(line),
                      "vision: %zu image(s), %u tokens encoded in %.1f ms (window %.0f MiB and handoff %.1f MiB in the "
                      "%.0f MiB image buffer, %.0f MiB of the tower streamed)",
                      items.size(), plan.tokens, L().vision_seconds * 1e3,
                      static_cast<double>(plan.window_bytes) / (1 << 20), static_cast<double>(plan.handoff_bytes) / (1 << 20),
                      static_cast<double>(vision_arena_.bytes) / (1 << 20), static_cast<double>(L().vision_uploaded) / (1 << 20));
        diagnostic(line);
    }

    // One encode of a blank image of the processor's smallest size (16 x 16 patches) at startup, in
    // lent frames like a request's (in the vision arena with --partial-ram-residency): the tower's kernels and Linear routes set themselves up here
    // (2-7 s measured on the first image of a process) instead of in the first request.
    void warm_vision() {
        if (!parameters_.vision || (expert_frames() == 0 && vision_arena_.p == nullptr)) { return; }
        const auto& model  = parameters_.model;
        const auto& config = *model.vision_config();
        const std::int32_t side = 16;
        qwen3_5::PreparedPromptData prompt;
        const std::size_t patches = static_cast<std::size_t>(side) * side, merged = patches / 4;
        prompt.token_types.assign(merged + 2, 0);
        std::fill(prompt.token_types.begin() + 1, prompt.token_types.begin() + 1 + static_cast<std::ptrdiff_t>(merged),
                  static_cast<std::uint8_t>(qwen3_5::PromptModality::Image));
        prompt.token_ids.assign(prompt.token_types.size(), 0);
        prompt.vision_items.push_back(qwen3_5::VisionItem{.modality    = qwen3_5::PromptModality::Image,
                                                          .grid        = {.temporal = 1, .height = side, .width = side},
                                                          .patch_begin = 0,
                                                          .patch_count = patches,
                                                          .token_spans = {{1, merged}}});
        prompt.prepare.media_items   = 1;
        prompt.prepare.raw_patches   = patches;
        prompt.prepare.vision_tokens = merged;
        const auto control = qwen3_5::build_vision_control(prompt, qwen3_5::plan_vision_control(prompt, config), 0);
        const std::vector<std::uint16_t> blank(patches * config.patch_width(), 0);
        const std::size_t counts[] = {merged};
        const auto plan = execution::plan_vision_pass(config, *parameters_.vision, *model.vision_layout(), counts);
        const execution::VisionEncodeItem item{blank, &control.items.front()};
        if (vision_arena_.p != nullptr) {
            if (execution::vision_arena_bytes(plan) > vision_arena_.bytes) { return; }
            const auto start     = Clock::now();
            const ArenaPass pass = arena_pass(plan);
            Tensor handoff(pass.handoff.data, DType::BF16, {plan.out, static_cast<std::int32_t>(plan.tokens)});
            (void)execution::encode_vision(device_, config, *parameters_.vision, *model.vision_layout(), model.pinned_weights(),
                                           std::span<const execution::VisionEncodeItem>(&item, 1), plan, pass.window,
                                           handoff, device_.stream);
            device_.synchronize();
            char line[120];
            std::snprintf(line, sizeof(line), "vision: tower warmed up in %.1f s",
                          std::chrono::duration<double>(Clock::now() - start).count());
            diagnostic(line);
            return;
        }
        const std::uint32_t handoff_frames = frames_for(plan.handoff_bytes), window_frames = frames_for(plan.window_bytes);
        if (handoff_frames + window_frames > residency_->lendable()) { return; }
        const auto start = Clock::now();
        ScopedLease handoff_lease(*residency_, device_, residency_->lend(handoff_frames, device_.stream));
        ScopedLease window(*residency_, device_, residency_->lend(window_frames, device_.stream));
        Tensor handoff(handoff_lease.lease().memory.data, DType::BF16, {plan.out, static_cast<std::int32_t>(plan.tokens)});
        (void)execution::encode_vision(device_, config, *parameters_.vision, *model.vision_layout(), model.pinned_weights(),
                                       std::span<const execution::VisionEncodeItem>(&item, 1), plan, window.lease().memory,
                                       handoff, device_.stream);
        device_.synchronize();
        (void)window.give_back();
        (void)handoff_lease.give_back();
        char line[120];
        std::snprintf(line, sizeof(line), "vision: tower warmed up in %.1f s",
                      std::chrono::duration<double>(Clock::now() - start).count());
        diagnostic(line);
    }

    // Returns the handoff's frames once the device has run the prompt's calls.
    void return_vision() {
        if (L().vision_in_arena) {
            // Nothing to give back: the next encode reuses the arena on the same stream, after this
            // prompt's calls.
            L().vision_in_arena = false;
            L().vision_handoff  = Tensor{};
            return;
        }
        if (!L().vision_lease.valid()) { return; }
        // Another lane's wide run sits above this handoff: it goes back first.
        if (lease_.valid() && lease_owner_ != cur_) {
            device_.synchronize();
            return_lease();
        }
        refilled_ += residency_->give_back(L().vision_lease, device_.stream);
        frames_now_          = residency_->frames();
        L().vision_handoff = Tensor{};
    }

    // The image columns of call [begin, begin + width): their handoff slice and call-local columns
    // (written to the io block the call uploads), or null when the call holds no image token.
    const execution::VisionInput* stage_vision(std::int32_t begin, std::int32_t width) {
        if (!holds_handoff(L()) || L().visual.empty()) { return nullptr; }
        auto* words = reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(io_host_.data()) + plan_.io.vision_columns);
        const auto a = static_cast<std::uint32_t>(begin), b = static_cast<std::uint32_t>(begin + width);
        const VisualSlice slice =
            visual_slice(L().visual, a, b, a, std::span<std::int32_t>(words, static_cast<std::size_t>(width)));
        if (slice.count == 0) { return nullptr; }
        const std::int32_t out = L().vision_handoff.ne[0];
        auto* base             = static_cast<std::byte*>(io_device_.p);
        vision_input_ = {Tensor(static_cast<std::byte*>(L().vision_handoff.data) + 2ULL * out * slice.first,
                                DType::BF16, {out, static_cast<std::int32_t>(slice.count)}),
                         Tensor(base + plan_.io.vision_columns, DType::I32, {static_cast<std::int32_t>(slice.count)})};
        return &vision_input_;
    }

    // The drafter cells' image columns: cell c of sub-chunk k (cells first + K k ...) takes the
    // token after it, so its columns are the image tokens in [first + K k + 1, + n_k + 1). Null when
    // no cell's next token is an image token.
    const execution::VisionInput* stage_mtp_vision(std::int32_t first, std::int32_t cells, std::int32_t K) {
        if (!holds_handoff(L()) || L().visual.empty() || cells <= 0) { return nullptr; }
        const std::int32_t subchunks = (cells + K - 1) / K;
        const std::int32_t out = L().vision_handoff.ne[0];
        auto* words = reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(io_host_.data()) + plan_.io.mtp_vision_columns);
        auto* base  = static_cast<std::byte*>(io_device_.p);
        mtp_vision_inputs_.assign(static_cast<std::size_t>(subchunks), execution::VisionInput{});
        bool any = false;
        for (std::int32_t k = 0; k < subchunks; ++k) {
            const std::int32_t n   = std::min(K, cells - k * K);
            const auto lo          = static_cast<std::uint32_t>(first + k * K + 1);
            const std::size_t at   = static_cast<std::size_t>(k) * K;
            const VisualSlice slice = visual_slice(L().visual, lo, lo + static_cast<std::uint32_t>(n), lo,
                                                   std::span<std::int32_t>(words + at, static_cast<std::size_t>(n)));
            if (slice.count == 0) { continue; }
            any = true;
            mtp_vision_inputs_[static_cast<std::size_t>(k)] = {
                Tensor(static_cast<std::byte*>(L().vision_handoff.data) + 2ULL * out * slice.first, DType::BF16,
                       {out, static_cast<std::int32_t>(slice.count)}),
                Tensor(base + plan_.io.mtp_vision_columns + 4 * at, DType::I32, {static_cast<std::int32_t>(slice.count)})};
        }
        return any ? mtp_vision_inputs_.data() : nullptr;
    }

    // A call's inputs at their fixed addresses. A decode or verification round (`round`, width
    // columns of logits) also exports its final residuals for the drafter; a verification round
    // passes its records.
    execution::ForwardBatch batch(std::int32_t width, bool round = false,
                                  const execution::ForwardVerify* verify = nullptr) const {
        const auto& io = plan_.io;
        auto* base     = static_cast<std::byte*>(io_device_.p);
        execution::ForwardBatch b;
        b.ids              = Tensor(base + io.ids, DType::I32, {width});
        b.positions        = Tensor(base + io.positions, DType::I32, {width});
        b.rope_positions   = Tensor(base + io.rope, DType::I32, {width, 3});
        b.block_start_rope = Tensor(base + io.block_rope, DType::I32, {3});
        b.logit_columns    = Tensor(base + io.logit_columns, DType::I32, {round ? width : 1});
        if (steering_table_.directions != nullptr) { b.steer = Tensor(base + io.steer, DType::I32, {width}); }
        if (lora_table_) { b.lora = Tensor(base + io.lora, DType::I32, {1}); }
        b.ngram_rows       = ngram_rows_view(base + io.ngram, width);
        b.verify           = verify;
        if (round && plan_.drafts > 0) {
            b.residual_out = Tensor(static_cast<std::byte*>(spec_backing_.p) + plan_.spec.residuals, DType::BF16,
                                    {dim(c_.residual_width()), width});
        }
        return b;
    }

    // One eager call over positions [begin, begin + width): stage, table, forward. Not synchronized.
    // A wide call allocates from the lent workspace and streams its non-resident experts. With MTP
    // the call also writes the drafter's cells of its positions.
    void run_call(std::int32_t begin, std::int32_t width, bool wide) {
        const HostRange range(wide ? "qwen4.prefill_call.wide" : "qwen4.prefill_call.static");
        stage_inputs(begin, width);
        cache_before_round(device_.stream);
        auto b = batch(width);
        // stage_inputs: positions begin .. begin + width - 1. Volta only (volta-revival port): other cards' QSA
        // selection keeps the envelope's score rows.
        if (kVoltaDefault) { b.positions_end = static_cast<std::uint32_t>(begin + width); }
        // --prefill-cpu-share: the call hands the CPU its share of each layer's misses (a call wider
        // than the prefill channel's columns stays on the GPU). A streamed call first leaves each
        // layer's predicted-cold experts out of the stream (ExpertStream::Share), so they are misses.
        b.cpu_share = width <= prefill_cpu_columns_ && prefill_cpu_share_live();
        // --prefill-cpu-all-columns: a short call's misses see few tokens each, so the CPU takes them all.
        const bool all_to_cpu = b.cpu_share && width <= static_cast<std::int32_t>(options_.prefill_cpu_all_columns);
        forward_->set_prefill_cpu_all(all_to_cpu);
        if (b.cpu_share) {
            arm_cpu_error(true);
        } else {
            cpu_error_word_.skip();
        }
        if (mtp_chunk_) { b.mtp_chunk = &*mtp_chunk_; }
        b.vision = call_vision_;
        // The forward in two parts around the n-gram read: the front (the layers before the PLE
        // layer, the only reader of the rows) and the expert stream's first copies are queued
        // before the read, so a call whose rows were not prefetched (a prompt's first) reads them
        // from the volume while the device and the link work.
        const std::uint32_t split = forward_->rows_layer();
        const auto forward        = [&] {
            forward_->run_front(b, split);
            upload_rows(begin, width);
            forward_->run_back(b, split, logits32_);
        };
        if (!wide) {
            const bool partial_stream =
                stream_ && residency_ && residency_->partial() && residency_->stream_ring_frames() >= 2 &&
                width >= kStreamMinColumns;
            if (!partial_stream) {
                forward();
            } else {
                try {
                    execution::ExpertStream::Share share;
                    if (b.cpu_share) {
                        residency_->use_counts(stream_counts_);
                        int share_num = all_to_cpu ? 1 : static_cast<int>(options_.prefill_cpu_share_num);
                        int share_den = all_to_cpu ? 1 : static_cast<int>(options_.prefill_cpu_share_den);
                        static const int cold_share_pct = [] {
                            const char* v = std::getenv("NINFER_PARTIAL_STREAM_COLD_SHARE_PCT");
                            if (v == nullptr || *v == '\0') { return -1; }
                            return std::clamp(std::atoi(v), 0, 100);
                        }();
                        if (!all_to_cpu && cold_share_pct >= 0) {
                            share_num = cold_share_pct;
                            share_den = 100;
                        }
                        share = {share_num, share_den, stream_counts_.data()};
                    }
                    stream_->begin(residency_->host_table(),
                                   static_cast<std::int32_t*>(partial_stream_tables_.p),
                                   residency_->stream_ring_first(), residency_->stream_ring_frames(), device_.stream,
                                   share);
                    forward();
                } catch (...) {
                    stream_->drain();
                    stream_->end();
                    throw;
                }
                stream_->end();
            }
        } else {
            // The static arena is idle during a wide call: the call's residual goes there when it fits.
            forward_->use_workspace(*wide_work_, work_.get());
            const bool streaming = ring_frames_ > 0 && stream_tables_ != nullptr;
            try {
                if (streaming) {
                    execution::ExpertStream::Share share;
                    if (b.cpu_share) {
                        residency_->use_counts(stream_counts_);
                        share = {all_to_cpu ? 1 : static_cast<int>(options_.prefill_cpu_share_num),
                                 all_to_cpu ? 1 : static_cast<int>(options_.prefill_cpu_share_den), stream_counts_.data()};
                    }
                    stream_->begin(residency_->host_table(), stream_tables_, ring_first_, ring_frames_, device_.stream,
                                   share);
                }
                forward();
            } catch (...) {
                if (streaming) { stream_->end(); }
                forward_->use_workspace(*work_);
                throw;
            }
            if (streaming) { stream_->end(); }
            forward_->use_workspace(*work_);
        }
        ops::cast_fp32_to_bf16(logits32_, logits16_, device_.stream);
        // The call's last column stays with the lane: its checkpoints (and an exact hit's first
        // token) read it, and another lane's rounds overwrite logits16_ before they would.
        CUDA_CHECK(cudaMemcpyAsync(lane_logits_ptr(cur_), logits16_.data, 2ULL * c_.vocab_size, cudaMemcpyDeviceToDevice,
                                   device_.stream));
    }

    std::byte* lane_logits_ptr(std::uint32_t lane) const noexcept {
        return static_cast<std::byte*>(lane_logits_.data) + 2ULL * c_.vocab_size * lane;
    }

    // One part of the decode forward: eager on the lane's first round (the kernels' one-time setup
    // runs outside a capture), then each part captured once and replayed. The front runs the layers
    // before the PLE layer, the back the rest and the head. Inputs were staged at fixed addresses.
    enum class Part : std::uint8_t { Front, Back };
    void run_decode(Part part) {
        const std::uint32_t split = forward_->rows_layer();
        const auto body = [this, part, split] {
            if (part == Part::Front) {
                forward_->run_front(batch(1, true), split);
                return;
            }
            forward_->run_back(batch(1, true), split, logits32_);
            ops::cast_fp32_to_bf16(logits32_, logits16_, device_.stream);
        };
        if (part == Part::Front) {
            replay(G().front_graph, G().front_exec, G().front_runs, body);
        } else {
            replay(G().back_graph, G().back_exec, G().back_runs, body);
        }
    }
    // --ngram-flag-wait: the same forward as one graph, the front and the back around the wait for
    // the round's rows (wait_for_rows); the host reads them after the launch (gather_rows).
    void run_decode_round() {
        const std::uint32_t split = forward_->rows_layer();
        launch_round(
            G().round_graph, G().round_exec,
            [this, split] {
                forward_->run_front(batch(1, true), split);
                wait_for_rows(1);
                forward_->run_back(batch(1, true), split, logits32_);
                ops::cast_fp32_to_bf16(logits32_, logits16_, device_.stream);
            },
            g_ngram_flag_rounds);
    }

    // ---------------------------------------------------------------- token log-probabilities
    // OpenAI logprobs / top_logprobs, as the Qwen3.5 Program computes them (ops::top_logprobs): every licensed or
    // sampled token's log-probability and the top alternatives come from the target's BF16 logits at its position,
    // the raw distribution over the public vocabulary, before temperature, presence/frequency penalties, the
    // grammar mask and top-k/top-p/min-p. A verification round takes them from its verify columns, so an accepted
    // draft (MTP, DFlash2 or an n-gram copy) carries the target's distribution, never the drafter's. The Op runs
    // eagerly after the round's sampling or acceptance, outside every captured graph, and only in a round with a
    // row that asks: a round with none launches nothing.

    std::optional<std::uint32_t> lane_logprobs(std::uint32_t lane) const {
        const auto& base = lanes_[lane].base;
        return base != nullptr ? base->logprobs_top_k : std::nullopt;
    }

    // A round over `lanes` (row order) with `columns` logits columns, row r's from r * stride. Returns whether one
    // of its rows asks (the round's k is then the most alternatives any of them asks for, at least one). Every
    // round that samples or accepts starts here, so a round that threw before its PendingBatch leaves nothing for
    // the next.
    bool begin_logprobs(std::span<const std::uint32_t> lanes, std::int32_t columns, std::uint32_t stride) {
        logprobs_round_ = {};
        std::optional<std::uint32_t> top;
        for (const std::uint32_t lane : lanes) {
            if (const auto k = lane_logprobs(lane)) { top = std::max(top.value_or(0U), *k); }
        }
        if (!top) { return false; }
        if (columns <= 0 || static_cast<std::size_t>(columns) > logits_capacity_columns_ || lanes.size() > kMaximumLanes ||
            *top > static_cast<std::uint32_t>(ops::kTopLogprobsMaxK)) {
            throw std::logic_error("Qwen3.8-Flash-Next: a logprobs round is outside its planned columns");
        }
        logprobs_round_.k       = std::max<std::int32_t>(1, static_cast<std::int32_t>(*top));
        logprobs_round_.columns = columns;
        logprobs_round_.stride  = stride;
        logprobs_round_.rows    = lanes.size();
        std::copy(lanes.begin(), lanes.end(), logprobs_round_.lanes.begin());
        return true;
    }

    // Enqueues the log-probabilities of the round's columns [first, first + n) from BF16 logits [V, n] and the
    // tokens chosen there (I32 [n]).
    void enqueue_logprobs(const Tensor& logits, const Tensor& tokens, std::int32_t first) {
        const auto& round = logprobs_round_;
        const std::int32_t n = tokens.ne[0];
        if (round.k == 0 || logits.ne[1] != n || first < 0 || n <= 0 || first + n > round.columns) {
            throw std::logic_error("Qwen3.8-Flash-Next: logprobs columns do not match the round's logits");
        }
        const auto at = static_cast<std::size_t>(first);
        const auto k  = static_cast<std::size_t>(round.k);
        Tensor chosen(logprobs_chosen_ + at, DType::FP32, {n});
        Tensor ids(logprobs_ids_ + at * k, DType::I32, {round.k, n});
        Tensor values(logprobs_values_ + at * k, DType::FP32, {round.k, n});
        ops::top_logprobs(logits, tokens, plan_.token_domain, round.k, chosen, ids, values, device_.stream);
    }

    // The round's PendingBatch with each asking row's entries: one per licensed token, in order (the round has
    // synchronized). A round nobody asked in passes through untouched.
    PendingBatch with_logprobs(PendingBatch&& pending) {
        const LogprobsRound round = std::exchange(logprobs_round_, LogprobsRound{});
        if (round.k == 0) { return std::move(pending); }
        const auto rows = ContractAccess::rows(pending);
        if (rows.size() != round.rows) {
            throw std::logic_error("Qwen3.8-Flash-Next: logprobs rows do not match the round's");
        }
        const auto columns = static_cast<std::size_t>(round.columns);
        const auto k       = static_cast<std::size_t>(round.k);
        std::vector<float> chosen(columns), values(k * columns);
        std::vector<TokenId> ids(k * columns);
        const cudaStream_t s = device_.stream;
        CUDA_CHECK(cudaMemcpyAsync(chosen.data(), logprobs_chosen_, chosen.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(ids.data(), logprobs_ids_, ids.size() * sizeof(TokenId), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(values.data(), logprobs_values_, values.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        const LogprobsColumns view{chosen, ids, values, static_cast<std::uint32_t>(k)};
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const std::uint32_t lane = round.lanes[row];
            if (ContractAccess::lane(rows[row]) != lane) {
                throw std::logic_error("Qwen3.8-Flash-Next: logprobs rows do not match the round's");
            }
            const auto top = lane_logprobs(lane);
            if (!top) { continue; }
            ContractAccess::token_logprobs(
                pending, row,
                row_logprobs(view, row * round.stride, static_cast<std::size_t>(ContractAccess::licensed(pending, row)),
                             std::min<std::uint32_t>(*top, static_cast<std::uint32_t>(k))));
        }
        return std::move(pending);
    }

    // Samples the next token from the last call's logits (`logits`, or the shared logits16_) at
    // `position` into sampled_, with the row's grammar mask when constrained. Returns whether the
    // grammar has a dead end there.
    bool sample(std::int32_t position, runtime::TokenMaskProvider* masks, const Tensor* logits = nullptr) {
        ops::SamplingConfig config = L().sampling;
        std::uint32_t dead         = 0;
        if (masks != nullptr && masks->constrained(0)) {
            auto* words = static_cast<std::uint32_t*>(mask_host_.data());
            dead        = masks->fill(0, {}, std::span<std::uint32_t>(words, plan_.mask_words));
            upload_pinned(masks_, words, 4 * plan_.mask_words, device_.stream);
            masks->uploaded(0, 4 * plan_.mask_words);
            config.mask = {masks_, static_cast<std::int32_t>(plan_.mask_words)};
        }
        auto* host_config = static_cast<ops::SamplingConfig*>(config_host_.data());
        *host_config      = config;
        upload_pinned(configs_, host_config, sizeof(ops::SamplingConfig), device_.stream);
        upload_pinned(sample_position_.data, &position_word(0, position), 4, device_.stream);
        // The forward's workspace is free once its kernels precede these in stream order.
        work_->reset();
        ops::sample(logits != nullptr ? *logits : logits16_, sampled_, plan_.token_domain, configs_, sample_position_,
                    ops::kSamplePurposeDecode, *work_, device_.stream);
        if (begin_logprobs({&cur_, 1}, 1, 1)) { enqueue_logprobs(logits != nullptr ? *logits : logits16_, sampled_, 0); }
        CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), sampled_.data, 4, cudaMemcpyDeviceToHost, device_.stream));
        return (dead & 1U) != 0;
    }

    // Row `row`'s sampling position word (after the sampled tokens in the small pinned block).
    std::int32_t& position_word(std::size_t row, std::int32_t position) {
        auto* word = reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(host_token_.data()) + 32) + row;
        *word      = position;
        return *word;
    }

    TokenId sampled_token(std::size_t row = 0) const {
        const TokenId token = static_cast<const std::int32_t*>(host_token_.data())[row];
        if (token < 0 || token >= plan_.token_domain) {
            throw std::runtime_error("Qwen3.8-Flash-Next: the forward produced non-finite logits (sampled " +
                                     std::to_string(token) + ")");
        }
        return token;
    }

    // ---------------------------------------------------------------- a plain round over several lanes
    // Each row is one lane's next token; the forward decodes them in one call (Forward::run_rows),
    // and every row's logits are bitwise those of that lane decoding alone (the column-invariant
    // Ops). The drafter is not run: its cells are written from the round's exported residuals when
    // the tokens commit (mtp_catch_up_row), so a lane that decodes alone afterwards drafts as before.
    PendingBatch decode_rows(std::span<const SequenceHandle> sequences, runtime::ExecutionTiming* failed,
                             runtime::TokenMaskProvider* masks, Clock::time_point start) {
        const nvtx::ScopedRange range(nvtx::Name::DecodeOrdinaryRound, nvtx::Category::Decode);
        const auto B = static_cast<std::int32_t>(sequences.size());
        for (std::int32_t b = 0; b < B; ++b) {
            round_lanes_[static_cast<std::size_t>(b)] = ContractAccess::lane(sequences[static_cast<std::size_t>(b)]);
        }
        try {
            std::array<bool, kMaximumLanes> constraint_failed{};
            const std::span<const std::uint32_t> lanes(round_lanes_.data(), static_cast<std::size_t>(B));
            if (plan_.drafts > 0) {
                // Each drafter's pending cell first (after a prompt), the round's cell at commit.
                for (std::int32_t b = 0; b < B; ++b) {
                    select_lane(lanes[static_cast<std::size_t>(b)]);
                    const bool written = L().mtp_live && L().mtp_cells < L().state_tokens;
                    mtp_write_pending();
                    // The staging block of the drafter's words is rewritten by the next lane's.
                    if (written) { device_.synchronize(); }
                    round_catch_up_[static_cast<std::size_t>(b)] = L().mtp_live;
                    ++L().speculative.fallback_steps;
                }
            }
            stage_rows_inputs(lanes);
            cache_before_round(device_.stream);
            run_rows_part(lanes, Part::Front);
            {
                const nvtx::ScopedRange rows(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode);
                const std::size_t bytes = read_rows_of(lanes);
                upload_pinned(static_cast<std::byte*>(io_device_.p) + plan_.io.ngram,
                              static_cast<std::byte*>(io_host_.data()) + plan_.io.ngram, bytes, device_.stream);
            }
            run_rows_part(lanes, Part::Back);
            for (std::int32_t b = 0; b < B; ++b) { ++lanes_[lanes[static_cast<std::size_t>(b)]].state_tokens; }
            sample_rows(lanes, masks, constraint_failed);
            cache_route_download(device_.stream, B);
            const auto wait = Clock::now();
            {
                const nvtx::ScopedRange waiting(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Decode);
                device_.synchronize();
            }
            runtime::ExecutionTiming timing;
            timing.device_wait_ns = elapsed_ns(wait);
            for (std::int32_t b = 0; b < B; ++b) { round_tokens_[static_cast<std::size_t>(b)] = sampled_token(static_cast<std::size_t>(b)); }
            deferred_ = true; // the round's cache update runs at commit
            pending_  = ++transaction_;
            timing.submit_host_ns = elapsed_ns(start) - timing.device_wait_ns;
            for (std::int32_t b = 0; b < B; ++b) {
                Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
                lane.phase = Phase::Pending;
                lane.decode_ns += elapsed_ns(start);
            }
            ++decode_rounds_;
            ++rows_rounds_;
            return with_logprobs(ContractAccess::make_rows(this, pending_, sequences,
                                                           {round_tokens_.data(), static_cast<std::size_t>(B)}, timing,
                                                           {constraint_failed.data(), static_cast<std::size_t>(B)}));
        } catch (...) {
            if (failed != nullptr) { failed->submit_host_ns += elapsed_ns(start); }
            for (std::int32_t b = 0; b < B; ++b) {
                select_lane(round_lanes_[static_cast<std::size_t>(b)]);
                release_lane();
            }
            throw;
        }
    }

    // The rows' input words: each lane's pending token, its position, RoPE words and pooled-block
    // start, and its slot.
    void stage_rows_inputs(std::span<const std::uint32_t> lanes) {
        const auto& io   = plan_.io;
        auto* host       = static_cast<std::byte*>(io_host_.data());
        const auto B     = static_cast<std::int32_t>(lanes.size());
        auto* ids        = reinterpret_cast<std::int32_t*>(host + io.ids);
        auto* pos        = reinterpret_cast<std::int32_t*>(host + io.positions);
        auto* rope       = reinterpret_cast<std::int32_t*>(host + io.rope);
        auto* slots      = reinterpret_cast<std::int32_t*>(host + io.rows_slots);
        auto* row_rope   = reinterpret_cast<std::int32_t*>(host + io.rows_rope);
        auto* row_block  = reinterpret_cast<std::int32_t*>(host + io.rows_block);
        auto* steer      = reinterpret_cast<std::int32_t*>(host + io.steer);
        auto* lora       = reinterpret_cast<std::int32_t*>(host + io.lora);
        for (std::int32_t b = 0; b < B; ++b) {
            const Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
            steer[b]         = lane.base != nullptr ? lane.base->steering : -1;
            lora[b]          = lane.base != nullptr ? lane.base->lora : -1;
            // state_tokens was advanced by the previous round only at commit time: the round's
            // position is the committed frontier.
            const std::uint32_t at = lane.state_tokens;
            ids[b]   = lane.history[at];
            pos[b]   = static_cast<std::int32_t>(at);
            slots[b] = static_cast<std::int32_t>(lanes[static_cast<std::size_t>(b)]);
            const RopePosition position = rope_of(lane.rope, at);
            stage_rope_value(position, std::span<std::int32_t>(rope, 3ULL * B), B, b);
            const RopePosition block = block_start_rope(lane.rope, at, c_.qsa.compress_ratio);
            for (std::size_t a = 0; a < 3; ++a) {
                row_rope[3 * b + static_cast<std::int32_t>(a)]  = position[a];
                row_block[3 * b + static_cast<std::int32_t>(a)] = block[a];
            }
        }
        upload_pinned(io_device_.p, io_host_.data(), io.ngram, device_.stream);
    }

    execution::ForwardRowsBatch rows_batch(std::span<const std::uint32_t> lanes) const {
        const auto& io = plan_.io;
        auto* base     = static_cast<std::byte*>(io_device_.p);
        const auto B   = static_cast<std::int32_t>(lanes.size());
        execution::ForwardRowsBatch b;
        for (const std::uint32_t lane : lanes) { b.slots.push_back(static_cast<std::int32_t>(lane)); }
        b.slot_ids         = Tensor(base + io.rows_slots, DType::I32, {B});
        b.ids              = Tensor(base + io.ids, DType::I32, {B});
        b.positions        = Tensor(base + io.positions, DType::I32, {B});
        b.rope_positions   = Tensor(base + io.rope, DType::I32, {B, 3});
        b.row_rope         = Tensor(base + io.rows_rope, DType::I32, {3, B});
        b.block_start_rope = Tensor(base + io.rows_block, DType::I32, {3, B});
        b.ngram_rows       = ngram_rows_view(base + io.ngram, B);
        if (steering_table_.directions != nullptr) { b.steer = Tensor(base + io.steer, DType::I32, {B}); }
        if (lora_table_) { b.lora = Tensor(base + io.lora, DType::I32, {B}); }
        if (plan_.drafts > 0) {
            b.residual_out = Tensor(spec_base() + plan_.spec.residuals, DType::BF16, {dim(c_.residual_width()), B});
        }
        return b;
    }

    // One part of the rows round: eager on its first use, then captured and replayed. A graph binds its rows' lanes
    // (their slots, KV and n-gram rows), so each list of lanes has its own pair: with more than two lanes a round's rows
    // are any subset of them, and replaying another subset's graph computed the wrong rows (stale logits for the rest).
    void run_rows_part(std::span<const std::uint32_t> lanes, Part part) {
        const auto B = static_cast<std::int32_t>(lanes.size());
        const std::vector<std::uint32_t> held(lanes.begin(), lanes.end());
        std::uint64_t key = static_cast<std::uint64_t>(B);
        for (const std::uint32_t lane : lanes) { key = key << 4 | lane; } // kMaximumLanes <= 16
        auto found = rows_graphs_.find(key);
        if (found == rows_graphs_.end()) {
            // Bounded (rows_graph_pairs, the plan's graph reserve): evict the least recently used list's pair. A
            // destroyed executable still in flight is freed when it completes.
            if (rows_graphs_.size() >= rows_graph_pairs(plan_.lanes)) {
                auto oldest = rows_graphs_.begin();
                for (auto it = rows_graphs_.begin(); it != rows_graphs_.end(); ++it) {
                    if (it->second->last_use < oldest->second->last_use) { oldest = it; }
                }
                rows_graphs_.erase(oldest);
            }
            found = rows_graphs_.emplace(key, std::make_unique<RowsGraphs>()).first;
        }
        RowsGraphs& g = *found->second;
        g.last_use    = ++rows_graph_uses_;
        const auto body = [this, held, part, B] {
            const auto batch = rows_batch(held);
            if (part == Part::Front) {
                forward_->run_rows_front(batch);
                return;
            }
            Tensor wide32(logits32_.data, DType::FP32, {vocab_, B});
            Tensor wide16(logits16_.data, DType::BF16, {vocab_, B});
            forward_->run_rows_back(batch, wide32);
            ops::cast_fp32_to_bf16(wide32, wide16, device_.stream);
        };
        if (part == Part::Front) {
            replay(g.front_graph, g.front_exec, g.front_runs, body);
        } else {
            replay(g.back_graph, g.back_exec, g.back_runs, body);
        }
    }

    // Samples every row's next token from the round's BF16 logits [V, B] into sampled_ and the
    // host (each row with its lane's sampling config, committed-token counts and grammar mask).
    void sample_rows(std::span<const std::uint32_t> lanes, runtime::TokenMaskProvider* masks,
                     std::array<bool, kMaximumLanes>& constraint_failed) {
        const auto B = static_cast<std::int32_t>(lanes.size());
        auto* host_configs = static_cast<ops::SamplingConfig*>(config_host_.data());
        auto* mask_words   = static_cast<std::uint32_t*>(mask_host_.data());
        for (std::int32_t b = 0; b < B; ++b) {
            const auto row            = static_cast<std::size_t>(b);
            ops::SamplingConfig config = lanes_[lanes[row]].sampling;
            if (masks != nullptr && masks->constrained(row)) {
                auto words = std::span<std::uint32_t>(mask_words + row * plan_.mask_words, plan_.mask_words);
                const std::uint32_t dead = masks->fill(row, {}, words);
                upload_pinned(masks_ + row * plan_.mask_words, words.data(), 4 * plan_.mask_words, device_.stream);
                masks->uploaded(row, 4 * plan_.mask_words);
                config.mask = {masks_ + row * plan_.mask_words, static_cast<std::int32_t>(plan_.mask_words)};
                constraint_failed[row] = (dead & 1U) != 0;
            }
            host_configs[row] = config;
            position_word(row, static_cast<std::int32_t>(lanes_[lanes[row]].state_tokens) - 1);
        }
        upload_pinned(configs_, host_configs, sizeof(ops::SamplingConfig) * static_cast<std::size_t>(B), device_.stream);
        upload_pinned(sample_position_.data, static_cast<std::byte*>(host_token_.data()) + 32, 4ULL * B, device_.stream);
        work_->reset();
        Tensor wide16(logits16_.data, DType::BF16, {vocab_, B});
        Tensor out(sampled_.data, DType::I32, {B});
        const Tensor positions(sample_position_.data, DType::I32, {B});
        ops::sample(wide16, out, plan_.token_domain, configs_, positions, ops::kSamplePurposeDecode, *work_,
                    device_.stream);
        if (begin_logprobs(lanes, B, 1)) { enqueue_logprobs(wide16, out, 0); }
        CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), sampled_.data, 4ULL * B, cudaMemcpyDeviceToHost, device_.stream));
    }

    // The drafter's cell of row `b`'s round position `S` (the lane selected), from the round's
    // exported residual of that row: its input is the committed token after the position.
    void mtp_catch_up_row(std::int32_t b, std::int32_t S) {
        const cudaStream_t s = device_.stream;
        const nvtx::ScopedRange range(nvtx::Name::MtpForward, nvtx::Category::Decode);
        const auto& sp = plan_.spec;
        auto* words    = spec_words_host();
        const auto row = static_cast<std::size_t>(b);
        words[sp.w_mtp_ids + row] = L().history[static_cast<std::size_t>(S) + 1];
        upload_pinned(spec_words_device() + sp.w_mtp_ids + row, words + sp.w_mtp_ids + row, 4, s);
        const auto& io = plan_.io;
        auto* base     = static_cast<std::byte*>(io_device_.p);
        const std::size_t col = 2ULL * c_.residual_width();
        replay(G().row_catch_graphs.at(row), G().row_catch_execs.at(row), G().row_catch_runs.at(row), [&] {
            execution::MtpCall call;
            call.residuals        = Tensor(spec_base() + sp.residuals + col * row, DType::BF16, {dim(c_.residual_width()), 1});
            call.ids              = spec_word(sp.w_mtp_ids + row, 1);
            call.positions        = Tensor(base + io.positions + 4 * row, DType::I32, {1});
            call.rope_positions   = Tensor(base + io.rows_rope + 12 * row, DType::I32, {1, 3});
            call.block_start_rope = Tensor(base + io.rows_block + 12 * row, DType::I32, {3});
            call.tail             = mtp_tail_;
            call.kv_only          = true;
            forward_->run_mtp(call);
            CUDA_CHECK(cudaMemcpyAsync(spec_base() + sp.saved + cur_ * sp.saved_stride, call.residuals.data, col,
                                       cudaMemcpyDeviceToDevice, s));
        });
        L().mtp_cells = static_cast<std::uint32_t>(S + 1);
    }

    // The drafter's k committed cells of row b's N-row verify round, chaining from S (the
    // generalization of mtp_catch_up(S,k) to the batched rows-verify path: row b's residuals come
    // from the round's rows_residuals export, b*W..b*W+k-1, rather than the single-row residuals
    // region). No CUDA graph capture here, matching the rest of this round's path (design doc's
    // scope decision): this runs once per row per round, not on every decode step.
    void mtp_catch_up_row_rows(std::int32_t b, std::int32_t S, std::int32_t k, std::int32_t W) {
        const cudaStream_t s = device_.stream;
        const nvtx::ScopedRange range(nvtx::Name::MtpForward, nvtx::Category::Decode);
        const auto& sp = plan_.spec;
        auto* words    = spec_words_host();
        for (std::int32_t j = 0; j < k; ++j) {
            words[sp.w_mtp_ids + j] = L().history[static_cast<std::size_t>(S + j + 1)];
        }
        upload_pinned(spec_words_device() + sp.w_mtp_ids, words + sp.w_mtp_ids, 4ULL * k, s);
        const auto& io = plan_.io;
        auto* base     = static_cast<std::byte*>(io_device_.p);
        auto* host     = static_cast<std::byte*>(io_host_.data());
        // Restages its own RoPE words rather than reading the round's: a k-column prefix of row
        // b's W-wide slice of the shared [T, 3] axis-major buffer is not contiguous (same reason
        // commit_verified restages its own instead of slicing [W, 3] -- see that function).
        auto* rope = reinterpret_cast<std::int32_t*>(host + io.rope);
        stage_rope(L().rope, static_cast<std::uint32_t>(S), k, std::span<std::int32_t>(rope, 3ULL * k), k, 0);
        upload_pinned(base + io.rope, rope, 12ULL * k, s);
        const std::size_t width = static_cast<std::size_t>(dim(c_.residual_width()));
        const std::size_t base_column = static_cast<std::size_t>(b) * static_cast<std::size_t>(W);
        execution::MtpCall call;
        call.residuals      = Tensor(spec_base() + plan_.spec.rows_residuals + 2ULL * width * base_column, DType::BF16,
                                     {dim(c_.residual_width()), k});
        call.ids            = spec_word(sp.w_mtp_ids, k);
        call.positions      = Tensor(base + io.positions + 4ULL * base_column, DType::I32, {k});
        call.rope_positions = Tensor(base + io.rope, DType::I32, {k, 3});
        // The round's pooled-block anchor is the same for every column (mtp_catch_up(S,k) reuses
        // its own single anchor the same way); row b's own anchor was staged once for the round.
        call.block_start_rope = Tensor(base + io.rows_block + 12 * b, DType::I32, {3});
        call.tail             = mtp_tail_;
        call.kv_only          = true;
        forward_->run_mtp(call);
        CUDA_CHECK(cudaMemcpyAsync(saved_residual().data,
                                   spec_base() + plan_.spec.rows_residuals + 2ULL * width * (base_column + static_cast<std::size_t>(k) - 1),
                                   2ULL * width, cudaMemcpyDeviceToDevice, s));
        L().mtp_cells = static_cast<std::uint32_t>(S + k);
        // Unlike mtp_catch_up_row's single cell (one word at a unique per-row offset, so two rows'
        // writes never overlap), this reuses one shared scratch window (w_mtp_ids, io.rope) at a
        // fixed offset for every row, written again next call: upload_pinned is a GPU kernel that
        // reads this pinned host memory asynchronously, so without a sync here, a second row's host
        // writes can race ahead of the first row's kernel actually reading them, corrupting that
        // row's ids/RoPE words. Caught via the HTTP concurrent test: one of two simultaneous lanes'
        // acceptance collapsed to ~8% (the other lane, served first, stayed normal).
        device_.synchronize();
    }

    // Commits a plain round over several rows: each row keeps its one sampled token (or its lane
    // goes when cancelled or failed), the drafters take the round's cells, and the expert cache
    // settles once for the round.
    CommitResult commit_rows(std::span<const SequenceHandle> rows, std::span<const runtime::CommitDecision> decisions,
                             const std::array<bool, kMaximumLanes>& constraint_failed, Clock::time_point start) {
        CommitResult out;
        out.row_count = rows.size();
        const std::size_t B = rows.size();
        for (std::size_t b = 0; b < B; ++b) {
            const auto& d = decisions[b];
            const bool released = d.cancelled || d.failed;
            const bool bad = released ? ((d.cancelled && d.failed) || (!d.cancelled && d.failed != constraint_failed[b]) ||
                                         d.accepted_tokens != 0 || !d.terminal)
                                      : d.accepted_tokens != 1;
            if (bad) {
                for (std::size_t r = 0; r < B; ++r) {
                    select_lane(ContractAccess::lane(rows[r]));
                    release_lane();
                }
                deferred_ = false;
                throw std::logic_error("Qwen3.8-Flash-Next: a round's pending decision is invalid");
            }
        }
        std::int32_t advanced = 0;
        bool any_released     = false;
        std::array<bool, kMaximumLanes> release{};
        for (std::size_t b = 0; b < B; ++b) {
            const auto& d = decisions[b];
            select_lane(ContractAccess::lane(rows[b]));
            CommitRowResult& row = out.rows[b];
            if (d.cancelled || d.failed) {
                row.timings     = timings();
                row.speculative = speculative_stats();
                row.disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                           : runtime::CommitDisposition::CancelledReleased;
                release[b]      = true;
                any_released    = true;
                continue;
            }
            const bool first = L().history.size() == L().prompt_tokens;
            if (first) {
                L().first_token_seconds = std::chrono::duration<double>(Clock::now() - L().admitted).count();
                L().cache_at_decode     = cache_stats();
                L().ngram_at_decode     = ngram_counters();
            }
            L().history.push_back(round_tokens_[b]);
            // The drafter's cell of the round's position, from the row's exported residual.
            if (round_catch_up_[b]) { mtp_catch_up_row(static_cast<std::int32_t>(b), static_cast<std::int32_t>(L().state_tokens) - 1); }
            L().phase       = d.terminal ? Phase::Finishable : Phase::Decode;
            row.disposition = d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
            if (first && !d.terminal && L().next_capture < L().captures.size() &&
                L().captures[L().next_capture].frontier == L().prompt_tokens) {
                L().capture_pending = true;
                out.capture_ready[b] = true;
            }
            row.timings              = timings();
            row.speculative          = speculative_stats();
            row.speculative_counters = speculative_counters();
            L().permit               = false;
            ++advanced;
        }
        settle_round(static_cast<std::int32_t>(B), advanced);
        for (std::size_t b = 0; b < B; ++b) {
            if (!release[b]) { continue; }
            select_lane(ContractAccess::lane(rows[b]));
            release_lane();
        }
        if (any_released) { settle_idle(); }
        out.timing.post_host_ns = elapsed_ns(start);
        return out;
    }

    // ---------------------------------------------------------------- MTP speculation
    // Adapted from Infernix a3edb450 src/models/qwen4_exp/program/program_impl.h:1662-1796 (decode's
    // draft-length choice), 3143-3410 (verify, commit_verified) and 3413-3710 (the drafter: cells,
    // drafts, catch-up). Modified for NInfer-3090: one lane; the round's n-gram rows are read while
    // the verification's first layer runs (the decode round's front/back split) instead of behind a
    // device gate; the drafter's catch-up runs over the committed cells only (one lane needs no
    // padded batch), so its index-key tail advances directly; QSA tails are pooled from copies and
    // committed with qsa_commit_tails; no n-gram copy proposals, proposal head or confidence cut.

    // Policy constants (Infernix program_impl.h:4259-4262): the acceptance prior and its update
    // weight, the cost of one more verified column relative to a plain round (to be re-measured on
    // this card), and how often a row drafts one more than its choice to keep the estimate current.
    static constexpr double kAcceptancePrior     = 0.75;
    static constexpr double kAcceptanceWeight    = 0.1;
    static constexpr std::uint64_t kProbeInterval = 8;

    double width_cost() const noexcept { return options_.mtp_width_cost; }

    std::byte* spec_base() const noexcept { return static_cast<std::byte*>(spec_backing_.p); }
    std::int32_t* spec_words_host() const noexcept { return static_cast<std::int32_t*>(spec_host_.data()); }
    std::int32_t* spec_words_device() const noexcept {
        return reinterpret_cast<std::int32_t*>(spec_base() + plan_.spec.words);
    }
    Tensor spec_word(std::size_t offset, std::int32_t count) const {
        return Tensor(spec_words_device() + offset, DType::I32, {count});
    }
    Tensor saved_residual() const {
        return Tensor(spec_base() + plan_.spec.saved + cur_ * plan_.spec.saved_stride, DType::BF16, {dim(c_.residual_width()), 1});
    }
    Tensor round_residuals(std::int32_t columns) const {
        return Tensor(spec_base() + plan_.spec.residuals, DType::BF16, {dim(c_.residual_width()), columns});
    }
    Tensor mtp_scratch_tail() const {
        return Tensor(spec_base() + plan_.spec.tails + align(plan_.tail) * c_.attention_layers, DType::BF16,
                      {dim(c_.qsa.index_head_dim), dim(c_.qsa.compress_ratio) - 1});
    }

    // One-time setup of the speculation buffers: the drafter's ones and per-width views.
    void bind_speculation() {
        const auto& s = plan_.spec;
        std::vector<float> ones(static_cast<std::size_t>(c_.hc.streams) * execution::kMtpWideChunkColumns, 1.0F);
        CUDA_CHECK(cudaMemcpy(spec_base() + s.ones, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
        records_.resize(static_cast<std::size_t>(plan_.max_width) + 1);
        rows_records_.resize(static_cast<std::size_t>(plan_.max_width) + 1);
        rows_folds_.resize(static_cast<std::size_t>(plan_.max_width) + 1);
        lane_graphs_.resize(plan_.lanes);
        for (auto& g : lane_graphs_) {
            g.folds.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.verify_front.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.verify_back.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.verify_front_exec.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.verify_back_exec.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.verify_round.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.verify_round_exec.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.verify_runs.assign(static_cast<std::size_t>(plan_.max_width) + 1, 0);
            g.verify_back_runs.assign(static_cast<std::size_t>(plan_.max_width) + 1, 0);
            g.draft_graphs.resize(static_cast<std::size_t>(plan_.drafts) + 1);
            g.draft_execs.resize(static_cast<std::size_t>(plan_.drafts) + 1);
            g.draft_runs.assign(static_cast<std::size_t>(plan_.drafts) + 1, 0);
            g.draft_step_graphs.resize(static_cast<std::size_t>(plan_.drafts) + 1);
            g.draft_step_execs.resize(static_cast<std::size_t>(plan_.drafts) + 1);
            g.draft_step_runs.assign(static_cast<std::size_t>(plan_.drafts) + 1, 0);
            g.catch_graphs.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.catch_execs.resize(static_cast<std::size_t>(plan_.max_width) + 1);
            g.catch_runs.assign(static_cast<std::size_t>(plan_.max_width) + 1, 0);
            // The catch-up of a plain round over several rows: one graph per row.
            g.row_catch_graphs.resize(plan_.lanes);
            g.row_catch_execs.resize(plan_.lanes);
            g.row_catch_runs.assign(plan_.lanes, 0);
        }
        pending_tokens_.assign(static_cast<std::size_t>(plan_.max_width), 0);
        rows_pending_stride_ = static_cast<std::size_t>(plan_.max_width);
        rows_pending_tokens_.assign(rows_pending_stride_ * plan_.lanes, 0);
    }

    // The verification records of a W-column round: the GDN records planned at width W over the
    // one backing (a narrower width's planes fit in the widest's), the PLE inputs, the raw index
    // keys and the copies of the QSA tails.
    execution::ForwardVerify verify_view(std::int32_t W) {
        auto& records = records_.at(static_cast<std::size_t>(W));
        if (!records) {
            LayoutBuilder builder;
            const auto layout = plan_gdn_replay_records(builder, gdn_records_spec(c_, W, options_.gdn_head_map));
            records.emplace(DeviceSpan{spec_base(), plan_.spec.gdn_bytes}, layout);
        }
        const auto& s = plan_.spec;
        execution::ForwardVerify v;
        v.gdn        = *records;
        if (c_.ple) { v.ple_inputs = Tensor(spec_base() + s.ple, DType::BF16, {dim(c_.residual_width()), W}); }
        v.qsa_keys   = Tensor(spec_base() + s.qsa_keys, DType::BF16,
                              {dim(c_.qsa.index_head_dim), W, dim(c_.attention_layers)});
        const std::int32_t di = dim(c_.qsa.index_head_dim), r = dim(c_.qsa.compress_ratio);
        for (std::uint32_t l = 0; l < c_.attention_layers; ++l) {
            v.qsa_tails.emplace_back(spec_base() + s.tails + align(plan_.tail) * l, DType::BF16,
                                     std::initializer_list<std::int32_t>{di, r - 1});
        }
        v.conv_scratch = Tensor(spec_base() + s.conv, DType::BF16,
                                {dim(c_.gdn.conv_channels()), dim(c_.gdn.conv_kernel - 1)});
        v.initial_slot = Tensor(spec_base() + s.slot, DType::I32, {1});
        return v;
    }

    // The N-row batched verify's own records and scratch at width W
    // (docs/maintainer/mtp-multi-row-lanes-design.md): record_capacity == plan_.lanes, never
    // sharing the single-row verify_view's region above (that one serves one speculating lane at a
    // time; several rows' scratch must coexist in the same round).
    execution::ForwardRowsVerify rows_verify_view(std::int32_t W) {
        auto& records = rows_records_.at(static_cast<std::size_t>(W));
        if (!records) {
            GdnReplayRecordSpec spec = gdn_records_spec(c_, W, options_.gdn_head_map);
            spec.record_capacity     = static_cast<std::int32_t>(plan_.lanes);
            LayoutBuilder builder;
            const auto layout = plan_gdn_replay_records(builder, spec);
            records.emplace(DeviceSpan{spec_base() + plan_.spec.rows_gdn_offset, plan_.spec.rows_gdn_bytes}, layout);
        }
        const auto& s          = plan_.spec;
        const auto lanes       = static_cast<std::int32_t>(plan_.lanes);
        const std::int32_t di = dim(c_.qsa.index_head_dim), r = dim(c_.qsa.compress_ratio);
        execution::ForwardRowsVerify v;
        v.gdn        = *records;
        if (c_.ple) {
            v.ple_inputs = Tensor(spec_base() + s.rows_ple, DType::BF16, {dim(c_.residual_width()), W, lanes});
        }
        for (std::uint32_t l = 0; l < c_.attention_layers; ++l) {
            v.qsa_tails.emplace_back(spec_base() + s.rows_tails + s.rows_tails_layer_stride * l, DType::BF16,
                                     std::initializer_list<std::int32_t>{di, r - 1, lanes});
        }
        for (std::int32_t row = 0; row < lanes; ++row) {
            v.qsa_keys.emplace_back(spec_base() + s.rows_qsa_keys + s.rows_qsa_keys_stride * static_cast<std::size_t>(row),
                                    DType::BF16, std::initializer_list<std::int32_t>{di, W, dim(c_.attention_layers)});
        }
        return v;
    }

    const ops::GdnReplayFoldPlan& fold(std::int32_t W) {
        auto& plan = G().folds.at(static_cast<std::size_t>(W));
        if (!plan) {
            (void)verify_view(W);
            // The lane's own copy of every layer's convolution window and recurrence (one slot).
            const auto* state = static_cast<std::byte*>(state_backing_.p);
            const auto& conv0 = plan_.sections.at(0);
            const auto& rec0  = plan_.sections.at(1);
            const std::int64_t stride =
                c_.gdn_layers > 1 ? static_cast<std::int64_t>(plan_.sections.at(2).at - conv0.at) : 0;
            LinearAttentionStateAllLayersView view;
            view.conv_layer0      = Tensor(const_cast<std::byte*>(state) + conv0.at + cur_ * conv0.bytes, DType::BF16,
                                           {dim(c_.gdn.conv_channels()), dim(c_.gdn.conv_kernel - 1), 1});
            view.recurrent_layer0 = Tensor(const_cast<std::byte*>(state) + rec0.at + cur_ * rec0.bytes, DType::FP32,
                                           {dim(c_.gdn.key_head_dim), dim(c_.gdn.value_head_dim),
                                            dim(c_.gdn.value_heads), 1});
            view.conv_layer_stride_bytes      = stride;
            view.recurrent_layer_stride_bytes = stride;
            view.spec = LinearAttentionStatePoolSpec{.layers         = c_.gdn_layers,
                                                     .conv_channels  = dim(c_.gdn.conv_channels()),
                                                     .conv_width     = dim(c_.gdn.conv_kernel - 1),
                                                     .value_heads    = dim(c_.gdn.value_heads),
                                                     .value_head_dim = dim(c_.gdn.value_head_dim),
                                                     .key_head_dim   = dim(c_.gdn.key_head_dim),
                                                     .slot_count     = 1};
            plan.emplace(*records_.at(static_cast<std::size_t>(W)), view);
        }
        return *plan;
    }

    // --gdn-async-commit: the device stream waits for the fold in flight (none: nothing). Every
    // entry point that enqueues device work joins first, except a single-row decode round, which
    // joins just before its forward's front (verify, or a plain round's run_decode): its drafter
    // steps before that read no GDN state or records, so they overlap the fold. Never inside a
    // capture.
    void join_gdn_fold() {
        if (fold_stream_) { fold_stream_->join(device_.stream); }
    }
    void settle_gdn_fold() noexcept {
        if (fold_stream_) { fold_stream_->settle(device_.stream); }
    }

    // Runs `body` eagerly on its first use (the kernels' one-time setup runs outside a capture),
    // then captures it once and replays it.
    void replay(DecodeGraphDefinition& graph, DecodeGraphExecutable& exec, std::uint64_t& runs,
                const std::function<void()>& body) {
        if (!options_.use_cuda_graph || runs++ == 0) {
            body();
            return;
        }
        if (!exec.ready()) {
            graph.capture(device_.stream, body);
            exec.instantiate(graph);
            exec.upload(device_.stream);
        }
        exec.launch(device_.stream);
    }

    // The drafter's cells of a prefill or forced-token call [begin, begin + width) (Infernix
    // stage_mtp_chunk): the pending cell begin - 1 when it is unwritten, then every column whose
    // next token is known. Writes the cells' words into the io block (uploaded with the call).
    void write_mtp_chunk(std::int32_t begin, std::int32_t width) {
        mtp_chunk_.reset();
        if (plan_.drafts == 0) { return; }
        std::int32_t cells = 0, subchunks = 0;
        mtp_chunk_ = mtp_chunk_at(begin, width, 0, 0, cells, subchunks);
    }

    // The current lane's drafter cells of a call over positions [begin, begin + width), staged at cell `at` and
    // sub-chunk `sub_at` of the block's drafter regions; `cells` and `subchunks` return what they took.
    execution::MtpChunk mtp_chunk_at(std::int32_t begin, std::int32_t width, std::int32_t at, std::int32_t sub_at,
                                     std::int32_t& used_cells, std::int32_t& used_subchunks) {
        const bool prepend = begin > 0 && L().mtp_cells < static_cast<std::uint32_t>(begin);
        const bool known   = L().history.size() > static_cast<std::size_t>(begin + width);
        const std::int32_t columns = known ? width : width - 1;
        const std::int32_t first   = prepend ? begin - 1 : begin;
        const std::int32_t cells   = (prepend ? 1 : 0) + columns;
        const auto& io = plan_.io;
        auto* host     = static_cast<std::byte*>(io_host_.data());
        auto* ids      = reinterpret_cast<std::int32_t*>(host + io.mtp_ids) + at;
        auto* positions = reinterpret_cast<std::int32_t*>(host + io.mtp_cells) + at;
        auto* rope     = reinterpret_cast<std::int32_t*>(host + io.mtp_rope) + 3 * at;
        auto* block    = reinterpret_cast<std::int32_t*>(host + io.mtp_block_rope) + 3 * sub_at;
        // A sub-chunk's cells: by the call's width, as the forward's workspace replay sizes them.
        const std::int32_t K = execution::mtp_chunk_columns(width);
        used_cells     = cells;
        used_subchunks = (cells + K - 1) / K;
        for (std::int32_t i = 0; i < cells; ++i) {
            positions[i] = first + i;
            ids[i]       = L().history[static_cast<std::size_t>(first + i + 1)];
        }
        if (cells > 0) {
            // Sub-chunk k's [n_k, 3] axis-major block and its pooled-block start (the lane's RoPE
            // positions of the cells: the target's).
            const std::int32_t subchunks = (cells + K - 1) / K;
            stage_mtp_chunk_rope(L().rope, static_cast<std::uint32_t>(first), cells, K, c_.qsa.compress_ratio,
                                 std::span<std::int32_t>(rope, 3ULL * cells), std::span<std::int32_t>(block, 3ULL * subchunks));
        }
        L().mtp_cells = static_cast<std::uint32_t>(begin + columns);
        L().mtp_live  = true;
        execution::MtpChunk chunk;
        chunk.saved   = saved_residual().view({dim(c_.residual_width())});
        chunk.prepend = prepend;
        chunk.columns = columns;
        chunk.subchunk = K;
        if (cells > 0) {
            auto* base             = static_cast<std::byte*>(io_device_.p);
            chunk.ids              = Tensor(reinterpret_cast<std::int32_t*>(base + io.mtp_ids) + at, DType::I32, {cells});
            chunk.positions        = Tensor(reinterpret_cast<std::int32_t*>(base + io.mtp_cells) + at, DType::I32, {cells});
            chunk.rope_positions   = reinterpret_cast<std::int32_t*>(base + io.mtp_rope) + 3 * at;
            chunk.block_start_rope = reinterpret_cast<std::int32_t*>(base + io.mtp_block_rope) + 3 * sub_at;
            chunk.vision           = stage_mtp_vision(first, cells, K);
        }
        return chunk;
    }

    // Writes the drafter's round words: the anchor, and for step j the cell S - 1 + j, its RoPE
    // words and pooled-block start. Uploaded at once.
    void stage_draft_words(std::int32_t steps) {
        const auto& io = plan_.io;
        auto* host     = static_cast<std::byte*>(io_host_.data());
        const std::int32_t S = static_cast<std::int32_t>(L().state_tokens);
        *reinterpret_cast<std::int32_t*>(host + io.draft_anchor) = L().history.back();
        auto* cells = reinterpret_cast<std::int32_t*>(host + io.draft_cells);
        auto* rope  = reinterpret_cast<std::int32_t*>(host + io.draft_rope);
        auto* block = reinterpret_cast<std::int32_t*>(host + io.draft_block_rope);
        for (std::int32_t j = 0; j < std::max(steps, 1); ++j) {
            const std::int32_t cell = S - 1 + j;
            const auto at           = static_cast<std::size_t>(3 * j);
            cells[j]                = cell;
            stage_rope_value(rope_of(L().rope, static_cast<std::uint32_t>(cell)), std::span<std::int32_t>(rope + at, 3), 1, 0);
            stage_rope_value(block_start_rope(L().rope, static_cast<std::uint32_t>(cell), c_.qsa.compress_ratio),
                             std::span<std::int32_t>(block + at, 3), 1, 0);
        }
        upload_pinned(static_cast<std::byte*>(io_device_.p) + io.draft_cells, host + io.draft_cells,
                      io.draft_anchor + 4 - io.draft_cells, device_.stream);
    }

    execution::MtpCall draft_call(std::int32_t step) const {
        const auto& io = plan_.io;
        auto* base     = static_cast<std::byte*>(io_device_.p);
        execution::MtpCall call;
        call.positions        = Tensor(base + io.draft_cells + 4 * step, DType::I32, {1});
        call.rope_positions   = Tensor(base + io.draft_rope + 12 * step, DType::I32, {1, 3});
        call.block_start_rope = Tensor(base + io.draft_block_rope + 12 * step, DType::I32, {3});
        return call;
    }

    // The pending cell (state_tokens - 1, its residual saved, its next token the anchor) when the
    // drafter has not written it: after a prompt, whose last cell waits for the first token.
    void mtp_write_pending() {
        if (!L().mtp_live || L().mtp_cells >= L().state_tokens) { return; }
        stage_draft_words(0);
        auto call      = draft_call(0);
        call.residuals = saved_residual();
        call.ids       = Tensor(static_cast<std::byte*>(io_device_.p) + plan_.io.draft_anchor, DType::I32, {1});
        call.tail      = mtp_tail_;
        call.kv_only   = true;
        forward_->run_mtp(call);
        L().mtp_cells = L().state_tokens;
    }

    // Drafter step j of a round's chain: the chain residual and the scratch tail as the previous step
    // left them (step 0: as mtp_draft's graph copies them), the previous draft (step 0: the anchor).
    void draft_step(std::int32_t j) {
        const Tensor chain_tensor(spec_base() + plan_.spec.chain, DType::BF16, {dim(c_.residual_width()), 1});
        auto call         = draft_call(j);
        call.residuals    = chain_tensor;
        call.ids          = j == 0 ? Tensor(static_cast<std::byte*>(io_device_.p) + plan_.io.draft_anchor, DType::I32, {1})
                                   : spec_word(plan_.spec.w_drafts + static_cast<std::size_t>(j - 1), 1);
        call.tail         = mtp_scratch_tail();
        call.kv_only      = false;
        call.residual_out = chain_tensor;
        call.drafts       = spec_word(plan_.spec.w_drafts + static_cast<std::size_t>(j), 1);
        if (options_.mtp_joint_acceptance) {
            call.probs = Tensor(static_cast<std::byte*>(draft_probs_.p) + 4 * static_cast<std::size_t>(j), DType::FP32, {1});
        }
        forward_->run_mtp(call);
    }

    // --mtp-staged-drafts (with --mtp-joint-acceptance): the round's drafts one step at a time, up
    // to `limit`. Step 0 is mtp_draft(1)'s graph; step j > 0 continues the chain through its own
    // single-step graph, so every draft and probability is the full chain's, bit for bit. Drafting
    // stops once the joint product of the drafts so far is below `threshold`: joint_acceptance_length
    // breaks at that draft, so no later one could be verified and the window equals the one over
    // `limit` drafts. The steps a round skips are the work saved; each extra step costs a host sync.
    std::span<const TokenId> mtp_draft_staged(std::int32_t limit, float threshold) {
        const cudaStream_t s = device_.stream;
        stage_draft_words(limit);
        std::span<const TokenId> first = mtp_draft(1);
        const auto* probs = static_cast<const float*>(draft_probs_host_.data());
        std::int32_t made = 1;
        float joint       = joint_acceptance_table(probs[0]);
        while (made < limit && joint >= threshold) {
            const nvtx::ScopedRange range(nvtx::Name::DecodeMtpDraft, nvtx::Category::Decode);
            const std::int32_t j = made;
            const auto at        = static_cast<std::size_t>(j);
            replay(G().draft_step_graphs.at(at), G().draft_step_execs.at(at), G().draft_step_runs.at(at),
                   [&] { draft_step(j); });
            CUDA_CHECK(cudaMemcpyAsync(spec_words_host() + plan_.spec.w_drafts + j, spec_words_device() + plan_.spec.w_drafts + j,
                                       4, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(draft_probs_host_.data()) + j,
                                       static_cast<const float*>(draft_probs_.p) + j, 4, cudaMemcpyDeviceToHost, s));
            {
                const nvtx::ScopedRange wait(nvtx::Name::DecodeMtpWait, nvtx::Category::Decode);
                device_.synchronize();
            }
            joint = joint * joint_acceptance_table(probs[j]);
            ++made;
        }
        (void)first;
        drafts_.assign(spec_words_host() + plan_.spec.w_drafts, spec_words_host() + plan_.spec.w_drafts + made);
        return drafts_;
    }

    // `steps` chained drafter steps from the saved residual and the anchor (Infernix mtp_draft):
    // step j writes the cell S - 1 + j and drafts the token at S + 1 + j. The steps pool from a copy
    // of the drafter's tail. Returns the drafts on the host (with --mtp-joint-acceptance their
    // probabilities are in draft_probs_host_ too).
    std::span<const TokenId> mtp_draft(std::int32_t steps) {
        const cudaStream_t s = device_.stream;
        const nvtx::ScopedRange range(nvtx::Name::DecodeMtpDraft, nvtx::Category::Decode);
        mtp_write_pending();
        stage_draft_words(steps);
        const std::size_t column = 2ULL * c_.residual_width();
        auto* chain = spec_base() + plan_.spec.chain;
        replay(G().draft_graphs.at(static_cast<std::size_t>(steps)), G().draft_execs.at(static_cast<std::size_t>(steps)),
               G().draft_runs.at(static_cast<std::size_t>(steps)), [&] {
                   CUDA_CHECK(cudaMemcpyAsync(chain, saved_residual().data, column, cudaMemcpyDeviceToDevice, s));
                   const Tensor scratch = mtp_scratch_tail();
                   CUDA_CHECK(cudaMemcpyAsync(scratch.data, mtp_tail_.data, mtp_tail_.bytes(), cudaMemcpyDeviceToDevice, s));
                   for (std::int32_t j = 0; j < steps; ++j) { draft_step(j); }
               });
        CUDA_CHECK(cudaMemcpyAsync(spec_words_host() + plan_.spec.w_drafts, spec_words_device() + plan_.spec.w_drafts,
                                   4ULL * steps, cudaMemcpyDeviceToHost, s));
        if (options_.mtp_joint_acceptance) {
            CUDA_CHECK(cudaMemcpyAsync(draft_probs_host_.data(), draft_probs_.p, 4ULL * steps, cudaMemcpyDeviceToHost, s));
        }
        {
            const nvtx::ScopedRange wait(nvtx::Name::DecodeMtpWait, nvtx::Category::Decode);
            // The graph runs while the host reads the anchor column's n-gram rows (the drafts' rows
            // are unknown until the sync), so verification's row read finds them cached.
            if (options_.ngram_prefetch) { prefetch_anchor_rows(); }
            device_.synchronize();
        }
        drafts_.assign(spec_words_host() + plan_.spec.w_drafts, spec_words_host() + plan_.spec.w_drafts + steps);
        return drafts_;
    }

    // Infernix choose_draft_length: ema_draft_length (draft_policy.h) picks the K in [0, limit]
    // maximizing expected tokens per round time, where a round of K drafts costs 1 + width_cost * K
    // plain rounds; every kProbeInterval rounds one draft more than the choice keeps the next
    // position's estimate current.
    std::int32_t choose_draft_length(std::int32_t limit) {
        std::int32_t best = ema_draft_length(L().mtp_accept, limit, width_cost());
        if (++L().mtp_policy_rounds % kProbeInterval == 0) { best = std::min(best + 1, limit); }
        if (options_.mtp_fixed_drafts) { best = limit; }
        return best;
    }

    // The round's speculative verification, or nullopt for a plain round (no drafter, a
    // constrained row without --mtp-constrained, too little budget or context, or the policy chose
    // no drafts).
    std::optional<PendingBatch> try_speculate(SequenceHandle row, const runtime::RoundBudget& budget,
                                              runtime::TokenMaskProvider* masks, Clock::time_point start) {
        if (plan_.drafts == 0 || !L().mtp_live ||
            (masks != nullptr && masks->constrained(0) && !options_.mtp_constrained) || cpu_verify_failed()) {
            return std::nullopt;
        }
        // A row drafts at most one token fewer than it may still emit, and every verified position
        // lies within the request's reserved extent.
        const std::int64_t room = std::min<std::int64_t>(static_cast<std::int64_t>(budget.generated_tokens_remaining) - 1,
                                                         static_cast<std::int64_t>(L().extent) - L().state_tokens - 1);
        const std::int32_t room_limit = static_cast<std::int32_t>(std::clamp<std::int64_t>(room, 0, plan_.drafts));
        const std::int32_t limit      = std::min(room_limit, plan_.neural_drafts);
        if (limit <= 0) { return std::nullopt; }
        const bool constrained = masks != nullptr && masks->constrained(0);
        // --ngram-draft-tokens: a copy of what followed the history's tail where it occurred before, when it is
        // longer than the drafter's proposal could be or fills the copy window (NgramProposer::finish_round).
        if (options_.ngram_draft_tokens != 0 && !constrained) {
            if (!L().ngram) {
                if (L().base && L().base->ngram_index) {
                    L().ngram.emplace(std::move(*L().base->ngram_index));
                    L().base->ngram_index.reset();
                } else {
                    const std::uint32_t capacity = std::max<std::uint32_t>(L().max_extent, L().prompt_tokens + 1U);
                    L().ngram.emplace(qwen3_5::detail::ngram_index_capacity(capacity), std::vector<TokenId>{});
                    L().ngram->index_prompt(std::span<const TokenId>(L().history.data(), L().prompt_tokens), 0, {});
                }
            }
            const auto copy_window = static_cast<std::uint32_t>(
                std::min<std::int32_t>(room_limit, static_cast<std::int32_t>(copy_window_cap())));
            const auto neural = static_cast<std::uint32_t>(dflash2_ ? std::min(limit, dflash2_->max_drafts()) : limit);
            if (copy_window > 0) {
                ngram_copy_ = L().ngram->propose_for_round(L().history, copy_window, neural,
                                                           L().ngram_backoff.required_match(options_.ngram_min_match));
                if (!ngram_copy_.tokens.empty()) {
                    mtp_write_pending(); // the MTP drafter's cells stay current for its own rounds (catch-up at commit)
                    L().joint_offered = 0;
                    return verify(row, std::span<const TokenId>(ngram_copy_.tokens), start, nullptr, true);
                }
            }
        }
        // --spec dflash2: online throughput-adaptive arbiter between DFlash2 and full MTP7 (on by default on Volta,
        // volta-revival port; off elsewhere. NINFER_DFLASH2_ADAPTIVE=0/1 picks static DFlash2 + rest backoff or the
        // arbiter for A/B).
        static const bool dflash2_adaptive = env_switch("NINFER_DFLASH2_ADAPTIVE", kVoltaDefault);
        bool try_dflash2 = false;
        if (dflash2_ && !constrained && dflash2_->ready(L().history)) {
            if (!dflash2_adaptive) {
                if (L().dflash2_rest > 0) {
                    --L().dflash2_rest;
                } else {
                    try_dflash2 = true;
                }
            } else if (L().arbiter_probe_left > 0) {
                --L().arbiter_probe_left;
                try_dflash2 = false;
            } else if (L().arbiter_probe_left < 0) {
                ++L().arbiter_probe_left;
                try_dflash2 = true;
            } else if (L().df2_obs_rounds < 4) {
                try_dflash2 = true;
            } else if (L().mtp_obs_rounds < 4) {
                if (L().df2_ema_tokens >= 3.8) {
                    try_dflash2 = true;
                } else {
                    L().arbiter_probe_left = 3; // 4 MTP rounds total including this one
                    try_dflash2            = false;
                }
            } else {
                ++L().arbiter_since_probe;
                if (L().arbiter_since_probe >= L().arbiter_probe_period) {
                    L().arbiter_since_probe = 0;
                    const bool df2_wins     = L().df2_ema_tps >= L().mtp_ema_tps;
                    const double hi         = std::max(L().df2_ema_tps, L().mtp_ema_tps);
                    const double lo         = std::min(L().df2_ema_tps, L().mtp_ema_tps);
                    // Back off re-probing when one drafter clearly dominates (>10% faster).
                    L().arbiter_probe_period =
                        (hi > lo * 1.10) ? std::min<std::uint32_t>(96U, L().arbiter_probe_period * 2U) : 24U;
                    if (df2_wins) {
                        L().arbiter_probe_left = 1; // re-probe MTP for 2 rounds
                        try_dflash2            = false;
                    } else {
                        L().arbiter_probe_left = -1; // re-probe DFlash2 for 2 rounds
                        try_dflash2            = true;
                    }
                } else {
                    try_dflash2 = L().df2_ema_tps >= L().mtp_ema_tps;
                }
            }
        }
        if (try_dflash2) {
            const std::int32_t n = std::min(limit, dflash2_->max_drafts());
            dflash2_drafts_      = dflash2_->draft(L().history, n, &dflash2_probs_);
            std::size_t kept     = 0;
            float joint          = 1.0F;
            while (kept < dflash2_drafts_.size() && (joint *= dflash2_probs_[kept]) >= options_.dflash2_min_p) { ++kept; }
            if (kept > 0) {
                L().dflash2_backoff         = 0;
                L().last_neural_was_dflash2 = true;
                ++L().dflash2_rounds;
                L().joint_offered = 0; // the MTP threshold learns from MTP rounds only
                mtp_write_pending();   // the MTP drafter's cells stay current for its own rounds (catch-up at commit)
                return verify(row, std::span<const TokenId>(dflash2_drafts_.data(), kept), start, nullptr);
            }
            if (!dflash2_adaptive) {
                L().dflash2_backoff = std::min(kDFlash2MaxRest, std::max(1, 2 * L().dflash2_backoff));
                L().dflash2_rest    = L().dflash2_backoff;
            } else {
                // DFlash2 produced 0 confident drafts: count as a 1-token round so the arbiter probes MTP.
                ++L().df2_obs_rounds;
                const double a      = L().df2_obs_rounds <= 3 ? 1.0 / static_cast<double>(L().df2_obs_rounds) : 0.25;
                L().df2_ema_tokens  = (1.0 - a) * L().df2_ema_tokens + a * 1.0;
                L().df2_ema_tps     = (1.0 - a) * L().df2_ema_tps + a * 50.0;
            }
        }
        L().last_neural_was_dflash2 = false;
        // In adaptive mode, MTP fallback uses full `limit` (joint-acceptance dynamically picks 1..7);
        // static mode keeps the legacy 2-draft cap (or NINFER_DFLASH2_MTP_DRAFTS).
        static const std::int32_t dflash2_mtp_drafts = [] {
            const char* env = std::getenv("NINFER_DFLASH2_MTP_DRAFTS");
            if (env == nullptr || *env == '\0') { return kDFlash2MtpDrafts; }
            const int parsed = std::atoi(env);
            return parsed >= 1 && parsed <= 7 ? static_cast<std::int32_t>(parsed) : kDFlash2MtpDrafts;
        }();
        const std::int32_t mtp_limit = (dflash2_ && !dflash2_adaptive) ? std::min(limit, dflash2_mtp_drafts) : limit;
        // --mtp-joint-acceptance (phase A): draft the ceiling, then verify the prefix the joint rule
        // keeps under the request's threshold (at least the first draft). A constrained row's masks
        // are filled for the verified drafts only.
        std::int32_t steps = options_.mtp_joint_acceptance ? mtp_limit : choose_draft_length(mtp_limit);
        if (steps == 0) { return std::nullopt; }
        auto drafts = options_.mtp_staged_drafts && options_.mtp_joint_acceptance
                          ? mtp_draft_staged(steps, L().joint_threshold.current())
                          : mtp_draft(steps);
        steps = static_cast<std::int32_t>(drafts.size());
        if (options_.mtp_joint_acceptance) {
            const std::span<const float> probs(static_cast<const float*>(draft_probs_host_.data()),
                                               static_cast<std::size_t>(steps));
            const int kept = joint_acceptance_window(probs, L().joint_threshold.current());
            std::copy_n(probs.begin(), kept, L().joint_probs.begin());
            L().joint_offered = kept;
            drafts            = drafts.first(static_cast<std::size_t>(kept));
        }
        return verify(row, drafts, start, masks != nullptr && masks->constrained(0) ? masks : nullptr);
    }

    // One verification round (Infernix verify): the anchor and the drafts as W consecutive
    // columns, one forward that leaves the recurrent state in place, then acceptance on the device.
    // A constrained row (`masks`, with --mtp-constrained) accepts under one grammar mask per column.
    // copy: the drafts are an n-gram copy (--ngram-draft-tokens): they count as copy statistics and move the copy
    // backoff, not the MTP drafter's per-position acceptance.
    PendingBatch verify(SequenceHandle row, std::span<const TokenId> drafts, Clock::time_point start,
                        runtime::TokenMaskProvider* masks, bool copy = false) {
        const cudaStream_t s  = device_.stream;
        const std::int32_t K  = static_cast<std::int32_t>(drafts.size()), W = K + 1;
        const std::int32_t S  = static_cast<std::int32_t>(L().state_tokens);
        const auto& sp        = plan_.spec;
        const nvtx::ScopedRange range(nvtx::Name::DecodeMtpRound, nvtx::Category::Decode);
        // --cpu-verify-misses: the round's CPU legs report to a clear error word.
        arm_cpu_error(false);
        // The columns' tokens: the history's anchor, then the drafts (appended while staging).
        const std::size_t history = L().history.size();
        L().history.insert(L().history.end(), drafts.begin(), drafts.end());
        write_inputs(S, W);
        auto* columns = reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(io_host_.data()) + plan_.io.logit_columns);
        for (std::int32_t j = 0; j < W; ++j) { columns[j] = j; }
        upload_input_words(W); // on device_.stream, which is s
        // Acceptance's inputs: the drafts, their count, the length (sampling positions) and anchor.
        auto* words = spec_words_host();
        for (std::int32_t j = 0; j < K; ++j) { words[sp.w_drafts + j] = drafts[static_cast<std::size_t>(j)]; }
        words[sp.w_extents] = K;
        words[sp.w_lengths] = S;
        words[sp.w_anchors] = L().history[history - 1];
        upload_pinned(spec_words_device(), words, 4 * sp.w_mtp_ids, s);
        cache_before_round(s);
        const execution::ForwardVerify view = verify_view(W);
        const std::uint32_t split          = forward_->rows_layer();
        const Tensor wide32(logits32_.data, DType::FP32, {vocab_, W});
        Tensor wide16(logits16_.data, DType::BF16, {vocab_, W});
        const auto w = static_cast<std::size_t>(W);
        // --gdn-async-commit: the previous commit's fold lands before the front reads the state and
        // rewrites the records the fold reads.
        join_gdn_fold();
        // The verification pools from copies of the live tails.
        // (the lane's tails sit one lane stride apart per layer; the copies are packed)
        const auto front = [&] {
            CUDA_CHECK(cudaMemcpy2DAsync(spec_base() + sp.tails, align(plan_.tail), tails_base_, tail_layer_stride_,
                                         plan_.tail, c_.attention_layers, cudaMemcpyDeviceToDevice, s));
            forward_->run_front(batch(W, true, &view), split);
        };
        const auto back = [&] {
            Tensor logits = wide32;
            forward_->run_back(batch(W, true, &view), split, logits);
            ops::cast_fp32_to_bf16(wide32, wide16, s);
        };
        if (rows_in_graph(G().verify_runs.at(w) > 0 && G().verify_back_runs.at(w) > 0)) {
            // --ngram-flag-wait: one graph, the rows behind the flag (raised once they are read).
            launch_round(
                G().verify_round.at(w), G().verify_round_exec.at(w),
                [&] {
                    front();
                    wait_for_rows(W);
                    back();
                },
                g_ngram_flag_verifications);
            const nvtx::ScopedRange rows(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode);
            gather_rows(S, W);
        } else {
            replay(G().verify_front.at(w), G().verify_front_exec.at(w), G().verify_runs.at(w), front);
            {
                const nvtx::ScopedRange rows(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode);
                upload_rows(S, W);
            }
            replay(G().verify_back.at(w), G().verify_back_exec.at(w), G().verify_back_runs.at(w), back);
        }
        L().history.resize(history);
        cache_route_download(s, W);
        // A constrained row's masks, filled on the host while the forward runs (the drafts are
        // already here) and uploaded ahead of acceptance.
        ops::SamplingMask mask;
        std::uint32_t dead = 0;
        if (masks != nullptr) { dead = stage_verify_masks(*masks, drafts, mask); }
        // Acceptance from BF16 logits, as plain decode samples them.
        Tensor target = spec_word(sp.w_target, W);
        ops::argmax(wide16, target, plan_.token_domain, s);
        // A positive threshold runs the relaxed acceptance instance (relaxed drafting).
        const bool relaxed = install_round_config(mask) > 0.0F;
        {
            auto scope = work_->scope();
            Tensor licensed = spec_word(sp.w_licensed, W).view({W, 1});
            Tensor counts   = spec_word(sp.w_counts, 1);
            Tensor accepted = spec_word(sp.w_accepted, 1);
            Tensor lengths  = spec_word(sp.w_lengths, 1);
            Tensor anchors  = spec_word(sp.w_anchors, 1);
            Tensor kept     = spec_word(sp.w_relaxed, 1);
            ops::speculative_accept_greedy_drafts(target.view({W, 1}), wide16.view({vocab_, W, 1}),
                                                  spec_word(sp.w_drafts, K).view({K, 1}), spec_word(sp.w_extents, 1),
                                                  lengths, anchors, licensed, counts, accepted, plan_.token_domain,
                                                  configs_, *work_, s, relaxed ? &kept : nullptr);
        }
        // Column j's licensed token against column j's logits (the first LC are the row's).
        if (begin_logprobs({&cur_, 1}, W, static_cast<std::uint32_t>(W))) {
            enqueue_logprobs(wide16, spec_word(sp.w_licensed, W), 0);
        }
        CUDA_CHECK(cudaMemcpyAsync(words + sp.w_licensed, spec_words_device() + sp.w_licensed,
                                   4ULL * (sp.w_accepted + 1 - sp.w_licensed), cudaMemcpyDeviceToHost, s));
        if (relaxed) {
            CUDA_CHECK(cudaMemcpyAsync(words + sp.w_relaxed, spec_words_device() + sp.w_relaxed, 4,
                                       cudaMemcpyDeviceToHost, s));
        }
        const auto wait = Clock::now();
        {
            const nvtx::ScopedRange waiting(nvtx::Name::DecodeMtpWait, nvtx::Category::Decode);
            device_.synchronize();
        }
        runtime::ExecutionTiming timing;
        timing.device_wait_ns = elapsed_ns(wait);
        // Before anything reads the round's outputs. Both words are read before either check throws,
        // so neither is left set for a later round; decode()'s catch releases the lane.
        const std::uint32_t flag_error = take_ngram_flag_error();
        check_cpu_verify();
        throw_ngram_flag(flag_error);
        const std::int32_t LC = words[sp.w_counts], A = words[sp.w_accepted];
        const std::int32_t kept = relaxed ? words[sp.w_relaxed] : 0;
        if (LC < 1 || LC > W || A != LC - 1 || kept < 0 || kept > A) {
            release_lane();
            throw std::logic_error("Qwen3.8-Flash-Next: acceptance returned an invalid extent");
        }
        // The licensed tokens run into a dead end: the row fails, committing none of them.
        const bool constraint_failed = masks != nullptr && constrained_accept_limit(dead, LC) < LC;
        for (std::int32_t j = 0; j < LC; ++j) {
            const TokenId token = words[sp.w_licensed + j];
            if (token < 0 || token >= plan_.token_domain) {
                release_lane();
                throw std::runtime_error("Qwen3.8-Flash-Next: the verification produced non-finite logits");
            }
            pending_tokens_[static_cast<std::size_t>(j)] = token;
        }
        // Statistics, and the acceptance estimate (positions 1..A accepted, A + 1 the first rejected).
        auto& stats = L().speculative;
        ++stats.rounds;
        stats.drafted_tokens += static_cast<std::uint64_t>(K);
        stats.accepted_tokens += static_cast<std::uint64_t>(A);
        stats.relaxed_kept += static_cast<std::uint64_t>(kept);
        if (stats.accepted_per_position.size() < static_cast<std::size_t>(plan_.neural_drafts)) {
            stats.accepted_per_position.resize(static_cast<std::size_t>(plan_.neural_drafts), 0);
        }
        if (!copy) { // draft-model rounds only (SpeculativeStats::accepted_per_position)
            for (std::int32_t j = 0; j < A; ++j) { ++stats.accepted_per_position[static_cast<std::size_t>(j)]; }
        }
        if (copy) {
            ++stats.ngram_rounds;
            stats.ngram_drafted_tokens += static_cast<std::uint64_t>(K);
            stats.ngram_accepted_tokens += static_cast<std::uint64_t>(A);
            L().ngram_backoff.record(static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(A));
        } else {
            for (std::int32_t j = 0; j < K; ++j) {
                ++L().mtp_offered[static_cast<std::size_t>(j)];
                if (j < A) { ++L().mtp_taken[static_cast<std::size_t>(j)]; }
            }
            for (std::int32_t j = 0; j < K && j <= A; ++j) {
                double& a = L().mtp_accept[static_cast<std::size_t>(j)];
                a         = (1.0 - kAcceptanceWeight) * a + kAcceptanceWeight * (j < A ? 1.0 : 0.0);
            }
        }
        ++verify_rounds_[static_cast<std::size_t>(W)];
        pending_count_ = LC;
        round_width_   = W;
        deferred_      = true; // the round's cache update runs at commit
        pending_       = ++transaction_;
        L().phase    = Phase::Pending;
        const std::uint64_t round_ns = elapsed_ns(start);
        if (!copy && dflash2_) {
            // Deterministic per-round GPU cost model (ms), fit to measured V100 1053 MHz Q6_K round times:
            // - Sequential MTP7: 10.5 + 1.8*K ms (each extra draft costs 1 sequential MTP step + verify col)
            // - Parallel DFlash2: 11.5 + 1.1*K ms (one parallel 5-layer draft pass + verify col)
            // Immune to first-round CUDA graph capture, SSD n-gram stalls, and host jitter.
            const double est_ms = L().last_neural_was_dflash2
                                      ? (11.5 + 1.1 * static_cast<double>(K))
                                      : (10.5 + 1.8 * static_cast<double>(K));
            const double obs_tps = static_cast<double>(LC) * 1000.0 / est_ms;
            if (L().last_neural_was_dflash2) {
                ++L().df2_obs_rounds;
                const double a     = L().df2_obs_rounds <= 4 ? 1.0 / static_cast<double>(L().df2_obs_rounds) : 0.20;
                L().df2_ema_tps    = (1.0 - a) * L().df2_ema_tps + a * obs_tps;
                L().df2_ema_tokens = (1.0 - a) * L().df2_ema_tokens + a * static_cast<double>(LC);
            } else {
                ++L().mtp_obs_rounds;
                const double a  = L().mtp_obs_rounds <= 4 ? 1.0 / static_cast<double>(L().mtp_obs_rounds) : 0.20;
                L().mtp_ema_tps = (1.0 - a) * L().mtp_ema_tps + a * obs_tps;
            }
        }
        timing.submit_host_ns = round_ns - timing.device_wait_ns;
        L().decode_ns += round_ns;
        ++decode_rounds_;
        return with_logprobs(ContractAccess::make_speculative(this, pending_, row,
                                                              {pending_tokens_.data(), static_cast<std::size_t>(W)}, LC,
                                                              static_cast<std::uint32_t>(W), timing, constraint_failed));
    }

    // A constrained verification's grammar masks: one per position 0..K from the drafts (position j
    // follows the committed output and drafts[0:j]), written to the pinned staging and uploaded to
    // the planned device masks. Returns the dead-end position bits; `mask` addresses the masks.
    std::uint32_t stage_verify_masks(runtime::TokenMaskProvider& masks, std::span<const TokenId> drafts,
                                     ops::SamplingMask& mask) {
        const std::size_t bytes = 4ULL * plan_.mask_words * (drafts.size() + 1);
        if (bytes > plan_.bytes.mtp_constrained_masks) {
            throw std::logic_error("Qwen3.8-Flash-Next: a constrained verification is wider than its planned masks");
        }
        auto* words = static_cast<std::uint32_t*>(mask_host_.data());
        const std::uint32_t dead = masks.fill(0, drafts, std::span<std::uint32_t>(words, bytes / 4));
        upload_pinned(verify_masks_.p, words, bytes, device_.stream);
        masks.uploaded(0, bytes);
        mask = {static_cast<const std::uint32_t*>(verify_masks_.p), static_cast<std::int32_t>(plan_.mask_words)};
        return dead;
    }

    // The row's sampling config on the device (acceptance reads it), with a constrained row's
    // per-position grammar masks (null: none). Returns the round's relaxed drafting threshold: the
    // request's, or 0 for a constrained row, a greedy one and one whose committed ids end inside a
    // tool call (a tool call's name and arguments are sampled exactly).
    float install_round_config(ops::SamplingMask mask) {
        auto* host_config = static_cast<ops::SamplingConfig*>(config_host_.data());
        *host_config      = L().sampling;
        host_config->mask = mask;
        if (!options_.relaxed_drafting || !(host_config->relaxed_threshold > 0.0F) ||
            !(host_config->temperature > 0.0F) || mask.words != nullptr ||
            ops::ledger_in_tool_call(L().history, relaxed_tokens_.tool_call_open,
                                     relaxed_tokens_.tool_call_close)) {
            host_config->relaxed_threshold = 0.0F;
        }
        upload_pinned(configs_, host_config, sizeof(ops::SamplingConfig), device_.stream);
        return host_config->relaxed_threshold;
    }

    // The drafter's cells of `k` committed positions from S (Infernix mtp_catch_up, the committed
    // cells only): cell S + j pairs the round's residual j with committed token j; the tail advances
    // and the last residual becomes the saved one.
    void mtp_catch_up(std::int32_t S, std::int32_t k) {
        const cudaStream_t s = device_.stream;
        const nvtx::ScopedRange range(nvtx::Name::MtpForward, nvtx::Category::Decode);
        const auto& sp       = plan_.spec;
        auto* words          = spec_words_host();
        for (std::int32_t j = 0; j < k; ++j) {
            words[sp.w_mtp_ids + j] = L().history[static_cast<std::size_t>(S + j + 1)];
        }
        upload_pinned(spec_words_device() + sp.w_mtp_ids, words + sp.w_mtp_ids, 4ULL * k, s);
        const auto& io = plan_.io;
        auto* base     = static_cast<std::byte*>(io_device_.p);
        const auto w   = static_cast<std::size_t>(k);
        replay(G().catch_graphs.at(w), G().catch_execs.at(w), G().catch_runs.at(w), [&] {
            // The round's positions and RoPE words are the call's own (positions S..S+W-1); a
            // k-column view of them is valid for k <= W.
            execution::MtpCall call;
            call.residuals        = round_residuals(k);
            call.ids              = spec_word(sp.w_mtp_ids, k);
            call.positions        = Tensor(base + io.positions, DType::I32, {k});
            call.rope_positions   = Tensor(base + io.rope, DType::I32, {k, 3});
            call.block_start_rope = Tensor(base + io.block_rope, DType::I32, {3});
            call.tail             = mtp_tail_;
            call.kv_only          = true;
            forward_->run_mtp(call);
            CUDA_CHECK(cudaMemcpyAsync(saved_residual().data,
                                       spec_base() + sp.residuals + 2ULL * c_.residual_width() * (k - 1),
                                       2ULL * c_.residual_width(), cudaMemcpyDeviceToDevice, s));
        });
        L().mtp_cells = static_cast<std::uint32_t>(S + k);
    }


    // Commits a verification round (Infernix commit_verified): the row keeps its first
    // accepted_tokens licensed tokens, so the state advances by that many columns; the GDN fold,
    // the QSA tails and the PLE history take those columns' records, then the drafter catches up.
    CommitResult commit_verified(const runtime::CommitDecision& d, bool constraint_failed) {
        const cudaStream_t s = device_.stream;
        const auto& sp       = plan_.spec;
        const std::int32_t W = round_width_, S = static_cast<std::int32_t>(L().state_tokens);
        CommitResult out;
        out.row_count = 1;
        round_width_  = 1;
        if (d.cancelled || d.failed) {
            if ((d.cancelled && d.failed) || (!d.cancelled && d.failed != constraint_failed) || d.accepted_tokens != 0 ||
                !d.terminal) {
                release_lane();
                throw std::logic_error("Qwen3.8-Flash-Next: pending decision is invalid");
            }
            out.rows[0].timings     = timings();
            out.rows[0].speculative = speculative_stats();
            out.rows[0].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                               : runtime::CommitDisposition::CancelledReleased;
            settle_round(W, 0);
            release_lane();
            return out;
        }
        const auto k = static_cast<std::int32_t>(d.accepted_tokens);
        if (k < 1 || k > pending_count_ || (!d.terminal && k != pending_count_)) {
            release_lane();
            throw std::logic_error("Qwen3.8-Flash-Next: commit exceeds the licensed tokens");
        }
        // The joint rule's evidence: the offered drafts' probabilities and how many the device
        // accepted (pending_count_ - 1), whatever the commit keeps of them.
        if (L().joint_offered > 0) {
            L().joint_threshold.observe(std::span<const float>(L().joint_probs.data(),
                                                               static_cast<std::size_t>(L().joint_offered)),
                                        pending_count_ - 1);
            L().joint_offered = 0;
        }
        if (L().history.size() == L().prompt_tokens) {
            L().first_token_seconds = std::chrono::duration<double>(Clock::now() - L().admitted).count();
            L().cache_at_decode     = cache_stats();
            L().ngram_at_decode     = ngram_counters();
        }
        for (std::int32_t j = 0; j < k; ++j) { L().history.push_back(pending_tokens_[static_cast<std::size_t>(j)]); }
        L().state_tokens += static_cast<std::uint32_t>(k);
        auto* words         = spec_words_host();
        words[sp.w_commit]  = k;
        upload_pinned(spec_words_device() + sp.w_commit, words + sp.w_commit, 4, s);
        const ops::GdnReplayFoldRow row{0, 0, k};
        const std::span<const ops::GdnReplayFoldRow> rows(&row, 1);
        if (fold_stream_ && gdn_fold_on_side_stream(options_, d.terminal)) {
            // --gdn-async-commit, a row that continues: the fold runs on the fold stream beside the
            // commits and the drafter's catch-up below (none reads the recurrent state or the GDN
            // records) and the next round's drafts; the next device use of the state joins it.
            const ops::GdnReplayFoldPlan& plan = fold(W);
            fold_stream_->run(s, [&](cudaStream_t side) { plan.execute(rows, side); });
            g_async_gdn_folds.fetch_add(1, std::memory_order_relaxed);
        } else {
            fold(W).execute(rows, s);
        }
        auto* base = static_cast<std::byte*>(io_device_.p);
        const Tensor positions(base + plan_.io.positions, DType::I32, {W});
        const Tensor commit = spec_word(sp.w_commit, 1);
        Tensor tail0(tails_base_, DType::BF16, {dim(c_.qsa.index_head_dim), dim(c_.qsa.compress_ratio) - 1});
        ops::qsa_commit_tails(Tensor(spec_base() + sp.qsa_keys, DType::BF16,
                                     {dim(c_.qsa.index_head_dim), W, dim(c_.attention_layers)}),
                              positions, commit, tail0, static_cast<std::int64_t>(tail_layer_stride_), s);
        if (c_.ple) {
            ops::ple_conv_commit(Tensor(spec_base() + sp.ple, DType::BF16, {dim(c_.residual_width()), W, 1}), commit,
                                 ple_state_, ple_slot_, s);
        }
        // The catch-up's RoPE words: the committed cells' positions, [k, 3] axis-major over the
        // round's (a k-column prefix of the round's [W, 3] words is not one); the next round stages
        // its own.
        auto* host = static_cast<std::byte*>(io_host_.data());
        auto* rope = reinterpret_cast<std::int32_t*>(host + plan_.io.rope);
        stage_rope(L().rope, static_cast<std::uint32_t>(S), k, std::span<std::int32_t>(rope, 3ULL * k), k, 0);
        upload_pinned(base + plan_.io.rope, rope, 12ULL * k, s);
        mtp_catch_up(S, k);
        if (dflash2_) { dflash2_->commit(L().history, S, W, k); }
        L().phase = d.terminal ? Phase::Finishable : Phase::Decode;
        out.rows[0].disposition = d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
        out.rows[0].timings     = timings();
        out.rows[0].speculative = speculative_stats();
        out.rows[0].speculative_counters = speculative_counters();
        settle_round(W, k);
        return out;
    }

    // ---------------------------------------------------------------- MTP speculation over several lanes
    // (docs/maintainer/mtp-multi-row-lanes-design.md). Every active row drafts up to the same
    // shared ceiling (the most-constrained row's own remaining budget), then verifies every row's W
    // columns in one batched forward call; acceptance stays per row (cheap beside that forward,
    // reusing the single-row accept Op unchanged) against that row's own joint-acceptance-trimmed
    // count. Requires --mtp-joint-acceptance (the tuned profile's default): the adaptive, non-joint
    // policy can choose a different K per row from acceptance history alone, which this first
    // version does not support. A constrained row (grammar/tool calls) is not supported either --
    // either falls the whole round back to today's plain decode_rows(). The drafter is not caught
    // up after a commit here (unlike the single-row commit_verified/mtp_catch_up): a stale drafter
    // can only cost future acceptance rate, never correctness, since every draft is independently
    // verified against the real model regardless of how it was proposed -- a deliberate, tracked
    // scope cut for this first version, not an oversight.

    // The N-row batched verify's own commit fold plan at width W: bound to every lane's own slot in
    // the shared state pool at once (slot_count == plan_.lanes, no per-lane narrowing), unlike the
    // single-row fold(W) above (which narrows to the one speculating lane's own offset in
    // state_backing_). Program-level, not per-lane: see rows_folds_'s comment.
    const ops::GdnReplayFoldPlan& rows_fold(std::int32_t W) {
        auto& plan = rows_folds_.at(static_cast<std::size_t>(W));
        if (!plan) {
            (void)rows_verify_view(W);
            const auto* state = static_cast<std::byte*>(state_backing_.p);
            const auto& conv0 = plan_.sections.at(0);
            const auto& rec0  = plan_.sections.at(1);
            const std::int64_t stride =
                c_.gdn_layers > 1 ? static_cast<std::int64_t>(plan_.sections.at(2).at - conv0.at) : 0;
            const auto lanes32 = static_cast<std::int32_t>(plan_.lanes);
            LinearAttentionStateAllLayersView view;
            view.conv_layer0 = Tensor(const_cast<std::byte*>(state) + conv0.at, DType::BF16,
                                      {dim(c_.gdn.conv_channels()), dim(c_.gdn.conv_kernel - 1), lanes32});
            view.recurrent_layer0 =
                Tensor(const_cast<std::byte*>(state) + rec0.at, DType::FP32,
                      {dim(c_.gdn.key_head_dim), dim(c_.gdn.value_head_dim), dim(c_.gdn.value_heads), lanes32});
            view.conv_layer_stride_bytes      = stride;
            view.recurrent_layer_stride_bytes = stride;
            view.spec = LinearAttentionStatePoolSpec{.layers         = c_.gdn_layers,
                                                     .conv_channels  = dim(c_.gdn.conv_channels()),
                                                     .conv_width     = dim(c_.gdn.conv_kernel - 1),
                                                     .value_heads    = dim(c_.gdn.value_heads),
                                                     .value_head_dim = dim(c_.gdn.value_head_dim),
                                                     .key_head_dim   = dim(c_.gdn.key_head_dim),
                                                     .slot_count     = lanes32};
            plan.emplace(*rows_records_.at(static_cast<std::size_t>(W)), view);
        }
        return *plan;
    }

    // Stages the round's inputs: row b's W columns (its own anchor at its own state position, then
    // its own drafted tokens) at columns [b*W, (b+1)*W) of the shared io block -- exactly
    // write_inputs/read_rows's own staging, one row at a time, each row's history temporarily
    // extended with its own drafts (the single-row verify path's own trick) and restored right
    // after that row's columns are written.
    void stage_rows_verify_inputs(std::span<const std::uint32_t> lanes,
                                  const std::array<std::vector<TokenId>, kMaximumLanes>& row_drafts,
                                  std::int32_t W) {
        const auto& io    = plan_.io;
        auto* host        = static_cast<std::byte*>(io_host_.data());
        auto* ids         = reinterpret_cast<std::int32_t*>(host + io.ids);
        auto* pos         = reinterpret_cast<std::int32_t*>(host + io.positions);
        auto* rope        = reinterpret_cast<std::int32_t*>(host + io.rope);
        auto* block       = reinterpret_cast<std::int32_t*>(host + io.rows_block);
        auto* slots       = reinterpret_cast<std::int32_t*>(host + io.rows_slots);
        auto* steer       = reinterpret_cast<std::int32_t*>(host + io.steer);
        auto* lora        = reinterpret_cast<std::int32_t*>(host + io.lora);
        const auto B      = static_cast<std::int32_t>(lanes.size());
        const auto total  = static_cast<std::int32_t>(B) * W;
        const std::size_t heads = hash_ ? hash_->heads() : 0, row_bytes = c_.ple ? c_.ple->table.row_bytes : 0;
        row_ids_.resize(static_cast<std::size_t>(total) * heads);
        for (std::int32_t b = 0; b < B; ++b) {
            slots[b] = static_cast<std::int32_t>(lanes[static_cast<std::size_t>(b)]);
            select_lane(lanes[static_cast<std::size_t>(b)]);
            lora[b] = L().base != nullptr ? L().base->lora : -1;
            const std::size_t history = L().history.size();
            const auto& drafts        = row_drafts[static_cast<std::size_t>(b)];
            L().history.insert(L().history.end(), drafts.begin(), drafts.end());
            const auto first = L().state_tokens;
            for (std::int32_t j = 0; j < W; ++j) {
                const std::int32_t column = b * W + j;
                ids[column]   = L().history[static_cast<std::size_t>(first) + static_cast<std::size_t>(j)];
                pos[column]   = static_cast<std::int32_t>(first) + j;
                steer[column] = L().base != nullptr ? L().base->steering : -1;
            }
            stage_rope(L().rope, first, W, std::span<std::int32_t>(rope, 3ULL * static_cast<std::size_t>(total)),
                      total, b * W);
            // batch.block_start_rope is [3, B] (3 contiguous words per row, rows B apart -- the
            // "rows_block + 12*b" convention every reader uses), not the axis-major [3, columns]
            // layout stage_rope_value(..., B, b) would produce (that call writes word[a*B + b],
            // interleaving every row's own 3 words with every other row's); write the 3 words
            // directly instead, matching decode_rows()'s own identical staging (its row_block[3*b+a]
            // a few hundred lines above).
            const RopePosition block_start = block_start_rope(L().rope, first, c_.qsa.compress_ratio);
            for (std::size_t a = 0; a < 3; ++a) { block[3 * static_cast<std::size_t>(b) + a] = block_start[a]; }
            if (hash_) {
                ngram_window_rows(*hash_, L().history, {}, static_cast<std::int64_t>(first), W, ngram_window_,
                                  std::span<std::uint32_t>(row_ids_).subspan(static_cast<std::size_t>(b * W) * heads,
                                                                             static_cast<std::size_t>(W) * heads));
            }
            L().history.resize(history);
        }
        if (volume_) { volume_read(row_ids_, std::span<std::byte>(host + io.ngram, row_ids_.size() * row_bytes)); }
        upload_pinned(io_device_.p, io_host_.data(), io.ngram + row_ids_.size() * row_bytes, device_.stream);
    }

    // The N-row batched verify's forward batch at width W: row b's W columns at
    // [b*W, (b+1)*W) of every tensor, staged by stage_rows_verify_inputs above. `verify` must
    // outlive the call (the caller's own local, like the single-row batch(W, true, &view) pattern).
    execution::ForwardRowsVerifyBatch rows_verify_batch(std::span<const std::uint32_t> lanes, std::int32_t W,
                                                        const execution::ForwardRowsVerify* verify) const {
        const auto& io = plan_.io;
        auto* base     = static_cast<std::byte*>(io_device_.p);
        const auto B   = static_cast<std::int32_t>(lanes.size());
        const auto T   = B * W;
        execution::ForwardRowsVerifyBatch b;
        for (const std::uint32_t lane : lanes) { b.slots.push_back(static_cast<std::int32_t>(lane)); }
        b.slot_ids         = Tensor(base + io.rows_slots, DType::I32, {B});
        b.width            = W;
        b.ids              = Tensor(base + io.ids, DType::I32, {T});
        b.positions        = Tensor(base + io.positions, DType::I32, {T});
        b.rope_positions   = Tensor(base + io.rope, DType::I32, {T, 3});
        b.block_start_rope = Tensor(base + io.rows_block, DType::I32, {3, B});
        b.ngram_rows       = ngram_rows_view(base + io.ngram, T);
        b.residual_out     = Tensor(spec_base() + plan_.spec.rows_residuals, DType::BF16, {dim(c_.residual_width()), T});
        if (steering_table_.directions != nullptr) { b.steer = Tensor(base + io.steer, DType::I32, {T}); }
        if (lora_table_) { b.lora = Tensor(base + io.lora, DType::I32, {B}); }
        b.verify           = verify;
        return b;
    }

    // Row b's acceptance from the round's combined BF16 logits (its own [V, W] slice), against its
    // own joint-acceptance-trimmed K of its own drafts: the single-row accept Op, unchanged, reused
    // on the single shared scratch (spec_words_host/device, configs_) sequentially, once per row --
    // cheap beside the batched forward above, so batching it is not where this feature's win is.
    // Returns the row's licensed count, writing its licensed tokens into rows_pending_tokens_.
    std::int32_t accept_row(std::int32_t b, std::int32_t W, std::span<const TokenId> drafts, const Tensor& wide16,
                            bool& constraint_failed) {
        const cudaStream_t s  = device_.stream;
        const auto& sp        = plan_.spec;
        const std::int32_t K  = static_cast<std::int32_t>(drafts.size());
        const std::int32_t S  = static_cast<std::int32_t>(L().state_tokens);
        auto* words           = spec_words_host();
        for (std::int32_t j = 0; j < K; ++j) { words[sp.w_drafts + j] = drafts[static_cast<std::size_t>(j)]; }
        words[sp.w_extents] = K;
        words[sp.w_lengths] = S;
        words[sp.w_anchors] = L().history[static_cast<std::size_t>(S)];
        upload_pinned(spec_words_device(), words, 4 * sp.w_mtp_ids, s);
        Tensor column_logits = wide16.slice(1, b * W, W);
        Tensor target         = spec_word(sp.w_target, W);
        ops::argmax(column_logits, target, plan_.token_domain, s);
        const bool relaxed = install_round_config({}) > 0.0F;
        // The round's forward verified every row's full shared ceiling W (the most-constrained
        // row's own budget), but THIS row's own joint-acceptance-trimmed draft count K can be
        // smaller: accept only ever looks at its own first K + 1 columns (anchor plus its K kept
        // drafts), never the unused tail the forward computed for other rows' sake.
        const std::int32_t KW = K + 1;
        Tensor target_k       = target.slice(0, 0, KW);
        Tensor logits_k       = column_logits.slice(1, 0, KW);
        {
            auto scope      = work_->scope();
            Tensor licensed = spec_word(sp.w_licensed, KW).view({KW, 1});
            Tensor counts   = spec_word(sp.w_counts, 1);
            Tensor accepted = spec_word(sp.w_accepted, 1);
            Tensor lengths  = spec_word(sp.w_lengths, 1);
            Tensor anchors  = spec_word(sp.w_anchors, 1);
            Tensor kept     = spec_word(sp.w_relaxed, 1);
            ops::speculative_accept_greedy_drafts(target_k.view({KW, 1}), logits_k.view({vocab_, KW, 1}),
                                                  spec_word(sp.w_drafts, K).view({K, 1}), spec_word(sp.w_extents, 1),
                                                  lengths, anchors, licensed, counts, accepted, plan_.token_domain,
                                                  configs_, *work_, s, relaxed ? &kept : nullptr);
        }
        // The row's columns of the round (verify_rows began it at stride W): its KW licensed tokens against its own
        // first KW columns' logits.
        if (logprobs_round_.k != 0 && lane_logprobs(cur_)) {
            enqueue_logprobs(logits_k, spec_word(sp.w_licensed, KW), b * W);
        }
        CUDA_CHECK(cudaMemcpyAsync(words + sp.w_licensed, spec_words_device() + sp.w_licensed,
                                   4ULL * (sp.w_accepted + 1 - sp.w_licensed), cudaMemcpyDeviceToHost, s));
        // `kept` was computed on the device above whenever relaxed drafting is active, but never
        // copied back or added to stats.relaxed_kept here -- matching the single-row verify()'s own
        // copy (program.cpp ~4718) so the batched path's relaxed-drafting diagnostics aren't
        // silently zero (codepulse, PR #451).
        if (relaxed) {
            CUDA_CHECK(cudaMemcpyAsync(words + sp.w_relaxed, spec_words_device() + sp.w_relaxed, 4,
                                       cudaMemcpyDeviceToHost, s));
        }
        device_.synchronize();
        const std::int32_t LC = words[sp.w_counts], A = words[sp.w_accepted];
        const std::int32_t kept = relaxed ? words[sp.w_relaxed] : 0;
        if (LC < 1 || LC > KW || A != LC - 1 || kept < 0 || kept > A) {
            throw std::logic_error("Qwen3.8-Flash-Next: acceptance returned an invalid extent");
        }
        constraint_failed = false; // constrained rows are not supported here; try_speculate_rows excludes them
        for (std::int32_t j = 0; j < LC; ++j) {
            const TokenId token = words[sp.w_licensed + j];
            if (token < 0 || token >= plan_.token_domain) {
                throw std::runtime_error("Qwen3.8-Flash-Next: the verification produced non-finite logits");
            }
            rows_pending_tokens_[static_cast<std::size_t>(b) * rows_pending_stride_ + static_cast<std::size_t>(j)] =
                token;
        }
        auto& stats = L().speculative;
        ++stats.rounds;
        stats.drafted_tokens += static_cast<std::uint64_t>(K);
        stats.accepted_tokens += static_cast<std::uint64_t>(A);
        stats.relaxed_kept += static_cast<std::uint64_t>(kept);
        if (stats.accepted_per_position.size() < static_cast<std::size_t>(plan_.neural_drafts)) {
            stats.accepted_per_position.resize(static_cast<std::size_t>(plan_.neural_drafts), 0);
        }
        for (std::int32_t j = 0; j < A; ++j) { ++stats.accepted_per_position[static_cast<std::size_t>(j)]; }
        for (std::int32_t j = 0; j < K; ++j) {
            ++L().mtp_offered[static_cast<std::size_t>(j)];
            if (j < A) { ++L().mtp_taken[static_cast<std::size_t>(j)]; }
        }
        for (std::int32_t j = 0; j < K && j <= A; ++j) {
            double& a = L().mtp_accept[static_cast<std::size_t>(j)];
            a         = (1.0 - kAcceptanceWeight) * a + kAcceptanceWeight * (j < A ? 1.0 : 0.0);
        }
        return LC;
    }

    // The round's eligibility, every active row (try_speculate's own checks, generalized): one
    // ineligible row falls the whole round back to today's plain decode_rows(), simple and
    // conservative.
    std::optional<PendingBatch> try_speculate_rows(std::span<const SequenceHandle> sequences,
                                                   std::span<const runtime::RoundBudget> budgets,
                                                   runtime::TokenMaskProvider* masks, Clock::time_point start) {
        if (!options_.mtp_joint_acceptance || !options_.mtp_rows_verify) { return std::nullopt; }
        const auto B = static_cast<std::int32_t>(sequences.size());
        std::array<std::int32_t, kMaximumLanes> limits{};
        for (std::int32_t b = 0; b < B; ++b) {
            select_lane(ContractAccess::lane(sequences[static_cast<std::size_t>(b)]));
            const auto& budget = budgets[static_cast<std::size_t>(b)];
            if (plan_.drafts == 0 || !L().mtp_live || (masks != nullptr && masks->constrained(static_cast<std::size_t>(b))) ||
                cpu_verify_failed()) {
                return std::nullopt;
            }
            const std::int64_t room = std::min<std::int64_t>(static_cast<std::int64_t>(budget.generated_tokens_remaining) - 1,
                                                              static_cast<std::int64_t>(L().extent) - L().state_tokens - 1);
            const std::int32_t limit = static_cast<std::int32_t>(std::clamp<std::int64_t>(room, 0, plan_.neural_drafts));
            if (limit <= 0) { return std::nullopt; }
            limits[static_cast<std::size_t>(b)] = limit;
        }
        // Fewer drafts per row as rows are added, so N * W stays within the column bound below:
        // two rows verify three drafts each, three or four rows one, five or more decode plain.
        // (Without batched_drafts_share_width the rows keep their smallest limit and decline below.)
        std::int32_t shared_limit = *std::min_element(limits.begin(), limits.begin() + B);
        if constexpr (kCardProfile.batched_drafts_share_width) {
            shared_limit = std::min(shared_limit, execution::kMaxForwardRows / B - 1);
        }
        if (shared_limit <= 0) { return std::nullopt; }
        // The dense Ops' column-invariance bound (design doc: "the real ceiling on N is the dense
        // Ops' column-invariance bound, N * W <= kMaxForwardRows"), checked here, before staging or
        // drafting anything, so a config that cannot batch (e.g. 2 lanes at --mtp 7) declines to the
        // existing plain decode_rows() fallback instead of reaching run_rows_verify_front's own
        // bound check after both lanes are already committed to this round.
        if (B * (shared_limit + 1) > execution::kMaxForwardRows) { return std::nullopt; }
        return verify_rows(sequences, shared_limit, start);
    }

    // The round's speculative verification over every row in `sequences`: every row drafts the
    // same shared ceiling, verified together in one batched forward call; acceptance stays per row
    // (accept_row above) against each row's own joint-acceptance-trimmed count.
    PendingBatch verify_rows(std::span<const SequenceHandle> sequences, std::int32_t limit, Clock::time_point start) {
        const nvtx::ScopedRange range(nvtx::Name::DecodeMtpRound, nvtx::Category::Decode);
        // --cpu-verify-misses: the round's CPU legs report to a clear error word, matching the
        // single-row verify()'s own arm/check pair. Without this the batched path's two new MoE
        // calls (layer_rows_verify) could hand the CPU miss service work and never notice it failed
        // (codepulse, PR #451).
        arm_cpu_error(false);
        const auto B    = static_cast<std::int32_t>(sequences.size());
        const std::int32_t W = limit + 1;
        for (std::int32_t b = 0; b < B; ++b) {
            round_lanes_[static_cast<std::size_t>(b)] = ContractAccess::lane(sequences[static_cast<std::size_t>(b)]);
        }
        const std::span<const std::uint32_t> lanes(round_lanes_.data(), static_cast<std::size_t>(B));
        try {
            // Draft every row in turn: cheap beside the verify forward below, reused unchanged from
            // the single-row path via select_lane. row_drafts holds every row's FULL `limit`
            // drafted tokens (not joint-acceptance-trimmed): the round's shared width W = limit + 1
            // must stay uniform across rows for staging (every row's history is extended by exactly
            // limit tokens below), so joint acceptance's own per-row trim (row_kept, which can be
            // smaller than limit) is applied only at accept time, as a narrower span over the same
            // full drafts -- never by shortening what is staged into the forward.
            std::array<std::vector<TokenId>, kMaximumLanes> row_drafts;
            std::array<std::int32_t, kMaximumLanes> row_kept{};
            for (std::int32_t b = 0; b < B; ++b) {
                select_lane(lanes[static_cast<std::size_t>(b)]);
                // The round's attention verify pools from a copy of row b's own live tail (the
                // single-row path's "verification pools from copies of the live tails", generalized
                // per row): without this, attention_rows_verify's qsa_pool_keys reads whatever
                // rows_tails last held, which was never written for this row, every round.
                if (tails_base_ != nullptr) {
                    CUDA_CHECK(cudaMemcpy2DAsync(spec_base() + plan_.spec.rows_tails + static_cast<std::size_t>(b) * plan_.tail,
                                                 plan_.spec.rows_tails_layer_stride, tails_base_, tail_layer_stride_,
                                                 plan_.tail, c_.attention_layers, cudaMemcpyDeviceToDevice,
                                                 device_.stream));
                }
                const auto drafted = mtp_draft(limit);
                const std::span<const float> probs(static_cast<const float*>(draft_probs_host_.data()),
                                                   static_cast<std::size_t>(limit));
                const int kept     = joint_acceptance_window(probs, L().joint_threshold.current());
                L().joint_offered  = kept;
                std::copy_n(probs.begin(), kept, L().joint_probs.begin());
                row_kept[static_cast<std::size_t>(b)] = kept;
                row_drafts[static_cast<std::size_t>(b)].assign(drafted.begin(), drafted.end());
            }
            if (static_cast<std::size_t>(B) * static_cast<std::size_t>(W) > logits_capacity_columns_) {
                throw std::logic_error("Qwen3.8-Flash-Next: rows-verify round exceeds the logits scratch capacity");
            }
            stage_rows_verify_inputs(lanes, row_drafts, W);
            cache_before_round(device_.stream);
            join_gdn_fold();
            const execution::ForwardRowsVerify view = rows_verify_view(W);
            auto batch                              = rows_verify_batch(lanes, W, &view);
            Tensor wide32(logits32_.data, DType::FP32, {vocab_, B * W});
            Tensor wide16(logits16_.data, DType::BF16, {vocab_, B * W});
            forward_->run_rows_verify_front(batch);
            forward_->run_rows_verify_back(batch, wide32);
            ops::cast_fp32_to_bf16(wide32, wide16, device_.stream);
            // The single-row verify()'s own enqueue_route_download(s, W) call, generalized to this
            // round's B * W columns: Forward::moe() recorded routes for all of them, and
            // settle_round(B * W, ...) below drives ExpertResidency::after_round() over that same
            // column count -- without this download, after_round() reads the previous round's
            // stale host route buffer instead, corrupting cache hit/promotion decisions on every
            // batched round (codepulse, PR #451).
            cache_route_download(device_.stream, B * W);
            std::array<std::int32_t, kMaximumLanes> counts{};
            std::array<bool, kMaximumLanes> constraint_failed{};
            // accept_row's own device_.synchronize() (once per row) is this round's device wait;
            // timed as a whole below so submit_host_ns stays host-only, matching the single-row
            // verify()'s own split (it was all landing in submit_host_ns before, codepulse PR #451).
            (void)begin_logprobs(lanes, B * W, static_cast<std::uint32_t>(W));
            const auto wait = Clock::now();
            for (std::int32_t b = 0; b < B; ++b) {
                select_lane(lanes[static_cast<std::size_t>(b)]);
                const std::span<const TokenId> kept_drafts(row_drafts[static_cast<std::size_t>(b)].data(),
                                                           static_cast<std::size_t>(row_kept[static_cast<std::size_t>(b)]));
                counts[static_cast<std::size_t>(b)] =
                    accept_row(b, W, kept_drafts, wide16, constraint_failed[static_cast<std::size_t>(b)]);
                rows_pending_count_[static_cast<std::size_t>(b)] = counts[static_cast<std::size_t>(b)];
                // Distinguishes a genuine batched round from a single-row MTP round that happened
                // to run while the other lane was idle: rounds/drafted_tokens/accepted_tokens (set
                // by accept_row above) count identically either way, so a test asserting the
                // batched path was actually exercised needs this (codepulse, PR #451).
                ++L().speculative.rows_rounds;
            }
            // Every accept_row above synchronized the device at least once, so this is safe to read
            // now, matching the single-row verify()'s own placement (after its device sync, before
            // anything trusts the round's outputs).
            check_cpu_verify();
            runtime::ExecutionTiming timing;
            timing.device_wait_ns = elapsed_ns(wait);
            timing.submit_host_ns = elapsed_ns(start) - timing.device_wait_ns;
            round_width_          = W;
            deferred_             = true;
            pending_              = ++transaction_;
            for (std::int32_t b = 0; b < B; ++b) {
                Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
                lane.phase = Phase::Pending;
                // Matches decode_rows()'s own placement: accumulated here, at decode time (after
                // accept_row's per-row device_.synchronize() has already waited out this round's
                // real GPU work), not at commit -- a round's wall time is known once, here.
                lane.decode_ns += elapsed_ns(start);
            }
            ++decode_rounds_;
            ++rows_rounds_;
            return with_logprobs(ContractAccess::make_speculative_rows(
                this, pending_, sequences, {rows_pending_tokens_.data(), rows_pending_tokens_.size()},
                {counts.data(), static_cast<std::size_t>(B)}, static_cast<std::uint32_t>(rows_pending_stride_), timing,
                {constraint_failed.data(), static_cast<std::size_t>(B)}));
        } catch (...) {
            for (std::int32_t b = 0; b < B; ++b) {
                select_lane(round_lanes_[static_cast<std::size_t>(b)]);
                release_lane();
            }
            throw;
        }
    }

    // Commits a batched verification round (the N-row sibling of commit_verified): each row keeps
    // its own first accepted_tokens licensed tokens; the GDN fold and QSA tails take those columns'
    // records, one GdnReplayFoldRow per row in a single rows_fold(W).execute() call. Each row's
    // drafter then catches up via mtp_catch_up_row_rows, the same as the single-row path's own
    // mtp_catch_up -- an earlier version of this round skipped that step, reasoning that a stale
    // drafter only costs acceptance rate, never correctness; true in principle, but the magnitude
    // was far worse than expected (acceptance fell to ~5-10% from a ~55-70% baseline, since nothing
    // ever re-synced the drafter chain after the first round), so this is not optional.
    CommitResult commit_speculative_rows(std::span<const SequenceHandle> rows,
                                         std::span<const runtime::CommitDecision> decisions,
                                         const std::array<bool, kMaximumLanes>& constraint_failed,
                                         Clock::time_point start) {
        const cudaStream_t s = device_.stream;
        const auto& sp       = plan_.spec;
        const std::int32_t W = round_width_;
        round_width_          = 1;
        const auto B          = static_cast<std::int32_t>(rows.size());
        CommitResult out;
        out.row_count = B;
        std::array<ops::GdnReplayFoldRow, kMaximumLanes> fold_rows{};
        std::int32_t total_tokens = 0;
        // Released rows' lanes are freed after the fold and settle_round below, exactly like
        // commit_rows()'s own release[]/any_released pattern for the plain multi-row path --
        // deferred rather than released inline, so settle_round and rows_fold still see every row's
        // lane in its normal (not yet reset) state while the round settles.
        std::array<bool, kMaximumLanes> release{};
        bool any_released = false;
        // Pass 1 below only validates decisions, advances history/state and builds fold_rows; the
        // per-row qsa/ple/catch-up writes that commit_verified() schedules after dispatching its
        // own fold (so they can run concurrently with it on the fold stream) move to pass 2, once
        // the complete batch's fold_rows span -- and whether the whole batch can go async -- is
        // known (codepulse, PR #451: the async path was never reachable here at all).
        std::array<std::int32_t, kMaximumLanes> committed_k{}, committed_S{};
        bool any_committed_terminal = false;
        for (std::int32_t b = 0; b < B; ++b) {
            const std::uint32_t lane = ContractAccess::lane(rows[static_cast<std::size_t>(b)]);
            select_lane(lane);
            const auto& d = decisions[static_cast<std::size_t>(b)];
            const bool released = d.cancelled || d.failed;
            if (released) {
                if ((d.cancelled && d.failed) || (!d.cancelled && d.failed != constraint_failed[static_cast<std::size_t>(b)]) ||
                    d.accepted_tokens != 0 || !d.terminal) {
                    for (std::int32_t r = 0; r < B; ++r) {
                        select_lane(ContractAccess::lane(rows[static_cast<std::size_t>(r)]));
                        release_lane();
                    }
                    // commit_rows()'s own equivalent throw clears this too: release_lane() does not,
                    // and the caller already consumed the pending batch, so leaving it true let a
                    // later operation settle this rejected round's cache update as though it were
                    // still pending (codepulse, PR #451).
                    deferred_ = false;
                    throw std::logic_error("Qwen3.8-Flash-Next: a round's pending decision is invalid");
                }
                fold_rows[static_cast<std::size_t>(b)] = {static_cast<std::int32_t>(lane), static_cast<std::int32_t>(lane), 0};
                out.rows[static_cast<std::size_t>(b)].timings     = timings();
                out.rows[static_cast<std::size_t>(b)].speculative = speculative_stats();
                // engine_core.h's commit loop subtracts every returned row's counters from the
                // request's previously observed ones, including a released row, then stores the
                // result back as the new observed value -- leaving this zero after prior nonzero
                // MTP rounds underflows that unsigned subtraction and resets the request's observed
                // statistics (codepulse, PR #451).
                out.rows[static_cast<std::size_t>(b)].speculative_counters = speculative_counters();
                out.rows[static_cast<std::size_t>(b)].disposition =
                    d.failed ? runtime::CommitDisposition::FailedReleased : runtime::CommitDisposition::CancelledReleased;
                // This branch never freed the lane at all, permanently stranding it as occupied
                // (codepulse, PR #451) -- commit_verified's single-row equivalent always does.
                release[static_cast<std::size_t>(b)] = true;
                any_released                         = true;
                continue;
            }
            const auto k = static_cast<std::int32_t>(d.accepted_tokens);
            // A row that continues (not terminal) must commit every licensed token it was handed --
            // exactly commit_verified()'s own `!d.terminal && k != pending_count_` rule. Without
            // this, a nonterminal partial decision silently discarded the remaining licensed tokens:
            // history/state/fold/catch-up all advanced by k while decoding resumed as if the row had
            // genuinely only produced k tokens this round (codepulse, PR #451).
            if (k < 1 || k > rows_pending_count_[static_cast<std::size_t>(b)] ||
                (!d.terminal && k != rows_pending_count_[static_cast<std::size_t>(b)])) {
                for (std::int32_t r = 0; r < B; ++r) {
                    select_lane(ContractAccess::lane(rows[static_cast<std::size_t>(r)]));
                    release_lane();
                }
                deferred_ = false;
                throw std::logic_error("Qwen3.8-Flash-Next: commit exceeds the licensed tokens");
            }
            if (L().joint_offered > 0) {
                L().joint_threshold.observe(std::span<const float>(L().joint_probs.data(),
                                                                   static_cast<std::size_t>(L().joint_offered)),
                                            k - 1);
                L().joint_offered = 0;
            }
            const std::int32_t S = static_cast<std::int32_t>(L().state_tokens);
            if (L().history.size() == L().prompt_tokens) {
                L().first_token_seconds = std::chrono::duration<double>(Clock::now() - L().admitted).count();
                L().cache_at_decode     = cache_stats();
                L().ngram_at_decode     = ngram_counters();
            }
            for (std::int32_t j = 0; j < k; ++j) {
                L().history.push_back(
                    rows_pending_tokens_[static_cast<std::size_t>(b) * rows_pending_stride_ + static_cast<std::size_t>(j)]);
            }
            L().state_tokens += static_cast<std::uint32_t>(k);
            total_tokens += k;
            fold_rows[static_cast<std::size_t>(b)] = {static_cast<std::int32_t>(lane), static_cast<std::int32_t>(lane), k};
            committed_k[static_cast<std::size_t>(b)] = k;
            committed_S[static_cast<std::size_t>(b)] = S;
            any_committed_terminal |= d.terminal;
            L().phase = d.terminal ? Phase::Finishable : Phase::Decode;
            out.rows[static_cast<std::size_t>(b)].disposition =
                d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
            L().permit = false;
        }
        // commit_verified()'s own choice, generalized to the whole batch: async only when every
        // committed row continues (any terminal row forces the conservative, synchronous fold, same
        // as that single row would get on its own). The async-fold counter below only ever counted
        // single-row commits before this; folded entirely, this call is one batch, so it adds one.
        if (fold_stream_ && gdn_fold_on_side_stream(options_, any_committed_terminal)) {
            const ops::GdnReplayFoldPlan& plan = rows_fold(W);
            const std::span<const ops::GdnReplayFoldRow> span(fold_rows.data(), static_cast<std::size_t>(B));
            fold_stream_->run(s, [&](cudaStream_t side) { plan.execute(span, side); });
            g_async_gdn_folds.fetch_add(1, std::memory_order_relaxed);
        } else {
            rows_fold(W).execute({fold_rows.data(), static_cast<std::size_t>(B)}, s);
        }
        // Pass 2: the real live tail and PLE history of each committed row's columns
        // (qsa_commit_tails/ple_conv_commit take one row at a time) and the drafter's catch-up --
        // none of these read the recurrent state or the GDN records the fold above writes, so they
        // are safe to queue on the main stream whether that fold just went sync or async.
        for (std::int32_t b = 0; b < B; ++b) {
            if (release[static_cast<std::size_t>(b)]) { continue; }
            select_lane(ContractAccess::lane(rows[static_cast<std::size_t>(b)]));
            const std::int32_t k = committed_k[static_cast<std::size_t>(b)];
            const std::int32_t S = committed_S[static_cast<std::size_t>(b)];
            auto* host_commit = spec_words_host();
            host_commit[sp.w_commit] = k;
            upload_pinned(spec_words_device() + sp.w_commit, host_commit + sp.w_commit, 4, s);
            const Tensor positions(static_cast<std::byte*>(io_device_.p) + plan_.io.positions + 4ULL * static_cast<std::size_t>(b * W),
                                   DType::I32, {W});
            const Tensor commit = spec_word(sp.w_commit, 1);
            Tensor tail0(tails_base_, DType::BF16, {dim(c_.qsa.index_head_dim), dim(c_.qsa.compress_ratio) - 1});
            ops::qsa_commit_tails(rows_verify_view(W).qsa_keys[static_cast<std::size_t>(b)], positions, commit, tail0,
                                  static_cast<std::int64_t>(tail_layer_stride_), s);
            if (c_.ple) {
                ops::ple_conv_commit(
                    rows_verify_view(W).ple_inputs.slice(2, b, 1).view({dim(c_.residual_width()), W, 1}), commit,
                    ple_state_, ple_slot_, s);
            }
            mtp_catch_up_row_rows(b, S, k, W);
            out.rows[static_cast<std::size_t>(b)].timings              = timings();
            out.rows[static_cast<std::size_t>(b)].speculative          = speculative_stats();
            out.rows[static_cast<std::size_t>(b)].speculative_counters = speculative_counters();
        }
        settle_round(B * W, total_tokens);
        for (std::int32_t b = 0; b < B; ++b) {
            if (!release[static_cast<std::size_t>(b)]) { continue; }
            select_lane(ContractAccess::lane(rows[static_cast<std::size_t>(b)]));
            release_lane();
        }
        if (any_released) { settle_idle(); }
        out.timing.post_host_ns = elapsed_ns(start);
        return out;
    }

    // The most tokens one copy round verifies on this load: copy_drafts(), narrowed to kPartialCacheCopyDrafts
    // when the VRAM expert cache holds under 95% of the routed experts and NINFER_MAX_COPY_DRAFTS is not set.
    std::uint32_t copy_window_cap() const noexcept {
        const std::uint32_t cap = copy_drafts(options_);
        if (copy_drafts_override() != 0 || residency_ == nullptr || !c_.moe) { return cap; }
        const std::uint64_t experts = std::uint64_t{c_.num_hidden_layers} * static_cast<std::uint64_t>(c_.moe->experts);
        return std::uint64_t{residency_->frames()} * 100U < experts * 95U ? std::min(cap, kPartialCacheCopyDrafts) : cap;
    }

    SpeculativeStats speculative_stats() const {
        SpeculativeStats out = L().speculative;
        out.backend          = plan_.drafts > 0 ? SpeculativeBackend::Mtp : SpeculativeBackend::None;
        out.enabled          = plan_.drafts > 0;
        out.draft_window     = static_cast<std::uint32_t>(plan_.neural_drafts);
        out.ngram_draft_tokens = copy_window_cap(); // the copy window a round verifies (0: off)
        return out;
    }

    CommitRowResult::SpeculativeCounters speculative_counters() const {
        if (plan_.drafts == 0) { return {}; }
        const auto& s = L().speculative;
        return {s.rounds,       s.drafted_tokens,       s.accepted_tokens,       s.fallback_steps,
                s.ngram_rounds, s.ngram_drafted_tokens, s.ngram_accepted_tokens, s.relaxed_kept};
    }

    // ---------------------------------------------------------------- expert cache
    // Promotions follow the tokens a round advances. The fill phase (fewer promotions than frames
    // so far) promotes every round; afterwards every promotion_interval-th.
    std::size_t decode_budget(std::uint32_t tokens) {
        const ExpertResidency::Stats& stats = cache_stats();
        if (stats.promotions < residency_->frames()) { return kDecodePromotionsPerLayer * tokens; }
        const std::uint64_t interval = promotion_interval();
        if (interval == 0) { return 0; }
        budget_tokens_ += tokens;
        const std::uint64_t due      = budget_tokens_ / interval;
        budget_tokens_ %= interval;
        return static_cast<std::size_t>(due) * kDecodePromotionsPerLayer;
    }

    std::uint64_t promotion_interval() const {
        if (const auto configured = decode_promotion_interval_override()) { return *configured; }
        const double scaled = static_cast<double>(kDecodePromotionInterval) * kReferenceLinkBytesPerSecond / link_;
        return static_cast<std::uint64_t>(std::clamp<long>(std::lround(scaled), 1L, 8L));
    }

    // A decode or verification round's cache update: `columns` routed columns, promotions for the
    // `tokens` it advanced.
    void settle_round(std::int32_t columns = 1, std::int32_t tokens = 1) {
        if (!deferred_) { return; }
        deferred_ = false;
        // No promotion while another prompt's frames are lent (see advance_prefill).
        if (residency_) {
            residency_->after_round(device_.stream, columns,
                                    tokens > 0 && !any_lease() ? decode_budget(static_cast<std::uint32_t>(tokens)) : 0);
        }
        apply_vram_target(false);
    }

    void measure_link() {
        double rate = options_.link_bytes_per_second;
        const auto banks = parameters_.model.expert_banks();
        if (rate <= 0.0 && !banks.empty() && staging_.p != nullptr) {
            // An idle GPU parks its PCIe link at a low rate: enough repetitions (~0.1-0.3 s) wake it
            // before the best one is taken.
            const std::uint8_t* source = banks.front().host_records;
            if (residency_->partial() && residency_->ram_pool_bytes() >= plan_.staging) { source = residency_->ram_pool(); }
            if (source != nullptr) { rate = measure_h2d_bytes_per_second(source, staging_.p, plan_.staging, 32); }
        }
        if (rate > 0.0) { link_ = rate; }
        // On a slow link a give-back leaves the returned frames free for decode's promotions
        // instead of refilling them in one burst (ExpertResidency::set_refill_on_return): after an
        // 8K-token prompt on a 3.3 GB/s link, decode 64.0 -> 75.7-76.9 tok/s at a higher hit rate
        // (2026-11-18). A fast link refills as before.
        const bool slow_link = link_ > 0.0 && link_ < kSlowLinkShare * kReferenceLinkBytesPerSecond;
        refill_on_return_ = !slow_link;
        if (residency_) { residency_->set_refill_on_return(refill_on_return_); }
        // Wide prefill calls of kWideChunk columns on a slow link only (see kWideChunk).
        wide_call_ = slow_link ? plan_.wide_chunk : std::min(plan_.wide_chunk, kFastLinkWideChunk);
        char text[300];
        std::snprintf(text, sizeof(text),
                      "PCIe link to the GPU: %.1f GB/s%s; prefill calls of up to %d tokens; decode promotion interval "
                      "%llu tokens after warmup (0 disables)%s",
                      link_ / 1e9, options_.link_bytes_per_second > 0.0 ? " (fixed)" : " measured", wide_call(),
                      static_cast<unsigned long long>(promotion_interval()),
                      slow_link ? "; frames a prompt lent come back free (decode promotes into them)" : "");
        diagnostic(text);
    }

    // At a boundary (no round in flight; `idle`: no request active): resizes the expert cache to
    // the VRAM control law's decision.
    void apply_vram_target(bool idle) {
        // Idle means no request at all: another lane's request is still running.
        for (std::uint32_t lane = 0; lane < plan_.lanes && idle; ++lane) { idle = lanes_[lane].phase == Phase::Free; }
        // The pool does not resize while lent: the wide-call lease, or the image handoff that
        // stays lent across the prompt's prefill calls (resize would move or free its frames).
        if (!control_ || !monitor_ || any_lease()) { return; }
        const double now = std::chrono::duration<double>(Clock::now() - vram_epoch_).count();
        const auto d     = control_->decide(monitor_->latest(), pool_now_, frames_now_, now, idle);
        if (d.frames == frames_now_) { return; }
        const std::uint32_t before = frames_now_;
        const auto resized         = residency_->resize(d.frames, device_.stream, *vram_);
        frames_now_                = resized.frames;
        pool_now_                  = residency_->pool_bytes();
        sync_expert_staging_slots();
        const VramSnapshot after   = monitor_->refresh();
        diagnostic(std::string(d.shrink ? "free VRAM fell to " : "free VRAM rose to ") +
                   std::to_string(after.device_free >> 20) + " MiB: expert cache " + std::to_string(before) + " -> " +
                   std::to_string(frames_now_) + " frames");
        if (d.shrink && frames_now_ * 4 < startup_frames_) {
            diagnostic("another program holds VRAM: the expert cache is down to " + std::to_string(frames_now_) + " of " +
                       std::to_string(startup_frames_) + " frames, so decode is slower until that memory is released");
        }
    }

    // --partial-ram-residency: the residency's RAM slots and a reader of the records left in the
    // artifact (plan_load with partial), through a Reader of its own, kept until the experts are placed.
    std::optional<ExpertResidency::PartialSetup> partial_setup() {
        if (!options_.partial_ram_residency) { return std::nullopt; }
        const auto banks = parameters_.model.expert_banks();
        if (options_.partial_slots.size() != banks.size()) {
            throw std::invalid_argument(model_label(c_) + ": --partial-ram-residency needs one RAM slot count per layer");
        }
        for (const auto& bank : banks) {
            if (bank.host_records != nullptr) {
                throw std::logic_error("Qwen3.8-Flash-Next: --partial-ram-residency needs banks left in the artifact");
            }
        }
        partial_reader_ = std::make_unique<artifact::Reader>(options_.artifact_path);
        if (artifact::artifact_id_hex(partial_reader_->artifact_id()) !=
            artifact::artifact_id_hex(parameters_.model.info().artifact_id)) {
            throw std::invalid_argument(model_label(c_) + ": --partial-ram-residency reads its experts from another "
                                        "artifact than the one loaded");
        }
        ExpertResidency::PartialSetup setup;
        setup.slots              = options_.partial_slots;
        setup.stream_ring_frames = options_.partial_stream_ring_frames;
        setup.allow_lend         = partial_wide_lend_enabled();
        setup.read  = [this](std::uint32_t layer, std::uint32_t first, std::uint32_t count, std::span<std::byte> out) {
            const auto& bank = parameters_.model.expert_banks()[layer];
            if (out.size() != static_cast<std::uint64_t>(count) * bank.record_stride || first + count > bank.experts) {
                throw std::logic_error("Qwen3.8-Flash-Next: an expert record read outside its bank");
            }
            partial_reader_->read_into(bank.artifact_offset + static_cast<std::uint64_t>(first) * bank.record_stride, out);
        };
        return setup;
    }

    // --partial-ram-residency: every expert into its frame or RAM slot, before the first request,
    // with the warm start's counts (when a state loads) seeded into the LFRU.
    void place_partial_experts() {
        const auto keys = c_.num_hidden_layers * c_.moe->experts;
        std::optional<expert_cache::WarmStartLoad> warm;
        if (!options_.expert_state.empty() && !options_.partial_state) {
            warm.emplace(expert_cache::load_warm_start({options_.expert_state, options_.expert_state_identity,
                                                        options_.default_expert_state,
                                                        options_.default_expert_state_identity},
                                                       keys));
            expert_state_saved_ = Clock::now();
        }
        if (options_.partial_state) { expert_state_saved_ = Clock::now(); }
        const auto* state = options_.partial_state ? options_.partial_state.get()
                            : warm && warm->load.state ? &*warm->load.state
                                                       : nullptr;
        const auto start  = Clock::now();
        const std::uint32_t loaded =
            residency_->place_partial(options_.partial_vram_keys, state, kSeedCountCap, device_.stream);
        partial_reader_.reset();
        char line[320];
        std::snprintf(line, sizeof(line),
                      "partial RAM residency: %u experts read into VRAM frames (held only there), %u of %u frames; "
                      "the other %u in %.1f GiB of pinned RAM slots (%.2f s)",
                      loaded, loaded, residency_->frames(), keys - loaded,
                      static_cast<double>(residency_->ram_pool_bytes()) / (1ULL << 30),
                      std::chrono::duration<double>(Clock::now() - start).count());
        diagnostic(line);
        expert_state_routed_ = cache_stats().routed;
    }

    // --ngram-ram-mib beyond what the RAM ledger fitted: the rest of the n-gram table's blocks go into the
    // expert RAM slots no expert has used yet. They are pinned already and empty until a long context or a
    // wide prefill pushes experts out of VRAM, and each slot is taken back the moment an expert needs it
    // (lent_ram.h), so this costs no RAM and no expert ever waits for a slot. NINFER_NGRAM_BORROW=0/1 overrides the
    // default (on on Volta, off elsewhere).
    void borrow_ngram_ram() {
        if (!volume_ || !residency_ || !residency_->partial() || options_.ngram_ram_wanted <= options_.ngram_ram_bytes) {
            return;
        }
        // Unset: on on Volta (volta-revival port), off elsewhere.
        if (const char* value = std::getenv("NINFER_NGRAM_BORROW");
            value == nullptr || *value == '\0' ? !kVoltaDefault : value[0] == '0') {
            return;
        }
        const auto& table        = c_.ple->table;
        const auto regions       = residency_->lend_unused_slots();
        const std::uint64_t held = volume_->ram_blocks_wanted();
        const std::uint64_t got  =
            volume_->borrow(regions, (options_.ngram_ram_wanted - options_.ngram_ram_bytes) / table.block_bytes);
        char line[320];
        std::snprintf(line, sizeof(line),
                      "n-gram table: %.2f GiB more of it in expert RAM slots not in use (%.0f%% of its blocks in RAM "
                      "with them); a slot goes back to its expert when a long context or a wide prefill needs it",
                      static_cast<double>(got * table.block_bytes) / (1ULL << 30),
                      table.blocks ? 100.0 * static_cast<double>(held + got) / static_cast<double>(table.blocks) : 0.0);
        diagnostic(line);
    }

    // On a slow link the frames a warm start leaves free fill in the background now, while the
    // server waits for its first request. Otherwise the first wide prefill's give-back fills them
    // all (12 GiB for Qwen3.8-Flash-Next on a 32 GB card: ~4 s at 3.3 GB/s, which the next request
    // waited out), and until then decode promotes them at its own rate (the first requests hit
    // 80-87% instead of 99%+). A fast link keeps the reference behaviour.
    void fill_free_frames_on_slow_link() {
        if (link_ <= 0.0 || link_ >= kSlowLinkShare * kReferenceLinkBytesPerSecond) { return; }
        const std::uint32_t loads = residency_->fill_free(device_.stream);
        if (loads == 0) { return; }
        char line[200];
        std::snprintf(line, sizeof(line),
                      "expert cache: filling %u free frames (%.1f GiB) in the background (a %.1f GB/s link)", loads,
                      static_cast<double>(loads) * static_cast<double>(residency_->frame_stride()) / (1ULL << 30),
                      link_ / 1e9);
        diagnostic(line);
    }

    void warm_start_experts() {
        if (options_.partial_ram_residency) {
            place_partial_experts();
            borrow_ngram_ram();
            return;
        }
        if (options_.expert_state.empty() || !options_.expert_cache || expert_frames() == 0) { return; }
        const auto keys = c_.num_hidden_layers * c_.moe->experts;
        const auto warm = expert_cache::load_warm_start(
            {options_.expert_state, options_.expert_state_identity, options_.default_expert_state,
             options_.default_expert_state_identity},
            keys);
        const auto& load    = warm.load;
        expert_state_saved_ = Clock::now();
        if (!load.state) {
            diagnostic("expert cache: " + load.message + "; it starts empty and fills as requests arrive");
            return;
        }
        const auto start  = Clock::now();
        const auto max_keys = static_cast<std::uint32_t>(kSeedShare * residency_->frames());
        const std::uint32_t loaded = residency_->warm_start(*load.state, kSeedCountCap, max_keys, device_.stream);
        device_.synchronize();
        char line[200];
        const char* source = warm.from_fallback ? "the default state shipped with the model" : "the last session";
        const double gib   = static_cast<double>(loaded) * static_cast<double>(residency_->frame_stride()) /
                           (1ULL << 30);
        std::snprintf(line, sizeof(line),
                      "expert cache: restored the %u most-used experts from %s (%.1f GiB in %.2f s)", loaded,
                      source, gib, std::chrono::duration<double>(Clock::now() - start).count());
        diagnostic(line);
        expert_state_routed_ = cache_stats().routed;
    }

    void save_expert_state() noexcept {
        if (options_.expert_state.empty() || !residency_ || residency_->frames() == 0) { return; }
        try {
            const std::string error = expert_cache::save_expert_state(options_.expert_state, options_.expert_state_identity,
                                                                      residency_->saved_state());
            // The interval restarts either way so a failing save is retried at most every
            // kExpertStateInterval; the routed count only advances when the state reached disk.
            expert_state_saved_ = Clock::now();
            if (!error.empty()) {
                diagnostic("expert state not saved: " + error);
                return;
            }
            expert_state_routed_ = cache_stats().routed;
        } catch (...) {}
    }

    // Between requests: saves when rounds ran since the last save and 10 minutes have passed.
    void maintain_expert_state() noexcept {
        if (options_.expert_state.empty() || cache_stats().routed == expert_state_routed_) { return; }
        if (Clock::now() - expert_state_saved_ < kExpertStateInterval) { return; }
        save_expert_state();
    }

    // ---------------------------------------------------------------- elastic KV
    // Maps (and zeroes) the chunks pages [0, pages) need; false when the device has no memory.
    bool map_kv(std::uint32_t pages) {
        const auto need = plan_.kv.chunks(pages);
        for (std::size_t c = 0; c < need.size(); ++c) {
            if (!need[c] || kv_vmm_->mapped(c)) { continue; }
            if (!kv_vmm_->map(c)) { return false; }
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(kv_vmm_->base()) + c * kKvChunkBytes, 0, kKvChunkBytes,
                                       device_.stream));
        }
        return true;
    }

    // Unmaps the chunks pages [0, pages) do not need; returns the bytes released.
    std::size_t unmap_kv(std::uint32_t pages) {
        const std::size_t before = kv_vmm_->mapped_bytes();
        const auto need          = plan_.kv.chunks(pages);
        for (std::size_t c = 0; c < need.size(); ++c) {
            if (!need[c] && kv_vmm_->mapped(c)) { kv_vmm_->unmap(c); }
        }
        return before - kv_vmm_->mapped_bytes();
    }

    // Device memory the sizing function would give the expert frames now beyond what they hold:
    // free memory (within the OS budget) above the display headroom and the reserve.
    std::uint64_t spare_vram() {
        VramDemand demand = demand_;
        demand.fixed      = 0;
        demand.max_frames = std::numeric_limits<std::uint32_t>::max();
        const VramSizing room = size_expert_frames(vram_->query(), demand);
        return room.frame_bytes > 0 ? static_cast<std::uint64_t>(room.frame_bytes) : 0;
    }

    // The VRAM ledger of the elastic KV pool (Infernix grow_kv / shrink_kv, design §19.3.11): one
    // device budget holds the expert frames and the KV, so the pool grows only into memory the
    // frames have released (or free memory above the headroom), and what it releases goes back to
    // the frames. Backs at least `need` pages; above that lowers the pool to what `need` and the base
    // require. Between requests.
    //
    // Mapping first and taking frames after (the earlier order) placed the growth on top of a VRAM
    // the startup sizing had filled: past this process's WDDM budget and the physical memory, so
    // the OS paged device memory (128K prefill at 447 tok/s) and, with the VRAM monitor reading
    // free memory meanwhile, cuMemSetAccess failed with CUDA_ERROR_NOT_READY.
    void ensure_kv(std::uint32_t need) {
        if (!kv_vmm_ || !residency_) { return; } // a dense model backs its whole pool at startup
        need = std::min(need, plan_.pool_pages);
        std::uint32_t target = std::max(plan_.base_pages, (need + kKvGrowPages - 1) / kKvGrowPages * kKvGrowPages);
        target               = std::min(target, plan_.pool_pages);
        if (target == backed_pages_) { return; }
        device_.synchronize();
        residency_->drain(device_.stream);
        const std::uint64_t stride = residency_->frame_stride();
        const std::uint32_t frames = residency_->frames();
        if (target > backed_pages_) {
            const std::size_t added = plan_.kv.mapped_bytes(target) - kv_vmm_->mapped_bytes();
            const std::uint64_t spare = spare_vram();
            const std::uint32_t give =
                kv_growth_frames(added, spare, frames, stride, ExpertResidency::kChunkBytes);
            // Growth is all or nothing: a failure unmaps what this attempt mapped, gives the frames
            // back and refreshes the accounting the resize changed, so the next request starts from a
            // consistent pool.
            try {
                if (give != 0) {
                    const auto resized = residency_->resize(frames - give, device_.stream, *vram_);
                    if (resized.frames > frames - give) {
                        throw std::logic_error("Qwen3.8-Flash-Next: the expert cache did not release frames for the KV");
                    }
                }
                if (!map_kv(target)) {
                    // The memory is not there after all (another program took it): refuse this request
                    // rather than overcommit the device.
                    throw std::runtime_error(model_label(c_) + ": no VRAM left for this request's KV");
                }
            } catch (...) {
                (void)device_.synchronize_status();
                (void)unmap_kv(backed_pages_);
                // The frames given away for this growth go back, best effort: the chunks above are
                // free again, and a refusal here only leaves the cache smaller for the controller to regrow.
                if (residency_->frames() < frames) {
                    try {
                        (void)residency_->resize(frames, device_.stream, *vram_);
                        (void)device_.synchronize_status();
                    } catch (...) {}
                }
                frames_now_ = residency_->frames();
                pool_now_   = residency_->pool_bytes();
                sync_expert_staging_slots();
                throw;
            }
            kv_taken_ += frames - residency_->frames();
            kv_added_ += added;
            if (control_) { control_->account_fixed(static_cast<std::int64_t>(added)); }
            // The growth is final: commit the pool state before the telemetry below, which queries the
            // device and must not be able to leave backed_pages_ behind the mapped chunks.
            backed_pages_ = target;
            frames_now_   = residency_->frames();
            pool_now_     = residency_->pool_bytes();
            sync_expert_staging_slots();
            char line[320];
            std::snprintf(line, sizeof(line), "KV pool grew to %u pages (%zu MiB, +%zu); expert cache %u -> %u frames (%llu MiB spare)",
                          target, kv_vmm_->mapped_bytes() >> 20, added >> 20, frames, residency_->frames(),
                          static_cast<unsigned long long>(spare >> 20));
            std::string text = line;
            try {
                const VramSnapshot after = vram_->query();
                std::snprintf(line, sizeof(line), "; VRAM free %zu MiB, OS budget %llu, used %llu", after.device_free >> 20,
                              static_cast<unsigned long long>(after.local_budget >> 20),
                              static_cast<unsigned long long>(after.local_usage >> 20));
                text += line;
            } catch (...) {} // telemetry only: the line goes out without the VRAM numbers
            diagnostic(text);
        } else {
            const std::size_t freed = unmap_kv(target);
            if (control_) { control_->account_fixed(-static_cast<std::int64_t>(freed)); }
            // The frames take back what the growths took from them, in proportion to the KV released
            // (all of it once the pool is back to what it held before growing; they released up to a
            // chunk more than the pool mapped, and memory the growths found spare stays spare), up to
            // the cache's own limit (--expert-cache-mib).
            std::uint32_t back = kv_taken_;
            if (freed < kv_added_) {
                back = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(kv_taken_, (static_cast<std::uint64_t>(kv_taken_) * freed + kv_added_ - 1) / kv_added_));
            }
            kv_taken_ -= back;
            kv_added_ -= std::min<std::uint64_t>(kv_added_, freed);
            const std::uint32_t regrow = std::min(frames + back, demand_.max_frames);
            if (regrow > frames) {
                std::exception_ptr failure;
                try {
                    (void)residency_->resize(regrow, device_.stream, *vram_);
                } catch (...) { failure = std::current_exception(); }
                // A refused mapping leaves the cache short of `regrow`: keep what was not restored as
                // debt, so a later shrink (or the next growth's accounting) still owes it.
                const std::uint32_t restored = residency_->frames() > frames ? residency_->frames() - frames : 0;
                kv_taken_ += (regrow - frames) - std::min(restored, regrow - frames);
                if (failure) {
                    // The chunks are already unmapped: commit the pool state before propagating.
                    backed_pages_ = target;
                    frames_now_   = residency_->frames();
                    pool_now_     = residency_->pool_bytes();
                    sync_expert_staging_slots();
                    std::rethrow_exception(failure);
                }
            }
            diagnostic("KV pool shrank to " + std::to_string(target) + " pages; expert cache " + std::to_string(frames) +
                       " -> " + std::to_string(residency_->frames()) + " frames");
        }
        backed_pages_ = target;
        frames_now_   = residency_->frames();
        pool_now_     = residency_->pool_bytes();
        sync_expert_staging_slots();
    }

    void sync_expert_staging_slots() {
        if (!forward_ || !residency_) { return; }
        const bool force_stage = [] {
            const char* v = std::getenv("NINFER_FULL_CACHE_STAGE");
            // Unset: bypassed on Volta (volta-revival port); other cards keep it, as before the port.
            if (v == nullptr || *v == '\0') { return !kVoltaDefault; }
            return std::strcmp(v, "1") == 0;
        }();
        const bool can_skip = !force_stage && residency_->frames() >= ExpertResidency::max_frames(c_) &&
                              (c_.hidden_size == ops::offloaded_moe::kQwen4A3bShape.hidden || !residency_->partial());
        forward_->set_expert_staging_slots(can_skip ? 0 : kStagingSlots);
    }

    // ---------------------------------------------------------------- reporting
    void diagnostic(const std::string& text) const noexcept {
        try {
            std::fprintf(stderr, "[%s] %s\n", log_tag(c_).c_str(), text.c_str());
            std::fflush(stderr);
        } catch (...) {}
    }

    void report_startup() {
        const double gib = 1ULL << 30;
        char line[400];
        if (!c_.moe) {
            std::snprintf(line, sizeof(line), "dense model: no expert cache; KV %u tokens %s, %.0f MiB backed",
                          plan_.pool_pages * kPagedKVPageSize, kv_format_name(plan_.kv.stored.storage),
                          static_cast<double>(kv_vmm_ ? kv_vmm_->mapped_bytes() : kv_backing_.bytes) / (1 << 20));
            diagnostic(line);
        } else {
        std::snprintf(line, sizeof(line),
                      "expert cache: %u frames (%.2f GiB, %.1f%% of the %u routed experts); KV %u tokens %s, %.0f MiB "
                      "backed (grows to %.0f MiB from the frames)",
                      residency_->frames(), static_cast<double>(residency_->frames()) * plan_.frame_stride / gib,
                      100.0 * residency_->frames() / (c_.num_hidden_layers * c_.moe->experts),
                      c_.num_hidden_layers * c_.moe->experts, plan_.pool_pages * kPagedKVPageSize,
                      kv_format_name(plan_.kv.stored.storage),
                      static_cast<double>(kv_vmm_ ? kv_vmm_->mapped_bytes() : kv_backing_.bytes) / (1 << 20),
                      static_cast<double>(plan_.kv.mapped_bytes(plan_.pool_pages)) / (1 << 20));
        diagnostic(line);
        }
        diagnostic(sizing_.describe());
    }

    // The expert cache and n-gram traffic of the finished request: one line per request.
    void report_request() const noexcept {
        try {
            // Checked once per request (cheap: an atomic load), not per n-gram read. A 2026-11-11
            // session measured this collapsing decode speed on one rented box when it fires; see
            // ReadOnlyFile::serial_fallback_calls.
            if (!ngram_fallback_warned_ && volume_ && volume_->used_serial_fallback()) {
                ngram_fallback_warned_ = true;
                diagnostic("n-gram volume: kernel AIO is unavailable (or failed) for its reads, so every "
                           "read falls back to one block at a time with no overlap; this has been measured "
                           "to collapse decode speed severely. Check the host's AIO support "
                           "(/proc/sys/fs/aio-max-nr, container seccomp policy) if decode seems far slower "
                           "than expected");
            }
            if (plan_.drafts > 0) {
                // The request's speculation: rounds, acceptance, and acceptance at each draft position.
                const auto& sp = L().speculative;
                std::string per;
                for (std::size_t j = 0; j < static_cast<std::size_t>(plan_.neural_drafts); ++j) {
                    // Of the rounds that drafted position j + 1: offered, and the share accepted.
                    char item[64];
                    std::snprintf(item, sizeof(item), "%s%llu:%.1f%%", j ? " " : "",
                                  static_cast<unsigned long long>(L().mtp_offered[j]),
                                  L().mtp_offered[j] ? 100.0 * static_cast<double>(L().mtp_taken[j]) /
                                                             static_cast<double>(L().mtp_offered[j])
                                                       : 0.0);
                    per += item;
                }
                char line[480];
                std::snprintf(line, sizeof(line),
                              "mtp: %llu verification rounds (%llu DFlash2, %llu n-gram copies, %llu of %llu copied tokens "
                              "accepted), %llu plain; %llu drafted, %llu accepted "
                              "(%.1f%%); %.2f tokens per verification round; draft position 1.. offered:accepted [%s]",
                              static_cast<unsigned long long>(sp.rounds), static_cast<unsigned long long>(L().dflash2_rounds),
                              static_cast<unsigned long long>(sp.ngram_rounds),
                              static_cast<unsigned long long>(sp.ngram_accepted_tokens),
                              static_cast<unsigned long long>(sp.ngram_drafted_tokens),
                              static_cast<unsigned long long>(sp.fallback_steps),
                              static_cast<unsigned long long>(sp.drafted_tokens),
                              static_cast<unsigned long long>(sp.accepted_tokens),
                              sp.drafted_tokens ? 100.0 * static_cast<double>(sp.accepted_tokens) /
                                                      static_cast<double>(sp.drafted_tokens)
                                                : 0.0,
                              sp.rounds ? 1.0 + static_cast<double>(sp.accepted_tokens) / static_cast<double>(sp.rounds)
                                        : 0.0,
                              per.c_str());
                diagnostic(line);
            }
            const auto& s = cache_stats();
            const auto& a = L().cache_at_admission;
            const auto n  = ngram_counters();
            const auto& m = L().ngram_at_admission;
            const std::uint64_t routed = s.routed - a.routed, hits = s.hits - a.hits;
            const auto& d = L().cache_at_decode;
            const std::uint64_t decode_routed = s.routed - d.routed, decode_hits = s.hits - d.hits;
            const std::uint32_t generated =
                L().history.size() > L().prompt_tokens ? static_cast<std::uint32_t>(L().history.size() - L().prompt_tokens) : 0;
            std::size_t free_vram = 0, total_vram = 0;
            if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) { free_vram = 0; }
            char text[640];
            std::snprintf(text, sizeof(text),
                          "request: %u prompt + %u generated tokens; prefill %.2f s, decode %.2f s (%.2f tok/s); expert "
                          "cache %u frames, %.1f%% of %llu routed experts hit, %llu promotions; decode %.1f%% of %llu hit, "
                          "%llu promotions; since start %.1f%%; n-gram rows %llu (%llu cached, %llu from RAM (%.0f%% of the blocks held), %llu block reads, %.2f s; "
                          "decode %llu block reads, %.2f s); VRAM free %zu MiB",
                          L().prompt_tokens, generated, seconds(L().prefill_ns), seconds(L().decode_ns),
                          L().decode_ns ? (generated > 1 ? (generated - 1) / seconds(L().decode_ns) : 0.0) : 0.0,
                          expert_frames(), routed ? 100.0 * static_cast<double>(hits) / static_cast<double>(routed) : 0.0,
                          static_cast<unsigned long long>(routed),
                          static_cast<unsigned long long>(s.promotions - a.promotions),
                          decode_routed ? 100.0 * static_cast<double>(decode_hits) / static_cast<double>(decode_routed) : 0.0,
                          static_cast<unsigned long long>(decode_routed),
                          static_cast<unsigned long long>(s.promotions - d.promotions),
                          s.routed ? 100.0 * static_cast<double>(s.hits) / static_cast<double>(s.routed) : 0.0,
                          static_cast<unsigned long long>(n.rows - m.rows), static_cast<unsigned long long>(n.hits - m.hits),
                          static_cast<unsigned long long>(n.ram - m.ram),
                          c_.ple && c_.ple->table.blocks
                              ? 100.0 * static_cast<double>(volume_->ram_blocks_loaded()) /
                                    static_cast<double>(c_.ple->table.blocks)
                              : 0.0,
                          static_cast<unsigned long long>(n.reads - m.reads), seconds(n.read_ns - m.read_ns),
                          static_cast<unsigned long long>(n.reads - L().ngram_at_decode.reads),
                          seconds(n.read_ns - L().ngram_at_decode.read_ns), free_vram >> 20);
            diagnostic(text);
            if (stream_ && leases_ != 0) {
                const auto& st = stream_->stats();
                std::snprintf(text, sizeof(text),
                              "wide prefill since start: %llu leases, %llu experts streamed in %llu copies, %llu left to "
                              "staging, workspace peak %zu MiB of %zu, %llu frames refilled after prefill",
                              static_cast<unsigned long long>(leases_), static_cast<unsigned long long>(st.streamed),
                              static_cast<unsigned long long>(st.copies), static_cast<unsigned long long>(st.left),
                              wide_peak_ >> 20, plan_.wide_work >> 20, static_cast<unsigned long long>(refilled_));
                diagnostic(text);
            } else if (stream_ && residency_ && residency_->partial()) {
                const auto& st = stream_->stats();
                std::snprintf(text, sizeof(text),
                              "partial DMA prefill since start: %llu experts streamed in %llu copies, %llu cold (CPU), "
                              "%llu left to staging (ring %u frames)",
                              static_cast<unsigned long long>(st.streamed), static_cast<unsigned long long>(st.copies),
                              static_cast<unsigned long long>(st.cold), static_cast<unsigned long long>(st.left),
                              residency_->stream_ring_frames());
                diagnostic(text);
            }
            // The ops library counts linears the sm_70 tensor-core route handed back for want of
            // workspace (they run the default kernels, more slowly); a rise is a workspace sizing
            // gap, reported here because the ops library does not log.
            const std::uint64_t tc_fallbacks = ops::sm70_tensor_core_fallbacks();
            if (tc_fallbacks > tc_fallbacks_reported_) {
                std::snprintf(text, sizeof(text),
                              "sm_70 tensor cores: %llu linear calls since start found too little workspace and ran "
                              "the default kernels",
                              static_cast<unsigned long long>(tc_fallbacks));
                diagnostic(text);
                tc_fallbacks_reported_ = tc_fallbacks;
            }
        } catch (...) {}
    }

    mutable std::uint64_t tc_fallbacks_reported_ = 0; // ops::sm70_tensor_core_fallbacks at the last report

    const execution::Parameters& parameters_;
    DeviceContext& device_;
    const TextConfig& c_;
    ProgramOptions options_;
    std::optional<NgramVolume> volume_; // without a PLE layer: none

    mutable bool ngram_fallback_warned_ = false;
    std::optional<NgramHash> hash_;
    Layout plan_;
    std::int32_t vocab_ = 0;

    std::unique_ptr<VramBudgetSource> vram_;
    VramSizing sizing_;
    VramDemand demand_; // as sized at startup: the frames' and the KV's one device ledger
    std::optional<VramControl> control_;
    std::unique_ptr<VramMonitor> monitor_;
    std::unique_ptr<artifact::Reader> partial_reader_; // --partial-ram-residency, until the experts are placed
    Clock::time_point vram_epoch_{};
    std::uint32_t frames_now_ = 0, startup_frames_ = 0;
    std::uint64_t pool_now_ = 0;
    double link_            = kReferenceLinkBytesPerSecond;
    std::int32_t wide_call_ = 0; // wide_call(): set by measure_link
    std::int32_t lease_width_ = 0; // a held lease narrower than wide_call_ (too few frames lendable), else 0
    bool lend_refusal_reported_ = false;

    DeviceBuffer state_backing_;
    std::unique_ptr<VmmRange> kv_vmm_;
    DeviceBuffer kv_backing_;
    std::byte* kv_base_         = nullptr;
    std::uint32_t backed_pages_ = 0;
    std::uint32_t kv_taken_     = 0; // expert frames the pool's growths took and not yet returned
    std::uint64_t kv_added_     = 0; // the bytes those growths mapped and not yet released
    DeviceBuffer io_device_;
    // Refusal steering (ProgramOptions::steering): the device table the Forward reads, and each
    // vector's identity tag (variant_tags_); both empty without a vector.
    DeviceBuffer steering_backing_;
    execution::SteeringTable steering_table_;
    // LoRA (ProgramOptions::loras): the device table the Forward reads and its sites' workspace;
    // null and empty without an adapter.
    std::shared_ptr<const execution::LoraTable> lora_table_;
    DeviceBuffer lora_workspace_;
    // The context-cache tag of each (steering vector, LoRA adapter) selection, index
    // (vector + 1) * (adapters + 1) + (adapter + 1) (derive_variant_tags), and every tag but the
    // configuration's; empty without vectors and adapters.
    std::vector<std::uint32_t> variant_tags_;
    std::vector<std::uint32_t> extra_tags_;
    PinnedHostBuffer io_host_{1};
    PinnedHostBuffer host_token_{1};
    PinnedHostBuffer mask_host_{1};
    // --mtp-joint-acceptance: the drafts' probabilities on the device and their pinned staging.
    DeviceBuffer draft_probs_;
    PinnedHostBuffer draft_probs_host_{1};
    // --hot-embedding-rows: the token embedding's first rows (ProgramDevicePlan::hot_embedding).
    DeviceBuffer hot_embedding_;
    DeviceBuffer draft_head_;               // --mtp-draft-vocab: the gathered head rows and their ids
    Weight draft_head_weight_;
    const std::int32_t* draft_head_ids_ = nullptr;
    const void* cold_embedding_ = nullptr; // the whole table's device pointer in the mapped pinned block
    PinnedHostBuffer config_host_{1};
    // Relaxed drafting's tokenizer facts (ProgramOptions::relaxed_drafting; empty when off).
    qwen3_5::frontend::RelaxedDraftingTokens relaxed_tokens_;
    Tensor logits32_, logits16_, sampled_, sample_position_, token_counts_;
    // The columns logits32_/logits16_ are actually allocated for (logit_columns_for at construction
    // time); verify_rows checks every round's B * W against this before writing past it.
    std::size_t logits_capacity_columns_ = 0;
    Tensor lane_logits_; // BF16 [V, lanes]: each lane's last prefill call's logits (checkpoints, exact hits)
    ops::SamplingConfig* configs_ = nullptr;
    std::uint32_t* masks_         = nullptr;
    // --mtp-constrained: a verification's grammar masks, one per position (empty when off).
    DeviceBuffer verify_masks_;
    std::unique_ptr<WorkspaceArena> work_;
    DeviceBuffer direct_wide_buf_;
    std::uint32_t last_direct_wide_ = 0;
    DeviceBuffer staging_;
    // --cpu-verify-misses or --prefill-cpu-share: the CPU miss service (its thread runs for the
    // Program's life; declared before the forward and the graphs so it is destroyed after them, once
    // the destructor has synchronized) and the mapped error word its calls' waits report to.
    std::unique_ptr<ops::offloaded_moe::CpuMissService> cpu_misses_;
    std::optional<PinnedHostBuffer> cpu_error_; // set only with either option
    std::uint32_t* cpu_error_device_ = nullptr;
    bool cpu_verify_off_reported_    = false;
    bool prefill_share_off_reported_ = false;
    // The error word's host side: armed before a call that may hand the service jobs, read after it
    // (check_cpu_verify, check_cpu_prefill); unbound when off.
    CpuErrorWord cpu_error_word_;
    // --prefill-cpu-share: the widest call the prefill channel serves (0: off) and the LFRU use
    // counts a streamed call's cold sets are ranked by.
    std::int32_t prefill_cpu_columns_ = 0;
    std::vector<std::uint32_t> stream_counts_;
    // --ngram-flag-wait: the mapped flag and error word (64 bytes apart), their device addresses, the
    // round graphs' wait counter, and the flag's last raised value (the count of round launches).
    // Declared before the forward and the graphs, like the CPU miss service's words. Unset when off.
    // ngram_launch_blocking_: CUDA_LAUNCH_BLOCKING=1 at startup, so rounds keep their two parts.
    std::optional<PinnedHostBuffer> ngram_flag_;
    bool ngram_launch_blocking_ = false;
    std::uint32_t* ngram_flag_device_  = nullptr;
    std::uint32_t* ngram_error_device_ = nullptr;
    DeviceBuffer ngram_sequence_;
    std::uint32_t ngram_raised_ = 0;
    std::unique_ptr<ExpertResidency> residency_;
    // --hc-int8: the mixers' int8 copies (declared before the forward, which reads them).
    std::unique_ptr<execution::HcInt8Copies> hc_int8_;
    std::unique_ptr<execution::Forward> forward_;
    DeviceBuffer dflash2_reserve_;            // the drafter's VRAM, held from the plan's check until it is built
    std::unique_ptr<DFlash2Drafter> dflash2_; // --spec dflash2; after forward_, which it writes taps through
    std::vector<TokenId> dflash2_drafts_;     // the round's DFlash2 drafts (verify reads them as a span)
    qwen3_5::detail::NgramMatch ngram_copy_;  // the round's n-gram copy (verify reads its tokens as a span)
    std::vector<float> dflash2_probs_;
    // Wide prefill: the frames lent for the prompt (workspace, stream tables, ring), the arena over
    // their workspace part, and the stream.
    DeviceBuffer partial_stream_tables_;
    std::unique_ptr<execution::ExpertStream> stream_;
    ExpertResidency::FrameLease lease_;
    std::unique_ptr<WorkspaceArena> wide_work_;
    std::int32_t* stream_tables_ = nullptr;
    std::uint32_t ring_first_ = 0, ring_frames_ = 0;
    std::size_t wide_peak_ = 0;
    std::size_t lease_work_         = 0; // the held lease's workspace estimate
    bool lease_work_reported_       = false;
    std::uint64_t leases_ = 0, refilled_ = 0;
    bool refill_on_return_ = true; // the link's give-back policy (a full cache's lease always refills)
    std::uint32_t last_lease_ = 0;
    // The next prefill call's n-gram rows, read on a worker thread while the device runs the current call. Two
    // slots: the current call's rows (read during the previous call) and the next call's (being read).
    std::array<NextRows, 2> ngram_next_{};
    mutable std::future<void> rows_job_;      // the read in flight, if any
    mutable NextRows* pending_slot_ = nullptr; // the slot it writes
    std::vector<std::uint32_t> prefetch_ids_; // its row ids (only the job reads them while it runs)
    Deferred rows_deferred_; // the next call's read, started once read_rows has this call's rows
    // Wide prefill's lease belongs to one lane (the one whose prompt it is sized for).
    std::uint32_t lease_owner_ = 0;
    // The CUDA graphs of a lane: each captures the addresses of its lane's state and KV, so every
    // lane has its own set; the plain round over several rows has one pair.
    struct LaneGraphs {
        DecodeGraphDefinition front_graph, back_graph;
        DecodeGraphExecutable front_exec, back_exec;
        std::uint64_t front_runs = 0, back_runs = 0;
        // --ngram-flag-wait: the plain round and each width's verification as one graph.
        DecodeGraphDefinition round_graph;
        DecodeGraphExecutable round_exec;
        std::vector<DecodeGraphDefinition> verify_round;
        std::vector<DecodeGraphExecutable> verify_round_exec;
        std::vector<std::optional<ops::GdnReplayFoldPlan>> folds;
        std::vector<DecodeGraphDefinition> verify_front, verify_back, draft_graphs, catch_graphs, row_catch_graphs;
        std::vector<DecodeGraphExecutable> verify_front_exec, verify_back_exec, draft_execs, catch_execs, row_catch_execs;
        std::vector<std::uint64_t> verify_runs, verify_back_runs, draft_runs, catch_runs, row_catch_runs;
        // --mtp-staged-drafts: draft step j > 0 alone, continuing the chain (index j).
        std::vector<DecodeGraphDefinition> draft_step_graphs;
        std::vector<DecodeGraphExecutable> draft_step_execs;
        std::vector<std::uint64_t> draft_step_runs;
    };
    std::vector<LaneGraphs> lane_graphs_;
    LaneGraphs& G() noexcept { return lane_graphs_[cur_]; }
    // The plain rows round's graphs, one pair per list of lanes (run_rows_part), least recently used evicted.
    struct RowsGraphs {
        DecodeGraphDefinition front_graph, back_graph;
        DecodeGraphExecutable front_exec, back_exec;
        std::uint64_t front_runs = 0, back_runs = 0;
        std::uint64_t last_use   = 0;
    };
    std::unordered_map<std::uint64_t, std::unique_ptr<RowsGraphs>> rows_graphs_; // at most rows_graph_pairs(lanes)
    std::uint64_t rows_graph_uses_ = 0;
    // MTP speculation (see the MTP section).
    DeviceBuffer spec_backing_;
    PinnedHostBuffer spec_host_{1};
    Tensor mtp_tail_, ple_state_, ple_slot_;
    void* tails_base_ = nullptr;
    std::size_t tail_layer_stride_ = 0; // bytes between one layer's tail and the next, of one lane
    std::optional<execution::MtpChunk> mtp_chunk_;
    // A batched prefill call's segments and their drafter cells (advance_prefill_batch).
    std::array<execution::ForwardSegment, kMaximumLanes> batch_segments_{};
    std::array<execution::MtpChunk, kMaximumLanes> batch_mtp_{};
    std::uint64_t batched_prefills_ = 0;
    bool merge_capture_splits_      = false;
    // The staged call's image columns and its drafter cells' (per sub-chunk).
    // --partial-ram-residency with --vision: the buffer images encode in (ProgramDevicePlan::vision_arena).
    DeviceBuffer vision_arena_;
    execution::VisionInput vision_input_;
    const execution::VisionInput* call_vision_ = nullptr;
    std::vector<execution::VisionInput> mtp_vision_inputs_;
    std::vector<std::optional<GdnReplayRecords>> records_;
    // The N-row batched verify's own records (rows_verify_view), lazily built per width like
    // records_ above, at record_capacity == plan_.lanes -- a separate region, never shared.
    std::vector<std::optional<GdnReplayRecords>> rows_records_;
    // The N-row batched verify's own commit fold plan (rows_fold), Program-level like
    // rows_graphs_ (not per-lane: row i is lane i for the server's whole
    // life, so the view below never changes which physical state it binds).
    std::vector<std::optional<ops::GdnReplayFoldPlan>> rows_folds_;
    // --gdn-async-commit: the fold stream (null when off). Declared after the state and the
    // speculation buffers, so it is destroyed (waiting for the fold in flight) before they are freed.
    std::unique_ptr<GdnFoldStream> fold_stream_;
    std::vector<TokenId> pending_tokens_, drafts_;
    std::int32_t pending_count_ = 0, round_width_ = 1;
    // A batched multi-row verification round's own state (docs/maintainer/mtp-multi-row-lanes-
    // design.md), separate from the single-row members above: row b's licensed tokens at
    // rows_pending_tokens_[b * rows_pending_stride_ .. ), and its licensed count (read at commit,
    // like pending_count_ above but one per row).
    std::vector<TokenId> rows_pending_tokens_;
    std::size_t rows_pending_stride_ = 0;
    std::array<std::int32_t, kMaximumLanes> rows_pending_count_{};
    bool plain_round_           = false;
    std::array<std::uint64_t, 17> verify_rounds_{};

    // The lanes and the one the single-lane helpers act on (select_lane).
    std::array<Lane, kMaximumLanes> lanes_;
    std::uint32_t cur_         = 0;
    // Resident resume (program/resident_lane.h): the endpoint checkpoint each lane's device state still
    // equals since its request finished, and the pool pages holding its KV.
    std::array<ResidentLane<CheckpointHandle>, kMaximumLanes> parked_;
    Lane& L() noexcept { return lanes_[cur_]; }
    const Lane& L() const noexcept { return lanes_[cur_]; }
    // The forward's state views (slot axis last), the drafter's tails, each pool page's use.
    execution::ForwardRowsState state_;
    Tensor mtp_tails_;
    // Per pool page: 0 free, 1 a lane's, 2 a released lane's page a drain still reads (kPageDraining).
    std::vector<std::uint8_t> page_used_;
    // The drains of captures too large for the NVMe tier's RAM frames (start_page_drain), oldest first,
    // and per pool page how many of them read it.
    struct PageDrain {
        std::uint64_t ticket = 0;
        std::vector<std::uint32_t> pages; // pool pages, and the slabs they drain to (one each)
        std::vector<std::uint32_t> slabs;
        std::uint64_t bytes = 0;
        Clock::time_point start{};
    };
    std::deque<PageDrain> page_drains_;
    // A slab still draining: the pool page whose bytes it receives (restore copies them on the device).
    std::unordered_map<std::uint32_t, std::uint32_t> draining_slab_page_;
    std::vector<std::uint16_t> drain_holds_;
    // The lane a context transaction (a binding or a capture) belongs to.
    std::uint32_t tx_lane_ = 0;
    std::uint64_t epoch_       = 0;
    // The open context transaction: a binding (until its restore is polled) or a capture (until
    // its checkpoints are published).
    enum class Tx : std::uint8_t { None, Bind, Capture };
    Tx tx_                     = Tx::None;
    std::uint64_t pending_     = 0; // the open pending transaction, 0 when none
    std::uint64_t transaction_ = 0;
    TokenId pending_token_     = 0;
    // A plain round over several rows: its lanes (row order), their sampled tokens and whether each
    // row's drafter takes the round's cell at commit.
    std::array<std::uint32_t, kMaximumLanes> round_lanes_{};
    std::array<TokenId, kMaximumLanes> round_tokens_{};
    std::array<bool, kMaximumLanes> round_catch_up_{};
    // Token log-probabilities (ops::top_logprobs) in the io block: chosen FP32 [columns], top ids I32 and top
    // log-probabilities FP32 [k, columns], for the logits columns of the round in flight. logprobs_round_ is that
    // round, set by begin_logprobs when one of its rows asks; with_logprobs reads it back after the round's
    // synchronization and hands each row its entries in the round's PendingBatch.
    float* logprobs_chosen_  = nullptr;
    TokenId* logprobs_ids_   = nullptr;
    float* logprobs_values_  = nullptr;
    struct LogprobsRound {
        std::int32_t k       = 0;  // candidates ranked per column (0: no round in flight)
        std::int32_t columns = 0;
        std::uint32_t stride = 1;  // row r's columns start at r * stride
        std::size_t rows     = 0;
        std::array<std::uint32_t, kMaximumLanes> lanes{};
    } logprobs_round_;
    bool deferred_             = false; // a decode round's cache update awaits its commit
    std::uint64_t decode_rounds_ = 0, rows_rounds_ = 0;
    std::uint64_t budget_tokens_ = 0;
    std::vector<std::uint32_t> row_ids_;
    std::vector<std::int32_t> ngram_window_; // ngram_window_rows' token window, kept between calls
    std::vector<std::byte> prefetch_sink_; // the anchor prefetch's rows, read only to fill the volume's cache
    Clock::time_point expert_state_saved_{};
    std::uint64_t expert_state_routed_ = 0;

    // The context cache (docs/maintainer/flash-next-context-cache.md): the pinned Host tier and its
    // checkpoints (null when prefix reuse is off), each attention layer's plane offsets inside a
    // page record and the KV bytes of one page, the state image's layout (state block, the drafter's
    // saved residual, the logits) and slab count, the configuration tag every key carries, the
    // capture transaction's checkpoints, the gather's descriptors, and counters.
    std::unique_ptr<CheckpointTier> tier_;
    NvmeTier* nvme_ = nullptr; // tier_ when it is the NVMe tier
    // tier_ when it is the pinned Host tier and the endpoint staging is set up: a finish's endpoint
    // is written from endpoint_staging_ on endpoint_stream_ (capture_record's staged path).
    HostTier* host_tier_ = nullptr;
    DeviceBuffer endpoint_staging_;
    std::size_t endpoint_stride_ = 0;  // one staging buffer
    std::size_t endpoint_next_   = 0;  // the buffer the next endpoint tries first
    cudaStream_t endpoint_stream_ = nullptr;
    cudaEvent_t endpoint_staged_  = nullptr; // the compute stream's staging copies are done
    // A capture's KV pages still copying on endpoint_stream_ (capture_record), and their descriptor set.
    bool page_copy_pending_       = false;
    std::size_t page_copy_buffer_ = 0;
    // The full-page copies a capture inside a prompt left for flush_deferred_pages(), and the slabs they write
    // (one reference each, held until the copies are issued).
    std::vector<SlabCopy> deferred_copies_;
    std::vector<std::uint32_t> deferred_slabs_;
    bool cache_poisoned_ = false; // poison_cache()
    std::unique_ptr<HostCheckpointStore> cache_;
    CheckpointLayout layout_;  // the checkpoint images' layout
    std::vector<std::array<std::size_t, 5>> record_planes_;
    std::size_t page_kv_bytes_ = 0;
    std::size_t image_saved_ = 0, image_logits_ = 0, image_bytes_ = 0;
    std::uint32_t image_slabs_  = 0;
    std::uint32_t identity_tag_ = 0;
    std::vector<CheckpointHandle> captured_;
    std::vector<SlabCopy> copies_;
    std::uint64_t captures_ = 0, capture_ns_ = 0, captured_bytes_ = 0;
    std::uint64_t restores_ = 0, restore_ns_ = 0, restored_bytes_ = 0, endpoints_skipped_ = 0;

    friend class qwen4_exp::Program;
    friend struct qwen4_exp::ContextReclaimPlan;
};

} // namespace detail

// ---------------------------------------------------------------- contract wrappers

RequestBasePlan::RequestBasePlan(std::shared_ptr<detail::BasePlanImpl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ ? impl_->summary : empty;
}

const qwen3_5::PreparedContextCache& RequestBasePlan::context_cache() const noexcept {
    static const qwen3_5::PreparedContextCache empty;
    return impl_ ? impl_->context_cache : empty;
}

std::vector<std::uint32_t> RequestBasePlan::capture_frontiers() const {
    std::vector<std::uint32_t> out;
    if (impl_) {
        for (const auto& group : impl_->captures) { out.push_back(group.frontier); }
    }
    return out;
}

std::vector<std::uint32_t> RequestBasePlan::shared_prefix_frontiers() const {
    std::vector<std::uint32_t> out;
    if (impl_) {
        for (const auto& group : impl_->captures) {
            if (std::find(group.roles.begin(), group.roles.end(), runtime::CheckpointRole::SharedPrefix) != group.roles.end()) {
                out.push_back(group.frontier);
            }
        }
    }
    return out;
}

std::optional<qwen3_5::PrefixShortlistKey> RequestBasePlan::prefix_shortlist_key(std::uint32_t frontier) const noexcept {
    if (!impl_ || !impl_->identity || frontier == 0 || frontier > impl_->identity->digests.size()) { return std::nullopt; }
    return qwen3_5::PrefixShortlistKey{
        .digests = impl_->identity->digests.at(frontier), .frontier = frontier, .identity_tag = impl_->identity_tag};
}

std::uint64_t ContextReclaimPlan::recovery_loss(std::span<const CheckpointHandle> removed,
                                                std::span<const CheckpointHandle> surviving) const {
    return owner_ ? owner_->checkpoint_recovery_loss(removed, surviving) : 0;
}

qwen3_5::PreparedRecoveryLoss
ContextReclaimPlan::prepare_recovery_loss(std::span<const CheckpointHandle> retained) const {
    if (!owner_) {
        return [](std::span<const CheckpointHandle>, std::span<const CheckpointHandle>) {
            return std::uint64_t{0};
        };
    }
    return owner_->prepare_checkpoint_recovery_loss(retained);
}

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl) noexcept : impl_(std::move(impl)) {}
ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;
std::uint32_t ResumeState::frontier() const noexcept { return impl_ ? impl_->frontier : 0; }

Program::Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}

Program::~Program() noexcept = default;

// The most drafts one verification round holds: MTP's or DFlash2's, or a wider n-gram copy (--ngram-draft-tokens).
std::uint32_t verify_drafts(const ProgramOptions& options) {
    return options.mtp_draft_tokens == 0 ? 0U : std::max(options.mtp_draft_tokens, copy_drafts(options));
}

std::uint32_t shared_expert_columns(const ProgramOptions& options) {
    // Matches plan_layout's own `widest` (program.cpp, the d.work sizing above): under
    // --mtp-rows-verify a genuine batched round calls moe() -- and so Forward::moe()'s
    // shared-expert side-stream -- with up to kMaxForwardRows columns, not just
    // 1 + mtp_draft_tokens. Forward::workspace_bytes() was widened for this; the side-stream arena
    // wasn't, so a valid batched round could allocate shared-expert scratch from an insufficient
    // arena (codepulse, PR #451).
    return std::max({std::min(options.prefill_chunk, options.max_context), options.max_concurrency,
                     1U + verify_drafts(options),
                     options.mtp_rows_verify ? static_cast<std::uint32_t>(execution::kMaxForwardRows) : 0U});
}

std::uint64_t plan_shared_expert_workspace(const ProgramOptions& options, const TextConfig& config) {
    if (!options.shared_expert_stream) { return 0; }
    return execution::Forward::shared_expert_workspace_bytes(config,
                                                             static_cast<std::int32_t>(shared_expert_columns(options)));
}

std::uint64_t plan_mtp_constrained_masks(const ProgramOptions& options, std::uint32_t public_tokens) {
    if (!options.mtp_constrained || options.mtp_draft_tokens == 0) { return 0; }
    const std::uint64_t words = (static_cast<std::uint64_t>(public_tokens) + 31) / 32;
    return 4ULL * words * (1ULL + options.mtp_draft_tokens);
}

std::size_t plan_hc_fused_read_workspace(const ProgramOptions& options, const TextConfig& config,
                                         std::int32_t columns) {
    return options.hc_fused_read ? execution::Forward::hc_fused_read_workspace_bytes(config, columns) : 0;
}

std::uint64_t plan_hc_int8(const ProgramOptions& options, const TextConfig& config) {
    if (!options.hc_int8) { return 0; }
    const std::uint32_t width = config.residual_width(), rank = config.hc.rank;
    const std::uint64_t block = execution::HcInt8Copies::mixer_bytes(rank + config.hc.streams, width, rank);
    const std::uint64_t final_mixer = execution::HcInt8Copies::mixer_bytes(rank, width, rank);
    const bool drafter = options.mtp_draft_tokens > 0;
    return (2ULL * config.num_hidden_layers + (drafter ? 2U : 0U)) * block + (drafter ? 2U : 1U) * final_mixer +
           execution::HcInt8Copies::kStatusBytes;
}

std::uint64_t plan_lora(const ProgramOptions& options, const TextConfig& config, std::int32_t columns) {
    if (options.loras.empty()) { return 0; }
    std::int32_t rank = 0;
    for (const auto& adapter : options.loras) {
        if (adapter->adapted_modules > 0) { rank = std::max(rank, (adapter->rank + 7) / 8 * 8); }
    }
    const auto widest_input = static_cast<std::int32_t>(execution::lora_widest_input(config));
    // The workspace of one site at the widest call, with room for the arena's alignment.
    const std::size_t workspace = rank > 0 ? ops::lora_workspace_bytes(rank, widest_input, std::max(columns, 1)) + 256 : 0;
    return execution::lora_table_bytes(options.loras, config) + workspace;
}

std::uint64_t plan_steering(const ProgramOptions& options, const TextConfig& config) {
    return static_cast<std::uint64_t>(options.steering.size()) * config.num_hidden_layers * config.hidden_size *
           sizeof(float);
}

std::uint64_t mtp_draft_head_stored_row_bytes(const ProgramOptions& options) {
    if (!options.mtp_draft_head_iq4) { return options.mtp_draft_head_row_bytes; }
    // A Q8_0 row of K values is K / 32 * 34 bytes; its IQ4_XS copy K / 256 * 136.
    return options.mtp_draft_head_row_bytes / 34 * 32 / 256 * 136;
}

std::uint64_t mtp_draft_head_ids_offset(const ProgramOptions& options) {
    if (!options.mtp_draft_vocab || options.mtp_draft_tokens == 0) { return 0; }
    const std::uint64_t rows = options.mtp_draft_vocab->size();
    return (rows * mtp_draft_head_stored_row_bytes(options) + 255) / 256 * 256;
}

bool partial_elastic_kv_enabled() noexcept {
    static const bool on = env_switch("NINFER_PARTIAL_ELASTIC_KV", kVoltaDefault);
    return on;
}

// Prompt tokens left from which a cache holding every expert still lends for wide prefill calls:
// NINFER_FULL_CACHE_WIDE_MIN, 8192 by default on Volta (volta-revival port) and 0 elsewhere; 0 never lends from a
// full cache.
std::int32_t full_cache_wide_min() noexcept {
    static const std::int32_t tokens = [] {
        const char* value = std::getenv("NINFER_FULL_CACHE_WIDE_MIN");
        return value == nullptr || *value == '\0' ? (kVoltaDefault ? 8192 : 0) : std::max(0, std::atoi(value));
    }();
    return tokens;
}

bool partial_wide_lend_enabled() noexcept {
    static const bool on = env_switch("NINFER_PARTIAL_WIDE_LEND", kVoltaDefault);
    return on;
}

std::int32_t configured_wide_chunk() noexcept {
    static const std::int32_t width = [] {
        const char* value = std::getenv("NINFER_WIDE_CHUNK");
        if (value == nullptr || *value == '\0') { return detail::default_wide_chunk(); }
        const int parsed = std::atoi(value);
        if (parsed < 1024) { return detail::default_wide_chunk(); }
        return static_cast<std::int32_t>((parsed / 128) * 128);
    }();
    return width;
}

std::uint32_t partial_stream_ring_frames(const TextConfig& config, bool partial) noexcept {
    if (!partial || !config.moe) { return 0; }
    const char* value = std::getenv("NINFER_PARTIAL_STREAM_RING_FRAMES");
    if (value == nullptr || *value == '\0') { return 0; }
    const int parsed = std::atoi(value);
    if (parsed < 2) { return 0; }
    const std::uint32_t max_ring = 2U * config.moe->experts;
    return std::min(static_cast<std::uint32_t>(parsed), max_ring) & ~1U;
}

std::uint64_t plan_mtp_draft_head(const ProgramOptions& options) {
    if (!options.mtp_draft_vocab || options.mtp_draft_tokens == 0) { return 0; }
    return mtp_draft_head_ids_offset(options) + 4ULL * options.mtp_draft_vocab->size();
}

bool draft_vocab_cjk_bytes(std::string_view bytes) noexcept {
    if (bytes.empty()) { return false; }
    bool continuation_only = true;
    for (std::size_t i = 0; i < bytes.size();) {
        const auto b = static_cast<unsigned char>(bytes[i]);
        if (b >= 0xE3 && b <= 0xE9) { return true; }
        if ((b & 0xC0) != 0x80) { continuation_only = false; }
        if (b >= 0xE0 && b <= 0xEF && i + 2 < bytes.size()) {
            const auto b1 = static_cast<unsigned char>(bytes[i + 1]), b2 = static_cast<unsigned char>(bytes[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                const unsigned cp = ((b & 0x0FU) << 12U) | ((b1 & 0x3FU) << 6U) | (b2 & 0x3FU);
                if ((cp >= 0xFF00 && cp <= 0xFFEF) || (cp >= 0xAC00 && cp <= 0xD7AF)) { return true; }
                i += 3;
                continue;
            }
        }
        ++i;
    }
    return continuation_only;
}

std::vector<std::int32_t> tokenizer_draft_vocab(std::int32_t public_tokens,
                                                const std::function<std::string_view(std::int32_t)>& token_bytes,
                                                std::span<const int> added_ids) {
    std::vector<std::int32_t> ids;
    const std::int32_t common = std::min(public_tokens, kDraftVocabCommonIds);
    ids.reserve(static_cast<std::size_t>(common) + 32768);
    for (std::int32_t id = 0; id < common; ++id) { ids.push_back(id); }
    for (std::int32_t id = common; id < std::min(public_tokens, kDraftVocabCjkEnd); ++id) {
        if (draft_vocab_cjk_bytes(token_bytes(id))) { ids.push_back(id); }
    }
    for (const int id : added_ids) {
        if (id >= 0 && id < public_tokens) { ids.push_back(id); }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.size() < 2) { throw std::runtime_error("--mtp-draft-vocab: the tokenizer gives fewer than two draft ids"); }
    if (ids.size() % 2 != 0) { ids.push_back(ids.back()); }
    return ids;
}

std::vector<std::int32_t> load_draft_vocab(const std::filesystem::path& path, std::int32_t public_tokens) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("--mtp-draft-vocab: cannot read " + path.string()); }
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.empty() || raw.size() % 4 != 0) {
        throw std::runtime_error("--mtp-draft-vocab: " + path.string() + " is not a list of int32 token ids");
    }
    std::vector<std::int32_t> ids;
    ids.reserve(raw.size() / 4);
    for (std::size_t at = 0; at < raw.size(); at += 4) {
        const auto* b = reinterpret_cast<const unsigned char*>(raw.data() + at);
        const auto v  = static_cast<std::int32_t>(static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8U) |
                                                  (static_cast<std::uint32_t>(b[2]) << 16U) |
                                                  (static_cast<std::uint32_t>(b[3]) << 24U));
        if (v >= 0 && v < public_tokens) { ids.push_back(v); }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.size() < 2) { throw std::runtime_error("--mtp-draft-vocab: " + path.string() + " lists fewer than two usable ids"); }
    if (ids.size() % 2 != 0) { ids.push_back(ids.back()); }
    return ids;
}

std::uint64_t plan_mtp_draft_probs(const ProgramOptions& options) {
    if (!options.mtp_joint_acceptance || options.mtp_draft_tokens == 0) { return 0; }
    return 4ULL * options.mtp_draft_tokens;
}

CpuMissPlan plan_cpu_misses(const ProgramOptions& options) {
    namespace om        = ops::offloaded_moe;
    const bool verify   = options.cpu_verify_misses && options.mtp_draft_tokens > 0;
    const bool prefill  = options.prefill_cpu_share_num > 0;
    if (!verify && !prefill) { return {}; }
    CpuMissPlan p;
    p.workers = static_cast<int>(options.cpu_verify_workers);
    if (verify) {
        // The service's defaults (PR 11: one or two misses hide behind a verification layer's GPU
        // work) but its column cap: the widest verification.
        const om::CpuMissService::Options defaults;
        p.verify_jobs    = defaults.max_jobs;
        // A slow link (startup measures it after this plan) gives the CPU more: the buffers fit both.
        p.verify_jobs_slow_link = std::max(p.verify_jobs, detail::kSlowLinkVerifyJobs);
        // Under --mtp-rows-verify a genuine batched round calls moe() with T = B * W columns (B up
        // to max_concurrency lanes, W up to 1 + drafts), not just the single-row path's 1 + drafts
        // -- cpu_served() rejects any call past max_columns, so sizing this for the single-row case
        // alone silently ran every CPU miss of a batched round on the GPU instead (codepulse, PR
        // #451). try_speculate_rows() already caps B * W at kMaxForwardRows, so that bound applies
        // whichever is smaller.
        const int single_row_columns = static_cast<int>(1 + verify_drafts(options));
        p.verify_columns = options.mtp_rows_verify
                                ? std::min(static_cast<int>(options.max_concurrency) * single_row_columns,
                                           execution::kMaxForwardRows)
                                : single_row_columns;
        p.pcie_divisor   = defaults.pcie_divisor;
    }
    if (prefill) {
        // Every miss may go (Basalt's share has no count cap), in calls of up to the wider of the
        // static chunk and the streamed call (kWideChunk), at most kMaxCpuCallColumns (a wider call
        // stays on the GPU). Partial RAM residency has no expert stream, so its calls are at most
        // the static chunk.
        const std::uint32_t widest =
            options.partial_ram_residency
                ? options.prefill_chunk
                : std::max(options.prefill_chunk, static_cast<std::uint32_t>(detail::kWideChunk));
        p.prefill_jobs    = om::kMaxCpuJobs;
        p.prefill_columns = static_cast<int>(std::min<std::uint32_t>(
            {widest, options.max_context, static_cast<std::uint32_t>(om::kMaxCpuCallColumns)}));
        p.share_num = static_cast<int>(options.prefill_cpu_share_num);
        p.share_den = static_cast<int>(options.prefill_cpu_share_den);
    }
    p.max_jobs    = std::max({p.verify_jobs, p.verify_jobs_slow_link, p.prefill_jobs});
    p.max_columns = std::max(p.verify_columns, p.prefill_columns);
    p.device      = sizeof(std::uint32_t);
    // The service's mapped request, x [H, max_columns], y [H, max_jobs * 8] and its done/heartbeat
    // line (CpuMissService's constructor), then the Program's 64-byte error word.
    p.pinned = sizeof(om::MissRequest) + 2ULL * om::kHidden * static_cast<std::uint64_t>(p.max_columns) +
               2ULL * om::kHidden * static_cast<std::uint64_t>(p.max_jobs) * om::kMaxColumns + 64 + 64;
    // The worker team's buffers (CpuExpertTeam: per job column the A8 codes and scales of x and of
    // h; per job its record geometry) and the service's job list.
    constexpr std::uint64_t kColumnBytes = om::kHidden + 4 * (om::kHidden / 32) + om::kIntermediate + 4 * (om::kIntermediate / 32);
    p.pageable = static_cast<std::uint64_t>(p.max_jobs) *
                 (om::kMaxColumns * kColumnBytes + sizeof(om::RecordGeometry) + sizeof(om::CpuExpertJob));
    return p;
}

bool gdn_fold_on_side_stream(const ProgramOptions& options, bool terminal) noexcept {
    return options.gdn_async_commit && options.mtp_draft_tokens > 0 && !terminal;
}

bool ngram_rows_in_graph(const ProgramOptions& options, bool eager_done, bool launch_blocking) noexcept {
    return options.ngram_flag_wait && options.use_cuda_graph && eager_done && !launch_blocking;
}

NgramFlagPlan plan_ngram_flag_wait(const ProgramOptions& options) noexcept {
    if (!options.ngram_flag_wait) { return {}; }
    // The flag and the error word, each on its own 64-byte line (the host writes one, the device the
    // other); the waits' sequence counter on the device.
    return {sizeof(std::uint32_t), 128};
}

GdnReplayRecordSpec gdn_records_spec(const TextConfig& c, std::int32_t width, bool gdn_head_map) {
    // The copy route tiles q/k to one key head per value head; the map reads the key heads in place.
    const std::uint32_t qk_heads = gdn_head_map ? c.gdn.key_heads : c.gdn.value_heads;
    return {.layers          = static_cast<std::int32_t>(c.gdn_layers),
            .record_capacity = 1,
            .width           = width,
            .conv_channels   = static_cast<std::int32_t>(c.gdn.conv_channels()),
            .qk_heads        = static_cast<std::int32_t>(qk_heads),
            .value_heads     = static_cast<std::int32_t>(c.gdn.value_heads),
            .key_dim         = static_cast<std::int32_t>(c.gdn.key_head_dim),
            .value_dim       = static_cast<std::int32_t>(c.gdn.value_head_dim),
            .head_map        = gdn_head_map ? GdnHeadMap::Tiled : GdnHeadMap::Blocked};
}

std::uint64_t plan_gdn_record_bytes(const ProgramOptions& options, const TextConfig& config) {
    if (options.mtp_draft_tokens == 0) { return 0; }
    LayoutBuilder builder;
    const auto width = static_cast<std::int32_t>(1 + verify_drafts(options));
    return detail::align(plan_gdn_replay_records(builder, gdn_records_spec(config, width, options.gdn_head_map)).payload_bytes());
}

void require_shared_expert_workspace(std::uint64_t need, std::uint64_t planned, std::uint32_t columns) {
    if (need > planned) {
        throw std::invalid_argument("--shared-expert-stream: this model's shared expert Linears need " +
                                    std::to_string(need) + " bytes of scratch at " + std::to_string(columns) +
                                    " columns, more than the " + std::to_string(planned) +
                                    " planned for GGML weights; start without --shared-expert-stream");
    }
}

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const TextConfig& config,
                                       std::uint32_t public_tokens, std::span<const std::uint64_t> record_strides) {
    return detail::ProgramImpl::plan_device(options, config, public_tokens, record_strides);
}

CheckpointGeometry Program::plan_checkpoint(const ProgramOptions& options, const TextConfig& config,
                                            std::uint32_t public_tokens, std::span<const std::uint64_t> record_strides) {
    return detail::ProgramImpl::plan_checkpoint(options, config, public_tokens, record_strides);
}

std::uint32_t CheckpointGeometry::slabs(std::uint64_t bytes) const noexcept {
    if (record == 0) { return 0; }
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(bytes / record, std::numeric_limits<std::uint32_t>::max() / 2));
}

bool CheckpointGeometry::holds_two_checkpoints(std::uint64_t bytes) const noexcept {
    return record != 0 && image_slabs != 0 && slabs(bytes) >= 2ULL * image_slabs;
}

const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->device_plan(); }
const VramSizing& Program::vram_sizing() const noexcept { return impl_->vram_sizing(); }
Program::ExpertCacheCounters Program::expert_cache_counters() const noexcept { return impl_->cache_counters(); }
std::uint64_t Program::process_async_gdn_folds() noexcept {
    return detail::g_async_gdn_folds.load(std::memory_order_relaxed);
}
std::uint64_t Program::process_ngram_flag_rounds() noexcept {
    return detail::g_ngram_flag_rounds.load(std::memory_order_relaxed);
}
std::uint64_t Program::process_ngram_flag_verifications() noexcept {
    return detail::g_ngram_flag_verifications.load(std::memory_order_relaxed);
}
std::uint64_t Program::process_endpoints_skipped() noexcept {
    return detail::g_endpoints_skipped.load(std::memory_order_relaxed);
}
std::uint64_t Program::process_endpoint_room_releases() noexcept {
    return detail::g_endpoint_room_releases.load(std::memory_order_relaxed);
}

std::vector<CheckpointHandle> Program::endpoint_room_victims(SequenceHandle sequence,
                                                             std::span<const CheckpointHandle> points,
                                                             std::size_t shortage) {
    return impl_->endpoint_room_victims(sequence, points, shortage);
}

std::uint64_t Program::process_resident_resumes() noexcept {
    return detail::g_resident_resumes.load(std::memory_order_relaxed);
}

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}

CheckpointHandle Program::install_external_checkpoint(const qwen3_5::PromptGraft&) {
    throw std::invalid_argument("Qwen3.8-Flash-Next has no prompt grafts (they need the context cache)");
}

std::optional<SourceCandidate> Program::inspect_source(const RequestBasePlan& base,
                                                       std::optional<CheckpointHandle> checkpoint, bool consume_source,
                                                       std::span<const CheckpointHandle> private_points,
                                                       std::span<const CheckpointHandle> retired_points) const {
    return impl_->inspect_source(base, checkpoint, consume_source, private_points, retired_points);
}

std::vector<runtime::ContextTransferRequirement> Program::stored_checkpoint_transfers(std::uint32_t frontier) const {
    return impl_->stored_checkpoint_transfers(frontier);
}

qwen3_5::PrefixShortlistKey Program::checkpoint_key(CheckpointHandle checkpoint, std::uint32_t frontier) const {
    return impl_->checkpoint_key(checkpoint, frontier);
}
runtime::ContextResourceUsage Program::checkpoint_footprint(std::span<const CheckpointHandle> handles) const {
    return impl_->checkpoint_footprint(handles);
}
CheckpointSummary Program::checkpoint_summary(CheckpointHandle checkpoint) const {
    return impl_->checkpoint_summary(checkpoint);
}
CheckpointMetadata Program::checkpoint_metadata(CheckpointHandle checkpoint) const {
    return impl_->checkpoint_metadata(checkpoint);
}
bool Program::checkpoint_matches(CheckpointHandle checkpoint, const RequestBasePlan& base) const {
    return impl_->checkpoint_matches(checkpoint, base);
}
runtime::PrefillWork Program::prefill_work(const RequestBasePlan& plan, std::uint32_t begin, std::uint32_t end) const {
    return impl_->work_between(detail::ProgramImpl::base_of(plan), begin, end);
}
std::uint32_t Program::checkpoint_recovery_frontier(CheckpointHandle retained, const RequestBasePlan& base,
                                                    std::uint32_t target) const {
    return impl_->checkpoint_recovery_frontier(retained, base, target);
}
std::uint64_t Program::checkpoint_recovery_loss(std::span<const CheckpointHandle> removed,
                                                std::span<const CheckpointHandle> surviving) const {
    return impl_->checkpoint_recovery_loss(removed, surviving);
}
qwen3_5::PreparedRecoveryLoss
Program::prepare_checkpoint_recovery_loss(std::span<const CheckpointHandle> retained) const {
    return impl_->prepare_checkpoint_recovery_loss(retained);
}
bool Program::valid_checkpoint(CheckpointHandle checkpoint) const noexcept { return impl_->valid_checkpoint(checkpoint); }
bool Program::release_checkpoint(CheckpointHandle checkpoint) noexcept { return impl_->release_checkpoint(checkpoint); }
std::size_t Program::host_bytes_released(std::span<const CheckpointHandle> checkpoints) const {
    return impl_->host_bytes_released(checkpoints);
}
std::size_t Program::release_redundant_host(std::span<const CheckpointHandle>, std::optional<SequenceHandle> pending_backup) {
    return impl_->release_redundant_host(pending_backup);
}
std::optional<Program::EndpointNeed> Program::endpoint_need(SequenceHandle sequence) const {
    return impl_->endpoint_need(sequence);
}
bool Program::reclaim_capture_reservation(runtime::ContextResourceUsage shortage) {
    return impl_->reclaim_capture_reservation(shortage);
}
bool Program::start_capture(SequenceHandle sequence) { return impl_->start_capture(sequence); }
bool Program::capture_is_input(SequenceHandle sequence) const { return impl_->capture_is_input(sequence); }
std::optional<CapturePreparation> Program::prepare_capture(SequenceHandle sequence) {
    return impl_->prepare_capture(sequence);
}
void Program::skip_capture(SequenceHandle sequence) { impl_->skip_capture(sequence); }
ContextReclaimPlan Program::plan_reclaim(std::span<const CheckpointHandle> allowed, std::span<const CheckpointHandle> excluded,
                                         runtime::ContextResourceUsage shortage) const {
    return impl_->plan_reclaim(allowed, excluded, shortage);
}
std::vector<ContextRelease> Program::plan_releases(std::span<const CheckpointHandle> allowed,
                                                   std::span<const CheckpointHandle> excluded,
                                                   runtime::ContextResourceUsage shortage) const {
    return impl_->plan_releases(allowed, excluded, shortage);
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}

void Program::release_units(std::span<const SequenceHandle> sequences) noexcept { impl_->release_units(sequences); }

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane, const SourceCandidate& source,
                                          ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    return impl_->start_binding(base, lane, source, resume);
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    return impl_->poll_context(cancellation);
}

bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing,
                                         runtime::TokenMaskProvider* masks, std::uint32_t,
                                         std::uint32_t) {
    return impl_->advance_prefill(sequence, failed_timing, masks);
}

std::uint32_t Program::batchable_prefill_tokens(SequenceHandle sequence) const noexcept {
    return impl_->batchable_prefill_tokens(sequence);
}

PrefillBatchProgress Program::advance_prefill_batch(std::span<const SequenceHandle> sequences,
                                                    runtime::ExecutionTiming* failed_timing) {
    return impl_->advance_prefill_batch(sequences, failed_timing);
}

void Program::set_merge_capture_splits(bool merge) noexcept { impl_->set_merge_capture_splits(merge); }

ReplayProgress Program::advance_replay(SequenceHandle, runtime::ExecutionTiming*) {
    throw std::logic_error("Qwen3.8-Flash-Next does not pause, so it never replays");
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, failed_timing, masks);
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens,
                                                       std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming* failed_timing) {
    return impl_->append_forced(sequences, row_major_tokens, row_stride, failed_timing);
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    return impl_->commit(std::move(pending), decisions);
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept { return impl_->discard(std::move(pending)); }
FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }
AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }
void Program::fail_all_cleanup() noexcept { impl_->fail_all_cleanup(); }
PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->usage(); }
MemorySummary Program::memory_summary() const noexcept { return impl_->memory(); }

CheckpointImage Program::export_checkpoints(std::span<const CheckpointHandle> points,
                                            const std::optional<PreparedSessionKey>& session, std::string_view binding,
                                            std::vector<std::uint8_t> buffer) const {
    return impl_->export_checkpoints(points, session, binding, std::move(buffer));
}

std::unique_ptr<CheckpointImageStream> Program::stream_checkpoints(std::span<const CheckpointHandle> points,
                                                                   const std::optional<PreparedSessionKey>& session,
                                                                   std::string_view binding) const {
    return impl_->stream_checkpoints(points, session, binding);
}

std::size_t Program::checkpoint_image_host_bytes(std::span<const std::uint8_t> image, std::string_view binding) const {
    return impl_->checkpoint_image_host_bytes(image, binding);
}

std::optional<ImportedCheckpoints> Program::import_checkpoints(std::span<const std::uint8_t> image, std::string_view binding) {
    return impl_->import_checkpoints(image, binding);
}

} // namespace ninfer::models::qwen4_exp
