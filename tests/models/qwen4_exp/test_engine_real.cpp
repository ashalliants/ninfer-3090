// Qwen3.8-Flash-Next through the public Engine on the real artifact (milestone M1). Skips (77)
// unless NINFER_TEST_QWEN4EXP_ARTIFACT names a Qwen4Exp artifact (its n-gram volume beside it).
//
// Default mode (the M1 gates):
//   1. Placement invariance end to end: greedy ids of one request are identical with the expert
//      cache cold (first request of a fresh Engine), warm (the same request again), warm-started
//      from the saved state of the first Engine (a second Engine), and small (a 1 GiB cache that
//      must evict every round, in a third Engine whose KV pool starts at 64 tokens and grows from the
//      expert frames, and which decodes without the CUDA graph, so graph replay = eager as well).
//   2. The RAM ledger refuses cleanly: an Engine asked to keep more RAM free than the machine has
//      fails before anything is pinned, with a message that says how much is missing.
//   3. The elastic KV pool's grow/shrink cycle on a full expert cache (kv_cycle below): three
//      short/long alternations stay within the OS video-memory budget at every sample, and greedy
//      ids repeat. --kv-cycle runs only this check.
//
//   4. --lazy-kv [--mtp K] runs only lazy_kv_growth (issue #765): an uncapped request on a lone lane
//      grows its KV part-way through decode and matches the same request capped, token for token.
//
//   ninfer_qwen4_exp_engine_real_test [TOKENS] [--generate N] [--max-context N] [--kv-cycle] [--lazy-kv [--mtp K]]
//
// Bench mode: one Engine, then each job in order (a prompt and greedy output tokens with model
// stops disabled, so every request runs to N). Reports prefill and decode tok/s per job; the
// Program logs each request's expert-cache hit rate.
//
//   ninfer_qwen4_exp_engine_real_test --bench [--max-context N] [--generate N] [--no-graph]
//       [--expert-cache-mib N] [--no-expert-state] [--split N] [--print-ids] [--vision] [--prefill-chunk N]
//       [--mtp K [--mtp-fixed | --mtp-joint-acceptance] [--width-cost X]] TOKENS...
//
// --vision loads the artifact's vision tower (an Engine started with --vision; the jobs stay text).
//
// Flash-Next options, in their ninfer-serve spelling, so one build can be timed with an option off
// and on (tools/bench/basalt_gpu_verify.py runs these A/Bs): --shared-expert-stream,
// --mtp-constrained, --ngram-prefetch, --gdn-head-map, --moe-precast-input, --moe-gate-up-registers,
// --moe-fused-route, --cpu-verify-misses, --gdn-async-commit, --hc-int8, --hc-fused-read,
// --ngram-flag-wait, --partial-ram-residency, --ggml-decode-mma, and the valued --hot-embedding-rows N,
// --cpu-verify-workers N, --prefill-cpu-share F (two decimals at most), --ngram-keepalive-ms N,
// --expert-state FILE and --default-expert-state FILE. The Engine refuses a combination it cannot run,
// as ninfer-serve does.
//
// --mtp K decodes with MTP speculation (the artifact must hold the drafter), verifying up to K
// drafts per round (--mtp-fixed: always K; --mtp-joint-acceptance: Basalt's joint-acceptance window
// over K drafts; the two are refused together); each job also prints its acceptance.
//
// N-gram copy exactness mode (ngram_exact below): "return this file" from the prompt and from a numbered tool
// result, with MTP 2 and --ngram-draft-tokens 15, gives plain greedy ids, with copies accepted, at most the
// build's window a round (7; 15 on sm_70). NINFER_TEST_QWEN4EXP_LANES=N runs it on an N-lane Engine.
//
//   ninfer_qwen4_exp_engine_real_test --ngram-exact [--max-context N] [--generate N]
//
// Token log-probabilities mode (logprobs_check below): greedy logprobs / top_logprobs on every decode route (plain,
// two plain lanes, MTP, MTP with n-gram copies, MTP batched over two lanes, DFlash2 with --dflash2 DIR).
//
//   ninfer_qwen4_exp_engine_real_test --logprobs [--dflash2 DIR] [--max-context N] [--generate N]
//
// MTP exactness mode: greedy output with MTP speculation must equal plain greedy output. One plain
// Engine decodes every job, then one MTP Engine per depth K; the ids must be identical.
//
//   ninfer_qwen4_exp_engine_real_test --mtp-exact K[,K...] [--max-context N] [--generate N]
//       [--mtp-fixed | --mtp-joint-acceptance] TOKENS...
//   --mtp-joint-acceptance: the MTP Engines choose their windows by the joint-acceptance rule.
//
// Hot embedding rows (hot_embedding_matches_plain below, --hot-embedding-rows): greedy ids with only
// the embedding's first N rows in VRAM (the rest read from the pinned block) equal those of an Engine
// with the whole table in VRAM. --mtp K runs both Engines with MTP, so the drafter's embedding takes
// the split route too. Without TOKENS the chat fixture's first 300 tokens are the prompt.
//
//   ninfer_qwen4_exp_engine_real_test --hot-embedding-exact N [--mtp K] [--max-context N] [--generate N]
//       [TOKENS...]
//
// Partial RAM residency (partial_ram_residency_matches_full below, --partial-ram-residency): greedy
// ids with only the experts the VRAM cache does not hold in RAM equal those with every bank pinned,
// and at least one VRAM-only expert was written back. --expert-cache-mib N (both Engines) makes the
// evictions common; --mtp K compares the MTP statistics too.
//
//   ninfer_qwen4_exp_engine_real_test --partial-ram-exact [--expert-cache-mib N] [--mtp K
//       [--cpu-verify-misses]] [--max-context N] [--generate N] [TOKENS...]
//
// GDN head map (gdn_head_map_matches_copies below, --gdn-head-map): greedy ids with the GDN reading
// its key heads through the tiled head map equal those of an Engine with the q/k copies. --mtp K runs
// both Engines with MTP, so the verification's replay records (16 key heads) and their fold run too.
// Without TOKENS the chat fixture's first 300 tokens are the prompt (a chunked-route prefill).
//
//   ninfer_qwen4_exp_engine_real_test --gdn-head-map-exact [--mtp K] [--max-context N] [--generate N]
//       [TOKENS...]
//
// MoE precast input (moe_precast_matches_plain below, --moe-precast-input): greedy ids with every
// routed-expert call casting its input to A8 once equal those of an Engine casting it per block.
// --mtp K runs both Engines with MTP, so the drafter's and the verification's calls take it too.
// Without TOKENS the chat fixture's first 300 tokens are the prompt (a prefill wider than 8 columns).
//
//   ninfer_qwen4_exp_engine_real_test --moe-precast-exact [--mtp K] [--max-context N] [--generate N]
//       [TOKENS...]
//
// MoE register gate/up (moe_gate_up_registers_matches_plain below, --moe-gate-up-registers with the
// --moe-precast-input it needs): greedy ids equal those of an Engine with the default gate/up kernel
// and per-block casts. The same arguments as --moe-precast-exact.
//
//   ninfer_qwen4_exp_engine_real_test --moe-gate-up-registers-exact [--mtp K] [--max-context N]
//       [--generate N] [TOKENS...]
//
// MoE one-launch route and dispatch (moe_fused_route_matches_plain below, --moe-fused-route): greedy
// ids equal those of an Engine that routes and dispatches with two launches. The same arguments as
// --moe-precast-exact.
//
//   ninfer_qwen4_exp_engine_real_test --moe-fused-route-exact [--mtp K] [--max-context N]
//       [--generate N] [TOKENS...]
//
// CPU verification misses (cpu_verify_misses_matches_plain below, --cpu-verify-misses): greedy ids,
// MTP rounds, drafts and acceptances equal those of the GPU-only verification. The same arguments as
// --moe-precast-exact; --mtp K is what exercises the option, and the CPU must serve an expert.
//
//   ninfer_qwen4_exp_engine_real_test --cpu-verify-misses-exact --mtp K [--expert-cache-mib N]
//       [--max-context N] [--generate N] [TOKENS...]
//
// Prefill CPU share (prefill_cpu_share_matches_plain below, --prefill-cpu-share 0.6): greedy ids
// (and with --mtp K the MTP rounds, drafts and acceptances) equal those of a GPU-only prefill, and the
// CPU must serve an expert. The same arguments as --moe-precast-exact, plus --prompt-lengths A,B,...
// (prompts cut from the fixtures, up to 4,096 tokens): a prompt under 512 tokens is one static call,
// one of 512 or more one streamed call, which must leave predicted-cold experts out of the stream.
//
//   ninfer_qwen4_exp_engine_real_test --prefill-cpu-share-exact [--mtp K] [--expert-cache-mib N]
//       [--prompt-lengths A,B,...] [--max-context N] [--generate N] [TOKENS...]
//
// GDN commit on a side stream (gdn_async_commit_matches_serial below, --gdn-async-commit): greedy
// ids, MTP rounds, drafts and acceptances equal those of the commit folded on the device stream, and
// at least one fold ran on the side stream. The same arguments as --moe-precast-exact; --mtp K is
// what exercises the option.
//
//   ninfer_qwen4_exp_engine_real_test --gdn-async-commit-exact --mtp K [--max-context N]
//       [--generate N] [TOKENS...]
//
// In-graph n-gram flag wait (ngram_flag_wait_matches_split below, --ngram-flag-wait): greedy ids
// (and with --mtp K the MTP rounds, drafts and acceptances) equal those of the two-part rounds, and at
// least one plain round (with --mtp K: one verification) ran as one graph waiting for its rows. The
// same arguments as --moe-precast-exact; without --mtp every decode round is a plain one.
//
//   ninfer_qwen4_exp_engine_real_test --ngram-flag-wait-exact [--mtp K] [--max-context N]
//       [--generate N] [TOKENS...]
//
// MTP for constrained requests (mtp_constrained_matches_plain below): a greedy JSON-schema request
// with --mtp-constrained (K drafts, default 3) gives the ids of plain constrained decoding.
//
//   ninfer_qwen4_exp_engine_real_test --mtp-constrained [K] [--max-context N] [--generate N]
//
// --split N streams each request with live timings and also reports decode tok/s over generated
// tokens 2..N and N+1..end (decode right after a prefill, while the expert cache refills).
// --print-ids prints each job's generated ids (a needle check decodes them).
//
// Context cache mode (cache_check below): a conversation through an Engine with the context cache,
// every request's greedy ids against the same prompt run cold, and the prompt tokens reused.
//
//   ninfer_qwen4_exp_engine_real_test --cache [--mtp K] [--host-mib N] [--nvme-mib N] [--generate N]
//       [--max-context N] [--evict] [--store DIR]
//   --evict: four distinct prompts twice round through a small Host tier. --nvme-mib N: the NVMe tier
//   (--host-mib 0 with it: every checkpoint on disk). --store DIR: restart survival through the
//   context store (restart_check below).
//
// Resident resume mode (resident_matches_restore below, --no-resident-resume): an agent-style
// conversation, each turn the previous prompt plus its output plus new tokens, on an Engine with
// resident resume (the default) and on one restoring every turn from the Host tier. Every turn's
// greedy ids and reused tokens must be identical; the first Engine must resume turns 2 and 3 in place
// and restore turn 4 (an unrelated prompt ran on the lane between 3 and 4), the second none.
//
//   ninfer_qwen4_exp_engine_real_test --resident [--mtp K] [--host-mib N] [--generate N] [--max-context N]
//
// Endpoint room mode (endpoint_room_check below): a 40-turn chat through the frontend (preserve
// thinking, a private anchor at the prompt's end, as the router sends), each turn the previous
// messages plus the reply and a new user message, on a small Host tier. No turn may skip its
// endpoint, and the tier must have filled (some endpoint displaced its conversation's superseded
// points), else the check proved nothing.
//
//   ninfer_qwen4_exp_engine_real_test --endpoint-room [--turns N] [--host-mib N] [--generate N] [--mtp K]
//
// TOKENS is @FILE (ids separated by commas or whitespace) or a comma-separated id list.

#include "core/side_stream_delay.h"
#include "test_kv_cache.h"
#include "core/vram_budget.h"
#include "models/qwen4_exp/execution/expert_stream.h"
#include "models/qwen4_exp/program/expert_residency.h"
#include "models/qwen4_exp/program/program.h"
#include "ninfer/engine.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif
#include <thread>

#ifndef NINFER_SOURCE_DIR
#    define NINFER_SOURCE_DIR "."
#endif

using namespace ninfer;

namespace {

std::vector<TokenId> parse_tokens(const std::string& argument) {
    std::string text = argument;
    if (!text.empty() && text.front() == '@') {
        std::ifstream file(text.substr(1));
        if (!file) { throw std::invalid_argument("cannot read " + text.substr(1)); }
        text.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    }
    for (char& ch : text) {
        if (ch == ',' || ch == '\n' || ch == '\r' || ch == '\t') { ch = ' '; }
    }
    std::vector<TokenId> out;
    std::stringstream stream(text);
    TokenId id = 0;
    while (stream >> id) { out.push_back(id); }
    return out;
}

double available_ram_gib() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) { return static_cast<double>(status.ullAvailPhys) / (1ULL << 30); }
#endif
    return 0.0;
}

// Between Engines: says how much host RAM came back after one was destroyed, waiting up to a minute
// for it to return near `before`.
void wait_for_ram(double before) {
    const auto start = std::chrono::steady_clock::now();
    double now       = available_ram_gib();
    while (now < before - 1.0 && std::chrono::steady_clock::now() - start < std::chrono::seconds(60)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        now = available_ram_gib();
    }
    std::printf("available RAM %.1f GiB (%.1f before the Engine) after %.1f s\n", now, before,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

EngineOptions base_options(const std::string& artifact, std::uint32_t max_context) {
    EngineOptions options;
    options.artifact_path         = artifact;
    options.max_context           = max_context;
    options.kv_capacity           = KvCapacityPolicy::explicit_capacity(max_context);
    options.max_concurrency       = 1;
    options.prefill_chunk         = 1024;
    options.kv_cache              = ninfer::test::qwen4_kv_storage();
    options.context_cache.enabled = false;
    options.pending_timeout_ms    = 3'600'000;
    // Some hosts (confirmed: a Vast.ai container, 2026-11-10) cap RLIMIT_MEMLOCK far below any
    // Flash-Next load with no way to raise it. Harmless where the real limit is high enough:
    // cudaHostAlloc is the real test either way.
    options.flash_next.allow_unlocked_host_memory = true;
    // NINFER_TEST_QWEN4EXP_PARTIAL_RAM=1: --partial-ram-residency for every Engine of the test. A host whose free
    // RAM is below the expert bank's pinned size (a 64 GiB machine beside another model server: 1.2 GiB short on
    // 2026-12-11) cannot start the Engine otherwise, and the checks compare runs of the same placement.
    if (const char* partial = std::getenv("NINFER_TEST_QWEN4EXP_PARTIAL_RAM"); partial != nullptr && partial[0] == '1') {
        options.flash_next.partial_ram_residency = true;
    }
    // NINFER_TEST_QWEN4EXP_LANES=N: every Engine of the test serves N lanes (its requests still run one at a time):
    // the single-sequence rounds of a multi-lane Engine, with --ngram-exact their copy rounds.
    if (const char* lanes = std::getenv("NINFER_TEST_QWEN4EXP_LANES"); lanes != nullptr && lanes[0] != '\0') {
        options.max_concurrency = static_cast<std::uint32_t>(std::max(1, std::atoi(lanes)));
    }
    return options;
}

struct Run {
    std::vector<TokenId> ids;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::uint32_t reused = 0; // prompt tokens the context cache supplied
    double wall = 0;
    // With a split: the time from the first generated token to token `split` and to the last one.
    std::uint32_t split = 0;
    double to_split = 0, to_last = 0;
};

// Records the Engine's live timing observations (one per committed token) of a streamed request.
class SplitSink final : public OutputSink {
public:
    explicit SplitSink(std::uint32_t split) : split_(split) {}
    void start(GenerationStart) override {}
    void progress(PromptProgress) override {}
    void publish(OutputDelta) override {}
    void timing(GenerationTimingObservation t) override {
        const double s = static_cast<double>(t.generation_elapsed_ns) * 1e-9;
        if (t.generated_tokens <= split_) { to_split = s; }
        to_last = s;
    }
    double to_split = 0, to_last = 0;

private:
    std::uint32_t split_;
};

Run generate(Engine& engine, const std::vector<TokenId>& prompt, std::uint32_t tokens, std::uint32_t split = 0) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.allow_prefix_reuse      = false;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = true;
    const auto start = std::chrono::steady_clock::now();
    GenerationResult result;
    SplitSink sink(split);
    if (split == 0) {
        result = engine.generate(engine.prepare_tokens(prompt, false), request);
    } else {
        auto handle = engine.submit(engine.prepare_tokens(prompt, false), request, OutputConsumerMode::Streaming,
                                    GenerationObservationOptions{.live_timings = true});
        result      = handle.wait(&sink);
    }
    Run out;
    out.split    = split;
    out.to_split = sink.to_split;
    out.to_last  = sink.to_last;
    out.ids         = std::move(result.generated_token_ids);
    out.timings     = result.timings;
    out.speculative = result.speculative;
    out.reused      = result.reused_prompt_tokens;
    out.wall    = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}

// Cancels its request once `after` tokens have been committed (0: never).
class CancelSink final : public OutputSink {
public:
    explicit CancelSink(std::uint32_t after) : after_(after) {}
    void start(GenerationStart) override {}
    void progress(PromptProgress) override {}
    void publish(OutputDelta) override {}
    void timing(GenerationTimingObservation t) override {
        if (after_ != 0 && t.generated_tokens >= after_) { cancel_ = true; }
    }
    [[nodiscard]] bool cancelled() const { return cancel_.load(); }

private:
    std::uint32_t after_;
    std::atomic<bool> cancel_{false};
};

// A greedy request that may reuse the context cache, optionally cancelled after `cancel_after`
// committed tokens.
Run generate_cached(Engine& engine, const std::vector<TokenId>& prompt, std::uint32_t tokens,
                    std::uint32_t cancel_after = 0) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.allow_prefix_reuse      = true;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = true;
    const auto start = std::chrono::steady_clock::now();
    CancelSink sink(cancel_after);
    // A reusable prompt identity: the context cache keys it.
    auto handle  = engine.submit(engine.prepare_tokens(prompt, true), request, OutputConsumerMode::Streaming,
                                 GenerationObservationOptions{.live_timings = true});
    auto result  = handle.wait(&sink, CancellationView([&sink] { return sink.cancelled(); }));
    Run out;
    out.ids         = std::move(result.generated_token_ids);
    out.timings     = result.timings;
    out.speculative = result.speculative;
    out.reused      = result.reused_prompt_tokens;
    out.wall        = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}

void print_speculation(const char* label, const SpeculativeStats& s) {
    if (!s.enabled) { return; }
    std::string per;
    for (std::size_t j = 0; j < s.accepted_per_position.size(); ++j) {
        char item[48];
        std::snprintf(item, sizeof(item), "%s%.3f", j ? " " : "",
                      s.rounds ? static_cast<double>(s.accepted_per_position[j]) / static_cast<double>(s.rounds) : 0.0);
        per += item;
    }
    std::printf("%s: mtp rounds %llu, plain %llu, drafted %llu, accepted %llu (%.1f%%), %.3f tokens per round; "
                "accepted at position 1.. [%s]\n",
                label, static_cast<unsigned long long>(s.rounds), static_cast<unsigned long long>(s.fallback_steps),
                static_cast<unsigned long long>(s.drafted_tokens), static_cast<unsigned long long>(s.accepted_tokens),
                s.drafted_tokens ? 100.0 * static_cast<double>(s.accepted_tokens) / static_cast<double>(s.drafted_tokens) : 0.0,
                s.rounds ? 1.0 + static_cast<double>(s.accepted_tokens) / static_cast<double>(s.rounds) : 0.0, per.c_str());
}

void print_run(const char* label, const Run& run, std::size_t prompt) {
    const double decode = run.ids.size() > 1 && run.timings.decode_seconds > 0
                              ? static_cast<double>(run.ids.size() - 1) / run.timings.decode_seconds
                              : 0.0;
    // Wall-clock decode: N - 1 tokens over the request's wall time after its prefill, which counts
    // every host step between rounds (commit, the expert cache's update, n-gram reads).
    const double after_prefill = run.wall - run.timings.prefill_seconds;
    const double wall_decode   = run.ids.size() > 1 && after_prefill > 0
                                     ? static_cast<double>(run.ids.size() - 1) / after_prefill
                                     : 0.0;
    // FNV-1a over the generated ids: equal hashes across runs of one prompt mean equal outputs.
    std::uint64_t hash = 1469598103934665603ULL;
    for (const TokenId id : run.ids) {
        hash ^= static_cast<std::uint32_t>(id);
        hash *= 1099511628211ULL;
    }
    std::printf("%s: %zu prompt tokens, %zu generated; prefill %.2f s (%.1f tok/s), decode %.2f s (%.2f tok/s), "
                "after prefill %.2f s (%.2f tok/s), wall %.2f s, ids %016llx\n",
                label, prompt, run.ids.size(), run.timings.prefill_seconds,
                run.timings.prefill_seconds > 0 ? static_cast<double>(prompt) / run.timings.prefill_seconds : 0.0,
                run.timings.decode_seconds, decode, after_prefill, wall_decode, run.wall,
                static_cast<unsigned long long>(hash));
    if (run.split > 1 && run.ids.size() > run.split && run.to_split > 0 && run.to_last > run.to_split) {
        std::printf("%s: split at %u: tokens 2-%u %.2f tok/s, tokens %u-%zu %.2f tok/s\n", label, run.split,
                    run.split, static_cast<double>(run.split - 1) / run.to_split, run.split + 1, run.ids.size(),
                    static_cast<double>(run.ids.size() - run.split) / (run.to_last - run.to_split));
    }
    std::fflush(stdout);
}

bool same(const char* label, const std::vector<TokenId>& reference, const std::vector<TokenId>& ids);

// Reads this process's video memory (free memory and, under WDDM, its OS budget and usage) every
// millisecond on its own thread, as the Program's VRAM monitor does, and records the largest usage
// over the budget.
class VramSampler {
public:
    VramSampler() : source_(open_vram_budget_source(0)), thread_([this] { run(); }) {}
    ~VramSampler() {
        stop_ = true;
        thread_.join();
    }
    VramSampler(const VramSampler&)            = delete;
    VramSampler& operator=(const VramSampler&) = delete;
    // Bytes of usage over the budget at the worst sample so far (0: never over), and the samples.
    [[nodiscard]] std::uint64_t worst_over() const { return worst_.load(); }
    [[nodiscard]] std::uint64_t samples() const { return samples_.load(); }
    [[nodiscard]] bool has_budget() const { return has_budget_.load(); }
    // This process's device memory now (the OS budget's usage; free memory's complement without one).
    [[nodiscard]] static std::uint64_t usage() {
        const VramSnapshot s = open_vram_budget_source(0)->query(); // its own source: not shared with the thread
        return s.has_budget ? s.local_usage : s.device_total - s.device_free;
    }

private:
    void run() {
        if (cudaSetDevice(0) != cudaSuccess) { return; }
        while (!stop_.load()) {
            VramSnapshot s;
            try {
                s = source_->query();
            } catch (...) {
                // Like the production monitor: a failed read is no sample, and sampling stops.
                has_budget_ = false;
                return;
            }
            has_budget_ = s.has_budget;
            if (s.has_budget && s.local_usage > s.local_budget) {
                const std::uint64_t over = s.local_usage - s.local_budget;
                if (over > worst_.load()) { worst_ = over; }
            }
            ++samples_;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    std::unique_ptr<VramBudgetSource> source_;
    std::atomic<bool> stop_{false}, has_budget_{false};
    std::atomic<std::uint64_t> worst_{0}, samples_{0};
    std::thread thread_;
};

// The elastic KV pool's grow/shrink cycle on a full expert cache (the production sizing: VRAM filled
// to the headroom): a short and a long prompt alternate, so the pool grows from its 1,024-token base
// by ~0.5 GiB, more than the free memory, and shrinks back at the next admission, three times. The
// growth must take its memory from the frames before it maps it: the process stays within its OS
// budget at every sample (the VRAM sampler reads free memory throughout, as the monitor does, which
// is what turned the earlier overcommit into cuMemSetAccess CUDA_ERROR_NOT_READY), no request fails,
// greedy ids repeat exactly, and every frame a growth took comes back after the shrink.
bool kv_cycle(const std::string& artifact, const std::vector<TokenId>& prompt, const std::vector<TokenId>& long_part) {
    std::vector<TokenId> long_prompt;
    while (long_prompt.size() < 40'000) { long_prompt.insert(long_prompt.end(), long_part.begin(), long_part.end()); }
    long_prompt.resize(40'000);
    EngineOptions options                = base_options(artifact, 65'536);
    options.flash_next.save_expert_state = false;
    options.flash_next.kv_base_tokens    = 1024;
    Engine engine(options);
    VramSampler sampler;
    bool ok = true;
    std::vector<TokenId> short_ids, long_ids;
    std::uint64_t first_usage = 0, last_usage = 0;
    for (int cycle = 0; cycle < 3; ++cycle) {
        const Run small = generate(engine, prompt, 8);
        print_run("kv cycle, short prompt", small, prompt.size());
        // The pool has shrunk back and the frames have taken their memory again.
        (cycle == 0 ? first_usage : last_usage) = sampler.usage();
        const Run large = generate(engine, long_prompt, 8);
        print_run("kv cycle, long prompt (KV grown from the frames)", large, long_prompt.size());
        if (cycle == 0) {
            short_ids = small.ids;
            long_ids  = large.ids;
            ok        = ok && short_ids.size() == 8 && long_ids.size() == 8;
        } else {
            ok = same("kv cycle, short prompt again", short_ids, small.ids) && ok;
            ok = same("kv cycle, long prompt again", long_ids, large.ids) && ok;
        }
    }
    const std::uint64_t over = sampler.worst_over();
    // No sample at all means the sampler failed: fail. Without an OS budget (not WDDM) the over-budget
    // check cannot run: say so explicitly rather than reporting it as verified.
    const bool sampled = sampler.samples() > 0;
    if (!sampled) { std::printf("FAIL: kv cycle: the VRAM sampler produced no samples\n"); }
    if (sampled && !sampler.has_budget()) {
        std::printf("SKIP: kv cycle: no OS budget telemetry on this platform; the over-budget check did not run\n");
    }
    std::printf("%s: kv cycle: %llu VRAM samples, OS budget %s, worst usage over the budget %llu MiB\n",
                over == 0 ? "ok" : "FAIL", static_cast<unsigned long long>(sampler.samples()),
                sampler.has_budget() ? "read" : "unavailable", static_cast<unsigned long long>(over >> 20));
    // Every frame a growth took comes back: the device holds as much after the third shrink as after
    // the first (a leak loses a 64 MiB frame chunk per cycle).
    const bool kept = last_usage + (32ULL << 20) >= first_usage;
    std::printf("%s: kv cycle: device usage after the short prompt %llu MiB (first cycle), %llu MiB (third)\n",
                kept ? "ok" : "FAIL", static_cast<unsigned long long>(first_usage >> 20),
                static_cast<unsigned long long>(last_usage >> 20));
    return ok && sampled && over == 0 && kept;
}

bool same(const char* label, const std::vector<TokenId>& reference, const std::vector<TokenId>& ids);

// A lone lane's lazily grown KV (issue #765): a request that leaves its output uncapped takes its
// prompt and one 4,096-token unit at admission, not the whole --max-context, and grows a unit at a
// time as it decodes. A 4,000-token prompt on a 1,024-token base is admitted with 8,192 positions,
// so 4,400 greedy tokens (MTP on) cross a growth part-way through decode. The uncapped request
// (output limit = the whole context, cancelled after 4,400 tokens) must match the capped one token
// for token, and a short request after both repeats its ids (the pool shrank back consistently).
// The Program logs each growth ("KV pool grew to ...").
bool lazy_kv_growth(const std::string& artifact, const std::vector<TokenId>& prompt,
                    const std::vector<TokenId>& long_part, std::uint32_t mtp) {
    constexpr std::uint32_t kContext = 65'536, kTokens = 4'400;
    std::vector<TokenId> long_prompt;
    while (long_prompt.size() < 4'000) { long_prompt.insert(long_prompt.end(), long_part.begin(), long_part.end()); }
    long_prompt.resize(4'000);
    EngineOptions options                = base_options(artifact, kContext);
    options.flash_next.save_expert_state = false;
    options.flash_next.kv_base_tokens    = 1024;
    if (mtp > 0) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = mtp;
    }
    Engine engine(options);
    const Run small = generate(engine, prompt, 8);
    print_run("lazy kv, short prompt", small, prompt.size());
    const Run capped = generate(engine, long_prompt, kTokens);
    print_run("lazy kv, capped (grows past 8,192 positions)", capped, long_prompt.size());
    // Uncapped: the output limit is the rest of the context; cancelled once kTokens are committed.
    RequestOptions request;
    request.execution.requested_output_tokens = kContext;
    request.execution.allow_prefix_reuse      = false;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = true;
    CancelSink sink(kTokens);
    auto handle = engine.submit(engine.prepare_tokens(long_prompt, false), request, OutputConsumerMode::Streaming,
                                GenerationObservationOptions{.live_timings = true});
    auto result = handle.wait(&sink, CancellationView([&sink] { return sink.cancelled(); }));
    std::printf("lazy kv, uncapped: %zu tokens before the cancel\n", result.generated_token_ids.size());
    bool ok = capped.ids.size() == kTokens && result.generated_token_ids.size() >= kTokens;
    if (!ok) { std::printf("FAIL: lazy kv: %zu capped / %zu uncapped tokens\n", capped.ids.size(), result.generated_token_ids.size()); }
    result.generated_token_ids.resize(std::min<std::size_t>(result.generated_token_ids.size(), kTokens));
    ok = same("lazy kv, uncapped against capped", capped.ids, result.generated_token_ids) && ok;
    const Run again = generate(engine, prompt, 8);
    ok = same("lazy kv, short prompt after the growths", small.ids, again.ids) && ok;
    return ok;
}

bool same(const char* label, const std::vector<TokenId>& reference, const std::vector<TokenId>& ids) {
    if (ids == reference) {
        std::printf("%s: %zu ids identical\n", label, ids.size());
        return true;
    }
    std::size_t first = 0;
    while (first < ids.size() && first < reference.size() && ids[first] == reference[first]) { ++first; }
    std::printf("FAIL: %s differs from the cold run at generated token %zu\n", label, first);
    return false;
}

// The bench's on/off Flash-Next options (see the file comment), set on the Engine's options as
// ninfer-serve sets them.
struct BenchFlag {
    const char* name;
    void (*set)(EngineOptions&);
};
constexpr BenchFlag kBenchFlags[] = {
    {"--shared-expert-stream", [](EngineOptions& o) { o.flash_next.shared_expert_stream = true; }},
    {"--mtp-constrained", [](EngineOptions& o) { o.flash_next.mtp_constrained = true; }},
    {"--ngram-prefetch", [](EngineOptions& o) { o.flash_next.ngram_prefetch = true; }},
    {"--gdn-head-map", [](EngineOptions& o) { o.flash_next.gdn_head_map = true; }},
    {"--moe-precast-input", [](EngineOptions& o) { o.flash_next.moe_precast_input = true; }},
    {"--moe-gate-up-registers", [](EngineOptions& o) { o.flash_next.moe_gate_up_registers = true; }},
    {"--moe-fused-route", [](EngineOptions& o) { o.flash_next.moe_fused_route = true; }},
    {"--cpu-verify-misses", [](EngineOptions& o) { o.flash_next.cpu_verify_misses = true; }},
    {"--gdn-async-commit", [](EngineOptions& o) { o.flash_next.gdn_async_commit = true; }},
    {"--hc-int8", [](EngineOptions& o) { o.flash_next.hc_int8 = true; }},
    {"--hc-fused-read", [](EngineOptions& o) { o.flash_next.hc_fused_read = true; }},
    {"--ngram-flag-wait", [](EngineOptions& o) { o.flash_next.ngram_flag_wait = true; }},
    {"--partial-ram-residency", [](EngineOptions& o) { o.flash_next.partial_ram_residency = true; }},
    {"--ggml-decode-mma", [](EngineOptions& o) { o.flash_next.ggml_decode_mma = true; }},
};

// --prefill-cpu-share F: F in [0, 1] with at most two decimals, as the serve flag takes it.
FlashNextOptions::Fraction parse_bench_share(const std::string& text) {
    const std::size_t point = text.find('.');
    const std::string whole = text.substr(0, point);
    const std::string part  = point == std::string::npos ? std::string() : text.substr(point + 1);
    const auto digits = [](const std::string& d) { return d.find_first_not_of("0123456789") == std::string::npos; };
    if ((whole.empty() && part.empty()) || whole.size() > 1 || part.size() > 2 || !digits(whole) || !digits(part)) {
        throw std::invalid_argument("--prefill-cpu-share takes a value in [0, 1] with at most two decimals: " + text);
    }
    const auto hundredths = static_cast<std::uint32_t>(std::stoul((whole.empty() ? "0" : whole) + (part + "00").substr(0, 2)));
    if (hundredths > 100) { throw std::invalid_argument("--prefill-cpu-share must be at most 1: " + text); }
    const std::uint32_t common = std::gcd(hundredths, 100U);
    return {hundredths / common, 100 / common};
}

int bench(const std::string& artifact, const std::vector<std::string>& args) {
    std::uint32_t max_context = 33'792, tokens = 512, split = 0, mtp = 0, prefill_chunk = 1024;
    bool graph = true, state = true, print_ids = false, mtp_fixed = false, vision = false, joint = false;
    double width_cost = -1.0;
    std::optional<std::uint64_t> cache;
    std::vector<std::string> jobs;
    std::vector<void (*)(EngineOptions&)> flags; // kBenchFlags given, applied after the defaults below
    std::optional<std::uint32_t> hot_rows, workers, keepalive_ms;
    std::optional<FlashNextOptions::Fraction> share;
    std::optional<std::filesystem::path> state_path, default_state_path;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto value     = [&] {
            if (i + 1 >= args.size()) { throw std::invalid_argument(a + " needs a value"); }
            return std::stoull(args[++i]);
        };
        const auto text = [&] {
            if (i + 1 >= args.size()) { throw std::invalid_argument(a + " needs a value"); }
            return args[++i];
        };
        const auto flag = std::find_if(std::begin(kBenchFlags), std::end(kBenchFlags),
                                       [&](const BenchFlag& f) { return a == f.name; });
        if (flag != std::end(kBenchFlags)) {
            flags.push_back(flag->set);
        } else if (a == "--hot-embedding-rows") {
            hot_rows = static_cast<std::uint32_t>(value());
        } else if (a == "--cpu-verify-workers") {
            workers = static_cast<std::uint32_t>(value());
        } else if (a == "--prefill-cpu-share") {
            share = parse_bench_share(text());
        } else if (a == "--ngram-keepalive-ms") {
            keepalive_ms = static_cast<std::uint32_t>(value());
        } else if (a == "--expert-state") {
            state_path = text();
        } else if (a == "--default-expert-state") {
            default_state_path = text();
        } else if (a == "--max-context") {
            max_context = static_cast<std::uint32_t>(value());
        } else if (a == "--generate") {
            tokens = static_cast<std::uint32_t>(value());
        } else if (a == "--expert-cache-mib") {
            cache = value() << 20U;
        } else if (a == "--split") {
            split = static_cast<std::uint32_t>(value());
        } else if (a == "--no-graph") {
            graph = false;
        } else if (a == "--no-expert-state") {
            state = false;
        } else if (a == "--print-ids") {
            print_ids = true;
        } else if (a == "--mtp") {
            mtp = static_cast<std::uint32_t>(value());
        } else if (a == "--mtp-fixed") {
            mtp_fixed = true;
        } else if (a == "--mtp-joint-acceptance") {
            joint = true;
        } else if (a == "--vision") {
            vision = true;
        } else if (a == "--width-cost" && i + 1 < args.size()) {
            width_cost = std::stod(args[++i]);
        } else if (a == "--prefill-chunk") {
            prefill_chunk = static_cast<std::uint32_t>(value());
        } else {
            jobs.push_back(a);
        }
    }
    EngineOptions options                  = base_options(artifact, max_context);
    options.prefill_chunk                  = prefill_chunk;
    options.use_cuda_graph                 = graph;
    options.flash_next.expert_cache_bytes  = cache;
    options.flash_next.save_expert_state   = state;
    // Image input enabled (the artifact's vision tower loaded): text jobs run as a --vision server's.
    options.enable_vision = vision;
    if (mtp > 0) {
        options.speculative.backend         = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens    = mtp;
        options.flash_next.mtp_fixed_drafts = mtp_fixed;
        options.flash_next.mtp_joint_acceptance = joint;
        if (width_cost >= 0.0) { options.flash_next.mtp_width_cost = width_cost; }
    }
    for (const auto set : flags) { set(options); }
    if (hot_rows) { options.flash_next.hot_embedding_rows = *hot_rows; }
    if (workers) { options.flash_next.cpu_verify_workers = *workers; }
    if (share) { options.flash_next.prefill_cpu_share = *share; }
    if (keepalive_ms) { options.flash_next.ngram_keepalive_ms = *keepalive_ms; }
    if (state_path) { options.flash_next.expert_state_path = *state_path; }
    if (default_state_path) { options.flash_next.default_expert_state_path = *default_state_path; }
    const auto load = std::chrono::steady_clock::now();
    Engine engine(options);
    std::printf("engine loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - load).count());
    for (const std::string& job : jobs) {
        const auto prompt = parse_tokens(job);
        const Run run     = generate(engine, prompt, tokens, split);
        print_run(job.c_str(), run, prompt.size());
        print_speculation(job.c_str(), run.speculative);
        if (print_ids) {
            std::string ids;
            for (const TokenId id : run.ids) { ids += (ids.empty() ? "" : ",") + std::to_string(id); }
            std::printf("%s: ids: %s\n", job.c_str(), ids.c_str());
        }
    }
    return 0;
}

// Greedy MTP output equals plain greedy output: speculation is lossless. Plain first (one Engine),
// then one Engine per depth; every job's ids must be identical, and each MTP run must have
// verified drafts (so acceptance, rejection and the commit paths all ran).
int mtp_exact(const std::string& artifact, const std::vector<std::string>& args) {
    std::uint32_t max_context = 33'792, tokens = 256;
    bool fixed = false, joint = false;
    std::vector<std::uint32_t> depths;
    std::vector<std::string> jobs;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--max-context" && i + 1 < args.size()) {
            max_context = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a == "--generate" && i + 1 < args.size()) {
            tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a == "--mtp-fixed") {
            fixed = true;
        } else if (a == "--mtp-joint-acceptance") {
            joint = true;
        } else if (depths.empty() && a.find_first_not_of("0123456789,") == std::string::npos) {
            std::stringstream list(a);
            std::string item;
            while (std::getline(list, item, ',')) { depths.push_back(static_cast<std::uint32_t>(std::stoul(item))); }
        } else {
            jobs.push_back(a);
        }
    }
    if (depths.empty() || jobs.empty()) { throw std::invalid_argument("--mtp-exact needs depths and token files"); }
    std::vector<std::vector<TokenId>> plain;
    const double ram_before = available_ram_gib();
    {
        EngineOptions options                = base_options(artifact, max_context);
        options.flash_next.save_expert_state = false;
        Engine engine(options);
        for (const std::string& job : jobs) {
            const auto prompt = parse_tokens(job);
            const Run run     = generate(engine, prompt, tokens);
            print_run(("plain " + job).c_str(), run, prompt.size());
            plain.push_back(run.ids);
        }
    }
    bool ok = true;
    for (const std::uint32_t depth : depths) {
        wait_for_ram(ram_before);
        EngineOptions options                = base_options(artifact, max_context);
        options.flash_next.save_expert_state = false;
        options.speculative.backend          = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens     = depth;
        options.flash_next.mtp_fixed_drafts  = fixed;
        options.flash_next.mtp_joint_acceptance = joint;
        Engine engine(options);
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const auto prompt       = parse_tokens(jobs[j]);
            const Run run           = generate(engine, prompt, tokens);
            const std::string label = "mtp K=" + std::to_string(depth) + " " + jobs[j];
            print_run(label.c_str(), run, prompt.size());
            print_speculation(label.c_str(), run.speculative);
            ok = same(label.c_str(), plain[j], run.ids) && ok;
            if (run.speculative.rounds == 0 || run.speculative.accepted_tokens == run.speculative.drafted_tokens) {
                std::printf("FAIL: %s did not exercise both acceptance and rejection\n", label.c_str());
                ok = false;
            }
        }
    }
    std::printf(ok ? "qwen4_exp mtp exactness passed\n" : "FAIL: qwen4_exp mtp exactness\n");
    return ok ? 0 : 1;
}

// N-gram copy exactness (--ngram-exact, --ngram-draft-tokens beside MTP): "return this file exactly", with the file
// in the user message and, separately, only as a `cat -n` numbered tool result (so only the Frontend's de-numbered
// proposal source can match across lines). Each request's greedy ids with copies equal plain greedy ids; copies
// were accepted (in the tool-result case at least a third of the output, which the prompt-only index cannot reach);
// no copy round verified more than 7; the published copy window is 7; and copy rounds stay out of the draft
// model's per-position acceptance.
std::string ngram_source_file() {
    std::ostringstream out;
    out << "#include \"pump/controller.h\"\n\n#include <algorithm>\n#include <cstdint>\n\nnamespace plant::pump {\n\n";
    const char* names[] = {"inlet", "outlet", "bypass", "drain", "relief", "intake", "filter", "return"};
    for (int i = 0; i < 8; ++i) {
        out << "// Reads the " << names[i] << " sensor and clamps it to its rated range.\n"
            << "double read_" << names[i] << "_pressure(const Controller& controller) {\n"
            << "    const double raw = controller.sensor(" << i * 3 + 1 << ").sample();\n"
            << "    return std::clamp(raw * " << 0.25 * (i + 1) << ", " << 10 * i << ".0, " << 400 + 35 * i << ".0);\n"
            << "}\n\n";
    }
    out << "} // namespace plant::pump\n";
    return out.str();
}

std::string ngram_numbered(const std::string& text) {
    std::ostringstream out;
    std::istringstream in(text);
    std::string line;
    int number = 0;
    while (std::getline(in, line)) {
        const std::string label = std::to_string(++number);
        out << std::string(6 - label.size(), ' ') << label << '\t' << line << '\n';
    }
    return out.str();
}

int ngram_exact(const std::string& artifact, const std::vector<std::string>& args) {
    std::uint32_t max_context = 8192, tokens = 1024;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--max-context" && i + 1 < args.size()) {
            max_context = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (args[i] == "--generate" && i + 1 < args.size()) {
            tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else {
            throw std::invalid_argument("unknown option " + args[i] + " in --ngram-exact mode");
        }
    }
    const auto text = [](ChatRole role, std::string body) {
        ChatMessage m;
        m.role = role;
        m.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = std::move(body), .media = {}});
        return m;
    };
    const std::string ask = "Return the file exactly as it is: no commentary, no code fences and no line numbers.";
    std::vector<std::pair<std::string, PromptInput>> prompts(2);
    prompts[0].first = "inline file";
    prompts[0].second.messages.push_back(
        text(ChatRole::User, "Here is src/pump/pressure.cpp:\n\n" + ngram_source_file() + "\n" + ask));
    prompts[1].first = "numbered tool result";
    prompts[1].second.messages.push_back(text(ChatRole::User, "Read src/pump/pressure.cpp. " + ask));
    prompts[1].second.messages.push_back(text(ChatRole::Tool, ngram_numbered(ngram_source_file())));
    for (auto& p : prompts) { p.second.options.enable_thinking = false; }
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.allow_prefix_reuse      = false;
    request.execution.sampling.temperature    = 0.0F;
    const auto run = [&](bool copies) {
        EngineOptions options                = base_options(artifact, max_context);
        options.flash_next.save_expert_state = false;
        if (copies) {
            options.speculative.backend            = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens       = 2;
            options.speculative.ngram_draft_tokens = 15;
        }
        Engine engine(options);
        std::vector<GenerationResult> out;
        for (const auto& p : prompts) { out.push_back(engine.generate(engine.prepare(p.second), request)); }
        return out;
    };
    bool ok = true;
    // A direct EngineOptions caller gets the CLI's --ngram-min-match range (refused before the model loads).
    for (const std::uint32_t bad : {3U, 65U}) {
        EngineOptions options                  = base_options(artifact, max_context);
        options.speculative.backend            = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens       = 2;
        options.speculative.ngram_draft_tokens = 15;
        options.speculative.ngram_min_match    = bad;
        bool refused = false;
        try {
            Engine engine(options);
        } catch (const std::invalid_argument& e) {
            refused = std::string(e.what()).find("ngram-min-match") != std::string::npos;
        }
        if (!refused) { std::printf("FAIL: an Engine accepted --ngram-min-match %u\n", bad); }
        ok = refused && ok;
    }
    const double ram_before = available_ram_gib();
    const auto plain = run(false);
    wait_for_ram(ram_before);
    const auto copied = run(true);
    for (std::size_t j = 0; j < prompts.size(); ++j) {
        const std::string label = "ngram " + prompts[j].first;
        const SpeculativeStats& s = copied[j].speculative;
        print_speculation(label.c_str(), s);
        std::printf("%s: %zu tokens; %llu copy rounds, %llu of %llu copied tokens accepted; window %u\n", label.c_str(),
                    copied[j].generated_token_ids.size(), static_cast<unsigned long long>(s.ngram_rounds),
                    static_cast<unsigned long long>(s.ngram_accepted_tokens),
                    static_cast<unsigned long long>(s.ngram_drafted_tokens), s.ngram_draft_tokens);
        ok = same(label.c_str(), plain[j].generated_token_ids, copied[j].generated_token_ids) && ok;
        const auto check = [&](bool condition, const char* what) {
            if (!condition) { std::printf("FAIL: %s: %s\n", label.c_str(), what); }
            ok = condition && ok;
        };
        check(s.ngram_rounds > 0 && s.ngram_accepted_tokens > 0, "no copy was accepted");
        // The window is the build's cap: 7 (an 8-column pass), or 15 on sm_70 (program.cpp kMaxCopyDrafts);
        // NINFER_MAX_COPY_DRAFTS overrides it.
        std::uint32_t window_low = 7, window_high = 15;
        if (const char* cap = std::getenv("NINFER_MAX_COPY_DRAFTS"); cap != nullptr && cap[0] != '\0') {
            window_low = window_high = static_cast<std::uint32_t>(std::atoi(cap));
        }
        check(s.ngram_draft_tokens == window_low || s.ngram_draft_tokens == window_high,
              "the published copy window is not the build's cap (7, or 15 on sm_70)");
        check(s.ngram_drafted_tokens <= static_cast<std::uint64_t>(s.ngram_draft_tokens) * s.ngram_rounds,
              "a copy round verified more copied tokens than the published window");
        const std::uint64_t per_position =
            std::accumulate(s.accepted_per_position.begin(), s.accepted_per_position.end(), std::uint64_t{0});
        check(per_position == s.accepted_tokens - s.ngram_accepted_tokens,
              "copy rounds leaked into the draft model's per-position acceptance");
        if (j == 1) {
            check(3 * s.ngram_accepted_tokens >= copied[j].generated_token_ids.size(),
                  "under a third of the output was copied: the de-numbered tool source was not indexed");
        }
    }
    std::printf(ok ? "qwen4_exp n-gram copy exactness passed\n" : "FAIL: qwen4_exp n-gram copy exactness\n");
    return ok ? 0 : 1;
}

// hot_embedding_matches_plain (--hot-embedding-exact, FlashNextOptions::hot_embedding_rows): the
// whole route through the Program (the table bound in the pinned block, its device pointer, the hot
// rows' copy and the forward's two planes) gives the greedy ids of the table in VRAM. Each job must
// gather ids on both sides of the boundary (its prompt and its output together), so both planes ran.
int hot_embedding_matches_plain(const std::string& artifact, const std::vector<std::string>& args) {
    std::uint32_t max_context = 8192, tokens = 128, rows = 0, mtp = 0;
    std::vector<std::string> jobs;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--max-context" && i + 1 < args.size()) {
            max_context = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a == "--generate" && i + 1 < args.size()) {
            tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a == "--mtp" && i + 1 < args.size()) {
            mtp = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (rows == 0 && a.find_first_not_of("0123456789") == std::string::npos) {
            rows = static_cast<std::uint32_t>(std::stoul(a));
        } else {
            jobs.push_back(a);
        }
    }
    if (rows == 0) { throw std::invalid_argument("--hot-embedding-exact needs a nonzero row count"); }
    std::vector<std::vector<TokenId>> prompts;
    for (const std::string& job : jobs) { prompts.push_back(parse_tokens(job)); }
    if (prompts.empty()) {
        auto ids = parse_tokens("@" + std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/ppl_tokens-chat.ids");
        ids.resize(std::min<std::size_t>(ids.size(), 300));
        prompts.push_back(std::move(ids));
        jobs.push_back("ppl_tokens-chat[0:300]");
    }
    const auto engine_options = [&](std::uint32_t hot_rows) {
        EngineOptions options                  = base_options(artifact, max_context);
        options.flash_next.save_expert_state   = false;
        options.flash_next.hot_embedding_rows  = hot_rows;
        if (mtp != 0) {
            options.speculative.backend      = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = mtp;
        }
        return options;
    };
    const double ram_before = available_ram_gib();
    std::vector<std::vector<TokenId>> plain;
    {
        Engine engine(engine_options(0));
        for (std::size_t j = 0; j < prompts.size(); ++j) {
            const Run run = generate(engine, prompts[j], tokens);
            print_run(("whole table in VRAM " + jobs[j]).c_str(), run, prompts[j].size());
            plain.push_back(run.ids);
        }
    }
    wait_for_ram(ram_before);
    bool ok = true;
    Engine engine(engine_options(rows));
    for (std::size_t j = 0; j < prompts.size(); ++j) {
        const Run run           = generate(engine, prompts[j], tokens);
        const std::string label = "hot rows " + std::to_string(rows) + " " + jobs[j];
        print_run(label.c_str(), run, prompts[j].size());
        if (mtp != 0) { print_speculation(label.c_str(), run.speculative); }
        ok = same(label.c_str(), plain[j], run.ids) && ok;
        std::size_t hot = 0, cold = 0;
        for (const std::vector<TokenId>* ids : {&std::as_const(prompts[j]), &run.ids}) {
            for (const TokenId id : *ids) { (static_cast<std::uint32_t>(id) < rows ? hot : cold) += 1; }
        }
        std::printf("%s: %zu hot and %zu cold gathers\n", label.c_str(), hot, cold);
        if (hot == 0 || cold == 0) {
            std::printf("FAIL: %s did not gather on both sides of the boundary\n", label.c_str());
            ok = false;
        }
        if (mtp != 0 && run.speculative.rounds == 0) {
            std::printf("FAIL: %s ran no MTP round, so the drafter's embedding was not exercised\n", label.c_str());
            ok = false;
        }
    }
    std::printf(ok ? "qwen4_exp hot embedding exactness passed\n" : "FAIL: qwen4_exp hot embedding exactness\n");
    return ok ? 0 : 1;
}

// The greedy ids of an Engine with a Flash-Next option that is designed to change no bit (`set`
// turns it on) against an Engine without it, through the whole route of the Program. `on` and `off`
// label the runs; with --mtp K the option's Engine must run MTP rounds.
struct BitwiseOption {
    const char* off;
    const char* on;
    const char* name; // in the verdict
    void (*set)(EngineOptions&);
    // Optional: a process-wide count of the work only the option does; the gate fails when the
    // option's Engine leaves it unchanged (the option's route never ran).
    std::uint64_t (*exercised)() = nullptr;
    // Optional: the same for the option's streamed-call route, required when a prompt is at least
    // 512 tokens (one streamed call when the cache lends the stream its ring).
    std::uint64_t (*exercised_streamed)() = nullptr;
    // Optional: a second count of the option's own work, required like `exercised`.
    std::uint64_t (*exercised_too)() = nullptr;
};

int option_matches_off(const std::string& artifact, const std::vector<std::string>& args,
                       const BitwiseOption& option) {
    std::uint32_t max_context = 8192, tokens = 128, mtp = 0;
    std::optional<std::uint64_t> cache_bytes;
    std::vector<std::string> jobs;
    std::vector<std::size_t> lengths; // --prompt-lengths: prompts of these lengths from the fixtures
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--prompt-lengths" && i + 1 < args.size()) {
            std::stringstream list(args[++i]);
            for (std::string item; std::getline(list, item, ',');) { lengths.push_back(std::stoul(item)); }
        } else if (a == "--max-context" && i + 1 < args.size()) {
            max_context = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a == "--expert-cache-mib" && i + 1 < args.size()) {
            cache_bytes = static_cast<std::uint64_t>(std::stoull(args[++i])) << 20;
        } else if (a == "--generate" && i + 1 < args.size()) {
            tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a == "--mtp" && i + 1 < args.size()) {
            mtp = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else {
            jobs.push_back(a);
        }
    }
    std::vector<std::vector<TokenId>> prompts;
    for (const std::string& job : jobs) { prompts.push_back(parse_tokens(job)); }
    if (!lengths.empty()) {
        // The chat and doc fixtures one after the other (4,096 tokens), cut to each length.
        std::vector<TokenId> pool;
        for (const char* name : {"ppl_tokens-chat", "ppl_tokens-doc", "infernix_texts-chat", "infernix_texts-doc"}) {
            const auto ids = parse_tokens("@" + std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/" + name + ".ids");
            pool.insert(pool.end(), ids.begin(), ids.end());
        }
        for (const std::size_t n : lengths) {
            if (n == 0 || n > pool.size()) { throw std::invalid_argument("--prompt-lengths: 1.." + std::to_string(pool.size())); }
            prompts.emplace_back(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(n));
            jobs.push_back("fixtures[0:" + std::to_string(n) + "]");
        }
    }
    if (prompts.empty()) {
        auto ids = parse_tokens("@" + std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/ppl_tokens-chat.ids");
        ids.resize(std::min<std::size_t>(ids.size(), 300));
        prompts.push_back(std::move(ids));
        jobs.push_back("ppl_tokens-chat[0:300]");
    }
    const auto engine_options = [&](bool on) {
        EngineOptions options                = base_options(artifact, max_context);
        options.flash_next.save_expert_state = false;
        if (cache_bytes) { options.flash_next.expert_cache_bytes = cache_bytes; }
        if (on) { option.set(options); }
        if (mtp != 0) {
            options.speculative.backend      = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = mtp;
        }
        return options;
    };
    const double ram_before = available_ram_gib();
    std::vector<std::vector<TokenId>> reference;
    std::vector<SpeculativeStats> reference_speculation;
    try {
        Engine engine(engine_options(false));
        for (std::size_t j = 0; j < prompts.size(); ++j) {
            const Run run = generate(engine, prompts[j], tokens);
            print_run((std::string(option.off) + " " + jobs[j]).c_str(), run, prompts[j].size());
            if (mtp != 0) { print_speculation((std::string(option.off) + " " + jobs[j]).c_str(), run.speculative); }
            reference.push_back(run.ids);
            reference_speculation.push_back(run.speculative);
        }
    } catch (const std::exception& error) {
        if (mtp == 0 || std::string(error.what()).find("no MTP drafter") == std::string::npos) { throw; }
        std::printf("SKIP: the artifact has no MTP drafter (%s)\n", error.what());
        return 77;
    }
    wait_for_ram(ram_before);
    bool ok = true;
    const std::uint64_t exercised_before = option.exercised != nullptr ? option.exercised() : 0;
    const std::uint64_t streamed_before  = option.exercised_streamed != nullptr ? option.exercised_streamed() : 0;
    const std::uint64_t too_before       = option.exercised_too != nullptr ? option.exercised_too() : 0;
    Engine engine(engine_options(true));
    for (std::size_t j = 0; j < prompts.size(); ++j) {
        const Run run           = generate(engine, prompts[j], tokens);
        const std::string label = std::string(option.on) + " " + jobs[j];
        print_run(label.c_str(), run, prompts[j].size());
        if (mtp != 0) { print_speculation(label.c_str(), run.speculative); }
        ok = same(label.c_str(), reference[j], run.ids) && ok;
        if (mtp != 0 && run.speculative.rounds == 0) {
            std::printf("FAIL: %s ran no MTP round, so the option's MTP route was not exercised\n", label.c_str());
            ok = false;
        }
        // Greedy rounds are deterministic, so a bitwise option leaves the drafter's proposals and
        // their acceptance unchanged too; equal ids alone would not show a drafter that diverged.
        const SpeculativeStats& ref = reference_speculation[j];
        if (mtp != 0 && (run.speculative.rounds != ref.rounds || run.speculative.drafted_tokens != ref.drafted_tokens ||
                         run.speculative.accepted_tokens != ref.accepted_tokens ||
                         run.speculative.fallback_steps != ref.fallback_steps ||
                         run.speculative.accepted_per_position != ref.accepted_per_position)) {
            std::printf("FAIL: %s: MTP rounds, drafts or acceptances differ from %s\n", label.c_str(), option.off);
            ok = false;
        }
    }
    if (option.exercised != nullptr) {
        const std::uint64_t done = option.exercised() - exercised_before;
        std::printf("%s: %llu units of the option's own work\n", option.on, static_cast<unsigned long long>(done));
        if (done == 0) {
            std::printf("FAIL: %s never ran its own route, so the identity says nothing about it\n", option.on);
            ok = false;
        }
    }
    if (option.exercised_too != nullptr) {
        const std::uint64_t done = option.exercised_too() - too_before;
        std::printf("%s: %llu units of the option's second route\n", option.on, static_cast<unsigned long long>(done));
        if (done == 0) {
            std::printf("FAIL: %s never ran its second route, so the identity says nothing about it\n", option.on);
            ok = false;
        }
    }
    const bool long_prompt = std::any_of(prompts.begin(), prompts.end(), [](const auto& p) { return p.size() >= 512; });
    if (option.exercised_streamed != nullptr && long_prompt) {
        const std::uint64_t done = option.exercised_streamed() - streamed_before;
        std::printf("%s: %llu units of the option's streamed-call work\n", option.on, static_cast<unsigned long long>(done));
        if (done == 0) {
            std::printf("FAIL: %s never ran its streamed-call route (did the cache lend the stream its ring?)\n",
                        option.on);
            ok = false;
        }
    }
    if (ok) {
        std::printf("qwen4_exp %s exactness passed\n", option.name);
    } else {
        std::printf("FAIL: qwen4_exp %s exactness\n", option.name);
    }
    return ok ? 0 : 1;
}

// gdn_head_map_matches_copies (--gdn-head-map-exact, FlashNextOptions::gdn_head_map): the whole route
// through the Program (the forward's option, and with MTP the records planned with 16 key heads and
// their fold) gives the greedy ids of the q/k copies.
int gdn_head_map_matches_copies(const std::string& artifact, const std::vector<std::string>& args) {
    return option_matches_off(artifact, args,
                              {"q/k copies", "gdn head map", "gdn head map",
                               [](EngineOptions& o) { o.flash_next.gdn_head_map = true; }});
}

// moe_precast_matches_plain (--moe-precast-exact, FlashNextOptions::moe_precast_input): every
// routed-expert call casting its input to A8 once (the text model's prefill and decode calls, with
// MTP the drafter's and the verification's, in the workspace the Program plans for it) gives the
// greedy ids of the per-block casts.
int moe_precast_matches_plain(const std::string& artifact, const std::vector<std::string>& args) {
    return option_matches_off(artifact, args,
                              {"per-block casts", "moe precast input", "moe precast input",
                               [](EngineOptions& o) { o.flash_next.moe_precast_input = true; }});
}

// moe_gate_up_registers_matches_plain (--moe-gate-up-registers-exact,
// FlashNextOptions::moe_gate_up_registers with moe_precast_input): every routed-expert call's narrow
// gate/up rows computed from registers by the co-resident grid (prefill, decode, with MTP the
// drafter's and the verification's calls) give the greedy ids of the staged kernel.
int moe_gate_up_registers_matches_plain(const std::string& artifact, const std::vector<std::string>& args) {
    return option_matches_off(artifact, args,
                              {"staged gate/up", "register gate/up", "moe register gate/up", [](EngineOptions& o) {
                                   o.flash_next.moe_precast_input     = true;
                                   o.flash_next.moe_gate_up_registers = true;
                               }});
}

// moe_fused_route_matches_plain (--moe-fused-route-exact, FlashNextOptions::moe_fused_route): every
// routed-expert call of at most 8 columns routed and dispatched in one launch (decode, with MTP the
// drafter's and the verification's calls; prefill chunks take the two Ops) gives the greedy ids of
// the two-launch route.
int moe_fused_route_matches_plain(const std::string& artifact, const std::vector<std::string>& args) {
    return option_matches_off(artifact, args,
                              {"two-launch route", "one-launch route", "moe fused route",
                               [](EngineOptions& o) { o.flash_next.moe_fused_route = true; }});
}

// cpu_verify_misses_matches_plain (--cpu-verify-misses-exact, FlashNextOptions::cpu_verify_misses):
// each MTP verification round's CPU-served misses (the CPU miss service's worker team beside the
// GPU) give the greedy ids, rounds, drafts and acceptances of the GPU-only verification, and the
// CPU serves at least one expert. Needs --mtp; --expert-cache-mib N (both Engines) makes misses common.
int cpu_verify_misses_matches_plain(const std::string& artifact, const std::vector<std::string>& args) {
    return option_matches_off(artifact, args,
                              {"GPU misses", "CPU verification misses", "cpu verify misses",
                               [](EngineOptions& o) { o.flash_next.cpu_verify_misses = true; },
                               [] { return ops::offloaded_moe::CpuMissService::process_served_experts(); }});
}

// prefill_cpu_share_matches_plain (--prefill-cpu-share-exact, FlashNextOptions::prefill_cpu_share
// at Basalt's 0.6): each layer of a prefill call hands the CPU miss service 3 / 5 of its misses (those
// with the fewest columns, at most 8), computed beside the GPU's staging, a streamed call's misses
// being the predicted-cold experts its stream left out; the greedy ids (and MTP statistics with
// --mtp) equal those of the GPU-only prefill, the CPU serves at least one expert, and with a prompt
// of 512 tokens or more a stream left at least one expert out. --expert-cache-mib N (both Engines)
// makes misses common.
int prefill_cpu_share_matches_plain(const std::string& artifact, const std::vector<std::string>& args) {
    return option_matches_off(artifact, args,
                              {"GPU prefill", "prefill CPU share 3/5", "prefill cpu share",
                               [](EngineOptions& o) { o.flash_next.prefill_cpu_share = {3, 5}; },
                               [] { return ops::offloaded_moe::CpuMissService::process_served_experts(); },
                               [] { return models::qwen4_exp::execution::ExpertStream::process_cold_experts(); }});
}

// gdn_async_commit_matches_serial (--gdn-async-commit-exact, FlashNextOptions::gdn_async_commit):
// every MTP verification commit a row continues from folds its GDN columns on the Program's fold
// stream, beside the drafter's catch-up and the next round's drafts, with the next round's front
// waiting for it. The greedy ids, rounds, drafts and acceptances equal those of the fold on the device
// stream (a fold the front did not wait for would change the state the next round reads), and the
// side stream ran at least one fold. Needs --mtp.
int gdn_async_commit_matches_serial(const std::string& artifact, const std::vector<std::string>& args) {
    // Every fold starts late on its stream, so a front that did not wait for it reads the state
    // before the fold and diverges (core/side_stream_delay.h).
    const ninfer::GateSideStreamDelay late_folds;
    return option_matches_off(artifact, args,
                              {"device-stream fold", "side-stream fold", "gdn async commit",
                               [](EngineOptions& o) { o.flash_next.gdn_async_commit = true; },
                               [] { return ninfer::models::qwen4_exp::Program::process_async_gdn_folds(); }});
}

// ngram_flag_wait_matches_split (--ngram-flag-wait-exact, FlashNextOptions::ngram_flag_wait): every
// decode round after a lane's first (a plain round, and with MTP each verification width after its
// first) runs as one graph whose wait kernel spins until the host has read the round's n-gram rows
// into the pinned block and raised the flag. The greedy ids, rounds, drafts and acceptances equal
// those of the two graphs around the host's read (a wait the rows did not stay behind would read the
// previous round's rows and diverge). Without --mtp at least one plain round ran as one graph; with
// it at least one verification did.
int ngram_flag_wait_matches_split(const std::string& artifact, const std::vector<std::string>& args) {
    using ninfer::models::qwen4_exp::Program;
    const bool mtp = std::find(args.begin(), args.end(), "--mtp") != args.end();
    const auto set = [](EngineOptions& o) { o.flash_next.ngram_flag_wait = true; };
    if (mtp) {
        return option_matches_off(artifact, args,
                                  {"two-part rounds", "one-graph rounds", "ngram flag wait", set,
                                   [] { return Program::process_ngram_flag_verifications(); }});
    }
    return option_matches_off(artifact, args,
                              {"two-part rounds", "one-graph rounds", "ngram flag wait", set,
                               [] { return Program::process_ngram_flag_rounds(); }});
}

// partial_ram_residency_matches_full (--partial-ram-exact, FlashNextOptions::partial_ram_residency):
// with only the experts the VRAM cache does not hold in RAM (the hottest read straight into frames,
// held only there; promotions from RAM slots; an evicted VRAM-only expert written back first) the
// greedy ids (and with --mtp the rounds, drafts and acceptances) equal those of the whole pinned
// banks, and at least one promotion copied a slot that a write-back had filled (bytes that came from
// a frame, not the artifact: a wrong write-back would change the ids). --expert-cache-mib N (both
// Engines) makes evictions common. With --cpu-verify-misses (needs --mtp) the partial Engine also
// hands verification misses to the CPU, which reads them from the RAM slots.
int partial_ram_residency_matches_full(const std::string& artifact, std::vector<std::string> args) {
    const auto cpu = std::find(args.begin(), args.end(), "--cpu-verify-misses");
    const bool cpu_leg = cpu != args.end();
    if (cpu_leg) { args.erase(cpu); }
    if (cpu_leg) {
        return option_matches_off(artifact, args,
                                  {"whole pinned banks", "partial RAM residency + CPU verification misses",
                                   "partial ram residency with cpu verify misses",
                                   [](EngineOptions& o) {
                                       o.flash_next.partial_ram_residency = true;
                                       o.flash_next.cpu_verify_misses     = true;
                                   },
                                   [] { return models::qwen4_exp::ExpertResidency::process_written_back_promotions(); },
                                   nullptr,
                                   [] { return ops::offloaded_moe::CpuMissService::process_served_experts(); }});
    }
    return option_matches_off(artifact, args,
                              {"whole pinned banks", "partial RAM residency", "partial ram residency",
                               [](EngineOptions& o) { o.flash_next.partial_ram_residency = true; },
                               [] { return models::qwen4_exp::ExpertResidency::process_written_back_promotions(); }});
}

// mtp_constrained_matches_plain (--mtp-constrained, FlashNextOptions::mtp_constrained): a greedy
// JSON-schema request on an MTP Engine with the option gives the ids of plain constrained decoding.
// The reference is an MTP Engine with --no-mtp-constrained, where the constrained row runs plain
// rounds (checked: no verification round). The other Engine leaves the option unset, the default
// with --spec mtp: the row must have verified drafts, each column accepted under its own grammar
// mask (the Engine's mask provider), so both paths ran and the default is MTP.
int mtp_constrained_matches_plain(const std::string& artifact, const std::vector<std::string>& args) {
    std::uint32_t max_context = 8192, tokens = 160, depth = 3;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--max-context" && i + 1 < args.size()) {
            max_context = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a == "--generate" && i + 1 < args.size()) {
            tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (a.find_first_not_of("0123456789") == std::string::npos) {
            depth = static_cast<std::uint32_t>(std::stoul(a));
        } else {
            throw std::invalid_argument("unknown option " + a + " in --mtp-constrained mode");
        }
    }
    PromptInput prompt;
    prompt.options.enable_thinking = false;
    prompt.messages.push_back(
        {.role  = ChatRole::User,
         .parts = {{.kind = MessagePartKind::Text,
                    .text = "Describe three large cities as JSON: each with its name, its country and "
                            "its population."}}});
    RequestOptions request;
    request.constraint = OutputConstraint::json_schema(R"({
        "type": "object",
        "properties": {"cities": {"type": "array", "minItems": 3, "maxItems": 3, "items": {
            "type": "object",
            "properties": {"name": {"type": "string", "maxLength": 40},
                           "country": {"type": "string", "maxLength": 40},
                           "population": {"type": "integer", "minimum": 0}},
            "required": ["name", "country", "population"],
            "additionalProperties": false}}},
        "required": ["cities"],
        "additionalProperties": false})");
    request.execution.requested_output_tokens = tokens;
    request.execution.allow_prefix_reuse      = false;
    request.execution.sampling.temperature    = 0.0F;
    const auto run = [&](bool constrained_mtp) {
        EngineOptions options                = base_options(artifact, max_context);
        options.flash_next.save_expert_state = false;
        options.speculative.backend          = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens     = depth;
        if (!constrained_mtp) { options.flash_next.mtp_constrained = false; }
        Engine engine(options);
        return engine.generate(engine.prepare(prompt), request);
    };
    const double ram_before = available_ram_gib();
    GenerationResult off;
    try {
        off = run(false);
    } catch (const std::exception& error) {
        if (std::string(error.what()).find("no MTP drafter") == std::string::npos) { throw; }
        std::printf("SKIP: the artifact has no MTP drafter (%s)\n", error.what());
        return 77;
    }
    wait_for_ram(ram_before);
    const GenerationResult on  = run(true);
    bool ok = true;
    const auto valid = [&](const char* label, const GenerationResult& r) {
        const bool closed = r.finish_reason == FinishReason::StopToken && !r.content.empty() &&
                            r.content.front() == '{' && r.content.back() == '}';
        std::printf("%s: %zu ids, %s: %s\n", label, r.generated_token_ids.size(),
                    closed ? "a closed JSON object" : "FAIL: not a complete JSON object", r.content.c_str());
        print_speculation(label, r.speculative);
        return closed;
    };
    ok = valid("plain constrained (MTP Engine with --no-mtp-constrained)", off) && ok;
    ok = valid("MTP default (constrained rows speculate)", on) && ok;
    if (off.speculative.rounds != 0) {
        std::printf("FAIL: with --no-mtp-constrained the constrained request ran %llu verification rounds\n",
                    static_cast<unsigned long long>(off.speculative.rounds));
        ok = false;
    }
    if (on.speculative.rounds == 0 || on.speculative.drafted_tokens == 0) {
        std::printf("FAIL: by default (--spec mtp) the constrained request verified no drafts\n");
        ok = false;
    }
    ok = same("mtp_constrained_matches_plain", off.generated_token_ids, on.generated_token_ids) && ok;
    std::printf(ok ? "qwen4_exp mtp constrained checks passed\n" : "FAIL: qwen4_exp mtp constrained checks\n");
    return ok ? 0 : 1;
}

// The context cache (docs/maintainer/flash-next-context-cache.md) against cold runs. One Engine with
// the cache runs a conversation; then one Engine without it runs the same prompts cold. Each cached
// request's greedy ids are compared with its cold run, and its reused tokens with what the cache
// should have supplied. P is 4,096 tokens, one prefill call, and S 600 (a wide call too), so a
// resume at |P| runs exactly the calls the cold prompt runs:
//   a  P                 cold, captures the prompt's end and the endpoint          must equal cold
//   b  P again           exact hit: sampled from the stored logits (reused = |P|)  must equal cold
//   c  P + S             resumes at |P| (the prompt's checkpoint)                  must equal cold
//   d  P + S + c + T     resumes from c's endpoint (|P + S + c| - 1)               reported
//   e  A, then A + S     A = 5,120 tokens: a resume where cold prefill has no call boundary, reported
//   f  P + S, cancelled after 4 tokens (after its capture); then P + S again from the root (the
//      Engine abandons a cancelled request's continuation)                         must equal cold
// The prefill's numerics depend on where its calls start (greedy ids differ between
// --prefill-chunk 64, 96, 100 and 1024 on a 300-token prompt, master 04901788), so a resume where
// cold prefill has no call boundary, and one from decode-computed state (d), may differ from the
// cold run; those are reported with the first differing token, not failed. --mtp K runs both
// Engines with MTP.
//   ninfer_qwen4_exp_engine_real_test --cache [--mtp K] [--host-mib N] [--nvme-mib N] [--generate N]
//       (--nvme-mib: the NVMe tier, the Host tier its RAM cache; --host-mib 0 with it: disk only)
int cache_check(const std::string& artifact, const std::vector<std::string>& args,
                const std::vector<TokenId>& long_prompt, const std::vector<TokenId>& suffix,
                const std::vector<TokenId>& tail);

// Restart survival through the context store (--cache ... --store DIR, an empty directory):
//   E1 (the configured tiers, the store): a: P cold, c: P + S (resumes at |P|); shut down, which
//      writes the conversation to the store.
//   E2 (same): restores it at start-up; c': P + S again must be an exact hit (reused |P + S|) with
//      c's ids; x: P + S + U resumes at |P + S| from the restored checkpoint.
//   Then one byte of each of the store's largest files is damaged.
//   E3 (the RAM tier alone, the damaged store): restores nothing; a, c and x again, now from RAM: a
//      and c must give E1's ids, and x must give E2's (restored from the store, and from NVMe when E2
//      had --host-mib 0 --nvme-mib N, against restored from RAM).
template <class Options>
int restart_check(const Options& options, const std::filesystem::path& store, const std::vector<TokenId>& long_prompt,
                  const std::vector<TokenId>& suffix, std::uint32_t tokens) {
    std::error_code error;
    if (std::filesystem::exists(store, error) && !std::filesystem::is_empty(store, error)) {
        throw std::invalid_argument("--store needs an empty (or new) directory: " + store.string());
    }
    const auto concat = [](std::initializer_list<const std::vector<TokenId>*> parts) {
        std::vector<TokenId> out;
        for (const auto* part : parts) { out.insert(out.end(), part->begin(), part->end()); }
        return out;
    };
    const std::vector<TokenId> P(long_prompt.begin(), long_prompt.begin() + 4'096);
    const std::vector<TokenId> PS = concat({&P, &suffix});
    const std::vector<TokenId> U(long_prompt.begin() + 4'096, long_prompt.begin() + 4'096 + 700);
    const std::vector<TokenId> PSU = concat({&PS, &U});
    const auto stored = [&](bool tiers) {
        EngineOptions o                    = options(true);
        o.context_store.directory          = store;
        o.context_store.idle_persist       = std::chrono::seconds(0); // written at shutdown only
        if (!tiers) {
            o.context_cache.host_capacity_bytes = std::nullopt;
            o.flash_next.context_nvme_bytes     = 0;
        }
        return o;
    };
    const auto step = [&](Engine& engine, const char* label, const std::vector<TokenId>& prompt, std::uint32_t reuse) {
        Run r = generate_cached(engine, prompt, tokens);
        print_run(label, r, prompt.size());
        std::printf("%s: reused %u of %zu prompt tokens (expected %u), first token %.3f s\n", label, r.reused, prompt.size(),
                    reuse, r.timings.first_token_seconds);
        return r;
    };
    bool ok                 = true;
    const auto expect_reuse = [&](const char* label, const Run& r, std::uint32_t reuse) {
        if (r.reused != reuse) {
            std::printf("FAIL: %s reused %u prompt tokens, expected %u\n", label, r.reused, reuse);
            ok = false;
        }
    };
    const double ram_before = available_ram_gib();
    Run a1, c1, c2, x2;
    {
        Engine engine(stored(true));
        a1 = step(engine, "E1 a: P (cold)", P, 0);
        c1 = step(engine, "E1 c: P + S", PS, static_cast<std::uint32_t>(P.size()));
        expect_reuse("E1 c", c1, static_cast<std::uint32_t>(P.size()));
    }
    std::vector<std::filesystem::path> largest; // every file of the largest size
    std::uintmax_t largest_bytes = 0;
    const auto scan_store        = [&](const char* when) {
        std::size_t files = 0;
        largest.clear();
        largest_bytes = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(store)) {
            if (!entry.is_regular_file()) { continue; }
            ++files;
            if (entry.file_size() > largest_bytes) {
                largest_bytes = entry.file_size();
                largest.clear();
            }
            if (entry.file_size() == largest_bytes) { largest.push_back(entry.path()); }
        }
        std::printf("store after %s: %zu files, the largest %.1f MiB\n", when, files,
                    static_cast<double>(largest_bytes) / (1 << 20));
        return files;
    };
    if (scan_store("E1") == 0) {
        std::printf("FAIL: shutdown wrote nothing to the store\n");
        return 1;
    }
    wait_for_ram(ram_before);
    {
        const auto start = std::chrono::steady_clock::now();
        Engine engine(stored(true));
        const auto stats = engine.runtime_stats();
        std::printf("E2: started in %.1f s, restored %llu session(s), %.0f MiB, in %.3f s\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                    static_cast<unsigned long long>(stats.context_store_restored),
                    static_cast<double>(stats.context_store_restored_bytes) / (1 << 20), stats.context_store_restore_seconds);
        if (stats.context_store_restored == 0) {
            std::printf("FAIL: E2 restored nothing from the store\n");
            ok = false;
        }
        c2 = step(engine, "E2 c': P + S again (restored)", PS, static_cast<std::uint32_t>(PS.size()));
        expect_reuse("E2 c'", c2, static_cast<std::uint32_t>(PS.size()));
        ok = same("E2 c' against E1 c", c1.ids, c2.ids) && ok;
        x2 = step(engine, "E2 x: P + S + U (resumes at |P + S|)", PSU, static_cast<std::uint32_t>(PS.size()));
        expect_reuse("E2 x", x2, static_cast<std::uint32_t>(PS.size()));
    }
    // E2's shutdown wrote the image again (the conversation grew) and the store keeps the old chunks, so
    // one "largest file" may belong to no live image. A 280 MiB image holds several full-size chunks:
    // damage one byte in every file of the largest size, so the live image is certain to be hit.
    scan_store("E2");
    for (const auto& path : largest) {
        // One damaged byte: the store must refuse the image (a checksum per chunk), never restore it.
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekg(static_cast<std::streamoff>(largest_bytes / 2));
        char byte = 0;
        file.read(&byte, 1);
        byte = static_cast<char>(byte ^ 0x5A);
        file.seekp(static_cast<std::streamoff>(largest_bytes / 2));
        file.write(&byte, 1);
    }
    wait_for_ram(ram_before);
    {
        Engine engine(stored(false));
        const auto stats = engine.runtime_stats();
        std::printf("E3 (RAM tier, damaged store): restored %llu session(s)\n",
                    static_cast<unsigned long long>(stats.context_store_restored));
        if (stats.context_store_restored != 0) {
            std::printf("FAIL: a damaged store image was restored\n");
            ok = false;
        }
        const Run a3 = step(engine, "E3 a: P (cold)", P, 0);
        expect_reuse("E3 a", a3, 0);
        ok = same("E3 a against E1 a", a1.ids, a3.ids) && ok;
        const Run c3 = step(engine, "E3 c: P + S", PS, static_cast<std::uint32_t>(P.size()));
        ok = same("E3 c against E1 c", c1.ids, c3.ids) && ok;
        const Run x3 = step(engine, "E3 x: P + S + U (from RAM)", PSU, static_cast<std::uint32_t>(PS.size()));
        expect_reuse("E3 x", x3, static_cast<std::uint32_t>(PS.size()));
        ok = same("E2 x (restored from the store) against E3 x (from RAM)", x3.ids, x2.ids) && ok;
    }
    std::printf(ok ? "qwen4_exp context store restart checks passed\n" : "FAIL: qwen4_exp context store restart checks\n");
    return ok ? 0 : 1;
}

int cache_check(const std::string& artifact, const std::vector<std::string>& args,
                const std::vector<TokenId>& long_prompt, const std::vector<TokenId>& suffix,
                const std::vector<TokenId>& tail) {
    std::uint32_t tokens = 32, mtp = 0, max_context = 16'384;
    std::optional<std::uint64_t> host;
    std::uint64_t nvme = 0;
    std::filesystem::path store;
    bool evict = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--evict") {
            evict = true;
            continue;
        }
        if (args[i] == "--store" && i + 1 < args.size()) {
            store = args[++i];
            continue;
        }
        const auto value = [&] {
            if (i + 1 >= args.size()) { throw std::invalid_argument(args[i] + " needs a value"); }
            return std::stoull(args[++i]);
        };
        if (args[i] == "--mtp") {
            mtp = static_cast<std::uint32_t>(value());
        } else if (args[i] == "--host-mib") {
            host = value() << 20U;
        } else if (args[i] == "--nvme-mib") {
            nvme = value() << 20U;
        } else if (args[i] == "--generate") {
            tokens = static_cast<std::uint32_t>(value());
        } else if (args[i] == "--max-context") {
            max_context = static_cast<std::uint32_t>(value());
        } else {
            throw std::invalid_argument("unknown --cache argument " + args[i]);
        }
    }
    const auto options = [&](bool cache) {
        EngineOptions o                      = base_options(artifact, max_context);
        o.flash_next.save_expert_state       = false;
        o.context_cache.enabled              = cache;
        o.context_cache.host_capacity_bytes  = cache ? host : std::optional<std::size_t>(0);
        o.flash_next.context_nvme_bytes      = cache ? nvme : 0;
        if (mtp > 0) {
            o.speculative.backend      = SpeculativeBackend::Mtp;
            o.speculative.draft_tokens = mtp;
        }
        return o;
    };
    if (!store.empty()) { return restart_check(options, store, long_prompt, suffix, tokens); }
    const auto concat = [](std::initializer_list<const std::vector<TokenId>*> parts) {
        std::vector<TokenId> out;
        for (const auto* part : parts) { out.insert(out.end(), part->begin(), part->end()); }
        return out;
    };
    if (long_prompt.size() < 5'120) { throw std::invalid_argument("the cache check needs 5,120 prompt tokens"); }
    const std::vector<TokenId> P(long_prompt.begin(), long_prompt.begin() + 4'096);
    const std::vector<TokenId> PS = concat({&P, &suffix});
    const std::vector<TokenId> A(long_prompt.begin(), long_prompt.begin() + 5'120);
    const std::vector<TokenId> AS = concat({&A, &suffix});
    std::vector<std::vector<TokenId>> prompts;
    std::vector<std::string> labels;
    std::vector<Run> cached;
    std::vector<std::uint32_t> expected;
    std::vector<bool> exact;
    const double ram_before = available_ram_gib();
    bool ok                 = true;
    if (evict) {
        // Eviction under a small Host tier (--host-mib 512: about three 4K-token checkpoints with
        // their endpoints): four distinct 4,096-token prompts, twice round. Every request must match
        // its cold run (a resume here is an exact hit or none), whatever the cache kept.
        std::vector<std::vector<TokenId>> distinct;
        for (std::size_t k = 0; k < 4; ++k) {
            std::vector<TokenId> x;
            for (std::size_t i = 0; i < 4'096; ++i) { x.push_back(long_prompt[(i + k * 1'024) % long_prompt.size()]); }
            distinct.push_back(std::move(x));
        }
        std::vector<Run> runs;
        {
            Engine engine(options(true));
            for (int round = 0; round < 2; ++round) {
                for (std::size_t k = 0; k < distinct.size(); ++k) {
                    const std::string label = "evict round " + std::to_string(round) + " prompt " + std::to_string(k);
                    runs.push_back(generate_cached(engine, distinct[k], tokens));
                    print_run(label.c_str(), runs.back(), distinct[k].size());
                    std::printf("%s: reused %u\n", label.c_str(), runs.back().reused);
                }
            }
            const MemorySummary memory = engine.memory_summary();
            std::printf("Host tier: %.0f of %.0f MiB occupied, %u checkpoints\n",
                        static_cast<double>(memory.host_context_occupied_bytes) / (1 << 20),
                        static_cast<double>(memory.host_context_capacity_bytes) / (1 << 20),
                        memory.host_state_occupied_slots);
            ok = memory.host_context_occupied_bytes <= memory.host_context_capacity_bytes && ok;
        }
        wait_for_ram(ram_before);
        Engine engine(options(false));
        for (std::size_t k = 0; k < distinct.size(); ++k) {
            const Run cold = generate(engine, distinct[k], tokens);
            for (int round = 0; round < 2; ++round) {
                const std::string label = "evict round " + std::to_string(round) + " prompt " + std::to_string(k);
                ok = same(label.c_str(), cold.ids, runs[static_cast<std::size_t>(round) * distinct.size() + k].ids) && ok;
            }
        }
        std::printf(ok ? "qwen4_exp context cache eviction checks passed\n" : "FAIL: qwen4_exp context cache eviction\n");
        return ok ? 0 : 1;
    }
    {
        Engine engine(options(true));
        const auto run = [&](const char* label, const std::vector<TokenId>& prompt, std::uint32_t reuse, bool must,
                             std::uint32_t cancel_after = 0) {
            Run r = generate_cached(engine, prompt, tokens, cancel_after);
            print_run(label, r, prompt.size());
            print_speculation(label, r.speculative);
            std::printf("%s: reused %u of %zu prompt tokens (expected %u), first token %.3f s, prefill %.3f s\n", label,
                        r.reused, prompt.size(), reuse, r.timings.first_token_seconds, r.timings.prefill_seconds);
            if (cancel_after == 0) {
                prompts.push_back(prompt);
                labels.push_back(label);
                cached.push_back(r);
                expected.push_back(reuse);
                exact.push_back(must);
            }
            return r;
        };
        const Run a = run("a: P (cold, captures)", P, 0, true);
        (void)run("b: P again (exact hit)", P, static_cast<std::uint32_t>(P.size()), true);
        const Run c = run("c: P + S (resume at P)", PS, static_cast<std::uint32_t>(P.size()), true);
        const std::vector<TokenId> Q = concat({&PS, &c.ids, &tail});
        (void)run("d: P + S + c + T (resume from c's endpoint)", Q, static_cast<std::uint32_t>(PS.size() + c.ids.size() - 1),
                  false);
        (void)run("e1: A (5,120 tokens)", A, 0, true);
        (void)run("e2: A + S (resume at 5,120)", AS, static_cast<std::uint32_t>(A.size()), false);
        // A cancelled request's continuation is abandoned by the Engine (its checkpoints, captured
        // before the cancel, are released), so the same prompt starts from the root again.
        const Run f = run("f1: P + S cancelled after 4 tokens", PS, 0, false, 4);
        std::printf("f1: %zu tokens before the cancel took effect\n", f.ids.size());
        (void)run("f2: P + S after the cancelled request", PS, 0, true);
        (void)a;
        const MemorySummary memory = engine.memory_summary();
        std::printf("Host tier: %.0f of %.0f MiB occupied, %.0f reserved, %u checkpoints, %.0f MiB of KV pages\n",
                    static_cast<double>(memory.host_context_occupied_bytes) / (1 << 20),
                    static_cast<double>(memory.host_context_capacity_bytes) / (1 << 20),
                    static_cast<double>(memory.host_context_reserved_bytes) / (1 << 20), memory.host_state_occupied_slots,
                    static_cast<double>(memory.host_kv_occupied_bytes) / (1 << 20));
        if (memory.host_context_capacity_bytes == 0 || memory.host_context_reserved_bytes != 0 ||
            memory.host_context_occupied_bytes > memory.host_context_capacity_bytes) {
            std::printf("FAIL: the Host tier's accounting is inconsistent between requests\n");
            ok = false;
        }
    }
    wait_for_ram(ram_before);
    {
        Engine engine(options(false));
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const Run cold = generate(engine, prompts[i], tokens);
            const std::string label = std::string("cold ") + labels[i];
            print_run(label.c_str(), cold, prompts[i].size());
            if (exact[i]) {
                ok = same(labels[i].c_str(), cold.ids, cached[i].ids) && ok;
            } else {
                std::size_t first = 0;
                while (first < cold.ids.size() && first < cached[i].ids.size() && cold.ids[first] == cached[i].ids[first]) {
                    ++first;
                }
                std::printf("REPORT: %s: %s\n", labels[i].c_str(),
                            cold.ids == cached[i].ids
                                ? "ids identical to the cold run"
                                : ("differs from the cold run from generated token " + std::to_string(first)).c_str());
            }
            if (cached[i].reused != expected[i]) {
                std::printf("FAIL: %s reused %u prompt tokens, expected %u\n", labels[i].c_str(), cached[i].reused,
                            expected[i]);
                ok = false;
            }
        }
    }
    std::printf(ok ? "qwen4_exp context cache checks passed\n" : "FAIL: qwen4_exp context cache checks\n");
    return ok ? 0 : 1;
}

// Resident resume against the restore path (see the mode's description at the top). P is 4,096
// tokens; each later turn appends the previous turn's output and a new span (S: 600 doc tokens, T:
// 200 code tokens, U: the rest of the doc fixture, 424 tokens); X is an unrelated 4,096-token prompt.
//   1  P                         cold
//   2  P + o1 + S                resumes from turn 1's endpoint: in place
//   3  P + o1 + S + o2 + T       resumes from turn 2's endpoint: in place
//   x  X                         another conversation on the lane (forgets the parked state)
//   4  turn 3 + o3 + U           resumes from turn 3's endpoint: restored from the Host tier
int resident_matches_restore(const std::string& artifact, const std::vector<std::string>& args,
                             const std::vector<TokenId>& long_prompt, const std::vector<TokenId>& docs,
                             const std::vector<TokenId>& code) {
    std::uint32_t tokens = 32, mtp = 0, max_context = 16'384;
    std::optional<std::uint64_t> host;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto value = [&] {
            if (i + 1 >= args.size()) { throw std::invalid_argument(args[i] + " needs a value"); }
            return std::stoull(args[++i]);
        };
        if (args[i] == "--mtp") {
            mtp = static_cast<std::uint32_t>(value());
        } else if (args[i] == "--host-mib") {
            host = value() << 20U;
        } else if (args[i] == "--generate") {
            tokens = static_cast<std::uint32_t>(value());
        } else if (args[i] == "--max-context") {
            max_context = static_cast<std::uint32_t>(value());
        } else {
            throw std::invalid_argument("unknown --resident argument " + args[i]);
        }
    }
    if (long_prompt.size() < 5'120 || docs.size() < 1'000 || code.size() < 200) {
        throw std::invalid_argument("the resident check needs the fixtures' long prompt");
    }
    const std::vector<TokenId> P(long_prompt.begin(), long_prompt.begin() + 4'096);
    std::vector<TokenId> X;
    for (std::size_t i = 0; i < 4'096; ++i) { X.push_back(long_prompt[(i + 1'024) % long_prompt.size()]); }
    const std::vector<TokenId> S(docs.begin(), docs.begin() + 600), U(docs.begin() + 600, docs.end());
    const std::vector<TokenId> T(code.begin(), code.begin() + 200);

    struct Conversation {
        std::vector<Run> turns; // 1, 2, 3, x, 4
        std::uint64_t resident = 0;
    };
    const auto converse = [&](bool resident) {
        EngineOptions o                      = base_options(artifact, max_context);
        o.flash_next.save_expert_state       = false;
        o.flash_next.resident_resume         = resident;
        o.context_cache.enabled              = true;
        o.context_cache.host_capacity_bytes  = host;
        if (mtp > 0) {
            o.speculative.backend      = SpeculativeBackend::Mtp;
            o.speculative.draft_tokens = mtp;
        }
        Conversation out;
        const std::uint64_t before = models::qwen4_exp::Program::process_resident_resumes();
        Engine engine(o);
        const char* tag = resident ? "resident" : "restore";
        std::vector<TokenId> prompt = P;
        // Per step: its label, and the span its turn's output is followed by in the conversation's next
        // turn (none for the unrelated prompt, which leaves the conversation alone, and the last turn).
        const char* labels[]                = {"1", "2", "3", "x", "4"};
        const std::vector<TokenId>* spans[] = {&S, &T, &U, nullptr, nullptr};
        for (int step = 0; step < 5; ++step) {
            const bool other = step == 3;
            const auto& asked = other ? X : prompt;
            Run r = generate_cached(engine, asked, tokens);
            const std::string label = std::string(tag) + " turn " + labels[step];
            print_run(label.c_str(), r, asked.size());
            print_speculation(label.c_str(), r.speculative);
            std::printf("%s: reused %u of %zu prompt tokens, first token %.3f s, prefill %.3f s\n", label.c_str(), r.reused,
                        asked.size(), r.timings.first_token_seconds, r.timings.prefill_seconds);
            if (spans[step] != nullptr) {
                prompt.insert(prompt.end(), r.ids.begin(), r.ids.end());
                prompt.insert(prompt.end(), spans[step]->begin(), spans[step]->end());
            }
            out.turns.push_back(std::move(r));
        }
        out.resident = models::qwen4_exp::Program::process_resident_resumes() - before;
        return out;
    };
    const double ram_before = available_ram_gib();
    const Conversation on = converse(true);
    wait_for_ram(ram_before);
    const Conversation off = converse(false);
    bool ok = true;
    const char* names[] = {"turn 1", "turn 2", "turn 3", "turn x", "turn 4"};
    for (std::size_t i = 0; i < on.turns.size(); ++i) {
        ok = same((std::string("resident_matches_restore ") + names[i]).c_str(), off.turns[i].ids, on.turns[i].ids) && ok;
        if (on.turns[i].reused != off.turns[i].reused) {
            std::printf("FAIL: %s reused %u prompt tokens resident, %u restored\n", names[i], on.turns[i].reused,
                        off.turns[i].reused);
            ok = false;
        }
    }
    // Turns 2, 3 and 4 each resume from the previous turn's endpoint (its prompt and all but the last
    // output token).
    for (const std::size_t i : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
        if (off.turns[i].reused == 0) {
            std::printf("FAIL: %s did not resume from the context cache\n", names[i]);
            ok = false;
        }
    }
    std::printf("resident resumes: %llu with the option on, %llu with it off\n",
                static_cast<unsigned long long>(on.resident), static_cast<unsigned long long>(off.resident));
    if (on.resident != 2 || off.resident != 0) {
        std::printf("FAIL: expected exactly 2 resident resumes (turns 2 and 3) on and none off\n");
        ok = false;
    }
    std::printf(ok ? "qwen4_exp resident resume checks passed\n" : "FAIL: qwen4_exp resident resume checks\n");
    return ok ? 0 : 1;
}

// See the mode's description at the top. In the router session of 2026-12-06, 64 of 151 turns of a
// chat like this skipped their endpoint for lack of Host room, and the next turn prefilled ~1,650
// tokens again from the prompt's checkpoint.
int endpoint_room_check(const std::string& artifact, const std::vector<std::string>& args) {
    std::uint32_t turns = 40, tokens = 48, mtp = 0, max_context = 32'768;
    std::uint64_t host = 512ULL << 20U; // the cache's minimum: below it the cache turns itself off
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto value = [&] {
            if (i + 1 >= args.size()) { throw std::invalid_argument(args[i] + " needs a value"); }
            return std::stoull(args[++i]);
        };
        if (args[i] == "--turns") {
            turns = static_cast<std::uint32_t>(value());
        } else if (args[i] == "--host-mib") {
            host = value() << 20U;
        } else if (args[i] == "--generate") {
            tokens = static_cast<std::uint32_t>(value());
        } else if (args[i] == "--mtp") {
            mtp = static_cast<std::uint32_t>(value());
        } else {
            throw std::invalid_argument("unknown --endpoint-room argument " + args[i]);
        }
    }
    const auto text = [](ChatRole role, std::string body) {
        ChatMessage m;
        m.role = role;
        m.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = std::move(body), .media = {}});
        return m;
    };
    EngineOptions o                     = base_options(artifact, max_context);
    o.flash_next.save_expert_state      = false;
    o.context_cache.enabled             = true;
    o.context_cache.host_capacity_bytes = host;
    if (mtp > 0) {
        o.speculative.backend      = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = mtp;
    }
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.allow_prefix_reuse      = true;
    request.execution.sampling.temperature    = 0.0F;
    const std::uint64_t skipped_before  = models::qwen4_exp::Program::process_endpoints_skipped();
    const std::uint64_t released_before = models::qwen4_exp::Program::process_endpoint_room_releases();
    Engine engine(o);
    PromptInput chat;
    chat.options.enable_thinking   = false;
    chat.options.preserve_thinking = true;
    std::uint32_t previous_prompt = 0, resumed = 0;
    for (std::uint32_t turn = 1; turn <= turns; ++turn) {
        chat.messages.push_back(text(ChatRole::User, "Revision " + std::to_string(turn) +
                                                         " of src/pump/pressure.cpp follows. In one sentence, what "
                                                         "does read_relief_pressure clamp to?\n\n" +
                                                         ngram_source_file()));
        // The router's automatic private anchor after the last message (translate.cpp).
        chat.context_cache.markers = {PromptCacheMarker{.after_message_count = static_cast<std::uint32_t>(chat.messages.size()),
                                                        .kind     = PromptCacheMarkerKind::PrivateLongAnchor,
                                                        .location = PromptCacheMarkerLocation::MessageBoundary}};
        const GenerationResult r = engine.generate(engine.prepare(chat), request);
        const std::uint32_t prompt = r.prompt.prompt_tokens;
        std::printf("endpoint room turn %u: %u prompt tokens, reused %u, %zu generated; Host tier %.0f of %.0f MiB\n", turn,
                    prompt, r.reused_prompt_tokens, r.generated_token_ids.size(),
                    static_cast<double>(engine.memory_summary().host_context_occupied_bytes) / (1 << 20),
                    static_cast<double>(host) / (1 << 20));
        if (turn > 1 && r.reused_prompt_tokens > previous_prompt) { ++resumed; }
        previous_prompt = prompt;
        chat.messages.push_back(text(ChatRole::Assistant, r.content));
    }
    const std::uint64_t skipped  = models::qwen4_exp::Program::process_endpoints_skipped() - skipped_before;
    const std::uint64_t released = models::qwen4_exp::Program::process_endpoint_room_releases() - released_before;
    std::printf("endpoint room: %llu endpoint(s) skipped, %llu kept by releasing superseded points; %u of %u turns "
                "resumed past the previous prompt (from its endpoint)\n",
                static_cast<unsigned long long>(skipped), static_cast<unsigned long long>(released), resumed, turns - 1);
    bool ok = true;
    if (skipped != 0) {
        std::printf("FAIL: a turn skipped its endpoint for lack of Host room\n");
        ok = false;
    }
    if (released == 0) {
        std::printf("FAIL: the Host tier never filled, so the check proved nothing: raise --turns (--host-mib below 512 turns the cache off)\n");
        ok = false;
    }
    std::printf(ok ? "qwen4_exp endpoint room checks passed\n" : "FAIL: qwen4_exp endpoint room checks\n");
    return ok ? 0 : 1;
}

// Token log-probabilities (--logprobs [--dflash2 DIR]): greedy requests with logprobs / top_logprobs on every decode
// route the Program has, each checked as the Qwen3.5 logprobs test checks its own:
//   alignment   one entry per generated token, in step with generated_token_ids, each entry's token the generated one
//   greedy      a greedy token is the model's most likely, so every entry's token is its first alternative with the
//               same logprob. This is what ties a verification column to its licensed token: a misplaced column
//               would show another position's distribution
//   shape       alternatives best first, finite, probabilities summing to at most one
//   unchanged   asking for logprobs does not change the generated tokens
//   speculative MTP rounds accepted drafts and rejected some (a truncated round commits only a prefix of its
//               columns); the copy route ran n-gram copy rounds (another verify width); the rows route ran rounds
//               batched over two lanes (each row's columns at its own offset); DFlash2 ran rounds
//   lanes       a request that asks and one that does not, side by side, each equal their solo runs
// The routes: plain rounds (one lane, then two: the rows round and a batched prefill), MTP 3, MTP 2 with
// --ngram-draft-tokens 15, MTP 3 over two lanes with --mtp-joint-acceptance --mtp-rows-verify, and DFlash2 beside
// MTP when --dflash2 DIR names its drafter.
int logprobs_check(const std::string& artifact, const std::vector<std::string>& args) {
    std::string dflash2;
    std::uint32_t max_context = 8192, tokens = 96;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--dflash2" && i + 1 < args.size()) {
            dflash2 = args[++i];
        } else if (args[i] == "--max-context" && i + 1 < args.size()) {
            max_context = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else if (args[i] == "--generate" && i + 1 < args.size()) {
            tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
        } else {
            throw std::invalid_argument("unknown option " + args[i] + " in --logprobs mode");
        }
    }
    const auto prompt = [](std::string body) {
        PromptInput input;
        input.options.enable_thinking = false;
        ChatMessage m;
        m.role = ChatRole::User;
        m.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = std::move(body), .media = {}});
        input.messages.push_back(std::move(m));
        return input;
    };
    const std::vector<PromptInput> prompts = {
        prompt("Write a short numbered list of five fruits, one per line."),
        prompt("Count from 1 to 20 separated by commas."),
        prompt("Here is src/pump/pressure.cpp:\n\n" + ngram_source_file() +
               "\nReturn the file exactly as it is: no commentary, no code fences and no line numbers.")};
    constexpr std::uint32_t kTop = 5;
    const auto request = [&](std::optional<std::uint32_t> top) {
        RequestOptions options;
        options.execution.requested_output_tokens = tokens;
        options.execution.sampling.temperature    = 0.0F;
        options.execution.allow_prefix_reuse      = false;
        options.execution.logprobs_top_k          = top;
        return options;
    };
    bool ok = true;
    const auto check = [&](bool condition, const std::string& what) {
        if (!condition) { std::printf("FAIL: %s\n", what.c_str()); }
        ok = condition && ok;
        return condition;
    };
    const auto entries = [&](const GenerationResult& result, const std::string& label) {
        const auto& ids = result.generated_token_ids;
        if (!check(!ids.empty(), label + ": nothing was generated") ||
            !check(result.token_logprobs.size() == ids.size(),
                   label + ": " + std::to_string(result.token_logprobs.size()) + " logprob entries for " +
                       std::to_string(ids.size()) + " tokens")) {
            return;
        }
        for (std::size_t index = 0; index < ids.size(); ++index) {
            const TokenLogprob& entry = result.token_logprobs[index];
            const std::string where   = label + ": token " + std::to_string(index);
            if (!check(entry.sampled.token == ids[index], where + " is not the entry's token") ||
                !check(entry.top.size() == kTop, where + " has the wrong number of alternatives") ||
                !check(std::isfinite(entry.sampled.logprob) && entry.sampled.logprob <= 1.0e-4F,
                       where + " has a logprob outside (-inf, 0]")) {
                return;
            }
            double mass = 0.0;
            for (std::size_t rank = 0; rank < entry.top.size(); ++rank) {
                if (!check(std::isfinite(entry.top[rank].logprob), where + " has a non-finite alternative") ||
                    !check(rank == 0 || entry.top[rank - 1].logprob >= entry.top[rank].logprob,
                           where + " has alternatives out of order")) {
                    return;
                }
                mass += std::exp(static_cast<double>(entry.top[rank].logprob));
            }
            if (!check(mass <= 1.0 + 1.0e-3, where + " has alternatives whose probabilities exceed one") ||
                !check(entry.top[0].token == entry.sampled.token && entry.top[0].logprob == entry.sampled.logprob,
                       where + " is not the model's most likely token under greedy sampling")) {
                return;
            }
        }
    };
    enum class Route { Plain, Mtp, NgramCopy, MtpRows, DFlash2 };
    struct Case {
        const char* name;
        Route route;
        std::uint32_t lanes;
    };
    std::vector<Case> cases = {{"plain", Route::Plain, 2}, {"mtp", Route::Mtp, 1}, {"mtp+ngram", Route::NgramCopy, 1},
                               {"mtp rows", Route::MtpRows, 2}};
    if (!dflash2.empty()) { cases.push_back({"dflash2", Route::DFlash2, 1}); }
    for (const Case& c : cases) {
        EngineOptions options                = base_options(artifact, max_context);
        options.flash_next.save_expert_state = false;
        options.max_concurrency              = c.lanes;
        if (c.route != Route::Plain) {
            options.speculative.backend      = SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = c.route == Route::NgramCopy ? 2 : 3;
        }
        if (c.route == Route::NgramCopy) { options.speculative.ngram_draft_tokens = 15; }
        if (c.route == Route::MtpRows) {
            options.flash_next.mtp_joint_acceptance = true;
            options.flash_next.mtp_rows_verify      = true;
        }
        if (c.route == Route::DFlash2) {
            options.speculative.backend      = SpeculativeBackend::DFlash2;
            options.speculative.draft_model  = dflash2;
            options.speculative.draft_tokens = 7;
        }
        const double ram_before = available_ram_gib();
        {
            Engine engine(options);
            std::vector<std::vector<TokenId>> plain_ids;
            SpeculativeStats total;
            for (std::size_t index = 0; index < prompts.size(); ++index) {
                const std::string where = std::string(c.name) + " prompt " + std::to_string(index);
                const auto plain        = engine.generate(engine.prepare(prompts[index]), request(std::nullopt));
                check(plain.token_logprobs.empty(), where + ": logprobs appeared without being asked");
                const auto asked = engine.generate(engine.prepare(prompts[index]), request(kTop));
                check(asked.generated_token_ids == plain.generated_token_ids,
                      where + ": asking for logprobs changed the output");
                entries(asked, where);
                plain_ids.push_back(plain.generated_token_ids);
                total.rounds += asked.speculative.rounds;
                total.drafted_tokens += asked.speculative.drafted_tokens;
                total.accepted_tokens += asked.speculative.accepted_tokens;
                total.ngram_rounds += asked.speculative.ngram_rounds;
                std::printf("%s: %zu tokens, rounds %llu, accepted %llu of %llu, copy rounds %llu\n", where.c_str(),
                            asked.generated_token_ids.size(), static_cast<unsigned long long>(asked.speculative.rounds),
                            static_cast<unsigned long long>(asked.speculative.accepted_tokens),
                            static_cast<unsigned long long>(asked.speculative.drafted_tokens),
                            static_cast<unsigned long long>(asked.speculative.ngram_rounds));
            }
            if (c.route != Route::Plain) {
                check(total.rounds > 0 && total.accepted_tokens > 0,
                      std::string(c.name) + ": no speculative round accepted a draft");
                check(total.drafted_tokens > total.accepted_tokens,
                      std::string(c.name) + ": every draft was accepted, so no round was truncated");
            }
            if (c.route == Route::NgramCopy) {
                check(total.ngram_rounds > 0, std::string(c.name) + ": no copy round ran");
            }
            if (c.lanes > 1) {
                // A request that asks and one that does not, at once (the rows round, or the batched verification).
                GenerationResult asking, quiet;
                std::exception_ptr failure;
                std::thread other([&] {
                    try {
                        quiet = engine.generate(engine.prepare(prompts[1]), request(std::nullopt));
                    } catch (...) { failure = std::current_exception(); }
                });
                try {
                    asking = engine.generate(engine.prepare(prompts[0]), request(kTop));
                } catch (...) {
                    other.join();
                    throw;
                }
                other.join();
                if (failure) { std::rethrow_exception(failure); }
                const std::string label = std::string(c.name) + " lanes";
                check(asking.generated_token_ids == plain_ids[0], label + ": the asking request changed beside another");
                check(quiet.generated_token_ids == plain_ids[1], label + ": the quiet request changed beside another");
                check(quiet.token_logprobs.empty(), label + ": the quiet request got logprobs");
                entries(asking, label);
                if (c.route == Route::MtpRows) {
                    check(asking.speculative.rows_rounds > 0, label + ": no round was batched over the two lanes");
                }
            }
        }
        wait_for_ram(ram_before);
    }
    std::printf("%s\n", ok ? "logprobs: ok" : "logprobs: FAILED");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact_env = std::getenv("NINFER_TEST_QWEN4EXP_ARTIFACT");
    if (artifact_env == nullptr) {
        std::printf("SKIP: set NINFER_TEST_QWEN4EXP_ARTIFACT to a Qwen3.8-Flash-Next artifact\n");
        return 77;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const std::string artifact = artifact_env;
        std::vector<std::string> args(argv + 1, argv + argc);
        if (!args.empty() && args.front() == "--bench") {
            return bench(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--mtp-exact") {
            return mtp_exact(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--logprobs") {
            return logprobs_check(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--ngram-exact") {
            return ngram_exact(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--hot-embedding-exact") {
            return hot_embedding_matches_plain(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--gdn-head-map-exact") {
            return gdn_head_map_matches_copies(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--moe-precast-exact") {
            return moe_precast_matches_plain(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--moe-gate-up-registers-exact") {
            return moe_gate_up_registers_matches_plain(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--moe-fused-route-exact") {
            return moe_fused_route_matches_plain(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--cpu-verify-misses-exact") {
            return cpu_verify_misses_matches_plain(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--prefill-cpu-share-exact") {
            return prefill_cpu_share_matches_plain(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--gdn-async-commit-exact") {
            return gdn_async_commit_matches_serial(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--ngram-flag-wait-exact") {
            return ngram_flag_wait_matches_split(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--partial-ram-exact") {
            return partial_ram_residency_matches_full(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--endpoint-room") {
            return endpoint_room_check(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        if (!args.empty() && args.front() == "--mtp-constrained") {
            return mtp_constrained_matches_plain(artifact, std::vector<std::string>(args.begin() + 1, args.end()));
        }
        std::string tokens_arg = "@" + std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/ppl_tokens-chat.ids";
        std::uint32_t generate_tokens = 48, max_context = 8192, prompt_tokens = 300;
        std::uint32_t lazy_mtp = 0;
        bool kv_cycle_only = false, lazy_kv_only = false, cache_mode = false, resident_mode = false;
        std::vector<std::string> cache_args;
        if (!args.empty() && (args.front() == "--cache" || args.front() == "--resident")) {
            cache_mode    = args.front() == "--cache";
            resident_mode = !cache_mode;
            cache_args.assign(args.begin() + 1, args.end());
            args.clear();
        }
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (args[i] == "--kv-cycle") {
                kv_cycle_only = true;
            } else if (args[i] == "--lazy-kv") {
                lazy_kv_only = true;
            } else if (args[i] == "--mtp" && i + 1 < args.size()) {
                lazy_mtp = static_cast<std::uint32_t>(std::stoul(args[++i]));
            } else if (args[i] == "--generate" && i + 1 < args.size()) {
                generate_tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
            } else if (args[i] == "--max-context" && i + 1 < args.size()) {
                max_context = static_cast<std::uint32_t>(std::stoul(args[++i]));
            } else if (args[i] == "--prompt" && i + 1 < args.size()) {
                prompt_tokens = static_cast<std::uint32_t>(std::stoul(args[++i]));
            } else {
                tokens_arg = args[i];
            }
        }
        auto prompt = parse_tokens(tokens_arg);
        if (prompt.size() > prompt_tokens) { prompt.resize(prompt_tokens); }
        if (prompt.empty()) { throw std::invalid_argument("empty prompt"); }
        // A long prompt (every fixture text, ~5,100 tokens): past QSA's 2,048-token selection
        // budget, so attention drops blocks, and past one KV chunk per plane, so the small-cache
        // Engine's 64-token KV base must grow from the expert frames.
        std::vector<TokenId> long_prompt;
        for (const char* name : {"ppl_tokens-code", "ppl_tokens-doc", "ppl_tokens-chat", "infernix_texts-code",
                                 "infernix_texts-doc", "infernix_texts-chat"}) {
            const auto part = parse_tokens("@" + std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/" + name + ".ids");
            long_prompt.insert(long_prompt.end(), part.begin(), part.end());
        }
        if (cache_mode || resident_mode) {
            const auto fixture = [&](const char* name, std::size_t count) {
                auto ids = parse_tokens("@" + std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/qwen4_exp/" + name + ".ids");
                ids.resize(std::min(ids.size(), count));
                return ids;
            };
            if (resident_mode) {
                return resident_matches_restore(artifact, cache_args, long_prompt, fixture("ppl_tokens-doc", 1'024),
                                                fixture("ppl_tokens-code", 200));
            }
            return cache_check(artifact, cache_args, long_prompt, fixture("ppl_tokens-doc", 600),
                               fixture("ppl_tokens-code", 200));
        }
        if (lazy_kv_only) {
            const bool grown = lazy_kv_growth(artifact, prompt, long_prompt, lazy_mtp);
            std::printf(grown ? "qwen4_exp lazy kv passed\n" : "FAIL: qwen4_exp lazy kv\n");
            return grown ? 0 : 1;
        }
        if (kv_cycle_only) {
            const bool cycled = kv_cycle(artifact, prompt, long_prompt);
            std::printf(cycled ? "qwen4_exp kv cycle passed\n" : "FAIL: qwen4_exp kv cycle\n");
            return cycled ? 0 : 1;
        }
        const std::uint32_t long_tokens = 24;
        std::vector<TokenId> long_cold;
        const auto state_path = std::filesystem::temp_directory_path() / "ninfer-qwen4exp-test.expert-state";
        std::filesystem::remove(state_path);
        bool ok = true;

        // 2 first: the refusal costs no load. More reserve than the machine has must refuse before
        // anything is pinned, naming the shortfall.
        {
            EngineOptions options                 = base_options(artifact, max_context);
            options.flash_next.ram_headroom_bytes = 1ULL << 40; // 1 TiB
            try {
                Engine refused(options);
                std::printf("FAIL: an Engine keeping 1 TiB of RAM free started\n");
                ok = false;
            } catch (const std::exception& error) {
                const std::string what = error.what();
                const bool clean = what.find("cannot start") != std::string::npos && what.find("short") != std::string::npos;
                std::printf("%s: RAM ledger refusal: %s\n", clean ? "ok" : "FAIL", what.c_str());
                ok = ok && clean;
            }
        }

        const double ram_before = available_ram_gib();
        std::vector<TokenId> cold;
        {
            EngineOptions options                = base_options(artifact, max_context);
            options.flash_next.expert_state_path = state_path;
            Engine engine(options);
            const Run first = generate(engine, prompt, generate_tokens);
            print_run("cold cache", first, prompt.size());
            cold = first.ids;
            ok   = ok && cold.size() == generate_tokens;
            const Run again = generate(engine, prompt, generate_tokens);
            print_run("warm cache (same Engine)", again, prompt.size());
            ok = same("warm cache (same Engine)", cold, again.ids) && ok;
            const Run long_run = generate(engine, long_prompt, long_tokens);
            print_run("long prompt", long_run, long_prompt.size());
            long_cold = long_run.ids;
            ok        = ok && long_cold.size() == long_tokens;
        } // the Engine saves the expert state at shutdown
        wait_for_ram(ram_before);
        if (!std::filesystem::exists(state_path)) {
            std::printf("FAIL: the expert state was not saved at shutdown\n");
            ok = false;
        }
        {
            EngineOptions options                = base_options(artifact, max_context);
            options.flash_next.expert_state_path = state_path;
            Engine engine(options);
            const Run run = generate(engine, prompt, generate_tokens);
            print_run("warm start (saved state)", run, prompt.size());
            ok = same("warm start (saved state)", cold, run.ids) && ok;
        }
        wait_for_ram(ram_before);
        {
            EngineOptions options                 = base_options(artifact, max_context);
            options.flash_next.save_expert_state  = false;
            options.flash_next.expert_cache_bytes = 1ULL << 30;
            options.flash_next.kv_base_tokens     = 64;
            options.use_cuda_graph                = false;
            Engine engine(options);
            const Run run = generate(engine, prompt, generate_tokens);
            print_run("small cache (1 GiB, evicting), elastic KV, no CUDA graph", run, prompt.size());
            ok = same("small cache (1 GiB, evicting), elastic KV, no CUDA graph", cold, run.ids) && ok;
            const Run graphless = generate(engine, prompt, generate_tokens);
            ok = same("small cache, second request", cold, graphless.ids) && ok;
            const Run long_run = generate(engine, long_prompt, long_tokens);
            print_run("long prompt, small cache, KV grown", long_run, long_prompt.size());
            ok = same("long prompt, small cache, KV grown", long_cold, long_run.ids) && ok;
        }
        wait_for_ram(ram_before);
        ok = kv_cycle(artifact, prompt, long_prompt) && ok;
        std::filesystem::remove(state_path);
        std::printf(ok ? "qwen4_exp engine checks passed\n" : "FAIL: qwen4_exp engine checks\n");
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
