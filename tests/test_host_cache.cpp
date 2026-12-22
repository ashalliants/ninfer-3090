#include "core/cgroup_memory.h"
#include "runtime/engine/host_cache.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/qwen4_exp_instance.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using ninfer::ContextCacheOptions;
using ninfer::runtime::resolve_host_capacity_bytes;

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ContextCacheOptions requested() {
    ContextCacheOptions options;
    options.auto_host_cache = true;
    return options;
}

void write(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

// A limit may sit on any ancestor of the process's cgroup, not the mount root, and the tightest
// level decides. Each case is a fabricated tree under a scratch directory.
int check_cgroup_probe() {
    using ninfer::runtime::cgroup_remaining_bytes;
    int failures = 0;
    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() / "ninfer_host_cache_cgroup_test";
    std::filesystem::remove_all(scratch);

    // v2: root unlimited, an ancestor limited to 10 GiB with 2 GiB charged of which 1 GiB inactive
    // and 512 MiB active file cache is reclaimable, so 9.5 GiB remain; the process sits two levels
    // below it.
    const std::filesystem::path v2 = scratch / "v2";
    write(v2 / "memory.max", "max\n");
    write(v2 / "app.slice" / "memory.max", "10737418240\n");
    write(v2 / "app.slice" / "memory.current", "2147483648\n");
    write(v2 / "app.slice" / "memory.stat",
          "anon 1\nactive_file 536870912\ninactive_file 1073741824\n");
    write(v2 / "app.slice" / "c1" / "memory.max", "max\n");
    write(v2 / "app.slice" / "c1" / "leaf" / "memory.max", "max\n");
    failures += check(cgroup_remaining_bytes(v2, "0::/app.slice/c1/leaf\n") ==
                          9 * kGiB + 512 * kMiB,
                      "an ancestor's limit, less active and inactive file cache, was not applied");
    // Each list alone: 6 GiB limit, 3 GiB charged, 1 GiB of one list reclaimable -> 4 GiB.
    write(v2 / "inactive" / "memory.max", "6442450944\n");
    write(v2 / "inactive" / "memory.current", "3221225472\n");
    write(v2 / "inactive" / "memory.stat", "inactive_file 1073741824\n");
    failures += check(cgroup_remaining_bytes(v2, "0::/inactive\n") == 4 * kGiB,
                      "inactive file cache alone was not treated as reclaimable");
    write(v2 / "active" / "memory.max", "6442450944\n");
    write(v2 / "active" / "memory.current", "3221225472\n");
    write(v2 / "active" / "memory.stat", "active_file 1073741824\n");
    failures += check(cgroup_remaining_bytes(v2, "0::/active\n") == 4 * kGiB,
                      "active file cache alone was not treated as reclaimable");
    // A tighter child wins over the ancestor: 4 GiB limit, 1 GiB charged -> 3 GiB.
    write(v2 / "app.slice" / "c2" / "memory.max", "4294967296\n");
    write(v2 / "app.slice" / "c2" / "memory.current", "1073741824\n");
    failures += check(cgroup_remaining_bytes(v2, "0::/app.slice/c2\n") == 3 * kGiB,
                      "the tightest limit along the cgroup path did not win");
    // No limit anywhere on the path: no answer rather than a guess.
    failures += check(!cgroup_remaining_bytes(v2, "0::/other/place\n").has_value(),
                      "an unlimited cgroup path reported a limit");
    // A deleted cgroup is still resolved by its path.
    failures += check(cgroup_remaining_bytes(v2, "0::/app.slice/c2 (deleted)\n") == 3 * kGiB,
                      "a deleted cgroup suffix broke path resolution");
    // Inside a cgroup namespace the process sees itself at the mount root.
    const std::filesystem::path ns = scratch / "ns";
    write(ns / "memory.max", "5368709120\n");
    write(ns / "memory.current", "1073741824\n");
    failures += check(cgroup_remaining_bytes(ns, "0::/\n") == 4 * kGiB,
                      "a limit at the namespace root was not applied");

    // v1 (memory controller listed among others) and hybrid, where a v2 line names no controllers.
    const std::filesystem::path v1 = scratch / "v1";
    write(v1 / "memory" / "grp" / "memory.limit_in_bytes", "8589934592\n");
    write(v1 / "memory" / "grp" / "memory.usage_in_bytes", "3221225472\n");
    write(v1 / "memory" / "grp" / "memory.stat",
          "total_active_file 536870912\ntotal_inactive_file 1073741824\n");
    // 8 GiB limit, 3 GiB charged, 1.5 GiB of it reclaimable file cache -> 6.5 GiB.
    failures += check(
        cgroup_remaining_bytes(v1, "12:cpu,cpuacct:/x\n4:memory:/grp\n0::/\n") ==
            6 * kGiB + 512 * kMiB,
        "a cgroup v1 memory limit, less active and inactive file cache, was not applied");
    write(v1 / "memory" / "free" / "memory.limit_in_bytes", "9223372036854771712\n");
    write(v1 / "memory" / "free" / "memory.usage_in_bytes", "1\n");
    failures += check(!cgroup_remaining_bytes(v1, "4:memory:/free\n").has_value(),
                      "a cgroup v1 'no limit' value was treated as a limit");

    // The total is the limit itself, not what remains of it: the tightest level on the path.
    using ninfer::runtime::cgroup_limit_bytes;
    failures += check(cgroup_limit_bytes(v2, "0::/app.slice/c1/leaf\n") == 10 * kGiB &&
                          cgroup_limit_bytes(v2, "0::/app.slice/c2\n") == 4 * kGiB &&
                          !cgroup_limit_bytes(v2, "0::/other/place\n").has_value(),
                      "the cgroup limit was not the tightest limit on the path");
    failures += check(cgroup_limit_bytes(v1, "4:memory:/grp\n") == 8 * kGiB &&
                          !cgroup_limit_bytes(v1, "4:memory:/free\n").has_value(),
                      "a cgroup v1 limit was misread");

    // Swap: the tightest memory.swap.max remainder on the path (v2 only; unset levels are "max").
    using ninfer::cgroup_swap_remaining_bytes;
    write(v2 / "app.slice" / "memory.swap.max", "4294967296\n");
    write(v2 / "app.slice" / "memory.swap.current", "1073741824\n");
    failures += check(cgroup_swap_remaining_bytes(v2, "0::/app.slice/c1/leaf\n") == 3 * kGiB &&
                          !cgroup_swap_remaining_bytes(v2, "0::/other/place\n").has_value() &&
                          !cgroup_swap_remaining_bytes(v1, "4:memory:/grp\n").has_value(),
                      "the cgroup swap remainder was misread");

    std::filesystem::remove_all(scratch);
    return failures;
}

// The Engine normalizes its options once before sizing. Automatic mode sizes the one Host context
// capacity, so it refuses an explicit capacity beside it, and the percent and cap only qualify it.
int check_automatic_normalization() {
    using ninfer::runtime::normalize_engine_options;
    int failures = 0;
    ninfer::EngineOptions options;
    options.max_concurrency               = 4;
    options.context_cache.auto_host_cache = true;

    bool accepted = true;
    ninfer::EngineOptions normalized;
    try {
        normalized = normalize_engine_options(options, ninfer::runtime::ModelProgram::Qwen3_5);
    } catch (const std::exception&) { accepted = false; }
    failures += check(accepted && normalized.context_cache.auto_host_cache &&
                          !normalized.context_cache.host_capacity_bytes,
                      "automatic mode rejected, or resolved early, options with no capacity");

    const auto rejected = [&](auto&& edit) {
        ninfer::EngineOptions bad = options;
        edit(bad.context_cache);
        try {
            (void)normalize_engine_options(bad, ninfer::runtime::ModelProgram::Qwen3_5);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    // A per-layer mix keeps its base at INT8 G64 whatever kv_cache a direct caller left; a list
    // whose layers agree is that plain cache.
    for (const ninfer::KvCacheStorage left : {ninfer::KvCacheStorage::BFloat16,
                                              ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value}) {
        ninfer::EngineOptions mixed = options;
        mixed.kv_cache              = left;
        mixed.kv_layers = {ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value,
                           ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64};
        const ninfer::EngineOptions folded = normalize_engine_options(mixed, ninfer::runtime::ModelProgram::Qwen3_5);
        failures += check(folded.kv_cache == ninfer::KvCacheStorage::Int8Group64 &&
                              folded.kv_layers == mixed.kv_layers,
                          "a mixed kv_layers list did not keep an INT8 G64 base");
        mixed.kv_layers.assign(4, ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64);
        const ninfer::EngineOptions uniform = normalize_engine_options(mixed, ninfer::runtime::ModelProgram::Qwen3_5);
        failures += check(uniform.kv_cache == ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 &&
                              uniform.kv_layers.empty(),
                          "an all-equal kv_layers list did not fold to its format");
    }
    failures += check(rejected([](ContextCacheOptions& cache) { cache.host_capacity_bytes = kGiB; }),
                      "automatic mode accepted an explicit Host context capacity");
    failures += check(rejected([](ContextCacheOptions& cache) {
                          cache.auto_host_cache    = false;
                          cache.host_cache_percent = 50;
                      }),
                      "a host cache percent was accepted without automatic mode");
    failures += check(rejected([](ContextCacheOptions& cache) {
                          cache.auto_host_cache      = false;
                          cache.host_cache_max_bytes = kGiB;
                      }),
                      "a host cache cap was accepted without automatic mode");
    failures += check(rejected([](ContextCacheOptions& cache) { cache.host_cache_percent = 0; }) &&
                          rejected([](ContextCacheOptions& cache) { cache.host_cache_percent = 101; }),
                      "an out-of-range host cache percent was accepted");
    return failures;
}

// Decode scoring (EngineOptions::scoring_decode_window) is a CausalScoring plan on one device, at
// most the 16-column verify domain wide; anything else is refused before sizing.
int check_scoring_decode_window() {
    using ninfer::runtime::normalize_engine_options;
    const auto normalized = [](auto&& edit) -> std::optional<ninfer::EngineOptions> {
        ninfer::EngineOptions options;
        options.purpose = ninfer::EnginePurpose::CausalScoring;
        edit(options);
        try {
            return normalize_engine_options(options, ninfer::runtime::ModelProgram::Qwen3_5);
        } catch (const std::invalid_argument&) { return std::nullopt; }
    };
    int failures = 0;
    const auto planned = normalized([](ninfer::EngineOptions& o) { o.scoring_decode_window = 4; });
    failures += check(planned && planned->scoring_decode_window == 4,
                      "a CausalScoring decode window of four was not kept");
    const auto widest = normalized([](ninfer::EngineOptions& o) { o.scoring_decode_window = 16; });
    failures += check(widest.has_value(), "the 16-column decode window was refused");
    failures += check(!normalized([](ninfer::EngineOptions& o) { o.scoring_decode_window = 17; }),
                      "a decode window wider than the verify domain was accepted");
    failures += check(!normalized([](ninfer::EngineOptions& o) {
                          o.purpose               = ninfer::EnginePurpose::Generation;
                          o.scoring_decode_window = 3;
                      }),
                      "a decode scoring window on a Generation Engine was accepted");
    failures += check(!normalized([](ninfer::EngineOptions& o) {
                          o.devices               = {0, 1};
                          o.scoring_decode_window = 3;
                      }),
                      "decode scoring over pipeline stages was accepted");
    failures += check(normalized([](ninfer::EngineOptions& o) { o.devices = {0, 1}; }).has_value(),
                      "prefill-only scoring over pipeline stages was refused");
    return failures;
}

// Fork features that were once parked are accepted by option normalization again.
int check_fork_options_accepted() {
    using ninfer::runtime::normalize_engine_options;
    const auto rejected = [](auto&& edit) {
        ninfer::EngineOptions options;
        edit(options);
        try {
            (void)normalize_engine_options(options, ninfer::runtime::ModelProgram::Qwen3_5);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    int failures = 0;
    failures += check(!rejected([](ninfer::EngineOptions& o) { o.devices = {0}; }) &&
                          !rejected([](ninfer::EngineOptions& o) { o.devices = {0, 0}; }),
                      "a pipeline device list was refused at option normalization");
    failures += check(!rejected([](ninfer::EngineOptions& o) {
                          o.enable_vision    = true;
                          o.vision_residency = ninfer::VisionResidency::Overlay;
                      }),
                      "overlay vision residency was refused at option normalization");
    failures += check(!rejected([](ninfer::EngineOptions& o) {
                          o.context_store.directory = "store";
                      }),
                      "the context store was refused at option normalization");
    return failures;
}

// Relaxed drafting changes which drafts speculation keeps, so it is refused without a speculative
// backend, on a scoring Engine and outside [0,1]; with a backend any threshold in [0,1] is kept.
int check_relaxed_drafting() {
    using ninfer::runtime::normalize_engine_options;
    const auto normalized = [](auto&& edit) -> std::optional<ninfer::EngineOptions> {
        ninfer::EngineOptions options;
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
        options.relaxed_drafting         = 0.5F;
        edit(options);
        try {
            return normalize_engine_options(options, ninfer::runtime::ModelProgram::Qwen3_5);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("--relaxed-drafting") == std::string::npos) {
                std::cerr << "relaxed drafting refusal does not name the flag: " << error.what()
                          << '\n';
            }
            return std::nullopt;
        }
    };
    int failures = 0;
    for (const float threshold : {0.0F, 0.2F, 1.0F}) {
        const auto kept =
            normalized([&](ninfer::EngineOptions& o) { o.relaxed_drafting = threshold; });
        failures += check(kept && kept->relaxed_drafting == threshold,
                          "a relaxed drafting threshold in [0,1] was not kept");
    }
    failures += check(!normalized([](ninfer::EngineOptions& o) { o.speculative = {}; }),
                      "relaxed drafting was accepted without a speculative backend");
    failures += check(!normalized([](ninfer::EngineOptions& o) {
                          o.purpose = ninfer::EnginePurpose::CausalScoring;
                      }),
                      "relaxed drafting was accepted on a scoring Engine");
    for (const float bad : {-0.1F, 1.5F}) {
        failures += check(!normalized([&](ninfer::EngineOptions& o) { o.relaxed_drafting = bad; }),
                          "an out-of-range relaxed drafting threshold was accepted");
    }
    failures += check(normalized([](ninfer::EngineOptions& o) {
                          o.speculative      = {};
                          o.relaxed_drafting = std::nullopt;
                      }).has_value(),
                      "options without relaxed drafting were refused");
    return failures;
}

// Draft-head context rows add rows to the reduced proposal head's drafts, so they are refused
// without a speculative backend reading it, on a scoring Engine and above the slot maximum.
int check_draft_context_rows() {
    using ninfer::runtime::normalize_engine_options;
    const auto normalized = [](auto&& edit) -> std::optional<ninfer::EngineOptions> {
        ninfer::EngineOptions options;
        options.speculative.backend       = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens  = 3;
        options.speculative.proposal_head = ninfer::ProposalHead::Optimized;
        options.draft_context_rows        = 512;
        edit(options);
        try {
            return normalize_engine_options(options, ninfer::runtime::ModelProgram::Qwen3_5);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("--draft-context-rows") == std::string::npos) {
                std::cerr << "draft context row refusal does not name the flag: " << error.what()
                          << '\n';
            }
            return std::nullopt;
        }
    };
    int failures = 0;
    for (const std::uint32_t rows : {1U, 512U, ninfer::kMaximumDraftContextRows}) {
        const auto kept = normalized([&](ninfer::EngineOptions& o) { o.draft_context_rows = rows; });
        failures += check(kept && kept->draft_context_rows == rows,
                          "a draft context row count in [1,2048] was not kept");
    }
    failures += check(!normalized([](ninfer::EngineOptions& o) {
                          o.draft_context_rows = ninfer::kMaximumDraftContextRows + 1;
                      }),
                      "more than 2048 draft context rows were accepted");
    failures += check(!normalized([](ninfer::EngineOptions& o) { o.speculative = {}; }),
                      "draft context rows were accepted without a speculative backend");
    failures += check(!normalized([](ninfer::EngineOptions& o) {
                          o.speculative.proposal_head = ninfer::ProposalHead::Full;
                      }),
                      "draft context rows were accepted with the full proposal head");
    failures += check(!normalized([](ninfer::EngineOptions& o) {
                          o.purpose = ninfer::EnginePurpose::CausalScoring;
                      }),
                      "draft context rows were accepted on a scoring Engine");
    failures += check(normalized([](ninfer::EngineOptions& o) {
                          o.speculative        = {};
                          o.draft_context_rows = 0;
                      }).has_value(),
                      "options without draft context rows were refused");
    return failures;
}

// A dense Qwen model reads none of the Flash-Next-only options, so each one set is refused naming
// its flag rather than silently ignored. --vram-headroom-mib is also the spare memory of the
// context fit, so it is refused only without --fit-context.
int check_flash_next_options_refused() {
    using ninfer::runtime::validate_flash_next_options_unused;
    int failures = 0;
    const auto refusal = [](const ninfer::EngineOptions& value) {
        try {
            validate_flash_next_options_unused(value);
        } catch (const std::invalid_argument& error) { return std::string(error.what()); }
        return std::string();
    };
    ninfer::EngineOptions options;
    failures += check(refusal(options).empty(), "options with no Flash-Next flag were refused");
    // --hot-embedding-rows is read by the dense model too (its token embedding in pinned RAM).
    ninfer::EngineOptions hot_rows;
    hot_rows.flash_next.hot_embedding_rows = 8192;
    failures += check(refusal(hot_rows).empty(), "--hot-embedding-rows was refused for a dense model");

    struct Case {
        const char* flag;
        void (*set)(ninfer::FlashNextOptions&);
    };
    const Case cases[] = {
        {"--ngram-volume", [](auto& n) { n.ngram_volume_path = "x.ngram"; }},
        {"--engram-dir", [](auto& n) { n.engram_dir = "engram"; }},
        {"--ngram-keepalive-ms", [](auto& n) { n.ngram_keepalive_ms = 0; }},
        {"--expert-state", [](auto& n) { n.expert_state_path = "x.state"; }},
        {"--no-expert-state", [](auto& n) { n.save_expert_state = false; }},
        {"--default-expert-state", [](auto& n) { n.default_expert_state_path = "x.default"; }},
        {"--expert-cache-mib", [](auto& n) { n.expert_cache_bytes = 1ULL << 30; }},
        {"--ram-headroom-mib", [](auto& n) { n.ram_headroom_bytes = 1ULL << 30; }},
        {"--allow-unlocked-host-memory", [](auto& n) { n.allow_unlocked_host_memory = true; }},
        {"--partial-ram-residency", [](auto& n) { n.partial_ram_residency = true; }},
        {"--mtp-constrained", [](auto& n) { n.mtp_constrained = true; }},
        {"--mtp-joint-acceptance", [](auto& n) { n.mtp_joint_acceptance = true; }},
        {"--mtp-rows-verify", [](auto& n) { n.mtp_rows_verify = true; }},
        {"--ngram-prefetch", [](auto& n) { n.ngram_prefetch = true; }},
        {"--shared-expert-stream", [](auto& n) { n.shared_expert_stream = true; }},
        {"--gdn-head-map", [](auto& n) { n.gdn_head_map = true; }},
        {"--moe-precast-input", [](auto& n) { n.moe_precast_input = true; }},
        {"--moe-gate-up-registers", [](auto& n) { n.moe_gate_up_registers = true; }},
        {"--moe-fused-route", [](auto& n) { n.moe_fused_route = true; }},
        {"--cpu-verify-misses", [](auto& n) { n.cpu_verify_misses = true; }},
        {"--cpu-verify-workers", [](auto& n) { n.cpu_verify_workers = 8; }},
        {"--prefill-cpu-share", [](auto& n) { n.prefill_cpu_share = {3, 5}; }},
        {"--prefill-cpu-max-columns", [](auto& n) { n.prefill_cpu_max_columns = 64; }},
        {"--prefill-cpu-all-columns", [](auto& n) { n.prefill_cpu_all_columns = 1024; }},
        {"--ngram-ram-mib", [](auto& n) { n.ngram_ram_bytes = ninfer::FlashNextOptions::kNgramRamAuto; }},
        {"--mtp-staged-drafts", [](auto& n) { n.mtp_staged_drafts = true; }},
        {"--gdn-async-commit", [](auto& n) { n.gdn_async_commit = true; }},
        {"--hc-int8", [](auto& n) { n.hc_int8 = true; }},
        {"--hc-fused-read", [](auto& n) { n.hc_fused_read = true; }},
        {"--ngram-flag-wait", [](auto& n) { n.ngram_flag_wait = true; }},
        {"--ggml-decode-mma", [](auto& n) { n.ggml_decode_mma = true; }},
        {"--context-nvme-mib", [](auto& n) { n.context_nvme_bytes = 1ULL << 30; }},
        {"--context-nvme-dir", [](auto& n) { n.context_nvme_dir = "scratch"; }},
        {"--no-resident-resume", [](auto& n) { n.resident_resume = false; }},
    };
    for (const Case& item : cases) {
        ninfer::EngineOptions edited;
        item.set(edited.flash_next);
        const std::string message = refusal(edited);
        failures += check(message.find(item.flag) != std::string::npos &&
                              message.find("Flash-Next") != std::string::npos,
                          (std::string(item.flag) + " was not refused naming itself").c_str());
    }
    // A flag typed with its own default value is still set.
    {
        ninfer::EngineOptions same;
        same.flash_next.ngram_keepalive_ms_set = true;
        same.flash_next.ram_headroom_bytes_set = true;
        same.flash_next.cpu_verify_workers_set = true;
        same.flash_next.prefill_cpu_max_columns_set = true;
        const std::string message = refusal(same);
        failures += check(message.find("--ngram-keepalive-ms") != std::string::npos &&
                              message.find("--ram-headroom-mib") != std::string::npos &&
                              message.find("--cpu-verify-workers") != std::string::npos &&
                              message.find("--prefill-cpu-max-columns") != std::string::npos,
                          "default-valued Flash-Next flags were not refused");
    }
    ninfer::EngineOptions several;
    several.flash_next.hc_int8         = true;
    several.flash_next.ngram_prefetch  = true;
    const std::string both             = refusal(several);
    failures += check(both.find("--hc-int8") != std::string::npos &&
                          both.find("--ngram-prefetch") != std::string::npos,
                      "two Flash-Next flags were not both named in one refusal");

    // Flash-Next itself refuses the DeepSeek-V4-only --engram-dir.
    {
        // A baseline Flash-Next accepts, so the refusal below can only come from --engram-dir.
        ninfer::EngineOptions next;
        next.artifact_path = "flash-next.ninfer";
        next.kv_cache = ninfer::KvCacheStorage::Int8Group64;
        const auto why = [](const ninfer::EngineOptions& value) {
            try {
                ninfer::runtime::validate_qwen4_exp_options(value);
            } catch (const std::invalid_argument& error) { return std::string(error.what()); }
            return std::string();
        };
        const std::string baseline = why(next);
        if (!baseline.empty()) { std::cerr << baseline << '\n'; }
        failures += check(baseline.empty(), "the Flash-Next baseline was refused");
        next.flash_next.engram_dir = "engram";
        failures += check(why(next).find("--engram-dir") != std::string::npos, "Flash-Next accepted --engram-dir");
    }
    options.flash_next.vram_headroom_bytes = 64ULL << 20;
    failures += check(refusal(options).find("--fit-context") != std::string::npos,
                      "--vram-headroom-mib without --fit-context was not refused naming --fit-context");
    options.fit_context_floor = 32768;
    failures += check(refusal(options).empty(), "--vram-headroom-mib with --fit-context was refused");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += check_automatic_normalization();
    failures += check_flash_next_options_refused();
    failures += check_relaxed_drafting();
    failures += check_draft_context_rows();
    failures += check_fork_options_accepted();
    failures += check_scoring_decode_window();

    // Everything free but the 3 GiB default reserve is pinned.
    failures += check(resolve_host_capacity_bytes(requested(), 64 * kGiB) == 61 * kGiB,
                      "64 GiB free did not leave the 3 GiB default reserve");

    // The reserve is a setting.
    ContextCacheOptions slim_reserve      = requested();
    slim_reserve.host_cache_reserve_bytes = 512 * kMiB;
    failures += check(resolve_host_capacity_bytes(slim_reserve, 64 * kGiB) ==
                          64 * kGiB - 512 * kMiB,
                      "the configured reserve did not set the capacity");

    // A cap bounds what is pinned however much is free, after the reserve.
    ContextCacheOptions capped_request  = requested();
    capped_request.host_cache_max_bytes = 10 * kGiB;
    failures += check(resolve_host_capacity_bytes(capped_request, 64 * kGiB) == 10 * kGiB,
                      "the cap did not bound the pinned capacity");
    // A cap above the budget changes nothing.
    ContextCacheOptions loose_request  = requested();
    loose_request.host_cache_max_bytes = 100 * kGiB;
    failures += check(resolve_host_capacity_bytes(loose_request, 64 * kGiB) == 61 * kGiB,
                      "a cap above the available budget changed the sizing");
    // The reserve still applies first: a small machine is not pushed up to the cap.
    failures += check(resolve_host_capacity_bytes(capped_request, 8 * kGiB) == 5 * kGiB,
                      "an 8 GiB machine did not keep its 3 GiB reserve under the cap");
    // A cap of zero turns the host tier off.
    ContextCacheOptions zero_request  = requested();
    zero_request.host_cache_max_bytes = 0;
    failures += check(resolve_host_capacity_bytes(zero_request, 64 * kGiB) == 0,
                      "a zero cap did not leave no host cache");
    // At or under the reserve nothing is pinned.
    failures += check(resolve_host_capacity_bytes(requested(), 3 * kGiB) == 0 &&
                          resolve_host_capacity_bytes(requested(), 1 * kGiB) == 0,
                      "a host under the reserve still pinned memory");

    // A share of the machine's memory bounds the capacity however much is free: 50% of 64 GiB.
    ContextCacheOptions half_request = requested();
    half_request.host_cache_percent  = 50;
    failures += check(resolve_host_capacity_bytes(half_request, 64 * kGiB,
                                                  {.total_host_bytes = 64 * kGiB}) == 32 * kGiB,
                      "50% of a 64 GiB host did not pin 32 GiB");
    // It only lowers the budget: 100% of a busy host is the free memory less the reserve.
    ContextCacheOptions all_request = requested();
    all_request.host_cache_percent  = 100;
    failures += check(resolve_host_capacity_bytes(all_request, 20 * kGiB,
                                                  {.total_host_bytes = 64 * kGiB}) == 17 * kGiB,
                      "a share larger than what is free pinned past the reserve");
    // The percent, the cap and the free memory combine by taking the smallest.
    ContextCacheOptions both_request  = half_request;
    both_request.host_cache_max_bytes = 10 * kGiB;
    failures += check(resolve_host_capacity_bytes(both_request, 64 * kGiB,
                                                  {.total_host_bytes = 64 * kGiB}) == 10 * kGiB,
                      "the cap did not apply beneath the percent");
    bool percent_needs_total = false;
    try {
        (void)resolve_host_capacity_bytes(half_request, 64 * kGiB);
    } catch (const std::invalid_argument&) { percent_needs_total = true; }
    failures += check(percent_needs_total, "a percent was applied without the machine's total memory");
    for (const std::uint32_t bad : {0U, 101U}) {
        ContextCacheOptions out_of_range = requested();
        out_of_range.host_cache_percent  = bad;
        bool refused                     = false;
        try {
            (void)resolve_host_capacity_bytes(out_of_range, 64 * kGiB,
                                              {.total_host_bytes = 64 * kGiB});
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "an out-of-range host cache percent was accepted");
    }

    // Memory that grows after sizing and is bounded by options (the media caches) is reserved on
    // top of the base reserve: 3 + 3 GiB of 64 GiB leaves 58 GiB pinned.
    failures += check(resolve_host_capacity_bytes(requested(), 64 * kGiB,
                                                  {.extra_reserve_bytes = 3 * kGiB}) == 58 * kGiB,
                      "the extra reserve did not come out of the pinned capacity");
    // A huge extra reserve saturates instead of wrapping into a large budget.
    failures += check(resolve_host_capacity_bytes(
                          requested(), 64 * kGiB,
                          {.extra_reserve_bytes = std::numeric_limits<std::uint64_t>::max()}) == 0,
                      "an overflowing reserve wrapped into a nonzero capacity");

    bool unflagged_rejected = false;
    try {
        ContextCacheOptions plain = requested();
        plain.auto_host_cache     = false;
        (void)resolve_host_capacity_bytes(plain, 64 * kGiB);
    } catch (const std::logic_error&) { unflagged_rejected = true; }
    failures += check(unflagged_rejected, "sizing ran without auto_host_cache");
    bool explicit_rejected = false;
    try {
        ContextCacheOptions both_set    = requested();
        both_set.host_capacity_bytes    = kGiB;
        (void)resolve_host_capacity_bytes(both_set, 64 * kGiB);
    } catch (const std::invalid_argument&) { explicit_rejected = true; }
    failures += check(explicit_rejected, "sizing ran beside an explicit Host context capacity");

    failures += check_cgroup_probe();

    const auto available = ninfer::runtime::available_host_memory_bytes();
    failures += check(available.has_value() && *available > 0,
                      "the host memory probe returned nothing on this platform");
    const auto total = ninfer::runtime::total_host_memory_bytes();
    failures += check(total.has_value() && *total >= *available,
                      "the total host memory probe returned nothing, or less than is available");

    return failures;
}
