// Adapted from Infernix a3edb450 src/runtime/engine/qwen4_exp_instance.cpp (Apache-2.0).
// Modified for NInfer-3090: full RAM mode only (no SSD tier: a ledger that cannot hold every expert
// refuses); MTP speculation through the artifact's drafter (--spec mtp); image input through the
// artifact's vision tower (--vision: host-pinned, streamed per encode into lent expert frames);
// prefix reuse through NInfer's context cache with a pinned Host tier sized by the RAM ledger, an
// optional NVMe tier behind it and the Engine's context store
// (docs/maintainer/flash-next-context-cache.md); no n-gram drafts; the options NInfer's serving can
// set that this model does not support are refused with the flag to change; NInfer's startup phases.

#include "runtime/engine/qwen4_exp_instance.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/startup.h"
#include "core/vmm_arena.h"
#include "core/vram_budget.h"
#include "models/dflash2/release.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen4_exp/execution/lora.h"
#include "models/qwen4_exp/execution/vision.h"
#include "models/qwen4_exp/lora.h"
#include "models/qwen4_exp/memory_plan.h"
#include "models/qwen4_exp/program/expert_cache/expert_state.h"
#include "models/qwen4_exp/program/ngram_volume.h"
#include "models/qwen4_exp/program/nvme_tier.h"
#include "models/registry.h"
#include "runtime/engine/validate_options.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#    include <process.h>
#else
#    include <unistd.h>
#endif

namespace ninfer::runtime {
namespace {

// Planning allowance for the Program's pinned buffers (io staging, sampling words).
constexpr std::uint64_t kProgramPinnedAllowance = 256ULL << 20;
// The materializer's upload slots and direct-read bounce buffer during the load.
constexpr std::uint64_t kLoadStagingBytes = 4ULL * (64ULL << 20) + (8ULL << 20);
// Below this many expert frames most routed experts miss the VRAM cache and decode slows down
// markedly (Infernix design section 19.2).
constexpr std::uint32_t kFewFrames = 2048;
// The CLI bounds its MiB options to 1 TiB (serve_options.cpp: the planners add these to other byte
// counts, convert them to signed 64-bit and divide them into 32-bit frame counts); a caller that
// builds EngineOptions directly gets the same bound.
constexpr std::uint64_t kMaxByteOption = 1ULL << 40;
// Refusal-steering vectors (--graft) one Engine holds; each is 0.5 MiB of device memory.
constexpr std::size_t kMaxSteeringVectors = 16;
// The context cache's Host tier: 4 GiB unless --host-context-mib says otherwise (Infernix's Flash-Next
// default; about six 32K-token conversations, or many more sharing a prefix), off below 512 MiB (four
// 32K-token checkpoints' state images), sized in 64 MiB steps.
constexpr std::uint64_t kDefaultHostContextBytes = 4ULL << 30;
// The context store (planned in the RAM ledger): its writer's budget when none is given, the store's
// chunk, the slabs an image stream reads per tier call (checkpoint_image.cpp), and its header's bytes
// per context token held while a session is streamed.
constexpr std::uint64_t kDefaultStoreBufferBytes   = 2ULL << 30;
constexpr std::uint64_t kStoreChunkBytes           = 32ULL << 20;
constexpr std::uint32_t kStreamSlabsPerTransfer    = 64;
constexpr std::uint64_t kStoreHeaderBytesPerToken  = 48;
constexpr std::uint64_t kMinimumHostContextBytes = 512ULL << 20;
constexpr std::uint64_t kHostContextGranule      = 64ULL << 20;
// The context cache's NVMe tier: its pinned bounce buffer (both halves), and the share of the
// volume's free space it may take at most.
constexpr std::uint64_t kNvmeBounceBytes      = 128ULL << 20;
// An NVMe tier smaller than this is not worth opening: plan_nvme_tier declines it, so checkpoints stay in
// RAM and neither the bounce buffer nor the tier is ever allocated.
constexpr std::uint64_t kMinimumNvmeTierBytes = kMinimumHostContextBytes;
constexpr std::uint64_t kNvmeFreeSpaceDivisor = 2;

unsigned long long mib(std::uint64_t bytes) { return static_cast<unsigned long long>(bytes >> 20); }

// The tag on report()'s lines: Flash-Next's until the artifact's config is read, then its model's.
std::string report_tag = "qwen3.8-flash-next";

void report(const std::string& text) {
    std::fprintf(stderr, "[%s] %s\n", report_tag.c_str(), text.c_str());
    std::fflush(stderr);
}

unsigned long process_id() noexcept {
#ifdef _WIN32
    return static_cast<unsigned long>(_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

// The NVMe tier's file and size: in --context-nvme-dir (else beside the artifact), named for the
// artifact and this process, at most half the volume's free space. Zero bytes: no NVMe tier.
struct PlannedNvmeTier {
    std::filesystem::path path;
    std::uint64_t bytes = 0;                                         // 0: no tier
    models::qwen4_exp::NvmeTierIssue issue = models::qwen4_exp::NvmeTierIssue::None; // why a configured one is 0
    std::string detail;
};

PlannedNvmeTier plan_nvme_tier(const EngineOptions& options) {
    const auto& next = options.flash_next;
    if (!options.context_cache.enabled || next.context_nvme_bytes == 0) { return {}; }
    const std::filesystem::path artifact = std::filesystem::absolute(options.artifact_path);
    const std::filesystem::path dir      = next.context_nvme_dir.empty() ? artifact.parent_path() : next.context_nvme_dir;
    std::error_code error;
    if (!std::filesystem::is_directory(dir, error)) {
        throw std::invalid_argument("Qwen3.8-Flash-Next: --context-nvme-dir is not a directory: " + dir.string());
    }
    std::uint64_t bytes = next.context_nvme_bytes;
    const auto space    = std::filesystem::space(dir, error);
    if (error) {
        // Without the free space there is no cap to apply, and an uncapped scratch file could fill the volume.
        report("context cache: no NVMe tier: the free space on " + dir.string() + " could not be read (" + error.message() +
               "); checkpoints stay in RAM only");
        return {.issue = models::qwen4_exp::NvmeTierIssue::FreeSpaceUnreadable, .detail = dir.string() + ": " + error.message()};
    }
    if (space.available / kNvmeFreeSpaceDivisor < bytes) {
        bytes = space.available / kNvmeFreeSpaceDivisor;
        report("context cache: NVMe tier capped at " + std::to_string(mib(bytes)) + " MiB (asked " +
               std::to_string(mib(next.context_nvme_bytes)) + "), half the free space on " + dir.string());
    }
    if (bytes < kMinimumNvmeTierBytes) {
        // Too small to open: the ledger would charge nothing for it, so none may be built.
        report("context cache: no NVMe tier: " + std::to_string(mib(bytes)) + " MiB is below the " +
               std::to_string(mib(kMinimumNvmeTierBytes)) + " MiB minimum; checkpoints stay in RAM only");
        return {.issue  = models::qwen4_exp::NvmeTierIssue::BelowMinimum,
                .detail = std::to_string(mib(bytes)) + " MiB, minimum " + std::to_string(mib(kMinimumNvmeTierBytes)) + " MiB"};
    }
    return {.path = dir / (artifact.filename().string() + ".context-" + std::to_string(process_id()) + ".tier"), .bytes = bytes};
}

// What this release of the model serves: one request at a time by default, two lanes on request (text, or text and images with
// --vision), plain or MTP decode, INT8 KV, prefix reuse from a Host and NVMe context cache that the
// context store can persist. Every option
// a user can set otherwise is refused with what to change.
void validate(const EngineOptions& options) {
    // Checked before the artifact is read, so the message names its file (Qwen3.8-Flash-Next or a Qwen4).
    const auto refuse = [&options](const std::string& why) {
        throw std::invalid_argument(std::filesystem::path(options.artifact_path).filename().string() + ": " + why);
    };
    validate_engine_options(options);
    if (options.progress_anchor_tokens != 0) {
        refuse("does not support progress anchors: remove --progress-anchor-tokens");
    }
    if (options.purpose != EnginePurpose::Generation) {
        refuse("serves generation only (perplexity scoring is not available for this model yet)");
    }
    if (options.max_concurrency < 1 || options.max_concurrency > 8) {
        refuse("serves 1 to 8 requests at once: use --max-concurrency 1..8");
    }
    if (options.kv_cache != KvCacheStorage::Int8Group64) { refuse("its attention cache is INT8: use --kv-dtype int8"); }
    const auto& spec = options.speculative;
    // --spec dflash2 --draft-model DIR: a DFlash2 drafter beside MTP (models/qwen4_exp/program/dflash2_drafter.h); its
    // rounds verify through MTP's, which drafts whenever DFlash2 does not, so every MTP option applies to it too.
    const bool dflash2 = spec.backend == SpeculativeBackend::DFlash2 && !spec.draft_model.empty();
    const bool uses_mtp = spec.backend == SpeculativeBackend::Mtp || dflash2;
    if (spec.backend != SpeculativeBackend::None && !uses_mtp) {
        refuse("drafts with its MTP drafter, or a DFlash2 drafter beside it: use --spec mtp or --spec dflash2 --draft-model DIR");
    }
    if (dflash2 && options.max_concurrency != 1) {
        refuse("drafts with DFlash2 for one request at a time: use --max-concurrency 1 (or --spec mtp for two lanes)");
    }
    // Copy rounds need the MTP verification (--spec mtp, or DFlash2 beside it). With several lanes they run as
    // MTP's own drafts do: in the round of a row that decodes alone (Program::try_speculate); rows that decode
    // together take the batched rounds, which copy nothing.
    if (spec.ngram_draft_tokens != 0 && !uses_mtp) {
        refuse("drafts n-gram copies beside its MTP or DFlash2 drafter: use --spec mtp or --spec dflash2, or "
               "remove --ngram-draft-tokens");
    }
    if (spec.ngram_draft_tokens != 0 && (spec.ngram_min_match < 4 || spec.ngram_min_match > 64)) {
        refuse("takes --ngram-min-match in [4,64] (the CLI's range)");
    }
    if (spec.adaptive_draft_tokens != 0) {
        refuse("has no adaptive draft window: remove --adaptive-draft-tokens");
    }
    if (mtp_batch_drafts_requested(spec)) {
        // It takes at most two lanes, and two already cost more than one (docs/tesla-v100.md).
        refuse("has no per-batch-width MTP drafts: remove --mtp-batch-drafts");
    }
    if (options.draft_context_rows != 0) {
        refuse("drafts with its full output head, so every token can already be drafted: remove "
               "--draft-context-rows");
    }
    if (uses_mtp) {
        if (spec.draft_tokens < 1 || spec.draft_tokens > 7) {
            refuse("verifies at most 7 drafts per round: use --draft-tokens 1..7");
        }
    } else {
        // Plain decode: no speculative field may be set, so a direct EngineOptions caller cannot
        // set draft_tokens or proposal_head with the backend off and silently get plain decode.
        const SpeculativeOptions no_speculation{};
        if (spec.draft_tokens != no_speculation.draft_tokens ||
            spec.proposal_head != no_speculation.proposal_head ||
            spec.ngram_min_match != no_speculation.ngram_min_match) {
            refuse("sets a speculative option without --spec mtp: remove --draft-tokens and the other "
                   "speculative flags");
        }
    }
    if (options.kv_capacity.mode == KvCapacityMode::Automatic) {
        refuse("sizes its KV pool itself from free VRAM (it grows and shrinks per request): remove "
               "--kv-capacity auto");
    }
    if (options.kv_capacity.explicit_tokens != options.max_context) {
        refuse("sizes its KV pool from --max-context, so --kv-capacity must equal it (pass the same value to "
               "both)");
    }
    if (options.fit_context_floor != 0) {
        refuse("has no context fit (its KV grows per request): remove --fit-context");
    }
    const auto& next = options.flash_next;
    if (next.mtp_constrained.value_or(false) && !uses_mtp) {
        refuse("--mtp-constrained keeps MTP speculation on for constrained requests and needs --spec mtp: add "
               "--spec mtp or remove --mtp-constrained");
    }
    if (next.mtp_draft_vocab != "auto" && !uses_mtp) {
        refuse("--mtp-draft-vocab chooses the MTP drafter's head and needs --spec mtp: add --spec mtp or remove "
               "--mtp-draft-vocab");
    }
    if (next.mtp_joint_acceptance && !uses_mtp) {
        refuse("--mtp-joint-acceptance chooses how many MTP drafts a round verifies and needs --spec mtp: add "
               "--spec mtp or remove --mtp-joint-acceptance");
    }
    if (next.mtp_joint_acceptance && next.mtp_fixed_drafts) {
        refuse("--mtp-joint-acceptance chooses how many MTP drafts each round verifies and --mtp-fixed "
               "(mtp_fixed_drafts) always verifies --draft-tokens: use one of them");
    }
    if (next.mtp_staged_drafts && !next.mtp_joint_acceptance) {
        refuse("--mtp-staged-drafts stops drafting by the joint-acceptance window and needs "
               "--mtp-joint-acceptance: add --mtp-joint-acceptance or remove --mtp-staged-drafts");
    }
    if (next.mtp_rows_verify && !next.mtp_joint_acceptance) {
        refuse("--mtp-rows-verify batches draft-and-verify across lanes under the same joint-acceptance "
               "window and needs --mtp-joint-acceptance: add --mtp-joint-acceptance or remove "
               "--mtp-rows-verify");
    }
    if (!next.engram_dir.empty()) {
        refuse("--engram-dir is read by DeepSeek-V4.1-Flash only; this model has no Engram tables: remove --engram-dir");
    }
    if (next.moe_gate_up_registers && !next.moe_precast_input) {
        refuse("--moe-gate-up-registers reads the input that --moe-precast-input casts once per call and needs it: "
               "add --moe-precast-input or remove --moe-gate-up-registers");
    }
    if (next.hc_fused_read && !next.hc_int8) {
        refuse("--hc-fused-read reads the int8 mixer copies that --hc-int8 makes and needs it: add --hc-int8 or "
               "remove --hc-fused-read");
    }
    if (next.cpu_verify_misses && !uses_mtp) {
        refuse("--cpu-verify-misses computes MTP verification rounds' misses on the CPU and needs --spec mtp: add "
               "--spec mtp or remove --cpu-verify-misses");
    }
    if (next.cpu_verify_workers < 1 || next.cpu_verify_workers > 64) { refuse("--cpu-verify-workers must be in [1, 64]"); }
    if (next.prefill_cpu_share.den < 1 || next.prefill_cpu_share.den > 32767 ||
        next.prefill_cpu_share.num > next.prefill_cpu_share.den) {
        refuse("--prefill-cpu-share must be a fraction in [0, 1] (denominator 1..32767)");
    }
    if (next.gdn_async_commit && !uses_mtp) {
        refuse("--gdn-async-commit folds MTP verification commits on a side stream and needs --spec mtp: add "
               "--spec mtp or remove --gdn-async-commit");
    }
    if (next.ngram_prefetch && !uses_mtp) {
        refuse("--ngram-prefetch reads the anchor column's n-gram rows while the MTP drafter runs and needs "
               "--spec mtp: add --spec mtp or remove --ngram-prefetch");
    }
    if (next.ram_headroom_bytes > kMaxByteOption ||
        (next.vram_headroom_bytes && *next.vram_headroom_bytes > kMaxByteOption) ||
        (next.expert_cache_bytes && *next.expert_cache_bytes > kMaxByteOption)) {
        refuse("a memory option is out of range: --vram-headroom-mib, --ram-headroom-mib and "
               "--expert-cache-mib are at most 1048576");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        refuse("images need room for their decoded pixels: set a nonzero media live-byte budget");
    }
    // --graft NAME=PATH names a refusal-steering vector (a GGUF control vector, models/qwen4_exp/
    // steering.h), not a prompt: the model has no hidden prompts.
    if (options.grafts.size() > kMaxSteeringVectors) {
        refuse("holds at most " + std::to_string(kMaxSteeringVectors) + " --graft steering vectors");
    }
    for (std::size_t i = 0; i < options.grafts.size(); ++i) {
        if (options.grafts[i].name.empty()) {
            refuse("has a --graft vector with no name (an empty request graft means none)");
        }
        for (std::size_t j = i + 1; j < options.grafts.size(); ++j) {
            if (options.grafts[i].name == options.grafts[j].name) {
                refuse("has two --graft vectors named '" + options.grafts[i].name + "'");
            }
        }
    }
    // --lora NAME=DIR: PEFT adapters on the mixer outputs and the shared expert (models/qwen4_exp/
    // lora.h), selected per request.
    if (options.loras.size() > models::qwen4_exp::execution::kMaxLoraAdapters) {
        refuse("holds at most " + std::to_string(models::qwen4_exp::execution::kMaxLoraAdapters) +
               " --lora adapters");
    }
    for (std::size_t i = 0; i < options.loras.size(); ++i) {
        if (options.loras[i].name.empty()) { refuse("has a --lora adapter with no name (an empty request lora means none)"); }
        for (std::size_t j = i + 1; j < options.loras.size(); ++j) {
            if (options.loras[i].name == options.loras[j].name) {
                refuse("has two --lora adapters named '" + options.loras[i].name + "'");
            }
        }
    }
    // A single --devices entry selects the card (Engine builds its DeviceContext from it), so it is
    // honored; more than one entry, or per-stage layer counts, would need pipeline stages.
    if (options.devices.size() > 1) { refuse("runs on one GPU: pass a single id to --devices"); }
    if (!options.stage_layers.empty()) { refuse("runs on one GPU with no pipeline stages: remove --stage-layers"); }
    if (options.flash_next.context_nvme_bytes > kMaxByteOption) { refuse("--context-nvme-mib is at most 1048576"); }
    if (options.prefill_schedule.yield_remaining_ms != 0) {
        refuse("does not pause a prefill for the queue: remove --yield-long-prefill-ms");
    }
    if (options.context_cache.host_pause_reserve_bytes != 0) {
        refuse("does not pause a request into the Host: remove --host-pause-reserve-mib");
    }
    if (options.prefill_schedule.layer_slices > 1) {
        refuse("runs its layers in its own routed calls and does not slice them: remove --prefill-layer-slices");
    }
    if (options.prefill_schedule.stall_budget_ms != 0) {
        refuse("sizes its own prefill calls and ignores a stall budget: remove --prefill-stall-budget-ms");
    }
    if (options.lossy_prefill.enabled()) {
        refuse("has no lossy long-prompt prefill: remove --lossy-prefill-min-tokens");
    }
    if (options.context_cache.auto_host_cache) {
        refuse("sizes its context cache's Host tier from its own RAM ledger: remove --auto-host-cache (set the size with "
               "--host-context-mib, or 0 to turn prefix reuse off)");
    }
    if (options.lm_head_q4 || options.lm_head_q6 || options.embedding_q4 || options.embedding_q6 ||
        options.mtp_experts_q4 || options.mlp_a8_decode ||
        options.prefill_cublas != ninfer::kPrefillCublasDefault || options.gdn_state_fp16 || !options.prefill_a8 ||
        !options.prefill_cublas_projections) {
        refuse("its weights are the GGUF's, stored exactly: remove the load-time weight flags (--lm-head-q4/q6, "
               "--embedding-q4/q6, --mtp-experts-q4, --mlp-a8-decode, --prefill-cublas, --gdn-state-fp16, "
               "--no-prefill-a8, --no-prefill-cublas-projections)");
    }
    if (options.numeric_tripwire.enabled) {
        refuse("has no numeric tripwire probes: remove --numeric-tripwire");
    }
}

} // namespace

void validate_qwen4_exp_options(const EngineOptions& options) { validate(options); }

bool artifact_is_qwen4_exp(const std::filesystem::path& artifact) noexcept {
    try {
        const artifact::Reader reader(artifact);
        return models::qwen4_exp::is_qwen4_exp(reader);
    } catch (...) {
        return false;
    }
}

namespace {

std::vector<std::string> graft_names(const std::vector<GraftSource>& grafts) {
    std::vector<std::string> names;
    for (const GraftSource& graft : grafts) { names.push_back(graft.name); }
    return names;
}

std::vector<std::string> lora_names(const std::vector<LoraSource>& loras) {
    std::vector<std::string> names;
    names.reserve(loras.size());
    for (const LoraSource& source : loras) { names.push_back(source.name); }
    return names;
}

// The most merged tokens of one image the frontend lets through (it downscales larger ones):
// --vision-max-merged, and with --partial-ram-residency no more than one encode in the Program's image
// buffer holds (models::qwen4_exp::kPartialVisionArenaBytes).
std::uint32_t vision_item_tokens(const models::qwen4_exp::Model& model,
                                 const models::qwen4_exp::execution::Parameters& parameters, const EngineOptions& options) {
    const std::uint32_t asked = options.vision_max_merged_tokens;
    if (!options.flash_next.partial_ram_residency || !model.vision_config() || !model.vision_layout() || !parameters.vision) {
        return asked;
    }
    constexpr std::uint32_t kLargest = 16384; // --vision-max-merged's ceiling
    const std::uint32_t cap          = asked == 0 ? kLargest : asked;
    const std::uint32_t fits         = models::qwen4_exp::execution::vision_arena_item_tokens(
        *model.vision_config(), *parameters.vision, *model.vision_layout(), models::qwen4_exp::kPartialVisionArenaBytes, cap);
    if (fits < 64) {
        throw std::runtime_error(models::qwen4_exp::model_label(model.config()) + ": the " +
                                 std::to_string(models::qwen4_exp::kPartialVisionArenaBytes >> 20) +
                                 " MiB image buffer of --partial-ram-residency cannot encode even a small image with "
                                 "this vision tower: remove --vision or --partial-ram-residency");
    }
    if (fits < cap) {
        char line[320];
        std::snprintf(line, sizeof(line),
                      "images: encoded in a %llu MiB buffer of their own (--partial-ram-residency lends no expert "
                      "frames); an image above %u merged tokens (about %.1f megapixels) is downscaled to fit",
                      static_cast<unsigned long long>(models::qwen4_exp::kPartialVisionArenaBytes >> 20), fits,
                      static_cast<double>(fits) * 1024.0 / 1e6);
        report(line);
    }
    return std::min(fits, cap);
}

} // namespace

Qwen4ExpInstance::Qwen4ExpInstance(std::unique_ptr<models::qwen4_exp::Model> source, const EngineOptions& options)
    : model(std::move(source)), parameters(*model),
      frontend(models::qwen3_5::make_frontend(model->resources(),
                                              {.chat_template_path       = options.chat_template_path,
                                               .grammar_cache_bytes      = options.grammar_cache_bytes,
                                               .architecture             = models::Architecture::Qwen4Exp,
                                               .vision_enabled           = model->vision().has_value(),
                                               .max_context              = options.max_context,
                                               .media_cache_bytes        = options.media_cache_bytes,
                                               .media_live_bytes         = options.media_live_bytes,
                                               .media_preprocess_threads = options.media_preprocess_threads,
                                               .vision_max_merged_tokens = vision_item_tokens(*model, parameters, options),
                                               .steering_names           = graft_names(options.grafts),
                                               .lora_names               = lora_names(options.loras),
                                               // --ngram-draft-tokens: the copy index over each prompt and the
                                               // de-numbered runs of its tool results, built while preparing.
                                               .ngram_index = options.speculative.ngram_draft_tokens != 0})),
      capacity(options.max_context) {}

Qwen4ExpInstance::~Qwen4ExpInstance() = default;

ConstructedQwen4Exp construct_qwen4_exp(const EngineOptions& options, DeviceContext& device) {
    validate_qwen4_exp_options(options);
    const auto start = std::chrono::steady_clock::now();
    const auto& next = options.flash_next;
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path);
    if (!models::qwen4_exp::is_qwen4_exp(reader)) { throw std::invalid_argument("artifact is not Qwen4ExpForCausalLM"); }
    inspect.complete();
    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    // The drafter (its own QSA layer and 512 device-resident Q2_0 experts, ~0.86 GiB) loads only for
    // --spec mtp; the proposal-head choice is moot: it drafts with the text head.
    const bool dflash2 = options.speculative.backend == SpeculativeBackend::DFlash2 && !options.speculative.draft_model.empty();
    const bool mtp     = options.speculative.backend == SpeculativeBackend::Mtp || dflash2; // DFlash2 verifies through MTP's rounds
    // The vision tower (0.84 GiB, pinned beside the experts) loads only for --vision.
    const bool vision = options.enable_vision;
    if (vision && !models::qwen4_exp::has_vision(reader)) {
        throw std::invalid_argument(std::filesystem::path(options.artifact_path).filename().string() +
                                    ": this artifact has no vision tower: convert it with --mmproj to use --vision, "
                                    "or remove --vision");
    }
    // --hot-embedding-rows: the token embedding is pinned whole (beside the banks) and only its first
    // rows get a device copy.
    // --partial-ram-residency: the text banks stay in the artifact; the Program reads them into its
    // frames and RAM slots.
    const bool partial = next.partial_ram_residency;
    auto plan      = models::qwen4_exp::plan_load(reader, mtp, vision, next.hot_embedding_rows != 0, partial);
    // The n-gram volume's header decides the table's row format: the artifact's, or the same rows
    // re-encoded (a BF16 volume for an artifact converted with Q8_0 rows). A missing volume is left
    // to the Program, which reports it.
    if (plan.config().ple) {
        const auto volume   = !next.ngram_volume_path.empty()
                                  ? std::filesystem::path(next.ngram_volume_path)
                                  : models::qwen4_exp::default_ngram_volume(options.artifact_path);
        const QType bound   = plan.config().ple->table.format;
        if (std::filesystem::exists(volume)) { plan.adopt_ngram_volume(volume); }
        const QType adopted = plan.config().ple->table.format;
        if (adopted != bound) {
            report("n-gram table: the volume holds the artifact's rows as " +
                   std::string(artifact::format_name(adopted)) + " (the artifact's are " +
                   std::string(artifact::format_name(bound)) + ")");
        }
    }
    binding.complete();
    const auto& config = plan.config();
    report_tag         = models::qwen4_exp::log_tag(config);
    // The refusal-steering vectors (--graft): read and checked before anything is pinned or loaded.
    std::vector<std::shared_ptr<const models::qwen4_exp::SteeringVector>> steering;
    for (const GraftSource& source : options.grafts) {
        steering.push_back(std::make_shared<const models::qwen4_exp::SteeringVector>(
            models::qwen4_exp::load_steering_vector(source, static_cast<std::int32_t>(config.hidden_size),
                                                    static_cast<std::int32_t>(config.num_hidden_layers))));
    }
    // The LoRA adapters (--lora): read and checked before anything is pinned or loaded.
    std::vector<std::shared_ptr<const models::qwen4_exp::LoraAdapter>> loras;
    for (const LoraSource& source : options.loras) {
        loras.push_back(std::make_shared<const models::qwen4_exp::LoraAdapter>(
            models::qwen4_exp::load_lora_adapter(source, config)));
    }
    const auto hot_embedding = models::qwen4_exp::plan_hot_embedding(config.vocab_size, config.hidden_size,
                                                                     next.hot_embedding_rows,
                                                                     plan.token_embedding_format());

    // The Program's options (the context cache's Host tier is set once the RAM ledger sized it).
    models::qwen4_exp::ProgramOptions program_options;
    program_options.steering        = steering;
    program_options.loras           = loras;
    program_options.device          = device.device;
    program_options.max_context     = options.max_context;
    program_options.max_concurrency = options.max_concurrency;
    program_options.prefill_chunk   = options.prefill_chunk;
    program_options.use_cuda_graph  = options.use_cuda_graph;
    program_options.vram_headroom   = next.vram_headroom_bytes;
    program_options.expert_cache_bytes = next.expert_cache_bytes;
    program_options.kv_base_tokens  = next.kv_base_tokens;
    program_options.mtp_draft_tokens = mtp ? options.speculative.draft_tokens : 0;
    program_options.ngram_draft_tokens = mtp ? options.speculative.ngram_draft_tokens : 0;
    program_options.ngram_min_match    = options.speculative.ngram_min_match;
    program_options.mtp_width_cost   = next.mtp_width_cost;
    program_options.mtp_fixed_drafts = next.mtp_fixed_drafts;
    program_options.mtp_constrained  = mtp && next.mtp_constrained.value_or(true);
    program_options.mtp_joint_acceptance = next.mtp_joint_acceptance;
    program_options.mtp_rows_verify      = next.mtp_rows_verify;
    program_options.mtp_staged_drafts    = next.mtp_staged_drafts;
    if (dflash2) {
        // The release, read once (the drafter's device forms are built with the Program).
        program_options.dflash2       = models::dflash2::Release::load(
            options.speculative.draft_model, {config.hidden_size, config.vocab_size, config.vocab_size});
        program_options.dflash2_min_p = options.speculative.draft_min_p;
        report("dflash2: " + program_options.dflash2->source() + ", up to " + std::to_string(options.speculative.draft_tokens) +
               " drafts a round, kept while their joint probability is at least " + std::to_string(options.speculative.draft_min_p).substr(0, 4));
    }
    if (mtp) {
        // --mtp-draft-vocab: an explicit file on any card; "tokenizer" the list derived from the
        // artifact's tokenizer (tokenizer_draft_vocab) on any card; "auto" (the default) that list where
        // it was measured: Qwen4-35B-A3B on every card (the RTX 3090 with UD-Q4_K_XL, 200.3 -> 212.2 tok/s,
        // the draft step's full-head read being the cost it removes) and the other models on a Tesla V100
        // (sm_70) only, so Flash-Next on an RTX 3090 keeps the full head; off: the full head. A list file
        // (such as the Basalt one scripts/download-model.sh fetches on request) is read only when named by
        // its path.
        std::filesystem::path vocab;
        std::string source;
        const auto public_tokens = static_cast<std::int32_t>(plan.resources().public_token_count);
        const bool auto_measured = device.compute_capability() == 70 || models::qwen4_exp::model_label(config) == "Qwen4-35B-A3B";
        const bool from_tokenizer = next.mtp_draft_vocab == "tokenizer" || (next.mtp_draft_vocab == "auto" && auto_measured);
        if (from_tokenizer) {
            const auto& tokenizer = *plan.resources().tokenizer;
            const auto added      = tokenizer.added_token_ids();
            program_options.mtp_draft_vocab = std::make_shared<const std::vector<std::int32_t>>(
                models::qwen4_exp::tokenizer_draft_vocab(
                    public_tokens, [&](std::int32_t id) { return tokenizer.decode_token_bytes(id); }, added));
            source = "the tokenizer";
        } else if (next.mtp_draft_vocab != "auto" && next.mtp_draft_vocab != "off") {
            vocab = next.mtp_draft_vocab;
            program_options.mtp_draft_vocab = std::make_shared<const std::vector<std::int32_t>>(
                models::qwen4_exp::load_draft_vocab(vocab, public_tokens));
            source = vocab.string();
        }
        if (program_options.mtp_draft_vocab) {
            const GgmlBlock block = ggml_block(plan.output_head_format());
            program_options.mtp_draft_head_row_bytes =
                static_cast<std::uint64_t>(config.hidden_size) / block.values * block.bytes;
            const char* dflash2_q8_head_env = std::getenv("NINFER_DFLASH2_DRAFT_HEAD_Q8");
            const bool keep_q8_draft_head =
                dflash2_q8_head_env != nullptr && std::strcmp(dflash2_q8_head_env, "1") == 0;
            program_options.mtp_draft_head_iq4 =
                !keep_q8_draft_head && plan.output_head_format() == QType::GGML_Q8_0 && config.hidden_size % 256 == 0;
            const std::uint64_t stored = program_options.mtp_draft_head_iq4
                                             ? static_cast<std::uint64_t>(config.hidden_size) / 256 * 136
                                             : program_options.mtp_draft_head_row_bytes;
            report("MTP draft vocabulary: " + std::to_string(program_options.mtp_draft_vocab->size()) + " of " +
                   std::to_string(public_tokens) + " tokens from " + source + " (" +
                   std::to_string(mib(program_options.mtp_draft_vocab->size() * stored)) + " MiB of head rows in VRAM" +
                   (program_options.mtp_draft_head_iq4 ? ", requantized to IQ4_XS)" : ", exact Q8_0)"));
        }
    }
    program_options.relaxed_drafting     = options.relaxed_drafting.has_value();
    program_options.ngram_prefetch       = next.ngram_prefetch;
    program_options.vision           = vision;
    program_options.context_bounce_bytes = kNvmeBounceBytes;
    program_options.ngram_keepalive_ms = next.ngram_keepalive_ms;
    program_options.shared_expert_stream = next.shared_expert_stream;
    program_options.hot_embedding_rows   = next.hot_embedding_rows;
    program_options.hot_embedding_format = plan.token_embedding_format();
    program_options.gdn_head_map         = next.gdn_head_map;
    // The register gate/up kernel (and the precast input it reads) is on by default for the routed models: Qwen4-35B-A3B's
    // [E, 2048, 512] experts and Flash-Next's [E, 2560, 640]. The same output bit for bit; faster on the RTX 3090
    // (Qwen4 UD-IQ4_XS +1.3-3.3%, UD-Q4_K_XL neutral; Flash-Next +2.49%), neutral on the Tesla V100 for Flash-Next
    // (Qwen4 there not measured).
    const bool registers_default =
        config.moe.has_value() &&
        ((config.hidden_size == 2048 && config.moe->intermediate == 512) ||
         (config.hidden_size == 2560 && config.moe->intermediate == 640));
    program_options.moe_precast_input     = next.moe_precast_input || registers_default;
    program_options.moe_gate_up_registers = next.moe_gate_up_registers || registers_default;
    program_options.moe_fused_route       = next.moe_fused_route;
    program_options.cpu_verify_misses     = next.cpu_verify_misses;
    program_options.cpu_verify_workers    = next.cpu_verify_workers;
    program_options.prefill_cpu_share_num = next.prefill_cpu_share.num;
    program_options.prefill_cpu_share_den = next.prefill_cpu_share.den;
    program_options.prefill_cpu_all_columns = next.prefill_cpu_all_columns;
    program_options.prefill_cpu_max_columns = next.prefill_cpu_max_columns;
    program_options.gdn_async_commit      = next.gdn_async_commit;
    // Qwen4-35B-A3B (hidden size 2048, routed experts) reads its mixers from int8 copies through the fused read by
    // default on sm_80 and newer when the expert cache still holds 95% of the experts beside the copies (the Program checks:
    // ProgramOptions::hc_int8_auto); --no-hc-int8 keeps BF16, --hc-int8 makes them regardless. The Tesla V100 keeps its
    // sm_70 mixer, and every other model reads int8 only when asked.
    const bool hc_int8_default = !next.no_hc_int8 && device.compute_capability() >= 80 && config.hidden_size == 2048 &&
                                 config.moe.has_value();
    program_options.hc_int8               = next.hc_int8 || hc_int8_default;
    program_options.hc_fused_read         = next.hc_fused_read || hc_int8_default;
    program_options.hc_int8_auto          = hc_int8_default && !next.hc_int8;
    program_options.ngram_flag_wait       = next.ngram_flag_wait;
    program_options.ggml_decode_mma       = next.ggml_decode_mma;
    program_options.partial_ram_residency = partial;
    program_options.artifact_path         = options.artifact_path;
    // The PLE layer's n-gram volume; a model without a PLE layer reads none (and the Program refuses
    // a --ngram-volume given for one).
    program_options.ngram_volume    = !next.ngram_volume_path.empty() ? next.ngram_volume_path
                                      : config.ple ? models::qwen4_exp::default_ngram_volume(options.artifact_path)
                                                   : std::filesystem::path{};
    if (!config.moe) {
        // A dense model has no expert cache, so no expert state to restore or save.
        if (!next.expert_state_path.empty() || !next.default_expert_state_path.empty()) {
            throw std::invalid_argument("Qwen4Exp: --expert-state and --default-expert-state restore the expert "
                                        "cache, which this dense model does not have: remove them");
        }
    } else {
        // The state belongs to the artifact: its experts and their records. --no-expert-state
        // leaves every path empty, the shipped default included.
        const auto files = models::qwen4_exp::expert_cache::resolve_expert_state_files(
            next.save_expert_state, options.artifact_path, next.expert_state_path, next.default_expert_state_path,
            artifact::artifact_id_hex(reader.artifact_id()));
        program_options.expert_state                   = files.primary;
        program_options.expert_state_identity          = files.primary_identity;
        program_options.default_expert_state           = files.fallback;
        program_options.default_expert_state_identity  = files.fallback_identity;
    }

    // The VRAM check, before the weights are read: the dense weights, the Program's fixed
    // allocations, the reserve for graph executables and the display headroom must leave room for
    // the expert cache. With --partial-ram-residency it runs before the RAM ledger, whose expert
    // slots depend on how many experts the frames hold; otherwise after it, as before.
    models::qwen4_exp::ProgramDevicePlan device_plan;
    const std::uint64_t dense = plan.device_bytes();
    std::unique_ptr<VramBudgetSource> vram;
    std::optional<VramSnapshot> before;
    models::qwen4_exp::VramSizing check;
    const auto check_vram = [&] {
        device_plan = models::qwen4_exp::Program::plan_device(program_options, config,
                                                              plan.resources().public_token_count,
                                                              plan.expert_record_strides());
        if (hot_embedding.table != 0) {
            report("token embedding: " + std::to_string(next.hot_embedding_rows) + " of " +
                   std::to_string(config.vocab_size) + " rows in VRAM (" + std::to_string(mib(hot_embedding.hot)) +
                   " MiB), the rest read from pinned RAM (" + std::to_string(mib(hot_embedding.table)) +
                   " MiB pinned): " + std::to_string(mib(hot_embedding.table - hot_embedding.hot)) +
                   " MiB more VRAM for the expert cache");
        }
        vram   = open_vram_budget_source(device.device);
        before = vram->query();
        models::qwen4_exp::VramDemand check_demand;
        check_demand.headroom    = next.vram_headroom_bytes;
        // The same condition the Program sizes with (program.cpp: residency_->elastic() && vram_monitor
        // && !partial_ram_residency; the expert arena exists exactly when the VMM path is supported),
        // so the display headroom here is the 512 MiB elastic default and not the 1 GiB fixed one.
        check_demand.elastic     = VmmArena::supported(device.device) && program_options.vram_monitor && !partial;
        check_demand.graphs      = device_plan.graph_bound;
        check_demand.fixed       = dense + device_plan.fixed_bytes();
        check_demand.frame_bytes = device_plan.expert_record_stride;
        check_demand.max_frames  = device_plan.max_frames;
        check                    = models::qwen4_exp::size_expert_frames(*before, check_demand);
        if (check.frame_bytes < 0) {
            throw std::runtime_error(
                models::qwen4_exp::model_label(config) + " does not fit in device memory: " + std::to_string(mib(before->device_free)) +
                " MiB free; dense weights " + std::to_string(mib(dense)) + " MiB, KV " + std::to_string(mib(device_plan.kv)) +
                ", workspace " + std::to_string(mib(device_plan.workspace)) + ", expert staging " +
                std::to_string(mib(device_plan.staging)) + " (" + check.describe() +
                "). Lower --max-context or --prefill-chunk, or free VRAM");
        }
        // A model with fewer routed experts than kFewFrames (Qwen4-35B-A3B's 10240 do not, a
        // synthetic test model's do) is warned about only when VRAM, not its size, limits the cache.
        const std::uint64_t routed = config.moe ? std::uint64_t{config.moe->experts} * config.num_hidden_layers : 0;
        if (config.moe && check.frames < kFewFrames && check.frames < routed * 95 / 100) {
            report("decode will be slow: only " + std::to_string(check.frames) + " expert frames fit in VRAM (" +
                   std::to_string(kFewFrames) + " or more recommended); lower --max-context, or free VRAM");
        }
    };
    if (partial) {
        // This sizing runs before the RAM ledger settles the context cache, and the device plan it reads counts a
        // lane's endpoint staging (a 63 MiB state image a lane, for a Host tier) only once the cache has a size:
        // the frames planned here were then 26 a lane more than the Program's expert cache would hold. The 209
        // spare frames hid that up to seven lanes; at eight the start failed ("planned 9845 experts in VRAM but
        // the expert cache holds 9838", on v54 as well). Planned with the staging whenever the cache is on: a
        // cache that ends without it (an NVMe tier, or no room in RAM) only leaves a few more free frames, which
        // fill in the background.
        const std::uint64_t cache_bytes = program_options.context_cache_bytes;
        const std::uint64_t nvme_bytes  = program_options.context_nvme_bytes;
        if (options.context_cache.enabled) {
            program_options.context_cache_bytes = std::max<std::uint64_t>(cache_bytes, 1);
            program_options.context_nvme_bytes  = 0;
        }
        check_vram();
        program_options.context_cache_bytes = cache_bytes;
        program_options.context_nvme_bytes  = nvme_bytes;
    }

    // The RAM ledger: every expert (and the vision tower) is pinned, beside a reserve for Windows and
    // every other planned allocation, before anything is pinned or read.
    models::qwen4_exp::HostMemoryDemand demand;
    demand.reserve             = next.ram_headroom_bytes;
    demand.lock_limit_advisory = next.allow_unlocked_host_memory;
    demand.model               = models::qwen4_exp::model_label(config);
    const std::uint64_t plan_pinned = plan.pinned_bytes();
    models::qwen4_exp::plan_pinned_weights(demand, plan_pinned, hot_embedding);
    demand.later_pinned = kProgramPinnedAllowance;
    std::uint64_t cpu_misses_pageable = 0;
    {
        // --cpu-verify-misses or --prefill-cpu-share: the CPU miss service's mapped channel and the
        // calls' error word.
        models::qwen4_exp::ProgramOptions cpu;
        cpu.cpu_verify_misses     = next.cpu_verify_misses;
        cpu.cpu_verify_workers    = next.cpu_verify_workers;
        cpu.mtp_draft_tokens      = mtp ? options.speculative.draft_tokens : 0;
        cpu.prefill_cpu_share_num = next.prefill_cpu_share.num;
        cpu.prefill_cpu_share_den = next.prefill_cpu_share.den;
        cpu.prefill_chunk         = options.prefill_chunk;
        cpu.max_context           = options.max_context;
        cpu.partial_ram_residency = partial; // partial mode has no expert stream, so narrower calls
        const auto service  = models::qwen4_exp::plan_cpu_misses(cpu);
        cpu_misses_pageable = service.pageable; // the worker team's buffers
        demand.later_pinned += service.pinned;
    }
    {
        // --ngram-flag-wait: the round graphs' mapped flag and error word.
        models::qwen4_exp::ProgramOptions flag;
        flag.ngram_flag_wait = next.ngram_flag_wait;
        demand.later_pinned += models::qwen4_exp::plan_ngram_flag_wait(flag).pinned;
    }
    demand.pageable     = (config.ple ? models::qwen4_exp::NgramVolume::cache_bytes(config.ple->table) : 0) +
                      cpu_misses_pageable;
    // Decoded media: the frontend's cache up to its budget, and in flight at most one prompt's patches
    // per lane, bounded by the live capacity (--media-live-mib). A prompt's images may fill its whole
    // context (12 KiB of patches per image token), so at a long context the live capacity is the bound.
    if (vision) {
        const std::uint64_t prompt_patches =
            std::uint64_t{options.max_context} * models::qwen3_5::kPreparedPatchBytesPerVisionToken;
        demand.pageable += options.media_cache_bytes + std::min<std::uint64_t>(options.media_live_bytes, prompt_patches * options.max_concurrency);
    }
    demand.load_staging = kLoadStagingBytes;
    // The context cache's NVMe tier (--context-nvme-mib): checkpoints in a scratch file, the Host tier
    // below as its RAM cache, moved through a pinned bounce buffer.
    // The NVMe tier is settled here, once: planned (size, free space), checked against the checkpoint
    // layout the Program will size its tiers with (Program::setup_context_cache uses the same
    // CheckpointGeometry), and its file created and handed to the Program. Everything after -- the
    // bounce buffer in the RAM ledger, the Host tier's cap, the context store decision and the
    // Program's options -- follows this one usability result.
    const PlannedNvmeTier planned_nvme = plan_nvme_tier(options);
    const auto geometry                = models::qwen4_exp::Program::plan_checkpoint(
        program_options, config, plan.resources().public_token_count, plan.expert_record_strides());
    models::qwen4_exp::NvmeTierStatus nvme_status;
    nvme_status.configured = options.context_cache.enabled && next.context_nvme_bytes != 0;
    if (nvme_status.configured && planned_nvme.bytes == 0) {
        nvme_status.issue  = planned_nvme.issue; // plan_nvme_tier reported it
        nvme_status.detail = planned_nvme.detail;
    } else if (planned_nvme.bytes != 0) {
        if (!geometry.holds_two_checkpoints(planned_nvme.bytes)) {
            nvme_status.issue  = models::qwen4_exp::NvmeTierIssue::TooSmall;
            nvme_status.detail = std::to_string(mib(planned_nvme.bytes)) + " MiB, a checkpoint takes " +
                                 std::to_string(mib(static_cast<std::uint64_t>(geometry.image_slabs) * geometry.record)) + " MiB";
        } else {
            try {
                program_options.context_nvme_file = models::qwen4_exp::open_scratch_tier_file(
                    planned_nvme.path, static_cast<std::uint64_t>(geometry.slabs(planned_nvme.bytes)) * geometry.record);
                nvme_status.usable = true;
            } catch (const std::exception& error) {
                nvme_status.issue  = models::qwen4_exp::NvmeTierIssue::FileFailed;
                nvme_status.detail = error.what();
            }
        }
        if (!nvme_status.usable) {
            report("context cache: no NVMe tier: " + models::qwen4_exp::describe_nvme_issue(nvme_status) +
                   "; checkpoints stay in RAM only");
        }
    }
    const bool nvme_usable              = nvme_status.usable;
    const std::filesystem::path nvme_path = nvme_usable ? planned_nvme.path : std::filesystem::path{};
    const std::uint64_t nvme_bytes      = nvme_usable ? planned_nvme.bytes : 0;
    demand.later_pinned += models::qwen4_exp::nvme_bounce_demand(nvme_status, kNvmeBounceBytes);
    // The context cache's Host tier (prefix reuse) is pinned beside the experts: it gets what the
    // ledger can spare above the reserve, up to the requested size, and is off below a minimum.
    const auto snapshot = host_memory_snapshot();
    std::optional<models::qwen4_exp::PartialRamDemand> partial_need;
    std::uint64_t partial_block_pinned = 0; // what plan_pinned_weights put in expert_banks before the slot pool: the tower
    if (partial) {
        // --partial-ram-residency: RAM holds the experts the frames do not, plus spares, the hottest
        // experts (the warm start's ranking) in VRAM. The state is read here once and handed to the
        // Program, which seeds its counts from it.
        const std::uint32_t keys = config.num_hidden_layers * config.moe->experts; // plan_load refused a dense model
        models::qwen4_exp::PartialRamDemand need;
        need.experts     = config.moe->experts;
        need.strides     = plan.expert_record_strides();
        need.frame_bytes = device_plan.expert_record_stride;
        need.frames      = check.frames;
        if (next.expert_cache_bytes) {
            const std::uint64_t allowed = *next.expert_cache_bytes / need.frame_bytes;
            need.cache_limited          = allowed <= need.frames; // the option bounds the cache
            need.frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(allowed, need.frames));
        }
        const std::uint32_t ring_frames = models::qwen4_exp::partial_stream_ring_frames(config, partial);
        if (ring_frames >= 2 && need.frames > ring_frames + 64) {
            need.frames -= ring_frames;
            program_options.partial_stream_ring_frames = ring_frames;
        }
        std::string state_note = "no saved expert state (--no-expert-state): every layer alike";
        if (!program_options.expert_state.empty()) {
            const auto warm = models::qwen4_exp::expert_cache::load_warm_start(
                {program_options.expert_state, program_options.expert_state_identity,
                 program_options.default_expert_state, program_options.default_expert_state_identity},
                keys);
            if (warm.load.state) {
                const auto& state = *warm.load.state;
                need.ranked       = state.ranked;
                std::vector<std::uint32_t> used;
                for (std::uint32_t key = 0; key < state.counts.size(); ++key) {
                    if (state.counts[key] > 0) { used.push_back(key); }
                }
                std::stable_sort(used.begin(), used.end(),
                                 [&](std::uint32_t a, std::uint32_t b) { return state.counts[a] > state.counts[b]; });
                need.ranked.insert(need.ranked.end(), used.begin(), used.end());
                program_options.partial_state =
                    std::make_shared<const models::qwen4_exp::expert_cache::SavedState>(state);
                state_note = warm.from_fallback ? "the hottest by the default expert state"
                                                : "the hottest by the saved expert state";
            } else {
                state_note = "expert state: " + warm.load.message + "; every layer alike";
            }
        }
        // place_partial's bounce buffer, pinned while the Program reads the experts in.
        demand.later_pinned += models::qwen4_exp::partial_place_bounce_bytes(need.frame_bytes);
        need.headroom = check.headroom;
        const auto partial_plan = models::qwen4_exp::plan_partial_ram(need);
        const bool elastic_kv = models::qwen4_exp::partial_elastic_kv_enabled() && device_plan.kv_max > device_plan.kv;
        const bool wide_lend  = models::qwen4_exp::partial_wide_lend_enabled();
        if (elastic_kv || wide_lend) {
            // Size the RAM slot pool for worst-case full KV residency plus temporary wide-prefill
            // frame lending while filling all startup VRAM frames with the hottest experts.
            const std::uint64_t kv_growth_bytes = elastic_kv ? (device_plan.kv_max - device_plan.kv) : 0ULL;
            const auto kv_shrink_frames = static_cast<std::uint32_t>(
                (kv_growth_bytes + need.frame_bytes - 1) / need.frame_bytes);
            std::uint32_t lend_frames = 0;
            if (wide_lend) {
                const std::int32_t wc = models::qwen4_exp::configured_wide_chunk();
                // ~160 KiB/token measured workspace + DMA ring. Keep the ring pad lean: the live
                // lend path already sizes the ring from measured stream width.
                const std::uint64_t est_work = static_cast<std::uint64_t>(wc) * (180ULL << 10);
                lend_frames = static_cast<std::uint32_t>((est_work + need.frame_bytes - 1) / need.frame_bytes) + 280U;
            }
            const std::uint32_t reserve_frames = kv_shrink_frames + lend_frames;
            auto slot_need   = need;
            slot_need.frames = need.frames > reserve_frames ? need.frames - reserve_frames : 0U;
            // Dual-resident reclaimable copies already act as write-back headroom; one spare/layer
            // is enough for the cold 1M lend on a host that also pins Official.
            if (wide_lend) { slot_need.spares_per_layer += 1U; }
            const auto slot_plan = models::qwen4_exp::plan_partial_ram(slot_need);
            // The slot pool joins what plan_pinned_weights counted: with --vision, the tower (its pinned
            // block holds no text bank in this mode).
            partial_block_pinned = demand.expert_banks;
            demand.expert_banks += slot_plan.bytes;
            program_options.partial_slots     = slot_plan.slots;
            // Keep the full hot set in startup VRAM for short-context decode. Elastic KV shrink
            // demotes into free RAM slots before unmapping (ExpertResidency::resize) so cold 1M
            // admission does not depend on starving the startup cache.
            program_options.partial_vram_keys = partial_plan.vram_keys;
            report("partial RAM residency (" + std::string(elastic_kv ? "elastic KV" : "static KV") +
                   std::string(wide_lend ? " + wide lend" : "") + "): " +
                   std::to_string(partial_plan.vram_keys.size()) + " of " + std::to_string(keys) +
                   " experts held in startup VRAM (" + std::to_string(need.frames) +
                   " frames), RAM slots sized for " + std::to_string(mib(slot_plan.bytes)) + " MiB (" +
                   std::to_string(slot_need.frames) + " min frames, " + state_note + ")");
            partial_need = std::move(slot_need);
        } else {
            partial_block_pinned = demand.expert_banks;
            demand.expert_banks += partial_plan.bytes;
            program_options.partial_slots     = partial_plan.slots;
            program_options.partial_vram_keys = partial_plan.vram_keys;
            report("partial RAM residency: " + std::to_string(partial_plan.vram_keys.size()) + " of " +
                   std::to_string(keys) + " experts held only in VRAM (" + std::to_string(need.frames) +
                   " frames), the rest in " + std::to_string(mib(partial_plan.bytes)) + " MiB of RAM slots (" +
                   state_note + ")");
            partial_need = std::move(need);
        }
    }
    std::uint64_t requested_cache =
        options.context_cache.enabled ? options.context_cache.host_capacity_bytes.value_or(kDefaultHostContextBytes) : 0;
    // The tier's RAM frames address only the file's slabs: RAM beyond the NVMe size would be pinned for nothing.
    if (nvme_usable) { requested_cache = std::min(requested_cache, nvme_bytes); }
    // A session written to the context store is streamed from the cache: the stream's staging (one
    // transfer of slabs and one page or state image), the store's chunk, and the image's header (its
    // token ledger and prefix digests, about 24 bytes a token) copied twice on the way. Planned before
    // the cache is sized, so a tight box takes it from the cache rather than failing the plan.
    const std::uint64_t store_stream_bytes =
        options.context_store.enabled()
            ? std::uint64_t{std::max<std::uint32_t>(kStreamSlabsPerTransfer, geometry.image_slabs)} * geometry.record +
                  std::max<std::uint64_t>(geometry.page_kv_bytes, geometry.image_bytes) + kStoreChunkBytes +
                  std::uint64_t{options.max_context} * kStoreHeaderBytesPerToken
            : 0;
    demand.pageable += store_stream_bytes;
    const auto cache_fit = models::qwen4_exp::fit_context_cache(snapshot, demand, requested_cache, kMinimumHostContextBytes,
                                                                kHostContextGranule);
    demand.context_cache = cache_fit.bytes;
    // The context store needs the cache it restores into: decided here, before any weight is read,
    // so a refusal costs no load and a shortfall starts the model with the store off for this run.
    const auto store_start = models::qwen4_exp::decide_context_store(
        options.context_store.enabled(), requested_cache, cache_fit, geometry.holds_two_checkpoints(cache_fit.bytes),
        nvme_status, kMinimumHostContextBytes);
    if (!store_start.refusal.empty()) { throw std::invalid_argument(store_start.refusal); }
    // Started with the store off: nothing is streamed, so the plan does not keep the RAM for it.
    if (!store_start.store_on) { demand.pageable -= store_stream_bytes; }
    // Images copied out for the context store's background writer (an eviction, or an idle write
    // while requests run) take up to the writer's budget, planned here before the n-gram table takes
    // what is left. With --context-store-quiet-seconds nothing is copied out, so there is none.
    std::uint64_t store_buffer_bytes = 0;
    if (options.context_store.enabled() && store_start.store_on) {
        const std::uint64_t asked = options.context_store.quiet.count() > 0
                                        ? 0
                                        : options.context_store.buffer_bytes.value_or(kDefaultStoreBufferBytes);
        store_buffer_bytes = models::qwen4_exp::fit_ngram_ram(snapshot, demand, asked);
        demand.pageable += store_buffer_bytes;
        char line[320];
        if (options.context_store.quiet.count() > 0) {
            std::snprintf(line, sizeof(line),
                          "context store: written only after %lld s without requests, streamed from the cache "
                          "(%.0f MiB of RAM while it writes; nothing held for a background writer)",
                          static_cast<long long>(options.context_store.quiet.count()),
                          static_cast<double>(store_stream_bytes) / static_cast<double>(1ULL << 20));
        } else {
            std::snprintf(line, sizeof(line),
                          "context store: %.2f GiB of RAM for images waiting for the disk%s; idle sessions are "
                          "streamed from the cache when nothing else runs",
                          static_cast<double>(store_buffer_bytes) / static_cast<double>(1ULL << 30),
                          store_buffer_bytes < asked
                              ? " (less than asked: what the RAM ledger spares beside the experts and the context "
                                "cache; an eviction that does not fit is recomputed)"
                              : "");
        }
        report(line);
    }
    // --ngram-ram-mib: the n-gram volume's RAM-held blocks take what is left after everything else
    // (the context cache included) and a margin, never more than the volume.
    if (next.ngram_ram_bytes != 0) {
        if (!config.ple) {
            throw std::invalid_argument("Qwen4Exp: --ngram-ram-mib holds the PLE n-gram volume in RAM, and this model "
                                        "has no PLE layer: remove it");
        }
        const std::uint64_t volume = models::qwen4_exp::NgramVolume::ram_bytes(config.ple->table, ~std::uint64_t{0});
        const std::uint64_t asked  = std::min(next.ngram_ram_bytes, volume);
        // NINFER_NGRAM_RAM_MARGIN_MIB: the margin left free beside the held blocks instead of the 2 GiB default
        // (the ledger's reserve, the experts' margin and the process growth stay planned either way).
        std::uint64_t margin = models::qwen4_exp::kNgramRamMargin;
        if (const char* value = std::getenv("NINFER_NGRAM_RAM_MARGIN_MIB"); value != nullptr && *value != '\0') {
            margin = std::strtoull(value, nullptr, 10) << 20U;
        }
        const std::uint64_t fitted = models::qwen4_exp::NgramVolume::ram_bytes(
            config.ple->table, models::qwen4_exp::fit_ngram_ram(snapshot, demand, asked, margin));
        demand.pageable += fitted;
        program_options.ngram_ram_bytes = fitted;
        program_options.ngram_ram_wanted = asked;
        char line[320];
        std::snprintf(line, sizeof(line),
                      "n-gram table: %.2f of %.2f GiB held in RAM (%.0f%% of its blocks), loading in the background%s",
                      static_cast<double>(fitted) / static_cast<double>(1ULL << 30),
                      static_cast<double>(volume) / static_cast<double>(1ULL << 30),
                      volume ? 100.0 * static_cast<double>(fitted) / static_cast<double>(volume) : 0.0,
                      next.ngram_ram_bytes != FlashNextOptions::kNgramRamAuto && fitted < asked
                          ? "; less than asked: that is what the RAM ledger spares beside the experts, the context "
                            "cache and a 2 GiB margin"
                          : "");
        report(fitted == 0 ? std::string("n-gram table: no RAM to spare for --ngram-ram-mib beside the experts, the "
                                         "context cache and a 2 GiB margin; rows are read from the drive")
                           : std::string(line));
    }
    const auto ledger    = models::qwen4_exp::plan_host_memory(snapshot, demand);
    program_options.context_cache_bytes = cache_fit.bytes;
    program_options.context_nvme_bytes  = nvme_bytes;
    program_options.context_nvme_path   = nvme_path;
    program_options.resident_resume     = next.resident_resume;
    report(ledger.summary());
    report(ledger.describe());
    if (!ledger.fits) { throw std::runtime_error(models::qwen4_exp::model_label(config) + " cannot start: " + ledger.summary()); }
#ifdef _WIN32
    if (partial_need) {
        // Basalt reports WDDM capping page-lock registration near RAM/2 - 8 GiB; cudaHostAlloc may
        // still succeed above it, so this warns (a failed pin then names the flags to change).
        auto capped         = *partial_need;
        capped.pin_cap      = models::qwen4_exp::wddm_pin_cap(snapshot.total_physical);
        capped.other_pinned = partial_block_pinned + demand.other_pinned + demand.context_cache + std::max(demand.later_pinned, demand.load_staging);
        const auto warning  = models::qwen4_exp::plan_partial_ram(capped).cap_warning;
        if (!warning.empty()) { report("warning: " + warning); }
    }
#endif
    if (requested_cache == 0 && nvme_usable) {
        report("context cache: on NVMe only (no RAM cache: --host-context-mib 0)");
    } else if (requested_cache == 0) {
        report("context cache: off (prefix reuse disabled); every request prefills its whole prompt");
    } else if (cache_fit.bytes == 0 && nvme_usable) {
        report("context cache: on NVMe only: the RAM ledger has no " + std::to_string(mib(kMinimumHostContextBytes)) +
               " MiB to spare beside the experts for its RAM cache (asked " + std::to_string(mib(requested_cache)) + " MiB)");
    } else if (cache_fit.bytes == 0) {
        report("context cache: off: the RAM ledger has no " + std::to_string(mib(kMinimumHostContextBytes)) +
               " MiB to spare beside the experts (asked " + std::to_string(mib(requested_cache)) +
               " MiB); every request prefills its whole prompt. Free RAM, or lower --ram-headroom-mib");
    } else if (cache_fit.shrunk) {
        report("context cache: " + std::to_string(mib(cache_fit.bytes)) + " MiB Host tier, less than the " +
               std::to_string(mib(requested_cache)) + " MiB asked: that is what the RAM ledger can spare beside the experts");
    }
    // A small reserve trims other programs' working sets; keep NInfer's own pageable memory resident
    // so its heap and driver pages never hard-fault from the page file.
    if (const auto refused = reserve_process_working_set(demand.process_growth); !refused.empty()) {
        report("Windows would not guarantee " + std::to_string(mib(demand.process_growth)) +
               " MiB of resident working memory (" + refused + "); if RAM runs short, responses may slow down");
    }

    if (!partial) { check_vram(); }

    // The dense arena must land in device memory (WDDM can place it in system memory silently).
    // Device memory is allocated before the expert banks are pinned.
    SpillGuard guard(*vram);
    guard.begin();
    const std::string label = models::qwen4_exp::model_label(config); // `config` lives in the plan moved below
    std::unique_ptr<models::qwen4_exp::Model> model;
    try {
        model = models::qwen4_exp::materialize_model(std::move(plan), device, &options.startup_observer);
    } catch (const artifact::PinnedWeightBlockError& error) {
        // A pin the RAM ledger allowed can still be refused: Windows limits what one process may
        // page-lock below what is free (a 32 GB machine refused 16.3 GiB with 22.3 GiB free, #764),
        // and no figure the ledger can read predicts it. Name the mode that pins far less.
        if (partial) { throw; }
        throw std::runtime_error(
            label + " could not pin its " + std::to_string(mib(plan_pinned)) +
            " MiB of experts and weights in RAM: " + error.what() +
            ". Start with --partial-ram-residency, which pins only the experts the VRAM expert cache does not "
            "hold (images work with it too), or free RAM and start again");
    }
    device.synchronize();
    if (const std::uint64_t spilled = guard.end(dense); spilled != 0) {
        throw std::runtime_error(std::to_string(mib(spilled)) +
                                 " MiB of the dense weights were placed in shared system memory by the driver's "
                                 "sysmem fallback: free VRAM and start again");
    }
    const std::uint64_t after_weights = vram->query().device_free;

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Qwen4ExpInstance>(std::move(model), options);
    frontend.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    instance->program =
        std::make_unique<models::qwen4_exp::Program>(instance->parameters, device, std::move(program_options));
    program.complete();
    const auto& sizing                 = instance->program->vram_sizing();
    const std::uint64_t frames_bytes   = static_cast<std::uint64_t>(sizing.frames) * device_plan.expert_record_stride;
    const std::uint64_t after_startup  = vram->query().device_free;
    {
        const double gib = static_cast<double>(1ULL << 30);
        char line[400];
        std::snprintf(line, sizeof(line),
                      "VRAM: %llu MiB in use before loading; model %.2f GiB, KV %.2f GiB (up to %.2f), workspace "
                      "%.2f GiB, expert cache %u experts (%.1f GiB); %llu MiB free after startup",
                      mib(before->device_total - before->device_free), static_cast<double>(dense) / gib,
                      static_cast<double>(device_plan.kv) / gib, static_cast<double>(device_plan.kv_max) / gib,
                      static_cast<double>(device_plan.workspace) / gib, sizing.frames,
                      static_cast<double>(frames_bytes) / gib, mib(after_startup));
        report(line);
    }

    const MemorySummary memory               = instance->program->memory_summary();
    auto& resolution                         = instance->kv_capacity_resolution;
    resolution.mode                          = KvCapacityMode::Explicit;
    resolution.requested_context             = options.max_context;
    resolution.main_page_groups              = memory.kv_capacity_page_groups;
    resolution.maximum_main_page_groups      = memory.kv_capacity_max_page_groups;
    resolution.resolved_tokens               = memory.kv_capacity;
    resolution.runtime_reservation_bytes     = device_plan.fixed_bytes() + frames_bytes;
    resolution.available_after_weights_bytes = after_weights;
    resolution.available_after_startup_bytes = after_startup;
    resolution.automatic_headroom_bytes      = sizing.headroom;
    resolution.planned_slack_bytes = after_weights > resolution.runtime_reservation_bytes
                                         ? after_weights - resolution.runtime_reservation_bytes
                                         : 0;

    const auto& stats = instance->model->storage_stats();
    LoadSummary summary;
    summary.architecture         = std::string(models::architecture_name(models::Architecture::Qwen4Exp));
    summary.model_name           = instance->model->info().name;
    summary.artifact_id          = artifact::artifact_id_hex(instance->model->info().artifact_id);
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.pinned_weight_bytes  = stats.pinned_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.weight_formats       = {"ggml_blocks_v1", "ggml_expert_record_v1", "bf16", "fp32"};
    // One WARN line once the engine is ready (the startup log prints load.warnings).
    if (!store_start.store_on) { summary.warnings.push_back(store_start.warning); }
    return {.instance = std::move(instance), .load = std::move(summary), .context_store_on = store_start.store_on,
            .context_store_off_cause = store_start.cause, .context_store_buffer_bytes = store_buffer_bytes};
}

} // namespace ninfer::runtime
