// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows dsv4_instance.cpp.
//
// NemoChonk: the dense weights (about 10 GB of BF16) on the device; the routed experts either resident (each record
// in a VRAM frame or pinned RAM, decode rounds as CUDA graphs; partial when the RAM holds only some of them, the rest
// faulted in from the artifact file by the device; NINFER_NEMOCHONK_EXPERTS) or read from the artifact file through a
// pinned cache (--expert-cache-mib, 8 GiB by default) with a device tier filling the memory left over; one to eight
// lanes (--max-concurrency) decoded together, no context cache. --spec mtp loads the MTP layer and drafts with it
// (resident mode only: in file-backed mode the drafts' expert reads would cost more than they save, so it is off
// there and the startup notes say so).
// docs/maintainer/nemochonk-model.md, "Runtime".

#include "runtime/engine/nemochonk_instance.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/startup.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/registry.h"
#include "runtime/engine/nemochonk_plan.h"
#include "runtime/engine/validate_options.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::runtime {
namespace {

std::uint64_t device_free() {
    std::size_t free_bytes = 0, total_bytes = 0;
    return cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess ? static_cast<std::uint64_t>(free_bytes) : std::uint64_t{0};
}

// The expert source's staging ring: NemoChonk's experts kernel reads each record where it lives (a device frame or the
// mapped RAM slot), so the ring is never used; FileExpertSource takes at least one slot.
constexpr std::int32_t kStagingSlots = 1;

// What startup decides before anything is allocated or read: the weights to load, the forward's limits and memory, and
// where the routed experts go.
struct StartupPlan {
    models::nemochonk::LoadPlan load;
    models::nemochonk::ForwardLimits limits;
    std::vector<std::uint64_t> strides; // each bank's record
    std::uint64_t slot_bytes     = 0;
    std::uint32_t keys           = 0;
    NemochonkDeviceNeed need;
    std::uint64_t graph_bytes    = 0;
    std::uint64_t resident_extra = 0; // resident mode's device extras: address tables, route log, graphs, staging slots
    NemochonkExpertChoice choice;
};

// A resident placement that failed after the weights were loaded: startup runs again, file-backed, without the MTP layer.
struct ResidentFailure {
    std::string reason;
};

} // namespace

bool nemochonk_artifact_has_mtp(const std::filesystem::path& artifact) noexcept {
    try {
        const artifact::Reader reader(artifact);
        return models::nemochonk::has_mtp(reader);
    } catch (...) {
        return false;
    }
}

NemochonkInstance::NemochonkInstance(std::unique_ptr<artifact::Reader> source_reader, std::unique_ptr<models::nemochonk::Model> source,
                                     const EngineOptions& options)
    : reader(std::move(source_reader)), model(std::move(source)),
      frontend(models::qwen3_5::make_frontend(model->resources(),
                                              {.chat_template_path  = options.chat_template_path,
                                               .grammar_cache_bytes = options.grammar_cache_bytes,
                                               .architecture        = models::Architecture::NemoChonk,
                                               .vision_enabled      = false,
                                               .max_context         = options.max_context})),
      capacity(options.max_context) {}

NemochonkInstance::~NemochonkInstance() = default;

static ConstructedNemochonk construct(const EngineOptions& options, DeviceContext& device, const NemochonkPlan& wanted, const ResidentFailure* failed,
                                      std::chrono::steady_clock::time_point start, bool* default_drafting = nullptr) {
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    auto reader = std::make_unique<artifact::Reader>(options.artifact_path);
    if (!models::nemochonk::is_nemochonk(*reader)) { throw std::invalid_argument("artifact is not a NemoChonk model"); }
    inspect.complete();

    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    // The routed experts stay in the artifact file; the cache below serves them.
    if (wanted.drafts != 0 && !models::nemochonk::has_mtp(*reader)) {
        throw std::invalid_argument(std::string(kNemochonkName) + ": this artifact has no MTP layer to draft with: remove --spec mtp");
    }
    const NemochonkExpertMode mode  = failed != nullptr ? NemochonkExpertMode::File : parse_nemochonk_expert_mode(std::getenv(kNemochonkExpertModeEnv));
    const std::uint64_t free_before = device_free();
    std::optional<std::uint64_t> vram_override;
    if (const char* env = std::getenv("NINFER_NEMOCHONK_EXPERT_VRAM_MIB")) { vram_override = std::strtoull(env, nullptr, 10) << 20; }
    static_assert(kNemochonkMaxDrafts == models::nemochonk::kMaxDrafts);
    // The fewest RAM slots a partial resident placement takes with the default moves and NemoChonk's spare slots.
    std::uint32_t min_partial = 0;
    // The RAM the experts may take once the dense weights' pinned part (the token embedding) is pinned.
    const auto ram_after_weights = [](const models::nemochonk::LoadPlan& load) {
        const std::uint64_t available = host_memory_snapshot().available_physical;
        return available > load.pinned_bytes() ? available - load.pinned_bytes() : 0;
    };
    // Every check that needs no allocation, before anything is pinned or read: the expert mode and its RAM, then the
    // dense weights, the forward's state and workspace and the expert tables against the free VRAM.
    const auto plan_startup = [&](std::uint32_t drafts) {
        StartupPlan out{.load = models::nemochonk::plan_load(*reader, {.mtp = drafts != 0})};
        const auto& config = out.load.config();
        if (wanted.max_context > config.max_position_embeddings) {
            throw std::invalid_argument(std::string(kNemochonkName) + ": --max-context " + std::to_string(wanted.max_context) + " is beyond the " +
                                        std::to_string(config.max_position_embeddings) + " positions this artifact supports: lower --max-context");
        }
        models::nemochonk::check_kernel_support(config);
        const auto banks = out.load.file_banks();
        for (const auto& bank : banks) {
            out.strides.push_back(bank.record_stride);
            out.slot_bytes = std::max(out.slot_bytes, bank.record_stride);
        }
        out.keys = static_cast<std::uint32_t>(banks.size()) * config.moe.experts;
        // Only a lone request drafts (dsv4::ProgramOptions::drafting_rows): a draft graph and a verify graph per depth.
        out.limits = {.max_context = wanted.max_context, .max_chunk = wanted.prefill_chunk, .slots = wanted.lanes, .drafts = drafts,
                      .speculation_graphs = 2 * drafts};
        const models::nemochonk::ForwardBytes forward_bytes = models::nemochonk::forward_bytes(config, out.limits);
        out.need = nemochonk_device_need(
            out.load.device_bytes(), forward_bytes.state, forward_bytes.checkpoint,
            forward_bytes.workspace + forward_bytes.other +
                (banks.empty() ? 0 : kStagingSlots * out.slot_bytes + std::uint64_t(config.moe.experts) * (sizeof(std::int32_t) + sizeof(void*))),
            wanted.lanes);
        out.graph_bytes    = std::uint64_t(out.limits.graphs()) * kNemochonkGraphBytes;
        out.resident_extra = std::uint64_t(out.keys) * sizeof(void*) +
                             std::uint64_t(banks.size()) * config.moe.top_k * out.limits.columns() * sizeof(std::int32_t) + out.graph_bytes +
                             models::nemochonk::ResidentExperts::staging_bytes(models::nemochonk::ResidentExpertOptions{}, out.slot_bytes);
        min_partial = models::nemochonk::ExpertPlacement::min_partial_slots(
            config.moe.experts, models::nemochonk::ResidentExpertOptions{}.moves_per_call, kNemochonkSpareSlots);
        if (!banks.empty()) {
            const std::uint64_t frame_budget = vram_override.value_or(nemochonk_expert_vram_estimate(
                free_before, out.need.dense, out.need.state, out.need.checkpoints, out.need.workspace, out.resident_extra));
            out.choice = choose_nemochonk_expert_mode(mode, nemochonk_resident_fit(out.keys, out.slot_bytes, frame_budget, ram_after_weights(out.load),
                                                                                   wanted.ram_headroom_bytes, min_partial, config.moe.experts));
        }
        return out;
    };
    // Drafting needs resident experts. Without them the MTP layer and its expert bank are neither loaded nor counted.
    // Drafts nobody asked for must not refuse or slow a start that works without them.
    StartupPlan planned = [&] {
        if (!wanted.drafts_by_default) { return plan_startup(wanted.drafts); }
        try {
            StartupPlan drafting = plan_startup(wanted.drafts);
            if (nemochonk_keep_default_drafts(drafting.choice, drafting.need, free_before)) { return drafting; }
        } catch (const std::runtime_error&) {} // resident mode forced, and only the MTP bank does not fit
        return plan_startup(0);
    }();
    if (planned.limits.drafts != 0 && !planned.choice.resident) { planned = plan_startup(0); }
    binding.complete();
    const models::nemochonk::TextConfig config = planned.load.config(); // the plan is consumed below
    const models::nemochonk::ForwardLimits limits = planned.limits;
    const NemochonkDeviceNeed& need               = planned.need;
    const std::vector<std::uint64_t>& strides     = planned.strides;
    const std::uint64_t slot_bytes                = planned.slot_bytes;
    const std::uint32_t keys                      = planned.keys;
    NemochonkExpertChoice choice                  = planned.choice;
    const std::uint64_t minimum_cache = dsv4_min_expert_cache_bytes(strides, config.moe.experts, limits.columns(), config.moe.top_k);
    if (!strides.empty() && !choice.resident) {
        check_dsv4_host_fit(wanted.expert_cache_bytes, minimum_cache, ram_after_weights(planned.load), kNemochonkName);
    }
    if (free_before != 0) { check_nemochonk_device_fit(need, free_before); }
    // From here to the end, whatever is thrown starts again without the drafts (start_nemochonk).
    const bool default_drafts = wanted.drafts_by_default && limits.drafts != 0;
    if (default_drafting != nullptr) { *default_drafting = default_drafts; }
    auto model = models::nemochonk::materialize_model(std::move(planned.load), device, &options.startup_observer, [&](std::uint64_t fallback) {
        if (free_before != 0) { check_nemochonk_fallback_fit(need, fallback, free_before); }
    });
    device.synchronize();
    const std::uint64_t after_weights = device_free();

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<NemochonkInstance>(std::move(reader), std::move(model), options);
    frontend.complete();

    const std::uint32_t experts = instance->model->config().moe.experts;
    const auto forward_refusal = [&](const std::exception& error) {
        return std::runtime_error(std::string(kNemochonkName) + ": the forward's state and workspace for --max-context " +
                                  std::to_string(wanted.max_context) + ", --prefill-chunk " + std::to_string(wanted.prefill_chunk) +
                                  " and --max-concurrency " + std::to_string(wanted.lanes) + " do not fit in device memory (" + error.what() +
                                  "): lower --max-context, --max-concurrency or --prefill-chunk");
    };
    const auto make_program = [&] {
        models::dsv4::ProgramOptions program_options;
        program_options.max_context          = wanted.max_context;
        program_options.prefill_chunk        = wanted.prefill_chunk;
        program_options.token_domain         = instance->model->resources().public_token_count;
        program_options.model_name           = kNemochonkName;
        program_options.checkpoints_per_lane = kNemochonkCheckpointsPerLane;
        program_options.device               = device.device;
        program_options.draft_tokens         = instance->forward->max_drafts();
        instance->program = std::make_unique<models::dsv4::Program>(static_cast<models::dsv4::BatchedForward&>(*instance->forward), program_options);
    };
    // Where the routed experts live, and why: LoadSummary::notes, which the startup renderer logs once the engine is
    // ready (the product logger, docs/maintainer/logging.md).
    std::vector<std::string> notes;
    const auto log = [&notes](const std::string& text) { notes.push_back(text); };
    bool fell_back = false;

    // Resident mode: the forward and Program first (their memory is fixed), then the frames from what is left, the
    // slots for every other record (or as many as the RAM allows: partial), and the records read into place. A failure
    // to fit or allocate even a partial placement falls back to the file-backed mode under auto and is refused when
    // resident mode was forced.
    if (choice.resident) {
        StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
        models::nemochonk::ResidentExpertOptions resident_options;
        resident_options.top_k       = config.moe.top_k;
        resident_options.max_columns = static_cast<std::int32_t>(limits.columns());
        resident_options.spare_slots = kNemochonkSpareSlots;
        instance->resident_experts =
            std::make_unique<models::nemochonk::ResidentExperts>(*instance->reader, instance->model->expert_banks(), experts, resident_options);
        try {
            instance->forward = std::make_unique<models::nemochonk::Forward>(*instance->model, *instance->resident_experts, limits, device.stream);
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::exception& error) { throw forward_refusal(error); }
        make_program();
        program.complete();
        device.synchronize();
        const std::uint64_t free_now = device_free();
        const std::uint64_t used     = need.checkpoints + planned.graph_bytes;
        const std::uint64_t frame_budget = vram_override.value_or(nemochonk_expert_vram_bytes(free_now > used ? free_now - used : 0));
        const NemochonkResidentFit fit = nemochonk_resident_fit(keys, slot_bytes, frame_budget, host_memory_snapshot().available_physical,
                                                                wanted.ram_headroom_bytes, min_partial, config.moe.experts);
        std::string fallback;
        std::string drop_drafts; // why the MTP bank nobody asked for has to go
        try {
            choice      = choose_nemochonk_expert_mode(mode, fit); // the real numbers, now the forward exists
            if (default_drafts && !choice.inclusive) { drop_drafts = "too little RAM is free for every expert record"; }
            // A pin the OS refuses part way keeps what it got, less the headroom, as a partial placement.
            if (choice.resident && drop_drafts.empty()) {
                instance->resident_experts->allocate(
                    fit.frames, {.inclusive = choice.inclusive, .max_slots = choice.max_slots, .partial_on_failure = true, .give_back_bytes = wanted.ram_headroom_bytes});
                // The OS pinned less than the fit counted on: without the MTP bank the cache may still have its homes.
                if (default_drafts && !instance->resident_experts->inclusive()) { drop_drafts = "the OS pinned too little RAM for every expert record"; }
            }
        } catch (const std::runtime_error& error) {
            if (default_drafts) { throw; }
            if (mode == NemochonkExpertMode::Resident) {
                if (std::string(error.what()).find(kNemochonkExpertModeEnv) != std::string::npos) { throw; }
                throw std::runtime_error(std::string(error.what()) + " with " + kNemochonkExpertModeEnv +
                                         "=resident: free memory, or unset it to read the experts from the artifact file instead");
            }
            fallback = error.what();
            choice.resident = false;
        }
        if (!drop_drafts.empty()) {
            device.synchronize();
            throw std::runtime_error(drop_drafts);
        }
        if (choice.resident) {
            log("routed experts: " + choice.reason);
            const auto& placed = *instance->resident_experts;
            if (!placed.pin_note().empty()) { log("resident experts: " + placed.pin_note()); }
            if (placed.inclusive()) {
                log("resident experts: " + std::to_string(placed.frames()) + " VRAM frames (" + dsv4_gib(placed.frame_bytes()) + ") cache " +
                    std::to_string(placed.slots()) + " of " + std::to_string(placed.keys()) + " records pinned in RAM (" + dsv4_gib(placed.pinned_bytes()) + ")" +
                    (placed.slots() < placed.keys() ? "; the others stay in VRAM" : ""));
            }
            if (choice.inclusive && !placed.inclusive()) { log("resident experts: too few records could be pinned to cache them; each has one place, a VRAM frame or RAM"); }
            if (placed.partial()) {
                log("resident experts: " + std::to_string(placed.frames()) + " records in VRAM frames (" + dsv4_gib(placed.frame_bytes()) + "), " +
                    std::to_string(placed.slots()) + " RAM slots pinned (" + dsv4_gib(placed.pinned_bytes()) + ") for the " +
                    std::to_string(placed.keys() - placed.frames()) + " others; the rest are read from the artifact file when routed");
            }
            StartupPhaseScope load(options.startup_observer, StartupPhase::WeightsMaterialize, StartupProgressUnit::Bytes, fit.records_bytes);
            instance->resident_experts->load([&](std::uint64_t done, std::uint64_t total) { load.progress(done, total); }, device.stream);
            load.complete(fit.records_bytes, fit.records_bytes);
        } else {
            if (limits.drafts != 0) {
                // The loaded weights include the MTP layer, which file-backed mode has no use for: start again without it.
                const ResidentFailure failure{fallback.empty() ? choice.reason : fallback};
                device.synchronize();
                instance.reset();
                NemochonkPlan plain = wanted;
                plain.drafts        = 0;
                return construct(options, device, plain, &failure, start);
            }
            // Back to the file-backed mode: drop what resident mode built (allocation only, nothing was read yet).
            log("routed experts: resident mode fell back to file-backed: " + (fallback.empty() ? choice.reason : fallback));
            instance->program.reset();
            instance->forward.reset();
            instance->resident_experts.reset();
            check_dsv4_host_fit(wanted.expert_cache_bytes, minimum_cache, host_memory_snapshot().available_physical, kNemochonkName);
            fell_back = true;
        }
    }
    if (wanted.drafts_by_default) {
        log(limits.drafts != 0 ? "speculation: one request at a time, so the MTP layer drafts up to " + std::to_string(limits.drafts) +
                                     " tokens a round (the output is the same); --spec none turns it off"
                               : "speculation is off: the MTP layer does not fit beside the experts in RAM and VRAM");
    } else if (options.speculative.backend == SpeculativeBackend::Mtp && limits.drafts == 0) {
        log("speculation (--spec mtp) is off: it needs the routed experts, the MTP layer's included, resident");
    }
    if (!choice.resident) {
        if (failed != nullptr) {
            log("routed experts: resident mode fell back to file-backed: " + failed->reason);
        } else if (!strides.empty() && !fell_back) {
            log("routed experts: " + choice.reason);
        }
        StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
        models::dsv4::FileExpertOptions expert_options;
        expert_options.cache_bytes   = wanted.expert_cache_bytes;
        expert_options.staging_slots = kStagingSlots;
        expert_options.max_entries   = static_cast<std::int32_t>(config.moe.top_k * limits.columns());
        // Four reader threads: a decode round's missing records (5 to 20, 3.3 MB each) read in parallel. On the
        // RTX 3090 host's SSD under WSL that cut the reads' time by a third to a half and the mean round by 15-20%
        // (ninfer_nemochonk_decode_bench, 2026-12-21). A hard disk wants NINFER_NEMOCHONK_READ_THREADS=1. The device
        // tier is sized below, once the forward exists.
        expert_options.read_threads = 4;
        if (const char* env = std::getenv("NINFER_NEMOCHONK_READ_THREADS")) {
            expert_options.read_threads = static_cast<std::uint32_t>(std::max(1L, std::strtol(env, nullptr, 10)));
        }
        instance->experts = std::make_unique<models::dsv4::FileExpertSource>(*instance->reader, instance->model->expert_banks(), experts, expert_options);
        try {
            instance->forward = std::make_unique<models::nemochonk::Forward>(*instance->model, *instance->experts, limits, device.stream);
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::exception& error) { throw forward_refusal(error); }
        make_program();
        program.complete();
        device.synchronize();

        // The device tier takes what is free now (weights, state and workspace are allocated) less the lanes'
        // checkpoints (allocated as requests leave them) and the headroom; NINFER_NEMOCHONK_EXPERT_VRAM_MIB sets it, 0
        // turns it off.
        const std::uint64_t free_now = device_free();
        const std::uint64_t expert_vram = vram_override.value_or(nemochonk_expert_vram_bytes(free_now > need.checkpoints ? free_now - need.checkpoints : 0));
        instance->experts->set_device_cache_bytes(expert_vram);
        log("expert cache: " + dsv4_gib(std::uint64_t(instance->experts->cache_slots()) * strides.front()) + " RAM (" +
            std::to_string(instance->experts->cache_slots()) + " records), " + std::to_string(instance->experts->device_frames()) +
            " VRAM frames (" + dsv4_gib(std::uint64_t(instance->experts->device_frames()) * strides.front()) + "), " +
            std::to_string(expert_options.read_threads) + " read threads");
    }
    device.synchronize();

    auto& resolution                         = instance->kv_capacity_resolution;
    resolution.mode                          = KvCapacityMode::Explicit;
    resolution.requested_context             = options.max_context;
    resolution.main_page_groups              = instance->program->memory_summary().kv_capacity_page_groups;
    resolution.maximum_main_page_groups      = resolution.main_page_groups;
    resolution.resolved_tokens               = options.max_context;
    resolution.runtime_reservation_bytes =
        instance->forward->device_bytes() + need.checkpoints +
        (instance->experts ? instance->experts->device_bytes()
                           : instance->resident_experts->frame_bytes() + instance->resident_experts->table_bytes() +
                                 planned.graph_bytes);
    resolution.available_after_weights_bytes = after_weights;
    resolution.available_after_startup_bytes = device_free();
    resolution.planned_slack_bytes = after_weights > resolution.runtime_reservation_bytes ? after_weights - resolution.runtime_reservation_bytes : 0;

    // The coded matrices are read outside the materializer: both count.
    const auto& stats = instance->model->storage_stats();
    const auto& coded = instance->model->coded_load_stats();
    LoadSummary summary;
    summary.architecture         = std::string(models::architecture_name(models::Architecture::NemoChonk));
    summary.model_name           = instance->model->info().name;
    summary.artifact_id          = artifact::artifact_id_hex(instance->model->info().artifact_id);
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds + coded.seconds;
    summary.artifact_bytes_read  = stats.read_bytes + coded.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes + coded.read_bytes;
    summary.peak_staging_bytes   = std::max<std::uint64_t>(stats.peak_staging_bytes, coded.staging_bytes);
    summary.pinned_weight_bytes  = stats.pinned_bytes + (instance->resident_experts ? instance->resident_experts->pinned_bytes() : 0);
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.weight_formats       = {"mxfp4_up_down_record_v1", "bf16", "fp32"};
    summary.notes                = std::move(notes);
    return {std::move(instance), std::move(summary)};
}

ConstructedNemochonk construct_nemochonk(const EngineOptions& options, DeviceContext& device) {
    validate_engine_options(options, ModelProgram::NemoChonk);
    const auto start = std::chrono::steady_clock::now();
    return start_nemochonk(plan_nemochonk_options(options), [&](const NemochonkPlan& plan, bool& default_drafting, const std::string& dropped) {
        if (!dropped.empty()) { device.synchronize(); }
        // A phase that fails while default drafts are loaded is not a failed startup: the next attempt reports its own.
        EngineOptions attempt = options;
        if (options.startup_observer.callback) {
            attempt.startup_observer.callback = [&](const StartupEvent& event) {
                if (event.status != StartupStatus::Failed || !default_drafting) { options.startup_observer.callback(event); }
            };
        }
        ConstructedNemochonk out = construct(attempt, device, plan, nullptr, start, &default_drafting);
        if (!dropped.empty()) { out.load.notes.push_back("started again without the MTP layer: " + dropped); }
        return out;
    });
}

} // namespace ninfer::runtime
