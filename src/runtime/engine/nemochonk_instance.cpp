// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows dsv4_instance.cpp.
//
// NemoChonk: the dense weights (about 10 GB of BF16) on the device, the routed experts read from the artifact file
// through a pinned cache (--expert-cache-mib, 8 GiB by default) with a device tier filling the memory left over, one
// to eight lanes (--max-concurrency) decoded together, no context cache, no speculation (the MTP layer is not
// loaded).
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
#include <stdexcept>
#include <string>

namespace ninfer::runtime {
namespace {

std::uint64_t device_free() {
    std::size_t free_bytes = 0, total_bytes = 0;
    return cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess ? static_cast<std::uint64_t>(free_bytes) : std::uint64_t{0};
}

// The expert source's staging ring: NemoChonk's experts kernel reads each record where it lives (a device frame or the
// mapped RAM slot), so the ring is never used; FileExpertSource takes at least one slot.
constexpr std::int32_t kStagingSlots = 1;

} // namespace

bool artifact_is_nemochonk(const std::filesystem::path& artifact) noexcept {
    try {
        const artifact::Reader reader(artifact);
        return models::nemochonk::is_nemochonk(reader);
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

ConstructedNemochonk construct_nemochonk(const EngineOptions& options, DeviceContext& device) {
    validate_engine_options(options);
    const NemochonkPlan wanted = plan_nemochonk_options(options);
    const auto start      = std::chrono::steady_clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    auto reader = std::make_unique<artifact::Reader>(options.artifact_path);
    if (!models::nemochonk::is_nemochonk(*reader)) { throw std::invalid_argument("artifact is not a NemoChonk model"); }
    inspect.complete();

    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    // The routed experts stay in the artifact file; the cache below serves them.
    auto plan = models::nemochonk::plan_load(*reader);
    binding.complete();
    const auto& config = plan.config();
    if (wanted.max_context > config.max_position_embeddings) {
        throw std::invalid_argument(std::string(kNemochonkName) + ": --max-context " + std::to_string(wanted.max_context) + " is beyond the " +
                                    std::to_string(config.max_position_embeddings) + " positions this artifact supports: lower --max-context");
    }
    models::nemochonk::check_kernel_support(config);
    const auto banks = plan.file_banks();

    // Every check that needs no allocation, before anything is pinned or read: the expert cache against the RAM,
    // then the dense weights, the forward's state and workspace and the expert tables against the free VRAM.
    std::vector<std::uint64_t> strides;
    std::uint64_t slot_bytes = 0;
    for (const auto& bank : banks) {
        strides.push_back(bank.record_stride);
        slot_bytes = std::max(slot_bytes, bank.record_stride);
    }
    const models::nemochonk::ForwardLimits limits{.max_context = wanted.max_context, .max_chunk = wanted.prefill_chunk, .slots = wanted.lanes};
    const std::uint64_t minimum_cache = dsv4_min_expert_cache_bytes(strides, config.moe.experts, limits.columns(), config.moe.top_k);
    if (!banks.empty()) { check_dsv4_host_fit(wanted.expert_cache_bytes, minimum_cache, host_memory_snapshot().available_physical, kNemochonkName); }
    const models::nemochonk::ForwardBytes forward_bytes = models::nemochonk::forward_bytes(config, limits);
    const NemochonkDeviceNeed need = nemochonk_device_need(
        plan.device_bytes(), forward_bytes.state, forward_bytes.checkpoint,
        forward_bytes.workspace + forward_bytes.other +
            (banks.empty() ? 0 : kStagingSlots * slot_bytes + std::uint64_t(config.moe.experts) * (sizeof(std::int32_t) + sizeof(void*))),
        wanted.lanes);
    if (const std::uint64_t free_before = device_free(); free_before != 0) { check_nemochonk_device_fit(need, free_before); }
    auto model = models::nemochonk::materialize_model(std::move(plan), device, &options.startup_observer);
    device.synchronize();
    const std::uint64_t after_weights = device_free();

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<NemochonkInstance>(std::move(reader), std::move(model), options);
    frontend.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::dsv4::FileExpertOptions expert_options;
    expert_options.cache_bytes   = wanted.expert_cache_bytes;
    expert_options.staging_slots = kStagingSlots;
    expert_options.max_entries   = static_cast<std::int32_t>(config.moe.top_k * limits.columns());
    // Parallel reads help drives that serve several requests at once and hurt a hard disk: opt-in
    // (NINFER_NEMOCHONK_READ_THREADS, default 1). The device tier is sized below, once the forward exists.
    if (const char* env = std::getenv("NINFER_NEMOCHONK_READ_THREADS")) {
        expert_options.read_threads = static_cast<std::uint32_t>(std::max(1L, std::strtol(env, nullptr, 10)));
    }
    const std::uint32_t experts = instance->model->config().moe.experts;
    instance->experts = std::make_unique<models::dsv4::FileExpertSource>(*instance->reader, instance->model->expert_banks(), experts, expert_options);
    try {
        instance->forward = std::make_unique<models::nemochonk::Forward>(*instance->model, *instance->experts, limits, device.stream);
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(kNemochonkName) + ": the forward's state and workspace for --max-context " +
                                 std::to_string(wanted.max_context) + ", --prefill-chunk " + std::to_string(wanted.prefill_chunk) +
                                 " and --max-concurrency " + std::to_string(wanted.lanes) + " do not fit in device memory (" + error.what() +
                                 "): lower --max-context, --max-concurrency or --prefill-chunk");
    }
    models::dsv4::ProgramOptions program_options;
    program_options.max_context   = wanted.max_context;
    program_options.prefill_chunk = wanted.prefill_chunk;
    program_options.token_domain  = instance->model->resources().public_token_count;
    program_options.model_name    = kNemochonkName;
    program_options.checkpoints_per_lane = kNemochonkCheckpointsPerLane;
    program_options.device        = device.device;
    instance->program = std::make_unique<models::dsv4::Program>(static_cast<models::dsv4::BatchedForward&>(*instance->forward), program_options);
    program.complete();
    device.synchronize();

    // The device tier takes what is free now (weights, state and workspace are allocated) less the lanes' checkpoints
    // (allocated as requests leave them) and the headroom; NINFER_NEMOCHONK_EXPERT_VRAM_MIB sets it, 0 turns it off.
    const std::uint64_t free_now = device_free();
    std::uint64_t expert_vram    = dsv4_expert_vram_bytes(free_now > need.checkpoints ? free_now - need.checkpoints : 0);
    if (const char* env = std::getenv("NINFER_NEMOCHONK_EXPERT_VRAM_MIB")) { expert_vram = std::strtoull(env, nullptr, 10) << 20; }
    instance->experts->set_device_cache_bytes(expert_vram);

    auto& resolution                         = instance->kv_capacity_resolution;
    resolution.mode                          = KvCapacityMode::Explicit;
    resolution.requested_context             = options.max_context;
    resolution.main_page_groups              = instance->program->memory_summary().kv_capacity_page_groups;
    resolution.maximum_main_page_groups      = resolution.main_page_groups;
    resolution.resolved_tokens               = options.max_context;
    resolution.runtime_reservation_bytes     = instance->forward->device_bytes() + need.checkpoints + instance->experts->device_bytes();
    resolution.available_after_weights_bytes = after_weights;
    resolution.available_after_startup_bytes = device_free();
    resolution.planned_slack_bytes = after_weights > resolution.runtime_reservation_bytes ? after_weights - resolution.runtime_reservation_bytes : 0;

    const auto& stats = instance->model->storage_stats();
    LoadSummary summary;
    summary.architecture         = std::string(models::architecture_name(models::Architecture::NemoChonk));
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
    summary.weight_formats       = {"mxfp4_up_down_record_v1", "bf16", "fp32"};
    return {std::move(instance), std::move(summary)};
}

} // namespace ninfer::runtime
