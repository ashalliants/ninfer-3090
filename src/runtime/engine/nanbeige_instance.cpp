// Written for NInfer-3090. The pattern follows dsv4_instance.cpp.
//
// Nanbeige, version one: the dense weights (BF16, ~8.3 GB) resident on the device, one lane, no
// context cache, no speculation. The forward runs the looped 22x2-layer model with per-visit KV
// caches; the Program drives it chunk by chunk.

#include "runtime/engine/nanbeige_instance.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/registry.h"
#include "runtime/engine/nanbeige_plan.h"
#include "runtime/engine/validate_options.h"

#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <string>

namespace ninfer::runtime {

bool artifact_is_nanbeige(const std::filesystem::path& artifact) noexcept {
    try {
        const artifact::Reader reader(artifact);
        return models::nanbeige::is_nanbeige(reader);
    } catch (...) {
        return false;
    }
}

NanbeigeInstance::NanbeigeInstance(std::unique_ptr<artifact::Reader> source_reader,
                                   std::unique_ptr<models::nanbeige::Model> source,
                                   const EngineOptions& options)
    : reader(std::move(source_reader)), model(std::move(source)),
      frontend(models::qwen3_5::make_frontend(model->resources(),
                                              {.chat_template_path  = options.chat_template_path,
                                               .grammar_cache_bytes = options.grammar_cache_bytes,
                                               .architecture        = models::Architecture::Nanbeige,
                                               .vision_enabled      = false,
                                               .max_context         = options.max_context})),
      capacity(options.max_context) {}

NanbeigeInstance::~NanbeigeInstance() = default;

ConstructedNanbeige construct_nanbeige(const EngineOptions& options, DeviceContext& device) {
    validate_engine_options(options);
    const NanbeigePlan wanted = plan_nanbeige_options(options);
    const auto start          = std::chrono::steady_clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    auto reader = std::make_unique<artifact::Reader>(options.artifact_path);
    if (!models::nanbeige::is_nanbeige(*reader)) { throw std::invalid_argument("artifact is not a Nanbeige model"); }
    inspect.complete();

    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    auto plan = models::nanbeige::plan_load(*reader, false);
    binding.complete();
    const auto& config = plan.config();
    check_nanbeige_context(wanted.max_context, config.max_position_embeddings);
    const std::uint64_t dense = plan.device_bytes();

    const auto device_free = [] {
        std::size_t free_bytes = 0, total_bytes = 0;
        return cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess ? static_cast<std::uint64_t>(free_bytes) : std::uint64_t{0};
    };
    if (const std::uint64_t free_before = device_free(); free_before != 0 && dense > free_before) {
        throw std::invalid_argument("Nanbeige: the dense weights need " + std::to_string(dense) +
                                    " bytes but only " + std::to_string(free_before) +
                                    " are free on the device: free device memory or use a larger device");
    }
    auto model = models::nanbeige::materialize_model(std::move(plan), device, &options.startup_observer);
    device.synchronize();
    const std::uint64_t after_weights = device_free();

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<NanbeigeInstance>(std::move(reader), std::move(model), options);
    frontend.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    // DFlash2 (NB-017): load the release before the Forward so its taps can be configured.
    std::unique_ptr<models::dflash2::Release> draft_release;
    if (wanted.dflash2_enabled) {
        const auto& mc = instance->model->config();
        draft_release  = models::dflash2::Release::load(
            wanted.draft_model_dir, {mc.hidden_size, mc.vocab_size, mc.vocab_size});
        models::nanbeige::DFlash2Drafter::check(draft_release->config(), mc);
    }
    models::nanbeige::ForwardOptions forward_options;
    forward_options.limits = {.max_context = wanted.max_context,
                              .max_chunk = wanted.prefill_chunk,
                              .max_sequences = std::max<std::uint32_t>(options.max_concurrency, 1)};
    forward_options.kv_storage = wanted.kv_storage;
    if (draft_release != nullptr) {
        forward_options.drafter_tap_visits = draft_release->config().target_visits;
    }
    try {
        instance->forward =
            std::make_unique<models::nanbeige::Forward>(*instance->model, forward_options, device.stream);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("Nanbeige: the forward's state and workspace for --max-context ") +
                                 std::to_string(wanted.max_context) + " and --prefill-chunk " +
                                 std::to_string(wanted.prefill_chunk) +
                                 " do not fit in device memory (" + error.what() +
                                 "): lower --max-context or --prefill-chunk");
    }
    models::nanbeige::ProgramOptions program_options;
    program_options.max_context   = wanted.max_context;
    program_options.prefill_chunk = wanted.prefill_chunk;
    program_options.token_domain  = instance->model->config().vocab_size;
    program_options.ngram_draft_tokens = wanted.ngram_draft_tokens;
    program_options.ngram_min_match    = wanted.ngram_min_match;
    program_options.max_concurrency    = std::max<std::uint32_t>(options.max_concurrency, 1);
    instance->program             = std::make_unique<models::nanbeige::Program>(*instance->forward, device, program_options);
    if (draft_release != nullptr) {
        const auto& mc = instance->model->config();
        const std::uint32_t n_lanes = std::max<std::uint32_t>(options.max_concurrency, 1);
        instance->drafters.reserve(n_lanes);
        for (std::uint32_t lane = 0; lane < n_lanes; ++lane) {
            instance->drafters.push_back(std::make_unique<models::nanbeige::DFlash2Drafter>(
                *draft_release, mc, static_cast<std::int32_t>(mc.vocab_size), *instance->forward,
                *instance->model, device.stream, options.use_cuda_graph, lane));
            instance->program->set_drafter(instance->drafters.back().get(), lane);
        }
    }
    program.complete();
    device.synchronize();

    auto& resolution                      = instance->kv_capacity_resolution;
    resolution.mode                       = KvCapacityMode::Explicit;
    resolution.requested_context          = options.max_context;
    resolution.main_page_groups           = instance->program->memory_summary().kv_capacity_page_groups;
    resolution.maximum_main_page_groups   = resolution.main_page_groups;
    resolution.resolved_tokens            = options.max_context;
    resolution.runtime_reservation_bytes  = instance->forward->device_bytes();
    resolution.available_after_weights_bytes = after_weights;
    resolution.available_after_startup_bytes = device_free();
    resolution.planned_slack_bytes =
        after_weights > resolution.runtime_reservation_bytes ? after_weights - resolution.runtime_reservation_bytes : 0;

    const auto& stats = instance->model->storage_stats();
    LoadSummary summary;
    summary.architecture         = std::string(models::architecture_name(models::Architecture::Nanbeige));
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
    summary.weight_formats       = {"bf16", "fp32"};
    return {std::move(instance), std::move(summary)};
}

} // namespace ninfer::runtime
