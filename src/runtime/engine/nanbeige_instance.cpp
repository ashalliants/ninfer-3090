// Written for NInfer-3090. The pattern follows dsv4_instance.cpp.
//
// Nanbeige, version one: the dense weights (BF16, ~8.3 GB) resident on the device, one lane, no
// context cache. The forward runs the looped 22x2-layer model with per-visit KV
// caches; the Program drives it chunk by chunk.

#include "runtime/engine/lane_instance.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/nanbeige/execution/forward.h"
#include "models/nanbeige/model.h"
#include "models/registry.h"
#include "runtime/engine/instance_report.h"
#include "runtime/engine/nanbeige_plan.h"
#include "runtime/engine/validate_options.h"

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>

namespace ninfer::runtime {

static_assert(kNanbeigeMaxNgramDrafts < models::lane_program::kMaxRowTokens);

namespace {

// Destroyed bottom to top: the forward goes before the weights.
struct NanbeigeParts {
    std::unique_ptr<artifact::Reader> reader;
    std::unique_ptr<models::nanbeige::Model> model;
    std::unique_ptr<models::nanbeige::Forward> forward;
};

} // namespace

ConstructedLanes construct_nanbeige(const EngineOptions& options, DeviceContext& device) {
    validate_engine_options(options, ModelProgram::Nanbeige);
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
    check_context_positions(kNanbeigeName, wanted.max_context, config.max_position_embeddings);
    const std::uint64_t dense = plan.device_bytes();

    if (const std::uint64_t free_before = device_free_bytes(); free_before != 0 && dense > free_before) {
        throw std::invalid_argument("Nanbeige: the dense weights need " + std::to_string(dense) +
                                    " bytes but only " + std::to_string(free_before) +
                                    " are free on the device: free device memory or use a larger device");
    }
    auto model = models::nanbeige::materialize_model(std::move(plan), device, &options.startup_observer);
    device.synchronize();
    const std::uint64_t after_weights = device_free_bytes();

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto parts    = std::make_shared<NanbeigeParts>(std::move(reader), std::move(model));
    auto instance = std::make_unique<LaneInstance>(parts, parts->model->resources(), models::Architecture::Nanbeige, options);
    frontend.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::nanbeige::ForwardOptions forward_options;
    forward_options.limits = {.max_context = wanted.max_context, .max_chunk = wanted.prefill_chunk};
    try {
        parts->forward =
            std::make_unique<models::nanbeige::Forward>(*parts->model, forward_options, device.stream);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("Nanbeige: the forward's state and workspace for --max-context ") +
                                 std::to_string(wanted.max_context) + " and --prefill-chunk " +
                                 std::to_string(wanted.prefill_chunk) +
                                 " do not fit in device memory (" + error.what() +
                                 "): lower --max-context or --prefill-chunk");
    }
    models::lane_program::ProgramOptions program_options;
    program_options.model_name    = kNanbeigeName;
    program_options.max_context   = wanted.max_context;
    program_options.prefill_chunk = wanted.prefill_chunk;
    program_options.token_domain  = parts->model->config().unpadded_vocab_size;
    program_options.ngram_draft_tokens = wanted.ngram_draft_tokens;
    program_options.ngram_min_match    = wanted.ngram_min_match;
    instance->program             = std::make_unique<models::lane_program::Program>(*parts->forward, device, program_options);
    program.complete();
    device.synchronize();

    instance->kv_capacity_resolution = explicit_kv_resolution(wanted.max_context, instance->program->memory_summary().kv_capacity_page_groups,
                                                              parts->forward->device_bytes(), after_weights);
    LoadSummary summary = base_load_summary(models::Architecture::Nanbeige, parts->model->info().name, parts->model->info().artifact_id,
                                            parts->model->storage_stats(), start);
    summary.weight_formats = {"bf16", "fp32"};
    return {std::move(instance), std::move(summary)};
}

} // namespace ninfer::runtime
