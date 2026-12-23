#pragma once

// Written for NInfer-3090.
//
// The instance behind the public Engine of every model on the shared Program (models/lane_program): DeepSeek-V4.1-Flash,
// NemoChonk and Nanbeige. The Engine core needs only the frontend and the Program; what they run on (the open
// artifact, weights, experts, forward) differs per model and belongs to its *_instance.cpp.

#include "models/lane_program/program.h"
#include "models/registry.h"
#include "ninfer/types.h"
#include "runtime/contract/resources.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::runtime {

struct LaneInstance {
    using ModelContract = models::lane_program::RuntimeTypes;
    using Device        = DeviceContext;

    // Members are destroyed bottom to top: ~Program waits for the forward, which `model_parts` owns.
    std::shared_ptr<void> model_parts;
    models::lane_program::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    // No prompt grafts: the Engine installs none for these models.
    std::vector<models::lane_program::CheckpointHandle> external_checkpoints;
    void install_external_checkpoints() noexcept {}
    std::unique_ptr<models::lane_program::Program> program;

    // `resources`: the artifact's tokenizer and chat template.
    LaneInstance(std::shared_ptr<void> parts, const models::qwen3_5::FrontendResources& resources, models::Architecture architecture,
                 const EngineOptions& options)
        : model_parts(std::move(parts)),
          frontend(models::qwen3_5::make_frontend(resources, {.chat_template_path  = options.chat_template_path,
                                                              .grammar_cache_bytes = options.grammar_cache_bytes,
                                                              .architecture        = architecture,
                                                              .vision_enabled      = false,
                                                              .max_context         = options.max_context})),
          capacity(options.max_context) {}
    LaneInstance(const LaneInstance&)            = delete;
    LaneInstance& operator=(const LaneInstance&) = delete;
};

struct ConstructedLanes {
    std::unique_ptr<LaneInstance> instance;
    LoadSummary load;
    bool drafting = false; // the model's draft layer runs (startup may drop drafts nobody asked for)
};

// Each checks the options its model supports, plans memory before anything is pinned or read, loads the weights and
// builds the forward and Program. `options` is the Engine's, normalized.
[[nodiscard]] ConstructedLanes construct_dsv4(const EngineOptions& options, DeviceContext& device);
[[nodiscard]] ConstructedLanes construct_nemochonk(const EngineOptions& options, DeviceContext& device);
[[nodiscard]] ConstructedLanes construct_nanbeige(const EngineOptions& options, DeviceContext& device);

// True when a NemoChonk artifact has the MTP layer to draft with; false for one it cannot read.
[[nodiscard]] bool nemochonk_artifact_has_mtp(const std::filesystem::path& artifact) noexcept;

} // namespace ninfer::runtime
