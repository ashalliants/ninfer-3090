#pragma once

// Written for NInfer-3090. The pattern follows dsv4_instance.h.
//
// The Nanbeige model instance behind the public Engine: the dense weights resident on the device
// (no expert banks), the Qwen3.5 frontend it shares the tokenizer and chat template with, the
// forward and the shared Program (models/lane_program). One lane, no context cache; n-gram copy drafts are optional.

#include "artifact/reader.h"
#include "models/lane_program/program.h"
#include "models/nanbeige/execution/forward.h"
#include "models/nanbeige/model.h"
#include "ninfer/types.h"
#include "runtime/contract/resources.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::runtime {

struct NanbeigeInstance {
    using ModelContract = models::lane_program::RuntimeTypes;
    using Device        = DeviceContext;

    // Members are destroyed bottom to top: the Program and forward go before the weights.
    std::unique_ptr<artifact::Reader> reader;
    std::unique_ptr<models::nanbeige::Model> model;
    models::lane_program::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::nanbeige::Forward> forward;
    std::unique_ptr<models::lane_program::Program> program;
    // No prompt grafts: the Engine installs none for this model.
    std::vector<models::lane_program::CheckpointHandle> external_checkpoints;
    void install_external_checkpoints() noexcept {}

    NanbeigeInstance(std::unique_ptr<artifact::Reader> reader, std::unique_ptr<models::nanbeige::Model> model, const EngineOptions& options);
    ~NanbeigeInstance();
    NanbeigeInstance(const NanbeigeInstance&)            = delete;
    NanbeigeInstance& operator=(const NanbeigeInstance&) = delete;
};

struct ConstructedNanbeige {
    std::unique_ptr<NanbeigeInstance> instance;
    LoadSummary load;
};

// Checks the options this model supports, plans before anything is pinned or read, loads the
// dense weights and builds the forward and Program. `options` is the Engine's, normalized.
[[nodiscard]] ConstructedNanbeige construct_nanbeige(const EngineOptions& options, DeviceContext& device);

} // namespace ninfer::runtime
