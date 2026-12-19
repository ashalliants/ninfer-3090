#pragma once

// Written for NInfer-3090. The pattern follows dsv4_instance.h.
//
// The Nanbeige model instance behind the public Engine: the dense weights resident on the device
// (no expert banks), the Qwen3.5 frontend it shares the tokenizer and chat template with, the
// forward and the Program. One lane, no context cache, no speculation.

#include "artifact/reader.h"
#include "models/nanbeige/execution/forward.h"
#include "models/nanbeige/model.h"
#include "models/nanbeige/program/dflash2_drafter.h"
#include "models/nanbeige/program/program.h"
#include "models/nanbeige/program/runtime_types.h"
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
    using ModelContract = models::nanbeige::RuntimeTypes;
    using Device        = DeviceContext;

    // Members are destroyed bottom to top: the Program and forward go before the weights.
    std::unique_ptr<artifact::Reader> reader;
    std::unique_ptr<models::nanbeige::Model> model;
    models::nanbeige::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::nanbeige::Forward> forward;
    // DFlash2 drafter (NB-017), borrowed by the Program: declared before it so it dies after it.
    std::vector<std::unique_ptr<models::nanbeige::DFlash2Drafter>> drafters; // one per lane (NB-026)
    std::unique_ptr<models::nanbeige::Program> program;
    // No prompt grafts: the Engine installs none for this model.
    std::vector<models::nanbeige::CheckpointHandle> external_checkpoints;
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

// True when the artifact's text component is Nanbeige. False for anything unreadable
// (the other constructions then report it).
[[nodiscard]] bool artifact_is_nanbeige(const std::filesystem::path& artifact) noexcept;

// Checks the options this model supports, plans before anything is pinned or read, loads the
// dense weights and builds the forward and Program. `options` is the Engine's, normalized.
[[nodiscard]] ConstructedNanbeige construct_nanbeige(const EngineOptions& options, DeviceContext& device);

} // namespace ninfer::runtime
