#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows dsv4_instance.h.
//
// The NemoChonk model instance behind the public Engine: the artifact (kept open: the routed experts are read from
// it), the dense weights on the device, the Qwen3.5 frontend (Tekken tokenizer, Mistral 5 chat template), the routed
// experts (resident: every record in a VRAM frame or pinned RAM, decode rounds as CUDA graphs; or file-backed: a
// pinned cache read on demand), the forward (one slot per lane) and DeepSeek-V4's Program over it.

#include "artifact/reader.h"
#include "models/dsv4/execution/expert_source.h"
#include "models/dsv4/program/program.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/execution/resident_experts.h"
#include "models/nemochonk/model.h"
#include "ninfer/types.h"
#include "runtime/contract/resources.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::runtime {

struct NemochonkInstance {
    // The Program, and so every type the Engine core sees, is DeepSeek-V4's (here with one lane per forward slot).
    using ModelContract = models::dsv4::RuntimeTypes;
    using Device        = DeviceContext;

    // Members are destroyed bottom to top: the Program, forward and expert source go before the weights and the
    // open artifact they read.
    std::unique_ptr<artifact::Reader> reader;
    std::unique_ptr<models::nemochonk::Model> model;
    models::dsv4::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::dsv4::FileExpertSource> experts;              // file-backed mode
    std::unique_ptr<models::nemochonk::ResidentExperts> resident_experts; // resident mode
    std::unique_ptr<models::nemochonk::Forward> forward;
    std::unique_ptr<models::dsv4::Program> program;
    // No prompt grafts: the Engine installs none for this model.
    std::vector<models::dsv4::CheckpointHandle> external_checkpoints;
    void install_external_checkpoints() noexcept {}

    NemochonkInstance(std::unique_ptr<artifact::Reader> reader, std::unique_ptr<models::nemochonk::Model> model,
                      const EngineOptions& options);
    ~NemochonkInstance();
    NemochonkInstance(const NemochonkInstance&)            = delete;
    NemochonkInstance& operator=(const NemochonkInstance&) = delete;
};

struct ConstructedNemochonk {
    std::unique_ptr<NemochonkInstance> instance;
    LoadSummary load;
};

// True when the artifact's text component is a NemoChonk config. False for anything unreadable (the other
// constructions then report it).
[[nodiscard]] bool artifact_is_nemochonk(const std::filesystem::path& artifact) noexcept;

// Checks the options this model supports, plans host and device memory before anything is pinned or read, loads
// the dense weights and builds the expert cache, forward and Program. `options` is the Engine's, normalized.
[[nodiscard]] ConstructedNemochonk construct_nemochonk(const EngineOptions& options, DeviceContext& device);

} // namespace ninfer::runtime
