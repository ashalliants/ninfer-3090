#pragma once

// Written for NInfer-3090. The pattern follows src/models/dsv4/model.h: the load is planned first (the
// RAM ledger reads the plan's sizes before anything is pinned) and then materialized. Nanbeige is dense
// (no expert banks), so the Model is the dsv4 one minus the banks.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/nanbeige/config.h"
#include "models/nanbeige/weights.h"
#include "models/qwen3_5/frontend/resources.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ninfer::models::nanbeige {

// The tokenizer and chat template are the Qwen3.5 frontend's.
using FrontendResources = qwen3_5::FrontendResources;

struct InstanceInfo {
    std::string name;
    artifact::ArtifactId artifact_id{};
};

class LoadPlan {
public:
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    ~LoadPlan();

    [[nodiscard]] const TextConfig& config() const;
    [[nodiscard]] const FrontendResources& resources() const;
    // Device bytes of the dense weights.
    [[nodiscard]] std::uint64_t device_bytes() const;
    // Pinned host bytes (no pinned host banks for a dense model).
    [[nodiscard]] std::uint64_t pinned_bytes() const;

    struct Impl;

private:
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend LoadPlan plan_load(const artifact::Reader&, bool);
    friend class Model;
    friend std::unique_ptr<class Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept { return backing_.stats(); }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound, FrontendResources resources,
          InstanceInfo info, artifact::MaterializedArtifact backing);

    // Borrowers are declared after the backing they view, so they are destroyed first.
    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    FrontendResources resources_;
    InstanceInfo info_;
};

// True when the artifact's text component is Nanbeige.
[[nodiscard]] bool is_nanbeige(const artifact::Reader& reader);

// Binds every parameter (dense weights on the device) and the frontend resources, reading nothing but the
// resources.
[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, bool in_file = false);

// Materializes a plan. Device memory is allocated before the pinned block.
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

} // namespace ninfer::models::nanbeige
