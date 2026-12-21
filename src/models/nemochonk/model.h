#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/model.h: the load
// is planned first (its byte counts are checked against free memory before anything is allocated) and then
// materialized. The dense weights go to the device; the routed-expert banks stay in the artifact file, and the
// expert cache (models/dsv4/execution/expert_source.h's FileExpertSource) reads their records on demand.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/dsv4/model.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/weights.h"
#include "models/qwen3_5/frontend/resources.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::nemochonk {

// The tokenizer (Tekken) and chat template are the Qwen3.5 frontend's.
using FrontendResources = qwen3_5::FrontendResources;
// A MoE block's bank left in the file: the expert cache reads record e at artifact_offset + e * record_stride.
using ExpertBank   = dsv4::ExpertBank;
using InstanceInfo = dsv4::InstanceInfo;

class LoadPlan {
public:
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    ~LoadPlan();

    [[nodiscard]] const TextConfig& config() const;
    [[nodiscard]] const TextWeights& weights() const;
    [[nodiscard]] const FrontendResources& resources() const;
    // Device bytes of the dense weights (everything but the expert banks).
    [[nodiscard]] std::uint64_t device_bytes() const;
    // Each MoE block's bank, in MoE-block order (BlockPlan::moe_index), then the MTP layer's when it is bound.
    [[nodiscard]] const std::vector<ExpertBank>& file_banks() const;
    // The name, shape and format of every bound parameter, in binding order (for tests and diagnostics).
    struct Parameter {
        std::string name;
        std::vector<std::uint64_t> shape;
        QType format = QType::BF16;
        bool in_file = false;
    };
    [[nodiscard]] std::vector<Parameter> parameters() const;

    struct Impl;

private:
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend LoadPlan plan_load(const artifact::Reader&, bool);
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
    [[nodiscard]] std::span<const ExpertBank> expert_banks() const noexcept { return banks_; }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept { return backing_.stats(); }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound, std::vector<ExpertBank> banks,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing);

    // Borrowers are declared after the backing they view, so they are destroyed first.
    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    std::vector<ExpertBank> banks_;
    FrontendResources resources_;
    InstanceInfo info_;
};

// True when the artifact's text component is NemoChonk.
[[nodiscard]] bool is_nemochonk(const artifact::Reader& reader);

// True when the artifact carries the MTP draft layer (its mtp component).
[[nodiscard]] bool has_mtp(const artifact::Reader& reader);

// Binds every text parameter (dense weights on the device, the expert banks left in the file) and the frontend
// resources, reading nothing but the resources. With `mtp` the MTP draft layer is bound too (its expert bank
// after the MoE blocks'); an artifact without one is refused.
[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, bool mtp = false);

// Materializes a plan: the dense weights are read into device memory.
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

} // namespace ninfer::models::nemochonk
