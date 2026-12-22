#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/model.h: the load
// is planned first (its byte counts are checked against free memory before anything is allocated) and then
// materialized. The dense weights go to the device (the token embedding to pinned, mapped RAM); the routed-expert banks stay in the artifact file, and the
// expert cache (models/dsv4/execution/expert_source.h's FileExpertSource) reads their records on demand.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "core/weight_view.h"
#include "ninfer/ops/nemochonk_linear.h"
#include "models/dsv4/model.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/weights.h"
#include "models/qwen3_5/frontend/resources.h"

#include <cstdint>
#include <functional>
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

// A dense matrix left out of the BF16 arena and encoded at load in fewer bytes, every value kept
// (include/ninfer/ops/nemochonk_linear.h). One with a value the code cannot hold stays BF16, in its own memory.
struct CodedWeight {
    WeightId id;
    ops::NemochonkCodedMatrix matrix;
    std::uint64_t artifact_offset = 0; // its BF16 rows in the file
};

// What reading and encoding them took, beside the materializer's own counts.
struct CodedLoadStats {
    std::uint64_t read_bytes    = 0;
    std::uint64_t staging_bytes = 0;
    double seconds              = 0.0;
    std::uint32_t coded = 0, kept_bf16 = 0; // matrices
};

// Told the device bytes the matrices that do not fit their code need as BF16, on top of LoadPlan::device_bytes(), before
// they are allocated. Throws when there is no room for them.
using FallbackCheck = std::function<void(std::uint64_t bytes)>;

struct LoadOptions {
    // NINFER_NEMOCHONK_CODED=0 turns the coded matrices off. sm_70 has none: its BF16 linears sum in another order.
    bool coded_weights = coded_weights_by_default();
    bool mtp = false; // bind the MTP draft layer
    [[nodiscard]] static bool coded_weights_by_default();
};

class LoadPlan {
public:
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    ~LoadPlan();

    [[nodiscard]] const TextConfig& config() const;
    [[nodiscard]] const TextWeights& weights() const;
    [[nodiscard]] const FrontendResources& resources() const;
    // Device bytes of the dense weights (everything but the expert banks), every coded matrix in its code: which ones have
    // a value outside it is known only once they are read (FallbackCheck).
    [[nodiscard]] std::uint64_t device_bytes() const;
    // Bytes of the dense weights kept in pinned, mapped RAM (the token embedding).
    [[nodiscard]] std::uint64_t pinned_bytes() const;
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
    friend LoadPlan plan_load(const artifact::Reader&, const LoadOptions&);
    friend std::unique_ptr<class Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*, const FallbackCheck&);
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    // The coded form of a matrix, null for one held as BF16 (weight(id) is its view; a coded one has none).
    [[nodiscard]] const ops::NemochonkCodedMatrix* coded(WeightId id) const noexcept;
    [[nodiscard]] const CodedLoadStats& coded_load_stats() const noexcept { return coded_load_; }
    [[nodiscard]] std::span<const ExpertBank> expert_banks() const noexcept { return banks_; }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept { return backing_.stats(); }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*, const FallbackCheck&);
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
    // Reads and encodes `coded` (load.cpp).
    void load_coded(const artifact::Reader& reader, std::vector<CodedWeight> coded, const StartupObserver* observer, const FallbackCheck& check);

    std::vector<CodedWeight> coded_;
    DeviceBuffer coded_memory_;
    // The matrices that did not fit their code, as BF16.
    std::vector<DeviceBuffer> kept_memory_;
    std::vector<std::unique_ptr<WeightParent>> kept_parents_;
    CodedLoadStats coded_load_;
};

// True when the artifact's text component is NemoChonk.
[[nodiscard]] bool is_nemochonk(const artifact::Reader& reader);

// True when the artifact carries the MTP draft layer (its mtp component).
[[nodiscard]] bool has_mtp(const artifact::Reader& reader);

// Binds every text parameter (dense weights on the device, the expert banks left in the file) and the frontend
// resources, reading nothing but the resources. LoadOptions::mtp binds the MTP draft layer too (its expert bank after the
// MoE blocks'); an artifact without one is refused.
[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, const LoadOptions& options = {});

// Materializes a plan: the dense weights are read into device memory. `check` (may be empty) runs before any matrix falls
// back to BF16; what it throws ends the load.
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr, const FallbackCheck& check = {});

} // namespace ninfer::models::nemochonk
