#pragma once

// Written for NInfer-3090. Inkling-2-Mini's DFlash2 drafter (docs/maintainer/inkling2-model.md, "DFlash2 drafter";
// incoai/Inkling-2-Mini-DFlash2): the shared dflash2::Program (models/dflash2/program.h) as an Inkling-2 Drafter. It
// lends the program the target's embedding, normed by its embedding norm, and its head: the target's Q8 re-encoding
// (--dense-q8), the drafter's own 4-bit copy, or the BF16 head.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/dflash2/program.h"
#include "models/dflash2/release.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program/drafter.h"
#include "ninfer/ops/dspark_fp32.h"
#include "ninfer/ops/projection_fp32.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::inkling2 {

using DFlash2Config  = dflash2::Config;
using DFlash2Release = dflash2::Release;

// Reads the release (dflash2::Release::load) and checks it drafts for Inkling-2: its last tap is the text Program's
// final normed state (target_layer_ids ending in num_layer_visits, as DSpark's), and its selector is softcapped.
[[nodiscard]] std::unique_ptr<DFlash2Release> load_dflash2_release(const std::filesystem::path& directory, const TextConfig& text);

class DFlash2Program final : public Drafter {
public:
    // max_chunk is the most positions one extend() takes (at most max_context and the sliding window). head_q8,
    // kv_fp16, head_copy and workspace as DSparkProgram's (the target's Q8 head when it has one; FP16 context rings;
    // the drafter's own 4-bit head copy).
    DFlash2Program(const Model& model, const DFlash2Release& release, std::int32_t max_context, std::int32_t max_chunk, cudaStream_t stream,
                   const ops::Q8Weight* head_q8 = nullptr, bool kv_fp16 = false, bool head_copy = true, DeviceSpan workspace = {});
    [[nodiscard]] static std::size_t workspace_bytes(const Model& model, const DFlash2Config& config, std::int32_t max_chunk);

    void reset() noexcept override { program_->reset(); }
    [[nodiscard]] std::int64_t position() const noexcept override { return program_->position(); }
    [[nodiscard]] std::int32_t max_chunk() const noexcept override { return program_->max_chunk(); }
    [[nodiscard]] const std::vector<std::uint32_t>& tap_visits() const noexcept override { return program_->config().target_visits; }
    [[nodiscard]] std::int32_t max_drafts() const noexcept override { return program_->max_drafts(); }

    void extend(std::span<const Tensor> taps, std::int32_t n) override { program_->extend(taps, n); }
    std::vector<std::int32_t> draft(std::int32_t anchor, std::int32_t n, const ops::DraftPick* pick = nullptr,
                                    std::span<const double> canonical = {}, std::vector<float>* probs = nullptr) override {
        return program_->draft(anchor, n, pick, canonical, probs);
    }

    [[nodiscard]] std::size_t snapshot_bytes() const override { return program_->snapshot_bytes(); }
    void save(Snapshot& snapshot) override;
    void save_async(Snapshot& snapshot, cudaStream_t copy) override;
    void restore(const Snapshot& snapshot) override;

private:
    const Model& model_;
    // The base logits' head: the target's Q8 re-encoding, the drafter's 4-bit copy, or the BF16 head.
    DeviceBuffer head_memory_;
    ops::Q8Weight head_q8_{};
    ops::Q4Matrix head_q4_{};
    ops::DenseMatrix head_bf16_{};
    std::unique_ptr<dflash2::Program> program_;
};

} // namespace ninfer::models::inkling2
