#pragma once

// The device form of the Qwen4Exp models' LoRA adapters (models/qwen4_exp/lora.h) and where the
// forward pass applies them. Each adapter takes one slot (the order of --lora); a call's selection
// is a device I32 per sequence (the adapter slot, or -1 for the base model), so a captured graph
// serves every selection.
//
// Per layer, two LoRA sites (ops::lora_apply through qwen3_5::execution::LoraSite, one output each):
//   mixer output   x = the GDN's gated-norm output, or the attention's gated output   B: [hidden]
//   ffn down       x = the shared expert's (or the dense FFN's) SwiGLU activation    B: [hidden]
// one more after the final norm:
//   head           x = the final hidden state (the head's BF16 input)              B: [vocab], into
//                                                                                     the FP32 logits
// and the routed ablation: ops::direction_project on the routed experts' outputs [hidden, K * T]
// before the combine, strength p = the layer's strength (0 for a slot without one, which leaves its
// columns untouched).

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/qwen3_5/execution/lora.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/lora.h"
#include "ninfer/ops/lora.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::qwen4_exp::execution {

inline constexpr std::size_t kMaxLoraAdapters = static_cast<std::size_t>(ops::kLoraMaxAdapters);

struct LoraBlock {
    qwen3_5::execution::LoraSite mixer_output;
    qwen3_5::execution::LoraSite ffn_down;
};

struct LoraTable {
    std::vector<qwen3_5::execution::LoraAdapterInfo> adapters; // slot order
    std::vector<LoraBlock> layers;
    // lm_head: the selected adapter's update of the FP32 logits; no adapter's A when none adapts it
    // (the site then launches nothing).
    qwen3_5::execution::LoraSite head;
    std::int32_t rank = 0; // R: the largest adapter rank rounded up to 8 (0: no LoRA module at all)
    DeviceBuffer matrices;
    // Routed ablation: FP32 directions [slots][layers][hidden] and (strength, 0) pairs
    // [slots][layers][2]; null when no adapter has one.
    DeviceBuffer routed;
    const float* routed_directions   = nullptr;
    const float* routed_coefficients = nullptr;
    std::vector<std::uint8_t> routed_active; // per layer: some adapter ablates its routed experts
    std::int32_t layer_count = 0;
    std::int32_t hidden      = 0;
    std::int32_t widest_input = 0; // the largest site input K (for the workspace)

    [[nodiscard]] std::size_t device_bytes() const noexcept { return matrices.bytes + routed.bytes; }
    // Workspace one site needs at `columns` columns (ops::lora_workspace_bytes at the widest input).
    [[nodiscard]] std::size_t site_workspace_bytes(std::int32_t columns) const;
};

// The widest input K of any LoRA site (the workspace's): the mixer outputs', the FFN down's or the
// head's (hidden).
[[nodiscard]] std::uint32_t lora_widest_input(const TextConfig& config);

// The bytes load_lora_table uploads for `adapters` (planned before anything is allocated).
[[nodiscard]] std::size_t lora_table_bytes(const std::vector<std::shared_ptr<const LoraAdapter>>& adapters,
                                           const TextConfig& config);

// Packs and uploads every adapter into its slot (the vector's order). Throws std::invalid_argument
// for more than eight adapters.
[[nodiscard]] std::shared_ptr<const LoraTable>
load_lora_table(const std::vector<std::shared_ptr<const LoraAdapter>>& adapters, const TextConfig& config);

// A call's selection: `rows` sequences of `width` columns each, sequence r using the adapter slot in
// device I32 `slots[r]` (negative: none). The kernels read the slots when they run.
struct LoraCall {
    ops::LoraColumns columns; // rows, width, device_slot; rows == 0: the call selects nothing
    [[nodiscard]] bool any() const noexcept { return columns.rows > 0; }
};
[[nodiscard]] LoraCall lora_call(const Tensor& slots, std::int32_t width);

// Applies `site` to `y` (BF16 [hidden, T], or the head's FP32 logits [vocab, T]) from `x` (BF16
// [K, T]); nothing when the call selects nothing or no loaded adapter adapts the site. Workspace
// from `workspace`.
void apply_lora(const qwen3_5::execution::LoraSite& site, const Tensor& x, Tensor& y, const LoraCall& call,
                WorkspaceArena& workspace, cudaStream_t stream);

// Applies layer `layer`'s routed ablation to the routed experts' outputs `outputs` (BF16
// [hidden, top_k * T], column t * top_k + s), each sequence's top_k * width columns by its slot.
void apply_routed_ablation(const LoraTable& table, std::uint32_t layer, Tensor& outputs, std::int32_t top_k,
                           const LoraCall& call, cudaStream_t stream);

} // namespace ninfer::models::qwen4_exp::execution
