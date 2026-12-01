#pragma once

// The device form of the loaded LoRA adapters (models/qwen3_5/load/lora.h) and the places a text
// layer applies them. Each adapter takes one slot; a call's ops::LoraColumns says which slot each
// column (sequence) uses.
//
// Per layer there are up to five sites, each one ops::lora_apply call sharing one input:
//   attention input   x = the normalized mixer input   A = [q; k; v]  B: query, gate, key, value
//   mixer output      x = the gated attention output   A = o          B: the residual stream
//                       or the GDN's gated-norm output A = out_proj
//   FFN input         x = the normalized FFN input     A = [gate; up] B: the gate and up halves of
//                                                                        the SwiGLU plane (dense)
//   FFN output        x = the SwiGLU activation        A = down       B: the residual stream (dense)
//   shared down       x = the shared expert's SwiGLU   A = down       B: an update the shared
//                         activation (MoE)                               expert's sigmoid gate scales
//                                                                        into the residual stream
// The MoE layer's sparse-MoE Op is fused and keeps the shared expert's activation private, so the
// shared-down site recomputes it from the normalized FFN input (moe_shared_lora); only a pass that
// applies an adapter pays for that.
// Every adapter's rank is padded with zero rows to R, the largest loaded rank rounded up to 8, so
// the sections of a stacked A sit at multiples of R. A matrices are stored in the basis the base
// projection reads (lora_rotate_rows for a Hadamard-rotated Use); B carries the alpha / r scale.
// Matrices are BF16.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/qwen3_5/execution/parameters.h"
#include "ninfer/ops/lora.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

inline constexpr std::size_t kMaxLoraAdapters = static_cast<std::size_t>(ops::kLoraMaxAdapters);

struct LoraSiteOutput {
    std::array<const void*, ops::kLoraMaxAdapters> b{};
    std::int32_t rank_offset = 0;
    std::int32_t rank_count  = 0;
};

struct LoraSite {
    ops::LoraDown down;
    std::array<LoraSiteOutput, ops::kLoraMaxOutputs> outputs{};
    std::int32_t output_count = 0;

    // Whether some adapter in `columns` adapts this site. For a device selection (a decode round's
    // ingress, unknown on the host) whether any loaded adapter does: the decision then depends only
    // on the loaded adapters, so one captured graph serves every selection.
    [[nodiscard]] bool applies(const ops::LoraColumns& columns) const noexcept;
};

struct LoraBlock {
    LoraSite attention_input;
    LoraSite mixer_output;
    LoraSite ffn_input;
    LoraSite ffn_output;
    LoraSite shared_down;
};

struct LoraAdapterInfo {
    std::string name;
    std::uint64_t digest          = 0;
    std::int32_t rank             = 0;
    float scale                   = 0;
    std::uint32_t adapted_modules = 0;
    std::uint64_t parameter_count = 0;
};

struct LoraParameters {
    std::vector<LoraAdapterInfo> adapters; // slot order
    std::vector<LoraBlock> layers;
    std::int32_t rank = 0; // R
    DeviceBuffer storage;

    [[nodiscard]] std::size_t device_bytes() const noexcept { return storage.bytes; }
};

// Host staging of LoRA matrices as BF16 (round to nearest even) at 16-byte aligned element offsets,
// uploaded as one device buffer; pointer slots are fixed up to the uploaded matrices (LoraFixup).
// Shared by the models whose adapters fill LoraSites (Qwen3.5 dense, Qwen3.8-Flash-Next).
struct LoraFixup {
    const void** slot;
    std::size_t offset; // in BF16 elements
};

class LoraPacker {
public:
    // Appends `rows` rows of `width` values from `source` (row-major, `source_width` values per
    // row), padding every row to `width` and the matrix to `padded_rows` rows with zeros. Returns
    // the offset in BF16 elements.
    std::size_t add(const float* source, std::size_t rows, std::size_t source_width, std::size_t width,
                    std::size_t padded_rows);
    // A zero block of `count` values (an absent section of a stacked A).
    std::size_t zeros(std::size_t count);
    [[nodiscard]] const std::vector<std::uint16_t>& data() const noexcept { return data_; }
    // One device buffer holding data(), with every fixup's slot pointed at its matrix.
    [[nodiscard]] DeviceBuffer upload(const std::vector<LoraFixup>& fixups) const;

private:
    std::vector<std::uint16_t> data_;
};

// Loads every source, checks it against the model, and uploads the slots in source order. Throws
// std::invalid_argument for an invalid adapter, more than eight, or a duplicate or empty name.
[[nodiscard]] std::shared_ptr<const LoraParameters>
load_lora_parameters(const std::vector<LoraSource>& sources, const Parameters& parameters);

// The selection of a decode or verify round whose rows' slots are the device I32 [B] tensor `rows`
// (the round frame's ingress `lora`, one slot or -1 per batch row): the kernels read it when they
// run, so a graph captured with it serves any adapter selection. Width is set per call
// (TextContext::lora_columns).
[[nodiscard]] ops::LoraColumns lora_round_columns(const Tensor& rows);

// Applies one site to `outputs` (one per LoraSite output, in order) for the columns' slots.
void apply_lora_site(const LoraSite& site, const Tensor& x, std::span<Tensor> outputs,
                     const ops::LoraColumns& columns, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::models::qwen3_5::execution
