#include "models/qwen4_exp/execution/lora.h"

#include "ninfer/ops/direction_project.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4_exp::execution {
namespace {

using qwen3_5::execution::LoraFixup;
using qwen3_5::execution::LoraPacker;
using qwen3_5::execution::LoraSite;

struct Packed {
    LoraPacker packer;
    std::vector<LoraFixup> fixups;
    std::vector<float> routed; // directions [slots][layers][H], then coefficients [slots][layers][2]
};

// Lays out every site of `out` and stages the matrices (and the routed ablation) in `packed`.
void pack(const std::vector<std::shared_ptr<const LoraAdapter>>& adapters, const TextConfig& config, LoraTable& out,
          Packed& packed) {
    if (adapters.size() > kMaxLoraAdapters) { throw std::invalid_argument("at most 8 LoRA adapters can be loaded"); }
    std::int32_t rank = 0;
    bool routed       = false;
    for (const auto& adapter : adapters) {
        if (adapter->adapted_modules > 0) { rank = std::max(rank, (adapter->rank + 7) / 8 * 8); }
        routed = routed || adapter->routed_layers > 0;
        out.adapters.push_back({.name            = adapter->name,
                                .digest          = adapter->digest,
                                .rank            = adapter->rank,
                                .scale           = adapter->scale,
                                .adapted_modules = adapter->adapted_modules,
                                .parameter_count = adapter->parameter_count});
    }
    const std::size_t L = config.num_hidden_layers, H = config.hidden_size, R = static_cast<std::size_t>(rank);
    const std::size_t slots = adapters.size();
    out.rank         = rank;
    out.layer_count  = static_cast<std::int32_t>(L);
    out.hidden       = static_cast<std::int32_t>(H);
    out.widest_input = static_cast<std::int32_t>(lora_widest_input(config));
    out.layers.resize(L);
    out.routed_active.assign(L, 0);
    if (routed) { packed.routed.assign(slots * L * H + slots * L * 2, 0.0f); }

    // The head: one output, the logits, read at the same padded rank.
    out.head.down.rank    = rank;
    out.head.output_count = 1;
    out.head.outputs[0]   = {.rank_offset = 0, .rank_count = rank};
    for (std::size_t slot = 0; slot < slots; ++slot) {
        if (!adapters[slot]->head) { continue; }
        const qwen3_5::LoraPair& pair = *adapters[slot]->head;
        const auto in = static_cast<std::size_t>(pair.in), r = static_cast<std::size_t>(pair.rank),
                   n  = static_cast<std::size_t>(pair.out);
        packed.fixups.push_back({&out.head.down.a[slot], packed.packer.add(pair.a.data(), r, in, in, R)});
        packed.fixups.push_back({&out.head.outputs[0].b[slot], packed.packer.add(pair.b.data(), n, r, R, n)});
    }

    for (std::size_t layer = 0; layer < L; ++layer) {
        LoraBlock& block = out.layers[layer];
        for (LoraSite* site : {&block.mixer_output, &block.ffn_down}) {
            site->down.rank    = rank;
            site->output_count = 1;
            site->outputs[0]   = {.rank_offset = 0, .rank_count = rank};
        }
        for (std::size_t slot = 0; slot < slots; ++slot) {
            const LoraLayer& modules = adapters[slot]->layers[layer];
            const auto add = [&](LoraSite& site, const qwen3_5::LoraPair& pair) {
                const auto in = static_cast<std::size_t>(pair.in), r = static_cast<std::size_t>(pair.rank),
                           n  = static_cast<std::size_t>(pair.out);
                packed.fixups.push_back({&site.down.a[slot], packed.packer.add(pair.a.data(), r, in, in, R)});
                packed.fixups.push_back({&site.outputs[0].b[slot], packed.packer.add(pair.b.data(), n, r, R, n)});
            };
            if (modules.mixer_output) { add(block.mixer_output, *modules.mixer_output); }
            if (modules.ffn_down) { add(block.ffn_down, *modules.ffn_down); }
            if (modules.routed) {
                out.routed_active[layer] = 1;
                std::copy(modules.routed->direction.begin(), modules.routed->direction.end(),
                          packed.routed.begin() + static_cast<std::ptrdiff_t>((slot * L + layer) * H));
                packed.routed[slots * L * H + (slot * L + layer) * 2] = modules.routed->strength;
            }
        }
    }
}

} // namespace

std::uint32_t lora_widest_input(const TextConfig& config) {
    return std::max({config.gdn.value_width(), config.attention.query_width(),
                     config.moe ? config.moe->shared_intermediate : config.dense->intermediate, config.hidden_size});
}

std::size_t LoraTable::site_workspace_bytes(std::int32_t columns) const {
    if (rank == 0) { return 0; }
    return ops::lora_workspace_bytes(rank, widest_input, columns);
}

std::size_t lora_table_bytes(const std::vector<std::shared_ptr<const LoraAdapter>>& adapters,
                             const TextConfig& config) {
    if (adapters.empty()) { return 0; }
    LoraTable table;
    Packed packed;
    pack(adapters, config, table, packed);
    return std::max<std::size_t>(packed.packer.data().size() * sizeof(std::uint16_t), 16) +
           packed.routed.size() * sizeof(float);
}

std::shared_ptr<const LoraTable> load_lora_table(const std::vector<std::shared_ptr<const LoraAdapter>>& adapters,
                                                 const TextConfig& config) {
    if (adapters.empty()) { return nullptr; }
    auto out = std::make_shared<LoraTable>();
    Packed packed;
    pack(adapters, config, *out, packed);
    out->matrices = packed.packer.upload(packed.fixups);
    if (!packed.routed.empty()) {
        out->routed = DeviceBuffer(packed.routed.size() * sizeof(float));
        out->routed.copy_from_host(packed.routed.data(), out->routed.bytes);
        const auto* base         = static_cast<const float*>(out->routed.p);
        out->routed_directions   = base;
        out->routed_coefficients = base + adapters.size() * config.num_hidden_layers * config.hidden_size;
    }
    return out;
}

LoraCall lora_call(const Tensor& slots, std::int32_t width) {
    LoraCall call;
    if (slots.data == nullptr) { return call; }
    if (slots.dtype != DType::I32 || slots.ne[0] < 1 || slots.ne[0] > ops::kLoraMaxRows || slots.numel() != slots.ne[0] ||
        width < 1) {
        throw std::logic_error("a call's LoRA selection must be a device I32 [rows] with rows in [1, 64]");
    }
    call.columns.rows        = slots.ne[0];
    call.columns.width       = width;
    call.columns.device_slot = static_cast<const std::int32_t*>(slots.data);
    return call;
}

void apply_lora(const LoraSite& site, const Tensor& x, Tensor& y, const LoraCall& call, WorkspaceArena& workspace,
                cudaStream_t stream) {
    if (!call.any()) { return; }
    Tensor outputs[] = {y};
    qwen3_5::execution::apply_lora_site(site, x, outputs, call.columns, workspace, stream);
}

// The most columns one direction_project launch takes (its grid's y limit).
constexpr std::int32_t kRoutedLaunchColumns = 65535;

void apply_routed_ablation(const LoraTable& table, std::uint32_t layer, Tensor& outputs, std::int32_t top_k,
                           const LoraCall& call, cudaStream_t stream) {
    if (!call.any() || table.routed_directions == nullptr || layer >= table.routed_active.size() ||
        table.routed_active[layer] == 0) {
        return;
    }
    const std::int64_t set_stride = static_cast<std::int64_t>(table.layer_count) * table.hidden;
    const float* direction        = table.routed_directions + static_cast<std::int64_t>(layer) * table.hidden;
    const float* coefficients     = table.routed_coefficients + static_cast<std::int64_t>(layer) * 2;
    const std::int64_t coefficient_stride = static_cast<std::int64_t>(table.layer_count) * 2;
    // Each sequence owns top_k * width consecutive columns. direction_project takes at most
    // kRoutedLaunchColumns per launch, and a prefill chunk's top_k * T can be more (10 * 8192), so the
    // columns go in launches of whole sequences, or of pieces of one sequence when a single sequence
    // is wider; each launch's selector pointer starts at its first sequence.
    const std::int32_t per_row = top_k * call.columns.width;
    const std::int32_t total   = outputs.ne[1];
    if (per_row <= 0 || total % per_row != 0) {
        throw std::invalid_argument("Qwen4Exp routed ablation: the outputs are not top_k * width columns per sequence");
    }
    if (per_row <= kRoutedLaunchColumns) {
        const std::int32_t step = kRoutedLaunchColumns / per_row * per_row;
        for (std::int32_t start = 0; start < total; start += step) {
            Tensor part = outputs.slice(1, start, std::min(step, total - start));
            ops::direction_project(part, /*streams=*/1, direction, set_stride, coefficients, coefficient_stride,
                                   call.columns.device_slot + start / per_row, per_row, stream);
        }
        return;
    }
    for (std::int32_t row = 0; row < total / per_row; ++row) {
        for (std::int32_t start = 0; start < per_row; start += kRoutedLaunchColumns) {
            const std::int32_t length = std::min(kRoutedLaunchColumns, per_row - start);
            Tensor part = outputs.slice(1, row * per_row + start, length);
            ops::direction_project(part, /*streams=*/1, direction, set_stride, coefficients, coefficient_stride,
                                   call.columns.device_slot + row, length, stream);
        }
    }
}

} // namespace ninfer::models::qwen4_exp::execution
