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
    out.widest_input = static_cast<std::int32_t>(
        std::max({config.gdn.value_width(), config.attention.query_width(), config.moe.shared_intermediate}));
    out.layers.resize(L);
    out.routed_active.assign(L, 0);
    if (routed) { packed.routed.assign(slots * L * H + slots * L * 2, 0.0f); }

    for (std::size_t layer = 0; layer < L; ++layer) {
        LoraBlock& block = out.layers[layer];
        for (LoraSite* site : {&block.mixer_output, &block.shared_down}) {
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
            if (modules.shared_down) { add(block.shared_down, *modules.shared_down); }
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

void apply_routed_ablation(const LoraTable& table, std::uint32_t layer, Tensor& outputs, std::int32_t top_k,
                           const LoraCall& call, cudaStream_t stream) {
    if (!call.any() || table.routed_directions == nullptr || layer >= table.routed_active.size() ||
        table.routed_active[layer] == 0) {
        return;
    }
    const std::int64_t set_stride = static_cast<std::int64_t>(table.layer_count) * table.hidden;
    ops::direction_project(outputs, /*streams=*/1, table.routed_directions + static_cast<std::int64_t>(layer) * table.hidden,
                           set_stride, table.routed_coefficients + static_cast<std::int64_t>(layer) * 2,
                           static_cast<std::int64_t>(table.layer_count) * 2, call.columns.device_slot,
                           top_k * call.columns.width, stream);
}

} // namespace ninfer::models::qwen4_exp::execution
