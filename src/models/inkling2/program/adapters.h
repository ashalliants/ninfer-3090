#pragma once

// Written for NInfer-3090. Inkling-2-Mini's two opt-in adapter forms (docs/maintainer/inkling2-model.md,
// "Adapters"), which a request selects by name; the base model runs whenever none is selected.
//
//  - A LoRA (`--lora NAME=DIR`, request "lora": NAME): a PEFT checkpoint on any of the text model's linear modules,
//    applied unmerged to each module's result, in FP32: y += (lora_alpha / r) B (A x), at every visit of the layer (a
//    core layer's three loop passes alike). The modules: the attention projections attn.wq_du, wr_du, gate_attn, wk_dv,
//    wv_dv and wo_ud (the artifact's attention/q, rel, gate, k, v and output), the routed experts mlp.experts.w1, w3
//    and w2 (gate, up, down: inside the experts, before the softcaps; Tinker's export, an A or B either per expert or
//    shared by all), and the output head (lm_head / unembed, before the final softcap). Tensors are named as PEFT
//    names them (base_model.model.model.llm.layers.N...) or as Tinker exports them (language_model.layers.N...,
//    language_model.lm_head).
//  - A per-visit ablation graft (`--graft NAME=FILE`, request "graft": NAME): a safetensors file of
//    attn_dirs / mlp_dirs F32 [visits, hidden] and attn_w / mlp_w F32 [visits] whose metadata "params" is a JSON
//    object with "scope": "per_visit" (the layout of satellitedown/Inkling-2-Mini-abliterated-ingine). At layer visit
//    v the post-attention and post-MLP short convolutions' outputs y become y - w_v r_v (r_v . y), before their
//    residual add, in FP32.
//
// Anything else (other LoRA targets or PEFT variants, GGUF control vectors, KV grafts, another ablation layout) is
// refused at load with the reason.

#include "core/arena.h"
#include "models/inkling2/config.h"
#include "ninfer/ops/moe_situ.h"
#include "ninfer/types.h"

#include <array>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::inkling2 {

// The attention projections a LoRA may adapt, in this order: q, rel, gate (input: the normed q input), k, v (the
// normed k and v inputs) and the output projection (input: the gated attention output).
enum LoraSite : int { kLoraQ, kLoraRel, kLoraGate, kLoraK, kLoraV, kLoraOutput, kLoraSites };
// The routed experts' matrices: gate (w1), up (w3), down (w2).
enum LoraExpertMatrix : int { kLoraExpertGate, kLoraExpertUp, kLoraExpertDown, kLoraExpertMatrices };

struct LoraAdapter {
    std::string name;
    std::int32_t rank = 0;
    float alpha = 0.0F, scale = 0.0F; // scale = alpha / rank (alpha / sqrt(rank) with use_rslora)
    // A FP32 [rank, in] and B FP32 [out, rank], row-major.
    struct Pair {
        std::vector<float> a, b;
    };
    // Per physical layer and site, or nothing.
    std::vector<std::array<std::optional<Pair>, kLoraSites>> sites;
    // The output projection's pairs alone (sites[l][kLoraOutput]), per physical layer.
    std::vector<std::optional<Pair>> layers;
    // A BF16 [n_A, rank, in] and B BF16 [n_B, out, rank] (bits), n = experts when per expert, else 1.
    struct ExpertPair {
        std::vector<std::uint16_t> a, b;
        bool a_experts = false, b_experts = false;
    };
    std::vector<std::array<std::optional<ExpertPair>, kLoraExpertMatrices>> experts; // per physical layer
    std::optional<Pair> head;                                                         // [rank, hidden], [vocab_size, rank]
    std::uint64_t digest = 0; // of the tensors and the scale, never zero
};

struct VisitAblation {
    std::string name;
    std::uint32_t visits = 0, hidden = 0;
    // [visits, hidden] unit directions (normalized at load, as the reference does) and [visits] weights.
    std::vector<float> attn_dirs, attn_w, mlp_dirs, mlp_w;
    std::uint64_t digest = 0; // of the file's bytes, never zero
};

// Throw std::invalid_argument naming the adapter and its first problem.
[[nodiscard]] LoraAdapter load_lora_adapter(const LoraSource& source, const TextConfig& config);
[[nodiscard]] VisitAblation load_visit_ablation(const GraftSource& source, const TextConfig& config);

// The FP64 references the tests hold the Ops to: one column's LoRA delta scale B (A x) (x of heads * head_dim
// values), and one ablated write y - w r (r . y).
[[nodiscard]] std::vector<double> lora_reference_delta(const LoraAdapter::Pair& pair, std::int32_t rank, double scale,
                                                       const std::vector<double>& x);
[[nodiscard]] std::vector<double> ablation_reference(const float* r, double w, const std::vector<double>& y);

// The device forms TextProgram reads (TextProgram::set_adapters). Immutable once uploaded.
struct DeviceLora {
    explicit DeviceLora(const LoraAdapter& adapter);
    DeviceBuffer memory;
    std::int32_t rank = 0;
    float scale       = 0.0F;
    struct Site {
        const float* a = nullptr; // null: the site is not adapted
        const float* b = nullptr;
    };
    std::vector<std::array<Site, kLoraSites>> sites;         // per physical layer
    std::vector<const float*> a, b;                          // per physical layer: the output projection's (sites[l][kLoraOutput])
    std::vector<std::optional<ops::SituExpertLora>> experts; // per physical layer
    Site head;
    [[nodiscard]] std::size_t device_bytes() const noexcept { return memory.bytes; }
};

struct DeviceAblation {
    explicit DeviceAblation(const VisitAblation& ablation);
    DeviceBuffer memory;
    std::vector<const float*> attn_dir, mlp_dir; // per visit
    std::vector<float> attn_w, mlp_w;            // per visit (host values: a zero leaves that write untouched)
};

// What one request runs with: neither, either or both.
struct AdapterSelection {
    const DeviceLora* lora         = nullptr;
    const DeviceAblation* ablation = nullptr;
    [[nodiscard]] bool operator==(const AdapterSelection&) const = default;
};

} // namespace ninfer::models::inkling2
