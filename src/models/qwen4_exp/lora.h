#pragma once

// LoRA adapters for the Qwen4Exp models (Qwen3.8-Flash-Next and the Qwen4 open-weight models such as
// Qwen4-35B-A3B), read from a PEFT checkpoint (adapter_config.json + adapter_model.safetensors) and
// applied unmerged, per request (`--lora NAME=DIR`, "lora": "NAME").
//
// Supported targets, each y = W x + s * B (A x) with s = lora_alpha / r (use_rslora: / sqrt(r)):
//   model.language_model.layers.N.linear_attn.out_proj      the Gated DeltaNet output (GDN layers)
//   model.language_model.layers.N.self_attn.o_proj          the gated attention output (QSA layers)
//   model.language_model.layers.N.mlp.shared_expert.down_proj  (mlp.down_proj on a dense model)
//   lm_head                                                  the output head: FP32 logits [vocab]
// The layer targets are every residual writer outside the routed experts, which is where the
// published uncensoring adapters (huihui's abliteration as a LoRA, Heretic's MPOA) put their edit.
// The head target adds s * B (A h) to the logits of the final hidden state h (after the final
// norm), as LPFchan's Qwen4-35B-A3B Multilingual-Fix adapter does; the MTP and DFlash2 drafters'
// heads stay unadapted (verification applies it).
//
// PEFT names follow the Hugging Face checkpoint, whose Gated DeltaNet value heads are grouped (value
// head i pairs with key head i / (value heads / key heads)); the artifact's GGUF weights keep them
// tiled (head j pairs with key head j % key heads), so an out_proj A's input columns are moved, a
// head at a time, into the artifact's order (lora_tiled_gdn_columns).
//
// Routed experts have no LoRA route (a per-expert update would need each expert's own
// intermediate). An adapter directory may instead hold `routed_ablation.safetensors`: per layer N,
// an F32 `layers.N.direction` [hidden] and an F32 `layers.N.strength` [1], applied to every routed
// expert's output y as y - strength * d (d . y) with d the unit direction (the expert edit
// W' = W - strength * d d^T W of an abliteration). tools/flash_next/lora_to_peft.py writes it from a
// Heretic MPOA adapter's mlp.experts LoRA; adapter_model.safetensors itself may not target experts.

#include "models/qwen3_5/load/lora.h" // LoraPair
#include "models/qwen4_exp/config.h"

#include <ninfer/types.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {

// One layer's routed-expert ablation: a unit direction and its strength.
struct RoutedAblation {
    std::vector<float> direction; // [hidden], unit length
    float strength = 0;
};

struct LoraLayer {
    // linear_attn.out_proj on a GDN layer, self_attn.o_proj on an attention layer: A [rank, in]
    // (in the artifact's column order), B [hidden, rank] with the scale folded in.
    std::optional<qwen3_5::LoraPair> mixer_output;
    // mlp.shared_expert.down_proj (routed models) or mlp.down_proj (dense models): A [rank, I].
    std::optional<qwen3_5::LoraPair> ffn_down;
    std::optional<RoutedAblation> routed;
};

struct LoraAdapter {
    std::string name;
    std::int32_t rank = 0;
    float alpha       = 0;
    float scale       = 0;
    std::vector<LoraLayer> layers; // one per text layer
    // lm_head: A [rank, hidden], B [vocab, rank] with the scale folded in.
    std::optional<qwen3_5::LoraPair> head;
    // A digest of every tensor read (names, shapes, values), the scale and the routed ablation;
    // never zero. Part of the prefix identity of a request that selects the adapter.
    std::uint64_t digest          = 0;
    std::uint64_t parameter_count = 0;
    std::uint32_t adapted_modules = 0;
    std::uint32_t routed_layers   = 0;
};

// Reads and validates `source` against the model. Throws std::invalid_argument naming the adapter
// and the first problem: not a plain-LoRA PEFT directory, a target with no route (any other module,
// routed experts, MTP, Vision or embedding), a module on the wrong kind of layer, a shape of
// another model, only one of lora_A/lora_B, non-finite values, or a malformed routed ablation.
[[nodiscard]] LoraAdapter load_lora_adapter(const LoraSource& source, const TextConfig& config);

// An out_proj A [rank, value_heads * head_dim] in the Hugging Face (grouped) value-head order,
// returned in the artifact's (tiled) order: artifact head j holds Hugging Face head
// (j % key_heads) * (value_heads / key_heads) + j / key_heads.
[[nodiscard]] std::vector<float> lora_tiled_gdn_columns(std::span<const float> a, std::int32_t rank,
                                                        std::uint32_t value_heads, std::uint32_t key_heads,
                                                        std::uint32_t head_dim);

} // namespace ninfer::models::qwen4_exp
