#include "models/qwen3_5/load/lora.h"

#include "models/qwen3_5/load/peft.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace ninfer::models::qwen3_5 {
namespace {

using peft::AdapterError;

// Bump when the meaning of a loaded adapter changes, so cached context keyed by an older digest is
// never reused.
constexpr std::uint64_t kLoraDigestVersion = 1;

struct ParsedName {
    std::uint32_t layer = 0;
    LoraModule module   = LoraModule::Query;
    bool is_a           = false;
};

// "base_model.model." + ("model.language_model." | "model.") + "layers.N." +
// ("self_attn." | "linear_attn." | "mlp." | "mlp.shared_expert.") + module +
// (".lora_A.weight" | ".lora_B.weight").
ParsedName parse_name(const std::string& name, const AdapterError& error) {
    std::string_view rest(name);
    const auto take = [&](std::string_view prefix) {
        if (rest.substr(0, prefix.size()) != prefix) { return false; }
        rest.remove_prefix(prefix.size());
        return true;
    };
    const auto refuse = [&](const std::string& why) {
        error.fail("tensor '" + name + "' " + why);
    };
    if (!take("base_model.model.")) { refuse("is not a PEFT LoRA tensor (no base_model.model. prefix)"); }
    if (!take("model.language_model.") && !take("model.")) {
        refuse("is outside the text model (Vision, MTP, embedding and head adapters are not supported)");
    }
    if (!take("layers.")) {
        refuse("is not in a text layer (Vision, MTP, embedding and head adapters are not supported)");
    }
    std::size_t digits = 0;
    while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') { ++digits; }
    if (digits == 0 || digits > 6 || digits >= rest.size() || rest[digits] != '.') {
        refuse("has no layer index");
    }
    ParsedName out;
    out.layer = static_cast<std::uint32_t>(std::stoul(std::string(rest.substr(0, digits))));
    rest.remove_prefix(digits + 1);
    const auto module = [&](std::initializer_list<std::pair<std::string_view, LoraModule>> modules,
                            const char* otherwise) {
        for (const auto& [text, m] : modules) {
            if (take(text)) {
                out.module = m;
                return;
            }
        }
        refuse(otherwise);
    };
    if (take("self_attn.")) {
        module({{"q_proj", LoraModule::Query},
                {"k_proj", LoraModule::Key},
                {"v_proj", LoraModule::Value},
                {"o_proj", LoraModule::Output}},
               "adapts an attention module other than q/k/v/o_proj");
    } else if (take("linear_attn.")) {
        module({{"out_proj", LoraModule::GdnOutput}},
               "adapts a Gated DeltaNet projection other than out_proj, which has no LoRA route");
    } else if (take("mlp.shared_expert.")) {
        module({{"down_proj", LoraModule::SharedDown}},
               "adapts a shared-expert module other than down_proj (its gate/up run inside the fused "
               "MoE kernel, which has no LoRA route)");
    } else if (take("mlp.")) {
        module({{"gate_proj", LoraModule::Gate}, {"up_proj", LoraModule::Up}, {"down_proj", LoraModule::Down}},
               "adapts an MLP module other than gate/up/down_proj or shared_expert.down_proj (routed "
               "experts and the router are not supported)");
    } else {
        refuse("adapts no supported module");
    }
    if (rest == ".lora_A.weight") {
        out.is_a = true;
    } else if (rest != ".lora_B.weight") {
        refuse("is not a lora_A or lora_B weight (DoRA magnitudes and LoRA biases are not supported)");
    }
    return out;
}

bool attention_module(LoraModule module) {
    return module == LoraModule::Query || module == LoraModule::Key || module == LoraModule::Value ||
           module == LoraModule::Output;
}

bool dense_module(LoraModule module) {
    return module == LoraModule::Gate || module == LoraModule::Up || module == LoraModule::Down;
}

// The [out, in] geometry of `module` in this model.
std::pair<std::uint64_t, std::uint64_t> module_shape(LoraModule module, const TextConfig& text) {
    const std::uint64_t hidden = text.hidden_size;
    switch (module) {
    // Glimmer's output gate is a separate module; the Qwen q_proj holds its rows too.
    case LoraModule::Query: return {(text.glimmer ? 1 : 2) * text.attention->query_width(), hidden};
    case LoraModule::Key:
    case LoraModule::Value: return {text.attention->key_width(), hidden};
    case LoraModule::Output: return {hidden, text.attention->query_width()};
    case LoraModule::Gate:
    case LoraModule::Up: return {std::get<DenseConfig>(text.ffn).intermediate_size, hidden};
    case LoraModule::Down: return {hidden, std::get<DenseConfig>(text.ffn).intermediate_size};
    case LoraModule::GdnOutput: return {hidden, text.gdn->value_width()};
    case LoraModule::SharedDown: return {hidden, std::get<MoeConfig>(text.ffn).shared_expert_intermediate_size};
    }
    return {0, 0};
}

} // namespace

const char* lora_module_name(LoraModule module) noexcept {
    switch (module) {
    case LoraModule::Query: return "q_proj";
    case LoraModule::Key: return "k_proj";
    case LoraModule::Value: return "v_proj";
    case LoraModule::Output: return "o_proj";
    case LoraModule::Gate: return "gate_proj";
    case LoraModule::Up: return "up_proj";
    case LoraModule::Down: return "down_proj";
    case LoraModule::GdnOutput: return "out_proj";
    case LoraModule::SharedDown: return "shared_expert.down_proj";
    }
    return "?";
}

LoraAdapter load_lora_adapter(const LoraSource& source, const TextConfig& text) {
    const AdapterError error(source.name);
    error.require(!source.name.empty(), "an adapter needs a name");
    error.require(text.attention.has_value(), "the model has no attention configuration");
    const bool moe = std::holds_alternative<MoeConfig>(text.ffn);
    peft::AdapterFiles files       = peft::open_adapter(source, error);
    const peft::Settings& settings = files.settings;
    const auto& tensors            = files.weights.tensors();

    LoraAdapter adapter;
    adapter.name  = source.name;
    adapter.rank  = settings.rank;
    adapter.alpha = settings.alpha;
    adapter.scale = settings.scale;
    adapter.layers.resize(text.num_hidden_layers);
    peft::Digest digest;
    digest.pod(kLoraDigestVersion);
    digest.pod(settings.scale);

    // Both halves of each module first, so a module with only one is refused by name.
    struct Halves {
        const peft::TensorEntry* a = nullptr;
        const peft::TensorEntry* b = nullptr;
        std::string a_name, b_name;
    };
    std::map<std::pair<std::uint32_t, LoraModule>, Halves> found;
    for (const auto& [name, entry] : tensors) {
        const ParsedName parsed = parse_name(name, error);
        error.require(parsed.layer < text.num_hidden_layers,
                      "tensor '" + name + "' names layer " + std::to_string(parsed.layer) + "; the model has " +
                          std::to_string(text.num_hidden_layers));
        const std::string where = "tensor '" + name + "' adapts ";
        const bool full_attention = text.layer_types[parsed.layer] == MixerKind::FullAttention;
        error.require(!attention_module(parsed.module) || full_attention,
                      where + "self_attn in layer " + std::to_string(parsed.layer) +
                          ", which is a Gated DeltaNet layer in this model");
        error.require(parsed.module != LoraModule::GdnOutput || !full_attention,
                      where + "linear_attn in layer " + std::to_string(parsed.layer) +
                          ", which is a full-attention layer in this model");
        error.require(!dense_module(parsed.module) || !moe,
                      where + "a dense MLP projection; this is a MoE model (only mlp.shared_expert.down_proj "
                              "has a LoRA route there)");
        error.require(!text.glimmer || (parsed.module != LoraModule::Gate && parsed.module != LoraModule::Up),
                      where + "the MLP's gate/up projection, which has no LoRA route on Muse Glimmer (it runs "
                              "inside the fused SwiGLU kernel; q/k/v/o_proj and down_proj are supported)");
        error.require(parsed.module != LoraModule::SharedDown || moe,
                      where + "a shared expert; this is a dense model");
        Halves& halves = found[{parsed.layer, parsed.module}];
        (parsed.is_a ? halves.a : halves.b)           = &entry;
        (parsed.is_a ? halves.a_name : halves.b_name) = name;
    }
    for (const auto& [key, halves] : found) {
        const auto [layer, module] = key;
        const std::string where    = "layer " + std::to_string(layer) + " " + lora_module_name(module);
        error.require(halves.a != nullptr && halves.b != nullptr,
                      where + " has only " + (halves.a != nullptr ? "lora_A" : "lora_B"));
        const auto [out, in_features] = module_shape(module, text);
        const std::vector<std::uint64_t> a_shape{static_cast<std::uint64_t>(settings.rank), in_features};
        const std::vector<std::uint64_t> b_shape{out, static_cast<std::uint64_t>(settings.rank)};
        error.require(halves.a->shape == a_shape && halves.b->shape == b_shape,
                      where + " has lora_A/lora_B shapes that do not match this model at r=" +
                          std::to_string(settings.rank) + " (an adapter for another model?)");
        LoraPair pair;
        pair.rank = settings.rank;
        pair.in   = static_cast<std::int32_t>(in_features);
        pair.out  = static_cast<std::int32_t>(out);
        pair.a    = files.weights.read(halves.a_name, digest);
        pair.b    = files.weights.read(halves.b_name, digest);
        for (float& v : pair.b) { v *= settings.scale; }
        adapter.parameter_count += pair.a.size() + pair.b.size();
        ++adapter.adapted_modules;
        adapter.layers[layer][module] = std::move(pair);
    }
    adapter.digest = digest.nonzero();
    return adapter;
}

QueryGateRows lora_split_query_gate(const LoraPair& q_proj, std::uint32_t heads, std::uint32_t head_dim) {
    const auto rank = static_cast<std::size_t>(q_proj.rank);
    const std::size_t d = head_dim;
    if (static_cast<std::size_t>(q_proj.out) != 2 * heads * d || q_proj.b.size() != q_proj.out * rank) {
        throw std::invalid_argument("lora_split_query_gate: q_proj B does not have 2 * heads * head_dim rows");
    }
    QueryGateRows out;
    out.query.resize(heads * d * rank);
    out.gate.resize(heads * d * rank);
    for (std::size_t h = 0; h < heads; ++h) {
        std::copy_n(q_proj.b.data() + (2 * h * d) * rank, d * rank, out.query.data() + h * d * rank);
        std::copy_n(q_proj.b.data() + (2 * h * d + d) * rank, d * rank, out.gate.data() + h * d * rank);
    }
    return out;
}

std::vector<float> lora_rotate_rows(std::span<const float> a, std::int32_t rows, std::int32_t in,
                                    std::span<const float> signs) {
    constexpr std::size_t kBlock = 1024;
    if (rows < 0 || in <= 0 || static_cast<std::size_t>(in) % kBlock != 0 ||
        a.size() != static_cast<std::size_t>(rows) * in || signs.size() != static_cast<std::size_t>(in)) {
        throw std::invalid_argument("lora_rotate_rows: A must be [rows, in] with in a multiple of 1024 signs");
    }
    std::vector<float> out(a.size());
    std::vector<double> block(kBlock);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        for (std::size_t b0 = 0; b0 < static_cast<std::size_t>(in); b0 += kBlock) {
            const float* src = a.data() + r * in + b0;
            for (std::size_t j = 0; j < kBlock; ++j) { block[j] = static_cast<double>(src[j]) * signs[b0 + j]; }
            // In-place fast Walsh-Hadamard transform in Sylvester order: H[i][j] = (-1)^popcount(i & j).
            for (std::size_t h = 1; h < kBlock; h <<= 1U) {
                for (std::size_t i = 0; i < kBlock; i += 2 * h) {
                    for (std::size_t j = i; j < i + h; ++j) {
                        const double x = block[j], y = block[j + h];
                        block[j]       = x + y;
                        block[j + h]   = x - y;
                    }
                }
            }
            float* dst = out.data() + r * in + b0;
            for (std::size_t i = 0; i < kBlock; ++i) { dst[i] = static_cast<float>(block[i] / 32.0); }
        }
    }
    return out;
}

std::vector<double> lora_reference_delta(const LoraPair& pair, std::span<const double> x) {
    if (x.size() != static_cast<std::size_t>(pair.in)) {
        throw std::invalid_argument("lora_reference_delta: x does not match the module's input");
    }
    std::vector<double> u(static_cast<std::size_t>(pair.rank), 0.0);
    for (std::size_t j = 0; j < u.size(); ++j) {
        for (std::size_t k = 0; k < x.size(); ++k) { u[j] += static_cast<double>(pair.a[j * x.size() + k]) * x[k]; }
    }
    std::vector<double> y(static_cast<std::size_t>(pair.out), 0.0);
    for (std::size_t n = 0; n < y.size(); ++n) {
        for (std::size_t j = 0; j < u.size(); ++j) { y[n] += static_cast<double>(pair.b[n * u.size() + j]) * u[j]; }
    }
    return y;
}

} // namespace ninfer::models::qwen3_5
