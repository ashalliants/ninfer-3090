#include "models/qwen4_exp/lora.h"

#include "models/qwen3_5/load/peft.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string_view>

namespace ninfer::models::qwen4_exp {
namespace {

using peft::AdapterError;

// Bump when the meaning of a loaded adapter changes, so cached context keyed by an older digest is
// never reused.
constexpr std::uint64_t kLoraDigestVersion = 1;

enum class Module : std::uint8_t { GdnOutput, AttentionOutput, SharedDown, DenseDown, Head };

const char* module_name(Module module) {
    switch (module) {
    case Module::GdnOutput: return "linear_attn.out_proj";
    case Module::AttentionOutput: return "self_attn.o_proj";
    case Module::SharedDown: return "mlp.shared_expert.down_proj";
    case Module::DenseDown: return "mlp.down_proj";
    case Module::Head: return "lm_head";
    }
    return "?";
}

struct ParsedName {
    std::uint32_t layer = 0; // unused for the head
    Module module       = Module::GdnOutput;
    bool is_a           = false;
};

// ".lora_A.weight" or ".lora_B.weight", the rest of a tensor's name after its module.
bool parse_half(std::string_view rest, const std::function<void(const std::string&)>& refuse) {
    if (rest == ".lora_A.weight") { return true; }
    if (rest != ".lora_B.weight") {
        refuse("is not a lora_A or lora_B weight (DoRA magnitudes and LoRA biases are not supported)");
    }
    return false;
}

// "base_model.model." + ("model.language_model." | "model.") + "layers.N." + module +
// (".lora_A.weight" | ".lora_B.weight"), or the output head "base_model.model.lm_head" + the half.
ParsedName parse_name(const std::string& name, const AdapterError& error) {
    std::string_view rest(name);
    const auto take = [&](std::string_view prefix) {
        if (rest.substr(0, prefix.size()) != prefix) { return false; }
        rest.remove_prefix(prefix.size());
        return true;
    };
    const std::function<void(const std::string&)> refuse = [&](const std::string& why) {
        error.fail("tensor '" + name + "' " + why);
    };
    if (!take("base_model.model.")) { refuse("is not a PEFT LoRA tensor (no base_model.model. prefix)"); }
    if (take("lm_head")) {
        ParsedName out;
        out.module = Module::Head;
        out.is_a   = parse_half(rest, refuse);
        return out;
    }
    if (!take("model.language_model.") && !take("model.")) {
        refuse("is outside the text model and not lm_head (Vision, MTP and embedding adapters are not supported)");
    }
    if (!take("layers.")) { refuse("is not in a text layer (Vision, MTP and embedding adapters are not supported)"); }
    std::size_t digits = 0;
    while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') { ++digits; }
    if (digits == 0 || digits > 6 || digits >= rest.size() || rest[digits] != '.') { refuse("has no layer index"); }
    ParsedName out;
    out.layer = static_cast<std::uint32_t>(std::stoul(std::string(rest.substr(0, digits))));
    rest.remove_prefix(digits + 1);
    if (take("linear_attn.out_proj")) {
        out.module = Module::GdnOutput;
    } else if (take("self_attn.o_proj")) {
        out.module = Module::AttentionOutput;
    } else if (take("mlp.shared_expert.down_proj")) {
        out.module = Module::SharedDown;
    } else if (take("mlp.down_proj")) {
        out.module = Module::DenseDown;
    } else if (take("mlp.experts")) {
        refuse("adapts the routed experts, which have no LoRA route; tools/flash_next/lora_to_peft.py turns an "
               "abliteration's expert edit into routed_ablation.safetensors");
    } else {
        refuse("adapts a module with no LoRA route on Qwen4Exp (only linear_attn.out_proj, self_attn.o_proj, "
               "mlp.shared_expert.down_proj or, on a dense model, mlp.down_proj, and lm_head are supported)");
    }
    out.is_a = parse_half(rest, refuse);
    return out;
}

// routed_ablation.safetensors: F32 layers.N.direction [hidden] and layers.N.strength [1] per layer.
void read_routed_ablation(const std::filesystem::path& path, const TextConfig& config, LoraAdapter& adapter,
                          peft::Digest& digest, const AdapterError& error) {
    error.require(config.moe.has_value(), "routed_ablation.safetensors ablates routed experts, which this dense "
                                          "model does not have");
    const peft::SafetensorsFile file(path, "routed_ablation.safetensors", error);
    error.require(!file.tensors().empty(), "routed_ablation.safetensors holds no tensors");
    std::map<std::uint32_t, std::pair<bool, bool>> seen; // layer -> (direction, strength)
    for (const auto& [name, entry] : file.tensors()) {
        std::string_view rest(name);
        const auto bad = [&] {
            error.fail("routed_ablation.safetensors tensor '" + name +
                       "' is not layers.N.direction or layers.N.strength");
        };
        if (rest.substr(0, 7) != "layers.") { bad(); }
        rest.remove_prefix(7);
        std::size_t digits = 0;
        while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') { ++digits; }
        if (digits == 0 || digits > 6 || digits >= rest.size() || rest[digits] != '.') { bad(); }
        const auto layer = static_cast<std::uint32_t>(std::stoul(std::string(rest.substr(0, digits))));
        rest.remove_prefix(digits + 1);
        error.require(layer < config.num_hidden_layers, "routed_ablation.safetensors names layer " +
                                                            std::to_string(layer) + "; the model has " +
                                                            std::to_string(config.num_hidden_layers));
        error.require(entry.dtype == "F32", "routed_ablation.safetensors tensor '" + name + "' is not F32");
        if (rest == "direction") {
            error.require(entry.shape == std::vector<std::uint64_t>{config.hidden_size},
                          "routed_ablation.safetensors tensor '" + name + "' is not [" +
                              std::to_string(config.hidden_size) + "]");
            seen[layer].first = true;
        } else if (rest == "strength") {
            error.require(entry.shape == std::vector<std::uint64_t>{1},
                          "routed_ablation.safetensors tensor '" + name + "' is not [1]");
            seen[layer].second = true;
        } else {
            bad();
        }
    }
    for (const auto& [layer, parts] : seen) {
        const std::string where = "routed_ablation.safetensors layer " + std::to_string(layer);
        error.require(parts.first && parts.second, where + " needs both a direction and a strength");
        RoutedAblation routed;
        routed.direction = file.read("layers." + std::to_string(layer) + ".direction", digest);
        routed.strength  = file.read("layers." + std::to_string(layer) + ".strength", digest)[0];
        double norm      = 0;
        for (const float v : routed.direction) { norm += static_cast<double>(v) * v; }
        norm = std::sqrt(norm);
        error.require(norm > 0, where + " has a zero direction");
        for (float& v : routed.direction) { v = static_cast<float>(v / norm); }
        adapter.layers[layer].routed = std::move(routed);
        ++adapter.routed_layers;
    }
}

} // namespace

std::vector<float> lora_tiled_gdn_columns(std::span<const float> a, std::int32_t rank, std::uint32_t value_heads,
                                          std::uint32_t key_heads, std::uint32_t head_dim) {
    const std::size_t in = static_cast<std::size_t>(value_heads) * head_dim;
    if (rank < 1 || key_heads == 0 || value_heads % key_heads != 0 || a.size() != static_cast<std::size_t>(rank) * in) {
        throw std::invalid_argument("lora_tiled_gdn_columns: A must be [rank, value_heads * head_dim]");
    }
    const std::uint32_t group = value_heads / key_heads;
    std::vector<float> out(a.size());
    for (std::size_t r = 0; r < static_cast<std::size_t>(rank); ++r) {
        for (std::uint32_t j = 0; j < value_heads; ++j) {
            const std::uint32_t source = (j % key_heads) * group + j / key_heads;
            std::copy_n(a.data() + r * in + static_cast<std::size_t>(source) * head_dim, head_dim,
                        out.data() + r * in + static_cast<std::size_t>(j) * head_dim);
        }
    }
    return out;
}

LoraAdapter load_lora_adapter(const LoraSource& source, const TextConfig& config) {
    const AdapterError error(source.name);
    peft::AdapterFiles files       = peft::open_adapter(source, error);
    const peft::Settings& settings = files.settings;

    LoraAdapter adapter;
    adapter.name  = source.name;
    adapter.rank  = settings.rank;
    adapter.alpha = settings.alpha;
    adapter.scale = settings.scale;
    adapter.layers.resize(config.num_hidden_layers);
    peft::Digest digest;
    digest.pod(kLoraDigestVersion);
    digest.pod(settings.scale);

    struct Halves {
        std::string a, b;
    };
    std::map<std::pair<std::uint32_t, Module>, Halves> found;
    for (const auto& [name, entry] : files.weights.tensors()) {
        const ParsedName parsed = parse_name(name, error);
        error.require(parsed.layer < config.num_hidden_layers,
                      "tensor '" + name + "' names layer " + std::to_string(parsed.layer) + "; the model has " +
                          std::to_string(config.num_hidden_layers));
        const MixerKind kind = config.layer_types[parsed.layer];
        error.require(parsed.module != Module::GdnOutput || kind == MixerKind::Gdn,
                      "tensor '" + name + "' adapts linear_attn in layer " + std::to_string(parsed.layer) +
                          ", which is an attention layer in this model");
        error.require(parsed.module != Module::AttentionOutput || kind == MixerKind::Attention,
                      "tensor '" + name + "' adapts self_attn in layer " + std::to_string(parsed.layer) +
                          ", which is a Gated DeltaNet layer in this model");
        error.require(parsed.module != Module::SharedDown || config.moe.has_value(),
                      "tensor '" + name + "' adapts a shared expert, which this dense model does not have");
        error.require(parsed.module != Module::DenseDown || config.dense.has_value(),
                      "tensor '" + name + "' adapts a dense MLP, which this routed-expert model does not have");
        Halves& halves                      = found[{parsed.layer, parsed.module}];
        (parsed.is_a ? halves.a : halves.b) = name;
    }

    const std::uint64_t hidden = config.hidden_size;
    for (const auto& [key, halves] : found) {
        const auto [layer, module] = key;
        const bool head            = module == Module::Head;
        const std::string where    = head ? std::string("lm_head") : "layer " + std::to_string(layer) + " " + module_name(module);
        error.require(!halves.a.empty() && !halves.b.empty(),
                      where + " has only " + (!halves.a.empty() ? "lora_A" : "lora_B"));
        const std::uint64_t in = module == Module::GdnOutput         ? config.gdn.value_width()
                                 : module == Module::AttentionOutput ? config.attention.query_width()
                                 : module == Module::SharedDown      ? config.moe->shared_intermediate
                                 : module == Module::DenseDown       ? config.dense->intermediate
                                                                     : hidden;
        // Every layer site writes the residual stream; the head writes the vocabulary's logits.
        const std::uint64_t out = head ? config.vocab_size : hidden;
        const auto& tensors = files.weights.tensors();
        const std::vector<std::uint64_t> a_shape{static_cast<std::uint64_t>(settings.rank), in};
        const std::vector<std::uint64_t> b_shape{out, static_cast<std::uint64_t>(settings.rank)};
        error.require(tensors.at(halves.a).shape == a_shape && tensors.at(halves.b).shape == b_shape,
                      where + " has lora_A/lora_B shapes that do not match this model at r=" +
                          std::to_string(settings.rank) + " (an adapter for another model?)");
        qwen3_5::LoraPair pair;
        pair.rank = settings.rank;
        pair.in   = static_cast<std::int32_t>(in);
        pair.out  = static_cast<std::int32_t>(out);
        pair.a    = files.weights.read(halves.a, digest);
        pair.b    = files.weights.read(halves.b, digest);
        if (module == Module::GdnOutput) {
            pair.a = lora_tiled_gdn_columns(pair.a, pair.rank, config.gdn.value_heads, config.gdn.key_heads,
                                            config.gdn.value_head_dim);
        }
        for (float& v : pair.b) { v *= settings.scale; }
        adapter.parameter_count += pair.a.size() + pair.b.size();
        ++adapter.adapted_modules;
        if (head) {
            adapter.head = std::move(pair);
            continue;
        }
        LoraLayer& target = adapter.layers[layer];
        (module == Module::SharedDown || module == Module::DenseDown ? target.ffn_down : target.mixer_output) =
            std::move(pair);
    }

    const std::filesystem::path routed = files.directory / "routed_ablation.safetensors";
    if (std::filesystem::exists(routed)) { read_routed_ablation(routed, config, adapter, digest, error); }
    error.require(adapter.adapted_modules + adapter.routed_layers > 0, "adapts nothing");
    adapter.digest = digest.nonzero();
    return adapter;
}

} // namespace ninfer::models::qwen4_exp
