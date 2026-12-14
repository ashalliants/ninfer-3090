// Qwen3.8-Flash-Next LoRA adapter loading (models/qwen4_exp/lora.h) against a small geometry:
// layer 0 Gated DeltaNet (2 key heads, 6 value heads of 4), layer 1 attention. The three targets
// mapped and scaled, the out_proj A's value heads moved from the Hugging Face (grouped) order to the
// artifact's (tiled) order, the lm_head target (alone, as LPFchan's Qwen4-35B-A3B adapter has it, and
// beside layer targets), the routed ablation read and normalised, the digest, and every refusal.
// CPU only.
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/lora.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

namespace q  = ninfer::models::qwen4_exp;
using Json   = nlohmann::json;
namespace fs = std::filesystem;

int pid() noexcept {
#ifdef _WIN32
    return ::_getpid();
#else
    return ::getpid();
#endif
}

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

constexpr std::uint64_t kHidden = 16, kKeyHeads = 2, kValueHeads = 6, kHeadDim = 4;
constexpr std::uint64_t kValueWidth = kValueHeads * kHeadDim, kQueryWidth = 12, kShared = 10, kVocab = 40;

q::TextConfig model() {
    q::TextConfig text;
    text.hidden_size        = kHidden;
    text.vocab_size         = kVocab;
    text.num_hidden_layers  = 2;
    text.layer_types        = {q::MixerKind::Gdn, q::MixerKind::Attention};
    text.gdn.key_heads      = kKeyHeads;
    text.gdn.key_head_dim   = 4;
    text.gdn.value_heads    = kValueHeads;
    text.gdn.value_head_dim = kHeadDim;
    text.attention.heads    = 3;
    text.attention.head_dim = 4; // query width 12
    text.moe.emplace();
    text.moe->shared_intermediate = kShared;
    return text;
}

struct Tensor {
    std::string dtype = "F32";
    std::vector<std::uint64_t> shape;
    std::vector<float> values;
};

// Multiples of 1/64 in [-2, 2): exact in BF16.
std::vector<float> values(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> out(count);
    for (float& v : out) { v = static_cast<float>(static_cast<int>(rng() % 256U) - 128) / 64.0f; }
    return out;
}

struct Adapter {
    Json config = {{"peft_type", "LORA"}, {"task_type", "CAUSAL_LM"}, {"r", 2}, {"lora_alpha", 4},
                   {"target_modules", {"out_proj", "o_proj", "down_proj"}}};
    std::map<std::string, Tensor> tensors;
    std::map<std::string, Tensor> routed; // routed_ablation.safetensors (empty: none)
};

std::string name(std::uint32_t layer, const std::string& module, const char* half) {
    return "base_model.model.model.language_model.layers." + std::to_string(layer) + "." + module + ".lora_" + half +
           ".weight";
}

void add_pair(Adapter& a, std::uint32_t layer, const std::string& module, std::uint64_t in, std::uint32_t seed,
              const std::string& dtype = "F32") {
    a.tensors[name(layer, module, "A")] = {dtype, {2, in}, values(2 * in, seed)};
    a.tensors[name(layer, module, "B")] = {dtype, {kHidden, 2}, values(kHidden * 2, seed + 1)};
}

// lm_head's lora_A [r, hidden] and lora_B [vocab, r] (PEFT names them at the top of the model).
void add_head(Adapter& a, std::uint32_t seed, std::uint64_t vocab = kVocab) {
    a.tensors["base_model.model.lm_head.lora_A.weight"] = {"BF16", {2, kHidden}, values(2 * kHidden, seed)};
    a.tensors["base_model.model.lm_head.lora_B.weight"] = {"BF16", {vocab, 2}, values(vocab * 2, seed + 1)};
}

Adapter full_adapter() {
    Adapter a;
    add_pair(a, 0, "linear_attn.out_proj", kValueWidth, 10);
    add_pair(a, 1, "self_attn.o_proj", kQueryWidth, 20, "BF16");
    add_pair(a, 0, "mlp.shared_expert.down_proj", kShared, 30);
    add_pair(a, 1, "mlp.shared_expert.down_proj", kShared, 40);
    return a;
}

std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return static_cast<std::uint16_t>(bits >> 16U);
}

void write_safetensors(const fs::path& path, const std::map<std::string, Tensor>& tensors) {
    Json header = Json::object();
    std::vector<std::uint8_t> payload;
    for (const auto& [key, t] : tensors) {
        const std::size_t begin = payload.size();
        for (const float v : t.values) {
            if (t.dtype == "F32") {
                std::uint8_t b[4];
                std::memcpy(b, &v, 4);
                payload.insert(payload.end(), b, b + 4);
            } else {
                const std::uint16_t h = to_bf16(v);
                payload.push_back(static_cast<std::uint8_t>(h & 0xffU));
                payload.push_back(static_cast<std::uint8_t>(h >> 8U));
            }
        }
        header[key] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {begin, payload.size()}}};
    }
    std::string text = header.dump();
    while (text.size() % 8 != 0) { text.push_back(' '); }
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t size = text.size();
    for (int i = 0; i < 8; ++i) { out.put(static_cast<char>((size >> (8 * i)) & 0xffU)); }
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

void write(const fs::path& dir, const Adapter& a) {
    fs::create_directories(dir);
    std::ofstream(dir / "adapter_config.json") << a.config.dump();
    write_safetensors(dir / "adapter_model.safetensors", a.tensors);
    if (!a.routed.empty()) { write_safetensors(dir / "routed_ablation.safetensors", a.routed); }
}

std::string refusal(const std::function<void()>& body) {
    try {
        body();
    } catch (const std::invalid_argument& error) { return error.what(); }
    return {};
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

} // namespace

int main() {
    int failures        = 0;
    const fs::path root = fs::temp_directory_path() / ("ninfer_qwen4_exp_lora_" + std::to_string(pid()));
    fs::remove_all(root);
    const q::TextConfig text = model();
    int case_index           = 0;
    const auto load = [&](const Adapter& a) {
        const fs::path dir = root / std::to_string(case_index++);
        write(dir, a);
        return q::load_lora_adapter({.name = "red", .path = dir}, text);
    };

    // Every target mapped, the scale (alpha / r = 2) folded into B, the GDN A reordered.
    {
        const Adapter source       = full_adapter();
        const q::LoraAdapter loaded = load(source);
        failures += check(loaded.rank == 2 && loaded.scale == 2.0f, "r=2 alpha=4 gives scale 2");
        failures += check(loaded.adapted_modules == 4 && loaded.routed_layers == 0, "four modules, no ablation");
        failures += check(loaded.parameter_count == 2 * (kValueWidth + kQueryWidth + 2 * kShared) + 4 * 2 * kHidden,
                          "parameter count");
        failures += check(loaded.layers.size() == 2 && loaded.layers[0].mixer_output && loaded.layers[1].mixer_output &&
                              loaded.layers[0].ffn_down && loaded.layers[1].ffn_down,
                          "modules land in their layers");
        const auto& gdn = *loaded.layers[0].mixer_output;
        failures += check(gdn.in == static_cast<std::int32_t>(kValueWidth) && gdn.out == static_cast<std::int32_t>(kHidden),
                          "out_proj shape");
        // Artifact head j = HF head (j % 2) * 3 + j / 2: heads 0..5 read HF heads 0, 3, 1, 4, 2, 5.
        const std::vector<float>& hf = source.tensors.at(name(0, "linear_attn.out_proj", "A")).values;
        const std::uint32_t expected_heads[] = {0, 3, 1, 4, 2, 5};
        bool moved = true;
        for (std::uint64_t r = 0; r < 2; ++r) {
            for (std::uint64_t j = 0; j < kValueHeads; ++j) {
                for (std::uint64_t d = 0; d < kHeadDim; ++d) {
                    moved = moved && gdn.a[r * kValueWidth + j * kHeadDim + d] ==
                                         hf[r * kValueWidth + expected_heads[j] * kHeadDim + d];
                }
            }
        }
        failures += check(moved, "out_proj A columns are in the artifact's tiled head order");
        const std::vector<float>& b = source.tensors.at(name(1, "self_attn.o_proj", "B")).values;
        bool scaled                 = true;
        for (std::size_t i = 0; i < b.size(); ++i) { scaled = scaled && loaded.layers[1].mixer_output->b[i] == 2.0f * b[i]; }
        failures += check(scaled, "B carries the scale");
        const std::vector<float>& a = source.tensors.at(name(1, "mlp.shared_expert.down_proj", "A")).values;
        failures += check(loaded.layers[1].ffn_down->a == a, "an A outside the GDN keeps its column order");

        failures += check(loaded.digest != 0 && load(source).digest == loaded.digest, "digest nonzero and deterministic");
        Adapter changed = source;
        changed.tensors.at(name(0, "mlp.shared_expert.down_proj", "B")).values[3] += 1.0f / 64.0f;
        failures += check(load(changed).digest != loaded.digest, "digest sees a changed value");
        Adapter rescaled         = source;
        rescaled.config["lora_alpha"] = 8;
        failures += check(load(rescaled).digest != loaded.digest, "digest sees the scale");
    }

    // lm_head: alone (target_modules ["lm_head"]) and beside the layer targets.
    {
        Adapter head_only;
        head_only.config["target_modules"] = {"lm_head"};
        add_head(head_only, 90);
        const q::LoraAdapter loaded = load(head_only);
        failures += check(loaded.head.has_value() && loaded.adapted_modules == 1 && loaded.routed_layers == 0,
                          "a head-only adapter loads one module, the head");
        bool no_layers = true;
        for (const auto& layer : loaded.layers) {
            no_layers = no_layers && !layer.mixer_output && !layer.ffn_down && !layer.routed;
        }
        failures += check(no_layers, "a head-only adapter adapts no layer");
        failures += check(loaded.head->rank == 2 && loaded.head->in == static_cast<std::int32_t>(kHidden) &&
                              loaded.head->out == static_cast<std::int32_t>(kVocab),
                          "the head pair is [2, hidden] x [vocab, 2]");
        failures += check(loaded.parameter_count == 2 * kHidden + kVocab * 2, "head parameter count");
        failures += check(loaded.head->a == head_only.tensors.at("base_model.model.lm_head.lora_A.weight").values,
                          "the head's A is read as stored");
        const std::vector<float>& b = head_only.tensors.at("base_model.model.lm_head.lora_B.weight").values;
        bool scaled                 = true;
        for (std::size_t i = 0; i < b.size(); ++i) { scaled = scaled && loaded.head->b[i] == 2.0f * b[i]; }
        failures += check(scaled, "the head's B carries the scale");
        failures += check(load(head_only).digest == loaded.digest, "head digest deterministic");

        Adapter both = full_adapter();
        add_head(both, 90);
        const q::LoraAdapter combined = load(both);
        failures += check(combined.head && combined.adapted_modules == 5, "the head beside four layer modules");
        failures += check(combined.digest != load(full_adapter()).digest && combined.digest != loaded.digest,
                          "the digest sees the head");
        failures += check(!load(full_adapter()).head, "an adapter without lm_head has no head");
    }

    // The permutation helper is a pure reordering and refuses a ragged A.
    {
        std::vector<float> a(kValueWidth);
        for (std::size_t i = 0; i < a.size(); ++i) { a[i] = static_cast<float>(i); }
        const auto tiled = q::lora_tiled_gdn_columns(a, 1, kValueHeads, kKeyHeads, kHeadDim);
        failures += check(tiled[1 * kHeadDim] == static_cast<float>(3 * kHeadDim), "tiled head 1 is HF head 3");
        bool threw = false;
        try {
            (void)q::lora_tiled_gdn_columns(std::vector<float>(5), 1, kValueHeads, kKeyHeads, kHeadDim);
        } catch (const std::invalid_argument&) { threw = true; }
        failures += check(threw, "a ragged A is refused");
    }

    // The routed ablation: read, normalised, counted, and part of the digest.
    {
        Adapter source = full_adapter();
        std::vector<float> direction(kHidden, 0.0f);
        direction[2] = 3.0f;
        direction[5] = 4.0f;
        source.routed["layers.1.direction"] = {"F32", {kHidden}, direction};
        source.routed["layers.1.strength"]  = {"F32", {1}, {2.25f}};
        const q::LoraAdapter loaded         = load(source);
        failures += check(loaded.routed_layers == 1 && !loaded.layers[0].routed && loaded.layers[1].routed,
                          "one routed layer");
        failures += check(loaded.layers[1].routed->strength == 2.25f, "strength");
        failures += check(std::abs(loaded.layers[1].routed->direction[2] - 0.6f) < 1e-6f &&
                              std::abs(loaded.layers[1].routed->direction[5] - 0.8f) < 1e-6f,
                          "direction normalised");
        failures += check(loaded.digest != load(full_adapter()).digest, "digest sees the ablation");

        Adapter only_routed;
        only_routed.routed = source.routed;
        only_routed.tensors.clear();
        // adapter_model.safetensors must hold a tensor; an adapter of the ablation alone keeps one
        // zero-B module.
        only_routed.tensors[name(0, "mlp.shared_expert.down_proj", "A")] = {"F32", {2, kShared}, std::vector<float>(2 * kShared)};
        only_routed.tensors[name(0, "mlp.shared_expert.down_proj", "B")] = {"F32", {kHidden, 2}, std::vector<float>(2 * kHidden)};
        failures += check(load(only_routed).routed_layers == 1, "an ablation beside a zero module loads");

        Adapter half = full_adapter();
        half.routed["layers.1.direction"] = {"F32", {kHidden}, direction};
        failures += check(contains(refusal([&] { (void)load(half); }), "needs both a direction and a strength"),
                          "a direction without a strength is refused");
        Adapter wide = full_adapter();
        wide.routed["layers.1.direction"] = {"F32", {kHidden + 1}, std::vector<float>(kHidden + 1, 1.0f)};
        wide.routed["layers.1.strength"]  = {"F32", {1}, {1.0f}};
        failures += check(contains(refusal([&] { (void)load(wide); }), "is not [16]"), "a wrong direction length");
        Adapter zero = full_adapter();
        zero.routed["layers.0.direction"] = {"F32", {kHidden}, std::vector<float>(kHidden, 0.0f)};
        zero.routed["layers.0.strength"]  = {"F32", {1}, {1.0f}};
        failures += check(contains(refusal([&] { (void)load(zero); }), "zero direction"), "a zero direction");
        Adapter bf = full_adapter();
        bf.routed["layers.0.direction"] = {"BF16", {kHidden}, direction};
        bf.routed["layers.0.strength"]  = {"F32", {1}, {1.0f}};
        failures += check(contains(refusal([&] { (void)load(bf); }), "is not F32"), "a BF16 direction");
        Adapter far = full_adapter();
        far.routed["layers.7.direction"] = {"F32", {kHidden}, direction};
        far.routed["layers.7.strength"]  = {"F32", {1}, {1.0f}};
        failures += check(contains(refusal([&] { (void)load(far); }), "names layer 7"), "a layer past the model");
    }

    // Refusals.
    {
        const auto refused = [&](Adapter a, const std::string& needle, const std::string& what) {
            const std::string message = refusal([&] { (void)load(a); });
            failures += check(contains(message, needle), what + ": got '" + message + "'");
        };
        Adapter experts = full_adapter();
        experts.tensors[name(0, "mlp.experts", "A")] = {"F32", {2, kShared}, values(2 * kShared, 1)};
        refused(experts, "routed experts", "a routed-expert LoRA");
        Adapter target_parameters = full_adapter();
        target_parameters.config["target_parameters"] = {"mlp.experts.down_proj"};
        refused(target_parameters, "target_parameters", "target_parameters in the config");
        Adapter up = full_adapter();
        add_pair(up, 0, "mlp.shared_expert.up_proj", kHidden, 50);
        refused(up, "no LoRA route", "the shared expert's up_proj");
        Adapter wrong_kind = full_adapter();
        add_pair(wrong_kind, 1, "linear_attn.out_proj", kValueWidth, 60);
        refused(wrong_kind, "attention layer", "out_proj on an attention layer");
        Adapter wrong_kind2 = full_adapter();
        add_pair(wrong_kind2, 0, "self_attn.o_proj", kQueryWidth, 70);
        refused(wrong_kind2, "Gated DeltaNet layer", "o_proj on a GDN layer");
        Adapter shape = full_adapter();
        shape.tensors.at(name(1, "self_attn.o_proj", "A")) = {"F32", {2, kQueryWidth + 1}, values(2 * kQueryWidth + 2, 3)};
        refused(shape, "do not match this model", "a shape of another model");
        Adapter lone = full_adapter();
        lone.tensors.erase(name(0, "linear_attn.out_proj", "B"));
        refused(lone, "has only lora_A", "a lone lora_A");
        Adapter vision = full_adapter();
        vision.tensors["base_model.model.model.visual.blocks.0.attn.proj.lora_A.weight"] = {"F32", {2, 4}, values(8, 4)};
        refused(vision, "Vision, MTP and embedding adapters are not supported", "a Vision tensor");
        Adapter embedding = full_adapter();
        embedding.tensors["base_model.model.model.language_model.embed_tokens.lora_embedding_A"] = {"F32", {2, kVocab},
                                                                                                    values(2 * kVocab, 5)};
        refused(embedding, "is not in a text layer", "an embedding tensor");
        Adapter head_vocab = full_adapter();
        add_head(head_vocab, 91, kVocab + 8);
        refused(head_vocab, "lm_head has lora_A/lora_B shapes that do not match", "a head of another vocabulary");
        Adapter head_lone = full_adapter();
        add_head(head_lone, 92);
        head_lone.tensors.erase("base_model.model.lm_head.lora_A.weight");
        refused(head_lone, "lm_head has only lora_B", "a lone head lora_B");
        Adapter head_dora = full_adapter();
        add_head(head_dora, 93);
        head_dora.tensors["base_model.model.lm_head.lora_magnitude_vector"] = {"F32", {kVocab}, values(kVocab, 6)};
        refused(head_dora, "is not a lora_A or lora_B weight", "a head DoRA magnitude");
        Adapter far = full_adapter();
        add_pair(far, 9, "mlp.shared_expert.down_proj", kShared, 80);
        refused(far, "names layer 9", "a layer past the model");
        Adapter dora = full_adapter();
        dora.config["use_dora"] = true;
        refused(dora, "use_dora", "DoRA");
        Adapter nan = full_adapter();
        nan.tensors.at(name(0, "linear_attn.out_proj", "B")).values[0] = std::nanf("");
        refused(nan, "non-finite", "a NaN");
    }

    fs::remove_all(root);
    if (failures == 0) { std::cout << "qwen4_exp lora: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
