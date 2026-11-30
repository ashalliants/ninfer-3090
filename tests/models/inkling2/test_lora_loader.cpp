// Written for NInfer-3090.
//
// Inkling-2-Mini's LoRA loader (load_lora_adapter, src/models/inkling2/program/adapters.h) on synthetic PEFT
// directories, against a small TextConfig whose sizes all differ (hidden 24, q 10, rel 6, kv 5, I 7, vocab 11,
// 4 experts, 3 layers), so a transposed or misplaced matrix cannot pass for the right one. Every tensor holds values
// of its own, and each check compares what the loader kept with the values written for that tensor:
//
//  1. Every accepted target: the six attention projections (attn.wq_du, wr_du, gate_attn, wk_dv, wv_dv, wo_ud) at their
//     [r, in] / [out, r] shapes, the routed experts (mlp.experts.w1, w3, w2) with A and B each shared (n 1) or per
//     expert (n E), and the head (lm_head and unembed), under all four name prefixes (PEFT's base_model.model.model.llm.,
//     base_model.model.language_model., Tinker's language_model. and model.llm.). Each lands on its layer, site or
//     matrix with its values: FP32 exactly, the experts' as BF16 rounded to nearest even (ties included); the per-expert
//     flags say n E; layers[l] is sites[l][wo_ud]; the digest changes with a value.
//  2. Refusals: each attention site and the head at a wrong shape, an expert n that is neither 1 nor E, an expert of
//     the wrong input size, a pair missing its A or B, the head named twice (lm_head and unembed), one module under two
//     prefixes, a layer past the model, unknown modules and prefixes, non-finite values, a BF16 file, an adapter of no
//     module, and the earlier cases (DoRA, block-diagonal LoRA, another module).
//  3. With --device (registered as ninfer_inkling2_lora_loader_device_test, a gpu test): DeviceLora's upload of the
//     same adapter: each site, expert matrix and the head reads back as the host values, at 256-byte boundaries, with
//     the rank, scale and per-expert flags the kernels take, and a, b as the wo_ud sites.
//
// No artifact and, without --device, no GPU.

#include "models/inkling2/config.h"
#include "models/inkling2/program/adapters.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ink = ninfer::models::inkling2;
namespace fs  = std::filesystem;
using Shape   = std::vector<std::uint64_t>;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

// FP32 to BF16 bits, round to nearest even (finite values), written out here rather than taken from the loader.
std::uint16_t to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lower = u & 0xFFFFU, upper = u >> 16;
    if (lower > 0x8000U || (lower == 0x8000U && (upper & 1U) != 0)) { return static_cast<std::uint16_t>(upper + 1); }
    return static_cast<std::uint16_t>(upper);
}

struct Tensor {
    std::string name;
    Shape shape;
    std::vector<float> values;
    std::string dtype = "F32";
};

std::uint64_t count(const Shape& shape) {
    std::uint64_t n = 1;
    for (const auto d : shape) { n *= d; }
    return n;
}

// Distinct values per tensor: tensor `id`'s element i is id + i / 4096 (exact in FP32; most need BF16 rounding).
Tensor make(const std::string& name, Shape shape, int id) {
    Tensor t{name, std::move(shape), {}};
    t.values.resize(count(t.shape));
    for (std::size_t i = 0; i < t.values.size(); ++i) { t.values[i] = static_cast<float>(id) + static_cast<float>(i) / 4096.0F; }
    return t;
}

std::string safetensors(const std::vector<Tensor>& tensors) {
    std::string header = "{", payload;
    for (const auto& t : tensors) {
        std::string dims;
        for (const auto d : t.shape) { dims += (dims.empty() ? "" : ",") + std::to_string(d); }
        const std::size_t width = t.dtype == "BF16" ? 2 : 4, begin = payload.size();
        if (width == 2) {
            for (const float v : t.values) {
                const std::uint16_t b = to_bf16(v);
                payload.append(reinterpret_cast<const char*>(&b), 2);
            }
        } else {
            payload.append(reinterpret_cast<const char*>(t.values.data()), t.values.size() * 4);
        }
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + dims + "],\"data_offsets\":[" + std::to_string(begin) + "," +
                  std::to_string(payload.size()) + "]},";
    }
    header += "\"__metadata__\":{\"format\":\"pt\"}}";
    std::string out(8, '\0');
    const std::uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) { out[static_cast<std::size_t>(i)] = static_cast<char>((n >> (8 * i)) & 0xFF); }
    return out + header + payload;
}

void write(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out << bytes;
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

class Scratch {
public:
    Scratch() : root_(fs::temp_directory_path() / ("ninfer-inkling2-lora-loader-" + std::to_string(std::random_device{}()))) {
        fs::create_directories(root_);
    }
    ~Scratch() {
        std::error_code ignored;
        fs::remove_all(root_, ignored);
    }
    Scratch(const Scratch&)            = delete;
    Scratch& operator=(const Scratch&) = delete;

    // A PEFT directory holding `tensors` under `config` (adapter_config.json).
    fs::path adapter(const std::string& name, const std::vector<Tensor>& tensors,
                     const std::string& config = R"({"peft_type":"LORA","task_type":"CAUSAL_LM","r":2,"lora_alpha":4})") {
        const fs::path dir = root_ / name;
        fs::create_directories(dir);
        write(dir / "adapter_config.json", config);
        write(dir / "adapter_model.safetensors", safetensors(tensors));
        return dir;
    }

private:
    fs::path root_;
};

bool refused(const std::function<void()>& f, const std::string& needle) {
    try {
        f();
    } catch (const std::invalid_argument& error) {
        const bool found = std::string(error.what()).find(needle) != std::string::npos;
        if (!found) { std::printf("      (refused, but: %s)\n", error.what()); }
        return found;
    }
    std::printf("      (loaded)\n");
    return false;
}

ink::TextConfig small_config(std::uint32_t experts = 4) {
    ink::TextConfig c;
    c.hidden_size = 24, c.num_hidden_layers = 3, c.num_layer_visits = 3;
    c.heads = 2, c.kv_heads = 1, c.head_dim = 5, c.d_rel = 3;
    c.experts = experts, c.experts_per_token = 2, c.moe_intermediate = 7;
    c.vocab_size = 11, c.unpadded_vocab_size = 11;
    c.local = std::vector<bool>(3, false);
    return c;
}

constexpr int kRank = 2;
const char* const kSiteNames[ink::kLoraSites]        = {"wq_du", "wr_du", "gate_attn", "wk_dv", "wv_dv", "wo_ud"};
const char* const kExpertNames[ink::kLoraExpertMatrices] = {"w1", "w3", "w2"};

struct Sizes {
    std::uint64_t site_in[ink::kLoraSites], site_out[ink::kLoraSites], expert_in[ink::kLoraExpertMatrices],
        expert_out[ink::kLoraExpertMatrices], hidden, vocab, experts;
};

Sizes sizes(const ink::TextConfig& c) {
    const std::uint64_t h = c.hidden_size, q = std::uint64_t(c.heads) * c.head_dim, kv = std::uint64_t(c.kv_heads) * c.head_dim,
                        rel = std::uint64_t(c.heads) * c.d_rel, inter = c.moe_intermediate;
    return Sizes{{h, h, h, h, h, q}, {q, rel, q, kv, kv, h}, {h, h, inter}, {inter, inter, h}, h, c.vocab_size, c.experts};
}

std::string attn_name(const std::string& prefix, int layer, int site, bool a) {
    return prefix + "layers." + std::to_string(layer) + ".attn." + kSiteNames[site] + (a ? ".lora_A.weight" : ".lora_B.weight");
}
std::string expert_name(const std::string& prefix, int layer, int m, bool a) {
    return prefix + "layers." + std::to_string(layer) + ".mlp.experts." + kExpertNames[m] + (a ? ".lora_A.weight" : ".lora_B.weight");
}

// The full synthetic adapter: what it holds, and where each tensor must land.
struct Expected {
    std::vector<Tensor> tensors;
    std::map<std::pair<int, int>, std::pair<int, int>> sites;   // (layer, site) -> indices of A and B in tensors
    std::map<std::pair<int, int>, std::pair<int, int>> experts; // (layer, matrix) -> indices of A and B
    std::pair<int, int> head{-1, -1};
};

Expected full_adapter(const ink::TextConfig& config) {
    const Sizes s = sizes(config);
    const std::uint64_t r = kRank, E = s.experts;
    Expected x;
    int id = 1;
    const auto add = [&](const std::string& name, Shape shape) {
        x.tensors.push_back(make(name, std::move(shape), id++));
        return static_cast<int>(x.tensors.size() - 1);
    };
    // Layer 0: all six attention sites, PEFT's names.
    for (int site = 0; site < ink::kLoraSites; ++site) {
        const int a = add(attn_name("base_model.model.model.llm.", 0, site, true), {r, s.site_in[site]});
        const int b = add(attn_name("base_model.model.model.llm.", 0, site, false), {s.site_out[site], r});
        x.sites[{0, site}] = {a, b};
    }
    // Layer 2: three sites under the three other prefixes.
    const std::pair<const char*, int> layer2[] = {
        {"model.llm.", ink::kLoraQ}, {"base_model.model.language_model.", ink::kLoraRel}, {"language_model.", ink::kLoraOutput}};
    for (const auto& [prefix, site] : layer2) {
        const int a = add(attn_name(prefix, 2, site, true), {r, s.site_in[site]});
        const int b = add(attn_name(prefix, 2, site, false), {s.site_out[site], r});
        x.sites[{2, site}] = {a, b};
    }
    // Layer 1: the experts in Tinker's form and its mirror: w1 A shared, B per expert; w3 A per expert, B shared;
    // w2 both per expert.
    const std::uint64_t nA[] = {1, E, E}, nB[] = {E, 1, E};
    for (int m = 0; m < ink::kLoraExpertMatrices; ++m) {
        const int a = add(expert_name("language_model.", 1, m, true), {nA[m], r, s.expert_in[m]});
        const int b = add(expert_name("language_model.", 1, m, false), {nB[m], s.expert_out[m], r});
        x.experts[{1, m}] = {a, b};
    }
    // Layer 2: w2 with both shared, PEFT's names.
    {
        const int a = add(expert_name("base_model.model.model.llm.", 2, ink::kLoraExpertDown, true), {1, r, s.expert_in[ink::kLoraExpertDown]});
        const int b = add(expert_name("base_model.model.model.llm.", 2, ink::kLoraExpertDown, false), {1, s.expert_out[ink::kLoraExpertDown], r});
        x.experts[{2, ink::kLoraExpertDown}] = {a, b};
    }
    // BF16 rounding ties and edges in w1's B (layer 1): 1 + 2^-8 rounds down to even, 1 + 3 * 2^-8 up to even, a
    // value just over a tie up, a negative tie, and an exact value.
    {
        auto& v = x.tensors[static_cast<std::size_t>(x.experts[{1, ink::kLoraExpertGate}].second)].values;
        v[0] = 1.0F + std::ldexp(1.0F, -8), v[1] = 1.0F + 3 * std::ldexp(1.0F, -8), v[2] = 1.0F + std::ldexp(1.0F, -8) + std::ldexp(1.0F, -20);
        v[3] = -(1.0F + std::ldexp(1.0F, -8)), v[4] = 0.5F;
    }
    x.head = {add("language_model.lm_head.lora_A.weight", {r, s.hidden}), add("language_model.lm_head.lora_B.weight", {s.vocab, r})};
    return x;
}

std::vector<std::uint16_t> bf16_of(const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) { out[i] = to_bf16(v[i]); }
    return out;
}

void test_full(Scratch& scratch, const ink::TextConfig& config, ink::LoraAdapter& out) {
    const Expected x = full_adapter(config);
    const auto dir   = scratch.adapter("full", x.tensors);
    const ink::LoraAdapter lora = ink::load_lora_adapter({"full", dir}, config);
    check(lora.rank == kRank && lora.alpha == 4.0F && lora.scale == 2.0F, "r 2, alpha 4: scale 2");
    check(lora.sites.size() == 3 && lora.layers.size() == 3 && lora.experts.size() == 3, "one entry per physical layer");
    bool sites_ok = true, layers_ok = true;
    for (int l = 0; l < 3; ++l) {
        for (int site = 0; site < ink::kLoraSites; ++site) {
            const auto& got   = lora.sites[static_cast<std::size_t>(l)][static_cast<std::size_t>(site)];
            const auto found  = x.sites.find({l, site});
            const bool expect = found != x.sites.end();
            bool ok           = got.has_value() == expect;
            if (ok && expect) {
                ok = got->a == x.tensors[static_cast<std::size_t>(found->second.first)].values &&
                     got->b == x.tensors[static_cast<std::size_t>(found->second.second)].values;
            }
            if (!ok) { std::printf("      layer %d attn.%s: wrong\n", l, kSiteNames[site]); }
            sites_ok = sites_ok && ok;
        }
        const auto& wo = lora.sites[static_cast<std::size_t>(l)][ink::kLoraOutput];
        const auto& ly = lora.layers[static_cast<std::size_t>(l)];
        layers_ok = layers_ok && wo.has_value() == ly.has_value() && (!wo || (wo->a == ly->a && wo->b == ly->b));
    }
    check(sites_ok, "each attention site (6 at layer 0 under PEFT's prefix; q, rel, wo_ud at layer 2 under the other three) holds its "
                    "own A [r, in] and B [out, r], and no other site is set");
    check(layers_ok, "layers[l] is the wo_ud site of layer l");
    bool experts_ok = true;
    for (int l = 0; l < 3; ++l) {
        for (int m = 0; m < ink::kLoraExpertMatrices; ++m) {
            const auto& got   = lora.experts[static_cast<std::size_t>(l)][static_cast<std::size_t>(m)];
            const auto found  = x.experts.find({l, m});
            const bool expect = found != x.experts.end();
            bool ok           = got.has_value() == expect;
            if (ok && expect) {
                const Tensor& a = x.tensors[static_cast<std::size_t>(found->second.first)];
                const Tensor& b = x.tensors[static_cast<std::size_t>(found->second.second)];
                ok = got->a == bf16_of(a.values) && got->b == bf16_of(b.values) && got->a_experts == (a.shape[0] == config.experts) &&
                     got->b_experts == (b.shape[0] == config.experts);
            }
            if (!ok) { std::printf("      layer %d mlp.experts.%s: wrong\n", l, kExpertNames[m]); }
            experts_ok = experts_ok && ok;
        }
    }
    check(experts_ok, "each expert matrix (w1 A shared / B per expert, w3 A per expert / B shared, w2 both per expert at layer 1; w2 "
                      "both shared at layer 2) holds its BF16 values and per-expert flags, and no other matrix is set");
    {
        const auto& b = lora.experts[1][ink::kLoraExpertGate]->b;
        check(b[0] == 0x3F80 && b[1] == 0x3F82 && b[2] == 0x3F81 && b[3] == 0xBF80 && b[4] == 0x3F00,
              "BF16 conversion rounds to nearest even (1 + 2^-8 -> 1, 1 + 3 2^-8 -> 1 + 2^-6, past a tie -> up, -(1 + 2^-8) -> -1)");
        // The layouts by hand: w1's B [E, I, r] holds expert 3's row 6, column 1 at (3 * 7 + 6) * 2 + 1; w3's A [E, r, H]
        // holds expert 2's row 1, column 5 at (2 * 2 + 1) * 24 + 5; the shared w1 A [1, r, H] row 1, column 23 at 47.
        const Tensor& w1b = x.tensors[static_cast<std::size_t>(x.experts.at({1, ink::kLoraExpertGate}).second)];
        const Tensor& w3a = x.tensors[static_cast<std::size_t>(x.experts.at({1, ink::kLoraExpertUp}).first)];
        const Tensor& w1a = x.tensors[static_cast<std::size_t>(x.experts.at({1, ink::kLoraExpertGate}).first)];
        const auto& e1 = *lora.experts[1][ink::kLoraExpertGate];
        const auto& e3 = *lora.experts[1][ink::kLoraExpertUp];
        check(e1.b.size() == 4 * 7 * 2 && e1.b[(3 * 7 + 6) * 2 + 1] == to_bf16(w1b.values[(3 * 7 + 6) * 2 + 1]) && e3.a.size() == 4 * 2 * 24 &&
                  e3.a[(2 * 2 + 1) * 24 + 5] == to_bf16(w3a.values[(2 * 2 + 1) * 24 + 5]) && e1.a.size() == 2 * 24 &&
                  e1.a[47] == to_bf16(w1a.values[47]),
              "expert matrices keep the [n, r, in] / [n, out, r] row-major layout (n 1 shared, n E per expert)");
    }
    check(lora.head && lora.head->a == x.tensors[static_cast<std::size_t>(x.head.first)].values &&
              lora.head->b == x.tensors[static_cast<std::size_t>(x.head.second)].values,
          "the head (language_model.lm_head) holds its A [r, hidden] and B [vocab, r]");
    check(lora.digest != 0, "the digest is set");
    {
        Expected changed = x;
        changed.tensors[static_cast<std::size_t>(changed.experts.at({2, ink::kLoraExpertDown}).first)].values[3] += 1.0F;
        const auto dir2 = scratch.adapter("full-changed", changed.tensors);
        check(ink::load_lora_adapter({"full", dir2}, config).digest != lora.digest, "a changed expert value changes the digest");
    }
    out = lora;
}

void test_other_forms(Scratch& scratch, const ink::TextConfig& config) {
    const Sizes s = sizes(config);
    const std::uint64_t r = kRank;
    {
        // The head alone, as unembed under PEFT's other prefix; with use_rslora the scale is alpha / sqrt(r).
        const std::vector<Tensor> t = {make("base_model.model.language_model.unembed.lora_A.weight", {r, s.hidden}, 1),
                                       make("base_model.model.language_model.unembed.lora_B.weight", {s.vocab, r}, 2)};
        const auto lora = ink::load_lora_adapter(
            {"head", scratch.adapter("head", t, R"({"peft_type":"LORA","r":2,"lora_alpha":4,"use_rslora":true})")}, config);
        bool none = true;
        for (const auto& layer : lora.sites)
            for (const auto& site : layer) { none = none && !site; }
        for (const auto& layer : lora.experts)
            for (const auto& m : layer) { none = none && !m; }
        check(lora.head && lora.head->a == t[0].values && lora.head->b == t[1].values && none &&
                  std::fabs(lora.scale - 4.0F / std::sqrt(2.0F)) < 1e-6F,
              "the head alone (unembed): loads with nothing else set, scale alpha / sqrt(r) under use_rslora");
    }
    {
        // PEFT's top-level head (a wrapper that holds lm_head itself) is the output head; nothing else takes that prefix.
        const std::vector<Tensor> t = {make("base_model.model.lm_head.lora_A.weight", {r, s.hidden}, 1),
                                       make("base_model.model.lm_head.lora_B.weight", {s.vocab, r}, 2)};
        const auto lora = ink::load_lora_adapter({"top", scratch.adapter("top-head", t)}, config);
        check(lora.head && lora.head->a == t[0].values && lora.head->b == t[1].values,
              "PEFT's top-level base_model.model.lm_head is the output head");
        const std::vector<Tensor> bad = {make("base_model.model.layers.0.attn.wq_du.lora_A.weight", {r, s.hidden}, 1),
                                         make("base_model.model.layers.0.attn.wq_du.lora_B.weight", {s.hidden, r}, 2)};
        check(refused([&] { (void)ink::load_lora_adapter({"bad", scratch.adapter("top-layer", bad)}, config); }, "cannot adapt"),
              "base_model.model. with anything but lm_head is still refused");
    }
    {
        // A model of one expert: n 1 is the only n, and is not "per expert".
        const ink::TextConfig one = small_config(1);
        const std::vector<Tensor> t = {make(expert_name("language_model.", 0, ink::kLoraExpertUp, true), {1, r, s.hidden}, 1),
                                       make(expert_name("language_model.", 0, ink::kLoraExpertUp, false), {1, s.expert_out[1], r}, 2)};
        const auto lora = ink::load_lora_adapter({"one", scratch.adapter("one-expert", t)}, one);
        const auto& m   = lora.experts[0][ink::kLoraExpertUp];
        check(m && !m->a_experts && !m->b_experts && m->a == bf16_of(t[0].values), "one expert: [1, r, in] loads as shared");
    }
}

void test_refusals(Scratch& scratch, const ink::TextConfig& config) {
    const Sizes s = sizes(config);
    const std::uint64_t r = kRank, E = s.experts;
    int n = 0;
    const auto load = [&](const std::vector<Tensor>& t, const std::string& cfg = R"({"peft_type":"LORA","r":2,"lora_alpha":4})") {
        const auto dir = scratch.adapter("refuse-" + std::to_string(n++), t, cfg);
        return [dir, &config] { (void)ink::load_lora_adapter({"x", dir}, config); };
    };
    const std::string P = "language_model.";
    // Each attention site at the wrong shape, A and B each: A [r, out] and B [in, r] (every in and out differ here).
    bool shapes = true;
    for (int site = 0; site < ink::kLoraSites; ++site) {
        const std::string what = std::string("attn.") + kSiteNames[site];
        shapes = refused(load({make(attn_name(P, 1, site, true), {r, s.site_out[site]}, 1), make(attn_name(P, 1, site, false), {s.site_out[site], r}, 2)}),
                         what) && shapes;
        shapes = refused(load({make(attn_name(P, 1, site, true), {r, s.site_in[site]}, 1), make(attn_name(P, 1, site, false), {s.site_in[site], r}, 2)}),
                         what) && shapes;
        // A rank that is not r.
        shapes = refused(load({make(attn_name(P, 1, site, true), {r + 1, s.site_in[site]}, 1),
                               make(attn_name(P, 1, site, false), {s.site_out[site], r + 1}, 2)}),
                         what) && shapes;
    }
    check(shapes, "each attention site with A or B at another site's shape, or another rank, is refused naming it");
    check(refused(load({make(P + "lm_head.lora_A.weight", {r, s.hidden}, 1), make(P + "lm_head.lora_B.weight", {s.hidden, r}, 2)}), "output head") &&
              refused(load({make(P + "lm_head.lora_A.weight", {r, s.vocab}, 1), make(P + "lm_head.lora_B.weight", {s.vocab, r}, 2)}), "output head"),
          "the head at a wrong shape is refused");
    check(refused(load({make(expert_name(P, 0, 0, true), {2, r, s.hidden}, 1), make(expert_name(P, 0, 0, false), {E, s.expert_out[0], r}, 2)}),
                  "experts' matrices") &&
              refused(load({make(expert_name(P, 0, 2, true), {E, r, s.expert_in[2]}, 1), make(expert_name(P, 0, 2, false), {E + 1, s.hidden, r}, 2)}),
                      "experts' matrices"),
          "an expert matrix of n neither 1 nor E is refused");
    check(refused(load({make(expert_name(P, 0, 2, true), {E, r, s.hidden}, 1), make(expert_name(P, 0, 2, false), {E, s.hidden, r}, 2)}),
                  "mlp.experts.w2") &&
              refused(load({make(expert_name(P, 0, 0, true), {E, r, s.hidden}, 1), make(expert_name(P, 0, 0, false), {E, s.hidden, r}, 2)}),
                      "mlp.experts.w1") &&
              refused(load({make(expert_name(P, 0, 1, true), {r, s.hidden}, 1), make(expert_name(P, 0, 1, false), {E, s.expert_out[1], r}, 2)}),
                      "lora_A") &&
              refused(load({make(expert_name(P, 0, 1, true), {1, 1, r, s.hidden}, 1), make(expert_name(P, 0, 1, false), {1, s.expert_out[1], r}, 2)}),
                      "mlp.experts.w3"),
          "an expert matrix of the wrong in or out size, or not three-dimensional, is refused");
    check(refused(load({make(expert_name(P, 0, 1, true), {1, r, s.hidden}, 1)}), "mlp.experts.w3 has only one of") &&
              refused(load({make(attn_name(P, 2, ink::kLoraV, false), {s.site_out[ink::kLoraV], r}, 1)}), "attn.wv_dv has only one of") &&
              refused(load({make(P + "lm_head.lora_B.weight", {s.vocab, r}, 1)}), "output head has only one of"),
          "a pair with only one of A and B is refused (expert, attention, head)");
    check(refused(load({make(P + "lm_head.lora_A.weight", {r, s.hidden}, 1), make(P + "unembed.lora_A.weight", {r, s.hidden}, 2),
                        make(P + "lm_head.lora_B.weight", {s.vocab, r}, 3)}),
                  "appears twice") &&
              refused(load({make(attn_name("base_model.model.model.llm.", 0, ink::kLoraOutput, true), {r, s.site_in[5]}, 1),
                            make(attn_name("language_model.", 0, ink::kLoraOutput, true), {r, s.site_in[5]}, 2),
                            make(attn_name("language_model.", 0, ink::kLoraOutput, false), {s.site_out[5], r}, 3)}),
                      "appears twice"),
          "one module named twice (lm_head and unembed; PEFT's and Tinker's prefix) is refused");
    check(refused(load({make(attn_name(P, 3, 0, true), {r, s.hidden}, 1)}), "names layer 3") &&
              refused(load({make(expert_name(P, 3, 0, true), {1, r, s.hidden}, 1)}), "names layer 3"),
          "a layer past the model is refused");
    bool unknown = true;
    for (const std::string name : {"transformer.layers.0.attn.wo_ud.lora_A.weight", "base_model.model.model.layers.0.attn.wo_ud.lora_A.weight",
                                   "language_model.layers.0.mlp.shared_experts.w1.lora_A.weight", "language_model.layers.0.mlp.experts.w4.lora_A.weight",
                                   "language_model.layers.0.mlp.router.lora_A.weight", "language_model.layers.0.attn.wo_ud.lora_C.weight",
                                   "language_model.layers.0.attn.wo_ud.lora_A.bias", "language_model.layers.x.attn.wo_ud.lora_A.weight",
                                   "language_model.layers.0attn.wo_ud.lora_A.weight", "language_model.lm_head2.lora_A.weight",
                                   "language_model.embed.lora_A.weight", "language_model.layers.0.attn.wo_ud.lora_A.weight.extra"}) {
        unknown = refused(load({make(name, {r, s.hidden}, 1)}), "cannot adapt") && unknown;
    }
    check(unknown, "unknown prefixes, modules and tails are refused as modules Inkling-2 cannot adapt");
    {
        auto bad = make(expert_name(P, 0, 0, false), {E, s.expert_out[0], r}, 2);
        bad.values[5] = std::numeric_limits<float>::infinity();
        auto nan = make(attn_name(P, 0, 0, false), {s.site_out[0], r}, 2);
        nan.values[1] = std::numeric_limits<float>::quiet_NaN();
        check(refused(load({make(expert_name(P, 0, 0, true), {1, r, s.hidden}, 1), bad}), "non-finite") &&
                  refused(load({make(attn_name(P, 0, 0, true), {r, s.hidden}, 1), nan}), "non-finite"),
              "a non-finite expert or attention value is refused");
    }
    {
        auto a = make(expert_name(P, 0, 0, true), {1, r, s.hidden}, 1);
        a.dtype = "BF16";
        check(refused(load({a, make(expert_name(P, 0, 0, false), {E, s.expert_out[0], r}, 2)}), "F32"), "a BF16 safetensors file is refused");
    }
    check(refused(load({}), "adapts no module"), "an adapter of no module is refused");
    // The earlier refusals, on the same small config.
    check(refused(load({}, R"({"peft_type":"LORA","r":2,"lora_alpha":2,"use_dora":true})"), "use_dora"), "a DoRA adapter is refused");
    check(refused(load({make(attn_name("base_model.model.model.llm.", 0, ink::kLoraOutput, true), {r, s.site_in[5]}, 1)},
                       R"({"peft_type":"LORA","r":2,"lora_alpha":2,"use_bdlora":true})"),
                  "use_bdlora"),
          "a block-diagonal LoRA adapter is refused");
    check(refused(load({make("base_model.model.model.llm.layers.0.attn.attn_sink_proj.lora_A.weight", {r, s.hidden}, 1)}), "cannot adapt"),
          "a LoRA on another module is refused");
    check(refused(load({}, R"({"peft_type":"LORA","r":17,"lora_alpha":2})"), "r must be"), "r 17 is refused (the kernels take up to 16)");
}

template <class T> std::vector<T> read_back(const ink::DeviceLora& d, const void* p, std::size_t n, bool& aligned) {
    std::vector<T> out(n);
    const std::size_t offset = static_cast<std::size_t>(static_cast<const std::byte*>(p) - static_cast<const std::byte*>(d.memory.p));
    aligned = aligned && offset % 256 == 0;
    d.memory.copy_to_host(out.data(), n * sizeof(T), offset);
    return out;
}

void test_device(const ink::LoraAdapter& lora) {
    const ink::DeviceLora d(lora);
    bool aligned = true, sites_ok = d.sites.size() == lora.sites.size() && d.a.size() == lora.sites.size() && d.b.size() == lora.sites.size();
    for (std::size_t l = 0; sites_ok && l < lora.sites.size(); ++l) {
        for (int s = 0; s < ink::kLoraSites; ++s) {
            const auto& host = lora.sites[l][static_cast<std::size_t>(s)];
            const auto& dev  = d.sites[l][static_cast<std::size_t>(s)];
            if (!host) {
                sites_ok = sites_ok && dev.a == nullptr && dev.b == nullptr;
                continue;
            }
            sites_ok = sites_ok && dev.a != nullptr && dev.b != nullptr && read_back<float>(d, dev.a, host->a.size(), aligned) == host->a &&
                       read_back<float>(d, dev.b, host->b.size(), aligned) == host->b;
        }
        sites_ok = sites_ok && d.a[l] == d.sites[l][ink::kLoraOutput].a && d.b[l] == d.sites[l][ink::kLoraOutput].b;
    }
    check(sites_ok, "DeviceLora: every attention site reads back as its host A and B (null where unset); a, b are the wo_ud sites");
    bool experts_ok = d.experts.size() == lora.experts.size();
    for (std::size_t l = 0; experts_ok && l < lora.experts.size(); ++l) {
        bool any = false;
        for (const auto& m : lora.experts[l]) { any = any || m.has_value(); }
        experts_ok = experts_ok && d.experts[l].has_value() == any;
        if (!any) { continue; }
        const auto& e = *d.experts[l];
        experts_ok    = experts_ok && e.rank == lora.rank && e.scale == lora.scale;
        const ninfer::ops::SituLoraMatrix* dev[] = {&e.gate, &e.up, &e.down};
        for (int m = 0; m < ink::kLoraExpertMatrices; ++m) {
            const auto& host = lora.experts[l][static_cast<std::size_t>(m)];
            if (!host) {
                experts_ok = experts_ok && dev[m]->a == nullptr && dev[m]->b == nullptr;
                continue;
            }
            experts_ok = experts_ok && dev[m]->a_experts == host->a_experts && dev[m]->b_experts == host->b_experts &&
                         read_back<std::uint16_t>(d, dev[m]->a, host->a.size(), aligned) == host->a &&
                         read_back<std::uint16_t>(d, dev[m]->b, host->b.size(), aligned) == host->b;
        }
    }
    check(experts_ok, "DeviceLora: each layer's SituExpertLora (gate w1, up w3, down w2) holds the BF16 matrices, flags, rank and scale");
    check(lora.head && d.head.a != nullptr && read_back<float>(d, d.head.a, lora.head->a.size(), aligned) == lora.head->a &&
              read_back<float>(d, d.head.b, lora.head->b.size(), aligned) == lora.head->b,
          "DeviceLora: the head reads back");
    check(aligned, "DeviceLora: every matrix starts at a 256-byte boundary");
}

} // namespace

int main(int argc, char** argv) {
    const bool device = argc > 1 && std::string(argv[1]) == "--device";
    try {
        Scratch scratch;
        const ink::TextConfig config = small_config();
        ink::LoraAdapter lora;
        test_full(scratch, config, lora);
        if (!device) {
            test_other_forms(scratch, config);
            test_refusals(scratch, config);
        } else {
            test_device(lora);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf(failures ? "FAILED\n" : "PASS\n");
    return failures ? 1 : 0;
}
