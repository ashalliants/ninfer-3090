// The GGML linear registry (src/ops/linear/ggml/ggml_shapes.h) against the dense tensors of the
// Qwen3.8-Flash-Next GGUF packs it serves: every (tensor family, format) of each pack is a
// registered Linear problem (and LinearAdd for the residual projections), every ordered format
// pair of the two-projection families is a registered linear_pair problem, every output head
// format is a registered projection_fp32 head, every token embedding format a registered embedding
// table form, and no registered linear problem, head or embedding format is unused. Muse Glimmer 1.5's
// Q4_K matrices (Linear, attn_input_proj's and linear_swiglu's GGML parents) are checked the same way.
//
// The table mirrors the packs' published tensor allocations (ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-
// RCO-GGUF tensor-allocation/*.rco-allocation.txt for the IQ3_S and IQ3_XXS packs; the IQ2_XS pack
// NInfer shipped first) and Unsloth's UD-IQ3_XXS tensor table. Shapes per family come from the GGUF tensor shapes
// (tools/convert/qwen4_exp.py _check_shapes) at Qwen3.8-Flash-Next's config.

#include "core/weight.h"
#include "ops/linear/ggml/ggml_shapes.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninfer::QType;
namespace d = ninfer::ops::detail;

constexpr QType Q4K = QType::GGML_Q4_K, Q5K = QType::GGML_Q5_K, Q6K = QType::GGML_Q6_K,
                IQ4XS = QType::GGML_IQ4_XS, IQ3S = QType::GGML_IQ3_S, IQ4NL = QType::GGML_IQ4_NL,
                Q80 = QType::GGML_Q8_0, Q20 = QType::GGML_Q2_0;

// A GGUF tensor family's matrix [N, K]; `add`: the projection feeds the residual (LinearAdd).
struct Family {
    const char* name;
    std::int32_t n;
    std::int32_t k;
    bool add;
};

constexpr Family kAttnQkv{"attn_qkv", 10240, 2560, false}; // GDN qkv
constexpr Family kAttnGate{"attn_gate", 6144, 2560, false}; // GDN z
constexpr Family kAttnQ{"attn_q", 12288, 2560, false};      // attention query + gate
constexpr Family kAttnK{"attn_k", 512, 2560, false};
constexpr Family kAttnV{"attn_v", 512, 2560, false};
constexpr Family kAttnOutput{"attn_output", 2560, 6144, true};
constexpr Family kSsmOut{"ssm_out", 2560, 6144, true}; // GDN output
constexpr Family kGateShexp{"ffn_gate_shexp", 640, 2560, false};
constexpr Family kUpShexp{"ffn_up_shexp", 640, 2560, false};
constexpr Family kDownShexp{"ffn_down_shexp", 2560, 640, true};

struct Entry {
    const Family* family;
    std::vector<QType> formats;
};

struct Pack {
    const char* name;
    std::vector<Entry> dense;
    std::vector<QType> output;
    std::vector<QType> token_embedding;
    // Whether the pack's two-projection families, output head and token embedding are served too
    // (Qwen3.8-Flash-Next's are). DeepSeek-V4's dense Linear problems are registered first; its head
    // and embedding follow in their own changes.
    bool complete = true;
};

// iq3-pack-inventory.md, one row per family.
const std::vector<Pack> kPacks = {
    {"IQ2_XS",
     {{&kAttnGate, {IQ3S, IQ4XS, Q6K}},
      {&kAttnK, {IQ3S, IQ4XS, Q6K}},
      {&kAttnOutput, {IQ3S, IQ4XS, Q6K}},
      {&kAttnQ, {IQ3S, IQ4XS}},
      {&kAttnQkv, {IQ3S, IQ4XS}},
      {&kAttnV, {IQ4XS, Q6K}},
      {&kDownShexp, {IQ4NL, Q20, Q80}},
      {&kGateShexp, {IQ3S, IQ4XS, Q6K}},
      {&kUpShexp, {IQ3S, IQ4XS, Q6K}},
      {&kSsmOut, {IQ3S, IQ4XS, Q6K}}},
     {IQ4XS},
     {IQ4XS}},
    {"IQ3_S",
     {{&kAttnGate, {Q4K, Q6K, IQ4XS, Q5K}},
      {&kAttnK, {Q6K, IQ4XS}},
      {&kAttnOutput, {Q4K, Q6K}},
      {&kAttnQ, {IQ4XS, Q4K, Q5K, Q6K}},
      {&kAttnQkv, {Q6K, Q5K, Q4K, IQ4XS}},
      {&kAttnV, {Q6K, Q5K}},
      {&kDownShexp, {IQ4NL, Q80}},
      {&kGateShexp, {Q4K, IQ4XS, Q6K, Q5K}},
      {&kUpShexp, {IQ4XS, Q4K, Q6K, Q5K}},
      {&kSsmOut, {Q6K, Q4K, Q5K}}},
     {Q6K},
     {IQ4XS}},
    {"IQ3_XXS",
     {{&kAttnGate, {IQ3S, Q6K, IQ4XS, Q4K, Q5K}},
      {&kAttnK, {IQ4XS, Q4K, Q6K, Q5K, IQ3S}},
      {&kAttnOutput, {Q6K, Q5K, Q4K}},
      {&kAttnQ, {IQ4XS, Q4K, Q6K, IQ3S}},
      {&kAttnQkv, {IQ4XS, Q6K, Q4K, Q5K}},
      {&kAttnV, {Q6K, Q4K, IQ4XS}},
      {&kDownShexp, {IQ4NL, Q20}},
      {&kGateShexp, {IQ4XS, Q4K, IQ3S, Q5K, Q6K}},
      {&kUpShexp, {IQ3S, Q5K, Q4K, Q6K, IQ4XS}},
      {&kSsmOut, {IQ4XS, IQ3S, Q4K, Q5K, Q6K}}},
     {Q5K},
     {IQ3S}},
    // Unsloth's UD-IQ3_XXS (Dynamic v3.1): every projection Q6_K except one layer's GDN qkv and z and
    // shared-expert gate and up in Q8_0, the shared-expert downs Q8_0; Q6_K head and token
    // embedding. Its tensor table (GGUF headers of unsloth/Qwen3.8-Flash-Next-GGUF).
    {"UD-IQ3_XXS",
     {{&kAttnGate, {Q6K, Q80}},
      {&kAttnK, {Q6K}},
      {&kAttnOutput, {Q6K}},
      {&kAttnQ, {Q6K}},
      {&kAttnQkv, {Q6K, Q80}},
      {&kAttnV, {Q6K}},
      {&kDownShexp, {Q80}},
      {&kGateShexp, {Q6K, Q80}},
      {&kUpShexp, {Q6K, Q80}},
      {&kSsmOut, {Q6K}}},
     {Q6K},
     {Q6K}},
};

// DeepSeek-V4.1-Flash, ISTA's IQ2_XXS build (tests/fixtures/dsv4/ista_iq2_xxs_header.json): hidden 5120,
// every layer's dense tensors in the same format. The compressor, indexer and router weights are BF16
// and not GGML problems.
constexpr Family kV4QA{"attn_q_a", 1280, 5120, false};
constexpr Family kV4KV{"attn_kv", 512, 5120, false};
constexpr Family kV4QB{"attn_q_b", 32768, 1280, false};
constexpr Family kV4OutA{"attn_output_a", 8192, 4096, false};
// One of the eight groups of attn_output_a as its own matrix (a row slice of the tensor), for the
// grouped projection's per-group calls.
constexpr Family kV4OutAGroup{"attn_output_a, one group", 1024, 4096, false};
constexpr Family kV4OutB{"attn_output_b", 5120, 8192, true};
constexpr Family kV4Gate{"ffn_gate_shexp", 2304, 5120, false};
constexpr Family kV4Up{"ffn_up_shexp", 2304, 5120, false};
constexpr Family kV4Down{"ffn_down_shexp", 5120, 2304, true};
// Layers 1 and 14's Engram: the 24 decoded rows (8 heads x 3 orders x 256) to 5 x 5120 (a key per stream and the value).
constexpr Family kV4EngramKv{"engram_kv", 25600, 6144, false};

const Pack kV4Pack{"DeepSeek-V4.1-Flash IQ2_XXS",
                   {{&kV4QA, {Q80}},
                    {&kV4KV, {Q80}},
                    {&kV4QB, {Q5K}},
                    {&kV4OutA, {Q5K}},
                    {&kV4OutAGroup, {Q5K}},
                    {&kV4OutB, {Q5K}},
                    {&kV4Gate, {Q5K}},
                    {&kV4Up, {Q5K}},
                    {&kV4Down, {Q5K}},
                    {&kV4EngramKv, {Q5K}}},
                   {},
                   {},
                   false};

// The Qwen4 instances (qwen4exp): no published GGUF exists yet, so each family admits every format a
// llama.cpp mix gives such a projection (IQ4_XS, IQ3_S, the K-quants and Q8_0; the shared-expert down
// also the Flash-Next packs' IQ4_NL and Q2_0). Geometry: docs/maintainer/qwen4-exp-model.md.
const std::vector<QType> kQwen4Formats = {IQ4XS, IQ3S, Q6K, Q5K, Q4K, Q80};
// The dense 27B, hidden 5120.
constexpr Family kQ27Qkv{"attn_qkv", 10240, 5120, false};
constexpr Family kQ27Gate{"attn_gate", 6144, 5120, false};
constexpr Family kQ27Q{"attn_q", 12288, 5120, false};
constexpr Family kQ27KV{"attn_k / attn_v", 1024, 5120, false};
constexpr Family kQ27Out{"attn_output / ssm_out", 5120, 6144, true};
constexpr Family kQ27FfnGateUp{"ffn_gate / ffn_up", 14336, 5120, false};
constexpr Family kQ27FfnDown{"ffn_down", 5120, 14336, true};
const Pack kQwen4DensePack{"Qwen4-27B",
                           {{&kQ27Qkv, kQwen4Formats},
                            {&kQ27Gate, kQwen4Formats},
                            {&kQ27Q, kQwen4Formats},
                            {&kQ27KV, kQwen4Formats},
                            {&kQ27Out, kQwen4Formats},
                            {&kQ27FfnGateUp, kQwen4Formats},
                            {&kQ27FfnDown, kQwen4Formats}},
                           {},
                           {},
                           false};
// The routed 35B-A3B, hidden 2048.
constexpr Family kQ35QkvQ{"attn_qkv / attn_q", 8192, 2048, false};
constexpr Family kQ35Gate{"attn_gate", 4096, 2048, false};
constexpr Family kQ35Narrow{"attn_k / attn_v / ffn_gate_shexp / ffn_up_shexp", 512, 2048, false};
constexpr Family kQ35Out{"attn_output / ssm_out", 2048, 4096, true};
constexpr Family kQ35Down{"ffn_down_shexp", 2048, 512, true};
const Pack kQwen4RoutedPack{"Qwen4-35B-A3B",
                            {{&kQ35QkvQ, kQwen4Formats},
                             {&kQ35Gate, kQwen4Formats},
                             {&kQ35Narrow, kQwen4Formats},
                             {&kQ35Out, kQwen4Formats},
                             {&kQ35Down, {IQ4XS, IQ4NL, Q6K, Q5K, Q4K, Q80, Q20}}},
                            {},
                            {},
                            false};
// Unsloth's Q8_0 GGUF of the 35B-A3B (unsloth/Qwen4-35B-A3B-GGUF, Q8_0/): every dense projection, the
// output head and the token embedding Q8_0. Its pairs are Q8_0 x Q8_0 at K = 2048 (kGgmlPairShapesQ8).
// Nanbeige (NB-015): hidden 3072, Q8_0 requantize-on-load shapes registered in ggml_shapes.h.
// The lm_head shape [166144, 3072] is registered as a Linear problem even though the Forward
// keeps lm_head on its BF16 route for now.
constexpr Family kNbQ{"attn_q", 6144, 3072, false};
constexpr Family kNbKv{"attn_k / attn_v", 1024, 3072, false};
constexpr Family kNbOut{"attn_output", 3072, 6144, false};
constexpr Family kNbGateUp{"ffn_gate / ffn_up", 10752, 3072, false};
constexpr Family kNbDown{"ffn_down", 3072, 10752, false};
constexpr Family kNbHead{"lm_head", 166144, 3072, false};
const Pack kNanbeigeQ8Pack{"Nanbeige Q8_0",
                           {{&kNbQ, {Q80}}, {&kNbKv, {Q80}}, {&kNbOut, {Q80}},
                            {&kNbGateUp, {Q80}}, {&kNbDown, {Q80}}, {&kNbHead, {Q80}}},
                           {},
                           {},
                           false};

const Pack kQwen4Q8Pack{"Qwen4-35B-A3B Q8_0",
                        {{&kQ35QkvQ, {Q80}}, {&kQ35Gate, {Q80}}, {&kQ35Narrow, {Q80}}, {&kQ35Out, {Q80}}, {&kQ35Down, {Q80}}},
                        {Q80},
                        {Q80},
                        false};

// Muse Glimmer 1.5 (tools/convert/glimmer.py, recipe glimmer_1_5_int4): every text matrix Q4_K, run through
// the Qwen3.5 model code. Its parents are the converter's packing groups: the attention input is one
// query/key/gate/value parent (4096 + 256 + 4096 + 256 rows), the MLP one gate/up parent; the halves are
// the logical gate and up matrices. The output and down projections feed a post-norm (Linear), LinearAdd
// registered too. The head runs through Linear (BF16 logits); the token embedding is BF16, so the GGML
// head and embedding tables do not serve it.
constexpr Family kGlimmerQkgv{"attention query/key/gate/value parent", 8704, 6656, false};
constexpr Family kGlimmerOutput{"attention output", 6656, 4096, true};
constexpr Family kGlimmerGateUp{"mlp gate/up parent", 39936, 6656, false};
constexpr Family kGlimmerGate{"mlp gate", 19968, 6656, false};
constexpr Family kGlimmerUp{"mlp up", 19968, 6656, false};
constexpr Family kGlimmerDown{"mlp down", 6656, 19968, true};
constexpr Family kGlimmerHead{"output head", 202048, 6656, false};
const Pack kGlimmerPack{"Muse Glimmer 1.5 INT4",
                        {{&kGlimmerQkgv, {Q4K}},
                         {&kGlimmerOutput, {Q4K}},
                         {&kGlimmerGateUp, {Q4K}},
                         {&kGlimmerGate, {Q4K}},
                         {&kGlimmerUp, {Q4K}},
                         {&kGlimmerDown, {Q4K}},
                         {&kGlimmerHead, {Q4K}}},
                        {},
                        {},
                        false};

// The two-projection families the forward runs through one linear_pair at decode width.
constexpr std::pair<const Family*, const Family*> kPairs[] = {
    {&kGateShexp, &kUpShexp}, {&kAttnK, &kAttnV}, {&kAttnQkv, &kAttnGate}};

std::string label(const Pack& pack, const Family& family, QType format) {
    return std::string(pack.name) + " " + family.name + " format " + std::to_string(static_cast<int>(format));
}

const std::vector<QType>& formats_of(const Pack& pack, const Family* family) {
    for (const auto& entry : pack.dense) {
        if (entry.family == family) { return entry.formats; }
    }
    throw std::logic_error("pack without the family");
}

int run() {
    int failures = 0;
    const auto fail = [&](const std::string& what) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    };
    std::size_t linear = 0, pairs = 0;
    std::vector<Pack> packs = kPacks;
    packs.push_back(kV4Pack);
    packs.push_back(kQwen4DensePack);
    packs.push_back(kQwen4RoutedPack);
    packs.push_back(kQwen4Q8Pack);
    packs.push_back(kGlimmerPack);
    // Glimmer's fused parents: attn_input_proj's single-parent form and linear_swiglu's, each closed.
    if (!d::ggml_attention_input_registered(Q4K, 4096, 256, 6656) ||
        d::ggml_attention_input_parent(Q4K, kGlimmerQkgv.n, kGlimmerQkgv.k) == nullptr) {
        fail("Glimmer attention input: no attn_input_proj GGML parent");
    }
    if (!d::ggml_swiglu_registered(Q4K, kGlimmerGateUp.n, kGlimmerGateUp.k)) {
        fail("Glimmer gate/up: no linear_swiglu GGML parent");
    }
    if (std::size(d::kGgmlAttentionInputShapes) != 1 || std::size(d::kGgmlSwigluShapes) != 1) {
        fail("a registered GGML attention-input or SwiGLU parent is no model's");
    }
    if (d::ggml_attention_input_registered(Q5K, 4096, 256, 6656) ||
        d::ggml_attention_input_parent(Q4K, 4352, 6656) != nullptr || d::ggml_swiglu_registered(Q4K, 19968, 6656) ||
        d::ggml_swiglu_registered(Q6K, 39936, 6656) || d::ggml_linear_registered(Q4K, 202048, 6656, true)) {
        fail("an unregistered Glimmer parent, format or LinearAdd is admitted");
    }
    packs.push_back(kNanbeigeQ8Pack);
    // The Q8_0 pack's pairs, head and embedding (its pairs are not kPairs' Flash-Next families).
    for (const auto& [n1, n2] : {std::pair{8192, 4096}, std::pair{512, 512}}) {
        if (!d::ggml_pair_registered(Q80, Q80, n1, n2, 2048)) { fail("Qwen4-35B-A3B Q8_0 pair: no linear_pair"); }
    }
    if (!d::ggml_head_registered(Q80) || !d::ggml_embedding_registered(Q80)) {
        fail("Qwen4-35B-A3B Q8_0: no head or embedding");
    }
    for (const auto& pack : packs) {
        for (const auto& entry : pack.dense) {
            const Family& f = *entry.family;
            for (const QType format : entry.formats) {
                ++linear;
                if (!d::ggml_linear_registered(format, f.n, f.k, false)) { fail(label(pack, f, format) + ": no Linear"); }
                if (f.add && !d::ggml_linear_registered(format, f.n, f.k, true)) {
                    fail(label(pack, f, format) + ": no LinearAdd");
                }
            }
        }
        if (!pack.complete) { continue; }
        for (const auto& [first, second] : kPairs) {
            for (const QType a : formats_of(pack, first)) {
                for (const QType b : formats_of(pack, second)) {
                    ++pairs;
                    if (!d::ggml_pair_registered(a, b, first->n, second->n, first->k)) {
                        fail(label(pack, *first, a) + " with " + second->name + " format " +
                             std::to_string(static_cast<int>(b)) + ": no linear_pair");
                    }
                }
            }
        }
        for (const QType format : pack.output) {
            if (!d::ggml_head_registered(format)) {
                fail(std::string(pack.name) + " output format " + std::to_string(static_cast<int>(format)) +
                     ": no projection_fp32 head");
            }
        }
        if (pack.token_embedding.empty()) { fail(std::string(pack.name) + " lists no token embedding"); }
        for (const QType format : pack.token_embedding) {
            if (!d::ggml_embedding_registered(format)) {
                fail(std::string(pack.name) + " token embedding format " +
                     std::to_string(static_cast<int>(format)) + ": no embedding table form");
            }
        }
    }
    // Closed in the other direction: every registered problem is some pack's tensor.
    for (const auto& shape : d::kGgmlLinearShapes) {
        bool used = false, used_add = false;
        for (const auto& pack : packs) {
            for (const auto& entry : pack.dense) {
                if (entry.family->n != shape.n || entry.family->k != shape.k) { continue; }
                for (const QType format : entry.formats) {
                    if (format == shape.format) {
                        used = true;
                        used_add = used_add || entry.family->add;
                    }
                }
            }
        }
        if (!used || shape.linear_add != used_add) {
            fail("registered problem format " + std::to_string(static_cast<int>(shape.format)) + " [" +
                 std::to_string(shape.n) + "," + std::to_string(shape.k) + "] add " +
                 std::to_string(shape.linear_add) + " is no pack's tensor");
        }
    }
    for (const std::int32_t k : {2048, 2560, 5120}) {
        if (!d::ggml_head_k_registered(k)) { fail("head K " + std::to_string(k) + " is not registered"); }
    }
    if (d::ggml_head_k_registered(4096)) { fail("an unregistered head K is admitted"); }
    for (const QType format : d::kGgmlHeadFormats) {
        bool used = false;
        for (const auto& pack : packs) {
            for (const QType f : pack.output) used = used || f == format;
        }
        if (!used) { fail("head format " + std::to_string(static_cast<int>(format)) + " is no pack's head"); }
    }
    for (const QType format : d::kGgmlEmbeddingFormats) {
        bool used = false;
        for (const auto& pack : packs) {
            for (const QType f : pack.token_embedding) used = used || f == format;
        }
        if (!used) {
            fail("embedding format " + std::to_string(static_cast<int>(format)) + " is no pack's embedding");
        }
    }
    // A format outside the registry is refused at a registered shape.
    if (d::ggml_linear_registered(QType::GGML_IQ2_XS, 640, 2560, false) ||
        d::ggml_linear_registered(Q80, 12288, 2560, false) ||
        d::ggml_pair_registered(QType::GGML_IQ2_XS, Q80, 640, 2560) || d::ggml_head_registered(Q4K) ||
        d::ggml_embedding_registered(Q4K) || d::ggml_pair_registered(IQ4XS, IQ4XS, 512, 512, 2048)) {
        fail("an unregistered format is admitted");
    }
    if (failures == 0) {
        std::cout << "GGML registry: " << linear << " (pack, family, format) Linear problems and " << pairs
                  << " linear_pair format pairs of " << packs.size() << " packs registered; "
                  << std::size(d::kGgmlLinearShapes) << " registered problems, each used\n";
    }
    return failures;
}

} // namespace

int main() {
    try {
        return run() == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
