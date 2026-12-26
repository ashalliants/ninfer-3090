#pragma once

// The closed registry of GGML linear problems: the dense projections of the qwen4exp models
// (Qwen3.8-Flash-Next in the exact formats its GGUF stores them in, and the Qwen4 instances) and of
// DeepSeek-V4.1-Flash. One authority for the wrappers'
// admission and for which kernel instances are compiled.

#include "core/weight.h"

#include <cstdint>

namespace ninfer::ops::detail {

struct GgmlLinearShape {
    QType format;
    std::int32_t n;
    std::int32_t k;
    bool linear_add; // also registered for LinearAdd (the residual-producing projections)
};

// Every (format, shape) of the dense tensors of the IQ2_XS, IQ3_S and IQ3_XXS GSQ-RCO packs and of
// Unsloth's UD-IQ3_XXS (their published tensor allocations and tensor tables), then of ISTA's
// DeepSeek-V4.1-Flash IQ2_XXS pack (tests/fixtures/dsv4/ista_iq2_xxs_header.json);
// tests/ops/test_ggml_linear_registry.cpp mirrors them.
inline constexpr GgmlLinearShape kGgmlLinearShapes[] = {
    // GDN qkv
    {QType::GGML_IQ4_XS, 10240, 2560, false},
    {QType::GGML_IQ3_S, 10240, 2560, false},
    {QType::GGML_Q6_K, 10240, 2560, false},
    {QType::GGML_Q5_K, 10240, 2560, false},
    {QType::GGML_Q4_K, 10240, 2560, false},
    {QType::GGML_Q8_0, 10240, 2560, false},
    // GDN z (GGUF attn_gate)
    {QType::GGML_IQ4_XS, 6144, 2560, false},
    {QType::GGML_IQ3_S, 6144, 2560, false},
    {QType::GGML_Q6_K, 6144, 2560, false},
    {QType::GGML_Q5_K, 6144, 2560, false},
    {QType::GGML_Q4_K, 6144, 2560, false},
    {QType::GGML_Q8_0, 6144, 2560, false},
    // attention query + gate
    {QType::GGML_IQ4_XS, 12288, 2560, false},
    {QType::GGML_IQ3_S, 12288, 2560, false},
    {QType::GGML_Q6_K, 12288, 2560, false},
    {QType::GGML_Q5_K, 12288, 2560, false},
    {QType::GGML_Q4_K, 12288, 2560, false},
    // attention key and value
    {QType::GGML_IQ4_XS, 512, 2560, false},
    {QType::GGML_IQ3_S, 512, 2560, false},
    {QType::GGML_Q6_K, 512, 2560, false},
    {QType::GGML_Q5_K, 512, 2560, false},
    {QType::GGML_Q4_K, 512, 2560, false},
    // GDN and attention output
    {QType::GGML_IQ4_XS, 2560, 6144, true},
    {QType::GGML_IQ3_S, 2560, 6144, true},
    {QType::GGML_Q6_K, 2560, 6144, true},
    {QType::GGML_Q5_K, 2560, 6144, true},
    {QType::GGML_Q4_K, 2560, 6144, true},
    // shared-expert gate and up
    {QType::GGML_IQ4_XS, 640, 2560, false},
    {QType::GGML_IQ3_S, 640, 2560, false},
    {QType::GGML_Q6_K, 640, 2560, false},
    {QType::GGML_Q5_K, 640, 2560, false},
    {QType::GGML_Q4_K, 640, 2560, false},
    {QType::GGML_Q8_0, 640, 2560, false},
    // shared-expert down
    {QType::GGML_IQ4_NL, 2560, 640, true},
    {QType::GGML_Q8_0, 2560, 640, true},
    {QType::GGML_Q2_0, 2560, 640, true},
    // DeepSeek-V4.1-Flash (hidden 5120) in ISTA's IQ2_XXS build: the Q8_0 projections of the
    // attention's low-rank query (q_a, 5120 -> 1280) and its one shared KV head (5120 -> 512) ...
    {QType::GGML_Q8_0, 1280, 5120, false},
    {QType::GGML_Q8_0, 512, 5120, false},
    // ... and the Q5_K ones: q_b (1280 -> 64 heads x 512), the two stages of the grouped output
    // projection (a_proj: each of 8 groups takes 4096 values to 1024, as one [8192, 4096] matrix or
    // one [1024, 4096] slice per group; b_proj 8192 -> 5120), and the shared expert (gate/up
    // 5120 -> 2304, down 2304 -> 5120).
    {QType::GGML_Q5_K, 32768, 1280, false},
    {QType::GGML_Q5_K, 8192, 4096, false},
    {QType::GGML_Q5_K, 1024, 4096, false},
    {QType::GGML_Q5_K, 5120, 8192, true},
    {QType::GGML_Q5_K, 2304, 5120, false},
    {QType::GGML_Q5_K, 5120, 2304, true},
    // ... and the Engram's engram_kv: the 24 decoded n-gram rows (6144 values) to a key per
    // hyper-connection stream and one shared value (4 + 1 streams of 5120).
    {QType::GGML_Q5_K, 25600, 6144, false},
    // Qwen4 (qwen4exp) dense 27B, hidden 5120, in any of the llama.cpp mixes its dense projections
    // can take (IQ4_XS, IQ3_S and the K-quants; Q8_0 for the sensitive ones). Its geometry is a
    // pre-release assumption (docs/maintainer/qwen4-exp-model.md): GDN 16 key / 48 value heads of
    // 128, QSA 24 query / 4 KV heads of 256, SwiGLU 14336.
    // GDN qkv and z
    {QType::GGML_IQ4_XS, 10240, 5120, false},
    {QType::GGML_IQ3_S, 10240, 5120, false},
    {QType::GGML_Q6_K, 10240, 5120, false},
    {QType::GGML_Q5_K, 10240, 5120, false},
    {QType::GGML_Q4_K, 10240, 5120, false},
    {QType::GGML_Q8_0, 10240, 5120, false},
    {QType::GGML_IQ4_XS, 6144, 5120, false},
    {QType::GGML_IQ3_S, 6144, 5120, false},
    {QType::GGML_Q6_K, 6144, 5120, false},
    {QType::GGML_Q5_K, 6144, 5120, false},
    {QType::GGML_Q4_K, 6144, 5120, false},
    {QType::GGML_Q8_0, 6144, 5120, false},
    // attention query + gate, key and value
    {QType::GGML_IQ4_XS, 12288, 5120, false},
    {QType::GGML_IQ3_S, 12288, 5120, false},
    {QType::GGML_Q6_K, 12288, 5120, false},
    {QType::GGML_Q5_K, 12288, 5120, false},
    {QType::GGML_Q4_K, 12288, 5120, false},
    {QType::GGML_Q8_0, 12288, 5120, false},
    {QType::GGML_IQ4_XS, 1024, 5120, false},
    {QType::GGML_IQ3_S, 1024, 5120, false},
    {QType::GGML_Q6_K, 1024, 5120, false},
    {QType::GGML_Q5_K, 1024, 5120, false},
    {QType::GGML_Q4_K, 1024, 5120, false},
    {QType::GGML_Q8_0, 1024, 5120, false},
    // GDN and attention output
    {QType::GGML_IQ4_XS, 5120, 6144, true},
    {QType::GGML_IQ3_S, 5120, 6144, true},
    {QType::GGML_Q6_K, 5120, 6144, true},
    {QType::GGML_Q5_K, 5120, 6144, true},
    {QType::GGML_Q4_K, 5120, 6144, true},
    {QType::GGML_Q8_0, 5120, 6144, true},
    // SwiGLU gate and up, down
    {QType::GGML_IQ4_XS, 14336, 5120, false},
    {QType::GGML_IQ3_S, 14336, 5120, false},
    {QType::GGML_Q6_K, 14336, 5120, false},
    {QType::GGML_Q5_K, 14336, 5120, false},
    {QType::GGML_Q4_K, 14336, 5120, false},
    {QType::GGML_Q8_0, 14336, 5120, false},
    {QType::GGML_IQ4_XS, 5120, 14336, true},
    {QType::GGML_IQ3_S, 5120, 14336, true},
    {QType::GGML_Q6_K, 5120, 14336, true},
    {QType::GGML_Q5_K, 5120, 14336, true},
    {QType::GGML_Q4_K, 5120, 14336, true},
    {QType::GGML_Q8_0, 5120, 14336, true},
    // Qwen4-35B-A3B (qwen4exp, routed), hidden 2048: GDN 16 key / 32 value heads of 128 (Qwen3.6-35B-A3B's,
    // which the leaked config does not state), QSA 16 query / 2 KV heads of 256, shared expert 512.
    // GDN qkv and z, attention query + gate, key and value
    {QType::GGML_IQ4_XS, 8192, 2048, false},
    {QType::GGML_IQ3_S, 8192, 2048, false},
    {QType::GGML_Q6_K, 8192, 2048, false},
    {QType::GGML_Q5_K, 8192, 2048, false},
    {QType::GGML_Q4_K, 8192, 2048, false},
    {QType::GGML_Q8_0, 8192, 2048, false},
    {QType::GGML_IQ4_XS, 4096, 2048, false},
    {QType::GGML_IQ3_S, 4096, 2048, false},
    {QType::GGML_Q6_K, 4096, 2048, false},
    {QType::GGML_Q5_K, 4096, 2048, false},
    {QType::GGML_Q4_K, 4096, 2048, false},
    {QType::GGML_Q8_0, 4096, 2048, false},
    {QType::GGML_IQ4_XS, 512, 2048, false},
    {QType::GGML_IQ3_S, 512, 2048, false},
    {QType::GGML_Q6_K, 512, 2048, false},
    {QType::GGML_Q5_K, 512, 2048, false},
    {QType::GGML_Q4_K, 512, 2048, false},
    {QType::GGML_Q8_0, 512, 2048, false},
    // GDN and attention output
    {QType::GGML_IQ4_XS, 2048, 4096, true},
    {QType::GGML_IQ3_S, 2048, 4096, true},
    {QType::GGML_Q6_K, 2048, 4096, true},
    {QType::GGML_Q5_K, 2048, 4096, true},
    {QType::GGML_Q4_K, 2048, 4096, true},
    {QType::GGML_Q8_0, 2048, 4096, true},
    // shared-expert gate and up, down
    {QType::GGML_IQ4_XS, 2048, 512, true},
    {QType::GGML_IQ4_NL, 2048, 512, true},
    {QType::GGML_Q6_K, 2048, 512, true},
    {QType::GGML_Q5_K, 2048, 512, true},
    {QType::GGML_Q4_K, 2048, 512, true},
    {QType::GGML_Q8_0, 2048, 512, true},
    {QType::GGML_Q2_0, 2048, 512, true},
    // Muse Glimmer 1.5 (Meta's INT4 QAT weights re-encoded exactly as Q4_K by tools/convert/glimmer.py),
    // hidden 6656, query width 4096, key/value width 256, SwiGLU 19968. The attention input is one parent of
    // query, key, gate and value rows (4096 + 256 + 4096 + 256; the converter's first packing group),
    // which attn_input_proj runs whole (kGgmlAttentionInputShapes). The attention output and the down
    // projection feed a post-norm before the residual add, so they run as Linear; LinearAdd is
    // registered too, at no extra instances. The gate/up parent runs through linear_swiglu
    // (kGgmlSwigluShapes); its halves are registered for a model that projects them apart.
    {QType::GGML_Q4_K, 8704, 6656, false},
    {QType::GGML_Q4_K, 6656, 4096, true},
    {QType::GGML_Q4_K, 39936, 6656, false},
    {QType::GGML_Q4_K, 19968, 6656, false},
    {QType::GGML_Q4_K, 6656, 19968, true},
    // ... and its vocabulary head, which the Qwen3.5 model code runs through Linear (BF16 logits) at
    // decode, verify, MTP and scoring widths. 202048 rows are 1578.5 MMQ tiles: the wide route
    // computes the last tile partially.
    {QType::GGML_Q4_K, 202048, 6656, false},
    // Nanbeige dense projections (NB-015: load-time BF16->Q8_0 requantization): query (and the
    // lm head's K), key/value, output projection, gate/up, and the down projection (K=10752).
    {QType::GGML_Q8_0, 6144, 3072, false},
    {QType::GGML_Q8_0, 1024, 3072, false},
    {QType::GGML_Q8_0, 3072, 6144, false},
    {QType::GGML_Q8_0, 10752, 3072, false},
    {QType::GGML_Q8_0, 3072, 10752, false},
    {QType::GGML_Q8_0, 166144, 3072, false},
};

// The Q4_K shapes the small-T route (ggml_q4k_small_t.cu) takes at verify widths, 2 to
// kGgmlQ4kSmallTMaxTokens columns: Muse Glimmer 1.5's, where it was measured (RTX 3090, a whole
// verify layer at 8 columns 854 -> 383 us) and its KL divergence checked. Above 16 columns (the
// verify batch of several requests) it takes only shapes of whole 128-row tiles, so the head keeps
// the MMQ route there (ggml_q4k_small_t_supported). The prefill Q4_K GEMM
// (ggml_q4k_gemm.cu) takes the same shapes beyond kGgmlQ4kSmallTMaxTokens columns, all but the
// 202048-row head, which is not whole 128-row tiles and keeps MMQ there. Its sums run in another
// order than the dp4a GEMV's, so another model's Q4_K linears join only once measured the same way;
// until then they keep their routes and their numerics.
struct GgmlQ4kSmallTShape {
    std::int32_t n;
    std::int32_t k;
};
inline constexpr GgmlQ4kSmallTShape kGgmlQ4kSmallTShapes[] = {
    {8704, 6656}, {6656, 4096}, {39936, 6656}, {19968, 6656}, {6656, 19968}, {202048, 6656}};

[[nodiscard]] constexpr bool ggml_q4k_small_t_registered(std::int32_t n, std::int32_t k) {
    for (const auto& shape : kGgmlQ4kSmallTShapes) {
        if (shape.n == n && shape.k == k) { return true; }
    }
    return false;
}

// The K values the decode kernels (ggml_mmvq_launch, ggml_mma_decode_launch) compile instances for:
// both chains list exactly these. A registered shape whose K is missing is a compile error here
// rather than a runtime refusal.
inline constexpr std::int32_t kGgmlCompiledKs[] = {512,  640,  1280, 2048, 2304,  2560, 3072, 4096,
                                                    5120, 6144, 6656, 8192, 10752, 14336, 19968};

[[nodiscard]] constexpr bool ggml_every_registered_k_is_compiled() {
    for (const auto& shape : kGgmlLinearShapes) {
        bool found = false;
        for (const std::int32_t k : kGgmlCompiledKs) { found = found || k == shape.k; }
        if (!found) { return false; }
    }
    return true;
}
static_assert(ggml_every_registered_k_is_compiled(),
              "a registered GGML linear shape has a K with no compiled decode instance: add it to "
              "kGgmlCompiledKs and to the chains in ggml_instances.cuh and ggml_mma_decode.cu");

// The decode route covers 1 <= T <= this; wider calls take the int8 MMA route.
inline constexpr std::int32_t kGgmlDecodeMaxTokens = 8;

// The widest call of the sm_70 tensor-core route of the Q8_0 linears and pairs (ggml_q8_hmma.cuh),
// which computes every column as the one-column decode does.
inline constexpr std::int32_t kGgmlQ8HmmaMaxTokens = 16;

[[nodiscard]] constexpr bool ggml_linear_registered(QType format, std::int32_t n, std::int32_t k,
                                                    bool linear_add) {
    for (const auto& shape : kGgmlLinearShapes) {
        if (shape.format == format && shape.n == n && shape.k == k &&
            (!linear_add || shape.linear_add)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] constexpr bool ggml_k_registered(QType format, std::int32_t k) {
    for (const auto& shape : kGgmlLinearShapes) {
        if (shape.format == format && shape.k == k) { return true; }
    }
    return false;
}

// linear_pair's GGML problems (decode route only): two weights of these registered linear shapes
// ([n1, k] and [n2, k]), each in one of these formats, over one input. They are the shared-expert
// gate/up, the attention key/value and the GDN qkv/z of Qwen3.8-Flash-Next, whose two weights'
// formats differ by layer.
struct GgmlPairShape {
    std::int32_t n1;
    std::int32_t n2;
    std::int32_t k;
};
inline constexpr GgmlPairShape kGgmlPairShapes[] = {{640, 640, 2560}, {512, 512, 2560}, {10240, 6144, 2560}};
// The one K the pair instances are compiled for (ggml_pair.cuh); every pair shape has it.
inline constexpr std::int32_t kGgmlPairK = 2560;
static_assert(kGgmlPairShapes[0].k == kGgmlPairK && kGgmlPairShapes[1].k == kGgmlPairK &&
                  kGgmlPairShapes[2].k == kGgmlPairK,
              "the pair instances are compiled for K = 2560");
inline constexpr QType kGgmlPairFormats[] = {QType::GGML_IQ4_XS, QType::GGML_IQ3_S, QType::GGML_Q6_K,
                                             QType::GGML_Q5_K, QType::GGML_Q4_K, QType::GGML_Q8_0};
// Qwen4-35B-A3B's pairs (K = 2048, both weights Q8_0): the GDN qkv/z, the shared-expert gate/up and the
// attention key/value. One instance set (ggml_pair_q8_0.cu), not every format pair.
inline constexpr std::int32_t kGgmlPairQ8K = 2048;
inline constexpr GgmlPairShape kGgmlPairShapesQ8[] = {{8192, 4096, 2048}, {512, 512, 2048}};

[[nodiscard]] constexpr bool ggml_pair_registered(QType first, QType second, std::int32_t n1, std::int32_t n2,
                                                  std::int32_t k) {
    const auto format_ok = [](QType f) {
        for (const QType g : kGgmlPairFormats) {
            if (g == f) { return true; }
        }
        return false;
    };
    if (!format_ok(first) || !format_ok(second) || !ggml_linear_registered(first, n1, k, false) ||
        !ggml_linear_registered(second, n2, k, false)) {
        return false;
    }
    if (k == kGgmlPairQ8K) {
        if (first != QType::GGML_Q8_0 || second != QType::GGML_Q8_0) { return false; }
        for (const auto& shape : kGgmlPairShapesQ8) {
            if (shape.n1 == n1 && shape.n2 == n2 && shape.k == k) { return true; }
        }
        return false;
    }
    for (const auto& shape : kGgmlPairShapes) {
        if (shape.n1 == n1 && shape.n2 == n2 && shape.k == k) { return true; }
    }
    return false;
}

// Two weights of one shape.
[[nodiscard]] constexpr bool ggml_pair_registered(QType first, QType second, std::int32_t n, std::int32_t k) {
    return ggml_pair_registered(first, second, n, n, k);
}

// attn_input_proj's GGML single-parent form: one parent of query, key, gate and value rows (in that
// order, query_rows + kv_rows + query_rows + kv_rows of them) over `hidden` inputs, run as one Linear
// of the whole parent and split into the four destinations. Muse Glimmer 1.5's attention input.
struct GgmlAttentionInputShape {
    QType format;
    std::int32_t query_rows;
    std::int32_t kv_rows;
    std::int32_t hidden;
};
inline constexpr GgmlAttentionInputShape kGgmlAttentionInputShapes[] = {{QType::GGML_Q4_K, 4096, 256, 6656}};

[[nodiscard]] constexpr bool ggml_attention_input_registered(QType format, std::int32_t query_rows,
                                                             std::int32_t kv_rows, std::int32_t hidden) {
    for (const auto& shape : kGgmlAttentionInputShapes) {
        if (shape.format == format && shape.query_rows == query_rows && shape.kv_rows == kv_rows &&
            shape.hidden == hidden) {
            return true;
        }
    }
    return false;
}

// The registered attention input whose parent has `parent_rows` rows of `hidden` inputs, or nullptr.
[[nodiscard]] constexpr const GgmlAttentionInputShape* ggml_attention_input_parent(QType format,
                                                                                   std::int32_t parent_rows,
                                                                                   std::int32_t hidden) {
    for (const auto& shape : kGgmlAttentionInputShapes) {
        if (shape.format == format && 2 * (shape.query_rows + shape.kv_rows) == parent_rows &&
            shape.hidden == hidden) {
            return &shape;
        }
    }
    return nullptr;
}

// linear_swiglu's GGML form: a gate/up parent ([gate_up_rows, k], gate rows then up rows) run as one
// Linear into a plane, then SwiGLU over its two halves. Muse Glimmer 1.5's MLP.
struct GgmlSwigluShape {
    QType format;
    std::int32_t gate_up_rows;
    std::int32_t k;
};
inline constexpr GgmlSwigluShape kGgmlSwigluShapes[] = {{QType::GGML_Q4_K, 39936, 6656}};

[[nodiscard]] constexpr bool ggml_swiglu_registered(QType format, std::int32_t gate_up_rows, std::int32_t k) {
    for (const auto& shape : kGgmlSwigluShapes) {
        if (shape.format == format && shape.gate_up_rows == gate_up_rows && shape.k == k) { return true; }
    }
    return false;
}

[[nodiscard]] constexpr bool ggml_fused_parents_are_linears() {
    for (const auto& shape : kGgmlAttentionInputShapes) {
        if (!ggml_linear_registered(shape.format, 2 * (shape.query_rows + shape.kv_rows), shape.hidden, false)) {
            return false;
        }
    }
    for (const auto& shape : kGgmlSwigluShapes) {
        if (shape.gate_up_rows % 2 != 0 || !ggml_linear_registered(shape.format, shape.gate_up_rows, shape.k, false)) {
            return false;
        }
    }
    return true;
}
static_assert(ggml_fused_parents_are_linears(),
              "every GGML attention-input and SwiGLU parent runs as a registered Linear");

// projection_fp32's GGML head form (the vocabulary head [V, hidden], FP32 logits): the output head
// formats of the packs, each through the decode route's instances at the models' hidden sizes
// (Qwen3.8-Flash-Next 2560, Qwen4-35B-A3B 2048, Qwen4-27B 5120).
inline constexpr std::int32_t kGgmlHeadKs[] = {2048, 2560, 5120, 6656};
inline constexpr QType kGgmlHeadFormats[] = {QType::GGML_IQ4_XS, QType::GGML_Q6_K, QType::GGML_Q5_K,
                                             QType::GGML_Q8_0, QType::GGML_Q4_K};

[[nodiscard]] constexpr bool ggml_head_registered(QType format) {
    for (const QType f : kGgmlHeadFormats) {
        if (f == format) { return true; }
    }
    return false;
}

[[nodiscard]] constexpr bool ggml_head_k_registered(std::int32_t k) {
    for (const std::int32_t h : kGgmlHeadKs) {
        if (h == k) { return true; }
    }
    return false;
}

// ops::embedding's GGML table formats (src/ops/wrapper/embedding.cpp, its GGML cases): the packs'
// token embeddings.
inline constexpr QType kGgmlEmbeddingFormats[] = {QType::GGML_IQ4_XS, QType::GGML_IQ3_S, QType::GGML_Q6_K,
                                                   QType::GGML_Q8_0};

[[nodiscard]] constexpr bool ggml_embedding_registered(QType format) {
    for (const QType f : kGgmlEmbeddingFormats) {
        if (f == format) { return true; }
    }
    return false;
}

[[nodiscard]] constexpr bool ggml_linear_format(QType format) {
    for (const auto& shape : kGgmlLinearShapes) {
        if (shape.format == format) { return true; }
    }
    return false;
}

} // namespace ninfer::ops::detail
