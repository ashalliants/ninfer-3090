// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// FP64 oracles for NemoChonk's latent MoE Ops (include/ninfer/ops/nemochonk_moe.h). Host-only, no CUDA and no
// NInfer library. The Python reference (tools/nemochonk/reference.py: `MoE`, `clamped_relu2`, `block_fake_quant`,
// `mxfp8_fake_quant`, `dequant_mxfp4`) is the second implementation; tests/fixtures/nemochonk/moe_golden.json
// (tools/nemochonk/emit_moe_golden.py) ties the two together (tests/ops/nemochonk_moe_reference_test.cpp).
//
// Coding is exact: E4M3 round-to-nearest-even with saturation, power-of-two UE8M0 scales, E2M1 x E8M0 weights.
// Everything else is FP64. Matrices are row-major [rows, k]; activations are [L, T] with L contiguous per token.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ninfer::test::nemochonk_moe_ref {

using Vec = std::vector<double>;

inline constexpr double kE4m3Max = 448.0;

// The reference's pow2_scale_ceil: the smallest power of two s with amax / s <= 448 (exactly: frexp of the
// FP64 quotient, an exact power of two keeps its exponent), exponent clamped to [-127, 127]; amax <= 0 gives
// 2^-127.
inline double pow2_scale_ceil(double amax) {
    int e = -127;
    if (amax > 0) {
        const double m = std::frexp(amax / kE4m3Max, &e); // amax/448 = m * 2^e, m in [0.5, 1)
        if (m == 0.5) --e;
        e = std::clamp(e, -127, 127);
    }
    return std::ldexp(1.0, e);
}

// float8_e4m3fn round-to-nearest-even, saturating at +-448 (no NaN for finite input). The reference rounds to
// FP32 first (`x.float()`), so this does too: an FP64 value just off an E4M3 tie keeps FP32's view of it.
inline double to_e4m3(double x) {
    const double v = static_cast<double>(static_cast<float>(x));
    if (std::isnan(v)) return v;
    const double a = std::min(std::fabs(v), kE4m3Max);
    // Normals from 2^-6 have 3 mantissa bits (spacing 2^(e-3)); subnormals are multiples of 2^-9.
    int e = 0;
    std::frexp(a, &e); // a = m * 2^e, m in [0.5, 1): leading bit is 2^(e-1)
    const double ulp = a >= std::ldexp(1.0, -6) ? std::ldexp(1.0, e - 1 - 3) : std::ldexp(1.0, -9);
    const double q = std::nearbyint(a / ulp) * ulp; // default rounding mode: to nearest, ties to even
    return std::copysign(std::min(q, kE4m3Max), v);
}

// The reference's block_fake_quant on `n` values with one scale per `block` consecutive values:
// y = e4m3(x / s) * s, s = pow2_scale_ceil(max(amax, amax_floor)).
inline Vec block_fake_quant(const Vec& x, std::size_t block, double amax_floor = 0.0) {
    if (block == 0 || x.size() % block) throw std::invalid_argument("block_fake_quant: size not a multiple of block");
    Vec y(x.size());
    for (std::size_t b = 0; b < x.size(); b += block) {
        double amax = 0;
        for (std::size_t i = 0; i < block; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const double s = pow2_scale_ceil(std::max(amax, amax_floor));
        for (std::size_t i = 0; i < block; ++i) y[b + i] = to_e4m3(x[b + i] / s) * s;
    }
    return y;
}

// MXFP8 (OCP MX block 32, UE8M0 scale rounded up).
inline Vec mxfp8_fake_quant(const Vec& x) { return block_fake_quant(x, 32); }

// relu(c * tanh(x / c))^2.
inline double clamped_relu2(double x, double clamp) {
    const double r = std::max(0.0, clamp * std::tanh(x / clamp));
    return r * r;
}

// E2M1 by code (sign in bit 3; magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6) and E8M0 2^(s - 127) for s <= 252.
inline double e2m1(std::uint8_t code) {
    static constexpr double kMagnitude[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (code & 0x8) ? -kMagnitude[code & 7] : kMagnitude[code & 7];
}
inline double e8m0(std::uint8_t s) {
    if (s > 252) throw std::invalid_argument("E8M0 scale word above 252");
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

// MXFP4 [rows, k] from codes [rows, k/2] (element 2j in the low nibble of byte j) and scales [rows, k/32].
inline Vec dequant_mxfp4(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t k) {
    if (k % 32) throw std::invalid_argument("dequant_mxfp4: k % 32 != 0");
    Vec w(rows * k);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t j = 0; j < k / 2; ++j) {
            const std::uint8_t b = codes[r * (k / 2) + j];
            const double s = e8m0(scales[r * (k / 32) + (2 * j) / 32]);
            w[r * k + 2 * j] = e2m1(b & 0xF) * s;
            w[r * k + 2 * j + 1] = e2m1(b >> 4) * s;
        }
    return w;
}

// Router: s = sigmoid(logits); ids = the top_k of s + bias in descending order, an exact tie going to the lower
// expert id; weights = s[ids] / sum s[ids] * routed_scale (the sum in selection order). logits is [E, T]
// (E contiguous per token); ids and weights are [top_k, T].
struct Route {
    std::vector<std::int32_t> ids;
    Vec weights;
};
inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline Route moe_route(const Vec& logits, const Vec& bias, int experts, int tokens, int top_k, double routed_scale) {
    if (static_cast<int>(logits.size()) != experts * tokens || static_cast<int>(bias.size()) != experts ||
        top_k < 1 || top_k > experts)
        throw std::invalid_argument("moe_route: bad shapes");
    Route r{std::vector<std::int32_t>(static_cast<std::size_t>(top_k) * tokens), Vec(static_cast<std::size_t>(top_k) * tokens)};
    std::vector<int> order(experts);
    Vec s(experts), key(experts);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < experts; ++e) {
            s[e] = sigmoid(logits[static_cast<std::size_t>(t) * experts + e]);
            key[e] = s[e] + bias[e];
        }
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] > key[b]; });
        double sum = 0;
        for (int j = 0; j < top_k; ++j) sum += s[order[j]];
        for (int j = 0; j < top_k; ++j) {
            r.ids[static_cast<std::size_t>(t) * top_k + j] = order[j];
            r.weights[static_cast<std::size_t>(t) * top_k + j] = s[order[j]] / sum * routed_scale;
        }
    }
    return r;
}

// Round to BF16, nearest even (through FP32), for the GPU op's BF16 h when act_mxfp8 is off.
inline double round_bf16(double x) {
    const float f = static_cast<float>(x);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return x;
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    float r = 0;
    std::memcpy(&r, &bits, sizeof(r));
    return r;
}

// One expert: W2 q(relu2_clamp(W1 q(z))), q = MXFP8 per 32 when act_mxfp8 else identity. `row1(n)` / `row2(m)`
// return row n of W1 [I, L] / row m of W2 [L, I]. h_bf16 rounds h to BF16 (the GPU op's identity path; the
// Python reference keeps it exact).
template <class Row1, class Row2>
inline Vec expert_forward_rows(Row1&& row1, Row2&& row2, std::size_t latent, std::size_t inter, const Vec& z,
                               double clamp, bool act_mxfp8, bool h_bf16 = false) {
    const Vec zq = act_mxfp8 ? mxfp8_fake_quant(z) : z;
    Vec h(inter);
    for (std::size_t n = 0; n < inter; ++n) {
        const Vec w = row1(n);
        double acc = 0;
        for (std::size_t k = 0; k < latent; ++k) acc += w[k] * zq[k];
        h[n] = clamped_relu2(acc, clamp);
    }
    if (act_mxfp8) h = mxfp8_fake_quant(h);
    else if (h_bf16)
        for (double& v : h) v = round_bf16(v);
    Vec y(latent);
    for (std::size_t m = 0; m < latent; ++m) {
        const Vec w = row2(m);
        double acc = 0;
        for (std::size_t k = 0; k < inter; ++k) acc += w[k] * h[k];
        y[m] = acc;
    }
    return y;
}

// expert_forward_rows over decoded matrices w1 [I, L], w2 [L, I].
inline Vec expert_forward(const Vec& w1, const Vec& w2, std::size_t latent, std::size_t inter, const Vec& z,
                          double clamp, bool act_mxfp8, bool h_bf16 = false) {
    return expert_forward_rows([&](std::size_t n) { return Vec(w1.begin() + n * latent, w1.begin() + (n + 1) * latent); },
                               [&](std::size_t m) { return Vec(w2.begin() + m * inter, w2.begin() + (m + 1) * inter); },
                               latent, inter, z, clamp, act_mxfp8, h_bf16);
}

// One expert's decoded matrices.
struct ExpertWeights {
    Vec w1; // [I, L]
    Vec w2; // [L, I]
};

// out[:, t] = sum_j weights[j, t] * expert_forward(experts[ids[j, t]], z[:, t]) (the sum in j order).
// z [L, T], ids / weights [top_k, T], out [L, T].
template <class ExpertFn> // ExpertFn(int id) -> const ExpertWeights&
inline Vec mxfp4_experts(const Vec& z, const std::vector<std::int32_t>& ids, const Vec& weights, std::size_t latent,
                         std::size_t inter, int top_k, int tokens, double clamp, bool act_mxfp8, ExpertFn&& expert) {
    Vec out(latent * tokens, 0.0);
    for (int t = 0; t < tokens; ++t) {
        const Vec zt(z.begin() + static_cast<std::ptrdiff_t>(t * latent), z.begin() + static_cast<std::ptrdiff_t>((t + 1) * latent));
        for (int j = 0; j < top_k; ++j) {
            const std::size_t slot = static_cast<std::size_t>(t) * top_k + j;
            const ExpertWeights& w = expert(ids[slot]);
            const Vec y = expert_forward(w.w1, w.w2, latent, inter, zt, clamp, act_mxfp8);
            for (std::size_t m = 0; m < latent; ++m) out[t * latent + m] += weights[slot] * y[m];
        }
    }
    return out;
}

// splitmix64, the byte source the golden generator and the tests share for synthetic MXFP4 experts.
struct SplitMix64 {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// A synthetic expert's four parts, drawn in this order from one SplitMix64 stream: up codes [I, L/2], up scales
// [I, L/32], down codes [L, I/2], down scales [L, I/32]. Code bytes are next() & 0xFF (every nibble valid);
// scale bytes are scale_lo + next() % scale_span.
struct ExpertBytes {
    std::vector<std::uint8_t> up_codes, up_scales, down_codes, down_scales;
};
inline ExpertBytes synthetic_expert(SplitMix64& rng, std::size_t latent, std::size_t inter, int scale_lo = 119,
                                    int scale_span = 11) {
    ExpertBytes b;
    const auto fill = [&](std::vector<std::uint8_t>& v, std::size_t n, bool scale) {
        v.resize(n);
        for (auto& x : v) {
            const std::uint64_t r = rng.next();
            x = scale ? static_cast<std::uint8_t>(scale_lo + static_cast<int>(r % static_cast<std::uint64_t>(scale_span)))
                      : static_cast<std::uint8_t>(r & 0xFF);
        }
    };
    fill(b.up_codes, inter * latent / 2, false);
    fill(b.up_scales, inter * latent / 32, true);
    fill(b.down_codes, latent * inter / 2, false);
    fill(b.down_scales, latent * inter / 32, true);
    return b;
}
inline ExpertWeights decode_expert(const ExpertBytes& b, std::size_t latent, std::size_t inter) {
    return {dequant_mxfp4(b.up_codes.data(), b.up_scales.data(), inter, latent),
            dequant_mxfp4(b.down_codes.data(), b.down_scales.data(), latent, inter)};
}

// expert_forward straight from an expert's bytes, decoding one row at a time (real shapes without holding the
// FP64 matrices).
inline Vec expert_forward_bytes(const ExpertBytes& b, std::size_t latent, std::size_t inter, const Vec& z,
                                double clamp, bool act_mxfp8, bool h_bf16 = false) {
    return expert_forward_rows(
        [&](std::size_t n) { return dequant_mxfp4(&b.up_codes[n * latent / 2], &b.up_scales[n * latent / 32], 1, latent); },
        [&](std::size_t m) { return dequant_mxfp4(&b.down_codes[m * inter / 2], &b.down_scales[m * inter / 32], 1, inter); },
        latent, inter, z, clamp, act_mxfp8, h_bf16);
}

} // namespace ninfer::test::nemochonk_moe_ref
