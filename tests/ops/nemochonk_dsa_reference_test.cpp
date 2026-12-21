// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Checks NemoChonk's DSA oracles (nemochonk_dsa_ref.h) against the CPU reference's golden vectors
// (tests/fixtures/nemochonk/dsa_golden.json, written by tools/nemochonk/emit_dsa_golden.py), and the kernels' FP8
// codec (src/ops/nemochonk_dsa/nemochonk_dsa_codec.h, compiled here as plain C++) against the oracle, exhaustively
// over every BF16 input. Host-only (ninfer_nemochonk_dsa_reference_test). It also builds alone:
//   g++ -std=c++20 -I src -I third_party tests/ops/nemochonk_dsa_reference_test.cpp -o t && ./t <golden.json>

#include "nemochonk_dsa_ref.h"
#include "ops/nemochonk_dsa/nemochonk_dsa_codec.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace ref   = ninfer::test::nemochonk_dsa_ref;
namespace codec = ninfer::ops::nemochonk_dsa_codec;
using json      = nlohmann::json;

namespace {

int failures = 0;

void fail(const std::string& what) {
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
}

void ok(const std::string& what) { std::printf("ok   %s\n", what.c_str()); }

std::vector<std::uint32_t> hex_words(const std::string& s, std::size_t digits) {
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i + digits <= s.size(); i += digits) {
        out.push_back(static_cast<std::uint32_t>(std::stoul(s.substr(i, digits), nullptr, 16)));
    }
    return out;
}

float f32_of(std::uint32_t bits) { return codec::bits_to_float(bits); }
float bf16_of(std::uint32_t bits) { return codec::bits_to_float(bits << 16); }

ref::Vec f32_vec(const json& j) {
    ref::Vec out;
    for (std::uint32_t w : hex_words(j.get<std::string>(), 8)) { out.push_back(f32_of(w)); }
    return out;
}

ref::Vec bf16_vec(const json& j) {
    ref::Vec out;
    for (std::uint32_t w : hex_words(j.get<std::string>(), 4)) { out.push_back(bf16_of(w)); }
    return out;
}

bool same_f32(double a, float b) {
    const float fa = static_cast<float>(a);
    return codec::float_to_bits(fa) == codec::float_to_bits(b);
}

void check_scale(const json& s) {
    const ref::Vec amax = f32_vec(s["amax"]), scale = f32_vec(s["scale"]);
    for (std::size_t i = 0; i < amax.size(); ++i) {
        const double want = scale[i];
        if (std::ldexp(1.0, ref::pow2_exponent(amax[i])) != want) {
            fail("pow2_scale_ceil oracle at amax " + std::to_string(amax[i]));
            return;
        }
        if (!same_f32(codec::exponent_scale(codec::block_exponent(static_cast<float>(amax[i]))),
                      static_cast<float>(want))) {
            fail("pow2_scale_ceil codec at amax " + std::to_string(amax[i]));
            return;
        }
    }
    ok("pow2_scale_ceil (" + std::to_string(amax.size()) + " amax values, oracle and codec)");
}

void check_e4m3(const json& e) {
    const ref::Vec x = f32_vec(e["x"]), y = f32_vec(e["y"]);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!same_f32(ref::e4m3_value(ref::e4m3_encode(x[i])), static_cast<float>(y[i]))) {
            std::printf("  x %.9g: oracle %.9g, reference %.9g\n", x[i], ref::e4m3_value(ref::e4m3_encode(x[i])), y[i]);
            fail("to_e4m3 oracle");
            return;
        }
        if (!same_f32(codec::decode_e4m3(codec::encode_e4m3(static_cast<float>(x[i]), 0)), static_cast<float>(y[i]))) {
            fail("to_e4m3 codec at x " + std::to_string(x[i]));
            return;
        }
    }
    ok("to_e4m3 (" + std::to_string(x.size()) + " values incl. ties to even, saturation, signed zero)");
}

void check_blocks(const json& b) {
    const ref::Vec x = bf16_vec(b["x"]);
    const std::size_t block = b["block"].get<std::size_t>();
    for (const auto& [key, floor] : {std::pair<const char*, double>{"y_floor0", 0.0},
                                     std::pair<const char*, double>{"y_floor1e-10", ref::kIndexerAmaxFloor}}) {
        const ref::Vec want = f32_vec(b[key]);
        const ref::Vec got  = ref::fake_quant(x, block, floor);
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!same_f32(got[i], static_cast<float>(want[i]))) {
                std::printf("  [%zu] x %.9g: oracle %.9g, reference %.9g\n", i, x[i], got[i], want[i]);
                fail(std::string("block_fake_quant oracle ") + key);
                return;
            }
        }
        // The codec the kernels run: amax in FP32, floor, exponent, code, dequantize as code * scale in FP32.
        for (std::size_t blk = 0; blk < x.size() / block; ++blk) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < block; ++i) { amax = std::max(amax, std::abs(static_cast<float>(x[blk * block + i]))); }
            amax        = std::max(amax, static_cast<float>(floor));
            const int e = codec::block_exponent(amax);
            for (std::size_t i = 0; i < block; ++i) {
                const std::size_t at = blk * block + i;
                const float v = codec::decode_e4m3(codec::encode_e4m3(static_cast<float>(x[at]), e)) * codec::exponent_scale(e);
                if (!same_f32(v, static_cast<float>(want[at]))) {
                    fail(std::string("block_fake_quant codec ") + key + " at " + std::to_string(at));
                    return;
                }
            }
        }
    }
    ok("block_fake_quant (" + std::to_string(x.size() / block) + " blocks of " + std::to_string(block) +
       ", floors 0 and 1e-10, oracle and codec)");
}

// The codec against the oracle over every finite BF16 value at a spread of block exponents, every code's value,
// the exponent over every positive BF16 and random FP32 amax, and the score key's order.
void check_codec_exhaustive() {
    const int exponents[] = {-127, -126, -120, -60, -20, -9, -3, 0, 1, 5, 60, 120, 127};
    for (std::uint32_t bits = 0; bits < 0x10000; ++bits) {
        const float x = bf16_of(bits);
        if (!std::isfinite(x)) { continue; }
        for (int e : exponents) {
            const std::uint8_t want = ref::e4m3_encode(std::ldexp(static_cast<double>(x), -e));
            const std::uint8_t got  = codec::encode_e4m3(x, e);
            if (want != got) {
                std::printf("  bf16 %04x (%.9g) e %d: codec %02x, oracle %02x\n", bits, x, e, got, want);
                fail("codec encode_e4m3 vs oracle");
                return;
            }
        }
        if (x > 0.0f && codec::block_exponent(x) != ref::pow2_exponent(x)) {
            fail("codec block_exponent vs oracle at bf16 " + std::to_string(bits));
            return;
        }
    }
    std::mt19937 rng(7);
    for (int i = 0; i < 200000; ++i) {
        const float a = f32_of(rng() & 0x7f7fffffu); // positive finite FP32
        if (codec::block_exponent(a) != ref::pow2_exponent(a)) {
            fail("codec block_exponent vs oracle at fp32 " + std::to_string(a));
            return;
        }
    }
    for (int c = 0; c < 256; ++c) {
        if ((c & 0x7f) == 0x7f) { continue; }
        if (!same_f32(ref::e4m3_value(static_cast<std::uint8_t>(c)), codec::decode_e4m3(static_cast<std::uint8_t>(c)))) {
            fail("codec decode_e4m3 at code " + std::to_string(c));
            return;
        }
    }
    for (int c = 0; c <= 0x7e; ++c) { // every finite value is its own code
        const double v = ref::e4m3_value(static_cast<std::uint8_t>(c));
        if (codec::encode_e4m3(static_cast<float>(v), 0) != c || codec::encode_e4m3(static_cast<float>(-v), 0) != (c | 0x80)) {
            fail("codec round trip at code " + std::to_string(c));
            return;
        }
    }
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (int i = 0; i < 200000; ++i) {
        float a = dist(rng), b = dist(rng);
        if (i % 7 == 0) { a = std::ldexp(a, -140); }
        if (i % 11 == 0) { b = a; }
        const bool want_less = a < b, want_eq = a == b;
        const std::uint32_t ka = codec::order_key(a), kb = codec::order_key(b);
        if ((ka < kb) != want_less || (ka == kb) != want_eq) {
            fail("codec order_key");
            return;
        }
    }
    if (codec::order_key(0.0f) != codec::order_key(-0.0f)) { fail("codec order_key: -0 != +0"); return; }
    ok("codec vs oracle: every finite BF16 x 13 block exponents, every code, 200k FP32 amax, score key order");
}

void check_tie_rule() {
    const ref::Vec scores = {1.0, 3.0, 2.0, 3.0, 2.0, 2.0, 0.5, 3.0};
    const std::vector<std::int32_t> got  = ref::select_top_k(scores, 8, 5);
    const std::vector<std::int32_t> want = {1, 2, 3, 4, 7}; // the three 3.0s, then the first two of the 2.0s
    const std::vector<std::int32_t> all  = ref::select_top_k(scores, 4, 5);
    if (got != want || all != std::vector<std::int32_t>{0, 1, 2, 3}) {
        fail("select_top_k tie rule");
        return;
    }
    ok("select_top_k: equal scores keep the lower positions; n <= top_k keeps every key");
}

void check_dsa(const json& c, int index) {
    ref::Dims d;
    d.n_heads     = c["dims"]["n_heads"].get<int>();
    d.head_dim    = c["dims"]["head_dim"].get<int>();
    d.index_heads = c["dims"]["index_heads"].get<int>();
    d.index_dim   = c["dims"]["index_dim"].get<int>();
    d.top_k       = c["dims"]["top_k"].get<int>();
    const bool kv_fp8 = c["kv_fp8"].get<bool>(), indexer_fp8 = c["indexer_fp8"].get<bool>();
    const std::string label = "dsa case " + std::to_string(index) + (kv_fp8 ? " (FP8 KV" : " (BF16 KV") +
                              (indexer_fp8 ? ", FP8 indexer)" : ", BF16 indexer)");

    // The indexer key LayerNorm, against the reference's FP32 output.
    {
        const auto& l = c["layer_norm"];
        const ref::Vec y = ref::layer_norm(bf16_vec(l["x"]), bf16_vec(l["weight"]), bf16_vec(l["bias"]),
                                           static_cast<std::size_t>(d.index_dim), l["eps"].get<double>());
        const ref::Vec want = f32_vec(l["y"]);
        double worst = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) { worst = std::max(worst, std::abs(y[i] - want[i]) / std::max(1.0, std::abs(want[i]))); }
        if (worst > 4e-6) {
            fail(label + " layer_norm: relative error " + std::to_string(worst));
        } else {
            std::printf("ok   %s layer_norm (worst relative error %.2g vs the FP32 reference)\n", label.c_str(), worst);
        }
    }

    const ref::Vec q = bf16_vec(c["q"]), k = bf16_vec(c["k"]), v = bf16_vec(c["v"]), qi = bf16_vec(c["qi"]),
                   wi = bf16_vec(c["wi"]), ik = bf16_vec(c["index_k"]), want = f32_vec(c["out"]);
    ref::State st;
    std::vector<std::vector<std::int32_t>> selected;
    ref::Vec out;
    std::size_t at = 0;
    const std::size_t wq = static_cast<std::size_t>(d.n_heads) * d.head_dim, wk = static_cast<std::size_t>(d.head_dim),
                      wqi = static_cast<std::size_t>(d.index_heads) * d.index_dim,
                      wwi = static_cast<std::size_t>(d.index_heads), wik = static_cast<std::size_t>(d.index_dim);
    auto part = [](const ref::Vec& all, std::size_t from, std::size_t n, std::size_t width) {
        return ref::Vec(all.begin() + static_cast<std::ptrdiff_t>(from * width),
                        all.begin() + static_cast<std::ptrdiff_t>((from + n) * width));
    };
    for (const auto& chunk : c["chunks"]) {
        const std::size_t T = chunk.get<std::size_t>();
        const ref::Vec o = ref::forward(st, part(q, at, T, wq), part(k, at, T, wk), part(v, at, T, wk),
                                        part(qi, at, T, wqi), part(wi, at, T, wwi), part(ik, at, T, wik),
                                        static_cast<int>(T), kv_fp8, indexer_fp8, d, &selected);
        out.insert(out.end(), o.begin(), o.end());
        at += T;
    }
    const auto& want_sel = c["selected"];
    for (std::size_t t = 0; t < selected.size(); ++t) {
        if (selected[t] != want_sel[t].get<std::vector<std::int32_t>>()) {
            fail(label + " selection of query " + std::to_string(t));
            return;
        }
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        worst = std::max(worst, std::abs(out[i] - want[i]) / std::max(1.0, std::abs(want[i])));
    }
    // The reference runs in FP32 (dot products of 128, softmax over <= 5 keys): a few FP32 ulps.
    if (out.size() != want.size() || worst > 1e-5) {
        fail(label + " output: relative error " + std::to_string(worst));
        return;
    }
    std::printf("ok   %s: %zu queries' selections exact, output worst relative error %.2g vs the FP32 reference\n",
                label.c_str(), selected.size(), worst);
}

} // namespace

int main(int argc, char** argv) {
#ifdef NINFER_SOURCE_DIR
    const std::filesystem::path fallback =
        std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" / "nemochonk" / "dsa_golden.json";
#else
    const std::filesystem::path fallback;
#endif
    if (argc > 2 || (argc == 1 && fallback.empty())) {
        std::fprintf(stderr, "usage: %s dsa_golden.json\n", argv[0]);
        return 2;
    }
    std::ifstream in(argc == 2 ? std::filesystem::path(argv[1]) : fallback);
    if (!in) {
        std::fprintf(stderr, "cannot open the golden vectors\n");
        return 2;
    }
    const json g = json::parse(in);
    check_scale(g["fp8"]["scale"]);
    check_e4m3(g["fp8"]["e4m3"]);
    check_blocks(g["fp8"]["blocks"]);
    check_codec_exhaustive();
    check_tie_rule();
    int index = 0;
    for (const auto& c : g["dsa"]) { check_dsa(c, index++); }
    std::printf("%s nemochonk_dsa_reference\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
