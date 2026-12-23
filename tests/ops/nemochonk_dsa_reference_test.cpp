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
#include <iterator>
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

// The batched oracle (forward_columns: per-column slot and position) against the single-sequence oracle (forward):
// three sequences in two lane slots (the third reuses a slot from position 0, overwriting it), split into calls that
// mix prefill rows and decode columns of different slots. Both are FP64 through the same functions, so selections
// and outputs must agree exactly.
void check_batched_equivalence() {
    ref::Dims d;
    d.top_k = 8;
    const bool kv_fp8 = true, indexer_fp8 = true;
    const int lens[3] = {30, 21, 17};
    const int slot_of[3] = {0, 1, 1}; // sequence 2 reuses slot 1 after sequence 1
    std::mt19937 rng(23);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    auto bf16_round = [](double x) { return bf16_of(static_cast<std::uint32_t>(codec::float_to_bits(static_cast<float>(x)) >> 16)); };
    const std::size_t wq = static_cast<std::size_t>(d.n_heads) * d.head_dim, wk = static_cast<std::size_t>(d.head_dim),
                      wqi = static_cast<std::size_t>(d.index_heads) * d.index_dim,
                      wwi = static_cast<std::size_t>(d.index_heads), wik = static_cast<std::size_t>(d.index_dim);
    struct Seq { ref::Vec q, k, v, qi, wi, ik; };
    Seq seq[3];
    for (int i = 0; i < 3; ++i) {
        auto fill = [&](ref::Vec& x, std::size_t n) {
            x.resize(n);
            for (double& e : x) { e = bf16_round(dist(rng)); }
        };
        const auto n = static_cast<std::size_t>(lens[i]);
        fill(seq[i].q, n * wq);
        fill(seq[i].k, n * wk);
        fill(seq[i].v, n * wk);
        fill(seq[i].qi, n * wqi);
        fill(seq[i].wi, n * wwi);
        fill(seq[i].ik, n * wik);
    }
    // The single-sequence oracle, each sequence in one call.
    ref::Vec want_out[3];
    std::vector<std::vector<std::int32_t>> want_sel[3];
    for (int i = 0; i < 3; ++i) {
        ref::State st;
        want_out[i] = ref::forward(st, seq[i].q, seq[i].k, seq[i].v, seq[i].qi, seq[i].wi, seq[i].ik, lens[i], kv_fp8,
                                   indexer_fp8, d, &want_sel[i]);
    }
    // Calls: (sequence, first position, tokens) rows.
    struct Row { int s, start, n; };
    const std::vector<std::vector<Row>> calls = {
        {{0, 0, 12}, {1, 0, 5}},          // two prefill rows
        {{0, 12, 1}, {1, 5, 1}},          // decode of both lanes
        {{1, 6, 15}, {0, 13, 1}},         // a prefill row and a decode column
        {{0, 14, 16}},                    // sequence 0 to the end
        {{2, 0, 9}},                      // sequence 2 takes slot 1 from position 0
        {{2, 9, 1}},
        {{2, 10, 7}},
    };
    ref::SlotCache cache = ref::make_slot_cache(2, 32, d);
    bool good = true;
    for (const auto& call : calls) {
        ref::Vec q, k, v, qi, wi, ik;
        std::vector<std::int32_t> col_slot, col_pos;
        auto take = [](ref::Vec& dst, const ref::Vec& src, int from, int n, std::size_t w) {
            dst.insert(dst.end(), src.begin() + static_cast<std::ptrdiff_t>(from * w), src.begin() + static_cast<std::ptrdiff_t>((from + n) * w));
        };
        for (const Row& r : call) {
            take(q, seq[r.s].q, r.start, r.n, wq);
            take(k, seq[r.s].k, r.start, r.n, wk);
            take(v, seq[r.s].v, r.start, r.n, wk);
            take(qi, seq[r.s].qi, r.start, r.n, wqi);
            take(wi, seq[r.s].wi, r.start, r.n, wwi);
            take(ik, seq[r.s].ik, r.start, r.n, wik);
            for (int t = 0; t < r.n; ++t) {
                col_slot.push_back(slot_of[r.s]);
                col_pos.push_back(r.start + t);
            }
        }
        std::vector<std::vector<std::int32_t>> sel;
        const ref::Vec out = ref::forward_columns(cache, q, k, v, qi, wi, ik, col_slot, col_pos, kv_fp8, indexer_fp8, d, &sel);
        std::size_t col = 0;
        for (const Row& r : call) {
            for (int t = 0; t < r.n; ++t, ++col) {
                const auto p = static_cast<std::size_t>(r.start + t);
                good &= sel[col] == want_sel[r.s][p];
                good &= std::equal(out.begin() + static_cast<std::ptrdiff_t>(col * wq), out.begin() + static_cast<std::ptrdiff_t>((col + 1) * wq),
                                   want_out[r.s].begin() + static_cast<std::ptrdiff_t>(p * wq));
            }
        }
    }
    // A column outside the cache is skipped: nothing stored, nothing selected.
    {
        std::vector<std::vector<std::int32_t>> sel;
        const ref::Vec z(wq, 0.0);
        const ref::Vec before = cache.k[0];
        const ref::Vec out = ref::forward_columns(cache, z, ref::Vec(wk, 1.0), ref::Vec(wk, 1.0), ref::Vec(wqi, 1.0),
                                                  ref::Vec(wwi, 1.0), ref::Vec(wik, 1.0), {0}, {32}, kv_fp8, indexer_fp8, d, &sel);
        good &= sel.size() == 1 && sel[0].empty() && cache.k[0] == before &&
                std::all_of(out.begin(), out.end(), [](double x) { return x == 0.0; });
    }
    if (!good) {
        fail("batched oracle (forward_columns) differs from the single-sequence oracle");
        return;
    }
    ok("batched oracle: 3 sequences in 2 slots, mixed prefill/decode calls, slot reuse = single-sequence oracle exactly");
}

// The kernels' fast E4M3 read (e4m3x4_scaled / e4m3x4_half_scaled in nemochonk_dsa.cu): the code's low 7 bits at
// FP16 bits 7..13 and its sign at bit 15 are an FP16 equal to the code's value times 2^-8. Every code but NaN.
double fp16_value(std::uint16_t h) {
    const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
    const double mag = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
    return (h & 0x8000) ? -mag : mag;
}

void check_fast_e4m3_read() {
    for (int c = 0; c < 256; ++c) {
        if ((c & 0x7f) == 0x7f) { continue; }
        // The kernel builds the word with __byte_perm(w, 0, 0x1404) (code at bits 8..15), then
        // (x & 0x8000) | ((x & 0x7f00) >> 1).
        const std::uint32_t x = static_cast<std::uint32_t>(c) << 8;
        const auto h          = static_cast<std::uint16_t>((x & 0x8000u) | ((x & 0x7f00u) >> 1));
        if (fp16_value(h) != std::ldexp(ref::e4m3_value(static_cast<std::uint8_t>(c)), -8) ||
            std::signbit(fp16_value(h)) != ((c & 0x80) != 0)) {
            fail("fast E4M3 read at code " + std::to_string(c));
            return;
        }
    }
    ok("fast E4M3 read: every code's FP16 image is its value * 2^-8 exactly (sign included)");
}

// FP32 round toward zero of an exactly representable double sum (the tensor-core model below).
float round_to_zero(double x) {
    float f = static_cast<float>(x);
    if (std::abs(static_cast<double>(f)) > std::abs(x)) { f = std::nextafter(f, 0.0f); }
    return f;
}

// The pessimistic adder: every term truncated (toward zero) to the FP32 grid of the largest one (24 significant
// bits at its exponent, no guard bits), then summed exactly.
double aligned_sum(const double* terms, int n) {
    double big = 0.0;
    for (int i = 0; i < n; ++i) { big = std::max(big, std::abs(terms[i])); }
    if (big == 0.0) { return 0.0; }
    int e = 0;
    (void)std::frexp(big, &e);
    const double ulp = std::ldexp(1.0, e - 24);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { sum += std::trunc(terms[i] / ulp) * ulp; }
    return sum;
}

// The indexer scores in the two FP32 evaluation orders the kernels use, against the FP64 oracle, at the model's
// shapes over FP8-coded random data: the SIMT order (fmaf over the 128 dims of each head, query values times key
// codes, then the scales) and a pessimistic model of the tensor-core order (per head, groups of 8 exact products of
// the codes and the FP32 accumulator aligned to the largest of them with truncation, summed, and truncated toward
// zero to FP32 after each group: coarser than published analyses of Ampere's FP32-accumulating HMMA find; then the
// power-of-two scales). Both must stay inside the GPU test's
// score bound, 132 * 2^-24 * (sum of |terms|); the selections they lead to are compared to the FP64 top-k.
void check_score_orders() {
    ref::Dims d;
    const int n = 6000, top_k = 2048;
    std::mt19937 rng(31);
    std::normal_distribution<double> normal(0.0, 1.0);
    auto bf16_round = [](double x) { return bf16_of(static_cast<std::uint32_t>(codec::float_to_bits(static_cast<float>(x)) >> 16)); };
    ref::Vec qi(static_cast<std::size_t>(d.index_heads) * d.index_dim), wi(static_cast<std::size_t>(d.index_heads)),
        keys(static_cast<std::size_t>(n) * d.index_dim);
    for (double& x : qi) { x = bf16_round(normal(rng)); }
    for (double& x : wi) { x = bf16_round(normal(rng)); }
    for (int s = 0; s < n; ++s) {
        const double row_scale = std::exp(normal(rng)); // keys of varied magnitude
        for (int i = 0; i < d.index_dim; ++i) { keys[static_cast<std::size_t>(s) * d.index_dim + i] = bf16_round(row_scale * normal(rng)); }
    }
    const ref::Coded qc = ref::code_blocks(qi, static_cast<std::size_t>(d.index_dim), ref::kIndexerAmaxFloor);
    const ref::Coded kc = ref::code_blocks(keys, static_cast<std::size_t>(d.index_dim), ref::kIndexerAmaxFloor);
    const ref::Vec qd = ref::dequantize(qc, static_cast<std::size_t>(d.index_dim));
    const ref::Vec kd = ref::dequantize(kc, static_cast<std::size_t>(d.index_dim));
    const ref::Vec want = ref::index_scores(qd.data(), wi.data(), kd, n, d);
    const ref::Vec mags = ref::index_score_magnitudes(qd.data(), wi.data(), kd, n, d);
    const float inv_sqrt = 22.627416997969522f;
    ref::Vec simt(static_cast<std::size_t>(n)), tc(static_cast<std::size_t>(n));
    double worst_simt = 0.0, worst_tc = 0.0;
    for (int s = 0; s < n; ++s) {
        const auto ss = static_cast<std::size_t>(s);
        const float key_scale = static_cast<float>(std::ldexp(1.0, kc.exponents[ss]));
        float score_simt = 0.0f, score_tc = 0.0f;
        for (int h = 0; h < d.index_heads; ++h) {
            const float w = static_cast<float>(wi[static_cast<std::size_t>(h)]) / inv_sqrt;
            const float q_scale = static_cast<float>(std::ldexp(1.0, qc.exponents[static_cast<std::size_t>(h)]));
            float acc_simt = 0.0f, acc_tc = 0.0f;
            for (int g = 0; g < d.index_dim; g += 8) {
                double terms[9]; // 8 exact products of two E4M3 values, and the accumulator
                for (int i = g; i < g + 8; ++i) {
                    const double qv = ref::e4m3_value(qc.codes[static_cast<std::size_t>(h) * d.index_dim + i]);
                    const double kv = std::ldexp(ref::e4m3_value(kc.codes[ss * d.index_dim + i]), -8);
                    acc_simt = std::fma(static_cast<float>(kv), static_cast<float>(qv) * q_scale, acc_simt);
                    terms[i - g] = qv * kv;
                }
                terms[8] = acc_tc;
                acc_tc   = round_to_zero(aligned_sum(terms, 9));
            }
            const float dot_simt = acc_simt * (key_scale * 256.0f);
            const float dot_tc   = acc_tc * q_scale * (key_scale * 256.0f);
            score_simt = std::fma(w, std::max(dot_simt, 0.0f), score_simt);
            score_tc   = std::fma(w, std::max(dot_tc, 0.0f), score_tc);
        }
        simt[ss] = score_simt;
        tc[ss]   = score_tc;
        const double unit = std::ldexp(1.0, -24) * mags[ss] + 1e-300;
        worst_simt = std::max(worst_simt, std::abs(score_simt - want[ss]) / unit);
        worst_tc   = std::max(worst_tc, std::abs(score_tc - want[ss]) / unit);
    }
    const std::vector<std::int32_t> sel_want = ref::select_top_k(want, n, top_k);
    const std::vector<std::int32_t> sel_simt = ref::select_top_k(simt, n, top_k);
    const std::vector<std::int32_t> sel_tc   = ref::select_top_k(tc, n, top_k);
    auto differ = [&](const std::vector<std::int32_t>& a) {
        std::vector<std::int32_t> common;
        std::set_intersection(a.begin(), a.end(), sel_want.begin(), sel_want.end(), std::back_inserter(common));
        return static_cast<int>(a.size() - common.size());
    };
    if (worst_simt > 132.0 || worst_tc > 132.0) {
        fail("FP32 score orders: worst error " + std::to_string(worst_simt) + " (SIMT), " + std::to_string(worst_tc) +
             " (tensor-core model) units of 2^-24 * magnitude, bound 132");
        return;
    }
    std::printf("ok   FP32 score orders vs FP64 (6000 FP8 keys): worst %.2f (SIMT) and %.2f (tensor-core model) of 2^-24 x "
                "magnitude (bound 132); top-%d differs from FP64 in %d / %d positions\n",
                worst_simt, worst_tc, top_k, differ(sel_simt), differ(sel_tc));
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
    check_batched_equivalence();
    check_fast_e4m3_read();
    check_score_orders();
    int index = 0;
    for (const auto& c : g["dsa"]) { check_dsa(c, index++); }
    std::printf("%s nemochonk_dsa_reference\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
