// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Checks the C++ FP64 oracles of NemoChonk's latent MoE (nemochonk_moe_ref.h) against the Python reference's
// golden vectors (tests/fixtures/nemochonk/moe_golden.json, written by tools/nemochonk/emit_moe_golden.py), and
// the oracle's own exact coding rules (E4M3 ties and saturation, the UE8M0 scale, E2M1 nibble order, the router's
// tie-break) directly. Host-only (ninfer_nemochonk_moe_reference_test). It also builds alone:
//   g++ -std=c++20 -I third_party tests/ops/nemochonk_moe_reference_test.cpp -o t && ./t tests/fixtures/nemochonk/moe_golden.json

#include "nemochonk_moe_ref.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace ref = ninfer::test::nemochonk_moe_ref;
using json = nlohmann::json;

namespace {

int failures = 0;

ref::Vec vec(const json& j) {
    ref::Vec out;
    for (const auto& e : j) out.push_back(e.get<double>());
    return out;
}

// tol is relative to max(1, |want|); tol = 0 also demands the same sign of zero.
void expect(const char* what, const ref::Vec& got, const ref::Vec& want, double tol = 1e-12) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: %zu values, expected %zu\n", what, got.size(), want.size());
        ++failures;
        return;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        const bool bad = tol == 0.0 ? (got[i] != want[i] || std::signbit(got[i]) != std::signbit(want[i]))
                                    : std::abs(got[i] - want[i]) > tol * std::max(1.0, std::abs(want[i]));
        if (bad) {
            std::printf("FAIL %s[%zu]: %.17g, expected %.17g\n", what, i, got[i], want[i]);
            ++failures;
            return;
        }
    }
    std::printf("ok   %s (%zu values)\n", what, got.size());
}

void expect_true(const char* what, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += ok ? 0 : 1;
}

// The coding rules, independent of the golden file.
void self_checks() {
    expect_true("e4m3 ties to even (1.0625 -> 1, 1.1875 -> 1.25, 2^-10 -> 0, 3*2^-10 -> 2^-8)",
                ref::to_e4m3(1.0625) == 1.0 && ref::to_e4m3(1.1875) == 1.25 && ref::to_e4m3(std::ldexp(1.0, -10)) == 0.0 &&
                    ref::to_e4m3(3 * std::ldexp(1.0, -10)) == std::ldexp(1.0, -8));
    expect_true("e4m3 saturates at 448 and keeps -0", ref::to_e4m3(1e6) == 448.0 && ref::to_e4m3(-460.0) == -448.0 &&
                                                          std::signbit(ref::to_e4m3(-0.0)));
    expect_true("e4m3 top binade (440 -> 448, 432 -> 448 tie to even, 424 -> 416)",
                ref::to_e4m3(440) == 448 && ref::to_e4m3(432) == 448 && ref::to_e4m3(424) == 416);
    expect_true("pow2_scale_ceil (448 -> 1, 449 -> 2, 0 -> 2^-127, 1e-45 -> 2^-127)",
                ref::pow2_scale_ceil(448) == 1 && ref::pow2_scale_ceil(449) == 2 &&
                    ref::pow2_scale_ceil(0) == std::ldexp(1.0, -127) && ref::pow2_scale_ceil(1e-45) == std::ldexp(1.0, -127));
    // Element 0 is the low nibble: byte 0x71 = (code 1 = 0.5, code 7 = 6); scale 128 = 2.
    const std::uint8_t codes[16] = {0x71, 0xF8}, scales[1] = {128};
    const ref::Vec w = ref::dequant_mxfp4(codes, scales, 1, 32);
    expect_true("mxfp4 nibble order and scale", w[0] == 1.0 && w[1] == 12.0 && w[2] == 0.0 && std::signbit(w[2]) &&
                                                    w[3] == -12.0 && w[4] == 0.0 && !std::signbit(w[4]));
    // Router tie-break: equal keys go to the lower id.
    const ref::Route r = ref::moe_route({0.0, 1.0, 1.0, 1.0, 1.0}, {0, 0, 0, 0, 0}, 5, 1, 2, 2.0);
    expect_true("route ties: lower id first", r.ids[0] == 1 && r.ids[1] == 2 && r.weights[0] == 1.0 && r.weights[1] == 1.0);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef NINFER_SOURCE_DIR
    const std::filesystem::path fallback =
        std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" / "nemochonk" / "moe_golden.json";
#else
    const std::filesystem::path fallback;
#endif
    if (argc > 2 || (argc == 1 && fallback.empty())) {
        std::fprintf(stderr, "usage: %s moe_golden.json\n", argv[0]);
        return 2;
    }
    std::ifstream in(argc == 2 ? std::filesystem::path(argv[1]) : fallback);
    if (!in) {
        std::fprintf(stderr, "cannot open the golden vectors\n");
        return 2;
    }
    const json g = json::parse(in);

    self_checks();

    // Exact coding: tolerance 0, signed zeros included.
    expect("mxfp8 fp32 edge cases", ref::mxfp8_fake_quant(vec(g["mxfp8"]["x"])), vec(g["mxfp8"]["y"]), 0.0);
    expect("mxfp8 bf16", ref::mxfp8_fake_quant(vec(g["mxfp8_bf16"]["x"])), vec(g["mxfp8_bf16"]["y"]), 0.0);
    {
        const auto& c = g["block128"];
        expect("block_fake_quant 128 with amax floor",
               ref::block_fake_quant(vec(c["x"]), c["block"].get<std::size_t>(), c["amax_floor"].get<double>()),
               vec(c["y"]), 0.0);
    }
    {
        const auto& c = g["relu2"];
        ref::Vec y;
        for (double x : vec(c["x"])) y.push_back(ref::clamped_relu2(x, c["clamp"].get<double>()));
        expect("clamped_relu2", y, vec(c["y"]), 1e-14);
    }
    {
        const auto& c = g["route"];
        const int E = c["experts"], T = c["tokens"], K = c["top_k"];
        const ref::Route r = ref::moe_route(vec(c["logits"]), vec(c["bias"]), E, T, K, c["routed_scale"].get<double>());
        ref::Vec ids(r.ids.begin(), r.ids.end());
        expect("route ids", ids, vec(c["ids"]), 0.0);
        expect("route weights", r.weights, vec(c["weights"]), 1e-13);
        // The tie token under a bias that leaves exact ties: the oracle's rule (lower id first) against torch.topk,
        // whose CPU tie order is unspecified. Report what torch did; demand only the shared weights per id.
        const int tt = c["tie_token"];
        const ref::Vec all = vec(c["logits"]);
        const ref::Vec tl(all.begin() + tt * E, all.begin() + (tt + 1) * E);
        const ref::Route rt = ref::moe_route(tl, vec(c["tie_bias"]), E, 1, K, c["routed_scale"].get<double>());
        std::printf("note route tie token: oracle ids");
        for (int v : rt.ids) std::printf(" %d", v);
        std::printf(", torch.topk ids");
        for (const auto& v : c["tie_ids_torch"]) std::printf(" %d", v.get<int>());
        std::printf("\n");
        expect_true("route tie token: lower ids win (5 9 40 2 17 33)",
                    rt.ids == std::vector<std::int32_t>({5, 9, 40, 2, 17, 33}));
        // Every tied candidate has the same sigmoid, so the weights agree whichever ids torch chose.
        expect("route tie token weights", rt.weights, vec(c["tie_weights_torch"]), 1e-13);
    }
    {
        const auto& c = g["experts"];
        const int E = c["experts"], L = c["latent"], I = c["inter"], K = c["top_k"], T = c["tokens"];
        ref::SplitMix64 rng{c["seed"].get<std::uint64_t>()};
        std::vector<ref::ExpertWeights> experts;
        std::uint64_t checksum = 0;
        const auto mix = [&](const std::vector<std::uint8_t>& v) {
            std::uint64_t sum = 0, third = 0;
            for (std::size_t i = 0; i < v.size(); ++i) {
                sum += v[i];
                if (i % 3 == 0) third += v[i];
            }
            const unsigned __int128 next = static_cast<unsigned __int128>(checksum) * 1000003u + sum + 7 * third;
            checksum = static_cast<std::uint64_t>(next % (static_cast<unsigned __int128>(1) << 61));
        };
        for (int e = 0; e < E; ++e) {
            const ref::ExpertBytes b = ref::synthetic_expert(rng, L, I, c["scale_lo"].get<int>(), c["scale_span"].get<int>());
            for (const auto* part : {&b.up_codes, &b.up_scales, &b.down_codes, &b.down_scales}) mix(*part);
            experts.push_back(ref::decode_expert(b, L, I));
        }
        expect_true("synthetic expert bytes match the generator's (checksum)", checksum == c["byte_checksum"].get<std::uint64_t>());
        const ref::Vec& w1 = experts[0].w1;
        expect("dequant_mxfp4 expert 0 w1 rows 0-1", ref::Vec(w1.begin(), w1.begin() + 2 * L), vec(c["w1_e0_head"]), 0.0);
        double s = 0, a = 0;
        for (double v : w1) s += v, a += std::abs(v);
        expect("dequant_mxfp4 expert 0 w1 sums", {s, a}, {c["w1_e0_sum"].get<double>(), c["w1_e0_abs_sum"].get<double>()}, 1e-14);
        s = 0, a = 0;
        for (double v : experts[5].w2) s += v, a += std::abs(v);
        expect("dequant_mxfp4 expert 5 w2 sums", {s, a}, {c["w2_e5_sum"].get<double>(), c["w2_e5_abs_sum"].get<double>()}, 1e-14);

        {
            // The row-streaming forward (what the GPU test uses at real shapes) against the decoded-matrix one.
            ref::SplitMix64 again{c["seed"].get<std::uint64_t>()};
            const ref::ExpertBytes b0 = ref::synthetic_expert(again, L, I, c["scale_lo"].get<int>(), c["scale_span"].get<int>());
            const ref::Vec zall = vec(c["z"]);
            const ref::Vec z0(zall.begin(), zall.begin() + L);
            for (const bool act : {true, false}) {
                expect(act ? "expert_forward_bytes = expert_forward (mxfp8)" : "expert_forward_bytes = expert_forward (identity, h bf16)",
                       ref::expert_forward_bytes(b0, L, I, z0, 16.0, act, true),
                       ref::expert_forward(experts[0].w1, experts[0].w2, L, I, z0, 16.0, act, true), 0.0);
            }
        }
        const ref::Route r = ref::moe_route(vec(c["logits"]), vec(c["bias"]), E, T, K, c["routed_scale"].get<double>());
        expect("experts route ids", ref::Vec(r.ids.begin(), r.ids.end()), vec(c["ids"]), 0.0);
        const ref::Vec z = vec(c["z"]);
        const auto by_id = [&](int id) -> const ref::ExpertWeights& { return experts.at(static_cast<std::size_t>(id)); };
        for (const auto& [name, act] : {std::pair{"out_mxfp8", true}, std::pair{"out_identity", false}}) {
            const ref::Vec out = ref::mxfp4_experts(z, r.ids, r.weights, L, I, K, T, c["clamp"].get<double>(), act, by_id);
            expect((std::string("mxfp4_experts ") + name).c_str(), out, vec(c[name]), 1e-11);
        }
    }

    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
