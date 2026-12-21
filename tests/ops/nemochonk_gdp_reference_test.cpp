// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Checks the C++ FP64 oracles of NemoChonk's wide residual and GDP mixer (nemochonk_gdp_ref.h) against the Python
// reference's golden vectors (tests/fixtures/nemochonk/gdp_golden.json, written by
// tools/nemochonk/emit_gdp_golden.py from tools/nemochonk/reference.py in FP64). Also checks that the GDP oracle
// carries its state: the same tokens fed whole, one at a time, or split, give the same outputs and final state.
// Host-only (ninfer_nemochonk_gdp_reference_test). It also builds alone:
//   g++ -std=c++20 -I third_party tests/ops/nemochonk_gdp_reference_test.cpp -o t && ./t tests/fixtures/nemochonk/gdp_golden.json

#include "nemochonk_gdp_ref.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace ref = ninfer::test::nemochonk_gdp_ref;
using json    = nlohmann::json;

namespace {

int failures = 0;

ref::Vec vec(const json& j) { return j.get<ref::Vec>(); }

void expect(const std::string& what, const ref::Vec& got, const ref::Vec& want, double tol = 1e-12) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: %zu values, expected %zu\n", what.c_str(), got.size(), want.size());
        ++failures;
        return;
    }
    for (std::size_t i = 0; i < got.size(); ++i)
        if (!(std::abs(got[i] - want[i]) <= tol * std::max(1.0, std::abs(want[i])))) {
            std::printf("FAIL %s[%zu]: %.17g, expected %.17g\n", what.c_str(), i, got[i], want[i]);
            ++failures;
            return;
        }
    std::printf("ok   %s (%zu values)\n", what.c_str(), got.size());
}

// Rows [t0, t0 + count) of a [T][width] array.
ref::Vec rows(const ref::Vec& x, std::int64_t width, std::int64_t t0, std::int64_t count) {
    return ref::Vec(x.begin() + t0 * width, x.begin() + (t0 + count) * width);
}

struct GdpCase {
    ref::Dims dims;
    std::int64_t t;
    ref::Vec q, k, v, wq, wk, wv, decay, beta, a_log, dt_bias;

    ref::Vec run(ref::State& st, std::int64_t t0, std::int64_t count) const {
        const auto& g = dims;
        return ref::gdp(rows(q, g.cq(), t0, count), rows(k, g.ck(), t0, count), rows(v, g.cv(), t0, count), wq, wk,
                        wv, rows(decay, g.heads, t0, count), rows(beta, g.heads * g.n, t0, count), a_log, dt_bias, g, st,
                        count);
    }
};

} // namespace

int main(int argc, char** argv) {
#ifdef NINFER_SOURCE_DIR
    const std::filesystem::path fallback =
        std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" / "nemochonk" / "gdp_golden.json";
#else
    const std::filesystem::path fallback;
#endif
    if (argc > 2 || (argc == 1 && fallback.empty())) {
        std::fprintf(stderr, "usage: %s gdp_golden.json\n", argv[0]);
        return 2;
    }
    std::ifstream in(argc == 2 ? std::filesystem::path(argv[1]) : fallback);
    if (!in) {
        std::fprintf(stderr, "cannot open the golden vectors\n");
        return 2;
    }
    const json g = json::parse(in);

    int index = 0;
    for (const auto& c : g["wide"]) {
        const std::string tag = "wide[" + std::to_string(index++) + "] ";
        const std::int64_t d = c["D"], s = c["S"], t = c["T"];
        const ref::Vec streams = vec(c["streams"]);
        expect(tag + "init", ref::wide_init(vec(c["embedding"]), d, s, t), vec(c["init"]));
        expect(tag + "read", ref::wide_read(streams, vec(c["read_logit"]), vec(c["norm"]), c["eps"], d, s, t),
               vec(c["read"]));
        ref::Vec written = streams;
        ref::wide_write(written, vec(c["update"]), vec(c["write_logit"]), vec(c["retention_logit"]), c["max_forget"],
                        d, s, t);
        expect(tag + "write", written, vec(c["written"]));
    }

    index = 0;
    for (const auto& c : g["gdp"]) {
        const std::string tag = "gdp[" + std::to_string(index++) + "] ";
        GdpCase x;
        x.dims = {c["H"], c["dk"], c["dv"], c["n"], c["K"]};
        if (!c["decay_lower_bound"].is_null()) { x.dims.decay_lower_bound = c["decay_lower_bound"]; }
        x.t = c["T"];
        x.q = vec(c["q"]), x.k = vec(c["k"]), x.v = vec(c["v"]);
        x.wq = vec(c["wq"]), x.wk = vec(c["wk"]), x.wv = vec(c["wv"]);
        x.decay = vec(c["decay_in"]), x.beta = vec(c["beta_in"]), x.a_log = vec(c["A_log"]), x.dt_bias = vec(c["dt_bias"]);
        const ref::State start{vec(c["conv_state"]), vec(c["state"])};

        ref::State whole = start;
        const ref::Vec o = x.run(whole, 0, x.t);
        expect(tag + "o", o, vec(c["o"]));
        expect(tag + "conv_state_out", whole.conv, vec(c["conv_state_out"]));
        expect(tag + "state_out", whole.s, vec(c["state_out"]));
        expect(tag + "gated_norm", ref::gated_norm(o, vec(c["gate"]), vec(c["o_norm"]), x.dims.heads, x.dims.dv, c["eps"], x.t),
               vec(c["y"]));

        // Decode (one token per call) and a split prefill must carry the state exactly like the whole call.
        ref::State one = start;
        ref::Vec o_one;
        for (std::int64_t t = 0; t < x.t; ++t) {
            const ref::Vec part = x.run(one, t, 1);
            o_one.insert(o_one.end(), part.begin(), part.end());
        }
        expect(tag + "token by token o", o_one, o, 1e-13);
        expect(tag + "token by token state", one.s, whole.s, 1e-13);
        expect(tag + "token by token conv_state", one.conv, whole.conv, 0.0);
        if (x.t > 1) {
            ref::State split = start;
            ref::Vec o_split = x.run(split, 0, 1);
            const ref::Vec rest = x.run(split, 1, x.t - 1);
            o_split.insert(o_split.end(), rest.begin(), rest.end());
            expect(tag + "split o", o_split, o, 1e-13);
            expect(tag + "split conv_state", split.conv, whole.conv, 0.0);
        }
    }

    // A zero state equals the reference's new_state(): zeros before t = 0.
    {
        const ref::Dims d{1, 2, 1, 1, 3};
        const ref::State z = ref::zero_state(d);
        expect("zero_state sizes", {static_cast<double>(z.conv.size()), static_cast<double>(z.s.size())},
               {2.0 * static_cast<double>(d.channels()), 2.0});
    }

    if (failures == 0) {
        std::printf("PASS\n");
    } else {
        std::printf("FAILED (%d)\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
