// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Checks the C++ FP64 oracles of NemoChonk's wide residual and GDP mixer (nemochonk_gdp_ref.h) against the Python
// reference's golden vectors (tests/fixtures/nemochonk/gdp_golden.json, written by
// tools/nemochonk/emit_gdp_golden.py from tools/nemochonk/reference.py in FP64). Also checks that the GDP oracle
// carries its state: the same tokens fed whole, one at a time, or split, give the same outputs and final state.
// It also checks the batched semantics (rows of different slots in one call, a sequence split into rows across
// calls) and the host replica of the kernels' chunkwise prefill route (nemochonk_gdp_chunked_emu.h) against the
// FP64 recurrence: in double (the decomposition must be exact to rounding) and in float (the kernels' arithmetic).
// Host-only (ninfer_nemochonk_gdp_reference_test). It also builds alone:
//   g++ -std=c++20 -I third_party tests/ops/nemochonk_gdp_reference_test.cpp -o t && ./t tests/fixtures/nemochonk/gdp_golden.json

#include "nemochonk_gdp_chunked_emu.h"
#include "nemochonk_gdp_ref.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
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


// A random GDP case with the model's statistics: unit-scale projections, conv taps ~ U(-0.6, 0.6), log decays per
// token mostly in [-3, 0] (A_log in [-1, 1.5], dt_bias in [-2, 0.5]), beta logits N(0, 2), a nonzero start state.
GdpCase random_case(const ref::Dims& d, std::int64_t t, std::uint32_t seed, double decay_shift = 0.0) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    auto fill = [&](std::int64_t count, double lo, double hi) {
        std::uniform_real_distribution<double> u(lo, hi);
        ref::Vec x(static_cast<std::size_t>(count));
        for (double& e : x) e = u(rng);
        return x;
    };
    auto normal = [&](std::int64_t count, double sd) {
        ref::Vec x(static_cast<std::size_t>(count));
        for (double& e : x) e = sd * nd(rng);
        return x;
    };
    GdpCase x;
    x.dims = d, x.t = t;
    x.q = normal(t * d.cq(), 1.0), x.k = normal(t * d.ck(), 1.0), x.v = normal(t * d.cv(), 1.0);
    x.wq = fill(d.cq() * d.kernel, -0.6, 0.6), x.wk = fill(d.ck() * d.kernel, -0.6, 0.6);
    x.wv = fill(d.cv() * d.kernel, -0.6, 0.6);
    x.decay = normal(t * d.heads, 1.0);
    for (double& e : x.decay) e += decay_shift;
    x.beta  = normal(t * d.heads * d.n, 2.0);
    x.a_log = fill(d.heads, -1.0, 1.5), x.dt_bias = fill(d.heads, -2.0, 0.5);
    return x;
}

ref::State random_state(const ref::Dims& d, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    ref::State st = ref::zero_state(d);
    for (double& e : st.conv) e = nd(rng);
    for (double& e : st.s) e = 0.3 * nd(rng);
    return st;
}

// Largest |got - want| / max(1, max|want|) over a vector (a scale-relative error).
double rel_err(const ref::Vec& got, const ref::Vec& want) {
    double scale = 1.0, err = 0.0;
    for (double w : want) scale = std::max(scale, std::abs(w));
    for (std::size_t i = 0; i < got.size(); ++i) err = std::max(err, std::abs(got[i] - want[i]));
    return err / scale;
}

void expect_close(const std::string& what, const ref::Vec& got, const ref::Vec& want, double tol) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: %zu values, expected %zu\n", what.c_str(), got.size(), want.size());
        ++failures;
        return;
    }
    const double e = rel_err(got, want);
    if (!(e <= tol)) {
        std::printf("FAIL %s: scale-relative error %.3g > %.3g\n", what.c_str(), e, tol);
        ++failures;
        return;
    }
    std::printf("ok   %s (err %.3g <= %.3g)\n", what.c_str(), e, tol);
}

// The chunked route (as the kernels run it) against the recurrence, whole and split across calls at awkward
// points: a chunked row, a short recurrent row, another chunked row. tol_f is the float replica's tolerance.
void check_chunked(const std::string& tag, const GdpCase& x, const ref::State& start, int superchunk, double tol_f) {
    namespace emu = ninfer::test::nemochonk_gdp_emu;
    const auto& g = x.dims;
    auto slice = [](const ref::Vec& a, std::int64_t w, std::int64_t t0, std::int64_t c) { return rows(a, w, t0, c); };
    auto run_emu = [&](auto real, ref::State& st, std::int64_t t0, std::int64_t count) {
        using Real = decltype(real);
        return emu::gdp_chunked<Real>(slice(x.q, g.cq(), t0, count), slice(x.k, g.ck(), t0, count),
                                      slice(x.v, g.cv(), t0, count), x.wq, x.wk, x.wv,
                                      slice(x.decay, g.heads, t0, count), slice(x.beta, g.heads * g.n, t0, count),
                                      x.a_log, x.dt_bias, g, st, count, superchunk);
    };
    ref::State want_st = start;
    const ref::Vec want = x.run(want_st, 0, x.t);

    ref::State d_st = start;
    const ref::Vec d_o = run_emu(0.0, d_st, 0, x.t);
    expect_close(tag + "chunked double o", d_o, want, 1e-10);
    expect_close(tag + "chunked double state", d_st.s, want_st.s, 1e-10);
    expect(tag + "chunked conv_state", d_st.conv, want_st.conv, 0.0);

    ref::State f_st = start;
    const ref::Vec f_o = run_emu(0.0f, f_st, 0, x.t);
    expect_close(tag + "chunked float o", f_o, want, tol_f);
    expect_close(tag + "chunked float state", f_st.s, want_st.s, tol_f);

    // Split: [0, a) chunked, [a, a+5) recurrent (oracle), [a+5, T) chunked.
    const std::int64_t a = std::min<std::int64_t>(x.t - 6, 37);
    if (a > 0) {
        ref::State s_st = start;
        ref::Vec o = run_emu(0.0, s_st, 0, a);
        const ref::Vec mid = x.run(s_st, a, 5);
        const ref::Vec tail = run_emu(0.0, s_st, a + 5, x.t - a - 5);
        o.insert(o.end(), mid.begin(), mid.end());
        o.insert(o.end(), tail.begin(), tail.end());
        expect_close(tag + "chunked split o", o, want, 1e-10);
        expect_close(tag + "chunked split state", s_st.s, want_st.s, 1e-10);
        expect(tag + "chunked split conv_state", s_st.conv, want_st.conv, 0.0);
    }
}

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

    // Chunked prefill route (host replica of the kernels) against the recurrence.
    {
        const ref::Dims small{2, 32, 16, 3, 4};
        const GdpCase a = random_case(small, 70, 11);
        check_chunked("small ", a, random_state(small, 12), 2, 2e-5);
        check_chunked("small zero-start ", a, ref::zero_state(small), 16, 2e-5);
        const ref::Dims n1{1, 64, 8, 1, 2};
        check_chunked("n=1 ", random_case(n1, 33, 21), random_state(n1, 22), 1, 2e-5);
        const ref::Dims n4{1, 32, 8, 4, 8};
        check_chunked("n=4 K=8 ", random_case(n4, 50, 23), random_state(n4, 24), 16, 2e-5);
        // Strong decay (g down to about -40 per token) exercises the exp-difference form.
        check_chunked("strong decay ", random_case(small, 40, 25, 6.0), random_state(small, 26), 16, 2e-5);
        // The model's head shape, one head, several superchunks and a partial last chunk.
        const ref::Dims model{1, 128, 64, 3, 4};
        check_chunked("model head ", random_case(model, 300, 31), random_state(model, 32), 4, 5e-5);
    }

    // Batched semantics: rows of different slots in one call equal the rows run one by one, and a sequence split
    // into rows across calls equals the sequence run whole.
    {
        const ref::Dims d{2, 32, 16, 3, 4};
        const GdpCase x = random_case(d, 40, 41);
        std::vector<ref::State> slots = {random_state(d, 42), random_state(d, 43), random_state(d, 44)};
        const std::vector<ref::Row> rows_ = {{0, 1, 2}, {1, 1, 0}, {1, 30, 1}, {30, 40, 0}};
        std::vector<ref::State> each = slots;
        const ref::Vec o = ref::gdp_rows(x.q, x.k, x.v, x.wq, x.wk, x.wv, x.decay, x.beta, x.a_log, x.dt_bias, d, slots,
                                         rows_, x.t);
        ref::Vec want(o.size(), 0.0);
        for (const ref::Row& r : rows_) {
            const ref::Vec part = x.run(each[static_cast<std::size_t>(r.slot)], r.begin, r.end - r.begin);
            std::copy(part.begin(), part.end(), want.begin() + r.begin * d.heads * d.dv);
        }
        expect("batched rows o", o, want, 0.0);
        for (std::size_t s = 0; s < slots.size(); ++s) {
            expect("batched rows slot " + std::to_string(s) + " state", slots[s].s, each[s].s, 0.0);
            expect("batched rows slot " + std::to_string(s) + " conv", slots[s].conv, each[s].conv, 0.0);
        }
        // Slot 1's sequence over three calls (1 + 28 + 11 tokens, the middle call shared with slot 0's decode).
        std::vector<ref::State> split = {random_state(d, 45), random_state(d, 46)};
        ref::State whole = split[1];
        const ref::Vec w = x.run(whole, 0, 40);
        ref::Vec got;
        const ref::Vec c1 = ref::gdp_rows(rows(x.q, d.cq(), 0, 1), rows(x.k, d.ck(), 0, 1), rows(x.v, d.cv(), 0, 1),
                                          x.wq, x.wk, x.wv, rows(x.decay, d.heads, 0, 1),
                                          rows(x.beta, d.heads * d.n, 0, 1), x.a_log, x.dt_bias, d, split,
                                          {{0, 1, 1}}, 1);
        got.insert(got.end(), c1.begin(), c1.end());
        // Call 2: column 0 is slot 0's decode token (x's column 0 reused), columns 1..28 slot 1's tokens 1..28.
        auto cat = [&](const ref::Vec& a, std::int64_t width) {
            ref::Vec r = rows(a, width, 0, 1);
            const ref::Vec b = rows(a, width, 1, 28);
            r.insert(r.end(), b.begin(), b.end());
            return r;
        };
        const ref::Vec c2 = ref::gdp_rows(cat(x.q, d.cq()), cat(x.k, d.ck()), cat(x.v, d.cv()), x.wq, x.wk, x.wv,
                                          cat(x.decay, d.heads), cat(x.beta, d.heads * d.n), x.a_log, x.dt_bias, d,
                                          split, {{0, 1, 0}, {1, 29, 1}}, 29);
        got.insert(got.end(), c2.begin() + d.heads * d.dv, c2.end());
        const ref::Vec c3 = ref::gdp_rows(rows(x.q, d.cq(), 29, 11), rows(x.k, d.ck(), 29, 11),
                                          rows(x.v, d.cv(), 29, 11), x.wq, x.wk, x.wv, rows(x.decay, d.heads, 29, 11),
                                          rows(x.beta, d.heads * d.n, 29, 11), x.a_log, x.dt_bias, d, split,
                                          {{0, 11, 1}}, 11);
        got.insert(got.end(), c3.begin(), c3.end());
        expect("rows across calls o", got, w, 1e-13);
        expect("rows across calls state", split[1].s, whole.s, 1e-13);
        expect("rows across calls conv", split[1].conv, whole.conv, 0.0);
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
