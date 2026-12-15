// Tests for ops/dspine_bridge.h (Tencent DSpine code bridge): every Op against a straight CPU
// transcription of the same formulas, with BF16 rounding applied where the kernels round.

#include "ninfer/ops/dspine_bridge.h"

#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kH = 5120, kC = 1024, kR = 512, kCandidates = 16;
constexpr float kEps = 1e-6F;

float rb(float x) { return bf16_to_f32(f32_to_bf16(x)); }

std::vector<float> random_bf16(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

constexpr PointwiseCriterion kBf16{/*absolute=*/2.0e-2, /*relative=*/1.2e-2};
// FP32 sums over 5120 terms in a different order than the FP64 oracle.
constexpr PointwiseCriterion kF32{/*absolute=*/1.0e-6, /*relative=*/1.0e-4};

std::vector<double> widen(const std::vector<float>& v) { return {v.begin(), v.end()}; }

int test_linear(int n, int k, int t) {
    const auto x = random_bf16(static_cast<std::size_t>(t) * k, 11 + t, -1.0F, 1.0F);
    const auto w = random_bf16(static_cast<std::size_t>(n) * k, 23 + n, -0.1F, 0.1F);
    std::vector<double> ref(static_cast<std::size_t>(n) * t);
    for (int c = 0; c < t; ++c)
        for (int r = 0; r < n; ++r) {
            double sum = 0;
            for (int i = 0; i < k; ++i)
                sum += static_cast<double>(w[static_cast<std::size_t>(r) * k + i]) *
                       x[static_cast<std::size_t>(c) * k + i];
            ref[static_cast<std::size_t>(c) * n + r] = sum;
        }
    DeviceBuffer dx = to_device_bf16(x), dw = to_device_bf16(w), dout(ref.size() * 2);
    Tensor tx(dx.p, DType::BF16, {k, t}), tw(dw.p, DType::BF16, {k, n}),
        tout(dout.p, DType::BF16, {n, t});
    ops::dspine_linear(tx, tw, tout, nullptr);
    cuda_synchronize();
    return verify_pointwise("dspine_linear N=" + std::to_string(n) + " K=" + std::to_string(k) +
                                " T=" + std::to_string(t),
                            from_device_bf16(dout, ref.size()), ref, kBf16);
}

int test_columns(int width, int batch) {
    const int n = width * batch;
    int failures = 0;
    const std::string tag = " width=" + std::to_string(width) + " B=" + std::to_string(batch);
    const auto raw = random_bf16(static_cast<std::size_t>(n) * kH, 31 + n, -3.0F, 3.0F);

    // read_normalize
    {
        std::vector<double> ref_normalized(raw.size()), ref_rms(n);
        for (int c = 0; c < n; ++c) {
            double ss = 0;
            for (int i = 0; i < kH; ++i) {
                const double f = raw[static_cast<std::size_t>(c) * kH + i];
                ss += f * f;
            }
            const double rms = std::sqrt(std::max(ss / kH, 1.1754943508222875e-38));
            ref_rms[c]       = rms;
            for (int i = 0; i < kH; ++i)
                ref_normalized[static_cast<std::size_t>(c) * kH + i] =
                    raw[static_cast<std::size_t>(c) * kH + i] / (rms + kEps);
        }
        DeviceBuffer draw = to_device_bf16(raw), dnorm(raw.size() * 2), drms(n * 4);
        Tensor traw(draw.p, DType::BF16, {kH, n}), tnorm(dnorm.p, DType::BF16, {kH, n}),
            trms(drms.p, DType::FP32, {n});
        ops::dspine_read_normalize(traw, kEps, tnorm, trms, nullptr);
        cuda_synchronize();
        failures += verify_pointwise("read_normalize" + tag,
                                     from_device_bf16(dnorm, raw.size()), ref_normalized, kBf16);
        std::vector<float> got_rms = from_device<float>(drms, n);
        failures += verify_pointwise("read_normalize rms" + tag, widen(got_rms), ref_rms, kF32);
    }

    // code: non-anchor columns normalise the projection, anchor columns copy the codebook row
    {
        const int vocab = 64;
        const auto projected = random_bf16(static_cast<std::size_t>(n) * kC, 41 + n, -2.0F, 2.0F);
        const auto codebook  = random_bf16(static_cast<std::size_t>(vocab) * kC, 43, -0.5F, 0.5F);
        std::vector<std::int32_t> anchors(batch);
        for (int b = 0; b < batch; ++b) anchors[b] = (b * 7 + 3) % vocab;
        std::vector<double> ref(projected.size());
        const double sqrt_c = std::sqrt(static_cast<double>(kC));
        for (int c = 0; c < n; ++c) {
            double norm = 0;
            for (int i = 0; i < kC; ++i) {
                const double p = projected[static_cast<std::size_t>(c) * kC + i];
                norm += p * p;
            }
            norm = std::sqrt(norm);
            for (int i = 0; i < kC; ++i) {
                const std::size_t at = static_cast<std::size_t>(c) * kC + i;
                ref[at] = c % width == 0
                              ? sqrt_c * codebook[static_cast<std::size_t>(anchors[c / width]) * kC + i]
                              : sqrt_c * projected[at] / (norm + kEps);
            }
        }
        DeviceBuffer dp = to_device_bf16(projected), dcb = to_device_bf16(codebook),
                     da = to_device(anchors), dout(ref.size() * 2);
        Tensor tp(dp.p, DType::BF16, {kC, n}), tcb(dcb.p, DType::BF16, {kC, vocab}),
            ta(da.p, DType::I32, {batch}), tout(dout.p, DType::BF16, {kC, n});
        ops::dspine_code(tp, ta, tcb, width, kEps, tout, nullptr);
        cuda_synchronize();
        failures += verify_pointwise("code" + tag, from_device_bf16(dout, ref.size()), ref, kBf16);
    }

    // message
    {
        const auto q = random_bf16(static_cast<std::size_t>(n) * kR, 51 + n, -2.0F, 2.0F);
        const auto s = random_bf16(static_cast<std::size_t>(n) * kR, 53 + n, -2.0F, 2.0F);
        const auto v = random_bf16(static_cast<std::size_t>(n) * kR, 57 + n, -2.0F, 2.0F);
        const auto bias = random_bf16(kR, 59, -0.5F, 0.5F);
        std::vector<double> ref(q.size(), 0.0);
        for (int c = 0; c < n; ++c) {
            if (c % width == 0) continue;
            for (int i = 0; i < kR; ++i) {
                const double z = static_cast<double>(q[static_cast<std::size_t>(c) * kR + i]) +
                                 s[static_cast<std::size_t>(c - 1) * kR + i] + bias[i];
                ref[static_cast<std::size_t>(c) * kR + i] =
                    v[static_cast<std::size_t>(c - 1) * kR + i] / (1.0 + std::exp(-z));
            }
        }
        DeviceBuffer dq = to_device_bf16(q), ds = to_device_bf16(s), dv = to_device_bf16(v),
                     db = to_device_bf16(bias), dout(q.size() * 2);
        Tensor tq(dq.p, DType::BF16, {kR, n}), ts(ds.p, DType::BF16, {kR, n}),
            tv(dv.p, DType::BF16, {kR, n}), tb(db.p, DType::BF16, {kR}),
            tout(dout.p, DType::BF16, {kR, n});
        ops::dspine_message(tq, ts, tv, tb, width, tout, nullptr);
        cuda_synchronize();
        failures += verify_pointwise("message" + tag, from_device_bf16(dout, ref.size()), ref, kBf16);
    }

    // write, in place and packed
    for (const bool pack : {false, true}) {
        const auto delta = random_bf16(raw.size(), 61 + n, -1.0F, 1.0F);
        const auto norm  = random_bf16(kH, 63, 0.5F, 1.5F);
        std::vector<float> rms(n);
        for (int c = 0; c < n; ++c) rms[c] = 0.5F + 0.1F * static_cast<float>(c);
        std::vector<double> ref_out(raw.size()), ref_soft(n), ref_normed;
        for (int c = 0; c < n; ++c) {
            std::vector<double> x(kH);
            double ss = 0;
            for (int i = 0; i < kH; ++i) {
                const std::size_t at = static_cast<std::size_t>(c) * kH + i;
                x[i] = c % width == 0 ? raw[at] : rb(raw[at] + rms[c] * delta[at]);
                ref_out[at] = x[i];
                ss += x[i] * x[i];
            }
            const double mean = ss / kH;
            ref_soft[c]       = std::sqrt(mean + kEps);
            if (pack && c % width == 0) continue;
            for (int i = 0; i < kH; ++i)
                ref_normed.push_back(x[i] / std::sqrt(mean + kEps) * norm[i]);
        }
        const int normed_columns = pack ? n - batch : n;
        DeviceBuffer draw = to_device_bf16(raw), dd = to_device_bf16(delta),
                     dn = to_device_bf16(norm), dr = to_device_f32(rms),
                     dnormed(static_cast<std::size_t>(normed_columns) * kH * 2), dsoft(n * 4);
        Tensor traw(draw.p, DType::BF16, {kH, n}), td(dd.p, DType::BF16, {kH, n}),
            tn(dn.p, DType::BF16, {kH}), tr(dr.p, DType::FP32, {n}),
            tnormed(dnormed.p, DType::BF16, {kH, normed_columns}), tsoft(dsoft.p, DType::FP32, {n});
        Tensor tout = traw; // in place
        ops::dspine_write(traw, tr, td, tn, width, kEps, pack, tout, tnormed, &tsoft, nullptr);
        cuda_synchronize();
        const std::string label = std::string(pack ? "write(pack_tail)" : "write") + tag;
        failures += verify_pointwise(label + " out", from_device_bf16(draw, raw.size()), ref_out,
                                     kBf16);
        failures += verify_pointwise(label + " normed",
                                     from_device_bf16(dnormed, ref_normed.size()), ref_normed,
                                     kBf16);
        failures += verify_pointwise(label + " soft_scale", widen(from_device<float>(dsoft, n)),
                                     ref_soft, kF32);
    }
    return failures;
}

// The serial walk against a CPU transcription, greedy rows; sampled rows only have their
// distribution checked (the draw itself is the shared counter RNG).
int test_selector(int steps, int batch) {
    const int vocab = 512, width = steps + 1, n = width * batch;
    const std::string tag = " K=" + std::to_string(steps) + " B=" + std::to_string(batch);
    for (std::uint32_t seed = 1; seed < 400; ++seed) {
        std::vector<std::int32_t> ids(static_cast<std::size_t>(kCandidates) * steps * batch);
        for (int b = 0; b < batch; ++b)
            for (int s = 0; s < steps; ++s)
                for (int k = 0; k < kCandidates; ++k)
                    ids[(static_cast<std::size_t>(b) * steps + s) * kCandidates + k] =
                        (b * 131 + s * 17 + k * 3 + static_cast<int>(seed)) % vocab;
        std::vector<float> unary(ids.size());
        fill_uniform(unary, 70 + seed, -1.0F, 1.0F);
        const auto q    = random_bf16(static_cast<std::size_t>(n) * kR, 71 + seed, -2.0F, 2.0F);
        const auto soft = random_bf16(static_cast<std::size_t>(n) * kR, 73 + seed, -1.0F, 1.0F);
        const auto tg   = random_bf16(static_cast<std::size_t>(vocab) * kR, 75 + seed, -0.2F, 0.2F);
        const auto tsv  = random_bf16(static_cast<std::size_t>(vocab) * 2 * kR, 77 + seed, -1.5F, 1.5F);
        const auto bias = random_bf16(kR, 79, -0.5F, 0.5F);
        std::vector<float> rms(n), soft_scale(n);
        for (int c = 0; c < n; ++c) {
            rms[c]        = 0.8F + 0.05F * static_cast<float>(c % 7);
            soft_scale[c] = 0.9F + 0.03F * static_cast<float>(c % 5);
        }
        std::vector<std::int32_t> anchors(batch), positions(batch);
        for (int b = 0; b < batch; ++b) {
            anchors[b]   = (b * 29 + 5) % vocab;
            positions[b] = 1000 + 3 * b;
        }
        // CPU walk with a margin check.
        std::vector<std::int32_t> ref_drafts(static_cast<std::size_t>(steps) * batch);
        double min_gap = 1e9;
        for (int b = 0; b < batch; ++b) {
            int sender = anchors[b];
            for (int s = 0; s < steps; ++s) {
                const int c  = b * width + s + 1;
                std::vector<double> diff(kR);
                for (int i = 0; i < kR; ++i) {
                    const double z = static_cast<double>(q[static_cast<std::size_t>(c) * kR + i]) +
                                     tsv[static_cast<std::size_t>(sender) * 2 * kR + i] + bias[i];
                    const double m = rb(static_cast<float>(
                        tsv[static_cast<std::size_t>(sender) * 2 * kR + kR + i] /
                        (1.0 + std::exp(-z))));
                    diff[i]        = m - soft[static_cast<std::size_t>(c) * kR + i];
                }
                double best = -1e30, second = -1e30;
                int selected = 0;
                for (int k = 0; k < kCandidates; ++k) {
                    const int token = ids[(static_cast<std::size_t>(b) * steps + s) * kCandidates + k];
                    double dot = 0;
                    for (int i = 0; i < kR; ++i)
                        dot += static_cast<double>(tg[static_cast<std::size_t>(token) * kR + i]) * diff[i];
                    const double edge =
                        unary[(static_cast<std::size_t>(b) * steps + s) * kCandidates + k] +
                        static_cast<double>(rms[c]) / soft_scale[c] * dot;
                    if (edge > best) { second = best; best = edge; selected = k; }
                    else second = std::max(second, edge);
                }
                min_gap = std::min(min_gap, best - second);
                sender  = ids[(static_cast<std::size_t>(b) * steps + s) * kCandidates + selected];
                ref_drafts[static_cast<std::size_t>(b) * steps + s] = sender;
            }
        }
        if (min_gap < 2.0e-3) continue; // an unstable tie: try another fixture

        std::vector<ops::SamplingConfig> configs(batch);
        for (int b = 0; b < batch; ++b) {
            configs[b].temperature = b % 2 == 0 ? 0.0F : 0.8F;
            configs[b].seed        = 99 + b;
        }
        DeviceBuffer di = to_device(ids), du = to_device_f32(unary), dq = to_device_bf16(q),
                     ds = to_device_bf16(soft), dr = to_device_f32(rms),
                     dss = to_device_f32(soft_scale), da = to_device(anchors),
                     dtg = to_device_bf16(tg), dtsv = to_device_bf16(tsv),
                     db = to_device_bf16(bias), dp = to_device(positions), dc = to_device(configs),
                     dd(static_cast<std::size_t>(steps) * batch * 4),
                     dqo(ids.size() * 4);
        Tensor tids(di.p, DType::I32, {kCandidates, steps, batch}),
            tun(du.p, DType::FP32, {kCandidates, steps, batch}), tq(dq.p, DType::BF16, {kR, n}),
            ts(ds.p, DType::BF16, {kR, n}), tr(dr.p, DType::FP32, {n}),
            tss(dss.p, DType::FP32, {n}), ta(da.p, DType::I32, {batch}),
            ttg(dtg.p, DType::BF16, {kR, vocab}), ttsv(dtsv.p, DType::BF16, {2 * kR, vocab}),
            tb(db.p, DType::BF16, {kR}), tp(dp.p, DType::I32, {batch}),
            tdr(dd.p, DType::I32, {steps, batch}), tqo(dqo.p, DType::FP32, {kCandidates, steps, batch});
        ops::dspine_selector(tids, tun, tq, ts, tr, tss, ta, ttg, ttsv, tb, tp,
                             static_cast<const ops::SamplingConfig*>(dc.p), tdr, tqo, nullptr);
        cuda_synchronize();
        const auto got  = from_device<std::int32_t>(dd, ref_drafts.size());
        const auto gotq = from_device<float>(dqo, ids.size());
        int failures    = 0;
        for (int b = 0; b < batch; ++b)
            for (int s = 0; s < steps; ++s) {
                const auto at = static_cast<std::size_t>(b) * steps + s;
                double mass   = 0;
                for (int k = 0; k < kCandidates; ++k) mass += gotq[at * kCandidates + k];
                if (std::abs(mass - 1.0) > 2e-6) ++failures;
                // A sampled row's chain diverges from the greedy reference after the first draw,
                // so only greedy rows compare tokens.
                if (configs[b].temperature <= 0 && got[at] != ref_drafts[at]) ++failures;
            }
        std::cout << (failures == 0 ? "PASS " : "FAIL ") << "selector" << tag << " (seed " << seed
                  << ", gap " << min_gap << ")\n";
        return failures;
    }
    std::cout << "FAIL selector" << tag << ": no stable fixture\n";
    return 1;
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        int failures = 0;
        for (const int t : {1, 16, 17, 33, 128}) {
            failures += test_linear(1024, kH, t);
            failures += test_linear(512, kC, t);
            failures += test_linear(kH, kR, t);
        }
        for (const auto [width, batch] : {std::pair{16, 1}, std::pair{8, 3}, std::pair{2, 8},
                                          std::pair{16, 8}})
            failures += test_columns(width, batch);
        for (const auto [steps, batch] : {std::pair{15, 1}, std::pair{7, 2}, std::pair{1, 8},
                                          std::pair{15, 8}})
            failures += test_selector(steps, batch);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dspine_bridge\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "dspine_bridge test: " << error.what() << '\n';
        return 1;
    }
}
