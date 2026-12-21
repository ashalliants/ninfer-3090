// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// NemoChonk's wide-residual and Gated DeltaProduct kernels (include/ninfer/ops/nemochonk_residual.h,
// nemochonk_gdp.h) against the FP64 oracles of nemochonk_gdp_ref.h (themselves checked against the Python reference
// by ninfer_nemochonk_gdp_reference_test), at the model's shapes:
//   * GDP (H = 24, dk = 128, dv = 64, n = 3, K = 4) from a nonzero state: 6 decode steps (T = 1, state carried),
//     then a 37-token prefill chunk continuing it, with q/k/v and decay/beta as strided slices of fused
//     projection outputs; FP32 and BF16 out; the state after a zeroing;
//   * the gated norm in front of Wo (FP32 o, and BF16 o in place, gate a strided slice);
//   * the wide residual at D = 3072, S = 3 (init, read, write with BF16 and FP32 updates) and at other D / S.
//
// Tolerances. The kernels compute in FP32 from the same BF16 inputs and FP32 starting state the oracle gets in
// FP64, so the only differences are FP32 rounding (and expf / rsqrtf / log1pf's few ulps):
//   * GDP o and state (FP32): each dot product over dk = 128 carries ~1e-7 relative error of the row's scale;
//     the per-token map (decay <= 1, then I - b k k^T with b in (0, 1) and |k| = 1) is a contraction, so the
//     error accumulates at most linearly over the 43 tokens x 4 state updates (~2e-5 of the scale worst case,
//     ~2e-6 as a random walk). Element bound 2e-4 of the row's largest value (5-10x margin), relative L2 5e-5.
//     A real bug (wrong tap, row, head, order or missing decay) is an O(1) error.
//   * Conv state: values are copies of BF16 inputs, so it must be bit exact.
//   * BF16 outputs (GDP BF16 out, gated norm, wide_read): one BF16 rounding, 2^-9 of the value, plus FP32 noise;
//     element bound 2^-8 of the row's largest value, relative L2 3e-3 (the bound test_glimmer.cpp uses).
//   * wide_write (FP32 streams): two products and a sum in FP32 plus expf sigmoids; element 4e-6 of the row's
//     largest value, relative L2 1e-6.

#include "ninfer/ops/nemochonk_gdp.h"
#include "ninfer/ops/nemochonk_residual.h"
#include "core/device.h"

#include "nemochonk_gdp_ref.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
namespace ref = ninfer::test::nemochonk_gdp_ref;

namespace {

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        const cudaError_t status_ = (call);                                                        \
        if (status_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(status_), __FILE__, \
                         __LINE__);                                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

std::uint16_t to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U) { return 0x7fc0; }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float from_bf16(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed, float low, float high) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<std::uint16_t> out(count);
    for (auto& value : out) { value = to_bf16(dist(rng)); }
    return out;
}

std::vector<float> random_f32(std::size_t count, std::uint32_t seed, float low, float high) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<float> out(count);
    for (auto& value : out) { value = dist(rng); }
    return out;
}

ref::Vec widen(const std::vector<std::uint16_t>& values) {
    ref::Vec out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { out[i] = from_bf16(values[i]); }
    return out;
}

ref::Vec widen(const std::vector<float>& values) { return ref::Vec(values.begin(), values.end()); }

// Rows [t0, t0 + count) of a token-major [T][width] array.
template <class T>
std::vector<T> rows(const std::vector<T>& x, std::int64_t width, std::int64_t t0, std::int64_t count) {
    return std::vector<T>(x.begin() + t0 * width, x.begin() + (t0 + count) * width);
}

template <class T> struct DeviceBuffer {
    T* data           = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(const std::vector<T>& host) : count(host.size()) {
        CHECK_CUDA(cudaMalloc(&data, std::max<std::size_t>(count, 1) * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }
    void write(const std::vector<T>& host) {
        CHECK_CUDA(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    [[nodiscard]] std::vector<T> read() const {
        std::vector<T> host(count);
        CHECK_CUDA(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

// Each value against its FP64 ideal: every element within `relative_step` of its row's largest ideal (rows of d
// values), and the whole within `relative_l2`.
bool compare(const std::string& label, const ref::Vec& actual, const ref::Vec& ideal, std::int64_t d,
             double relative_step, double relative_l2) {
    if (actual.size() != ideal.size()) {
        std::fprintf(stderr, "FAIL %s: %zu values, expected %zu\n", label.c_str(), actual.size(), ideal.size());
        return false;
    }
    double error2 = 0.0;
    double ideal2 = 0.0;
    for (std::size_t row = 0; row * d < ideal.size(); ++row) {
        double row_max = 0.0;
        for (std::int64_t i = 0; i < d; ++i) { row_max = std::max(row_max, std::abs(ideal[row * d + i])); }
        for (std::int64_t i = 0; i < d; ++i) {
            const std::size_t at = row * d + i;
            const double error   = std::abs(actual[at] - ideal[at]);
            if (!std::isfinite(actual[at]) || error > relative_step * std::max(row_max, 1e-30)) {
                std::fprintf(stderr, "FAIL %s: row %zu column %lld actual %.9g ideal %.9g (row max %.6g)\n",
                             label.c_str(), row, static_cast<long long>(i), actual[at], ideal[at], row_max);
                return false;
            }
            error2 += error * error;
            ideal2 += ideal[at] * ideal[at];
        }
    }
    const double l2 = std::sqrt(error2 / std::max(ideal2, 1e-300));
    if (l2 > relative_l2) {
        std::fprintf(stderr, "FAIL %s: relative L2 %.3g > %.3g\n", label.c_str(), l2, relative_l2);
        return false;
    }
    std::printf("ok %s (relative L2 %.3g)\n", label.c_str(), l2);
    return true;
}

template <class T> bool same_bits(const std::string& label, const std::vector<T>& actual, const std::vector<T>& ideal) {
    if (actual.size() != ideal.size() || std::memcmp(actual.data(), ideal.data(), actual.size() * sizeof(T)) != 0) {
        std::fprintf(stderr, "FAIL %s: not bit identical\n", label.c_str());
        return false;
    }
    std::printf("ok %s (bit exact)\n", label.c_str());
    return true;
}

// The conv state is BF16 copies of BF16 inputs: the oracle's FP64 values must be its exact bits.
bool conv_state_exact(const std::string& label, const std::vector<std::uint16_t>& actual, const ref::Vec& ideal) {
    std::vector<std::uint16_t> want(ideal.size());
    for (std::size_t i = 0; i < ideal.size(); ++i) { want[i] = to_bf16(static_cast<float>(ideal[i])); }
    return same_bits(label, actual, want);
}

constexpr double kStepBf16 = 1.0 / 256.0;
constexpr double kL2Bf16   = 3e-3;
constexpr double kStepGdp  = 2e-4;
constexpr double kL2Gdp    = 5e-5;

// ------------------------------------------------------------------------------------------- wide residual

bool residual_case(std::int32_t d, std::int32_t s, std::int32_t t, std::uint32_t seed) {
    const std::string shape = " D=" + std::to_string(d) + " S=" + std::to_string(s) + " T=" + std::to_string(t);
    bool ok              = true;
    const double eps     = 1e-5;
    const float forget   = 0.1F;
    const auto embedding = random_bf16(static_cast<std::size_t>(d) * t, seed, -1.0F, 1.0F);
    const auto streams0  = random_f32(static_cast<std::size_t>(d) * s * t, seed + 1, -3.0F, 3.0F);
    const auto read_l    = random_bf16(s, seed + 2, -3.0F, 3.0F);
    const auto norm      = random_bf16(d, seed + 3, -1.0F, 2.0F);
    const auto write_l   = random_bf16(s, seed + 4, -3.0F, 3.0F);
    const auto ret_l     = random_bf16(s, seed + 5, -4.0F, 4.0F);
    const auto upd_bf16  = random_bf16(static_cast<std::size_t>(d) * t, seed + 6, -2.0F, 2.0F);
    const auto upd_f32   = random_f32(static_cast<std::size_t>(d) * t, seed + 7, -2.0F, 2.0F);

    DeviceBuffer<std::uint16_t> emb_d(embedding), read_d(read_l), norm_d(norm), write_d(write_l), ret_d(ret_l);
    DeviceBuffer<std::uint16_t> ub_d(upd_bf16), out_d(std::vector<std::uint16_t>(static_cast<std::size_t>(d) * t, 0xffff));
    DeviceBuffer<float> uf_d(upd_f32), streams_d(std::vector<float>(streams0.size(), NAN));
    Tensor emb(emb_d.data, DType::BF16, {d, t}), streams(streams_d.data, DType::FP32, {d, s, t});
    Tensor read(read_d.data, DType::BF16, {s}), normt(norm_d.data, DType::BF16, {d});
    Tensor write(write_d.data, DType::BF16, {s}), ret(ret_d.data, DType::BF16, {s});
    Tensor ub(ub_d.data, DType::BF16, {d, t}), uf(uf_d.data, DType::FP32, {d, t}), out(out_d.data, DType::BF16, {d, t});

    // init: every stream is the embedding, exactly.
    ops::nemochonk_wide_init(emb, streams, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    {
        const ref::Vec ideal = ref::wide_init(widen(embedding), d, s, t);
        std::vector<float> want(ideal.begin(), ideal.end());
        ok &= same_bits("wide_init" + shape, streams_d.read(), want);
    }

    // read from arbitrary FP32 streams.
    streams_d.write(streams0);
    ops::nemochonk_wide_read(streams, read, normt, static_cast<float>(eps), out, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    ok &= compare("wide_read" + shape, widen(out_d.read()),
                  ref::wide_read(widen(streams0), widen(read_l), widen(norm), eps, d, s, t), d, kStepBf16, kL2Bf16);
    ok &= same_bits("wide_read leaves the streams" + shape, streams_d.read(), streams0);

    // write a BF16 update, then an FP32 one, into the same streams.
    ref::Vec ideal = widen(streams0);
    ops::nemochonk_wide_write(streams, ub, write, ret, forget, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    ref::wide_write(ideal, widen(upd_bf16), widen(write_l), widen(ret_l), forget, d, s, t);
    ok &= compare("wide_write BF16 update" + shape, widen(streams_d.read()), ideal, d, 4e-6, 1e-6);
    const auto after_bf16 = streams_d.read();
    ideal                 = widen(after_bf16);
    ops::nemochonk_wide_write(streams, uf, write, ret, forget, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    ref::wide_write(ideal, widen(upd_f32), widen(write_l), widen(ret_l), forget, d, s, t);
    ok &= compare("wide_write FP32 update" + shape, widen(streams_d.read()), ideal, d, 4e-6, 1e-6);
    return ok;
}

// ------------------------------------------------------------------------------------------- GDP

constexpr int kH = 24, kDk = 128, kDv = 64, kN = 3, kK = 4;

struct GdpData {
    ref::Dims dims{kH, kDk, kDv, kN, kK};
    std::int64_t cq = dims.cq(), ck = dims.ck(), cv = dims.cv(), c = dims.channels();
    int tokens;
    std::vector<std::uint16_t> q, k, v, wq, wk, wv, decay, beta, a_log, dt_bias, conv0;
    std::vector<float> s0;

    GdpData(int t, std::uint32_t seed) : tokens(t) {
        q       = random_bf16(t * cq, seed, -2.0F, 2.0F);
        k       = random_bf16(t * ck, seed + 1, -2.0F, 2.0F);
        v       = random_bf16(t * cv, seed + 2, -2.0F, 2.0F);
        wq      = random_bf16(cq * kK, seed + 3, -0.6F, 0.6F);
        wk      = random_bf16(ck * kK, seed + 4, -0.6F, 0.6F);
        wv      = random_bf16(cv * kK, seed + 5, -0.6F, 0.6F);
        decay   = random_bf16(static_cast<std::size_t>(t) * kH, seed + 6, -3.0F, 3.0F);
        beta    = random_bf16(static_cast<std::size_t>(t) * kH * kN, seed + 7, -3.0F, 3.0F);
        a_log   = random_bf16(kH, seed + 8, -1.0F, 1.5F);
        dt_bias = random_bf16(kH, seed + 9, -1.0F, 1.0F);
        conv0   = random_bf16((kK - 1) * c, seed + 10, -2.0F, 2.0F);
        s0      = random_f32(static_cast<std::size_t>(kH) * kDv * kDk, seed + 11, -0.5F, 0.5F);
    }

    // The oracle over tokens [t0, t0 + count), continuing `st`.
    ref::Vec oracle(ref::State& st, std::int64_t t0, std::int64_t count) const {
        return ref::gdp(widen(rows(q, cq, t0, count)), widen(rows(k, ck, t0, count)), widen(rows(v, cv, t0, count)),
                        widen(wq), widen(wk), widen(wv), widen(rows(decay, kH, t0, count)),
                        widen(rows(beta, kH * kN, t0, count)), widen(a_log), widen(dt_bias), dims, st, count);
    }
};

// Device copies of the weights and the state; the activations are views made per call.
struct GdpDevice {
    DeviceBuffer<std::uint16_t> wq, wk, wv, a_log, dt_bias, conv;
    DeviceBuffer<float> state;
    Tensor wq_t, wk_t, wv_t, a_log_t, dt_bias_t, conv_t, state_t;

    explicit GdpDevice(const GdpData& g)
        : wq(g.wq), wk(g.wk), wv(g.wv), a_log(g.a_log), dt_bias(g.dt_bias), conv(g.conv0), state(g.s0),
          wq_t(wq.data, DType::BF16, {kK, static_cast<std::int32_t>(g.cq)}),
          wk_t(wk.data, DType::BF16, {kK, static_cast<std::int32_t>(g.ck)}),
          wv_t(wv.data, DType::BF16, {kK, static_cast<std::int32_t>(g.cv)}), a_log_t(a_log.data, DType::BF16, {kH}),
          dt_bias_t(dt_bias.data, DType::BF16, {kH}),
          conv_t(conv.data, DType::BF16, {static_cast<std::int32_t>(g.c), kK - 1}),
          state_t(state.data, DType::FP32, {kDk, kDv, kH}) {}

    void run(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& decay, const Tensor& beta, Tensor& out) {
        ops::NemochonkGdpDims dims; // the model's geometry is the default
        ops::nemochonk_gdp(q, k, v, wq_t, wk_t, wv_t, decay, beta, a_log_t, dt_bias_t, dims, conv_t, state_t, out,
                           nullptr);
    }
};

bool gdp_case() {
    constexpr int kDecode = 6, kPrefill = 37, kTotal = kDecode + kPrefill;
    const GdpData g(kTotal, 100);
    GdpDevice dev(g);
    bool ok = true;

    // ---- decode: T = 1 per call; separate contiguous q/k/v/decay/beta, FP32 out.
    DeviceBuffer<std::uint16_t> q_d(g.q), k_d(g.k), v_d(g.v), decay_d(g.decay), beta_d(g.beta);
    DeviceBuffer<float> step_out(std::vector<float>(kH * kDv, NAN));
    ref::State ost{widen(g.conv0), widen(g.s0)};
    for (int t = 0; t < kDecode; ++t) {
        Tensor q(q_d.data + t * g.cq, DType::BF16, {static_cast<std::int32_t>(g.cq), 1});
        Tensor k(k_d.data + t * g.ck, DType::BF16, {static_cast<std::int32_t>(g.ck), 1});
        Tensor v(v_d.data + t * g.cv, DType::BF16, {static_cast<std::int32_t>(g.cv), 1});
        Tensor decay(decay_d.data + t * kH, DType::BF16, {kH, 1});
        Tensor beta(beta_d.data + t * kH * kN, DType::BF16, {kH * kN, 1});
        Tensor out(step_out.data, DType::FP32, {kH * kDv, 1});
        dev.run(q, k, v, decay, beta, out);
        CHECK_CUDA(cudaDeviceSynchronize());
        ok &= compare("gdp decode step " + std::to_string(t) + " o", widen(step_out.read()), g.oracle(ost, t, 1), kH * kDv,
                      kStepGdp, kL2Gdp);
    }
    ok &= compare("gdp state after decode", widen(dev.state.read()), ost.s, kDv * kDk, kStepGdp, kL2Gdp);
    ok &= conv_state_exact("gdp conv state after decode", dev.conv.read(), ost.conv);
    const auto saved_state = dev.state.read();
    const auto saved_conv  = dev.conv.read();

    // ---- prefill: 37 tokens continuing the decode state; q/k/v slices of one fused [C, T] output and decay/beta
    // slices of one fused [H + H*n, T] output (row strides larger than the rows).
    std::vector<std::uint16_t> fused(static_cast<std::size_t>(g.c) * kPrefill), small((kH + kH * kN) * kPrefill);
    for (int t = 0; t < kPrefill; ++t) {
        const int src = kDecode + t;
        std::copy_n(g.q.begin() + src * g.cq, g.cq, fused.begin() + t * g.c);
        std::copy_n(g.k.begin() + src * g.ck, g.ck, fused.begin() + t * g.c + g.cq);
        std::copy_n(g.v.begin() + src * g.cv, g.cv, fused.begin() + t * g.c + g.cq + g.ck);
        std::copy_n(g.decay.begin() + src * kH, kH, small.begin() + t * (kH + kH * kN));
        std::copy_n(g.beta.begin() + src * kH * kN, kH * kN, small.begin() + t * (kH + kH * kN) + kH);
    }
    DeviceBuffer<std::uint16_t> fused_d(fused), small_d(small);
    const Tensor fused_t(fused_d.data, DType::BF16, {static_cast<std::int32_t>(g.c), kPrefill});
    const Tensor small_t(small_d.data, DType::BF16, {kH + kH * kN, kPrefill});
    const Tensor q  = fused_t.slice(0, 0, static_cast<std::int32_t>(g.cq));
    const Tensor k  = fused_t.slice(0, static_cast<std::int32_t>(g.cq), static_cast<std::int32_t>(g.ck));
    const Tensor v  = fused_t.slice(0, static_cast<std::int32_t>(g.cq + g.ck), static_cast<std::int32_t>(g.cv));
    const Tensor decay = small_t.slice(0, 0, kH);
    const Tensor beta  = small_t.slice(0, kH, kH * kN);

    DeviceBuffer<float> pre_f32(std::vector<float>(static_cast<std::size_t>(kH) * kDv * kPrefill, NAN));
    Tensor out_f32(pre_f32.data, DType::FP32, {kH * kDv, kPrefill});
    dev.run(q, k, v, decay, beta, out_f32);
    CHECK_CUDA(cudaDeviceSynchronize());
    const ref::Vec o_ideal = g.oracle(ost, kDecode, kPrefill);
    ok &= compare("gdp prefill T=37 o (FP32 out)", widen(pre_f32.read()), o_ideal, kH * kDv, kStepGdp, kL2Gdp);
    ok &= compare("gdp state after prefill", widen(dev.state.read()), ost.s, kDv * kDk, kStepGdp, kL2Gdp);
    ok &= conv_state_exact("gdp conv state after prefill", dev.conv.read(), ost.conv);
    const auto state_f32_run = dev.state.read();
    const auto conv_f32_run  = dev.conv.read();

    // ---- the same prefill from the same state with BF16 out: o rounds once, the state is unaffected.
    dev.state.write(saved_state);
    dev.conv.write(saved_conv);
    DeviceBuffer<std::uint16_t> pre_bf16(std::vector<std::uint16_t>(static_cast<std::size_t>(kH) * kDv * kPrefill, 0xffff));
    Tensor out_bf16(pre_bf16.data, DType::BF16, {kH * kDv, kPrefill});
    dev.run(q, k, v, decay, beta, out_bf16);
    CHECK_CUDA(cudaDeviceSynchronize());
    ok &= compare("gdp prefill T=37 o (BF16 out)", widen(pre_bf16.read()), o_ideal, kH * kDv, kStepBf16, kL2Bf16);
    ok &= same_bits("gdp state independent of the out dtype", dev.state.read(), state_f32_run);
    ok &= same_bits("gdp conv state independent of the out dtype", dev.conv.read(), conv_f32_run);

    // ---- the same prefill split 1 + 36 equals the whole call bit for bit (the conv state carries across calls).
    dev.state.write(saved_state);
    dev.conv.write(saved_conv);
    {
        DeviceBuffer<float> split(std::vector<float>(static_cast<std::size_t>(kH) * kDv * kPrefill, NAN));
        Tensor first(split.data, DType::FP32, {kH * kDv, 1});
        Tensor rest(split.data + kH * kDv, DType::FP32, {kH * kDv, kPrefill - 1});
        dev.run(q.slice(1, 0, 1), k.slice(1, 0, 1), v.slice(1, 0, 1), decay.slice(1, 0, 1), beta.slice(1, 0, 1), first);
        dev.run(q.slice(1, 1, kPrefill - 1), k.slice(1, 1, kPrefill - 1), v.slice(1, 1, kPrefill - 1),
                decay.slice(1, 1, kPrefill - 1), beta.slice(1, 1, kPrefill - 1), rest);
        CHECK_CUDA(cudaDeviceSynchronize());
        ok &= same_bits("gdp prefill split 1 + 36 o", split.read(), pre_f32.read());
        ok &= same_bits("gdp prefill split 1 + 36 state", dev.state.read(), state_f32_run);
        ok &= same_bits("gdp prefill split 1 + 36 conv state", dev.conv.read(), conv_f32_run);
    }

    // ---- the gated norm in front of Wo, on the kernel's own o (so it is checked alone): FP32 o with a gate that
    // is a strided slice, then BF16 o in place.
    const int width = kH * kDv;
    const auto gate = random_bf16(static_cast<std::size_t>(width + 64) * kPrefill, 300, -4.0F, 4.0F);
    const auto onorm = random_bf16(width, 301, -1.0F, 2.0F);
    DeviceBuffer<std::uint16_t> gate_d(gate), onorm_d(onorm);
    DeviceBuffer<std::uint16_t> y_d(std::vector<std::uint16_t>(static_cast<std::size_t>(width) * kPrefill, 0xffff));
    const Tensor gate_t = Tensor(gate_d.data, DType::BF16, {width + 64, kPrefill}).slice(0, 0, width);
    const Tensor onorm_t(onorm_d.data, DType::BF16, {width});
    Tensor y_t(y_d.data, DType::BF16, {width, kPrefill});
    std::vector<std::uint16_t> gate_rows(static_cast<std::size_t>(width) * kPrefill);
    for (int t = 0; t < kPrefill; ++t) {
        std::copy_n(gate.begin() + static_cast<std::size_t>(t) * (width + 64), width, gate_rows.begin() + t * width);
    }
    const double eps = 1e-5;
    ops::nemochonk_gdp_gated_norm(out_f32, gate_t, onorm_t, kH, static_cast<float>(eps), y_t, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    ok &= compare("gdp gated norm (FP32 o)", widen(y_d.read()),
                  ref::gated_norm(widen(pre_f32.read()), widen(gate_rows), widen(onorm), kH, kDv, eps, kPrefill), kDv,
                  kStepBf16, kL2Bf16);
    const auto o_bf16 = pre_bf16.read();
    ops::nemochonk_gdp_gated_norm(out_bf16, gate_t, onorm_t, kH, static_cast<float>(eps), out_bf16, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    ok &= compare("gdp gated norm (BF16 o, in place)", widen(pre_bf16.read()),
                  ref::gated_norm(widen(o_bf16), widen(gate_rows), widen(onorm), kH, kDv, eps, kPrefill), kDv,
                  kStepBf16, kL2Bf16);

    // ---- a new sequence: zeroed state, one token.
    ops::nemochonk_gdp_zero_state(dev.conv_t, dev.state_t, nullptr);
    {
        Tensor q0(q_d.data, DType::BF16, {static_cast<std::int32_t>(g.cq), 1});
        Tensor k0(k_d.data, DType::BF16, {static_cast<std::int32_t>(g.ck), 1});
        Tensor v0(v_d.data, DType::BF16, {static_cast<std::int32_t>(g.cv), 1});
        Tensor d0(decay_d.data, DType::BF16, {kH, 1});
        Tensor b0(beta_d.data, DType::BF16, {kH * kN, 1});
        Tensor out(step_out.data, DType::FP32, {kH * kDv, 1});
        dev.run(q0, k0, v0, d0, b0, out);
        CHECK_CUDA(cudaDeviceSynchronize());
        ref::State zero = ref::zero_state(g.dims);
        ok &= compare("gdp first token from a zeroed state o", widen(step_out.read()), g.oracle(zero, 0, 1), kH * kDv,
                      kStepGdp, kL2Gdp);
        ok &= compare("gdp first token from a zeroed state, state", widen(dev.state.read()), zero.s, kDv * kDk, kStepGdp,
                      kL2Gdp);
        ok &= conv_state_exact("gdp first token from a zeroed state, conv state", dev.conv.read(), zero.conv);
    }
    return ok;
}

bool refuses(const char* label, void (*call)()) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        std::printf("ok refuses %s\n", label);
        return true;
    }
    std::fprintf(stderr, "FAIL accepted %s\n", label);
    return false;
}

// Plausible tensors at fake addresses: validation runs before any launch, so nothing is dereferenced.
void gdp_with(const ops::NemochonkGdpDims& dims, std::int32_t conv_rows) {
    auto* p    = reinterpret_cast<void*>(0x1000000);
    const int H = dims.heads, dk = dims.key_dim, dv = dims.value_dim, n = dims.householder, K = dims.conv_kernel;
    auto at = [&](std::size_t mb) { return static_cast<void*>(static_cast<char*>(p) + (mb << 20)); };
    Tensor q(at(0), DType::BF16, {H * dk, 1}), k(at(1), DType::BF16, {H * n * dk, 1}), v(at(2), DType::BF16, {H * n * dv, 1});
    Tensor wq(at(3), DType::BF16, {K, H * dk}), wk(at(4), DType::BF16, {K, H * n * dk}), wv(at(5), DType::BF16, {K, H * n * dv});
    Tensor decay(at(6), DType::BF16, {H, 1}), beta(at(7), DType::BF16, {H * n, 1});
    Tensor a(at(8), DType::BF16, {H}), b(at(9), DType::BF16, {H});
    Tensor conv(at(10), DType::BF16, {conv_rows, K - 1});
    Tensor state(at(20), DType::FP32, {dk, dv, H}), out(at(30), DType::FP32, {H * dv, 1});
    ops::nemochonk_gdp(q, k, v, wq, wk, wv, decay, beta, a, b, dims, conv, state, out, nullptr);
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    bool ok = true;
    ok &= residual_case(3072, 3, 5, 10); // the model
    ok &= residual_case(3072, 3, 1, 11); // decode
    ok &= residual_case(1000, 4, 3, 12); // D not a multiple of the block, other S
    ok &= residual_case(16384, 1, 2, 13); // the widest row, one stream
    ok &= gdp_case();

    ok &= refuses("nemochonk_gdp with dk = 100", [] {
        ops::NemochonkGdpDims d;
        d.key_dim = 100;
        gdp_with(d, 1);
    });
    ok &= refuses("nemochonk_gdp with n = 5", [] {
        ops::NemochonkGdpDims d;
        d.householder = 5;
        gdp_with(d, 1);
    });
    ok &= refuses("nemochonk_gdp with a conv state of the wrong width", [] {
        ops::NemochonkGdpDims d;
        gdp_with(d, static_cast<std::int32_t>(ops::nemochonk_gdp_conv_channels(d)) - 1);
    });
    ok &= refuses("nemochonk_gdp_gated_norm with heads not dividing the rows", [] {
        Tensor o(reinterpret_cast<void*>(0x1000000), DType::FP32, {1536, 1});
        Tensor g(reinterpret_cast<void*>(0x2000000), DType::BF16, {1536, 1});
        Tensor w(reinterpret_cast<void*>(0x3000000), DType::BF16, {1536});
        Tensor y(reinterpret_cast<void*>(0x4000000), DType::BF16, {1536, 1});
        ops::nemochonk_gdp_gated_norm(o, g, w, 25, 1e-5F, y, nullptr);
    });
    ok &= refuses("nemochonk_wide_read with 17 streams", [] {
        Tensor s(reinterpret_cast<void*>(0x1000000), DType::FP32, {64, 17, 1});
        Tensor l(reinterpret_cast<void*>(0x2000000), DType::BF16, {17});
        Tensor w(reinterpret_cast<void*>(0x3000000), DType::BF16, {64});
        Tensor o(reinterpret_cast<void*>(0x4000000), DType::BF16, {64, 1});
        ops::nemochonk_wide_read(s, l, w, 1e-5F, o, nullptr);
    });
    std::printf(ok ? "PASS\n" : "FAILED\n");
    return ok ? 0 : 1;
}
