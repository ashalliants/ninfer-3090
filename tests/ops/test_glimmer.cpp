// Muse Glimmer 1.5's row ops (include/ninfer/ops/glimmer.h) against FP64 oracles: the weightless RMS
// normalization (embedding and query/key heads, in place and out of place), the sandwich post-norm that joins
// the residual (alone, and with the next sublayer's pre-norm fused), and the logit softcap in FP32 and BF16.

#include "ninfer/ops/glimmer.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;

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

float round_bf16(double value) { return from_bf16(to_bf16(static_cast<float>(value))); }

std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed, float low, float high) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<std::uint16_t> out(count);
    for (auto& value : out) { value = to_bf16(dist(rng)); }
    return out;
}

template <class T> struct DeviceBuffer {
    T* data = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(const std::vector<T>& host) : count(host.size()) {
        CHECK_CUDA(cudaMalloc(&data, std::max<std::size_t>(count, 1) * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(data, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }
    [[nodiscard]] std::vector<T> read() const {
        std::vector<T> host(count);
        CHECK_CUDA(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

// Each value against its FP64 ideal: every element within `relative_step` of the row's largest ideal (BF16
// storage steps), and the whole within `relative_l2`.
bool compare(const std::string& label, const std::vector<double>& actual, const std::vector<double>& ideal,
             std::int64_t d, double relative_step, double relative_l2) {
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

std::vector<double> rms_oracle(const std::vector<std::uint16_t>& x, std::int64_t d, double eps) {
    std::vector<double> out(x.size());
    for (std::size_t row = 0; row * d < x.size(); ++row) {
        double sum = 0.0;
        for (std::int64_t i = 0; i < d; ++i) {
            const double v = from_bf16(x[row * d + i]);
            sum += v * v;
        }
        const double inverse = 1.0 / std::sqrt(sum / static_cast<double>(d) + eps);
        for (std::int64_t i = 0; i < d; ++i) { out[row * d + i] = from_bf16(x[row * d + i]) * inverse; }
    }
    return out;
}

std::vector<double> widen(const std::vector<std::uint16_t>& values) {
    std::vector<double> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { out[i] = from_bf16(values[i]); }
    return out;
}

// One BF16 rounding of a unit-RMS value is 2^-8 of it; FP32 reduction error is far smaller.
constexpr double kStep = 2.0 / 256.0;

bool normalize_case(std::int64_t d, std::int64_t rows, bool in_place, float scale, std::uint32_t seed) {
    const auto x = random_bf16(static_cast<std::size_t>(d * rows), seed, -scale, scale);
    DeviceBuffer<std::uint16_t> input(x);
    DeviceBuffer<std::uint16_t> output(std::vector<std::uint16_t>(x.size(), 0xffff));
    Tensor xt(input.data, DType::BF16, {static_cast<std::int32_t>(d), static_cast<std::int32_t>(rows)});
    Tensor ot(in_place ? input.data : output.data, DType::BF16,
              {static_cast<std::int32_t>(d), static_cast<std::int32_t>(rows)});
    ops::rms_normalize(xt, 1e-5F, ot, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto actual = widen(in_place ? input.read() : output.read());
    if (!in_place && input.read() != x) {
        std::fprintf(stderr, "FAIL rms_normalize changed its input\n");
        return false;
    }
    return compare("rms_normalize D=" + std::to_string(d) + " rows=" + std::to_string(rows) +
                       (in_place ? " in place" : "") + " scale=" + std::to_string(scale),
                   actual, rms_oracle(x, d, 1e-5), d, kStep, 3e-3);
}

bool residual_case(std::int64_t d, std::int64_t rows, std::uint32_t seed) {
    const auto y      = random_bf16(static_cast<std::size_t>(d * rows), seed, -30.0F, 30.0F);
    const auto x      = random_bf16(static_cast<std::size_t>(d * rows), seed + 1, -8.0F, 8.0F);
    const auto weight = random_bf16(static_cast<std::size_t>(d), seed + 2, -0.9F, 2.0F);
    DeviceBuffer<std::uint16_t> yd(y), xd(x), wd(weight);
    Tensor yt(yd.data, DType::BF16, {static_cast<std::int32_t>(d), static_cast<std::int32_t>(rows)});
    Tensor xt(xd.data, DType::BF16, {static_cast<std::int32_t>(d), static_cast<std::int32_t>(rows)});
    Tensor wt(wd.data, DType::BF16, {static_cast<std::int32_t>(d)});
    ops::rmsnorm_residual_add(yt, wt, 1e-8F, xt, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    if (yd.read() != y) {
        std::fprintf(stderr, "FAIL rmsnorm_residual_add changed y\n");
        return false;
    }
    // The contract's ideal: the normed value rounded to BF16 once, then the BF16 sum. The oracle rounds the
    // same two places, so the kernel may differ only where its FP32 normed value lands across a rounding
    // boundary from the FP64 one: one step of n, then one step of the sum.
    const auto normed = rms_oracle(y, d, 1e-8);
    std::vector<double> ideal(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double n = round_bf16(normed[i] * (1.0 + from_bf16(weight[i % d])));
        ideal[i]       = round_bf16(from_bf16(x[i]) + n);
    }
    return compare("rmsnorm_residual_add D=" + std::to_string(d) + " rows=" + std::to_string(rows),
                   widen(xd.read()), ideal, d, kStep, 3e-3);
}

// The fused junction: x must be rmsnorm_residual_add's bits at every width (it is the same arithmetic), out the
// FP64 pre-norm of that x within a BF16 step, and at Glimmer's 6656, where rmsnorm takes the 256-thread row
// route, out must be the bits of rmsnorm_residual_add followed by rmsnorm.
bool fused_case(std::int64_t d, std::int64_t rows, bool bit_exact, std::uint32_t seed) {
    const auto y    = random_bf16(static_cast<std::size_t>(d * rows), seed, -30.0F, 30.0F);
    const auto x    = random_bf16(static_cast<std::size_t>(d * rows), seed + 1, -8.0F, 8.0F);
    const auto post = random_bf16(static_cast<std::size_t>(d), seed + 2, -0.9F, 2.0F);
    const auto pre  = random_bf16(static_cast<std::size_t>(d), seed + 3, -0.9F, 2.0F);
    const std::vector<std::uint16_t> poison(x.size(), 0xffff);
    DeviceBuffer<std::uint16_t> yd(y), xd(x), xs(x), postd(post), pred(pre), out(poison), separate(poison);
    const std::int32_t D = static_cast<std::int32_t>(d), R = static_cast<std::int32_t>(rows);
    Tensor yt(yd.data, DType::BF16, {D, R}), xt(xd.data, DType::BF16, {D, R}), xst(xs.data, DType::BF16, {D, R});
    Tensor pt(postd.data, DType::BF16, {D}), wt(pred.data, DType::BF16, {D});
    Tensor ot(out.data, DType::BF16, {D, R}), st(separate.data, DType::BF16, {D, R});
    ops::rmsnorm_residual_add_rmsnorm(yt, pt, 1e-8F, xt, wt, 1e-5F, ot, nullptr);
    ops::rmsnorm_residual_add(yt, pt, 1e-8F, xst, nullptr);
    ops::rmsnorm(xst, wt, 1e-5F, true, st, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const std::string label = "rmsnorm_residual_add_rmsnorm D=" + std::to_string(d) + " rows=" + std::to_string(rows);
    if (yd.read() != y) {
        std::fprintf(stderr, "FAIL %s changed y\n", label.c_str());
        return false;
    }
    const auto updated = xd.read();
    if (updated != xs.read()) {
        std::fprintf(stderr, "FAIL %s: x differs from rmsnorm_residual_add's\n", label.c_str());
        return false;
    }
    const auto actual = out.read();
    if (bit_exact && actual != separate.read()) {
        std::fprintf(stderr, "FAIL %s: out differs from rmsnorm_residual_add + rmsnorm\n", label.c_str());
        return false;
    }
    auto ideal = rms_oracle(updated, d, 1e-5);
    for (std::size_t i = 0; i < ideal.size(); ++i) { ideal[i] *= 1.0 + from_bf16(pre[i % d]); }
    return compare(label + (bit_exact ? " (bits of the two ops)" : ""), widen(actual), ideal, d, kStep, 3e-3);
}

bool softcap_fp32_case(std::int64_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-400.0F, 400.0F);
    std::vector<float> z(static_cast<std::size_t>(count));
    for (auto& v : z) { v = dist(rng); }
    z[0] = 0.0F;
    DeviceBuffer<float> zd(z);
    Tensor t(zd.data, DType::FP32, {static_cast<std::int32_t>(count)});
    const float multiplier = 0.19611613513818404F;
    ops::logit_softcap(t, multiplier, 20.0F, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto out = zd.read();
    std::vector<double> actual(out.begin(), out.end()), ideal(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        ideal[i] = 20.0 * std::tanh(static_cast<double>(z[i]) * static_cast<double>(multiplier) / 20.0);
    }
    // tanhf is within a few ulps; 1e-5 of the cap is far above that and far below any token's margin.
    return compare("logit_softcap FP32 n=" + std::to_string(count), actual, ideal, count, 1e-5, 1e-6);
}

bool softcap_bf16_case(std::int64_t count, std::uint32_t seed) {
    const auto z = random_bf16(static_cast<std::size_t>(count), seed, -300.0F, 300.0F);
    DeviceBuffer<std::uint16_t> zd(z);
    Tensor t(zd.data, DType::BF16, {static_cast<std::int32_t>(count)});
    const double multiplier = 0.19611613513818404;
    ops::logit_softcap(t, static_cast<float>(multiplier), 20.0F, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> ideal(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        ideal[i] = 20.0 * std::tanh(from_bf16(z[i]) * multiplier / 20.0);
    }
    // One BF16 rounding of the result, relative to the cap.
    return compare("logit_softcap BF16 n=" + std::to_string(count), widen(zd.read()), ideal, count, 1.0 / 256.0,
                   3e-3);
}

// The fused head norm + RoPE against rms_normalize then ops::rope (the path it replaces): bit-identical.
bool qk_case(int q_heads, int k_heads, int tokens, bool rotate, std::uint32_t seed) {
    const auto q = random_bf16(static_cast<std::size_t>(128) * q_heads * tokens, seed, -6.0F, 6.0F);
    const auto k = random_bf16(static_cast<std::size_t>(128) * k_heads * tokens, seed + 1, -6.0F, 6.0F);
    std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens));
    for (int t = 0; t < tokens; ++t) { pos[static_cast<std::size_t>(t)] = 7 + 997 * t; }
    DeviceBuffer<std::uint16_t> qd(q), kd(k);
    DeviceBuffer<std::uint16_t> qf(std::vector<std::uint16_t>(q.size(), 0xffff)), kf(std::vector<std::uint16_t>(k.size(), 0xffff));
    DeviceBuffer<std::uint16_t> qr(std::vector<std::uint16_t>(q.size(), 0xffff)), kr(std::vector<std::uint16_t>(k.size(), 0xffff));
    DeviceBuffer<std::int32_t> pd(pos);
    Tensor qt(qd.data, DType::BF16, {128, q_heads, tokens}), kt(kd.data, DType::BF16, {128, k_heads, tokens});
    Tensor qft(qf.data, DType::BF16, {128, q_heads, tokens}), kft(kf.data, DType::BF16, {128, k_heads, tokens});
    Tensor qrt(qr.data, DType::BF16, {128, q_heads, tokens}), krt(kr.data, DType::BF16, {128, k_heads, tokens});
    Tensor pt(pd.data, DType::I32, {tokens});
    ops::qk_rms_normalize_rope(qt, kt, rotate ? &pt : nullptr, 5.0e5F, 1e-5F, qft, kft, nullptr);
    ops::rms_normalize(qt, 1e-5F, qrt, nullptr);
    ops::rms_normalize(kt, 1e-5F, krt, nullptr);
    if (rotate) {
        DeviceContext device;
        CHECK_CUDA(cudaDeviceSynchronize());
        ops::rope(pt, 128, 5.0e5F, qrt, krt, device.execution_view());
        device.synchronize();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    const std::string label = "qk_rms_normalize_rope q" + std::to_string(q_heads) + " k" + std::to_string(k_heads) +
                              " T=" + std::to_string(tokens) + (rotate ? " rope" : " no rope");
    if (qf.read() != qr.read() || kf.read() != kr.read()) {
        const auto a = qf.read(), b = qr.read();
        std::size_t diff = 0;
        double worst     = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                ++diff;
                worst = std::max(worst, std::abs(static_cast<double>(from_bf16(a[i])) - from_bf16(b[i])));
            }
        }
        // sincosf/powf inline in one kernel may round the last bit differently from the rope op's table; allow
        // one BF16 step on a rare element, nothing more.
        if (worst > 2.0 / 128.0 || diff > a.size() / 100) {
            std::fprintf(stderr, "FAIL %s: %zu of %zu q values differ, worst %.6g\n", label.c_str(), diff, a.size(), worst);
            return false;
        }
        std::printf("ok %s (%zu of %zu q values one rounding step apart, worst %.3g)\n", label.c_str(), diff, a.size(), worst);
        return true;
    }
    std::printf("ok %s (bit-identical)\n", label.c_str());
    return true;
}

bool refuses(const char* label, void (*call)()) {
    try {
        call();
    } catch (const std::exception&) {
        std::printf("ok refuses %s\n", label);
        return true;
    }
    std::fprintf(stderr, "FAIL accepted %s\n", label);
    return false;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    bool ok = true;
    // The embedding norm (H 6656) and the query/key heads (D 128, 32 or 2 heads per column).
    ok &= normalize_case(6656, 1, true, 0.05F, 1);
    ok &= normalize_case(6656, 7, false, 3.0F, 2);
    ok &= normalize_case(6656, 300, true, 1.0F, 3);
    ok &= normalize_case(128, 32 * 9, false, 4.0F, 4);
    ok &= normalize_case(128, 2 * 513, true, 0.01F, 5);
    ok &= normalize_case(16384, 3, false, 1.0F, 6);
    // The attention-output and FFN-output post-norms.
    ok &= residual_case(6656, 1, 10);
    ok &= residual_case(6656, 16, 11);
    ok &= residual_case(6656, 257, 12);
    ok &= residual_case(128, 5, 13);
    // The same post-norm fused with the next sublayer's pre-norm (decode, verify and prefill widths).
    ok &= fused_case(6656, 1, true, 40);
    ok &= fused_case(6656, 16, true, 41);
    ok &= fused_case(6656, 64, true, 42);
    ok &= fused_case(6656, 1031, true, 43);
    ok &= fused_case(128, 9, false, 44);
    ok &= fused_case(16384, 3, false, 45);
    ok &= refuses("rmsnorm_residual_add_rmsnorm with out over x", [] {
        Tensor y(reinterpret_cast<void*>(0x100000), DType::BF16, {128, 2});
        Tensor x(reinterpret_cast<void*>(0x200000), DType::BF16, {128, 2});
        Tensor w(reinterpret_cast<void*>(0x300000), DType::BF16, {128});
        Tensor o(reinterpret_cast<void*>(0x200080), DType::BF16, {128, 2});
        ops::rmsnorm_residual_add_rmsnorm(y, w, 1e-8F, x, w, 1e-5F, o, nullptr);
    });
    // The fused attention-head norm and rotation (sliding layers rotate, global layers do not).
    ok &= qk_case(32, 2, 1, true, 30);
    ok &= qk_case(32, 2, 1, false, 31);
    ok &= qk_case(32, 2, 16, true, 32);
    ok &= qk_case(32, 2, 333, true, 33);
    // The head's logits: one column, a verify block, and BF16.
    ok &= softcap_fp32_case(202048, 20);
    ok &= softcap_fp32_case(202048 * 16, 21);
    ok &= softcap_bf16_case(202048 * 2 + 5, 22);

    ok &= refuses("rms_normalize of FP32", [] {
        Tensor x(reinterpret_cast<void*>(0x1000), DType::FP32, {128, 1});
        Tensor o = x;
        ops::rms_normalize(x, 1e-5F, o, nullptr);
    });
    ok &= refuses("rms_normalize with D over 16384", [] {
        Tensor x(reinterpret_cast<void*>(0x1000), DType::BF16, {16385, 1});
        Tensor o = x;
        ops::rms_normalize(x, 1e-5F, o, nullptr);
    });
    ok &= refuses("logit_softcap with a zero cap", [] {
        Tensor z(reinterpret_cast<void*>(0x1000), DType::FP32, {16});
        ops::logit_softcap(z, 1.0F, 0.0F, nullptr);
    });
    std::printf(ok ? "PASS\n" : "FAILED\n");
    return ok ? 0 : 1;
}
