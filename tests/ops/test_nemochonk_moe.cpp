// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// NemoChonk's latent MoE Ops (include/ninfer/ops/nemochonk_moe.h) against the FP64 oracles of
// tests/ops/nemochonk_moe_ref.h (themselves checked against the Python reference by
// ninfer_nemochonk_moe_reference_test), at the model's shapes: 512 experts, top 10, L = 768, I = 4096.
//
//   * nemochonk_mxfp8_fake_quant, BF16 and FP32, bit-exact (edge groups included);
//   * nemochonk_relu2_clamp, BF16 and FP32;
//   * nemochonk_moe_route at E = 512, T = 7, and its tie-break;
//   * nemochonk_mxfp4_experts at T = 1 (the single-pair path) and T = 2, 3, 4, 7, 8, 40 and 2048 (the grouped
//     path: tokens sharing experts, an expert with more than one 32-pair tile, a repeated slot, a prefill chunk),
//     act_mxfp8 on and off, against the oracle; every token of a grouped run bit-identical to the same token run
//     alone (T = 1); records in mapped pinned host memory bit-identical to device copies;
//   * nemochonk_stage_misses: routed RAM records staged up to the capacity (their bytes copied, the rest of the table
//     unchanged, ignored ids skipped), the same again under a CUDA graph.
//   * nemochonk_cache_experts: a sequence of steps over three banks against a host replay of its policy (which records
//     are in frames, the table, the counters), every frame's bytes equal to its record's home, eager and as graphs.
//
// Only the routed experts' records are allocated (the bank's other record_ptrs entries are null), as an
// expert-offloading caller would do; the Op reads only the records its slots name.

#include "ninfer/ops/nemochonk_moe.h"

#include "core/arena.h"
#include "core/weight_view.h"
#include "ops/mxfp4_decode.h"
#include "ops/nemochonk_moe_ref.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
namespace ref = ninfer::test::nemochonk_moe_ref;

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

constexpr int kE = 512, kTopK = 10, kL = 768, kI = 4096;
constexpr float kClamp = 16.0f, kRoutedScale = 3.16f;

int failures = 0;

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

template <class T> struct DeviceBuffer {
    T* data           = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n) {
        CHECK_CUDA(cudaMalloc(&data, std::max<std::size_t>(count, 1) * sizeof(T)));
        CHECK_CUDA(cudaMemset(data, 0, std::max<std::size_t>(count, 1) * sizeof(T)));
    }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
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

void report(const std::string& label, bool ok, const std::string& detail) {
    std::printf("%s %s: %s\n", ok ? "PASS" : "FAIL", label.c_str(), detail.c_str());
    failures += ok ? 0 : 1;
}

// Relative L2 error and the largest error relative to the largest ideal magnitude.
void compare(const std::string& label, const std::vector<double>& actual, const std::vector<double>& ideal,
             double max_relative_l2, double max_relative_element) {
    double err2 = 0, ref2 = 0, max_err = 0, max_ref = 0;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < ideal.size(); ++i) {
        const double e = actual[i] - ideal[i];
        err2 += e * e;
        ref2 += ideal[i] * ideal[i];
        max_ref = std::max(max_ref, std::abs(ideal[i]));
        if (!(std::abs(e) <= max_err)) {
            max_err = std::abs(e);
            worst   = i;
        }
    }
    const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-300));
    const double rel_el = max_err / std::max(max_ref, 1e-300);
    char detail[256];
    std::snprintf(detail, sizeof(detail), "rel L2 %.3g (<= %.3g), max |err| / max |ideal| %.3g (<= %.3g) at %zu: %.9g vs %.9g",
                  rel_l2, max_relative_l2, rel_el, max_relative_element, worst, actual[worst], ideal[worst]);
    report(label, std::isfinite(rel_l2) && rel_l2 <= max_relative_l2 && rel_el <= max_relative_element, detail);
}

// ------------------------------------------------------------------------------------------------ elementwise

std::vector<float> edge_values(std::mt19937& rng, std::size_t groups) {
    std::normal_distribution<float> normal(0.0f, 3.0f);
    std::vector<float> x(groups * 32);
    for (auto& v : x) { v = normal(rng); }
    const float tiny = std::ldexp(1.0f, -149);
    const std::vector<std::vector<float>> edge = {
        {0.0f, -0.0f},                                     // amax 0
        {448.0f, -448.0f, 447.0f, 1.0f, -3.0f},            // scale exactly 1
        {449.0f, 1.0f, 2.0f, -7.0f, 0.25f},                // scale 2
        {448.0f, 1.0625f, 1.1875f, -1.0625f, 1.3125f, 0.0009765625f, 0.0029296875f},  // E4M3 ties
        {3.0e38f, -1.0e38f, 1.0f, 2.0e37f, 1.0e30f},      // scale 2^120
        {tiny, 3 * tiny, 1.0e-40f, -2.0e-39f, 1.17549435e-38f},  // subnormals
    };
    for (std::size_t g = 0; g < edge.size() && g < groups; ++g) {
        std::fill(x.begin() + g * 32, x.begin() + (g + 1) * 32, 0.0f);
        std::copy(edge[g].begin(), edge[g].end(), x.begin() + g * 32);
    }
    return x;
}

bool same_bits(double a, double b) { return a == b && std::signbit(a) == std::signbit(b); }

void test_mxfp8() {
    std::mt19937 rng(11);
    constexpr int D = 3072, T = 5;
    const std::vector<float> x = edge_values(rng, static_cast<std::size_t>(D) * T / 32);
    const std::vector<double> ideal = ref::mxfp8_fake_quant(std::vector<double>(x.begin(), x.end()));

    // FP32 in, FP32 out.
    DeviceBuffer<float> dx(x), dy(x.size());
    Tensor tx(dx.data, DType::FP32, {D, T}), ty(dy.data, DType::FP32, {D, T});
    ops::nemochonk_mxfp8_fake_quant(tx, ty, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> y = dy.read();
    std::size_t bad = 0, first = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        if (!same_bits(y[i], ideal[i]) && bad++ == 0) { first = i; }
    }
    report("mxfp8_fake_quant fp32", bad == 0,
           bad ? "first mismatch at " + std::to_string(first) + ": " + std::to_string(y[first]) + " vs " +
                     std::to_string(ideal[first])
               : "bit-exact (" + std::to_string(y.size()) + " values)");

    // BF16 in, BF16 out, in place: the BF16 values of x (the subnormal and huge groups round to BF16 first).
    std::vector<std::uint16_t> xb(x.size());
    std::vector<double> xbd(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        xb[i]  = to_bf16(x[i]);
        xbd[i] = from_bf16(xb[i]);
    }
    const std::vector<double> ideal_b = ref::mxfp8_fake_quant(xbd);
    DeviceBuffer<std::uint16_t> dxb(xb);
    Tensor tb(dxb.data, DType::BF16, {D, T});
    ops::nemochonk_mxfp8_fake_quant(tb, tb, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const std::vector<std::uint16_t> yb = dxb.read();
    bad = 0;
    for (std::size_t i = 0; i < yb.size(); ++i) {
        if (!same_bits(from_bf16(yb[i]), ideal_b[i]) && bad++ == 0) { first = i; }
    }
    report("mxfp8_fake_quant bf16 in place", bad == 0,
           bad ? "first mismatch at " + std::to_string(first) : "bit-exact (" + std::to_string(yb.size()) + " values)");
}

void test_relu2() {
    std::vector<float> x;
    for (int i = -400; i <= 400; ++i) { x.push_back(static_cast<float>(i) * 0.125f); }  // [-50, 50]
    for (const float v : {-1e4f, -0.0f, 1e-20f, 1e-3f, 1e4f, 3e38f}) { x.push_back(v); }
    while (x.size() % 32) { x.push_back(0.5f); }
    const int n = static_cast<int>(x.size());
    std::vector<double> ideal(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) { ideal[i] = ref::clamped_relu2(x[i], kClamp); }

    DeviceBuffer<float> dx(x), dy(x.size());
    Tensor tx(dx.data, DType::FP32, {n}), ty(dy.data, DType::FP32, {n});
    ops::nemochonk_relu2_clamp(tx, kClamp, ty, nullptr);
    DeviceBuffer<std::uint16_t> db(x.size());
    Tensor tb(db.data, DType::BF16, {n});
    ops::nemochonk_relu2_clamp(tx, kClamp, tb, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const std::vector<float> y = dy.read();
    const std::vector<std::uint16_t> yb = db.read();
    // FP32: x / c, tanhf (CUDA: 2 ulp), c * t and the square each round once: |err| <= 8 ulp of the result.
    // BF16 output: that plus one BF16 rounding (7 explicit mantissa bits: half a step is up to 2^-8 relative).
    double worst32 = 0, worst16 = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double scale = std::max(std::abs(ideal[i]), 1e-30);
        worst32            = std::max(worst32, std::abs(y[i] - ideal[i]) / scale);
        worst16            = std::max(worst16, std::abs(from_bf16(yb[i]) - ideal[i]) / scale);
    }
    report("relu2_clamp fp32", worst32 <= 8 * 0x1p-24, "max relative error " + std::to_string(worst32));
    report("relu2_clamp fp32 -> bf16", worst16 <= 0x1p-8 + 8 * 0x1p-24, "max relative error " + std::to_string(worst16));
}

// ------------------------------------------------------------------------------------------------ router

struct Routing {
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

Routing run_route(const std::vector<float>& logits, const std::vector<float>& bias, int experts, int tokens,
                  int top_k) {
    DeviceBuffer<float> dl(logits), db(bias), dw(static_cast<std::size_t>(top_k) * tokens);
    DeviceBuffer<std::int32_t> di(static_cast<std::size_t>(top_k) * tokens);
    Tensor tl(dl.data, DType::FP32, {experts, tokens}), tb(db.data, DType::FP32, {experts});
    Tensor ti(di.data, DType::I32, {top_k, tokens}), tw(dw.data, DType::FP32, {top_k, tokens});
    ops::nemochonk_moe_route(tl, tb, top_k, kRoutedScale, ti, tw, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    return {di.read(), dw.read()};
}

std::vector<float> random_logits(std::mt19937& rng, int tokens) {
    std::normal_distribution<float> normal(0.0f, 2.0f);
    std::vector<float> logits(static_cast<std::size_t>(kE) * tokens);
    for (auto& v : logits) { v = normal(rng); }
    return logits;
}

std::vector<float> random_bias(std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0f, 0.05f);
    std::vector<float> bias(kE);
    for (auto& v : bias) { v = normal(rng); }
    return bias;
}

void test_route_tokens(std::uint32_t seed, int T) {
    std::mt19937 rng(seed);
    const std::vector<float> logits = random_logits(rng, T), bias = random_bias(rng);
    const Routing got = run_route(logits, bias, kE, T, kTopK);
    const ref::Route want = ref::moe_route(std::vector<double>(logits.begin(), logits.end()),
                                           std::vector<double>(bias.begin(), bias.end()), kE, T, kTopK, kRoutedScale);
    // The GPU's sigmoid is FP32 (expf); a slot whose key is within 1e-6 of the next candidate's may legitimately
    // order differently, so ids are compared only for tokens whose top_k + 1 keys are 1e-6 apart.
    int compared = 0, id_mismatch = 0;
    double worst_w = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> keys(kE);
        for (int e = 0; e < kE; ++e) { keys[e] = ref::sigmoid(logits[t * kE + e]) + bias[e]; }
        std::vector<double> sorted = keys;
        std::sort(sorted.begin(), sorted.end(), std::greater<>());
        bool separated = true;
        for (int j = 0; j < kTopK; ++j) { separated = separated && sorted[j] - sorted[j + 1] > 1e-6; }
        if (!separated) { continue; }
        ++compared;
        for (int j = 0; j < kTopK; ++j) {
            const std::size_t s = static_cast<std::size_t>(t) * kTopK + j;
            id_mismatch += got.ids[s] != want.ids[s];
            worst_w = std::max(worst_w, std::abs(got.weights[s] - want.weights[s]) / want.weights[s]);
        }
    }
    // Weights: an FP32 sigmoid (a few ulp), an FP32 sum of 10 and a division: well under 1e-5 relative.
    report("moe_route E=512 top10 T=" + std::to_string(T), compared >= T * 5 / 7 && id_mismatch == 0 && worst_w <= 1e-5,
           std::to_string(compared) + " tokens compared, " + std::to_string(id_mismatch) +
               " id mismatches, max relative weight error " + std::to_string(worst_w));
}

void test_route() {
    test_route_tokens(21, 7);
    test_route_tokens(46, 2048);  // a prefill chunk: every token's ids, not just a decode step's

    // Finite but very negative logits: FP32 sigmoid is 0 below about -88.7 and subnormal down to there, so every
    // selected s may be 0 (token 0: logits in [-120, -95]) or subnormal (token 1: [-100, -86]). The bias alone picks
    // the experts (it dwarfs any such s, in the FP64 oracle too); the weights must be the oracle's, not NaN.
    {
        std::mt19937 low_rng(47);
        constexpr int T = 2;
        std::vector<float> low(static_cast<std::size_t>(kE) * T);
        for (int t = 0; t < T; ++t) {
            std::uniform_real_distribution<float> dist(t == 0 ? -120.0f : -100.0f, t == 0 ? -95.0f : -86.0f);
            for (int e = 0; e < kE; ++e) { low[static_cast<std::size_t>(t) * kE + e] = dist(low_rng); }
        }
        const std::vector<float> low_bias = random_bias(low_rng);
        const Routing got = run_route(low, low_bias, kE, T, kTopK);
        const ref::Route want = ref::moe_route(std::vector<double>(low.begin(), low.end()),
                                               std::vector<double>(low_bias.begin(), low_bias.end()), kE, T, kTopK,
                                               kRoutedScale);
        int id_mismatch = 0;
        double worst_w = 0;
        bool finite = true;
        for (std::size_t s = 0; s < got.ids.size(); ++s) {
            id_mismatch += got.ids[s] != want.ids[s];
            finite = finite && std::isfinite(got.weights[s]);
            worst_w = std::max(worst_w, std::abs(got.weights[s] - want.weights[s]) / want.weights[s]);
        }
        // NaN compares false, so a NaN weight fails `finite` rather than slipping past worst_w.
        report("moe_route logits below -86 (sigmoid 0 or subnormal)", finite && id_mismatch == 0 && worst_w <= 1e-5,
               std::to_string(id_mismatch) + " id mismatches, max relative weight error " + std::to_string(worst_w));
    }

    // Exact ties: equal logits and zero bias give equal keys; the lower ids must win, in order.
    std::vector<float> tie_logits(kE, -4.0f), zero_bias(kE, 0.0f);
    for (const int e : {7, 100, 300}) { tie_logits[e] = 2.0f; }
    for (const int e : {3, 50, 51, 200, 400, 511, 9, 10}) { tie_logits[e] = 1.0f; }
    const Routing tie = run_route(tie_logits, zero_bias, kE, 1, kTopK);
    const std::vector<std::int32_t> expected = {7, 100, 300, 3, 9, 10, 50, 51, 200, 400};
    bool weights_ok = true;
    for (int j = 0; j < kTopK; ++j) { weights_ok = weights_ok && std::abs(tie.weights[j] - (j < 3 ? tie.weights[0] : tie.weights[3])) == 0; }
    report("moe_route ties go to the lower id", tie.ids == expected && weights_ok, "ids 7 100 300 3 9 10 50 51 200 400");
}

// ------------------------------------------------------------------------------------------------ experts

struct Bank {
    WeightGeometry geometry;
    ops::NemochonkMxfp4RecordGeometry parts;
    std::map<int, ref::ExpertBytes> experts;  // only the routed ones
};

// The record of one expert, laid out as storage-layouts.md Section 8 (zero gaps).
std::vector<std::uint8_t> record_bytes(const Bank& bank, const ref::ExpertBytes& b) {
    std::vector<std::uint8_t> r(bank.geometry.record_stride, 0);
    std::copy(b.up_codes.begin(), b.up_codes.end(), r.begin() + static_cast<std::ptrdiff_t>(bank.parts.up_code_offset));
    std::copy(b.up_scales.begin(), b.up_scales.end(), r.begin() + static_cast<std::ptrdiff_t>(bank.parts.up_scale_offset));
    std::copy(b.down_codes.begin(), b.down_codes.end(), r.begin() + static_cast<std::ptrdiff_t>(bank.parts.down_code_offset));
    std::copy(b.down_scales.begin(), b.down_scales.end(),
              r.begin() + static_cast<std::ptrdiff_t>(bank.parts.down_scale_offset));
    return r;
}

Bank make_bank(const std::vector<std::int32_t>& ids, std::uint64_t seed, int scale_lo, int scale_span) {
    Bank bank;
    const std::uint64_t shape[3] = {kE, kL, kI};
    bank.geometry = weight_geometry(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, shape);
    bank.parts    = ops::nemochonk_mxfp4_record_geometry(bank.geometry);
    for (const int id : ids) {
        if (bank.experts.count(id)) { continue; }
        ref::SplitMix64 rng{seed + static_cast<std::uint64_t>(id) * 0x9E37ull};
        bank.experts.emplace(id, ref::synthetic_expert(rng, kL, kI, scale_lo, scale_span));
    }
    return bank;
}

void check_geometry(const Bank& bank) {
    const auto& p = bank.parts;
    const bool ok = p.latent == kL && p.intermediate == kI && p.up_code_offset == 0 && p.up_scale_offset == 1572864 &&
                    p.down_code_offset == 1671168 && p.down_scale_offset == 3244032 &&
                    bank.geometry.record_stride == 3342336;
    report("record geometry [512, 768, 4096]", ok, "offsets 0 / 1572864 / 1671168 / 3244032, stride 3342336");
    // The oracle's decoding of a record against the exact host decoder of the format (mxfp4_decode.h), on a
    // one-expert bank of the same record geometry.
    const auto& b = bank.experts.begin()->second;
    const std::uint64_t one_shape[3] = {1, kL, kI};
    const WeightGeometry one = weight_geometry(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, one_shape);
    const std::vector<std::uint8_t> payload = record_bytes(bank, b);
    const auto bytes = std::as_bytes(std::span(payload));
    const std::vector<float> up   = test::mxfp4::decode_record_part(one, bytes, 0, ExpertPart::Up);
    const std::vector<float> down = test::mxfp4::decode_record_part(one, bytes, 0, ExpertPart::Down);
    const ref::ExpertWeights w    = ref::decode_expert(b, kL, kI);
    bool same = one.bytes == payload.size() && up.size() == w.w1.size() && down.size() == w.w2.size();
    for (std::size_t i = 0; same && i < up.size(); ++i) { same = same_bits(up[i], w.w1[i]); }
    for (std::size_t i = 0; same && i < down.size(); ++i) { same = same_bits(down[i], w.w2[i]); }
    report("oracle decode = mxfp4_decode.h on a record", same, "expert " + std::to_string(bank.experts.begin()->first));
}

struct ExpertCase {
    std::string name;
    int tokens;
    std::vector<float> z;  // BF16 values [L, T]
    Routing routing;
    Bank bank;
};

// Device-readable copies of a case's routed records: in device memory, or in mapped pinned host memory for the
// experts `mapped` picks. The rest of record_ptrs stays null.
struct Records {
    std::vector<void*> device, host;
    std::vector<long long> ptrs = std::vector<long long>(kE, 0);
    template <class Mapped> Records(const Bank& bank, Mapped&& mapped) {
        for (const auto& [id, b] : bank.experts) {
            const std::vector<std::uint8_t> rec = record_bytes(bank, b);
            void* p                              = nullptr;
            if (mapped(id)) {
                CHECK_CUDA(cudaHostAlloc(&p, rec.size(), cudaHostAllocMapped));
                std::memcpy(p, rec.data(), rec.size());
                host.push_back(p);
                void* device_view = nullptr;
                CHECK_CUDA(cudaHostGetDevicePointer(&device_view, p, 0));
                ptrs[id] = reinterpret_cast<long long>(device_view);
            } else {
                CHECK_CUDA(cudaMalloc(&p, rec.size()));
                CHECK_CUDA(cudaMemcpy(p, rec.data(), rec.size(), cudaMemcpyHostToDevice));
                device.push_back(p);
                ptrs[id] = reinterpret_cast<long long>(p);
            }
        }
    }
    Records(const Records&)            = delete;
    Records& operator=(const Records&) = delete;
    ~Records() {
        for (void* p : device) { cudaFree(p); }
        for (void* p : host) { cudaFreeHost(p); }
    }
};

// The op on tokens [first, first + count) of the case, as one call.
std::vector<double> run_tokens(const ExpertCase& c, const Records& records, bool act_mxfp8, int first, int count) {
    std::vector<std::uint16_t> zb(static_cast<std::size_t>(kL) * count);
    for (std::size_t i = 0; i < zb.size(); ++i) { zb[i] = to_bf16(c.z[static_cast<std::size_t>(first) * kL + i]); }
    const auto slot0 = static_cast<std::ptrdiff_t>(first) * kTopK, slots = static_cast<std::ptrdiff_t>(count) * kTopK;
    DeviceBuffer<std::uint16_t> dz(zb);
    DeviceBuffer<std::int32_t> di(std::vector<std::int32_t>(c.routing.ids.begin() + slot0, c.routing.ids.begin() + slot0 + slots));
    DeviceBuffer<float> dw(std::vector<float>(c.routing.weights.begin() + slot0, c.routing.weights.begin() + slot0 + slots));
    DeviceBuffer<float> dout(static_cast<std::size_t>(kL) * count);
    DeviceBuffer<long long> dp(records.ptrs);
    Tensor tz(dz.data, DType::BF16, {kL, count}), ti(di.data, DType::I32, {kTopK, count});
    Tensor tw(dw.data, DType::FP32, {kTopK, count}), tp(dp.data, DType::I64, {kE});
    Tensor tout(dout.data, DType::FP32, {kL, count});
    WorkspaceArena work(ops::nemochonk_mxfp4_experts_workspace_bytes(kL, kI, kTopK, count));
    ops::nemochonk_mxfp4_experts(tz, ti, tw, tp, c.bank.parts, kClamp, act_mxfp8, tout, work, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const std::vector<float> out = dout.read();
    return {out.begin(), out.end()};
}

std::vector<double> run_experts(const ExpertCase& c, bool act_mxfp8, int pinned_expert = -1) {
    const Records records(c.bank, [&](int id) { return id == pinned_expert; });
    return run_tokens(c, records, act_mxfp8, 0, c.tokens);
}

// The oracle for tokens `which` (all when empty), [L, which.size()].
std::vector<double> oracle_experts(const ExpertCase& c, bool act_mxfp8, std::vector<int> which = {}) {
    if (which.empty()) {
        for (int t = 0; t < c.tokens; ++t) { which.push_back(t); }
    }
    std::vector<double> out(static_cast<std::size_t>(kL) * which.size(), 0.0);
    for (std::size_t w = 0; w < which.size(); ++w) {
        const int t = which[w];
        const std::vector<double> zt(c.z.begin() + static_cast<std::ptrdiff_t>(t) * kL,
                                     c.z.begin() + static_cast<std::ptrdiff_t>(t + 1) * kL);
        for (int j = 0; j < kTopK; ++j) {
            const std::size_t s = static_cast<std::size_t>(t) * kTopK + j;
            const std::vector<double> y =
                ref::expert_forward_bytes(c.bank.experts.at(c.routing.ids[s]), kL, kI, zt, kClamp, act_mxfp8, true);
            for (int m = 0; m < kL; ++m) { out[w * kL + m] += c.routing.weights[s] * y[m]; }
        }
    }
    return out;
}

// Tokens dst route exactly like tokens src (copied logits), so their experts repeat across tokens.
ExpertCase make_case(const std::string& name, int tokens, std::uint32_t seed, float z_sigma, int scale_lo,
                     int scale_span, const std::vector<std::pair<int, int>>& copies) {
    std::mt19937 rng(seed);
    ExpertCase c;
    c.name   = name;
    c.tokens = tokens;
    std::vector<float> logits = random_logits(rng, tokens);
    for (const auto& [dst, src] : copies) {
        std::copy(logits.begin() + static_cast<std::ptrdiff_t>(src) * kE, logits.begin() + static_cast<std::ptrdiff_t>(src + 1) * kE,
                  logits.begin() + static_cast<std::ptrdiff_t>(dst) * kE);
    }
    c.routing = run_route(logits, random_bias(rng), kE, tokens, kTopK);
    std::normal_distribution<float> normal(0.0f, z_sigma);
    c.z.resize(static_cast<std::size_t>(kL) * tokens);
    for (auto& v : c.z) { v = from_bf16(to_bf16(normal(rng))); }
    c.bank = make_bank(c.routing.ids, 0xC0FFEEull + seed, scale_lo, scale_span);
    return c;
}

bool same_outputs(const std::vector<double>& a, const std::vector<double>& b, std::size_t offset = 0) {
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (!same_bits(a[offset + i], b[i])) { return false; }
    }
    return true;
}

// Every token of a T >= 2 run (the grouped path) against the same token alone (T = 1, the single-pair path):
// both keep each row's K order, so the bits must agree.
void check_batch_invariance(const ExpertCase& c, const Records& records, bool act_mxfp8,
                            const std::vector<double>& batched) {
    int differ = 0, first_bad = -1;
    for (int t = 0; t < c.tokens; ++t) {
        const std::vector<double> alone = run_tokens(c, records, act_mxfp8, t, 1);
        if (!same_outputs(batched, alone, static_cast<std::size_t>(t) * kL)) {
            if (differ++ == 0) { first_bad = t; }
        }
    }
    report("mxfp4_experts " + c.name + (act_mxfp8 ? " act_mxfp8" : " bf16 act") + ": each token = the token alone (T = 1)",
           differ == 0,
           differ ? std::to_string(differ) + " tokens differ, first " + std::to_string(first_bad)
                  : "bit-identical, " + std::to_string(c.tokens) + " tokens");
}

void test_experts() {
    // T = 1 with checkpoint-like weights (layer 12 expert 0 has |W| <= 0.125: scale words 117..122 give 2^-10..2^-5
    // times E2M1 up to 6); T = 7 with larger weights so h reaches the clamp (|W1 q(z)| up to ~100 > c = 16).
    ExpertCase decode  = make_case("T=1", 1, 31, 1.0f, 117, 6, {});
    ExpertCase prefill = make_case("T=7", 7, 32, 1.5f, 119, 9, {{3, 1}});
    check_geometry(decode.bank);
    report("T=7 tokens share experts", prefill.bank.experts.size() < static_cast<std::size_t>(kTopK) * 7,
           std::to_string(prefill.bank.experts.size()) + " distinct experts for 70 slots");

    // Tolerances.
    //   act_mxfp8 off: products are exact; each sum accumulates in FP32 on the tensor cores (relative error about
    //   K * 2^-24 of sum |terms|), h is rounded to BF16 on both sides, and a value within that FP32 error of a
    //   BF16 rounding boundary may round to the neighbouring BF16 value (2^-8 relative of one h). Expected rel L2
    //   ~1e-6; 1e-4 leaves room for a few such h flips while any layout or scale bug is O(1).
    //   act_mxfp8 on: q(z) is exact on both sides; an h within FP32 accumulation error of an E4M3 rounding boundary
    //   codes one E4M3 step (up to 12.5 % of that h) differently. One such flip moves the output by about
    //   0.125 / sqrt(4096) ~ 2e-3 of its L2 norm; the expected number of flips per case is well below one, so 5e-3
    //   allows two, and the element bound 2e-2 of max |ideal| one.
    // A CPU emulation of the grouped kernels' lane mapping (FP32 accumulation per MMA) lands at rel L2 ~1e-7 against
    // the same oracle, so these bounds are about rounding flips, not layout.
    for (ExpertCase* c : {&decode, &prefill}) {
        for (const bool act : {true, false}) {
            const std::vector<double> ideal = oracle_experts(*c, act);
            const std::vector<double> got   = run_experts(*c, act);
            compare("mxfp4_experts " + c->name + (act ? " act_mxfp8" : " bf16 act"), got, ideal, act ? 5e-3 : 1e-4,
                    act ? 2e-2 : 1e-3);
        }
    }

    // One record in mapped pinned host memory: the same computation over PCIe, so the same bits.
    const int pinned = decode.routing.ids[3];
    const std::vector<double> device_only = run_experts(decode, true);
    const std::vector<double> with_pinned = run_experts(decode, true, pinned);
    const bool same = same_outputs(device_only, with_pinned);
    report("mxfp4_experts T=1 with expert " + std::to_string(pinned) + " in mapped pinned host memory", same,
           same ? "bit-identical to the device-memory run" : "differs from the device-memory run");

    // Batched decode (the grouped path): B lanes whose routings overlap. T = 2 shares every expert; T = 4 two
    // pairs of identical routings; T = 8 three tokens on token 0's experts and one on token 2's.
    const std::vector<ExpertCase> lanes = {
        make_case("T=2", 2, 41, 1.0f, 117, 6, {{1, 0}}),
        make_case("T=4", 4, 42, 1.5f, 119, 9, {{1, 0}, {3, 2}}),
        make_case("T=8", 8, 43, 1.0f, 117, 6, {{1, 0}, {5, 2}, {7, 0}, {6, 0}}),
    };
    for (const ExpertCase& c : lanes) {
        report(c.name + " tokens share experts", c.bank.experts.size() < static_cast<std::size_t>(kTopK) * c.tokens,
               std::to_string(c.bank.experts.size()) + " distinct experts for " + std::to_string(kTopK * c.tokens) +
                   " slots");
        const Records records(c.bank, [](int) { return false; });
        for (const bool act : {true, false}) {
            const std::vector<double> got = run_tokens(c, records, act, 0, c.tokens);
            compare("mxfp4_experts " + c.name + (act ? " act_mxfp8" : " bf16 act"), got, oracle_experts(c, act),
                    act ? 5e-3 : 1e-4, act ? 2e-2 : 1e-3);
            check_batch_invariance(c, records, act, got);
        }
        // Every record in mapped pinned host memory (zero-copy over PCIe): the same bits.
        const Records mapped(c.bank, [](int) { return true; });
        const bool same_mapped = same_outputs(run_tokens(c, records, true, 0, c.tokens),
                                              run_tokens(c, mapped, true, 0, c.tokens));
        report("mxfp4_experts " + c.name + " with every record in mapped pinned host memory", same_mapped,
               same_mapped ? "bit-identical to the device-memory run" : "differs from the device-memory run");
    }

    // More than 32 pairs of one expert (several tiles of it): 40 tokens with one routing, so each of its 10
    // experts has 40 pairs (tiles of 32 and 8).
    {
        std::vector<std::pair<int, int>> copies;
        for (int t = 1; t < 40; ++t) { copies.emplace_back(t, 0); }
        const ExpertCase c = make_case("T=40 one routing", 40, 44, 1.5f, 119, 9, copies);
        report(c.name + ": 10 experts", c.bank.experts.size() == static_cast<std::size_t>(kTopK),
               std::to_string(c.bank.experts.size()) + " distinct experts");
        const Records records(c.bank, [](int) { return false; });
        const std::vector<double> got = run_tokens(c, records, true, 0, c.tokens);
        compare("mxfp4_experts " + c.name + " act_mxfp8", got, oracle_experts(c, true), 5e-3, 2e-2);
        check_batch_invariance(c, records, true, got);
    }

    // A repeat within one token is summed twice (hand-made ids; the router never repeats).
    {
        ExpertCase c = make_case("T=3 repeated slot", 3, 45, 1.0f, 117, 6, {});
        c.routing.ids[1 * kTopK + 4] = c.routing.ids[1 * kTopK + 0];
        c.routing.ids[2 * kTopK + 9] = c.routing.ids[0 * kTopK + 2];
        c.bank = make_bank(c.routing.ids, 0xC0FFEEull + 45, 117, 6);
        compare("mxfp4_experts " + c.name + " act_mxfp8", run_experts(c, true), oracle_experts(c, true), 5e-3, 2e-2);
    }

    // Prefill chunk: T = 2048 (20,480 pairs over up to 512 experts). Every token's bits against the token alone,
    // a sample of tokens against the oracle, and the experts with ids = 0 mod 8 in mapped pinned host memory.
    {
        const ExpertCase c = make_case("T=2048", 2048, 46, 1.0f, 117, 6, {{100, 7}, {2000, 7}});
        // Not all 512: sigmoid(N(0, 2)) saturates near 1 for each token's largest logits, so the bias (sd 0.05) decides
        // among them and favours the same experts (about 270 distinct; moe_route T=2048 checks the routing itself).
        report(c.name + ": distinct experts", c.bank.experts.size() > 200,
               std::to_string(c.bank.experts.size()) + " distinct experts for 20480 slots");
        const Records records(c.bank, [](int id) { return id % 8 == 0; });
        const std::vector<double> got = run_tokens(c, records, true, 0, c.tokens);
        const std::vector<int> sample = {0, 1, 7, 100, 511, 1024, 1500, 2000, 2047};
        std::vector<double> got_sample;
        for (const int t : sample) {
            got_sample.insert(got_sample.end(), got.begin() + static_cast<std::ptrdiff_t>(t) * kL,
                              got.begin() + static_cast<std::ptrdiff_t>(t + 1) * kL);
        }
        compare("mxfp4_experts " + c.name + " act_mxfp8 (9 tokens vs the oracle)", got_sample,
                oracle_experts(c, true, sample), 5e-3, 2e-2);
        check_batch_invariance(c, records, true, got);
        const Records device(c.bank, [](int) { return false; });
        const bool same_device = same_outputs(got, run_tokens(c, device, true, 0, c.tokens));
        report("mxfp4_experts " + c.name + " mapped records = device records", same_device,
               same_device ? "bit-identical" : "differs");
    }
}

// One stage over a table whose even experts are in device memory and odd ones in two mapped host chunks.
void test_stage_case(int capacity, bool graph) {
    constexpr std::uint64_t kBytes = 4096;
    const std::string name = "stage_misses capacity " + std::to_string(capacity) + (graph ? " (graph)" : "");
    std::uint8_t* device_pool = nullptr;
    CHECK_CUDA(cudaMalloc(&device_pool, kE / 2 * kBytes));
    std::uint8_t* host_chunks[2] = {nullptr, nullptr};
    for (auto*& chunk : host_chunks) { CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&chunk), kE / 4 * kBytes, cudaHostAllocMapped)); }
    std::vector<std::uint64_t> table(kE), ranges;
    std::vector<std::uint8_t> device_bytes(kE / 2 * kBytes);
    for (int e = 0; e < kE; ++e) {
        std::uint8_t* record = nullptr;
        if (e % 2 == 0) {
            record = device_pool + std::uint64_t(e / 2) * kBytes;
            for (std::uint64_t b = 0; b < kBytes; ++b) { device_bytes[std::uint64_t(e / 2) * kBytes + b] = std::uint8_t(e * 7 + b); }
        } else {
            const int h = e / 2; // 0 .. 255
            record      = host_chunks[h / (kE / 4)] + std::uint64_t(h % (kE / 4)) * kBytes;
            for (std::uint64_t b = 0; b < kBytes; ++b) { record[b] = std::uint8_t(e * 13 + b * 3); }
        }
        table[std::size_t(e)] = reinterpret_cast<std::uint64_t>(record);
    }
    CHECK_CUDA(cudaMemcpy(device_pool, device_bytes.data(), device_bytes.size(), cudaMemcpyHostToDevice));
    for (auto* chunk : host_chunks) {
        ranges.push_back(reinterpret_cast<std::uint64_t>(chunk));
        ranges.push_back(ranges.back() + kE / 4 * kBytes);
    }
    // 3 columns of top 10: odd (RAM) and even (VRAM) experts, repeats, and ignored ids (-1, E).
    std::vector<std::int32_t> ids = {1, 2, 3, 5, 7, 9, 11, 4, 6, -1, 1, 3, 255, 257, 511, 8, 10, 12, kE, 13,
                                     5, 7, 499, 101, 103, 14, 16, 18, 20, 22};
    std::uint64_t *d_table = nullptr, *d_out = nullptr, *d_ranges = nullptr, *d_sources = nullptr;
    std::uint32_t* d_staged = nullptr;
    std::int32_t* d_ids = nullptr;
    std::uint8_t* d_staging = nullptr;
    CHECK_CUDA(cudaMalloc(&d_table, kE * 8));
    CHECK_CUDA(cudaMalloc(&d_out, kE * 8));
    CHECK_CUDA(cudaMalloc(&d_ranges, ranges.size() * 8));
    CHECK_CUDA(cudaMalloc(&d_sources, std::size_t(capacity) * 8));
    CHECK_CUDA(cudaMalloc(&d_staged, 4));
    CHECK_CUDA(cudaMalloc(&d_ids, ids.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_staging, std::size_t(capacity) * kBytes));
    CHECK_CUDA(cudaMemcpy(d_table, table.data(), kE * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ranges, ranges.data(), ranges.size() * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    const ops::NemochonkStaging staging{.records = d_staging, .capacity = capacity, .record_bytes = kBytes, .sources = d_sources,
                                        .staged = d_staged, .host_ranges = d_ranges, .host_range_count = 2};
    Tensor t_ids(d_ids, DType::I32, {kTopK, static_cast<std::int32_t>(ids.size()) / kTopK});
    Tensor t_table(d_table, DType::I64, {kE});
    Tensor t_out(d_out, DType::I64, {kE});
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (graph) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        ops::nemochonk_stage_misses(t_ids, t_table, staging, t_out, 16, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream)); // replayed: the same result
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(g));
    } else {
        ops::nemochonk_stage_misses(t_ids, t_table, staging, t_out, 16, stream);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<std::uint64_t> out(kE);
    CHECK_CUDA(cudaMemcpy(out.data(), d_out, kE * 8, cudaMemcpyDeviceToHost));
    std::vector<std::uint8_t> staged_bytes(std::size_t(capacity) * kBytes);
    CHECK_CUDA(cudaMemcpy(staged_bytes.data(), d_staging, staged_bytes.size(), cudaMemcpyDeviceToHost));
    std::uint32_t staged = 0;
    CHECK_CUDA(cudaMemcpy(&staged, d_staged, 4, cudaMemcpyDeviceToHost));

    std::vector<bool> routed(kE, false);
    for (const int id : ids) {
        if (id >= 0 && id < kE) { routed[std::size_t(id)] = true; }
    }
    int ram_routed = 0, moved = 0, wrong = 0;
    std::vector<bool> slot_used(std::size_t(capacity), false);
    const auto base = reinterpret_cast<std::uint64_t>(d_staging);
    for (int e = 0; e < kE; ++e) {
        const std::uint64_t got = out[std::size_t(e)], was = table[std::size_t(e)];
        const bool ram = e % 2 == 1;
        if (routed[std::size_t(e)] && ram) { ++ram_routed; }
        if (got == was) { continue; }
        // Changed: only a routed RAM entry, into an unused staging slot holding the record's bytes.
        if (!routed[std::size_t(e)] || !ram || got < base || got >= base + std::uint64_t(capacity) * kBytes || (got - base) % kBytes != 0) {
            ++wrong;
            continue;
        }
        const std::size_t slot = (got - base) / kBytes;
        if (slot_used[slot]) { ++wrong; }
        slot_used[slot] = true;
        ++moved;
        if (std::memcmp(staged_bytes.data() + slot * kBytes, reinterpret_cast<const void*>(was), kBytes) != 0) { ++wrong; }
    }
    const int expect = std::min(ram_routed, capacity);
    report(name, wrong == 0 && moved == expect && int(staged) == expect,
           std::to_string(moved) + " of " + std::to_string(ram_routed) + " routed RAM records staged (expected " + std::to_string(expect) +
               ", counter " + std::to_string(staged) + "), " + std::to_string(wrong) + " wrong");
    CHECK_CUDA(cudaStreamDestroy(stream));
    for (void* p : {static_cast<void*>(device_pool), static_cast<void*>(d_table), static_cast<void*>(d_out), static_cast<void*>(d_ranges),
                    static_cast<void*>(d_sources), static_cast<void*>(d_staged), static_cast<void*>(d_ids), static_cast<void*>(d_staging)}) {
        CHECK_CUDA(cudaFree(p));
    }
    for (auto* chunk : host_chunks) { CHECK_CUDA(cudaFreeHost(chunk)); }
}

void test_stage() {
    test_stage_case(4, false);  // more routed RAM records than slots: the rest stay in place
    test_stage_case(64, false); // every routed RAM record staged
    test_stage_case(64, true);
}

// The cache over a skewed random sequence, one step per (round, bank). The replay below is written from the header's
// contract, in FP64, not from the kernel.
// `homeless` records start in frames without a home.
// `guess`: every step is followed by nemochonk_cache_guess for the next bank, with some of its next routes and some others.
void test_cache_case(bool graph, int homeless, bool guess) {
    constexpr int kBanks = 3, kExperts = 96, kFrames = 110, kKeys = kBanks * kExperts, kRounds = 60, kK = 10, kColumns = 3, kGuess = 6;
    constexpr std::uint64_t kBytes = 2048 + 16;
    constexpr double kHalf = 24;
    const std::string name = "cache_experts, " + std::to_string(homeless) + " without a home" + (guess ? ", guesses" : "") + (graph ? " (graph)" : "");
    std::uint8_t* homes = nullptr;
    CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&homes), kKeys * kBytes, cudaHostAllocMapped));
    std::mt19937 rng(77);
    for (std::uint64_t i = 0; i < kKeys * kBytes; ++i) { homes[i] = std::uint8_t(rng()); }
    const std::vector<std::uint8_t> truth(homes, homes + kKeys * kBytes); // each record's bytes: homes change hands
    std::vector<std::uint64_t> home(kKeys), frames(kFrames);
    DeviceBuffer<std::uint8_t> pool(kFrames * kBytes);
    for (int k = 0; k < kKeys; ++k) { home[std::size_t(k)] = reinterpret_cast<std::uint64_t>(homes + std::uint64_t(k) * kBytes); }
    for (int f = 0; f < kFrames; ++f) { frames[std::size_t(f)] = reinterpret_cast<std::uint64_t>(pool.data + std::uint64_t(f) * kBytes); }
    std::vector<std::uint64_t> first_table = home;
    std::vector<std::int32_t> first_key(kFrames, -1);
    std::vector<bool> in(kKeys, false), housed(kKeys, true);
    for (int i = 0; i < homeless; ++i) { // every 7th record; its home's bytes are spoilt, nothing may read them
        const auto k = std::size_t(i * 7 + 3);
        CHECK_CUDA(cudaMemcpy(pool.data + std::uint64_t(i) * kBytes, truth.data() + k * kBytes, kBytes, cudaMemcpyHostToDevice));
        std::memset(homes + k * kBytes, 0xA5, kBytes);
        first_table[k]            = frames[std::size_t(i)];
        first_key[std::size_t(i)] = std::int32_t(k);
        home[k]                   = 0;
        in[k]                     = true;
        housed[k]                 = false;
    }
    std::vector<std::uint64_t> all_homes;
    for (const std::uint64_t h : home) { if (h != 0) { all_homes.push_back(h); } }
    std::sort(all_homes.begin(), all_homes.end());
    DeviceBuffer<std::uint64_t> d_table(first_table), d_home(home), d_frames(frames), d_copies(3 * kExperts), d_stats(4);
    DeviceBuffer<std::int32_t> d_key(first_key), d_ids(kBanks * kK * kColumns), d_guess(kBanks * kGuess * kColumns), d_all(kExperts);
    DeviceBuffer<float> d_count(kKeys);
    DeviceBuffer<std::uint32_t> d_used(kKeys), d_clock(1), d_copy_count(1);
    const ops::NemochonkExpertCache cache{.table = d_table.data, .home = d_home.data, .frames = d_frames.data, .frame_key = d_key.data,
                                          .count = d_count.data, .used = d_used.data, .clock = d_clock.data, .copies = d_copies.data,
                                          .copy_count = d_copy_count.data, .stats = d_stats.data, .frame_count = kFrames,
                                          .record_bytes = kBytes, .half_life = float(kHalf)};
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto step_all = [&] {
        for (int b = 0; b < kBanks; ++b) {
            const Tensor ids(d_ids.data + b * kK * kColumns, DType::I32, {kK, kColumns});
            ops::nemochonk_cache_experts(ids, b, kBanks, kExperts, cache, 8, stream);
            if (guess) {
                const Tensor next(d_guess.data + b * kGuess * kColumns, DType::I32, {kGuess, kColumns});
                ops::nemochonk_cache_guess(next, (b + 1) % kBanks, kBanks, kExperts, cache, 8, stream);
            }
        }
    };
    cudaGraph_t g        = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (graph) {
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        step_all();
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, 0));
    }
    std::vector<double> count(kKeys, 0);
    std::vector<int> used(kKeys, 0);
    int clock = 0, wrong_set = 0, wrong_bytes = 0, wrong_table = 0, wrong_homes = 0, evictions = 0;
    std::uint64_t routed_total = 0, hits = 0, swaps = 0, guessed = 0;
    std::geometric_distribution<int> skew(0.05);
    for (int round = 0; round < kRounds; ++round) {
        std::vector<std::int32_t> ids(d_ids.count);
        for (auto& id : ids) { id = (skew(rng) * 7 + round / 20 * 31) % kExperts; } // the hot set shifts twice
        ids[1] = -1;
        ids[2] = kExperts;
        if (round == 30) { for (int i = 0; i < kK * kColumns; ++i) { ids[std::size_t(i)] = i % 2; } } // a step with next to no misses
        // On the stream: a small cudaMemcpy may return before its DMA ends, and this stream does not wait for the default one.
        CHECK_CUDA(cudaMemcpyAsync(d_ids.data, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, stream));
        std::vector<std::int32_t> guesses(d_guess.count); // after bank b: half of bank b + 1's routes, half anything
        for (std::size_t i = 0; i < guesses.size(); ++i) {
            const std::size_t bank = i / (kGuess * kColumns), at = i % (kGuess * kColumns);
            guesses[i] = i % 2 == 0 && bank + 1 < kBanks ? ids[(bank + 1) * kK * kColumns + at] : std::int32_t(rng() % (kExperts + 1));
        }
        CHECK_CUDA(cudaMemcpyAsync(d_guess.data, guesses.data(), guesses.size() * 4, cudaMemcpyHostToDevice, stream));
        if (graph) { CHECK_CUDA(cudaGraphLaunch(exec, stream)); } else { step_all(); }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int b = 0; b < kBanks; ++b) {
            ++clock;
            std::vector<bool> routed(kKeys, false);
            for (int i = 0; i < kK * kColumns; ++i) {
                const int id = ids[std::size_t(b * kK * kColumns + i)];
                if (id >= 0 && id < kExperts) { routed[std::size_t(b * kExperts + id)] = true; }
            }
            int missing = 0;
            for (std::size_t k = 0; k < kKeys; ++k) {
                if (!routed[k]) { continue; }
                count[k] = count[k] * std::exp2(-(clock - used[k]) / kHalf) + 1;
                used[k]  = clock;
                ++routed_total;
                if (in[k]) { ++hits; } else { ++missing; }
            }
            const int resident = int(std::count(in.begin(), in.end(), true));
            std::vector<std::pair<double, std::size_t>> cold;
            for (std::size_t k = 0; k < kKeys; ++k) {
                const double age = clock - used[k];
                if (in[k] && !routed[k]) { cold.emplace_back(count[k] * std::exp2(-age / kHalf) / age, k); }
            }
            std::sort(cold.begin(), cold.end());
            const int evict = std::max(0, resident + missing - kFrames);
            for (int i = 0; i < evict; ++i) {
                const std::size_t leaves = cold[std::size_t(i)].second;
                in[leaves]               = false;
                if (housed[leaves]) { continue; }
                std::pair<double, std::size_t> giver{-1, 0}; // the newly routed are not in `in` yet
                for (std::size_t k = 0; k < kKeys; ++k) {
                    if (in[k] && housed[k]) { giver = std::max(giver, {count[k] * std::exp2(-(clock - used[k]) / kHalf), k}); }
                }
                housed[giver.second] = false;
                housed[leaves]       = true;
                ++swaps;
            }
            evictions += evict;
            for (std::size_t k = 0; k < kKeys; ++k) { in[k] = in[k] || routed[k]; }
            if (!guess) { continue; }
            std::vector<bool> wanted(kKeys, false);
            for (int i = 0; i < kGuess * kColumns; ++i) {
                const int id = guesses[std::size_t(b * kGuess * kColumns + i)];
                if (id >= 0 && id < kExperts) { wanted[std::size_t((b + 1) % kBanks * kExperts + id)] = true; }
            }
            cold.clear();
            int bring = 0;
            for (std::size_t k = 0; k < kKeys; ++k) {
                const double age = clock - used[k];
                if (wanted[k] && !in[k]) { ++bring; }
                if (in[k] && !wanted[k] && housed[k] && used[k] != clock) { cold.emplace_back(count[k] * std::exp2(-age / kHalf) / age, k); }
            }
            std::sort(cold.begin(), cold.end());
            const int out = std::max(0, int(std::count(in.begin(), in.end(), true)) + bring - kFrames);
            if (out > int(cold.size())) { throw std::runtime_error("the guesses of this test must all find a frame"); }
            for (int i = 0; i < out; ++i) { in[cold[std::size_t(i)].second] = false; }
            for (std::size_t k = 0; k < kKeys; ++k) { in[k] = in[k] || wanted[k]; }
            guessed += std::uint64_t(bring);
        }
        const auto table = d_table.read();
        const auto key   = d_key.read();
        const auto bytes = pool.read();
        const auto homed = d_home.read();
        std::vector<std::uint64_t> held;
        for (std::size_t k = 0; k < kKeys; ++k) {
            if ((homed[k] != 0) != housed[k]) { ++wrong_homes; }
            if (homed[k] == 0) { continue; }
            held.push_back(homed[k]);
            if (std::memcmp(reinterpret_cast<const std::uint8_t*>(homed[k]), truth.data() + k * kBytes, kBytes) != 0) { ++wrong_homes; }
        }
        std::sort(held.begin(), held.end());
        if (held != all_homes) { ++wrong_homes; }
        std::vector<bool> got(kKeys, false);
        for (int f = 0; f < kFrames; ++f) {
            const int k = key[std::size_t(f)];
            if (k < 0) { continue; }
            if (got[std::size_t(k)] || table[std::size_t(k)] != frames[std::size_t(f)]) { ++wrong_table; }
            got[std::size_t(k)] = true;
            if (std::memcmp(bytes.data() + std::uint64_t(f) * kBytes, truth.data() + std::uint64_t(k) * kBytes, kBytes) != 0) { ++wrong_bytes; }
        }
        for (std::size_t k = 0; k < kKeys; ++k) {
            if (got[k] != in[k]) { ++wrong_set; }
            if (!got[k] && table[k] != homed[k]) { ++wrong_table; }
        }
    }
    const auto stats = d_stats.read();
    if (guess) {
        // A guess of a whole bank has too few frames to take: it stops, and what the last step routed and what has no home stays.
        std::vector<std::int32_t> all(kExperts);
        for (int e = 0; e < kExperts; ++e) { all[std::size_t(e)] = e; }
        CHECK_CUDA(cudaMemcpyAsync(d_all.data, all.data(), all.size() * 4, cudaMemcpyHostToDevice, stream));
        ops::nemochonk_cache_guess(Tensor(d_all.data, DType::I32, {kExperts, 1}), 0, kBanks, kExperts, cache, 8, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const auto table = d_table.read(), homed = d_home.read(), after = d_stats.read();
        const auto key   = d_key.read();
        const auto bytes = pool.read();
        int lost = 0, bad = 0, before = 0, now = 0;
        for (std::size_t k = 0; k < kExperts; ++k) { before += in[k] ? 1 : 0; }
        std::vector<bool> held(kKeys, false);
        for (std::size_t f = 0; f < kFrames; ++f) {
            const auto k = std::size_t(key[f]); // every frame is full by now
            held[k]      = true;
            now += k < kExperts ? 1 : 0;
            if (table[k] != frames[f] || std::memcmp(bytes.data() + f * kBytes, truth.data() + k * kBytes, kBytes) != 0) { ++bad; }
        }
        for (std::size_t k = 0; k < kKeys; ++k) {
            if (!held[k] && (used[k] == clock || !housed[k])) { ++lost; }
            if (!held[k] && table[k] != homed[k]) { ++bad; }
        }
        report(name + ": a guess too large", lost == 0 && bad == 0 && now < kExperts && now > before && after[3] - stats[3] == std::uint64_t(now - before),
               std::to_string(lost) + " protected records lost, " + std::to_string(bad) + " wrong, " + std::to_string(before) + " -> " + std::to_string(now) + " of the bank in frames");
    }
    report(name, wrong_set == 0 && wrong_bytes == 0 && wrong_table == 0 && wrong_homes == 0 && stats[0] == routed_total && stats[1] == hits &&
                     stats[2] == swaps && stats[3] == guessed && (!guess || guessed > 500) && evictions > 100 && (homeless == 0 || swaps > 20),
           std::to_string(wrong_set) + " records in the wrong place, " + std::to_string(wrong_bytes) + " frames with wrong bytes, " +
               std::to_string(wrong_table) + " wrong table entries, " + std::to_string(stats[1]) + "/" + std::to_string(stats[0]) + " hits (want " +
               std::to_string(hits) + "/" + std::to_string(routed_total) + "), " + std::to_string(evictions) + " evictions, " + std::to_string(wrong_homes) + " wrong homes, " + std::to_string(stats[2]) + " swaps (want " +
               std::to_string(swaps) + "), " + std::to_string(stats[3]) + " guessed (want " + std::to_string(guessed) + ")");
    if (graph) {
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFreeHost(homes));
}

} // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "FAIL: no CUDA device\n");
        return 1;
    }
    test_mxfp8();
    test_relu2();
    test_route();
    test_experts();
    test_stage();
    test_cache_case(false, 0, false);
    test_cache_case(false, 14, false); // the most: frames - experts
    test_cache_case(true, 14, false);
    test_cache_case(false, 0, true);
    test_cache_case(false, 14, true);
    test_cache_case(true, 14, true);
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
