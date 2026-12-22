// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// NemoChonk's wide-residual and Gated DeltaProduct kernels (include/ninfer/ops/nemochonk_residual.h,
// nemochonk_gdp.h) against the FP64 oracles of nemochonk_gdp_ref.h (themselves checked against the Python reference
// by ninfer_nemochonk_gdp_reference_test), at the model's shapes:
//   * GDP (H = 24, dk = 128, dv = 64, n = 3, K = 4) through the batched API over 6 slots, each with its own
//     sequence and nonzero start state: batched decode (B = 1..6, both recurrent shapes, slots out of order),
//     short multi-token rows under a loose max_len bound, a 300-token prefill row continuing a decoded slot
//     (chunked route, partial last chunk, two workspace superchunks), mixed calls (decode rows + prefill rows, a
//     short multi-token row, an empty row, two long rows), FP32 vs BF16 out leaving the same state, a sequence
//     split 1 + 40 + 5 + 54 across calls equal to the whole call, and zero_slot leaving other slots alone; q/k/v
//     and decay/beta are strided slices of fused projection outputs;
//   * the gated norm in front of Wo (FP32 o, and BF16 o in place, gate a strided slice);
//   * the wide residual at D = 3072, S = 3 (init, read, write with BF16 and FP32 updates) and at other D / S.
//
// Tolerances. The kernels compute in FP32 from the same BF16 inputs and FP32 starting state the oracle gets in
// FP64, so the only differences are FP32 rounding (and expf / rsqrtf / log1pf's few ulps):
//   * GDP o and state (FP32): each dot product over dk = 128 carries ~1e-7 relative error of the row's scale;
//     the per-token map (decay <= 1, then I - b k k^T with b in (0, 1) and |k| = 1) is a contraction, so the
//     error accumulates at most linearly over the 43 tokens x 4 state updates (~2e-5 of the scale worst case,
//     ~2e-6 as a random walk). Element bound 2e-4 of the row's largest value (5-10x margin), relative L2 5e-5.
//     The chunked route reorders the same FP32 sums (UT transform, chunk products; derivation and host replica in
//     nemochonk_gdp_chunked_emu.h): its float replica stays within ~1e-7 of the scale of the FP64 oracle over 300
//     tokens of the model's head shape, so the same bounds hold with a wide margin.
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
#include <memory>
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
constexpr int kSlots = 6;
constexpr int kSeq   = 420; // tokens available per slot
constexpr int kPad   = 8;   // extra rows in the fused activations, so every input has a row stride > its rows

// One row of a call: `count` next tokens of slot `slot`'s sequence.
struct RowSpec {
    int slot, count;
};

// Every slot's token sequence and start state, the device state of all slots, and the FP64 oracle's per-slot
// state, advanced call by call.
struct GdpBench {
    ref::Dims dims{kH, kDk, kDv, kN, kK};
    std::int64_t cq = dims.cq(), ck = dims.ck(), cv = dims.cv(), c = dims.channels();
    std::vector<std::uint16_t> wq, wk, wv, a_log, dt_bias;
    std::vector<std::vector<std::uint16_t>> q, k, v, decay, beta; // per slot, [kSeq][rows]
    std::vector<int> cursor;                                       // next token of each slot
    std::vector<ref::State> oracle;                                // per slot
    std::unique_ptr<DeviceBuffer<std::uint16_t>> wq_d, wk_d, wv_d, a_log_d, dt_bias_d, conv_d;
    std::unique_ptr<DeviceBuffer<float>> state_d;
    Tensor wq_t, wk_t, wv_t, a_log_t, dt_bias_t, conv_t, state_t;

    explicit GdpBench(std::uint32_t seed) {
        wq      = random_bf16(cq * kK, seed + 3, -0.6F, 0.6F);
        wk      = random_bf16(ck * kK, seed + 4, -0.6F, 0.6F);
        wv      = random_bf16(cv * kK, seed + 5, -0.6F, 0.6F);
        a_log   = random_bf16(kH, seed + 8, -1.0F, 1.5F);
        dt_bias = random_bf16(kH, seed + 9, -1.0F, 1.0F);
        std::vector<std::uint16_t> conv_all;
        std::vector<float> state_all;
        for (int s = 0; s < kSlots; ++s) {
            const std::uint32_t r = seed + 100 * (s + 1);
            q.push_back(random_bf16(kSeq * cq, r, -2.0F, 2.0F));
            k.push_back(random_bf16(kSeq * ck, r + 1, -2.0F, 2.0F));
            v.push_back(random_bf16(kSeq * cv, r + 2, -2.0F, 2.0F));
            decay.push_back(random_bf16(static_cast<std::size_t>(kSeq) * kH, r + 6, -3.0F, 3.0F));
            beta.push_back(random_bf16(static_cast<std::size_t>(kSeq) * kH * kN, r + 7, -3.0F, 3.0F));
            const auto conv0 = random_bf16((kK - 1) * c, r + 10, -2.0F, 2.0F);
            const auto s0    = random_f32(static_cast<std::size_t>(kH) * kDv * kDk, r + 11, -0.5F, 0.5F);
            conv_all.insert(conv_all.end(), conv0.begin(), conv0.end());
            state_all.insert(state_all.end(), s0.begin(), s0.end());
            oracle.push_back({widen(conv0), widen(s0)});
        }
        cursor.assign(kSlots, 0);
        wq_d      = std::make_unique<DeviceBuffer<std::uint16_t>>(wq);
        wk_d      = std::make_unique<DeviceBuffer<std::uint16_t>>(wk);
        wv_d      = std::make_unique<DeviceBuffer<std::uint16_t>>(wv);
        a_log_d   = std::make_unique<DeviceBuffer<std::uint16_t>>(a_log);
        dt_bias_d = std::make_unique<DeviceBuffer<std::uint16_t>>(dt_bias);
        conv_d    = std::make_unique<DeviceBuffer<std::uint16_t>>(conv_all);
        state_d   = std::make_unique<DeviceBuffer<float>>(state_all);
        wq_t      = Tensor(wq_d->data, DType::BF16, {kK, static_cast<std::int32_t>(cq)});
        wk_t      = Tensor(wk_d->data, DType::BF16, {kK, static_cast<std::int32_t>(ck)});
        wv_t      = Tensor(wv_d->data, DType::BF16, {kK, static_cast<std::int32_t>(cv)});
        a_log_t   = Tensor(a_log_d->data, DType::BF16, {kH});
        dt_bias_t = Tensor(dt_bias_d->data, DType::BF16, {kH});
        conv_t    = Tensor(conv_d->data, DType::BF16, {static_cast<std::int32_t>(c), kK - 1, kSlots});
        state_t   = Tensor(state_d->data, DType::FP32, {kDk, kDv, kH, kSlots});
    }

    // Zeroes slot s on the device (nemochonk_gdp_zero_slot) and in the oracle, and restarts its sequence.
    void zero_slot(int s) {
        ops::nemochonk_gdp_zero_slot(conv_t, state_t, s, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        oracle[static_cast<std::size_t>(s)] = ref::zero_state(dims);
        cursor[static_cast<std::size_t>(s)] = 0;
    }

    // Runs one call of `rows` (max_len = the longest row, or `max_len` when larger: a graph-style bound) and
    // compares its out with the oracle's. Advances every row's slot on both sides.
    bool call(const std::string& label, const std::vector<RowSpec>& rows_, bool bf16_out = false, int max_len = 0,
              const ops::NemochonkGdpSnapshots* snapshots = nullptr) {
        const int B = static_cast<int>(rows_.size());
        int T = 0, longest = 1;
        std::vector<std::int32_t> begin{0}, slot;
        for (const RowSpec& r : rows_) {
            T += r.count;
            longest = std::max(longest, r.count);
            begin.push_back(T);
            slot.push_back(r.slot);
        }
        max_len = std::max(max_len, longest);
        const std::int64_t width = c + kPad, small_width = kH + kH * kN + kPad;
        std::vector<std::uint16_t> fused(static_cast<std::size_t>(width) * T, 0), small(static_cast<std::size_t>(small_width) * T, 0);
        ref::Vec want(static_cast<std::size_t>(T) * kH * kDv, 0.0);
        for (int r = 0; r < B; ++r) {
            const auto s = static_cast<std::size_t>(rows_[r].slot);
            const int t0 = cursor[s], count = rows_[r].count;
            if (t0 + count > kSeq) { throw std::runtime_error("test bench: a slot ran out of tokens"); }
            for (int i = 0; i < count; ++i) {
                const std::int64_t col = begin[r] + i, src = t0 + i;
                std::copy_n(q[s].begin() + src * cq, cq, fused.begin() + col * width);
                std::copy_n(k[s].begin() + src * ck, ck, fused.begin() + col * width + cq);
                std::copy_n(v[s].begin() + src * cv, cv, fused.begin() + col * width + cq + ck);
                std::copy_n(decay[s].begin() + src * kH, kH, small.begin() + col * small_width);
                std::copy_n(beta[s].begin() + src * kH * kN, kH * kN, small.begin() + col * small_width + kH);
            }
            if (count > 0) {
                const ref::Vec o = ref::gdp(widen(rows(q[s], cq, t0, count)), widen(rows(k[s], ck, t0, count)),
                                            widen(rows(v[s], cv, t0, count)), widen(wq), widen(wk), widen(wv),
                                            widen(rows(decay[s], kH, t0, count)), widen(rows(beta[s], kH * kN, t0, count)),
                                            widen(a_log), widen(dt_bias), dims, oracle[s], count);
                std::copy(o.begin(), o.end(), want.begin() + static_cast<std::int64_t>(begin[r]) * kH * kDv);
            }
            cursor[s] += count;
        }
        DeviceBuffer<std::uint16_t> fused_d(fused), small_d(small);
        DeviceBuffer<std::int32_t> begin_d(begin), slot_d(slot);
        const Tensor fused_t = Tensor(fused_d.data, DType::BF16, {static_cast<std::int32_t>(width), T});
        const Tensor small_t = Tensor(small_d.data, DType::BF16, {static_cast<std::int32_t>(small_width), T});
        const Tensor qt  = fused_t.slice(0, 0, static_cast<std::int32_t>(cq));
        const Tensor kt  = fused_t.slice(0, static_cast<std::int32_t>(cq), static_cast<std::int32_t>(ck));
        const Tensor vt  = fused_t.slice(0, static_cast<std::int32_t>(cq + ck), static_cast<std::int32_t>(cv));
        const Tensor dt  = small_t.slice(0, 0, kH);
        const Tensor bt  = small_t.slice(0, kH, kH * kN);
        const Tensor begin_t(begin_d.data, DType::I32, {B + 1});
        const Tensor slot_t(slot_d.data, DType::I32, {B});
        ops::NemochonkGdpDims gd; // the model's geometry is the default
        const std::size_t ws_bytes = ops::nemochonk_gdp_workspace_bytes(gd, T, B, max_len);
        DeviceBuffer<std::uint8_t> ws_d(std::vector<std::uint8_t>(std::max<std::size_t>(ws_bytes, 1), 0xff));
        Tensor ws = ws_bytes > 0 ? Tensor(ws_d.data, DType::U8, {static_cast<std::int32_t>(ws_bytes)}) : Tensor{};
        bool ok = true;
        if (bf16_out) {
            DeviceBuffer<std::uint16_t> out_d(std::vector<std::uint16_t>(static_cast<std::size_t>(T) * kH * kDv, 0xffff));
            Tensor out(out_d.data, DType::BF16, {kH * kDv, T});
            ops::nemochonk_gdp(qt, kt, vt, wq_t, wk_t, wv_t, dt, bt, a_log_t, dt_bias_t, gd, begin_t, slot_t, max_len,
                               conv_t, state_t, out, ws, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            ok &= compare(label + " o (BF16 out)", widen(out_d.read()), want, kH * kDv, kStepBf16, kL2Bf16);
            last_bf16 = out_d.read();
        } else {
            DeviceBuffer<float> out_d(std::vector<float>(static_cast<std::size_t>(T) * kH * kDv, NAN));
            Tensor out(out_d.data, DType::FP32, {kH * kDv, T});
            ops::nemochonk_gdp(qt, kt, vt, wq_t, wk_t, wv_t, dt, bt, a_log_t, dt_bias_t, gd, begin_t, slot_t, max_len,
                               conv_t, state_t, out, ws, nullptr, snapshots);
            CHECK_CUDA(cudaDeviceSynchronize());
            last_f32 = out_d.read();
            ok &= compare(label + " o", widen(last_f32), want, kH * kDv, kStepGdp, kL2Gdp);
        }
        last_want = want;
        return ok;
    }

    // Every slot's device state against the oracle (FP32 state within tolerance, conv windows bit exact).
    bool states(const std::string& label) {
        const auto s_all = state_d->read();
        const auto c_all = conv_d->read();
        const std::size_t ss = static_cast<std::size_t>(kH) * kDv * kDk, cs = static_cast<std::size_t>(kK - 1) * c;
        bool ok = true;
        for (int s = 0; s < kSlots; ++s) {
            const std::vector<float> st(s_all.begin() + s * ss, s_all.begin() + (s + 1) * ss);
            const std::vector<std::uint16_t> cw(c_all.begin() + s * cs, c_all.begin() + (s + 1) * cs);
            ok &= compare(label + " slot " + std::to_string(s) + " state", widen(st), oracle[static_cast<std::size_t>(s)].s,
                          kDv * kDk, kStepGdp, kL2Gdp);
            ok &= conv_state_exact(label + " slot " + std::to_string(s) + " conv", cw, oracle[static_cast<std::size_t>(s)].conv);
        }
        return ok;
    }

    std::vector<float> last_f32;
    std::vector<std::uint16_t> last_bf16;
    ref::Vec last_want;
};

// Verify rows with per-column snapshots (MTP): every snapshot is the state the slot would hold had its row ended
// there, the live state and out are unchanged, and a slot rolled back to a snapshot continues exactly.
bool snapshot_case() {
    GdpBench g(300);
    bool ok = true;
    ok &= g.call("snapshots: warm-up decode", {{0, 1}, {1, 1}, {2, 1}, {3, 1}});
    constexpr int kColumns = 3; // rows of up to 4 tokens
    const std::int64_t cs = static_cast<std::int64_t>(kK - 1) * g.c, ss = static_cast<std::int64_t>(kH) * kDv * kDk;
    DeviceBuffer<std::uint16_t> snap_conv_d(std::vector<std::uint16_t>(static_cast<std::size_t>(cs * kColumns * kSlots), 0xffff));
    DeviceBuffer<float> snap_state_d(std::vector<float>(static_cast<std::size_t>(ss * kColumns * kSlots), NAN));
    ops::NemochonkGdpSnapshots snaps{
        Tensor(snap_conv_d.data, DType::BF16, {static_cast<std::int32_t>(g.c), kK - 1, kColumns, kSlots}),
        Tensor(snap_state_d.data, DType::FP32, {kDk * kDv, kH, kColumns, kSlots})};
    // Rows of 4, 3, 2 and 1 tokens (the last takes no snapshot), in both recurrent shapes.
    const std::vector<RowSpec> verify = {{0, 4}, {1, 3}, {2, 2}, {3, 1}};
    std::vector<ref::State> before = g.oracle;
    std::vector<int> start = g.cursor;
    ok &= g.call("snapshots: verify rows", verify, false, 0, &snaps);
    ok &= g.states("snapshots: live state after the verify rows");
    const auto conv_all = snap_conv_d.read();
    const auto state_all = snap_state_d.read();
    for (const RowSpec& r : verify) {
        const auto s = static_cast<std::size_t>(r.slot);
        for (int t = 0; t < std::min(r.count - 1, kColumns); ++t) {
            ref::State want = before[s];
            const int t0 = start[s], n = t + 1;
            (void)ref::gdp(widen(rows(g.q[s], g.cq, t0, n)), widen(rows(g.k[s], g.ck, t0, n)), widen(rows(g.v[s], g.cv, t0, n)),
                           widen(g.wq), widen(g.wk), widen(g.wv), widen(rows(g.decay[s], kH, t0, n)),
                           widen(rows(g.beta[s], kH * kN, t0, n)), widen(g.a_log), widen(g.dt_bias), g.dims, want, n);
            const std::size_t at = s * kColumns + static_cast<std::size_t>(t);
            const std::vector<float> st(state_all.begin() + static_cast<std::int64_t>(at) * ss, state_all.begin() + static_cast<std::int64_t>(at + 1) * ss);
            const std::vector<std::uint16_t> cw(conv_all.begin() + static_cast<std::int64_t>(at) * cs, conv_all.begin() + static_cast<std::int64_t>(at + 1) * cs);
            const std::string label = "snapshot slot " + std::to_string(r.slot) + " column " + std::to_string(t);
            ok &= compare(label + " state", widen(st), want.s, kDv * kDk, kStepGdp, kL2Gdp);
            ok &= conv_state_exact(label + " conv", cw, want.conv);
        }
    }
    // Roll slot 0 back to after its first token and slot 1 to after its second; both continue from there.
    for (const auto& [slot, column] : {std::pair<int, int>{0, 0}, std::pair<int, int>{1, 1}}) {
        ops::nemochonk_gdp_restore_column(snaps, column, slot, g.conv_t, g.state_t, nullptr);
        const auto s = static_cast<std::size_t>(slot);
        ref::State want = before[s];
        const int t0 = start[s], n = column + 1;
        (void)ref::gdp(widen(rows(g.q[s], g.cq, t0, n)), widen(rows(g.k[s], g.ck, t0, n)), widen(rows(g.v[s], g.cv, t0, n)),
                       widen(g.wq), widen(g.wk), widen(g.wv), widen(rows(g.decay[s], kH, t0, n)),
                       widen(rows(g.beta[s], kH * kN, t0, n)), widen(g.a_log), widen(g.dt_bias), g.dims, want, n);
        g.oracle[s] = want;
        g.cursor[s] = t0 + n;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    ok &= g.states("snapshots: after rolling slots 0 and 1 back");
    ok &= g.call("snapshots: decode after the rollback", {{0, 1}, {1, 1}, {2, 1}, {3, 1}});
    ok &= g.states("snapshots: state after decoding on");
    return ok;
}

bool gdp_case() {
    GdpBench g(100);
    bool ok = true;

    // ---- batched decode: one token per slot per call, from each slot's own nonzero state. B = 6 and 4 take the
    // whole-head recurrent shape (fused conv advance) on an 80+ SM card, B = 1..3 the 16-row shape + conv kernel.
    ok &= g.call("decode B=6 step 0", {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}});
    ok &= g.call("decode B=6 step 1 (slots out of order)", {{5, 1}, {2, 1}, {0, 1}, {4, 1}, {1, 1}, {3, 1}});
    ok &= g.call("decode B=4", {{0, 1}, {1, 1}, {2, 1}, {3, 1}});
    ok &= g.call("decode B=3", {{3, 1}, {4, 1}, {5, 1}});
    ok &= g.call("decode B=2", {{1, 1}, {4, 1}});
    ok &= g.call("decode B=1", {{2, 1}});
    // A loose host bound: max_len = T = 37 turns the chunked route on, but every row is shorter than the chunk
    // threshold, so the recurrent kernel does all of them (rows of 1, 15 and 20 tokens) and the chunked kernels exit.
    ok &= g.call("short rows with max_len = T", {{0, 1}, {2, 1}, {4, 20}, {5, 15}}, false, 37);
    ok &= g.states("after decode");

    // ---- a prefill row continuing a slot that was decoded: 300 tokens = 19 chunks of 16 (the last partial), two
    // superchunks of the workspace.
    ok &= g.call("prefill 300 continuing slot 2", {{2, 300}});
    ok &= g.states("after prefill 300");

    // ---- mixed calls: decode rows around a prefill row (the long row in the middle), an MTP-style short row of 5
    // (recurrent, several tokens), an empty row, and a row just over the chunk threshold.
    ok &= g.call("mixed decode + prefill 70", {{0, 1}, {3, 70}, {1, 1}, {5, 1}});
    ok &= g.call("mixed short 5 + 33 + empty + decode", {{4, 5}, {1, 33}, {0, 0}, {2, 1}});
    ok &= g.call("mixed two long rows", {{0, 40}, {5, 64}, {3, 1}});
    ok &= g.states("after mixed");

    // ---- the out dtype does not touch the state: a mixed call from the same state with FP32 and BF16 out.
    {
        const auto state0 = g.state_d->read();
        const auto conv0  = g.conv_d->read();
        const auto oracle0 = g.oracle;
        const auto cursor0 = g.cursor;
        ok &= g.call("mixed FP32 out", {{1, 1}, {4, 50}});
        const auto state_f32 = g.state_d->read();
        const auto conv_f32  = g.conv_d->read();
        g.state_d->write(state0);
        g.conv_d->write(conv0);
        g.oracle = oracle0;
        g.cursor = cursor0;
        ok &= g.call("mixed BF16 out", {{1, 1}, {4, 50}}, true);
        ok &= same_bits("state independent of the out dtype", g.state_d->read(), state_f32);
        ok &= same_bits("conv state independent of the out dtype", g.conv_d->read(), conv_f32);
    }

    // ---- splits: one sequence whole (slot 0) and split into rows across calls 1 + 40 + 5 + 54 (slot 1, shared with
    // other rows), both from zeroed slots and the same tokens: each matches the oracle and the other.
    g.zero_slot(0);
    g.zero_slot(1);
    g.q[1] = g.q[0], g.k[1] = g.k[0], g.v[1] = g.v[0], g.decay[1] = g.decay[0], g.beta[1] = g.beta[0];
    ok &= g.states("after zeroing slots 0 and 1");
    ok &= g.call("split: whole 100 (slot 0)", {{0, 100}});
    const std::vector<float> whole = g.last_f32;
    std::vector<float> split;
    auto take = [&](int from, int count) {
        split.insert(split.end(), g.last_f32.begin() + static_cast<std::int64_t>(from) * kH * kDv,
                     g.last_f32.begin() + static_cast<std::int64_t>(from + count) * kH * kDv);
    };
    ok &= g.call("split: 1", {{1, 1}, {3, 1}});
    take(0, 1);
    ok &= g.call("split: 40 next to decode rows", {{5, 1}, {1, 40}, {3, 1}});
    take(1, 40);
    ok &= g.call("split: 5", {{1, 5}});
    take(0, 5);
    ok &= g.call("split: 54", {{4, 1}, {1, 54}});
    take(1, 54);
    ok &= compare("split 1 + 40 + 5 + 54 o equals the whole call", widen(split), widen(whole), kH * kDv, kStepGdp, kL2Gdp);
    ok &= g.states("after splits");
    {
        const std::size_t ss = static_cast<std::size_t>(kH) * kDv * kDk;
        const auto s_all     = g.state_d->read();
        ok &= compare("split state equals the whole call's",
                      widen(std::vector<float>(s_all.begin() + ss, s_all.begin() + 2 * ss)),
                      widen(std::vector<float>(s_all.begin(), s_all.begin() + ss)), kDv * kDk, kStepGdp, kL2Gdp);
    }

    // ---- the gated norm in front of Wo, on a prefill's own o: FP32 o with a gate that is a strided slice, then
    // BF16 o in place.
    constexpr int kNormT = 37;
    ok &= g.call("prefill 37 for the gated norm", {{3, kNormT}});
    DeviceBuffer<float> pre_f32(g.last_f32);
    Tensor out_f32(pre_f32.data, DType::FP32, {kH * kDv, kNormT});
    std::vector<std::uint16_t> o_bf16_host(g.last_f32.size());
    for (std::size_t i = 0; i < o_bf16_host.size(); ++i) { o_bf16_host[i] = to_bf16(g.last_f32[i]); }
    DeviceBuffer<std::uint16_t> pre_bf16(o_bf16_host);
    Tensor out_bf16(pre_bf16.data, DType::BF16, {kH * kDv, kNormT});
    const int width = kH * kDv;
    const auto gate = random_bf16(static_cast<std::size_t>(width + 64) * kNormT, 300, -4.0F, 4.0F);
    const auto onorm = random_bf16(width, 301, -1.0F, 2.0F);
    DeviceBuffer<std::uint16_t> gate_d(gate), onorm_d(onorm);
    DeviceBuffer<std::uint16_t> y_d(std::vector<std::uint16_t>(static_cast<std::size_t>(width) * kNormT, 0xffff));
    const Tensor gate_t = Tensor(gate_d.data, DType::BF16, {width + 64, kNormT}).slice(0, 0, width);
    const Tensor onorm_t(onorm_d.data, DType::BF16, {width});
    Tensor y_t(y_d.data, DType::BF16, {width, kNormT});
    std::vector<std::uint16_t> gate_rows(static_cast<std::size_t>(width) * kNormT);
    for (int t = 0; t < kNormT; ++t) {
        std::copy_n(gate.begin() + static_cast<std::size_t>(t) * (width + 64), width, gate_rows.begin() + t * width);
    }
    const double eps = 1e-5;
    ops::nemochonk_gdp_gated_norm(out_f32, gate_t, onorm_t, kH, static_cast<float>(eps), y_t, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    ok &= compare("gdp gated norm (FP32 o)", widen(y_d.read()),
                  ref::gated_norm(widen(pre_f32.read()), widen(gate_rows), widen(onorm), kH, kDv, eps, kNormT), kDv,
                  kStepBf16, kL2Bf16);
    ops::nemochonk_gdp_gated_norm(out_bf16, gate_t, onorm_t, kH, static_cast<float>(eps), out_bf16, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    ok &= compare("gdp gated norm (BF16 o, in place)", widen(pre_bf16.read()),
                  ref::gated_norm(widen(o_bf16_host), widen(gate_rows), widen(onorm), kH, kDv, eps, kNormT), kDv,
                  kStepBf16, kL2Bf16);

    // ---- a new sequence in one slot leaves the others alone: zero slot 4, decode it and two others.
    g.zero_slot(4);
    ok &= g.call("first token of a zeroed slot next to running slots", {{2, 1}, {4, 1}, {5, 1}});
    ok &= g.states("after a zeroed slot's first token");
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
void gdp_with(const ops::NemochonkGdpDims& dims, std::int32_t conv_rows, std::int32_t max_len = 1,
              std::int32_t begin_count = 2, std::size_t workspace = 0) {
    auto* p    = reinterpret_cast<void*>(0x1000000);
    const int H = dims.heads, dk = dims.key_dim, dv = dims.value_dim, n = dims.householder, K = dims.conv_kernel;
    constexpr int T = 64;
    auto at = [&](std::size_t mb) { return static_cast<void*>(static_cast<char*>(p) + (mb << 20)); };
    Tensor q(at(0), DType::BF16, {H * dk, T}), k(at(1), DType::BF16, {H * n * dk, T}), v(at(2), DType::BF16, {H * n * dv, T});
    Tensor wq(at(3), DType::BF16, {K, H * dk}), wk(at(4), DType::BF16, {K, H * n * dk}), wv(at(5), DType::BF16, {K, H * n * dv});
    Tensor decay(at(6), DType::BF16, {H, T}), beta(at(7), DType::BF16, {H * n, T});
    Tensor a(at(8), DType::BF16, {H}), b(at(9), DType::BF16, {H});
    Tensor begin(at(10), DType::I32, {begin_count}), slot(at(11), DType::I32, {1});
    Tensor conv(at(12), DType::BF16, {conv_rows, K - 1, 2});
    Tensor state(at(40), DType::FP32, {dk, dv, H, 2}), out(at(60), DType::FP32, {H * dv, T});
    Tensor ws = workspace > 0 ? Tensor(at(80), DType::U8, {static_cast<std::int32_t>(workspace)}) : Tensor{};
    ops::nemochonk_gdp(q, k, v, wq, wk, wv, decay, beta, a, b, dims, begin, slot, max_len, conv, state, out, ws, nullptr);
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
    ok &= snapshot_case();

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
    ok &= refuses("nemochonk_gdp with max_len above T", [] {
        ops::NemochonkGdpDims d;
        gdp_with(d, static_cast<std::int32_t>(ops::nemochonk_gdp_conv_channels(d)), 65);
    });
    ok &= refuses("nemochonk_gdp with row_begin not [B+1]", [] {
        ops::NemochonkGdpDims d;
        gdp_with(d, static_cast<std::int32_t>(ops::nemochonk_gdp_conv_channels(d)), 1, 3);
    });
    ok &= refuses("nemochonk_gdp with a workspace smaller than nemochonk_gdp_workspace_bytes", [] {
        ops::NemochonkGdpDims d;
        const std::size_t need = ops::nemochonk_gdp_workspace_bytes(d, 64, 1, 64);
        gdp_with(d, static_cast<std::int32_t>(ops::nemochonk_gdp_conv_channels(d)), 64, 2, need - 16);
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
