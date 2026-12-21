// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// NemoChonk's DSA ops (include/ninfer/ops/nemochonk_dsa.h) at the model's shapes (16 query heads and one KV head of
// 256, indexer 4 x 128, top_k 2048) against the FP64 oracles of nemochonk_dsa_ref.h:
//   * dsa_store: the FP8 codes and scales bit for bit (edge values: zero blocks, BF16 subnormals, 1e30, ties), the
//     BF16 stores as copies, padded input strides, untouched neighbours;
//   * dsa_select: counts, ascending distinct positions with -1 padding, every query that sees <= top_k keys keeping
//     them all, and otherwise a selection that the FP64 scores accept up to FP32 rounding (exactly, for exact ties:
//     the lower positions win);
//   * dsa_attention: on the GPU's own selection, against FP64 softmax attention over the dequantized store;
// over a prefill in several chunks (contexts below and above top_k, workspace for only part of a chunk), decode
// steps, a 30000-key context (several blocks per query row in the radix select), FP8 and BF16 stores. Also
// ops::layer_norm at the indexer's widths (3072 and 128, eps 1e-6), which the model uses for both indexer norms.

#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/nemochonk_dsa.h"
#include "core/device.h"
#include "nemochonk_dsa_ref.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
namespace dsa = ninfer::ops::nemochonk;
namespace ref = ninfer::test::nemochonk_dsa_ref;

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

template <class T> struct DeviceBuffer {
    T* data           = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n) { CHECK_CUDA(cudaMalloc(&data, std::max<std::size_t>(n, 1) * sizeof(T))); }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) { upload(host); }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }
    void upload(const std::vector<T>& host, std::size_t at = 0) {
        CHECK_CUDA(cudaMemcpy(data + at, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    [[nodiscard]] std::vector<T> read() const {
        std::vector<T> host(count);
        CHECK_CUDA(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

ref::Vec values_of(const std::vector<std::uint16_t>& bits) {
    ref::Vec out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) { out[i] = from_bf16(bits[i]); }
    return out;
}

std::vector<std::uint16_t> random_bf16(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<std::uint16_t> out(n);
    for (auto& v : out) { v = to_bf16(dist(rng)); }
    return out;
}

constexpr int kD = dsa::kDsaHeadDim, kH = dsa::kDsaHeads, kI = dsa::kDsaIndexDim, kIH = dsa::kDsaIndexHeads;

// A device DsaCache of `capacity` positions, its bytes filled with a sentinel so untouched positions are visible.
struct Cache {
    bool kv_fp8, idx_fp8;
    std::int32_t cap;
    DeviceBuffer<std::uint8_t> k, v, ik;
    DeviceBuffer<float> ks, vs, is;
    dsa::DsaCache view;
    Cache(std::int32_t capacity, bool kv8, bool idx8)
        : kv_fp8(kv8), idx_fp8(idx8), cap(capacity), k(static_cast<std::size_t>(capacity) * kD * (kv8 ? 1 : 2)),
          v(static_cast<std::size_t>(capacity) * kD * (kv8 ? 1 : 2)), ik(static_cast<std::size_t>(capacity) * kI * (idx8 ? 1 : 2)),
          ks(static_cast<std::size_t>(capacity) * 2), vs(static_cast<std::size_t>(capacity) * 2), is(static_cast<std::size_t>(capacity)) {
        for (auto* b : {&k, &v, &ik}) { CHECK_CUDA(cudaMemset(b->data, 0x5a, b->count)); }
        for (auto* b : {&ks, &vs, &is}) { CHECK_CUDA(cudaMemset(b->data, 0x5a, b->count * sizeof(float))); }
        const DType kvt = kv8 ? DType::FP8_E4M3FN : DType::BF16, it = idx8 ? DType::FP8_E4M3FN : DType::BF16;
        view.k           = Tensor(k.data, kvt, {kD, capacity});
        view.v           = Tensor(v.data, kvt, {kD, capacity});
        view.index_k     = Tensor(ik.data, it, {kI, capacity});
        if (kv8) {
            view.k_scale = Tensor(ks.data, DType::FP32, {2, capacity});
            view.v_scale = Tensor(vs.data, DType::FP32, {2, capacity});
        }
        if (idx8) { view.index_scale = Tensor(is.data, DType::FP32, {capacity}); }
    }
};

int failures = 0;

bool expect(bool cond, const std::string& what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
    return cond;
}

// The cache's positions [from, from + n) against the oracle's coding of the same tokens (bytes and scales exact),
// or the BF16 inputs themselves for a BF16 store. `k`, `v`, `ik` are the tokens' BF16 bits, token-major.
bool check_store(const Cache& c, std::int32_t from, std::int32_t n, const std::vector<std::uint16_t>& k,
                 const std::vector<std::uint16_t>& v, const std::vector<std::uint16_t>& ik, const std::string& label) {
    const auto kb = c.k.read(), vb = c.v.read(), ib = c.ik.read();
    const auto ksc = c.ks.read(), vsc = c.vs.read(), isc = c.is.read();
    auto check_part = [&](const std::vector<std::uint8_t>& bytes, const std::vector<float>& scales,
                          const std::vector<std::uint16_t>& in, int width, int blocks, bool fp8, double floor,
                          const char* name) {
        const ref::Coded coded = fp8 ? ref::code_blocks(values_of(in), static_cast<std::size_t>(width / blocks), floor) : ref::Coded{};
        for (std::int32_t t = 0; t < n; ++t) {
            const std::size_t p = static_cast<std::size_t>(from + t);
            for (int i = 0; i < width; ++i) {
                const std::size_t at = static_cast<std::size_t>(t) * width + i;
                if (fp8) {
                    if (bytes[p * width + i] != coded.codes[at]) {
                        std::fprintf(stderr, "  %s token %d [%d]: code %02x, oracle %02x (x %.9g)\n", name, t, i,
                                     bytes[p * width + i], coded.codes[at], from_bf16(in[at]));
                        return false;
                    }
                } else {
                    std::uint16_t got;
                    std::memcpy(&got, &bytes[(p * width + i) * 2], 2);
                    if (got != in[at]) { return false; }
                }
            }
            if (fp8) {
                for (int b = 0; b < blocks; ++b) {
                    const float want = static_cast<float>(std::ldexp(1.0, coded.exponents[static_cast<std::size_t>(t) * blocks + b]));
                    if (std::memcmp(&scales[p * blocks + b], &want, 4) != 0) {
                        std::fprintf(stderr, "  %s token %d block %d: scale %.9g, oracle %.9g\n", name, t, b,
                                     scales[p * blocks + b], want);
                        return false;
                    }
                }
            }
        }
        return true;
    };
    const bool ok = check_part(kb, ksc, k, kD, 2, c.kv_fp8, 0.0, "k") && check_part(vb, vsc, v, kD, 2, c.kv_fp8, 0.0, "v") &&
                    check_part(ib, isc, ik, kI, 1, c.idx_fp8, ref::kIndexerAmaxFloor, "index_k");
    return expect(ok, label + ": store matches the oracle's coding");
}

// ------------------------------------------------------------------------------------------- dsa_store edge values

void store_edge_case(bool fp8) {
    const std::string label = std::string("dsa_store edges ") + (fp8 ? "FP8" : "BF16");
    constexpr std::int32_t cap = 16, start = 3, T = 9, stride = kD + 24; // padded k/v token stride
    std::mt19937 rng(11);
    std::vector<std::uint16_t> k(static_cast<std::size_t>(T) * kD), v(k.size()), ik(static_cast<std::size_t>(T) * kI);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const float ties[] = {448.0f, -1.0625f, 1.1875f, 3.0f / 1024, 1.0f / 1024, -1.0f / 1024, 5.0f / 1024, 248.0f, 1.3125f, 0.0f};
    auto fill = [&](std::vector<std::uint16_t>& dst, int width, int t, int kind) {
        for (int i = 0; i < width; ++i) {
            float x = normal(rng);
            switch (kind) {
            case 0: x = 0.0f; break;                                  // amax 0: scale 2^-127
            case 1: x = i < 128 ? 0.0f : x; break;                    // one zero block
            case 2: x *= 1e-39f; break;                               // BF16 subnormals
            case 3: x *= 1e-12f; break;                               // below the indexer floor
            case 4: x *= 1e30f; break;                                // huge
            case 5: x = i % 64 < 10 ? ties[i % 64] * (i >= 128 ? 2.0f : 1.0f) : x; break; // ties to even
            case 6: x = i < 128 ? 450.0f : -896.0f; break;            // scale 2 by rounding up / exactly
            default: x *= 0.01f; break;
            }
            dst[static_cast<std::size_t>(t) * width + i] = to_bf16(x);
        }
    };
    for (int t = 0; t < T; ++t) {
        fill(k, kD, t, t);
        fill(v, kD, t, (t + 3) % T);
        fill(ik, kI, t, (t + 5) % T);
    }
    std::vector<std::uint16_t> k_padded(static_cast<std::size_t>(T) * stride, 0x7fc0), v_padded(k_padded);
    for (int t = 0; t < T; ++t) {
        std::copy_n(k.begin() + t * kD, kD, k_padded.begin() + static_cast<std::ptrdiff_t>(t) * stride);
        std::copy_n(v.begin() + t * kD, kD, v_padded.begin() + static_cast<std::ptrdiff_t>(t) * stride);
    }
    DeviceBuffer<std::uint16_t> dk(k_padded), dv(v_padded), dik(ik);
    Tensor tk(dk.data, DType::BF16, {kD, T}), tv(dv.data, DType::BF16, {kD, T}), tik(dik.data, DType::BF16, {kI, T});
    tk.nb[1] = tv.nb[1] = static_cast<std::int64_t>(stride) * 2;
    tk.nb[2] = tv.nb[2] = tk.nb[1] * T;
    tk.nb[3] = tv.nb[3] = tk.nb[2];
    Cache cache(cap, fp8, fp8);
    dsa::dsa_store(tk, tv, tik, start, cache.view, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    bool ok = check_store(cache, start, T, k, v, ik, label);
    // Positions outside start .. start + T - 1 keep the sentinel.
    const auto kb = cache.k.read();
    const std::size_t per = fp8 ? kD : 2 * kD;
    for (std::size_t i = 0; i < kb.size(); ++i) {
        const std::size_t p = i / per;
        if ((p < static_cast<std::size_t>(start) || p >= static_cast<std::size_t>(start + T)) && kb[i] != 0x5a) {
            ok = expect(false, label + ": a position outside the call was written");
            break;
        }
    }
    if (ok) { std::printf("ok %s (zero, subnormal, 1e30 and tie blocks, padded stride)\n", label.c_str()); }
}

// ------------------------------------------------------------------------------------------- the pipeline

struct Step {
    std::int32_t tokens;
    bool compute; // false: store only (fill context cheaply)
};

struct Errors {
    double attn_worst = 0.0; // worst |err| / (2^-8 |ref| + 1e-4 max|v|) over checked outputs
    int swaps         = 0;   // selected keys that differ from the FP64 top-k (near ties)
    int checked       = 0;
};

// One query's selection against the FP64 scores. Returns false on a failure.
bool check_selection(const ref::State& st, const ref::Vec& qc_t, const double* wi_t, std::int32_t n, std::int32_t top_k,
                     const std::int32_t* got, std::int32_t count, bool exact, Errors& err, const std::string& where) {
    if (count != std::min(n, top_k)) { return expect(false, where + ": count " + std::to_string(count)); }
    for (std::int32_t j = 0; j < top_k; ++j) {
        if (j < count) {
            if (got[j] < 0 || got[j] >= n || (j > 0 && got[j] <= got[j - 1])) {
                return expect(false, where + ": positions not ascending, distinct and visible at slot " + std::to_string(j));
            }
        } else if (got[j] != -1) {
            return expect(false, where + ": padding slot " + std::to_string(j) + " is not -1");
        }
    }
    if (n <= top_k) {
        for (std::int32_t j = 0; j < n; ++j) {
            if (got[j] != j) { return expect(false, where + ": a query seeing <= top_k keys must keep them all"); }
        }
        return true;
    }
    ref::Dims d;
    const ref::Vec scores = ref::index_scores(qc_t.data(), wi_t, st.index_k, n, d);
    const ref::Vec mags   = ref::index_score_magnitudes(qc_t.data(), wi_t, st.index_k, n, d);
    const std::vector<std::int32_t> want = ref::select_top_k(scores, n, top_k);
    if (exact) {
        if (!std::equal(want.begin(), want.end(), got)) {
            return expect(false, where + ": exact ties must keep the lower positions");
        }
        return true;
    }
    // FP32 evaluation error of one score: <= (128 + 4) * 2^-24 * (sum of |terms|) (each term is exact in FP32: an
    // E4M3 or BF16 key value times an FP32 query value of at most 8 significant bits).
    auto tol = [&](std::int32_t s) { return 132.0 * std::ldexp(1.0, -24) * mags[static_cast<std::size_t>(s)] + 1e-30; };
    std::vector<char> kept(static_cast<std::size_t>(n), 0);
    for (std::int32_t j = 0; j < count; ++j) { kept[static_cast<std::size_t>(got[j])] = 1; }
    std::vector<double> sorted(scores.begin(), scores.end());
    std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(), std::greater<>());
    const double threshold = sorted[static_cast<std::size_t>(top_k - 1)];
    std::int32_t thr_pos = 0;
    for (std::int32_t s = 0; s < n; ++s) {
        if (scores[static_cast<std::size_t>(s)] == threshold) { thr_pos = s; break; }
    }
    for (std::int32_t s = 0; s < n; ++s) {
        const double sc = scores[static_cast<std::size_t>(s)];
        const double slack = tol(s) + tol(thr_pos);
        if (kept[static_cast<std::size_t>(s)] ? sc < threshold - slack : sc > threshold + slack) {
            return expect(false, where + ": position " + std::to_string(s) + " (score " + std::to_string(sc) +
                                     ", threshold " + std::to_string(threshold) + ") wrongly " +
                                     (kept[static_cast<std::size_t>(s)] ? "kept" : "dropped"));
        }
    }
    for (std::int32_t p : want) { err.swaps += kept[static_cast<std::size_t>(p)] ? 0 : 1; }
    return true;
}

// Sparse attention of one query on the GPU's selection against FP64. BF16 output rounding is <= 2^-9 relative;
// the FP32 logits, softmax and sum add about 1e-6 of max|v|. Bound: 2^-8 |ref| + 1e-4 max|v|.
bool check_attention(const ref::State& st, const double* q_t, const std::int32_t* got, std::int32_t count,
                     const std::uint16_t* out_t, double vmax, Errors& err, const std::string& where) {
    ref::Dims d;
    const std::vector<std::int32_t> sel(got, got + count);
    const ref::Vec want = ref::attend(q_t, st.k, st.v, sel, d);
    for (int i = 0; i < kH * kD; ++i) {
        const double g = from_bf16(out_t[i]);
        const double bound = std::ldexp(std::abs(want[static_cast<std::size_t>(i)]), -8) + 1e-4 * vmax;
        const double e     = std::abs(g - want[static_cast<std::size_t>(i)]);
        err.attn_worst = std::max(err.attn_worst, e / bound);
        if (!std::isfinite(g) || e > bound) {
            return expect(false, where + ": head " + std::to_string(i / kD) + " dim " + std::to_string(i % kD) + " got " +
                                     std::to_string(g) + ", FP64 " + std::to_string(want[static_cast<std::size_t>(i)]));
        }
    }
    return true;
}

void pipeline_case(const std::string& label, bool kv_fp8, bool idx_fp8, const std::vector<Step>& steps,
                   std::int32_t top_k, std::int32_t select_rows, bool tie_keys, std::uint32_t seed) {
    std::int32_t capacity = 0;
    for (const Step& s : steps) { capacity += s.tokens; }
    Cache cache(capacity, kv_fp8, idx_fp8);
    ref::State st;
    ref::Dims dims;
    dims.top_k = top_k;
    std::mt19937 rng(seed);
    // Distinct indexer keys for the tie case: every key is one of five vectors, so scores tie exactly.
    std::vector<std::vector<std::uint16_t>> patterns;
    for (int i = 0; i < 5; ++i) { patterns.push_back(random_bf16(kI, rng, -2.0f, 2.0f)); }
    Errors err;
    double vmax  = 0.0;
    bool ok      = true;
    std::int32_t start = 0;
    for (const Step& step : steps) {
        const std::int32_t T = step.tokens;
        const auto k = random_bf16(static_cast<std::size_t>(T) * kD, rng, -1.0f, 1.0f);
        const auto v = random_bf16(static_cast<std::size_t>(T) * kD, rng, -1.0f, 1.0f);
        std::vector<std::uint16_t> ik;
        if (tie_keys) {
            for (std::int32_t t = 0; t < T; ++t) {
                const auto& p = patterns[static_cast<std::size_t>((start + t) % 5)];
                ik.insert(ik.end(), p.begin(), p.end());
            }
        } else {
            ik = random_bf16(static_cast<std::size_t>(T) * kI, rng, -2.0f, 2.0f);
        }
        for (auto b : v) { vmax = std::max(vmax, static_cast<double>(std::abs(from_bf16(b)))); }
        DeviceBuffer<std::uint16_t> dk(k), dv(v), dik(ik);
        const Tensor tk(dk.data, DType::BF16, {kD, T}), tv(dv.data, DType::BF16, {kD, T}), tik(dik.data, DType::BF16, {kI, T});
        dsa::dsa_store(tk, tv, tik, start, cache.view, nullptr);
        ref::store(st, values_of(k), values_of(v), values_of(ik), T, kv_fp8, idx_fp8, dims);
        if (!step.compute) {
            start += T;
            continue;
        }
        const auto q  = random_bf16(static_cast<std::size_t>(T) * kH * kD, rng, -4.0f, 4.0f);
        const auto qi = random_bf16(static_cast<std::size_t>(T) * kIH * kI, rng, -1.0f, 1.0f);
        const auto wi = random_bf16(static_cast<std::size_t>(T) * kIH, rng, -1.0f, 1.0f);
        DeviceBuffer<std::uint16_t> dq(q), dqi(qi), dwi(wi), dout(static_cast<std::size_t>(T) * kH * kD);
        DeviceBuffer<std::int32_t> dind(static_cast<std::size_t>(T) * top_k), dcnt(static_cast<std::size_t>(T));
        const std::size_t sel_bytes =
            dsa::dsa_select_workspace_bytes(std::min(T, select_rows), start + T);
        const std::size_t attn_bytes = dsa::dsa_attention_workspace_bytes(T, top_k);
        DeviceBuffer<std::uint8_t> sel_ws(sel_bytes), attn_ws(std::max<std::size_t>(attn_bytes, 1));
        const Tensor tq(dq.data, DType::BF16, {kD, kH, T}), tqi(dqi.data, DType::BF16, {kI, kIH, T}),
            twi(dwi.data, DType::BF16, {kIH, T});
        Tensor tind(dind.data, DType::I32, {top_k, T}), tcnt(dcnt.data, DType::I32, {T}),
            tout(dout.data, DType::BF16, {kH * kD, T});
        Tensor tsel_ws(sel_ws.data, DType::U8, {static_cast<std::int32_t>(sel_bytes)});
        Tensor tattn_ws(attn_ws.data, DType::U8, {static_cast<std::int32_t>(std::max<std::size_t>(attn_bytes, 1))});
        dsa::dsa_select(tqi, twi, cache.view, start, top_k, tsel_ws, tind, tcnt, nullptr);
        dsa::dsa_attention(tq, cache.view, tind, tcnt, tattn_ws, tout, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        ok &= check_store(cache, start, T, k, v, ik, label + " step at " + std::to_string(start));

        const auto ind = dind.read();
        const auto cnt = dcnt.read();
        const auto out = dout.read();
        const ref::Vec qd = values_of(q), wid = values_of(wi);
        const ref::Vec qc = ref::index_queries(values_of(qi), idx_fp8, dims);
        for (std::int32_t t = 0; t < T && ok; ++t) {
            const std::int32_t n = start + t + 1;
            const bool near_k    = std::abs(n - top_k) <= 1;
            if (!(T <= 64 || t % 97 == 0 || t >= T - 3 || near_k)) { continue; }
            const std::string where = label + " query " + std::to_string(n - 1);
            const ref::Vec qc_t(qc.begin() + static_cast<std::ptrdiff_t>(t) * kIH * kI,
                                qc.begin() + static_cast<std::ptrdiff_t>(t + 1) * kIH * kI);
            ok &= check_selection(st, qc_t, wid.data() + static_cast<std::size_t>(t) * kIH, n, top_k,
                                  ind.data() + static_cast<std::size_t>(t) * top_k, cnt[static_cast<std::size_t>(t)],
                                  tie_keys, err, where);
            if (!ok) { break; }
            ok &= check_attention(st, qd.data() + static_cast<std::size_t>(t) * kH * kD,
                                  ind.data() + static_cast<std::size_t>(t) * top_k, cnt[static_cast<std::size_t>(t)],
                                  out.data() + static_cast<std::size_t>(t) * kH * kD, vmax, err, where);
            ++err.checked;
        }
        start += T;
    }
    if (ok) {
        std::printf("ok %s (%d queries checked, %d near-tie swaps in the top-%d, attention error <= %.2f of bound)\n",
                    label.c_str(), err.checked, err.swaps, top_k, err.attn_worst);
    }
}

// ------------------------------------------------------------------------------------------- layer_norm

void layer_norm_case(int d, int rows, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(d) * rows), w(static_cast<std::size_t>(d)), b(w.size());
    for (int r = 0; r < rows; ++r) {
        const float offset = 0.5f * normal(rng), scale = std::exp(normal(rng));
        for (int i = 0; i < d; ++i) { x[static_cast<std::size_t>(r) * d + i] = to_bf16(offset + scale * normal(rng)); }
    }
    for (int i = 0; i < d; ++i) {
        w[static_cast<std::size_t>(i)] = to_bf16(1.0f + 0.2f * normal(rng));
        b[static_cast<std::size_t>(i)] = to_bf16(0.1f * normal(rng));
    }
    DeviceBuffer<std::uint16_t> dx(x), dw(w), db(b), dout(x.size());
    const Tensor tx(dx.data, DType::BF16, {d, rows}), tw(dw.data, DType::BF16, {d}), tb(db.data, DType::BF16, {d});
    Tensor tout(dout.data, DType::BF16, {d, rows});
    ops::layer_norm(tx, tw, tb, 1e-6f, tout, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto out  = dout.read();
    const ref::Vec want = ref::layer_norm(values_of(x), values_of(w), values_of(b), static_cast<std::size_t>(d), 1e-6);
    // BF16 output rounding (2^-9 relative) plus FP32 statistics: 2^-8 |ref| + 2^-12 of the row's largest |ref|.
    for (int r = 0; r < rows; ++r) {
        double row_max = 0.0;
        for (int i = 0; i < d; ++i) { row_max = std::max(row_max, std::abs(want[static_cast<std::size_t>(r) * d + i])); }
        for (int i = 0; i < d; ++i) {
            const std::size_t at = static_cast<std::size_t>(r) * d + i;
            const double e       = std::abs(from_bf16(out[at]) - want[at]);
            if (e > std::ldexp(std::abs(want[at]), -8) + std::ldexp(row_max, -12)) {
                expect(false, "layer_norm D " + std::to_string(d) + " row " + std::to_string(r) + " col " + std::to_string(i));
                return;
            }
        }
    }
    std::printf("ok layer_norm [%d, %d] eps 1e-6 (the indexer norms)\n", d, rows);
}

// ------------------------------------------------------------------------------------------- cache validation

// dsa_store and dsa_select refuse a cache whose tensors are shaped right but unallocated (null data) or not packed,
// before anything is launched. Each case breaks one tensor of an otherwise valid FP8 cache.
void invalid_cache_case() {
    constexpr std::int32_t cap = 16, T = 1, top_k = 4;
    DeviceBuffer<std::uint16_t> k(static_cast<std::size_t>(kD) * T), v(k.count), ik(static_cast<std::size_t>(kI) * T);
    DeviceBuffer<std::uint16_t> qi(static_cast<std::size_t>(kI) * kIH * T), wi(static_cast<std::size_t>(kIH) * T);
    DeviceBuffer<std::int32_t> idx(static_cast<std::size_t>(top_k) * T), cnt(T);
    DeviceBuffer<std::uint8_t> ws(std::max<std::size_t>(dsa::dsa_select_workspace_bytes(T, cap), 1));
    for (auto* b : {&k, &v, &ik, &qi, &wi}) { CHECK_CUDA(cudaMemset(b->data, 0, b->count * 2)); }
    const Tensor tk(k.data, DType::BF16, {kD, T}), tv(v.data, DType::BF16, {kD, T}), tik(ik.data, DType::BF16, {kI, T});
    const Tensor tqi(qi.data, DType::BF16, {kI, kIH, T}), twi(wi.data, DType::BF16, {kIH, T});
    Tensor tidx(idx.data, DType::I32, {top_k, T}), tcnt(cnt.data, DType::I32, {T});
    Tensor tws(ws.data, DType::U8, {static_cast<std::int32_t>(ws.count)});
    const std::function<void(dsa::DsaCache&)> breaks[] = {
        [](dsa::DsaCache& c) { c.k.data = nullptr; },
        [](dsa::DsaCache& c) { c.v.data = nullptr; },
        [](dsa::DsaCache& c) { c.index_k.data = nullptr; },
        [](dsa::DsaCache& c) { c.index_scale.nb[0] = 8; }, // every other float: shaped [capacity], not packed
    };
    const char* names[] = {"null k", "null v", "null index_k", "strided index_scale"};
    for (int i = 0; i < 4; ++i) {
        Cache cache(cap, true, true);
        breaks[i](cache.view);
        bool store_refused = false, select_refused = false;
        try {
            dsa::dsa_store(tk, tv, tik, 0, cache.view, nullptr);
        } catch (const std::invalid_argument&) { store_refused = true; }
        try {
            dsa::dsa_select(tqi, twi, cache.view, 0, top_k, tws, tidx, tcnt, nullptr);
        } catch (const std::invalid_argument&) { select_refused = true; }
        // dsa_select reads only the indexer half of the cache, so a broken k or v is dsa_store's alone to refuse.
        const bool select_reads = i >= 2;
        expect(store_refused && select_refused == select_reads,
               std::string("cache validation: ") + names[i] + " refused by dsa_store" +
                   (select_reads ? " and dsa_select" : ""));
    }

    // A null indices or counts output (select) or input (attention), with a valid cache.
    DeviceBuffer<std::uint16_t> q(static_cast<std::size_t>(kD) * kH * T), out(static_cast<std::size_t>(kD) * kH * T);
    DeviceBuffer<std::uint8_t> aws(std::max<std::size_t>(dsa::dsa_attention_workspace_bytes(T, top_k), 1));
    const Tensor tq(q.data, DType::BF16, {kD, kH, T});
    Tensor tout(out.data, DType::BF16, {kD * kH, T});
    Tensor taws(aws.data, DType::U8, {static_cast<std::int32_t>(aws.count)});
    Cache cache(cap, true, true);
    for (const bool null_indices : {true, false}) {
        Tensor bad_idx = tidx, bad_cnt = tcnt;
        (null_indices ? bad_idx : bad_cnt).data = nullptr;
        bool select_refused = false, attention_refused = false;
        try {
            dsa::dsa_select(tqi, twi, cache.view, 0, top_k, tws, bad_idx, bad_cnt, nullptr);
        } catch (const std::invalid_argument&) { select_refused = true; }
        try {
            dsa::dsa_attention(tq, cache.view, bad_idx, bad_cnt, taws, tout, nullptr);
        } catch (const std::invalid_argument&) { attention_refused = true; }
        expect(select_refused && attention_refused, std::string("null ") + (null_indices ? "indices" : "counts") +
                                                        " refused by dsa_select and dsa_attention");
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("ok cache and selection validation (null and strided tensors refused)\n");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    invalid_cache_case();
    layer_norm_case(3072, 37, 1);
    layer_norm_case(128, 300, 2);
    store_edge_case(true);
    store_edge_case(false);
    // Prefill in two chunks of 1500 (the second crosses top_k = 2048 at its 548th query) with workspace for 256
    // queries at a time, then decode steps over 3000 keys.
    pipeline_case("FP8 KV + FP8 indexer, 2 x 1500 + 3 decode", true, true,
                  {{1500, true}, {1500, true}, {1, true}, {1, true}, {1, true}}, 2048, 256, false, 101);
    // The MTP layer's BF16 stores: a full first chunk of 2048 (every query keeps all), then 600 more, then decode.
    pipeline_case("BF16 KV + BF16 indexer, 2048 + 600 + 2 decode", false, false,
                  {{2048, true}, {600, true}, {1, true}, {1, true}}, 2048, 1 << 20, false, 102);
    // Exact ties: five distinct indexer keys repeated, so the threshold falls inside a group of equal scores.
    pipeline_case("FP8 exact ties, 2500 + 1 decode", true, true, {{2500, true}, {1, true}}, 2048, 1 << 20, true, 103);
    // A 30000-key context: each query row is split over several radix-select blocks; T = 3 then decode.
    pipeline_case("FP8, 30000-key context, T 3 + decode", true, true, {{30000, false}, {3, true}, {1, true}}, 2048,
                  1 << 20, false, 104);
    // Small top_k, as the golden vectors: 12 keys, top 5.
    pipeline_case("FP8 top_k 5, 8 + 4 decode", true, true, {{8, true}, {1, true}, {1, true}, {1, true}, {1, true}}, 5,
                  1 << 20, false, 105);
    pipeline_case("BF16 KV + FP8 indexer, 37 + decode", false, true, {{37, true}, {1, true}}, 16, 4, false, 106);
    std::printf("%s nemochonk_dsa\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
