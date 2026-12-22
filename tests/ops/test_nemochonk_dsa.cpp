// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// NemoChonk's DSA ops (include/ninfer/ops/nemochonk_dsa.h) at the model's shapes (16 query heads and one KV head of
// 256, indexer 4 x 128, top_k 2048) against the batched FP64 oracle of nemochonk_dsa_ref.h (per-column lane slot and
// position; tests/ops/nemochonk_dsa_reference_test.cpp checks it against the single-sequence oracle):
//   * dsa_store: the FP8 codes and scales bit for bit (edge values: zero blocks, BF16 subnormals, 1e30, ties), the
//     BF16 stores as copies, padded input strides, columns in different slots, a skipped column outside the cache,
//     untouched neighbours;
//   * dsa_select: counts, ascending distinct positions with -1 padding, every column that sees <= top_k keys keeping
//     them all, and otherwise a selection that the FP64 scores accept up to FP32 rounding (exactly, for exact ties:
//     the lower positions win), on both scoring paths (SIMT for small groups, tensor cores for 16+ columns);
//   * dsa_attention: on the GPU's own selection, against FP64 softmax attention over the dequantized store;
// over a prefill in several chunks (contexts below and above top_k, workspace for only part of a chunk), decode
// steps, a 30000-key context (several blocks per column in the radix select), FP8 and BF16 stores; several lanes of
// different lengths in one call (B decode columns, decode mixed with a prefill row, a lane restarting in a slot);
// the CUDA-graph rule (max_keys = capacity gives identical outputs; a captured graph replayed with growing
// positions). Also ops::layer_norm at the indexer's widths (3072 and 128, eps 1e-6), used for both indexer norms.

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

// A device DsaCache of `slots` lanes x `capacity` positions, its bytes filled with a sentinel so untouched positions
// are visible.
struct Cache {
    bool kv_fp8, idx_fp8;
    std::int32_t cap, slots;
    DeviceBuffer<std::uint8_t> k, v, ik;
    DeviceBuffer<float> ks, vs, is;
    dsa::DsaCache view;
    Cache(std::int32_t capacity, std::int32_t n_slots, bool kv8, bool idx8)
        : kv_fp8(kv8), idx_fp8(idx8), cap(capacity), slots(n_slots),
          k(static_cast<std::size_t>(capacity) * n_slots * kD * (kv8 ? 1 : 2)),
          v(static_cast<std::size_t>(capacity) * n_slots * kD * (kv8 ? 1 : 2)),
          ik(static_cast<std::size_t>(capacity) * n_slots * kI * (idx8 ? 1 : 2)),
          ks(static_cast<std::size_t>(capacity) * n_slots * 2), vs(static_cast<std::size_t>(capacity) * n_slots * 2),
          is(static_cast<std::size_t>(capacity) * n_slots) {
        for (auto* b : {&k, &v, &ik}) { CHECK_CUDA(cudaMemset(b->data, 0x5a, b->count)); }
        for (auto* b : {&ks, &vs, &is}) { CHECK_CUDA(cudaMemset(b->data, 0x5a, b->count * sizeof(float))); }
        const DType kvt = kv8 ? DType::FP8_E4M3FN : DType::BF16, it = idx8 ? DType::FP8_E4M3FN : DType::BF16;
        view.k       = Tensor(k.data, kvt, {kD, capacity, n_slots});
        view.v       = Tensor(v.data, kvt, {kD, capacity, n_slots});
        view.index_k = Tensor(ik.data, it, {kI, capacity, n_slots});
        if (kv8) {
            view.k_scale = Tensor(ks.data, DType::FP32, {2, capacity, n_slots});
            view.v_scale = Tensor(vs.data, DType::FP32, {2, capacity, n_slots});
        }
        if (idx8) { view.index_scale = Tensor(is.data, DType::FP32, {capacity, n_slots}); }
    }
};

struct CacheBytes {
    std::vector<std::uint8_t> k, v, ik;
    std::vector<float> ks, vs, is;
    explicit CacheBytes(const Cache& c) : k(c.k.read()), v(c.v.read()), ik(c.ik.read()), ks(c.ks.read()), vs(c.vs.read()), is(c.is.read()) {}
};

int failures = 0;

bool expect(bool cond, const std::string& what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
    return cond;
}

// Column t of the call's inputs (`k`, `v`, `ik` BF16 bits, token-major) against cache column (slot, pos): the
// oracle's coding bit for bit (bytes and scales), or the BF16 inputs themselves for a BF16 store.
bool check_column(const Cache& c, const CacheBytes& bytes, std::int32_t slot, std::int32_t pos, std::size_t t,
                  const std::vector<std::uint16_t>& k, const std::vector<std::uint16_t>& v,
                  const std::vector<std::uint16_t>& ik, const std::string& label) {
    const std::size_t p = static_cast<std::size_t>(slot) * c.cap + pos; // the cache column
    auto check_part = [&](const std::vector<std::uint8_t>& stored, const std::vector<float>& scales,
                          const std::vector<std::uint16_t>& in, int width, int blocks, bool fp8, double floor,
                          const char* name) {
        const std::vector<std::uint16_t> col(in.begin() + static_cast<std::ptrdiff_t>(t * width),
                                             in.begin() + static_cast<std::ptrdiff_t>((t + 1) * width));
        const ref::Coded coded = fp8 ? ref::code_blocks(values_of(col), static_cast<std::size_t>(width / blocks), floor) : ref::Coded{};
        for (int i = 0; i < width; ++i) {
            if (fp8) {
                if (stored[p * width + i] != coded.codes[static_cast<std::size_t>(i)]) {
                    std::fprintf(stderr, "  %s column %zu (slot %d pos %d) [%d]: code %02x, oracle %02x (x %.9g)\n", name, t,
                                 slot, pos, i, stored[p * width + i], coded.codes[static_cast<std::size_t>(i)], from_bf16(col[static_cast<std::size_t>(i)]));
                    return false;
                }
            } else {
                std::uint16_t got;
                std::memcpy(&got, &stored[(p * width + i) * 2], 2);
                if (got != col[static_cast<std::size_t>(i)]) { return false; }
            }
        }
        if (fp8) {
            for (int b = 0; b < blocks; ++b) {
                const float want = static_cast<float>(std::ldexp(1.0, coded.exponents[static_cast<std::size_t>(b)]));
                if (std::memcmp(&scales[p * blocks + b], &want, 4) != 0) {
                    std::fprintf(stderr, "  %s column %zu block %d: scale %.9g, oracle %.9g\n", name, t, b,
                                 scales[p * blocks + b], want);
                    return false;
                }
            }
        }
        return true;
    };
    const bool ok = check_part(bytes.k, bytes.ks, k, kD, 2, c.kv_fp8, 0.0, "k") &&
                    check_part(bytes.v, bytes.vs, v, kD, 2, c.kv_fp8, 0.0, "v") &&
                    check_part(bytes.ik, bytes.is, ik, kI, 1, c.idx_fp8, ref::kIndexerAmaxFloor, "index_k");
    return expect(ok, label + ": store matches the oracle's coding");
}

Tensor i32_tensor(DeviceBuffer<std::int32_t>& b, std::int32_t n) { return Tensor(b.data, DType::I32, {n}); }

// ------------------------------------------------------------------------------------------- dsa_store edge values

// Nine columns written to alternating slots 0 and 2 of a three-slot cache at positions 3.., plus a tenth column
// outside the cache (position = capacity), which must be skipped.
void store_edge_case(bool fp8) {
    const std::string label = std::string("dsa_store edges ") + (fp8 ? "FP8" : "BF16");
    constexpr std::int32_t cap = 16, slots = 3, start = 3, T = 10, stride = kD + 24; // padded k/v token stride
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
        fill(k, kD, t, t % 9);
        fill(v, kD, t, (t + 3) % 9);
        fill(ik, kI, t, (t + 5) % 9);
    }
    std::vector<std::uint16_t> k_padded(static_cast<std::size_t>(T) * stride, 0x7fc0), v_padded(k_padded);
    for (int t = 0; t < T; ++t) {
        std::copy_n(k.begin() + t * kD, kD, k_padded.begin() + static_cast<std::ptrdiff_t>(t) * stride);
        std::copy_n(v.begin() + t * kD, kD, v_padded.begin() + static_cast<std::ptrdiff_t>(t) * stride);
    }
    std::vector<std::int32_t> col_slot(T), col_pos(T);
    for (int t = 0; t < T; ++t) {
        col_slot[static_cast<std::size_t>(t)] = t % 2 == 0 ? 0 : 2;
        col_pos[static_cast<std::size_t>(t)]  = t == T - 1 ? cap : start + t;
    }
    DeviceBuffer<std::uint16_t> dk(k_padded), dv(v_padded), dik(ik);
    DeviceBuffer<std::int32_t> dslot(col_slot), dpos(col_pos);
    Tensor tk(dk.data, DType::BF16, {kD, T}), tv(dv.data, DType::BF16, {kD, T}), tik(dik.data, DType::BF16, {kI, T});
    tk.nb[1] = tv.nb[1] = static_cast<std::int64_t>(stride) * 2;
    tk.nb[2] = tv.nb[2] = tk.nb[1] * T;
    tk.nb[3] = tv.nb[3] = tk.nb[2];
    Cache cache(cap, slots, fp8, fp8);
    dsa::dsa_store(tk, tv, tik, i32_tensor(dslot, T), i32_tensor(dpos, T), cache.view, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const CacheBytes bytes(cache);
    bool ok = true;
    for (int t = 0; t < T - 1 && ok; ++t) {
        ok = check_column(cache, bytes, col_slot[static_cast<std::size_t>(t)], col_pos[static_cast<std::size_t>(t)],
                          static_cast<std::size_t>(t), k, v, ik, label);
    }
    // Every other cache column keeps the sentinel (including slot 1 and the skipped column).
    const std::size_t per = fp8 ? kD : 2 * kD;
    for (std::size_t i = 0; i < bytes.k.size() && ok; ++i) {
        const std::size_t column = i / per;
        const auto slot = static_cast<std::int32_t>(column / cap), pos = static_cast<std::int32_t>(column % cap);
        bool written = false;
        for (int t = 0; t < T - 1; ++t) {
            written |= col_slot[static_cast<std::size_t>(t)] == slot && col_pos[static_cast<std::size_t>(t)] == pos;
        }
        if (!written && bytes.k[i] != 0x5a) { ok = expect(false, label + ": a cache column outside the call was written"); }
    }
    if (ok) { std::printf("ok %s (zero, subnormal, 1e30 and tie blocks, padded stride, two slots, a skipped column)\n", label.c_str()); }
}

// ------------------------------------------------------------------------------------------- the pipeline

struct Errors {
    double attn_worst = 0.0; // worst |err| / (2^-8 |ref| + 1e-4 max|v|) over checked outputs
    int swaps         = 0;   // selected keys that differ from the FP64 top-k (near ties)
    int checked       = 0;
};

// One column's selection against the FP64 scores over the slot's keys. Returns false on a failure.
bool check_selection(const ref::Vec& index_k, const ref::Vec& qc_t, const double* wi_t, std::int32_t n,
                     std::int32_t top_k, const std::int32_t* got, std::int32_t count, bool exact, Errors& err,
                     const std::string& where) {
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
    const ref::Vec scores = ref::index_scores(qc_t.data(), wi_t, index_k, n, d);
    const ref::Vec mags   = ref::index_score_magnitudes(qc_t.data(), wi_t, index_k, n, d);
    const std::vector<std::int32_t> want = ref::select_top_k(scores, n, top_k);
    if (exact) {
        if (!std::equal(want.begin(), want.end(), got)) {
            return expect(false, where + ": exact ties must keep the lower positions");
        }
        return true;
    }
    // FP32 evaluation error of one score: <= (128 + 4) * 2^-24 * (sum of |terms|) for the SIMT order (each term is
    // exact in FP32: an E4M3 or BF16 key value times a query value of at most 8 significant bits). The tensor-core
    // order (columns scored 16+ at a time) sums the same exact products in groups; a pessimistic model of its
    // truncating FP32 accumulation stays far inside this bound (nemochonk_dsa_reference_test, "score orders").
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

// Sparse attention of one column on the GPU's selection against FP64. BF16 output rounding is <= 2^-9 relative;
// the FP32 logits, softmax and sum add about 1e-6 of max|v|. Bound: 2^-8 |ref| + 1e-4 max|v|.
bool check_attention(const ref::Vec& K, const ref::Vec& V, const double* q_t, const std::int32_t* got,
                     std::int32_t count, const std::uint16_t* out_t, double vmax, Errors& err, const std::string& where) {
    ref::Dims d;
    const std::vector<std::int32_t> sel(got, got + count);
    const ref::Vec want = ref::attend(q_t, K, V, sel, d);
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

// The inputs of one call's T columns (BF16 bits, token-major).
struct CallData {
    std::vector<std::int32_t> col_slot, col_pos;
    std::vector<std::uint16_t> k, v, ik, q, qi, wi;
};

// The GPU outputs of one call.
struct CallResult {
    std::vector<std::int32_t> ind, cnt;
    std::vector<std::uint16_t> out;
    bool operator==(const CallResult& o) const { return ind == o.ind && cnt == o.cnt && out == o.out; }
};

// Lanes in `slots` slots of one cache, each continuing its sequence call after call; the oracle is the batched FP64
// one (ref::SlotCache), which the reference test checks against the single-sequence oracle.
struct Harness {
    std::string name;
    bool shuffled_keys = false; // see column_order_case
    std::vector<std::uint16_t> shuffle_base;
    bool kv_fp8, idx_fp8, tie_keys;
    std::int32_t top_k;
    Cache cache;
    ref::Dims dims;
    ref::SlotCache oracle;
    std::vector<std::int32_t> len; // per slot: positions written so far
    std::mt19937 rng;
    std::vector<std::vector<std::uint16_t>> patterns; // tie case: every indexer key is one of five
    double vmax = 0.0;
    Errors err;

    Harness(std::string label, std::int32_t slots, std::int32_t capacity, bool kv8, bool idx8, std::int32_t k,
            bool ties, std::uint32_t seed)
        : name(std::move(label)), kv_fp8(kv8), idx_fp8(idx8), tie_keys(ties), top_k(k), cache(capacity, slots, kv8, idx8),
          len(static_cast<std::size_t>(slots), 0), rng(seed) {
        dims.top_k = k;
        oracle     = ref::make_slot_cache(slots, capacity, dims);
        for (int i = 0; i < 5; ++i) { patterns.push_back(random_bf16(kI, rng, -2.0f, 2.0f)); }
    }

    struct Row {
        std::int32_t slot;
        std::int32_t tokens;
    };

    // Columns for `rows` (each continuing its slot), with fresh random inputs.
    CallData make(const std::vector<Row>& rows) {
        CallData c;
        for (const Row& r : rows) {
            for (std::int32_t t = 0; t < r.tokens; ++t) {
                c.col_slot.push_back(r.slot);
                c.col_pos.push_back(len[static_cast<std::size_t>(r.slot)] + t);
            }
            len[static_cast<std::size_t>(r.slot)] += r.tokens;
        }
        const auto T = c.col_slot.size();
        c.k = random_bf16(T * kD, rng, -1.0f, 1.0f);
        c.v = random_bf16(T * kD, rng, -1.0f, 1.0f);
        if (tie_keys) {
            for (std::size_t t = 0; t < T; ++t) {
                const auto& p = patterns[static_cast<std::size_t>(c.col_pos[t] % 5)];
                c.ik.insert(c.ik.end(), p.begin(), p.end());
            }
        } else if (shuffled_keys) {
            if (shuffle_base.empty()) { shuffle_base = random_bf16(kI, rng, 0.1f, 2.0f); }
            for (std::size_t t = 0; t < T; ++t) {
                std::shuffle(shuffle_base.begin(), shuffle_base.end(), rng);
                c.ik.insert(c.ik.end(), shuffle_base.begin(), shuffle_base.end());
            }
        } else {
            c.ik = random_bf16(T * kI, rng, -2.0f, 2.0f);
        }
        c.q  = random_bf16(T * kH * kD, rng, -4.0f, 4.0f);
        c.qi = random_bf16(T * kIH * kI, rng, -1.0f, 1.0f);
        c.wi = random_bf16(T * kIH, rng, shuffled_keys ? 0.1f : -1.0f, 1.0f);
        if (shuffled_keys) {
            const std::vector<std::uint16_t> level = random_bf16(T * kIH, rng, 0.1f, 1.0f);
            for (std::size_t i = 0; i < c.qi.size(); ++i) { c.qi[i] = level[i / kI]; }
        }
        for (auto b : c.v) { vmax = std::max(vmax, static_cast<double>(std::abs(from_bf16(b)))); }
        return c;
    }

    // Stores, then (compute) selects with workspace for `select_rows` columns per group and max_keys (0: the
    // largest col_pos + 1), and attends. Returns the outputs.
    CallResult launch(const CallData& c, bool store, bool compute, std::int32_t select_rows, std::int32_t max_keys, bool column_order = false) {
        const auto T = static_cast<std::int32_t>(c.col_slot.size());
        DeviceBuffer<std::int32_t> dslot(c.col_slot), dpos(c.col_pos);
        if (store) {
            DeviceBuffer<std::uint16_t> dk(c.k), dv(c.v), dik(c.ik);
            const Tensor tk(dk.data, DType::BF16, {kD, T}), tv(dv.data, DType::BF16, {kD, T}), tik(dik.data, DType::BF16, {kI, T});
            dsa::dsa_store(tk, tv, tik, i32_tensor(dslot, T), i32_tensor(dpos, T), cache.view, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        CallResult r;
        if (!compute) { return r; }
        if (max_keys == 0) { max_keys = *std::max_element(c.col_pos.begin(), c.col_pos.end()) + 1; }
        DeviceBuffer<std::uint16_t> dq(c.q), dqi(c.qi), dwi(c.wi), dout(static_cast<std::size_t>(T) * kH * kD);
        DeviceBuffer<std::int32_t> dind(static_cast<std::size_t>(T) * top_k), dcnt(static_cast<std::size_t>(T));
        const std::size_t sel_bytes  = dsa::dsa_select_workspace_bytes(std::min(T, select_rows), max_keys);
        const std::size_t attn_bytes = std::max<std::size_t>(dsa::dsa_attention_workspace_bytes(T, top_k, column_order), 1);
        DeviceBuffer<std::uint8_t> sel_ws(sel_bytes), attn_ws(attn_bytes);
        CHECK_CUDA(cudaMemset(sel_ws.data, 0xa5, sel_bytes)); // scratch must not need clearing
        const Tensor tq(dq.data, DType::BF16, {kD, kH, T}), tqi(dqi.data, DType::BF16, {kI, kIH, T}),
            twi(dwi.data, DType::BF16, {kIH, T});
        Tensor tind(dind.data, DType::I32, {top_k, T}), tcnt(dcnt.data, DType::I32, {T}),
            tout(dout.data, DType::BF16, {kH * kD, T});
        Tensor tsel_ws(sel_ws.data, DType::U8, {static_cast<std::int32_t>(sel_bytes)});
        Tensor tattn_ws(attn_ws.data, DType::U8, {static_cast<std::int32_t>(attn_bytes)});
        dsa::dsa_select(tqi, twi, cache.view, i32_tensor(dslot, T), i32_tensor(dpos, T), top_k, max_keys, tsel_ws, tind,
                        tcnt, nullptr, column_order);
        dsa::dsa_attention(tq, cache.view, i32_tensor(dslot, T), tind, tcnt, tattn_ws, tout, nullptr, column_order);
        CHECK_CUDA(cudaDeviceSynchronize());
        r.ind = dind.read();
        r.cnt = dcnt.read();
        r.out = dout.read();
        return r;
    }

    // The call's stores, selections and attention outputs against the oracle (sampled for long calls).
    bool check(const CallData& c, const CallResult& r, const std::string& label) {
        const auto T = c.col_slot.size();
        ref::store_columns(oracle, values_of(c.k), values_of(c.v), values_of(c.ik), c.col_slot, c.col_pos, kv_fp8,
                           idx_fp8, dims);
        const CacheBytes bytes(cache);
        bool ok = true;
        for (std::size_t t = 0; t < T && ok; ++t) {
            ok = check_column(cache, bytes, c.col_slot[t], c.col_pos[t], t, c.k, c.v, c.ik, label);
        }
        if (r.ind.empty()) { return ok; }
        const ref::Vec qd = values_of(c.q), wid = values_of(c.wi);
        const ref::Vec qc = ref::index_queries(values_of(c.qi), idx_fp8, dims);
        for (std::size_t t = 0; t < T && ok; ++t) {
            const std::int32_t n = c.col_pos[t] + 1;
            const bool near_k    = std::abs(n - top_k) <= 1;
            const bool row_edge  = t == 0 || t + 1 == T || c.col_slot[t] != c.col_slot[t - 1] || c.col_slot[t] != c.col_slot[t + 1];
            if (!(T <= 64 || t % 97 == 0 || t + 3 >= T || near_k || row_edge)) { continue; }
            const auto slot = static_cast<std::size_t>(c.col_slot[t]);
            const std::string where = label + " slot " + std::to_string(slot) + " position " + std::to_string(n - 1);
            const ref::Vec qc_t(qc.begin() + static_cast<std::ptrdiff_t>(t * kIH * kI),
                                qc.begin() + static_cast<std::ptrdiff_t>((t + 1) * kIH * kI));
            ok = check_selection(oracle.index_k[slot], qc_t, wid.data() + t * kIH, n, top_k, r.ind.data() + t * top_k,
                                 r.cnt[t], tie_keys, err, where);
            if (!ok) { break; }
            ok = check_attention(oracle.k[slot], oracle.v[slot], qd.data() + t * kH * kD, r.ind.data() + t * top_k,
                                 r.cnt[t], r.out.data() + t * kH * kD, vmax, err, where);
            ++err.checked;
        }
        return ok;
    }

    // One call. graph_check: the same select and attention again with max_keys = the capacity (what a CUDA graph
    // captured for growing positions passes) must give identical outputs.
    bool call(const std::vector<Row>& rows, bool compute, std::int32_t select_rows, bool graph_check, const std::string& label) {
        const CallData c   = make(rows);
        const CallResult r = launch(c, true, compute, select_rows, 0);
        bool ok            = check(c, r, name + ", " + label);
        if (ok && compute && graph_check) {
            const CallResult again = launch(c, false, true, select_rows, cache.cap);
            ok = expect(again == r, name + ", " + label + ": max_keys = capacity changes the outputs");
        }
        return ok;
    }

    void report() const {
        std::printf("ok %s (%d columns checked, %d near-tie swaps in the top-%d, attention error <= %.2f of bound)\n",
                    name.c_str(), err.checked, err.swaps, top_k, err.attn_worst);
    }
};

// A single lane in slot `slot` of a two-slot cache, through calls of `steps` tokens (compute false: store only).
void single_lane_case(const std::string& label, bool kv_fp8, bool idx_fp8, const std::vector<std::pair<std::int32_t, bool>>& steps,
                      std::int32_t top_k, std::int32_t select_rows, bool tie_keys, std::uint32_t seed, std::int32_t slots = 2) {
    std::int32_t capacity = 0;
    for (const auto& s : steps) { capacity += s.first; }
    Harness h(label, slots, capacity, kv_fp8, idx_fp8, top_k, tie_keys, seed);
    const std::int32_t slot = slots - 1;
    bool ok = true;
    for (const auto& [tokens, compute] : steps) {
        ok = h.call({{slot, tokens}}, compute, select_rows, false, "at " + std::to_string(h.len[static_cast<std::size_t>(slot)]));
        if (!ok) { return; }
    }
    h.report();
}

// Several lanes with different lengths: B decode columns of different slots in one call, a call mixing decode
// columns with a prefill row (tensor-core scoring over a tile with several slots), a prefill row continuing a lane,
// a lane restarting from position 0 in a slot that held a longer sequence, workspace for only part of a call, and
// the graph rule (max_keys = capacity gives identical outputs).
void multi_lane_case(bool fp8, std::uint32_t seed) {
    const std::string label = fp8 ? "4 lanes, FP8 KV + FP8 indexer" : "3 lanes, BF16 KV + BF16 indexer";
    if (fp8) {
        Harness h(label, 4, 8192, true, true, 2048, false, seed);
        bool ok = h.call({{0, 7000}, {1, 2100}, {2, 500}, {3, 2047}}, false, 1 << 20, false, "fill");
        ok = ok && h.call({{0, 1}, {1, 1}, {2, 1}, {3, 1}}, true, 1 << 20, true, "decode B=4");
        ok = ok && h.call({{3, 1}, {1, 1}, {2, 40}, {0, 1}}, true, 1 << 20, true, "3 decode + prefill 40");
        ok = ok && h.call({{2, 1}, {0, 1}, {1, 1}, {3, 1}}, true, 2, true, "decode B=4, groups of 2");
        ok = ok && h.call({{1, 300}}, true, 64, true, "prefill 300 continuing slot 1, groups of 64");
        if (ok) { h.len[2] = 0; } // slot 2 starts a new sequence from position 0 (its old keys stay, invisible)
        ok = ok && h.call({{2, 30}, {0, 1}, {3, 1}}, true, 1 << 20, true, "slot 2 restarted: prefill 30 + 2 decode");
        ok = ok && h.call({{2, 1}, {3, 1}}, true, 1 << 20, true, "decode after the restart");
        if (ok) { h.report(); }
    } else {
        Harness h(label, 3, 4096, false, false, 2048, false, seed);
        bool ok = h.call({{0, 3000}, {1, 100}, {2, 2049}}, false, 1 << 20, false, "fill");
        ok = ok && h.call({{0, 1}, {1, 1}, {2, 1}}, true, 1 << 20, true, "decode B=3");
        ok = ok && h.call({{0, 1}, {1, 20}, {2, 1}}, true, 1 << 20, true, "decode + prefill 20 + decode");
        if (ok) { h.report(); }
    }
}

// Column order: every column of a wide call has the bits of a call of that column alone, whatever runs beside it (a
// verify call of several drafts and lanes against one decode step). 40 columns, enough for the tensor-core scoring a
// call without column order takes. summation_ties: every indexer key is a shuffle of one vector and the queries are flat,
// so the scores differ only by the order of their additions, and any other order selects other positions.
void column_order_case(bool summation_ties, std::uint32_t seed) {
    Harness h(summation_ties ? "column order, scores tied but for rounding" : "column order, 4 lanes x 10 columns", 4, 8192, true, !summation_ties, 2048,
              false, seed);
    h.shuffled_keys = summation_ties;
    if (!h.call({{0, 7000}, {1, 2100}, {2, 500}, {3, 2043}}, false, 1 << 20, false, "fill")) { return; }
    const CallData c = h.make({{0, 10}, {1, 10}, {2, 10}, {3, 10}});
    const CallResult all = h.launch(c, true, true, 1 << 20, 0, true);
    bool ok              = summation_ties || h.check(c, all, h.name); // the oracle cannot order such ties
    const auto part = [](const auto& v, std::size_t t, std::size_t n) {
        const auto at = v.begin() + static_cast<std::ptrdiff_t>(t * n);
        return std::decay_t<decltype(v)>(at, at + static_cast<std::ptrdiff_t>(n));
    };
    for (std::size_t t = 0; t < c.col_slot.size() && ok; ++t) {
        CallData one;
        one.col_slot         = {c.col_slot[t]};
        one.col_pos          = {c.col_pos[t]};
        one.q                = part(c.q, t, kH * kD);
        one.qi               = part(c.qi, t, kIH * kI);
        one.wi               = part(c.wi, t, kIH);
        const CallResult got = h.launch(one, false, true, 1 << 20, 0); // one column: the reference order
        ok = expect(got.cnt[0] == all.cnt[t] && got.ind == part(all.ind, t, 2048) && got.out == part(all.out, t, kH * kD),
                    h.name + ": column " + std::to_string(t) + " differs from the column alone");
    }
    if (ok) { h.report(); }
}

// The graph rule for real: store + select + attention for B decode columns captured once into a CUDA graph with
// max_keys = capacity, then replayed for several steps with new inputs and growing positions written into the same
// device buffers; every step against the oracle.
void graph_replay_case(std::uint32_t seed) {
    const std::string label = "CUDA graph replay, 3 decode lanes";
    constexpr std::int32_t B = 3, top_k = 2048, cap = 4096;
    Harness h(label, B, cap, true, true, top_k, false, seed);
    if (!h.call({{0, 2047}, {1, 2500}, {2, 30}}, false, 1 << 20, false, "fill")) { return; }
    DeviceBuffer<std::int32_t> dslot(static_cast<std::size_t>(B)), dpos(static_cast<std::size_t>(B));
    DeviceBuffer<std::uint16_t> dk(static_cast<std::size_t>(B) * kD), dv(static_cast<std::size_t>(B) * kD),
        dik(static_cast<std::size_t>(B) * kI), dq(static_cast<std::size_t>(B) * kH * kD),
        dqi(static_cast<std::size_t>(B) * kIH * kI), dwi(static_cast<std::size_t>(B) * kIH),
        dout(static_cast<std::size_t>(B) * kH * kD);
    DeviceBuffer<std::int32_t> dind(static_cast<std::size_t>(B) * top_k), dcnt(static_cast<std::size_t>(B));
    const std::size_t sel_bytes  = dsa::dsa_select_workspace_bytes(B, cap);
    const std::size_t attn_bytes = std::max<std::size_t>(dsa::dsa_attention_workspace_bytes(B, top_k), 1);
    DeviceBuffer<std::uint8_t> sel_ws(sel_bytes), attn_ws(attn_bytes);
    const Tensor tk(dk.data, DType::BF16, {kD, B}), tv(dv.data, DType::BF16, {kD, B}), tik(dik.data, DType::BF16, {kI, B}),
        tq(dq.data, DType::BF16, {kD, kH, B}), tqi(dqi.data, DType::BF16, {kI, kIH, B}), twi(dwi.data, DType::BF16, {kIH, B});
    Tensor tind(dind.data, DType::I32, {top_k, B}), tcnt(dcnt.data, DType::I32, {B}), tout(dout.data, DType::BF16, {kH * kD, B});
    Tensor tsel_ws(sel_ws.data, DType::U8, {static_cast<std::int32_t>(sel_bytes)});
    Tensor tattn_ws(attn_ws.data, DType::U8, {static_cast<std::int32_t>(attn_bytes)});
    const Tensor tslot = i32_tensor(dslot, B), tpos = i32_tensor(dpos, B);
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph       = nullptr;
    cudaGraphExec_t exec    = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    dsa::dsa_store(tk, tv, tik, tslot, tpos, h.cache.view, stream);
    dsa::dsa_select(tqi, twi, h.cache.view, tslot, tpos, top_k, cap, tsel_ws, tind, tcnt, stream);
    dsa::dsa_attention(tq, h.cache.view, tslot, tind, tcnt, tattn_ws, tout, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    bool ok = true;
    for (int step = 0; step < 4 && ok; ++step) {
        const CallData c = h.make({{0, 1}, {1, 1}, {2, 1}});
        dslot.upload(c.col_slot);
        dpos.upload(c.col_pos);
        dk.upload(c.k);
        dv.upload(c.v);
        dik.upload(c.ik);
        dq.upload(c.q);
        dqi.upload(c.qi);
        dwi.upload(c.wi);
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CallResult r;
        r.ind = dind.read();
        r.cnt = dcnt.read();
        r.out = dout.read();
        ok = h.check(c, r, label + " step " + std::to_string(step));
    }
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    if (ok) { h.report(); }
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
    DeviceBuffer<std::int32_t> dslot(std::vector<std::int32_t>(T, 0)), dpos(std::vector<std::int32_t>(T, 0));
    const Tensor tslot = i32_tensor(dslot, T), tpos = i32_tensor(dpos, T);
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
        [](dsa::DsaCache& c) { c.index_scale.nb[0] = 8; }, // every other float: shaped [capacity, slots], not packed
    };
    const char* names[] = {"null k", "null v", "null index_k", "strided index_scale"};
    for (int i = 0; i < 4; ++i) {
        Cache cache(cap, 1, true, true);
        breaks[i](cache.view);
        bool store_refused = false, select_refused = false;
        try {
            dsa::dsa_store(tk, tv, tik, tslot, tpos, cache.view, nullptr);
        } catch (const std::invalid_argument&) { store_refused = true; }
        try {
            dsa::dsa_select(tqi, twi, cache.view, tslot, tpos, top_k, cap, tws, tidx, tcnt, nullptr);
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
    Cache cache(cap, 1, true, true);
    for (const bool null_indices : {true, false}) {
        Tensor bad_idx = tidx, bad_cnt = tcnt;
        (null_indices ? bad_idx : bad_cnt).data = nullptr;
        bool select_refused = false, attention_refused = false;
        try {
            dsa::dsa_select(tqi, twi, cache.view, tslot, tpos, top_k, cap, tws, bad_idx, bad_cnt, nullptr);
        } catch (const std::invalid_argument&) { select_refused = true; }
        try {
            dsa::dsa_attention(tq, cache.view, tslot, bad_idx, bad_cnt, taws, tout, nullptr);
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
    // columns at a time (tensor-core scoring), then decode steps over 3000 keys.
    single_lane_case("FP8 KV + FP8 indexer, 2 x 1500 + 3 decode", true, true,
                     {{1500, true}, {1500, true}, {1, true}, {1, true}, {1, true}}, 2048, 256, false, 101);
    // The MTP layer's BF16 stores: a full first chunk of 2048 (every query keeps all), then 600 more, then decode.
    single_lane_case("BF16 KV + BF16 indexer, 2048 + 600 + 2 decode", false, false,
                     {{2048, true}, {600, true}, {1, true}, {1, true}}, 2048, 1 << 20, false, 102);
    // Exact ties: five distinct indexer keys repeated, so the threshold falls inside a group of equal scores; once
    // with SIMT scoring (groups of 8) and once with tensor cores (one group).
    single_lane_case("FP8 exact ties, 2500 + 1 decode", true, true, {{2500, true}, {1, true}}, 2048, 1 << 20, true, 103);
    single_lane_case("FP8 exact ties, SIMT groups, 2300", true, true, {{2300, true}}, 2048, 8, true, 107);
    // A 30000-key context: each column's keys are split over several radix-select blocks; T = 3 then decode.
    single_lane_case("FP8, 30000-key context, T 3 + decode", true, true, {{30000, false}, {3, true}, {1, true}}, 2048,
                     1 << 20, false, 104, 1);
    // Small top_k, as the golden vectors: 12 keys, top 5.
    single_lane_case("FP8 top_k 5, 8 + 4 decode", true, true, {{8, true}, {1, true}, {1, true}, {1, true}, {1, true}}, 5,
                     1 << 20, false, 105);
    single_lane_case("BF16 KV + FP8 indexer, 37 + decode", false, true, {{37, true}, {1, true}}, 16, 4, false, 106);
    multi_lane_case(true, 201);
    multi_lane_case(false, 202);
    column_order_case(false, 203);
    column_order_case(true, 204);
    graph_replay_case(301);
    std::printf("%s nemochonk_dsa\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
