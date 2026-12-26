// Adapted from Infernix a3edb450 tests/ops/linear/test_projection_fp32.cpp (Apache-2.0).
// Modified for NInfer-3090: the BF16 cases are kept (the q8_g32_fp16/q4_g64_fp16 and BF16 tall
// and tensor-core head cases are not ported, nor are those routes), and GGML IQ4_XS, Q6_K and Q5_K
// head cases are new.
//
// projection_fp32 against the FP64 product of the represented weights and activations, within the
// documented FP32 accumulation bound sum_k |w x| * K * 2^-24, plus its column invariance: a
// column's bits do not depend on the batch width or the column's position. For the GGML heads
// the weight is decoded by the test-owned exact decoder (ops/ggml_blocks_decode.h) and x passes
// through an independent host copy of the Q8_1 cast, the contract's activation cast. The affine
// Q5_K head's bound sums (|d sc q| + |dmin m|) |x| instead of |w x| (projection_fp32.h).

#include "ninfer/ops/projection_fp32.h"
#include "ninfer/ops/cast.h"

#include "core/arena.h"
#include "core/weight.h"
#include "ops/ggml_blocks_decode.h"
#include "ops/ggml_linear_emulation.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using ninfer::DType;
using ninfer::QType;
using ninfer::Tensor;
using ninfer::test::bf16_to_f32;
using ninfer::test::f32_to_bf16;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

template <class T> T* device(const std::vector<T>& v) {
    T* p = nullptr;
    if (cudaMalloc(&p, std::max<std::size_t>(1, v.size()) * sizeof(T)) != cudaSuccess ||
        cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        throw std::runtime_error("device copy failed");
    }
    return p;
}

// x: BF16 bits [t][k] and their values.
void random_activations(std::int32_t k, std::int32_t t, std::uint32_t seed,
                        std::vector<std::uint16_t>& bits, std::vector<float>& values) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0F, 1.0F);
    bits.resize(static_cast<std::size_t>(k) * t);
    values.resize(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        bits[i]   = f32_to_bf16(n(rng));
        values[i] = bf16_to_f32(bits[i]);
    }
}

// w(r, i): the represented weight value of row r, column i.
using WeightAt = std::function<double(std::int32_t, std::int32_t)>;
// The magnitude the bound scales for row r and column c (default: sum_k |w x|).
using MagnitudeAt = std::function<double(std::int32_t, std::int32_t)>;

// Checks out [t][n] against the FP64 product on `rows` (all rows when empty).
void verify(const std::string& tag, const std::vector<float>& out, const WeightAt& w,
            const std::vector<float>& x, std::int32_t n, std::int32_t k, std::int32_t t,
            const std::vector<std::int32_t>& rows, const MagnitudeAt& magnitude = {}) {
    std::vector<std::int32_t> all;
    if (rows.empty()) {
        for (std::int32_t r = 0; r < n; ++r) { all.push_back(r); }
    }
    const auto& list = rows.empty() ? all : rows;
    const unsigned workers = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
    std::vector<long> bad(workers, 0);
    std::vector<double> worst(workers, 0.0);
    std::vector<std::thread> pool;
    for (unsigned id = 0; id < workers; ++id) {
        pool.emplace_back([&, id] {
            for (std::size_t j = id; j < list.size(); j += workers) {
                const std::int32_t r = list[j];
                for (std::int32_t c = 0; c < t; ++c) {
                    double ref = 0, mag = 0;
                    for (std::int32_t i = 0; i < k; ++i) {
                        const double p = w(r, i) * static_cast<double>(x[static_cast<std::size_t>(c) * k + i]);
                        ref += p;
                        mag += std::fabs(p);
                    }
                    if (magnitude) { mag = magnitude(r, c); }
                    const double got   = out[static_cast<std::size_t>(c) * n + r];
                    const double bound = mag * k * std::ldexp(1.0, -24) + 1e-30;
                    worst[id] = std::max(worst[id], std::fabs(got - ref) / bound);
                    if (!(std::fabs(got - ref) <= bound)) { ++bad[id]; }
                }
            }
        });
    }
    for (auto& thread : pool) { thread.join(); }
    long outside = 0;
    double max_ratio = 0;
    for (unsigned id = 0; id < workers; ++id) {
        outside += bad[id];
        max_ratio = std::max(max_ratio, worst[id]);
    }
    std::cout << tag << ": worst error " << max_ratio << " of the bound, " << outside << " outside\n";
    check(outside == 0, tag + " within the FP32 accumulation bound");
}

// Segments of `rows` rows each, concatenated in order (one to four weights).
void bf16_case(const std::vector<std::int32_t>& rows, std::int32_t k, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0F, 0.05F);
    std::vector<float> wv;
    std::vector<std::uint16_t*> devices;
    std::vector<Tensor> tensors;
    std::int32_t n = 0;
    std::string label;
    for (const std::int32_t segment : rows) {
        std::vector<std::uint16_t> part(static_cast<std::size_t>(segment) * k);
        for (auto& v : part) { v = f32_to_bf16(d(rng)); }
        for (auto v : part) { wv.push_back(bf16_to_f32(v)); }
        devices.push_back(device(part));
        tensors.push_back(Tensor(devices.back(), DType::BF16, {k, segment}));
        n += segment;
        label += (label.empty() ? "" : "+") + std::to_string(segment);
    }
    std::vector<const Tensor*> weights;
    for (const auto& t : tensors) { weights.push_back(&t); }
    const WeightAt w = [&](std::int32_t r, std::int32_t i) {
        return static_cast<double>(wv[static_cast<std::size_t>(r) * k + i]);
    };
    std::vector<std::uint16_t> wide_bits;
    std::vector<float> wide_values;
    random_activations(k, 17, seed + 7, wide_bits, wide_values);
    std::vector<float> single;
    // Decode widths (every T up to 8) take the one-row-per-warp mapping, wider calls the four-row
    // one; a column's bits must not depend on either.
    for (const std::int32_t t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17}) {
        auto* dx = device(std::vector<std::uint16_t>(
            wide_bits.begin(), wide_bits.begin() + static_cast<std::ptrdiff_t>(k) * t));
        float* dout = nullptr;
        cudaMalloc(&dout, sizeof(float) * n * t);
        Tensor x(dx, DType::BF16, {k, t}), out(dout, DType::FP32, {n, t});
        ninfer::ops::projection_fp32(x, weights, out, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { throw std::runtime_error("projection bf16 failed"); }
        std::vector<float> host(static_cast<std::size_t>(n) * t);
        cudaMemcpy(host.data(), dout, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const std::vector<float> values(wide_values.begin(),
                                        wide_values.begin() + static_cast<std::ptrdiff_t>(k) * t);
        verify("bf16 N=" + label + " K=" + std::to_string(k) + " T=" + std::to_string(t), host, w,
               values, n, k, t, {});
        if (t <= 8 && n >= 2 && k <= 3072) {
            // projection_bf16_split: the FP32 results cast to BF16 and split, bit for bit.
            const std::int32_t n1 = std::max(1, n / 3), n2 = n - n1;
            std::uint16_t *d1 = nullptr, *d2 = nullptr, *dc = nullptr;
            cudaMalloc(&d1, 2ULL * n1 * t);
            cudaMalloc(&d2, 2ULL * n2 * t);
            cudaMalloc(&dc, 2ULL * n * t);
            Tensor first(d1, DType::BF16, {n1, t}), second(d2, DType::BF16, {n2, t}), cast(dc, DType::BF16, {n, t});
            ninfer::ops::projection_bf16_split(x, weights, first, second, nullptr);
            ninfer::ops::cast_fp32_to_bf16(out, cast, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { throw std::runtime_error("projection bf16 split failed"); }
            std::vector<std::uint16_t> h1(static_cast<std::size_t>(n1) * t), h2(static_cast<std::size_t>(n2) * t),
                hc(static_cast<std::size_t>(n) * t);
            cudaMemcpy(h1.data(), d1, h1.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h2.data(), d2, h2.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hc.data(), dc, hc.size() * 2, cudaMemcpyDeviceToHost);
            bool same = true;
            for (std::int32_t c = 0; c < t; ++c) {
                for (std::int32_t r = 0; r < n; ++r) {
                    const std::uint16_t want = hc[static_cast<std::size_t>(c) * n + r];
                    const std::uint16_t got  = r < n1 ? h1[static_cast<std::size_t>(c) * n1 + r]
                                                      : h2[static_cast<std::size_t>(c) * n2 + r - n1];
                    same = same && want == got;
                }
            }
            check(same, "bf16 split N=" + label + " T=" + std::to_string(t) + " equals cast + split");
            cudaFree(d1);
            cudaFree(d2);
            cudaFree(dc);
        }
        if (t == 1) {
            single = host;
        } else {
            check(std::memcmp(single.data(), host.data(), sizeof(float) * n) == 0,
                  "bf16 column invariance N=" + std::to_string(n) + " T=" + std::to_string(t));
        }
        cudaFree(dx);
        cudaFree(dout);
    }
    for (auto* p : devices) { cudaFree(p); }
}

// Prefill widths take the wide mapping (64 columns and more): every column's bits must equal the
// narrow mapping's for the same column (calls of at most 63 columns), and the first and last
// columns meet the FP64 bound.
void bf16_wide_case(const std::vector<std::int32_t>& rows, std::int32_t k, std::int32_t t,
                    std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0F, 0.05F);
    std::vector<float> wv;
    std::vector<std::uint16_t*> devices;
    std::vector<Tensor> tensors;
    std::int32_t n = 0;
    for (const std::int32_t segment : rows) {
        std::vector<std::uint16_t> part(static_cast<std::size_t>(segment) * k);
        for (auto& v : part) { v = f32_to_bf16(d(rng)); }
        for (auto v : part) { wv.push_back(bf16_to_f32(v)); }
        devices.push_back(device(part));
        tensors.push_back(Tensor(devices.back(), DType::BF16, {k, segment}));
        n += segment;
    }
    std::vector<const Tensor*> weights;
    for (const auto& w : tensors) { weights.push_back(&w); }
    std::vector<std::uint16_t> bits;
    std::vector<float> values;
    random_activations(k, t, seed + 3, bits, values);
    auto* dx    = device(bits);
    float* dout = nullptr;
    cudaMalloc(&dout, sizeof(float) * n * t);
    const auto run = [&](std::int32_t first, std::int32_t width) {
        Tensor x(dx + static_cast<std::size_t>(first) * k, DType::BF16, {k, width});
        Tensor out(dout + static_cast<std::size_t>(first) * n, DType::FP32, {n, width});
        ninfer::ops::projection_fp32(x, weights, out, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { throw std::runtime_error("projection bf16 wide failed"); }
        std::vector<float> host(static_cast<std::size_t>(n) * width);
        cudaMemcpy(host.data(), out.data, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
        return host;
    };
    const std::vector<float> wide = run(0, t);
    long differing = 0;
    for (std::int32_t first = 0; first < t; first += 63) {
        const std::int32_t width        = std::min(63, t - first);
        const std::vector<float> narrow = run(first, width);
        for (std::int32_t c = 0; c < width; ++c) {
            if (std::memcmp(narrow.data() + static_cast<std::size_t>(c) * n,
                            wide.data() + static_cast<std::size_t>(first + c) * n, sizeof(float) * n) != 0) {
                ++differing;
            }
        }
    }
    const std::string label =
        "bf16 wide N=" + std::to_string(n) + " K=" + std::to_string(k) + " T=" + std::to_string(t);
    std::cout << label << ": " << differing << " columns differ from the narrow mapping\n";
    check(differing == 0, label + " bitwise equal to the narrow mapping");
    const WeightAt w = [&](std::int32_t r, std::int32_t i) {
        return static_cast<double>(wv[static_cast<std::size_t>(r) * k + i]);
    };
    verify(label + " (first columns)", wide, w, values, n, k, 3, {});
    const std::vector<float> tail(wide.end() - static_cast<std::ptrdiff_t>(n) * 3, wide.end());
    const std::vector<float> tail_x(values.end() - static_cast<std::ptrdiff_t>(k) * 3, values.end());
    verify(label + " (last columns)", tail, w, tail_x, n, k, 3, {});
    cudaFree(dx);
    cudaFree(dout);
    for (auto* p : devices) { cudaFree(p); }
}

// --- BF16 vocabulary heads (K = 3072, at least 32768 rows: the persistent head mapping at 1 to 16 columns) ---

// A hashed BF16 weight (full mantissas, so a change of summation order changes the bits): value of row r, column i
// of a segment seeded `seed`. The weights are made on the fly, a slab at a time, so a 1.6 GB head needs no host copy.
std::uint16_t head_bits(std::uint32_t seed, std::int32_t r, std::int32_t i) {
    std::uint32_t h = static_cast<std::uint32_t>(r) * 0x9E3779B9U ^ static_cast<std::uint32_t>(i) * 0x85EBCA6BU ^ seed * 0xC2B2AE35U;
    h ^= h >> 16;
    h *= 0x7FEB352DU;
    h ^= h >> 15;
    h *= 0x846CA68BU;
    h ^= h >> 16;
    const float u = static_cast<float>(h >> 8) * (1.0F / 16777216.0F) * 2.0F - 1.0F; // [-1, 1)
    return f32_to_bf16(0.05F * u);
}

std::uint16_t* device_head_segment(std::int32_t rows, std::int32_t k, std::uint32_t seed) {
    std::uint16_t* p = nullptr;
    if (cudaMalloc(&p, static_cast<std::size_t>(rows) * k * 2) != cudaSuccess) { throw std::runtime_error("head allocation failed"); }
    constexpr std::int32_t kSlab = 4096;
    std::vector<std::uint16_t> slab(static_cast<std::size_t>(kSlab) * k);
    for (std::int32_t r0 = 0; r0 < rows; r0 += kSlab) {
        const std::int32_t n = std::min(kSlab, rows - r0);
        for (std::int32_t r = 0; r < n; ++r) {
            for (std::int32_t i = 0; i < k; ++i) { slab[static_cast<std::size_t>(r) * k + i] = head_bits(seed, r0 + r, i); }
        }
        if (cudaMemcpy(p + static_cast<std::size_t>(r0) * k, slab.data(), static_cast<std::size_t>(n) * k * 2, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            throw std::runtime_error("head upload failed");
        }
    }
    return p;
}

// Segments of `rows` (at least 32768 in all, K = 3072): every width 1..16 within the FP64 bound on sampled rows,
// every column of every width bitwise equal to the 16-column call's (column invariance), and every output bitwise
// equal to the narrow mapping's on the same rows (a segment's first rows alone, a call too small for the head
// mapping): the head mapping keeps projection_fp32's bits.
void bf16_head_case(const std::vector<std::int32_t>& rows, std::uint32_t seed) {
    constexpr std::int32_t k = 3072, kMaxT = 16;
    std::vector<std::uint16_t*> devices;
    std::vector<Tensor> tensors;
    std::vector<std::int32_t> begin;
    std::int32_t n = 0;
    std::string label;
    for (std::size_t s = 0; s < rows.size(); ++s) {
        devices.push_back(device_head_segment(rows[s], k, seed + static_cast<std::uint32_t>(s)));
        tensors.push_back(Tensor(devices.back(), DType::BF16, {k, rows[s]}));
        begin.push_back(n);
        n += rows[s];
        label += (label.empty() ? "" : "+") + std::to_string(rows[s]);
    }
    std::vector<const Tensor*> weights;
    for (const auto& t : tensors) { weights.push_back(&t); }
    const WeightAt w = [&](std::int32_t r, std::int32_t i) {
        std::size_t s = 0;
        while (s + 1 < begin.size() && r >= begin[s + 1]) { ++s; }
        return static_cast<double>(bf16_to_f32(head_bits(seed + static_cast<std::uint32_t>(s), r - begin[s], i)));
    };
    std::vector<std::uint16_t> bits;
    std::vector<float> values;
    random_activations(k, kMaxT, seed + 101, bits, values);
    auto* dx    = device(bits);
    float* dout = nullptr;
    if (cudaMalloc(&dout, sizeof(float) * static_cast<std::size_t>(n) * kMaxT) != cudaSuccess) {
        throw std::runtime_error("head output allocation failed");
    }
    const auto run = [&](std::span<const Tensor* const> ws, std::int32_t rows_out, std::int32_t t) {
        Tensor x(dx, DType::BF16, {k, t}), out(dout, DType::FP32, {rows_out, t});
        ninfer::ops::projection_fp32(x, ws, out, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { throw std::runtime_error("projection bf16 head failed"); }
        std::vector<float> host(static_cast<std::size_t>(rows_out) * t);
        cudaMemcpy(host.data(), dout, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
        return host;
    };
    const std::string tag = "bf16 head N=" + label + " K=3072";
    const std::vector<float> widest = run(weights, n, kMaxT);
    std::vector<std::int32_t> sampled;
    for (std::int32_t r = 0; r < n; r += 997) { sampled.push_back(r); }
    for (const std::int32_t b : begin) { sampled.push_back(b); }
    sampled.push_back(n - 1);
    verify(tag + " T=16", widest, w, values, n, k, kMaxT, sampled);
    for (std::int32_t t = 1; t < kMaxT; ++t) {
        const std::vector<float> got = run(weights, n, t);
        check(std::memcmp(got.data(), widest.data(), sizeof(float) * got.size()) == 0,
              tag + " T=" + std::to_string(t) + ": every column equals the 16-column call's");
    }
    // The narrow mapping on each segment's first rows (fewer than 32768: not the head mapping).
    for (const std::int32_t t : {1, 2, 4, 5, 8, 9, 16}) {
        for (std::size_t s = 0; s < rows.size(); ++s) {
            const std::int32_t m = std::min<std::int32_t>(4096, rows[s]);
            const Tensor part(devices[s], DType::BF16, {k, m});
            const Tensor* one[] = {&part};
            const std::vector<float> narrow = run(one, m, t);
            bool same = true;
            for (std::int32_t c = 0; c < t; ++c) {
                same = same && std::memcmp(narrow.data() + static_cast<std::size_t>(c) * m,
                                           widest.data() + static_cast<std::size_t>(c) * n + begin[s], sizeof(float) * m) == 0;
            }
            check(same, tag + " T=" + std::to_string(t) + " segment " + std::to_string(s) + ": bitwise the narrow mapping's");
        }
    }
    cudaFree(dx);
    cudaFree(dout);
    for (auto* p : devices) { cudaFree(p); }
}

// --- the GGML heads (IQ4_XS, Q6_K, Q5_K) ---------------------------------------------------------

// The contract's Q8_1 cast of BF16 values [t][k], host side: per 32 values d = amax / 127 and
// q = rne(x * (127 / amax)); returns the represented values q * d.
std::vector<float> cast_q81(const std::vector<std::uint16_t>& x) {
    std::vector<float> out(x.size());
    for (std::size_t g = 0; g < x.size() / 32; ++g) {
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(x[32 * g + i])));
        const float inverse = amax == 0.0F ? 0.0F : 127.0F / amax;
        const float d       = amax / 127.0F;
        for (int i = 0; i < 32; ++i) {
            const float q = std::nearbyint(bf16_to_f32(x[32 * g + i]) * inverse);
            out[32 * g + i] = static_cast<float>(static_cast<double>(q) * static_cast<double>(d));
        }
    }
    return out;
}

const char* head_name(QType format) {
    return format == QType::GGML_IQ4_XS ? "iq4_xs"
         : format == QType::GGML_Q6_K ? "q6_k"
         : format == QType::GGML_Q5_K ? "q5_k"
         : "q4_k";
}

// Random blocks (every code byte is valid) with finite FP16 super-scales of either sign (Q5_K: d
// and dmin; Q6_K: its d after the codes).
std::vector<std::uint8_t> head_blocks(QType format, std::int32_t n, std::int32_t k, std::uint32_t seed) {
    const ninfer::GgmlBlock block = ninfer::ggml_block(format);
    const std::size_t blocks      = static_cast<std::size_t>(n) * (k / block.values);
    std::vector<std::uint8_t> bytes(blocks * block.bytes);
    std::mt19937 rng(seed);
    for (auto& b : bytes) b = static_cast<std::uint8_t>(rng());
    const std::size_t at = format == QType::GGML_Q6_K ? 208 : 0;
    for (std::size_t i = 0; i < blocks; ++i) {
        for (int field = 0; field < (format == QType::GGML_Q5_K || format == QType::GGML_Q4_K ? 2 : 1); ++field) {
            const auto h = static_cast<std::uint16_t>(((rng() & 1U) << 15) |
                                                      ((static_cast<unsigned>(-14 + static_cast<int>(rng() % 4)) + 15U) << 10) |
                                                      (rng() & 0x3FFU));
            std::memcpy(&bytes[i * block.bytes + at + 2 * field], &h, 2);
        }
    }
    return bytes;
}

ninfer::Weight head_weight(QType format, std::int32_t n, std::int32_t k, void* data) {
    const ninfer::GgmlBlock block = ninfer::ggml_block(format);
    ninfer::Weight w;
    w.payload       = data;
    w.payload_bytes = static_cast<std::uint64_t>(n) * (k / block.values) * block.bytes;
    w.qtype         = format;
    w.layout        = ninfer::QuantLayout::GgmlBlocks;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.qdata                              = data;
    w.group      = static_cast<std::int32_t>(block.values);
    w.group_size = block.values;
    return w;
}

// N rows of K = 2560; `sampled` checks every 977th row and the last against FP64 (the vocabulary
// head's 248,320 rows), otherwise every row.
void head_case(QType format, std::int32_t n, std::uint32_t seed, bool sampled, std::int32_t k = 2560,
               bool small_t_path = false) {
    const std::string name   = head_name(format);
    const auto bytes         = head_blocks(format, n, k, seed);
    auto* dw                 = device(bytes);
    const ninfer::Weight weight = head_weight(format, n, k, dw);
    std::vector<std::int32_t> rows;
    if (sampled) {
        for (std::int32_t r = 0; r < n; r += 977) { rows.push_back(r); }
        rows.push_back(n - 1);
    } else {
        for (std::int32_t r = 0; r < n; ++r) { rows.push_back(r); }
    }
    // The decoded rows the oracle reads (only those checked).
    const std::size_t row_bytes = static_cast<std::size_t>(k) / 256 * ninfer::ggml_block(format).bytes;
    namespace em = ninfer::test::ggml_linear;
    std::vector<std::vector<em::AffineSub>> affine(em::is_affine(format) ? n : 0);
    std::vector<float> decoded(static_cast<std::size_t>(n) * (sampled ? 0 : k));
    std::vector<std::vector<float>> sampled_rows;
    std::vector<std::int32_t> index_of(sampled ? n : 0, -1);
    for (const std::int32_t r : rows) {
        const auto values = ninfer::test::ggml::decode_blocks(
            format, std::as_bytes(std::span<const std::uint8_t>(bytes.data() + r * row_bytes, row_bytes)));
        if (!affine.empty()) { affine[r] = em::affine_row(format, bytes.data() + r * row_bytes, k); }
        if (sampled) {
            index_of[r] = static_cast<std::int32_t>(sampled_rows.size());
            sampled_rows.push_back(values);
        } else {
            std::copy(values.begin(), values.end(), decoded.begin() + static_cast<std::ptrdiff_t>(r) * k);
        }
    }
    const WeightAt w = [&](std::int32_t r, std::int32_t i) {
        return sampled ? static_cast<double>(sampled_rows[index_of[r]][i])
                       : static_cast<double>(decoded[static_cast<std::size_t>(r) * k + i]);
    };
    std::vector<std::uint16_t> wide_bits;
    std::vector<float> unused;
    random_activations(k, 17, seed + 1, wide_bits, unused);
    // One all-zero 32-value group per column exercises the cast's amax = 0 rule.
    for (std::int32_t c = 0; c < 17; ++c) {
        for (int i = 0; i < 32; ++i) wide_bits[static_cast<std::size_t>(c) * k + 64 + i] = 0;
    }
    std::vector<float> single;
    for (const std::int32_t t : {1, 2, 7, 8, 9, 16, 17}) {
        const std::vector<std::uint16_t> bits(wide_bits.begin(),
                                              wide_bits.begin() + static_cast<std::ptrdiff_t>(k) * t);
        auto* dx    = device(bits);
        float* dout = nullptr;
        cudaMalloc(&dout, sizeof(float) * static_cast<std::size_t>(n) * t);
        Tensor x(dx, DType::BF16, {k, t}), out(dout, DType::FP32, {n, t});
        if (small_t_path) {
            const std::size_t capacity = ninfer::ops::projection_fp32_workspace_capacity_bytes(weight, t);
            if (t >= 2) check(capacity > 0, name + " small-T workspace capacity T=" + std::to_string(t));
            else check(capacity == 0, name + " T=1 needs no small-T workspace");
            ninfer::WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
            ninfer::ops::projection_fp32(x, weight, out, workspace, nullptr);
        } else {
            ninfer::ops::projection_fp32(x, weight, out, nullptr);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { throw std::runtime_error("projection " + name + " failed"); }
        std::vector<float> host(static_cast<std::size_t>(n) * t);
        cudaMemcpy(host.data(), dout, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
        MagnitudeAt magnitude;
        em::Q81 q81;
        if (!affine.empty()) {
            q81       = em::cast_q81(bits, k, t);
            magnitude = [&](std::int32_t r, std::int32_t c) { return em::term_magnitude(affine[r], q81, k, c); };
        }
        verify(name + " N=" + std::to_string(n) + " T=" + std::to_string(t), host, w, cast_q81(bits), n, k, t,
               rows, magnitude);
        if (t == 1) {
            single = host;
        } else if (!small_t_path) {
            // Column 0 and the last column each equal a single-column call of the same x.
            bool same = std::memcmp(single.data(), host.data(), sizeof(float) * n) == 0;
            Tensor last_x(dx + static_cast<std::size_t>(t - 1) * k, DType::BF16, {k, 1});
            float* dlast = nullptr;
            cudaMalloc(&dlast, sizeof(float) * n);
            Tensor last_out(dlast, DType::FP32, {n, 1});
            ninfer::ops::projection_fp32(last_x, weight, last_out, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> last(n);
            cudaMemcpy(last.data(), dlast, sizeof(float) * n, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(last.data(), host.data() + static_cast<std::size_t>(t - 1) * n,
                                       sizeof(float) * n) == 0;
            cudaFree(dlast);
            check(same, name + " column invariance (first and last column) T=" + std::to_string(t));
        }
        cudaFree(dx);
        cudaFree(dout);
    }
    // An odd N and another K are refused.
    // (the K = 5120 form takes any N, so only the other K is refused there)
    std::vector<std::pair<std::int32_t, std::int32_t>> refused{{n, 6144}};
    if (k == 2560) { refused.push_back({n - 1, k}); }
    for (const auto& [bad_n, bad_k] : refused) {
        bool threw = false;
        try {
            auto* dx = device(std::vector<std::uint16_t>(static_cast<std::size_t>(bad_k), 0));
            float* dout = nullptr;
            cudaMalloc(&dout, sizeof(float) * bad_n);
            Tensor x(dx, DType::BF16, {bad_k, 1}), out(dout, DType::FP32, {bad_n, 1});
            const ninfer::Weight bad = head_weight(format, bad_n, bad_k, dw);
            try {
                ninfer::ops::projection_fp32(x, bad, out, nullptr);
            } catch (const std::invalid_argument&) { threw = true; }
            cudaFree(dx);
            cudaFree(dout);
        } catch (const std::runtime_error&) {}
        check(threw, name + " N=" + std::to_string(bad_n) + " K=" + std::to_string(bad_k) + " is refused");
    }
    // An activation view off the 16-byte grid is refused (the Q8_1 cast reads x with uint4 loads).
    {
        bool threw = false;
        auto* dx   = device(std::vector<std::uint16_t>(static_cast<std::size_t>(k) + 1, 0));
        float* dout = nullptr;
        cudaMalloc(&dout, sizeof(float) * n);
        Tensor x(dx + 1, DType::BF16, {k, 1}), out(dout, DType::FP32, {n, 1});
        try {
            ninfer::ops::projection_fp32(x, weight, out, nullptr);
        } catch (const std::invalid_argument&) { threw = true; }
        cudaFree(dx);
        cudaFree(dout);
        check(threw, name + " refuses a misaligned x");
    }
    cudaFree(dw);
}

// NINFER_BENCH=1: time a BF16 projection (not a pass/fail criterion).
void bench_bf16(std::int32_t n, std::int32_t k, std::int32_t t) {
    auto* dw = device(std::vector<std::uint16_t>(static_cast<std::size_t>(n) * k, 0x3C00));
    auto* dx = device(std::vector<std::uint16_t>(static_cast<std::size_t>(k) * t, 0x3C00));
    float* dout = nullptr;
    cudaMalloc(&dout, sizeof(float) * n * t);
    const Tensor w(dw, DType::BF16, {k, n}), x(dx, DType::BF16, {k, t});
    Tensor out(dout, DType::FP32, {n, t});
    const Tensor* weights[] = {&w};
    cudaEvent_t a = nullptr, b = nullptr;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) { ninfer::ops::projection_fp32(x, weights, out, nullptr); }
    constexpr int kIters = 50;
    cudaEventRecord(a);
    for (int i = 0; i < kIters; ++i) { ninfer::ops::projection_fp32(x, weights, out, nullptr); }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    const double us = 1000.0 * ms / kIters;
    std::cout << "bench bf16 N=" << n << " K=" << k << " T=" << t << ": " << us << " us per call, "
              << 2.0 * n * k / (us * 1000.0) << " GB/s of weights\n";
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dout);
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        bf16_case({512, 1}, 2560, 11); // router rows and the shared-expert gate, concatenated
        bf16_case({1000, 37}, 2560, 13);
        bf16_case({129}, 2560, 14);           // one segment
        bf16_case({7, 300, 1, 64}, 1024, 15); // four segments, one of a single row
        bf16_wide_case({512, 1}, 2560, 64, 31);         // the narrowest wide call
        bf16_wide_case({512, 1}, 2560, 4096, 37);       // a 4096-token prefill chunk's router
        bf16_wide_case({7, 300, 1, 64}, 3072, 301, 41); // K at its limit, partial CTA range and pass
        bf16_wide_case({129}, 1024, 135, 43);
        // DeepSeek-V4.1-Flash (hidden 5120): the router, the compressor's two projections, the indexer's weights.
        // K above 3072 takes the wide mapping at every width.
        bf16_case({384}, 5120, 61);
        bf16_case({512, 512}, 5120, 62);
        bf16_case({32}, 5120, 63);
        bf16_case({4096}, 1280, 64);
        bf16_case({7, 300}, 8192, 65); // K at its limit
        bf16_wide_case({384}, 5120, 4096, 66);
        bf16_wide_case({7, 300}, 8192, 70, 67);
        // NemoChonk's head (the persistent head mapping at 1 to 16 columns), then a two-segment call of the same
        // mapping, each checked bitwise against the narrow mapping.
        bf16_head_case({262144}, 81);
        bf16_head_case({20000, 20000}, 83);
        {
            // A K past 8192 is refused.
            const std::int32_t k_bad = 8200;
            auto* dw = device(std::vector<std::uint16_t>(static_cast<std::size_t>(k_bad) * 4, 0));
            auto* dx = device(std::vector<std::uint16_t>(static_cast<std::size_t>(k_bad), 0));
            float* dout = nullptr;
            cudaMalloc(&dout, sizeof(float) * 4);
            const Tensor w(dw, DType::BF16, {k_bad, 4}), x(dx, DType::BF16, {k_bad, 1});
            Tensor out(dout, DType::FP32, {4, 1});
            const Tensor* weights[] = {&w};
            bool threw = false;
            try {
                ninfer::ops::projection_fp32(x, weights, out, nullptr);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "K = 8200 is refused");
            cudaFree(dw);
            cudaFree(dx);
            cudaFree(dout);
        }
        if (std::getenv("NINFER_BENCH") != nullptr) {
            for (const std::int32_t t : {1, 8, 512}) {
                bench_bf16(384, 5120, t);   // V4's router
                bench_bf16(512, 5120, t);   // a compressor projection
                bench_bf16(32, 5120, t);    // the indexer's weights projection
                bench_bf16(4096, 1280, t);  // the indexer's query projection
                bench_bf16(384, 2560, t);   // (Flash-Next's router, narrow mapping at T < 64, for scale)
            }
            for (const std::int32_t t : {1, 2, 4, 8, 16}) {
                bench_bf16(262144, 3072, t); // NemoChonk's head (the head mapping)
                bench_bf16(512, 3072, t);    // NemoChonk's router
            }
        }
        for (const QType format : {QType::GGML_IQ4_XS, QType::GGML_Q6_K, QType::GGML_Q5_K}) {
            head_case(format, 1000, 51, false);
            head_case(format, 248320, 53, true); // the Flash-Next LM head, sampled rows
        }
        head_case(QType::GGML_Q5_K, 129280, 57, true, 5120); // DeepSeek-V4.1-Flash's head, sampled rows
        // A Q4_K head is served by the registered decode route when a K instance exists.
        head_case(QType::GGML_Q4_K, 1000, 51, false, 2560);
        // Q4_K small-T FP32 head route (registered Muse Glimmer shape 8704 x 6656).
        head_case(QType::GGML_Q4_K, 8704, 53, true, 6656, true);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "OK projection_fp32\n";
    return 0;
}
