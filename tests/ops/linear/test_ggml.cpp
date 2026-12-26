// Linear and LinearAdd over GGML block-format weights (ggml_iq4_xs, ggml_iq3_s, ggml_q6_k,
// ggml_q5_k, ggml_q4_k, ggml_iq4_nl, ggml_q8_0, ggml_q2_0) at every registered problem
// (Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, the Qwen4 instances, Muse Glimmer 1.5). The largest
// (Glimmer's 202048-row head, whose last 128-row wide-route tile is partial) are checked at a
// subset of rows (checked_rows).
//
// Oracle: the weight is decoded by the exact host decoder (ops/ggml_blocks_decode.h, itself
// qualified bit-for-bit against ggml b11316), the activation passes through an independent host
// copy of the contract's Q8_1 cast, and every output is the naive FP64 dot product of the two
// (plus the BF16 residual for LinearAdd). The cast is a semantic boundary of these formats
// (linear.h), so it belongs to the oracle; it is qualified exactly on its own below, both directly
// (the private wide-route cast, byte for byte) and through the public Op on both routes (a one-hot
// Q8_0 probe that reads every q * d back out).
//
// The affine K-quants (Q5_K, Q4_K) are also compared bit for bit against the host emulation of
// both routes' arithmetic (ops/ggml_linear_emulation.h, qualified against FP64 on the host by
// ninfer_ggml_linear_affine_test): the decode route at T = 1..8 and the wide route beyond.
//
// T covers both routes and their seams: 1..8 (decode), 9 (first wide), 63/64/65 (one wide column
// tile and its edges) and 300 (interior, partial last tile).
//
// The int8 tensor-core decode route (LinearPolicy::AllowA8GgmlDecodeMma, every format, Linear and
// LinearAdd) at T = 1..9: T <= 8 bit for bit against its host emulation
// (ops/linear/ggml/ggml_mma_emulation.h, qualified against FP64 on the host by
// ninfer_ggml_mma_emulation_test) and within the FP64 criterion; T = 9 bit for bit the AllowA8 wide
// route. linear_pair takes no policy and keeps the dp4a route: its outputs stay linear()'s under
// AllowA8 bit for bit (the Forward runs two linears instead under --ggml-decode-mma). The policy's
// admission: GGML formats only, and a 16-byte aligned weight for the route.
//
// sm_70's tensor-core route of the Q8_0 linears (ggml_q8_hmma.cuh, K = 2048 and 4096, from 5 or 7
// columns to 16): within the FP64 criterion like every route, and column for column the one-column
// call's bits at every width 1..16 (the column-identity check below runs to 16 where it covers K).
//
// The small-T Q4_K route (ggml_q4k_small_t.cu) at Muse Glimmer 1.5's shapes (kGgmlQ4kSmallTShapes,
// T = 2..16, and 17..64 where N is whole 128-row tiles; not on sm_70): within the FP64 criterion at
// every width it takes from the list above (2..9, 63 and 64) plus 12, 16, 40 and 64, its workspace
// in the capacity query, and column for column the widest call's bits within each of its two
// configurations (2..15 against 16, 17..63 against 64: its sums do not depend on the column count
// within one). It is not the dp4a GEMV's order, so those shapes skip the T = 1 column identity and
// the emulation's bits at T = 2..16; T = 1 keeps both.
//
// The prefill Q4_K route (ggml_q4k_gemm.cu) at the same shapes beyond 64 columns: within the FP64
// criterion at T = 65 and 300, and column for column the 300-column call's bits at the
// others (a column's sums do not depend on the column count or the CTA it falls in). It is not
// MMQ's order, so it skips the emulation's bits. Its warps take a fast path when every block header
// of their rows has unit sub-block scales and mins (Muse Glimmer's re-encoded QAT codes), which the
// random fixtures never reach, so those shapes also run with such headers.
//
// From kGgmlQ4kCublasMinTokens columns those shapes take the rotated int8 cuBLAS prefill route
// (w4_cublas_prefill.cu) when the workspace holds its scratch: one int8 scale per weight row and
// per token after a block-256 Hadamard rotation of both sides. It is held to the FP64 oracle over
// the BF16 activations with the A8 activation allowance (test_w4_cublas_prefill.cpp's) on every n /
// 256th row, at 1,700 columns (past gate/up's 1,664-column cuBLAS token tile) and at the threshold;
// column for column the wider call's bits (its sums are exact int32, its scales per row and per
// token); and different from the GEMM that a workspace without room for its scratch falls back to,
// so the route is known to have run. Unit and random headers, plain and residual.
//
// linear_pair over GGML weights (its decode route, T = 1..8): every ordered pair of IQ4_XS, IQ3_S,
// Q6_K, Q5_K and Q4_K at both registered pair shapes, each output against the same FP64 oracle and
// bit for bit against linear() on its own weight; and its admission.
//
// Usage: ninfer_linear_ggml_test [--time] [--format NAME] [--shape N K]
//   --time: per-problem timing of the decode route against the tensor-core route (time_problem);
//   no checks.

#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/silu_mul.h"

#include "core/arena.h"
#include "core/weight.h"
#include "ops/ggml_blocks_decode.h"
#include "ops/ggml_linear_emulation.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_mma_emulation.h"
#include "ops/linear/common/sm70_tensor_core.h"
#include "ops/linear/ggml/ggml_shapes.h"
#include "ops/op_check.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using ninfer::ops::LinearPolicy;
using ninfer::test::bf16_to_f32;
using ninfer::test::cuda_check;
using ninfer::test::f32_to_bf16;
using ninfer::test::ReductionCriterion;

// One arithmetic profile for both routes: exact int32 products of int8 codes per 32 values, FP32
// scaling and accumulation, BF16 output. Against an oracle that already contains the Q8_1 cast this
// is A16-class arithmetic: the relative-L2 allowance is one BF16 unit roundoff and the gross bound
// is the house two-step BF16 floor.
constexpr ReductionCriterion kGgmlQ81Criterion{1.0 / 256.0, 0.0, test::kBf16GrossRelativeFloor};

constexpr std::int32_t kTokens[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, 300};
constexpr std::int32_t kMaxTokens = 300;

const char* format_name(QType format) {
    switch (format) {
    case QType::GGML_IQ4_XS: return "ggml_iq4_xs";
    case QType::GGML_IQ3_S: return "ggml_iq3_s";
    case QType::GGML_Q6_K: return "ggml_q6_k";
    case QType::GGML_Q5_K: return "ggml_q5_k";
    case QType::GGML_Q4_K: return "ggml_q4_k";
    case QType::GGML_IQ4_NL: return "ggml_iq4_nl";
    case QType::GGML_Q8_0: return "ggml_q8_0";
    case QType::GGML_Q2_0: return "ggml_q2_0";
    default: return "?";
    }
}

// --- the contract's Q8_1 cast, host side (ops/ggml_linear_emulation.h) ---------------------------

using test::ggml_linear::Q81;

Q81 cast_q81(const std::vector<std::uint16_t>& x, std::int32_t k, std::int32_t t) {
    return test::ggml_linear::cast_q81(x, k, t);
}

// --- fixtures --------------------------------------------------------------------------------------

std::uint16_t fp16_bits(bool negative, int exponent, int mantissa) {
    return static_cast<std::uint16_t>((negative ? 0x8000 : 0) | ((exponent + 15) << 10) |
                                      (mantissa & 0x3FF));
}

// Random code bytes (every byte pattern is a valid code in these formats) with finite binary16
// scales of either sign.
std::vector<std::uint8_t> make_blocks(QType format, std::int32_t n, std::int32_t k,
                                      std::uint32_t seed) {
    const GgmlBlock block = ggml_block(format);
    const std::size_t blocks = static_cast<std::size_t>(n) * (k / block.values);
    std::vector<std::uint8_t> bytes(blocks * block.bytes);
    std::mt19937 rng(seed);
    for (auto& b : bytes) b = static_cast<std::uint8_t>(rng());
    const std::size_t d_offset = format == QType::GGML_Q6_K ? 208 : 0;
    // IQ4_XS and IQ3_S scale codes multiply d by up to ~32; Q6_K by up to 128 and every code by 32;
    // Q4_K and Q5_K by up to 63 and every code by up to 31, and their dmin (after d) by up to 63.
    const int base = format == QType::GGML_Q8_0 || format == QType::GGML_IQ4_NL ? -12 : -14;
    const bool affine = test::ggml_linear::is_affine(format);
    for (std::size_t i = 0; i < blocks; ++i) {
        for (int field = 0; field < (affine ? 2 : 1); ++field) {
            const auto h = fp16_bits(rng() & 1, base + static_cast<int>(rng() % 4),
                                     static_cast<int>(rng() & 0x3FF));
            std::memcpy(&bytes[i * block.bytes + d_offset + 2 * field], &h, 2);
        }
    }
    return bytes;
}

// BF16 [K,T]; each 32-value group gets its own magnitude, and the first group of every column is
// all zero so the cast's zero-group rule is exercised.
std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-0.5F, 0.5F);
    for (std::int32_t col = 0; col < t; ++col) {
        for (std::int32_t g = 0; g < k / 32; ++g) {
            const float scale = std::ldexp(1.0F, static_cast<int>(rng() % 9) - 6);
            for (int i = 0; i < 32; ++i) {
                const float v = g == 0 ? 0.0F : unit(rng) * scale;
                x[static_cast<std::size_t>(col) * k + 32 * g + i] = f32_to_bf16(v);
            }
        }
    }
    return x;
}

std::vector<double> oracle_of(const std::vector<float>& w, const std::vector<double>& xr, std::int32_t n,
                              std::int32_t k, std::int32_t t, const std::vector<std::uint16_t>* residual);

// out[t][n] = sum_k w[n][k] * q[t][k] * d[t][k / 32] (+ residual), naive FP64.
std::vector<double> oracle(const std::vector<float>& w, const Q81& x, std::int32_t n,
                           std::int32_t k, std::int32_t t,
                           const std::vector<std::uint16_t>* residual) {
    std::vector<double> xr(static_cast<std::size_t>(k) * t);
    for (std::size_t i = 0; i < xr.size(); ++i) {
        xr[i] = static_cast<double>(x.q[i]) * static_cast<double>(x.d[i / 32]);
    }
    return oracle_of(w, xr, n, k, t, residual);
}

// The same over the BF16 activations themselves (the sm_70 tensor-core route casts nothing).
std::vector<double> oracle_bf16(const std::vector<float>& w, const std::vector<std::uint16_t>& x, std::int32_t n,
                                std::int32_t k, std::int32_t t, const std::vector<std::uint16_t>* residual) {
    std::vector<double> xr(static_cast<std::size_t>(k) * t);
    for (std::size_t i = 0; i < xr.size(); ++i) xr[i] = static_cast<double>(bf16_to_f32(x[i]));
    return oracle_of(w, xr, n, k, t, residual);
}

double relative_l2(std::span<const double> got, std::span<const double> ref) {
    double e = 0.0, r = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        e += (got[i] - ref[i]) * (got[i] - ref[i]);
        r += ref[i] * ref[i];
    }
    return r > 0.0 ? std::sqrt(e / r) : 0.0;
}

std::vector<double> oracle_of(const std::vector<float>& w, const std::vector<double>& xr, std::int32_t n,
                              std::int32_t k, std::int32_t t, const std::vector<std::uint16_t>* residual) {
    std::vector<double> out(static_cast<std::size_t>(n) * t);
    const unsigned workers = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned id = 0; id < workers; ++id) {
        pool.emplace_back([&, id] {
            for (std::int32_t row = static_cast<std::int32_t>(id); row < n;
                 row += static_cast<std::int32_t>(workers)) {
                const float* wr = w.data() + static_cast<std::size_t>(row) * k;
                for (std::int32_t col = 0; col < t; ++col) {
                    const double* xc = xr.data() + static_cast<std::size_t>(col) * k;
                    double sum       = 0.0;
                    for (std::int32_t i = 0; i < k; ++i) sum += static_cast<double>(wr[i]) * xc[i];
                    const std::size_t o = static_cast<std::size_t>(col) * n + row;
                    if (residual) sum += static_cast<double>(bf16_to_f32((*residual)[o]));
                    out[o] = sum;
                }
            }
        });
    }
    for (auto& worker : pool) worker.join();
    return out;
}

Weight device_weight(QType format, std::int32_t n, std::int32_t k, const DeviceBuffer& storage) {
    const GgmlBlock block = ggml_block(format);
    Weight w;
    w.payload       = storage.p;
    w.payload_bytes = static_cast<std::uint64_t>(n) * (k / block.values) * block.bytes;
    w.qtype         = format;
    w.layout        = QuantLayout::GgmlBlocks;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.qdata                              = storage.p;
    w.group = static_cast<std::int32_t>(block.values);
    w.group_size                         = block.values;
    return w;
}

std::vector<std::uint16_t> download_bf16(const void* device, std::size_t count) {
    std::vector<std::uint16_t> out(count);
    cuda_check(cudaMemcpy(out.data(), device, count * 2, cudaMemcpyDeviceToHost), "download");
    return out;
}

// Q5_K and Q4_K: the BF16 outputs [t][n] of both routes' arithmetic for every column, by the host
// emulation (a column's bits depend on neither T nor its position): [0] the decode route, [1] the
// wide route. Empty for the other formats.
std::vector<std::vector<std::uint16_t>> emulate(QType format, const std::vector<std::uint8_t>& blocks,
                                                std::int32_t n, std::int32_t k, const Q81& x,
                                                const std::vector<std::uint16_t>* residual) {
    namespace em = test::ggml_linear;
    if (!em::is_affine(format)) { return {}; }
    const auto xm = em::activation_sums(x);
    const std::size_t row_bytes = static_cast<std::size_t>(k) / 256 * ggml_block(format).bytes;
    std::vector<std::vector<std::uint16_t>> out(2, std::vector<std::uint16_t>(static_cast<std::size_t>(n) * kMaxTokens));
    const unsigned workers = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned id = 0; id < workers; ++id) {
        pool.emplace_back([&, id] {
            for (std::int32_t row = static_cast<std::int32_t>(id); row < n; row += static_cast<std::int32_t>(workers)) {
                const auto subs = em::affine_row(format, blocks.data() + row * row_bytes, k);
                for (std::int32_t col = 0; col < kMaxTokens; ++col) {
                    const std::size_t o   = static_cast<std::size_t>(col) * n + row;
                    const std::uint16_t* r = residual ? &(*residual)[o] : nullptr;
                    if (col < ops::detail::kGgmlDecodeMaxTokens) {
                        out[0][o] = em::store(em::row_dot(em::Route::Decode, subs, x, xm, k, col), r);
                    }
                    out[1][o] = em::store(em::row_dot(em::Route::Wide, subs, x, xm, k, col), r);
                }
            }
        });
    }
    for (auto& worker : pool) worker.join();
    return out;
}

// The int8 tensor-core decode route's BF16 outputs [t][n] for the first kGgmlDecodeMaxTokens columns,
// by its host emulation (a column's bits depend on neither T nor its position).
std::vector<std::uint16_t> emulate_mma(QType format, const std::vector<std::uint8_t>& blocks, std::int32_t n,
                                       std::int32_t k, const Q81& x, const std::vector<std::uint16_t>* residual) {
    namespace em                = test::ggml_linear;
    constexpr std::int32_t kCols = ops::detail::kGgmlDecodeMaxTokens;
    const std::size_t row_bytes = ops::ggml_mma::row_bytes(format, k);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * kCols);
    const unsigned workers = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned id = 0; id < workers; ++id) {
        pool.emplace_back([&, id] {
            for (std::int32_t row = static_cast<std::int32_t>(id); row < n; row += static_cast<std::int32_t>(workers)) {
                const auto* bytes = reinterpret_cast<const std::byte*>(blocks.data() + row * row_bytes);
                for (std::int32_t col = 0; col < kCols; ++col) {
                    float acc = 0.0F;
                    ops::ggml_mma_emulate(format, bytes, x.q.data() + static_cast<std::size_t>(col) * k,
                                          x.d.data() + static_cast<std::size_t>(col) * (k / 32), k, &acc);
                    const std::size_t o = static_cast<std::size_t>(col) * n + row;
                    out[o]              = em::store(acc, residual ? &(*residual)[o] : nullptr);
                }
            }
        });
    }
    for (auto& worker : pool) worker.join();
    return out;
}

// Runs every T on one (format, shape, op) and compares against the FP64 oracle.
// The rows a problem's outputs are checked at against the host references: every row, except for a
// weight above kFullCheckElements (Muse Glimmer's 202048-row vocabulary head), where the FP64 oracle
// and the emulation over all rows and 300 columns would take minutes and gigabytes. A row's arithmetic
// depends only on the format and K, so such a problem checks its first 2048 rows and its last 192: the
// last full 128-row wide-route tile and the partial one after it when N is not a multiple of 128.
constexpr std::size_t kFullCheckElements = std::size_t{1} << 28;

std::vector<std::int32_t> checked_rows(std::int32_t n, std::int32_t k) {
    std::vector<std::int32_t> rows;
    if (static_cast<std::size_t>(n) * static_cast<std::size_t>(k) <= kFullCheckElements) {
        rows.resize(static_cast<std::size_t>(n));
        for (std::int32_t r = 0; r < n; ++r) rows[static_cast<std::size_t>(r)] = r;
        return rows;
    }
    for (std::int32_t r = 0; r < 2048; ++r) rows.push_back(r);
    for (std::int32_t r = n - 192; r < n; ++r) rows.push_back(r);
    return rows;
}

// [t][rows.size()] from a [t][n] matrix (columns of n values).
template <class T>
std::vector<T> gather_rows(const std::vector<T>& full, std::int32_t n, std::int32_t t,
                           const std::vector<std::int32_t>& rows) {
    std::vector<T> out(static_cast<std::size_t>(t) * rows.size());
    for (std::int32_t col = 0; col < t; ++col) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            out[static_cast<std::size_t>(col) * rows.size() + i] =
                full[static_cast<std::size_t>(col) * n + static_cast<std::size_t>(rows[i])];
        }
    }
    return out;
}

// The calls the small-T Q4_K route takes (2..64 columns at its registered shapes, not on sm_70).
bool small_t_call(QType format, std::int32_t n, std::int32_t k, std::int32_t t) {
#if defined(NINFER_SM70)
    (void)format, (void)n, (void)k, (void)t;
    return false;
#else
    return format == QType::GGML_Q4_K && ops::detail::ggml_q4k_small_t_supported(n, k, t);
#endif
}

// The calls the prefill Q4_K route takes (beyond 64 columns at the small-T route's shapes, not on sm_70).
bool prefill_call(QType format, std::int32_t n, std::int32_t k, std::int32_t t) {
#if defined(NINFER_SM70)
    (void)format, (void)n, (void)k, (void)t;
    return false;
#else
    return format == QType::GGML_Q4_K && ops::detail::ggml_q4k_gemm_supported(n, k, t);
#endif
}

// unit_headers: every Q4_K block's sub-block scales and mins 1 (bytes 4-11 one, 12-15 0x11), as in
// Muse Glimmer's artifact; d and dmin stay random.
int run_problem(QType format, std::int32_t n, std::int32_t k, bool add, bool unit_headers = false) {
    const std::uint32_t seed = static_cast<std::uint32_t>(n * 131 + k * 7 + static_cast<int>(format));
    auto blocks              = make_blocks(format, n, k, seed);
    if (unit_headers) {
        const std::size_t bytes = ggml_block(format).bytes;
        for (std::size_t b = 0; b < blocks.size() / bytes; ++b) {
            std::memset(&blocks[b * bytes + 4], 0x01, 8);
            std::memset(&blocks[b * bytes + 12], 0x11, 4);
        }
    }
    // The host references cover the checked rows (all of them but for the largest problems): their
    // blocks, decoded weights and residuals, `m` rows in that order.
    const auto rows             = checked_rows(n, k);
    const auto m                = static_cast<std::int32_t>(rows.size());
    const std::size_t row_bytes = static_cast<std::size_t>(k) / ggml_block(format).values * ggml_block(format).bytes;
    std::vector<std::uint8_t> checked_blocks;
    if (m == n) {
        checked_blocks = blocks;
    } else {
        checked_blocks.reserve(rows.size() * row_bytes);
        for (const std::int32_t r : rows) {
            const auto first = blocks.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * row_bytes);
            checked_blocks.insert(checked_blocks.end(), first, first + static_cast<std::ptrdiff_t>(row_bytes));
        }
    }
    std::vector<float> w(static_cast<std::size_t>(m) * k);
    test::ggml::decode_blocks(format, std::as_bytes(std::span(checked_blocks)), w);
    const auto x_bits = make_activation(k, kMaxTokens, seed ^ 0x5bd1e995U);
    const Q81 xq      = cast_q81(x_bits, k, kMaxTokens);
    std::vector<std::uint16_t> residual, checked_residual;
    if (add) {
        std::mt19937 rng(seed + 1);
        std::uniform_real_distribution<float> unit(-4.0F, 4.0F);
        residual.resize(static_cast<std::size_t>(n) * kMaxTokens);
        for (auto& r : residual) r = f32_to_bf16(unit(rng));
        checked_residual = m == n ? residual : gather_rows(residual, n, kMaxTokens, rows);
    }
    const auto* reference_residual = add ? &checked_residual : nullptr;
    const auto checked = [&](const std::vector<std::uint16_t>& bits, std::int32_t t) {
        return m == n ? bits : gather_rows(bits, n, t, rows);
    };
    const auto expected = oracle(w, xq, m, k, kMaxTokens, reference_residual);
    const auto emulated = emulate(format, checked_blocks, m, k, xq, reference_residual);
    // NINFER_SM70_TENSOR_CORES=1 (sm_70): the calls sm70_tensor_core_admits takes the FP16 tensor-core
    // route, which skips the Q8_1 cast, so they are held to the oracle over the BF16 activations instead
    // (same criterion), and both routes' relative L2 against it is reported. Weights above
    // kSm70TensorCoreMaxWeight keep the A8 route at every width, and its oracle.
    const bool tensor_cores = ops::detail::sm70_tensor_cores_enabled();
    const auto exact = tensor_cores ? oracle_bf16(w, x_bits, m, k, kMaxTokens, reference_residual)
                                    : std::vector<double>{};

    DeviceBuffer d_w(blocks.size());
    d_w.copy_from_host(blocks.data(), blocks.size());
    DeviceBuffer d_x(x_bits.size() * 2);
    d_x.copy_from_host(x_bits.data(), x_bits.size() * 2);
    DeviceBuffer d_out(static_cast<std::size_t>(n) * kMaxTokens * 2);
    const Weight weight = device_weight(format, n, k, d_w);

    const std::string label = std::string(add ? "linear_add " : "linear ") + format_name(format) +
                              " [" + std::to_string(n) + "," + std::to_string(k) + "]" +
                              (unit_headers ? " unit scales" : "");
    int failures = 0;
    std::vector<std::pair<std::int32_t, std::vector<std::uint16_t>>> prefill_bits; // ascending T
    for (const std::int32_t t : kTokens) {
        const auto policy = LinearPolicy::AllowA8;
        const std::size_t capacity =
            add ? ops::linear_add_workspace_capacity_bytes(format, n, k, policy, t, t)
                : ops::linear_workspace_capacity_bytes(format, n, k, policy, t, t);
        // The decode route needs only the staged route's staging (zero where it does not run), and
        // the small-T route its own workspace.
        const bool decode   = t <= ops::detail::kGgmlDecodeMaxTokens;
        const bool small_t  = small_t_call(format, n, k, t);
        const std::size_t decode_bytes =
            std::max(ops::detail::ggml_decode_staging_bytes(format, k, t),
                     small_t ? ops::detail::ggml_q4k_small_t_workspace_bytes(n, k, t) : std::size_t{0});
        if (decode ? capacity != decode_bytes : capacity == 0) {
            std::cerr << label << " T=" << t << ": unexpected workspace " << capacity << '\n';
            ++failures;
        }
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        Tensor x(d_x.p, DType::BF16, {k, t});
        Tensor out(d_out.p, DType::BF16, {n, t});
        if (add) {
            d_out.copy_from_host(residual.data(), static_cast<std::size_t>(n) * t * 2);
            ops::linear_add(x, weight, out, policy, workspace, nullptr);
        } else {
            cuda_check(cudaMemset(d_out.p, 0xFF, static_cast<std::size_t>(n) * t * 2),
                       "poison");
            ops::linear(x, weight, out, policy, workspace, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "linear");
        const auto got_bits = download_bf16(d_out.p, static_cast<std::size_t>(n) * t);
        const bool prefill  = prefill_call(format, n, k, t);
        if (prefill) prefill_bits.emplace_back(t, got_bits);
        if (decode && capacity != 0 && !small_t) {
            // The staged route ran: a workspace without room for its staging keeps the plain
            // kernel, which must give the same bits.
            DeviceArena small(256);
            if (add) {
                d_out.copy_from_host(residual.data(), static_cast<std::size_t>(n) * t * 2);
                ops::linear_add(x, weight, out, policy, small, nullptr);
            } else {
                cuda_check(cudaMemset(d_out.p, 0xFF, static_cast<std::size_t>(n) * t * 2), "poison");
                ops::linear(x, weight, out, policy, small, nullptr);
            }
            cuda_check(cudaDeviceSynchronize(), "linear (plain)");
            const auto plain = download_bf16(d_out.p, static_cast<std::size_t>(n) * t);
            std::size_t differ = 0;
            for (std::size_t i = 0; i < plain.size(); ++i) differ += plain[i] != got_bits[i];
            if (differ != 0) {
                std::cerr << label << " T=" << t << ": staged and plain routes differ in " << differ << " outputs\n";
                ++failures;
            }
        }
        const auto checked_bits = checked(got_bits, t);
        std::vector<double> got(checked_bits.size());
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(checked_bits[i]);
        if (tensor_cores && ops::detail::sm70_tensor_core_admits(n, k, t)) {
            const std::span<const double> ref(exact.data(), got.size());
            failures += test::verify_reduction(label + " T=" + std::to_string(t) + " (tensor cores)", got, ref,
                                               kGgmlQ81Criterion);
            std::printf("%s T=%d: relative L2 against FP64 over the BF16 activations: tensor cores %.3e, "
                        "the A8 route's oracle (its Q8_1 cast alone) %.3e\n",
                        label.c_str(), static_cast<int>(t), relative_l2(got, ref),
                        relative_l2(std::span<const double>(expected.data(), got.size()), ref));
            continue;
        }
        const std::span<const double> ref(expected.data(), got.size());
        failures += test::verify_reduction(label + " T=" + std::to_string(t), got, ref,
                                           kGgmlQ81Criterion);
        if (!emulated.empty() && !small_t && !prefill) {
            const auto& route = emulated[t <= ops::detail::kGgmlDecodeMaxTokens ? 0 : 1];
            std::size_t differ = 0;
            for (std::size_t i = 0; i < checked_bits.size(); ++i) differ += checked_bits[i] != route[i];
            if (differ != 0) {
                std::cerr << label << " T=" << t << ": " << differ << " outputs differ from the host emulation\n";
                ++failures;
            }
        }
    }

    // The prefill route: every width's columns are the widest call's bits.
    if (!prefill_bits.empty()) {
        const auto& widest = prefill_bits.back().second;
        for (const auto& [t, bits] : prefill_bits) {
            if (!std::equal(bits.begin(), bits.end(), widest.begin())) {
                std::cerr << label << " prefill T=" << t << ": columns differ from the " << prefill_bits.back().first
                          << "-column call\n";
                ++failures;
            }
        }
    }

    // MTP verification: on the decode route a T-column call's column c equals the one-column call on
    // x[:, c], bit for bit (every format, not only the emulated affine ones).
    {
        const auto one_column = [&](std::int32_t first, std::int32_t t) {
            const std::size_t capacity =
                add ? ops::linear_add_workspace_capacity_bytes(format, n, k, LinearPolicy::AllowA8, t, t)
                    : ops::linear_workspace_capacity_bytes(format, n, k, LinearPolicy::AllowA8, t, t);
            DeviceArena workspace(std::max<std::size_t>(capacity, 256));
            Tensor x(static_cast<std::uint16_t*>(d_x.p) + static_cast<std::size_t>(first) * k, DType::BF16, {k, t});
            Tensor out(d_out.p, DType::BF16, {n, t});
            if (add) {
                d_out.copy_from_host(residual.data() + static_cast<std::size_t>(first) * n,
                                     static_cast<std::size_t>(n) * t * 2);
                ops::linear_add(x, weight, out, LinearPolicy::AllowA8, workspace, nullptr);
            } else {
                cuda_check(cudaMemset(d_out.p, 0xFF, static_cast<std::size_t>(n) * t * 2), "poison");
                ops::linear(x, weight, out, LinearPolicy::AllowA8, workspace, nullptr);
            }
            cuda_check(cudaDeviceSynchronize(), "linear (column identity)");
            return download_bf16(d_out.p, static_cast<std::size_t>(n) * t);
        };
        if (small_t_call(format, n, k, 2)) {
            // The small-T route: the oracle at widths the list above skips, and within each of its
            // two configurations (two-block stages to 16 columns, one-block stages from 17 to 64,
            // where the shape is whole 128-row tiles) every width's columns the widest call's bits.
            struct Band {
                std::int32_t first, widest, middle;
            };
            for (const Band band : {Band{2, 16, 12}, Band{17, ops::detail::kGgmlQ4kSmallTMaxTokens, 40}}) {
                if (!small_t_call(format, n, k, band.first)) continue;
                const auto reference = one_column(0, band.widest);
                for (const std::int32_t t : {band.middle, band.widest}) {
                    const auto bits         = t == band.widest ? reference : one_column(0, t);
                    const auto checked_bits = checked(bits, t);
                    std::vector<double> got(checked_bits.size());
                    for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(checked_bits[i]);
                    failures += test::verify_reduction(label + " small-T T=" + std::to_string(t), got,
                                                       std::span<const double>(expected.data(), got.size()),
                                                       kGgmlQ81Criterion);
                }
                for (std::int32_t t = band.first; t < band.widest; ++t) {
                    const auto bits = one_column(0, t);
                    if (!std::equal(bits.begin(), bits.end(), reference.begin())) {
                        std::cerr << label << " small-T T=" << t << ": columns differ from the " << band.widest
                                  << "-column call\n";
                        ++failures;
                    }
                }
            }
        } else {
            // Q8_0 where sm_70's tensor-core route covers K (ggml_q8_hmma.cuh): every width up to 16.
            const std::int32_t columns = format == QType::GGML_Q8_0 && ops::detail::ggml_q8_hmma_covers(k)
                                             ? ops::detail::kGgmlQ8HmmaMaxTokens
                                             : ops::detail::kGgmlDecodeMaxTokens;
            std::vector<std::vector<std::uint16_t>> single;
            for (std::int32_t c = 0; c < columns; ++c) single.push_back(one_column(c, 1));
            for (std::int32_t t = 2; t <= columns; ++t) {
                const auto wide = one_column(0, t);
                for (std::int32_t c = 0; c < t; ++c) {
                    if (!std::equal(single[c].begin(), single[c].end(),
                                    wide.begin() + static_cast<std::size_t>(c) * n)) {
                        std::cerr << label << " T=" << t << ": column " << c
                                  << " differs from the one-column call\n";
                        ++failures;
                    }
                }
            }
        }
    }

    // The int8 tensor-core decode route: T = 1..8 against its emulation, T = 9 the AllowA8 wide route.
    const auto mma_emulated = emulate_mma(format, checked_blocks, m, k, xq, reference_residual);
    const auto run          = [&](LinearPolicy policy, std::int32_t t) {
        const std::size_t capacity = add ? ops::linear_add_workspace_capacity_bytes(format, n, k, policy, t, t)
                                         : ops::linear_workspace_capacity_bytes(format, n, k, policy, t, t);
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        Tensor x(d_x.p, DType::BF16, {k, t});
        Tensor out(d_out.p, DType::BF16, {n, t});
        if (add) {
            d_out.copy_from_host(residual.data(), static_cast<std::size_t>(n) * t * 2);
            ops::linear_add(x, weight, out, policy, workspace, nullptr);
        } else {
            cuda_check(cudaMemset(d_out.p, 0xFF, static_cast<std::size_t>(n) * t * 2), "poison");
            ops::linear(x, weight, out, policy, workspace, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "linear");
        return download_bf16(d_out.p, static_cast<std::size_t>(n) * t);
    };
    int mma_failures = 0;
    for (std::int32_t t = 1; t <= ops::detail::kGgmlDecodeMaxTokens + 1; ++t) {
        const std::string what = label + " AllowA8GgmlDecodeMma T=" + std::to_string(t);
        const auto bits        = run(LinearPolicy::AllowA8GgmlDecodeMma, t);
        const auto checked_bits = checked(bits, t);
        std::vector<double> got(checked_bits.size());
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(checked_bits[i]);
        mma_failures += test::verify_reduction(what, got, std::span<const double>(expected.data(), got.size()),
                                               kGgmlQ81Criterion);
        std::size_t differ = 0;
        if (t <= ops::detail::kGgmlDecodeMaxTokens) {
            for (std::size_t i = 0; i < checked_bits.size(); ++i) differ += checked_bits[i] != mma_emulated[i];
            if (differ != 0) { std::cerr << what << ": " << differ << " outputs differ from the host emulation\n"; }
        } else if (!small_t_call(format, n, k, t)) { // AllowA8 takes the small-T route there
            const auto wide = run(LinearPolicy::AllowA8, t);
            for (std::size_t i = 0; i < bits.size(); ++i) differ += bits[i] != wide[i];
            if (differ != 0) { std::cerr << what << ": " << differ << " outputs differ from AllowA8's wide route\n"; }
        }
        mma_failures += differ != 0;
    }
    if (mma_failures == 0) {
        std::cout << label << " AllowA8GgmlDecodeMma: T=1..8 equal to the emulation bit for bit, T=9 to AllowA8, "
                  << "within the FP64 criterion\n";
    }
    return failures + mma_failures;
}

constexpr test::ReductionCriterion kCublasCriterion{0.04, 1.0 / 256.0, 0.06};

int run_cublas_route(std::int32_t n, std::int32_t k, bool add, bool unit_headers) {
    const QType format       = QType::GGML_Q4_K;
    const std::uint32_t seed = static_cast<std::uint32_t>(n * 131 + k * 7 + 977);
    auto blocks              = make_blocks(format, n, k, seed);
    if (unit_headers) {
        const std::size_t bytes = ggml_block(format).bytes;
        for (std::size_t b = 0; b < blocks.size() / bytes; ++b) {
            std::memset(&blocks[b * bytes + 4], 0x01, 8);
            std::memset(&blocks[b * bytes + 12], 0x11, 4);
        }
    }
    constexpr std::int32_t kWidest = 1700;
    std::vector<std::int32_t> rows;
    for (std::int32_t r = 0; r < n; r += std::max(1, n / 256)) rows.push_back(r);
    const auto m                = static_cast<std::int32_t>(rows.size());
    const std::size_t row_bytes = static_cast<std::size_t>(k) / 256 * ggml_block(format).bytes;
    std::vector<std::uint8_t> checked_blocks;
    for (const std::int32_t r : rows) {
        const auto first =
            blocks.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * row_bytes);
        checked_blocks.insert(checked_blocks.end(), first,
                              first + static_cast<std::ptrdiff_t>(row_bytes));
    }
    std::vector<float> w(static_cast<std::size_t>(m) * k);
    test::ggml::decode_blocks(format, std::as_bytes(std::span(checked_blocks)), w);
    const auto x_bits = make_activation(k, kWidest, seed ^ 0x5bd1e995U);
    std::vector<double> xr(x_bits.size());
    for (std::size_t i = 0; i < xr.size(); ++i) xr[i] = bf16_to_f32(x_bits[i]);
    std::vector<std::uint16_t> residual;
    if (add) {
        std::mt19937 rng(seed + 1);
        std::uniform_real_distribution<float> unit(-4.0F, 4.0F);
        residual.resize(static_cast<std::size_t>(n) * kWidest);
        for (auto& v : residual) v = f32_to_bf16(unit(rng));
    }

    DeviceBuffer d_w(blocks.size());
    d_w.copy_from_host(blocks.data(), blocks.size());
    DeviceBuffer d_x(x_bits.size() * 2);
    d_x.copy_from_host(x_bits.data(), x_bits.size() * 2);
    DeviceBuffer d_out(static_cast<std::size_t>(n) * kWidest * 2);
    const Weight weight     = device_weight(format, n, k, d_w);
    const std::string label = std::string(add ? "linear_add " : "linear ") + "ggml_q4_k [" +
                              std::to_string(n) + "," + std::to_string(k) + "]" +
                              (unit_headers ? " unit scales" : "") + " cuBLAS";
    const auto policy = LinearPolicy::AllowA8;
    const auto call   = [&](std::int32_t t, std::size_t capacity) {
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        Tensor x(d_x.p, DType::BF16, {k, t});
        Tensor out(d_out.p, DType::BF16, {n, t});
        if (add) {
            d_out.copy_from_host(residual.data(), static_cast<std::size_t>(n) * t * 2);
            ops::linear_add(x, weight, out, policy, workspace, nullptr);
        } else {
            cuda_check(cudaMemset(d_out.p, 0xFF, static_cast<std::size_t>(n) * t * 2), "poison");
            ops::linear(x, weight, out, policy, workspace, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "linear (cuBLAS route)");
        return download_bf16(d_out.p, static_cast<std::size_t>(n) * t);
    };
    int failures = 0;
    std::vector<std::uint16_t> wide;
    for (const std::int32_t t : {kWidest, ops::detail::kGgmlQ4kCublasMinTokens}) {
        const std::size_t capacity =
            add ? ops::linear_add_workspace_capacity_bytes(format, n, k, policy, t, t)
                : ops::linear_workspace_capacity_bytes(format, n, k, policy, t, t);
        const auto bits = call(t, capacity);
        std::vector<std::uint16_t> checked_residual;
        if (add) checked_residual = gather_rows(residual, n, t, rows);
        const std::vector<double> xt(xr.begin(), xr.begin() + static_cast<std::ptrdiff_t>(k) * t);
        const auto ref          = oracle_of(w, xt, m, k, t, add ? &checked_residual : nullptr);
        const auto checked_bits = gather_rows(bits, n, t, rows);
        std::vector<double> got(checked_bits.size());
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(checked_bits[i]);
        failures +=
            test::verify_reduction(label + " T=" + std::to_string(t), got, ref, kCublasCriterion);
        std::printf("%s T=%d: relative L2 against FP64 over the BF16 activations %.3e\n",
                    label.c_str(), static_cast<int>(t), relative_l2(got, ref));
        if (t == kWidest) {
            wide = bits;
        } else if (!std::equal(bits.begin(), bits.end(), wide.begin())) {
            std::cerr << label << " T=" << t << ": columns differ from the " << kWidest
                      << "-column call\n";
            ++failures;
        }
        // Without room for the route's scratch the call keeps the GEMM, whose sums differ.
        const auto gemm = call(t, ops::detail::ggml_q4k_gemm_workspace_bytes(k, t));
        if (std::equal(gemm.begin(), gemm.end(), bits.begin())) {
            std::cerr << label << " T=" << t
                      << ": the GEMM fallback gave the cuBLAS route's bits\n";
            ++failures;
        }
    }
    return failures;
}

// linear_pair on (first, second) at [n1, k] and [n2, k], T = 1..linear_pair_ggml_max_tokens (8, or 16 for Q8_0
// pairs on sm_70): both outputs against the FP64 oracle and bit for bit against linear() of each weight alone.
int run_pair(QType first, QType second, std::int32_t n1, std::int32_t n2, std::int32_t k) {
    const std::uint32_t seed = static_cast<std::uint32_t>(n1 * 17 + n2 * 5 + k + 97 * static_cast<int>(first) + static_cast<int>(second));
    const auto blocks1       = make_blocks(first, n1, k, seed);
    const auto blocks2       = make_blocks(second, n2, k, seed ^ 0x9e3779b9U);
    std::vector<float> w1(static_cast<std::size_t>(n1) * k), w2(static_cast<std::size_t>(n2) * k);
    test::ggml::decode_blocks(first, std::as_bytes(std::span(blocks1)), w1);
    test::ggml::decode_blocks(second, std::as_bytes(std::span(blocks2)), w2);
    // Widths 9-16 exist only on sm_70's Q8_0 route; the weights' alignment is the device buffers'.
    const std::int32_t kPairTokens =
        first == QType::GGML_Q8_0 && second == QType::GGML_Q8_0 && ops::detail::ggml_q8_hmma_covers(k) &&
                n1 % 16 == 0 && n2 % 16 == 0
            ? ops::detail::kGgmlQ8HmmaMaxTokens
            : ops::detail::kGgmlDecodeMaxTokens;
    const auto x_bits = make_activation(k, kPairTokens, seed ^ 0x5bd1e995U);
    const Q81 xq      = cast_q81(x_bits, k, kPairTokens);
    const auto want1  = oracle(w1, xq, n1, k, kPairTokens, nullptr);
    const auto want2  = oracle(w2, xq, n2, k, kPairTokens, nullptr);

    DeviceBuffer d_w1(blocks1.size()), d_w2(blocks2.size());
    d_w1.copy_from_host(blocks1.data(), blocks1.size());
    d_w2.copy_from_host(blocks2.data(), blocks2.size());
    DeviceBuffer d_x(x_bits.size() * 2);
    d_x.copy_from_host(x_bits.data(), x_bits.size() * 2);
    const std::size_t out1_bytes = static_cast<std::size_t>(n1) * kPairTokens * 2;
    const std::size_t out2_bytes = static_cast<std::size_t>(n2) * kPairTokens * 2;
    DeviceBuffer d_o1(out1_bytes), d_o2(out2_bytes), d_r1(out1_bytes), d_r2(out2_bytes);
    const Weight weight1 = device_weight(first, n1, k, d_w1);
    const Weight weight2 = device_weight(second, n2, k, d_w2);
    DeviceArena workspace(256);

    const std::string label = std::string("linear_pair ") + format_name(first) + "+" + format_name(second) + " [" +
                              std::to_string(n1) + (n1 == n2 ? "" : "/" + std::to_string(n2)) + "," +
                              std::to_string(k) + "]";
    int failures = 0;
    for (std::int32_t t = 1; t <= kPairTokens; ++t) {
        if (ops::linear_pair_workspace_capacity_bytes(weight1, weight2, t, t) != 0) {
            std::cerr << label << " T=" << t << ": nonzero workspace\n";
            ++failures;
        }
        Tensor x(d_x.p, DType::BF16, {k, t});
        Tensor o1(d_o1.p, DType::BF16, {n1, t}), o2(d_o2.p, DType::BF16, {n2, t});
        Tensor r1(d_r1.p, DType::BF16, {n1, t}), r2(d_r2.p, DType::BF16, {n2, t});
        for (const auto* buffer : {&d_o1, &d_o2, &d_r1, &d_r2}) {
            cuda_check(cudaMemset(buffer->p, 0xFF, buffer->bytes), "poison");
        }
        ops::linear_pair(x, weight1, weight2, o1, o2, nullptr);
        ops::linear(x, weight1, r1, LinearPolicy::AllowA8, workspace, nullptr);
        ops::linear(x, weight2, r2, LinearPolicy::AllowA8, workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "linear_pair");
        const std::size_t count1 = static_cast<std::size_t>(n1) * t, count2 = static_cast<std::size_t>(n2) * t;
        const auto got1 = download_bf16(d_o1.p, count1), got2 = download_bf16(d_o2.p, count2);
        const auto ref1 = download_bf16(d_r1.p, count1), ref2 = download_bf16(d_r2.p, count2);
        if (got1 != ref1 || got2 != ref2) {
            std::cerr << label << " T=" << t << ": outputs differ from linear() bit for bit\n";
            ++failures;
        }
        for (int which = 0; which < 2; ++which) {
            const auto& bits = which == 0 ? got1 : got2;
            std::vector<double> got(bits.size());
            for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(bits[i]);
            const auto& want = which == 0 ? want1 : want2;
            failures += test::verify_reduction(label + (which == 0 ? " first" : " second") + " T=" + std::to_string(t),
                                               got, std::span<const double>(want.data(), got.size()), kGgmlQ81Criterion);
        }
    }
    if (failures == 0) {
        std::cout << label << ": T=1.." << kPairTokens << " equal to linear() bit for bit, within the FP64 criterion\n";
    }
    return failures;
}

// --- the cast, exactly -------------------------------------------------------------------------

// Groups that pin the rounding rule: with max|x| = 127 the scale is exactly 1, so x * 127 / max
// lands on .5 ties (2.5 -> 2, 3.5 -> 4, -0.5 -> -0) and the cast must round them to even.
std::vector<std::uint16_t> make_cast_activation(std::int32_t k, std::int32_t t) {
    auto x = make_activation(k, t, 0xC0FFEEU);
    const float ties[32] = {127.0F, 2.5F, -2.5F, 3.5F, -3.5F, 0.5F, -0.5F, 1.5F,  -1.5F, 4.5F, 5.5F,
                            6.5F,   7.5F, -7.5F, 8.5F, 9.5F,  1.0F, -1.0F, 0.0F,  -0.0F, 10.5F,
                            11.5F,  12.5F, 13.5F, 14.5F, 15.5F, 16.5F, 17.5F, 18.5F, 19.5F, 20.5F,
                            -21.5F};
    for (std::int32_t col = 0; col < t; ++col) {
        for (int i = 0; i < 32; ++i) x[static_cast<std::size_t>(col) * k + 32 + i] = f32_to_bf16(ties[i]);
        // A group of true BF16 subnormals (multiples of 2^-133, where 127 / amax overflows FP32)
        // and one far above 1.
        for (int i = 0; i < 32; ++i) {
            x[static_cast<std::size_t>(col) * k + 64 + i] =
                f32_to_bf16(std::ldexp(static_cast<float>(i - 16), -133));
            x[static_cast<std::size_t>(col) * k + 96 + i] =
                f32_to_bf16(std::ldexp(static_cast<float>(3 * i - 47), 90));
        }
    }
    return x;
}

// The wide route's cast through its private launcher, compared byte for byte.
int cast_exact(std::int32_t k, std::int32_t t) {
    const auto x  = make_cast_activation(k, t);
    const Q81 ref = cast_q81(x, k, t);
    DeviceBuffer d_x(x.size() * 2);
    d_x.copy_from_host(x.data(), x.size() * 2);
    DeviceBuffer d_q(ref.q.size());
    DeviceBuffer d_d(ref.d.size() * 4);
    ops::detail::ggml_quantize_q8_1_launch(static_cast<const __nv_bfloat16*>(d_x.p), k, t,
                                           static_cast<std::int8_t*>(d_q.p),
                                           static_cast<float*>(d_d.p), nullptr);
    cuda_check(cudaDeviceSynchronize(), "cast");
    std::vector<std::int8_t> q(ref.q.size());
    std::vector<float> d(ref.d.size());
    cuda_check(cudaMemcpy(q.data(), d_q.p, q.size(), cudaMemcpyDeviceToHost), "q");
    cuda_check(cudaMemcpy(d.data(), d_d.p, d.size() * 4, cudaMemcpyDeviceToHost), "d");
    std::size_t bad_q = 0, bad_d = 0;
    for (std::size_t i = 0; i < q.size(); ++i) bad_q += q[i] != ref.q[i];
    for (std::size_t i = 0; i < d.size(); ++i) {
        bad_d += std::bit_cast<std::uint32_t>(d[i]) != std::bit_cast<std::uint32_t>(ref.d[i]);
    }
    const std::string label = "Q8_1 cast K=" + std::to_string(k) + " T=" + std::to_string(t);
    if (bad_q || bad_d) {
        std::cerr << label << ": " << bad_q << " codes and " << bad_d << " scales differ\n";
        return 1;
    }
    std::cout << label << ": exact (" << q.size() << " codes, " << d.size() << " scales)\n";
    return 0;
}

// The cast through the public Op on both routes. A Q8_0 [2560, 640] weight whose row r is one code
// of 1 at column r % 640 with block scale s makes y[r, t] = q[t, r % 640] d[t, (r % 640) / 32] s.
// One code step is at least 1 / 127 of that value, far above the 2^-9 BF16 rounding, so a single
// mis-rounded or mis-scaled code fails the check, provided y is a normal BF16. s = 1 except over
// the subnormal group (columns 64..95), where q d is itself a BF16 subnormal (spacing 2^-133, a
// whole step or more) and would hide its codes; there s = 2^15 lifts y into the normal range. s is
// a power of two, so the product is exact on both routes.
int cast_probe() {
    constexpr std::int32_t n = 2560, k = 640;
    constexpr std::int32_t kSubnormalBlock = 2;
    constexpr double kSubnormalLift        = 0x1p+15;
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(n) * (k / 32) * 34, 0);
    const std::uint16_t one  = fp16_bits(false, 0, 0);
    const std::uint16_t lift = fp16_bits(false, 15, 0);
    for (std::int32_t r = 0; r < n; ++r) {
        for (std::int32_t b = 0; b < k / 32; ++b) {
            std::memcpy(&blocks[(static_cast<std::size_t>(r) * (k / 32) + b) * 34],
                        b == kSubnormalBlock ? &lift : &one, 2);
        }
        const std::int32_t col = r % k;
        blocks[(static_cast<std::size_t>(r) * (k / 32) + col / 32) * 34 + 2 + col % 32] = 1;
    }
    DeviceBuffer d_w(blocks.size());
    d_w.copy_from_host(blocks.data(), blocks.size());
    const Weight weight = device_weight(QType::GGML_Q8_0, n, k, d_w);
    const auto x        = make_cast_activation(k, 65);
    const Q81 ref       = cast_q81(x, k, 65);
    DeviceBuffer d_x(x.size() * 2);
    d_x.copy_from_host(x.data(), x.size() * 2);
    DeviceBuffer d_out(static_cast<std::size_t>(n) * 65 * 2);
    int failures = 0;
    for (const std::int32_t t : {1, 3, 8, 9, 65}) {
        // The sm_70 tensor-core route casts nothing (run_problem holds it to the BF16 oracle).
        if (ops::detail::sm70_tensor_core_admits(n, k, t)) continue;
        const std::size_t capacity =
            ops::linear_workspace_capacity_bytes(QType::GGML_Q8_0, n, k, LinearPolicy::AllowA8, t, t);
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        Tensor xt(d_x.p, DType::BF16, {k, t});
        Tensor out(d_out.p, DType::BF16, {n, t});
        ops::linear(xt, weight, out, LinearPolicy::AllowA8, workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "probe");
        const auto got = download_bf16(d_out.p, static_cast<std::size_t>(n) * t);
        std::size_t bad = 0;
        for (std::int32_t col = 0; col < t; ++col) {
            for (std::int32_t r = 0; r < n; ++r) {
                const std::size_t xi = static_cast<std::size_t>(col) * k + r % k;
                const double s       = (r % k) / 32 == kSubnormalBlock ? kSubnormalLift : 1.0;
                const double want    = static_cast<double>(ref.q[xi]) * ref.d[xi / 32] * s;
                const double y       = bf16_to_f32(got[static_cast<std::size_t>(col) * n + r]);
                const bool ok = want == 0.0 ? y == 0.0 : std::fabs(y - want) <= std::fabs(want) * 0x1p-8;
                bad += !ok;
            }
        }
        if (bad) {
            std::cerr << "Q8_1 cast probe T=" << t << ": " << bad << " outputs off the cast\n";
            ++failures;
        } else {
            std::cout << "Q8_1 cast probe T=" << t << ": every q d reproduced\n";
        }
    }
    return failures;
}

// --- admission ----------------------------------------------------------------------------------

template <class F>
int expect_throw(const char* what, F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "admission: expected rejection: " << what << '\n';
    return 1;
}

int admission() {
    int failures = 0;
    const auto policy = LinearPolicy::AllowA8;
    failures += expect_throw("A16Only GGML linear", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::GGML_IQ4_XS, 10240, 2560,
                                                   LinearPolicy::A16Only, 1, 1);
    });
    failures += expect_throw("A16Only GGML linear_add", [] {
        (void)ops::linear_add_workspace_capacity_bytes(QType::GGML_IQ4_XS, 2560, 6144, 1, 1);
    });
    failures += expect_throw("unregistered shape", [&] {
        (void)ops::linear_workspace_capacity_bytes(QType::GGML_IQ4_XS, 4096, 2560, policy, 1, 1);
    });
    failures += expect_throw("unregistered format at a registered shape", [&] {
        (void)ops::linear_workspace_capacity_bytes(QType::GGML_Q8_0, 12288, 2560, policy, 1, 1);
    });
    failures += expect_throw("linear_add on a linear-only shape", [&] {
        (void)ops::linear_add_workspace_capacity_bytes(QType::GGML_IQ4_XS, 10240, 2560, policy, 1,
                                                       1);
    });
    failures += expect_throw("IQ2_S has no linear", [&] {
        (void)ops::linear_workspace_capacity_bytes(QType::GGML_IQ2_S, 640, 2560, policy, 1, 1);
    });
    // AllowA8GgmlDecodeMma: the GGML formats' policy only, and the route needs a 16-byte aligned weight.
    failures += expect_throw("AllowA8GgmlDecodeMma on a BF16 linear", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::BF16, 2560, 2560, LinearPolicy::AllowA8GgmlDecodeMma, 1, 1);
    });
    failures += expect_throw("AllowA8GgmlDecodeMma on an FP8 linear_add", [] {
        (void)ops::linear_add_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, 5120, 6144,
                                                       LinearPolicy::AllowA8GgmlDecodeMma, 1, 1);
    });
    if (ops::linear_workspace_capacity_bytes(QType::GGML_Q8_0, 2560, 640, LinearPolicy::AllowA8GgmlDecodeMma, 1, 8) !=
            0 ||
        ops::linear_workspace_capacity_bytes(QType::GGML_Q8_0, 2560, 640, LinearPolicy::AllowA8GgmlDecodeMma, 1, 9) !=
            ops::linear_workspace_capacity_bytes(QType::GGML_Q8_0, 2560, 640, policy, 1, 9)) {
        std::cerr << "admission: AllowA8GgmlDecodeMma workspace differs from AllowA8's\n";
        ++failures;
    }
    {
        // A Q8_0 matrix two bytes past a 16-byte boundary: admitted by AllowA8 (2-byte rows), refused
        // by the tensor-core route at T <= 8.
        constexpr std::int32_t n = 2560, k = 640;
        const std::size_t bytes  = static_cast<std::size_t>(n) * (k / 32) * 34;
        DeviceBuffer storage(bytes + 16);
        cuda_check(cudaMemset(storage.p, 0, bytes + 16), "zero");
        Weight weight      = device_weight(QType::GGML_Q8_0, n, k, storage);
        weight.payload     = static_cast<std::byte*>(storage.p) + 2;
        weight.qdata       = weight.payload;
        DeviceBuffer d_x(static_cast<std::size_t>(k) * 2 * 2), d_out(static_cast<std::size_t>(n) * 2 * 2);
        cuda_check(cudaMemset(d_x.p, 0, d_x.bytes), "zero x");
        DeviceArena workspace(256);
        Tensor x(d_x.p, DType::BF16, {k, 1});
        Tensor out(d_out.p, DType::BF16, {n, 1});
        ops::linear(x, weight, out, policy, workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "misaligned AllowA8");
        failures += expect_throw("AllowA8GgmlDecodeMma with a misaligned weight", [&] {
            ops::linear(x, weight, out, LinearPolicy::AllowA8GgmlDecodeMma, workspace, nullptr);
        });
    }
    // An interval reserves for its widest point.
    const auto wide = ops::linear_workspace_capacity_bytes(QType::GGML_IQ4_XS, 10240, 2560, policy,
                                                           1, 4096);
    const auto point = ops::linear_workspace_capacity_bytes(QType::GGML_IQ4_XS, 10240, 2560, policy,
                                                            4096, 4096);
    if (wide != point || point < static_cast<std::size_t>(4096) * 2560 + 4096 * 80 * 4) {
        std::cerr << "admission: workspace interval " << wide << " vs point " << point << '\n';
        ++failures;
    }
    return failures;
}

int pair_admission() {
    int failures = 0;
    DeviceBuffer a(static_cast<std::size_t>(640) * 2560), b(a.bytes);
    const Weight iq4  = device_weight(QType::GGML_IQ4_XS, 640, 2560, a);
    const Weight q6   = device_weight(QType::GGML_Q6_K, 640, 2560, b);
    const Weight nl   = device_weight(QType::GGML_IQ4_NL, 640, 2560, b);
    const Weight wide = device_weight(QType::GGML_IQ4_XS, 10240, 2560, b);
    failures += expect_throw("pair beyond the decode route", [&] { (void)ops::linear_pair_workspace_capacity_bytes(iq4, q6, 1, 9); });
    {
        // Qwen4-35B-A3B's Q8_0 pair at K 2048: 16 columns where sm_70's tensor-core route covers it, else 8.
        DeviceBuffer c(static_cast<std::size_t>(512) * 2048 * 2), d(c.bytes);
        const Weight q8a = device_weight(QType::GGML_Q8_0, 512, 2048, c);
        const Weight q8b = device_weight(QType::GGML_Q8_0, 512, 2048, d);
        const std::int32_t widest = ops::detail::ggml_q8_hmma_covers(2048) ? 16 : 8;
        if (ops::linear_pair_ggml_max_tokens(q8a, q8b) != widest) {
            std::cerr << "admission: Q8_0 pair max tokens " << ops::linear_pair_ggml_max_tokens(q8a, q8b) << ", want "
                      << widest << '\n';
            ++failures;
        }
        try {
            (void)ops::linear_pair_workspace_capacity_bytes(q8a, q8b, 1, widest);
        } catch (const std::exception& error) {
            std::cerr << "admission: Q8_0 pair refused 1.." << widest << ": " << error.what() << '\n';
            ++failures;
        }
        failures += expect_throw("Q8_0 pair beyond its widest route",
                                 [&] { (void)ops::linear_pair_workspace_capacity_bytes(q8a, q8b, 1, widest + 1); });
        if (ops::linear_pair_ggml_max_tokens(iq4, q6) != 8) {
            std::cerr << "admission: IQ4_XS+Q6_K pair max tokens is not 8\n";
            ++failures;
        }
    }
    failures += expect_throw("pair with an unpaired format", [&] { (void)ops::linear_pair_workspace_capacity_bytes(iq4, nl, 1, 1); });
    failures += expect_throw("pair of unregistered different shapes", [&] { (void)ops::linear_pair_workspace_capacity_bytes(iq4, wide, 1, 1); });
    failures += expect_throw("pair at an unregistered pair shape", [&] { (void)ops::linear_pair_workspace_capacity_bytes(wide, wide, 1, 1); });
    return failures;
}

// --time: the decode route (AllowA8, dp4a) against the int8 tensor-core route (AllowA8GgmlDecodeMma)
// on one registered problem at T = 1, 2, 4 and 8, for --ggml-decode-mma's per-shape on/off timing.
// The weight is copied until the copies exceed the L2 cache several times over and the launches
// cycle through them, so every launch reads its weight from VRAM as a decode step does. Five rounds
// per policy, alternating which policy goes first; each round is 100 launches between two CUDA
// events. Prints one tab-separated line per T: label, T, median microseconds per launch of each
// route and their ratio. Measures only; it checks no outputs (the default mode does).
void time_problem(QType format, std::int32_t n, std::int32_t k, bool add) {
    constexpr int kLaunches = 100, kRounds = 5;
    const auto blocks       = make_blocks(format, n, k, static_cast<std::uint32_t>(n * 131 + k * 7));
    const auto x_bits       = make_activation(k, ops::detail::kGgmlDecodeMaxTokens, 0x5bd1e995U);
    const std::size_t copies =
        std::clamp<std::size_t>((std::size_t{96} << 20) / std::max<std::size_t>(blocks.size(), 1) + 1, 1, 64);
    std::vector<std::unique_ptr<DeviceBuffer>> storage;
    std::vector<Weight> weights;
    for (std::size_t c = 0; c < copies; ++c) {
        storage.push_back(std::make_unique<DeviceBuffer>(blocks.size()));
        storage.back()->copy_from_host(blocks.data(), blocks.size());
        weights.push_back(device_weight(format, n, k, *storage.back()));
    }
    DeviceBuffer d_x(x_bits.size() * 2);
    d_x.copy_from_host(x_bits.data(), x_bits.size() * 2);
    DeviceBuffer d_out(static_cast<std::size_t>(n) * ops::detail::kGgmlDecodeMaxTokens * 2);
    cuda_check(cudaMemset(d_out.p, 0, static_cast<std::size_t>(n) * ops::detail::kGgmlDecodeMaxTokens * 2), "zero");
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "event");
    cuda_check(cudaEventCreate(&stop), "event");
    const std::string label = std::string(add ? "linear_add " : "linear ") + format_name(format) + " [" +
                              std::to_string(n) + "," + std::to_string(k) + "]";
    for (const std::int32_t t : {1, 2, 4, 8}) {
        const LinearPolicy policies[2] = {LinearPolicy::AllowA8, LinearPolicy::AllowA8GgmlDecodeMma};
        std::vector<double> us[2];
        for (int round = 0; round < kRounds; ++round) {
            for (int order = 0; order < 2; ++order) {
                const int p              = (round + order) % 2;
                const std::size_t needed = add ? ops::linear_add_workspace_capacity_bytes(format, n, k, policies[p], t, t)
                                               : ops::linear_workspace_capacity_bytes(format, n, k, policies[p], t, t);
                DeviceArena workspace(std::max<std::size_t>(needed, 256));
                Tensor x(d_x.p, DType::BF16, {k, t});
                Tensor out(d_out.p, DType::BF16, {n, t});
                const auto launch = [&](int i) {
                    const Weight& w = weights[static_cast<std::size_t>(i) % copies];
                    if (add) {
                        ops::linear_add(x, w, out, policies[p], workspace, nullptr);
                    } else {
                        ops::linear(x, w, out, policies[p], workspace, nullptr);
                    }
                };
                for (int i = 0; i < 5; ++i) launch(i); // warm-up
                cuda_check(cudaEventRecord(start, nullptr), "record");
                for (int i = 0; i < kLaunches; ++i) launch(i);
                cuda_check(cudaEventRecord(stop, nullptr), "record");
                cuda_check(cudaEventSynchronize(stop), "sync");
                float ms = 0.0F;
                cuda_check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
                us[p].push_back(1000.0 * ms / kLaunches);
            }
        }
        for (auto& v : us) std::sort(v.begin(), v.end());
        const double dp4a = us[0][kRounds / 2], mma = us[1][kRounds / 2];
        std::printf("time\t%s\tT=%d\tdp4a %.2f us\tmma %.2f us\tmma/dp4a %.3f\n", label.c_str(), t, dp4a, mma,
                    mma / dp4a);
    }
    cuda_check(cudaEventDestroy(start), "event");
    cuda_check(cudaEventDestroy(stop), "event");
}

// Grouped small-T: several Q4_K weights sharing one activation quantisation give the same bits as
// the individual small-T calls at the same shapes/plan, and admission rejects bad widths/shapes.
int run_small_t_group() {
    constexpr std::int32_t k = 6656;
    constexpr std::int32_t t = 8;
    const std::int32_t rows[]   = {8704, 19968, 39936};
    const std::uint32_t seeds[] = {0x1357u, 0x2468u, 0x9753u};
    std::vector<std::unique_ptr<DeviceBuffer>> d_weights;
    std::vector<Weight> weights;
    std::vector<std::unique_ptr<DeviceBuffer>> d_out(3), d_ref(3);
    for (int i = 0; i < 3; ++i) {
        const auto blocks = make_blocks(QType::GGML_Q4_K, rows[i], k, seeds[i]);
        d_weights.push_back(std::make_unique<DeviceBuffer>(blocks.size()));
        d_weights.back()->copy_from_host(blocks.data(), blocks.size());
        weights.push_back(device_weight(QType::GGML_Q4_K, rows[i], k, *d_weights.back()));
        d_out[i] = std::make_unique<DeviceBuffer>(std::size_t(rows[i]) * t * 2);
        d_ref[i] = std::make_unique<DeviceBuffer>(std::size_t(rows[i]) * t * 2);
        d_out[i]->fill(0xff);
        d_ref[i]->fill(0xff);
    }
    const auto activation = make_activation(k, t, 0x5bd1e995u);
    DeviceBuffer d_x(activation.size() * 2);
    d_x.copy_from_host(activation.data(), activation.size() * 2);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_x.p);
    std::array<ops::detail::GgmlQ4kSmallTGroupEntry, 3> entries{};
    for (int i = 0; i < 3; ++i)
        entries[i] = {&weights[i], reinterpret_cast<__nv_bfloat16*>(d_out[i]->p)};
    int failures = 0;
    if (!ops::detail::ggml_q4k_small_t_group_supported(entries.data(), 3, k, t)) {
        std::cerr << "small_t_group: supported group rejected\n";
        ++failures;
    }
    Weight bad = weights[0];
    bad.n = 999;
    const ops::detail::GgmlQ4kSmallTGroupEntry bad_entry{&bad, entries[0].out};
    if (ops::detail::ggml_q4k_small_t_group_supported(&bad_entry, 1, k, t)) {
        std::cerr << "small_t_group: unregistered shape admitted\n";
        ++failures;
    }
    if (ops::detail::ggml_q4k_small_t_group_supported(entries.data(), 3, k, 1)) {
        std::cerr << "small_t_group: T=1 admitted\n";
        ++failures;
    }
    DeviceArena workspace(std::max<std::size_t>(
        ops::detail::ggml_q4k_small_t_group_workspace_bytes(entries.data(), 3, k, t), 256));
    ops::detail::ggml_q4k_small_t_group_launch(x, entries.data(), 3, k, t, workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), "small_t_group sync");
    for (int i = 0; i < 3; ++i) {
        DeviceArena ref_workspace(std::max<std::size_t>(
            ops::detail::ggml_q4k_small_t_workspace_bytes(rows[i], k, t), 256));
        ops::detail::ggml_q4k_small_t_launch(static_cast<const std::uint8_t*>(weights[i].qdata), x,
                                             reinterpret_cast<__nv_bfloat16*>(d_ref[i]->p),
                                             rows[i], k, t, false, ref_workspace, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "small_t_group ref sync");
    for (int i = 0; i < 3; ++i) {
        const std::size_t count = std::size_t(rows[i]) * t;
        const auto got = download_bf16(d_out[i]->p, count);
        const auto ref = download_bf16(d_ref[i]->p, count);
        std::size_t differ = 0;
        for (std::size_t j = 0; j < count; ++j) differ += got[j] != ref[j];
        if (differ != 0) {
            std::cerr << "small_t_group shape " << rows[i] << ": " << differ
                      << " outputs differ from individual small-T\n";
            ++failures;
        }
    }
    if (failures == 0) std::cout << "small_t_group: PASS\n";
    return failures;
}

// Fused small-T Q4_K SwiGLU vs the separate linear + silu_mul path on the registered Glimmer
// gate/up parent [39936, 6656] at T=2, 8, 16: bit-exact outputs.
int run_small_t_swiglu() {
    constexpr std::int32_t k = 6656, rows = 39936, out_rows = rows / 2;
    const auto blocks = make_blocks(QType::GGML_Q4_K, rows, k, 0x314159u);
    DeviceBuffer d_w(blocks.size());
    d_w.copy_from_host(blocks.data(), blocks.size());
    const Weight weight = device_weight(QType::GGML_Q4_K, rows, k, d_w);
    int failures = 0;
    for (const std::int32_t t : {2, 8, 16}) {
        const auto activation = make_activation(k, t, 0x5bd1e995u);
        DeviceBuffer d_x(activation.size() * 2), d_fused(std::size_t(out_rows) * t * 2),
            d_ref(std::size_t(out_rows) * t * 2), d_plane(std::size_t(rows) * t * 2);
        d_x.copy_from_host(activation.data(), activation.size() * 2);
        d_fused.fill(0xff);
        d_ref.fill(0xff);
        d_plane.fill(0xff);
        const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_x.p);
        if (!ops::detail::ggml_q4k_small_t_swiglu_supported(weight, t)) {
            std::cerr << "small_t_swiglu: T=" << t << " rejected\n";
            ++failures;
            continue;
        }
        DeviceArena ws_f(std::max<std::size_t>(
            ops::detail::ggml_q4k_small_t_swiglu_workspace_bytes(weight, t), 256));
        ops::detail::ggml_q4k_small_t_swiglu_launch(
            static_cast<const std::uint8_t*>(weight.qdata), x,
            reinterpret_cast<__nv_bfloat16*>(d_fused.p), rows, k, t, ws_f, nullptr);
        DeviceArena ws_l(std::max<std::size_t>(
            ops::linear_workspace_capacity_bytes(QType::GGML_Q4_K, rows, k,
                                                 LinearPolicy::AllowA8, t, t), 256));
        Tensor x_t(d_x.p, DType::BF16, {k, t});
        Tensor plane(d_plane.p, DType::BF16, {rows, t});
        ops::linear(x_t, weight, plane, LinearPolicy::AllowA8, ws_l, nullptr);
        Tensor gate = plane.slice(0, 0, out_rows);
        Tensor up = plane.slice(0, out_rows, out_rows);
        Tensor ref(d_ref.p, DType::BF16, {out_rows, t});
        ops::silu_mul(gate, up, ref, nullptr);
        cuda_check(cudaDeviceSynchronize(), "small_t_swiglu sync");
        const std::size_t count = std::size_t(out_rows) * t;
        const auto got = download_bf16(d_fused.p, count);
        const auto want = download_bf16(d_ref.p, count);
        std::size_t differ = 0;
        for (std::size_t j = 0; j < count; ++j) differ += got[j] != want[j];
        if (differ != 0) {
            std::cerr << "small_t_swiglu T=" << t << ": " << differ << " outputs differ\n";
            ++failures;
        }
    }
    if (failures == 0) std::cout << "small_t_swiglu: PASS\n";
    return failures;
}

QType parse_format(std::string_view name) {
    for (const QType f : {QType::GGML_IQ4_XS, QType::GGML_IQ3_S, QType::GGML_Q6_K, QType::GGML_Q5_K,
                          QType::GGML_Q4_K, QType::GGML_IQ4_NL, QType::GGML_Q8_0, QType::GGML_Q2_0}) {
        if (name == format_name(f)) return f;
    }
    throw std::invalid_argument("unknown --format " + std::string(name));
}

} // namespace

int main(int argc, char** argv) {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        bool have_format = false, timing = false, group_test = false, swiglu_test = false;
        QType format     = QType::GGML_IQ4_XS;
        std::int32_t n = 0, k = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--time") {
                timing = true;
            } else if (arg == "--small-t-group") {
                group_test = true;
            } else if (arg == "--small-t-swiglu") {
                swiglu_test = true;
            } else if (arg == "--format" && i + 1 < argc) {
                format      = parse_format(argv[++i]);
                have_format = true;
            } else if (arg == "--shape" && i + 2 < argc) {
                n = std::stoi(argv[++i]);
                k = std::stoi(argv[++i]);
            } else {
                throw std::invalid_argument(
                    "usage: ninfer_linear_ggml_test [--time] [--small-t-group] [--small-t-swiglu] [--format NAME] [--shape N K]");
            }
        }
        if (group_test || swiglu_test) {
            int failures = 0;
            if (group_test) failures += run_small_t_group();
            if (swiglu_test) failures += run_small_t_swiglu();
            return failures == 0 ? 0 : 1;
        }
        if (timing) {
            for (const auto& shape : ops::detail::kGgmlLinearShapes) {
                if (have_format && shape.format != format) continue;
                if (n != 0 && (shape.n != n || shape.k != k)) continue;
                time_problem(shape.format, shape.n, shape.k, false);
                if (shape.linear_add) time_problem(shape.format, shape.n, shape.k, true);
            }
            return 0;
        }
        int failures = 0;
        if (!have_format && n == 0) {
            failures += admission();
            failures += pair_admission();
            for (const auto& shape : ops::detail::kGgmlPairShapes) {
                for (const QType f1 : ops::detail::kGgmlPairFormats) {
                    for (const QType f2 : ops::detail::kGgmlPairFormats) {
                        // A format is a pair format wherever it is a registered linear at the shape
                        // (Q8_0 is, at the shared-expert gate/up and the GDN qkv/z only).
                        if (!ops::detail::ggml_pair_registered(f1, f2, shape.n1, shape.n2, shape.k)) { continue; }
                        failures += run_pair(f1, f2, shape.n1, shape.n2, shape.k);
                    }
                }
            }
            // Qwen4-35B-A3B's Q8_0 pairs at K = 2048.
            for (const auto& shape : ops::detail::kGgmlPairShapesQ8) {
                failures += run_pair(QType::GGML_Q8_0, QType::GGML_Q8_0, shape.n1, shape.n2, shape.k);
            }
            for (const std::int32_t kk : {640, 1280, 2304, 2560, 4096, 5120, 6144, 8192}) failures += cast_exact(kk, 300);
            failures += cast_probe();
        }
        for (const auto& shape : ops::detail::kGgmlLinearShapes) {
            if (have_format && shape.format != format) continue;
            if (n != 0 && (shape.n != n || shape.k != k)) continue;
            failures += run_problem(shape.format, shape.n, shape.k, false);
            if (shape.linear_add) failures += run_problem(shape.format, shape.n, shape.k, true);
            if (prefill_call(shape.format, shape.n, shape.k, kMaxTokens)) {
                failures += run_problem(shape.format, shape.n, shape.k, false, true);
                if (shape.linear_add) failures += run_problem(shape.format, shape.n, shape.k, true, true);
                for (const bool unit : {false, true}) {
                    failures += run_cublas_route(shape.n, shape.k, false, unit);
                    if (shape.linear_add)
                        failures += run_cublas_route(shape.n, shape.k, true, unit);
                }
            }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " GGML Linear/LinearAdd/LinearPair\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "GGML Linear: " << error.what() << '\n';
        return 1;
    }
}
