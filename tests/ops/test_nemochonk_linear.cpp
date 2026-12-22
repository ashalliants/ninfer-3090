// Written for NInfer-3090 (NemoChonk's dense weights in fewer bytes).
// The coded matrices of include/ninfer/ops/nemochonk_linear.h against the BF16 ones they stand for, every bit:
//
//   * encode, then decode: the BF16 words (random weights over many binades, signed zeros, blocks with 0 to 7 exceptions, MXFP8 groups with
//     subnormal codes), and one value that does not fit is counted;
//   * nemochonk_coded_linear against ops::linear on NemoChonk's wide shapes, 1 to 16 columns, both codes;
//   * nemochonk_coded_head against projection_fp32 on a [32768, 3072] head, 1 to 16 columns.
//
// NINFER_BENCH=1 also times the coded products against the BF16 ones at 1 and 4 columns.

#include "ninfer/ops/linear.h"
#include "ninfer/ops/nemochonk_linear.h"
#include "ninfer/ops/projection_fp32.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

void cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

struct Device {
    explicit Device(std::size_t bytes) : bytes(bytes) { cuda(cudaMalloc(&p, bytes)); }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    void* p = nullptr;
    std::size_t bytes;
};

// Complete on return: a small cudaMemcpy may return before its DMA ends, and the test's stream does not wait for the default one.
template <class T>
void upload(const Device& d, const std::vector<T>& from) {
    cuda(cudaMemcpy(d.p, from.data(), d.bytes, cudaMemcpyHostToDevice));
    cuda(cudaStreamSynchronize(nullptr));
}

template <class T>
std::vector<T> download(const Device& d) {
    std::vector<T> out(d.bytes / sizeof(T));
    cuda(cudaMemcpy(out.data(), d.p, d.bytes, cudaMemcpyDeviceToHost));
    return out;
}

std::uint16_t bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

std::vector<std::uint16_t> weights(ops::NemochonkCode code, int n, int k, std::mt19937& rng) {
    std::vector<std::uint16_t> w(static_cast<std::size_t>(n) * k);
    if (code == ops::NemochonkCode::Bf16c) {
        std::normal_distribution<float> normal(0.0F, 0.02F);
        for (auto& v : w) { v = bf16(normal(rng)); }
        // Block b gets b % 8 values far below the rest, zeros of both signs among them.
        for (std::size_t b = 0; b < w.size() / 256; ++b) {
            for (std::size_t e = 0; e < 256; ++e) { // no accidental exceptions: lift what is under the largest value's reach
                if ((w[b * 256 + e] & 0x7FFFU) < 0x3700U) { w[b * 256 + e] = static_cast<std::uint16_t>((w[b * 256 + e] & 0x80FFU) | 0x3700U); }
            }
            for (std::size_t e = 0; e < b % 8; ++e) {
                const std::uint16_t tiny[] = {0x0000, 0x8000, 0x0001, 0x9234, 0x2F01, 0x80FF, 0x1180};
                w[b * 256 + (b * 31 + e * 37) % 256] = tiny[e];
            }
        }
    } else {
        for (std::size_t g = 0; g < w.size() / 32; ++g) {
            const int s = 90 + static_cast<int>(rng() % 30);
            for (int j = 0; j < 32; ++j) { // any E4M3FN value but NaN, times 2^(s - 127)
                const unsigned c = rng() % 127U, e = c >> 3, m = c & 7U;
                const float v    = std::ldexp(e == 0 ? static_cast<float>(m) : 8.0F + static_cast<float>(m), (e == 0 ? -9 : static_cast<int>(e) - 10) + s - 127);
                w[g * 32 + static_cast<std::size_t>(j)] = static_cast<std::uint16_t>(bf16(v) | ((rng() & 1U) << 15));
            }
        }
    }
    return w;
}

const char* name(ops::NemochonkCode code) { return code == ops::NemochonkCode::Mxfp8 ? "mxfp8" : "bf16c"; }

struct Coded {
    Coded(ops::NemochonkCode code, int n, int k, const Device& rows, cudaStream_t stream) : data(ops::nemochonk_coded_bytes(code, n, k)) {
        m = {code, static_cast<const std::uint8_t*>(data.p), n, k};
        Device counter(8);
        cuda(cudaMemset(counter.p, 0, 8));
        cuda(cudaStreamSynchronize(nullptr));
        // In two parts, as the loader streams a matrix.
        const int half = n / 32 * 16;
        auto* out      = static_cast<std::uint8_t*>(data.p);
        ops::nemochonk_encode(rows.p, 0, half, m, out, static_cast<unsigned long long*>(counter.p), stream);
        ops::nemochonk_encode(static_cast<const std::uint16_t*>(rows.p) + static_cast<std::size_t>(half) * k, half, n - half, m, out,
                              static_cast<unsigned long long*>(counter.p), stream);
        cuda(cudaStreamSynchronize(stream));
        inexact = download<unsigned long long>(counter)[0];
    }
    Device data;
    ops::NemochonkCodedMatrix m;
    unsigned long long inexact = 0;
};

template <class F>
double best_ms(cudaStream_t stream, F&& f) {
    double best = 1e9;
    for (int i = 0; i < 40; ++i) {
        cuda(cudaStreamSynchronize(stream));
        const auto t0 = std::chrono::steady_clock::now();
        for (int j = 0; j < 8; ++j) { f(); }
        cuda(cudaStreamSynchronize(stream));
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8);
    }
    return best;
}

void run_case(ops::NemochonkCode code, int n, int k, bool head, cudaStream_t stream, bool bench) {
    std::mt19937 rng(static_cast<unsigned>(n * 7 + k));
    const std::string label = std::string(name(code)) + " [" + std::to_string(n) + ", " + std::to_string(k) + "]";
    const auto w = weights(code, n, k, rng);
    Device rows(w.size() * 2);
    upload(rows, w);
    const Coded coded(code, n, k, rows, stream);
    Device back(rows.bytes);
    Tensor decoded(back.p, DType::BF16, {k, n});
    ops::nemochonk_decode(coded.m, decoded, stream);
    cuda(cudaStreamSynchronize(stream));
    check(coded.inexact == 0 && download<std::uint16_t>(back) == w, label + ": decodes to the same words (" + std::to_string(coded.inexact) + " inexact)");

    if (!(head ? ops::nemochonk_coded_head_supports(n, k) : ops::nemochonk_coded_linear_supports(n, k))) {
#if defined(NINFER_SM70)
        std::printf("SKIP %s: its product (sm_70 sums in another order, so the loader codes nothing there)\n", label.c_str());
#else
        check(false, label + ": a shape the model has is supported");
#endif
        return;
    }
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> xs(static_cast<std::size_t>(k) * 16);
    for (auto& v : xs) { v = bf16(normal(rng)); }
    Device x(xs.size() * 2);
    upload(x, xs);
    const std::size_t width = head ? 4 : 2;
    const Weight plain{.payload = rows.p, .payload_bytes = rows.bytes, .qtype = QType::BF16, .shape = {n, k, 1, 1}, .padded_shape = {n, k, 1, 1}, .ndim = 2, .qdata = rows.p, .n = n, .k = k};
    const Tensor matrix(rows.p, DType::BF16, {k, n});
    const Tensor* parts[] = {&matrix};
    std::string wrong;
    for (const int columns : {1, 2, 3, 4, 7, 8, 9, 16}) {
        Device a(static_cast<std::size_t>(n) * columns * width), b(a.bytes);
        cuda(cudaMemset(a.p, 0x11, a.bytes));
        cuda(cudaMemset(b.p, 0x22, b.bytes));
        cuda(cudaStreamSynchronize(nullptr));
        const Tensor in(x.p, DType::BF16, {k, columns});
        Tensor want(a.p, head ? DType::FP32 : DType::BF16, {n, columns}), got(b.p, head ? DType::FP32 : DType::BF16, {n, columns});
        const auto plain_call = [&] { if (head) { ops::projection_fp32(in, parts, want, stream); } else { ops::linear(in, plain, want, stream); } };
        const auto coded_call = [&] { if (head) { ops::nemochonk_coded_head(in, coded.m, got, stream); } else { ops::nemochonk_coded_linear(in, coded.m, got, stream); } };
        plain_call();
        coded_call();
        cuda(cudaStreamSynchronize(stream));
        if (download<std::uint8_t>(a) != download<std::uint8_t>(b)) { wrong += " " + std::to_string(columns); }
        if (bench && (columns == 1 || columns == 4)) {
            const double p = best_ms(stream, plain_call), c = best_ms(stream, coded_call);
            std::printf("BENCH %s T=%d: bf16 %.4f ms (%.0f GB/s), coded %.4f ms (%.0f GB/s), %+.1f%%\n", label.c_str(), columns, p, rows.bytes / p / 1e6, c,
                        coded.data.bytes / c / 1e6, 100 * (c / p - 1));
        }
    }
    check(wrong.empty(), label + (head ? ": the head's bits at 1 to 16 columns" : ": the linear's bits at 1 to 16 columns") + (wrong.empty() ? "" : ", wrong at" + wrong));

    // A value the code cannot hold: 1 more bit of mantissa than E4M3 has, or an eighth exception in a block.
    auto spoilt = w;
    if (code == ops::NemochonkCode::Mxfp8) {
        spoilt[5] = static_cast<std::uint16_t>(spoilt[5] | 0x0008U);
    } else {
        for (int e = 0; e < 8; ++e) { spoilt[static_cast<std::size_t>(e) * 3] = 0x0123; }
    }
    upload(rows, spoilt);
    check(Coded(code, n, k, rows, stream).inexact == 1, label + ": one value that does not fit is counted");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "FAIL: no CUDA device\n");
        return 1;
    }
    cudaStream_t stream = nullptr;
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const bool bench = std::getenv("NINFER_BENCH") != nullptr;
    using ops::NemochonkCode;
    for (const auto& [n, k] : {std::pair{18528, 3072}, {18432, 3072}, {9216, 3072}, {4608, 3072}, {3072, 3072}, {1536, 3072}, {3072, 1536}}) { run_case(NemochonkCode::Bf16c, n, k, false, stream, bench); }
    for (const auto& [n, k] : {std::pair{12288, 3072}, {4096, 3072}, {3072, 4096}, {3072, 6144}, {3072, 12288}}) { run_case(NemochonkCode::Mxfp8, n, k, false, stream, bench); }
    run_case(NemochonkCode::Bf16c, 32768, 3072, true, stream, bench);
    cuda(cudaStreamDestroy(stream));
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
