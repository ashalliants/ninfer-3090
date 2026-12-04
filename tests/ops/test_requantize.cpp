// requantize_q8_0_to_iq4_xs: random Q8_0 rows requantized on the device and both decoded by the
// exact GGML block decoder. Each row's IQ4_XS copy stays within a 4-bit format's error of the Q8_0
// values, every block's bytes decode as valid IQ4_XS, and a second run writes the same bytes.

#include "ninfer/ops/requantize.h"

#include "core/device.h"
#include "ops/ggml_blocks_decode.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace ninfer;

int check_shape(std::int32_t rows, std::int32_t k, std::uint32_t seed) {
    const std::size_t q8_row = static_cast<std::size_t>(k) / 32 * 34, iq4_row = static_cast<std::size_t>(k) / 256 * 136;
    std::vector<std::byte> q8(q8_row * rows);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> spread(0.002F, 0.05F);
    std::vector<float> want(static_cast<std::size_t>(k) * rows);
    for (std::int32_t r = 0; r < rows; ++r) {
        const float row_scale = spread(rng);
        for (std::int32_t b = 0; b < k / 32; ++b) {
            // A head-like block: Gaussian values, now and then one outlier.
            float x[32], amax = 0.0F;
            for (float& v : x) {
                v    = normal(rng) * row_scale * (rng() % 64 == 0 ? 6.0F : 1.0F);
                amax = std::max(amax, std::fabs(v));
            }
            const __half_raw d = __half(amax / 127.0F);
            std::byte* block   = q8.data() + r * q8_row + b * 34;
            std::memcpy(block, &d.x, 2);
            const float df = test::ggml::detail::fp16(d.x);
            for (int j = 0; j < 32; ++j) {
                const int q = df > 0.0F ? static_cast<int>(std::lround(x[j] / df)) : 0;
                block[2 + j] = static_cast<std::byte>(static_cast<std::int8_t>(std::clamp(q, -127, 127)));
            }
        }
    }
    test::ggml::decode_blocks(QType::GGML_Q8_0, q8, want);
    void *src = nullptr, *dst = nullptr;
    CUDA_CHECK(cudaMalloc(&src, q8.size()));
    CUDA_CHECK(cudaMalloc(&dst, iq4_row * rows));
    CUDA_CHECK(cudaMemcpy(src, q8.data(), q8.size(), cudaMemcpyHostToDevice));
    std::vector<std::byte> first(iq4_row * rows), second(iq4_row * rows);
    ops::requantize_q8_0_to_iq4_xs(src, dst, rows, k, nullptr);
    CUDA_CHECK(cudaMemcpy(first.data(), dst, first.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(dst, 0, second.size()));
    ops::requantize_q8_0_to_iq4_xs(src, dst, rows, k, nullptr);
    CUDA_CHECK(cudaMemcpy(second.data(), dst, second.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(src));
    CUDA_CHECK(cudaFree(dst));
    int failures = 0;
    const std::string shape = "[" + std::to_string(rows) + ", " + std::to_string(k) + "]";
    if (first != second) {
        std::cerr << "requantize " << shape << ": a second run wrote different bytes\n";
        ++failures;
    }
    std::vector<float> got(want.size());
    test::ggml::decode_blocks(QType::GGML_IQ4_XS, first, got);
    double worst = 0.0, total_err = 0.0, total_ref = 0.0;
    for (std::int32_t r = 0; r < rows; ++r) {
        double err = 0.0, ref = 0.0;
        for (std::int32_t i = 0; i < k; ++i) {
            const double w = want[static_cast<std::size_t>(r) * k + i], g = got[static_cast<std::size_t>(r) * k + i];
            if (!std::isfinite(g)) {
                std::cerr << "requantize " << shape << ": row " << r << " decodes a non-finite value\n";
                return failures + 1;
            }
            err += (g - w) * (g - w);
            ref += w * w;
        }
        worst = std::max(worst, std::sqrt(err / ref));
        total_err += err;
        total_ref += ref;
    }
    // IQ4_XS (4.25 bits a value) on Gaussian rows: ~9% relative RMS error with this search.
    constexpr double kWorstRow = 0.14, kMean = 0.11;
    const double mean = std::sqrt(total_err / total_ref);
    std::cout << "requantize " << shape << ": relative RMS error " << mean << " (worst row " << worst << ")\n";
    if (mean > kMean || worst > kWorstRow) {
        std::cerr << "requantize " << shape << ": error above " << kMean << " (worst row bound " << kWorstRow << ")\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = check_shape(64, 2048, 11U) + check_shape(9, 5120, 12U);
    std::cout << (failures == 0 ? "OK requantize\n" : "FAILED requantize\n");
    return failures == 0 ? 0 : 1;
}
