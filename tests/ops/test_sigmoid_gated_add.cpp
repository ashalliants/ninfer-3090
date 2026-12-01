#include "ninfer/ops/sigmoid_gated_add.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// One BF16 output rounding plus FP32 accumulation of the K-term gate dot product.
constexpr PointwiseCriterion criterion() { return {/*absolute*/ 1e-6, /*relative*/ 4.0e-3}; }

std::vector<std::uint16_t> encode(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

int run_case(const char* label, std::int32_t k, std::int32_t n, std::int32_t columns, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(k) * columns), gate(static_cast<std::size_t>(k));
    std::vector<float> delta(static_cast<std::size_t>(n) * columns), residual(delta.size());
    fill_uniform(x, seed, -2.0f, 2.0f);
    fill_uniform(gate, seed + 1, -0.05f, 0.05f);
    fill_uniform(delta, seed + 2, -1.0f, 1.0f);
    fill_uniform(residual, seed + 3, -8.0f, 8.0f);
    round_to_bf16(x);
    round_to_bf16(gate);
    round_to_bf16(delta);
    round_to_bf16(residual);

    std::vector<double> expected(residual.size());
    for (std::int32_t t = 0; t < columns; ++t) {
        double g = 0;
        for (std::int32_t i = 0; i < k; ++i) {
            g += static_cast<double>(gate[i]) * x[static_cast<std::size_t>(t) * k + i];
        }
        const double s = 1.0 / (1.0 + std::exp(-g));
        for (std::int32_t i = 0; i < n; ++i) {
            const std::size_t at = static_cast<std::size_t>(t) * n + i;
            expected[at]         = residual[at] + s * delta[at];
        }
    }

    const auto x_bits = encode(x), gate_bits = encode(gate), delta_bits = encode(delta);
    const auto residual_bits = encode(residual);
    GuardedDeviceBuffer dx(x_bits.size() * 2), dgate(gate_bits.size() * 2), ddelta(delta_bits.size() * 2),
        dresidual(residual_bits.size() * 2);
    dx.copy_from_host(x_bits.data(), dx.bytes());
    dgate.copy_from_host(gate_bits.data(), dgate.bytes());
    ddelta.copy_from_host(delta_bits.data(), ddelta.bytes());
    dresidual.copy_from_host(residual_bits.data(), dresidual.bytes());
    Tensor tx(dx.data(), DType::BF16, {k, columns});
    Tensor tgate(dgate.data(), DType::BF16, {k});
    Tensor tdelta(ddelta.data(), DType::BF16, {n, columns});
    Tensor tresidual(dresidual.data(), DType::BF16, {n, columns});
    ops::sigmoid_gated_add(tx, tgate, tdelta, tresidual, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(dresidual.data(), expected.size()), expected,
                                    criterion());
    failures += verify_exact("sigmoid_gated_add x unchanged", from_device<std::uint16_t>(dx.data(), x_bits.size()),
                             x_bits);
    failures += verify_exact("sigmoid_gated_add delta unchanged",
                             from_device<std::uint16_t>(ddelta.data(), delta_bits.size()), delta_bits);
    failures += dx.verify_guards("x") + dgate.verify_guards("gate") + ddelta.verify_guards("delta") +
                dresidual.verify_guards("residual");
    return failures;
}

int run_refusals() {
    int failures = 0;
    GuardedDeviceBuffer a(2048 * 4 * 2), b(2048 * 2), c(2048 * 4 * 2);
    Tensor x(a.data(), DType::BF16, {2048, 4});
    Tensor gate(b.data(), DType::BF16, {2048});
    Tensor delta(c.data(), DType::BF16, {2048, 4});
    const auto expect_throw = [&](const char* what, auto&& call) {
        try {
            call();
            std::cerr << "FAIL: sigmoid_gated_add accepted " << what << "\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    };
    expect_throw("a residual overlapping delta", [&] { ops::sigmoid_gated_add(x, gate, delta, delta, nullptr); });
    Tensor short_gate(b.data(), DType::BF16, {1024});
    Tensor residual(a.data(), DType::BF16, {2048, 4});
    expect_throw("a gate of the wrong width", [&] { ops::sigmoid_gated_add(x, short_gate, delta, residual, nullptr); });
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // The 35B-A3B shared expert's gate: K = hidden 2048, N = hidden 2048.
    failures += run_case("sigmoid_gated_add [2048 -> 2048, 1]", 2048, 2048, 1, 11u);
    failures += run_case("sigmoid_gated_add [2048 -> 2048, 4]", 2048, 2048, 4, 12u);
    failures += run_case("sigmoid_gated_add [2048 -> 2048, 333]", 2048, 2048, 333, 13u);
    failures += run_case("sigmoid_gated_add [72 -> 40, 7]", 72, 40, 7, 14u);
    failures += run_refusals();
    std::cout << (failures ? "FAIL" : "OK") << " sigmoid_gated_add\n";
    return failures ? 1 : 0;
}
