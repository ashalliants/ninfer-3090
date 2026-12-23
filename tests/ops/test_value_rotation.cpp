// rotate_values and unrotate_output against their FP64 definition, and as a round trip.
#include "ninfer/ops/value_rotation.h"
#include "ops/op_tester.h"

#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kD = 256;
constexpr ReductionCriterion kCriterion{/*relative_l2*/ 3.0e-3, /*gross_absolute*/ 1.0e-3,
                                        /*gross_relative_to_max_reference*/ 1.0 / 128.0};

std::vector<std::uint16_t> encode(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

std::vector<double> oracle(const std::vector<float>& bias, const std::vector<float>& x,
                           bool bias_first) {
    std::vector<double> out(x.size());
    for (std::size_t row = 0; row < x.size() / kD; ++row) {
        const float* b = bias.data() + (row * kD) % bias.size();
        for (int i = 0; i < kD; ++i) {
            double sum = 0.0;
            for (int j = 0; j < kD; ++j) {
                const double value = double(x[row * kD + j]) + (bias_first ? double(b[j]) : 0.0);
                sum += std::popcount(static_cast<unsigned>(i & j)) % 2 ? -value : value;
            }
            out[row * kD + i] = sum / 16.0 + (bias_first ? 0.0 : double(b[i]));
        }
    }
    return out;
}

int run_case(int heads, int columns, std::uint32_t seed) {
    const std::string label = "[256," + std::to_string(heads) + "," + std::to_string(columns) + "]";
    std::vector<float> bias(kD * heads), x(static_cast<std::size_t>(kD) * heads * columns);
    fill_uniform(bias, seed, -2.0f, 2.0f);
    fill_uniform(x, seed + 1, -8.0f, 8.0f);
    round_to_bf16(bias);
    round_to_bf16(x);
    const auto bias_bits = encode(bias), x_bits = encode(x);
    GuardedDeviceBuffer device_bias(bias_bits.size() * 2), device_x(x_bits.size() * 2);
    device_bias.copy_from_host(bias_bits.data(), device_bias.bytes());
    Tensor bias_tensor(device_bias.data(), DType::BF16, {kD * heads});
    Tensor x_tensor(device_x.data(), DType::BF16, {kD, heads, columns});
    int failures = 0;
    for (const bool forward : {true, false}) {
        device_x.copy_from_host(x_bits.data(), device_x.bytes());
        (forward ? ops::rotate_values : ops::unrotate_output)(bias_tensor, x_tensor, nullptr);
        cuda_synchronize();
        failures += verify_reduction((forward ? "rotate_values " : "unrotate_output ") + label,
                                     from_device_bf16(device_x.data(), x.size()),
                                     oracle(bias, x, forward), kCriterion);
    }
    failures += verify_exact("bias unchanged",
                             from_device<std::uint16_t>(device_bias.data(), bias_bits.size()),
                             bias_bits);
    failures += device_bias.verify_guards("bias") + device_x.verify_guards("x");
    return failures;
}

int refusals() {
    GuardedDeviceBuffer buffer(4 * kD * 2);
    const auto refused = [&](Tensor bias, Tensor x) {
        try {
            ops::rotate_values(bias, x, nullptr);
        } catch (const std::invalid_argument&) { return 0; }
        std::cerr << "FAIL: an unsupported shape was accepted\n";
        return 1;
    };
    auto* data = static_cast<std::uint16_t*>(buffer.data());
    return refused(Tensor(data, DType::BF16, {kD}), Tensor(data + kD, DType::BF16, {kD, 2, 1})) +
           refused(Tensor(data, DType::BF16, {128}), Tensor(data + kD, DType::BF16, {128, 1, 1}));
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    // The 27B's values and outputs, the 35B's, and widths either side of a block of eight rows.
    const int failures = run_case(4, 1, 11) + run_case(24, 1, 21) + run_case(2, 3, 31) +
                         run_case(16, 5, 41) + run_case(4, 513, 51) + refusals();
    std::cout << (failures ? "FAIL" : "OK") << " value_rotation\n";
    return failures ? 1 : 0;
}
