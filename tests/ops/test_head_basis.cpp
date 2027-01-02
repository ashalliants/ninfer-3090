// apply_head_basis against its FP64 definition: every block width, one to three tensors in a launch.
#include "ninfer/ops/head_basis.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kD = 256;
constexpr ReductionCriterion kCriterion{/*relative_l2*/ 4.0e-3, /*gross_absolute*/ 1.0e-2,
                                        /*gross_relative_to_max_reference*/ 1.0 / 128.0};

struct Case {
    int heads;
    std::vector<float> matrices, offsets, x;
    GuardedDeviceBuffer device_matrices, device_offsets, device_x;

    Case(int groups, int heads_, int tokens, std::uint32_t seed)
        : heads(heads_), matrices(static_cast<std::size_t>(groups) * kD * kD), offsets(groups * kD),
          x(static_cast<std::size_t>(heads_) * tokens * kD), device_matrices(matrices.size() * 2),
          device_offsets(offsets.size() * 4), device_x(x.size() * 2) {
        fill_uniform(matrices, seed, -1.0f, 1.0f);
        fill_uniform(offsets, seed + 1, -4.0f, 4.0f);
        fill_uniform(x, seed + 2, -3.0f, 3.0f);
        round_to_bf16(matrices);
        round_to_bf16(x);
        std::vector<std::uint16_t> image(matrices.size()), bits(x.size());
        for (int g = 0; g < groups; ++g) {
            for (int r = 0; r < kD; ++r) {
                for (int c = 0; c < kD; ++c) {
                    image[g * kD * kD + ops::head_basis_fragment_index(r, c)] =
                        f32_to_bf16(matrices[(g * kD + r) * kD + c]);
                }
            }
        }
        for (std::size_t i = 0; i < x.size(); ++i) { bits[i] = f32_to_bf16(x[i]); }
        device_matrices.copy_from_host(image.data(), device_matrices.bytes());
        device_offsets.copy_from_host(offsets.data(), device_offsets.bytes());
        device_x.copy_from_host(bits.data(), device_x.bytes());
    }
    [[nodiscard]] ops::HeadBasisJob job(int tokens) const {
        return {device_matrices.data(), static_cast<const float*>(device_offsets.data()),
                const_cast<void*>(static_cast<const void*>(device_x.data())), heads, tokens};
    }
    [[nodiscard]] std::vector<double> oracle(int groups) const {
        std::vector<double> out(x.size());
        for (std::size_t v = 0; v < x.size() / kD; ++v) {
            const std::size_t g = v % heads / (heads / groups);
            for (int r = 0; r < kD; ++r) {
                double sum = offsets[g * kD + r];
                for (int c = 0; c < kD; ++c) { sum += double(matrices[(g * kD + r) * kD + c]) * x[v * kD + c]; }
                out[v * kD + r] = sum;
            }
        }
        return out;
    }
};

int run_case(int groups, std::vector<int> heads, int tokens, std::uint32_t seed) {
    std::vector<Case> cases;
    std::vector<ops::HeadBasisJob> jobs;
    cases.reserve(heads.size());
    for (const int h : heads) {
        cases.emplace_back(groups, h, tokens, seed += 10);
        jobs.push_back(cases.back().job(tokens));
    }
    ops::apply_head_basis(jobs.data(), static_cast<int>(jobs.size()), groups, nullptr);
    cuda_synchronize();
    int failures = 0;
    for (const Case& c : cases) {
        const std::string label = "head_basis groups " + std::to_string(groups) + " heads " +
                                  std::to_string(c.heads) + " tokens " + std::to_string(tokens);
        failures += verify_reduction(label, from_device_bf16(c.device_x.data(), c.x.size()), c.oracle(groups),
                                     kCriterion);
        failures += c.device_x.verify_guards("x");
    }
    return failures;
}

int refusals() {
    const auto refused = [](const ops::HeadBasisJob* jobs, int count, int groups) {
        try {
            ops::apply_head_basis(jobs, count, groups, nullptr);
        } catch (const std::invalid_argument&) { return 0; }
        std::cerr << "FAIL: an unsupported job list was accepted\n";
        return 1;
    };
    const ops::HeadBasisJob uneven{nullptr, nullptr, nullptr, 6, 1};
    return refused(&uneven, 1, 4) + refused(&uneven, 0, 2) + refused(&uneven, 4, 2);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = refusals();
    // One token and small verify windows (8 columns a block), both sides of each block-width change, and a
    // prefill chunk's tail: 24 query heads over 4 KV heads put 6 vectors a token in a group.
    for (const int tokens : {1, 2, 8, 9, 21, 22, 129}) { failures += run_case(4, {4, 4, 24}, tokens, 100 + tokens); }
    failures += run_case(4, {24}, 3, 7);
    failures += run_case(2, {2, 2}, 5, 9);
    // No tokens: nothing to launch.
    const ops::HeadBasisJob empty{nullptr, nullptr, nullptr, 4, 0};
    ops::apply_head_basis(&empty, 1, 4, nullptr);
    return failures == 0 ? 0 : 1;
}
