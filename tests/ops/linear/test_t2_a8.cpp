#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <exception>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::linear;

constexpr Invocation a8(std::int32_t t) {
    return {t, CallForm::Policy, ops::LinearPolicy::AllowA8Int};
}

// The ternary integer-activation routes through one policy: the small-T kernel (1..192 tokens, in
// launches of one, two and four column tiles) and above it the prefill GEMM, which pads T to its
// cheapest tile width inside.
int t2_a8_conformance() {
    int failures = 0;

    // 2..16 also cover the sm_70 tensor-core verify kernel (t2_small_t_hmma.cuh) in one and two
    // 8-column tiles, ragged tails included.
    constexpr std::array kWidths{a8(1),   a8(2),   a8(3),    a8(4),   a8(5),   a8(6),   a8(7),   a8(8),
                                 a8(9),   a8(10),  a8(12),   a8(13),  a8(15),  a8(16),  a8(17),  a8(24),
                                 a8(32),
                                 a8(33),  a8(40),  a8(63),   a8(64),  a8(65),  a8(95),  a8(100),
                                 a8(127), a8(128), a8(129),  a8(192), a8(193), a8(256), a8(300),
                                 a8(385), a8(600), a8(1007), a8(1024)};

    failures += run_shape("T2_A8", ActivationCompute::A8, make_t2_g128_fp16_weight,
                          {1024, 5120, 301U, Comparison::Full, true, kWidths});
    failures += run_shape("T2_A8", ActivationCompute::A8, make_t2_g128_fp16_weight,
                          {4096, 5120, 303U, Comparison::SampledRows, false, kWidths});
    failures += run_shape("T2_A8", ActivationCompute::A8, make_t2_g128_fp16_weight,
                          {7168, 5120, 305U, Comparison::SampledRows, false, kWidths});
    failures += run_shape("T2_A8", ActivationCompute::A8, make_t2_g128_fp16_weight,
                          {34816, 5120, 307U, Comparison::SampledRows, false, kWidths});
    failures += run_shape("T2_A8", ActivationCompute::A8, make_t2_g128_fp16_weight,
                          {5120, 6144, 309U, Comparison::Full, false, kWidths});
    failures += run_shape("T2_A8", ActivationCompute::A8, make_t2_g128_fp16_weight,
                          {5120, 17408, 311U, Comparison::Full, false, kWidths});
    // The wide-head schedule (T2HmmaSchedule<2,4>, rows above 65,536) at the hmma widths, on
    // the registered 131,072-row shape: the full 248,320-row head's patterned payload plus the
    // harness allocations OOMs on a 16 GB card.
    constexpr std::array kHeadWidths{a8(1), a8(2), a8(4), a8(6), a8(8), a8(16)};
    failures += run_shape("T2_A8", ActivationCompute::A8, make_t2_g128_fp16_weight,
                          {131072, 5120, 313U, Comparison::SampledRows, false, kHeadWidths});

    return failures;
}

// Column identity inside the sm_70 tensor-core kernel: a column computed by t2_small_t_hmma
// must carry the same bits whatever wider hmma call shares its launch (the kernel's result
// depends only on K and its k-split). Compared only where both calls route that column's tile
// to the tensor cores: the reference width is the shape's hmma minimum (2 on the long-K shape,
// 3 on the text-layer shape), and only the reference columns are compared at wider widths.
int t2_hmma_column_identity() {
#if !defined(NINFER_SM70)
    return 0;
#else
    int failures = 0;
    const auto run = [&](std::int32_t n, std::int32_t k, std::int32_t reference_t) {
        auto host_weight = make_t2_g128_fp16_weight(n, k, 317U);
        DeviceBuffer device_weight(host_weight.payload.size());
        device_weight.copy_from_host(host_weight.payload.data(), device_weight.bytes);
        const Weight weight = host_weight.device_weight(device_weight.p);

        constexpr std::int32_t t_max = 16;
        std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * t_max);
        std::mt19937 rng(331U);
        std::uniform_real_distribution<float> unit(-0.5F, 0.5F);
        for (auto& bits : activation) { bits = test::f32_to_bf16(unit(rng)); }
        DeviceBuffer device_activation(activation.size() * sizeof(std::uint16_t));
        device_activation.copy_from_host(activation.data(), device_activation.bytes);

        const auto call = [&](std::int32_t t) {
            const std::size_t capacity =
                ops::linear_workspace_capacity_bytes(weight.qtype, n, k,
                                                     ops::LinearPolicy::AllowA8Int, t, t);
            DeviceArena workspace(std::max<std::size_t>(capacity, 256));
            DeviceBuffer out(static_cast<std::size_t>(n) * t * sizeof(std::uint16_t));
            Tensor x(device_activation.p, DType::BF16, {k, t});
            Tensor y(out.p, DType::BF16, {n, t});
            ops::linear(x, weight, y, ops::LinearPolicy::AllowA8Int, workspace, nullptr);
            cuda_synchronize();
            return from_device<std::uint16_t>(out, static_cast<std::size_t>(n) * t);
        };

        const std::vector<std::uint16_t> reference = call(reference_t);
        for (std::int32_t t = reference_t + 1; t <= t_max; ++t) {
            const std::vector<std::uint16_t> wide = call(t);
            for (std::int32_t c = 0; c < reference_t; ++c) {
                const auto same = std::equal(reference.begin() + static_cast<std::size_t>(c) * n,
                                             reference.begin() + static_cast<std::size_t>(c + 1) * n,
                                             wide.begin() + static_cast<std::size_t>(c) * n);
                if (!same) {
                    std::cerr << "T2_A8 hmma column identity [" << n << "," << k << "] T=" << t
                              << ": column " << c << " differs from T=" << reference_t << "\n";
                    ++failures;
                }
            }
        }
    };
    run(5120, 6144, 2);
    run(7168, 5120, 3);
    return failures;
#endif
}

} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = t2_a8_conformance() + t2_hmma_column_identity();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " T2_A8 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "T2_A8 Linear: " << error.what() << '\n';
        return 1;
    }
}
