#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/shapes/nemochonk_shapes.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Bf16Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{14336, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, select_bf16_n5120_k6144},
    ShapeEntry{48, 2560, select_bf16_n48_k2560},
    ShapeEntry{96, 2560, select_bf16_n96_k2560},
    ShapeEntry{1664, 2560, select_bf16_n1664_k2560},
    ShapeEntry{324, 10240, select_bf16_n324_k10240},
    ShapeEntry{320, 10240, select_bf16_n320_k10240},
    ShapeEntry{10240, 320, select_bf16_n10240_k320},
    ShapeEntry{12800, 2560, select_bf16_n12800_k2560},
    ShapeEntry{248320, 2560, select_bf16_n248320_k2560},
    ShapeEntry{13952, 2560, select_bf16_n13952_k2560},
    ShapeEntry{2560, 6144, select_bf16_n2560_k6144},
    ShapeEntry{2560, 2560, select_bf16_n2560_k2560},
    ShapeEntry{1152, 1536, select_bf16_n1152_k1536},
    ShapeEntry{3456, 1152, select_bf16_n3456_k1152},
    ShapeEntry{1152, 1152, select_bf16_n1152_k1152},
    ShapeEntry{4304, 1152, select_bf16_n4304_k1152},
    ShapeEntry{1152, 4304, select_bf16_n1152_k4304},
    ShapeEntry{4608, 4608, select_bf16_n4608_k4608},
    ShapeEntry{2560, 4608, select_bf16_n2560_k4608},
#if !defined(NINFER_SM70)
    // Muse Glimmer 1.5 BF16 vision tower (hidden 1536, MLP 8960, merger/projector 6144/4096/6656). The V100
    // keeps the generic route: these tiles are measured on tensor cores it does not have.
    ShapeEntry{1536, 1536, select_bf16_vision_n1536_k1536},
    ShapeEntry{4608, 1536, select_bf16_vision_n4608_k1536},
    ShapeEntry{8960, 1536, select_bf16_vision_n8960_k1536},
    ShapeEntry{1536, 8960, select_bf16_vision_n1536_k8960},
    ShapeEntry{4096, 6144, select_bf16_vision_n4096_k6144},
    ShapeEntry{4096, 4096, select_bf16_vision_n4096_k4096},
    ShapeEntry{6656, 4096, select_bf16_vision_n6656_k4096},
#endif
    ShapeEntry{256, 5120, select_bf16_n256_k5120},
    // NemoChonk (shapes/nemochonk_ladder.cuh).
    ShapeEntry{18528, 3072, select_bf16_n18528_k3072},
    ShapeEntry{18432, 3072, select_bf16_n18432_k3072},
    ShapeEntry{12288, 3072, select_bf16_n12288_k3072},
    ShapeEntry{9216, 3072, select_bf16_n9216_k3072},
    ShapeEntry{4608, 3072, select_bf16_n4608_k3072},
    ShapeEntry{4096, 3072, select_bf16_n4096_k3072},
    ShapeEntry{3072, 3072, select_bf16_n3072_k3072},
    ShapeEntry{1536, 3072, select_bf16_n1536_k3072},
    ShapeEntry{768, 3072, select_bf16_n768_k3072},
    ShapeEntry{512, 3072, select_bf16_n512_k3072},
    ShapeEntry{256, 3072, select_bf16_n256_k3072},
    ShapeEntry{3072, 1536, select_bf16_n3072_k1536},
    ShapeEntry{3072, 768, select_bf16_n3072_k768},
    ShapeEntry{3072, 4096, select_bf16_n3072_k4096},
    ShapeEntry{3072, 12288, select_bf16_n3072_k12288},
    ShapeEntry{3072, 6144, select_bf16_n3072_k6144},
};

bool glimmer_vision_shape(std::int32_t n, std::int32_t k) {
    return (n == 1536 && (k == 1536 || k == 8960)) || (n == 4608 && k == 1536) ||
           (n == 8960 && k == 1536) || (n == 4096 && (k == 4096 || k == 6144)) ||
           (n == 6656 && k == 4096);
}
} // namespace

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    // No tuned table: the generic route, for any shape it can serve.
    if (n > 0 && k > 0 && k % kBf16GenericK == 0) return select_bf16_generic(n, k, t);
    throw std::invalid_argument("bf16 linear: unsupported shape (no tuned table, and K is not a multiple of 8)");
}

Bf16Launch select_bf16_columnwise(std::int32_t n, std::int32_t k) {
    if (n == 96 && k == 2560) return select_bf16_n96_k2560_columns();
    // The vision tower's tuned A16 tables keep their untuned one-column GEMV form.
    if (glimmer_vision_shape(n, k)) return select_bf16_generic_columns(n, k);
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return nullptr; // a tuned table without a columns form
    }
    // An untuned shape: the generic route's one-column GEMV, every column in one launch.
    if (n > 0 && k > 0 && k % kBf16GenericK == 0) return select_bf16_generic_columns(n, k);
    return nullptr;
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    select_bf16_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
