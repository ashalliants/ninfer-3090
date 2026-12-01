// ninfer::ops - sigmoid_gated_add wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
// See docs/maintainer/op-development.md §2.
#include "ninfer/ops/sigmoid_gated_add.h"

#include "ops/launcher/sigmoid_gated_add.h" // detail::sigmoid_gated_add_launch

#include <cstddef>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto* a0 = static_cast<const std::byte*>(a.data);
    const auto* b0 = static_cast<const std::byte*>(b.data);
    return a0 < b0 + b.bytes() && b0 < a0 + a.bytes();
}

} // namespace

void sigmoid_gated_add(const Tensor& x, const Tensor& gate, const Tensor& delta, Tensor& residual,
                       cudaStream_t stream) {
    if (x.dtype != DType::BF16 || gate.dtype != DType::BF16 || delta.dtype != DType::BF16 ||
        residual.dtype != DType::BF16) {
        throw std::invalid_argument("sigmoid_gated_add: x, gate, delta and residual must be BF16");
    }
    if (x.ne[2] != 1 || x.ne[3] != 1 || delta.ne[2] != 1 || delta.ne[3] != 1 || gate.numel() != gate.ne[0]) {
        throw std::invalid_argument("sigmoid_gated_add: x and delta must be 2-D and gate 1-D");
    }
    if (x.ne[0] <= 0 || delta.ne[0] <= 0 || gate.ne[0] != x.ne[0]) {
        throw std::invalid_argument("sigmoid_gated_add: gate must have one value per row of x");
    }
    if (x.ne[1] < 0 || delta.ne[1] != x.ne[1]) {
        throw std::invalid_argument("sigmoid_gated_add: x and delta must have the same columns");
    }
    for (int d = 0; d < 4; ++d) {
        if (delta.ne[d] != residual.ne[d]) {
            throw std::invalid_argument("sigmoid_gated_add: delta and residual shapes must match");
        }
    }
    if (x.ne[1] == 0) { return; }
    if (!x.is_contiguous() || !gate.is_contiguous() || !delta.is_contiguous() || !residual.is_contiguous()) {
        throw std::invalid_argument("sigmoid_gated_add: tensors must be contiguous");
    }
    if (x.data == nullptr || gate.data == nullptr || delta.data == nullptr || residual.data == nullptr) {
        throw std::invalid_argument("sigmoid_gated_add: data must be non-null");
    }
    if (overlaps(residual, x) || overlaps(residual, gate) || overlaps(residual, delta)) {
        throw std::invalid_argument("sigmoid_gated_add: residual must not overlap its inputs");
    }
    detail::sigmoid_gated_add_launch(x, gate, delta, residual, stream);
}

} // namespace ninfer::ops
