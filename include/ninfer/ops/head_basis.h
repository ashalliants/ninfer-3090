#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// x[:, h, t] = A[g] x[:, h, t] + c[g] for BF16 x [256, heads, T], g = h / (heads / groups).
// matrices: BF16 [groups][256 x 256] in the kernel's fragment order (head_basis_fragment_index);
// offsets: FP32 [groups][256]. Products are BF16 tensor-core with FP32 accumulation, rounded to BF16 once.
struct HeadBasisJob {
    const void* matrices;
    const float* offsets;
    void* x; // BF16 [256, heads, tokens], contiguous
    int heads;
    int tokens;
};
// Up to three tensors in one launch.
void apply_head_basis(const HeadBasisJob* jobs, int count, int groups, cudaStream_t stream);

// Where A[row][column] lives in the swizzled matrix.
[[nodiscard]] constexpr int head_basis_fragment_index(int row, int column) noexcept {
    const int tile = row / 16, step = column / 16, r = row % 16, k = column % 16;
    const int lane = (r % 8) * 4 + (k % 8) / 2;
    const int word = r / 8 + 2 * (k / 8);
    return ((tile * 16 + step) * 32 + lane) * 8 + word * 2 + (k & 1);
}

} // namespace ninfer::ops
