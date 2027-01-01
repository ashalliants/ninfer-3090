#include "ops/linear_add/q5/q5_linear_add_kernels.h"

#include "core/device.h"
#include "ops/linear/q5/q5_small_t_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kRows = 5120;

// residual_out[col, row] += W x, in the bf16 residual stream: the same fp32 add and single
// rounding as the GEMV and split2 residual epilogues.
struct Q5SmallTResidualEpilogue {
    __nv_bfloat16* out;
    int columns;

    __device__ __forceinline__ void add(int row, int col, float value) const {
        __nv_bfloat16& slot = out[static_cast<std::int64_t>(col) * kRows + row];
        slot                = __float2bfloat16_rn(__bfloat162float(slot) + value);
    }

    __device__ __forceinline__ void store(int row, int col0, float4 v) const {
        if (col0 < columns) {
            add(row, col0, v.x);
            add(row + 8, col0, v.z);
        }
        if (col0 + 1 < columns) {
            add(row, col0 + 1, v.y);
            add(row + 8, col0 + 1, v.w);
        }
    }
};

template <int K, int XCols, int Stages, int KWarps = 8, int SideSlabs = 1>
void launch(const Tensor& x, const Weight& w, Tensor& residual_out, cudaStream_t stream) {
    const Q5SmallTResidualEpilogue epilogue{static_cast<__nv_bfloat16*>(residual_out.data),
                                            x.ne[1]};
    q5_small_t_mma_launch<kRows, K, XCols, Stages, Q5SmallTResidualEpilogue, KWarps, 1, SideSlabs>(
        stream, static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.qhigh),
        static_cast<const std::uint8_t*>(w.scales), epilogue, x.ne[1]);
}

// A 5120-row matrix is 320 sixteen-row tiles, under four per SM. Up to four columns stage a
// four-column activation tile, which leaves room for a two-deep cp.async ring at four CTAs per SM.
// Splitting K over three CTAs per row tile (960 CTAs,
// two full waves, last-arriver reduction) was measured and bought 0-2.5%, not worth a workspace
// and a counter protocol.
//
// From 16 columns the activation slab, not the weights, dominates what a CTA pulls through L2, so
// two tiles share one (KWarps 4). One kernel, cold L2, median of 21, us:
//
//   K      T   kwarps 8   kwarps 4          kwarps 2
//   6144   16    44.0     44.0 / 37.9 (s2)   65.5 / 53.2 (s2)
//   6144   32    92.2     57.3               78.8 / 62.5 (s2)
//   17408  16   106.5    115.7 / 106.5 (s2) 181.2 / 153.6 (s2)
//   17408  32   222.2    146.4              215.0 / 166.9 (s2)
//
// (A two-deep ring at 32 columns and four K warps needs 50.7 KB, past the static limit.)
//
// With four K warps, one fetch of the high bits and scales then covers `side` slabs. Same bench,
// 2026-12-31, both of two sittings within 1 us:
//
//   K      T   side 1   side 2   side 4   kwarps 8, one stage
//   6144    8    31.7     30.7     30.2     34.8
//   6144   16    33.8     33.8     34.8     41.0
//   6144   32    54.8      --      54.3      --
//   17408   4    98.3     82.9     76.8     78.8 (73.7 with four columns, two stages)
//   17408   8    98.8     82.9     77.3     92.2
//   17408  16   101.4     90.1     86.0    109.6
//   17408  32   141.8      --     137.2      --
//
// So 5..8 columns moved from eight K warps to this layout too.
template <int K>
void launch_columns(const Tensor& x, const Weight& w, Tensor& residual_out, cudaStream_t stream) {
    const int columns = x.ne[1];
    if (columns <= 4) {
        launch<K, 4, 2>(x, w, residual_out, stream);
    } else if (columns <= 8) {
        launch<K, 8, 2, 4, 4>(x, w, residual_out, stream);
    } else if (columns <= 16) {
        launch<K, 16, 2, 4, K == 17408 ? 4 : 1>(x, w, residual_out, stream);
    } else {
        launch<K, 32, 1, 4, 4>(x, w, residual_out, stream);
    }
}

} // namespace

void q5_linear_add_small_t_mma_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                      cudaStream_t stream) {
    if (x.ne[1] < 1 || x.ne[1] > 32) {
        throw std::invalid_argument("q5 linear_add small-T MMA: T must be in [1,32]");
    }
    if (residual_out.ne[0] != kRows || w.n != kRows) {
        throw std::invalid_argument("q5 linear_add small-T MMA: rows must be 5120");
    }
#if defined(NINFER_SM70)
    // Speculative verification widths: mma.sync is emulated, and compute-bound, on sm_70.
    if (try_q5_linear_add_stream(x, w, residual_out, stream)) return;
#endif
    if (w.k == 6144 && w.padded_shape[1] == 6144) {
        launch_columns<6144>(x, w, residual_out, stream);
    } else if (w.k == 17408 && w.padded_shape[1] == 17408) {
        launch_columns<17408>(x, w, residual_out, stream);
    } else {
        throw std::invalid_argument("q5 linear_add small-T MMA: unsupported exact K");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
