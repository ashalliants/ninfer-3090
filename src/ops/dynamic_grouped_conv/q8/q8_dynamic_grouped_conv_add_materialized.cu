#include "ops/linear/q8/q8_geometry.h"
#include "core/weight.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_kernels.h"
#include "core/device.h"
#include "ops/linear/q8/q8_schedule.cuh"
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/common/stream_draft_dp4a.cuh"
#include <cuda_bf16.h>
#include <array>
#include <algorithm>
#include <utility>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
// Rows is the hidden size: 5120 (Qwen3.8-27B's drafter, G = 320) or 6656 (Muse Glimmer 1.5
// 30B's, G = 416). Each group is 16 channels wide.
template <int Rows>
__device__ __forceinline__ void finish_value(int row, int col, int width, float current,
                                             float previous, const __nv_bfloat16* base,
                                             const __nv_bfloat16* delta, __nv_bfloat16* residual) {
    constexpr int kRows = Rows, kGroups = Rows / 16;
    const int index = col * kRows + row, di = col * 2 * kGroups + row / 16;
    float value = fmaf(__bfloat162float(base[2 * kRows + row]) + __bfloat162float(delta[di]),
                       current, __bfloat162float(residual[index]));
    if (col % width != 0)
        value =
            fmaf(__bfloat162float(base[3 * kRows + row]) + __bfloat162float(delta[di + kGroups]),
                 previous, value);
    residual[index] = __float2bfloat16_rn(value);
}

using Launch = Q8Launch;

template <int kRows, int InputRows, int TileColumns>
void tiled_projection(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    constexpr int Warps =
#if defined(NINFER_SM8X_COMPAT)
        // 8 warps at TileColumns=40 with InputRows=4096 needs 49664 B of static shared memory,
        // over sm_86's 49152 B cap. Four warps is what the other q8 k-split schedules already
        // fall back to on this architecture (see Q8SlicedKSm8xFourWarp in ops/linear/q8/q8_instances.cuh).
        InputRows == 4096 ? (TileColumns <= 24 ? 8 : 4) : (TileColumns <= 32 ? 8 : 4);
#else
        InputRows == 4096 ? (TileColumns <= 40 ? 8 : 4) : (TileColumns <= 32 ? 8 : 4);
#endif
    constexpr Cache Activation =
        InputRows == 4096 && ((TileColumns > 24 && TileColumns <= 40) || TileColumns > 48)
            ? Cache::cg
            : Cache::ca;
    using Geometry    = Q8LinearGeometry<kRows, InputRows>;
    using Schedule    = Q8A16SlicedKMmaSchedule<TileColumns, Warps, 1, Warps == 8 ? 2 : 3,
                                                Q8ScaleAccess::Shared, Activation>;
    const int columns = x.ne[1];
    LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), kRows};
    if (try_launch_q8_draft_dp4a(q8_linear_operands(x, weight), output, LinearIdentityEpilogue{},
                                 stream)) {
        return;
    }
    const dim3 grid(kRows / 16, (columns + TileColumns - 1) / TileColumns);
    launch_q8_a16_sliced_k_mma<
        typename Schedule::template with_problem<Geometry::kInputRows, TileColumns, false>,
        Q8SlicedKIdentityRows>(q8_linear_operands(x, weight), output, LinearIdentityEpilogue{},
                               stream);
    CUDA_CHECK(cudaGetLastError());
}

// Live columns stay dynamic; only the eight-column MMA accumulator layout is specialized.
template <int R, int C, std::size_t... I>
constexpr auto make_launchers(std::index_sequence<I...>) {
    return std::array<Launch, sizeof...(I)>{
        &tiled_projection<R, C, 8 * (1 + static_cast<int>(I))>...};
}

// Qwen3.8-27B: output projection [5120,4096], down [5120,17408].
constexpr auto attention = make_launchers<5120, 4096>(std::make_index_sequence<11>{});
constexpr auto mlp       = make_launchers<5120, 17408>(std::make_index_sequence<11>{});
// Muse Glimmer 1.5 30B: output projection [6656,4096], down [6656,19968]. 19968 = 2^9 * 39, so the
// 8- and 4-warp sliced-K blocks (K 512 and 256) divide it as they do 17408.
constexpr auto attention6656 = make_launchers<6656, 4096>(std::make_index_sequence<11>{});
constexpr auto mlp6656       = make_launchers<6656, 19968>(std::make_index_sequence<11>{});

template <int kRows>
__global__ void finish_kernel(const __nv_bfloat16* projected, const __nv_bfloat16* base,
                              const __nv_bfloat16* delta, __nv_bfloat16* residual, int width) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x, col = blockIdx.y;
    if (row >= kRows) return;
    const int index = col * kRows + row;
    finish_value<kRows>(row, col, width, __bfloat162float(projected[index]),
                        col % width ? __bfloat162float(projected[index - kRows]) : 0.0f, base,
                        delta, residual);
}

void materialized(Q8DynamicConvAddSchedule schedule, const Tensor& x, const Weight& weight,
                  const Tensor& base, const Tensor& delta, Tensor& residual, Tensor& projected,
                  cudaStream_t stream) {
    const int tokens  = x.ne[1] * x.ne[2];
    const Tensor flat = x.view({x.ne[0], tokens});
    const int rows    = projected.ne[0];
    Tensor result     = projected.view({rows, tokens});
    switch (schedule) {
    case Q8DynamicConvAddSchedule::TiledMma: {
        const auto& launchers = rows == 6656 ? (x.ne[0] == 4096 ? attention6656 : mlp6656)
                                             : (x.ne[0] == 4096 ? attention : mlp);
        launchers[(tokens - 1) / 8](flat, weight, result, stream);
        break;
    }
    case Q8DynamicConvAddSchedule::MmaK128:
        launch_q8_a16_mma_r64x32_t64_k128_a1(flat, weight, result, stream);
        break;
    }
    dynamic_grouped_conv_finish_launch(projected, base, delta, residual, x.ne[1], stream);
}
} // namespace

void dynamic_grouped_conv_finish_launch(const Tensor& projected, const Tensor& base,
                                        const Tensor& delta, Tensor& residual, std::int32_t width,
                                        cudaStream_t stream) {
    const int tokens = projected.ne[1] * projected.ne[2] * projected.ne[3];
    const int rows   = projected.ne[0];
    const dim3 grid((rows + 255) / 256, tokens);
    const auto kernel = rows == 6656 ? finish_kernel<6656> : finish_kernel<5120>;
    kernel<<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(projected.data),
                                     static_cast<const __nv_bfloat16*>(base.data),
                                     static_cast<const __nv_bfloat16*>(delta.data),
                                     static_cast<__nv_bfloat16*>(residual.data), width);
    CUDA_CHECK(cudaGetLastError());
}

void q8_dynamic_grouped_conv_add_materialized_launch(Q8DynamicConvAddSchedule schedule,
                                                     const Tensor& x, const Weight& weight,
                                                     const Tensor& base, const Tensor& delta,
                                                     Tensor& residual, Tensor& projected,
                                                     cudaStream_t stream) {
    materialized(schedule, x, weight, base, delta, residual, projected, stream);
}
} // namespace ninfer::ops::detail
