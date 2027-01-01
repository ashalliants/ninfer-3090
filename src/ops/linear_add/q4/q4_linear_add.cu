#include "ops/linear_add/q4/q4_linear_add_dispatch.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "ops/linear/common/stream_gemv.cuh"
#include "ops/linear/q4/q4_gemv_launch.cuh"
#include "ops/linear/q4/q4_ksplit_mma.cuh"
#include "ops/linear/q4/q4_mma_launch.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

struct ResidualEpilogue {
    __device__ __forceinline__ void operator()(__nv_bfloat16* destination, float value) const {
        *destination = __float2bfloat16_rn(__bfloat162float(*destination) + value);
    }
};

// The two registered weights share the 5120-row residual: the attention and GDN output projections
// (K=6144) and the MLP down projection (K=17408).
constexpr std::int32_t kRows      = 5120;
constexpr std::int32_t kMixerCols = 6144;
constexpr std::int32_t kDownCols  = 17408;

// K=6144 gives each of the eight warps 12 static groups; K=17408 would give 34, beyond the
// 16-group warp tile, so it uses the dynamic group loop (StaticGroupsPerRow 0).
template <std::int32_t Cols>
using GemvR1W8 =
    Q4A16GemvSchedule<1, 8, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedByte2,
                      Q4GemvDecodeMode::ScalarInteger, Q4GemvCodeTransfer::SyncVector16,
                      Q4GemvScaleAccess::Scalar16Shuffle, Cache::ca,
                      (Cols / 64 / 8 <= 16 ? Cols / 64 : 0), 1>;
using MmaR32C32  = Q4A16MmaSchedule<32, 32, 64, 16, 16, 3, 2, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR32C64  = Q4A16MmaSchedule<32, 64, 64, 16, 32, 3, 2, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR64C128 = Q4A16MmaSchedule<64, 128, 64, 64, 32, 2, 1, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
// The 64-row tiles the plain `linear` sweep found for this same geometry. Named rather than
// anonymous so bench/ops/dense_linear_add_schedule_bench.cu can time them against the routed
// choice without reimplementing the residual epilogue.
using MmaR64C48  = Q4A16MmaSchedule<64, 48, 64, 16, 16, 2, 2, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR64C64  = Q4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR64C80  = Q4A16MmaSchedule<64, 80, 64, 16, 40, 2, 1, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR64C96  = Q4A16MmaSchedule<64, 96, 64, 32, 16, 2, 1, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;
using MmaR64C112 = Q4A16MmaSchedule<64, 112, 64, 32, 16, 2, 1, Q4MmaFragmentPipeline::Serial,
                                    Cache::cg, Cache::cg, Q4ScaleLoad::Pair32>;

LinearBf16StridedOutput residual_output(Tensor& residual) {
    return {static_cast<__nv_bfloat16*>(residual.data),
            static_cast<std::int64_t>(residual.nb[1] / sizeof(__nv_bfloat16)), 0};
}

LinearResidualAddEpilogue residual_epilogue(Tensor& residual) {
    return {{static_cast<const __nv_bfloat16*>(residual.data),
             static_cast<std::int64_t>(residual.nb[1] / sizeof(__nv_bfloat16)), 0}};
}

struct KSplitResidualEpilogue {
    __nv_bfloat16* residual;
    std::int32_t tokens;

    template <int Capacity>
    __device__ __forceinline__ void store(int row, int col, float4 value) const {
        if (col < tokens) {
            ResidualEpilogue{}(residual + static_cast<std::int64_t>(col) * 5120 + row, value.x);
            ResidualEpilogue{}(residual + static_cast<std::int64_t>(col) * 5120 + row + 8, value.z);
        }
        if (col + 1 < tokens) {
            ResidualEpilogue{}(residual + static_cast<std::int64_t>(col + 1) * 5120 + row, value.y);
            ResidualEpilogue{}(residual + static_cast<std::int64_t>(col + 1) * 5120 + row + 8,
                               value.w);
        }
    }
};

// The K-split routes stay on this fork's K-split kernel: upstream's sliced-K equivalent took 2.1x
// as long at T=1 on the RTX 3090 (nsys, tg128: 665 ms against 317 ms over the run).
template <std::int32_t Cols, int Capacity>
void launch_sliced_cols(const Tensor& x, const Weight& w, Tensor& residual, cudaStream_t stream) {
    using Geometry = Q4LinearGeometry<kRows, Cols>;
    auto* output   = static_cast<__nv_bfloat16*>(residual.data);
    q4_ksplit_mma_kernel<Geometry, (Capacity + 7) / 8 * 8, Capacity, KSplitResidualEpilogue,
                         Q4KSplitIdentityRows, true>
        <<<kRows / Q4KSplitMmaSchedule::kRowsPerCta, Q4KSplitMmaSchedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), output,
            KSplitResidualEpilogue{output, x.ne[1]}, {}, x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

template <int Capacity>
void launch_sliced(const Tensor& x, const Weight& w, Tensor& residual, cudaStream_t stream) {
    if (w.k == kDownCols) {
        launch_sliced_cols<kDownCols, Capacity>(x, w, residual, stream);
    } else {
        launch_sliced_cols<kMixerCols, Capacity>(x, w, residual, stream);
    }
}

// 9..32 columns: the K-split kernel with two row tiles sharing each staged activation slab, four K
// warps and a two-stage ring (ops/common/small_t_layout.cuh). At 16 columns the scales are fetched
// for four groups at once: 72.7 against 74.8 us at K=17408 and 27.6 against 29.7 at K=6144 (cold,
// medians of 11, the same in two runs). At 32 columns that is no faster (128.0-131.1 against
// 128.0-129.0).
template <int TileCols>
void launch_slab(const Tensor& x, const Weight& w, Tensor& residual, cudaStream_t stream) {
    constexpr int kKWarps       = 4;
    constexpr int kStages       = 2;
    constexpr int kTilesPerWarp = 1;
    constexpr int kMinBlocks    = 2;
    constexpr int kSideGroups   = TileCols <= 16 ? 4 : 1;
    const int tokens            = x.ne[1];
    if (tokens < 1 || tokens > TileCols) {
        throw std::invalid_argument("q4 linear_add slab: unsupported token count");
    }
    auto* output        = static_cast<__nv_bfloat16*>(residual.data);
    const auto dispatch = [&]<std::int32_t Cols>() {
        q4_ksplit_mma_launch<Q4LinearGeometry<kRows, Cols>, TileCols, TileCols,
                             KSplitResidualEpilogue, Q4KSplitIdentityRows, true, kKWarps, kStages,
                             kTilesPerWarp, kMinBlocks, kSideGroups>(
            kRows / SmallTLayout<kKWarps>::kRowsPerCta, stream,
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales), output,
            KSplitResidualEpilogue{output, tokens}, {}, tokens);
    };
    if (w.k == kDownCols) {
        dispatch.template operator()<kDownCols>();
    } else {
        dispatch.template operator()<kMixerCols>();
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule>
void launch_gemv(const Tensor& x, const Weight& w, Tensor& residual, cudaStream_t stream) {
    launch_q4_a16_gemv<Schedule>(q4_linear_operands(x, w), residual_output(residual),
                                 residual_epilogue(residual), stream);
}

template <class Schedule>
void launch_mma(const Tensor& x, const Weight& w, Tensor& residual, cudaStream_t stream) {
    launch_q4_a16_mma<Schedule>(q4_linear_operands(x, w), residual_output(residual),
                                residual_epilogue(residual), stream);
}

} // namespace

void q4_linear_add_slab_c16_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_slab<16>(x, w, r, s);
}

void q4_linear_add_slab_c24_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_slab<24>(x, w, r, s);
}

void q4_linear_add_slab_c32_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_slab<32>(x, w, r, s);
}

void q4_linear_add_gemv_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    if (w.k == kDownCols) {
        launch_gemv<GemvR1W8<kDownCols>>(x, w, r, s);
    } else {
        launch_gemv<GemvR1W8<kMixerCols>>(x, w, r, s);
    }
}
void q4_linear_add_ksplit4_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_sliced<4>(x, w, r, s);
}
void q4_linear_add_ksplit8_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_sliced<8>(x, w, r, s);
}
void q4_linear_add_mma_r32_c32_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_mma<MmaR32C32>(x, w, r, s);
}
void q4_linear_add_mma_r32_c64_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_mma<MmaR32C64>(x, w, r, s);
}
void q4_linear_add_mma_r64_c48_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_mma<MmaR64C48>(x, w, r, s);
}
void q4_linear_add_mma_r64_c64_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_mma<MmaR64C64>(x, w, r, s);
}
void q4_linear_add_mma_r64_c80_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_mma<MmaR64C80>(x, w, r, s);
}
void q4_linear_add_mma_r64_c96_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    launch_mma<MmaR64C96>(x, w, r, s);
}
void q4_linear_add_mma_r64_c112_launch(const Tensor& x, const Weight& w, Tensor& r,
                                       cudaStream_t s) {
    launch_mma<MmaR64C112>(x, w, r, s);
}
void q4_linear_add_mma_r64_c128_launch(const Tensor& x, const Weight& w, Tensor& r,
                                       cudaStream_t s) {
    launch_mma<MmaR64C128>(x, w, r, s);
}

#if defined(NINFER_SM70)
namespace {
// T = 2..32 on sm_70: the streaming GEMV (stream_gemv.cuh) decodes each weight once for every token
// and adds the residual through the same epilogue; the K-split routes it replaces run mma.sync,
// which is emulated and compute-bound there. Falls back to them if the streaming GEMV declines.
void q4_linear_add_stream_launch(const Tensor& x, const Weight& w, Tensor& r, cudaStream_t s) {
    const std::int64_t x_stride = x.nb[1] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    if (try_launch_stream_gemv<Q4StreamFormat>(
            static_cast<const __nv_bfloat16*>(x.data),
            {static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales)},
            residual_output(r), residual_epilogue(r), r.ne[0], w.k, w.padded_shape[1], s, x.ne[1],
            x_stride)) {
        return;
    }
    if (x.ne[1] <= 4) {
        q4_linear_add_ksplit4_launch(x, w, r, s);
    } else if (x.ne[1] <= 8) {
        q4_linear_add_ksplit8_launch(x, w, r, s);
    } else if (x.ne[1] <= 16) {
        q4_linear_add_slab_c16_launch(x, w, r, s);
    } else {
        q4_linear_add_slab_c32_launch(x, w, r, s);
    }
}
} // namespace
#endif

Q4LinearAddLaunch select_q4_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (rows != kRows || (k != kMixerCols && k != kDownCols) || tokens <= 0) {
        throw std::invalid_argument("q4 linear_add: unsupported shape or token extent");
    }
    // K=17408 (MLP down) shares the table below. Swept 2026-10-02 on sm_86 with
    // bench/ops/dense_linear_add_schedule_bench.cu --q4 (cold, median of 20, a weight conversion
    // sharing the GPU): the routed schedule is the fastest at every measured T in 1..512 except
    // T=32, where ksplit_c32 leads mma_r32_c32 by 2%, below the 10% bar. T=1 runs at 65.5 us,
    // 722 GB/s of the 47 MB weight.
    // Re-measured on sm_86 2026-09-17 with bench/ops/dense_linear_add_schedule_bench.cu (--q4),
    // cold, median of 11. The narrow end and 33..64 are upstream's and hold here; the 65..192 band
    // repeats what the plain `linear` sweep found at this same geometry, that the 32-row tiles run
    // more than a wave behind the 64-row ones as soon as the extent needs a second column tile
    // (us, new vs shipped):
    //
    //   T=1   ksplit4 28.7 vs gemv 33.8 (+18%)
    //   T=12  ksplit24 50.2 vs ksplit16 71.7 (+43%)   T=16 57.3 vs 63.5 (+11%)
    //   T=80  r64_c80 144.4 vs r32_c32 205.8 (+43%)   T=72 153.6 vs 205.8 (+34%)
    //   T=96  r64_c96 160.8 vs r32_c32 194.6 (+21%)
    //   T=128 r64_c64 182.3 vs r32_c64 321.5 (+76%)   T=112 188.4 vs 322.6 (+71%)
    //   T=160 r64_c80 218.1 vs r32_c64 330.8 (+52%)   T=192 r64_c96 241.7 vs 329.7 (+36%)
    //
    // 25..32 moves to the 32x32 tile for 9%, which is below the 10% bar the rest of this sweep
    // used; it is taken because it merges a band rather than adding one.
    //
    // 9..32 (an MTP3 cohort of three to eight lanes, a two-lane DFlash2 verify) share activation
    // slabs between row tiles. They replace a kernel that read codes and activations straight from
    // global memory, one row tile per CTA. Same bench, 2026-12-31, median of 15, us, new vs that
    // kernel:
    //   K=6144   T=12 28.7 vs 37.9   T=16 30.7 vs 38.9    T=24 39.9 vs 79.9    T=32 53.2 vs 100.4
    //   K=17408  T=12 68.6 vs 118.8  T=16 70.7 vs 120.8   T=24 96.3 vs 227.3   T=32 129.0 vs 301.1
    // Four K warps beat eight and two at every width, and the second ring stage is worth 6-20%
    // through 24 columns and nothing at 32. Through T=8 the eight-column K-split tile stays ahead
    // (61.4 vs 65.5 us at K=17408).
#if defined(NINFER_SM70)
    // Decode on sm_70. ksplit4 wins T=1 on sm_86 by 18% over the GEMV, but Volta emulates its
    // mma.sync (ops/common/volta_compat.cuh), and a T=1 tile still pays for 16 padded columns of
    // that emulation: profiled on a V100-PCIE-32GB (Qwen3.8-27B decode, nsys), ksplit4 took 398 us
    // per call at K=17408 against the ~56 us its weight stream costs. The GEMV issues no mma.
    if (tokens == 1) return q4_linear_add_gemv_launch;
    if (tokens <= kStreamGemvMaxTokens) return q4_linear_add_stream_launch;
#endif
    if (tokens <= 4) return q4_linear_add_ksplit4_launch;
    if (tokens <= 8) return q4_linear_add_ksplit8_launch;
    if (tokens <= 16) return q4_linear_add_slab_c16_launch;
    if (tokens <= 24) return q4_linear_add_slab_c24_launch;
    if (tokens <= 32) return q4_linear_add_slab_c32_launch;
    if (tokens <= 64) return q4_linear_add_mma_r32_c32_launch;
    if (tokens <= 80) return q4_linear_add_mma_r64_c80_launch;
    if (tokens <= 96) return q4_linear_add_mma_r64_c96_launch;
    if (tokens <= 128) return q4_linear_add_mma_r64_c64_launch;
    if (tokens <= 160) return q4_linear_add_mma_r64_c80_launch;
    if (tokens <= 192) return q4_linear_add_mma_r64_c96_launch;
    return q4_linear_add_mma_r64_c128_launch;
}

} // namespace ninfer::ops::detail
