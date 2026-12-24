#pragma once

#include "ops/linear/bf16/bf16_shapes.h"

#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/shapes/nemochonk_shapes.h"

#include <type_traits>

// NemoChonk's (Mistral 5 Nano) BF16 projections: one ladder per K, two row classes.
//
// Decode (1 to kNemochonkBf16DecodeTokens columns: up to 8 lanes, or fewer lanes with draft columns) takes one
// sliced-K MMA tile of 16 tokens at every width. A CTA owns 16 rows, reads them once for all the call's columns
// (the generic route's T <= 8 tier reads the weights once per column on sm_8x), and the same instruction
// sequence runs whatever T is, so a column's result does not depend on how many other lanes share the call or
// where it sits (the GEMV tier other tables take at T = 1 rounds differently from their T >= 2 tiers).
//   Wide rows (N >= 1536): 4 K warps of 64 (256 values a stage), 2 stages, 32 KiB of shared memory: three CTAs
//   per SM on the RTX 3090, so the 192 CTAs of an N = 3072 projection are resident at once, with up to two
//   8 KiB stages of weights in flight each.
//   Narrow rows (N <= 768, only at K = 3072): 12 K warps (768 values a stage), 96 KiB, one CTA per SM; a
//   512-row projection has 32 CTAs, so each keeps 2 x 24 KiB of weights in flight instead.
// Wider calls (17 to 64 columns: verification of several lanes, short prefill rows) take a 64 x 32 MMA tile
// (wide rows; n2560_k2560's tile for 65..128) or a 16 x 32 sliced-K tile (narrow rows), and prefill takes the
// 64 x 128 cp.async MMA tile sm_8x runs for n14336_k5120 and n5120_k6144 (wide rows) or a 32 x 64 one (narrow
// rows, so a 256-row projection of 2048 columns still makes 256 CTAs).
//
// These are analysed starting points, not measured selections: the tiers have not been timed on these shapes
// (NINFER_BENCH=1 ninfer_linear_bf16_a16_test --shape N K prints a sweep).
namespace ninfer::ops::detail::nemochonk_bf16 {

using SlicedWide   = Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 2>;
using SlicedNarrow = Bf16A16SlicedKMmaSchedule<16, 16, 12, 64, 2>;
using SlicedMid    = Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2>;
using MmaMid       = Bf16A16MmaSchedule<64, 32, 128, 32, 16, 2, 2, Cache::cg, Cache::cg,
                                        Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using MmaWide      = Bf16A16MmaSchedule<64, 128, 64, 32, 32, 2, 2, Cache::cg, Cache::cg,
                                        Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
using MmaNarrow    = Bf16A16MmaSchedule<32, 64, 128, 16, 32, 2, 2, Cache::cg, Cache::cg,
                                        Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;

static_assert(SlicedWide::kSharedBytes == 32 * 1024 && SlicedNarrow::kSharedBytes == 96 * 1024);

enum class Rows {
    Wide,     // N >= 1536, a multiple of 64
    WideTail, // N >= 1536, a multiple of 16 but not of 64 (the fused GDP input, 18528): row-predicated MMA tiles
    Narrow,   // N <= 768, a multiple of 16, K a multiple of 768
};

template <class Schedule, int K, bool Tail>
using Instance = std::conditional_t<Tail, Bf16RowTailSchedule<Bf16ScheduleInstance<Schedule, K>>,
                                    Bf16ScheduleInstance<Schedule, K>>;

template <int N, int K, Rows R>
Bf16Launch select(std::int32_t tokens) {
#if defined(NINFER_SM70)
    // Volta keeps the generic route these shapes took before they were registered (its multi-column GEMV up to 16
    // tokens; the sliced-K MMA tiles below run there only through the mma.sync emulation). Not tuned on a V100.
    return select_bf16_generic(N, K, tokens);
#else
    if constexpr (R == Rows::Narrow) {
        static_assert(K % SlicedNarrow::kBlockK == 0);
        if (tokens <= kNemochonkBf16DecodeTokens) return launch_bf16_sliced_k_mma<Instance<SlicedNarrow, K, false>>;
        if (tokens <= 64) return launch_bf16_sliced_k_mma<Instance<SlicedMid, K, false>>;
        return launch_bf16_mma<Instance<MmaNarrow, K, false>>;
    } else {
        constexpr bool tail = R == Rows::WideTail;
        static_assert(K % SlicedWide::kBlockK == 0 && K % MmaMid::kBlockK == 0 && K % MmaWide::kBlockK == 0);
        if (tokens <= kNemochonkBf16DecodeTokens) return launch_bf16_sliced_k_mma<Instance<SlicedWide, K, false>>;
        if (tokens <= 64) return launch_bf16_mma<Instance<MmaMid, K, tail>>;
        return launch_bf16_mma<Instance<MmaWide, K, tail>>;
    }
#endif
}

} // namespace ninfer::ops::detail::nemochonk_bf16
