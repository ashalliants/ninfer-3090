#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

// The untuned BF16 route: any [N, K] with K a multiple of 8, for the projections of models whose
// shapes have no tuned table yet (the Qwen4 qwen4exp instances: hyper-connection mixers at hidden 5120
// and 2048, GDN gating, the indexer, the MTP drafter). K is read at run time and the last K tile
// zero-filled (the hyper-connection low-rank K is 640 or 256, not a multiple of the 512-value
// tiles); the MMA tiers also predicate the last row tile, while the GEMV tier needs whole row tiles
// (an even row count) and K in whole 16-value lanes, so an odd row count or a K such as 1176 (Muse
// Glimmer's patch projection) takes the sliced-K tier at every T.
//
// Up to 8 columns (decode, and MTP verification) every column runs the one-column GEMV (its columns
// form), so a T-column call's column t is the one-column call on x[:, t] bit for bit, which
// verification needs to equal plain decode. A SIMT tier for T 2..8 reduces K in another order and
// broke that on the Qwen4 hyper-connection mixers.
//
// The tiers are correct starting points (the MMA ones are n324_k10240's, the closest tuned shape),
// not measured ones; a shape that matters for speed gets its own table.
namespace ninfer::ops::detail {
namespace {
using S0 = Bf16KTailSchedule<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using S1 = Bf16RowTailSchedule<Bf16KTailSchedule<Bf16A16SlicedKMmaSchedule<16, 8, 4, 128, 3>>>;
using S2 = Bf16RowTailSchedule<Bf16KTailSchedule<Bf16A16SlicedKMmaSchedule<16, 16, 4, 128, 3>>>;
using S3 = Bf16RowTailSchedule<Bf16KTailSchedule<Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>>>;

bool gemv_serves(std::int32_t rows, std::int32_t k) {
    return rows % S0::kBlockRows == 0 && k % S0::kValuesPerLane == 0;
}
} // namespace

// linear_columnwise on an untuned shape: the columns form of the one-column GEMV above (whole row
// tiles and K lanes only).
Bf16Launch select_bf16_generic_columns(std::int32_t rows, std::int32_t k) {
    return gemv_serves(rows, k) ? launch_bf16_gemv_columns<S0> : nullptr;
}

Bf16Launch select_bf16_generic(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    const bool gemv = gemv_serves(rows, k);
    if (gemv && tokens <= 1) return launch_bf16_gemv<S0>;
#if defined(NINFER_SM70)
    // Volta (volta-revival port): the GEMV-columns form also takes 9..16 tokens.
    if (gemv && tokens <= 16) return launch_bf16_gemv_columns<S0>;
#else
    if (gemv && tokens <= 8) return launch_bf16_gemv_columns<S0>;
#endif
    if (tokens <= 48) return launch_bf16_sliced_k_mma<S1>;
    if (tokens <= 128) return launch_bf16_sliced_k_mma<S2>;
    return launch_bf16_tma_tile<S3>;
}
} // namespace ninfer::ops::detail
