#pragma once

// Which schedule serves each column count of the 27B's Q4/Q5 attention input projection, for each card.

#include "ninfer/card_profile.h"
#include "ops/common/column_routes.h"
#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"

#include <array>
#include <span>

namespace ninfer::ops::detail {

using Q4Q5AttnInputRoute = ColumnRoute<Q4Q5AttnInputScheduleId>;

// Measured on an RTX 3090 (sm_86) with bench/ops/q4_q5_attn_input_schedule_bench.cu, which times
// every schedule at the same column count. Medians of 9-11, cold, us:
//
//     T      parent  grp_c32  grp_c64  mix_c64  pair_c64  mix_c128
//     8       191.5    230.4    392.1    286.6     286.7     458.8
//     9       333.8    231.4    392.2    287.7     288.8     459.8
//    32           -    223.2    401.3    293.9     295.9     458.8
//    34           -    384.0    352.3    257.0     258.0     398.1
//    64           -    417.8    372.7    301.1     305.2     464.9
//    68           -    577.5    586.8    458.8     507.9     416.8
//   124           -    742.4    615.4    478.2     525.3     427.0
//   128           -    678.9    567.3    475.1     505.8     526.3
//   192           -   1027.1    867.1    716.8     742.4     740.4
//   208           -   1340.4   1137.7    924.5     973.8     748.5
//
// parent_split_fixed is only defined for cols <= 12 (q4_q5_attn_input_small_t.cu) but already
// loses to the 32-wide grouped tile at 9.
//
// grouped_r32_c64_s4 and pair_r32_c64_s3 win at no width, and that is now measured rather than
// assumed. The table above covers 8..208; extending the sweep to 4096 settles the rest, us:
//
//     T           256    512   1024   2048   4096
//     mixed_c128  854   1605   2900   6000  11296     <- wins at every width
//     grouped_c64 1159  2149   4239   8449  16918     1.4-1.5x the winner
//     pair_c64    1027  1908   3750   7400  14952     always just behind mixed_r32_c64_s3
//
// pair_r32_c64_s3 is the interesting one: it tracks mixed_r32_c64_s3 to within a couple of percent
// at every width and is never ahead of it, so it is not a different trade-off, it is a slower
// twin. PairR32C64S4 is not a third kernel at all -- it dispatches to the same launch as
// grouped_r32_c64_s4 (see the execute switch), so those two share a measurement.
//
// All three stay in the enum. Deleting an upstream schedule costs merge effort at every future
// catch-up for no measured gain here, and the reason to worry about dead schedules -- they are
// where the two switch fallthroughs hid -- is now covered by tests/ops/test_route_coverage.cpp,
// which enumerates the unrouted set and fails if its membership changes.
//
// 2026-09-11, RTX 3090 under Linux: SmallTMma -- the Q4 and Q5 small-T MMA kernels over query_key
// and gate_value -- replaces ParentSplitFixed across 1..8, the T=1 GEMVs included. Cold, median
// of 31 (us):
//
//   T                  1      2      3      4      5      6      7      8
//   parent_split   81.9   93.2   94.2   90.1  164.9  174.2  215.0  161.8
//   small_t        69.6   69.6   68.6   68.6   66.6   66.7   68.6   69.6
//
// At T=4 that is 71% of the 48.8 us both weights cost to stream once, against 54%.
//
// Its 16- and 32-column tiles against the r32/c32 tile (us):
//
//   T              9     12     16     20     24     28     31     32
//   small_t     94.2   93.2  109.6  145.4  162.8  183.3  194.6  200.7
//   r32/c32    209.9  194.6  195.6  199.7  199.7  200.7  201.7  190.5
//
// small_t won through 31; at exactly 32 columns the grouped tile was full and won by 5%. Once its
// 16- and 32-column tiles shared each staged activation slab between two to four row tiles
// (ops/common/small_t_layout.cuh), same bench, median min..p95 of 31 (us):
//
//   T              9           16           17           24           32
//   small_t     87.0  84..88   90.1  85..92 132.1 131..133 133.1 131..134 135.2 134..136
//   r32/c32    209.9 209..211 197.6 197..199 201.7 200..203 201.7 201..203 191.5 189..193
//
// so it takes all of 1..32 and the r32/c32 tile serves nothing.
//
// Two and three of those passes then beat one pass of the wide tiles, although each streams the
// weights again. Same bench, RTX 3090 under Windows, 2027-01-01, median of 15 (us):
//
//   T               33     48     64     65     80     96     97    127
//   passes         185    206    250    310    337    378    442    505
//   mixed_c64      262    265    273    482    485    494    496    502
//   mixed_c128     408    413    421    429    431    430    440    439
inline constexpr std::array<Q4Q5AttnInputRoute, 5> kQ4Q5AttnInputAmpereRoutes{{
    {1, 32, Q4Q5AttnInputScheduleId::SmallTMma},
    {33, 96, Q4Q5AttnInputScheduleId::SmallTMmaPasses},
    {97, 127, Q4Q5AttnInputScheduleId::MixedR64C128S2},
    {128, 192, Q4Q5AttnInputScheduleId::MixedR32C64S3},
    {193, kAnyColumns, Q4Q5AttnInputScheduleId::MixedR64C128S2},
}};

// sm_70: Volta emulates mma.sync (ops/common/volta_compat.cuh), so SmallTMma is compute-bound on
// the emulation at decode widths: profiled on a V100-PCIE-32GB (Qwen3.8-27B decode, nsys) it cost
// ~394 us per call at T=1 (q5_small_t_mma 212 us + q4_ksplit 182 us). ParentSplitFixed runs the
// streaming GEMV at T=1..64 on sm_70 (q4_q5_attn_input_small_t.cu: 32- and 16-token tensor-core
// tiles past sixteen, passes of eight below), so it takes all of 1..64.
inline constexpr std::array<Q4Q5AttnInputRoute, 4> kQ4Q5AttnInputVoltaRoutes{{
    {1, 64, Q4Q5AttnInputScheduleId::ParentSplitFixed},
    {65, 127, Q4Q5AttnInputScheduleId::MixedR64C128S2},
    {128, 192, Q4Q5AttnInputScheduleId::MixedR32C64S3},
    {193, kAnyColumns, Q4Q5AttnInputScheduleId::MixedR64C128S2},
}};

static_assert(column_routes_are_closed<Q4Q5AttnInputScheduleId>(kQ4Q5AttnInputAmpereRoutes));
static_assert(column_routes_are_closed<Q4Q5AttnInputScheduleId>(kQ4Q5AttnInputVoltaRoutes));

// The table of the card this build serves.
inline constexpr std::span<const Q4Q5AttnInputRoute> kQ4Q5AttnInputRoutes =
    kVoltaBuild ? std::span<const Q4Q5AttnInputRoute>(kQ4Q5AttnInputVoltaRoutes)
                : std::span<const Q4Q5AttnInputRoute>(kQ4Q5AttnInputAmpereRoutes);

} // namespace ninfer::ops::detail
