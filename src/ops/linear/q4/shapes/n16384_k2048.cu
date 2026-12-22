#include "ops/linear/q4/q4_shapes.h"

namespace ninfer::ops::detail {

// MiniCPM5 layer-0 dense gate/up parent [16384, 2048] (materialised SwiGLU route). Thresholds
// borrowed from the 131072x2048 shape (same K); unmeasured for this shape, revisit with a
// schedule bench.
Q4Launch select_q4_n16384_k2048(std::int32_t tokens) {
    if (tokens <= 1) return launch_q4_a16_simt_r4_t1_w2_g8_s2;
    if (tokens <= 4) return launch_q4_a16_sliced_k2048_t4;
    if (tokens <= 8) return launch_q4_a16_sliced_r32_t8_w4_s2;
    if (tokens <= 16) return launch_q4_a16_sliced_r32_t16_w4_s2;
    if (tokens <= 32) return launch_q4_a16_sliced_r32_t32_w2_s2;
    if (tokens <= 64) return launch_q4_a16_sliced_r32_t64_w2_s1;
    if (tokens <= 72) return launch_q4_a16_mma_r64_t72;
    if (tokens <= 80) return launch_q4_a16_mma_r64_t80;
    if (tokens <= 96) return launch_q4_a16_mma_r64_t96;
    if (tokens <= 112) return launch_q4_a16_mma_r64_t112;
    if (tokens <= 120) return launch_q4_a16_mma_r64_t120;
    return launch_q4_a16_mma_r64_t128;
}
} // namespace ninfer::ops::detail
