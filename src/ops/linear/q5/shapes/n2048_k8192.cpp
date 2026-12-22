#include "ops/linear/q5/q5_shapes.h"

namespace ninfer::ops::detail {

// MiniCPM5 layer-0 dense down projection [2048, 8192]. Generic-schedule ladder (no K-baked
// direct instances); thresholds follow the 1152x1152 shape's bands. Unmeasured for this shape,
// revisit with a schedule bench.
Q5Launch select_q5_n2048_k8192(std::int32_t tokens) {
    if (tokens <= 4) return launch_q5_a16_simt_r8_t4_w1_g16_s2;
    if (tokens <= 64) return launch_q5_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 128) return launch_q5_a16_sliced_r32_t32_w2_s2;
    return launch_q5_a16_mma_r64_t128;
}
} // namespace ninfer::ops::detail
