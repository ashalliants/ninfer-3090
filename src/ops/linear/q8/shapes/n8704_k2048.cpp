#include "ops/linear/q8/q8_shapes.h"

namespace ninfer::ops::detail {

// MiniCPM5's attention input parent [8704, 2048] (Q8 segmented route). Thresholds borrowed from
// the 9216x2048 shape (same K, nearest N); unmeasured for this shape, revisit with a schedule bench.
Q8Launch select_q8_n8704_k2048(std::int32_t tokens) {
    if (tokens <= 13) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 128) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

} // namespace ninfer::ops::detail
