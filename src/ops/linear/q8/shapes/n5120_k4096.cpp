#include "ops/linear/q8/q8_shapes.h"

#include <stdexcept>

namespace ninfer::ops::detail {

// The DSpine draft head's attention output projection (32 heads x 128 = 4096 into 5120). The
// target model has no such matrix; the selection mirrors the neighbouring N5120 K4608 shape.
Q8Launch select_q8_n5120_k4096(std::int32_t tokens) {
    if (tokens > 32768) throw std::invalid_argument("q8 linear: column extent exceeds 32768");
    if (tokens <= 4) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 5) return launch_q8_a16_simt_r8_t8;
    return launch_q8_a16_mma_r64_t128;
}

} // namespace ninfer::ops::detail
