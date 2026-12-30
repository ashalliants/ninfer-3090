#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

// Muse Glimmer 1.5's BF16 vision tower matrices (hidden 1536, MLP 8960, merger/projector 6144 ->
// 4096 -> 6656), on the tile geometry of the tuned Qwen3.5 vision shapes; launch_bf16_tma_tile
// converts it to cp.async MMA on sm_8x. The generic route's 32x64 tile made these GEMMs most of the encode.
// From 1025 tokens, 64x128 with two stages and two blocks an SM measured the same as this 128x128 tile on an
// RTX 3090, and 64x128 with three stages 10-13% slower over the whole encode.
namespace ninfer::ops::detail {
namespace {

using VisionTma64x32 =
    Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>;
using VisionTma64x64 =
    Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>;
using VisionTma64x128S3 =
    Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1>;
using VisionTma128x128 =
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>;

template <int N, int K>
Bf16Launch select_vision_shape(std::int32_t tokens) {
    // Small image grids keep the generic sliced-K route; it already predicates tails and is only
    // reached when the whole tower has a few patches.
    if (tokens <= 128) { return select_bf16_generic(N, K, tokens); }
    if (tokens <= 256) return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x32, K>>;
    if (tokens <= 512) return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x64, K>>;
    if (tokens <= 1024) return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x128S3, K>>;
    return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma128x128, K>>;
}

} // namespace

Bf16Launch select_bf16_vision_n1536_k1536(std::int32_t tokens) {
    return select_vision_shape<1536, 1536>(tokens);
}
Bf16Launch select_bf16_vision_n4608_k1536(std::int32_t tokens) {
    return select_vision_shape<4608, 1536>(tokens);
}
Bf16Launch select_bf16_vision_n8960_k1536(std::int32_t tokens) {
    return select_vision_shape<8960, 1536>(tokens);
}
Bf16Launch select_bf16_vision_n1536_k8960(std::int32_t tokens) {
    return select_vision_shape<1536, 8960>(tokens);
}
Bf16Launch select_bf16_vision_n4096_k6144(std::int32_t tokens) {
    return select_vision_shape<4096, 6144>(tokens);
}
Bf16Launch select_bf16_vision_n4096_k4096(std::int32_t tokens) {
    return select_vision_shape<4096, 4096>(tokens);
}
Bf16Launch select_bf16_vision_n6656_k4096(std::int32_t tokens) {
    return select_vision_shape<6656, 4096>(tokens);
}

} // namespace ninfer::ops::detail
