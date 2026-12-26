#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

#include <cstdlib>
#include <stdexcept>

// Muse Glimmer 1.5's BF16 vision tower matrices (hidden 1536, MLP 8960, merger/projector 6144 ->
// 4096 -> 6656). They previously fell to select_bf16_generic's 32x64 cp.async tile, which runs the
// tower's GEMMs at ~10 TFLOP/s on one RTX 3060 (90% of the encode window). These tables borrow the
// same TMA schedule geometry as the tuned Qwen3.5 vision shapes (64x128 / 128x128 tiles), converted
// to cp.async MMA on sm_8x by launch_bf16_tma_tile. The large-token tier is selectable at runtime
// for A/B: NINFER_VISION_BF16=a (64x128, 2 stages, 2 blocks/SM), b (128x128, 3 stages, 1 block/SM)
// or c (64x128, 3 stages, 1 block/SM).
namespace ninfer::ops::detail {
namespace {

using VisionTma64x32 =
    Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>;
using VisionTma64x64 =
    Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 3, 2>;
using VisionTma64x128S3 =
    Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1>;
using VisionTma64x128S2 =
    Bf16A16TmaMmaSchedule<64, 128, 64, 64, 32, 2, 2>;
using VisionTma128x128 =
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>;

char vision_variant() {
    const char* value = std::getenv("NINFER_VISION_BF16");
    return value != nullptr && value[0] != '\0' ? value[0] : 'b';
}

template <int N, int K>
Bf16Launch select_vision_shape(std::int32_t tokens) {
    if (tokens <= 0 || tokens > 131072) {
        throw std::invalid_argument("bf16 linear: vision token count out of range");
    }
    if (vision_variant() == 'g') { return select_bf16_generic(N, K, tokens); }
    // Small image grids keep the generic sliced-K route; it already predicates tails and is only
    // reached when the whole tower has a few patches.
    if (tokens <= 128) { return select_bf16_generic(N, K, tokens); }
    if (tokens <= 256) return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x32, K>>;
    if (tokens <= 512) return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x64, K>>;
    if (tokens <= 1024) return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x128S3, K>>;
    switch (vision_variant()) {
    case 'a': return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x128S2, K>>;
    case 'c': return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma64x128S3, K>>;
    default: return launch_bf16_tma_tile<Bf16ScheduleInstance<VisionTma128x128, K>>;
    }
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
