#pragma once

#include "ops/softmax_attention/dense/causal_cache/bf16/schedule.cuh"

namespace ninfer::ops::detail {

enum class Bf16KvInstance {
    Grouped32, Grouped64, Grouped80, Grouped96, Grouped112, Grouped128, Tiled64, Tiled128,
    GroupedDecode
};

struct Bf16KvInstanceDescription {
    int query_rows;
    int key_rows;
    bool grouped;
};

template <Bf16KvInstance>
struct Bf16KvInstanceTraits;
#define NINFER_BF16_KV_INSTANCE(ID, GROUPED, ...)                                                  \
    template <>                                                                                    \
    struct Bf16KvInstanceTraits<Bf16KvInstance::ID> {                                              \
        using Schedule = __VA_ARGS__;                                                              \
        static constexpr Bf16KvInstanceDescription description{Schedule::kQueryRows,               \
                                                               Schedule::kKeyRows, GROUPED};       \
    }
NINFER_BF16_KV_INSTANCE(Grouped32, true, Bf16KvGroupedMmaSchedule<32, 32>);
NINFER_BF16_KV_INSTANCE(Grouped64, true, Bf16KvGroupedMmaSchedule<64, 32>);
// D128 verify widths 5..16 pack into 128-row query tiles, halving KV reads versus two/four
// 64-row tiles at long context. Wider tiles need more than 128 registers per thread, so they
// run one block per SM (same active warp count as two 128-thread Grouped64 blocks) instead of
// spilling to local memory under MinBlocks=2.
NINFER_BF16_KV_INSTANCE(Grouped80, true, Bf16KvGroupedMmaSchedule<80, 32, 1, 1>);
NINFER_BF16_KV_INSTANCE(Grouped96, true, Bf16KvGroupedMmaSchedule<96, 32, 1, 1>);
NINFER_BF16_KV_INSTANCE(Grouped112, true, Bf16KvGroupedMmaSchedule<112, 32, 1, 1>);
NINFER_BF16_KV_INSTANCE(Grouped128, true, Bf16KvGroupedMmaSchedule<128, 64, 1, 1>);
NINFER_BF16_KV_INSTANCE(Tiled64, false, Bf16KvTiledMmaSchedule<64, 64>);
NINFER_BF16_KV_INSTANCE(Tiled128, false, Bf16KvTiledMmaSchedule<128, 32>);
NINFER_BF16_KV_INSTANCE(GroupedDecode, true, Bf16KvGroupedMmaSchedule<16, 32, 2, 2, 1>);
#undef NINFER_BF16_KV_INSTANCE

constexpr Bf16KvInstanceDescription bf16_kv_instance_description(Bf16KvInstance id) {
    switch (id) {
#define NINFER_BF16_KV_DESCRIBE(ID)                                                                \
    case Bf16KvInstance::ID:                                                                       \
        return Bf16KvInstanceTraits<Bf16KvInstance::ID>::description
        NINFER_BF16_KV_DESCRIBE(GroupedDecode);
        NINFER_BF16_KV_DESCRIBE(Grouped32);
        NINFER_BF16_KV_DESCRIBE(Grouped64);
        NINFER_BF16_KV_DESCRIBE(Grouped80);
        NINFER_BF16_KV_DESCRIBE(Grouped96);
        NINFER_BF16_KV_DESCRIBE(Grouped112);
        NINFER_BF16_KV_DESCRIBE(Grouped128);
        NINFER_BF16_KV_DESCRIBE(Tiled64);
        NINFER_BF16_KV_DESCRIBE(Tiled128);
#undef NINFER_BF16_KV_DESCRIBE
    }
    return {};
}

} // namespace ninfer::ops::detail
