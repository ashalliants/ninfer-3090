#pragma once
#include "ops/softmax_attention/common/head_mapping.cuh"

namespace ninfer::ops::detail {
inline constexpr int kCausalHeadDim = 256;

template <int HeadDim, int QueryHeads, int KVHeads>
struct CausalGeometry : AttentionHeadMapping<QueryHeads, KVHeads> {
    static_assert(HeadDim > 0 && HeadDim % 64 == 0);
    static constexpr int kHeadDim = HeadDim;
};

using CausalD256H24Kv4 = CausalGeometry<256, 24, 4>;
using CausalD256H16Kv2 = CausalGeometry<256, 16, 2>;
// Muse Glimmer 1.5: D128, 32 query heads over 2 KV heads (group 16). BFloat16 KV only; its
// layers are either global or sliding-window (the BF16 routes' Windowed instantiations).
using CausalD128H32Kv2 = CausalGeometry<128, 32, 2>;
// Nanbeige4.3-3B: D128, 48 query heads over 8 KV heads (group 6).
using CausalD128H48Kv8 = CausalGeometry<128, 48, 8>;
} // namespace ninfer::ops::detail
