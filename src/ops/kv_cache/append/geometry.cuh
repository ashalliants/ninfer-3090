#pragma once

namespace ninfer::ops {

inline constexpr int kKVCacheAppendFullHeadDim = 256;

// The quantized codecs are D256 only; the BF16 copy also serves the D128 causal profile
// (Hkv=2, Muse Glimmer 1.5).
template <int KVHeadsValue, int HeadDimValue = kKVCacheAppendFullHeadDim>
struct KVCacheAppendFullGeometry {
    static_assert(KVHeadsValue == 4 || KVHeadsValue == 2);
    static_assert(HeadDimValue == 256 || (HeadDimValue == 128 && KVHeadsValue == 2));
    static constexpr int KVHeads  = KVHeadsValue;
    static constexpr int kHeadDim = HeadDimValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;
using KVCacheAppendD128Kv2 = KVCacheAppendFullGeometry<2, 128>;

} // namespace ninfer::ops
