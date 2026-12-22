#pragma once

namespace ninfer::ops {

inline constexpr int kKVCacheAppendFullHeadDim = 256;

// D256 supports all codecs. D128 supports BF16 and, with two KV heads, k8i4.
template <int KVHeadsValue, int HeadDimValue = kKVCacheAppendFullHeadDim>
struct KVCacheAppendFullGeometry {
    static_assert((HeadDimValue == 256 && (KVHeadsValue == 4 || KVHeadsValue == 2)) ||
                  (HeadDimValue == 128 && (KVHeadsValue == 2 || KVHeadsValue == 8)));
    static constexpr int KVHeads  = KVHeadsValue;
    static constexpr int kHeadDim = HeadDimValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;
using KVCacheAppendD128Kv2 = KVCacheAppendFullGeometry<2, 128>;
using KVCacheAppendD128Kv8 = KVCacheAppendFullGeometry<8, 128>; // Nanbeige (BF16 only)

} // namespace ninfer::ops
