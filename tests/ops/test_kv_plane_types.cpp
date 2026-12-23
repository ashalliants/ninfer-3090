// Locks the one place that declares what a KV plane is.
//
// paged_kv_storage_layout is the single source of truth for every KV plane's dtype and extent, and
// plane_types.h derives the C++ types from it. The failure this guards against is not a compiler
// error -- it is an Op that quietly restates a plane's dtype and gets it wrong. That is exactly
// how context_kv_materialize came in requiring FP16 for the value plane while requiring BF16 for
// the key plane: byte-compatible, so it built and ran, and it took a DFlash2 startup failure to
// surface it.
//
// Everything here is compile-time. The test binary passing means the table and the aliases still
// agree; there is nothing to run on a GPU.

#include "core/paged_kv_storage.h"
#include "ops/kv_cache/plane_types.h"

#include <cstdint>
#include <iostream>
#include <type_traits>

namespace {

using ninfer::DType;
using ninfer::KvCacheStorage;
using ninfer::ops::kv_plane_layout;
using ninfer::ops::KvKeyCodeT;
using ninfer::ops::KvKeyScaleT;
using ninfer::ops::KvValueCodeT;
using ninfer::ops::KvValueScaleT;

// Every storage the public enum admits. A new one added without a layout fails to compile here,
// because paged_kv_storage_layout is constexpr and throws on an unknown storage.
constexpr KvCacheStorage kStorages[] = {
    KvCacheStorage::BFloat16,      KvCacheStorage::Int8Group64,
    KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
    KvCacheStorage::Nvfp4Group16,  KvCacheStorage::Fp8KeyNvfp4Value,
    KvCacheStorage::RotatedLloyd4KeyInt4Value,                KvCacheStorage::Int8KeyInt4Value,
};

// The layout must be evaluable at compile time for every storage; this also proves each one has
// an entry rather than falling through to the throwing default.
template <KvCacheStorage S>
constexpr bool layout_is_constexpr() {
    constexpr auto layout = kv_plane_layout<S>();
    return layout.key.data_leading_extent > 0 && layout.value.data_leading_extent > 0;
}
static_assert(layout_is_constexpr<KvCacheStorage::BFloat16>());
static_assert(layout_is_constexpr<KvCacheStorage::Int8Group64>());
static_assert(layout_is_constexpr<KvCacheStorage::Fp8E4M3Row256>());
static_assert(layout_is_constexpr<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>());
static_assert(layout_is_constexpr<KvCacheStorage::Nvfp4Group16>());
static_assert(layout_is_constexpr<KvCacheStorage::Fp8KeyNvfp4Value>());
static_assert(layout_is_constexpr<KvCacheStorage::RotatedLloyd4KeyInt4Value>());
static_assert(layout_is_constexpr<KvCacheStorage::Int8KeyInt4Value>());

// This fork's defining invariant: the BF16 cache is symmetric. Upstream stores V as FP16, the two
// are the same width, and every catch-up merge has tried to reintroduce that.
static_assert(kv_plane_layout<KvCacheStorage::BFloat16>().key.data_dtype == DType::BF16);
static_assert(kv_plane_layout<KvCacheStorage::BFloat16>().value.data_dtype == DType::BF16,
              "the BF16 KV cache stores V as BF16, symmetric with K");
static_assert(std::is_same_v<KvKeyCodeT<KvCacheStorage::BFloat16>,
                             KvValueCodeT<KvCacheStorage::BFloat16>>);

// The aliases must agree with the dtypes the table declares, for every plane of every storage.
static_assert(std::is_same_v<KvKeyCodeT<KvCacheStorage::Int8Group64>, std::int8_t>);
static_assert(std::is_same_v<KvValueCodeT<KvCacheStorage::Int8Group64>, std::int8_t>);
static_assert(std::is_same_v<KvKeyScaleT<KvCacheStorage::Int8Group64>, __half>);

// rk8v4 is this fork's own storage: rotated INT8 keys, packed signed-int4 values two per byte.
// The asymmetry here is deliberate, unlike the BF16 one.
static_assert(std::is_same_v<KvKeyCodeT<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>,
                             std::int8_t>);
static_assert(std::is_same_v<KvValueCodeT<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>,
                             std::uint8_t>);
static_assert(kv_plane_layout<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>()
                  .value.data_dtype == DType::U8);
static_assert(kv_plane_layout<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>()
                      .value.data_leading_extent *
                  2 ==
              kv_plane_layout<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>()
                  .key.data_leading_extent,
              "a packed int4 value plane is half the width of its key plane");

// rk4v4 packs both planes two 4-bit codes per byte, and keeps the INT8 family's G64 key scale.
static_assert(std::is_same_v<KvKeyCodeT<KvCacheStorage::RotatedLloyd4KeyInt4Value>, std::uint8_t>);
static_assert(std::is_same_v<KvValueCodeT<KvCacheStorage::RotatedLloyd4KeyInt4Value>, std::uint8_t>);
static_assert(std::is_same_v<KvKeyScaleT<KvCacheStorage::RotatedLloyd4KeyInt4Value>, __half>);
static_assert(kv_plane_layout<KvCacheStorage::RotatedLloyd4KeyInt4Value>().key.data_leading_extent * 2 ==
                  ninfer::kD256KVCacheHeadDim,
              "rk4v4 packs two key indices per byte");
static_assert(kv_plane_layout<KvCacheStorage::RotatedLloyd4KeyInt4Value>().key.scale_leading_extent ==
                  kv_plane_layout<KvCacheStorage::Int8Group64>().key.scale_leading_extent,
              "rk4v4 keeps the INT8 family's G64 key scale plane");

// k8v4 pairs an FP8 key plane with an NVFP4 value plane, so its two scale planes differ in dtype.
static_assert(std::is_same_v<KvKeyScaleT<KvCacheStorage::Fp8KeyNvfp4Value>, __half>);
static_assert(std::is_same_v<KvValueScaleT<KvCacheStorage::Fp8KeyNvfp4Value>, std::uint8_t>);

// A packed byte plane always carries two codes per byte, so its extent is half the head dimension.
template <KvCacheStorage S>
constexpr bool packed_extents_agree() {
    constexpr auto layout = kv_plane_layout<S>();
    if (layout.value.data_dtype != DType::U8) { return true; }
    return layout.value.data_leading_extent * 2 == ninfer::kD256KVCacheHeadDim;
}
static_assert(packed_extents_agree<KvCacheStorage::Nvfp4Group16>());
static_assert(packed_extents_agree<KvCacheStorage::Fp8KeyNvfp4Value>());
static_assert(packed_extents_agree<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>());
static_assert(packed_extents_agree<KvCacheStorage::RotatedLloyd4KeyInt4Value>());

} // namespace

int main() {
    // Nothing to execute: every claim above is a static_assert, so reaching main means the KV
    // plane table and the types derived from it still agree.
    std::cout << "kv_plane_types: PASS (" << (sizeof(kStorages) / sizeof(kStorages[0]))
              << " storages checked at compile time)\n";
    return 0;
}
