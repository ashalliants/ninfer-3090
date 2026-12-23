// The KV format table (ninfer/kv_format.h): every format has a unique name that parses back to it. And the layout
// table (core/paged_kv_storage.h): the bytes each format stores a vector in, at each head width it exists at.

#include "core/paged_kv_storage.h"
#include "ninfer/kv_format.h"

#include <array>
#include <cstdio>
#include <set>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++failures; }
}

using ninfer::KvCacheStorage;

// Codes, then scales, of one key and one value vector: the published bytes-per-token figures and the
// context fits follow from these.
struct Stored {
    KvCacheStorage storage;
    std::int32_t head_dim;
    std::size_t key_codes, key_scales, value_codes, value_scales;
};
constexpr std::array kStored{
    Stored{KvCacheStorage::BFloat16, 256, 512, 0, 512, 0},
    Stored{KvCacheStorage::Int8Group64, 256, 256, 8, 256, 8},
    Stored{KvCacheStorage::Fp8E4M3Row256, 256, 256, 2, 256, 2},
    Stored{KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, 256, 256, 8, 128, 16},
    Stored{KvCacheStorage::RotatedLloyd4KeyInt4Value, 256, 128, 8, 128, 16},
    Stored{KvCacheStorage::Nvfp4Group16, 256, 128, 16, 128, 16},
    Stored{KvCacheStorage::Fp8KeyNvfp4Value, 256, 256, 2, 128, 16},
    Stored{KvCacheStorage::BFloat16, 128, 256, 0, 256, 0},
    Stored{KvCacheStorage::Int8KeyInt4Value, 128, 128, 4, 64, 8},
};

constexpr bool stored_as_pinned() {
    for (const Stored& pin : kStored) {
        const ninfer::PagedKVStorageLayout layout = ninfer::paged_kv_storage_layout(pin.storage, pin.head_dim);
        if (layout.key.data_bytes() != pin.key_codes || layout.key.scale_bytes() != pin.key_scales ||
            layout.value.data_bytes() != pin.value_codes || layout.value.scale_bytes() != pin.value_scales ||
            layout.has_scales() != (pin.key_scales != 0) || layout.planes_per_layer() != (pin.key_scales != 0 ? 4U : 2U)) {
            return false;
        }
    }
    return true;
}
static_assert(stored_as_pinned());

// Inkling-2's global rings: keys in 4 and 8 bits, values in 4 and 8 bits, per head of 128.
static_assert(ninfer::kv_lloyd4_g64_vector(128).physical_bytes() == 68);
static_assert(ninfer::kv_int8_g64_vector(128).physical_bytes() == 132);
static_assert(ninfer::kv_int4_g32_vector(128).physical_bytes() == 72);

bool has_layout(KvCacheStorage storage, std::int32_t head_dim) {
    try {
        (void)ninfer::paged_kv_storage_layout(storage, head_dim);
    } catch (const std::invalid_argument&) { return false; }
    return true;
}
} // namespace

int main() {
    std::set<std::string> names;
    for (const ninfer::KvFormat& format : ninfer::kKvFormats) {
        const std::string name = format.name;
        check(names.insert(name).second, name + " names two formats");
        check(ninfer::parse_kv_format(name) == format.storage, name + " does not parse back");
        // 'x' marks a per-layer spec, so a name with one could never be given alone.
        check(!ninfer::is_kv_layer_spec(name), name + " reads as a per-layer spec");
    }
    // The enum is dense, so a value added without a row shows up as a missing name. Int8KeyInt4Value is
    // the last one; move this when adding a format.
    for (int i = 0; i <= static_cast<int>(KvCacheStorage::Int8KeyInt4Value); ++i) {
        check(std::string(ninfer::kv_format_name(static_cast<KvCacheStorage>(i))) != "unknown",
              "KvCacheStorage " + std::to_string(i) + " has no row");
    }
    check(ninfer::kv_format_names("|", true) == "int8|rk8v4|rk4v4", "the formats that mix per layer");
    for (const char* bad : {"", "int4", "INT8", "int8-group64"}) {
        bool threw = false;
        try { (void)ninfer::parse_kv_format(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, std::string("accepted '") + bad + "'");
    }
    // No format has a layout at a width not pinned above, except BF16: it has no scale groups, so any width does.
    for (const ninfer::KvFormat& format : ninfer::kKvFormats) {
        for (const std::int32_t head_dim : {0, 64, 128, 192, 256, 512}) {
            bool expected = format.storage == KvCacheStorage::BFloat16 && head_dim > 0;
            for (const Stored& pin : kStored) { expected = expected || (pin.storage == format.storage && pin.head_dim == head_dim); }
            check(has_layout(format.storage, head_dim) == expected, std::string(format.name) + " at head width " + std::to_string(head_dim));
        }
    }
    if (failures == 0) { std::puts("OK kv format table"); }
    return failures == 0 ? 0 : 1;
}
