#pragma once

// The KV cache of the Qwen4 real-artifact tests: its format, NINFER_TEST_QWEN4EXP_KV (int8 when unset, or rk8v4 or
// rk4v4), and one attention layer's planes carved out of a harness's own buffer.

#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "ninfer/kv_format.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>

namespace ninfer::test {

inline KvCacheStorage qwen4_kv_storage() {
    const char* name = std::getenv("NINFER_TEST_QWEN4EXP_KV");
    return name == nullptr || name[0] == '\0' ? KvCacheStorage::Int8Group64 : parse_kv_format(name);
}

// A layer's K and V codes and scales over `pages` pages of `kv_heads` heads, one plane after another.
struct Qwen4KvPlanes {
    PagedKVStorageLayout stored;
    std::int32_t kv_heads;
    std::int32_t pages;

    [[nodiscard]] std::size_t bytes() const {
        return stored.physical_bytes_per_token_head() * kPagedKVPageSize * kv_heads * pages;
    }

    // The view of the layer at `at`, which moves past it. The caller sets the block table.
    [[nodiscard]] PagedKVLayerView take(std::byte*& at) const {
        const auto plane = [&](DType dtype, std::int32_t extent) {
            Tensor t(at, dtype, {extent, kPagedKVPageSize, kv_heads, pages});
            at += t.bytes();
            return t;
        };
        PagedKVLayerView view;
        view.k_pages       = plane(stored.key.data_dtype, stored.key.data_leading_extent);
        view.v_pages       = plane(stored.value.data_dtype, stored.value.data_leading_extent);
        view.k_scale_pages = plane(stored.key.scale_dtype, stored.key.scale_leading_extent);
        view.v_scale_pages = plane(stored.value.scale_dtype, stored.value.scale_leading_extent);
        view.head_dim      = stored.head_dim;
        view.num_kv_heads  = kv_heads;
        view.storage       = stored.storage;
        return view;
    }
};

inline Qwen4KvPlanes qwen4_kv_planes(std::int32_t head_dim, std::int32_t kv_heads, std::int32_t pages) {
    return {paged_kv_storage_layout(qwen4_kv_storage(), head_dim), kv_heads, pages};
}

} // namespace ninfer::test
