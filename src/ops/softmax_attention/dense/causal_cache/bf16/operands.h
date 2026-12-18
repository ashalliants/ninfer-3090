#pragma once
#include "ops/softmax_attention/common/causal_operands.h"

namespace ninfer::ops::detail {
template <bool Writable>
struct Bf16KvCacheView {
    using Key   = std::conditional_t<Writable, __nv_bfloat16, const __nv_bfloat16>;
    // V is pure BF16 in the cache (this fork's KV-plane typing), not upstream's FP16 V.
    using Value = std::conditional_t<Writable, __nv_bfloat16, const __nv_bfloat16>;
    Key* keys;
    Value* values;
    // Int8Group64 planes (null for BF16 storage): raw int8 codes and per-group FP16 scales,
    // consumed by the quantized staging variants. Scale leading extent is head_dim/64.
    const std::int8_t* k_codes  = nullptr;
    const std::int8_t* v_codes  = nullptr;
    const __half* k_scales       = nullptr;
    const __half* v_scales       = nullptr;
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    int table_stride;
    int head_dim;
    int kv_heads;
};

using Bf16KvReadView = Bf16KvCacheView<false>;

template <bool Writable>
Bf16KvCacheView<Writable> bf16_kv_cache_view(const PagedKVBatchLayerView& cache,
                                             const Tensor* valid = nullptr,
                                             const Tensor* rows  = nullptr) {
    return {static_cast<typename Bf16KvCacheView<Writable>::Key*>(cache.k_pages.data),
            static_cast<typename Bf16KvCacheView<Writable>::Value*>(cache.v_pages.data),
            cache.storage == KvCacheStorage::Int8Group64
                ? static_cast<const std::int8_t*>(cache.k_pages.data)
                : nullptr,
            cache.storage == KvCacheStorage::Int8Group64
                ? static_cast<const std::int8_t*>(cache.v_pages.data)
                : nullptr,
            cache.storage == KvCacheStorage::Int8Group64
                ? static_cast<const __half*>(cache.k_scale_pages.data)
                : nullptr,
            cache.storage == KvCacheStorage::Int8Group64
                ? static_cast<const __half*>(cache.v_scale_pages.data)
                : nullptr,
            static_cast<const std::int32_t*>(cache.block_tables.data),
            valid ? static_cast<const std::int32_t*>(valid->data) : nullptr,
            rows ? static_cast<const std::int32_t*>(rows->data) : nullptr,
            cache.block_tables.ne[0],
            cache.head_dim,
            cache.num_kv_heads};
}

} // namespace ninfer::ops::detail
