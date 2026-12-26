#pragma once
#include "ops/softmax_attention/common/causal_operands.h"

namespace ninfer::ops::detail {
// Quantization code of a BF16-route launch: 0 = BF16 planes, 84 = k8i4 (plain INT8 keys over
// group-64 scales, packed INT4 values over group-32 scales in the normalized-Hadamard basis;
// D128 profile only), 44 = rk4v4 (Lloyd-Max 4-bit rotated keys over group-64 scales, raw packed
// INT4 values over group-32 scales; D128 profile only).
inline constexpr int kQuantizedBf16Code     = 0;
inline constexpr int kQuantizedK8I4Code     = 84;
inline constexpr int kQuantizedRk4V4Code    = 44;
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr int kv_key_bits(int q) {
    return q == kQuantizedK8I4Code ? 8 : (q == kQuantizedRk4V4Code ? 4 : q);
}
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr int kv_value_bits(int q) { return q == kQuantizedK8I4Code || q == kQuantizedRk4V4Code ? 4 : q; }
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool kv_rotates_keys(int q) { return q == kQuantizedRk4V4Code; }

template <bool Writable>
struct Bf16KvCacheView {
    using Key   = std::conditional_t<Writable, __nv_bfloat16, const __nv_bfloat16>;
    // V is pure BF16 in the cache (this fork's KV-plane typing), not upstream's FP16 V. The
    // quantized planes below hold the codes when quant_bits != 0; keys/values then alias the
    // same device buffers and fused BF16 append writes are disabled.
    using Value = std::conditional_t<Writable, __nv_bfloat16, const __nv_bfloat16>;
    Key* keys;
    Value* values;
    const std::int8_t* k_codes    = nullptr;
    const std::int8_t* v_codes    = nullptr;
    const __half* k_scales        = nullptr;
    const __half* v_scales        = nullptr;
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    int table_stride;
    int head_dim;
    int kv_heads;
    int quant_bits = 0; // 0: BF16 storage, 84: k8i4, 44: rk4v4
};

using Bf16KvReadView = Bf16KvCacheView<false>;

template <bool Writable>
Bf16KvCacheView<Writable> bf16_kv_cache_view(const PagedKVBatchLayerView& cache,
                                             const Tensor* valid = nullptr,
                                             const Tensor* rows  = nullptr) {
    const bool quantized =
        cache.storage == KvCacheStorage::Int8KeyInt4Value ||
        cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
    const int code = cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value
                         ? kQuantizedRk4V4Code
                         : (cache.storage == KvCacheStorage::Int8KeyInt4Value ? kQuantizedK8I4Code
                                                                               : kQuantizedBf16Code);
    return {static_cast<typename Bf16KvCacheView<Writable>::Key*>(cache.k_pages.data),
            static_cast<typename Bf16KvCacheView<Writable>::Value*>(cache.v_pages.data),
            quantized ? static_cast<const std::int8_t*>(cache.k_pages.data) : nullptr,
            quantized ? static_cast<const std::int8_t*>(cache.v_pages.data) : nullptr,
            quantized ? static_cast<const __half*>(cache.k_scale_pages.data) : nullptr,
            quantized ? static_cast<const __half*>(cache.v_scale_pages.data) : nullptr,
            static_cast<const std::int32_t*>(cache.block_tables.data),
            valid ? static_cast<const std::int32_t*>(valid->data) : nullptr,
            rows ? static_cast<const std::int32_t*>(rows->data) : nullptr,
            cache.block_tables.ne[0],
            cache.head_dim,
            cache.num_kv_heads,
            code};
}

} // namespace ninfer::ops::detail
