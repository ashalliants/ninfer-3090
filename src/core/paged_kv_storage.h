#pragma once

#include "core/dtype.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer {

inline constexpr std::int32_t kD256KVCacheHeadDim = 256;

/** Physical data/scale planes for one K or V vector. */
struct PagedKVVectorLayout {
    DType data_dtype                  = DType::BF16;
    std::int32_t data_leading_extent  = 0;
    DType scale_dtype                 = DType::U8;
    std::int32_t scale_leading_extent = 0;

    [[nodiscard]] constexpr bool has_scale() const noexcept { return scale_leading_extent != 0; }

    [[nodiscard]] constexpr std::size_t data_bytes() const {
        return static_cast<std::size_t>(data_leading_extent) * dtype_size(data_dtype);
    }
    [[nodiscard]] constexpr std::size_t scale_bytes() const {
        return static_cast<std::size_t>(scale_leading_extent) * dtype_size(scale_dtype);
    }
    [[nodiscard]] constexpr std::size_t physical_bytes() const { return data_bytes() + scale_bytes(); }

    friend bool operator==(const PagedKVVectorLayout&, const PagedKVVectorLayout&) = default;
};

// The codings several formats share, at any head width that is a whole number of their scale groups. Which
// formats and widths a paged cache stores is paged_kv_storage_layout's answer, not theirs; Inkling-2's
// global rings (ninfer/ops/relative_bias_attention.h) size their rows from them too.

/** One INT8 code per dimension, one FP16 scale per 64 dimensions. */
[[nodiscard]] constexpr PagedKVVectorLayout kv_int8_g64_vector(std::int32_t head_dim) noexcept {
    return {DType::I8, head_dim, DType::FP16, head_dim / 64};
}

/** Two 4-bit Lloyd-Max indices per byte, low nibble first, one FP16 scale per 64 dimensions. */
[[nodiscard]] constexpr PagedKVVectorLayout kv_lloyd4_g64_vector(std::int32_t head_dim) noexcept {
    return {DType::U8, head_dim / 2, DType::FP16, head_dim / 64};
}

/** Two signed 4-bit codes per byte, low nibble first, one FP16 scale per 32 dimensions. */
[[nodiscard]] constexpr PagedKVVectorLayout kv_int4_g32_vector(std::int32_t head_dim) noexcept {
    return {DType::U8, head_dim / 2, DType::FP16, head_dim / 32};
}

/** One E4M3 byte per dimension, one FP16 scale per vector. */
[[nodiscard]] constexpr PagedKVVectorLayout kv_fp8_row_vector(std::int32_t head_dim) noexcept {
    return {DType::FP8_E4M3FN, head_dim, DType::FP16, 1};
}

/** Two E2M1 codes per byte, low nibble first, one raw E4M3 scale byte per 16 dimensions. */
[[nodiscard]] constexpr PagedKVVectorLayout kv_nvfp4_g16_vector(std::int32_t head_dim) noexcept {
    return {DType::U8, head_dim / 2, DType::U8, head_dim / 16};
}

/** Resolved physical plane schema for one paged K/V layer. */
struct PagedKVStorageLayout {
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    std::int32_t head_dim  = 0;
    PagedKVVectorLayout key;
    PagedKVVectorLayout value;

    // Every quantized format scales both vectors; BF16 scales neither.
    [[nodiscard]] constexpr bool has_scales() const noexcept {
        return key.has_scale() && value.has_scale();
    }

    [[nodiscard]] constexpr std::size_t planes_per_layer() const noexcept {
        return 2ULL + static_cast<std::size_t>(key.has_scale()) +
               static_cast<std::size_t>(value.has_scale());
    }

    [[nodiscard]] constexpr std::size_t logical_vector_bytes() const noexcept {
        return static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t);
    }

    [[nodiscard]] constexpr std::size_t logical_bytes_per_token_head() const noexcept {
        return 2ULL * logical_vector_bytes();
    }

    [[nodiscard]] constexpr std::size_t physical_bytes_per_token_head() const {
        return key.physical_bytes() + value.physical_bytes();
    }

    friend bool operator==(const PagedKVStorageLayout&, const PagedKVStorageLayout&) = default;
};

/**
 * The physical planes of every KV-cache format at every head width a paged cache stores it at: the one table.
 * Throws std::invalid_argument on any other pair (in a constant expression, a compile error).
 */
[[nodiscard]] constexpr PagedKVStorageLayout paged_kv_storage_layout(KvCacheStorage storage,
                                                                     std::int32_t head_dim) {
    if (head_dim <= 0) { throw std::invalid_argument("KV-cache head dimension must be positive"); }

    const bool d256 = head_dim == kD256KVCacheHeadDim;
    switch (storage) {
    case KvCacheStorage::BFloat16: {
        // V is BF16 like K: upstream stores it as FP16, which is byte-compatible and decodes wrongly.
        const PagedKVVectorLayout vector{DType::BF16, head_dim, DType::U8, 0};
        return {storage, head_dim, vector, vector};
    }
    case KvCacheStorage::Int8Group64:
        if (d256) {
            return {storage, head_dim, kv_int8_g64_vector(head_dim), kv_int8_g64_vector(head_dim)};
        }
        break;
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        // rk8v4 (this fork only): Int8Group64's rotated INT8 keys, int4 values.
        if (d256) {
            return {storage, head_dim, kv_int8_g64_vector(head_dim), kv_int4_g32_vector(head_dim)};
        }
        break;
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        if (d256 || head_dim == 128) {
            return {storage, head_dim, kv_lloyd4_g64_vector(head_dim), kv_int4_g32_vector(head_dim)};
        }
        break;
    case KvCacheStorage::Int8KeyInt4Value:
        // k8i4 (D128 only): keys are not rotated, values are stored in the normalized-Hadamard basis.
        // Kernel support is the [128,32,2] profile.
        if (head_dim == 128) {
            return {storage, head_dim, kv_int8_g64_vector(head_dim), kv_int4_g32_vector(head_dim)};
        }
        break;
    case KvCacheStorage::Fp8E4M3Row256:
        if (d256) {
            return {storage, head_dim, kv_fp8_row_vector(head_dim), kv_fp8_row_vector(head_dim)};
        }
        break;
    case KvCacheStorage::Nvfp4Group16:
        if (d256) {
            return {storage, head_dim, kv_nvfp4_g16_vector(head_dim), kv_nvfp4_g16_vector(head_dim)};
        }
        break;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        if (d256) {
            return {storage, head_dim, kv_fp8_row_vector(head_dim), kv_nvfp4_g16_vector(head_dim)};
        }
        break;
    }
    throw std::invalid_argument("unsupported paged KV-cache storage geometry");
}

} // namespace ninfer
