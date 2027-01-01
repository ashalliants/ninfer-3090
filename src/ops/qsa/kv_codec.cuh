#pragma once

// The KV-cache formats the QSA attention kernels read (attention_split.cu, attention_wide.cu).
//
// Every one is of the INT8 family: a key reaches QK as Hadamard-prepared INT8 codes with one FP16 scale per 64
// dimensions, a value reaches PV as small integer codes with one FP16 scale per group. The packed planes hold two
// 4-bit codes a byte, low nibble first (ops/kv_cache/int8_g64_codec.cuh); a tile is staged packed and expands in
// registers on its way into the tensor cores. A 16-byte chunk, the unit of cp.async and ldmatrix, holds 16
// dimensions of an INT8 plane and 32 of a packed one.

#include "core/paged_kv_storage.h"
#include "ops/common/memory.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/qsa/launch.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

template <KvCacheStorage S>
struct QsaKvCodec {
    static_assert(qsa_kv_storage_registered(S), "not a cache format of the QSA attention");

    static constexpr PagedKVStorageLayout kLayout = paged_kv_storage_layout(S, kQsaHeadDim);

    static constexpr bool kPackedKeys   = kLayout.key.data_dtype == DType::U8;
    static constexpr bool kPackedValues = kLayout.value.data_dtype == DType::U8;

    static constexpr int kKeyBytes    = kLayout.key.data_leading_extent; // a row of codes
    static constexpr int kValueBytes  = kLayout.value.data_leading_extent;
    static constexpr int kKeyGroups   = kLayout.key.scale_leading_extent; // FP16 scales per row
    static constexpr int kValueGroups = kLayout.value.scale_leading_extent;
    static_assert(kKeyGroups == 4 && kValueGroups == (kPackedValues ? 8 : 4));

    // PV: the dimensions of one 16-bit element of a value row. An MMA takes one of them, so its eight output
    // columns are this many dimensions apart.
    static constexpr int kValueStride = kPackedValues ? 4 : 2;

    // Output dimension of accumulator `i` (of 32) at MMA output column `column` (0..7).
    __host__ __device__ static constexpr int output_dim(int i, int column) {
        return i / kValueStride * (8 * kValueStride) + kValueStride * column + i % kValueStride;
    }
};

// Value code `n` (0..3, in dimension order) of each 16-bit half of `packed`, as an exact FP16 pair. The offset code
// (code + 8) placed at the top of the mantissa of 16.0 is 16 + 8 + code.
__device__ __forceinline__ __half2 qsa_packed_values(unsigned packed, int n) {
    const int shift     = 6 - 4 * n;
    const unsigned bits = shift >= 0 ? packed << shift : packed >> -shift;
    const unsigned raw  = (bits & 0x03C003C0U) ^ 0x4E004E00U;
    return __hsub2(load_vec<__half2>(&raw), __half2half2(__ushort_as_half(0x4E00))); // 24
}

} // namespace ninfer::ops::detail
