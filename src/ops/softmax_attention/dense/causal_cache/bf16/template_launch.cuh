#pragma once

#include "ops/common/smem_limit.h"
#include "core/device.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/grouped_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tiled_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/merge.cuh"
#if defined(NINFER_SM70)
#include "ops/softmax_attention/dense/causal_cache/bf16/k8i4_decode_sm70.cuh"
#endif
#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {

template <class Geometry, bool Writable>
void validate_bf16_kv_operands(const CausalAttentionOperands& p,
                               const Bf16KvCacheView<Writable>& cache) {
    const auto aligned = [](const void* pointer) {
        return pointer && reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
    };
    if (p.head_dim != Geometry::kHeadDim || cache.head_dim != Geometry::kHeadDim ||
        p.query_heads != Geometry::QHeads || cache.kv_heads != Geometry::KVHeads || !aligned(p.q) ||
        !aligned(p.out) || !aligned(cache.keys) || !aligned(cache.values) || !p.positions ||
        !cache.tables || p.width <= 0 || p.batch < 1 || p.batch > 65535 ||
        cache.table_stride <= 0 || p.visible_capacity <= 0 ||
        static_cast<std::int64_t>(p.visible_capacity) >
            static_cast<std::int64_t>(cache.table_stride) * kPagedKVPageSize ||
        (cache.valid_columns && !cache.table_rows))
        throw std::invalid_argument("BF16 KV template operands do not match its geometry/layout");
}

template <int Bytes, auto Kernel>
int bf16_kv_dynamic_shared() {
    static_assert(Bytes <= kMaxDynamicSharedBytes);
    if constexpr (Bytes > 48 * 1024) {
        configure_cuda_device_once([] {
            return cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes);
        });
    }
    return Bytes;
}

template <class G, class S, bool MultiBatch, bool Masked, bool Windowed, bool Writable,
          class Input, int Quantized, class Partition>
void launch_bf16_kv_grouped_mma(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                                Input input, Partition partition, CausalPartialView partials,
                                const unsigned long long* tree_masks, cudaStream_t stream) {
    static_assert(Writable == Input::writes_cache);
    // The quantized (k8i4) grouped route is registered only for [128,32,2], entered cached
    // (the standalone append kernel quantized the new rows first).
    if constexpr (Quantized != 0) {
        static_assert(G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2,
                      "the quantized grouped route is [128,32,2] only");
        if (Input::writes_cache || cache.quant_bits != Quantized)
            throw std::invalid_argument("BF16 grouped attention: quantized launch needs a cached k8i4 view");
    } else if (cache.quant_bits != 0) {
        throw std::invalid_argument("BF16 grouped attention: k8i4 view needs the quantized launch");
    }
    validate_bf16_kv_operands<G>(p, cache);
    if ((S::kFixedWidth && p.width != S::kFixedWidth) || partition.capacity < 1 ||
        partition.capacity > 256 || partition.normal_target < 1 || partition.long_target < 1 ||
        partition.key_rows != S::kKeyRows || partition.sliding_window < 0 ||
        Windowed != (partition.sliding_window > 0) ||
        partition.live(partition.max_range(p.visible_capacity, p.width)).splits >
            partition.capacity ||
        !partials.acc ||
        !partials.maximum || !partials.sum || MultiBatch != (p.batch > 1) ||
        Masked != (cache.valid_columns != nullptr))
        throw std::invalid_argument("BF16 grouped attention: invalid partition or metadata");
    if constexpr (Input::writes_cache) {
        if (!input.k || !input.v) throw std::invalid_argument("BF16 grouped append requires K/V");
    }
#if defined(NINFER_SM70)
    if constexpr (std::is_same_v<Partition, K8i4DecodePartition>) {
        constexpr int warps = 4;
        constexpr int heads = 2;
        const dim3 grid(G::QHeads / heads, std::min(40, partition.capacity), p.width);
        k8i4_decode_sm70<warps, heads><<<grid, warps * 32, 0, stream>>>(
            p, cache, partition, partials);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    {
        constexpr auto kernel =
            bf16_kv_grouped_mma_kernel<G, S, MultiBatch, Masked, Input, Windowed, Quantized>;
        using KernelStorage = std::conditional_t<Quantized == kQuantizedRk4V4Code,
                                                 Bf16KvGroupedQuantizedStorage<G, S>,
                                                 Bf16KvGroupedStorage<G, S>>;
        constexpr int bytes = sizeof(KernelStorage);
        int dynamic         = 0;
        if constexpr (bytes > 48 * 1024) dynamic = bf16_kv_dynamic_shared<bytes, kernel>();
        const dim3 grid(G::KVHeads * div_up(p.width * G::GroupSize, S::kQueryRows),
                        partition.capacity, p.batch);
        kernel<<<grid, S::kThreads, dynamic, stream>>>(
            p.q, input, p.positions, cache.keys, cache.values, cache.k_codes, cache.v_codes,
            cache.k_scales, cache.v_scales, cache.tables, cache.valid_columns, cache.table_rows,
            cache.table_stride, p.width, p.scale, partition, partials, tree_masks);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G, class S, bool MultiBatch, bool Masked, bool RotatedValues, bool Writable,
          class Partition>
void launch_bf16_kv_merge(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                          Partition partition, CausalPartialView partials,
                          cudaStream_t stream) {
    if (partition.capacity > S::kThreads)
        throw std::invalid_argument("BF16 merge capacity exceeds the reduction block");
    const dim3 grid(G::QHeads, div_up(G::kHeadDim, S::kDChunk), p.width * p.batch);
    bf16_kv_merge_kernel<G, S, MultiBatch, Masked, RotatedValues><<<grid, S::kThreads, 0, stream>>>(
        partials.acc, partials.maximum, partials.sum, p.positions, cache.valid_columns, p.width,
        p.batch, partition, p.out);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class Schedule, bool Windowed, int Quantized = 0, int HeadGroup = 1>
void launch_bf16_kv_tiled_mma(const CausalAttentionOperands& p, Bf16KvReadView cache,
                              int sliding_window, cudaStream_t stream) {
    static_assert(HeadGroup >= 1 && Geometry::QHeads % HeadGroup == 0 &&
                  Geometry::GroupSize % HeadGroup == 0,
                  "tiled attention: HeadGroup must divide query heads and KV group size");
    if constexpr (Quantized != 0) {
        static_assert(Geometry::kHeadDim == 128 && Geometry::QHeads == 32 && Geometry::KVHeads == 2,
                      "the quantized tiled route is [128,32,2] only");
        if (cache.quant_bits != Quantized)
            throw std::invalid_argument(
                "BF16 tiled attention: quantized launch needs a matching cache view");
    } else if (cache.quant_bits != 0) {
        throw std::invalid_argument("BF16 tiled attention: quantized view needs the quantized launch");
    }
    validate_bf16_kv_operands<Geometry>(p, cache);
    if (p.batch != 1)
        throw std::invalid_argument("BF16 tiled attention requires a complete single-row query");
    if (sliding_window < 0 || Windowed != (sliding_window > 0))
        throw std::invalid_argument("BF16 tiled attention: window does not match its instance");
    const auto launch = [&]<class Metadata>(Metadata metadata) {
        constexpr auto kernel =
            bf16_kv_tiled_mma_kernel<Geometry, Schedule, Metadata, Windowed, Quantized, HeadGroup>;
        const int bytes =
            bf16_kv_dynamic_shared<bf16_kv_tiled_shared_bytes<Geometry, Schedule>, kernel>();
        const dim3 grid(div_up(p.width, Schedule::kQueryRows / HeadGroup),
                        Geometry::QHeads / HeadGroup);
        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(
            p.q, cache.keys, cache.values, cache.k_codes, cache.v_codes, cache.k_scales,
            cache.v_scales, metadata, p.positions, p.scale, p.out, p.width, sliding_window);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (Quantized == kQuantizedK8I4Code) {
            constexpr int rows = 2;
            hadamard_d128_rows_kernel<<<div_up(p.width * Geometry::QHeads, rows), rows * 128, 0,
                                        stream>>>(p.out);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    if (!cache.table_rows) {
        launch(PagedKVDirectMetadata{cache.tables});
    } else if (cache.valid_columns) {
        launch(PagedKVBatchMetadata<true>{cache.tables, cache.valid_columns, cache.table_rows,
                                          cache.table_stride});
    } else {
        launch(PagedKVBatchMetadata<false>{cache.tables, nullptr, cache.table_rows,
                                           cache.table_stride});
    }
}

} // namespace ninfer::ops::detail
