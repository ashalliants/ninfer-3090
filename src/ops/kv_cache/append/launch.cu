#include "ops/kv_cache/append/launch.h"

#include "core/device.h"
#include "ninfer/kv_format.h"
#include "ops/common/math.h"
#include "ops/kv_cache/append/kernel.cuh"
#include "ops/kv_cache/plane_types.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kBlock = 256;

bool is_d256_geometry(const Tensor& k) {
    return k.ne[0] == KVCacheAppendD256Kv4::kHeadDim &&
           (k.ne[1] == KVCacheAppendD256Kv2::KVHeads || k.ne[1] == KVCacheAppendD256Kv4::KVHeads);
}

bool is_d128_kv2_geometry(const Tensor& k) {
    return k.ne[0] == KVCacheAppendD128Kv2::kHeadDim && k.ne[1] == KVCacheAppendD128Kv2::KVHeads;
}

bool is_d128_kv8_geometry(const Tensor& k) {
    return k.ne[0] == KVCacheAppendD128Kv8::kHeadDim && k.ne[1] == KVCacheAppendD128Kv8::KVHeads;
}

void require_supported_geometry(const Tensor& k, KvCacheStorage storage, const char* message) {
    if (is_d256_geometry(k)) return;
    if (is_d128_kv8_geometry(k) && storage == KvCacheStorage::BFloat16) return;
    if (is_d128_kv2_geometry(k) &&
        (storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Int8KeyInt4Value ||
         storage == KvCacheStorage::RotatedLloyd4KeyInt4Value))
        return;
    throw std::invalid_argument(message);
}

template <typename Geometry, typename CacheView, typename Metadata, bool MultiBatch = false>
void launch_full(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                 Metadata metadata, cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k.ne[2]);
    Tensor& cache_k   = cache.k_pages;
    Tensor& cache_v   = cache.v_pages;
    if constexpr (Geometry::kHeadDim != kKVCacheAppendFullHeadDim) {
        if (cache.storage != KvCacheStorage::BFloat16 &&
            cache.storage != KvCacheStorage::Int8KeyInt4Value &&
            cache.storage != KvCacheStorage::RotatedLloyd4KeyInt4Value)
            throw std::invalid_argument("kv_cache_append: D128 caches are BF16, k8i4 or rk4v4 only");
    } else if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        Tensor& cache_k_scale = cache.k_scale_pages;
        Tensor& cache_v_scale = cache.v_scale_pages;
        if (tokens >= 128 && Geometry::KVHeads == 2) {
            constexpr int TokensPerTile = 8;
            const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
            const dim3 fill_grid(static_cast<unsigned>(max_tiles),
                                 static_cast<unsigned>(Geometry::KVHeads));
            kv_cache_append_full_fp8_page_kernel<Geometry, Metadata>
                <<<fill_grid, kBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::uint8_t*>(cache_k.data),
                    static_cast<std::uint8_t*>(cache_v.data),
                    static_cast<__half*>(cache_k_scale.data),
                    static_cast<__half*>(cache_v_scale.data), tokens);
        } else {
            constexpr int FillWarps       = kBlock / 32;
            const std::int64_t fill_units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
            const int fill_grid =
                static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(FillWarps)));
            kv_cache_append_full_fp8_kernel<Geometry, Metadata><<<fill_grid, kBlock, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data),
                static_cast<const std::int32_t*>(positions.data), metadata,
                static_cast<std::uint8_t*>(cache_k.data), static_cast<std::uint8_t*>(cache_v.data),
                static_cast<__half*>(cache_k_scale.data), static_cast<__half*>(cache_v_scale.data),
                tokens);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if constexpr (Geometry::kHeadDim == kKVCacheAppendFullHeadDim) {
        if (is_int8_family_kv_format(cache.storage)) {
            Tensor& cache_k_scale = cache.k_scale_pages;
            Tensor& cache_v_scale = cache.v_scale_pages;
            // A U8 value plane is the packed signed int4 coding (rk8v4, rk4v4); a U8 key plane is the
            // rk4v4 Lloyd-Max coding. Otherwise the plane is plain INT8.
            const bool packed_values = cache.v_pages.dtype == DType::U8;
            const bool packed_keys   = cache.k_pages.dtype == DType::U8;
            const auto issue         = [&]<bool PackedValues, bool PackedKeys>() {
                if (tokens >= 128 && Geometry::KVHeads == 2) {
                    constexpr int TokensPerTile = 8;
                    const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
                    const dim3 fill_grid(static_cast<unsigned>(max_tiles),
                                         static_cast<unsigned>(Geometry::KVHeads));
                    kv_cache_append_full_i8_page_kernel<Geometry, Metadata, PackedValues, PackedKeys>
                        <<<fill_grid, kBlock, 0, stream>>>(
                            static_cast<const __nv_bfloat16*>(k.data),
                            static_cast<const __nv_bfloat16*>(v.data),
                            static_cast<const std::int32_t*>(positions.data), metadata,
                            static_cast<std::int8_t*>(cache_k.data),
                            static_cast<std::int8_t*>(cache_v.data),
                            static_cast<__half*>(cache_k_scale.data),
                            static_cast<__half*>(cache_v_scale.data), tokens);
                } else {
                    constexpr int FillWarps = kBlock / 32;
                    const std::int64_t fill_units =
                        static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
                    const int fill_grid =
                        static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(FillWarps)));
                    kv_cache_append_full_i8_kernel<Geometry, Metadata, PackedValues, PackedKeys>
                        <<<fill_grid, kBlock, 0, stream>>>(
                            static_cast<const __nv_bfloat16*>(k.data),
                            static_cast<const __nv_bfloat16*>(v.data),
                            static_cast<const std::int32_t*>(positions.data), metadata,
                            static_cast<std::int8_t*>(cache_k.data),
                            static_cast<std::int8_t*>(cache_v.data),
                            static_cast<__half*>(cache_k_scale.data),
                            static_cast<__half*>(cache_v_scale.data), tokens);
                }
            };
            if (packed_keys) {
                issue.template operator()<true, true>();
            } else if (packed_values) {
                issue.template operator()<true, false>();
            } else {
                issue.template operator()<false, false>();
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    if constexpr (Geometry::kHeadDim == 128 && Geometry::KVHeads == 2) {
        if (cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value) {
            constexpr int Warps      = kBlock / 32;
            const std::int64_t units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
            const dim3 grid(static_cast<unsigned>(div_up(units, static_cast<std::int64_t>(Warps))), 1,
                            MultiBatch ? static_cast<unsigned>(k.ne[3]) : 1U);
            assert_kv_planes<KvCacheStorage::RotatedLloyd4KeyInt4Value,
                             KvKeyCodeT<KvCacheStorage::RotatedLloyd4KeyInt4Value>,
                             KvValueCodeT<KvCacheStorage::RotatedLloyd4KeyInt4Value>,
                             KvKeyScaleT<KvCacheStorage::RotatedLloyd4KeyInt4Value>,
                             KvValueScaleT<KvCacheStorage::RotatedLloyd4KeyInt4Value>>();
            kv_cache_append_full_rk4v4_d128_kernel<Geometry, Metadata, MultiBatch>
                <<<grid, kBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::uint8_t*>(cache_k.data),
                    static_cast<std::uint8_t*>(cache_v.data),
                    static_cast<__half*>(cache.k_scale_pages.data),
                    static_cast<__half*>(cache.v_scale_pages.data), tokens);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (cache.storage == KvCacheStorage::Int8KeyInt4Value) {
            constexpr int Warps = kBlock / 32;
            const std::int64_t units =
                static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
            const dim3 grid(static_cast<unsigned>(div_up(units, static_cast<std::int64_t>(Warps))),
                            1, MultiBatch ? static_cast<unsigned>(k.ne[3]) : 1U);
            kv_cache_append_full_k8i4_kernel<Geometry, Metadata, MultiBatch>
                <<<grid, kBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::int8_t*>(cache_k.data),
                    static_cast<std::uint8_t*>(cache_v.data),
                    static_cast<__half*>(cache.k_scale_pages.data),
                    static_cast<__half*>(cache.v_scale_pages.data), tokens);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    constexpr int Block         = Geometry::KVHeads == 2 ? 96 : 128;
    constexpr int VecElems      = 8;
    const std::int64_t elements = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                                  (Geometry::kHeadDim / VecElems);
    const int fill_grid = static_cast<int>(div_up(elements, static_cast<std::int64_t>(Block)));
    using CacheKey   = KvKeyCodeT<KvCacheStorage::BFloat16>;
    using CacheValue = KvValueCodeT<KvCacheStorage::BFloat16>;
    assert_kv_code_planes<KvCacheStorage::BFloat16, CacheKey, CacheValue>();
    kv_cache_append_full_bf16_kernel<Geometry, Metadata><<<fill_grid, Block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data), metadata,
        static_cast<CacheKey*>(cache_k.data), static_cast<CacheValue*>(cache_v.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}

void validate_plan(const Tensor& k, const KVCacheAppendPrefixPlan& plan) {
    if (plan.tokens != k.ne[2] || plan.min_count < 0 || plan.max_count < plan.min_count ||
        plan.max_count > plan.tokens) {
        throw std::invalid_argument("kv_cache_append_prefix: inconsistent plan");
    }
}

void launch_paged(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& counts,
                  const Tensor& table_rows, PagedKVBatchLayerView cache,
                  const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    validate_plan(k, plan);
    if (plan.max_count == 0) return;
    assert_kv_code_planes<KvCacheStorage::BFloat16, KvKeyCodeT<KvCacheStorage::BFloat16>,
                          KvValueCodeT<KvCacheStorage::BFloat16>>();
    auto* cache_k       = static_cast<KvKeyCodeT<KvCacheStorage::BFloat16>*>(cache.k_pages.data);
    auto* cache_v       = static_cast<KvValueCodeT<KvCacheStorage::BFloat16>*>(cache.v_pages.data);
    const auto* input_k = static_cast<const __nv_bfloat16*>(k.data);
    const auto* input_v = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos     = static_cast<const std::int32_t*>(positions.data);
    const auto* count   = static_cast<const std::int32_t*>(counts.data);
    const auto* rows    = static_cast<const std::int32_t*>(table_rows.data);
    const auto* tables  = static_cast<const std::int32_t*>(cache.block_tables.data);

    const auto launch = [&]<int Heads>() {
        constexpr int TokensPerBlock = kBlock / (Heads * 8);
        const dim3 grid(1 + (plan.max_count - 1) / TokensPerBlock, k.ne[3], 1);
        kv_cache_append_prefix_paged_kernel<Heads><<<grid, kBlock, 0, stream>>>(
            input_k, input_v, pos, count, rows, cache_k, cache_v, tables, cache.k_pages.ne[2],
            cache.block_tables.ne[0], plan.min_count, plan.max_count, plan.tokens);
    };
    if (cache.num_kv_heads == 2) launch.template operator()<2>();
    else launch.template operator()<8>();
    CUDA_CHECK(cudaGetLastError());
}

template <int Capacity>
void launch_cyclic_profile(const Tensor& k, const Tensor& v, const Tensor& positions,
                           const Tensor& counts, const Tensor& lanes, CyclicKVCacheLayerView cache,
                           const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    if (plan.max_count == 0) return;
    auto* cache_k       = static_cast<__nv_bfloat16*>(cache.k.data);
    auto* cache_v       = static_cast<__nv_bfloat16*>(cache.v.data);
    const auto* input_k = static_cast<const __nv_bfloat16*>(k.data);
    const auto* input_v = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos     = static_cast<const std::int32_t*>(positions.data);
    const auto* count   = static_cast<const std::int32_t*>(counts.data);
    const auto* lane    = static_cast<const std::int32_t*>(lanes.data);
    const int padded    = static_cast<int>(cache.padded_capacity);

    const auto launch = [&]<int Threads>() {
        constexpr int UnitsPerToken = 128;
        const dim3 grid((plan.max_count * UnitsPerToken + Threads - 1) / Threads, k.ne[3], 1);
        kv_cache_append_prefix_cyclic_kernel<Capacity, Threads>
            <<<grid, Threads, 0, stream>>>(input_k, input_v, pos, count, lane, cache_k, cache_v,
                                           plan.min_count, plan.max_count, plan.tokens, padded);
        CUDA_CHECK(cudaGetLastError());
    };
    // A half-token per CTA exposes enough independent copies for decode prefixes. At
    // larger envelopes, one token per CTA reduces scheduling cost without serializing copies.
    if (plan.max_count * k.ne[3] <= 128)
        launch.template operator()<64>();
    else
        launch.template operator()<128>();
}

void launch_cyclic(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& counts,
                   const Tensor& lanes, CyclicKVCacheLayerView cache,
                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    validate_plan(k, plan);
    switch (cache.capacity) {
    case 2048:
        launch_cyclic_profile<2048>(k, v, positions, counts, lanes, cache, plan, stream);
        return;
    case 4096:
        launch_cyclic_profile<4096>(k, v, positions, counts, lanes, cache, plan, stream);
        return;
    default:
        throw std::invalid_argument("kv_cache_append_prefix: unsupported cyclic capacity");
    }
}

} // namespace

void kv_cache_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                            PagedKVLayerView cache, cudaStream_t stream) {
    require_supported_geometry(k, cache.storage,
                               "kv_cache_append_launch: unsupported KV append geometry");
    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        kv_cache_append_k8v4_launch(k, v, positions, cache, stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        kv_cache_append_nvfp4_launch(k, v, positions, cache, stream);
        return;
    }
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    if (is_d128_kv2_geometry(k)) {
        launch_full<KVCacheAppendD128Kv2>(k, v, positions, cache, metadata, stream);
        return;
    }
    if (is_d128_kv8_geometry(k)) {
        launch_full<KVCacheAppendD128Kv8>(k, v, positions, cache, metadata, stream);
        return;
    }
    if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
        launch_full<KVCacheAppendD256Kv4>(k, v, positions, cache, metadata, stream);
        return;
    }
    launch_full<KVCacheAppendD256Kv2>(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  const Tensor& valid_columns, const Tensor& table_rows,
                                  PagedKVBatchLayerView cache, cudaStream_t stream) {
    require_supported_geometry(k, cache.storage,
                               "kv_cache_append_batch_launch: unsupported KV append geometry");
    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        kv_cache_append_k8v4_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                          stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        kv_cache_append_nvfp4_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                           stream);
        return;
    }
    const auto launch = [&]<bool Masked>() {
        const PagedKVBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
        };
        if (is_d128_kv8_geometry(k)) {
            launch_full<KVCacheAppendD128Kv8>(k, v, positions, cache, metadata, stream);
            return;
        }
        if (cache.storage == KvCacheStorage::Fp8E4M3Row256 && k.ne[3] > 1) {
            const auto append = [&]<class Geometry>() {
                const dim3 grid(div_up(k.ne[2] * Geometry::KVHeads, 8), 1, k.ne[3]);
                kv_cache_append_full_fp8_batch_kernel<Geometry, Masked>
                    <<<grid, kBlock, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(k.data),
                        static_cast<const __nv_bfloat16*>(v.data),
                        static_cast<const std::int32_t*>(positions.data), metadata,
                        static_cast<std::uint8_t*>(cache.k_pages.data),
                        static_cast<std::uint8_t*>(cache.v_pages.data),
                        static_cast<__half*>(cache.k_scale_pages.data),
                        static_cast<__half*>(cache.v_scale_pages.data), k.ne[2]);
            };
            if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads)
                append.template operator()<KVCacheAppendD256Kv4>();
            else
                append.template operator()<KVCacheAppendD256Kv2>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (cache.storage == KvCacheStorage::Int8Group64 && k.ne[3] > 1) {
            const auto append = [&]<class Geometry>() {
                const dim3 grid(div_up(k.ne[2] * Geometry::KVHeads, 8), 1, k.ne[3]);
                // Plain INT8 codes only (PackedValues = PackedKeys = false); MultiBatch = true.
                kv_cache_append_full_i8_kernel<Geometry, PagedKVBatchMetadata<Masked>, false, false,
                                               true>
                    <<<grid, kBlock, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(k.data),
                        static_cast<const __nv_bfloat16*>(v.data),
                        static_cast<const std::int32_t*>(positions.data), metadata,
                        static_cast<std::int8_t*>(cache.k_pages.data),
                        static_cast<std::int8_t*>(cache.v_pages.data),
                        static_cast<__half*>(cache.k_scale_pages.data),
                        static_cast<__half*>(cache.v_scale_pages.data), k.ne[2]);
            };
            if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads)
                append.template operator()<KVCacheAppendD256Kv4>();
            else
                append.template operator()<KVCacheAppendD256Kv2>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (is_d128_kv2_geometry(k)) {
            if (k.ne[3] > 1)
                launch_full<KVCacheAppendD128Kv2, PagedKVBatchLayerView,
                            PagedKVBatchMetadata<Masked>, true>(k, v, positions, cache, metadata,
                                                               stream);
            else
                launch_full<KVCacheAppendD128Kv2>(k, v, positions, cache, metadata, stream);
            return;
        }
        if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
            launch_full<KVCacheAppendD256Kv4>(k, v, positions, cache, metadata, stream);
            return;
        }
        launch_full<KVCacheAppendD256Kv2>(k, v, positions, cache, metadata, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

KVCacheAppendPrefixPlan
kv_cache_append_prefix_resolve_plan(std::int32_t tokens,
                                    KVCacheAppendPrefixExecutionEnvelope envelope) {
    if (tokens < 1) {
        throw std::invalid_argument("kv_cache_append_prefix plan: T must be positive");
    }
    if (envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument("kv_cache_append_prefix plan: invalid execution envelope");
    }
    return {
        .tokens    = tokens,
        .min_count = static_cast<std::int32_t>(envelope.min_count),
        .max_count = static_cast<std::int32_t>(envelope.max_count),
    };
}

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& table_rows,
                                   PagedKVBatchLayerView cache, const KVCacheAppendPrefixPlan& plan,
                                   cudaStream_t stream) {
    launch_paged(k, v, positions, counts, table_rows, cache, plan, stream);
}

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& lanes,
                                   CyclicKVCacheLayerView cache,
                                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    launch_cyclic(k, v, positions, counts, lanes, cache, plan, stream);
}

} // namespace ninfer::ops::detail
