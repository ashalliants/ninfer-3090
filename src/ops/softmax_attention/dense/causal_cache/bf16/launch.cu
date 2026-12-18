#include "ops/softmax_attention/dense/causal_cache/bf16/launch.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/template_launch.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/kv_cache/append/launch.h"

namespace ninfer::ops::detail {
namespace {

template <class G, Bf16KvInstance Instance, bool Quantized, bool Writable, class Input>
void grouped(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache, Input input,
             const Bf16KvCausalPlan& plan, CausalPartialView partial, cudaStream_t stream) {
    using S           = typename Bf16KvInstanceTraits<Instance>::Schedule;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_bf16_kv_grouped_mma<G, S, MultiBatch, Masked, Quantized>(p, cache, input,
                                                                       plan.partition, partial,
                                                                       stream);
        launch_bf16_kv_merge<G, Bf16KvMergeSchedule<G::kHeadDim>, MultiBatch, Masked>(
            p, cache, plan.partition, partial, stream);
    };
    if (p.batch == 1) {
        if (cache.valid_columns)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    } else {
        if (cache.valid_columns)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    }
}

template <class G, bool Quantized, bool Writable, class Input>
void grouped_instance(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                      Input input, const Bf16KvCausalPlan& plan, CausalPartialView partial,
                      cudaStream_t stream) {
    switch (plan.instance) {
    case Bf16KvInstance::GroupedDecode:
        return grouped<G, Bf16KvInstance::GroupedDecode, Quantized>(p, cache, input, plan, partial, stream);
    case Bf16KvInstance::Grouped32:
        return grouped<G, Bf16KvInstance::Grouped32, Quantized>(p, cache, input, plan, partial, stream);
    case Bf16KvInstance::Grouped64:
        return grouped<G, Bf16KvInstance::Grouped64, Quantized>(p, cache, input, plan, partial, stream);
    default:
        throw std::logic_error("BF16 grouped launch received a tiled plan");
    }
}

void tiled(const CausalAttentionOperands& p, Bf16KvReadView cache, const Bf16KvCausalPlan& plan,
           cudaStream_t stream) {
    const bool quantized = cache.k_codes != nullptr;
    const auto invoke = [&]<class G>() {
        const auto launch = [&]<bool Quantized>() {
            if (plan.instance == Bf16KvInstance::Tiled128)
                launch_bf16_kv_tiled_mma<
                    G, typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled128>::Schedule,
                    Quantized>(p, cache, stream);
            else
                launch_bf16_kv_tiled_mma<
                    G, typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled64>::Schedule,
                    Quantized>(p, cache, stream);
        };
        if (quantized) launch.template operator()<true>();
        else launch.template operator()<false>();
    };
    if (p.query_heads == 48)
        invoke.template operator()<CausalD128H48Kv8>();
    else if (p.query_heads == 24)
        invoke.template operator()<CausalD256H24Kv4>();
    else
        invoke.template operator()<CausalD256H16Kv2>();
}

template <class Input>
void execute_grouped(const Tensor& q, Input input, const Tensor& positions, float scale,
                     PagedKVBatchLayerView cache, const Tensor* valid, const Tensor* rows,
                     const Bf16KvCausalPlan& plan, WorkspaceArena& workspace, Tensor& out,
                     cudaStream_t stream) {
    auto scope   = workspace.scope();
    auto storage = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                            plan.partition.capacity, plan.batch);
    const auto p = make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys);
    const auto view    = bf16_kv_cache_view<Input::writes_cache>(cache, valid, rows);
    const auto partial = storage.view();
    const bool quantized = cache.storage == KvCacheStorage::Int8Group64;
    const auto dispatch = [&]<bool Quantized>() {
        if (p.query_heads == 48)
            grouped_instance<CausalD128H48Kv8, Quantized>(p, view, input, plan, partial, stream);
        else if (p.query_heads == 24)
            grouped_instance<CausalD256H24Kv4, Quantized>(p, view, input, plan, partial, stream);
        else
            grouped_instance<CausalD256H16Kv2, Quantized>(p, view, input, plan, partial, stream);
    };
    if (quantized) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();
}
} // namespace


// Int8Group64 append for the D128/Hkv8 geometry: one warp per (token, kv-head) vector. Lanes
// cover 4 dims each; the group-64 amax reduction stays inside each half-warp (xor offsets
// 8/4/2/1 never cross the lane%32 group boundary), matching the tiles' scale layout.
__global__ void i8_kv_append_kernel(const __nv_bfloat16* __restrict__ k,
                                    const __nv_bfloat16* __restrict__ v,
                                    const std::int32_t* __restrict__ positions,
                                    const std::int32_t* __restrict__ valid_columns,
                                    const std::int32_t* __restrict__ tables,
                                    const std::int32_t* __restrict__ table_rows, int table_stride,
                                    int width, std::int8_t* __restrict__ k_codes,
                                    std::int8_t* __restrict__ v_codes,
                                    __half* __restrict__ k_scales,
                                    __half* __restrict__ v_scales) {
    constexpr int D = 128, KVH = 8;
    const int lane  = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int vec   = blockIdx.x * (blockDim.x >> 5) + warp;
    const int batch = blockIdx.y;
    const int total = width * KVH;
    if (vec >= total) return;
    const int token = vec / KVH, head = vec % KVH;
    const int live  = valid_columns ? max(0, min(valid_columns[batch], width)) : width;
    if (token >= live) return;
    const int* table = tables + static_cast<std::int64_t>(table_rows[batch]) * table_stride;
    const int pos    = positions[batch * width + token];
    const int page   = table[pos >> kPagedKVPageShift];
    const int slot   = pos & kPagedKVPageMask;
    const int d0     = lane * 4;
    const auto append_plane = [&](const __nv_bfloat16* src, std::int8_t* codes, __half* scales) {
        const __nv_bfloat16* base = src + d0 + D * (head + KVH * (batch * width + token));
        float x[4];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = __bfloat162float(base[j]);
            amax = fmaxf(amax, fabsf(x[j]));
        }
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        std::uint32_t packed = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = max(-127, min(127, static_cast<int>(rintf(x[j] * inv))));
            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(code)) << (8 * j);
        }
        const auto dst = paged_kv_element_offset<D, KVH>(page, head, slot, d0);
        *reinterpret_cast<std::uint32_t*>(codes + dst) = packed;
        if (lane == 0 || lane == 16) {
            const int group = lane >> 4;
            scales[paged_kv_element_offset<D / 64, KVH>(page, head, slot, group)] =
                __float2half(amax * (1.0f / 127.0f));
        }
    };
    append_plane(k, k_codes, k_scales);
    append_plane(v, v_codes, v_scales);
}

void i8_kv_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                         const Tensor& valid_columns, const Tensor& table_rows,
                         PagedKVBatchLayerView cache, cudaStream_t stream) {
    const int width = k.ne[2], batch = k.ne[3];
    const dim3 grid((width * 8 + 3) / 4, batch);
    i8_kv_append_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data),
        valid_columns.data ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(cache.block_tables.data),
        static_cast<const std::int32_t*>(table_rows.data), cache.block_tables.ne[0], width,
        static_cast<std::int8_t*>(cache.k_pages.data),
        static_cast<std::int8_t*>(cache.v_pages.data),
        static_cast<__half*>(cache.k_scale_pages.data),
        static_cast<__half*>(cache.v_scale_pages.data));
    CUDA_CHECK(cudaGetLastError());
}

void bf16_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto plan           = make_bf16_kv_causal_plan(q.ne[1], q.ne[2], q.ne[3], envelope,
                                                         execution.multiprocessor_count);
    if (cache.storage == KvCacheStorage::Int8Group64) {
        // Quantize-append first, then read back through the cached-input routes (their kernels
        // dequantize on stage). The grouped in-kernel append write is BF16-only.
        i8_kv_append_launch(k, v, positions, valid_columns, table_rows, cache, stream);
        if (!plan.grouped()) {
            tiled(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys),
                  bf16_kv_cache_view<false>(cache, &valid_columns, &table_rows), plan, stream);
        } else {
            execute_grouped(q, CausalCachedInput{}, positions, scale, cache, &valid_columns,
                            &table_rows, plan, workspace, out, stream);
        }
        return;
    }
    if (!plan.grouped()) {
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
        tiled(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys),
              bf16_kv_cache_view<false>(cache, &valid_columns, &table_rows), plan, stream);
    } else {
        execute_grouped(q,
                        CausalAppendInput{static_cast<const __nv_bfloat16*>(k.data),
                                          static_cast<const __nv_bfloat16*>(v.data)},
                        positions, scale, cache, &valid_columns, &table_rows, plan, workspace, out,
                        stream);
    }
}

void bf16_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              const PagedKVLayerView& cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto plan =
        make_bf16_kv_causal_plan(q.ne[1], q.ne[2], 1, envelope, execution.multiprocessor_count);
    const auto view = single_row_paged_kv_batch_view(cache);
    if (!plan.grouped()) {
        tiled(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys),
              bf16_kv_cache_view<false>(view), plan, stream);
    } else {
        execute_grouped(q, CausalCachedInput{}, positions, scale, view, nullptr, nullptr, plan,
                        workspace, out, stream);
    }
}
} // namespace ninfer::ops::detail
