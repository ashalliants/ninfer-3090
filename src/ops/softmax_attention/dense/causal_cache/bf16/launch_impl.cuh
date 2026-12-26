#pragma once

// The BF16 causal routes for one head geometry. launch.cu dispatches on the geometry and
// instantiates the D256 ones; launch_d128.cu instantiates the D128 ones, so they compile in
// parallel.

#include "ops/softmax_attention/dense/causal_cache/bf16/launch.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/template_launch.cuh"
#include "ops/kv_cache/append/launch.h"

namespace ninfer::ops::detail {
namespace bf16_kv_impl {

// The merge covers the whole head per CTA up to D256.
template <class G>
using MergeSchedule = Bf16KvMergeSchedule<(G::kHeadDim < 256 ? G::kHeadDim : 256)>;

// Global attention instantiates only the unwindowed kernels; a geometry that admits a sliding
// window (Windowable) also instantiates the windowed ones. Only Glimmer's [128,32,2] is
// windowed; Nanbeige's [128,48,8] is global-only, so a windowed plan for it throws below.
template <class G>
inline constexpr bool kWindowable = G::kHeadDim == 128 && G::QHeads == 32;

template <class G, Bf16KvInstance Instance, bool Writable, class Input>
void grouped(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache, Input input,
             const Bf16KvCausalPlan& plan, CausalPartialView partial,
             const unsigned long long* tree_masks, cudaStream_t stream) {
    using S           = typename Bf16KvInstanceTraits<Instance>::Schedule;
    const auto invoke = [&]<bool MultiBatch, bool Masked, bool Windowed, int Quantized>() {
        const auto launch = [&](auto partition) {
            launch_bf16_kv_grouped_mma<G, S, MultiBatch, Masked, Windowed, Writable, Input,
                                        Quantized>(p, cache, input, partition, partial, tree_masks, stream);
            launch_bf16_kv_merge<G, MergeSchedule<G>, MultiBatch, Masked,
                                 Quantized == kQuantizedK8I4Code>(
                p, cache, partition, partial, stream);
        };
#if defined(NINFER_SM70)
        if constexpr (Quantized == kQuantizedK8I4Code &&
                      !MultiBatch && !Windowed && !Writable) {
            if (p.width <= 8 && p.visible_capacity <= 8192) {
                launch(K8i4DecodePartition{plan.partition});
                return;
            }
        }
#endif
        launch(plan.partition);
    };
    const auto by_batch = [&]<bool Windowed, int Quantized>() {
        // The read-only entry is a single complete row. A quantized append enters cached too
        // (its rows were just quantized), but keeps the batched entry's batch/mask dispatch.
        if constexpr (!Input::writes_cache && Quantized == 0) {
            invoke.template operator()<false, false, Windowed, Quantized>();
        } else if (p.batch == 1) {
            if (cache.valid_columns)
                invoke.template operator()<false, true, Windowed, Quantized>();
            else
                invoke.template operator()<false, false, Windowed, Quantized>();
        } else {
            if (cache.valid_columns)
                invoke.template operator()<true, true, Windowed, Quantized>();
            else
                invoke.template operator()<true, false, Windowed, Quantized>();
        }
    };
    // Quantized planes: k8i4 and rk4v4 are registered only for [128,32,2] (global and
    // windowed); anything else throws here rather than instantiating the kernels elsewhere.
    if (cache.quant_bits == kQuantizedK8I4Code || cache.quant_bits == kQuantizedRk4V4Code) {
        const auto run_quantized = [&]<int Code>() {
            if constexpr (G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2) {
                const auto by_window = [&]<bool Windowed>() {
                    by_batch.template operator()<Windowed, Code>();
                };
                if constexpr (kWindowable<G>) {
                    if (plan.windowed()) return by_window.template operator()<true>();
                } else if (plan.windowed()) {
                    throw std::logic_error(
                        "BF16 grouped attention: this geometry has no windowed instance");
                }
                by_window.template operator()<false>();
            } else {
                throw std::logic_error(
                    "BF16 grouped attention: the quantized route is [128,32,2] only");
            }
        };
        if (cache.quant_bits == kQuantizedK8I4Code) return run_quantized.template operator()<kQuantizedK8I4Code>();
        return run_quantized.template operator()<kQuantizedRk4V4Code>();
    }
    if (cache.quant_bits != kQuantizedBf16Code)
        throw std::logic_error("BF16 grouped attention: unsupported KV quantization code");
    if constexpr (kWindowable<G>) {
        if (plan.windowed()) return by_batch.template operator()<true, kQuantizedBf16Code>();
    } else if (plan.windowed()) {
        throw std::logic_error("BF16 grouped attention: this geometry has no windowed instance");
    }
    by_batch.template operator()<false, kQuantizedBf16Code>();
}

template <class G, bool Writable, class Input>
void grouped_instance(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                      Input input, const Bf16KvCausalPlan& plan, CausalPartialView partial,
                      const unsigned long long* tree_masks, cudaStream_t stream) {
    switch (plan.instance) {
    case Bf16KvInstance::GroupedDecode:
        return grouped<G, Bf16KvInstance::GroupedDecode>(p, cache, input, plan, partial, tree_masks,
                                                         stream);
    case Bf16KvInstance::Grouped32:
        return grouped<G, Bf16KvInstance::Grouped32>(p, cache, input, plan, partial, tree_masks,
                                                     stream);
    case Bf16KvInstance::Grouped64:
        return grouped<G, Bf16KvInstance::Grouped64>(p, cache, input, plan, partial, tree_masks,
                                                     stream);
    case Bf16KvInstance::Grouped80:
        if constexpr (G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2) {
            return grouped<G, Bf16KvInstance::Grouped80>(p, cache, input, plan, partial, tree_masks,
                                                         stream);
        }
        throw std::logic_error("BF16 grouped attention: wide grouped tile is [128,32,2] only");
    case Bf16KvInstance::Grouped96:
        if constexpr (G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2) {
            return grouped<G, Bf16KvInstance::Grouped96>(p, cache, input, plan, partial, tree_masks,
                                                         stream);
        }
        throw std::logic_error("BF16 grouped attention: wide grouped tile is [128,32,2] only");
    case Bf16KvInstance::Grouped112:
        if constexpr (G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2) {
            return grouped<G, Bf16KvInstance::Grouped112>(p, cache, input, plan, partial, tree_masks,
                                                          stream);
        }
        throw std::logic_error("BF16 grouped attention: wide grouped tile is [128,32,2] only");
    case Bf16KvInstance::Grouped128:
        if constexpr (G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2) {
            return grouped<G, Bf16KvInstance::Grouped128>(p, cache, input, plan, partial, tree_masks,
                                                          stream);
        }
        throw std::logic_error("BF16 grouped attention: wide grouped tile is [128,32,2] only");
    default:
        throw std::logic_error("BF16 grouped launch received a tiled plan");
    }
}

template <class G>
void tiled(const CausalAttentionOperands& p, Bf16KvReadView cache, const Bf16KvCausalPlan& plan,
           cudaStream_t stream) {
    const int window  = plan.partition.sliding_window;
    const auto invoke = [&]<bool Windowed, int Quantized>() {
        if constexpr (Quantized == kQuantizedK8I4Code || Quantized == kQuantizedRk4V4Code) {
            // Two query heads share one 128-row CTA so each dequantized KV tile is staged
            // once for both (Glimmer QHeads=32, KVHeads=2): eight warps and 64 KiB shared memory
            // keep the same active warps per SM as two Tiled64 blocks while halving KV work.
            launch_bf16_kv_tiled_mma<G, Bf16KvTiledMmaSchedule<128, 64, 1>, Windowed,
                                     Quantized, 2>(p, cache, window, stream);
        } else if constexpr (G::QHeads == 16) {
            // The plan selects Tiled128 for the [256,16,2] geometry only.
            if (plan.instance == Bf16KvInstance::Tiled128)
                return launch_bf16_kv_tiled_mma<
                    G, typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled128>::Schedule, Windowed,
                    Quantized>(p, cache, window, stream);
            if (plan.instance != Bf16KvInstance::Tiled64)
                throw std::logic_error("BF16 tiled launch received an unregistered instance");
            launch_bf16_kv_tiled_mma<G,
                                     typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled64>::Schedule,
                                     Windowed, Quantized>(p, cache, window, stream);
        } else {
            if (plan.instance != Bf16KvInstance::Tiled64)
                throw std::logic_error("BF16 tiled launch received an unregistered instance");
            launch_bf16_kv_tiled_mma<G,
                                     typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled64>::Schedule,
                                     Windowed, Quantized>(p, cache, window, stream);
        }
    };
    if (cache.quant_bits == kQuantizedK8I4Code || cache.quant_bits == kQuantizedRk4V4Code) {
        const auto run_quantized = [&]<int Code>() {
            if constexpr (G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2) {
                const auto by_window = [&]<bool Windowed>() {
                    invoke.template operator()<Windowed, Code>();
                };
                if constexpr (kWindowable<G>) {
                    if (plan.windowed()) return by_window.template operator()<true>();
                } else if (plan.windowed()) {
                    throw std::logic_error(
                        "BF16 tiled attention: this geometry has no windowed instance");
                }
                by_window.template operator()<false>();
            } else {
                throw std::logic_error(
                    "BF16 tiled attention: the quantized route is [128,32,2] only");
            }
        };
        if (cache.quant_bits == kQuantizedK8I4Code) return run_quantized.template operator()<kQuantizedK8I4Code>();
        return run_quantized.template operator()<kQuantizedRk4V4Code>();
    }
    if (cache.quant_bits != kQuantizedBf16Code)
        throw std::logic_error("BF16 tiled attention: unsupported KV quantization code");
    if constexpr (kWindowable<G>) {
        if (plan.windowed()) return invoke.template operator()<true, kQuantizedBf16Code>();
    } else if (plan.windowed()) {
        throw std::logic_error("BF16 tiled attention: this geometry has no windowed instance");
    }
    invoke.template operator()<false, kQuantizedBf16Code>();
}

template <class G, class Input>
void execute_grouped(const Tensor& q, Input input, const Tensor& positions, float scale,
                     PagedKVBatchLayerView cache, const Tensor* valid, const Tensor* rows,
                     const Bf16KvCausalPlan& plan, WorkspaceArena& workspace, Tensor& out,
                     const unsigned long long* tree_masks, cudaStream_t stream) {
    auto scope   = workspace.scope();
    auto storage = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                            plan.partition.capacity, plan.batch, G::kHeadDim);
    const auto p = make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys);
    const auto view = bf16_kv_cache_view<Input::writes_cache>(cache, valid, rows);
    grouped_instance<G>(p, view, input, plan, storage.view(), tree_masks, stream);
}

} // namespace bf16_kv_impl

template <class G>
void bf16_kv_append_attention_for(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& positions, const Tensor& valid_columns,
                                  const Tensor& table_rows, float scale,
                                  PagedKVBatchLayerView cache, const Bf16KvCausalPlan& plan,
                                  WorkspaceArena& workspace, Tensor& out,
                                  const unsigned long long* tree_masks, cudaStream_t stream) {
    if (cache.storage == KvCacheStorage::Int8KeyInt4Value ||
        cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value) {
        // Quantize-append first, then read back through the cached routes (their loaders
        // dequantize on stage). The grouped in-kernel append write is BF16-only. Tree masks are
        // supported on the grouped decode/verify route only (W <= 64 is always grouped).
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
        if (!plan.grouped()) {
            if (tree_masks) {
                throw std::invalid_argument("BF16 attention: tree masks need a grouped plan");
            }
            bf16_kv_impl::tiled<G>(
                make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys),
                bf16_kv_cache_view<false>(cache, &valid_columns, &table_rows), plan, stream);
        } else {
            bf16_kv_impl::execute_grouped<G>(q, CausalCachedInput{}, positions, scale, cache,
                                             &valid_columns, &table_rows, plan, workspace, out,
                                             tree_masks, stream);
        }
        return;
    }
    if (!plan.grouped()) {
        if (tree_masks) throw std::invalid_argument("BF16 attention: tree masks need a grouped plan");
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
        bf16_kv_impl::tiled<G>(
            make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys),
            bf16_kv_cache_view<false>(cache, &valid_columns, &table_rows), plan, stream);
    } else {
        bf16_kv_impl::execute_grouped<G>(
            q,
            CausalAppendInput{static_cast<const __nv_bfloat16*>(k.data),
                              static_cast<const __nv_bfloat16*>(v.data)},
            positions, scale, cache, &valid_columns, &table_rows, plan, workspace, out, tree_masks,
            stream);
    }
}

template <class G>
void bf16_kv_cached_attention_for(const Tensor& q, const Tensor& positions, float scale,
                                  const PagedKVLayerView& cache, const Bf16KvCausalPlan& plan,
                                  WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    const auto view = single_row_paged_kv_batch_view(cache);
    if (!plan.grouped()) {
        bf16_kv_impl::tiled<G>(
            make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys),
            bf16_kv_cache_view<false>(view), plan, stream);
    } else {
        bf16_kv_impl::execute_grouped<G>(q, CausalCachedInput{}, positions, scale, view, nullptr,
                                         nullptr, plan, workspace, out, nullptr, stream);
    }
}

#define NINFER_BF16_KV_DECLARE_GEOMETRY(EXTERN, G)                                                 \
    EXTERN template void bf16_kv_append_attention_for<G>(                                          \
        const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,  \
        float, PagedKVBatchLayerView, const Bf16KvCausalPlan&, WorkspaceArena&, Tensor&,           \
        const unsigned long long*, cudaStream_t);                                                                             \
    EXTERN template void bf16_kv_cached_attention_for<G>(const Tensor&, const Tensor&, float,      \
                                                         const PagedKVLayerView&,                  \
                                                         const Bf16KvCausalPlan&, WorkspaceArena&, \
                                                         Tensor&, cudaStream_t)

} // namespace ninfer::ops::detail
