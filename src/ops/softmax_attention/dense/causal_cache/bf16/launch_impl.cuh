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
    const auto invoke = [&]<bool MultiBatch, bool Masked, bool Windowed>() {
        launch_bf16_kv_grouped_mma<G, S, MultiBatch, Masked, Windowed>(p, cache, input,
                                                                       plan.partition, partial,
                                                                       tree_masks, stream);
        launch_bf16_kv_merge<G, MergeSchedule<G>, MultiBatch, Masked>(p, cache, plan.partition,
                                                                     partial, stream);
    };
    const auto by_batch = [&]<bool Windowed>() {
        // The read-only entry is a single complete row.
        if constexpr (!Input::writes_cache) {
            invoke.template operator()<false, false, Windowed>();
        } else if (p.batch == 1) {
            if (cache.valid_columns)
                invoke.template operator()<false, true, Windowed>();
            else
                invoke.template operator()<false, false, Windowed>();
        } else {
            if (cache.valid_columns)
                invoke.template operator()<true, true, Windowed>();
            else
                invoke.template operator()<true, false, Windowed>();
        }
    };
    if constexpr (kWindowable<G>) {
        if (plan.windowed()) return by_batch.template operator()<true>();
    } else if (plan.windowed()) {
        throw std::logic_error("BF16 grouped attention: this geometry has no windowed instance");
    }
    by_batch.template operator()<false>();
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
    default:
        throw std::logic_error("BF16 grouped launch received a tiled plan");
    }
}

template <class G>
void tiled(const CausalAttentionOperands& p, Bf16KvReadView cache, const Bf16KvCausalPlan& plan,
           cudaStream_t stream) {
    const int window  = plan.partition.sliding_window;
    const auto invoke = [&]<bool Windowed>() {
        // The plan selects Tiled128 for the [256,16,2] geometry only.
        if constexpr (G::QHeads == 16) {
            if (plan.instance == Bf16KvInstance::Tiled128)
                return launch_bf16_kv_tiled_mma<
                    G, typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled128>::Schedule,
                    Windowed>(p, cache, window, stream);
        }
        if (plan.instance != Bf16KvInstance::Tiled64)
            throw std::logic_error("BF16 tiled launch received an unregistered instance");
        launch_bf16_kv_tiled_mma<G, typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled64>::Schedule,
                                 Windowed>(p, cache, window, stream);
    };
    if constexpr (kWindowable<G>) {
        if (plan.windowed()) return invoke.template operator()<true>();
    } else if (plan.windowed()) {
        throw std::logic_error("BF16 tiled attention: this geometry has no windowed instance");
    }
    invoke.template operator()<false>();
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
