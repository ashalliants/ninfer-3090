// BF16 causal routes for the D128 geometries: [128,32,2] (Muse Glimmer 1.5, global and
// sliding-window) and [128,48,8] (Nanbeige4.3-3B, global only).
#include "ops/softmax_attention/dense/causal_cache/bf16/launch_impl.cuh"

#include "ops/common/math.cuh"

namespace ninfer::ops::detail {

NINFER_BF16_KV_DECLARE_GEOMETRY(, CausalD128H32Kv2);
NINFER_BF16_KV_DECLARE_GEOMETRY(, CausalD128H48Kv8);

#if defined(NINFER_SM70)
namespace {
struct GatedDecodePartition : K8i4DecodePartition {
    const __nv_bfloat16* gate;

    // Gate the represented BF16 attention result, exactly as sigmoid_mul does.
    __device__ __nv_bfloat16 apply_gate(__nv_bfloat16 value, std::int64_t index) const {
        return __float2bfloat16_rn(__bfloat162float(value) * sigmoid(__bfloat162float(gate[index])));
    }
};
} // namespace

void bf16_kv_gated_decode(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
                           const Tensor& positions, const Tensor& valid_columns,
                           const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                           CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                           Tensor& out, DeviceExecutionView execution) {
    using G = CausalD128H32Kv2;
    using S = Bf16KvInstanceTraits<Bf16KvInstance::GroupedDecode>::Schedule;
    const auto plan = make_bf16_kv_causal_plan(G::QHeads, 1, 1, envelope,
                                               execution.multiprocessor_count, 0);
    auto scope = workspace.scope();
    auto storage = allocate_causal_partials(workspace, G::QHeads, 1, plan.partition.capacity,
                                            1, G::kHeadDim);
    const auto p = make_causal_operands(q, positions, out, scale, envelope.max_visible_keys);
    const auto view = bf16_kv_cache_view<false>(cache, &valid_columns, &table_rows);
    const K8i4DecodePartition partition{plan.partition};
    const GatedDecodePartition gated{partition, static_cast<const __nv_bfloat16*>(gate.data)};
    kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, execution.stream);
    const auto run = [&]<bool Masked>() {
        launch_bf16_kv_grouped_mma<G, S, false, Masked, false, false, CausalCachedInput,
                                   kQuantizedK8I4Code>(p, view, {}, partition, storage.view(), nullptr,
                                                       execution.stream);
        launch_bf16_kv_merge<G, bf16_kv_impl::MergeSchedule<G>, false, Masked, true>(
            p, view, gated, storage.view(), execution.stream);
    };
    if (view.valid_columns) run.template operator()<true>();
    else run.template operator()<false>();
}
#endif

} // namespace ninfer::ops::detail
