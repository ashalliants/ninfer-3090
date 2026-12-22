#include "ops/softmax_attention/dense/causal_cache/bf16/launch_impl.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {

NINFER_BF16_KV_DECLARE_GEOMETRY(, CausalD256H24Kv4);
NINFER_BF16_KV_DECLARE_GEOMETRY(, CausalD256H16Kv2);
NINFER_BF16_KV_DECLARE_GEOMETRY(extern, CausalD128H32Kv2); // launch_d128.cu
NINFER_BF16_KV_DECLARE_GEOMETRY(extern, CausalD128H48Kv8); // launch_d128.cu

void bf16_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale, std::uint32_t sliding_window,
                              PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution,
                              const unsigned long long* tree_masks) {
    const auto plan =
        make_bf16_kv_causal_plan(q.ne[1], q.ne[2], q.ne[3], envelope,
                                 execution.multiprocessor_count, static_cast<int>(sliding_window));
    const auto run = [&]<class G>() {
        bf16_kv_append_attention_for<G>(q, k, v, positions, valid_columns, table_rows, scale,
                                        cache, plan, workspace, out, tree_masks, execution.stream);
    };
    if (q.ne[1] == 24)
        run.template operator()<CausalD256H24Kv4>();
    else if (q.ne[1] == 16)
        run.template operator()<CausalD256H16Kv2>();
    else if (q.ne[1] == 32)
        run.template operator()<CausalD128H32Kv2>();
    else if (q.ne[1] == 48)
        run.template operator()<CausalD128H48Kv8>();
    else
        throw std::logic_error("BF16 causal attention: unregistered query-head geometry");
}

void bf16_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              std::uint32_t sliding_window, const PagedKVLayerView& cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution) {
    const auto plan = make_bf16_kv_causal_plan(q.ne[1], q.ne[2], 1, envelope,
                                               execution.multiprocessor_count,
                                               static_cast<int>(sliding_window));
    const auto run = [&]<class G>() {
        bf16_kv_cached_attention_for<G>(q, positions, scale, cache, plan, workspace, out,
                                        execution.stream);
    };
    if (q.ne[1] == 24)
        run.template operator()<CausalD256H24Kv4>();
    else if (q.ne[1] == 16)
        run.template operator()<CausalD256H16Kv2>();
    else if (q.ne[1] == 32)
        run.template operator()<CausalD128H32Kv2>();
    else if (q.ne[1] == 48)
        run.template operator()<CausalD128H48Kv8>();
    else
        throw std::logic_error("BF16 causal attention: unregistered query-head geometry");
}

} // namespace ninfer::ops::detail
