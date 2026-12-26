// ninfer::ops - launcher for the D128 k8i4 (Muse Glimmer 1.5) FA2-style causal prompt kernel.
// Wide prompt chunks (W > 256) run one unsplit grid of 128-row CTAs; the kernel undoes the k8i4
// value plane's normalized-Hadamard rotation in FP32 before the BF16 store, so it needs no
// separate rotation pass or split workspace.

#include "ops/softmax_attention/dense/causal_cache/prompt_k8i4_d128.cuh"

#include "core/device.h"
#include "ops/softmax_attention/common/causal_geometry.h"
#include "ops/softmax_attention/dense/causal_cache/launch.h"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

template <class Metadata>
void launch_prompt_k8i4_d128(const Tensor& q, const Tensor& positions, float scale,
                             const Tensor& k_pages, const Tensor& v_pages,
                             const Tensor& k_scale_pages, const Tensor& v_scale_pages,
                             Metadata metadata, std::int32_t sliding_window, Tensor& out,
                             cudaStream_t stream) {
    using G                  = CausalD128H32Kv2;
    const auto width         = static_cast<std::int32_t>(q.ne[2]);
    const auto launch        = [&]<bool Windowed>() {
        constexpr auto kernel = prompt_k8i4_d128_kernel<G, Metadata, Windowed>;
        const dim3 grid(static_cast<unsigned>(div_up(width, PromptK8i4Shape::Br)),
                        static_cast<unsigned>(G::QHeads));
        kernel<<<grid, PromptK8i4Shape::Threads, PromptK8i4Shape::SmemBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const std::int8_t*>(k_pages.data),
            static_cast<const std::uint8_t*>(v_pages.data),
            static_cast<const __half*>(k_scale_pages.data),
            static_cast<const __half*>(v_scale_pages.data), metadata,
            static_cast<const std::int32_t*>(positions.data), scale,
            static_cast<__nv_bfloat16*>(out.data), width, sliding_window);
        CUDA_CHECK(cudaGetLastError());
    };
    if (sliding_window > 0) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
}

} // namespace

void causal_attention_prompt_k8i4_d128_attention_launch(
    const Tensor& q, const Tensor& positions, float scale, const PagedKVLayerView& cache,
    std::int32_t sliding_window, Tensor& out, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{
        static_cast<const std::int32_t*>(cache.block_table.data)};
    launch_prompt_k8i4_d128(q, positions, scale, cache.k_pages, cache.v_pages,
                            cache.k_scale_pages, cache.v_scale_pages, metadata, sliding_window,
                            out, stream);
}

void causal_attention_prompt_k8i4_d128_batch_attention_launch(
    const Tensor& q, const Tensor& positions, const Tensor& valid_columns,
    const Tensor& table_rows, float scale, const PagedKVBatchLayerView& cache,
    std::int32_t sliding_window, Tensor& out, cudaStream_t stream) {
    const auto launch = [&]<class Metadata>(Metadata metadata) {
        launch_prompt_k8i4_d128(q, positions, scale, cache.k_pages, cache.v_pages,
                                cache.k_scale_pages, cache.v_scale_pages, metadata,
                                sliding_window, out, stream);
    };
    const auto* tables = static_cast<const std::int32_t*>(cache.block_tables.data);
    if (table_rows.data == nullptr) {
        launch(PagedKVDirectMetadata{tables});
    } else if (valid_columns.data != nullptr) {
        launch(PagedKVBatchMetadata<true>{
            tables, static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(table_rows.data), cache.block_tables.ne[0]});
    } else {
        launch(PagedKVBatchMetadata<false>{
            tables, nullptr, static_cast<const std::int32_t*>(table_rows.data),
            cache.block_tables.ne[0]});
    }
}

} // namespace ninfer::ops::detail
