#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sparse_moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

enum class SparseMoeSmallTD3Schedule : std::uint8_t;
enum class SparseMoeSmallTD4Schedule : std::uint8_t;

struct SparseMoeDecodePlan {
    std::size_t workspace_bytes = 0;
    // L2 cache hint resolved from the caller's SparseMoeHints. No numeric effect.
    const void* next_weight_prefetch       = nullptr;
    std::size_t next_weight_prefetch_bytes = 0;
    // W4A8 DP4A decode (int8 activations per 32-slice, __dp4a dots).
    // Changes numerics slightly (activation quantization); resolved from
    // NINFER_MOE_DP4A (both stages) and NINFER_MOE_DP4A_D3 / _D4 overrides.
    bool dp4a_d3 = false;
    bool dp4a_d4 = false;
};

struct SparseMoeDecodeWorkspace {
    Tensor ids;
    Tensor alpha;
    Tensor shared_scale;
    Tensor scratch;
    Tensor packed_input;
};

template <class Arena>
SparseMoeDecodeWorkspace allocate_sparse_moe_decode_workspace(Arena& arena, std::int32_t top_k,
                                                              std::int32_t columns = 1) {
    SparseMoeDecodeWorkspace out;
    out.ids          = arena.alloc(DType::I32, {top_k * columns}, 16);
    out.alpha        = arena.alloc(DType::FP32, {top_k * columns}, 16);
    out.shared_scale = arena.alloc(DType::FP32, {columns}, 4);
    // D1 uses the first experts+1 values as scores. D3 then reuses the same lifetime for
    // [top_k+1,512] natural FP32 SwiGLU results consumed by D4.
    out.scratch = arena.alloc(DType::FP32, {top_k + 1, 512 * columns}, 256);
#if defined(NINFER_SM70)
    // Reserve the opt-in D3 input across plan changes. Each vector of eight
    // activations has two packed words, a correction and a scale.
    if (top_k == 16) out.packed_input = arena.alloc(DType::I32, {4, 256 * columns}, 16);
#endif
    return out;
}

[[nodiscard]] std::size_t sparse_moe_decode_workspace_bytes(std::int32_t top_k);
[[nodiscard]] SparseMoeDecodePlan resolve_sparse_moe_decode_plan(QType routed_gate_up,
                                                                 QType routed_down,
                                                                 std::int32_t top_k,
                                                                 const SparseMoeHints& hints = {});

void sparse_moe_decode_launch_d3_small_t(const Tensor& x, const SparseMoeWeights& weights,
                                         const int* token_ids, float* token_activations,
                                         std::int32_t tokens, SparseMoeSmallTD3Schedule schedule,
                                         cudaStream_t stream,
                                         const int* adaptive_route_jobs = nullptr);
void sparse_moe_decode_launch_d4_small_t(const SparseMoeWeights& weights, Tensor& destination,
                                         const int* token_ids, const float* token_alpha,
                                         const float* shared_scale, const float* token_activations,
                                         std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                                         cudaStream_t stream,
                                         const int* adaptive_route_jobs = nullptr);
void sparse_moe_decode_launch(const Tensor& x, const SparseMoeWeights& weights, Tensor& destination,
                              const SparseMoeDecodePlan& plan,
                              const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
