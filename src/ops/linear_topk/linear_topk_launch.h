#pragma once

#include "core/arena.h"
#include "core/weight.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void linear_topk_q8_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                           const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_q8_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_fp8_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                            const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_fp8_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                                const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_q4_launch(const Tensor& hidden, const Weight& head,
                           const Tensor& row_to_global_ids, const LinearTopKWorkspace& workspace,
                           cudaStream_t stream);
// Dense-logits heads (T2, and GGML block formats): projects through ops::linear into a BF16 logits
// tile, then reduces it. row_to_global_ids is null for the full head. `linear_workspace` serves the
// projection; A16Only selects the workspace-free overload.
void linear_topk_dense_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                              const Tensor* row_to_global_ids, Tensor& logits, LinearPolicy policy,
                              WorkspaceArena& linear_workspace, const LinearTopKWorkspace& workspace,
                              cudaStream_t stream);
void linear_topk_q4_m64_launch(const Tensor& hidden, const Weight& head,
                               const Tensor& row_to_global_ids,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_merge_launch(const LinearTopKWorkspace& workspace, Tensor& candidate_ids,
                              Tensor& candidate_scores, cudaStream_t stream);

} // namespace ninfer::ops::detail
