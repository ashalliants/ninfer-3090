#pragma once

#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/glimmer.h"
#include "ninfer/ops/linear_swiglu.h"

namespace ninfer::models::qwen3_5::execution {

inline void project(const Tensor& input, const LinearParameters& p, Tensor& output,
                    WorkspaceArena& workspace, cudaStream_t stream,
                    InputBasis basis = InputBasis::Primal) {
    auto scope     = workspace.scope();
    const Tensor x = rotated_input(input, p.hadamard_signs, workspace, stream, basis);
    ops::linear(x, p.weight, output, p.policy, workspace, stream);
}

// `prefill` marks a prefill-phase call, which takes ops::prefill_phase_policy.
inline void project_add(const Tensor& input, const LinearParameters& p, Tensor& residual,
                        WorkspaceArena& workspace, cudaStream_t stream,
                        InputBasis basis = InputBasis::Primal, bool prefill = false) {
    auto scope     = workspace.scope();
    const Tensor x = rotated_input(input, p.hadamard_signs, workspace, stream, basis);
    ops::linear_add(x, p.weight, residual, prefill ? ops::prefill_phase_policy(p.policy) : p.policy,
                    workspace, stream);
}

// The output head's logits for sampling, log-probabilities or scores: Glimmer's are softcapped after the
// projection (cap * tanh(z * output_multiplier / cap)); every other model's are the projection.
inline void project_logits(const Tensor& input, const LinearParameters& head, const TextConfig& config,
                           Tensor& logits, WorkspaceArena& workspace, cudaStream_t stream) {
    project(input, head, logits, workspace, stream);
    if (config.glimmer) {
        ops::logit_softcap(logits, config.glimmer->output_multiplier, config.glimmer->final_logit_softcapping,
                           stream);
    }
}

inline void project_swiglu(const Tensor& input, const LinearParameters& p, Tensor& output,
                           WorkspaceArena& workspace, cudaStream_t stream,
                           InputBasis basis = InputBasis::Primal) {
    auto scope     = workspace.scope();
    const Tensor x = rotated_input(input, p.hadamard_signs, workspace, stream, basis);
    ops::linear_swiglu(x, p.weight, output, p.policy, workspace, stream);
}

} // namespace ninfer::models::qwen3_5::execution
