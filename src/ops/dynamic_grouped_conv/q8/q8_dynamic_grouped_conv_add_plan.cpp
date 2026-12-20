#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_plan.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_kernels.h"
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct Plan {
    Q8DynamicConvAddSchedule schedule;
    std::size_t workspace_bytes;
};

// Hidden 5120 (Qwen3.8-27B) projects from C = 4096 or 17408; hidden 6656 (Muse Glimmer 1.5 30B)
// from C = 4096 or 19968.
Plan resolve_plan(int hidden, int input_rows, int width, int batch) {
    if (hidden != 5120 && hidden != 6656)
        throw std::invalid_argument("linear dynamic grouped conv add: H must be 5120 or 6656");
    if (input_rows != 4096 && input_rows != (hidden == 5120 ? 17408 : 19968))
        throw std::invalid_argument(
            "linear dynamic grouped conv add: C must be 4096, or 17408 at H=5120 and 19968 at "
            "H=6656");
    if (width < 2 || width > 16 || batch < 1 || batch > 8)
        throw std::invalid_argument("linear dynamic grouped conv add: invalid W/B profile");
    const int columns = width * batch;
    using S           = Q8DynamicConvAddSchedule;
    const S schedule  = columns <= 88 ? S::TiledMma : S::MmaK128;
    return {schedule, static_cast<std::size_t>(hidden) * columns * sizeof(std::uint16_t)};
}
} // namespace

std::size_t q8_linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
    int input_rows, int min_width, int max_width, int min_batch, int max_batch, int hidden) {
    if (min_width < 2 || max_width > 16 || min_width > max_width || min_batch < 1 ||
        max_batch > 8 || min_batch > max_batch)
        throw std::invalid_argument(
            "linear dynamic grouped conv add workspace: invalid W/B interval");
    // Every route shares one projected BF16 matrix; its capacity is monotonic in W and B.
    return resolve_plan(hidden, input_rows, max_width, max_batch).workspace_bytes;
}

const char* q8_linear_dynamic_grouped_conv_add_route_name(int input_rows, int width, int batch,
                                                          int hidden) {
    switch (resolve_plan(hidden, input_rows, width, batch).schedule) {
    case Q8DynamicConvAddSchedule::TiledMma:
        return "dynamic_grouped_conv_add.q8.tiled_mma.materialized_bf16";
    case Q8DynamicConvAddSchedule::MmaK128:
        return "dynamic_grouped_conv_add.q8.r64_c64_k128.materialized_bf16";
    }
    throw std::logic_error("linear dynamic grouped conv add: invalid production schedule");
}

void q8_linear_dynamic_grouped_conv_add_dispatch(const Tensor& x, const Weight& weight,
                                                 const Tensor& base, const Tensor& delta,
                                                 Tensor& residual, WorkspaceArena& workspace,
                                                 cudaStream_t stream) {
    const int hidden         = residual.ne[0];
    const Plan plan          = resolve_plan(hidden, x.ne[0], x.ne[1], x.ne[2]);
    auto scope               = workspace.scope();
    const DeviceSpan storage = workspace.alloc_bytes(plan.workspace_bytes);
    Tensor projected(storage.data, DType::BF16, {hidden, x.ne[1], x.ne[2]});
    q8_dynamic_grouped_conv_add_materialized_launch(plan.schedule, x, weight, base, delta, residual,
                                                    projected, stream);
}

void materialized_linear_dynamic_grouped_conv_add_dispatch(
    const Tensor& x, const Weight& projection_weight, LinearPolicy policy, const Tensor& base_kernel,
    const Tensor& finish_delta, Tensor& residual, WorkspaceArena& workspace, cudaStream_t stream) {
    const int hidden          = residual.ne[0];
    const Plan plan           = resolve_plan(hidden, x.ne[0], x.ne[1], x.ne[2]);
    auto scope                = workspace.scope();
    const DeviceSpan storage  = workspace.alloc_bytes(plan.workspace_bytes);
    const std::int32_t tokens = x.ne[1] * x.ne[2];
    Tensor projected(storage.data, DType::BF16, {hidden, tokens});
    // Linear's own scratch (the GGML small-T route's activation cast) comes from the rest of the
    // workspace, above the projected plane.
    linear(x.view({x.ne[0], tokens}), projection_weight, projected, policy, workspace, stream);
    dynamic_grouped_conv_finish_launch(projected, base_kernel, finish_delta, residual, x.ne[1],
                                       stream);
}
} // namespace ninfer::ops::detail
