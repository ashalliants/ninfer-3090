#include "core/weight.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"

#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_routes.h"
#include "ops/common/token_slices.h"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

bool supported_shape(const Q4Q5GdnInputProblem& problem) noexcept {
    return problem.input_rows == 5120 && problem.qk_rows == 4096 && problem.value_z_rows == 12288 &&
           problem.qkv_rows == 10240 && problem.z_rows == 6144 && problem.padded_k == 5120;
}

} // namespace

const char* q4_q5_gdn_input_schedule_name(Q4Q5GdnInputScheduleId schedule) noexcept {
    switch (schedule) {
    case Q4Q5GdnInputScheduleId::IndependentDirectFixed:
        return "gdn_input_proj.q4_q5.independent_direct_fixed";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C8:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r64.c8";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C16:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r64.c16";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C32:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r64.c32";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C64:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r64.c64";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C128:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r64.c128";
    case Q4Q5GdnInputScheduleId::SmallTMma:
        return "gdn_input_proj.q4_q5.small_t.mma";
    case Q4Q5GdnInputScheduleId::SmallTMmaPasses:
        return "gdn_input_proj.q4_q5.small_t.mma.passes";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR32C32S2:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r32.c32.s2";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR32C64S4:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r32.c64.s4";
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C128S2:
        return "gdn_input_proj.q4_q5.grouped_mixed.mma.r64.c128.s2";
    }
    return "gdn_input_proj.q4_q5.unknown";
}

bool q4_q5_gdn_input_admits(const Q4Q5GdnInputProblem& problem) noexcept {
    return supported_shape(problem) && problem.cols >= 1;
}

Q4Q5GdnInputPlan q4_q5_gdn_input_resolve_plan(const Q4Q5GdnInputProblem& problem) {
    if (!q4_q5_gdn_input_admits(problem)) {
        throw std::invalid_argument(
            "Q4/Q5 GDN input: exact problem or column count is not admitted");
    }

    return {column_route(kQ4Q5GdnInputRoutes, problem.cols)};
}

void q4_q5_gdn_input_execute_schedule(Q4Q5GdnInputScheduleId schedule, const Tensor& x,
                                      const Weight& qk_weight, const Weight& value_z_weight,
                                      Tensor& qkv, Tensor& z, cudaStream_t stream) {
    const Q4Q5GdnInputProblem problem{x.ne[0],   qk_weight.n, value_z_weight.n,
                                      qkv.ne[0], z.ne[0],     qk_weight.padded_shape[1],
                                      x.ne[1]};
    if (!q4_q5_gdn_input_admits(problem)) {
        throw std::invalid_argument(
            "Q4/Q5 GDN input: exact problem or column count is not admitted");
    }

    switch (schedule) {
    case Q4Q5GdnInputScheduleId::IndependentDirectFixed: {
        Tensor qk    = qkv.slice(0, 0, problem.qk_rows);
        Tensor value = qkv.slice(0, problem.qk_rows, problem.z_rows);
        q4_q5_gdn_input_independent_launch(x, qk_weight, value_z_weight, qk, value, z, stream);
        return;
    }
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C8:
        q4_q5_gdn_input_grouped_mma_c8_launch(x, qk_weight, value_z_weight, qkv, z, stream);
        return;
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C16:
        q4_q5_gdn_input_grouped_mma_c16_launch(x, qk_weight, value_z_weight, qkv, z, stream);
        return;
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C32:
        q4_q5_gdn_input_grouped_mma_c32_launch(x, qk_weight, value_z_weight, qkv, z, stream);
        return;
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C64:
        q4_q5_gdn_input_grouped_mma_c64_launch(x, qk_weight, value_z_weight, qkv, z, stream);
        return;
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C128:
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR32C32S2:
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR32C64S4:
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR64C128S2:
        q4_q5_gdn_input_grouped_mma_launch(x, qk_weight, value_z_weight, qkv, z, schedule,
                                           stream);
        return;
    case Q4Q5GdnInputScheduleId::SmallTMma: {
        Tensor qk    = qkv.slice(0, 0, problem.qk_rows);
        Tensor value = qkv.slice(0, problem.qk_rows, problem.z_rows);
        q4_q5_gdn_input_small_t_launch(x, qk_weight, value_z_weight, qk, value, z, stream);
        return;
    }
    case Q4Q5GdnInputScheduleId::SmallTMmaPasses: {
        Tensor qk    = qkv.slice(0, 0, problem.qk_rows);
        Tensor value = qkv.slice(0, problem.qk_rows, problem.z_rows);
        for_each_small_t_pass(problem.cols, [&](std::int32_t offset, std::int32_t count) {
            Tensor qk_pass    = qk.slice(1, offset, count);
            Tensor value_pass = value.slice(1, offset, count);
            Tensor z_pass     = z.slice(1, offset, count);
            q4_q5_gdn_input_small_t_launch(x.slice(1, offset, count), qk_weight, value_z_weight,
                                           qk_pass, value_pass, z_pass, stream);
        });
        return;
    }
    }
    throw std::logic_error("Q4/Q5 GDN input: unknown schedule");
}

void q4_q5_gdn_input_execute_plan(const Q4Q5GdnInputPlan& plan, const Tensor& x,
                                  const Weight& qk_weight, const Weight& value_z_weight,
                                  Tensor& qkv, Tensor& z, cudaStream_t stream) {
    const Q4Q5GdnInputProblem problem{x.ne[0],   qk_weight.n, value_z_weight.n,
                                      qkv.ne[0], z.ne[0],     qk_weight.padded_shape[1],
                                      x.ne[1]};
    const Q4Q5GdnInputPlan resolved = q4_q5_gdn_input_resolve_plan(problem);
    if (resolved.schedule != plan.schedule) {
        throw std::invalid_argument("Q4/Q5 GDN input: plan does not match exact problem");
    }
    q4_q5_gdn_input_execute_schedule(plan.schedule, x, qk_weight, value_z_weight, qkv, z, stream);
}

void q4_q5_gdn_input_dispatch(const Tensor& x, const Weight& qk_weight,
                              const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                              cudaStream_t stream) {
    const Q4Q5GdnInputProblem problem{x.ne[0],   qk_weight.n, value_z_weight.n,
                                      qkv.ne[0], z.ne[0],     qk_weight.padded_shape[1],
                                      x.ne[1]};
    const Q4Q5GdnInputPlan plan = q4_q5_gdn_input_resolve_plan(problem);
    q4_q5_gdn_input_execute_plan(plan, x, qk_weight, value_z_weight, qkv, z, stream);
}

} // namespace ninfer::ops::detail
