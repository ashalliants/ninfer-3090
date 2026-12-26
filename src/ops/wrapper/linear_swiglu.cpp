#include "core/layout.h"
#include "core/weight.h"
#include "ninfer/card_profile.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/q4_a4_linear.h"
#include "ninfer/ops/silu_mul.h"

#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/q4/q4_scout_a4.h"
#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_kernels.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q4a8/q4a8_linear_swiglu.h"
#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"
#include "ops/linear_swiglu/q8/q8_linear_swiglu_plan.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::AllowA8Int:
    case LinearPolicy::AllowA8IntDecode:
    // The cuBLAS prefill route is registered only for linear_swiglu and linear_add. Everywhere else
    // this policy means exactly what AllowA8Int means, and is accepted rather than rejected so that
    // one engine-wide setting does not have to be threaded per Op.
    case LinearPolicy::AllowPrefillCublas:
    case LinearPolicy::AllowPrefillCublasNarrow:
    // The scout's int4 route: AllowA8Int, with int4 activations wherever the q4a8 route would run.
    case LinearPolicy::ScoutA4Int:
        return;
    }
    throw std::invalid_argument("linear_swiglu: invalid compute policy");
}

// The scout's int4 route stages the A4 activation planes and the whole gate/up plane, which a
// separate SwiGLU then reads; the q4a8 route fuses SwiGLU and writes only half the rows.
std::size_t scout_a4_swiglu_workspace_bytes(std::int32_t gate_up_rows, std::int32_t input_rows,
                                            std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    detail::scout_a4_activation_layout(layout, input_rows, tokens);
    (void)layout.alloc(DType::BF16, {gate_up_rows, tokens});
    return layout.peak_bytes(1);
}

// NVFP4 and FP8 weights reach their own plans with the cuBLAS policies read as A16Only: those
// plans know nothing of the cuBLAS route, which the wrapper takes above them.
LinearPolicy fp_prefill_policy(LinearPolicy policy) {
    return allows_cublas_prefill(policy) ? LinearPolicy::A16Only : policy;
}

} // namespace

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, LinearPolicy policy,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens || (gate_up_rows % 2) != 0) {
        throw std::invalid_argument("linear_swiglu workspace: invalid profile or token interval");
    }
    if (is_ggml_block(qtype)) {
        if (!detail::ggml_swiglu_registered(qtype, gate_up_rows, input_rows)) {
            throw std::invalid_argument("linear_swiglu workspace: unregistered GGML gate/up parent");
        }
        // The gate/up plane, then the Linear's own scratch above it (see ggml_swiglu).
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {gate_up_rows, max_tokens});
        (void)layout.alloc_bytes(linear_workspace_capacity_bytes(qtype, gate_up_rows, input_rows, policy,
                                                                 min_tokens, max_tokens));
        return layout.peak_bytes(1);
    }
    if (qtype == QType::T2_G128_FP16) {
        (void)linear_workspace_capacity_bytes(qtype, gate_up_rows, input_rows,
                                              LinearPolicy::A16Only, min_tokens, max_tokens);
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {gate_up_rows, max_tokens});
        // sm_70's FP16 cuBLAS route (detail::cublas_prefill_admits_t2) from its width gate.
        if (allows_cublas_prefill(policy) && detail::cublas_prefill_admits_t2() &&
            max_tokens >= cublas_prefill_min_tokens(policy)) {
            return std::max(layout.peak_bytes(1),
                            detail::w4_cublas_prefill_workspace_capacity_bytes(
                                gate_up_rows, input_rows,
                                std::max(min_tokens, cublas_prefill_min_tokens(policy)),
                                max_tokens));
        }
        return layout.peak_bytes(1);
    }
    if (qtype == QType::Q8_G32_FP16) {
        (void)detail::q8_linear_swiglu_resolve_plan(
            {gate_up_rows, gate_up_rows / 2, input_rows, input_rows, min_tokens});
        (void)detail::q8_linear_swiglu_resolve_plan(
            {gate_up_rows, gate_up_rows / 2, input_rows, input_rows, max_tokens});
        return 0;
    }
    if (qtype == QType::Q4_G64_FP16 && gate_up_rows == 16384 && input_rows == 2048) {
        // MiniCPM5 layer-0 dense: the materialised route (see linear_swiglu below).
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {gate_up_rows, max_tokens});
        (void)layout.alloc_bytes(linear_workspace_capacity_bytes(qtype, gate_up_rows, input_rows, policy,
                                                                 min_tokens, max_tokens));
        return layout.peak_bytes(1);
    }
    if (qtype == QType::Q4_G64_FP16) {
        // Every valid policy admits the A16 route (upstream relaxed the A16-only check); the
        // integer-A8 policies additionally admit the q4a8 prefill and small-T decode routes.
        const std::size_t a16 = detail::q4_linear_swiglu_capacity_workspace_bytes(
            gate_up_rows, gate_up_rows / 2, input_rows, input_rows, min_tokens, max_tokens);
        const bool integer_a8 = allows_a8_int(policy);
        if (!integer_a8 || gate_up_rows != 34816 || input_rows != 5120) { return a16; }
        // The int4 route takes exactly the widths the q4a8 route would; the rest are AllowA8Int's.
        if (allows_scout_a4(policy)) {
            const std::size_t integer = linear_swiglu_workspace_capacity_bytes(
                qtype, gate_up_rows, input_rows, LinearPolicy::AllowA8Int, min_tokens, max_tokens);
            if (min_tokens == max_tokens) {
                return detail::q4a8_tokens_supported(min_tokens)
                           ? scout_a4_swiglu_workspace_bytes(gate_up_rows, input_rows, min_tokens)
                           : integer;
            }
            return std::max(integer,
                            scout_a4_swiglu_workspace_bytes(gate_up_rows, input_rows, max_tokens));
        }
        // The cuBLAS route holds a materialised int8 weight and an int32 output tile, so it is far
        // and away the widest claimant wherever it is admitted. Any interval reaching its width
        // gate has to reserve for it, because the resolver will pick it at that T.
        if (allows_cublas_prefill(policy) && max_tokens >= cublas_prefill_min_tokens(policy)) {
            return std::max(a16, detail::w4_cublas_prefill_workspace_capacity_bytes(
                                     gate_up_rows, input_rows,
                                     std::max(min_tokens, cublas_prefill_min_tokens(policy)), max_tokens));
        }
        // The small-T integer route stages quantised activations too, over its padded tile width.
        const auto decode_bytes = [&](std::int32_t t) -> std::size_t {
            return (policy == LinearPolicy::AllowA8IntDecode &&
                    detail::q4_linear_swiglu_small_t_i8_supported(t))
                       ? detail::q4_linear_swiglu_small_t_tiled_i8_workspace_bytes(t)
                       : 0;
        };
        // A single-T query must report exactly what that T will use, so it has to name the route
        // the resolver will pick. Across an interval the answer is an upper bound over both.
        if (min_tokens == max_tokens) {
            if (detail::q4a8_tokens_supported(min_tokens)) {
                return detail::q4a8_swiglu_workspace_capacity_bytes(min_tokens, max_tokens);
            }
            const std::size_t decode = decode_bytes(min_tokens);
            return decode != 0 ? decode : a16;
        }
        std::size_t widest = std::max(
            a16, detail::q4a8_swiglu_workspace_capacity_bytes(min_tokens, max_tokens));
        for (std::int32_t t = min_tokens; t <= max_tokens; ++t) {
            widest = std::max(widest, decode_bytes(t));
        }
        return widest;
    }
    if ((qtype == QType::NVFP4 || qtype == QType::FP8_E4M3FN_ROW_BF16) && gate_up_rows == 34816 &&
        input_rows == 5120) {
        // Below the cuBLAS gate the formats' own plans run, under A16Only when the policy is the
        // cuBLAS one (fp_prefill_policy); at and above it, the FP16 cuBLAS route's scratch.
        const LinearPolicy own = fp_prefill_policy(policy);
        const std::size_t bytes =
            qtype == QType::NVFP4
                ? detail::nvfp4_linear_swiglu_workspace_capacity_bytes(own, min_tokens, max_tokens)
                : detail::fp8_linear_swiglu_workspace_capacity_bytes(own, min_tokens, max_tokens);
        if (allows_cublas_prefill(policy) && detail::cublas_prefill_admits_fp() &&
            max_tokens >= cublas_prefill_min_tokens(policy)) {
            return std::max(bytes, detail::w4_cublas_prefill_workspace_capacity_bytes(
                                       gate_up_rows, input_rows,
                                       std::max(min_tokens, cublas_prefill_min_tokens(policy)),
                                       max_tokens));
        }
        return bytes;
    }
    throw std::invalid_argument("linear_swiglu workspace: unsupported weight format");
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    return linear_swiglu_workspace_capacity_bytes(qtype, gate_up_rows, input_rows,
                                                  LinearPolicy::A16Only, min_tokens, max_tokens);
}

namespace {

// A GGML block gate/up parent (detail::kGgmlSwigluShapes): at decode/verify widths 2..16 the
// fused small-T Q4_K SwiGLU kernel reads gate and up together and writes silu(gate) * up; other
// widths run one Linear (Q8_1 activations; validates the weight and admits the policy) into a
// workspace plane, and SwiGLU is a separate elementwise pass over its two halves.
void ggml_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                 WorkspaceArena& ws, cudaStream_t stream) {
    const std::int32_t t = x.ne[1];
    if (!detail::ggml_swiglu_registered(gate_up_weight.qtype, gate_up_weight.n, gate_up_weight.k) ||
        x.ne[0] != gate_up_weight.k || out.ne[0] != gate_up_weight.n / 2 || t <= 0 || x.ne[2] != 1 ||
        x.ne[3] != 1 || out.ne[1] != t || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear_swiglu: unregistered GGML gate/up parent or shape");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear_swiglu: x/out must be contiguous");
    }
    // Same rotated-int8 cuBLAS prefill route as the GGML Linear call below, but with the SwiGLU
    // epilogue (stores only the half-width result and drops the separate silu_mul pass). The
    // registered GGML SwiGLU parent carries the same width/shape gate as its Linear.
    if ((allows_a8(policy) || allows_ggml_decode_mma(policy)) &&
        detail::ggml_q4k_cublas_route(gate_up_weight, t) &&
        detail::w4_cublas_prefill_fits(ws, gate_up_weight.n, gate_up_weight.k, t)) {
        detail::w4_cublas_swiglu_launch(x, gate_up_weight, out, ws, stream);
        return;
    }
    // Small decode/verify widths (T 2..16) fuse the gate/up projection and SwiGLU in one
    // small-T kernel: both row halves share every staged activation tile and the final reduce
    // writes silu(gate) * up with the same BF16 rounding as linear + silu_mul.
    if ((allows_a8(policy) || allows_ggml_decode_mma(policy)) && aligned_to(x.data, 16) &&
        aligned_to(out.data, 16) &&
        detail::ggml_q4k_small_t_swiglu_supported(gate_up_weight, t) &&
        ws.capacity() - ws.used() >=
            detail::ggml_q4k_small_t_swiglu_workspace_bytes(gate_up_weight, t)) {
        detail::ggml_q4k_small_t_swiglu_launch(
            static_cast<const std::uint8_t*>(gate_up_weight.qdata),
            static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data),
            gate_up_weight.n, gate_up_weight.k, t, ws, stream);
        return;
    }
    auto scope     = ws.scope();
    Tensor gate_up = ws.alloc(DType::BF16, {gate_up_weight.n, t});
    linear(x, gate_up_weight, gate_up, policy, ws, stream);
    const Tensor gate = gate_up.slice(0, 0, out.ne[0]);
    const Tensor up   = gate_up.slice(0, out.ne[0], out.ne[0]);
    silu_mul(gate, up, out, stream);
}

} // namespace

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream) {
    validate_policy(policy);
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear_swiglu: x/out must be BF16");
    }
    if (is_ggml_block(gate_up_weight.qtype)) {
        ggml_swiglu(x, gate_up_weight, out, policy, ws, stream);
        return;
    }
    const std::int32_t t   = x.ne[1];
    const bool large_shape = x.ne[0] == 5120 && out.ne[0] == 17408 && gate_up_weight.n == 34816 &&
                             gate_up_weight.k == 5120 && gate_up_weight.padded_shape[0] == 34816 &&
                             gate_up_weight.padded_shape[1] == 5120;
    // Muse Glimmer 1.5's DFlash2 drafter MLP. Q8 only: the other formats never see it.
    const bool glimmer15_shape = x.ne[0] == 6656 && out.ne[0] == 19968 &&
                                 gate_up_weight.n == 39936 && gate_up_weight.k == 6656 &&
                                 gate_up_weight.padded_shape[0] == 39936 &&
                                 gate_up_weight.padded_shape[1] == 6656;
    const bool q8_shape = x.ne[0] == 2048 && out.ne[0] == 6144 && gate_up_weight.n == 12288 &&
                          gate_up_weight.k == 2048 && gate_up_weight.padded_shape[0] == 12288 &&
                          gate_up_weight.padded_shape[1] == 2048;
    // MiniCPM5 layer-0 dense SwiGLU parent [16384, 2048] -> [8192, T].
    const bool minicpm_shape = x.ne[0] == 2048 && out.ne[0] == 8192 && gate_up_weight.n == 16384 &&
                               gate_up_weight.k == 2048 && gate_up_weight.padded_shape[0] == 16384 &&
                               gate_up_weight.padded_shape[1] == 2048;
    if (t <= 0 || x.ne[2] != 1 || x.ne[3] != 1 || out.ne[1] != t || out.ne[2] != 1 ||
        out.ne[3] != 1 || (!large_shape && !q8_shape && !glimmer15_shape && !minicpm_shape)) {
        throw std::invalid_argument("linear_swiglu: invalid tensor shape");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear_swiglu: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear_swiglu: x/out must be non-null and 16-byte aligned");
    }

    const bool common_row_split =
        gate_up_weight.layout == QuantLayout::RowSplit &&
        gate_up_weight.scale_dtype == DType::FP16 && gate_up_weight.ndim == 2 &&
        gate_up_weight.shape[0] == gate_up_weight.n &&
        gate_up_weight.shape[1] == gate_up_weight.k && gate_up_weight.qdata != nullptr &&
        gate_up_weight.scales != nullptr;
    const bool q4_weight = large_shape && gate_up_weight.qtype == QType::Q4_G64_FP16 &&
                           gate_up_weight.group_size == 64 && gate_up_weight.group == 64 &&
                           common_row_split;
    const bool minicpm_q4_weight = minicpm_shape && gate_up_weight.qtype == QType::Q4_G64_FP16 &&
                                   gate_up_weight.group_size == 64 && gate_up_weight.group == 64 &&
                                   common_row_split;
    const bool q8_weight =
        (q8_shape || large_shape || glimmer15_shape) &&
        gate_up_weight.qtype == QType::Q8_G32_FP16 && gate_up_weight.group_size == 32 &&
        gate_up_weight.group == 32 && gate_up_weight.qhigh == nullptr &&
        gate_up_weight.high_plane_bytes == 0 && common_row_split;
    const bool nvfp4_weight = large_shape && gate_up_weight.qtype == QType::NVFP4;
    const bool fp8_weight   = large_shape && gate_up_weight.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const bool t2_weight    = large_shape && gate_up_weight.qtype == QType::T2_G128_FP16 &&
                              gate_up_weight.qhigh == nullptr &&
                              gate_up_weight.high_plane_bytes == 0 && common_row_split;
    if (!q4_weight && !q8_weight && !nvfp4_weight && !fp8_weight && !t2_weight && !minicpm_q4_weight) {
        throw std::invalid_argument("linear_swiglu: unsupported weight");
    }

    if (minicpm_q4_weight) {
        // MiniCPM5 layer-0 dense: no fused schedule is registered for this shape, so the parent
        // runs as one Linear into a workspace plane and SwiGLU is a separate elementwise pass
        // over its two halves (the GGML parents' materialised pattern).
        auto scope     = ws.scope();
        Tensor gate_up = ws.alloc(DType::BF16, {gate_up_weight.n, t});
        linear(x, gate_up_weight, gate_up, policy, ws, stream);
        const Tensor gate = gate_up.slice(0, 0, out.ne[0]);
        const Tensor up   = gate_up.slice(0, out.ne[0], out.ne[0]);
        silu_mul(gate, up, out, stream);
        return;
    }

    if (t2_weight) {
        // sm_70: prefill widths on the FP16 cuBLAS route, exact in the weight (w4_cublas_prefill.h).
        if (allows_cublas_prefill(policy) && t >= cublas_prefill_min_tokens(policy) &&
            detail::cublas_prefill_admits_t2() &&
            detail::w4_cublas_prefill_supported(gate_up_weight, t) &&
            (t >= kCublasPrefillMinTokens ||
             detail::w4_cublas_prefill_fits(ws, gate_up_weight.n, gate_up_weight.k, t))) {
            detail::w4_cublas_swiglu_launch(x, gate_up_weight, out, ws, stream);
            return;
        }
        // Ternary rows project gate and up into one plane; SwiGLU is a separate elementwise pass
        // over its two halves. A16 otherwise.
        auto scope     = ws.scope();
        Tensor gate_up = ws.alloc(DType::BF16, {gate_up_weight.n, t});
        linear(x, gate_up_weight, gate_up, stream);
        const Tensor gate = gate_up.slice(0, 0, out.ne[0]);
        const Tensor up   = gate_up.slice(0, out.ne[0], out.ne[0]);
        silu_mul(gate, up, out, stream);
        return;
    }

    if (fp8_weight || nvfp4_weight) {
        if (fp8_weight) (void)detail::validate_fp8_weight(gate_up_weight, "fp8 linear_swiglu");
        else (void)detail::validate_nvfp4_weight(gate_up_weight, "nvfp4 linear_swiglu");
        // sm_70: prefill widths on the FP16 cuBLAS route, as for Q4 (w4_cublas_prefill.h).
        if (allows_cublas_prefill(policy) && t >= cublas_prefill_min_tokens(policy) &&
            detail::cublas_prefill_admits_fp() &&
            detail::w4_cublas_prefill_supported(gate_up_weight, t) &&
            (t >= kCublasPrefillMinTokens ||
             detail::w4_cublas_prefill_fits(ws, gate_up_weight.n, gate_up_weight.k, t))) {
            detail::w4_cublas_swiglu_launch(x, gate_up_weight, out, ws, stream);
            return;
        }
        if (fp8_weight)
            detail::fp8_linear_swiglu_dispatch(x, gate_up_weight, out, fp_prefill_policy(policy),
                                               ws, stream);
        else
            detail::nvfp4_linear_swiglu_dispatch(x, gate_up_weight, out, fp_prefill_policy(policy),
                                                 ws, stream);
        return;
    }

    if (!aligned_to(gate_up_weight.qdata, 16) ||
        !aligned_to(gate_up_weight.scales, q8_weight ? 16 : 4)) {
        throw std::invalid_argument("linear_swiglu: required code/scale alignment is missing");
    }

    // The cuBLAS route first, where it is admitted and wide enough to pay: about 2x the integer
    // mainloop at 4096 tokens, 1.83x at 1024, and a loss at narrow widths -- hence the width gate
    // rather than an unconditional preference. Everything narrower falls through to the routes below.
    if (allows_cublas_prefill(policy) && t >= cublas_prefill_min_tokens(policy) && q4_weight &&
        detail::w4_cublas_prefill_supported(gate_up_weight, t) &&
        (t >= kCublasPrefillMinTokens ||
         detail::w4_cublas_prefill_fits(ws, gate_up_weight.n, gate_up_weight.k, t))) {
        detail::w4_cublas_swiglu_launch(x, gate_up_weight, out, ws, stream);
        return;
    }

    const bool integer_a8 = allows_a8_int(policy);
    // The lossy scout's int4 route (LinearPolicy::ScoutA4Int), at the widths the q4a8 route
    // serves: one int4 GEMM over all gate/up rows, then SwiGLU over its two halves.
    if (allows_scout_a4(policy) && q4_weight && detail::q4a8_swiglu_supported(gate_up_weight, t)) {
        auto scope        = ws.scope();
        const auto codes  = detail::scout_a4_quantize(x, ws, stream);
        Tensor gate_up    = ws.alloc(DType::BF16, {gate_up_weight.n, t});
        q4_a4_linear(codes.codes, codes.scales, gate_up_weight, gate_up, stream);
        const Tensor gate = gate_up.slice(0, 0, out.ne[0]);
        const Tensor up   = gate_up.slice(0, out.ne[0], out.ne[0]);
        silu_mul(gate, up, out, stream);
        return;
    }
    if (integer_a8 && q4_weight && detail::q4a8_swiglu_supported(gate_up_weight, t)) {
        detail::q4a8_swiglu_launch(x, gate_up_weight, out, ws, stream);
        return;
    }
    // Decode and verify widths, opt-in only: the integer small-T route wins from sixteen columns
    // up and loses below, so the narrow widths stay on A16 (q4_small_t_mma_i8.cuh has the table).
    if (policy == LinearPolicy::AllowA8IntDecode && q4_weight &&
        detail::q4_linear_swiglu_small_t_i8_supported(t) &&
        gate_up_weight.n == 34816 && gate_up_weight.k == 5120) {
        detail::q4_linear_swiglu_small_t_tiled_i8_launch(x, gate_up_weight, out, ws, stream);
        return;
    }

    if (q8_weight) {
        detail::q8_linear_swiglu_dispatch(x, gate_up_weight, out, stream);
    } else {
        detail::q4_linear_swiglu_dispatch(x, gate_up_weight, out, ws, stream);
    }
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, WorkspaceArena& ws,
                   cudaStream_t stream) {
    linear_swiglu(x, gate_up_weight, out, LinearPolicy::A16Only, ws, stream);
}

namespace {

// The FP16 cuBLAS route's NVFP4 / FP8 forms (sm_70 only, detail::cublas_prefill_admits_fp).
bool plane_fp_route(QType qtype) {
    return ((qtype == QType::NVFP4 || qtype == QType::FP8_E4M3FN_ROW_BF16) &&
            detail::cublas_prefill_admits_fp()) ||
           (qtype == QType::T2_G128_FP16 && detail::cublas_prefill_admits_t2());
}

// The routes linear_swiglu takes that can hand out the gate/up plane: the cuBLAS prefill route
// for a Q4 or Q5 row-split weight, or for an NVFP4 / FP8 one on sm_70, admitted as linear_swiglu
// admits it.
bool plane_takes_cublas(const Weight& w, void* plane, LinearPolicy policy, std::int32_t t,
                        const WorkspaceArena* ws) {
    if (!allows_cublas_prefill(policy) || t < cublas_prefill_min_tokens(policy)) return false;
    if (plane_fp_route(w.qtype)) {
        const detail::CublasProjectionDestination destination{plane, 0, w.n, w.n, 0};
        const detail::CublasProjection parent{&w, &destination, 1};
        return detail::w4_cublas_projection_supported(&parent, 1, t) &&
               (t >= kCublasPrefillMinTokens || ws == nullptr ||
                detail::w4_cublas_projection_fits(*ws, &parent, 1, t));
    }
    return w.qtype == QType::Q4_G64_FP16 && detail::w4_cublas_prefill_supported(w, t) &&
           (t >= kCublasPrefillMinTokens || ws == nullptr ||
            detail::w4_cublas_prefill_fits(*ws, w.n, w.k, t));
}

} // namespace

std::size_t linear_swiglu_plane_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                         std::int32_t input_rows,
                                                         LinearPolicy policy,
                                                         std::int32_t min_tokens,
                                                         std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens || (gate_up_rows % 2) != 0) {
        throw std::invalid_argument("linear_swiglu_plane workspace: invalid profile or token interval");
    }
    const std::size_t linear_bytes = linear_workspace_capacity_bytes(
        qtype, gate_up_rows, input_rows, policy, min_tokens, max_tokens);
    if (qtype == QType::Q4_G64_FP16 && allows_cublas_prefill(policy) &&
        max_tokens >= cublas_prefill_min_tokens(policy)) {
        return std::max(linear_bytes,
                        detail::w4_cublas_prefill_workspace_capacity_bytes(
                            gate_up_rows, input_rows,
                            std::max(min_tokens, cublas_prefill_min_tokens(policy)), max_tokens));
    }
    if (plane_fp_route(qtype) && allows_cublas_prefill(policy) &&
        max_tokens >= cublas_prefill_min_tokens(policy)) {
        return std::max(linear_bytes,
                        detail::w4_cublas_projection_workspace_capacity_bytes(
                            gate_up_rows, input_rows,
                            std::max(min_tokens, cublas_prefill_min_tokens(policy)), max_tokens));
    }
    return linear_bytes;
}

void linear_swiglu_plane(const Tensor& x, const Weight& gate_up_weight, Tensor& plane,
                         LinearPolicy policy, WorkspaceArena& ws, cudaStream_t stream) {
    validate_policy(policy);
    const std::int32_t t = x.ne[1];
    if (x.dtype != DType::BF16 || plane.dtype != DType::BF16 || plane.ne[0] != gate_up_weight.n ||
        plane.ne[1] != t || !x.is_contiguous() || !plane.is_contiguous()) {
        throw std::invalid_argument("linear_swiglu_plane: x/plane must be contiguous BF16 [*, T]");
    }
    if (plane_takes_cublas(gate_up_weight, plane.data, policy, t, &ws)) {
        const detail::CublasProjectionDestination destination{
            plane.data, 0, gate_up_weight.n, gate_up_weight.n, 0};
        const detail::CublasProjection parent{&gate_up_weight, &destination, 1};
        detail::w4_cublas_projection_launch(x, &parent, 1, ws, stream);
        return;
    }
    if (gate_up_weight.qtype == QType::Q4_G64_FP16 && x.ne[0] == 5120 &&
        gate_up_weight.n == 34816 && gate_up_weight.k == 5120 &&
        gate_up_weight.padded_shape[0] == 34816 && gate_up_weight.padded_shape[1] == 5120 &&
        gate_up_weight.layout == QuantLayout::RowSplit && gate_up_weight.group == 64 &&
        gate_up_weight.scale_dtype == DType::FP16 && aligned_to(x.data, 16) &&
        aligned_to(gate_up_weight.qdata, 16) && aligned_to(gate_up_weight.scales, 4)) {
        // linear_swiglu's sm_70 route for 1..64 tokens (q4_linear_swiglu_execute_schedule).
        if constexpr (kCardProfile.stream_small_t) {
            if (!(policy == LinearPolicy::AllowA8IntDecode &&
                  detail::q4_linear_swiglu_small_t_i8_supported(t)) &&
                !(allows_a8_int(policy) && detail::q4a8_swiglu_supported(gate_up_weight, t)) &&
                detail::q4_linear_swiglu_try_stream_plane(x, gate_up_weight, plane, stream)) {
                return;
            }
        }
    }
    linear(x, gate_up_weight, plane, policy, ws, stream);
}

} // namespace ninfer::ops
