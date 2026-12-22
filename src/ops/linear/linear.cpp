#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_tensor_core_sm70.h"
#include "ops/linear/common/rowsplit_tensor_core_sm70.h"
#include "ops/linear/common/sm70_tensor_core.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/t2/t2_a8.h"
#include "ops/linear/t2/t2_dispatch.h"
#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"

#include <algorithm>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

// The integer-A8 policies reach a plain linear for T2 weights, whose integer prefill route lives
// here rather than in a fused op; every other format's dispatcher treats them as A16.
void validate_linear_policy(LinearPolicy policy) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("linear: invalid compute policy");
    }
}

// AllowA8GgmlDecodeMma is the GGML block formats' policy only.
void require_policy_format(QType qtype, LinearPolicy policy) {
    if (allows_ggml_decode_mma(policy) && !is_ggml_block(qtype)) {
        throw std::invalid_argument("linear: AllowA8GgmlDecodeMma admits GGML block-format weights only");
    }
}

// GGML formats register only the Q8_1 (A8) profile: AllowA8, AllowA4 and AllowA8GgmlDecodeMma admit it.
bool ggml_a8_admitted(LinearPolicy policy) { return allows_a8(policy) || allows_ggml_decode_mma(policy); }

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

// sm_70's FP16 cuBLAS prefill route for a T2 weight (detail::cublas_prefill_admits_t2): the ternary
// codes times their group scales materialise exactly in FP16, where the T2 prefill kernels run
// Ampere mma.sync (or the int8 one) under emulation. The vocabulary heads are left out: their
// materialised weight alone would be 2.5 GB, and prefill reads them for the last token only.
constexpr std::int32_t kT2CublasMaxRows = 34816;

bool t2_cublas_admits(LinearPolicy policy, std::int32_t rows, std::int32_t tokens) {
    return allows_cublas_prefill(policy) && tokens >= cublas_prefill_min_tokens(policy) &&
           rows <= kT2CublasMaxRows && detail::cublas_prefill_admits_t2();
}

bool t2_cublas_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                      WorkspaceArena* workspace, cudaStream_t stream) {
    const std::int32_t t = x.ne[1];
    if (workspace == nullptr || !t2_cublas_admits(policy, w.n, t)) { return false; }
    const detail::CublasProjectionDestination destination{out.data, 0, w.n, w.n, 0};
    const detail::CublasProjection parent{&w, &destination, 1};
    if (!detail::w4_cublas_projection_supported(&parent, 1, t) ||
        (t < kCublasPrefillMinTokens && !detail::w4_cublas_projection_fits(*workspace, &parent, 1, t))) {
        return false;
    }
    detail::w4_cublas_projection_launch(x, &parent, 1, *workspace, stream);
    return true;
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    // sm_70 (NINFER_SM70_TENSOR_CORES=0 turns it off): A16 group-format linears of 64+ tokens on the FP16
    // tensor cores instead of the emulated BF16 mma (rowsplit_tensor_core_sm70.h).
    if (detail::rowsplit_tensor_core_linear(x, w, out, policy, workspace, stream)) { return; }
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5_G64_FP16:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6_G64_FP16:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q8_G32_FP16:
        detail::q8_dispatch(x, w, out, policy, stream);
        return;
    case QType::T2_G128_FP16:
        if (t2_cublas_linear(x, w, out, policy, workspace, stream)) { return; }
        if (workspace != nullptr && detail::t2_a8_admits(policy) &&
            detail::t2_a8_supported(w, x.ne[1])) {
            detail::t2_a8_linear(x, w, out, *workspace, stream);
            return;
        }
        detail::t2_dispatch(x, w, out, policy, stream);
        return;
    case QType::BF16:
        if (detail::bf16_tensor_core_linear(x, w, out, workspace, stream)) { return; }
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
        detail::fp8_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ3_S:
    case QType::GGML_Q6_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q4_K:
    case QType::GGML_IQ4_NL:
    case QType::GGML_Q8_0:
    case QType::GGML_Q2_0:
        detail::ggml_require_registered(w.qtype, w.n, w.k, false, ggml_a8_admitted(policy));
        detail::ggml_linear_dispatch(x, w, out, false, allows_ggml_decode_mma(policy), workspace, stream);
        return;
    default:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    require_policy_format(qtype, policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    switch (qtype) {
    case QType::Q4_G64_FP16:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return detail::rowsplit_tensor_core_workspace_bytes(qtype, policy, output_rows, input_rows,
                                                            max_tokens);
    case QType::Q5_G64_FP16:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return detail::rowsplit_tensor_core_workspace_bytes(qtype, policy, output_rows, input_rows,
                                                            max_tokens);
    case QType::Q6_G64_FP16:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return detail::rowsplit_tensor_core_workspace_bytes(qtype, policy, output_rows, input_rows,
                                                            max_tokens);
    case QType::Q8_G32_FP16:
        (void)detail::select_q8_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q8_launch(output_rows, input_rows, max_tokens, policy);
        return detail::rowsplit_tensor_core_workspace_bytes(qtype, policy, output_rows, input_rows,
                                                            max_tokens);
    case QType::T2_G128_FP16:
        (void)detail::select_t2_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_t2_launch(output_rows, input_rows, max_tokens, policy);
        if (t2_cublas_admits(policy, output_rows, max_tokens)) {
            return std::max(detail::t2_a8_workspace_bytes(output_rows, input_rows, policy, max_tokens),
                            detail::w4_cublas_projection_workspace_capacity_bytes(
                                output_rows, input_rows,
                                std::max(min_tokens, cublas_prefill_min_tokens(policy)), max_tokens));
        }
        return detail::t2_a8_workspace_bytes(output_rows, input_rows, policy, max_tokens);
    case QType::BF16:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        // The sm_70 tensor-core route's staging when it is on (the widest call needs the most).
        return detail::sm70_tensor_core_workspace_bytes(output_rows, input_rows, max_tokens);
    case QType::NVFP4:
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
        return detail::fp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ3_S:
    case QType::GGML_Q6_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q4_K:
    case QType::GGML_IQ4_NL:
    case QType::GGML_Q8_0:
    case QType::GGML_Q2_0:
        detail::ggml_require_registered(qtype, output_rows, input_rows, false, ggml_a8_admitted(policy));
        return detail::ggml_linear_workspace_capacity_bytes(qtype, output_rows, input_rows, false,
                                                            min_tokens, max_tokens);
    default:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, policy);
    require_policy_format(w.qtype, policy);
    dispatch_linear(x, w, out, policy, &workspace, stream);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, stream);
}

bool linear_columnwise_supported(const Weight& w) {
    return w.qtype == QType::BF16 && detail::select_bf16_columnwise(w.n, w.k) != nullptr;
}

void linear_columnwise(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, policy);
    require_policy_format(w.qtype, policy);
    const detail::Bf16Launch launch = w.qtype == QType::BF16 ? detail::select_bf16_columnwise(w.n, w.k) : nullptr;
    if (launch == nullptr) { throw std::invalid_argument("linear_columnwise: unsupported weight"); }
    // The one-column route must be the GEMV this launch runs per column.
    if (detail::select_bf16_launch(w.n, w.k, 1, policy) == nullptr) {
        throw std::invalid_argument("linear_columnwise: no one-column route");
    }
    launch(x, w, out, stream);
}

} // namespace ninfer::ops
