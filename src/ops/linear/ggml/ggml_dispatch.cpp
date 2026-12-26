#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/common/sm70_tensor_core.h"
#include "ops/linear/ggml/ggml_tensor_core_sm70.h"

#include "core/layout.h"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"
#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"
#include "ninfer/card_profile.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

struct Q81Workspace {
    std::int8_t* codes = nullptr;
    float* scales      = nullptr;
};

std::size_t checked_product(std::int32_t a, std::int32_t b) {
    const auto x = static_cast<std::size_t>(a);
    const auto y = static_cast<std::size_t>(b);
    if (y != 0 && x > std::numeric_limits<std::size_t>::max() / y) {
        throw std::overflow_error("ggml linear workspace size overflow");
    }
    return x * y;
}

template <class Arena>
Q81Workspace allocate_q81(Arena& arena, std::int32_t k, std::int32_t t) {
    const DeviceSpan codes  = arena.alloc_bytes(checked_product(k, t), 256);
    const DeviceSpan scales = arena.alloc_bytes(checked_product(k / 32, t) * sizeof(float), 256);
    return {static_cast<std::int8_t*>(codes.data), static_cast<float*>(scales.data)};
}

bool aligned(const void* p, std::uintptr_t alignment) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (alignment - 1)) == 0;
}

void validate_weight(const Weight& w) {
    const GgmlBlock block = ggml_block(w.qtype);
    if (block.values == 0 || w.layout != QuantLayout::GgmlBlocks || w.qdata == nullptr ||
        w.scales != nullptr || w.qhigh != nullptr || w.group != static_cast<std::int32_t>(block.values) ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.k % static_cast<std::int32_t>(block.values) != 0) {
        throw std::invalid_argument("ggml linear: weight must be a ggml_blocks_v1 matrix");
    }
    // IQ4_XS reads its codes as 8-byte words (136-byte blocks keep them 8-byte aligned in an
    // aligned row), Q4_K and Q5_K as 16-byte words (144- and 176-byte blocks); every other format
    // reads two-byte words.
    const std::uintptr_t alignment = w.qtype == QType::GGML_IQ4_XS                                 ? 8
                                     : w.qtype == QType::GGML_Q4_K || w.qtype == QType::GGML_Q5_K ? 16
                                                                                                   : 2;
    if (!aligned(w.qdata, alignment)) {
        throw std::invalid_argument("ggml linear: weight rows are misaligned for their format");
    }
}

// The staged decode route (ggml_launch.h): on by default in sm_70 builds, where it is compiled;
// NINFER_GGML_STAGED=0 keeps the plain kernels (same bits; for A/B runs). Read once.
bool staged_route_enabled() {
    static const bool enabled = kCardProfile.ggml_staged_gemv && [] {
        const char* v = std::getenv("NINFER_GGML_STAGED");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

// The small-T Q4_K route (ggml_q4k_small_t.cu) takes verify widths outside sm_70 builds (whose
// staged and tensor-core routes are tuned there) when the call brings room for its activation cast.
// The int8 tensor-core decode policy keeps its own route.
bool q4k_small_t_route(std::int32_t n, std::int32_t k, std::int32_t t, bool decode_mma,
                       const WorkspaceArena* workspace) {
    return kCardProfile.ggml_q4k_tensor_cores && !decode_mma && workspace != nullptr &&
           ggml_q4k_small_t_supported(n, k, t) &&
           workspace->capacity() - workspace->used() >= ggml_q4k_small_t_workspace_bytes(n, k, t);
}

// The rotated int8 cuBLAS prefill route (ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu) at the
// prefill GEMM's shapes (all of Glimmer's Q4_K linears but the vocabulary head, which prefill reads
// for one token). Its weight is materialised per call, so it opens only from a width where that
// pass is paid back; narrower calls keep the GEMM.
bool ggml_q4k_cublas_shape(std::int32_t n, std::int32_t k) {
    return kCardProfile.ggml_q4k_tensor_cores && ggml_q4k_gemm_supported(n, k, kGgmlQ4kSmallTMaxTokens + 1);
}

// NINFER_GGML_Q4K_CUBLAS=0 keeps the own Q4_K prefill GEMM at every width, for a same-binary A/B
// (off: the route's workspace is not charged either). Read once.
bool ggml_q4k_cublas_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_GGML_Q4K_CUBLAS");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void ggml_q4k_cublas_launch(const Tensor& x, const Weight& w, Tensor& out, bool residual,
                            WorkspaceArena& workspace, cudaStream_t stream) {
    if (residual) {
        w4_cublas_add_launch(x, w, out, workspace, stream);
        return;
    }
    const CublasProjectionDestination destination{out.data, 0, w.n, w.n, 0};
    const CublasProjection parent{&w, &destination, 1};
    w4_cublas_projection_launch(x, &parent, 1, workspace, stream);
}

template <QType F>
void run(const Tensor& x, const Weight& w, Tensor& out, bool residual, bool decode_mma, WorkspaceArena* workspace,
         cudaStream_t stream) {
    const auto* codes = static_cast<const std::uint8_t*>(w.qdata);
    const auto* xb    = static_cast<const __nv_bfloat16*>(x.data);
    auto* ob          = static_cast<__nv_bfloat16*>(out.data);
    const std::int32_t t = x.ne[1];
    if constexpr (F == QType::GGML_Q8_0) {
        // sm_70: the tensor-core route at verify widths, with the decode GEMV's bits (ggml_q8_hmma.cuh).
        if (!(decode_mma && t <= kGgmlDecodeMaxTokens) &&
            ggml_q8_hmma_launch(codes, xb, ob, w.n, w.k, t, residual, stream)) {
            return;
        }
        // Column-exact fallback for Q8_0 shapes outside ggml_q8_hmma (e.g. K = 512 shared_down) at
        // verify widths 9..16 on sm_70: chunk into slices of kGgmlDecodeMaxTokens using ggml_mmvq so
        // every column matches T = 1 bit-for-bit without needing Q8_1 workspace.
        if (kCardProfile.stream_small_t && !decode_mma && t > kGgmlDecodeMaxTokens && t <= kGgmlQ8HmmaMaxTokens) {
            for (std::int32_t first = 0; first < t; first += kGgmlDecodeMaxTokens) {
                const std::int32_t width = std::min(kGgmlDecodeMaxTokens, t - first);
                ggml_mmvq_launch<F>(codes, xb + static_cast<std::size_t>(first) * w.k,
                                    ob + static_cast<std::size_t>(first) * w.n, w.n, w.k, width, residual, stream);
            }
            return;
        }
    }
    if constexpr (F == QType::GGML_Q4_K) {
        // Verify widths (2..16) on the int8 tensor cores; T = 1 keeps the dp4a GEMV.
        if (q4k_small_t_route(w.n, w.k, t, decode_mma, workspace)) {
            ggml_q4k_small_t_launch(codes, xb, ob, w.n, w.k, t, residual, *workspace, stream);
            return;
        }
        if (!decode_mma && workspace != nullptr && ggml_q4k_cublas_route(w, t) &&
            w4_cublas_prefill_fits(*workspace, w.n, w.k, t)) {
            ggml_q4k_cublas_launch(x, w, out, residual, *workspace, stream);
            return;
        }
        // Prefill widths (more than 16 columns) at the same shapes: MMQ's activations, fewer instructions per product.
        if (kCardProfile.ggml_q4k_tensor_cores && !decode_mma && workspace != nullptr && ggml_q4k_gemm_supported(w.n, w.k, t) &&
            workspace->capacity() - workspace->used() >= ggml_q4k_gemm_workspace_bytes(w.k, t)) {
            ggml_q4k_gemm_launch(codes, xb, ob, w.n, w.k, t, residual, *workspace, stream);
            return;
        }
    }
    if (t <= kGgmlDecodeMaxTokens) {
        if (decode_mma) {
            // The ring stages each row's chunks from the 16-byte unit holding their first byte, so the
            // matrix must start on one (it then ends on one too: every registered N is a multiple of 16).
            if (!aligned(w.qdata, 16)) {
                throw std::invalid_argument(
                    "ggml linear: the int8 tensor-core decode route (AllowA8GgmlDecodeMma) needs a 16-byte aligned weight");
            }
            ggml_mma_decode_launch<F>(codes, xb, ob, w.n, w.k, t, residual, stream);
            return;
        }
        if (t >= 2 && workspace != nullptr && staged_route_enabled()) {
            // The staging comes from the call's workspace; a call without room keeps the plain route.
            const std::size_t need = ggml_mmvq_staged_bytes(w.k, t);
            if (workspace->capacity() - workspace->used() >= need + 256) {
                auto scope   = workspace->scope();
                auto* staged = static_cast<unsigned char*>(workspace->alloc_bytes(need, 256).data);
                if (ggml_mmvq_staged_launch<F>(codes, xb, staged, ob, w.n, w.k, t, residual, stream)) { return; }
            }
        }
        ggml_mmvq_launch<F>(codes, xb, ob, w.n, w.k, t, residual, stream);
        return;
    }
    if (ggml_tensor_core_linear(x, w, out, residual, workspace, stream)) { return; }
    if (workspace == nullptr) {
        throw std::invalid_argument("ggml linear: T > 8 requires caller workspace");
    }
    auto scope         = workspace->scope();
    const auto scratch = allocate_q81(*workspace, w.k, t);
    ggml_quantize_q8_1_launch(xb, w.k, t, scratch.codes, scratch.scales, stream);
    ggml_mmq_launch<F>(codes, scratch.codes, scratch.scales, ob, w.n, w.k, t, residual, stream);
}

} // namespace

bool ggml_q4k_cublas_route(const Weight& w, std::int32_t t) {
    return ggml_q4k_cublas_enabled() && t >= kGgmlQ4kCublasMinTokens &&
           ggml_q4k_cublas_shape(w.n, w.k) && w4_cublas_prefill_supported(w, t);
}

void ggml_require_registered(QType format, std::int32_t n, std::int32_t k, bool linear_add,
                             bool a8_admitted) {
    if (!ggml_linear_registered(format, n, k, linear_add)) {
        throw std::invalid_argument(std::string(linear_add ? "linear_add" : "linear") +
                                    ": unsupported GGML format/shape");
    }
    if (!a8_admitted) {
        throw std::invalid_argument(
            std::string(linear_add ? "linear_add" : "linear") +
            ": GGML formats register only the Q8_1 (A8) profile; the policy must admit A8");
    }
}

std::size_t ggml_decode_staging_bytes(QType format, std::int32_t k, std::int32_t max_tokens) {
    const bool affine = format == QType::GGML_Q4_K || format == QType::GGML_Q5_K;
    if (!staged_route_enabled() || affine || max_tokens < 2 || max_tokens > kGgmlDecodeMaxTokens ||
        (k != 6144 && k != 2560 && k != 4096)) {
        return 0;
    }
    // The call's allocation and the alignment slack of the arena it comes from.
    return (ggml_mmvq_staged_bytes(k, max_tokens) + 255) / 256 * 256 + 256;
}

std::size_t ggml_linear_workspace_capacity_bytes(QType format, std::int32_t n, std::int32_t k,
                                                 bool linear_add, std::int32_t min_tokens,
                                                 std::int32_t max_tokens) {
    if (!ggml_linear_registered(format, n, k, linear_add)) {
        throw std::invalid_argument("ggml linear workspace: unsupported GGML format/shape");
    }
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("ggml linear workspace: invalid token interval");
    }
    // The small-T Q4_K route's activation cast at the widest verify width the interval reaches.
    std::size_t small_t = 0;
    if (kCardProfile.ggml_q4k_tensor_cores && format == QType::GGML_Q4_K && max_tokens >= 2 &&
        ggml_q4k_small_t_supported(n, k, std::min(max_tokens, kGgmlQ4kSmallTMaxTokens))) {
        small_t = ggml_q4k_small_t_workspace_bytes(n, k, std::min(max_tokens, kGgmlQ4kSmallTMaxTokens));
    }
    if (max_tokens <= kGgmlDecodeMaxTokens) {
        return std::max(small_t, ggml_decode_staging_bytes(format, k, max_tokens));
    }
    // The cuBLAS route's materialised weight, activations and output tile at the widest call.
    if (ggml_q4k_cublas_enabled() && format == QType::GGML_Q4_K && ggml_q4k_cublas_shape(n, k) &&
        max_tokens >= kGgmlQ4kCublasMinTokens) {
        small_t =
            std::max(small_t, w4_cublas_prefill_workspace_capacity_bytes(
                                  n, k, std::max(min_tokens, kGgmlQ4kCublasMinTokens), max_tokens));
    }
    // The prefill Q4_K route's activation cast at the widest call.
    if (kCardProfile.ggml_q4k_tensor_cores && format == QType::GGML_Q4_K && ggml_q4k_gemm_supported(n, k, max_tokens)) {
        small_t = std::max(small_t, ggml_q4k_gemm_workspace_bytes(k, max_tokens));
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_q81(layout, k, max_tokens);
    // The sm_70 tensor-core route's staging when it is on (the widest call needs the most).
    return std::max({small_t, layout.peak_bytes(1), sm70_tensor_core_workspace_bytes(n, k, max_tokens)});
}

void ggml_linear_dispatch(const Tensor& x, const Weight& w, Tensor& out, bool residual, bool decode_mma,
                          WorkspaceArena* workspace, cudaStream_t stream) {
    validate_weight(w);
    switch (w.qtype) {
    case QType::GGML_IQ4_XS:
        return run<QType::GGML_IQ4_XS>(x, w, out, residual, decode_mma, workspace, stream);
    case QType::GGML_IQ3_S:
        return run<QType::GGML_IQ3_S>(x, w, out, residual, decode_mma, workspace, stream);
    case QType::GGML_Q6_K:
        return run<QType::GGML_Q6_K>(x, w, out, residual, decode_mma, workspace, stream);
    case QType::GGML_Q5_K:
        return run<QType::GGML_Q5_K>(x, w, out, residual, decode_mma, workspace, stream);
    case QType::GGML_Q4_K:
        return run<QType::GGML_Q4_K>(x, w, out, residual, decode_mma, workspace, stream);
    case QType::GGML_IQ4_NL:
        return run<QType::GGML_IQ4_NL>(x, w, out, residual, decode_mma, workspace, stream);
    case QType::GGML_Q8_0:
        return run<QType::GGML_Q8_0>(x, w, out, residual, decode_mma, workspace, stream);
    case QType::GGML_Q2_0:
        return run<QType::GGML_Q2_0>(x, w, out, residual, decode_mma, workspace, stream);
    default:
        break;
    }
    throw std::invalid_argument("ggml linear: format has no linear implementation");
}

std::int32_t ggml_pair_max_tokens(const Weight& first, const Weight& second) noexcept {
    if (first.qtype == QType::GGML_Q8_0 && second.qtype == QType::GGML_Q8_0 && first.k == second.k &&
        ggml_q8_hmma_covers(first.k) && first.n % 16 == 0 && second.n % 16 == 0 && aligned(first.qdata, 16) &&
        aligned(second.qdata, 16)) {
        return kGgmlQ8HmmaMaxTokens;
    }
    return kGgmlDecodeMaxTokens;
}

void ggml_pair_dispatch(const Tensor& x, const Weight& first, const Weight& second, Tensor& first_out,
                        Tensor& second_out, cudaStream_t stream) {
    validate_weight(first);
    validate_weight(second);
    const std::int32_t t = x.ne[1];
    if (first.k != second.k || !ggml_pair_registered(first.qtype, second.qtype, first.n, second.n, first.k)) {
        throw std::invalid_argument("linear_pair: unsupported GGML format pair or shape");
    }
    if (first.qtype == QType::GGML_Q8_0 && second.qtype == QType::GGML_Q8_0 &&
        ggml_q8_hmma_pair_launch(static_cast<const std::uint8_t*>(first.qdata),
                                 static_cast<const std::uint8_t*>(second.qdata),
                                 static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(first_out.data),
                                 static_cast<__nv_bfloat16*>(second_out.data), first.n, second.n, first.k, t, stream)) {
        return; // sm_70's tensor-core route (ggml_q8_hmma.cuh), the decode GEMV's bits
    }
    if (t < 1 || t > kGgmlDecodeMaxTokens) {
        throw std::invalid_argument(t > kGgmlDecodeMaxTokens && t <= ggml_pair_max_tokens(first, second)
                                        ? "linear_pair: 9 to 16 GGML columns need a 16-byte-aligned input"
                                        : "linear_pair: GGML weights take 1 to 8 columns (16 for Q8_0 on sm_70)");
    }
    ggml_mmvq_pair_launch(first.qtype, second.qtype, static_cast<const std::uint8_t*>(first.qdata),
                          static_cast<const std::uint8_t*>(second.qdata), static_cast<const __nv_bfloat16*>(x.data),
                          static_cast<__nv_bfloat16*>(first_out.data), static_cast<__nv_bfloat16*>(second_out.data),
                          first.n, second.n, first.k, t, stream);
}

} // namespace ninfer::ops::detail
