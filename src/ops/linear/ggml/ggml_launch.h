#pragma once

#include "core/arena.h"

// Private launchers of the GGML block-format linears (src/ops/linear/ggml). Not a contract: the
// wrappers in linear.cpp and wrapper/linear_add.cpp validate and dispatch through ggml_dispatch.h.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Decode route, 1 <= t <= kGgmlDecodeMaxTokens: one kernel that applies the Q8_1 cast to x in
// shared memory and runs a dp4a GEMV over the weight rows. `residual` selects the LinearAdd
// epilogue (out += W x); otherwise out = W x.
template <QType F>
void ggml_mmvq_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                      std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                      cudaStream_t stream);

// The opt-in int8 tensor-core decode route (ggml_mma_decode.cuh, LinearPolicy::AllowA8GgmlDecodeMma),
// 1 <= t <= kGgmlDecodeMaxTokens: the same Q8_1 cast in shared memory, then mma.sync s8 tiles of 16
// rows by 8 columns in ggml_mma_emulation.h's fixed order. w is 16-byte aligned and n % 16 == 0.
// The staged decode route (sm_70 builds; ggml_mmvq.cuh, mmvq_body's Direct): x cast once into
// `staged` (ggml_mmvq_staged_bytes(k, t) bytes, 16-byte aligned), then the GEMV reads it. Returns
// false, launching nothing, when the build, the format or K does not take it; the caller then runs
// ggml_mmvq_launch, which gives the same bits.
template <QType F>
bool ggml_mmvq_staged_launch(const std::uint8_t* w, const __nv_bfloat16* x, unsigned char* staged,
                             __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                             cudaStream_t stream);

// The staging bytes of one staged call: T * K codes, then T * K / 32 FP32 scales.
inline std::size_t ggml_mmvq_staged_bytes(std::int32_t k, std::int32_t t) {
    return static_cast<std::size_t>(t) * static_cast<std::size_t>(k) +
           static_cast<std::size_t>(t) * static_cast<std::size_t>(k / 32) * 4;
}

template <QType F>
void ggml_mma_decode_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                            std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                            cudaStream_t stream);

// linear_pair's decode route: out1 = W1 x and out2 = W2 x in one launch, each row computed as
// ggml_mmvq_launch computes it. (first, second, n1, n2, k) must satisfy ggml_pair_registered.
void ggml_mmvq_pair_launch(QType first, QType second, const std::uint8_t* w1, const std::uint8_t* w2,
                           const __nv_bfloat16* x, __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1,
                           std::int32_t n2, std::int32_t k, std::int32_t t, cudaStream_t stream);

// The sm_70 tensor-core route of the Q8_0 linears (ggml_q8_hmma.cuh): mma.sync.m8n8k4 over the
// GEMV's Q8_1 cast, with the one-column GEMV's bits in every column. Returns false, launching
// nothing, unless the build is sm_70, NINFER_GGML_Q8_HMMA is not 0, K is 2048 or 4096,
// ggml_q8_hmma_min_tokens(k) <= t <= kGgmlQ8HmmaMaxTokens, N is a multiple of 16 (any N for fp32)
// and w and x are 16-byte aligned. Needs no workspace.
std::int32_t ggml_q8_hmma_min_tokens(std::int32_t k);
bool ggml_q8_hmma_covers(std::int32_t k);
bool ggml_q8_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                         std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream);
bool ggml_q8_hmma_pair_launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x,
                              __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2,
                              std::int32_t k, std::int32_t t, cudaStream_t stream);
bool ggml_q8_hmma_fp32_launch(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n,
                              std::int32_t k, std::int32_t t, cudaStream_t stream);

// Wide route: int8 tensor-core GEMM over the Q8_1 activation in (xq, xd), written by
// ggml_quantize_q8_1_launch. Requires n % 16 == 0 and k % 128 == 0.
template <QType F>
void ggml_mmq_launch(const std::uint8_t* w, const std::int8_t* xq, const float* xd,
                     __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t,
                     bool residual, cudaStream_t stream);

// The small-T Q4_K route (ggml_q4k_small_t.cu): T in [2, kGgmlQ4kSmallTMaxTokens] columns on the
// int8 tensor cores, reading the matrix once, at the registered shapes (kGgmlQ4kSmallTShapes). Needs
// ggml_q4k_small_t_workspace_bytes(n, k, t) of the call's workspace (the activation cast and, for
// narrow matrices, K-split sums), which it takes in a scope of its own.
inline constexpr std::int32_t kGgmlQ4kSmallTMaxTokens = 64;
[[nodiscard]] bool ggml_q4k_small_t_supported(std::int32_t n, std::int32_t k, std::int32_t t);
[[nodiscard]] std::size_t ggml_q4k_small_t_workspace_bytes(std::int32_t n, std::int32_t k,
                                                           std::int32_t t);
void ggml_q4k_small_t_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                             std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                             WorkspaceArena& workspace, cudaStream_t stream);
// Fused small-T Q4_K SwiGLU for a [2 * output_rows, k] gate/up GGML parent at T 2..16
// (registration + split-plan gated by supported): gate and up share each staged activation tile,
// and the reduce writes silu(gate) * up with the same BF16 rounding as linear + silu_mul.
[[nodiscard]] bool ggml_q4k_small_t_swiglu_supported(const Weight& weight, std::int32_t t);
[[nodiscard]] std::size_t ggml_q4k_small_t_swiglu_workspace_bytes(const Weight& weight,
                                                                 std::int32_t t);
void ggml_q4k_small_t_swiglu_launch(const std::uint8_t* w, const __nv_bfloat16* x,
                                    __nv_bfloat16* out, std::int32_t gate_up_n, std::int32_t k,
                                    std::int32_t t, WorkspaceArena& workspace,
                                    cudaStream_t stream);
// The same route with FP32 output (projection_fp32's Q4_K head); no BF16 output rounding.
void ggml_q4k_small_t_launch_fp32(const std::uint8_t* w, const __nv_bfloat16* x, float* out,
                                  std::int32_t n, std::int32_t k, std::int32_t t,
                                  WorkspaceArena& workspace, cudaStream_t stream);

// Grouped small-T launches sharing one BF16 activation and one Q8_1 quantisation across several
// Q4_K weights of the same K and token width. Every entry must take the small-T route at the
// current width; the caller checks eligibility before choosing this path. Outputs match the
// per-weight calls' bits when the split plans are the same.
struct GgmlQ4kSmallTGroupEntry {
    const Weight* weight;
    __nv_bfloat16* out;
};

[[nodiscard]] bool ggml_q4k_small_t_group_supported(
    const GgmlQ4kSmallTGroupEntry* entries, std::int32_t count, std::int32_t k, std::int32_t t);
[[nodiscard]] std::size_t ggml_q4k_small_t_group_workspace_bytes(
    const GgmlQ4kSmallTGroupEntry* entries, std::int32_t count, std::int32_t k, std::int32_t t);
void ggml_q4k_small_t_group_launch(const __nv_bfloat16* x,
                                   const GgmlQ4kSmallTGroupEntry* entries, std::int32_t count,
                                   std::int32_t k, std::int32_t t, WorkspaceArena& workspace,
                                   cudaStream_t stream);

// The prefill Q4_K route (ggml_q4k_gemm.cu): more than kGgmlQ4kSmallTMaxTokens columns at the small-T
// route's shapes whose N is whole 128-row tiles (all but the vocabulary head, which keeps MMQ), with
// the Q8_1 cast's activations. Needs ggml_q4k_gemm_workspace_bytes(k, t) of the
// call's workspace, which it takes in a scope of its own.
[[nodiscard]] bool ggml_q4k_gemm_supported(std::int32_t n, std::int32_t k, std::int32_t t);
[[nodiscard]] std::size_t ggml_q4k_gemm_workspace_bytes(std::int32_t k, std::int32_t t);
void ggml_q4k_gemm_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                          std::int32_t k, std::int32_t t, bool residual, WorkspaceArena& workspace,
                          cudaStream_t stream);

// The width from which the GGML dispatch hands the prefill GEMM's shapes to the rotated int8 cuBLAS
// prefill route (ops/linear_swiglu/q4cublas/w4_cublas_prefill.h) when the call's workspace holds
// its scratch. The route materialises the weight on every call, so narrow calls stay on the GEMM.
// RTX 3090, Glimmer's shapes, us (GEMM / cuBLAS): gate/up 2,428 / 2,832 at 512 columns, 3,504 /
// 3,396 at 768, 20,484 / 11,009 at 4,096; down 1,515 / 1,541 at 512, 2,019 / 1,568 at 768; the
// attention output, the smallest, still 383 / 429 at 768 and 560 / 520 at 1,024.
inline constexpr std::int32_t kGgmlQ4kCublasMinTokens = 256;

// The Q8_1 cast of a BF16 [K,T] activation: xq int8 [T][K] (row t at xq + t k) and one FP32 scale
// per 32 values, xd [T][K / 32]. k % 32 == 0.
void ggml_quantize_q8_1_launch(const __nv_bfloat16* x, std::int32_t k, std::int32_t t,
                               std::int8_t* xq, float* xd, cudaStream_t stream);

} // namespace ninfer::ops::detail
