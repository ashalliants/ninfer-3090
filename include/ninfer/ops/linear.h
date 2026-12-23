#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/card_profile.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * @brief Linear calls since process start that the sm_70 FP16 tensor-core route
 * (off with NINFER_SM70_TENSOR_CORES=0) handed back to the default kernels because the call's workspace
 * was short of its staging. Zero on every other architecture. The ops library does not log
 * (docs/maintainer/logging.md); an owner with a diagnostic channel reports a rise.
 */
std::uint64_t sm70_tensor_core_fallbacks() noexcept;

/**
 * @brief Permitted private activation-compute profiles for a linear projection.
 *
 * The policy constrains private route selection; it does not select a kernel or prescribe a
 * particular MMA instruction. The public activation and output tensors remain BF16 for every
 * policy.
 */
enum class LinearPolicy : std::uint8_t {
    A16Only, ///< Admit only A16 compute profiles.
    AllowA8, ///< Admit either A16 or A8 compute profiles.
    AllowA4, ///< Admit A16, A8 or A4 compute profiles.
    /// Admit either A16 or integer-A8 compute profiles. Distinct from AllowA8, which selects the
    /// FP8 activation path against FP8 weights; this one quantises activations to s8 with one
    /// scale per weight group and feeds groupwise-int weights to the integer tensor cores. Held
    /// to the same A8 activation allowance.
    AllowA8Int,
    /// AllowA8Int plus the integer small-T route for the 27B gate_up at decode and verify widths
    /// (ops/linear/q4/q4_small_t_mma_i8.cuh). Separate because that route is a quality trade the
    /// prefill one is not asked to carry: it applies s8 activation quantisation to every decode
    /// step rather than to full prefill tiles only, so it is opt-in per engine.
    AllowA8IntDecode,
    /// AllowA8Int plus the cuBLAS prefill route at wide token counts: the weight is materialised as
    /// int8 with one scale per row and the GEMM handed to cuBLAS, which runs it about twice as fast
    /// as this fork's own integer mainloop can. It is a further quality trade -- per-row weight
    /// scales and per-token activation scales, where the integer route carries per-group ones -- so
    /// it is opt-in per engine, and it falls back to AllowA8Int below the width where it pays.
    AllowPrefillCublas,
    /// The lossy-prefill scout's int4 route (docs/maintainer/lossy-long-prefill.md, "Int4 scout
    /// GEMMs"): AllowA8Int, except that wherever the integer-A8 prefill route would run on a
    /// Q4_G64_FP16 matrix, the activations are quantised to int4 per 64-wide group instead
    /// (quantize_a4_g64 + q4_a4_linear). Q5 matrices keep the integer-A8 route. Only
    /// linear_swiglu, linear_add and the split attn_input_proj / gdn_input_proj forms admit it;
    /// every other Op rejects it. It never comes from an artifact or an engine option: the Qwen3.5
    /// Program writes it only into the scout's own copy of the layer parameters, because its
    /// rounding is acceptable only where the result is a ranking, never a model output.
    ScoutA4Int,
    /// AllowA8 for the GGML block formats plus their int8 tensor-core decode route at T <= 8
    /// (ops/linear/ggml/ggml_mma_decode.cuh, --ggml-decode-mma). The same Q8_1 cast and exact
    /// integer products as AllowA8's dp4a route, scaled and summed in a different fixed order, so the
    /// outputs differ from AllowA8's in their FP32 rounding (both are column invariant). Opt-in per
    /// engine. Only GGML block-format weights admit it: Linear and LinearAdd reject it for every
    /// other format, and wider calls (T > 8) take AllowA8's route.
    AllowA8GgmlDecodeMma,
    /// AllowPrefillCublas for a prefill-phase call: the same routes, with the cuBLAS route admitted
    /// from kCublasPrefillNarrowMinTokens instead of kCublasPrefillMinTokens. Never stored in a
    /// weight's parameters: the model's prefill layers derive it per call through
    /// prefill_phase_policy, so decode and verify rounds -- which share the weights and policies --
    /// keep the wide gate, their workspace and their numerics.
    AllowPrefillCublasNarrow,
};

/// The policies every Linear-family Op accepts. ScoutA4Int is deliberately absent: only the four
/// Ops named on it admit it, and each lists it explicitly.
[[nodiscard]] constexpr bool valid_linear_policy(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::A16Only || policy == LinearPolicy::AllowA8 ||
           policy == LinearPolicy::AllowA4 || policy == LinearPolicy::AllowA8Int ||
           policy == LinearPolicy::AllowA8IntDecode || policy == LinearPolicy::AllowPrefillCublas ||
           policy == LinearPolicy::AllowA8GgmlDecodeMma ||
           policy == LinearPolicy::AllowPrefillCublasNarrow;
}

[[nodiscard]] constexpr bool allows_a8(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::AllowA8 || policy == LinearPolicy::AllowA4;
}

[[nodiscard]] constexpr bool allows_a4(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::AllowA4;
}

/// Integer-A8 (s8 activation, groupwise-int weight) profiles. Never implies the FP8 A8 path.
[[nodiscard]] constexpr bool allows_a8_int(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::AllowA8Int || policy == LinearPolicy::AllowA8IntDecode ||
           policy == LinearPolicy::AllowPrefillCublas || policy == LinearPolicy::ScoutA4Int ||
           policy == LinearPolicy::AllowPrefillCublasNarrow;
}

/// The scout's int4-activation route for Q4_G64_FP16 matrices (LinearPolicy::ScoutA4Int).
[[nodiscard]] constexpr bool allows_scout_a4(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::ScoutA4Int;
}

/// The GGML block formats' int8 tensor-core decode route (GGML weights only).
[[nodiscard]] constexpr bool allows_ggml_decode_mma(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::AllowA8GgmlDecodeMma;
}

/// valid_linear_policy for the Ops whose weights are never GGML block formats (the
/// hyper-connection mix, the FP8 and NVFP4 GDN plans, the NVFP4 SwiGLU): AllowA8GgmlDecodeMma
/// names a GGML-only route, so they refuse it at their own check instead of a later Linear doing
/// so mid-call.
[[nodiscard]] constexpr bool valid_dense_linear_policy(LinearPolicy policy) noexcept {
    return valid_linear_policy(policy) && !allows_ggml_decode_mma(policy);
}

/// The cuBLAS prefill route. Only ever admitted above `kCublasPrefillMinTokens`, because its
/// dequantise pass is weight-sized and has to be amortised over the tokens in the call.
[[nodiscard]] constexpr bool allows_cublas_prefill(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::AllowPrefillCublas ||
           policy == LinearPolicy::AllowPrefillCublasNarrow;
}

/// Below this width the route can lose to the route it replaces: the dequantise pass costs the same
/// whatever the token count, so a narrow call pays for it without the GEMM to amortise it. Measured
/// on the 27B shapes (RTX 3090, ninfer_w4_cublas_prefill_bench), the route it replaces below 512 is
/// the A8 integer mainloop only at multiples of 128 and the A16 mainloop everywhere else. Against
/// that, the cuBLAS route wins on every shape from 72 unaligned tokens (1.1-1.9x), and from 129 to
/// 511 by 1.4-2.8x unaligned and 0.99-1.9x at the aligned 256 and 384. The one real loss above 64
/// is an aligned 128, where it runs gate_up at 0.74x of the A8 route.
///
/// 129 is also the floor this gate may not go below: a decode or verify round runs up to
/// kMaximumConcurrency lanes of draft window + 1 tokens, 8 x 16 = 128 columns, through these same
/// Ops and policies, and those widths must stay off the route (startup.cpp asserts it).
inline constexpr std::int32_t kCublasPrefillMinTokens = 129;

/// The route's gate for a prefill-phase call (LinearPolicy::AllowPrefillCublasNarrow). On sm_70 the
/// routes below the wide gate ran emulated mma at ~12 ms per token per pass of the 27B against the
/// route's ~90 ms per pass (its weight-sized dequantise) plus well under a millisecond per token;
/// the streaming GEMV now takes 1..64 tokens of the Q4/Q5 weights (tensor-core tiles of 32 and 16
/// tokens, ops/linear/common/stream_tile_gemm.cuh; kStreamGemvMaxTokens), so the narrow gate starts
/// above it. Qwen3.8-27B prefill on a V100: the route ran 48 / 64 / 96 / 128 tokens at 196 / 262 /
/// 321 / 416 tok/s against ~355 for the tiles, so the crossover is near 100 tokens; 65 keeps the
/// tiles to whole multiples of their widths' useful range.
/// Elsewhere the narrow gate is the wide one (the int8 route loses at narrow aligned widths on the
/// 3090: see above).
inline constexpr std::int32_t kCublasPrefillNarrowMinTokens =
    kCardProfile.cublas_prefill_narrow_min_tokens != 0 ? kCardProfile.cublas_prefill_narrow_min_tokens
                                                       : kCublasPrefillMinTokens;

/// The width from which `policy` admits the cuBLAS prefill route.
[[nodiscard]] constexpr std::int32_t cublas_prefill_min_tokens(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::AllowPrefillCublasNarrow ? kCublasPrefillNarrowMinTokens
                                                            : kCublasPrefillMinTokens;
}

/// The policy a prefill-phase call uses: the weight's own, except that the cuBLAS route opens to
/// prefill widths below the wide gate.
[[nodiscard]] constexpr LinearPolicy prefill_phase_policy(LinearPolicy policy) noexcept {
    return policy == LinearPolicy::AllowPrefillCublas ? LinearPolicy::AllowPrefillCublasNarrow
                                                      : policy;
}

/**
 * Returns the caller-owned transient capacity required by Linear for every T in the inclusive
 * `[min_tokens,max_tokens]` interval. Invalid registered profiles, policies, or intervals throw;
 * a legal route that requires no transient storage returns zero.
 */
[[nodiscard]] std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                          std::int32_t input_rows,
                                                          LinearPolicy policy,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens);

/**
 * @brief Applies a bias-free matrix projection independently to every input column.
 *
 * @details The ideal mathematical result is
 *
 * @f[
 *   \mathrm{ideal}_{n,t} =
 *   \sum_{k=0}^{K-1}
 *     \mathrm{FP32Dequant}(w)_{n,k}\,\mathrm{FP32}(x_{k,t}).
 * @f]
 *
 * `out` stores a BF16 approximation of this ideal result under the named numerical criterion for
 * the selected private activation-compute path.
 *
 * @par Logical tensors and layout
 * `x` is contiguous, non-null, 16-byte-aligned BF16 `[K,T]`, `w` has logical shape `[N,K]`, and
 * `out` is contiguous, non-null, 16-byte-aligned BF16 `[N,T]`. Every logical extent is positive;
 * in particular, `T=0` is invalid rather than a no-op. Dimension zero is stored fastest. The Op has
 * no bias, activation, residual addition, or transpose mode.
 *
 * @par Supported execution domain
 * Registered execution uses RowSplit Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16, or Q8_G32_FP16 weights
 * with FP16 scales, block-scaled NVFP4 weights, row-scaled FP8_E4M3FN_ROW_BF16 weights, plus
 * registered contiguous BF16 problems. Each format owns a finite registry of exact physical
 * weight problems and selects its kernel internally; a valid encoding and alignment do not imply
 * arbitrary N/K support. FP8 currently registers `[N,K]` in `{[14336,5120], [16384,5120],
 * [34816,5120], [248320,5120], [5120,6144], [5120,17408]}` at every positive T. The current NVFP4
 * problems register the five non-vocabulary FP8 geometries and accept every positive T. Q8 and
 * BF16 register the exact physical N/K problems in their format-owned shape registries. Text/MTP
 * problems accept every positive column extent T. Registered Vision problems accept raw-patch P in
 * `{4,8,...,131072}` or merged-token V in `[1,32768]`; a matrix column does not inherently
 * represent a text token. FP32 is unsupported.
 *
 * GGML block formats in layout `ggml_blocks_v1` (tensor-formats.md Section 3.5) register the dense
 * projections of Qwen3.8-Flash-Next's GGUF packs at every positive T: GGML_IQ4_XS, GGML_IQ3_S,
 * GGML_Q6_K, GGML_Q5_K and GGML_Q4_K at `[N,K]` in `{[10240,2560], [6144,2560], [12288,2560],
 * [512,2560], [2560,6144], [640,2560]}`, GGML_Q8_0 at `[10240,2560]`, `[6144,2560]`, `[640,2560]` and
 * `[2560,640]` (Unsloth's UD-IQ3_XXS pack stores one layer's GDN qkv and z and shared-expert gate and
 * up in Q8_0, and every shared-expert down), and GGML_IQ4_NL and GGML_Q2_0 at `[2560,640]`.
 * Muse Glimmer 1.5's GGML_Q4_K projections are registered too: `[8704,6656]`, `[6656,4096]`,
 * `[39936,6656]`, `[19968,6656]`, `[6656,19968]` and its head `[202048,6656]`; the full list,
 * with the DeepSeek-V4.1-Flash and Qwen4 problems, is kGgmlLinearShapes (ops/linear/ggml/ggml_shapes.h).
 * The weight view is the codes-only native form (no scale or high plane); IQ4_XS rows are 8-byte
 * aligned, Q4_K and Q5_K rows 16-byte aligned, the others 2-byte aligned. Under
 * AllowA8GgmlDecodeMma the matrix (its first row) must also be 16-byte aligned for T <= 8.
 *
 * @par Numerical contract
 * Test fixture code materializes the persistent weight as its logical FP32 dequantized matrix.
 * The one Linear oracle accepts that matrix and the FP32 values represented by the BF16 activation,
 * evaluates every complete dot product with naive FP64 accumulation, and retains the FP64 result.
 * The BF16 output is promoted and compared against that result. Output representation,
 * accumulator precision, activation quantization, staging, reduction order, and kernel schedule
 * are private implementation effects covered by the named tolerance for the selected
 * activation-compute path; none is copied into the oracle. Kernel, schedule, template instance,
 * host launcher, and T region do not create separate criteria inside one path.
 *
 * GGML block formats are the exception: their activation enters through the Q8_1 cast, a semantic
 * boundary of these formats, so the ideal result replaces `FP32(x)` with its cast. For every column
 * t and every group of 32 consecutive k (k = 32g..32g+31), with a = max |FP32(x_{k,t})| over the
 * group, d = a / 127 and q_{k,t} = rint(FP32(x_{k,t}) * (127 / a)) -- FP32 divisions and product,
 * rounding to nearest with ties to even, saturated to [-127, 127], q = 0 when a = 0; a group with
 * a < 2^-100 (where 127 / a would overflow) first scales a and x by 2^100, which is exact -- the
 * ideal is
 * `sum_k FP32Dequant(w)_{n,k} * q_{k,t} * d_{g,t}` evaluated exactly. The oracle applies the same
 * cast to the represented activation; FP32Dequant is ggml's reference `dequantize_row_*`.
 * Non-finite activations give unspecified results.
 *
 * @par Compute policy
 * `policy` specifies the permitted private activation-compute set. A permission does not require a
 * corresponding low-precision route: the resolved plan may remain A16 when that is the qualified
 * choice. Every policy permits the existing A16 implementations of BF16 and Q4/Q5/Q6/Q8.
 * FP8 accepts all three policies; AllowA8 and AllowA4 permit the private resolver to select a
 * qualified A16 or A8 route for the registered problem and T. FP8 `[248320,5120]` retains A16
 * compute under every policy at every positive T. NVFP4 uses A16 for A16Only and
 * AllowA8; AllowA4 permits the private resolver to select either a qualified A16 route or
 * activation quantization to NVFP4 at every positive T. GGML block formats register only the Q8_1
 * (A8) profile above: AllowA8 and AllowA4 admit it, and A16Only, including the A16 convenience
 * overload, is rejected for them. AllowA8GgmlDecodeMma admits the same profile and, at T <= 8,
 * selects the int8 tensor-core decode route instead of the dp4a one: the same cast and the same
 * exact int32 products per 32 values, each sub-block's term fma(c * d, float(P), partial) added
 * into 32 lane partials and those reduced by a fixed butterfly (ops/linear/ggml/ggml_mma_emulation.h),
 * so a column's bits depend on neither T nor its position; at T > 8 it is AllowA8. It is admitted
 * for GGML block formats only; every other format rejects it. The selected route depends only on
 * the registered problem, the policy and T.
 *
 * @par Workspace
 * `workspace` is caller-owned call-scoped transient storage sized by
 * linear_workspace_capacity_bytes(). It must not overlap x, any weight plane, or out. Linear does
 * not allocate device memory internally.
 *
 * @param[in] x Contiguous, non-null, 16-byte-aligned BF16 input matrix `[K,T]`.
 * @param[in] w Logical weight matrix `[N,K]` in a registered persistent format and layout.
 * @param[out] out Contiguous, non-null, 16-byte-aligned BF16 output matrix `[N,T]`. It must not
 * overlap `x` or any weight plane.
 * @param[in] policy Permitted private activation-compute profiles.
 * @param[in,out] workspace Caller-owned transient arena.
 * @param[in] stream CUDA stream on which execution is enqueued.
 */
void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream);

/**
 * @brief Applies the A16-only form of the bias-free matrix projection.
 *
 * @details This overload admits only A16 compute and requires no transient workspace. All tensor,
 * weight, aliasing, and execution-domain requirements of the policy-bearing overload apply.
 *
 * @param[in] x Contiguous BF16 input matrix `[K,T]`.
 * @param[in] w Logical weight matrix `[N,K]` in a registered persistent format and layout.
 * @param[out] out Contiguous BF16 output matrix `[N,T]`.
 * @param[in] stream CUDA stream on which execution is enqueued.
 */
void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

/**
 * linear_columnwise: out[:, t] = linear(x[:, t], w) for every column t, each column bit for bit the
 * output of a one-column linear() call with the same policy (not the T-column route, whose
 * arithmetic differs), in one launch. Supported for the weights linear_columnwise_supported()
 * accepts (BF16 [96, 2560], Qwen3.8-Flash-Next's GDN control projection); throws otherwise.
 * Shapes, contiguity and alignment as linear(). Stream-ordered, graph capturable, no workspace.
 */
[[nodiscard]] bool linear_columnwise_supported(const Weight& w);
void linear_columnwise(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy, cudaStream_t stream);

// Fused silu_mul(gate, up) + Q8_0 K=512 down projection for decode/verify widths T <= 16 (bit-exact
// to silu_mul followed by linear, eliminating the intermediate kernel launch and HBM round-trip).
[[nodiscard]] bool linear_swiglu_q8_k512(const Tensor& gate, const Tensor& up, const Weight& w, Tensor& out,
                                         cudaStream_t stream);

} // namespace ninfer::ops
