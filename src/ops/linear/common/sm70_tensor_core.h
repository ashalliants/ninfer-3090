#pragma once
// sm_70 prefill route: a linear on the FP16 tensor cores (cuBLAS HMMA, FP32 accumulation).
//
// Volta's tensor cores take FP16 only; the default prefill kernels there run Ampere's BF16 and int8
// MMA under emulation. In an sm_70 build, BF16 and GGML linears that sm70_tensor_core_admits are
// computed instead as
//
//   out[t][m] = BF16( (sum_k W16[m][k] X16[t][k]) * 2^-e_m * 2^-e_t  [+ out[t][m]] )
//
// where W16 is the weight row in FP16 under a power of two 2^e_m (its absmax lands in [2^14, 2^15)),
// X16 the token's BF16 activations in FP16 under 2^e_t (exact: BF16's 8-bit significand fits FP16's
// 11), and the sum is cuBLAS's FP32 tensor-op GEMM. A BF16 weight converts exactly; a GGML block
// value (code x scale) rounds once to FP16. Against the default routes this drops the integer
// routes' Q8_1 activation cast (an error ~2x the BF16 output rounding) and changes FP32 summation
// order, so the output is close but not bit-identical. NINFER_SM70_TENSOR_CORES=0 restores the
// default routes (A/B runs).
//
// Every buffer, cuBLAS's own workspace included, comes from the call's WorkspaceArena (so two
// streams' calls never share scratch): linear_workspace_capacity_bytes and its LinearAdd and GGML
// counterparts include sm70_tensor_core_workspace_bytes while the route is on. A call whose arena
// has less room left than that keeps the default kernels (reported once on stderr).
#include "core/arena.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kSm70TensorCoreMinTokens = 64;
// The largest weight the route stages (elements): Flash-Next's widest prefill linears are ~33M
// ([12800, 2560]); anything larger (an LM head) keeps the default kernels.
inline constexpr long long kSm70TensorCoreMaxWeight = 33LL << 20;
// Tokens per GEMM: bounds the FP16 activation and FP32 result buffers. A call plans (and needs) room for this slice;
// sm70_staging widens it, up to kSm70TensorCoreMaxSliceTokens, into whatever more room the arena has (fewer, wider
// GEMMs and conversions: a 9.1K-token Qwen4-35B-A3B prefill in 3.07 s instead of 3.37 at 4,096-token calls).
inline constexpr int kSm70TensorCoreSliceTokens    = 512;
inline constexpr int kSm70TensorCoreMaxSliceTokens = 8192;
// cuBLAS's workspace for one GEMM (set per call from the arena; its default pool is per handle,
// which two streams would share).
inline constexpr std::size_t kSm70CublasWorkspaceBytes = std::size_t{4} << 20;

// Whether this build's card takes the FP16 tensor-core routes: every sm_70 build, unless
// NINFER_SM70_TENSOR_CORES=0 (read once). The one switch for all of them: the linears here, attention
// and index scores (qsa), the hyper-connection mix, FP32 projections and the chunked GDN recurrence.
bool sm70_tensor_cores_enabled() noexcept;

// Whether a call of `tokens` tokens on a [rows, k] weight takes the route (ignoring the arena).
inline bool sm70_tensor_core_admits(int rows, int k, int tokens) noexcept {
    // k % 8: FP16 rows on 16-byte boundaries for cuBLAS (the vision fc2's K is 4304).
    return tokens >= kSm70TensorCoreMinTokens && k % 8 == 0 &&
           static_cast<long long>(rows) * k <= kSm70TensorCoreMaxWeight && sm70_tensor_cores_enabled();
}

// The arena bytes one call takes (0 when the route does not admit it); allocation padding included.
inline std::size_t sm70_tensor_core_workspace_bytes(int rows, int k, int tokens) noexcept {
    if (!sm70_tensor_core_admits(rows, k, tokens)) { return 0; }
    const auto aligned          = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::size_t r         = static_cast<std::size_t>(rows), kk = static_cast<std::size_t>(k);
    const std::size_t slice     = static_cast<std::size_t>(std::min(tokens, kSm70TensorCoreSliceTokens));
    const std::size_t accum_b   = (rows % 8 == 0 && tokens >= 512) ? 2 : 4;
    return aligned(r * kk * 2) + aligned(r * 4) + aligned(slice * kk * 2) + aligned(slice * r * accum_b) +
           aligned(slice * 4) + kSm70CublasWorkspaceBytes + 6 * 256;
}

// A bound on sm70_tensor_core_workspace_bytes over every weight whose dimensions are at most
// `max_dim` (for a model's plan, which knows its widest linear but not each shape).
inline std::size_t sm70_tensor_core_workspace_bound(int max_dim, int tokens) noexcept {
    if (tokens < kSm70TensorCoreMinTokens || !sm70_tensor_cores_enabled()) { return 0; }
    const std::size_t d     = static_cast<std::size_t>(max_dim);
    const std::size_t slice = static_cast<std::size_t>(std::min(tokens, kSm70TensorCoreSliceTokens));
    const std::size_t weight = std::min<std::size_t>(d * d, static_cast<std::size_t>(kSm70TensorCoreMaxWeight));
    return weight * 2 + d * 4 + slice * d * 6 + slice * 4 + kSm70CublasWorkspaceBytes + 8 * 256;
}

// One call's buffers, carved from the arena (the caller holds a scope around the call).
struct Sm70Staging {
    __half* weight;         // rows x k
    float* weight_inverse;  // rows
    __half* acts;           // slice x k (may be null when precast acts are passed)
    void* accum;            // slice x rows (__half when accum_f16, else float)
    float* token_inverse;   // slice (may be null when precast acts are passed)
    void* cublas_workspace; // kSm70CublasWorkspaceBytes
    int slice;              // tokens per GEMM (at least min(tokens, kSm70TensorCoreSliceTokens))
    bool accum_f16;         // true when accum holds FP16 scaled by 2^-p (rows % 8 == 0)
};

// Whether the route can launch on `stream` now: false only while the stream is capturing a graph
// and cuBLAS's handle does not exist yet (cublasCreate cannot run under capture). Creates the
// handle otherwise.
bool sm70_tensor_core_can_launch(cudaStream_t stream);

// Carves the staging for a [rows, k] call of `tokens`, or returns false (allocating nothing) when the
// arena's remaining room is below sm70_tensor_core_workspace_bytes; the slice widens into any further room.
// `arena` may be null (false).
bool sm70_staging(WorkspaceArena* arena, int rows, int k, int tokens, Sm70Staging& out);

// Staging for a call whose activations are already cast into external (acts, token_inverse) for all `tokens`.
bool sm70_staging_precast(WorkspaceArena* arena, int rows, int k, int tokens, Sm70Staging& out);

// Casts BF16 x[tokens][k] into FP16 acts[tokens][k] and per-token inverse scales[tokens].
void sm70_tensor_core_cast_x(const void* x, int k, int tokens, __half* acts, float* token_inverse,
                             cudaStream_t stream);

// The GEMM and epilogue above, given the staged weight; x is BF16 [tokens][k], out BF16
// [tokens][rows] (accumulated into when `residual`).
void sm70_tensor_core_gemm(const Sm70Staging& s, int rows, int k, const void* x, int tokens, void* out,
                           bool residual, cudaStream_t stream);

// Same GEMM and epilogue using pre-cast FP16 activations and per-token inverse scales.
void sm70_tensor_core_gemm_precast(const Sm70Staging& s, int rows, int k, const __half* acts,
                                   const float* token_inverse, int tokens, void* out, bool residual,
                                   cudaStream_t stream);

// Fused pair GEMM and split epilogue: staged weight has rows_a + rows_b rows; writes rows [0..rows_a) to out_a
// and [rows_a..rows_a+rows_b) to out_b.
void sm70_tensor_core_gemm_split(const Sm70Staging& s, int rows_a, int rows_b, int k, const void* x, int tokens,
                                 void* out_a, void* out_b, cudaStream_t stream);

// Raw FP16xFP16 -> FP32 cuBLAS tensor-op GEMM: C[n, m] (row-major, i.e. [m, n] col-major) = A[m, k] * B[n, k]^T.
void sm70_gemm_f16_f32_tn(const __half* a, const __half* b, float* c, int m, int n, int k, cudaStream_t stream);

// Raw FP16xFP16 -> FP16 cuBLAS tensor-op GEMM (FP32 accumulation) with scalar alpha: C = alpha * A * B^T.
void sm70_gemm_f16_f16_tn(const __half* a, const __half* b, __half* c, int m, int n, int k, float alpha,
                          cudaStream_t stream);

} // namespace ninfer::ops::detail
