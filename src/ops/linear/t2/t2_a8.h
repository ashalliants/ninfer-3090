#pragma once

// Integer-activation routes for T2G128 row-split weights (the codes are exact int8 {-1, 0, +1};
// the activations are quantised to int8 with one scale per token and 64- or 128-wide group): the
// small-T kernel of t2_small_t_i8.cuh for T in [kT2I8SmallMinTokens, kT2I8SmallMaxTokens], and
// above it, from t2_a8_min_tokens() up, the tile GEMM of t2_prefill_i8.cuh, which pads T to a
// multiple of 64 internally (NINFER_T2_A8_TILE=off: the shared int8 GEMM of
// ops/common/rowsplit_a8_mma.cuh with the ternary codec).

#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr std::int32_t kT2A8MinTokens = 64;
// The widths the small-T kernel takes by default; NINFER_T2_I8_SMALL=off|lo,hi overrides them.
inline constexpr std::int32_t kT2I8SmallMinTokens = 1;
inline constexpr std::int32_t kT2I8SmallMaxTokens = 192;
// kT2A8MinTokens, or NINFER_T2_A8_MIN when it is set (benchmark A/B of the crossover).
[[nodiscard]] std::int32_t t2_a8_min_tokens();

[[nodiscard]] bool t2_a8_admits(LinearPolicy policy);
// Whether the small-T band runs the dp4a kernel of t2_small_t_dp4a.cuh: sm_70 builds, where the
// m16n8k32 s8 mma of t2_small_t_i8.cuh is emulated, unless NINFER_SM70_T2_DP4A=0.
[[nodiscard]] bool t2_a8_small_t_dp4a();
[[nodiscard]] bool t2_a8_shape_supported(std::int32_t output_rows, std::int32_t input_rows);
[[nodiscard]] bool t2_a8_supported(const Weight& w, std::int32_t tokens);
// Activation planes for T in [1, max_tokens]; zero when no admitted call can take the route.
[[nodiscard]] std::size_t t2_a8_workspace_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                LinearPolicy policy, std::int32_t max_tokens);

// Bytes of one quantised activation plane pair for T up to max_tokens.
[[nodiscard]] std::size_t t2_a8_activation_bytes(std::int32_t input_rows, std::int32_t max_tokens);

// Records into `layout` exactly the planes t2_a8_quantize allocates for `tokens`; false when no
// integer route takes that width.
bool t2_a8_layout_activations(WorkspaceLayoutBuilder& layout, std::int32_t input_rows,
                              std::int32_t tokens);

// x quantised once for several T2 GEMMs over the same activations; the planes live in the caller's
// workspace scope.
struct T2A8Activations {
    const std::int8_t* codes;
    const __half* scales;
    std::int32_t tokens;
    std::int32_t input_rows;
};

[[nodiscard]] T2A8Activations t2_a8_quantize(const Tensor& x, WorkspaceArena& workspace,
                                             cudaStream_t stream);

// sm_70 decode: the producer of a T2 small-T activation (the Hadamard-rotating norm / SwiGLU /
// gate kernels) can write the s8 codes and group-64 scales t2_a8_quantize would compute from its
// BF16 output, in the same pass, so the next t2_a8_quantize of exactly that tensor launches
// nothing. t2_a8_prequant_claim(out) is called by such a producer's launcher right before its
// launch: it returns the planes to write (null when the fusion does not apply: not sm_70 / dp4a,
// NINFER_SM70_T2_PREQUANT=0, T > kT2PrequantMaxTokens, an unregistered K) and records `out` as
// pending. The record is consumed by the next t2_a8_quantize call if its x is `out` with the same
// shape, and dropped by any other call. The planes are two device-resident slots allocated when
// the T2 workspace is planned (before any graph capture), so they are not workspace-scoped.
inline constexpr std::int32_t kT2PrequantMaxTokens = 8;
struct T2A8PrequantSink {
    std::int8_t* codes = nullptr; // [T, K] token-major
    __half* scales     = nullptr; // [K / 64, kT2I8MaxColumns]
};
// k: the activation width the consumer will see (out viewed as [k, T]).
[[nodiscard]] T2A8PrequantSink t2_a8_prequant_claim(const Tensor& out, std::int32_t k);
// One pass over a parent weight: rows [0, split) go to first[first_offset + row, t], the rest to
// second[second_offset + row - split, t].
void t2_a8_project_split(const T2A8Activations& x, const Weight& w, Tensor& first,
                         std::int32_t first_offset, std::int32_t split, Tensor& second,
                         std::int32_t second_offset, cudaStream_t stream);

struct T2A8Split {
    const Weight& weight;
    Tensor& first;
    std::int32_t first_offset;
    std::int32_t split;
    Tensor& second;
    std::int32_t second_offset;
};

// Both parents of a split projection over the same activations: one launch on the small-T route,
// one per parent on the prefill route.
void t2_a8_project_split_pair(const T2A8Activations& x, const T2A8Split& a, const T2A8Split& b,
                              cudaStream_t stream);

void t2_a8_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream);
void t2_a8_linear_add(const Tensor& x, const Weight& w, Tensor& residual, WorkspaceArena& workspace,
                      cudaStream_t stream);

} // namespace ninfer::ops::detail
