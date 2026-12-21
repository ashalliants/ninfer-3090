#pragma once

#include "ops/linear/bf16/bf16_launch.h"

#include <cstdint>

// Kept apart from bf16_shapes.h so that adding a NemoChonk shape rebuilds only the NemoChonk tables.
namespace ninfer::ops::detail {

// NemoChonk (shapes/nemochonk_*.cu, ladder in shapes/nemochonk_ladder.cuh). Calls of up to
// kNemochonkBf16DecodeTokens columns take one tier, so a column's result does not depend on T or its position.
inline constexpr std::int32_t kNemochonkBf16DecodeTokens = 16;
// K = 3072 (the hidden size): the fused GDP input (q, k, v, gate, decay, beta: 18528 rows), the dense FFN's up
// (12288), GDP k (9216), v (4608), DSA q and the shared expert's up (4096), GDP q (3072), the GDP output gate
// (1536), the latent down projection (768), the indexer query and DSA k + v (512), DSA k or v (256).
[[nodiscard]] Bf16Launch select_bf16_n18528_k3072(std::int32_t tokens);
// The same without decay and beta (q, k, v, gate: 18432 rows), for when those 96 rows are not stored after the gate.
[[nodiscard]] Bf16Launch select_bf16_n18432_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n12288_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n9216_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n4608_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n4096_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3072_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n1536_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n768_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n512_k3072(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n256_k3072(std::int32_t tokens);
// N = 3072: the GDP output (K 1536), the latent up projection (768), the DSA output and the shared expert's down
// (4096), the dense FFN's down (12288), the MTP input projection (6144).
[[nodiscard]] Bf16Launch select_bf16_n3072_k1536(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3072_k768(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3072_k4096(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3072_k12288(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n3072_k6144(std::int32_t tokens);

} // namespace ninfer::ops::detail
