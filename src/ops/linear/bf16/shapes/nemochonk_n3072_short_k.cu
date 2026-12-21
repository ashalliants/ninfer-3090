#include "ops/linear/bf16/shapes/nemochonk_ladder.cuh"

// NemoChonk's projections back to the hidden size from short inputs; see nemochonk_ladder.cuh.
namespace ninfer::ops::detail {
using nemochonk_bf16::Rows;
using nemochonk_bf16::select;

Bf16Launch select_bf16_n3072_k1536(std::int32_t tokens) { return select<3072, 1536, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n3072_k768(std::int32_t tokens) { return select<3072, 768, Rows::Wide>(tokens); }
} // namespace ninfer::ops::detail
