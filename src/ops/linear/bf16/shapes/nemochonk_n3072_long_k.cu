#include "ops/linear/bf16/shapes/nemochonk_ladder.cuh"

// NemoChonk's projections back to the hidden size from long inputs; see nemochonk_ladder.cuh.
namespace ninfer::ops::detail {
using nemochonk_bf16::Rows;
using nemochonk_bf16::select;

Bf16Launch select_bf16_n3072_k4096(std::int32_t tokens) { return select<3072, 4096, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n3072_k12288(std::int32_t tokens) { return select<3072, 12288, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n3072_k6144(std::int32_t tokens) { return select<3072, 6144, Rows::Wide>(tokens); }
} // namespace ninfer::ops::detail
