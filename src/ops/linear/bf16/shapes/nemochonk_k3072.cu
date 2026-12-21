#include "ops/linear/bf16/shapes/nemochonk_ladder.cuh"

// NemoChonk's projections of the hidden state (K = 3072); see nemochonk_ladder.cuh.
namespace ninfer::ops::detail {
using nemochonk_bf16::Rows;
using nemochonk_bf16::select;

Bf16Launch select_bf16_n18528_k3072(std::int32_t tokens) { return select<18528, 3072, Rows::WideTail>(tokens); }
Bf16Launch select_bf16_n18432_k3072(std::int32_t tokens) { return select<18432, 3072, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n12288_k3072(std::int32_t tokens) { return select<12288, 3072, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n9216_k3072(std::int32_t tokens) { return select<9216, 3072, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n4608_k3072(std::int32_t tokens) { return select<4608, 3072, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n4096_k3072(std::int32_t tokens) { return select<4096, 3072, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n3072_k3072(std::int32_t tokens) { return select<3072, 3072, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n1536_k3072(std::int32_t tokens) { return select<1536, 3072, Rows::Wide>(tokens); }
Bf16Launch select_bf16_n768_k3072(std::int32_t tokens) { return select<768, 3072, Rows::Narrow>(tokens); }
Bf16Launch select_bf16_n512_k3072(std::int32_t tokens) { return select<512, 3072, Rows::Narrow>(tokens); }
Bf16Launch select_bf16_n256_k3072(std::int32_t tokens) { return select<256, 3072, Rows::Narrow>(tokens); }
} // namespace ninfer::ops::detail
