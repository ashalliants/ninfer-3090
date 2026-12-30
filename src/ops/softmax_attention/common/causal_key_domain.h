#pragma once

#include "ninfer/ops/softmax_attention.h"

namespace ninfer::ops::detail {

// The most keys a [128,32,2] query may see: Muse Glimmer's 1,048,576 positions. Its routes partition and index
// keys in int32 pages and tiles, which hold that range; the other profiles stop at the 262,144 their models have.
inline constexpr std::uint32_t kD128CausalAttentionMaximumVisibleKeys = 1048576;

[[nodiscard]] constexpr std::uint32_t causal_attention_key_domain(int head_dim) noexcept {
    return head_dim == 128 ? kD128CausalAttentionMaximumVisibleKeys : kCausalAttentionMaximumVisibleKeys;
}

} // namespace ninfer::ops::detail
