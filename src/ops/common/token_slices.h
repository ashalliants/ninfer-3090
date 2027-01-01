#pragma once

// Private host utility for completing one logical Op call through as many CUDA launches as its
// selected kernel needs. This is not prefill chunking: the callback runs once unless the selected
// kernel's grid.y would exceed CUDA's launch limit. CUDA grid limits never narrow an Op's T domain.

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

inline constexpr std::int32_t kCudaGridYLimit = 65'535;

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    if (tokens <= 0 || columns_per_block <= 0) {
        throw std::invalid_argument("token slicing requires positive dimensions");
    }
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kCudaGridYLimit;
    std::int32_t offset         = 0;
    while (offset < tokens) {
        const std::int32_t count = static_cast<std::int32_t>(
            std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

// The small-T MMA kernels hold at most this many columns in one pass over the weights.
inline constexpr std::int32_t kSmallTMaxColumns = 32;

// A call a few small-T tiles wide, as one small-T pass per tile. Each pass streams the weights
// again, but so much faster than the wide MMA tiles do that two or three passes still win.
template <class Launch>
void for_each_small_t_pass(std::int32_t tokens, Launch&& launch) {
    if (tokens <= 0) { throw std::invalid_argument("small-T passes require a positive width"); }
    for (std::int32_t offset = 0; offset < tokens; offset += kSmallTMaxColumns) {
        launch(offset, std::min(kSmallTMaxColumns, tokens - offset));
    }
}

} // namespace ninfer::ops::detail
