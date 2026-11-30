#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

// The columns a prefill chunk's GDN layers run in pieces at (TextContext::for_each_state_piece):
// the chunk's checkpoint column and every state-split boundary strictly inside the chunk
// [chunk_begin, chunk_begin + length), ascending and without repeats. Written into `cuts`, whose
// capacity is kept between chunks.
//
// There is no upper bound on the count. A long conversation extended turn by turn can put many
// prefix-reuse boundaries into one chunk, and a fixed array of 8 failed those requests with
// "prefill state split has too many boundaries" (#656). The cuts only slice host-side calls, so
// more of them cost a few more kernel launches, nothing on the device. Shortening the chunk at the
// ninth boundary instead would lose it: a boundary is honoured only in the chunk that holds the
// checkpoint.
inline void prefill_state_cuts(std::int32_t split_column, std::span<const std::uint32_t> boundaries,
                               std::int64_t chunk_begin, std::int32_t length,
                               std::vector<std::int32_t>& cuts) {
    cuts.clear();
    cuts.push_back(split_column);
    for (const std::uint32_t boundary : boundaries) {
        const std::int64_t column = static_cast<std::int64_t>(boundary) - chunk_begin;
        if (column <= 0 || column >= length) { continue; }
        cuts.push_back(static_cast<std::int32_t>(column));
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
}

} // namespace ninfer::models::qwen3_5::execution
