// A round's token log-probabilities as ops::top_logprobs leaves them (read back to the host), split
// into each row's entries. The Op writes one column per verified or sampled position: chosen [C],
// top_ids and top_logprobs [k, C] (column c's k candidates at c * k). A row owns the columns
// [first, first + count): its licensed tokens in order, so a verification row's first `count`
// columns of its own window, and a plain row its one column.
#pragma once

#include "ninfer/types.h"
#include "runtime/contract/execution.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4_exp::detail {

struct LogprobsColumns {
    std::span<const float> chosen;   // [C]
    std::span<const TokenId> ids;    // [k, C]
    std::span<const float> values;   // [k, C]
    std::uint32_t k = 0;             // candidates per column the Op ranked
};

// Row entries for columns [first, first + count), each with its `top` best alternatives (a request
// asks for up to the round's k; zero keeps only the chosen token's own).
inline std::vector<runtime::TokenLogprobs> row_logprobs(const LogprobsColumns& columns, std::size_t first,
                                                        std::size_t count, std::uint32_t top) {
    const std::size_t width = columns.chosen.size();
    if (columns.k == 0 || columns.k > kMaxLogprobsTopK || top > columns.k ||
        columns.ids.size() != width * columns.k || columns.values.size() != width * columns.k) {
        throw std::logic_error("token logprobs: the round's columns do not match their k");
    }
    if (first > width || count > width - first) {
        throw std::logic_error("token logprobs: a row's columns are outside the round");
    }
    std::vector<runtime::TokenLogprobs> out(count);
    for (std::size_t j = 0; j < count; ++j) {
        const std::size_t column = first + j;
        runtime::TokenLogprobs& entry = out[j];
        entry.chosen                  = columns.chosen[column];
        entry.count                   = top;
        for (std::uint32_t i = 0; i < top; ++i) {
            entry.top_ids[i]      = columns.ids[column * columns.k + i];
            entry.top_logprobs[i] = columns.values[column * columns.k + i];
        }
    }
    return out;
}

} // namespace ninfer::models::qwen4_exp::detail
