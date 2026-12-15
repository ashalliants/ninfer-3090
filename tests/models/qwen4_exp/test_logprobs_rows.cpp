// A round's token log-probabilities split into its rows' entries (CPU only, header only). The
// Program reads ops::top_logprobs' outputs back (chosen [C], top ids and values [k, C]) and gives
// each row the columns of its licensed tokens: a plain round one column per row, a verification
// row the first `count` columns of its own window (row r's from r * W). A wrong column would hand a
// token another position's distribution, which no shape check downstream can see.
#include "models/qwen4_exp/program/logprobs_rows.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using ninfer::models::qwen4_exp::detail::LogprobsColumns;
using ninfer::models::qwen4_exp::detail::row_logprobs;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Synthetic Op output whose every value names its own column and rank: chosen[c] = -c,
// ids[c * k + i] = 100 * c + i, values[c * k + i] = -(c + i / 100).
struct Round {
    std::vector<float> chosen, values;
    std::vector<ninfer::TokenId> ids;
    std::uint32_t k = 0;

    Round(std::size_t columns, std::uint32_t k_) : chosen(columns), values(columns * k_), ids(columns * k_), k(k_) {
        for (std::size_t c = 0; c < columns; ++c) {
            chosen[c] = -static_cast<float>(c);
            for (std::uint32_t i = 0; i < k; ++i) {
                ids[c * k + i]    = static_cast<ninfer::TokenId>(100 * c + i);
                values[c * k + i] = -(static_cast<float>(c) + static_cast<float>(i) / 100.0F);
            }
        }
    }
    LogprobsColumns view() const { return {chosen, ids, values, k}; }
};

void require_column(const ninfer::runtime::TokenLogprobs& entry, std::size_t column, std::uint32_t top,
                    const std::string& where) {
    require(entry.chosen == -static_cast<float>(column), where + ": chosen is from the wrong column");
    require(entry.count == top, where + ": wrong number of alternatives");
    for (std::uint32_t i = 0; i < top; ++i) {
        require(entry.top_ids[i] == static_cast<ninfer::TokenId>(100 * column + i), where + ": wrong alternative id");
        require(entry.top_logprobs[i] == -(static_cast<float>(column) + static_cast<float>(i) / 100.0F),
                where + ": wrong alternative value");
    }
}

// A plain round over three rows: row r's one entry is column r.
void plain_rows() {
    const Round round(3, 5);
    for (std::size_t row = 0; row < 3; ++row) {
        const auto entries = row_logprobs(round.view(), row, 1, 5);
        require(entries.size() == 1, "a plain row has one entry");
        require_column(entries[0], row, 5, "plain row " + std::to_string(row));
    }
}

// Two verification rows at W = 4: row 1 licensed 3 tokens (2 drafts accepted, then its correction),
// so its entries are columns 4, 5 and 6 in order; row 0 licensed only its first column.
void verification_rows() {
    const Round round(8, 4);
    const auto first = row_logprobs(round.view(), 0, 1, 4);
    require(first.size() == 1, "row 0 keeps one entry");
    require_column(first[0], 0, 4, "row 0");
    const auto second = row_logprobs(round.view(), 4, 3, 4);
    require(second.size() == 3, "row 1 keeps its three licensed entries");
    for (std::size_t j = 0; j < 3; ++j) { require_column(second[j], 4 + j, 4, "row 1 entry " + std::to_string(j)); }
    // The whole window licensed (every draft accepted plus the bonus token).
    const auto full = row_logprobs(round.view(), 4, 4, 4);
    require(full.size() == 4, "a fully accepted row keeps W entries");
    require_column(full[3], 7, 4, "row 1 bonus");
}

// The round ranks the most any row asks for; a row asking fewer takes the best of them, and a row
// asking for none (top_logprobs 0) keeps only its chosen token's value.
void fewer_alternatives() {
    const Round round(2, 20);
    const auto three = row_logprobs(round.view(), 1, 1, 3);
    require_column(three[0], 1, 3, "top 3 of 20");
    const auto none = row_logprobs(round.view(), 0, 1, 0);
    require_column(none[0], 0, 0, "top 0");
}

void refuses_out_of_range() {
    const Round round(4, 2);
    const auto refused = [&](std::size_t first, std::size_t count, std::uint32_t top) {
        try {
            (void)row_logprobs(round.view(), first, count, top);
        } catch (const std::logic_error&) { return true; }
        return false;
    };
    require(refused(3, 2, 2), "columns past the round are refused");
    require(refused(5, 0, 2), "a first column past the round is refused");
    require(refused(0, 1, 3), "more alternatives than the round ranked are refused");
    require(!refused(4, 0, 2), "an empty row at the round's end is fine");
    const Round too_wide(1, 21);
    bool wide_refused = false;
    try {
        (void)row_logprobs(too_wide.view(), 0, 1, 1);
    } catch (const std::logic_error&) { wide_refused = true; }
    require(wide_refused, "a k past the OpenAI limit is refused");
}

} // namespace

int main() {
    try {
        plain_rows();
        verification_rows();
        fewer_alternatives();
        refuses_out_of_range();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("ninfer_qwen4_exp_logprobs_rows_test: ok");
    return 0;
}
