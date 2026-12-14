// A lone lane's lazily grown KV extent (CPU only, header only; program/lazy_kv_extent.h, issue
// #765): what a request takes at admission, and how far it grows before each step. A request that
// left max_tokens out at --max-context 1048576 took the whole context's KV at admission and evicted
// 43% of the expert cache before its first token.
#include "models/qwen4_exp/program/lazy_kv_extent.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

using ninfer::models::qwen4_exp::decode_round_needs;
using ninfer::models::qwen4_exp::grown_extent;
using ninfer::models::qwen4_exp::lazy_initial_extent;
using ninfer::models::qwen4_exp::round_width;
using ninfer::models::qwen4_exp::round_up_tokens;

namespace {

constexpr std::uint32_t kUnit    = 4'096;     // kKvGrowPages (64) pages of 64 tokens
constexpr std::uint32_t kBase    = 32'768;    // the pool's always-backed base (kKvBaseTokens)
constexpr std::uint32_t kContext = 1'048'576; // --max-context of the report

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void rounding() {
    require(round_up_tokens(0, kUnit) == 0, "nothing rounds to nothing");
    require(round_up_tokens(1, kUnit) == kUnit, "one token takes a unit");
    require(round_up_tokens(kUnit, kUnit) == kUnit, "a whole unit stays");
    require(round_up_tokens(kUnit + 1, kUnit) == 2 * kUnit, "a token past a unit takes the next");
    require(round_up_tokens(0xFFFF'FFFFULL, kUnit) == 0x1'0000'0000ULL, "no 32-bit overflow");
}

void admission() {
    // The report's request: 53 prompt tokens, max_tokens left out (output limit = the rest of the context).
    const std::uint32_t uncapped = kContext;
    require(lazy_initial_extent(53, uncapped, kBase, kUnit) == kBase,
            "an uncapped short prompt takes the pool's base, not the whole context");
    require(lazy_initial_extent(100'000, uncapped, kBase, kUnit) == 106'496,
            "a long prompt takes itself and one unit of output, in whole units");
    require(lazy_initial_extent(53, 53 + 200, kBase, kUnit) == 253, "a capped request never takes past its ceiling");
    require(lazy_initial_extent(53, uncapped, 0, kUnit) == 2 * kUnit,
            "with no free base, the prompt and a whole unit of output");
    require(lazy_initial_extent(kContext - 10, kContext, kBase, kUnit) == kContext, "never past the context");
}

void growth() {
    require(grown_extent(kBase, kBase, kContext, kContext, kUnit) == kBase, "a covered step takes nothing");
    require(grown_extent(kBase, kBase + 1, kContext, kContext, kUnit) == kBase + kUnit,
            "one position past the extent takes one unit");
    require(grown_extent(kBase, kBase + 1, kBase + 10, kContext, kUnit) == kBase + 10,
            "the rounding stops at the request's ceiling");
    // Forced tokens (append_forced) need exactly their positions, even past the ceiling.
    require(grown_extent(kBase, kBase + 50, kBase + 10, kContext, kUnit) == kBase + 50,
            "a step needing more than the ceiling gets what it needs");
    require(grown_extent(kContext - 100, kContext, kContext, kContext, kUnit) == kContext, "never past the context");
}

void decode_rounds() {
    // MTP with 3 drafts: a verification round writes its input position and 3 drafts.
    require(decode_round_needs(1'000, 4, kContext) == 1'004, "a verification's drafts are covered");
    require(decode_round_needs(1'000, 4, 1'002) == 1'002, "drafts never reach past the ceiling");
    require(decode_round_needs(1'000, 1, kContext) == 1'001, "a plain round writes its position");
    require(decode_round_needs(1'000, 0, kContext) == 1'001, "a round always writes its own position");
    // The round's width is bounded by the tokens the request may still emit (a bounded thinking budget).
    require(round_width(4, kContext) == 4, "a large budget keeps the full width");
    require(round_width(4, 2) == 2, "a budget of 2 drafts at most 1");
    require(round_width(4, 1) == 1 && round_width(4, 0) == 1, "the last token is a plain round");
    require(decode_round_needs(1'000, round_width(4, 2), kContext) == 1'002, "growth ignores drafts the budget forbids");
}

// A lone lane decoding an uncapped request: every round's positions lie inside what it holds, it
// grows a unit at a time (never more than one per kUnit tokens), and a growth comes only when the
// round would otherwise write past its extent.
void decode_sequence() {
    const std::uint32_t prompt = 53, width = 4;
    std::uint32_t extent = lazy_initial_extent(prompt, kContext, kBase, kUnit);
    std::uint32_t state = prompt, growths = 0;
    while (state < 100'000) {
        const std::uint32_t needs = decode_round_needs(state, width, kContext);
        const std::uint32_t next  = grown_extent(extent, needs, kContext, kContext, kUnit);
        if (next != extent) {
            require(needs > extent, "a growth only when the round needs it");
            require(next - extent == kUnit, "one unit per growth");
            ++growths;
        }
        extent = next;
        require(state + width <= extent, "the round's positions lie inside the extent");
        state += 1 + (state % 3); // 1 to 3 tokens accepted per round
    }
    require(growths == (round_up_tokens(100'000 + width, kUnit) - kBase) / kUnit, "the growths cover only the decoded tokens");
}

} // namespace

int main() {
    try {
        rounding();
        admission();
        growth();
        decode_rounds();
        decode_sequence();
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("qwen4_exp lazy KV extent checks passed\n");
    return 0;
}
