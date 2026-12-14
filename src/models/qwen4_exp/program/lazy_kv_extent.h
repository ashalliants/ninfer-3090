#pragma once

// Written for NInfer-3090. Host only, header only: how far a lane's KV is taken from the elastic
// pool, when it grows lazily (issue #765).
//
// A request may hold up to `ceiling` = min(--max-context, prompt + its output limit) positions. A
// request that leaves max_tokens out has an output limit of the whole context, so taking that
// ceiling at admission backed the whole --max-context pool before the first token: at --max-context
// 1048576 on a 32 GB V100, a 53-token prompt took 12 GiB of KV from the expert cache (4,383 of
// 10,239 frames). A lazily grown lane is instead admitted with its prompt plus one growth unit of
// output (at least the pool's base, which is always backed), and grows a unit at a time as decode
// reaches the end of what it holds.
//
// Lazy growth is used only when one lane runs (--max-concurrency 1). With several lanes, a growth
// part-way through a request can meet another lane's lent expert frames (an image prompt keeps its
// handoff lent until its last prefill call) or another lane's KV filling the VRAM; whole-extent
// admission makes such a request wait at admission instead, so several lanes keep it.

#include <algorithm>
#include <cstdint>

namespace ninfer::models::qwen4_exp {

// `tokens` rounded up to a whole number of `unit`-token growth units (unit > 0), in 64 bits.
[[nodiscard]] constexpr std::uint64_t round_up_tokens(std::uint64_t tokens, std::uint32_t unit) noexcept {
    return unit == 0 ? tokens : (tokens + unit - 1) / unit * unit;
}

// The positions a lazily grown lane holds at admission: its prompt and one growth unit of output,
// in whole units, never less than `free_tokens` (the pool's always-backed base: holding it costs no
// VRAM) and never more than the request's ceiling.
[[nodiscard]] constexpr std::uint32_t lazy_initial_extent(std::uint32_t prompt_tokens, std::uint32_t ceiling,
                                                          std::uint32_t free_tokens, std::uint32_t unit) noexcept {
    const std::uint64_t wanted = round_up_tokens(static_cast<std::uint64_t>(prompt_tokens) + unit, unit);
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(ceiling, std::max<std::uint64_t>(wanted, free_tokens)));
}

// The positions a lane must hold before a step that writes positions below `needed`: `extent` when
// it already covers them, otherwise `needed` rounded up to whole growth units, capped at the larger
// of the request's ceiling and `needed` (a step never writes past what it needs; the ceiling only
// stops the rounding) and at `context` (--max-context).
[[nodiscard]] constexpr std::uint32_t grown_extent(std::uint32_t extent, std::uint32_t needed, std::uint32_t ceiling,
                                                   std::uint32_t context, std::uint32_t unit) noexcept {
    if (needed <= extent) { return extent; }
    const std::uint64_t cap = std::min<std::uint64_t>(context, std::max(ceiling, needed));
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(cap, round_up_tokens(needed, unit)));
}

// The widest a decode round can be: `max_width` (1 + drafts), cut to the tokens the request may
// still emit (a round drafts at most one fewer), and never under 1.
[[nodiscard]] constexpr std::uint32_t round_width(std::uint32_t max_width, std::uint32_t tokens_remaining) noexcept {
    return std::max<std::uint32_t>(1, std::min(max_width, tokens_remaining));
}

// The positions a decode round may write before it runs: its input position and, for a
// verification round, `width` - 1 drafts after it (`width` is the widest round, 1 + drafts), never
// past the request's ceiling (the round's budget keeps a verification inside it).
[[nodiscard]] constexpr std::uint32_t decode_round_needs(std::uint32_t state_tokens, std::uint32_t width,
                                                         std::uint32_t ceiling) noexcept {
    const std::uint64_t reach = static_cast<std::uint64_t>(state_tokens) + std::max<std::uint32_t>(width, 1);
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(
        std::min<std::uint64_t>(reach, ceiling), static_cast<std::uint64_t>(state_tokens) + 1));
}

} // namespace ninfer::models::qwen4_exp
