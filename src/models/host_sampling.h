#pragma once

// Written for NInfer-3090.
//
// Token selection on the host over one FP32 logit row, for the Programs whose forward returns the last position's
// logits in FP32 (DeepSeek-V4, NemoChonk, Nanbeige), which the device sampling Op does not take. One row is 0.5 MB, so
// the download per generated token is small next to the decode step itself.
//
// Order of operations (the same order as the device Op): the grammar mask (bit v of the packed words
// licenses token v), the repetition penalties over the tokens generated so far, then temperature 0
// -> the largest remaining logit (lowest id on ties); otherwise top-k, softmax at the temperature,
// min-p, top-p, and a draw from what is left.
//
// A decode round waits for this once a lane, so the greedy choice and top-k scan the row in blocks instead of copying and
// indexing all of it. The tokens are those of the plain version for every seed (tests/runtime/test_host_sampling.cpp
// keeps it as the oracle).

#include "ninfer/types.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>

#if defined(_M_X64) || defined(__SSE2__)
#    include <emmintrin.h>
#    define NINFER_HOST_SAMPLING_SSE2 1
#endif

namespace ninfer::models {

// Occurrence counts of the tokens a request has generated (the penalties' input).
using TokenCounts = std::unordered_map<std::int32_t, std::uint32_t>;

// The seed of a request that gave none (seed 0): drawn from the system.
[[nodiscard]] inline std::uint64_t entropy_seed() {
    std::random_device device;
    return (static_cast<std::uint64_t>(device()) << 32) ^ device();
}

// sample_host's two failures: no token is licensed, and a licensed logit is NaN or +infinity (the row is
// corrupt: the request fails with a numerical error rather than continuing on a partly corrupt row).
inline constexpr std::int32_t kNoLicensedToken = -1;
inline constexpr std::int32_t kNonFiniteLogit  = -2;

namespace host_sampling {

inline constexpr float kInf         = std::numeric_limits<float>::infinity();
inline constexpr std::size_t kBlock = 16;

// Bit i: values[i] > floor, over kBlock values (none NaN).
[[nodiscard]] inline unsigned above(const float* values, float floor) {
#ifdef NINFER_HOST_SAMPLING_SSE2
    const __m128 f = _mm_set1_ps(floor);
    unsigned bits  = 0;
    for (unsigned i = 0; i < kBlock / 4; ++i) {
        bits |= static_cast<unsigned>(_mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(values + 4 * i), f))) << (4 * i);
    }
    return bits;
#else
    unsigned bits = 0;
    for (unsigned i = 0; i < kBlock; ++i) { bits |= (values[i] > floor ? 1U : 0U) << i; }
    return bits;
#endif
}

// Whether any value is NaN or +infinity.
[[nodiscard]] inline bool any_bad(std::span<const float> row) {
    std::size_t v = 0;
#ifdef NINFER_HOST_SAMPLING_SSE2
    const __m128 inf = _mm_set1_ps(kInf);
    __m128 bad       = _mm_setzero_ps();
    for (; v + 4 <= row.size(); v += 4) { bad = _mm_or_ps(bad, _mm_cmpnlt_ps(_mm_loadu_ps(row.data() + v), inf)); }
    if (_mm_movemask_ps(bad) != 0) { return true; }
#endif
    for (; v < row.size(); ++v) {
        if (!(row[v] < kInf)) { return true; }
    }
    return false;
}

// Calls take(v) for every value above floor() in ascending order; take may raise floor().
template <class Floor, class Take>
void scan_above(std::span<const float> row, const Floor& floor, const Take& take) {
    std::size_t v = 0;
    for (; v + kBlock <= row.size(); v += kBlock) {
        for (unsigned bits = above(row.data() + v, floor()); bits != 0; bits &= bits - 1) {
            const std::size_t at = v + static_cast<std::size_t>(std::countr_zero(bits));
            if (row[at] > floor()) { take(at); }
        }
    }
    for (; v < row.size(); ++v) {
        if (row[v] > floor()) { take(v); }
    }
}

} // namespace host_sampling

// Returns the chosen token, kNoLicensedToken when nothing is licensed (an empty mask, or every licensed
// logit is -infinity), or kNonFiniteLogit when any licensed logit is NaN or +infinity.
// `logits` holds the public vocabulary; `mask` is empty (no constraint) or ceil(size / 32) words.
[[nodiscard]] inline std::int32_t sample_host(std::span<const float> logits, const ResolvedSamplingParameters& sampling,
                                              const TokenCounts& generated, std::span<const std::uint32_t> mask,
                                              std::mt19937_64& rng) {
    namespace hs            = host_sampling;
    constexpr float kNegInf = -hs::kInf;
    // Kept between calls: half a megabyte and more a row would otherwise be new pages every token.
    thread_local std::vector<float> copy;
    thread_local std::vector<std::int32_t> items;
    thread_local std::vector<double> probability;

    std::span<const float> value = logits;
    const bool penalised         = sampling.presence_penalty != 0.0F || sampling.frequency_penalty != 0.0F;
    if (!mask.empty() || (penalised && !generated.empty())) {
        copy.assign(logits.begin(), logits.end());
        if (!mask.empty()) {
            for (std::size_t v = 0; v < copy.size(); ++v) {
                if ((v >> 5U) >= mask.size() || ((mask[v >> 5U] >> (v & 31U)) & 1U) == 0) { copy[v] = kNegInf; }
            }
        }
        value = copy;
    }
    if (hs::any_bad(value)) { return kNonFiniteLogit; }
    if (penalised) {
        for (const auto& [token, count] : generated) {
            if (token < 0 || static_cast<std::size_t>(token) >= copy.size() || copy[token] == kNegInf) { continue; }
            copy[token] -= sampling.presence_penalty + sampling.frequency_penalty * static_cast<float>(count);
        }
    }
    // Greedy: the largest value, the lowest id among equals.
    std::int32_t best = -1;
    float largest     = kNegInf;
    hs::scan_above(value, [&] { return largest; }, [&](std::size_t v) {
        largest = value[v];
        best    = static_cast<std::int32_t>(v);
    });
    if (best < 0) { return kNoLicensedToken; }
    if (sampling.temperature <= 0.0F) { return best; }

    // The candidates, largest first, the lowest id first among equals.
    items.clear();
    const auto better = [&](std::int32_t a, std::int32_t b) { return value[a] > value[b] || (value[a] == value[b] && a < b); };
    if (sampling.top_k > 0 && static_cast<std::size_t>(sampling.top_k) < value.size()) {
        const auto k = static_cast<std::size_t>(sampling.top_k);
        float floor  = kNegInf; // the k-th value once there are k: a later equal one has a higher id, so it stays out
        hs::scan_above(value, [&] { return floor; }, [&](std::size_t v) {
            if (items.size() == k) {
                std::pop_heap(items.begin(), items.end(), better);
                items.pop_back();
            }
            items.push_back(static_cast<std::int32_t>(v));
            std::push_heap(items.begin(), items.end(), better);
            if (items.size() == k) { floor = value[items.front()]; }
        });
        std::sort_heap(items.begin(), items.end(), better);
    } else { // no limit; the Engine always resolves one
        hs::scan_above(value, [&] { return kNegInf; }, [&](std::size_t v) { items.push_back(static_cast<std::int32_t>(v)); });
        std::sort(items.begin(), items.end(), better);
    }
    // Softmax at the temperature, largest first.
    probability.resize(items.size());
    const double top = value[items.front()];
    double sum       = 0.0;
    for (std::size_t i = 0; i < items.size(); ++i) {
        probability[i] = std::exp((static_cast<double>(value[items[i]]) - top) / sampling.temperature);
        sum += probability[i];
    }
    for (double& p : probability) { p /= sum; }
    std::size_t keep = items.size();
    if (sampling.min_p > 0.0F) {
        const double floor = probability.front() * sampling.min_p;
        while (keep > 1 && probability[keep - 1] < floor) { --keep; }
    }
    if (sampling.top_p < 1.0F) { // every value below 1 is active, as in the device sampler: 0 keeps the best token
        double cumulative   = 0.0;
        std::size_t nucleus = 0;
        while (nucleus < keep) {
            cumulative += probability[nucleus++];
            if (cumulative >= sampling.top_p) { break; }
        }
        keep = std::max<std::size_t>(nucleus, 1);
    }
    double total = 0.0;
    for (std::size_t i = 0; i < keep; ++i) { total += probability[i]; }
    double draw = std::uniform_real_distribution<double>(0.0, total)(rng);
    for (std::size_t i = 0; i < keep; ++i) {
        draw -= probability[i];
        if (draw <= 0.0) { return items[i]; }
    }
    return items[keep - 1];
}

} // namespace ninfer::models
