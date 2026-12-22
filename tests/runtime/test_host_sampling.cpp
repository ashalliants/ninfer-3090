// models/host_sampling.h against the plain version it replaced (a copy of the row, then an index of every candidate): the same token and
// the same generator state, so a seed keeps giving the same text, over rows with ties, signed zeros and -infinity, with
// and without a grammar mask, penalties, top-k, top-p and min-p. `--time` prints what a 131,072-token row costs.

#include "models/host_sampling.h"

#include <chrono>
#include <cstdio>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::models;

std::int32_t plain_sample(std::span<const float> logits, const ResolvedSamplingParameters& sampling,
                          const TokenCounts& generated, std::span<const std::uint32_t> mask,
                          std::mt19937_64& rng) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const auto allowed      = [&](std::size_t v) {
        return mask.empty() || ((v >> 5U) < mask.size() && ((mask[v >> 5U] >> (v & 31U)) & 1U) != 0);
    };
    std::vector<float> value(logits.size());
    for (std::size_t v = 0; v < logits.size(); ++v) {
        if (!allowed(v)) {
            value[v] = kNegInf;
        } else if (std::isnan(logits[v]) || logits[v] == std::numeric_limits<float>::infinity()) {
            return kNonFiniteLogit;
        } else {
            value[v] = logits[v];
        }
    }
    if (sampling.presence_penalty != 0.0F || sampling.frequency_penalty != 0.0F) {
        for (const auto& [token, count] : generated) {
            if (token < 0 || static_cast<std::size_t>(token) >= value.size() || value[token] == kNegInf) { continue; }
            value[token] -= sampling.presence_penalty + sampling.frequency_penalty * static_cast<float>(count);
        }
    }
    // Greedy: the largest value, the lowest id among equals.
    std::int32_t best = -1;
    for (std::size_t v = 0; v < value.size(); ++v) {
        if (value[v] != kNegInf && (best < 0 || value[v] > value[best])) { best = static_cast<std::int32_t>(v); }
    }
    if (best < 0) { return kNoLicensedToken; }
    if (sampling.temperature <= 0.0F) { return best; }

    std::vector<std::int32_t> order;
    order.reserve(value.size());
    for (std::size_t v = 0; v < value.size(); ++v) {
        if (value[v] != kNegInf) { order.push_back(static_cast<std::int32_t>(v)); }
    }
    const auto better = [&](std::int32_t a, std::int32_t b) { return value[a] > value[b] || (value[a] == value[b] && a < b); };
    if (sampling.top_k > 0 && static_cast<std::size_t>(sampling.top_k) < order.size()) {
        std::partial_sort(order.begin(), order.begin() + sampling.top_k, order.end(), better);
        order.resize(static_cast<std::size_t>(sampling.top_k));
    } else {
        std::sort(order.begin(), order.end(), better);
    }
    // Softmax at the temperature, largest first.
    std::vector<double> probability(order.size());
    const double top = value[order.front()];
    double sum       = 0.0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        probability[i] = std::exp((static_cast<double>(value[order[i]]) - top) / sampling.temperature);
        sum += probability[i];
    }
    for (double& p : probability) { p /= sum; }
    std::size_t keep = order.size();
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
        if (draw <= 0.0) { return order[i]; }
    }
    return order[keep - 1];
}

struct Case {
    std::vector<float> row;
    std::vector<std::uint32_t> mask;
    TokenCounts generated;
    ResolvedSamplingParameters sampling;
};

template <std::size_t N>
float pick(std::mt19937_64& g, const float (&from)[N]) { return from[g() % N]; }

Case draw(std::mt19937_64& g) {
    Case c;
    const std::size_t sizes[] = {1, 3, 15, 16, 17, 64, 333, 1000, 5003};
    c.row.resize(sizes[g() % std::size(sizes)]);
    const int kind = static_cast<int>(g() % 4); // spread, many ties, zeros of both signs, some -infinity
    std::normal_distribution<float> normal(0.0F, 4.0F);
    for (float& x : c.row) {
        x = normal(g);
        if (kind == 1) { x = std::round(x); }
        if (kind == 2) { x = g() % 2 == 0 ? 0.0F : -0.0F; }
        if (kind == 3 && g() % 3 == 0) { x = -std::numeric_limits<float>::infinity(); }
    }
    if (g() % 3 == 0) {
        c.mask.resize((c.row.size() + 31) / 32 - (g() % 4 == 0 ? 1 : 0)); // sometimes short: the rest is not licensed
        for (auto& word : c.mask) { word = static_cast<std::uint32_t>(g() & g()); }
    }
    if (g() % 40 == 0) { c.row[g() % c.row.size()] = g() % 2 == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN(); }
    for (std::size_t i = g() % 20; i > 0; --i) { c.generated[static_cast<std::int32_t>(g() % (c.row.size() + 5)) - 2] = static_cast<std::uint32_t>(1 + g() % 4); }
    c.sampling.temperature       = pick(g, {0.0F, 0.1F, 0.7F, 1.0F, 1.5F});
    c.sampling.top_k             = static_cast<std::int32_t>(pick(g, {0.0F, 1.0F, 2.0F, 20.0F, 64.0F, 100000.0F}));
    c.sampling.top_p             = pick(g, {1.0F, 0.95F, 0.5F, 0.0F});
    c.sampling.min_p             = pick(g, {0.0F, 0.0F, 0.05F});
    c.sampling.presence_penalty  = pick(g, {0.0F, 0.0F, 0.5F, -1.0F});
    c.sampling.frequency_penalty = pick(g, {0.0F, 0.0F, 0.25F});
    return c;
}

void time_rows() {
    std::mt19937_64 g(1);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    std::vector<float> row(131072);
    for (float& x : row) { x = normal(g); }
    for (int i = 0; i < 30; ++i) { row[g() % row.size()] = 14.0F + normal(g); }
    const auto run = [&](const char* name, float temperature, std::int32_t top_k) {
        ResolvedSamplingParameters s;
        s.temperature   = temperature;
        s.top_k         = top_k;
        const auto time = [&](const auto& sampler) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i) { (void)sampler(row, s, TokenCounts{}, std::span<const std::uint32_t>{}, g); }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 50;
        };
        const double before = time([](auto&&... a) { return plain_sample(a...); }), after = time([](auto&&... a) { return sample_host(a...); });
        std::printf("%-24s %7.3f ms a row, %7.3f before\n", name, after, before);
    };
    run("greedy", 0.0F, 0);
    run("temperature 0.7, top-k 40", 0.7F, 40);
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--time") {
        time_rows();
        return 0;
    }
    std::mt19937_64 g(20261222);
    int wrong = 0, tokens = 0, none = 0, corrupt = 0;
    for (int i = 0; i < 20000; ++i) {
        const Case c = draw(g);
        std::mt19937_64 a(static_cast<std::uint64_t>(i)), b(static_cast<std::uint64_t>(i));
        const std::int32_t want = plain_sample(c.row, c.sampling, c.generated, c.mask, a), got = sample_host(c.row, c.sampling, c.generated, c.mask, b);
        (want >= 0 ? tokens : want == kNoLicensedToken ? none : corrupt) += 1;
        if (want == got && a == b) { continue; }
        if (++wrong <= 5) {
            std::fprintf(stderr, "FAIL: case %d (%zu tokens, temperature %g, top-k %d, top-p %g): token %d, want %d\n", i, c.row.size(),
                         c.sampling.temperature, c.sampling.top_k, c.sampling.top_p, got, want);
        }
    }
    std::printf("host sampling: %d of 20000 cases differ (%d tokens, %d with nothing licensed, %d corrupt)\n", wrong, tokens, none, corrupt);
    return wrong == 0 && tokens > 10000 && none > 50 && corrupt > 50 ? 0 : 1;
}
