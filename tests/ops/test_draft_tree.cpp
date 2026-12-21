// Tree verification for DFlash2 (ninfer/ops/draft_tree.h and CausalAttentionTree):
//   - candidate_selector_tree against an FP64 best-first reference (tree rows, chain rows, short
//     extents), allowing only near-tie disagreements;
//   - speculative_accept_sparse_drafts with a draft tree against an FP64 walk (greedy rows, sampled
//     rows by recursive rejection sampling, chain rows), and the sampled tree's law: with children
//     drawn from q without replacement, the first token follows the target's p;
//   - draft_tree_compact_columns over strided tensors and a row map, and kv_cache_compact_tree over
//     a shuffled page table;
//   - causal_softmax_attention with ancestor masks ([128,32,2], BF16, global and windowed) against
//     an FP64 oracle that attends each column's history and ancestors only.

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/draft_tree.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/speculative_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kCandidates = 16, kRank = 256;

struct Random {
    std::uint64_t state;
    explicit Random(std::uint64_t seed) : state(seed * 0x9e3779b97f4a7c15ull + 7) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z               = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    float uniform(float lo, float hi) { return static_cast<float>(lo + (hi - lo) * unit()); }
    int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
};

std::vector<float> bf16_values(Random& random, std::size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = bf16_to_f32(f32_to_bf16(random.uniform(lo, hi)));
    return v;
}

int fail(const std::string& label, const std::string& what) {
    std::cerr << "FAIL " << label << ": " << what << '\n';
    return 1;
}

std::uint64_t host_splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// sampling_uniform (src/ops/kernel/sampling_device.cuh), on the host.
float host_uniform(std::uint64_t seed, int position, int purpose, unsigned sub) {
    std::uint64_t key = host_splitmix64(
        seed ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) * 0xD1B54A32D192ED03ull));
    key = host_splitmix64(key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose)) << 21) ^
                          (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    return static_cast<float>(static_cast<std::uint32_t>(key >> 40)) * (1.0f / 16777216.0f);
}

// ---- candidate_selector_tree ---------------------------------------------------------------

struct TreeCase {
    std::string name;
    int k;
    std::vector<int> extents;       // per row
    std::vector<float> temperature; // per row
    std::uint64_t seed;
    std::vector<float> presence = {}; // per row when given: a penalty keeps the chain
};

int run_tree_case(const TreeCase& c) {
    const std::string label = "candidate_selector_tree " + c.name;
    const int k = c.k, batch = static_cast<int>(c.extents.size()), width = k + 1;
    constexpr int kVocab = 4096;
    Random random(c.seed);
    std::vector<int> ids(static_cast<std::size_t>(kCandidates) * k * batch);
    for (int column = 0; column < k * batch; ++column) {
        std::vector<int> pool(kVocab);
        std::iota(pool.begin(), pool.end(), 0);
        for (int s = 0; s < kCandidates; ++s) {
            std::swap(pool[s], pool[s + random.below(kVocab - s)]);
            ids[column * kCandidates + s] = pool[s];
        }
    }
    std::vector<float> unary(ids.size());
    for (auto& u : unary) u = random.uniform(-3.0f, 3.0f);
    const auto hidden      = bf16_values(random, static_cast<std::size_t>(kRank) * k * batch, -1.0f, 1.0f);
    const auto predecessor = bf16_values(random, static_cast<std::size_t>(kRank) * kVocab, -0.25f, 0.25f);
    const auto successor   = bf16_values(random, static_cast<std::size_t>(kRank) * kVocab, -0.25f, 0.25f);
    std::vector<int> anchors(batch), bases(batch);
    for (int b = 0; b < batch; ++b) {
        anchors[b] = random.below(kVocab);
        bases[b]   = 100 + 37 * b;
    }
    std::vector<ops::SamplingConfig> configs(batch);
    for (int b = 0; b < batch; ++b) {
        configs[b].temperature      = c.temperature[b];
        configs[b].seed             = c.seed * 131 + b;
        configs[b].presence_penalty = c.presence.empty() ? 0.0f : c.presence[b];
    }
    std::vector<float> q_sentinel(static_cast<std::size_t>(kCandidates) * k * batch, -3.0f);
    // Sentinels where the Op must leave a chain row's drafts and RoPE positions alone.
    std::vector<int> drafts(static_cast<std::size_t>(k) * batch, -7), rope(static_cast<std::size_t>(width) * batch, -9);

    auto d_ids = to_device(ids);
    auto d_unary = to_device(unary);
    auto d_hidden = to_device_bf16(hidden);
    auto d_pred = to_device_bf16(predecessor);
    auto d_succ = to_device_bf16(successor);
    auto d_anchors = to_device(anchors);
    auto d_bases = to_device(bases);
    auto d_extents = to_device(c.extents);
    auto d_configs = to_device(configs);
    auto d_drafts = to_device(drafts);
    auto d_q = to_device(q_sentinel);
    DeviceBuffer d_parents(static_cast<std::size_t>(k) * batch * 4);
    DeviceBuffer d_masks(static_cast<std::size_t>(width) * batch * 8);
    auto d_rope = to_device(rope);
    DeviceBuffer d_tree_rows(static_cast<std::size_t>(batch) * 4);
    DeviceBuffer workspace_storage(ops::candidate_selector_tree_workspace_bytes(k, batch));
    WorkspaceArena workspace(DeviceSpan{workspace_storage.p, workspace_storage.bytes});

    Tensor t_ids(d_ids.p, DType::I32, {kCandidates, k, batch});
    Tensor t_unary(d_unary.p, DType::FP32, {kCandidates, k, batch});
    Tensor t_hidden(d_hidden.p, DType::BF16, {kRank, k, batch});
    Tensor t_anchors(d_anchors.p, DType::I32, {batch});
    Tensor t_pred(d_pred.p, DType::BF16, {kRank, kVocab});
    Tensor t_succ(d_succ.p, DType::BF16, {kRank, kVocab});
    Tensor t_bases(d_bases.p, DType::I32, {batch});
    Tensor t_extents(d_extents.p, DType::I32, {batch});
    Tensor t_drafts(d_drafts.p, DType::I32, {k, batch});
    Tensor t_q(d_q.p, DType::FP32, {kCandidates, k, batch});
    Tensor t_parents(d_parents.p, DType::I32, {k, batch});
    Tensor t_masks(d_masks.p, DType::I64, {width, batch});
    Tensor t_rope(d_rope.p, DType::I32, {width, batch});
    Tensor t_tree_rows(d_tree_rows.p, DType::I32, {batch});
    ops::candidate_selector_tree(t_ids, t_unary, t_hidden, t_anchors, t_pred, t_succ, t_bases,
                                 t_extents, static_cast<const ops::SamplingConfig*>(d_configs.p),
                                 t_drafts, t_q, t_parents, t_masks, t_rope, t_tree_rows, workspace,
                                 nullptr);
    cuda_synchronize();
    const auto got_drafts  = from_device<int>(d_drafts, drafts.size());
    const auto got_parents = from_device<int>(d_parents, static_cast<std::size_t>(k) * batch);
    const auto got_masks   = from_device<unsigned long long>(d_masks, static_cast<std::size_t>(width) * batch);
    const auto got_rope    = from_device<int>(d_rope, rope.size());
    const auto got_rows    = from_device<int>(d_tree_rows, batch);
    const auto got_q       = from_device<float>(d_q, q_sentinel.size());

    int failures = 0, ties = 0;
    for (int b = 0; b < batch; ++b) {
        const int extent = std::clamp(c.extents[b], 0, k);
        const bool sampled = c.temperature[b] > 0.0f;
        const bool tree    = c.presence.empty() || c.presence[b] == 0.0f;
        const int want_row = !tree ? ops::kDraftTreeChainRow
                             : sampled ? ops::kDraftTreeSampledRow : ops::kDraftTreeGreedyRow;
        const auto mask_at = [&](int n) { return got_masks[static_cast<std::size_t>(b) * width + n]; };
        if (got_rows[b] != want_row) failures += fail(label, "tree_rows of row " + std::to_string(b));
        if (!tree) {
            for (int n = 0; n < width; ++n) {
                if (mask_at(n) != (2ull << n) - 1ull) failures += fail(label, "chain mask");
                if (n > 0 && got_parents[b * k + n - 1] != n - 1) failures += fail(label, "chain parent");
                if (got_rope[b * width + n] != -9) failures += fail(label, "chain row RoPE was written");
                if (n > 0 && got_drafts[b * k + n - 1] != -7) failures += fail(label, "chain row draft was written");
            }
            for (int i = 0; i < kCandidates * k; ++i)
                if (got_q[static_cast<std::size_t>(b) * kCandidates * k + i] != -3.0f) failures += fail(label, "chain row q was written");
            continue;
        }
        // FP64 log q of each child of (position, predecessor rank).
        const auto log_q = [&](int position, int predecessor_rank) {
            const int column = b * k + position;
            const int prev   = position == 0 ? anchors[b] : ids[(column - 1) * kCandidates + predecessor_rank];
            std::vector<double> edge(kCandidates);
            for (int s = 0; s < kCandidates; ++s) {
                double sum = 0;
                const int token = ids[column * kCandidates + s];
                for (int r = 0; r < kRank; ++r)
                    sum += static_cast<double>(predecessor[static_cast<std::size_t>(prev) * kRank + r]) *
                           hidden[static_cast<std::size_t>(column) * kRank + r] *
                           successor[static_cast<std::size_t>(token) * kRank + r];
                edge[s] = unary[column * kCandidates + s] + sum;
            }
            if (sampled)
                for (double& e : edge) e /= c.temperature[b];
            const double m = *std::max_element(edge.begin(), edge.end());
            double z       = 0;
            for (double e : edge) z += std::exp(e - m);
            for (double& e : edge) e = e - m - std::log(z);
            return edge;
        };
        struct Open { double value; int parent, position, rank; };
        std::vector<Open> open;
        std::vector<int> node_position(width, -1), node_rank(width, -1);
        const auto add_children = [&](int parent, int position, int rank, double value) {
            const auto q = log_q(position, rank);
            for (int s = 0; s < kCandidates; ++s) {
                double noise = 0;
                if (sampled) {
                    const double u = host_uniform(configs[b].seed, bases[b] + position,
                                                  ops::kSamplePurposeDraftTree,
                                                  static_cast<unsigned>(parent * kCandidates + s)) +
                                     0.5 / 16777216.0;
                    noise = -std::log(-std::log(u));
                    const float got = got_q[(static_cast<std::size_t>(b) * k + parent) * kCandidates + s];
                    if (std::abs(got - std::exp(q[s])) > 1e-5 * std::max(1.0, std::exp(q[s]) * 16))
                        failures += fail(label, "q of node " + std::to_string(parent) + " child " + std::to_string(s) +
                                                    " got " + std::to_string(got) + " want " + std::to_string(std::exp(q[s])));
                }
                open.push_back({value + q[s] + noise, parent, position, s});
            }
        };
        if (extent > 0) add_children(0, 0, 0, 0.0);
        bool tied = false;
        for (int n = 1; n <= extent && !tied; ++n) {
            int best = 0;
            for (std::size_t i = 1; i < open.size(); ++i)
                if (open[i].value > open[best].value) best = static_cast<int>(i);
            double second = -INFINITY;
            for (std::size_t i = 0; i < open.size(); ++i)
                if (static_cast<int>(i) != best) second = std::max(second, open[i].value);
            const Open chosen = open[best];
            const int got_parent = got_parents[b * k + n - 1];
            const int got_token  = got_drafts[b * k + n - 1];
            const int want_token = ids[(b * k + chosen.position) * kCandidates + chosen.rank];
            if (got_parent != chosen.parent || got_token != want_token) {
                if (chosen.value - second < 1e-4) { tied = true; ++ties; break; }
                failures += fail(label, "row " + std::to_string(b) + " node " + std::to_string(n) +
                                            " differs from the FP64 best-first tree");
                tied = true;
                break;
            }
            const unsigned long long want_mask = mask_at(chosen.parent) | (1ull << n);
            if (mask_at(n) != want_mask) failures += fail(label, "mask of node " + std::to_string(n));
            if (got_rope[b * width + n] != bases[b] + chosen.position + 1) failures += fail(label, "RoPE of node");
            if (std::popcount(mask_at(n)) - 1 != chosen.position + 1) failures += fail(label, "depth");
            open[best].value = -INFINITY;
            if (n < extent && chosen.position + 1 < extent)
                add_children(n, chosen.position + 1, chosen.rank, chosen.value);
        }
        if (tied) continue;
        if (mask_at(0) != 1ull || got_rope[b * width] != bases[b]) failures += fail(label, "anchor column");
        for (int n = extent + 1; n < width; ++n) {
            if (mask_at(n) != (2ull << n) - 1ull) failures += fail(label, "tail mask");
            if (got_rope[b * width + n] != bases[b] + extent) failures += fail(label, "tail RoPE");
        }
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << " K=" << k << " B=" << batch
              << (ties ? " (" + std::to_string(ties) + " near-tie rows not compared)" : std::string()) << '\n';
    return failures;
}

// ---- speculative_accept_sparse_drafts with a draft tree --------------------------------------

constexpr int kGlimmerRows = 202048; // Muse Glimmer's logit rows, every one a token

// One tree-verified acceptance: K drafts over B rows at Glimmer's vocabulary. Each column holds a
// handful of finite logits (every other token is -inf), so its sampled distribution at temperature
// 1, top_k 64, top_p 1 is the softmax over them, in descending order.
struct TreeRound {
    int k, batch;
    std::vector<std::uint16_t> logits;   // [R, K+1, B]
    std::vector<int> targets;            // [K+1, B], each column's argmax
    std::vector<int> drafts, parents;    // [K, B]
    std::vector<int> ids;                // [16, K, B]
    std::vector<float> q;                // [16, K, B]
    std::vector<int> extents, rows, lengths;
    std::vector<ops::SamplingConfig> configs;

    TreeRound(int k_, int batch_)
        : k(k_), batch(batch_),
          logits(static_cast<std::size_t>(kGlimmerRows) * (k_ + 1) * batch_, 0xFF80u),
          targets(static_cast<std::size_t>(k_ + 1) * batch_), drafts(static_cast<std::size_t>(k_) * batch_),
          parents(drafts.size()), ids(static_cast<std::size_t>(kCandidates) * k_ * batch_),
          q(ids.size()), extents(batch_), rows(batch_), lengths(batch_), configs(batch_) {}

    std::uint16_t& logit(int b, int column, int token) {
        return logits[(static_cast<std::size_t>(b) * (k + 1) + column) * kGlimmerRows + token];
    }
    // Column c's distribution: tokens by descending probability.
    std::vector<std::pair<int, double>> distribution(int b, int column) const {
        std::vector<std::pair<int, double>> d;
        const std::size_t base = (static_cast<std::size_t>(b) * (k + 1) + column) * kGlimmerRows;
        for (int v = 0; v < kGlimmerRows; ++v) {
            const float x = bf16_to_f32(logits[base + v]);
            if (std::isfinite(x)) d.emplace_back(v, x);
        }
        std::sort(d.begin(), d.end(), [](const auto& l, const auto& r) {
            return l.second != r.second ? l.second > r.second : l.first < r.first;
        });
        const double top = d.front().second;
        double z         = 0;
        for (auto& e : d) z += (e.second = std::exp(e.second - top));
        for (auto& e : d) e.second /= z;
        return d;
    }
};

struct TreeExpected {
    std::vector<int> licensed, counts, accepted, lengths, anchors, path;
};

// The Op's contract, in FP64: the greedy walk, and recursive rejection sampling for sampled rows.
TreeExpected tree_oracle(const TreeRound& r) {
    const int k = r.k, width = k + 1;
    TreeExpected e{std::vector<int>(static_cast<std::size_t>(width) * r.batch, 0),
                   std::vector<int>(r.batch), std::vector<int>(r.batch), r.lengths,
                   std::vector<int>(r.batch), std::vector<int>(static_cast<std::size_t>(width) * r.batch)};
    for (int b = 0; b < r.batch; ++b) {
        const int extent = std::clamp(r.extents[b], 0, k);
        const auto children = [&](int column) {
            std::vector<int> c;
            for (int n = column + 1; n <= extent; ++n)
                if (r.parents[b * k + n - 1] == column) c.push_back(n);
            return c;
        };
        std::vector<int> path = {0};
        int terminal          = 0;
        if (r.rows[b] == ops::kDraftTreeGreedyRow) {
            int current = 0;
            while (true) {
                int next = 0;
                for (int c : children(current))
                    if (r.drafts[b * k + c - 1] == r.targets[b * width + current]) { next = c; break; }
                if (next == 0) break;
                path.push_back(current = next);
            }
            terminal = r.targets[b * width + current];
        } else {
            const auto& cfg = r.configs[b];
            int current = 0, depth = 0;
            while (true) {
                auto p = r.distribution(b, current);
                std::vector<double> residual(p.size());
                for (std::size_t i = 0; i < p.size(); ++i) residual[i] = p[i].second;
                const auto kids = children(current);
                std::vector<double> qq(kCandidates);
                const int* q_ids = &r.ids[(static_cast<std::size_t>(b) * k + depth) * kCandidates];
                for (int c = 0; c < kCandidates && !kids.empty(); ++c)
                    qq[c] = r.q[(static_cast<std::size_t>(b) * k + current) * kCandidates + c];
                int next = 0;
                for (std::size_t j = 0; j < kids.size(); ++j) {
                    const int x = r.drafts[b * k + kids[j] - 1];
                    double mass = 0, rx = 0, qx = 0;
                    for (std::size_t i = 0; i < p.size(); ++i) {
                        mass += residual[i];
                        if (p[i].first == x) rx = residual[i];
                    }
                    int xc = -1;
                    for (int c = 0; c < kCandidates; ++c)
                        if (q_ids[c] == x) xc = c;
                    qx              = xc >= 0 ? qq[xc] : 0;
                    const double px = mass > 0 ? rx / mass : 0;
                    const double u  = host_uniform(cfg.seed, r.lengths[b] + depth + 1,
                                                   ops::kSamplePurposeSpeculativeAccept, static_cast<unsigned>(j));
                    if (xc >= 0 && (px >= qx || u * qx < px)) { next = kids[j]; break; }
                    for (std::size_t i = 0; i < p.size(); ++i) {
                        double qt = 0;
                        for (int c = 0; c < kCandidates; ++c)
                            if (q_ids[c] == p[i].first) qt = qq[c];
                        residual[i] = std::max(residual[i] / mass - qt, 0.0);
                    }
                    if (xc >= 0) qq[xc] = 0;
                    double qs = 0;
                    for (double v : qq) qs += v;
                    for (double& v : qq) v = qs > 0 ? v / qs : 0;
                }
                if (next != 0) {
                    path.push_back(current = next);
                    ++depth;
                    continue;
                }
                const int purpose = kids.empty() ? ops::kSamplePurposeSpeculativeBonus
                                                 : ops::kSamplePurposeSpeculativeCorrection;
                double mass = 0;
                for (double v : residual) mass += v;
                const double goal = host_uniform(cfg.seed, r.lengths[b] + depth + 1, purpose, 0) * mass;
                double cdf = 0;
                terminal   = -1;
                for (std::size_t i = 0; i < p.size(); ++i) {
                    if (!(residual[i] > 0)) continue;
                    cdf += residual[i];
                    terminal = p[i].first;
                    if (goal < cdf) break;
                }
                break;
            }
        }
        const int a = static_cast<int>(path.size()) - 1;
        for (int i = 0; i < a; ++i) e.licensed[b * width + i] = r.drafts[b * k + path[i + 1] - 1];
        e.licensed[b * width + a] = terminal;
        e.counts[b]   = a + 1;
        e.accepted[b] = a;
        e.lengths[b] += a + 1;
        e.anchors[b] = terminal;
        for (int i = 0; i < width; ++i) e.path[b * width + i] = i <= a ? path[i] : i;
    }
    return e;
}

struct TreeResult {
    std::vector<int> licensed, counts, accepted, lengths, anchors, path;
};

// Runs the Op on the round (general route, as Muse Glimmer's DFlash2 does). Logits are uploaded
// once and drafts/parents/configs on every call, for the sampling-law loop.
struct TreeRunner {
    const TreeRound& r;
    DeviceBuffer d_logits, d_targets, d_ids, d_q, d_extents, d_rows;
    DeviceBuffer d_workspace;
    explicit TreeRunner(const TreeRound& round)
        : r(round), d_logits(to_device(round.logits)), d_targets(to_device(round.targets)),
          d_ids(to_device(round.ids)), d_q(to_device(round.q)), d_extents(to_device(round.extents)),
          d_rows(to_device(round.rows)),
          d_workspace(ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
              kGlimmerRows, {false}, round.k, round.k, round.batch, round.batch)) {}
    TreeResult run() {
        const int k = r.k, width = k + 1, batch = r.batch;
        auto d_drafts  = to_device(r.drafts);
        auto d_parents = to_device(r.parents);
        auto d_configs = to_device(r.configs);
        auto d_lengths = to_device(r.lengths);
        DeviceBuffer d_anchors(batch * 4), d_licensed(static_cast<std::size_t>(width) * batch * 4),
            d_counts(batch * 4), d_accepted(batch * 4), d_path(static_cast<std::size_t>(width) * batch * 4);
        Tensor t_drafts(d_drafts.p, DType::I32, {k, batch});
        Tensor t_lengths(d_lengths.p, DType::I32, {batch}), t_anchors(d_anchors.p, DType::I32, {batch});
        Tensor t_licensed(d_licensed.p, DType::I32, {width, batch});
        Tensor t_counts(d_counts.p, DType::I32, {batch}), t_accepted(d_accepted.p, DType::I32, {batch});
        const ops::SpeculativeDraftTree tree{Tensor(d_parents.p, DType::I32, {k, batch}),
                                             Tensor(d_rows.p, DType::I32, {batch}),
                                             Tensor(d_path.p, DType::I32, {width, batch})};
        WorkspaceArena workspace(DeviceSpan{d_workspace.p, d_workspace.bytes});
        ops::speculative_accept_sparse_drafts(
            Tensor(d_targets.p, DType::I32, {width, batch}),
            Tensor(d_logits.p, DType::BF16, {kGlimmerRows, width, batch}), t_drafts,
            Tensor(d_ids.p, DType::I32, {kCandidates, k, batch}),
            Tensor(d_q.p, DType::FP32, {kCandidates, k, batch}),
            Tensor(d_extents.p, DType::I32, {batch}), t_lengths, t_anchors, t_licensed, t_counts,
            t_accepted, kGlimmerRows, static_cast<const ops::SamplingConfig*>(d_configs.p), {false},
            workspace, nullptr, nullptr, &tree);
        cuda_synchronize();
        return {from_device<int>(d_licensed, static_cast<std::size_t>(width) * batch),
                from_device<int>(d_counts, batch), from_device<int>(d_accepted, batch),
                from_device<int>(d_lengths, batch), from_device<int>(d_anchors, batch),
                from_device<int>(d_path, static_cast<std::size_t>(width) * batch)};
    }
};

// A random tree per row (each node's parent an earlier column), siblings distinct candidates of
// their depth, columns with finite logits on most of the next depth's candidates and on a few other
// tokens. Rows alternate greedy tree, sampled tree and chain kinds.
TreeRound random_tree_round(int k, int batch, std::uint64_t seed) {
    Random random(seed);
    TreeRound r(k, batch);
    for (int b = 0; b < batch; ++b) {
        const int kind = b % 3 == 0 ? ops::kDraftTreeSampledRow
                         : b % 3 == 1 ? ops::kDraftTreeGreedyRow : ops::kDraftTreeChainRow;
        r.rows[b]       = kind;
        r.extents[b]    = b == batch - 1 ? k : std::max(0, k - random.below(4));
        r.lengths[b]    = 5000 + 101 * b;
        r.configs[b].temperature = kind == ops::kDraftTreeGreedyRow ? 0.0f : 1.0f;
        r.configs[b].top_k       = 64;
        r.configs[b].seed        = seed * 977 + b;
        for (int d = 0; d < k; ++d) {
            std::vector<int> pool(4096);
            std::iota(pool.begin(), pool.end(), 1000 + 4096 * (b * k + d) % 150000);
            for (int c = 0; c < kCandidates; ++c) {
                std::swap(pool[c], pool[c + random.below(4096 - c)]);
                r.ids[(static_cast<std::size_t>(b) * k + d) * kCandidates + c] = pool[c];
            }
        }
        std::vector<int> depth(k + 1, 0), used_rank(static_cast<std::size_t>(k + 1) * kCandidates, 0);
        for (int n = 1; n <= k; ++n) {
            int parent = kind == ops::kDraftTreeChainRow ? n - 1 : random.below(n);
            // Keep a node's depth below K so its token has a candidate position.
            while (depth[parent] >= k) parent = random.below(n);
            int rank = random.below(kCandidates);
            while (used_rank[parent * kCandidates + rank]) rank = (rank + 1) % kCandidates;
            used_rank[parent * kCandidates + rank] = 1;
            depth[n]                     = depth[parent] + 1;
            r.parents[b * k + n - 1]     = parent;
            r.drafts[b * k + n - 1]      = r.ids[(static_cast<std::size_t>(b) * k + depth[parent]) * kCandidates + rank];
        }
        for (int n = 0; n < k; ++n) {
            double z = 0;
            std::vector<double> w(kCandidates);
            for (auto& x : w) z += (x = 0.05 + random.unit());
            for (int c = 0; c < kCandidates; ++c)
                r.q[(static_cast<std::size_t>(b) * k + n) * kCandidates + c] = static_cast<float>(w[c] / z);
        }
        for (int column = 0; column <= k; ++column) {
            // Distinct BF16 logits: 2 - j / 32 for the j-th token chosen.
            const int d = std::min(depth[column], k - 1);
            std::vector<int> tokens;
            for (int c = 0; c < kCandidates; ++c)
                if (random.below(4) != 0) tokens.push_back(r.ids[(static_cast<std::size_t>(b) * k + d) * kCandidates + c]);
            for (int extra = 0; extra < 3 + random.below(30); ++extra) tokens.push_back(190000 + random.below(10000));
            std::sort(tokens.begin(), tokens.end());
            tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
            for (std::size_t i = tokens.size(); i > 1; --i) std::swap(tokens[i - 1], tokens[random.below(static_cast<int>(i))]);
            for (std::size_t j = 0; j < tokens.size(); ++j)
                r.logit(b, column, tokens[j]) = f32_to_bf16(2.0f - static_cast<float>(j) / 32.0f);
            r.targets[b * (k + 1) + column] = tokens.front();
        }
        // Greedy rows: make the target follow some child often, so the walk goes deep.
        if (kind == ops::kDraftTreeGreedyRow) {
            for (int column = 0; column <= k; ++column) {
                std::vector<int> kids;
                for (int n = column + 1; n <= k; ++n)
                    if (r.parents[b * k + n - 1] == column) kids.push_back(n);
                if (kids.empty() || random.below(5) == 0) continue;
                const int token = r.drafts[b * k + kids[random.below(static_cast<int>(kids.size()))] - 1];
                r.logit(b, column, token)        = f32_to_bf16(3.0f);
                r.targets[b * (k + 1) + column] = token;
            }
        }
    }
    return r;
}

int run_accept_tree_case(int k, int batch, std::uint64_t seed) {
    const std::string label =
        "speculative_accept_sparse_drafts tree K=" + std::to_string(k) + " B=" + std::to_string(batch) +
        " seed=" + std::to_string(seed);
    const TreeRound round = random_tree_round(k, batch, seed);
    const TreeExpected want = tree_oracle(round);
    TreeRunner runner(round);
    const TreeResult got = runner.run();
    int failures = 0;
    failures += verify_exact((label + " licensed").c_str(), got.licensed, want.licensed);
    failures += verify_exact((label + " counts").c_str(), got.counts, want.counts);
    failures += verify_exact((label + " accepted").c_str(), got.accepted, want.accepted);
    failures += verify_exact((label + " lengths").c_str(), got.lengths, want.lengths);
    failures += verify_exact((label + " anchors").c_str(), got.anchors, want.anchors);
    failures += verify_exact((label + " path").c_str(), got.path, want.path);
    int deep = 0;
    for (int a : want.accepted) deep = std::max(deep, a);
    std::cout << (failures ? "FAIL " : "PASS ") << label << " (deepest path " << deep << ")\n";
    return failures;
}

// A sampled tree row whose root column diverged (NaN logits) licenses the non-finite sentinel, not
// a token: one licensed kSamplerNonFiniteToken, nothing accepted, the path left in place. The
// greedy and chain rows of the same round decide normally.
int run_accept_tree_non_finite_case() {
    const std::string label = "speculative_accept_sparse_drafts tree non-finite";
    TreeRound r = random_tree_round(7, 3, 99);
    const int k = r.k, width = k + 1;
    TreeExpected want = tree_oracle(r);
    for (int v = 0; v < kGlimmerRows; ++v)
        if (std::isfinite(bf16_to_f32(r.logit(0, 0, v)))) r.logit(0, 0, v) = 0x7FC0u; // row 0 is sampled
    for (int i = 0; i < width; ++i) {
        want.licensed[i] = i == 0 ? ops::kSamplerNonFiniteToken : 0;
        want.path[i]     = i;
    }
    want.counts[0]   = 1;
    want.accepted[0] = 0;
    want.lengths[0]  = r.lengths[0] + 1;
    want.anchors[0]  = ops::kSamplerNonFiniteToken;
    TreeRunner runner(r);
    const TreeResult got = runner.run();
    int failures = 0;
    failures += verify_exact((label + " licensed").c_str(), got.licensed, want.licensed);
    failures += verify_exact((label + " counts").c_str(), got.counts, want.counts);
    failures += verify_exact((label + " accepted").c_str(), got.accepted, want.accepted);
    failures += verify_exact((label + " lengths").c_str(), got.lengths, want.lengths);
    failures += verify_exact((label + " anchors").c_str(), got.anchors, want.anchors);
    failures += verify_exact((label + " path").c_str(), got.path, want.path);
    std::cout << (failures ? "FAIL " : "PASS ") << label << '\n';
    return failures;
}

// The law: with a node's children drawn from q without replacement, the first licensed token is
// distributed as the target's p at that node, whatever q is. Column 0 has p over 6 tokens; its
// three children are drawn fresh each trial (host Gumbel top-3 over q, which covers 4 of p's
// tokens and 12 others); over 8 rows x 600 trials, the counts must fit p (chi-square, 6 cells).
int run_accept_tree_law_case() {
    const std::string label = "speculative_accept_sparse_drafts sampled tree law";
    constexpr int k = 3, batch = 8, trials = 600;
    TreeRound r(k, batch);
    const std::vector<int> support = {500, 501, 502, 503, 504, 505};
    const std::vector<float> logit = {1.0f, 0.75f, 0.5f, 0.0f, -0.5f, -1.0f};
    std::vector<int> q_ids(kCandidates);
    for (int c = 0; c < kCandidates; ++c) q_ids[c] = c < 4 ? 502 - c + 1 : 900 + c; // 503, 502, 501, 500
    std::vector<double> q(kCandidates);
    double z = 0;
    for (int c = 0; c < kCandidates; ++c) z += (q[c] = c < 4 ? 0.2 * (c + 1) : 0.05);
    for (auto& x : q) x /= z;
    for (int b = 0; b < batch; ++b) {
        r.rows[b] = ops::kDraftTreeSampledRow;
        r.extents[b] = k;
        r.configs[b].temperature = 1.0f;
        r.configs[b].top_k       = 64;
        for (int column = 0; column <= k; ++column)
            for (std::size_t j = 0; j < support.size(); ++j) r.logit(b, column, support[j]) = f32_to_bf16(logit[j]);
        for (int d = 0; d < k; ++d)
            for (int c = 0; c < kCandidates; ++c) {
                r.ids[(static_cast<std::size_t>(b) * k + d) * kCandidates + c] = q_ids[c];
                r.q[(static_cast<std::size_t>(b) * k + d) * kCandidates + c]   = static_cast<float>(q[c]);
            }
        for (int n = 1; n <= k; ++n) r.parents[b * k + n - 1] = 0;
    }
    TreeRunner runner(r);
    std::vector<double> p(support.size());
    double pz = 0;
    for (std::size_t j = 0; j < support.size(); ++j) pz += (p[j] = std::exp(static_cast<double>(logit[j])));
    for (auto& x : p) x /= pz;
    std::vector<int> counts(support.size(), 0);
    int other = 0;
    Random random(2026);
    for (int trial = 0; trial < trials; ++trial) {
        for (int b = 0; b < batch; ++b) {
            std::vector<std::pair<double, int>> keys(kCandidates);
            for (int c = 0; c < kCandidates; ++c)
                keys[c] = {std::log(q[c]) - std::log(-std::log(random.unit() + 1e-300)), c};
            std::sort(keys.begin(), keys.end(), std::greater<>());
            for (int n = 1; n <= k; ++n) r.drafts[b * k + n - 1] = q_ids[keys[n - 1].second];
            r.configs[b].seed = random.next();
            r.lengths[b]      = 1000 + trial;
        }
        const TreeResult got = runner.run();
        for (int b = 0; b < batch; ++b) {
            const auto it = std::find(support.begin(), support.end(), got.licensed[b * (k + 1)]);
            if (it == support.end()) ++other;
            else ++counts[it - support.begin()];
        }
    }
    const double n = static_cast<double>(trials) * batch;
    double chi2    = 0;
    for (std::size_t j = 0; j < support.size(); ++j) chi2 += std::pow(counts[j] - n * p[j], 2) / (n * p[j]);
    // 5 degrees of freedom: P(chi2 > 25.7) = 1e-4.
    const bool ok = other == 0 && chi2 < 25.7;
    std::cout << (ok ? "PASS " : "FAIL ") << label << " chi2=" << chi2 << " over " << n << " draws\n";
    return ok ? 0 : 1;
}

std::vector<int> increasing_path(Random& random, int width) {
    std::vector<int> path(width);
    std::iota(path.begin(), path.end(), 0);
    const int accepted = random.below(width);
    int column         = 0;
    for (int i = 1; i <= accepted; ++i) {
        const int room = (width - 1) - column - (accepted - i);
        column += 1 + random.below(std::max(1, room));
        path[i] = std::min(column, width - 1 - (accepted - i));
        column  = path[i];
    }
    return path;
}

int run_compact_case(std::uint64_t seed, int elements, bool rows_map) {
    const std::string label = "draft_tree_compact_columns D=" + std::to_string(elements) +
                              (rows_map ? " row map" : "") + " seed=" + std::to_string(seed);
    constexpr int width = 16, batch = 3, allocated_width = 20, rows = 5;
    Random random(seed);
    std::vector<int> path;
    for (int b = 0; b < batch; ++b) {
        const auto p = increasing_path(random, width);
        path.insert(path.end(), p.begin(), p.end());
    }
    std::vector<int> row_map = {4, 0, 2};
    const std::size_t column_stride = static_cast<std::size_t>(elements) + (elements % 8 == 0 ? 8 : 3);
    const std::size_t row_stride    = column_stride * allocated_width;
    std::vector<std::uint16_t> values(row_stride * rows);
    for (auto& v : values) v = static_cast<std::uint16_t>(random.next());
    std::vector<std::uint16_t> want = values;
    for (int b = 0; b < batch; ++b) {
        const int r = rows_map ? row_map[b] : b;
        for (int i = 1; i < width; ++i) {
            const int from = path[b * width + i];
            if (from == i) continue;
            for (int e = 0; e < elements; ++e)
                want[r * row_stride + i * column_stride + e] = want[r * row_stride + from * column_stride + e];
        }
    }
    auto d_values = to_device(values);
    auto d_path   = to_device(path);
    auto d_rows   = to_device(row_map);
    Tensor t_values(d_values.p, DType::BF16, {elements, allocated_width, rows});
    t_values.nb[1] = static_cast<std::int64_t>(column_stride * 2);
    t_values.nb[2] = static_cast<std::int64_t>(row_stride * 2);
    t_values.nb[3] = t_values.nb[2] * rows;
    Tensor t_path(d_path.p, DType::I32, {width, batch});
    Tensor t_rows = rows_map ? Tensor(d_rows.p, DType::I32, {batch}) : Tensor{};
    ops::draft_tree_compact_columns(t_path, t_rows, t_values, nullptr);
    cuda_synchronize();
    const int failures = verify_exact(label.c_str(), from_device<std::uint16_t>(d_values, values.size()), want);
    std::cout << (failures ? "FAIL " : "PASS ") << label << '\n';
    return failures;
}

int run_kv_compact_case(std::uint64_t seed) {
    const std::string label = "kv_cache_compact_tree seed=" + std::to_string(seed);
    constexpr int kD = 128, kHkv = 2, kPage = kPagedKVPageSize, layers = 3, batch = 2, width = 16;
    constexpr int logical_pages = 4, physical_pages = batch * logical_pages;
    Random random(seed);
    std::vector<int> tables(batch * logical_pages);
    std::iota(tables.begin(), tables.end(), 0);
    for (int i = physical_pages - 1; i > 0; --i) std::swap(tables[i], tables[random.below(i + 1)]);
    std::vector<int> bases = {kPage - 5, 2 * kPage - 9}; // a block that crosses a page boundary
    std::vector<int> table_rows = {1, 0};
    std::vector<int> path;
    for (int b = 0; b < batch; ++b) {
        const auto p = increasing_path(random, width);
        path.insert(path.end(), p.begin(), p.end());
    }
    const std::size_t plane = static_cast<std::size_t>(physical_pages) * kHkv * kPage * kD;
    std::vector<std::vector<std::uint16_t>> keys(layers), vals(layers), want_k(layers), want_v(layers);
    std::vector<DeviceBuffer> d_k, d_v;
    for (int l = 0; l < layers; ++l) {
        keys[l].resize(plane);
        vals[l].resize(plane);
        for (auto& x : keys[l]) x = static_cast<std::uint16_t>(random.next());
        for (auto& x : vals[l]) x = static_cast<std::uint16_t>(random.next());
        want_k[l] = keys[l];
        want_v[l] = vals[l];
        d_k.push_back(to_device(keys[l]));
        d_v.push_back(to_device(vals[l]));
    }
    const auto index = [&](int row, int position, int head, int d) {
        const int page = tables[table_rows[row] * logical_pages + position / kPage];
        return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + position % kPage) * kD + d;
    };
    for (int l = 0; l < layers; ++l)
        for (int b = 0; b < batch; ++b)
            for (int i = 1; i < width; ++i) {
                const int from = path[b * width + i];
                if (from == i) continue;
                for (int h = 0; h < kHkv; ++h)
                    for (int d = 0; d < kD; ++d) {
                        want_k[l][index(b, bases[b] + i, h, d)] = want_k[l][index(b, bases[b] + from, h, d)];
                        want_v[l][index(b, bases[b] + i, h, d)] = want_v[l][index(b, bases[b] + from, h, d)];
                    }
            }
    auto d_tables = to_device(tables);
    auto d_path = to_device(path);
    // The verify's cache positions: column 0 is the base the Op reads.
    std::vector<int> positions(static_cast<std::size_t>(width) * batch);
    for (int b = 0; b < batch; ++b)
        for (int i = 0; i < width; ++i) positions[b * width + i] = bases[b] + i;
    auto d_positions = to_device(positions);
    auto d_table_rows = to_device(table_rows);
    std::vector<PagedKVBatchLayerView> views(layers);
    for (int l = 0; l < layers; ++l) {
        views[l].k_pages      = Tensor(d_k[l].p, DType::BF16, {kD, kPage, kHkv, physical_pages});
        views[l].v_pages      = Tensor(d_v[l].p, DType::BF16, {kD, kPage, kHkv, physical_pages});
        views[l].block_tables = Tensor(d_tables.p, DType::I32, {logical_pages, batch});
        views[l].head_dim     = kD;
        views[l].num_kv_heads = kHkv;
        views[l].storage      = KvCacheStorage::BFloat16;
    }
    ops::kv_cache_compact_tree(views, Tensor(d_path.p, DType::I32, {width, batch}),
                               Tensor(d_positions.p, DType::I32, {width, batch}),
                               Tensor(d_table_rows.p, DType::I32, {batch}), nullptr);
    cuda_synchronize();
    int failures = 0;
    for (int l = 0; l < layers; ++l) {
        failures += verify_exact("kv compact keys", from_device<std::uint16_t>(d_k[l], plane), want_k[l]);
        failures += verify_exact("kv compact values", from_device<std::uint16_t>(d_v[l], plane), want_v[l]);
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << '\n';
    return failures;
}

// ---- tree-masked causal attention ------------------------------------------------------------

int run_attention_case(std::uint32_t window, std::vector<int> contexts, std::uint64_t seed) {
    constexpr int kD = 128, kHq = 32, kHkv = 2, kGroup = kHq / kHkv, kPage = kPagedKVPageSize;
    constexpr int width = 16;
    const int batch = static_cast<int>(contexts.size());
    std::string label = "causal_softmax_attention tree [128,32,2] window=" +
                        (window ? std::to_string(window) : std::string("global")) + " contexts=";
    for (int b = 0; b < batch; ++b) label += (b ? "," : "") + std::to_string(contexts[b]);
    Random random(seed);
    const float scale = 3.87f / std::sqrt(128.0f);
    int max_position  = 0;
    for (int ctx : contexts) max_position = std::max(max_position, ctx + width);
    const int logical_pages = (max_position + kPage - 1) / kPage + 1;
    const int physical      = logical_pages * batch;
    std::vector<int> tables(static_cast<std::size_t>(logical_pages) * batch);
    std::iota(tables.begin(), tables.end(), 0);
    for (int i = physical - 1; i > 0; --i) std::swap(tables[i], tables[random.below(i + 1)]);
    const std::size_t plane = static_cast<std::size_t>(physical) * kHkv * kPage * kD;
    auto cache_k = bf16_values(random, plane, -1.5f, 1.5f);
    auto cache_v = bf16_values(random, plane, -1.0f, 1.0f);
    const auto q = bf16_values(random, static_cast<std::size_t>(kD) * kHq * width * batch, -1.5f, 1.5f);
    const auto k = bf16_values(random, static_cast<std::size_t>(kD) * kHkv * width * batch, -1.5f, 1.5f);
    const auto v = bf16_values(random, static_cast<std::size_t>(kD) * kHkv * width * batch, -1.0f, 1.0f);
    std::vector<int> positions(width * batch), rows(batch);
    std::vector<long long> masks(width * batch);
    for (int b = 0; b < batch; ++b) {
        rows[b] = b;
        unsigned long long m[width];
        m[0] = 1;
        for (int j = 0; j < width; ++j) {
            positions[b * width + j] = contexts[b] + j;
            if (j > 0) m[j] = m[random.below(j)] | (1ull << j);
            masks[b * width + j] = static_cast<long long>(m[j]);
        }
    }
    const auto pool = [&](int row, int position, int head, int d) {
        const int page = tables[row * logical_pages + position / kPage];
        return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + position % kPage) * kD + d;
    };
    std::vector<std::uint16_t> k_bits(plane), v_bits(plane);
    for (std::size_t i = 0; i < plane; ++i) {
        k_bits[i] = f32_to_bf16(cache_k[i]);
        v_bits[i] = f32_to_bf16(cache_v[i]);
    }
    auto d_ck = to_device(k_bits);
    auto d_cv = to_device(v_bits);
    auto d_q = to_device_bf16(q);
    auto d_k = to_device_bf16(k);
    auto d_v = to_device_bf16(v);
    auto d_positions = to_device(positions);
    auto d_rows = to_device(rows);
    auto d_tables = to_device(tables);
    auto d_masks = to_device(masks);
    DeviceBuffer d_out(static_cast<std::size_t>(kD) * kHq * width * batch * 2);
    PagedKVBatchLayerView cache{};
    cache.k_pages      = Tensor(d_ck.p, DType::BF16, {kD, kPage, kHkv, physical});
    cache.v_pages      = Tensor(d_cv.p, DType::BF16, {kD, kPage, kHkv, physical});
    cache.block_tables = Tensor(d_tables.p, DType::I32, {logical_pages, batch});
    cache.head_dim     = kD;
    cache.num_kv_heads = kHkv;
    cache.storage      = KvCacheStorage::BFloat16;
    const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(max_position)};
    int device = 0, sms = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    const ops::AttentionHeadGeometry geometry{kD, kHq, kHkv};
    DeviceBuffer workspace_storage(std::max<std::size_t>(
        ops::causal_softmax_attention_workspace_capacity_bytes(
            geometry, KvCacheStorage::BFloat16, ops::CausalAttentionWindow{window}, envelope, batch,
            width, width, {nullptr, sms}),
        256));
    WorkspaceArena workspace(DeviceSpan{workspace_storage.p, workspace_storage.bytes});
    Tensor out(d_out.p, DType::BF16, {kD, kHq, width, batch});
    ops::causal_softmax_attention(
        Tensor(d_q.p, DType::BF16, {kD, kHq, width, batch}),
        Tensor(d_k.p, DType::BF16, {kD, kHkv, width, batch}),
        Tensor(d_v.p, DType::BF16, {kD, kHkv, width, batch}),
        Tensor(d_positions.p, DType::I32, {width, batch}), Tensor{},
        Tensor(d_rows.p, DType::I32, {batch}), geometry, scale, ops::CausalAttentionWindow{window},
        ops::CausalAttentionTree{Tensor(d_masks.p, DType::I64, {width, batch})}, cache, envelope,
        workspace, out, {nullptr, sms});
    cuda_synchronize();
    const auto got = from_device_bf16(d_out, static_cast<std::size_t>(kD) * kHq * width * batch);
    double error = 0, norm = 0;
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < width; ++j) {
            const auto m     = static_cast<unsigned long long>(masks[b * width + j]);
            const int depth  = std::popcount(m) - 1;
            const int first  = contexts[b];
            const int low    = window ? std::max(0, first + depth - static_cast<int>(window) + 1) : 0;
            for (int h = 0; h < kHq; ++h) {
                const int kv = h / kGroup;
                std::vector<double> scores;
                std::vector<const float*> values;
                std::vector<double> value_storage;
                std::vector<std::vector<double>> vrows;
                const auto qv = [&](int d) { return static_cast<double>(q[((static_cast<std::size_t>(b) * width + j) * kHq + h) * kD + d]); };
                for (int p = low; p < first; ++p) {
                    double s = 0;
                    std::vector<double> vr(kD);
                    for (int d = 0; d < kD; ++d) {
                        s += qv(d) * cache_k[pool(b, p, kv, d)];
                        vr[d] = cache_v[pool(b, p, kv, d)];
                    }
                    scores.push_back(s * scale);
                    vrows.push_back(std::move(vr));
                }
                for (int i = 0; i <= j; ++i) {
                    if (!((m >> i) & 1ull)) continue;
                    double s = 0;
                    std::vector<double> vr(kD);
                    for (int d = 0; d < kD; ++d) {
                        const std::size_t at = ((static_cast<std::size_t>(b) * width + i) * kHkv + kv) * kD + d;
                        s += qv(d) * k[at];
                        vr[d] = v[at];
                    }
                    scores.push_back(s * scale);
                    vrows.push_back(std::move(vr));
                }
                const double mx = *std::max_element(scores.begin(), scores.end());
                double z = 0;
                for (double& s : scores) { s = std::exp(s - mx); z += s; }
                for (int d = 0; d < kD; ++d) {
                    double o = 0;
                    for (std::size_t t = 0; t < scores.size(); ++t) o += scores[t] / z * vrows[t][d];
                    const double g = got[((static_cast<std::size_t>(b) * width + j) * kHq + h) * kD + d];
                    error += (g - o) * (g - o);
                    norm += o * o;
                }
            }
        }
    const double relative = std::sqrt(error / std::max(norm, 1e-30));
    // The appended rows sit at the columns' slots, unchanged by the tree.
    const auto stored_k = from_device<std::uint16_t>(d_ck, plane);
    int failures = relative < 4.0e-3 ? 0 : fail(label, "relative L2 " + std::to_string(relative));
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < width; ++j)
            for (int h = 0; h < kHkv; ++h)
                for (int d = 0; d < kD; d += 37)
                    if (stored_k[pool(b, contexts[b] + j, h, d)] !=
                        f32_to_bf16(k[((static_cast<std::size_t>(b) * width + j) * kHkv + h) * kD + d]))
                        failures += fail(label, "appended key differs");
    std::cout << (failures ? "FAIL " : "PASS ") << label << " relative L2 " << relative << '\n';
    return failures;
}

int run_all() {
    int failures = 0;
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        failures += run_tree_case({"greedy", 15, {15}, {0.0f}, seed});
        failures += run_tree_case({"mixed rows", 7, {7, 7, 3, 0}, {0.0f, 1.0f, 0.0f, 0.0f}, seed + 10});
        failures += run_tree_case({"sampled", 15, {15, 15, 9}, {1.0f, 0.6f, 1.3f}, seed + 20});
        failures += run_tree_case({"penalised rows keep the chain", 7, {7, 7, 7, 7},
                                   {0.0f, 1.0f, 0.0f, 1.0f}, seed + 30, {0.0f, 0.0f, 0.5f, 0.5f}});
    }
    failures += run_tree_case({"short extents", 15, {15, 4, 1, 9, 15, 2, 15, 15},
                               {0, 0, 0, 0, 0.7f, 0, 0, 0}, 99});
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        failures += run_accept_tree_case(15, 8, seed);
        failures += run_accept_tree_case(7, 3, seed + 10);
    }
    failures += run_accept_tree_non_finite_case();
    failures += run_accept_tree_law_case();
    failures += run_compact_case(1, 6656, false);
    failures += run_compact_case(2, 33280, true);
    failures += run_compact_case(3, 201, true);
    failures += run_kv_compact_case(1);
    failures += run_kv_compact_case(2);
    failures += run_attention_case(0, {300}, 1);
    failures += run_attention_case(64, {300}, 2);
    failures += run_attention_case(64, {30, 200}, 3);
    failures += run_attention_case(2048, {2100, 5}, 4);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP ninfer_draft_tree_test: no CUDA device\n";
        return 77;
    }
    try {
        const int failures = run_all();
        if (failures) std::cerr << failures << " failure(s)\n";
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "ninfer_draft_tree_test threw: " << error.what() << '\n';
        return 1;
    }
}
