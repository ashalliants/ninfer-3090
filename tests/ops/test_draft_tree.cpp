// Tree verification for DFlash2 (ninfer/ops/draft_tree.h and CausalAttentionTree):
//   - candidate_selector_tree against an FP64 best-first reference (tree rows, chain rows, short
//     extents), allowing only near-tie disagreements;
//   - draft_tree_linearize against a host walk, including the forced mismatch at the accepted end;
//   - draft_tree_compact_columns over strided tensors and a row map, and kv_cache_compact_tree over
//     a shuffled page table, for BF16 and k8i4 caches;
//   - causal_softmax_attention with ancestor masks ([128,32,2], BF16 and k8i4, global and windowed) against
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
#include <optional>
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

// The device's sampling_uniform (ops/kernel/sampling_device.cuh).
float host_uniform(std::uint64_t seed, int position, int purpose, unsigned sub) {
    const auto mix = [](std::uint64_t x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    std::uint64_t key = mix(seed ^ (static_cast<std::uint64_t>(static_cast<unsigned>(position)) * 0xD1B54A32D192ED03ull));
    key = mix(key ^ (static_cast<std::uint64_t>(static_cast<unsigned>(purpose)) << 21) ^
              (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    return static_cast<float>(static_cast<unsigned>(key >> 40)) * (1.0f / 16777216.0f);
}

std::vector<float> bf16_values(Random& random, std::size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = bf16_to_f32(f32_to_bf16(random.uniform(lo, hi)));
    return v;
}

int fail(const std::string& label, const std::string& what) {
    std::cerr << "FAIL " << label << ": " << what << '\n';
    return 1;
}

// ---- candidate_selector_tree ---------------------------------------------------------------

struct TreeCase {
    std::string name;
    int k;
    std::vector<int> extents;      // per row
    std::vector<float> temperature; // per row
    std::uint64_t seed;
    std::vector<float> relaxed{};   // per row's relaxed_threshold; empty: none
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
    // Glimmer's codebook rows (the Op's registered vocabulary); the candidates use the first kVocab.
    constexpr int kCodebookRows = 202048;
    auto predecessor = bf16_values(random, static_cast<std::size_t>(kRank) * kVocab, -0.25f, 0.25f);
    auto successor   = bf16_values(random, static_cast<std::size_t>(kRank) * kVocab, -0.25f, 0.25f);
    predecessor.resize(static_cast<std::size_t>(kRank) * kCodebookRows, 0.0f);
    successor.resize(static_cast<std::size_t>(kRank) * kCodebookRows, 0.0f);
    std::vector<int> anchors(batch), bases(batch);
    for (int b = 0; b < batch; ++b) {
        anchors[b] = random.below(kVocab);
        bases[b]   = 100 + 37 * b;
    }
    std::vector<ops::SamplingConfig> configs(batch);
    for (int b = 0; b < batch; ++b) {
        configs[b].temperature       = c.temperature[b];
        configs[b].seed              = c.seed * 977 + b;
        configs[b].relaxed_threshold = c.relaxed.empty() ? 0.0f : c.relaxed[b];
    }
    // Sentinels where the Op must leave a chain row's RoPE positions alone. Column 0 holds the anchor's RoPE
    // position as the host writes it: the frontier plus the sequence's offset (nonzero after compressed media
    // positions), which a tree row's positions must keep.
    std::vector<int> drafts(static_cast<std::size_t>(k) * batch, -7), rope(static_cast<std::size_t>(width) * batch, -9);
    std::vector<int> rope_base(batch);
    for (int b = 0; b < batch; ++b) {
        rope_base[b]                              = bases[b] + (b % 3 == 0 ? 0 : 1000 * b - 2500);
        rope[static_cast<std::size_t>(b) * width] = rope_base[b];
    }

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
    DeviceBuffer d_q(static_cast<std::size_t>(kCandidates) * k * batch * 4);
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
    Tensor t_pred(d_pred.p, DType::BF16, {kRank, kCodebookRows});
    Tensor t_succ(d_succ.p, DType::BF16, {kRank, kCodebookRows});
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
    const auto got_ids = from_device<int>(d_ids, ids.size());
    d_ids              = to_device(ids); // the tree Op rewrote the sampled rows' laws in place
    t_ids              = Tensor(d_ids.p, DType::I32, {kCandidates, k, batch});
    // candidate_selector_path on the same inputs: every row's walked path, which chain rows keep.
    auto d_path_drafts = to_device(drafts);
    DeviceBuffer d_path_q(d_q.bytes);
    {
        Tensor drafts_out(d_path_drafts.p, DType::I32, {k, batch});
        Tensor q_out(d_path_q.p, DType::FP32, {kCandidates, k, batch});
        DeviceBuffer path_storage(ops::candidate_selector_path_workspace_capacity_bytes(k, k, batch, batch));
        WorkspaceArena path_workspace(DeviceSpan{path_storage.p, path_storage.bytes});
        ops::candidate_selector_path(t_ids, t_unary, t_hidden, t_anchors, t_pred, t_succ, t_bases,
                                     static_cast<const ops::SamplingConfig*>(d_configs.p), drafts_out,
                                     q_out, path_workspace, nullptr);
        cuda_synchronize();
    }
    const auto walked_drafts = from_device<int>(d_path_drafts, drafts.size());
    const auto walked_q      = from_device<float>(d_path_q, static_cast<std::size_t>(kCandidates) * k * batch);
    const auto got_drafts  = from_device<int>(d_drafts, drafts.size());
    const auto got_parents = from_device<int>(d_parents, static_cast<std::size_t>(k) * batch);
    const auto got_masks   = from_device<unsigned long long>(d_masks, static_cast<std::size_t>(width) * batch);
    const auto got_rope    = from_device<int>(d_rope, rope.size());
    const auto got_rows    = from_device<int>(d_tree_rows, batch);
    const auto got_q       = from_device<float>(d_q, walked_q.size());

    int failures = 0, ties = 0;
    for (int b = 0; b < batch; ++b) {
        const int extent = std::clamp(c.extents[b], 0, k);
        const bool tree  = !(configs[b].temperature > 0.0f && configs[b].relaxed_threshold > 0.0f);
        if (!tree || !(configs[b].temperature > 0.0f)) {
            const std::size_t row = static_cast<std::size_t>(kCandidates) * k;
            if (!std::equal(&got_q[b * row], &got_q[b * row] + row, &walked_q[b * row]) ||
                !std::equal(&got_ids[b * row], &got_ids[b * row] + row, &ids[b * row]))
                failures += fail(label, "a row without laws lost the walked path's");
        }
        const auto mask_at = [&](int n) { return got_masks[static_cast<std::size_t>(b) * width + n]; };
        if (got_rows[b] != (tree ? 1 : 0)) failures += fail(label, "tree_rows of row " + std::to_string(b));
        if (!tree) {
            for (int n = 0; n < width; ++n) {
                if (mask_at(n) != (2ull << n) - 1ull) failures += fail(label, "chain mask");
                if (n > 0 && got_parents[b * k + n - 1] != n - 1) failures += fail(label, "chain parent");
                if (got_rope[b * width + n] != rope[static_cast<std::size_t>(b) * width + n])
                    failures += fail(label, "chain row RoPE was written");
                if (n > 0 && got_drafts[b * k + n - 1] != walked_drafts[b * k + n - 1])
                    failures += fail(label, "chain row draft is not the walked path's");
            }
            continue;
        }
        // FP64 log weight of each child of (parent column, position, predecessor rank): the drafter's
        // log q, or for a sampled row half q and half the token drawn from it.
        const double temperature = configs[b].temperature;
        const auto log_q = [&](int parent, int position, int predecessor_rank) {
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
            const double m = *std::max_element(edge.begin(), edge.end());
            double z       = 0;
            const double t = temperature > 0 ? temperature : 1.0;
            for (double e : edge) z += std::exp((e - m) / t);
            for (double& e : edge) e = (e - m) / t - std::log(z);
            if (!(temperature > 0)) return edge;
            const float u = host_uniform(configs[b].seed, bases[b], ops::kSamplePurposeDFlash2Proposal, parent + 1);
            int drawn     = 0;
            double cdf    = std::exp(edge[0]);
            while (drawn < kCandidates - 1 && !(u < cdf)) cdf += std::exp(edge[++drawn]);
            // Column `parent`'s law sits in its own slot.
            for (int s = 0; s < kCandidates; ++s) {
                const std::size_t at = static_cast<std::size_t>(b * k + parent) * kCandidates + s;
                if (got_ids[at] != ids[column * kCandidates + s] || std::abs(got_q[at] - std::exp(edge[s])) > 1e-5)
                    failures += fail(label, "law of column " + std::to_string(parent));
                edge[s] = std::log(std::max(0.5 * std::exp(edge[s]) + (s == drawn ? 0.5 : 0.0), 1e-30));
            }
            return edge;
        };
        struct Open { double value; int parent, position, rank; };
        std::vector<Open> open;
        std::vector<int> node_position(width, -1), node_rank(width, -1);
        const auto add_children = [&](int parent, int position, int rank, double value) {
            const auto q = log_q(parent, position, rank);
            for (int s = 0; s < kCandidates; ++s) open.push_back({value + q[s], parent, position, s});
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
            if (got_rope[b * width + n] != rope_base[b] + chosen.position + 1) failures += fail(label, "RoPE of node");
            if (std::popcount(mask_at(n)) - 1 != chosen.position + 1) failures += fail(label, "depth");
            open[best].value = -INFINITY;
            if (n < extent && chosen.position + 1 < extent) add_children(n, chosen.position + 1, chosen.rank, chosen.value);
        }
        if (tied) continue;
        if (mask_at(0) != 1ull || got_rope[b * width] != rope_base[b]) failures += fail(label, "anchor column");
        for (int n = extent + 1; n < width; ++n) {
            if (mask_at(n) != (2ull << n) - 1ull) failures += fail(label, "tail mask");
            if (got_rope[b * width + n] != rope_base[b] + extent) failures += fail(label, "tail RoPE");
        }
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << " K=" << k << " B=" << batch
              << (ties ? " (" + std::to_string(ties) + " near-tie rows not compared)" : std::string()) << '\n';
    return failures;
}

// ---- the output law of a sampled tree ---------------------------------------------------------

// Whole rounds (tree, resolve, linearize, accept) over a target whose law depends on the branch: the
// first token must follow p(.|anchor) and the second, whenever the round emits one, p(.|first).
// Sampling, presence and frequency penalties, penalised greedy rows, and masked rows on the chain.
int run_output_law_case() {
    constexpr int k = 5, width = k + 1, batch = 8, kDomain = 4096, kRows = 202048, kTokens = 8, rounds = 2500;
    const std::string label = "sampled tree output law";
    Random random(4242);
    // Every position offers tokens 0..15; the target puts its mass on 0..kTokens-1.
    std::vector<int> ids(kCandidates * k * batch), anchors(batch, 9), bases(batch), extents(batch, k), rows(batch);
    std::vector<float> unary(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i]   = static_cast<int>(i % kCandidates);
        unary[i] = i % kCandidates < kTokens ? random.uniform(-1.5f, 1.5f) : -4.0f;
    }
    std::vector<std::vector<float>> table(kDomain, std::vector<float>(kTokens)); // logits after a token
    for (int t = 0; t < 16; ++t)
        for (float& x : table[t]) x = bf16_to_f32(f32_to_bf16(random.uniform(-1.5f, 1.5f)));
    std::vector<ops::SamplingConfig> configs(batch);
    std::vector<std::uint32_t> mask(static_cast<std::size_t>(kDomain / 32) * width, ~0u);
    for (int n = 0; n < width; ++n) mask[n * (kDomain / 32)] = ~((1u << 2) | (1u << 5)); // no 2, no 5
    auto d_mask = to_device(mask);
    for (int b = 0; b < batch; ++b) {
        configs[b].temperature = b == 7 ? 0.0f : (b % 2 ? 0.7f : 1.0f);
        if (b == 2 || b == 3 || b == 7) configs[b].presence_penalty = 1.25f;
        if (b == 3) configs[b].frequency_penalty = 0.5f;
        if (b == 4 || b == 5) configs[b].mask = {static_cast<const std::uint32_t*>(d_mask.p), kDomain / 32};
    }
    // The law of the token after `prefix` (the round's own tokens; the anchor is before it).
    const auto law = [&](int b, int previous, std::vector<int> prefix) {
        const auto& c = configs[b];
        std::vector<double> p(kTokens);
        double z = 0;
        for (int t = 0; t < kTokens; ++t) {
            const auto count = std::count(prefix.begin(), prefix.end(), t);
            const double x   = table[previous][t] - (count ? c.presence_penalty : 0.0f) - c.frequency_penalty * count;
            const bool legal = !c.mask.words || (t != 2 && t != 5);
            z += p[t] = legal ? std::exp(x / c.temperature) : 0.0;
        }
        for (double& x : p) x /= z;
        return p;
    };
    const auto hidden = bf16_values(random, static_cast<std::size_t>(kRank) * k * batch, -1.0f, 1.0f);
    auto predecessor = bf16_values(random, static_cast<std::size_t>(kRank) * 16, -0.1f, 0.1f);
    auto successor   = bf16_values(random, static_cast<std::size_t>(kRank) * 16, -0.1f, 0.1f);
    predecessor.resize(static_cast<std::size_t>(kRank) * kRows, 0.0f);
    successor.resize(static_cast<std::size_t>(kRank) * kRows, 0.0f);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(kRows) * width * batch, f32_to_bf16(-60.0f));
    auto d_logits = to_device(logits);
    auto d_unary = to_device(unary);
    auto d_hidden = to_device_bf16(hidden);
    auto d_pred = to_device_bf16(predecessor);
    auto d_succ = to_device_bf16(successor);
    auto d_extents = to_device(extents);
    const auto bytes = [](int n0, int n1 = 8, int n2 = 1) { // 8: the batch
         return static_cast<std::size_t>(n0) * n1 * n2 * 4; };
    DeviceBuffer d_ids(bytes(kCandidates, k, batch)), d_q(bytes(kCandidates, k, batch)), d_drafts(bytes(k)),
        d_parents(bytes(k)), d_masks(bytes(width) * 2), d_rope(bytes(width)), d_rows(bytes(1)), d_targets(bytes(width)),
        d_path(bytes(width)), d_licensed(bytes(width)), d_counts(bytes(1)), d_accepted(bytes(1)), d_anchors(bytes(1)),
        d_lengths(bytes(1)), d_bases(bytes(1)), d_configs(sizeof(ops::SamplingConfig) * batch);
    const auto upload = [](DeviceBuffer& to, const auto& from) {
        cuda_check(cudaMemcpy(to.p, from.data(), from.size() * sizeof(from[0]), cudaMemcpyHostToDevice), "upload");
    };
    Tensor t_ids(d_ids.p, DType::I32, {kCandidates, k, batch}), t_q(d_q.p, DType::FP32, {kCandidates, k, batch});
    Tensor t_drafts(d_drafts.p, DType::I32, {k, batch}), t_parents(d_parents.p, DType::I32, {k, batch});
    Tensor t_masks(d_masks.p, DType::I64, {width, batch}), t_rope(d_rope.p, DType::I32, {width, batch});
    Tensor t_rows(d_rows.p, DType::I32, {batch}), t_targets(d_targets.p, DType::I32, {width, batch});
    Tensor t_path(d_path.p, DType::I32, {width, batch}), t_licensed(d_licensed.p, DType::I32, {width, batch});
    Tensor t_counts(d_counts.p, DType::I32, {batch}), t_accepted(d_accepted.p, DType::I32, {batch});
    Tensor t_anchors(d_anchors.p, DType::I32, {batch}), t_lengths(d_lengths.p, DType::I32, {batch});
    Tensor t_bases(d_bases.p, DType::I32, {batch}), t_extents(d_extents.p, DType::I32, {batch});
    Tensor t_logits(d_logits.p, DType::BF16, {kRows, width, batch});
    const auto* device_configs = static_cast<const ops::SamplingConfig*>(d_configs.p);
    DeviceBuffer d_work(std::max(ops::candidate_selector_tree_workspace_bytes(k, batch),
                                 ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                                     kDomain, {false}, k, k, batch, batch)) + 4096);
    WorkspaceArena work(DeviceSpan{d_work.p, d_work.bytes});
    std::vector<std::vector<int>> first(batch, std::vector<int>(kTokens)), second(batch, std::vector<int>(kTokens * kTokens));
    int failures = 0;
    std::vector<long long> branched(batch); // rounds whose accepted path left the chain, a row
    long long emitted = 0;
    for (int round = 0; round < rounds && failures < 5; ++round) {
        for (int b = 0; b < batch; ++b) {
            configs[b].seed = 1000003ull * round + b;
            bases[b]        = 50 + round % 7;
        }
        upload(d_ids, ids);
        upload(d_anchors, anchors);
        upload(d_bases, bases);
        upload(d_lengths, bases);
        upload(d_configs, configs);
        upload(d_rope, std::vector<int>(static_cast<std::size_t>(width) * batch, 0));
        ops::candidate_selector_tree(t_ids, Tensor(d_unary.p, DType::FP32, {kCandidates, k, batch}),
                                     Tensor(d_hidden.p, DType::BF16, {kRank, k, batch}), t_anchors,
                                     Tensor(d_pred.p, DType::BF16, {kRank, kRows}),
                                     Tensor(d_succ.p, DType::BF16, {kRank, kRows}), t_bases, t_extents,
                                     device_configs, t_drafts, t_q, t_parents, t_masks, t_rope, t_rows, work, nullptr);
        cuda_synchronize();
        const auto drafts = from_device<int>(d_drafts, k * batch), parents = from_device<int>(d_parents, k * batch);
        // The target's logits: column n's follow its own token; the argmax is a greedy tree row's target.
        std::vector<int> targets(static_cast<std::size_t>(width) * batch);
        for (int b = 0; b < batch; ++b)
            for (int n = 0; n < width; ++n) {
                const auto& row = table[n == 0 ? anchors[b] : drafts[b * k + n - 1]];
                std::vector<std::uint16_t> bits(kTokens);
                for (int t = 0; t < kTokens; ++t) bits[t] = f32_to_bf16(row[t]);
                cuda_check(cudaMemcpy(static_cast<std::uint16_t*>(d_logits.p) +
                                          (static_cast<std::size_t>(b) * width + n) * kRows,
                                      bits.data(), bits.size() * 2, cudaMemcpyHostToDevice), "logits");
                targets[b * width + n] = static_cast<int>(std::max_element(row.begin(), row.end()) - row.begin());
            }
        upload(d_targets, targets);
        ops::draft_tree_resolve(t_logits, t_drafts, t_rows, t_parents, t_ids, t_q, t_extents, t_bases, t_targets,
                                kDomain, device_configs, work, nullptr);
        ops::draft_tree_linearize(t_rows, t_parents, t_extents, t_drafts, t_targets, t_path, kDomain, nullptr);
        ops::draft_tree_compact_columns(t_path, Tensor{}, t_logits, nullptr);
        ops::speculative_accept_sparse_drafts(t_targets, t_logits, t_drafts, t_ids, t_q, t_extents, t_lengths,
                                              t_anchors, t_licensed, t_counts, t_accepted, kDomain, device_configs,
                                              {false}, work, nullptr, nullptr, &t_rows);
        cuda_synchronize();
        const auto licensed = from_device<int>(d_licensed, width * batch), counts = from_device<int>(d_counts, batch);
        const auto path = from_device<int>(d_path, width * batch), lengths = from_device<int>(d_lengths, batch);
        for (int b = 0; b < batch; ++b) {
            const int* out = &licensed[b * width];
            if (counts[b] < 1 || counts[b] > width || lengths[b] != bases[b] + counts[b])
                failures += fail(label, "round length");
            for (int i = 0; i < counts[b]; ++i)
                if (out[i] < 0 || out[i] >= kTokens) failures += fail(label, "token " + std::to_string(out[i]));
            if (failures) break;
            if (b == 7) { // penalised greedy: every token is the argmax given the round so far
                int previous = anchors[b];
                for (int i = 0; i < counts[b]; ++i) {
                    int best = 0;
                    std::vector<float> x = table[previous];
                    for (int j = 0; j < i; ++j)
                        if (std::find(out, out + j, out[j]) == out + j) x[out[j]] -= configs[b].presence_penalty;
                    for (int t = 1; t < kTokens; ++t)
                        if (x[t] > x[best]) best = t;
                    if (out[i] != best) failures += fail(label, "penalised greedy token");
                    previous = out[i];
                }
                continue;
            }
            ++first[b][out[0]];
            emitted += counts[b];
            if (counts[b] > 1) {
                ++second[b][out[0] * kTokens + out[1]];
                bool off_chain = false;
                for (int i = 1; i < counts[b]; ++i) off_chain = off_chain || path[b * width + i] != i;
                branched[b] += off_chain;
            }
        }
    }
    double worst = 0;
    const auto test = [&](const int* seen, const std::vector<double>& p, const std::string& what) {
        const double total = std::accumulate(seen, seen + kTokens, 0.0);
        if (total < 200) return;
        double chi = 0;
        int cells  = -1;
        for (int t = 0; t < kTokens; ++t) {
            if (p[t] == 0) {
                if (seen[t]) failures += fail(label, what + " emitted a masked token");
                continue;
            }
            const double want = total * p[t];
            chi += (seen[t] - want) * (seen[t] - want) / want;
            ++cells;
        }
        const double z = (chi - cells) / std::sqrt(2.0 * cells);
        worst          = std::max(worst, z);
        if (z > 6) failures += fail(label, what + " is off the target law, z " + std::to_string(z));
    };
    for (int b = 0; b < 7; ++b) {
        test(first[b].data(), law(b, anchors[b], {}), "row " + std::to_string(b) + " first token");
        for (int t = 0; t < kTokens; ++t)
            test(&second[b][t * kTokens], law(b, t, {t}), "row " + std::to_string(b) + " after " + std::to_string(t));
    }
    for (int b = 0; b < 7; ++b) {
        const bool chain = configs[b].mask.words != nullptr; // masked rows keep the chain
        if ((branched[b] == 0) != chain)
            failures += fail(label, "row " + std::to_string(b) + " left the chain in " + std::to_string(branched[b]) + " rounds");
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << " worst z " << worst << ", tokens a round "
              << static_cast<double>(emitted) / (7.0 * rounds) << ", rounds off the chain";
    for (int b = 0; b < 7; ++b) std::cout << ' ' << branched[b];
    std::cout << '\n';
    return failures;
}

// ---- draft_tree_linearize ------------------------------------------------------------------

int run_linearize_case(std::uint64_t seed) {
    const std::string label = "draft_tree_linearize seed=" + std::to_string(seed);
    constexpr int k = 15, width = k + 1, batch = 3, kDomain = 1000;
    Random random(seed);
    std::vector<int> tree_rows = {1, 0, 1}, extents = {15, 15, 9};
    std::vector<int> parents(k * batch), drafts(k * batch), targets(width * batch);
    for (int b = 0; b < batch; ++b) {
        for (int n = 1; n <= k; ++n) {
            parents[b * k + n - 1] = tree_rows[b] ? random.below(n) : n - 1;
            // Few distinct tokens so siblings collide and walks go deep.
            drafts[b * k + n - 1] = random.below(4);
        }
        for (int n = 0; n < width; ++n) targets[b * width + n] = random.below(4);
    }
    // Host walk.
    std::vector<int> want_path(width * batch), want_drafts = drafts, want_targets = targets;
    for (int b = 0; b < batch; ++b) {
        int* path = &want_path[b * width];
        std::iota(path, path + width, 0);
        if (!tree_rows[b]) continue;
        int current = 0, steps = 0;
        while (steps < extents[b]) {
            int next = 0;
            for (int n = current + 1; n <= extents[b]; ++n)
                if (parents[b * k + n - 1] == current && drafts[b * k + n - 1] == targets[b * width + current]) {
                    next = n;
                    break;
                }
            if (!next) break;
            path[++steps] = next;
            current       = next;
        }
        for (int i = 0; i <= steps; ++i) want_targets[b * width + i] = targets[b * width + path[i]];
        for (int i = 0; i < steps; ++i) want_drafts[b * k + i] = drafts[b * k + path[i + 1] - 1];
        if (steps < k) want_drafts[b * k + steps] = (want_targets[b * width + steps] + 1) % kDomain;
    }
    auto d_rows = to_device(tree_rows);
    auto d_parents = to_device(parents);
    auto d_extents = to_device(extents);
    auto d_drafts = to_device(drafts);
    auto d_targets = to_device(targets);
    DeviceBuffer d_path(static_cast<std::size_t>(width) * batch * 4);
    Tensor t_rows(d_rows.p, DType::I32, {batch});
    Tensor t_parents(d_parents.p, DType::I32, {k, batch});
    Tensor t_extents(d_extents.p, DType::I32, {batch});
    Tensor t_drafts(d_drafts.p, DType::I32, {k, batch});
    Tensor t_targets(d_targets.p, DType::I32, {width, batch});
    Tensor t_path(d_path.p, DType::I32, {width, batch});
    ops::draft_tree_linearize(t_rows, t_parents, t_extents, t_drafts, t_targets, t_path, kDomain, nullptr);
    cuda_synchronize();
    int failures = 0;
    failures += verify_exact("linearize path", from_device<int>(d_path, want_path.size()), want_path);
    failures += verify_exact("linearize targets", from_device<int>(d_targets, want_targets.size()), want_targets);
    failures += verify_exact("linearize drafts", from_device<int>(d_drafts, want_drafts.size()), want_drafts);
    std::cout << (failures ? "FAIL " : "PASS ") << label << '\n';
    return failures;
}

// ---- draft_tree_compact_columns / kv_cache_compact_tree --------------------------------------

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
    auto d_bases = to_device(bases);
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
                               Tensor(d_bases.p, DType::I32, {batch}),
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

// The four planes of a k8i4 cache: INT8 keys with 2 FP16 scales a row, packed INT4 values (in the
// normalized-Hadamard basis) with 4.
struct K8i4Planes {
    static constexpr int kD = 128, kHkv = 2, kPage = kPagedKVPageSize;
    std::vector<std::uint8_t> k, v;
    std::vector<std::uint16_t> ks, vs;
    DeviceBuffer d_k, d_v, d_ks, d_vs;

    // Random bytes, or codes in the append's range under scales near those of unit-sized rows.
    K8i4Planes(Random& random, int pages, bool numeric)
        : k(rows(pages) * kD), v(rows(pages) * (kD / 2)), ks(rows(pages) * 2), vs(rows(pages) * 4) {
        // FP16 with exponent -7: 2^-7 * [1, 2).
        const auto scale = [&] {
            return static_cast<std::uint16_t>(numeric ? 0x2000 | (random.next() & 0x3ff) : random.next());
        };
        for (auto& x : k)
            x = numeric ? static_cast<std::uint8_t>(random.below(255) - 127) : static_cast<std::uint8_t>(random.next());
        for (auto& x : v)
            x = numeric ? static_cast<std::uint8_t>(((random.below(15) - 7) & 15) | (((random.below(15) - 7) & 15) << 4))
                        : static_cast<std::uint8_t>(random.next());
        for (auto& x : ks) x = scale();
        for (auto& x : vs) x = static_cast<std::uint16_t>(scale() + (numeric ? 4 << 10 : 0));
        d_k  = to_device(k);
        d_v  = to_device(v);
        d_ks = to_device(ks);
        d_vs = to_device(vs);
    }

    static std::size_t rows(int pages) { return static_cast<std::size_t>(pages) * kHkv * kPage; }

    void bind(PagedKVBatchLayerView& view, int pages) const {
        view.k_pages       = Tensor(d_k.p, DType::I8, {kD, kPage, kHkv, pages});
        view.v_pages       = Tensor(d_v.p, DType::U8, {kD / 2, kPage, kHkv, pages});
        view.k_scale_pages = Tensor(d_ks.p, DType::FP16, {2, kPage, kHkv, pages});
        view.v_scale_pages = Tensor(d_vs.p, DType::FP16, {4, kPage, kHkv, pages});
        view.storage       = KvCacheStorage::Int8KeyInt4Value;
    }

    void read_back() {
        k  = from_device<std::uint8_t>(d_k, k.size());
        v  = from_device<std::uint8_t>(d_v, v.size());
        ks = from_device<std::uint16_t>(d_ks, ks.size());
        vs = from_device<std::uint16_t>(d_vs, vs.size());
    }

    // The K and V the planes hold, one float an element, values rotated back.
    void decode(std::vector<float>& keys, std::vector<float>& values) const {
        const auto half = [](std::uint16_t bits) { // normal or zero, as every scale here is
            return (bits & 0x7c00) == 0 ? 0.0f
                                        : std::ldexp(1.0f + static_cast<float>(bits & 0x3ff) / 1024.0f,
                                                     ((bits >> 10) & 31) - 15);
        };
        const std::size_t count = k.size() / kD;
        keys.resize(k.size());
        values.resize(k.size());
        for (std::size_t r = 0; r < count; ++r) {
            float* row = &values[r * kD];
            for (int d = 0; d < kD; ++d) {
                keys[r * kD + d] = static_cast<float>(static_cast<std::int8_t>(k[r * kD + d])) * half(ks[r * 2 + d / 64]);
                const int nibble = (v[r * (kD / 2) + d / 2] >> (4 * (d % 2))) & 15;
                row[d]           = static_cast<float>(nibble > 7 ? nibble - 16 : nibble) * half(vs[r * 4 + d / 32]);
            }
            for (int step = 1; step < kD; step *= 2)
                for (int d = 0; d < kD; ++d)
                    if (!(d & step)) {
                        const float a = row[d], b = row[d + step];
                        row[d]        = a + b;
                        row[d + step] = a - b;
                    }
            for (int d = 0; d < kD; ++d) row[d] /= std::sqrt(128.0f);
        }
    }
};

int run_kv_compact_k8i4_case(std::uint64_t seed) {
    const std::string label = "kv_cache_compact_tree k8i4 seed=" + std::to_string(seed);
    constexpr int kHkv = 2, kPage = kPagedKVPageSize, layers = 3, batch = 2, width = 16;
    constexpr int logical_pages = 4, physical_pages = batch * logical_pages;
    Random random(seed);
    std::vector<int> tables(physical_pages);
    std::iota(tables.begin(), tables.end(), 0);
    for (int i = physical_pages - 1; i > 0; --i) std::swap(tables[i], tables[random.below(i + 1)]);
    const std::vector<int> bases = {kPage - 5, 2 * kPage - 9}; // a block that crosses a page boundary
    const std::vector<int> table_rows = {1, 0};
    std::vector<int> path;
    for (int b = 0; b < batch; ++b) {
        const auto p = increasing_path(random, width);
        path.insert(path.end(), p.begin(), p.end());
    }
    auto d_tables = to_device(tables);
    auto d_path = to_device(path);
    auto d_bases = to_device(bases);
    auto d_table_rows = to_device(table_rows);
    std::vector<K8i4Planes> planes;
    std::vector<PagedKVBatchLayerView> views(layers);
    for (int l = 0; l < layers; ++l) {
        planes.emplace_back(random, physical_pages, false);
        planes[l].bind(views[l], physical_pages);
        views[l].block_tables = Tensor(d_tables.p, DType::I32, {logical_pages, batch});
        views[l].head_dim     = 128;
        views[l].num_kv_heads = kHkv;
    }
    const auto expected = [&](auto plane) { // the same moves on the host, a row at a time
        const std::size_t row = plane.size() / K8i4Planes::rows(physical_pages);
        for (int b = 0; b < batch; ++b)
            for (int i = 1; i < width; ++i)
                for (int h = 0; h < kHkv; ++h) {
                    const auto at = [&](int position) {
                        const int page = tables[table_rows[b] * logical_pages + position / kPage];
                        return ((static_cast<std::size_t>(page) * kHkv + h) * kPage + position % kPage) * row;
                    };
                    const auto from = at(bases[b] + path[b * width + i]), to = at(bases[b] + i);
                    for (std::size_t e = 0; e < row; ++e) plane[to + e] = plane[from + e];
                }
        return plane;
    };
    ops::kv_cache_compact_tree(views, Tensor(d_path.p, DType::I32, {width, batch}),
                               Tensor(d_bases.p, DType::I32, {batch}),
                               Tensor(d_table_rows.p, DType::I32, {batch}), nullptr);
    cuda_synchronize();
    int failures = 0;
    for (auto& p : planes) {
        const auto k = expected(p.k), v = expected(p.v);
        const auto ks = expected(p.ks), vs = expected(p.vs);
        p.read_back();
        failures += verify_exact("k8i4 compact key codes", p.k, k);
        failures += verify_exact("k8i4 compact value codes", p.v, v);
        failures += verify_exact("k8i4 compact key scales", p.ks, ks);
        failures += verify_exact("k8i4 compact value scales", p.vs, vs);
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << '\n';
    return failures;
}

// ---- tree-masked causal attention ------------------------------------------------------------

// The k8i4 oracle attends the rows the cache holds after the call, so it checks the masks and the
// readers; the append's own quantization is ninfer_softmax_attention_glimmer_test's.
int run_attention_case(std::uint32_t window, std::vector<int> contexts, std::uint64_t seed,
                       bool k8i4 = false, int width = 16) {
    constexpr int kD = 128, kHq = 32, kHkv = 2, kGroup = kHq / kHkv, kPage = kPagedKVPageSize;
    const auto storage = k8i4 ? KvCacheStorage::Int8KeyInt4Value : KvCacheStorage::BFloat16;
    const int batch = static_cast<int>(contexts.size());
    std::string label = std::string("causal_softmax_attention tree [128,32,2] ") + (k8i4 ? "k8i4" : "bf16") +
                        " W=" + std::to_string(width) + " window=" +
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
        std::vector<unsigned long long> m(width);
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
    std::optional<K8i4Planes> planes;
    if (k8i4) {
        planes.emplace(random, physical, true);
        planes->bind(cache, physical);
    }
    const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(max_position)};
    int device = 0, sms = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    const ops::AttentionHeadGeometry geometry{kD, kHq, kHkv};
    DeviceBuffer workspace_storage(std::max<std::size_t>(
        ops::causal_softmax_attention_workspace_capacity_bytes(
            geometry, storage, ops::CausalAttentionWindow{window}, envelope, batch,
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
    if (planes) {
        planes->read_back();
        planes->decode(cache_k, cache_v);
    }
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
                        const std::size_t slot = pool(b, first + i, kv, d);
                        s += qv(d) * (k8i4 ? cache_k[slot] : k[at]);
                        vr[d] = k8i4 ? cache_v[slot] : v[at];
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
    // The gates of ninfer_softmax_attention_glimmer_test: k8i4 also rounds each dequantized element.
    int failures = relative < (k8i4 ? 1.2e-2 : 4.0e-3) ? 0 : fail(label, "relative L2 " + std::to_string(relative));
    // The appended rows sit at the columns' slots, unchanged by the tree.
    const auto stored_k = from_device<std::uint16_t>(d_ck, plane);
    for (int b = 0; b < batch && !k8i4; ++b)
        for (int j = 0; j < width; ++j)
            for (int h = 0; h < kHkv; ++h)
                for (int d = 0; d < kD; d += 37)
                    if (stored_k[pool(b, contexts[b] + j, h, d)] !=
                        f32_to_bf16(k[((static_cast<std::size_t>(b) * width + j) * kHkv + h) * kD + d]))
                        failures += fail(label, "appended key differs");
    std::cout << (failures ? "FAIL " : "PASS ") << label << " relative L2 " << relative << '\n';
    return failures;
}

// ---- the 27B's rk4v4 cache and recurrent records -----------------------------------------------

// The four planes of an rk4v4 [256, 4 KV heads] cache.
struct Rk4v4Planes {
    static constexpr int kD = 256, kHkv = 4, kPage = kPagedKVPageSize;
    std::vector<std::uint8_t> k, v;
    std::vector<std::uint16_t> ks, vs;
    DeviceBuffer d_k, d_v, d_ks, d_vs;

    Rk4v4Planes(Random& random, int pages)
        : k(rows(pages) * 128), v(rows(pages) * 128), ks(rows(pages) * 4), vs(rows(pages) * 8) {
        const auto scale = [&](int exponent) {
            return static_cast<std::uint16_t>((exponent << 10) | (random.next() & 0x3ff));
        };
        for (auto& x : k) x = static_cast<std::uint8_t>(random.next());
        for (auto& x : v) {
            x = static_cast<std::uint8_t>(((random.below(15) - 7) & 15) | (((random.below(15) - 7) & 15) << 4));
        }
        for (auto& x : ks) x = scale(8);  // 2^-7 * [1, 2): the append's range for unit rows
        for (auto& x : vs) x = scale(12); // 2^-3 * [1, 2)
        upload();
    }

    static std::size_t rows(int pages) { return static_cast<std::size_t>(pages) * kHkv * kPage; }

    void upload() {
        d_k  = to_device(k);
        d_v  = to_device(v);
        d_ks = to_device(ks);
        d_vs = to_device(vs);
    }

    void bind(PagedKVBatchLayerView& view, const Tensor& tables, int pages) const {
        view.k_pages       = Tensor(d_k.p, DType::U8, {128, kPage, kHkv, pages});
        view.v_pages       = Tensor(d_v.p, DType::U8, {128, kPage, kHkv, pages});
        view.k_scale_pages = Tensor(d_ks.p, DType::FP16, {4, kPage, kHkv, pages});
        view.v_scale_pages = Tensor(d_vs.p, DType::FP16, {8, kPage, kHkv, pages});
        view.block_tables  = tables;
        view.head_dim      = kD;
        view.num_kv_heads  = kHkv;
        view.storage       = KvCacheStorage::RotatedLloyd4KeyInt4Value;
    }

    void read_back() {
        k  = from_device<std::uint8_t>(d_k, k.size());
        v  = from_device<std::uint8_t>(d_v, v.size());
        ks = from_device<std::uint16_t>(d_ks, ks.size());
        vs = from_device<std::uint16_t>(d_vs, vs.size());
    }
};

// A tree round over an rk4v4 cache against the chains it stands for. For every column of one row the
// chain of its ancestors runs as an ordinary call over a copy of the cache: the outputs must agree
// (the keys are summed in another order, so closely, not bit for bit), and once kv_cache_compact_tree
// has moved the branch, so must the cache's rows, exactly. The queries point at the block's keys, so
// a wrong mask moves an output far past the tolerance at any context.
int run_rk4v4_tree_case(std::vector<int> contexts, int width, std::uint64_t seed) {
    constexpr int kD = 256, kHq = 24, kHkv = 4, kPage = kPagedKVPageSize;
    const int batch   = static_cast<int>(contexts.size());
    std::string label = "causal_softmax_attention tree [256,24,4] rk4v4 W=" + std::to_string(width) + " contexts=";
    for (int b = 0; b < batch; ++b) label += (b ? "," : "") + std::to_string(contexts[b]);
    Random random(seed);
    const int longest       = *std::max_element(contexts.begin(), contexts.end()) + width;
    const int logical_pages = (longest + kPage - 1) / kPage + 1, physical = logical_pages * batch;
    std::vector<int> tables(physical);
    std::iota(tables.begin(), tables.end(), 0);
    for (int i = physical - 1; i > 0; --i) std::swap(tables[i], tables[random.below(i + 1)]);
    const auto d_tables = to_device(tables);
    const Tensor t_tables(d_tables.p, DType::I32, {logical_pages, batch});
    const Rk4v4Planes before(random, physical);

    const std::size_t qs = static_cast<std::size_t>(kD) * kHq, kvs = static_cast<std::size_t>(kD) * kHkv;
    auto q       = bf16_values(random, qs * width * batch, -0.3f, 0.3f);
    const auto k = bf16_values(random, kvs * width * batch, -1.5f, 1.5f);
    const auto v = bf16_values(random, kvs * width * batch, -1.0f, 1.0f);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < width; ++j)
            for (int h = 0; h < kHq; ++h)
                for (int d = 0; d < kD; ++d)
                    for (int i = 0; i < width; ++i)
                        q[(static_cast<std::size_t>(b * width + j) * kHq + h) * kD + d] +=
                            0.6f * k[(static_cast<std::size_t>(b * width + i) * kHkv + h / 6) * kD + d];
    round_to_bf16(q);
    std::vector<unsigned long long> masks(width * batch), sequential(width * batch);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < width; ++j) {
            masks[b * width + j] = j == 0 ? 1ull : masks[b * width + random.below(j)] | (1ull << j);
            sequential[b * width + j] = (2ull << j) - 1ull;
        }

    int device = 0, sms = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    const ops::AttentionHeadGeometry geometry{kD, kHq, kHkv};
    const auto attend = [&](Rk4v4Planes& planes, const std::vector<float>& q_in, const std::vector<float>& k_in,
                            const std::vector<float>& v_in, const std::vector<int>& rows,
                            const std::vector<int>& valid, const std::vector<unsigned long long>* mask) {
        const int n = static_cast<int>(rows.size());
        std::vector<int> positions(width * n);
        for (int b = 0; b < n; ++b)
            for (int j = 0; j < width; ++j) positions[b * width + j] = contexts[rows[b]] + j;
        auto d_q = to_device_bf16(q_in), d_k = to_device_bf16(k_in), d_v = to_device_bf16(v_in);
        auto d_positions = to_device(positions), d_rows = to_device(rows), d_valid = to_device(valid);
        DeviceBuffer d_masks, d_out(qs * width * n * 2);
        if (mask) d_masks = to_device(*mask);
        const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(longest), mask != nullptr};
        DeviceBuffer storage(std::max<std::size_t>(
            256, ops::causal_softmax_attention_workspace_capacity_bytes(
                     geometry, KvCacheStorage::RotatedLloyd4KeyInt4Value, envelope, n, width, width, {nullptr, sms})));
        WorkspaceArena workspace(DeviceSpan{storage.p, storage.bytes});
        PagedKVBatchLayerView cache{};
        planes.bind(cache, t_tables, physical);
        Tensor out(d_out.p, DType::BF16, {kD, kHq, width, n});
        ops::causal_softmax_attention(
            Tensor(d_q.p, DType::BF16, {kD, kHq, width, n}), Tensor(d_k.p, DType::BF16, {kD, kHkv, width, n}),
            Tensor(d_v.p, DType::BF16, {kD, kHkv, width, n}), Tensor(d_positions.p, DType::I32, {width, n}),
            Tensor(d_valid.p, DType::I32, {n}), Tensor(d_rows.p, DType::I32, {n}), geometry, 1.0f / 16.0f,
            ops::CausalAttentionWindow{},
            ops::CausalAttentionTree{mask ? Tensor(d_masks.p, DType::I64, {width, n}) : Tensor{}}, cache, envelope,
            workspace, out, {nullptr, sms});
        cuda_synchronize();
        return from_device_bf16(d_out, qs * width * n);
    };
    const auto copy_planes = [&] {
        Rk4v4Planes copy = [&] { Random unused(1); return Rk4v4Planes(unused, 1); }();
        copy.k = before.k;
        copy.v = before.v;
        copy.ks = before.ks;
        copy.vs = before.vs;
        copy.upload();
        return copy;
    };
    std::vector<int> all_rows(batch), all_valid(batch, width);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    int failures = 0;

    // A sequential tree is the chain: the same bits wherever the chain takes the same route.
    if (longest > 160) {
        auto a = copy_planes(), b = copy_planes();
        if (attend(a, q, k, v, all_rows, all_valid, &sequential) != attend(b, q, k, v, all_rows, all_valid, nullptr))
            failures += fail(label, "sequential masks differ from the chain");
    }

    double worst = 0;
    for (int row = 0; row < batch; ++row)
        for (int column = 0; column < width; ++column) {
            auto tree_planes = copy_planes();
            const auto tree  = attend(tree_planes, q, k, v, all_rows, all_valid, &masks);
            std::vector<int> path;
            for (int i = 0; i < width; ++i)
                if ((masks[row * width + column] >> i) & 1ull) path.push_back(i);
            const int depth = static_cast<int>(path.size());
            std::vector<float> cq(qs * width), ck(kvs * width), cv(kvs * width);
            for (int i = 0; i < depth; ++i) {
                const std::size_t from = static_cast<std::size_t>(row) * width + path[i];
                std::copy_n(&q[from * qs], qs, &cq[i * qs]);
                std::copy_n(&k[from * kvs], kvs, &ck[i * kvs]);
                std::copy_n(&v[from * kvs], kvs, &cv[i * kvs]);
            }
            auto chain_planes = copy_planes();
            const auto chain  = attend(chain_planes, cq, ck, cv, {row}, {depth}, nullptr);
            double error = 0, norm = 0;
            for (std::size_t e = 0; e < qs; ++e) {
                const double want = chain[(depth - 1) * qs + e];
                const double got  = tree[(static_cast<std::size_t>(row) * width + column) * qs + e];
                error += (got - want) * (got - want);
                norm += want * want;
            }
            worst = std::max(worst, std::sqrt(error / std::max(norm, 1e-30)));

            // The branch moved to the chain's places.
            for (int i = depth; i < width; ++i) path.push_back(i);
            auto d_path = to_device(path), d_base = to_device(std::vector<int>{contexts[row]}),
                 d_row = to_device(std::vector<int>{row});
            PagedKVBatchLayerView view{};
            tree_planes.bind(view, t_tables, physical);
            ops::kv_cache_compact_tree(std::span(&view, 1), Tensor(d_path.p, DType::I32, {width, 1}),
                                       Tensor(d_base.p, DType::I32, {1}), Tensor(d_row.p, DType::I32, {1}), nullptr);
            cuda_synchronize();
            tree_planes.read_back();
            chain_planes.read_back();
            const auto same = [&](const auto& a, const auto& b) {
                const std::size_t unit = a.size() / Rk4v4Planes::rows(physical);
                for (int i = 0; i < depth; ++i)
                    for (int h = 0; h < kHkv; ++h) {
                        const int position = contexts[row] + i;
                        const int page     = tables[row * logical_pages + position / kPage];
                        const std::size_t at =
                            ((static_cast<std::size_t>(page) * kHkv + h) * kPage + position % kPage) * unit;
                        if (!std::equal(&a[at], &a[at] + unit, &b[at])) return false;
                    }
                return true;
            };
            if (!same(tree_planes.k, chain_planes.k) || !same(tree_planes.v, chain_planes.v) ||
                !same(tree_planes.ks, chain_planes.ks) || !same(tree_planes.vs, chain_planes.vs))
                failures += fail(label, "compacted cache rows of column " + std::to_string(column) + " differ");
        }
    if (!(worst < 4.0e-3)) failures += fail(label, "relative L2 " + std::to_string(worst));
    std::cout << (failures ? "FAIL " : "PASS ") << label << " worst relative L2 " << worst << '\n';
    return failures;
}

int run_replay_compact_case(std::uint64_t seed) {
    const std::string label = "gdn_replay_compact_tree seed=" + std::to_string(seed);
    constexpr int layers = 3, capacity = 4, batch = 2, width = 8;
    Random random(seed);
    LayoutBuilder builder;
    const auto layout = plan_gdn_replay_records(builder, {.layers          = layers,
                                                          .record_capacity = capacity,
                                                          .width           = width,
                                                          .conv_channels   = 10240,
                                                          .qk_heads        = 16,
                                                          .value_heads     = 48,
                                                          .key_dim         = 128,
                                                          .value_dim       = 128});
    DeviceBuffer backing(builder.finish());
    const GdnReplayRecords records(DeviceSpan{backing.p, backing.bytes}, layout);
    std::vector<int> path;
    for (int b = 0; b < batch; ++b) {
        const auto p = increasing_path(random, width);
        path.insert(path.end(), p.begin(), p.end());
    }
    const Tensor* const planes[] = {&records.conv, &records.key, &records.value, &records.gate};
    std::vector<std::vector<std::uint16_t>> want;
    for (const Tensor* plane : planes) {
        std::vector<std::uint16_t> bits(plane->bytes() / 2);
        for (auto& x : bits) x = static_cast<std::uint16_t>(random.next());
        cuda_check(cudaMemcpy(plane->data, bits.data(), plane->bytes(), cudaMemcpyHostToDevice), "upload");
        const std::size_t column = bits.size() / (layers * capacity * width);
        for (int l = 0; l < layers; ++l)
            for (int b = 0; b < batch; ++b)
                for (int i = 1; i < width; ++i) {
                    const std::size_t row = static_cast<std::size_t>(l * capacity + b) * width;
                    const int from        = path[b * width + i];
                    if (from != i) std::copy_n(&bits[(row + from) * column], column, &bits[(row + i) * column]);
                }
        want.push_back(std::move(bits));
    }
    const auto d_path = to_device(path);
    ops::gdn_replay_compact_tree(records, Tensor(d_path.p, DType::I32, {width, batch}), nullptr);
    cuda_synchronize();
    int failures = 0;
    for (std::size_t p = 0; p < want.size(); ++p) {
        std::vector<std::uint16_t> got(want[p].size());
        cuda_check(cudaMemcpy(got.data(), planes[p]->data, planes[p]->bytes(), cudaMemcpyDeviceToHost), "download");
        failures += verify_exact((label + " plane " + std::to_string(p)).c_str(), got, want[p]);
    }
    std::cout << (failures ? "FAIL " : "PASS ") << label << '\n';
    return failures;
}

int run_all() {
    int failures = 0;
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        failures += run_tree_case({"greedy", 15, {15}, {0.0f}, seed});
        failures += run_tree_case({"mixed rows", 7, {7, 7, 3, 0}, {0.0f, 1.0f, 0.7f, 0.0f}, seed + 10, {0.0f, 0.0f, 0.0f, 0.0f}});
        failures += run_tree_case({"relaxed row", 15, {15, 15}, {1.0f, 1.0f}, seed + 20, {0.0f, 0.3f}});
    }
    failures += run_tree_case({"short extents", 15, {15, 4, 1, 9, 15, 2, 15, 15},
                               {0, 0, 0, 0, 0.7f, 0, 0, 0}, 99});
    failures += run_output_law_case();
    for (std::uint64_t seed = 1; seed <= 6; ++seed) failures += run_linearize_case(seed);
    failures += run_compact_case(1, 6656, false);
    failures += run_compact_case(2, 33280, true);
    failures += run_compact_case(3, 201, true);
    failures += run_kv_compact_case(1);
    failures += run_kv_compact_case(2);
    failures += run_kv_compact_k8i4_case(1);
    failures += run_kv_compact_k8i4_case(2);
    failures += run_attention_case(0, {300}, 1);
    failures += run_attention_case(64, {300}, 2);
    failures += run_attention_case(64, {30, 200}, 3);
    failures += run_attention_case(2048, {2100, 5}, 4);
    failures += run_attention_case(0, {300}, 5, true);
    failures += run_attention_case(64, {300}, 6, true);
    failures += run_attention_case(64, {30, 200}, 7, true);
    failures += run_attention_case(2048, {2100, 5}, 8, true);
    // Up to 8 columns the V100 has a k8i4 kernel of its own, without tree masks.
    failures += run_attention_case(0, {20}, 9, true, 8);
    failures += run_replay_compact_case(1);
    failures += run_replay_compact_case(2);
    // Every kernel shape of the rk4v4 tree route: widths 4 to 8, and at the widest each key band.
    if (ops::causal_softmax_attention_tree_supported({256, 24, 4}, KvCacheStorage::RotatedLloyd4KeyInt4Value, 8)) {
        failures += run_rk4v4_tree_case({20}, 8, 21);
        failures += run_rk4v4_tree_case({140}, 8, 22);
        failures += run_rk4v4_tree_case({700}, 8, 23);
        failures += run_rk4v4_tree_case({3001}, 8, 24);
        failures += run_rk4v4_tree_case({9000}, 8, 25);
        failures += run_rk4v4_tree_case({60, 1500}, 8, 26);
        failures += run_rk4v4_tree_case({200}, 4, 27);
        failures += run_rk4v4_tree_case({1100, 90}, 4, 28);
        failures += run_rk4v4_tree_case({200}, 5, 29);
        failures += run_rk4v4_tree_case({1100, 90}, 5, 30);
        failures += run_rk4v4_tree_case({200}, 6, 31);
        failures += run_rk4v4_tree_case({200}, 7, 32);
    }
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
