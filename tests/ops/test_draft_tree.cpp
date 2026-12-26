// Tree verification for DFlash2 (ninfer/ops/draft_tree.h and CausalAttentionTree):
//   - candidate_selector_tree against an FP64 best-first reference (tree rows, chain rows, short
//     extents), allowing only near-tie disagreements;
//   - draft_tree_linearize against a host walk, including the forced mismatch at the accepted end;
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

// ---- candidate_selector_tree ---------------------------------------------------------------

struct TreeCase {
    std::string name;
    int k;
    std::vector<int> extents;      // per row
    std::vector<float> temperature; // per row
    std::uint64_t seed;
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
    for (int b = 0; b < batch; ++b) configs[b].temperature = c.temperature[b];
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
    if (got_q != walked_q) failures += fail(label, "proposal_q is not the walked path's");
    for (int b = 0; b < batch; ++b) {
        const int extent = std::clamp(c.extents[b], 0, k);
        const bool tree  = !(c.temperature[b] > 0.0f);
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
            if (chosen.position + 1 < extent) add_children(n, chosen.position + 1, chosen.rank, chosen.value);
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

int run_kv_compact_quantized_case(std::uint64_t seed, KvCacheStorage storage) {
    const bool k8i4 = storage == KvCacheStorage::Int8KeyInt4Value;
    const std::string label = std::string("kv_cache_compact_tree ") + (k8i4 ? "k8i4" : "rk4v4") +
                              " seed=" + std::to_string(seed);
    constexpr int kHkv = 2, kPage = kPagedKVPageSize, layers = 3, batch = 2, width = 16;
    constexpr int kKeyLead = 128, kValueLead = 64, kKeyScaleLead = 2, kValueScaleLead = 4;
    const int kKeyBytes = k8i4 ? 128 : 64;
    constexpr int logical_pages = 4, physical_pages = batch * logical_pages;
    Random random(seed);
    std::vector<int> tables(batch * logical_pages);
    std::iota(tables.begin(), tables.end(), 0);
    for (int i = physical_pages - 1; i > 0; --i) std::swap(tables[i], tables[random.below(i + 1)]);
    std::vector<int> bases = {kPage - 5, 2 * kPage - 9};
    std::vector<int> table_rows = {1, 0};
    std::vector<int> path;
    for (int b = 0; b < batch; ++b) {
        const auto p = increasing_path(random, width);
        path.insert(path.end(), p.begin(), p.end());
    }
    const auto words = [&](int lead) {
        return static_cast<std::size_t>(physical_pages) * kHkv * kPage * lead;
    };
    const std::size_t k_words = words(kKeyBytes) / 2, v_words = words(kValueLead) / 2;
    const std::size_t ks_words = words(kKeyScaleLead), vs_words = words(kValueScaleLead);
    std::vector<std::vector<std::uint16_t>> kc(layers), vc(layers), ks(layers), vs(layers);
    std::vector<std::vector<std::uint16_t>> want_kc(layers), want_vc(layers), want_ks(layers), want_vs(layers);
    std::vector<DeviceBuffer> d_kc, d_vc, d_ks, d_vs;
    for (int l = 0; l < layers; ++l) {
        kc[l].resize(k_words);
        vc[l].resize(v_words);
        ks[l].resize(ks_words);
        vs[l].resize(vs_words);
        for (auto& x : kc[l]) x = static_cast<std::uint16_t>(random.next());
        for (auto& x : vc[l]) x = static_cast<std::uint16_t>(random.next());
        for (auto& x : ks[l]) x = static_cast<std::uint16_t>(random.next());
        for (auto& x : vs[l]) x = static_cast<std::uint16_t>(random.next());
        want_kc[l] = kc[l];
        want_vc[l] = vc[l];
        want_ks[l] = ks[l];
        want_vs[l] = vs[l];
        d_kc.push_back(to_device(kc[l]));
        d_vc.push_back(to_device(vc[l]));
        d_ks.push_back(to_device(ks[l]));
        d_vs.push_back(to_device(vs[l]));
    }
    const auto index_element = [&](int row, int position, int head, int lead, int elem) {
        const int page = tables[table_rows[row] * logical_pages + position / kPage];
        return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + position % kPage) * lead +
               elem;
    };
    for (int l = 0; l < layers; ++l)
        for (int b = 0; b < batch; ++b)
            for (int i = 1; i < width; ++i) {
                const int from = path[b * width + i];
                if (from == i) continue;
                for (int h = 0; h < kHkv; ++h) {
                    for (int w = 0; w < kKeyBytes / 2; ++w) {
                        const auto s = index_element(b, bases[b] + from, h, kKeyBytes, w * 2) / 2;
                        const auto t = index_element(b, bases[b] + i, h, kKeyBytes, w * 2) / 2;
                        want_kc[l][t] = want_kc[l][s];
                    }
                    for (int w = 0; w < kValueLead / 2; ++w) {
                        const auto s = index_element(b, bases[b] + from, h, kValueLead, w * 2) / 2;
                        const auto t = index_element(b, bases[b] + i, h, kValueLead, w * 2) / 2;
                        want_vc[l][t] = want_vc[l][s];
                    }
                    for (int e = 0; e < kKeyScaleLead; ++e) {
                        const auto s = index_element(b, bases[b] + from, h, kKeyScaleLead, e);
                        const auto t = index_element(b, bases[b] + i, h, kKeyScaleLead, e);
                        want_ks[l][t] = want_ks[l][s];
                    }
                    for (int e = 0; e < kValueScaleLead; ++e) {
                        const auto s = index_element(b, bases[b] + from, h, kValueScaleLead, e);
                        const auto t = index_element(b, bases[b] + i, h, kValueScaleLead, e);
                        want_vs[l][t] = want_vs[l][s];
                    }
                }
            }
    auto d_tables = to_device(tables);
    auto d_path = to_device(path);
    auto d_bases = to_device(bases);
    auto d_table_rows = to_device(table_rows);
    std::vector<PagedKVBatchLayerView> views(layers);
    for (int l = 0; l < layers; ++l) {
        views[l].k_pages = Tensor(d_kc[l].p, k8i4 ? DType::I8 : DType::U8,
                                  {kKeyBytes, kPage, kHkv, physical_pages});
        views[l].v_pages = Tensor(d_vc[l].p, DType::U8, {kValueLead, kPage, kHkv, physical_pages});
        views[l].k_scale_pages = Tensor(d_ks[l].p, DType::FP16,
                                        {kKeyScaleLead, kPage, kHkv, physical_pages});
        views[l].v_scale_pages = Tensor(d_vs[l].p, DType::FP16,
                                        {kValueScaleLead, kPage, kHkv, physical_pages});
        views[l].block_tables = Tensor(d_tables.p, DType::I32, {logical_pages, batch});
        views[l].head_dim     = kKeyLead;
        views[l].num_kv_heads = kHkv;
        views[l].storage      = storage;
    }
    ops::kv_cache_compact_tree(views, Tensor(d_path.p, DType::I32, {width, batch}),
                               Tensor(d_bases.p, DType::I32, {batch}),
                               Tensor(d_table_rows.p, DType::I32, {batch}), nullptr);
    cuda_synchronize();
    int failures = 0;
    for (int l = 0; l < layers; ++l) {
        failures += verify_exact("kv compact quantized keys",
                                 from_device<std::uint16_t>(d_kc[l], k_words), want_kc[l]);
        failures += verify_exact("kv compact quantized values",
                                 from_device<std::uint16_t>(d_vc[l], v_words), want_vc[l]);
        failures += verify_exact("kv compact quantized key scales",
                                 from_device<std::uint16_t>(d_ks[l], ks_words), want_ks[l]);
        failures += verify_exact("kv compact quantized value scales",
                                 from_device<std::uint16_t>(d_vs[l], vs_words), want_vs[l]);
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

int run_quantized_tree_chain_case(KvCacheStorage storage) {
    constexpr int kD = 128, kHq = 32, kHkv = 2, kPage = kPagedKVPageSize, width = 16;
    const bool k8i4 = storage == KvCacheStorage::Int8KeyInt4Value;
    const std::string label = std::string("causal_softmax_attention quantized tree chain ") +
                              (k8i4 ? "k8i4" : "rk4v4");
    Random random(k8i4 ? 0x71u : 0x72u);
    const float scale = 3.87f / std::sqrt(128.0f);
    const auto q = bf16_values(random, static_cast<std::size_t>(kD) * kHq * width, -1.5f, 1.5f);
    const auto k = bf16_values(random, static_cast<std::size_t>(kD) * kHkv * width, -1.5f, 1.5f);
    const auto v = bf16_values(random, static_cast<std::size_t>(kD) * kHkv * width, -1.0f, 1.0f);
    auto d_q = to_device_bf16(q);
    auto d_k = to_device_bf16(k);
    auto d_v = to_device_bf16(v);
    std::vector<int> positions(width), rows = {0}, tables = {0};
    std::iota(positions.begin(), positions.end(), 0);
    std::vector<long long> chain_masks(width, 0);
    for (int j = 0; j < width; ++j) chain_masks[j] = static_cast<long long>((1ull << (j + 1)) - 1ull);
    auto d_positions = to_device(positions);
    auto d_rows = to_device(rows);
    auto d_tables = to_device(tables);
    auto d_masks = to_device(chain_masks);
    const ops::CausalAttentionExecutionEnvelope envelope{1, width};
    const ops::AttentionHeadGeometry geometry{kD, kHq, kHkv};
    int device = 0, sms = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    const std::size_t workspace_bytes = std::max<std::size_t>(
        ops::causal_softmax_attention_workspace_capacity_bytes(
            geometry, storage, ops::CausalAttentionWindow{0}, envelope, 1, width, width,
            {nullptr, sms}),
        256);
    const int key_bytes = k8i4 ? 128 : 64, value_bytes = 64;
    const std::size_t k_code_bytes = static_cast<std::size_t>(key_bytes) * kPage * kHkv;
    const std::size_t v_code_bytes = static_cast<std::size_t>(value_bytes) * kPage * kHkv;
    const std::size_t k_scale_bytes = 2ull * kPage * kHkv * 2;
    const std::size_t v_scale_bytes = 4ull * kPage * kHkv * 2;
    std::vector<double> outputs[2];
    for (int run = 0; run < 2; ++run) {
        DeviceBuffer d_kc(k_code_bytes), d_vc(v_code_bytes), d_ks(k_scale_bytes), d_vs(v_scale_bytes);
        DeviceBuffer ws(workspace_bytes);
        WorkspaceArena workspace(DeviceSpan{ws.p, ws.bytes});
        DeviceBuffer d_out(static_cast<std::size_t>(kD) * kHq * width * 2);
        PagedKVBatchLayerView cache{};
        cache.k_pages = Tensor(d_kc.p, k8i4 ? DType::I8 : DType::U8,
                               {key_bytes, kPage, kHkv, 1});
        cache.v_pages = Tensor(d_vc.p, DType::U8, {value_bytes, kPage, kHkv, 1});
        cache.k_scale_pages = Tensor(d_ks.p, DType::FP16, {2, kPage, kHkv, 1});
        cache.v_scale_pages = Tensor(d_vs.p, DType::FP16, {4, kPage, kHkv, 1});
        cache.block_tables = Tensor(d_tables.p, DType::I32, {1, 1});
        cache.head_dim     = kD;
        cache.num_kv_heads = kHkv;
        cache.storage      = storage;
        const bool tree    = run == 0;
        Tensor out(d_out.p, DType::BF16, {kD, kHq, width, 1});
        ops::causal_softmax_attention(
            Tensor(d_q.p, DType::BF16, {kD, kHq, width, 1}),
            Tensor(d_k.p, DType::BF16, {kD, kHkv, width, 1}),
            Tensor(d_v.p, DType::BF16, {kD, kHkv, width, 1}),
            Tensor(d_positions.p, DType::I32, {width, 1}), Tensor{},
            Tensor(d_rows.p, DType::I32, {1}), geometry, scale, ops::CausalAttentionWindow{0},
            ops::CausalAttentionTree{tree ? Tensor(d_masks.p, DType::I64, {width, 1}) : Tensor{}},
            cache, envelope, workspace, out, {nullptr, sms});
        cuda_synchronize();
        outputs[run] = from_device_bf16(d_out, static_cast<std::size_t>(kD) * kHq * width);
    }
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < outputs[0].size(); ++i) {
        const double diff = outputs[0][i] - outputs[1][i];
        error += diff * diff;
        norm += outputs[1][i] * outputs[1][i];
    }
    const double relative = std::sqrt(error / std::max(norm, 1e-30));
    const int failures = relative < 1.0e-3 ? 0 : fail(label, "relative L2 " + std::to_string(relative));
    std::cout << (failures ? "FAIL " : "PASS ") << label << " relative L2 " << relative << '\n';
    return failures;
}

int run_all() {
    int failures = 0;
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        failures += run_tree_case({"greedy", 15, {15}, {0.0f}, seed});
        failures += run_tree_case({"mixed rows", 7, {7, 7, 3, 0}, {0.0f, 1.0f, 0.0f, 0.0f}, seed + 10});
    }
    failures += run_tree_case({"short extents", 15, {15, 4, 1, 9, 15, 2, 15, 15},
                               {0, 0, 0, 0, 0.7f, 0, 0, 0}, 99});
    for (std::uint64_t seed = 1; seed <= 6; ++seed) failures += run_linearize_case(seed);
    failures += run_compact_case(1, 6656, false);
    failures += run_compact_case(2, 33280, true);
    failures += run_compact_case(3, 201, true);
    failures += run_kv_compact_case(1);
    failures += run_kv_compact_case(2);
    failures += run_kv_compact_quantized_case(1, KvCacheStorage::Int8KeyInt4Value);
    failures += run_kv_compact_quantized_case(2, KvCacheStorage::RotatedLloyd4KeyInt4Value);
    failures += run_attention_case(0, {300}, 1);
    failures += run_attention_case(64, {300}, 2);
    failures += run_attention_case(64, {30, 200}, 3);
    failures += run_attention_case(2048, {2100, 5}, 4);
    failures += run_quantized_tree_chain_case(KvCacheStorage::Int8KeyInt4Value);
    failures += run_quantized_tree_chain_case(KvCacheStorage::RotatedLloyd4KeyInt4Value);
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
