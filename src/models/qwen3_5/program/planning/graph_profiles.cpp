#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/execution_context.h"
#include "ninfer/ops/softmax_attention.h"
#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::detail {
namespace {
// Resource tiers bound inactive attention work. They are not kernel/topology boundaries.
constexpr std::array<std::uint32_t, 7> kCausalVisibleTiers{128,  512,   2048, 4096,
                                                           8192, 16384, 32768};

std::vector<GraphExecutionProfile>
graph_profiles_through(std::uint32_t max_frontier,
                       const std::vector<std::uint32_t>& preferred_ends) {
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t preferred_end : preferred_ends) {
        if (begin > max_frontier) { break; }
        const std::uint32_t end = std::min(preferred_end, max_frontier);
        out.push_back({begin, end});
        if (end == max_frontier) { return out; }
        begin = end + 1;
    }
    if (begin <= max_frontier) { out.push_back({begin, max_frontier}); }
    return out;
}

std::vector<GraphExecutionProfile> causal_resource_profiles(std::uint32_t capacity,
                                                            std::uint32_t visible_offset) {
    std::vector<std::uint32_t> ends;
    for (const auto visible : kCausalVisibleTiers)
        if (visible >= visible_offset) ends.push_back(visible - visible_offset);
    return graph_profiles_through(capacity - 1, ends);
}

// Resource and split-policy frontier ends of a DFlash round; route changes are added from the
// verify launch shape itself (dflash_graph_profiles).
std::vector<std::uint32_t> dflash_base_ends(std::uint32_t draft_window) {
    const std::uint32_t block = draft_window + 1;
    std::vector<std::uint32_t> ends{
        96U, 127U, 511U, 1023U, 2047U, 4095U, 8191U, 16383U, 32767U, 65536U, 131072U, 196608U,
    };
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
        if (visible_end >= block) { ends.push_back(visible_end - block); }
    }
    return ends;
}

// The storages the target's full-attention layers hold: `storage`, or each of a per-layer cache's.
std::vector<KvCacheStorage> target_storages(const MtpGraphAttention& attention) {
    return attention.target_storages.empty() ? std::vector<KvCacheStorage>{attention.storage}
                                             : attention.target_storages;
}

// The target verify a DFlash round records at one execution frontier: T=K+1 over E+K+1 keys, one
// shape per storage the target's layers hold.
std::vector<ops::CausalAttentionLaunchShape> dflash_verify_shape(std::uint32_t capacity,
                                                                 std::uint32_t draft_window,
                                                                 std::uint32_t batch_size,
                                                                 std::uint32_t frontier,
                                                                 const MtpGraphAttention& attention) {
    const auto visible = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        capacity, static_cast<std::uint64_t>(frontier) + draft_window + 1ULL));
    std::vector<ops::CausalAttentionLaunchShape> shapes;
    for (const KvCacheStorage storage : target_storages(attention)) {
        shapes.push_back(ops::causal_softmax_attention_launch_shape(
            attention.geometry, storage, {1U, visible}, static_cast<std::int32_t>(batch_size),
            static_cast<std::int32_t>(draft_window) + 1, {nullptr, attention.multiprocessor_count}));
    }
    return shapes;
}

// How every causal attention an MTP round records at one execution frontier executes: the target
// verify and the MTP batch forward (both T=K+1 over E+K+1 keys), then each of the K-1
// autoregressive draft steps (T=1). The round's envelopes carry only a maximum, so this is exactly
// what a profile captured at that frontier records.
std::vector<ops::CausalAttentionLaunchShape> mtp_attention_shapes(
    std::uint32_t capacity, std::uint32_t draft_window, std::uint32_t proposal_window,
    std::uint32_t frontier, const MtpGraphAttention& attention) {
    const auto visible = [capacity](std::uint64_t value) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(capacity, value));
    };
    std::vector<ops::CausalAttentionLaunchShape> shapes;
    shapes.reserve(proposal_window);
    shapes.push_back(ops::causal_softmax_attention_launch_shape(
        attention.geometry, attention.storage,
        {1U, visible(static_cast<std::uint64_t>(frontier) + draft_window + 1ULL)}, 1,
        static_cast<std::int32_t>(draft_window) + 1, {nullptr, attention.multiprocessor_count}));
    for (std::uint32_t step = 0; step + 1 < proposal_window; ++step) {
        shapes.push_back(ops::causal_softmax_attention_launch_shape(
            attention.geometry, attention.storage,
            {1U, visible(static_cast<std::uint64_t>(frontier) + draft_window + step + 2ULL)}, 1,
            1, {nullptr, attention.multiprocessor_count}));
    }
    // A per-layer text cache: the target verify (T=K+1 over E+K+1 keys) of each other storage its
    // layers hold. The first shape above is the MTP layer's, whose cache stores `storage`.
    for (const KvCacheStorage storage : attention.target_storages) {
        if (storage == attention.storage) { continue; }
        shapes.push_back(ops::causal_softmax_attention_launch_shape(
            attention.geometry, storage,
            {1U, visible(static_cast<std::uint64_t>(frontier) + draft_window + 1ULL)}, 1,
            static_cast<std::int32_t>(draft_window) + 1, {nullptr, attention.multiprocessor_count}));
    }
    return shapes;
}

// Every frontier f in (lo, hi] whose shapes differ from f-1's. Each attention route is a
// monotone step function of its visible-key maximum, so an interval whose ends agree holds no
// change and bisection finds them all in O(changes * log capacity).
template <class Shapes>
void collect_shape_changes(std::uint32_t lo, std::uint32_t hi, const Shapes& shapes,
                           std::vector<std::uint32_t>& changes) {
    if (hi <= lo || shapes(lo) == shapes(hi)) { return; }
    if (hi - lo == 1U) {
        changes.push_back(hi);
        return;
    }
    const std::uint32_t mid = lo + (hi - lo) / 2U;
    collect_shape_changes(lo, mid, shapes, changes);
    collect_shape_changes(mid, hi, shapes, changes);
}

// collect_shape_changes for a per-layer cache's target verify: at or below
// ops::kCausalAttentionNonMonotoneShapeKeys a multi-row launch shape need not be monotone in the
// key count, so every frontier there is compared with its predecessor; bisection above.
template <class Shapes>
void collect_mixed_shape_changes(std::uint32_t lo, std::uint32_t hi, const Shapes& shapes,
                                 std::vector<std::uint32_t>& changes) {
    const std::uint32_t dense_end = std::max(lo, std::min(hi, ops::kCausalAttentionNonMonotoneShapeKeys));
    auto previous                 = shapes(lo);
    for (std::uint32_t frontier = lo + 1; frontier <= dense_end; ++frontier) {
        auto current = shapes(frontier);
        if (!(current == previous)) { changes.push_back(frontier); }
        previous = std::move(current);
    }
    collect_shape_changes(dense_end, hi, shapes, changes);
}

} // namespace

std::vector<KvCacheStorage> target_kv_storages(std::span<const KvCacheStorage> kv_layers) {
    std::vector<KvCacheStorage> out;
    for (const KvCacheStorage storage : kv_layers) {
        if (std::find(out.begin(), out.end(), storage) == out.end()) { out.push_back(storage); }
    }
    return out;
}

std::vector<SpeculativeRoundShape> speculative_round_shapes(SpeculativeBackend backend,
                                                            std::uint32_t draft_window,
                                                            std::uint32_t ngram_draft_tokens,
                                                            std::uint32_t adaptive_draft_tokens,
                                                            std::span<const std::uint32_t> mtp_batch_window) {
    if (backend == SpeculativeBackend::None) { return {}; }
    std::vector<SpeculativeRoundShape> shapes{{SpeculativeRoundKind::Neural, draft_window}};
    if (backend == SpeculativeBackend::Mtp) {
        // Widest first: the narrower families share the wide one's driver execution storage.
        std::vector<std::uint32_t> narrow;
        for (const std::uint32_t window : mtp_batch_window) {
            if (window != 0 && window < draft_window &&
                std::find(narrow.begin(), narrow.end(), window) == narrow.end()) {
                narrow.push_back(window);
            }
        }
        std::sort(narrow.begin(), narrow.end(), std::greater<>());
        for (const std::uint32_t window : narrow) {
            shapes.push_back({SpeculativeRoundKind::Neural, window});
        }
    }
    if (adaptive_draft_tokens != 0) {
        // Captured after the wide family, whose driver execution storage it shares.
        shapes.push_back({SpeculativeRoundKind::Neural, adaptive_draft_tokens});
    }
    if (ngram_draft_tokens != 0) {
        shapes.push_back({SpeculativeRoundKind::Copy, ngram_draft_tokens});
    }
    return shapes;
}

std::array<std::uint32_t, kMaximumConcurrency>
mtp_batch_windows(std::span<const std::uint32_t> requested, bool off, bool measured,
                  std::uint32_t draft_window) {
    std::array<std::uint32_t, kMaximumConcurrency> windows{};
    windows.fill(draft_window);
    if (off) { return windows; }
    if (requested.empty()) {
        if (!measured) { return windows; }
        for (std::size_t i = 0; i < windows.size(); ++i) {
            windows[i] = std::min(kMeasuredMtpBatchDrafts[i], draft_window);
        }
        return windows;
    }
    for (std::size_t i = 0; i < windows.size(); ++i) {
        const std::uint32_t entry = requested[std::min(i, requested.size() - 1)];
        if (entry > draft_window) {
            throw std::invalid_argument("--mtp-batch-drafts entries must be at most --draft-tokens");
        }
        windows[i] = entry;
    }
    return windows;
}

std::uint32_t max_verify_drafts(std::span<const SpeculativeRoundShape> shapes) noexcept {
    std::uint32_t widest = 0;
    for (const SpeculativeRoundShape& shape : shapes) {
        widest = std::max(widest, shape.verify_drafts);
    }
    return widest;
}

std::uint32_t copy_round_batch_limit(std::uint32_t draft_window) noexcept {
    return draft_window == kMeasuredCopyPartnerDraftWindow ? kMaximumCopyRoundBatch : 1U;
}

std::uint32_t round_family_batch_limit(const SpeculativeRoundShape& shape,
                                       std::uint32_t max_concurrency,
                                       std::uint32_t draft_window) noexcept {
    return shape.kind == SpeculativeRoundKind::Copy
               ? std::min(max_concurrency, copy_round_batch_limit(draft_window))
               : max_concurrency;
}

std::uint32_t copy_round_minimum_drafts(std::uint32_t batch) noexcept {
    // Batch two: a copy of L accepted drafts beside a neural partner yields L + 1 + p tokens in a
    // round costing r = 1.44-1.49x the neural round's c + p, where the copying row's own neural
    // round yields c = 7.4 on copyable text and a free partner p = 2-3 (bench corpus and agent
    // replay prose). L + 1 >= r (c + p) - p holds from L = 12.
    if (batch <= 1) { return 1; }
    if (batch <= kMaximumCopyRoundBatch) { return 12; }
    return std::numeric_limits<std::uint32_t>::max();
}

std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity) {
    // E+1 is the one-token visible window; all tiers share one topology per exact B.
    return causal_resource_profiles(capacity, 1);
}

std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                      std::uint32_t draft_window,
                                                      const MtpGraphAttention& attention) {
    return mtp_graph_profiles(capacity, draft_window, draft_window, attention);
}

std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                      std::uint32_t draft_window,
                                                      std::uint32_t proposal_window,
                                                      const MtpGraphAttention& attention) {
    if (draft_window == 0 || proposal_window == 0 || capacity == 0) { return {}; }
    // Bound the final AR window E+2K at split-policy transitions until the grid reaches its cap.
    std::vector<std::uint32_t> ends;
    const auto add_shifted = [&](std::uint32_t visible_end, std::uint32_t offset) {
        if (visible_end >= offset) { ends.push_back(visible_end - offset); }
    };
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
        add_shifted(visible_end, draft_window + proposal_window);
    }
    // Target verify and MTP batch both have T=K+1 and W=E+K+1. Preserve one concrete INT8
    // implementation per range at the T=4/5/6 launch boundaries.
    // (A copy round, which verifies wider than it proposes, takes its breaks from the launch
    // shapes below.)
    if (draft_window != proposal_window) {
    } else if (draft_window == 3) {
        add_shifted(1029, draft_window + 1);
    } else if (draft_window == 4) {
        for (const std::uint32_t visible_end : {128U, 512U, 1029U}) {
            add_shifted(visible_end, draft_window + 1);
        }
    } else if (draft_window == 5) {
        for (const std::uint32_t visible_end : {128U, 160U, 2054U, 8198U}) {
            add_shifted(visible_end, draft_window + 1);
        }
    }
    // Each profile replays the attention routes its maximum selects across its whole range, so
    // the frontier breaks wherever any route changes. instantiate_graph_family builds one
    // executable per topology class and installs the other profiles of that class through an
    // in-place update, which cannot cross a change of kernel-node count; profiles share a class
    // exactly when every attention in the round enqueues the same number of kernels.
    const std::uint32_t max_frontier = capacity - 1;
    const auto shapes                = [&](std::uint32_t frontier) {
        return mtp_attention_shapes(capacity, draft_window, proposal_window, frontier, attention);
    };
    std::vector<std::uint32_t> changes;
    if (attention.target_storages.empty()) {
        collect_shape_changes(0U, max_frontier, shapes, changes);
    } else {
        collect_mixed_shape_changes(0U, max_frontier, shapes, changes);
    }
    for (const std::uint32_t change : changes) { ends.push_back(change - 1U); }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());

    std::vector<GraphExecutionProfile> profiles = graph_profiles_through(max_frontier, ends);
    std::vector<std::vector<std::uint32_t>> classes;
    for (GraphExecutionProfile& profile : profiles) {
        std::vector<std::uint32_t> nodes;
        for (const ops::CausalAttentionLaunchShape shape : shapes(profile.max)) {
            nodes.push_back(shape.kernel_nodes);
        }
        const auto found       = std::find(classes.begin(), classes.end(), nodes);
        profile.topology_class = static_cast<std::uint32_t>(found - classes.begin());
        if (found == classes.end()) { classes.push_back(std::move(nodes)); }
    }
    return profiles;
}

std::vector<GraphExecutionProfile> dflash_graph_profiles(SpeculativeBackend backend,
                                                         std::uint32_t capacity,
                                                         std::uint32_t draft_window,
                                                         std::uint32_t batch_size,
                                                         const MtpGraphAttention& attention) {
    if (capacity == 0 || draft_window == 0 || draft_window > 15) {
        throw std::invalid_argument("invalid masked draft graph dimensions");
    }
    if (backend == SpeculativeBackend::DFlash2) {
        std::vector<std::uint32_t> ends{96, 511, 2047, 8191, 32767};
        if (!attention.target_storages.empty()) {
            // A per-layer cache also breaks wherever any of its storages' target-verify launch
            // shape changes, so no profile replays one storage's route across its own change.
            // A uniform cache keeps the fixed bands above.
            std::vector<std::uint32_t> changes;
            collect_mixed_shape_changes(
                0U, capacity - 1,
                [&](std::uint32_t frontier) {
                    return dflash_verify_shape(capacity, draft_window, batch_size, frontier, attention);
                },
                changes);
            for (const std::uint32_t change : changes) { ends.push_back(change - 1U); }
            std::sort(ends.begin(), ends.end());
            ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
        }
        auto profiles = graph_profiles_through(capacity - 1, ends);
        for (std::size_t i = 0; i < profiles.size(); ++i) {
            profiles[i].topology_class = static_cast<std::uint32_t>(i);
        }
        return profiles;
    }
    // The sm_86 verify route table depends on the target (prompt, small-T, or chunked small-T
    // whose chunk width, and so node count, changes with the key band), so the frontier breaks
    // wherever the verify launch shape changes, and profiles share a class exactly when the verify
    // enqueues the same kernels and the sliding-window draft splits alike.
    const std::uint32_t max_frontier = capacity - 1;
    const auto shape                 = [&](std::uint32_t frontier) {
        return dflash_verify_shape(capacity, draft_window, batch_size, frontier, attention);
    };
    std::vector<std::uint32_t> ends = dflash_base_ends(draft_window);
    std::vector<std::uint32_t> changes;
    if (attention.target_storages.empty()) {
        collect_shape_changes(0U, max_frontier, shape, changes);
    } else {
        collect_mixed_shape_changes(0U, max_frontier, shape, changes);
    }
    for (const std::uint32_t change : changes) { ends.push_back(change - 1U); }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());

    std::vector<GraphExecutionProfile> profiles = graph_profiles_through(max_frontier, ends);
    std::vector<std::pair<std::vector<std::uint32_t>, bool>> classes;
    for (GraphExecutionProfile& profile : profiles) {
        std::pair<std::vector<std::uint32_t>, bool> key{{}, profile.max > 96U};
        for (const ops::CausalAttentionLaunchShape verify : shape(profile.max)) {
            key.first.push_back(verify.kernel_nodes);
        }
        const auto found       = std::find(classes.begin(), classes.end(), key);
        profile.topology_class = static_cast<std::uint32_t>(found - classes.begin());
        if (found == classes.end()) { classes.push_back(key); }
    }
    return profiles;
}

std::size_t measured_dflash_graph_allowance(SpeculativeBackend backend, bool moe,
                                            std::size_t per_class_bytes, std::size_t classes,
                                            bool adapted) noexcept {
    if (!kMeasuredDflash2Graphs || backend != SpeculativeBackend::DFlash2 || moe) {
        return per_class_bytes;
    }
    constexpr std::size_t kMiB = 1024U * 1024U;
    const std::size_t captured = adapted ? 2U * classes : classes;
    return std::min(per_class_bytes, (512U + 16U * captured) * kMiB);
}

execution::MtpCausalAttentionEnvelopes mtp_causal_attention_envelopes(std::uint32_t max_frontier,
                                                                      std::uint32_t k,
                                                                      std::uint32_t capacity) {
    return mtp_causal_attention_envelopes(max_frontier, k, k, capacity);
}

execution::MtpCausalAttentionEnvelopes mtp_causal_attention_envelopes(std::uint32_t max_frontier,
                                                                      std::uint32_t k,
                                                                      std::uint32_t proposal_k,
                                                                      std::uint32_t capacity) {
    const auto visible = [capacity](std::uint64_t value) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(capacity, value));
    };
    execution::MtpCausalAttentionEnvelopes out;
    out.target_verify = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + 1ULL)};
    out.batch         = out.target_verify;
    for (std::uint32_t step = 0; step + 1 < proposal_k; ++step) {
        out.ar[step] = {1, visible(static_cast<std::uint64_t>(max_frontier) + k + step + 2ULL)};
    }
    return out;
}

std::vector<GraphExecutionProfile> served_decode_profiles(std::uint32_t capacity,
                                                          std::uint32_t width,
                                                          const MtpGraphAttention& attention) {
    if (width == 0 || capacity == 0) {
        throw std::invalid_argument("served decode profiles need a width and a capacity");
    }
    return width == 1 ? ordinary_graph_profiles(capacity)
                      : mtp_graph_profiles(capacity, width - 1U, attention);
}

ops::CausalAttentionExecutionEnvelope
served_decode_envelope(std::span<const GraphExecutionProfile> profiles, std::uint32_t capacity,
                       std::uint32_t width, std::uint32_t frontier) {
    const auto it = std::find_if(profiles.begin(), profiles.end(), [&](const auto& profile) {
        return profile.min <= frontier && frontier <= profile.max;
    });
    if (it == profiles.end()) {
        throw std::logic_error("served decode profiles do not cover the scoring frontier");
    }
    if (width == 1) { return {it->min + 1U, it->max + 1U}; }
    return mtp_causal_attention_envelopes(it->max, width - 1U, capacity).target_verify;
}

execution::DFlashEnvelopes dflash_envelopes(std::uint32_t max_frontier,
                                            std::uint32_t append_drafts) {
    return execution::DFlashEnvelopes{
        .local  = {0, max_frontier},
        .full   = {0, max_frontier},
        .append = {0, append_drafts + 1},
    };
}

} // namespace ninfer::models::qwen3_5::detail
