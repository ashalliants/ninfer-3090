// Contract of mtp_graph_profiles: every profile stays on one attention route, and a topology class
// never mixes the chunked small-T route (two kernels per chunk) with the single-launch routes,
// because instantiate_graph_family instantiates one cudaGraphExec_t per class and installs every
// other profile of that class through cudaGraphExecUpdate, which cannot cross a change of node
// count. An MTP round records the target verify and the MTP batch forward
// at T=K+1 and K-1 autoregressive draft steps at T=1, each over its own visible-key maximum, and
// the route table differs between the 27B and 35B head geometries -- so every one of those
// attentions is checked, for both geometries, rather than the verify alone.

#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "ninfer/types.h"
#include "ops/softmax_attention/dense/causal_cache/launch.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninfer::KvCacheStorage;
using ninfer::models::qwen3_5::detail::MtpGraphAttention;
using ninfer::ops::AttentionHeadGeometry;
using ninfer::ops::CausalAttentionExecutionEnvelope;
using ninfer::ops::detail::causal_attention_resolve_route;
using ninfer::ops::detail::causal_attention_route_name;
using ninfer::ops::detail::CausalAttentionRoute;

// The official Qwen3.6/3.8-27B dense and Qwen3.6-35B-A3B MoE full-attention geometries.
constexpr AttentionHeadGeometry kGeometries[] = {{256, 24, 4}, {256, 16, 2}};

// Every KV storage the engine can be configured with. The route table branches on storage, so a
// planner that is right for one of them is not thereby right for the rest.
constexpr KvCacheStorage kStorages[] = {
    KvCacheStorage::BFloat16,     KvCacheStorage::Int8Group64,      KvCacheStorage::Fp8E4M3Row256,
    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
    KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, KvCacheStorage::RotatedLloyd4KeyInt4Value,
};

// Routes of every attention one round records at this frontier: verify first, then each AR step.
std::vector<CausalAttentionRoute> routes_at(std::uint32_t capacity, std::uint32_t draft_window,
                                            std::uint32_t frontier,
                                            const MtpGraphAttention& attention) {
    const auto visible = [capacity](std::uint64_t value) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(capacity, value));
    };
    std::vector<CausalAttentionRoute> routes;
    routes.push_back(causal_attention_resolve_route(
        attention.geometry.query_heads, static_cast<std::int32_t>(draft_window) + 1, 1,
        attention.storage,
        CausalAttentionExecutionEnvelope{
            1U, visible(static_cast<std::uint64_t>(frontier) + draft_window + 1ULL)}));
    for (std::uint32_t step = 0; step + 1 < draft_window; ++step) {
        routes.push_back(causal_attention_resolve_route(
            attention.geometry.query_heads, 1, 1, attention.storage,
            CausalAttentionExecutionEnvelope{
                1U, visible(static_cast<std::uint64_t>(frontier) + draft_window + step + 2ULL)}));
    }
    return routes;
}

std::string describe(const std::vector<CausalAttentionRoute>& routes) {
    std::string out;
    for (const CausalAttentionRoute route : routes) {
        if (!out.empty()) { out += ','; }
        out += causal_attention_route_name(route);
    }
    return out;
}

int failures = 0;

void check(std::uint32_t capacity, std::uint32_t draft_window, const MtpGraphAttention& attention) {
    const auto profiles =
        ninfer::models::qwen3_5::detail::mtp_graph_profiles(capacity, draft_window, attention);
    const auto label = [&] {
        return "capacity=" + std::to_string(capacity) + " k=" + std::to_string(draft_window) +
               " heads=" + std::to_string(attention.geometry.query_heads) +
               " kv=" + std::to_string(static_cast<int>(attention.storage));
    };
    if (profiles.empty()) {
        std::cerr << label() << ": no profiles\n";
        ++failures;
        return;
    }

    std::uint32_t expected_min = 0;
    for (const auto& profile : profiles) {
        if (profile.min != expected_min || profile.max < profile.min) {
            std::cerr << label() << ": frontier coverage has a hole at [" << profile.min << ","
                      << profile.max << "]\n";
            ++failures;
        }
        expected_min = profile.max + 1;
    }
    if (profiles.back().max != capacity - 1) {
        std::cerr << label() << ": coverage stops at " << profiles.back().max << "\n";
        ++failures;
    }

    // 1. one route per profile: the executable installed for a profile is replayed across the
    //    whole frontier range of that profile, so the range should not straddle a route flip.
    for (const auto& profile : profiles) {
        const auto lo = routes_at(capacity, draft_window, profile.min, attention);
        const auto hi = routes_at(capacity, draft_window, profile.max, attention);
        if (lo != hi) {
            std::cerr << label() << ": profile [" << profile.min << "," << profile.max
                      << "] class " << profile.topology_class << " spans a route flip "
                      << describe(lo) << " -> " << describe(hi) << "\n";
            ++failures;
        }
    }

    // 2. one node structure per class: prompt and small-T each enqueue two kernels and may share
    //    an executable, but the chunked route enqueues two per chunk and must not share one with
    //    them.
    const auto chunked = [&](std::uint32_t frontier) {
        std::vector<bool> out;
        for (const CausalAttentionRoute route :
             routes_at(capacity, draft_window, frontier, attention)) {
            out.push_back(route == CausalAttentionRoute::ChunkedSmallT);
        }
        return out;
    };
    std::map<std::uint32_t, std::pair<std::vector<bool>, std::vector<CausalAttentionRoute>>>
        of_class;
    for (const auto& profile : profiles) {
        const auto routes         = routes_at(capacity, draft_window, profile.max, attention);
        const auto [it, inserted] = of_class.emplace(profile.topology_class,
                                                     std::pair{chunked(profile.max), routes});
        if (!inserted && it->second.first != chunked(profile.max)) {
            std::cerr << label() << ": class " << profile.topology_class << " carries both "
                      << describe(it->second.second) << " and " << describe(routes)
                      << " (profile [" << profile.min << "," << profile.max << "])\n";
            ++failures;
        }
    }
}

// The copy-family contract: a mixed-speculation copy round verifies 15 drafts but proposes only
// the neural window (3) for the next round. Its profiles must still cover the whole frontier
// range without holes, exactly like the equal-width case check() covers.
void check_copy(std::uint32_t capacity, std::uint32_t verify_drafts,
                std::uint32_t proposal_drafts, const MtpGraphAttention& attention) {
    const auto profiles = ninfer::models::qwen3_5::detail::mtp_graph_profiles(
        capacity, verify_drafts, proposal_drafts, attention);
    const auto label    = "copy capacity=" + std::to_string(capacity) +
                       " verify=" + std::to_string(verify_drafts) +
                       " proposal=" + std::to_string(proposal_drafts) +
                       " heads=" + std::to_string(attention.geometry.query_heads) +
                       " kv=" + std::to_string(static_cast<int>(attention.storage));
    if (profiles.empty()) {
        std::cerr << label << ": no profiles\n";
        ++failures;
        return;
    }
    std::uint32_t expected_min = 0;
    for (const auto& profile : profiles) {
        if (profile.min != expected_min || profile.max < profile.min) {
            std::cerr << label << ": frontier coverage has a hole at [" << profile.min << ","
                      << profile.max << "]\n";
            ++failures;
        }
        expected_min = profile.max + 1;
    }
    if (profiles.back().max != capacity - 1) {
        std::cerr << label << ": coverage stops at " << profiles.back().max << "\n";
        ++failures;
    }
}

// The same contract for a DFlash round's target verify (T=K+1 over E+K+1 keys, batch B): every
// profile replays one launch shape over its whole frontier range, and a class never mixes node
// counts.
void check_dflash(std::uint32_t capacity, std::uint32_t draft_window, std::uint32_t batch_size,
                  const MtpGraphAttention& attention) {
    const auto profiles = ninfer::models::qwen3_5::detail::dflash_graph_profiles(
        ninfer::SpeculativeBackend::DFlash, capacity, draft_window, batch_size, attention);
    const auto label = [&] {
        return "dflash capacity=" + std::to_string(capacity) + " k=" + std::to_string(draft_window) +
               " b=" + std::to_string(batch_size) +
               " heads=" + std::to_string(attention.geometry.query_heads) +
               " kv=" + std::to_string(static_cast<int>(attention.storage));
    };
    const auto shape = [&](std::uint32_t frontier) {
        const auto visible = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(frontier) + draft_window + 1ULL));
        return ninfer::ops::causal_softmax_attention_launch_shape(
            attention.geometry, attention.storage, CausalAttentionExecutionEnvelope{1U, visible},
            static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(draft_window) + 1,
            {nullptr, attention.multiprocessor_count});
    };
    std::uint32_t expected_min = 0;
    std::map<std::uint32_t, std::uint32_t> nodes_of_class;
    for (const auto& profile : profiles) {
        if (profile.min != expected_min || profile.max < profile.min) {
            std::cerr << label() << ": frontier coverage has a hole at [" << profile.min << ","
                      << profile.max << "]\n";
            ++failures;
        }
        expected_min = profile.max + 1;
        // Every frontier at the smallest capacity, which spans every small-T key tier; the ends
        // otherwise (the planner relies on shapes changing monotonically in the key count).
        bool spans_change = !(shape(profile.min) == shape(profile.max));
        for (std::uint32_t frontier = profile.min; capacity <= 16384U && !spans_change &&
                                                   frontier < profile.max;
             ++frontier) {
            spans_change = !(shape(frontier) == shape(profile.max));
        }
        if (spans_change) {
            std::cerr << label() << ": profile [" << profile.min << "," << profile.max
                      << "] spans a verify launch-shape change\n";
            ++failures;
        }
        const auto nodes          = shape(profile.max).kernel_nodes;
        const auto [it, inserted] = nodes_of_class.emplace(profile.topology_class, nodes);
        if (!inserted && it->second != nodes) {
            std::cerr << label() << ": class " << profile.topology_class << " carries "
                      << it->second << " and " << nodes << " verify kernel nodes\n";
            ++failures;
        }
    }
    if (profiles.empty() || profiles.back().max != capacity - 1) {
        std::cerr << label() << ": coverage does not reach the capacity\n";
        ++failures;
    }
}


// A per-layer text cache (MtpGraphAttention::target_storages): the target verify runs once per
// storage its layers hold, so every profile must replay one verify launch shape for each of them
// (and for the MTP layer's own `storage`), and a class must agree on each one's kernel count. The
// AR steps run on the MTP cache alone, which check() covers through `storage`. DFlash2, whose
// uniform caches keep fixed bands, must break on a mixed cache's verify changes too.
void check_mixed(std::uint32_t capacity, std::uint32_t draft_window, const MtpGraphAttention& attention,
                 bool dflash, ninfer::SpeculativeBackend backend = ninfer::SpeculativeBackend::DFlash,
                 std::uint32_t batch_size = 1) {
    namespace detail = ninfer::models::qwen3_5::detail;
    const auto profiles =
        dflash ? detail::dflash_graph_profiles(backend, capacity, draft_window, batch_size, attention)
               : detail::mtp_graph_profiles(capacity, draft_window, attention);
    std::vector<KvCacheStorage> storages = attention.target_storages;
    if (!dflash) { storages.push_back(attention.storage); }
    const auto label = [&] {
        std::string kinds;
        for (const KvCacheStorage storage : storages) { kinds += std::to_string(static_cast<int>(storage)) + ' '; }
        return std::string(!dflash ? "mixed mtp"
                           : backend == ninfer::SpeculativeBackend::DFlash2 ? "mixed dflash2" : "mixed dflash") +
               " capacity=" + std::to_string(capacity) +
               " k=" + std::to_string(draft_window) + " b=" + std::to_string(batch_size) +
               " heads=" + std::to_string(attention.geometry.query_heads) + " kv=" + kinds;
    };
    const auto verify = [&](KvCacheStorage storage, std::uint32_t frontier) {
        const auto visible = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(frontier) + draft_window + 1ULL));
        return ninfer::ops::causal_softmax_attention_launch_shape(
            attention.geometry, storage, CausalAttentionExecutionEnvelope{1U, visible},
            static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(draft_window) + 1,
            {nullptr, attention.multiprocessor_count});
    };
    std::uint32_t expected_min = 0;
    std::map<std::uint32_t, std::vector<std::uint32_t>> nodes_of_class;
    for (const auto& profile : profiles) {
        if (profile.min != expected_min || profile.max < profile.min) {
            std::cerr << label() << ": frontier coverage has a hole at [" << profile.min << "," << profile.max << "]\n";
            ++failures;
        }
        expected_min = profile.max + 1;
        std::vector<std::uint32_t> nodes;
        for (const KvCacheStorage storage : storages) {
            // Every frontier where shapes need not be monotone in the key count, the ends above.
            bool spans = !(verify(storage, profile.min) == verify(storage, profile.max));
            for (std::uint32_t frontier = profile.min;
                 !spans && frontier < profile.max && frontier <= ninfer::ops::kCausalAttentionNonMonotoneShapeKeys;
                 ++frontier) {
                spans = !(verify(storage, frontier) == verify(storage, profile.max));
            }
            if (spans) {
                std::cerr << label() << ": profile [" << profile.min << "," << profile.max
                          << "] spans a verify launch-shape change of storage " << static_cast<int>(storage) << "\n";
                ++failures;
            }
            nodes.push_back(verify(storage, profile.max).kernel_nodes);
        }
        const auto [it, inserted] = nodes_of_class.emplace(profile.topology_class, nodes);
        if (!inserted && it->second != nodes) {
            std::cerr << label() << ": class " << profile.topology_class << " mixes verify kernel counts\n";
            ++failures;
        }
    }
    if (profiles.empty() || profiles.back().max != capacity - 1) {
        std::cerr << label() << ": coverage does not reach the capacity\n";
        ++failures;
    }
}

// Decode scoring runs eagerly with served_decode_envelope. At every frontier its envelope must be
// the one the served graph captured for the profile holding that frontier -- the ordinary graph's
// {min+1, max+1}, or the MTP round's target verify {1, min(capacity, max+K+1)}, rebuilt here from
// the round's own formula -- because the kernels read more of the envelope than the route (the
// INT8 chunk tier, the small-T plan, the BF16 plan's minimum). It must also cover the live keys,
// and so resolve the route and launch shape the served graph replays.
void check_served_decode(std::uint32_t capacity, std::uint32_t width,
                         const MtpGraphAttention& attention, bool every_frontier) {
    namespace detail   = ninfer::models::qwen3_5::detail;
    const auto profiles = detail::served_decode_profiles(capacity, width, attention);
    const auto label    = [&](std::uint32_t frontier) {
        return "served decode capacity=" + std::to_string(capacity) +
               " T=" + std::to_string(width) + " f=" + std::to_string(frontier) +
               " heads=" + std::to_string(attention.geometry.query_heads) +
               " kv=" + std::to_string(static_cast<int>(attention.storage));
    };
    const auto served = width == 1
                            ? ninfer::models::qwen3_5::detail::ordinary_graph_profiles(capacity)
                            : detail::mtp_graph_profiles(capacity, width - 1U, attention);
    for (const auto& profile : served) {
        std::vector<std::uint32_t> frontiers{profile.min, profile.max};
        for (std::uint32_t f = profile.min + 1; every_frontier && f < profile.max; ++f) {
            frontiers.push_back(f);
        }
        const CausalAttentionExecutionEnvelope captured =
            width == 1 ? CausalAttentionExecutionEnvelope{profile.min + 1, profile.max + 1}
                       : CausalAttentionExecutionEnvelope{
                             1U, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                     capacity, static_cast<std::uint64_t>(profile.max) + width))};
        const CausalAttentionRoute replayed = causal_attention_resolve_route(
            attention.geometry.query_heads, static_cast<std::int32_t>(width), 1, attention.storage,
            captured);
        const auto replayed_shape = ninfer::ops::causal_softmax_attention_launch_shape(
            attention.geometry, attention.storage, captured, 1, static_cast<std::int32_t>(width),
            {nullptr, attention.multiprocessor_count});
        for (const std::uint32_t frontier : frontiers) {
            const CausalAttentionExecutionEnvelope envelope =
                detail::served_decode_envelope(profiles, capacity, width, frontier);
            if (envelope.min_visible_keys != captured.min_visible_keys ||
                envelope.max_visible_keys != captured.max_visible_keys) {
                std::cerr << label(frontier) << ": envelope {" << envelope.min_visible_keys << ","
                          << envelope.max_visible_keys << "} is not the captured {"
                          << captured.min_visible_keys << "," << captured.max_visible_keys
                          << "}\n";
                ++failures;
            }
            const std::uint64_t live_end =
                std::min<std::uint64_t>(capacity, static_cast<std::uint64_t>(frontier) + width);
            if (envelope.min_visible_keys > frontier + 1U || envelope.max_visible_keys < live_end) {
                std::cerr << label(frontier) << ": envelope does not cover the live keys\n";
                ++failures;
            }
            const CausalAttentionRoute route = causal_attention_resolve_route(
                attention.geometry.query_heads, static_cast<std::int32_t>(width), 1,
                attention.storage, envelope);
            const auto shape = ninfer::ops::causal_softmax_attention_launch_shape(
                attention.geometry, attention.storage, envelope, 1,
                static_cast<std::int32_t>(width), {nullptr, attention.multiprocessor_count});
            if (route != replayed || !(shape == replayed_shape)) {
                std::cerr << label(frontier) << ": scoring resolves "
                          << causal_attention_route_name(route) << ", served graph replays "
                          << causal_attention_route_name(replayed) << "\n";
                ++failures;
            }
        }
    }
    bool refused = false;
    try {
        (void)detail::served_decode_envelope(profiles, capacity, width, capacity);
    } catch (const std::logic_error&) { refused = true; }
    if (!refused) {
        std::cerr << label(capacity) << ": a frontier past the capacity was accepted\n";
        ++failures;
    }
}
} // namespace

// The DFlash graph reserve: the measured charge for DFlash2 on a dense model, never above the older
// sum, and the older sum everywhere else.
int check_graph_allowance() {
    int failures = 0;
    using ninfer::SpeculativeBackend;
    using ninfer::models::qwen3_5::detail::kMeasuredDflash2Graphs;
    using ninfer::models::qwen3_5::detail::measured_dflash_graph_allowance;
    constexpr std::size_t kMiB = 1024U * 1024U;
    const auto expect = [&](const char* what, std::size_t got, std::size_t want) {
        if (got != want) {
            std::cerr << "graph allowance, " << what << ": " << got / kMiB << " MiB, expected "
                      << want / kMiB << '\n';
            ++failures;
        }
    };
    const auto measured = [](std::size_t mib, std::size_t older) {
        return (kMeasuredDflash2Graphs ? mib : older) * kMiB;
    };
    // The 27B at 131K: two lanes, six classes of each of two families a lane.
    expect("dense DFlash2",
           measured_dflash_graph_allowance(SpeculativeBackend::DFlash2, false, 1856 * kMiB, 24, false),
           measured(896, 1856));
    expect("with adapters",
           measured_dflash_graph_allowance(SpeculativeBackend::DFlash2, false, 2240 * kMiB, 24, true),
           measured(1280, 2240));
    expect("capped at the older sum",
           measured_dflash_graph_allowance(SpeculativeBackend::DFlash2, false, 392 * kMiB, 4, false),
           392 * kMiB);
    expect("MoE",
           measured_dflash_graph_allowance(SpeculativeBackend::DFlash2, true, 1856 * kMiB, 24, false),
           1856 * kMiB);
    expect("DFlash",
           measured_dflash_graph_allowance(SpeculativeBackend::DFlash, false, 1856 * kMiB, 24, false),
           1856 * kMiB);
    return failures;
}

int main() {
    if (check_graph_allowance() != 0) { return 1; }
    // Every window the MTP decode frame admits, and one past it, so a cap raise that outgrows the
    // verify route table is caught here rather than by a failed graph update at startup.
    constexpr std::uint32_t kSweptDraftWindows =
        ninfer::models::qwen3_5::kMtpDecodeMaximumDrafts + 1U;
    for (const AttentionHeadGeometry geometry : kGeometries) {
        for (const std::uint32_t capacity : {2048U, 16384U, 65536U, 262144U}) {
            for (std::uint32_t draft_window = 1; draft_window <= kSweptDraftWindows;
                 ++draft_window) {
                for (const KvCacheStorage storage : kStorages) {
                    // 82 SMs: the RTX 3090 the sm_86 route tables were measured on.
                    const MtpGraphAttention attention{
                        .geometry = geometry, .storage = storage, .multiprocessor_count = 82};
                    check(capacity, draft_window, attention);
                    if (draft_window <= 15) {
                        for (const std::uint32_t batch_size : {1U, 2U, 4U}) {
                            check_dflash(capacity, draft_window, batch_size, attention);
                        }
                    }
                }
            }
        }
    }
    // Copy-family profiles: verify width 15 proposing the neural window (K=15, P=3), plus the
    // narrow-verify/wide-proposal direction.
    for (const AttentionHeadGeometry geometry : kGeometries) {
        for (const std::uint32_t capacity : {2048U, 16384U}) {
            for (const KvCacheStorage storage : kStorages) {
                const MtpGraphAttention attention{
                    .geometry = geometry, .storage = storage, .multiprocessor_count = 82};
                check_copy(capacity, 15, 3, attention);
                check_copy(capacity, 3, 15, attention);
            }
        }
    }
    // Decode scoring's served envelopes: every frontier at short contexts, profile ends at long.
    for (const AttentionHeadGeometry geometry : kGeometries) {
        for (const KvCacheStorage storage : kStorages) {
            const MtpGraphAttention attention{
                .geometry = geometry, .storage = storage, .multiprocessor_count = 82};
            for (std::uint32_t width = 1; width <= ninfer::kMaximumScoringDecodeWindow; ++width) {
                for (const std::uint32_t capacity : {512U, 2048U}) {
                    check_served_decode(capacity, width, attention, true);
                }
                check_served_decode(65536U, width, attention, false);
            }
        }
    }
    // Per-layer INT8-family caches, the MTP layer at int8: on the RTX 3090's 82 SMs and the V100's 80.
    const std::vector<std::vector<KvCacheStorage>> mixes = {
        {KvCacheStorage::RotatedLloyd4KeyInt4Value, KvCacheStorage::Int8Group64},
        {KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, KvCacheStorage::Int8Group64},
        {KvCacheStorage::RotatedLloyd4KeyInt4Value, KvCacheStorage::RotatedInt8KeyInt4ValueGroup64},
    };
    for (const AttentionHeadGeometry geometry : kGeometries) {
        for (const std::int32_t sms : {82, 80}) {
            for (const auto& mix : mixes) {
                const MtpGraphAttention attention{.geometry             = geometry,
                                                  .storage              = KvCacheStorage::Int8Group64,
                                                  .target_storages      = mix,
                                                  .multiprocessor_count = sms};
                for (const std::uint32_t capacity : {16384U, 262144U}) {
                    for (std::uint32_t draft_window = 1; draft_window <= kSweptDraftWindows; ++draft_window) {
                        check_mixed(capacity, draft_window, attention, false);
                        if (draft_window <= 15) {
                            for (const std::uint32_t batch_size : {1U, 2U, 4U}) {
                                check_mixed(capacity, draft_window, attention, true,
                                            ninfer::SpeculativeBackend::DFlash, batch_size);
                                check_mixed(capacity, draft_window, attention, true,
                                            ninfer::SpeculativeBackend::DFlash2, batch_size);
                            }
                        }
                    }
                }
            }
        }
    }
    if (failures != 0) {
        std::cerr << failures << " MTP/DFlash graph-profile contract violation(s)\n";
        return 1;
    }
    std::cout << "MTP and DFlash graph profiles keep one attention route per profile and one node "
                 "structure per class\n";
    return 0;
}
