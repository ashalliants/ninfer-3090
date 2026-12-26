// causal_softmax_attention's [D,Hq,Hkv] = [128,32,2] profile (Muse Glimmer 1.5) against the FP64
// oracle: BFloat16 paged KV cache, caller-supplied scale 3.87/sqrt(128), global layers and
// sliding-window layers (window 2048 as in the model, 64 to reach the boundaries cheaply).
//
// Every case prints one PASS/FAIL line naming its entry, window, widths, contexts and route, so a
// failure says which route and which boundary broke. What the cases pin:
//   - prompt chunks on the grouped route (W <= 256) and the tiled route (W > 256), including
//     chunks that cross the window boundary and contexts well beyond the window; k8i4 W > 256
//     runs the D128 k8i4 FA2 prompt kernel (in-kernel inverse Hadamard, unsplit);
//   - decode (W = 1) below, at and far above the window, and beyond the 32768-key split threshold;
//   - batched verify, B = 2..8 and W up to 16, with masked valid_columns (empty rows included);
//   - the read-only entry, and graph capture/replay for verify widths;
//   - the window contract: every cache row outside all live queries' windows, every row past the
//     last live position, and every page that lies wholly before a window (mapped to one shared
//     poison page) holds NaN. A route that reads such a row into P*V, instead of skipping or
//     zero-staging it, turns the output non-finite;
//   - cache append exactness, inert columns being exact zero, inputs unchanged, guard bytes, and
//     the workspace query matching the execution high-water mark;
//   - workspace and launch-shape contracts of the window, and refusals (window on a D256 profile,
//     a quantized storage other than k8i4 on the D128 profile, non-positive scale);
//   - kv_cache_append for the D128 / Hkv = 2 BF16 cache;
//   - the k8i4 cache (INT8 keys G64 / packed INT4 Hadamard-rotated values G32) on the same profile, global and
//     windowed, grouped and tiled, against an FP64 oracle over the dequantized plane values.
//
// Run: ninfer_softmax_attention_glimmer_test (no arguments; --k8i4-flash on sm_70 with
// NINFER_SM70_FLASH_D128=1 for the tensor-core prompt route). It needs one CUDA device and about
// 1 GB of device memory; with no device it skips (exit 77).

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kD       = 128;
constexpr std::int32_t kHq      = 32;
constexpr std::int32_t kHkv     = 2;
constexpr std::int32_t kGroup   = kHq / kHkv;
constexpr std::int32_t kPage    = kPagedKVPageSize; // 64
constexpr std::uint16_t kNaN    = 0x7fc1u;          // quiet NaN: poison for rows no query sees
constexpr std::uint16_t kCanary = 0x7fc3u;          // initial output contents
const float kScale              = 3.87f / std::sqrt(128.0f);

constexpr ops::AttentionHeadGeometry kGeometry{kD, kHq, kHkv};

// Two BF16 roundings bound the route's error: P is rounded to BF16 before the P*V MMA and the
// output is stored as BF16, each a uniform relative error of RMS 2^-9/sqrt(3) = 1.1e-3, about
// 1.6e-3 combined (Q*K is exact BF16 products accumulated in FP32). The D256 BF16 profile measured
// at most 2.6e-3 under its 2.8e-3 gate; this profile is not yet measured, so the gate keeps a
// margin above that. A wrong window, page or head mapping errs by O(0.1-1), far outside it.
constexpr ReductionCriterion kCriterion{
    /*relative_l2*/ 4.0e-3,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ kBf16GrossRelativeFloor,
};

// k8i4 criterion: the dequantizing stage (bf16/tile_io.cuh i8_kv_dequant16 / i4_kv_dequant16)
// rounds every dequantized K and V element to BF16 (__float2bfloat16_rn) before the MMA. The
// BF16-storage route has no such stage: its operands are already BF16. So this route carries
// four BF16 roundings per output element (K operand, P, V operand, output store) against the
// BF16 route's two, and the bounds scale with the stage count:
//   - gross: two more rounding stages = two more BF16 steps, i.e. 4/256 against the tensor
//     max (the house floor is 2 steps for two stages; see kBf16GrossRelativeFloor). Observed
//     worst element on sm70: 0.011446 against maxref 0.952687 = 3.08 steps.
//   - relative L2: a CPU stage simulation (FP32 accumulation, BF16 roundings at the four
//     stages above) reproduces the sm70 log's per-case maximum errors (exact on the tiled
//     W300@2000 and split-decode@70000 cases) and gives L2 2.1-2.4e-3 for the BF16 route
//     (gate 4.0e-3 above) versus 4.0-7.9e-3 for k8i4, worst at diffuse long-context shapes
//     where the reference RMS collapses (0.057 at 70K) while rounding noise does not. The
//     gate applies the BF16 gate's own margin (x1.5 over its measured worst) to that worst:
//     7.9e-3 * 1.5 ~= 1.2e-2. A wrong window/page/head mapping still errs at L2 ~0.1-1,
//     two orders outside it; gross_absolute is unchanged.
constexpr ReductionCriterion kK8i4Criterion{
    /*relative_l2*/ 1.2e-2,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ 4.0 / 256.0,
};

DeviceExecutionView execution(cudaStream_t stream = nullptr) {
    static const std::int32_t sms = [] {
        int device = 0, count = 0;
        cuda_check(cudaGetDevice(&device), "cudaGetDevice");
        cuda_check(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device),
                   "SM count");
        return static_cast<std::int32_t>(count);
    }();
    return {stream, sms};
}

// Deterministic, fast, platform-independent inputs (std:: distributions differ between
// standard libraries).
struct Random {
    std::uint64_t state;

    explicit Random(std::uint64_t seed) : state(seed * 0x9e3779b97f4a7c15ull + 1) {}

    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z               = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    std::uint16_t bf16(float lo, float hi) {
        const double unit = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return f32_to_bf16(static_cast<float>(lo + (hi - lo) * unit));
    }
};

// Q and K near unit RMS, as Glimmer's weightless qk-norm makes them: with the 3.87/sqrt(128)
// scale the scores spread over several units, so the softmax is realistically peaked.
constexpr float kQkRange = 1.5f;
constexpr float kVRange  = 1.0f;

// One batch row of a call.
struct Row {
    std::int32_t context; // cached keys before the call; the first live position
    std::int32_t valid;   // live columns
    std::int32_t table_row;
};

enum class Entry { Append, Cached };

struct Case {
    std::string name;
    std::uint32_t window; // 0 = global
    std::int32_t width;
    std::vector<Row> rows;
    bool masked                = false;
    Entry entry                = Entry::Append;
    bool graph                 = false;
    std::uint32_t envelope_max = 0; // 0: the exact largest live position + 1
    std::uint64_t seed         = 1;
};

std::string describe(const Case& c) {
    std::string text = std::string(c.entry == Entry::Append ? "causal_softmax_attention"
                                                            : "causal_softmax_attention_cached") +
                       " [128,32,2] bf16 " + c.name +
                       " window=" + (c.window ? std::to_string(c.window) : std::string("global")) +
                       " B=" + std::to_string(c.rows.size()) + " W=" + std::to_string(c.width) +
                       (c.width > 256 ? " (tiled)" : " (grouped)") + " context/valid=";
    for (std::size_t r = 0; r < c.rows.size(); ++r) {
        text += (r ? "," : "") + std::to_string(c.rows[r].context) + "/" +
                std::to_string(c.rows[r].valid);
    }
    if (c.masked) text += " masked";
    if (c.envelope_max) text += " envelope_max=" + std::to_string(c.envelope_max);
    if (c.graph) text += " graph-replay";
    return text;
}

std::size_t pool_index(std::int32_t page, std::int32_t head, std::int32_t offset, std::int32_t d) {
    return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + offset) * kD + d;
}

// Physical paging of every table row the case addresses, plus one shared poison page.
struct Paging {
    std::int32_t logical_pages = 1;
    std::int32_t table_rows    = 1;
    std::int32_t physical      = 1;
    std::int32_t poison        = 0;
    std::vector<std::int32_t> tables; // [table_rows][logical_pages]

    std::int32_t page(std::int32_t row, std::int32_t logical) const {
        return tables[static_cast<std::size_t>(row) * logical_pages + logical];
    }
};

std::int32_t window_start(std::uint32_t window, std::int32_t position) {
    return window == 0 ? 0 : std::max(0, position - static_cast<std::int32_t>(window) + 1);
}

int verify_bits(const std::string& label, const std::vector<std::uint16_t>& got,
                const std::vector<std::uint16_t>& expected) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != expected[i]) {
            std::cerr << label << ": first mismatch at element " << i << " (got 0x" << std::hex
                      << got[i] << ", expected 0x" << expected[i] << std::dec << ")\n";
            return 1;
        }
    }
    return 0;
}

template <class T>
std::vector<T> download(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<T> host(count);
    buffer.copy_to_host(host.data(), count * sizeof(T));
    return host;
}

template <class T>
GuardedDeviceBuffer upload(const std::vector<T>& host) {
    GuardedDeviceBuffer buffer(std::max<std::size_t>(host.size() * sizeof(T), 16));
    buffer.copy_from_host(host.data(), host.size() * sizeof(T));
    return buffer;
}

// Live query columns whose output is compared with the oracle: every column of a short row, and
// for long prompts the ends, the columns around the window boundary and a stride through the rest.
std::vector<std::int32_t> sampled_columns(const Row& row, std::uint32_t window) {
    std::vector<std::int32_t> columns;
    if (row.valid <= 64) {
        columns.resize(static_cast<std::size_t>(row.valid));
        std::iota(columns.begin(), columns.end(), 0);
        return columns;
    }
    const auto add = [&](std::int64_t column) {
        if (column >= 0 && column < row.valid) columns.push_back(static_cast<std::int32_t>(column));
    };
    for (int i = 0; i < 3; ++i) {
        add(i);
        add(row.valid - 1 - i);
    }
    for (std::int32_t column = 5; column < row.valid; column += std::max(1, row.valid / 37))
        add(column);
    if (window != 0) {
        // The first query whose window drops key 0, and its neighbours.
        const std::int64_t crossing = static_cast<std::int64_t>(window) - row.context;
        for (std::int64_t delta = -2; delta <= 2; ++delta) add(crossing + delta);
    }
    std::sort(columns.begin(), columns.end());
    columns.erase(std::unique(columns.begin(), columns.end()), columns.end());
    return columns;
}

int run_case(const Case& c) {
    const std::string label  = describe(c);
    const auto batch         = static_cast<std::int32_t>(c.rows.size());
    const std::int32_t width = c.width;
    if (batch < 1 || (batch > 1 && width > 16) ||
        (c.entry == Entry::Cached && (batch != 1 || c.masked)))
        throw std::invalid_argument(label + ": case outside the Op domain");
    for (const Row& row : c.rows) {
        if (row.valid < 0 || row.valid > width || (!c.masked && row.valid != width))
            throw std::invalid_argument(label +
                                        ": valid columns outside [0, W] or masked mismatch");
    }

    // Positions: sequential live prefix, then the last live position repeated (0 for empty rows).
    std::vector<std::int32_t> positions(static_cast<std::size_t>(width) * batch);
    std::uint32_t max_visible = 0, min_visible = ~0u;
    std::int32_t table_rows = 1;
    for (std::int32_t b = 0; b < batch; ++b) {
        const Row& row = c.rows[static_cast<std::size_t>(b)];
        table_rows     = std::max(table_rows, row.table_row + 1);
        for (std::int32_t j = 0; j < width; ++j) {
            positions[static_cast<std::size_t>(b) * width + j] =
                j < row.valid ? row.context + j : (row.valid ? row.context + row.valid - 1 : 0);
        }
        if (row.valid > 0) {
            const auto visible = static_cast<std::uint32_t>(row.context + row.valid);
            max_visible        = std::max(max_visible, visible);
            min_visible        = std::min(min_visible, visible);
        }
    }
    if (max_visible == 0) throw std::invalid_argument(label + ": no live row");
    const ops::CausalAttentionExecutionEnvelope envelope{min_visible,
                                                         std::max(max_visible, c.envelope_max)};

    // Paging. A row's pages before its first live query's window, and its pages past its last
    // live position, map to the poison page; the rest get distinct pages in a scrambled order.
    Paging paging;
    paging.table_rows = table_rows;
    paging.logical_pages =
        static_cast<std::int32_t>((envelope.max_visible_keys + kPage - 1) / kPage);
    paging.tables.assign(static_cast<std::size_t>(table_rows) * paging.logical_pages, -1);
    std::vector<std::pair<std::int32_t, std::int32_t>> real; // (table row, logical page)
    for (const Row& row : c.rows) {
        if (row.valid == 0) continue;
        const std::int32_t first = window_start(c.window, row.context) / kPage;
        const std::int32_t last  = (row.context + row.valid - 1) / kPage;
        for (std::int32_t page = first; page <= last; ++page)
            real.emplace_back(row.table_row, page);
    }
    paging.physical = static_cast<std::int32_t>(real.size()) + 1;
    paging.poison   = static_cast<std::int32_t>(real.size()) / 2; // not at either end
    std::vector<std::int32_t> order(real.size());
    std::iota(order.begin(), order.end(), 0);
    Random scramble(c.seed ^ 0x5eedu);
    for (std::size_t i = order.size(); i > 1; --i)
        std::swap(order[i - 1], order[scramble.next() % i]);
    for (auto& entry : paging.tables) entry = paging.poison;
    for (std::size_t i = 0; i < real.size(); ++i) {
        std::int32_t physical = order[i];
        if (physical >= paging.poison) ++physical; // skip the poison page
        paging.tables[static_cast<std::size_t>(real[i].first) * paging.logical_pages +
                      real[i].second] = physical;
    }

    // Cache contents: NaN everywhere, then each row's history inside its first query's window.
    // The read-only entry reads its own columns from the cache, so they are history too.
    const std::size_t pool_elements = static_cast<std::size_t>(paging.physical) * kHkv * kPage * kD;
    std::vector<std::uint16_t> initial_k(pool_elements, kNaN), initial_v(pool_elements, kNaN);
    Random random(c.seed);
    for (const Row& row : c.rows) {
        if (row.valid == 0) continue;
        const std::int32_t history_end =
            c.entry == Entry::Cached ? row.context + row.valid : row.context;
        for (std::int32_t p = window_start(c.window, row.context); p < history_end; ++p) {
            const std::int32_t page = paging.page(row.table_row, p / kPage);
            for (std::int32_t h = 0; h < kHkv; ++h) {
                for (std::int32_t d = 0; d < kD; ++d) {
                    initial_k[pool_index(page, h, p % kPage, d)] = random.bf16(-kQkRange, kQkRange);
                    initial_v[pool_index(page, h, p % kPage, d)] = random.bf16(-kVRange, kVRange);
                }
            }
        }
    }

    // Inputs. Inert columns carry finite values: they must neither be appended nor attended.
    const std::size_t q_column  = static_cast<std::size_t>(kD) * kHq;
    const std::size_t kv_column = static_cast<std::size_t>(kD) * kHkv;
    const std::size_t columns   = static_cast<std::size_t>(width) * batch;
    std::vector<std::uint16_t> q(q_column * columns), k(kv_column * columns),
        v(kv_column * columns);
    for (auto& x : q) x = random.bf16(-kQkRange, kQkRange);
    for (auto& x : k) x = random.bf16(-kQkRange, kQkRange);
    for (auto& x : v) x = random.bf16(-kVRange, kVRange);

    std::vector<std::uint16_t> expected_k = initial_k, expected_v = initial_v;
    if (c.entry == Entry::Append) {
        for (std::int32_t b = 0; b < batch; ++b) {
            const Row& row = c.rows[static_cast<std::size_t>(b)];
            for (std::int32_t j = 0; j < row.valid; ++j) {
                const std::int32_t p    = row.context + j;
                const std::int32_t page = paging.page(row.table_row, p / kPage);
                for (std::int32_t h = 0; h < kHkv; ++h) {
                    for (std::int32_t d = 0; d < kD; ++d) {
                        const std::size_t src =
                            (static_cast<std::size_t>(b) * width + j) * kv_column + h * kD + d;
                        expected_k[pool_index(page, h, p % kPage, d)] = k[src];
                        expected_v[pool_index(page, h, p % kPage, d)] = v[src];
                    }
                }
            }
        }
    }

    // FP64 oracle over the represented values, at the sampled live columns.
    std::vector<std::vector<std::int32_t>> samples(static_cast<std::size_t>(batch));
    std::vector<std::vector<double>> reference(static_cast<std::size_t>(batch));
    for (std::int32_t b = 0; b < batch; ++b) {
        const Row& row = c.rows[static_cast<std::size_t>(b)];
        if (row.valid == 0) continue;
        auto& sample = samples[static_cast<std::size_t>(b)];
        sample       = sampled_columns(row, c.window);
        auto& ref    = reference[static_cast<std::size_t>(b)];
        ref.assign(sample.size() * q_column, 0.0);
        const auto cache_value = [&](const std::vector<std::uint16_t>& plane, int d, int head,
                                     int key) {
            const std::int32_t page = paging.page(row.table_row, key / kPage);
            return static_cast<double>(bf16_to_f32(plane[pool_index(page, head, key % kPage, d)]));
        };
        naive_dense_softmax_attention(
            kGeometry, static_cast<int>(sample.size()), row.context + row.valid,
            static_cast<double>(kScale),
            [&](int d, int head, int i) {
                const std::size_t column =
                    static_cast<std::size_t>(b) * width + sample[static_cast<std::size_t>(i)];
                return static_cast<double>(bf16_to_f32(q[column * q_column + head * kD + d]));
            },
            [&](int d, int head, int key) { return cache_value(expected_k, d, head, key); },
            [&](int d, int head, int key) { return cache_value(expected_v, d, head, key); },
            [&](int i, int key) {
                const std::int32_t p = row.context + sample[static_cast<std::size_t>(i)];
                return key <= p && key >= window_start(c.window, p);
            },
            [&](int d, int head, int i, double value) {
                ref[static_cast<std::size_t>(i) * q_column + head * kD + d] = value;
            },
            oracle_worker_count());
    }

    // Device state.
    std::vector<std::int32_t> valid(static_cast<std::size_t>(batch)),
        rows(static_cast<std::size_t>(batch));
    for (std::int32_t b = 0; b < batch; ++b) {
        valid[static_cast<std::size_t>(b)] = c.rows[static_cast<std::size_t>(b)].valid;
        rows[static_cast<std::size_t>(b)]  = c.rows[static_cast<std::size_t>(b)].table_row;
    }
    GuardedDeviceBuffer dq = upload(q), dk = upload(k), dv = upload(v);
    GuardedDeviceBuffer dpositions = upload(positions), dvalid = upload(valid),
                        drows    = upload(rows);
    GuardedDeviceBuffer dtables  = upload(paging.tables);
    GuardedDeviceBuffer dcache_k = upload(initial_k), dcache_v = upload(initial_v);
    GuardedDeviceBuffer dout    = upload(std::vector<std::uint16_t>(q_column * columns, kCanary));
    const std::int32_t physical = paging.physical;

    const std::size_t workspace_bytes = ops::causal_softmax_attention_workspace_capacity_bytes(
        kGeometry, KvCacheStorage::BFloat16, ops::CausalAttentionWindow{c.window}, envelope, batch,
        width, width, execution());
    GuardedDeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.data(), workspace_buffer.bytes()});

    Tensor tq(dq.data(), DType::BF16, {kD, kHq, width, batch});
    Tensor tk(dk.data(), DType::BF16, {kD, kHkv, width, batch});
    Tensor tv(dv.data(), DType::BF16, {kD, kHkv, width, batch});
    Tensor tpositions(dpositions.data(), DType::I32, {width, batch});
    Tensor tvalid(dvalid.data(), DType::I32, {batch});
    Tensor trows(drows.data(), DType::I32, {batch});
    Tensor tout(dout.data(), DType::BF16, {kD, kHq, width, batch});
    PagedKVBatchLayerView cache{};
    cache.k_pages      = Tensor(dcache_k.data(), DType::BF16, {kD, kPage, kHkv, physical});
    cache.v_pages      = Tensor(dcache_v.data(), DType::BF16, {kD, kPage, kHkv, physical});
    cache.block_tables = Tensor(dtables.data(), DType::I32, {paging.logical_pages, table_rows});
    cache.head_dim     = kD;
    cache.num_kv_heads = kHkv;
    cache.storage      = KvCacheStorage::BFloat16;
    const ops::CausalAttentionWindow window{c.window};

    const auto launch = [&](cudaStream_t stream) {
        if (c.entry == Entry::Append) {
            ops::causal_softmax_attention(tq, tk, tv, tpositions, c.masked ? tvalid : Tensor{},
                                          trows, kGeometry, kScale, window, cache, envelope,
                                          workspace, tout, execution(stream));
        } else {
            PagedKVLayerView single{};
            single.k_pages = cache.k_pages;
            single.v_pages = cache.v_pages;
            single.block_table =
                Tensor(static_cast<std::int32_t*>(dtables.data()) +
                           static_cast<std::size_t>(c.rows[0].table_row) * paging.logical_pages,
                       DType::I32, {paging.logical_pages});
            single.head_dim     = kD;
            single.num_kv_heads = kHkv;
            single.storage      = KvCacheStorage::BFloat16;
            Tensor q3(dq.data(), DType::BF16, {kD, kHq, width});
            Tensor p1(dpositions.data(), DType::I32, {width});
            Tensor out3(dout.data(), DType::BF16, {kD, kHq, width});
            ops::causal_softmax_attention_cached(q3, p1, kGeometry, kScale, window, single,
                                                 envelope, workspace, out3, execution(stream));
        }
    };
    launch(nullptr);
    cuda_synchronize();
    if (c.graph) {
        // The call is idempotent (it rewrites the same rows), so replaying the captured graph
        // twice must leave the same cache and output.
        cudaStream_t stream  = nullptr;
        cudaGraph_t graph    = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "graph stream");
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        launch(stream);
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        for (int replay = 0; replay < 2; ++replay)
            cuda_check(cudaGraphLaunch(exec, stream), "replay");
        cuda_check(cudaStreamSynchronize(stream), "graph sync");
        cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
        cuda_check(cudaGraphDestroy(graph), "destroy graph");
        cuda_check(cudaStreamDestroy(stream), "destroy stream");
    }

    int failures                         = 0;
    const std::vector<std::uint16_t> out = download<std::uint16_t>(dout, q_column * columns);
    for (std::int32_t b = 0; b < batch; ++b) {
        const Row& row              = c.rows[static_cast<std::size_t>(b)];
        const auto& sample          = samples[static_cast<std::size_t>(b)];
        const std::string row_label = label + " row " + std::to_string(b);
        // Every live output finite (the NaN poison reaches unsampled columns too), every inert
        // column exact BF16 zero.
        for (std::int32_t j = 0; j < width; ++j) {
            const std::size_t begin = (static_cast<std::size_t>(b) * width + j) * q_column;
            for (std::size_t e = 0; e < q_column; ++e) {
                const std::uint16_t bits = out[begin + e];
                const bool bad = j < row.valid ? !std::isfinite(bf16_to_f32(bits)) : bits != 0;
                if (bad) {
                    std::cerr << row_label << ": column " << j
                              << (j < row.valid ? " (live) is non-finite or unwritten"
                                                : " (inert) is not exact BF16 zero")
                              << " at head " << e / kD << " d " << e % kD << " (0x" << std::hex
                              << bits << std::dec << ")\n";
                    ++failures;
                    break;
                }
            }
        }
        if (sample.empty()) continue;
        std::vector<double> got(sample.size() * q_column);
        for (std::size_t i = 0; i < sample.size(); ++i) {
            const std::size_t begin = (static_cast<std::size_t>(b) * width + sample[i]) * q_column;
            for (std::size_t e = 0; e < q_column; ++e)
                got[i * q_column + e] = bf16_to_f32(out[begin + e]);
        }
        failures += verify_reduction(row_label + " vs FP64 oracle (" +
                                         std::to_string(sample.size()) + " sampled columns)",
                                     got, reference[static_cast<std::size_t>(b)], kCriterion);
    }
    failures += verify_bits(label + " cache K (appended rows bit-exact, every other row untouched)",
                            download<std::uint16_t>(dcache_k, pool_elements), expected_k);
    failures += verify_bits(label + " cache V (appended rows bit-exact, every other row untouched)",
                            download<std::uint16_t>(dcache_v, pool_elements), expected_v);
    failures += verify_bits(label + " q unchanged", download<std::uint16_t>(dq, q.size()), q);
    failures += verify_bits(label + " k unchanged", download<std::uint16_t>(dk, k.size()), k);
    failures += verify_bits(label + " v unchanged", download<std::uint16_t>(dv, v.size()), v);
    if (download<std::int32_t>(dpositions, positions.size()) != positions ||
        download<std::int32_t>(dvalid, valid.size()) != valid ||
        download<std::int32_t>(drows, rows.size()) != rows ||
        download<std::int32_t>(dtables, paging.tables.size()) != paging.tables) {
        std::cerr << label
                  << ": metadata (positions, valid columns, table rows or block tables) "
                     "was modified\n";
        ++failures;
    }
    for (const auto* buffer : {&dq, &dk, &dv, &dpositions, &dvalid, &drows, &dtables, &dcache_k,
                               &dcache_v, &dout, &workspace_buffer})
        failures += buffer->verify_guards(label + " device buffer");
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace capacity query (" << workspace_bytes
                  << " bytes) does not match the execution high-water mark ("
                  << workspace.peak_used() << " bytes, " << workspace.used() << " still in use)\n";
        ++failures;
    }
    return failures;
}

Case prompt(std::string name, std::uint32_t window, std::int32_t context, std::int32_t width,
            std::uint64_t seed) {
    return {std::move(name), window, width, {{context, width, 0}}, false, Entry::Append,
            false,           0,      seed};
}

Case decode(std::string name, std::uint32_t window, std::int32_t context, std::uint64_t seed,
            std::int32_t table_row = 0) {
    return {std::move(name), window, 1,   {{context, 1, table_row}}, false, Entry::Append,
            false,           0,      seed};
}

std::vector<Case> cases() {
    std::vector<Case> list;
    // --- prompt chunks, grouped route (W <= 256) ---
    list.push_back(prompt("prompt first chunk inside window", 64, 0, 37, 11));
    list.push_back(prompt("prompt chunk crossing window", 64, 40, 37, 12));
    list.push_back(prompt("prompt chunk wider than window", 64, 30, 200, 13));
    list.push_back(prompt("prompt chunk far past window", 64, 5000, 256, 14));
    list.push_back(prompt("prompt chunk at window edge", 2048, 2047, 16, 15));
    list.push_back(prompt("prompt chunk crossing window", 2048, 1900, 256, 16));
    list.push_back(prompt("prompt chunk past window", 2048, 6000, 256, 17));
    list.push_back(prompt("prompt short chunk", 2048, 3000, 5, 18));
    list.push_back(prompt("prompt first chunk", 0, 0, 256, 19));
    list.push_back(prompt("prompt chunk", 0, 3000, 100, 20));
    // --- prompt chunks, tiled route (W > 256) ---
    list.push_back(prompt("prompt tiled first chunk", 2048, 0, 512, 21));
    list.push_back(prompt("prompt tiled chunk crossing window", 2048, 1800, 512, 22));
    list.push_back(prompt("prompt tiled chunk past window", 2048, 5000, 300, 23));
    list.push_back(prompt("prompt tiled chunk past small window", 64, 1000, 257, 24));
    list.push_back(prompt("prompt tiled first chunk wider than window", 64, 0, 300, 25));
    list.push_back(prompt("prompt tiled first chunk", 0, 0, 512, 26));
    list.push_back(prompt("prompt tiled chunk", 0, 3000, 300, 27));
    // --- decode ---
    for (const std::int32_t context : {0, 100, 2046, 2047, 2048, 4000, 70000})
        list.push_back(decode("decode", 2048, context, 30 + static_cast<std::uint64_t>(context)));
    for (const std::int32_t context : {62, 63, 64, 1000})
        list.push_back(decode("decode", 64, context, 40 + static_cast<std::uint64_t>(context)));
    for (const std::int32_t context : {100, 2049, 40000})
        list.push_back(decode("decode", 0, context, 50 + static_cast<std::uint64_t>(context)));
    list.push_back(decode("decode in table row 5", 2048, 3000, 60, 5));
    // A wider envelope than the call needs: the plan must still cover the live row.
    Case wide_envelope         = decode("decode under a wider envelope", 2048, 3000, 61);
    wide_envelope.envelope_max = 100000;
    list.push_back(wide_envelope);
    Case wide_prompt         = prompt("prompt under a wider envelope", 2048, 2500, 64, 62);
    wide_prompt.envelope_max = 50000;
    list.push_back(wide_prompt);
    // --- batched verify (B = 2..8, W <= 16) ---
    list.push_back(
        {"verify", 2048, 16, {{2040, 16, 0}, {5000, 9, 1}}, true, Entry::Append, false, 0, 70});
    list.push_back({"verify",
                    64,
                    8,
                    {{10, 8, 0}, {60, 1, 1}, {200, 0, 2}, {1000, 5, 3}},
                    true,
                    Entry::Append,
                    false,
                    0,
                    71});
    list.push_back({"verify",
                    2048,
                    16,
                    {{0, 16, 0},
                     {100, 3, 1},
                     {2030, 16, 2},
                     {2048, 0, 3},
                     {3000, 7, 4},
                     {9000, 16, 5},
                     {40000, 12, 6},
                     {2047, 1, 7}},
                    true,
                    Entry::Append,
                    false,
                    0,
                    72});
    list.push_back({"verify",
                    0,
                    4,
                    {{500, 4, 2}, {3000, 4, 0}, {33000, 4, 1}},
                    false,
                    Entry::Append,
                    false,
                    0,
                    73});
    list.push_back({"verify",
                    64,
                    12,
                    {{63, 12, 0}, {64, 12, 1}, {130, 12, 2}, {7, 12, 3}, {900, 12, 4}},
                    false,
                    Entry::Append,
                    false,
                    0,
                    74});
    list.push_back({"batched decode",
                    2048,
                    1,
                    {{10, 1, 0},
                     {2047, 1, 1},
                     {2048, 1, 2},
                     {5000, 1, 3},
                     {64, 1, 4},
                     {70000, 1, 5},
                     {3000, 1, 6},
                     {2500, 1, 7}},
                    false,
                    Entry::Append,
                    false,
                    0,
                    75});
    // --- graph capture and replay at verify widths ---
    list.push_back({"verify",
                    2048,
                    16,
                    {{3000, 16, 0}, {2040, 11, 1}, {100, 0, 2}, {6000, 16, 3}},
                    true,
                    Entry::Append,
                    true,
                    0,
                    80});
    list.push_back({"decode", 2048, 1, {{9000, 1, 0}}, false, Entry::Append, true, 0, 81});
    list.push_back({"decode", 0, 1, {{9000, 1, 0}}, false, Entry::Append, true, 0, 82});
    // --- read-only entry ---
    list.push_back(
        {"read-only chunk", 2048, 300, {{3000, 300, 0}}, false, Entry::Cached, false, 0, 90});
    list.push_back(
        {"read-only verify", 2048, 8, {{1900, 8, 0}}, false, Entry::Cached, false, 0, 91});
    list.push_back({"read-only verify", 0, 8, {{1900, 8, 0}}, false, Entry::Cached, false, 0, 92});
    return list;
}

template <class Call>
int expect_refusal(const std::string& label, Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        std::cout << "PASS refuses " << label << '\n';
        return 0;
    }
    std::cout << "FAIL accepted " << label << '\n';
    return 1;
}

// Host-side contracts: the window's effect on workspace and launch shape, and refusals.
int run_contract_checks() {
    int failures        = 0;
    const auto capacity = [](std::uint32_t window, std::uint32_t min_keys, std::uint32_t max_keys,
                             std::int32_t batch, std::int32_t min_width, std::int32_t max_width) {
        return ops::causal_softmax_attention_workspace_capacity_bytes(
            kGeometry, KvCacheStorage::BFloat16, ops::CausalAttentionWindow{window},
            {min_keys, max_keys}, batch, min_width, max_width, execution());
    };
    // A sliding window bounds the partition by the window: past it, the capacity no longer grows
    // with the context, and it never exceeds the global layer's.
    for (const std::int32_t batch : {1, 2, 8}) {
        const std::int32_t max_width = batch == 1 ? 256 : 16;
        const std::size_t near       = capacity(2048, 1, 8192, batch, 1, max_width);
        const std::size_t far        = capacity(2048, 1, 262144, batch, 1, max_width);
        const std::size_t global     = capacity(0, 1, 262144, batch, 1, max_width);
        if (near != far || far > global) {
            std::cout << "FAIL workspace B=" << batch << " W<=" << max_width
                      << ": window 2048 at 8K keys " << near << " bytes, at 256K keys " << far
                      << " bytes, global at 256K keys " << global << " bytes (expected the window "
                      << "capacities equal and at most the global one)\n";
            ++failures;
        } else {
            std::cout << "PASS workspace B=" << batch << " W<=" << max_width << ": window 2048 "
                      << far << " bytes at any context, global " << global << " bytes at 256K\n";
        }
    }
    // A window changes neither the route nor the kernel count — except on sm_70
    // for [128,32,2], where the global call takes the volta-flash route (bit 18)
    // at flash-eligible widths while a sliding window stays on the BF16 route.
    // That fallback is the one legitimate difference: same base route, flash bit
    // cleared, and (by construction of the flash planner) a different node count.
    for (const std::int32_t width : {1, 4, 16, 17, 64, 65, 200, 300}) {
        const ops::CausalAttentionExecutionEnvelope envelope{static_cast<std::uint32_t>(width),
                                                             100000};
        const auto global = ops::causal_softmax_attention_launch_shape(
            kGeometry, KvCacheStorage::BFloat16, envelope, 1, width, execution());
        const auto windowed = ops::causal_softmax_attention_launch_shape(
            kGeometry, KvCacheStorage::BFloat16, ops::CausalAttentionWindow{2048}, envelope, 1,
            width, execution());
        if (!(global == windowed)) {
            constexpr std::uint32_t flash_bit = 1U << 18U;
            const bool flash_fallback =
                (global.route & flash_bit) != 0 && windowed.route == (global.route & ~flash_bit);
            if (!flash_fallback || width <= 64) {
                std::cout << "FAIL launch shape W=" << width << " differs with a window\n";
                ++failures;
            }
        }
    }
    const ops::CausalAttentionExecutionEnvelope envelope{1, 4096};
    failures += expect_refusal("a window on the [256,24,4] profile", [&] {
        (void)ops::causal_softmax_attention_workspace_capacity_bytes(
            {256, 24, 4}, KvCacheStorage::BFloat16, ops::CausalAttentionWindow{2048}, envelope, 1,
            1, 16, execution());
    });
    failures += expect_refusal("INT8-G64 storage on the [128,32,2] profile", [&] {
        (void)ops::causal_softmax_attention_workspace_capacity_bytes(
            kGeometry, KvCacheStorage::Int8Group64, envelope, 1, 1, 16, execution());
    });
    failures += expect_refusal("a window beyond the key domain", [&] {
        (void)ops::causal_softmax_attention_workspace_capacity_bytes(
            kGeometry, KvCacheStorage::BFloat16,
            ops::CausalAttentionWindow{ops::kCausalAttentionMaximumVisibleKeys + 1}, envelope, 1, 1,
            16, execution());
    });
    // Scale validation runs before any tensor is examined, so empty views reach it.
    GuardedDeviceBuffer scratch(256);
    const auto call_with_scale = [&](ops::AttentionHeadGeometry geometry, float scale) {
        WorkspaceArena none(DeviceSpan{scratch.data(), scratch.bytes()});
        Tensor empty;
        PagedKVBatchLayerView cache{};
        cache.storage = KvCacheStorage::BFloat16;
        ops::causal_softmax_attention(empty, empty, empty, empty, empty, empty, geometry, scale,
                                      cache, envelope, none, empty, execution());
    };
    failures += expect_refusal("scale 0 on the [128,32,2] profile",
                               [&] { call_with_scale(kGeometry, 0.0f); });
    failures += expect_refusal("a negative scale on the [128,32,2] profile",
                               [&] { call_with_scale(kGeometry, -kScale); });
    failures += expect_refusal("scale 3.87/sqrt(128) on the [256,24,4] profile",
                               [&] { call_with_scale({256, 24, 4}, kScale); });
    return failures;
}

// kv_cache_append for the D128 / Hkv = 2 BF16 cache: bit-exact rows, nothing else written.
int run_kv_cache_append_case() {
    const std::string label        = "kv_cache_append [128,2] bf16 T=70 at positions 60..129";
    constexpr std::int32_t kTokens = 70, kFirst = 60, kLogical = 4, kPhysical = 6;
    const std::vector<std::int32_t> table{4, 0, 5, 2}; // scrambled; pages 1 and 3 stay unused
    std::vector<std::int32_t> positions(kTokens);
    std::iota(positions.begin(), positions.end(), kFirst);
    Random random(7);
    const std::size_t pool = static_cast<std::size_t>(kPhysical) * kHkv * kPage * kD;
    std::vector<std::uint16_t> cache_k(pool, kNaN), cache_v(pool, kNaN);
    std::vector<std::uint16_t> k(static_cast<std::size_t>(kTokens) * kHkv * kD), v(k.size());
    for (auto& x : k) x = random.bf16(-1.0f, 1.0f);
    for (auto& x : v) x = random.bf16(-1.0f, 1.0f);
    std::vector<std::uint16_t> expected_k = cache_k, expected_v = cache_v;
    for (std::int32_t t = 0; t < kTokens; ++t) {
        const std::int32_t p = kFirst + t, page = table[static_cast<std::size_t>(p / kPage)];
        for (std::int32_t h = 0; h < kHkv; ++h)
            for (std::int32_t d = 0; d < kD; ++d) {
                const std::size_t src = (static_cast<std::size_t>(t) * kHkv + h) * kD + d;
                expected_k[pool_index(page, h, p % kPage, d)] = k[src];
                expected_v[pool_index(page, h, p % kPage, d)] = v[src];
            }
    }
    GuardedDeviceBuffer dk = upload(k), dv = upload(v), dp = upload(positions), dt = upload(table);
    GuardedDeviceBuffer dck = upload(cache_k), dcv = upload(cache_v);
    PagedKVLayerView cache{};
    cache.k_pages      = Tensor(dck.data(), DType::BF16, {kD, kPage, kHkv, kPhysical});
    cache.v_pages      = Tensor(dcv.data(), DType::BF16, {kD, kPage, kHkv, kPhysical});
    cache.block_table  = Tensor(dt.data(), DType::I32, {kLogical});
    cache.head_dim     = kD;
    cache.num_kv_heads = kHkv;
    cache.storage      = KvCacheStorage::BFloat16;
    ops::kv_cache_append(Tensor(dk.data(), DType::BF16, {kD, kHkv, kTokens}),
                         Tensor(dv.data(), DType::BF16, {kD, kHkv, kTokens}),
                         Tensor(dp.data(), DType::I32, {kTokens}), cache, nullptr);
    cuda_synchronize();
    int failures = verify_bits(label + " cache K", download<std::uint16_t>(dck, pool), expected_k);
    failures += verify_bits(label + " cache V", download<std::uint16_t>(dcv, pool), expected_v);
    for (const auto* buffer : {&dk, &dv, &dp, &dt, &dck, &dcv})
        failures += buffer->verify_guards(label + " device buffer");
    std::cout << (failures ? "FAIL " : "PASS ") << label << '\n';
    return failures;
}

// ---- k8i4 (INT8 keys G64 / packed INT4 values G32) on the [128,32,2] profile ----

std::uint16_t f32_to_f16(float value) {
    std::uint32_t x = 0;
    static_assert(sizeof(x) == sizeof(value));
    __builtin_memcpy(&x, &value, sizeof(x));
    const std::uint32_t sign = (x >> 31) & 1u;
    std::int32_t exp         = static_cast<std::int32_t>((x >> 23) & 0xffu) - 112;
    std::uint32_t mant       = x & 0x7fffffu;
    if (exp >= 31) return static_cast<std::uint16_t>((sign << 15) | 0x7c00u);
    if (exp <= 0) { // subnormal / zero: round to nearest even on the shifted mantissa
        mant |= 0x800000u;
        const int shift = 14 - exp;
        if (shift >= 25) return static_cast<std::uint16_t>(sign << 15);
        const std::uint32_t halfway = 1u << (shift - 1);
        std::uint32_t m = mant >> shift;
        if ((mant & ((halfway << 1) - 1)) > halfway || ((mant & ((halfway << 1) - 1)) == halfway && (m & 1u)))
            ++m;
        return static_cast<std::uint16_t>((sign << 15) | m);
    }
    const std::uint32_t halfway = 1u << 12;
    std::uint32_t m = mant >> 13;
    if ((mant & 0x1fffu) > halfway || ((mant & 0x1fffu) == halfway && (m & 1u))) ++m;
    if (m & 0x400u) { m = 0; ++exp; }
    return static_cast<std::uint16_t>((sign << 15) | (static_cast<std::uint32_t>(exp) << 10) | m);
}

float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign     = (h >> 15) & 1u;
    std::int32_t exp             = static_cast<std::int32_t>((h >> 10) & 0x1fu);
    std::uint32_t mant           = h & 0x3ffu;
    std::uint32_t x              = 0;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        exp = -14;
        while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
        mant &= 0x3ffu;
        x = (sign << 31) | (static_cast<std::uint32_t>(exp + 127) << 23) | (mant << 13);
    } else if (exp == 31) {
        x = (sign << 31) | (0xffu << 23) | (mant << 13);
    } else {
        x = (sign << 31) | (static_cast<std::uint32_t>(exp + 112) << 23) | (mant << 13);
    }
    float out = 0.0f;
    __builtin_memcpy(&out, &x, sizeof(out));
    return out;
}

// The normalized Sylvester H128 (its own inverse), in the append kernel's butterfly order so that
// an FP32 row reproduces the kernel's values exactly.
template <typename Real>
void hadamard_d128(Real* x) {
    for (const int span : {4, 8, 16, 32, 64, 1, 2}) {
        for (int d = 0; d < kD; ++d) {
            if (d & span) continue;
            const Real low = x[d], high = x[d + span];
            x[d]        = low + high;
            x[d + span] = low - high;
        }
    }
    const Real scale = static_cast<Real>(sizeof(Real) == 4 ? 0.08838834764831844f : 1.0 / std::sqrt(128.0));
    for (int d = 0; d < kD; ++d) x[d] *= scale;
}

// The host mirror of the k8i4 append kernel's quantization of one (position, head) row: plain keys,
// Hadamard-rotated values.
void quantize_k8i4_row(const std::uint16_t* krow, const std::uint16_t* vrow, std::int8_t* k_codes,
                       std::uint16_t* k_scales, std::uint8_t* v_codes, std::uint16_t* v_scales) {
    for (int g = 0; g < 2; ++g) { // keys: INT8, group 64
        float amax = 0.0f;
        for (int d = 64 * g; d < 64 * g + 64; ++d) amax = fmaxf(amax, fabsf(bf16_to_f32(krow[d])));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        k_scales[g]     = f32_to_f16(amax * (1.0f / 127.0f));
        for (int d = 64 * g; d < 64 * g + 64; ++d) {
            const int code = std::max(-127, std::min(127, static_cast<int>(nearbyintf(bf16_to_f32(krow[d]) * inv))));
            k_codes[d]     = static_cast<std::int8_t>(code);
        }
    }
    float rotated[kD];
    for (int d = 0; d < kD; ++d) rotated[d] = bf16_to_f32(vrow[d]);
    hadamard_d128(rotated);
    for (int g = 0; g < 4; ++g) { // values: packed INT4, group 32
        float amax = 0.0f;
        for (int d = 32 * g; d < 32 * g + 32; ++d) amax = fmaxf(amax, fabsf(rotated[d]));
        const float inv = amax > 0.0f ? 7.0f / amax : 0.0f;
        v_scales[g]     = f32_to_f16(amax * (1.0f / 7.0f));
        for (int d = 32 * g; d < 32 * g + 32; d += 2) {
            const int c0 = std::max(-7, std::min(7, static_cast<int>(nearbyintf(rotated[d] * inv))));
            const int c1 = std::max(-7, std::min(7, static_cast<int>(nearbyintf(rotated[d + 1] * inv))));
            v_codes[d / 2] = static_cast<std::uint8_t>((c0 & 0xF) | ((c1 & 0xF) << 4));
        }
    }
}

// The normalized Sylvester H128 in the rk4v4 append's butterfly order (span 1..64, then the
// single scale). Each arithmetic step is an explicit non-contracted round, matching the device
// kernel's __fadd_rn/__fmul_rn sequence.
inline float rk4_add(float a, float b) {
    volatile float r = a + b;
    return r;
}
inline float rk4_sub(float a, float b) {
    volatile float r = a - b;
    return r;
}
inline float rk4_mul(float a, float b) {
    volatile float r = a * b;
    return r;
}
inline float rk4_div(float a, float b) {
    volatile float r = a / b;
    return r;
}
inline float rk4_sqrt(float a) {
    volatile float r = std::sqrt(a);
    return r;
}

void hadamard_d128_rk4_host(float* x) {
    for (int span = 1; span <= 64; span <<= 1) {
        for (int d = 0; d < kD; ++d) {
            if (d & span) continue;
            const float low = x[d], high = x[d + span];
            x[d]            = rk4_add(low, high);
            x[d + span]     = rk4_sub(low, high);
        }
    }
    for (int d = 0; d < kD; ++d) x[d] = rk4_mul(x[d], 0.08838834764831844f);
}

int lloyd4_magnitude_host(float z) {
    const float a = fabsf(z);
    int m         = 0;
    m += a >= 0.25825f;
    m += a >= 0.52245f;
    m += a >= 0.79960f;
    m += a >= 1.09930f;
    m += a >= 1.43715f;
    m += a >= 1.84355f;
    m += a >= 2.40080f;
    return m;
}

int lloyd4_code_host(int index) {
    constexpr int codes[8] = {6, 18, 31, 44, 58, 75, 96, 127};
    return (index & 8) != 0 ? -codes[index & 7] : codes[index & 7];
}

// Host mirror of kv_cache_append_full_rk4v4_d128_kernel's quantization of one (position, head)
// row: normalized-H128 rotated Lloyd4 G64 keys and raw packed signed INT4 G32 values.
void quantize_rk4v4_row(const std::uint16_t* krow, const std::uint16_t* vrow, std::uint8_t* k_codes,
                        std::uint16_t* k_scales, std::uint8_t* v_codes, std::uint16_t* v_scales) {
    float rotated[kD];
    for (int d = 0; d < kD; ++d) rotated[d] = bf16_to_f32(krow[d]);
    hadamard_d128_rk4_host(rotated);
    for (int g = 0; g < 2; ++g) {
        float lane_x0[32], lane_x1[32], sum_sq_l[32];
        for (int l = 0; l < 32; ++l) {
            lane_x0[l]  = rotated[64 * g + l];
            lane_x1[l]  = rotated[64 * g + 32 + l];
            sum_sq_l[l] = rk4_add(rk4_mul(lane_x0[l], lane_x0[l]),
                                  rk4_mul(lane_x1[l], lane_x1[l]));
        }
        auto warp_sum = [](float (&vals)[32]) {
            for (int off = 16; off >= 1; off >>= 1) {
                float next[32];
                for (int l = 0; l < 32; ++l) next[l] = rk4_add(vals[l], vals[l ^ off]);
                for (int l = 0; l < 32; ++l) vals[l] = next[l];
            }
            return vals[0];
        };
        const float sum_sq = warp_sum(sum_sq_l);
        const float rms    = rk4_sqrt(rk4_mul(sum_sq, 1.0f / 64.0f));
        const float inv_rms = rms > 0.0f ? rk4_div(1.0f, rms) : 0.0f;
        int index0[32], index1[32];
        float code0[32], code1[32], xc_l[32], cc_l[32];
        for (int l = 0; l < 32; ++l) {
            const int z0 = lloyd4_magnitude_host(rk4_mul(lane_x0[l], inv_rms));
            const int z1 = lloyd4_magnitude_host(rk4_mul(lane_x1[l], inv_rms));
            index0[l] = (lane_x0[l] < 0.0f ? 8 : 0) | z0;
            index1[l] = (lane_x1[l] < 0.0f ? 8 : 0) | z1;
            code0[l]  = static_cast<float>(lloyd4_code_host(index0[l]));
            code1[l]  = static_cast<float>(lloyd4_code_host(index1[l]));
            xc_l[l] = rk4_add(rk4_mul(lane_x0[l], code0[l]), rk4_mul(lane_x1[l], code1[l]));
            cc_l[l] = rk4_add(rk4_mul(code0[l], code0[l]), rk4_mul(code1[l], code1[l]));
        }
        const float xc = warp_sum(xc_l);
        const float cc = warp_sum(cc_l);
        k_scales[g]    = f32_to_f16(rms > 0.0f ? rk4_div(xc, cc) : 0.0f);
        for (int l = 0; l < 32; ++l) {
            const int packed0 = g * 32 + (l >> 1);
            const int packed1 = packed0 + 16;
            if ((l & 1) == 0) {
                k_codes[packed0] = static_cast<std::uint8_t>((index0[l] & 0xF) |
                                                             ((index0[l + 1] & 0xF) << 4));
                k_codes[packed1] = static_cast<std::uint8_t>((index1[l] & 0xF) |
                                                             ((index1[l + 1] & 0xF) << 4));
            }
        }
    }
    for (int g = 0; g < 4; ++g) {
        float values[32], amax = 0.0f;
        for (int l = 0; l < 32; ++l) {
            values[l] = bf16_to_f32(vrow[32 * g + l]);
            amax      = fmaxf(amax, fabsf(values[l]));
        }
        const std::uint16_t scale = f32_to_f16(amax > 0.0f ? amax / 7.0f : 0.0f);
        const float represented   = f16_to_f32(scale);
        const float inv           = represented > 0.0f ? 1.0f / represented : 0.0f;
        v_scales[g]               = scale;
        for (int l = 0; l < 32; l += 2) {
            auto code_of = [&](float v) {
                if (inv == 0.0f) return 0;
                int c = static_cast<int>(nearbyintf(v * inv));
                return std::max(-7, std::min(7, c));
            };
            const int c0 = code_of(values[l]);
            const int c1 = code_of(values[l + 1]);
            v_codes[g * 16 + l / 2] =
                static_cast<std::uint8_t>((c0 & 0xF) | ((c1 & 0xF) << 4));
        }
    }
}

struct K8i4Case {
    std::string name;
    std::uint32_t window;
    std::int32_t width;
    std::vector<Row> rows;
    bool masked = false;
    Entry entry = Entry::Append;
    std::uint64_t seed = 1;
    bool near_tie = false;
    std::uint32_t reserved = 0;
    KvCacheStorage storage = KvCacheStorage::Int8KeyInt4Value;
};

int run_k8i4_case(const K8i4Case& c) {
    const bool rk4 = c.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
    const std::string label      = (rk4 ? "rk4v4 " : "k8i4 ") + c.name +
                              " window=" + (c.window ? std::to_string(c.window) : std::string("global")) +
                              " W=" + std::to_string(c.width) + (c.width > 256 ? " (tiled)" : " (grouped)") +
                              (c.entry == Entry::Cached ? " cached" : "");
    const auto batch             = static_cast<std::int32_t>(c.rows.size());
    const std::int32_t width     = c.width;
    std::vector<std::int32_t> positions(static_cast<std::size_t>(width) * batch);
    std::uint32_t max_visible = 0, min_visible = ~0u;
    std::int32_t table_rows = 1;
    for (std::int32_t b = 0; b < batch; ++b) {
        const Row& row = c.rows[static_cast<std::size_t>(b)];
        table_rows     = std::max(table_rows, row.table_row + 1);
        for (std::int32_t j = 0; j < width; ++j)
            positions[static_cast<std::size_t>(b) * width + j] =
                j < row.valid ? row.context + j : (row.valid ? row.context + row.valid - 1 : 0);
        if (row.valid > 0) {
            max_visible = std::max(max_visible, static_cast<std::uint32_t>(row.context + row.valid));
            min_visible = std::min(min_visible, static_cast<std::uint32_t>(row.context + row.valid));
        }
    }
    // Graph capture can reserve far more pages than the live row references.
    const ops::CausalAttentionExecutionEnvelope envelope{
        c.reserved ? 1U : min_visible, std::max(max_visible, c.reserved)};
    Paging paging;
    paging.table_rows    = table_rows;
    paging.logical_pages = static_cast<std::int32_t>((envelope.max_visible_keys + kPage - 1) / kPage);
    paging.tables.assign(static_cast<std::size_t>(table_rows) * paging.logical_pages, -1);
    std::vector<std::pair<std::int32_t, std::int32_t>> real;
    for (const Row& row : c.rows) {
        if (row.valid == 0) continue;
        const std::int32_t first = window_start(c.window, row.context) / kPage;
        const std::int32_t last  = (row.context + row.valid - 1) / kPage;
        for (std::int32_t page = first; page <= last; ++page) real.emplace_back(row.table_row, page);
    }
    paging.physical = static_cast<std::int32_t>(real.size()) + 1;
    paging.poison   = static_cast<std::int32_t>(real.size()) / 2;
    std::vector<std::int32_t> order(real.size());
    std::iota(order.begin(), order.end(), 0);
    Random scramble(c.seed ^ 0x5eedu);
    for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[scramble.next() % i]);
    for (auto& entry : paging.tables) entry = paging.poison;
    for (std::size_t i = 0; i < real.size(); ++i) {
        std::int32_t physical = order[i];
        if (physical >= paging.poison) ++physical;
        paging.tables[static_cast<std::size_t>(real[i].first) * paging.logical_pages + real[i].second] = physical;
    }
    const std::int32_t physical = paging.physical;
    // Planes, poisoned so any out-of-window read dequantizes to a huge finite error.
    const std::size_t k_row_bytes = static_cast<std::size_t>(rk4 ? kD / 2 : kD);
    const std::size_t k_plane   = static_cast<std::size_t>(physical) * kHkv * kPage * k_row_bytes;
    const std::size_t ks_plane  = static_cast<std::size_t>(physical) * kHkv * kPage * (kD / 64);
    const std::size_t v_plane   = static_cast<std::size_t>(physical) * kHkv * kPage * (kD / 2);
    const std::size_t vs_plane  = static_cast<std::size_t>(physical) * kHkv * kPage * (kD / 32);
    std::vector<std::uint8_t> exp_k(k_plane, rk4 ? 0x7fu : 127u);
    std::vector<std::uint16_t> exp_ks(ks_plane, 0x7bff);
    std::vector<std::uint8_t> exp_v(v_plane, 0xff);
    std::vector<std::uint16_t> exp_vs(vs_plane, 0x7bff);
    const auto k_off  = [&](std::int32_t page, std::int32_t head, std::int32_t pos) {
        return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + (pos % kPage)) * k_row_bytes;
    };
    const auto ks_off = [&](std::int32_t page, std::int32_t head, std::int32_t pos) {
        return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + (pos % kPage)) * (kD / 64);
    };
    const auto v_off  = [&](std::int32_t page, std::int32_t head, std::int32_t pos) {
        return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + (pos % kPage)) * (kD / 2);
    };
    const auto vs_off = [&](std::int32_t page, std::int32_t head, std::int32_t pos) {
        return ((static_cast<std::size_t>(page) * kHkv + head) * kPage + (pos % kPage)) * (kD / 32);
    };
    const auto put_row = [&](std::int32_t table_row, std::int32_t pos, const std::uint16_t* krow,
                             const std::uint16_t* vrow) {
        const std::int32_t page = paging.page(table_row, pos / kPage);
        for (std::int32_t h = 0; h < kHkv; ++h) {
            if (rk4) {
                quantize_rk4v4_row(krow + h * kD, vrow + h * kD, &exp_k[k_off(page, h, pos)],
                                   &exp_ks[ks_off(page, h, pos)], &exp_v[v_off(page, h, pos)],
                                   &exp_vs[vs_off(page, h, pos)]);
            } else {
                quantize_k8i4_row(krow + h * kD, vrow + h * kD,
                                  reinterpret_cast<std::int8_t*>(&exp_k[k_off(page, h, pos)]),
                                  &exp_ks[ks_off(page, h, pos)], &exp_v[v_off(page, h, pos)],
                                  &exp_vs[vs_off(page, h, pos)]);
            }
        }
    };
    // Live Q/K/V values.
    const std::size_t q_column = static_cast<std::size_t>(kD) * kHq, kv_column = static_cast<std::size_t>(kD) * kHkv;
    const std::size_t columns  = static_cast<std::size_t>(width) * batch;
    std::vector<std::uint16_t> q(q_column * columns), k(kv_column * columns), v(kv_column * columns);
    Random random(c.seed);
    for (auto& x : q) x = random.bf16(-kQkRange, kQkRange);
    for (auto& x : k) x = random.bf16(-kQkRange, kQkRange);
    for (auto& x : v) x = random.bf16(-kVRange, kVRange);
    // History rows (and, for the cached entry, the live columns' rows) into the expected planes.
    for (std::int32_t b = 0; b < batch; ++b) {
        const Row& row = c.rows[static_cast<std::size_t>(b)];
        if (row.valid == 0) continue;
        const std::int32_t hist_end = c.entry == Entry::Cached ? row.context + row.valid : row.context;
        std::uint16_t krow[kD * kHkv], vrow[kD * kHkv];
        for (std::int32_t p = window_start(c.window, row.context); p < hist_end; ++p) {
            for (auto& x : krow) x = random.bf16(-kQkRange, kQkRange);
            for (auto& x : vrow) x = random.bf16(-kVRange, kVRange);
            if (c.entry == Entry::Cached && p >= row.context) {
                const std::size_t src = (static_cast<std::size_t>(b) * width + (p - row.context)) * kv_column;
                std::copy(k.begin() + src, k.begin() + src + kv_column, krow);
                std::copy(v.begin() + src, v.begin() + src + kv_column, vrow);
            }
            put_row(row.table_row, p, krow, vrow);
        }
        if (c.entry == Entry::Append) {
            for (std::int32_t j = 0; j < row.valid; ++j) {
                const std::size_t src = (static_cast<std::size_t>(b) * width + j) * kv_column;
                put_row(row.table_row, row.context + j, k.data() + src, v.data() + src);
            }
        }
    }
    // Two keys with distinct FP16 scales but identical BF16-rounded elements.
    // Their opposing values expose loss of the score difference in the output.
    if (c.near_tie && !rk4) {
        std::fill(q.begin(), q.end(), f32_to_bf16(1.0f));
        const int page = paging.page(0, 0);
        for (int pos = 0; pos < 2; ++pos) {
            for (int h = 0; h < kHkv; ++h) {
                std::fill_n(&exp_k[k_off(page, h, pos)], kD, 64u);
                std::fill_n(&exp_ks[ks_off(page, h, pos)], 2,
                            f32_to_f16((1.0f + pos * (3.0f / 1024)) / 64));
                std::fill_n(&exp_v[v_off(page, h, pos)], kD / 2, pos ? 0x11 : 0xff);
                std::fill_n(&exp_vs[vs_off(page, h, pos)], 4, f32_to_f16(1.0f));
            }
        }
    }
    // rk4v4 rotates Q with the same normalized H128 as K in the attention kernel; mirror it here.
    std::vector<float> q_ref;
    if (rk4) {
        q_ref.resize(q.size());
        std::vector<float> row(kD);
        for (std::size_t col = 0; col < columns; ++col) {
            for (int h = 0; h < kHq; ++h) {
                const std::size_t base = col * q_column + static_cast<std::size_t>(h) * kD;
                for (int d = 0; d < kD; ++d) row[d] = bf16_to_f32(q[base + d]);
                hadamard_d128_rk4_host(row.data());
                for (int d = 0; d < kD; ++d)
                    q_ref[base + d] = bf16_to_f32(f32_to_bf16(row[d]));
            }
        }
    }
    // FP64 oracle over the dequantized expected planes at the sampled live columns.
    std::vector<std::vector<std::int32_t>> samples(static_cast<std::size_t>(batch));
    std::vector<std::vector<double>> reference(static_cast<std::size_t>(batch));
    for (std::int32_t b = 0; b < batch; ++b) {
        const Row& row = c.rows[static_cast<std::size_t>(b)];
        if (row.valid == 0) continue;
        auto& sample = samples[static_cast<std::size_t>(b)];
        sample       = sampled_columns(row, c.window);
        auto& ref    = reference[static_cast<std::size_t>(b)];
        ref.assign(sample.size() * q_column, 0.0);
        const auto kval = [&](int d, int head, int key) -> double {
            const std::int32_t page = paging.page(row.table_row, key / kPage);
            const float scale = f16_to_f32(exp_ks[ks_off(page, head, key) + d / 64]);
            if (rk4) {
                const std::uint8_t byte = exp_k[k_off(page, head, key) + d / 2];
                const int nib = (d & 1) ? (byte >> 4) : (byte & 0xF);
                return static_cast<double>(lloyd4_code_host(nib)) * static_cast<double>(scale);
            }
            const int code = static_cast<int>(static_cast<std::int8_t>(exp_k[k_off(page, head, key) + d]));
            return static_cast<double>(code) * static_cast<double>(scale);
        };
        const auto vval = [&](int d, int head, int key) -> double {
            const std::int32_t page = paging.page(row.table_row, key / kPage);
            const std::uint8_t byte = exp_v[v_off(page, head, key) + d / 2];
            const int nib = (d & 1) ? (byte >> 4) : (byte & 0xF);
            return static_cast<double>((nib ^ 8) - 8) *
                   static_cast<double>(f16_to_f32(exp_vs[vs_off(page, head, key) + d / 32]));
        };
        naive_dense_softmax_attention(
            kGeometry, static_cast<int>(sample.size()), row.context + row.valid,
            static_cast<double>(kScale),
            [&](int d, int head, int i) {
                const std::size_t column = static_cast<std::size_t>(b) * width + sample[static_cast<std::size_t>(i)];
                if (rk4) return static_cast<double>(q_ref[column * q_column + static_cast<std::size_t>(head) * kD + d]);
                return static_cast<double>(bf16_to_f32(q[column * q_column + head * kD + d]));
            },
            kval, vval,
            [&](int i, int key) {
                const std::int32_t p = row.context + sample[static_cast<std::size_t>(i)];
                return key <= p && key >= window_start(c.window, p);
            },
            [&](int d, int head, int i, double value) {
                ref[static_cast<std::size_t>(i) * q_column + head * kD + d] = value;
            },
            oracle_worker_count());
        // k8i4 values are stored rotated; rk4v4 values are raw and Q/K carry the rotation.
        if (!rk4) {
            for (std::size_t head = 0; head < ref.size(); head += kD) hadamard_d128(&ref[head]);
        }
    }
    std::vector<std::int32_t> valid(static_cast<std::size_t>(batch)), rows(static_cast<std::size_t>(batch));
    for (std::int32_t b = 0; b < batch; ++b) {
        valid[static_cast<std::size_t>(b)] = c.rows[static_cast<std::size_t>(b)].valid;
        rows[static_cast<std::size_t>(b)]  = c.rows[static_cast<std::size_t>(b)].table_row;
    }
    GuardedDeviceBuffer dq = upload(q), dk = upload(k), dv = upload(v);
    GuardedDeviceBuffer dpositions = upload(positions), dvalid = upload(valid), drows = upload(rows);
    GuardedDeviceBuffer dtables = upload(paging.tables);
    GuardedDeviceBuffer dck = upload(exp_k), dcks = upload(exp_ks), dcv = upload(exp_v), dcvs = upload(exp_vs);
    // The append entry overwrites the live rows with the same quantization: snapshot the landed
    // planes by comparing against exp_* after the call (exp_* already holds the live quantization).
    GuardedDeviceBuffer dout = upload(std::vector<std::uint16_t>(q_column * columns, kCanary));
    const std::size_t workspace_bytes = ops::causal_softmax_attention_workspace_capacity_bytes(
        kGeometry, c.storage, ops::CausalAttentionWindow{c.window}, envelope,
        batch, width, width, execution());
    GuardedDeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.data(), workspace_buffer.bytes()});
    Tensor tq(dq.data(), DType::BF16, {kD, kHq, width, batch});
    Tensor tk(dk.data(), DType::BF16, {kD, kHkv, width, batch});
    Tensor tv(dv.data(), DType::BF16, {kD, kHkv, width, batch});
    Tensor tpositions(dpositions.data(), DType::I32, {width, batch});
    Tensor tvalid(dvalid.data(), DType::I32, {batch});
    Tensor trows(drows.data(), DType::I32, {batch});
    Tensor tout(dout.data(), DType::BF16, {kD, kHq, width, batch});
    PagedKVBatchLayerView cache{};
    cache.k_pages       = Tensor(dck.data(), rk4 ? DType::U8 : DType::I8,
                                 {rk4 ? kD / 2 : kD, kPage, kHkv, physical});
    cache.v_pages       = Tensor(dcv.data(), DType::U8, {kD / 2, kPage, kHkv, physical});
    cache.k_scale_pages = Tensor(dcks.data(), DType::FP16, {kD / 64, kPage, kHkv, physical});
    cache.v_scale_pages = Tensor(dcvs.data(), DType::FP16, {kD / 32, kPage, kHkv, physical});
    cache.block_tables  = Tensor(dtables.data(), DType::I32, {paging.logical_pages, table_rows});
    cache.head_dim      = kD;
    cache.num_kv_heads  = kHkv;
    cache.storage       = c.storage;
    const ops::CausalAttentionWindow window{c.window};
    if (c.entry == Entry::Append) {
        ops::causal_softmax_attention(tq, tk, tv, tpositions, c.masked ? tvalid : Tensor{}, trows,
                                      kGeometry, kScale, window, cache, envelope, workspace, tout,
                                      execution());
    } else {
        PagedKVLayerView single{};
        single.k_pages       = cache.k_pages;
        single.v_pages       = cache.v_pages;
        single.k_scale_pages = cache.k_scale_pages;
        single.v_scale_pages = cache.v_scale_pages;
        single.block_table   = Tensor(static_cast<std::int32_t*>(dtables.data()) +
                                          static_cast<std::size_t>(c.rows[0].table_row) * paging.logical_pages,
                                      DType::I32, {paging.logical_pages});
        single.head_dim      = kD;
        single.num_kv_heads  = kHkv;
        single.storage       = c.storage;
        Tensor q3(dq.data(), DType::BF16, {kD, kHq, width});
        Tensor p1(dpositions.data(), DType::I32, {width});
        Tensor out3(dout.data(), DType::BF16, {kD, kHq, width});
        ops::causal_softmax_attention_cached(q3, p1, kGeometry, kScale, window, single, envelope,
                                             workspace, out3, execution());
    }
    cuda_synchronize();
    int failures                         = 0;
    const std::vector<std::uint16_t> out = download<std::uint16_t>(dout, q_column * columns);
    for (std::int32_t b = 0; b < batch; ++b) {
        const Row& row              = c.rows[static_cast<std::size_t>(b)];
        const auto& sample          = samples[static_cast<std::size_t>(b)];
        const std::string row_label = label + " row " + std::to_string(b);
        for (std::int32_t j = 0; j < width; ++j) {
            const std::size_t begin = (static_cast<std::size_t>(b) * width + j) * q_column;
            for (std::size_t e = 0; e < q_column; ++e) {
                const std::uint16_t bits = out[begin + e];
                const bool bad = j < row.valid ? !std::isfinite(bf16_to_f32(bits)) : bits != 0;
                if (bad) {
                    std::cerr << row_label << ": column " << j << " bad output at element " << e << '\n';
                    ++failures;
                    break;
                }
            }
        }
        if (sample.empty()) continue;
        std::vector<double> got(sample.size() * q_column);
        for (std::size_t i = 0; i < sample.size(); ++i) {
            const std::size_t begin = (static_cast<std::size_t>(b) * width + sample[i]) * q_column;
            for (std::size_t e = 0; e < q_column; ++e) got[i * q_column + e] = bf16_to_f32(out[begin + e]);
        }
        failures += verify_reduction(row_label + " vs FP64 oracle over dequantized planes", got,
                                     reference[static_cast<std::size_t>(b)], kK8i4Criterion);
    }
#if defined(NINFER_SM70)
    if (c.entry == Entry::Append && batch == 1 && width == 1 && c.window == 0 &&
        envelope.max_visible_keys <= 8192) {
        std::vector<std::uint16_t> gate(q_column);
        for (auto& g : gate) g = random.bf16(-8.f, 8.f);
        auto dg = upload(gate);
        Tensor tg(dg.data(), DType::BF16, {kD, kHq, 1, 1});
        ops::sigmoid_mul(tg, tout, execution().stream);
        cuda_synchronize();
        const auto separate = download<std::uint16_t>(dout, q_column);
        const auto run = [&](const Tensor& input_gate) {
            ops::gated_attention_decode(tq, tk, tv, input_gate, tpositions,
                                        c.masked ? tvalid : Tensor{}, trows, kScale, cache,
                                        envelope, workspace, tout, execution());
        };
        failures += expect_refusal("gate overlaps attention output", [&] { run(tout); });
        failures += expect_refusal("short gate", [&] { run(tg.slice(1, 0, kHq - 1)); });
        failures += expect_refusal("non-BF16 gate", [&] {
            run(Tensor(dg.data(), DType::FP16, {kD, kHq, 1, 1}));
        });
        run(tg);
        cuda_synchronize();
        const auto fused = download<std::uint16_t>(dout, q_column);
        if (fused != separate) {
            std::cerr << label << ": gating changed the represented attention result\n";
            ++failures;
        }
        if (c.rows[0].valid) {
            std::vector<double> got(q_column), ideal(q_column);
            for (std::size_t i = 0; i < q_column; ++i) {
                got[i] = bf16_to_f32(fused[i]);
                const double g = bf16_to_f32(gate[i]);
                const double rounded = bf16_to_f32(f32_to_bf16(static_cast<float>(reference[0][i])));
                ideal[i] = rounded / (1.0 + std::exp(-g));
            }
            failures += verify_reduction(label + " gated vs FP64", got, ideal, kK8i4Criterion);
        }
        if (c.masked) {
            auto empty = upload(std::vector<std::int32_t>{0});
            tvalid = Tensor(empty.data(), DType::I32, {1});
            run(tg);
            cuda_synchronize();
            if (download<std::uint16_t>(dout, q_column) != std::vector<std::uint16_t>(q_column, 0)) {
                std::cerr << label << ": masked gated attention did not zero output\n";
                ++failures;
            }
        }
    }
#endif
    const auto plane_equal = [&](const char* what, const auto& got, const auto& expected) {
        if (got.size() != expected.size()) { std::cerr << label << ": " << what << " size differs\n"; return 1; }
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i] != expected[i]) {
                std::cerr << label << ": " << what << " first mismatch at element " << i << '\n';
                return 1;
            }
        }
        return 0;
    };
    failures += plane_equal("cache K codes", download<std::uint8_t>(dck, exp_k.size()), exp_k);
    failures += plane_equal("cache K scales", download<std::uint16_t>(dcks, exp_ks.size()), exp_ks);
    failures += plane_equal("cache V codes", download<std::uint8_t>(dcv, exp_v.size()), exp_v);
    failures += plane_equal("cache V scales", download<std::uint16_t>(dcvs, exp_vs.size()), exp_vs);
    for (const auto* buffer : {&dq, &dk, &dv, &dpositions, &dvalid, &drows, &dtables, &dck, &dcks, &dcv,
                               &dcvs, &dout, &workspace_buffer})
        failures += buffer->verify_guards(label + " device buffer");
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace capacity query (" << workspace_bytes
                  << ") != high-water mark (" << workspace.peak_used() << ")\n";
        ++failures;
    }
    return failures;
}

int run_k8i4_list(const std::vector<K8i4Case>& cases) {
    int failures = 0;
    for (const auto& c : cases) {
        int f = 0;
        try {
            f = run_k8i4_case(c);
        } catch (const std::exception& error) {
            std::cerr << "k8i4 " << c.name << ": threw: " << error.what() << '\n';
            f = 1;
        }
        std::cout << (f ? "FAIL " : "PASS ")
                  << (c.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value ? "rk4v4 " : "k8i4 ")
                  << c.name << '\n';
        failures += f != 0;
    }
    return failures;
}

#if defined(NINFER_SM70)
// The opt-in FP16 tensor-core prompt route (NINFER_SM70_FLASH_D128=1, read once per process, so this
// is a run of its own): its gather, and the rotation back in its output conversion.
int run_k8i4_flash_cases() {
    using enum Entry;
    const std::vector<K8i4Case> cases = {
        {"flash first width", 0, 17, {{0, 17, 0}}, false, Append, 201},
        {"flash crossing page", 0, 37, {{100, 37, 0}}, false, Append, 202},
        {"flash masked", 0, 64, {{1000, 41, 1}}, true, Append, 203},
        {"flash W300 @2000", 0, 300, {{2000, 300, 0}}, false, Append, 204},
        {"flash cached W257 @1000", 0, 257, {{1000, 257, 0}}, false, Cached, 205},
        {"flash more than one query block", 0, 1100, {{500, 1100, 0}}, false, Append, 206},
    };
    int failures = 0;
    for (const K8i4Case& c : cases) {
        const auto visible = static_cast<std::uint32_t>(c.rows[0].context + c.rows[0].valid);
        const auto shape   = ops::causal_softmax_attention_launch_shape(
            kGeometry, KvCacheStorage::Int8KeyInt4Value, ops::CausalAttentionWindow{c.window},
            {visible, visible}, 1, c.width, execution());
        if (((shape.route >> 18U) & 1U) == 0) {
            std::cout << "FAIL k8i4 " << c.name << ": it does not take the flash route\n";
            ++failures;
        }
    }
    return failures + run_k8i4_list(cases);
}
#endif

int run_k8i4_cases() {
    int failures = 0;
    using enum Entry;
    const std::vector<K8i4Case> cases = {
#if defined(NINFER_SM70)
        {"verify crossing page", 0, 2, {{63, 2, 0}}, false, Cached, 124, false, 8192},
        {"verify crossing split", 0, 3, {{510, 3, 1}}, true, Append, 125, false, 8192},
        {"verify masked", 0, 4, {{1023, 2, 1}}, true, Append, 126, false, 8192},
        {"verify long", 0, 5, {{8187, 5, 0}}, false, Cached, 127, false, 8192},
        {"verify six", 0, 6, {{128, 6, 0}}, false, Cached, 128, false, 8192},
        {"verify seven", 0, 7, {{509, 7, 0}}, false, Cached, 129, false, 8192},
        {"verify eight masked", 0, 8, {{61, 5, 1}}, true, Append, 130, false, 8192},
        {"verify fallback", 0, 9, {{128, 9, 0}}, false, Cached, 131, false, 8192},
        {"small splits", 0, 1, {{256, 1, 1}}, true, Append, 121, false, 8192},
        {"medium splits", 0, 1, {{512, 1, 1}}, true, Append, 122, false, 8192},
        {"standard splits", 0, 1, {{1024, 1, 0}}, false, Cached, 123, false, 8192},
        {"short live row", 0, 1, {{6, 1, 1}}, true, Append, 118, false, 8192},
        {"partial page at replay", 0, 1, {{3737, 1, 1}}, true, Append, 119, false, 8192},
        {"cached split tail", 0, 1, {{4096, 1, 0}}, false, Cached, 120, false, 8192},
        {"cached near tie", 0, 1, {{1, 1, 0}}, false, Cached, 111, true},
#endif
        {"first key", 0, 1, {{0, 1, 0}}, true, Append, 112},
        {"page end", 0, 1, {{63, 1, 1}}, false, Append, 113},
        {"page crossing", 0, 1, {{64, 1, 0}}, false, Cached, 114},
        {"short reservation limit", 0, 1, {{8191, 1, 0}}, false, Append, 116},
        {"long reservation start", 0, 1, {{8192, 1, 0}}, false, Append, 117},
        {"uneven splits", 0, 1, {{8190, 1, 1}}, true, Append, 115},
        {"decode global @300", 0, 1, {{300, 1, 0}}, false, Append, 101},
        {"prompt global W37 @100 (grouped)", 0, 37, {{100, 37, 0}}, false, Append, 102},
        {"prompt global W300 @2000 (fa2)", 0, 300, {{2000, 300, 0}}, false, Append, 103},
        {"prompt global W300 masked @2000 (fa2)", 0, 300, {{2000, 137, 1}}, true, Append, 140},
        {"cached prompt global W512 @0 (fa2)", 0, 512, {{0, 512, 0}}, false, Cached, 141},
        {"prompt window64 W300 @5000 crossing (fa2)", 64, 300, {{5000, 300, 0}}, false, Append, 142},
        {"decode window64 @5000", 64, 1, {{5000, 1, 0}}, false, Append, 104},
        {"prompt window64 W200 @5000 crossing (grouped)", 64, 200, {{5000, 200, 0}}, false, Append, 105},
        {"prompt window2048 W300 @5000 (fa2)", 2048, 300, {{5000, 300, 0}}, false, Append, 106},
        {"cached verify window64 W8 @1900", 64, 8, {{1900, 8, 0}}, false, Cached, 107},
        {"cached prompt global W257 @1000 (fa2)", 0, 257, {{1000, 257, 0}}, false, Cached, 108},
        {"verify masked B2 W8 window2048",
         2048, 8, {{2040, 8, 0}, {5000, 5, 1}}, true, Append, 109},
        {"decode global @70000 (split)", 0, 1, {{70000, 1, 0}}, false, Append, 110},
        {"decode @0", 0, 1, {{0, 1, 0}}, true, Append, 301, false, 0,
         KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"verify W8 window64 @1900", 64, 8, {{1900, 8, 0}}, false, Cached, 302, false, 0,
         KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"verify masked B2 W8 window2048", 2048, 8, {{2040, 8, 0}, {5000, 5, 1}}, true,
         Append, 303, false, 0, KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"prompt W37 @100", 0, 37, {{100, 37, 0}}, false, Append, 304, false, 0,
         KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"prompt W300 @2000", 0, 300, {{2000, 300, 0}}, false, Append, 305, false, 0,
         KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"cached W512 @0", 0, 512, {{0, 512, 0}}, false, Cached, 306, false, 0,
         KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"window W300 @5000", 2048, 300, {{5000, 300, 0}}, false, Append, 307, false, 0,
         KvCacheStorage::RotatedLloyd4KeyInt4Value},
    };
    failures += run_k8i4_list(cases);
    // Workspace/launch-shape contracts: k8i4 shares the BF16 routes' partials; W <= 256 is the
    // BF16 route with bit 21 set (append + grouped + rotation/merge: 3 nodes), W > 256 is the
    // D128 k8i4 FA2 prompt route (Prompt low route bits | bit 21, append + prompt: 2 nodes,
    // in-kernel inverse Hadamard and no split workspace). rk4v4 uses the BF16 grouped/tiled
    // routes with bit 21: 3 nodes through grouped+merge at W <= 256, 2 nodes append+tiled at
    // W > 256 (Q/K rotate in-kernel, no output pass).
    const ops::CausalAttentionExecutionEnvelope envelope{1, 4096};
    for (const auto storage : {KvCacheStorage::Int8KeyInt4Value,
                               KvCacheStorage::RotatedLloyd4KeyInt4Value}) {
        for (const std::int32_t width : {1, 257}) {
            const auto bf16_ws = ops::causal_softmax_attention_workspace_capacity_bytes(
                kGeometry, KvCacheStorage::BFloat16, ops::CausalAttentionWindow{2048}, envelope, 1,
                width, width, execution());
            const auto quant_ws = ops::causal_softmax_attention_workspace_capacity_bytes(
                kGeometry, storage, ops::CausalAttentionWindow{2048}, envelope, 1, width, width,
                execution());
            const auto shape = ops::causal_softmax_attention_launch_shape(
                kGeometry, storage, ops::CausalAttentionWindow{2048}, envelope, 1, width, execution());
            const bool rk4  = storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
            const bool fa2  = !rk4 && width > 256;
            const std::uint32_t want_route = (fa2 ? 2U : 3U) | (1U << 21U);
            const std::uint32_t want_nodes = fa2 || (rk4 && width > 256) ? 2U : 3U;
            if (bf16_ws != quant_ws || shape.route != want_route ||
                shape.kernel_nodes != want_nodes) {
                std::cout << "FAIL " << (rk4 ? "rk4v4" : "k8i4") << " contracts W=" << width
                          << ": workspace bf16 " << bf16_ws << " quant " << quant_ws << ", route 0x"
                          << std::hex << shape.route << std::dec << " (want 0x" << std::hex
                          << want_route << std::dec << ") nodes " << shape.kernel_nodes
                          << " (want " << want_nodes << ")\n";
                ++failures;
            } else {
                std::cout << "PASS " << (rk4 ? "rk4v4" : "k8i4") << " contracts W=" << width
                          << " (" << quant_ws << " bytes, " << shape.kernel_nodes << " nodes)\n";
            }
        }
    }
    failures += expect_refusal("k8i4 storage on the [256,24,4] profile", [&] {
        (void)ops::causal_softmax_attention_workspace_capacity_bytes(
            {256, 24, 4}, KvCacheStorage::Int8KeyInt4Value, envelope, 1, 1, 16, execution());
    });
    return failures;
}

int run_all() {
    if (cuda_unavailable()) {
        std::cout << "SKIP ninfer_softmax_attention_glimmer_test: no CUDA device\n";
        return 77;
    }
    int failed_cases = 0;
    failed_cases += run_contract_checks() != 0;
    failed_cases += run_kv_cache_append_case() != 0;
    failed_cases += run_k8i4_cases() != 0;
    for (const Case& c : cases()) {
        int failures = 0;
        try {
            failures = run_case(c);
        } catch (const std::exception& error) {
            std::cerr << describe(c) << ": threw: " << error.what() << '\n';
            failures = 1;
        }
        std::cout << (failures ? "FAIL " : "PASS ") << describe(c) << '\n';
        failed_cases += failures != 0;
    }
    std::cout << (failed_cases == 0 ? "softmax_attention [128,32,2]: PASS\n"
                                    : "softmax_attention [128,32,2]: FAIL (" +
                                          std::to_string(failed_cases) + " failing checks)\n");
    return failed_cases == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
#if defined(NINFER_SM70)
        if (argc == 2 && std::string(argv[1]) == "--k8i4-flash") {
            if (cuda_unavailable()) { return 77; }
            return run_k8i4_flash_cases() == 0 ? 0 : 1;
        }
#endif
        if (argc != 1) { throw std::invalid_argument("unknown argument"); }
        return run_all();
    } catch (const std::exception& error) {
        std::cerr << "ninfer_softmax_attention_glimmer_test threw: " << error.what() << '\n';
        return 1;
    }
}
