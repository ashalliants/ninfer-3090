// causal_gqa.cpp — tests the [D=128, Hq=48, Hkv=8] causal GQA attention Op for Nanbeige.
//
// Self-contained: it builds a BF16 paged cache directly on the device (identity block table) and
// checks both the append path (causal_gqa_attention) and the read-only cached path
// (causal_gqa_attention_cached) against the independent FP64 oracle in oracle.h.
//
// The kernel is templated over head_dim, so this also exercises the Tiled64 prefill path that the
// D256 test suite never reaches (heads=48 is always Tiled64, never Tiled128).

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHeadDim = 128;
constexpr std::int32_t kQHeads  = 48;
constexpr std::int32_t kKvHeads = 8;
constexpr float kAttentionScale = 1.0f / std::sqrt(128.0f);  // 1/sqrt(128) == 0.08838835f

inline ops::AttentionHeadGeometry geometry() { return {kHeadDim, kQHeads, kKvHeads}; }

DeviceExecutionView test_execution(cudaStream_t stream = nullptr) {
    static const std::int32_t multiprocessor_count = [] {
        int device = 0;
        int count  = 0;
        cuda_check(cudaGetDevice(&device), "cudaGetDevice");
        cuda_check(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device),
                   "cudaDeviceGetAttribute");
        return static_cast<std::int32_t>(count);
    }();
    return {stream, multiprocessor_count};
}

// Physical page layout is C-order A[page][head][offset][d] (d fastest), matching paged_index in
// causal_cache.cpp: index = d + head_dim * (offset + page_size * (head + kv_heads * page)).
// The block table is the identity, so physical page == logical page == key / page_size.
inline std::size_t paged_plane_index(std::int32_t d, std::int32_t kv_head, std::int32_t key) {
    const std::size_t page = static_cast<std::size_t>(key) / kPagedKVPageSize;
    const std::size_t off  = static_cast<std::size_t>(key) % kPagedKVPageSize;
    return static_cast<std::size_t>(d) + static_cast<std::size_t>(kHeadDim) *
               (off + static_cast<std::size_t>(kPagedKVPageSize) *
                       (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(kKvHeads) * page));
}

// Q layout the kernel expects (causal_q_index): d fastest, then head, then token.
// index = d + head_dim * (head + q_heads * token)
inline std::size_t q_index(std::int32_t d, std::int32_t head, std::int32_t token) {
    return static_cast<std::size_t>(d) + static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(head) + static_cast<std::size_t>(kQHeads) * token);
}

// Appended K/V layout the kernel expects (causal_new_index): d fastest, then kv_head, then token.
// index = d + head_dim * (head + kv_heads * token)
inline std::size_t kv_new_index(std::int32_t d, std::int32_t head, std::int32_t token) {
    return static_cast<std::size_t>(d) + static_cast<std::size_t>(kHeadDim) *
               (static_cast<std::size_t>(head) + static_cast<std::size_t>(kKvHeads) * token);
}

// Build a paged cache with `capacity` keys (a multiple of the page size) and an identity block
// table. Returns the host K/V bit buffers (for the oracle), the device buffers (for the Op), and
// the PagedKVLayerView.
struct CacheBuild {
    std::vector<std::uint16_t> k_bits;
    std::vector<std::uint16_t> v_bits;
    GuardedDeviceBuffer dk;
    GuardedDeviceBuffer dv;
    GuardedDeviceBuffer dtable;
    PagedKVLayerView view;

    // GuardedDeviceBuffer has no default constructor (it allocates a device buffer), so the cache
    // struct must be constructed with the plane sizes up front.
    explicit CacheBuild(std::size_t plane_elems, std::int32_t logical_pages)
        : dk(plane_elems * sizeof(std::uint16_t)),
          dv(plane_elems * sizeof(std::uint16_t)),
          dtable(static_cast<std::size_t>(logical_pages) * sizeof(std::int32_t)) {}
};

CacheBuild build_cache(std::int32_t capacity, std::uint32_t seed) {
    const std::int32_t logical_pages  = capacity / kPagedKVPageSize;
    const std::int32_t physical_pages = logical_pages;  // identity mapping
    const std::size_t plane_elems = static_cast<std::size_t>(kHeadDim) * kPagedKVPageSize *
                                    static_cast<std::size_t>(kKvHeads) * physical_pages;

    std::vector<float> k_host(plane_elems);
    std::vector<float> v_host(plane_elems);
    fill_uniform(k_host, seed, -0.25f, 0.25f);
    fill_uniform(v_host, seed + 1u, -0.25f, 0.25f);
    round_to_bf16(k_host);
    round_to_bf16(v_host);

    CacheBuild cache(plane_elems, logical_pages);
    cache.k_bits.resize(plane_elems);
    cache.v_bits.resize(plane_elems);
    for (std::size_t i = 0; i < plane_elems; ++i) {
        cache.k_bits[i] = f32_to_bf16(k_host[i]);
        cache.v_bits[i] = f32_to_bf16(v_host[i]);
    }

    cache.dk = GuardedDeviceBuffer(plane_elems * sizeof(std::uint16_t));
    cache.dv = GuardedDeviceBuffer(plane_elems * sizeof(std::uint16_t));
    cache.dk.copy_from_host(cache.k_bits.data(), plane_elems * sizeof(std::uint16_t));
    cache.dv.copy_from_host(cache.v_bits.data(), plane_elems * sizeof(std::uint16_t));

    std::vector<std::int32_t> block_table(logical_pages);
    for (std::int32_t i = 0; i < logical_pages; ++i) block_table[i] = i;
    cache.dtable = GuardedDeviceBuffer(logical_pages * sizeof(std::int32_t));
    cache.dtable.copy_from_host(block_table.data(), logical_pages * sizeof(std::int32_t));

    cache.view = PagedKVLayerView{
        Tensor(cache.dk.data(), DType::BF16, {kHeadDim, kPagedKVPageSize, kKvHeads, physical_pages}),
        Tensor(cache.dv.data(), DType::BF16, {kHeadDim, kPagedKVPageSize, kKvHeads, physical_pages}),
        Tensor{}, Tensor{},
        Tensor(cache.dtable.data(), DType::I32, {logical_pages}),
        kHeadDim, kKvHeads, KvCacheStorage::BFloat16};
    return cache;
}

// --- cached path (read-only) ----------------------------------------------------------

// T query tokens at positions [0, T-1] over a cache of N keys (a multiple of the page size, N >= T).
int run_cached_case(std::int32_t T, std::int32_t N) {
    CacheBuild cache = build_cache(N, 1000u);

    // Q: [head_dim, q_heads, T]
    const std::size_t q_elems = static_cast<std::size_t>(kHeadDim) * static_cast<std::size_t>(kQHeads) *
                                static_cast<std::size_t>(T);
    std::vector<float> q(q_elems);
    fill_uniform(q, 2000u, -0.25f, 0.25f);
    round_to_bf16(q);

    // positions: [0, 1, ..., T-1]
    std::vector<std::int32_t> positions(T);
    for (std::int32_t i = 0; i < T; ++i) positions[i] = i;

    // Query i at position i sees keys [0, i], so the visible-key interval is [1, T].
    const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(T)};

    // Reference (FP64 oracle). key_tokens == N (the cache capacity); the visible callback masks
    // keys beyond the query position.
    std::vector<double> reference(q_elems, 0.0);
    naive_dense_softmax_attention(
        geometry(), T, N, kAttentionScale,
        [&](std::int32_t d, std::int32_t qh, std::int32_t query) -> double {
            return static_cast<double>(q[q_index(d, qh, query)]);
        },
        [&](std::int32_t d, std::int32_t kvh, std::int32_t key) -> double {
            return static_cast<double>(bf16_to_f32(cache.k_bits[paged_plane_index(d, kvh, key)]));
        },
        [&](std::int32_t d, std::int32_t kvh, std::int32_t key) -> double {
            return static_cast<double>(bf16_to_f32(cache.v_bits[paged_plane_index(d, kvh, key)]));
        },
        [&](std::int32_t query, std::int32_t key) -> bool { return key <= query; },
        [&](std::int32_t d, std::int32_t qh, std::int32_t query, double value) {
            reference[q_index(d, qh, query)] = value;
        },
        oracle_worker_count());

    // Device buffers.
    std::vector<std::uint16_t> q_bits(q_elems);
    for (std::size_t i = 0; i < q_elems; ++i) q_bits[i] = f32_to_bf16(q[i]);
    GuardedDeviceBuffer dq(q_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dp(positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer dout(q_bits.size() * sizeof(std::uint16_t));
    dq.copy_from_host(q_bits.data(), q_bits.size() * sizeof(std::uint16_t));
    dp.copy_from_host(positions.data(), positions.size() * sizeof(std::int32_t));

    Tensor tq(dq.data(), DType::BF16, {kHeadDim, kQHeads, T});
    Tensor tp(dp.data(), DType::I32, {T});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, kQHeads, T});

    const std::size_t workspace_bytes = ops::causal_gqa_attention_workspace_capacity_bytes(
        geometry(), KvCacheStorage::BFloat16, envelope, 1, T, T, test_execution());
    GuardedDeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.data(), workspace_buffer.bytes()});

    ops::causal_gqa_attention_cached(tq, tp, geometry(), kAttentionScale, cache.view, envelope,
                                     workspace, tout, test_execution());
    cuda_synchronize();

    const std::vector<double> actual = from_device_bf16(dout.data(), q_elems);
    PointwiseCriterion criterion{1.0e-2, 1.0e-2};
    int failures = verify_pointwise("causal_gqa_attention_cached", actual, reference, criterion);
    failures += dout.verify_guards("causal_gqa_attention_cached output");
    failures += workspace_buffer.verify_guards("causal_gqa_attention_cached workspace");
    return failures;
}

// --- append path ----------------------------------------------------------------------

// T new tokens at sequential positions [base, base+T) after `base` cached keys.
int run_append_case(std::int32_t T, std::int32_t base) {
    const std::int32_t total = base + T;  // keys visible to the last query
    // The cache must hold the last appended key (position total-1, page (total-1)/page_size);
    // capacity is rounded up to a page multiple.
    const std::int32_t capacity = (total + kPagedKVPageSize - 1) / kPagedKVPageSize * kPagedKVPageSize;

    CacheBuild cache = build_cache(capacity, 3000u);

    // Q: [head_dim, q_heads, T]
    const std::size_t q_elems = static_cast<std::size_t>(kHeadDim) * static_cast<std::size_t>(kQHeads) *
                                static_cast<std::size_t>(T);
    std::vector<float> q(q_elems);
    fill_uniform(q, 4000u, -0.25f, 0.25f);
    round_to_bf16(q);

    // K/V for the appended tokens: [head_dim, kv_heads, T]
    const std::size_t kv_elems = static_cast<std::size_t>(kHeadDim) * static_cast<std::size_t>(kKvHeads) *
                                 static_cast<std::size_t>(T);
    std::vector<float> k(kv_elems);
    std::vector<float> v(kv_elems);
    fill_uniform(k, 5000u, -0.25f, 0.25f);
    fill_uniform(v, 6000u, -0.25f, 0.25f);
    round_to_bf16(k);
    round_to_bf16(v);

    // positions: [base, base+1, ..., base+T-1]
    std::vector<std::int32_t> positions(T);
    for (std::int32_t i = 0; i < T; ++i) positions[i] = base + i;

    // Query i at position base+i sees keys [0, base+i], so the visible-key interval is [base+1, total].
    const ops::CausalAttentionExecutionEnvelope envelope{static_cast<std::uint32_t>(base + 1),
                                                         static_cast<std::uint32_t>(total)};

    // Reference (FP64 oracle). Keys [0, base) come from the cache random data; keys [base, base+T)
    // are the appended k/v.
    std::vector<double> reference(q_elems, 0.0);
    naive_dense_softmax_attention(
        geometry(), T, total, kAttentionScale,
        [&](std::int32_t d, std::int32_t qh, std::int32_t query) -> double {
            return static_cast<double>(q[q_index(d, qh, query)]);
        },
        [&](std::int32_t d, std::int32_t kvh, std::int32_t key) -> double {
            if (key < base) {
                return static_cast<double>(bf16_to_f32(cache.k_bits[paged_plane_index(d, kvh, key)]));
            }
            const std::int32_t t = key - base;
            return static_cast<double>(k[kv_new_index(d, kvh, t)]);
        },
        [&](std::int32_t d, std::int32_t kvh, std::int32_t key) -> double {
            if (key < base) {
                return static_cast<double>(bf16_to_f32(cache.v_bits[paged_plane_index(d, kvh, key)]));
            }
            const std::int32_t t = key - base;
            return static_cast<double>(v[kv_new_index(d, kvh, t)]);
        },
        [&](std::int32_t query, std::int32_t key) -> bool { return key <= base + query; },
        [&](std::int32_t d, std::int32_t qh, std::int32_t query, double value) {
            reference[q_index(d, qh, query)] = value;
        },
        oracle_worker_count());

    // Device buffers.
    std::vector<std::uint16_t> q_bits(q_elems);
    std::vector<std::uint16_t> k_bits(kv_elems);
    std::vector<std::uint16_t> v_bits(kv_elems);
    for (std::size_t i = 0; i < q_elems; ++i) q_bits[i] = f32_to_bf16(q[i]);
    for (std::size_t i = 0; i < kv_elems; ++i) {
        k_bits[i] = f32_to_bf16(k[i]);
        v_bits[i] = f32_to_bf16(v[i]);
    }
    GuardedDeviceBuffer dq(q_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dk(k_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dv(v_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dp(positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer dtable_row(sizeof(std::int32_t));
    GuardedDeviceBuffer dout(q_bits.size() * sizeof(std::uint16_t));
    dq.copy_from_host(q_bits.data(), q_bits.size() * sizeof(std::uint16_t));
    dk.copy_from_host(k_bits.data(), k_bits.size() * sizeof(std::uint16_t));
    dv.copy_from_host(v_bits.data(), v_bits.size() * sizeof(std::uint16_t));
    dp.copy_from_host(positions.data(), positions.size() * sizeof(std::int32_t));
    const std::int32_t table_row = 0;
    dtable_row.copy_from_host(&table_row, sizeof(table_row));

    Tensor tq(dq.data(), DType::BF16, {kHeadDim, kQHeads, T});
    Tensor tk(dk.data(), DType::BF16, {kHeadDim, kKvHeads, T});
    Tensor tv(dv.data(), DType::BF16, {kHeadDim, kKvHeads, T});
    Tensor tp(dp.data(), DType::I32, {T});
    Tensor ttable_row(dtable_row.data(), DType::I32, {1});
    Tensor tout(dout.data(), DType::BF16, {kHeadDim, kQHeads, T});

    const std::size_t workspace_bytes = ops::causal_gqa_attention_workspace_capacity_bytes(
        geometry(), KvCacheStorage::BFloat16, envelope, 1, T, T, test_execution());
    GuardedDeviceBuffer workspace_buffer(std::max<std::size_t>(workspace_bytes, 256));
    WorkspaceArena workspace(DeviceSpan{workspace_buffer.data(), workspace_buffer.bytes()});

    const PagedKVBatchLayerView batch_view = single_row_paged_kv_batch_view(cache.view);
    ops::causal_gqa_attention(tq, tk, tv, tp, Tensor{}, ttable_row, geometry(), kAttentionScale,
                              batch_view, envelope, workspace, tout, test_execution());
    cuda_synchronize();

    const std::vector<double> actual = from_device_bf16(dout.data(), q_elems);
    PointwiseCriterion criterion{1.0e-2, 1.0e-2};
    int failures = verify_pointwise("causal_gqa_attention", actual, reference, criterion);
    failures += dout.verify_guards("causal_gqa_attention output");
    failures += workspace_buffer.verify_guards("causal_gqa_attention workspace");
    return failures;
}

// Workspace sizing must cover tiled widths above the grouped-prefill cap (256): an
// interval starting above the cap used to size to 0, so a max_context=1024 program
// allocated no attention scratch (NB-003).
int run_workspace_capacity_case() {
    const ops::CausalAttentionExecutionEnvelope envelope{1, 1024};
    const std::size_t tiled = ops::causal_gqa_attention_workspace_capacity_bytes(
        geometry(), KvCacheStorage::BFloat16, envelope, 1, 1024, 1024, test_execution());
    const std::size_t interval = ops::causal_gqa_attention_workspace_capacity_bytes(
        geometry(), KvCacheStorage::BFloat16, envelope, 1, 1, 1024, test_execution());
    int failures = 0;
    if (tiled == 0) {
        std::cerr << "causal_gqa workspace: width 1024 sized to 0\n";
        ++failures;
    }
    if (interval < tiled) {
        std::cerr << "causal_gqa workspace: interval [1,1024] smaller than width 1024\n";
        ++failures;
    }
    return failures;
}

}  // namespace

int main() {
    if (cuda_unavailable()) {
        std::cerr << "no CUDA device\n";
        return 1;
    }
    int failures = 0;
    failures += run_workspace_capacity_case();
    failures += run_cached_case(8, 256);
    failures += run_append_case(8, 128);
    // W > 256 takes the tiled kernels and the full-width append, which derive every position from
    // the first one (the Op's sequential-position contract); the base is not a page multiple.
    failures += run_cached_case(300, 320);
    failures += run_append_case(300, 100);
    if (failures == 0) {
        std::cout << "causal_gqa: all cases passed\n";
    } else {
        std::cerr << "causal_gqa: " << failures << " failure(s)\n";
    }
    return failures != 0 ? 1 : 0;
}
