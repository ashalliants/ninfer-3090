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
#include <cstring>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_fp16.h>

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
    std::vector<std::int8_t> k_codes_host;
    std::vector<std::int8_t> v_codes_host;
    std::vector<std::uint16_t> k_scales_host;
    std::vector<std::uint16_t> v_scales_host;
    GuardedDeviceBuffer dk;
    GuardedDeviceBuffer dv;
    GuardedDeviceBuffer dks;
    GuardedDeviceBuffer dvs;
    GuardedDeviceBuffer dtable;
    PagedKVLayerView view;

    // GuardedDeviceBuffer has no default constructor (it allocates a device buffer), so the cache
    // struct must be constructed with the plane sizes up front.
    CacheBuild(std::size_t code_bytes, std::size_t scale_bytes, std::int32_t logical_pages)
        : dk(code_bytes),
          dv(code_bytes),
          dks(std::max<std::size_t>(scale_bytes, 64)),
          dvs(std::max<std::size_t>(scale_bytes, 64)),
          dtable(static_cast<std::size_t>(logical_pages) * sizeof(std::int32_t)) {}
};

// Host mirror of the Int8Group64 append quantizer: per 128-wide vector, two group-64 amax
// scales. Writes codes/scales and replaces `values` (one vector of 128) with the dequantized
// BF16-rounded values the kernel will read back.
inline void host_quantize_vector(const float* src, std::int8_t* codes, std::uint16_t* scales,
                                 float* dequantized) {
    for (int g = 0; g < 2; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(src[g * 64 + j]));
        const float scale = __half2float(__float2half(amax * (1.0f / 127.0f)));
        const float inv   = amax > 0.0f ? 127.0f / amax : 0.0f;
        const __half stored = __float2half(amax * (1.0f / 127.0f));
        std::memcpy(&scales[g], &stored, sizeof(stored));
        for (int j = 0; j < 64; ++j) {
            const int code = std::max(-127, std::min(127, static_cast<int>(std::rint(src[g * 64 + j] * inv))));
            codes[g * 64 + j] = static_cast<std::int8_t>(code);
            dequantized[g * 64 + j] = bf16_to_f32(f32_to_bf16(static_cast<float>(code) * scale));
        }
    }
}

CacheBuild build_cache(std::int32_t capacity, std::uint32_t seed,
                         KvCacheStorage storage = KvCacheStorage::BFloat16) {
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

    const bool quant = storage == KvCacheStorage::Int8Group64;
    const std::size_t code_bytes  = quant ? plane_elems : plane_elems * sizeof(std::uint16_t);
    const std::size_t scale_bytes = quant ? (plane_elems / 64) * sizeof(std::uint16_t) : 0;
    CacheBuild cache(code_bytes, scale_bytes, logical_pages);
    cache.k_bits.resize(plane_elems);
    cache.v_bits.resize(plane_elems);
    if (quant) {
        std::vector<std::int8_t> k_codes(plane_elems), v_codes(plane_elems);
        std::vector<std::uint16_t> k_scales(plane_elems / 64), v_scales(plane_elems / 64);
        const std::size_t vecs = plane_elems / kHeadDim;
        for (std::size_t vec = 0; vec < vecs; ++vec) {
            const std::size_t base = vec * kHeadDim;
            host_quantize_vector(&k_host[base], &k_codes[base], &k_scales[vec * 2], &k_host[base]);
            host_quantize_vector(&v_host[base], &v_codes[base], &v_scales[vec * 2], &v_host[base]);
        }
        for (std::size_t i = 0; i < plane_elems; ++i) {
            cache.k_bits[i] = f32_to_bf16(k_host[i]);
            cache.v_bits[i] = f32_to_bf16(v_host[i]);
        }
        cache.k_codes_host = k_codes; cache.v_codes_host = v_codes;
        cache.k_scales_host = k_scales; cache.v_scales_host = v_scales;
        cache.dk.copy_from_host(k_codes.data(), code_bytes);
        cache.dv.copy_from_host(v_codes.data(), code_bytes);
        cache.dks.copy_from_host(k_scales.data(), scale_bytes);
        cache.dvs.copy_from_host(v_scales.data(), scale_bytes);
    } else {
        for (std::size_t i = 0; i < plane_elems; ++i) {
            cache.k_bits[i] = f32_to_bf16(k_host[i]);
            cache.v_bits[i] = f32_to_bf16(v_host[i]);
        }
        cache.dk.copy_from_host(cache.k_bits.data(), code_bytes);
        cache.dv.copy_from_host(cache.v_bits.data(), code_bytes);
    }

    std::vector<std::int32_t> block_table(logical_pages);
    for (std::int32_t i = 0; i < logical_pages; ++i) block_table[i] = i;
    cache.dtable = GuardedDeviceBuffer(logical_pages * sizeof(std::int32_t));
    cache.dtable.copy_from_host(block_table.data(), logical_pages * sizeof(std::int32_t));

    if (quant) {
        cache.view = PagedKVLayerView{
            Tensor(cache.dk.data(), DType::I8, {kHeadDim, kPagedKVPageSize, kKvHeads, physical_pages}),
            Tensor(cache.dv.data(), DType::I8, {kHeadDim, kPagedKVPageSize, kKvHeads, physical_pages}),
            Tensor(cache.dks.data(), DType::FP16, {2, kPagedKVPageSize, kKvHeads, physical_pages}),
            Tensor(cache.dvs.data(), DType::FP16, {2, kPagedKVPageSize, kKvHeads, physical_pages}),
            Tensor(cache.dtable.data(), DType::I32, {logical_pages}),
            kHeadDim, kKvHeads, KvCacheStorage::Int8Group64};
    } else {
        cache.view = PagedKVLayerView{
            Tensor(cache.dk.data(), DType::BF16, {kHeadDim, kPagedKVPageSize, kKvHeads, physical_pages}),
            Tensor(cache.dv.data(), DType::BF16, {kHeadDim, kPagedKVPageSize, kKvHeads, physical_pages}),
            Tensor{}, Tensor{},
            Tensor(cache.dtable.data(), DType::I32, {logical_pages}),
            kHeadDim, kKvHeads, KvCacheStorage::BFloat16};
    }
    return cache;
}

// --- cached path (read-only) ----------------------------------------------------------

int run_cached_case(KvCacheStorage storage = KvCacheStorage::BFloat16) {
    const std::int32_t T = 8;   // query tokens, positions [0, T-1]
    const std::int32_t N = 256; // keys in the cache (multiple of the page size)
    CacheBuild cache = build_cache(N, 1000u, storage);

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
        geometry(), storage, envelope, 1, T, T, test_execution());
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

int run_append_case(KvCacheStorage storage = KvCacheStorage::BFloat16) {
    const std::int32_t T    = 8;    // new (appended) tokens
    const std::int32_t base = 128;  // keys already in the cache
    const std::int32_t total = base + T;  // keys visible to the last query
    // The cache must hold the last appended key (position total-1, page (total-1)/page_size);
    // capacity is rounded up to a page multiple.
    const std::int32_t capacity = (total + kPagedKVPageSize - 1) / kPagedKVPageSize * kPagedKVPageSize;

    CacheBuild cache = build_cache(capacity, 3000u, storage);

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

    // For Int8Group64 the oracle's appended values are the host quantize->dequantize round trip
    // (the device append kernel performs the same quantization); device inputs below stay the
    // original BF16 values.
    std::vector<float> k_oracle = k, v_oracle = v;
    if (storage == KvCacheStorage::Int8Group64) {
        std::vector<std::int8_t> codes(kHeadDim);
        std::uint16_t scales[2];
        for (std::int32_t t = 0; t < T; ++t) {
            for (std::int32_t h = 0; h < kKvHeads; ++h) {
                host_quantize_vector(&k[kv_new_index(0, h, t)], codes.data(), scales,
                                     &k_oracle[kv_new_index(0, h, t)]);
                host_quantize_vector(&v[kv_new_index(0, h, t)], codes.data(), scales,
                                     &v_oracle[kv_new_index(0, h, t)]);
            }
        }
    }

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
            return static_cast<double>(k_oracle[kv_new_index(d, kvh, t)]);
        },
        [&](std::int32_t d, std::int32_t kvh, std::int32_t key) -> double {
            if (key < base) {
                return static_cast<double>(bf16_to_f32(cache.v_bits[paged_plane_index(d, kvh, key)]));
            }
            const std::int32_t t = key - base;
            return static_cast<double>(v_oracle[kv_new_index(d, kvh, t)]);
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
        geometry(), storage, envelope, 1, T, T, test_execution());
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

}  // namespace

int main() {
    if (cuda_unavailable()) {
        std::cerr << "no CUDA device\n";
        return 1;
    }
    int failures = 0;
    failures += run_cached_case();
    failures += run_append_case();
    failures += run_cached_case(KvCacheStorage::Int8Group64);
    failures += run_append_case(KvCacheStorage::Int8Group64);
    if (failures == 0) {
        std::cout << "causal_gqa: all cases passed\n";
    } else {
        std::cerr << "causal_gqa: " << failures << " failure(s)\n";
    }
    return failures != 0 ? 1 : 0;
}
