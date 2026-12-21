// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Implements: include/ninfer/ops/nemochonk_dsa.h
#include "ninfer/ops/nemochonk_dsa.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/warp.cuh"
#include "ops/nemochonk_dsa/nemochonk_dsa_codec.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops::nemochonk {
namespace {

namespace cdc = ninfer::ops::nemochonk_dsa_codec;
using bf16    = __nv_bfloat16;
using bf162   = __nv_bfloat162;

// ------------------------------------------------------------------------------------------------- validation

[[noreturn]] void reject(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string("nemochonk::") + op + ": " + what);
}

bool shape_is(const Tensor& t, std::initializer_list<std::int64_t> shape) {
    int i = 0;
    for (std::int64_t n : shape) {
        if (t.ne[i++] != n) { return false; }
    }
    for (; i < 4; ++i) {
        if (t.ne[i] != 1) { return false; }
    }
    return true;
}

bool aligned(const void* p, std::uintptr_t bytes) { return (reinterpret_cast<std::uintptr_t>(p) % bytes) == 0; }

// A BF16 [width, T] input with contiguous values and any token stride (in elements).
std::int64_t token_stride(const char* op, const char* name, const Tensor& t, std::int64_t width, std::int64_t tokens) {
    if (t.dtype != DType::BF16 || !shape_is(t, {width, tokens})) {
        reject(op, std::string(name) + " must be BF16 [" + std::to_string(width) + ", T]");
    }
    if (t.nb[0] != 2 || t.nb[1] < 2 * width || t.nb[1] % 2 != 0 || t.data == nullptr) {
        reject(op, std::string(name) + " must have contiguous values and a token stride of at least its width");
    }
    return t.nb[1] / 2;
}

struct CacheView {
    bool kv_fp8      = false;
    bool idx_fp8     = false;
    std::int64_t cap = 0;
};

CacheView check_cache(const char* op, const DsaCache& c, bool need_kv, bool need_index) {
    CacheView view;
    view.cap = c.k.ne[1];
    if (need_kv) {
        view.kv_fp8 = c.k.dtype == DType::FP8_E4M3FN;
        if ((c.k.dtype != DType::FP8_E4M3FN && c.k.dtype != DType::BF16) || c.v.dtype != c.k.dtype) {
            reject(op, "cache k and v must both be FP8_E4M3FN or both BF16");
        }
        if (!shape_is(c.k, {kDsaHeadDim, view.cap}) || !shape_is(c.v, {kDsaHeadDim, view.cap}) || view.cap < 1) {
            reject(op, "cache k and v must be [256, capacity]");
        }
        if (c.k.data == nullptr || c.v.data == nullptr || !c.k.is_contiguous() || !c.v.is_contiguous() ||
            !aligned(c.k.data, 16) || !aligned(c.v.data, 16)) {
            reject(op, "cache k and v must be allocated, contiguous and 16-byte aligned");
        }
        if (view.kv_fp8) {
            for (const Tensor* s : {&c.k_scale, &c.v_scale}) {
                if (s->dtype != DType::FP32 || !shape_is(*s, {2, view.cap}) || !s->is_contiguous() ||
                    s->data == nullptr) {
                    reject(op, "an FP8 cache needs k_scale and v_scale FP32 [2, capacity], contiguous");
                }
            }
        }
    }
    const std::int64_t icap = c.index_k.ne[1];
    if (need_index) {
        view.idx_fp8 = c.index_k.dtype == DType::FP8_E4M3FN;
        if (c.index_k.dtype != DType::FP8_E4M3FN && c.index_k.dtype != DType::BF16) {
            reject(op, "cache index_k must be FP8_E4M3FN or BF16");
        }
        if (!shape_is(c.index_k, {kDsaIndexDim, icap}) || icap < 1 || c.index_k.data == nullptr ||
            !c.index_k.is_contiguous() || !aligned(c.index_k.data, 16)) {
            reject(op, "cache index_k must be [128, capacity], allocated, contiguous and 16-byte aligned");
        }
        if (view.idx_fp8 && (c.index_scale.dtype != DType::FP32 || !shape_is(c.index_scale, {icap}) ||
                             !c.index_scale.is_contiguous() || c.index_scale.data == nullptr)) {
            reject(op, "an FP8 index_k needs index_scale FP32 [capacity], contiguous");
        }
        if (need_kv && icap != view.cap) { reject(op, "cache k and index_k capacities differ"); }
        if (!need_kv) { view.cap = icap; }
    }
    return view;
}

void check_workspace(const char* op, const Tensor& ws, std::size_t need) {
    if (need == 0) { return; }
    if (ws.dtype != DType::U8 || !ws.is_contiguous() || ws.data == nullptr || !aligned(ws.data, 256)) {
        reject(op, "workspace must be contiguous, 256-byte aligned U8");
    }
    if (static_cast<std::size_t>(ws.numel()) < need) {
        reject(op, "workspace holds " + std::to_string(ws.numel()) + " bytes, needs " + std::to_string(need));
    }
}

constexpr std::size_t align256(std::size_t n) { return (n + 255) / 256 * 256; }

// ------------------------------------------------------------------------------------------------- dsa_store

constexpr int kStoreThreads = 128; // one value of a 128-value block per thread

struct StoreArgs {
    const bf16* k;
    const bf16* v;
    const bf16* ik;
    std::int64_t k_stride, v_stride, ik_stride; // elements per token
    void* ck;
    void* cv;
    void* cik;
    float* k_scale;
    float* v_scale;
    float* ik_scale;
    std::int64_t start;
    bool kv_fp8, idx_fp8;
};

// grid (T, 5): blocks 0-1 the two halves of k, 2-3 of v, 4 the indexer key.
__global__ void __launch_bounds__(kStoreThreads) dsa_store_kernel(StoreArgs a) {
    __shared__ float block_amax[kStoreThreads / 32];
    const std::int64_t t = blockIdx.x;
    const int g          = static_cast<int>(blockIdx.y);
    const int i          = static_cast<int>(threadIdx.x);
    const std::int64_t p = a.start + t;
    const bf16* src;
    void* dst;
    float* scale;
    bool fp8;
    float floor;
    if (g < 4) {
        const bool is_v        = g >= 2;
        const int half         = g & 1;
        src                    = (is_v ? a.v + t * a.v_stride : a.k + t * a.k_stride) + half * 128;
        const std::int64_t off = p * kDsaHeadDim + half * 128;
        fp8                    = a.kv_fp8;
        void* base             = is_v ? a.cv : a.ck;
        dst   = fp8 ? static_cast<void*>(static_cast<std::uint8_t*>(base) + off) : static_cast<void*>(static_cast<bf16*>(base) + off);
        scale = fp8 ? (is_v ? a.v_scale : a.k_scale) + p * 2 + half : nullptr;
        floor = 0.0f;
    } else {
        src   = a.ik + t * a.ik_stride;
        fp8   = a.idx_fp8;
        dst   = fp8 ? static_cast<void*>(static_cast<std::uint8_t*>(a.cik) + p * kDsaIndexDim)
                    : static_cast<void*>(static_cast<bf16*>(a.cik) + p * kDsaIndexDim);
        scale = fp8 ? a.ik_scale + p : nullptr;
        floor = cdc::kIndexerAmaxFloor;
    }
    const bf16 raw = src[i];
    if (!fp8) { // uniform per block
        static_cast<bf16*>(dst)[i] = raw;
        return;
    }
    const float x  = __bfloat162float(raw);
    const float wm = warp_max(fabsf(x));
    if ((i & 31) == 0) { block_amax[i >> 5] = wm; }
    __syncthreads();
    float amax = floor;
#pragma unroll
    for (int w = 0; w < kStoreThreads / 32; ++w) { amax = fmaxf(amax, block_amax[w]); }
    const int e                          = cdc::block_exponent(amax);
    static_cast<std::uint8_t*>(dst)[i]   = cdc::encode_e4m3(x, e);
    if (i == 0) { *scale = cdc::exponent_scale(e); }
}

// ------------------------------------------------------------------------------------------------- dsa_select

constexpr int kScoreThreads  = 256; // one key per thread
constexpr int kScoreQueries  = 8;   // queries per scoring block
constexpr int kSelThreads    = 256;
constexpr int kMaxSplits     = 64;  // blocks per query row in the radix passes
constexpr int kMinSplitKeys  = 4096;
constexpr int kTargetBlocks  = 160; // about two waves of an 80-SM card
constexpr int kQueryWidth    = kDsaIndexHeads * kDsaIndexDim; // 512
constexpr float kSqrtIndexWidth = 22.627416997969522f;         // sqrt(4 * 128)

struct SelectLayout {
    std::size_t scores = 0, qf = 0, wf = 0, hist = 0, state = 0, split_counts = 0, split_offsets = 0, total = 0;
    std::int64_t key_stride = 0;
};

SelectLayout select_layout(std::int64_t rows, std::int64_t keys) {
    SelectLayout l;
    l.key_stride = (keys + 3) / 4 * 4;
    std::size_t at = 0;
    auto take = [&](std::size_t& field, std::size_t bytes) {
        field = at;
        at += align256(bytes);
    };
    const auto r = static_cast<std::size_t>(rows);
    take(l.scores, r * static_cast<std::size_t>(l.key_stride) * 4);
    take(l.qf, r * kQueryWidth * 4);
    take(l.wf, r * kDsaIndexHeads * 4);
    take(l.hist, r * 256 * 4);
    take(l.state, r * 2 * 4);
    take(l.split_counts, r * kMaxSplits * 2 * 4);
    take(l.split_offsets, r * kMaxSplits * 2 * 4);
    l.total = at;
    return l;
}

struct SelectArgs {
    const bf16* qi;       // [512, T]
    const bf16* wi;       // [4, T] with token stride wi_stride
    std::int64_t wi_stride;
    const void* index_k;  // FP8 or BF16 [128, capacity]
    const float* index_scale;
    float* scores;        // [rows][key_stride]
    std::int64_t key_stride;
    float* qf;            // [rows][512]: the indexer queries as the scores read them
    float* wf;            // [rows][4]: wi / sqrt(512)
    unsigned* hist;       // [rows][256]
    unsigned* state;      // [rows][2]: threshold key prefix, how many of the threshold's keys to keep
    unsigned* split_counts;  // [rows][kMaxSplits][2]: keys above / at the threshold per split
    unsigned* split_offsets; // [rows][kMaxSplits][2]: threshold keys before the split, output slot of the split
    std::int32_t* indices;   // [T][top_k]
    std::int32_t* counts;    // [T]
    std::int64_t start;
    std::int64_t t0;      // the tile's first query
    int rows;             // queries in the tile
    int top_k;
    int splits;
    std::int64_t split_keys;
    bool idx_fp8;
};

__device__ __forceinline__ std::int64_t visible(const SelectArgs& a, int r) { return a.start + a.t0 + r + 1; }

// grid rows, 128 threads (warp h codes head h): the queries as scored, the head weights, the selection state, the
// counts, and the full index list of every query that sees at most top_k keys.
__global__ void __launch_bounds__(128) dsa_select_prepare_kernel(SelectArgs a) {
    const int r = static_cast<int>(blockIdx.x);
    const std::int64_t t = a.t0 + r;
    const int h = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const bf16* src = a.qi + t * kQueryWidth + h * kDsaIndexDim;
    float* dst      = a.qf + static_cast<std::int64_t>(r) * kQueryWidth + h * kDsaIndexDim;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { x[j] = __bfloat162float(src[lane + 32 * j]); }
    if (a.idx_fp8) {
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { amax = fmaxf(amax, fabsf(x[j])); }
        amax           = fmaxf(warp_max(amax), cdc::kIndexerAmaxFloor);
        const int e    = cdc::block_exponent(amax);
        const float sc = cdc::exponent_scale(e);
#pragma unroll
        for (int j = 0; j < 4; ++j) { dst[lane + 32 * j] = cdc::decode_e4m3(cdc::encode_e4m3(x[j], e)) * sc; }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) { dst[lane + 32 * j] = x[j]; }
    }
    if (lane == 0) { a.wf[r * kDsaIndexHeads + h] = __bfloat162float(a.wi[t * a.wi_stride + h]) / kSqrtIndexWidth; }
    for (int i = static_cast<int>(threadIdx.x); i < 256; i += 128) { a.hist[r * 256 + i] = 0u; }
    const std::int64_t n = visible(a, r);
    if (threadIdx.x == 0) {
        a.state[r * 2]     = 0u;
        a.state[r * 2 + 1] = static_cast<unsigned>(a.top_k);
        a.counts[t]        = static_cast<std::int32_t>(n < a.top_k ? n : a.top_k);
    }
    if (n <= a.top_k) {
        std::int32_t* out = a.indices + t * a.top_k;
        for (int j = static_cast<int>(threadIdx.x); j < a.top_k; j += 128) { out[j] = j < n ? j : -1; }
    }
}

// grid (key blocks of 256, query groups of 8), one key per thread: score(t, s) for every visible key of every
// query that sees more than top_k keys.
template <bool Fp8>
__global__ void __launch_bounds__(kScoreThreads) dsa_score_kernel(SelectArgs a) {
    __shared__ __align__(16) float sq[kScoreQueries][kQueryWidth]; // 16 KB
    __shared__ float sw[kScoreQueries][kDsaIndexHeads];
    const int r0 = static_cast<int>(blockIdx.y) * kScoreQueries;
    const int nq = min(kScoreQueries, a.rows - r0);
    const std::int64_t s0   = static_cast<std::int64_t>(blockIdx.x) * kScoreThreads;
    const std::int64_t last = visible(a, r0 + nq - 1) - 1; // the last key any query of the group sees
    if (s0 > last || last + 1 <= a.top_k) { return; }    // uniform: nothing visible, or every query keeps all
    for (int i = static_cast<int>(threadIdx.x); i < kScoreQueries * kQueryWidth; i += kScoreThreads) {
        const int q        = i / kQueryWidth;
        (&sq[0][0])[i]     = q < nq ? a.qf[static_cast<std::int64_t>(r0) * kQueryWidth + i] : 0.0f;
    }
    if (threadIdx.x < kScoreQueries * kDsaIndexHeads) {
        const int q        = static_cast<int>(threadIdx.x) / kDsaIndexHeads;
        (&sw[0][0])[threadIdx.x] = q < nq ? a.wf[r0 * kDsaIndexHeads + static_cast<int>(threadIdx.x)] : 0.0f;
    }
    __syncthreads();
    const std::int64_t s = s0 + threadIdx.x;
    if (s > last) { return; }

    float acc[kScoreQueries][kDsaIndexHeads];
#pragma unroll
    for (int q = 0; q < kScoreQueries; ++q) {
#pragma unroll
        for (int h = 0; h < kDsaIndexHeads; ++h) { acc[q][h] = 0.0f; }
    }
#pragma unroll 1
    for (int d0 = 0; d0 < kDsaIndexDim; d0 += 16) {
        float kv[16];
        if constexpr (Fp8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(a.index_k) +
                                                              s * kDsaIndexDim + d0);
            const std::uint8_t* b = reinterpret_cast<const std::uint8_t*>(&raw);
#pragma unroll
            for (int j = 0; j < 16; ++j) { kv[j] = cdc::decode_e4m3(b[j]); }
        } else {
            const uint4* row = reinterpret_cast<const uint4*>(static_cast<const bf16*>(a.index_k) + s * kDsaIndexDim + d0);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 raw = row[half];
                const bf162* p  = reinterpret_cast<const bf162*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f       = __bfloat1622float2(p[j]);
                    kv[half * 8 + 2 * j]     = f.x;
                    kv[half * 8 + 2 * j + 1] = f.y;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < kScoreQueries; ++q) {
            if (q >= nq) { break; } // decode scores one query, not eight
#pragma unroll
            for (int h = 0; h < kDsaIndexHeads; ++h) {
                const float4* qp = reinterpret_cast<const float4*>(&sq[q][h * kDsaIndexDim + d0]);
                float sum        = acc[q][h];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = qp[j];
                    sum            = fmaf(kv[4 * j], v.x, sum);
                    sum            = fmaf(kv[4 * j + 1], v.y, sum);
                    sum            = fmaf(kv[4 * j + 2], v.z, sum);
                    sum            = fmaf(kv[4 * j + 3], v.w, sum);
                }
                acc[q][h] = sum;
            }
        }
    }
    const float key_scale = Fp8 ? a.index_scale[s] : 1.0f;
#pragma unroll
    for (int q = 0; q < kScoreQueries; ++q) {
        if (q >= nq) { break; }
        const std::int64_t n = visible(a, r0 + q);
        if (s < n && n > a.top_k) {
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < kDsaIndexHeads; ++h) { score = fmaf(sw[q][h], fmaxf(acc[q][h] * key_scale, 0.0f), score); }
            a.scores[static_cast<std::int64_t>(r0 + q) * a.key_stride + s] = score;
        }
    }
}

// The radix select: four passes of 8 bits over the score keys (cdc::order_key) find the top_k-th largest key
// exactly. Each pass: dsa_hist_kernel (grid splits x rows) counts, per bucket of the current digit, the keys that
// match the prefix chosen so far; dsa_choose_kernel (grid rows) picks the bucket holding the remaining rank.
__global__ void __launch_bounds__(kSelThreads) dsa_hist_kernel(SelectArgs a, int shift) {
    __shared__ unsigned bins[256];
    const int r          = static_cast<int>(blockIdx.y);
    const std::int64_t n = visible(a, r);
    if (n <= a.top_k) { return; }
    bins[threadIdx.x] = 0u;
    __syncthreads();
    const unsigned hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
    const unsigned prefix  = a.state[r * 2] & hi_mask;
    const std::int64_t b   = static_cast<std::int64_t>(blockIdx.x) * a.split_keys;
    const std::int64_t e   = min(n, b + a.split_keys);
    const float* row       = a.scores + static_cast<std::int64_t>(r) * a.key_stride;
    for (std::int64_t s = b + threadIdx.x; s < e; s += kSelThreads) {
        const unsigned key = cdc::order_key(row[s]);
        if ((key & hi_mask) == prefix) { atomicAdd(&bins[(key >> shift) & 0xffu], 1u); }
    }
    __syncthreads();
    const unsigned c = bins[threadIdx.x];
    if (c != 0u) { atomicAdd(&a.hist[r * 256 + static_cast<int>(threadIdx.x)], c); }
}

__global__ void __launch_bounds__(256) dsa_choose_kernel(SelectArgs a, int shift) {
    const int r = static_cast<int>(blockIdx.x);
    if (visible(a, r) <= a.top_k) { return; }
    unsigned* hist = a.hist + r * 256;
    if (threadIdx.x == 0) {
        unsigned remaining = a.state[r * 2 + 1];
        int bucket         = 255;
        for (; bucket > 0; --bucket) {
            const unsigned c = hist[bucket];
            if (remaining <= c) { break; }
            remaining -= c;
        }
        a.state[r * 2] |= static_cast<unsigned>(bucket) << shift;
        a.state[r * 2 + 1] = remaining;
    }
    __syncthreads();
    hist[threadIdx.x] = 0u; // ready for the next pass
}

// After the passes, state = (threshold key, how many keys equal to it to keep): every key above it is kept, and the
// first `remaining` keys equal to it in position order. Count above/at per split, turn the counts into output slots,
// then write each split's kept positions in ascending order.
__global__ void __launch_bounds__(kSelThreads) dsa_split_count_kernel(SelectArgs a) {
    __shared__ unsigned warp_counts[kSelThreads / 32][2];
    const int r          = static_cast<int>(blockIdx.y);
    const std::int64_t n = visible(a, r);
    if (n <= a.top_k) { return; }
    const unsigned threshold = a.state[r * 2];
    const std::int64_t b     = static_cast<std::int64_t>(blockIdx.x) * a.split_keys;
    const std::int64_t e     = min(n, b + a.split_keys);
    const float* row         = a.scores + static_cast<std::int64_t>(r) * a.key_stride;
    unsigned above = 0u, at = 0u;
    for (std::int64_t s = b + threadIdx.x; s < e; s += kSelThreads) {
        const unsigned key = cdc::order_key(row[s]);
        above += key > threshold ? 1u : 0u;
        at += key == threshold ? 1u : 0u;
    }
    above = warp_sum(above);
    at    = warp_sum(at);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if ((threadIdx.x & 31) == 0) {
        warp_counts[warp][0] = above;
        warp_counts[warp][1] = at;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned total_above = 0u, total_at = 0u;
        for (int w = 0; w < kSelThreads / 32; ++w) {
            total_above += warp_counts[w][0];
            total_at += warp_counts[w][1];
        }
        unsigned* out = a.split_counts + (static_cast<std::int64_t>(r) * kMaxSplits + blockIdx.x) * 2;
        out[0]        = total_above;
        out[1]        = total_at;
    }
}

__global__ void dsa_split_offsets_kernel(SelectArgs a) {
    const int r = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0 || visible(a, r) <= a.top_k) { return; }
    const unsigned remaining = a.state[r * 2 + 1];
    const unsigned* counts   = a.split_counts + static_cast<std::int64_t>(r) * kMaxSplits * 2;
    unsigned* offsets        = a.split_offsets + static_cast<std::int64_t>(r) * kMaxSplits * 2;
    unsigned above = 0u, at = 0u;
    for (int j = 0; j < a.splits; ++j) {
        offsets[j * 2]     = at;                                 // threshold keys in earlier splits
        offsets[j * 2 + 1] = above + (at < remaining ? at : remaining); // output slot of the split's first key
        above += counts[j * 2];
        at += counts[j * 2 + 1];
    }
}

__global__ void __launch_bounds__(kSelThreads) dsa_split_write_kernel(SelectArgs a) {
    __shared__ unsigned warp_at[kSelThreads / 32];
    __shared__ unsigned warp_kept[kSelThreads / 32];
    const int r          = static_cast<int>(blockIdx.y);
    const std::int64_t n = visible(a, r);
    if (n <= a.top_k) { return; }
    const unsigned threshold = a.state[r * 2];
    const unsigned remaining = a.state[r * 2 + 1];
    const unsigned* offsets  = a.split_offsets + (static_cast<std::int64_t>(r) * kMaxSplits + blockIdx.x) * 2;
    unsigned at_base         = offsets[0];
    unsigned out_base        = offsets[1];
    const std::int64_t b     = static_cast<std::int64_t>(blockIdx.x) * a.split_keys;
    const std::int64_t e     = min(n, b + a.split_keys);
    const float* row         = a.scores + static_cast<std::int64_t>(r) * a.key_stride;
    std::int32_t* out        = a.indices + (a.t0 + r) * a.top_k;
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const unsigned below_lane = (1u << lane) - 1u;
    for (std::int64_t c0 = b; c0 < e; c0 += kSelThreads) { // the same trip count for every thread
        const std::int64_t s = c0 + threadIdx.x;
        const bool valid     = s < e;
        const unsigned key   = valid ? cdc::order_key(row[s]) : 0u;
        const bool above     = valid && key > threshold;
        const bool at        = valid && key == threshold;

        const unsigned at_mask = __ballot_sync(kFullWarpMask, at);
        if (lane == 0) { warp_at[warp] = __popc(at_mask); }
        __syncthreads();
        unsigned at_before = 0u, at_total = 0u;
        for (int w = 0; w < kSelThreads / 32; ++w) {
            at_before += w < warp ? warp_at[w] : 0u;
            at_total += warp_at[w];
        }
        const unsigned at_rank = at_base + at_before + __popc(at_mask & below_lane);
        const bool keep        = above || (at && at_rank < remaining);

        const unsigned keep_mask = __ballot_sync(kFullWarpMask, keep);
        if (lane == 0) { warp_kept[warp] = __popc(keep_mask); }
        __syncthreads();
        unsigned kept_before = 0u, kept_total = 0u;
        for (int w = 0; w < kSelThreads / 32; ++w) {
            kept_before += w < warp ? warp_kept[w] : 0u;
            kept_total += warp_kept[w];
        }
        if (keep) { out[out_base + kept_before + __popc(keep_mask & below_lane)] = static_cast<std::int32_t>(s); }
        at_base += at_total;
        out_base += kept_total;
        __syncthreads(); // warp_at / warp_kept are rewritten next round
    }
}

// ------------------------------------------------------------------------------------------------- dsa_attention

constexpr int kAttnThreads = 256; // 8 warps x 2 heads
constexpr int kAttnChunk   = 32;  // keys staged per round
constexpr int kKStride     = kDsaHeadDim + 2; // padded K rows: lane j reads row j without bank conflicts
constexpr int kMaxAttnSplits = 16;
constexpr int kQWidth        = kDsaHeads * kDsaHeadDim; // 4096

struct AttnArgs {
    const bf16* q;
    const void* k;
    const void* v;
    const float* k_scale;
    const float* v_scale;
    const std::int32_t* indices;
    const std::int32_t* counts;
    bf16* out;
    float* part_acc; // [T][splits][16][256]
    float* part_ml;  // [T][splits][16][2]
    std::int64_t t_offset;
    int top_k;
    int splits;
    int split_keys;
};

template <bool Fp8>
__device__ __forceinline__ void stage_row(const void* base, const float* scales, std::int64_t pos, int part, bf16* dst) {
    // 32 values (dims 32 part .. 32 part + 31) of row pos, dequantized to BF16 (exact: an E4M3 value times a power of
    // two has at most 4 significant bits).
    bf162* d2 = reinterpret_cast<bf162*>(dst);
    if constexpr (Fp8) {
        const uint4* src  = reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(base) + pos * kDsaHeadDim + part * 32);
        const float scale = scales[pos * 2 + (part >> 2)];
        const uint4 raw[2] = {src[0], src[1]};
        const std::uint8_t* b = reinterpret_cast<const std::uint8_t*>(raw);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            d2[i] = __floats2bfloat162_rn(cdc::decode_e4m3(b[2 * i]) * scale, cdc::decode_e4m3(b[2 * i + 1]) * scale);
        }
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(static_cast<const bf16*>(base) + pos * kDsaHeadDim + part * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 raw = src[i];
            const bf162* p  = reinterpret_cast<const bf162*>(&raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) { d2[i * 4 + j] = p[j]; }
        }
    }
}

// grid (splits, tokens): one query's 16 heads over one split of its selected keys.
template <bool Fp8>
__global__ void __launch_bounds__(kAttnThreads) dsa_attention_kernel(AttnArgs a) {
    __shared__ __align__(16) bf16 sq[kQWidth];                    // 8 KB
    __shared__ __align__(16) bf16 sk[kAttnChunk * kKStride];      // 16.1 KB
    __shared__ __align__(16) bf16 sv[kAttnChunk * kDsaHeadDim];   // 16 KB
    const std::int64_t t = a.t_offset + blockIdx.y;
    const int split      = static_cast<int>(blockIdx.x);
    const int count      = a.counts[t];
    const int begin      = split * a.split_keys;
    const int end        = min(count, begin + a.split_keys);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int h0 = warp * 2;

    const uint4* qsrc = reinterpret_cast<const uint4*>(a.q + t * kQWidth);
    for (int i = tid; i < kQWidth / 8; i += kAttnThreads) { reinterpret_cast<uint4*>(sq)[i] = qsrc[i]; }

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float acc[2][8];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[hh][i] = 0.0f; }
    }
    const std::int32_t* sel = a.indices + t * a.top_k;
    for (int c0 = begin; c0 < end; c0 += kAttnChunk) {
        const int nk = min(kAttnChunk, end - c0);
        __syncthreads(); // the previous round's readers are done (and q is staged)
        {
            const int j = tid >> 3, part = tid & 7;
            if (j < nk) {
                const std::int64_t pos = sel[c0 + j];
                stage_row<Fp8>(a.k, a.k_scale, pos, part, sk + j * kKStride + part * 32);
                stage_row<Fp8>(a.v, a.v_scale, pos, part, sv + j * kDsaHeadDim + part * 32);
            }
        }
        __syncthreads();
        float p[2];
        const bf162* krow = reinterpret_cast<const bf162*>(sk + lane * kKStride);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const bf162* qrow = reinterpret_cast<const bf162*>(sq + (h0 + hh) * kDsaHeadDim);
            float dot         = 0.0f;
            if (lane < nk) {
#pragma unroll 8
                for (int i = 0; i < kDsaHeadDim / 2; ++i) {
                    const float2 kk = __bfloat1622float2(krow[i]);
                    const float2 qq = __bfloat1622float2(qrow[i]);
                    dot             = fmaf(kk.x, qq.x, dot);
                    dot             = fmaf(kk.y, qq.y, dot);
                }
            }
            const float logit = lane < nk ? dot * (1.0f / 16.0f) : -INFINITY;
            const float m_new = fmaxf(m[hh], warp_max(logit)); // finite: nk >= 1
            const float corr  = expf(m[hh] - m_new);           // 0 on the first round
            p[hh]             = lane < nk ? expf(logit - m_new) : 0.0f;
            l[hh]             = l[hh] * corr + warp_sum(p[hh]);
            m[hh]             = m_new;
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[hh][i] *= corr; }
        }
        for (int j = 0; j < nk; ++j) {
            const float p0  = __shfl_sync(kFullWarpMask, p[0], j);
            const float p1  = __shfl_sync(kFullWarpMask, p[1], j);
            const uint4 raw = *reinterpret_cast<const uint4*>(sv + j * kDsaHeadDim + lane * 8);
            const bf162* vv = reinterpret_cast<const bf162*>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f    = __bfloat1622float2(vv[i]);
                acc[0][2 * i]     = fmaf(p0, f.x, acc[0][2 * i]);
                acc[0][2 * i + 1] = fmaf(p0, f.y, acc[0][2 * i + 1]);
                acc[1][2 * i]     = fmaf(p1, f.x, acc[1][2 * i]);
                acc[1][2 * i + 1] = fmaf(p1, f.y, acc[1][2 * i + 1]);
            }
        }
    }
    if (a.splits == 1) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float inv = l[hh] > 0.0f ? 1.0f / l[hh] : 0.0f;
            uint4 packed;
            bf162* o = reinterpret_cast<bf162*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) { o[i] = __floats2bfloat162_rn(acc[hh][2 * i] * inv, acc[hh][2 * i + 1] * inv); }
            *reinterpret_cast<uint4*>(a.out + t * kQWidth + (h0 + hh) * kDsaHeadDim + lane * 8) = packed;
        }
        return;
    }
    const std::int64_t slot = t * a.splits + split; // t is the call's token index
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float* pa = a.part_acc + (slot * kDsaHeads + h0 + hh) * kDsaHeadDim + lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) { pa[i] = acc[hh][i]; }
        if (lane == 0) {
            float* ml = a.part_ml + (slot * kDsaHeads + h0 + hh) * 2;
            ml[0]     = m[hh];
            ml[1]     = l[hh];
        }
    }
}

// grid tokens, 256 threads (one per dim): merges the splits' partial softmaxes.
__global__ void __launch_bounds__(kDsaHeadDim) dsa_attention_combine_kernel(AttnArgs a) {
    const std::int64_t t = a.t_offset + blockIdx.x;
    const int d          = static_cast<int>(threadIdx.x);
    for (int h = 0; h < kDsaHeads; ++h) {
        float mx = -INFINITY;
        for (int j = 0; j < a.splits; ++j) { mx = fmaxf(mx, a.part_ml[((t * a.splits + j) * kDsaHeads + h) * 2]); }
        float num = 0.0f, den = 0.0f;
        if (mx > -INFINITY) {
            for (int j = 0; j < a.splits; ++j) {
                const std::int64_t slot = (t * a.splits + j) * kDsaHeads + h;
                const float w           = expf(a.part_ml[slot * 2] - mx); // 0 for an empty split
                den += w * a.part_ml[slot * 2 + 1];
                num += w * a.part_acc[slot * kDsaHeadDim + d];
            }
        }
        a.out[t * kQWidth + h * kDsaHeadDim + d] = __float2bfloat16_rn(den > 0.0f ? num / den : 0.0f);
    }
}

struct AttnPlan {
    int splits     = 1;
    int split_keys = 0;
};

AttnPlan attention_plan(std::int64_t tokens, int top_k) {
    AttnPlan p;
    if (tokens < kTargetBlocks / 2) {
        const auto by_grid = static_cast<int>((kTargetBlocks + tokens - 1) / tokens);
        p.splits           = std::max(1, std::min({kMaxAttnSplits, by_grid, (top_k + 127) / 128}));
    }
    p.split_keys = ((top_k + p.splits - 1) / p.splits + kAttnChunk - 1) / kAttnChunk * kAttnChunk;
    p.splits     = (top_k + p.split_keys - 1) / p.split_keys;
    return p;
}

std::size_t attention_bytes(std::int64_t tokens, int top_k) {
    const AttnPlan p = attention_plan(tokens, top_k);
    if (p.splits == 1) { return 0; }
    const auto slots = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(p.splits) * kDsaHeads;
    return align256(slots * kDsaHeadDim * 4) + slots * 2 * 4;
}

constexpr std::int64_t kMaxGridY = 65535;

} // namespace

// ------------------------------------------------------------------------------------------------- entry points

void dsa_store(const Tensor& k, const Tensor& v, const Tensor& index_k, std::int32_t start, DsaCache& cache,
               cudaStream_t stream) {
    constexpr const char* op = "dsa_store";
    const std::int64_t T     = k.ne[1];
    const std::int64_t ks    = token_stride(op, "k", k, kDsaHeadDim, T);
    const std::int64_t vs    = token_stride(op, "v", v, kDsaHeadDim, T);
    const std::int64_t is    = token_stride(op, "index_k", index_k, kDsaIndexDim, T);
    const CacheView view     = check_cache(op, cache, true, true);
    if (start < 0 || static_cast<std::int64_t>(start) + T > view.cap) {
        reject(op, "positions start .. start + T - 1 must lie in the cache");
    }
    if (T == 0) { return; }
    StoreArgs a{};
    a.k = static_cast<const bf16*>(k.data);
    a.v = static_cast<const bf16*>(v.data);
    a.ik = static_cast<const bf16*>(index_k.data);
    a.k_stride = ks;
    a.v_stride = vs;
    a.ik_stride = is;
    a.ck = cache.k.data;
    a.cv = cache.v.data;
    a.cik = cache.index_k.data;
    a.k_scale = static_cast<float*>(cache.k_scale.data);
    a.v_scale = static_cast<float*>(cache.v_scale.data);
    a.ik_scale = static_cast<float*>(cache.index_scale.data);
    a.start = start;
    a.kv_fp8 = view.kv_fp8;
    a.idx_fp8 = view.idx_fp8;
    dsa_store_kernel<<<dim3(static_cast<unsigned>(T), 5), kStoreThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t dsa_select_workspace_bytes(std::int32_t rows, std::int32_t keys) {
    if (rows < 0 || keys < 0) { reject("dsa_select_workspace_bytes", "negative size"); }
    return select_layout(std::max<std::int32_t>(rows, 1), keys).total;
}

void dsa_select(const Tensor& qi, const Tensor& wi, const DsaCache& cache, std::int32_t start, std::int32_t top_k,
                Tensor& workspace, Tensor& indices, Tensor& counts, cudaStream_t stream) {
    constexpr const char* op = "dsa_select";
    const std::int64_t T     = qi.ne[2];
    if (qi.dtype != DType::BF16 || !shape_is(qi, {kDsaIndexDim, kDsaIndexHeads, T}) || !qi.is_contiguous() ||
        (T > 0 && qi.data == nullptr)) {
        reject(op, "qi must be contiguous BF16 [128, 4, T]");
    }
    const std::int64_t ws = token_stride(op, "wi", wi, kDsaIndexHeads, T);
    if (top_k < 1 || top_k > kDsaMaxTopK) { reject(op, "top_k must be in [1, " + std::to_string(kDsaMaxTopK) + "]"); }
    if (indices.dtype != DType::I32 || !shape_is(indices, {top_k, T}) || !indices.is_contiguous() ||
        (T > 0 && indices.data == nullptr)) {
        reject(op, "indices must be allocated, contiguous I32 [top_k, T]");
    }
    if (counts.dtype != DType::I32 || !shape_is(counts, {T}) || !counts.is_contiguous() ||
        (T > 0 && counts.data == nullptr)) {
        reject(op, "counts must be allocated, contiguous I32 [T]");
    }
    const CacheView view = check_cache(op, cache, false, true);
    const std::int64_t keys = static_cast<std::int64_t>(start) + T;
    if (start < 0 || keys > view.cap) { reject(op, "keys 0 .. start + T - 1 must lie in the cache"); }
    if (keys > INT32_MAX) { reject(op, "more than 2^31 - 1 keys"); }
    if (T == 0) { return; }

    // Queries per group: as many as the workspace holds (at least one).
    const SelectLayout one = select_layout(1, keys);
    check_workspace(op, workspace, one.total);
    const auto avail = static_cast<std::size_t>(workspace.numel());
    std::int64_t rows = std::min<std::int64_t>({T, kMaxGridY, static_cast<std::int64_t>(avail / one.total)});
    while (rows > 1 && select_layout(rows, keys).total > avail) { --rows; }
    rows = std::max<std::int64_t>(rows, 1);
    const SelectLayout l = select_layout(rows, keys);
    auto* base           = static_cast<std::uint8_t*>(workspace.data);

    SelectArgs a{};
    a.qi            = static_cast<const bf16*>(qi.data);
    a.wi            = static_cast<const bf16*>(wi.data);
    a.wi_stride     = ws;
    a.index_k       = cache.index_k.data;
    a.index_scale   = static_cast<const float*>(cache.index_scale.data);
    a.scores        = reinterpret_cast<float*>(base + l.scores);
    a.key_stride    = l.key_stride;
    a.qf            = reinterpret_cast<float*>(base + l.qf);
    a.wf            = reinterpret_cast<float*>(base + l.wf);
    a.hist          = reinterpret_cast<unsigned*>(base + l.hist);
    a.state         = reinterpret_cast<unsigned*>(base + l.state);
    a.split_counts  = reinterpret_cast<unsigned*>(base + l.split_counts);
    a.split_offsets = reinterpret_cast<unsigned*>(base + l.split_offsets);
    a.indices       = static_cast<std::int32_t*>(indices.data);
    a.counts        = static_cast<std::int32_t*>(counts.data);
    a.start         = start;
    a.top_k         = top_k;
    a.idx_fp8       = view.idx_fp8;

    for (std::int64_t t0 = 0; t0 < T; t0 += rows) {
        const auto n_rows = static_cast<int>(std::min<std::int64_t>(rows, T - t0));
        a.t0              = t0;
        a.rows            = n_rows;
        const std::int64_t tile_keys = start + t0 + n_rows; // the most keys any query of the group sees
        // Split each row's keys over enough blocks to fill the card, at least kMinSplitKeys keys per block.
        const std::int64_t want_splits = std::max<std::int64_t>(1, kTargetBlocks / n_rows);
        std::int64_t split_keys = (tile_keys + want_splits - 1) / want_splits;
        split_keys = std::max<std::int64_t>({split_keys, kMinSplitKeys, (tile_keys + kMaxSplits - 1) / kMaxSplits});
        split_keys = (split_keys + kSelThreads - 1) / kSelThreads * kSelThreads;
        a.split_keys = split_keys;
        a.splits     = static_cast<int>((tile_keys + split_keys - 1) / split_keys);

        dsa_select_prepare_kernel<<<static_cast<unsigned>(n_rows), 128, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        if (tile_keys <= top_k) { continue; } // every query of the group keeps all its keys

        const dim3 score_grid(static_cast<unsigned>((tile_keys + kScoreThreads - 1) / kScoreThreads),
                              static_cast<unsigned>((n_rows + kScoreQueries - 1) / kScoreQueries));
        if (view.idx_fp8) {
            dsa_score_kernel<true><<<score_grid, kScoreThreads, 0, stream>>>(a);
        } else {
            dsa_score_kernel<false><<<score_grid, kScoreThreads, 0, stream>>>(a);
        }
        CUDA_CHECK(cudaGetLastError());
        const dim3 split_grid(static_cast<unsigned>(a.splits), static_cast<unsigned>(n_rows));
        for (int shift = 24; shift >= 0; shift -= 8) {
            dsa_hist_kernel<<<split_grid, kSelThreads, 0, stream>>>(a, shift);
            CUDA_CHECK(cudaGetLastError());
            dsa_choose_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(a, shift);
            CUDA_CHECK(cudaGetLastError());
        }
        dsa_split_count_kernel<<<split_grid, kSelThreads, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        dsa_split_offsets_kernel<<<static_cast<unsigned>(n_rows), 32, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        dsa_split_write_kernel<<<split_grid, kSelThreads, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    }
}

std::size_t dsa_attention_workspace_bytes(std::int32_t tokens, std::int32_t top_k) {
    if (tokens < 0 || top_k < 1 || top_k > kDsaMaxTopK) { reject("dsa_attention_workspace_bytes", "bad size"); }
    return tokens == 0 ? 0 : attention_bytes(tokens, top_k);
}

void dsa_attention(const Tensor& q, const DsaCache& cache, const Tensor& indices, const Tensor& counts,
                   Tensor& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dsa_attention";
    const std::int64_t T     = q.ne[2];
    if (q.dtype != DType::BF16 || !shape_is(q, {kDsaHeadDim, kDsaHeads, T}) || !q.is_contiguous() ||
        (T > 0 && (q.data == nullptr || !aligned(q.data, 16)))) {
        reject(op, "q must be contiguous, 16-byte aligned BF16 [256, 16, T]");
    }
    if (out.dtype != DType::BF16 || !shape_is(out, {kQWidth, T}) || !out.is_contiguous() ||
        (T > 0 && (out.data == nullptr || !aligned(out.data, 16)))) {
        reject(op, "out must be contiguous, 16-byte aligned BF16 [4096, T]");
    }
    const std::int64_t top_k = indices.ne[0];
    if (indices.dtype != DType::I32 || !shape_is(indices, {top_k, T}) || !indices.is_contiguous() || top_k < 1 ||
        top_k > kDsaMaxTopK || (T > 0 && indices.data == nullptr)) {
        reject(op, "indices must be allocated, contiguous I32 [top_k, T] with 1 <= top_k <= " +
                       std::to_string(kDsaMaxTopK));
    }
    if (counts.dtype != DType::I32 || !shape_is(counts, {T}) || !counts.is_contiguous() ||
        (T > 0 && counts.data == nullptr)) {
        reject(op, "counts must be allocated, contiguous I32 [T]");
    }
    const CacheView view = check_cache(op, cache, true, false);
    if (T == 0) { return; }
    const AttnPlan plan = attention_plan(T, static_cast<int>(top_k));
    const std::size_t need = attention_bytes(T, static_cast<int>(top_k));
    check_workspace(op, workspace, need);

    AttnArgs a{};
    a.q          = static_cast<const bf16*>(q.data);
    a.k          = cache.k.data;
    a.v          = cache.v.data;
    a.k_scale    = static_cast<const float*>(cache.k_scale.data);
    a.v_scale    = static_cast<const float*>(cache.v_scale.data);
    a.indices    = static_cast<const std::int32_t*>(indices.data);
    a.counts     = static_cast<const std::int32_t*>(counts.data);
    a.out        = static_cast<bf16*>(out.data);
    a.top_k      = static_cast<int>(top_k);
    a.splits     = plan.splits;
    a.split_keys = plan.split_keys;
    if (plan.splits > 1) {
        auto* base = static_cast<std::uint8_t*>(workspace.data);
        const auto slots = static_cast<std::size_t>(T) * static_cast<std::size_t>(plan.splits) * kDsaHeads;
        a.part_acc = reinterpret_cast<float*>(base);
        a.part_ml  = reinterpret_cast<float*>(base + align256(slots * kDsaHeadDim * 4));
    }
    for (std::int64_t t0 = 0; t0 < T; t0 += kMaxGridY) {
        const auto n = static_cast<unsigned>(std::min<std::int64_t>(kMaxGridY, T - t0));
        a.t_offset   = t0;
        const dim3 grid(static_cast<unsigned>(plan.splits), n);
        if (view.kv_fp8) {
            dsa_attention_kernel<true><<<grid, kAttnThreads, 0, stream>>>(a);
        } else {
            dsa_attention_kernel<false><<<grid, kAttnThreads, 0, stream>>>(a);
        }
        CUDA_CHECK(cudaGetLastError());
        if (plan.splits > 1) {
            dsa_attention_combine_kernel<<<n, kDsaHeadDim, 0, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace ninfer::ops::nemochonk
