// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Implements: include/ninfer/ops/nemochonk_dsa.h
//
// Batched over lane slots, graph-safe: every grid, workspace layout and launch count below is a function of host
// values only (T, top_k, max_keys, the cache shape, the workspace size). Per-column metadata (col_slot, col_pos) is
// read on the device, and blocks with nothing visible exit early.
//
// dsa_select, per group of columns (as many as the workspace holds), five launches:
//   1. score   scores[r][s] for every column r that sees more than top_k keys (SIMT for small groups and pre-sm_80
//              cards; FP16/BF16 tensor cores with FP32 accumulation for groups of 16+ columns on sm_80+). Its blocks
//              also reset the group's selection state and write the counts and the index lists of columns that
//              keep all their keys.
//   2-4. radix three histogram passes over the score keys (cdc::order_key), digits of 12, 12 and 8 bits. Each
//              row's keys are split over several blocks; the last block of a row to finish (atomic ticket) picks the
//              digit, so no separate "choose" launch. The last pass also turns the per-split counts into each
//              split's output offsets.
//   5. write   every split writes its kept positions in ascending order.
#include "ninfer/ops/nemochonk_dsa.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/nemochonk_dsa/nemochonk_dsa_codec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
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
    if (t.nb[0] != 2 || t.nb[1] < 2 * width || t.nb[1] % 2 != 0 || (tokens > 0 && t.data == nullptr)) {
        reject(op, std::string(name) + " must have contiguous values and a token stride of at least its width");
    }
    return t.nb[1] / 2;
}

void check_columns(const char* op, const Tensor& t, const char* name, std::int64_t T) {
    if (t.dtype != DType::I32 || !shape_is(t, {T}) || !t.is_contiguous() || (T > 0 && t.data == nullptr)) {
        reject(op, std::string(name) + " must be contiguous I32 [T] device memory");
    }
}

struct CacheView {
    bool kv_fp8        = false;
    bool idx_fp8       = false;
    std::int64_t cap   = 0;
    std::int64_t slots = 0;
};

CacheView check_cache(const char* op, const DsaCache& c, bool need_kv, bool need_index) {
    CacheView view;
    const Tensor& shape_src = need_kv ? c.k : c.index_k;
    view.cap   = shape_src.ne[1];
    view.slots = shape_src.ne[2];
    if (view.cap < 1 || view.slots < 1 || view.cap * view.slots >= (std::int64_t{1} << 31)) {
        reject(op, "cache capacity and slots must be >= 1 with capacity * slots < 2^31");
    }
    if (need_kv) {
        view.kv_fp8 = c.k.dtype == DType::FP8_E4M3FN;
        if ((c.k.dtype != DType::FP8_E4M3FN && c.k.dtype != DType::BF16) || c.v.dtype != c.k.dtype) {
            reject(op, "cache k and v must both be FP8_E4M3FN or both BF16");
        }
        if (!shape_is(c.k, {kDsaHeadDim, view.cap, view.slots}) || !shape_is(c.v, {kDsaHeadDim, view.cap, view.slots})) {
            reject(op, "cache k and v must be [256, capacity, slots]");
        }
        if (c.k.data == nullptr || c.v.data == nullptr || !c.k.is_contiguous() || !c.v.is_contiguous() ||
            !aligned(c.k.data, 16) || !aligned(c.v.data, 16)) {
            reject(op, "cache k and v must be allocated, contiguous and 16-byte aligned");
        }
        if (view.kv_fp8) {
            for (const Tensor* s : {&c.k_scale, &c.v_scale}) {
                if (s->dtype != DType::FP32 || !shape_is(*s, {2, view.cap, view.slots}) || !s->is_contiguous() ||
                    s->data == nullptr) {
                    reject(op, "an FP8 cache needs k_scale and v_scale FP32 [2, capacity, slots], contiguous");
                }
            }
        }
    }
    if (need_index) {
        view.idx_fp8 = c.index_k.dtype == DType::FP8_E4M3FN;
        if (c.index_k.dtype != DType::FP8_E4M3FN && c.index_k.dtype != DType::BF16) {
            reject(op, "cache index_k must be FP8_E4M3FN or BF16");
        }
        if (!shape_is(c.index_k, {kDsaIndexDim, view.cap, view.slots}) || c.index_k.data == nullptr ||
            !c.index_k.is_contiguous() || !aligned(c.index_k.data, 16)) {
            reject(op, "cache index_k must be [128, capacity, slots] (the k capacity and slots), allocated, contiguous "
                       "and 16-byte aligned");
        }
        if (view.idx_fp8 && (c.index_scale.dtype != DType::FP32 || !shape_is(c.index_scale, {view.cap, view.slots}) ||
                             !c.index_scale.is_contiguous() || c.index_scale.data == nullptr)) {
            reject(op, "an FP8 index_k needs index_scale FP32 [capacity, slots], contiguous");
        }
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

// Tensor-core scoring needs mma.sync m16n8k16 with FP16/BF16 inputs (sm_80+). Cached per device.
bool tensor_core_scores() {
    static std::atomic<int> major[64] = {};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 64) { return false; }
    int m = major[dev].load(std::memory_order_relaxed);
    if (m == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev));
        major[dev].store(m, std::memory_order_relaxed);
    }
    return m >= 8;
}

// Four E4M3 codes (one word, lowest byte first) as FP32 values times 2^-8, exactly: the code's 7 magnitude bits
// placed at FP16 bits 7..13 are an FP16 with the same mantissa and the exponent bias 15 instead of 7 (subnormals
// included), and the sign moves to bit 15.
__device__ __forceinline__ void e4m3x4_scaled(unsigned w, float* out) {
    const unsigned x  = __byte_perm(w, 0u, 0x1404); // bytes: 0, c0, 0, c1
    const unsigned y  = __byte_perm(w, 0u, 0x3424); // bytes: 0, c2, 0, c3
    const unsigned hx = (x & 0x80008000u) | ((x & 0x7f007f00u) >> 1);
    const unsigned hy = (y & 0x80008000u) | ((y & 0x7f007f00u) >> 1);
    const float2 a    = __half22float2(*reinterpret_cast<const __half2*>(&hx));
    const float2 b    = __half22float2(*reinterpret_cast<const __half2*>(&hy));
    out[0] = a.x;
    out[1] = a.y;
    out[2] = b.x;
    out[3] = b.y;
}

// The same as two packed FP16 pairs (for tensor-core operands).
__device__ __forceinline__ uint2 e4m3x4_half_scaled(unsigned w) {
    const unsigned x = __byte_perm(w, 0u, 0x1404);
    const unsigned y = __byte_perm(w, 0u, 0x3424);
    return make_uint2((x & 0x80008000u) | ((x & 0x7f007f00u) >> 1), (y & 0x80008000u) | ((y & 0x7f007f00u) >> 1));
}

// ------------------------------------------------------------------------------------------------- dsa_store

constexpr int kStoreThreads = 128; // one value of a 128-value block per thread

struct StoreArgs {
    const bf16* k;
    const bf16* v;
    const bf16* ik;
    std::int64_t k_stride, v_stride, ik_stride; // elements per token
    const std::int32_t* col_slot;
    const std::int32_t* col_pos;
    void* ck;
    void* cv;
    void* cik;
    float* k_scale;
    float* v_scale;
    float* ik_scale;
    std::int64_t cap;
    std::int64_t slots;
    bool kv_fp8, idx_fp8;
};

// grid (T, 5): blocks 0-1 the two halves of k, 2-3 of v, 4 the indexer key.
__global__ void __launch_bounds__(kStoreThreads) dsa_store_kernel(StoreArgs a) {
    __shared__ float block_amax[kStoreThreads / 32];
    const std::int64_t t    = blockIdx.x;
    const int g             = static_cast<int>(blockIdx.y);
    const int i             = static_cast<int>(threadIdx.x);
    const std::int64_t slot = a.col_slot[t];
    const std::int64_t pos  = a.col_pos[t];
    if (slot < 0 || slot >= a.slots || pos < 0 || pos >= a.cap) { return; } // uniform: skip a column outside
    const std::int64_t p = slot * a.cap + pos; // the cache column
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

constexpr int kQueryWidth       = kDsaIndexHeads * kDsaIndexDim; // 512
constexpr float kSqrtIndexWidth = 22.627416997969522f;          // sqrt(4 * 128)

// SIMT scoring: one key per thread, 8 columns per block.
constexpr int kScoreThreads = 256;
constexpr int kScoreQueries = 8;
// Tensor-core scoring: 32 columns x a chunk of 1024 keys per block, staged 32 keys at a time; 8 warps, warp w the
// 16 columns 16 (w & 1) .. and the 8 keys 8 (w >> 1) .. of each staged tile.
constexpr int kTcThreads    = 256;
constexpr int kTcRows       = 32;
constexpr int kTcKeys       = 32;
constexpr int kTcChunk      = 1024;
constexpr int kTcQStride    = kQueryWidth + 8;   // halves: 1040-byte rows, ldmatrix conflict-free
constexpr int kTcKStride    = kDsaIndexDim + 8;  // halves: 272-byte rows
constexpr int kTcMinRows    = 16;                // groups with fewer columns score on the SIMT path
// The radix select.
constexpr int kSelThreads   = 256;
constexpr int kMaxSplits    = 64;   // blocks per column in the radix passes
constexpr int kMinSplitKeys = 2048;
constexpr int kTargetBlocks = 160;  // about two waves of an 80-SM card
constexpr int kBins         = 4096; // the 12-bit digits; the last digit has 8 bits (256 bins)
constexpr int kStateWords   = 4;    // per column: prefix / threshold, remaining, ticket, unused

struct SplitPlan {
    std::int64_t split_keys = 0;
    int splits              = 1;
};

// Splits each column's keys over enough blocks to fill the card, at least kMinSplitKeys keys per block.
SplitPlan split_plan(std::int64_t rows, std::int64_t max_keys) {
    SplitPlan p;
    const std::int64_t want = std::max<std::int64_t>(1, kTargetBlocks / std::max<std::int64_t>(rows, 1));
    std::int64_t keys = (max_keys + want - 1) / want;
    keys = std::max<std::int64_t>({keys, kMinSplitKeys, (max_keys + kMaxSplits - 1) / kMaxSplits});
    keys = (keys + kSelThreads - 1) / kSelThreads * kSelThreads;
    p.split_keys = keys;
    p.splits     = static_cast<int>((max_keys + keys - 1) / keys);
    return p;
}

// The most splits any group size can use for max_keys (so the layout grows monotonically with rows).
int max_splits(std::int64_t max_keys) {
    return static_cast<int>(std::min<std::int64_t>(kMaxSplits, (max_keys + kMinSplitKeys - 1) / kMinSplitKeys));
}

struct SelectLayout {
    std::size_t scores = 0, hist = 0, state = 0, split_hist = 0, split_above = 0, split_offsets = 0, total = 0;
    std::int64_t key_stride = 0;
    int split_stride        = 0; // splits per column in the per-split arrays
};

SelectLayout select_layout(std::int64_t rows, std::int64_t max_keys) {
    SelectLayout l;
    l.key_stride   = (max_keys + 63) / 64 * 64;
    l.split_stride = max_splits(max_keys);
    std::size_t at = 0;
    auto take = [&](std::size_t& field, std::size_t bytes) {
        field = at;
        at += align256(bytes);
    };
    const auto r = static_cast<std::size_t>(rows);
    const auto s = static_cast<std::size_t>(l.split_stride);
    take(l.scores, r * static_cast<std::size_t>(l.key_stride) * 4);
    take(l.hist, r * kBins * 4);
    take(l.state, r * kStateWords * 4);
    take(l.split_hist, r * s * 256 * 4);
    take(l.split_above, r * s * 4);
    take(l.split_offsets, r * s * 2 * 4);
    l.total = at;
    return l;
}

struct SelectArgs {
    const bf16* qi;       // [512, T]
    const bf16* wi;       // [4, T] with token stride wi_stride
    std::int64_t wi_stride;
    const void* index_k;  // FP8 or BF16 [128, cap, slots]
    const float* index_scale; // [cap, slots]
    std::int64_t cap;
    int slots;
    const std::int32_t* col_slot;
    const std::int32_t* col_pos;
    float* scores;        // [rows][key_stride]
    std::int64_t key_stride;
    unsigned* hist;       // [rows][kBins]: the 12-bit passes' histograms (zero between passes)
    unsigned* state;      // [rows][kStateWords]
    unsigned* split_hist;    // [rows][split_stride][256]: the last pass's per-split histograms
    unsigned* split_above;   // [rows][split_stride]: keys above the 24-bit prefix per split
    unsigned* split_offsets; // [rows][split_stride][2]: threshold keys before the split, output slot of the split
    int split_stride;
    std::int32_t* indices;   // [T][top_k]
    std::int32_t* counts;    // [T]
    std::int64_t t0;         // the group's first column
    int rows;                // columns in the group
    int top_k;
    int max_keys;
    int splits;
    std::int64_t split_keys;
};

struct Column {
    int slot;
    int n; // visible keys (0 for a column outside the cache)
};

__device__ __forceinline__ Column column(const SelectArgs& a, int r) {
    const std::int64_t t = a.t0 + r;
    const int slot       = a.col_slot[t];
    const int pos        = a.col_pos[t];
    Column c{slot, 0};
    if (slot >= 0 && slot < a.slots && pos >= 0) { c.n = min(pos, a.max_keys - 1) + 1; }
    return c;
}

// Run by every scoring block before anything else: resets the selection state of the group's columns
// [r_begin, r_end) (the histograms spread over the blocks of the group, the rest by blockIdx.x == 0), writes their
// counts and, for the columns that keep every visible key, their index lists.
__device__ void select_init(const SelectArgs& a, int r_begin, int r_end) {
    const int tid = static_cast<int>(threadIdx.x), nthreads = static_cast<int>(blockDim.x);
    const int x = static_cast<int>(blockIdx.x), gx = static_cast<int>(gridDim.x);
    for (int r = r_begin; r < r_end; ++r) {
        unsigned* h = a.hist + static_cast<std::int64_t>(r) * kBins;
        for (int w = x * nthreads + tid; w < kBins; w += gx * nthreads) { h[w] = 0u; }
    }
    if (x != 0) { return; }
    for (int r = r_begin; r < r_end; ++r) {
        const Column c       = column(a, r);
        const std::int64_t t = a.t0 + r;
        if (tid == 0) {
            unsigned* st = a.state + static_cast<std::int64_t>(r) * kStateWords;
            st[0]        = 0u;
            st[1]        = static_cast<unsigned>(a.top_k);
            st[2]        = 0u;
            a.counts[t]  = min(c.n, a.top_k);
        }
        if (c.n <= a.top_k) {
            std::int32_t* out = a.indices + t * a.top_k;
            for (int j = tid; j < a.top_k; j += nthreads) { out[j] = j < c.n ? j : -1; }
        }
    }
}

// grid (ceil(max_keys / 256), ceil(rows / 8)), one key per thread: score(r, s) of every visible key of every
// column that sees more than top_k keys. A key is loaded once for a run of consecutive columns of the same slot.
template <bool Fp8>
__global__ void __launch_bounds__(kScoreThreads) dsa_score_simt_kernel(SelectArgs a) {
    __shared__ __align__(16) float sq[kScoreQueries][kQueryWidth]; // 16 KB: the queries as scored
    __shared__ float sw[kScoreQueries][kDsaIndexHeads];
    __shared__ int sslot[kScoreQueries], sn[kScoreQueries];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int r0 = static_cast<int>(blockIdx.y) * kScoreQueries;
    const int nq = min(kScoreQueries, a.rows - r0);
    select_init(a, r0, r0 + nq);
    if (tid < kScoreQueries) {
        const Column c = tid < nq ? column(a, r0 + tid) : Column{-1, 0};
        sslot[tid]     = c.slot;
        sn[tid]        = c.n > a.top_k ? c.n : 0; // keys to score (0: none)
    }
    __syncthreads();
    int nmax = 0;
#pragma unroll
    for (int q = 0; q < kScoreQueries; ++q) { nmax = max(nmax, sn[q]); }
    const std::int64_t s0 = static_cast<std::int64_t>(blockIdx.x) * kScoreThreads;
    if (s0 >= nmax) { return; } // uniform

    // Warp w codes column w's query (per head, as the keys) and weights.
    if (warp < nq && sn[warp] > 0) {
        const std::int64_t t = a.t0 + r0 + warp;
#pragma unroll
        for (int h = 0; h < kDsaIndexHeads; ++h) {
            const bf16* src = a.qi + t * kQueryWidth + h * kDsaIndexDim;
            float* dst      = &sq[warp][h * kDsaIndexDim];
            float x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { x[j] = __bfloat162float(src[lane + 32 * j]); }
            if constexpr (Fp8) {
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
            if (lane == 0) { sw[warp][h] = __bfloat162float(a.wi[t * a.wi_stride + h]) / kSqrtIndexWidth; }
        }
    }
    __syncthreads();
    const std::int64_t s = s0 + tid;
    if (s >= nmax) { return; }

    float acc[kScoreQueries][kDsaIndexHeads];
#pragma unroll
    for (int q = 0; q < kScoreQueries; ++q) {
#pragma unroll
        for (int h = 0; h < kDsaIndexHeads; ++h) { acc[q][h] = 0.0f; }
    }
#pragma unroll 1
    for (int d0 = 0; d0 < kDsaIndexDim; d0 += 16) {
        float kv[16];
        int loaded = -1;
#pragma unroll
        for (int q = 0; q < kScoreQueries; ++q) {
            if (q >= nq) { break; }
            if (s >= sn[q]) { continue; }
            const int slot = sslot[q];
            if (slot != loaded) { // the same for every column of a run of one slot: read once
                loaded = slot;
                const std::int64_t row = static_cast<std::int64_t>(slot) * a.cap + s;
                if constexpr (Fp8) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(a.index_k) +
                                                                      row * kDsaIndexDim + d0);
                    e4m3x4_scaled(raw.x, kv);
                    e4m3x4_scaled(raw.y, kv + 4);
                    e4m3x4_scaled(raw.z, kv + 8);
                    e4m3x4_scaled(raw.w, kv + 12);
                } else {
                    const uint4* src =
                        reinterpret_cast<const uint4*>(static_cast<const bf16*>(a.index_k) + row * kDsaIndexDim + d0);
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint4 raw = src[half];
                        const bf162* p  = reinterpret_cast<const bf162*>(&raw);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f           = __bfloat1622float2(p[j]);
                            kv[half * 8 + 2 * j]     = f.x;
                            kv[half * 8 + 2 * j + 1] = f.y;
                        }
                    }
                }
            }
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
#pragma unroll
    for (int q = 0; q < kScoreQueries; ++q) {
        if (q >= nq) { break; }
        if (s >= sn[q]) { continue; }
        // FP8 keys were read as code * 2^-8: the key's scale times 2^8 restores them (exact powers of two).
        const float key_scale =
            Fp8 ? a.index_scale[static_cast<std::int64_t>(sslot[q]) * a.cap + s] * 256.0f : 1.0f;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < kDsaIndexHeads; ++h) { score = fmaf(sw[q][h], fmaxf(acc[q][h] * key_scale, 0.0f), score); }
        a.scores[static_cast<std::int64_t>(r0 + q) * a.key_stride + s] = score;
    }
}

// grid (ceil(max_keys / kTcChunk), ceil(rows / 32)): the same scores with the q . k dot products on tensor cores.
// FP8: the operands are the E4M3 codes as FP16 (the query's code, the key's code * 2^-8; both exact), so every
// product is exact and only the FP32 accumulation order differs from the SIMT path; the two power-of-two scales are
// applied after. BF16 stores: BF16 operands as they are. Columns of different slots in one tile are scored one slot
// run at a time (each run's keys read once). sm_80+ only (the host never launches it on older cards).
template <bool Fp8>
__global__ void __launch_bounds__(kTcThreads) dsa_score_tc_kernel(SelectArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) std::uint16_t sq[kTcRows * kTcQStride]; // 33 KB: the queries' operands
    __shared__ __align__(16) std::uint16_t sk[kTcKeys * kTcKStride]; // 8.5 KB: one tile of keys
    __shared__ float sqs[kTcRows][kDsaIndexHeads];                   // query scales (FP8)
    __shared__ float sw[kTcRows][kDsaIndexHeads];
    __shared__ float sks[kTcKeys];                                   // key scales * 2^8 (FP8)
    __shared__ int sslot[kTcRows], sn[kTcRows];
    __shared__ int seg_begin[kTcRows + 1];
    __shared__ int nseg;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int r0 = static_cast<int>(blockIdx.y) * kTcRows;
    const int nq = min(kTcRows, a.rows - r0);
    select_init(a, r0, r0 + nq);
    if (tid < kTcRows) {
        const Column c = tid < nq ? column(a, r0 + tid) : Column{-1, 0};
        sslot[tid]     = c.slot;
        sn[tid]        = c.n > a.top_k ? c.n : 0;
    }
    __syncthreads();
    int nmax = 0;
#pragma unroll 8
    for (int r = 0; r < kTcRows; ++r) { nmax = max(nmax, sn[r]); }
    const int c0 = static_cast<int>(blockIdx.x) * kTcChunk;
    if (c0 >= nmax) { return; } // uniform

    // Stage the raw BF16 queries (zeros past the group).
    for (int i = tid; i < kTcRows * (kQueryWidth / 8); i += kTcThreads) {
        const int r = i / (kQueryWidth / 8), c = i % (kQueryWidth / 8);
        uint4 v     = make_uint4(0u, 0u, 0u, 0u);
        if (r < nq) { v = reinterpret_cast<const uint4*>(a.qi + (a.t0 + r0 + r) * kQueryWidth)[c]; }
        *reinterpret_cast<uint4*>(&sq[r * kTcQStride + c * 8]) = v;
    }
    if (tid < kTcRows * kDsaIndexHeads) {
        const int r = tid / kDsaIndexHeads, h = tid % kDsaIndexHeads;
        sw[r][h]    = r < nq ? __bfloat162float(a.wi[(a.t0 + r0 + r) * a.wi_stride + h]) / kSqrtIndexWidth : 0.0f;
        sqs[r][h]   = 1.0f;
    }
    if (tid == 0) {
        int k = 0;
        for (int r = 0; r < nq; ++r) {
            if (r == 0 || sslot[r] != sslot[r - 1]) { seg_begin[k++] = r; }
        }
        seg_begin[k] = nq;
        nseg         = k;
    }
    __syncthreads();
    if constexpr (Fp8) {
        // Code each (column, head) block of 128 as the keys are coded; the operand is the code's value (FP16).
        for (int pair = warp; pair < kTcRows * kDsaIndexHeads; pair += kTcThreads / 32) {
            const int r = pair / kDsaIndexHeads, h = pair % kDsaIndexHeads;
            std::uint16_t* row = &sq[r * kTcQStride + h * kDsaIndexDim];
            float x[4];
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = __bfloat162float(__ushort_as_bfloat16(row[lane + 32 * j]));
                amax = fmaxf(amax, fabsf(x[j]));
            }
            amax        = fmaxf(warp_max(amax), cdc::kIndexerAmaxFloor);
            const int e = cdc::block_exponent(amax);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                row[lane + 32 * j] = __half_as_ushort(__float2half_rn(cdc::decode_e4m3(cdc::encode_e4m3(x[j], e))));
            }
            if (lane == 0) { sqs[r][h] = cdc::exponent_scale(e); }
        }
        __syncthreads();
    }

    const int mi = warp & 1, ni = warp >> 1;
    const int g = lane >> 2, tq = lane & 3;
    const int row_a = mi * 16 + g, row_b = row_a + 8;
    const int key_a = ni * 8 + 2 * tq; // and key_a + 1
    const unsigned sq_base = static_cast<unsigned>(__cvta_generic_to_shared(sq));
    const unsigned sk_base = static_cast<unsigned>(__cvta_generic_to_shared(sk));
    const unsigned a_addr  = sq_base + static_cast<unsigned>(((mi * 16 + (lane & 15)) * kTcQStride + (lane >> 4) * 8) * 2);
    const unsigned b_addr  = sk_base + static_cast<unsigned>(((ni * 8 + (lane & 7)) * kTcKStride + ((lane >> 3) & 1) * 8) * 2);

    for (int seg = 0; seg < nseg; ++seg) {
        const int ra = seg_begin[seg], rb = seg_begin[seg + 1];
        const int slot = sslot[ra];
        int seg_n      = 0;
        for (int r = ra; r < rb; ++r) { seg_n = max(seg_n, sn[r]); }
        const int end = min(c0 + kTcChunk, seg_n);
        const std::int64_t slot_base = static_cast<std::int64_t>(slot) * a.cap;
        for (int k0 = c0; k0 < end; k0 += kTcKeys) { // uniform
            // Stage 32 keys as FP16 / BF16 operands; keys past `end` are zeros (never read beyond the capacity).
            {
                const int key = tid >> 3, part = tid & 7; // 16 values per thread
                const int s   = k0 + key;
                uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = lo;
                if (s < end) {
                    if constexpr (Fp8) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(
                            static_cast<const std::uint8_t*>(a.index_k) + (slot_base + s) * kDsaIndexDim + part * 16);
                        const uint2 h0 = e4m3x4_half_scaled(raw.x), h1 = e4m3x4_half_scaled(raw.y);
                        const uint2 h2 = e4m3x4_half_scaled(raw.z), h3 = e4m3x4_half_scaled(raw.w);
                        lo = make_uint4(h0.x, h0.y, h1.x, h1.y);
                        hi = make_uint4(h2.x, h2.y, h3.x, h3.y);
                    } else {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            static_cast<const bf16*>(a.index_k) + (slot_base + s) * kDsaIndexDim + part * 16);
                        lo = src[0];
                        hi = src[1];
                    }
                }
                uint4* dst = reinterpret_cast<uint4*>(&sk[key * kTcKStride + part * 16]);
                dst[0]     = lo;
                dst[1]     = hi;
                if (tid < kTcKeys) {
                    const int s2 = k0 + tid;
                    sks[tid]     = Fp8 ? (s2 < end ? a.index_scale[slot_base + s2] * 256.0f : 0.0f) : 1.0f;
                }
            }
            __syncthreads();
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
            for (int h = 0; h < kDsaIndexHeads; ++h) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < kDsaIndexDim / 16; ++kk) {
                    unsigned a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, a_addr + static_cast<unsigned>((h * kDsaIndexDim + kk * 16) * 2));
                    ldmatrix_x2(b0, b1, b_addr + static_cast<unsigned>(kk * 16 * 2));
                    if constexpr (Fp8) {
                        mma_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                    } else {
                        mma_bf16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = i < 2 ? row_a : row_b;
                    const int key = key_a + (i & 1);
                    const float dot = Fp8 ? acc[i] * sqs[row][h] * sks[key] : acc[i];
                    sc[i]           = fmaf(sw[row][h], fmaxf(dot, 0.0f), sc[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = i < 2 ? row_a : row_b;
                const int s   = k0 + key_a + (i & 1);
                if (row >= ra && row < rb && s < sn[row]) {
                    a.scores[static_cast<std::int64_t>(r0 + row) * a.key_stride + s] = sc[i];
                }
            }
            __syncthreads(); // the tile is restaged next round
        }
    }
#else
    // The host launches the SIMT kernel below sm_80. (The references keep the sm_70 compile free of unused warnings.)
    (void)a;
    (void)e4m3x4_half_scaled(kTcKeys + kTcQStride + kTcKStride);
    __trap();
#endif
}

// The radix passes. Pass 0: digit = key bits 31..20 (4096 bins); pass 1: bits 19..8 among keys matching the chosen
// top 12 bits; pass 2: bits 7..0 among keys matching the top 24. grid (splits, rows), one split of a column's keys
// per block. The last block of a column (ticket) picks the digit holding the remaining rank; after pass 2 the state
// is (threshold key, how many keys equal to it to keep) and the split offsets are ready for the write.
template <int Pass>
__global__ void __launch_bounds__(kSelThreads) dsa_radix_kernel(SelectArgs a) {
    constexpr int Bins     = Pass == 2 ? 256 : kBins;
    constexpr int Shift    = Pass == 0 ? 20 : (Pass == 1 ? 8 : 0);
    constexpr unsigned Mask = Pass == 0 ? 0u : (Pass == 1 ? 0xfff00000u : 0xffffff00u);
    constexpr int PerThread = Bins / kSelThreads;
    __shared__ unsigned bins[Bins];
    __shared__ unsigned totals[kSelThreads];
    __shared__ unsigned split_above[kMaxSplits], split_at[kMaxSplits];
    __shared__ unsigned warp_sums[kSelThreads / 32];
    __shared__ int is_last, chosen_thread;
    __shared__ unsigned chosen_above;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int r     = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.x);
    const int n     = column(a, r).n;
    if (n <= a.top_k) { return; }
    const int parts = static_cast<int>((n + a.split_keys - 1) / a.split_keys);
    if (split >= parts) { return; }
    unsigned* st = a.state + static_cast<std::int64_t>(r) * kStateWords;

    for (int i = tid; i < Bins; i += kSelThreads) { bins[i] = 0u; }
    __syncthreads();
    const unsigned prefix = st[0];
    const std::int64_t b  = static_cast<std::int64_t>(split) * a.split_keys;
    const std::int64_t e  = min(static_cast<std::int64_t>(n), b + a.split_keys);
    const float* row      = a.scores + static_cast<std::int64_t>(r) * a.key_stride;
    unsigned above = 0u;
    for (std::int64_t s = b + tid; s < e; s += kSelThreads) {
        const unsigned key = cdc::order_key(row[s]);
        if ((key & Mask) == prefix) { atomicAdd(&bins[(key >> Shift) & (Bins - 1)], 1u); }
        if constexpr (Pass == 2) { above += (key & Mask) > prefix ? 1u : 0u; }
    }
    __syncthreads();
    if constexpr (Pass < 2) {
        unsigned* h = a.hist + static_cast<std::int64_t>(r) * kBins;
        for (int i = tid; i < Bins; i += kSelThreads) {
            const unsigned c = bins[i];
            if (c != 0u) { atomicAdd(&h[i], c); }
        }
    } else {
        const std::int64_t at = static_cast<std::int64_t>(r) * a.split_stride + split;
        a.split_hist[at * 256 + tid] = bins[tid];
        above = warp_sum(above);
        if (lane == 0) { warp_sums[warp] = above; }
        __syncthreads();
        if (tid == 0) {
            unsigned total = 0u;
            for (int w = 0; w < kSelThreads / 32; ++w) { total += warp_sums[w]; }
            a.split_above[at] = total;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) { is_last = atomicAdd(&st[2], 1u) == static_cast<unsigned>(parts - 1) ? 1 : 0; }
    __syncthreads();
    if (!is_last) { return; }
    __threadfence();

    // The last block: the column's full histogram, then the digit holding rank `remaining` from the top.
    const unsigned remaining = __ldcg(&st[1]);
    unsigned local[PerThread];
    unsigned sum = 0u;
    if constexpr (Pass < 2) {
        unsigned* h = a.hist + static_cast<std::int64_t>(r) * kBins;
#pragma unroll
        for (int i = 0; i < PerThread; ++i) {
            local[i] = __ldcg(&h[tid * PerThread + i]);
            sum += local[i];
            h[tid * PerThread + i] = 0u; // zero for the next pass
        }
    } else {
        const unsigned* sh = a.split_hist + static_cast<std::int64_t>(r) * a.split_stride * 256;
        for (int j = 0; j < parts; ++j) { sum += __ldcg(&sh[j * 256 + tid]); }
        local[0] = sum;
    }
    totals[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        unsigned cum = 0u;
        int t        = kSelThreads - 1;
        for (; t > 0; --t) {
            if (remaining <= cum + totals[t]) { break; }
            cum += totals[t];
        }
        chosen_thread = t;
        chosen_above  = cum;
    }
    __syncthreads();
    __shared__ unsigned digit_s, remaining_s;
    if (tid == chosen_thread) {
        unsigned cum = chosen_above;
        int i        = PerThread - 1;
        for (; i > 0; --i) {
            if (remaining <= cum + local[i]) { break; }
            cum += local[i];
        }
        const unsigned digit = static_cast<unsigned>(tid * PerThread + i);
        st[0]       = prefix | (digit << Shift);
        st[1]       = remaining - cum;
        st[2]       = 0u; // the next pass's ticket
        digit_s     = digit;
        remaining_s = remaining - cum;
    }
    if constexpr (Pass == 2) {
        __syncthreads();
        // Per split: keys above the threshold and keys equal to it; then each split's output offsets.
        const unsigned digit  = digit_s;
        const unsigned* sh    = a.split_hist + static_cast<std::int64_t>(r) * a.split_stride * 256;
        const unsigned* sa    = a.split_above + static_cast<std::int64_t>(r) * a.split_stride;
        for (int j = warp; j < parts; j += kSelThreads / 32) {
            unsigned up = 0u;
            for (int bin = lane; bin < 256; bin += 32) { up += bin > static_cast<int>(digit) ? __ldcg(&sh[j * 256 + bin]) : 0u; }
            up = warp_sum(up);
            if (lane == 0) {
                split_above[j] = __ldcg(&sa[j]) + up;
                split_at[j]    = __ldcg(&sh[j * 256 + digit]);
            }
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned keep = remaining_s;
            unsigned* off       = a.split_offsets + static_cast<std::int64_t>(r) * a.split_stride * 2;
            unsigned up = 0u, at = 0u;
            for (int j = 0; j < parts; ++j) {
                off[j * 2]     = at;                             // threshold keys in earlier splits
                off[j * 2 + 1] = up + (at < keep ? at : keep);   // output slot of the split's first kept key
                up += split_above[j];
                at += split_at[j];
            }
        }
    }
}

// grid (splits, rows): every key above the threshold is kept, and the first `remaining` keys equal to it in
// position order; each split writes its kept positions in ascending order from its offset.
__global__ void __launch_bounds__(kSelThreads) dsa_split_write_kernel(SelectArgs a) {
    __shared__ unsigned warp_at[kSelThreads / 32];
    __shared__ unsigned warp_kept[kSelThreads / 32];
    const int r     = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.x);
    const int n     = column(a, r).n;
    if (n <= a.top_k) { return; }
    const int parts = static_cast<int>((n + a.split_keys - 1) / a.split_keys);
    if (split >= parts) { return; }
    const unsigned* st       = a.state + static_cast<std::int64_t>(r) * kStateWords;
    const unsigned threshold = st[0];
    const unsigned remaining = st[1];
    const unsigned* offsets  = a.split_offsets + (static_cast<std::int64_t>(r) * a.split_stride + split) * 2;
    unsigned at_base         = offsets[0];
    unsigned out_base        = offsets[1];
    const std::int64_t b     = static_cast<std::int64_t>(split) * a.split_keys;
    const std::int64_t e     = min(static_cast<std::int64_t>(n), b + a.split_keys);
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

constexpr int kAttnThreads   = 256; // 8 warps x 2 heads
constexpr int kAttnChunk     = 32;  // keys staged per round
constexpr int kKStride       = kDsaHeadDim + 2; // padded K rows: lane j reads row j without bank conflicts
constexpr int kMaxAttnSplits = 64;
constexpr int kQWidth        = kDsaHeads * kDsaHeadDim; // 4096

struct AttnArgs {
    const bf16* q;
    const void* k;
    const void* v;
    const float* k_scale;
    const float* v_scale;
    const std::int32_t* col_slot;
    const std::int32_t* indices;
    const std::int32_t* counts;
    bf16* out;
    float* part_acc; // [T][splits][16][256]
    float* part_ml;  // [T][splits][16][2]
    std::int64_t cap;
    std::int64_t slots;
    std::int64_t t_offset;
    int top_k;
    int splits;
    int split_keys;
};

template <bool Fp8>
__device__ __forceinline__ void stage_row(const void* base, const float* scales, std::int64_t pos, int part, bf16* dst) {
    // 32 values (dims 32 part .. 32 part + 31) of cache column pos, dequantized to BF16 (exact: an E4M3 value times a
    // power of two has at most 4 significant bits).
    bf162* d2 = reinterpret_cast<bf162*>(dst);
    if constexpr (Fp8) {
        const uint4* src  = reinterpret_cast<const uint4*>(static_cast<const std::uint8_t*>(base) + pos * kDsaHeadDim + part * 32);
        const float scale = scales[pos * 2 + (part >> 2)] * 256.0f; // the codes are read as code * 2^-8
        const uint4 raw[2] = {src[0], src[1]};
        const unsigned* w  = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float f[4];
            e4m3x4_scaled(w[i], f);
            d2[2 * i]     = __floats2bfloat162_rn(f[0] * scale, f[1] * scale);
            d2[2 * i + 1] = __floats2bfloat162_rn(f[2] * scale, f[3] * scale);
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

// grid (splits, tokens): one column's 16 heads over one split of its selected keys.
template <bool Fp8>
__global__ void __launch_bounds__(kAttnThreads) dsa_attention_kernel(AttnArgs a) {
    __shared__ __align__(16) bf16 sq[kQWidth];                    // 8 KB
    __shared__ __align__(16) bf16 sk[kAttnChunk * kKStride];      // 16.1 KB
    __shared__ __align__(16) bf16 sv[kAttnChunk * kDsaHeadDim];   // 16 KB
    const std::int64_t t = a.t_offset + blockIdx.y;
    const int split      = static_cast<int>(blockIdx.x);
    const std::int64_t slot = a.col_slot[t];
    const bool valid_slot   = slot >= 0 && slot < a.slots;
    const int count      = valid_slot ? a.counts[t] : 0;
    const int begin      = split * a.split_keys;
    const int end        = min(count, begin + a.split_keys);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int h0 = warp * 2;
    const std::int64_t base = valid_slot ? slot * a.cap : 0; // the slot's first cache column

    if (begin < end) {
        const uint4* qsrc = reinterpret_cast<const uint4*>(a.q + t * kQWidth);
        for (int i = tid; i < kQWidth / 8; i += kAttnThreads) { reinterpret_cast<uint4*>(sq)[i] = qsrc[i]; }
    }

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
                const std::int64_t pos = base + sel[c0 + j];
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
    const std::int64_t part = t * a.splits + split; // t is the call's column index
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float4* pa = reinterpret_cast<float4*>(a.part_acc + (part * kDsaHeads + h0 + hh) * kDsaHeadDim + lane * 8);
        pa[0]      = make_float4(acc[hh][0], acc[hh][1], acc[hh][2], acc[hh][3]);
        pa[1]      = make_float4(acc[hh][4], acc[hh][5], acc[hh][6], acc[hh][7]);
        if (lane == 0) {
            float* ml = a.part_ml + (part * kDsaHeads + h0 + hh) * 2;
            ml[0]     = m[hh];
            ml[1]     = l[hh];
        }
    }
}

// grid (tokens, 16 heads), 256 threads (one per dim): merges the splits' partial softmaxes.
__global__ void __launch_bounds__(kDsaHeadDim) dsa_attention_combine_kernel(AttnArgs a) {
    __shared__ float weight[kMaxAttnSplits];
    __shared__ float inv_den;
    const std::int64_t t = a.t_offset + blockIdx.x;
    const int h          = static_cast<int>(blockIdx.y);
    const int d          = static_cast<int>(threadIdx.x);
    if (d < 32) {
        float mx = -INFINITY;
        for (int j = d; j < a.splits; j += 32) { mx = fmaxf(mx, a.part_ml[((t * a.splits + j) * kDsaHeads + h) * 2]); }
        mx        = warp_max(mx);
        float den = 0.0f;
        for (int j = d; j < a.splits; j += 32) {
            const float* ml = a.part_ml + ((t * a.splits + j) * kDsaHeads + h) * 2;
            const float w   = mx > -INFINITY ? expf(ml[0] - mx) : 0.0f; // 0 for an empty split
            weight[j]       = w;
            den += w * ml[1];
        }
        den = warp_sum(den);
        if (d == 0) { inv_den = den > 0.0f ? 1.0f / den : 0.0f; }
    }
    __syncthreads();
    float num = 0.0f;
    for (int j = 0; j < a.splits; ++j) {
        const float w = weight[j];
        if (w != 0.0f) { num += w * a.part_acc[((t * a.splits + j) * kDsaHeads + h) * kDsaHeadDim + d]; }
    }
    a.out[t * kQWidth + h * kDsaHeadDim + d] = __float2bfloat16_rn(num * inv_den);
}

struct AttnPlan {
    int splits     = 1;
    int split_keys = 0;
};

AttnPlan attention_plan(std::int64_t tokens, int top_k) {
    AttnPlan p;
    if (tokens < kTargetBlocks / 2) {
        const auto by_grid = static_cast<int>((kTargetBlocks + tokens - 1) / tokens);
        p.splits           = std::max(1, std::min({kMaxAttnSplits, by_grid, (top_k + kAttnChunk - 1) / kAttnChunk}));
    }
    p.split_keys = ((top_k + p.splits - 1) / p.splits + kAttnChunk - 1) / kAttnChunk * kAttnChunk;
    p.splits     = (top_k + p.split_keys - 1) / p.split_keys;
    return p;
}

// A call in column order takes the partition of one column, whatever its width: the partial sums are the same.
std::size_t attention_bytes(std::int64_t tokens, int top_k, bool column_order) {
    const AttnPlan p = attention_plan(column_order ? 1 : tokens, top_k);
    if (p.splits == 1) { return 0; }
    const auto parts = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(p.splits) * kDsaHeads;
    return align256(parts * kDsaHeadDim * 4) + parts * 2 * 4;
}

constexpr std::int64_t kMaxGridY = 65535;

} // namespace

// ------------------------------------------------------------------------------------------------- entry points

void dsa_store(const Tensor& k, const Tensor& v, const Tensor& index_k, const Tensor& col_slot, const Tensor& col_pos,
               DsaCache& cache, cudaStream_t stream) {
    constexpr const char* op = "dsa_store";
    const std::int64_t T     = k.ne[1];
    const std::int64_t ks    = token_stride(op, "k", k, kDsaHeadDim, T);
    const std::int64_t vs    = token_stride(op, "v", v, kDsaHeadDim, T);
    const std::int64_t is    = token_stride(op, "index_k", index_k, kDsaIndexDim, T);
    check_columns(op, col_slot, "col_slot", T);
    check_columns(op, col_pos, "col_pos", T);
    const CacheView view = check_cache(op, cache, true, true);
    if (T == 0) { return; }
    StoreArgs a{};
    a.k         = static_cast<const bf16*>(k.data);
    a.v         = static_cast<const bf16*>(v.data);
    a.ik        = static_cast<const bf16*>(index_k.data);
    a.k_stride  = ks;
    a.v_stride  = vs;
    a.ik_stride = is;
    a.col_slot  = static_cast<const std::int32_t*>(col_slot.data);
    a.col_pos   = static_cast<const std::int32_t*>(col_pos.data);
    a.ck        = cache.k.data;
    a.cv        = cache.v.data;
    a.cik       = cache.index_k.data;
    a.k_scale   = static_cast<float*>(cache.k_scale.data);
    a.v_scale   = static_cast<float*>(cache.v_scale.data);
    a.ik_scale  = static_cast<float*>(cache.index_scale.data);
    a.cap       = view.cap;
    a.slots     = view.slots;
    a.kv_fp8    = view.kv_fp8;
    a.idx_fp8   = view.idx_fp8;
    if (T > INT32_MAX) { reject(op, "too many columns"); }
    dsa_store_kernel<<<dim3(static_cast<unsigned>(T), 5), kStoreThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t dsa_select_workspace_bytes(std::int32_t rows, std::int32_t max_keys) {
    if (rows < 0 || max_keys < 1) { reject("dsa_select_workspace_bytes", "rows must be >= 0 and max_keys >= 1"); }
    return select_layout(std::max<std::int32_t>(rows, 1), max_keys).total;
}

void dsa_select(const Tensor& qi, const Tensor& wi, const DsaCache& cache, const Tensor& col_slot,
                const Tensor& col_pos, std::int32_t top_k, std::int32_t max_keys, Tensor& workspace, Tensor& indices,
                Tensor& counts, cudaStream_t stream, bool column_order) {
    constexpr const char* op = "dsa_select";
    const std::int64_t T     = qi.ne[2];
    if (qi.dtype != DType::BF16 || !shape_is(qi, {kDsaIndexDim, kDsaIndexHeads, T}) || !qi.is_contiguous() ||
        (T > 0 && (qi.data == nullptr || !aligned(qi.data, 16)))) {
        reject(op, "qi must be contiguous, 16-byte aligned BF16 [128, 4, T]");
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
    check_columns(op, col_slot, "col_slot", T);
    check_columns(op, col_pos, "col_pos", T);
    const CacheView view = check_cache(op, cache, false, true);
    if (max_keys < 1 || max_keys > view.cap) { reject(op, "max_keys must be in [1, capacity]"); }
    if (T == 0) { return; }

    // Columns per group: as many as the workspace holds (the layout grows monotonically with the rows).
    check_workspace(op, workspace, select_layout(1, max_keys).total);
    const auto avail = static_cast<std::size_t>(workspace.numel());
    std::int64_t lo = 1, hi = std::min<std::int64_t>(T, kMaxGridY);
    while (lo < hi) {
        const std::int64_t mid = (lo + hi + 1) / 2;
        if (select_layout(mid, max_keys).total <= avail) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const std::int64_t rows = lo;
    const SelectLayout l    = select_layout(rows, max_keys);
    auto* base              = static_cast<std::uint8_t*>(workspace.data);
    const bool tc_capable   = !column_order && tensor_core_scores(); // the tensor cores add in another order

    SelectArgs a{};
    a.qi            = static_cast<const bf16*>(qi.data);
    a.wi            = static_cast<const bf16*>(wi.data);
    a.wi_stride     = ws;
    a.index_k       = cache.index_k.data;
    a.index_scale   = static_cast<const float*>(cache.index_scale.data);
    a.cap           = view.cap;
    a.slots         = static_cast<int>(view.slots);
    a.col_slot      = static_cast<const std::int32_t*>(col_slot.data);
    a.col_pos       = static_cast<const std::int32_t*>(col_pos.data);
    a.scores        = reinterpret_cast<float*>(base + l.scores);
    a.key_stride    = l.key_stride;
    a.hist          = reinterpret_cast<unsigned*>(base + l.hist);
    a.state         = reinterpret_cast<unsigned*>(base + l.state);
    a.split_hist    = reinterpret_cast<unsigned*>(base + l.split_hist);
    a.split_above   = reinterpret_cast<unsigned*>(base + l.split_above);
    a.split_offsets = reinterpret_cast<unsigned*>(base + l.split_offsets);
    a.split_stride  = l.split_stride;
    a.indices       = static_cast<std::int32_t*>(indices.data);
    a.counts        = static_cast<std::int32_t*>(counts.data);
    a.top_k         = top_k;
    a.max_keys      = max_keys;
    const SplitPlan plan = split_plan(rows, max_keys);
    a.split_keys    = plan.split_keys;
    a.splits        = plan.splits;
    const bool select_needed = max_keys > top_k; // otherwise every column keeps all its keys

    for (std::int64_t t0 = 0; t0 < T; t0 += rows) {
        const auto n_rows = static_cast<int>(std::min<std::int64_t>(rows, T - t0));
        a.t0              = t0;
        a.rows            = n_rows;
        if (tc_capable && n_rows >= kTcMinRows) {
            const dim3 grid(static_cast<unsigned>((max_keys + kTcChunk - 1) / kTcChunk),
                            static_cast<unsigned>((n_rows + kTcRows - 1) / kTcRows));
            if (view.idx_fp8) {
                dsa_score_tc_kernel<true><<<grid, kTcThreads, 0, stream>>>(a);
            } else {
                dsa_score_tc_kernel<false><<<grid, kTcThreads, 0, stream>>>(a);
            }
        } else {
            const dim3 grid(static_cast<unsigned>((max_keys + kScoreThreads - 1) / kScoreThreads),
                            static_cast<unsigned>((n_rows + kScoreQueries - 1) / kScoreQueries));
            if (view.idx_fp8) {
                dsa_score_simt_kernel<true><<<grid, kScoreThreads, 0, stream>>>(a);
            } else {
                dsa_score_simt_kernel<false><<<grid, kScoreThreads, 0, stream>>>(a);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        if (!select_needed) { continue; }
        const dim3 split_grid(static_cast<unsigned>(a.splits), static_cast<unsigned>(n_rows));
        dsa_radix_kernel<0><<<split_grid, kSelThreads, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        dsa_radix_kernel<1><<<split_grid, kSelThreads, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        dsa_radix_kernel<2><<<split_grid, kSelThreads, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        dsa_split_write_kernel<<<split_grid, kSelThreads, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    }
}

std::size_t dsa_attention_workspace_bytes(std::int32_t T, std::int32_t top_k, bool column_order) {
    if (T < 0 || top_k < 1 || top_k > kDsaMaxTopK) { reject("dsa_attention_workspace_bytes", "bad size"); }
    return T == 0 ? 0 : attention_bytes(T, top_k, column_order);
}

void dsa_attention(const Tensor& q, const DsaCache& cache, const Tensor& col_slot, const Tensor& indices,
                   const Tensor& counts, Tensor& workspace, Tensor& out, cudaStream_t stream, bool column_order) {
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
    check_columns(op, col_slot, "col_slot", T);
    const CacheView view = check_cache(op, cache, true, false);
    if (T == 0) { return; }
    const AttnPlan plan    = attention_plan(column_order ? 1 : T, static_cast<int>(top_k));
    const std::size_t need = attention_bytes(T, static_cast<int>(top_k), column_order);
    check_workspace(op, workspace, need);

    AttnArgs a{};
    a.q          = static_cast<const bf16*>(q.data);
    a.k          = cache.k.data;
    a.v          = cache.v.data;
    a.k_scale    = static_cast<const float*>(cache.k_scale.data);
    a.v_scale    = static_cast<const float*>(cache.v_scale.data);
    a.col_slot   = static_cast<const std::int32_t*>(col_slot.data);
    a.indices    = static_cast<const std::int32_t*>(indices.data);
    a.counts     = static_cast<const std::int32_t*>(counts.data);
    a.out        = static_cast<bf16*>(out.data);
    a.cap        = view.cap;
    a.slots      = view.slots;
    a.top_k      = static_cast<int>(top_k);
    a.splits     = plan.splits;
    a.split_keys = plan.split_keys;
    if (plan.splits > 1) {
        auto* base       = static_cast<std::uint8_t*>(workspace.data);
        const auto parts = static_cast<std::size_t>(T) * static_cast<std::size_t>(plan.splits) * kDsaHeads;
        a.part_acc       = reinterpret_cast<float*>(base);
        a.part_ml        = reinterpret_cast<float*>(base + align256(parts * kDsaHeadDim * 4));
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
            dsa_attention_combine_kernel<<<dim3(n, kDsaHeads), kDsaHeadDim, 0, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace ninfer::ops::nemochonk
