// Written for NInfer-3090. See expert_hmma_sm70.h.
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"

#include "core/device.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(NINFER_SM70)
#include "ops/common/canonical_ggml.h"
#include "ops/offloaded_sparse_moe/cuda/expert_decode.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#endif

namespace ninfer::ops::offloaded_moe::hmma {

bool enabled(bool cpu_assisted) {
#if defined(NINFER_SM70)
    static const bool on = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_HMMA");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    // A prefill call the CPU shares (partial RAM residency) takes these kernels too; =0 keeps it on the older route.
    static const bool cpu_prefill = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_HMMA_CPU_PREFILL");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return on && (!cpu_assisted || cpu_prefill);
#else
    (void)cpu_assisted;
    return false;
#endif
}

// Jobs of at most this many columns take the warp kernels (marlin:: below): NINFER_SM70_MOE_EXPERT_MARLIN columns,
// every job by default (they beat the block kernels at every width measured, 340 to 9100-token prefills); 0 turns
// them off.
static int marlin_columns() {
    static const int columns = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_MARLIN");
        return value == nullptr || *value == '\0' ? 1 << 30 : std::max(0, std::atoi(value));
    }();
    return columns;
}

static bool q8_warp_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_Q8_WARP");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool q8_wide_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_Q8_WIDE");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

static bool q6_wide_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_Q6_WIDE");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

static bool q6_mma128_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_Q6_MMA128");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

static bool q6_mma256_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_Q6_MMA256");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// The role-split 128 x 128 Q6_K kernels (expert_hmma_sm70_q6_rs.cuh): on unless NINFER_SM70_MOE_Q6_RS=0.
static bool q6_rs_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_Q6_RS");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return on;
}

static int q6_wide_min_columns() {
    static const int cols = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_Q6_WIDE_MIN");
        return value == nullptr || *value == '\0' ? 48 : std::max(0, std::atoi(value));
    }();
    return cols;
}

// Jobs of at most this many columns stay on the warp kernels when the role-split kernels serve the call: their fixed
// cost per tile is lower than the older block kernels', so the crossover sits lower (16 measured best at 30K).
static int q6_rs_min_columns() {
    static const int cols = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_Q6_RS_MIN");
        return value == nullptr || *value == '\0' ? 16 : std::max(0, std::atoi(value));
    }();
    return cols;
}

bool serves(QType gate_up, QType down) noexcept {
    const bool g = gate_up == QType::GGML_Q8_0 || gate_up == QType::GGML_Q4_K || gate_up == QType::GGML_Q5_K ||
                   gate_up == QType::GGML_Q6_K;
    const bool d = down == QType::GGML_Q8_0 || down == QType::GGML_Q5_K || down == QType::GGML_Q6_K;
    return g && d;
}

#if defined(NINFER_SM70)
namespace {

using bf16 = __nv_bfloat16;

constexpr int kHidden       = 2048;
constexpr int kIntermediate = 512;
constexpr int kExperts      = 256;
constexpr int kThreads      = 256; // 8 warps: 4 down the rows, 2 across the columns
constexpr int kCols         = 32;  // columns of a tile
constexpr int kTiles        = 2;   // column tiles multiplied by one decoded weight step (64 columns a pass)
constexpr int kPassCols     = kCols * kTiles;
constexpr int kStepK        = 64;  // two 32-value sub-blocks
constexpr int kLd           = kStepK + 8; // halves; staggers rows across banks
constexpr int kCLd          = kCols + 4;  // floats
constexpr int kGateUpRows   = 128;        // 64 gate rows and their 64 up rows
constexpr int kDownRows     = 64;

// Bytes of one 256-value super-block of a format (Q8_0: eight 34-byte blocks).
template <QType F>
constexpr int kSuperBytes = F == QType::GGML_Q8_0 ? 272 : F == QType::GGML_Q4_K ? 144 : F == QType::GGML_Q5_K ? 176 : 210;

// The shared memory of a tile of Rows weight rows: the raw record bytes (RawBytes, plus a word the Q8_0 decoder may
// read past the last row), the FP16 weight step (Rows x kLd) and activation step (kPassCols x kLd). The FP32 result
// tile of one column tile (Rows x kCLd) reuses the weight step.
template <int Rows, int RawBytes>
struct Smem {
    static constexpr int kRaw   = (RawBytes + 16 + 15) / 16 * 16;
    static constexpr int kA     = Rows * kLd * 2;
    static constexpr int kB     = kPassCols * kLd * 2;
    static constexpr int kBytes = kRaw + kA + kB;
    static_assert(Rows * kCLd * 4 <= kA, "the result tile must fit the weight step");
};

// Occupancy: __launch_bounds__(kThreads, 2) caps the kernels at 128 registers, so two CTAs share an SM wherever
// shared memory (96 KiB an SM on the V100) holds two: Q4_K gate/up (Smem 45 KiB) and Q5_K or Q6_K down (40, 44 KiB).
// Q5_K and Q8_0 gate/up (49, 61 KiB) and Q8_0 down (52 KiB) run one CTA per SM.

__device__ __forceinline__ const std::uint8_t* record_of(const MoeExpertSource& source,
                                                         const std::uint8_t* const* job_records, int expert, int job) {
    if (job_records != nullptr) { return job_records[job]; }
    const int frame = source.frames[expert];
    const std::uint64_t stride = source.frame_stride != 0 ? source.frame_stride : source.record_stride;
    if (frame >= 0) { return source.frame_base + static_cast<std::uint64_t>(frame) * stride; }
    return source.host_slots ? reinterpret_cast<const std::uint8_t* const*>(source.host_records)[expert]
                             : source.host_records + static_cast<std::uint64_t>(expert) * source.record_stride;
}

// Sub-block s of `row` as 32 FP16 weights c m w - o at `out` (16-byte aligned), in FP16 arithmetic: each signed byte
// w becomes the FP16 1024 + (w + 128) by a byte permute (exponent byte 0x64), an exact subtraction leaves w, and one
// HFMA2 a pair computes (c m) w - o with c m and o rounded to FP16 first. sm_70 converts int to float and float to
// half at a quarter of its FMA rate, and the FP32 form spent two such conversions on every weight.
template <QType F>
__device__ __forceinline__ void decode_f16(const std::uint8_t* row, int s, const typename device::ExpertFormat<F>::Table& table,
                                           __half* out) {
    const device::Sub sub = device::ExpertFormat<F>::decode(row, s, table);
    const __half2 c0 = __float2half2_rn(sub.c * static_cast<float>(sub.m0));
    const __half2 c1 = __float2half2_rn(sub.c * static_cast<float>(sub.m1));
    const __half2 bias = __float2half2_rn(1152.0F); // 1024 + 128
    __half2 o = __float2half2_rn(0.0F);
    if constexpr (device::kAffineExpert<F>) { o = __float2half2_rn(-sub.o); }
#pragma unroll
    for (int q = 0; q < 4; ++q) { // values 8q .. 8q + 7: words 2q and 2q + 1
        const __half2 c = q < 2 ? c0 : c1;
        uint4 packed;
        auto* h2 = reinterpret_cast<__half2*>(&packed);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const unsigned word = static_cast<unsigned>(sub.v[2 * q + p / 2]) ^ 0x80808080U;
            // bytes 0, 1 (p even) or 2, 3 (p odd) of the word, each under a 0x64 exponent byte
            const unsigned bits = __byte_perm(word, 0x64646464U, p % 2 == 0 ? 0x5140U : 0x7362U);
            const __half2 w     = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
            h2[p]               = __hfma2(c, w, o);
        }
        reinterpret_cast<uint4*>(out)[q] = packed;
    }
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
    const auto* in = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 r;
    auto* out = reinterpret_cast<__half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) { out[i] = __float22half2_rn(__bfloat1622float2(in[i])); }
    return r;
}

__device__ __forceinline__ float saturate_f16(float v) { return fminf(fmaxf(v, -65504.0F), 65504.0F); }

__device__ __forceinline__ uint4 f32x8_to_f16x8(float4 a, float4 b) {
    uint4 r;
    auto* out = reinterpret_cast<__half2*>(&r);
    out[0]    = __floats2half2_rn(saturate_f16(a.x), saturate_f16(a.y));
    out[1]    = __floats2half2_rn(saturate_f16(a.z), saturate_f16(a.w));
    out[2]    = __floats2half2_rn(saturate_f16(b.x), saturate_f16(b.y));
    out[3]    = __floats2half2_rn(saturate_f16(b.z), saturate_f16(b.w));
    return r;
}

template <int Rows>
using Acc = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>[Rows / 64][kTiles];

// One K step of a Rows x n-column pass: warp (wr, wc) multiplies its Rows / 4 rows by its 16 columns of each column
// tile holding any of the n into acc, loading its weight fragments once for every tile. A warp whose 16 columns are all
// past n skips them (its accumulators stay zero and are never read): an expert's call often has fewer than 16 columns.
template <int Rows>
__device__ __forceinline__ void mma_step(const __half* As, const __half* Bs, Acc<Rows>& acc, int n) {
    using namespace nvcuda;
    constexpr int kM = Rows / 64; // m16 fragments a warp
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int wr = warp >> 1, wc = warp & 1;
    if (wc * 16 >= n) { return; }
#pragma unroll
    for (int ks = 0; ks < kStepK / 16; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) { wmma::load_matrix_sync(a[m], As + (wr * 16 * kM + m * 16) * kLd + ks * 16, kLd); }
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            if (t * kCols + wc * 16 < n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, Bs + (t * kCols + wc * 16) * kLd + ks * 16, kLd);
#pragma unroll
                for (int m = 0; m < kM; ++m) { wmma::mma_sync(acc[m][t], a[m], b, acc[m][t]); }
            }
        }
    }
}

template <int Rows>
__device__ __forceinline__ void clear(Acc<Rows>& acc) {
#pragma unroll
    for (auto& row : acc) {
#pragma unroll
        for (auto& a : row) { nvcuda::wmma::fill_fragment(a, 0.0F); }
    }
}

// Column tile t of the pass's result into Cs (Rows x kCLd floats).
template <int Rows>
__device__ __forceinline__ void store_result(float* Cs, Acc<Rows>& acc, int t) {
    constexpr int kM = Rows / 64;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int wr = warp >> 1, wc = warp & 1;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
#pragma unroll
        for (int u = 0; u < kTiles; ++u) {
            if (u == t) {
                nvcuda::wmma::store_matrix_sync(Cs + (wr * 16 * kM + m * 16) * kCLd + wc * 16, acc[m][u], kCLd,
                                                nvcuda::wmma::mem_row_major);
            }
        }
    }
}

// One CTA per (64 intermediates, job): the gate rows and their up rows over the job's columns in tiles of kCols,
// SwiGLU into h_rows, up to kPassCols columns a pass. A super-block (256 values) of the 128 rows is staged in shared memory by coalesced 16-byte
// loads, the next one in flight in registers while this one's four K steps are decoded from shared memory and
// multiplied.
template <QType F>
__global__ void __launch_bounds__(kThreads, 2)
    gate_up_hmma_kernel(const bf16* __restrict__ x, MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                        int top_k, const std::uint8_t* const* __restrict__ job_records,
                        const std::int32_t* __restrict__ flags, int base, float* __restrict__ h_rows, int skip_upto) {
    constexpr int kSb      = kSuperBytes<F>;
    constexpr int kRowB    = kSb * (kHidden / 256);
    constexpr int kChunks  = kGateUpRows * kSb / 16;
    constexpr int kPer     = (kChunks + kThreads - 1) / kThreads;
    constexpr int kSupers  = kHidden / 256;
    constexpr int kHalf    = kGateUpRows / 2;
    using S                = Smem<kGateUpRows, kGateUpRows * kSb>;
    static_assert(kSb % 16 == 0, "a super-block must be whole 16-byte chunks");
    extern __shared__ __align__(32) unsigned char smem[];
    std::uint8_t* raw = smem;
    auto* As          = reinterpret_cast<__half*>(smem + S::kRaw);
    auto* Bs          = reinterpret_cast<__half*>(smem + S::kRaw + S::kA);
    const int job = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int u0     = static_cast<int>(blockIdx.x) * kHalf;
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; } // the narrow kernels' job
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* gate   = record + static_cast<std::size_t>(u0) * kRowB;
    const std::uint8_t* up     = record + g.up_offset + static_cast<std::size_t>(u0) * kRowB;
    const int tid = static_cast<int>(threadIdx.x);
    const int r = tid >> 1, half = tid & 1;   // this thread's decode: row r, sub-block half of each step
    const int col = tid >> 3, k8 = tid & 7;   // and its activation vector
    const auto table = device::ExpertFormat<F>::table();
    uint4 pre[kPer];
    const auto fetch = [&](int sb) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            if (c < kChunks) {
                const int row = c / (kSb / 16), part = c % (kSb / 16);
                const std::uint8_t* src = (row < kHalf ? gate + static_cast<std::size_t>(row) * kRowB
                                                       : up + static_cast<std::size_t>(row - kHalf) * kRowB) +
                                          sb * kSb + part * 16;
                pre[i] = __ldg(reinterpret_cast<const uint4*>(src));
            }
        }
    };
    for (int pass = 0; pass < count; pass += kPassCols) {
        const int n     = min(kPassCols, count - pass);
        const int tiles = (n + kCols - 1) / kCols;
        const bf16* xr[kTiles];
        uint4 xv[kTiles];
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            const int c = t * kCols + col;
            xr[t] = x + static_cast<std::size_t>(dispatch.entries[first + pass + (c < n ? c : 0)] / top_k) * kHidden;
            xv[t] = c < n ? __ldg(reinterpret_cast<const uint4*>(xr[t] + k8 * 8)) : make_uint4(0, 0, 0, 0);
        }
        Acc<kGateUpRows> acc;
        clear<kGateUpRows>(acc);
        fetch(0);
        for (int sb = 0; sb < kSupers; ++sb) {
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int c = tid + i * kThreads;
                if (c < kChunks) { reinterpret_cast<uint4*>(raw)[c] = pre[i]; }
            }
            if (sb + 1 < kSupers) { fetch(sb + 1); }
            __syncthreads(); // the super-block staged
#pragma unroll 1
            for (int st = 0; st < 4; ++st) {
                decode_f16<F>(raw + r * kSb, 2 * st + half, table, As + r * kLd + half * 32);
                const int next = sb * 4 + st + 1;
#pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    if (t < tiles) {
                        *reinterpret_cast<uint4*>(Bs + (t * kCols + col) * kLd + k8 * 8) = bf16x8_to_f16x8(xv[t]);
                        if (next < kSupers * 4 && t * kCols + col < n) {
                            xv[t] = __ldg(reinterpret_cast<const uint4*>(xr[t] + next * kStepK + k8 * 8));
                        }
                    }
                }
                __syncthreads();
                mma_step<kGateUpRows>(As, Bs, acc, n);
                __syncthreads();
            }
        }
        auto* Cs = reinterpret_cast<float*>(As);
        for (int t = 0; t < tiles; ++t) {
            store_result<kGateUpRows>(Cs, acc, t);
            __syncthreads();
            for (int i = tid; i < kHalf * kCols; i += kThreads) {
                const int c = i / kHalf, k = i % kHalf;
                if (t * kCols + c < n) {
                    h_rows[static_cast<std::size_t>(first + pass + t * kCols + c) * kIntermediate + u0 + k] =
                        canon::swiglu_f32(Cs[k * kCLd + c], Cs[(k + kHalf) * kCLd + c]);
                }
            }
            __syncthreads();
        }
    }
}

// One CTA per (64 output rows, job): the tile's rows are one contiguous span of the record, staged in shared memory
// once and reused by every column tile; down into the entries' BF16 outputs.
template <QType D>
__global__ void __launch_bounds__(kThreads, 2)
    down_hmma_kernel(MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                     const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags, int base,
                     const float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kRowB   = kSuperBytes<D> * (kIntermediate / 256);
    constexpr int kChunks = kDownRows * kRowB / 16;
    constexpr int kPer    = (kChunks + kThreads - 1) / kThreads;
    using S               = Smem<kDownRows, kDownRows * kRowB>;
    static_assert(kDownRows * kRowB % 16 == 0, "a tile's span must be whole 16-byte chunks");
    extern __shared__ __align__(32) unsigned char smem[];
    std::uint8_t* raw = smem;
    auto* As          = reinterpret_cast<__half*>(smem + S::kRaw);
    auto* Bs          = reinterpret_cast<__half*>(smem + S::kRaw + S::kA);
    const int job = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int row0   = static_cast<int>(blockIdx.x) * kDownRows;
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const std::uint8_t* span =
        record_of(source, job_records, expert, job) + g.down_offset + static_cast<std::size_t>(row0) * kRowB;
    const int tid = static_cast<int>(threadIdx.x);
    {
        uint4 pre[kPer];
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            if (c < kChunks) { pre[i] = __ldg(reinterpret_cast<const uint4*>(span) + c); }
        }
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            if (c < kChunks) { reinterpret_cast<uint4*>(raw)[c] = pre[i]; }
        }
    }
    const int r = tid >> 1, half = tid & 1; // threads 0 .. 127 decode
    const int col = tid >> 3, k8 = tid & 7;
    const auto table = device::ExpertFormat<D>::table();
    for (int pass = 0; pass < count; pass += kPassCols) {
        const int n     = min(kPassCols, count - pass);
        const int tiles = (n + kCols - 1) / kCols;
        Acc<kDownRows> acc;
        clear<kDownRows>(acc);
        __syncthreads(); // the staged span (first pass), the previous pass's result tiles read
#pragma unroll 1
        for (int st = 0; st < kIntermediate / kStepK; ++st) {
            if (r < kDownRows) { decode_f16<D>(raw + r * kRowB, 2 * st + half, table, As + r * kLd + half * 32); }
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                const int c = t * kCols + col;
                if (t < tiles) {
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (c < n) {
                        const float4* p = reinterpret_cast<const float4*>(
                            h_rows + static_cast<std::size_t>(first + pass + c) * kIntermediate + st * kStepK + k8 * 8);
                        v = f32x8_to_f16x8(p[0], p[1]);
                    }
                    *reinterpret_cast<uint4*>(Bs + c * kLd + k8 * 8) = v;
                }
            }
            __syncthreads();
            mma_step<kDownRows>(As, Bs, acc, n);
            __syncthreads();
        }
        auto* Cs = reinterpret_cast<float*>(As);
        for (int t = 0; t < tiles; ++t) {
            store_result<kDownRows>(Cs, acc, t);
            __syncthreads();
            for (int i = tid; i < kDownRows * kCols; i += kThreads) {
                const int c = i / kDownRows, k = i % kDownRows;
                if (t * kCols + c < n) {
                    const int column = dispatch.entries[first + pass + t * kCols + c];
                    reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * kHidden + row0 + k] =
                        canon::f32_to_bf16_rn(Cs[k * kCLd + c]);
                }
            }
            __syncthreads();
        }
    }
}

// Wide Q8_0 block HMMA kernels: 128 columns per pass (kQ8Tiles = 4) and <= 45 KiB shared memory so
// two CTAs share each Volta SM (96 KiB/SM), halving weight HBM reads and Q8->FP16 decodes while
// doubling SM occupancy and WMMA ops per barrier.
constexpr int kQ8Tiles    = 4;
constexpr int kQ8PassCols = kCols * kQ8Tiles; // 128

template <int Rows>
using AccWide = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>[Rows / 64][kQ8Tiles];

__device__ __forceinline__ void decode_q8_block_f16(const std::uint8_t* block, __half* out) {
    const __half2 c    = __half2half2(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(block)));
    const __half2 bias = __float2half2_rn(1152.0F); // 1024 + 128
    const auto* halves = reinterpret_cast<const std::uint16_t*>(block + 2);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint4 packed;
        auto* h2 = reinterpret_cast<__half2*>(&packed);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const unsigned pair = static_cast<unsigned>(halves[4 * q + p]) ^ 0x8080U;
            const unsigned bits = __byte_perm(pair, 0x64646464U, 0x5140U);
            const __half2 w     = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
            h2[p]               = __hmul2(c, w);
        }
        reinterpret_cast<uint4*>(out)[q] = packed;
    }
}

template <int Rows>
__device__ __forceinline__ void mma_step_wide(const __half* As, const __half* Bs, AccWide<Rows>& acc, int n) {
    using namespace nvcuda;
    constexpr int kM = Rows / 64;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int wr = warp >> 1, wc = warp & 1;
    if (wc * 16 >= n) { return; }
#pragma unroll
    for (int ks = 0; ks < kStepK / 16; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) { wmma::load_matrix_sync(a[m], As + (wr * 16 * kM + m * 16) * kLd + ks * 16, kLd); }
#pragma unroll
        for (int t = 0; t < kQ8Tiles; ++t) {
            if (t * kCols + wc * 16 < n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, Bs + (t * kCols + wc * 16) * kLd + ks * 16, kLd);
#pragma unroll
                for (int m = 0; m < kM; ++m) { wmma::mma_sync(acc[m][t], a[m], b, acc[m][t]); }
            }
        }
    }
}

template <int Rows>
__device__ __forceinline__ void clear_wide(AccWide<Rows>& acc) {
#pragma unroll
    for (auto& row : acc) {
#pragma unroll
        for (auto& a : row) { nvcuda::wmma::fill_fragment(a, 0.0F); }
    }
}

template <int Rows>
__device__ __forceinline__ void store_result_wide(float* Cs, AccWide<Rows>& acc, int t) {
    constexpr int kM = Rows / 64;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int wr = warp >> 1, wc = warp & 1;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
#pragma unroll
        for (int u = 0; u < kQ8Tiles; ++u) {
            if (u == t) {
                nvcuda::wmma::store_matrix_sync(Cs + (wr * 16 * kM + m * 16) * kCLd + wc * 16, acc[m][u], kCLd,
                                                nvcuda::wmma::mem_row_major);
            }
        }
    }
}

// 64 rows per CTA (32 gate + 32 up) x 128 columns per pass, staging a full 256-value Q8_0
// super-block (272 B/row) via coalesced 16-byte uint4 loads: 44.0 KiB smem -> 2 CTAs/SM, ~95 regs, 0 spills.
constexpr int kQ8GateUpRows      = 64;
constexpr int kQ8GateUpRawBytes  = kQ8GateUpRows * kSuperBytes<QType::GGML_Q8_0>; // 64 * 272 = 17,408 B
constexpr int kQ8GateUpSmemBytes = kQ8GateUpRawBytes + kQ8GateUpRows * kLd * 2 + kQ8PassCols * kLd * 2; // 45,056 B <= 48 KiB

__global__ void __launch_bounds__(kThreads, 2)
    gate_up_q8_wide_kernel(const bf16* __restrict__ x, MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                           int top_k, const std::uint8_t* const* __restrict__ job_records,
                           const std::int32_t* __restrict__ flags, int base, float* __restrict__ h_rows, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q8_0>; // 272 B
    constexpr int kRowB   = kSb * (kHidden / 256);         // 2,176 B
    constexpr int kChunks = kQ8GateUpRawBytes / 16;        // 1,088 uint4s
    constexpr int kPer    = (kChunks + kThreads - 1) / kThreads; // 5 uint4s/thread
    constexpr int kSupers = kHidden / 256;                 // 8
    constexpr int kHalf   = kQ8GateUpRows / 2;             // 32
    extern __shared__ __align__(32) unsigned char smem[];
    std::uint8_t* raw = smem;
    auto* As          = reinterpret_cast<__half*>(smem + kQ8GateUpRawBytes);
    auto* Bs          = reinterpret_cast<__half*>(smem + kQ8GateUpRawBytes + kQ8GateUpRows * kLd * 2);
    const int job     = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int u0     = static_cast<int>(blockIdx.x) * kHalf;
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* gate   = record + static_cast<std::size_t>(u0) * kRowB;
    const std::uint8_t* up     = record + g.up_offset + static_cast<std::size_t>(u0) * kRowB;
    const int tid              = static_cast<int>(threadIdx.x);
    const int r = tid >> 1, half = tid & 1; // threads 0..127 decode 64 rows x 2 blocks
    const int col = tid >> 3, k8 = tid & 7;
    const auto fetch_sb = [&](int sb, uint4 (&pre)[kPer]) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            if (c < kChunks) {
                const int row = c / (kSb / 16), part = c % (kSb / 16);
                const std::uint8_t* src = (row < kHalf ? gate + static_cast<std::size_t>(row) * kRowB
                                                       : up + static_cast<std::size_t>(row - kHalf) * kRowB) +
                                          sb * kSb + part * 16;
                pre[i] = __ldg(reinterpret_cast<const uint4*>(src));
            }
        }
    };
    for (int pass = 0; pass < count; pass += kQ8PassCols) {
        const int n     = min(kQ8PassCols, count - pass);
        const int tiles = (n + kCols - 1) / kCols;
        const bf16* xr[kQ8Tiles];
#pragma unroll
        for (int t = 0; t < kQ8Tiles; ++t) {
            const int c = t * kCols + col;
            xr[t]       = x + static_cast<std::size_t>(dispatch.entries[first + pass + (c < n ? c : 0)] / top_k) * kHidden;
        }
        AccWide<kQ8GateUpRows> acc;
        clear_wide<kQ8GateUpRows>(acc);
        uint4 pre[kPer];
        fetch_sb(0, pre);
#pragma unroll 1
        for (int sb = 0; sb < kSupers; ++sb) {
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int c = tid + i * kThreads;
                if (c < kChunks) { reinterpret_cast<uint4*>(raw)[c] = pre[i]; }
            }
            if (sb + 1 < kSupers) { fetch_sb(sb + 1, pre); }
            __syncthreads();
#pragma unroll 1
            for (int sub_st = 0; sub_st < 4; ++sub_st) {
                const int st = sb * 4 + sub_st;
                if (r < kQ8GateUpRows) {
                    decode_q8_block_f16(raw + r * kSb + (2 * sub_st + half) * 34, As + r * kLd + half * 32);
                }
#pragma unroll
                for (int t = 0; t < kQ8Tiles; ++t) {
                    if (t < tiles) {
                        const int c    = t * kCols + col;
                        const uint4 xv = c < n ? __ldg(reinterpret_cast<const uint4*>(xr[t] + st * kStepK + k8 * 8))
                                               : make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(Bs + c * kLd + k8 * 8) = bf16x8_to_f16x8(xv);
                    }
                }
                __syncthreads();
                mma_step_wide<kQ8GateUpRows>(As, Bs, acc, n);
                __syncthreads();
            }
        }
        auto* Cs = reinterpret_cast<float*>(As);
        for (int t = 0; t < tiles; ++t) {
            store_result_wide<kQ8GateUpRows>(Cs, acc, t);
            __syncthreads();
            for (int i = tid; i < kHalf * kCols; i += kThreads) {
                const int c = i / kHalf, k = i % kHalf;
                if (t * kCols + c < n) {
                    h_rows[static_cast<std::size_t>(first + pass + t * kCols + c) * kIntermediate + u0 + k] =
                        canon::swiglu_f32(Cs[k * kCLd + c], Cs[(k + kHalf) * kCLd + c]);
                }
            }
            __syncthreads();
        }
    }
}

constexpr int kQ8DownRawBytes  = kDownRows * kSuperBytes<QType::GGML_Q8_0>; // 64 * 272 = 17,408 B (17 KiB)
constexpr int kQ8DownSmemBytes = kQ8DownRawBytes + kDownRows * kLd * 2 + kQ8PassCols * kLd * 2; // 45,056 B <= 48 KiB

__global__ void __launch_bounds__(kThreads, 2)
    down_q8_wide_kernel(MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                        const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
                        int base, const float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q8_0>; // 272 B
    constexpr int kRowB   = kSb * (kIntermediate / 256);   // 544 B
    constexpr int kChunks = kQ8DownRawBytes / 16;          // 1,088 uint4s
    constexpr int kPer    = (kChunks + kThreads - 1) / kThreads; // 5 uint4s/thread
    extern __shared__ __align__(32) unsigned char smem[];
    std::uint8_t* raw = smem;
    auto* As          = reinterpret_cast<__half*>(smem + kQ8DownRawBytes);
    auto* Bs          = reinterpret_cast<__half*>(smem + kQ8DownRawBytes + kDownRows * kLd * 2);
    const int job     = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int row0   = static_cast<int>(blockIdx.x) * kDownRows;
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const std::uint8_t* span =
        record_of(source, job_records, expert, job) + g.down_offset + static_cast<std::size_t>(row0) * kRowB;
    const int tid = static_cast<int>(threadIdx.x);
    const int r = tid >> 1, half = tid & 1; // threads 0..127 decode
    const int col = tid >> 3, k8 = tid & 7;
    for (int pass = 0; pass < count; pass += kQ8PassCols) {
        const int n     = min(kQ8PassCols, count - pass);
        const int tiles = (n + kCols - 1) / kCols;
        AccWide<kDownRows> acc;
        clear_wide<kDownRows>(acc);
#pragma unroll 1
        for (int sb = 0; sb < kIntermediate / 256; ++sb) {
#pragma unroll 1
            for (int i = 0; i < kPer; ++i) {
                const int c = tid + i * kThreads;
                if (c < kChunks) {
                    const int row = c / (kSb / 16), part = c % (kSb / 16);
                    reinterpret_cast<uint4*>(raw)[c] = __ldg(reinterpret_cast<const uint4*>(
                        span + static_cast<std::size_t>(row) * kRowB + sb * kSb + part * 16));
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int sub_st = 0; sub_st < 4; ++sub_st) {
                const int st = sb * 4 + sub_st;
                if (r < kDownRows) {
                    decode_q8_block_f16(raw + r * kSb + (2 * sub_st + half) * 34, As + r * kLd + half * 32);
                }
#pragma unroll
                for (int t = 0; t < kQ8Tiles; ++t) {
                    const int c = t * kCols + col;
                    if (t < tiles) {
                        uint4 v = make_uint4(0, 0, 0, 0);
                        if (c < n) {
                            const float4* p = reinterpret_cast<const float4*>(
                                h_rows + static_cast<std::size_t>(first + pass + c) * kIntermediate + st * kStepK + k8 * 8);
                            v = f32x8_to_f16x8(p[0], p[1]);
                        }
                        *reinterpret_cast<uint4*>(Bs + c * kLd + k8 * 8) = v;
                    }
                }
                __syncthreads();
                mma_step_wide<kDownRows>(As, Bs, acc, n);
                __syncthreads();
            }
        }
        auto* Cs = reinterpret_cast<float*>(As);
        for (int t = 0; t < tiles; ++t) {
            store_result_wide<kDownRows>(Cs, acc, t);
            __syncthreads();
            for (int i = tid; i < kDownRows * kCols; i += kThreads) {
                const int c = i / kDownRows, k = i % kDownRows;
                if (t * kCols + c < n) {
                    const int column = dispatch.entries[first + pass + t * kCols + c];
                    reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * kHidden + row0 + k] =
                        canon::f32_to_bf16_rn(Cs[k * kCLd + c]);
                }
            }
            __syncthreads();
        }
    }
}

// Wide Q6_K block HMMA kernels: 64 rows x 128 columns per pass (2 CTAs/SM, 41.0 KiB smem).
// Each 210-byte super-block is staged via 14 coalesced 16-byte uint4 loads (224 B/row, starting at the
// 16-byte floor of the super-block address; both gate/up's 1,680-byte rows and down's 64-row 26,880-byte
// spans are exact multiples of 16 bytes so the 14th load never crosses past the row/span). All 256 threads
// decode in parallel (4 threads/row = 16 weights = 1 scale byte per thread), decoding each super-block once
// per 128 columns instead of once per 16 (marlin).
constexpr int kQ6RawRowBytes   = 224; // 14 * 16: covers any 210-byte super-block at any even 0..14 skew
constexpr int kQ6RawChunksRow  = kQ6RawRowBytes / 16; // 14
constexpr int kQ6GateUpRawBytes  = kQ8GateUpRows * kQ6RawRowBytes; // 64 * 224 = 14,336 B
constexpr int kQ6GateUpSmemBytes = kQ6GateUpRawBytes + kQ8GateUpRows * kLd * 2 + kQ8PassCols * kLd * 2; // 41,984 B <= 48 KiB
constexpr int kQ6DownRawBytes    = kDownRows * kQ6RawRowBytes; // 64 * 224 = 14,336 B
constexpr int kQ6DownSmemBytes   = kQ6DownRawBytes + kDownRows * kLd * 2 + kQ8PassCols * kLd * 2; // 41,984 B <= 48 KiB

__device__ __forceinline__ std::uint32_t load_u32_smem(const std::uint8_t* p, bool mis2) {
    if (!mis2) { return *reinterpret_cast<const std::uint32_t*>(p); }
    const auto* a = reinterpret_cast<const std::uint32_t*>(p - 2);
    return __funnelshift_r(a[0], a[1], 16);
}

// Decode 8 consecutive weights (half_w = 0: first 8; half_w = 1: second 8) of Q6_K group g16 (0..15)
// into 8 FP16 values at `out + 8 * half_w` (16-byte aligned). Splitting into two halves lets callers
// overlap two separate batches of global activation loads with the two decode halves without extra regs!
template <int HalfW>
__device__ __forceinline__ void decode_q6_group8_f16(const std::uint8_t* b, int g16, bool mis2, float d, __half* out) {
    const int ib           = g16 >> 1;
    const int side         = g16 & 1;
    const int h            = ib >> 2;
    const int qd           = ib & 3;
    const std::uint8_t* ql = b + 64 * h + 32 * (qd & 1) + 16 * side;
    const std::uint8_t* qh = b + 128 + 32 * h + 16 * side;
    const int low_shift    = 4 * (qd >> 1);
    const int high_shift   = 2 * qd;
    const int sc           = static_cast<std::int8_t>(b[192 + g16]);
    const __half2 c        = __float2half2_rn(d * static_cast<float>(sc));
    const __half2 bias     = __float2half2_rn(1056.0F); // 1024 + 32
    uint4 out_v;
    auto* h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const int w               = 2 * HalfW + wi;
        const std::uint32_t ql_w  = load_u32_smem(ql + 4 * w, mis2);
        const std::uint32_t qh_w  = load_u32_smem(qh + 4 * w, mis2);
        const std::uint32_t codes = ((ql_w >> low_shift) & 0x0F0F0F0FU) |
                                    (((qh_w >> high_shift) & 0x03030303U) << 4);
        const std::uint32_t lo = __byte_perm(codes, 0x64646464U, 0x5140U);
        const std::uint32_t hi = __byte_perm(codes, 0x64646464U, 0x7362U);
        h2[2 * wi]             = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&lo), bias));
        h2[2 * wi + 1]         = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&hi), bias));
    }
    reinterpret_cast<uint4*>(out)[HalfW] = out_v;
}

__global__ void __launch_bounds__(kThreads)
    cast_bf16_to_f16_kernel(const bf16* __restrict__ src, __half* __restrict__ dst, std::size_t vectors) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < vectors) {
        reinterpret_cast<uint4*>(dst)[i] = bf16x8_to_f16x8(__ldg(reinterpret_cast<const uint4*>(src) + i));
    }
}

__device__ __forceinline__ void stcs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Pack x[dispatch.entries[e] / top_k][0..2047] BF16 -> x_packed[e][0..2047] FP16 (contiguous by dispatch entry!).
// 1 warp (32 threads) per entry, 8 entries per 256-thread block (8 uint4s/lane = 8x MLP, 8x fewer blocks),
// with st.global.cs streaming stores so 251 MB writes never evict 31 MB x from L2!
__global__ void __launch_bounds__(kThreads)
    pack_x_bf16_to_f16_kernel(const bf16* __restrict__ x, MoeDispatch dispatch, int top_k, int total_entries,
                              __half* __restrict__ x_packed) {
    constexpr int kWarpsPerBlock = kThreads / 32;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const int e                  = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (e >= total_entries || e >= dispatch.offsets[kExperts]) { return; }
    const int tk     = dispatch.entries[e] / top_k;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(tk) * kHidden);
    uint4* dst       = reinterpret_cast<uint4*>(x_packed + static_cast<std::size_t>(e) * kHidden);
    uint4 v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = __ldg(src + j * 32 + lane); }
#pragma unroll
    for (int j = 0; j < 8; ++j) { stcs_u4(dst + j * 32 + lane, bf16x8_to_f16x8(v[j])); }
}

// Native Volta mma.sync.aligned.m8n8k4 128x128 double-buffered fused Q6_K kernels (REG ~162, STACK: 0!).
// - 128 rows x 128 cols per CTA (8 warps = 4x2 -> 32x64/warp, 1 CTA/SM, 60 KiB SMEM).
// - Zero-bank-conflict XOR-swizzled 32-half SMEM tiles, double-buffered As[2] + Bs[2].
// - Overlaps B prefetch, stage_raw(sb+1), and double-buffered LDS.128 with mma.m8n8k4.
// - Grid-strides over N across blockIdx.y (4-way parallel across hot experts to eliminate MoE stragglers!).
constexpr int kMmaBM       = 128;
constexpr int kMmaBN       = 128;
constexpr int kMmaBK       = 32;
constexpr int kMmaSmem128  = 2 * (kMmaBM + kMmaBN) * kMmaBK * 2 + kMmaBM * kQ6RawRowBytes; // 61,440 B <= 96 KiB
constexpr int kMmaNGrid    = 4;

__device__ __forceinline__ void mma_m8n8k4_row_col(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swz32(int r, int c) {
    return r * 32 + ((c ^ ((r >> 1) & 3)) << 3);
}

__device__ __forceinline__ void decode_q6_group16_swz32(const std::uint8_t* b, int g16, bool mis2, float d,
                                                        __half* dst_base, int dr, int c0) {
    const int ib           = g16 >> 1;
    const int side         = g16 & 1;
    const int h            = ib >> 2;
    const int qd           = ib & 3;
    const std::uint8_t* ql = b + 64 * h + 32 * (qd & 1) + 16 * side;
    const std::uint8_t* qh = b + 128 + 32 * h + 16 * side;
    const int low_shift    = 4 * (qd >> 1);
    const int high_shift   = 2 * qd;
    const int sc           = static_cast<std::int8_t>(b[192 + g16]);
    const __half2 c        = __float2half2_rn(d * static_cast<float>(sc));
    const __half2 bias     = __float2half2_rn(1056.0F);
#pragma unroll
    for (int half_w = 0; half_w < 2; ++half_w) {
        uint4 v;
        auto* h2 = reinterpret_cast<__half2*>(&v);
#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            const int w               = 2 * half_w + wi;
            const std::uint32_t ql_w  = load_u32_smem(ql + 4 * w, mis2);
            const std::uint32_t qh_w  = load_u32_smem(qh + 4 * w, mis2);
            const std::uint32_t codes = ((ql_w >> low_shift) & 0x0F0F0F0FU) |
                                        (((qh_w >> high_shift) & 0x03030303U) << 4);
            const std::uint32_t lo = __byte_perm(codes, 0x64646464U, 0x5140U);
            const std::uint32_t hi = __byte_perm(codes, 0x64646464U, 0x7362U);
            h2[2 * wi]             = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&lo), bias));
            h2[2 * wi + 1]         = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&hi), bias));
        }
        *reinterpret_cast<uint4*>(&dst_base[swz32(dr, c0 + half_w)]) = v;
    }
}

// Helper: decode half_w (0 or 1 = 8 weights) of Q6_K group g16 into swizzled SMEM dst[swz32(dr, c0 + half_w)].
template <int HalfW>
__device__ __forceinline__ void decode_q6_group8_swz32(const std::uint8_t* b, int g16, bool mis2, float d,
                                                       __half* dst_base, int dr, int c0) {
    const int ib           = g16 >> 1;
    const int side         = g16 & 1;
    const int h            = ib >> 2;
    const int qd           = ib & 3;
    const std::uint8_t* ql = b + 64 * h + 32 * (qd & 1) + 16 * side;
    const std::uint8_t* qh = b + 128 + 32 * h + 16 * side;
    const int low_shift    = 4 * (qd >> 1);
    const int high_shift   = 2 * qd;
    const int sc           = static_cast<std::int8_t>(b[192 + g16]);
    const __half2 c        = __float2half2_rn(d * static_cast<float>(sc));
    const __half2 bias     = __float2half2_rn(1056.0F);
    uint4 v;
    auto* h2 = reinterpret_cast<__half2*>(&v);
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const int w               = 2 * HalfW + wi;
        const std::uint32_t ql_w  = load_u32_smem(ql + 4 * w, mis2);
        const std::uint32_t qh_w  = load_u32_smem(qh + 4 * w, mis2);
        const std::uint32_t codes = ((ql_w >> low_shift) & 0x0F0F0F0FU) |
                                    (((qh_w >> high_shift) & 0x03030303U) << 4);
        const std::uint32_t lo = __byte_perm(codes, 0x64646464U, 0x5140U);
        const std::uint32_t hi = __byte_perm(codes, 0x64646464U, 0x7362U);
        h2[2 * wi]             = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&lo), bias));
        h2[2 * wi + 1]         = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&hi), bias));
    }
    *reinterpret_cast<uint4*>(&dst_base[swz32(dr, c0 + HalfW)]) = v;
}

// Native Volta mma.sync.aligned.m8n8k4 128x256 fused Q6_K kernels (1 CTA/SM, 64x64/warp, 76 KiB SMEM, STACK: 0!):
// Serves full 256-col passes where count - pass > 128 (halving Q6_K reads/decodes vs 128x128!).
// Overlaps B loads in 2 batches of 2 uint4s (only 8 live regs -> STACK: 0!) with the two halves of Q6_K decode.
constexpr int kMma256BN    = 256;
constexpr int kMmaSmem256  = 2 * (kMmaBM + kMma256BN) * kMmaBK * 2 + kMmaBM * kQ6RawRowBytes; // 77,824 B <= 96 KiB
constexpr int kMma256NGrid = 3;

__global__ void __launch_bounds__(kThreads, 1)
    gate_up_q6_mma256_kernel(const __half* __restrict__ x_packed, MoeDispatch dispatch, MoeExpertSource source,
                             RecordLayout g, const std::uint8_t* const* __restrict__ job_records,
                             const std::int32_t* __restrict__ flags, int base, float* __restrict__ h_rows,
                             int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q6_K>;
    constexpr int kSupers = kHidden / 256;
    constexpr int kRowB   = kSb * kSupers;
    constexpr int kHalf   = kMmaBM / 2;
    const int job         = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const int pass0 = static_cast<int>(blockIdx.y) * kMma256BN;
    if (pass0 + 128 >= count) { return; }

    const int u0               = static_cast<int>(blockIdx.x) * kHalf;
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* gate   = record + static_cast<std::size_t>(u0) * kRowB;
    const std::uint8_t* up     = record + g.up_offset + static_cast<std::size_t>(u0) * kRowB;

    extern __shared__ __align__(16) unsigned char smem[];
    __half* As0       = reinterpret_cast<__half*>(smem);
    __half* As1       = As0 + kMmaBM * kMmaBK;
    __half* Bs0       = As1 + kMmaBM * kMmaBK;
    __half* Bs1       = Bs0 + kMma256BN * kMmaBK;
    std::uint8_t* raw = reinterpret_cast<std::uint8_t*>(Bs1 + kMma256BN * kMmaBK);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int wm   = warp >> 2, wn = warp & 3; // 2x4 warps -> 64x64/warp (wm=0: gate 0..63, wm=1: up 0..63)
    const int qp   = (lane >> 2) & 3;
    const int hi   = (lane >> 4) & 1;
    const int pos  = (lane & 3) + 4 * hi;
    const int qm   = qp & 1, qn = qp >> 1;

    const int dr = tid >> 1, dhalf = tid & 1;
    const int lr = tid >> 2, lc = tid & 3;
    const int rA = wm * 64 + qm * 8 + pos;
    const int rB = wn * 64 + qn * 8 + pos;

    const auto stage_raw = [&](int sb) {
        const int sb_aligned = (sb * kSb) & ~15;
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            const int c = tid + i * kThreads;
            const int r = c / kQ6RawChunksRow, part = c % kQ6RawChunksRow;
            const std::uint8_t* src = (r < kHalf ? gate + static_cast<std::size_t>(r) * kRowB
                                                 : up + static_cast<std::size_t>(r - kHalf) * kRowB) +
                                      sb_aligned + part * 16;
            reinterpret_cast<uint4*>(raw)[c] = __ldg(reinterpret_cast<const uint4*>(src));
        }
    };

    for (int pass = pass0; pass + 128 < count; pass += static_cast<int>(gridDim.y) * kMma256BN) {
        const int n          = min(kMma256BN, count - pass);
        const __half* x_base = x_packed + static_cast<std::size_t>(first + pass) * kHidden;

        float acc[4][4][8];
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in)
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0F; }

        const auto stage_step = [&](const std::uint8_t* raw_r, int g16, bool mis2, float d_sb, __half* dstA,
                                    __half* dstB, int k_off) {
            const uint4 b0 = (lr < n) ? __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr) * kHidden + k_off))
                                      : make_uint4(0, 0, 0, 0);
            const uint4 b1 = (lr + 64 < n) ? __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr + 64) * kHidden + k_off))
                                           : make_uint4(0, 0, 0, 0);
            decode_q6_group8_swz32<0>(raw_r, g16, mis2, d_sb, dstA, dr, dhalf * 2);
            *reinterpret_cast<uint4*>(&dstB[swz32(lr, lc)])      = b0;
            *reinterpret_cast<uint4*>(&dstB[swz32(lr + 64, lc)]) = b1;
            const uint4 b2 = (lr + 128 < n) ? __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr + 128) * kHidden + k_off))
                                            : make_uint4(0, 0, 0, 0);
            const uint4 b3 = (lr + 192 < n) ? __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr + 192) * kHidden + k_off))
                                            : make_uint4(0, 0, 0, 0);
            decode_q6_group8_swz32<1>(raw_r, g16, mis2, d_sb, dstA, dr, dhalf * 2);
            *reinterpret_cast<uint4*>(&dstB[swz32(lr + 128, lc)]) = b2;
            *reinterpret_cast<uint4*>(&dstB[swz32(lr + 192, lc)]) = b3;
        };

        stage_raw(0);
        __syncthreads();
        {
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes;
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));
            stage_step(raw_r, dhalf, false, d_sb, As0, Bs0, lc * 8);
        }
        __syncthreads();

#pragma unroll 1
        for (int sb = 0; sb < kSupers; ++sb) {
            const int skew            = (sb * kSb) & 15;
            const bool mis2           = (skew & 2) != 0;
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes + skew;
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));

#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int step = sb * 8 + sub;
                __half* As     = (step & 1) ? As1 : As0;
                __half* Bs     = (step & 1) ? Bs1 : Bs0;
                __half* nAs    = (step & 1) ? As0 : As1;
                __half* nBs    = (step & 1) ? Bs0 : Bs1;

                if (sub == 7 && sb + 1 < kSupers) { stage_raw(sb + 1); }

#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 fa[4];
#pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        fa[im] = *reinterpret_cast<const uint4*>(&As[swz32(rA + im * 16, c)]);
                    }
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        const uint4 fb = *reinterpret_cast<const uint4*>(&Bs[swz32(rB + in * 16, c)]);
#pragma unroll
                        for (int im = 0; im < 4; ++im) {
                            mma_m8n8k4_row_col(acc[im][in], fa[im].x, fa[im].y, fb.x, fb.y);
                            mma_m8n8k4_row_col(acc[im][in], fa[im].z, fa[im].w, fb.z, fb.w);
                        }
                    }
                }

                if (sub < 7) {
                    stage_step(raw_r, (sub + 1) * 2 + dhalf, mis2, d_sb, nAs, nBs, (step + 1) * kMmaBK + lc * 8);
                    __syncthreads();
                } else if (sb + 1 < kSupers) {
                    __syncthreads();
                    const int nskew            = ((sb + 1) * kSb) & 15;
                    const bool nmis2           = (nskew & 2) != 0;
                    const std::uint8_t* nraw_r = raw + dr * kQ6RawRowBytes + nskew;
                    const float nd_sb          = __half2float(*reinterpret_cast<const __half*>(nraw_r + 208));
                    stage_step(nraw_r, dhalf, nmis2, nd_sb, nAs, nBs, (step + 1) * kMmaBK + lc * 8);
                    __syncthreads();
                }
            }
        }

        // SwiGLU epilogue in 2 halves of 128 cols (Cs = 128 * 128 floats = 64 KiB <= 76 KiB SMEM) -> coalesced uint4 FP16 stores!
        __syncthreads();
        const int row_a = (lane & 1) | (4 * hi);
        const int col_a = 2 * ((lane >> 1) & 1);
        float* Cs       = reinterpret_cast<float*>(smem);
        for (int half_w = 0; half_w < 2; ++half_w) {
            if (half_w * 128 >= n) { break; }
            if ((wn >> 1) == half_w) {
                const int wn_local = wn & 1;
#pragma unroll
                for (int im = 0; im < 4; ++im)
#pragma unroll
                    for (int in = 0; in < 4; ++in)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int r = wm * 64 + im * 16 + qm * 8 + row_a + (e & 2);
                            const int c = wn_local * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                            Cs[c * kMmaBM + r] = acc[im][in][e];
                        }
            }
            __syncthreads();
            for (int idx = tid; idx < 128 * (kHalf / 8); idx += kThreads) {
                const int c_local = idx / (kHalf / 8);
                const int k8      = (idx % (kHalf / 8)) * 8;
                const int c_abs   = half_w * 128 + c_local;
                if (c_abs < n) {
                    uint4 packed;
                    auto* h2          = reinterpret_cast<__half2*>(&packed);
                    const float* gcol = Cs + c_local * kMmaBM + k8;
                    const float* ucol = Cs + c_local * kMmaBM + kHalf + k8;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float hv0 = canon::swiglu_f32(gcol[2 * q], ucol[2 * q]);
                        const float hv1 = canon::swiglu_f32(gcol[2 * q + 1], ucol[2 * q + 1]);
                        h2[q]           = __floats2half2_rn(saturate_f16(hv0), saturate_f16(hv1));
                    }
                    const std::size_t entry = static_cast<std::size_t>(first + pass + c_abs);
                    auto* dst_h             = reinterpret_cast<__half*>(h_rows + entry * kIntermediate) + u0 + k8;
                    *reinterpret_cast<uint4*>(dst_h) = packed;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(kThreads, 1)
    down_q6_mma256_kernel(MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                          const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
                          int base, const float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q6_K>;
    constexpr int kSupers = kIntermediate / 256;
    constexpr int kRowB   = kSb * kSupers;
    const int job         = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const int pass0 = static_cast<int>(blockIdx.y) * kMma256BN;
    if (pass0 + 128 >= count) { return; }

    const int row0 = static_cast<int>(blockIdx.x) * kMmaBM;
    const std::uint8_t* span =
        record_of(source, job_records, expert, job) + g.down_offset + static_cast<std::size_t>(row0) * kRowB;

    extern __shared__ __align__(16) unsigned char smem[];
    __half* As0       = reinterpret_cast<__half*>(smem);
    __half* As1       = As0 + kMmaBM * kMmaBK;
    __half* Bs0       = As1 + kMmaBM * kMmaBK;
    __half* Bs1       = Bs0 + kMma256BN * kMmaBK;
    std::uint8_t* raw = reinterpret_cast<std::uint8_t*>(Bs1 + kMma256BN * kMmaBK);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int wm   = warp >> 2, wn = warp & 3;
    const int qp   = (lane >> 2) & 3;
    const int hi   = (lane >> 4) & 1;
    const int pos  = (lane & 3) + 4 * hi;
    const int qm   = qp & 1, qn = qp >> 1;

    const int dr = tid >> 1, dhalf = tid & 1;
    const int lr = tid >> 2, lc = tid & 3;
    const int rA = wm * 64 + qm * 8 + pos;
    const int rB = wn * 64 + qn * 8 + pos;

    const auto stage_raw = [&](int sb) {
#pragma unroll 1
        for (int i = 0; i < 7; ++i) {
            const int c           = tid + i * kThreads;
            const int r           = c / kQ6RawChunksRow, part = c % kQ6RawChunksRow;
            const int aligned_off = (r * kRowB + sb * kSb) & ~15;
            reinterpret_cast<uint4*>(raw)[c] =
                __ldg(reinterpret_cast<const uint4*>(span + aligned_off + part * 16));
        }
    };

    for (int pass = pass0; pass + 128 < count; pass += static_cast<int>(gridDim.y) * kMma256BN) {
        const int n         = min(kMma256BN, count - pass);
        const float* h_base = h_rows + static_cast<std::size_t>(first + pass) * kIntermediate;

        float acc[4][4][8];
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in)
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0F; }

        const auto load_h256 = [&](int col, int k_off) -> uint4 {
            if (col >= n) { return make_uint4(0, 0, 0, 0); }
            const auto* hp = reinterpret_cast<const __half*>(h_base + static_cast<std::size_t>(col) * kIntermediate);
            return __ldg(reinterpret_cast<const uint4*>(hp + k_off));
        };

        const auto stage_step = [&](const std::uint8_t* raw_r, int g16, bool mis2, float d_sb, __half* dstA,
                                    __half* dstB, int k_off) {
            const uint4 b0 = load_h256(lr, k_off);
            decode_q6_group8_swz32<0>(raw_r, g16, mis2, d_sb, dstA, dr, dhalf * 2);
            *reinterpret_cast<uint4*>(&dstB[swz32(lr, lc)])       = b0;
            *reinterpret_cast<uint4*>(&dstB[swz32(lr + 64, lc)])  = load_h256(lr + 64, k_off);
            const uint4 b2 = load_h256(lr + 128, k_off);
            decode_q6_group8_swz32<1>(raw_r, g16, mis2, d_sb, dstA, dr, dhalf * 2);
            *reinterpret_cast<uint4*>(&dstB[swz32(lr + 128, lc)]) = b2;
            *reinterpret_cast<uint4*>(&dstB[swz32(lr + 192, lc)]) = load_h256(lr + 192, k_off);
        };

        stage_raw(0);
        __syncthreads();
        {
            const int skew            = (dr * kRowB) & 15;
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes + skew;
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));
            stage_step(raw_r, dhalf, false, d_sb, As0, Bs0, lc * 8);
        }
        __syncthreads();

#pragma unroll 1
        for (int sb = 0; sb < kSupers; ++sb) {
            const int skew            = (dr * kRowB + sb * kSb) & 15;
            const bool mis2           = (sb & 1) != 0;
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes + skew;
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));

#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int step = sb * 8 + sub;
                __half* As     = (step & 1) ? As1 : As0;
                __half* Bs     = (step & 1) ? Bs1 : Bs0;
                __half* nAs    = (step & 1) ? As0 : As1;
                __half* nBs    = (step & 1) ? Bs0 : Bs1;

                if (sub == 7 && sb + 1 < kSupers) { stage_raw(sb + 1); }

#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int im_blk = 0; im_blk < 2; ++im_blk) {
                        const uint4 fa0 = *reinterpret_cast<const uint4*>(&As[swz32(rA + (im_blk * 2) * 16, c)]);
                        const uint4 fa1 = *reinterpret_cast<const uint4*>(&As[swz32(rA + (im_blk * 2 + 1) * 16, c)]);
#pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            const uint4 fb = *reinterpret_cast<const uint4*>(&Bs[swz32(rB + in * 16, c)]);
                            mma_m8n8k4_row_col(acc[im_blk * 2][in], fa0.x, fa0.y, fb.x, fb.y);
                            mma_m8n8k4_row_col(acc[im_blk * 2][in], fa0.z, fa0.w, fb.z, fb.w);
                            mma_m8n8k4_row_col(acc[im_blk * 2 + 1][in], fa1.x, fa1.y, fb.x, fb.y);
                            mma_m8n8k4_row_col(acc[im_blk * 2 + 1][in], fa1.z, fa1.w, fb.z, fb.w);
                        }
                    }
                }

                if (sub < 7) {
                    stage_step(raw_r, (sub + 1) * 2 + dhalf, mis2, d_sb, nAs, nBs, (step + 1) * kMmaBK + lc * 8);
                    __syncthreads();
                } else if (sb + 1 < kSupers) {
                    __syncthreads();
                    const int nskew            = (dr * kRowB + (sb + 1) * kSb) & 15;
                    const bool nmis2           = ((sb + 1) & 1) != 0;
                    const std::uint8_t* nraw_r = raw + dr * kQ6RawRowBytes + nskew;
                    const float nd_sb          = __half2float(*reinterpret_cast<const __half*>(nraw_r + 208));
                    stage_step(nraw_r, dhalf, nmis2, nd_sb, nAs, nBs, (step + 1) * kMmaBK + lc * 8);
                    __syncthreads();
                }
            }
        }

        // Coalesced BF16 epilogue via SMEM (Cs = 256 * 128 * 2 = 64 KiB <= 76 KiB SMEM) -> 16-byte uint4 stores!
        __syncthreads();
        const int row_a = (lane & 1) | (4 * hi);
        const int col_a = 2 * ((lane >> 1) & 1);
        auto* Cs        = reinterpret_cast<std::uint16_t*>(smem);
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = wm * 64 + im * 16 + qm * 8 + row_a + (e & 2);
                    const int c = wn * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                    Cs[c * kMmaBM + r] = canon::f32_to_bf16_rn(acc[im][in][e]);
                }
        __syncthreads();
        for (int idx = tid; idx < kMma256BN * (kMmaBM / 8); idx += kThreads) {
            const int c = idx / (kMmaBM / 8);
            const int v = idx % (kMmaBM / 8);
            if (c < n) {
                const int column = dispatch.entries[first + pass + c];
                reinterpret_cast<uint4*>(outputs + static_cast<std::size_t>(column) * kHidden + row0)[v] =
                    reinterpret_cast<const uint4*>(Cs + c * kMmaBM)[v];
            }
        }
        __syncthreads();
    }
}

template <bool TailOnly>
__global__ void __launch_bounds__(kThreads, 1)
    gate_up_q6_mma128_kernel(const __half* __restrict__ x_packed, MoeDispatch dispatch, MoeExpertSource source,
                             RecordLayout g, const std::uint8_t* const* __restrict__ job_records,
                             const std::int32_t* __restrict__ flags, int base, float* __restrict__ h_rows,
                             int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q6_K>; // 210 B
    constexpr int kSupers = kHidden / 256;                 // 8
    constexpr int kRowB   = kSb * kSupers;                 // 1,680 B (exact multiple of 16)
    constexpr int kHalf   = kMmaBM / 2;                    // 64 gate + 64 up
    const int job         = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    int pass0 = static_cast<int>(blockIdx.y) * kMmaBN;
    if constexpr (TailOnly) {
        const int tail_start = (count / kMma256BN) * kMma256BN;
        const int tail_rem   = count - tail_start;
        if (tail_rem <= 0 || tail_rem > kMmaBN) { return; }
        pass0 = tail_start;
    } else {
        if (pass0 >= count) { return; }
    }

    const int u0               = static_cast<int>(blockIdx.x) * kHalf;
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* gate   = record + static_cast<std::size_t>(u0) * kRowB;
    const std::uint8_t* up     = record + g.up_offset + static_cast<std::size_t>(u0) * kRowB;

    extern __shared__ __align__(16) unsigned char smem[];
    __half* As0       = reinterpret_cast<__half*>(smem);
    __half* As1       = As0 + kMmaBM * kMmaBK;
    __half* Bs0       = As1 + kMmaBM * kMmaBK;
    __half* Bs1       = Bs0 + kMmaBN * kMmaBK;
    std::uint8_t* raw = reinterpret_cast<std::uint8_t*>(Bs1 + kMmaBN * kMmaBK);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int wm   = warp >> 1, wn = warp & 1; // 4x2 warps -> 32x64/warp (wm 0..1=gate, wm 2..3=up)
    const int qp   = (lane >> 2) & 3;
    const int hi   = (lane >> 4) & 1;
    const int pos  = (lane & 3) + 4 * hi;
    const int qm   = qp & 1, qn = qp >> 1;

    const int dr = tid >> 1, dhalf = tid & 1;
    const int lr = tid >> 2, lc = tid & 3;
    const int rA = wm * 32 + qm * 8 + pos;
    const int rB = wn * 64 + qn * 8 + pos;

    const auto stage_raw = [&](int sb) {
        const int sb_aligned = (sb * kSb) & ~15;
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            const int c = tid + i * kThreads;
            const int r = c / kQ6RawChunksRow, part = c % kQ6RawChunksRow;
            const std::uint8_t* src = (r < kHalf ? gate + static_cast<std::size_t>(r) * kRowB
                                                 : up + static_cast<std::size_t>(r - kHalf) * kRowB) +
                                      sb_aligned + part * 16;
            reinterpret_cast<uint4*>(raw)[c] = __ldg(reinterpret_cast<const uint4*>(src));
        }
    };

    for (int pass = pass0; pass < count; pass += static_cast<int>(gridDim.y) * kMmaBN) {
        const int n          = min(kMmaBN, count - pass);
        const __half* x_base = x_packed + static_cast<std::size_t>(first + pass) * kHidden;

        float acc[2][4][8];
#pragma unroll
        for (int im = 0; im < 2; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in)
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0F; }

        // Prologue: stage sb=0 raw, decode step 0 into As0, load step 0 B into Bs0.
        stage_raw(0);
        __syncthreads();
        {
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes; // sb=0 -> skew=0, mis2=false
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));
            decode_q6_group16_swz32(raw_r, dhalf, false, d_sb, As0, dr, dhalf * 2);
            const uint4 b0 = (lr < n) ? __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr) * kHidden + lc * 8))
                                      : make_uint4(0, 0, 0, 0);
            const uint4 b1 = (lr + 64 < n) ? __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr + 64) * kHidden + lc * 8))
                                           : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&Bs0[swz32(lr, lc)])      = b0;
            *reinterpret_cast<uint4*>(&Bs0[swz32(lr + 64, lc)]) = b1;
        }
        __syncthreads();

#pragma unroll 1
        for (int sb = 0; sb < kSupers; ++sb) {
            const int skew            = (sb * kSb) & 15;
            const bool mis2           = (skew & 2) != 0;
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes + skew;
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));

#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int step = sb * 8 + sub;
                __half* As     = (step & 1) ? As1 : As0;
                __half* Bs     = (step & 1) ? Bs1 : Bs0;
                __half* nAs    = (step & 1) ? As0 : As1;
                __half* nBs    = (step & 1) ? Bs0 : Bs1;

                uint4 bp0 = make_uint4(0, 0, 0, 0), bp1 = make_uint4(0, 0, 0, 0);
                if (step + 1 < kSupers * 8) {
                    const int k1 = (step + 1) * kMmaBK + lc * 8;
                    if (lr < n) { bp0 = __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr) * kHidden + k1)); }
                    if (lr + 64 < n) { bp1 = __ldg(reinterpret_cast<const uint4*>(x_base + static_cast<std::size_t>(lr + 64) * kHidden + k1)); }
                }
                if (sub == 7 && sb + 1 < kSupers) { stage_raw(sb + 1); }

#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 fa0 = *reinterpret_cast<const uint4*>(&As[swz32(rA, c)]);
                    const uint4 fa1 = *reinterpret_cast<const uint4*>(&As[swz32(rA + 16, c)]);
                    uint4 fb_cur    = *reinterpret_cast<const uint4*>(&Bs[swz32(rB, c)]);
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        uint4 fb_nxt;
                        if (in + 1 < 4) { fb_nxt = *reinterpret_cast<const uint4*>(&Bs[swz32(rB + (in + 1) * 16, c)]); }
                        mma_m8n8k4_row_col(acc[0][in], fa0.x, fa0.y, fb_cur.x, fb_cur.y);
                        mma_m8n8k4_row_col(acc[1][in], fa1.x, fa1.y, fb_cur.x, fb_cur.y);
                        mma_m8n8k4_row_col(acc[0][in], fa0.z, fa0.w, fb_cur.z, fb_cur.w);
                        mma_m8n8k4_row_col(acc[1][in], fa1.z, fa1.w, fb_cur.z, fb_cur.w);
                        if (in + 1 < 4) { fb_cur = fb_nxt; }
                    }
                }

                if (sub < 7) {
                    decode_q6_group16_swz32(raw_r, (sub + 1) * 2 + dhalf, mis2, d_sb, nAs, dr, dhalf * 2);
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr, lc)])      = bp0;
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr + 64, lc)]) = bp1;
                    __syncthreads();
                } else if (sb + 1 < kSupers) {
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr, lc)])      = bp0;
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr + 64, lc)]) = bp1;
                    __syncthreads();
                    const int nskew            = ((sb + 1) * kSb) & 15;
                    const bool nmis2           = (nskew & 2) != 0;
                    const std::uint8_t* nraw_r = raw + dr * kQ6RawRowBytes + nskew;
                    const float nd_sb          = __half2float(*reinterpret_cast<const __half*>(nraw_r + 208));
                    decode_q6_group16_swz32(nraw_r, dhalf, nmis2, nd_sb, nAs, dr, dhalf * 2);
                    __syncthreads();
                }
            }
        }

        // SwiGLU epilogue in 2 halves of 64 cols (Cs = 64 * 128 floats = 32 KiB <= 60 KiB SMEM) -> coalesced uint4 FP16 stores!
        __syncthreads();
        const int row_a = (lane & 1) | (4 * hi);
        const int col_a = 2 * ((lane >> 1) & 1);
        float* Cs       = reinterpret_cast<float*>(smem);
        for (int half_w = 0; half_w < 2; ++half_w) {
            if (half_w * 64 >= n) { break; }
            if (wn == half_w) {
#pragma unroll
                for (int im = 0; im < 2; ++im)
#pragma unroll
                    for (int in = 0; in < 4; ++in)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int r = wm * 32 + im * 16 + qm * 8 + row_a + (e & 2);
                            const int c = in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                            Cs[c * kMmaBM + r] = acc[im][in][e];
                        }
            }
            __syncthreads();
            for (int idx = tid; idx < 64 * (kHalf / 8); idx += kThreads) {
                const int c_local = idx / (kHalf / 8);
                const int k8      = (idx % (kHalf / 8)) * 8;
                const int c_abs   = half_w * 64 + c_local;
                if (c_abs < n) {
                    uint4 packed;
                    auto* h2          = reinterpret_cast<__half2*>(&packed);
                    const float* gcol = Cs + c_local * kMmaBM + k8;
                    const float* ucol = Cs + c_local * kMmaBM + kHalf + k8;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float hv0 = canon::swiglu_f32(gcol[2 * q], ucol[2 * q]);
                        const float hv1 = canon::swiglu_f32(gcol[2 * q + 1], ucol[2 * q + 1]);
                        h2[q]           = __floats2half2_rn(saturate_f16(hv0), saturate_f16(hv1));
                    }
                    const std::size_t entry = static_cast<std::size_t>(first + pass + c_abs);
                    auto* dst_h             = reinterpret_cast<__half*>(h_rows + entry * kIntermediate) + u0 + k8;
                    *reinterpret_cast<uint4*>(dst_h) = packed;
                }
            }
            __syncthreads();
        }
    }
}

template <bool TailOnly>
__global__ void __launch_bounds__(kThreads, 1)
    down_q6_mma128_kernel(MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                          const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
                          int base, const float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q6_K>; // 210 B
    constexpr int kSupers = kIntermediate / 256;           // 2
    constexpr int kRowB   = kSb * kSupers;                 // 420 B
    const int job         = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    int pass0 = static_cast<int>(blockIdx.y) * kMmaBN;
    if constexpr (TailOnly) {
        const int tail_start = (count / kMma256BN) * kMma256BN;
        const int tail_rem   = count - tail_start;
        if (tail_rem <= 0 || tail_rem > kMmaBN) { return; }
        pass0 = tail_start;
    } else {
        if (pass0 >= count) { return; }
    }

    const int row0 = static_cast<int>(blockIdx.x) * kMmaBM;
    const std::uint8_t* span =
        record_of(source, job_records, expert, job) + g.down_offset + static_cast<std::size_t>(row0) * kRowB;

    extern __shared__ __align__(16) unsigned char smem[];
    __half* As0       = reinterpret_cast<__half*>(smem);
    __half* As1       = As0 + kMmaBM * kMmaBK;
    __half* Bs0       = As1 + kMmaBM * kMmaBK;
    __half* Bs1       = Bs0 + kMmaBN * kMmaBK;
    std::uint8_t* raw = reinterpret_cast<std::uint8_t*>(Bs1 + kMmaBN * kMmaBK);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int wm   = warp >> 1, wn = warp & 1;
    const int qp   = (lane >> 2) & 3;
    const int hi   = (lane >> 4) & 1;
    const int pos  = (lane & 3) + 4 * hi;
    const int qm   = qp & 1, qn = qp >> 1;

    const int dr = tid >> 1, dhalf = tid & 1;
    const int lr = tid >> 2, lc = tid & 3;
    const int rA = wm * 32 + qm * 8 + pos;
    const int rB = wn * 64 + qn * 8 + pos;

    const auto stage_raw = [&](int sb) {
#pragma unroll 1
        for (int i = 0; i < 7; ++i) {
            const int c           = tid + i * kThreads;
            const int r           = c / kQ6RawChunksRow, part = c % kQ6RawChunksRow;
            const int aligned_off = (r * kRowB + sb * kSb) & ~15;
            reinterpret_cast<uint4*>(raw)[c] =
                __ldg(reinterpret_cast<const uint4*>(span + aligned_off + part * 16));
        }
    };

    const auto load_h = [&](int col, int k_off, int pass, int n) -> uint4 {
        if (col >= n) { return make_uint4(0, 0, 0, 0); }
        const auto* hp = reinterpret_cast<const __half*>(
            h_rows + static_cast<std::size_t>(first + pass + col) * kIntermediate);
        return __ldg(reinterpret_cast<const uint4*>(hp + k_off));
    };

    for (int pass = pass0; pass < count; pass += static_cast<int>(gridDim.y) * kMmaBN) {
        const int n = min(kMmaBN, count - pass);

        float acc[2][4][8];
#pragma unroll
        for (int im = 0; im < 2; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in)
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0F; }

        stage_raw(0);
        __syncthreads();
        {
            const int skew            = (dr * kRowB) & 15;
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes + skew;
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));
            decode_q6_group16_swz32(raw_r, dhalf, false, d_sb, As0, dr, dhalf * 2);
            *reinterpret_cast<uint4*>(&Bs0[swz32(lr, lc)])      = load_h(lr, lc * 8, pass, n);
            *reinterpret_cast<uint4*>(&Bs0[swz32(lr + 64, lc)]) = load_h(lr + 64, lc * 8, pass, n);
        }
        __syncthreads();

#pragma unroll 1
        for (int sb = 0; sb < kSupers; ++sb) {
            const int skew            = (dr * kRowB + sb * kSb) & 15;
            const bool mis2           = (sb & 1) != 0; // dr * 420 is 0 mod 4
            const std::uint8_t* raw_r = raw + dr * kQ6RawRowBytes + skew;
            const float d_sb          = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));

#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int step = sb * 8 + sub;
                __half* As     = (step & 1) ? As1 : As0;
                __half* Bs     = (step & 1) ? Bs1 : Bs0;
                __half* nAs    = (step & 1) ? As0 : As1;
                __half* nBs    = (step & 1) ? Bs0 : Bs1;

                uint4 bp0 = make_uint4(0, 0, 0, 0), bp1 = make_uint4(0, 0, 0, 0);
                if (step + 1 < kSupers * 8) {
                    const int k1 = (step + 1) * kMmaBK + lc * 8;
                    bp0          = load_h(lr, k1, pass, n);
                    bp1          = load_h(lr + 64, k1, pass, n);
                }
                if (sub == 7 && sb + 1 < kSupers) { stage_raw(sb + 1); }

#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 fa0 = *reinterpret_cast<const uint4*>(&As[swz32(rA, c)]);
                    const uint4 fa1 = *reinterpret_cast<const uint4*>(&As[swz32(rA + 16, c)]);
                    uint4 fb_cur    = *reinterpret_cast<const uint4*>(&Bs[swz32(rB, c)]);
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        uint4 fb_nxt;
                        if (in + 1 < 4) { fb_nxt = *reinterpret_cast<const uint4*>(&Bs[swz32(rB + (in + 1) * 16, c)]); }
                        mma_m8n8k4_row_col(acc[0][in], fa0.x, fa0.y, fb_cur.x, fb_cur.y);
                        mma_m8n8k4_row_col(acc[1][in], fa1.x, fa1.y, fb_cur.x, fb_cur.y);
                        mma_m8n8k4_row_col(acc[0][in], fa0.z, fa0.w, fb_cur.z, fb_cur.w);
                        mma_m8n8k4_row_col(acc[1][in], fa1.z, fa1.w, fb_cur.z, fb_cur.w);
                        if (in + 1 < 4) { fb_cur = fb_nxt; }
                    }
                }

                if (sub < 7) {
                    decode_q6_group16_swz32(raw_r, (sub + 1) * 2 + dhalf, mis2, d_sb, nAs, dr, dhalf * 2);
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr, lc)])      = bp0;
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr + 64, lc)]) = bp1;
                    __syncthreads();
                } else if (sb + 1 < kSupers) {
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr, lc)])      = bp0;
                    *reinterpret_cast<uint4*>(&nBs[swz32(lr + 64, lc)]) = bp1;
                    __syncthreads();
                    const int nskew            = (dr * kRowB + (sb + 1) * kSb) & 15;
                    const bool nmis2           = ((sb + 1) & 1) != 0;
                    const std::uint8_t* nraw_r = raw + dr * kQ6RawRowBytes + nskew;
                    const float nd_sb          = __half2float(*reinterpret_cast<const __half*>(nraw_r + 208));
                    decode_q6_group16_swz32(nraw_r, dhalf, nmis2, nd_sb, nAs, dr, dhalf * 2);
                    __syncthreads();
                }
            }
        }

        // Coalesced BF16 epilogue via SMEM (Cs = 128 * 128 * 2 = 32 KiB <= 60 KiB) -> 16-byte uint4 stores to outputs!
        __syncthreads();
        const int row_a = (lane & 1) | (4 * hi);
        const int col_a = 2 * ((lane >> 1) & 1);
        auto* Cs        = reinterpret_cast<std::uint16_t*>(smem);
#pragma unroll
        for (int im = 0; im < 2; ++im)
#pragma unroll
            for (int in = 0; in < 4; ++in)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = wm * 32 + im * 16 + qm * 8 + row_a + (e & 2);
                    const int c = wn * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                    Cs[c * kMmaBM + r] = canon::f32_to_bf16_rn(acc[im][in][e]);
                }
        __syncthreads();
        for (int idx = tid; idx < kMmaBN * (kMmaBM / 8); idx += kThreads) {
            const int c = idx / (kMmaBM / 8);
            const int v = idx % (kMmaBM / 8);
            if (c < n) {
                const int column = dispatch.entries[first + pass + c];
                reinterpret_cast<uint4*>(outputs + static_cast<std::size_t>(column) * kHidden + row0)[v] =
                    reinterpret_cast<const uint4*>(Cs + c * kMmaBM)[v];
            }
        }
        __syncthreads();
    }
}

#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70_q6_rs.cuh"

template <bool PrecastX, bool Fp16HRows>
__global__ void __launch_bounds__(kThreads, 2)
    gate_up_q6_wide_kernel(const bf16* __restrict__ x, const __half* __restrict__ x_f16, MoeDispatch dispatch,
                           MoeExpertSource source, RecordLayout g, int top_k,
                           const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
                           int base, float* __restrict__ h_rows, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q6_K>; // 210 B
    constexpr int kRowB   = kSb * (kHidden / 256);         // 1,680 B (105 * 16)
    constexpr int kChunks = kQ8GateUpRows * kQ6RawChunksRow; // 896 uint4s
    constexpr int kPer    = (kChunks + kThreads - 1) / kThreads; // 4 uint4s/thread
    constexpr int kSupers = kHidden / 256;                 // 8
    constexpr int kHalf   = kQ8GateUpRows / 2;             // 32
    extern __shared__ __align__(32) unsigned char smem[];
    std::uint8_t* raw = smem;
    auto* As          = reinterpret_cast<__half*>(smem + kQ6GateUpRawBytes);
    auto* Bs          = reinterpret_cast<__half*>(smem + kQ6GateUpRawBytes + kQ8GateUpRows * kLd * 2);
    const int job     = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int u0     = static_cast<int>(blockIdx.x) * kHalf;
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* gate   = record + static_cast<std::size_t>(u0) * kRowB;
    const std::uint8_t* up     = record + g.up_offset + static_cast<std::size_t>(u0) * kRowB;
    const int tid              = static_cast<int>(threadIdx.x);
    const int r = tid >> 2, q4 = tid & 3; // all 256 threads decode: 64 rows x 4 groups of 16 weights
    const int col = tid >> 3, k8 = tid & 7;
    const auto fetch_sb = [&](int sb, uint4 (&pre)[kPer]) {
        const int sb_aligned = (sb * kSb) & ~15;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int c = tid + i * kThreads;
            if (c < kChunks) {
                const int row = c / kQ6RawChunksRow, part = c % kQ6RawChunksRow;
                const std::uint8_t* src = (row < kHalf ? gate + static_cast<std::size_t>(row) * kRowB
                                                       : up + static_cast<std::size_t>(row - kHalf) * kRowB) +
                                          sb_aligned + part * 16;
                pre[i] = __ldg(reinterpret_cast<const uint4*>(src));
            }
        }
    };
    using XPtr = std::conditional_t<PrecastX, const __half*, const bf16*>;
    for (int pass = 0; pass < count; pass += kQ8PassCols) {
        const int n     = min(kQ8PassCols, count - pass);
        const int tiles = (n + kCols - 1) / kCols;
        XPtr xr[kQ8Tiles];
#pragma unroll
        for (int t = 0; t < kQ8Tiles; ++t) {
            const int c          = t * kCols + col;
            const std::size_t tk = static_cast<std::size_t>(dispatch.entries[first + pass + (c < n ? c : 0)] / top_k) * kHidden;
            if constexpr (PrecastX) {
                xr[t] = x_f16 + tk;
            } else {
                xr[t] = x + tk;
            }
        }
        AccWide<kQ8GateUpRows> acc;
        clear_wide<kQ8GateUpRows>(acc);
        uint4 pre[kPer];
        fetch_sb(0, pre);
#pragma unroll 1
        for (int sb = 0; sb < kSupers; ++sb) {
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int c = tid + i * kThreads;
                if (c < kChunks) { reinterpret_cast<uint4*>(raw)[c] = pre[i]; }
            }
            if (sb + 1 < kSupers) { fetch_sb(sb + 1, pre); }
            __syncthreads();
            const int skew  = (sb * kSb) & 15;
            const bool mis2 = (skew & 2) != 0;
            const std::uint8_t* raw_r = raw + r * kQ6RawRowBytes + skew;
            const float d_sb = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));
#pragma unroll 1
            for (int sub_st = 0; sub_st < 4; ++sub_st) {
                const int st = sb * 4 + sub_st;
                // Overlap ALL 4 x gather DRAM loads with the two halves of Q6_K decode (<= 8 live regs):
                // Batch 1 (tiles 0..1) overlaps with half 0; Batch 2 (tiles 2..3) overlaps with half 1!
                const uint4 xv0 = (0 < tiles && col < n)
                                      ? __ldg(reinterpret_cast<const uint4*>(xr[0] + st * kStepK + k8 * 8))
                                      : make_uint4(0, 0, 0, 0);
                const uint4 xv1 = (1 < tiles && (kCols + col) < n)
                                      ? __ldg(reinterpret_cast<const uint4*>(xr[1] + st * kStepK + k8 * 8))
                                      : make_uint4(0, 0, 0, 0);
                decode_q6_group8_f16<0>(raw_r, 4 * sub_st + q4, mis2, d_sb, As + r * kLd + q4 * 16);
                if constexpr (PrecastX) {
                    if (0 < tiles) { *reinterpret_cast<uint4*>(Bs + (0 * kCols + col) * kLd + k8 * 8) = xv0; }
                    if (1 < tiles) { *reinterpret_cast<uint4*>(Bs + (1 * kCols + col) * kLd + k8 * 8) = xv1; }
                } else {
                    if (0 < tiles) { *reinterpret_cast<uint4*>(Bs + (0 * kCols + col) * kLd + k8 * 8) = bf16x8_to_f16x8(xv0); }
                    if (1 < tiles) { *reinterpret_cast<uint4*>(Bs + (1 * kCols + col) * kLd + k8 * 8) = bf16x8_to_f16x8(xv1); }
                }
                const uint4 xv2 = (2 < tiles && (2 * kCols + col) < n)
                                      ? __ldg(reinterpret_cast<const uint4*>(xr[2] + st * kStepK + k8 * 8))
                                      : make_uint4(0, 0, 0, 0);
                const uint4 xv3 = (3 < tiles && (3 * kCols + col) < n)
                                      ? __ldg(reinterpret_cast<const uint4*>(xr[3] + st * kStepK + k8 * 8))
                                      : make_uint4(0, 0, 0, 0);
                decode_q6_group8_f16<1>(raw_r, 4 * sub_st + q4, mis2, d_sb, As + r * kLd + q4 * 16);
                if constexpr (PrecastX) {
                    if (2 < tiles) { *reinterpret_cast<uint4*>(Bs + (2 * kCols + col) * kLd + k8 * 8) = xv2; }
                    if (3 < tiles) { *reinterpret_cast<uint4*>(Bs + (3 * kCols + col) * kLd + k8 * 8) = xv3; }
                } else {
                    if (2 < tiles) { *reinterpret_cast<uint4*>(Bs + (2 * kCols + col) * kLd + k8 * 8) = bf16x8_to_f16x8(xv2); }
                    if (3 < tiles) { *reinterpret_cast<uint4*>(Bs + (3 * kCols + col) * kLd + k8 * 8) = bf16x8_to_f16x8(xv3); }
                }
                __syncthreads();
                mma_step_wide<kQ8GateUpRows>(As, Bs, acc, n);
                if (sub_st < 3 || sb == kSupers - 1) { __syncthreads(); }
            }
        }
        auto* Cs = reinterpret_cast<float*>(As);
        for (int t = 0; t < tiles; ++t) {
            store_result_wide<kQ8GateUpRows>(Cs, acc, t);
            __syncthreads();
            for (int i = tid; i < kHalf * kCols; i += kThreads) {
                const int c = i / kHalf, k = i % kHalf;
                if (t * kCols + c < n) {
                    const float hv = canon::swiglu_f32(Cs[k * kCLd + c], Cs[(k + kHalf) * kCLd + c]);
                    const std::size_t entry = static_cast<std::size_t>(first + pass + t * kCols + c);
                    if constexpr (Fp16HRows) {
                        reinterpret_cast<__half*>(h_rows + entry * kIntermediate)[u0 + k] =
                            __float2half_rn(saturate_f16(hv));
                    } else {
                        h_rows[entry * kIntermediate + u0 + k] = hv;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <bool Fp16HRows>
__global__ void __launch_bounds__(kThreads, 2)
    down_q6_wide_kernel(MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                        const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
                        int base, const float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q6_K>; // 210 B
    constexpr int kRowB   = kSb * (kIntermediate / 256);   // 420 B
    constexpr int kChunks = kDownRows * kQ6RawChunksRow;   // 896 uint4s
    constexpr int kPer    = (kChunks + kThreads - 1) / kThreads; // 4 uint4s/thread
    extern __shared__ __align__(32) unsigned char smem[];
    std::uint8_t* raw = smem;
    auto* As          = reinterpret_cast<__half*>(smem + kQ6DownRawBytes);
    auto* Bs          = reinterpret_cast<__half*>(smem + kQ6DownRawBytes + kDownRows * kLd * 2);
    const int job     = base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int row0   = static_cast<int>(blockIdx.x) * kDownRows;
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const std::uint8_t* span =
        record_of(source, job_records, expert, job) + g.down_offset + static_cast<std::size_t>(row0) * kRowB;
    const int tid = static_cast<int>(threadIdx.x);
    const int r = tid >> 2, q4 = tid & 3;
    const int col = tid >> 3, k8 = tid & 7;
    for (int pass = 0; pass < count; pass += kQ8PassCols) {
        const int n     = min(kQ8PassCols, count - pass);
        const int tiles = (n + kCols - 1) / kCols;
        AccWide<kDownRows> acc;
        clear_wide<kDownRows>(acc);
#pragma unroll 1
        for (int sb = 0; sb < kIntermediate / 256; ++sb) {
#pragma unroll 1
            for (int i = 0; i < kPer; ++i) {
                const int c = tid + i * kThreads;
                if (c < kChunks) {
                    const int row         = c / kQ6RawChunksRow, part = c % kQ6RawChunksRow;
                    const int aligned_off = (row * kRowB + sb * kSb) & ~15;
                    reinterpret_cast<uint4*>(raw)[c] =
                        __ldg(reinterpret_cast<const uint4*>(span + aligned_off + part * 16));
                }
            }
            __syncthreads();
            const int skew  = (r * kRowB + sb * kSb) & 15;
            const bool mis2 = (sb & 1) != 0; // r * 420 is 0 mod 4, so skew & 2 == (sb & 1) * 2
            const std::uint8_t* raw_r = raw + r * kQ6RawRowBytes + skew;
            const float d_sb = __half2float(*reinterpret_cast<const __half*>(raw_r + 208));
#pragma unroll 1
            for (int sub_st = 0; sub_st < 4; ++sub_st) {
                const int st = sb * 4 + sub_st;
                if constexpr (Fp16HRows) {
                    // FP16 h_rows: 1 uint4 load per tile (half the HBM traffic, 0 f32->f16 ALU),
                    // overlapping ALL 4 tiles (0..1 with half 0, 2..3 with half 1) at STACK: 0!
                    const auto load_h16 = [&](int t) {
                        const int c = t * kCols + col;
                        if (t < tiles && c < n) {
                            const auto* hp = reinterpret_cast<const __half*>(
                                h_rows + static_cast<std::size_t>(first + pass + c) * kIntermediate);
                            return __ldg(reinterpret_cast<const uint4*>(hp + st * kStepK + k8 * 8));
                        }
                        return make_uint4(0, 0, 0, 0);
                    };
                    const uint4 h0 = load_h16(0);
                    const uint4 h1 = load_h16(1);
                    decode_q6_group8_f16<0>(raw_r, 4 * sub_st + q4, mis2, d_sb, As + r * kLd + q4 * 16);
                    if (0 < tiles) { *reinterpret_cast<uint4*>(Bs + (0 * kCols + col) * kLd + k8 * 8) = h0; }
                    if (1 < tiles) { *reinterpret_cast<uint4*>(Bs + (1 * kCols + col) * kLd + k8 * 8) = h1; }
                    const uint4 h2 = load_h16(2);
                    const uint4 h3 = load_h16(3);
                    decode_q6_group8_f16<1>(raw_r, 4 * sub_st + q4, mis2, d_sb, As + r * kLd + q4 * 16);
                    if (2 < tiles) { *reinterpret_cast<uint4*>(Bs + (2 * kCols + col) * kLd + k8 * 8) = h2; }
                    if (3 < tiles) { *reinterpret_cast<uint4*>(Bs + (3 * kCols + col) * kLd + k8 * 8) = h3; }
                } else {
                    // Overlap h_rows DRAM loads for tiles 0 & 1 behind the two halves of Q6_K decoding!
                    float4 h0a = make_float4(0, 0, 0, 0), h0b = h0a;
                    if (0 < tiles && col < n) {
                        const float4* p = reinterpret_cast<const float4*>(
                            h_rows + static_cast<std::size_t>(first + pass + col) * kIntermediate + st * kStepK + k8 * 8);
                        h0a = __ldg(p);
                        h0b = __ldg(p + 1);
                    }
                    decode_q6_group8_f16<0>(raw_r, 4 * sub_st + q4, mis2, d_sb, As + r * kLd + q4 * 16);
                    if (0 < tiles) { *reinterpret_cast<uint4*>(Bs + col * kLd + k8 * 8) = f32x8_to_f16x8(h0a, h0b); }
                    float4 h1a = make_float4(0, 0, 0, 0), h1b = h1a;
                    if (1 < tiles && (kCols + col) < n) {
                        const float4* p = reinterpret_cast<const float4*>(
                            h_rows + static_cast<std::size_t>(first + pass + kCols + col) * kIntermediate + st * kStepK + k8 * 8);
                        h1a = __ldg(p);
                        h1b = __ldg(p + 1);
                    }
                    decode_q6_group8_f16<1>(raw_r, 4 * sub_st + q4, mis2, d_sb, As + r * kLd + q4 * 16);
                    if (1 < tiles) { *reinterpret_cast<uint4*>(Bs + (kCols + col) * kLd + k8 * 8) = f32x8_to_f16x8(h1a, h1b); }
#pragma unroll
                    for (int t = 2; t < kQ8Tiles; ++t) {
                        const int c = t * kCols + col;
                        if (t < tiles) {
                            uint4 v = make_uint4(0, 0, 0, 0);
                            if (c < n) {
                                const float4* p = reinterpret_cast<const float4*>(
                                    h_rows + static_cast<std::size_t>(first + pass + c) * kIntermediate + st * kStepK + k8 * 8);
                                v = f32x8_to_f16x8(__ldg(p), __ldg(p + 1));
                            }
                            *reinterpret_cast<uint4*>(Bs + c * kLd + k8 * 8) = v;
                        }
                    }
                }
                __syncthreads();
                mma_step_wide<kDownRows>(As, Bs, acc, n);
                if (sub_st < 3 || sb == (kIntermediate / 256) - 1) { __syncthreads(); }
            }
        }
        auto* Cs = reinterpret_cast<float*>(As);
        for (int t = 0; t < tiles; ++t) {
            store_result_wide<kDownRows>(Cs, acc, t);
            __syncthreads();
            for (int i = tid; i < kDownRows * kCols; i += kThreads) {
                const int c = i / kDownRows, k = i % kDownRows;
                if (t * kCols + c < n) {
                    const int column = dispatch.entries[first + pass + t * kCols + c];
                    reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * kHidden + row0 + k] =
                        canon::f32_to_bf16_rn(Cs[k * kCLd + c]);
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Warp kernels for the K-quant records (Q4_K / Q5_K gate/up, Q5_K / Q6_K down), every job by default: each warp
// decodes its own weight rows from the record straight into mma.m8n8k4 fragments (sm_70's native HMMA shape: four
// quad pairs, each an 8 x 8 x 4 product) and multiplies them by a 16- or 32-column tile of the job's activations,
// staged once in shared memory as FP16. No weight tile passes through shared memory, so a K step has no barrier: the
// block kernels above spent most of a prefill call waiting at theirs. Weights are decoded
// as the block kernels decode them (c m w - o in FP16); the FP32 sums run in another order, fixed, so a call's bits
// repeat.
namespace marlin {

inline constexpr int kWarps   = 8;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kMaxCols = 16;            // columns of a block's tile (two n8 groups)
inline constexpr int kMaxJobs = 64;            // jobs of a launch
inline constexpr int kGroups  = kMaxCols / 8;
inline constexpr int kKChunk  = 512;           // gate/up activations staged a chunk at a time
inline constexpr int kXLd     = kKChunk + 4;   // halves a column: 8-byte reads of eight columns hit distinct banks
inline constexpr int kDownLd  = kIntermediate + 4;

__device__ __forceinline__ void mma(float (&d)[8], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0,
                                    std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t h2_bits(__half2 h) { return *reinterpret_cast<std::uint32_t*>(&h); }

// Four codes (the bytes of `codes`) as two FP16 pairs c (code - zero) + o, A[row][k .. k + 3] of a fragment: each byte
// under a 0x64 exponent byte is the FP16 1024 + code, and bias is 1024 plus the format's zero point (exact).
__device__ __forceinline__ void codes_to_a(std::uint32_t codes, __half2 bias, __half2 c, __half2 o, std::uint32_t& a0,
                                          std::uint32_t& a1) {
    const std::uint32_t lo = __byte_perm(codes, 0x64646464U, 0x5140U);
    const std::uint32_t hi = __byte_perm(codes, 0x64646464U, 0x7362U);
    a0 = h2_bits(__hfma2(c, __hsub2(*reinterpret_cast<const __half2*>(&lo), bias), o));
    a1 = h2_bits(__hfma2(c, __hsub2(*reinterpret_cast<const __half2*>(&hi), bias), o));
}

__device__ __forceinline__ std::uint32_t byte_of(const uint4& v, int i) {
    const std::uint32_t w = i < 4 ? v.x : i < 8 ? v.y : i < 12 ? v.z : v.w;
    return (w >> (8 * (i & 3))) & 0xFFU;
}

// Q4_K / Q5_K sub-block j's scale and offset from the super-block's first 16 bytes (d, dmin, the 12 scale bytes), as
// the expert decoder computes them: c = d sc, o = dmin mn.
__device__ __forceinline__ void k_quant_scale(const uint4& head, int j, __half2& c, __half2& o) {
    const int i  = j & 3;
    const int a0 = static_cast<int>(byte_of(head, 4 + i)), a1 = static_cast<int>(byte_of(head, 8 + i));
    const int a2 = static_cast<int>(byte_of(head, 12 + i));
    const int sc = j < 4 ? (a0 & 63) : ((a2 & 0x0F) | ((a0 >> 6) << 4));
    const int mn = j < 4 ? (a1 & 63) : ((a2 >> 4) | ((a1 >> 6) << 4));
    const float d    = __half2float(__ushort_as_half(static_cast<unsigned short>(head.x & 0xFFFFU)));
    const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(head.x >> 16)));
    c = __float2half2_rn(d * static_cast<float>(sc));
    o = __float2half2_rn(-__fmul_rn(dmin, static_cast<float>(mn)));
}

__device__ __forceinline__ uint4 ldg16(const std::uint8_t* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

// The four quad pairs of a warp share its 8 rows and split each super-block's K four ways (quad pair q the values of
// sub-blocks 2q and 2q + 1, the 32 bytes of nibbles they share), so a row's bytes are read contiguously by four lanes;
// their partial sums are added across the quad pairs at the end (reduce), in a fixed order.

// Quad pair q's bytes of a Q4_K / Q5_K super-block (loaded a step ahead of their use, to keep loads in flight).
template <QType F>
struct KqRaw {
    uint4 head, q0, q1;
    uint2 qh; // Q5_K: qh words 2q, 2q + 1; the quad pair's other lanes on the row hold the rest
};
template <QType F>
__device__ __forceinline__ KqRaw<F> kq_load(const std::uint8_t* b, int q) {
    constexpr bool kFive = F == QType::GGML_Q5_K;
    KqRaw<F> r;
    r.head = ldg16(b);
    const std::uint8_t* qs = b + (kFive ? 48 : 16) + 32 * q;
    r.q0 = ldg16(qs);
    r.q1 = ldg16(qs + 16);
    if constexpr (kFive) {
        r.qh = __ldg(reinterpret_cast<const uint2*>(b + 16 + 8 * q));
    } else {
        r.qh = make_uint2(0, 0);
    }
    return r;
}

// Their 64 values (sub-blocks 2q and 2q + 1) multiplied into acc[group].
template <QType F, int Groups>
__device__ __forceinline__ void kq_mma(const KqRaw<F>& r, int q, const __half* xs, int ld, int xk, int r8, int groups,
                                       float (&acc)[Groups][8]) {
    constexpr bool kFive = F == QType::GGML_Q5_K;
    const __half2 bias = __float2half2_rn(1024.0F);
    const std::uint32_t words[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
    std::uint32_t high[8] = {};
    if constexpr (kFive) { // word t from the row's lane of quad pair t / 2 (lanes 4 apart share a row)
        const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            high[t] = __shfl_sync(0xFFFFFFFFU, (t & 1) ? r.qh.y : r.qh.x, (lane & ~12) | ((t >> 1) << 2));
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int j = 2 * q + h;
        __half2 c, o;
        k_quant_scale(r.head, j, c, o);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            std::uint32_t code = (words[t] >> (4 * h)) & 0x0F0F0F0FU;
            if constexpr (kFive) { code |= ((high[t] >> j) & 0x01010101U) << 4; }
            std::uint32_t a0, a1;
            codes_to_a(code, bias, c, o, a0, a1);
            const int k = xk + 32 * j + 4 * t;
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                if (g < groups) {
                    const uint2 bv = *reinterpret_cast<const uint2*>(xs + (8 * g + r8) * ld + k);
                    mma(acc[g], a0, a1, bv.x, bv.y);
                }
            }
        }
    }
}

// Quad pair q's bytes of a Q6_K super-block (210 bytes, 2-byte aligned): ql words q + 4 i and qh words q + 4 m, so the
// four lanes of a row read 16 contiguous bytes per load; all 16 int8 scales and d. Which 64 values those are is fixed
// by the layout (q6_mma), and the activations are read to match: a product's K order is free.
struct Q6Raw {
    std::uint32_t ql[8], qh[4], sc[4], d;
};
__device__ __forceinline__ Q6Raw q6_load(const std::uint8_t* b, int q) {
    Q6Raw r;
    const auto addr = reinterpret_cast<std::uintptr_t>(b);
    const bool mis  = (addr & 3U) != 0;                       // 2 mod 4: words straddle; warp-uniform
    const auto* w   = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t{3});
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int next  = (lane & ~12) | (((q + 1) & 3) << 2);    // the row's lane of quad pair q + 1
    // Word x of the block from aligned words: misaligned, the low half of aligned x and the high half of aligned x + 1,
    // which the lane of quad pair q + 1 loaded. The shuffled value is the one the *source* lane passes: each lane reads
    // from quad pair q + 1 and so serves quad pair q - 1. Quad pairs 1-3 serve 0-2 their own index i; quad pair 0
    // serves quad pair 3, whose next word starts the following 16 bytes, so it passes index i + 1 (hence q == 0).
    std::uint32_t a[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) { a[i] = (i < 8 || mis) ? __ldg(w + q + 4 * i) : 0U; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t hi = __shfl_sync(0xFFFFFFFFU, q == 0 ? a[i + 1] : a[i], next);
        r.ql[i]                = mis ? __funnelshift_r(a[i], hi, 16) : a[i];
    }
    std::uint32_t h[5];
#pragma unroll
    for (int m = 0; m < 5; ++m) { h[m] = (m < 4 || mis) ? __ldg(w + 32 + q + 4 * m) : 0U; }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const std::uint32_t hi = __shfl_sync(0xFFFFFFFFU, q == 0 ? h[m + 1] : h[m], next);
        r.qh[m]                = mis ? __funnelshift_r(h[m], hi, 16) : h[m];
    }
    // Scales (bytes 192 .. 207) and d (208, 209): every lane all of them. Aligned, the word past the scales would run
    // past the block (a record's last row), so d is its own 16-bit load then.
    std::uint32_t s[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) { s[k] = (k < 4 || mis) ? __ldg(w + 48 + k) : 0U; }
#pragma unroll
    for (int k = 0; k < 4; ++k) { r.sc[k] = mis ? __funnelshift_r(s[k], s[k + 1], 16) : s[k]; }
    r.d = mis ? (s[4] >> 16) : static_cast<std::uint32_t>(__ldg(reinterpret_cast<const unsigned short*>(b + 208)));
    return r;
}

// ql word i (bytes 4 q + 16 i): half i / 4, low or high 32 bytes of it by (i / 2) & 1, value offset l = 4 q + 16 (i & 1);
// its low nibbles are sub-group qq = (i / 2) & 1, high ones qq + 2, with qh word 2 half + (i & 1)'s bits 2 qq above.
// Value 128 half + 32 qq + l + e: w = code - 32, scale index (value / 16).
template <int Groups>
__device__ __forceinline__ void q6_mma(const Q6Raw& r, int q, const __half* xs, int ld, int xk, int r8, int groups,
                                       float (&acc)[Groups][8]) {
    const float d      = __half2float(__ushort_as_half(static_cast<unsigned short>(r.d & 0xFFFFU)));
    const __half2 bias = __float2half2_rn(1056.0F); // 1024 + 32
    const __half2 zero = __float2half2_rn(0.0F);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int half = i >> 2, part = (i >> 1) & 1, l = 4 * q + 16 * (i & 1);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int qq = part + 2 * s;
            const int si = 8 * half + 2 * qq + (i & 1); // l / 16 == i & 1
            const int scale = static_cast<std::int8_t>((r.sc[si >> 2] >> (8 * (si & 3))) & 0xFFU);
            const __half2 c = __float2half2_rn(d * static_cast<float>(scale));
            const std::uint32_t code = ((r.ql[i] >> (4 * s)) & 0x0F0F0F0FU) |
                                       (((r.qh[2 * half + (i & 1)] >> (2 * qq)) & 0x03030303U) << 4);
            std::uint32_t a0, a1;
            codes_to_a(code, bias, c, zero, a0, a1);
            const int k = xk + 128 * half + 32 * qq + l;
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                if (g < groups) {
                    const uint2 bv = *reinterpret_cast<const uint2*>(xs + (8 * g + r8) * ld + k);
                    mma(acc[g], a0, a1, bv.x, bv.y);
                }
            }
        }
    }
}

// q6_mma for a gate row and its up row together: each activation fragment read feeds both products (each
// accumulator's mma order is q6_mma's).
template <int Groups>
__device__ __forceinline__ void q6_mma2(const Q6Raw& rg, const Q6Raw& ru, int q, const __half* xs, int ld, int xk,
                                        int r8, int groups, float (&acc_g)[Groups][8], float (&acc_u)[Groups][8]) {
    const float dg     = __half2float(__ushort_as_half(static_cast<unsigned short>(rg.d & 0xFFFFU)));
    const float du     = __half2float(__ushort_as_half(static_cast<unsigned short>(ru.d & 0xFFFFU)));
    const __half2 bias = __float2half2_rn(1056.0F); // 1024 + 32
    const __half2 zero = __float2half2_rn(0.0F);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int half = i >> 2, part = (i >> 1) & 1, l = 4 * q + 16 * (i & 1);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int qq = part + 2 * s;
            const int si = 8 * half + 2 * qq + (i & 1);
            const int sg = static_cast<std::int8_t>((rg.sc[si >> 2] >> (8 * (si & 3))) & 0xFFU);
            const int su = static_cast<std::int8_t>((ru.sc[si >> 2] >> (8 * (si & 3))) & 0xFFU);
            const std::uint32_t code_g = ((rg.ql[i] >> (4 * s)) & 0x0F0F0F0FU) |
                                         (((rg.qh[2 * half + (i & 1)] >> (2 * qq)) & 0x03030303U) << 4);
            const std::uint32_t code_u = ((ru.ql[i] >> (4 * s)) & 0x0F0F0F0FU) |
                                         (((ru.qh[2 * half + (i & 1)] >> (2 * qq)) & 0x03030303U) << 4);
            std::uint32_t g0, g1, u0, u1;
            codes_to_a(code_g, bias, __float2half2_rn(dg * static_cast<float>(sg)), zero, g0, g1);
            codes_to_a(code_u, bias, __float2half2_rn(du * static_cast<float>(su)), zero, u0, u1);
            const int k = xk + 128 * half + 32 * qq + l;
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                if (g < groups) {
                    const uint2 bv = *reinterpret_cast<const uint2*>(xs + (8 * g + r8) * ld + k);
                    mma(acc_g[g], g0, g1, bv.x, bv.y);
                    mma(acc_u[g], u0, u1, bv.x, bv.y);
                }
            }
        }
    }
}

// The gate and up rows' values of one step together: each activation fragment read feeds both products.
template <QType F, int Groups>
__device__ __forceinline__ void kq_mma2(const KqRaw<F>& rg, const KqRaw<F>& ru, int q, const __half* xs, int ld, int xk,
                                        int r8, int groups, float (&acc_g)[Groups][8], float (&acc_u)[Groups][8]) {
    constexpr bool kFive = F == QType::GGML_Q5_K;
    const __half2 bias = __float2half2_rn(1024.0F);
    const std::uint32_t wg[8] = {rg.q0.x, rg.q0.y, rg.q0.z, rg.q0.w, rg.q1.x, rg.q1.y, rg.q1.z, rg.q1.w};
    const std::uint32_t wu[8] = {ru.q0.x, ru.q0.y, ru.q0.z, ru.q0.w, ru.q1.x, ru.q1.y, ru.q1.z, ru.q1.w};
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int j = 2 * q + h;
        __half2 cg, og, cu, ou;
        k_quant_scale(rg.head, j, cg, og);
        k_quant_scale(ru.head, j, cu, ou);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            std::uint32_t code_g = (wg[t] >> (4 * h)) & 0x0F0F0F0FU, code_u = (wu[t] >> (4 * h)) & 0x0F0F0F0FU;
            if constexpr (kFive) { // qh word t from the row's lane of quad pair t / 2 (lanes 4 apart share a row)
                const int src = (lane & ~12) | ((t >> 1) << 2);
                const std::uint32_t hg = __shfl_sync(0xFFFFFFFFU, (t & 1) ? rg.qh.y : rg.qh.x, src);
                const std::uint32_t hu = __shfl_sync(0xFFFFFFFFU, (t & 1) ? ru.qh.y : ru.qh.x, src);
                code_g |= ((hg >> j) & 0x01010101U) << 4;
                code_u |= ((hu >> j) & 0x01010101U) << 4;
            }
            std::uint32_t g0, g1, u0, u1;
            codes_to_a(code_g, bias, cg, og, g0, g1);
            codes_to_a(code_u, bias, cu, ou, u0, u1);
            const int k = xk + 32 * j + 4 * t;
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                if (g < groups) {
                    const uint2 bv = *reinterpret_cast<const uint2*>(xs + (8 * g + r8) * ld + k);
                    mma(acc_g[g], g0, g1, bv.x, bv.y);
                    mma(acc_u[g], u0, u1, bv.x, bv.y);
                }
            }
        }
    }
}

// Q8_0 has eight 34-byte blocks per 256 weights. A quad pair owns two blocks of one row.
// The codes are 2-byte aligned and are read without crossing the end of the record.
__device__ __forceinline__ std::uint32_t q8_codes(const std::uint8_t* p) {
    const auto* halves = reinterpret_cast<const std::uint16_t*>(p);
    const auto low = static_cast<std::uint32_t>(__ldg(halves));
    const auto high = static_cast<std::uint32_t>(__ldg(halves + 1));
    return (low | (high << 16)) ^ 0x80808080U;
}

template <int Groups, bool GateUp>
__device__ __forceinline__ void q8_mma(const std::uint8_t* gate, const std::uint8_t* up, int q, const __half* xs,
                                       int ld, int xk, int r8, int groups, float (&acc)[Groups][8],
                                       float (*acc_up)[8]) {
    const __half2 bias = __float2half2_rn(1152.0F); // XOR puts the signed code at 128 + code.
    const __half2 zero = __float2half2_rn(0.0F);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int block = 2 * q + b;
        const auto* gate_block = gate + block * 34;
        const __half2 gate_scale = __half2half2(__ushort_as_half(__ldg(reinterpret_cast<const std::uint16_t*>(gate_block))));
        const std::uint8_t* up_block = nullptr;
        __half2 up_scale;
        if constexpr (GateUp) {
            up_block = up + block * 34;
            up_scale = __half2half2(__ushort_as_half(__ldg(reinterpret_cast<const std::uint16_t*>(up_block))));
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            std::uint32_t a0, a1, u0, u1;
            codes_to_a(q8_codes(gate_block + 2 + 4 * t), bias, gate_scale, zero, a0, a1);
            if constexpr (GateUp) {
                codes_to_a(q8_codes(up_block + 2 + 4 * t), bias, up_scale, zero, u0, u1);
            }
            const int k = xk + 32 * block + 4 * t;
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                if (g < groups) {
                    const uint2 activation = *reinterpret_cast<const uint2*>(xs + (8 * g + r8) * ld + k);
                    mma(acc[g], a0, a1, activation.x, activation.y);
                    if constexpr (GateUp) { mma(acc_up[g], u0, u1, activation.x, activation.y); }
                }
            }
        }
    }
}

template <QType D>
using DownRaw = std::conditional_t<D == QType::GGML_Q6_K, Q6Raw, KqRaw<D>>;
template <QType D>
__device__ __forceinline__ DownRaw<D> down_load(const std::uint8_t* b, int q) {
    if constexpr (D == QType::GGML_Q6_K) { return q6_load(b, q); } else { return kq_load<D>(b, q); }
}
template <QType D, int Groups>
__device__ __forceinline__ void down_mma(const DownRaw<D>& r, int q, const __half* xs, int ld, int xk, int r8,
                                         int groups, float (&acc)[Groups][8]) {
    if constexpr (D == QType::GGML_Q6_K) { q6_mma(r, q, xs, ld, xk, r8, groups, acc); } else { kq_mma<D>(r, q, xs, ld, xk, r8, groups, acc); }
}

// Adds the four quad pairs' partial sums (lanes 4 and 8 apart hold the same outputs), in a fixed order.
template <int Groups>
__device__ __forceinline__ void reduce(float (&acc)[Groups][8]) {
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[g][i] += __shfl_xor_sync(0xFFFFFFFFU, acc[g][i], 4);
            acc[g][i] += __shfl_xor_sync(0xFFFFFFFFU, acc[g][i], 8);
        }
    }
}

// The launch's work items: for each of its jobs (base .. base + jobs, at most kMaxJobs) of at most `columns` columns,
// its row blocks' 16-column tiles, a row block's tiles adjacent (the later tiles find its weights in L2). Block b
// takes item b; returns false past the last.
struct Work {
    int job, expert, first, count, row_block;
};
template <int RowBlocks, int Cols>
__device__ bool find_work(const MoeDispatch& dispatch, const std::int32_t* flags, int base, int jobs, int columns,
                          Work& w) {
    __shared__ int units[kMaxJobs + 1];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kMaxJobs) {
        int n = 0;
        const int job = base + tid;
        if (tid < jobs && job < *dispatch.job_count && (flags == nullptr || flags[job] == 0)) {
            const int expert = dispatch.jobs[job];
            const int count  = dispatch.offsets[expert + 1] - dispatch.offsets[expert];
            if (count > 0 && count <= columns) { n = RowBlocks * ((count + Cols - 1) / Cols); }
        }
        units[tid + 1] = n;
    }
    __syncthreads();
    if (tid == 0) {
        units[0] = 0;
        for (int i = 1; i <= kMaxJobs; ++i) { units[i] += units[i - 1]; }
    }
    __syncthreads();
    const int b = static_cast<int>(blockIdx.x);
    if (b >= units[kMaxJobs]) { return false; }
    int t = 0;
    while (units[t + 1] <= b) { ++t; }
    w.job           = base + t;
    w.expert        = dispatch.jobs[w.job];
    const int first = dispatch.offsets[w.expert], count = dispatch.offsets[w.expert + 1] - first;
    const int tiles = (count + Cols - 1) / Cols;
    const int rem   = b - units[t];
    w.row_block     = rem / tiles;
    const int tile  = rem % tiles;
    w.first         = first + tile * Cols;
    w.count         = min(Cols, count - tile * Cols);
    return true;
}

inline constexpr int kRows = 8;       // a warp's rows (gate/up), or a group of them (down)
inline constexpr int kDownGroups = 4; // a down warp's row groups

// One block per (64 intermediates, job): warp w the gate and up rows of 8 of them; SwiGLU in registers into h_rows.
template <QType F>
__global__ void __launch_bounds__(kThreads, 2)
    gate_up_kernel(const bf16* __restrict__ x, MoeDispatch dispatch, MoeExpertSource source, RecordLayout g, int top_k,
                   const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
                   int base, int jobs, int columns, float* __restrict__ h_rows) {
    constexpr int kRowB = kSuperBytes<F> * (kHidden / 256);
    __shared__ __align__(16) __half xs[kMaxCols * kXLd];
    Work w;
    if (!find_work<kIntermediate / (kWarps * kRows), kMaxCols>(dispatch, flags, base, jobs, columns, w)) { return; }
    const int job = w.job, expert = w.expert, first = w.first, count = w.count, row_block = w.row_block;
    const int groups = (count + 7) / 8;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int q = (lane >> 2) & 3, r8 = (lane & 3) + 4 * (lane >> 4);
    const int u0 = row_block * (kWarps * kRows) + warp * kRows;
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* gate   = record + static_cast<std::size_t>(u0 + r8) * kRowB;
    const std::uint8_t* up     = record + g.up_offset + static_cast<std::size_t>(u0 + r8) * kRowB;
    constexpr int kSupers = kHidden / 256, kChunkSupers = kKChunk / 256;
    float acc_g[kGroups][8] = {}, acc_u[kGroups][8] = {};
    DownRaw<F> raw_g, raw_u;
    if constexpr (F != QType::GGML_Q8_0) {
        raw_g = down_load<F>(gate, q);
        raw_u = down_load<F>(up, q);
    }
#pragma unroll 1
    for (int super = 0; super < kSupers; ++super) {
        DownRaw<F> next_g, next_u;
        if constexpr (F != QType::GGML_Q8_0) {
            const int next = super + 1 < kSupers ? super + 1 : super;
            next_g = down_load<F>(gate + next * kSuperBytes<F>, q);
            next_u = down_load<F>(up + next * kSuperBytes<F>, q);
        }
        if (super % kChunkSupers == 0) {
            const int k0 = super * 256;
            __syncthreads(); // the previous chunk read
            for (int i = tid; i < kMaxCols * (kKChunk / 8); i += kThreads) {
                const int c = i / (kKChunk / 8), k8 = i % (kKChunk / 8);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (c < count) {
                    const bf16* row = x + static_cast<std::size_t>(dispatch.entries[first + c] / top_k) * kHidden;
                    v = bf16x8_to_f16x8(__ldg(reinterpret_cast<const uint4*>(row + k0 + 8 * k8)));
                }
                // 8-byte stores: a column's stride (kXLd halves) is a multiple of 4 bytes but not of 16.
                auto* dst = reinterpret_cast<uint2*>(xs + c * kXLd + 8 * k8);
                dst[0] = make_uint2(v.x, v.y);
                dst[1] = make_uint2(v.z, v.w);
            }
            __syncthreads();
        }
        const int xk = 256 * (super % kChunkSupers);
        if constexpr (F == QType::GGML_Q8_0) {
            q8_mma<kGroups, true>(gate + super * kSuperBytes<F>, up + super * kSuperBytes<F>,
                                   q, xs, kXLd, xk, r8, groups, acc_g, acc_u);
        } else {
            if constexpr (F == QType::GGML_Q6_K) {
                q6_mma2<kGroups>(raw_g, raw_u, q, xs, kXLd, xk, r8, groups, acc_g, acc_u);
            } else {
                kq_mma2<F, kGroups>(raw_g, raw_u, q, xs, kXLd, xk, r8, groups, acc_g, acc_u);
            }
            raw_g = next_g;
            raw_u = next_u;
        }
    }
    reduce(acc_g);
    reduce(acc_u);
#pragma unroll
    for (int gi = 0; gi < kGroups; ++gi) {
        if (gi >= groups) { continue; }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i >> 1) != q) { continue; } // quad pair q writes outputs 2q, 2q + 1 of the eight its lanes hold
            const int row = (lane & 1) + (i & 2) + 4 * (lane >> 4);
            const int col = 8 * gi + (i & 4) + (lane & 2) + (i & 1);
            if (col < count) {
                h_rows[static_cast<std::size_t>(first + col) * kIntermediate + u0 + row] =
                    canon::swiglu_f32(acc_g[gi][i], acc_u[gi][i]);
            }
        }
    }
}

// One block per (256 output rows, Cols-column tile of a job): warp w 32 of the rows; the tile's h rows staged once
// as FP16 (saturated, as the block kernel stages them). A tile re-reads the rows' weights (from L2 when its neighbour
// just read them): long calls take 32-column tiles, short ones 16 (more blocks).
template <QType D, int Cols>
__global__ void __launch_bounds__(kThreads, 2)
    down_kernel(MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags, int base,
                int jobs, int columns, const float* __restrict__ h_rows, bf16* __restrict__ outputs) {
    constexpr int kRowB = kSuperBytes<D> * (kIntermediate / 256);
    __shared__ __align__(16) __half xs[Cols * kDownLd];
    Work w;
    if (!find_work<kHidden / (kWarps * kRows * kDownGroups), Cols>(dispatch, flags, base, jobs, columns, w)) { return; }
    const int job = w.job, expert = w.expert, first = w.first, count = w.count, row_block = w.row_block;
    const int groups = (count + 7) / 8;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int q = (lane >> 2) & 3, r8 = (lane & 3) + 4 * (lane >> 4);
    for (int i = tid; i < Cols * (kIntermediate / 8); i += kThreads) {
        const int c = i / (kIntermediate / 8), k8 = i % (kIntermediate / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (c < count) {
            const float4* p = reinterpret_cast<const float4*>(h_rows + static_cast<std::size_t>(first + c) * kIntermediate + 8 * k8);
            v = f32x8_to_f16x8(p[0], p[1]);
        }
        auto* dst = reinterpret_cast<uint2*>(xs + c * kDownLd + 8 * k8);
        dst[0] = make_uint2(v.x, v.y);
        dst[1] = make_uint2(v.z, v.w);
    }
    __syncthreads();
    // The warp's kDownGroups groups of 8 rows (one activation staging serves them all), each step's bytes loaded a step
    // ahead.
    constexpr int kSupers = kIntermediate / 256, kSteps = kDownGroups * kSupers;
    const int r0 = row_block * (kWarps * kRows * kDownGroups) + warp * kRows * kDownGroups;
    const std::uint8_t* rows = record_of(source, job_records, expert, job) + g.down_offset +
                               static_cast<std::size_t>(r0 + r8) * kRowB;
    const auto at = [&](int step) { return rows + static_cast<std::size_t>(step / kSupers) * kRows * kRowB +
                                           (step % kSupers) * kSuperBytes<D>; };
    float acc[(Cols / 8)][8] = {};
    DownRaw<D> raw;
    if constexpr (D != QType::GGML_Q8_0) { raw = down_load<D>(at(0), q); }
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
        const int k = 256 * (step % kSupers);
        if constexpr (D == QType::GGML_Q8_0) {
            q8_mma<(Cols / 8), false>(at(step), nullptr, q, xs, kDownLd, k, r8, groups, acc, nullptr);
        } else {
            const DownRaw<D> next = down_load<D>(at(step + 1 < kSteps ? step + 1 : step), q);
            down_mma<D, (Cols / 8)>(raw, q, xs, kDownLd, k, r8, groups, acc);
            raw = next;
        }
        if (step % kSupers != kSupers - 1) { continue; }
        reduce(acc);
        const int rg = r0 + kRows * (step / kSupers);
#pragma unroll
        for (int gi = 0; gi < (Cols / 8); ++gi) {
            if (gi >= groups) { continue; }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i >> 1) != q) { continue; }
                const int r   = rg + (lane & 1) + (i & 2) + 4 * (lane >> 4);
                const int col = 8 * gi + (i & 4) + (lane & 2) + (i & 1);
                if (col < count) {
                    const int column = dispatch.entries[first + col];
                    reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * kHidden + r] =
                        canon::f32_to_bf16_rn(acc[gi][i]);
                }
            }
        }
#pragma unroll
        for (int gi = 0; gi < (Cols / 8); ++gi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[gi][i] = 0.0F; }
        }
    }
}

} // namespace marlin

template <QType F>
void launch_gate_up(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, const RecordLayout& g,
                    int top_k, const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                    float* h_rows, cudaStream_t stream, int skip_upto) {
    if (g.gate_up_row_bytes != static_cast<std::uint32_t>(kSuperBytes<F> * (kHidden / 256)) || g.up_offset % 16 != 0) {
        throw std::invalid_argument("expert hmma: the record's gate/up rows are not the format's");
    }
    constexpr int bytes = Smem<kGateUpRows, kGateUpRows * kSuperBytes<F>>::kBytes;
    // Above 48 KB of dynamic shared memory needs the attribute, per kernel and device (the lambda's type is this
    // instantiation's own, so configure_cuda_device_once keys it per format).
    configure_cuda_device_once([] {
        return cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_hmma_kernel<F>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    });
    gate_up_hmma_kernel<F><<<dim3(kIntermediate / (kGateUpRows / 2), jobs), kThreads, bytes, stream>>>(
        x, dispatch, source, g, top_k, job_records, flags, base, h_rows, skip_upto);
}

template <QType D>
void launch_down(const MoeDispatch& dispatch, const MoeExpertSource& source, const RecordLayout& g,
                 const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                 const float* h_rows, bf16* outputs, cudaStream_t stream, int skip_upto) {
    if (g.down_row_bytes != static_cast<std::uint32_t>(kSuperBytes<D> * (kIntermediate / 256)) || g.down_offset % 16 != 0) {
        throw std::invalid_argument("expert hmma: the record's down rows are not the format's");
    }
    constexpr int bytes = Smem<kDownRows, kDownRows * kSuperBytes<D> * (kIntermediate / 256)>::kBytes;
    configure_cuda_device_once([] {
        return cudaFuncSetAttribute(reinterpret_cast<const void*>(down_hmma_kernel<D>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    });
    down_hmma_kernel<D><<<dim3(kHidden / kDownRows, jobs), kThreads, bytes, stream>>>(dispatch, source, g, job_records,
                                                                                    flags, base, h_rows, outputs,
                                                                                    skip_upto);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { throw std::runtime_error(std::string("expert hmma ") + what + ": " + cudaGetErrorString(e)); }
}

} // namespace
#endif

void experts_qwen4_a3b(QType gate_up, QType down, const __nv_bfloat16* x, const MoeDispatch& dispatch,
                       const MoeExpertSource& source, const RecordLayout& record, int top_k,
                       const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                       int columns, float* h_rows, __nv_bfloat16* outputs, cudaStream_t stream,
                       bool single_pass) {
#if defined(NINFER_SM70)
    if (!serves(gate_up, down)) { throw std::invalid_argument("expert hmma: no kernel for this record's formats"); }
    // Narrow jobs (at most marlin::kMaxCols columns) on the warp kernels where they read the format; the block kernels
    // skip them then and take the rest.
    // The warp kernels, in launches of at most marlin::kMaxJobs jobs; each grid: its jobs' 16-column tiles times their
    // row blocks, bounded by the call's columns.
    const int narrow = marlin_columns();
    const bool q8_warp = q8_warp_enabled();
    const bool q6_wide = q6_wide_enabled();
    const bool rs_call = q6_rs_enabled() && single_pass && flags == nullptr && top_k >= 2;
    const int q6_min = rs_call ? q6_rs_min_columns() : q6_wide_min_columns();
    // Q6_K takes the 128-column 2-CTA/SM block HMMA kernels when average columns/expert is high enough
    // to amortize 128-column tiles; narrower calls stay on marlin without launching an empty wide grid.
    const bool q6_use_wide = q6_wide && columns * top_k > 40 * kExperts;
    const int narrow_gu = gate_up == QType::GGML_Q6_K ? (q6_use_wide ? std::min(narrow, q6_min) : std::max(narrow, columns)) : narrow;
    const int narrow_dn = down == QType::GGML_Q6_K ? (q6_use_wide ? std::min(narrow, q6_min) : std::max(narrow, columns)) : narrow;
    const bool narrow_gate_up = narrow_gu > 0 && (gate_up == QType::GGML_Q4_K || gate_up == QType::GGML_Q5_K ||
                                                 gate_up == QType::GGML_Q6_K || (gate_up == QType::GGML_Q8_0 && q8_warp));
    const bool narrow_down = narrow_dn > 0 && (down == QType::GGML_Q5_K || down == QType::GGML_Q6_K ||
                                           (down == QType::GGML_Q8_0 && q8_warp));
    const auto max_tiles      = [&](int n, int cols, int limit) { // no job holds more than the call's columns
        const int widest = std::min(limit, columns);
        return std::min(n * ((widest + cols - 1) / cols), (columns * top_k + cols - 1) / cols + n);
    };
    if (narrow_gate_up) {
        constexpr int kRowBlocks = kIntermediate / (marlin::kWarps * marlin::kRows);
        for (int b = base; b < base + jobs; b += marlin::kMaxJobs) {
            const int n = std::min(marlin::kMaxJobs, base + jobs - b);
            const int blocks = kRowBlocks * max_tiles(n, marlin::kMaxCols, narrow_gu);
            const auto launch = [&](auto kernel) {
                kernel<<<blocks, marlin::kThreads, 0, stream>>>(x, dispatch, source, record, top_k,
                                                               job_records, flags, b, n, narrow_gu, h_rows);
            };
            if (gate_up == QType::GGML_Q8_0) { launch(marlin::gate_up_kernel<QType::GGML_Q8_0>); }
            else if (gate_up == QType::GGML_Q4_K) { launch(marlin::gate_up_kernel<QType::GGML_Q4_K>); }
            else if (gate_up == QType::GGML_Q6_K) { launch(marlin::gate_up_kernel<QType::GGML_Q6_K>); }
            else { launch(marlin::gate_up_kernel<QType::GGML_Q5_K>); }
        }
        check("narrow gate/up");
    }
    const int skip_gate_up = narrow_gate_up ? narrow_gu : 0;
    // When both gate/up and down take the Q6_K wide kernels with the same skip threshold, wide jobs'
    // h_rows entries are disjoint from narrow jobs' FP32 entries, so store wide h_rows directly in FP16
    // (halves HBM traffic and removes 32x redundant f32->f16 casts in down_q6_wide_kernel).
    // When single_pass && flags == nullptr && top_k >= 2, outputs (BF16 [2048, K*T]) is unused until down
    // runs, so pre-cast x (BF16 [2048, T]) -> FP16 into outputs once instead of 128x inside gate_up!
    const bool q6_pair_fp16_h =
        q6_wide && q6_use_wide && gate_up == QType::GGML_Q6_K && down == QType::GGML_Q6_K &&
        skip_gate_up == (narrow_down ? narrow_dn : 0);
    const bool q6_precast_x =
        q6_pair_fp16_h && single_pass && flags == nullptr && top_k >= 2 && skip_gate_up < columns;
    // Column passes of a job the role-split kernels run side by side: three more than the average job needs (jobs are
    // far from average: at 30K two thirds of the entries sit in jobs of more than 512 columns; 5 or 6 measured best
    // at 8,192 columns, where 3 cost 2.5% more and 1 cost 10% more).
    const int rs_grid = std::clamp((columns * top_k / kExperts + kRsCols - 1) / kRsCols + 3, 1, kRsMaxGrid);
    // No job holds more columns than the call: past that the block kernels have nothing to do.
    if (skip_gate_up < columns) {
        switch (gate_up) {
        case QType::GGML_Q8_0:
            if (q8_wide_enabled()) {
                if (record.gate_up_row_bytes != static_cast<std::uint32_t>(kSuperBytes<QType::GGML_Q8_0> * (kHidden / 256)) ||
                    record.up_offset % 16 != 0) {
                    throw std::invalid_argument("expert hmma: the record's gate/up rows are not Q8_0's");
                }
                configure_cuda_device_once([] {
                    return cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q8_wide_kernel),
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
                });
                gate_up_q8_wide_kernel<<<dim3(kIntermediate / (kQ8GateUpRows / 2), jobs), kThreads, kQ8GateUpSmemBytes, stream>>>(
                    x, dispatch, source, record, top_k, job_records, flags, base, h_rows, skip_gate_up);
            } else {
                launch_gate_up<QType::GGML_Q8_0>(x, dispatch, source, record, top_k, job_records, flags, base, jobs, h_rows, stream, skip_gate_up);
            }
            break;
        case QType::GGML_Q4_K: launch_gate_up<QType::GGML_Q4_K>(x, dispatch, source, record, top_k, job_records, flags, base, jobs, h_rows, stream, skip_gate_up); break;
        case QType::GGML_Q6_K:
            if (record.gate_up_row_bytes != static_cast<std::uint32_t>(kSuperBytes<QType::GGML_Q6_K> * (kHidden / 256)) ||
                record.up_offset % 16 != 0) {
                throw std::invalid_argument("expert hmma: the record's gate/up rows are not Q6_K's");
            }
            if (q6_precast_x && q6_rs_enabled()) {
                // x as FP16 in `outputs` (free until down runs), read by token: no packed per-entry copy.
                const std::size_t vecs = static_cast<std::size_t>(columns) * (kHidden / 8);
                auto* x_f16            = reinterpret_cast<__half*>(outputs);
                cast_bf16_to_f16_kernel<<<static_cast<unsigned>((vecs + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                    x, x_f16, vecs);
                configure_cuda_device_once([] {
                    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(q6_rs_kernel<true>),
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kRsSmem);
                    if (e == cudaSuccess) {
                        e = cudaFuncSetAttribute(reinterpret_cast<const void*>(q6_rs_kernel<true>),
                                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                    }
                    return e;
                });
                q6_rs_kernel<true><<<dim3(kIntermediate / (kRsRows / 2), rs_grid, jobs), kRsThreads, kRsSmem, stream>>>(
                    x_f16, dispatch, source, record, job_records, flags, base, top_k, h_rows, nullptr, skip_gate_up);
            } else if (q6_precast_x && q6_mma128_enabled()) {
                const int total_entries = columns * top_k;
                auto* x_packed          = reinterpret_cast<__half*>(outputs);
                pack_x_bf16_to_f16_kernel<<<static_cast<unsigned>((total_entries + 7) / 8), kThreads, 0, stream>>>(
                    x, dispatch, top_k, total_entries, x_packed);
                if (q6_mma256_enabled() && columns * top_k > 128 * kExperts) {
                    configure_cuda_device_once([] {
                        cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_mma256_kernel),
                                                             cudaFuncAttributeMaxDynamicSharedMemorySize, kMmaSmem256);
                        if (e == cudaSuccess) {
                            e = cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_mma256_kernel),
                                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                                     cudaSharedmemCarveoutMaxShared);
                        }
                        if (e == cudaSuccess) {
                            e = cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_mma128_kernel<true>),
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kMmaSmem128);
                        }
                        if (e == cudaSuccess) {
                            e = cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_mma128_kernel<true>),
                                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                                     cudaSharedmemCarveoutMaxShared);
                        }
                        return e;
                    });
                    gate_up_q6_mma256_kernel<<<dim3(kIntermediate / (kMmaBM / 2), kMma256NGrid, jobs), kThreads,
                                               kMmaSmem256, stream>>>(x_packed, dispatch, source, record, job_records,
                                                                      flags, base, h_rows, skip_gate_up);
                    gate_up_q6_mma128_kernel<true><<<dim3(kIntermediate / (kMmaBM / 2), 1, jobs), kThreads,
                                                     kMmaSmem128, stream>>>(x_packed, dispatch, source, record,
                                                                            job_records, flags, base, h_rows,
                                                                            skip_gate_up);
                } else {
                    configure_cuda_device_once([] {
                        cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_mma128_kernel<false>),
                                                             cudaFuncAttributeMaxDynamicSharedMemorySize, kMmaSmem128);
                        if (e == cudaSuccess) {
                            e = cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_mma128_kernel<false>),
                                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                                     cudaSharedmemCarveoutMaxShared);
                        }
                        return e;
                    });
                    gate_up_q6_mma128_kernel<false><<<dim3(kIntermediate / (kMmaBM / 2), kMmaNGrid, jobs), kThreads,
                                                      kMmaSmem128, stream>>>(x_packed, dispatch, source, record,
                                                                             job_records, flags, base, h_rows,
                                                                             skip_gate_up);
                }
            } else if (q6_precast_x) {
                const std::size_t vecs = static_cast<std::size_t>(columns) * (kHidden / 8);
                auto* x_f16            = reinterpret_cast<__half*>(outputs);
                cast_bf16_to_f16_kernel<<<static_cast<unsigned>((vecs + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                    x, x_f16, vecs);
                configure_cuda_device_once([] {
                    return cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_wide_kernel<true, true>),
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
                });
                gate_up_q6_wide_kernel<true, true>
                    <<<dim3(kIntermediate / (kQ8GateUpRows / 2), jobs), kThreads, kQ6GateUpSmemBytes, stream>>>(
                        x, x_f16, dispatch, source, record, top_k, job_records, flags, base, h_rows, skip_gate_up);
            } else if (q6_pair_fp16_h) {
                configure_cuda_device_once([] {
                    return cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_wide_kernel<false, true>),
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
                });
                gate_up_q6_wide_kernel<false, true>
                    <<<dim3(kIntermediate / (kQ8GateUpRows / 2), jobs), kThreads, kQ6GateUpSmemBytes, stream>>>(
                        x, nullptr, dispatch, source, record, top_k, job_records, flags, base, h_rows, skip_gate_up);
            } else {
                configure_cuda_device_once([] {
                    return cudaFuncSetAttribute(reinterpret_cast<const void*>(gate_up_q6_wide_kernel<false, false>),
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
                });
                gate_up_q6_wide_kernel<false, false>
                    <<<dim3(kIntermediate / (kQ8GateUpRows / 2), jobs), kThreads, kQ6GateUpSmemBytes, stream>>>(
                        x, nullptr, dispatch, source, record, top_k, job_records, flags, base, h_rows, skip_gate_up);
            }
            break;
        default: launch_gate_up<QType::GGML_Q5_K>(x, dispatch, source, record, top_k, job_records, flags, base, jobs, h_rows, stream, skip_gate_up); break;
        }
    }
    check("gate/up");
    if (narrow_down) {
        constexpr int kRowBlocks = kHidden / (marlin::kWarps * marlin::kRows * marlin::kDownGroups);
        const bool wide          = columns * top_k > 16 * kExperts; // more than 16 columns an expert on average
        const auto launch        = [&](auto kernel, int cols) {
            for (int b = base; b < base + jobs; b += marlin::kMaxJobs) {
                const int n = std::min(marlin::kMaxJobs, base + jobs - b);
                kernel<<<kRowBlocks * max_tiles(n, cols, narrow_dn), marlin::kThreads, 0, stream>>>(
                    dispatch, source, record, job_records, flags, b, n, narrow_dn, h_rows, outputs);
            }
        };
        if (down == QType::GGML_Q8_0) {
            wide ? launch(marlin::down_kernel<QType::GGML_Q8_0, 32>, 32) : launch(marlin::down_kernel<QType::GGML_Q8_0, 16>, 16);
        } else if (down == QType::GGML_Q5_K) {
            wide ? launch(marlin::down_kernel<QType::GGML_Q5_K, 32>, 32) : launch(marlin::down_kernel<QType::GGML_Q5_K, 16>, 16);
        } else {
            wide ? launch(marlin::down_kernel<QType::GGML_Q6_K, 32>, 32) : launch(marlin::down_kernel<QType::GGML_Q6_K, 16>, 16);
        }
        check("narrow down");
    }
    const int skip_down = narrow_down ? narrow_dn : 0;
    if (skip_down < columns) {
        switch (down) {
        case QType::GGML_Q8_0:
            if (q8_wide_enabled()) {
                if (record.down_row_bytes != static_cast<std::uint32_t>(kSuperBytes<QType::GGML_Q8_0> * (kIntermediate / 256)) ||
                    record.down_offset % 16 != 0) {
                    throw std::invalid_argument("expert hmma: the record's down rows are not Q8_0's");
                }
                configure_cuda_device_once([] {
                    return cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q8_wide_kernel),
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
                });
                down_q8_wide_kernel<<<dim3(kHidden / kDownRows, jobs), kThreads, kQ8DownSmemBytes, stream>>>(
                    dispatch, source, record, job_records, flags, base, h_rows, outputs, skip_down);
            } else {
                launch_down<QType::GGML_Q8_0>(dispatch, source, record, job_records, flags, base, jobs, h_rows, outputs, stream, skip_down);
            }
            break;
        case QType::GGML_Q5_K: launch_down<QType::GGML_Q5_K>(dispatch, source, record, job_records, flags, base, jobs, h_rows, outputs, stream, skip_down); break;
        default:
            if (q6_wide) {
                if (record.down_row_bytes != static_cast<std::uint32_t>(kSuperBytes<QType::GGML_Q6_K> * (kIntermediate / 256)) ||
                    record.down_offset % 16 != 0) {
                    throw std::invalid_argument("expert hmma: the record's down rows are not Q6_K's");
                }
                if (q6_pair_fp16_h && q6_rs_enabled()) {
                    configure_cuda_device_once([] {
                        cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(q6_rs_kernel<false>),
                                                             cudaFuncAttributeMaxDynamicSharedMemorySize, kRsSmem);
                        if (e == cudaSuccess) {
                            e = cudaFuncSetAttribute(reinterpret_cast<const void*>(q6_rs_kernel<false>),
                                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                                     cudaSharedmemCarveoutMaxShared);
                        }
                        return e;
                    });
                    q6_rs_kernel<false><<<dim3(kHidden / kRsRows, rs_grid, jobs), kRsThreads, kRsSmem, stream>>>(
                        nullptr, dispatch, source, record, job_records, flags, base, top_k, h_rows, outputs, skip_down);
                } else if (q6_pair_fp16_h && q6_mma128_enabled()) {
                    if (q6_mma256_enabled() && columns * top_k > 128 * kExperts) {
                        configure_cuda_device_once([] {
                            cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_mma256_kernel),
                                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                                 kMmaSmem256);
                            if (e == cudaSuccess) {
                                e = cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_mma256_kernel),
                                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                                         cudaSharedmemCarveoutMaxShared);
                            }
                            if (e == cudaSuccess) {
                                e = cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_mma128_kernel<true>),
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize, kMmaSmem128);
                            }
                            if (e == cudaSuccess) {
                                e = cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_mma128_kernel<true>),
                                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                                         cudaSharedmemCarveoutMaxShared);
                            }
                            return e;
                        });
                        down_q6_mma256_kernel<<<dim3(kHidden / kMmaBM, kMma256NGrid, jobs), kThreads, kMmaSmem256,
                                                stream>>>(dispatch, source, record, job_records, flags, base, h_rows,
                                                          outputs, skip_down);
                        down_q6_mma128_kernel<true><<<dim3(kHidden / kMmaBM, 1, jobs), kThreads, kMmaSmem128, stream>>>(
                            dispatch, source, record, job_records, flags, base, h_rows, outputs, skip_down);
                    } else {
                        configure_cuda_device_once([] {
                            cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_mma128_kernel<false>),
                                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                                 kMmaSmem128);
                            if (e == cudaSuccess) {
                                e = cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_mma128_kernel<false>),
                                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                                         cudaSharedmemCarveoutMaxShared);
                            }
                            return e;
                        });
                        down_q6_mma128_kernel<false><<<dim3(kHidden / kMmaBM, kMmaNGrid, jobs), kThreads, kMmaSmem128,
                                                       stream>>>(dispatch, source, record, job_records, flags, base,
                                                                 h_rows, outputs, skip_down);
                    }
                } else if (q6_pair_fp16_h) {
                    configure_cuda_device_once([] {
                        return cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_wide_kernel<true>),
                                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    cudaSharedmemCarveoutMaxShared);
                    });
                    down_q6_wide_kernel<true><<<dim3(kHidden / kDownRows, jobs), kThreads, kQ6DownSmemBytes, stream>>>(
                        dispatch, source, record, job_records, flags, base, h_rows, outputs, skip_down);
                } else {
                    configure_cuda_device_once([] {
                        return cudaFuncSetAttribute(reinterpret_cast<const void*>(down_q6_wide_kernel<false>),
                                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    cudaSharedmemCarveoutMaxShared);
                    });
                    down_q6_wide_kernel<false><<<dim3(kHidden / kDownRows, jobs), kThreads, kQ6DownSmemBytes, stream>>>(
                        dispatch, source, record, job_records, flags, base, h_rows, outputs, skip_down);
                }
            } else {
                launch_down<QType::GGML_Q6_K>(dispatch, source, record, job_records, flags, base, jobs, h_rows, outputs, stream, skip_down);
            }
            break;
        }
    }
    check("down");
#else
    (void)gate_up; (void)down; (void)x; (void)dispatch; (void)source; (void)record; (void)top_k; (void)job_records;
    (void)flags; (void)base; (void)jobs; (void)columns; (void)h_rows; (void)outputs; (void)stream;
    throw std::logic_error("expert hmma: built for sm_70 only");
#endif
}

} // namespace ninfer::ops::offloaded_moe::hmma
