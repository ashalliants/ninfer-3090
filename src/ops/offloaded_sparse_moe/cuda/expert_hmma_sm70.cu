// Written for NInfer-3090. See expert_hmma_sm70.h.
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"

#include "core/device.h"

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

bool enabled() {
#if defined(NINFER_SM70)
    static const bool on = [] {
        const char* value = std::getenv("NINFER_SM70_MOE_EXPERT_HMMA");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return on;
#else
    return false;
#endif
}

bool serves(QType gate_up, QType down) noexcept {
    const bool g = gate_up == QType::GGML_Q8_0 || gate_up == QType::GGML_Q4_K || gate_up == QType::GGML_Q5_K;
    const bool d = down == QType::GGML_Q8_0 || down == QType::GGML_Q5_K || down == QType::GGML_Q6_K;
    return g && d;
}

#if defined(NINFER_SM70)
namespace {

using bf16 = __nv_bfloat16;

constexpr int kHidden       = 2048;
constexpr int kIntermediate = 512;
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
    return frame >= 0 ? source.frame_base + static_cast<std::uint64_t>(frame) * stride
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
                        const std::int32_t* __restrict__ flags, int base, float* __restrict__ h_rows) {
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
                     const float* __restrict__ h_rows, bf16* __restrict__ outputs) {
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

template <QType F>
void launch_gate_up(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, const RecordLayout& g,
                    int top_k, const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                    float* h_rows, cudaStream_t stream) {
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
        x, dispatch, source, g, top_k, job_records, flags, base, h_rows);
}

template <QType D>
void launch_down(const MoeDispatch& dispatch, const MoeExpertSource& source, const RecordLayout& g,
                 const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                 const float* h_rows, bf16* outputs, cudaStream_t stream) {
    if (g.down_row_bytes != static_cast<std::uint32_t>(kSuperBytes<D> * (kIntermediate / 256)) || g.down_offset % 16 != 0) {
        throw std::invalid_argument("expert hmma: the record's down rows are not the format's");
    }
    constexpr int bytes = Smem<kDownRows, kDownRows * kSuperBytes<D> * (kIntermediate / 256)>::kBytes;
    configure_cuda_device_once([] {
        return cudaFuncSetAttribute(reinterpret_cast<const void*>(down_hmma_kernel<D>),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    });
    down_hmma_kernel<D><<<dim3(kHidden / kDownRows, jobs), kThreads, bytes, stream>>>(dispatch, source, g, job_records,
                                                                                    flags, base, h_rows, outputs);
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
                       float* h_rows, __nv_bfloat16* outputs, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!serves(gate_up, down)) { throw std::invalid_argument("expert hmma: no kernel for this record's formats"); }
    switch (gate_up) {
    case QType::GGML_Q8_0: launch_gate_up<QType::GGML_Q8_0>(x, dispatch, source, record, top_k, job_records, flags, base, jobs, h_rows, stream); break;
    case QType::GGML_Q4_K: launch_gate_up<QType::GGML_Q4_K>(x, dispatch, source, record, top_k, job_records, flags, base, jobs, h_rows, stream); break;
    default: launch_gate_up<QType::GGML_Q5_K>(x, dispatch, source, record, top_k, job_records, flags, base, jobs, h_rows, stream); break;
    }
    check("gate/up");
    switch (down) {
    case QType::GGML_Q8_0: launch_down<QType::GGML_Q8_0>(dispatch, source, record, job_records, flags, base, jobs, h_rows, outputs, stream); break;
    case QType::GGML_Q5_K: launch_down<QType::GGML_Q5_K>(dispatch, source, record, job_records, flags, base, jobs, h_rows, outputs, stream); break;
    default: launch_down<QType::GGML_Q6_K>(dispatch, source, record, job_records, flags, base, jobs, h_rows, outputs, stream); break;
    }
    check("down");
#else
    (void)gate_up; (void)down; (void)x; (void)dispatch; (void)source; (void)record; (void)top_k; (void)job_records;
    (void)flags; (void)base; (void)jobs; (void)h_rows; (void)outputs; (void)stream;
    throw std::logic_error("expert hmma: built for sm_70 only");
#endif
}

} // namespace ninfer::ops::offloaded_moe::hmma
