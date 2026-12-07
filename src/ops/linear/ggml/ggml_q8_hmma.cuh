#pragma once

// sm_70 tensor-core route of the Q8_0 linears at verify widths (ggml_q8_hmma.cu): mma.sync.m8n8k4
// (FP16 operands, FP32 accumulation) in place of the dp4a GEMV, for T up to 16 columns, with the
// GEMV's bits. Volta has no int8 MMA; the dp4a GEMV (ggml_mmvq.cuh) pays per column, so its cost
// grows with T, and above 8 columns the linears fell to the MMQ GEMM. Here a tile's eight (or
// sixteen) columns cost one MMA per k-step, so the cost is nearly flat in T.
//
// Exactness. A Q8_0 code and a Q8_1 code are integers in [-127, 127], exact in binary16, and the
// MMA sums their products exactly in FP32: within a 32-value block |sum| <= 32 * 127 * 127, below
// 2^24. So a block's MMA sum is the integer mmvq's dp4a gives (lo + hi), and every other operation
// is mmvq_body's, in mmvq_body's order:
//   - x is cast to Q8_1 by mmvq_body's cast (quantize_q8_1_part, four lanes per group);
//   - row r's blocks form kLanes chains (mmvq_body's lane c of the row takes blocks c, c + kLanes,
//     ...), each folded as acc = fmaf(float(sum), d_w * d_x, acc) from 0, in block order;
//   - the chains are summed by mmvq_body's xor butterfly, offset kLanes / 2 down to 1;
//   - the epilogue is mmvq_body's (out = bf16(acc), or bf16(acc + float(out)) for LinearAdd).
// Every column is therefore the one-column GEMV's, whatever T: tests/ops/linear/test_ggml.cpp
// compares every width from 1 to 16 with the columns run alone.
//
// Schedule. 16 warps per CTA, one CTA per SM, persistent over 16-row tiles (16 rows, not 32, so a
// matrix of 8192 rows is 512 tiles and the last of ~6.4 rounds over 80 SMs wastes less). Each CTA
// first casts x into shared memory (int8 codes at a 16-byte-skewed stride, FP32 scales). A row is
// walked in chunks of CB consecutive blocks (CB * 34 contiguous bytes): the CTA loads a chunk
// coalesced, one chunk ahead in registers, into shared memory at an odd word stride, so the 16
// rows' reads of one block meet no bank conflict. In the MMA, x is A (M = 8 columns; two tiles for
// T > 8) and the weight is B (N = 8 rows per quadpair). In warp w, quadpairs 0-1 (rows 0-7, 8-15)
// take block w of each 32-block group of the chunk and quadpairs 2-3 the same rows' block w + 16:
//   K = 2048 (16 chains): both blocks are chain w, consecutive in its order; the second's sums and
//     scales move to the first's lanes (shfl 8), which fold them after their own;
//   K = 4096 (32 chains): they are chains w and w + 16, the butterfly's first pair, added in
//     registers at the tile's end.
// The remaining 16 chains meet in shared memory ([chain][column][row], stride 17: conflict-free
// written and read), and the butterfly's last four levels run per output there.

#include "ops/linear/ggml/ggml_blocks.cuh"
#include "ops/linear/ggml/ggml_mmvq.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::ggml {

inline constexpr int kQ8HmmaThreads  = 512;
inline constexpr int kQ8HmmaWarps    = kQ8HmmaThreads / 32;
inline constexpr int kQ8HmmaTileRows = 16;
inline constexpr int kQ8HmmaMaxCols  = 16;
inline constexpr int kQ8HmmaRedStride = kQ8HmmaTileRows + 1; // 17: conflict-free both ways

__device__ __forceinline__ void q8_hmma_m8n8k4(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}

// Four int8 in one word -> two half2 ({b0, b1}, {b2, b3}), exactly: (b ^ 0x80) under the exponent
// byte 0x64 is the binary16 1024 + (b + 128), and subtracting 1152 leaves b.
__device__ __forceinline__ void q8_hmma_i8x4_to_h2x2(unsigned v, unsigned& lo, unsigned& hi) {
    const unsigned u   = v ^ 0x80808080U;
    unsigned l         = __byte_perm(u, 0x64646464U, 0x4140);
    unsigned h         = __byte_perm(u, 0x64646464U, 0x4342);
    const __half2 bias = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)); // 1152
    const __half2 lh   = __hsub2(*reinterpret_cast<const __half2*>(&l), bias);
    const __half2 hh   = __hsub2(*reinterpret_cast<const __half2*>(&h), bias);
    lo                 = *reinterpret_cast<const unsigned*>(&lh);
    hi                 = *reinterpret_cast<const unsigned*>(&hh);
}

// A chunk of CB blocks per row (32 or 64) and its shared-memory stride (+4 bytes: an odd word count).
template <int CB>
struct Q8HmmaChunk {
    static constexpr int kRowBytes  = CB * 34;
    static constexpr int kStride    = kRowBytes + 4;
    static constexpr int kUnits     = kQ8HmmaTileRows * kRowBytes / 16;
    static constexpr int kPerThread = (kUnits + kQ8HmmaThreads - 1) / kQ8HmmaThreads;
    static_assert(kRowBytes % 16 == 0 && (kStride / 4) % 2 == 1);
};

template <int K>
struct Q8HmmaGeometry {
    static constexpr int kSubs     = K / kSubValues;
    static constexpr int kLanes    = mmvq_lanes_per_row(kSubs); // mmvq_body's lanes per row: the chains
    static constexpr int kRowBytes = K / 32 * 34;
    static constexpr int kXStride  = K + 16; // bytes per cast column in shared memory (bank skew)
    static_assert(kLanes == 16 || kLanes == 32, "the route covers K with 16 or 32 lanes per row");
};

// TP: columns rounded up to 8 or 16. CB: 64-block chunks, or 32 when 64 would not fit (K = 4096, TP = 16).
template <int K, int TP>
inline constexpr int kQ8HmmaChunkBlocks = (K == 4096 && TP == 16) ? 32 : 64;

template <int K, int TP>
constexpr std::size_t q8_hmma_shared_bytes() {
    using G                      = Q8HmmaGeometry<K>;
    constexpr std::size_t chunk  = static_cast<std::size_t>(kQ8HmmaTileRows) * Q8HmmaChunk<kQ8HmmaChunkBlocks<K, TP>>::kStride;
    constexpr std::size_t red    = static_cast<std::size_t>(16) * TP * kQ8HmmaRedStride * 4;
    return static_cast<std::size_t>(TP) * G::kXStride + static_cast<std::size_t>(TP) * G::kSubs * 4 +
           (chunk > red ? chunk : red);
}

// One or two matrices of one input: tiles [0, tiles1) are w1's rows (n1), the rest w2's (n2; 0 for a
// single matrix). x is BF16 [K, t] (column c at x + c K); out1/out2 BF16 [n, t]. 1 <= t <= TP.
template <int K, int TP, bool Residual>
__global__ void __launch_bounds__(kQ8HmmaThreads, 1)
    ggml_q8_hmma_kernel(const std::uint8_t* __restrict__ w1, const std::uint8_t* __restrict__ w2,
                        const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out1,
                        __nv_bfloat16* __restrict__ out2, int n1, int n2, int t_real) {
    using G                   = Q8HmmaGeometry<K>;
    constexpr int kCB         = kQ8HmmaChunkBlocks<K, TP>;
    using C                   = Q8HmmaChunk<kCB>;
    constexpr int kTG         = TP / 8;
    constexpr int kChunks     = G::kSubs / kCB;
    constexpr int kUnitsRow   = C::kRowBytes / 16;
    static_assert(G::kSubs % kCB == 0);

    extern __shared__ __align__(16) unsigned char smem[];
    auto* xq  = reinterpret_cast<std::int8_t*>(smem);
    auto* xd  = reinterpret_cast<float*>(smem + TP * G::kXStride);
    auto* wch = smem + TP * G::kXStride + TP * G::kSubs * 4;
    auto* red = reinterpret_cast<float*>(wch); // aliases the chunk buffer, between the barriers that guard it

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;

    // The Q8_1 cast, mmvq_body's: four lanes per 32-value group, the codes of group gi of column t as
    // two 16-byte halves at t * stride + 16 gi and + K / 2. Columns from t_real to TP are zero.
    {
        constexpr int kCastLanes = 4;
        const int part           = lane % kCastLanes;
        for (int base = warp * (32 / kCastLanes); base < TP * G::kSubs; base += kQ8HmmaThreads / kCastLanes) {
            const int g     = base + lane / kCastLanes;
            const bool real = g < t_real * G::kSubs;
            const int t     = g / G::kSubs;
            const int gi    = g - t * G::kSubs;
            float value[32 / kCastLanes];
            const uint4 raw = real ? *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * K +
                                                                     kSubValues * gi + 8 * part)
                                   : make_uint4(0, 0, 0, 0);
            const std::uint32_t bits[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                value[2 * i]     = __uint_as_float(bits[i] << 16);
                value[2 * i + 1] = __uint_as_float(bits[i] & 0xFFFF0000U);
            }
            int words[8 / kCastLanes];
            const float d = quantize_q8_1_part<kCastLanes>(value, words);
            if (g < TP * G::kSubs) {
                *reinterpret_cast<int2*>(xq + t * G::kXStride + (part < 2 ? 0 : K / 2) + 16 * gi + 8 * (part & 1)) =
                    real ? make_int2(words[0], words[1]) : make_int2(0, 0);
                if (part == 0) { xd[g] = real ? d : 0.0F; }
            }
        }
    }

    const int quad  = (lane >> 2) & 3;
    const int qrow  = quad & 1;  // rows 0-7 or 8-15 of the tile
    const int qhalf = quad >> 1; // block w or w + 16 of each 32-block group
    const int pos   = (lane & 3) + ((lane >> 4) & 1) * 4;
    // Accumulator i of a lane: column (i & 2) | t0, quadpair row (i & 1) | r0 | (i & 4).
    const int r0     = ((lane >> 1) & 1) << 1;
    const int t0     = (((lane >> 4) & 1) << 2) | (lane & 1);
    const auto owner = [&](int r) { return (r & 3) | ((r & 4) << 2) | (quad << 2); }; // lane that loads row r
    const int src0 = owner(r0), src1 = owner(r0 + 1), src4 = owner(r0 + 4), src5 = owner(r0 + 5);
    const int my_r = qrow * 8 + pos;    // tile row whose B fragments this lane supplies
    const int cb0  = warp + 16 * qhalf; // this quadpair's block of each 32-block group

    const int tiles1 = n1 / kQ8HmmaTileRows;
    const int tiles  = tiles1 + n2 / kQ8HmmaTileRows;
    int tile         = static_cast<int>(blockIdx.x);

    uint4 pre[C::kPerThread];
#define NINFER_Q8_HMMA_LOAD_CHUNK(TL, U)                                                                     \
    _Pragma("unroll") for (int k = 0; k < C::kPerThread; ++k) {                                              \
        const int idx = static_cast<int>(threadIdx.x) + k * kQ8HmmaThreads;                                  \
        if (idx < C::kUnits && (TL) < tiles) {                                                               \
            const int r          = idx / kUnitsRow;                                                          \
            const int c          = idx - r * kUnitsRow;                                                      \
            const bool second    = (TL) >= tiles1;                                                           \
            const int row        = ((TL) - (second ? tiles1 : 0)) * kQ8HmmaTileRows + r;                     \
            const std::uint8_t* m = second ? w2 : w1;                                                        \
            pre[k] = __ldg(reinterpret_cast<const uint4*>(m + static_cast<std::size_t>(row) * G::kRowBytes + \
                                                          (U) * C::kRowBytes) + c);                          \
        }                                                                                                    \
    }

    NINFER_Q8_HMMA_LOAD_CHUNK(tile, 0)

    for (; tile < tiles; tile += static_cast<int>(gridDim.x)) {
        float acc[kTG][8];
#pragma unroll
        for (int a = 0; a < kTG; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[a][i] = 0.0F;

#pragma unroll 1
        for (int u = 0; u < kChunks; ++u) {
            __syncthreads(); // the cast is written; the previous chunk's (or tile's reduction's) readers are done
#pragma unroll
            for (int k = 0; k < C::kPerThread; ++k) {
                const int idx = static_cast<int>(threadIdx.x) + k * kQ8HmmaThreads;
                if (idx < C::kUnits) {
                    const int r = idx / kUnitsRow, c = idx - r * kUnitsRow;
                    auto* dst   = reinterpret_cast<std::uint32_t*>(wch + r * C::kStride + c * 16);
                    dst[0]      = pre[k].x;
                    dst[1]      = pre[k].y;
                    dst[2]      = pre[k].z;
                    dst[3]      = pre[k].w;
                }
            }
            __syncthreads();
            if (u + 1 < kChunks) {
                NINFER_Q8_HMMA_LOAD_CHUNK(tile, u + 1)
            } else {
                NINFER_Q8_HMMA_LOAD_CHUNK(tile + static_cast<int>(gridDim.x), 0)
            }

#pragma unroll
            for (int sub = 0; sub < kCB / 32; ++sub) {
                const int cb = cb0 + 32 * sub;  // block of the chunk
                const int s  = u * kCB + cb;    // block of the row
                // Block cb of tile row my_r: the FP16 scale at byte o, the 32 codes at o + 2 (o is even).
                const int o          = my_r * C::kStride + cb * 34;
                const float wsc      = __half2float(reinterpret_cast<const __half*>(wch)[o >> 1]);
                const auto* ws       = reinterpret_cast<const std::uint32_t*>(wch) + ((o + 2) >> 2);
                const unsigned shift = static_cast<unsigned>((o + 2) & 2) * 8U;
                std::uint32_t words[9];
#pragma unroll
                for (int i = 0; i < 9; ++i) words[i] = ws[i];

                float d[kTG][8];
#pragma unroll
                for (int a = 0; a < kTG; ++a)
#pragma unroll
                    for (int i = 0; i < 8; ++i) d[a][i] = 0.0F;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int4 av[kTG];
#pragma unroll
                    for (int a = 0; a < kTG; ++a) {
                        av[a] = *reinterpret_cast<const int4*>(xq + (a * 8 + pos) * G::kXStride + half * (K / 2) + 16 * s);
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const unsigned v = __funnelshift_r(words[half * 4 + q], words[half * 4 + q + 1], shift);
                        unsigned b0, b1;
                        q8_hmma_i8x4_to_h2x2(v, b0, b1);
#pragma unroll
                        for (int a = 0; a < kTG; ++a) {
                            const int word = q == 0 ? av[a].x : q == 1 ? av[a].y : q == 2 ? av[a].z : av[a].w;
                            unsigned a0, a1;
                            q8_hmma_i8x4_to_h2x2(static_cast<unsigned>(word), a0, a1);
                            q8_hmma_m8n8k4(d[a], a0, a1, b0, b1);
                        }
                    }
                }
                const float w0 = __shfl_sync(0xFFFFFFFFU, wsc, src0), w1s = __shfl_sync(0xFFFFFFFFU, wsc, src1);
                const float w4 = __shfl_sync(0xFFFFFFFFU, wsc, src4), w5 = __shfl_sync(0xFFFFFFFFU, wsc, src5);
                float f[kTG][8]; // d_w * d_x, as mmvq_body forms it (scale[0] * xd)
#pragma unroll
                for (int a = 0; a < kTG; ++a) {
                    const float xa = xd[(a * 8 + t0) * G::kSubs + s];
                    const float xb = xd[(a * 8 + t0 + 2) * G::kSubs + s];
                    f[a][0] = w0 * xa;
                    f[a][1] = w1s * xa;
                    f[a][2] = w0 * xb;
                    f[a][3] = w1s * xb;
                    f[a][4] = w4 * xa;
                    f[a][5] = w5 * xa;
                    f[a][6] = w4 * xb;
                    f[a][7] = w5 * xb;
                }
                if constexpr (G::kLanes == 16) {
                    // Chain w: this block, then the next (quadpairs 2-3, 8 lanes up).
#pragma unroll
                    for (int a = 0; a < kTG; ++a)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float d2 = __shfl_down_sync(0xFFFFFFFFU, d[a][i], 8);
                            const float f2 = __shfl_down_sync(0xFFFFFFFFU, f[a][i], 8);
                            acc[a][i]      = fmaf(d2, f2, fmaf(d[a][i], f[a][i], acc[a][i]));
                        }
                } else {
#pragma unroll
                    for (int a = 0; a < kTG; ++a)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[a][i] = fmaf(d[a][i], f[a][i], acc[a][i]);
                }
            }
        }
        if constexpr (G::kLanes == 32) {
            // Chains w (quadpairs 0-1) and w + 16 (2-3): the butterfly's first level.
#pragma unroll
            for (int a = 0; a < kTG; ++a)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[a][i] = acc[a][i] + __shfl_down_sync(0xFFFFFFFFU, acc[a][i], 8);
        }
        __syncthreads(); // red aliases the chunk buffer: every warp is done reading it
        if (qhalf == 0) {
#pragma unroll
            for (int a = 0; a < kTG; ++a)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = qrow * 8 + ((i & 1) | r0 | (i & 4));
                    const int col = a * 8 + ((i & 2) | t0);
                    red[(warp * TP + col) * kQ8HmmaRedStride + row] = acc[a][i];
                }
        }
        __syncthreads();
        const bool second       = tile >= tiles1;
        const int n             = second ? n2 : n1;
        __nv_bfloat16* out      = second ? out2 : out1;
        const int row0          = (tile - (second ? tiles1 : 0)) * kQ8HmmaTileRows;
        for (int idx = static_cast<int>(threadIdx.x); idx < kQ8HmmaTileRows * TP; idx += kQ8HmmaThreads) {
            const int col = idx / kQ8HmmaTileRows;
            const int row = idx - col * kQ8HmmaTileRows;
            if (col >= t_real) { continue; }
            float v[16];
#pragma unroll
            for (int c = 0; c < 16; ++c) v[c] = red[(c * TP + col) * kQ8HmmaRedStride + row];
            // The butterfly's remaining levels, offsets 8, 4, 2, 1.
#pragma unroll
            for (int h = 8; h >= 1; h >>= 1)
#pragma unroll
                for (int c = 0; c < h; ++c) v[c] = v[c] + v[c + h];
            const std::size_t o = static_cast<std::size_t>(col) * n + row0 + row;
            float y             = v[0];
            if constexpr (Residual) y += __bfloat162float(out[o]);
            out[o] = __float2bfloat16_rn(y);
        }
    }
#undef NINFER_Q8_HMMA_LOAD_CHUNK
}

template <int K, int TP, bool Residual>
void launch_q8_hmma_instance(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x,
                             __nv_bfloat16* out1, __nv_bfloat16* out2, int n1, int n2, int t, cudaStream_t stream) {
    constexpr std::size_t kShared = q8_hmma_shared_bytes<K, TP>();
    const int resident            = cuda_device_value_once([] {
        auto kernel = ggml_q8_hmma_kernel<K, TP, Residual>;
        mmvq_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kShared)),
                   "q8 hmma shared memory opt-in");
        int device = 0;
        int sms    = 0;
        int per_sm = 0;
        mmvq_check(cudaGetDevice(&device), "device");
        mmvq_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SMs");
        mmvq_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kQ8HmmaThreads, kShared),
                   "q8 hmma occupancy");
        return sms * (per_sm > 0 ? per_sm : 1);
    });
    const int tiles = (n1 + n2) / kQ8HmmaTileRows;
    const int grid  = tiles < resident ? tiles : resident;
    ggml_q8_hmma_kernel<K, TP, Residual><<<grid, kQ8HmmaThreads, kShared, stream>>>(w1, w2, x, out1, out2, n1, n2, t);
    mmvq_check(cudaGetLastError(), "q8 hmma launch");
}

} // namespace ninfer::ops::ggml
