// sm_70 opt-in (NINFER_SM70_TENSOR_CORES=1): hyper_connection_mix's composed profile at prefill widths on the FP16
// tensor cores. It replaces the norm, two Linear calls (each converting its BF16 weight and its activations to FP16
// and finishing an FP32 result in separate kernels), the gates and the collapse with four launches, each operand
// converted to FP16 once:
//
//   stats   (also W_up's rows as FP16 under their powers of two, a warp a row)
//           blocks t < T: column t's per-stream inv = (mean R^2 + eps)^-1/2, then Rn = bf16(R inv w) as norm_kernel
//           rounds it, written as FP16 under the column's power of two (absmax 2^e in [2^14, 2^15), the route's
//           rule). Blocks T + r: W_down row r as FP16 under its power of two.
//   down    FP16 GEMM of those, split over K into parts (FP32 partials, fixed order).
//   gates   one block a column: z = bf16(the partials' sum, scaled back); m = bf16(SiLU(z / S)) written as FP16
//           under the column's power of two; inject = 2 sigmoid(z / S).
//   up      16 features of every stream a block: the FP16 W_up rows times m (K = rank <= 256); u = bf16(that,
//           scaled back); x = bf16((1/S) sum_s sigmoid(u) Rn), Rn read back exactly from the FP16 copy.
//
// Rn, z, m and u are the composed route's BF16 values up to accumulation order, so its criterion applies. Every
// power-of-two scaling is exact, and products of FP16 values are exact in the FP32 accumulators.
#include "ops/hyper_connection/hyper_connection_mix_fused.h"

#include "ops/linear/common/sm70_tensor_core.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if defined(NINFER_SM70)
#include <mma.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {

#if defined(NINFER_SM70)
namespace {
constexpr int kStreams       = 4;    // the up kernel's row tile: 16 features of each of 4 streams
constexpr int kMaxRank       = 256;  // the up kernel stages whole W_up rows and m columns
constexpr int kMaxDownRows   = 288;  // the gates kernel's threads, a row each
constexpr int kMaxWidth      = 24576; // the stats kernel's held vectors: 12 a thread (hidden <= 6144)
constexpr int kChunk         = 128;  // the down kernel's K step
constexpr int kMaxParts      = 8;    // the down kernel's K parts
constexpr int kDownRows      = 64;   // the down kernel's block tile: 64 rows by 64 columns
constexpr int kDownCols      = 64;
constexpr int kDownBlocks    = 160;  // parts are added up to two blocks a multiprocessor (80 on a V100)
// The down kernel's K parts for T columns: doubled while the grid has fewer than kDownBlocks blocks. Parts p > 1
// were added at a grid of (p / 2) row tiles x ceil(T / 64) < kDownBlocks blocks, so p T < 2 kDownBlocks 64 / row
// tiles.
int down_parts(int rows, int width, int T) {
    const int tiles = ((rows + kDownRows - 1) / kDownRows) * ((T + kDownCols - 1) / kDownCols);
    int parts = 1;
    while (parts < kMaxParts && tiles * parts < kDownBlocks && (width / kChunk) % (2 * parts) == 0) { parts *= 2; }
    return parts;
}
// Columns of FP32 partials (parts x T) for every T up to `columns` (monotonic in it).
std::size_t partial_columns(std::size_t rows, std::size_t columns) {
    const std::size_t row_tiles = (rows + kDownRows - 1) / kDownRows;
    const std::size_t bound     = 2 * static_cast<std::size_t>(kDownBlocks) * kDownCols / row_tiles;
    return std::max(columns, std::min(columns * kMaxParts, bound));
}
std::size_t align256(std::size_t n) { return (n + 255) / 256 * 256; }

struct Carve {
    float *token_inverse, *row_inverse, *partials, *mix_inverse, *up_inverse;
    __half *rn, *down, *mix, *up;
};
Carve carve(void* workspace, std::size_t rows, std::size_t width, std::size_t rank, std::size_t T) {
    auto* p = static_cast<unsigned char*>(workspace);
    Carve c{};
    const auto take = [&](std::size_t bytes) {
        unsigned char* q = p;
        p += align256(bytes);
        return q;
    };
    c.token_inverse = reinterpret_cast<float*>(take(T * 4));
    c.row_inverse   = reinterpret_cast<float*>(take(rows * 4));
    c.partials      = reinterpret_cast<float*>(take(partial_columns(rows, T) * rows * 4));
    c.mix_inverse   = reinterpret_cast<float*>(take(T * 4));
    c.rn            = reinterpret_cast<__half*>(take(T * width * 2));
    c.down          = reinterpret_cast<__half*>(take(rows * width * 2));
    c.mix           = reinterpret_cast<__half*>(take(T * rank * 2));
    c.up_inverse    = reinterpret_cast<float*>(take(width * 4));
    c.up            = reinterpret_cast<__half*>(take(width * rank * 2));
    return c;
}
} // namespace


namespace {

using bf16 = __nv_bfloat16;
constexpr int kThreads   = 256;
constexpr int kUpThreads = 512;
constexpr int kTile      = 64;          // rows and columns of a GEMM block's output tile
constexpr int kCLd       = kTile + 4;   // floats: the result tiles
constexpr int kHeld      = kMaxWidth / 8 / kThreads;
constexpr int kHalf      = 128;          // the up kernel's K step

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_reduce(float value, float* scratch, bool max) {
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, value, o);
        value             = max ? fmaxf(value, other) : value + other;
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < static_cast<int>(blockDim.x) / 32; ++w) { total = max ? fmaxf(total, scratch[w]) : total + scratch[w]; }
    __syncthreads();
    return total;
}

// 2^e with absmax 2^e in [2^14, 2^15) (tokens_to_f16's and bf16_rows_to_f16's rule); 1 for 0 or non-finite.
__device__ __forceinline__ float scale_for(float absmax) {
    int e = 0;
    if (absmax > 0.0F && isfinite(absmax)) {
        int x = 0;
        (void)frexpf(absmax, &x);
        e = 15 - x;
    }
    return ldexpf(1.0F, e);
}

// Rn as norm_kernel rounds it.
__device__ __forceinline__ float rn(float r, float inv, float w) {
    return __bfloat162float(__float2bfloat16_rn(r * inv * w));
}

__device__ __forceinline__ uint4 eight_to_f16(const float* v, float scale) {
    uint4 out;
    __half2* h = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) { h[i] = __floats2half2_rn(v[2 * i] * scale, v[2 * i + 1] * scale); }
    return out;
}

__device__ __forceinline__ void eight_floats(uint4 v, float* f) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __bfloat1622float2(b[i]);
        f[2 * i]       = p.x;
        f[2 * i + 1]   = p.y;
    }
}

__global__ void __launch_bounds__(kThreads)
    stats_kernel(const bf16* __restrict__ residual, const float* __restrict__ weight, const bf16* __restrict__ down,
                 int hidden, int width, int columns, float eps, float* __restrict__ token_inverse,
                 float* __restrict__ row_inverse, __half* __restrict__ rn_out, __half* __restrict__ down_out,
                 const bf16* __restrict__ up, int rows, int rank, float* __restrict__ up_inverse,
                 __half* __restrict__ up_out) {
    __shared__ float scratch[kThreads / 32];
    __shared__ float sums_shared[kThreads / 32][kStreams];
    __shared__ float inv[kStreams];
    const int y = blockIdx.x, vectors = width / 8;
    if (y >= columns + rows) {
        // W_up: a warp a row (rank <= 256: one 16-byte vector a lane).
        const int r = (y - columns - rows) * (kThreads / 32) + static_cast<int>(threadIdx.x / 32), lane = threadIdx.x & 31;
        if (r >= width) { return; }
        const bool on = lane < rank / 8;
        const uint4 v = on ? __ldg(reinterpret_cast<const uint4*>(up + static_cast<std::size_t>(r) * rank) + lane)
                           : make_uint4(0, 0, 0, 0);
        float f[8], m = 0.0F;
        eight_floats(v, f);
#pragma unroll
        for (int q = 0; q < 8; ++q) { m = fmaxf(m, fabsf(f[q])); }
        for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o)); }
        const float scale = scale_for(m);
        if (on) { reinterpret_cast<uint4*>(up_out + static_cast<std::size_t>(r) * rank)[lane] = eight_to_f16(f, scale); }
        if (lane == 0) { up_inverse[r] = 1.0F / scale; }
        return;
    }
    const bool row = y >= columns;
    const bf16* src = row ? down + static_cast<std::size_t>(y - columns) * width : residual + static_cast<std::size_t>(y) * width;
    __half* dst     = row ? down_out + static_cast<std::size_t>(y - columns) * width : rn_out + static_cast<std::size_t>(y) * width;
    uint4 held[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int i = threadIdx.x + j * kThreads;
        held[j]     = i < vectors ? __ldg(reinterpret_cast<const uint4*>(src) + i) : make_uint4(0, 0, 0, 0);
    }
    if (!row) {
        float sums[kStreams] = {};
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            const int i = threadIdx.x + j * kThreads;
            if (i >= vectors) { continue; }
            float f[8];
            eight_floats(held[j], f);
            float sq = 0.0F;
#pragma unroll
            for (int q = 0; q < 8; ++q) { sq += f[q] * f[q]; }
            const int s = 8 * i / hidden;
#pragma unroll
            for (int k = 0; k < kStreams; ++k) { sums[k] += k == s ? sq : 0.0F; }
        }
        // One pass for the four sums: warp sums, then thread k adds the warps' in order.
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            for (int o = 16; o > 0; o >>= 1) { sums[k] += __shfl_xor_sync(0xFFFFFFFFU, sums[k], o); }
            if ((threadIdx.x & 31) == 0) { sums_shared[threadIdx.x / 32][k] = sums[k]; }
        }
        __syncthreads();
        if (threadIdx.x < kStreams) {
            float total = 0.0F;
            for (int w = 0; w < kThreads / 32; ++w) { total += sums_shared[w][threadIdx.x]; }
            inv[threadIdx.x] = rsqrtf(total / static_cast<float>(hidden) + eps);
        }
        __syncthreads();
    }
    // The values written, by element: the BF16 weight, or Rn.
    const auto values = [&](int j, float* f) {
        const int i = threadIdx.x + j * kThreads;
        eight_floats(held[j], f);
        if (row) { return; }
        const float in   = inv[8 * i / hidden];
        const float4 wa  = __ldg(reinterpret_cast<const float4*>(weight) + 2 * i);
        const float4 wb  = __ldg(reinterpret_cast<const float4*>(weight) + 2 * i + 1);
        const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int q = 0; q < 8; ++q) { f[q] = rn(f[q], in, w[q]); }
    };
    float m = 0.0F;
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        if (threadIdx.x + j * kThreads >= vectors) { continue; }
        float f[8];
        values(j, f);
#pragma unroll
        for (int q = 0; q < 8; ++q) { m = fmaxf(m, fabsf(f[q])); }
    }
    const float scale = scale_for(block_reduce(m, scratch, true));
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= vectors) { continue; }
        float f[8];
        values(j, f);
        reinterpret_cast<uint4*>(dst)[i] = eight_to_f16(f, scale);
    }
    if (threadIdx.x == 0) { (row ? row_inverse[y - columns] : token_inverse[y]) = 1.0F / scale; }
}

// Block (row tile, column tile, part p): 64 x 64 FP32 sums of part p of K. Warp w: rows 16 (w & 3), columns
// 32 (w >> 2) + {0, 16}. The next chunk's loads are in flight under the current one's MMAs.
__global__ void __launch_bounds__(kThreads, 2)
    down_kernel(const __half* __restrict__ a, const __half* __restrict__ b, int rows, int width, int columns, int parts,
                float* __restrict__ partials) {
    using namespace nvcuda;
    constexpr int kLd = kChunk + 8;
    __shared__ __align__(32) unsigned char raw[2 * kTile * kLd * sizeof(__half)];
    static_assert(kTile * kCLd * sizeof(float) <= sizeof(raw), "the result tile fits over the FP16 tiles");
    __half* as = reinterpret_cast<__half*>(raw);
    __half* bs = as + kTile * kLd;
    float* cs  = reinterpret_cast<float*>(raw);
    const int r0 = blockIdx.x * kTile, t0 = blockIdx.y * kTile, p = blockIdx.z;
    const int span = width / parts, kbegin = p * span;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int lr = tid >> 4, k8 = 8 * (tid & 15); // rows/columns lr + 16 i, i < 4; k 8 (tid & 15)
    uint4 av[4], bv[4];
    const auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + lr + 16 * i, t = t0 + lr + 16 * i;
            av[i] = r < rows ? __ldg(reinterpret_cast<const uint4*>(a + static_cast<std::size_t>(r) * width + k0 + k8))
                             : make_uint4(0, 0, 0, 0);
            bv[i] = t < columns ? __ldg(reinterpret_cast<const uint4*>(b + static_cast<std::size_t>(t) * width + k0 + k8))
                                : make_uint4(0, 0, 0, 0);
        }
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0F);
    wmma::fill_fragment(acc[1], 0.0F);
    load(kbegin);
    for (int k0 = kbegin; k0 < kbegin + span; k0 += kChunk) {
        __syncthreads(); // the previous chunk's reads
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<uint4*>(as + (lr + 16 * i) * kLd + k8) = av[i];
            *reinterpret_cast<uint4*>(bs + (lr + 16 * i) * kLd + k8) = bv[i];
        }
        __syncthreads();
        if (k0 + kChunk < kbegin + span) { load(k0 + kChunk); }
#pragma unroll
        for (int kk = 0; kk < kChunk; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, as + 16 * (warp & 3) * kLd + kk, kLd);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, bs + (32 * (warp >> 2) + 16 * j) * kLd + kk, kLd);
                wmma::mma_sync(acc[j], fa, fb, acc[j]);
            }
        }
    }
    __syncthreads(); // every warp's tile reads before the result overwrites them
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(cs + 16 * (warp & 3) * kCLd + 32 * (warp >> 2) + 16 * j, acc[j], kCLd, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < kTile * kTile; i += kThreads) {
        const int lt = i / kTile, lrow = i % kTile, r = r0 + lrow, t = t0 + lt;
        if (r < rows && t < columns) { partials[(static_cast<std::size_t>(p) * columns + t) * rows + r] = cs[lrow * kCLd + lt]; }
    }
}

// One block a column, a thread a row: z (the partials in part order, scaled back, rounded to BF16),
// gates_kernel's arithmetic, and m as FP16 under the column's power of two.
__global__ void __launch_bounds__(kMaxDownRows)
    gates_kernel(const float* __restrict__ partials, const float* __restrict__ row_inverse,
                 const float* __restrict__ token_inverse, int rows, int rank, int streams, int parts, int columns,
                 __half* __restrict__ mix, float* __restrict__ mix_inverse, float* __restrict__ inject) {
    __shared__ float scratch[kMaxDownRows / 32];
    const int t = blockIdx.x, r = threadIdx.x;
    float mv = 0.0F;
    if (r < rows) {
        float z = 0.0F;
        for (int p = 0; p < parts; ++p) { z += partials[(static_cast<std::size_t>(p) * columns + t) * rows + r]; }
        z             = z * row_inverse[r] * token_inverse[t];
        const float v = __bfloat162float(__float2bfloat16_rn(z)) * (1.0F / static_cast<float>(streams));
        if (r < rank) {
            mv = __bfloat162float(__float2bfloat16_rn(v * sigmoidf(v)));
        } else if (inject != nullptr) {
            inject[static_cast<std::size_t>(t) * streams + (r - rank)] = 2.0F * sigmoidf(v);
        }
    }
    const float scale = scale_for(block_reduce(fabsf(mv), scratch, true));
    if (r < rank) { mix[static_cast<std::size_t>(t) * rank + r] = __float2half_rn(mv * scale); }
    if (r == 0) { mix_inverse[t] = 1.0F / scale; }
}

// Block (feature tile of 16, column tile): W_up rows s H + d0 + j (local 16 s + j) times m, then the collapse.
// Shared memory: the W_up and m tiles of one K half (FP16, ld kHalf + 8), the FP32 result tile over them after the
// MMAs; two blocks a multiprocessor. W_up arrives as FP16 rows under their powers of two (the stats launch). 8 lanes
// a row (or column), each lane's four 16-byte vectors issued before any is used; vector c lies in half c / (kHalf / 8).
__global__ void __launch_bounds__(kUpThreads, 2)
    up_kernel(const __half* __restrict__ up, const float* __restrict__ up_inverse, const __half* __restrict__ mix, const float* __restrict__ mix_inverse,
              const __half* __restrict__ rn_f16, const float* __restrict__ token_inverse, int rank, int hidden,
              int width, int columns, bf16* __restrict__ out) {
    using namespace nvcuda;
    constexpr int ld = kHalf + 8;
    __shared__ __align__(32) unsigned char smem[2 * kTile * ld * sizeof(__half)];
    static_assert(kTile * kCLd * sizeof(float) <= sizeof(smem), "the result tile fits over the FP16 tiles");
    __half* ws = reinterpret_cast<__half*>(smem);
    __half* ms = ws + kTile * ld;
    float* cs  = reinterpret_cast<float*>(smem); // after the MMAs
    __shared__ float rinv[kTile], minv[kTile];
    const int d0 = blockIdx.x * 16, t0 = blockIdx.y * kTile;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = lane & 7;
    const int vectors = rank / 8;                  // <= 32: four a lane
    const int l = 4 * warp + (lane >> 3);          // the row (and column) this lane stages
    const int row = (l >> 4) * hidden + d0 + (l & 15), tl = t0 + l;
    uint4 wv[4], mv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = sub + 8 * j;
        wv[j] = c < vectors ? __ldg(reinterpret_cast<const uint4*>(up + static_cast<std::size_t>(row) * rank) + c)
                            : make_uint4(0, 0, 0, 0);
        mv[j] = (c < vectors && tl < columns) ? __ldg(reinterpret_cast<const uint4*>(mix + static_cast<std::size_t>(tl) * rank) + c)
                                              : make_uint4(0, 0, 0, 0);
    }
    // The collapse's Rn (outputs tid and tid + 512: j = i % 16, column i / 16), loaded under the staging.
    float rnv[2][kStreams];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int i = tid + kUpThreads * q, t = t0 + (i >> 4), d = d0 + (i & 15);
        const float tinv = t < columns ? token_inverse[t] : 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            rnv[q][s] = t < columns ? __half2float(rn_f16[static_cast<std::size_t>(t) * width + s * hidden + d]) * tinv : 0.0F;
        }
    }
    if (sub == 0) {
        rinv[l] = up_inverse[row];
        minv[l] = tl < columns ? mix_inverse[tl] : 0.0F;
    }
    // Warp w: rows 16 (w & 3) (stream w & 3), columns 16 (w >> 2).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0F);
    for (int h = 0; h * kHalf < rank; ++h) {
        if (h > 0) { __syncthreads(); } // the previous half's reads
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = sub + 8 * j, local = c - h * (kHalf / 8);
            if (c >= vectors || local < 0 || local >= kHalf / 8) { continue; }
            *reinterpret_cast<uint4*>(ws + l * ld + 8 * local) = wv[j];
            *reinterpret_cast<uint4*>(ms + l * ld + 8 * local) = mv[j];
        }
        __syncthreads();
        const int steps = min(kHalf, rank - h * kHalf);
        for (int kk = 0; kk < steps; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, ws + 16 * (warp & 3) * ld + kk, ld);
            wmma::load_matrix_sync(fb, ms + 16 * (warp >> 2) * ld + kk, ld);
            wmma::mma_sync(acc, fa, fb, acc);
        }
    }
    __syncthreads(); // every warp's tiles read before the result overwrites them
    wmma::store_matrix_sync(cs + 16 * (warp & 3) * kCLd + 16 * (warp >> 2), acc, kCLd, wmma::mem_row_major);
    __syncthreads();
    // collapse_kernel's arithmetic.
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int i = tid + kUpThreads * q, j = i & 15, lt = i >> 4, t = t0 + lt;
        if (t >= columns) { continue; }
        float sum = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int lr  = 16 * s + j;
            const float u = __bfloat162float(__float2bfloat16_rn(cs[lr * kCLd + lt] * rinv[lr] * minv[lt]));
            sum += sigmoidf(u) * rnv[q][s];
        }
        out[static_cast<std::size_t>(t) * hidden + d0 + j] = __float2bfloat16_rn(sum / static_cast<float>(kStreams));
    }
}

// NINFER_SM70_HC_MIX=0 returns these calls to the composed route (read once).
bool route_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_SM70_HC_MIX");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

} // namespace
#endif

bool hc_mix_sm70_supported(const Weight& down, const Weight& up, const void* norm_weight, std::int32_t hidden,
                           std::int32_t streams, std::int32_t rank, std::int32_t columns) noexcept {
#if defined(NINFER_SM70)
    // The kernels read the norm weight as float4, so a norm view off 16 bytes stays on the composed route. They
    // read weight rows k apart: padded rows are refused here (the composed route's BF16 Linear calls read them k
    // apart as well, so only the fused T <= 16 route serves them).
    const auto aligned  = [](const void* p) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    const auto unpadded = [](const Weight& w) { return w.padded_shape[1] <= w.k; };
    const std::int32_t width = streams * hidden;
    return sm70_tensor_cores_enabled() && route_on() && columns > kHcMixFusedMaxColumns && streams == kStreams &&
           hidden % 16 == 0 && width % kChunk == 0 && width <= kMaxWidth && rank % 16 == 0 && rank <= kMaxRank &&
           down.qtype == QType::BF16 && up.qtype == QType::BF16 && down.layout == QuantLayout::Contiguous &&
           up.layout == QuantLayout::Contiguous && aligned(down.qdata) && aligned(up.qdata) && aligned(norm_weight) &&
           unpadded(down) && unpadded(up) &&
           (down.n == rank || down.n == rank + streams) && down.n <= kMaxDownRows && down.k == width &&
           up.n == width && up.k == rank;
#else
    (void)down; (void)up; (void)norm_weight; (void)hidden; (void)streams; (void)rank; (void)columns;
    return false;
#endif
}

std::size_t hc_mix_sm70_workspace_bytes(std::int32_t down_rows, std::int32_t streams, std::int32_t rank,
                                        std::int32_t columns, std::int32_t hidden) noexcept {
#if defined(NINFER_SM70)
    // Zero wherever the route cannot run (another build, the route off, or a geometry it does not serve), so plans
    // reserve its scratch only for calls that may take it; supported() checks the same geometry.
    const std::int64_t width = static_cast<std::int64_t>(streams) * hidden;
    if (!sm70_tensor_cores_enabled() || !route_on() || columns <= kHcMixFusedMaxColumns || streams != kStreams ||
        hidden % 16 != 0 || width % kChunk != 0 || width > kMaxWidth || rank % 16 != 0 || rank > kMaxRank ||
        (down_rows != rank && down_rows != rank + streams) || down_rows > kMaxDownRows) {
        return 0;
    }
    const std::size_t T = static_cast<std::size_t>(columns), R = static_cast<std::size_t>(down_rows),
                      W = static_cast<std::size_t>(width), K = static_cast<std::size_t>(rank);
    return align256(T * 4) + align256(R * 4) + align256(partial_columns(R, T) * R * 4) + align256(T * 4) +
           align256(T * W * 2) + align256(R * W * 2) + align256(T * K * 2) + align256(W * 4) + align256(W * K * 2);
#else
    (void)down_rows; (void)streams; (void)rank; (void)columns; (void)hidden;
    return 0;
#endif
}

void hc_mix_sm70(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight& up,
                 std::int32_t streams, std::int32_t rank, float eps, Tensor& x, Tensor* inject, void* workspace,
                 cudaStream_t stream) {
#if defined(NINFER_SM70)
    const int T = residual.ne[1], hidden = x.ne[0], width = residual.ne[0], rows = down.n;
    const Carve c = carve(workspace, static_cast<std::size_t>(rows), static_cast<std::size_t>(width),
                          static_cast<std::size_t>(rank), static_cast<std::size_t>(T));
    const auto* r = static_cast<const bf16*>(residual.data);
    const int up_blocks = (width + kThreads / 32 - 1) / (kThreads / 32);
    stats_kernel<<<T + rows + up_blocks, kThreads, 0, stream>>>(
        r, static_cast<const float*>(norm_weight.data), static_cast<const bf16*>(down.qdata), hidden, width, T, eps,
        c.token_inverse, c.row_inverse, c.rn, c.down, static_cast<const bf16*>(up.qdata), rows, rank, c.up_inverse,
        c.up);
    const int parts = down_parts(rows, width, T);
    down_kernel<<<dim3((rows + kDownRows - 1) / kDownRows, (T + kDownCols - 1) / kDownCols, parts), kThreads, 0, stream>>>(
        c.down, c.rn, rows, width, T, parts, c.partials);
    gates_kernel<<<T, kMaxDownRows, 0, stream>>>(
        c.partials, c.row_inverse, c.token_inverse, rows, rank, streams, parts, T, c.mix, c.mix_inverse,
        inject != nullptr ? static_cast<float*>(inject->data) : nullptr);
    up_kernel<<<dim3(hidden / 16, (T + kTile - 1) / kTile), kUpThreads, 0, stream>>>(
        c.up, c.up_inverse, c.mix, c.mix_inverse, c.rn, c.token_inverse, rank, hidden, width, T,
        static_cast<bf16*>(x.data));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { throw std::runtime_error(std::string("hyper_connection_mix sm70: ") + cudaGetErrorString(e)); }
#else
    (void)residual; (void)norm_weight; (void)down; (void)up; (void)streams; (void)rank; (void)eps; (void)x;
    (void)inject; (void)workspace; (void)stream;
    throw std::logic_error("hyper_connection_mix sm70: built for sm_70 only");
#endif
}

} // namespace ninfer::ops::detail
