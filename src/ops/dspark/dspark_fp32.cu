// Written for NInfer-3090. The contract is include/ninfer/ops/dspark_fp32.h.

#include "ninfer/ops/dspark_fp32.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

void check_launch(const char* op) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) { throw std::runtime_error(std::string(op) + ": launch failed: " + cudaGetErrorString(error)); }
}

// A [D, T] FP32 column view: D contiguous floats per column, columns `stride` floats apart.
struct Columns {
    std::int32_t rows = 0, cols = 0;
    std::int64_t stride = 0;
};

Columns columns(const Tensor& t, const char* op, const char* name, bool contiguous = false) {
    require(t.data != nullptr, op, (std::string(name) + " is null").c_str());
    require(t.dtype == DType::FP32, op, (std::string(name) + " must be FP32").c_str());
    require(t.ne[2] == 1 && t.ne[3] == 1, op, (std::string(name) + " must be rank 2").c_str());
    require(t.nb[0] == 4, op, (std::string(name) + ": ne[0] must be contiguous").c_str());
    const std::int64_t stride = t.ne[1] == 1 ? t.ne[0] : t.nb[1] / 4;
    require(t.nb[1] % 4 == 0 && stride >= t.ne[0], op, (std::string(name) + ": bad column stride").c_str());
    require(!contiguous || stride == t.ne[0], op, (std::string(name) + " must be contiguous").c_str());
    return {t.ne[0], t.ne[1], stride};
}

// A context ring: FP32 or FP16 [D, capacity], contiguous.
Columns ring_columns(const Tensor& t, const char* op, const char* name) {
    require(t.data != nullptr, op, (std::string(name) + " is null").c_str());
    require(t.dtype == DType::FP32 || t.dtype == DType::FP16, op, (std::string(name) + " must be FP32 or FP16").c_str());
    require(t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous(), op, (std::string(name) + " must be contiguous rank 2").c_str());
    return {t.ne[0], t.ne[1], t.ne[0]};
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, o); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, o)); }
    return v;
}

// The block's sum (every thread gets it); `scratch` holds 32 floats. blockDim.x a multiple of 32.
__device__ float block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) { scratch[warp] = v; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < warps; ++w) { total += scratch[w]; }
    return total;
}

// ----------------------------------------------------------------------------------------------- projection

constexpr int kProjWarps = 8, kProjCols = 8, kProjChunk = 1024, kProjRows = 4;

// grid (ceil(N / 32), ceil(T / 8)): warp w of block (b, c) takes rows 32b + 4w .. + 3 over columns [8c, 8c + 8).
// Lane l takes the value pair 2 (l % 16) of 32-value block l / 16 of every two blocks (a 2-byte load of Q8_0 or
// one 4-byte load of BF16), so a warp reads 64 contiguous values of a row per load and its four rows' loads are
// in flight together; the staged activations are read as float2 without bank conflicts.
template <bool kQ8>
__global__ void __launch_bounds__(kProjWarps * 32)
dense_projection_kernel(const float* __restrict__ x, std::int64_t xs, const std::uint8_t* __restrict__ w, const float* __restrict__ bias,
                        float* __restrict__ out, int n_rows, int k_cols, int t_cols) {
    __shared__ __align__(16) float stage[kProjCols * kProjChunk];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * kProjWarps + warp) * kProjRows, t0 = blockIdx.y * kProjCols;
    const int cols = min(kProjCols, t_cols - t0);
    const int half = lane >> 4, pair = lane & 15;
    float acc[kProjRows][kProjCols];
#pragma unroll
    for (int r = 0; r < kProjRows; ++r) {
#pragma unroll
        for (int c = 0; c < kProjCols; ++c) { acc[r][c] = 0.0F; }
    }
    const std::int64_t blocks_per_row = k_cols / 32;
    for (int k0 = 0; k0 < k_cols; k0 += kProjChunk) {
        const int chunk = min(kProjChunk, k_cols - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < kProjCols * chunk; i += blockDim.x) {
            const int c = i / chunk, k = i % chunk;
            stage[c * kProjChunk + k] = c < cols ? x[(t0 + c) * xs + k0 + k] : 0.0F;
        }
        __syncthreads();
        // chunk is a multiple of 32; an odd last block is taken by the first half-warp alone.
        for (int b = 0; b < chunk / 32; b += 2) {
            const int blk = b + half;
            if (blk >= chunk / 32) { break; }
            const int k = 32 * blk + 2 * pair; // within the chunk
            float v0[kProjRows], v1[kProjRows];
#pragma unroll
            for (int r = 0; r < kProjRows; ++r) {
                const int n = min(n0 + r, n_rows - 1);
                if constexpr (kQ8) {
                    const std::uint8_t* q = w + (static_cast<std::int64_t>(n) * blocks_per_row + (k0 + 32 * blk) / 32) * 34;
                    const float d         = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(q)));
                    const unsigned short two = *reinterpret_cast<const unsigned short*>(q + 2 + 2 * pair);
                    v0[r] = d * static_cast<float>(static_cast<std::int8_t>(two & 0xFF));
                    v1[r] = d * static_cast<float>(static_cast<std::int8_t>(two >> 8));
                } else {
                    const std::uint32_t two = reinterpret_cast<const std::uint32_t*>(w)[(static_cast<std::int64_t>(n) * k_cols + k0 + k) / 2];
                    v0[r] = __uint_as_float(two << 16);
                    v1[r] = __uint_as_float(two & 0xFFFF0000U);
                }
            }
#pragma unroll
            for (int c = 0; c < kProjCols; ++c) {
                const float2 xv = *reinterpret_cast<const float2*>(stage + c * kProjChunk + k);
#pragma unroll
                for (int r = 0; r < kProjRows; ++r) { acc[r][c] = fmaf(v1[r], xv.y, fmaf(v0[r], xv.x, acc[r][c])); }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kProjRows; ++r) {
        const int n = n0 + r;
#pragma unroll
        for (int c = 0; c < kProjCols; ++c) {
            const float s = warp_sum(acc[r][c]);
            if (lane == 0 && n < n_rows && c < cols) { out[static_cast<std::int64_t>(t0 + c) * n_rows + n] = s + (bias ? bias[n] : 0.0F); }
        }
    }
}

// The split Q8_0 form (int8 values and FP16 scales apart). grid (ceil(N / 32), ceil(T / 8)): warp w of block (b, c)
// takes rows 32b + 4w .. + 3 over columns [8c, 8c + 8); lane l takes the 4 values 4l + 128i of the chunk, so a warp
// reads 128 contiguous values of a row in one 4-byte load per lane, and the staged activations as float4.
__global__ void __launch_bounds__(kProjWarps * 32)
dense_projection_split_kernel(const float* __restrict__ x, std::int64_t xs, const std::int8_t* __restrict__ w,
                              const __half* __restrict__ scales, const float* __restrict__ bias, float* __restrict__ out, int n_rows,
                              int k_cols, int t_cols) {
    __shared__ __align__(16) float stage[kProjCols * kProjChunk];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * kProjWarps + warp) * kProjRows, t0 = blockIdx.y * kProjCols;
    const int cols = min(kProjCols, t_cols - t0);
    float acc[kProjRows][kProjCols];
#pragma unroll
    for (int r = 0; r < kProjRows; ++r) {
#pragma unroll
        for (int c = 0; c < kProjCols; ++c) { acc[r][c] = 0.0F; }
    }
    const std::int8_t* rows[kProjRows];
    const __half* row_scales[kProjRows];
#pragma unroll
    for (int r = 0; r < kProjRows; ++r) {
        const int n   = min(n0 + r, n_rows - 1);
        rows[r]       = w + static_cast<std::int64_t>(n) * k_cols;
        row_scales[r] = scales + static_cast<std::int64_t>(n) * (k_cols / 32);
    }
    for (int k0 = 0; k0 < k_cols; k0 += kProjChunk) {
        const int chunk = min(kProjChunk, k_cols - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < kProjCols * chunk; i += blockDim.x) {
            const int c = i / chunk, k = i % chunk;
            stage[c * kProjChunk + k] = c < cols ? x[(t0 + c) * xs + k0 + k] : 0.0F;
        }
        __syncthreads();
#pragma unroll 2
        for (int k = 4 * lane; k < chunk; k += 128) {
            float v[kProjRows][4];
#pragma unroll
            for (int r = 0; r < kProjRows; ++r) {
                const char4 q = *reinterpret_cast<const char4*>(rows[r] + k0 + k);
                const float d = __half2float(row_scales[r][(k0 + k) / 32]);
                v[r][0] = d * static_cast<float>(q.x), v[r][1] = d * static_cast<float>(q.y);
                v[r][2] = d * static_cast<float>(q.z), v[r][3] = d * static_cast<float>(q.w);
            }
#pragma unroll
            for (int c = 0; c < kProjCols; ++c) {
                const float4 xv = *reinterpret_cast<const float4*>(stage + c * kProjChunk + k);
#pragma unroll
                for (int r = 0; r < kProjRows; ++r) {
                    acc[r][c] = fmaf(v[r][3], xv.w, fmaf(v[r][2], xv.z, fmaf(v[r][1], xv.y, fmaf(v[r][0], xv.x, acc[r][c]))));
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kProjRows; ++r) {
        const int n = n0 + r;
#pragma unroll
        for (int c = 0; c < kProjCols; ++c) {
            const float s = warp_sum(acc[r][c]);
            if (lane == 0 && n < n_rows && c < cols) { out[static_cast<std::int64_t>(t0 + c) * n_rows + n] = s + (bias ? bias[n] : 0.0F); }
        }
    }
}

// grid (rows, cols / 32 / 8): thread j of block (n, b) copies block 8b + j's scale and its 32 values.
__global__ void split_q8_0_kernel(const std::uint8_t* __restrict__ blocks, int cols, std::int8_t* __restrict__ values,
                                  __half* __restrict__ scales) {
    const int n = blockIdx.x, j = blockIdx.y * blockDim.x + threadIdx.x, per_row = cols / 32;
    if (j >= per_row) { return; }
    const std::uint8_t* blk = blocks + (static_cast<std::int64_t>(n) * per_row + j) * 34;
    scales[static_cast<std::int64_t>(n) * per_row + j] = __ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8)));
    std::int8_t* dst = values + static_cast<std::int64_t>(n) * cols + 32 * j;
    for (int i = 0; i < 32; ++i) { dst[i] = static_cast<std::int8_t>(blk[2 + i]); }
}

// --------------------------------------------------------------------------------------- head norm + rope

__device__ __forceinline__ float2 rope_phase(int i, int d, std::int64_t position, double log_theta) {
    const double angle = static_cast<double>(position) * exp(-2.0 * i / d * log_theta);
    return make_float2(static_cast<float>(cos(angle)), static_cast<float>(sin(angle)));
}

__global__ void rope_table_kernel(float* table, int d, std::int64_t start, double log_theta,
                                  const std::int64_t* device_start) {
    const int i = threadIdx.x;
    float* column = table + static_cast<std::int64_t>(blockIdx.x) * d;
    if (device_start) { start = *device_start; }
    const float2 phase = rope_phase(i, d, start + blockIdx.x, log_theta);
    column[i] = phase.x;
    column[i + d / 2] = phase.y;
}

// grid (heads, T), block D / 2: thread i takes the pair (i, i + D / 2).
template <bool Cached>
__global__ void head_rmsnorm_rope_kernel(float* x, int d, const float* __restrict__ weight, float eps, bool rope, std::int64_t start,
                                         double log_theta, const float* __restrict__ table) {
    __shared__ float scratch[32];
    const int i = threadIdx.x, half = d / 2;
    float* head = x + (static_cast<std::int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * d;
    const float a = head[i], b = head[i + half];
    const float ss = block_sum(fmaf(a, a, b * b), scratch);
    const float r  = 1.0F / sqrtf(ss / static_cast<float>(d) + eps);
    const float ya = a * r * weight[i], yb = b * r * weight[i + half];
    if (!rope) {
        head[i]        = ya;
        head[i + half] = yb;
        return;
    }
    float2 phase;
    if constexpr (Cached) {
        const float* column = table + static_cast<std::int64_t>(blockIdx.y) * d;
        phase = make_float2(column[i], column[i + half]);
    } else {
        phase = rope_phase(i, d, start + blockIdx.y, log_theta);
    }
    head[i]        = fmaf(ya, phase.x, -yb * phase.y);
    head[i + half] = fmaf(yb, phase.x, ya * phase.y);
}

__global__ void silu_mul_kernel(const float* __restrict__ gate, const float* up, float* out, std::int64_t n) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i]        = g / (1.0F + expf(-g)) * up[i];
    }
}

// ------------------------------------------------------------------------------------------------ taps

constexpr int kMaxTaps = 8;
struct TapArgs {
    const float* tap[kMaxTaps];
    std::int64_t stride[kMaxTaps];
    int n;
};

// grid (T), block 256.
__global__ void __launch_bounds__(256) fuse_taps_kernel(TapArgs a, const float* __restrict__ fuse_row, const float* __restrict__ norm,
                                                        float eps, float* __restrict__ out, int h) {
    __shared__ float scratch[32];
    float s[kMaxTaps];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < kMaxTaps; ++i) {
        s[i] = i < a.n ? fuse_row[i] : -INFINITY;
        m    = fmaxf(m, s[i]);
    }
    float total = 0.0F;
#pragma unroll
    for (int i = 0; i < kMaxTaps; ++i) {
        s[i] = i < a.n ? expf(s[i] - m) : 0.0F;
        total += s[i];
    }
    const int t = blockIdx.x;
    float* o    = out + static_cast<std::int64_t>(t) * h;
    float ss    = 0.0F;
    for (int d = threadIdx.x; d < h; d += blockDim.x) {
        float y = 0.0F;
#pragma unroll
        for (int i = 0; i < kMaxTaps; ++i) {
            if (i < a.n) { y = fmaf(s[i] / total, a.tap[i][t * a.stride[i] + d], y); }
        }
        o[d] = y;
        ss   = fmaf(y, y, ss);
    }
    ss            = block_sum(ss, scratch);
    const float r = 1.0F / sqrtf(ss / static_cast<float>(h) + eps);
    for (int d = threadIdx.x; d < h; d += blockDim.x) { o[d] = o[d] * r * norm[d]; }
}

// ------------------------------------------------------------------------------------------ attention

constexpr int kAttnQueries = 16, kAttnKeys = 32, kAttnStride = 129, kAttnThreads = 256, kAttnD = 128;

__host__ __device__ int attention_tiles(int keys) { return 1 + (keys - 1) / kAttnKeys; }

struct BlockAttentionArgs {
    const float* q;
    const void *k_ring, *v_ring; // FP32, or FP16 with the kernel's Fp16
    const float *k_block, *v_block;
    int lo_slot, capacity, n_ctx, w, group, heads, kv, run_keys, splits;
    bool causal; // block key j only for query columns >= j
    float scale;
    float* out;
    float* parts; // [W, heads, splits, 2 + D] with splits > 1
    const DSparkBlockContext* context;
};

__host__ __device__ void plan_attention_runs(BlockAttentionArgs& a) {
    const int tiles = attention_tiles(a.n_ctx + a.w);
    const int run_tiles = (tiles + kDSparkAttentionMaxSplits - 1) / kDSparkAttentionMaxSplits;
    a.run_keys = run_tiles * kAttnKeys;
    a.splits = (tiles + run_tiles - 1) / run_tiles;
}

__device__ void replay_attention_context(BlockAttentionArgs& a) {
    if (a.context) {
        a.lo_slot = a.context->ring_start;
        a.n_ctx = a.context->context_size;
        plan_attention_runs(a);
    }
}

// grid (kv_heads, query tiles, runs), 256 threads; Fp16: the rings hold FP16, widened as they are read. Query i of kv head g: head g * group + i / W, column i % W. Run z
// takes keys [z * run_keys, min(n, (z + 1) * run_keys)) of the n = n_ctx + W, 32 at a time staged in shared memory.
template <bool Fp16>
__global__ void __launch_bounds__(kAttnThreads) block_attention_kernel(BlockAttentionArgs a) {
    __shared__ float qs[kAttnQueries][kAttnStride];
    __shared__ float ks[kAttnKeys][kAttnStride];
    __shared__ __align__(16) float vs[kAttnKeys][kAttnD]; // read as float4
    __shared__ float ps[kAttnQueries][kAttnKeys + 1];
    __shared__ float row_m[kAttnQueries], row_l[kAttnQueries], row_scale[kAttnQueries];
    const int g = blockIdx.x, q0 = blockIdx.y * kAttnQueries, z = blockIdx.z, tid = threadIdx.x;
    replay_attention_context(a);
    if (z >= a.splits) { return; }
    const int nq = min(kAttnQueries, a.group * a.w - q0);
    const int n = a.n_ctx + a.w;
    const int k_first = z * a.run_keys, k_end = min(n, k_first + a.run_keys);
    const auto head_of = [&](int i) { return g * a.group + i / a.w; };
    const auto col_of  = [&](int i) { return i % a.w; };
    for (int i = tid; i < kAttnQueries * kAttnD; i += kAttnThreads) {
        const int qi = i / kAttnD, d = i % kAttnD;
        qs[qi][d] = qi < nq ? a.q[(static_cast<std::int64_t>(col_of(q0 + qi)) * a.heads + head_of(q0 + qi)) * kAttnD + d] : 0.0F;
    }
    if (tid < kAttnQueries) { row_m[tid] = -INFINITY, row_l[tid] = 0.0F; }
    const int sq = tid >> 4, sj = tid & 15;        // scores: query sq, keys sj and sj + 16 of the tile
    const int vq = tid >> 4, vd = (tid & 15) * 8;  // values: query vq, dimensions vd .. vd + 7
    static_assert(kAttnQueries * 16 == kAttnThreads && kAttnKeys == 32, "the thread maps");
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i] = 0.0F; }
    __syncthreads();
    for (int k0 = k_first; k0 < k_end; k0 += kAttnKeys) {
        const int nk = min(kAttnKeys, k_end - k0);
        for (int i = tid; i < kAttnKeys * kAttnD; i += kAttnThreads) {
            const int j = i / kAttnD, d = i % kAttnD, key = k0 + j;
            float kv = 0.0F, vv = 0.0F;
            if (j < nk) {
                if (key < a.n_ctx) {
                    // The run contains at most one ring's worth of context keys, so it wraps at most once.
                    const auto offset = static_cast<unsigned>(a.lo_slot) + static_cast<unsigned>(key);
                    const auto capacity = static_cast<unsigned>(a.capacity);
                    const auto slot = offset < capacity ? offset : offset - capacity;
                    const std::int64_t at = static_cast<std::int64_t>(slot) * a.kv + g * kAttnD + d;
                    if constexpr (Fp16) {
                        kv = __half2float(static_cast<const __half*>(a.k_ring)[at]), vv = __half2float(static_cast<const __half*>(a.v_ring)[at]);
                    } else {
                        kv = static_cast<const float*>(a.k_ring)[at], vv = static_cast<const float*>(a.v_ring)[at];
                    }
                } else {
                    const std::int64_t at = std::int64_t(key - a.n_ctx) * a.kv + g * kAttnD + d;
                    kv = a.k_block[at], vv = a.v_block[at];
                }
            }
            ks[j][d] = kv, vs[j][d] = vv;
        }
        __syncthreads();
        {
            float dot[2] = {0.0F, 0.0F};
            for (int d = 0; d < kAttnD; ++d) {
                const float qv = qs[sq][d];
#pragma unroll
                for (int u = 0; u < 2; ++u) { dot[u] = fmaf(qv, ks[sj + 16 * u][d], dot[u]); }
            }
            const int column = col_of(q0 + sq);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int j    = sj + 16 * u;
                const bool see = j < nk && !(a.causal && k0 + j - a.n_ctx > column);
                ps[sq][j]      = see ? dot[u] * a.scale : -INFINITY;
            }
        }
        __syncthreads();
        { // online softmax: warp w takes queries 2w and 2w + 1, lane = key. A causal tile can hide every key from a
          // query (its maximum stays -inf): that tile adds nothing and leaves the running sums as they were.
            const int warp = tid >> 5, lane = tid & 31;
            for (int qi = warp * 2; qi < warp * 2 + 2; ++qi) {
                const float sv  = ps[qi][lane];
                const float top = fmaxf(warp_max(sv), row_m[qi]);
                const float e   = top == -INFINITY ? 0.0F : expf(sv - top);
                const float sum = warp_sum(e);
                ps[qi][lane] = e;
                __syncwarp();
                if (lane == 0) {
                    const float rescale = top == -INFINITY ? 1.0F : expf(row_m[qi] - top);
                    row_scale[qi] = rescale;
                    row_l[qi]     = fmaf(row_l[qi], rescale, sum);
                    row_m[qi]     = top;
                }
            }
        }
        __syncthreads();
        {
            const float rescale = row_scale[vq];
            float part[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { part[i] = 0.0F; }
            for (int j = 0; j < nk; ++j) {
                const float pj = ps[vq][j];
                const float4* v4 = reinterpret_cast<const float4*>(&vs[j][vd]);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const float4 v = v4[m];
                    part[4 * m]     = fmaf(pj, v.x, part[4 * m]);
                    part[4 * m + 1] = fmaf(pj, v.y, part[4 * m + 1]);
                    part[4 * m + 2] = fmaf(pj, v.z, part[4 * m + 2]);
                    part[4 * m + 3] = fmaf(pj, v.w, part[4 * m + 3]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[i] = fmaf(acc[i], rescale, part[i]); }
        }
        __syncthreads();
    }
    if (vq >= nq) { return; }
    const std::int64_t row = static_cast<std::int64_t>(col_of(q0 + vq)) * a.heads + head_of(q0 + vq);
    if (a.splits == 1) {
        const float l = row_l[vq];
#pragma unroll
        for (int i = 0; i < 8; ++i) { a.out[row * kAttnD + vd + i] = acc[i] / l; }
        return;
    }
    float* part = a.parts + (row * a.splits + z) * (kAttnD + 2);
    if ((tid & 15) == 0) { part[0] = row_m[vq], part[1] = row_l[vq]; }
#pragma unroll
    for (int i = 0; i < 8; ++i) { part[2 + vd + i] = acc[i]; }
}

// grid (heads, W), 128 threads: the runs of one query in order, each weighted by e^{m_z - M} (M the largest m_z).
__global__ void __launch_bounds__(kAttnD) block_attention_combine_kernel(BlockAttentionArgs a) {
    replay_attention_context(a);
    if (a.splits == 1) { return; }
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.y) * a.heads + blockIdx.x;
    const float* parts = a.parts + row * a.splits * (kAttnD + 2);
    float top = -INFINITY;
    for (int z = 0; z < a.splits; ++z) { top = fmaxf(top, parts[z * (kAttnD + 2)]); }
    float denom = 0.0F, acc = 0.0F;
    for (int z = 0; z < a.splits; ++z) {
        const float* part = parts + z * (kAttnD + 2);
        const float w = expf(part[0] - top);
        denom = fmaf(part[1], w, denom);
        acc   = fmaf(part[2 + threadIdx.x], w, acc);
    }
    a.out[row * kAttnD + threadIdx.x] = acc / denom;
}

// Column t of src into ring slot (position + t) mod capacity; grid (ceil(rows / 256), n).
template <bool Fp16>
__global__ void ring_write_kernel(const float* __restrict__ src, void* __restrict__ ring, int rows, int capacity, std::int64_t position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= rows) { return; }
    const std::int64_t at = ((position + t) % capacity) * rows + i;
    const float x = src[static_cast<std::int64_t>(t) * rows + i];
    if constexpr (Fp16) {
        static_cast<__half*>(ring)[at] = __float2half_rn(x);
    } else {
        static_cast<float*>(ring)[at] = x;
    }
}

// --------------------------------------------------------------------------------------------- Markov

__global__ void markov_update_kernel(const float* __restrict__ joint, float* __restrict__ state, float* __restrict__ latent, int r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= r) { return; }
    const float gate = 1.0F / (1.0F + expf(-joint[i]));
    const float c    = tanhf(joint[r + i]);
    state[i]         = fmaf(gate, state[i] - c, c);
    latent[i]        = tanhf(joint[2 * r + i]);
}

// grid ceil(V / 256), block 256: thread v reads column v of pt (coalesced over the warp).
__global__ void __launch_bounds__(256)
markov_logits_kernel(const float* base, const float* __restrict__ hb, const float* __restrict__ pt, const float* __restrict__ latent,
                     int r, int v_rows, float cap, float* logits) {
    extern __shared__ float lat[];
    for (int i = threadIdx.x; i < r; i += blockDim.x) { lat[i] = latent[i]; }
    __syncthreads();
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= v_rows) { return; }
    float acc = 0.0F;
    for (int i = 0; i < r; ++i) { acc = fmaf(pt[static_cast<std::int64_t>(i) * v_rows + v], lat[i], acc); }
    logits[v] = cap * tanhf((base[v] + hb[v] + acc) / cap);
}

// Compact P: thread j takes kPer consecutive v (kPer = 4 for BF16 and Q8, 8 for Q4), one load of their codes per r.
template <MarkovForm F>
__global__ void __launch_bounds__(256)
markov_head_logits_kernel(const float* base, const float* __restrict__ hb, const void* __restrict__ codes, const float* __restrict__ scales,
                          const float* __restrict__ latent, int r, int v_rows, float cap, float* logits) {
    constexpr int kPer = F == MarkovForm::Q4 ? 8 : 4;
    __shared__ float lat[1024];
    for (int i = threadIdx.x; i < r; i += blockDim.x) { lat[i] = latent[i]; }
    __syncthreads();
    const int v0 = (blockIdx.x * blockDim.x + threadIdx.x) * kPer;
    if (v0 >= v_rows) { return; }
    float acc[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) { acc[j] = 0.0F; }
    for (int g = 0; g < r; g += 32) {
        float part[kPer];
#pragma unroll
        for (int j = 0; j < kPer; ++j) { part[j] = 0.0F; }
#pragma unroll 16
        for (int i = g; i < g + 32; ++i) {
            const float l = lat[i];
            if constexpr (F == MarkovForm::BF16) {
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(codes) + (static_cast<std::int64_t>(i) * v_rows + v0) / 4);
                part[0] = fmaf(__uint_as_float(w.x << 16), l, part[0]);
                part[1] = fmaf(__uint_as_float(w.x & 0xFFFF0000U), l, part[1]);
                part[2] = fmaf(__uint_as_float(w.y << 16), l, part[2]);
                part[3] = fmaf(__uint_as_float(w.y & 0xFFFF0000U), l, part[3]);
            } else if constexpr (F == MarkovForm::Q8) {
                const char4 q = __ldg(reinterpret_cast<const char4*>(codes) + (static_cast<std::int64_t>(i) * v_rows + v0) / 4);
                part[0] = fmaf(static_cast<float>(q.x), l, part[0]);
                part[1] = fmaf(static_cast<float>(q.y), l, part[1]);
                part[2] = fmaf(static_cast<float>(q.z), l, part[2]);
                part[3] = fmaf(static_cast<float>(q.w), l, part[3]);
            } else {
                const std::uint32_t w = __ldg(reinterpret_cast<const std::uint32_t*>(codes) + (static_cast<std::int64_t>(i) * v_rows + v0) / 8);
#pragma unroll
                for (int j = 0; j < 8; ++j) { part[j] = fmaf(static_cast<float>(static_cast<int>((w >> (4 * j)) & 15U) - 8), l, part[j]); }
            }
        }
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const float d = F == MarkovForm::BF16 ? 1.0F : scales[static_cast<std::int64_t>(g / 32) * v_rows + v0 + j];
            acc[j] = fmaf(part[j], d, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int v = v0 + j;
        logits[v] = cap * tanhf((base[v] + hb[v] + acc[j]) / cap);
    }
}

// grid (ceil(V / 256), R / 32): thread v of block (b, g) encodes P[v, 32g .. 32g + 31].
__global__ void markov_head_quantize_kernel(const float* __restrict__ pt, MarkovForm form, void* codes, float* scales, int v_rows) {
    const int g = blockIdx.y, v = min(static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), v_rows - 1);
    const bool live = blockIdx.x * blockDim.x + threadIdx.x < static_cast<unsigned>(v_rows); // all lanes stay for Q4's shuffles
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i) { amax = fmaxf(amax, fabsf(pt[static_cast<std::int64_t>(32 * g + i) * v_rows + v])); }
    const float levels = form == MarkovForm::Q8 ? 127.0F : 7.0F, d = amax / levels, inv = d > 0.0F ? 1.0F / d : 0.0F;
    if (form != MarkovForm::BF16 && live) { scales[static_cast<std::int64_t>(g) * v_rows + v] = d; }
    for (int i = 0; i < 32; ++i) {
        const std::int64_t at = static_cast<std::int64_t>(32 * g + i) * v_rows + v;
        const float x = pt[at];
        if (form == MarkovForm::BF16) {
            if (live) reinterpret_cast<__nv_bfloat16*>(codes)[at] = __float2bfloat16_rn(x);
        } else if (form == MarkovForm::Q8) {
            if (live) reinterpret_cast<std::int8_t*>(codes)[at] = static_cast<std::int8_t>(fminf(fmaxf(rintf(x * inv), -127.0F), 127.0F));
        } else {
            const int q = static_cast<int>(fminf(fmaxf(rintf(x * inv), -7.0F), 7.0F)) + 8;
            // Eight threads (v0 .. v0 + 7) share a word: gather the nibbles in the warp.
            const unsigned lane = threadIdx.x & 31U;
            unsigned word = static_cast<unsigned>(q) << (4 * (lane & 7U));
            word |= __shfl_xor_sync(0xFFFFFFFFU, word, 1);
            word |= __shfl_xor_sync(0xFFFFFFFFU, word, 2);
            word |= __shfl_xor_sync(0xFFFFFFFFU, word, 4);
            if ((lane & 7U) == 0 && live) { reinterpret_cast<std::uint32_t*>(codes)[at / 8] = word; }
        }
    }
}

// grid (T), block 1024.
__global__ void __launch_bounds__(1024) argmax_kernel(const float* __restrict__ logits, std::int64_t stride, int valid, int non_finite, int* __restrict__ out) {
    __shared__ float best_v[32];
    __shared__ int best_i[32];
    const float* col = logits + blockIdx.x * stride;
    float bv = -INFINITY;
    int bi   = valid; // none yet
    for (int v = threadIdx.x; v < valid; v += blockDim.x) {
        const float x = col[v];
        if (x > bv || (bi == valid && !isnan(x))) { bv = x, bi = v; } // ascending v: a tie keeps the lower index
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFU, bv, o);
        const int oi   = __shfl_xor_sync(0xFFFFFFFFU, bi, o);
        if (oi != valid && (bi == valid || ov > bv || (ov == bv && oi < bi))) { bv = ov, bi = oi; }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { best_v[warp] = bv, best_i[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            const float ov = best_v[w];
            const int oi   = best_i[w];
            if (oi != valid && (bi == valid || ov > bv || (ov == bv && oi < bi))) { bv = ov, bi = oi; }
        }
        out[blockIdx.x] = bi == valid || !isfinite(bv) ? non_finite : bi;
    }
}

// dspark_draft_pick: one block of kDraftPickCandidates threads.
__global__ void __launch_bounds__(kDraftPickCandidates) draft_pick_kernel(const float* __restrict__ logits, int valid, DraftPick pick,
                                                                          const double* __restrict__ canonical, int* __restrict__ id_out,
                                                                          float* __restrict__ prob_out) {
    constexpr int kThreads = kDraftPickCandidates;
    __shared__ float best_v[32];
    __shared__ int best_i[32];
    __shared__ float cand_v[kThreads];
    __shared__ int cand_i[kThreads];
    __shared__ int count;
    __shared__ float top;
    __shared__ int top_id;
    __shared__ double partial[32];
    // The maximum and its lowest id, as argmax_kernel.
    float bv = -INFINITY;
    int bi   = valid;
    for (int v = threadIdx.x; v < valid; v += kThreads) {
        const float x = logits[v];
        if (x > bv || (bi == valid && !isnan(x))) { bv = x, bi = v; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFU, bv, o);
        const int oi   = __shfl_xor_sync(0xFFFFFFFFU, bi, o);
        if (oi != valid && (bi == valid || ov > bv || (ov == bv && oi < bi))) { bv = ov, bi = oi; }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { best_v[warp] = bv, best_i[warp] = bi; }
    if (threadIdx.x == 0) { count = 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kThreads / 32; ++w) {
            const float ov = best_v[w];
            const int oi   = best_i[w];
            if (oi != valid && (bi == valid || ov > bv || (ov == bv && oi < bi))) { bv = ov, bi = oi; }
        }
        top    = bv;
        top_id = bi == valid || !isfinite(bv) ? -1 : bi;
    }
    __syncthreads();
    const float m = top;
    if (top_id < 0) { // no finite maximum: a diverged column drafts token 0, which verify rejects or accepts as any other
        if (threadIdx.x == 0) { *id_out = 0, *prob_out = 0.0F; }
        return;
    }
    if (pick.temperature <= 0.0F) {
        double s = 0.0;
        for (int v = threadIdx.x; v < valid; v += kThreads) {
            const float x = logits[v];
            if (!isnan(x)) { s += exp(static_cast<double>(x) - m); }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor_sync(0xFFFFFFFFU, s, o); }
        if (lane == 0) { partial[warp] = s; }
        __syncthreads();
        if (threadIdx.x == 0) {
            double total = 0.0;
            for (int w = 0; w < kThreads / 32; ++w) { total += partial[w]; }
            *id_out   = top_id;
            *prob_out = static_cast<float>(1.0 / total);
        }
        return;
    }
    // Sampled: the K = min(top_k, kThreads) largest logits by an MSB radix select of their order-preserving keys (the
    // K-th largest key exactly; NaN keys 0, below every number), then those of them within temperature * 18 of the
    // maximum.
    const int want = min(max(pick.top_k, 1), kThreads);
    const auto key = [](float x) -> unsigned {
        if (isnan(x)) { return 0U; }
        const unsigned b = __float_as_uint(x);
        return (b & 0x80000000U) != 0U ? ~b : b | 0x80000000U;
    };
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix, mask;
    __shared__ int remaining;
    if (threadIdx.x == 0) { prefix = 0U, mask = 0U, remaining = want; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) { hist[threadIdx.x] = 0U; }
        __syncthreads();
        const unsigned p = prefix, mk = mask;
        for (int v = threadIdx.x; v < valid; v += kThreads) {
            const unsigned k = key(logits[v]);
            if ((k & mk) == p) { atomicAdd(&hist[(k >> shift) & 0xFFU], 1U); }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int above = 0, b = 255;
            for (; b > 0; --b) {
                if (above + static_cast<int>(hist[b]) >= remaining) { break; }
                above += static_cast<int>(hist[b]);
            }
            remaining -= above;
            prefix |= static_cast<unsigned>(b) << shift;
            mask |= 0xFFU << shift;
        }
        __syncthreads();
    }
    const unsigned kth = prefix;
    const float floor = m - pick.temperature * 18.0F;
    for (int v = threadIdx.x; v < valid; v += kThreads) {
        const float x = logits[v];
        if (key(x) >= kth && x >= floor) {
            const int at = atomicAdd(&count, 1);
            if (at < kThreads) { cand_v[at] = x, cand_i[at] = v; }
        }
    }
    __syncthreads();
    const int n = min(count, kThreads);
    if (threadIdx.x >= n) { cand_v[threadIdx.x] = -INFINITY, cand_i[threadIdx.x] = 0x7FFFFFFF; }
    __syncthreads();
    // Bitonic sort, logit descending then id ascending ("a before b").
    for (int size = 2; size <= kThreads; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int i = threadIdx.x, j = i ^ stride;
            if (j > i) {
                const float vi = cand_v[i], vj = cand_v[j];
                const int ii = cand_i[i], ij = cand_i[j];
                const bool j_first = vj > vi || (vj == vi && ij < ii);
                const bool ascending_block = (i & size) == 0; // this block orders "first" first
                if (j_first == ascending_block) {
                    cand_v[i] = vj, cand_v[j] = vi;
                    cand_i[i] = ij, cand_i[j] = ii;
                }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x != 0) { return; }
    const int k = min(max(pick.top_k, 1), n);
    const double t = pick.temperature, best = cand_v[0];
    double sum = 0.0;
    for (int i = 0; i < k; ++i) { sum += exp((cand_v[i] - best) / t); }
    // Normalized weights w_i = exp(..) / sum, as the host sampler forms them.
    int keep = k;
    if (pick.min_p > 0.0F) {
        const double w0 = 1.0 / sum;
        while (keep > 1 && exp((cand_v[keep - 1] - best) / t) / sum < pick.min_p * w0) { --keep; }
    }
    if (pick.top_p < 1.0F) {
        double mass = 0.0;
        for (int i = 0; i < keep; ++i) {
            mass += exp((cand_v[i] - best) / t) / sum;
            if (mass >= pick.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double total = 0.0;
    for (int i = 0; i < keep; ++i) { total += exp((cand_v[i] - best) / t) / sum; }
    double u     = *canonical * total;
    int chosen   = keep - 1;
    for (int i = 0; i < keep; ++i) {
        if ((u -= exp((cand_v[i] - best) / t) / sum) < 0.0) {
            chosen = i;
            break;
        }
    }
    *id_out   = cand_i[chosen];
    *prob_out = static_cast<float>(exp((cand_v[chosen] - best) / t) / sum / total);
}


// ------------------------------------------------------------------------------------- A8 projection (drafter only)

constexpr int kA8Warps = 8, kA8Cols = 8;

// grid (ceil(K / 256), T): warp w of block (b, t) quantizes the 32 values k = 256b + 32w .. + 31 of column t to int8
// with d = max |x| / 127 (q = round(x / d); d = 0 gives q = 0).
__global__ void __launch_bounds__(256) a8_quantize_kernel(const float* __restrict__ x, std::int64_t xs, std::int8_t* __restrict__ xq,
                                                          float* __restrict__ xd, float* __restrict__ xsum, int k_cols) {
    const int k = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (k >= k_cols) { return; } // k_cols is a multiple of 32: a warp is whole or absent
    const float v = x[t * xs + k];
    float m       = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o)); }
    const float d = m / 127.0F;
    const int q   = d > 0.0F ? __float2int_rn(v / d) : 0;
    xq[static_cast<std::int64_t>(t) * k_cols + k] = static_cast<std::int8_t>(q);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o); }
    if ((threadIdx.x & 31) == 0) {
        const std::int64_t j = static_cast<std::int64_t>(t) * (k_cols / 32) + k / 32;
        xd[j]   = d;
        xsum[j] = d * static_cast<float>(sum);
    }
}

// grid (ceil(N / (8 R / S)), ceil(T / 8)): the block's 8 warps form 8 / S row groups of R rows; the S warps of a group
// split K, warp s taking the 512-value chunks s, s + S, ... over columns [8c, 8c + 8). Lane l takes the 16 values
// 16l of a chunk (one 16-byte load; they share one 32-block's scale), summed exactly in int32 by 4 dp4a per column,
// then scaled by both blocks' scales into an FP32 sum; the group's S partial sums add in a fixed order.
template <int R, int S>
__global__ void __launch_bounds__(kA8Warps * 32)
dense_projection_a8_kernel(const std::int8_t* __restrict__ xq, const float* __restrict__ xd, const std::int8_t* __restrict__ w,
                           const __half* __restrict__ scales, const float* __restrict__ bias, float* __restrict__ out, int n_rows,
                           int k_cols, int t_cols) {
    __shared__ float partial[kA8Warps][R][kA8Cols];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = warp / S, part = warp % S;
    const int n0 = (blockIdx.x * (kA8Warps / S) + group) * R, t0 = blockIdx.y * kA8Cols;
    const int cols = min(kA8Cols, t_cols - t0), kb = k_cols / 32;
    float acc[R][kA8Cols];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < kA8Cols; ++c) { acc[r][c] = 0.0F; }
    }
    const std::int8_t* rows[R];
    const __half* row_scales[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int n   = min(n0 + r, n_rows - 1);
        rows[r]       = w + static_cast<std::int64_t>(n) * k_cols;
        row_scales[r] = scales + static_cast<std::int64_t>(n) * kb;
    }
    const std::int8_t* xt = xq + static_cast<std::int64_t>(t0) * k_cols;
    const float* dt       = xd + static_cast<std::int64_t>(t0) * kb;
#pragma unroll 2
    for (int k = 512 * part + 16 * lane; k < k_cols; k += 512 * S) {
        int4 wv[R];
        float wd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = __ldg(reinterpret_cast<const int4*>(rows[r] + k));
            wd[r] = __half2float(row_scales[r][k >> 5]);
        }
#pragma unroll
        for (int c = 0; c < kA8Cols; ++c) {
            if (c < cols) {
                const int4 xv = __ldg(reinterpret_cast<const int4*>(xt + static_cast<std::int64_t>(c) * k_cols + k));
                const float d = __ldg(dt + c * kb + (k >> 5));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int s = __dp4a(wv[r].w, xv.w, __dp4a(wv[r].z, xv.z, __dp4a(wv[r].y, xv.y, __dp4a(wv[r].x, xv.x, 0))));
                    acc[r][c]   = fmaf(wd[r] * d, static_cast<float>(s), acc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < kA8Cols; ++c) {
            const float v = warp_sum(acc[r][c]);
            if (lane == 0) { partial[warp][r][c] = v; }
        }
    }
    __syncthreads();
    // Thread i < (8 / S) R 8 writes output (row group i / (8 R), row (i / 8) % R, column i % 8).
    const int i = threadIdx.x;
    if (i < (kA8Warps / S) * R * kA8Cols) {
        const int g = i / (R * kA8Cols), r = (i / kA8Cols) % R, c = i % kA8Cols, n = (blockIdx.x * (kA8Warps / S) + g) * R + r;
        if (n < n_rows && c < cols) {
            float v = 0.0F;
#pragma unroll
            for (int q = 0; q < S; ++q) { v += partial[g * S + q][r][c]; }
            out[static_cast<std::int64_t>(t0 + c) * n_rows + n] = v + (bias ? bias[n] : 0.0F);
        }
    }
}

// grid (ceil(blocks / 256)): thread i rounds 32-block i of a BF16 matrix (rows of k contiguous values) to 4 bits:
// d = fp16(max |w| / 7), c = clamp(rint(w / d), -7, 7) + 8 (8 when d is 0); 8-value group g of the block is one
// 32-bit word whose byte j holds c[8g + j] | c[8g + j + 4] << 4.
__global__ void __launch_bounds__(256) q4_quantize_rows_kernel(const __nv_bfloat16* __restrict__ w, std::int64_t blocks,
                                                               uint4* __restrict__ codes, __half* __restrict__ scales) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= blocks) { return; }
    const __nv_bfloat16* src = w + i * 32;
    float v[32], m = 0.0F;
#pragma unroll
    for (int j = 0; j < 32; ++j) { v[j] = __bfloat162float(src[j]), m = fmaxf(m, fabsf(v[j])); }
    const __half dh = __float2half(m / 7.0F);
    const float d   = __half2float(dh);
    unsigned word[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        word[g] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lo = d > 0.0F ? max(-7, min(7, __float2int_rn(v[8 * g + j] / d))) + 8 : 8;
            const int hi = d > 0.0F ? max(-7, min(7, __float2int_rn(v[8 * g + j + 4] / d))) + 8 : 8;
            word[g] |= static_cast<unsigned>(lo | hi << 4) << (8 * j);
        }
    }
    codes[i]  = make_uint4(word[0], word[1], word[2], word[3]);
    scales[i] = dh;
}

// As dense_projection_a8_kernel over 4-bit rows: lane l takes the 32 values 32l of a 1024-value chunk (one 16-byte
// load, one scale); per column 8 dp4a over the codes (stored + 8), less 8 times the block's x sum.
template <int R, int S>
__global__ void __launch_bounds__(kA8Warps * 32)
dense_projection_a8q4_kernel(const std::int8_t* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xsum,
                             const uint4* __restrict__ w, const __half* __restrict__ scales, float* __restrict__ out, int n_rows, int k_cols,
                             int t_cols) {
    __shared__ float partial[kA8Warps][R][kA8Cols];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = warp / S, part = warp % S;
    const int n0 = (blockIdx.x * (kA8Warps / S) + group) * R, t0 = blockIdx.y * kA8Cols;
    const int cols = min(kA8Cols, t_cols - t0), kb = k_cols / 32;
    float acc[R][kA8Cols];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < kA8Cols; ++c) { acc[r][c] = 0.0F; }
    }
    std::int64_t row_block[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { row_block[r] = static_cast<std::int64_t>(min(n0 + r, n_rows - 1)) * kb; }
    const std::int8_t* xt = xq + static_cast<std::int64_t>(t0) * k_cols;
    const float* dt       = xd + static_cast<std::int64_t>(t0) * kb;
    const float* st       = xsum + static_cast<std::int64_t>(t0) * kb;
#pragma unroll 2
    for (int b = 32 * part + lane; b < kb; b += 32 * S) {
        uint4 wv[R];
        float wd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = __ldg(w + row_block[r] + b);
            wd[r] = __half2float(scales[row_block[r] + b]);
        }
#pragma unroll
        for (int c = 0; c < kA8Cols; ++c) {
            if (c < cols) {
                const int4* xp = reinterpret_cast<const int4*>(xt + static_cast<std::int64_t>(c) * k_cols + 32 * b);
                const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                const float d = __ldg(dt + c * kb + b), sx = __ldg(st + c * kb + b);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const unsigned m = 0x0F0F0F0FU;
                    int p = __dp4a(static_cast<int>(wv[r].x & m), x0.x, 0);
                    p     = __dp4a(static_cast<int>((wv[r].x >> 4) & m), x0.y, p);
                    p     = __dp4a(static_cast<int>(wv[r].y & m), x0.z, p);
                    p     = __dp4a(static_cast<int>((wv[r].y >> 4) & m), x0.w, p);
                    p     = __dp4a(static_cast<int>(wv[r].z & m), x1.x, p);
                    p     = __dp4a(static_cast<int>((wv[r].z >> 4) & m), x1.y, p);
                    p     = __dp4a(static_cast<int>(wv[r].w & m), x1.z, p);
                    p     = __dp4a(static_cast<int>((wv[r].w >> 4) & m), x1.w, p);
                    acc[r][c] = fmaf(wd[r], fmaf(d, static_cast<float>(p), -8.0F * sx), acc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < kA8Cols; ++c) {
            const float v = warp_sum(acc[r][c]);
            if (lane == 0) { partial[warp][r][c] = v; }
        }
    }
    __syncthreads();
    const int i = threadIdx.x;
    if (i < (kA8Warps / S) * R * kA8Cols) {
        const int g = i / (R * kA8Cols), r = (i / kA8Cols) % R, c = i % kA8Cols, n = (blockIdx.x * (kA8Warps / S) + g) * R + r;
        if (n < n_rows && c < cols) {
            float v = 0.0F;
#pragma unroll
            for (int q = 0; q < S; ++q) { v += partial[g * S + q][r][c]; }
            out[static_cast<std::int64_t>(t0 + c) * n_rows + n] = v;
        }
    }
}


// ---- candidate drafting ----
__global__ void markov_rows_kernel(const std::int8_t* __restrict__ codes, const float* __restrict__ scales, int v_rows, int r,
                                   std::int8_t* __restrict__ rc, float* __restrict__ rs) {
    const std::int64_t v = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int k = blockIdx.y; // r index
    if (v >= v_rows) { return; }
    rc[v * r + k] = codes[static_cast<std::int64_t>(k) * v_rows + v];
    if (k % 32 == 0) { rs[v * (r / 32) + k / 32] = scales[static_cast<std::int64_t>(k / 32) * v_rows + v]; }
}

// Orders (score, id) so a larger key is a larger score, then a lower id; -0 and +0 are one score. A NaN's key is 0,
// the "none" every real key beats (ids are below 2^31, so a real key's low word is never 0 either).
__device__ __forceinline__ std::uint64_t cand_key(float score, int id) {
    if (score != score) { return 0ULL; }
    if (score == 0.0F) { score = 0.0F; }
    std::uint32_t b = __float_as_uint(score);
    b = (b & 0x80000000U) ? ~b : (b | 0x80000000U);
    return (static_cast<std::uint64_t>(b) << 32) | (0xFFFFFFFFU - static_cast<std::uint32_t>(id));
}
__device__ __forceinline__ std::uint64_t warp_max_u64(std::uint64_t k) {
    for (int o = 16; o > 0; o >>= 1) {
        const std::uint64_t other = __shfl_xor_sync(0xFFFFFFFFU, k, o);
        k = other > k ? other : k;
    }
    return k;
}

// grid (tiles, n), 256 threads, 8 rows a thread: kPerTile rounds of a block max, each removing its winner (hb may be null).
template <int kPerTile>
__global__ void __launch_bounds__(256) tile_candidates_kernel(const float* __restrict__ base, const float* __restrict__ hb, int v_rows,
                                                               int valid, int* __restrict__ cand, int count) {
    constexpr int kPer = kCandidateTile / 256;
    __shared__ std::uint64_t warp_best[8];
    __shared__ std::uint64_t best;
    const int t = blockIdx.y, tile0 = blockIdx.x * kCandidateTile;
    std::uint64_t keys[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int v = tile0 + j * 256 + threadIdx.x;
        keys[j] = v < valid ? cand_key(base[static_cast<std::int64_t>(t) * v_rows + v] + (hb != nullptr ? hb[v] : 0.0F), v) : 0ULL;
    }
    for (int k = 0; k < kPerTile; ++k) {
        std::uint64_t m = 0;
#pragma unroll
        for (int j = 0; j < kPer; ++j) { m = keys[j] > m ? keys[j] : m; }
        m = warp_max_u64(m);
        if ((threadIdx.x & 31) == 0) { warp_best[threadIdx.x >> 5] = m; }
        __syncthreads();
        if (threadIdx.x < 32) {
            std::uint64_t w = threadIdx.x < 8 ? warp_best[threadIdx.x] : 0ULL;
            w = warp_max_u64(w);
            if (threadIdx.x == 0) { best = w; }
        }
        __syncthreads();
        const std::uint64_t b = best;
        __syncthreads();
        const int id = b == 0ULL ? -1 : static_cast<int>(0xFFFFFFFFU - static_cast<std::uint32_t>(b & 0xFFFFFFFFULL));
        if (threadIdx.x == 0) {
            int* col = cand + static_cast<std::int64_t>(t) * count + blockIdx.x * kPerTile;
            col[k] = id >= 0 ? id : (k > 0 ? col[k - 1] : tile0);
        }
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            if (keys[j] == b) { keys[j] = 0ULL; }
        }
    }
}

// grid ceil(count / 8), 256 threads: warp w scores candidate 8 * block + w (lane: 8 of R's codes a step), the block's
// best goes to work[0] by atomicMax, and the last block writes the winner's id to out and zeroes work.
__global__ void __launch_bounds__(256) candidate_pick_kernel(const float* __restrict__ base, const float* __restrict__ hb,
                                                              const std::int8_t* __restrict__ rc, const float* __restrict__ rs, int r,
                                                              const float* __restrict__ latent, const int* __restrict__ cand, int count,
                                                              float cap, float* __restrict__ scores, unsigned long long* work,
                                                              int* out, float* prob) {
    __shared__ std::uint64_t warp_best[8];
    __shared__ float red[8];
    __shared__ bool last;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, i = blockIdx.x * 8 + warp;
    std::uint64_t key = 0;
    if (i < count) {
        const int v = cand[i];
        const std::int8_t* row = rc + static_cast<std::int64_t>(v) * r;
        float acc = 0.0F;
        for (int k = lane * 8; k < r; k += 256) {
            const uint2 w = __ldg(reinterpret_cast<const uint2*>(row + k));
            const char4 a = *reinterpret_cast<const char4*>(&w.x), b = *reinterpret_cast<const char4*>(&w.y);
            float p = 0.0F;
            p = fmaf(static_cast<float>(a.x), latent[k + 0], p);
            p = fmaf(static_cast<float>(a.y), latent[k + 1], p);
            p = fmaf(static_cast<float>(a.z), latent[k + 2], p);
            p = fmaf(static_cast<float>(a.w), latent[k + 3], p);
            p = fmaf(static_cast<float>(b.x), latent[k + 4], p);
            p = fmaf(static_cast<float>(b.y), latent[k + 5], p);
            p = fmaf(static_cast<float>(b.z), latent[k + 6], p);
            p = fmaf(static_cast<float>(b.w), latent[k + 7], p);
            acc = fmaf(p, rs[static_cast<std::int64_t>(v) * (r / 32) + k / 32], acc);
        }
        for (int o = 16; o > 0; o >>= 1) { acc += __shfl_xor_sync(0xFFFFFFFFU, acc, o); }
        const float score = base[v] + hb[v] + acc;
        key = cand_key(score, v);
        if (lane == 0 && scores != nullptr) { scores[i] = score == score ? cap * tanhf(score / cap) : -INFINITY; }
    }
    __threadfence(); // the scores before this block counts itself done
    if (lane == 0) { warp_best[warp] = key; }
    __syncthreads();
    if (threadIdx.x == 0) {
        std::uint64_t m = 0;
        for (int w = 0; w < 8; ++w) { m = warp_best[w] > m ? warp_best[w] : m; }
        if (m != 0ULL) { atomicMax(&work[0], static_cast<unsigned long long>(m)); }
        __threadfence();
        last = atomicAdd(&work[1], 1ULL) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) { return; }
    __threadfence();
    // The last block: the winner, and (prob) its softmax probability over the candidates' capped logits.
    if (prob != nullptr && scores != nullptr) {
        float mx = -INFINITY;
        for (int k = threadIdx.x; k < count; k += blockDim.x) { mx = fmaxf(mx, __ldcg(scores + k)); }
        for (int o = 16; o > 0; o >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, o)); }
        if (lane == 0) { red[warp] = mx; }
        __syncthreads();
        mx = red[0];
        for (int w = 1; w < 8; ++w) { mx = fmaxf(mx, red[w]); }
        __syncthreads();
        float sum = 0.0F;
        // Each id once: a short tile repeats its last pick, so count a candidate only where it first appears in its run.
        for (int k = threadIdx.x; k < count; k += blockDim.x) {
            const bool repeat = k % kCandidatesPerTile != 0 && cand[k] == cand[k - 1];
            const float l = __ldcg(scores + k);
            if (!repeat && l > -INFINITY) { sum += __expf(l - mx); }
        }
        for (int o = 16; o > 0; o >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, o); }
        if (lane == 0) { red[warp] = sum; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.0F;
            for (int w = 0; w < 8; ++w) { total += red[w]; }
            *prob = total > 0.0F ? 1.0F / total : 0.0F;
        }
    }
    if (threadIdx.x == 0) {
        const std::uint64_t m = atomicAdd(&work[0], 0ULL);
        *out = m == 0ULL ? cand[0] : static_cast<int>(0xFFFFFFFFU - static_cast<std::uint32_t>(m & 0xFFFFFFFFULL));
        work[0] = 0ULL;
        work[1] = 0ULL;
    }
}

} // namespace

void dense_projection_fp32(const Tensor& x, const DenseMatrix& w, const Tensor* bias, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dense_projection_fp32";
    const Columns xc = columns(x, op, "x"), oc = columns(out, op, "out", true);
    require(w.data != nullptr && w.rows > 0 && w.cols > 0 && w.cols % 32 == 0, op, "W must be a non-empty matrix of 32-value blocks");
    require(w.format == QType::GGML_Q8_0 || w.format == QType::BF16 || w.format == QType::Q8_G32_FP16, op,
            "W must be Q8_0, split Q8_0 or BF16");
    if (w.format == QType::Q8_G32_FP16) {
        require(w.cols % 128 == 0 && w.scales != nullptr && reinterpret_cast<std::uintptr_t>(w.data) % 16 == 0, op,
                "split Q8_0 needs cols a multiple of 128, scales and 16-byte aligned values");
    }
    require(xc.rows == w.cols && oc.rows == w.rows && oc.cols == xc.cols, op, "shapes differ");
    if (bias != nullptr) { require(columns(*bias, op, "bias", true).rows == w.rows && bias->ne[1] == 1, op, "bias must be [N]"); }
    const dim3 grid((w.rows + kProjWarps * kProjRows - 1) / (kProjWarps * kProjRows), (xc.cols + kProjCols - 1) / kProjCols);
    require(grid.y <= 65535, op, "too many columns");
    const auto* xp = static_cast<const float*>(x.data);
    const auto* wp = static_cast<const std::uint8_t*>(w.data);
    const auto* bp = bias ? static_cast<const float*>(bias->data) : nullptr;
    auto* op_out   = static_cast<float*>(out.data);
    if (w.format == QType::Q8_G32_FP16) {
        dense_projection_split_kernel<<<grid, kProjWarps * 32, 0, stream>>>(xp, xc.stride, static_cast<const std::int8_t*>(w.data),
                                                                            static_cast<const __half*>(w.scales), bp, op_out, w.rows,
                                                                            w.cols, xc.cols);
    } else if (w.format == QType::GGML_Q8_0) {
        dense_projection_kernel<true><<<grid, kProjWarps * 32, 0, stream>>>(xp, xc.stride, wp, bp, op_out, w.rows, w.cols, xc.cols);
    } else {
        dense_projection_kernel<false><<<grid, kProjWarps * 32, 0, stream>>>(xp, xc.stride, wp, bp, op_out, w.rows, w.cols, xc.cols);
    }
    check_launch(op);
}

std::size_t a8_columns_bytes(std::int32_t k, std::int32_t t) noexcept {
    const std::size_t codes = (static_cast<std::size_t>(k) * t + 255) / 256 * 256;
    return codes + static_cast<std::size_t>(k / 32) * t * 8;
}

A8Columns a8_quantize_fp32(const Tensor& x, void* storage, std::size_t storage_bytes, cudaStream_t stream) {
    constexpr const char* op = "a8_quantize_fp32";
    const Columns xc = columns(x, op, "x");
    require(xc.rows > 0 && xc.rows % 128 == 0 && xc.cols > 0 && xc.cols <= 65535, op, "x must be [K, T], K a multiple of 128");
    require(storage != nullptr && storage_bytes >= a8_columns_bytes(xc.rows, xc.cols) && reinterpret_cast<std::uintptr_t>(storage) % 256 == 0,
            op, "storage must hold a8_columns_bytes(K, T), 256-byte aligned");
    auto* scales = reinterpret_cast<float*>(static_cast<std::byte*>(storage) + (static_cast<std::size_t>(xc.rows) * xc.cols + 255) / 256 * 256);
    auto* sums   = scales + static_cast<std::size_t>(xc.rows / 32) * xc.cols;
    A8Columns a{static_cast<std::int8_t*>(storage), scales, sums, xc.rows, xc.cols};
    a8_quantize_kernel<<<dim3((xc.rows + 255) / 256, xc.cols), 256, 0, stream>>>(static_cast<const float*>(x.data), xc.stride,
                                                                               static_cast<std::int8_t*>(storage), scales, sums, xc.rows);
    check_launch(op);
    return a;
}

void dense_projection_a8_fp32(const A8Columns& x, const DenseMatrix& w, const Tensor* bias, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dense_projection_a8_fp32";
    const Columns oc = columns(out, op, "out", true);
    require(w.format == QType::Q8_G32_FP16 && w.data != nullptr && w.scales != nullptr && w.rows > 0 && w.cols > 0 && w.cols % 128 == 0 &&
                reinterpret_cast<std::uintptr_t>(w.data) % 16 == 0,
            op, "W must be split Q8_0 with cols a multiple of 128 and 16-byte aligned values");
    require(x.codes != nullptr && x.scales != nullptr && x.k == w.cols && oc.rows == w.rows && oc.cols == x.t, op, "shapes differ");
    if (bias != nullptr) { require(columns(*bias, op, "bias", true).rows == w.rows && bias->ne[1] == 1, op, "bias must be [N]"); }
    const int k = w.cols, t = x.t;
    const std::int8_t* xq = x.codes;
    const float* xd       = x.scales;
    const auto* wp = static_cast<const std::int8_t*>(w.data);
    const auto* sp = static_cast<const __half*>(w.scales);
    const auto* bp = bias ? static_cast<const float*>(bias->data) : nullptr;
    auto* o        = static_cast<float*>(out.data);
    const int ty   = (t + kA8Cols - 1) / kA8Cols;
    // R rows a warp group, S warps splitting K: R = 2 from 2048 rows, S the least of 1, 2, 4, 8 that gives 480 or more
    // blocks (the V100's 80 SMs several times over) while each warp keeps a 512-value chunk.
    const int r_rows = w.rows >= 2048 ? 2 : 1;
    int split = 1;
    while (split < 8 && static_cast<std::int64_t>(w.rows) * split / (kA8Warps * r_rows) < 480 && k / 512 >= 2 * split) { split *= 2; }
    const auto launch = [&](auto kernel, int rows_per_block) {
        kernel<<<dim3((w.rows + rows_per_block - 1) / rows_per_block, ty), kA8Warps * 32, 0, stream>>>(xq, xd, wp, sp, bp, o, w.rows, k, t);
    };
    if (r_rows == 2) {
        if (split == 1) { launch(dense_projection_a8_kernel<2, 1>, 16); }
        else if (split == 2) { launch(dense_projection_a8_kernel<2, 2>, 8); }
        else if (split == 4) { launch(dense_projection_a8_kernel<2, 4>, 4); }
        else { launch(dense_projection_a8_kernel<2, 8>, 2); }
    } else {
        if (split == 1) { launch(dense_projection_a8_kernel<1, 1>, 8); }
        else if (split == 2) { launch(dense_projection_a8_kernel<1, 2>, 4); }
        else if (split == 4) { launch(dense_projection_a8_kernel<1, 4>, 2); }
        else { launch(dense_projection_a8_kernel<1, 8>, 1); }
    }
    check_launch(op);
}

void quantize_q4_rows(const Tensor& w, void* codes, void* scales, cudaStream_t stream) {
    constexpr const char* op = "quantize_q4_rows";
    require(w.data != nullptr && w.dtype == DType::BF16 && w.is_contiguous() && w.ne[0] % 32 == 0 && w.ne[2] == 1 && w.ne[3] == 1, op,
            "w must be contiguous BF16 [K, N], K a multiple of 32");
    require(codes != nullptr && scales != nullptr && reinterpret_cast<std::uintptr_t>(codes) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(scales) % 2 == 0,
            op, "codes 16-byte and scales 2-byte aligned");
    const std::int64_t blocks = static_cast<std::int64_t>(w.ne[0] / 32) * w.ne[1];
    q4_quantize_rows_kernel<<<static_cast<unsigned>((blocks + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w.data), blocks, static_cast<uint4*>(codes), static_cast<__half*>(scales));
    check_launch(op);
}

void dense_projection_a8q4_fp32(const A8Columns& x, const Q4Matrix& w, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dense_projection_a8q4_fp32";
    const Columns oc = columns(out, op, "out", true);
    require(w.codes != nullptr && w.scales != nullptr && w.rows > 0 && w.cols > 0 && w.cols % 32 == 0 &&
                reinterpret_cast<std::uintptr_t>(w.codes) % 16 == 0,
            op, "W must be 4-bit rows (quantize_q4_rows), cols a multiple of 32, 16-byte aligned codes");
    require(x.codes != nullptr && x.scales != nullptr && x.sums != nullptr && x.k == w.cols && oc.rows == w.rows && oc.cols == x.t, op,
            "shapes differ");
    const int ty = (x.t + kA8Cols - 1) / kA8Cols;
    const auto* wp = static_cast<const uint4*>(w.codes);
    const auto* sp = static_cast<const __half*>(w.scales);
    auto* o        = static_cast<float*>(out.data);
    dense_projection_a8q4_kernel<4, 1><<<dim3((w.rows + 31) / 32, ty), kA8Warps * 32, 0, stream>>>(x.codes, x.scales, x.sums, wp, sp, o, w.rows,
                                                                                                   w.cols, x.t);
    check_launch(op);
}

void split_q8_0(const void* blocks, std::int32_t rows, std::int32_t cols, void* values, void* scales, cudaStream_t stream) {
    constexpr const char* op = "split_q8_0";
    require(blocks != nullptr && values != nullptr && scales != nullptr && rows > 0 && cols > 0 && cols % 128 == 0, op,
            "rows > 0 and cols a multiple of 128, with blocks, values and scales");
    require(reinterpret_cast<std::uintptr_t>(values) % 16 == 0 && reinterpret_cast<std::uintptr_t>(scales) % 16 == 0, op,
            "values and scales must be 16-byte aligned");
    const int per_row = cols / 32;
    split_q8_0_kernel<<<dim3(rows, (per_row + 31) / 32), 32, 0, stream>>>(static_cast<const std::uint8_t*>(blocks), cols,
                                                                         static_cast<std::int8_t*>(values), static_cast<__half*>(scales));
    check_launch(op);
}

void head_rmsnorm_rope_fp32(Tensor& x, int head_dim, const Tensor& weight, float eps, bool rope, std::int64_t start, float theta,
                            cudaStream_t stream, const Tensor* table) {
    constexpr const char* op = "head_rmsnorm_rope_fp32";
    const Columns xc = columns(x, op, "x", true);
    require(head_dim > 0 && head_dim % 64 == 0 && head_dim <= 1024 && xc.rows % head_dim == 0, op, "bad head geometry");
    require(columns(weight, op, "weight", true).rows == head_dim, op, "weight must be [D]");
    require(eps > 0 && (!rope || (theta > 0 && std::isfinite(theta))) && start >= 0, op, "bad eps, theta or start");
    const dim3 grid(xc.rows / head_dim, xc.cols);
    auto* data = static_cast<float*>(x.data);
    const auto* gain = static_cast<const float*>(weight.data);
    if (table) {
        const Columns tc = columns(*table, op, "rope_table", true);
        require(rope && tc.rows == head_dim && tc.cols == xc.cols, op, "rope table must match [D, T]");
        head_rmsnorm_rope_kernel<true><<<grid, head_dim / 2, 0, stream>>>(
            data, head_dim, gain, eps, true, 0, 0.0, static_cast<const float*>(table->data));
    } else {
        head_rmsnorm_rope_kernel<false><<<grid, head_dim / 2, 0, stream>>>(
            data, head_dim, gain, eps, rope, start, std::log(static_cast<double>(theta)), nullptr);
    }
    check_launch(op);
}

void dspark_rope_table_fp32(Tensor& table, std::int64_t start, float theta, cudaStream_t stream,
                            const std::int64_t* device_start) {
    constexpr const char* op = "dspark_rope_table_fp32";
    const Columns t = columns(table, op, "table", true);
    require(t.rows > 0 && t.rows % 64 == 0 && t.rows <= 1024, op, "bad head geometry");
    require(start >= 0 && theta > 0 && std::isfinite(theta), op, "bad theta or start");
    rope_table_kernel<<<t.cols, t.rows / 2, 0, stream>>>(
        static_cast<float*>(table.data), t.rows, start, std::log(static_cast<double>(theta)), device_start);
    check_launch(op);
}

void silu_mul_fp32(const Tensor& gate, const Tensor& up, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "silu_mul_fp32";
    const Columns g = columns(gate, op, "gate", true), u = columns(up, op, "up", true), o = columns(out, op, "out", true);
    require(g.rows == u.rows && g.cols == u.cols && g.rows == o.rows && g.cols == o.cols, op, "shapes differ");
    const std::int64_t n = static_cast<std::int64_t>(g.rows) * g.cols;
    silu_mul_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(static_cast<const float*>(gate.data),
                                                                               static_cast<const float*>(up.data),
                                                                               static_cast<float*>(out.data), n);
    check_launch(op);
}

void dspark_fuse_taps_fp32(std::span<const Tensor* const> taps, const Tensor& fuse, int row, const Tensor& norm, float eps, Tensor& out,
                           cudaStream_t stream) {
    constexpr const char* op = "dspark_fuse_taps_fp32";
    require(!taps.empty() && taps.size() <= kMaxTaps, op, "1 to 8 taps");
    const Columns oc = columns(out, op, "out", true), fc = columns(fuse, op, "fuse", true);
    require(fc.rows == static_cast<std::int32_t>(taps.size()) && row >= 0 && row < fc.cols, op, "fuse must be [rows, n_taps]");
    require(columns(norm, op, "norm", true).rows == oc.rows && eps > 0, op, "norm must be [H]");
    TapArgs a{};
    a.n = static_cast<int>(taps.size());
    for (int i = 0; i < a.n; ++i) {
        const Columns tc = columns(*taps[i], op, "tap");
        require(tc.rows == oc.rows && tc.cols == oc.cols, op, "a tap differs from out");
        a.tap[i]    = static_cast<const float*>(taps[i]->data);
        a.stride[i] = tc.stride;
    }
    fuse_taps_kernel<<<oc.cols, 256, 0, stream>>>(a, static_cast<const float*>(fuse.data) + static_cast<std::int64_t>(row) * fc.rows,
                                                 static_cast<const float*>(norm.data), eps, static_cast<float*>(out.data), oc.rows);
    check_launch(op);
}

std::size_t dspark_block_attention_workspace_bytes(const DSparkAttentionShape& s, int w) {
    return static_cast<std::size_t>(std::max(w, 0)) * std::max(s.heads, 0) * kDSparkAttentionMaxSplits * (kAttnD + 2) * 4;
}

void dspark_block_attention_fp32(const Tensor& q, const Tensor& k_ring, const Tensor& v_ring, const Tensor& k_block, const Tensor& v_block,
                                 std::int64_t anchor, const DSparkAttentionShape& s, Tensor& out, const Tensor& workspace,
                                 cudaStream_t stream) {
    constexpr const char* op = "dspark_block_attention_fp32";
    require(s.head_dim == kAttnD && s.kv_heads > 0 && s.heads % s.kv_heads == 0 && s.window >= 0 && anchor >= 0, op, "bad shape");
    const Columns qc = columns(q, op, "q", true), oc = columns(out, op, "out", true);
    const bool fp16 = k_ring.dtype == DType::FP16;
    require(v_ring.dtype == k_ring.dtype, op, "the rings must share a dtype");
    const Columns kr = ring_columns(k_ring, op, "k_ring"), vr = ring_columns(v_ring, op, "v_ring");
    const Columns kb = columns(k_block, op, "k_block", true), vb = columns(v_block, op, "v_block", true);
    const int kv = s.kv_heads * s.head_dim;
    require(qc.rows == s.heads * s.head_dim && oc.rows == qc.rows && oc.cols == qc.cols, op, "q and out must be [D * heads, W]");
    require(kr.rows == kv && vr.rows == kv && kr.cols == vr.cols, op, "the rings must be [D * kv_heads, capacity]");
    require(kb.rows == kv && vb.rows == kv && kb.cols == qc.cols && vb.cols == qc.cols, op, "the block keys must be [D * kv_heads, W]");
    require(s.first >= 0 && s.first <= anchor, op, "first must be in [0, anchor]");
    const std::int64_t lo = std::max<std::int64_t>(s.first, s.window > 0 ? anchor - s.window : 0);
    const std::int64_t n_ctx = anchor - lo;
    require(n_ctx <= kr.cols, op, "the visible context exceeds the ring");
    require(n_ctx + qc.cols <= INT32_MAX, op, "too many keys");
    require(workspace.data != nullptr && workspace.dtype == DType::FP32 && workspace.is_contiguous() &&
                workspace.bytes() >= dspark_block_attention_workspace_bytes(s, static_cast<int>(qc.cols)),
            op, "workspace must be contiguous FP32 storage of dspark_block_attention_workspace_bytes");
    BlockAttentionArgs a{};
    a.q = static_cast<const float*>(q.data);
    a.k_ring = k_ring.data, a.v_ring = v_ring.data;
    a.k_block = static_cast<const float*>(k_block.data), a.v_block = static_cast<const float*>(v_block.data);
    a.lo_slot = static_cast<int>(lo % kr.cols), a.capacity = static_cast<int>(kr.cols);
    a.n_ctx = static_cast<int>(n_ctx), a.w = static_cast<int>(qc.cols);
    a.group = s.heads / s.kv_heads, a.heads = s.heads, a.kv = kv;
    a.context = s.device_context;
    a.causal = s.causal;
    a.scale = 1.0F / std::sqrt(static_cast<float>(s.head_dim));
    a.out = static_cast<float*>(out.data), a.parts = static_cast<float*>(workspace.data);
    plan_attention_runs(a);
    int splits = a.splits;
    if (a.context) {
        require(s.captured_context_limit >= n_ctx && s.captured_context_limit <= kr.cols &&
                    s.captured_context_limit <= INT32_MAX - qc.cols,
                op, "bad captured context limit");
        splits = std::min(kDSparkAttentionMaxSplits, attention_tiles(s.captured_context_limit + qc.cols));
    }
    const int query_tiles = (a.group * a.w + kAttnQueries - 1) / kAttnQueries;
    if (fp16) {
        block_attention_kernel<true><<<dim3(s.kv_heads, query_tiles, splits), kAttnThreads, 0, stream>>>(a);
    } else {
        block_attention_kernel<false><<<dim3(s.kv_heads, query_tiles, splits), kAttnThreads, 0, stream>>>(a);
    }
    check_launch(op);
    if (splits > 1) {
        block_attention_combine_kernel<<<dim3(s.heads, a.w), kAttnD, 0, stream>>>(a);
        check_launch(op);
    }
}

void dspark_ring_write(const Tensor& src, Tensor& ring, std::int64_t position, cudaStream_t stream) {
    constexpr const char* op = "dspark_ring_write";
    const Columns sc = columns(src, op, "src", true), rc = ring_columns(ring, op, "ring");
    require(sc.rows == rc.rows && sc.cols <= rc.cols && position >= 0, op, "src must be [rows, n <= capacity] of the ring's rows");
    const dim3 grid((sc.rows + 255) / 256, sc.cols);
    if (ring.dtype == DType::FP16) {
        ring_write_kernel<true><<<grid, 256, 0, stream>>>(static_cast<const float*>(src.data), ring.data, sc.rows, rc.cols, position);
    } else {
        ring_write_kernel<false><<<grid, 256, 0, stream>>>(static_cast<const float*>(src.data), ring.data, sc.rows, rc.cols, position);
    }
    check_launch(op);
}

void dspark_markov_update_fp32(const Tensor& joint, Tensor& state, Tensor& latent, cudaStream_t stream) {
    constexpr const char* op = "dspark_markov_update_fp32";
    const Columns j = columns(joint, op, "joint", true), s = columns(state, op, "state", true), l = columns(latent, op, "latent", true);
    require(j.cols == 1 && s.cols == 1 && l.cols == 1 && j.rows == 3 * s.rows && l.rows == s.rows, op, "joint [3R], state and latent [R]");
    markov_update_kernel<<<(s.rows + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(joint.data), static_cast<float*>(state.data),
                                                                  static_cast<float*>(latent.data), s.rows);
    check_launch(op);
}

void dspark_markov_logits_fp32(const Tensor& base, const Tensor& hb, const Tensor& pt, const Tensor& latent, float cap, Tensor& logits,
                               cudaStream_t stream) {
    constexpr const char* op = "dspark_markov_logits_fp32";
    const Columns b = columns(base, op, "base", true), h = columns(hb, op, "hb", true), p = columns(pt, op, "pt", true);
    const Columns l = columns(latent, op, "latent", true), o = columns(logits, op, "logits", true);
    require(b.cols == 1 && h.cols == 1 && l.cols == 1 && o.cols == 1, op, "vectors");
    require(h.rows == b.rows && o.rows == b.rows && p.rows == b.rows && p.cols == l.rows && cap > 0, op, "shapes differ");
    markov_logits_kernel<<<(b.rows + 255) / 256, 256, static_cast<std::size_t>(l.rows) * 4, stream>>>(
        static_cast<const float*>(base.data), static_cast<const float*>(hb.data), static_cast<const float*>(pt.data),
        static_cast<const float*>(latent.data), l.rows, b.rows, cap, static_cast<float*>(logits.data));
    check_launch(op);
}

std::size_t markov_head_code_bytes(MarkovForm form, std::int32_t v, std::int32_t r) noexcept {
    const std::size_t n = static_cast<std::size_t>(v) * r;
    return form == MarkovForm::BF16 ? 2 * n : form == MarkovForm::Q8 ? n : n / 2;
}

std::size_t markov_head_scale_bytes(MarkovForm form, std::int32_t v, std::int32_t r) noexcept {
    return form == MarkovForm::BF16 ? 0 : static_cast<std::size_t>(v) * (r / 32) * 4;
}

namespace {

// The whole descriptor: a known form, V a positive multiple of 8, R a positive multiple of 32 up to 1024, codes
// 8-byte aligned, and (Q8, Q4) 4-byte aligned scales.
void check_head(const MarkovHead& head, const char* op) {
    require(head.form == MarkovForm::BF16 || head.form == MarkovForm::Q8 || head.form == MarkovForm::Q4, op, "unknown MarkovForm");
    require(head.v > 0 && head.v % 8 == 0 && head.r > 0 && head.r % 32 == 0 && head.r <= 1024, op,
            "V must be a positive multiple of 8 and R a multiple of 32 up to 1024");
    require(head.codes != nullptr && reinterpret_cast<std::uintptr_t>(head.codes) % 8 == 0, op, "codes must be non-null and 8-byte aligned");
    require(head.form == MarkovForm::BF16 || (head.scales != nullptr && reinterpret_cast<std::uintptr_t>(head.scales) % 4 == 0), op,
            "Q8 and Q4 need non-null, 4-byte aligned scales");
}

bool overlaps(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return a_bytes > 0 && b_bytes > 0 && x < y + b_bytes && y < x + a_bytes;
}

} // namespace

void dspark_markov_quantize(const Tensor& pt, const MarkovHead& head, cudaStream_t stream) {
    constexpr const char* op = "dspark_markov_quantize";
    const Columns p = columns(pt, op, "pt", true);
    check_head(head, op);
    require(p.rows == head.v && p.cols == head.r, op, "pt must be [V, R]");
    const std::size_t pt_bytes = static_cast<std::size_t>(head.v) * head.r * 4;
    require(!overlaps(head.codes, markov_head_code_bytes(head.form, head.v, head.r), pt.data, pt_bytes) &&
                !overlaps(head.scales, markov_head_scale_bytes(head.form, head.v, head.r), pt.data, pt_bytes) &&
                !overlaps(head.codes, markov_head_code_bytes(head.form, head.v, head.r), head.scales,
                          markov_head_scale_bytes(head.form, head.v, head.r)),
            op, "codes, scales and pt must not overlap");
    markov_head_quantize_kernel<<<dim3((head.v + 255) / 256, head.r / 32), 256, 0, stream>>>(static_cast<const float*>(pt.data), head.form,
                                                                                   const_cast<void*>(head.codes), const_cast<float*>(head.scales), head.v);
    check_launch(op);
}

void dspark_markov_logits(const Tensor& base, const Tensor& hb, const MarkovHead& head, const Tensor& latent, float cap, Tensor& logits,
                          cudaStream_t stream) {
    constexpr const char* op = "dspark_markov_logits";
    const Columns b = columns(base, op, "base", true), h = columns(hb, op, "hb", true), l = columns(latent, op, "latent", true);
    const Columns o = columns(logits, op, "logits", true);
    require(b.cols == 1 && h.cols == 1 && l.cols == 1 && o.cols == 1, op, "vectors");
    check_head(head, op);
    require(h.rows == b.rows && o.rows == b.rows && head.v == b.rows && head.r == l.rows && cap > 0, op, "shapes differ");
    // logits may be base (in place); it must not overlap the other inputs.
    const std::size_t out_bytes = static_cast<std::size_t>(o.rows) * 4;
    require(!overlaps(logits.data, out_bytes, hb.data, out_bytes) && !overlaps(logits.data, out_bytes, latent.data, static_cast<std::size_t>(l.rows) * 4) &&
                !overlaps(logits.data, out_bytes, head.codes, markov_head_code_bytes(head.form, head.v, head.r)) &&
                !overlaps(logits.data, out_bytes, head.scales, markov_head_scale_bytes(head.form, head.v, head.r)) &&
                (logits.data == base.data || !overlaps(logits.data, out_bytes, base.data, out_bytes)),
            op, "logits may be base but must not overlap hb, latent or the head");
    const int per = head.form == MarkovForm::Q4 ? 8 : 4, threads = (head.v / per + 255) / 256;
    const auto* bp = static_cast<const float*>(base.data);
    const auto* hp = static_cast<const float*>(hb.data);
    const auto* lp = static_cast<const float*>(latent.data);
    auto* op_out   = static_cast<float*>(logits.data);
    switch (head.form) {
    case MarkovForm::BF16:
        markov_head_logits_kernel<MarkovForm::BF16><<<threads, 256, 0, stream>>>(bp, hp, head.codes, head.scales, lp, head.r, head.v, cap, op_out);
        break;
    case MarkovForm::Q8:
        markov_head_logits_kernel<MarkovForm::Q8><<<threads, 256, 0, stream>>>(bp, hp, head.codes, head.scales, lp, head.r, head.v, cap, op_out);
        break;
    case MarkovForm::Q4:
        markov_head_logits_kernel<MarkovForm::Q4><<<threads, 256, 0, stream>>>(bp, hp, head.codes, head.scales, lp, head.r, head.v, cap, op_out);
        break;
    }
    check_launch(op);
}

void argmax_fp32(const Tensor& logits, std::int32_t valid_rows, Tensor& out, cudaStream_t stream, std::int32_t non_finite) {
    constexpr const char* op = "argmax_fp32";
    const Columns c = columns(logits, op, "logits");
    require(valid_rows >= 1 && valid_rows <= c.rows, op, "bad valid_rows");
    require(out.dtype == DType::I32 && out.numel() == c.cols && out.data != nullptr, op, "out must be I32 [T]");
    argmax_kernel<<<c.cols, 1024, 0, stream>>>(static_cast<const float*>(logits.data), c.stride, valid_rows, non_finite, static_cast<int*>(out.data));
    check_launch(op);
}

void dspark_draft_pick(const Tensor& logits, std::int32_t valid_rows, const DraftPick& pick, const double* canonical, Tensor& id,
                       Tensor& prob, cudaStream_t stream) {
    constexpr const char* op = "dspark_draft_pick";
    const Columns c = columns(logits, op, "logits", true);
    require(c.cols == 1 && valid_rows >= 1 && valid_rows <= c.rows, op, "logits must be one column of at least valid_rows");
    require(id.dtype == DType::I32 && id.numel() == 1 && id.data != nullptr, op, "id must be I32 [1]");
    require(prob.dtype == DType::FP32 && prob.numel() == 1 && prob.data != nullptr, op, "prob must be FP32 [1]");
    require(pick.temperature <= 0.0F || canonical != nullptr, op, "a sampled pick needs its uniform");
    draft_pick_kernel<<<1, kDraftPickCandidates, 0, stream>>>(static_cast<const float*>(logits.data), valid_rows, pick, canonical,
                                                              static_cast<int*>(id.data), static_cast<float*>(prob.data));
    check_launch(op);
}


void markov_rows_from_q8(const MarkovHead& head, std::int8_t* rows_codes, float* rows_scales, cudaStream_t stream) {
    constexpr const char* op = "markov_rows_from_q8";
    check_head(head, op);
    require(head.form == MarkovForm::Q8 && rows_codes != nullptr && rows_scales != nullptr && head.r % 8 == 0, op, "a Q8 head");
    markov_rows_kernel<<<dim3((head.v + 255) / 256, head.r), 256, 0, stream>>>(static_cast<const std::int8_t*>(head.codes), head.scales,
                                                                                head.v, head.r, rows_codes, rows_scales);
    check_launch(op);
}

void dspark_tile_candidates(const Tensor& base, const Tensor& hb, std::int32_t valid, Tensor& cand, cudaStream_t stream) {
    tile_top_candidates(base, &hb, valid, kCandidatesPerTile, cand, stream);
}

void tile_top_candidates(const Tensor& base, const Tensor* hb, std::int32_t valid, std::int32_t per_tile, Tensor& cand, cudaStream_t stream) {
    constexpr const char* op = "tile_top_candidates";
    const Columns b = columns(base, op, "base", true);
    if (hb != nullptr) {
        const Columns h = columns(*hb, op, "hb", true);
        require(h.cols == 1 && h.rows == b.rows, op, "hb [V]");
    }
    require(valid > 0 && valid <= b.rows && cand.dtype == DType::I32 && cand.is_contiguous(), op, "shapes");
    require(per_tile == 8 || per_tile == 16, op, "per_tile is 8 or 16");
    const int tiles = (valid + kCandidateTile - 1) / kCandidateTile, count = tiles * per_tile;
    require(cand.ne[0] == count && cand.ne[1] == b.cols, op, "cand [tiles * per_tile, n]");
    const float* bias = hb != nullptr ? static_cast<const float*>(hb->data) : nullptr;
    auto* out         = static_cast<int*>(cand.data);
    if (per_tile == 8) {
        tile_candidates_kernel<8><<<dim3(tiles, b.cols), 256, 0, stream>>>(static_cast<const float*>(base.data), bias, b.rows, valid, out, count);
    } else {
        tile_candidates_kernel<16><<<dim3(tiles, b.cols), 256, 0, stream>>>(static_cast<const float*>(base.data), bias, b.rows, valid, out, count);
    }
    check_launch(op);
}

void dspark_candidate_pick(const Tensor& base, const Tensor& hb, const std::int8_t* rows_codes, const float* rows_scales, std::int32_t r,
                           const Tensor& latent, const std::int32_t* cand, std::int32_t count, float cap, float* scores,
                           std::uint64_t* work, std::int32_t* out, float* prob, cudaStream_t stream) {
    constexpr const char* op = "dspark_candidate_pick";
    const Columns b = columns(base, op, "base", true), h = columns(hb, op, "hb", true), l = columns(latent, op, "latent", true);
    require(b.cols == 1 && h.rows == b.rows && l.rows == r && r % 256 == 0 && count > 0 && cand != nullptr && work != nullptr && out != nullptr &&
                cap > 0 && (prob == nullptr || scores != nullptr),
            op, "shapes");
    candidate_pick_kernel<<<(count + 7) / 8, 256, 0, stream>>>(static_cast<const float*>(base.data), static_cast<const float*>(hb.data), rows_codes,
                                                               rows_scales, r, static_cast<const float*>(latent.data), cand, count,
                                                               cap, scores, reinterpret_cast<unsigned long long*>(work), out, prob);
    check_launch(op);
}


// DFlash2 (include/ninfer/ops/dspark_fp32.h, "DFlash2").
namespace {

// base FP32 [H, 4] (side s, tap k: column 2s + k); delta [4G, W] (row (s * 2 + k) * G + g).
__global__ void dflash2_conv_kernel(const float* __restrict__ x, std::int64_t x_stride, const float* __restrict__ base,
                                    const float* __restrict__ delta, int h_size, int group, int side, float* __restrict__ out,
                                    std::int64_t out_stride, bool accumulate) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (h >= h_size) { return; }
    const int groups = h_size / group, g = h / group;
    const float* d = delta + static_cast<std::int64_t>(t) * 4 * groups + side * 2 * groups;
    float v = (base[side * 2 * h_size + h] + d[g]) * x[t * x_stride + h];
    if (t > 0) { v = fmaf(base[side * 2 * h_size + h_size + h] + d[groups + g], x[(t - 1) * x_stride + h], v); }
    float* o = out + t * out_stride + h;
    *o = accumulate ? *o + v : v;
}

// grid n, 256 threads: column t's top kDFlash2TopK of the tile candidates by logits (lowest id among equals).
__global__ void __launch_bounds__(256) dflash2_top_kernel(const int* __restrict__ cand, int count, const float* __restrict__ logits, int v_rows,
                                                          int* __restrict__ ids, float* __restrict__ scores) {
    constexpr int kMax = 8; // count <= 2048
    __shared__ std::uint64_t warp_best[8];
    __shared__ std::uint64_t best;
    const int t = blockIdx.x;
    std::uint64_t keys[kMax];
#pragma unroll
    for (int j = 0; j < kMax; ++j) {
        const int i = j * 256 + threadIdx.x;
        const int v = i < count ? cand[static_cast<std::int64_t>(t) * count + i] : -1;
        keys[j] = v >= 0 ? cand_key(logits[static_cast<std::int64_t>(t) * v_rows + v], v) : 0ULL;
    }
    for (int k = 0; k < kDFlash2TopK; ++k) {
        std::uint64_t m = 0;
#pragma unroll
        for (int j = 0; j < kMax; ++j) { m = keys[j] > m ? keys[j] : m; }
        m = warp_max_u64(m);
        if ((threadIdx.x & 31) == 0) { warp_best[threadIdx.x >> 5] = m; }
        __syncthreads();
        if (threadIdx.x < 32) {
            std::uint64_t w = threadIdx.x < 8 ? warp_best[threadIdx.x] : 0ULL;
            w = warp_max_u64(w);
            if (threadIdx.x == 0) { best = w; }
        }
        __syncthreads();
        const std::uint64_t b = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            int* col = ids + t * kDFlash2TopK;
            float* sc = scores + t * kDFlash2TopK;
            if (b != 0ULL) {
                col[k] = static_cast<int>(0xFFFFFFFFU - static_cast<std::uint32_t>(b & 0xFFFFFFFFULL));
                sc[k]  = logits[static_cast<std::int64_t>(t) * v_rows + col[k]];
            } else { // fewer distinct finite candidates than kDFlash2TopK: repeat the last (never preferred: rank order)
                col[k] = k > 0 ? col[k - 1] : cand[static_cast<std::int64_t>(t) * count];
                sc[k]  = k > 0 ? sc[k - 1] : -INFINITY;
            }
        }
#pragma unroll
        for (int j = 0; j < kMax; ++j) {
            if (keys[j] == b) { keys[j] = 0ULL; }
        }
    }
}

__device__ __forceinline__ float bf16_word(std::uint16_t w) { return __uint_as_float(static_cast<std::uint32_t>(w) << 16); }

// One block of 256 threads (thread r holds rank r): the drafts in order, each from its column's 16 candidates.
__global__ void __launch_bounds__(256) dflash2_select_kernel(const int* __restrict__ ids, const float* __restrict__ scores,
                                                             const float* __restrict__ g, const std::uint16_t* __restrict__ pred,
                                                             const std::uint16_t* __restrict__ succ, int n, float cap, DraftPick pick,
                                                             const double* __restrict__ canonical, int* __restrict__ tokens,
                                                             float* __restrict__ probs) {
    constexpr int R = kDFlash2Rank, K = kDFlash2TopK;
    __shared__ float s[R];
    __shared__ float e[K];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = 0; i < n; ++i) {
        const int prev = tokens[i];
        s[threadIdx.x] = bf16_word(pred[static_cast<std::int64_t>(prev) * R + threadIdx.x]) * g[i * R + threadIdx.x];
        __syncthreads();
        for (int c = warp; c < K; c += 8) {
            const int id = ids[i * K + c];
            const uint4 w = __ldg(reinterpret_cast<const uint4*>(succ + static_cast<std::int64_t>(id) * R + lane * 8));
            const std::uint32_t words[4] = {w.x, w.y, w.z, w.w};
            float acc = 0.0F;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc = fmaf(s[lane * 8 + 2 * q], __uint_as_float(words[q] << 16), acc);
                acc = fmaf(s[lane * 8 + 2 * q + 1], __uint_as_float(words[q] & 0xFFFF0000U), acc);
            }
            for (int o = 16; o > 0; o >>= 1) { acc += __shfl_xor_sync(0xFFFFFFFFU, acc, o); }
            if (lane == 0) {
                const float raw = scores[i * K + c] + acc;
                e[c]            = cap > 0.0F ? cap * tanhf(raw / cap) : raw; // cap 0: none
            }
        }
        __syncthreads();
        if (threadIdx.x == 0 && pick.temperature > 0.0F) {
            // Sampled: dspark_draft_pick's draw over the column's distinct candidates sorted by e (then id).
            float v[K];
            int id[K], m = 0;
            for (int c = 0; c < K; ++c) {
                if (c > 0 && ids[i * K + c] == ids[i * K + c - 1]) { continue; }
                int at = m++;
                for (; at > 0 && (v[at - 1] < e[c] || (v[at - 1] == e[c] && id[at - 1] > ids[i * K + c])); --at) {
                    v[at] = v[at - 1], id[at] = id[at - 1];
                }
                v[at] = e[c], id[at] = ids[i * K + c];
            }
            const int k = min(max(pick.top_k, 1), m);
            const double t = pick.temperature, top = v[0];
            double sum = 0.0;
            for (int c = 0; c < k; ++c) { sum += exp((v[c] - top) / t); }
            int keep = k;
            if (pick.min_p > 0.0F) {
                while (keep > 1 && exp((v[keep - 1] - top) / t) / sum < pick.min_p * (1.0 / sum)) { --keep; }
            }
            if (pick.top_p < 1.0F) {
                double mass = 0.0;
                for (int c = 0; c < keep; ++c) {
                    mass += exp((v[c] - top) / t) / sum;
                    if (mass >= pick.top_p) {
                        keep = c + 1;
                        break;
                    }
                }
            }
            double total = 0.0;
            for (int c = 0; c < keep; ++c) { total += exp((v[c] - top) / t) / sum; }
            double u   = canonical[i] * total;
            int chosen = keep - 1;
            for (int c = 0; c < keep; ++c) {
                if ((u -= exp((v[c] - top) / t) / sum) < 0.0) {
                    chosen = c;
                    break;
                }
            }
            tokens[i + 1] = id[chosen];
            if (probs != nullptr) { probs[i] = static_cast<float>(exp((v[chosen] - top) / t) / sum / total); }
        } else if (threadIdx.x == 0) {
            int best = 0;
            for (int c = 1; c < K; ++c) {
                if (e[c] > e[best]) { best = c; }
            }
            tokens[i + 1] = ids[i * K + best];
            if (probs != nullptr) {
                // Each id once: a column with fewer distinct candidates repeats its last one.
                float sum = 0.0F;
                for (int c = 0; c < K; ++c) {
                    if (c > 0 && ids[i * K + c] == ids[i * K + c - 1]) { continue; }
                    sum += __expf(e[c] - e[best]);
                }
                probs[i] = 1.0F / sum;
            }
        }
        __syncthreads();
    }
}

} // namespace

void dflash2_conv_fp32(const Tensor& x, const Tensor& base, const Tensor& delta, std::int32_t group, std::int32_t side, Tensor& out,
                       bool accumulate, cudaStream_t stream) {
    constexpr const char* op = "dflash2_conv_fp32";
    const Columns cx = columns(x, op, "x"), co = columns(out, op, "out");
    const Columns cb = columns(base, op, "base", true), cd = columns(delta, op, "delta", true);
    require(group > 0 && cx.rows % group == 0 && (side == 0 || side == 1), op, "group divides H; side 0 or 1");
    require(co.rows == cx.rows && co.cols == cx.cols && cb.rows * cb.cols == 4 * cx.rows && cd.rows == 4 * (cx.rows / group) && cd.cols == cx.cols,
            op, "x, out [H, W]; base [H, 4]; delta [4 H / group, W]");
    require(out.data != x.data, op, "out must not alias x");
    dflash2_conv_kernel<<<dim3((cx.rows + 255) / 256, cx.cols), 256, 0, stream>>>(
        static_cast<const float*>(x.data), cx.stride, static_cast<const float*>(base.data), static_cast<const float*>(delta.data), cx.rows,
        group, side, static_cast<float*>(out.data), co.stride, accumulate);
    check_launch(op);
}

__global__ void dflash2_remap_ids_kernel(int* __restrict__ ids, const int* __restrict__ id_map, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { ids[i] = id_map[ids[i]]; }
}

void dflash2_top_candidates(const Tensor& cand, const Tensor& logits, Tensor& ids, Tensor& scores, cudaStream_t stream) {
    constexpr const char* op = "dflash2_top_candidates";
    const Columns l = columns(logits, op, "logits", true), sc = columns(scores, op, "scores", true);
    require(cand.dtype == DType::I32 && cand.is_contiguous() && cand.ne[1] == l.cols && cand.ne[0] > 0 && cand.ne[0] <= 2048, op,
            "cand I32 [count <= 2048, n]");
    require(ids.dtype == DType::I32 && ids.is_contiguous() && ids.ne[0] == kDFlash2TopK && ids.ne[1] == l.cols && sc.rows == kDFlash2TopK &&
                sc.cols == l.cols,
            op, "ids I32, scores FP32 [16, n]");
    dflash2_top_kernel<<<l.cols, 256, 0, stream>>>(static_cast<const int*>(cand.data), cand.ne[0], static_cast<const float*>(logits.data), l.rows,
                                                   static_cast<int*>(ids.data), static_cast<float*>(scores.data));
    check_launch(op);
}

void dflash2_remap_ids(Tensor& ids, const std::int32_t* id_map, cudaStream_t stream) {
    constexpr const char* op = "dflash2_remap_ids";
    require(ids.dtype == DType::I32 && ids.is_contiguous() && id_map != nullptr, op, "ids I32 contiguous and non-null id_map");
    const int count = static_cast<int>(ids.numel());
    if (count <= 0) { return; }
    constexpr int kThreads = 128;
    dflash2_remap_ids_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<int*>(ids.data), id_map, count);
    check_launch(op);
}

void dflash2_select(const Tensor& ids, const Tensor& scores, const Tensor& g, const Tensor& predecessor, const Tensor& successor, float cap,
                    const DraftPick& pick, const double* canonical, std::int32_t* tokens, float* probs, cudaStream_t stream) {
    constexpr const char* op = "dflash2_select";
    const Columns sc = columns(scores, op, "scores", true), cg = columns(g, op, "g", true);
    const int n = sc.cols;
    require(ids.dtype == DType::I32 && ids.is_contiguous() && ids.ne[0] == kDFlash2TopK && ids.ne[1] == n && sc.rows == kDFlash2TopK, op,
            "ids, scores [16, n]");
    require(cg.rows == kDFlash2Rank && cg.cols == n && n >= 1, op, "g FP32 [256, n]");
    for (const Tensor* cb : {&predecessor, &successor}) {
        require(cb->data != nullptr && cb->dtype == DType::BF16 && cb->is_contiguous() && cb->ne[0] == kDFlash2Rank, op, "codebooks BF16 [256, V]");
        require(reinterpret_cast<std::uintptr_t>(cb->data) % 16 == 0, op, "codebooks 16-byte aligned");
    }
    require(tokens != nullptr && cap >= 0, op, "tokens [n + 1]; cap >= 0 (0: none)");
    require(pick.temperature <= 0.0F || canonical != nullptr, op, "a sampled pick takes one uniform per draft");
    dflash2_select_kernel<<<1, 256, 0, stream>>>(static_cast<const int*>(ids.data), static_cast<const float*>(scores.data),
                                                 static_cast<const float*>(g.data), static_cast<const std::uint16_t*>(predecessor.data),
                                                 static_cast<const std::uint16_t*>(successor.data), n, cap, pick, canonical, tokens,
                                                 probs);
    check_launch(op);
}

} // namespace ninfer::ops
