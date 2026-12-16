#include "ops/linear_attention/gated_delta_net/chunked/launch.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/linear_attention/gated_delta_net/common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if defined(NINFER_SM70)
#    include <mma.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

namespace ninfer::ops::detail::gated_delta_net::chunked {

bool volta_chunked_enabled() noexcept {
#if defined(NINFER_SM70)
    static const bool on = [] {
        if (const char* v = std::getenv("NINFER_SM70_GDN_CHUNKED"); v != nullptr && *v != '\0') {
            return std::strcmp(v, "0") != 0;
        }
        const char* tc = std::getenv("NINFER_SM70_TENSOR_CORES");
        return tc != nullptr && std::strcmp(tc, "1") == 0;
    }();
    return on;
#else
    return false;
#endif
}

#if defined(NINFER_SM70)
namespace {

constexpr int kBt        = 64;
constexpr int kD         = kStateDim;  // 128
constexpr int kKStride   = kD + 8;     // 136 (half) -> 16B aligned, avoids bank conflicts
constexpr int kTStride   = kBt + 8;    // 72  (half)
constexpr int kV32Stride = 32 + 8;     // 40  (half)
constexpr int kTfStride  = kBt + 4;    // 68  (float)

struct VoltaChunkedLayout {
    TensorRegion q_f16;    // FP16 [128, H_qk, aligned_tokens]
    TensorRegion k_f16;    // FP16 [128, H_qk, aligned_tokens]
    TensorRegion g_cumsum; // FP32 [64, H_v, C]
    TensorRegion W;        // FP16 [64, 64, 2 halves, H_v, C]: columns 0..63 of the 64 rows, then columns 64..127
    TensorRegion U_vnew;   // FP16 [32, 64, 4 strips, H_v, C]: a dv strip's 64 rows of 32 values in a row (4 KB)
    TensorRegion h_chunk;  // FP16 [128, 128, H_v, C]
    std::size_t total_bytes = 0;
};

VoltaChunkedLayout compute_volta_layout(std::int32_t qk_heads, std::int32_t value_heads,
                                        std::int32_t tokens) {
    const std::int32_t chunks  = tokens / kBt;
    const std::int32_t aligned = chunks * kBt;
    LayoutBuilder b;
    VoltaChunkedLayout out{};
    out.q_f16       = b.add_tensor(DType::FP16, {kD, qk_heads, aligned}, 256, "v70_q_f16");
    out.k_f16       = b.add_tensor(DType::FP16, {kD, qk_heads, aligned}, 256, "v70_k_f16");
    out.g_cumsum    = b.add_tensor(DType::FP32, {kBt, value_heads, chunks}, 256, "v70_g_cumsum");
    out.W           = b.add_tensor(DType::FP16, {kD, kBt, value_heads, chunks}, 256, "v70_W");
    out.U_vnew      = b.add_tensor(DType::FP16, {kD, kBt, value_heads, chunks}, 256, "v70_U_vnew");
    out.h_chunk     = b.add_tensor(DType::FP16, {kD, kD, value_heads, chunks}, 256, "v70_h_chunk");
    out.total_bytes = b.finish(256, "Volta chunked GDN workspace");
    return out;
}

__device__ __forceinline__ int map_qk_head(int vh, int H_qk, int H_v, int tiled) {
    return tiled ? (vh % H_qk) : (vh / (H_v / H_qk));
}

__device__ __forceinline__ float clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint4 bf16x8_to_fp16x8(const uint4& raw) {
    const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    uint4 hp;
    auto* h2 = reinterpret_cast<half2*>(&hp);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(bp[i]);
        h2[i]          = __floats2half2_rn(clamp_f16(f.x), clamp_f16(f.y));
    }
    return hp;
}

__device__ __forceinline__ void copy_16x16_fp32_to_fp16(
    const float* __restrict__ src_f, int src_stride, int sr0, int sc0,
    half* __restrict__ dst_h, int dst_stride, int dr0, int dc0, int lane) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = it * 32 + lane;
        const int r   = idx >> 4;
        const int c   = idx & 15;
        dst_h[(dr0 + r) * dst_stride + (dc0 + c)] =
            __float2half_rn(clamp_f16(src_f[(sr0 + r) * src_stride + (sc0 + c)]));
    }
}

// Kernel 0: Convert BF16 Q/K to FP16 (with optional L2 normalization per [128] head vector).
// One warp per (token, qk_head), 4 warps per block (128 threads).
template <bool NormalizeQK>
__global__ __launch_bounds__(128) void volta_gdn_prepare_qk_kernel(
    const __nv_bfloat16* __restrict__ q_in, const __nv_bfloat16* __restrict__ k_in,
    half* __restrict__ q_out, half* __restrict__ k_out, std::int64_t total_rows) {
    const int warp           = threadIdx.x >> 5;
    const int lane           = threadIdx.x & 31;
    const std::int64_t row   = static_cast<std::int64_t>(blockIdx.x) * 4 + warp;
    if (row >= total_rows) { return; }
    const std::int64_t off   = row * kD + lane * 4;
    const uint2 qr           = __ldg(reinterpret_cast<const uint2*>(q_in + off));
    const uint2 kr           = __ldg(reinterpret_cast<const uint2*>(k_in + off));
    const auto* qp           = reinterpret_cast<const __nv_bfloat162*>(&qr);
    const auto* kp           = reinterpret_cast<const __nv_bfloat162*>(&kr);
    const float2 q0          = __bfloat1622float2(qp[0]);
    const float2 q1          = __bfloat1622float2(qp[1]);
    const float2 k0          = __bfloat1622float2(kp[0]);
    const float2 k1          = __bfloat1622float2(kp[1]);
    float qv[4]              = {q0.x, q0.y, q1.x, q1.y};
    float kv[4]              = {k0.x, k0.y, k1.x, k1.y};
    if constexpr (NormalizeQK) {
        float qs = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
        float ks = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            qs += __shfl_xor_sync(0xFFFFFFFFu, qs, o);
            ks += __shfl_xor_sync(0xFFFFFFFFu, ks, o);
        }
        const float qi = rsqrtf(qs + kNormEps);
        const float ki = rsqrtf(ks + kNormEps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] *= qi;
            kv[i] *= ki;
        }
    }
    uint2 qh_out, kh_out;
    auto* qh2 = reinterpret_cast<half2*>(&qh_out);
    auto* kh2 = reinterpret_cast<half2*>(&kh_out);
    qh2[0]    = __floats2half2_rn(clamp_f16(qv[0]), clamp_f16(qv[1]));
    qh2[1]    = __floats2half2_rn(clamp_f16(qv[2]), clamp_f16(qv[3]));
    kh2[0]    = __floats2half2_rn(clamp_f16(kv[0]), clamp_f16(kv[1]));
    kh2[1]    = __floats2half2_rn(clamp_f16(kv[2]), clamp_f16(kv[3]));
    *reinterpret_cast<uint2*>(q_out + off) = qh_out;
    *reinterpret_cast<uint2*>(k_out + off) = kh_out;
}

// Kernel 1: Stage FP16 K, BF16 V, g, beta per (chunk, vh), build T_inv = (I + L)^{-1}, output FP16 W, U and FP32 g_cumsum.
// Grid: (chunks, H_v), Block: 128 threads (4 warps).
__global__ __launch_bounds__(128) void volta_gdn_prepare_wy_wu_kernel(
    const half* __restrict__ k_f16, const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g_in, const float* __restrict__ beta_in,
    half* __restrict__ W_out, half* __restrict__ U_out, float* __restrict__ g_cumsum_out,
    std::int32_t H_qk, std::int32_t H_v, int tiled) {
    using namespace nvcuda;

    __shared__ __align__(16) half s_kv[kBt][kKStride];  // 17,408 B
    __shared__ __align__(16) half s_T16[kBt][kTStride]; //  9,216 B
    __shared__ __align__(16) float s_T[kBt][kTfStride]; // 17,408 B
    __shared__ float s_g[kBt];                          //    256 B
    __shared__ float s_beta[kBt];                       //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c    = static_cast<int>(blockIdx.x);
    const int vh   = static_cast<int>(blockIdx.y);
    const int qh   = map_qk_head(vh, H_qk, H_v, tiled);
    const std::int64_t t0 = static_cast<std::int64_t>(c) * kBt;

    float* g_cs_dst = g_cumsum_out + (static_cast<std::int64_t>(c) * H_v + vh) * kBt;
    if (tid < kBt) {
        const std::int64_t goff = (t0 + tid) * H_v + vh;
        s_g[tid]                = g_in[goff];
        s_beta[tid]             = beta_in[goff];
    }
    // Load FP16 K[64, 128] into s_kv in parallel with g/beta staging.
    for (int idx = tid * 8; idx < kBt * kD; idx += 128 * 8) {
        const int r          = idx >> 7;
        const int col        = idx & 127;
        const std::int64_t i = ((t0 + r) * H_qk + qh) * kD + col;
        *reinterpret_cast<uint4*>(&s_kv[r][col]) = __ldg(reinterpret_cast<const uint4*>(k_f16 + i));
    }
    // V[64, 128] is requested now, into registers, and waits there for W to be done with s_kv: its loads are in
    // flight under the inverse instead of holding the block between W and U.
    uint4 v_reg[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx        = (tid + p * 128) * 8;
        const std::int64_t i = ((t0 + (idx >> 7)) * H_v + vh) * kD + (idx & 127);
        v_reg[p]             = __ldg(reinterpret_cast<const uint4*>(v + i));
    }
    __syncthreads();

    // Two-warp parallel inclusive prefix sum of 64-element s_g (replaces 64-step serial tid==0 loop).
    if (warp < 2) {
        float val = s_g[tid];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, val, off);
            if (lane >= off) { val += up; }
        }
        s_g[tid] = val;
    }
    __syncthreads();
    if (warp == 1) {
        const float val = s_g[tid] + s_g[31];
        s_g[tid]        = val;
        g_cs_dst[tid]   = val;
    } else if (warp == 0) {
        g_cs_dst[tid] = s_g[tid];
    }
    __syncthreads();

    // Compute KK = K @ K^T -> s_T[64][64] using 4-warp WMMA (reuse a_frag across all 4 nt tiles).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> kk_frag[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { wmma::fill_fragment(kk_frag[nt], 0.0f); }
#pragma unroll
    for (int ks = 0; ks < kD; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::load_matrix_sync(a_frag, &s_kv[warp * 16][ks], kKStride);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, &s_kv[nt * 16][ks], kKStride);
            wmma::mma_sync(kk_frag[nt], a_frag, b_frag, kk_frag[nt]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        wmma::store_matrix_sync(&s_T[warp * 16][nt * 16], kk_frag[nt], kTfStride, wmma::mem_row_major);
    }
    __syncthreads();

    // Form strictly lower A_ij = -beta_i * exp(g_cs[i] - g_cs[j]) * KK_ij (j < i) in s_T
    for (int idx = tid; idx < kBt * kBt; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        if (j < i) {
            const float decay = expf(fminf(s_g[i] - s_g[j], 0.0f));
            s_T[i][j]         = -s_beta[i] * decay * s_T[i][j];
        } else {
            s_T[i][j] = (j == i) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // Level 0: Invert each diagonal 16x16 block (warp b = 0..3) in FP32
    // Lane j holds column j of the block's inverse in registers (1 on the diagonal, 0 above it), so row i is one
    // fixed run of i multiply-adds with no shared-memory round trip and no lane-dependent loop bound: the terms
    // before the diagonal multiply by 0 and the diagonal's by 1, which leaves the sum the same bits as the
    // triangular loop's (A[i][j] first, then m = j+1..i-1 in order). It was a fifth of this kernel's time.
    if (lane < 16) {
        const int j  = lane;
        const int b0 = warp * 16;
        float t[16];
#pragma unroll
        for (int m = 0; m < 16; ++m) { t[m] = (m == j) ? 1.0f : 0.0f; }
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            float sum = 0.0f;
#pragma unroll
            for (int m = 0; m < i; ++m) { sum = __fmaf_rn(s_T[b0 + i][b0 + m], t[m], sum); }
            if (j < i) {
                t[i]                  = sum;
                s_T[b0 + i][b0 + j] = sum;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < kBt * kBt; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        s_T16[i][j] = __float2half_rn(clamp_f16(s_T[i][j]));
    }
    __syncthreads();

    // Level 1: T_{1,0}, T_{2,1}, T_{3,2} (warps 1, 2, 3)
    if (warp >= 1) {
        const int r = warp, c_b = warp - 1;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
        wmma::fill_fragment(cf, 0.0f);
        wmma::load_matrix_sync(af, &s_T16[r * 16][c_b * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[c_b * 16][c_b * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::store_matrix_sync(&s_T[r * 16][c_b * 16], cf, kTfStride, wmma::mem_row_major);
        __syncwarp();
        copy_16x16_fp32_to_fp16(&s_T[0][0], kTfStride, r * 16, c_b * 16, &s_T16[0][0], kTStride,
                                c_b * 16, r * 16, lane);
        __syncwarp();
        wmma::fill_fragment(cf, 0.0f);
        wmma::load_matrix_sync(af, &s_T16[r * 16][r * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[c_b * 16][r * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::store_matrix_sync(&s_T[r * 16][c_b * 16], cf, kTfStride, wmma::mem_row_major);
        __syncwarp();
        copy_16x16_fp32_to_fp16(&s_T[0][0], kTfStride, r * 16, c_b * 16, &s_T16[0][0], kTStride,
                                c_b * 16, r * 16, lane);
    }
    __syncthreads();

    // Level 2: T_{2,0} (warp 2) and T_{3,1} (warp 3)
    if (warp >= 2) {
        const int r = warp, c_b = warp - 2, m = warp - 1;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
        wmma::fill_fragment(cf, 0.0f);
        wmma::load_matrix_sync(af, &s_T16[r * 16][c_b * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[c_b * 16][c_b * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::load_matrix_sync(af, &s_T16[r * 16][m * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[c_b * 16][m * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::store_matrix_sync(&s_T[r * 16][c_b * 16], cf, kTfStride, wmma::mem_row_major);
        __syncwarp();
        copy_16x16_fp32_to_fp16(&s_T[0][0], kTfStride, r * 16, c_b * 16, &s_T16[0][0], kTStride,
                                c_b * 16, r * 16, lane);
        __syncwarp();
        wmma::fill_fragment(cf, 0.0f);
        wmma::load_matrix_sync(af, &s_T16[r * 16][r * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[c_b * 16][r * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::store_matrix_sync(&s_T[r * 16][c_b * 16], cf, kTfStride, wmma::mem_row_major);
        __syncwarp();
        copy_16x16_fp32_to_fp16(&s_T[0][0], kTfStride, r * 16, c_b * 16, &s_T16[0][0], kTStride,
                                c_b * 16, r * 16, lane);
    }
    __syncthreads();

    // Level 3: T_{3,0} (warp 3)
    if (warp == 3) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
        wmma::fill_fragment(cf, 0.0f);
        wmma::load_matrix_sync(af, &s_T16[3 * 16][0 * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[0 * 16][0 * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::load_matrix_sync(af, &s_T16[3 * 16][1 * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[0 * 16][1 * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::load_matrix_sync(af, &s_T16[3 * 16][2 * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[0 * 16][2 * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::store_matrix_sync(&s_T[3 * 16][0], cf, kTfStride, wmma::mem_row_major);
        __syncwarp();
        copy_16x16_fp32_to_fp16(&s_T[0][0], kTfStride, 3 * 16, 0, &s_T16[0][0], kTStride, 0,
                                3 * 16, lane);
        __syncwarp();
        wmma::fill_fragment(cf, 0.0f);
        wmma::load_matrix_sync(af, &s_T16[3 * 16][3 * 16], kTStride);
        wmma::load_matrix_sync(bf, &s_T16[0][3 * 16], kTStride);
        wmma::mma_sync(cf, af, bf, cf);
        wmma::store_matrix_sync(&s_T[3 * 16][0], cf, kTfStride, wmma::mem_row_major);
    }
    __syncthreads();

    // Finalize T_inv in s_T16: copy 6 lower blocks from s_T, zero all upper entries.
    for (int idx = tid; idx < kBt * kBt; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        if (j > i) {
            s_T16[i][j] = __float2half_rn(0.0f);
        } else if ((i >> 4) > (j >> 4)) {
            s_T16[i][j] = __float2half_rn(clamp_f16(s_T[i][j]));
        }
    }

    // Scale K in-place: k_s[t, d] = beta[t] * exp(g_cs[t]) * k[t, d]
    for (int idx = tid * 8; idx < kBt * kD; idx += 128 * 8) {
        const int r    = idx >> 7;
        const int cl   = idx & 127;
        const half2 sc = __float2half2_rn(s_beta[r] * expf(fminf(s_g[r], 0.0f)));
        uint4 v_raw    = *reinterpret_cast<uint4*>(&s_kv[r][cl]);
        auto* vh2      = reinterpret_cast<half2*>(&v_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) { vh2[i] = __hmul2(vh2[i], sc); }
        *reinterpret_cast<uint4*>(&s_kv[r][cl]) = v_raw;
    }
    __syncthreads();

    half* w_dst = W_out + (static_cast<std::int64_t>(c) * H_v + vh) * (kBt * kD);
    half* u_dst = U_out + (static_cast<std::int64_t>(c) * H_v + vh) * (kBt * kD);

    // W = T_inv @ k_s in two 64-col passes (hoist af out of nt=0..3 -> 4x fewer s_T16 loads!).
    for (int half_d = 0; half_d < 2; ++half_d) {
        const int d_base = half_d * 64;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) { wmma::fill_fragment(cf[nt], 0.0f); }
#pragma unroll
        for (int kt = 0; kt <= warp; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &s_T16[warp * 16][kt * 16], kTStride);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
                wmma::load_matrix_sync(bf, &s_kv[kt * 16][d_base + nt * 16], kKStride);
                wmma::mma_sync(cf[nt], af, bf, cf[nt]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::store_matrix_sync(&s_T[warp * 16][nt * 16], cf[nt], kTfStride, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid * 8; idx < kBt * 64; idx += 128 * 8) {
            const int r  = idx >> 6;
            const int cl = idx & 63;
            uint4 packed;
            auto* h2 = reinterpret_cast<half2*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h2[i] = __floats2half2_rn(clamp_f16(s_T[r][cl + 2 * i]),
                                          clamp_f16(s_T[r][cl + 2 * i + 1]));
            }
            // Half-major: a pass's [64][64] in a row, so a warp's store is 512 contiguous bytes of whole cache
            // lines (row-major it was four 128-byte pieces 256 bytes apart).
            *reinterpret_cast<uint4*>(w_dst + half_d * (kBt * 64) + idx) = packed;
        }
        __syncthreads();
    }

    // Load V[64, 128] into s_kv, scaled directly by s_beta[r]
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx  = (tid + p * 128) * 8;
        const int r    = idx >> 7;
        const int col  = idx & 127;
        uint4 hp       = bf16x8_to_fp16x8(v_reg[p]);
        const half2 sc = __float2half2_rn(s_beta[r]);
        auto* vh2            = reinterpret_cast<half2*>(&hp);
#pragma unroll
        for (int j = 0; j < 4; ++j) { vh2[j] = __hmul2(vh2[j], sc); }
        *reinterpret_cast<uint4*>(&s_kv[r][col]) = hp;
    }
    __syncthreads();

    // U = T_inv @ v_s in two 64-col passes (hoist af out of nt=0..3 -> 4x fewer s_T16 loads!).
    for (int half_d = 0; half_d < 2; ++half_d) {
        const int d_base = half_d * 64;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) { wmma::fill_fragment(cf[nt], 0.0f); }
#pragma unroll
        for (int kt = 0; kt <= warp; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &s_T16[warp * 16][kt * 16], kTStride);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
                wmma::load_matrix_sync(bf, &s_kv[kt * 16][d_base + nt * 16], kKStride);
                wmma::mma_sync(cf[nt], af, bf, cf[nt]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::store_matrix_sync(&s_T[warp * 16][nt * 16], cf[nt], kTfStride, wmma::mem_row_major);
        }
        __syncthreads();
        // Strip-major: the state-passing block of a 32-column strip reads and rewrites 4 KB of whole cache lines
        // of its own (row-major, its 64 bytes of every row were half of a line the next strip held). The threads
        // walk the pass's two strips in the destination's order, so a warp's store is 512 contiguous bytes.
        for (int idx = tid * 8; idx < kBt * 64; idx += 128 * 8) {
            const int r  = (idx >> 5) & 63;
            const int cl = (idx >> 11) * 32 + (idx & 31);
            uint4 packed;
            auto* h2 = reinterpret_cast<half2*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h2[i] = __floats2half2_rn(clamp_f16(s_T[r][cl + 2 * i]),
                                          clamp_f16(s_T[r][cl + 2 * i + 1]));
            }
            *reinterpret_cast<uint4*>(u_dst + half_d * (kBt * 64) + idx) = packed;
        }
        __syncthreads();
    }
}

// Kernel 2: Sequential chunk recurrence across C chunks per (vh, 32-row dv strip).
// Grid: (H_v, 4), Block: 256 threads: four compute warps and four helper warps.
//
// The 128 blocks are 128 chains of `chunks` dependent steps on 80 multiprocessors: the launch takes a step's latency
// times the chunk count, whatever the card could do in parallel. So the step's own path holds only what depends on
// the state: warps 0..3 convert the state strip to FP16, multiply W S^T, form V_new and update the state. Warps
// 4..7 do everything else beside them: they bring W, K (under its rows' decays) and g to shared memory a phase
// before they are needed, with the loads requested one tile ahead, and they carry the step's global stores (the
// FP16 snapshot and V_new) from shared memory. Measured on a 240-chunk launch: 2.5 ms with one set of warps doing
// all of it (its six global stores a step alone were 0.9 ms of that, wherever in the step they were issued), 1.6 ms
// this way.
// The FP32 stage of the state shares its memory with the tiles of the step's second half (V_new and W S^T).
// Five barriers a step. The arithmetic is the chunked recurrence's, unchanged; the row decays have their own array
// (they were written over s_g while other warps could still read s_g[63] from it: a race that made the result
// depend on warp timing).
constexpr int kSpThreads = 256;
__global__ __launch_bounds__(kSpThreads, 2) void volta_gdn_state_passing_kernel(
    const half* __restrict__ W_in, half* __restrict__ U_vnew_inout,
    const half* __restrict__ k_f16, const float* __restrict__ g_cumsum,
    const float* __restrict__ state_in, half* __restrict__ h_chunk_out,
    float* __restrict__ state_out, std::int32_t chunks, std::int32_t H_qk, std::int32_t H_v,
    int tiled) {
    using namespace nvcuda;

    constexpr int kWsStride = 32 + 4; // floats
    __shared__ __align__(16) half s_W_or_K[kBt][kKStride];     // 17,408 B: W, then the decayed K
    __shared__ __align__(16) half s_H[32][kKStride];            //  8,704 B
    __shared__ __align__(16) unsigned char s_stage_raw[32 * kD * sizeof(float)]; // 16,384 B, see below
    __shared__ float s_g[kBt];                                  //    256 B: the chunk's cumulative g
    __shared__ float s_dec[kBt];                                //    256 B: the rows' decays to the chunk's end
    // The state's FP32 stage [32][128] at the top of a step; after it is converted, V_new [64][40] halves (5,120 B)
    // and W S^T [64][36] floats (9,216 B) side by side in the same bytes.
    static_assert(kBt * kV32Stride * sizeof(half) + kBt * kWsStride * sizeof(float) <= sizeof(s_stage_raw),
                  "V_new and W S^T fit the state's stage");
    float* s_fstage = reinterpret_cast<float*>(s_stage_raw);
    half* s_Vnew    = reinterpret_cast<half*>(s_stage_raw);                                       // [kBt][kV32Stride]
    float* s_WS     = reinterpret_cast<float*>(s_stage_raw + kBt * kV32Stride * sizeof(half));    // [kBt][kWsStride]

    const int tid     = threadIdx.x;
    const bool helper = tid >= 128;
    const int ct      = tid & 127; // the thread within its role
    const int warp    = ct >> 5;
    const int vh      = static_cast<int>(blockIdx.x);
    const int dv0     = static_cast<int>(blockIdx.y) * 32;
    const int qh      = map_qk_head(vh, H_qk, H_v, tiled);

    // Each role runs the whole launch in its own branch, with the same barriers in the same order: what a role
    // keeps in registers across a step then shares the registers of the other role's, instead of adding to them.
    if (helper) {
        // One tile in flight (W, then K, then the next W) and g; the snapshot and V_new are read from shared
        // memory at each store.
        uint4 t_reg[8];
        float g_reg = 0.0f;
        const auto request_w = [&](int c) {
            const half* w_src = W_in + (static_cast<std::int64_t>(c) * H_v + vh) * (kBt * kD);
#pragma unroll
            for (int p = 0; p < 8; ++p) { t_reg[p] = __ldg(reinterpret_cast<const uint4*>(w_src + (ct + p * 128) * 8)); }
        };
        const auto request_k = [&](int c) {
            const std::int64_t t0 = static_cast<std::int64_t>(c) * kBt;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int idx        = (ct + p * 128) * 8;
                const std::int64_t i = ((t0 + (idx >> 7)) * H_qk + qh) * kD + (idx & 127);
                t_reg[p]             = __ldg(reinterpret_cast<const uint4*>(k_f16 + i));
            }
        };
        const auto request_g = [&](int c) {
            if (ct < kBt) { g_reg = __ldg(g_cumsum + (static_cast<std::int64_t>(c) * H_v + vh) * kBt + ct); }
        };
        // Vector p of a warp's 2 KB of the snapshot (a row of stores). s_H holds chunk c's snapshot from barrier 2
        // of its step to barrier 1 of the next.
        const auto store_h = [&](int c, int p) {
            half* h_dst   = h_chunk_out + ((static_cast<std::int64_t>(c) * H_v + vh) * kD + dv0) * kD;
            const int idx = (warp * 128 + p * 32 + (ct & 31)) * 8;
            *reinterpret_cast<uint4*>(h_dst + idx) = *reinterpret_cast<const uint4*>(&s_H[idx >> 7][idx & 127]);
        };
        // V_new replaces the strip's U (strip-major: 4 KB of whole cache lines that no other block touches).
        const auto store_vn = [&](int c, int p) {
            half* vn_dst  = U_vnew_inout + (static_cast<std::int64_t>(c) * H_v + vh) * (kBt * kD) + (dv0 >> 5) * (kBt * 32);
            const int idx = (ct + p * 128) * 8;
            *reinterpret_cast<uint4*>(vn_dst + idx) =
                *reinterpret_cast<const uint4*>(s_Vnew + (idx >> 5) * kV32Stride + (idx & 31));
        };
        if (chunks > 0) {
            request_w(0);
            request_g(0);
        }
        __syncthreads(); // (the compute warps load the state)
        __syncthreads();
        for (int c = 0; c < chunks; ++c) {
            // Phase 0: W (half-major in the workspace) and g to shared memory, K requested; the last two snapshot
            // stores of the step before.
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int idx = (ct + p * 128) * 8;
                *reinterpret_cast<uint4*>(&s_W_or_K[(idx >> 6) & 63][(idx >> 12) * 64 + (idx & 63)]) = t_reg[p];
            }
            if (ct < kBt) { s_g[ct] = g_reg; }
            request_k(c);
            if (c + 1 < chunks) { request_g(c + 1); }
            if (c > 0) {
                store_h(c - 1, 2);
                store_h(c - 1, 3);
            }
            __syncthreads(); // 1
            // Phase 1: the rows' decays to the chunk's end.
            if (ct < kBt) {
                const float g_end = s_g[kBt - 1];
                s_dec[ct]         = expf(fminf(g_end - s_g[ct], 0.0f));
            }
            __syncthreads(); // 2
            // Phase 2: the snapshot's first store.
            store_h(c, 0);
            __syncthreads(); // 3
            // Phase 3: K under its rows' decays over W's place, the next W requested; a snapshot store.
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int idx     = (ct + p * 128) * 8;
                const int r       = idx >> 7;
                uint4 hp          = t_reg[p];
                const half2 dec_t = __float2half2_rn(s_dec[r]);
                auto* h2          = reinterpret_cast<half2*>(&hp);
#pragma unroll
                for (int j = 0; j < 4; ++j) { h2[j] = __hmul2(h2[j], dec_t); }
                *reinterpret_cast<uint4*>(&s_W_or_K[r][idx & 127]) = hp;
            }
            if (c + 1 < chunks) { request_w(c + 1); }
            store_h(c, 1);
            __syncthreads(); // 4
            // Phase 4: V_new from shared memory to the workspace.
            store_vn(c, 0);
            store_vn(c, 1);
            __syncthreads(); // 5
        }
        if (chunks > 0) { // the last step's two snapshot stores left
            store_h(chunks - 1, 2);
            store_h(chunks - 1, 3);
        }
        __syncthreads();
        return;
    }

    // ---------------- compute warps ----------------
    uint4 u_reg[2]; // the strip's U, two vectors a thread (U is strip-major, see the prepare kernel)
    const auto request_u = [&](int c) {
        const half* uv = U_vnew_inout + (static_cast<std::int64_t>(c) * H_v + vh) * (kBt * kD) + (dv0 >> 5) * (kBt * 32);
#pragma unroll
        for (int p = 0; p < 2; ++p) { u_reg[p] = __ldg(reinterpret_cast<const uint4*>(uv + (ct + p * 128) * 8)); }
    };
    if (chunks > 0) { request_u(0); }
    const float* st_in_ptr = state_in + (static_cast<std::int64_t>(vh) * kD + dv0) * kD;
    for (int idx = ct * 4; idx < 32 * kD; idx += 128 * 4) {
        *reinterpret_cast<float4*>(s_fstage + idx) = __ldg(reinterpret_cast<const float4*>(st_in_ptr + idx));
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            wmma::load_matrix_sync(s_frag[r][cc], s_fstage + (r * 16) * kD + (warp * 32 + cc * 16), kD,
                                   wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (int c = 0; c < chunks; ++c) {
        // Phase 0: the state to its stage.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                wmma::store_matrix_sync(s_fstage + (r * 16) * kD + (warp * 32 + cc * 16), s_frag[r][cc], kD,
                                        wmma::mem_row_major);
            }
        }
        __syncthreads(); // 1: the stage, W and s_g are whole

        // Phase 1: the state strip as FP16 (H).
        const float dec_end = expf(fminf(s_g[kBt - 1], 0.0f));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = (ct + p * 128) * 8;
            uint4 packed;
            auto* h2 = reinterpret_cast<half2*>(&packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h2[i] = __floats2half2_rn(clamp_f16(s_fstage[idx + 2 * i]), clamp_f16(s_fstage[idx + 2 * i + 1]));
            }
            *reinterpret_cast<uint4*>(&s_H[idx >> 7][idx & 127]) = packed;
        }
        __syncthreads(); // 2: H and the decays are whole; the stage is read

        // Phase 2: W S^T.
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> wf[2];
            wmma::fill_fragment(wf[0], 0.0f);
            wmma::fill_fragment(wf[1], 0.0f);
#pragma unroll
            for (int ks = 0; ks < kD; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf0, bf1;
                wmma::load_matrix_sync(af, &s_W_or_K[warp * 16][ks], kKStride);
                wmma::load_matrix_sync(bf0, &s_H[0][ks], kKStride);
                wmma::load_matrix_sync(bf1, &s_H[16][ks], kKStride);
                wmma::mma_sync(wf[0], af, bf0, wf[0]);
                wmma::mma_sync(wf[1], af, bf1, wf[1]);
            }
            wmma::store_matrix_sync(s_WS + (warp * 16) * kWsStride, wf[0], kWsStride, wmma::mem_row_major);
            wmma::store_matrix_sync(s_WS + (warp * 16) * kWsStride + 16, wf[1], kWsStride, wmma::mem_row_major);
        }
        __syncthreads(); // 3: W S^T is whole; W is read

        // Phase 3: V_new = U - W S^T to shared memory, the next U requested, the state under the chunk's decay.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = (ct + p * 128) * 8;
            const int t   = idx >> 5;
            const int d   = idx & 31;
            uint4 u_raw   = u_reg[p];
            auto* u2      = reinterpret_cast<half2*>(&u_raw);
            uint4 vn_out;
            auto* v2      = reinterpret_cast<half2*>(&vn_out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 uf = __half22float2(u2[i]);
                v2[i]           = __floats2half2_rn(clamp_f16(uf.x - s_WS[t * kWsStride + d + 2 * i]),
                                                    clamp_f16(uf.y - s_WS[t * kWsStride + d + 2 * i + 1]));
            }
            *reinterpret_cast<uint4*>(s_Vnew + t * kV32Stride + d) = vn_out;
        }
        if (c + 1 < chunks) { request_u(c + 1); }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
#pragma unroll
                for (int i = 0; i < s_frag[r][cc].num_elements; ++i) { s_frag[r][cc].x[i] *= dec_end; }
            }
        }
        __syncthreads(); // 4: V_new and the decayed K are whole

        // Phase 4: the state update.
#pragma unroll
        for (int ts = 0; ts < kBt; ts += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> af0, af1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf0, bf1;
            wmma::load_matrix_sync(af0, s_Vnew + ts * kV32Stride, kV32Stride);
            wmma::load_matrix_sync(af1, s_Vnew + ts * kV32Stride + 16, kV32Stride);
            wmma::load_matrix_sync(bf0, &s_W_or_K[ts][warp * 32], kKStride);
            wmma::load_matrix_sync(bf1, &s_W_or_K[ts][warp * 32 + 16], kKStride);
            wmma::mma_sync(s_frag[0][0], af0, bf0, s_frag[0][0]);
            wmma::mma_sync(s_frag[0][1], af0, bf1, s_frag[0][1]);
            wmma::mma_sync(s_frag[1][0], af1, bf0, s_frag[1][0]);
            wmma::mma_sync(s_frag[1][1], af1, bf1, s_frag[1][1]);
        }
        __syncthreads(); // 5: V_new and K are read (the next step's stage and W overwrite them)
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            wmma::store_matrix_sync(s_fstage + (r * 16) * kD + (warp * 32 + cc * 16), s_frag[r][cc], kD,
                                    wmma::mem_row_major);
        }
    }
    __syncthreads();
    float* st_out_ptr = state_out + (static_cast<std::int64_t>(vh) * kD + dv0) * kD;
    for (int idx = ct * 4; idx < 32 * kD; idx += 128 * 4) {
        *reinterpret_cast<float4*>(st_out_ptr + idx) = *reinterpret_cast<const float4*>(s_fstage + idx);
    }
}

// Kernel 3: Chunk attention output out = scale * (Q_dec @ H^T + causal(Q@K^T * exp(g_i-g_j)) @ V_new).
// Grid: (chunks, H_v), Block: 128 threads (4 warps).
__global__ __launch_bounds__(128) void volta_gdn_chunk_output_kernel(
    const half* __restrict__ q_f16, const half* __restrict__ k_f16,
    const half* __restrict__ v_new, const float* __restrict__ g_cumsum,
    const half* __restrict__ h_chunk, __nv_bfloat16* __restrict__ attn_out, float scale,
    std::int32_t H_qk, std::int32_t H_v, int tiled) {
    using namespace nvcuda;

    __shared__ __align__(16) half s_Q[kBt][kKStride];     // 17,408 B
    __shared__ __align__(16) half s_K[kBt][kKStride];     // 17,408 B
    __shared__ __align__(16) half s_P[kBt][kTStride];     //  9,216 B
    __shared__ float s_g[kBt];                            //    256 B

    const int tid           = threadIdx.x;
    const int warp          = tid >> 5;
    const int c             = static_cast<int>(blockIdx.x);
    const int vh            = static_cast<int>(blockIdx.y);
    const int qh            = map_qk_head(vh, H_qk, H_v, tiled);
    const std::int64_t t0   = static_cast<std::int64_t>(c) * kBt;
    const std::int64_t c_vh = static_cast<std::int64_t>(c) * H_v + vh;

    if (tid < kBt) { s_g[tid] = __ldg(g_cumsum + c_vh * kBt + tid); }

    for (int idx = tid * 8; idx < kBt * kD; idx += 128 * 8) {
        const int r          = idx >> 7;
        const int dk         = idx & 127;
        const std::int64_t i = ((t0 + r) * H_qk + qh) * kD + dk;
        *reinterpret_cast<uint4*>(&s_Q[r][dk]) = __ldg(reinterpret_cast<const uint4*>(q_f16 + i));
        *reinterpret_cast<uint4*>(&s_K[r][dk]) = __ldg(reinterpret_cast<const uint4*>(k_f16 + i));
    }
    // A strip's state snapshot [32][128] and V_new [64][32] are requested a strip ahead, into registers (four and
    // two vectors a thread): the loads are in flight under the products before them instead of holding the block
    // at the top of each strip. The two blocks of a multiprocessor run in step, so they waited together.
    uint4 h_reg[4], v_reg[2];
    const auto request_strip = [&](int strip) {
        const half* h_in = h_chunk + (c_vh * kD + strip * 32) * kD;
        const half* v_in = v_new + c_vh * (kBt * kD) + strip * (kBt * 32); // [64][32] in a row (state passing)
#pragma unroll
        for (int p = 0; p < 4; ++p) { h_reg[p] = __ldg(reinterpret_cast<const uint4*>(h_in + (tid + p * 128) * 8)); }
#pragma unroll
        for (int p = 0; p < 2; ++p) { v_reg[p] = __ldg(reinterpret_cast<const uint4*>(v_in + (tid + p * 128) * 8)); }
    };
    request_strip(0);
    __syncthreads();

    // Swap ks/nt loops to reuse af (s_Q) across all 4 nt tiles -> 4x fewer s_Q SMEM loads!
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> qk_frag[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { wmma::fill_fragment(qk_frag[nt], 0.0f); }
#pragma unroll
    for (int ks = 0; ks < kD; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
        wmma::load_matrix_sync(af, &s_Q[warp * 16][ks], kKStride);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
            wmma::load_matrix_sync(bf, &s_K[nt * 16][ks], kKStride);
            wmma::mma_sync(qk_frag[nt], af, bf, qk_frag[nt]);
        }
    }
    __syncthreads();

    float* qk_buf = reinterpret_cast<float*>(&s_K[0][0]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        wmma::store_matrix_sync(qk_buf + (warp * 16) * kBt + nt * 16, qk_frag[nt], kBt,
                                wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < kBt * kBt; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        float val   = 0.0f;
        if (j <= i) { val = qk_buf[idx] * expf(fminf(s_g[i] - s_g[j], 0.0f)); }
        s_P[i][j] = __float2half_rn(clamp_f16(val));
    }

    for (int idx = tid * 8; idx < kBt * kD; idx += 128 * 8) {
        const int r    = idx >> 7;
        const int dk   = idx & 127;
        const half2 sc = __float2half2_rn(expf(fminf(s_g[r], 0.0f)));
        uint4 v_raw    = *reinterpret_cast<uint4*>(&s_Q[r][dk]);
        auto* h2       = reinterpret_cast<half2*>(&v_raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) { h2[j] = __hmul2(h2[j], sc); }
        *reinterpret_cast<uint4*>(&s_Q[r][dk]) = v_raw;
    }
    __syncthreads();

    half* s_H_flat = &s_K[0][0];
    half* s_V_flat = s_H_flat + 32 * kKStride;

    for (int strip = 0; strip < 4; ++strip) {
        const int dv0 = strip * 32;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = (tid + p * 128) * 8;
            *reinterpret_cast<uint4*>(s_H_flat + (idx >> 7) * kKStride + (idx & 127)) = h_reg[p];
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = (tid + p * 128) * 8;
            *reinterpret_cast<uint4*>(s_V_flat + (idx >> 5) * kV32Stride + (idx & 31)) = v_reg[p];
        }
        __syncthreads();
        if (strip + 1 < 4) { request_strip(strip + 1); }

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
        wmma::fill_fragment(acc[0], 0.0f);
        wmma::fill_fragment(acc[1], 0.0f);
#pragma unroll
        for (int ks = 0; ks < kD; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf0, bf1;
            wmma::load_matrix_sync(af, &s_Q[warp * 16][ks], kKStride);
            wmma::load_matrix_sync(bf0, s_H_flat + ks, kKStride);
            wmma::load_matrix_sync(bf1, s_H_flat + 16 * kKStride + ks, kKStride);
            wmma::mma_sync(acc[0], af, bf0, acc[0]);
            wmma::mma_sync(acc[1], af, bf1, acc[1]);
        }
        const int ts_max = (warp + 1) * 16;
        for (int ts = 0; ts < ts_max; ts += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf0, bf1;
            wmma::load_matrix_sync(af, &s_P[warp * 16][ts], kTStride);
            wmma::load_matrix_sync(bf0, s_V_flat + ts * kV32Stride, kV32Stride);
            wmma::load_matrix_sync(bf1, s_V_flat + ts * kV32Stride + 16, kV32Stride);
            wmma::mma_sync(acc[0], af, bf0, acc[0]);
            wmma::mma_sync(acc[1], af, bf1, acc[1]);
        }
        __syncthreads();

        float* out_f = reinterpret_cast<float*>(&s_K[0][0]);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wmma::store_matrix_sync(out_f + (warp * 16) * 32 + nt * 16, acc[nt], 32,
                                    wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid * 8; idx < kBt * 32; idx += 128 * 8) {
            const int t  = idx >> 5;
            const int dv = idx & 31;
            uint4 y_out;
            auto* y2 = reinterpret_cast<__nv_bfloat162*>(&y_out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                y2[i] = __floats2bfloat162_rn(out_f[idx + 2 * i] * scale, out_f[idx + 2 * i + 1] * scale);
            }
            *reinterpret_cast<uint4*>(attn_out + ((t0 + t) * H_v + vh) * kD + dv0 + dv) = y_out;
        }
        __syncthreads();
    }
}

} // namespace
#endif // NINFER_SM70

std::size_t volta_chunked_workspace_bytes(std::int32_t qk_heads, std::int32_t value_heads,
                                          std::int32_t tokens) {
#if defined(NINFER_SM70)
    if (tokens < 64) { return 0; }
    return compute_volta_layout(qk_heads, value_heads, (tokens / 64) * 64).total_bytes;
#else
    (void)qk_heads;
    (void)value_heads;
    (void)tokens;
    return 0;
#endif
}

void launch_volta_chunked(const Arguments& args, bool normalize_qk, GdnHeadMap map, void* workspace,
                          std::size_t workspace_bytes, cudaStream_t stream) {
#if defined(NINFER_SM70)
    const std::int32_t chunks = args.tokens / kBt;
    if (chunks <= 0) { return; }
    const auto layout = compute_volta_layout(args.qk_heads, args.value_heads, args.tokens);
    if (workspace == nullptr || workspace_bytes < layout.total_bytes) { throw std::bad_alloc(); }
    const DeviceSpan backing{workspace, workspace_bytes};
    Tensor q_f16    = layout.q_f16.bind(backing);
    Tensor k_f16    = layout.k_f16.bind(backing);
    Tensor g_cumsum = layout.g_cumsum.bind(backing);
    Tensor W        = layout.W.bind(backing);
    Tensor U_vnew   = layout.U_vnew.bind(backing);
    Tensor h_chunk  = layout.h_chunk.bind(backing);

    const std::int64_t total_rows = static_cast<std::int64_t>(chunks) * kBt * args.qk_heads;
    const unsigned prep_blocks    = static_cast<unsigned>((total_rows + 3) / 4);
    if (normalize_qk) {
        volta_gdn_prepare_qk_kernel<true><<<prep_blocks, 128, 0, stream>>>(
            args.q, args.k, static_cast<half*>(q_f16.data), static_cast<half*>(k_f16.data), total_rows);
    } else {
        volta_gdn_prepare_qk_kernel<false><<<prep_blocks, 128, 0, stream>>>(
            args.q, args.k, static_cast<half*>(q_f16.data), static_cast<half*>(k_f16.data), total_rows);
    }
    CUDA_CHECK(cudaGetLastError());

    // All 3 chunked GDN kernels use 40-44.5 KiB SMEM: request Volta's 96 KiB carveout so 2 CTAs/SM run!
    static const bool configured = [] {
        (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(volta_gdn_prepare_wy_wu_kernel),
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(volta_gdn_state_passing_kernel),
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(volta_gdn_chunk_output_kernel),
                                   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)configured;

    const int tiled = (map == GdnHeadMap::Tiled) ? 1 : 0;
    volta_gdn_prepare_wy_wu_kernel<<<dim3(static_cast<unsigned>(chunks), static_cast<unsigned>(args.value_heads)),
                                     128, 0, stream>>>(
        static_cast<const half*>(k_f16.data), args.v, args.g, args.beta,
        static_cast<half*>(W.data), static_cast<half*>(U_vnew.data),
        static_cast<float*>(g_cumsum.data), args.qk_heads, args.value_heads, tiled);
    CUDA_CHECK(cudaGetLastError());

    volta_gdn_state_passing_kernel<<<dim3(static_cast<unsigned>(args.value_heads), 4u), kSpThreads, 0, stream>>>(
        static_cast<const half*>(W.data), static_cast<half*>(U_vnew.data),
        static_cast<const half*>(k_f16.data), static_cast<const float*>(g_cumsum.data),
        args.state_in, static_cast<half*>(h_chunk.data), args.state_out, chunks, args.qk_heads,
        args.value_heads, tiled);
    CUDA_CHECK(cudaGetLastError());

    volta_gdn_chunk_output_kernel<<<dim3(static_cast<unsigned>(chunks), static_cast<unsigned>(args.value_heads)),
                                    128, 0, stream>>>(
        static_cast<const half*>(q_f16.data), static_cast<const half*>(k_f16.data),
        static_cast<const half*>(U_vnew.data), static_cast<const float*>(g_cumsum.data),
        static_cast<const half*>(h_chunk.data), args.out, args.scale, args.qk_heads,
        args.value_heads, tiled);
    CUDA_CHECK(cudaGetLastError());
#else
    (void)args;
    (void)normalize_qk;
    (void)map;
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    throw std::logic_error("volta_chunked GDN: built for sm_70 only");
#endif
}

} // namespace ninfer::ops::detail::gated_delta_net::chunked
