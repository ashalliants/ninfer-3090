// QSA attention, wide route, on Volta's FP16 tensor cores (mma.sync.m8n8k4): the sm_70 counterpart
// of attention_wide.cu, taken unless NINFER_SM70_TENSOR_CORES=0 (ops/linear/common/sm70_tensor_core.h).
//
// attention_wide.cu is written in Ampere m16n8k16 fragments, which sm_70 emulates with shuffles and
// FMAs (ops/common/volta_compat.cuh); this kernel keeps its structure -- one CTA per (column, KV
// head), the query rows of the head's group (12, 6 or 8) padded to 16, four warps taking 16-key tiles in turn,
// an online softmax per warp and a merge at the end -- and does the two products natively:
//
//   * m8n8k4 is four independent 8x8x4 products per warp instruction, one per quadpair (lanes
//     4q..4q+3 and 16+4q..16+4q+3). Lane position p = (lane & 3) + 4 ((lane >> 4) & 1). Measured
//     fragment maps (f16 inputs, f32 accumulator): a row-major A row is lane p's four consecutive
//     k; a column-major B column is lane p's four consecutive k; a row-major B row k = lane & 3
//     holds columns 4 ((lane >> 4) & 1) + 0..3; accumulator register i holds row
//     (i & 2) | (lane & 1) | 4 ((lane >> 4) & 1) and column (i & 1) | 2 ((lane >> 1) & 1) | 4 (i >> 2).
//   * QK: quadpair q takes query rows 8 (q & 1).. and keys 8 (q >> 1).. of the tile. A is the FP16
//     query, Hadamard-rotated as in attention_wide.cu but in natural order (that kernel permutes it
//     to m16n8k16's byte pairing of the INT8 rows; four consecutive codes here are four k); B
//     the key's INT8 codes widened exactly to FP16. Each 64-wide group is summed in FP32 by the MMA
//     and scaled by its key's group scale in FP32, as in attention_wide.cu.
//   * Softmax: the scores go through the warp's shared scratch; lanes 0..15 own one row each.
//   * PV: quadpair q takes rows 8 (q & 1).. and dims 128 (q >> 1)..; B is the value codes as a
//     row-major fragment (four consecutive bytes of one key row, widened exactly), and A folds the
//     value scale into the probability: A = FP16(p * vscale[key][group] * 2^u), with 2^u per tile
//     putting the tile's largest scale at 2^7..2^8. The running output carries 2^u, rescaled with
//     the softmax's alpha when u changes and removed at the merge.
//
// Numerics against attention_wide.cu: the same FP16 query and exact codes, FP32 accumulation in
// another order, and one FP16 rounding of p * vscale where that kernel rounds p and v * vscale
// separately. Not bit-identical, so it is opt-in with the rest of the tensor-core route.

#include "core/device.h"
#include "ops/common/smem_limit.h"
#include "ops/qsa/launch.h"

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kD       = kQsaHeadDim;
constexpr int kTile    = 16;
constexpr int kRows    = 16;
constexpr int kQRow    = 2 * kD;
constexpr int kWarps   = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kRatio   = kQsaBlockTokens;
constexpr int kGroups  = 4;

// Stage (as attention_wide.cu): [K rows | V rows | K scales | V scales], 16-byte chunks swizzled.
constexpr int kKeyBytes    = kD;
constexpr int kValues      = kTile * kKeyBytes;
constexpr int kKeyScales   = kValues + kTile * kD;
constexpr int kValueScales = kKeyScales + kTile * 8;
constexpr int kStageBytes  = kValueScales + kTile * 8;
// Per-warp scratch: scores / probabilities [16 rows][16 keys] and the rows' alpha.
constexpr int kScratch = (kRows * kTile + kRows) * 4;
constexpr int kStats   = 3; // m, l, u per (warp, row)

template <int Stages>
__host__ __device__ constexpr int hmma_smem_bytes() {
    constexpr int stages = kWarps * Stages * kStageBytes;
    constexpr int merge  = (kRows * kD + kWarps * kRows * kStats) * 4;
    return kQRow * kRows + kWarps * kScratch + (stages > merge ? stages : merge);
}

__device__ __forceinline__ int swizzled(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ int attended_token(int i, int count, const std::int32_t* list, int p) {
    const int block_tokens = count * kRatio;
    if (i < block_tokens) { return list[i / kRatio] * kRatio + i % kRatio; }
    return (p + 1) / kRatio * kRatio + (i - block_tokens);
}

// Four signed codes -> FP16 pairs (c0, c1) and (c2, c3), exactly.
__device__ __forceinline__ void widen_codes(unsigned codes, unsigned& lo, unsigned& hi) {
    const unsigned biased = codes ^ 0x80808080u;
    const unsigned e      = __byte_perm(biased, 0x64646464u, 0x5140);
    const unsigned o      = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 offset  = __float2half2_rn(1152.0f);
    const __half2 l       = __hsub2(load_vec<__half2>(&e), offset);
    const __half2 h       = __hsub2(load_vec<__half2>(&o), offset);
    lo                    = load_vec<unsigned>(&l);
    hi                    = load_vec<unsigned>(&h);
}

// N words of four signed codes each, widened a stage at a time (widen_codes on each, the same bits).
template <int N>
__device__ __forceinline__ void widen_codes_n(const unsigned* codes, unsigned* lo, unsigned* hi) {
    const __half2 offset = __float2half2_rn(1152.0f);
    unsigned e[N], o[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const unsigned biased = codes[i] ^ 0x80808080u;
        e[i]                  = __byte_perm(biased, 0x64646464u, 0x5140);
        o[i]                  = __byte_perm(biased, 0x64646464u, 0x7362);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const __half2 l = __hsub2(load_vec<__half2>(&e[i]), offset);
        const __half2 h = __hsub2(load_vec<__half2>(&o[i]), offset);
        lo[i]           = load_vec<unsigned>(&l);
        hi[i]           = load_vec<unsigned>(&h);
    }
}

// N words of four signed codes each as FP16 1024 + (code + 128): one byte permute a pair, no subtraction. For a
// product whose accumulator starts at -1152 times the sum of the other operand (see the quad kernel's QK).
template <int N>
__device__ __forceinline__ void bias_codes_n(const unsigned* codes, unsigned* lo, unsigned* hi) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const unsigned biased = codes[i] ^ 0x80808080u;
        lo[i]                 = __byte_perm(biased, 0x64646464u, 0x5140);
        hi[i]                 = __byte_perm(biased, 0x64646464u, 0x7362);
    }
}

// The quad kernel keeps its tiles as code ^ 0x80 (the +128 every widening starts with, applied once where a row is
// stored instead of in every warp that multiplies by it). widen_codes_n and bias_codes_n for such words: the same bits.
__device__ __forceinline__ uint4 biased_codes(uint4 codes, unsigned flip = 0x80808080u) {
    return make_uint4(codes.x ^ flip, codes.y ^ flip, codes.z ^ flip, codes.w ^ flip);
}

template <int N>
__device__ __forceinline__ void widen_biased_n(const unsigned* biased, unsigned* lo, unsigned* hi) {
    const __half2 offset = __float2half2_rn(1152.0f);
    unsigned e[N], o[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        e[i] = __byte_perm(biased[i], 0x64646464u, 0x5140);
        o[i] = __byte_perm(biased[i], 0x64646464u, 0x7362);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const __half2 l = __hsub2(load_vec<__half2>(&e[i]), offset);
        const __half2 h = __hsub2(load_vec<__half2>(&o[i]), offset);
        lo[i]           = load_vec<unsigned>(&l);
        hi[i]           = load_vec<unsigned>(&h);
    }
}

template <int N>
__device__ __forceinline__ void pair_biased_n(const unsigned* biased, unsigned* lo, unsigned* hi) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        lo[i] = __byte_perm(biased[i], 0x64646464u, 0x5140);
        hi[i] = __byte_perm(biased[i], 0x64646464u, 0x7362);
    }
}

// The four group scales of key `key` (as loaded: groups 0..3) into the tile's by-group table [group][16 keys].
__device__ __forceinline__ void store_value_scales(__half* table, int key, uint2 scales) {
    const auto* h = reinterpret_cast<const __half*>(&scales);
#pragma unroll
    for (int g = 0; g < 4; ++g) { table[g * 16 + key] = h[g]; }
}

template <bool BRowMajor>
__device__ __forceinline__ void hmma(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (BRowMajor) {
        asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
                       "+f"(d[7])
                     : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
                       "+f"(d[7])
                     : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    }
#endif
}

// d = c + A B with the addend in other registers than the result: for a chain's first product, whose start values
// then need no copy into the accumulator.
__device__ __forceinline__ void hmma_first(float (&d)[8], float c0, float c1, unsigned a0, unsigned a1, unsigned b0,
                                           unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%12,%13,%13,%12,%12,%13,%13};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(c0), "f"(c1));
#endif
}

template <int Stages, int kHeads, int kKvHeads>
__global__ void __launch_bounds__(kThreads, Stages == 1 ? 2 : 1)
    wide_attention_hmma_kernel(const bf16* __restrict__ q, const std::int8_t* __restrict__ k_pages,
                               const std::int8_t* __restrict__ v_pages, const __half* __restrict__ k_scales,
                               const __half* __restrict__ v_scales, const std::int32_t* __restrict__ table,
                               const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
                               const std::int32_t* __restrict__ counts, float scale, bf16* __restrict__ out) {
    constexpr int heads = kHeads, kv_heads = kKvHeads, group = kHeads / kKvHeads;
    static_assert(group * kv_heads == heads && group <= kRows, "a KV head's query heads fill at most 16 rows");
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    extern __shared__ __align__(16) unsigned char smem[];

    const int t = static_cast<int>(blockIdx.x), kv_head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int p     = positions[t];
    const int count = counts[t];
    const int total = count * kRatio + (p + 1) % kRatio;
    const std::int32_t* list = selected + static_cast<std::size_t>(t) * kQsaTopBlocks;

    // The query, rotated as attention_wide.cu does it.
    unsigned char* q_s = smem;
    for (int r = warp; r < kRows; r += kWarps) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = r < group ? __bfloat162float(q[(static_cast<std::size_t>(t) * heads + kv_head * group + r) * kD + lane + 32 * k])
                             : 0.0f;
        }
        normalized_hadamard_d256_inplace(v, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k; // natural order: a fragment's four k are four consecutive codes
            unsigned char* at = q_s + swizzled(r, kQRow, d >> 3) + 2 * (d & 7);
            *reinterpret_cast<__half*>(at) = __float2half_rn(v[k]);
        }
    }
    __syncthreads();

    float* sp       = reinterpret_cast<float*>(smem + kQRow * kRows + warp * kScratch);
    float* alpha_s  = sp + kRows * kTile;
    unsigned char* stages = smem + kQRow * kRows + kWarps * kScratch + warp * (Stages * kStageBytes);
    const int tiles = (total + kTile - 1) / kTile;

    const auto issue = [&](int i, int s) {
        unsigned char* k_s = stages + s * kStageBytes;
        unsigned char* v_s = k_s + kValues;
        const int row      = lane & 15;
        const int index    = i * kTile + row;
        const bool valid   = index < total;
        const int token    = valid ? attended_token(index, count, list, p) : 0;
        const int page     = valid ? table[token >> kPagedKVPageShift] : 0;
        const std::size_t row_at =
            static_cast<std::size_t>(kv_head + kv_heads * page) * kPagedKVPageSize + (token & kPagedKVPageMask);
        const auto copy_rows = [&](unsigned char* dst_rows, const std::int8_t* own_row) {
            constexpr int Chunks = kD / 16;
            const auto own       = reinterpret_cast<unsigned long long>(own_row);
#pragma unroll
            for (int j = 0; j < kTile * Chunks / 32; ++j) {
                const int chunk = lane + 32 * j;
                const int r = chunk / Chunks, c = chunk % Chunks;
                const auto* src = reinterpret_cast<const unsigned char*>(__shfl_sync(FullMask, own, r));
                const bool ok   = __shfl_sync(FullMask, static_cast<int>(valid), r) != 0;
                cp_async_zfill<16, Cache::cg>(dst_rows + swizzled(r, kD, c), src + 16 * c, ok ? 16 : 0);
            }
        };
        copy_rows(k_s, k_pages + row_at * kD);
        copy_rows(v_s, v_pages + row_at * kD);
        if (lane < 16) {
            cp_async_zfill<8>(k_s + kKeyScales + row * 8, k_scales + row_at * kGroups, valid ? 8 : 0);
        } else {
            cp_async_zfill<8>(k_s + kValueScales + row * 8, v_scales + row_at * kGroups, valid ? 8 : 0);
        }
        cp_commit();
    };

    const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
    const int mq = qp & 1, half = qp >> 1;           // QK: key half; PV: dim half
    const int row_a = mq * 8 + ((lane & 1) | 4 * hi); // accumulator rows row_a, row_a + 2
    const int col_a = 2 * ((lane >> 1) & 1);          // accumulator cols col_a + (i & 1) + 4 (i >> 2)

    float o[16][8];
#pragma unroll
    for (int b = 0; b < 16; ++b) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { o[b][i] = 0.0f; }
    }
    float m_run = -CUDART_INF_F, l_run = 0.0f; // row `lane` (lanes 0..15)
    int u_cur = 0;
    const float scale_l2 = scale * Log2E;

    const auto compute = [&](int i, int s) {
        const unsigned char* k_s = stages + s * kStageBytes;
        const unsigned char* v_s = k_s + kValues;
        const __half* ks = reinterpret_cast<const __half*>(k_s + kKeyScales);
        const __half* vs = reinterpret_cast<const __half*>(k_s + kValueScales);

        // QK: rows mq*8.., keys half*8..; this lane supplies query row mq*8+pos and key half*8+pos.
        float score[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) { score[e] = 0.0f; }
        const int key_b = half * 8 + pos, q_row = mq * 8 + pos;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            float acc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[e] = 0.0f; }
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const int ch  = 4 * g + c4;
                const uint4 kw = *reinterpret_cast<const uint4*>(k_s + swizzled(key_b, kKeyBytes, ch));
                const uint4 q0 = *reinterpret_cast<const uint4*>(q_s + swizzled(q_row, kQRow, 2 * ch));
                const uint4 q1 = *reinterpret_cast<const uint4*>(q_s + swizzled(q_row, kQRow, 2 * ch + 1));
                unsigned lo, hv;
                widen_codes(kw.x, lo, hv);
                hmma<false>(acc, q0.x, q0.y, lo, hv);
                widen_codes(kw.y, lo, hv);
                hmma<false>(acc, q0.z, q0.w, lo, hv);
                widen_codes(kw.z, lo, hv);
                hmma<false>(acc, q1.x, q1.y, lo, hv);
                widen_codes(kw.w, lo, hv);
                hmma<false>(acc, q1.z, q1.w, lo, hv);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int key = half * 8 + col_a + (e & 1) + 4 * (e >> 2);
                score[e]      = __fmaf_rn(__half2float(ks[key * kGroups + g]), acc[e], score[e]);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sp[(row_a + (e & 2)) * kTile + half * 8 + col_a + (e & 1) + 4 * (e >> 2)] = score[e];
        }
        // The tile's value-scale exponent: its largest scale lands in [2^7, 2^8).
        float own;
        {
            const __half2 pair = load_vec<__half2>(&vs[2 * lane]);
            own                = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
        }
        const float vmax = warp_max(own, FullMask);
        int u            = u_cur;
        if (vmax > 0.0f && isfinite(vmax)) {
            int x = 0;
            (void)frexpf(vmax, &x);
            u = 8 - x;
        }
        __syncwarp();
        if (lane < kRows) {
            float* row = sp + lane * kTile;
            float bm   = -CUDART_INF_F;
            float sc[kTile];
#pragma unroll
            for (int k = 0; k < kTile; ++k) {
                sc[k] = i * kTile + k < total ? row[k] : -CUDART_INF_F;
                bm    = fmaxf(bm, sc[k]);
            }
            const float nm    = fmaxf(m_run, bm);
            const float alpha = m_run == -CUDART_INF_F ? 0.0f : exp2_approx((m_run - nm) * scale_l2);
            const float base  = nm * scale_l2;
            float bl          = 0.0f;
#pragma unroll
            for (int k = 0; k < kTile; ++k) {
                const float pk = exp2_approx(__fmaf_rn(sc[k], scale_l2, -base));
                bl += pk;
                row[k] = pk;
            }
            l_run         = __fmaf_rn(l_run, alpha, bl);
            m_run         = nm;
            alpha_s[lane] = alpha * ldexpf(1.0f, u - u_cur);
        }
        u_cur = u;
        __syncwarp();

        // PV: rows mq*8.., dims half*128..; rescale, then A = p * vscale * 2^u for the two groups.
        const float al_a = alpha_s[row_a], al_b = alpha_s[row_a + 2];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { o[b][e] *= (e & 2) ? al_b : al_a; }
        }
        const float up = ldexpf(1.0f, u);
        unsigned a[2][4][2];
        const float* prow = sp + (mq * 8 + pos) * kTile;
#pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            const int g = 2 * half + gl;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                float pv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = 4 * st + j;
                    pv[j]         = prow[key] * __half2float(vs[key * kGroups + g]) * up;
                }
                a[gl][st][0] = pack_f16x2(pv[0], pv[1]);
                a[gl][st][1] = pack_f16x2(pv[2], pv[3]);
            }
        }
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const int gl   = b >> 3;
            const int dim0 = half * 128 + b * 8 + 4 * hi;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int key    = 4 * st + (lane & 3);
                const unsigned w = *reinterpret_cast<const unsigned*>(v_s + swizzled(key, kD, dim0 >> 4) + (dim0 & 15));
                unsigned lo, hv;
                widen_codes(w, lo, hv);
                hmma<true>(o[b], a[gl][st][0], a[gl][st][1], lo, hv);
            }
        }
        __syncwarp();
    };
    if constexpr (Stages == 1) {
        for (int i = warp; i < tiles; i += kWarps) {
            issue(i, 0);
            cp_wait<0>();
            __syncwarp();
            compute(i, 0);
        }
    } else {
        int s = 0;
        if (warp < tiles) { issue(warp, 0); }
        for (int i = warp; i < tiles; i += kWarps) {
            if (i + kWarps < tiles) {
                issue(i + kWarps, s ^ 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncwarp();
            compute(i, s);
            s ^= 1;
        }
    }
    cp_wait<0>();
    __syncthreads();
    float* rows  = reinterpret_cast<float*>(smem + kQRow * kRows + kWarps * kScratch);
    float* stats = rows + kRows * kD;
    if (lane < kRows) {
        stats[(warp * kRows + lane) * kStats]     = m_run;
        stats[(warp * kRows + lane) * kStats + 1] = l_run;
        stats[(warp * kRows + lane) * kStats + 2] = static_cast<float>(u_cur);
    }
    __syncthreads();
    const auto row_max = [&](int row) {
        float m = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { m = fmaxf(m, stats[(w * kRows + row) * kStats]); }
        return m;
    };
    {
        // This warp's factor per accumulator row: exp2((m_w - m) scale) * 2^-u (0 for a row it never saw).
        const float mw_a = stats[(warp * kRows + row_a) * kStats], mw_b = stats[(warp * kRows + row_a + 2) * kStats];
        const float down = ldexpf(1.0f, -u_cur);
        const float f_a  = mw_a == -CUDART_INF_F ? 0.0f : exp2_approx((mw_a - row_max(row_a)) * scale_l2) * down;
        const float f_b  = mw_b == -CUDART_INF_F ? 0.0f : exp2_approx((mw_b - row_max(row_a + 2)) * scale_l2) * down;
        for (int w = 0; w < kWarps; ++w) {
            if (warp == w) {
#pragma unroll
                for (int b = 0; b < 16; ++b) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int row = row_a + (e & 2);
                        const int d   = half * 128 + b * 8 + col_a + (e & 1) + 4 * (e >> 2);
                        const float f = (e & 2) ? f_b : f_a;
                        float& acc    = rows[row * kD + d];
                        acc           = w == 0 ? f * o[b][e] : __fmaf_rn(f, o[b][e], acc);
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int e = tid; e < group * kD; e += kThreads) {
        const int row = e / kD, d = e % kD;
        const float m = row_max(row);
        float l       = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float mw = stats[(w * kRows + row) * kStats];
            if (mw == -CUDART_INF_F) { continue; }
            l = __fmaf_rn(exp2_approx((mw - m) * scale_l2), stats[(w * kRows + row) * kStats + 1], l);
        }
        const float value = l > 0.0f ? rows[row * kD + d] / l : 0.0f;
        out[(static_cast<std::size_t>(t) * heads + kv_head * group + row) * kD + d] = __float2bfloat16_rn(value);
    }
}

constexpr int kPairUnionCap   = 2 * kQsaTopBlocks; // 1024 union blocks max for 2 queries
constexpr int kPairStageBytes = kTile * kD + kTile * 8 + kTile * 8; // K or V reused + K scales + V scales = 4352 B
constexpr int kPairMetaBytes  = 96; // tail_tokens[8], tail_masks[8], union_count, tail_count (16-aligned)
constexpr int kPairHashBytes  = 2048 * 4 + 2048 * 2; // 12288 B

__host__ __device__ constexpr int hmma_pair_smem_bytes() {
    constexpr int stages = kWarps * kPairStageBytes; // 17,408 B
    constexpr int merge  = (kRows * kD + kWarps * kRows * kStats) * 4; // 17,152 B
    constexpr int body   = stages > merge ? (stages > kPairHashBytes ? stages : kPairHashBytes)
                                          : (merge > kPairHashBytes ? merge : kPairHashBytes);
    return kQRow * kRows + kWarps * kScratch + kPairUnionCap * 4 + kPairMetaBytes + body;
}

// 2-query union-tile QSA wide attention for GQA 8:1 (kHeads=16, kKvHeads=2): packs two adjacent queries
// (2*bx, 2*bx+1) into the 16 HMMA rows (rows 0..7 and 8..15), deduplicating their selected 4-token blocks
// via a shared-memory hash table so every shared KV block is read once from HBM and 100% of MMA rows are live.
template <int kHeads, int kKvHeads>
__global__ void __launch_bounds__(kThreads, 2)
    wide_attention_hmma_pair_kernel(const bf16* __restrict__ q, const std::int8_t* __restrict__ k_pages,
                                    const std::int8_t* __restrict__ v_pages, const __half* __restrict__ k_scales,
                                    const __half* __restrict__ v_scales, const std::int32_t* __restrict__ table,
                                    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
                                    const std::int32_t* __restrict__ counts, int total_queries, float scale,
                                    bf16* __restrict__ out) {
    constexpr int heads = kHeads, kv_heads = kKvHeads, group = kHeads / kKvHeads;
    static_assert(group == 8 && group * kv_heads == heads, "pair kernel serves 8:1 GQA (16 rows = 2 queries)");
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    extern __shared__ __align__(16) unsigned char smem[];

    const int t0     = 2 * static_cast<int>(blockIdx.x);
    const int t1     = t0 + 1;
    const bool has1  = t1 < total_queries;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

    unsigned char* q_s          = smem;
    float* sp_base              = reinterpret_cast<float*>(q_s + kQRow * kRows);
    std::uint32_t* union_blocks = reinterpret_cast<std::uint32_t*>(reinterpret_cast<unsigned char*>(sp_base) + kWarps * kScratch);
    std::int32_t* meta          = reinterpret_cast<std::int32_t*>(union_blocks + kPairUnionCap);
    std::int32_t* tail_tokens   = meta;          // 8 ints
    std::int32_t* tail_masks    = meta + 8;      // 8 ints
    std::int32_t* union_count_p = meta + 16;
    std::int32_t* tail_count_p  = meta + 17;
    unsigned char* body         = reinterpret_cast<unsigned char*>(union_blocks + kPairUnionCap) + kPairMetaBytes;

    // 1. Load & Hadamard-rotate both queries: rows 0..7 = t0, rows 8..15 = t1 (0 if !has1).
    for (int r = warp; r < kRows; r += kWarps) {
        const bool is1 = r >= group;
        const int qt   = is1 ? t1 : t0;
        const int qr   = is1 ? (r - group) : r;
        const bool live = !is1 || has1;
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = live ? __bfloat162float(q[(static_cast<std::size_t>(qt) * heads + kv_head * group + qr) * kD + lane + 32 * k])
                        : 0.0f;
        }
        normalized_hadamard_d256_inplace(v, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            unsigned char* at = q_s + swizzled(r, kQRow, d >> 3) + 2 * (d & 7);
            *reinterpret_cast<__half*>(at) = __float2half_rn(v[k]);
        }
    }

    // 2. Deduplicate selected block lists of t0 and t1 into union_blocks (entry = (block_id << 2) | mask2).
    const int p0 = positions[t0];
    const int c0 = counts[t0];
    const std::int32_t* list0 = selected + static_cast<std::size_t>(t0) * kQsaTopBlocks;
    const int p1 = has1 ? positions[t1] : 0;
    const int c1 = has1 ? counts[t1] : 0;
    const std::int32_t* list1 = has1 ? (selected + static_cast<std::size_t>(t1) * kQsaTopBlocks) : nullptr;

    std::int32_t* ht_key  = reinterpret_cast<std::int32_t*>(body);
    std::uint16_t* ht_idx = reinterpret_cast<std::uint16_t*>(ht_key + 2048);
    for (int i = tid; i < 2048; i += kThreads) { ht_key[i] = -1; }
    if (tid == 0) {
        *union_count_p = c0;
        *tail_count_p  = 0;
    }
    __syncthreads();

    for (int i = tid; i < c0; i += kThreads) {
        const int b = list0[i];
        union_blocks[i] = (static_cast<std::uint32_t>(b) << 2) | 1U;
        if (has1) {
            unsigned h = (static_cast<unsigned>(b) * 2654435761U) >> 21;
            while (true) {
                const int prev = atomicCAS(&ht_key[h], -1, b);
                if (prev == -1 || prev == b) {
                    ht_idx[h] = static_cast<std::uint16_t>(i);
                    break;
                }
                h = (h + 1U) & 2047U;
            }
        }
    }
    __syncthreads();

    if (has1) {
        for (int i = tid; i < c1; i += kThreads) {
            const int b = list1[i];
            unsigned h  = (static_cast<unsigned>(b) * 2654435761U) >> 21;
            while (true) {
                const int k = ht_key[h];
                if (k == b) {
                    atomicOr(&union_blocks[ht_idx[h]], 2U);
                    break;
                }
                if (k == -1) {
                    const int idx     = atomicAdd(union_count_p, 1);
                    union_blocks[idx] = (static_cast<std::uint32_t>(b) << 2) | 2U;
                    break;
                }
                h = (h + 1U) & 2047U;
            }
        }
    }
    if (tid == 0) {
        int tc = 0;
        const int n0 = (p0 + 1) % kRatio;
        const int b0 = ((p0 + 1) / kRatio) * kRatio;
        for (int j = 0; j < n0; ++j) {
            tail_tokens[tc] = b0 + j;
            tail_masks[tc]  = 1;
            ++tc;
        }
        if (has1) {
            const int n1 = (p1 + 1) % kRatio;
            const int b1 = ((p1 + 1) / kRatio) * kRatio;
            for (int j = 0; j < n1; ++j) {
                const int tok = b1 + j;
                int found     = -1;
                for (int u = 0; u < tc; ++u) {
                    if (tail_tokens[u] == tok) { found = u; break; }
                }
                if (found >= 0) {
                    tail_masks[found] |= 2;
                } else {
                    tail_tokens[tc] = tok;
                    tail_masks[tc]  = 2;
                    ++tc;
                }
            }
        }
        *tail_count_p = tc;
    }
    __syncthreads();

    const int ucount     = *union_count_p;
    const int tcount     = *tail_count_p;
    const int block_toks = ucount * kRatio;
    const int total      = block_toks + tcount;
    const int tiles      = (total + kTile - 1) / kTile;

    float* sp       = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(sp_base) + warp * kScratch);
    float* alpha_s  = sp + kRows * kTile;
    unsigned char* kv_s = body + warp * kPairStageBytes;
    __half* ks      = reinterpret_cast<__half*>(kv_s + kTile * kD);
    __half* vs      = ks + kTile * kGroups;

    const auto copy_rows = [&](unsigned char* dst_rows, const std::int8_t* own_row, bool valid) {
        constexpr int Chunks = kD / 16;
        const auto own       = reinterpret_cast<unsigned long long>(own_row);
#pragma unroll
        for (int j = 0; j < kTile * Chunks / 32; ++j) {
            const int chunk = lane + 32 * j;
            const int r = chunk / Chunks, c = chunk % Chunks;
            const auto* src = reinterpret_cast<const unsigned char*>(__shfl_sync(FullMask, own, r));
            const bool ok   = __shfl_sync(FullMask, static_cast<int>(valid), r) != 0;
            cp_async_zfill<16, Cache::cg>(dst_rows + swizzled(r, kD, c), src + 16 * c, ok ? 16 : 0);
        }
    };

    const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
    const int mq = qp & 1, half = qp >> 1;
    const int row_a = mq * 8 + ((lane & 1) | 4 * hi);
    const int col_a = 2 * ((lane >> 1) & 1);

    float o[16][8];
#pragma unroll
    for (int b = 0; b < 16; ++b) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { o[b][i] = 0.0f; }
    }
    float m_run = -CUDART_INF_F, l_run = 0.0f;
    int u_cur = 0;
    const float scale_l2 = scale * Log2E;

    for (int i = warp; i < tiles; i += kWarps) {
        const int row    = lane & 15;
        const int index  = i * kTile + row;
        const bool valid = index < total;
        int token        = 0;
        unsigned mask2   = 0U;
        if (valid) {
            if (index < block_toks) {
                const std::uint32_t e = union_blocks[index >> 2];
                token = static_cast<int>(e >> 2) * kRatio + (index & (kRatio - 1));
                mask2 = e & 3U;
            } else {
                const int ti = index - block_toks;
                token = tail_tokens[ti];
                mask2 = static_cast<unsigned>(tail_masks[ti]);
            }
        }
        const unsigned valid_bits_t0 = __ballot_sync(FullMask, (lane < 16) && valid && ((mask2 & 1U) != 0U));
        const unsigned valid_bits_t1 = __ballot_sync(FullMask, (lane < 16) && valid && ((mask2 & 2U) != 0U));

        const int page = valid ? table[token >> kPagedKVPageShift] : 0;
        const std::size_t row_at =
            static_cast<std::size_t>(kv_head + kv_heads * page) * kPagedKVPageSize + (token & kPagedKVPageMask);

        // Stage K + both scale tables.
        copy_rows(kv_s, k_pages + row_at * kD, valid);
        if (lane < 16) {
            cp_async_zfill<8>(reinterpret_cast<unsigned char*>(ks) + row * 8, k_scales + row_at * kGroups, valid ? 8 : 0);
        } else {
            cp_async_zfill<8>(reinterpret_cast<unsigned char*>(vs) + row * 8, v_scales + row_at * kGroups, valid ? 8 : 0);
        }
        cp_commit();
        cp_wait<0>();
        __syncwarp();

        // QK
        float score[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) { score[e] = 0.0f; }
        const int key_b = half * 8 + pos, q_row = mq * 8 + pos;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            float acc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[e] = 0.0f; }
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const int ch   = 4 * g + c4;
                const uint4 kw = *reinterpret_cast<const uint4*>(kv_s + swizzled(key_b, kKeyBytes, ch));
                const uint4 q0 = *reinterpret_cast<const uint4*>(q_s + swizzled(q_row, kQRow, 2 * ch));
                const uint4 q1 = *reinterpret_cast<const uint4*>(q_s + swizzled(q_row, kQRow, 2 * ch + 1));
                unsigned lo, hv;
                widen_codes(kw.x, lo, hv);
                hmma<false>(acc, q0.x, q0.y, lo, hv);
                widen_codes(kw.y, lo, hv);
                hmma<false>(acc, q0.z, q0.w, lo, hv);
                widen_codes(kw.z, lo, hv);
                hmma<false>(acc, q1.x, q1.y, lo, hv);
                widen_codes(kw.w, lo, hv);
                hmma<false>(acc, q1.z, q1.w, lo, hv);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int key = half * 8 + col_a + (e & 1) + 4 * (e >> 2);
                score[e]      = __fmaf_rn(__half2float(ks[key * kGroups + g]), acc[e], score[e]);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sp[(row_a + (e & 2)) * kTile + half * 8 + col_a + (e & 1) + 4 * (e >> 2)] = score[e];
        }

        // Stage V into kv_s right after QK finishes reading K (overlaps with softmax prep).
        float own;
        {
            const __half2 pair = load_vec<__half2>(&vs[2 * lane]);
            own                = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
        }
        const float vmax = warp_max(own, FullMask);
        int u            = u_cur;
        if (vmax > 0.0f && isfinite(vmax)) {
            int x = 0;
            (void)frexpf(vmax, &x);
            u = 8 - x;
        }
        __syncwarp();
        if (lane < kRows) {
            const unsigned my_valid = lane < group ? valid_bits_t0 : valid_bits_t1;
            float* srow             = sp + lane * kTile;
            float bm                = -CUDART_INF_F;
            float sc[kTile];
#pragma unroll
            for (int k = 0; k < kTile; ++k) {
                sc[k] = ((my_valid >> k) & 1U) ? srow[k] : -CUDART_INF_F;
                bm    = fmaxf(bm, sc[k]);
            }
            const float nm    = fmaxf(m_run, bm);
            const float alpha = (m_run == -CUDART_INF_F || nm == -CUDART_INF_F)
                                    ? 0.0f
                                    : exp2_approx((m_run - nm) * scale_l2);
            const float base  = nm * scale_l2;
            float bl          = 0.0f;
#pragma unroll
            for (int k = 0; k < kTile; ++k) {
                const float pk = sc[k] == -CUDART_INF_F ? 0.0f : exp2_approx(__fmaf_rn(sc[k], scale_l2, -base));
                bl += pk;
                srow[k] = pk;
            }
            l_run         = __fmaf_rn(l_run, alpha, bl);
            m_run         = nm;
            alpha_s[lane] = alpha * ldexpf(1.0f, u - u_cur);
        }
        u_cur = u;
        copy_rows(kv_s, v_pages + row_at * kD, valid);
        cp_commit();
        cp_wait<0>();
        __syncwarp();

        // PV
        const float al_a = alpha_s[row_a], al_b = alpha_s[row_a + 2];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { o[b][e] *= (e & 2) ? al_b : al_a; }
        }
        const float up = ldexpf(1.0f, u);
        unsigned a[2][4][2];
        const float* prow = sp + (mq * 8 + pos) * kTile;
#pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            const int g = 2 * half + gl;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                float pv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = 4 * st + j;
                    pv[j]         = prow[key] * __half2float(vs[key * kGroups + g]) * up;
                }
                a[gl][st][0] = pack_f16x2(pv[0], pv[1]);
                a[gl][st][1] = pack_f16x2(pv[2], pv[3]);
            }
        }
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const int gl   = b >> 3;
            const int dim0 = half * 128 + b * 8 + 4 * hi;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int key    = 4 * st + (lane & 3);
                const unsigned w = *reinterpret_cast<const unsigned*>(kv_s + swizzled(key, kD, dim0 >> 4) + (dim0 & 15));
                unsigned lo, hv;
                widen_codes(w, lo, hv);
                hmma<true>(o[b], a[gl][st][0], a[gl][st][1], lo, hv);
            }
        }
        __syncwarp();
    }

    __syncthreads();
    float* rows  = reinterpret_cast<float*>(body);
    float* stats = rows + kRows * kD;
    if (lane < kRows) {
        stats[(warp * kRows + lane) * kStats]     = m_run;
        stats[(warp * kRows + lane) * kStats + 1] = l_run;
        stats[(warp * kRows + lane) * kStats + 2] = static_cast<float>(u_cur);
    }
    __syncthreads();
    const auto row_max = [&](int row) {
        float m = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { m = fmaxf(m, stats[(w * kRows + row) * kStats]); }
        return m;
    };
    {
        const float mw_a = stats[(warp * kRows + row_a) * kStats], mw_b = stats[(warp * kRows + row_a + 2) * kStats];
        const float down = ldexpf(1.0f, -u_cur);
        const float f_a  = mw_a == -CUDART_INF_F ? 0.0f : exp2_approx((mw_a - row_max(row_a)) * scale_l2) * down;
        const float f_b  = mw_b == -CUDART_INF_F ? 0.0f : exp2_approx((mw_b - row_max(row_a + 2)) * scale_l2) * down;
        for (int w = 0; w < kWarps; ++w) {
            if (warp == w) {
#pragma unroll
                for (int b = 0; b < 16; ++b) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int row = row_a + (e & 2);
                        const int d   = half * 128 + b * 8 + col_a + (e & 1) + 4 * (e >> 2);
                        const float f = (e & 2) ? f_b : f_a;
                        float& acc    = rows[row * kD + d];
                        acc           = w == 0 ? f * o[b][e] : __fmaf_rn(f, o[b][e], acc);
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int e = tid; e < kRows * kD; e += kThreads) {
        const int row = e / kD, d = e % kD;
        if (row >= group && !has1) { continue; }
        const float m = row_max(row);
        float l       = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float mw = stats[(w * kRows + row) * kStats];
            if (mw == -CUDART_INF_F) { continue; }
            l = __fmaf_rn(exp2_approx((mw - m) * scale_l2), stats[(w * kRows + row) * kStats + 1], l);
        }
        const float value = l > 0.0f ? rows[row * kD + d] / l : 0.0f;
        const int qt      = row < group ? t0 : t1;
        const int qr      = row < group ? row : (row - group);
        out[(static_cast<std::size_t>(qt) * heads + kv_head * group + qr) * kD + d] = __float2bfloat16_rn(value);
    }
}

// Fast exact power-of-two float 2^e (1 instruction on normal exponents [-126, 127]).
__device__ __forceinline__ float fast_exp2i(int e) {
    return (e >= -126 && e <= 127) ? __uint_as_float(static_cast<unsigned>(e + 127) << 23) : ldexpf(1.0f, e);
}

// 4-query cooperative-KV QSA wide attention for GQA 8:1 (kHeads=16, kKvHeads=2), 3 CTAs/SM (12 warps/SM!):
// - 1 token (8 query heads) per warp across 4 warps = 4 tokens per CTA.
// - Each quadpair owns 64 output dims (1 V-scale group) -> o[8][8] = 64 regs (~95 regs total, STACK: 0!).
// - QK splits K across quadpair halves (qp >> 1) and reduces via 1 __shfl_xor_sync(..., 8).
// - All-32-lane register-only online softmax (4 keys/lane, 2 warp shuffles, 4x fewer MUFU.EX2, ZERO score SMEM!).
// - Packed FP16 probabilities (sp16: 256 B/warp) + 24-bit union table (u_lo[2048] + u_hi[2048]) + separate bufK/bufV
//   fit in 32,224 B SMEM -> 3 CTAs/SM (96,672 B <= 96 KiB) on Volta for +50% warp occupancy!
// - Zero 4-warp final merge: each warp owns its token's complete accumulator and writes out via coalesced uint4.
constexpr int kQuadUnionCap  = 4 * kQsaTopBlocks; // 2048 union blocks max for 4 queries
constexpr int kQuadSp16Bytes = 256;               // 8 rows * 16 halves = 256 B per warp
constexpr int kQuadMetaBytes = 480;               // ks_s[64] (128) + vs_s[2][64] (256) + tail_tok[16] (64) + tail_m[16] (16) + counts (8) + pad (8)
constexpr int kQuadHashBytes = 4096 * 4 + 4096 * 2; // 24,576 B (reuses q_s + sp16 + bufK + bufV before they are filled)

constexpr int kQuadKvLd = kD + 16; // bytes a key row of the K and V tiles: chunk c of row r in bank group (r + c) mod 8

__host__ __device__ constexpr int hmma_quad_smem_bytes() {
    constexpr int prefix = 4 * 8 * kQRow + kWarps * kQuadSp16Bytes + 2 * (kTile * kQuadKvLd); // 16384 + 1024 + 8704 = 26,112 B
    static_assert(prefix >= kQuadHashBytes, "hash table must fit before meta/union_blocks");
    return prefix + kQuadMetaBytes + kQuadUnionCap * 3; // 32,736 B -> 3 CTAs/SM (98,208 B <= 96 KiB = 98,304 B on Volta)
}
static_assert(3 * hmma_quad_smem_bytes() <= 96 * 1024, "the quad kernel must keep three CTAs an SM");

// kWide (a prefill-width call): the union is ordered by membership mask and QK folds the code offset into the
// accumulator's start. Both leave the result within the same error of the exact attention (tests/ops/test_qsa.cpp:
// the same relative L2 to six digits) but not the same bits, so narrow calls -- decode and verification rounds, short
// prompts -- keep the first-seen order and the exact widening, and with them their outputs.
template <int kHeads, int kKvHeads, bool kWide>
__global__ void __launch_bounds__(kThreads, 3)
    wide_attention_hmma_quad_kernel(const bf16* __restrict__ q, const std::int8_t* __restrict__ k_pages,
                                    const std::int8_t* __restrict__ v_pages, const __half* __restrict__ k_scales,
                                    const __half* __restrict__ v_scales, const std::int32_t* __restrict__ table,
                                    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
                                    const std::int32_t* __restrict__ counts, int total_queries, float scale,
                                    bf16* __restrict__ out) {
    constexpr int heads = kHeads, kv_heads = kKvHeads, group = kHeads / kKvHeads;
    static_assert(group == 8 && group * kv_heads == heads, "quad kernel serves 8:1 GQA (4 warps = 4 queries)");
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int kPrefixBytes  = 4 * 8 * kQRow + kWarps * kQuadSp16Bytes + 2 * (kTile * kQuadKvLd);
    extern __shared__ __align__(16) unsigned char smem[];

    const int t0      = 4 * static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int tw     = t0 + warp;
    const bool has_w = tw < total_queries;

    unsigned char* meta         = smem + kPrefixBytes;
    __half* ks_s                = reinterpret_cast<__half*>(meta);       // 64 halves (128 B)
    __half* vs_s                = reinterpret_cast<__half*>(meta + 128); // [2][64] halves (256 B)
    std::int32_t* tail_tokens   = reinterpret_cast<std::int32_t*>(meta + 384); // 16 ints (64 B)
    std::uint8_t* tail_masks    = meta + 448;                                  // 16 bytes
    std::int32_t* union_count_p = reinterpret_cast<std::int32_t*>(meta + 464);
    std::int32_t* tail_count_p  = reinterpret_cast<std::int32_t*>(meta + 468);
    // 24-bit union entry: u_lo[i] = place[15:0], u_hi[i] = (place[19:16] << 4) | mask4, where place is the block's
    // four rows in the page pool, already through the block table: physical page * 16 + block in the page (20 bits: a
    // pool of 65,536 pages, 4M tokens). The table is read once a union block, by the thread that inserts it, and the
    // tile loop derives every row address from shared memory alone: a tile's key and value loads no longer wait for
    // a table load issued in the same tile (the kernel is bound by that chain, not by its tensor cores).
    static_assert(kRatio == 4 && kPagedKVPageShift >= 2, "a block is four consecutive rows of one page");
    static_assert((static_cast<unsigned long long>(kKvHeads) << (16 + kPagedKVPageShift)) * kD <= (1ULL << 32),
                  "a row's byte offset in a pool of 65,536 pages fits 32 bits");
    constexpr int kPlaceShift = kPagedKVPageShift - 2; // blocks a page, log2
    const auto place_of = [&](int b) -> int {
        return (__ldg(&table[b >> kPlaceShift]) << kPlaceShift) | (b & ((1 << kPlaceShift) - 1));
    };
    std::uint16_t* u_lo = reinterpret_cast<std::uint16_t*>(smem + kPrefixBytes + kQuadMetaBytes);
    std::uint8_t* u_hi  = reinterpret_cast<std::uint8_t*>(u_lo + kQuadUnionCap);

    // 1. Deduplicate selected block lists of t0..t3 using smem[0..kQuadHashBytes) as temporary hash table.
    std::int32_t* ht_key  = reinterpret_cast<std::int32_t*>(smem);
    std::uint16_t* ht_idx = reinterpret_cast<std::uint16_t*>(ht_key + 4096);
    for (int i = tid; i < 4096; i += kThreads) { ht_key[i] = -1; }
    for (int i = tid; i < kQuadUnionCap / 4; i += kThreads) { reinterpret_cast<unsigned*>(u_hi)[i] = 0U; }
    const int c0 = counts[t0];
    if (tid == 0) {
        *union_count_p = c0;
        *tail_count_p  = 0;
    }
    __syncthreads();

    const std::int32_t* list0 = selected + static_cast<std::size_t>(t0) * kQsaTopBlocks;
    const bool multi          = (t0 + 1) < total_queries;
    for (int i = tid; i < c0; i += kThreads) {
        const int b  = list0[i];
        const int pl = place_of(b);
        u_lo[i]      = static_cast<std::uint16_t>(pl & 0xFFFF);
        u_hi[i]      = static_cast<std::uint8_t>(((pl >> 12) & 0xF0) | 1);
        if (multi) {
            unsigned h = (static_cast<unsigned>(b) * 2654435761U) >> 20;
            while (true) {
                const int prev = atomicCAS(&ht_key[h], -1, b);
                if (prev == -1 || prev == b) {
                    ht_idx[h] = static_cast<std::uint16_t>(i);
                    break;
                }
                h = (h + 1U) & 4095U;
            }
        }
    }
    __syncthreads();

    const auto or_uhi = [&](int idx, unsigned byte_val) {
        unsigned* wp = reinterpret_cast<unsigned*>(u_hi + (idx & ~3));
        atomicOr(wp, byte_val << ((idx & 3) * 8));
    };

    // Queries 1..3: a block already in the table gets this query's bit, a new one is appended. The union's order must
    // not depend on which thread gets there first: the softmax and PV sums follow it, and a result that changes by a
    // BF16 step from run to run makes greedy output unrepeatable (the Engine's cache and lane exactness checks failed
    // on it: their cold references differed between two runs of one prompt). So a query's new blocks are appended in
    // the order of its list. Every thread first looks its blocks up, with nothing inserted meanwhile; the warps
    // publish how many new ones each holds; a new block's index is the count of new blocks before it.
    constexpr int kListPasses = kQsaTopBlocks / kThreads; // elements of a query's list a thread
    static_assert(kQsaTopBlocks == kListPasses * kThreads && kQuadHashBytes + kListPasses * kWarps * 4 <= kPrefixBytes,
                  "the new-block counts follow the hash table");
    std::int32_t* fresh_counts = reinterpret_cast<std::int32_t*>(smem + kQuadHashBytes); // [kListPasses][kWarps]
    for (int w = 1; w < 4; ++w) {
        const int tq = t0 + w;
        if (tq >= total_queries) { break; }
        const int cw              = counts[tq];
        const std::int32_t* listw = selected + static_cast<std::size_t>(tq) * kQsaTopBlocks;
        const unsigned bit        = 1U << w;
        const int base            = *union_count_p; // settled at the barrier before this pass
        int key[kListPasses], place[kListPasses];
        unsigned slot[kListPasses], fresh[kListPasses];
#pragma unroll
        for (int p = 0; p < kListPasses; ++p) {
            const int i = tid + p * kThreads;
            bool is_new = false;
            key[p]      = -1;
            place[p]    = 0;
            slot[p]     = 0U;
            if (i < cw) {
                const int b = listw[i];
                key[p]      = b;
                place[p]    = place_of(b); // issued before the probe: its latency overlaps the hash walk
                unsigned h  = (static_cast<unsigned>(b) * 2654435761U) >> 20;
                while (true) {
                    const int k = ht_key[h];
                    if (k == b) { break; }
                    if (k == -1) {
                        is_new = true;
                        break;
                    }
                    h = (h + 1U) & 4095U;
                }
                slot[p] = h;
            }
            fresh[p] = __ballot_sync(FullMask, is_new);
            if (lane == 0) { fresh_counts[p * kWarps + warp] = __popc(fresh[p]); }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < kListPasses; ++p) {
            if (key[p] >= 0) {
                if ((fresh[p] >> lane) & 1U) {
                    int idx = base + __popc(fresh[p] & ((1U << lane) - 1U));
#pragma unroll 1
                    for (int g = 0; g < p * kWarps + warp; ++g) { idx += fresh_counts[g]; }
                    // The slot found empty above, or the next free one: this pass's other new blocks are distinct keys.
                    unsigned h = slot[p];
                    while (atomicCAS(&ht_key[h], -1, key[p]) != -1) { h = (h + 1U) & 4095U; }
                    u_lo[idx] = static_cast<std::uint16_t>(place[p] & 0xFFFF);
                    or_uhi(idx, (static_cast<unsigned>((place[p] >> 12) & 0xF0)) | bit);
                    ht_idx[h] = static_cast<std::uint16_t>(idx);
                } else {
                    or_uhi(static_cast<int>(ht_idx[slot[p]]), bit);
                }
            }
        }
        if (tid == 0) {
            int total_new = 0;
#pragma unroll 1
            for (int g = 0; g < kListPasses * kWarps; ++g) { total_new += fresh_counts[g]; }
            *union_count_p = base + total_new;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int tc = 0;
        for (int w = 0; w < 4; ++w) {
            const int tq = t0 + w;
            if (tq >= total_queries) { break; }
            const int pw        = positions[tq];
            const int nw        = (pw + 1) % kRatio;
            const int bw        = ((pw + 1) / kRatio) * kRatio;
            const std::uint8_t bit = static_cast<std::uint8_t>(1U << w);
            for (int j = 0; j < nw; ++j) {
                const int tok = bw + j;
                int found     = -1;
                for (int u = 0; u < tc; ++u) {
                    if (tail_tokens[u] == tok) {
                        found = u;
                        break;
                    }
                }
                if (found >= 0) {
                    tail_masks[found] |= bit;
                } else {
                    tail_tokens[tc] = tok;
                    tail_masks[tc]  = bit;
                    ++tc;
                }
            }
        }
        // The tail's rows in the page pool (physical page * 64 + row), as the union's blocks hold theirs.
#pragma unroll 1
        for (int u = 0; u < tc; ++u) {
            const int tok  = tail_tokens[u];
            tail_tokens[u] = (__ldg(&table[tok >> kPagedKVPageShift]) << kPagedKVPageShift) | (tok & kPagedKVPageMask);
        }
        *tail_count_p = tc;
    }
    __syncthreads();

    const int ucount     = *union_count_p;
    const int tcount     = *tail_count_p;

    // 1b. (kWide) Order the union by membership mask. In first-seen order a query's blocks are scattered over the tiles of
    // the others (adjacent queries share only about two thirds of their blocks), so it runs a full tile for one or
    // two of its own blocks: 157 active tiles a query where 128 would do. Grouped by mask (a counting sort, classes
    // in Gray order so neighbouring classes differ in one query), a query is active in little more than the tiles
    // its own blocks fill. The hash table is no longer needed: its space holds the unsorted copy.
    if constexpr (kWide) {
        std::uint16_t* t_lo  = reinterpret_cast<std::uint16_t*>(smem);
        std::uint8_t* t_hi   = reinterpret_cast<std::uint8_t*>(smem + 2 * kQuadUnionCap);
        std::int32_t* cls    = reinterpret_cast<std::int32_t*>(smem + 3 * kQuadUnionCap); // 16 class cursors
        // The sort is stable (a block's place inside its class is its place in the union), for the same reason the
        // union's own order is fixed. Elements 32 g .. 32 g + 31 are warp (g % kWarps)'s in pass g / kWarps: a lane's
        // rank among its warp's lanes of the same class comes from one match, the first lane of a class writes the
        // group's count, and sixteen threads turn the counts into each group's first destination. (The match is taken
        // again at the placement: sixteen ranks a thread are more than it is worth keeping in registers.)
        constexpr int kSortPasses = kQuadUnionCap / kThreads; // elements of the union a thread
        constexpr int kSortGroups = kSortPasses * kWarps;     // of 32 consecutive elements
        static_assert(kQuadUnionCap == kSortPasses * kThreads && 3 * kQuadUnionCap + 64 <= 8192 &&
                          kSortGroups * 16 <= 2048 && 10240 + kSortGroups * 16 * 2 <= kQuadHashBytes &&
                          kSortGroups * 16 % (4 * kThreads) == 0,
                      "the sort's tables fit the hash table's space");
        std::uint8_t* hist   = smem + 8192;                                    // [kSortGroups][16 classes]
        std::uint16_t* first = reinterpret_cast<std::uint16_t*>(smem + 10240); // [kSortGroups][16 classes]
        for (int i = tid; i < ucount; i += kThreads) {
            t_lo[i] = u_lo[i];
            t_hi[i] = u_hi[i];
        }
        if (tid < 16) { cls[tid] = 0; }
        for (int i = tid; i < kSortGroups * 4; i += kThreads) { reinterpret_cast<std::uint32_t*>(hist)[i] = 0U; }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < kSortPasses; ++p) {
            const int i         = tid + p * kThreads;
            const int c         = i < ucount ? static_cast<int>(t_hi[i] & 15) : 16; // 16: no element
            const unsigned same = __match_any_sync(FullMask, c);
            if (c < 16 && (same & ((1U << lane) - 1U)) == 0U) { // the class's first lane in this group
                hist[(p * kWarps + warp) * 16 + c] = static_cast<std::uint8_t>(__popc(same));
                atomicAdd(&cls[c], __popc(same));
            }
        }
        __syncthreads();
        if (tid == 0) {
            // The fifteen non-empty masks in Gray order, a nibble each (1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8).
            constexpr unsigned long long kGrayMasks = 0x89BAEFDC4576231ULL;
            int start = 0;
#pragma unroll 1
            for (int g = 0; g < 15; ++g) {
                const int m = static_cast<int>((kGrayMasks >> (4 * g)) & 15ULL);
                const int n = cls[m];
                cls[m]      = start;
                start += n;
            }
        }
        __syncthreads();
        if (tid < 16) {
            int at = cls[tid];
#pragma unroll 1
            for (int g = 0; g < kSortGroups; ++g) {
                first[g * 16 + tid] = static_cast<std::uint16_t>(at);
                at += hist[g * 16 + tid];
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < kSortPasses; ++p) {
            const int i          = tid + p * kThreads;
            const std::uint8_t h = i < ucount ? t_hi[i] : std::uint8_t{0};
            const int c          = i < ucount ? static_cast<int>(h & 15) : 16; // as above
            const unsigned same  = __match_any_sync(FullMask, c);
            if (c < 16) {
                const int dst = first[(p * kWarps + warp) * 16 + c] + __popc(same & ((1U << lane) - 1U));
                u_lo[dst]     = t_lo[i];
                u_hi[dst]     = h;
            }
        }
        __syncthreads();
    }
    const int block_toks = ucount * kRatio;
    const int total      = block_toks + tcount;
    const int tiles      = (total + kTile - 1) / kTile;

    // 2. Load & Hadamard-rotate all 4 queries into q_s (each warp loads its own 8 query rows).
    unsigned char* q_s    = smem;
    unsigned char* q_warp = q_s + warp * (group * kQRow);
    // qsum[gl][h]: -1152 times the sum of the FP16 query over K group 2 k_half + gl, for accumulator row row_a + 2 h
    // of this thread. With kWide, QK multiplies the query by the code bytes as 1024 + (code + 128) (one byte permute,
    // no subtraction) and starts each accumulator at that value: the same sum, with FP32 partials about ten times larger
    // (relative error of a group's dot product around 2e-6, far below the FP16 query's own rounding).
    float qsum[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    if (has_w) {
        const int q_row_a = (lane & 1) | (4 * ((lane >> 4) & 1)), q_k_half = (lane >> 3) & 1;
        for (int r = 0; r < group; ++r) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                v[k] = __bfloat162float(
                    q[(static_cast<std::size_t>(tw) * heads + kv_head * group + r) * kD + lane + 32 * k]);
            }
            normalized_hadamard_d256_inplace(v, lane);
            float gs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d       = lane + 32 * k;
                unsigned char* at = q_warp + swizzled(r, kQRow, d >> 3) + 2 * (d & 7);
                const __half h    = __float2half_rn(v[k]);
                *reinterpret_cast<__half*>(at) = h;
                gs[k >> 1] += __half2float(h); // dims lane + 32 k: K group k / 2
            }
            if constexpr (kWide) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) { gs[g] += __shfl_xor_sync(FullMask, gs[g], o); }
                }
                const float g0 = q_k_half ? gs[2] : gs[0], g1 = q_k_half ? gs[3] : gs[1];
                if (r == q_row_a) { qsum[0][0] = -1152.0f * g0; qsum[1][0] = -1152.0f * g1; }
                if (r == q_row_a + 2) { qsum[0][1] = -1152.0f * g0; qsum[1][1] = -1152.0f * g1; }
            }
        }
    }

    unsigned* sp16      = reinterpret_cast<unsigned*>(smem + 4 * group * kQRow + warp * kQuadSp16Bytes);
    unsigned char* bufK = smem + 4 * group * kQRow + kWarps * kQuadSp16Bytes;
    unsigned char* bufV = bufK + kTile * kQuadKvLd;

    // Cooperative 128-thread 2x uint4 loader (rows r0 in 0..7, r1 in 8..15, chunk ch in 0..15).
    const int r0 = tid >> 4;
    const int r1 = r0 + 8;
    const int ch = tid & 15;

    // Tile metadata, once a tile for the whole CTA. Warp 0 turns the union table into a tile's sixteen rows in the
    // page pool and each query's mask of its keys, and leaves them in the K tile's row padding (bytes 256..271 of a
    // 272-byte row, which no load and no product touches). Every thread then has its two row addresses and its
    // warp's mask from two shared-memory loads, where all four warps used to derive the same sixteen rows and
    // shuffle them to their loader lanes: with the loads, stores and barriers that was 29% of the kernel's time,
    // spent by every warp on every tile of the union whether the tile holds keys of its query or not.
    //   padding of row r, r < 8: the pool rows of tile rows r and r + 8;  row 8 + w: the valid-key mask of warp w;
    //   row 12: the tile rows inside the union (their scales are loaded, the others' are zero);
    //   row 13: the tile's value exponent (tile_exponent below).
    // Written in the second half of a tile for the tile after the next and read in the first half of the next
    // tile, so one slot is enough. A row past the end of the union reads row 0 of the pool: its scales are zero
    // and its keys are in no mask, so whatever it holds contributes exactly nothing.
    const auto k_pad = [&](int row) -> unsigned char* { return bufK + row * kQuadKvLd + kD; };
    const auto write_meta = [&](int tile_idx) { // warp 0
        const int row    = lane & 15;
        const int index  = tile_idx * kTile + row;
        const bool valid = index < total;
        int prow         = 0; // the row in the page pool: physical page * 64 + row in the page
        unsigned mask4   = 0U;
        if (valid) {
            if (index < block_toks) {
                const int bi       = index >> 2;
                const unsigned hi8 = static_cast<unsigned>(u_hi[bi]);
                const int place    = static_cast<int>(u_lo[bi]) | static_cast<int>((hi8 & 0xF0U) << 12);
                prow               = place * kRatio + (index & (kRatio - 1));
                mask4              = hi8 & 15U;
            } else {
                const int ti = index - block_toks;
                prow         = tail_tokens[ti];
                mask4        = static_cast<unsigned>(tail_masks[ti]);
            }
        }
        // As a byte offset into the key and value pools (a row is kD bytes; below 2^32 by the assert above).
        const unsigned pool_row = static_cast<unsigned>((kv_head + kv_heads * (prow >> kPagedKVPageShift)) *
                                                            kPagedKVPageSize + (prow & kPagedKVPageMask)) * kD;
        const bool first = lane < 16;
        unsigned votes[5];
#pragma unroll
        for (int w = 0; w < 4; ++w) { votes[w] = __ballot_sync(FullMask, first && (((mask4 >> w) & 1U) != 0U)); }
        votes[4] = __ballot_sync(FullMask, first && valid);
        if (first) { reinterpret_cast<unsigned*>(k_pad(row & 7))[row >> 3] = pool_row; }
        if (lane == 0) {
#pragma unroll
            for (int w = 0; w < 5; ++w) { *reinterpret_cast<unsigned*>(k_pad(8 + w)) = votes[w]; }
        }
    };
    const uint2* row_pair      = reinterpret_cast<const uint2*>(k_pad(r0));
    const unsigned* valid_word = reinterpret_cast<const unsigned*>(k_pad(8 + warp));
    // Warp 1 loads the tile's scales (lanes 0..15 the keys', 16..31 the values', a row a lane).
    const unsigned* scale_row  = reinterpret_cast<const unsigned*>(k_pad(lane & 7)) + ((lane >> 3) & 1);
    const unsigned* rows_inside = reinterpret_cast<const unsigned*>(k_pad(12));
    int* exponent_slot          = reinterpret_cast<int*>(k_pad(13));
    constexpr int kKeepExponent = -(1 << 30);
    // 2^u puts the tile's largest value scale at 2^7..2^8 (see the softmax). The same for all four queries, so warp
    // 1 works it out from the value scales it has just loaded (`scales`, in lanes 16..31) instead of every warp
    // from shared memory on every tile. kKeepExponent: no finite positive scale, the running exponent stays.
    const auto tile_exponent = [&](uint2 scales) -> int { // warp 1
        float own = 0.0f;
        if (lane >= 16) {
            const __half2 a = load_vec<__half2>(&scales.x), b = load_vec<__half2>(&scales.y);
            own = fmaxf(fmaxf(fabsf(__low2float(a)), fabsf(__high2float(a))),
                        fmaxf(fabsf(__low2float(b)), fabsf(__high2float(b))));
        }
        const float vmax = warp_max(own, FullMask);
        int u            = kKeepExponent;
        if (vmax > 0.0f && isfinite(vmax)) {
            const unsigned bits = __float_as_uint(vmax);
            const int exp_raw   = static_cast<int>((bits >> 23) & 0xFFU);
            if (exp_raw >= 1 && exp_raw <= 254) {
                u = 134 - exp_raw;
            } else {
                int x = 0;
                (void)frexpf(vmax, &x);
                u = 8 - x;
            }
        }
        return u;
    };

    const int qp       = (lane >> 2) & 3;
    const int hi       = (lane >> 4) & 1;
    const int pos      = (lane & 3) + 4 * hi;
    const int key_half = qp & 1;
    const int k_half   = qp >> 1;
    const int row_a    = (lane & 1) | (4 * hi);
    const int col_a    = 2 * ((lane >> 1) & 1);
    const int sm_row   = row_a | (2 * k_half); // all 32 lanes cover rows 0..7, 4 lanes/row
    const int sm_k0    = key_half * 8 + col_a;
    const int sm_h2_0  = sm_k0 >> 1;

    float o[8][8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { o[b][e] = 0.0f; }
    }
    // kWide: what PV's offset has added to each accumulator (see PV), accumulated the way they are.
    float offs[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { offs[e] = 0.0f; }
    float m_run = -CUDART_INF_F, l_run = 0.0f;
    int u_cur            = 0;
    const float scale_l2 = scale * Log2E;

    // Per-thread addresses of the tile loop, fixed for the whole CTA. K and V tiles are laid out with a 272-byte row
    // stride (kQuadKvLd), so chunk c of row r is at r * 272 + 16 c: an affine address (every load below is a base
    // register plus a constant) on which the kernel's access patterns are conflict-free: (r + c) mod 8 names the bank
    // group. The query rows keep their XOR swizzle (no room for a wider stride); its eight chunk offsets are hoisted.
    const int key_b            = key_half * 8 + pos;
    const unsigned char* kbase = bufK + key_b * kQuadKvLd + 128 * k_half;
    const unsigned char* qrow  = q_warp + pos * kQRow + 256 * k_half;
    const unsigned char* qptr[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { qptr[j] = qrow + (((j ^ pos) & 7) << 4); }
    // PV: accumulator b of a thread holds dim block b ^ k_half of its 64 dims, so quadpairs 128 dims apart read
    // different words of their chunks and the 32 lanes of each 4-byte load fall on 32 different banks.
    const unsigned char* vbase = bufV + (lane & 3) * kQuadKvLd + qp * 64 + 4 * hi;
    const int vflip            = 8 * k_half;
    uint4* kst0 = reinterpret_cast<uint4*>(bufK + r0 * kQuadKvLd) + ch;
    uint4* kst1 = reinterpret_cast<uint4*>(bufK + r1 * kQuadKvLd) + ch;
    uint4* vst0 = reinterpret_cast<uint4*>(bufV + r0 * kQuadKvLd) + ch;
    uint4* vst1 = reinterpret_cast<uint4*>(bufV + r1 * kQuadKvLd) + ch;
    // kWide: the value rows of keys 4..7 and 12..15 of a tile are stored as 127 - code instead of code + 128 (see PV).
    const unsigned vflip_bytes = (kWide && (r0 & 4) != 0) ? 0x7F7F7F7Fu : 0x80808080u;

    // A tile's keys, values and scales are requested during the previous tile's QK and softmax and held in registers
    // through its PV. Keys and scales are stored right after it; the values, which PV is still reading in other
    // warps, at the start of their own tile, behind the barrier. The loop starts one tile early (i = -1, no
    // products) to bring in tile 0 the same way.
    unsigned cur_valid = 0U;
    if (warp == 0) { write_meta(0); }
    __syncthreads();

    bool first_active = true;
    uint4 pv0 = make_uint4(0, 0, 0, 0), pv1 = make_uint4(0, 0, 0, 0); // this tile's values, loaded a tile ago
    for (int i = -1; i < tiles; ++i) {
        const int s  = i & 1;
        const int ns = s ^ 1;
        if (i >= 0) {
            *vst0 = pv0;
            *vst1 = pv1;
        }

        const __half* vs  = vs_s + s * 64;
        const bool active = has_w && (cur_valid != 0U);

        float al_a = 1.0f, al_b = 1.0f;
        bool rescale = false;
        if (active) {
            // QK: split K across k_half = qp >> 1 (2 groups per quadpair = 8 HMMA/warp), then 1 warp shuffle sum.
            // A stage at a time: a warp issues dependent instructions only every several cycles, so a product
            // waiting on its own load-and-widen chain leaves the tensor cores idle. Eight code words are loaded and
            // widened (independent chains), then their eight products run back to back, in the old order.
            float score[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { score[e] = 0.0f; }
#pragma unroll
            for (int gl = 0; gl < 2; ++gl) {
                const int g = 2 * k_half + gl;
                float acc[8];
#pragma unroll
                for (int cp = 0; cp < 2; ++cp) {
                    unsigned kcode[8], qa[16];
#pragma unroll
                    for (int ci = 0; ci < 2; ++ci) {
                        const int c4   = 2 * cp + ci;
                        const uint4 kw = *reinterpret_cast<const uint4*>(kbase + (4 * gl + c4) * 16);
                        const uint4 q0 = *reinterpret_cast<const uint4*>(qptr[2 * c4] + 128 * gl);
                        const uint4 q1 = *reinterpret_cast<const uint4*>(qptr[2 * c4 + 1] + 128 * gl);
                        kcode[4 * ci] = kw.x; kcode[4 * ci + 1] = kw.y; kcode[4 * ci + 2] = kw.z; kcode[4 * ci + 3] = kw.w;
                        qa[8 * ci] = q0.x; qa[8 * ci + 1] = q0.y; qa[8 * ci + 2] = q0.z; qa[8 * ci + 3] = q0.w;
                        qa[8 * ci + 4] = q1.x; qa[8 * ci + 5] = q1.y; qa[8 * ci + 6] = q1.z; qa[8 * ci + 7] = q1.w;
                    }
                    unsigned klo[8], khi[8];
                    if constexpr (kWide) {
                        pair_biased_n<8>(kcode, klo, khi);
                    } else {
                        widen_biased_n<8>(kcode, klo, khi);
                    }
                    // The first product starts the accumulators: at zero, or with kWide at -1152 qsum of their row.
                    if (cp == 0) {
                        hmma_first(acc, kWide ? qsum[gl][0] : 0.0f, kWide ? qsum[gl][1] : 0.0f, qa[0], qa[1], klo[0],
                                   khi[0]);
                    }
#pragma unroll
                    for (int w = cp == 0 ? 1 : 0; w < 8; ++w) { hmma<false>(acc, qa[2 * w], qa[2 * w + 1], klo[w], khi[w]); }
                }
                // This group's scale of the thread's four keys (two accumulator registers a key).
#pragma unroll
                for (int kq = 0; kq < 4; ++kq) {
                    const int key  = key_half * 8 + col_a + (kq & 1) + 4 * (kq >> 1);
                    const float sc = __half2float(ks_s[key * kGroups + g]);
                    const int e0   = (kq & 1) + 4 * (kq >> 1);
                    score[e0]      = __fmaf_rn(sc, acc[e0], score[e0]);
                    score[e0 + 2]  = __fmaf_rn(sc, acc[e0 + 2], score[e0 + 2]);
                }
            }
            // Each lane keeps four of its eight sums (rows row_a for k_half 0, row_a + 2 for k_half 1) and needs the
            // other half of the dimensions for them from lane ^ 8, which keeps the other four: one shuffle a kept
            // element.
            float kept[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e      = (j & 1) + 4 * (j >> 1);
                const float mine = k_half ? score[e + 2] : score[e];
                const float send = k_half ? score[e] : score[e + 2];
                kept[j]          = mine + __shfl_xor_sync(FullMask, send, 8);
            }

            const int u_slot = *exponent_slot;
            const int u_tile = (u_slot == kKeepExponent) ? u_cur : u_slot;
            // 2^u puts the tile's largest value scale at 2^7..2^8 before the FP16 rounding of p * vscale. A power of
            // two does not change that rounding, so the running exponent is kept while the tile's own is within
            // three of it (largest scale 2^4..2^11, far from FP16's limits): the accumulators then need no rescale.
            const int du     = u_tile - u_cur;
            const int u_next = (first_active || du > 3 || du < -3) ? u_tile : u_cur;

            // All-32-lane register-only online softmax (4 keys/lane, 4x fewer MUFU.EX2, ZERO score SMEM!).
            const unsigned mine_valid = cur_valid >> sm_k0; // keys sm_k0 + 0, 1, 4, 5
            const float s0 = (mine_valid & 1U) ? kept[0] : -CUDART_INF_F;
            const float s1 = (mine_valid & 2U) ? kept[1] : -CUDART_INF_F;
            const float s2 = (mine_valid & 16U) ? kept[2] : -CUDART_INF_F;
            const float s3 = (mine_valid & 32U) ? kept[3] : -CUDART_INF_F;
            float bm       = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            bm             = fmaxf(bm, __shfl_xor_sync(FullMask, bm, 2));
            bm             = fmaxf(bm, __shfl_xor_sync(FullMask, bm, 4));
            const float nm = fmaxf(m_run, bm);
            // kWide: a tile here has a key of this query, so nm is finite, and the launch only takes this instance
            // for a positive scale: an absent key (-inf) and an empty running maximum (-inf) then give exactly 0
            // from the exponential itself, with no test. It flushes to zero below 2^-126, where the other instance
            // spends five instructions an exponential on subnormal results: a probability that small is 0 in FP16
            // anyway and changes no running sum that holds the tile's maximum (1).
            float alpha, p0, p1, p2, p3;
            const float base = nm * scale_l2;
            if constexpr (kWide) {
                alpha = exp2_approx_ftz((m_run - nm) * scale_l2);
                p0    = exp2_approx_ftz(__fmaf_rn(s0, scale_l2, -base));
                p1    = exp2_approx_ftz(__fmaf_rn(s1, scale_l2, -base));
                p2    = exp2_approx_ftz(__fmaf_rn(s2, scale_l2, -base));
                p3    = exp2_approx_ftz(__fmaf_rn(s3, scale_l2, -base));
            } else {
                alpha = (m_run == -CUDART_INF_F || nm == -CUDART_INF_F) ? 0.0f : exp2_approx((m_run - nm) * scale_l2);
                p0    = (s0 == -CUDART_INF_F) ? 0.0f : exp2_approx(__fmaf_rn(s0, scale_l2, -base));
                p1    = (s1 == -CUDART_INF_F) ? 0.0f : exp2_approx(__fmaf_rn(s1, scale_l2, -base));
                p2    = (s2 == -CUDART_INF_F) ? 0.0f : exp2_approx(__fmaf_rn(s2, scale_l2, -base));
                p3    = (s3 == -CUDART_INF_F) ? 0.0f : exp2_approx(__fmaf_rn(s3, scale_l2, -base));
            }
            float bl         = (p0 + p1) + (p2 + p3);
            bl += __shfl_xor_sync(FullMask, bl, 2);
            bl += __shfl_xor_sync(FullMask, bl, 4);
            l_run                 = __fmaf_rn(l_run, alpha, bl);
            m_run                 = nm;
            const float my_al     = first_active ? 0.0f : alpha * fast_exp2i(u_next - u_cur);
            const float other_al  = __shfl_xor_sync(FullMask, my_al, 8);
            al_a                  = k_half ? other_al : my_al;
            al_b                  = k_half ? my_al : other_al;
            // The accumulators are rescaled only when some row's factor is not exactly 1 (a new maximum or a new
            // exponent): on most tiles none is.
            rescale               = __any_sync(FullMask, my_al != 1.0f) != 0;
            u_cur                 = u_next;
            first_active          = false;
            if constexpr (kWide) {
                // The tile's value scales are stored times 2^u_tile (below); the running exponent differs from it
                // by at most three, which goes on the probabilities before they are rounded to FP16.
                const float pk = fast_exp2i(u_next - u_tile);
                sp16[sm_row * 8 + sm_h2_0]     = pack_f16x2(p0 * pk, p1 * pk);
                sp16[sm_row * 8 + sm_h2_0 + 2] = pack_f16x2(p2 * pk, p3 * pk);
            } else {
                sp16[sm_row * 8 + sm_h2_0]     = pack_f16x2(p0, p1);
                sp16[sm_row * 8 + sm_h2_0 + 2] = pack_f16x2(p2, p3);
            }
        }

        // Request the next tile's keys, values and scales: they arrive during PV.
        uint4 nk0, nk1, nv0, nv1;
        uint2 nsc           = make_uint2(0, 0);
        unsigned next_valid = 0U;
        const bool more     = i + 1 < tiles;
        if (more) {
            const uint2 rows = *row_pair;
            next_valid       = *valid_word;
            const unsigned at0 = rows.x + 16U * static_cast<unsigned>(ch), at1 = rows.y + 16U * static_cast<unsigned>(ch);
            nk0 = __ldg(reinterpret_cast<const uint4*>(k_pages + at0));
            nk1 = __ldg(reinterpret_cast<const uint4*>(k_pages + at1));
            nv0 = __ldg(reinterpret_cast<const uint4*>(v_pages + at0));
            nv1 = __ldg(reinterpret_cast<const uint4*>(v_pages + at1));
            if (warp == 1) {
                const std::size_t at = static_cast<std::size_t>(*scale_row / kD) * kGroups;
                if (((*rows_inside >> (lane & 15)) & 1U) != 0U) {
                    nsc = __ldg(reinterpret_cast<const uint2*>((lane < 16 ? k_scales : v_scales) + at));
                }
            }
        }
        __syncthreads();

        if (active) {
            // PV: each quadpair qp owns 64 dims (1 V-scale group g = qp) -> o[8][8] = 64 regs!
            if (rescale) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { o[b][e] *= (e & 2) ? al_b : al_a; }
                }
                if constexpr (kWide) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { offs[e] *= (e & 2) ? al_b : al_a; }
                }
            }
            const uint4 pa0    = *reinterpret_cast<const uint4*>(sp16 + pos * 8);
            const uint4 pa1    = *reinterpret_cast<const uint4*>(sp16 + pos * 8 + 4);
            const unsigned pa[8] = {pa0.x, pa0.y, pa0.z, pa0.w, pa1.x, pa1.y, pa1.z, pa1.w};
            // A = FP16(p * vscale * 2^u). The tile's value scales lie by group (sixteen keys of a group side by
            // side): this quadpair's sixteen are two 16-byte loads. 2^u as an FP16 factor gives the same bits as
            // the FP32 product rounded once (a power of two only moves the exponent); outside FP16's normal range
            // (tiny scales, large u) the scales are scaled in FP32 as before.
            // kWide: the power of two is already in the two factors (the scales were stored times 2^u_tile, the
            // probabilities packed times 2^(u - u_tile)), which is the same A unless a probability is below FP16's
            // normal range, and one multiplication a pair here.
            const uint4 vq0 = *reinterpret_cast<const uint4*>(vs + qp * 16);
            const uint4 vq1 = *reinterpret_cast<const uint4*>(vs + qp * 16 + 8);
            const unsigned vq[8] = {vq0.x, vq0.y, vq0.z, vq0.w, vq1.x, vq1.y, vq1.z, vq1.w};
            unsigned a[4][2];
            if constexpr (kWide) {
#pragma unroll
                for (int h2 = 0; h2 < 8; ++h2) {
                    const __half2 av = __hmul2(*reinterpret_cast<const __half2*>(&pa[h2]),
                                               *reinterpret_cast<const __half2*>(&vq[h2]));
                    a[h2 >> 1][h2 & 1] = *reinterpret_cast<const unsigned*>(&av);
                }
            } else {
                const float up = fast_exp2i(u_cur);
                if (u_cur >= -14 && u_cur <= 15) {
                    const __half2 up2 = __float2half2_rn(up);
#pragma unroll
                    for (int h2 = 0; h2 < 8; ++h2) {
                        const __half2 av = __hmul2(*reinterpret_cast<const __half2*>(&pa[h2]),
                                                   __hmul2(*reinterpret_cast<const __half2*>(&vq[h2]), up2));
                        a[h2 >> 1][h2 & 1] = *reinterpret_cast<const unsigned*>(&av);
                    }
                } else {
#pragma unroll
                    for (int h2 = 0; h2 < 8; ++h2) {
                        const __half2 v2  = *reinterpret_cast<const __half2*>(&vq[h2]);
                        const __half2 vsu = __floats2half2_rn(__low2float(v2) * up, __high2float(v2) * up);
                        const __half2 av  = __hmul2(*reinterpret_cast<const __half2*>(&pa[h2]), vsu);
                        a[h2 >> 1][h2 & 1] = *reinterpret_cast<const unsigned*>(&av);
                    }
                }
            }
            // Eight products a stage, as in QK.
#pragma unroll
            for (int bh = 0; bh < 4; ++bh) {
                unsigned vcode[8];
#pragma unroll
                for (int bi = 0; bi < 2; ++bi) {
                    const unsigned char* vb = vbase + ((8 * (2 * bh + bi)) ^ vflip);
#pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        vcode[4 * bi + st] = *reinterpret_cast<const unsigned*>(vb + st * (4 * kQuadKvLd));
                    }
                }
                unsigned vlo[8], vhi[8];
                if constexpr (kWide) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { // word j: keys 4 st .. 4 st + 3 of the tile, st = j & 3
                        const unsigned top = (j & 1) ? 0x80808080u : 0u;
                        vlo[j]             = __byte_perm(vcode[j], top, 0x5140);
                        vhi[j]             = __byte_perm(vcode[j], top, 0x7362);
                    }
                } else {
                    widen_biased_n<8>(vcode, vlo, vhi);
                }
#pragma unroll
                for (int bi = 0; bi < 2; ++bi) {
#pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        hmma<true>(o[2 * bh + bi], a[st][0], a[st][1], vlo[4 * bi + st], vhi[4 * bi + st]);
                    }
                }
            }
            // kWide: the values went in as FP16 subnormals straight from their bytes, one byte permute a pair and
            // none of the 64 subtractions a tile of the exact widening: byte u under a zero byte is u * 2^-24, under
            // 0x80 it is -u * 2^-24. Keys 0..3 and 8..11 of a tile are stored as u = code + 128 and enter as
            // (code + 128) * 2^-24, keys 4..7 and 12..15 as u = 127 - code and enter as (code - 127) * 2^-24. Each
            // accumulator of a row therefore carries, besides its sum, 2^-24 times (128 A of the first keys - 127 A
            // of the second), the same for every dimension of the row: four more products against the two
            // constants accumulate exactly that, and the epilogue takes it out, and the 2^-24 with it.
            // The two signs matter. The tensor cores cut every addend off at the accumulator's last bit, towards
            // zero (measured: 1.65 ulp a step for addends of one sign). With +128 on every key the accumulators
            // grow to the full offset, 128 times the sum of A, and that loss runs to 2^-14 of it after 500 steps:
            // 0.3% of a result that is a small difference of large terms. With alternating signs the offset
            // stays the size of the sum itself and the cut-offs of the two halves cancel like the terms do.
            if constexpr (kWide) {
                const unsigned k_plus = 0x00800080u, k_minus = 0x807F807Fu; // FP16 pairs of 128 * 2^-24 and -127 * 2^-24
#pragma unroll
                for (int st = 0; st < 4; ++st) { hmma<true>(offs, a[st][0], a[st][1], (st & 1) ? k_minus : k_plus, (st & 1) ? k_minus : k_plus); }
            }
        }

        if (more) {
            *kst0 = biased_codes(nk0);
            *kst1 = biased_codes(nk1);
            pv0   = biased_codes(nv0, vflip_bytes);
            pv1   = biased_codes(nv1, vflip_bytes);
            if (warp == 1) {
                const int u = tile_exponent(nsc);
                if (lane < 16) {
                    reinterpret_cast<uint2*>(ks_s)[lane] = nsc;
                } else {
                    uint2 scaled = nsc;
                    if constexpr (kWide) { // the value scales times 2^u (FP32 product, rounded once)
                        if (u != kKeepExponent) {
                            const float up  = fast_exp2i(u);
                            const __half2 a = load_vec<__half2>(&nsc.x), b = load_vec<__half2>(&nsc.y);
                            const __half2 as = __floats2half2_rn(__low2float(a) * up, __high2float(a) * up);
                            const __half2 bs = __floats2half2_rn(__low2float(b) * up, __high2float(b) * up);
                            scaled           = make_uint2(load_vec<unsigned>(&as), load_vec<unsigned>(&bs));
                        }
                    }
                    store_value_scales(vs_s + ns * 64, lane - 16, scaled);
                }
                if (lane == 0) { *exponent_slot = u; }
            }
            if (warp == 0 && i + 2 < tiles) { write_meta(i + 2); }
            cur_valid = next_valid;
            __syncthreads();
        }
    }

    // 4. Direct per-warp epilogue (reusing q_warp as 4 KiB BF16 staging for coalesced uint4 stores; zero 4-warp merge!).
    if (has_w) {
        const float inv_my    = (l_run > 0.0f) ? (ldexpf(1.0f, (kWide ? 24 : 0) - u_cur) / l_run) : 0.0f;
        const float inv_other = __shfl_xor_sync(FullMask, inv_my, 8);
        const float inv_a     = k_half ? inv_other : inv_my;
        const float inv_b     = k_half ? inv_my : inv_other;
        auto* out_s           = reinterpret_cast<bf16*>(q_warp);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_a + (e & 2);
                const int d   = qp * 64 + (b ^ k_half) * 8 + col_a + (e & 1) + 4 * (e >> 2);
                const float f = (e & 2) ? inv_b : inv_a;
                const float x = kWide ? o[b][e] - offs[e] : o[b][e];
                out_s[row * kD + d] = __float2bfloat16_rn(x * f);
            }
        }
        __syncwarp();
        for (int r = 0; r < group; ++r) {
            bf16* dst_row = out + (static_cast<std::size_t>(tw) * heads + kv_head * group + r) * kD;
            reinterpret_cast<uint4*>(dst_row)[lane] = reinterpret_cast<const uint4*>(out_s + r * kD)[lane];
        }
    }
}

bool qsa_quad_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_SM70_QSA_QUAD");
        return v == nullptr || *v == '\0' || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// Calls of at least this many queries take the kWide instance of the quad kernel.
constexpr int kQuadWideMinQueries = 256;

template <int kHeads, int kKvHeads, bool kWide>
void launch_quad(const Tensor& q, const Tensor& positions, const Tensor& selected, const Tensor& counts, float scale,
                 const PagedKVLayerView& cache, Tensor& out, cudaStream_t stream) {
    constexpr int bytes = hmma_quad_smem_bytes();
    static_assert(bytes <= kMaxDynamicSharedBytes, "exceeds the target's per-block shared memory");
    const bool configured = cuda_device_value_once([&] {
        cudaError_t e = cudaFuncSetAttribute(wide_attention_hmma_quad_kernel<kHeads, kKvHeads, kWide>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (e == cudaSuccess) {
            e = cudaFuncSetAttribute(wide_attention_hmma_quad_kernel<kHeads, kKvHeads, kWide>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        return e == cudaSuccess;
    });
    if (!configured) { throw std::runtime_error("qsa wide attention quad (HMMA): cannot reserve shared memory"); }
    const dim3 grid(static_cast<unsigned>((q.ne[2] + 3) / 4), kKvHeads);
    wide_attention_hmma_quad_kernel<kHeads, kKvHeads, kWide><<<grid, kThreads, bytes, stream>>>(
        static_cast<const bf16*>(q.data), static_cast<const std::int8_t*>(cache.k_pages.data),
        static_cast<const std::int8_t*>(cache.v_pages.data), static_cast<const __half*>(cache.k_scale_pages.data),
        static_cast<const __half*>(cache.v_scale_pages.data), static_cast<const std::int32_t*>(cache.block_table.data),
        static_cast<const std::int32_t*>(positions.data), static_cast<const std::int32_t*>(selected.data),
        static_cast<const std::int32_t*>(counts.data), static_cast<int>(q.ne[2]), scale, static_cast<bf16*>(out.data));
}

template <int kHeads, int kKvHeads>
void run_quad(const Tensor& q, const Tensor& positions, const Tensor& selected, const Tensor& counts, float scale,
              const PagedKVLayerView& cache, Tensor& out, cudaStream_t stream) {
    if (q.ne[2] >= kQuadWideMinQueries && scale > 0.0f && std::isfinite(scale)) {
        launch_quad<kHeads, kKvHeads, true>(q, positions, selected, counts, scale, cache, out, stream);
    } else {
        launch_quad<kHeads, kKvHeads, false>(q, positions, selected, counts, scale, cache, out, stream);
    }
}

bool qsa_pair_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_SM70_QSA_PAIR");
        return v == nullptr || *v == '\0' || std::strcmp(v, "0") != 0;
    }();
    return on;
}

template <int kHeads, int kKvHeads>
void run_pair(const Tensor& q, const Tensor& positions, const Tensor& selected, const Tensor& counts, float scale,
              const PagedKVLayerView& cache, Tensor& out, cudaStream_t stream) {
    constexpr int bytes = hmma_pair_smem_bytes();
    static_assert(bytes <= kMaxDynamicSharedBytes, "exceeds the target's per-block shared memory");
    const bool configured = cuda_device_value_once([&] {
        cudaError_t e = cudaFuncSetAttribute(wide_attention_hmma_pair_kernel<kHeads, kKvHeads>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (e == cudaSuccess) {
            e = cudaFuncSetAttribute(wide_attention_hmma_pair_kernel<kHeads, kKvHeads>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        return e == cudaSuccess;
    });
    if (!configured) { throw std::runtime_error("qsa wide attention pair (HMMA): cannot reserve shared memory"); }
    const dim3 grid(static_cast<unsigned>((q.ne[2] + 1) / 2), kKvHeads);
    wide_attention_hmma_pair_kernel<kHeads, kKvHeads><<<grid, kThreads, bytes, stream>>>(
        static_cast<const bf16*>(q.data), static_cast<const std::int8_t*>(cache.k_pages.data),
        static_cast<const std::int8_t*>(cache.v_pages.data), static_cast<const __half*>(cache.k_scale_pages.data),
        static_cast<const __half*>(cache.v_scale_pages.data), static_cast<const std::int32_t*>(cache.block_table.data),
        static_cast<const std::int32_t*>(positions.data), static_cast<const std::int32_t*>(selected.data),
        static_cast<const std::int32_t*>(counts.data), static_cast<int>(q.ne[2]), scale, static_cast<bf16*>(out.data));
}

template <int Stages, int kHeads, int kKvHeads>
void run(const Tensor& q, const Tensor& positions, const Tensor& selected, const Tensor& counts, float scale,
         const PagedKVLayerView& cache, Tensor& out, cudaStream_t stream) {
    constexpr int bytes = hmma_smem_bytes<Stages>();
    static_assert(bytes <= kMaxDynamicSharedBytes, "exceeds the target's per-block shared memory");
    const bool configured = cuda_device_value_once([&] {
        cudaError_t e = cudaFuncSetAttribute(wide_attention_hmma_kernel<Stages, kHeads, kKvHeads>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (e == cudaSuccess) {
            e = cudaFuncSetAttribute(wide_attention_hmma_kernel<Stages, kHeads, kKvHeads>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        return e == cudaSuccess;
    });
    if (!configured) { throw std::runtime_error("qsa wide attention (HMMA): cannot reserve shared memory"); }
    const dim3 grid(static_cast<unsigned>(q.ne[2]), kKvHeads);
    wide_attention_hmma_kernel<Stages, kHeads, kKvHeads><<<grid, kThreads, bytes, stream>>>(
        static_cast<const bf16*>(q.data), static_cast<const std::int8_t*>(cache.k_pages.data),
        static_cast<const std::int8_t*>(cache.v_pages.data), static_cast<const __half*>(cache.k_scale_pages.data),
        static_cast<const __half*>(cache.v_scale_pages.data), static_cast<const std::int32_t*>(cache.block_table.data),
        static_cast<const std::int32_t*>(positions.data), static_cast<const std::int32_t*>(selected.data),
        static_cast<const std::int32_t*>(counts.data), scale, static_cast<bf16*>(out.data));
}

template <int kHeads, int kKvHeads>
void run_heads(const Tensor& q, const Tensor& positions, const Tensor& selected, const Tensor& counts, float scale,
               const PagedKVLayerView& cache, Tensor& out, std::int32_t sms, cudaStream_t stream) {
    constexpr bool two_ctas = 2 * (hmma_smem_bytes<1>() + 1024) <= kSharedBytesPerSm;
    if (two_ctas && q.ne[2] * kKvHeads >= sms) {
        run<1, kHeads, kKvHeads>(q, positions, selected, counts, scale, cache, out, stream);
    } else {
        run<2, kHeads, kKvHeads>(q, positions, selected, counts, scale, cache, out, stream);
    }
}

} // namespace

void qsa_attention_wide_hmma_launch(const Tensor& q, const Tensor& positions, const Tensor& selected,
                                    const Tensor& counts, float scale, const PagedKVLayerView& cache, Tensor& out,
                                    std::int32_t sms, cudaStream_t stream) {
    const int query_heads = q.ne[1], kv_heads = cache.num_kv_heads;
    if (query_heads == 24 && kv_heads == 2) {
        run_heads<24, 2>(q, positions, selected, counts, scale, cache, out, sms, stream);
    } else if (query_heads == 24 && kv_heads == 4) {
        run_heads<24, 4>(q, positions, selected, counts, scale, cache, out, sms, stream);
    } else if (query_heads == 16 && kv_heads == 2) {
        // The quad kernel packs a block's place in the page pool into 20 bits: 65,536 pages at most.
        const std::int64_t pool_rows = static_cast<std::int64_t>(cache.k_pages.ne[0]) * cache.k_pages.ne[1] *
                                       cache.k_pages.ne[2] * cache.k_pages.ne[3] / kD; // unused dims are 1
        const std::int64_t pool_pages = pool_rows / (static_cast<std::int64_t>(kv_heads) * kPagedKVPageSize);
        if (qsa_quad_enabled() && q.ne[2] >= 4 && pool_pages <= 65536) {
            run_quad<16, 2>(q, positions, selected, counts, scale, cache, out, stream);
        } else if (qsa_pair_enabled() && q.ne[2] >= 2) {
            run_pair<16, 2>(q, positions, selected, counts, scale, cache, out, stream);
        } else {
            run_heads<16, 2>(q, positions, selected, counts, scale, cache, out, sms, stream);
        }
    } else {
        throw std::invalid_argument("qsa wide attention (HMMA): no instance for these head counts");
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("qsa wide attention (HMMA): ") + cudaGetErrorString(error));
    }
}

} // namespace ninfer::ops::detail
