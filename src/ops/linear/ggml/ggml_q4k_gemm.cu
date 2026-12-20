// The prefill GGML Q4_K linear: more than kGgmlQ4kSmallTMaxTokens columns on the int8 tensor cores.
//
// The MMQ route (ggml_mmq.cuh) runs Muse Glimmer's shapes at 60-80 TOP/s on an RTX 3090. This route
// takes the same Q8_1-style activations (int8 codes, one FP32 scale xd per 32 values, so the same
// accuracy) and spends less per product: a row's sum of q * a over a sub-block is exact in int32,
// and adds d * xd * sum to the FP32 accumulator; a block's end subtracts dmin * sum_j m_j xd_j
// sum_j(a), from the per-sub-block xd * sum(a) the cast stores (its block total when every min is
// 1). Muse Glimmer's blocks are its INT4 QAT codes re-encoded with every sub-block scale and min 1
// (tools/convert/glimmer.py): a warp that finds all its rows' headers so accumulates the tensor
// cores' sums directly, and otherwise multiplies each by the sub-block's 6-bit scale.
//
// Measured on random Glimmer-shaped matrices against an FP64 oracle, the error matches MMQ's (5.6e-3
// relative); at 1,024 columns the FFN gate/up runs at 106 TOP/s against MMQ's 67. Per-256 activation
// scales ran faster (133 TOP/s) but raised Glimmer's KLD by a fifth; integer multipliers per 32 values
// under one FP32 scale per block (one multiply-add per product instead of a conversion and two FMAs)
// ran slower, as each product's sum then waits on its tensor-core op.
//
// Tiling: a CTA computes 128 rows by 128 columns; its 16 warps each own 32 rows (two m16 tiles) by
// 32 columns (four n8 tiles) over all of K, so no reduction crosses warps. A stage is half a Q4_K
// block (128 values): the rows' codes and block headers and the columns' codes and scales arrive by
// cp.async, kStages - 1 stages ahead. The codes' 16-byte chunks are swizzled so that a warp's
// fragment loads hit distinct banks. The fragment mapping is the small-T route's
// (ggml_q4k_small_t.cu): lane (g, l) takes code bytes qs[32 p + 8 l..+7] of a sub-block pair p, low
// nibbles for sub-block 2 p and high for 2 p + 1, and the eight activation bytes at the same offset.

#include "core/arena.h"
#include "core/device.h"
#include "ops/linear/ggml/ggml_blocks.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kBlockBytes  = 144;
constexpr int kRows        = 128; // weight rows per CTA
constexpr int kCols        = 128; // columns (tokens) per CTA
constexpr int kWarpsM      = 4;
constexpr int kThreads     = 512;
constexpr int kStages      = 3;
constexpr int kStageValues = 128; // half a block
constexpr int kStageSubs   = kStageValues / 32;
constexpr int kQuantWarps  = 8;

// One stage's shared memory, in bytes.
constexpr int kWCodesAt   = 0;                                  // [row][64]: the half block's codes
constexpr int kWHeaderAt  = kWCodesAt + kRows * 64;             // [row][16]: the block's header
constexpr int kXCodesAt   = kWHeaderAt + kRows * 16;            // [column][128]
constexpr int kXScaleAt   = kXCodesAt + kCols * kStageValues;   // [sub-block][column] xd
constexpr int kXMinAt     = kXScaleAt + kStageSubs * kCols * 4; // [column] the block's sum of xd * sum(a)
constexpr int kXSubAt     = kXMinAt + kCols * 4;                // [sub-block][column] xd * sum(a), the block's 8
constexpr int kStageBytes = kXSubAt + 8 * kCols * 4;
constexpr int kSmemBytes  = kStages * kStageBytes;
static_assert(kSmemBytes <= 99 * 1024, "the stages must fit an sm_86 CTA's shared memory");

// The 16-byte chunks the aux copies of a stage move: headers, sub-block sums, scales, block sums.
constexpr int kAuxHeaders = kRows;
constexpr int kAuxSubs    = 8 * kCols / 4;
constexpr int kAuxScales  = kStageSubs * kCols / 4;
constexpr int kAuxMins    = kCols / 4;
constexpr int kAuxChunks  = kAuxHeaders + kAuxSubs + kAuxScales + kAuxMins;
constexpr int kAuxSlots   = (kAuxChunks + kThreads - 1) / kThreads;

// The swizzled position of 16-byte chunk c of weight row r (four per row) and of column t (eight).
__device__ __forceinline__ int weight_chunk(int r, int c) { return c ^ (((r >> 1) & 1) << 1); }
__device__ __forceinline__ int column_chunk(int t, int c) { return c ^ ((t & 3) << 1); }

// Every sub-block scale and min of a header is 1: bytes 4-11 are 1 (scales and mins of sub-blocks
// 0-3, no high bits), bytes 12-15 0x11 (sub-blocks 4-7).
__device__ __forceinline__ bool unit_header(uint4 h) {
    return h.y == 0x01010101U && h.z == 0x01010101U && h.w == 0x11111111U;
}

// Sub-block j's 6-bit scale and min from a header (ggml's get_scale_min_k4).
__device__ __forceinline__ void scale_min(uint4 h, int j, int& sc, int& m) {
    const int i  = j & 3;
    const int a0 = static_cast<int>((h.y >> (8 * i)) & 0xFFU);
    const int a1 = static_cast<int>((h.z >> (8 * i)) & 0xFFU);
    const int a2 = static_cast<int>((h.w >> (8 * i)) & 0xFFU);
    sc = j < 4 ? (a0 & 63) : ((a2 & 0x0F) | ((a0 >> 6) << 4));
    m  = j < 4 ? (a1 & 63) : ((a2 >> 4) | ((a1 >> 6) << 4));
}

// One warp per (column, block): the Q8_1 cast's int8 codes and scale xd per sub-block (the values of
// ggml_quantize_q8_1_launch, in the column-minor layout the CTAs copy from); xd * sum(a) per sub-block
// and its block total. Columns from t to the padded count are zero. Layouts: codes
// [tp][k], scales and sub-block sums [k / 32][tp], block sums [k / 256][tp].
__global__ void __launch_bounds__(32 * kQuantWarps)
    q4k_gemm_quantize_kernel(const __nv_bfloat16* __restrict__ x, int k, int t, int tp,
                             std::int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xsub,
                             float* __restrict__ xmin) {
    const int warp   = static_cast<int>(blockIdx.x) * kQuantWarps + static_cast<int>(threadIdx.x) / 32;
    const int lane   = static_cast<int>(threadIdx.x) % 32;
    const int blocks = k / 256;
    if (warp >= tp * blocks) return;
    const int col = warp / blocks, block = warp % blocks;
    float v[8];
    if (col < t) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(col) * k + 256 * block + 8 * lane);
        const auto* h   = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(h[i]);
            v[2 * i]       = f.x;
            v[2 * i + 1]   = f.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0F;
    }
    // Sub-block j is lanes 4 j..4 j+3: the Q8_1 cast's codes and scale, from its lane-split form.
    int words[2];
    const float d = ggml::quantize_q8_1_part<4>(v, words);
    *reinterpret_cast<int2*>(xq + static_cast<std::size_t>(col) * k + 256 * block + 8 * lane) =
        make_int2(words[0], words[1]);
    int sum = 0;
#pragma unroll
    for (int w = 0; w < 2; ++w)
#pragma unroll
        for (int b = 0; b < 4; ++b) sum += static_cast<std::int8_t>((static_cast<unsigned>(words[w]) >> (8 * b)) & 0xFFU);
    sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
    sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
    const float sub = d * static_cast<float>(sum);
    float all       = (lane & 3) == 0 ? sub : 0.0F;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) all += __shfl_xor_sync(0xFFFFFFFFU, all, o);
    if ((lane & 3) == 0) {
        xd[static_cast<std::size_t>(8 * block + lane / 4) * tp + col]   = d;
        xsub[static_cast<std::size_t>(8 * block + lane / 4) * tp + col] = sub;
    }
    if (lane == 0) xmin[static_cast<std::size_t>(block) * tp + col] = all;
}

__global__ void __launch_bounds__(kThreads, 1)
    q4k_gemm_kernel(const std::uint8_t* __restrict__ w, const std::int8_t* __restrict__ xq,
                    const float* __restrict__ xd, const float* __restrict__ xsub, const float* __restrict__ xmin,
                    __nv_bfloat16* __restrict__ out, int n, int k, int t, int tp, bool residual) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, l = lane % 4;
    const int wm = warp % kWarpsM, wn = warp / kWarpsM;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    const int col0 = static_cast<int>(blockIdx.y) * kCols;
    const int blocks = k / 256;
    const int stages = 2 * blocks;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * kBlockBytes;

    // This thread's copies, addressed once; a stage adds its offset. Weight code chunk tid (row
    // tid / 4), column code chunks tid and tid + 512 (column c / 8), and aux chunks tid + 512 i.
    const std::uint8_t* wsrc;
    int wdst;
    {
        const int r = tid / 4, c = tid % 4;
        wsrc = w + static_cast<std::size_t>(row0 + r) * row_bytes + 16 + 16 * c;
        wdst = kWCodesAt + r * 64 + 16 * weight_chunk(r, c);
    }
    const std::int8_t* xsrc[2];
    int xdst[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int e = tid + kThreads * s, col = e / 8, c = e % 8;
        xsrc[s] = xq + static_cast<std::size_t>(col0 + col) * k + 16 * c;
        xdst[s] = kXCodesAt + col * kStageValues + 16 * column_chunk(col, c);
    }
    // Aux kinds: 0 header (advances a block per two stages), 1 sub-block sums and 3 block sums (the
    // same), 2 scales (kStageSubs rows per stage).
    int kind[kAuxSlots];
    const unsigned char* asrc[kAuxSlots];
    int adst[kAuxSlots];
#pragma unroll
    for (int a = 0; a < kAuxSlots; ++a) {
        int e   = tid + kThreads * a;
        kind[a] = -1;
        asrc[a] = nullptr;
        adst[a] = 0;
        if (e < kAuxHeaders) {
            kind[a] = 0;
            asrc[a] = w + static_cast<std::size_t>(row0 + e) * row_bytes;
            adst[a] = kWHeaderAt + 16 * e;
            continue;
        }
        e -= kAuxHeaders;
        if (e < kAuxSubs) {
            const int sub = e / 32, c = e % 32;
            kind[a] = 1;
            asrc[a] = reinterpret_cast<const unsigned char*>(xsub + static_cast<std::size_t>(sub) * tp + col0 + 4 * c);
            adst[a] = kXSubAt + sub * kCols * 4 + 16 * c;
            continue;
        }
        e -= kAuxSubs;
        if (e < kAuxScales) {
            const int gi = e / 32, c = e % 32;
            kind[a] = 2;
            asrc[a] = reinterpret_cast<const unsigned char*>(xd + static_cast<std::size_t>(gi) * tp + col0 + 4 * c);
            adst[a] = kXScaleAt + gi * kCols * 4 + 16 * c;
            continue;
        }
        e -= kAuxScales;
        if (e < kAuxMins) {
            kind[a] = 3;
            asrc[a] = reinterpret_cast<const unsigned char*>(xmin + col0 + 4 * e);
            adst[a] = kXMinAt + 16 * e;
        }
    }
    const auto issue = [&](int stage) {
        unsigned char* buf = smem + (stage % kStages) * kStageBytes;
        const int block = stage >> 1, half = stage & 1;
        ops::cp_async<16, Cache::cg>(buf + wdst, wsrc + static_cast<std::size_t>(block) * kBlockBytes + 64 * half);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            ops::cp_async<16, Cache::cg>(buf + xdst[s], xsrc[s] + static_cast<std::size_t>(stage) * kStageValues);
        }
#pragma unroll
        for (int a = 0; a < kAuxSlots; ++a) {
            if (kind[a] == 0) {
                ops::cp_async<16, Cache::cg>(buf + adst[a], asrc[a] + static_cast<std::size_t>(block) * kBlockBytes);
            } else if (kind[a] == 1) {
                ops::cp_async<16, Cache::cg>(buf + adst[a], asrc[a] + static_cast<std::size_t>(8 * block) * tp * 4);
            } else if (kind[a] == 2) {
                ops::cp_async<16, Cache::cg>(buf + adst[a],
                                             asrc[a] + static_cast<std::size_t>(kStageSubs * stage) * tp * 4);
            } else if (kind[a] == 3) {
                ops::cp_async<16, Cache::cg>(buf + adst[a], asrc[a] + static_cast<std::size_t>(block) * tp * 4);
            }
        }
    };
    // Row 16 m + 8 h + g of the warp's rows: its block header in a stage's buffer.
    const auto header = [&](const unsigned char* buf, int m, int h) {
        return *reinterpret_cast<const uint4*>(buf + kWHeaderAt + 16 * (wm * 32 + 16 * m + 8 * h + g));
    };
    const auto row_d = [&](const unsigned char* buf, int m, int h, int part) {
        const unsigned dd = *reinterpret_cast<const unsigned*>(buf + kWHeaderAt + 16 * (wm * 32 + 16 * m + 8 * h + g));
        return __half2float(__ushort_as_half(static_cast<unsigned short>(part ? dd >> 16 : dd & 0xFFFFU)));
    };

    // Per lane: rows wm * 32 + 16 m + 8 h + g, columns wn * 32 + 8 nt + 2 l + c; element i is
    // h = i >> 1, c = i & 1.
    float acc[2][4][4];
    int isum[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[m][nt][i]  = 0.0F;
                isum[m][nt][i] = 0;
            }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < stages) issue(s);
        cp_commit();
    }
    for (int s = 0; s < stages; ++s) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (s + kStages - 1 < stages) issue(s + kStages - 1);
        cp_commit();

        const unsigned char* buf = smem + (s % kStages) * kStageBytes;
        const int half           = s & 1;
        bool lane_unit           = true;
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) lane_unit = lane_unit && unit_header(header(buf, m, h));
        const bool unit = __all_sync(0xFFFFFFFFU, lane_unit);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint2 codes[2][2];
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wm * 32 + 16 * m + 8 * h + g;
                    const int c = 2 * p + (l >> 1);
                    codes[m][h] = *reinterpret_cast<const uint2*>(buf + kWCodesAt + r * 64 + 16 * weight_chunk(r, c) +
                                                                  8 * (l & 1));
                }
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const int js = 2 * p + sb; // sub-block of the stage
                unsigned b[4][2];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = wn * 32 + 8 * nt + g;
                    const int c   = 2 * js + (l >> 1);
                    const uint2 v = *reinterpret_cast<const uint2*>(buf + kXCodesAt + col * kStageValues +
                                                                    16 * column_chunk(col, c) + 8 * (l & 1));
                    b[nt][0]      = v.x;
                    b[nt][1]      = v.y;
                }
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int shift   = 4 * sb;
                    const unsigned a0 = (codes[m][0].x >> shift) & 0x0F0F0F0FU;
                    const unsigned a1 = (codes[m][1].x >> shift) & 0x0F0F0F0FU;
                    const unsigned a2 = (codes[m][0].y >> shift) & 0x0F0F0F0FU;
                    const unsigned a3 = (codes[m][1].y >> shift) & 0x0F0F0F0FU;
                    if (unit) {
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            ops::mma_s8(isum[m][nt][0], isum[m][nt][1], isum[m][nt][2], isum[m][nt][3], a0, a1, a2,
                                        a3, b[nt][0], b[nt][1]);
                        }
                    } else {
                        int sc[2], mn;
                        scale_min(header(buf, m, 0), 4 * half + js, sc[0], mn);
                        scale_min(header(buf, m, 1), 4 * half + js, sc[1], mn);
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int c4[4] = {0, 0, 0, 0};
                            ops::mma_s8(c4[0], c4[1], c4[2], c4[3], a0, a1, a2, a3, b[nt][0], b[nt][1]);
#pragma unroll
                            for (int i = 0; i < 4; ++i) isum[m][nt][i] += sc[i >> 1] * c4[i];
                        }
                    }
                }
                {
                    // The sub-block ends: d * xd * sum.
                    const float* scale = reinterpret_cast<const float*>(buf + kXScaleAt + js * kCols * 4);
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const float d0 = row_d(buf, m, 0, 0), d1 = row_d(buf, m, 1, 0);
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const float2 x = *reinterpret_cast<const float2*>(scale + wn * 32 + 8 * nt + 2 * l);
                            acc[m][nt][0] = fmaf(d0 * x.x, static_cast<float>(isum[m][nt][0]), acc[m][nt][0]);
                            acc[m][nt][1] = fmaf(d0 * x.y, static_cast<float>(isum[m][nt][1]), acc[m][nt][1]);
                            acc[m][nt][2] = fmaf(d1 * x.x, static_cast<float>(isum[m][nt][2]), acc[m][nt][2]);
                            acc[m][nt][3] = fmaf(d1 * x.y, static_cast<float>(isum[m][nt][3]), acc[m][nt][3]);
#pragma unroll
                            for (int i = 0; i < 4; ++i) isum[m][nt][i] = 0;
                        }
                    }
                }
            }
        }
        if (half == 1) {
            // The block's mins: dmin * sum_j m_j xd_j sum_j(a), the block's total when every min is 1.
            const float* total = reinterpret_cast<const float*>(buf + kXMinAt);
            const float* sub   = reinterpret_cast<const float*>(buf + kXSubAt);
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float dmin = row_d(buf, m, h, 1);
                    if (unit) {
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const float2 x = *reinterpret_cast<const float2*>(total + wn * 32 + 8 * nt + 2 * l);
                            acc[m][nt][2 * h]     = fmaf(-dmin, x.x, acc[m][nt][2 * h]);
                            acc[m][nt][2 * h + 1] = fmaf(-dmin, x.y, acc[m][nt][2 * h + 1]);
                        }
                    } else {
                        const uint4 hd = header(buf, m, h);
                        float mins[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            int sc, mn;
                            scale_min(hd, j, sc, mn);
                            mins[j] = static_cast<float>(mn);
                        }
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            float2 x = make_float2(0.0F, 0.0F);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float2 sj = *reinterpret_cast<const float2*>(sub + j * kCols + wn * 32 + 8 * nt + 2 * l);
                                x.x = fmaf(mins[j], sj.x, x.x);
                                x.y = fmaf(mins[j], sj.y, x.y);
                            }
                            acc[m][nt][2 * h]     = fmaf(-dmin, x.x, acc[m][nt][2 * h]);
                            acc[m][nt][2 * h + 1] = fmaf(-dmin, x.y, acc[m][nt][2 * h + 1]);
                        }
                    }
                }
        }
    }
    cp_wait<0>();

#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = row0 + wm * 32 + 16 * m + 8 * (i >> 1) + g;
                const int col = col0 + wn * 32 + 8 * nt + 2 * l + (i & 1);
                if (col >= t) continue;
                __nv_bfloat16* dst = out + static_cast<std::size_t>(col) * n + row;
                float v            = acc[m][nt][i];
                if (residual) v += __bfloat162float(*dst);
                *dst = __float2bfloat16_rn(v);
            }
}

struct GemmScratch {
    std::int8_t* codes;
    float* scales;
    float* sub_sums;
    float* block_sums;
};

std::int32_t padded_columns(std::int32_t t) { return (t + kCols - 1) / kCols * kCols; }

template <class Arena>
GemmScratch allocate_scratch(Arena& arena, std::int32_t k, std::int32_t t) {
    const std::size_t tp = static_cast<std::size_t>(padded_columns(t));
    GemmScratch s{};
    s.codes      = static_cast<std::int8_t*>(arena.alloc_bytes(tp * k, 256).data);
    s.scales     = static_cast<float*>(arena.alloc_bytes(tp * (k / 32) * sizeof(float), 256).data);
    s.sub_sums   = static_cast<float*>(arena.alloc_bytes(tp * (k / 32) * sizeof(float), 256).data);
    s.block_sums = static_cast<float*>(arena.alloc_bytes(tp * (k / 256) * sizeof(float), 256).data);
    return s;
}

} // namespace

std::size_t ggml_q4k_gemm_workspace_bytes(std::int32_t k, std::int32_t t) {
    const std::size_t tp = static_cast<std::size_t>(padded_columns(t));
    const auto round     = [](std::size_t b) { return (b + 255) / 256 * 256; };
    return round(tp * k) + round(tp * (k / 32) * 4) + round(tp * (k / 32) * 4) + round(tp * (k / 256) * 4) + 1024;
}

bool ggml_q4k_gemm_supported(std::int32_t n, std::int32_t k, std::int32_t t) {
    return t > kGgmlQ4kSmallTMaxTokens && n % kRows == 0 && k % 256 == 0 && ggml_q4k_small_t_registered(n, k);
}

void ggml_q4k_gemm_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                          std::int32_t k, std::int32_t t, bool residual, WorkspaceArena& workspace,
                          cudaStream_t stream) {
    if (!ggml_q4k_gemm_supported(n, k, t)) {
        throw std::invalid_argument("ggml Q4_K GEMM: unsupported shape");
    }
    auto scope            = workspace.scope();
    const auto scratch    = allocate_scratch(workspace, k, t);
    const std::int32_t tp = padded_columns(t);
    const int warps       = tp * (k / 256);
    q4k_gemm_quantize_kernel<<<(warps + kQuantWarps - 1) / kQuantWarps, 32 * kQuantWarps, 0, stream>>>(
        x, k, t, tp, scratch.codes, scratch.scales, scratch.sub_sums, scratch.block_sums);
    // Above 48 KB of dynamic shared memory a kernel must opt in, per function and device.
    configure_cuda_device_once([] {
        return cudaFuncSetAttribute(q4k_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
    });
    const dim3 grid(static_cast<unsigned>(n / kRows), static_cast<unsigned>(tp / kCols));
    q4k_gemm_kernel<<<grid, kThreads, kSmemBytes, stream>>>(w, scratch.codes, scratch.scales, scratch.sub_sums,
                                                            scratch.block_sums, out, n, k, t, tp, residual);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
