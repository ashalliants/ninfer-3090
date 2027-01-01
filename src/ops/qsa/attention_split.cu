// QSA attention, split route (launch.h): calls too narrow to fill the SMs split each column's key
// list; D256, one instance per registered (Hq, Hkv) pair and cache format (launch.h, kv_codec.cuh).
// Adapted from Infernix fd2aa93c9f8bc716d7ec1fea3c36abba067ad8de src/ops/qsa/qsa_prompt.cu and
// src/ops/qsa/qsa.cu (Apache-2.0): one CTA per (split, KV head, column) computes the KV head's
// query heads padded to 16 MMA rows, each warp sweeping its own 16-token tiles with its own online
// softmax, merged at the end; splits of the key list are merged by a second kernel. Modified for
// NInfer: sm_86 m16n8k16 FP16 MMA throughout. QK multiplies the FP16 Hadamard-prepared query by
// the exact FP16 key codes (a dimension order chosen so each thread's fragment is one 32-bit word
// of codes) and applies the key group scales to the FP32 partials; PV multiplies probabilities
// pre-scaled by the value group scales by exact FP16 value codes read with ldmatrix.trans. Packed
// 4-bit rows are staged as stored and expand in registers.

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/smem_limit.h"
#include "ops/common/warp.cuh"
#include "ops/linear/common/sm70_tensor_core.h"
#include "ops/qsa/kv_codec.cuh"
#include "ops/qsa/launch.h"

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kD        = kQsaHeadDim;
constexpr int kR        = kQsaBlockTokens;
constexpr int kTop      = kQsaTopBlocks;
constexpr int kWarps    = 4;
constexpr int kThreads  = 32 * kWarps;
constexpr int kTile     = 16; // tokens per warp tile
constexpr int kMaxTiles = (kQsaMaxAttended + kTile - 1) / kTile;
constexpr int kQRow     = kD + 16;   // FP16 elements per staged query row
constexpr int kGroups   = kD / 64;   // key scale groups per row
constexpr unsigned kAll = 0xffffffffU;
constexpr float kLog2e  = 1.4426950408889634F;

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("qsa ") + what + ": " + cudaGetErrorString(error));
    }
}

// The 16 spare bytes of a code row keep a warp's fragment loads on distinct banks.
template <typename Kv>
struct alignas(16) Stage {
    std::int8_t k[kTile][Kv::kKeyBytes + 16];
    std::int8_t v[kTile][Kv::kValueBytes + 16];
    __half k_scale[kTile][Kv::kKeyGroups];
    __half v_scale[kTile][Kv::kValueGroups];
};

// kGroup: the query heads per KV head (12, 6 or 8), padded to 16 MMA rows.
template <typename Kv, int Stages, int kGroup>
struct Shared {
    __half q[16][kQRow];
    union {
        Stage<Kv> stage[kWarps][Stages];
        float merge[2][kGroup][kD]; // two warps' output rows during the merge rounds
    };
    float row_max[kWarps][16];
    float row_sum[kWarps][16];
};

// Four signed INT8 codes (one word) to two FP16 pairs: bytes (sel) placed over the exponent of
// 1024 after a bias of 128, then 1152 subtracted. Exact for every code.
__device__ __forceinline__ unsigned codes_to_half2(unsigned biased, unsigned selector) {
    const unsigned raw = __byte_perm(biased, 0x64646464U, selector);
    __half2 h          = *reinterpret_cast<const __half2*>(&raw);
    h                  = __hsub2(h, __half2half2(__ushort_as_half(0x6480))); // 1152
    return *reinterpret_cast<const unsigned*>(&h);
}

#if defined(NINFER_SM70)
// Code byte k of a word already XORed with 0x80808080 (so the byte is code + 128) as an exact FP32:
// the bits 0x4B0000uu are 2^23 + u, and 2^23 + 128 off that is the code. Two full-rate
// instructions, where I2F runs at a quarter of the FP32 rate on Volta.
__device__ __forceinline__ float biased_code_to_float(unsigned biased, unsigned k) {
    return __int_as_float(static_cast<int>(__byte_perm(biased, 0x4B000000U, 0x7540U | k))) - 8388736.0F;
}
#endif

__device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

// The token at index i of a column's attended list: the selected blocks' tokens, then the tail.
__device__ __forceinline__ int attended_position(const std::int32_t* __restrict__ ids, int count,
                                                 int tail_begin, int length, int i) {
    if (i >= length) { return -1; }
    const int block_tokens = count * kR;
    if (i < block_tokens) { return ids[i / kR] * kR + (i % kR); }
    return tail_begin + (i - block_tokens);
}

struct Planes {
    const std::int8_t* k;
    const std::int8_t* v;
    const __half* k_scale;
    const __half* v_scale;
    const std::int32_t* table;
};

// Stage tile `tile` of the list into `st` (zero-filled past the list).
template <typename Kv, int kHkv>
__device__ __forceinline__ void stage_tile(Stage<Kv>& st, const Planes& planes, int kv_head,
                                           const std::int32_t* __restrict__ ids, int count,
                                           int tail_begin, int length, int tile, int lane) {
    // Lanes 0..15 resolve the tile's tokens to cache rows.
    int row = 0, live = 0;
    if (lane < kTile) {
        const int position = attended_position(ids, count, tail_begin, length, tile * kTile + lane);
        if (position >= 0) {
            const int page = paged_kv_physical_page(planes.table, position);
            row  = (page * kHkv + kv_head) * kPagedKVPageSize + (position & kPagedKVPageMask);
            live = 1;
        }
    }
#if defined(NINFER_SM70)
    // Volta emulates cp.async as a copy, each a load the store then waits on: issue every load of
    // the tile first (same bytes, zeros past the list), then store them.
    {
        uint4 kc[8], vc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int chunk = lane + 32 * j;
            const int token = chunk >> 4, part = chunk & 15;
            const int r     = __shfl_sync(kAll, row, token);
            const int ok    = __shfl_sync(kAll, live, token);
            const std::int64_t offset = static_cast<std::int64_t>(r) * kD + part * 16;
            kc[j] = ok ? *reinterpret_cast<const uint4*>(planes.k + offset) : make_uint4(0, 0, 0, 0);
            vc[j] = ok ? *reinterpret_cast<const uint4*>(planes.v + offset) : make_uint4(0, 0, 0, 0);
        }
        const int token = lane & 15;
        const int r     = __shfl_sync(kAll, row, token);
        const int ok    = __shfl_sync(kAll, live, token);
        const std::int64_t offset = static_cast<std::int64_t>(r) * kGroups;
        const __half* scales      = lane < 16 ? planes.k_scale : planes.v_scale;
        const uint2 sc = ok ? *reinterpret_cast<const uint2*>(scales + offset) : make_uint2(0, 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int chunk = lane + 32 * j;
            const int tk = chunk >> 4, part = chunk & 15;
            *reinterpret_cast<uint4*>(&st.k[tk][part * 16]) = kc[j];
            *reinterpret_cast<uint4*>(&st.v[tk][part * 16]) = vc[j];
        }
        *reinterpret_cast<uint2*>(lane < 16 ? &st.k_scale[token][0] : &st.v_scale[token][0]) = sc;
    }
    return;
#endif
    // Codes: 16 tokens x 256 B per INT8 plane (128 B packed) = 256 (128) chunks of 16 B. Planes with
    // rows of one size share the row lookups.
    const auto copy_codes = [&]<int RowBytes, bool Keys, bool Values>() {
        constexpr int kParts = RowBytes / 16;
#pragma unroll
        for (int j = 0; j < kTile * kParts / 32; ++j) {
            const int chunk = lane + 32 * j;
            const int token = chunk / kParts, part = chunk % kParts;
            const int r     = __shfl_sync(kAll, row, token);
            const int ok    = __shfl_sync(kAll, live, token);
            const std::int64_t offset = static_cast<std::int64_t>(r) * RowBytes + part * 16;
            if constexpr (Keys) { cp_async_zfill<16>(&st.k[token][part * 16], planes.k + offset, ok ? 16 : 0); }
            if constexpr (Values) { cp_async_zfill<16>(&st.v[token][part * 16], planes.v + offset, ok ? 16 : 0); }
        }
    };
    if constexpr (Kv::kKeyBytes == Kv::kValueBytes) {
        copy_codes.template operator()<Kv::kKeyBytes, true, true>();
    } else {
        copy_codes.template operator()<Kv::kKeyBytes, true, false>();
        copy_codes.template operator()<Kv::kValueBytes, false, true>();
    }
    // Scales: 2 B per token and group.
    {
        const int token = lane & 15;
        const int r     = __shfl_sync(kAll, row, token);
        const int ok    = __shfl_sync(kAll, live, token);
        if (lane < 16) {
            cp_async_zfill<8>(&st.k_scale[token][0], planes.k_scale + static_cast<std::int64_t>(r) * Kv::kKeyGroups,
                              ok ? 8 : 0);
        } else {
            constexpr int kBytes = 2 * Kv::kValueGroups;
            cp_async_zfill<kBytes>(&st.v_scale[token][0],
                                   planes.v_scale + static_cast<std::int64_t>(r) * Kv::kValueGroups, ok ? kBytes : 0);
        }
    }
}

template <typename Kv, int Stages, int kHq, int kHkv>
__global__ void __launch_bounds__(kThreads)
    attention_kernel(const bf16* __restrict__ q, const std::int32_t* __restrict__ positions,
                     const std::int32_t* __restrict__ selected,
                     const std::int32_t* __restrict__ counts, Planes planes, float scale_log2,
                     int tiles_per_split, float* __restrict__ partial, bf16* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int kGroup = kHq / kHkv;
    static_assert(kGroup * kHkv == kHq && kGroup <= 16, "a KV head's query heads fill at most 16 MMA rows");
    auto& sh            = *reinterpret_cast<Shared<Kv, Stages, kGroup>*>(smem_raw);
    const int split     = blockIdx.x;
    const int kv_head   = blockIdx.y;
    const int column    = blockIdx.z;
    const int splits    = gridDim.x;
    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int g         = lane >> 2;
    const int quad      = lane & 3;

    const int p          = positions[column];
    const int n          = (p + 1) / kR;
    const int count      = counts[column];
    const int tail_begin = n * kR;
    const int length     = count * kR + (p + 1 - tail_begin);
    const int tiles      = (length + kTile - 1) / kTile;
    const int tile_begin = split * tiles_per_split;
    const int tile_end   = min(tiles, tile_begin + tiles_per_split);
    const std::int32_t* ids = selected + static_cast<std::int64_t>(column) * kTop;

    // A split past the column's last tile (most of them at short contexts: the split count is set
    // for the longest list) would only stage the query, merge empty rows and store (-inf, 0): the
    // merge skips a split by that maximum and reads nothing else of it. Store just that.
    if (splits > 1 && tile_begin >= tiles) {
        if (static_cast<int>(threadIdx.x) < kGroup) {
            const std::int64_t row = (static_cast<std::int64_t>(column) * splits + split) * kHq +
                                     kv_head * kGroup + static_cast<int>(threadIdx.x);
            const std::int64_t stats_offset = static_cast<std::int64_t>(gridDim.z) * splits * kHq * kD;
            partial[stats_offset + 2 * row]     = -CUDART_INF_F;
            partial[stats_offset + 2 * row + 1] = 0.0F;
        }
        return;
    }

    // Query rows: Hadamard-prepared, FP16; rows kGroup..15 are zero.
#if defined(NINFER_SM70)
    // The warp's rows' loads first, then their transforms (one latency instead of one per row).
    {
        float values[16 / kWarps][8];
#pragma unroll
        for (int i = 0; i < 16 / kWarps; ++i) {
            const int r = warp + kWarps * i;
            const bf16* row = q + (static_cast<std::int64_t>(column) * kHq + kv_head * kGroup + min(r, kGroup - 1)) * kD;
#pragma unroll
            for (int j = 0; j < 8; ++j) { values[i][j] = r < kGroup ? __bfloat162float(row[lane + 32 * j]) : 0.0F; }
        }
#pragma unroll
        for (int i = 0; i < 16 / kWarps; ++i) {
            const int r = warp + kWarps * i;
            if (r < kGroup) {
                normalized_hadamard_d256_inplace(values[i], lane);
#pragma unroll
                for (int j = 0; j < 8; ++j) { sh.q[r][lane + 32 * j] = __float2half_rn(values[i][j]); }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) { sh.q[r][lane + 32 * j] = __float2half_rn(0.0F); }
            }
        }
    }
#else
    for (int r = warp; r < 16; r += kWarps) {
        if (r < kGroup) {
            const bf16* row = q + (static_cast<std::int64_t>(column) * kHq + kv_head * kGroup + r) * kD;
            float values[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { values[j] = __bfloat162float(row[lane + 32 * j]); }
            normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) { sh.q[r][lane + 32 * j] = __float2half_rn(values[j]); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { sh.q[r][lane + 32 * j] = __float2half_rn(0.0F); }
        }
    }
#endif
    __syncthreads();

    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { o[i][e] = 0.0F; }
    }
    float m_lo = -CUDART_INF_F, m_hi = -CUDART_INF_F; // running max of rows g and g + 8 (log2 units)
    float l_lo = 0.0F, l_hi = 0.0F;           // this thread's partial row sums

    Stage<Kv>* stages = sh.stage[warp];
    int issued    = tile_begin + warp;
#pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        if (issued + s * kWarps < tile_end) {
            stage_tile<Kv, kHkv>(stages[s], planes, kv_head, ids, count, tail_begin, length,
                       issued + s * kWarps, lane);
        }
        cp_commit();
    }
    int slot = 0;
    for (int tile = tile_begin + warp; tile < tile_end; tile += kWarps) {
        if constexpr (Stages > 1) {
            const int ahead = tile + (Stages - 1) * kWarps;
            if (ahead < tile_end) {
                stage_tile<Kv, kHkv>(stages[(slot + Stages - 1) % Stages], planes, kv_head, ids, count,
                           tail_begin, length, ahead, lane);
            }
            cp_commit();
            cp_wait<Stages - 1>();
        } else {
            stage_tile<Kv, kHkv>(stages[0], planes, kv_head, ids, count, tail_begin, length, tile, lane);
            cp_commit();
            cp_wait<0>();
        }
        __syncwarp();
        const Stage<Kv>& st = stages[slot];

        // S = Q K^T over 16 tokens, group by group.
        float s_acc[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
#if defined(NINFER_SM70)
        // sm_70 has no m16n8k16 MMA: its emulation (volta_compat.cuh) costs a call, 32 shuffles and
        // the unpacks per MMA. This computes each lane's outputs directly with the emulation's
        // arithmetic: output (row, token) of a group is one FMA chain over the group's 64
        // dimensions in order from 0 (an MMA step's k order is dimensions 4 tp .. 4 tp + 3 for tp =
        // 0..3), and the FP16 query and the codes convert to FP32 exactly either way.
        // c[nt][e]: row g (e < 2) or g + 8, token 8 nt + 2 quad + (e & 1), as the fragments.
        const int tok[4] = {2 * quad, 2 * quad + 1, 8 + 2 * quad, 9 + 2 * quad};
#pragma unroll 1
        for (int group = 0; group < kGroups; ++group) {
            float c[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll 4
            for (int d4 = 0; d4 < 16; ++d4) {
                const int d    = 64 * group + 4 * d4;
                const uint2 lo = *reinterpret_cast<const uint2*>(&sh.q[g][d]);
                const uint2 hi = *reinterpret_cast<const uint2*>(&sh.q[g + 8][d]);
                const float2 l01 = __half22float2(*reinterpret_cast<const __half2*>(&lo.x));
                const float2 l23 = __half22float2(*reinterpret_cast<const __half2*>(&lo.y));
                const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&hi.x));
                const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&hi.y));
                const float ql[4] = {l01.x, l01.y, l23.x, l23.y};
                const float qh[4] = {h01.x, h01.y, h23.x, h23.y};
                unsigned w[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) { w[k] = *reinterpret_cast<const unsigned*>(&st.k[tok[k]][d]) ^ 0x80808080U; }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float kv[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        kv[k] = biased_code_to_float(w[k], static_cast<unsigned>(j));
                    }
                    c[0][0] = fmaf(ql[j], kv[0], c[0][0]);
                    c[0][1] = fmaf(ql[j], kv[1], c[0][1]);
                    c[0][2] = fmaf(qh[j], kv[0], c[0][2]);
                    c[0][3] = fmaf(qh[j], kv[1], c[0][3]);
                    c[1][0] = fmaf(ql[j], kv[2], c[1][0]);
                    c[1][1] = fmaf(ql[j], kv[3], c[1][1]);
                    c[1][2] = fmaf(qh[j], kv[2], c[1][2]);
                    c[1][3] = fmaf(qh[j], kv[3], c[1][3]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const float s0 = __half2float(st.k_scale[8 * nt + 2 * quad][group]);
                const float s1 = __half2float(st.k_scale[8 * nt + 2 * quad + 1][group]);
                s_acc[nt][0] += c[nt][0] * s0;
                s_acc[nt][1] += c[nt][1] * s1;
                s_acc[nt][2] += c[nt][2] * s0;
                s_acc[nt][3] += c[nt][3] * s1;
            }
        }
#else
#pragma unroll
        for (int group = 0; group < kGroups; ++group) {
            float c[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int d   = 64 * group + 16 * step + 4 * quad;
                const uint2 lo = *reinterpret_cast<const uint2*>(&sh.q[g][d]);
                const uint2 hi = *reinterpret_cast<const uint2*>(&sh.q[g + 8][d]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    unsigned word;
                    if constexpr (Kv::kPackedKeys) {
                        word = kv_cache_lloyd4_expand4(
                            *reinterpret_cast<const std::uint16_t*>(&st.k[8 * nt + g][d / 2]));
                    } else {
                        word = *reinterpret_cast<const unsigned*>(&st.k[8 * nt + g][d]);
                    }
                    word ^= 0x80808080U;
                    const unsigned b0 = codes_to_half2(word, 0x4140U);
                    const unsigned b1 = codes_to_half2(word, 0x4342U);
                    mma_f16(c[nt][0], c[nt][1], c[nt][2], c[nt][3], lo.x, hi.x, lo.y, hi.y, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const float s0 = __half2float(st.k_scale[8 * nt + 2 * quad][group]);
                const float s1 = __half2float(st.k_scale[8 * nt + 2 * quad + 1][group]);
                s_acc[nt][0] += c[nt][0] * s0;
                s_acc[nt][1] += c[nt][1] * s1;
                s_acc[nt][2] += c[nt][2] * s0;
                s_acc[nt][3] += c[nt][3] * s1;
            }
        }
#endif

        // Online softmax in log2 units; tokens past the list are -inf.
        const int token0 = tile * kTile;
        float tile_lo = -CUDART_INF_F, tile_hi = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const bool live = token0 + 8 * nt + 2 * quad + e < length;
                s_acc[nt][e]     = live ? s_acc[nt][e] * scale_log2 : -CUDART_INF_F;
                s_acc[nt][e + 2] = live ? s_acc[nt][e + 2] * scale_log2 : -CUDART_INF_F;
                tile_lo          = fmaxf(tile_lo, s_acc[nt][e]);
                tile_hi          = fmaxf(tile_hi, s_acc[nt][e + 2]);
            }
        }
        tile_lo = fmaxf(tile_lo, __shfl_xor_sync(kAll, tile_lo, 1));
        tile_lo = fmaxf(tile_lo, __shfl_xor_sync(kAll, tile_lo, 2));
        tile_hi = fmaxf(tile_hi, __shfl_xor_sync(kAll, tile_hi, 1));
        tile_hi = fmaxf(tile_hi, __shfl_xor_sync(kAll, tile_hi, 2));
        const float new_lo   = fmaxf(m_lo, tile_lo);
        const float new_hi   = fmaxf(m_hi, tile_hi);
        // A tile holds at least one live token, so the new maxima are finite.
        const float alpha_lo = exp2f(m_lo - new_lo);
        const float alpha_hi = exp2f(m_hi - new_hi);
        m_lo                 = new_lo;
        m_hi                 = new_hi;
        float pr[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = exp2f(s_acc[nt][0] - new_lo);
            pr[nt][1] = exp2f(s_acc[nt][1] - new_lo);
            pr[nt][2] = exp2f(s_acc[nt][2] - new_hi);
            pr[nt][3] = exp2f(s_acc[nt][3] - new_hi);
        }
        l_lo = l_lo * alpha_lo + (pr[0][0] + pr[0][1]) + (pr[1][0] + pr[1][1]);
        l_hi = l_hi * alpha_hi + (pr[0][2] + pr[0][3]) + (pr[1][2] + pr[1][3]);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            o[i][0] *= alpha_lo;
            o[i][1] *= alpha_lo;
            o[i][2] *= alpha_hi;
            o[i][3] *= alpha_hi;
        }

        // O += (P x value scale) V: tokens 2q, 2q+1 (n-tile 0) and 2q+8, 2q+9 (n-tile 1).
        // ldmatrix.trans reads four 8x8 b16 matrices: tokens 0-7 and 8-15 by two 16-byte chunks.
        const int mat   = lane >> 3;
        const int token = (lane & 7) + 8 * (mat & 1);
        [[maybe_unused]] unsigned packed[4];
#pragma unroll
        for (int group = 0; group < Kv::kValueGroups; ++group) {
            const float v0 = __half2float(st.v_scale[2 * quad][group]);
            const float v1 = __half2float(st.v_scale[2 * quad + 1][group]);
            const float v2 = __half2float(st.v_scale[8 + 2 * quad][group]);
            const float v3 = __half2float(st.v_scale[8 + 2 * quad + 1][group]);
            const unsigned a0 = pack_half2(pr[0][0] * v0, pr[0][1] * v1);
            const unsigned a1 = pack_half2(pr[0][2] * v0, pr[0][3] * v1);
            const unsigned a2 = pack_half2(pr[1][0] * v2, pr[1][1] * v3);
            const unsigned a3 = pack_half2(pr[1][2] * v2, pr[1][3] * v3);
#if defined(NINFER_SM70)
            // Direct form (see QK): output (row, dim) adds the tile's tokens in the emulation's k
            // order, tokens 2 tp, 2 tp + 1, 8 + 2 tp, 9 + 2 tp for tp = 0..3, each term the
            // FP16-rounded P x value scale of quad lane tp (its a0..a3) times the value code. This
            // lane's dims of tile i = ((group 2 + chunk) 2 + sub) 2 + parity, entry e, are
            // 64 group + 32 chunk + 16 sub + 4 quad + 2 (e & 1) + parity: one code word per token.
#pragma unroll 1
            for (int tp = 0; tp < 4; ++tp) {
                const int src = 4 * g + tp;
                const unsigned x0 = __shfl_sync(kAll, a0, src), x1 = __shfl_sync(kAll, a1, src);
                const unsigned x2 = __shfl_sync(kAll, a2, src), x3 = __shfl_sync(kAll, a3, src);
                const float2 p_lo_a = __half22float2(*reinterpret_cast<const __half2*>(&x0)); // row g, 2tp, 2tp+1
                const float2 p_hi_a = __half22float2(*reinterpret_cast<const __half2*>(&x1)); // row g+8
                const float2 p_lo_b = __half22float2(*reinterpret_cast<const __half2*>(&x2)); // row g, 8+2tp, 9+2tp
                const float2 p_hi_b = __half22float2(*reinterpret_cast<const __half2*>(&x3)); // row g+8
                const int tokens[4]  = {2 * tp, 2 * tp + 1, 8 + 2 * tp, 9 + 2 * tp};
                const float p_lo[4]  = {p_lo_a.x, p_lo_a.y, p_lo_b.x, p_lo_b.y};
                const float p_hi[4]  = {p_hi_a.x, p_hi_a.y, p_hi_b.x, p_hi_b.y};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int cs = 0; cs < 4; ++cs) { // chunk = cs >> 1, sub = cs & 1
                        const unsigned word =
                            *reinterpret_cast<const unsigned*>(&st.v[tokens[k]][64 * group + 16 * cs + 4 * quad]) ^ 0x80808080U;
#pragma unroll
                        for (int b = 0; b < 4; ++b) { // e & 1 = b >> 1, parity = b & 1
                            const float vv = biased_code_to_float(word, static_cast<unsigned>(b));
                            float* acc     = o[(group * 4 + cs) * 2 + (b & 1)];
                            acc[b >> 1]       = fmaf(p_lo[k], vv, acc[b >> 1]);
                            acc[2 + (b >> 1)] = fmaf(p_hi[k], vv, acc[2 + (b >> 1)]);
                        }
                    }
                }
            }
#else
            if constexpr (Kv::kPackedValues) {
                // A 16-byte chunk holds one 32-dimension group, four dimensions to a b16 element: each
                // ldmatrix reads the chunks of this group and the next.
                if ((group & 1) == 0) {
                    ldmatrix_x4_t(packed[0], packed[1], packed[2], packed[3],
                                  smem_addr(&st.v[token][16 * (group + (mat >> 1))]));
                }
                const unsigned w0 = packed[2 * (group & 1)], w1 = packed[2 * (group & 1) + 1];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const __half2 b0 = qsa_packed_values(w0, n), b1 = qsa_packed_values(w1, n);
                    float* acc       = o[group * 4 + n];
                    mma_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, load_vec<unsigned>(&b0),
                            load_vec<unsigned>(&b1));
                }
            } else {
#pragma unroll
                for (int chunk = 0; chunk < 2; ++chunk) {
                    // Dims [base, base + 16) and [base + 16, base + 32).
                    const int base = 64 * group + 32 * chunk;
                    const int dim  = base + 16 * (mat >> 1);
                    unsigned r0, r1, r2, r3;
                    ldmatrix_x4_t(r0, r1, r2, r3, smem_addr(&st.v[token][dim]));
                    const unsigned w[4] = {r0 ^ 0x80808080U, r1 ^ 0x80808080U, r2 ^ 0x80808080U,
                                           r3 ^ 0x80808080U};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                        for (int parity = 0; parity < 2; ++parity) {
                            const unsigned selector = parity == 0 ? 0x4240U : 0x4341U;
                            const unsigned b0       = codes_to_half2(w[2 * sub], selector);
                            const unsigned b1       = codes_to_half2(w[2 * sub + 1], selector);
                            float* acc = o[((group * 2 + chunk) * 2 + sub) * 2 + parity];
                            mma_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
#endif
        }
        __syncwarp();
        slot = (slot + 1) % Stages;
    }
    cp_wait<0>();

    // Row sums across the quad; rows g and g + 8.
    l_lo += __shfl_xor_sync(kAll, l_lo, 1);
    l_lo += __shfl_xor_sync(kAll, l_lo, 2);
    l_hi += __shfl_xor_sync(kAll, l_hi, 1);
    l_hi += __shfl_xor_sync(kAll, l_hi, 2);
    if (quad == 0) {
        sh.row_max[warp][g]     = m_lo;
        sh.row_max[warp][g + 8] = m_hi;
        sh.row_sum[warp][g]     = l_lo;
        sh.row_sum[warp][g + 8] = l_hi;
    }
    __syncthreads(); // every warp done with its stages: the merge area may be reused

    // Rescale each warp's rows to the CTA maximum.
    float cta_lo = -CUDART_INF_F, cta_hi = -CUDART_INF_F, sum_lo = 0.0F, sum_hi = 0.0F;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_lo = fmaxf(cta_lo, sh.row_max[w][g]);
        cta_hi = fmaxf(cta_hi, sh.row_max[w][g + 8]);
    }
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float flo = cta_lo == -CUDART_INF_F ? 0.0F : exp2f(sh.row_max[w][g] - cta_lo);
        const float fhi = cta_hi == -CUDART_INF_F ? 0.0F : exp2f(sh.row_max[w][g + 8] - cta_hi);
        sum_lo += sh.row_sum[w][g] * flo;
        sum_hi += sh.row_sum[w][g + 8] * fhi;
    }
    {
        const float flo = cta_lo == -CUDART_INF_F ? 0.0F : exp2f(m_lo - cta_lo);
        const float fhi = cta_hi == -CUDART_INF_F ? 0.0F : exp2f(m_hi - cta_hi);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            o[i][0] *= flo;
            o[i][1] *= flo;
            o[i][2] *= fhi;
            o[i][3] *= fhi;
        }
    }

    // Output element (row, accumulator i, entry e) is at MMA output column 2 quad + e % 2.
    const auto dim_of = [&](int i, int e) { return Kv::output_dim(i, 2 * quad + (e & 1)); };
    // Two merge rounds: warps 2, 3 deposit, warps 0, 1 add; warp 1 deposits, warp 0 adds.
#pragma unroll
    for (int round = 0; round < 2; ++round) {
        const int depositors = round == 0 ? 2 : 1;
        if (warp >= depositors && warp < 2 * depositors) {
            float(*area)[kD] = sh.merge[warp - depositors];
#pragma unroll
            for (int i = 0; i < 32; ++i) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = g + 8 * (e >> 1);
                    if (row < kGroup) { area[row][dim_of(i, e)] = o[i][e]; }
                }
            }
        }
        __syncthreads();
        if (warp < depositors) {
            float(*area)[kD] = sh.merge[warp];
#pragma unroll
            for (int i = 0; i < 32; ++i) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = g + 8 * (e >> 1);
                    if (row < kGroup) { o[i][e] += area[row][dim_of(i, e)]; }
                }
            }
        }
        __syncthreads();
    }
    if (warp != 0) { return; }

    if (splits == 1) {
        // An empty token set (sum 0) gives 0, as on the wide route.
        const float inv_lo = sum_lo > 0.0F ? 1.0F / sum_lo : 0.0F;
        const float inv_hi = sum_hi > 0.0F ? 1.0F / sum_hi : 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = g + 8 * (e >> 1);
                if (row < kGroup) {
                    const float value = o[i][e] * ((e >> 1) == 0 ? inv_lo : inv_hi);
                    out[(static_cast<std::int64_t>(column) * kHq + kv_head * kGroup + row) * kD +
                        dim_of(i, e)] = __float2bfloat16_rn(value);
                }
            }
        }
        return;
    }
    // Partial: [column][split][head] rows of D values, then (max, sum) per row.
    const std::int64_t rows_base =
        (static_cast<std::int64_t>(column) * splits + split) * kHq + kv_head * kGroup;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = g + 8 * (e >> 1);
            if (row < kGroup) { partial[(rows_base + row) * kD + dim_of(i, e)] = o[i][e]; }
        }
    }
    if (quad == 0) {
        const std::int64_t stats_offset =
            static_cast<std::int64_t>(gridDim.z) * splits * kHq * kD;
        if (g < kGroup) {
            partial[stats_offset + 2 * (rows_base + g)]     = cta_lo;
            partial[stats_offset + 2 * (rows_base + g) + 1] = sum_lo;
        }
        if (g + 8 < kGroup) {
            partial[stats_offset + 2 * (rows_base + g + 8)]     = cta_hi;
            partial[stats_offset + 2 * (rows_base + g + 8) + 1] = sum_hi;
        }
    }
}

// One CTA per (head, column), one thread per dimension.
template <int kHq>
__global__ void __launch_bounds__(kD) merge_kernel(const float* __restrict__ partial, int splits,
                                                    int columns, bf16* __restrict__ out) {
    const int head = blockIdx.x, column = blockIdx.y, d = threadIdx.x;
    const std::int64_t stats_offset = static_cast<std::int64_t>(columns) * splits * kHq * kD;
    float best = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) {
        const std::int64_t row = (static_cast<std::int64_t>(column) * splits + s) * kHq + head;
        best = fmaxf(best, partial[stats_offset + 2 * row]);
    }
    float sum = 0.0F, value = 0.0F;
    for (int s = 0; s < splits; ++s) {
        const std::int64_t row = (static_cast<std::int64_t>(column) * splits + s) * kHq + head;
        const float m          = partial[stats_offset + 2 * row];
        if (m == -CUDART_INF_F) { continue; } // an empty split
        const float f = exp2f(m - best);
        sum += partial[stats_offset + 2 * row + 1] * f;
        value += partial[row * kD + d] * f;
    }
    // Every split empty (an empty token set) gives 0, as on the wide route.
    out[(static_cast<std::int64_t>(column) * kHq + head) * kD + d] =
        __float2bfloat16_rn(sum > 0.0F ? value / sum : 0.0F);
}

#if defined(NINFER_SM70)
__device__ __forceinline__ int hmma8_swizzled(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ void hmma8_widen_codes(unsigned codes, unsigned& lo, unsigned& hi) {
    const unsigned biased = codes ^ 0x80808080U;
    const unsigned e      = __byte_perm(biased, 0x64646464U, 0x5140U);
    const unsigned o      = __byte_perm(biased, 0x64646464U, 0x7362U);
    const __half2 offset  = __float2half2_rn(1152.0F);
    const __half2 l       = __hsub2(load_vec<__half2>(&e), offset);
    const __half2 h       = __hsub2(load_vec<__half2>(&o), offset);
    lo                    = load_vec<unsigned>(&l);
    hi                    = load_vec<unsigned>(&h);
}

template <bool BRowMajor>
__device__ __forceinline__ void hmma8_m8n8k4(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (BRowMajor) {
        asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                     : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                     : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    }
#endif
}

constexpr int kHmma8Rows       = 8;
constexpr int kHmma8QRowBytes  = 2 * kD;                                    // 512 B
constexpr int kHmma8Scratch    = (kHmma8Rows * kTile + kHmma8Rows) * 4;     // 544 B
constexpr int kHmma8StageBytes = kTile * kD + kTile * 8 + kTile * 8;        // 4,352 B (shared K/V + scales)
constexpr int kHmma8Stats      = 3;                                         // m, l, u per (warp, row)

__host__ __device__ constexpr int hmma8_split_smem_bytes() {
    constexpr int stages = kWarps * kHmma8StageBytes;                       // 17,408 B
    constexpr int merge  = (kWarps * kHmma8Rows * kHmma8Stats + 2 * kHmma8Rows * kD) * 4; // 16,768 B
    return kHmma8QRowBytes * kHmma8Rows + kWarps * kHmma8Scratch + (stages > merge ? stages : merge); // 23,680 B
}

// Native Volta mma.sync.m8n8k4 split QSA attention for GQA groups <= 8 (Qwen4-35B-A3B 16:2, Qwen4-27B 24:4).
// All 4 quadpairs stay 100% live (no zero-padded rows 8..15):
// - QK: quadpair (kh, dh) computes 8 rows x 8 keys over 128 dims (2 groups), combined via 1 shfl_xor(4).
// - PV: quadpair qp owns scale group g = qp (64 dims -> o[8][8], half the regs, zero spills).
// - K and V reuse one 4,352 B buffer per warp (23.1 KiB total SMEM -> 3 CTAs/SM at STACK:0); V global loads
//   are issued before softmax so DRAM latency overlaps exp2_approx and accumulator rescaling.
// Column-invariant for T = 1..16 (same splits and arithmetic as T = 1).
template <int kHq, int kHkv>
__global__ void __launch_bounds__(kThreads, 3)
    attention_split_hmma8_kernel(const bf16* __restrict__ q, const std::int32_t* __restrict__ positions,
                                 const std::int32_t* __restrict__ selected,
                                 const std::int32_t* __restrict__ counts, Planes planes, float scale_log2,
                                 int tiles_per_split, float* __restrict__ partial, bf16* __restrict__ out) {
    constexpr int kGroup = kHq / kHkv;
    static_assert(kGroup * kHkv == kHq && kGroup <= kHmma8Rows, "hmma8 split serves GQA group <= 8");
    extern __shared__ __align__(16) unsigned char smem[];

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int column  = static_cast<int>(blockIdx.z);
    const int splits  = static_cast<int>(gridDim.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const int p          = positions[column];
    const int n          = (p + 1) / kR;
    const int count      = counts[column];
    const int tail_begin = n * kR;
    const int length     = count * kR + (p + 1 - tail_begin);
    const int tiles      = (length + kTile - 1) / kTile;
    const int tile_begin = split * tiles_per_split;
    const int tile_end   = min(tiles, tile_begin + tiles_per_split);
    const std::int32_t* ids = selected + static_cast<std::int64_t>(column) * kTop;

    if (splits > 1 && tile_begin >= tiles) {
        if (tid < kGroup) {
            const std::int64_t row = (static_cast<std::int64_t>(column) * splits + split) * kHq +
                                     kv_head * kGroup + tid;
            const std::int64_t stats_offset = static_cast<std::int64_t>(gridDim.z) * splits * kHq * kD;
            partial[stats_offset + 2 * row]     = -CUDART_INF_F;
            partial[stats_offset + 2 * row + 1] = 0.0F;
        }
        return;
    }

    // 1. Load & Hadamard-rotate the kGroup <= 8 query rows into swizzled FP16 SMEM.
    unsigned char* q_s = smem;
    {
        float values[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = warp + kWarps * i;
            const bf16* row = q + (static_cast<std::int64_t>(column) * kHq + kv_head * kGroup + min(r, kGroup - 1)) * kD;
#pragma unroll
            for (int j = 0; j < 8; ++j) { values[i][j] = r < kGroup ? __bfloat162float(row[lane + 32 * j]) : 0.0F; }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = warp + kWarps * i;
            if (r < kGroup) { normalized_hadamard_d256_inplace(values[i], lane); }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + 32 * j;
                *reinterpret_cast<__half*>(q_s + hmma8_swizzled(r, kHmma8QRowBytes, d >> 3) + 2 * (d & 7)) =
                    __float2half_rn(r < kGroup ? values[i][j] : 0.0F);
            }
        }
    }
    __syncthreads();

    float* sp              = reinterpret_cast<float*>(smem + kHmma8QRowBytes * kHmma8Rows + warp * kHmma8Scratch);
    float* alpha_s         = sp + kHmma8Rows * kTile;
    unsigned char* kv_s    = smem + kHmma8QRowBytes * kHmma8Rows + kWarps * kHmma8Scratch + warp * kHmma8StageBytes;
    __half* ks             = reinterpret_cast<__half*>(kv_s + kTile * kD);
    __half* vs             = reinterpret_cast<__half*>(kv_s + kTile * kD + kTile * 8);

    const int qp    = (lane >> 2) & 3;
    const int hi    = (lane >> 4) & 1;
    const int pos   = (lane & 3) + 4 * hi;
    const int dh    = qp & 1;
    const int kh    = qp >> 1;
    const int row_a = (lane & 1) | (4 * hi);
    const int col_a = 2 * ((lane >> 1) & 1);
    const int key_b = kh * 8 + pos;

    float o[8][8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { o[b][e] = 0.0F; }
    }
    float m_run = -CUDART_INF_F, l_run = 0.0F;
    int u_cur = 0;

    for (int tile = tile_begin + warp; tile < tile_end; tile += kWarps) {
        // Resolve this tile's 16 tokens once in lanes 0..15.
        int row = 0, live = 0;
        if (lane < kTile) {
            const int position = attended_position(ids, count, tail_begin, length, tile * kTile + lane);
            if (position >= 0) {
                const int page = paged_kv_physical_page(planes.table, position);
                row  = (page * kHkv + kv_head) * kPagedKVPageSize + (position & kPagedKVPageMask);
                live = 1;
            }
        }
        // Issue all 8 K loads + K/V scales together, then store into swizzled SMEM.
        {
            uint4 kc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int chunk = lane + 32 * j;
                const int tk = chunk >> 4, part = chunk & 15;
                const int r  = __shfl_sync(kAll, row, tk);
                const int ok = __shfl_sync(kAll, live, tk);
                kc[j] = ok ? *reinterpret_cast<const uint4*>(planes.k + static_cast<std::int64_t>(r) * kD + part * 16)
                           : make_uint4(0, 0, 0, 0);
            }
            const int token = lane & 15;
            const int r     = __shfl_sync(kAll, row, token);
            const int ok    = __shfl_sync(kAll, live, token);
            const __half* scales = lane < 16 ? planes.k_scale : planes.v_scale;
            const uint2 sc = ok ? *reinterpret_cast<const uint2*>(scales + static_cast<std::int64_t>(r) * kGroups)
                                : make_uint2(0, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int chunk = lane + 32 * j;
                const int tk = chunk >> 4, part = chunk & 15;
                *reinterpret_cast<uint4*>(kv_s + hmma8_swizzled(tk, kD, part)) = kc[j];
            }
            *reinterpret_cast<uint2*>(lane < 16 ? &ks[token * kGroups] : &vs[token * kGroups]) = sc;
        }
        __syncwarp();

        // QK: all 4 quadpairs live — dh splits dims [0..127] vs [128..255], kh splits keys [0..7] vs [8..15].
        float score[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) { score[e] = 0.0F; }
#pragma unroll
        for (int gl = 0; gl < 2; ++gl) {
            const int g = 2 * dh + gl;
            float acc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[e] = 0.0F; }
#pragma unroll
            for (int c4 = 0; c4 < 4; ++c4) {
                const int ch   = 4 * g + c4;
                const uint4 kw = *reinterpret_cast<const uint4*>(kv_s + hmma8_swizzled(key_b, kD, ch));
                const uint4 q0 = *reinterpret_cast<const uint4*>(q_s + hmma8_swizzled(pos, kHmma8QRowBytes, 2 * ch));
                const uint4 q1 = *reinterpret_cast<const uint4*>(q_s + hmma8_swizzled(pos, kHmma8QRowBytes, 2 * ch + 1));
                unsigned lo, hv;
                hmma8_widen_codes(kw.x, lo, hv);
                hmma8_m8n8k4<false>(acc, q0.x, q0.y, lo, hv);
                hmma8_widen_codes(kw.y, lo, hv);
                hmma8_m8n8k4<false>(acc, q0.z, q0.w, lo, hv);
                hmma8_widen_codes(kw.z, lo, hv);
                hmma8_m8n8k4<false>(acc, q1.x, q1.y, lo, hv);
                hmma8_widen_codes(kw.w, lo, hv);
                hmma8_m8n8k4<false>(acc, q1.z, q1.w, lo, hv);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int key = kh * 8 + col_a + (e & 1) + 4 * (e >> 2);
                score[e]      = __fmaf_rn(__half2float(ks[key * kGroups + g]), acc[e], score[e]);
            }
        }
        // Issue global V loads now so DRAM latency overlaps score reduce, softmax, and O rescaling!
        uint4 vc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int chunk = lane + 32 * j;
            const int tk = chunk >> 4, part = chunk & 15;
            const int r  = __shfl_sync(kAll, row, tk);
            const int ok = __shfl_sync(kAll, live, tk);
            vc[j] = ok ? *reinterpret_cast<const uint4*>(planes.v + static_cast<std::int64_t>(r) * kD + part * 16)
                       : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) { score[e] += __shfl_xor_sync(kAll, score[e], 4); }
        if (dh == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sp[(row_a + (e & 2)) * kTile + kh * 8 + col_a + (e & 1) + 4 * (e >> 2)] = score[e];
            }
        }

        // Value-scale exponent for PV FP16 probabilities.
        float own;
        {
            const __half2 pair = load_vec<__half2>(&vs[2 * lane]);
            own                = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
        }
        const float vmax = warp_max(own, kAll);
        int u            = u_cur;
        if (vmax > 0.0F && isfinite(vmax)) {
            int x = 0;
            (void)frexpf(vmax, &x);
            u = 8 - x;
        }
        __syncwarp();
        if (lane < kHmma8Rows) {
            float* srow = sp + lane * kTile;
            float bm    = -CUDART_INF_F;
            float sc[kTile];
#pragma unroll
            for (int k = 0; k < kTile; ++k) {
                sc[k] = tile * kTile + k < length ? srow[k] : -CUDART_INF_F;
                bm    = fmaxf(bm, sc[k]);
            }
            const float nm    = fmaxf(m_run, bm);
            const float alpha = m_run == -CUDART_INF_F ? 0.0F : exp2_approx((m_run - nm) * scale_log2);
            const float base  = nm == -CUDART_INF_F ? 0.0F : nm * scale_log2;
            float bl          = 0.0F;
#pragma unroll
            for (int k = 0; k < kTile; ++k) {
                const float pk = exp2_approx(__fmaf_rn(sc[k], scale_log2, -base));
                bl += pk;
                srow[k] = pk;
            }
            l_run         = __fmaf_rn(l_run, alpha, bl);
            m_run         = nm;
            alpha_s[lane] = alpha * ldexpf(1.0F, u - u_cur);
        }
        u_cur = u;
        __syncwarp();

        // Store V into kv_s (all lanes finished QK before the barrier above).
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int chunk = lane + 32 * j;
            const int tk = chunk >> 4, part = chunk & 15;
            *reinterpret_cast<uint4*>(kv_s + hmma8_swizzled(tk, kD, part)) = vc[j];
        }
        const float al_a = alpha_s[row_a], al_b = alpha_s[row_a + 2];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { o[b][e] *= (e & 2) ? al_b : al_a; }
        }
        const float up    = ldexpf(1.0F, u);
        const float* prow = sp + pos * kTile;
        unsigned a[4][2];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            float pv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = 4 * st + j;
                pv[j]         = prow[key] * __half2float(vs[key * kGroups + qp]) * up;
            }
            a[st][0] = pack_f16x2(pv[0], pv[1]);
            a[st][1] = pack_f16x2(pv[2], pv[3]);
        }
        __syncwarp();

        // PV: quadpair qp owns scale group qp (dims qp*64 .. qp*64+63), 8 blocks of 8 dims.
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int dim0 = qp * 64 + b * 8 + 4 * hi;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int key    = 4 * st + (lane & 3);
                const unsigned w = *reinterpret_cast<const unsigned*>(kv_s + hmma8_swizzled(key, kD, dim0 >> 4) + (dim0 & 15));
                unsigned lo, hv;
                hmma8_widen_codes(w, lo, hv);
                hmma8_m8n8k4<true>(o[b], a[st][0], a[st][1], lo, hv);
            }
        }
        __syncwarp();
    }

    // Parallel 2-round warp merge in shared memory (fits inside the 17,408 B stage union):
    // warps 0,1 write rows0/rows1, warps 2,3 add into rows0/rows1, then all 128 threads sum rows0 + rows1.
    __syncthreads();
    float* stats = reinterpret_cast<float*>(smem + kHmma8QRowBytes * kHmma8Rows + kWarps * kHmma8Scratch);
    float* rows0 = stats + kWarps * kHmma8Rows * kHmma8Stats;
    float* rows1 = rows0 + kHmma8Rows * kD;
    if (lane < kHmma8Rows) {
        stats[(warp * kHmma8Rows + lane) * kHmma8Stats]     = m_run;
        stats[(warp * kHmma8Rows + lane) * kHmma8Stats + 1] = l_run;
        stats[(warp * kHmma8Rows + lane) * kHmma8Stats + 2] = static_cast<float>(u_cur);
    }
    __syncthreads();
    const auto cta_row_max = [&](int r) {
        float m = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { m = fmaxf(m, stats[(w * kHmma8Rows + r) * kHmma8Stats]); }
        return m;
    };
    {
        const float mw_a = stats[(warp * kHmma8Rows + row_a) * kHmma8Stats];
        const float mw_b = stats[(warp * kHmma8Rows + row_a + 2) * kHmma8Stats];
        const float down = ldexpf(1.0F, -u_cur);
        const float f_a  = mw_a == -CUDART_INF_F ? 0.0F : exp2_approx((mw_a - cta_row_max(row_a)) * scale_log2) * down;
        const float f_b  = mw_b == -CUDART_INF_F ? 0.0F : exp2_approx((mw_b - cta_row_max(row_a + 2)) * scale_log2) * down;
        if (warp < 2) {
            float* dst = warp == 0 ? rows0 : rows1;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r   = row_a + (e & 2);
                    const int d   = qp * 64 + b * 8 + col_a + (e & 1) + 4 * (e >> 2);
                    const float f = (e & 2) ? f_b : f_a;
                    dst[r * kD + d] = f * o[b][e];
                }
            }
        }
        __syncthreads();
        if (warp >= 2) {
            float* dst = warp == 2 ? rows0 : rows1;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r   = row_a + (e & 2);
                    const int d   = qp * 64 + b * 8 + col_a + (e & 1) + 4 * (e >> 2);
                    const float f = (e & 2) ? f_b : f_a;
                    dst[r * kD + d] = __fmaf_rn(f, o[b][e], dst[r * kD + d]);
                }
            }
        }
        __syncthreads();
    }

    if (splits == 1) {
        for (int e = tid; e < kGroup * kD; e += kThreads) {
            const int r   = e / kD, d = e % kD;
            const float m = cta_row_max(r);
            float l       = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float mw = stats[(w * kHmma8Rows + r) * kHmma8Stats];
                if (mw == -CUDART_INF_F) { continue; }
                l = __fmaf_rn(exp2_approx((mw - m) * scale_log2), stats[(w * kHmma8Rows + r) * kHmma8Stats + 1], l);
            }
            const float sum_val = rows0[r * kD + d] + rows1[r * kD + d];
            const float value   = l > 0.0F ? sum_val / l : 0.0F;
            out[(static_cast<std::int64_t>(column) * kHq + kv_head * kGroup + r) * kD + d] = __float2bfloat16_rn(value);
        }
        return;
    }

    const std::int64_t rows_base =
        (static_cast<std::int64_t>(column) * splits + split) * kHq + kv_head * kGroup;
    for (int e = tid; e < kGroup * kD; e += kThreads) {
        const int r = e / kD, d = e % kD;
        partial[(rows_base + r) * kD + d] = rows0[r * kD + d] + rows1[r * kD + d];
    }
    if (tid < kGroup) {
        const float m = cta_row_max(tid);
        float l       = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float mw = stats[(w * kHmma8Rows + tid) * kHmma8Stats];
            if (mw == -CUDART_INF_F) { continue; }
            l = __fmaf_rn(exp2_approx((mw - m) * scale_log2), stats[(w * kHmma8Rows + tid) * kHmma8Stats + 1], l);
        }
        const std::int64_t stats_offset = static_cast<std::int64_t>(gridDim.z) * splits * kHq * kD;
        partial[stats_offset + 2 * (rows_base + tid)]     = m == -CUDART_INF_F ? -CUDART_INF_F : m * scale_log2;
        partial[stats_offset + 2 * (rows_base + tid) + 1] = l;
    }
}

template <int kHq, int kHkv>
void launch_attention_hmma8(const dim3& grid, const bf16* q, const std::int32_t* positions,
                            const std::int32_t* selected, const std::int32_t* counts,
                            const Planes& planes, float scale_log2, int tiles_per_split, float* partial,
                            bf16* out, cudaStream_t stream) {
    constexpr int kBytes = hmma8_split_smem_bytes();
    static_assert(kBytes <= kMaxDynamicSharedBytes, "hmma8 split exceeds per-block shared memory");
    const bool reserved = cuda_device_value_once([] {
        cudaError_t e = cudaFuncSetAttribute(attention_split_hmma8_kernel<kHq, kHkv>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             kBytes);
        if (e == cudaSuccess) {
            // 3 * 23,680 B = 71,040 B > Volta's 48 KiB default carveout: ask for 96 KiB so 3 CTAs/SM activate.
            e = cudaFuncSetAttribute(attention_split_hmma8_kernel<kHq, kHkv>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        return e == cudaSuccess;
    });
    if (!reserved) { throw std::runtime_error("qsa attention hmma8: cannot reserve shared memory"); }
    attention_split_hmma8_kernel<kHq, kHkv><<<grid, kThreads, kBytes, stream>>>(
        q, positions, selected, counts, planes, scale_log2, tiles_per_split, partial, out);
}
#endif

template <typename Kv, int Stages, int kHq, int kHkv>
void launch_attention(const dim3& grid, const bf16* q, const std::int32_t* positions,
                      const std::int32_t* selected, const std::int32_t* counts,
                      const Planes& planes, float scale_log2, int tiles_per_split, float* partial,
                      bf16* out, cudaStream_t stream) {
    constexpr int kBytes = static_cast<int>(sizeof(Shared<Kv, Stages, kHq / kHkv>));
    static_assert(kBytes <= kMaxDynamicSharedBytes, "exceeds the target's per-block shared memory");
    const bool reserved = cuda_device_value_once([] {
        return cudaFuncSetAttribute(attention_kernel<Kv, Stages, kHq, kHkv>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kBytes) == cudaSuccess;
    });
    if (!reserved) { throw std::runtime_error("qsa attention: cannot reserve shared memory"); }
    attention_kernel<Kv, Stages, kHq, kHkv><<<grid, kThreads, kBytes, stream>>>(
        q, positions, selected, counts, planes, scale_log2, tiles_per_split, partial, out);
}

constexpr int kStages = 2;

template <typename Kv, int kHq, int kHkv>
void launch_split(const Tensor& q, const Tensor& positions, const Tensor& selected, const Tensor& counts,
                  float scale, const Planes& planes, const QsaAttentionPlan& plan, float* partial, Tensor& out,
                  cudaStream_t stream) {
    const int tokens = q.ne[2];
    const dim3 grid(static_cast<unsigned>(plan.splits), kHkv, static_cast<unsigned>(tokens));
#if defined(NINFER_SM70)
    if constexpr (kHq / kHkv <= kHmma8Rows) {
        if (sm70_tensor_cores_enabled()) {
            launch_attention_hmma8<kHq, kHkv>(grid, static_cast<const bf16*>(q.data),
                                              static_cast<const std::int32_t*>(positions.data),
                                              static_cast<const std::int32_t*>(selected.data),
                                              static_cast<const std::int32_t*>(counts.data), planes,
                                              scale * kLog2e, plan.tiles_per_split, partial,
                                              static_cast<bf16*>(out.data), stream);
            check_launch("attention hmma8");
            if (plan.splits > 1) {
                merge_kernel<kHq><<<dim3(kHq, tokens), kD, 0, stream>>>(partial, plan.splits, tokens,
                                                                       static_cast<bf16*>(out.data));
                check_launch("attention merge");
            }
            return;
        }
    }
#endif
    launch_attention<Kv, kStages, kHq, kHkv>(grid, static_cast<const bf16*>(q.data),
                                         static_cast<const std::int32_t*>(positions.data),
                                         static_cast<const std::int32_t*>(selected.data),
                                         static_cast<const std::int32_t*>(counts.data), planes,
                                         scale * kLog2e, plan.tiles_per_split, partial,
                                         static_cast<bf16*>(out.data), stream);
    check_launch("attention");
    if (plan.splits > 1) {
        merge_kernel<kHq><<<dim3(kHq, tokens), kD, 0, stream>>>(partial, plan.splits, tokens,
                                                               static_cast<bf16*>(out.data));
        check_launch("attention merge");
    }
}

template <KvCacheStorage S>
void launch_heads(const Tensor& q, const Tensor& positions, const Tensor& selected, const Tensor& counts, float scale,
                  const Planes& planes, std::int32_t kv_heads, const QsaAttentionPlan& plan, float* partial,
                  Tensor& out, cudaStream_t stream) {
    using Kv              = QsaKvCodec<S>;
    const int query_heads = q.ne[1];
    if (query_heads == 24 && kv_heads == 2) {
        launch_split<Kv, 24, 2>(q, positions, selected, counts, scale, planes, plan, partial, out, stream);
    } else if (query_heads == 24 && kv_heads == 4) {
        launch_split<Kv, 24, 4>(q, positions, selected, counts, scale, planes, plan, partial, out, stream);
    } else if (query_heads == 16 && kv_heads == 2) {
        launch_split<Kv, 16, 2>(q, positions, selected, counts, scale, planes, plan, partial, out, stream);
    } else {
        throw std::invalid_argument("qsa attention: no split instance for these head counts");
    }
}

} // namespace

QsaAttentionPlan qsa_attention_plan(std::int32_t tokens, std::int32_t kv_heads, std::int32_t multiprocessor_count) {
    // Columns x KV heads that already fill the SMs run unsplit; otherwise split the key list so
    // that about two CTAs land on every SM, keeping at least one tile per warp. Calls of at most
    // kQsaColumnInvariantTokens columns take the one-column split, so a column's splits, and with
    // them its bits, are those of a one-column decode call (a speculative verification of a few
    // columns reproduces plain decode exactly).
    QsaAttentionPlan plan;
    const std::int32_t ctas = (tokens <= kQsaColumnInvariantTokens ? 1 : tokens) * kv_heads;
#if defined(NINFER_SM70)
    // On Volta HMMA split (3 CTAs/SM), capping column-invariant splits at 16 (15 splits @ 9 tiles/split)
    // aligns T=8 (240 CTAs = 1 wave) and T=16 (480 CTAs = 2 waves), halving partial HBM2 & merge work
    // while keeping T=1..16 100% column-invariant.
    const std::int32_t max_splits =
        (tokens <= kQsaColumnInvariantTokens && sm70_tensor_cores_enabled()) ? 16 : (kMaxTiles + kWarps - 1) / kWarps;
#else
    const std::int32_t max_splits = (kMaxTiles + kWarps - 1) / kWarps;
#endif
    if (ctas >= multiprocessor_count) {
        plan.splits = 1;
    } else {
        plan.splits = std::clamp((2 * multiprocessor_count + ctas - 1) / ctas, 1, max_splits);
    }
    plan.tiles_per_split = (kMaxTiles + plan.splits - 1) / plan.splits;
    plan.splits          = (kMaxTiles + plan.tiles_per_split - 1) / plan.tiles_per_split;
    return plan;
}

std::size_t qsa_attention_partial_bytes(std::int32_t tokens, std::int32_t query_heads,
                                        const QsaAttentionPlan& plan) {
    if (plan.splits <= 1) { return 0; }
    const std::size_t rows = static_cast<std::size_t>(tokens) * plan.splits * query_heads;
    return rows * (kD + 2) * sizeof(float);
}

void qsa_attention_split_launch(const Tensor& q, const Tensor& positions, const Tensor& selected,
                                const Tensor& counts, float scale, const PagedKVLayerView& cache,
                                const QsaAttentionPlan& plan, float* partial, Tensor& out,
                                cudaStream_t stream) {
    const Planes planes{static_cast<const std::int8_t*>(cache.k_pages.data),
                        static_cast<const std::int8_t*>(cache.v_pages.data),
                        static_cast<const __half*>(cache.k_scale_pages.data),
                        static_cast<const __half*>(cache.v_scale_pages.data),
                        static_cast<const std::int32_t*>(cache.block_table.data)};
    const auto launch = [&]<KvCacheStorage S>() {
        launch_heads<S>(q, positions, selected, counts, scale, planes, cache.num_kv_heads, plan, partial, out, stream);
    };
    switch (cache.storage) {
    case KvCacheStorage::Int8Group64: launch.template operator()<KvCacheStorage::Int8Group64>(); return;
#if !defined(NINFER_SM70)
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        launch.template operator()<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>();
        return;
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        launch.template operator()<KvCacheStorage::RotatedLloyd4KeyInt4Value>();
        return;
#endif
    default: throw std::invalid_argument("qsa attention: no split instance for this cache format");
    }
}

} // namespace ninfer::ops::detail
