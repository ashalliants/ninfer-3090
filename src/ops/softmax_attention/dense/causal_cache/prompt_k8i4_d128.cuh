#pragma once

// FlashAttention-2-style causal prompt attention for the Muse Glimmer 1.5 [128,32,2] k8i4 cache.
//
// k8i4 stores plain unrotated INT8 keys over G64 scales and packed signed INT4 values over G32
// scales in the normalized-Hadamard basis. This kernel therefore:
//   * quantizes Q to INT8 per G64 group without rotating it,
//   * runs QK on INT8 m16n8k32.s8 Tensor Cores,
//   * decodes the packed INT4 V codes in registers for FP16 PV Tensor Cores, and
//   * undoes the value-plane Hadamard rotation on the FP32 output rows before the BF16 store.
//
// One CTA owns 128 query rows of one query head (eight warps, 16 rows each). It stages one 64-key
// page at a time in two shared-memory buffers: raw INT8 K codes copied with cp.async, packed INT4
// V codes copied with cp.async, and the FP16 G64/G32 scale rows. This is the D128/k8i4 counterpart
// of the D256 INT8-family FA2 prompt kernel (prompt_i8_fa2.cuh); it runs unsplit for wide prompt
// chunks (W > 256), where the query grid already occupies the SMs.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/hadamard_d128.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kPromptK8i4D128Bc       = 64;
inline constexpr int kPromptK8i4D128Groups   = 2; // head_dim / 64
inline constexpr int kPromptK8i4D128VGroups  = 4; // head_dim / 32
inline constexpr float kPromptK8i4F16ScaleLimit = 127.0f;

struct PromptK8i4Stage {
    static constexpr int D            = 128;
    static constexpr int Bc           = kPromptK8i4D128Bc;
    static constexpr int Groups       = kPromptK8i4D128Groups;
    static constexpr int VGroups      = kPromptK8i4D128VGroups;
    static constexpr int KBytes       = Bc * D;
    static constexpr int VBytes       = KBytes / 2;
    static constexpr int KScaleBytes  = Bc * Groups * 2;
    static constexpr int VScaleBytes  = Bc * VGroups * 2;
    static constexpr int VOffset      = KBytes;
    static constexpr int KScaleOffset = VOffset + VBytes;
    static constexpr int VScaleOffset = KScaleOffset + KScaleBytes;
    static constexpr int Bytes        = VScaleOffset + VScaleBytes;
    static_assert(Bytes % 16 == 0);
};

struct PromptK8i4Shape {
    static constexpr int Warps      = 8;
    static constexpr int Threads    = Warps * 32;
    static constexpr int Br         = Warps * 16;
    static constexpr int QBytes     = Br * PromptK8i4Stage::D;
    static constexpr int SmemBytes  = QBytes + 2 * PromptK8i4Stage::Bytes;
    // The CTA's FP32 Q group scales pass through the stage the first tile does not fill.
    static_assert(Br * PromptK8i4Stage::Groups * 4 <= PromptK8i4Stage::KBytes);
    static_assert(SmemBytes <= 48 * 1024);
};

template <class G>
__device__ __forceinline__ int prompt_k8i4_q_index(int q_head, int d, int token) {
    return d + G::kHeadDim * (q_head + G::QHeads * token);
}

__device__ __forceinline__ int prompt_k8i4_swz(int row, int col_b16) {
    return (((col_b16 >> 3) ^ (row & 7)) << 3) | (col_b16 & 7);
}

__device__ __forceinline__ void prompt_k8i4_store_q_byte(std::int8_t* tile, int row, int d,
                                                         std::int8_t code) {
    constexpr int D    = PromptK8i4Stage::D;
    const int col_b16  = d >> 1;
    const int byte     = d & 1;
    const int off      = (row * (D / 2) + prompt_k8i4_swz(row, col_b16)) * 2 + byte;
    tile[off]          = code;
}

// One ldmatrix.trans b16 lane of a packed INT4 V tile holds nibbles for four adjacent dimensions
// of one 32-value scale group, low nibble = even dimension, signed two's complement. Returns the
// FP16 B-fragment halves for n = 0..3, each code widened exactly and multiplied once by its key's
// represented group scale.
__device__ __forceinline__ void prompt_k8i4_decode_v_quad(unsigned codes, unsigned scales,
                                                          unsigned (&out)[4]) {
    const __half2 offset = __float2half2_rn(1032.0f);
    const __half2 s2     = load_vec<__half2>(&scales);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const unsigned biased = ((codes >> (4 * n)) & 0x000F000Fu) ^ 0x64086408u;
        const __half2 v       = __hmul2(__hsub2(load_vec<__half2>(&biased), offset), s2);
        out[n]                = load_vec<unsigned>(&v);
    }
}

// Undo the value plane's normalized Hadamard H128 in place on one output row held by the four
// lanes of a query-row quad. Each lane carries 32 values:
//   dim = b*32 + lid*8 + half*4 + n,      b = acc block (bits 5-6), lid = lane&3 (bits 3-4),
//   half = C-column parity (bit 2), n = PV n8 tile (bits 0-1).
// `Off` is 0 for the lane's first query row and 2 for its second.
template <int Off>
__device__ __forceinline__ void prompt_k8i4_hadamard_row(float (&acc)[4][4][4], int lid) {
    constexpr unsigned FullMask = 0xffffffffu;
    // Bits 0-2: local H8 over n (bits 0-1) and half (bit 2), for each 32-dim block b.
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        // bit 0: n bit 0
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float a = acc[b][0][Off + h], c = acc[b][1][Off + h];
            acc[b][0][Off + h] = __fadd_rn(a, c);
            acc[b][1][Off + h] = __fsub_rn(a, c);
            const float d = acc[b][2][Off + h], e = acc[b][3][Off + h];
            acc[b][2][Off + h] = __fadd_rn(d, e);
            acc[b][3][Off + h] = __fsub_rn(d, e);
        }
        // bit 1: n bit 1
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float a = acc[b][0][Off + h], c = acc[b][2][Off + h];
            acc[b][0][Off + h] = __fadd_rn(a, c);
            acc[b][2][Off + h] = __fsub_rn(a, c);
            const float d = acc[b][1][Off + h], e = acc[b][3][Off + h];
            acc[b][1][Off + h] = __fadd_rn(d, e);
            acc[b][3][Off + h] = __fsub_rn(d, e);
        }
        // bit 2: C-column parity (half)
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float a = acc[b][n][Off + 0], c = acc[b][n][Off + 1];
            acc[b][n][Off + 0] = __fadd_rn(a, c);
            acc[b][n][Off + 1] = __fsub_rn(a, c);
        }
    }
    // Bits 3-4: dimension bits held by lid (within the four-lane query-row quad).
#pragma unroll
    for (int stride = 1; stride <= 2; stride <<= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float value = acc[b][n][Off + h];
                    const float peer =
                        __shfl_xor_sync(FullMask, value, stride, 4);
                    acc[b][n][Off + h] =
                        (lid & stride) != 0 ? __fsub_rn(peer, value) : __fadd_rn(value, peer);
                }
            }
        }
    }
    // Bits 5-6: the four 32-dim blocks (H4 over b, bit 5 then bit 6).
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float v0 = acc[0][n][Off + h], v1 = acc[1][n][Off + h];
            const float v2 = acc[2][n][Off + h], v3 = acc[3][n][Off + h];
            const float a0 = __fadd_rn(v0, v1), b0 = __fsub_rn(v0, v1);
            const float a1 = __fadd_rn(v2, v3), b1 = __fsub_rn(v2, v3);
            acc[0][n][Off + h] = __fadd_rn(a0, a1);
            acc[2][n][Off + h] = __fsub_rn(a0, a1);
            acc[1][n][Off + h] = __fadd_rn(b0, b1);
            acc[3][n][Off + h] = __fsub_rn(b0, b1);
        }
    }
    // Normalize by 1/sqrt(128); the transform is its own inverse.
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc[b][n][Off + h] =
                    __fmul_rn(acc[b][n][Off + h], kHadamardD128Scale);
            }
        }
    }
}

template <class G, class Metadata, bool Windowed>
__global__ __launch_bounds__(PromptK8i4Shape::Threads, 1) void prompt_k8i4_d128_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int8_t* __restrict__ cache_k,
    const std::uint8_t* __restrict__ cache_v, const __half* __restrict__ cache_k_scale,
    const __half* __restrict__ cache_v_scale, Metadata metadata,
    const std::int32_t* __restrict__ positions, float scale,
    __nv_bfloat16* __restrict__ out, std::int32_t width, std::int32_t sliding_window) {
    static_assert(G::kHeadDim == 128 && G::QHeads == 32 && G::KVHeads == 2 &&
                      G::GroupSize == 16,
                  "k8i4 prompt attention is instantiated for the [128,32,2] profile only");
    constexpr int D             = PromptK8i4Stage::D;
    constexpr int DB16          = D / 2;
    constexpr int Br            = PromptK8i4Shape::Br;
    constexpr int Bc            = kPromptK8i4D128Bc;
    constexpr int Threads       = PromptK8i4Shape::Threads;
    constexpr int Warps         = PromptK8i4Shape::Warps;
    constexpr int Groups        = kPromptK8i4D128Groups;
    constexpr int VGroups       = kPromptK8i4D128VGroups;
    constexpr int GroupKc       = kKVCacheInt8Group / 32; // 2
    constexpr int QKNt          = Bc / 8;                  // 8
    constexpr int PVKs          = Bc / 16;                 // 4
    constexpr int PackedRow     = D / 2;                   // 64 bytes
    constexpr int PackedVChunks = PackedRow / 16;          // 4
    constexpr int PackedVMask   = PackedVChunks - 1;       // 3
    constexpr int AccBlocks     = VGroups;                 // 4
    constexpr int AccTiles      = 4;
    constexpr float Log2E       = 1.4426950408889634f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(GroupKc == 2);
    static_assert(AccBlocks * AccTiles == D / 8);
    static_assert(PackedVChunks == 4 && PackedVMask == 3);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* q_i8     = reinterpret_cast<std::int8_t*>(smem_raw);
    __nv_bfloat16* q_b16  = reinterpret_cast<__nv_bfloat16*>(q_i8);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    // Longest-first issue order: the first QHeads CTAs take the last row block of every head.
    const int row_blocks = static_cast<int>(gridDim.x);
    const int linear     = static_cast<int>(blockIdx.x + blockIdx.y * gridDim.x);
    const int q_head     = linear % G::QHeads;
    const int q0         = (row_blocks - 1 - linear / G::QHeads) * Br;
    const int kv_head    = q_head / G::GroupSize;
    const int tokens     = metadata.valid_tokens(width);

    const auto store_row = [&](int row, int d0, float v0, float v1, float v2, float v3) {
        const int token = q0 + row;
        if (token >= width) { return; }
        const bool valid   = token < tokens;
        const uint2 packed = make_uint2(pack_bf16x2(valid ? v0 : 0.0f, valid ? v1 : 0.0f),
                                        pack_bf16x2(valid ? v2 : 0.0f, valid ? v3 : 0.0f));
        store_vec(&out[prompt_k8i4_q_index<G>(q_head, d0, token)], packed);
    };

    if (q0 >= tokens) {
        for (int element = tid; element < Br * (D / 4); element += Threads) {
            const int row = element / (D / 4);
            store_row(row, (element - row * (D / 4)) * 4, 0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();
    const int rows                  = min(Br, tokens - q0);
    const int max_query_abs         = base_pos + q0 + rows - 1;
    const int key_blocks            = max_query_abs / Bc + 1;
    const int min_query_low =
        Windowed ? max(0, base_pos + q0 - sliding_window + 1) : 0;
    const int kb_begin = min_query_low / Bc;
    const int kb_end   = key_blocks;

    const auto stage_base = [&](int stage) {
        return smem_raw + PromptK8i4Shape::QBytes + stage * PromptK8i4Stage::Bytes;
    };

    const auto issue_tile = [&](int kb) {
        unsigned char* base = stage_base(kb & 1);
        const int page      = block_table[kb];
        const int valid     = min(Bc, max_query_abs + 1 - kb * Bc);
        const std::int64_t k_base =
            paged_kv_page_head_offset<D, G::KVHeads>(page, kv_head);
        const std::int64_t v_base =
            paged_kv_page_head_offset<D / 2, G::KVHeads>(page, kv_head);
        const std::int64_t ks_base =
            paged_kv_page_head_offset<D / 64, G::KVHeads>(page, kv_head);
        const std::int64_t vs_base =
            paged_kv_page_head_offset<D / 32, G::KVHeads>(page, kv_head);

        // Plain INT8 K codes into the swizzled [64, 128] tile.
#pragma unroll
        for (int i = 0; i < PromptK8i4Stage::KBytes / 16 / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key   = chunk / (D / 16);
            const int c     = chunk % (D / 16);
            cp_async_zfill<16, Cache::cg>(
                base + key * D + ((c ^ (key & 7)) << 4),
                cache_k + k_base + key * D + c * 16, key < valid ? 16 : 0);
        }
        // Packed INT4 V codes into the swizzled [64, 64] tile (four 16-byte chunks per row).
#pragma unroll
        for (int i = 0; i < PromptK8i4Stage::VBytes / 16 / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key   = chunk / PackedVChunks;
            const int c     = chunk % PackedVChunks;
            cp_async_zfill<16, Cache::cg>(
                base + PromptK8i4Stage::VOffset + key * PackedRow +
                    ((c ^ (key & PackedVMask)) << 4),
                cache_v + v_base + key * PackedRow + c * 16, key < valid ? 16 : 0);
        }
        // K scales: two FP16 values (4 bytes) per key, contiguous in the page.
        constexpr int KScaleChunks = PromptK8i4Stage::KScaleBytes / 16;
        if (tid < KScaleChunks) {
            const int bytes = max(0, min(16, valid * Groups * 2 - tid * 16));
            const auto* scale_bytes = reinterpret_cast<const std::uint8_t*>(cache_k_scale) +
                                      ks_base * sizeof(__half);
            cp_async_zfill<16, Cache::cg>(
                base + PromptK8i4Stage::KScaleOffset + tid * 16,
                scale_bytes + tid * 16, bytes);
        }
        // V scales: four FP16 values (8 bytes) per key, contiguous in the page.
        constexpr int VScaleChunks = PromptK8i4Stage::VScaleBytes / 16;
        if (tid < VScaleChunks) {
            const int bytes = max(0, min(16, valid * VGroups * 2 - tid * 16));
            const auto* scale_bytes = reinterpret_cast<const std::uint8_t*>(cache_v_scale) +
                                      vs_base * sizeof(__half);
            cp_async_zfill<16, Cache::cg>(
                base + PromptK8i4Stage::VScaleOffset + tid * 16,
                scale_bytes + tid * 16, bytes);
        }
        cp_commit();
    };

    // The first tile's copy overlaps the Q encoding below.
    issue_tile(kb_begin);

    // Encode Q rows to plain INT8 per G64 group (no rotation for k8i4). Four rows at a time per
    // warp; a launch narrower than its CTA spreads rows over every warp.
    constexpr int QRows = 4;
    float* q_scale_s    = reinterpret_cast<float*>(stage_base((kb_begin + 1) & 1));
    const int active_q_groups = div_up(rows, 16) * (16 / QRows);
#pragma unroll 1
    for (int group = warp; group < active_q_groups; group += Warps) {
        const int r0 = group * QRows;
        float q_values[4 * QRows];
#pragma unroll
        for (int i = 0; i < QRows; ++i) {
            const int row    = r0 + i;
            const bool valid = row < rows;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q_values[4 * i + k] =
                    valid ? __bfloat162float(q[prompt_k8i4_q_index<G>(
                                q_head, lane + 32 * k, q0 + row)])
                          : 0.0f;
            }
        }
        float mx[QRows * Groups];
#pragma unroll
        for (int j = 0; j < QRows * Groups; ++j) {
            mx[j] = fmaxf(fabsf(q_values[2 * j]), fabsf(q_values[2 * j + 1]));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int j = 0; j < QRows * Groups; ++j) {
                mx[j] = fmaxf(mx[j], __shfl_xor_sync(FullMask, mx[j], offset));
            }
        }
#pragma unroll
        for (int i = 0; i < QRows; ++i) {
            const int row = r0 + i;
#pragma unroll
            for (int grp = 0; grp < Groups; ++grp) {
                const int d0   = grp * kKVCacheInt8Group + lane;
                const float x0 = q_values[4 * i + 2 * grp];
                const float x1 = q_values[4 * i + 2 * grp + 1];
                const float m  = mx[i * Groups + grp];
                const float qs = m > 0.0f ? m / 127.0f : 0.0f;
                const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
                prompt_k8i4_store_q_byte(q_i8, row, d0,
                                         kv_cache_int8_quant_code(x0, inv));
                prompt_k8i4_store_q_byte(q_i8, row, d0 + 32,
                                         kv_cache_int8_quant_code(x1, inv));
                if (lane == 0) { q_scale_s[row * Groups + grp] = qs; }
            }
        }
    }
    __syncthreads();

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int row_base = warp * 16;

    const bool warp_active  = row_base < rows;
    const int warp_min_qabs = base_pos + q0 + row_base;
    const int warp_max_qabs = base_pos + q0 + min(row_base + 15, rows - 1);
    const int warp_min_low =
        Windowed ? max(0, warp_min_qabs - sliding_window + 1) : 0;
    const int row0 = row_base + gid;
    const int row1 = row0 + 8;
    const int qabs0 = row0 < rows ? base_pos + q0 + row0 : -1;
    const int qabs1 = row1 < rows ? base_pos + q0 + row1 : -1;

    float q_scale_r[2][Groups];
#pragma unroll
    for (int grp = 0; grp < Groups; ++grp) {
        q_scale_r[0][grp] = warp_active ? q_scale_s[row0 * Groups + grp] : 0.0f;
        q_scale_r[1][grp] = warp_active ? q_scale_s[row1 * Groups + grp] : 0.0f;
    }

    float acc[AccBlocks][AccTiles][4];
#pragma unroll
    for (int b = 0; b < AccBlocks; ++b) {
#pragma unroll
        for (int n = 0; n < AccTiles; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[b][n][i] = 0.0f; }
        }
    }
    float running_m0     = -CUDART_INF_F;
    float running_m1     = -CUDART_INF_F;
    float running_l0     = 0.0f;
    float running_l1     = 0.0f;
    const float scale_l2 = scale * Log2E;

    unsigned pa[PVKs][4];
    float tile_alpha0 = 0.0f;
    float tile_alpha1 = 0.0f;
    int tile_shift    = 0;
    bool tile_live    = false;

    const auto qk_softmax = [&](int kb) {
        tile_live    = false;
        const int k0 = kb * Bc;
        if (!warp_active || k0 > warp_max_qabs) { return; }
        if constexpr (Windowed) {
            if (k0 + Bc - 1 < warp_min_low) { return; }
        }
        const unsigned char* base = stage_base(kb & 1);
        const __nv_bfloat16* k_b16 =
            reinterpret_cast<const __nv_bfloat16*>(base);
        const __half* ks_s =
            reinterpret_cast<const __half*>(base + PromptK8i4Stage::KScaleOffset);
        const __half* vs_s =
            reinterpret_cast<const __half*>(base + PromptK8i4Stage::VScaleOffset);

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        }
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            unsigned af[GroupKc][4];
#pragma unroll
            for (int kk = 0; kk < GroupKc; ++kk) {
                const int acol = (grp * GroupKc + kk) * 16 + a_coloff;
                ldmatrix_x4(
                    af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                    smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                     prompt_k8i4_swz(row_base + a_rowoff, acol)]));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                for (int kk = 0; kk < GroupKc; ++kk) {
                    const int brow = nt * 8 + a_rin;
                    const int bcol = (grp * GroupKc + kk) * 16 + b_koff;
                    unsigned bf[2];
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_b16[brow * DB16 +
                                                 prompt_k8i4_swz(brow, bcol)]));
                    mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2],
                           af[kk][3], bf[0], bf[1]);
                }
                const int keya  = nt * 8 + 2 * lid;
                const float ks0 = __half2float(ks_s[keya * Groups + grp]);
                const float ks1 = __half2float(ks_s[(keya + 1) * Groups + grp]);
                const float qs0 = q_scale_r[0][grp];
                const float qs1 = q_scale_r[1][grp];
                score[nt][0] =
                    __fmaf_rn(qs0 * ks0, static_cast<float>(c0), score[nt][0]);
                score[nt][1] =
                    __fmaf_rn(qs0 * ks1, static_cast<float>(c1), score[nt][1]);
                score[nt][2] =
                    __fmaf_rn(qs1 * ks0, static_cast<float>(c2), score[nt][2]);
                score[nt][3] =
                    __fmaf_rn(qs1 * ks1, static_cast<float>(c3), score[nt][3]);
            }
        }

        // A tile wholly inside every warp row's causal (and window) interval needs no mask.
        const int warp_max_low =
            Windowed ? max(0, warp_max_qabs - sliding_window + 1) : 0;
        const bool full_tile =
            (k0 + Bc - 1 <= warp_min_qabs) && (!Windowed || k0 >= warp_max_low);
        float bm0 = -CUDART_INF_F;
        float bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            if (!full_tile) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                bool ok00 = key0 <= qabs0;
                bool ok01 = key1 <= qabs0;
                bool ok10 = key0 <= qabs1;
                bool ok11 = key1 <= qabs1;
                if constexpr (Windowed) {
                    const int low0 = qabs0 - sliding_window + 1;
                    const int low1 = qabs1 - sliding_window + 1;
                    ok00 = ok00 && key0 >= low0;
                    ok01 = ok01 && key1 >= low0;
                    ok10 = ok10 && key0 >= low1;
                    ok11 = ok11 && key1 >= low1;
                }
                score[nt][0] = ok00 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] = ok01 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] = ok10 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] = ok11 ? score[nt][3] : -CUDART_INF_F;
            }
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0 = fmaxf(running_m0, bm0);
        const float nm1 = fmaxf(running_m1, bm1);
        const float nm0_scaled = nm0 == -CUDART_INF_F ? 0.0f : nm0 * scale_l2;
        const float nm1_scaled = nm1 == -CUDART_INF_F ? 0.0f : nm1 * scale_l2;
        tile_alpha0 = running_m0 == -CUDART_INF_F
                          ? 0.0f
                          : exp2_approx(__fmaf_rn(running_m0, scale_l2, -nm0_scaled));
        tile_alpha1 = running_m1 == -CUDART_INF_F
                          ? 0.0f
                          : exp2_approx(__fmaf_rn(running_m1, scale_l2, -nm1_scaled));
        running_m0 = nm0;
        running_m1 = nm1;

        float bl0 = 0.0f;
        float bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
            const float p01 = exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
            const float p10 = exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
            const float p11 = exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            pa[nt >> 1][(nt & 1) * 2 + 0] = pack_f16x2(p00, p01);
            pa[nt >> 1][(nt & 1) * 2 + 1] = pack_f16x2(p10, p11);
        }
        running_l0 = __fmaf_rn(running_l0, tile_alpha0, bl0);
        running_l1 = __fmaf_rn(running_l1, tile_alpha1, bl1);

        // Keep the FP16 PV partial representable; see prompt_i8_fa2.cuh.
        constexpr int ScaleWords = Bc * VGroups / 32 / 8;
        static_assert(ScaleWords == 1 || ScaleWords == 2);
        __half2 vmax2 = __float2half2_rn(0.0f);
#pragma unroll
        for (int w = 0; w < ScaleWords; ++w) {
            const uint4 v8 = load_vec<uint4>(&vs_s[8 * (lane + 32 * w)]);
            vmax2          = __hmax2(
                vmax2,
                __hmax2(__hmax2(__habs2(load_vec<__half2>(&v8.x)),
                                __habs2(load_vec<__half2>(&v8.y))),
                        __hmax2(__habs2(load_vec<__half2>(&v8.z)),
                                __habs2(load_vec<__half2>(&v8.w)))));
        }
        const float vmax = warp_max(fmaxf(__low2float(vmax2), __high2float(vmax2)), FullMask);
        tile_shift = 0;
        if (vmax > kPromptK8i4F16ScaleLimit) {
            const float bounded = fminf(vmax, 65504.0f);
            while (ldexpf(bounded, -tile_shift) > kPromptK8i4F16ScaleLimit) { ++tile_shift; }
        }
        tile_live = true;
    };

    const auto promote = [&](float (&a)[4], const unsigned (&h)[2], float unscale) {
        float2 r0 = __half22float2(load_vec<__half2>(&h[0]));
        float2 r1 = __half22float2(load_vec<__half2>(&h[1]));
        if (tile_shift != 0) {
            r0.x *= unscale;
            r0.y *= unscale;
            r1.x *= unscale;
            r1.y *= unscale;
        }
        a[0] = __fmaf_rn(a[0], tile_alpha0, r0.x);
        a[1] = __fmaf_rn(a[1], tile_alpha0, r0.y);
        a[2] = __fmaf_rn(a[2], tile_alpha1, r1.x);
        a[3] = __fmaf_rn(a[3], tile_alpha1, r1.y);
    };

    const auto pv = [&](int kb) {
        if (!tile_live) { return; }
        const unsigned char* base = stage_base(kb & 1);
        const unsigned char* v_s  = base + PromptK8i4Stage::VOffset;
        const __half* vs_s =
            reinterpret_cast<const __half*>(base + PromptK8i4Stage::VScaleOffset);
        const __half2 mul = __float2half2_rn(ldexpf(1.0f, -tile_shift));
        const float unscale = ldexpf(1.0f, tile_shift);
        const auto load_scales = [&](int grp, unsigned (&vsc)[PVKs][2]) {
#pragma unroll
            for (int j = 0; j < PVKs; ++j) {
                const int key = j * 16 + 2 * lid;
                __half2 lo    = __halves2half2(vs_s[key * VGroups + grp],
                                               vs_s[(key + 1) * VGroups + grp]);
                __half2 hi    = __halves2half2(vs_s[(key + 8) * VGroups + grp],
                                               vs_s[(key + 9) * VGroups + grp]);
                if (tile_shift != 0) {
                    lo = __hmul2(lo, mul);
                    hi = __hmul2(hi, mul);
                }
                vsc[j][0] = load_vec<unsigned>(&lo);
                vsc[j][1] = load_vec<unsigned>(&hi);
            }
        };
#pragma unroll
        for (int grp = 0; grp < VGroups; ++grp) {
            unsigned vsc[PVKs][2];
            load_scales(grp, vsc);
            unsigned h[4][2];
#pragma unroll
            for (int n = 0; n < 4; ++n) { h[n][0] = h[n][1] = 0u; }
#pragma unroll
            for (int jj = 0; jj < PVKs / 2; ++jj) {
                const int key = jj * 32 + a_mat * 8 + a_rin;
                unsigned r[4];
                ldmatrix_x4_t(
                    r[0], r[1], r[2], r[3],
                    smem_addr(&v_s[key * PackedRow +
                                   ((grp ^ (key & PackedVMask)) << 4)]));
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int j = 2 * jj + s;
                    unsigned lo[4];
                    unsigned hi[4];
                    prompt_k8i4_decode_v_quad(r[2 * s], vsc[j][0], lo);
                    prompt_k8i4_decode_v_quad(r[2 * s + 1], vsc[j][1], hi);
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        mma_f16_acc16(h[n][0], h[n][1], pa[j][0], pa[j][1],
                                      pa[j][2], pa[j][3], lo[n], hi[n]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) { promote(acc[grp][n], h[n], unscale); }
        }
    };

#pragma unroll 1
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        cp_wait<0>();
        __syncthreads();
        if (kb + 1 < kb_end) { issue_tile(kb + 1); }
        qk_softmax(kb);
        pv(kb);
    }

    running_l0 = warp_sum<4>(running_l0, FullMask);
    running_l1 = warp_sum<4>(running_l1, FullMask);
    const float inv_l0 = running_l0 > 0.0f ? __frcp_rn(running_l0) : 0.0f;
    const float inv_l1 = running_l1 > 0.0f ? __frcp_rn(running_l1) : 0.0f;

    // The accumulation is in the normalized-Hadamard basis of the k8i4 value plane; rotate both
    // rows back in FP32 before the BF16 store. All lanes of the warp participate in the shuffles.
    prompt_k8i4_hadamard_row<0>(acc, lid);
    prompt_k8i4_hadamard_row<2>(acc, lid);

    const auto block_values = [&](int b, int e, float inv, int half) {
        return make_float4(acc[b][0][e + half] * inv, acc[b][1][e + half] * inv,
                           acc[b][2][e + half] * inv, acc[b][3][e + half] * inv);
    };
    constexpr int BlockDims  = 32;
    constexpr int LaneDims   = 8;
    constexpr int LaneHalves = LaneDims / 4;
#pragma unroll
    for (int b = 0; b < AccBlocks; ++b) {
#pragma unroll
        for (int half = 0; half < LaneHalves; ++half) {
            const int d0    = b * BlockDims + LaneDims * lid + 4 * half;
            const float4 v0 = block_values(b, 0, inv_l0, half);
            const float4 v1 = block_values(b, 2, inv_l1, half);
            store_row(row0, d0, v0.x, v0.y, v0.z, v0.w);
            store_row(row1, d0, v1.x, v1.y, v1.z, v1.w);
        }
    }
}

} // namespace ninfer::ops::detail
