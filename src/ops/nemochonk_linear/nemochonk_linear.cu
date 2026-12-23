// Written for NInfer-3090 (NemoChonk's dense weights in fewer bytes). See include/ninfer/ops/nemochonk_linear.h.
#include "ninfer/ops/nemochonk_linear.h"

#include "core/device.h"
#include "ops/common/mma.cuh"
#include "ops/common/smem_limit.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kBlock      = kNemochonkCodeBlock;
constexpr int kExceptions = 7;

void require(bool ok, const char* op, const char* what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

struct Planes {
    const std::uint8_t* codes; // E4M3 codes or low bytes, [n][k]
    const std::uint8_t* nibbles; // Bf16c [n][k / 2]
    const std::uint8_t* heads; // Mxfp8 scales [n][k / 32], or Bf16c headers [n][k / 256][16]
};

Planes planes(const NemochonkCodedMatrix& m, const std::uint8_t* data) {
    const std::size_t cells = static_cast<std::size_t>(m.n) * m.k;
    return m.code == NemochonkCode::Mxfp8 ? Planes{data, nullptr, data + cells} : Planes{data, data + cells, data + cells + cells / 2};
}

void validate(const NemochonkCodedMatrix& m, const char* op) {
    require(m.data != nullptr && reinterpret_cast<std::uintptr_t>(m.data) % 16 == 0, op, "the planes must be 16-byte aligned");
    require(m.n > 0 && m.n % 16 == 0 && m.k > 0 && m.k % kBlock == 0, op, "n must be a multiple of 16 and k of 256");
}

// Four E4M3 codes of a group with E8M0 scale s as the BF16 words they were encoded from, two to a word. The code's magnitude
// bits, placed at BF16's exponent, are the value times 2^-120 exactly (subnormal codes included: the product normalizes).
__device__ __forceinline__ float mxfp8_factor(unsigned s) {
    // 2^(s - 127 + 120); the weights' scales are far below the one where this would overflow (nemochonk_encode checks each value).
    return __uint_as_float((s + 120U) << 23);
}
__device__ __forceinline__ unsigned mxfp8_word(unsigned code, float factor) {
    return (__float_as_uint(__uint_as_float((code & 0x7FU) << 20) * factor) >> 16) | ((code & 0x80U) << 8);
}
__device__ __forceinline__ uint4 mxfp8_words(uint2 codes, float factor) {
    const auto pair = [&](unsigned q, int shift) {
        return mxfp8_word((q >> shift) & 0xFFU, factor) | (mxfp8_word((q >> (shift + 8)) & 0xFFU, factor) << 16);
    };
    return make_uint4(pair(codes.x, 0), pair(codes.x, 16), pair(codes.y, 0), pair(codes.y, 16));
}

// Eight Bf16c values: low bytes, nibbles and the block's base, without its exceptions.
__device__ __forceinline__ uint4 bf16c_words(uint2 low, unsigned nibbles, unsigned base) {
    const unsigned b = base * 0x01000100U;
    const auto pair  = [&](unsigned bytes, unsigned select, int shift) {
        const unsigned q = (nibbles >> shift) & 0xFFU;
        const unsigned c = (q | (q << 12)) & 0x000F000FU;
        return __byte_perm(bytes, 0U, select) + b + ((c & 0x00070007U) << 8) + ((c & 0x00080008U) << 12);
    };
    return make_uint4(pair(low.x, 0x4140U, 0), pair(low.x, 0x4342U, 8), pair(low.y, 0x4140U, 16), pair(low.y, 0x4342U, 24));
}

__global__ void mxfp8_encode_kernel(const std::uint16_t* rows, std::int64_t groups, std::uint8_t* codes, std::uint8_t* scales, unsigned long long* inexact) {
    const std::int64_t g = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= groups) { return; }
    unsigned top = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) { top = max(top, (static_cast<unsigned>(rows[g * 32 + j]) >> 7) & 0xFFU); }
    // The largest value takes the code exponent 15: the finest grid that holds the group. The decode is arithmetic, so there 0x7F is
    // 1.875 x 2^8, not E4M3FN's NaN.
    const int s = max(static_cast<int>(top) - 8, 0);
    unsigned bad = 0;
    const float factor = mxfp8_factor(static_cast<unsigned>(s));
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const unsigned word = rows[g * 32 + j];
        // Truncation is enough: a value that is not on the grid is counted below.
        const float v       = __uint_as_float((word & 0x7FFFU) << 16) / factor;
        const unsigned code = ((__float_as_uint(v) >> 20) & 0x7FU) | ((word >> 8) & 0x80U);
        codes[g * 32 + j]   = static_cast<std::uint8_t>(code);
        if (mxfp8_word(code, factor) != word) { ++bad; }
    }
    scales[g] = static_cast<std::uint8_t>(s);
    if (bad != 0) { atomicAdd(inexact, static_cast<unsigned long long>(bad)); }
}

__global__ void bf16c_encode_kernel(const std::uint16_t* rows, std::int64_t blocks, std::uint8_t* low, std::uint8_t* nibbles, std::uint16_t* heads,
                                    unsigned long long* inexact) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= blocks) { return; }
    const std::uint16_t* v = rows + b * kBlock;
    unsigned top           = 0;
    for (int j = 0; j < kBlock; ++j) { top = max(top, (static_cast<unsigned>(v[j]) >> 8) & 0x7FU); }
    const unsigned base = top > 7U ? top - 7U : 0U;
    std::uint16_t* head = heads + b * 8;
    head[0]             = static_cast<std::uint16_t>(base);
    int listed = 0, bad = 0;
    for (int j = 0; j < kBlock; j += 2) {
        unsigned byte = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned word = v[j + i], u = (word >> 8) & 0x7FU;
            low[b * kBlock + j + i] = static_cast<std::uint8_t>(word);
            unsigned code           = (word >> 15) << 3;
            if (u >= base) {
                code |= u - base;
            } else if (listed < kExceptions) {
                head[1 + listed++] = static_cast<std::uint16_t>(static_cast<unsigned>(j + i) | (u << 9));
            } else {
                ++bad;
            }
            byte |= code << (4 * i);
        }
        nibbles[(b * kBlock + j) / 2] = static_cast<std::uint8_t>(byte);
    }
    for (; listed < kExceptions; ++listed) { head[1 + listed] = 0xFFFFU; }
    if (bad != 0) { atomicAdd(inexact, static_cast<unsigned long long>(bad)); }
}

// Eight values a thread.
template <NemochonkCode Code>
__global__ void decode_kernel(Planes p, std::int64_t chunks, uint4* __restrict__ out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= chunks) { return; }
    const uint2 low = reinterpret_cast<const uint2*>(p.codes)[i];
    if constexpr (Code == NemochonkCode::Mxfp8) {
        out[i] = mxfp8_words(low, mxfp8_factor(p.heads[i / 4]));
    } else {
        const auto* head = reinterpret_cast<const std::uint16_t*>(p.heads) + i / 32 * 8;
        uint4 words      = bf16c_words(low, reinterpret_cast<const unsigned*>(p.nibbles)[i], head[0]);
        const uint4 h    = *reinterpret_cast<const uint4*>(head);
        if ((h.x >> 16) != 0xFFFFU) {
            auto* w = reinterpret_cast<std::uint16_t*>(&words);
            for (int e = 1; e <= kExceptions; ++e) {
                const unsigned x = head[e];
                if (x != 0xFFFFU && (x & 0x1FFU) / 8 == static_cast<unsigned>(i % 32)) {
                    w[x & 7U] = static_cast<std::uint16_t>((w[x & 7U] & 0x80FFU) | ((x >> 9) << 8));
                }
            }
        }
        out[i] = words;
    }
}

// ops::linear's decode tile on NemoChonk's wide shapes (bf16_a16_sliced_k_mma.cuh with Bf16A16SlicedKMmaSchedule<16, 16, 4, 64, 2>),
// with the staged weights coded: a CTA stages a group of 256 values of 16 rows coded, decodes it into one BF16 tile, and then
// loads, multiplies and reduces exactly as that kernel does. 8 columns a CTA: a column's instructions there do not depend on the others.
constexpr int kRows    = 16;
constexpr int kColumns = 8;
constexpr int kKWarps  = 4;
constexpr int kWarpK   = kBlock / kKWarps;
constexpr int kStages  = 2;
constexpr int kThreads = kKWarps * 32;
constexpr int kTileBytes = kRows * kBlock * 2, kXBytes = kColumns * kBlock * 2;
template <NemochonkCode Code>
constexpr int kCodedBytes = kRows * (Code == NemochonkCode::Mxfp8 ? kBlock + 16 : kBlock + kBlock / 2 + 16); // scales padded to 16 a row
template <NemochonkCode Code>
constexpr int kStageBytes = kCodedBytes<Code> + kXBytes;
template <NemochonkCode Code>
constexpr int kSharedBytes = kTileBytes + kStages * kStageBytes<Code>;
static_assert(kSharedBytes<NemochonkCode::Bf16c> <= 32 * 1024 && kKWarps * 4 * 32 * 4 <= kTileBytes);

__device__ __forceinline__ int tile_col(int row, int col) { return (col & ~63) + ((((col & 63) >> 3) ^ (row & 7)) << 3) + (col & 7); }

template <NemochonkCode Code>
__global__ void __launch_bounds__(kThreads, 3)
    coded_linear_kernel(const __nv_bfloat16* __restrict__ x, Planes p, __nv_bfloat16* __restrict__ out, int rows, int k, int columns) {
    extern __shared__ __align__(16) unsigned char shared[];
    auto* tile        = reinterpret_cast<__nv_bfloat16*>(shared);
    auto* partial     = reinterpret_cast<float4*>(shared);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3;
    const int row0    = static_cast<int>(blockIdx.x) * kRows;
    const int column0 = static_cast<int>(blockIdx.y) * kColumns;
    const int groups  = k / kBlock;
    const auto stage_at = [&](int stage) { return shared + kTileBytes + stage * kStageBytes<Code>; };

    const auto stage_group = [&](int stage, int group) {
        unsigned char* at = stage_at(stage);
        for (int i = tid; i < kRows * (kBlock / 16); i += kThreads) {
            const int row = i / (kBlock / 16), c = i % (kBlock / 16);
            cp_async<16, Cache::cg>(at + i * 16, p.codes + static_cast<std::int64_t>(row0 + row) * k + group * kBlock + c * 16);
        }
        at += kRows * kBlock;
        if constexpr (Code == NemochonkCode::Mxfp8) {
            if (tid < kRows) { cp_async<8, Cache::ca>(at + tid * 16, p.heads + static_cast<std::int64_t>(row0 + tid) * (k / 32) + group * 8); }
        } else {
            for (int i = tid; i < kRows * (kBlock / 32); i += kThreads) {
                const int row = i / (kBlock / 32), c = i % (kBlock / 32);
                cp_async<16, Cache::cg>(at + i * 16, p.nibbles + (static_cast<std::int64_t>(row0 + row) * k + group * kBlock) / 2 + c * 16);
            }
            at += kRows * kBlock / 2;
            if (tid < kRows) { cp_async<16, Cache::cg>(at + tid * 16, p.heads + (static_cast<std::int64_t>(row0 + tid) * groups + group) * 16); }
        }
        auto* xs = reinterpret_cast<__nv_bfloat16*>(stage_at(stage) + kCodedBytes<Code>);
        for (int i = tid; i < kColumns * (kBlock / 8); i += kThreads) {
            const int column = i / (kBlock / 8), c = i % (kBlock / 8) * 8;
            const bool valid = column0 + column < columns;
            const auto from  = valid ? static_cast<std::int64_t>(column0 + column) * k + group * kBlock + c : 0;
            cp_async_zfill<16, Cache::cg>(&xs[column * kBlock + tile_col(column, c)], x + from, valid ? 16 : 0);
        }
    };

    // The staged group's 16 rows as BF16 words. Each thread takes 4 chunks of 8 values.
    const auto decode_group = [&](int stage) {
        const unsigned char* at    = stage_at(stage);
        const unsigned char* heads = at + kCodedBytes<Code> - kRows * 16;
#pragma unroll
        for (int i = 0; i < kRows * (kBlock / 8) / kThreads; ++i) {
            const int chunk = tid + i * kThreads, row = chunk / (kBlock / 8), c = chunk % (kBlock / 8);
            const uint2 low = reinterpret_cast<const uint2*>(at)[chunk];
            uint4 words;
            if constexpr (Code == NemochonkCode::Mxfp8) {
                words = mxfp8_words(low, mxfp8_factor(heads[row * 16 + c / 4]));
            } else {
                const unsigned nibbles = reinterpret_cast<const unsigned*>(at + kRows * kBlock)[chunk];
                words                  = bf16c_words(low, nibbles, *reinterpret_cast<const std::uint16_t*>(heads + row * 16));
            }
            *reinterpret_cast<uint4*>(&tile[row * kBlock + tile_col(row, c * 8)]) = words;
        }
        __syncthreads();
        if constexpr (Code == NemochonkCode::Bf16c) {
            if (tid < kRows * kExceptions) {
                const int row    = tid / kExceptions;
                const unsigned e = reinterpret_cast<const std::uint16_t*>(heads + row * 16)[1 + tid % kExceptions];
                if (e != 0xFFFFU) {
                    auto* word = reinterpret_cast<std::uint16_t*>(&tile[row * kBlock + tile_col(row, static_cast<int>(e & 0x1FFU))]);
                    *word      = static_cast<std::uint16_t>((*word & 0x80FFU) | ((e >> 9) << 8));
                }
            }
            __syncthreads();
        }
    };

    const int a_matrix = lane >> 3, a_row = (lane & 7) + ((a_matrix & 1) << 3), a_col = (a_matrix >> 1) << 3;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) << 3;
    float c[4] = {};
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
        if (stage < groups) {
            stage_group(stage, stage);
            cp_commit();
        }
    }
#pragma unroll 1
    for (int group = 0; group < groups; ++group) {
        if (group + kStages <= groups) {
            cp_wait<kStages - 1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const int stage = group % kStages;
        decode_group(stage);
        const auto* xs = reinterpret_cast<const __nv_bfloat16*>(stage_at(stage) + kCodedBytes<Code>);
#pragma unroll
        for (int step = 0; step < kWarpK / 16; ++step) {
            unsigned a[4], b[2];
            const int k0 = warp * kWarpK + step * 16;
            ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(tile + a_row * kBlock + tile_col(a_row, k0 + a_col)));
            ldmatrix_x2(b[0], b[1], smem_addr(xs + b_row * kBlock + tile_col(b_row, k0 + b_col)));
            mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        __syncthreads();
        const int next = group + kStages;
        if (next < groups) {
            stage_group(stage, next);
            cp_commit();
        }
    }
    // (warp 0 + warp 1) + (warp 2 + warp 3), as the BF16 tile reduces its K warps.
    if ((warp & 1) != 0) { partial[warp * 32 + lane] = make_float4(c[0], c[1], c[2], c[3]); }
    __syncthreads();
    if ((warp & 1) == 0) {
        const float4 v = partial[(warp + 1) * 32 + lane];
        c[0] += v.x, c[1] += v.y, c[2] += v.z, c[3] += v.w;
        if (warp != 0) { partial[warp * 32 + lane] = make_float4(c[0], c[1], c[2], c[3]); }
    }
    __syncthreads();
    if (warp == 0) {
        const float4 v = partial[2 * 32 + lane];
        c[0] += v.x, c[1] += v.y, c[2] += v.z, c[3] += v.w;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int column = column0 + 2 * lid + j;
            if (column < columns) {
                out[static_cast<std::int64_t>(column) * rows + row0 + gid]     = __float2bfloat16(c[j]);
                out[static_cast<std::int64_t>(column) * rows + row0 + gid + 8] = __float2bfloat16(c[2 + j]);
            }
        }
    }
}

// projection_fp32's persistent head kernel (projection_stream_kernel, K = 3072) over Bf16c rows: a lane's chunk i of a row lies in the
// row's block i, so a warp reads one header a step. The multiply-adds and the reduction are that kernel's.
constexpr int kHeadK = 3072, kHeadBlocks = kHeadK / kBlock, kHeadWarps = 16, kHeadThreads = kHeadWarps * 32;

struct HeadChunk {
    uint2 low;
    unsigned nibbles;
    uint4 head;
};

template <int Columns>
__global__ void __launch_bounds__(kHeadThreads, 1)
    coded_head_kernel(const uint4* __restrict__ x, Planes p, int rows, int columns, float* __restrict__ out) {
    extern __shared__ uint4 staged[]; // [columns][K / 8]
    constexpr int kChunks = kHeadK / 8;
    const int lane = static_cast<int>(threadIdx.x) % 32, stride = static_cast<int>(gridDim.x) * kHeadWarps;
    int row = static_cast<int>(blockIdx.x) * kHeadWarps + static_cast<int>(threadIdx.x) / 32;
    HeadChunk loaded[kHeadBlocks];
    const auto load = [&](int r, int i) {
        const std::int64_t chunk = static_cast<std::int64_t>(r) * kChunks + 32 * i + lane;
        return HeadChunk{reinterpret_cast<const uint2*>(p.codes)[chunk], reinterpret_cast<const unsigned*>(p.nibbles)[chunk],
                         reinterpret_cast<const uint4*>(p.heads)[static_cast<std::int64_t>(r) * kHeadBlocks + i]};
    };
    if (row < rows) {
#pragma unroll
        for (int i = 0; i < kHeadBlocks; ++i) { loaded[i] = load(row, i); }
    }
    for (int i = static_cast<int>(threadIdx.x); i < columns * kChunks; i += kHeadThreads) { staged[i] = x[i]; }
    __syncthreads();
    for (; row < rows; row += stride) {
        const int next      = row + stride;
        float sums[Columns] = {};
#pragma unroll
        for (int i = 0; i < kHeadBlocks; ++i) {
            const HeadChunk c = loaded[i];
            uint4 words       = bf16c_words(c.low, c.nibbles, c.head.x & 0xFFFFU);
            if ((c.head.x >> 16) != 0xFFFFU) { // the whole warp: the block has exceptions
                const unsigned e[4] = {c.head.x, c.head.y, c.head.z, c.head.w};
                unsigned* w         = &words.x;
                for (int j = 1; j <= kExceptions; ++j) {
                    const unsigned v = (e[j / 2] >> (16 * (j & 1))) & 0xFFFFU;
                    if (v != 0xFFFFU && (v & 0x1FFU) / 8 == static_cast<unsigned>(lane)) {
                        const unsigned at = v & 7U, shift = 16 * (at & 1U);
                        w[at / 2] = (w[at / 2] & ~(0x7F00U << shift)) | ((v >> 9) << (8 + shift));
                    }
                }
            }
            if (next < rows) { loaded[i] = load(next, i); }
            const unsigned w[4] = {words.x, words.y, words.z, words.w};
#pragma unroll
            for (int column = 0; column < Columns; ++column) {
                if (column < columns) {
                    const uint4 xp      = staged[column * kChunks + 32 * i + lane];
                    const unsigned v[4] = {xp.x, xp.y, xp.z, xp.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        sums[column] = fmaf(__uint_as_float(w[e] << 16), __uint_as_float(v[e] << 16), sums[column]);
                        sums[column] = fmaf(__uint_as_float(w[e] & 0xFFFF0000U), __uint_as_float(v[e] & 0xFFFF0000U), sums[column]);
                    }
                }
            }
        }
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && column < columns) { out[static_cast<std::size_t>(column) * rows + row] = v; }
        }
    }
}

template <int Columns>
void launch_head(const NemochonkCodedMatrix& m, const Tensor& x, int columns, Tensor& out, cudaStream_t stream) {
    constexpr int kShared = Columns * kHeadK * 2;
    static_assert(kShared <= kMaxDynamicSharedBytes);
    const int blocks = cuda_device_value_once([] {
        int device = 0, sms = 0, per_sm = 0;
        if (kShared > 48 * 1024 &&
            cudaFuncSetAttribute(coded_head_kernel<Columns>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared) != cudaSuccess) {
            return 0;
        }
        if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, coded_head_kernel<Columns>, kHeadThreads, kShared) != cudaSuccess) {
            return 0;
        }
        return sms * per_sm;
    });
    require(blocks > 0, "nemochonk_coded_head", "the kernel could not be configured");
    coded_head_kernel<Columns><<<std::min(blocks, (m.n + kHeadWarps - 1) / kHeadWarps), kHeadThreads, static_cast<std::size_t>(columns) * kHeadK * 2, stream>>>(
        static_cast<const uint4*>(x.data), planes(m, m.data), m.n, columns, static_cast<float*>(out.data));
}

void check_product(const Tensor& x, const NemochonkCodedMatrix& m, const Tensor& out, DType type, const char* op) {
    validate(m, op);
    require(x.dtype == DType::BF16 && x.ne[0] == m.k && x.ne[1] >= 1 && x.ne[1] <= kNemochonkCodedColumns && x.is_contiguous(), op, "x must be BF16 [k, 1..16]");
    require(out.dtype == type && out.ne[0] == m.n && out.ne[1] == x.ne[1] && out.is_contiguous(), op, "out does not match");
}

} // namespace

std::size_t nemochonk_coded_bytes(NemochonkCode code, std::int32_t n, std::int32_t k) {
    const std::size_t cells = static_cast<std::size_t>(n) * k;
    return code == NemochonkCode::Mxfp8 ? cells + cells / 32 : cells + cells / 2 + cells / kBlock * 16;
}

bool nemochonk_coded_linear_supports(std::int32_t n, std::int32_t k) {
#if defined(NINFER_SM70)
    (void)n, (void)k;
    return false; // another ladder there
#else
    // The registered shapes of the wide row class (src/ops/linear/bf16/bf16_dispatch.cpp, "NemoChonk").
    const auto in = [](std::int32_t v, std::initializer_list<std::int32_t> set) { return std::find(set.begin(), set.end(), v) != set.end(); };
    return (k == 3072 && in(n, {18528, 18432, 12288, 9216, 4608, 4096, 3072, 1536})) || (n == 3072 && in(k, {1536, 4096, 6144, 12288}));
#endif
}

bool nemochonk_coded_head_supports(std::int32_t n, std::int32_t k) {
#if defined(NINFER_SM70)
    (void)n, (void)k;
    return false;
#else
    return k == kHeadK && n > 0 && n % 16 == 0;
#endif
}

void nemochonk_encode(const void* rows, std::int32_t first, std::int32_t count, const NemochonkCodedMatrix& m, std::uint8_t* out,
                      unsigned long long* inexact, cudaStream_t stream) {
    validate(m, "nemochonk_encode");
    require(rows != nullptr && out == m.data && inexact != nullptr, "nemochonk_encode", "null or mismatched arrays");
    require(first >= 0 && count > 0 && first <= m.n - count, "nemochonk_encode", "rows outside the matrix");
    const Planes p           = planes(m, out);
    const std::int64_t at    = static_cast<std::int64_t>(first) * m.k, cells = static_cast<std::int64_t>(count) * m.k;
    const auto plane         = [](const std::uint8_t* base, std::int64_t offset) { return const_cast<std::uint8_t*>(base) + offset; };
    const auto grid          = [](std::int64_t items) { return static_cast<unsigned>((items + 255) / 256); };
    const auto* words        = static_cast<const std::uint16_t*>(rows);
    if (m.code == NemochonkCode::Mxfp8) {
        mxfp8_encode_kernel<<<grid(cells / 32), 256, 0, stream>>>(words, cells / 32, plane(p.codes, at), plane(p.heads, at / 32), inexact);
    } else {
        bf16c_encode_kernel<<<grid(cells / kBlock), 256, 0, stream>>>(words, cells / kBlock, plane(p.codes, at), plane(p.nibbles, at / 2),
                                                                      reinterpret_cast<std::uint16_t*>(plane(p.heads, at / kBlock * 16)), inexact);
    }
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_decode(const NemochonkCodedMatrix& m, Tensor& out, cudaStream_t stream) {
    validate(m, "nemochonk_decode");
    require(out.dtype == DType::BF16 && out.ne[0] == m.k && out.ne[1] == m.n && out.is_contiguous(), "nemochonk_decode", "out must be BF16 [k, n]");
    const std::int64_t chunks = static_cast<std::int64_t>(m.n) * m.k / 8;
    const auto grid           = static_cast<unsigned>((chunks + 255) / 256);
    if (m.code == NemochonkCode::Mxfp8) {
        decode_kernel<NemochonkCode::Mxfp8><<<grid, 256, 0, stream>>>(planes(m, m.data), chunks, static_cast<uint4*>(out.data));
    } else {
        decode_kernel<NemochonkCode::Bf16c><<<grid, 256, 0, stream>>>(planes(m, m.data), chunks, static_cast<uint4*>(out.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_coded_linear(const Tensor& x, const NemochonkCodedMatrix& m, Tensor& out, cudaStream_t stream) {
    check_product(x, m, out, DType::BF16, "nemochonk_coded_linear");
    const dim3 grid(static_cast<unsigned>(m.n / kRows), static_cast<unsigned>((x.ne[1] + kColumns - 1) / kColumns));
    const auto launch = [&]<NemochonkCode Code>() {
        coded_linear_kernel<Code><<<grid, kThreads, kSharedBytes<Code>, stream>>>(static_cast<const __nv_bfloat16*>(x.data), planes(m, m.data),
                                                                                 static_cast<__nv_bfloat16*>(out.data), m.n, m.k, x.ne[1]);
    };
    if (m.code == NemochonkCode::Mxfp8) {
        launch.template operator()<NemochonkCode::Mxfp8>();
    } else {
        launch.template operator()<NemochonkCode::Bf16c>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_coded_head(const Tensor& x, const NemochonkCodedMatrix& m, Tensor& out, cudaStream_t stream) {
    check_product(x, m, out, DType::FP32, "nemochonk_coded_head");
    require(m.code == NemochonkCode::Bf16c && m.k == kHeadK, "nemochonk_coded_head", "the matrix must be Bf16c with k = 3072");
    const int columns = x.ne[1];
    if (columns == 1) {
        launch_head<1>(m, x, columns, out, stream);
    } else if (columns == 2) {
        launch_head<2>(m, x, columns, out, stream);
    } else if (columns <= 4) {
        launch_head<4>(m, x, columns, out, stream);
    } else if (columns <= 8) {
        launch_head<8>(m, x, columns, out, stream);
    } else {
        launch_head<16>(m, x, columns, out, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
