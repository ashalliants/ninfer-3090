// QSA block selection (include/ninfer/ops/qsa.h): block scores on BF16 Tensor Cores, then an exact
// radix select per column written in ascending block order.
// Adapted from Infernix fd2aa93c9f8bc716d7ec1fea3c36abba067ad8de src/ops/qsa/qsa_select.cu
// (Apache-2.0): the score definition, the 2048-bin first radix digit over the order key and the
// group-of-columns scratch. Modified for NInfer: scores come from m16n8k16 BF16 MMA (four columns'
// four heads per 16 rows, relu and the head sum in the epilogue), the select is three
// histogram passes per column in one CTA with no candidate buffer, and the ascending write uses
// per-warp contiguous ranges.

#include "core/device.h"
#include "ops/common/smem_limit.h"
#include "ops/qsa/launch.h"

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/linear/common/sm70_tensor_core.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kDi       = kQsaIndexDim;
constexpr int kR        = kQsaBlockTokens;
constexpr int kTop      = kQsaTopBlocks;
constexpr int kHeads    = kQsaIndexHeads;
constexpr unsigned kAll = 0xffffffffU;

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("qsa ") + what + ": " + cudaGetErrorString(error));
    }
}

// ------------------------------------------------------------------------------------- scores

constexpr int kScoreThreads = 128; // four warps
constexpr int kTileColumns  = 16;  // 16 columns x 4 heads = 64 MMA rows
constexpr int kTileRows     = kTileColumns * kHeads;
constexpr int kTileBlocks   = kQsaScoreBlockTile; // 64 blocks, 16 per warp
constexpr int kRowStride    = kDi + 8;            // BF16 elements; 272 B rows avoid bank conflicts

struct ScoreShared {
    bf16 q[kTileRows][kRowStride];
    bf16 k[2][kTileBlocks][kRowStride];
    int blocks_hi;
};

__device__ __forceinline__ int complete_blocks(int position) { return (position + 1) / kR; }

// Stage the pooled keys of blocks [first, first + 64) of a tile; blocks at or past `limit` are
// zero-filled (their table entries need not exist).
__device__ __forceinline__ void stage_keys(bf16 (*dst)[kRowStride], const bf16* __restrict__ pooled,
                                           const std::int32_t* __restrict__ table, int first,
                                           int limit) {
    // 64 blocks x 256 B = 1024 chunks of 16 B.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int chunk = threadIdx.x + kScoreThreads * j;
        const int local = chunk >> 4, part = chunk & 15;
        const int block = first + local;
        const bool live = block < limit;
        const bf16* src = pooled;
        if (live) {
            const int token = block * kR;
            const int page  = paged_kv_physical_page(table, token);
            src             = pooled + static_cast<std::int64_t>(kDi / kR) * kPagedKVPageSize * page +
                  static_cast<std::int64_t>(kDi / kR) * (token & kPagedKVPageMask) + part * 8;
        }
        cp_async_zfill<16>(&dst[local][part * 8], src, live ? 16 : 0);
    }
}

// grid (block-tile CTAs, column tiles of the group). Each CTA keeps its 16 columns' queries and
// sweeps block tiles blockIdx.x, blockIdx.x + gridDim.x, ...
__global__ void __launch_bounds__(kScoreThreads)
    score_kernel(const bf16* __restrict__ index_q, const std::int32_t* __restrict__ positions,
                 const std::int32_t* __restrict__ table, const bf16* __restrict__ pooled,
                 int column_begin, int columns, int stride, float* __restrict__ scores) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sh       = *reinterpret_cast<ScoreShared*>(smem_raw);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tile_column0 = blockIdx.y * kTileColumns; // within the group

    if (threadIdx.x == 0) {
        int hi = 0;
        for (int c = 0; c < kTileColumns; ++c) {
            const int column = tile_column0 + c;
            if (column < columns) {
                const int n = complete_blocks(positions[column_begin + column]);
                // A column that keeps every block needs no scores.
                if (n > kTop) { hi = max(hi, n); }
            }
        }
        sh.blocks_hi = hi;
    }
    __syncthreads();
    const int blocks_hi = sh.blocks_hi;
    const int first_tile = blockIdx.x;
    if (first_tile * kTileBlocks >= blocks_hi) { return; }

    // Queries: 16 columns x 4 heads x 128 = 1024 chunks of 16 B (row r = column * 4 + head).
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int chunk = threadIdx.x + kScoreThreads * j;
        const int row = chunk >> 4, part = chunk & 15;
        const int column = tile_column0 + (row >> 2);
        const bool live  = column < columns;
        const bf16* src  = live ? index_q + (static_cast<std::int64_t>(column_begin + column) * kHeads +
                                            (row & 3)) * kDi + part * 8
                                : index_q;
        cp_async_zfill<16>(&sh.q[row][part * 8], src, live ? 16 : 0);
    }
    stage_keys(sh.k[0], pooled, table, first_tile * kTileBlocks, blocks_hi);
    cp_commit();

    int stage = 0;
    for (int tile = first_tile; tile * kTileBlocks < blocks_hi; tile += gridDim.x) {
        const int next = tile + gridDim.x;
        if (next * kTileBlocks < blocks_hi) {
            stage_keys(sh.k[stage ^ 1], pooled, table, next * kTileBlocks, blocks_hi);
        }
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        float acc[4][2][4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { acc[m][n][e] = 0.0F; }
            }
        }
#pragma unroll
        for (int s = 0; s < kDi / 16; ++s) {
            unsigned b[4];
            {
                const int mat = lane >> 3;
                const int row = warp * 16 + (lane & 7) + 8 * (mat >> 1);
                const int col = 16 * s + 8 * (mat & 1);
                ldmatrix_x4(b[0], b[1], b[2], b[3], smem_addr(&sh.k[stage][row][col]));
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                unsigned a[4];
                const int row = 16 * m + (lane & 15);
                const int col = 16 * s + 8 * (lane >> 4);
                ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(&sh.q[row][col]));
                mma_bf16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3], a[0], a[1], a[2],
                         a[3], b[0], b[1]);
                mma_bf16(acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3], a[0], a[1], a[2],
                         a[3], b[2], b[3]);
            }
        }

        // Epilogue: row 16 m + g is (column 4 m + g / 4, head g % 4), row 16 m + g + 8 is
        // (column 4 m + 2 + g / 4, head g % 4); the head sum crosses lanes 4 and 8 apart.
        const int g = lane >> 2, quad = lane & 3;
        const float scale = 0.08838834764831845F; // 1 / sqrt(128)
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = fmaxf(acc[m][n][e], 0.0F);
                    v += __shfl_xor_sync(kAll, v, 4);
                    v += __shfl_xor_sync(kAll, v, 8);
                    acc[m][n][e] = v * scale;
                }
                if ((g & 3) == 0) {
                    const int block = tile * kTileBlocks + warp * 16 + n * 8 + 2 * quad;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int column = tile_column0 + 4 * m + 2 * half + (g >> 2);
                        if (column < columns) {
                            float2 pair = make_float2(acc[m][n][2 * half], acc[m][n][2 * half + 1]);
                            *reinterpret_cast<float2*>(scores + static_cast<std::int64_t>(column) * stride +
                                                       block) = pair;
                        }
                    }
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }
    cp_wait<0>();
}

// On Volta, one m8n8k4 warp instruction covers four 8x8 quadrants of a 16x16 tile.
// Each CTA stages its queries once and advances through 64 keys at a time.
struct alignas(16) Sm70ScoreShared {
    __half q[kTileRows][kRowStride];
    __half k[kTileBlocks][kRowStride];
    int blocks_hi;
};

// Scale normalized BF16 operands by 16 before conversion to preserve small values.
// This experimental route can change ordering for nearly equal scores.
__device__ __forceinline__ unsigned sm70_score_pair(unsigned bf16_pair) {
    const float lo = __uint_as_float(bf16_pair << 16);
    const float hi = __uint_as_float(bf16_pair & 0xFFFF0000U);
    const __half2 h = __floats2half2_rn(16.0F * lo, 16.0F * hi);
    return load_vec<unsigned>(&h);
}

__device__ __forceinline__ uint4 sm70_score_chunk(uint4 x) {
    return make_uint4(sm70_score_pair(x.x), sm70_score_pair(x.y), sm70_score_pair(x.z), sm70_score_pair(x.w));
}

__device__ __forceinline__ void sm70_stage_score_chunk(__half* dst, const bf16* src) {
    uint4 packed{};
    if (src) { packed = sm70_score_chunk(load_vec<uint4>(src)); }
    *reinterpret_cast<uint4*>(dst) = packed;
}

__global__ void __launch_bounds__(kScoreThreads, 2)
    score_sm70_kernel(const bf16* __restrict__ index_q, const std::int32_t* __restrict__ positions,
                      const std::int32_t* __restrict__ table, const bf16* __restrict__ pooled,
                      int column_begin, int columns, int stride, float* __restrict__ scores) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    static_assert(kTileColumns == 16 && kHeads == 4 && kTileBlocks == 64);
    __shared__ Sm70ScoreShared sh;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int column0 = blockIdx.y * kTileColumns;
    if (tid == 0) {
        int hi = 0;
        for (int c = column0; c < min(columns, column0 + kTileColumns); ++c) {
            const int n = complete_blocks(positions[column_begin + c]);
            if (n > kTop) { hi = max(hi, n); }
        }
        sh.blocks_hi = hi;
    }
    __syncthreads();
    const int blocks_hi = sh.blocks_hi;
    const int first = blockIdx.x * kTileBlocks;
    if (first >= blocks_hi) { return; }

    constexpr int kChunksPerRow = kDi / 8;
#pragma unroll
    for (int j = 0; j < kTileRows * kChunksPerRow / kScoreThreads; ++j) {
        const int chunk = tid + kScoreThreads * j;
        const int row = chunk / kChunksPerRow;
        const int d = (chunk % kChunksPerRow) * 8;
        const int col = column0 + row / kHeads;
        const bf16* src = col < columns
                              ? index_q + (static_cast<std::int64_t>(column_begin + col) * kHeads +
                                           row % kHeads) * kDi + d
                              : nullptr;
        sm70_stage_score_chunk(&sh.q[row][d], src);
    }

    const int quadrant = (lane >> 2) & 3;
    const int fragment_lane = (lane & 3) | ((lane >> 4) << 2);
    const int query_row = 8 * (quadrant & 1) + fragment_lane;
    const int key_row = warp * 16 + 8 * (quadrant >> 1) + fragment_lane;
    // A tile's keys are requested a tile ahead, into registers: the loads (a page-table read, then 16 bytes of a
    // pooled key from wherever its page lies) are in flight under the tile before's products instead of holding
    // the whole CTA at the top of each tile. (BF16 zero is all bits clear, as the staged zero is.)
    constexpr int kKeyChunks = kTileBlocks * kChunksPerRow / kScoreThreads;
    uint4 ahead[kKeyChunks];
    const auto request = [&](int base) {
#pragma unroll
        for (int j = 0; j < kKeyChunks; ++j) {
            const int chunk = tid + kScoreThreads * j;
            const int block = base + chunk / kChunksPerRow;
            ahead[j]        = make_uint4(0, 0, 0, 0);
            if (block < blocks_hi) {
                const int token = block * kR;
                const int page  = paged_kv_physical_page(table, token);
                ahead[j] = load_vec<uint4>(pooled + static_cast<std::int64_t>(kDi / kR) * kPagedKVPageSize * page +
                                           static_cast<std::int64_t>(kDi / kR) * (token & kPagedKVPageMask) +
                                           (chunk % kChunksPerRow) * 8);
            }
        }
    };
    request(first);
    for (int base = first; base < blocks_hi; base += gridDim.x * kTileBlocks) {
#pragma unroll
        for (int j = 0; j < kKeyChunks; ++j) {
            const int chunk = tid + kScoreThreads * j;
            *reinterpret_cast<uint4*>(&sh.k[chunk / kChunksPerRow][(chunk % kChunksPerRow) * 8]) =
                sm70_score_chunk(ahead[j]);
        }
        __syncthreads();
        if (base + gridDim.x * kTileBlocks < blocks_hi) { request(base + gridDim.x * kTileBlocks); }

        float acc[kTileColumns / 4][8]{};
#pragma unroll 4
        for (int d = 0; d < kDi; d += 4) {
            const uint2 b = load_vec<uint2>(&sh.k[key_row][d]);
#pragma unroll
            for (int m = 0; m < kTileColumns / 4; ++m) {
                const uint2 a = load_vec<uint2>(&sh.q[16 * m + query_row][d]);
                float (&v)[8] = acc[m];
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                             : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]),
                               "+f"(v[6]), "+f"(v[7])
                             : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
            }
        }

        const int col_offset = 2 * (quadrant & 1) + (lane >> 4);
        const int key_offset = warp * 16 + 8 * (quadrant >> 1) + (lane & 2);
        constexpr float scale = 0.08838834764831845F / (16.0F * 16.0F);
#pragma unroll
        for (int m = 0; m < kTileColumns / 4; ++m) {
            const int column = column0 + 4 * m + col_offset;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int e = pair * 4;
                const float a = fmaxf(acc[m][e], 0.0F) + fmaxf(acc[m][e + 2], 0.0F);
                const float b = fmaxf(acc[m][e + 1], 0.0F) + fmaxf(acc[m][e + 3], 0.0F);
                const float2 score = make_float2((a + __shfl_xor_sync(kAll, a, 1)) * scale,
                                                (b + __shfl_xor_sync(kAll, b, 1)) * scale);
                if ((lane & 1) == 0 && column < columns && base + key_offset + 4 * pair < stride) {
                    *reinterpret_cast<float2*>(scores + static_cast<std::int64_t>(column) * stride +
                                               base + key_offset + 4 * pair) = score;
                }
            }
        }
        __syncthreads();
    }
#endif
}

// On with the sm_70 tensor cores (NINFER_SM70_TENSOR_CORES=1); NINFER_SM70_QSA_INDEX_HMMA=0 keeps the FP32 scores.
bool use_sm70_score_kernel() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_QSA_INDEX_HMMA");
        return value == nullptr || std::string_view(value) != "0";
    }();
    return enabled && sm70_tensor_cores_enabled();
}

// ------------------------------------------------------------------------------------- select

constexpr int kSelectThreads = 512;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kBins          = 2048;

// Monotone 32-bit order key of a score (+0 and -0 coincide).
__device__ __forceinline__ unsigned order_key(float score) {
    const unsigned u = __float_as_uint(score + 0.0F);
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}

// Block-wide inclusive scan of one int per thread (512 threads).
__device__ __forceinline__ int block_inclusive_scan(int value, int* warp_totals) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int other = __shfl_up_sync(kAll, value, o);
        if (lane >= o) { value += other; }
    }
    if (lane == 31) { warp_totals[warp] = value; }
    __syncthreads();
    if (warp == 0) {
        int total = lane < kSelectWarps ? warp_totals[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int other = __shfl_up_sync(kAll, total, o);
            if (lane >= o) { total += other; }
        }
        if (lane < kSelectWarps) { warp_totals[lane] = total; }
    }
    __syncthreads();
    const int before = warp == 0 ? 0 : warp_totals[warp - 1];
    __syncthreads();
    return value + before;
}

struct SelectShared {
    unsigned histogram[kBins];
    int warp_totals[kSelectWarps];
    int warp_above[kSelectWarps];
    int warp_equal[kSelectWarps];
    unsigned prefix;
    unsigned mask;
    int remaining;
    bool done;
};

// One CTA per column of the group.
__global__ void __launch_bounds__(kSelectThreads)
    select_kernel(const float* __restrict__ scores, int stride,
                  const std::int32_t* __restrict__ positions, int column_begin,
                  std::int32_t* __restrict__ selected, std::int32_t* __restrict__ counts) {
    __shared__ SelectShared sh;
    const int column = column_begin + blockIdx.x;
    const int n      = complete_blocks(positions[column]);
    std::int32_t* out = selected + static_cast<std::int64_t>(column) * kTop;
    if (n <= kTop) {
        for (int b = threadIdx.x; b < n; b += kSelectThreads) { out[b] = b; }
        if (threadIdx.x == 0) { counts[column] = n; }
        return;
    }
    const float* row = scores + static_cast<std::int64_t>(blockIdx.x) * stride;

    if (threadIdx.x == 0) {
        sh.prefix    = 0;
        sh.mask      = 0;
        sh.remaining = kTop;
        sh.done      = false;
    }
    // Three digits of the order key: bits [31:21], [20:10], [9:0].
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        // (Selects, not a constexpr table: a table indexed by the rolled loop lives in local memory.)
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const unsigned digit_mask = pass == 2 ? 0x3FFU : 0x7FFU;
        for (int i = threadIdx.x; i < kBins; i += kSelectThreads) { sh.histogram[i] = 0; }
        __syncthreads();
        if (sh.done) { break; }
        const unsigned prefix = sh.prefix, mask = sh.mask;
        for (int b = threadIdx.x; b < n; b += kSelectThreads) {
            const unsigned key = order_key(row[b]);
            if ((key & mask) == prefix) { atomicAdd(&sh.histogram[(key >> shift) & digit_mask], 1U); }
        }
        __syncthreads();
        // Thread i owns bins [4 i, 4 i + 4); scan them from the highest bin down.
        const int owner = kSelectThreads - 1 - threadIdx.x; // descending order of ownership
        int local       = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { local += static_cast<int>(sh.histogram[4 * owner + j]); }
        const int inclusive = block_inclusive_scan(local, sh.warp_totals);
        const int above     = inclusive - local; // keys in bins above this thread's range
        const int remaining = sh.remaining;
        __syncthreads();
        if (above < remaining && remaining <= inclusive) {
            int acc = above;
            for (int j = 3; j >= 0; --j) {
                const int bin   = 4 * owner + j;
                const int count = static_cast<int>(sh.histogram[bin]);
                if (acc + count >= remaining) {
                    sh.prefix    = prefix | (static_cast<unsigned>(bin) << shift);
                    sh.mask      = mask | (digit_mask << shift);
                    sh.remaining = remaining - acc;
                    sh.done      = count == remaining - acc; // the whole bin is taken
                    break;
                }
                acc += count;
            }
        }
        __syncthreads();
    }
    const unsigned prefix = sh.prefix, mask = sh.mask;
    const int take_equal  = sh.remaining;

    // Ascending write: warp w owns the contiguous block range [w * span, (w + 1) * span).
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int span = (n + kSelectWarps - 1) / kSelectWarps;
    const int lo = min(n, warp * span), hi = min(n, lo + span);
    int above_count = 0, equal_count = 0;
    for (int base = lo; base < hi; base += 32) {
        const int b         = base + lane;
        const unsigned key  = b < hi ? order_key(row[b]) : 0U;
        const bool live     = b < hi;
        const unsigned high = key & mask;
        above_count += __popc(__ballot_sync(kAll, live && high > prefix));
        equal_count += __popc(__ballot_sync(kAll, live && high == prefix));
    }
    if (lane == 0) {
        sh.warp_above[warp] = above_count;
        sh.warp_equal[warp] = equal_count;
    }
    __syncthreads();
    int above_before = 0, equal_before = 0;
    for (int w = 0; w < warp; ++w) {
        above_before += sh.warp_above[w];
        equal_before += sh.warp_equal[w];
    }
    int written = above_before + min(equal_before, take_equal);
    for (int base = lo; base < hi; base += 32) {
        const int b         = base + lane;
        const bool live     = b < hi;
        const unsigned key  = live ? order_key(row[b]) : 0U;
        const unsigned high = key & mask;
        const bool equal    = live && high == prefix;
        const unsigned equal_bits = __ballot_sync(kAll, equal);
        const int equal_rank = equal_before + __popc(equal_bits & ((1U << lane) - 1U));
        const bool take      = live && (high > prefix || (equal && equal_rank < take_equal));
        const unsigned take_bits = __ballot_sync(kAll, take);
        if (take) { out[written + __popc(take_bits & ((1U << lane) - 1U))] = b; }
        written += __popc(take_bits);
        equal_before += __popc(equal_bits);
    }
    if (threadIdx.x == 0) { counts[column] = kTop; }
}

} // namespace

std::int32_t qsa_score_stride(QsaExecutionEnvelope envelope) {
    const std::int32_t blocks = static_cast<std::int32_t>(envelope.max_visible_keys) / kR;
    return std::max(kTileBlocks, (blocks + kTileBlocks - 1) / kTileBlocks * kTileBlocks);
}

void qsa_select_group_launch(const Tensor& index_q, const Tensor& positions,
                             const Tensor& block_table, const Tensor& pooled_pages,
                             std::int32_t column_begin, std::int32_t columns,
                             QsaExecutionEnvelope envelope, float* scores, Tensor& selected,
                             Tensor& counts, DeviceExecutionView execution) {
    const std::int32_t stride      = qsa_score_stride(envelope);
    const std::int32_t block_tiles = stride / kTileBlocks;
    const std::int32_t column_tiles = (columns + kTileColumns - 1) / kTileColumns;
    // About eight CTAs per SM over the group, each sweeping its share of block tiles.
    const std::int32_t want = std::max(1, 8 * execution.multiprocessor_count / column_tiles);
    const dim3 grid(static_cast<unsigned>(std::min(block_tiles, want)),
                    static_cast<unsigned>(column_tiles));
    constexpr int kScoreShared = static_cast<int>(sizeof(ScoreShared));
    static_assert(kScoreShared <= kMaxDynamicSharedBytes, "exceeds the target's per-block shared memory");
    const auto* positions_data = static_cast<const std::int32_t*>(positions.data);
    const auto* queries = static_cast<const bf16*>(index_q.data);
    const auto* table = static_cast<const std::int32_t*>(block_table.data);
    const auto* keys = static_cast<const bf16*>(pooled_pages.data);
    if (use_sm70_score_kernel()) {
        score_sm70_kernel<<<grid, kScoreThreads, 0, execution.stream>>>(
            queries, positions_data, table, keys, column_begin, columns, stride, scores);
    } else {
        const bool reserved = cuda_device_value_once([] {
            return cudaFuncSetAttribute(score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kScoreShared) == cudaSuccess;
        });
        if (!reserved) { throw std::runtime_error("qsa select: cannot reserve score shared memory"); }
        score_kernel<<<grid, kScoreThreads, kScoreShared, execution.stream>>>(
            queries, positions_data, table, keys, column_begin, columns, stride, scores);
    }
    check_launch("block scores");
    select_kernel<<<columns, kSelectThreads, 0, execution.stream>>>(
        scores, stride, positions_data, column_begin, static_cast<std::int32_t*>(selected.data),
        static_cast<std::int32_t*>(counts.data));
    check_launch("block select");
}

} // namespace ninfer::ops::detail
