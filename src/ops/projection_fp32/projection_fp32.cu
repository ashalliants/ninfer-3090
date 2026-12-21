// Adapted from Infernix a3edb450 src/ops/projection_fp32/projection_fp32.cu (Apache-2.0).
// Modified for NInfer-3090: the BF16 segment form with its narrow and wide mappings only; the
// q8_g32_fp16/q4_g64_fp16 forms and the vocabulary-head tall and tensor-core mappings are not
// ported. Namespaces and includes are NInfer's.

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/smem_limit.h"
#include "ninfer/ops/projection_fp32.h"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#if defined(NINFER_SM70)
#    include <cuda_fp16.h>
#    include <mma.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads       = 256;
constexpr int kRowsPerWarp   = 4;
constexpr int kRowsPerCta    = kThreads / 32 * kRowsPerWarp;
constexpr int kColumns       = 8; // columns staged per CTA
constexpr int kMaxSegments   = kProjectionMaxWeights;
constexpr int kMaxK          = 3072; // the narrow kernels' (register arrays and staging are sized by it)
// The longest K projection_fp32 serves: beyond kMaxK only the wide mapping (it walks K in slices and has no
// K-sized state), which gives the same bits as the narrow ones.
constexpr int kMaxLongK      = 8192;
// The narrow kernels' second size: K up to DeepSeek-V4's hidden size (5120, 20 chunks a lane), which
// needs more registers and shared memory than the K <= 3072 instances, so it is a separate instantiation.
constexpr int kMaxMidK       = 5120;

struct Segments {
    const bf16* data[kMaxSegments];
    const bf16* x[kMaxSegments]; // projection_fp32_inputs: segment s's input (null: the kernel's x)
    int begin[kMaxSegments + 1]; // first output row of each segment, then the total
    int count;
    int rows; // the total again, at a fixed offset (see total_rows)
};

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("projection_fp32: ") + message); }
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

// The total row count. Segment fields are read at compile-time indices only: a runtime index into
// the kernel parameter would copy it to local memory and put a local load before the weight loads.
// (Selecting begin[count] by compile-time compares was folded back into that indexed load, so the
// host stores the total in its own field.)
__device__ __forceinline__ int total_rows(const Segments& segments) { return segments.rows; }

// The address of chunk `chunk` (8 elements) of output row `row`.
__device__ __forceinline__ const uint4* row_chunk(const Segments& segments, int row, int k,
                                                  int chunk) {
    const bf16* data = segments.data[0];
    int begin        = 0;
#pragma unroll
    for (int s = 1; s < kMaxSegments; ++s) {
        if (s < segments.count && row >= segments.begin[s]) {
            data  = segments.data[s];
            begin = segments.begin[s];
        }
    }
    return reinterpret_cast<const uint4*>(data + static_cast<std::size_t>(row - begin) * k) + chunk;
}

// Issues lane `lane`'s chunk loads of `row` (chunks lane, lane + 32, ...) into `loaded`.
template <int LaneChunks>
__device__ __forceinline__ void load_row(const Segments& segments, int row, int k, int chunks,
                                         int lane, uint4 (&loaded)[LaneChunks]) {
    const uint4* w = row_chunk(segments, row, k, 0);
#pragma unroll
    for (int i = 0; i < LaneChunks; ++i) {
        const int chunk = lane + 32 * i;
        if (chunk < chunks) { loaded[i] = w[chunk]; }
    }
}

// Warp w of a CTA owns rows first + w, first + w + Warps, ...; lane l accumulates the 8-element
// chunks l, l + 32, ... in order and the warp reduces by a fixed butterfly, so an output's bits
// depend only on K. A lane issues all of a row's chunk loads before its FMAs, and the first row's
// loads before x is staged, so the weights' DRAM trip overlaps the staging instead of following
// it. Decode-width calls give each warp one row (Threads = 128, RowsPerWarp = 1), so a router's
// latency is one DRAM round trip; wider calls keep four rows per warp, which stages x in fewer
// CTAs. Both mappings produce the same bits. Columns is the smallest of 1, 2, 4 and kColumns that
// holds the call's columns (a decode step's router is one column, a speculative verification's two
// to four): the same arithmetic per column in less code, which matters because a router call is
// short enough that fetching cold instructions dominated it on Volta (the 8-column form is 37 KiB of
// code: ~23-27 us a call in the model against ~10 us warm).
// Where a result goes: FP32 [rows, T], or rounded to BF16 (as cast_fp32_to_bf16 rounds) with rows
// [0, first_rows) in `first` and the rest in `second`.
struct Fp32Out {
    float* out;
    __device__ __forceinline__ void store(int row, int column, int rows, float v) const {
        out[static_cast<std::size_t>(column) * rows + row] = v;
    }
};
struct Bf16SplitOut {
    bf16* first;
    bf16* second;
    int first_rows;
    __device__ __forceinline__ void store(int row, int column, int rows, float v) const {
        if (row < first_rows) {
            first[static_cast<std::size_t>(column) * first_rows + row] = __float2bfloat16_rn(v);
        } else {
            const int second_rows = rows - first_rows;
            second[static_cast<std::size_t>(column) * second_rows + row - first_rows] = __float2bfloat16_rn(v);
        }
    }
};

template <int Threads, int RowsPerWarp, int Columns = kColumns, class Out = Fp32Out, int MaxK = kMaxK>
__global__ void __launch_bounds__(Threads)
    projection_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments, Out out) {
    constexpr int Warps          = Threads / 32;
    constexpr int kMaxLaneChunks = MaxK / 8 / 32; // 8-element chunks one lane reads per row
    // 16-byte x chunks of the CTA's columns, as one unrolled batch of at most this many per thread.
    constexpr int kStagePerThread = (Columns * MaxK / 8 + Threads - 1) / Threads;
    extern __shared__ uint4 staged[];
    const int first_column = blockIdx.y * kColumns;
    const int count        = min(Columns, columns - first_column);
    const int chunks       = k / 8;
    const int rows         = total_rows(segments);
    const int lane         = threadIdx.x % 32;
    const int first_row    = blockIdx.x * (Warps * RowsPerWarp) + threadIdx.x / 32;
    uint4 loaded[kMaxLaneChunks];
    if (first_row < rows) { load_row<kMaxLaneChunks>(segments, first_row, k, chunks, lane, loaded); }
    // The CTA's columns of x are contiguous, so chunk i of the staging is chunk i of x from there.
    // projection_fp32_inputs: the CTA's rows are of one segment (the host checks), whose input it stages.
    const bf16* input = x;
#pragma unroll
    for (int s = 0; s < kMaxSegments; ++s) {
        const int cta_row = blockIdx.x * (Warps * RowsPerWarp);
        if (s < segments.count && segments.x[s] != nullptr && cta_row >= segments.begin[s]) { input = segments.x[s]; }
    }
    const auto* xs = reinterpret_cast<const uint4*>(input + static_cast<std::size_t>(first_column) * k);
#pragma unroll
    for (int u = 0; u < kStagePerThread; ++u) {
        const int i = static_cast<int>(threadIdx.x) + u * Threads;
        if (i < count * chunks) {
            cp_async_mem<16>(staged + i, xs + i);
        }
    }
    cp_commit_mem();
    cp_wait_mem<0>();
    __syncthreads();
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int row = first_row + r * Warps;
        if (row >= rows) { return; }
        if (r > 0) { load_row<kMaxLaneChunks>(segments, row, k, chunks, lane, loaded); }
        float sums[Columns] = {};
#pragma unroll
        for (int i = 0; i < kMaxLaneChunks; ++i) {
            const int chunk = lane + 32 * i;
            if (chunk >= chunks) { break; }
            const uint4 packed = loaded[i];
            const bf16* wv     = reinterpret_cast<const bf16*>(&packed);
            float wf[8];
            for (int e = 0; e < 8; ++e) { wf[e] = __bfloat162float(wv[e]); }
            for (int column = 0; column < Columns; ++column) {
                if (column < count) {
                    const uint4 xp = staged[column * chunks + chunk];
                    const bf16* xv = reinterpret_cast<const bf16*>(&xp);
                    for (int e = 0; e < 8; ++e) {
                        sums[column] = fmaf(wf[e], __bfloat162float(xv[e]), sums[column]);
                    }
                }
            }
        }
        for (int column = 0; column < Columns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
            }
            if (lane == 0 && column < count) {
                out.store(row, first_column + column, rows, v);
            }
        }
    }
}

// Vocabulary heads at decode widths (NemoChonk's [262144, 3072] head at 1 to 16 columns): a persistent form of
// projection_kernel. The narrow mapping gives every warp one row and every CTA its own staging of x, and at 5 to 8
// columns its 16-warp CTA (86 registers) fits once per SM, so an SM alternates between loading a CTA's rows and
// computing them; 9 to 16 columns take two column groups, which read the weights twice. Here a CTA of 16 warps
// stages all the call's columns of x once (up to 16 x K BF16, 96 KiB at K = 3072), and each warp walks rows
// row0, row0 + stride, ... (stride = grid x 16), loading the next row's chunk i into the register it has just
// consumed, so a lane keeps its next row's 12 loads in flight while it computes, and the weights are read once for
// every column. A lane's chunks (lane, lane + 32, ...), each chunk's eight fmaf per column in element order and
// the butterfly over offsets 16..1 are projection_kernel's: an output's bits are the narrow and wide mappings'.
constexpr int kStreamWarps      = 16;
constexpr int kStreamThreads    = kStreamWarps * 32;
constexpr int kStreamMaxColumns = 2 * kColumns;
// The calls this route takes: K = 3072 (NemoChonk's hidden size) and at least this many rows, so only vocabulary
// heads. Other heads keep the route their published figures were measured on until they are measured on this one
// (the bits are the same either way).
constexpr int kStreamK       = 3072;
constexpr int kStreamMinRows = 32768;
static_assert(kStreamK <= kMaxK);

template <int Columns>
__global__ void __launch_bounds__(kStreamThreads, 1)
    projection_stream_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments,
                             float* __restrict__ out) {
    constexpr int kLaneChunks = kMaxK / 8 / 32;
    extern __shared__ uint4 staged[]; // [columns][chunks]
    const int chunks = k / 8;
    const int rows   = total_rows(segments);
    const int lane   = static_cast<int>(threadIdx.x) % 32;
    const int stride = static_cast<int>(gridDim.x) * kStreamWarps;
    int row          = static_cast<int>(blockIdx.x) * kStreamWarps + static_cast<int>(threadIdx.x) / 32;
    uint4 loaded[kLaneChunks];
    if (row < rows) { load_row<kLaneChunks>(segments, row, k, chunks, lane, loaded); }
    // The first rows' loads are in flight while x is staged (once for the CTA's whole run).
    const auto* xs = reinterpret_cast<const uint4*>(x);
    for (int i = static_cast<int>(threadIdx.x); i < columns * chunks; i += kStreamThreads) { staged[i] = xs[i]; }
    __syncthreads();
    for (; row < rows; row += stride) {
        const int next      = row + stride;
        const uint4* next_w = next < rows ? row_chunk(segments, next, k, 0) : nullptr;
        float sums[Columns] = {};
#pragma unroll
        for (int i = 0; i < kLaneChunks; ++i) {
            const int chunk = lane + 32 * i;
            if (chunk >= chunks) { break; }
            const uint4 packed = loaded[i];
            const bf16* wv     = reinterpret_cast<const bf16*>(&packed);
            float wf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { wf[e] = __bfloat162float(wv[e]); }
            if (next_w != nullptr) { loaded[i] = next_w[chunk]; } // the next row's chunk i, in flight from here
#pragma unroll
            for (int column = 0; column < Columns; ++column) {
                if (column < columns) {
                    const uint4 xp = staged[column * chunks + chunk];
                    const bf16* xv = reinterpret_cast<const bf16*>(&xp);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sums[column] = fmaf(wf[e], __bfloat162float(xv[e]), sums[column]);
                    }
                }
            }
        }
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
            }
            if (lane == 0 && column < columns) { out[static_cast<std::size_t>(column) * rows + row] = v; }
        }
    }
}

bool stream_route(int k, int columns, int rows) {
    return k == kStreamK && columns >= 1 && columns <= kStreamMaxColumns && rows >= kStreamMinRows;
}

template <int Columns>
void launch_projection_stream_columns(const bf16* x, int k, int columns, const Segments& segments, float* out,
                                      cudaStream_t stream) {
    constexpr int kMaxShared = Columns * kMaxK * static_cast<int>(sizeof(bf16));
    static_assert(kMaxShared <= kMaxDynamicSharedBytes);
    // Per device: the shared-memory attribute, then one CTA per SM it fits on (the kernel is persistent).
    const int blocks = cuda_device_value_once([] {
        if (kMaxShared > 48 * 1024 &&
            cudaFuncSetAttribute(projection_stream_kernel<Columns>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxShared) != cudaSuccess) {
            return 0;
        }
        int device = 0, sms = 0, per_sm = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, projection_stream_kernel<Columns>, kStreamThreads, kMaxShared) != cudaSuccess) {
            return 0;
        }
        return sms * per_sm;
    });
    require(blocks > 0, "the head kernel could not be configured");
    const int rows       = segments.rows;
    const int row_blocks = (rows + kStreamWarps - 1) / kStreamWarps;
    const std::size_t staged = static_cast<std::size_t>(columns) * k * sizeof(bf16);
    projection_stream_kernel<Columns>
        <<<std::min(blocks, row_blocks), kStreamThreads, staged, stream>>>(x, k, columns, segments, out);
}

void launch_projection_stream(const bf16* x, int k, int columns, const Segments& segments, float* out,
                              cudaStream_t stream) {
    if (columns == 1) {
        launch_projection_stream_columns<1>(x, k, columns, segments, out, stream);
    } else if (columns <= 2) {
        launch_projection_stream_columns<2>(x, k, columns, segments, out, stream);
    } else if (columns <= 4) {
        launch_projection_stream_columns<4>(x, k, columns, segments, out, stream);
    } else if (columns <= kColumns) {
        launch_projection_stream_columns<kColumns>(x, k, columns, segments, out, stream);
    } else {
        launch_projection_stream_columns<kStreamMaxColumns>(x, k, columns, segments, out, stream);
    }
}

#if defined(NINFER_SM70)
bool sm70_projection_direct_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_SM70_PROJ_DIRECT");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// Direct L1-cached decode/verify projection kernel for Volta (sm_70):
// - Zero SMEM staging & zero __syncthreads() (x <= 48 KiB fits in V100's 128 KiB L1 cache).
// - Compact #pragma unroll 1 K-loop with 1-chunk software prefetch (~3 KiB SASS vs 37 KiB unrolled
//   projection_kernel -> avoids Volta's 32 KiB L1 I-cache thrashing and 48-reg loaded[] bloat).
// - High SM utilization on small-row routers (e.g. 257-row MoE router: 129 CTAs @ 64 threads vs
//   17 CTAs @ 512 threads).
// Exact same chunk order, fmaf order, and warp butterfly as projection_kernel -> bit-identical.
__device__ __forceinline__ float2 proj_bf16x2_to_f2(std::uint32_t bits) {
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000U));
}

template <int Threads, int Columns, class Out = Fp32Out>
__global__ void __launch_bounds__(Threads, Columns == 8 ? (Threads == 64 ? 12 : 6) : (Threads == 64 ? 16 : 8))
    projection_direct_sm70_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments, Out out) {
    constexpr int Warps = Threads / 32;
    const int chunks    = k / 8;
    const int rows      = total_rows(segments);
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int row       = static_cast<int>(blockIdx.x) * Warps + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) { return; }

    const bf16* input = x;
#pragma unroll
    for (int s = 0; s < kMaxSegments; ++s) {
        if (s < segments.count && segments.x[s] != nullptr && row >= segments.begin[s]) { input = segments.x[s]; }
    }
    const int first_column = static_cast<int>(blockIdx.y) * Columns;
    const auto* xs         = reinterpret_cast<const uint4*>(input + static_cast<std::size_t>(first_column) * k);
    const uint4* roww      = row_chunk(segments, row, k, 0);
    const int count        = min(Columns, columns - first_column);

    uint4 cur = lane < chunks ? __ldg(roww + lane) : make_uint4(0, 0, 0, 0);
    float sums[Columns];
#pragma unroll
    for (int c = 0; c < Columns; ++c) { sums[c] = 0.0F; }

#pragma unroll 1
    for (int chunk = lane; chunk < chunks; chunk += 32) {
        const uint4 next = (chunk + 32 < chunks) ? __ldg(roww + chunk + 32) : make_uint4(0, 0, 0, 0);
        const float2 w0  = proj_bf16x2_to_f2(cur.x);
        const float2 w1  = proj_bf16x2_to_f2(cur.y);
        const float2 w2  = proj_bf16x2_to_f2(cur.z);
        const float2 w3  = proj_bf16x2_to_f2(cur.w);
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            if (column < count) {
                const uint4 xp  = __ldg(xs + column * chunks + chunk);
                const float2 x0 = proj_bf16x2_to_f2(xp.x);
                const float2 x1 = proj_bf16x2_to_f2(xp.y);
                const float2 x2 = proj_bf16x2_to_f2(xp.z);
                const float2 x3 = proj_bf16x2_to_f2(xp.w);
                float acc       = sums[column];
                acc             = fmaf(w0.x, x0.x, acc);
                acc             = fmaf(w0.y, x0.y, acc);
                acc             = fmaf(w1.x, x1.x, acc);
                acc             = fmaf(w1.y, x1.y, acc);
                acc             = fmaf(w2.x, x2.x, acc);
                acc             = fmaf(w2.y, x2.y, acc);
                acc             = fmaf(w3.x, x3.x, acc);
                acc             = fmaf(w3.y, x3.y, acc);
                sums[column]    = acc;
            }
        }
        cur = next;
    }

#pragma unroll
    for (int column = 0; column < Columns; ++column) {
        float v = sums[column];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
        }
        if (lane == 0 && column < count) { out.store(row, first_column + column, rows, v); }
    }
}

template <class Out>
void launch_projection_direct_sm70(const bf16* x, int k, int columns, int rows, const Segments& segments, Out out,
                                   cudaStream_t stream) {
    if (rows <= 640) {
        constexpr int threads = 64, rows_per_cta = threads / 32;
        const int col_tile      = columns == 1 ? 1 : columns <= 2 ? 2 : 4;
        const int column_groups = (columns + col_tile - 1) / col_tile;
        auto* kernel            = col_tile == 1   ? projection_direct_sm70_kernel<threads, 1, Out>
                                  : col_tile == 2 ? projection_direct_sm70_kernel<threads, 2, Out>
                                                  : projection_direct_sm70_kernel<threads, 4, Out>;
        kernel<<<dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups), threads, 0, stream>>>(
            x, k, columns, segments, out);
    } else {
        constexpr int threads = 128, rows_per_cta = threads / 32;
        const int col_tile      = columns == 1 ? 1 : columns <= 2 ? 2 : columns <= 4 ? 4 : kColumns;
        const int column_groups = (columns + col_tile - 1) / col_tile;
        auto* kernel            = col_tile == 1   ? projection_direct_sm70_kernel<threads, 1, Out>
                                  : col_tile == 2 ? projection_direct_sm70_kernel<threads, 2, Out>
                                  : col_tile == 4 ? projection_direct_sm70_kernel<threads, 4, Out>
                                                  : projection_direct_sm70_kernel<threads, kColumns, Out>;
        kernel<<<dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups), threads, 0, stream>>>(
            x, k, columns, segments, out);
    }
}
#endif

// Wide calls (prefill chunks). A CTA owns a kWideRows x kWideColumns output tile and walks K in
// slices of 256 elements, which is exactly one 8-element chunk per lane: in slice s lane l handles
// chunk 32 s + l, the narrow kernels' l-th lane partial in the same order. Each slice's weight
// rows and x columns are staged with cp.async (double-buffered); a warp owns a 4-row x 8-column
// sub-tile. After the last slice each warp reduces its partials by the same butterfly, so the bits
// equal the narrow kernels' (an output's summation still depends only on K).
constexpr int kWideRows        = 32; // output rows per CTA
constexpr int kWideColumns     = 16; // output columns per CTA
constexpr int kWideTileRows    = 4;  // per warp
constexpr int kWideTileColumns = 8;
constexpr int kWideRowWarps    = kWideRows / kWideTileRows;       // 8
constexpr int kWideColumnWarps = kWideColumns / kWideTileColumns; // 2
constexpr int kWideThreads     = kWideRowWarps * kWideColumnWarps * 32;
constexpr int kSliceChunks     = 32; // chunks per K slice: one per lane
constexpr int kStageWords      = (kWideRows + kWideColumns) * kSliceChunks; // 16-byte words/stage
constexpr int kWideSharedBytes = 2 * kStageWords * 16;
constexpr int kWideMinColumns  = 64; // narrower calls keep the narrow mapping (same bits)
static_assert(kWideThreads == 512 && kStageWords % kWideThreads == 0);

__device__ __forceinline__ void widen8(const uint4& packed, float (&out)[8]) {
    const auto* v = reinterpret_cast<const bf16*>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = __bfloat162float(v[i]); }
}

// 16 bytes from `src` to shared `dst`, or zeros when `valid` is false (src is then not read).
__device__ __forceinline__ void stage16(uint4* dst, const void* src, bool valid) {
    cp_async_zfill_mem<16>(dst, src, valid ? 16 : 0);
}

#if defined(NINFER_SM70)
bool sm70_projection_hmma_enabled() noexcept {
    static const bool on = [] {
        if (const char* v = std::getenv("NINFER_SM70_PROJECTION_HMMA"); v != nullptr && *v != '\0') {
            return std::strcmp(v, "0") != 0;
        }
        const char* tc = std::getenv("NINFER_SM70_TENSOR_CORES");
        return tc != nullptr && std::strcmp(tc, "1") == 0;
    }();
    return on;
}

constexpr int kHmmaRows       = 64;
constexpr int kHmmaCols       = 128;
constexpr int kHmmaStepK      = 64;
constexpr int kHmmaLd         = kHmmaStepK + 8; // 72 halves (144 B, bank-conflict-free)
constexpr int kHmmaCLd        = kHmmaCols + 4;  // 132 floats
constexpr int kHmmaThreads    = 256;            // 8 warps: 4 row warps x 2 col warps
constexpr int kHmmaSharedBytes =
    kHmmaRows * kHmmaCLd * static_cast<int>(sizeof(float)); // 33,792 B (>= As + Bs = 27,648 B); 2 CTAs/SM w/ 96 KiB

__device__ __forceinline__ uint4 proj_bf16x8_to_f16x8(uint4 v) {
    const auto* in = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 r;
    auto* out = reinterpret_cast<__half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(in[i]);
        out[i]         = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0F), 65504.0F),
                                           fminf(fmaxf(f.y, -65504.0F), 65504.0F));
    }
    return r;
}

__global__ void __launch_bounds__(kHmmaThreads, 2)
    projection_wide_hmma_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments,
                                float* __restrict__ out) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char smem[];
    auto* As             = reinterpret_cast<__half*>(smem);
    auto* Bs             = reinterpret_cast<__half*>(smem + kHmmaRows * kHmmaLd * sizeof(__half));
    const int rows       = total_rows(segments);
    const int first_row  = static_cast<int>(blockIdx.x) * kHmmaRows;
    const int first_col  = static_cast<int>(blockIdx.y) * kHmmaCols;
    const int tid        = static_cast<int>(threadIdx.x);
    const int line       = tid >> 3; // 0..31
    const int chunk_in_k = tid & 7;  // 0..7 (8 elements each -> 64 elements)
    const int warp       = tid >> 5;
    const int wr         = warp >> 1; // 0..3 (16 rows each)
    const int wc         = warp & 1;  // 0..1 (64 cols each = 4 x 16)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { wmma::fill_fragment(acc[j], 0.0F); }

    uint4 wv[2], xv[4];
    const auto prefetch = [&](int s) {
        const int chunk = s * 8 + chunk_in_k;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = first_row + line + i * 32;
            wv[i]       = r < rows ? __ldg(row_chunk(segments, r, k, chunk)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = first_col + line + j * 32;
            xv[j]       = c < columns
                              ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(c) * k + 8 * chunk))
                              : make_uint4(0, 0, 0, 0);
        }
    };

    const int steps = k / kHmmaStepK;
    prefetch(0);
#pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        if (s > 0) { __syncthreads(); }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            *reinterpret_cast<uint4*>(As + (line + i * 32) * kHmmaLd + chunk_in_k * 8) = proj_bf16x8_to_f16x8(wv[i]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<uint4*>(Bs + (line + j * 32) * kHmmaLd + chunk_in_k * 8) = proj_bf16x8_to_f16x8(xv[j]);
        }
        __syncthreads();
        if (s + 1 < steps) { prefetch(s + 1); }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, As + (wr * 16) * kHmmaLd + ks * 16, kHmmaLd);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, Bs + (wc * 64 + j * 16) * kHmmaLd + ks * 16, kHmmaLd);
                wmma::mma_sync(acc[j], a, b, acc[j]);
            }
        }
    }
    __syncthreads();
    auto* Cs = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(Cs + (wr * 16) * kHmmaCLd + (wc * 64 + j * 16), acc[j], kHmmaCLd, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < kHmmaRows * kHmmaCols; i += kHmmaThreads) {
        const int r = i % kHmmaRows;
        const int c = i / kHmmaRows;
        if (first_row + r < rows && first_col + c < columns) {
            out[static_cast<std::size_t>(first_col + c) * rows + (first_row + r)] = Cs[r * kHmmaCLd + c];
        }
    }
}
#endif

__global__ void __launch_bounds__(kWideThreads, 1)
    projection_wide_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments,
                           float* __restrict__ out) {
    extern __shared__ uint4 stage[]; // [2][rows then columns][kSliceChunks]
    const int chunks       = k / 8;
    const int slices       = (chunks + kSliceChunks - 1) / kSliceChunks;
    const int rows         = total_rows(segments);
    const int first_row    = static_cast<int>(blockIdx.x) * kWideRows;
    const int first_column = static_cast<int>(blockIdx.y) * kWideColumns;
    const auto issue       = [&](int slice, int buffer) {
        uint4* base = stage + buffer * kStageWords;
#pragma unroll
        for (int u = 0; u < kStageWords / kWideThreads; ++u) {
            const int i     = static_cast<int>(threadIdx.x) + u * kWideThreads;
            const int line  = i / kSliceChunks;
            const int chunk = slice * kSliceChunks + i % kSliceChunks;
            if (line < kWideRows) {
                const int row    = first_row + line;
                const bool valid = row < rows && chunk < chunks;
                stage16(base + i,
                        valid ? static_cast<const void*>(row_chunk(segments, row, k, chunk)) : x,
                        valid);
            } else {
                const int column = first_column + line - kWideRows;
                const bool valid = column < columns && chunk < chunks;
                stage16(base + i,
                        valid ? static_cast<const void*>(x + static_cast<std::size_t>(column) * k +
                                                         8 * chunk)
                              : x,
                        valid);
            }
        }
        cp_commit_mem();
    };
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    const int r0   = (warp % kWideRowWarps) * kWideTileRows;
    const int c0   = (warp / kWideRowWarps) * kWideTileColumns;
    float sums[kWideTileRows][kWideTileColumns] = {};
    issue(0, 0);
    for (int s = 0; s < slices; ++s) {
        if (s + 1 < slices) {
            issue(s + 1, (s + 1) & 1);
            cp_wait_mem<1>();
        } else {
            cp_wait_mem<0>();
        }
        __syncthreads();
        if (s * kSliceChunks + lane < chunks) { // the narrow kernels' loop ends at the last chunk
            const uint4* base = stage + (s & 1) * kStageWords;
            float wf[kWideTileRows][8];
#pragma unroll
            for (int r = 0; r < kWideTileRows; ++r) {
                widen8(base[(r0 + r) * kSliceChunks + lane], wf[r]);
            }
#pragma unroll
            for (int c = 0; c < kWideTileColumns; ++c) {
                float xf[8];
                widen8(base[(kWideRows + c0 + c) * kSliceChunks + lane], xf);
#pragma unroll
                for (int r = 0; r < kWideTileRows; ++r) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { sums[r][c] = fmaf(wf[r][i], xf[i], sums[r][c]); }
                }
            }
        }
        __syncthreads(); // the next iteration's issue overwrites this buffer
    }
#pragma unroll
    for (int r = 0; r < kWideTileRows; ++r) {
        const int row = first_row + r0 + r;
#pragma unroll
        for (int c = 0; c < kWideTileColumns; ++c) {
            const int column = first_column + c0 + c;
            float v          = sums[r][c];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
            }
            if (lane == 0 && row < rows && column < columns) {
                out[static_cast<std::size_t>(column) * rows + row] = v;
            }
        }
    }
}

// x's and the weights' checks, and the weights bound as segments (rows: their total).
Segments bind_segments(const Tensor& x, std::span<const Tensor* const> weights, int& rows, int max_k) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 &&
                x.ne[3] == 1,
            "x must be contiguous BF16 [K, T]");
    const int k = x.ne[0], columns = x.ne[1];
    require(k > 0 && k % 8 == 0 && k <= max_k && columns > 0,
            max_k == kMaxK ? "K must be a multiple of 8 up to 3072" : "K must be a multiple of 8 up to 8192");
    require(!weights.empty() && weights.size() <= kMaxSegments, "1 to kProjectionMaxWeights (8) weights");
    require(aligned16(x.data), "x must be 16-byte aligned");
    Segments segments{};
    segments.count = static_cast<int>(weights.size());
    rows           = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const Tensor& w = *weights[i];
        require(w.data != nullptr && w.dtype == DType::BF16 && w.is_contiguous() && w.ne[0] == k &&
                    w.ne[1] > 0 && w.ne[2] == 1 && w.ne[3] == 1 && aligned16(w.data),
                "each weight must be contiguous, 16-byte aligned BF16 [K, N]");
        segments.data[i]  = static_cast<const bf16*>(w.data);
        segments.begin[i] = rows;
        rows += w.ne[1];
    }
    segments.begin[segments.count] = rows;
    segments.rows                  = rows;
    return segments;
}

} // namespace

bool projection_bf16_split_supported(std::int32_t columns, std::int32_t k) noexcept {
#if defined(NINFER_SM70)
    return columns >= 1 && columns <= 2 * kColumns && k > 0 && k <= kMaxK;
#else
    return columns >= 1 && columns <= kColumns && k > 0 && k <= kMaxK;
#endif
}

void projection_bf16_split(const Tensor& x, std::span<const Tensor* const> weights, Tensor& first, Tensor& second,
                           cudaStream_t stream) {
    int rows                = 0;
    const Segments segments = bind_segments(x, weights, rows, kMaxK);
    const int k = x.ne[0], columns = x.ne[1];
    require(projection_bf16_split_supported(columns, x.ne[0]), "the BF16 split form serves 1 to 16 columns and K up to 3072");
    for (const Tensor* t : {&first, &second}) {
        require(t->data != nullptr && t->dtype == DType::BF16 && t->is_contiguous() && t->ne[1] == columns &&
                    t->ne[2] == 1 && t->ne[3] == 1,
                "the BF16 outputs must be contiguous BF16 [N, T]");
    }
    require(first.ne[0] > 0 && second.ne[0] > 0 && first.ne[0] + second.ne[0] == rows,
            "the BF16 outputs' rows must split the weights' rows");
    const std::size_t staged = static_cast<std::size_t>(std::min(kColumns, columns)) * k * sizeof(bf16);
    const int column_groups  = (columns + kColumns - 1) / kColumns;
#if defined(NINFER_SM70)
    if (sm70_projection_direct_enabled()) {
        launch_projection_direct_sm70(
            static_cast<const bf16*>(x.data), k, columns, rows, segments,
            Bf16SplitOut{static_cast<bf16*>(first.data), static_cast<bf16*>(second.data), static_cast<int>(first.ne[0])},
            stream);
    } else
#endif
    {
        constexpr int threads = 128, rows_per_warp = 1, rows_per_cta = threads / 32 * rows_per_warp;
        auto* kernel = columns == 1   ? projection_kernel<threads, rows_per_warp, 1, Bf16SplitOut>
                       : columns <= 2 ? projection_kernel<threads, rows_per_warp, 2, Bf16SplitOut>
                       : columns <= 4 ? projection_kernel<threads, rows_per_warp, 4, Bf16SplitOut>
                                      : projection_kernel<threads, rows_per_warp, kColumns, Bf16SplitOut>;
        kernel<<<dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups), threads, staged, stream>>>(
            static_cast<const bf16*>(x.data), k, columns, segments,
            Bf16SplitOut{static_cast<bf16*>(first.data), static_cast<bf16*>(second.data), static_cast<int>(first.ne[0])});
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_bf16_split: ") + cudaGetErrorString(error));
    }
}

void projection_fp32_inputs(std::span<const Tensor* const> inputs, std::span<const Tensor* const> weights, Tensor& out,
                            cudaStream_t stream) {
    require(!inputs.empty() && inputs.size() == weights.size(), "one input per weight");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
    int rows                = 0;
    Segments segments       = bind_segments(*inputs[0], weights, rows, kMaxK);
    const int k = inputs[0]->ne[0], columns = inputs[0]->ne[1];
    require(columns <= kColumns, "projection_fp32_inputs serves 1 to 8 columns");
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1, "out must be FP32 [sum N, T]");
    // As projection_fp32: 8 warps a CTA from 3 columns, when every segment is whole CTAs of 8 rows.
    bool whole = true;
    for (const Tensor* w : weights) { whole = whole && w->ne[1] % 8 == 0; }
    const int threads = columns > 2 && whole ? 256 : 128, rows_per_cta = threads / 32;
    bool distinct = false;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const Tensor& x = *inputs[i];
        require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[0] == k && x.ne[1] == columns && x.ne[2] == 1 &&
                    x.ne[3] == 1 && aligned16(x.data),
                "every input must be contiguous, 16-byte aligned BF16 [K, T] of one K and T");
        distinct = distinct || x.data != inputs[0]->data;
        segments.x[i] = static_cast<const bf16*>(x.data);
    }
    if (distinct) {
        for (const Tensor* w : weights) { require(w->ne[1] % rows_per_cta == 0, "with distinct inputs every N must be a multiple of 4"); }
    }
    const std::size_t staged = static_cast<std::size_t>(columns) * k * sizeof(bf16);
#if defined(NINFER_SM70)
    if (sm70_projection_direct_enabled()) {
        launch_projection_direct_sm70(static_cast<const bf16*>(inputs[0]->data), k, columns, rows, segments,
                                      Fp32Out{static_cast<float*>(out.data)}, stream);
    } else
#endif
    {
        auto* kernel = columns == 1     ? projection_kernel<128, 1, 1>
                       : columns <= 2   ? projection_kernel<128, 1, 2>
                       : threads == 128 ? (columns <= 4 ? projection_kernel<128, 1, 4> : projection_kernel<128, 1, kColumns>)
                       : columns <= 4   ? projection_kernel<256, 1, 4>
                                        : projection_kernel<256, 1, kColumns>;
        kernel<<<dim3((rows + rows_per_cta - 1) / rows_per_cta, 1), threads, staged, stream>>>(
            static_cast<const bf16*>(inputs[0]->data), k, columns, segments, Fp32Out{static_cast<float*>(out.data)});
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) { throw std::runtime_error(std::string("projection_fp32_inputs: ") + cudaGetErrorString(error)); }
}

void projection_fp32(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                     cudaStream_t stream) {
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(),
            "out must be contiguous FP32");
    int rows                = 0;
    const Segments segments = bind_segments(x, weights, rows, kMaxLongK);
    const int k = x.ne[0], columns = x.ne[1];
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1,
            "out must be FP32 [sum N, T]");
    const std::size_t staged =
        static_cast<std::size_t>(std::min(kColumns, columns)) * k * sizeof(bf16);
    const int column_groups = (columns + kColumns - 1) / kColumns;
#if defined(NINFER_SM70)
    // Volta keeps its direct kernel by default (the same bits); the head route runs when that is switched off.
    const bool head = !sm70_projection_direct_enabled() && stream_route(k, columns, rows);
#else
    const bool head = stream_route(k, columns, rows);
#endif
    if (head) {
        launch_projection_stream(static_cast<const bf16*>(x.data), k, columns, segments, static_cast<float*>(out.data),
                                 stream);
    } else if (k > kMaxK && k <= kMaxMidK && columns <= kColumns) {
        // DeepSeek-V4's K = 5120 projections at decode widths: the narrow mapping at its larger size.
        constexpr int threads = 128, rows_per_warp = 1, rows_per_cta = threads / 32 * rows_per_warp;
        auto* kernel = columns == 1   ? projection_kernel<threads, rows_per_warp, 1, Fp32Out, kMaxMidK>
                       : columns <= 2 ? projection_kernel<threads, rows_per_warp, 2, Fp32Out, kMaxMidK>
                       : columns <= 4 ? projection_kernel<threads, rows_per_warp, 4, Fp32Out, kMaxMidK>
                                      : projection_kernel<threads, rows_per_warp, kColumns, Fp32Out, kMaxMidK>;
        if (staged > 48 * 1024) {
            const bool configured = cuda_device_value_once([] {
                return cudaFuncSetAttribute(projection_kernel<threads, rows_per_warp, kColumns, Fp32Out, kMaxMidK>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kColumns * kMaxMidK * static_cast<int>(sizeof(bf16))) == cudaSuccess;
            });
            require(configured, "the narrow kernel's shared memory could not be configured");
        }
        kernel<<<dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups), threads, staged, stream>>>(
            static_cast<const bf16*>(x.data), k, columns, segments, Fp32Out{static_cast<float*>(out.data)});
    } else if (columns >= kWideMinColumns || k > kMaxK) {
#if defined(NINFER_SM70)
        if (columns >= kWideMinColumns && k % kHmmaStepK == 0 && sm70_projection_hmma_enabled()) {
            const bool hmma_cfg = cuda_device_value_once([] {
                (void)cudaFuncSetAttribute(projection_wide_hmma_kernel,
                                           cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
                return true;
            });
            (void)hmma_cfg;
            projection_wide_hmma_kernel<<<dim3((rows + kHmmaRows - 1) / kHmmaRows,
                                               (columns + kHmmaCols - 1) / kHmmaCols),
                                          kHmmaThreads, kHmmaSharedBytes, stream>>>(
                static_cast<const bf16*>(x.data), k, columns, segments, static_cast<float*>(out.data));
        } else
#endif
        {
            static_assert(kWideSharedBytes <= kMaxDynamicSharedBytes);
            const bool configured = cuda_device_value_once([] {
                return cudaFuncSetAttribute(projection_wide_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kWideSharedBytes) == cudaSuccess;
            });
            require(configured, "the wide kernel's shared memory could not be configured");
            projection_wide_kernel<<<dim3((rows + kWideRows - 1) / kWideRows,
                                          (columns + kWideColumns - 1) / kWideColumns),
                                     kWideThreads, kWideSharedBytes, stream>>>(
                static_cast<const bf16*>(x.data), k, columns, segments, static_cast<float*>(out.data));
        }
    } else if (columns <= 2 * kColumns) {
#if defined(NINFER_SM70)
        if (sm70_projection_direct_enabled()) {
            launch_projection_direct_sm70(static_cast<const bf16*>(x.data), k, columns, rows, segments,
                                          Fp32Out{static_cast<float*>(out.data)}, stream);
        } else
#endif
        {
            if (columns <= kColumns) {
                // One row a warp; 3 to 8 columns stage 4 to 8 times one column's x, so their CTAs take 8 or 16 warps (fewer
                // CTAs a SM fit the staging; more warps keep the weight loads in flight). Every warp's arithmetic, and so every
                // bit, is the 4-warp CTA's.
                const int threads = columns <= 2 ? 128 : columns <= 4 ? 256 : 512, rows_per_cta = threads / 32;
                auto* kernel = columns == 1   ? projection_kernel<128, 1, 1>
                               : columns <= 2 ? projection_kernel<128, 1, 2>
                               : columns <= 4 ? projection_kernel<256, 1, 4>
                                              : projection_kernel<512, 1, kColumns>;
                kernel<<<dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups), threads, staged, stream>>>(
                    static_cast<const bf16*>(x.data), k, columns, segments, Fp32Out{static_cast<float*>(out.data)});
            } else {
                projection_kernel<kThreads, kRowsPerWarp>
                    <<<dim3((rows + kRowsPerCta - 1) / kRowsPerCta, column_groups), kThreads, staged,
                        stream>>>(static_cast<const bf16*>(x.data), k, columns, segments,
                                  Fp32Out{static_cast<float*>(out.data)});
            }
        }
    } else {
        projection_kernel<kThreads, kRowsPerWarp>
            <<<dim3((rows + kRowsPerCta - 1) / kRowsPerCta, column_groups), kThreads, staged,
                stream>>>(static_cast<const bf16*>(x.data), k, columns, segments,
                          Fp32Out{static_cast<float*>(out.data)});
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32: ") + cudaGetErrorString(error));
    }
}

} // namespace ninfer::ops
