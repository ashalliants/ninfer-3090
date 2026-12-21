#include "ops/attn_input_proj/ggml/ggml_attn_input_split.h"

#include "core/device.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads = 256;
constexpr int kValues  = 8; // one uint4 of BF16
// Columns go on grid y, whose limit is 65,535; a wider call (a prefill chunk can be any multiple
// of 128 up to the context) strides over its columns, so the launch never depends on that limit.
constexpr unsigned kMaxGridColumns = 65535;

// Thread (x, y) moves eight values of columns y, y + gridDim.y, ...: the segment holding them
// decides the destination and the offset within it.
__global__ void __launch_bounds__(kThreads)
    ggml_attn_input_split_kernel(const __nv_bfloat16* __restrict__ plane, int query_rows,
                                 int kv_rows, __nv_bfloat16* __restrict__ q,
                                 __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ gate,
                                 __nv_bfloat16* __restrict__ v, int cols) {
    const int rows = 2 * (query_rows + kv_rows);
    const int row =
        (static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x)) * kValues;
    if (row >= rows) return;
    __nv_bfloat16* destination;
    int width, offset;
    if (row < query_rows) {
        destination = q, width = query_rows, offset = row;
    } else if (row < query_rows + kv_rows) {
        destination = k, width = kv_rows, offset = row - query_rows;
    } else if (row < 2 * query_rows + kv_rows) {
        destination = gate, width = query_rows, offset = row - query_rows - kv_rows;
    } else {
        destination = v, width = kv_rows, offset = row - 2 * query_rows - kv_rows;
    }
    for (int column = static_cast<int>(blockIdx.y); column < cols; column += static_cast<int>(gridDim.y)) {
        const uint4 value =
            *reinterpret_cast<const uint4*>(plane + static_cast<std::size_t>(column) * rows + row);
        *reinterpret_cast<uint4*>(destination + static_cast<std::size_t>(column) * width + offset) =
            value;
    }
}

bool aligned(const void* pointer) { return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0; }

} // namespace

void ggml_attn_input_split(const __nv_bfloat16* plane, std::int32_t query_rows,
                           std::int32_t kv_rows, std::int32_t cols, __nv_bfloat16* q,
                           __nv_bfloat16* k, __nv_bfloat16* gate, __nv_bfloat16* v,
                           cudaStream_t stream) {
    if (query_rows <= 0 || kv_rows <= 0 || query_rows % kValues != 0 || kv_rows % kValues != 0 ||
        cols <= 0) {
        throw std::invalid_argument("ggml attention-input split: invalid geometry");
    }
    if (!aligned(plane) || !aligned(q) || !aligned(k) || !aligned(gate) || !aligned(v)) {
        throw std::invalid_argument(
            "ggml attention-input split: every tensor must be 16-byte aligned");
    }
    const int chunks = 2 * (query_rows + kv_rows) / kValues;
    const dim3 grid(static_cast<unsigned>((chunks + kThreads - 1) / kThreads),
                    std::min(static_cast<unsigned>(cols), kMaxGridColumns));
    ggml_attn_input_split_kernel<<<grid, kThreads, 0, stream>>>(plane, query_rows, kv_rows, q, k,
                                                                gate, v, cols);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
