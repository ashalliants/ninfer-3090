// Kernels of the draft tree's verification (ninfer/ops/draft_tree.h): the in-place moves of the
// accepted path's columns and cache rows.
#include "ops/candidate_selector/bf16/draft_tree_kernels.h"
#include "core/device.h"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"

namespace ninfer::ops::detail {
namespace {

// Each thread owns 8 consecutive elements (16 bytes) of a column, or one when the columns are not
// 16-byte aligned; it applies the row's moves in column order, so a column is read before it is
// overwritten.
template <bool Vector>
__global__ __launch_bounds__(256) void draft_tree_compact_kernel(DraftTreeCompactArgs a) {
    __shared__ int path[kDraftTreeMaximumColumns];
    __shared__ int moves;
    const int batch = blockIdx.y;
    if (threadIdx.x == 0) moves = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < a.width; i += blockDim.x) {
        path[i] = a.path[batch * a.width + i];
        if (path[i] != i) atomicAdd(&moves, 1);
    }
    __syncthreads();
    if (moves == 0) return;
    const int row = a.rows ? a.rows[batch] : batch;
    auto* base    = static_cast<unsigned char*>(a.values) + static_cast<std::int64_t>(row) * a.row_bytes;
    constexpr int kElements = Vector ? 8 : 1;
    const std::int64_t element = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * kElements;
    if (element >= a.elements) return;
    for (int i = 1; i < a.width; ++i) {
        if (path[i] == i) continue;
        const auto* source = base + static_cast<std::int64_t>(path[i]) * a.column_bytes + element * 2;
        auto* target       = base + static_cast<std::int64_t>(i) * a.column_bytes + element * 2;
        if constexpr (Vector) {
            *reinterpret_cast<int4*>(target) = *reinterpret_cast<const int4*>(source);
        } else {
            *reinterpret_cast<std::uint16_t*>(target) = *reinterpret_cast<const std::uint16_t*>(source);
        }
    }
}

// One CTA per (layer, row); thread t copies 16 bytes of K and of V for KV head t / 16.
__global__ __launch_bounds__(32) void kv_cache_compact_tree_kernel(KvCompactTreeArgs a) {
    constexpr int D = 128, Heads = 2;
    const int layer = blockIdx.x, batch = blockIdx.y, t = threadIdx.x;
    const int head = t / (D / 8), d = t % (D / 8) * 8;
    const std::int32_t* path = a.path + batch * a.width;
    const int base           = a.positions[batch * a.width];
    const std::int32_t* table =
        a.tables + static_cast<std::int64_t>(a.table_rows[batch]) * a.table_stride;
    auto* keys   = a.keys[layer];
    auto* values = a.values[layer];
    for (int i = 1; i < a.width; ++i) {
        const int from = path[i];
        if (from == i) continue;
        const auto source = paged_kv_element_offset<D, Heads>(table, head, base + from, d);
        const auto target = paged_kv_element_offset<D, Heads>(table, head, base + i, d);
        *reinterpret_cast<int4*>(keys + target)   = *reinterpret_cast<const int4*>(keys + source);
        *reinterpret_cast<int4*>(values + target) = *reinterpret_cast<const int4*>(values + source);
    }
}

} // namespace


void draft_tree_compact_launch(const DraftTreeCompactArgs& args, int batch, bool vector,
                               cudaStream_t stream) {
    const std::int64_t units = vector ? args.elements / 8 : args.elements;
    const dim3 grid(static_cast<unsigned>((units + 255) / 256), static_cast<unsigned>(batch));
    if (vector) {
        draft_tree_compact_kernel<true><<<grid, 256, 0, stream>>>(args);
    } else {
        draft_tree_compact_kernel<false><<<grid, 256, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

void kv_cache_compact_tree_launch(const KvCompactTreeArgs& args, int layers, int batch,
                                  cudaStream_t stream) {
    kv_cache_compact_tree_kernel<<<dim3(layers, batch), 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
