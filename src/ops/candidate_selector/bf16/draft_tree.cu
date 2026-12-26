// Kernels of the draft tree's verification (ninfer/ops/draft_tree.h): the greedy walk that turns an
// accepted tree path into a chain, and the in-place moves of the path's columns and cache rows.
#include "ops/candidate_selector/bf16/draft_tree_kernels.h"
#include "core/device.h"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"

namespace ninfer::ops::detail {
namespace {

// One warp per row. The walk is at most K <= 63 steps over K columns, so lane 0 takes it over the
// row staged in shared memory, and the lanes then write the chain.
__global__ __launch_bounds__(32) void draft_tree_linearize_kernel(DraftTreeLinearizeArgs a) {
    __shared__ std::int32_t draft[kDraftTreeMaximumColumns], parent[kDraftTreeMaximumColumns],
        target[kDraftTreeMaximumColumns], path[kDraftTreeMaximumColumns];
    __shared__ int accepted;
    const int lane = threadIdx.x, batch = blockIdx.x, k = a.k, width = k + 1;
    std::int32_t* out_path    = a.path + batch * width;
    std::int32_t* drafts      = a.drafts + batch * k;
    std::int32_t* targets     = a.targets + batch * width;
    const std::int32_t* parents = a.parents + batch * k;
    if (a.tree_rows[batch] == 0) {
        for (int c = lane; c < width; c += 32) out_path[c] = c;
        return;
    }
    for (int c = lane; c < width; c += 32) {
        draft[c]  = c == 0 ? -1 : drafts[c - 1];
        parent[c] = c == 0 ? -1 : parents[c - 1];
        target[c] = targets[c];
        path[c]   = c;
    }
    __syncwarp();
    if (lane == 0) {
        const int extent = min(k, max(0, a.extents[batch]));
        int current = 0, steps = 0;
        while (steps < extent) {
            int next = 0;
            // Columns are opened in order, so the first match is the lowest column.
            for (int c = current + 1; c <= extent; ++c) {
                if (parent[c] == current && draft[c] == target[current]) { next = c; break; }
            }
            if (next == 0) break;
            path[++steps] = next;
            current       = next;
        }
        accepted = steps;
    }
    __syncwarp();
    const int a_count = accepted;
    const std::int32_t terminal = target[path[a_count]];
    for (int i = lane; i < width; i += 32) {
        out_path[i] = path[i];
        if (i <= a_count) targets[i] = target[path[i]];
        if (i < k) {
            if (i < a_count) drafts[i] = draft[path[i + 1]];
            else if (i == a_count) drafts[i] = (terminal + 1) % a.token_domain;
        }
    }
}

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

// One CTA per (layer, row). BF16 layers copy 16 bytes of K and V per (head, 8-element chunk).
// k8i4/rk4v4 layers copy the packed code planes in 16-byte chunks (threads 0..15 K, 16..23 V)
// and the FP16 scale planes in 32-bit chunks (threads 24..25 K, 26..29 V). Each lane walks its
// own plane/chunk over all moved columns in ascending order; the path is increasing with
// path[i] >= i, so no lane overwrites a row it has not read yet.
__global__ __launch_bounds__(32) void kv_cache_compact_tree_kernel(KvCompactTreeArgs a) {
    constexpr int D = 128, Heads = 2;
    const int layer = blockIdx.x, batch = blockIdx.y, t = threadIdx.x;
    const std::int32_t* path = a.path + batch * a.width;
    const int base           = a.base_positions[batch];
    const std::int32_t* table =
        a.tables[layer] + static_cast<std::int64_t>(a.table_rows[batch]) * a.table_strides[layer];
    if (a.storages[layer] == kKvCompactStorageBf16) {
        const int head = t / (D / 8), d = t % (D / 8) * 8;
        auto* keys   = static_cast<__nv_bfloat16*>(a.k_planes[layer]);
        auto* values = static_cast<__nv_bfloat16*>(a.v_planes[layer]);
        for (int i = 1; i < a.width; ++i) {
            const int from = path[i];
            if (from == i) continue;
            const auto source = paged_kv_element_offset<D, Heads>(table, head, base + from, d);
            const auto target = paged_kv_element_offset<D, Heads>(table, head, base + i, d);
            *reinterpret_cast<int4*>(keys + target) =
                *reinterpret_cast<const int4*>(keys + source);
            *reinterpret_cast<int4*>(values + target) =
                *reinterpret_cast<const int4*>(values + source);
        }
        return;
    }
    const bool rk4v4 = a.storages[layer] == kKvCompactStorageRk4V4;
    auto copy_code_chunks = [&](void* raw, int first_thread, int chunks_per_head, int leading) {
        const int lane = t - first_thread;
        if (lane < 0 || lane >= 2 * chunks_per_head) { return; }
        const int head = lane / chunks_per_head, chunk = lane % chunks_per_head;
        auto* plane    = static_cast<std::uint8_t*>(raw);
        for (int i = 1; i < a.width; ++i) {
            const int from = path[i];
            if (from == i) continue;
            const std::int64_t source =
                leading == 128
                    ? paged_kv_element_offset<128, Heads>(table, head, base + from, chunk * 16)
                    : paged_kv_element_offset<64, Heads>(table, head, base + from, chunk * 16);
            const std::int64_t target =
                leading == 128
                    ? paged_kv_element_offset<128, Heads>(table, head, base + i, chunk * 16)
                    : paged_kv_element_offset<64, Heads>(table, head, base + i, chunk * 16);
            *reinterpret_cast<uint4*>(plane + target) =
                *reinterpret_cast<const uint4*>(plane + source);
        }
    };
    // K codes: 128 B/head k8i4 (8 chunks x 2 heads), 64 B/head rk4v4 (4 chunks x 2 heads).
    copy_code_chunks(a.k_planes[layer], 0, rk4v4 ? 4 : 8, rk4v4 ? 64 : 128);
    // V codes are raw packed int4, 64 B/head, in both formats.
    copy_code_chunks(a.v_planes[layer], 16, 4, 64);
    const int head = t - 24;
    if (head >= 0 && head < Heads) {
        auto* scales = static_cast<__half*>(a.k_scale_planes[layer]);
        for (int i = 1; i < a.width; ++i) {
            const int from = path[i];
            if (from == i) continue;
            const auto source =
                paged_kv_element_offset<2, Heads>(table, head, base + from, 0);
            const auto target = paged_kv_element_offset<2, Heads>(table, head, base + i, 0);
            *reinterpret_cast<std::uint32_t*>(scales + target) =
                *reinterpret_cast<const std::uint32_t*>(scales + source);
        }
    } else {
        const int scale_lane = t - 26;
        if (scale_lane >= 0 && scale_lane < 2 * Heads) {
            const int value_head = scale_lane / 2, chunk = scale_lane % 2;
            auto* scales = static_cast<__half*>(a.v_scale_planes[layer]);
            for (int i = 1; i < a.width; ++i) {
                const int from = path[i];
                if (from == i) continue;
                const auto source =
                    paged_kv_element_offset<4, Heads>(table, value_head, base + from, chunk * 2);
                const auto target =
                    paged_kv_element_offset<4, Heads>(table, value_head, base + i, chunk * 2);
                *reinterpret_cast<std::uint32_t*>(scales + target) =
                    *reinterpret_cast<const std::uint32_t*>(scales + source);
            }
        }
    }
}

} // namespace

void draft_tree_linearize_launch(const DraftTreeLinearizeArgs& args, int batch, cudaStream_t stream) {
    draft_tree_linearize_kernel<<<batch, 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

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
