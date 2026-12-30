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

// Moves one Unit-sized piece of a plane whose rows are RowUnits units per KV head, column by column in
// ascending order. A path never points backwards (path[i] >= i), so each column is read before it is
// overwritten; pieces are independent, so threads need no barrier.
template <class Unit, int RowUnits, int Heads>
__device__ __forceinline__ void compact_plane_piece(void* plane, const std::int32_t* table,
                                                    const std::int32_t* path, int width, int base,
                                                    int piece) {
    auto* units    = static_cast<Unit*>(plane);
    const int head = piece / RowUnits, unit = piece % RowUnits;
    for (int i = 1; i < width; ++i) {
        const int from = path[i];
        if (from == i) continue;
        units[paged_kv_element_offset<RowUnits, Heads>(table, head, base + i, unit)] =
            units[paged_kv_element_offset<RowUnits, Heads>(table, head, base + from, unit)];
    }
}

// One CTA per (layer, row); 32 threads, each moving a few pieces.
//   BF16: a head's K and V rows are 256 bytes each, 16 pieces of 16 bytes.
//   k8i4: K codes 128 bytes a head, V codes 64, and FP16 scales, 2 for K and 4 for V.
//   rk4v4 D256: K and V codes 128 bytes a head each, and FP16 scales, 4 for K and 8 for V.
template <KvCompactStorage Storage>
__global__ __launch_bounds__(32) void kv_cache_compact_tree_kernel(KvCompactTreeArgs a) {
    constexpr int Heads = Storage == KvCompactStorage::Rk4v4D256 ? 4 : 2;
    const int layer = blockIdx.x, batch = blockIdx.y, t = threadIdx.x;
    const std::int32_t* path = a.path + batch * a.width;
    const int base           = a.base_positions[batch];
    const std::int32_t* table =
        a.tables + static_cast<std::int64_t>(a.table_rows[batch]) * a.table_stride;
    const auto move = [&]<class Unit, int RowUnits>(void* plane, int piece) {
        compact_plane_piece<Unit, RowUnits, Heads>(plane, table, path, a.width, base, piece);
    };
    if constexpr (Storage == KvCompactStorage::Rk4v4D256) {
        move.template operator()<int4, 8>(a.keys[layer], t);
        move.template operator()<int4, 8>(a.values[layer], t);
        if (t < Heads) {
            move.template operator()<int2, 1>(a.key_scales[layer], t);
            move.template operator()<int4, 1>(a.value_scales[layer], t);
        }
    } else if constexpr (Storage == KvCompactStorage::K8i4D128) {
        if (t < 16) {
            move.template operator()<int4, 8>(a.keys[layer], t);
        } else if (t < 24) {
            move.template operator()<int4, 4>(a.values[layer], t - 16);
        } else if (t < 26) {
            move.template operator()<std::uint32_t, 1>(a.key_scales[layer], t - 24);
        } else if (t < 28) {
            move.template operator()<int2, 1>(a.value_scales[layer], t - 26);
        }
    } else {
        move.template operator()<int4, 16>(a.keys[layer], t);
        move.template operator()<int4, 16>(a.values[layer], t);
    }
}

// The path's ReplaySSM records, all planes of one (layer, row): thread i of the grid's x moves unit i
// of the planes laid end to end. A path never points backwards, as above.
__global__ __launch_bounds__(256) void gdn_replay_compact_tree_kernel(ReplayCompactTreeArgs a) {
    const int layer = blockIdx.z, batch = blockIdx.y;
    const std::int32_t* path = a.path + batch * a.width;
    int unit                 = blockIdx.x * blockDim.x + threadIdx.x;
    int plane                = 0;
    while (plane < kReplayCompactPlanes && unit >= a.column_units[plane]) {
        unit -= a.column_units[plane++];
    }
    if (plane == kReplayCompactPlanes) return;
    const std::int64_t stride = a.column_units[plane];
    int4* row                 = static_cast<int4*>(a.planes[plane]) +
                (static_cast<std::int64_t>(layer) * a.record_capacity + batch) * a.width * stride + unit;
    for (int i = 1; i < a.width; ++i) {
        const int from = path[i];
        if (from != i) row[i * stride] = row[from * stride];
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

void kv_cache_compact_tree_launch(const KvCompactTreeArgs& args, KvCompactStorage storage,
                                  int layers, int batch, cudaStream_t stream) {
    const dim3 grid(layers, batch);
    switch (storage) {
    case KvCompactStorage::Bf16D128:
        kv_cache_compact_tree_kernel<KvCompactStorage::Bf16D128><<<grid, 32, 0, stream>>>(args);
        break;
    case KvCompactStorage::K8i4D128:
        kv_cache_compact_tree_kernel<KvCompactStorage::K8i4D128><<<grid, 32, 0, stream>>>(args);
        break;
    case KvCompactStorage::Rk4v4D256:
        kv_cache_compact_tree_kernel<KvCompactStorage::Rk4v4D256><<<grid, 32, 0, stream>>>(args);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gdn_replay_compact_tree_launch(const ReplayCompactTreeArgs& args, int layers, int batch,
                                    cudaStream_t stream) {
    int units = 0;
    for (const std::int32_t plane : args.column_units) units += plane;
    const dim3 grid((units + 255) / 256, batch, layers);
    gdn_replay_compact_tree_kernel<<<grid, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
