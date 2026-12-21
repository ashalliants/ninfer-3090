#include "ops/candidate_selector/bf16/candidate_selector_path_kernels.h"
#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ninfer/ops/speculative_round.h"
#include "ops/kernel/sampling_device.cuh"
#include <cuda_bf16.h>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr int kCandidates = 16, kRank = 256;

struct DeviceArgs {
    const std::int32_t* ids;
    const float* unary;
    const __nv_bfloat16* hidden;
    const std::int32_t* anchors;
    const __nv_bfloat16* predecessor;
    const __nv_bfloat16* successor;
    const std::int32_t* positions;
    const SamplingConfig* configs;
    std::int32_t* drafts;
    float* q;
    int steps;
};

struct alignas(16) SelectorShared {
    __nv_bfloat16 successors[kCandidates * kRank];
    float product[kRank];
    float edge[kCandidates];
    int predecessor, base_position;
    float temperature;
    unsigned long long seed;
};

// The probabilities written here are the same FP32 values consumed by the draw.
__device__ int draw_rank(float edge, float temperature, unsigned long long seed, int position,
                         float* q) {
    const int lane      = threadIdx.x & 31;
    const float maximum = warp_max(edge);
    if (temperature <= 0.0F) {
        const unsigned winners =
            __ballot_sync(kFullWarpMask, lane < kCandidates && edge == maximum);
        const int selected = winners == 0 ? 0 : __ffs(winners) - 1;
        if (lane < kCandidates) q[lane] = lane == selected ? 1.0F : 0.0F;
        return selected;
    }
    const float weight      = lane < kCandidates ? __expf((edge - maximum) / temperature) : 0.0F;
    const float probability = weight / warp_sum(weight);
    if (lane < kCandidates) q[lane] = probability;
    float uniform =
        lane == 0 ? sampling_uniform(seed, position, kSamplePurposeDFlash2Proposal, 0U) : 0.0F;
    uniform          = __shfl_sync(kFullWarpMask, uniform, 0);
    float cumulative = probability;
#pragma unroll
    for (int offset = 1; offset < kCandidates; offset *= 2) {
        const float previous = __shfl_up_sync(kFullWarpMask, cumulative, offset);
        if (lane >= offset) cumulative += previous;
    }
    const unsigned hits = __ballot_sync(kFullWarpMask, lane < kCandidates && uniform < cumulative);
    return hits ? __ffs(hits) - 1 : kCandidates - 1;
}

__device__ void score_row(const DeviceArgs& a, int column, SelectorShared& shared) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int token = lane == 0 ? a.ids[column * kCandidates + warp] : 0;
    token     = __shfl_sync(kFullWarpMask, token, 0);
    cp_async<16, Cache::cg>(&shared.successors[warp * kRank + lane * 8],
                            a.successor + static_cast<std::int64_t>(token) * kRank + lane * 8);
    cp_commit();
    // Publish the preceding draw before reading its token. Successor prefetch is independent.
    __syncthreads();
    if (tid < kRank)
        shared.product[tid] =
            __bfloat162float(
                a.predecessor[static_cast<std::int64_t>(shared.predecessor) * kRank + tid]) *
            __bfloat162float(a.hidden[static_cast<std::int64_t>(column) * kRank + tid]);
    cp_wait<0>();
    __syncthreads();
    {
        const int c = warp;
        float sum   = 0;
#pragma unroll
        for (int r = lane; r < kRank; r += 32)
            sum = fmaf(shared.product[r], __bfloat162float(shared.successors[c * kRank + r]), sum);
        sum = warp_reduce_sum(sum);
        if (lane == 0) shared.edge[c] = a.unary[column * kCandidates + c] + sum;
    }
    __syncthreads();
}

__global__ __launch_bounds__(512, 1) void selector_walk_kernel(DeviceArgs a) {
    __shared__ SelectorShared shared;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, batch = blockIdx.x;
    if (tid == 0) {
        shared.predecessor   = a.anchors[batch];
        shared.base_position = a.positions[batch];
        shared.temperature   = a.configs[batch].temperature;
        shared.seed          = a.configs[batch].seed;
    }
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const int column = batch * a.steps + step;
        score_row(a, column, shared);
        if (warp == 0) {
            const float edge   = lane < kCandidates ? shared.edge[lane] : -CUDART_INF_F;
            const int selected = draw_rank(edge, shared.temperature, shared.seed,
                                           shared.base_position + step, a.q + column * kCandidates);
            if (lane == 0) {
                shared.predecessor = a.ids[column * kCandidates + selected];
                a.drafts[column]   = shared.predecessor;
            }
        }
    }
}

__global__ __launch_bounds__(512, 2) void selector_lattice_kernel(DeviceArgs a, float* edges) {
    const int column = blockIdx.x, p = blockIdx.y;
    const int step = column % a.steps, batch = column / a.steps;
    if (step == 0 && p != 0) return;
    __shared__ SelectorShared shared;
    if (threadIdx.x == 0)
        shared.predecessor = step == 0 ? a.anchors[batch] : a.ids[(column - 1) * kCandidates + p];
    score_row(a, column, shared);
    if (threadIdx.x < kCandidates)
        edges[(static_cast<std::int64_t>(column) * kCandidates + p) * kCandidates + threadIdx.x] =
            shared.edge[threadIdx.x];
}

__global__ __launch_bounds__(32) void selector_lattice_walk_kernel(DeviceArgs a,
                                                                   const float* edges) {
    const int lane = threadIdx.x, batch = blockIdx.x;
    const auto seed         = a.configs[batch].seed;
    const float temperature = a.configs[batch].temperature;
    const int position      = a.positions[batch];
    int predecessor_rank    = 0;
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const int column = batch * a.steps + step;
        const float edge =
            lane < kCandidates
                ? edges[(static_cast<std::int64_t>(column) * kCandidates + predecessor_rank) *
                            kCandidates +
                        lane]
                : -CUDART_INF_F;
        int selected =
            draw_rank(edge, temperature, seed, position + step, a.q + column * kCandidates);
        predecessor_rank = selected;
        if (lane == 0) a.drafts[column] = a.ids[column * kCandidates + selected];
    }
}

// Tree selection (candidate_selector_tree). One warp per row over the lattice edges: an open node
// is a (parent column, lattice position, rank) whose summed log q is in `value`; each step takes the
// largest (ties to the lower open index, which was opened earlier or is the lower rank) and opens
// its children. At most 1 + 15 parents of 16 children are ever open.
constexpr int kTreeOpen = 16 * 16;

struct TreeArgs {
    const std::int32_t* ids;
    const float* edges;
    const std::int32_t* positions;
    const std::int32_t* extents;
    const SamplingConfig* configs;
    std::int32_t* drafts;
    float* q;
    std::int32_t* parents;
    unsigned long long* masks;
    std::int32_t* rope;
    std::int32_t* tree_rows;
    int steps;
    int siblings; // EXPERIMENT: >= 0 gives sampled rows a fixed shape
};

// The rows whose acceptance can walk a tree (speculative_accept_sparse_drafts): greedy rows decided
// by the target's raw argmax, and sampled rows on the raw logits with no relaxed threshold, whose
// recursive rejection sampling keeps the target's distribution.
__device__ int tree_kind(const SamplingConfig& c) {
    if (!sampling_uses_raw_logits(c)) return kDraftTreeChainRow;
    if (!(c.temperature > 0.0F)) return kDraftTreeGreedyRow;
    return c.relaxed_threshold > 0.0F ? kDraftTreeChainRow : kDraftTreeSampledRow;
}

__global__ __launch_bounds__(32) void selector_tree_kernel(TreeArgs a) {
    __shared__ float value[kTreeOpen];
    __shared__ short open_parent[kTreeOpen];
    __shared__ unsigned char open_position[kTreeOpen], open_rank[kTreeOpen];
    __shared__ unsigned long long column_mask[16];
    __shared__ int column_position[16], column_rank[16];
    const int lane = threadIdx.x, batch = blockIdx.x, k = a.steps, width = k + 1;
    const int extent = min(k, max(0, a.extents[batch]));
    const int base   = a.positions[batch];
    unsigned long long* masks = a.masks + batch * width;
    std::int32_t* parents     = a.parents + batch * k;
    const SamplingConfig& config = a.configs[batch];
    const int kind               = tree_kind(config);
    const bool sampled           = kind == kDraftTreeSampledRow;
    if (lane == 0) a.tree_rows[batch] = kind;
    if (kind == kDraftTreeChainRow) {
        for (int n = lane; n < width; n += 32) {
            masks[n] = n == 63 ? ~0ull : (2ull << n) - 1ull;
            if (n > 0) parents[n - 1] = n - 1;
        }
        return;
    }
    // log q of each child of (position, predecessor rank), from the edge row; lanes 0..15 hold one.
    // A sampled row's q is the edge softmax at its temperature, as the chain's draw takes it.
    const float inverse_temperature = sampled ? 1.0F / config.temperature : 1.0F;
    const auto child_log_q = [&](int position, int predecessor) {
        const float edge =
            lane < kCandidates
                ? a.edges[((static_cast<std::int64_t>(batch) * k + position) * kCandidates +
                           predecessor) * kCandidates + lane] * inverse_temperature
                : -CUDART_INF_F;
        const float maximum = warp_max(edge);
        const float sum     = warp_sum(lane < kCandidates ? __expf(edge - maximum) : 0.0F);
        return edge - maximum - __logf(sum);
    };
    int open = 0;
    // A sampled row perturbs each child's log q with Gumbel noise: siblings then come out of the
    // best-first order as draws from q without replacement, and a child's perturbed value (the
    // largest among those left) is independent of which token it is, so the tree's shape does not
    // depend on unseen tokens (speculative_accept_sparse_drafts' condition). q_n is written for
    // the acceptance.
    const auto open_children = [&](int parent, int position, int predecessor, float parent_value) {
        const float log_q = child_log_q(position, predecessor);
        float noise       = 0.0F;
        if (sampled && lane < kCandidates) {
            const float u = sampling_uniform(config.seed, base + position, kSamplePurposeDraftTree,
                                             static_cast<unsigned>(parent * kCandidates + lane)) +
                            0.5F / 16777216.0F;
            noise = -__logf(-__logf(u));
            a.q[(batch * k + parent) * kCandidates + lane] = __expf(log_q);
        }
        if (lane < kCandidates) {
            value[open + lane]         = parent_value + log_q + noise;
            open_parent[open + lane]   = static_cast<short>(parent);
            open_position[open + lane] = static_cast<unsigned char>(position);
            open_rank[open + lane]     = static_cast<unsigned char>(lane);
        }
        open += kCandidates;
        __syncwarp();
    };
    if (lane == 0) column_mask[0] = 1ull;
    const auto write_node = [&](int n, int parent, int position, int rank) {
        if (lane == 0) {
            const auto mask       = column_mask[parent] | (1ull << n);
            column_mask[n]        = mask;
            masks[n]              = mask;
            parents[n - 1]        = parent;
            a.drafts[batch * k + n - 1] = a.ids[(batch * k + position) * kCandidates + rank];
            a.rope[batch * width + n]   = base + position + 1;
        }
        __syncwarp();
    };
    const auto perturbed = [&](int parent, int position, int predecessor) {
        const float log_q = child_log_q(position, predecessor);
        float v           = -CUDART_INF_F;
        if (lane < kCandidates) {
            const float u = sampling_uniform(config.seed, base + position, kSamplePurposeDraftTree,
                                             static_cast<unsigned>(parent * kCandidates + lane)) +
                            0.5F / 16777216.0F;
            v = log_q - __logf(-__logf(u));
            a.q[(batch * k + parent) * kCandidates + lane] = __expf(log_q);
        }
        return v;
    };
    const auto take = [&](float& v) {
        float best = v;
        int index  = lane;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_value = __shfl_xor_sync(kFullWarpMask, best, offset);
            const int other_index   = __shfl_xor_sync(kFullWarpMask, index, offset);
            if (other_value > best || (other_value == best && other_index < index)) {
                best  = other_value;
                index = other_index;
            }
        }
        if (lane == index) v = -CUDART_INF_F;
        return index;
    };
    if (sampled && a.siblings >= 0) {
        const int roots = min(1 + a.siblings, extent);
        float v         = extent > 0 ? perturbed(0, 0, 0) : -CUDART_INF_F;
        int first_rank  = 0;
        for (int j = 1; j <= roots; ++j) {
            const int rank = take(v);
            if (j == 1) first_rank = rank;
            write_node(j, 0, 0, rank);
        }
        int parent = 1, predecessor = first_rank;
        for (int n = roots + 1; n <= extent; ++n) {
            const int position = n - roots;
            float w            = perturbed(parent, position, predecessor);
            const int rank     = take(w);
            write_node(n, parent, position, rank);
            parent      = n;
            predecessor = rank;
        }
    } else {
    if (extent > 0) open_children(0, 0, 0, 0.0F);
    for (int n = 1; n <= extent; ++n) {
        float best = -CUDART_INF_F;
        int index  = kTreeOpen;
        for (int i = lane; i < open; i += 32) {
            if (value[i] > best) { best = value[i]; index = i; }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_value = __shfl_xor_sync(kFullWarpMask, best, offset);
            const int other_index   = __shfl_xor_sync(kFullWarpMask, index, offset);
            if (other_value > best || (other_value == best && other_index < index)) {
                best  = other_value;
                index = other_index;
            }
        }
        const int parent = open_parent[index], position = open_position[index],
                  rank   = open_rank[index];
        __syncwarp();
        if (lane == 0) {
            value[index]          = -CUDART_INF_F;
            const auto mask       = column_mask[parent] | (1ull << n);
            column_mask[n]        = mask;
            column_position[n]    = position;
            column_rank[n]        = rank;
            masks[n]              = mask;
            parents[n - 1]        = parent;
            a.drafts[batch * k + n - 1] = a.ids[(batch * k + position) * kCandidates + rank];
            a.rope[batch * width + n]   = base + position + 1;
        }
        __syncwarp();
        // The last node's children could never be taken (and its q has no slot: nodes 0..K-1).
        if (n < extent && position + 1 < extent) open_children(n, position + 1, rank, best);
    }
    }
    for (int n = lane; n < width; n += 32) {
        if (n == 0) {
            masks[0]                = 1ull;
            a.rope[batch * width] = base;
        } else if (n > extent) {
            masks[n]                  = n == 63 ? ~0ull : (2ull << n) - 1ull;
            parents[n - 1]            = n - 1;
            a.rope[batch * width + n] = base + extent;
        }
    }
}

} // namespace

void candidate_selector_tree_launch(const Tensor& candidate_ids, const Tensor& unary_scores,
                                    const Tensor& projected_hidden, const Tensor& anchors,
                                    const Tensor& predecessor_codebook,
                                    const Tensor& successor_codebook, const Tensor& base_positions,
                                    const Tensor& current_extents, const SamplingConfig* configs,
                                    Tensor& drafts, Tensor& proposal_q, Tensor& parents,
                                    Tensor& ancestor_masks,
                                    Tensor& rope_positions, Tensor& tree_rows, float* edges,
                                    cudaStream_t stream) {
    const DeviceArgs args{static_cast<const std::int32_t*>(candidate_ids.data),
                          static_cast<const float*>(unary_scores.data),
                          static_cast<const __nv_bfloat16*>(projected_hidden.data),
                          static_cast<const std::int32_t*>(anchors.data),
                          static_cast<const __nv_bfloat16*>(predecessor_codebook.data),
                          static_cast<const __nv_bfloat16*>(successor_codebook.data),
                          static_cast<const std::int32_t*>(base_positions.data),
                          configs,
                          nullptr,
                          nullptr,
                          candidate_ids.ne[1]};
    const int batch = candidate_ids.ne[2];
    selector_lattice_kernel<<<dim3(args.steps * batch, kCandidates), 512, 0, stream>>>(args, edges);
    CUDA_CHECK(cudaGetLastError());
    const TreeArgs tree{static_cast<const std::int32_t*>(candidate_ids.data),
                        edges,
                        static_cast<const std::int32_t*>(base_positions.data),
                        static_cast<const std::int32_t*>(current_extents.data),
                        configs,
                        static_cast<std::int32_t*>(drafts.data),
                        static_cast<float*>(proposal_q.data),
                        static_cast<std::int32_t*>(parents.data),
                        static_cast<unsigned long long*>(ancestor_masks.data),
                        static_cast<std::int32_t*>(rope_positions.data),
                        static_cast<std::int32_t*>(tree_rows.data),
                        args.steps,
                        std::getenv("NINFER_EXP_TREE_SIBLINGS") ? std::atoi(std::getenv("NINFER_EXP_TREE_SIBLINGS")) : -1};
    selector_tree_kernel<<<batch, 32, 0, stream>>>(tree);
    CUDA_CHECK(cudaGetLastError());
}

void candidate_selector_path_launch(SelectorRoute route, const Tensor& candidate_ids,
                                    const Tensor& unary_scores, const Tensor& projected_hidden,
                                    const Tensor& anchors, const Tensor& predecessor_codebook,
                                    const Tensor& successor_codebook, const Tensor& base_positions,
                                    const SamplingConfig* configs, Tensor& drafts,
                                    Tensor& proposal_q, const SelectorWorkspace& workspace,
                                    cudaStream_t stream) {
    const DeviceArgs args{static_cast<const std::int32_t*>(candidate_ids.data),
                          static_cast<const float*>(unary_scores.data),
                          static_cast<const __nv_bfloat16*>(projected_hidden.data),
                          static_cast<const std::int32_t*>(anchors.data),
                          static_cast<const __nv_bfloat16*>(predecessor_codebook.data),
                          static_cast<const __nv_bfloat16*>(successor_codebook.data),
                          static_cast<const std::int32_t*>(base_positions.data),
                          configs,
                          static_cast<std::int32_t*>(drafts.data),
                          static_cast<float*>(proposal_q.data),
                          candidate_ids.ne[1]};
    if (route == SelectorRoute::Direct) {
        selector_walk_kernel<<<candidate_ids.ne[2], 512, 0, stream>>>(args);
    } else {
        auto* edges = static_cast<float*>(workspace.edges.data);
        selector_lattice_kernel<<<dim3(args.steps * candidate_ids.ne[2], kCandidates), 512, 0,
                                  stream>>>(args, edges);
        CUDA_CHECK(cudaGetLastError());
        selector_lattice_walk_kernel<<<candidate_ids.ne[2], 32, 0, stream>>>(args, edges);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
