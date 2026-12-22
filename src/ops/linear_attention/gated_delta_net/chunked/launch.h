#pragma once

#include "core/device.h"
#include "core/gdn_head_map.h"
#include "core/layout.h"
#include "ops/common/math.h"
#include "ops/linear_attention/gated_delta_net/common.h"

#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninfer::ops::detail::gated_delta_net::chunked {

inline constexpr int kChunkSize = 16;
inline constexpr int kMinTokens = 16;

// The width from which gated_delta_net takes the chunked kernels rather than the sequential
// recurrence. On sm_70 never: the chunked recurrence's TF32 and BF16 mma.sync are emulated there,
// and the sequential kernel, which keeps the whole update in FP32, is both faster and closer to
// exact -- Qwen3.8-27B on a V100: prefill +3.6-4% at 1k-4k-token prompts with identical greedy
// output, and perplexity 6.00650 against 6.00980 (2,292 tokens, ctx 1024/512).
#if defined(NINFER_SM70)
inline constexpr int kPrefillMinTokens = std::numeric_limits<int>::max();
#else
inline constexpr int kPrefillMinTokens = kMinTokens;
#endif
inline constexpr float kNormEps = 1.0e-6F;

struct Arguments {
    const __nv_bfloat16 *q, *k, *v;
    const float *g, *beta, *state_in;
    float* state_out;
    __nv_bfloat16* out;
    int qk_heads, value_heads, tokens;
    float scale;
};

// Value head `head`'s Q/K head under the compile-time map (core/gdn_head_map.h), and whether it is
// the first value head reading that Q/K head (the one that publishes its packet).
template <GdnHeadMap Map>
__host__ __device__ inline int qk_head_of(const Arguments& args, int head) {
    if constexpr (Map == GdnHeadMap::Tiled) { return head % args.qk_heads; }
    return head / (args.value_heads / args.qk_heads);
}

template <GdnHeadMap Map>
__host__ __device__ inline bool publishes_qk(const Arguments& args, int head) {
    if constexpr (Map == GdnHeadMap::Tiled) { return head < args.qk_heads; }
    return head % (args.value_heads / args.qk_heads) == 0;
}

// Q/K are independent of value-head gates. One packet is shared by every value head reading it.
struct alignas(256) QkChunk {
    __nv_bfloat16 q[kChunkSize * kStateDim];
    __nv_bfloat16 k[kChunkSize * kStateDim];
};

struct alignas(256) ControlChunk {
    // With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i-G_j) dot(K_i,K_j), j<i:
    // solve = (I+L)^-1 diag(beta), mqk_ij = exp(G_i-G_j) dot(Q_i,K_j), j<=i.
    float solve[kChunkSize * kChunkSize];
    float mqk[kChunkSize * kChunkSize];
    float prefix[kChunkSize]; // exp(G_i)
    float suffix[kChunkSize]; // exp(G_last-G_i)
    std::uint32_t padding[32];
};

static_assert(kChunkSize == 16);
static_assert(sizeof(QkChunk) == 8192);
static_assert(sizeof(ControlChunk) == 2304);

__host__ __device__ inline int chunk_count(int tokens) { return div_up(tokens, kChunkSize); }

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kStateDim + (col ^ (row * 8));
}

__host__ __device__ constexpr int square_index(int row, int col) {
    return row * kChunkSize + (col ^ (((row >> 1) & 3) * 4));
}

struct WorkspaceLayout {
    TensorRegion qk;
    TensorRegion control;
    std::size_t total_bytes;
};

inline WorkspaceLayout workspace_layout(int qk_heads, int value_heads, int tokens) {
    LayoutBuilder builder;
    const int chunks = chunk_count(tokens);
    WorkspaceLayout layout;
    layout.qk =
        builder.add_tensor(DType::U8, {int(sizeof(QkChunk)), chunks, qk_heads}, 256, "gdn.qk");
    layout.control = builder.add_tensor(DType::U8, {int(sizeof(ControlChunk)), chunks, value_heads},
                                        256, "gdn.control");
    layout.total_bytes = builder.finish(256, "GDN chunk workspace");
    return layout;
}

// The tiled map is instantiated for Qwen3.8-Flash-Next's call only (normalized q/k).
void launch_prepare(const Arguments& args, QkChunk* qk, ControlChunk* control, bool normalize_qk,
                    cudaStream_t stream, GdnHeadMap map = GdnHeadMap::Blocked);
void launch_recurrence(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
                       DeviceExecutionView execution, GdnHeadMap map = GdnHeadMap::Blocked);
int value_tile(int value_heads, int multiprocessor_count);

// Native Volta FP16 WMMA chunked GDN (kBt = 64): active on sm_70 with the tensor cores
// (sm70_tensor_cores_enabled); NINFER_SM70_GDN_CHUNKED=0 or =1 sets it alone.
bool volta_chunked_enabled() noexcept;
std::size_t volta_chunked_workspace_bytes(std::int32_t qk_heads, std::int32_t value_heads,
                                          std::int32_t tokens);
void launch_volta_chunked(const Arguments& args, bool normalize_qk, GdnHeadMap map, void* workspace,
                          std::size_t workspace_bytes, cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_net::chunked
