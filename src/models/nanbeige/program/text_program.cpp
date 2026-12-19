// Written for NInfer-3090. Nanbeige's forward, in order (docs/maintainer, "Forward, in order"): one
// sequence through `num_layer_visits` layer visits. Each visit runs the layer's dense attention (RoPE GQA,
// no q/k/v norm, no gate) over the full sequence, then the dense SiLU (SwiGLU) MLP, with post-norm. The
// attention op is the causal GQA append path on a reused cache: each visit appends its own k/v at positions
// [0, T) and reads only those (base = 0, so the paged cache is never read for the visible keys), so the
// cache buffer can be shared across visits.
//
// Memory: the workspace arena is a bump allocator sized for one visit's temporaries plus the attention
// op's scratch at `max_context`; each visit opens a scope so everything it allocates (including the
// attention op's scratch) is reclaimed when the scope ends.

#include "models/nanbeige/program/text_program.h"

#include "core/weight_view.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/fp32_rows.h"
#include "ninfer/ops/projection_fp32.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/softmax_attention.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::nanbeige {
namespace {

// The page size the paged KV cache uses (src/core/paged_kv_cache.h).
constexpr std::int32_t kPagedKVPageSize = 64;

// One weight's projection: out[n, t] = sum_k W[n, k] * x[k, t] (FP32 output).
inline void project_fp32(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream) {
    const Tensor* weights[] = {&w};
    ops::projection_fp32(x, std::span<const Tensor* const>(weights, 1), out, stream);
}

// The multiprocessor count of the device the stream runs on (needed for the execution view).
std::int32_t multiprocessor_count_of(cudaStream_t stream) {
    int device = -1;
    std::int32_t count = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
    return count;
}

// The workspace arena capacity for one visit's temporaries plus the attention op's scratch, at the
// given context length. Computed here (rather than in the constructor body) so it can be used in the
// member initializer list, where `workspace_` (a DeviceArena) is initialized -- it has no default
// constructor.
std::size_t workspace_capacity_bytes(const TextConfig& c, std::int32_t max_context, DeviceExecutionView execution) {
    const std::size_t H = c.hidden_size;
    const std::size_t q = static_cast<std::size_t>(c.heads) * static_cast<std::size_t>(c.head_dim);
    const std::size_t kv = static_cast<std::size_t>(c.kv_heads) * static_cast<std::size_t>(c.head_dim);
    const std::size_t inter = c.intermediate_size;
    const std::size_t T = static_cast<std::size_t>(max_context);
    const std::size_t temp_bytes =
        H * T * 2 +           // nq
        q * T * 4 +           // q_fp32
        kv * T * 4 +          // k_fp32
        kv * T * 4 +          // v_fp32
        q * T * 2 +           // q (bf16)
        kv * T * 2 +          // k (bf16)
        kv * T * 2 +          // v (bf16)
        q * T * 2 +           // attn_out
        H * T * 4 +           // o_fp32
        H * T * 2 +           // o
        H * T * 2 +           // n2
        inter * T * 4 +       // gate_fp32
        inter * T * 4 +       // up_fp32
        inter * T * 2 +       // gate
        inter * T * 2 +       // up
        inter * T * 2 +       // mlp
        inter * T * 2 +       // down-projection slice inputs (head + tail) and weights
        inter * H * 2 +       // down-projection slice weights (head + tail)
        H * T * 4 +           // head_fp32
        H * T * 4 +           // tail_fp32
        H * T * 4 +           // down_fp32
        H * T * 2 +           // down
        H * T * 2;            // normed (final-norm visit)

    const ops::AttentionHeadGeometry geometry{c.head_dim, c.heads, c.kv_heads};
    const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(max_context)};
    const std::size_t op_bytes = ops::causal_gqa_attention_workspace_capacity_bytes(
        geometry, KvCacheStorage::BFloat16, envelope, 1, max_context, max_context, execution);
    // +1 MiB margin for the arena's 256-byte alignment padding.
    return temp_bytes + op_bytes + (1 << 20);
}

} // namespace

TextProgram::TextProgram(const Model& model, ProgramLimits limits, cudaStream_t stream)
    : model_(model),
      limits_(limits),
      stream_(stream),
      execution_(stream, multiprocessor_count_of(stream)),
      workspace_(workspace_capacity_bytes(model_.config(), limits_.max_context, execution_)) {
    const TextConfig& c = model_.config();
    const std::int32_t head_dim = c.head_dim;
    const std::int32_t kv_heads = c.kv_heads;
    const std::int32_t max_context = limits_.max_context;

    // The two hidden-state buffers (ping-ponged across the final norm), each sized for the full context.
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(c.hidden_size) * static_cast<std::size_t>(max_context) * 2;
    hidden_a_ = DeviceBuffer(hidden_bytes);
    hidden_b_ = DeviceBuffer(hidden_bytes);

    // Host token ids and positions, uploaded to the device for each forward.
    ids_buffer_ = DeviceBuffer(static_cast<std::size_t>(max_context) * sizeof(std::int32_t));
    positions_buffer_ = DeviceBuffer(static_cast<std::size_t>(max_context) * sizeof(std::int32_t));

    // The last forward's logits (FP32 [vocab_size, T]).
    logits_ = DeviceBuffer(static_cast<std::size_t>(c.vocab_size) * static_cast<std::size_t>(max_context) * 4);

    // The KV cache, sized for the full context (each visit appends positions [0, T) over the same buffer).
    const std::int32_t capacity = (max_context + kPagedKVPageSize - 1) / kPagedKVPageSize * kPagedKVPageSize;
    const std::int32_t pages = capacity / kPagedKVPageSize;
    const std::size_t plane_elems =
        static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(kPagedKVPageSize) *
        static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(pages);
    kv_cache_ = DeviceBuffer(plane_elems * sizeof(std::uint16_t));
    kv_cache_v_ = DeviceBuffer(plane_elems * sizeof(std::uint16_t));
    kv_block_table_ = DeviceBuffer(static_cast<std::size_t>(pages) * sizeof(std::int32_t));
    // Identity block table (physical page == logical page).
    std::vector<std::int32_t> block_table(pages);
    for (std::int32_t i = 0; i < pages; ++i) { block_table[i] = i; }
    kv_block_table_.copy_from_host(block_table.data(), static_cast<std::size_t>(pages) * sizeof(std::int32_t));

    cache_view_ = PagedKVLayerView{
        Tensor(kv_cache_.p, DType::BF16, {head_dim, kPagedKVPageSize, kv_heads, pages}),
        Tensor(kv_cache_v_.p, DType::BF16, {head_dim, kPagedKVPageSize, kv_heads, pages}),
        Tensor{},
        Tensor{},
        Tensor(kv_block_table_.p, DType::I32, {pages}),
        head_dim,
        kv_heads,
        KvCacheStorage::BFloat16};
    batch_view_ = single_row_paged_kv_batch_view(cache_view_);

    // The single KV table row (batch size 1, row 0).
    kv_table_rows_ = DeviceBuffer(sizeof(std::int32_t));
    std::vector<std::int32_t> row{0};
    kv_table_rows_.copy_from_host(row.data(), sizeof(std::int32_t));
    kv_table_rows_tensor_ = Tensor(kv_table_rows_.p, DType::I32, {1});

    // The workspace arena: sized for one visit's temporaries plus the attention op's scratch at max_context.
    const std::size_t H = c.hidden_size;
    const std::size_t q = static_cast<std::size_t>(c.heads) * static_cast<std::size_t>(head_dim);
    const std::size_t kv = static_cast<std::size_t>(kv_heads) * static_cast<std::size_t>(head_dim);
    const std::size_t inter = c.intermediate_size;
    const std::size_t T = static_cast<std::size_t>(max_context);
    const std::size_t temp_bytes =
        H * T * 2 +           // nq
        q * T * 4 +           // q_fp32
        kv * T * 4 +          // k_fp32
        kv * T * 4 +          // v_fp32
        q * T * 2 +           // q (bf16)
        kv * T * 2 +          // k (bf16)
        kv * T * 2 +          // v (bf16)
        q * T * 2 +           // attn_out
        H * T * 4 +           // o_fp32
        H * T * 2 +           // o
        H * T * 2 +           // n2
        inter * T * 4 +       // gate_fp32
        inter * T * 4 +       // up_fp32
        inter * T * 2 +       // gate
        inter * T * 2 +       // up
        inter * T * 2 +       // mlp
        inter * T * 2 +       // down-projection slice inputs (head + tail) and weights
        inter * H * 2 +       // down-projection slice weights (head + tail)
        H * T * 4 +           // head_fp32
        H * T * 4 +           // tail_fp32
        H * T * 4 +           // down_fp32
        H * T * 2 +           // down
        H * T * 2;            // normed (final-norm visit)

    const ops::AttentionHeadGeometry geometry{head_dim, c.heads, kv_heads};
    const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(max_context)};
    const std::size_t op_bytes = ops::causal_gqa_attention_workspace_capacity_bytes(
        geometry, KvCacheStorage::BFloat16, envelope, 1, max_context, max_context, execution_);
    // +1 MiB margin for the arena's 256-byte alignment padding.
    workspace_ = WorkspaceArena(temp_bytes + op_bytes + (1 << 20));
}

TextProgram::~TextProgram() = default;

Tensor TextProgram::forward(std::span<const std::int32_t> tokens) {
    const TextConfig& c = model_.config();
    const std::int32_t T = static_cast<std::int32_t>(tokens.size());
    if (T <= 0) { throw std::invalid_argument("nanbeige forward: empty token sequence"); }
    if (T > limits_.max_context) { throw std::out_of_range("nanbeige forward: exceeds max_context"); }

    const std::int32_t H = c.hidden_size;
    const std::int32_t head_dim = c.head_dim;
    const std::int32_t heads = c.heads;
    const std::int32_t kv_heads = c.kv_heads;
    const std::int32_t q = heads * head_dim;
    const std::int32_t kv = kv_heads * head_dim;
    const std::int32_t intermediate = c.intermediate_size;
    const std::int32_t vocab = c.vocab_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // positions = [0, 1, ..., T-1]; the visible-key interval for a full prefill is [1, T].
    const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(T)};
    const ops::AttentionHeadGeometry geometry{head_dim, heads, kv_heads};

    std::vector<std::int32_t> positions(T);
    for (std::int32_t i = 0; i < T; ++i) { positions[i] = i; }
    positions_buffer_.copy_from_host(positions.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t));
    Tensor positions_tensor(positions_buffer_.p, DType::I32, {T});

    // Hidden state lives in one of the two ping-pong buffers; `active` holds the live state, `other` is the
    // destination for the final norm.
    DeviceBuffer* active = &hidden_a_;
    DeviceBuffer* other  = &hidden_b_;
    Tensor hidden(active->p, DType::BF16, {H, T});

    // The embedding (row gather) writes directly into the active hidden buffer.
    ids_buffer_.copy_from_host(tokens.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t));
    const Tensor ids(ids_buffer_.p, DType::I32, {T});
    ops::embedding(ids, native_weight(model_.weight(model_.weights().token_embedding).view), hidden, stream_);

    for (std::uint32_t v = 0; v < c.num_layer_visits; ++v) {
        const LayerWeights& w = model_.weights().layers[c.physical(v)];
        {
            auto scope = workspace_.scope();
            // --- Attention ---
            Tensor nq = workspace_.alloc(DType::BF16, {H, T});
            ops::rmsnorm(hidden, weight_tensor(model_.weight(w.attention.input_norm).view, {H}), c.rms_norm_eps, false,
                          nq, stream_);

            Tensor q_fp32 = workspace_.alloc(DType::FP32, {q, T});
            project_fp32(nq, weight_tensor(model_.weight(w.attention.query).view, {H, q}), q_fp32, stream_);
            Tensor k_fp32 = workspace_.alloc(DType::FP32, {kv, T});
            project_fp32(nq, weight_tensor(model_.weight(w.attention.key).view, {H, kv}), k_fp32, stream_);
            Tensor v_fp32 = workspace_.alloc(DType::FP32, {kv, T});
            project_fp32(nq, weight_tensor(model_.weight(w.attention.value).view, {H, kv}), v_fp32, stream_);

            // The flat [rows, T] projection is the [head_dim, heads, T] view the attention op
            // reads; the cast requires identical shapes, so cast through flat views.
            Tensor qq = workspace_.alloc(DType::BF16, {head_dim, heads, T});
            Tensor qq_flat = qq.reshape({q, T});
            ops::cast_fp32_to_bf16(q_fp32, qq_flat, stream_);
            Tensor kk = workspace_.alloc(DType::BF16, {head_dim, kv_heads, T});
            Tensor kk_flat = kk.reshape({kv, T});
            ops::cast_fp32_to_bf16(k_fp32, kk_flat, stream_);
            Tensor vv = workspace_.alloc(DType::BF16, {head_dim, kv_heads, T});
            Tensor vv_flat = vv.reshape({kv, T});
            ops::cast_fp32_to_bf16(v_fp32, vv_flat, stream_);

            ops::rope(positions_tensor, head_dim, c.rope_theta, qq, kk, execution_);

            Tensor attn_out = workspace_.alloc(DType::BF16, {head_dim, heads, T});
            ops::causal_gqa_attention(qq, kk, vv, positions_tensor, Tensor{}, kv_table_rows_tensor_, geometry,
                                      scale, batch_view_, envelope, workspace_, attn_out, execution_);

            // attn_out is [head_dim, heads, T]; view it as [q, T] for the output projection.
            Tensor attn_q(attn_out.data, DType::BF16, {q, T});
            Tensor o_fp32 = workspace_.alloc(DType::FP32, {H, T});
            project_fp32(attn_q, weight_tensor(model_.weight(w.attention.output).view, {q, H}), o_fp32, stream_);
            Tensor o = workspace_.alloc(DType::BF16, {H, T});
            ops::cast_fp32_to_bf16(o_fp32, o, stream_);
            ops::residual_add(o, hidden, stream_);

            // --- MLP ---
            Tensor n2 = workspace_.alloc(DType::BF16, {H, T});
            ops::rmsnorm(hidden, weight_tensor(model_.weight(w.attention.post_attention_norm).view, {H}),
                          c.rms_norm_eps, false, n2, stream_);
            Tensor gate_fp32 = workspace_.alloc(DType::FP32, {intermediate, T});
            project_fp32(n2, weight_tensor(model_.weight(w.mlp.gate).view, {H, intermediate}), gate_fp32, stream_);
            Tensor up_fp32 = workspace_.alloc(DType::FP32, {intermediate, T});
            project_fp32(n2, weight_tensor(model_.weight(w.mlp.up).view, {H, intermediate}), up_fp32, stream_);
            Tensor gate = workspace_.alloc(DType::BF16, {intermediate, T});
            ops::cast_fp32_to_bf16(gate_fp32, gate, stream_);
            Tensor up = workspace_.alloc(DType::BF16, {intermediate, T});
            ops::cast_fp32_to_bf16(up_fp32, up, stream_);
            Tensor mlp = workspace_.alloc(DType::BF16, {intermediate, T});
            ops::silu_mul(gate, up, mlp, stream_);
            // projection_fp32 caps K at 8192 and intermediate_size is 10752, so contract in two
            // K-slices with FP32 accumulation. Sliced views are not contiguous by the op's check,
            // so both slices are materialized into contiguous workspace buffers.
            const Tensor down_w = weight_tensor(model_.weight(w.mlp.down).view, {intermediate, H});
            const std::int32_t half_k = intermediate / 2;
            const std::int32_t tail_k = intermediate - half_k;
            Tensor head_in = workspace_.alloc(DType::BF16, {half_k, T});
            CUDA_CHECK(cudaMemcpy2DAsync(head_in.data, static_cast<std::size_t>(half_k) * 2, mlp.data,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(half_k) * 2, static_cast<std::size_t>(T),
                                         cudaMemcpyDeviceToDevice, stream_));
            Tensor head_w = workspace_.alloc(DType::BF16, {half_k, H});
            CUDA_CHECK(cudaMemcpy2DAsync(head_w.data, static_cast<std::size_t>(half_k) * 2, down_w.data,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(half_k) * 2, static_cast<std::size_t>(H),
                                         cudaMemcpyDeviceToDevice, stream_));
            Tensor head_fp32 = workspace_.alloc(DType::FP32, {H, T});
            project_fp32(head_in, head_w, head_fp32, stream_);
            Tensor tail_in = workspace_.alloc(DType::BF16, {tail_k, T});
            CUDA_CHECK(cudaMemcpy2DAsync(tail_in.data, static_cast<std::size_t>(tail_k) * 2,
                                         static_cast<const std::uint8_t*>(mlp.data) +
                                             static_cast<std::size_t>(half_k) * 2,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(tail_k) * 2, static_cast<std::size_t>(T),
                                         cudaMemcpyDeviceToDevice, stream_));
            Tensor tail_w = workspace_.alloc(DType::BF16, {tail_k, H});
            CUDA_CHECK(cudaMemcpy2DAsync(tail_w.data, static_cast<std::size_t>(tail_k) * 2,
                                         static_cast<const std::uint8_t*>(down_w.data) +
                                             static_cast<std::size_t>(half_k) * 2,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(tail_k) * 2, static_cast<std::size_t>(H),
                                         cudaMemcpyDeviceToDevice, stream_));
            Tensor tail_fp32 = workspace_.alloc(DType::FP32, {H, T});
            project_fp32(tail_in, tail_w, tail_fp32, stream_);
            Tensor down_fp32 = workspace_.alloc(DType::FP32, {H, T});
            ops::add_fp32(head_fp32, tail_fp32, down_fp32, stream_);
            Tensor down = workspace_.alloc(DType::BF16, {H, T});
            ops::cast_fp32_to_bf16(down_fp32, down, stream_);
            ops::residual_add(down, hidden, stream_);

            // The final norm at the end of each pass (if not skipped).
            if (c.final_norm_at(v)) {
                Tensor normed(other->p, DType::BF16, {H, T});
                ops::rmsnorm(hidden, weight_tensor(model_.weight(model_.weights().final_norm).view, {H}),
                              c.rms_norm_eps, false, normed, stream_);
                std::swap(active, other);
                hidden = Tensor(active->p, DType::BF16, {H, T});
            }
        }
    }

    // The logits: FP32 [vocab, T].
    {
        auto scope = workspace_.scope();
        Tensor logits_fp32 = workspace_.alloc(DType::FP32, {vocab, T});
        project_fp32(hidden, weight_tensor(model_.weight(model_.weights().output_head).view, {H, vocab}),
                      logits_fp32, stream_);
        CUDA_CHECK(cudaMemcpyAsync(logits_.p, logits_fp32.data, static_cast<std::size_t>(vocab) * T * 4,
                                  cudaMemcpyDeviceToDevice, stream_));
    }
    return Tensor(logits_.p, DType::FP32, {vocab, T});
}

} // namespace ninfer::models::nanbeige
