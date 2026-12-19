// Written for NInfer-3090. The incremental, position-aware forward for Nanbeige. It runs the same op
// chain as TextProgram (embedding, then num_layer_visits visits of attention + dense SiLU MLP, final norm
// at the end of each pass, then the head), but:
//
//   * it is position-aware: a call runs a chunk at absolute positions start .. start + T - 1 and returns
//     the last position's logits only;
//   * each visit owns its own paged KV cache (num_layer_visits of them), so a sequence's keys/values are
//     carried across calls and a one-token decode step (T = 1) runs the exact same op chain as a prefill
//     chunk; and
//   * the state (position + every visit's KV cache) can be captured and restored, mirroring the dsv4
//     forward's checkpoint.
//
// The one-shot TextProgram is the numerical oracle: an incremental run over a sequence must match the
// one-shot run over the same sequence (same op chain, so the math is identical; the only difference is
// that the incremental path reads the earlier keys back from the paged cache).
//
// Memory: the workspace arena is a bump allocator sized for one visit's temporaries (at max_chunk tokens)
// plus the attention op's scratch (sized for the full context, which can be visible at any chunk); each
// visit opens a scope so everything it allocates (including the attention op's scratch) is reclaimed when
// the scope ends. The head projection only materialises the last position's logits ([vocab, 1]) so the
// workspace never grows a [vocab, T] buffer.

#include "models/nanbeige/execution/forward.h"

#include "core/paged_kv_storage.h"
#include "core/weight_view.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/fp32_rows.h"
#include "ninfer/ops/projection_fp32.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/silu_mul.h"
#include "models/nanbeige/execution/q8_weights.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/bf16/bf16_tensor_core_sm70.h"
#include "ops/linear/common/sm70_tensor_core.h"
#include "ninfer/ops/softmax_attention.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <utility>
#include <unordered_set>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::nanbeige {
namespace {

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("nanbeige forward: ") + what + ": " + cudaGetErrorString(error));
    }
}

// The page size the paged KV cache uses (src/core/paged_kv_cache.h).
constexpr std::int32_t kPagedKVPageSize = 64;

// One weight's projection: out[n, t] = sum_k W[n, k] * x[k, t] (FP32 output).
inline void project_fp32(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream) {
    const Tensor* weights[] = {&w};
    ops::projection_fp32(x, std::span<const Tensor* const>(weights, 1), out, stream);
}

// Whether the sm_70 tensor-core linear route is opted in for the forward's projections. Default on;
// NINFER_NANBEIGE_TC_LINEAR=0 disables it (for A/B against the FP32 path). Read once.
bool tc_linear_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_NANBEIGE_TC_LINEAR");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Per-projection-shape statistics for the tensor-core linear route: how many times each shape took the
// tensor-core route and how many fell back to the FP32 path. Shared across every Forward instance and
// every run call in the process (so the A/B experiment reports process-wide totals).
struct ProjectionStats {
    std::uint64_t tensor_core = 0;
    std::uint64_t fallback = 0;
};
std::unordered_map<std::string, ProjectionStats> g_projection_stats;
bool q8_linear_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_NANBEIGE_Q8");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Whether the fused projection_bf16_split route is opted in for small-T projection groups
// (NB-013 slice 2). Default on; NINFER_NANBEIGE_SPLIT_LINEAR=0 disables it. Read once.
bool split_linear_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_NANBEIGE_SPLIT_LINEAR");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Whether this call's projection groups take the fused split route: below the tensor-core token
// threshold (TC admits T>=64 only) and inside projection_bf16_split's supported domain
// (T <= 16 columns on SM70, K <= 3072). The split form is bit-identical to projection_fp32 +
// cast_fp32_to_bf16, so this is a pure launch/traffic saving.
bool split_route(int tokens, int k) noexcept {
    // Q8 (when enabled) takes these shapes itself in tc_or_fp32_linear with half the traffic.
    return split_linear_enabled() && !q8_linear_enabled() && tokens < 64 &&
           ops::projection_bf16_split_supported(tokens, k);
}

// Whether the cuBLAS BF16 GEMM route is opted in for wide-K projections. Default on;
// NINFER_NANBEIGE_CUBLAS_LINEAR=0 disables it (for A/B against the FP32 path). Read once.
bool cublas_linear_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("NINFER_NANBEIGE_CUBLAS_LINEAR");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// out[n, t] = sum_k W[n, k] * x[k, t] via cuBLAS BF16 GEMM (FP32 accumulate, BF16 out).
// All tensors are BF16, dim0-fastest (= column-major): W is [K, N] (k fastest), so the product
// is W^T * X in cuBLAS terms. Graph-capturable like the other routes.
void cublas_bf16_linear(cublasHandle_t handle, const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream) {
    const int n = out.ne[0];
    const int t = out.ne[1];
    const int k = x.ne[0];
    const float alpha = 1.f, beta = 0.f;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, t, k, &alpha,
                     w.data, CUDA_R_16BF, k,
                     x.data, CUDA_R_16BF, k,
                     &beta, out.data, CUDA_R_16BF, n,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("nanbeige forward: cuBLAS BF16 projection failed");
    }
}

// The K above which projection_fp32's wide mapping (no K-sized state) is measured much slower
// than cuBLAS BF16 at decode shapes (NB-013 micro-benchmark: o-proj K=6144 and down K=5376
// slices ran 3.3-3.8x slower via the wide mapping at T=1).
constexpr int kCublasWideKThreshold = 5120;

// Load-time Q8_0 copies of the layer projection weights (NB-015), keyed by BF16 data pointer.
struct Q8WeightStore {
    std::unordered_map<const void*, Weight> weights;
    std::vector<DeviceBuffer> owned;

    [[nodiscard]] const Weight* find(const void* bf16_ptr) const {
        const auto it = weights.find(bf16_ptr);
        return it == weights.end() ? nullptr : &it->second;
    }
    void add(const Tensor& bf16_weight, int n, int k, cudaStream_t stream) {
        owned.emplace_back(static_cast<std::size_t>(n) * (k / 32) * 34);
        DeviceBuffer& codes = owned.back();
        quantize_bf16_to_q8_0(bf16_weight.data, n, k, codes.p, stream);
        Weight w{};
        w.qtype            = QType::GGML_Q8_0;
        w.layout           = QuantLayout::GgmlBlocks;
        w.qdata            = codes.p;
        w.n                = n;
        w.k                = k;
        w.group            = 32;
        w.ndim             = 2;
        w.shape[0]         = n;
        w.shape[1]         = k;
        w.padded_shape[0]  = n;
        w.padded_shape[1]  = k;
        weights[bf16_weight.data] = w;
    }
    [[nodiscard]] std::size_t bytes() const noexcept {
        std::size_t total = 0;
        for (const auto& b : owned) { total += b.bytes; }
        return total;
    }
};

// Fills `out` (BF16 [N, T]) with `weight @ x` (x BF16 [K, T]). Tries the sm_70 tensor-core route first;
// when it does not admit (or is disabled), wide-K projections (K > kCublasWideKThreshold) take the
// cuBLAS BF16 GEMM, and the rest fall back to the FP32 project + cast path. Logs the route chosen
// once per shape and records per-shape counts.
void tc_or_fp32_linear(const char* name, const Tensor& x, const Weight& weight, const Tensor& weight_tensor,
                       Tensor& out, DeviceArena* workspace, cudaStream_t stream, cublasHandle_t cublas,
                       const Q8WeightStore* q8_store) {
    const int n = weight.n;
    const int k = weight.k;
    const int tokens = x.ne[1];
    if (weight.layout == QuantLayout::GgmlBlocks) {
        // Encoded artifact (NB-018): the GGML blocks are the weights; dispatch covers every T.
        ops::linear(x, weight, out, ops::LinearPolicy::AllowA8, *workspace, stream);
        g_projection_stats[name].fallback++;
        return;
    }
    if (q8_store != nullptr && q8_linear_enabled()) {
        if (const Weight* qw = q8_store->find(weight_tensor.data); qw != nullptr) {
            ops::linear(x, *qw, out, ops::LinearPolicy::AllowA8, *workspace, stream);
            g_projection_stats[name].fallback++;
            return;
        }
    }
    if (tc_linear_enabled() && ops::detail::bf16_tensor_core_linear(x, weight, out, workspace, stream)) {
        g_projection_stats[name].tensor_core++;
        return;
    }
    if (cublas != nullptr && cublas_linear_enabled() && k > kCublasWideKThreshold) {
        cublas_bf16_linear(cublas, x, weight_tensor, out, stream);
        g_projection_stats[name].fallback++;
        return;
    }
    Tensor fp32 = workspace->alloc(DType::FP32, {n, tokens});
    project_fp32(x, weight_tensor, fp32, stream);
    ops::cast_fp32_to_bf16(fp32, out, stream);
    g_projection_stats[name].fallback++;
}

// A `Weight` over a materialized BF16 buffer already in [output, input] layout (for the down-proj K
// slices, whose data was copied row-wise from the down weight). `rows` is the output size, `k` the
// input size.
Weight materialized_weight(void* data, int rows, int k) {
    Weight w{};
    w.qtype = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.ndim = 2;
    w.n = rows;
    w.k = k;
    w.qdata = data;
    w.payload = data;
    w.payload_bytes = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(k) * 2;
    w.shape[0] = rows;
    w.shape[1] = k;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = k;
    return w;
}

// The projection Weight for one artifact tensor (NB-018): the encoded GGML-block descriptor when
// the artifact stores the tensor encoded (imatrix GGUF import), else the BF16 materialized one.
Weight projection_weight(const WeightView& view, int n, int k) {
    Weight native = native_weight(view);
    if (native.layout == QuantLayout::GgmlBlocks) {
        return native;
    }
    return materialized_weight(weight_tensor(view, {k, n}).data, n, k);
}

// The BF16 Tensor view for a projection weight, or an empty Tensor when the artifact stores it
// encoded (weight_tensor throws on encoded tensors; the BF16 routes never read this argument then).
Tensor projection_tensor(const WeightView& view, int n, int k) {
    return native_weight(view).layout == QuantLayout::GgmlBlocks ? Tensor{} : weight_tensor(view, {k, n});
}

[[nodiscard]] bool encoded_projection(const WeightView& view) {
    return native_weight(view).layout == QuantLayout::GgmlBlocks;
}




// The multiprocessor count of the device the stream runs on (needed for the execution view).
std::int32_t multiprocessor_count_of(cudaStream_t stream) {
    int device = -1;
    std::int32_t count = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
    return count;
}

// The workspace arena capacity for one visit's temporaries plus the attention op's scratch. The per-visit
// temporaries scale with the chunk width, which is at most max_chunk; the attention op's scratch is sized
// for the full context because by the time a chunk runs, up to max_context keys may be visible (a call's
// token count is at most max_chunk, so the op's token range is [1, max_chunk]). Computed here (rather than
// in the constructor body) so it can be used in the member initializer list, where `workspace_` (a
// DeviceArena) is initialized -- it has no default constructor.
std::size_t workspace_capacity_bytes(const TextConfig& c, std::int32_t max_context, std::int32_t max_chunk,
                                     DeviceExecutionView execution) {
    const std::size_t H = c.hidden_size;
    const std::size_t q = static_cast<std::size_t>(c.heads) * static_cast<std::size_t>(c.head_dim);
    const std::size_t kv = static_cast<std::size_t>(c.kv_heads) * static_cast<std::size_t>(c.head_dim);
    const std::size_t inter = c.intermediate_size;
    const std::size_t T = static_cast<std::size_t>(max_chunk);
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
        geometry, KvCacheStorage::BFloat16, envelope, 1, 1, max_chunk, execution);
    // NB-010: tensor-core staging (per-call, nested scope) peaks on top of the visit
    // temporaries; reserve the largest single projection's TC workspace.
    std::size_t tc_bytes = 0;
    for (const auto& [rows, kk] : std::vector<std::pair<int, int>>{
             {static_cast<int>(q), static_cast<int>(H)}, {static_cast<int>(kv), static_cast<int>(H)},
             {static_cast<int>(H), static_cast<int>(q)},
             {static_cast<int>(inter), static_cast<int>(H)}}) {
        tc_bytes = std::max(tc_bytes, ops::detail::sm70_tensor_core_workspace_bytes(rows, kk, max_chunk));
    }
    // NB-015: the GGML Q8 linear's transient workspace (activation staging), largest shape.
    std::size_t q8_bytes = 0;
    if (q8_linear_enabled()) {
        for (const auto& [rows, kk] : std::vector<std::pair<int, int>>{
                 {static_cast<int>(q), static_cast<int>(H)}, {static_cast<int>(kv), static_cast<int>(H)},
                 {static_cast<int>(H), static_cast<int>(q)},
                 {static_cast<int>(inter), static_cast<int>(H)},
                 {static_cast<int>(H), static_cast<int>(inter)}}) {
            q8_bytes = std::max(q8_bytes, ops::linear_workspace_capacity_bytes(
                                              QType::GGML_Q8_0, rows, kk, ops::LinearPolicy::AllowA8, 1,
                                              max_chunk));
        }
    }
    // +1 MiB margin for the arena's 256-byte alignment padding.
    return temp_bytes + op_bytes + tc_bytes + q8_bytes + (1 << 20);
}

} // namespace

struct Forward::Impl {
    const Model& model;
    ForwardLimits limits;
    cudaStream_t stream;
    DeviceExecutionView execution;
    std::vector<std::int32_t> slot_positions; // per KV slot (NB-026); slot 0 is the classic path

    struct VisitCache {
        DeviceBuffer k, v, k_scale, v_scale, block_table;
        PagedKVLayerView view;
        PagedKVBatchLayerView batch_view;
    };
    std::vector<std::vector<VisitCache>> slot_visits; // [slot][visit] paged caches
    // DFlash2 taps (NB-017): one FP32 [hidden, max_chunk] buffer per tapped visit.
    KvCacheStorage kv_storage_cached = KvCacheStorage::BFloat16;
    std::vector<std::uint32_t> options_tap_visits;
    std::vector<std::vector<DeviceBuffer>> slot_tap_buffers; // [slot][tap]
    std::vector<std::vector<Tensor>> slot_tap_views;
    std::vector<std::int32_t> tap_widths; // per slot

    DeviceBuffer hidden_a, hidden_b;   // [H, max_context] BF16, ping-ponged across the final norm
    DeviceBuffer ids_buffer;           // [max_context] I32
    DeviceBuffer positions_buffer;     // [max_context] I32
    DeviceBuffer valid_columns_buffer; // [1] I32, value start + T (written per call)
    DeviceBuffer kv_table_rows_buffer; // [1] I32, value 0
    DeviceBuffer logits;               // [vocab, 1] FP32
    Tensor logits_view;                // persistent [vocab, 1] view of `logits`
    DeviceBuffer logits_multi;         // [vocab, kMaxMultiLogitsColumns] FP32, lazily allocated
    Tensor logits_multi_view;          // view of the last all-positions run
    std::vector<DeviceBuffer> slot_logits;       // NB-026: slots > 0 last-position logits
    std::vector<DeviceBuffer> slot_logits_multi; // NB-026: slots > 0 all-positions logits
    std::vector<Tensor> slot_logits_views;
    std::vector<Tensor> slot_multi_views;
    // Batched-run scratch (NB-026), lazily allocated: columns are slots * kMaxMultiLogitsColumns.
    DeviceBuffer ids_b, positions_b, valid_b;
    DeviceBuffer hidden_b_a, hidden_b_b;
    DeviceBuffer logits_b_multi, logits_b_last;
    Tensor logits_b_multi_view, logits_b_last_view;
    WorkspaceArena workspace;

    // CUDA-graph decode (NB-009): whole T=1 step captured once after a warmed eager step.
    bool graphs_enabled = false;
    bool graph_warmed   = false;
    cudaStream_t capture_stream      = nullptr;
    DeviceExecutionView capture_execution;
    cudaGraphExec_t decode_graph     = nullptr;
    // Verify graphs (NB-025): per-width all-logits graphs for T in [2, kMaxMultiLogitsColumns],
    // captured after one eager all-positions run. Capture failure disables them (eager verify).
    cudaGraphExec_t verify_graphs[Forward::kMaxMultiLogitsColumns + 1] = {};
    bool verify_warmed         = false;
    bool verify_graphs_failed  = false;

    // cuBLAS handle for the wide-K BF16 projection route (NB-013); null when disabled.
    cublasHandle_t cublas = nullptr;

    // Load-time Q8_0 copies of the projection weights (NB-015); empty when disabled.
    Q8WeightStore q8_;
    bool encoded_ = false;  // artifact stores projections as GGML blocks (NB-018)

    ~Impl() {
        if (decode_graph != nullptr) { cudaGraphExecDestroy(decode_graph); }
        for (auto& graph : verify_graphs) {
            if (graph != nullptr) { cudaGraphExecDestroy(graph); }
        }
        if (capture_stream != nullptr) { cudaStreamDestroy(capture_stream); }
        if (cublas != nullptr) { cublasDestroy(cublas); }
    }

    // Runs `body(stream)`: directly, or (when `use`) as the whole-step graph `exec`, captured from
    // `body(capture_stream)` the first time. A capture that fails throws (a decode must not silently
    // change how it runs), mirroring dsv4's segment().
    template <class Body>
    void segment(cudaGraphExec_t& exec, bool use, Body&& body) {
        if (!use || !graphs_enabled) {
            body(stream, execution);
            return;
        }
        if (exec == nullptr) {
            cudaGraph_t graph = nullptr;
            cudaError_t status = cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeRelaxed);
            if (status == cudaSuccess) {
                try {
                    body(capture_stream, capture_execution);
                } catch (...) {
                    cudaGraph_t partial = nullptr;
                    cudaStreamEndCapture(capture_stream, &partial);
                    if (partial != nullptr) { cudaGraphDestroy(partial); }
                    throw;
                }
                status = cudaStreamEndCapture(capture_stream, &graph);
            }
            if (status == cudaSuccess) { status = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0); }
            if (graph != nullptr) { cudaGraphDestroy(graph); }
            if (status != cudaSuccess) {
                cudaGetLastError();
                exec = nullptr;
                throw std::runtime_error(std::string("nanbeige forward: CUDA graph capture failed: ") +
                                         cudaGetErrorString(status) +
                                         " (NINFER_NANBEIGE_GRAPHS=0 decodes without graphs)");
            }
        }
        cuda_ok(cudaGraphLaunch(exec, stream), "launch decode graph");
    }

    Impl(const Model& m, const ForwardOptions& options, cudaStream_t s)
        : model(m),
          limits(options.limits),
          stream(s),
          execution{s, multiprocessor_count_of(s)},
          workspace(workspace_capacity_bytes(
              m.config(), static_cast<std::int32_t>(options.limits.max_context),
              static_cast<std::int32_t>(std::max<std::uint32_t>(
                  options.limits.max_chunk,
                  (options.limits.max_sequences > 1 ? options.limits.max_sequences : 1) *
                      static_cast<std::uint32_t>(Forward::kMaxMultiLogitsColumns))),
              DeviceExecutionView{s, multiprocessor_count_of(s)})) {}
};

Forward::Forward(const Model& model, ForwardOptions options, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(model, options, stream)) {
    Impl& impl = *impl_;
    if (cublas_linear_enabled() && cublasCreate(&impl.cublas) != CUBLAS_STATUS_SUCCESS) {
        impl.cublas = nullptr; // wide-K projections fall back to FP32
    }
    const TextConfig& c = impl.model.config();
    impl.encoded_ = encoded_projection(
        impl.model.weight(impl.model.weights().layers.front().attention.query).view);
    if (q8_linear_enabled() && !impl.encoded_) {
        const int H = static_cast<int>(c.hidden_size);
        const int qq = static_cast<int>(c.heads) * static_cast<int>(c.head_dim);
        const int kv = static_cast<int>(c.kv_heads) * static_cast<int>(c.head_dim);
        const int inter = static_cast<int>(c.intermediate_size);
        for (const auto& layer : impl.model.weights().layers) {
            const auto add = [&](WeightId id, int n, int k) {
                impl.q8_.add(weight_tensor(impl.model.weight(id).view, {k, n}), n, k, stream);
            };
            add(layer.attention.query, qq, H);
            add(layer.attention.key, kv, H);
            add(layer.attention.value, kv, H);
            add(layer.attention.output, H, qq);
            add(layer.mlp.gate, inter, H);
            add(layer.mlp.up, inter, H);
            add(layer.mlp.down, H, inter);
        }
    }

    const std::int32_t head_dim = c.head_dim;
    const std::int32_t kv_heads = c.kv_heads;
    const std::int32_t max_context = static_cast<std::int32_t>(options.limits.max_context);

    // The two hidden-state buffers (ping-ponged across the final norm), each sized for the full context.
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(c.hidden_size) * static_cast<std::size_t>(max_context) * 2;
    impl.hidden_a = DeviceBuffer(hidden_bytes);
    impl.hidden_b = DeviceBuffer(hidden_bytes);

    // Host token ids and positions, uploaded to the device for each forward.
    impl.ids_buffer = DeviceBuffer(static_cast<std::size_t>(max_context) * sizeof(std::int32_t));
    impl.positions_buffer = DeviceBuffer(static_cast<std::size_t>(max_context) * sizeof(std::int32_t));
    // Per-call scalar uploads (valid-columns count, KV table row): one int32 each.
    impl.valid_columns_buffer = DeviceBuffer(sizeof(std::int32_t));
    impl.kv_table_rows_buffer = DeviceBuffer(sizeof(std::int32_t));

    // The last call's logits (FP32 [vocab, 1]) -- only the last position is ever projected.
    impl.logits = DeviceBuffer(static_cast<std::size_t>(c.vocab_size) * 4);
    impl.logits_view = Tensor(impl.logits.p, DType::FP32, {c.vocab_size, 1});

    // Per-visit paged caches: one cache per layer visit, each sized for the full context. The identity
    // block table (physical page == logical page) means a key at absolute position p lives at page p / 64,
    // slot p % 64; the append kernel derives the page from the absolute position, so incremental appends
    // land in the right pages and cached keys are read back across calls.
    const std::int32_t capacity = (max_context + kPagedKVPageSize - 1) / kPagedKVPageSize * kPagedKVPageSize;
    const std::int32_t pages = capacity / kPagedKVPageSize;
    const KvCacheStorage kv_storage    = options.kv_storage;
    impl.kv_storage_cached             = kv_storage;
    const PagedKVStorageLayout layout  = paged_kv_storage_layout(kv_storage, head_dim);
    const auto plane_bytes = [&](const PagedKVVectorLayout& vec) {
        return static_cast<std::size_t>(vec.data_leading_extent) *
               static_cast<std::size_t>(kPagedKVPageSize) * static_cast<std::size_t>(kv_heads) *
               static_cast<std::size_t>(pages) * dtype_size(vec.data_dtype);
    };
    const auto scale_bytes = [&](const PagedKVVectorLayout& vec) {
        return static_cast<std::size_t>(vec.scale_leading_extent) *
               static_cast<std::size_t>(kPagedKVPageSize) * static_cast<std::size_t>(kv_heads) *
               static_cast<std::size_t>(pages) * dtype_size(vec.scale_dtype);
    };
    const std::uint32_t n_slots = std::max<std::uint32_t>(options.limits.max_sequences, 1);
    impl.slot_positions.assign(n_slots, 0);
    impl.tap_widths.assign(n_slots, 0);
    for (std::uint32_t slot = 0; slot < n_slots; ++slot) {
        impl.slot_logits.emplace_back();
        impl.slot_logits_multi.emplace_back();
    }
    impl.slot_logits_views.resize(n_slots);
    impl.slot_multi_views.resize(n_slots);
    impl.slot_visits.resize(n_slots);
    for (auto& slot_caches : impl.slot_visits) {
    slot_caches.resize(static_cast<std::size_t>(c.num_layer_visits));
    for (auto& vc : slot_caches) {
        vc.k = DeviceBuffer(plane_bytes(layout.key));
        vc.v = DeviceBuffer(plane_bytes(layout.value));
        if (layout.key.has_scale()) vc.k_scale = DeviceBuffer(scale_bytes(layout.key));
        if (layout.value.has_scale()) vc.v_scale = DeviceBuffer(scale_bytes(layout.value));
        vc.block_table = DeviceBuffer(static_cast<std::size_t>(pages) * sizeof(std::int32_t));
        std::vector<std::int32_t> block_table(pages);
        for (std::int32_t i = 0; i < pages; ++i) { block_table[i] = i; }
        vc.block_table.copy_from_host(block_table.data(), static_cast<std::size_t>(pages) * sizeof(std::int32_t));
        vc.view = PagedKVLayerView{
            Tensor(vc.k.p, layout.key.data_dtype,
                   {layout.key.data_leading_extent, kPagedKVPageSize, kv_heads, pages}),
            Tensor(vc.v.p, layout.value.data_dtype,
                   {layout.value.data_leading_extent, kPagedKVPageSize, kv_heads, pages}),
            layout.key.has_scale()
                ? Tensor(vc.k_scale.p, layout.key.scale_dtype,
                         {layout.key.scale_leading_extent, kPagedKVPageSize, kv_heads, pages})
                : Tensor{},
            layout.value.has_scale()
                ? Tensor(vc.v_scale.p, layout.value.scale_dtype,
                         {layout.value.scale_leading_extent, kPagedKVPageSize, kv_heads, pages})
                : Tensor{},
            Tensor(vc.block_table.p, DType::I32, {pages}),
            head_dim,
            kv_heads,
            kv_storage};
        vc.batch_view = single_row_paged_kv_batch_view(vc.view);
    }
    }

    impl.options_tap_visits = options.drafter_tap_visits;
    if (!options.drafter_tap_visits.empty()) {
        for (const std::uint32_t v : options.drafter_tap_visits) {
            if (v >= c.num_layer_visits) {
                throw std::invalid_argument("nanbeige forward: drafter tap visit out of range");
            }
        }
        for (std::uint32_t slot = 0; slot < n_slots; ++slot) {
            impl.slot_tap_buffers.emplace_back();
            impl.slot_tap_views.emplace_back();
        }
        for (auto& tap_buffers : impl.slot_tap_buffers) {
        tap_buffers.reserve(options.drafter_tap_visits.size());
        for (std::size_t i = 0; i < options.drafter_tap_visits.size(); ++i) {
            tap_buffers.emplace_back(static_cast<std::size_t>(c.hidden_size) *
                                          static_cast<std::size_t>(options.limits.max_chunk) *
                                          sizeof(float));
        }
        }
        for (std::uint32_t slot = 0; slot < n_slots; ++slot) {
            auto& tap_buffers = impl.slot_tap_buffers[slot];
            auto& tap_views = impl.slot_tap_views[slot];
            tap_views.reserve(options.drafter_tap_visits.size());
            for (auto& buf : tap_buffers) {
                tap_views.push_back(Tensor(buf.p, DType::FP32,
                                           {static_cast<std::int32_t>(c.hidden_size),
                                            static_cast<std::int32_t>(options.limits.max_chunk)}));
            }
        }
    }

    // The single KV table row (batch size 1, row 0).
    std::vector<std::int32_t> row{0};
    impl.kv_table_rows_buffer.copy_from_host(row.data(), sizeof(std::int32_t));

    // The workspace arena: sized for one visit's temporaries (at max_chunk tokens) plus the attention op's
    // scratch (sized for the full context, which can be visible at any chunk).
    impl.workspace = WorkspaceArena(workspace_capacity_bytes(c, max_context, options.limits.max_chunk,
                                                             impl.execution));

    // NB-009: graphs on unless NINFER_NANBEIGE_GRAPHS=0. Dedicated capture stream so capture
    // never disturbs the caller's stream.
    const char* graphs_env = std::getenv("NINFER_NANBEIGE_GRAPHS");
    impl.graphs_enabled    = !(graphs_env != nullptr && std::string(graphs_env) == "0");
    if (impl.graphs_enabled) {
        cuda_ok(cudaStreamCreateWithFlags(&impl.capture_stream, cudaStreamNonBlocking),
                "create decode graph capture stream");
        impl.capture_execution = impl.execution.on_stream(impl.capture_stream);
    }
}

Forward::~Forward() = default;

const Tensor& Forward::run_impl(std::span<const std::int32_t> tokens, std::int32_t start, bool all_logits,
                                std::uint32_t slot) {
    Impl& impl = *impl_;
    const TextConfig& c = impl.model.config();
    DeviceBuffer& slot_multi = slot == 0 ? impl.logits_multi : impl.slot_logits_multi[slot];
    DeviceBuffer& slot_last  = slot == 0 ? impl.logits : impl.slot_logits[slot];
    if (all_logits && slot_multi.bytes == 0) {
        slot_multi = DeviceBuffer(static_cast<std::size_t>(c.vocab_size) * kMaxMultiLogitsColumns * 4);
    }
    if (slot_last.bytes == 0) {
        slot_last = DeviceBuffer(static_cast<std::size_t>(c.vocab_size) * 4);
    }
    const std::int32_t T = static_cast<std::int32_t>(tokens.size());
    if (T < 1 || T > static_cast<std::int32_t>(impl.limits.max_chunk)) {
        throw std::invalid_argument("nanbeige forward: chunk length outside [1, max_chunk]");
    }
    if (start != 0 && start != impl.slot_positions[slot]) {
        throw std::invalid_argument("nanbeige forward: start is not the next position");
    }
    if (static_cast<std::int64_t>(start) + T > static_cast<std::int64_t>(impl.limits.max_context)) {
        throw std::invalid_argument("nanbeige forward: context exceeds max_context");
    }

    const std::int32_t H = c.hidden_size;
    const std::int32_t head_dim = c.head_dim;
    const std::int32_t heads = c.heads;
    const std::int32_t kv_heads = c.kv_heads;
    const std::int32_t q = heads * head_dim;
    const std::int32_t kv = kv_heads * head_dim;
    const std::int32_t intermediate = c.intermediate_size;
    const std::int32_t vocab = c.vocab_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // positions = [start, start + T); the visible-key interval is [1, start + T] (all keys so far).
    // Graphed decode steps must carry the full-context envelope: the launch capacity derived from
    // the envelope is frozen into the captured graph, and a short-context envelope under-reads
    // KV once the sequence grows past the capture-time page floor (NB-022).
    const ops::CausalAttentionExecutionEnvelope envelope{
        1, static_cast<std::uint32_t>(impl.graphs_enabled && (T == 1 || all_logits)
                                          ? impl.limits.max_context
                                          : start + T)};
    const ops::AttentionHeadGeometry geometry{head_dim, heads, kv_heads};

    std::vector<std::int32_t> positions(T);
    for (std::int32_t i = 0; i < T; ++i) { positions[i] = start + i; }
    impl.positions_buffer.copy_from_host(positions.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t));
    Tensor positions_tensor(impl.positions_buffer.p, DType::I32, {T});

    // The valid-columns count for this call (the cache holds start + T columns once we append).
    std::vector<std::int32_t> valid_columns{start + T};
    impl.valid_columns_buffer.copy_from_host(valid_columns.data(), sizeof(std::int32_t));
    Tensor valid_columns_tensor(impl.valid_columns_buffer.p, DType::I32, {1});

    // Hidden state lives in one of the two ping-pong buffers; `active` holds the live state, `other` is the
    // destination for the final norm.
    DeviceBuffer* active = &impl.hidden_a;
    DeviceBuffer* other = &impl.hidden_b;
    Tensor hidden(active->p, DType::BF16, {H, T});

    // NB-009: whole-step CUDA graph for T=1 decode. Buffer staging above (sync copies into
    // fixed buffers) stays outside the graph; the step body (embedding .. logits copy) is
    // captured once after a warmed eager step and replayed per token. Capture-or-throw:
    // a capture failure is fatal (no silent eager fallback), mirroring dsv4's segment().
    // Token ids are staged with the other per-call buffers, outside the captured body: a
    // host->device copy inside the capture would freeze the capture-time token into every
    // replay (and read a freed host pointer). The captured embedding reads this fixed buffer.
    impl.ids_buffer.copy_from_host(tokens.data(), static_cast<std::size_t>(T) * sizeof(std::int32_t));
    const Tensor ids(impl.ids_buffer.p, DType::I32, {T});

    auto step_body = [&](cudaStream_t stream, const DeviceExecutionView& execution) {
    // The embedding (row gather) writes directly into the active hidden buffer.
    ops::embedding(ids, native_weight(impl.model.weight(impl.model.weights().token_embedding).view), hidden,
                   stream);

    for (std::uint32_t v = 0; v < c.num_layer_visits; ++v) {
        const LayerWeights& w = impl.model.weights().layers[c.physical(v)];
        const Impl::VisitCache& cache = impl.slot_visits[slot][v];
        {
            auto scope = impl.workspace.scope();
            // --- Attention ---
            Tensor nq = impl.workspace.alloc(DType::BF16, {H, T});
            ops::rmsnorm(hidden, weight_tensor(impl.model.weight(w.attention.input_norm).view, {H}), c.rms_norm_eps,
                         false, nq, stream);

            // The flat [rows, T] projection is the [head_dim, heads, T] view the attention op
            // reads; the cast requires identical shapes, so cast through flat views.
            // NB-010: tensor-core route first (T>=64), FP32+cast fallback.
            // NB-013 slice 2: at small T the k and v projections fuse into one
            // projection_bf16_split launch (first = kk buffer, second = vv buffer, separate
            // contiguous allocs -- halves of one [2*kk, T] buffer would be strided views, which
            // ninfer tensors do not express). q keeps the per-projection route.
            Tensor qq = impl.workspace.alloc(DType::BF16, {head_dim, heads, T});
            Tensor qq_flat = qq.reshape({q, T});
            tc_or_fp32_linear("query", nq, projection_weight(impl.model.weight(w.attention.query).view, q, H), projection_tensor(impl.model.weight(w.attention.query).view, q, H), qq_flat, &impl.workspace, stream, impl.cublas, &impl.q8_);
            Tensor kk = impl.workspace.alloc(DType::BF16, {head_dim, kv_heads, T});
            Tensor kk_flat = kk.reshape({kv, T});
            Tensor vv = impl.workspace.alloc(DType::BF16, {head_dim, kv_heads, T});
            Tensor vv_flat = vv.reshape({kv, T});
            if (!impl.encoded_ && split_route(T, H)) {
                const Tensor kw = weight_tensor(impl.model.weight(w.attention.key).view, {H, kv});
                const Tensor vw = weight_tensor(impl.model.weight(w.attention.value).view, {H, kv});
                const Tensor* kv_weights[] = {&kw, &vw};
                ops::projection_bf16_split(nq, std::span<const Tensor* const>(kv_weights, 2), kk_flat, vv_flat, stream);
            } else {
                tc_or_fp32_linear("key", nq, projection_weight(impl.model.weight(w.attention.key).view, kv, H), projection_tensor(impl.model.weight(w.attention.key).view, kv, H), kk_flat, &impl.workspace, stream, impl.cublas, &impl.q8_);
                tc_or_fp32_linear("value", nq, projection_weight(impl.model.weight(w.attention.value).view, kv, H), projection_tensor(impl.model.weight(w.attention.value).view, kv, H), vv_flat, &impl.workspace, stream, impl.cublas, &impl.q8_);
            }

            ops::rope(positions_tensor, head_dim, c.rope_theta, qq, kk, execution);

            Tensor attn_out = impl.workspace.alloc(DType::BF16, {head_dim, heads, T});
            ops::causal_gqa_attention(qq, kk, vv, positions_tensor, valid_columns_tensor,
                                      Tensor(impl.kv_table_rows_buffer.p, DType::I32, {1}), geometry, scale,
                                      cache.batch_view, envelope, impl.workspace, attn_out, execution);

            // attn_out is [head_dim, heads, T]; view it as [q, T] for the output projection.
            Tensor attn_q(attn_out.data, DType::BF16, {q, T});
            Tensor o = impl.workspace.alloc(DType::BF16, {H, T});
            tc_or_fp32_linear("output", attn_q, projection_weight(impl.model.weight(w.attention.output).view, H, q), projection_tensor(impl.model.weight(w.attention.output).view, H, q), o, &impl.workspace, stream, impl.cublas, &impl.q8_);
            ops::residual_add(o, hidden, stream);

            // --- MLP ---
            Tensor n2 = impl.workspace.alloc(DType::BF16, {H, T});
            ops::rmsnorm(hidden, weight_tensor(impl.model.weight(w.attention.post_attention_norm).view, {H}),
                         c.rms_norm_eps, false, n2, stream);
            Tensor gate = impl.workspace.alloc(DType::BF16, {intermediate, T});
            Tensor up = impl.workspace.alloc(DType::BF16, {intermediate, T});
            if (!impl.encoded_ && split_route(T, H)) {
                // NB-013 slice 2: gate+up fuse into one projection_bf16_split launch.
                const Tensor gw = weight_tensor(impl.model.weight(w.mlp.gate).view, {H, intermediate});
                const Tensor uw = weight_tensor(impl.model.weight(w.mlp.up).view, {H, intermediate});
                const Tensor* gateup_weights[] = {&gw, &uw};
                ops::projection_bf16_split(n2, std::span<const Tensor* const>(gateup_weights, 2), gate, up, stream);
            } else {
                tc_or_fp32_linear("gate", n2, projection_weight(impl.model.weight(w.mlp.gate).view, intermediate, H), projection_tensor(impl.model.weight(w.mlp.gate).view, intermediate, H), gate, &impl.workspace, stream, impl.cublas, &impl.q8_);
                tc_or_fp32_linear("up", n2, projection_weight(impl.model.weight(w.mlp.up).view, intermediate, H), projection_tensor(impl.model.weight(w.mlp.up).view, intermediate, H), up, &impl.workspace, stream, impl.cublas, &impl.q8_);
            }
            Tensor mlp = impl.workspace.alloc(DType::BF16, {intermediate, T});
            ops::silu_mul(gate, up, mlp, stream);
            // Down-projection (K = intermediate = 10752): projection_fp32 caps K at 8192, so the
            // FP32 route contracts in two K-slices with materialized contiguous buffers. Below the
            // tensor-core token threshold the cuBLAS BF16 GEMM takes the whole K in one call
            // (NB-013: the sliced FP32 path copies 66 MB of weights per visit and its wide mapping
            // measured 3.4x slower than cuBLAS at T=1; the de-sliced call removes both costs).
            const Weight down_native = native_weight(impl.model.weight(w.mlp.down).view);
            const Tensor down_w = down_native.layout == QuantLayout::GgmlBlocks
                                      ? Tensor{}
                                      : weight_tensor(impl.model.weight(w.mlp.down).view, {intermediate, H});
            const Weight* down_q8 = impl.q8_.find(down_w.data);
            if (down_native.layout == QuantLayout::GgmlBlocks) {
                Tensor down = impl.workspace.alloc(DType::BF16, {H, T});
                ops::linear(mlp, down_native, down, ops::LinearPolicy::AllowA8, impl.workspace, stream);
                ops::residual_add(down, hidden, stream);
            } else if (down_q8 != nullptr && q8_linear_enabled()) {
                Tensor down = impl.workspace.alloc(DType::BF16, {H, T});
                ops::linear(mlp, *down_q8, down, ops::LinearPolicy::AllowA8, impl.workspace, stream);
                ops::residual_add(down, hidden, stream);
            } else if (impl.cublas != nullptr && cublas_linear_enabled() && T < 64) {
                Tensor down = impl.workspace.alloc(DType::BF16, {H, T});
                cublas_bf16_linear(impl.cublas, mlp, down_w, down, stream);
                ops::residual_add(down, hidden, stream);
            } else {
            const std::int32_t half_k = intermediate / 2;
            const std::int32_t tail_k = intermediate - half_k;
            Tensor head_in = impl.workspace.alloc(DType::BF16, {half_k, T});
            CUDA_CHECK(cudaMemcpy2DAsync(head_in.data, static_cast<std::size_t>(half_k) * 2, mlp.data,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(half_k) * 2, static_cast<std::size_t>(T),
                                         cudaMemcpyDeviceToDevice, stream));
            Tensor head_w = impl.workspace.alloc(DType::BF16, {half_k, H});
            CUDA_CHECK(cudaMemcpy2DAsync(head_w.data, static_cast<std::size_t>(half_k) * 2, down_w.data,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(half_k) * 2, static_cast<std::size_t>(H),
                                         cudaMemcpyDeviceToDevice, stream));
            Tensor head_fp32 = impl.workspace.alloc(DType::FP32, {H, T});
            project_fp32(head_in, head_w, head_fp32, stream);
            Tensor tail_in = impl.workspace.alloc(DType::BF16, {tail_k, T});
            CUDA_CHECK(cudaMemcpy2DAsync(tail_in.data, static_cast<std::size_t>(tail_k) * 2,
                                         static_cast<const std::uint8_t*>(mlp.data) +
                                             static_cast<std::size_t>(half_k) * 2,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(tail_k) * 2, static_cast<std::size_t>(T),
                                         cudaMemcpyDeviceToDevice, stream));
            Tensor tail_w = impl.workspace.alloc(DType::BF16, {tail_k, H});
            CUDA_CHECK(cudaMemcpy2DAsync(tail_w.data, static_cast<std::size_t>(tail_k) * 2,
                                         static_cast<const std::uint8_t*>(down_w.data) +
                                             static_cast<std::size_t>(half_k) * 2,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(tail_k) * 2, static_cast<std::size_t>(H),
                                         cudaMemcpyDeviceToDevice, stream));
            Tensor tail_fp32 = impl.workspace.alloc(DType::FP32, {H, T});
            project_fp32(tail_in, tail_w, tail_fp32, stream);
            Tensor down_fp32 = impl.workspace.alloc(DType::FP32, {H, T});
            ops::add_fp32(head_fp32, tail_fp32, down_fp32, stream);
            Tensor down = impl.workspace.alloc(DType::BF16, {H, T});
            ops::cast_fp32_to_bf16(down_fp32, down, stream);
            ops::residual_add(down, hidden, stream);
            }

            // The final norm at the end of each pass (if not skipped).
            if (c.final_norm_at(v)) {
                Tensor normed(other->p, DType::BF16, {H, T});
                ops::rmsnorm(hidden,
                             weight_tensor(impl.model.weight(impl.model.weights().final_norm).view, {H}),
                             c.rms_norm_eps, false, normed, stream);
                std::swap(active, other);
                hidden = Tensor(active->p, DType::BF16, {H, T});
            }
            // DFlash2 tap (NB-017): post-visit hidden state (after this visit's final-norm
            // point, if any) as FP32 columns [0, T) of the tap buffer.
            if (!impl.options_tap_visits.empty()) {
                for (std::size_t ti = 0; ti < impl.options_tap_visits.size(); ++ti) {
                    if (impl.options_tap_visits[ti] == v) {
                        Tensor dst(impl.slot_tap_buffers[slot][ti].p, DType::FP32, {H, T});
                        ops::cast_bf16_to_fp32(hidden, dst, stream);
                    }
                }
            }
        }
    }

    // The logits. Default: FP32 [vocab, 1] for the last position only -- the last hidden column is a
    // contiguous [H, 1] slice (K = H satisfies projection_fp32), so the workspace never grows a
    // [vocab, T] buffer. All-positions mode (speculative verification): project every column into
    // the persistent multi buffer instead.
    const Weight head_weight =
        native_weight(impl.model.weight(impl.model.weights().output_head).view);
    if (all_logits && head_weight.layout == QuantLayout::GgmlBlocks) {
        auto scope = impl.workspace.scope();
        Tensor logits_bf16 = impl.workspace.alloc(DType::BF16, {vocab, T});
        ops::linear(hidden, head_weight, logits_bf16, ops::LinearPolicy::AllowA8, impl.workspace, stream);
        Tensor logits_all(slot_multi.p, DType::FP32, {vocab, T});
        ops::cast_bf16_to_fp32(logits_bf16, logits_all, stream);
    } else if (all_logits) {
        Tensor logits_all(slot_multi.p, DType::FP32, {vocab, T});
        project_fp32(hidden, weight_tensor(impl.model.weight(impl.model.weights().output_head).view,
                                           {H, vocab}),
                     logits_all, stream);
    } else if (head_weight.layout == QuantLayout::GgmlBlocks) {
        auto scope = impl.workspace.scope();
        auto* base = static_cast<std::uint8_t*>(hidden.data);
        Tensor hidden_last(base + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H) * 2, DType::BF16,
                           {H, 1});
        Tensor logits_bf16 = impl.workspace.alloc(DType::BF16, {vocab, 1});
        ops::linear(hidden_last, head_weight, logits_bf16, ops::LinearPolicy::AllowA8, impl.workspace, stream);
        Tensor logits_fp32 = impl.workspace.alloc(DType::FP32, {vocab, 1});
        ops::cast_bf16_to_fp32(logits_bf16, logits_fp32, stream);
        CUDA_CHECK(cudaMemcpyAsync(slot_last.p, logits_fp32.data, static_cast<std::size_t>(vocab) * 4,
                                  cudaMemcpyDeviceToDevice, stream));
    } else {
        auto scope = impl.workspace.scope();
        auto* base = static_cast<std::uint8_t*>(hidden.data);
        Tensor hidden_last(base + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H) * 2, DType::BF16,
                           {H, 1});
        Tensor logits_fp32 = impl.workspace.alloc(DType::FP32, {vocab, 1});
        project_fp32(hidden_last, weight_tensor(impl.model.weight(impl.model.weights().output_head).view,
                                                {H, vocab}),
                     logits_fp32, stream);
        CUDA_CHECK(cudaMemcpyAsync(slot_last.p, logits_fp32.data, static_cast<std::size_t>(vocab) * 4,
                                  cudaMemcpyDeviceToDevice, stream));
    }

    };

    // Decode graphs run only for the one-column steps, after one eager one-column step has initialised
    // the ops (so the captured arena addresses are stable): `graph_warmed` mirrors dsv4's `warmed`.
    // NB-025: all-positions runs graph per width after one eager all-positions run (the envelope is
    // the full context, so a graph captured at any start stays valid); capture failure disables
    // verify graphs rather than failing the round (the eager path is right there).
    const bool use_graphs = impl.graphs_enabled && slot == 0 && T == 1 && impl.graph_warmed && !all_logits;
    const bool use_verify_graphs =
        impl.graphs_enabled && slot == 0 && all_logits && T >= 2 && impl.verify_warmed && !impl.verify_graphs_failed;
    auto run_body = [&](cudaStream_t stream, const DeviceExecutionView& execution) {
        step_body(stream, execution);
    };
    if (use_graphs) {
        impl.segment(impl.decode_graph, true, run_body);
    } else if (use_verify_graphs) {
        try {
            impl.segment(impl.verify_graphs[T], true, run_body);
        } catch (const std::exception&) {
            impl.verify_graphs_failed = true;
            if (impl.verify_graphs[T] != nullptr) {
                cudaGraphExecDestroy(impl.verify_graphs[T]);
                impl.verify_graphs[T] = nullptr;
            }
            std::fprintf(stderr, "nanbeige forward: verify graph capture failed; verifying eagerly\n");
            run_body(impl.stream, impl.execution);
        }
    } else {
        run_body(impl.stream, impl.execution);
    }
    if (slot == 0 && T == 1 && !all_logits) { impl.graph_warmed = true; }
    if (slot == 0 && all_logits && T >= 2) { impl.verify_warmed = true; }

    impl.tap_widths[slot] = T;
    impl.slot_positions[slot] = start + T;
    if (all_logits) {
        Tensor& view = slot == 0 ? impl.logits_multi_view : impl.slot_multi_views[slot];
        view = Tensor(slot_multi.p, DType::FP32, {vocab, T});
        return view;
    }
    if (slot == 0) {
        return impl.logits_view;
    }
    Tensor& view = impl.slot_logits_views[slot];
    view = Tensor(slot_last.p, DType::FP32, {vocab, 1});
    return view;
}

const Tensor& Forward::run(std::span<const std::int32_t> tokens, std::int32_t start) {
    return run_impl(tokens, start, false);
}

const Tensor& Forward::run_in_slot(std::uint32_t slot, std::span<const std::int32_t> tokens,
                                   std::int32_t start) {
    return run_impl(tokens, start, false, slot);
}


const Tensor& Forward::run_batched(std::span<const BatchedRun> runs, bool all_logits) {
    Impl& impl = *impl_;
    const TextConfig& c = impl.model.config();
    if (runs.empty()) {
        throw std::invalid_argument("nanbeige forward: batched run with no sequences");
    }
    const std::int32_t W = static_cast<std::int32_t>(runs[0].tokens.size());
    const std::uint32_t nseq = static_cast<std::uint32_t>(runs.size());
    const std::uint32_t n_slots = static_cast<std::uint32_t>(impl.slot_positions.size());
    if (W < 1 || W > kMaxMultiLogitsColumns) {
        throw std::invalid_argument("nanbeige forward: batched width outside [1, multi-logits cap]");
    }
    if (nseq > n_slots) {
        throw std::invalid_argument("nanbeige forward: batched run exceeds the slot count");
    }
    const std::int32_t total = W * static_cast<std::int32_t>(nseq);
    const std::size_t cap_cols = static_cast<std::size_t>(n_slots) * kMaxMultiLogitsColumns;
    if (impl.ids_b.bytes == 0) {
        impl.ids_b = DeviceBuffer(cap_cols * 4);
        impl.positions_b = DeviceBuffer(cap_cols * 4);
        impl.valid_b = DeviceBuffer(static_cast<std::size_t>(n_slots) * 4);
        impl.hidden_b_a = DeviceBuffer(static_cast<std::size_t>(c.hidden_size) * cap_cols * 2);
        impl.hidden_b_b = DeviceBuffer(static_cast<std::size_t>(c.hidden_size) * cap_cols * 2);
        impl.logits_b_multi = DeviceBuffer(static_cast<std::size_t>(c.vocab_size) * cap_cols * 4);
        impl.logits_b_last = DeviceBuffer(static_cast<std::size_t>(c.vocab_size) * n_slots * 4);
    }
    const std::int32_t H = static_cast<std::int32_t>(c.hidden_size);
    const std::int32_t head_dim = static_cast<std::int32_t>(c.head_dim);
    const std::int32_t heads = static_cast<std::int32_t>(c.heads);
    const std::int32_t kv_heads = static_cast<std::int32_t>(c.kv_heads);
    const std::int32_t q = heads * head_dim;
    const std::int32_t kv = kv_heads * head_dim;
    const std::int32_t intermediate = static_cast<std::int32_t>(c.intermediate_size);
    const std::int32_t vocab = static_cast<std::int32_t>(c.vocab_size);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const ops::AttentionHeadGeometry geometry{head_dim, heads, kv_heads};
    const cudaStream_t stream = impl.stream;
    const DeviceExecutionView& execution = impl.execution;

    // Stage ids/positions/valid-columns for every sequence (sync copies, as run_impl).
    std::vector<std::int32_t> ids_host(static_cast<std::size_t>(total));
    std::vector<std::int32_t> positions_host(static_cast<std::size_t>(total));
    std::vector<std::int32_t> valid_host(n_slots, 0);
    for (std::uint32_t si = 0; si < nseq; ++si) {
        const BatchedRun& run = runs[si];
        if (static_cast<std::int32_t>(run.tokens.size()) != W || run.slot >= n_slots) {
            throw std::invalid_argument("nanbeige forward: batched runs must share one width and valid slots");
        }
        if (run.start != 0 && run.start != impl.slot_positions[run.slot]) {
            throw std::invalid_argument("nanbeige forward: batched run start is not the slot frontier");
        }
        if (static_cast<std::int64_t>(run.start) + W > impl.limits.max_context) {
            throw std::invalid_argument("nanbeige forward: batched run exceeds the context");
        }
        for (std::int32_t i = 0; i < W; ++i) {
            ids_host[static_cast<std::size_t>(si) * W + i] = run.tokens[static_cast<std::size_t>(i)];
            positions_host[static_cast<std::size_t>(si) * W + i] = run.start + i;
        }
        valid_host[run.slot] = run.start + W;
    }
    impl.ids_b.copy_from_host(ids_host.data(), ids_host.size() * 4);
    impl.positions_b.copy_from_host(positions_host.data(), positions_host.size() * 4);
    impl.valid_b.copy_from_host(valid_host.data(), valid_host.size() * 4);
    const Tensor ids(impl.ids_b.p, DType::I32, {total});
    const Tensor positions_tensor(impl.positions_b.p, DType::I32, {total});

    DeviceBuffer* active = &impl.hidden_b_a;
    DeviceBuffer* other = &impl.hidden_b_b;
    Tensor hidden(active->p, DType::BF16, {H, total});
    ops::embedding(ids, native_weight(impl.model.weight(impl.model.weights().token_embedding).view), hidden, stream);

    for (std::uint32_t v = 0; v < c.num_layer_visits; ++v) {
        const LayerWeights& w = impl.model.weights().layers[c.physical(v)];
        auto scope = impl.workspace.scope();
        Tensor nq = impl.workspace.alloc(DType::BF16, {H, total});
        ops::rmsnorm(hidden, weight_tensor(impl.model.weight(w.attention.input_norm).view, {H}), c.rms_norm_eps, false, nq, stream);
        Tensor qq = impl.workspace.alloc(DType::BF16, {head_dim, heads, total});
        Tensor qq_flat = qq.reshape({q, total});
        tc_or_fp32_linear("query", nq, projection_weight(impl.model.weight(w.attention.query).view, q, H), projection_tensor(impl.model.weight(w.attention.query).view, q, H), qq_flat, &impl.workspace, stream, impl.cublas, &impl.q8_);
        Tensor kk = impl.workspace.alloc(DType::BF16, {head_dim, kv_heads, total});
        Tensor kk_flat = kk.reshape({kv, total});
        Tensor vv = impl.workspace.alloc(DType::BF16, {head_dim, kv_heads, total});
        Tensor vv_flat = vv.reshape({kv, total});
        if (!impl.encoded_ && split_route(total, H)) {
            const Tensor kw = weight_tensor(impl.model.weight(w.attention.key).view, {H, kv});
            const Tensor vw = weight_tensor(impl.model.weight(w.attention.value).view, {H, kv});
            const Tensor* kv_weights[] = {&kw, &vw};
            ops::projection_bf16_split(nq, std::span<const Tensor* const>(kv_weights, 2), kk_flat, vv_flat, stream);
        } else {
            tc_or_fp32_linear("key", nq, projection_weight(impl.model.weight(w.attention.key).view, kv, H), projection_tensor(impl.model.weight(w.attention.key).view, kv, H), kk_flat, &impl.workspace, stream, impl.cublas, &impl.q8_);
            tc_or_fp32_linear("value", nq, projection_weight(impl.model.weight(w.attention.value).view, kv, H), projection_tensor(impl.model.weight(w.attention.value).view, kv, H), vv_flat, &impl.workspace, stream, impl.cublas, &impl.q8_);
        }
        ops::rope(positions_tensor, head_dim, c.rope_theta, qq, kk, execution);
        Tensor attn_out = impl.workspace.alloc(DType::BF16, {head_dim, heads, total});
        // Attention (and its KV append) stays per sequence, in the sequence's slot.
        for (std::uint32_t si = 0; si < nseq; ++si) {
            const BatchedRun& run = runs[si];
            const std::size_t off = static_cast<std::size_t>(si) * W;
            auto col_slice = [&](const Tensor& t, std::int32_t rows) {
                return Tensor(static_cast<char*>(t.data) + off * static_cast<std::size_t>(rows) * 2, DType::BF16,
                              {t.ne[0], t.ne[1], W});
            };
            Tensor qq_s = col_slice(qq, q), kk_s = col_slice(kk, kv), vv_s = col_slice(vv, kv);
            Tensor out_s = col_slice(attn_out, q);
            Tensor pos_s(static_cast<char*>(positions_tensor.data) + off * 4, DType::I32, {W});
            Tensor valid_s(static_cast<char*>(impl.valid_b.p) + run.slot * 4, DType::I32, {1});
            const ops::CausalAttentionExecutionEnvelope envelope{1, static_cast<std::uint32_t>(run.start + W)};
            ops::causal_gqa_attention(qq_s, kk_s, vv_s, pos_s, valid_s,
                                      Tensor(impl.kv_table_rows_buffer.p, DType::I32, {1}), geometry, scale,
                                      impl.slot_visits[run.slot][v].batch_view, envelope, impl.workspace, out_s, execution);
        }
        Tensor attn_q(attn_out.data, DType::BF16, {q, total});
        Tensor o = impl.workspace.alloc(DType::BF16, {H, total});
        tc_or_fp32_linear("output", attn_q, projection_weight(impl.model.weight(w.attention.output).view, H, q), projection_tensor(impl.model.weight(w.attention.output).view, H, q), o, &impl.workspace, stream, impl.cublas, &impl.q8_);
        ops::residual_add(o, hidden, stream);
        Tensor n2 = impl.workspace.alloc(DType::BF16, {H, total});
        ops::rmsnorm(hidden, weight_tensor(impl.model.weight(w.attention.post_attention_norm).view, {H}), c.rms_norm_eps, false, n2, stream);
        Tensor gate = impl.workspace.alloc(DType::BF16, {intermediate, total});
        Tensor up = impl.workspace.alloc(DType::BF16, {intermediate, total});
        if (!impl.encoded_ && split_route(total, H)) {
            const Tensor gw = weight_tensor(impl.model.weight(w.mlp.gate).view, {H, intermediate});
            const Tensor uw = weight_tensor(impl.model.weight(w.mlp.up).view, {H, intermediate});
            const Tensor* gateup_weights[] = {&gw, &uw};
            ops::projection_bf16_split(n2, std::span<const Tensor* const>(gateup_weights, 2), gate, up, stream);
        } else {
            tc_or_fp32_linear("gate", n2, projection_weight(impl.model.weight(w.mlp.gate).view, intermediate, H), projection_tensor(impl.model.weight(w.mlp.gate).view, intermediate, H), gate, &impl.workspace, stream, impl.cublas, &impl.q8_);
            tc_or_fp32_linear("up", n2, projection_weight(impl.model.weight(w.mlp.up).view, intermediate, H), projection_tensor(impl.model.weight(w.mlp.up).view, intermediate, H), up, &impl.workspace, stream, impl.cublas, &impl.q8_);
        }
        Tensor mlp = impl.workspace.alloc(DType::BF16, {intermediate, total});
        ops::silu_mul(gate, up, mlp, stream);
        const Weight down_native = native_weight(impl.model.weight(w.mlp.down).view);
        const Tensor down_w = down_native.layout == QuantLayout::GgmlBlocks
                                  ? Tensor{}
                                  : weight_tensor(impl.model.weight(w.mlp.down).view, {intermediate, H});
        const Weight* down_q8 = impl.q8_.find(down_w.data);
        if (down_native.layout == QuantLayout::GgmlBlocks) {
            Tensor down = impl.workspace.alloc(DType::BF16, {H, total});
            ops::linear(mlp, down_native, down, ops::LinearPolicy::AllowA8, impl.workspace, stream);
            ops::residual_add(down, hidden, stream);
        } else if (down_q8 != nullptr && q8_linear_enabled()) {
            Tensor down = impl.workspace.alloc(DType::BF16, {H, total});
            ops::linear(mlp, *down_q8, down, ops::LinearPolicy::AllowA8, impl.workspace, stream);
            ops::residual_add(down, hidden, stream);
        } else if (impl.cublas != nullptr && cublas_linear_enabled() && total < 64) {
            Tensor down = impl.workspace.alloc(DType::BF16, {H, total});
            cublas_bf16_linear(impl.cublas, mlp, down_w, down, stream);
            ops::residual_add(down, hidden, stream);
        } else {
            const std::int32_t half_k = intermediate / 2;
            const std::int32_t tail_k = intermediate - half_k;
            Tensor head_in = impl.workspace.alloc(DType::BF16, {half_k, total});
            CUDA_CHECK(cudaMemcpy2DAsync(head_in.data, static_cast<std::size_t>(half_k) * 2, mlp.data,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(half_k) * 2, static_cast<std::size_t>(total),
                                         cudaMemcpyDeviceToDevice, stream));
            Tensor head_w = impl.workspace.alloc(DType::BF16, {half_k, H});
            CUDA_CHECK(cudaMemcpy2DAsync(head_w.data, static_cast<std::size_t>(half_k) * 2, down_w.data,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(half_k) * 2, static_cast<std::size_t>(H),
                                         cudaMemcpyDeviceToDevice, stream));
            Tensor head_fp32 = impl.workspace.alloc(DType::FP32, {H, total});
            project_fp32(head_in, head_w, head_fp32, stream);
            Tensor tail_in = impl.workspace.alloc(DType::BF16, {tail_k, total});
            CUDA_CHECK(cudaMemcpy2DAsync(tail_in.data, static_cast<std::size_t>(tail_k) * 2,
                                         static_cast<const std::uint8_t*>(mlp.data) + static_cast<std::size_t>(half_k) * 2,
                                         static_cast<std::size_t>(intermediate) * 2,
                                         static_cast<std::size_t>(tail_k) * 2, static_cast<std::size_t>(total),
                                         cudaMemcpyDeviceToDevice, stream));
            Tensor tail_w = impl.workspace.alloc(DType::BF16, {tail_k, H});
            CUDA_CHECK(cudaMemcpy2DAsync(tail_w.data, static_cast<std::size_t>(tail_k) * 2,
                                         static_cast<const std::uint8_t*>(down_w.data) + static_cast<std::size_t>(half_k) * 2,
                                         static_cast<std::size_t>(intermediate) * 2, static_cast<std::size_t>(tail_k) * 2,
                                         static_cast<std::size_t>(H), cudaMemcpyDeviceToDevice, stream));
            Tensor tail_fp32 = impl.workspace.alloc(DType::FP32, {H, total});
            project_fp32(tail_in, tail_w, tail_fp32, stream);
            Tensor down_fp32 = impl.workspace.alloc(DType::FP32, {H, total});
            ops::add_fp32(head_fp32, tail_fp32, down_fp32, stream);
            Tensor down = impl.workspace.alloc(DType::BF16, {H, total});
            ops::cast_fp32_to_bf16(down_fp32, down, stream);
            ops::residual_add(down, hidden, stream);
        }
        if (c.final_norm_at(v)) {
            Tensor normed(other->p, DType::BF16, {H, total});
            ops::rmsnorm(hidden, weight_tensor(impl.model.weight(impl.model.weights().final_norm).view, {H}), c.rms_norm_eps, false, normed, stream);
            std::swap(active, other);
            hidden = Tensor(active->p, DType::BF16, {H, total});
        }
        if (!impl.options_tap_visits.empty()) {
            for (std::size_t ti = 0; ti < impl.options_tap_visits.size(); ++ti) {
                if (impl.options_tap_visits[ti] == v) {
                    for (std::uint32_t si = 0; si < nseq; ++si) {
                        const std::size_t off = static_cast<std::size_t>(si) * W;
                        Tensor src(static_cast<char*>(hidden.data) + off * static_cast<std::size_t>(H) * 2, DType::BF16, {H, W});
                        Tensor dst(impl.slot_tap_buffers[runs[si].slot][ti].p, DType::FP32, {H, W});
                        ops::cast_bf16_to_fp32(src, dst, stream);
                    }
                }
            }
        }
    }

    const Weight head_weight = native_weight(impl.model.weight(impl.model.weights().output_head).view);
    const Tensor head_w = head_weight.layout == QuantLayout::GgmlBlocks
                              ? Tensor{}
                              : weight_tensor(impl.model.weight(impl.model.weights().output_head).view, {H, vocab});
    if (all_logits) {
        Tensor logits_all(impl.logits_b_multi.p, DType::FP32, {vocab, total});
        if (head_weight.layout == QuantLayout::GgmlBlocks) {
            auto scope = impl.workspace.scope();
            Tensor logits_bf16 = impl.workspace.alloc(DType::BF16, {vocab, total});
            ops::linear(hidden, head_weight, logits_bf16, ops::LinearPolicy::AllowA8, impl.workspace, stream);
            ops::cast_bf16_to_fp32(logits_bf16, logits_all, stream);
        } else {
            project_fp32(hidden, head_w, logits_all, stream);
        }
        impl.logits_b_multi_view = Tensor(impl.logits_b_multi.p, DType::FP32, {vocab, total});
    } else {
        for (std::uint32_t si = 0; si < nseq; ++si) {
            const std::size_t last_off = (static_cast<std::size_t>(si) + 1) * W - 1;
            Tensor hidden_last(static_cast<char*>(hidden.data) + last_off * static_cast<std::size_t>(H) * 2, DType::BF16, {H, 1});
            Tensor out_col(static_cast<char*>(impl.logits_b_last.p) + static_cast<std::size_t>(runs[si].slot) * vocab * 4, DType::FP32, {vocab, 1});
            if (head_weight.layout == QuantLayout::GgmlBlocks) {
                auto scope = impl.workspace.scope();
                Tensor logits_bf16 = impl.workspace.alloc(DType::BF16, {vocab, 1});
                ops::linear(hidden_last, head_weight, logits_bf16, ops::LinearPolicy::AllowA8, impl.workspace, stream);
                ops::cast_bf16_to_fp32(logits_bf16, out_col, stream);
            } else {
                project_fp32(hidden_last, head_w, out_col, stream);
            }
        }
        impl.logits_b_last_view = Tensor(impl.logits_b_last.p, DType::FP32, {vocab, static_cast<std::int32_t>(n_slots)});
    }

    for (std::uint32_t si = 0; si < nseq; ++si) {
        impl.slot_positions[runs[si].slot] = runs[si].start + W;
        impl.tap_widths[runs[si].slot] = W;
    }
    return all_logits ? impl.logits_b_multi_view : impl.logits_b_last_view;
}

const Tensor& Forward::run_all_logits(std::span<const std::int32_t> tokens, std::int32_t start) {
    if (static_cast<std::int32_t>(tokens.size()) > kMaxMultiLogitsColumns) {
        throw std::invalid_argument("nanbeige forward: all-positions run wider than the multi-logits buffer");
    }
    return run_impl(tokens, start, true);
}

void Forward::rewind_to(std::int32_t position) {
    Impl& impl = *impl_;
    if (position < 0 || position > impl.slot_positions[0]) {
        throw std::invalid_argument("nanbeige forward: rewind target outside the run sequence");
    }
    // Rows at or after `position` are dead: the next run appends before it attends and its
    // valid-columns bound (start + T) never reads them. Captured checkpoints at later positions
    // are the caller's responsibility to drop (Program does).
    impl.slot_positions[0] = position;
}

std::int32_t Forward::position() const noexcept { return impl_->slot_positions[0]; }

std::int32_t Forward::position_slot(std::uint32_t slot) const {
    return impl_->slot_positions.at(slot);
}

void Forward::rewind_slot(std::uint32_t slot, std::int32_t position) {
    Impl& impl = *impl_;
    if (position < 0 || position > impl.slot_positions.at(slot)) {
        throw std::invalid_argument("nanbeige forward: rewind target outside the run sequence");
    }
    impl.slot_positions[slot] = position;
}

KvCacheStorage Forward::kv_storage() const noexcept { return impl_->kv_storage_cached; }

const std::vector<Tensor>& Forward::drafter_taps() const noexcept { return impl_->slot_tap_views[0]; }

const std::vector<Tensor>& Forward::drafter_taps_slot(std::uint32_t slot) const noexcept {
    return impl_->slot_tap_views.at(slot);
}

std::int32_t Forward::drafter_tap_width() const noexcept { return impl_->tap_widths[0]; }

std::int32_t Forward::drafter_tap_width_slot(std::uint32_t slot) const noexcept {
    return impl_->tap_widths.at(slot);
}

struct ForwardCheckpoint::Impl {
    DeviceBuffer state; // concatenation of every visit's k + v + scale planes
    std::int32_t position = 0;
    const Forward* owner = nullptr;
};

void Forward::capture(ForwardCheckpoint& into) {
    Impl& impl = *impl_;
    if (into.impl_ == nullptr) {
        into.impl_ = std::make_unique<ForwardCheckpoint::Impl>();
    }
    // Total device bytes: every visit's k/v/scale planes (the block tables are the identity
    // table, fixed, and need not be copied).
    std::size_t total = 0;
    for (const auto& vc : impl.slot_visits[0]) {
        total += vc.k.bytes + vc.v.bytes + vc.k_scale.bytes + vc.v_scale.bytes;
    }
    if (into.impl_->state.bytes != total) {
        into.impl_->state = DeviceBuffer(total);
    }
    // Copy each visit's k and v planes into the buffer, in order.
    std::size_t offset = 0;
    for (const auto& vc : impl.slot_visits[0]) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(into.impl_->state.p) + offset, vc.k.p,
                                  vc.k.bytes, cudaMemcpyDeviceToDevice, impl.stream));
        offset += vc.k.bytes;
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(into.impl_->state.p) + offset, vc.v.p,
                                  vc.v.bytes, cudaMemcpyDeviceToDevice, impl.stream));
        offset += vc.v.bytes;
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(into.impl_->state.p) + offset,
                                  vc.k_scale.p, vc.k_scale.bytes, cudaMemcpyDeviceToDevice,
                                  impl.stream));
        offset += vc.k_scale.bytes;
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(into.impl_->state.p) + offset,
                                  vc.v_scale.p, vc.v_scale.bytes, cudaMemcpyDeviceToDevice,
                                  impl.stream));
        offset += vc.v_scale.bytes;
    }
    into.impl_->position = impl.slot_positions[0];
    into.impl_->owner = this;
}

void Forward::restore(const ForwardCheckpoint& from) {
    Impl& impl = *impl_;
    // The checkpoint's byte count must match this forward's total cache bytes (the block tables are the
    // identity table, fixed, and are not part of the copied state).
    std::size_t total = 0;
    for (const auto& vc : impl.slot_visits[0]) {
        total += vc.k.bytes + vc.v.bytes + vc.k_scale.bytes + vc.v_scale.bytes;
    }
    if (from.impl_ == nullptr || from.impl_->state.bytes != total || from.impl_->position < 1 ||
        from.impl_->owner != this) {
        throw std::invalid_argument("nanbeige forward: invalid checkpoint");
    }
    std::size_t offset = 0;
    for (auto& vc : impl.slot_visits[0]) {
        CUDA_CHECK(cudaMemcpyAsync(vc.k.p, static_cast<const std::uint8_t*>(from.impl_->state.p) + offset,
                                  vc.k.bytes, cudaMemcpyDeviceToDevice, impl.stream));
        offset += vc.k.bytes;
        CUDA_CHECK(cudaMemcpyAsync(vc.v.p, static_cast<const std::uint8_t*>(from.impl_->state.p) + offset,
                                  vc.v.bytes, cudaMemcpyDeviceToDevice, impl.stream));
        offset += vc.v.bytes;
        CUDA_CHECK(cudaMemcpyAsync(vc.k_scale.p,
                                  static_cast<const std::uint8_t*>(from.impl_->state.p) + offset,
                                  vc.k_scale.bytes, cudaMemcpyDeviceToDevice, impl.stream));
        offset += vc.k_scale.bytes;
        CUDA_CHECK(cudaMemcpyAsync(vc.v_scale.p,
                                  static_cast<const std::uint8_t*>(from.impl_->state.p) + offset,
                                  vc.v_scale.bytes, cudaMemcpyDeviceToDevice, impl.stream));
        offset += vc.v_scale.bytes;
    }
    impl.slot_positions[0] = from.impl_->position;
}

const Tensor& Forward::logits() const noexcept {
    return impl_->logits_view;
}

std::size_t Forward::device_bytes() const noexcept {
    std::size_t total = impl_->hidden_a.bytes + impl_->hidden_b.bytes + impl_->ids_buffer.bytes +
                        impl_->positions_buffer.bytes + impl_->valid_columns_buffer.bytes +
                        impl_->kv_table_rows_buffer.bytes + impl_->logits.bytes + impl_->logits_multi.bytes +
                        impl_->q8_.bytes() + impl_->workspace.capacity();
    for (const auto& caches : impl_->slot_visits) {
        for (const auto& vc : caches) { total += vc.k.bytes + vc.v.bytes + vc.k_scale.bytes + vc.v_scale.bytes + vc.block_table.bytes; }
    }
    for (const auto& taps : impl_->slot_tap_buffers) {
        for (const auto& tb : taps) { total += tb.bytes; }
    }
    for (const auto& buf : impl_->slot_logits) { total += buf.bytes; }
    for (const auto& buf : impl_->slot_logits_multi) { total += buf.bytes; }
    total += impl_->ids_b.bytes + impl_->positions_b.bytes + impl_->valid_b.bytes + impl_->hidden_b_a.bytes +
             impl_->hidden_b_b.bytes + impl_->logits_b_multi.bytes + impl_->logits_b_last.bytes;
    return total;
}

// ---------------------------------------------------------------------------

// The Impl is defined above (before capture), so the implicitly-declared constructor, destructor and
// move operations are used here.
ForwardCheckpoint::ForwardCheckpoint() noexcept : impl_(nullptr) {}
ForwardCheckpoint::~ForwardCheckpoint() = default;
ForwardCheckpoint::ForwardCheckpoint(ForwardCheckpoint&&) noexcept = default;
ForwardCheckpoint& ForwardCheckpoint::operator=(ForwardCheckpoint&&) noexcept = default;

std::int32_t ForwardCheckpoint::position() const noexcept {
    return impl_ == nullptr ? 0 : impl_->position;
}

std::size_t ForwardCheckpoint::device_bytes() const noexcept {
    return impl_ == nullptr ? 0 : impl_->state.bytes;
}

} // namespace ninfer::models::nanbeige
