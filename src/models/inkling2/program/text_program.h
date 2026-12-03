#pragma once

// Written for NInfer-3090. One sequence through Inkling-2-Mini's 48 layer visits, in order
// (docs/maintainer/inkling2-model.md, "Forward, in order"). The Program owns the mutable state: a KV ring and four
// convolution histories per layer visit, and its workspace. Every state stays FP32: this is the correctness-first
// composition of the FP32 Ops (fp32_rows, depth_attention, short_conv, relative_bias_attention, moe_situ) and
// projection_fp32 for the BF16 matrices, which the decode and prefill kernels of later phases replace.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program/adapters.h"
#include "models/inkling2/program/dense_q8.h"
#include "models/inkling2/program/global_kv_pool.h"
#include "ninfer/ops/column_sequences.h"
#include "ninfer/ops/projection_fp32.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace ninfer::models::inkling2 {

struct ProgramLimits {
    std::int32_t max_context = 8192; // positions a sequence may reach (sizes the global KV rings)
    std::int32_t max_chunk   = 256;  // tokens per forward call
    // A single-token forward without a trace replays one CUDA graph, captured on the first such call (the
    // position and token are read on the device). Needs a stream other than the legacy default one.
    bool decode_graph = true;
    // Taps (for the DSpark drafter): each forward copies, per entry v, the hidden state at the input of layer visit
    // v (after the pass restart; v == num_layer_visits: the final normed state) into tap(i).
    std::vector<std::uint32_t> tap_visits;
    // A forward of 2..max_rollback tokens can be cut back afterwards by keep() (speculative verification).
    std::int32_t max_rollback = 0;
    // Opt-in, lossy: the 8-bit re-encodings (DenseWeightsQ8) the dense projections that have one run over, at every width;
    // null: the artifact's BF16 weights. Not owned: it must outlive the Program.
    const DenseWeightsQ8* dense = nullptr;
    // A forward of at most ops::kSplitMaxColumns tokens (decode, verification) splits each attention column's keys
    // into blocks of 256 (ops::relative_bias_sink_attention's split workspace) once a column can see more than
    // ops::kSplitMinKeys of them. FP32, but the softmax sums run in
    // another order, so past 256 visible keys the logits differ from the single-block kernel's in the last bits.
    // false: the single block per column and head (bit-exact with earlier builds).
    bool split_attention = true;
    // Lossy (the Engine's default): the KV rings hold FP16 (round to nearest) rather than FP32, half the bytes per
    // position, so about twice the context fits. The attention widens them to FP32 as it reads them.
    bool kv_fp16 = false;
    // Experimental, lossy (FP16 rings only): a simulated low-bit KV coding per layer visit (ops::KvAppend::quant codes,
    // one per visit; empty: none): each append codes and decodes the values into the FP16 ring. parse_kv_quant()
    // fills these from a spec.
    std::vector<std::int32_t> kv_quant_k, kv_quant_v;
    // Opt-in, lossy: low-bit global KV rings (ops::kLowbitKeys4 ... : keys rotated and coded in 4 or 8 bits, values in
    // 4 or 8), the bits per layer visit (empty or 0: FP16; only global visits take them). Needs kv_fp16 and one slot.
    std::vector<std::uint8_t> kv_lowbit_k, kv_lowbit_v;
    // KV value centring (docs/maintainer/kv-value-centring.md): device FP32 [num_layer_visits][kv_heads * head_dim]
    // means subtracted from the coded global visits' values (low-bit rings, or a simulated coding) before coding and
    // added back by the attention (low-bit) or the append (simulated). Local visits' rows are unread. Null: none.
    const float* kv_value_means = nullptr;
    // A forward of more than max(1, max_rollback) tokens (a prefill chunk) returns its last column's logits only,
    // FP32 [vocab_size, 1], the same bits as that column of all of them; saves vocab_size * 4 bytes per chunk column
    // of workspace. false: every column's.
    bool last_logits = false;
    // Not bit-exact (FP16 inputs on the tensor cores, FP32 accumulation): forwards of kTensorCoreMinColumns or more
    // columns run, per part, their BF16 projections through ops::projection_tc_fp32, their experts through
    // ops::moe_situ_experts_tc and their attention on relative_bias_sink_attention's wide tensor-core route.
    // At least this much workspace (the vision tower encodes in it between forwards).
    std::size_t min_workspace_bytes = 0;
    // Sequences the Program holds at once (batched decode): each slot has its own KV rings, convolution histories and
    // position, max_context positions each. select() picks the slot the single-sequence calls below act on;
    // forward_batch() decodes one token for each of several slots in one forward. The taps and the rollback state
    // (max_rollback) are one copy, the selected slot's.
    std::int32_t slots = 1;
    // Opt-in (--kv-capacity): the global visits' K and V of every slot in one shared pool of this many pages of
    // kPagedKVPageSize positions (GlobalKvPool), each slot's sequence mapped page by page as it grows, instead of a ring
    // of max_context positions per slot; max_context then bounds one sequence, not the memory. 0: per-slot rings.
    // FP16 rings only (low-bit global rings too). A forward that needs pages the pool cannot give throws
    // KvPoolExhausted before it runs; the Engine reserves ahead of each unit (kv_pool()).
    std::uint32_t kv_pool_pages = 0;
    // Bytes at the top of the workspace that another Program may use between forwards (the DSpark drafter's workspace,
    // TextProgram::lent()): no forward leaves anything it returns there (its logits; the taps are in the state), and the
    // workspace grows if needed to keep the region clear of them.
    std::size_t lend_bytes = 0;
    // A loaded LoRA adapts the routed experts (set_adapters may select one): the workspace also fits their routes with
    // the LoRA's terms, which every forward with such a selection takes in pieces (kLoraExpertTcColumns on the tensor
    // cores, kLoraExpertColumns on the CUDA cores).
    bool lora_experts = false;
    // An expert LoRA's prefill on the tensor-core experts route (else the CUDA cores at every width).
    bool lora_experts_tc = true;
    // blas (EngineOptions::prefill_cublas): the loop controllers and the router scores of those forwards on cuBLAS
    // FP32 GEMMs (ops::loop_controller_blas, ops::moe_route_sigmoid_topk_blas) instead of the CUDA-core kernels: FP32
    // products in another order, so not the bits of the FP32 program either. Only with another part on (it is not a
    // tensor-core part, but it belongs to the same lossy prefill).
    // blas_experts (with blas and experts): an NVFP4 expert with at least this many entries in a forward runs on
    // cuBLAS over its rows decoded to FP16 (ops::moe_situ_experts_tc's blas_min_entries); 0 keeps every expert on the
    // kernels. bank_experts (with blas and experts): the same split for the BF16 banks (layers 20-23, either form):
    // their experts with fewer entries run on the kernels, the others on cuBLAS; 0 keeps every one on cuBLAS.
    struct TensorCoreParts {
        bool dense = false, experts = false, attention = false, blas = false;
        std::int32_t blas_experts = 0, bank_experts = 0;
        [[nodiscard]] bool any() const { return dense || experts || attention; }
        [[nodiscard]] static TensorCoreParts all() { return {true, true, true}; }
    } prefill_tc;
};

// Experimental: forms "k<K>v<V>[:g=i,j,..][:local][:real]" joined by '+', applied left to right, each setting the
// visits it names (k16v16 sets them back to FP16). K one of 16 8 4 (rotated INT8, rotated Lloyd-Max 4-bit; 8n, 4n
// unrotated), V one of 16 8 4 (INT8 per 64, int4 per 32), 4l (rotated Lloyd-Max), 4r (rotated int4), 8r; g the global
// visits (0..7 in visit order, default all), local also the sliding ones; real (K and V each 4, 8 or both 16, global
// visits only) stores the rings coded (kv_lowbit_k / kv_lowbit_v) instead of simulating them. Simulated and real forms
// do not mix. Throws on a bad spec.
void parse_kv_quant(const TextConfig& config, const std::string& spec, ProgramLimits& limits);
// One slot's K and V ring bytes over the layer visits at these limits (global rings max_context positions each, as
// FP32, FP16 or the low-bit codes kv_lowbit_k/_v name; sliding rings their window plus a chunk), padded as
// TextProgram carves them.
[[nodiscard]] std::size_t kv_ring_bytes(const TextConfig& config, const ProgramLimits& limits);
// The shared pool's planes at these limits (ProgramLimits::kv_pool_pages): each global visit's K then V, in visit
// order (kv_ring_bytes then counts only the sliding visits' rings).
[[nodiscard]] std::vector<GlobalKvPool::Plane> global_kv_planes(const TextConfig& config, const ProgramLimits& limits);

inline constexpr std::int32_t kTensorCoreMinColumns = 64;
// The columns a forward's routed experts take at a time while a LoRA adapts them: on the CUDA-core route (narrow
// widths, or without the tensor-core experts), and on the tensor cores, whose LoRA terms take 12 I bytes per entry.
inline constexpr std::int32_t kLoraExpertColumns   = 256;
inline constexpr std::int32_t kLoraExpertTcColumns = 1024;
// A local (sliding) visit attends a wider chunk in pieces of this many columns, each appending its keys first, so its
// KV ring holds sliding_window - 1 + local_ring_chunk(max_chunk) positions rather than sliding_window - 1 + max_chunk.
// Only the pieces' sizes change, not any column's bits (TextProgram::visit).
inline constexpr std::int32_t kLocalAttentionSlice = 256;
[[nodiscard]] constexpr std::int32_t local_ring_chunk(std::int32_t max_chunk) {
    return max_chunk < kLocalAttentionSlice + kTensorCoreMinColumns ? max_chunk : kLocalAttentionSlice + kTensorCoreMinColumns - 1;
}
// The most slots forward_batch() takes at once. Every column of a decode forward keeps its one-column bits: the
// attention runs in groups of ops::kSplitMaxColumns columns, and the projections stay below kTensorCoreMinColumns.
inline constexpr std::int32_t kMaxBatchColumns = 16;
// forward_batch()'s attention split grid covers the most keys any column of the step sees, rounded up to a bucket:
// kBatchKeyBuckets - 1 powers of two from kBatchKeyBucketMin, then the whole span. One decode graph per (columns,
// bucket), so a round of short requests does not launch the blocks of a full-context grid.
inline constexpr std::int32_t kBatchKeyBuckets    = 9;
inline constexpr std::int64_t kBatchKeyBucketMin  = 1024;
// The most drafts one DSpark round verifies (the drafter's block of 8 less its anchor); prompt lookup proposes as many.
inline constexpr std::int32_t kMaxRoundDrafts = 7;

// Columns [column, column + values.ne[1]) of a forward that take `values` as their input in place of their tokens'
// normed embeddings: FP32 [hidden, n] on the device, columns contiguous (an image's embeddings; their tokens are
// placeholders). The embedding norm does not apply to them (llama.cpp's inkling2 graph normalizes token rows only).
struct InputEmbeddings {
    std::int32_t column = 0;
    Tensor values;
};

class TextProgram {
public:
    // Called with llama.cpp's names (tools/inkling2/llama_golden.cpp): attn_out-v, ffn_inp-v, l_out-v per layer
    // visit v, and result_norm; each FP32 [H, T] on the device. Also route_ids-v, the experts the visit's MoE
    // chose: I32 [top_k, T]. The callback runs on the host between launches
    // (the program synchronizes the stream before it), so it may copy the tensor out.
    using Trace = std::function<void(const std::string& name, const Tensor& value)>;

    TextProgram(const Model& model, ProgramLimits limits, cudaStream_t stream);
    ~TextProgram();
    TextProgram(const TextProgram&)            = delete;
    TextProgram& operator=(const TextProgram&) = delete;

    // Layer visit v's K and V rings (diagnostics): [kv_heads * head_dim, capacity], FP32 or FP16 (ProgramLimits::kv_fp16),
    // position p in column p % capacity. A global visit with the shared pool: the pool's planes (kv_pool()->columns()
    // finds a slot's positions).
    [[nodiscard]] std::pair<Tensor, Tensor> kv_rings(std::uint32_t v) const {
        const VisitState& s = state_[v < state_.size() ? v : throw std::out_of_range("inkling2: no such visit")];
        return {s.k_cache, s.v_cache};
    }

    // Forgets the selected slot's sequence: position 0, zero convolution histories (the KV rings need no clearing).
    void reset();
    [[nodiscard]] std::int64_t position() const noexcept { return position_; }

    // The slot (0 .. limits.slots - 1) that position(), reset(), save(), restore(), keep(), kv_rings() and forward()
    // act on; 0 at construction. Switching drops what keep() could cut back.
    void select(std::int32_t slot);
    [[nodiscard]] std::int32_t selected() const noexcept { return slot_; }
    [[nodiscard]] std::int32_t slots() const noexcept { return limits_.slots; }
    [[nodiscard]] std::int64_t position_of(std::int32_t slot) const { return slot == slot_ ? position_ : positions_.at(static_cast<std::size_t>(slot)); }

    // Batched decode: appends tokens[i] to slot slots[i]'s sequence for each i (1 to kMaxBatchColumns distinct
    // slots) in one forward, and returns their logits: FP32 [vocab_size, B] on the device, column i slot slots[i]'s,
    // each column the same bits as a forward() of that one token in that slot (the Ops keep every column's math its
    // own: ops::ColumnSequences). Single-token graph forwards replay one CUDA graph per B (captured on first use; the
    // slots, positions and tokens are read on the device). No taps; keep() cannot cut it back. Valid until the next call.
    Tensor forward_batch(std::span<const std::int32_t> slots, std::span<const std::int32_t> tokens);

    // Tap i of the last forward: FP32 [hidden, T] on the device, valid until the next forward. Refused when that
    // forward ran with the taps off.
    [[nodiscard]] Tensor tap(std::size_t i) const;
    // Whether forwards copy the taps (on by default): a request that never drafts turns them off and saves the copies.
    void set_taps(bool on) noexcept { taps_on_ = on; }
    // The adapters the next forwards run with (adapters.h; none by default, the base model). The objects must outlive
    // their use. A change drops the captured decode graphs (the next decode step captures its own), so the forwards
    // of the base model launch exactly the kernels they launch without any adapter loaded.
    void set_adapters(AdapterSelection adapters);

    // The state a forward from a position needs, copied (prefix reuse): every sliding visit's K/V for the last
    // sliding_window - 1 positions and every visit's convolution histories. The global visits' caches are indexed by
    // position and not copied: they stay valid while no forward writes below the snapshot's position.
    // The copy is in pinned host memory: a snapshot costs no device memory.
    struct Snapshot {
        PinnedHostBuffer memory;    // snapshot_bytes()
        std::int64_t position = -1; // -1: holds nothing
    };
    [[nodiscard]] std::size_t snapshot_bytes() const;
    // The forward's workspace: sized from the limits at construction, free between forwards.
    [[nodiscard]] DeviceArena& workspace() noexcept { return workspace_; }
    // Its top limits.lend_bytes (empty without): free between forwards even while a forward's results are being read.
    [[nodiscard]] DeviceSpan lent() noexcept;
    // Copies the state at position() into `snapshot` (its memory snapshot_bytes() or more), in this Program's stream
    // order (the forwards after it wait for the copy).
    void save(Snapshot& snapshot) { save(snapshot, {}); }
    // The same copy without holding this Program's stream (one slot only): the convolution histories go to a device
    // staging buffer in stream order, then everything to `snapshot` on `copy` (the caller's stream; it must outlive
    // the copy), each sliding visit's rings in visit order. The forwards go on meanwhile: the first that would write
    // ring slots the copy still reads waits for that visit's copy, visit by visit; restore(), reset(), select() and
    // the next save wait for all of it, so the snapshot is never read before its copy is complete.
    void save_async(Snapshot& snapshot, cudaStream_t copy) { save_async(snapshot, copy, {}); }
    // Continues from the snapshot's position with the state it copied; the global caches below that position must
    // be as they were when it was saved. Forwards from there compute what a sequence never cut would.
    void restore(const Snapshot& snapshot);

    // The global visits' caches in host memory (the prefix-reuse pool keeps them there, so another sequence may use
    // the slot meanwhile). A run of positions [first, first + count) is held as, for each global visit in order, its
    // K rows then its V rows: count * global_row_bytes() bytes, pinned. Positions are below max_context, so a run is
    // one contiguous range of each ring.
    [[nodiscard]] std::size_t global_row_bytes() const;
    struct GlobalRows {
        std::int64_t first = 0;
        std::int32_t count = 0;
        void* host         = nullptr;
    };
    struct ConstGlobalRows {
        std::int64_t first = 0;
        std::int32_t count = 0;
        const void* host   = nullptr;
    };
    // save() and save_async() with these runs (each below position()) copied out as well, in the same copy: the next
    // restore(), reset(), select(), load_global_rows() or save waits for them as for the snapshot.
    void save(Snapshot& snapshot, std::span<const GlobalRows> rows);
    void save_async(Snapshot& snapshot, cudaStream_t copy, std::span<const GlobalRows> rows);
    // Copies these runs from the host into the selected slot's global caches, in stream order (before a restore() of
    // a snapshot whose positions they are).
    void load_global_rows(std::span<const ConstGlobalRows> rows);

    // The shared global-KV pool (ProgramLimits::kv_pool_pages), or null with per-slot rings.
    [[nodiscard]] GlobalKvPool* kv_pool() noexcept { return pool_.get(); }
    [[nodiscard]] const GlobalKvPool* kv_pool() const noexcept { return pool_.get(); }

    // Keeps only the first n tokens of the last forward (1 <= n <= its T, T <= max_rollback when n < T): the
    // sequence continues from position() = its start + n with every state as if only those tokens had been given.
    void keep(std::int32_t n);

    // Appends tokens at position() and returns their logits: FP32 [vocab_size, T] on the device ([vocab_size, 1], the
    // last column's, for a prefill chunk with ProgramLimits::last_logits) (rows past
    // unpadded_vocab_size are padding and never sampled), softcapped. Valid until the next call.
    Tensor forward(std::span<const std::int32_t> tokens, const Trace* trace = nullptr) { return forward(tokens, {}, trace); }
    // As above, with some columns' inputs given as embeddings (ascending, non-overlapping ranges within the chunk).
    Tensor forward(std::span<const std::int32_t> tokens, std::span<const InputEmbeddings> embeddings, const Trace* trace = nullptr);

private:
    struct VisitState {
        Tensor k_cache, v_cache;                       // FP32 (FP16 with limits.kv_fp16) [kv_heads * head_dim, capacity]
        Tensor k_hist, v_hist, attn_hist, mlp_hist;    // FP32 [C, K - 1]
        // With max_rollback: each history's state before the forward, then the forward's inputs: [C, K - 1 + T].
        Tensor k_saved, v_saved, attn_saved, mlp_saved;
    };

    Tensor run(const Tensor& ids, std::int64_t start, const Trace* trace); // the forward after the token upload
    Tensor forward_graph(std::int32_t token);
    // forward_batch's forward once its step table is on the device (columns_ set).
    Tensor run_batch(std::int32_t cols);
    // Writes the visit's output into `next` (FP32 [H, T], not aliasing cur or blocks) and returns it.
    // loop_sources: a later pass's core layer's loop-message sources (the previous pass's bank and output), else empty.
    Tensor visit(std::uint32_t v, const Tensor& cur, std::vector<Tensor>& blocks, std::span<const Tensor* const> loop_sources, Tensor next,
                 std::int64_t start, const Trace* trace);
    // Whether a forward of `cols` columns runs its controllers and router scores on cuBLAS (ProgramLimits::prefill_tc.blas).
    [[nodiscard]] bool blas_wide(std::int32_t cols) const noexcept {
        return limits_.prefill_tc.blas && limits_.prefill_tc.any() && cols >= kTensorCoreMinColumns;
    }
    // The loop controllers of one site (q, k and v at once, or the FFN input): out[j] = controller w[j] of (c[j], m[j]).
    void control(std::span<const ControllerWeights* const> w, std::span<const Tensor* const> c, std::span<const Tensor* const> m,
                 std::span<Tensor* const> out);
    Tensor project(const Tensor& x_bf16, std::span<const WeightId> weights, std::span<const std::int32_t> rows);
    // Weight i by inputs[i], every row in one launch (decode widths, BF16 weights).
    Tensor project_inputs(std::span<const Tensor* const> inputs, std::span<const WeightId> weights, std::span<const std::int32_t> rows);
    // With rollback saving on: x (a convolution's input [C, T]) after the saved history.
    void save_input(Tensor& saved, const Tensor& x);
    void copy_tap(std::uint32_t visit, const Tensor& value);
    // save_async's copy: settle_copy() drops it once complete; wait_copy() orders this Program's stream after all of it.
    void settle_copy();
    void wait_copy();

    const Model& model_;
    const TextConfig& config_;
    ProgramLimits limits_;
    cudaStream_t stream_;
    DeviceBuffer state_memory_;
    std::unique_ptr<GlobalKvPool> pool_; // with ProgramLimits::kv_pool_pages
    // The pool's pages for positions [0, tokens) of the selected slot (throws KvPoolExhausted when it lacks them), and
    // its positions [0, position_) marked written.
    void map_pool(std::int32_t slot, std::int64_t tokens);
    void commit_pool();
    // Calls f(column, run) for the device columns holding positions [first, first + n) of a global visit's cache for
    // the selected slot: one run of a ring, one per page of the pool.
    template <class F> void global_columns(std::int64_t first, std::int64_t n, F&& f) const {
        if (pool_) {
            pool_->columns(slot_, first, n, f);
        } else {
            f(first, n);
        }
    }
    DeviceBuffer split_counters_; // the split attention's counters (ops::relative_bias_sink_attention), zero between calls
    DeviceArena workspace_;
    // Every slot's visit states, slot s's at [s * num_layer_visits, (s + 1) * num_layer_visits); slot s's tensors sit
    // slot_stride_ bytes after slot s - 1's. state_ views the selected slot's (slot 0's inside a batched forward,
    // whose Ops add each column's offset).
    std::vector<VisitState> all_state_;
    std::span<VisitState> state_;
    std::int64_t slot_stride_ = 0;
    std::int32_t slot_ = 0;
    std::vector<std::int64_t> positions_; // per slot; the selected slot's is position_ while it is selected
    std::int64_t position_ = 0;
    std::vector<Tensor> taps_;          // FP32 [hidden, max_chunk] each
    std::int32_t last_cols_ = 0;        // the last forward's T
    bool taps_on_           = true;     // forwards copy the taps (set_taps)
    bool last_tapped_       = false;    // the last forward copied them
    bool saving_            = false;    // the forward in progress saves its convolution inputs
    std::span<const InputEmbeddings> inputs_; // the forward in progress's embedding columns
    // The decode graph: step_ holds {int64 position, int32 token} it reads; start_offset_ points at that position
    // while the graph is captured (the Ops add it to their host start of 0), and is null otherwise.
    DeviceBuffer step_;
    // save_async: the histories' device staging, an event per sliding visit once its rings are copied and one for the
    // whole copy, the first position the copy reads, and (during one forward) whether visits wait for their copy.
    DeviceBuffer hist_stage_;
    // The verify path's history copies as copy_runs tables, per state slot (state_.data()): save runs then keep runs.
    struct HistoryRuns {
        DeviceBuffer table;
        std::int32_t count = 0; // runs of each kind; 0: CopyBatch instead
    };
    std::unordered_map<const VisitState*, HistoryRuns> history_runs_;
    const HistoryRuns& history_runs();
    void save_histories(); // a verification's history saves, before its forward
    PinnedHostBuffer copy_descriptors_; // the copy kernels' GatherCopy list (host_gather.h)
    std::vector<cudaEvent_t> ring_copied_;
    cudaEvent_t state_ready_ = nullptr, copy_done_ = nullptr;
    bool copy_pending_ = false, ring_wait_ = false;
    std::int64_t copy_first_ = 0;
    // The decode graphs (each captured on its first use) and their logits: index 2 * taps + split, taps the tap copies,
    // split the split attention (positions past ops::kSplitMinKeys; the single block before).
    cudaGraphExec_t decode_graph_[4] = {nullptr, nullptr, nullptr, nullptr};
    Tensor graph_logits_[4];
    bool graph_split_ = true; // the graph in capture passes the split workspace (eager forwards always do)
    const std::int64_t* start_offset_ = nullptr;
    // Batched decode: the step table {int64 positions[8], int32 tokens[8], int32 slots[8]} the Ops read, the columns
    // view of it while a batched forward runs (null otherwise), and the graph and logits per B (index B - 1).
    DeviceBuffer batch_step_;
    ops::ColumnSequences batch_columns_;
    const ops::ColumnSequences* columns_ = nullptr;
    cudaGraphExec_t batch_graph_[kMaxBatchColumns][kBatchKeyBuckets] = {};
    Tensor batch_logits_[kMaxBatchColumns][kBatchKeyBuckets];
    AdapterSelection adapters_;
};

} // namespace ninfer::models::inkling2
