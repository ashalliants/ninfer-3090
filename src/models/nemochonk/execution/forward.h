#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/execution/forward.h.
//
// The whole NemoChonk forward pass over a batch of sequences, one per lane slot, from token ids to each row's last
// position's FP32 logits. The mathematics is tools/nemochonk/reference.py (Model, DecoderBlock, GDP, DSA, DenseFFN,
// MoE); the kernels are include/ninfer/ops/nemochonk_{residual,gdp,dsa,moe}.h.
//
//   streams = [e, e, e],  e = embed(tokens)                                   FP32 [D, S, T]
//   per block:  xm = read_attn(streams);  xs = read_shortcut(streams)          (MoE blocks: before the mixer)
//               streams = write_attn(streams, gdp(xm) or dsa(xm))
//               xf = read_ffn(streams);  streams = write_ffn(streams, dense(xf) or moe(xf, xs))   (blocks with an FFN)
//   logits = head(read(streams[each row's last column]; readout, final_norm))  FP32 [vocab, B]
//
// Batched calls (lane_program::BatchedForward): a call runs T columns in B rows; row r is a contiguous run of tokens of
// the sequence in slot rows[r].slot from its next position (a decode round: B rows of one token, one per decoding
// lane; a prefill step: one row of up to max_chunk tokens; mixed calls are allowed). Every per-token part (the
// linears, the residual, the FFNs and experts) runs over all T columns at once; the mixers take the call's column
// metadata, built once per call in fixed device buffers: col_slot and col_pos [T] (DSA: column t sees keys
// 0 .. col_pos[t] of its slot) and row_begin [B+1], row_slot [B] (GDP: each row continues its slot's state).
//
// Linears: the BF16 weights run through projection_fp32 (exact FP32 dot products; decode and narrow calls) or
// projection_tc_fp32 (the FP16 tensor cores, FP32 accumulation; calls of kTensorCoreColumns or more columns, and
// every call whose K is above projection_fp32's 8192). Their FP32 outputs are rounded to BF16 where a kernel takes
// BF16. As trained, the inputs of the MXFP8 linears (DSA q/k/v/o, the indexer query, the dense and shared FFNs) are
// coded MXFP8 per 32 first (nemochonk_mxfp8_fake_quant), and so are the routed experts' (act_mxfp8); the GDP,
// router and latent projections read their input as it is.
//
// State per slot: each GDP block's conv and recurrent state (a slot's slices across the blocks are two strided
// copies, so a checkpoint is two device copies), and each DSA block's FP8 K/V and indexer-key store of max_context
// positions. A checkpoint (BatchedForward::capture) saves only the slot's GDP states: the DSA stores at positions
// before the checkpoint are not rewritten by later calls, and a call reads only the positions before its own end.
//
// Routed experts, two modes (the instance picks one at startup; docs/maintainer/nemochonk-model.md, "Runtime"):
//   resident (ResidentExperts, resident_experts.h): every record is addressable from the device at once (the
//     hottest in device frames, the rest in pinned mapped RAM), each MoE block's router writes its ids into a fixed
//     route log and the experts kernel reads the block's always-complete address table. No id goes to the host
//     during a call; placement moves happen between calls (ResidentExperts::before_call / after_call).
//   file-backed (dsv4::FileExpertSource): after each MoE block's router the expert ids go to the host (one
//     synchronization per MoE block); the source reads the records it does not hold into its pinned RAM cache (and
//     keeps the hottest in a device tier) and hands the experts kernel one address per expert. The shared expert's
//     work is queued before that synchronization, so it runs while the host reads records.
// A decode round's rows share each block's expert reads either way.
//
// MTP (ForwardLimits::drafts > 0; resident mode, the model loaded with its MTP layer). The MTP layer attends over
// its own K/V of every earlier position, so every call keeps it complete one position behind the trunk: position j
// of the MTP takes the trunk's final hidden h_j and the token at j + 1, so a call's columns give it positions
// start - 1 .. end - 2 (the first from the hidden the slot kept from its previous call). That pass only stores the
// MTP's K/V and indexer keys (its projection, attention norm and the K/V/index-key projections; no attention, no
// experts). draft() then runs the whole layer from a slot's last position with the token that follows it, and again
// from each draft (the layer was trained to be applied up to `depth` times), with the head's argmax as each draft.
// verify() runs rows of [the last token, drafts...] as run() does, returns every column's logits and keeps GDP
// snapshots per column, so keep() can cut a slot back to the columns the sampler accepted.
//
// CUDA graphs (resident mode only; NINFER_NEMOCHONK_GRAPHS=0 turns them off, NINFER_NEMOCHONK_PROFILE=1 too, since
// it times stages eagerly). A decode call (B one-token rows, every row continuing its sequence) is captured per B
// (1 .. slots) on its second use (the first runs eagerly, so the kernels' lazy setup happens outside a capture) and
// replayed afterwards: the tokens and the column metadata are uploaded from one pinned host block into one device
// block at fixed addresses before the launch, the logits are a fixed [vocab, slots] buffer, the workspace's
// allocations repeat call for call, and every grid and workspace depends only on B and on host values fixed for the
// forward: such a call passes the slot capacity (max_context) to dsa_select as max_keys instead of its rows' own
// bound, so one graph serves every position. Prefill and mixed calls run eagerly, as does every call in file-backed
// mode. A verify call is captured per rows, columns and longest row in the same way and a draft call per rows and
// depth, at most ForwardLimits::speculation_graphs of them; further shapes run eagerly. NINFER_NEMOCHONK_PROFILE=1 times the stages of decode calls.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/dsv4/execution/expert_source.h"
#include "models/lane_program/sequence_forward.h"
#include "models/nemochonk/execution/resident_experts.h"
#include "models/nemochonk/model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace ninfer::models::nemochonk {

// Calls of at least this many columns run their BF16 linears on the tensor cores.
inline constexpr std::int32_t kTensorCoreColumns = 64;
// The largest chunk one call takes (it sizes the workspace).
inline constexpr std::uint32_t kMaxChunk = 2048;

// The most graphs verify and draft calls keep between them unless ForwardLimits says otherwise.
inline constexpr std::uint32_t kMaxSpeculationGraphs = 56;

struct ForwardLimits {
    std::uint32_t max_context = 0; // positions each slot's DSA stores hold
    std::uint32_t max_chunk   = 0; // tokens one prefill row takes, at most kMaxChunk
    std::uint32_t slots       = 1; // sequences held at once (the lanes), 1 to kMaxSlots
    std::uint32_t drafts      = 0; // MTP: the most drafts a verify row carries, 0 to kMaxDrafts (0: no MTP)
    // MTP: the verify and draft shapes that run as CUDA graphs; any further shape runs eagerly.
    std::uint32_t speculation_graphs = kMaxSpeculationGraphs;
    // The graphs the forward ever holds, for the caller's memory plan: a decode graph per row count and those.
    [[nodiscard]] std::uint32_t graphs() const noexcept { return slots + (drafts != 0 ? speculation_graphs : 0); }
    // The tokens a verify call takes at most: a row of the last token and its drafts per slot.
    [[nodiscard]] std::uint32_t verify_columns() const noexcept { return drafts != 0 ? slots * (drafts + 1) : 0; }
    // The columns one call takes: the widest prefill row, a decode round (one column per slot), a verify call.
    [[nodiscard]] std::uint32_t columns() const noexcept {
        const std::uint32_t round = slots > verify_columns() ? slots : verify_columns();
        return max_chunk > round ? max_chunk : round;
    }
};

// The most drafts a verify row carries (the GDP snapshots take up to 30 columns; the layer was trained for 3).
inline constexpr std::uint32_t kMaxDrafts = 4;

// The most slots (lanes) one forward holds.
inline constexpr std::uint32_t kMaxSlots = 8;

// A call's shape: what its grids, workspace and launch count depend on. A captured decode graph is keyed by B
// alone: its columns equal its rows, max_len is 1 and max_keys is the slot capacity (so positions may grow).
struct CallShape {
    std::int32_t columns = 0; // T
    std::int32_t rows    = 0; // B
    std::int32_t max_len = 0; // the longest row
    // The DSA selection's host bound of keys any column sees: its slot's position + 1 for an eager call, the slot
    // capacity (max_context) for a call run as (or captured into) a decode graph.
    std::int32_t max_keys = 0;
    bool column_order     = false; // the DSA mixers sum every column as a call of that column alone does
    [[nodiscard]] bool decode() const noexcept { return max_len == 1; }
};

// Device bytes the forward allocates for `limits`, known before anything is allocated (the engine checks them
// against free memory first). state: every slot's GDP states and DSA stores; workspace: the scratch of the widest
// call; other: the streams, logits and metadata buffers. checkpoint: what one capture() allocates (one slot's GDP
// states; not part of the total: the Program's checkpoints are counted by the caller).
struct ForwardBytes {
    std::uint64_t state      = 0;
    std::uint64_t workspace  = 0;
    std::uint64_t other      = 0;
    std::uint64_t checkpoint = 0;
    [[nodiscard]] std::uint64_t total() const noexcept { return state + workspace + other; }
};
[[nodiscard]] ForwardBytes forward_bytes(const TextConfig& config, ForwardLimits limits);

// Throws std::invalid_argument when the config has a dimension the kernels do not take (the DSA kernels are built
// for 16 heads of 256 and an indexer of 4 x 128; the MXFP8 codings need multiples of 32; ...).
void check_kernel_support(const TextConfig& config);

using lane_program::ForwardRow;

class Forward final : public lane_program::BatchedForward {
public:
    // `model` and `experts` must outlive the Forward. `experts` serves the model's banks in MoE-block order
    // (Model::expert_banks()) and takes top_k * limits.columns() entries a call. Allocates the state and workspace
    // for `limits`. File-backed mode: eager calls, one synchronization per MoE block.
    Forward(const Model& model, dsv4::FileExpertSource& experts, ForwardLimits limits, cudaStream_t stream);
    // Resident mode: `experts` (allocated and loaded before the first call; its route log at least
    // limits.columns() wide) is read through its tables, and decode calls run as CUDA graphs.
    Forward(const Model& model, ResidentExperts& experts, ForwardLimits limits, cudaStream_t stream);
    ~Forward() override;
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    [[nodiscard]] std::int32_t slots() const noexcept override;
    // Runs the rows (sum of tokens <= limits.columns()) and returns FP32 logits [vocab, B] (row r's last token in
    // column r). A row with start == 0 zeroes its slot's GDP state first; the DSA stores need no reset (positions
    // are overwritten before they are read).
    const Tensor& run(std::span<const ForwardRow> rows) override;
    void read_logits(std::size_t columns, std::uint32_t domain, float* host) override;
    void synchronize() override;
    [[nodiscard]] std::int32_t position(std::int32_t slot) const noexcept override;
    void capture(std::int32_t slot, lane_program::ForwardCheckpoint& into) override;
    void restore(std::int32_t slot, const lane_program::ForwardCheckpoint& from) override;
    [[nodiscard]] std::size_t device_bytes() const noexcept override;
    [[nodiscard]] std::size_t checkpoint_bytes() const noexcept override;
    // The shape of the last call (a captured decode graph is keyed by its rows).
    [[nodiscard]] CallShape last_shape() const noexcept;
    // Whether decode, verify and draft calls run as CUDA graphs (resident mode, not turned off), whether the last call replayed or
    // captured one, and how many are captured.
    [[nodiscard]] bool graphs_enabled() const noexcept;
    [[nodiscard]] bool last_call_graphed() const noexcept;
    [[nodiscard]] std::int32_t graphs_captured() const noexcept;

    // MTP (limits.drafts > 0). verify(): the rows as run() takes them (each row's start the slot's next position,
    // at most drafts + 1 tokens) with every column's logits [vocab, T] in call order; until keep(), each row's slot
    // stands after all its columns. keep(slot, kept): the slot keeps the first `kept` (1 .. row length) columns of
    // its row in the last verify call, as if the call had run only those. draft(): for each slot, its next token
    // (the one after the slot's last position, not yet run) and `depth` (1 .. drafts) drafts written to `out`
    // (row-major [slots.size()][depth]); slots and next have one entry per row.
    const Tensor& verify(std::span<const ForwardRow> rows) override;
    void keep(std::int32_t slot, std::int32_t kept) override;
    void draft(std::span<const std::int32_t> slots, std::span<const std::int32_t> next, std::int32_t depth, std::int32_t* out,
               float* probability = nullptr) override;
    [[nodiscard]] std::uint64_t warmup_calls() const noexcept override;
    [[nodiscard]] std::uint32_t max_drafts() const noexcept override;
    // The last draft step's FP32 logits [vocab, rows] (for tests and diagnostics; the drafts are their argmax).
    void read_draft_logits(std::size_t rows, float* host);

    // NINFER_NEMOCHONK_PROFILE=1: per-stage host timing of the calls since the last reset_profile() that are not
    // prefill steps (decode and verify calls; empty otherwise).
    [[nodiscard]] std::string profile_report() const;
    void reset_profile() noexcept;

private:
    const Tensor& call(std::span<const ForwardRow> rows, bool verify);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::nemochonk
