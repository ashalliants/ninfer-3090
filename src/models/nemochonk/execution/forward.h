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
// Batched calls (dsv4::BatchedForward): a call runs T columns in B rows; row r is a contiguous run of tokens of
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
// Routed experts: after each MoE block's router the expert ids go to the host (one synchronization per MoE block);
// dsv4::FileExpertSource reads the records it does not hold into its pinned RAM cache (and keeps the hottest in a
// device tier) and hands the experts kernel one address per expert: a device frame, or the pinned RAM record
// read over PCIe in place (zero-copy). The shared expert's work is queued before that synchronization, so it runs
// while the host reads records. A decode round's rows share each block's expert reads.
//
// CUDA graphs (not captured yet: the expert path synchronizes per MoE block). The hooks are in place: the tokens and
// the column metadata are uploaded from one pinned host block into one device block at fixed addresses, the logits
// are a fixed [vocab, slots] buffer, every grid depends only on the call's shape (T, B, the longest row), and a
// decode call's shape is keyed by B alone (CallShape::decode). NINFER_NEMOCHONK_PROFILE=1 times the stages of
// decode calls.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/dsv4/execution/expert_source.h"
#include "models/dsv4/program/sequence_forward.h"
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

struct ForwardLimits {
    std::uint32_t max_context = 0; // positions each slot's DSA stores hold
    std::uint32_t max_chunk   = 0; // tokens one prefill row takes, at most kMaxChunk
    std::uint32_t slots       = 1; // sequences held at once (the lanes), 1 to kMaxSlots
    // The columns one call takes: the widest prefill row, and at least one column per slot (a decode round).
    [[nodiscard]] std::uint32_t columns() const noexcept { return max_chunk > slots ? max_chunk : slots; }
};

// The most slots (lanes) one forward holds.
inline constexpr std::uint32_t kMaxSlots = 8;

// A call's shape: what its grids, workspace and launch count depend on (a captured decode graph is keyed by it).
struct CallShape {
    std::int32_t columns = 0; // T
    std::int32_t rows    = 0; // B
    std::int32_t max_len = 0; // the longest row
    std::int32_t max_keys = 0; // the most keys any column sees (DSA): its slot's position + 1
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

using dsv4::ForwardRow;

class Forward final : public dsv4::BatchedForward {
public:
    // `model` and `experts` must outlive the Forward. `experts` serves the model's banks in MoE-block order
    // (Model::expert_banks()) and takes top_k * limits.columns() entries a call. Allocates the state and workspace
    // for `limits`.
    Forward(const Model& model, dsv4::FileExpertSource& experts, ForwardLimits limits, cudaStream_t stream);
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
    void capture(std::int32_t slot, dsv4::ForwardCheckpoint& into) override;
    void restore(std::int32_t slot, const dsv4::ForwardCheckpoint& from) override;
    [[nodiscard]] std::size_t device_bytes() const noexcept override;
    [[nodiscard]] std::size_t checkpoint_bytes() const noexcept override;
    // The shape of the last call (what a captured decode graph would be keyed by).
    [[nodiscard]] CallShape last_shape() const noexcept;

    // NINFER_NEMOCHONK_PROFILE=1: per-stage host timing of the decode steps (empty otherwise).
    [[nodiscard]] std::string profile_report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::nemochonk
