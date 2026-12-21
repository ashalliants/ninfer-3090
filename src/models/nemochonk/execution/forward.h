#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/execution/forward.h.
//
// The whole NemoChonk forward pass for one sequence, from token ids to the last position's FP32 logits. The
// mathematics is tools/nemochonk/reference.py (Model, DecoderBlock, GDP, DSA, DenseFFN, MoE); the kernels are
// include/ninfer/ops/nemochonk_{residual,gdp,dsa,moe}.h.
//
//   streams = [e, e, e],  e = embed(tokens)                                   FP32 [D, S, T]
//   per block:  xm = read_attn(streams);  xs = read_shortcut(streams)          (MoE blocks: before the mixer)
//               streams = write_attn(streams, gdp(xm) or dsa(xm))
//               xf = read_ffn(streams);  streams = write_ffn(streams, dense(xf) or moe(xf, xs))   (blocks with an FFN)
//   logits = head(read(streams[last]; readout, final_norm))                   FP32 [vocab, 1]
//
// Linears: the BF16 weights run through projection_fp32 (exact FP32 dot products; decode and narrow calls) or
// projection_tc_fp32 (the FP16 tensor cores, FP32 accumulation; calls of kTensorCoreColumns or more columns, and
// every call whose K is above projection_fp32's 8192). Their FP32 outputs are rounded to BF16 where a kernel takes
// BF16. As trained, the inputs of the MXFP8 linears (DSA q/k/v/o, the indexer query, the dense and shared FFNs) are
// coded MXFP8 per 32 first (nemochonk_mxfp8_fake_quant), and so are the routed experts' (act_mxfp8); the GDP,
// router and latent projections read their input as it is.
//
// State per sequence: each GDP block's conv and recurrent state (one device block, so a checkpoint is one copy),
// and each DSA block's FP8 K/V and indexer-key store of max_context positions. A checkpoint (SequenceForward)
// saves only the GDP states: the DSA stores at positions before the checkpoint are not rewritten by later calls,
// and a call reads only the positions before its own end.
//
// Routed experts: after each MoE block's router the expert ids go to the host (one synchronization per MoE block);
// dsv4::FileExpertSource reads the records it does not hold into its pinned RAM cache (and keeps the hottest in a
// device tier) and hands the experts kernel one address per expert: a device frame, or the pinned RAM record
// read over PCIe in place (zero-copy). The shared expert's work is queued before that synchronization, so it runs
// while the host reads records.
//
// Version one: one sequence, no CUDA graphs, no MTP. NINFER_NEMOCHONK_PROFILE=1 times the stages of decode steps.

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
    std::uint32_t max_context = 0; // positions each DSA store holds
    std::uint32_t max_chunk   = 0; // tokens one run() takes, at most kMaxChunk
};

// Device bytes the forward allocates for `limits`, known before anything is allocated (the engine checks them
// against free memory first). state: the GDP states and DSA stores; workspace: the scratch of the widest call;
// other: the streams, logits and token buffers.
struct ForwardBytes {
    std::uint64_t state     = 0;
    std::uint64_t workspace = 0;
    std::uint64_t other     = 0;
    [[nodiscard]] std::uint64_t total() const noexcept { return state + workspace + other; }
};
[[nodiscard]] ForwardBytes forward_bytes(const TextConfig& config, ForwardLimits limits);

// Throws std::invalid_argument when the config has a dimension the kernels do not take (the DSA kernels are built
// for 16 heads of 256 and an indexer of 4 x 128; the MXFP8 codings need multiples of 32; ...).
void check_kernel_support(const TextConfig& config);

class Forward final : public dsv4::SequenceForward {
public:
    // `model` and `experts` must outlive the Forward. `experts` serves the model's banks in MoE-block order
    // (Model::expert_banks()). Allocates the state and workspace for `limits`.
    Forward(const Model& model, dsv4::FileExpertSource& experts, ForwardLimits limits, cudaStream_t stream);
    ~Forward() override;
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    const Tensor& run(std::span<const std::int32_t> tokens, std::int32_t start) override;
    [[nodiscard]] std::int32_t position() const noexcept override;
    void capture(dsv4::ForwardCheckpoint& into) override;
    void restore(const dsv4::ForwardCheckpoint& from) override;
    [[nodiscard]] std::size_t device_bytes() const noexcept override;

    // NINFER_NEMOCHONK_PROFILE=1: per-stage host timing of the decode steps (empty otherwise).
    [[nodiscard]] std::string profile_report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::nemochonk
