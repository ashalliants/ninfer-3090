#pragma once

// Written for NInfer-3090. sm_70 (Tesla V100): the narrow route's expert GEMMs for prefill-width calls on the FP16
// tensor cores (WMMA), for Qwen4-35B-A3B's [E, 2048, 512] records.
//
// The narrow kernels (moe_layer.cu) take a job's columns eight at a time through dp4a dot products: exact canonical
// sums, built for decode. A prefill call gives each expert tens to hundreds of columns, and there they ran at about
// 1.2K tokens/s on the V100 (UD-Q4_K_XL, every expert resident). These kernels take the same work (a job is one
// expert's entries, dispatch order), read the same records, and write the same h rows (FP32 [entry][512]) and outputs
// (BF16 [column][2048]), but decode each sub-block once per 32-column tile as FP16 weights (c m w - o in FP16 arithmetic)
// and multiply them with WMMA (m16n16k16, FP16 in, FP32 accumulation), as Qwen3.6-35B-A3B's sm_70 prefill does
// (ops/sparse_moe/prefill/sparse_moe_prefill_hmma_sm70.h). The activations are staged as FP16: x is the normed MoE
// input, and h is saturated to FP16's range. Not canonical: the sums differ from the dp4a route's in their last bits,
// so a prompt's KV can differ slightly from the one a decode-width call would write.
//
// K-quant records (Q4_K / Q5_K gate/up, Q5_K / Q6_K down: UD-Q4_K_XL's) take warp kernels instead, which decode
// weights straight into mma.m8n8k4 fragments with no block barrier per K step (Marlin's approach, for sm_70's HMMA):
// at a 340-token prefill a layer's experts took 2.1 ms on the WMMA block kernels and 1.5 ms on these.
// NINFER_SM70_MOE_EXPERT_MARLIN=<columns> limits them to jobs of at most that many columns (0: off).
// NINFER_SM70_MOE_EXPERT_Q8_WARP=1 enables the same warp schedule for Q8_0 blocks.
//
// On by default in sm_70 builds for calls of at least kMinColumns columns; NINFER_SM70_MOE_EXPERT_HMMA=0 keeps the
// narrow kernels. Other architectures do not compile them.

#include "core/weight.h"
#include "ninfer/ops/offloaded_sparse_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::offloaded_moe::hmma {

// The narrowest call (columns of x) these kernels take: a narrower one stays on the dp4a kernels.
inline constexpr std::int32_t kMinColumns = 64;

// Whether the kernels are built and enabled (false outside sm_70 builds, or with NINFER_SM70_MOE_EXPERT_HMMA=0).
// CPU-assisted prefill calls take them too unless NINFER_SM70_MOE_EXPERT_HMMA_CPU_PREFILL=0.
bool enabled(bool cpu_assisted = false);
// Whether they serve a record of these gate/up and down formats: Q8_0, Q4_K, Q5_K or Q6_K gate/up with a Q8_0, Q5_K
// or Q6_K down. Q6_K gate/up always takes the warp kernels.
bool serves(QType gate_up, QType down) noexcept;

// Byte offsets and row sizes of a record (moe::RecordGeometry).
struct RecordLayout {
    std::uint32_t up_offset, down_offset, gate_up_row_bytes, down_row_bytes;
};

// One pass over jobs [base, base + jobs) of `dispatch` for Qwen4-35B-A3B's shape: gate/up and SwiGLU into h_rows,
// then down into outputs. job_records, flags: as the narrow kernels take them (staged records; CPU-served jobs
// skipped); columns: the call's token columns (x's). Requires serves(gate_up, down).
void experts_qwen4_a3b(QType gate_up, QType down, const __nv_bfloat16* x, const MoeDispatch& dispatch,
                       const MoeExpertSource& source, const RecordLayout& record, int top_k,
                       const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                       int columns, float* h_rows, __nv_bfloat16* outputs, cudaStream_t stream,
                       bool single_pass = false);

} // namespace ninfer::ops::offloaded_moe::hmma
