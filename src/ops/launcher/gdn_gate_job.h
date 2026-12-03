#pragma once

// ninfer::ops - the decay form of the GDN gates (gdn_gating_decay) as a job another kernel can run
// beside its own work: element i = t * heads + h reads a and b at t * ab_stride + h.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

struct GdnGateJob {
    const __nv_bfloat16* a = nullptr;
    const __nv_bfloat16* b = nullptr;
    const float* decay     = nullptr;
    const float* dt_bias   = nullptr;
    float* g               = nullptr;
    float* beta            = nullptr;
    std::int64_t n         = 0; // 0: no job
    int ab_stride          = 48;
    int heads              = 48; // value heads: 48 (Flash-Next, Qwen4 27B) or 32 (Qwen4 35B-A3B)
};

} // namespace ninfer::ops
