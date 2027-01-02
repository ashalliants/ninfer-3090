#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// Experiment only: a simulated KV format. One per (layer, K or V, KV head), as stored in the file
// named by NINFER_KV_SIM. Dimensions are of the transformed vector z = enc (x - mean).
struct KvCodecSimHead {
    int active;          // the head width (128 or 256), or 0 to leave this head's vectors alone
    int groups;          // scale groups in use, at most 32
    int mode[32];        // per group: 0 Lloyd-Max against the group RMS, 1 uniform against absmax
    int bits[256];       // 0 drops the dimension
    int group[256];
    float sigma[256];    // expected relative size within its group
    float mean[256];
    float enc[256 * 256]; // row-major
    float dec[256 * 256]; // row-major
};

// Lloyd-Max reconstruction points of N(0,1), positive half, by bits (1..6).
struct KvCodecSimLevels {
    float level[7][32];
};

// x [256, kv_heads, T] BF16 := what a cache in that format would give back.
void kv_codec_sim(const KvCodecSimLevels* levels, const KvCodecSimHead* heads, Tensor& x,
                  cudaStream_t stream);

} // namespace ninfer::ops
