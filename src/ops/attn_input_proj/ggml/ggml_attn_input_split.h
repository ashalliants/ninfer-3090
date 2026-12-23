#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Splits a GGML attention-input parent's output plane [2 * (query_rows + kv_rows), cols] (column
// pitch the plane's rows) into q, k, gate and v, each [rows, cols] and contiguous, by their row
// segments in that order: one kernel, 16 bytes a thread. A kernel rather than four strided
// cudaMemcpy2DAsync copies because a CUDA graph updates a copy node in place only while it is
// one-dimensional: with two or more columns the copies were two-dimensional, and installing a
// decode graph's next profile at batch widths above one failed (cudaErrorGraphExecUpdateFailure).
// Every pointer is 16-byte aligned and both row counts are multiples of 8.
void ggml_attn_input_split(const __nv_bfloat16* plane, std::int32_t query_rows,
                           std::int32_t kv_rows, std::int32_t cols, __nv_bfloat16* q,
                           __nv_bfloat16* k, __nv_bfloat16* gate, __nv_bfloat16* v,
                           cudaStream_t stream);

} // namespace ninfer::ops::detail
