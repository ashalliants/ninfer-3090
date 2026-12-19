#pragma once

// Written for NInfer-3090.
//
// Device-side column argmax for speculative verification rounds (NB-025): the multi-logits
// [vocab, T] FP32 buffer is reduced on-device so the Program downloads T ids (+ finite flags)
// instead of the full logits. Semantics match the host loop exactly: first strict maximum
// (smallest index wins ties); finite[t] is set when the column max is finite.

#include <cuda_runtime.h>

#include <cstdint>

#include "core/tensor.h"

namespace ninfer::models::nanbeige {

// logits: FP32 [vocab, cols] (dim0 fastest). ids: I32 [cols]. finite: I32 [cols] (1/0).
void verify_argmax_launch(const Tensor& logits, Tensor& ids, Tensor& finite, cudaStream_t stream);

} // namespace ninfer::models::nanbeige
