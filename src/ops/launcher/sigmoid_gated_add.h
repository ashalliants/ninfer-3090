#pragma once

// ninfer::ops::detail - private launch prototype for sigmoid_gated_add. Included by the wrapper
// (host) and defined by the launcher (.cu). Not part of the public api.
// See docs/maintainer/op-development.md §2.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Host entry; assumes inputs already validated by the wrapper.
void sigmoid_gated_add_launch(const Tensor& x, const Tensor& gate, const Tensor& delta, Tensor& residual,
                              cudaStream_t stream);

} // namespace ninfer::ops::detail
