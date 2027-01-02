#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::models::qwen3_5::execution {

// Experiment only, driven by two environment variables:
//   NINFER_KV_SIM=FILE   replaces every key and value by what a simulated cache format returns.
//   NINFER_KV_DUMP=DIR   appends the raw BF16 queries, keys and values of every layer to files.
// Run with a BF16 cache and value centring off.
void kv_codec_experiment(int layer, const Tensor& q, Tensor& k, Tensor& v, const Tensor* gate,
                         cudaStream_t stream);

// NINFER_KV_BASIS=FILE: real transforms around the unchanged cache format. Returns whether it is on, and then
// the output needs kv_basis_output.
bool kv_basis_inputs(int layer, Tensor& q, Tensor& k, Tensor& v, cudaStream_t stream);
void kv_basis_output(int layer, Tensor& a, cudaStream_t stream);

} // namespace ninfer::models::qwen3_5::execution
