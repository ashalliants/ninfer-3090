#pragma once

// Written for NInfer-3090. Nanbeige's text forward: one sequence through `num_layer_visits` layer
// visits (22 layers x 2 loops, in order). Each visit is a full prefill over the sequence's positions with
// its own k/v, run through the causal GQA attention op on a reused cache. The Program owns its mutable
// state: the hidden-state buffers, the KV cache and its workspace. Everything is BF16 (weights and
// activations) with FP32 accumulation in the projections, matching the engine's numeric target.

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "models/nanbeige/model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::nanbeige {

struct ProgramLimits {
    std::int32_t max_context = 8192; // positions a sequence may reach (sizes the KV cache)
};

// The forward of one prompt: takes the token ids and returns the logits, FP32 [vocab_size, T] on the
// device, column t the logit vector at position t. The returned tensor is valid until the next forward.
class TextProgram {
public:
    TextProgram(const Model& model, ProgramLimits limits, cudaStream_t stream);
    ~TextProgram();
    TextProgram(const TextProgram&)            = delete;
    TextProgram& operator=(const TextProgram&) = delete;

    // The logits of a forward over `tokens` (T of them, 1 <= T <= max_context): FP32 [vocab_size, T] on
    // the device.
    [[nodiscard]] Tensor forward(std::span<const std::int32_t> tokens);

private:
    const Model& model_;
    ProgramLimits limits_;
    cudaStream_t stream_;
    DeviceExecutionView execution_;

    // Persistent state, allocated once (outside any scope) and reused across forwards.
    DeviceBuffer hidden_a_, hidden_b_;
    DeviceBuffer kv_cache_, kv_cache_v_, kv_block_table_;
    // Host token ids and positions, uploaded to the device for each forward.
    DeviceBuffer ids_buffer_, positions_buffer_;
    // The workspace arena (owning): each visit opens a scope so its temporaries plus the attention
    // op's scratch are reclaimed per visit. Sized for one visit's temporaries at max_context.
    WorkspaceArena workspace_;
    DeviceBuffer kv_table_rows_;

    // The cache view over the buffers (rebuilt when the cache is reallocated).
    PagedKVLayerView cache_view_;
    PagedKVBatchLayerView batch_view_;
    // The single KV table row (batch size 1, row 0): the [B] tensor the attention op reads.
    Tensor kv_table_rows_tensor_;

    // The last forward's logits (FP32 [vocab_size, T]), valid until the next forward.
    DeviceBuffer logits_;
};

} // namespace ninfer::models::nanbeige
