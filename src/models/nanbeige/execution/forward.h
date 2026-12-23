#pragma once

// Written for NInfer-3090. Nanbeige's forward, in order (docs/maintainer, "Forward, in order"): one
// sequence through `num_layer_visits` layer visits. Each visit runs the layer's dense attention (RoPE
// GQA, no q/k/v norm, no gate) then the dense SiLU (SwiGLU) MLP, with post-norm; the final norm runs at
// the end of each pass (unless skipped).
//
// This is the incremental, position-aware forward. A call runs a chunk of tokens (any length in [1,
// max_chunk]) at absolute positions start .. start + T - 1 and returns the last position's logits. The
// sequence's KV state (one paged cache per visit, 44 total) is carried across calls, so a full prefill
// can be issued as chunks and continued with one-token decode steps. The one-shot TextProgram remains
// the numerical oracle: both run the identical op chain, and an incremental run over a sequence must
// match the one-shot run over the same sequence.
//
//   h = embed(tokens);  per visit v:  attn = gqa(rope(q,k,v));  h += attn @ o;  h += mlp(rmsnorm(h))
//   logits = head(h)[last position]

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/lane_program/sequence_forward.h"
#include "models/nanbeige/model.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::nanbeige {

// The sequence limits that size the per-visit KV caches and the workspace.
struct ForwardLimits {
    std::uint32_t max_context = 0; // positions per sequence (sizes the per-visit KV caches)
    std::uint32_t max_chunk = 0;   // the most tokens of one call
};

struct ForwardOptions {
    ForwardLimits limits;
};

class Forward final : public lane_program::SequenceForward {
public:
    // `model` must outlive the Forward. Binds every visit's cache views once.
    Forward(const Model& model, ForwardOptions options, cudaStream_t stream);
    ~Forward() override;
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    // Runs `tokens` at positions start .. start + size - 1 and returns the last position's FP32 logits
    // [vocab, 1] (valid until the next call). start must equal the number of tokens already run, or be
    // 0.
    const Tensor& run(std::span<const std::int32_t> tokens, std::int32_t start) override;

    // The widest verify call: the buffer of its logits holds this many columns.
    static constexpr std::int32_t kMaxVerifyColumns = 64;

    [[nodiscard]] std::uint32_t max_drafts() const noexcept override;

    // Like run(), but returns the FP32 logits [vocab, T] of EVERY position (column t is the distribution
    // after the token at start + t). Never graphed.
    const Tensor& verify(std::span<const std::int32_t> tokens, std::int32_t start) override;

    // Moves the frontier back to the last verify call's first `kept` tokens without copying KV state: the
    // rows after it are dead and the next run overwrites them before reading.
    void keep(std::int32_t kept) override;

    // The number of tokens of the current sequence the state holds: the `start` the next call continues
    // from.
    [[nodiscard]] std::int32_t position() const noexcept override;

    // A copy of every visit's KV cache (44 caches, sized from max_context) into `into` (stream-ordered; reuses
    // its storage once allocated). Throws when the device has no room for the copy.
    void capture(lane_program::ForwardCheckpoint& into) override;

    // Returns the sequence to the captured position: the next call continues from `from.position()`.
    // The caller guarantees the tokens before that position are the ones that were run when it was
    // captured.
    void restore(const lane_program::ForwardCheckpoint& from) override;

    // The last call's logits, FP32 [vocab, 1].
    [[nodiscard]] const Tensor& logits() const noexcept;

    // The device bytes the forward holds (per-visit KV caches, hidden/logits buffers, workspace,
    // plus a decode-graph allowance when graphs are enabled).
    [[nodiscard]] std::size_t device_bytes() const noexcept override;

private:
    [[nodiscard]] const Tensor& run_impl(std::span<const std::int32_t> tokens, std::int32_t start, bool all_logits);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::nanbeige
