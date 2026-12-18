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
#include "models/nanbeige/model.h"
#include "ninfer/types.h"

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
    // Per-visit KV cache storage (engine --kv-dtype): BF16, or Int8Group64 (NB-016: half the
    // KV bytes/token at D128). Kernels dequantize on read.
    KvCacheStorage kv_storage = KvCacheStorage::BFloat16;
    // DFlash2 drafter taps (NB-017): visit indices whose post-visit hidden states (FP32,
    // [hidden, max_chunk] per tap) the last run wrote, in order. Empty disables tap capture.
    std::vector<std::uint32_t> drafter_tap_visits;
};

// The state of a sequence at one position, on the device: a copy of every visit's KV cache (44 caches,
// sized from max_context) plus the sequence position. It belongs to the Forward that captured it and is
// valid for as long as the sequence's tokens before its position are unchanged and no call has run from
// an earlier position (the caller tracks that; Forward only checks the position it restores to).
class ForwardCheckpoint {
public:
    ForwardCheckpoint() noexcept;
    ~ForwardCheckpoint();
    ForwardCheckpoint(ForwardCheckpoint&&) noexcept;
    ForwardCheckpoint& operator=(ForwardCheckpoint&&) noexcept;
    ForwardCheckpoint(const ForwardCheckpoint&)            = delete;
    ForwardCheckpoint& operator=(const ForwardCheckpoint&) = delete;

    // The number of tokens of the sequence the state covers (0 when nothing was captured).
    [[nodiscard]] std::int32_t position() const noexcept;
    // Device bytes the state occupies (0 when nothing was captured).
    [[nodiscard]] std::size_t device_bytes() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    friend class Forward;
};

class Forward {
public:
    // `model` must outlive the Forward. Binds every visit's cache views once.
    Forward(const Model& model, ForwardOptions options, cudaStream_t stream);
    ~Forward();
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    // Runs `tokens` at positions start .. start + size - 1 and returns the last position's FP32 logits
    // [vocab, 1] (valid until the next call). start must equal the number of tokens already run, or be
    // 0.
    const Tensor& run(std::span<const std::int32_t> tokens, std::int32_t start);

    // The widest all-positions run: the multi-logits buffer holds this many columns.
    static constexpr std::int32_t kMaxMultiLogitsColumns = 64;

    // Like run(), but returns FP32 logits [vocab, T] for EVERY position (column t is the
    // distribution after the token at start + t). For speculative verification. Never graphed.
    // Throws when T exceeds kMaxMultiLogitsColumns.
    [[nodiscard]] const Tensor& run_all_logits(std::span<const std::int32_t> tokens, std::int32_t start);

    // Moves the sequence frontier back to `position` (0 <= position <= position()) without copying
    // KV state: rows at or after it are dead and the next run overwrites them before reading
    // (valid-columns bounds reads to the run's own extent). Checkpoints captured at later
    // positions are invalidated by this; dropping them is the caller's job.
    void rewind_to(std::int32_t position);

    // The number of tokens of the current sequence the state holds: the `start` the next call continues
    // from.
    // DFlash2 taps written by the last run: FP32 [hidden, run-width] views, one per
    // ForwardOptions.drafter_tap_visits entry, in order. Empty when taps are disabled.
    [[nodiscard]] KvCacheStorage kv_storage() const noexcept;
    [[nodiscard]] const std::vector<Tensor>& drafter_taps() const noexcept;
    [[nodiscard]] std::int32_t drafter_tap_width() const noexcept;
    [[nodiscard]] std::int32_t position() const noexcept;

    // Saves the state at position() into `into` (stream-ordered; reuses its storage once allocated).
    // Throws when the device has no room for the copy.
    void capture(ForwardCheckpoint& into);

    // Returns the sequence to the captured position: the next call continues from `from.position()`.
    // The caller guarantees the tokens before that position are the ones that were run when it was
    // captured.
    void restore(const ForwardCheckpoint& from);

    // The last call's logits, FP32 [vocab, 1].
    [[nodiscard]] const Tensor& logits() const noexcept;

    // The device bytes the forward holds (per-visit KV caches, hidden/logits buffers, workspace).
    [[nodiscard]] std::size_t device_bytes() const noexcept;

private:
    [[nodiscard]] const Tensor& run_impl(std::span<const std::int32_t> tokens, std::int32_t start, bool all_logits);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::nanbeige
