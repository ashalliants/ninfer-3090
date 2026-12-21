#pragma once

// Written for NInfer-3090.
//
// What the single-lane Program (program.h) needs of a model's forward pass: run a chunk of one sequence's tokens
// from its next position and return the last position's FP32 logits, and save and restore the sequence's state at
// a position so a later prompt that shares a prefix skips it. DeepSeek-V4.1-Flash's execution/forward.h and
// NemoChonk's models/nemochonk/execution/forward.h implement it; each keeps its own state in a checkpoint.

#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>

namespace ninfer::models::dsv4 {

// The state of a sequence at one position. It belongs to the forward that captured it and is valid for as long as
// the sequence's tokens before its position are unchanged and no call has run from an earlier position (the
// Program tracks that; a forward only checks that the checkpoint is its own).
class ForwardCheckpoint {
public:
    // What a forward saves: each forward derives its own and finds it again with state_as().
    struct State {
        virtual ~State() = default;
        [[nodiscard]] virtual std::size_t device_bytes() const noexcept = 0;
        std::int32_t position = 0;       // the number of tokens of the sequence the state covers
        const void* owner     = nullptr; // the forward that captured it
    };

    ForwardCheckpoint() noexcept                               = default;
    ~ForwardCheckpoint()                                       = default;
    ForwardCheckpoint(ForwardCheckpoint&&) noexcept            = default;
    ForwardCheckpoint& operator=(ForwardCheckpoint&&) noexcept = default;
    ForwardCheckpoint(const ForwardCheckpoint&)                = delete;
    ForwardCheckpoint& operator=(const ForwardCheckpoint&)     = delete;

    // The number of tokens of the sequence the state covers (0 when nothing was captured).
    [[nodiscard]] std::int32_t position() const noexcept { return state_ ? state_->position : 0; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return state_ ? state_->device_bytes() : 0; }

    // For the forward that captures into or restores from it: its own state, or null (empty, or another kind).
    template <class T>
    [[nodiscard]] T* state_as() noexcept {
        return dynamic_cast<T*>(state_.get());
    }
    template <class T>
    [[nodiscard]] const T* state_as() const noexcept {
        return dynamic_cast<const T*>(state_.get());
    }
    void reset(std::unique_ptr<State> state) noexcept { state_ = std::move(state); }

private:
    std::unique_ptr<State> state_;
};

class SequenceForward {
public:
    virtual ~SequenceForward() = default;

    // Runs `tokens` at positions start .. start + size - 1 and returns the last position's FP32 logits [vocab, 1]
    // (valid until the next call). start must equal the number of tokens already run, or be 0 (a new sequence).
    // The work may still be running on the forward's stream when it returns.
    virtual const Tensor& run(std::span<const std::int32_t> tokens, std::int32_t start) = 0;
    // The number of tokens of the current sequence the state holds: the `start` the next call continues from.
    [[nodiscard]] virtual std::int32_t position() const noexcept = 0;
    // Saves the state at position() into `into` (stream-ordered; reuses its storage once allocated). Throws when
    // the device has no room for the copy.
    virtual void capture(ForwardCheckpoint& into) = 0;
    // Returns the sequence to the captured position: the next call continues from `from.position()`. The caller
    // guarantees the tokens before that position are the ones that were run when it was captured.
    virtual void restore(const ForwardCheckpoint& from) = 0;
    // Device memory the forward holds (its state and workspace).
    [[nodiscard]] virtual std::size_t device_bytes() const noexcept = 0;
};

} // namespace ninfer::models::dsv4
