#pragma once

// Written for NInfer-3090.
//
// What the Program (program.h) needs of a model's forward pass. BatchedForward is the general form: the forward
// holds the state of `slots()` sequences at once (one per lane), and one call runs rows of tokens, each row a
// contiguous run of one slot's sequence from that slot's next position, returning each row's last FP32 logits. It
// saves and restores a slot's state at a position so a later prompt that shares a prefix skips it. NemoChonk's
// models/nemochonk/execution/forward.h implements it with one slot per lane.
//
// SequenceForward is the single-sequence form (the execution/forward.h of DeepSeek-V4.1-Flash and of Nanbeige); the
// Program serves it as a one-slot BatchedForward (SingleSequenceForward, program_device.cpp). Each keeps its own
// state in a checkpoint.

#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

namespace ninfer::models::lane_program {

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

// One row of a BatchedForward call: `tokens` of slot `slot`'s sequence at positions start .. start + size - 1.
struct ForwardRow {
    std::int32_t slot  = 0;
    std::int32_t start = 0;
    std::span<const std::int32_t> tokens;
};

class BatchedForward {
public:
    virtual ~BatchedForward() = default;

    // The sequences the forward holds at once (the Program's lanes).
    [[nodiscard]] virtual std::int32_t slots() const noexcept = 0;
    // Runs the rows (distinct slots, at most slots() of them, together at most the forward's widest call of
    // tokens) and returns FP32 logits [vocab, rows.size()]: column r is row r's last position's (valid until the
    // next call). Each row's start must equal its slot's position(), or be 0 (a new sequence in that slot). The
    // work may still be running on the forward's stream when it returns. A call that throws leaves every row's
    // slot with no valid position.
    virtual const Tensor& run(std::span<const ForwardRow> rows) = 0;
    // Copies the first `domain` values of each of the last call's first `columns` logit columns to `host` (column c
    // at host + c * domain) and waits for the forward's stream.
    virtual void read_logits(std::size_t columns, std::uint32_t domain, float* host) = 0;
    // Waits for the forward's queued work; throws on a device fault.
    virtual void synchronize() = 0;
    // The number of tokens of slot `slot`'s sequence the state holds: the `start` its next row continues from
    // (-1 after a failed call).
    [[nodiscard]] virtual std::int32_t position(std::int32_t slot) const noexcept = 0;
    // Saves slot `slot`'s state at its position() into `into` (stream-ordered; reuses its storage once allocated).
    // Throws when the device has no room for the copy.
    virtual void capture(std::int32_t slot, ForwardCheckpoint& into) = 0;
    // Returns slot `slot`'s sequence to the captured position. The checkpoint must have been captured from the same
    // slot, and the caller guarantees the slot's tokens before that position are the ones run when it was captured.
    virtual void restore(std::int32_t slot, const ForwardCheckpoint& from) = 0;
    // Device memory the forward holds (its state and workspace).
    [[nodiscard]] virtual std::size_t device_bytes() const noexcept = 0;
    // Device memory one capture() allocates (what the memory plan reserves per checkpoint).
    [[nodiscard]] virtual std::size_t checkpoint_bytes() const noexcept { return 0; }

    // Speculative decoding. Drafts come from the model's own draft layer (draft(): NemoChonk's MTP) or from the
    // Program's n-gram copies, which need only verify() and keep(). A forward without them keeps the defaults:
    // max_drafts() 0, and the rest refused.
    //
    // The most drafts a verify row carries after its first token (0: no verify calls).
    [[nodiscard]] virtual std::uint32_t max_drafts() const noexcept { return 0; }
    // For each slot in `slots`, `depth` (1 .. max_drafts()) drafts of the tokens after `next[i]`, the token its next
    // row starts with: out[i * depth + k], and the draft layer's probability of each when `probability` is given (the
    // same layout). Waits for the result.
    virtual void draft(std::span<const std::int32_t>, std::span<const std::int32_t>, std::int32_t, std::int32_t*, float* /*probability*/ = nullptr) {
        refuse_drafts();
    }
    // Runs rows as run() does (each 1 .. max_drafts() + 1 tokens) and returns every column's logits [vocab, columns]
    // in call order, so read_logits() of the total reads them all. Until keep(), each row's slot stands after its
    // whole row.
    virtual const Tensor& verify(std::span<const ForwardRow>) { refuse_drafts(); }
    // Slot `slot` keeps the first `kept` (1 .. its row's length) columns of its row in the last verify call, as if
    // the call had run only those.
    virtual void keep(std::int32_t, std::int32_t) { refuse_drafts(); }
    // How many calls so far were a shape's first ones, slower than its later calls (a CUDA graph being captured): their
    // times say nothing about what the shape costs.
    [[nodiscard]] virtual std::uint64_t warmup_calls() const noexcept { return 0; }

private:
    [[noreturn]] static void refuse_drafts() { throw std::logic_error("this forward does not draft or verify"); }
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

    // Optional, as in BatchedForward: the most drafts a verify call carries after its first token, the call itself
    // (every position's logits [vocab, size], run() otherwise), and the cut back to its first `kept` tokens.
    [[nodiscard]] virtual std::uint32_t max_drafts() const noexcept { return 0; }
    virtual const Tensor& verify(std::span<const std::int32_t>, std::int32_t /*start*/) { refuse_verify(); }
    virtual void keep(std::int32_t /*kept*/) { refuse_verify(); }

private:
    [[noreturn]] static void refuse_verify() { throw std::logic_error("this forward does not verify drafts"); }
};

} // namespace ninfer::models::lane_program
