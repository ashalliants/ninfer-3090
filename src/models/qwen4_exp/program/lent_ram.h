#pragma once

// RAM its owner has allocated but is not using yet, lent to a borrower that can do without it at any moment.
//
// Partial RAM residency pins a slot for every expert a long context or a wide prefill may push out of VRAM
// (10.5 GiB for Qwen4-35B-A3B at a 524,288-token context), and in ordinary serving nearly all of those slots
// stay empty. The n-gram volume keeps table blocks in them (NgramVolume::borrow), which serves a cold prompt's
// rows from RAM instead of the drive without the RAM ledger having to find that room twice.
//
// The protocol, one LentRam per region:
// - the owner calls take(end) before it writes below `end`; from then on bytes [0, end) are its own again,
//   for good (`taken` only grows);
// - the borrower writes into the region only while it holds `writing`, after checking lent() under it;
// - the borrower reads without a lock: it copies, then checks lent() again, and discards the copy when the
//   bytes were taken meanwhile. take() stores `taken` before the owner's write begins, so a copy whose check
//   still passes was complete before that write.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace ninfer::models::qwen4_exp {

struct LentRam {
    std::byte* base     = nullptr;
    std::uint64_t bytes = 0;
    // Bytes [0, taken) belong to the owner again.
    std::atomic<std::uint64_t> taken{0};
    // Held by the borrower while it writes into the region, and by take() while it moves `taken`.
    std::mutex writing;

    LentRam(std::byte* base_, std::uint64_t bytes_, std::uint64_t taken_) : base(base_), bytes(bytes_), taken(taken_) {}

    // The owner is about to use bytes [0, end). Waits for a borrower's write in flight (one chunk).
    void take(std::uint64_t end) {
        if (end <= taken.load(std::memory_order_relaxed)) { return; } // the owner alone moves it
        const std::lock_guard lock(writing);
        taken.store(end); // seq_cst: ordered against the borrower's check after its copy
    }
    // Whether the bytes from `at` up are still the borrower's.
    [[nodiscard]] bool lent(const std::byte* at) const noexcept { return at >= base + taken.load(); }
};

} // namespace ninfer::models::qwen4_exp
