#pragma once

// The NVMe tier of the Qwen3.8-Flash-Next context cache (docs/maintainer/flash-next-context-cache.md,
// "Storage tiers"): every checkpoint slab is an offset in a scratch file on local disk, and an
// optional pinned RAM cache of frames holds recent slabs in front of it.
//
// A capture copies into RAM frames and a writer thread writes them to the file at once (write-through:
// a frame is evictable as soon as its write lands, so RAM never holds the only copy for long); with
// no frames, or a capture larger than half of them, it goes through a pinned bounce buffer straight to
// the file. A restore gathers the slabs RAM holds from their frames and reads the rest from the file
// through the bounce buffer, two halves in turn, so one half's reads overlap the other's copy to the
// device. A slab whose write failed (a full disk) keeps its frame, so its bytes stay correct; a
// capture or import whose own write fails throws, and the caller drops it (a cache miss).
//
// A capture larger than the frames can take is drained instead (write_async): a drain thread reads
// the device bytes on a stream of its own, through a bounce buffer of its own, and writes them to the
// file while the request goes on. The disk is far slower than the GPU (a 260K-token checkpoint is
// 3.1 GB; a QLC drive past its cache writes 40 to 400 MB/s), so a capture that waited for its write
// held its request, and every other, for 8 to 77 s. Every later copy, read or write of a slab still
// draining waits for it; a drain whose write fails leaves its slabs unreadable (a read throws, which
// the caller turns into a miss) until they are written again.

#include "core/scratch_file.h"
#include "models/qwen4_exp/program/context_cache.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::models::qwen4_exp {

// The transfers of the tier's backing file (a ScratchFile; tests substitute failures).
class TierFile {
public:
    using Request = ScratchFile::Request;
    virtual ~TierFile()                                  = default;
    virtual void read(std::span<const Request> requests)  = 0;
    virtual void write(std::span<const Request> requests) = 0;
};

// A ScratchFile of `bytes` at `path` (created; removed when closed or the process ends).
[[nodiscard]] std::unique_ptr<TierFile> open_scratch_tier_file(const std::filesystem::path& path, std::uint64_t bytes);

class NvmeTier final : public CheckpointTier {
public:
    struct Options {
        std::uint32_t slabs     = 0; // the file holds slabs * slab_bytes
        std::size_t slab_bytes  = 0; // a multiple of ScratchFile::kAlignment
        std::uint32_t frames    = 0; // pinned RAM frames (one slab each); 0: none
        std::uint32_t bounce_slabs = 0; // slabs per half of the pinned bounce buffer (at least 1)
        std::uint32_t drain_slabs  = 0; // slabs per half of the drain's own bounce buffer (0: bounce_slabs)
    };

    struct Stats {
        std::uint64_t slabs_written    = 0; // to the file
        std::uint64_t slabs_read       = 0; // from the file (restores and exports)
        std::uint64_t slabs_from_ram   = 0; // restored from a frame
        std::uint64_t write_failures   = 0; // frame writes that failed (the frame stays resident)
        std::uint32_t frames           = 0;
        std::uint32_t cached           = 0; // frames holding a slab
        std::uint32_t dirty            = 0; // waiting for or in their write
        std::uint32_t stuck            = 0; // whose write failed
    };

    // Throws when the pinned memory cannot be allocated.
    NvmeTier(Options options, std::shared_ptr<TierFile> file);
    ~NvmeTier() override;
    NvmeTier(const NvmeTier&)            = delete;
    NvmeTier& operator=(const NvmeTier&) = delete;

    [[nodiscard]] std::uint32_t slabs() const noexcept override { return options_.slabs; }
    [[nodiscard]] std::size_t slab_bytes() const noexcept override { return options_.slab_bytes; }
    void copy(std::span<const SlabCopy> copies, bool to_tier, cudaStream_t stream) override;
    void read(std::span<const std::uint32_t> slabs, std::span<std::byte> bytes) override;
    void write(std::span<const std::uint32_t> slabs, std::span<const std::byte> bytes) override;
    void discard(std::uint32_t slab) noexcept override;

    [[nodiscard]] Stats stats() const;
    // Waits until no frame is waiting for or in its write, and no drain is queued or running.
    void flush();

    // Whether a capture of `slabs` slabs goes through the RAM frames (copy() returns once the bytes
    // are in RAM); a larger one is written to the file before copy() returns, unless it is drained.
    [[nodiscard]] bool framed(std::size_t slabs) const noexcept { return !frames_.empty() && slabs <= frames_.size() / 2; }
    // Device -> slabs in the background: the copies are read on the drain's stream once the work
    // `after` holds now is done, and written to the file by the drain thread; returns at once with a
    // ticket (drains finish in ticket order). The device bytes must not change until drained(ticket).
    // Throws (nothing queued) when the drain cannot be set up.
    std::uint64_t write_async(std::span<const SlabCopy> copies, cudaStream_t after);
    [[nodiscard]] bool drained(std::uint64_t ticket) const;
    void wait_drained(std::uint64_t ticket);
    // Bytes queued or being drained.
    [[nodiscard]] std::uint64_t draining_bytes() const;
    // The writes a large capture adds (its frames from copy_to_frames_now, and its drains) are held while
    // the tier is quiet (a request is running: its prefill and decode read n-gram rows from the same disk,
    // which a QLC drive serves far slower beside writes) and while a restore reads the file. A write
    // something waits for (a frame, a drained slab, a flush) goes ahead anyway. Every other capture's
    // frames are written at once, as before.
    void set_quiet(bool quiet);
    // Device -> slabs straight to the file through the bounce halves, now (the capture waits for the disk).
    void copy_direct(std::span<const SlabCopy> copies, cudaStream_t stream);
    [[nodiscard]] std::uint32_t frame_count() const noexcept { return static_cast<std::uint32_t>(frames_.size()); }
    // Frames a capture can take now without waiting for the writer (free or clean).
    [[nodiscard]] std::uint32_t frames_ready() const;
    // Device -> slabs through RAM frames, only if every slab the copies touch gets a frame now (none
    // waits for the writer or a drain); the frames are then written through as copy()'s are. False,
    // with nothing changed, otherwise. Synchronizes `stream`.
    bool copy_to_frames_now(std::span<const SlabCopy> copies, cudaStream_t stream);
    // Whether a drain still writes one of `slabs` (a copy, read or write of them would wait for it).
    [[nodiscard]] bool draining(std::span<const std::uint32_t> slabs) const;

private:
    enum class State : std::uint8_t { Free, Filling, Dirty, Writing, Clean, Stuck };
    struct Frame {
        std::uint32_t slab = 0;
        State state        = State::Free;
        std::uint64_t generation = 0;
        bool free_after_write    = false;
        std::list<std::uint32_t>::iterator lru; // valid while Clean
    };
    struct Pinned {
        void* p           = nullptr;
        std::size_t bytes = 0;
    };

    std::byte* frame(std::uint32_t f) const noexcept;
    std::byte* half(std::uint32_t h) const noexcept;
    // Under mutex_: a frame for `slab` (its own, a free one, or the least recently used clean one;
    // waits for the writer when every frame is dirty), or -1 when none can be had (every frame
    // stuck), or when `wait` is false and none is free or clean.
    std::int64_t acquire(std::unique_lock<std::mutex>& lock, std::uint32_t slab, bool wait);
    void make_clean(std::uint32_t f);
    void release_frame(std::uint32_t f);
    // Under mutex_: waits until none of `slabs` is being written and drops their frames.
    void forget(std::unique_lock<std::mutex>& lock, std::span<const std::uint32_t> slabs);
    // `paced`: a background gather beside the rounds (gather_copies_paced), which an unpaced one stalls.
    void gather(std::vector<GatherCopy>& copies, Pinned& descriptors, cudaStream_t stream, bool paced = false);
    // The file requests that move sorted `slabs` from/to a bounce half (consecutive slabs are
    // consecutive in the half and in the file).
    std::vector<TierFile::Request> half_requests(std::span<const std::uint32_t> slabs, std::uint32_t h) const;
    void direct_capture(std::span<const SlabCopy> copies, std::span<const std::uint32_t> slabs, cudaStream_t stream);
    void writer_loop() noexcept;
    // Under mutex_: waits until none of `slabs` is queued for or in a drain.
    void wait_undrained(std::unique_lock<std::mutex>& lock, std::span<const std::uint32_t> slabs);
    // Under mutex_: throws when one of `slabs` lost its bytes to a failed drain.
    void check_readable(std::span<const std::uint32_t> slabs) const;
    void drain_loop() noexcept;
    // Under mutex_: waits on progress_ as a thread that needs the writes (they go ahead while quiet).
    void wait_urgent(std::unique_lock<std::mutex>& lock);
    // Background writes go ahead unless the tier is quiet or a restore is reading the file, or when
    // something waits for them.
    [[nodiscard]] bool may_write() const noexcept { return stop_ || urgent_ != 0 || (!quiet_ && reading_ == 0); }
    // A restore or host read of the file in progress: the background writes pause for it (RAII).
    struct Reading {
        NvmeTier& tier;
        explicit Reading(NvmeTier& t);
        ~Reading();
    };
    // The drain between its batches: waits while the tier is quiet and nothing needs the writes.
    void drain_gate();
    void drain(const std::vector<SlabCopy>& copies, const std::vector<std::uint32_t>& slabs, cudaEvent_t ready);

    Options options_;
    std::shared_ptr<TierFile> file_;
    Pinned frames_memory_, bounce_;
    Pinned descriptors_[3]; // frames, bounce half 0, bounce half 1
    cudaEvent_t half_done_[2] = {nullptr, nullptr};

    mutable std::mutex mutex_;
    std::condition_variable wake_, progress_;
    std::vector<std::int64_t> frame_of_; // per slab: its frame, -1 when only on disk
    std::vector<Frame> frames_;
    std::vector<std::uint32_t> free_frames_;
    std::list<std::uint32_t> clean_;                                      // least recently used first
    std::deque<std::pair<std::uint32_t, std::uint64_t>> queue_;             // frames to write
    std::deque<std::pair<std::uint32_t, std::uint64_t>> bulk_queue_;        // copy_to_frames_now's, held like drains
    std::vector<std::uint32_t> writing_;                                  // slabs being written
    Stats stats_;
    bool stop_ = false;
    std::thread writer_;

    // The drains (write_async): their queue, the slabs they hold, and their own stream, bounce
    // halves, descriptors and events, so a drain never waits behind a restore or the compute stream.
    struct Drain {
        std::uint64_t ticket = 0;
        std::vector<SlabCopy> copies;
        std::vector<std::uint32_t> slabs; // ascending
        cudaEvent_t ready = nullptr;      // the work the copies must follow
    };
    std::deque<Drain> drains_;
    std::vector<std::uint16_t> draining_;   // per slab: drains queued or running that write it
    std::vector<std::uint8_t> unreadable_;  // per slab: its last drain failed
    std::uint64_t next_ticket_ = 1, drained_through_ = 0, draining_slabs_ = 0;
    int device_ = 0;
    cudaStream_t drain_stream_ = nullptr;
    Pinned drain_bounce_;
    Pinned drain_descriptors_[2];
    cudaEvent_t drain_half_[2] = {nullptr, nullptr};
    std::condition_variable drain_wake_;
    bool quiet_            = false;
    std::uint32_t reading_ = 0; // restores and host reads reading the file now
    std::uint32_t urgent_  = 0; // threads waiting for writes
    std::thread drainer_;
};

} // namespace ninfer::models::qwen4_exp
