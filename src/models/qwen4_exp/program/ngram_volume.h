#pragma once

// Adapted from Infernix a3edb450 src/models/qwen4_exp/program/ngram_volume.h (Apache-2.0).
// Modified for NInfer-3090: version 2 volumes of GGML block rows (the header names the row format,
// tools/artifact/ngram_volume.py); an optional keep-alive read, after Strata's PLE reader
// (src/ngram/ple_reader.cpp, MIT), which Infernix lacks; NInfer's namespace.
//
// The PLE n-gram table volume written by the converter: a 4 KiB header, then rows of `row_bytes`,
// `rows_per_block` per 4 KiB block, never straddling a block. Rows are read with unbuffered I/O so
// the 29 GB table never fills the page cache. A direct-mapped host cache keeps recently read rows;
// one call's missing rows are read once per distinct block, up to 64 blocks in flight through a
// fixed ring, so their latency overlaps and the memory stays bounded. A call with many distinct
// blocks (a prefill chunk) splits them over kReadThreads threads with a kParallelInFlight-block
// ring each. The volume must not be mapped (core/read_only_file.h).
//
// --ngram-ram-mib (hold_in_ram): a prefix of the volume's blocks is also held in pageable RAM,
// loaded by a background thread in large sequential reads that pause while read_rows reads; a row
// in a loaded block is copied from RAM, never read. Rows hash uniformly over the blocks, so holding
// a fraction f of them serves about f of a cold prompt's rows.
//
// borrow: the blocks after that prefix load into RAM another owner lends (lent_ram.h: the expert RAM slots no
// expert has used yet), and serve rows the same way until the owner takes a region's bytes back.

#include "core/read_only_file.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/program/lent_ram.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <new>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::models::qwen4_exp {

class NgramVolume {
public:
    // Validates the header against the artifact's table geometry, row format and volume id.
    NgramVolume(const std::filesystem::path& path, const NgramTableConfig& table);
    ~NgramVolume();
    NgramVolume(const NgramVolume&)            = delete;
    NgramVolume& operator=(const NgramVolume&) = delete;

    [[nodiscard]] const NgramTableConfig& table() const noexcept { return table_; }

    // Copies each row's bytes to out[i * row_bytes, (i + 1) * row_bytes). Not reentrant: one caller.
    void read_rows(std::span<const std::uint32_t> rows, std::span<std::byte> out) const;

    // Whether every row is in the host cache, so read_rows would read nothing from the volume.
    [[nodiscard]] bool cached(std::span<const std::uint32_t> rows) const noexcept;

    // How many of the rows read_rows would have to read from the volume now: neither in the host cache nor in a
    // RAM-held block. An estimate (several may share a block; a prefetch in flight may be filling the cache).
    [[nodiscard]] std::size_t uncached(std::span<const std::uint32_t> rows) const noexcept;
    // Blocks a second the volume has served read_rows so far (wall time of its reads); 100,000 until 20,000 were read.
    [[nodiscard]] double read_rate() const noexcept;

    // Whether any read_rows call so far had to fall back to reading its missing blocks one at a
    // time (Linux: kernel AIO unavailable; forfeits the in-flight ring's overlap and leaves every
    // call's full read latency serialized). A caller checks this once, not per call, to warn.
    [[nodiscard]] bool used_serial_fallback() const noexcept { return file_.serial_fallback_calls() != 0; }

    // Keeps the drive awake while the volume is in use: as long as rows were asked for within the
    // last `window`, one 4 KiB block (a different one each time, so the device really reads) is read
    // whenever `period` has passed without a volume read. An idle SSD may enter a power state whose
    // exit stalls the next read for tens of milliseconds. A zero period turns it off (the default).
    // A failed keep-alive read turns the keep-alive off, never the volume.
    void set_keepalive(std::chrono::milliseconds period, std::chrono::milliseconds window);

    // Holds the first ram_bytes(table, bytes) bytes of the volume's blocks in RAM, loading them on a
    // background thread (pausing while read_rows reads). Once per volume; 0 does nothing. A failed
    // load read stops the loading: the blocks loaded so far still serve, the rest read from disk.
    void hold_in_ram(std::uint64_t bytes);
    // Whole blocks of the volume, at most all of them.
    [[nodiscard]] static std::uint64_t ram_bytes(const NgramTableConfig& table, std::uint64_t bytes) noexcept {
        return std::min<std::uint64_t>(bytes / table.block_bytes, table.blocks) * table.block_bytes;
    }
    // Keeps up to `blocks` of the blocks after hold_in_ram's prefix in the lent regions, in the regions' order,
    // loading them on the same background thread; a region's blocks stop serving as its owner takes them back.
    // Once per volume, after hold_in_ram (which may have held nothing). Returns the blocks placed.
    std::uint64_t borrow(std::span<LentRam* const> regions, std::uint64_t blocks);
    // Stops the background loading and every use of the lent regions: call before their owner frees them.
    void return_borrowed();
    // Blocks serving from RAM now (hold_in_ram's loaded so far, and the borrowed ones loaded and not taken
    // back), and how many hold_in_ram and borrow placed.
    [[nodiscard]] std::uint64_t ram_blocks_loaded() const noexcept;
    [[nodiscard]] std::uint64_t ram_blocks_wanted() const noexcept { return ram_wanted_ + lent_blocks_; }

    // Row traffic since the volume was opened: rows requested, rows served by the host cache, 4 KiB
    // blocks read for rows, the wall time of the calls' volume reads, and keep-alive reads.
    struct Counters {
        // ram: rows copied from the RAM-held blocks (hold_in_ram).
        std::uint64_t rows = 0, hits = 0, reads = 0, read_ns = 0, keepalive_reads = 0, ram = 0;
    };
    [[nodiscard]] Counters counters() const noexcept;

    // Bytes of the host row cache a volume of this geometry allocates.
    [[nodiscard]] static std::uint64_t cache_bytes(const NgramTableConfig& table) noexcept {
        return (std::uint64_t{1} << cache_bits()) * table.row_bytes;
    }

private:
    // log2 of the host row cache's slots: 20 (2^20 rows, ~94 MB with 90-byte rows) unless NINFER_NGRAM_CACHE_BITS
    // (16..28) says otherwise. The cache is direct-mapped and keyed by row, so unlike the RAM-held prefix it keeps
    // what the traffic actually reads: 2^26 slots of Qwen4's 136-byte rows are 8.5 GiB.
    [[nodiscard]] static unsigned cache_bits() noexcept;
    static constexpr std::size_t kInFlight           = 64; // blocks read at once (one thread)
    static constexpr std::size_t kReadThreads        = 8;  // threads of a large call
    static constexpr std::size_t kParallelInFlight   = 16; // blocks in flight per thread of a large call
    static constexpr std::size_t kParallelBlocks     = 512; // distinct blocks that make a call large

    // The direct-mapped cache slot of a row.
    static std::size_t slot_of(std::uint32_t row) noexcept {
        return static_cast<std::size_t>((row * 2654435761U) >> (32U - cache_bits()));
    }
    void keepalive_loop();
    void ram_loader();
    void load_held();
    void load_borrowed();
    // Whether the loader should wait (a read_rows call is reading) or stop; sleeps a little when it waits.
    [[nodiscard]] bool loader_paused() const;
    static std::int64_t now_ns() noexcept;

    ReadOnlyFile file_;
    NgramTableConfig table_;
    mutable std::vector<std::byte> ring_storage_; // kInFlight blocks, 4 KiB-aligned at ring_
    mutable std::byte* ring_ = nullptr;
    mutable std::vector<std::byte> parallel_storage_; // kReadThreads rings of kParallelInFlight blocks
    mutable std::byte* parallel_ring_ = nullptr;
    mutable std::vector<std::uint32_t> tags_; // row id per cache slot, UINT32_MAX when empty
    mutable std::vector<std::byte> cache_;    // row bytes per slot
    // One call's misses as (block << 32 | output index), sorted so each block's rows are adjacent;
    // the distinct blocks' offsets and where each block's misses begin.
    mutable std::vector<std::uint64_t> misses_;
    mutable std::vector<std::uint64_t> offsets_;
    mutable std::vector<std::size_t> first_miss_;
    mutable Counters counters_;

    // hold_in_ram: the RAM-held blocks [0, ram_wanted_), loaded up to ram_loaded_ (release-stored
    // after each chunk). The loader waits while reading_ is set (a read_rows call is reading).
    struct AlignedFree {
        void operator()(std::byte* p) const noexcept { ::operator delete[](p, std::align_val_t{4096}); }
    };
    std::unique_ptr<std::byte[], AlignedFree> ram_;
    std::uint64_t ram_wanted_ = 0;
    std::atomic<std::uint64_t> ram_loaded_{0};
    mutable std::atomic<bool> reading_{false};
    std::atomic<bool> ram_stop_{false};
    std::thread ram_thread_;
    std::mutex ram_mutex_;     // ram_running_, borrowed_
    bool ram_running_ = false; // the loader thread has work or is looking for it
    bool borrowed_    = false; // borrow() published lent_

    // borrow: blocks [ram_wanted_, ram_wanted_ + lent_blocks_) in the lent regions, kLentChunkBlocks-block
    // chunks each inside one region, loaded in order up to lent_loaded_ (blocks). A chunk serves while its
    // first byte is still lent; one whose region was taken back before its turn is skipped, not loaded.
    static constexpr std::uint64_t kLentChunkBlocks = 512;
    struct Lent {
        LentRam* region           = nullptr;
        std::byte* at             = nullptr; // the region's first block (4 KiB-aligned)
        std::uint64_t first_block = 0, blocks = 0;
    };
    std::vector<Lent> lent_;
    std::vector<std::uint16_t> lent_of_; // per chunk past ram_wanted_: its entry in lent_
    std::uint64_t lent_blocks_ = 0;
    std::atomic<std::uint64_t> lent_loaded_{0};
    std::atomic<bool> lent_off_{false}; // return_borrowed: read_rows uses the regions no more
    // The lent bytes holding `block` and the first byte of its chunk (whose region is `region`), or null when
    // the block is not borrowed or not loaded yet. The caller checks region->lent(chunk).
    [[nodiscard]] const std::byte* lent_block(std::uint64_t block, std::uint64_t loaded, const LentRam*& region,
                                              const std::byte*& chunk) const noexcept {
        const std::uint64_t past = block - ram_wanted_; // wraps for a held block: past >= loaded then
        if (past >= loaded) { return nullptr; }
        const Lent& lent         = lent_[lent_of_[past / kLentChunkBlocks]];
        const std::uint64_t in   = block - lent.first_block;
        region                   = lent.region;
        chunk                    = lent.at + in / kLentChunkBlocks * kLentChunkBlocks * table_.block_bytes;
        return lent.at + in * table_.block_bytes;
    }

    // Keep-alive state: the thread reads these clocks (steady, ns) without the call's lock.
    mutable std::atomic<std::int64_t> last_request_ns_{0};
    mutable std::atomic<std::int64_t> last_read_ns_{0};
    std::atomic<std::uint64_t> keepalive_reads_{0};
    std::mutex keepalive_mutex_;
    std::condition_variable keepalive_wake_;
    std::chrono::milliseconds keepalive_period_{0}, keepalive_window_{0};
    bool keepalive_stop_ = false;
    std::thread keepalive_thread_;
};

// The table the volume at `path` holds: `bound` (the artifact's), or the same rows in another row
// format the engine decodes (ngram_table_from_header). Reads only the 4 KiB header.
[[nodiscard]] NgramTableConfig read_ngram_volume_table(const std::filesystem::path& path,
                                                       const NgramTableConfig& bound, std::uint32_t head_width);

// The volume beside the artifact: `<artifact>.ngram`.
[[nodiscard]] std::filesystem::path default_ngram_volume(const std::filesystem::path& artifact);

} // namespace ninfer::models::qwen4_exp
