// Adapted from Infernix a3edb450 src/models/qwen4_exp/program/ngram_volume.cpp (Apache-2.0).
// Modified for NInfer-3090: version 2 header with a row-format field; the keep-alive thread (after
// Strata's PLE reader, MIT); NInfer's namespace.

#include "models/qwen4_exp/program/ngram_volume.h"

#include <algorithm>
#include <cstdlib>

#include "artifact/formats.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr char kMagic[8]         = {'N', 'I', 'N', 'F', 'E', 'R', 'N', 'G'};
constexpr std::uint32_t kVersion = 2; // Infernix's version 1 holds FP8 rows and no row format
constexpr std::size_t kFormatAt  = 60;
constexpr std::size_t kFormatLen = 32;

template <class T>
T read_le(const std::byte* p) {
    T value{};
    std::memcpy(&value, p, sizeof(T));
    return value;
}

} // namespace

unsigned NgramVolume::cache_bits() noexcept {
    static const unsigned bits = [] {
        const char* value = std::getenv("NINFER_NGRAM_CACHE_BITS");
        if (value == nullptr || *value == '\0') { return 20U; }
        return static_cast<unsigned>(std::clamp(std::atoi(value), 16, 28));
    }();
    return bits;
}

NgramVolume::NgramVolume(const std::filesystem::path& path, const NgramTableConfig& table)
    : file_(path), table_(table), tags_(std::size_t{1} << cache_bits(), 0xFFFFFFFFU),
      cache_((std::size_t{1} << cache_bits()) * table.row_bytes) {
    if (table.block_bytes < 4096 || table.block_bytes % 4096 != 0 || table.header_bytes % 4096 != 0) {
        throw std::runtime_error(path.string() + ": n-gram blocks and header must be whole 4 KiB pages");
    }
    ring_storage_.assign(kInFlight * table.block_bytes + 4096, std::byte{0});
    const auto base = reinterpret_cast<std::uintptr_t>(ring_storage_.data());
    ring_           = ring_storage_.data() + ((4096 - base % 4096) % 4096);
    if (file_.current_bytes() != table.file_bytes) {
        throw std::runtime_error(path.string() + ": n-gram volume size differs from the artifact's table");
    }
    std::span<std::byte> header(ring_, 4096);
    if (file_.read_direct(0, header) != 4096) { throw std::runtime_error(path.string() + ": short n-gram volume header"); }
    const std::byte* p = header.data();
    const auto* name   = reinterpret_cast<const char*>(p + kFormatAt);
    const std::string_view format(name, strnlen(name, kFormatLen));
    if (std::memcmp(p, kMagic, 8) != 0 || read_le<std::uint32_t>(p + 8) != kVersion) {
        throw std::runtime_error(path.string() + ": not a version 2 n-gram volume");
    }
    if (read_le<std::uint32_t>(p + 12) != table.header_bytes || read_le<std::uint64_t>(p + 16) != table.rows ||
        read_le<std::uint32_t>(p + 24) != table.row_bytes || read_le<std::uint32_t>(p + 28) != table.rows_per_block ||
        read_le<std::uint32_t>(p + 32) != table.block_bytes || read_le<std::uint64_t>(p + 36) != table.blocks ||
        std::memcmp(p + 44, table.volume_id.data(), 16) != 0 || format != artifact::format_name(table.format)) {
        throw std::runtime_error(path.string() + ": n-gram volume does not belong to this artifact");
    }
}

NgramTableConfig read_ngram_volume_table(const std::filesystem::path& path, const NgramTableConfig& bound,
                                         std::uint32_t head_width) {
    std::array<std::byte, 4096> header{};
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) {
        throw std::runtime_error(path.string() + ": cannot read the n-gram volume header");
    }
    try {
        return ngram_table_from_header(header, bound, head_width);
    } catch (const std::invalid_argument& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

NgramVolume::~NgramVolume() {
    return_borrowed();
    {
        const std::lock_guard lock(keepalive_mutex_);
        keepalive_stop_ = true;
    }
    keepalive_wake_.notify_all();
    if (keepalive_thread_.joinable()) { keepalive_thread_.join(); }
}

std::int64_t NgramVolume::now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void NgramVolume::read_rows(std::span<const std::uint32_t> rows, std::span<std::byte> out) const {
    if (out.size() != rows.size() * table_.row_bytes) {
        throw std::invalid_argument("n-gram rows: output size differs from the row count");
    }
    last_request_ns_.store(now_ns(), std::memory_order_relaxed);
    // The RAM loader pauses while this call reads (it finishes its current chunk first).
    struct Reading {
        std::atomic<bool>& flag;
        explicit Reading(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
        ~Reading() { flag.store(false, std::memory_order_relaxed); }
    } reading{reading_};
    const std::size_t row_bytes = table_.row_bytes;
    const std::uint64_t ram_blocks = ram_loaded_.load(std::memory_order_acquire);
    const std::uint64_t lent_blocks =
        lent_off_.load(std::memory_order_acquire) ? 0 : lent_loaded_.load(std::memory_order_acquire);
    misses_.clear();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
        const std::size_t slot = slot_of(rows[i]);
        const std::uint64_t block = rows[i] / table_.rows_per_block;
        if (tags_[slot] == rows[i]) {
            std::memcpy(out.data() + i * row_bytes, cache_.data() + slot * row_bytes, row_bytes);
            ++counters_.hits;
        } else if (block < ram_blocks) {
            std::memcpy(out.data() + i * row_bytes,
                        ram_.get() + block * table_.block_bytes + (rows[i] % table_.rows_per_block) * row_bytes, row_bytes);
            ++counters_.ram;
        } else {
            const LentRam* region  = nullptr;
            const std::byte* chunk = nullptr;
            if (const std::byte* at = lent_block(block, lent_blocks, region, chunk); at != nullptr) {
                // The lease holds the owner's take() back until the copy ends (lent_ram.h).
                const LentRam::Read lease(*region);
                if (region->lent(chunk)) {
                    std::memcpy(out.data() + i * row_bytes, at + (rows[i] % table_.rows_per_block) * row_bytes, row_bytes);
                    ++counters_.ram;
                    continue;
                }
            }
            misses_.push_back((block << 32U) | i);
        }
    }
    counters_.rows += rows.size();
    if (misses_.empty()) { return; }
    const auto start = std::chrono::steady_clock::now();
    // One read per distinct block: a block serves every missing row it holds, however often each
    // appears in the call.
    std::sort(misses_.begin(), misses_.end());
    offsets_.clear();
    first_miss_.clear();
    for (std::size_t m = 0; m < misses_.size(); ++m) {
        const std::uint64_t block = misses_[m] >> 32U;
        if (m == 0 || block != (misses_[m - 1] >> 32U)) {
            offsets_.push_back(table_.header_bytes + block * table_.block_bytes);
            first_miss_.push_back(m);
        }
    }
    first_miss_.push_back(misses_.size());
    const std::size_t blocks = offsets_.size();
    if (blocks >= kParallelBlocks) {
        // Each thread reads a contiguous range of the blocks into its own ring and copies their rows
        // to `out` (distinct indices); the cache is filled afterwards on this thread, from `out`.
        const std::size_t ring_bytes = kParallelInFlight * table_.block_bytes;
        if (parallel_ring_ == nullptr) {
            parallel_storage_.assign(kReadThreads * ring_bytes + 4096, std::byte{0});
            const auto base = reinterpret_cast<std::uintptr_t>(parallel_storage_.data());
            parallel_ring_  = parallel_storage_.data() + ((4096 - base % 4096) % 4096);
        }
        std::vector<std::exception_ptr> errors(kReadThreads);
        std::vector<std::thread> threads;
        threads.reserve(kReadThreads);
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            const std::size_t lo = blocks * t / kReadThreads, hi = blocks * (t + 1) / kReadThreads;
            threads.emplace_back([&, t, lo, hi] {
                try {
                    file_.read_direct_blocks(
                        std::span<const std::uint64_t>(offsets_.data() + lo, hi - lo), table_.block_bytes,
                        std::span<std::byte>(parallel_ring_ + t * ring_bytes, ring_bytes),
                        [&](std::size_t b, std::span<const std::byte> block) {
                            for (std::size_t m = first_miss_[lo + b]; m < first_miss_[lo + b + 1]; ++m) {
                                const auto i = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                                std::memcpy(out.data() + i * row_bytes,
                                            block.data() + (rows[i] % table_.rows_per_block) * row_bytes, row_bytes);
                            }
                        });
                } catch (...) { errors[t] = std::current_exception(); }
            });
        }
        for (auto& thread : threads) { thread.join(); }
        for (const auto& error : errors) {
            if (error) { std::rethrow_exception(error); }
        }
        for (const std::uint64_t miss : misses_) {
            const auto i           = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
            const std::size_t slot = slot_of(rows[i]);
            tags_[slot]            = rows[i];
            std::memcpy(cache_.data() + slot * row_bytes, out.data() + i * row_bytes, row_bytes);
        }
    } else {
        file_.read_direct_blocks(offsets_, table_.block_bytes, std::span<std::byte>(ring_, kInFlight * table_.block_bytes),
                                 [&](std::size_t b, std::span<const std::byte> block) {
                                     for (std::size_t m = first_miss_[b]; m < first_miss_[b + 1]; ++m) {
                                         const auto i = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                                         const std::byte* row =
                                             block.data() + (rows[i] % table_.rows_per_block) * row_bytes;
                                         std::memcpy(out.data() + i * row_bytes, row, row_bytes);
                                         const std::size_t slot = slot_of(rows[i]);
                                         tags_[slot]            = rows[i];
                                         std::memcpy(cache_.data() + slot * row_bytes, row, row_bytes);
                                     }
                                 });
    }
    counters_.reads += blocks;
    counters_.read_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    last_read_ns_.store(now_ns(), std::memory_order_relaxed);
}

bool NgramVolume::cached(std::span<const std::uint32_t> rows) const noexcept {
    for (const std::uint32_t row : rows) {
        if (row >= table_.rows || tags_[slot_of(row)] != row) { return false; }
    }
    return true;
}

std::size_t NgramVolume::uncached(std::span<const std::uint32_t> rows) const noexcept {
    const std::uint64_t ram_blocks = ram_loaded_.load(std::memory_order_acquire);
    const std::uint64_t lent_blocks =
        lent_off_.load(std::memory_order_acquire) ? 0 : lent_loaded_.load(std::memory_order_acquire);
    std::size_t missing            = 0;
    for (const std::uint32_t row : rows) {
        if (row >= table_.rows || tags_[slot_of(row)] == row) { continue; }
        const std::uint64_t block = row / table_.rows_per_block;
        if (block < ram_blocks) { continue; }
        const LentRam* region  = nullptr;
        const std::byte* chunk = nullptr;
        missing += lent_block(block, lent_blocks, region, chunk) == nullptr || !region->lent(chunk);
    }
    return missing;
}

double NgramVolume::read_rate() const noexcept {
    const std::uint64_t reads = counters_.reads, ns = counters_.read_ns;
    return reads < 20000 || ns == 0 ? 100000.0 : static_cast<double>(reads) * 1e9 / static_cast<double>(ns);
}

NgramVolume::Counters NgramVolume::counters() const noexcept {
    Counters out        = counters_;
    out.keepalive_reads = keepalive_reads_.load(std::memory_order_relaxed);
    return out;
}

void NgramVolume::set_keepalive(std::chrono::milliseconds period, std::chrono::milliseconds window) {
    {
        const std::lock_guard lock(keepalive_mutex_);
        keepalive_period_ = period;
        keepalive_window_ = window;
    }
    if (period.count() > 0 && !keepalive_thread_.joinable()) {
        keepalive_thread_ = std::thread([this] { keepalive_loop(); });
    }
    keepalive_wake_.notify_all();
}

void NgramVolume::hold_in_ram(std::uint64_t bytes) {
    if (ram_ || ram_thread_.joinable() || borrowed_) { throw std::logic_error("n-gram volume: hold_in_ram is called once"); }
    const std::uint64_t held = ram_bytes(table_, bytes);
    if (held == 0) { return; }
    ram_.reset(static_cast<std::byte*>(::operator new[](held, std::align_val_t{4096})));
    ram_wanted_  = held / table_.block_bytes;
    ram_running_ = true;
    ram_thread_  = std::thread([this] { ram_loader(); });
}

std::uint64_t NgramVolume::borrow(std::span<LentRam* const> regions, std::uint64_t blocks) {
    if (borrowed_ || !lent_.empty()) { throw std::logic_error("n-gram volume: borrow is called once"); }
    blocks = std::min(blocks, table_.blocks - ram_wanted_);
    const std::uint64_t chunk_bytes = kLentChunkBlocks * table_.block_bytes;
    std::uint64_t next              = ram_wanted_;
    for (LentRam* region : regions) {
        if (blocks == 0 || lent_.size() >= 0xFFFFU) { break; }
        if (region == nullptr || region->base == nullptr) { continue; }
        // Whole chunks above what the owner uses already, at 4 KiB-aligned addresses (unbuffered reads land there).
        const auto low  = reinterpret_cast<std::uintptr_t>(region->base) + region->taken.load();
        const auto high = reinterpret_cast<std::uintptr_t>(region->base) + region->bytes;
        const auto at   = (low + 4095) / 4096 * 4096;
        if (at >= high) { continue; }
        // The last region placed may end in a short chunk (the table's tail, or all that was asked for).
        const std::uint64_t room  = (high - at) / chunk_bytes * kLentChunkBlocks;
        const std::uint64_t taken = std::min(room, blocks);
        if (taken == 0) { continue; }
        lent_.push_back({region, reinterpret_cast<std::byte*>(at), next, taken});
        for (std::uint64_t c = 0; c < (taken + kLentChunkBlocks - 1) / kLentChunkBlocks; ++c) {
            lent_of_.push_back(static_cast<std::uint16_t>(lent_.size() - 1));
        }
        next += taken;
        blocks -= taken;
        if (taken % kLentChunkBlocks != 0) { break; } // a short chunk ends the borrowed run
    }
    lent_blocks_ = next - ram_wanted_;
    if (lent_blocks_ == 0) { return 0; }
    const std::lock_guard lock(ram_mutex_);
    borrowed_ = true;
    if (!ram_running_ && !ram_stop_.load(std::memory_order_relaxed)) {
        // hold_in_ram's loading ended already (or there was none): the thread starts again for these.
        if (ram_thread_.joinable()) { ram_thread_.join(); }
        ram_running_ = true;
        ram_thread_  = std::thread([this] { ram_loader(); });
    }
    return lent_blocks_;
}

void NgramVolume::return_borrowed() {
    lent_off_.store(true, std::memory_order_release);
    ram_stop_.store(true, std::memory_order_relaxed);
    if (ram_thread_.joinable()) { ram_thread_.join(); }
}

std::uint64_t NgramVolume::ram_blocks_loaded() const noexcept {
    std::uint64_t blocks = ram_loaded_.load(std::memory_order_acquire);
    if (lent_off_.load(std::memory_order_acquire)) { return blocks; }
    const std::uint64_t loaded      = lent_loaded_.load(std::memory_order_acquire);
    const std::uint64_t chunk_bytes = kLentChunkBlocks * table_.block_bytes;
    for (const Lent& lent : lent_) {
        const std::uint64_t first = lent.first_block - ram_wanted_;
        if (first >= loaded) { break; }
        const std::uint64_t have = std::min(lent.blocks, loaded - first);
        // Chunks whose first byte the owner has taken back serve no more.
        const auto at     = reinterpret_cast<std::uintptr_t>(lent.at);
        const auto floor  = reinterpret_cast<std::uintptr_t>(lent.region->base) + lent.region->taken.load();
        const std::uint64_t gone =
            floor > at ? std::min(have, (floor - at + chunk_bytes - 1) / chunk_bytes * kLentChunkBlocks) : 0;
        blocks += have - gone;
    }
    return blocks;
}

bool NgramVolume::loader_paused() const {
    if (!reading_.load(std::memory_order_relaxed)) { return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    return true;
}

void NgramVolume::ram_loader() {
    try {
        load_held();
        for (;;) {
            {
                const std::lock_guard lock(ram_mutex_);
                if (!borrowed_ || ram_stop_.load(std::memory_order_relaxed) ||
                    lent_loaded_.load(std::memory_order_relaxed) >= lent_blocks_) {
                    ram_running_ = false;
                    return;
                }
            }
            load_borrowed();
        }
    } catch (...) {
        // The loaded blocks keep serving; the rest read from the volume as without hold_in_ram.
        const std::lock_guard lock(ram_mutex_);
        ram_running_ = false;
        ram_stop_.store(true, std::memory_order_relaxed);
    }
}

void NgramVolume::load_held() {
    // 8 MiB sequential reads: a few ms each, so a read_rows call waits at most one chunk.
    constexpr std::uint64_t kChunk = std::uint64_t{8} << 20;
    const std::uint64_t total      = ram_wanted_ * table_.block_bytes;
    std::uint64_t at               = ram_loaded_.load(std::memory_order_relaxed) * table_.block_bytes;
    while (at < total && !ram_stop_.load(std::memory_order_relaxed)) {
        if (loader_paused()) { continue; }
        const std::uint64_t n = std::min(kChunk, total - at);
        if (file_.read_direct(table_.header_bytes + at, std::span<std::byte>(ram_.get() + at, n)) != n) {
            throw std::runtime_error("n-gram volume: short read while loading into RAM");
        }
        at += n;
        ram_loaded_.store(at / table_.block_bytes, std::memory_order_release);
    }
}

void NgramVolume::load_borrowed() {
    // One chunk (2 MiB) a read, under its region's lock: the owner taking a slot back waits at most that read.
    std::uint64_t done = lent_loaded_.load(std::memory_order_relaxed);
    while (done < lent_blocks_ && !ram_stop_.load(std::memory_order_relaxed)) {
        if (loader_paused()) { continue; }
        const Lent& lent        = lent_[lent_of_[done / kLentChunkBlocks]];
        const std::uint64_t in  = ram_wanted_ + done - lent.first_block;
        const std::uint64_t n   = std::min(kLentChunkBlocks, lent.blocks - in);
        std::byte* const chunk  = lent.at + in * table_.block_bytes;
        {
            const std::lock_guard lock(lent.region->writing);
            if (lent.region->lent(chunk)) {
                const std::span<std::byte> into(chunk, n * table_.block_bytes);
                if (file_.read_direct(table_.header_bytes + (ram_wanted_ + done) * table_.block_bytes, into) != into.size()) {
                    throw std::runtime_error("n-gram volume: short read while loading into lent RAM");
                }
            }
        }
        done += n;
        lent_loaded_.store(done, std::memory_order_release);
    }
}

void NgramVolume::keepalive_loop() {
    // Its own 4 KiB-aligned block: the call's rings belong to read_rows.
    std::vector<std::byte> storage(2 * 4096);
    const auto base = reinterpret_cast<std::uintptr_t>(storage.data());
    const std::span<std::byte> block(storage.data() + ((4096 - base % 4096) % 4096), 4096);
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    std::unique_lock lock(keepalive_mutex_);
    while (!keepalive_stop_) {
        const auto period = keepalive_period_;
        if (period.count() <= 0) {
            keepalive_wake_.wait(lock, [&] { return keepalive_stop_ || keepalive_period_.count() > 0; });
            continue;
        }
        const std::int64_t now     = now_ns();
        const std::int64_t request = last_request_ns_.load(std::memory_order_relaxed);
        const std::int64_t read    = std::max(last_read_ns_.load(std::memory_order_relaxed), request);
        const std::int64_t due     = read + std::chrono::duration_cast<std::chrono::nanoseconds>(period).count();
        const bool active =
            request > 0 && now - request <= std::chrono::duration_cast<std::chrono::nanoseconds>(keepalive_window_).count();
        if (active && now >= due) {
            rng ^= rng << 13U;
            rng ^= rng >> 7U;
            rng ^= rng << 17U;
            const std::uint64_t offset = table_.header_bytes + (rng % table_.blocks) * table_.block_bytes;
            lock.unlock();
            bool ok = false;
            try {
                const std::uint64_t offsets[] = {offset};
                file_.read_direct_blocks(offsets, block.size(), block, [&](std::size_t, std::span<const std::byte>) { ok = true; });
            } catch (...) { ok = false; }
            lock.lock();
            if (!ok) {
                keepalive_period_ = std::chrono::milliseconds{0}; // the keep-alive stops, the volume does not
                continue;
            }
            keepalive_reads_.fetch_add(1, std::memory_order_relaxed);
            last_read_ns_.store(now_ns(), std::memory_order_relaxed);
            continue;
        }
        const auto wait = active ? std::chrono::nanoseconds(due - now) : std::chrono::nanoseconds(period);
        keepalive_wake_.wait_for(lock, wait);
    }
}

std::filesystem::path default_ngram_volume(const std::filesystem::path& artifact) {
    return std::filesystem::path(artifact.string() + ".ngram");
}

} // namespace ninfer::models::qwen4_exp
