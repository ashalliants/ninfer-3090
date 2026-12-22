// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). See resident_experts.h.

#include "models/nemochonk/execution/resident_experts.h"

#include "core/host_memory.h"
#include "core/pinned_upload.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ninfer::models::nemochonk {
namespace {

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string("nemochonk resident experts: ") + what + ": " + cudaGetErrorString(error)); }
}

std::string gib(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof text, "%.1f GiB", static_cast<double>(bytes) / double(1ULL << 30));
    return text;
}

// Records read from the file per read call while loading (and through each half of the frames' bounce buffer).
constexpr std::uint32_t kReadRecords = 16;

void spin_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

} // namespace

ResidentExperts::ResidentExperts(const artifact::Reader& reader, std::span<const dsv4::ExpertBank> banks, std::uint32_t experts,
                                 const ResidentExpertOptions& options)
    : reader_(reader), banks_(banks.begin(), banks.end()), banks_count_(static_cast<std::uint32_t>(banks.size())), experts_(experts),
      options_(options) {
    if (banks_.empty() || experts_ == 0 || options_.top_k == 0 || options_.max_columns < 1) {
        throw std::invalid_argument("nemochonk resident experts: no banks, experts, top_k or columns");
    }
    for (const auto& bank : banks_) {
        if (bank.record_stride == 0 || bank.experts != experts_) { throw std::invalid_argument("nemochonk resident experts: a bank does not match"); }
        slot_bytes_ = std::max(slot_bytes_, bank.record_stride);
    }
    route_stride_ = std::size_t(options_.top_k) * std::size_t(options_.max_columns);
    try {
        table_device_ = DeviceBuffer(std::size_t(keys()) * sizeof(void*));
        table_host_   = PinnedHostBuffer(std::size_t(keys()) * sizeof(void*));
        std::fill_n(static_cast<const std::uint8_t**>(table_host_.data()), keys(), nullptr);
        route_device_ = DeviceBuffer(route_stride_ * banks_count_ * sizeof(std::int32_t));
        route_host_   = PinnedHostBuffer(route_stride_ * banks_count_ * sizeof(std::int32_t));
        cuda_ok(cudaMemset(route_device_.p, 0xFF, route_device_.bytes), "route log clear");
        if (options_.guess_k != 0) {
            guess_device_ = DeviceBuffer(std::size_t(options_.guess_k) * std::size_t(options_.max_columns) * banks_count_ * sizeof(std::int32_t));
        }
        if (options_.staging_records != 0) {
            staging_         = DeviceBuffer(staging_bytes(options_, slot_bytes_));
            staged_table_    = DeviceBuffer(std::size_t(experts_) * sizeof(void*));
            staging_scratch_ = DeviceBuffer(std::size_t(options_.staging_records) * sizeof(std::uint64_t) + sizeof(std::uint64_t));
        }
        // Non-blocking: the compute stream may be the legacy default stream, which would serialize with them.
        // The first at the highest priority: a guess's copy otherwise waits until the experts it runs beside have had all
        // their blocks scheduled (four lanes, top 4: 43.7 ms a round, 44.6 without). A graph keeps it with UseNodePriority.
        int least = 0, greatest = 0;
        cuda_ok(cudaDeviceGetStreamPriorityRange(&least, &greatest), "stream priorities");
        cuda_ok(cudaStreamCreateWithPriority(&up_stream_, cudaStreamNonBlocking, greatest), "copy stream");
        cuda_ok(cudaStreamCreateWithFlags(&down_stream_, cudaStreamNonBlocking), "copy stream");
        for (cudaEvent_t* e : {&route_event_, &table_event_, &boundary_event_, &call_end_, &fork_event_, &join_event_}) {
            cuda_ok(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
        }
    } catch (...) {
        release();
        throw;
    }
}

ResidentExperts::~ResidentExperts() { release(); }

void ResidentExperts::stop_server() noexcept {
    if (server_.joinable()) {
        {
            const std::lock_guard lock(wake_mutex_);
            stop_.store(true);
        }
        wake_.notify_all();
        server_.join();
    }
    if (mailbox_host_ != nullptr) { cudaFreeHost(mailbox_host_); }
    mailbox_host_   = nullptr;
    mailbox_device_ = nullptr;
}

void ResidentExperts::release() noexcept {
    stop_server();
    for (cudaStream_t s : {up_stream_, down_stream_}) {
        if (s != nullptr) { cudaStreamSynchronize(s); }
    }
    for (Batch& b : in_flight_) {
        cudaEventDestroy(b.up);
        cudaEventDestroy(b.down);
    }
    in_flight_.clear();
    for (Settling& s : settling_) { cudaEventDestroy(s.event); }
    settling_.clear();
    freed_.clear();
    for (cudaEvent_t e : spare_events_) { cudaEventDestroy(e); }
    spare_events_.clear();
    for (cudaEvent_t* e : {&route_event_, &table_event_, &boundary_event_, &call_end_, &fork_event_, &join_event_}) {
        if (*e != nullptr) { cudaEventDestroy(*e); }
        *e = nullptr;
    }
    for (cudaStream_t* s : {&up_stream_, &down_stream_}) {
        if (*s != nullptr) { cudaStreamDestroy(*s); }
        *s = nullptr;
    }
    for (SlotChunk& c : slot_chunks_) { cudaFreeHost(c.host); }
    slot_chunks_.clear();
    frame_chunks_.clear();
}

std::uint64_t ResidentExperts::pinned_bytes_for(std::uint32_t frames) const noexcept {
    return std::uint64_t(ExpertPlacement::slots_needed(keys(), std::min(frames, keys()), options_.spare_slots)) * slot_bytes_;
}

void ResidentExperts::allocate(std::uint32_t frames, const ResidentSlotBudget& budget) {
    if (placement_ || inclusive()) { throw std::logic_error("nemochonk resident experts: allocate() runs once"); }
    bool inclusive = budget.inclusive;
    if (inclusive) {
        // Nothing is staged: the slots' memory serves as frames. Restored if this falls back to an exclusive placement.
        frames = std::min<std::uint32_t>(frames + (staging_.p != nullptr ? options_.staging_records : 0), ops::kNemochonkCacheMaxFrames);
        if (frames < experts_) { throw std::runtime_error("NemoChonk: " + std::to_string(frames) + " expert frames are fewer than a block's experts"); }
        staging_ = DeviceBuffer();
    }
    ExpertPlacementOptions options{.banks               = banks_count_,
                                   .experts             = experts_,
                                   .frames              = frames,
                                   .spare_slots         = options_.spare_slots,
                                   .moves_per_call      = options_.moves_per_call,
                                   .admissions_per_call = options_.admissions_per_call,
                                   .halving_period      = options_.halving_period};
    const std::uint32_t frame_count = std::min(frames, keys());
    const std::uint32_t needed      = ExpertPlacement::slots_needed(keys(), frame_count, options_.spare_slots);
    const std::uint32_t minimum     = ExpertPlacement::min_partial_slots(experts_, options_.moves_per_call, options_.spare_slots);
    std::uint32_t slot_count        = inclusive ? keys() : needed;
    if (budget.max_slots != 0) { slot_count = std::min(slot_count, budget.max_slots); }
    const auto drop_slots = [&] {
        for (SlotChunk& c : slot_chunks_) { cudaFreeHost(c.host); }
        slot_chunks_.clear();
    };
    try {
        for (std::uint32_t first = 0; first < frame_count; first += kChunkRecords) {
            const std::uint32_t n = std::min(kChunkRecords, frame_count - first);
            frame_chunks_.emplace_back(std::size_t(n) * slot_bytes_);
        }
    } catch (const std::exception& error) {
        frame_chunks_.clear();
        throw std::runtime_error("NemoChonk: could not allocate " + gib(std::uint64_t(frame_count) * slot_bytes_) + " of device memory for " +
                                 std::to_string(frame_count) + " expert frames (" + error.what() + ")");
    }
    for (std::uint32_t first = 0; first < slot_count; first += kChunkRecords) {
        const std::uint32_t n = std::min(kChunkRecords, slot_count - first);
        SlotChunk chunk;
        cudaError_t status = cudaHostAlloc(reinterpret_cast<void**>(&chunk.host), std::size_t(n) * slot_bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (status == cudaSuccess) {
            void* device = nullptr;
            status       = cudaHostGetDevicePointer(&device, chunk.host, 0);
            chunk.device = static_cast<std::uint8_t*>(device);
            if (status != cudaSuccess) { cudaFreeHost(chunk.host); }
        }
        if (status == cudaSuccess) {
            slot_chunks_.push_back(chunk);
            continue;
        }
        (void)cudaGetLastError();
        const std::string failure = "NemoChonk: could not pin " + gib(std::uint64_t(slot_count) * slot_bytes_) + " of RAM for " +
                                    std::to_string(slot_count) + " expert records (failed after " + gib(std::uint64_t(first) * slot_bytes_) + ": " +
                                    cudaGetErrorString(status) + ", " + gib(host_memory_snapshot().available_physical) + " available)";
        // Keep what was pinned, less the give-back, when the budget accepts a partial placement of that size.
        // The inclusive placement only gives back what the RAM still available is short of it, but always two chunks: the
        // driver can refuse with gigabytes available, and then refuses the small pins that follow too.
        std::uint64_t give_back = budget.give_back_bytes;
        if (inclusive) {
            const std::uint64_t available = host_memory_snapshot().available_physical;
            give_back = std::max(give_back > available ? give_back - available : 0, std::min(give_back, 2 * std::uint64_t(kChunkRecords) * slot_bytes_));
        }
        std::uint64_t given = 0;
        while (budget.partial_on_failure && !slot_chunks_.empty() && given < give_back) {
            cudaFreeHost(slot_chunks_.back().host);
            slot_chunks_.pop_back();
            given += std::uint64_t(kChunkRecords) * slot_bytes_;
        }
        const std::uint32_t kept = static_cast<std::uint32_t>(slot_chunks_.size()) * kChunkRecords;
        if (!budget.partial_on_failure || kept < minimum) {
            drop_slots();
            frame_chunks_.clear();
            throw std::runtime_error(budget.partial_on_failure ? failure + "; " + gib(std::uint64_t(kept) * slot_bytes_) + " is too little for a partial placement (" +
                                                                     gib(std::uint64_t(minimum) * slot_bytes_) + " at least)"
                                                               : failure);
        }
        slot_count = kept;
        pin_note_  = failure;
        break;
    }
    inclusive = inclusive && keys() - slot_count <= ExpertPlacement::max_homeless(frame_count, experts_);
    if (inclusive) {
        try {
            make_inclusive(frame_count, slot_count);
        } catch (const std::exception& error) {
            cache_ = {};
            drop_slots();
            frame_chunks_.clear();
            throw std::runtime_error(std::string("NemoChonk: resident experts: ") + error.what());
        }
        return;
    }
    if (budget.inclusive) { // the homes did not all fit: an exclusive placement in what was pinned, its staging slots from the last frames
        if (options_.staging_records != 0) {
            frame_chunks_.pop_back();
            options.frames = static_cast<std::uint32_t>(frame_chunks_.size()) * kChunkRecords;
            staging_       = DeviceBuffer(staging_bytes(options_, slot_bytes_));
        }
        const std::uint32_t exclusive = ExpertPlacement::slots_needed(keys(), options.frames, options_.spare_slots);
        while ((slot_chunks_.size() - 1) * kChunkRecords >= exclusive) {
            cudaFreeHost(slot_chunks_.back().host);
            slot_chunks_.pop_back();
        }
        slot_count = std::min(slot_count, exclusive);
    }
    if (slot_count < ExpertPlacement::slots_needed(keys(), options.frames, options_.spare_slots)) { options.slots = slot_count; }
    try {
        if (staging_.p != nullptr && !slot_chunks_.empty()) {
            std::vector<std::uint64_t> ranges;
            for (std::size_t i = 0; i < slot_chunks_.size(); ++i) {
                const std::uint32_t n = std::min<std::uint32_t>(kChunkRecords, slot_count - std::uint32_t(i) * kChunkRecords);
                ranges.push_back(reinterpret_cast<std::uint64_t>(slot_chunks_[i].device));
                ranges.push_back(ranges.back() + std::uint64_t(n) * slot_bytes_);
            }
            host_ranges_ = DeviceBuffer(ranges.size() * sizeof(std::uint64_t));
            host_ranges_.copy_from_host(ranges.data(), host_ranges_.bytes);
            host_range_count_ = static_cast<int>(slot_chunks_.size());
        }
        placement_ = std::make_unique<ExpertPlacement>(options);
        if (placement_->partial()) {
            cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&mailbox_host_), sizeof(ops::NemochonkExpertFaultMailbox), cudaHostAllocMapped | cudaHostAllocPortable),
                    "fault mailbox");
            new (mailbox_host_) ops::NemochonkExpertFaultMailbox();
            void* device = nullptr;
            cuda_ok(cudaHostGetDevicePointer(&device, mailbox_host_, 0), "fault mailbox address");
            mailbox_device_ = static_cast<ops::NemochonkExpertFaultMailbox*>(device);
            sequence_       = DeviceBuffer(sizeof(std::uint32_t));
            cuda_ok(cudaMemset(sequence_.p, 0, sequence_.bytes), "fault counter");
            server_ = std::thread([this] { serve_faults(); });
        }
    } catch (const std::exception& error) {
        placement_.reset();
        stop_server();
        drop_slots();
        frame_chunks_.clear();
        throw std::runtime_error(std::string("NemoChonk: resident experts: ") + error.what());
    }
}

void ResidentExperts::make_inclusive(std::uint32_t frames, std::uint32_t homes) {
    const std::size_t n = keys();
    std::size_t bytes   = 0;
    const auto take     = [&bytes](std::size_t size) {
        const std::size_t at = bytes;
        bytes += (size + 255) / 256 * 256;
        return at;
    };
    const std::size_t home = take(n * 8), addresses = take(std::size_t(frames) * 8), frame_key = take(std::size_t(frames) * 4), count = take(n * 4),
                      used = take(n * 4), clock = take(4), copies = take(std::size_t(experts_) * 24), copy_count = take(4), stats = take(32);
    cache_state_ = DeviceBuffer(bytes);
    std::vector<std::byte> init(bytes);
    for (std::uint32_t f = 0; f < frames; ++f) {
        reinterpret_cast<std::uint64_t*>(init.data() + addresses)[f] = reinterpret_cast<std::uint64_t>(frame_address(f));
        reinterpret_cast<std::int32_t*>(init.data() + frame_key)[f]  = -1;
    }
    // The records without a home, spread over the banks (each bank's last ids), start in the first frames.
    homes_                      = homes;
    const std::uint32_t without = keys() - homes;
    std::int32_t slot = 0, frame = 0;
    initial_.assign(n, 0);
    for (std::uint32_t key = 0; key < keys(); ++key) {
        const std::uint32_t bank = key / experts_, last = without / banks_count_ + (bank < without % banks_count_ ? 1 : 0);
        std::uint64_t address    = 0;
        if (key % experts_ >= experts_ - last) {
            address                                                         = reinterpret_cast<std::uint64_t>(frame_address(std::uint32_t(frame)));
            reinterpret_cast<std::int32_t*>(init.data() + frame_key)[frame] = static_cast<std::int32_t>(key);
            initial_[key]                                                   = -1 - frame++;
        } else {
            address                                                   = reinterpret_cast<std::uint64_t>(slot_device(std::uint32_t(slot)));
            reinterpret_cast<std::uint64_t*>(init.data() + home)[key] = address;
            initial_[key]                                             = slot++;
        }
        static_cast<std::uint64_t*>(table_host_.data())[key] = address;
    }
    cache_state_.copy_from_host(init.data(), bytes);
    table_device_.copy_from_host(table_host_.data(), table_device_.bytes);
    auto* base = static_cast<std::byte*>(cache_state_.p);
    cache_     = {.table        = static_cast<std::uint64_t*>(table_device_.p),
                  .home         = reinterpret_cast<std::uint64_t*>(base + home),
                  .frames       = reinterpret_cast<std::uint64_t*>(base + addresses),
                  .frame_key    = reinterpret_cast<std::int32_t*>(base + frame_key),
                  .count        = reinterpret_cast<float*>(base + count),
                  .used         = reinterpret_cast<std::uint32_t*>(base + used),
                  .clock        = reinterpret_cast<std::uint32_t*>(base + clock),
                  .copies       = reinterpret_cast<std::uint64_t*>(base + copies),
                  .copy_count   = reinterpret_cast<std::uint32_t*>(base + copy_count),
                  .stats        = reinterpret_cast<std::uint64_t*>(base + stats),
                  .frame_count  = static_cast<int>(frames),
                  .record_bytes = slot_bytes_,
                  .half_life    = static_cast<float>(std::max(options_.count_half_life, 1U) * banks_count_)};
}

const std::uint8_t* ResidentExperts::frame_address(std::uint32_t frame) const noexcept {
    return static_cast<const std::uint8_t*>(frame_chunks_[frame / kChunkRecords].p) + std::uint64_t(frame % kChunkRecords) * slot_bytes_;
}
std::uint8_t* ResidentExperts::slot_host(std::uint32_t slot) const noexcept {
    return slot_chunks_[slot / kChunkRecords].host + std::uint64_t(slot % kChunkRecords) * slot_bytes_;
}
const std::uint8_t* ResidentExperts::slot_device(std::uint32_t slot) const noexcept {
    return slot_chunks_[slot / kChunkRecords].device + std::uint64_t(slot % kChunkRecords) * slot_bytes_;
}

const std::uint8_t* ResidentExperts::address(std::uint32_t key) const noexcept {
    if (placement_->in_frame(key)) { return frame_address(placement_->frame(key)); }
    return placement_->in_slot(key) ? slot_device(placement_->slot(key)) : nullptr;
}

void ResidentExperts::set_entry(std::uint32_t key) {
    static_cast<const std::uint8_t**>(table_host_.data())[key] = address(key);
    table_dirty_                                               = true;
}

void ResidentExperts::load(const std::function<void(std::uint64_t, std::uint64_t)>& progress, cudaStream_t stream) {
    if (!placement_ && !inclusive()) { throw std::logic_error("nemochonk resident experts: load() before allocate()"); }
    std::uint64_t total = 0, done = 0;
    for (const auto& bank : banks_) { total += std::uint64_t(bank.experts) * bank.record_stride; }
    if (inclusive()) { return load_inclusive(progress, stream); }
    // The frames' records go through a pinned bounce of two halves: one is read into while the other is copied.
    PinnedHostBuffer bounce(2 * std::size_t(kReadRecords) * slot_bytes_);
    cudaEvent_t copied[2] = {nullptr, nullptr};
    for (cudaEvent_t& e : copied) { cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }
    int half = 0;
    try {
        for (std::uint32_t b = 0; b < banks_count_; ++b) {
            const dsv4::ExpertBank& bank = banks_[b];
            const std::uint64_t stride   = bank.record_stride;
            std::uint32_t e              = 0;
            while (e < experts_) {
                const std::uint32_t key = b * experts_ + e;
                if (placement_->absent(key)) { // stays in the file until a call faults it in
                    ++e;
                    done += stride;
                    if (progress) { progress(done, total); }
                    continue;
                }
                const bool to_frame     = placement_->in_frame(key);
                // A run of records that go the same way and, for slots, to consecutive slots of one chunk (one read).
                std::uint32_t n = 1;
                while (n < kReadRecords && e + n < experts_) {
                    const std::uint32_t next = key + n;
                    if (placement_->absent(next) || placement_->in_frame(next) != to_frame) { break; }
                    if (!to_frame && (stride != slot_bytes_ || placement_->slot(next) != placement_->slot(key) + n ||
                                      placement_->slot(next) / kChunkRecords != placement_->slot(key) / kChunkRecords)) {
                        break;
                    }
                    ++n;
                }
                const std::uint64_t offset = bank.artifact_offset + std::uint64_t(e) * stride;
                if (to_frame) {
                    cuda_ok(cudaEventSynchronize(copied[half]), "bounce wait");
                    auto* base = static_cast<std::byte*>(bounce.data()) + std::size_t(half) * kReadRecords * slot_bytes_;
                    reader_.read_into(offset, std::span<std::byte>(base, std::size_t(n) * stride));
                    for (std::uint32_t i = 0; i < n; ++i) {
                        cuda_ok(cudaMemcpyAsync(const_cast<std::uint8_t*>(frame_address(placement_->frame(key + i))), base + std::size_t(i) * stride, stride,
                                                cudaMemcpyHostToDevice, stream),
                                "frame upload");
                    }
                    cuda_ok(cudaEventRecord(copied[half], stream), "event");
                    half ^= 1;
                } else {
                    reader_.read_into(offset, std::span<std::byte>(reinterpret_cast<std::byte*>(slot_host(placement_->slot(key))), std::size_t(n) * stride));
                }
                e += n;
                done += std::uint64_t(n) * stride;
                if (progress) { progress(done, total); }
            }
        }
        cuda_ok(cudaStreamSynchronize(stream), "frame uploads");
    } catch (...) {
        cudaStreamSynchronize(stream);
        for (cudaEvent_t ev : copied) { cudaEventDestroy(ev); }
        throw;
    }
    for (cudaEvent_t ev : copied) { cudaEventDestroy(ev); }
    for (std::uint32_t key = 0; key < keys(); ++key) { set_entry(key); }
    table_device_.copy_from_host(table_host_.data(), table_device_.bytes);
    table_dirty_ = false;
}

void ResidentExperts::load_inclusive(const std::function<void(std::uint64_t, std::uint64_t)>& progress, cudaStream_t stream) {
    std::uint64_t total = 0, done = 0;
    for (const auto& bank : banks_) { total += std::uint64_t(bank.experts) * bank.record_stride; }
    PinnedHostBuffer bounce(slot_bytes_);
    for (std::uint32_t key = 0, n = 0; key < keys(); key += n) {
        const dsv4::ExpertBank& bank = banks_[key / experts_];
        const std::uint64_t stride = bank.record_stride, offset = bank.artifact_offset + std::uint64_t(key % experts_) * stride;
        const std::int32_t to      = initial_[key];
        n                          = 1;
        if (to < 0) { // no home: into its frame
            reader_.read_into(offset, std::span<std::byte>(static_cast<std::byte*>(bounce.data()), stride));
            cuda_ok(cudaMemcpyAsync(const_cast<std::uint8_t*>(frame_address(std::uint32_t(-1 - to))), bounce.data(), stride, cudaMemcpyHostToDevice, stream),
                    "frame upload");
            cuda_ok(cudaStreamSynchronize(stream), "frame upload");
        } else { // a run of consecutive homes in one chunk (one read)
            while (stride == slot_bytes_ && n < kReadRecords && (key + n) % experts_ != 0 && initial_[key + n] == to + std::int32_t(n) &&
                   (std::uint32_t(to) + n) % kChunkRecords != 0) {
                ++n;
            }
            reader_.read_into(offset, std::span<std::byte>(reinterpret_cast<std::byte*>(slot_host(std::uint32_t(to))), std::size_t(n) * stride));
        }
        done += std::uint64_t(n) * stride;
        if (progress) { progress(done, total); }
    }
    cuda_ok(cudaStreamSynchronize(stream), "load");
}

Tensor ResidentExperts::route_ids(std::uint32_t bank, std::int32_t columns) const {
    if (bank >= banks_count_ || columns < 1 || std::size_t(columns) * options_.top_k > route_stride_) {
        throw std::invalid_argument("nemochonk resident experts: route log view outside its bank or columns");
    }
    return Tensor(static_cast<std::int32_t*>(route_device_.p) + std::size_t(bank) * route_stride_, DType::I32,
                  {static_cast<std::int32_t>(options_.top_k), columns});
}

Tensor ResidentExperts::record_table(std::uint32_t bank) const {
    if (bank >= banks_count_) { throw std::invalid_argument("nemochonk resident experts: no such bank"); }
    return Tensor(static_cast<const std::uint8_t**>(table_device_.p) + std::size_t(bank) * experts_, DType::I64,
                  {static_cast<std::int32_t>(experts_)});
}

void ResidentExperts::cache_step(std::uint32_t bank, const Tensor& ids, cudaStream_t stream) {
    ops::nemochonk_cache_experts(ids, static_cast<int>(bank), static_cast<int>(banks_count_), static_cast<int>(experts_), cache_, kCacheCopyBlocks, stream);
}

void ResidentExperts::prefetch(std::uint32_t bank, const Tensor& ids, cudaStream_t stream) {
    if (!inclusive() || !options_.prefetch) { return; }
    cuda_ok(cudaEventRecord(fork_event_, stream), "prefetch event");
    cuda_ok(cudaStreamWaitEvent(up_stream_, fork_event_, 0), "prefetch wait");
    prefetched_ = bank; // from here up_stream_ has work a failed call must still join
    cache_step(bank, ids, up_stream_);
    cuda_ok(cudaEventRecord(join_event_, up_stream_), "prefetch event");
    guessing_ = false; // the step is behind the guess, so its join covers both
}

Tensor ResidentExperts::guess_ids(std::uint32_t bank, std::int32_t columns) const {
    if (!guesses() || bank >= banks_count_ || columns < 1 || columns > options_.max_columns) {
        throw std::invalid_argument("nemochonk resident experts: guess view outside its bank or columns");
    }
    return Tensor(static_cast<std::int32_t*>(guess_device_.p) + std::size_t(bank) * options_.guess_k * std::size_t(options_.max_columns), DType::I32,
                  {static_cast<std::int32_t>(options_.guess_k), columns});
}

void ResidentExperts::guess(std::uint32_t bank, const Tensor& ids, cudaStream_t stream) {
    if (!guesses()) { return; }
    cuda_ok(cudaEventRecord(fork_event_, stream), "guess event");
    cuda_ok(cudaStreamWaitEvent(up_stream_, fork_event_, 0), "guess wait");
    guessing_ = true;
    ops::nemochonk_cache_guess(ids, static_cast<int>(bank), static_cast<int>(banks_count_), static_cast<int>(experts_), cache_, kCacheCopyBlocks, up_stream_);
}

void ResidentExperts::settle_prefetch(cudaStream_t stream) noexcept {
    if (prefetched_ < 0 && !guessing_) { return; }
    prefetched_ = -1;
    guessing_   = false;
    // Recorded again: prefetch() may have failed before its own record.
    (void)cudaEventRecord(join_event_, up_stream_);
    (void)cudaStreamWaitEvent(stream, join_event_, 0);
}

Tensor ResidentExperts::stage(std::uint32_t bank, const Tensor& ids, cudaStream_t stream) {
    Tensor table = record_table(bank);
    if (inclusive()) {
        if (prefetched_ == std::int64_t(bank)) {
            prefetched_ = -1;
            cuda_ok(cudaStreamWaitEvent(stream, join_event_, 0), "prefetch wait");
        } else {
            settle_prefetch(stream); // a guess may still be moving records
            cache_step(bank, ids, stream);
        }
        return table;
    }
    if (host_range_count_ == 0) { return table; }
    auto* scratch = static_cast<std::uint64_t*>(staging_scratch_.p);
    const ops::NemochonkStaging staging{.records          = static_cast<std::uint8_t*>(staging_.p),
                                        .capacity         = static_cast<int>(options_.staging_records),
                                        .record_bytes     = slot_bytes_,
                                        .sources          = scratch,
                                        .staged           = reinterpret_cast<std::uint32_t*>(scratch + options_.staging_records),
                                        .host_ranges      = static_cast<const std::uint64_t*>(host_ranges_.p),
                                        .host_range_count = host_range_count_};
    Tensor out(staged_table_.p, DType::I64, {static_cast<std::int32_t>(experts_)});
    ops::nemochonk_stage_misses(ids, table, staging, out, kStageCopyBlocks, stream);
    return out;
}

cudaEvent_t ResidentExperts::take_event() {
    if (spare_events_.empty()) {
        cudaEvent_t e = nullptr;
        cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        return e;
    }
    cudaEvent_t e = spare_events_.back();
    spare_events_.pop_back();
    return e;
}

void ResidentExperts::publish() {
    bool waited = false;
    for (auto it = in_flight_.begin(); it != in_flight_.end();) {
        bool complete = true;
        for (cudaEvent_t e : {it->up, it->down}) {
            const cudaError_t status = cudaEventQuery(e);
            if (status == cudaErrorNotReady) {
                complete = false;
            } else {
                cuda_ok(status, "move copies");
            }
        }
        if (!complete) {
            ++it;
            continue;
        }
        // The host table is rewritten below: the last upload (an SM read of it) must have run. It follows the call
        // before the previous boundary, which may be waiting for the fault server, and the server needs mutex_ (held
        // here): so never wait for it; publish at a later boundary instead.
        if (!waited) {
            const cudaError_t status = cudaEventQuery(table_event_);
            if (status == cudaErrorNotReady) { return; }
            cuda_ok(status, "table upload");
            waited = true;
        }
        for (const ExpertPlacement::Move& move : it->moves) {
            placement_->complete(move);
            set_entry(move.key);
            if (move.kind == ExpertPlacement::Kind::Promote && placement_->partial()) {
                freed_.emplace_back(move.from, placement_->release_serial(move.from));
            }
        }
        spare_events_.push_back(it->up);
        spare_events_.push_back(it->down);
        it = in_flight_.erase(it);
    }
}

void ResidentExperts::queue_settling(cudaStream_t stream) {
    if (freed_.empty()) { return; }
    Settling s;
    s.event = take_event();
    cuda_ok(cudaEventRecord(s.event, stream), "settle event");
    s.slots = std::move(freed_);
    freed_.clear();
    settling_.push_back(std::move(s));
}

void ResidentExperts::settle_ready() {
    std::size_t done = 0;
    for (; done < settling_.size(); ++done) {
        const cudaError_t status = cudaEventQuery(settling_[done].event);
        if (status == cudaErrorNotReady) { break; }
        cuda_ok(status, "settle event");
        for (const auto& [slot, release] : settling_[done].slots) { placement_->settle(slot, release); }
        spare_events_.push_back(settling_[done].event);
    }
    settling_.erase(settling_.begin(), settling_.begin() + static_cast<std::ptrdiff_t>(done));
}

void ResidentExperts::upload_table(cudaStream_t stream) {
    upload_pinned(table_device_.p, table_host_.data(), table_device_.bytes, stream);
    cuda_ok(cudaEventRecord(table_event_, stream), "table event");
    table_dirty_ = false;
}

void ResidentExperts::before_call(cudaStream_t stream) {
    if (inclusive()) { // the device runs the cache
        ++stats_.calls;
        return;
    }
    if (!placement_) { throw std::logic_error("nemochonk resident experts: a call before allocate() and load()"); }
    const std::lock_guard lock(mutex_);
    if (!fault_error_.empty()) { throw std::runtime_error(fault_error_); }
    ++stats_.calls;
    // 1. The previous call's routes, if they have reached the host.
    if (route_columns_ > 0) {
        const cudaError_t status = cudaEventQuery(route_event_);
        if (status == cudaSuccess) {
            const std::size_t ints = route_stride_ * banks_count_;
            placement_->observe(std::span<const std::int32_t>(static_cast<const std::int32_t*>(route_host_.data()), ints), route_stride_,
                                std::size_t(route_columns_) * options_.top_k);
            ++stats_.logs_observed;
        } else if (status == cudaErrorNotReady) {
            ++stats_.logs_skipped;
        } else {
            cuda_ok(status, "route log");
        }
        route_columns_ = 0;
    }
    // 2. Moves whose copies have completed (their freed slots settle behind the table that stops naming them) and
    // slots settled since; 3. new moves; 4. the table; 5. the copies.
    publish();
    settle_ready();
    planned_.clear();
    placement_->plan(planned_);
    if (table_dirty_) { upload_table(stream); }
    queue_settling(stream);
    if (!planned_.empty()) { start_copies(stream); }
    // Last, once nothing here can throw: the call may fault, so the server spins until it has finished.
    if (server_.joinable()) {
        {
            const std::lock_guard wake(wake_mutex_);
            started_.fetch_add(1);
        }
        wake_.notify_one();
    }
}

void ResidentExperts::start_copies(cudaStream_t stream) {
    // 5. The copies, after every call enqueued so far (the last readers of the places they write).
    cuda_ok(cudaEventRecord(boundary_event_, stream), "boundary event");
    Batch batch;
    batch.up   = take_event();
    batch.down = take_event();
    cuda_ok(cudaStreamWaitEvent(up_stream_, boundary_event_, 0), "copy wait");
    cuda_ok(cudaStreamWaitEvent(down_stream_, boundary_event_, 0), "copy wait");
    for (const ExpertPlacement::Move& move : planned_) {
        const std::uint64_t bytes = banks_[move.key / experts_].record_stride;
        if (move.kind == ExpertPlacement::Kind::Promote) {
            cuda_ok(cudaMemcpyAsync(const_cast<std::uint8_t*>(frame_address(move.to)), slot_host(move.from), bytes, cudaMemcpyHostToDevice, up_stream_),
                    "promotion copy");
        } else if (move.kind == ExpertPlacement::Kind::Demote) {
            cuda_ok(cudaMemcpyAsync(slot_host(move.to), frame_address(move.from), bytes, cudaMemcpyDeviceToHost, down_stream_), "demotion copy");
        } // a drop copies nothing: its frame is free once the batch's events say the calls before it have finished
    }
    cuda_ok(cudaEventRecord(batch.up, up_stream_), "promotion event");
    cuda_ok(cudaEventRecord(batch.down, down_stream_), "demotion event");
    batch.moves = planned_;
    in_flight_.push_back(std::move(batch));
}

void ResidentExperts::after_call(std::int32_t columns, cudaStream_t stream) {
    const std::size_t used = std::size_t(columns) * options_.top_k;
    if (columns < 1 || used > route_stride_) { throw std::invalid_argument("nemochonk resident experts: a call wider than the route log"); }
    if (inclusive()) { return; }
    const std::size_t pitch = route_stride_ * sizeof(std::int32_t);
    cuda_ok(cudaMemcpy2DAsync(route_host_.data(), pitch, route_device_.p, pitch, used * sizeof(std::int32_t), banks_count_, cudaMemcpyDeviceToHost,
                              stream),
            "route log download");
    cuda_ok(cudaEventRecord(route_event_, stream), "route event");
    route_columns_ = columns;
    if (server_.joinable()) {
        cuda_ok(cudaEventRecord(call_end_, stream), "call event");
        recorded_.store(started_.load());
    }
}

void ResidentExperts::abandon_call(cudaStream_t stream) noexcept {
    settle_prefetch(stream);
    if (!server_.joinable() || recorded_.load() == started_.load()) { return; }
    // Whatever the failed call enqueued ends with this event (it may fail too, on a broken stream: the server then
    // sees an error rather than "not ready" and sleeps).
    (void)cudaEventRecord(call_end_, stream);
    recorded_.store(started_.load());
}

void ResidentExperts::fault_in(std::uint32_t bank, const Tensor& ids, cudaStream_t stream) {
    if (!partial()) { return; }
    Tensor table(table_device_.p, DType::I64, {static_cast<std::int32_t>(keys())});
    ops::nemochonk_expert_faults(ids, static_cast<int>(bank), static_cast<int>(experts_), table, mailbox_device_, static_cast<std::uint32_t*>(sequence_.p),
                                 stream);
}

void ResidentExperts::serve_faults() {
    std::uint32_t spins = 0;
    while (!stop_.load(std::memory_order_acquire)) {
        const std::uint32_t request = std::atomic_ref<std::uint32_t>(mailbox_host_->request).load(std::memory_order_acquire);
        if (request != served_) {
            serve(request);
            served_ = request;
            spins   = 0;
            continue;
        }
        if (++spins % 1024 == 0) {
            // Nothing in flight (every call begun has recorded its end event, and that has completed): sleep until
            // the next before_call. A call begun after `seen` wakes the wait at once.
            const std::uint64_t seen = started_.load();
            if (recorded_.load() == seen && cudaEventQuery(call_end_) != cudaErrorNotReady) {
                std::unique_lock lock(wake_mutex_);
                wake_.wait(lock, [&] { return stop_.load() || started_.load() != seen; });
            }
        }
        spin_pause();
    }
}

void ResidentExperts::serve(std::uint32_t request) {
    const auto start                 = std::chrono::steady_clock::now();
    ops::NemochonkExpertFaultMailbox& box = *mailbox_host_;
    std::uint32_t updates            = 0;
    const auto update = [&](std::uint32_t key, const std::uint8_t* record) {
        box.update_keys[updates]    = key;
        box.update_records[updates] = reinterpret_cast<std::uint64_t>(record);
        ++updates;
    };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> reads; // (key, slot)
    bool failed = false;
    try {
        {
            const std::lock_guard lock(mutex_);
            settle_ready();
            const std::uint32_t bank = box.bank, count = box.count;
            if (bank >= banks_count_ || count > experts_) { throw std::logic_error("a fault request outside the banks"); }
            const std::span<const std::uint64_t> routed(box.routed, (experts_ + 63) / 64);
            auto* table = static_cast<const std::uint8_t**>(table_host_.data());
            for (std::uint32_t j = 0; j < count; ++j) {
                if (box.experts[j] >= experts_) { throw std::logic_error("a fault request for an expert outside the bank"); }
                const std::uint32_t key = bank * experts_ + box.experts[j];
                if (!placement_->absent(key)) { // the device table lagged the host's (a fault of an earlier call)
                    update(key, address(key));
                    continue;
                }
                const ExpertPlacement::Fault f = placement_->fault(key, routed);
                if (f.evicted != ExpertPlacement::kNoEviction) {
                    table[f.evicted] = nullptr;
                    update(f.evicted, nullptr);
                }
                reads.emplace_back(key, f.slot);
            }
        }
        // The reads, outside the lock (the slots are this request's alone: no copy reads or writes them, and the
        // stream waits). Several threads when there are several records.
        const auto read = [&](std::size_t i) {
            const auto [key, slot] = reads[i];
            const dsv4::ExpertBank& bank = banks_[key / experts_];
            reader_.read_into(bank.artifact_offset + std::uint64_t(key % experts_) * bank.record_stride,
                              std::span<std::byte>(reinterpret_cast<std::byte*>(slot_host(slot)), bank.record_stride));
        };
        const std::size_t helpers = std::min<std::size_t>(reads.size(), std::max<std::uint32_t>(options_.read_threads, 1)) - (reads.empty() ? 0 : 1);
        if (helpers == 0) {
            for (std::size_t i = 0; i < reads.size(); ++i) { read(i); }
        } else {
            std::atomic<std::size_t> next{0};
            std::exception_ptr error;
            std::mutex error_mutex;
            const auto work = [&] {
                for (std::size_t i = next.fetch_add(1); i < reads.size(); i = next.fetch_add(1)) {
                    try {
                        read(i);
                    } catch (...) {
                        const std::lock_guard g(error_mutex);
                        if (!error) { error = std::current_exception(); }
                    }
                }
            };
            std::vector<std::thread> threads;
            for (std::size_t t = 0; t < helpers; ++t) { threads.emplace_back(work); }
            work();
            for (std::thread& t : threads) { t.join(); }
            if (error) { std::rethrow_exception(error); }
        }
        const std::lock_guard lock(mutex_);
        auto* table = static_cast<const std::uint8_t**>(table_host_.data());
        for (const auto& [key, slot] : reads) {
            table[key] = slot_device(slot);
            update(key, slot_device(slot));
        }
        ++stats_.fault_requests;
        stats_.fault_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    } catch (const std::exception& error) {
        failed = true;
        const std::lock_guard lock(mutex_);
        if (fault_error_.empty()) { fault_error_ = std::string("NemoChonk: reading routed experts from the artifact failed: ") + error.what(); }
    }
    box.updates = updates;
    box.failed  = failed ? 1U : 0U;
    std::atomic_ref<std::uint32_t>(box.reply).store(request, std::memory_order_release);
}

void ResidentExperts::drain(cudaStream_t stream) {
    if (!placement_) { return; }
    // Wait before taking mutex_: the copies follow calls that may be waiting for the fault server, which needs it.
    // Only this thread starts copies or records the table event, so nothing new is in flight once the lock is held.
    cuda_ok(cudaStreamSynchronize(up_stream_), "promotions");
    cuda_ok(cudaStreamSynchronize(down_stream_), "demotions");
    cuda_ok(cudaEventSynchronize(table_event_), "table upload");
    const std::lock_guard lock(mutex_);
    publish();
    if (table_dirty_) { upload_table(stream); }
    queue_settling(stream);
}

void ResidentExperts::last_routes(std::int32_t columns, std::vector<std::int32_t>& out) const {
    const std::size_t used = std::size_t(std::max(columns, 0)) * options_.top_k;
    if (used == 0 || used > route_stride_) { throw std::invalid_argument("nemochonk resident experts: last_routes() of a call wider than the route log"); }
    out.resize(used * banks_count_);
    cuda_ok(cudaMemcpy2D(out.data(), used * sizeof(std::int32_t), route_device_.p, route_stride_ * sizeof(std::int32_t), used * sizeof(std::int32_t),
                         banks_count_, cudaMemcpyDeviceToHost),
            "route log");
}

ResidentExperts::Stats ResidentExperts::stats() const {
    const std::lock_guard lock(mutex_);
    Stats out = stats_;
    if (inclusive()) {
        std::uint64_t counted[4] = {};
        cuda_ok(cudaMemcpy(counted, cache_.stats, sizeof(counted), cudaMemcpyDeviceToHost), "cache counts");
        out.routed = counted[0];
        out.hits   = counted[1];
        out.home_swaps = counted[2];
        out.guessed    = counted[3];
    }
    if (placement_) {
        const auto& p  = placement_->stats();
        out.routed     = p.routed;
        out.hits       = p.hits;
        out.promotions = p.promotions;
        out.demotions  = p.demotions;
        out.drops      = p.drops;
        out.faults     = p.faults;
    }
    return out;
}

} // namespace ninfer::models::nemochonk
