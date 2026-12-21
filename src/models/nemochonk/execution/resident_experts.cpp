// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). See resident_experts.h.

#include "models/nemochonk/execution/resident_experts.h"

#include "core/pinned_upload.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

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
        // Non-blocking: the compute stream may be the legacy default stream, which would serialize with them.
        cuda_ok(cudaStreamCreateWithFlags(&up_stream_, cudaStreamNonBlocking), "copy stream");
        cuda_ok(cudaStreamCreateWithFlags(&down_stream_, cudaStreamNonBlocking), "copy stream");
        for (cudaEvent_t* e : {&route_event_, &table_event_, &boundary_event_}) {
            cuda_ok(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
        }
    } catch (...) {
        release();
        throw;
    }
}

ResidentExperts::~ResidentExperts() { release(); }

void ResidentExperts::release() noexcept {
    for (cudaStream_t s : {up_stream_, down_stream_}) {
        if (s != nullptr) { cudaStreamSynchronize(s); }
    }
    for (Batch& b : in_flight_) {
        cudaEventDestroy(b.up);
        cudaEventDestroy(b.down);
    }
    in_flight_.clear();
    for (cudaEvent_t e : spare_events_) { cudaEventDestroy(e); }
    spare_events_.clear();
    for (cudaEvent_t* e : {&route_event_, &table_event_, &boundary_event_}) {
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

void ResidentExperts::allocate(std::uint32_t frames) {
    if (placement_) { throw std::logic_error("nemochonk resident experts: allocate() runs once"); }
    auto placement = std::make_unique<ExpertPlacement>(ExpertPlacementOptions{.banks               = banks_count_,
                                                                              .experts             = experts_,
                                                                              .frames              = frames,
                                                                              .spare_slots         = options_.spare_slots,
                                                                              .moves_per_call      = options_.moves_per_call,
                                                                              .admissions_per_call = options_.admissions_per_call,
                                                                              .halving_period      = options_.halving_period});
    const std::uint32_t frame_count = placement->frames(), slot_count = placement->slots();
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
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            for (SlotChunk& c : slot_chunks_) { cudaFreeHost(c.host); }
            slot_chunks_.clear();
            frame_chunks_.clear();
            throw std::runtime_error("NemoChonk: could not pin " + gib(std::uint64_t(slot_count) * slot_bytes_) + " of RAM for " +
                                     std::to_string(slot_count) + " expert records (failed after " + gib(std::uint64_t(first) * slot_bytes_) +
                                     ": " + cudaGetErrorString(status) + ")");
        }
        slot_chunks_.push_back(chunk);
    }
    placement_ = std::move(placement);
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

void ResidentExperts::set_entry(std::uint32_t key) {
    auto* table = static_cast<const std::uint8_t**>(table_host_.data());
    table[key]  = placement_->in_frame(key) ? frame_address(placement_->frame(key)) : slot_device(placement_->slot(key));
    table_dirty_ = true;
}

void ResidentExperts::load(const std::function<void(std::uint64_t, std::uint64_t)>& progress, cudaStream_t stream) {
    if (!placement_) { throw std::logic_error("nemochonk resident experts: load() before allocate()"); }
    std::uint64_t total = 0, done = 0;
    for (const auto& bank : banks_) { total += std::uint64_t(bank.experts) * bank.record_stride; }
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
                const bool to_frame     = placement_->in_frame(key);
                // A run of records that go the same way and, for slots, to consecutive slots of one chunk (one read).
                std::uint32_t n = 1;
                while (n < kReadRecords && e + n < experts_) {
                    const std::uint32_t next = key + n;
                    if (placement_->in_frame(next) != to_frame) { break; }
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
        // The host table is rewritten below: the last upload (an SM read of it) must have run.
        if (!waited) {
            cuda_ok(cudaEventSynchronize(table_event_), "table upload");
            waited = true;
        }
        for (const ExpertPlacement::Move& move : it->moves) {
            placement_->complete(move);
            set_entry(move.key);
        }
        spare_events_.push_back(it->up);
        spare_events_.push_back(it->down);
        it = in_flight_.erase(it);
    }
}

void ResidentExperts::upload_table(cudaStream_t stream) {
    upload_pinned(table_device_.p, table_host_.data(), table_device_.bytes, stream);
    cuda_ok(cudaEventRecord(table_event_, stream), "table event");
    table_dirty_ = false;
}

void ResidentExperts::before_call(cudaStream_t stream) {
    if (!placement_) { throw std::logic_error("nemochonk resident experts: a call before allocate() and load()"); }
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
    // 2. Moves whose copies have completed; 3. new ones; 4. the table.
    publish();
    planned_.clear();
    placement_->plan(planned_);
    if (table_dirty_) { upload_table(stream); }
    if (planned_.empty()) { return; }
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
        } else {
            cuda_ok(cudaMemcpyAsync(slot_host(move.to), frame_address(move.from), bytes, cudaMemcpyDeviceToHost, down_stream_), "demotion copy");
        }
    }
    cuda_ok(cudaEventRecord(batch.up, up_stream_), "promotion event");
    cuda_ok(cudaEventRecord(batch.down, down_stream_), "demotion event");
    batch.moves = planned_;
    in_flight_.push_back(std::move(batch));
}

void ResidentExperts::after_call(std::int32_t columns, cudaStream_t stream) {
    const std::size_t used = std::size_t(columns) * options_.top_k;
    if (columns < 1 || used > route_stride_) { throw std::invalid_argument("nemochonk resident experts: a call wider than the route log"); }
    const std::size_t pitch = route_stride_ * sizeof(std::int32_t);
    cuda_ok(cudaMemcpy2DAsync(route_host_.data(), pitch, route_device_.p, pitch, used * sizeof(std::int32_t), banks_count_, cudaMemcpyDeviceToHost,
                              stream),
            "route log download");
    cuda_ok(cudaEventRecord(route_event_, stream), "route event");
    route_columns_ = columns;
}

void ResidentExperts::drain(cudaStream_t stream) {
    if (!placement_) { return; }
    cuda_ok(cudaStreamSynchronize(up_stream_), "promotions");
    cuda_ok(cudaStreamSynchronize(down_stream_), "demotions");
    publish();
    if (table_dirty_) { upload_table(stream); }
}

ResidentExperts::Stats ResidentExperts::stats() const {
    Stats out = stats_;
    if (placement_) {
        const auto& p  = placement_->stats();
        out.routed     = p.routed;
        out.hits       = p.hits;
        out.promotions = p.promotions;
        out.demotions  = p.demotions;
    }
    return out;
}

} // namespace ninfer::models::nemochonk
