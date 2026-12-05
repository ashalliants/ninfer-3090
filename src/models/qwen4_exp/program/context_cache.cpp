#include "models/qwen4_exp/program/context_cache.h"

#include "core/device.h"
#include "core/host_gather.h"
#include "core/paged_kv_cache.h"
#include "runtime/engine/context_cache/recovery_loss.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::models::qwen4_exp {
namespace {
// The gather's per-block piece: long copies are split so its blocks share them.
constexpr std::size_t kGatherPiece = 64 * 1024;
// Host tier and descriptors are read through cudaHostGetDevicePointer by the gather kernel, so they
// are allocated mapped (and portable), like PinnedHostBuffer in core/arena.cu.
constexpr unsigned int kMappedPinned = cudaHostAllocPortable | cudaHostAllocMapped;

std::byte* contiguous_address(const void* context, std::uint32_t slab) {
    const auto* tier = static_cast<const std::pair<std::byte*, std::size_t>*>(context);
    return tier->first + static_cast<std::size_t>(slab) * tier->second;
}
} // namespace

void translate_slab_copies(std::span<const SlabCopy> copies, std::size_t slab_bytes, bool to_tier,
                           SlabAddress address, const void* context, std::vector<GatherCopy>& out) {
    for (const SlabCopy& c : copies) {
        if (c.rows == 0 || c.width == 0) { continue; }
        if (c.offset + c.width > slab_bytes || c.slab_pitch == 0) {
            throw std::logic_error("context cache: a copy row runs outside its slab");
        }
        // Rows one per slab (a pitch of whole slabs), or all in the first slab.
        const bool per_slab = c.slab_pitch % slab_bytes == 0;
        const std::size_t stride = per_slab ? c.slab_pitch / slab_bytes : 0;
        if (!per_slab && c.offset + (c.rows - 1) * c.slab_pitch + c.width > slab_bytes) {
            throw std::logic_error("context cache: a copy's rows run past its slab");
        }
        std::byte* single = per_slab ? nullptr : address(context, c.slab);
        const auto host_of = [&](std::size_t row) -> std::byte* {
            if (!per_slab) { return single == nullptr ? nullptr : single + c.offset + row * c.slab_pitch; }
            std::byte* base = address(context, static_cast<std::uint32_t>(c.slab + row * stride));
            return base == nullptr ? nullptr : base + c.offset;
        };
        std::size_t row = 0;
        while (row < c.rows) {
            std::byte* first = host_of(row);
            if (first == nullptr) {
                if (!per_slab) { break; } // the whole copy lies in a slab this lookup does not hold
                ++row;
                continue;
            }
            std::size_t end = row + 1;
            while (end < c.rows && host_of(end) == first + (end - row) * c.slab_pitch) { ++end; }
            GatherCopy g;
            g.width  = c.width;
            g.height = end - row;
            std::byte* device = c.device + row * c.device_pitch;
            if (to_tier) {
                g.destination       = first;
                g.destination_pitch = c.slab_pitch;
                g.source            = device;
                g.source_pitch      = c.device_pitch;
            } else {
                g.destination       = device;
                g.destination_pitch = c.device_pitch;
                g.source            = first;
                g.source_pitch      = c.slab_pitch;
            }
            out.push_back(g);
            row = end;
        }
    }
}

HostTier::HostTier(std::uint32_t slabs, std::size_t slab_bytes, std::size_t descriptors)
    : slabs_(slabs), slab_bytes_(slab_bytes) {
    const std::size_t bytes = static_cast<std::size_t>(slabs) * slab_bytes;
    if (cudaHostAlloc(&memory_, bytes, kMappedPinned) != cudaSuccess) {
        (void)cudaGetLastError();
        memory_ = nullptr;
        throw std::runtime_error("cudaHostAlloc of " + std::to_string(bytes >> 20) + " MiB failed");
    }
    void* mapped = nullptr;
    if (cudaHostGetDevicePointer(&mapped, memory_, 0) != cudaSuccess || mapped != memory_) {
        (void)cudaGetLastError();
        cudaFreeHost(memory_);
        memory_ = nullptr;
        throw std::runtime_error("pinned host memory is not identity-mapped on this device");
    }
    try {
        descriptors_hint_ = std::max<std::size_t>(descriptors, 64);
        sync_.emplace_back();
        allocate(sync_.back(), descriptors_hint_ * sizeof(GatherCopy));
        if (cudaEventCreateWithFlags(&written_, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            written_ = nullptr;
            throw std::runtime_error("cudaEventCreate failed");
        }
    } catch (...) {
        for (Descriptors& d : sync_) {
            if (d.done != nullptr) { cudaEventDestroy(d.done); }
            if (d.p != nullptr) { cudaFreeHost(d.p); }
        }
        cudaFreeHost(memory_);
        memory_ = nullptr;
        throw;
    }
}

void HostTier::allocate(Descriptors& d, std::size_t bytes) {
    void* grown = nullptr;
    if (cudaHostAlloc(&grown, bytes, kMappedPinned) != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error("cudaHostAlloc of the gather descriptors failed");
    }
    if (d.p != nullptr) { cudaFreeHost(d.p); }
    d.p     = grown;
    d.bytes = bytes;
    if (d.done == nullptr && cudaEventCreateWithFlags(&d.done, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        d.done = nullptr;
        throw std::runtime_error("cudaEventCreate failed");
    }
}

HostTier::~HostTier() {
    // Gathers still running read the descriptors and write the slabs.
    wait_all();
    for (Descriptors& d : sync_) {
        if (d.done != nullptr) { cudaEventDestroy(d.done); }
        if (d.p != nullptr) { cudaFreeHost(d.p); }
    }
    for (Descriptors& d : async_) {
        if (d.done != nullptr) { cudaEventDestroy(d.done); }
        if (d.p != nullptr) { cudaFreeHost(d.p); }
    }
    if (written_ != nullptr) { cudaEventDestroy(written_); }
    if (memory_ != nullptr) { cudaFreeHost(memory_); }
}

void HostTier::wait_all() const {
    for (const Descriptors& d : sync_) { (void)cudaEventSynchronize(d.done); }
    if (any_async_ && written_ != nullptr) { (void)cudaEventSynchronize(written_); }
}

void HostTier::copy_image_async(std::span<const std::uint32_t> slabs, const std::byte* staging, std::size_t bytes,
                                std::size_t buffer, cudaStream_t stream) {
    if (bytes > slabs.size() * slab_bytes_) { throw std::logic_error("context cache: an image larger than its slabs"); }
    for (const std::uint32_t slab : slabs) {
        if (slab >= slabs_) { throw std::logic_error("context cache: a slab outside the Host tier"); }
    }
    Descriptors& d = async_.at(buffer);
    if (cudaEventSynchronize(d.done) != cudaSuccess) { throw std::runtime_error("context cache: stream failed"); }
    auto* memory = static_cast<std::byte*>(memory_);
    std::size_t i = 0;
    while (i * slab_bytes_ < bytes) {
        std::size_t j = i + 1;
        while (j * slab_bytes_ < bytes && slabs[j] == slabs[j - 1] + 1) { ++j; }
        const std::size_t length = std::min(bytes, j * slab_bytes_) - i * slab_bytes_;
        CUDA_CHECK(cudaMemcpyAsync(memory + static_cast<std::size_t>(slabs[i]) * slab_bytes_, staging + i * slab_bytes_,
                                   length, cudaMemcpyDeviceToHost, stream));
        i = j;
    }
    CUDA_CHECK(cudaEventRecord(d.done, stream));
    CUDA_CHECK(cudaEventRecord(written_, stream));
    d.sequence = ++sequence_;
    for (std::size_t k = 0; k * slab_bytes_ < bytes; ++k) {
        slab_sequence_[slabs[k]] = d.sequence;
        slab_buffer_[slabs[k]]   = static_cast<std::uint32_t>(buffer);
    }
    any_async_ = true;
}

void HostTier::reserve_async(std::size_t count, std::size_t descriptors) {
    if (count > 64) { throw std::invalid_argument("context cache: at most 64 background copy buffers"); }
    slab_sequence_.assign(slabs_, 0);
    slab_buffer_.assign(slabs_, 0);
    while (async_.size() < count) {
        async_.emplace_back();
        allocate(async_.back(), std::max<std::size_t>(descriptors, 64) * sizeof(GatherCopy));
    }
}

bool HostTier::async_idle(std::size_t buffer) const {
    const cudaError_t status = cudaEventQuery(async_.at(buffer).done);
    if (status == cudaErrorNotReady) {
        (void)cudaGetLastError();
        return false;
    }
    if (status != cudaSuccess) { throw std::runtime_error("context cache: a background copy failed"); }
    return true;
}

void HostTier::wait_async(std::size_t buffer) const {
    if (cudaEventSynchronize(async_.at(buffer).done) != cudaSuccess) {
        throw std::runtime_error("context cache: a background copy failed");
    }
}

void HostTier::launch(std::span<const SlabCopy> copies, bool to_tier, Descriptors& d, cudaStream_t stream) {
    std::vector<GatherCopy> gather;
    gather.reserve(copies.size());
    for (const SlabCopy& c : copies) {
        if (c.rows != 0 && (c.slab >= slabs_ || c.offset + c.width > slab_bytes_ ||
                            c.offset + (c.rows - 1) * c.slab_pitch + c.width > (slabs_ - c.slab) * slab_bytes_)) {
            throw std::logic_error("context cache: a copy runs outside the Host tier");
        }
    }
    const std::pair<std::byte*, std::size_t> layout{static_cast<std::byte*>(memory_), slab_bytes_};
    translate_slab_copies(copies, slab_bytes_, to_tier, &contiguous_address, &layout, gather);
    split_gather_copies(gather, kGatherPiece);
    if (gather.empty()) { return; }
    const std::size_t bytes = gather.size() * sizeof(GatherCopy);
    // The descriptors may still be read by this set's previous gather.
    if (cudaEventSynchronize(d.done) != cudaSuccess) { throw std::runtime_error("context cache: stream failed"); }
    if (bytes > d.bytes) { allocate(d, bytes + bytes / 2); }
    std::memcpy(d.p, gather.data(), bytes);
    gather_copies(std::span<const GatherCopy>(static_cast<const GatherCopy*>(d.p), gather.size()), stream);
    CUDA_CHECK(cudaEventRecord(d.done, stream));
}

template <class F>
void HostTier::for_each_slab(const SlabCopy& copy, F&& f) const {
    if (copy.rows == 0) { return; }
    const std::size_t end = copy.offset + (copy.rows - 1) * copy.slab_pitch + copy.width; // past the last byte
    const std::uint32_t last = copy.slab + static_cast<std::uint32_t>((end - 1) / slab_bytes_);
    for (std::uint32_t slab = copy.slab; slab <= last; ++slab) { f(slab); }
}

void HostTier::copy(std::span<const SlabCopy> copies, bool to_tier, cudaStream_t stream) {
    if (any_async_) {
        // The background writes still filling a slab of these copies, one wait per descriptor set.
        std::uint64_t waits = 0; // bit per set (async_ has at most 64)
        for (const SlabCopy& c : copies) {
            if (c.slab >= slabs_) { continue; } // launch() refuses it
            for_each_slab(c, [&](std::uint32_t slab) {
                const std::uint64_t sequence = slab_sequence_[slab];
                if (sequence != 0 && async_[slab_buffer_[slab]].sequence == sequence) {
                    waits |= std::uint64_t{1} << slab_buffer_[slab];
                }
            });
        }
        for (std::size_t b = 0; waits != 0; ++b, waits >>= 1) {
            if ((waits & 1U) != 0) { CUDA_CHECK(cudaStreamWaitEvent(stream, async_[b].done, 0)); }
        }
    }
    // An idle descriptor set, a new one while the pool may grow, else the first (waited for).
    Descriptors* set = nullptr;
    for (Descriptors& d : sync_) {
        const cudaError_t status = cudaEventQuery(d.done);
        if (status == cudaSuccess) {
            set = &d;
            break;
        }
        if (status != cudaErrorNotReady) { throw std::runtime_error("context cache: stream failed"); }
        (void)cudaGetLastError();
    }
    if (set == nullptr && sync_.size() < kCopySets) {
        sync_.emplace_back();
        allocate(sync_.back(), descriptors_hint_ * sizeof(GatherCopy));
        set = &sync_.back();
    }
    launch(copies, to_tier, set != nullptr ? *set : sync_.front(), stream);
}

void HostTier::copy_async(std::span<const SlabCopy> copies, std::size_t buffer, cudaStream_t stream) {
    Descriptors& d = async_.at(buffer);
    launch(copies, true, d, stream);
    CUDA_CHECK(cudaEventRecord(written_, stream));
    d.sequence = ++sequence_;
    for (const SlabCopy& c : copies) {
        for_each_slab(c, [&](std::uint32_t slab) {
            slab_sequence_[slab] = d.sequence;
            slab_buffer_[slab]   = static_cast<std::uint32_t>(buffer);
        });
    }
    any_async_ = true;
}

std::vector<std::uint32_t> prefill_splits(std::span<const std::uint32_t> capture_frontiers,
                                          std::span<const std::uint32_t> execution_frontiers,
                                          std::uint32_t prompt_tokens) {
    std::vector<std::uint32_t> out;
    out.reserve(capture_frontiers.size() + execution_frontiers.size());
    for (const auto* list : {&capture_frontiers, &execution_frontiers}) {
        for (const std::uint32_t frontier : *list) {
            if (frontier != 0 && frontier < prompt_tokens) { out.push_back(frontier); }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

runtime::PrefillWork prefill_work_between(std::uint32_t begin, std::uint32_t end, std::uint32_t chunk,
                                          std::span<const MediaCost> media) {
    std::uint64_t items = 0, patches = 0;
    if (end > begin) {
        for (const MediaCost& item : media) {
            if (std::any_of(item.spans.begin(), item.spans.end(), [&](const auto& span) {
                    return static_cast<std::uint64_t>(span.first) + span.second > begin && span.first < end;
                })) {
                ++items;
                patches += item.patches;
            }
        }
    }
    return runtime::make_prefill_work(begin, end > begin ? end - begin : 0, items, patches, chunk);
}

SlabRefs::~SlabRefs() {
    if (store_ != nullptr) { store_->release(slabs_); }
}

SlabRefs& SlabRefs::operator=(SlabRefs&& other) noexcept {
    if (this != &other) {
        if (store_ != nullptr) { store_->release(slabs_); }
        store_ = other.store_;
        slabs_ = std::move(other.slabs_);
        other.slabs_.clear();
    }
    return *this;
}

std::vector<std::uint32_t> SlabRefs::take() noexcept {
    std::vector<std::uint32_t> out = std::move(slabs_);
    slabs_.clear();
    return out;
}

void HostTier::read(std::span<const std::uint32_t> slabs, std::span<std::byte> bytes) {
    wait_all();
    if (bytes.size() != slabs.size() * slab_bytes_) { throw std::logic_error("context cache: slab read size mismatch"); }
    for (std::size_t i = 0; i < slabs.size(); ++i) {
        if (slabs[i] >= slabs_) { throw std::logic_error("context cache: a slab outside the Host tier"); }
        std::memcpy(bytes.data() + i * slab_bytes_, static_cast<const std::byte*>(memory_) + slabs[i] * slab_bytes_,
                    slab_bytes_);
    }
}

void HostTier::write(std::span<const std::uint32_t> slabs, std::span<const std::byte> bytes) {
    wait_all();
    if (bytes.size() != slabs.size() * slab_bytes_) { throw std::logic_error("context cache: slab write size mismatch"); }
    for (std::size_t i = 0; i < slabs.size(); ++i) {
        if (slabs[i] >= slabs_) { throw std::logic_error("context cache: a slab outside the Host tier"); }
        std::memcpy(static_cast<std::byte*>(memory_) + slabs[i] * slab_bytes_, bytes.data() + i * slab_bytes_,
                    slab_bytes_);
    }
}

HostCheckpointStore::HostCheckpointStore(std::uint32_t slabs, std::size_t slab_bytes)
    : slab_bytes_(slab_bytes), references_(slabs, 0) {
    if (slab_bytes == 0) { throw std::invalid_argument("context cache slabs must have a size"); }
    free_.reserve(slabs);
    // Lowest index on top, so allocation order is ascending (Host addresses grow with it).
    for (std::uint32_t s = slabs; s-- > 0;) { free_.push_back(s); }
}

std::optional<std::vector<std::uint32_t>> HostCheckpointStore::allocate(std::uint32_t count) {
    if (count > free_.size()) { return std::nullopt; }
    std::vector<std::uint32_t> out(free_.end() - count, free_.end());
    free_.resize(free_.size() - count);
    std::reverse(out.begin(), out.end());
    for (const std::uint32_t slab : out) { references_[slab] = 1; }
    peak_ = std::max(peak_, used_slabs());
    return out;
}

void HostCheckpointStore::retain(std::uint32_t slab) {
    if (references_.at(slab) == 0) { throw std::logic_error("context cache: retaining a free slab"); }
    ++references_[slab];
}

void HostCheckpointStore::release(std::uint32_t slab) noexcept {
    if (slab >= references_.size() || references_[slab] == 0) { return; }
    if (--references_[slab] == 0) {
        free_.push_back(slab);
        if (on_free_) { on_free_(slab); }
    }
}

void HostCheckpointStore::release(std::span<const std::uint32_t> slabs) noexcept {
    for (const std::uint32_t slab : slabs) { release(slab); }
}

HostCheckpointStore::Handle HostCheckpointStore::insert(HostCheckpoint&& record) {
    if (!record.identity || record.frontier == 0 || record.frontier > record.identity->ledger.size() ||
        record.frontier > record.identity->digests.size() ||
        record.pages.size() != (record.frontier + kPagedKVPageSize - 1U) / kPagedKVPageSize) {
        throw std::logic_error("context cache: a checkpoint does not cover its frontier");
    }
    for (const std::uint32_t slab : record.pages) {
        if (references_.at(slab) == 0) { throw std::logic_error("context cache: a checkpoint page is free"); }
    }
    for (const std::uint32_t slab : record.image) {
        if (references_.at(slab) == 0) { throw std::logic_error("context cache: a checkpoint image slab is free"); }
    }
    if (fail_after_) {
        if (*fail_after_ == 0) {
            fail_after_.reset();
            throw std::bad_alloc();
        }
        --*fail_after_;
    }
    std::uint32_t index = 0;
    while (index < slots_.size() && slots_[index].value) { ++index; }
    if (index == slots_.size()) { slots_.emplace_back(); }
    auto& slot = slots_[index];
    slot.value = std::move(record);
    slot.pins  = 0;
    return Handle{this, index, slot.generation};
}

std::vector<HostCheckpointStore::Handle>
HostCheckpointStore::insert_group(HostCheckpoint&& record, std::span<const runtime::CheckpointRole> roles) {
    // The record's own references, released whatever happens: each published copy takes its own.
    SlabRefs pages(*this, std::move(record.pages));
    SlabRefs image(*this, std::move(record.image));
    record.pages.clear();
    record.image.clear();
    if (roles.empty()) { throw std::logic_error("context cache: a capture group has no role"); }
    std::vector<Handle> out;
    try {
        out.reserve(roles.size());
        for (const runtime::CheckpointRole role : roles) {
            HostCheckpoint copy = record;
            copy.role           = role;
            copy.pages          = pages.slabs();
            copy.image          = image.slabs();
            SlabRefs held(*this);
            held.reserve(copy.pages.size() + copy.image.size());
            for (const auto* list : {&copy.pages, &copy.image}) {
                for (const std::uint32_t slab : *list) {
                    retain(slab);
                    held.adopt(slab);
                }
            }
            out.push_back(insert(std::move(copy))); // reserved: the push cannot throw
            (void)held.take();                       // the inserted record owns them now
        }
    } catch (...) {
        for (const Handle handle : out) { (void)erase(handle); }
        throw;
    }
    return out;
}

HostCheckpointStore::Handle HostCheckpointStore::clone(Handle handle) {
    HostCheckpoint copy = at(handle);
    SlabRefs held(*this);
    held.reserve(copy.pages.size() + copy.image.size());
    for (const auto* list : {&copy.pages, &copy.image}) {
        for (const std::uint32_t slab : *list) {
            retain(slab);
            held.adopt(slab);
        }
    }
    const Handle out = insert(std::move(copy));
    (void)held.take(); // the inserted record owns them now
    return out;
}

bool HostCheckpointStore::valid(Handle handle) const noexcept {
    return handle.owner == this && handle.index < slots_.size() && slots_[handle.index].value &&
           slots_[handle.index].generation == handle.generation;
}

const HostCheckpoint& HostCheckpointStore::at(Handle handle) const {
    if (!valid(handle)) { throw std::logic_error("context cache: stale checkpoint handle"); }
    return *slots_[handle.index].value;
}

bool HostCheckpointStore::erase(Handle handle) noexcept {
    if (!valid(handle) || slots_[handle.index].pins != 0) { return false; }
    auto& slot = slots_[handle.index];
    release(slot.value->pages);
    release(slot.value->image);
    slot.value.reset();
    if (++slot.generation == 0) { slot.generation = 1; }
    return true;
}

void HostCheckpointStore::pin(Handle handle) {
    if (!valid(handle)) { throw std::logic_error("context cache: pinning a stale checkpoint"); }
    ++slots_[handle.index].pins;
}

void HostCheckpointStore::unpin(Handle handle) noexcept {
    if (valid(handle) && slots_[handle.index].pins != 0) { --slots_[handle.index].pins; }
}

bool HostCheckpointStore::pinned(Handle handle) const noexcept {
    return valid(handle) && slots_[handle.index].pins != 0;
}

std::vector<HostCheckpointStore::Handle> HostCheckpointStore::handles() const {
    std::vector<Handle> out;
    for (std::uint32_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].value) { out.push_back(Handle{this, i, slots_[i].generation}); }
    }
    return out;
}

std::size_t HostCheckpointStore::size() const noexcept {
    return static_cast<std::size_t>(std::count_if(slots_.begin(), slots_.end(), [](const Slot& s) { return s.value.has_value(); }));
}

std::size_t HostCheckpointStore::footprint_bytes(std::span<const Handle> handles) const {
    std::unordered_set<std::uint32_t> slabs;
    for (const Handle handle : handles) {
        const auto& record = at(handle);
        slabs.insert(record.pages.begin(), record.pages.end());
        slabs.insert(record.image.begin(), record.image.end());
    }
    return slabs.size() * slab_bytes_;
}

std::size_t HostCheckpointStore::released_bytes(std::span<const Handle> handles) const {
    std::unordered_map<std::uint32_t, std::uint32_t> held;
    std::unordered_set<std::uint32_t> records;
    for (const Handle handle : handles) {
        if (!valid(handle) || slots_[handle.index].pins != 0) { return 0; }
        if (!records.insert(handle.index).second) { continue; }
        const auto& record = *slots_[handle.index].value;
        for (const std::uint32_t slab : record.pages) { ++held[slab]; }
        for (const std::uint32_t slab : record.image) { ++held[slab]; }
    }
    std::size_t slabs = 0;
    for (const auto& [slab, count] : held) { slabs += references_[slab] == count ? 1U : 0U; }
    return slabs * slab_bytes_;
}

std::vector<std::vector<HostCheckpointStore::Handle>>
HostCheckpointStore::release_sets(std::span<const Handle> eligible) const {
    std::vector<bool> allowed(slots_.size(), false);
    for (const Handle handle : eligible) {
        if (valid(handle) && slots_[handle.index].pins == 0) { allowed[handle.index] = true; }
    }
    std::vector<std::vector<std::uint32_t>> sets;
    const auto add = [&](std::vector<std::uint32_t> set) {
        if (std::find(sets.begin(), sets.end(), set) == sets.end()) { sets.push_back(std::move(set)); }
    };
    for (std::uint32_t index = 0; index < slots_.size(); ++index) {
        if (allowed[index]) { add({index}); }
    }
    // Every holder of each slab, in slot order.
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> holders;
    for (std::uint32_t index = 0; index < slots_.size(); ++index) {
        if (!slots_[index].value) { continue; }
        const auto& record = *slots_[index].value;
        for (const auto* list : {&record.pages, &record.image}) {
            for (const std::uint32_t slab : *list) {
                auto& entry = holders[slab];
                if (entry.empty() || entry.back() != index) { entry.push_back(index); }
            }
        }
    }
    for (auto& [slab, set] : holders) {
        if (set.size() < 2) { continue; }
        // A slab some other holder references (the lane, or one record listing it twice) is not
        // freed by releasing these records; such sets are still quoted through released_bytes.
        if (!std::all_of(set.begin(), set.end(), [&](std::uint32_t index) { return allowed[index]; })) { continue; }
        add(set);
    }
    std::vector<std::vector<Handle>> out;
    out.reserve(sets.size());
    for (const auto& set : sets) {
        std::vector<Handle> handles;
        for (const std::uint32_t index : set) { handles.push_back(Handle{this, index, slots_[index].generation}); }
        out.push_back(std::move(handles));
    }
    return out;
}

bool HostCheckpointStore::prefix(Handle earlier, Handle later) const {
    const auto& a = at(earlier);
    const auto& b = at(later);
    if (a.frontier > b.frontier || a.identity_tag != b.identity_tag ||
        a.identity->digests.at(a.frontier) != b.identity->digests.at(a.frontier)) {
        return false;
    }
    if (a.identity == b.identity) { return true; }
    const auto count = static_cast<std::ptrdiff_t>(a.frontier);
    return std::equal(a.identity->ledger.begin(), a.identity->ledger.begin() + count, b.identity->ledger.begin()) &&
           a.identity->prefix_identity.prefix_equals(b.identity->prefix_identity, a.frontier);
}

runtime::PreparedRecoveryLoss<HostCheckpointStore::Handle>
HostCheckpointStore::prepare_recovery_loss(std::span<const Handle> retained) const {
    return runtime::prepare_recovery_loss_table(
        retained, [this](Handle handle) { return valid(handle); },
        [this](Handle handle) { return at(handle).frontier; },
        [this](Handle earlier, Handle later) { return prefix(earlier, later); });
}

std::uint64_t HostCheckpointStore::recovery_loss(std::span<const Handle> removed,
                                                 std::span<const Handle> surviving) const {
    return runtime::checkpoint_recovery_loss(
        removed, surviving, [&](Handle handle) { return valid(handle); },
        [&](Handle handle) { return at(handle).frontier; },
        [&](Handle earlier, Handle later) { return prefix(earlier, later); });
}

} // namespace ninfer::models::qwen4_exp
