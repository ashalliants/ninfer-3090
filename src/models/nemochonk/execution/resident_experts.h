#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// Resident expert mode: every routed-expert record is addressable from the device at once, so a forward call never
// sends expert ids to the host and a decode round can be one CUDA graph. The hottest records live in device frames,
// every other one in pinned, mapped host memory (a RAM slot the experts kernel reads over PCIe in place). Nothing is
// kept twice (expert_placement.h). The alternative, when the RAM does not hold every record, is the file-backed cache
// (dsv4::FileExpertSource), which synchronizes once per MoE block.
//
// Device side:
//   table      I64 [banks][experts]: each record's address (its frame, or its slot's mapped address); always complete.
//              The experts kernel reads table + bank * experts as its record_ptrs.
//   route log  I32 [banks][top_k * max_columns]: the router of bank b writes its ids [top_k, T] at b's row, in place
//              (graph-safe: fixed addresses, no copy); after the call the used part goes to a pinned host twin.
//
// Round boundaries (before_call, at the start of every forward call; after_call at its end):
//   1. the previous call's route log, if its download has completed (the Program reads the logits, which waits for
//      the call, so a decode round's always has), steps the placement policy; a log not yet downloaded is skipped;
//   2. moves whose copies have completed are published: the host table switches the record to its new place and the
//      old place becomes free;
//   3. new moves are planned into places freed at this or an earlier boundary;
//   4. the table, if it changed, is uploaded on the compute stream by the SMs (upload_pinned: it does not queue behind
//      the copy engines' promotions); an event recorded after it is what the copies wait for, so they start only
//      after every call enqueued before this boundary (the last readers of the places they write) has finished;
//   5. promotions copy slot -> frame on one copy stream, demotions frame -> slot on another (disjoint places, both
//      directions of the bus at once); an event per stream marks the batch, published at a later boundary.
// A record is visible at its new place only after its copy has completed, and outputs are placement-invariant (the
// kernel reads the same bytes from either place), so the timing of a move never changes a result.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "models/dsv4/model.h"
#include "models/nemochonk/execution/expert_placement.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::nemochonk {

struct ResidentExpertOptions {
    std::uint32_t top_k       = 0; // routed entries per column
    std::int32_t max_columns  = 0; // the widest forward call (sizes the route log)
    std::uint32_t spare_slots = 16;
    std::uint32_t moves_per_call      = 8;
    std::uint32_t admissions_per_call = 8;
    std::uint32_t halving_period      = 0;
};

class ResidentExperts {
public:
    struct Stats {
        std::uint64_t calls = 0, logs_observed = 0, logs_skipped = 0;
        std::uint64_t routed = 0, hits = 0, promotions = 0, demotions = 0;
    };

    // Allocates the table and the route log only (small); allocate() and load() add the records. `reader` and the
    // banks' file layout (artifact_offset, record_stride) must outlive this.
    ResidentExperts(const artifact::Reader& reader, std::span<const dsv4::ExpertBank> banks, std::uint32_t experts,
                    const ResidentExpertOptions& options);
    ~ResidentExperts();
    ResidentExperts(const ResidentExperts&)            = delete;
    ResidentExperts& operator=(const ResidentExperts&) = delete;

    // The record stride of the largest bank: what a frame and a slot hold.
    [[nodiscard]] std::uint64_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] std::uint32_t keys() const noexcept { return banks_count_ * experts_; }
    // Pinned bytes of the slots for `frames` frames (whole slots: what allocate(frames) pins).
    [[nodiscard]] std::uint64_t pinned_bytes_for(std::uint32_t frames) const noexcept;

    // Allocates `frames` device frames (clamped to the record count) and the RAM slots for every other record.
    // Throws std::runtime_error naming the size when either allocation fails (nothing stays allocated then).
    void allocate(std::uint32_t frames);
    // Reads every record from the artifact into its initial place, bank after bank in file order, then uploads the
    // complete table. `progress(done, total)` reports bytes. Synchronizes `stream`.
    void load(const std::function<void(std::uint64_t, std::uint64_t)>& progress, cudaStream_t stream);

    // The forward's views. route_ids: where bank b's router writes its ids for a call of T columns (I32 [top_k, T]).
    // record_table: bank b's I64 [experts] addresses (fixed; contents change only at boundaries).
    [[nodiscard]] Tensor route_ids(std::uint32_t bank, std::int32_t columns) const;
    [[nodiscard]] Tensor record_table(std::uint32_t bank) const;

    // The boundary before a call (see above) and the route log's download after it.
    void before_call(cudaStream_t stream);
    void after_call(std::int32_t columns, cudaStream_t stream);
    // Waits for every copy in flight and publishes it (shutdown, tests). Uploads the table on `stream` if it changed.
    void drain(cudaStream_t stream);

    [[nodiscard]] std::uint32_t frames() const noexcept { return placement_ ? placement_->frames() : 0; }
    [[nodiscard]] std::uint32_t slots() const noexcept { return placement_ ? placement_->slots() : 0; }
    [[nodiscard]] std::uint64_t frame_bytes() const noexcept { return std::uint64_t(frames()) * slot_bytes_; }
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept { return std::uint64_t(slots()) * slot_bytes_; }
    // Device bytes besides the frames: the table and the route log.
    [[nodiscard]] std::uint64_t table_bytes() const noexcept { return table_device_.bytes + route_device_.bytes; }
    [[nodiscard]] Stats stats() const;
    [[nodiscard]] const ExpertPlacement* placement() const noexcept { return placement_.get(); }

private:
    struct Batch {
        std::vector<ExpertPlacement::Move> moves;
        cudaEvent_t up   = nullptr; // promotions done
        cudaEvent_t down = nullptr; // demotions done
    };
    void release() noexcept;
    const std::uint8_t* frame_address(std::uint32_t frame) const noexcept;
    std::uint8_t* slot_host(std::uint32_t slot) const noexcept;
    const std::uint8_t* slot_device(std::uint32_t slot) const noexcept;
    void set_entry(std::uint32_t key);
    void publish();
    void upload_table(cudaStream_t stream);
    cudaEvent_t take_event();

    const artifact::Reader& reader_;
    std::vector<dsv4::ExpertBank> banks_;
    std::uint32_t banks_count_ = 0, experts_ = 0;
    ResidentExpertOptions options_;
    std::uint64_t slot_bytes_ = 0;
    std::size_t route_stride_ = 0; // ints per bank in the route log
    std::unique_ptr<ExpertPlacement> placement_;

    // Frames and slots come in chunks (one huge pinned or device allocation is what drivers refuse first).
    static constexpr std::uint32_t kChunkRecords = 256;
    std::vector<DeviceBuffer> frame_chunks_;
    struct SlotChunk {
        std::uint8_t* host   = nullptr;
        std::uint8_t* device = nullptr;
    };
    std::vector<SlotChunk> slot_chunks_;

    DeviceBuffer table_device_;
    PinnedHostBuffer table_host_;
    bool table_dirty_ = false;
    DeviceBuffer route_device_;
    PinnedHostBuffer route_host_;
    std::int32_t route_columns_ = 0; // the columns of the download in flight (0: none)
    cudaEvent_t route_event_ = nullptr, table_event_ = nullptr, boundary_event_ = nullptr;
    cudaStream_t up_stream_ = nullptr, down_stream_ = nullptr;
    std::vector<Batch> in_flight_;
    std::vector<cudaEvent_t> spare_events_;
    std::vector<ExpertPlacement::Move> planned_;
    Stats stats_;
};

} // namespace ninfer::models::nemochonk
