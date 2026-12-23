#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// Resident expert mode: every routed-expert record is addressable from the device at once, so a forward call never
// sends expert ids to the host and a decode round can be one CUDA graph. Two placements:
//
// Inclusive (allocate() pinned a home in RAM for every record, or for all but ExpertPlacement::max_homeless): the device frames are a cache of the homes, run by the
// device itself (ops::nemochonk_cache_experts, after each MoE block's router): a routed record without a frame is
// copied once, straight into the frame of the coldest record the call does not route, whose home is still there, so
// nothing is copied back. A record without a home stays in its frame until it is the coldest; it then takes the home of
// the most-used record in a frame, which stays instead. No host policy, no moves between calls, no table upload; the frames start empty.
//
// Exclusive (less RAM), the rest of this comment. The hottest records live in device frames,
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
//
// Partial residency (allocate() pinned fewer slots than records outside the frames): the other records stay in the
// artifact file with a null table entry, and the forward calls fault_in() after each MoE block's router. Its kernel
// (ops::nemochonk_expert_faults) returns at once when every routed record has a place; otherwise it posts the missing
// ones to a mailbox in mapped pinned memory and waits on the device while a host thread here (the fault server)
// evicts a slot's record for each (ExpertPlacement::fault), reads it from the file into that slot, and replies with
// the table updates, which the kernel writes before the experts read the table. So a decode round stays one CUDA
// graph with no host synchronization, and only a round that routes a record from the file waits for it.
//   The server writes slots on the host, not in stream order, so it only ever takes a slot it has just evicted: when a
//   request arrives every call before it on the stream has finished and the evicted record's entry is nulled before
//   the stream goes on, so nothing can still read that slot. Slots freed at a boundary (a completed promotion) could
//   still be read by a call enqueued before it; only the moves, whose copies wait for those calls, use them.
//   The server spins only while a call is in flight (between before_call and the completion of the last after_call's
//   event) and sleeps otherwise.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/host_worker_pool.h"
#include "core/tensor.h"
#include "models/dsv4/model.h"
#include "models/nemochonk/execution/expert_placement.h"

#include <cuda_runtime.h>

#include "ninfer/ops/nemochonk_moe.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::models::nemochonk {

struct ResidentExpertOptions {
    std::uint32_t top_k       = 0; // routed entries per column
    std::int32_t max_columns  = 0; // the widest forward call (sizes the route log)
    // Moves per boundary and the slots they cycle through. A promotion's slot is free only once its copy completes,
    // so the moves run at about spare_slots / 2 a call. On the real model 16 spare slots capped one lane at 8 moves a
    // round and 80% VRAM hits; one lane needs 32 to 40 moves a round. Four lanes asking different questions need 128:
    // 36%, 56% and 70% of routed records in VRAM with 8, 64 and 128 (190, 140 and 108 ms a round); 256 and 512 moved
    // more records for 73% but ran slower (117 and 119 ms).
    std::uint32_t spare_slots         = 256;
    std::uint32_t moves_per_call      = 128;
    std::uint32_t admissions_per_call = 128;
    std::uint32_t halving_period      = 0;
    // Partial residency: threads that read one fault's records from the artifact (the server is one of them).
    std::uint32_t read_threads = 4;
    // VRAM slots a MoE block's routed records in RAM are copied into before the experts read them
    // (ops::nemochonk_stage_misses), so their PCIe reads run with many bytes in flight; past them a record is read
    // in place. 0: every RAM record is read in place.
    std::uint32_t staging_records = 32;
    // Inclusive placement: the half-life of a record's use count, in forward calls. On routes recorded from four real
    // prompts, 64 to 256 miss within 2% of each other (and 26 scoring formulas do too).
    std::uint32_t count_half_life = 128;
    // Whether prefetch() starts the copies early (false: stage() does it all, for measurements).
    bool prefetch = true;
    // Entries per column of guess() (0: no guesses). On four real lanes 0, 2, 3, 4, 5, 6 and 8 took 47.7, 45.9, 43.8, 43.7 to
    // 45.2, 45.6, 44.7 and 47.0 ms a round: past 4 the wrong copies delay the right ones.
    std::uint32_t guess_k = 4;
};

// How many RAM slots allocate() pins.
struct ResidentSlotBudget {
    // The inclusive placement: pin a home for every record, or max_slots of them; needs at least one bank's experts of
    // frames. When a pin fails part way and partial_on_failure is set, it goes on with the homes it has if at most
    // ExpertPlacement::max_homeless records lack one, and otherwise as an exclusive placement in what was pinned.
    bool inclusive = false;
    std::uint32_t max_slots = 0;     // at most this many (0: one per record outside the frames, plus the spare ones)
    // When pinning fails part way: keep what was pinned, less give_back_bytes for the rest of the system, as a partial
    // placement (if that is at least ExpertPlacement::min_partial_slots) instead of throwing.
    bool partial_on_failure      = false;
    std::uint64_t give_back_bytes = 0;
};

class ResidentExperts {
public:
    struct Stats {
        std::uint64_t calls = 0, logs_observed = 0, logs_skipped = 0;
        std::uint64_t routed = 0, hits = 0; // distinct (bank, expert) uses; of those, in a frame already
        std::uint64_t guessed = 0;    // inclusive placement: records copied on a guess
        std::uint64_t home_swaps = 0; // inclusive placement: records without a home that left their frame
        std::uint64_t promotions = 0, demotions = 0, drops = 0; // exclusive placement
        std::uint64_t fault_requests = 0, faults = 0; // partial residency: requests served, records read from the file
        double fault_seconds = 0;                      // host time serving them (the stream waited as long)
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

    // Allocates `frames` device frames (clamped to the record count) and the RAM slots for every other record, or as
    // `budget` allows (a partial placement, which starts the fault server). Throws std::runtime_error naming the size
    // when an allocation fails beyond what the budget accepts (nothing stays allocated then).
    void allocate(std::uint32_t frames, const ResidentSlotBudget& budget = {});
    // Reads every record from the artifact into its initial place, bank after bank in file order, then uploads the
    // complete table. `progress(done, total)` reports bytes. Synchronizes `stream`.
    void load(const std::function<void(std::uint64_t, std::uint64_t)>& progress, cudaStream_t stream);

    // The forward's views. route_ids: where bank b's router writes its ids for a call of T columns (I32 [top_k, T]).
    // record_table: bank b's I64 [experts] addresses (fixed; contents change only at boundaries).
    [[nodiscard]] Tensor route_ids(std::uint32_t bank, std::int32_t columns) const;
    [[nodiscard]] Tensor record_table(std::uint32_t bank) const;
    // The table bank `bank`'s experts read for the call whose routed ids are `ids` (route_ids), after fault_in:
    // record_table(bank) itself in the inclusive placement (every routed record is in a frame then) and without staging, else a copy naming staged VRAM copies of the routed records in RAM
    // (valid until the next block's stage on the same stream).
    [[nodiscard]] Tensor stage(std::uint32_t bank, const Tensor& ids, cudaStream_t stream);

    // Inclusive placement: starts bank `bank`'s cache step on a second stream, behind everything enqueued on `stream` so
    // far (the router that wrote `ids`, and the last readers of the frames it may overwrite: the previous block's
    // experts), so the missing records cross PCIe while `stream` goes on with the block's mixer; stage() for the same
    // bank then only makes `stream` wait for it. Nothing in between may read a frame. Works inside a graph capture of `stream`
    // (both events are recorded and waited for within it). Does nothing in an exclusive placement.
    void prefetch(std::uint32_t bank, const Tensor& ids, cudaStream_t stream);

    // Inclusive placement: starts copying the records `ids` (guess_ids(bank, columns), written on `stream`) guesses bank
    // `bank`'s next route will name, on prefetch()'s stream and behind its work. `stream` never waits for it by itself:
    // the bank's own prefetch() or stage() must follow in the same call. A guess changes where records are, never which
    // are read or their bytes.
    void guess(std::uint32_t bank, const Tensor& ids, cudaStream_t stream);
    [[nodiscard]] bool guesses() const noexcept { return inclusive() && options_.prefetch && options_.guess_k != 0; }
    [[nodiscard]] Tensor guess_ids(std::uint32_t bank, std::int32_t columns) const; // I32 [guess_k, T]

    // Joins a step that prefetch() started and no stage() waited for (a call that failed between the two). A capture
    // needs it before it ends: a stream left forked fails cudaStreamEndCapture. abandon_call does it for eager calls.
    void settle_prefetch(cudaStream_t stream) noexcept;

    // The step after bank `bank`'s router writes `ids` (route_ids) in a partial placement: faults in the routed records
    // the table lacks (see above). Nothing to enqueue when every record has a place.
    void fault_in(std::uint32_t bank, const Tensor& ids, cudaStream_t stream);
    // How pinning the RAM slots failed part way (empty: it did not).
    [[nodiscard]] const std::string& pin_note() const noexcept { return pin_note_; }
    [[nodiscard]] bool inclusive() const noexcept { return cache_.table != nullptr; }
    [[nodiscard]] bool partial() const noexcept { return placement_ && placement_->partial(); }

    // The boundary before a call (see above) and the route log's download after it. A call that fails between the
    // two ends with abandon_call instead, so the fault server does not wait for an end that never comes.
    void before_call(cudaStream_t stream);
    void after_call(std::int32_t columns, cudaStream_t stream);
    void abandon_call(cudaStream_t stream) noexcept;
    // Waits for every copy in flight and publishes it (shutdown, tests). Uploads the table on `stream` if it changed.
    void drain(cudaStream_t stream);

    [[nodiscard]] std::uint32_t frames() const noexcept { return inclusive() ? static_cast<std::uint32_t>(cache_.frame_count) : placement_ ? placement_->frames() : 0; }
    [[nodiscard]] std::uint32_t slots() const noexcept { return inclusive() ? homes_ : placement_ ? placement_->slots() : 0; }
    [[nodiscard]] std::uint64_t frame_bytes() const noexcept { return std::uint64_t(frames()) * slot_bytes_; }
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept { return std::uint64_t(slots()) * slot_bytes_; }
    // Device bytes besides the frames: the table and the route log.
    [[nodiscard]] std::uint64_t table_bytes() const noexcept {
        return table_device_.bytes + route_device_.bytes + staging_.bytes + staged_table_.bytes + staging_scratch_.bytes + host_ranges_.bytes + cache_state_.bytes;
    }
    // The staging slots' device bytes for `options` (what the constructor allocates for them).
    [[nodiscard]] static std::uint64_t staging_bytes(const ResidentExpertOptions& options, std::uint64_t slot_bytes) noexcept {
        return std::uint64_t(options.staging_records) * slot_bytes;
    }
    [[nodiscard]] Stats stats() const;
    // The last call's routed ids, bank after bank ([banks][columns][top_k], -1 where there is none), once the caller
    // has waited for that call (its logits): what the bench's --routes records for policy studies.
    void last_routes(std::int32_t columns, std::vector<std::int32_t>& out) const;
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
    [[nodiscard]] const std::uint8_t* address(std::uint32_t key) const noexcept;
    void make_inclusive(std::uint32_t frames, std::uint32_t homes);
    void load_inclusive(const std::function<void(std::uint64_t, std::uint64_t)>& progress, cudaStream_t stream);
    void cache_step(std::uint32_t bank, const Tensor& ids, cudaStream_t stream);
    void serve_faults();
    void serve(std::uint32_t request);
    void stop_server() noexcept;
    void publish();
    void start_copies(cudaStream_t stream); // the planned moves' copies, after every call enqueued so far
    void queue_settling(cudaStream_t stream); // freed_ behind the table upload just enqueued
    void settle_ready();                      // the settling slots whose event has completed (mutex_ held)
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
    // The staging copy's blocks: four per SM of an RTX 3090 (82 SMs), enough loads in flight to fill PCIe.
    static constexpr int kStageCopyBlocks = 328;
    // The cache step's: it runs beside the mixer, which needs the SMs. 8, 16, 24, 32, 82 and 328 blocks gave one lane 18.9,
    // 19.1, 20.0, 20.2, 21.3 and 21.2 ms a round and four 53.0, 51.3, 52.0, -, - and 57.0.
    static constexpr int kCacheCopyBlocks = 16;
    std::vector<DeviceBuffer> frame_chunks_;
    struct SlotChunk {
        std::uint8_t* host   = nullptr;
        std::uint8_t* device = nullptr;
    };
    std::vector<SlotChunk> slot_chunks_;
    std::string pin_note_;

    DeviceBuffer table_device_;
    PinnedHostBuffer table_host_;
    // Staging (options_.staging_records): the slots, the staged table, the sources and count, and the RAM slot
    // chunks' [begin, end) device ranges (set by allocate()).
    ops::NemochonkExpertCache cache_; // the inclusive placement (table null: not in use); its arrays in cache_state_
    DeviceBuffer cache_state_;
    std::uint32_t homes_ = 0;
    std::vector<std::int32_t> initial_; // where load() puts each record: its home slot, or -1 - frame
    bool guessing_ = false;     // up_stream_ has a guess no later step has joined
    DeviceBuffer guess_device_; // guess_ids(): a view per bank, since a bank's guess may still be read when the next is written
    std::int64_t prefetched_ = -1;                              // the bank whose step runs on up_stream_, -1: none
    cudaEvent_t fork_event_ = nullptr, join_event_ = nullptr; // prefetch(): what its step follows; its end
    DeviceBuffer staging_, staged_table_, staging_scratch_, host_ranges_;
    int host_range_count_ = 0;
    bool table_dirty_ = false;
    DeviceBuffer route_device_;
    PinnedHostBuffer route_host_;
    std::int32_t route_columns_ = 0; // the columns of the download in flight (0: none)
    cudaEvent_t route_event_ = nullptr, table_event_ = nullptr, boundary_event_ = nullptr;
    cudaStream_t up_stream_ = nullptr, down_stream_ = nullptr;
    std::vector<Batch> in_flight_;
    std::vector<cudaEvent_t> spare_events_;
    // Slots completed promotions freed (slot, release serial): the faults may write them once every call that could
    // read them has finished, which an event after the next table upload tells (ExpertPlacement::settle).
    struct Settling {
        cudaEvent_t event = nullptr;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> slots;
    };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> freed_;
    std::vector<Settling> settling_; // oldest first
    std::vector<ExpertPlacement::Move> planned_;
    Stats stats_;

    // The placement, the host table and the stats are shared with the fault server.
    mutable std::mutex mutex_;
    // Partial residency's fault server.
    ops::NemochonkExpertFaultMailbox* mailbox_host_   = nullptr; // mapped pinned
    ops::NemochonkExpertFaultMailbox* mailbox_device_ = nullptr;
    DeviceBuffer sequence_;                                       // the kernel's request counter
    std::uint32_t served_ = 0;                                    // the last request answered
    std::unique_ptr<HostWorkerPool> read_pool_; // the read threads beside the server; null for one thread
    std::thread server_;
    std::atomic<bool> stop_{false};
    std::mutex wake_mutex_;
    std::condition_variable wake_;
    std::atomic<std::uint64_t> started_{0}, recorded_{0}; // calls begun; calls whose end event is recorded
    cudaEvent_t call_end_ = nullptr;
    std::string fault_error_; // the server's failure, rethrown by the next before_call (guarded by mutex_)
};

} // namespace ninfer::models::nemochonk
