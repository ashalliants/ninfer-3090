#pragma once

// Adapted from NInfer-all 0dcb1da9 src/core/device_snapshot.h (Apache-2.0).

#include "core/arena.h"
#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer {

// A suspend failed part way and the memory it had already released could not be put back. The
// model is left suspended, its contents still held in the snapshots, so a resume can retry the
// restore; it must not be treated as resident.
class ResidencyRollbackError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Device bytes copied out to host memory and back to the same addresses: what a suspended model
// keeps of its device state while the physical memory behind it is released.
//
// Pageable memory is allocated per capture, sized to what it holds, and freed once the copy is back
// on the device, so a suspend costs host memory only while the model is suspended. Transfers then
// go through a small ring of page-locked staging buffers whose host copies overlap the next DMA.
// Pinned memory is one page-locked block reserved up front: the device copies straight into it, at
// full bus speed, and the block stays allocated for the life of the snapshot.
class DeviceSnapshot {
public:
    enum class Memory : std::uint8_t { Pageable, Pinned };

    // One device range to preserve, on the device of pipeline rank `rank`.
    struct Range {
        std::size_t rank  = 0;
        void* address     = nullptr;
        std::size_t bytes = 0;
    };

    struct Stats {
        std::size_t bytes = 0;
        double seconds    = 0.0;
    };

    // `pinned_capacity` sizes the reserved block in Pinned mode and must be zero otherwise.
    DeviceSnapshot(Memory memory, std::size_t pinned_capacity = 0);
    ~DeviceSnapshot();

    DeviceSnapshot(const DeviceSnapshot&)            = delete;
    DeviceSnapshot& operator=(const DeviceSnapshot&) = delete;
    DeviceSnapshot(DeviceSnapshot&&) noexcept;
    DeviceSnapshot& operator=(DeviceSnapshot&&) noexcept;

    [[nodiscard]] Memory memory() const noexcept;
    // Bytes the snapshot holds, zero when empty.
    [[nodiscard]] std::size_t bytes() const noexcept;
    // Host bytes allocated for it: the pinned reservation, or the pageable copy while one exists.
    [[nodiscard]] std::size_t host_capacity_bytes() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    // Copies every range to host memory, replacing what the snapshot held. Ranges are copied on
    // their rank's transfer stream; the call returns once every copy is complete. The caller has
    // drained all work that writes them. On failure it waits for the copies it had queued and
    // leaves the snapshot empty; a capture can then be tried again.
    Stats capture(DeviceContext& device, std::span<const Range> ranges);

    // Copies the captured bytes back to the addresses they came from and waits for the copies. The
    // host copy survives a failure, so a restore can be retried once the device memory is back. A
    // failed restore waits for the copies it had queued before it throws, so the caller may release
    // the destination memory at once.
    Stats restore(DeviceContext& device);

    // Frees the host copy (a pinned reservation stays reserved and becomes empty).
    void clear() noexcept;

private:
    struct Impl;

    void transfer(DeviceContext& device, bool to_host);

    std::unique_ptr<Impl> impl_;
};

// The CUDA runtime calls a snapshot transfer issues for its copies and their completion events.
// Production always uses the real runtime; this table exists so a fault-injection test can make one
// of them fail on demand (ScopedSnapshotTransferOps) and check that a failed capture or restore
// leaves no copy in flight and can be retried. Not thread-safe to swap: a test swaps it while no
// snapshot is transferring.
struct SnapshotTransferOps {
    cudaError_t (*memcpy_async)(void* destination, const void* source, std::size_t bytes,
                                cudaMemcpyKind kind, cudaStream_t stream);
    cudaError_t (*event_record)(cudaEvent_t event, cudaStream_t stream);
    cudaError_t (*event_synchronize)(cudaEvent_t event);
};

[[nodiscard]] SnapshotTransferOps real_snapshot_transfer_ops() noexcept;
[[nodiscard]] SnapshotTransferOps& snapshot_transfer_ops() noexcept;

// Installs `ops` for its lifetime and puts the previous table back.
class ScopedSnapshotTransferOps {
public:
    explicit ScopedSnapshotTransferOps(const SnapshotTransferOps& ops) noexcept
        : previous_(snapshot_transfer_ops()) {
        snapshot_transfer_ops() = ops;
    }

    ~ScopedSnapshotTransferOps() { snapshot_transfer_ops() = previous_; }

    ScopedSnapshotTransferOps(const ScopedSnapshotTransferOps&)            = delete;
    ScopedSnapshotTransferOps& operator=(const ScopedSnapshotTransferOps&) = delete;

private:
    SnapshotTransferOps previous_;
};

} // namespace ninfer
