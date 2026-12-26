#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "core/device.h"

#include <array>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

std::optional<CheckpointHandle> ProgramImpl::detach_checkpoint(SequenceState& state) {
    const auto frontier = state.text_kv_valid;
    if (!frontier || !state.kv) { return std::nullopt; }
    // A layered restore may still be writing this lane's pages from the transfer stream, which
    // device.synchronize() does not drain. Once the pages belong to a checkpoint, a backup can drop
    // their Device replicas (prepare_backup) and recycle them under the gather kernels.
    retire_landing(state.lane);
    auto backing     = std::make_shared<PreparedCaptureBacking>();
    backing->digests = state.prefix_digests;
    backing->digests.truncate(frontier);
    backing->ledger.assign(state.ledger.begin(), state.ledger.begin() + frontier);
    backing->prefix_identity = state.prefix_identity;
    backing->prefix_identity.truncate(frontier);
    auto handle = reserve_checkpoint();
    if (!handle) { return std::nullopt; }
    if (state_store->role(state.state.read) == StateImageRole::ActiveMutable) {
        state_store->freeze(state.state.read);
    }
    // Acquire the new content owner before dropping this request's read lease. That lease may
    // be the only remaining owner after the original cache checkpoint has been evicted.
    state_store->retain_checkpoint_reference(state.state.read);
    if (state.state.fork_pending) {
        const auto source = state.state.read;
        state_store->abort_fork(source, state.state.write);
        if (!state_store->release(state.state.write)) {
            throw std::logic_error("unused fork could not be released");
        }
        state.state = {.read = source, .write = source};
    }
    text_kv_addresses->release_growth(state.kv->text);
    text_kv_addresses->set_checkpoint_requirement(state.kv->text, frontier);
    text_kv_addresses->deactivate(state.kv->text);
    if (state.kv->backend) {
        backend_kv_addresses->release_growth(*state.kv->backend);
        backend_kv_addresses->set_checkpoint_requirement(*state.kv->backend,
                                                         backend_kv_valid(state));
        backend_kv_addresses->deactivate(*state.kv->backend);
    }
    checkpoints[handle->index].value =
        CheckpointState{.kv                = state.kv,
                        .state             = state.state.read,
                        .identity          = std::move(backing),
                        .key               = {state.prefix_digests.at(frontier), frontier,
                                              requests[state.lane].base->prefix_identity_tag},
                        .frontier          = frontier,
                        .backend_frontier  = backend_kv_valid(state),
                        .rope_delta        = state.rope_delta,
                        .tail_hidden_valid = state.tail_hidden_valid,
                        .gap_maps          = gap_maps_through(state.gap_maps, frontier)};
    checkpoints[handle->index].reserved = false;
    state.kv.reset();
    state.state       = {};
    state.tail_hidden = {};
    return handle;
}

bool ProgramImpl::reserve_host_kv_transfers(ContextTransaction& tx, LogicalKVPageStore& pages,
                                            runtime::ContextResourceClass resource,
                                            std::span<const LogicalKVPageHandle> logical) {
    if (!host_kv_extents) { return false; }
    // One Host extent is a single contiguous arena run. A busy arena can hold enough bytes in
    // total yet no run big enough for every page, so the pages are placed in as few extents as fit.
    // The sizes tried on the way are not failures; only a placement that cannot be made counts.
    // pause_snapshot_places (core/host_arena_model.h) replays this chunking to answer whether a
    // pause snapshot fits before anything is evicted: change them together.
    HostContextArena::PlacementScope placement(*host_context_arena);
    const bool placed = reserve_in_chunks(
        logical,
        [&](std::span<const LogicalKVPageHandle> chunk) {
            return host_kv_extents->prepare(pages, chunk);
        },
        [&](HostKVExtentReservation&& destination, std::span<const LogicalKVPageHandle> chunk) {
            KVTransfer transfer;
            transfer.pages       = &pages;
            transfer.resource    = resource;
            transfer.drop_device = true;
            transfer.logical.assign(chunk.begin(), chunk.end());
            transfer.physical = host_kv_extents->device_sources(destination);
            transfer.host_destination.emplace(std::move(destination));
            tx.kv_transfers.push_back(std::move(transfer));
        });
    if (!placed) { placement.failed(); }
    return placed;
}

bool ProgramImpl::prepare_backup(ContextTransaction& tx, CheckpointState& record,
                                 bool shared_device) {
    if (!host_context_arena) { return false; }
    // Both copies already present cost no transfer. A source still read by another resident stays
    // resident; the paused record is an evictable reference, never a permanent Device pin.
    tx.preserve_state_device = shared_device && state_store->source_pins(record.state) != 0;
    if (!state_store->host_resident(record.state)) {
        auto transfer = state_store->reserve_device_to_host(record.state);
        if (transfer) { tx.state_transfer.emplace(std::move(*transfer)); }
        if (!tx.state_transfer) { return false; }
    }
    const auto collect = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                             KVAddressSpaceHandle address, runtime::ContextResourceClass resource) {
        std::vector<LogicalKVPageHandle> missing;
        for (std::uint32_t i = 0; i < addresses.mapped_pages(address); ++i) {
            const auto page = addresses.logical_page(address, i);
            if (!pages.device_resident(page) ||
                (shared_device && pages.active_address_references(page))) {
                continue;
            }
            if (pages.host_resident(page)) {
                if (!pages.drop_device_replica(page)) { return false; }
            } else {
                missing.push_back(page);
            }
        }
        return missing.empty() || reserve_host_kv_transfers(tx, pages, resource, missing);
    };
    if (!collect(*text_kv_addresses, *text_kv_pages, record.kv->text,
                 runtime::ContextResourceClass::MainKV)) {
        return false;
    }
    return !record.kv->backend ||
           collect(*backend_kv_addresses, *backend_kv_pages, *record.kv->backend,
                   runtime::ContextResourceClass::BackendKV);
}

bool ProgramImpl::pause_normalization_fits(std::uint32_t lane) const {
    const auto& state = sequences[lane];
    if (!is_masked_draft_backend(speculative_backend) || !state.kv ||
        state.dflash_context_frontier >= state.execution_frontier) {
        return true;
    }
    // start_pause drops the recovery coverage and, when the lane holds a permit, settles it before
    // reserving the Normalize unit. settle_unit gives back the lane's reserved growth and truncates
    // each address to its valid frontier, so the pages the unit needs may be exactly the ones the
    // permit held: count the address and the pool as they will be after that, not as they are now.
    // Nothing between here and the reservation takes pages from the pools (the capture
    // reservation and pending capture it drops only give pages back).
    const bool settles = requests[lane].permit.has_value();
    const auto fits = [&](const KVAddressSpaceStore& addresses, const LogicalKVPageStore& pages,
                          KVAddressSpaceHandle address, std::uint32_t valid,
                          std::uint32_t target) {
        const std::uint64_t mapped = addresses.mapped_pages(address);
        std::uint64_t kept         = mapped;
        std::uint64_t reserved     = addresses.reserved_growth_pages(address);
        std::uint64_t available    = pages.physical_pool().available_pages();
        if (settles) {
            kept = std::min<std::uint64_t>(mapped, kv_pages_for_frontier(valid));
            // The truncated pages' Device pages return to the pool when this address held their
            // only reference.
            for (auto i = static_cast<std::uint32_t>(kept); i < mapped; ++i) {
                const auto page = addresses.logical_page(address, i);
                if (pages.address_references(page) == 1 && pages.device_resident(page)) {
                    ++available;
                }
            }
            available += reserved;
            reserved = 0;
        }
        const std::uint64_t required = kv_pages_for_frontier(target);
        const std::uint64_t growth   = required > kept ? required - kept : 0;
        return growth <= reserved || growth - reserved <= available;
    };
    // The demand is next_unit's for ExecutionUnitKind::Normalize, with no recovery coverage.
    if (!fits(*text_kv_addresses, *text_kv_pages, state.kv->text, state.text_kv_valid,
              state.text_kv_valid)) {
        return false;
    }
    return !state.kv->backend ||
           fits(*backend_kv_addresses, *backend_kv_pages, *state.kv->backend,
                backend_kv_valid(state), backend_kv_cache() ? state.execution_frontier : 0);
}

bool ProgramImpl::start_pause(SequenceHandle handle, bool save_snapshot,
                              runtime::ExecutionTiming* observation, bool require_snapshot) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, observation);
    if (context_transaction_ || pending_transaction_) { return false; }
    if (!valid_sequence(handle)) { throw std::logic_error("pause has a stale sequence"); }
    const auto lane = ContractAccess::lane(handle).value;
    auto& state     = sequences[lane];
    auto& control   = requests[lane];
    // A chunk run in slices has advanced some layers' state in place: until its remaining slices
    // run there is no consistent frontier to save, so the lane cannot pause yet.
    if (control.prefill && control.prefill->slice.index != 0) { return false; }
    // A lossy scout keeps uncommitted pages and a half-advanced state slot: no consistent frontier.
    if (lane_refuses_pause(lane)) { return false; }
    if (control.lifecycle != Lifecycle::Active && control.lifecycle != Lifecycle::Prefilling &&
        control.lifecycle != Lifecycle::Replaying) {
        throw std::logic_error("pause requires a committed boundary");
    }
    if (require_snapshot) {
        // Refuse before anything is touched where the progress cannot be saved: a replaying lane
        // has no snapshot to keep, and a chunk part-way through a Vision item cannot be restored.
        if (control.lifecycle == Lifecycle::Replaying) { return false; }
        const std::uint32_t frontier = control.lifecycle == Lifecycle::Prefilling
                                           ? control.prefill->cursor
                                           : state.execution_frontier;
        if (control.base->vision_control_plan) {
            for (const auto& item : control.base->vision_control_plan->items) {
                if (item.token_begin < frontier && frontier < item.token_end) { return false; }
            }
        }
        // Nor is a snapshot whose Host copy would not fit: the backup below would fail, the
        // snapshot would be dropped and the request would recompute everything it had done.
        if (!pause_snapshot_fits(handle)) { return false; }
        // Nor one whose masked-draft Normalize unit has no Device pages: the snapshot below would
        // be dropped for the same reason.
        if (!pause_normalization_fits(lane)) { return false; }
    }
    timing.begin_wait();
    drain_prefill_pipeline(lane);
    device.synchronize();
    timing.end_wait();
    control.capture_reservation.reset();
    control.capture_prefilled = false;
    if (control.capture_pending) { skip_capture(handle); }
    control.recovery.reset();
    if (control.permit) { settle_unit(lane); }
    if (control.lifecycle == Lifecycle::Replaying) { save_snapshot = false; }
    if (save_snapshot && is_masked_draft_backend(speculative_backend) &&
        state.dflash_context_frontier < state.execution_frontier) {
        const std::array<ExecutionUnit, 1> units{{handle, ExecutionUnitKind::Normalize, 0}};
        const auto reservation = reserve_units(units);
        if (!reservation) {
            // With require_snapshot, pause_normalization_fits promised this reservation: a failure
            // is a broken invariant. The lane is past the point where it can be handed back
            // unchanged (its permit and recovery are gone), so the pause goes on without a
            // snapshot, which is correct output at the cost of a replay, and the Engine counts a
            // snapshot-less result of a snapshot-required pause and logs it.
            save_snapshot = false;
        } else {
            const std::array<std::uint32_t, 1> lanes{lane};
            const std::array<std::uint32_t, 1> begin{state.dflash_context_frontier};
            const std::array<std::uint32_t, 1> count{state.execution_frontier -
                                                     state.dflash_context_frontier};
            ensure_sequence_kv_mapped(state, state.execution_frontier,
                                      backend_kv_cache() ? state.execution_frontier : 0);
            enqueue_dflash_context_append(lanes, begin, count);
            timing.begin_wait();
            device.synchronize();
            timing.end_wait();
            state.dflash_context_frontier = state.execution_frontier;
            commit_sequence_kv(state, state.text_kv_valid, backend_kv_valid(state));
            settle_unit(lane);
        }
    }
    control.capture_reservation.reset();
    control.capture_prefilled = false;
    if (control.prefill && control.prefill->vision) {
        control.prefill->retired_vision_seconds += control.prefill->vision->elapsed_seconds();
        control.prefill->vision.reset();
    }
    if (control.replay) { control.replay->vision.reset(); }
    auto saved      = std::make_unique<ResumeStateImpl>();
    saved->owner    = this;
    saved->frontier = control.lifecycle == Lifecycle::Prefilling  ? control.prefill->cursor
                      : control.lifecycle == Lifecycle::Replaying ? control.replay_target
                                                                  : state.execution_frontier;
    if (control.lifecycle == Lifecycle::Replaying) {
        control.lifecycle = control.resume_lifecycle;
        control.replay.reset();
    }
    if (save_snapshot && control.base->vision_control_plan) {
        for (const auto& item : control.base->vision_control_plan->items) {
            if (item.token_begin < saved->frontier && saved->frontier < item.token_end) {
                save_snapshot = false;
                break;
            }
        }
    }
    if (save_snapshot && saved->frontier) { saved->snapshot = detach_checkpoint(state); }
    if (!saved->snapshot) {
        release_sequence_kv(state);
        release_sequence_state(state);
    }
    state.mtp_draft_count = 0;
    saved->sequence       = std::move(state);
    saved->control        = std::move(control);
    state                 = {};
    state.lane            = lane;
    control               = {};
    control.lifecycle     = Lifecycle::Pausing;
    ContextTransaction tx;
    tx.kind  = ContextOperationKind::Pause;
    tx.lane  = lane;
    tx.epoch = lane_epochs[lane];
    tx.paused.emplace(ResumeState(std::move(saved)));
    if (tx.paused->has_snapshot()) {
        auto& snapshot = checkpoint(*tx.paused->impl_->snapshot);
        // A paused request's copy may use the pause snapshot reserve; cached history may not.
        std::optional<HostContextArena::SnapshotScope> reserve;
        if (host_context_arena) { reserve.emplace(*host_context_arena); }
        if (!prepare_backup(tx, snapshot, true)) {
            // With require_snapshot, pause_snapshot_fits said this backup places: a failure here
            // (the fit model and the placement disagree, a replica drop or state reservation
            // failed) is a broken invariant. The lane is already detached, so neither a throw
            // nor a refusal would leave it consistent; the request replays (correct output) and
            // the Engine counts and logs the lost snapshot (prefill_yield_snapshot_losses).
            tx.state_transfer.reset();
            tx.kv_transfers.clear();
            if (!revoke_snapshot(*tx.paused)) {
                throw std::logic_error("failed pause snapshot could not be released");
            }
        }
    }
    context_transaction_.emplace(std::move(tx));
    auto& active = *context_transaction_;
    if (active.state_transfer) { enqueue_state_backup(active); }
    enqueue_context_transfers(active);
    return true;
}

ResumeState ProgramImpl::complete_pause(ContextTransaction& tx) {
    if (!tx.paused) { throw std::logic_error("pause operation lost its durable request"); }
    if (tx.paused->has_snapshot()) {
        const auto& record = checkpoint(*tx.paused->impl_->snapshot);
        if (!tx.preserve_state_device && state_store->device_resident(record.state) &&
            !state_store->drop_device_replica(record.state)) {
            throw std::logic_error("paused state is still Device-pinned");
        }
    }
    requests[tx.lane]       = {};
    sequences[tx.lane]      = {};
    sequences[tx.lane].lane = tx.lane;
    invalidate_lane(tx.lane);
    return std::move(*tx.paused);
}
} // namespace ninfer::models::qwen3_5::detail
