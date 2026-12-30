#pragma once

#include "core/wide_math.h"
#include "runtime/contract/host_placement.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/context_cache/prefix_index.h"
#include "runtime/engine/context_cache/recovery_loss.h"
#include "runtime/engine/context_cache/types.h"
#include "ninfer/card_profile.h"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Policy owns bounded logical continuations. Native owns checkpoint contents and every byte.
template <class Model>
class ResourceManager {
public:
    using Program    = typename Model::Program;
    using Base       = typename Model::RequestBasePlan;
    using Handle     = typename Model::CheckpointHandle;
    using Source     = typename Model::SourceCandidate;
    using SessionKey = typename Model::CacheSessionKey;
    using OwnerToken = ContinuationOwnerToken;

    using DemandKey =
        typename decltype(std::declval<const Base&>().prefix_shortlist_key(0))::value_type;

    // Optional writes carry only their own demand evidence. Necessary execution has no
    // admission restriction. The request owns base for the lifetime of the reclaim decision.
    struct Admission {
        CacheRetentionPriority priority;
        CacheRetentionPriority demand;
        const Base* base       = nullptr;
        std::uint32_t frontier = 0;
        std::optional<Handle> checkpoint;
        std::vector<Handle> sources;
    };

    struct ReclaimCursor {
        struct Victim {
            Handle handle;
            CacheRetentionPriority priority;
            CacheRetentionPriority demand;
        };

        struct OwnerProtection {
            OwnerToken owner;
            CacheRetentionPriority priority;
            std::uint32_t proven_frontier;
            std::vector<Handle> points;
        };

        // Fixed membership, order and writeback rights for one decision. Native residency
        // supplies progress; a history may still have other pages needed by a later shortage.
        std::vector<Victim> victims;
        std::vector<OwnerProtection> owners;
        std::optional<Admission> admission;
        std::optional<std::uint64_t> gain_limit;
        std::uint64_t sacrificed = 0;
        ReclaimRights rights;
    };

    struct SourceChoice {
        Source source;
        OwnerToken owner           = 0;
        std::uint64_t shared_entry = 0;
        bool take_over             = false;
        std::optional<OwnerToken> resume_owner;
        bool session_hint               = false;
        std::uint64_t publication_order = 0;
        std::uint64_t ordinal           = 0;
    };

    explicit ResourceManager(bool enabled, ContextMachineCostModel costs)
        : enabled_(enabled), costs_(std::move(costs)) {}

    [[nodiscard]] std::uint64_t prefill_ns(PrefillWork work) const noexcept {
        return costs_.prefill_ns(work);
    }

    // The ranking cost of a prepared source: its transfers plus the prefill it leaves.
    [[nodiscard]] std::uint64_t source_cost_ns(const Source& source) const noexcept {
        const auto transfer = price_context_transfer_requirements(costs_, source.transfers);
        const auto prefill  = costs_.prefill_ns(source.remaining_work);
        return transfer > UINT64_MAX - prefill ? UINT64_MAX : transfer + prefill;
    }

    // Reading a stored image of `image_bytes` back into the Host tier, then binding one of its
    // checkpoints: what resuming from the durable store costs before the prefill it leaves. The
    // read is the whole serialized image (every checkpoint it holds is read and imported); the
    // upload is `upload`, the transfers admission makes to bind the selected checkpoint once it is
    // Host-resident (its State image and KV pages up to its frontier, with their copy count),
    // priced exactly as source_cost_ns prices a cache source's transfers.
    [[nodiscard]] std::uint64_t
    store_restore_ns(std::uint64_t image_bytes,
                     std::span<const ContextTransferRequirement> upload) const noexcept {
        const auto read = costs_.store_read_ns(image_bytes);
        const auto copy = price_context_transfer_requirements(costs_, upload);
        return read > UINT64_MAX - copy ? UINT64_MAX : read + copy;
    }

    // The same without the selected checkpoint's transfers (a Program that cannot say them before
    // import): the whole image as one HostToDevice copy.
    [[nodiscard]] std::uint64_t store_restore_ns(std::uint64_t image_bytes) const noexcept {
        const std::array upload{ContextTransferRequirement{
            .resource  = ContextResourceClass::State,
            .direction = ContextTransferDirection::HostToDevice,
            .units     = image_bytes,
            .work      = {.payload_bytes = image_bytes, .copy_operations = 1}}};
        return store_restore_ns(image_bytes, upload);
    }

    void observe_store_read(std::uint64_t image_bytes, std::uint64_t nanoseconds) noexcept {
        costs_.observe_store_read(image_bytes, nanoseconds);
    }

    [[nodiscard]] const ContextMachineCostModel& costs() const noexcept { return costs_; }

    // Whether the index holds a valid checkpoint whose prefix this plan starts with that makes the
    // conversation cached: a private (non-SharedPrefix) record, or a SharedPrefix one deeper than
    // `shared_deeper_than` (past the product prompt: an earlier turn's shared boundary). Read-only
    // (no pruning, no source preparation); a shortlist match that exact verification would reject
    // only errs towards true.
    [[nodiscard]] bool has_conversation_match(Program& program, const Base& base,
                                              std::uint32_t shared_deeper_than) const {
        if (!enabled_) { return false; }
        for (const auto handle : index_.matches(program, base)) {
            if (!program.valid_checkpoint(handle)) { continue; }
            const auto metadata = program.checkpoint_metadata(handle);
            if (metadata.frontier == 0) { continue; }
            if (metadata.role != CheckpointRole::SharedPrefix ||
                metadata.frontier > shared_deeper_than) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::vector<SourceChoice>
    candidates(Program& program, const Base& base, std::uint32_t maximum_frontier = UINT32_MAX,
               std::optional<OwnerToken> own_resume = std::nullopt, std::uint64_t request = 0,
               std::uint64_t publication_order = UINT64_MAX) {
        prune(program);
        std::vector<SourceChoice> result;
        if (enabled_) {
            for (const auto handle : index_.matches(program, base)) {
                if (program.checkpoint_metadata(handle).frontier > maximum_frontier) { continue; }
                for (const auto& owner : owners_) {
                    const auto point =
                        std::find_if(owner.points.begin(), owner.points.end(),
                                     [&](const auto& p) { return p.handle == handle; });
                    if (point == owner.points.end()) { continue; }
                    const auto& advice = base.context_cache();
                    const bool take =
                        own_resume
                            ? *own_resume == owner.token
                            : !owner.active && owner.publication_order <= publication_order &&
                                  (!owner.session || (advice.update_session_index &&
                                                      advice.session_key == owner.session));
                    result.push_back(
                        {.source            = Source{.checkpoint = handle},
                         .owner             = owner.token,
                         .take_over         = take,
                         .resume_owner      = own_resume,
                         .session_hint      = owner.session && owner.session == advice.session_key,
                         .publication_order = owner.publication_order,
                         .ordinal           = owner.token});
                }
                for (const auto& shared : shared_) {
                    if (shared.handle != handle) { continue; }
                    result.push_back({.source       = Source{.checkpoint = handle},
                                      .shared_entry = shared.ordinal,
                                      .resume_owner = own_resume,
                                      .ordinal      = shared.ordinal});
                }
            }
        }
        result.push_back({.source = Source{}, .resume_owner = own_resume});
        if (const auto* waiting = find_waiting(request);
            waiting && waiting->choice.source.checkpoint &&
            contains(waiting->held, *waiting->choice.source.checkpoint)) {
            result.push_back(waiting->choice);
        }
        std::erase_if(
            result, [&](auto& choice) { return !prepare_source(program, base, choice, request); });
        const auto cost = [&](const Source& source) { return source_cost_ns(source); };
        const auto bytes = [](const Source& source) {
            std::uint64_t total = 0;
            for (const auto& transfer : source.transfers) {
                total = transfer.work.payload_bytes > UINT64_MAX - total
                            ? UINT64_MAX
                            : total + transfer.work.payload_bytes;
            }
            return total;
        };
        std::stable_sort(result.begin(), result.end(), [&](const auto& a, const auto& b) {
            const auto left = cost(a.source), right = cost(b.source);
            if (left != right) { return left < right; }
            if (bytes(a.source) != bytes(b.source)) { return bytes(a.source) < bytes(b.source); }
            if (a.source.reused_tokens != b.source.reused_tokens) {
                return a.source.reused_tokens > b.source.reused_tokens;
            }
            if (a.session_hint != b.session_hint) { return a.session_hint; }
            if (bool(a.owner) != bool(b.owner)) { return bool(a.owner); }
            if (a.publication_order != b.publication_order) {
                return a.publication_order > b.publication_order;
            }
            return a.ordinal < b.ordinal;
        });
        // Equal handles are the same Native contents. Independently computed states with equal
        // semantic keys remain separate candidates; Native must not splice their KV and state.
        std::vector<SourceChoice> unique;
        for (auto& choice : result) {
            const auto duplicate =
                std::any_of(unique.begin(), unique.end(), [&](const auto& prior) {
                    return prior.source.checkpoint == choice.source.checkpoint &&
                           prior.source.consume_source == choice.source.consume_source &&
                           prior.source.private_points == choice.source.private_points;
                });
            if (!duplicate) { unique.push_back(std::move(choice)); }
        }
        return unique;
    }

    // Evaluation grants consumption rights but does not retire anything. Native checks the
    // complete binding before applying these grants in its ownership handoff.
    [[nodiscard]] bool prepare_source(Program& program, const Base& base, SourceChoice& choice,
                                      std::uint64_t request                   = 0,
                                      std::optional<ReclaimRights> revocation = std::nullopt) {
        const auto selected = choice.source.checkpoint;
        if (selected && !program.valid_checkpoint(*selected)) { return false; }
        auto* owner = find_owner(choice.owner);
        if (choice.take_over && (!owner || owner->publication_order != choice.publication_order ||
                                 (owner->active && choice.resume_owner != choice.owner))) {
            choice.take_over = false;
        }
        std::vector<Handle> retired;
        if (choice.take_over && selected && owner) {
            const auto frontier = program.checkpoint_metadata(*selected).frontier;
            for (const auto& point : owner->points) {
                if (point.handle == *selected || !program.valid_checkpoint(point.handle)) {
                    continue;
                }
                const auto summary = program.checkpoint_metadata(point.handle);
                if (summary.frontier > frontier && !summary.leased &&
                    consumable(point.handle, owner->token, request, revocation)) {
                    retired.push_back(point.handle);
                }
            }
        }
        auto carried = points(choice.resume_owner.value_or(choice.owner));
        if (const auto* waiting = find_waiting(request);
            waiting && waiting->choice.source.checkpoint == selected) {
            carried = waiting->choice.source.private_points;
            std::erase_if(carried, [&](auto point) { return !contains(waiting->held, point); });
        }
        const auto private_owner =
            choice.resume_owner.value_or(choice.take_over ? choice.owner : 0);
        const bool consume = selected && consumable(*selected, private_owner, request, revocation);
        auto inspected     = program.inspect_source(base, selected, consume, carried, retired);
        if (!inspected) { return false; }
        inspected->take_private =
            std::all_of(inspected->private_points.begin(), inspected->private_points.end(),
                        [&](auto point) { return consumable(point, private_owner, request); });
        choice.source = std::move(*inspected);
        return true;
    }

    void retain_source(Program& program, std::uint64_t request, const SourceChoice& choice) {
        std::vector<Handle> held;
        if (choice.source.checkpoint) { held.push_back(*choice.source.checkpoint); }
        for (const auto point : choice.source.private_points) {
            if (!contains(held, point)) { held.push_back(point); }
        }
        auto* waiting = find_waiting(request);
        if (!waiting) {
            if (held.empty()) { return; }
            waiting_.push_back({.request = request, .choice = choice, .held = std::move(held)});
            return;
        }
        auto old        = std::move(waiting->held);
        waiting->choice = choice;
        waiting->held   = std::move(held);
        for (const auto point : old) { release_unreferenced(program, point); }
        retry_deferred_retirements(program);
    }

    [[nodiscard]] std::optional<SourceChoice> retained_source(std::uint64_t request) const {
        const auto* waiting = find_waiting(request);
        if (!waiting || !waiting->choice.source.checkpoint ||
            !contains(waiting->held, *waiting->choice.source.checkpoint)) {
            return std::nullopt;
        }
        return waiting->choice;
    }

    [[nodiscard]] bool has_source_record(std::uint64_t request) const {
        return find_waiting(request) != nullptr;
    }

    [[nodiscard]] bool can_transfer_private(OwnerToken owner, std::uint64_t request) const {
        const auto carried = points(owner);
        return std::all_of(carried.begin(), carried.end(),
                           [&](auto point) { return consumable(point, owner, request); });
    }

    [[nodiscard]] std::uint32_t source_revocations(std::uint64_t request) const {
        const auto* waiting = find_waiting(request);
        return waiting ? waiting->revocations : 0;
    }

    void binding_started(std::uint64_t request, std::span<const Handle> retired,
                         std::optional<Handle> consumed) {
        if (auto* waiting = find_waiting(request)) { waiting->binding = true; }
        for (const auto handle : retired) { forget(handle); }
        if (consumed) {
            for (auto& waiting : waiting_) {
                if (waiting.request != request && std::erase(waiting.held, *consumed)) {
                    ++waiting.revocations;
                }
            }
        }
    }

    void release_source(Program& program, std::uint64_t request) {
        const auto found = std::find_if(waiting_.begin(), waiting_.end(), [=](const auto& entry) {
            return entry.request == request;
        });
        if (found == waiting_.end()) { return; }
        auto held = std::move(found->held);
        waiting_.erase(found);
        for (const auto handle : held) { release_unreferenced(program, handle); }
        retry_deferred_retirements(program);
    }

    // Called exactly once after Native's irreversible bind commit. The choice preserves logical
    // ownership even when Native consumed its original checkpoint handle during that commit.
    [[nodiscard]] OwnerToken adopt(Program& program, const SourceChoice& choice, const Base& base,
                                   std::uint64_t publication_order,
                                   std::span<const Handle> carried = {},
                                   std::span<const Handle> retired = {}) {
        for (const auto handle : retired) { forget(handle); }
        if (!enabled_ || !base.summary().publish_continuation) {
            for (const auto handle : carried) { release_unreferenced(program, handle); }
            return 0;
        }
        OwnerToken token = 0;
        CacheRetentionPriority priority;
        std::uint32_t proven_frontier = 0;
        if (choice.resume_owner) {
            token = *choice.resume_owner;
            if (!find_owner(token)) { throw std::logic_error("resume lost continuation owner"); }
        } else {
            if (choice.source.reused_tokens) {
                const auto used_at = ++clock_;
                if (const auto key = base.prefix_shortlist_key(choice.source.reused_tokens)) {
                    remember_demand(*key, 0,
                                    CacheRetentionPriority{.reused = true, .last_demand = used_at});
                }
                if (auto* owner = find_owner(choice.owner)) {
                    priority        = {.reused = true, .last_demand = used_at};
                    proven_frontier = choice.source.reused_tokens;
                    // A hit revives a superseded branch into ordinary ranking.
                    owner->superseded = false;
                    // Consuming a branch replaces its proof. A shallower independent
                    // Fork has its own new evidence and leaves its donor's pair intact.
                    if (choice.take_over || proven_frontier >= owner->proven_frontier) {
                        owner->priority        = priority;
                        owner->proven_frontier = proven_frontier;
                    }
                    if (choice.take_over) { token = owner->token; }
                } else if (auto* shared = find_shared(choice.shared_entry)) {
                    if (shared->turn_end && !shared->continued && !shared->external_use &&
                        same_dialogue(*shared, base.context_cache())) {
                        // The entry at the end of a dialogue's own prompt (the OpenAI default
                        // implicit candidate at the latest message). Its first use is that
                        // dialogue's next turn: a resume of the dialogue, as from its own input
                        // point, not evidence that another request shares the prefix (#769).
                        shared->continued = true;
                        priority          = {.reused = true, .last_demand = used_at};
                        proven_frontier   = choice.source.reused_tokens;
                    } else {
                        shared->priority      = {.reused = true, .last_demand = used_at};
                        shared->external_use = true;
                    }
                }
            }
            if (!token) {
                // A request that rewrites an existing dialogue below all of its points (an
                // edit served by a shallower shared prefix or the root) starts a new owner.
                // That owner is the dialogue's live continuation: it inherits the abandoned
                // branch's retention, and the abandoned branch is evicted first.
                if (auto* parent = abandoned_branch(program, base, choice, publication_order)) {
                    if (parent->priority.reused && !priority.reused) {
                        priority        = {.reused = true, .last_demand = ++clock_};
                        proven_frontier = choice.source.reused_tokens;
                    }
                    parent->priority   = {};
                    parent->superseded = true;
                }
                token = ++ordinal_;
                owners_.push_back({.token           = token,
                                   .priority        = priority,
                                   .proven_frontier = proven_frontier,
                                   .retained_at     = ++clock_});
            }
        }
        auto* owner              = find_owner(token);
        owner->active            = true;
        owner->publication_order = publication_order;
        owner->request_session   = base.context_cache().session_key;
        replace_points(program, *owner, carried);
        prune(program);
        balance_reused(program);
        return token;
    }

    void publish(Program& program, OwnerToken token, Handle handle) {
        if (!program.valid_checkpoint(handle)) { return; }
        const auto summary = program.checkpoint_metadata(handle);
        if (!enabled_ || !token) {
            release_unreferenced(program, handle);
            return;
        }
        if (summary.role == CheckpointRole::SharedPrefix) {
            if (std::none_of(shared_.begin(), shared_.end(),
                             [&](const auto& entry) { return entry.handle == handle; })) {
                const auto* owner = find_owner(token);
                shared_.push_back(
                    {.handle   = handle,
                     .ordinal  = ++ordinal_,
                     .priority = demand_priority(program.checkpoint_key(handle, summary.frontier)),
                     .retained_at = ++clock_,
                     .since       = unproven_turnovers_,
                     .publisher   = token,
                     .session     = owner ? owner->request_session : std::nullopt,
                     .turn_end    = owner && std::any_of(owner->points.begin(), owner->points.end(),
                                                         [&](const auto& point) {
                                                          return same_input(program, point, handle);
                                                      })});
                index_.insert(program, handle, summary.frontier);
            }
        } else {
            auto* owner = find_owner(token);
            if (!owner) {
                throw std::logic_error("checkpoint publication lost continuation owner");
            }
            if (summary.role == CheckpointRole::InputReplay) {
                for (auto& shared : shared_) {
                    if (shared.publisher == token &&
                        same_input(program, {handle, summary.role}, shared.handle)) {
                        shared.turn_end = true;
                    }
                }
            }
            const auto observed = demand_priority(program.checkpoint_key(handle, summary.frontier));
            if (summary.role == CheckpointRole::InputReplay && observed.reused &&
                (!owner->priority.reused || observed.last_demand > owner->priority.last_demand)) {
                owner->priority        = observed;
                owner->proven_frontier = summary.frontier;
            }
            if (std::none_of(owner->points.begin(), owner->points.end(),
                             [&](const auto& p) { return p.handle == handle; })) {
                std::optional<Handle> replace;
                std::size_t anchors = 0;
                std::optional<Handle> oldest_anchor;
                for (const auto& point : owner->points) {
                    if (point.role != summary.role) { continue; }
                    if (summary.role != CheckpointRole::LongAnchor) {
                        replace = point.handle;
                        break;
                    }
                    ++anchors;
                    if (!oldest_anchor) { oldest_anchor = point.handle; }
                    if (program.checkpoint_metadata(point.handle).frontier == summary.frontier) {
                        replace = point.handle;
                    }
                }
                if (!replace && anchors >= 4) { replace = oldest_anchor; }
                if (replace && !remove_point(program, *owner, *replace)) {
                    // Optional replacement never turns a legitimate request into a failure.
                    release_unreferenced(program, handle);
                    return;
                }
                owner->points.push_back({handle, summary.role, unproven_turnovers_});
                index_.insert(program, handle, summary.frontier);
            }
        }
        balance_reused(program);
    }

    // Advertises installed external context (a direct prompt graft) as a pinned shared prefix.
    // Pinned entries are never victims, never erased and survive release_all: Native holds their
    // checkpoint with a permanent lease, and this catalog keeps them matchable for the Engine's
    // life. Idempotent for an already pinned handle.
    void pin_shared(Program& program, Handle handle) {
        if (!program.valid_checkpoint(handle)) {
            throw std::logic_error("pinned shared prefix names no checkpoint");
        }
        const auto summary = program.checkpoint_metadata(handle);
        if (summary.role != CheckpointRole::SharedPrefix) {
            throw std::logic_error("only a shared prefix can be pinned");
        }
        const auto found = std::find_if(shared_.begin(), shared_.end(),
                                        [&](const auto& entry) { return entry.handle == handle; });
        if (found != shared_.end()) {
            found->pinned = true;
        } else {
            shared_.push_back({.handle      = handle,
                               .ordinal     = ++ordinal_,
                               .priority    = {},
                               .retained_at = ++clock_,
                               .pinned      = true,
                               .since       = unproven_turnovers_});
        }
        index_.insert(program, handle, summary.frontier);
    }

    [[nodiscard]] bool pinned(Handle handle) const {
        return std::any_of(shared_.begin(), shared_.end(), [&](const auto& entry) {
            return entry.pinned && entry.handle == handle;
        });
    }

    void finish(Program& program, OwnerToken token, const Base& base,
                std::uint64_t publication_order) {
        auto* owner = find_owner(token);
        if (!owner) { return; }
        owner->active            = false;
        owner->publication_order = publication_order;
        const auto& advice       = base.context_cache();
        if (advice.update_session_index && advice.session_key) {
            const auto newer = std::any_of(owners_.begin(), owners_.end(), [&](const auto& other) {
                return other.token != token && other.session == advice.session_key &&
                       other.publication_order > publication_order;
            });
            if (!newer) {
                for (auto& other : owners_) {
                    if (other.session == advice.session_key) { other.session.reset(); }
                }
                owner->session = advice.session_key;
            }
        }
        prune(program);
        balance_reused(program);
    }

    void abandon(Program& program, OwnerToken token) {
        auto* owner = find_owner(token);
        if (!owner) { return; }
        const auto old = points(token);
        std::erase_if(owners_, [&](const auto& entry) { return entry.token == token; });
        for (const auto handle : old) { release_unreferenced(program, handle); }
    }

    [[nodiscard]] std::vector<Handle> points(OwnerToken token) const {
        std::vector<Handle> out;
        if (const auto* owner = find_owner(token)) {
            for (const auto& point : owner->points) { out.push_back(point.handle); }
        }
        return out;
    }

    [[nodiscard]] CacheRetentionPriority retention(OwnerToken token) const {
        const auto* owner = find_owner(token);
        return owner ? owner->priority : CacheRetentionPriority{};
    }

    bool recycle_input(Program& program, OwnerToken token) {
        auto* owner = find_owner(token);
        if (!owner) { return false; }
        const auto point =
            std::find_if(owner->points.begin(), owner->points.end(),
                         [](const auto& p) { return p.role == CheckpointRole::InputReplay; });
        if (point == owner->points.end()) { return false; }
        const auto handle = point->handle;
        if (program.valid_checkpoint(handle) && program.checkpoint_metadata(handle).leased) {
            return false;
        }
        return remove_point(program, *owner, handle);
    }

    // The caller supplies each request's strictly advancing, non-overlapping committed
    // prefill ranges. Replay and preparation never call this; one candidate is crossed at
    // most once by a request, including when other requests commit between its chunks.
    void observe_committed(const Base& base, std::uint64_t request_id, std::uint32_t begin,
                           std::uint32_t end) {
        if (!enabled_ || begin >= end) { return; }
        for (const auto frontier : base.capture_frontiers()) {
            if (frontier <= begin || frontier > end) { continue; }
            const auto key = base.prefix_shortlist_key(frontier);
            if (!key) { continue; }
            remember_demand(*key, request_id);
        }
    }

    // A live request wants the prefix of `base` at `frontier`, which it has not prefilled itself.
    void observe_demand(const Base& base, std::uint32_t frontier, std::uint64_t request_id) {
        if (!enabled_) { return; }
        if (const auto key = base.prefix_shortlist_key(frontier)) { remember_demand(*key, request_id); }
    }

    [[nodiscard]] Admission capture_admission(Program&, OwnerToken owner, const Base& base,
                                              std::uint32_t frontier,
                                              bool inherit_private = true) {
        auto demand = demand_priority(base.prefix_shortlist_key(frontier));
        if constexpr (kCardProfile.price_extended_dialogue) {
            if (!demand.reused) { demand = extended_demand(owner, base, frontier); }
        }
        // A recurrent continuation's heat can rank its owner, but a new optional point
        // has not itself demonstrated repeat demand. Its added coverage remains bounded.
        auto priority = demand;
        if (!demand.reused && inherit_private) { priority = retention(owner); }
        return {.priority = priority, .demand = demand, .base = &base, .frontier = frontier};
    }

    [[nodiscard]] ReclaimCursor begin_reclaim(Program& program,
                                              std::optional<Admission> admission = std::nullopt,
                                              ReclaimRights rights               = {}) {
        prune(program);
        balance_reused(program);
        auto cursor      = reclaim_order(program);
        cursor.admission = admission;
        cursor.rights    = admission ? ReclaimRights{ReclaimPurpose::OptionalWrite} : rights;
        if (admission && !admission->demand.reused) {
            cursor.gain_limit = recovery_gain(program, *admission, surviving(program, {}));
            // One unproven write is one turn of a pool of this size, so the clock counts pool
            // turnovers however the pool grows or shrinks between decisions.
            unproven_turnovers_ +=
                kTurnoverUnit / std::max<std::size_t>(1, unproven_pool_size(program));
        }
        return cursor;
    }

    [[nodiscard]] std::optional<std::vector<Handle>>
    host_victims(Program& program, std::size_t bytes, std::optional<Handle> incoming,
                 std::span<const Handle> later_snapshots = {},
                 std::span<const Handle> excluded        = {},
                 std::optional<Admission> admission      = std::nullopt,
                 const ReclaimCursor* decision = nullptr, ReclaimRights rights = {},
                 std::size_t reserve_bytes = 0) {
        prune(program);
        Evaluation evaluation;
        if (decision) {
            return host_victims_in_order(program, bytes, incoming, later_snapshots, excluded,
                                         decision->admission, *decision, evaluation, false,
                                         SIZE_MAX, false, reserve_bytes);
        }
        auto cursor   = reclaim_order(program);
        cursor.rights = admission ? ReclaimRights{ReclaimPurpose::OptionalWrite} : rights;
        return host_victims_in_order(program, bytes, incoming, later_snapshots, excluded, admission,
                                     cursor, evaluation, false, SIZE_MAX, false, reserve_bytes);
    }

    // The Host history a capture displaces to place its state image when the Device state pool is
    // full (#731). The image takes one contiguous run, as a state demotion's does: `placeable` is
    // the free bytes in runs that hold one image, and the search ends when the runs a victim set
    // leaves place it, not when it has freed `image_bytes` in total. Counting free bytes alone
    // returned no victims on a fragmented Host tier (a context store's restored sessions filling
    // it, then a turn's pages scattering the rest), so every later capture was skipped.
    [[nodiscard]] std::optional<std::vector<Handle>>
    capture_host_victims(Program& program, std::size_t image_bytes, std::size_t placeable,
                         const ReclaimCursor& decision) {
        prune(program);
        Evaluation evaluation;
        return host_victims_in_order(program, image_bytes, std::nullopt, {}, {}, decision.admission,
                                     decision, evaluation, false, placeable, image_bytes > placeable,
                                     0, image_bytes, true);
    }

    void commit_host_victims(Program& program, std::span<const Handle> handles,
                             ReclaimCursor& cursor) {
        commit_release(program, handles, cursor);
    }

    // Whether erase(handle, rights) may release it: the catalog references it, it is not a pinned
    // shared prefix, and no waiting request holds it beyond `rights`.
    [[nodiscard]] bool erasable(Handle handle, ReclaimRights rights = {}) const {
        return references(handle) && !pinned(handle) && may_revoke({&handle, 1}, rights);
    }

    bool erase(Program& program, Handle handle, ReclaimRights rights = {}) {
        if (!references(handle) || pinned(handle)) { return false; }
        if (!may_revoke({&handle, 1}, rights)) { return false; }
        if (program.valid_checkpoint(handle) && !program.release_checkpoint(handle)) {
            return false;
        }
        forget(handle);
        prune(program);
        return true;
    }

    // Releases a shared checkpoint that no request has asked for since it was published: not
    // pinned, no demand recorded for its prefix, and not held by a waiting request. A request
    // that publishes a trail of progress anchors uses it to keep the trail short. Returns whether
    // the checkpoint was released; a checkpoint that is gone, in demand or pinned stays. One that a
    // waiting request holds stays for now and is retired when that hold ends (see
    // retry_deferred_retirements), so abandoned prompts cannot leave anchors behind the bound.
    bool retire_unreused_shared(Program& program, Handle handle) {
        switch (try_retire_unreused_shared(program, handle)) {
        case Retirement::Released: return true;
        case Retirement::Held:
            if (!contains(retire_deferred_, handle)) { retire_deferred_.push_back(handle); }
            return false;
        case Retirement::Kept: return false;
        }
        return false;
    }

    // Retries the retirements that a waiting request's hold refused, after a hold has ended.
    void retry_deferred_retirements(Program& program) {
        if (retire_deferred_.empty()) { return; }
        auto pending = std::move(retire_deferred_);
        retire_deferred_.clear();
        for (const auto handle : pending) {
            if (try_retire_unreused_shared(program, handle) == Retirement::Held) {
                retire_deferred_.push_back(handle);
            }
        }
    }

    // Releases one Host victim the way commit_release does: its continuation is offered to the
    // durable store first, while every point is still valid. False, with nothing offered, when the
    // handle is not a catalogued point or may not be released now.
    bool release_victim(Program& program, Handle handle, ReclaimRights rights = {}) {
        if (!references(handle) || pinned(handle) || !may_revoke({&handle, 1}, rights)) {
            return false;
        }
        notify_releasing(program, {&handle, 1});
        return erase(program, handle, rights);
    }

    // One turnover of the unproven pool on the unproven-write clock (unproven_turnovers_).
    static constexpr std::uint64_t kTurnoverUnit = std::uint64_t{1} << 20;

    // How many turnovers of the unproven pool (in kTurnoverUnit) a cached checkpoint has sat
    // through since it entered the cache unproven (unproven_claim); nullopt when the cache does
    // not hold it. For tests and diagnostics.
    [[nodiscard]] std::optional<std::uint64_t> unproven_age(Handle handle) const {
        const auto since = recorded_since(handle);
        if (!since) { return std::nullopt; }
        return unproven_turnovers_ > *since ? unproven_turnovers_ - *since : 0;
    }

    // Victim selection reuses each candidate's facts across the plans of one reclaim. The tests turn
    // this off to prove the answers are identical either way; production never does.
    void set_candidate_memo(bool enabled) noexcept { candidate_memo_ = enabled; }
    // The tests that measure what the memo saves need every plan priced, so they lift the cap.
    void set_reclaim_pricing_work_cap(std::uint64_t cap) noexcept { pricing_work_cap_ = cap; }

    [[nodiscard]] ReclaimProgress reclaim(Program& program, ContextResourceUsage shortage,
                                          std::span<const Handle> excluded = {}) {
        if (program.has_context_transaction()) { return ReclaimProgress::Transferring; }
        auto cursor = begin_reclaim(program);
        return reclaim(program, shortage, excluded, cursor);
    }

    [[nodiscard]] ReclaimProgress reclaim(Program& program, ContextResourceUsage shortage,
                                          std::span<const Handle> excluded, ReclaimCursor& cursor) {
        if (program.has_context_transaction()) { return ReclaimProgress::Transferring; }
        prune(program);
        if (shortage.host_bytes && program.release_redundant_host(excluded)) {
            return ReclaimProgress::Changed;
        }
        std::vector<Handle> allowed;
        for (const auto& victim : cursor.victims) {
            if (references(victim.handle) && program.valid_checkpoint(victim.handle) &&
                !contains(excluded, victim.handle)) {
                allowed.push_back(victim.handle);
            }
        }
        if (shortage.host_bytes) {
            Evaluation evaluation;
            const auto victims =
                host_victims_in_order(program, shortage.host_bytes, std::nullopt, {}, excluded,
                                      cursor.admission, cursor, evaluation, true);
            if (!victims) { return ReclaimProgress::Blocked; }
            commit_release(program, *victims, cursor);
            return victims->empty() ? ReclaimProgress::Blocked : ReclaimProgress::Changed;
        }
        auto plans = program.plan_reclaim(allowed, excluded, shortage);
        Evaluation evaluation{.native = &plans};
        evaluation.release_base_excluded.emplace(excluded.begin(), excluded.end());
        using Demotion = typename decltype(plans.demotions)::value_type;
        using Release  = typename decltype(plans.releases)::value_type;

        struct Action {
            std::optional<Demotion> demotion;
            std::optional<Release> release;
            std::vector<Handle> host_victims;
            std::optional<Admission> preservation;
            ActionRank rank;
            // Candidate unions its Host victim search priced; the revalidation below may price no
            // more (the same search over an unchanged cache prices exactly as many).
            std::uint64_t search_work = 0;
            // A release whose checkpoint's demotions were priced again (#648); it is not repriced twice.
            bool repriced = false;
        };

        const auto usage     = program.physical_usage();
        const auto free_host = usage.capacity.host_bytes - usage.occupied.host_bytes;
        const bool needs_host_cleanup =
            std::any_of(plans.demotions.begin(), plans.demotions.end(), [&](const auto& plan) {
                return plan.host_bytes > std::min(free_host, plan.host_placeable);
            });
        const bool existing_host_destination =
            std::any_of(plans.demotions.begin(), plans.demotions.end(),
                        [](const auto& plan) { return plan.host_bytes == 0; });
        // Redundant-replica cleanup is a distinct capacity change. Quotes below are read
        // only and never observe side effects from evaluating another candidate.
        if (needs_host_cleanup && !existing_host_destination &&
            program.release_redundant_host(excluded)) {
            return ReclaimProgress::Changed;
        }

        // Prices one demotion plan with its Host victim search stopped at `limit` total work: the
        // action that takes it, or nothing when it is not admitted or its search finds no victims.
        const auto price_demotion = [&](const Demotion& plan, std::uint64_t units,
                                        std::uint64_t limit) -> std::optional<Action> {
            auto facts = action_facts(program, plan.sources, cursor, evaluation);
            if (!admits(program, plan.sources, facts, cursor.admission, cursor, evaluation, true)) {
                return std::nullopt;
            }
            auto preservation = preservation_admission(program, plan.sources, cursor, facts.priority);
            evaluation.work_limit   = limit;
            const auto search_start = evaluation.work;
            auto victims = demotion_host_victims(program, plan, excluded, preservation, cursor,
                                                 evaluation);
            evaluation.work_limit = UINT64_MAX;
            if (!victims) { return std::nullopt; }
            auto rank       = rank_action(program, plan.sources, facts, units, evaluation, true);
            auto host_facts = action_facts(program, *victims, cursor, evaluation);
            const auto host_rank = rank_action(program, *victims, host_facts, units, evaluation);
            rank.loss            = host_rank.loss;
            rank.waiting         = host_rank.waiting;
            // Preserving a superseded branch is not itself evict-first work when it would
            // displace other Host history.
            rank.superseded = rank.superseded && (victims->empty() || host_rank.superseded);
            rank.order      = std::max(rank.order, host_rank.order);
            if (host_rank.priority.reused &&
                (!rank.priority.reused || host_rank.priority.last_demand > rank.priority.last_demand)) {
                rank.priority = host_rank.priority;
            }
            return Action{.demotion     = plan, // a second pass prices the plans again
                          .host_victims = std::move(*victims),
                          .preservation = std::move(preservation),
                          .rank         = rank,
                          .search_work  = evaluation.work - search_start};
        };

        // The step prices within its budget (kMaxReclaimPricingWork) first. The budget only bounds
        // how long one step holds the Engine thread; it must never turn a step that can make
        // progress into Blocked (an admission then drops its decision, and one with no resident
        // beside it fails). So when the bounded pass finds nothing it can do and the budget left
        // something unpriced, the step prices again in full, as it did before the budget existed.
        for (const bool bounded : {true, false}) {
            evaluation.exhausted = false;
            std::vector<Action> actions;
            actions.reserve(plans.demotions.size() + plans.releases.size());
            for (const auto& plan : plans.demotions) {
                const auto units = useful(plan.released, shortage);
                if (!units) { continue; }
                // Bound the step's pricing (see kMaxReclaimPricingWork). Plans are in cache
                // order, so the ones left out are the least preferred victims' neighbours, and the
                // next step plans again.
                if (bounded && evaluation.work >= pricing_work_cap_ &&
                    (!actions.empty() || evaluation.work >= 4 * pricing_work_cap_)) {
                    evaluation.exhausted = true;
                    break;
                }
                // The same budget also stops a search part way, its opening retries included:
                // one search over a Host tier of many small entries can price tens of thousands
                // of unions.
                const auto limit = !bounded         ? UINT64_MAX
                                   : actions.empty() ? 4 * pricing_work_cap_
                                                     : pricing_work_cap_;
                if (auto action = price_demotion(plan, units, limit)) {
                    actions.push_back(std::move(*action));
                }
            }
            for (const auto& plan : plans.releases) {
                const auto units = useful(plan.released, shortage);
                if (!units) { continue; }
                auto facts = action_facts(program, plan.sources, cursor, evaluation);
                if (!admits(program, plan.sources, facts, cursor.admission, cursor, evaluation)) {
                    continue;
                }
                auto rank = rank_action(program, plan.sources, facts, units, evaluation);
                actions.push_back({.release = plan, .rank = rank});
            }
            std::stable_sort(actions.begin(), actions.end(), [](const auto& a, const auto& b) {
                return less_rank(a.rank, b.rank);
            });
            for (std::size_t index = 0; index < actions.size(); ++index) {
                const auto& action = actions[index];
                if (action.demotion) {
                    if (!shortage.state_slots && action.host_victims.empty()) {
                        // Preserve the ranked action order. Independent KV groups can share
                        // one transfer transaction while every holder keeps its own rights.
                        auto builder           = plans.begin_kv_batch(shortage);
                        std::size_t components = 0;
                        std::uint64_t released = 0;
                        const auto needed = shortage.main_kv_pages ? shortage.main_kv_pages
                                                                   : shortage.backend_kv_pages;
                        for (std::size_t next = index; next < actions.size() && released < needed;
                             ++next) {
                            const auto& candidate = actions[next];
                            if (!candidate.demotion) {
                                // These are alternative ways to reclaim physical resources.
                                // A delete covered by earlier migrations adds no pages to this
                                // deficit; keep it in actions for failure fallback, not the batch.
                                if (builder.covers(*candidate.release)) { continue; }
                                break;
                            }
                            if (!candidate.host_victims.empty()) { break; }
                            if (!builder.append(*candidate.demotion)) { break; }
                            ++components;
                            released += useful(candidate.demotion->released, shortage);
                        }
                        if (components > 1) {
                            if (const auto batch = builder.finish()) {
                                auto facts =
                                    action_facts(program, batch->sources, cursor, evaluation);
                                if (admits(program, batch->sources, facts, cursor.admission, cursor,
                                           evaluation, true) &&
                                    program.start_demote(*batch)) {
                                    return program.has_context_transaction()
                                               ? ReclaimProgress::Transferring
                                               : ReclaimProgress::Changed;
                                }
                            }
                            // A combined reservation may fail without changing any replica.
                            // The original first action remains the next legal choice.
                        }
                    }
                    const auto& plan       = *action.demotion;
                    auto protected_sources = std::vector<Handle>(excluded.begin(), excluded.end());
                    protected_sources.insert(protected_sources.end(), plan.sources.begin(),
                                             plan.sources.end());
                    // A search that needs more pricing than it did above saw a changed cache, and
                    // its answer is treated like a changed one: this action is skipped.
                    evaluation.work_limit =
                        bounded ? evaluation.work + action.search_work : UINT64_MAX;
                    const auto current = demotion_host_victims(
                        program, plan, excluded, *action.preservation, cursor, evaluation);
                    evaluation.work_limit = UINT64_MAX;
                    if (!current || *current != action.host_victims) { continue; }
                    commit_release(program, action.host_victims, cursor, action.rank.loss);
                    if (program.start_demote(plan)) {
                        return program.has_context_transaction() ? ReclaimProgress::Transferring
                                                                 : ReclaimProgress::Changed;
                    }
                    if (!action.host_victims.empty()) { return ReclaimProgress::Changed; }
                    // The Host destination can fail on allocation geometry although the byte
                    // quote fit. Superseded Host history goes before a live source is deleted;
                    // the demotion is quoted again on the next pass.
                    // Reached only when the quote needed no victims, so it saw a run that fits: the
                    // state-run pricing (`needs_state_run`) never applies here.
                    if (release_superseded_host(program, plan.host_bytes, protected_sources,
                                                cursor)) {
                        return ReclaimProgress::Changed;
                    }
                    continue;
                }
                // The budget may have cut the demotion that keeps this history on Host. Deleting
                // proven history costs its recomputation (a 100K-token session switch then prefills
                // for a minute, #648), so before releasing it the step prices that checkpoint's own
                // demotions once more, with a budget scaled to what the release would cost
                // (proven_repricing_work): a long session can justify a few thousand more priced
                // unions on the Engine thread, a short chat almost none. One found goes ahead of
                // the release and is taken in its place. Unproven or superseded history, and a
                // release that loses nothing, keep the step's budget.
                const auto repricing = bounded && evaluation.exhausted &&
                                               action.rank.priority.reused &&
                                               !action.rank.superseded && !action.repriced
                                           ? proven_repricing_work(action.rank.loss)
                                           : 0;
                if (repricing > 0) {
                    const auto sources = action.release->sources;
                    const auto limit   = evaluation.work + repricing;
                    std::optional<Action> keep;
                    for (const auto& plan : plans.demotions) {
                        const auto units = useful(plan.released, shortage);
                        if (!units || !std::any_of(plan.sources.begin(), plan.sources.end(),
                                                   [&](Handle h) { return contains(sources, h); })) {
                            continue;
                        }
                        keep = price_demotion(plan, units, limit);
                        if (keep || evaluation.work >= limit) { break; }
                    }
                    actions[index].repriced = true;
                    if (keep) {
                        actions.insert(actions.begin() + static_cast<std::ptrdiff_t>(index),
                                       std::move(*keep));
                        --index; // the loop's ++index visits the inserted demotion next
                        continue;
                    }
                }
                // Native quoted every holder required for this actual physical release.
                commit_release(program, action.release->sources, cursor, action.rank.loss);
                return ReclaimProgress::Changed;
            }
            if (!evaluation.exhausted) { break; }
        }
        return ReclaimProgress::Blocked;
    }

    // A retained continuation as the durable context store sees it.
    struct RetainedOwner {
        OwnerToken token = 0;
        bool active      = false;
        std::optional<SessionKey> session;
        std::vector<Handle> points;
    };

    // The durable context store's view of retained continuations. `stored_bytes` names a
    // continuation whose every current point the store holds (or has queued), with the size of
    // that image: losing it from the cache costs reading it back, not recomputing it, and reclaim
    // prices it so. `releasing` is told about the inactive, live continuations a committed release
    // is about to take points from, while every point is still valid, so they can be written to
    // the store first. Both are optional; without them every loss is a recomputation.
    struct Durability {
        std::function<std::optional<std::uint64_t>(OwnerToken)> stored_bytes;
        // The same for a public shared prefix, stored as an image of its own.
        std::function<std::optional<std::uint64_t>(Handle)> shared_stored_bytes;
        std::function<void(std::span<const RetainedOwner>)> releasing;
    };

    void set_durability(Durability durability) { durability_ = std::move(durability); }

    [[nodiscard]] std::vector<RetainedOwner> retained_owners(Program& program) {
        prune(program);
        std::vector<RetainedOwner> out;
        out.reserve(owners_.size());
        for (const auto& owner : owners_) {
            if (owner.points.empty()) { continue; }
            out.push_back({.token   = owner.token,
                           .active  = owner.active,
                           .session = owner.session,
                           .points  = points(owner.token)});
        }
        return out;
    }

    // Catalogues checkpoints Native rebuilt from a durable image as one inactive continuation. It
    // carries no demand evidence and the oldest publication order, so any request may take it over
    // and a live continuation keeps a session key both claim.
    OwnerToken adopt_restored(Program& program, std::span<const Handle> restored,
                              std::optional<SessionKey> session) {
        if (!enabled_ || restored.empty()) {
            for (const auto handle : restored) { release_unreferenced(program, handle); }
            return 0;
        }
        if (session && std::any_of(owners_.begin(), owners_.end(), [&](const auto& owner) {
                return owner.session == session;
            })) {
            session.reset();
        }
        const OwnerToken token = ++ordinal_;
        owners_.push_back({.token = token, .retained_at = ++clock_, .session = session});
        auto& owner = owners_.back();
        for (const auto handle : restored) {
            if (!program.valid_checkpoint(handle)) { continue; }
            const auto summary = program.checkpoint_metadata(handle);
            if (summary.role == CheckpointRole::SharedPrefix) {
                throw std::logic_error("a restored continuation carried a public point");
            }
            owner.points.push_back({handle, summary.role, unproven_turnovers_});
            index_.insert(program, handle, summary.frontier);
        }
        prune(program);
        return token;
    }

    // Public shared prefixes the durable store may keep: installed (pinned) context is not cache
    // contents and is never stored.
    // Only entries with repeat demand (another request crossed or reused the prefix): the cache
    // also publishes shared entries at points inside one conversation's history, which no other
    // tenant will ask for and which are not worth an export.
    [[nodiscard]] std::vector<Handle> retained_shared(Program& program) {
        prune(program);
        std::vector<Handle> out;
        for (const auto& shared : shared_) {
            if (!shared.pinned && shared.priority.reused) { out.push_back(shared.handle); }
        }
        return out;
    }

    // Catalogues a shared prefix Native rebuilt from a durable image, with no demand evidence:
    // like any new shared entry it earns its retention by being used. False (and released) when
    // the cache is off or the handle is not a shared prefix.
    bool adopt_restored_shared(Program& program, Handle handle) {
        if (!enabled_ || !program.valid_checkpoint(handle) ||
            program.checkpoint_metadata(handle).role != CheckpointRole::SharedPrefix) {
            release_unreferenced(program, handle);
            return false;
        }
        shared_.push_back({.handle = handle, .ordinal = ++ordinal_, .priority = {},
                           .retained_at = ++clock_, .since = unproven_turnovers_});
        index_.insert(program, handle, program.checkpoint_metadata(handle).frontier);
        return true;
    }

    // Pinned shared prefixes are kept, with their index entries: they are installed context,
    // not cache contents, and remain valid Native checkpoints.
    void release_all(Program& program) noexcept {
        const auto handles = victims();
        std::erase_if(shared_, [](const auto& entry) { return !entry.pinned; });
        index_.clear();
        owners_.clear();
        waiting_.clear();
        demand_.clear();
        for (const auto handle : handles) {
            if (program.valid_checkpoint(handle)) { (void)program.release_checkpoint(handle); }
        }
        try {
            for (const auto& shared : shared_) {
                if (program.valid_checkpoint(shared.handle)) {
                    index_.insert(program, shared.handle,
                                  program.checkpoint_metadata(shared.handle).frontier);
                }
            }
        } catch (...) {}
    }

private:
    // How a shared progress anchor's retirement ended: released; refused because a waiting request
    // holds it (retry when the hold ends); or refused for good (gone, pinned, reused or in demand).
    enum class Retirement { Released, Held, Kept };

    Retirement try_retire_unreused_shared(Program& program, Handle handle) {
        if (!program.valid_checkpoint(handle)) { return Retirement::Kept; }
        const auto entry = std::find_if(shared_.begin(), shared_.end(),
                                        [&](const auto& shared) { return shared.handle == handle; });
        if (entry == shared_.end() || entry->pinned || entry->priority.reused) {
            return Retirement::Kept;
        }
        const auto summary = program.checkpoint_metadata(handle);
        if (demand_priority(program.checkpoint_key(handle, summary.frontier)).reused) {
            return Retirement::Kept;
        }
        // Not release_victim: a retired anchor is not worth offering to the durable store.
        return erase(program, handle, ReclaimRights{ReclaimPurpose::OptionalWrite, 0})
                   ? Retirement::Released
                   : Retirement::Held;
    }

    struct WaitingSource {
        std::uint64_t request;
        SourceChoice choice;
        std::vector<Handle> held;
        std::uint32_t revocations = 0;
        bool binding              = false;
    };

    WaitingSource* find_waiting(std::uint64_t request) {
        const auto found = std::find_if(waiting_.begin(), waiting_.end(),
                                        [=](const auto& item) { return item.request == request; });
        return found == waiting_.end() ? nullptr : &*found;
    }

    const WaitingSource* find_waiting(std::uint64_t request) const {
        const auto found = std::find_if(waiting_.begin(), waiting_.end(),
                                        [=](const auto& item) { return item.request == request; });
        return found == waiting_.end() ? nullptr : &*found;
    }

    bool consumable(Handle handle, OwnerToken owner, std::uint64_t request,
                    std::optional<ReclaimRights> revocation = std::nullopt) const {
        std::size_t allowed = 0;
        if (const auto* entry = find_owner(owner)) {
            allowed = std::count_if(entry->points.begin(), entry->points.end(),
                                    [&](const auto& point) { return point.handle == handle; });
        }
        if (catalog_reference_count(handle) != allowed) { return false; }
        for (const auto& waiting : waiting_) {
            if (!contains(waiting.held, handle)) { continue; }
            if (waiting.binding) { return false; }
            if (waiting.request != request &&
                (!revocation || revocation->purpose == ReclaimPurpose::OptionalWrite ||
                 (revocation->purpose == ReclaimPurpose::FreshAdmission &&
                  waiting.request <= revocation->request))) {
                return false;
            }
            ++allowed;
        }
        return allowed != 0;
    }

    [[nodiscard]] std::uint64_t waiting_ticket(std::span<const Handle> handles) const {
        std::uint64_t oldest = 0;
        for (const auto& waiting : waiting_) {
            if (std::any_of(handles.begin(), handles.end(),
                            [&](auto handle) { return contains(waiting.held, handle); })) {
                oldest = oldest ? std::min(oldest, waiting.request) : waiting.request;
            }
        }
        return oldest;
    }

    bool may_revoke(std::span<const Handle> handles, ReclaimRights rights) const {
        for (const auto& waiting : waiting_) {
            if (!std::any_of(handles.begin(), handles.end(),
                             [&](auto handle) { return contains(waiting.held, handle); })) {
                continue;
            }
            if (waiting.binding || rights.purpose == ReclaimPurpose::OptionalWrite ||
                (rights.purpose == ReclaimPurpose::FreshAdmission &&
                 waiting.request <= rights.request)) {
                return false;
            }
        }
        return true;
    }

    struct Demand {
        DemandKey key;
        std::uint64_t request_id;
        CacheRetentionPriority priority;
        std::uint64_t observed_at;
        // The dialogue extended_demand() credited for extending this prompt (0: none yet).
        OwnerToken extended_by = 0;
    };

    void remember_demand(const DemandKey& key, std::uint64_t request_id,
                         std::optional<CacheRetentionPriority> adopted = std::nullopt) {
        auto found = std::find_if(demand_.begin(), demand_.end(),
                                  [&](const auto& entry) { return entry.key == key; });
        if (found != demand_.end()) {
            if (!adopted && found->request_id == request_id) { return; }
            found->request_id = request_id;
            found->priority =
                adopted.value_or(CacheRetentionPriority{.reused = true, .last_demand = clock_ + 1});
            if (!adopted) { ++clock_; }
            found->observed_at = clock_;
            return;
        }
        if (demand_.size() == kDemandCapacity) {
            const auto oldest =
                std::min_element(demand_.begin(), demand_.end(), [](const auto& a, const auto& b) {
                    return a.observed_at < b.observed_at;
                });
            demand_.erase(oldest);
        }
        demand_.push_back({key, request_id, adopted.value_or(CacheRetentionPriority{}), ++clock_});
    }

    // The position a demand key ends at, when the key type records one.
    [[nodiscard]] static std::optional<std::uint32_t> key_frontier(const DemandKey& key) {
        if constexpr (requires { key.frontier; }) {
            return static_cast<std::uint32_t>(key.frontier);
        } else if constexpr (requires { key.size(); }) {
            return static_cast<std::uint32_t>(key.size());
        } else {
            return std::nullopt;
        }
    }

    // Demand a capture at `frontier` has because its prompt extends a prompt an earlier request
    // processed, which no checkpoint this request resumed from covers: another question after a
    // document whose checkpoint was not kept, or a dialogue's next turn after its last one was
    // refused. Such a prompt is in use, not a one-off. Without this, those captures each sat at
    // a position nobody had asked for before (their own prompt's end), so they were priced as
    // one-offs, and a Host tier holding older, longer one-offs refused them every turn: each
    // turn re-read the whole document. A prompt extending what it resumed from (a refinement of
    // a kept dialogue) gains no demand here, nor do positions this request itself captures.
    //
    // One dialogue per earlier prompt: a capture sits at its own prompt's end, so it serves the
    // dialogue that extends it, not a sibling that branches off the earlier prompt (a different
    // question after the same document). Crediting every sibling would write a checkpoint per
    // question that no later request resumes from.
    [[nodiscard]] CacheRetentionPriority extended_demand(OwnerToken owner, const Base& base,
                                                         std::uint32_t frontier) {
        CacheRetentionPriority out;
        Demand* credited = nullptr;
        const auto* holder   = find_owner(owner);
        const auto covered   = holder ? holder->proven_frontier : 0U;
        const auto& own      = base.capture_frontiers();
        for (auto& entry : demand_) {
            const auto at = key_frontier(entry.key);
            if (!at || *at >= frontier || *at < covered + kExtendedDemandTokens ||
                std::find(own.begin(), own.end(), *at) != own.end()) {
                continue;
            }
            if (entry.extended_by != 0 && entry.extended_by != owner) { continue; }
            const auto mine = base.prefix_shortlist_key(*at);
            if (!mine || !(*mine == entry.key)) { continue; }
            if (!out.reused || entry.observed_at > out.last_demand) {
                out      = {.reused = true, .last_demand = entry.observed_at};
                credited = &entry;
            }
        }
        if (credited && owner != 0) { credited->extended_by = owner; }
        return out;
    }

    [[nodiscard]] CacheRetentionPriority demand_priority(std::optional<DemandKey> key) const {
        if (!key) { return {}; }
        const auto found = std::find_if(demand_.begin(), demand_.end(),
                                        [&](const auto& entry) { return entry.key == *key; });
        return found == demand_.end() ? CacheRetentionPriority{} : found->priority;
    }

    struct Point {
        Handle handle;
        CheckpointRole role;
        // unproven_turnovers_ when this point entered the cache unproven (unproven_claim).
        std::uint64_t since = 0;
    };

    struct Owner {
        OwnerToken token;
        CacheRetentionPriority priority;
        std::uint32_t proven_frontier   = 0;
        std::uint64_t retained_at       = 0;
        std::uint64_t publication_order = 0;
        bool active                     = false;
        // A later request rewrote this dialogue below every point and continues as a new
        // owner. Its points stay usable (a retry of the old branch revives it) but go first.
        bool superseded = false;
        std::optional<SessionKey> session;
        std::optional<SessionKey> request_session; // the adopting request's key (Shared::session)
        std::vector<Point> points;
    };

    // A rewrite must reproduce this much of an old branch beyond its reused source before
    // the new request counts as that branch's continuation. Siblings that share only a
    // marked prefix plus template framing stay independent.
    static constexpr std::uint32_t kBranchLineageTokens = 256;

    // Longest common token prefix of a request and a checkpoint, by digest bisection.
    [[nodiscard]] static std::uint32_t common_prefix(const Program& program, const Base& base,
                                                     Handle handle) {
        std::uint32_t low = 0;
        std::uint32_t high =
            std::min(program.checkpoint_metadata(handle).frontier, base.summary().prompt_tokens);
        while (low < high) {
            const auto middle = low + (high - low + 1U) / 2U;
            const auto key    = base.prefix_shortlist_key(middle);
            if (key && *key == program.checkpoint_key(handle, middle)) {
                low = middle;
            } else {
                high = middle - 1U;
            }
        }
        return low;
    }

    // The inactive dialogue this new owner rewrites: the one sharing the most of the request
    // beyond the reused source, by at least kBranchLineageTokens. A named different session
    // and the source's own donor (an independent Fork) are never a lineage. An owner published
    // after this request is newer than it and is never superseded by it (see candidates()).
    [[nodiscard]] Owner* abandoned_branch(const Program& program, const Base& base,
                                          const SourceChoice& choice,
                                          std::uint64_t publication_order) {
        const auto& advice        = base.context_cache();
        const auto minimum        = choice.source.reused_tokens + kBranchLineageTokens;
        Owner* best               = nullptr;
        std::uint32_t best_shared = 0;
        for (auto& owner : owners_) {
            if (owner.active || owner.token == choice.owner ||
                owner.publication_order > publication_order ||
                (owner.session && advice.session_key && *owner.session != *advice.session_key)) {
                continue;
            }
            std::uint32_t shared = 0;
            for (const auto& point : owner.points) {
                if (program.valid_checkpoint(point.handle)) {
                    shared = std::max(shared, common_prefix(program, base, point.handle));
                }
            }
            if (shared < minimum) { continue; }
            if (!best || shared > best_shared ||
                (shared == best_shared && owner.publication_order > best->publication_order)) {
                best        = &owner;
                best_shared = shared;
            }
        }
        return best;
    }

    // A checkpoint whose every catalog holder is a superseded branch, with no waiting reader.
    [[nodiscard]] bool superseded_only(Handle handle) const {
        bool held = false;
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) {
                if (point.handle != handle) { continue; }
                if (!owner.superseded) { return false; }
                held = true;
            }
        }
        if (std::any_of(shared_.begin(), shared_.end(),
                        [&](const auto& entry) { return entry.handle == handle; })) {
            return false;
        }
        for (const auto& waiting : waiting_) {
            if (contains(waiting.held, handle)) { return false; }
        }
        return held;
    }

    // Releases superseded-only checkpoints, in reclaim order, until `bytes` of Host are free.
    bool release_superseded_host(Program& program, std::size_t bytes,
                                 std::span<const Handle> excluded, ReclaimCursor& cursor) {
        std::vector<Handle> chosen;
        for (const auto& victim : cursor.victims) {
            const auto handle = victim.handle;
            if (contains(excluded, handle) || !references(handle) ||
                !program.valid_checkpoint(handle) || !superseded_only(handle) ||
                !may_revoke({&handle, 1}, cursor.rights)) {
                continue;
            }
            chosen.push_back(handle);
            if (program.host_bytes_released(chosen) >= bytes) { break; }
        }
        // Drop victims that add no Host release (keeps aliased blocks released as a union), so
        // Device/KV-only superseded history is not erased for a Host allocation it cannot help.
        auto released = program.host_bytes_released(chosen);
        for (std::size_t i = chosen.size(); i-- > 0;) {
            auto without = chosen;
            without.erase(without.begin() + static_cast<std::ptrdiff_t>(i));
            if (!without.empty() && program.host_bytes_released(without) >= released) {
                chosen = std::move(without);
            }
        }
        if (chosen.empty() || !released) { return false; }
        commit_release(program, chosen, cursor);
        return true;
    }

    [[nodiscard]] bool superseded_only(std::span<const Handle> handles) const {
        return !handles.empty() && std::all_of(handles.begin(), handles.end(), [&](auto handle) {
            return superseded_only(handle);
        });
    }

    struct Shared {
        Handle handle;
        std::uint64_t ordinal;
        CacheRetentionPriority priority;
        std::uint64_t retained_at;
        bool pinned = false;
        std::uint64_t since = 0; // as Point::since
        OwnerToken publisher = 0;
        // The publishing request's session key, kept with the entry: the owner may be pruned, or
        // not yet finished (which records Owner::session), when the entry is first used.
        std::optional<SessionKey> session;
        // Published with its dialogue's input point, at the end of that request's prompt; and
        // whether that dialogue has since continued from it (adopt).
        bool turn_end  = false;
        bool continued = false;
        // Another request has used it. Monotonic: priority.reused is a retention tier that
        // balance_reused() may demote, so it cannot record that history.
        bool external_use = false;
    };

    // Whether a request with `advice` may be the dialogue that published `shared`: not when both
    // name a session and the sessions differ. Without a session key on either side nothing tells
    // dialogues apart, and the first use is taken as that dialogue's next turn.
    [[nodiscard]] static bool same_dialogue(const Shared& shared, const auto& advice) {
        return !shared.session || !advice.session_key || *shared.session == *advice.session_key;
    }

    // Whether `point` is an input point at the same place as `shared`.
    [[nodiscard]] static bool same_input(Program& program, const Point& point, Handle shared) {
        if (point.role != CheckpointRole::InputReplay || !program.valid_checkpoint(point.handle) ||
            !program.valid_checkpoint(shared)) {
            return false;
        }
        const auto frontier = program.checkpoint_metadata(point.handle).frontier;
        return frontier == program.checkpoint_metadata(shared).frontier &&
               program.checkpoint_key(point.handle, frontier) ==
                   program.checkpoint_key(shared, frontier);
    }

    static bool contains(std::span<const Handle> handles, Handle handle) {
        return std::find(handles.begin(), handles.end(), handle) != handles.end();
    }

    Owner* find_owner(OwnerToken token) {
        const auto it = std::find_if(owners_.begin(), owners_.end(),
                                     [&](const auto& owner) { return owner.token == token; });
        return it == owners_.end() ? nullptr : &*it;
    }

    const Owner* find_owner(OwnerToken token) const {
        const auto it = std::find_if(owners_.begin(), owners_.end(),
                                     [&](const auto& owner) { return owner.token == token; });
        return it == owners_.end() ? nullptr : &*it;
    }

    Shared* find_shared(std::uint64_t ordinal) {
        const auto it = std::find_if(shared_.begin(), shared_.end(),
                                     [&](const auto& entry) { return entry.ordinal == ordinal; });
        return it == shared_.end() ? nullptr : &*it;
    }

    std::size_t catalog_reference_count(Handle handle) const {
        std::size_t count = 0;
        for (const auto& owner : owners_) {
            count += std::count_if(owner.points.begin(), owner.points.end(),
                                   [&](const auto& point) { return point.handle == handle; });
        }
        count += std::count_if(shared_.begin(), shared_.end(),
                               [&](const auto& entry) { return entry.handle == handle; });
        return count;
    }

    std::size_t reference_count(Handle handle) const {
        auto count = catalog_reference_count(handle);
        for (const auto& waiting : waiting_) { count += contains(waiting.held, handle); }
        return count;
    }

    bool references(Handle handle) const { return reference_count(handle) != 0; }

    bool remove_point(Program& program, Owner& owner, Handle handle) {
        if (reference_count(handle) == 1 && program.valid_checkpoint(handle) &&
            !program.release_checkpoint(handle)) {
            return false;
        }
        std::erase_if(owner.points, [&](const auto& point) { return point.handle == handle; });
        if (!catalog_reference_count(handle)) { index_.erase(handle); }
        return true;
    }

    void forget(Handle handle) {
        index_.erase(handle);
        for (auto& owner : owners_) {
            std::erase_if(owner.points, [&](const auto& point) { return point.handle == handle; });
        }
        std::erase_if(shared_, [&](const auto& entry) { return entry.handle == handle; });
        for (auto& waiting : waiting_) {
            if (std::erase(waiting.held, handle) && !waiting.binding) { ++waiting.revocations; }
        }
    }

    void release_unreferenced(Program& program, Handle handle) {
        if (!catalog_reference_count(handle)) { index_.erase(handle); }
        if (references(handle)) { return; }
        if (program.valid_checkpoint(handle) && !program.release_checkpoint(handle)) {
            throw std::logic_error("Native could not release an unreferenced checkpoint owner");
        }
    }

    void replace_points(Program& program, Owner& owner, std::span<const Handle> carried) {
        std::vector<Handle> old;
        for (const auto& point : owner.points) { old.push_back(point.handle); }
        // Carrying a point is not a use: a point the cache already holds keeps its age.
        std::vector<std::optional<std::uint64_t>> carried_since;
        carried_since.reserve(carried.size());
        for (const auto handle : carried) { carried_since.push_back(recorded_since(handle)); }
        owner.points.clear();
        for (std::size_t i = 0; i < carried.size(); ++i) {
            const auto handle = carried[i];
            if (!program.valid_checkpoint(handle)) { continue; }
            const auto summary = program.checkpoint_metadata(handle);
            if (summary.role == CheckpointRole::SharedPrefix) {
                throw std::logic_error("Native carried a public point as a private continuation");
            }
            owner.points.push_back(
                {handle, summary.role, carried_since[i].value_or(unproven_turnovers_)});
            index_.insert(program, handle, summary.frontier);
        }
        for (const auto handle : old) { release_unreferenced(program, handle); }
    }

    void prune(Program& program) {
        std::vector<Handle> stale;
        const auto inspect = [&](Handle handle) {
            if (!program.valid_checkpoint(handle) && !contains(stale, handle)) {
                stale.push_back(handle);
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) { inspect(point.handle); }
        }
        for (const auto& shared : shared_) { inspect(shared.handle); }
        for (const auto& waiting : waiting_) {
            for (const auto handle : waiting.held) { inspect(handle); }
        }
        for (const auto handle : stale) { forget(handle); }
        std::erase_if(owners_,
                      [](const auto& owner) { return !owner.active && owner.points.empty(); });
    }

    CacheRetentionPriority priority_for(Handle handle) const {
        CacheRetentionPriority result;
        const auto include = [&](CacheRetentionPriority priority) {
            if (priority.reused && (!result.reused || priority.last_demand > result.last_demand)) {
                result = priority;
            }
        };
        for (const auto& owner : owners_) {
            if (std::any_of(owner.points.begin(), owner.points.end(),
                            [&](const auto& point) { return point.handle == handle; })) {
                include(owner.priority);
            }
        }
        for (const auto& shared : shared_) {
            if (shared.handle == handle) { include(shared.priority); }
        }
        return result;
    }

    std::vector<Handle> victims() const {
        struct Ranked {
            Handle handle;
            CacheRetentionPriority priority;
            std::uint64_t age;
        };

        std::vector<Ranked> ranked;
        const auto add = [&](Handle handle, CacheRetentionPriority priority, std::uint64_t age) {
            const auto it = std::find_if(ranked.begin(), ranked.end(),
                                         [&](const auto& entry) { return entry.handle == handle; });
            if (it == ranked.end()) {
                ranked.push_back({handle, priority, age});
            } else if ((priority.reused && !it->priority.reused) ||
                       (priority.reused == it->priority.reused &&
                        (priority.reused ? priority.last_demand > it->priority.last_demand
                                         : age > it->age))) {
                *it = {handle, priority, age};
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) {
                add(point.handle, owner.priority, owner.retained_at);
            }
        }
        for (const auto& shared : shared_) {
            add(shared.handle, shared.priority, shared.retained_at);
        }
        for (const auto& waiting : waiting_) {
            for (const auto handle : waiting.held) { add(handle, {}, waiting.request); }
        }
        std::erase_if(ranked, [&](const auto& entry) { return pinned(entry.handle); });
        std::vector<Handle> superseded;
        for (const auto& entry : ranked) {
            if (superseded_only(entry.handle)) { superseded.push_back(entry.handle); }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [&](const auto& a, const auto& b) {
            const bool left  = contains(superseded, a.handle),
                       right = contains(superseded, b.handle);
            if (left != right) { return left; }
            if (a.priority.reused != b.priority.reused) { return !a.priority.reused; }
            return (a.priority.reused ? a.priority.last_demand : a.age) <
                   (b.priority.reused ? b.priority.last_demand : b.age);
        });
        std::vector<Handle> out;
        for (const auto& entry : ranked) { out.push_back(entry.handle); }
        return out;
    }

    [[nodiscard]] ReclaimCursor reclaim_order(Program& program) const {
        ReclaimCursor cursor;
        for (const auto handle : victims()) {
            const auto frontier = program.checkpoint_metadata(handle).frontier;
            cursor.victims.push_back({handle, priority_for(handle),
                                      demand_priority(program.checkpoint_key(handle, frontier))});
        }
        for (const auto& owner : owners_) {
            cursor.owners.push_back(
                {owner.token, owner.priority, owner.proven_frontier, points(owner.token)});
        }
        return cursor;
    }

    static std::uint64_t useful(ContextResourceUsage released, ContextResourceUsage shortage) {
        if (shortage.state_slots) { return std::min(released.state_slots, shortage.state_slots); }
        if (shortage.main_kv_pages) {
            return std::min(released.main_kv_pages, shortage.main_kv_pages);
        }
        if (shortage.backend_kv_pages) {
            return std::min(released.backend_kv_pages, shortage.backend_kv_pages);
        }
        return std::min(released.host_bytes, shortage.host_bytes);
    }

    [[nodiscard]] std::vector<Handle> surviving(Program& program,
                                                std::span<const Handle> removed) const {
        // Only advertised entries can replace a future cache lookup. Waiting-only
        // checkpoints remain physical holders, but are not a caller's lookup fallback.
        std::vector<Handle> kept;
        const auto include = [&](Handle handle) {
            if (!contains(removed, handle) && program.valid_checkpoint(handle) &&
                !contains(kept, handle)) {
                kept.push_back(handle);
            }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) { include(point.handle); }
        }
        for (const auto& shared : shared_) { include(shared.handle); }
        return kept;
    }

    using NativeReclaimPlan = decltype(std::declval<Program&>().plan_reclaim(
        std::span<const Handle>{}, std::span<const Handle>{}, ContextResourceUsage{}));
    using ReleaseAction = typename decltype(std::declval<Program&>().plan_releases(
        std::span<const Handle>{}, std::span<const Handle>{}, ContextResourceUsage{}))::value_type;

    struct ActionFacts {
        CacheRetentionPriority priority;
        bool superseded   = false;
        std::size_t order = 0;
        std::optional<std::vector<Handle>> kept;
        std::optional<std::uint64_t> loss;
    };

    // What one candidate release (a set of checkpoints) costs, which does not depend on which plan
    // is asking: the Host bytes it frees and its facts. A reclaim evaluates the same candidates for
    // every demotion plan, and recomputing them per plan made victim selection quadratic in the
    // number of checkpoints (seconds on a full Host tier). Handles only compare for equality, so
    // the set is found by a linear scan, which is cheap next to the Program calls it saves.
    struct CandidateMemo {
        std::vector<Handle> sources;
        std::optional<std::size_t> host_bytes;
        std::optional<std::size_t> state_bytes{}; // whole state images only, for a state run
        std::optional<ActionFacts> facts;
    };

    // Recovery loss of releasing a set from an evaluation's retained checkpoints (action_loss).
    // The second span names further checkpoints that are gone but not counted as lost.
    using PreparedLoss = PreparedRecoveryLoss<Handle>;

    struct GainFrontiers {
        const Base* base       = nullptr;
        std::uint32_t frontier = 0;
        std::vector<std::pair<std::uint32_t, Handle>> deepest_first;
    };

    struct PassedEntry {
        Handle entry;
        std::vector<Handle> later; // the input points past it on its lineage
    };

    // These facts live only until this synchronous evaluation mutates resources or yields.
    // The fixed victim cursor may outlive them; newly published points still count as fallback.
    struct Evaluation {
        const NativeReclaimPlan* native = nullptr;
        std::optional<std::vector<Handle>> retained;
        std::deque<CandidateMemo> candidates; // stable references while the deque grows
        // Candidate unions the Host victim search has priced so far in this reclaim step. Each
        // costs time linear in the checkpoint count on the Engine thread, so the step bounds the
        // total (kMaxReclaimPricingWork).
        std::uint64_t work = 0;
        // A search that reaches this much work stops, reports no victims and sets `exhausted`
        // (host_victims_in_order).
        std::uint64_t work_limit = UINT64_MAX;
        bool exhausted           = false;
        // Per capture admission: each retained checkpoint's recovery frontier, deepest first
        // (base_recovery_gain). An evaluation sees at most a couple of admissions.
        std::vector<GainFrontiers> gain_frontiers;
        // The retained set's recovery-loss table (retained_loss).
        PreparedLoss prepared_loss;
        bool prepared_loss_tried = false;
        // The prompt-end entries a later input point has passed (passed_prompt_ends), found once:
        // every priced union asks, and looking them up each time cost a scan of every cached input
        // point per entry in the union, outside what kMaxReclaimPricingWork counts.
        mutable std::optional<std::vector<PassedEntry>> passed;
        // One Host release plan for every victim search of a reclaim (release_plan): the checkpoints
        // the reclaim excludes, and the plan over its whole cursor once built.
        std::optional<std::vector<Handle>> release_base_excluded;
        std::optional<std::vector<ReleaseAction>> release_base;
    };

    // Each entry holds a copy of its source set, and the greedy loop offers a new union for every
    // plan at every step, so the set count is capped: once it is full a candidate is simply
    // evaluated without the memo (nullptr), which is what the unmemoised path already does.
    static constexpr std::size_t kMaxCandidateMemos = 1024;
    // Opening picks a blocked placement search retries from (see host_victims_in_order).
    static constexpr std::size_t kMaxOpeningRetries = 4;
    // Candidate unions one reclaim step prices across all its demotion plans. Every plan runs its
    // own Host victim search, and a search over N checkpoints prices up to N unions per round for
    // up to N rounds, each costing O(N): with a full Host tier of a few hundred checkpoints and
    // dozens of plans one step took seconds, and an admission that needed several steps held every
    // resident lane still for minutes (decode at 0 tok/s, GPU idle). Once a step has priced this
    // many unions and has an action to take, the remaining plans are left for the next step, which
    // plans afresh against the cache this step changed; with no action yet, pricing goes on to four
    // times the cap before giving up on demotions (releases are still offered). The budget is
    // checked at every union a search prices, not only between plans: one search over many small
    // Host entries can need a round per victim and price tens of thousands of unions by itself.
    // The cut is deterministic (a count, not a clock) and loses no data: an unpriced plan is
    // simply not chosen this step. It never costs progress either: a step whose bounded pricing
    // finds nothing it can do prices again without the budget (see reclaim).
    static constexpr std::uint64_t kMaxReclaimPricingWork = 1024;
    // The most extra pricing a capped step may spend on one checkpoint's own demotions before it
    // releases proven history instead (#648): a release of a session that later turns resume costs
    // their recomputation (60-85 s for 108K-127K tokens on an RTX 3090), and a demotion that needs
    // more than this many unions still gives way to the release.
    static constexpr std::uint64_t kProvenDemotionPricingWork = 16 * kMaxReclaimPricingWork;
    // Prefill each extra priced union must be able to save. A union cost about 6 us on the RTX 3090
    // host at 120-190 cached entries (many-user churn, Qwen3.8-27B), so this keeps the repricing
    // under about 5% of the recomputation it may avoid: the whole budget for a 100K-token session,
    // about 6,700 unions for a 2K-token chat, and nothing for history that costs under 120 us.
    static constexpr std::uint64_t kRepricingPrefillNsPerUnion = 120'000;

    // The repricing budget for a release whose recovery loss is `loss` prompt tokens (rank.loss,
    // already scaled down when the store can restore it): the prefill those tokens would take,
    // one union per kRepricingPrefillNsPerUnion of it, at most proven_demotion_work_cap_.
    [[nodiscard]] std::uint64_t proven_repricing_work(std::uint64_t loss) const noexcept {
        if (loss == 0) { return 0; }
        const auto prefill = costs_.prefill_ns(make_prefill_work(0, loss, 0, 0, 0));
        return std::min<std::uint64_t>(proven_demotion_work_cap_,
                                       prefill / kRepricingPrefillNsPerUnion);
    }

    [[nodiscard]] static CandidateMemo* candidate_memo(Evaluation& evaluation,
                                                       std::span<const Handle> sources) {
        for (auto& memo : evaluation.candidates) {
            if (memo.sources.size() == sources.size() &&
                std::all_of(sources.begin(), sources.end(),
                            [&](Handle handle) { return contains(memo.sources, handle); })) {
                return &memo;
            }
        }
        if (evaluation.candidates.size() >= kMaxCandidateMemos) { return nullptr; }
        evaluation.candidates.push_back({.sources = {sources.begin(), sources.end()}});
        return &evaluation.candidates.back();
    }

    [[nodiscard]] std::span<const Handle> retained(Program& program, Evaluation& evaluation) const {
        if (!evaluation.retained) { evaluation.retained = surviving(program, {}); }
        return *evaluation.retained;
    }

    // A prompt-end entry (Shared::turn_end) that no other request has used, once a later input
    // point on its lineage survives, only serves an edit of the turn it ended: the next turn
    // resumes from that input point. Priced by recovery loss alone it cost everything back to the
    // previous fallback while the input point above it cost only the turn between them, so a full
    // tier kept the old entry, released the dialogue's newest prompt, and every later turn
    // recomputed from the old entry (#769). Releasing such an entry therefore costs one token: not
    // zero, as losing an edit is still a loss and a release that loses nothing still goes first
    // (as stored_loss ranks a restorable loss).
    struct ClosedSplit {
        std::vector<Handle> open;   // priced as before
        std::vector<Handle> closed; // passed prompt-end entries
    };

    // The loss of releasing open and closed together, `open_loss` being open's against survivors
    // that exclude closed.
    [[nodiscard]] static std::uint64_t closed_split_loss(const ClosedSplit& split,
                                                         std::uint64_t open_loss) {
        return split.closed.empty() ? open_loss : std::max<std::uint64_t>(1, open_loss);
    }

    [[nodiscard]] ClosedSplit split_closed(Program& program, std::span<const Handle> removed,
                                           const Evaluation& evaluation) const {
        const auto& passed = passed_prompt_ends(program, evaluation);
        ClosedSplit out;
        for (const auto handle : removed) {
            // Passed while one of the later input points survives this release.
            const bool closed = std::any_of(passed.begin(), passed.end(), [&](const auto& entry) {
                return entry.entry == handle &&
                       std::any_of(entry.later.begin(), entry.later.end(),
                                   [&](const auto point) { return !contains(removed, point); });
            });
            (closed ? out.closed : out.open).push_back(handle);
        }
        return out;
    }

    // The unused prompt-end entries (Shared::turn_end) below a later input point on their lineage,
    // each with those points.
    [[nodiscard]] const std::vector<PassedEntry>& passed_prompt_ends(Program& program,
                                                                     const Evaluation& evaluation) const {
        if (evaluation.passed) { return *evaluation.passed; }
        auto& out = evaluation.passed.emplace();
        for (const auto& shared : shared_) {
            if (!shared.turn_end || shared.pinned || shared.external_use || shared.priority.reused ||
                !program.valid_checkpoint(shared.handle)) {
                continue;
            }
            const auto frontier = program.checkpoint_metadata(shared.handle).frontier;
            const auto key      = program.checkpoint_key(shared.handle, frontier);
            PassedEntry entry{.entry = shared.handle, .later = {}};
            for (const auto& owner : owners_) {
                for (const auto& point : owner.points) {
                    if (point.role == CheckpointRole::InputReplay && program.valid_checkpoint(point.handle) &&
                        program.checkpoint_metadata(point.handle).frontier > frontier &&
                        program.checkpoint_key(point.handle, frontier) == key) {
                        entry.later.push_back(point.handle);
                    }
                }
            }
            if (!entry.later.empty()) { out.push_back(std::move(entry)); }
        }
        return out;
    }

    [[nodiscard]] std::uint64_t recovery_loss(Program& program, std::span<const Handle> removed,
                                              std::span<const Handle> kept,
                                              const Evaluation& evaluation) const {
        if (removed.empty()) { return 0; }
        return evaluation.native ? evaluation.native->recovery_loss(removed, kept)
                                 : program.checkpoint_recovery_loss(removed, kept);
    }

    [[nodiscard]] std::span<const Handle> action_survivors(Program& program,
                                                           std::span<const Handle> sources,
                                                           ActionFacts& facts,
                                                           Evaluation& evaluation) const {
        if (!facts.kept) {
            facts.kept.emplace();
            const auto all = retained(program, evaluation);
            facts.kept->reserve(all.size());
            for (const auto handle : all) {
                if (!contains(sources, handle)) { facts.kept->push_back(handle); }
            }
        }
        return *facts.kept;
    }

    [[nodiscard]] std::uint64_t action_loss(Program& program, std::span<const Handle> sources,
                                            ActionFacts& facts, Evaluation& evaluation) const {
        if (!facts.loss) {
            if (sources.empty()) {
                facts.loss = 0;
            } else if (const auto* prepared = retained_loss(program, evaluation)) {
                // The survivors here are the retained set less `sources`, which is what the
                // prepared table answers without rebuilding and sorting the set per candidate.
                const auto split = split_closed(program, sources, evaluation);
                facts.loss       = closed_split_loss(
                    split, split.open.empty()
                                     ? 0
                                     : stored_loss(sources, (*prepared)(split.open, split.closed)));
            } else {
                const auto split = split_closed(program, sources, evaluation);
                facts.loss       = closed_split_loss(
                    split, stored_loss(sources, recovery_loss(program, split.open,
                                                                    action_survivors(program, sources,
                                                                                     facts, evaluation),
                                                                    evaluation)));
            }
        }
        return *facts.loss;
    }

    // The recovery loss of releasing a set from the retained checkpoints, prepared once per
    // evaluation when the Program (or its Native plan) can prepare one; nullptr otherwise, and
    // when the tests turn the memo off to compare the answers.
    [[nodiscard]] const PreparedLoss* retained_loss(Program& program,
                                                    Evaluation& evaluation) const {
        if (!candidate_memo_) { return nullptr; }
        if (!evaluation.prepared_loss_tried) {
            evaluation.prepared_loss_tried = true;
            const auto all                 = retained(program, evaluation);
            if (evaluation.native) {
                if constexpr (requires { evaluation.native->prepare_recovery_loss(all); }) {
                    evaluation.prepared_loss = evaluation.native->prepare_recovery_loss(all);
                }
            } else if constexpr (requires { program.prepare_checkpoint_recovery_loss(all); }) {
                evaluation.prepared_loss = program.prepare_checkpoint_recovery_loss(all);
            }
        }
        return evaluation.prepared_loss ? &evaluation.prepared_loss : nullptr;
    }

    // The store's image size when every catalog holder of every source is a continuation or
    // shared prefix the store holds in full; nullopt when any source would be recomputed (a
    // waiting reader's only copy, or a holder the store does not hold as it is now).
    [[nodiscard]] std::optional<std::uint64_t>
    stored_image_bytes(std::span<const Handle> sources) const {
        if (!durability_.stored_bytes || sources.empty()) { return std::nullopt; }
        std::vector<OwnerToken> holders;
        std::uint64_t shared_bytes = 0;
        for (const auto handle : sources) {
            bool held = false;
            if (std::any_of(shared_.begin(), shared_.end(),
                            [&](const auto& entry) { return entry.handle == handle; })) {
                const auto stored = durability_.shared_stored_bytes
                                        ? durability_.shared_stored_bytes(handle)
                                        : std::nullopt;
                if (!stored) { return std::nullopt; }
                shared_bytes = *stored > UINT64_MAX - shared_bytes ? UINT64_MAX
                                                                   : shared_bytes + *stored;
                held = true;
            }
            for (const auto& owner : owners_) {
                if (std::none_of(owner.points.begin(), owner.points.end(),
                                 [&](const auto& point) { return point.handle == handle; })) {
                    continue;
                }
                held = true;
                if (std::find(holders.begin(), holders.end(), owner.token) == holders.end()) {
                    holders.push_back(owner.token);
                }
            }
            if (!held) { return std::nullopt; }
        }
        std::uint64_t bytes = shared_bytes;
        for (const auto token : holders) {
            const auto stored = durability_.stored_bytes(token);
            if (!stored) { return std::nullopt; }
            bytes = *stored > UINT64_MAX - bytes ? UINT64_MAX : bytes + *stored;
        }
        return bytes;
    }

    // Recovery loss is counted in prompt tokens to recompute. A loss the store can restore costs
    // its read and upload instead: the same tokens, scaled by restore time over prefill time. The
    // upload stays priced on the whole stored bytes: they can be several images (one per holder),
    // and which checkpoint a later request would resume from is not known here.
    [[nodiscard]] std::uint64_t stored_loss(std::span<const Handle> sources,
                                            std::uint64_t loss) const {
        if (loss == 0) { return 0; }
        const auto bytes = stored_image_bytes(sources);
        if (!bytes) { return loss; }
        const auto prefill = costs_.prefill_ns(make_prefill_work(0, loss, 0, 0, 0));
        const auto restore = store_restore_ns(*bytes);
        if (prefill == 0 || restore >= prefill) { return loss; }
        // restore < prefill, so the result is below `loss`. At least one token: a restorable loss
        // is still a loss, ranked after any release that loses nothing.
        const auto scaled = static_cast<std::uint64_t>(static_cast<long double>(loss) *
                                                       static_cast<long double>(restore) /
                                                       static_cast<long double>(prefill));
        return std::max<std::uint64_t>(1, scaled);
    }

    [[nodiscard]] CacheRetentionPriority action_priority(Program& program,
                                                         std::span<const Handle> sources,
                                                         const ReclaimCursor& cursor,
                                                         const Evaluation& evaluation) const {
        CacheRetentionPriority priority;
        if (sources.empty()) { return priority; }
        const auto include = [&](CacheRetentionPriority candidate) {
            if (candidate.reused &&
                (!priority.reused || candidate.last_demand > priority.last_demand)) {
                priority = candidate;
            }
        };
        for (const auto& victim : cursor.victims) {
            if (!contains(sources, victim.handle)) { continue; }
            const auto private_owner =
                std::any_of(cursor.owners.begin(), cursor.owners.end(), [&](const auto& owner) {
                    return contains(owner.points, victim.handle);
                });
            if (!private_owner) { include(victim.priority); }
        }
        for (const auto& proof : cursor.owners) {
            if (!proof.priority.reused) { continue; }
            const auto* owner = find_owner(proof.owner);
            bool affected     = false;
            bool covered      = owner != nullptr;
            for (const auto handle : proof.points) {
                if (!contains(sources, handle)) { continue; }
                affected      = true;
                bool fallback = false;
                if (owner) {
                    const auto frontier = program.checkpoint_metadata(handle).frontier;
                    for (const auto& point : owner->points) {
                        if (contains(sources, point.handle) ||
                            !program.valid_checkpoint(point.handle)) {
                            continue;
                        }
                        const auto candidate = program.checkpoint_metadata(point.handle).frontier;
                        if (candidate < proof.proven_frontier || candidate > frontier) { continue; }
                        const auto loss =
                            recovery_loss(program, {&handle, 1}, {&point.handle, 1}, evaluation);
                        if (loss == frontier - candidate) {
                            fallback = true;
                            break;
                        }
                    }
                }
                covered = covered && fallback;
            }
            // The hot grant protects already adopted progress. A later exact same-owner
            // checkpoint can cover that proof while an unproven suffix is reclaimed.
            if (affected && !covered) { include(proof.priority); }
        }
        return priority;
    }

    [[nodiscard]] ActionFacts action_facts(Program& program, std::span<const Handle> sources,
                                           const ReclaimCursor& cursor,
                                           const Evaluation& evaluation) const {
        ActionFacts facts{.priority   = action_priority(program, sources, cursor, evaluation),
                          .superseded = superseded_only(sources)};
        if (!sources.empty()) {
            for (std::size_t i = 0; i < cursor.victims.size(); ++i) {
                if (contains(sources, cursor.victims[i].handle)) { facts.order = i; }
            }
        }
        return facts;
    }

    struct ActionRank {
        CacheRetentionPriority priority;
        bool superseded       = false;
        std::uint64_t loss    = 0;
        std::uint64_t units   = 0;
        std::size_t order     = 0;
        std::uint64_t waiting = 0;
    };

    [[nodiscard]] ActionRank rank_action(Program& program, std::span<const Handle> sources,
                                         ActionFacts& facts, std::uint64_t units,
                                         Evaluation& evaluation, bool preserving = false) const {
        // Superseded history is evict-first at zero loss, also as a demotion's Host victims.
        return {.priority   = facts.priority,
                .superseded = facts.superseded,
                .loss       = preserving || facts.superseded
                                  ? 0
                                  : action_loss(program, sources, facts, evaluation),
                .units      = units,
                .order      = facts.order,
                .waiting    = preserving ? 0 : waiting_ticket(sources)};
    }

    static bool less_rank(const ActionRank& left, const ActionRank& right) {
        if (bool(left.waiting) != bool(right.waiting)) { return !left.waiting; }
        if (left.waiting != right.waiting) { return left.waiting > right.waiting; }
        if (left.superseded != right.superseded) { return left.superseded; }
        if (left.priority.reused != right.priority.reused) { return !left.priority.reused; }
        if (left.priority.reused && left.priority.last_demand != right.priority.last_demand) {
            return left.priority.last_demand < right.priority.last_demand;
        }
        if (!left.priority.reused) {
            const core::Uint128 a = core::wide_multiply(left.loss, right.units);
            const core::Uint128 b = core::wide_multiply(right.loss, left.units);
            if (core::wide_less(a, b)) { return true; }
            if (core::wide_less(b, a)) { return false; }
        }
        return left.order < right.order;
    }

    [[nodiscard]] Admission preservation_admission(Program& program,
                                                   std::span<const Handle> sources,
                                                   const ReclaimCursor& cursor,
                                                   CacheRetentionPriority priority) const {
        Admission result{.priority = priority,
                         .sources  = std::vector<Handle>(sources.begin(), sources.end())};
        std::uint32_t deepest = 0;
        for (const auto handle : sources) {
            const auto frontier = program.checkpoint_metadata(handle).frontier;
            if (!result.checkpoint || frontier > deepest) {
                result.checkpoint = handle;
                deepest           = frontier;
            }
            const auto found =
                std::find_if(cursor.victims.begin(), cursor.victims.end(),
                             [&](const auto& victim) { return victim.handle == handle; });
            const auto demand =
                found == cursor.victims.end() ? CacheRetentionPriority{} : found->demand;
            if (demand.reused &&
                (!result.demand.reused || demand.last_demand > result.demand.last_demand)) {
                result.demand = demand;
            }
        }
        if (result.demand.reused) { result.priority = result.demand; }
        return result;
    }

    [[nodiscard]] std::uint64_t recovery_gain(Program& program, const Admission& admission,
                                              std::span<const Handle> kept,
                                              const Evaluation& evaluation = {}) const {
        if (admission.base) {
            std::uint32_t fallback = 0;
            for (const auto handle : kept) {
                fallback = std::max(fallback, program.checkpoint_recovery_frontier(
                                                  handle, *admission.base, admission.frontier));
            }
            return admission.frontier - fallback;
        }
        if (admission.checkpoint && program.valid_checkpoint(*admission.checkpoint)) {
            auto sources = admission.sources;
            if (sources.empty()) { sources.push_back(*admission.checkpoint); }
            auto other = std::vector<Handle>(kept.begin(), kept.end());
            std::erase_if(other, [&](auto handle) { return contains(sources, handle); });
            const auto split = split_closed(program, sources, evaluation);
            return closed_split_loss(split, recovery_loss(program, split.open, other, evaluation));
        }
        return 0;
    }

    [[nodiscard]] bool admits(Program& program, std::span<const Handle> removed, ActionFacts& facts,
                              const std::optional<Admission>& admission,
                              const ReclaimCursor& cursor, Evaluation& evaluation,
                              bool preserving = false) const {
        if (!preserving && !may_revoke(removed, cursor.rights)) { return false; }
        if (!admission) { return true; }
        const auto victim = facts.priority;
        if (victim.reused && (!admission->priority.reused ||
                              victim.last_demand >= admission->priority.last_demand)) {
            return false;
        }
        // A superseded branch is evict-first: its loss does not count against a new write.
        const auto loss =
            preserving || facts.superseded ? 0 : action_loss(program, removed, facts, evaluation);
        // This outer budget also covers Host victims of a preservation transfer. A hot
        // migration source cannot lend its permissions to the capture that requested space.
        if (cursor.gain_limit && (cursor.sacrificed >= *cursor.gain_limit ||
                                  loss >= *cursor.gain_limit - cursor.sacrificed)) {
            return false;
        }
        if (admission->demand.reused) { return true; }
        // The tests turn the memo off to check that the answers are the same either way.
        const auto gone = preserving ? std::span<const Handle>{} : removed;
        if (admission->base && candidate_memo_) {
            return base_recovery_gain(program, *admission, gone, evaluation) > loss;
        }
        // A preservation (a checkpoint moving tiers): what keeping it saves is its own loss
        // against the survivors of this release, which the prepared table answers directly.
        if (!admission->base && admission->checkpoint &&
            program.valid_checkpoint(*admission->checkpoint)) {
            if (const auto* prepared = retained_loss(program, evaluation)) {
                auto sources = admission->sources;
                if (sources.empty()) { sources.push_back(*admission->checkpoint); }
                const auto split = split_closed(program, sources, evaluation);
                auto absent      = split.closed;
                absent.insert(absent.end(), gone.begin(), gone.end());
                const auto saved = split.open.empty() ? 0 : (*prepared)(split.open, absent);
                return closed_split_loss(split, saved) > loss;
            }
        }
        const auto kept = preserving ? retained(program, evaluation)
                                     : action_survivors(program, removed, facts, evaluation);
        return recovery_gain(program, *admission, kept, evaluation) > loss;
    }

    // When the cache's newest holder of `handle` took it in unproven (Point::since); nullopt
    // when no owner or shared entry holds it.
    [[nodiscard]] std::optional<std::uint64_t> recorded_since(Handle handle) const {
        std::optional<std::uint64_t> since;
        const auto include = [&](std::uint64_t value) {
            since = since ? std::max(*since, value) : value;
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) {
                if (point.handle == handle) { include(point.since); }
            }
        }
        for (const auto& shared : shared_) {
            if (shared.handle == handle) { include(shared.since); }
        }
        return since;
    }

    // The unproven pool: distinct checkpoints no repeat demand protects. A reused owner's
    // protection covers its points up to the position it was actually adopted at
    // (proven_frontier); a newer point past it is as unproven as a one-off (action_priority
    // treats it the same way when an earlier point survives to cover the proof; when none
    // does, counting it here only makes the pool larger and the ageing slower).
    [[nodiscard]] std::size_t unproven_pool_size(const Program& program) const {
        std::vector<Handle> unproven, proven;
        const auto add = [&](Handle handle, bool reused) {
            auto& into = reused ? proven : unproven;
            if (!contains(into, handle)) { into.push_back(handle); }
        };
        for (const auto& owner : owners_) {
            for (const auto& point : owner.points) {
                const bool covered =
                    owner.priority.reused && program.valid_checkpoint(point.handle) &&
                    program.checkpoint_metadata(point.handle).frontier <= owner.proven_frontier;
                add(point.handle, covered);
            }
        }
        // A pinned prefix is never released, so it never turns over and is not in the pool.
        for (const auto& shared : shared_) {
            if (!shared.pinned) { add(shared.handle, shared.priority.reused); }
        }
        return static_cast<std::size_t>(std::count_if(
            unproven.begin(), unproven.end(), [&](Handle h) { return !contains(proven, h); }));
    }

    // How many turnovers of the unproven pool halve an unproven entry's claim to its place
    // (unproven_claim).
    static constexpr std::uint64_t kUnprovenClaimHalvingTurnovers = 32;

    // What an unproven entry's place is worth to it against an unproven write: the tokens its
    // release would cost (`loss`), halved for every kUnprovenClaimHalvingTurnovers turnovers of
    // the unproven pool it has sat through unused. Each unproven write advances the clock by
    // 1/pool of a turnover, the pool as it was at that write (begin_reclaim).
    //
    // Without it, a write had to outweigh the entry it displaces: a tier filled early by long
    // one-off prompts then refused every later, shorter one-off for good, and the tier held
    // whatever arrived first however stale. With it, a fresh entry keeps its full claim (so a
    // stream of one-off prompts does not pay a Host write per request), and an old one is
    // eventually replaced by anything at least half as valuable, oldest first. A long, costly
    // prompt keeps its place proportionally longer than a short one. Proven (reused) history
    // is not in this pool.
    [[nodiscard]] std::uint64_t unproven_claim(std::span<const Handle> sources,
                                               std::uint64_t loss) const {
        std::uint64_t since = 0;
        for (const auto handle : sources) {
            since = std::max(since, recorded_since(handle).value_or(0));
        }
        const auto age      = unproven_turnovers_ > since ? unproven_turnovers_ - since : 0;
        const auto period   = kTurnoverUnit * kUnprovenClaimHalvingTurnovers;
        const auto halvings = age / period;
        return halvings >= 64 ? 0 : loss >> halvings;
    }

    // The victims of an unproven optional write: one release action, from unproven history,
    // whose claim (unproven_claim) is below the write's gain. Superseded history goes first,
    // then the weakest claim, then reclaim order; history a waiting request holds goes last.
    // An empty list when no release is needed, nullopt when the write is refused, and no
    // answer at all (std::nullopt of the outer optional) when no single action it may take
    // frees enough: the caller's combination search then decides as before. Cost: one pricing
    // per action, each against the evaluation's prepared tables, and one byte check per chosen
    // action.
    [[nodiscard]] std::optional<std::optional<std::vector<Handle>>>
    unproven_write_victims(Program& program, const auto& actions, std::size_t required,
                           const Admission& admission, const ReclaimCursor& cursor,
                           Evaluation& evaluation) const {
        bool sufficient = false;
        for (const auto& action : actions) {
            if (action.released.host_bytes >= required) {
                sufficient = true;
                break;
            }
        }
        if (!sufficient) { return std::nullopt; }
        const auto gain  = base_recovery_gain(program, admission, {}, evaluation);
        const auto claim = gain > cursor.sacrificed ? gain - cursor.sacrificed : 0;
        struct Choice {
            std::size_t action;
            bool superseded;
            std::uint64_t waiting;
            std::uint64_t value;
            std::size_t order;
        };
        // The actions this write may take: unproven history it may revoke. When none of them
        // frees enough alone (only proven or protected history does), a combination might, so
        // the caller's search decides.
        struct Eligible {
            std::size_t action;
            ActionFacts facts;
        };
        std::vector<Eligible> eligible;
        bool alone = false;
        for (std::size_t i = 0; i < actions.size(); ++i) {
            const auto& sources = actions[i].sources;
            if (!may_revoke(sources, cursor.rights)) { continue; }
            auto facts = action_facts(program, sources, cursor, evaluation);
            if (facts.priority.reused) { continue; } // proven history: never for an unproven write
            alone = alone || actions[i].released.host_bytes >= required;
            eligible.push_back({i, std::move(facts)});
        }
        if (!alone) { return std::nullopt; }
        std::vector<Choice> choices;
        for (auto& [i, facts] : eligible) {
            const auto& sources = actions[i].sources;
            if (actions[i].released.host_bytes < required) { continue; }
            const auto value =
                facts.superseded
                    ? 0
                    : unproven_claim(sources, action_loss(program, sources, facts, evaluation));
            if (value >= claim) { continue; }
            choices.push_back({i, facts.superseded, waiting_ticket(sources), value, facts.order});
        }
        std::sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) {
            if (bool(a.waiting) != bool(b.waiting)) { return !a.waiting; }
            if (a.superseded != b.superseded) { return a.superseded; }
            if (a.value != b.value) { return a.value < b.value; }
            return a.order < b.order;
        });
        // The plan's quote says what an action frees; the Program confirms the chosen one.
        constexpr std::size_t kChecked = 4;
        for (std::size_t i = 0; i < choices.size() && i < kChecked; ++i) {
            const auto& sources = actions[choices[i].action].sources;
            if (program.host_bytes_released(sources) >= required) {
                return std::optional<std::vector<Handle>>(
                    std::vector<Handle>(sources.begin(), sources.end()));
            }
        }
        using Refused = std::optional<std::vector<Handle>>;
        return std::optional<Refused>(Refused{}); // refused
    }

    // recovery_gain of a capture (an admission with a base) against the retained checkpoints less
    // `removed`, which is what every candidate the victim search prices asks. Each retained
    // checkpoint's recovery frontier for the capture does not depend on the candidate, so it is
    // asked of the Program once per evaluation and kept deepest first: a candidate then costs a
    // scan past its own few sources, not one Program call per retained checkpoint. Pricing every
    // candidate against every survivor made a capture into a full Host tier cost about 2N^2 calls
    // (135,461 at 260 checkpoints), several times per request (test_one_shot_capture_...).
    [[nodiscard]] std::uint64_t base_recovery_gain(Program& program, const Admission& admission,
                                                   std::span<const Handle> removed,
                                                   Evaluation& evaluation) const {
        auto found = std::find_if(evaluation.gain_frontiers.begin(),
                                  evaluation.gain_frontiers.end(), [&](const auto& entry) {
                                      return entry.base == admission.base &&
                                             entry.frontier == admission.frontier;
                                  });
        if (found == evaluation.gain_frontiers.end()) {
            GainFrontiers entry{.base = admission.base, .frontier = admission.frontier};
            for (const auto handle : retained(program, evaluation)) {
                const auto depth = program.checkpoint_recovery_frontier(handle, *admission.base,
                                                                        admission.frontier);
                if (depth) { entry.deepest_first.push_back({depth, handle}); }
            }
            std::stable_sort(entry.deepest_first.begin(), entry.deepest_first.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            evaluation.gain_frontiers.push_back(std::move(entry));
            found = std::prev(evaluation.gain_frontiers.end());
        }
        std::uint32_t fallback = 0;
        for (const auto& [depth, handle] : found->deepest_first) {
            if (!contains(removed, handle)) {
                fallback = depth;
                break;
            }
        }
        return admission.frontier - fallback;
    }

    // The loss commit_release books for `handles` when the quote did not carry one.
    [[nodiscard]] std::uint64_t committed_loss(Program& program,
                                               std::span<const Handle> handles) const {
        const auto split = split_closed(program, handles, Evaluation{});
        return closed_split_loss(
            split, stored_loss(handles, split.open.empty()
                                            ? 0
                                            : program.checkpoint_recovery_loss(
                                                  split.open, surviving(program, handles))));
    }

    void commit_release(Program& program, std::span<const Handle> handles, ReclaimCursor& cursor,
                        std::optional<std::uint64_t> quoted_loss = std::nullopt) {
        if (handles.empty()) { return; }
        if (!may_revoke(handles, cursor.rights)) {
            throw std::logic_error("cache release lacks waiting-source revocation rights");
        }
        notify_releasing(program, handles);
        const auto loss = cursor.gain_limit && !superseded_only(handles)
                              ? (quoted_loss ? *quoted_loss : committed_loss(program, handles))
                              : 0;
        for (const auto handle : handles) {
            if (!erase(program, handle, cursor.rights)) {
                throw std::logic_error("quoted cache release changed before commit");
            }
        }
        cursor.sacrificed =
            loss > UINT64_MAX - cursor.sacrificed ? UINT64_MAX : cursor.sacrificed + loss;
    }

    // The Host history a demotion displaces to make room for its destination. Room is what the
    // quote can place, not the free byte total: a fragmented backing can hold enough bytes in runs
    // too short for one page or state image, and a quote that counted them would fail to allocate
    // and be quoted again on every pass (#402).
    template <class Demotion>
    [[nodiscard]] std::optional<std::vector<Handle>>
    demotion_host_victims(Program& program, const Demotion& plan, std::span<const Handle> excluded,
                          const Admission& preservation, const ReclaimCursor& cursor,
                          Evaluation& evaluation) const {
        auto protected_sources = std::vector<Handle>(excluded.begin(), excluded.end());
        protected_sources.insert(protected_sources.end(), plan.sources.begin(), plan.sources.end());
        // A Program that places by allocator extents gets the destination's unit, so the victims
        // are judged by the runs they leave and not by the bytes they free (#406).
        std::size_t unit = 0;
        if constexpr (requires { plan.host_unit; }) { unit = plan.host_unit; }
        return host_victims_in_order(program, plan.host_bytes, preservation.checkpoint, {},
                                     protected_sources, preservation, cursor, evaluation, false,
                                     plan.host_placeable, needs_state_run(plan), 0, unit,
                                     plan.released.state_slots != 0);
    }

    // A Host state image takes one contiguous run. When the quote can place none, freeing bytes is
    // not enough: KV pages released from scattered runs may leave no run an image fits (#304).
    template <class Demotion>
    [[nodiscard]] static bool needs_state_run(const Demotion& plan) {
        return plan.released.state_slots && plan.host_bytes > plan.host_placeable;
    }

    // Host bytes of the whole state images releasing `handles` frees: each leaves a run that fits
    // any other image. Programs without separate image runs count every released byte.
    [[nodiscard]] static std::size_t state_bytes_released(Program& program,
                                                          std::span<const Handle> handles) {
        if constexpr (requires { program.host_state_bytes_released(handles); }) {
            return program.host_state_bytes_released(handles);
        } else {
            return program.host_bytes_released(handles);
        }
    }

    // The Host release actions one victim search chooses from. A reclaim step prices one Host
    // victim search per demotion plan, and each used to ask the Program for a release plan over
    // the whole cursor, which only its own sources (and the incoming checkpoint) leave out: about
    // 0.7 ms each at 150 cached entries, five or so per step, most of a step's time on a full
    // tier. A Program whose plans filter by exclusion (Model::kReleasePlansFilterByExclusion)
    // is asked once per reclaim evaluation, over the cursor less the reclaim's own exclusions,
    // and each search takes the actions none of whose sources it excludes. The candidate-memo
    // switch turns this off too, so the equivalence tests compare it with asking every time.
    [[nodiscard]] std::vector<ReleaseAction> release_plan(Program& program, std::span<const Handle> allowed,
                                                    std::span<const Handle> excluded,
                                                    std::optional<Handle> incoming,
                                                    std::span<const Handle> later_snapshots,
                                                    const ReclaimCursor& cursor,
                                                    Evaluation& evaluation,
                                                    std::size_t required) const {
        bool shared = false;
        if constexpr (requires { Model::kReleasePlansFilterByExclusion; }) {
            shared = Model::kReleasePlansFilterByExclusion;
        }
        const auto& base_excluded = evaluation.release_base_excluded;
        if (!shared || !candidate_memo_ || !base_excluded || !later_snapshots.empty() ||
            !std::all_of(base_excluded->begin(), base_excluded->end(),
                         [&](Handle handle) { return contains(excluded, handle); })) {
            return program.plan_releases(allowed, excluded, {.host_bytes = required});
        }
        if (!evaluation.release_base) {
            std::vector<Handle> everything;
            for (const auto& victim : cursor.victims) {
                if (!contains(*base_excluded, victim.handle) && references(victim.handle) &&
                    program.valid_checkpoint(victim.handle)) {
                    everything.push_back(victim.handle);
                }
            }
            evaluation.release_base =
                program.plan_releases(everything, *base_excluded, {.host_bytes = required});
        }
        std::vector<ReleaseAction> out;
        out.reserve(evaluation.release_base->size());
        for (const auto& action : *evaluation.release_base) {
            if (std::all_of(action.sources.begin(), action.sources.end(), [&](Handle handle) {
                    return handle != incoming && contains(allowed, handle);
                })) {
                out.push_back(action);
            }
        }
        return out;
    }

    [[nodiscard]] std::optional<std::vector<Handle>>
    host_victims_in_order(Program& program, std::size_t bytes, std::optional<Handle> incoming,
                          std::span<const Handle> later_snapshots, std::span<const Handle> excluded,
                          std::optional<Admission> admission, const ReclaimCursor& cursor,
                          Evaluation& evaluation, bool bytes_are_shortage = false,
                          std::size_t placeable = SIZE_MAX, bool state_run = false,
                          std::size_t reserve_bytes = 0, std::size_t unit = 0,
                          bool image_destination = false) const {
        const auto usage = program.physical_usage();
        const auto free =
            std::min<std::size_t>(usage.capacity.host_bytes - usage.occupied.host_bytes, placeable);
        const auto required = bytes_are_shortage ? bytes : (bytes > free ? bytes - free : 0);
        if (!required) { return std::vector<Handle>{}; }
        // A target above the cache's budget can never be met by evicting cached history. A caller
        // measuring against the whole backing (a pause snapshot, which may also use the reserve
        // that paused snapshots sit in) says how far above the budget the backing reaches.
        if (!bytes_are_shortage && bytes > usage.capacity.host_bytes + reserve_bytes) {
            return std::nullopt;
        }
        if (!admission && incoming) {
            admission = preservation_admission(
                program, {&*incoming, 1}, cursor,
                action_priority(program, {&*incoming, 1}, cursor, evaluation));
        }
        std::vector<Handle> allowed;
        for (const auto& victim : cursor.victims) {
            const auto handle = victim.handle;
            if (incoming != handle && !contains(excluded, handle) && references(handle) &&
                program.valid_checkpoint(handle)) {
                allowed.push_back(handle);
            }
        }
        // Paused snapshots are offered only by required recovery and keep their explicit
        // Engine order; ordinary optional writes cannot acquire these rights.
        if (!admission) {
            for (const auto handle : later_snapshots) {
                if (!contains(excluded, handle) && !contains(allowed, handle) &&
                    program.valid_checkpoint(handle)) {
                    allowed.push_back(handle);
                }
            }
        }
        auto actions = release_plan(program, allowed, excluded, incoming, later_snapshots, cursor,
                                    evaluation, required);
        // Placeable bytes describe the current free runs and are not additive with the bytes of
        // arbitrary Host allocations: victims can free enough bytes yet leave every run shorter
        // than the destination needs. A Program that can simulate its allocator says whether the
        // runs left by a victim set place the destination; that, not the byte total, ends the
        // search (#406). Such a destination's progress is every byte a candidate frees, since a
        // run can grow from pages or images alike.
        bool placing = false;
        if constexpr (requires(std::span<const Handle> set) {
                          { program.host_free_runs_after_release(set) } -> std::convertible_to<HostFreeRuns>;
                      }) {
            placing = unit != 0 && !bytes_are_shortage;
        }
        if (placing) { state_run = false; }
        // An optional write that no second request has proven (the end of a one-off prompt, say)
        // takes one unproven entry's place or nothing, decided without the combination search.
        if (admission && admission->base && !admission->demand.reused && !placing &&
            !state_run && later_snapshots.empty() &&
            (!cursor.admission || !cursor.admission->demand.reused)) {
            if (auto decided = unproven_write_victims(program, actions, required, *admission,
                                                      cursor, evaluation)) {
                return *decided;
            }
        }
        const auto placed = [&](std::span<const Handle> set) {
            if constexpr (requires { program.host_free_runs_after_release(set); }) {
                return host_places(program.host_free_runs_after_release(set), bytes, unit,
                                   image_destination);
            } else {
                return true;
            }
        };
        // One greedy search over the actions, optionally forced to start from action `first`.
        const auto grow = [&](std::optional<std::size_t> first)
                -> std::optional<std::vector<Handle>> {
            auto remaining = actions;
            std::vector<Handle> selected;
            std::size_t released = 0;
            bool opening         = true;
            // The shortage is the bytes beyond the placeable ones; freeing bytes next to a stranded
            // hole can place the destination with fewer, so only the simulation ends a placing search.
            while (placing ? !placed(selected) : released < required) {
                std::optional<std::size_t> best;
                std::vector<Handle> best_union;
                std::size_t best_bytes = 0;
                ActionRank best_rank;
                std::size_t best_snapshot_order = 0;
                for (std::size_t i = 0; i < remaining.size(); ++i) {
                    if (opening && first && i != *first) { continue; }
                    auto combined = selected;
                    for (const auto handle : remaining[i].sources) {
                        if (!contains(combined, handle)) { combined.push_back(handle); }
                    }
                    // The caller's pricing budget is spent: this search is abandoned (see reclaim).
                    if (evaluation.work >= evaluation.work_limit) {
                        evaluation.exhausted = true;
                        return std::nullopt;
                    }
                    ++evaluation.work;
                    // The same candidate comes up for every plan of one reclaim: what it frees and its
                    // facts are computed once per evaluation. Only the cheap facts stay cached (the
                    // survivor list is rebuilt per use), so the cache does not grow with the square of
                    // the checkpoint count.
                    CandidateMemo* const memo =
                        candidate_memo_ ? candidate_memo(evaluation, combined) : nullptr;
                    const auto released_by = [&] {
                        return state_run ? state_bytes_released(program, combined)
                                         : program.host_bytes_released(combined);
                    };
                    std::size_t amount;
                    if (memo) {
                        auto& cached = state_run ? memo->state_bytes : memo->host_bytes;
                        if (!cached) { cached = released_by(); }
                        amount = *cached;
                    } else {
                        amount = released_by();
                    }
                    if (amount <= released) { continue; }
                    ActionFacts uncached;
                    if (memo) {
                        if (!memo->facts) { memo->facts = action_facts(program, combined, cursor, evaluation); }
                    } else {
                        uncached = action_facts(program, combined, cursor, evaluation);
                    }
                    ActionFacts& facts        = memo ? *memo->facts : uncached;
                    const auto drop_survivors = [&] {
                        if (memo) { memo->facts->kept.reset(); }
                    };
                    // A migration must satisfy both its own preservation rights and the
                    // optional capture that requested space. Source heat cannot grant the
                    // outer capture permission to erase unrelated hot Host history.
                    if (!admits(program, combined, facts, admission, cursor, evaluation) ||
                        !admits(program, combined, facts, cursor.admission, cursor, evaluation)) {
                        drop_survivors();
                        continue;
                    }
                    const auto rank            = rank_action(program, combined, facts,
                                                             std::min<std::size_t>(amount, required), evaluation);
                    drop_survivors();
                    std::size_t snapshot_order = 0;
                    for (std::size_t snapshot = 0; snapshot < later_snapshots.size(); ++snapshot) {
                        if (contains(combined, later_snapshots[snapshot])) {
                            snapshot_order = snapshot + 1;
                        }
                    }
                    // Ordinary history is exhausted before Engine-owned paused snapshots.
                    // Snapshot candidates retain the Engine's explicit youngest-first order.
                    if (!best || snapshot_order < best_snapshot_order ||
                        (snapshot_order == best_snapshot_order && less_rank(rank, best_rank))) {
                        best                = i;
                        best_union          = std::move(combined);
                        best_bytes          = amount;
                        best_rank           = rank;
                        best_snapshot_order = snapshot_order;
                    }
                }
                if (!best) { return std::nullopt; }
                selected = std::move(best_union);
                released = best_bytes;
                remaining.erase(remaining.begin() + *best);
                opening = false;
            }
            return selected;
        };
        auto found = grow(std::nullopt);
        // The greedy order can dead-end: its first pick frees an extent that joins no run, and the
        // union with any later action is then refused by admission (the recovery loss reaches the
        // gain limit), although a later action alone is admissible and would place. Retry from
        // each action as the opening pick; this only runs when the search would otherwise report
        // the demotion blocked. A search costs at most one extent simulation per round and one
        // candidate scan per action in a round, so N actions cost O(N^2) per search. Retrying
        // every opening would make a blocked demotion O(N^3), on a path every reclaim pass can
        // take again. The retries are therefore capped at kMaxOpeningRetries, and the total is
        // (1 + kMaxOpeningRetries) searches. Per-union facts are already shared through the
        // candidate memo, so a retry mostly re-ranks cached data.
        //
        // The retried openings are the actions that do the most for the destination on their own
        // (#432): one extent simulation each ranks them by the placeable bytes (pages) or the
        // longest run (a state image) their release alone leaves, so the action that joins a hole
        // into a page is tried first however dear the greedy rank makes it. That adds N
        // simulations to a blocked search, keeping it O(N^2).
        //
        // The cap is still a trade of completeness for bounded cost. Choosing a victim set whose
        // freed extents join into a run of a page is a subset-selection problem, and the Program
        // contract exposes only the runs left by a candidate set, not where each candidate sits,
        // so a page that only two specific actions together can open, neither of which helps
        // alone, can still be missed. What a miss costs: the demotion is reported blocked,
        // nothing is released or demoted, and the caller releases the incoming checkpoint instead
        // of demoting it. That loses a cache entry and never returns wrong data
        // (test_placement_search_cap_misses_safely pins the miss).
        if (!found && placing) {
            std::vector<std::pair<std::size_t, std::size_t>> openings; // (progress alone, action)
            openings.reserve(actions.size());
            for (std::size_t i = 0; i < actions.size(); ++i) {
                std::size_t progress = 0;
                if constexpr (requires { program.host_free_runs_after_release(actions[i].sources); }) {
                    const HostFreeRuns runs = program.host_free_runs_after_release(actions[i].sources);
                    progress = image_destination ? longest_host_run(runs.runs)
                                                 : host_placeable_bytes(runs.runs, unit);
                }
                openings.emplace_back(progress, i);
            }
            std::stable_sort(openings.begin(), openings.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            const auto retries = std::min<std::size_t>(openings.size(), kMaxOpeningRetries);
            for (std::size_t r = 0; r < retries && !found; ++r) {
                found = grow(openings[r].second);
            }
        }
        return found;
    }

    // Write-on-evict: the inactive, live continuations about to lose a point, while every point is
    // still valid. Superseded branches are not offered: they are evict-first because nothing is
    // expected to come back to them.
    void notify_releasing(Program& program, std::span<const Handle> handles) {
        if (!durability_.releasing) { return; }
        std::vector<RetainedOwner> affected;
        for (const auto& owner : owners_) {
            if (owner.active || owner.superseded || owner.points.empty()) { continue; }
            // Only when the release takes the point the conversation resumes from (its deepest):
            // losing a shallower anchor or input point leaves the next turn served from the cache,
            // and exporting the whole conversation for it would stall the worker for nothing.
            const Point* deepest = nullptr;
            std::uint32_t deepest_frontier = 0;
            for (const auto& point : owner.points) {
                if (!program.valid_checkpoint(point.handle)) { continue; }
                const auto frontier = program.checkpoint_metadata(point.handle).frontier;
                if (!deepest || frontier > deepest_frontier) {
                    deepest          = &point;
                    deepest_frontier = frontier;
                }
            }
            if (!deepest || !contains(handles, deepest->handle)) { continue; }
            auto points = this->points(owner.token);
            if (!std::all_of(points.begin(), points.end(),
                             [&](auto point) { return program.valid_checkpoint(point); })) {
                continue;
            }
            affected.push_back({.token   = owner.token,
                                .active  = false,
                                .session = owner.session,
                                .points  = std::move(points)});
        }
        if (!affected.empty()) { durability_.releasing(affected); }
    }

    void balance_reused(Program& program) {
        const auto amounts = [](ContextResourceUsage r) {
            return std::array<std::uint64_t, 4>{r.state_slots, r.main_kv_pages, r.backend_kv_pages,
                                                r.host_bytes};
        };

        struct ProtectedEntry {
            CacheRetentionPriority* priority;
            std::uint64_t* retained_at;
            std::uint64_t ordinal;
            std::vector<Handle> handles;
            std::optional<std::array<std::uint64_t, 4>> footprint;
            std::vector<std::uint64_t*> since; // restarted when the entry loses protection
        };

        std::vector<ProtectedEntry> entries;
        for (auto& owner : owners_) {
            if (!owner.priority.reused) { continue; }
            std::vector<Handle> handles;
            std::vector<std::uint64_t*> since;
            handles.reserve(owner.points.size());
            for (auto& point : owner.points) {
                handles.push_back(point.handle);
                since.push_back(&point.since);
            }
            entries.push_back({&owner.priority, &owner.retained_at, owner.token, std::move(handles),
                               std::nullopt, std::move(since)});
        }
        for (auto& shared : shared_) {
            if (shared.priority.reused && !shared.pinned) {
                entries.push_back({&shared.priority, &shared.retained_at, shared.ordinal,
                                   {shared.handle}, std::nullopt, {&shared.since}});
            }
        }
        if (entries.empty()) { return; }
        const auto capacities = amounts(program.physical_usage().capacity);
        std::vector<Handle> reused;
        for (;;) {
            reused.clear();
            for (const auto& entry : entries) {
                if (!entry.priority->reused) { continue; }
                for (const auto handle : entry.handles) {
                    if (!contains(reused, handle)) { reused.push_back(handle); }
                }
            }
            if (reused.empty()) { return; }
            // Shared physical objects still count once in the whole protected set.
            const auto usage       = amounts(program.checkpoint_footprint(reused));
            ProtectedEntry* demote = nullptr;
            // Only Host bytes have a soft target. Protection matters where losing a checkpoint
            // loses its work, which is the Host tier. Device KV pages and state slots are the
            // working set: moving a protected checkpoint from them to the Host loses nothing, and
            // one long dialogue can hold most of the Device pool by itself (#397).
            constexpr std::size_t kHostBytes = 3;
            for (const std::size_t resource : {kHostBytes}) {
                if (usage[resource] <= capacities[resource] * 3ULL / 4ULL) { continue; }
                ProtectedEntry* newest = nullptr;
                ProtectedEntry* oldest = nullptr;
                for (auto& entry : entries) {
                    if (!entry.priority->reused) { continue; }
                    // This loop only changes protection priority, never Native contents.
                    if (!entry.footprint) {
                        entry.footprint = amounts(program.checkpoint_footprint(entry.handles));
                    }
                    if (!(*entry.footprint)[resource]) { continue; }
                    if (!newest || entry.priority->last_demand > newest->priority->last_demand ||
                        (entry.priority->last_demand == newest->priority->last_demand &&
                         entry.ordinal > newest->ordinal)) {
                        newest = &entry;
                    }
                    if (!oldest || entry.priority->last_demand < oldest->priority->last_demand ||
                        (entry.priority->last_demand == oldest->priority->last_demand &&
                         entry.ordinal < oldest->ordinal)) {
                        oldest = &entry;
                    }
                }
                if (oldest != newest) { demote = oldest; }
            }
            if (!demote) { return; }
            demote->priority->reused = false;
            *demote->retained_at     = ++clock_;
            // It re-enters the unproven pool as new: its claim fades from now (unproven_claim).
            for (auto* since : demote->since) { *since = unproven_turnovers_; }
        }
    }

    bool enabled_;
    ContextMachineCostModel costs_;
    Durability durability_;
    PrefixIndex<Model> index_;
    bool candidate_memo_ = true;
    std::uint64_t pricing_work_cap_ = kMaxReclaimPricingWork;
    std::uint64_t proven_demotion_work_cap_ = kProvenDemotionPricingWork;
    // Optional writes of unproven checkpoints decided so far (begin_reclaim): the clock an
    // unproven entry ages by (unproven_claim).
    std::uint64_t unproven_turnovers_ = 0;
    std::vector<Owner> owners_;
    std::vector<Shared> shared_;
    std::vector<WaitingSource> waiting_;
    // Shared anchors whose retirement a waiting request's hold refused; retried when a hold ends.
    std::vector<Handle> retire_deferred_;
    static constexpr std::size_t kDemandCapacity = 256;
    // Uncovered tokens an earlier prompt must add for a later one extending it to count as
    // demand: chat framing and a common system prompt are shorter.
    static constexpr std::uint32_t kExtendedDemandTokens = 1024;
    std::vector<Demand> demand_;
    std::uint64_t clock_   = 0;
    std::uint64_t ordinal_ = 0;
};
} // namespace ninfer::runtime
