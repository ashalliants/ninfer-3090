#include "runtime/engine/context_cache/recovery_loss.h"
#include "runtime/engine/context_cache/resource_manager.h"

#include <algorithm>
#include <numeric>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <tuple>
#include <vector>

namespace {

using Usage = ninfer::runtime::ContextResourceUsage;
using Key   = std::vector<std::uint32_t>;
using Role  = ninfer::runtime::CheckpointRole;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Handle {
    std::uint32_t index;
    friend bool operator==(Handle, Handle) = default;
};

struct Base {
    struct Summary {
        std::uint32_t prompt_tokens;
        bool publish_continuation = true;
    };

    struct Advice {
        bool update_session_index = true;
        std::optional<std::uint64_t> session_key;
    };

    Key tokens;
    Advice advice;
    std::vector<std::uint32_t> captures;

    [[nodiscard]] const auto& capture_frontiers() const { return captures; }

    [[nodiscard]] Summary summary() const { return {static_cast<std::uint32_t>(tokens.size())}; }

    [[nodiscard]] const Advice& context_cache() const { return advice; }

    [[nodiscard]] std::optional<Key> prefix_shortlist_key(std::uint32_t frontier) const {
        if (frontier > tokens.size()) { return std::nullopt; }
        return Key(tokens.begin(), tokens.begin() + frontier);
    }
};

struct Source {
    std::optional<Handle> checkpoint;
    std::uint32_t reused_tokens = 0;
    ninfer::runtime::PrefillWork remaining_work;
    std::vector<ninfer::runtime::ContextTransferRequirement> transfers;
    bool consume_source = false;
    bool take_private   = false;
    std::vector<Handle> retired_points;
    std::vector<Handle> private_points;
};

// Concrete immutable contents and their Host aliases, without cache policy or an allocator.
// The production stores have separate tests for actual allocation and transfer lifetimes.
struct Program {
    struct Content {
        Key tokens;
        std::vector<std::size_t> host_blocks;
        bool evictable           = true;
        bool alive               = true;
        bool device_state        = true;
        bool leased              = false;
        bool release_blocked     = false;
        bool demotion_blocked    = false;
        std::uint32_t main_pages = 1;
        std::optional<std::uint32_t> demotion_page_limit;
        std::optional<std::size_t> demotion_bytes;
        Role role = Role::SharedPrefix;
    };

    struct HostBlock {
        std::size_t bytes;
        bool external_reference;
        bool image = false;
        // Where the block sits in the Host backing, when the fixture models free runs.
        std::optional<std::size_t> offset;
    };

    struct Metadata {
        std::uint32_t frontier;
        Role role;
        bool leased;
    };

    struct Summary {
        Key key;
        std::uint32_t frontier;
        bool fully_device;
        Usage evictable_resources;
        bool leased;
        Role role;
    };

    struct PhysicalUsage {
        Usage capacity;
        Usage occupied;
    };

    std::size_t host_capacity;
    // The pause snapshot reserve beyond `host_capacity` (the budget): blocks may fill it.
    std::size_t host_reserve_bytes = 0;
    std::vector<Content> contents;
    std::vector<HostBlock> blocks;
    std::vector<Handle> released;
    std::vector<Handle> demoted;
    std::vector<std::vector<Handle>> demotion_submissions;
    std::uint32_t main_capacity    = 1024;
    std::uint32_t state_capacity   = 64;
    bool transfer_in_progress      = false;
    bool combined_demotion_blocked = false;
    // Free Host bytes stranded in runs too short to place a page or state image: counted free,
    // never placeable. A demotion that needs them fails to allocate.
    std::size_t host_fragment_bytes  = 0;
    std::uint64_t placement_failures = 0;
    // Calls into the operations whose cost grows with the number of checkpoints. The real Program
    // pays O(checkpoints) for each, so a drop in these counts is a drop in Engine-thread time.
    mutable std::uint64_t host_bytes_released_calls = 0;
    mutable std::uint64_t checkpoint_key_calls      = 0;
    mutable std::uint64_t host_release_plans        = 0; // plan_releases calls for a Host shortage
    mutable std::uint64_t recovery_loss_calls       = 0;
    // Survivors handed to those calls: the real Program sorts and scans each list.
    mutable std::uint64_t recovery_loss_survivors = 0;
    mutable std::uint64_t recovery_frontier_calls = 0;
    mutable std::uint64_t recovery_loss_tables    = 0;
    mutable std::uint64_t recovery_loss_queries   = 0;

    // Host state images of image_bytes each take one contiguous run (0: no such model). Free runs
    // that fit one are image_runs plus those released images leave, less images placed since.
    std::size_t image_bytes   = 0;
    std::size_t image_runs    = 0;
    std::size_t placed_images = 0;

    std::size_t host_block(std::size_t bytes, bool external_reference = false, bool image = false) {
        blocks.push_back({bytes, external_reference, image, std::nullopt});
        return blocks.size() - 1;
    }

    // Allocator extents (#406). With `run_unit` set, the Host backing is modelled by byte ranges:
    // `base_free_runs` plus the ranges of blocks nothing references, and a destination of whole
    // `run_unit` pages places only into runs that hold one. Blocks without an offset are
    // not placed anywhere.
    std::size_t run_unit = 0;
    mutable std::size_t run_simulations = 0; // calls to host_free_runs_after_release
    std::vector<ninfer::runtime::HostRun> base_free_runs;

    std::size_t host_block_at(std::size_t offset, std::size_t bytes) {
        blocks.push_back({bytes, false, false, offset});
        return blocks.size() - 1;
    }

    [[nodiscard]] ninfer::runtime::HostFreeRuns free_runs() const {
        ninfer::runtime::HostFreeRuns result{.runs             = base_free_runs,
                                             .general_capacity = host_capacity,
                                             .occupied         = physical_usage().occupied.host_bytes};
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            if (blocks[block].offset && !blocks[block].external_reference &&
                std::none_of(contents.begin(), contents.end(),
                             [&](const auto& content) { return references(content, block); })) {
                result.runs.push_back({*blocks[block].offset, blocks[block].bytes});
            }
        }
        ninfer::runtime::coalesce_host_runs(result.runs);
        return result;
    }

    [[nodiscard]] ninfer::runtime::HostFreeRuns
    host_free_runs_after_release(std::span<const Handle> victims) const {
        ++run_simulations;
        std::vector<ninfer::runtime::HostRun> freed;
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            if (!blocks[block].offset || blocks[block].external_reference) { continue; }
            bool referenced = false;
            bool survives   = false;
            for (std::uint32_t index = 0; index < contents.size(); ++index) {
                if (!references(contents[index], block)) { continue; }
                referenced = true;
                if (!contents[index].evictable ||
                    std::find(victims.begin(), victims.end(), Handle{index}) == victims.end()) {
                    survives = true;
                }
            }
            if (referenced && !survives) { freed.push_back({*blocks[block].offset, blocks[block].bytes}); }
        }
        return ninfer::runtime::host_runs_after_release(free_runs(), freed);
    }

    [[nodiscard]] std::size_t free_image_runs() const {
        std::size_t freed = 0;
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            if (blocks[block].image && !blocks[block].external_reference &&
                std::none_of(contents.begin(), contents.end(),
                             [&](const auto& content) { return references(content, block); })) {
                ++freed;
            }
        }
        return image_runs + freed - std::min(image_runs + freed, placed_images);
    }

    [[nodiscard]] std::size_t host_state_bytes_released(std::span<const Handle> victims) const {
        if (!image_bytes) { return host_bytes_released(victims); } // no image runs modelled
        std::size_t bytes = 0;
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            if (!blocks[block].image || blocks[block].external_reference) { continue; }
            bool referenced = false;
            bool survives   = false;
            for (std::uint32_t index = 0; index < contents.size(); ++index) {
                if (!references(contents[index], block)) { continue; }
                referenced = true;
                if (!contents[index].evictable ||
                    std::find(victims.begin(), victims.end(), Handle{index}) == victims.end()) {
                    survives = true;
                }
            }
            if (referenced && !survives) { bytes += blocks[block].bytes; }
        }
        return bytes;
    }

    Handle add(Key tokens, std::vector<std::size_t> host_blocks = {},
               Role role = Role::SharedPrefix) {
        const Handle handle{static_cast<std::uint32_t>(contents.size())};
        contents.push_back({std::move(tokens), std::move(host_blocks)});
        contents.back().role = role;
        require(physical_usage().occupied.host_bytes <= host_capacity,
                "fixture exceeded its physical Host capacity");
        return handle;
    }

    [[nodiscard]] bool references(const Content& content, std::size_t block) const {
        return content.alive && std::find(content.host_blocks.begin(), content.host_blocks.end(),
                                          block) != content.host_blocks.end();
    }

    [[nodiscard]] Usage checkpoint_footprint(std::span<const Handle> handles) const {
        Usage result;
        std::vector<std::size_t> unique;
        for (const auto handle : handles) {
            const auto& content = contents.at(handle.index);
            require(content.alive, "cache queried a released checkpoint");
            result.state_slots += content.device_state;
            result.main_kv_pages += content.main_pages;
            for (const auto block : content.host_blocks) {
                if (std::find(unique.begin(), unique.end(), block) == unique.end()) {
                    unique.push_back(block);
                    result.host_bytes += blocks.at(block).bytes;
                }
            }
        }
        return result;
    }

    [[nodiscard]] Metadata checkpoint_metadata(Handle handle) const {
        const auto& content = contents.at(handle.index);
        require(content.alive, "cache queried a released checkpoint");
        return {static_cast<std::uint32_t>(content.tokens.size()), content.role, content.leased};
    }

    [[nodiscard]] Summary checkpoint_summary(Handle handle) const {
        const auto& content = contents.at(handle.index);
        const auto usage    = checkpoint_footprint({&handle, 1});
        return {content.tokens,
                static_cast<std::uint32_t>(content.tokens.size()),
                content.host_blocks.empty(),
                content.evictable ? usage : Usage{},
                content.leased,
                content.role};
    }

    [[nodiscard]] Key checkpoint_key(Handle handle, std::uint32_t frontier) const {
        ++checkpoint_key_calls;
        const auto& content = contents.at(handle.index);
        require(content.alive && frontier <= content.tokens.size(), "invalid prefix identity read");
        return {content.tokens.begin(), content.tokens.begin() + frontier};
    }

    [[nodiscard]] PhysicalUsage physical_usage() const {
        PhysicalUsage result{.capacity = {.state_slots      = state_capacity,
                                          .main_kv_pages    = main_capacity,
                                          .backend_kv_pages = 1024,
                                          .host_bytes       = host_capacity}};
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            if (blocks[block].external_reference ||
                std::any_of(contents.begin(), contents.end(),
                            [&](const auto& content) { return references(content, block); })) {
                result.occupied.host_bytes += blocks[block].bytes;
            }
        }
        // Bytes above the budget sit in the pause snapshot reserve, which the cache does not plan
        // with: only the budget's share is reported occupied.
        if (host_reserve_bytes) {
            result.occupied.host_bytes = std::min(result.occupied.host_bytes, host_capacity);
        }
        return result;
    }

    [[nodiscard]] std::size_t host_bytes_released(std::span<const Handle> victims) const {
        ++host_bytes_released_calls;
        std::size_t bytes = 0;
        for (std::size_t block = 0; block < blocks.size(); ++block) {
            if (blocks[block].external_reference) { continue; }
            bool referenced = false;
            bool survives   = false;
            for (std::uint32_t index = 0; index < contents.size(); ++index) {
                if (!references(contents[index], block)) { continue; }
                referenced = true;
                if (!contents[index].evictable ||
                    std::find(victims.begin(), victims.end(), Handle{index}) == victims.end()) {
                    survives = true;
                }
            }
            if (referenced && !survives) { bytes += blocks[block].bytes; }
        }
        return bytes;
    }

    [[nodiscard]] bool valid_checkpoint(Handle handle) const {
        return handle.index < contents.size() && contents[handle.index].alive;
    }

    bool release_checkpoint(Handle handle) {
        auto& content = contents.at(handle.index);
        if (!content.alive || !content.evictable || content.release_blocked) { return false; }
        content.alive = false;
        released.push_back(handle);
        return true;
    }

    [[nodiscard]] std::optional<Source> inspect_source(const Base& base,
                                                       std::optional<Handle> handle,
                                                       bool consume                    = false,
                                                       std::span<const Handle> carried = {},
                                                       std::span<const Handle> retired = {}) const {
        Source source{.checkpoint = handle};
        source.consume_source = consume;
        source.take_private   = consume;
        source.retired_points.assign(retired.begin(), retired.end());
        for (const auto point : carried) {
            if (!handle || !valid_checkpoint(point)) { continue; }
            const auto& content = contents.at(point.index);
            if (content.role != Role::Continuation &&
                content.tokens.size() <= contents.at(handle->index).tokens.size()) {
                source.private_points.push_back(point);
            }
        }
        if (handle) {
            const auto summary = checkpoint_summary(*handle);
            if (base.prefix_shortlist_key(summary.frontier) != summary.key) { return std::nullopt; }
            source.reused_tokens = summary.frontier;
            const auto footprint = checkpoint_footprint({&*handle, 1});
            if (footprint.host_bytes) {
                source.transfers.push_back({
                    .direction = ninfer::runtime::ContextTransferDirection::HostToDevice,
                    .work      = {.payload_bytes = footprint.host_bytes},
                });
            }
        }
        source.remaining_work.tokens = base.tokens.size() - source.reused_tokens;
        return source;
    }

    [[nodiscard]] bool has_context_transaction() const { return transfer_in_progress; }

    bool release_redundant_host(std::span<const Handle>) { return false; }

    struct Demotion {
        Handle handle;
        std::size_t host_bytes;
        std::vector<Handle> sources;
        Usage released;
        std::vector<std::pair<Handle, std::uint32_t>> main_parts;
        std::size_t host_placeable = 0;
        std::size_t host_unit      = 0; // the page size the destination is placed in (#406)
    };

    [[nodiscard]] std::size_t host_placeable() const {
        if (run_unit) {
            const auto runs = free_runs();
            return std::min(ninfer::runtime::host_placeable_bytes(runs.runs, run_unit),
                            runs.budget_free());
        }
        const auto usage = physical_usage();
        const auto free  = usage.capacity.host_bytes - usage.occupied.host_bytes;
        return free - std::min(free, host_fragment_bytes);
    }

    struct Release {
        std::vector<Handle> sources;
        Usage released;
    };

    struct ReclaimPlan {
        struct Batch {
            const Program* program;
            Usage shortage;
            std::vector<Demotion> ordered;

            bool append(const Demotion& demotion) {
                ordered.push_back(demotion);
                return true;
            }

            [[nodiscard]] bool covers(const Release& release) const {
                return program->covers_release(ordered, release.sources, shortage);
            }

            [[nodiscard]] std::optional<Demotion> finish() const {
                return program->combined_demotion(ordered, shortage);
            }
        };

        const Program* program;
        std::vector<Demotion> demotions;
        std::vector<Release> releases;

        [[nodiscard]] Batch begin_kv_batch(Usage shortage) const { return {program, shortage}; }

        [[nodiscard]] std::uint64_t recovery_loss(std::span<const Handle> removed,
                                                  std::span<const Handle> surviving) const {
            return program->checkpoint_recovery_loss(removed, surviving);
        }

        [[nodiscard]] auto prepare_recovery_loss(std::span<const Handle> retained) const {
            return program->prepare_checkpoint_recovery_loss(retained);
        }
    };

    [[nodiscard]] ReclaimPlan plan_reclaim(std::span<const Handle> allowed,
                                           std::span<const Handle> excluded, Usage shortage) const {
        return {this, demotion_options(allowed, excluded, shortage),
                plan_releases(allowed, excluded, shortage)};
    }

    [[nodiscard]] std::vector<Demotion> demotion_options(std::span<const Handle> allowed,
                                                         std::span<const Handle> excluded,
                                                         Usage shortage) const {
        std::vector<Demotion> result;
        for (const auto handle : allowed) {
            const auto& content = contents.at(handle.index);
            if (!content.alive || !content.evictable || content.leased || !content.demotion_bytes ||
                std::find(excluded.begin(), excluded.end(), handle) != excluded.end()) {
                continue;
            }
            Usage released;
            if (shortage.state_slots && content.device_state) {
                released.state_slots = 1;
            } else if (!shortage.state_slots && shortage.main_kv_pages) {
                released.main_kv_pages =
                    std::min({shortage.main_kv_pages, content.main_pages,
                              content.demotion_page_limit.value_or(content.main_pages)});
            }
            const auto units = released.state_slots + released.main_kv_pages;
            if (!units) { continue; }
            result.push_back(
                {handle,
                 *content.demotion_bytes * units,
                 {handle},
                 released,
                 released.main_kv_pages
                     ? std::vector<std::pair<Handle, std::uint32_t>>{{handle,
                                                                      released.main_kv_pages}}
                     : std::vector<std::pair<Handle, std::uint32_t>>{},
                 released.state_slots && image_bytes
                     ? std::min(host_placeable(), free_image_runs() * image_bytes)
                     : host_placeable(),
                 run_unit});
        }
        return result;
    }

    [[nodiscard]] std::optional<Demotion> combined_demotion(std::span<const Demotion> ordered,
                                                            Usage shortage) const {
        if (ordered.empty() || shortage.state_slots || !shortage.main_kv_pages) {
            return std::nullopt;
        }
        Demotion combined{ordered.front().handle, 0, {}, {}};
        auto remaining          = shortage.main_kv_pages;
        auto host_left          = host_placeable();
        combined.host_placeable = host_left;
        // The fixture supplies disjoint, explicit page quantities. Physical aliases,
        // reservations and transfer leases belong to the Native contract tests.
        for (const auto& plan : ordered) {
            if (plan.main_parts.empty()) { break; }
            for (const auto& [handle, pages] : plan.main_parts) {
                const auto bytes = *contents.at(handle.index).demotion_bytes;
                const auto take  = static_cast<std::uint32_t>(std::min<std::size_t>(
                    std::min(remaining, pages), bytes ? host_left / bytes : remaining));
                if (take) {
                    combined.main_parts.emplace_back(handle, take);
                    combined.sources.push_back(handle);
                    combined.released.main_kv_pages += take;
                    combined.host_bytes += take * bytes;
                    remaining -= take;
                    host_left -= take * bytes;
                }
                if (take < pages || !remaining) {
                    return combined.main_parts.empty() ? std::nullopt
                                                       : std::optional(std::move(combined));
                }
            }
        }
        return combined.main_parts.empty() ? std::nullopt : std::optional(std::move(combined));
    }

    [[nodiscard]] bool covers_release(std::span<const Demotion> ordered,
                                      std::span<const Handle> removed, Usage shortage) const {
        if (shortage.state_slots || shortage.host_bytes || !shortage.main_kv_pages) {
            return false;
        }
        std::vector<std::uint32_t> covered(contents.size());
        for (const auto& plan : ordered) {
            for (const auto& [handle, pages] : plan.main_parts) {
                covered.at(handle.index) = std::max(covered.at(handle.index), pages);
            }
        }
        bool releases_pages = false;
        for (const auto handle : removed) {
            const auto& content = contents.at(handle.index);
            if (!content.alive || !content.evictable || content.leased || content.release_blocked ||
                covered.at(handle.index) < content.main_pages) {
                return false;
            }
            releases_pages = releases_pages || content.main_pages != 0;
        }
        return releases_pages;
    }

    [[nodiscard]] std::vector<Release> plan_releases(std::span<const Handle> allowed,
                                                     std::span<const Handle> excluded,
                                                     Usage shortage) const {
        if (shortage.host_bytes) { ++host_release_plans; }
        const auto eligible = [&](Handle handle) {
            const auto& content = contents.at(handle.index);
            return content.alive && content.evictable && !content.leased &&
                   !content.release_blocked &&
                   std::find(allowed.begin(), allowed.end(), handle) != allowed.end() &&
                   std::find(excluded.begin(), excluded.end(), handle) == excluded.end();
        };
        std::vector<Release> result;
        const auto append = [&](std::vector<Handle> sources) {
            if (sources.empty() || !std::all_of(sources.begin(), sources.end(), eligible)) {
                return;
            }
            Usage released;
            for (const auto handle : sources) {
                const auto& content = contents.at(handle.index);
                released.state_slots += content.device_state;
                released.main_kv_pages += content.main_pages;
            }
            released.host_bytes = host_bytes_released(sources);
            const bool useful   = shortage.state_slots        ? released.state_slots != 0
                                  : shortage.main_kv_pages    ? released.main_kv_pages != 0
                                  : shortage.backend_kv_pages ? false
                                                              : released.host_bytes != 0;
            if (!useful) { return; }
            if (std::none_of(result.begin(), result.end(),
                             [&](const auto& action) { return action.sources == sources; })) {
                result.push_back({std::move(sources), released});
            }
        };
        for (const auto handle : allowed) { append({handle}); }
        if (shortage.host_bytes) {
            for (std::size_t block = 0; block < blocks.size(); ++block) {
                std::vector<Handle> sources;
                for (std::uint32_t i = 0; i < contents.size(); ++i) {
                    if (references(contents[i], block)) { sources.push_back({i}); }
                }
                append(std::move(sources));
            }
        }
        return result;
    }

    [[nodiscard]] bool prefix(Handle earlier, Handle later) const {
        const auto& a = contents.at(earlier.index).tokens;
        const auto& b = contents.at(later.index).tokens;
        return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
    }

    [[nodiscard]] std::uint64_t checkpoint_recovery_loss(std::span<const Handle> removed,
                                                         std::span<const Handle> surviving) const {
        ++recovery_loss_calls;
        recovery_loss_survivors += surviving.size();
        std::vector<Handle> deepest;
        for (const auto handle : removed) {
            const auto deeper = std::any_of(removed.begin(), removed.end(), [&](auto other) {
                return other != handle && prefix(handle, other) &&
                       (contents.at(handle.index).tokens.size() <
                            contents.at(other.index).tokens.size() ||
                        other.index < handle.index);
            });
            if (!deeper) { deepest.push_back(handle); }
        }
        std::uint64_t loss = 0;
        for (const auto end : deepest) {
            std::size_t line_loss = 0;
            for (const auto handle : removed) {
                if (!prefix(handle, end)) { continue; }
                std::size_t fallback = 0;
                for (const auto kept : surviving) {
                    if (std::find(removed.begin(), removed.end(), kept) == removed.end() &&
                        prefix(kept, handle)) {
                        fallback = std::max(fallback, contents.at(kept.index).tokens.size());
                    }
                }
                line_loss = std::max(line_loss, contents.at(handle.index).tokens.size() - fallback);
            }
            loss += line_loss;
        }
        return loss;
    }

    // The production table (recovery_loss.h) over this fixture's prefixes. The memo-equivalence
    // tests compare its answers with checkpoint_recovery_loss above, an independent reference.
    [[nodiscard]] std::function<std::uint64_t(std::span<const Handle>, std::span<const Handle>)>
    prepare_checkpoint_recovery_loss(std::span<const Handle> retained) const {
        ++recovery_loss_tables;
        recovery_loss_survivors += retained.size();
        const auto valid    = [this](Handle handle) { return valid_checkpoint(handle); };
        const auto frontier = [this](Handle handle) {
            return contents.at(handle.index).tokens.size();
        };
        const auto prefix = [this](Handle a, Handle b) { return this->prefix(a, b); };
        auto table =
            ninfer::runtime::prepare_recovery_loss_table(retained, valid, frontier, prefix);
        return [this, table = std::move(table)](std::span<const Handle> removed,
                                                std::span<const Handle> excluded) {
            ++recovery_loss_queries;
            return table(removed, excluded);
        };
    }

    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(Handle retained, const Base& base,
                                                             std::uint32_t target) const {
        ++recovery_frontier_calls;
        const auto& tokens = contents.at(retained.index).tokens;
        return tokens.size() <= target && base.prefix_shortlist_key(tokens.size()) == tokens
                   ? static_cast<std::uint32_t>(tokens.size())
                   : 0;
    }

    bool start_demote(const Demotion& plan) {
        if ((combined_demotion_blocked && plan.main_parts.size() > 1) ||
            std::any_of(plan.sources.begin(), plan.sources.end(),
                        [&](auto handle) { return contents.at(handle.index).demotion_blocked; })) {
            return false;
        }
        const bool image = image_bytes && plan.released.state_slots && plan.host_bytes;
        if (plan.host_bytes > host_placeable() || (image && !free_image_runs())) {
            ++placement_failures;
            return false;
        }
        if (!plan.main_parts.empty()) {
            for (const auto& [handle, pages] : plan.main_parts) {
                auto& content    = contents.at(handle.index);
                const auto bytes = *content.demotion_bytes * pages;
                if (bytes) { content.host_blocks.push_back(host_block(bytes)); }
                content.main_pages -= pages;
                demoted.push_back(handle);
            }
        } else {
            auto& content = contents.at(plan.handle.index);
            if (plan.host_bytes) {
                content.host_blocks.push_back(host_block(plan.host_bytes, false, image));
            }
            if (image) { ++placed_images; }
            if (plan.released.state_slots) { content.device_state = false; }
            demoted.push_back(plan.handle);
        }
        demotion_submissions.push_back(plan.sources);
        return true;
    }
};

struct Model {
    using Program          = ::Program;
    using RequestBasePlan  = Base;
    using CheckpointHandle = Handle;
    using SourceCandidate  = Source;
    using CacheSessionKey  = std::uint64_t;
    // plan_releases below keeps a group only when all its sources are allowed and not excluded,
    // and reads a Host shortage only as "Host", as the qwen3_5 Program does.
    static constexpr bool kReleasePlansFilterByExclusion = true;
};

struct Fixture {
    using Cache = ninfer::runtime::ResourceManager<Model>;
    using Token = Cache::OwnerToken;
    Program program;
    Cache cache;
    std::uint64_t next_order = 0;

    explicit Fixture(std::size_t capacity, std::uint64_t token_ns = 1)
        : program{.host_capacity = capacity},
          cache(true,
                {.prefill = {.token_ns_q32 = token_ns * ninfer::runtime::kContextCostQ32One}}) {}

    Cache::SourceChoice source(const Base& base, std::optional<Handle> desired,
                               std::optional<Token> resume = {}) {
        auto choices     = cache.candidates(program, base, UINT32_MAX, resume);
        const auto found = std::find_if(choices.begin(), choices.end(), [&](const auto& choice) {
            return choice.source.checkpoint == desired;
        });
        require(found != choices.end(), "requested fixture source is not a legal candidate");
        return *found;
    }

    Token begin(const Base& base, std::optional<Handle> desired = {},
                std::span<const Handle> carried = {}, std::optional<Token> resume = {}) {
        return cache.adopt(program, source(base, desired, resume), base, ++next_order, carried);
    }

    Token publish(Handle handle, std::optional<std::uint64_t> session = {}) {
        const Base base{.tokens = program.contents[handle.index].tokens,
                        .advice = {.session_key = session}};
        const auto token = begin(base);
        cache.publish(program, token, handle);
        cache.finish(program, token, base, next_order);
        return token;
    }

    void use_shared(Handle handle) {
        const Base base{.tokens = program.contents[handle.index].tokens};
        const auto token = begin(base, handle);
        cache.abandon(program, token);
    }
};

void test_cold_writeback_protects_reused_history() {
    Fixture f(64);
    const auto cold     = f.program.add({1}, {f.program.host_block(16)});
    const auto hot      = f.program.add({2}, {f.program.host_block(32)});
    const auto incoming = f.program.add({3, 4, 5});
    f.publish(cold);
    f.publish(hot);
    f.publish(incoming);
    f.use_shared(hot);
    require(!f.cache.host_victims(f.program, 48, incoming),
            "ordinary writeback sacrificed reused history");
    const auto victims = f.cache.host_victims(f.program, 32, incoming);
    require(victims && *victims == std::vector<Handle>{cold},
            "ordinary writeback failed to use permitted cold history");
}

void test_host_preflight_counts_aliases_and_has_no_partial_deletion() {
    Fixture f(64);
    const auto block = f.program.host_block(48);
    (void)f.program.host_block(16, true);
    const auto first    = f.program.add({1}, {block});
    const auto second   = f.program.add({2}, {block});
    const auto incoming = f.program.add({3, 4, 5});
    f.publish(first);
    f.publish(second);
    f.publish(incoming);
    require(!f.cache.host_victims(f.program, 48, incoming, {}, {&second, 1}),
            "Host preflight ignored a surviving alias");
    require(f.program.released.empty(), "failed preflight deleted history");
    const auto victims = f.cache.host_victims(f.program, 48, incoming);
    require(victims && *victims == std::vector<Handle>({first, second}),
            "Host preflight failed to count the last shared reference");
    require(f.cache.erase(f.program, first) && f.program.physical_usage().occupied.host_bytes == 64,
            "first alias release fabricated free physical bytes");
    require(f.cache.erase(f.program, second) &&
                f.program.physical_usage().occupied.host_bytes == 16,
            "last alias did not release its physical bytes");
}

void test_candidates_keep_all_frontiers_and_independent_contents() {
    Fixture f(64);
    const auto shallow    = f.program.add({1, 2});
    const auto middle     = f.program.add({1, 2, 3, 4}, {f.program.host_block(16)});
    const auto deep       = f.program.add({1, 2, 3, 4, 5, 6});
    const auto recomputed = f.program.add({1, 2, 3, 4, 5, 6});
    f.publish(shallow);
    f.publish(middle);
    f.publish(deep);
    f.publish(recomputed);
    const Base base{.tokens = {1, 2, 3, 4, 5, 6, 7}};
    const auto all = f.cache.candidates(f.program, base);
    require(all.size() == 5 && all[0].source.checkpoint == deep &&
                all[1].source.checkpoint == recomputed && all[2].source.checkpoint == middle &&
                all[3].source.checkpoint == shallow && !all[4].source.checkpoint,
            "source selection discarded a shallower tier peer or independent state");
    const auto bounded = f.cache.candidates(f.program, base, 3);
    require(bounded.size() == 2 && bounded[0].source.checkpoint == shallow,
            "maximum recovery frontier discarded a valid shallower point");
    require(f.cache.erase(f.program, deep), "fixture could not retire one same-key source");
    const auto surviving = f.cache.candidates(f.program, base);
    require(surviving.front().source.checkpoint == recomputed,
            "removing one same-key checkpoint erased its surviving index peer");
}

void test_private_continuation_advances_with_adoption_heat() {
    Fixture f(128);
    (void)f.program.host_block(96, true);
    const auto old       = f.program.add({1, 2}, {f.program.host_block(16)}, Role::Continuation);
    const auto old_owner = f.publish(old);
    const auto entrant   = f.program.add({9});
    f.publish(entrant);
    const Base next{.tokens = {1, 2, 3}};
    auto choice = f.source(next, old);
    require(choice.take_over && choice.owner == old_owner && choice.source.consume_source,
            "anonymous private continuation cannot transfer its writer");
    require(f.program.release_checkpoint(old), "fixture consume failed");
    const auto owner = f.cache.adopt(f.program, choice, next, 20, {}, {&old, 1});
    require(owner == old_owner && f.cache.retention(owner).reused,
            "consumed handle retirement lost the adopted continuation relationship");
    const auto advanced =
        f.program.add({1, 2, 3, 4}, {f.program.host_block(16)}, Role::Continuation);
    f.cache.publish(f.program, owner, advanced);
    f.cache.finish(f.program, owner, next, 20);
    require(!f.cache.host_victims(f.program, 32, entrant),
            "new endpoint lost actual private continuation reuse protection");
    const auto replay = f.program.add({1, 2, 3}, {f.program.host_block(16)}, Role::InputReplay);
    f.cache.publish(f.program, owner, replay);
    require(f.cache.retention(owner).reused && !f.cache.host_victims(f.program, 32, entrant),
            "input replay and endpoint did not share their owner's retention priority");
}

void test_branch_adoption_time_is_independent_of_finish_order() {
    Fixture f(256);
    const auto parent   = f.program.add({1, 2}, {f.program.host_block(16)}, Role::Continuation);
    const auto original = f.publish(parent, 42);
    const Base branch{.tokens = {1, 2, 3},
                      .advice = {.update_session_index = false, .session_key = 42}};
    const auto first_choice = f.source(branch, parent);
    require(!first_choice.take_over && !first_choice.source.consume_source,
            "branch disabling session publication consumed its named predecessor");
    const auto first       = f.cache.adopt(f.program, first_choice, branch, 10);
    const auto first_used  = f.cache.retention(first).last_demand;
    const auto second      = f.cache.adopt(f.program, f.source(branch, parent), branch, 11);
    const auto second_used = f.cache.retention(second).last_demand;
    require(first != original && second != original && first != second && first_used < second_used,
            "independent branches did not acquire distinct real adoption times");
    const auto a = f.program.add({1, 2, 3}, {f.program.host_block(16)}, Role::Continuation);
    const auto b = f.program.add({1, 2, 4}, {f.program.host_block(16)}, Role::Continuation);
    f.cache.publish(f.program, second, b);
    f.cache.finish(f.program, second, branch, 11);
    f.cache.publish(f.program, first, a);
    f.cache.finish(f.program, first, branch, 10);
    require(f.cache.retention(first).last_demand == first_used &&
                f.cache.retention(second).last_demand == second_used &&
                f.program.valid_checkpoint(parent),
            "late completion fabricated recency or destroyed the independent parent");
    const auto victims = f.cache.host_victims(f.program, 224, std::nullopt);
    require(victims && std::find(victims->begin(), victims->end(), a) != victims->end() &&
                std::find(victims->begin(), victims->end(), parent) == victims->end(),
            "writeback protection used completion order rather than actual adoption order");
}

void test_shared_source_does_not_inherit_private_heat() {
    Fixture f(128);
    (void)f.program.host_block(64, true);
    const auto shared = f.program.add({1, 2}, {f.program.host_block(16)});
    f.publish(shared);
    const Base base{.tokens = {1, 2, 3}, .advice = {.session_key = 42}};
    const auto owner = f.begin(base, shared);
    require(!f.cache.retention(owner).reused, "shared-prefix adoption heated a new private suffix");
    const auto endpoint = f.program.add({1, 2, 3}, {f.program.host_block(16)}, Role::Continuation);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, base, 20);
    const auto incoming = f.program.add({9, 8});
    f.publish(incoming);
    const auto victims = f.cache.host_victims(f.program, 48, incoming);
    require(victims && *victims == std::vector<Handle>{endpoint},
            "shared adoption failed to protect the shared point independently of its cold child");
}

void test_private_role_wins_same_position_without_erasing_shared() {
    Fixture f(64);
    const auto shared = f.program.add({1, 2});
    const auto replay = f.program.add({1, 2}, {}, Role::InputReplay);
    f.publish(shared);
    const auto owner = f.publish(replay);
    const Base base{.tokens = {1, 2, 3}};
    const auto choices = f.cache.candidates(f.program, base);
    require(choices.front().owner == owner && choices.front().source.checkpoint == replay,
            "physical position matching selected a public role before a valid private source");
    require(f.cache.recycle_input(f.program, owner) && f.program.valid_checkpoint(shared),
            "private input replacement removed its independent shared alias");
    require(f.cache.candidates(f.program, base).front().source.checkpoint == shared,
            "private retirement lost the remaining shared index entry");
}

void test_resume_preserves_owner_and_does_not_create_a_hit() {
    Fixture f(64);
    const Base base{.tokens = {1, 2, 3}};
    const auto owner  = f.begin(base);
    const auto replay = f.program.add({1, 2}, {f.program.host_block(16)}, Role::InputReplay);
    f.cache.publish(f.program, owner, replay);
    const auto choice  = f.source(base, replay, owner);
    const auto resumed = f.cache.adopt(f.program, choice, base, 1, {&replay, 1});
    require(resumed == owner && !f.cache.retention(owner).reused &&
                f.cache.points(owner) == std::vector<Handle>{replay},
            "own pause/replay changed continuation identity or counted as cross-request reuse");
    require(f.cache.erase(f.program, replay), "active relation pinned all optional input history");
    const auto root = f.source(base, {}, owner);
    require(f.cache.adopt(f.program, root, base, 1) == owner,
            "evicting all optional checkpoints destroyed an active continuation token");
    const auto shared = f.program.add({8});
    f.cache.publish(f.program, owner, shared);
    f.cache.abandon(f.program, owner);
    require(f.program.valid_checkpoint(shared), "cancellation removed an independent public entry");
}

void test_rewind_evaluation_preserves_sources_until_binding() {
    Fixture f(64);
    const Base base{.tokens = {1, 2, 3, 4, 5, 6}};
    const auto owner    = f.begin(base);
    const auto replay   = f.program.add({1, 2}, {}, Role::InputReplay);
    const auto endpoint = f.program.add({1, 2, 3, 4, 5, 6}, {}, Role::Continuation);
    const auto anchor   = f.program.add({1}, {}, Role::LongAnchor);
    const auto deeper   = f.program.add({1, 2, 3, 4}, {}, Role::LongAnchor);
    const auto leased   = f.program.add({1, 2, 3, 4, 5}, {}, Role::LongAnchor);
    const auto shared   = f.program.add({1, 2, 3});
    f.cache.publish(f.program, owner, replay);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.publish(f.program, owner, anchor);
    f.cache.publish(f.program, owner, deeper);
    f.cache.publish(f.program, owner, leased);
    f.cache.publish(f.program, owner, shared);
    f.cache.finish(f.program, owner, base, 1);
    f.program.contents[leased.index].leased = true;
    const Base rewritten{.tokens = {1, 2, 5}};
    auto choice = f.source(rewritten, replay);
    require(f.cache.prepare_source(f.program, rewritten, choice), "rewind source became invalid");
    require(f.program.valid_checkpoint(endpoint) && f.program.valid_checkpoint(deeper) &&
                choice.source.retired_points == std::vector<Handle>({endpoint, deeper}) &&
                f.program.valid_checkpoint(replay) && f.program.valid_checkpoint(anchor) &&
                f.program.valid_checkpoint(leased) && f.program.valid_checkpoint(shared) &&
                !f.cache.retention(owner).reused,
            "read-only rewind evaluation retired history or granted retirement of a reader");
    require(choice.source.private_points == std::vector<Handle>({replay, anchor}),
            "rewind preparation bypassed Native inspection of the remaining compatible points");

    auto early = f.source(rewritten, anchor);
    require(f.cache.prepare_source(f.program, rewritten, early),
            "anchor rewind source became invalid");
    require(f.program.valid_checkpoint(replay) && f.program.valid_checkpoint(anchor) &&
                early.source.retired_points == std::vector<Handle>({replay, endpoint, deeper}) &&
                f.program.valid_checkpoint(leased) && f.program.valid_checkpoint(shared) &&
                early.source.private_points == std::vector<Handle>{anchor},
            "anchor rewind retained a deeper input replay or released its leased history");
}

// A dialogue's first turn, as the OpenAI default policy publishes it (#769): its input point and
// the implicit public entry at the end of its prompt (one shared state), and its endpoint. The
// next turn's client renders the reply to different tokens, so it resumes from the public entry,
// as a new owner, and publishes its own input point and endpoint.
struct SecondTurn {
    Fixture f;
    Handle system, input, shared, endpoint, next_input, next_endpoint;
    Fixture::Token first = 0, second = 0;

    explicit SecondTurn(std::optional<std::uint64_t> first_session  = {},
                        std::optional<std::uint64_t> second_session = {},
                        std::size_t capacity                        = 80,
                        bool publisher_gone                         = false,
                        std::optional<std::uint64_t> first_user     = {})
        : f(capacity) {
        system = f.program.add({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {f.program.host_block(16)});
        f.publish(system);
        Key turn(25);
        std::iota(turn.begin(), turn.end(), 1);
        const Base one{.tokens = turn, .advice = {.session_key = first_session}};
        first = f.begin(one, system);
        const Key prompt(turn.begin(), turn.begin() + 20);
        const auto prompt_state = f.program.host_block(16);
        input                   = f.program.add(prompt, {prompt_state}, Role::InputReplay);
        shared                  = f.program.add(prompt, {prompt_state});
        f.cache.publish(f.program, first, input);
        f.cache.publish(f.program, first, shared);
        endpoint = f.program.add(turn, {f.program.host_block(16)}, Role::Continuation);
        f.cache.publish(f.program, first, endpoint);
        if (publisher_gone) {
            f.cache.abandon(f.program, first); // as if pruned before anyone used the entry
        } else {
            f.cache.finish(f.program, first, one, f.next_order);
        }

        if (first_user) {
            // Another request uses the entry before the publishing dialogue's next turn.
            const Base other{.tokens = prompt, .advice = {.session_key = first_user}};
            f.cache.abandon(f.program, f.begin(other, shared));
        }
        Key follow = prompt;
        for (std::uint32_t token = 100; token < 111; ++token) { follow.push_back(token); }
        const Base two{.tokens = follow, .advice = {.session_key = second_session}};
        second     = f.begin(two, shared);
        next_input = f.program.add(follow, {f.program.host_block(16)}, Role::InputReplay);
        f.cache.publish(f.program, second, next_input);
        Key reply = follow;
        reply.insert(reply.end(), {111, 112, 113});
        next_endpoint = f.program.add(reply, {f.program.host_block(16)}, Role::Continuation);
        f.cache.publish(f.program, second, next_endpoint);
        f.cache.finish(f.program, second, two, f.next_order);
    }

    // Frees Host one more block at a time until `handle` goes; whether `kept` survived it.
    bool releases_before(Handle handle, Handle kept) {
        for (std::size_t step = 1; step < 8 && f.program.valid_checkpoint(handle); ++step) {
            const auto victims = f.cache.host_victims(f.program, 16 * step, std::nullopt);
            if (!victims) { return false; }
            auto cursor = f.cache.begin_reclaim(f.program);
            f.cache.commit_host_victims(f.program, *victims, cursor);
        }
        return !f.program.valid_checkpoint(handle) && f.program.valid_checkpoint(kept);
    }
};

void test_dialogue_resumed_from_its_own_prompt_entry_keeps_its_new_prompt() {
    SecondTurn turn;
    require(turn.f.cache.retention(turn.second).reused,
            "resuming from the end of the dialogue's own prompt was not a resume of the dialogue");
    // The old prompt's entry only serves an edit of turn two; the new input point serves the next
    // turn. Ranking that entry as a shared prefix kept it, and every later turn recomputed all
    // the turns after it.
    require(turn.releases_before(turn.shared, turn.next_input),
            "a dialogue's own prompt entry outranked its next turn's input point");
}

void test_a_passed_prompt_entry_goes_before_the_turn_above_it() {
    SecondTurn turn;
    // As Native leaves it: the first turn's own points are gone, its prompt entry is not.
    require(turn.f.cache.erase(turn.f.program, turn.input) &&
                turn.f.cache.erase(turn.f.program, turn.endpoint),
            "fixture could not drop the first turn's own points");
    // The second turn's input point passed the old entry, which now only serves an edit of turn
    // two: it costs less than even the latest reply.
    const auto victims = turn.f.cache.host_victims(turn.f.program, 32, std::nullopt);
    require(victims && *victims == std::vector<Handle>{turn.shared},
            "a passed prompt entry was priced as the next turn's fallback");
}

void test_another_dialogue_using_a_prompt_entry_is_not_its_continuation() {
    // The same session continues; an unrelated session's first use is shared use, and does not
    // take the publishing dialogue's continuation retention.
    SecondTurn same(7, 7);
    require(same.f.cache.retention(same.second).reused,
            "the publishing session's next turn was not a resume of the dialogue");
    SecondTurn other(7, 8);
    require(!other.f.cache.retention(other.second).reused,
            "another session's first use of a prompt entry took the dialogue's retention");
    require(other.releases_before(other.next_input, other.shared),
            "a prompt entry another session used lost its shared-prefix retention");
    // The publishing owner is gone (or never finished) when the entry is first used: the entry
    // still remembers whose it is.
    SecondTurn pruned(7, 8, 80, true);
    require(!pruned.f.cache.retention(pruned.second).reused,
            "a pruned publisher's session was forgotten with its owner");
}

// The first-use state machine of a published prompt entry, one row per transition (#769):
// who uses it first decides whether that use resumes the dialogue or is sharing.
void test_prompt_entry_first_use_transitions() {
    struct Row {
        const char* what;
        std::optional<std::uint64_t> publisher, first_user, user;
        bool publisher_gone;
        bool continuation;
    };
    const Row rows[] = {
        {"same dialogue first", 7, {}, 7, false, true},
        {"no sessions at all", {}, {}, {}, false, true},
        {"other session first", 7, {}, 8, false, false},
        {"other session first, publisher pruned", 7, {}, 8, true, false},
        {"other session used it, then the publisher", 7, 8, 7, false, false},
        {"a third session used it, then the publisher", 7, 99, 7, false, false},
    };
    for (const auto& row : rows) {
        SecondTurn turn(row.publisher, row.user, 80, row.publisher_gone, row.first_user);
        require(turn.f.cache.retention(turn.second).reused == row.continuation, row.what);
    }
}

void test_a_second_use_of_a_prompt_entry_shares_it() {
    SecondTurn turn;
    // Another request with the same prompt: now the entry is genuinely shared.
    turn.f.use_shared(turn.shared);
    require(turn.releases_before(turn.next_input, turn.shared),
            "a prompt entry two requests used lost its shared-prefix retention");
}

void test_waiting_source_survives_catalog_replacement_and_transfers_ownership() {
    Fixture f(128);
    const Base base{.tokens = {1, 2, 3}};
    const auto point = f.program.add(base.tokens, {}, Role::Continuation);
    const auto owner = f.publish(point);
    auto choice      = f.source(base, point);
    f.cache.retain_source(f.program, 10, choice);
    f.cache.abandon(f.program, owner);
    require(f.program.valid_checkpoint(point), "catalog removal destroyed a waiting source");
    require(f.cache.candidates(f.program, base).size() == 1,
            "a waiting-only source became an advertised cache entry");
    auto retained = f.cache.retained_source(10);
    require(retained && f.cache.prepare_source(f.program, base, *retained, 10) &&
                !retained->take_over && retained->source.consume_source,
            "sole waiting owner could not consume its point independently of the old session");
    f.cache.release_source(f.program, 10);
    require(!f.program.valid_checkpoint(point), "last waiting reference leaked its checkpoint");
}

void test_waiting_sources_preserve_other_readers_and_obey_revocation_order() {
    using ninfer::runtime::ReclaimPurpose;
    Fixture f(128);
    const Base base{.tokens = {1, 2, 3}};
    const auto point = f.program.add(base.tokens, {}, Role::Continuation);
    f.publish(point);
    auto choice = f.source(base, point);
    f.cache.retain_source(f.program, 10, choice);
    f.cache.retain_source(f.program, 20, choice);
    require(f.cache.prepare_source(f.program, base, choice, 10) && !choice.source.consume_source,
            "a binder consumed another waiting request's immutable source");
    require(!f.cache.erase(f.program, point, {ReclaimPurpose::OptionalWrite}) &&
                !f.cache.erase(f.program, point, {ReclaimPurpose::FreshAdmission, 20}),
            "optional write or younger admission revoked older waiting ownership");
    require(f.cache.prepare_source(
                f.program, base, choice, 10,
                ninfer::runtime::ReclaimRights{ReclaimPurpose::FreshAdmission, 10}) &&
                choice.source.consume_source && f.cache.source_revocations(20) == 0,
            "read-only consumption grant either failed or revoked before acceptance");
    f.cache.binding_started(10, {}, point);
    require(!f.cache.retained_source(20) && f.cache.source_revocations(20) == 1 &&
                f.cache.source_revocations(10) == 0,
            "binding did not distinguish handed-off ownership from a revoked waiter");
    f.cache.release_source(f.program, 10);
    f.cache.release_source(f.program, 20);
    require(f.program.valid_checkpoint(point), "releasing waiters destroyed the catalog owner");
}

void test_waiting_retention_allows_demotion_but_not_optional_deletion() {
    using ninfer::runtime::ReclaimPurpose;
    Fixture f(128);
    const Base base{.tokens = {1, 2, 3}};
    const auto point = f.program.add(base.tokens, {}, Role::Continuation);
    f.program.contents[point.index].demotion_bytes = 16;
    f.publish(point);
    f.cache.retain_source(f.program, 10, f.source(base, point));
    auto cursor =
        f.cache.begin_reclaim(f.program, std::nullopt, {ReclaimPurpose::FreshAdmission, 20});
    const auto progress = f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor);
    require(progress != ninfer::runtime::ReclaimProgress::Blocked &&
                f.program.valid_checkpoint(point) && !f.program.demoted.empty() &&
                f.cache.source_revocations(10) == 0,
            "waiting ownership pinned a Device replica or vanished during demotion");
    f.program.transfer_in_progress = false;
    require(!f.cache.erase(f.program, point, {ReclaimPurpose::OptionalWrite}),
            "optional replacement erased a retained Host source");
    require(f.cache.erase(f.program, point, {ReclaimPurpose::Execution, 20}) &&
                f.cache.source_revocations(10) == 1 && !f.cache.retained_source(10),
            "necessary progress could not revoke a waiting source");
    f.cache.release_source(f.program, 10);
}

void test_shared_host_release_checks_every_waiting_owner() {
    using ninfer::runtime::ReclaimPurpose;
    Fixture f(64);
    const auto block = f.program.host_block(64);
    const auto a     = f.program.add({1}, {block});
    const auto b     = f.program.add({2}, {block});
    f.publish(a);
    f.publish(b);
    f.cache.retain_source(f.program, 10, f.source(Base{.tokens = {1}}, a));
    f.cache.retain_source(f.program, 20, f.source(Base{.tokens = {2}}, b));
    auto fresh =
        f.cache.begin_reclaim(f.program, std::nullopt, {ReclaimPurpose::FreshAdmission, 15});
    require(f.cache.reclaim(f.program, {.host_bytes = 64}, {}, fresh) ==
                    ninfer::runtime::ReclaimProgress::Blocked &&
                f.program.released.empty() && f.cache.source_revocations(10) == 0 &&
                f.cache.source_revocations(20) == 0,
            "partial revocation fabricated Host capacity still owned by an older waiter");
    auto required = f.cache.begin_reclaim(f.program);
    require(f.cache.reclaim(f.program, {.host_bytes = 64}, {}, required) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.physical_usage().occupied.host_bytes == 0 &&
                f.cache.source_revocations(10) == 1 && f.cache.source_revocations(20) == 1,
            "required Host release did not revoke its complete physical holder union");
    f.cache.release_source(f.program, 10);
    f.cache.release_source(f.program, 20);
}

void test_waiting_only_source_is_not_a_public_capture_fallback() {
    Fixture f(128);
    const Base base{.tokens = {1, 2, 3}};
    const auto hidden = f.program.add(base.tokens, {}, Role::Continuation);
    const auto owner  = f.publish(hidden);
    f.cache.retain_source(f.program, 10, f.source(base, hidden));
    f.cache.abandon(f.program, owner);
    const auto cold = f.program.add({9});
    f.publish(cold);
    const auto admission = f.cache.capture_admission(f.program, 0, base, 3);
    auto cursor          = f.cache.begin_reclaim(f.program, admission);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(cold) && f.program.valid_checkpoint(hidden),
            "an undiscoverable waiting point suppressed a useful public capture");
    f.cache.release_source(f.program, 10);
}

void test_waiting_owner_cannot_take_over_an_advanced_session() {
    Fixture f(128);
    const Base base{.tokens = {1, 2, 3}, .advice = {.session_key = 42}};
    const auto point = f.program.add(base.tokens, {}, Role::Continuation);
    const auto owner = f.publish(point, 42);
    auto choice      = f.source(base, point);
    f.cache.retain_source(f.program, 10, choice);
    const auto child = f.cache.adopt(f.program, choice, base, 20);
    const auto next  = f.program.add({1, 2, 3, 4}, {}, Role::Continuation);
    f.cache.publish(f.program, child, next);
    f.cache.finish(f.program, child, base, 20);
    require(f.cache.prepare_source(f.program, base, choice, 10) && !choice.take_over &&
                choice.source.consume_source && f.program.valid_checkpoint(point),
            "waiting source overwrote the newer session or lost its own independent contents");
    const auto branch = f.cache.adopt(f.program, choice, base, 10);
    require(branch != owner && f.program.valid_checkpoint(next),
            "a stale continuation alias replaced the advanced owner's recovery points");
    f.cache.release_source(f.program, 10);
}

void test_older_waiter_does_not_take_over_a_newer_catalog_version() {
    Fixture f(128);
    const Base base{.tokens = {1, 2, 3}, .advice = {.session_key = 42}};
    const auto input = f.program.add(base.tokens, {}, Role::InputReplay);
    const auto owner = f.publish(input, 42);
    auto old         = f.source(base, input);
    f.cache.retain_source(f.program, 10, old);
    const std::array carried{input};
    require(f.cache.adopt(f.program, old, base, 20, carried) == owner,
            "newer session could not preserve its existing input point");
    const auto endpoint = f.program.add({1, 2, 3, 4}, {}, Role::Continuation);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, base, 20);
    const auto choices = f.cache.candidates(f.program, base, UINT32_MAX, std::nullopt, 10, 10);
    const auto found   = std::find_if(choices.begin(), choices.end(),
                                      [&](const auto& c) { return c.source.checkpoint == input; });
    require(found != choices.end() && !found->take_over && !found->source.consume_source &&
                found->source.retired_points.empty(),
            "re-querying a newer catalog bypassed the waiting request's publication order");
    const auto branch = f.cache.adopt(f.program, *found, base, 10);
    f.cache.finish(f.program, branch, base, 10);
    require(branch != owner && f.program.valid_checkpoint(endpoint),
            "older completion overwrote a newer session's recovery point");
    f.cache.release_source(f.program, 10);
}

void test_session_submission_order_controls_only_the_named_hint() {
    Fixture f(128);
    const Base base{.tokens = {1, 2}, .advice = {.session_key = 42}};
    const auto old_owner = f.begin(base);
    const auto new_owner = f.begin(base);
    const auto old       = f.program.add({1, 2}, {}, Role::Continuation);
    const auto newer     = f.program.add({1, 2}, {}, Role::Continuation);
    f.cache.publish(f.program, new_owner, newer);
    f.cache.finish(f.program, new_owner, base, 20);
    f.cache.publish(f.program, old_owner, old);
    f.cache.finish(f.program, old_owner, base, 10);
    const auto candidates = f.cache.candidates(f.program, base);
    require(candidates.front().source.checkpoint == newer && candidates.front().session_hint &&
                f.program.valid_checkpoint(old),
            "an older late finish replaced the named hint or deleted anonymous history");
    require(!f.cache.retention(old_owner).reused && !f.cache.retention(new_owner).reused,
            "session publication manufactured a cache hit");
}

void test_reclaim_respects_native_lease_and_stops_host_eviction_at_capacity() {
    Fixture f(64);
    (void)f.program.host_block(32, true);
    const auto source                               = f.program.add({1, 9});
    f.program.contents[source.index].demotion_bytes = 16;
    const auto first                              = f.program.add({2}, {f.program.host_block(16)});
    const auto second                             = f.program.add({3}, {f.program.host_block(16)});
    f.program.contents[first.index].device_state  = false;
    f.program.contents[second.index].device_state = false;
    f.publish(source);
    f.publish(first);
    f.publish(second);
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.released == std::vector<Handle>{first} &&
                f.program.demoted == std::vector<Handle>{source} &&
                f.program.valid_checkpoint(second),
            "demotion preflight deleted more Host history than its fixed transfer required");

    Fixture pinned(0);
    const auto leased    = pinned.program.add({1});
    const auto available = pinned.program.add({2});
    pinned.publish(leased);
    pinned.publish(available);
    pinned.program.contents[leased.index].evictable = false;
    require(pinned.cache.reclaim(pinned.program, {.state_slots = 1}, {&available, 1}) ==
                ninfer::runtime::ReclaimProgress::Blocked,
            "reclaim removed an excluded or pinned Native checkpoint");
    require(pinned.cache.reclaim(pinned.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                pinned.program.released == std::vector<Handle>{available},
            "reclaim failed to release the available unpinned history");
}

// Installed external context (a direct prompt graft) is a pinned shared prefix: matchable by every
// request that carries its identity, never a reclaim or Host victim, never erased, and kept when the
// cache is cleared. The fake Native here would release it on request, so only the catalog protects it.
void test_progress_anchor_retirement_keeps_whatever_was_used() {
    Fixture f(64);
    const auto cold   = f.program.add({1, 2}, {f.program.host_block(8)});
    const auto used   = f.program.add({3, 4}, {f.program.host_block(8)});
    const auto held   = f.program.add({5, 6}, {f.program.host_block(8)});
    const auto pinned = f.program.add({7, 8}, {f.program.host_block(8)});
    const auto input  = f.program.add({9, 9}, {}, Role::InputReplay);
    const auto watched = f.program.add({10, 11}, {f.program.host_block(8)});
    f.publish(cold);
    f.publish(used);
    f.publish(held);
    f.publish(watched);
    f.publish(pinned);
    f.publish(input);
    f.cache.pin_shared(f.program, pinned);
    f.use_shared(used);
    const Base waiting{.tokens = {5, 6, 7}};
    f.cache.retain_source(f.program, 10, f.source(waiting, held));

    // Two requests crossing the same frontier is demand for it even if neither adopted the anchor.
    const Base probe{.tokens = {10, 11, 12}, .captures = {2}};
    f.cache.observe_committed(probe, 1, 0, 3);
    f.cache.observe_committed(probe, 2, 0, 3);

    require(!f.cache.retire_unreused_shared(f.program, watched) &&
                f.program.valid_checkpoint(watched),
            "an anchor with recorded demand was retired");
    require(!f.cache.retire_unreused_shared(f.program, used) && f.program.valid_checkpoint(used),
            "an anchor that a later request reused was retired");
    require(!f.cache.retire_unreused_shared(f.program, held) && f.program.valid_checkpoint(held),
            "an anchor a waiting request holds was retired");
    require(!f.cache.retire_unreused_shared(f.program, pinned) && f.program.valid_checkpoint(pinned),
            "a pinned prefix was retired");
    require(!f.cache.retire_unreused_shared(f.program, input) && f.program.valid_checkpoint(input),
            "a private point was retired through the shared path");

    require(f.cache.retire_unreused_shared(f.program, cold) && !f.program.valid_checkpoint(cold),
            "an unreused anchor was kept");
    require(f.program.released == std::vector<Handle>{cold},
            "retiring one anchor released something else");
    require(!f.cache.retire_unreused_shared(f.program, cold),
            "retiring an anchor twice reported a second release");
    const Base again{.tokens = {1, 2, 3}};
    require(!f.cache.candidates(f.program, again).front().source.checkpoint,
            "a retired anchor is still offered as a source");
}

// A hold that refused a retirement must not turn it into a permanent keep: the anchor goes when the
// holder is cancelled (release_source) or moves to another source (retain_source).
void test_held_progress_anchor_is_retired_when_the_hold_ends() {
    Fixture f(64);
    const auto held_a = f.program.add({1, 2}, {f.program.host_block(8)});
    const auto held_b = f.program.add({3, 4}, {f.program.host_block(8)});
    const auto other  = f.program.add({5, 6}, {f.program.host_block(8)});
    f.publish(held_a);
    f.publish(held_b);
    f.publish(other);
    const Base waiting_a{.tokens = {1, 2, 3}};
    const Base waiting_b{.tokens = {3, 4, 5}};
    f.cache.retain_source(f.program, 10, f.source(waiting_a, held_a));
    f.cache.retain_source(f.program, 11, f.source(waiting_b, held_b));
    require(!f.cache.retire_unreused_shared(f.program, held_a) && f.program.valid_checkpoint(held_a) &&
                !f.cache.retire_unreused_shared(f.program, held_b) && f.program.valid_checkpoint(held_b),
            "a held anchor was retired while its waiter held it");

    f.cache.release_source(f.program, 10); // the waiter is cancelled
    require(!f.program.valid_checkpoint(held_a),
            "an anchor stayed after the waiter that held it was cancelled");
    require(f.program.valid_checkpoint(held_b), "an anchor was retired while still held");

    f.cache.retain_source(f.program, 11, f.source(Base{.tokens = {5, 6, 7}}, other)); // source replaced
    require(!f.program.valid_checkpoint(held_b),
            "an anchor stayed after its waiter moved to another source");
    require(f.program.valid_checkpoint(other), "the waiter's new source was retired");
}

void test_pinned_shared_prefix_survives_reclaim_and_cache_clear() {
    Fixture f(64);
    const auto graft = f.program.add({7, 7, 7}, {f.program.host_block(16)});
    const auto other = f.program.add({1, 2}, {f.program.host_block(16)});
    f.cache.pin_shared(f.program, graft);
    f.cache.pin_shared(f.program, graft); // idempotent
    f.publish(other);
    require(f.cache.pinned(graft) && !f.cache.pinned(other), "pin state is not per entry");
    const Base request{.tokens = {7, 7, 7, 4, 5}};
    const auto bound = f.source(request, graft);
    require(bound.source.reused_tokens == 3 && !bound.source.consume_source,
            "a request did not bind the pinned prefix as a shared, unconsumed source");
    f.use_shared(graft);

    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.released == std::vector<Handle>{other},
            "state reclaim did not choose the unpinned history");
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                ninfer::runtime::ReclaimProgress::Blocked,
            "state reclaim selected the pinned prefix");
    require(!f.cache.host_victims(f.program, 64, std::nullopt),
            "a Host writeback could spend the pinned prefix");
    require(!f.cache.erase(f.program, graft) && f.program.valid_checkpoint(graft),
            "the pinned prefix was erased");

    f.cache.release_all(f.program);
    require(f.program.valid_checkpoint(graft) && f.cache.pinned(graft),
            "clearing the cache released the pinned prefix");
    require(f.source(request, graft).source.reused_tokens == 3,
            "the pinned prefix is not matchable after the cache was cleared");
}

void test_explicit_anchor_updates_remain_bounded_across_requests() {
    Fixture f(128);
    const Base base{.tokens = {1, 2, 3, 4, 5, 6, 7}};
    const auto owner = f.begin(base);
    std::vector<Handle> anchors;
    for (std::uint32_t end = 1; end <= 4; ++end) {
        anchors.push_back(f.program.add(Key(base.tokens.begin(), base.tokens.begin() + end), {},
                                        Role::LongAnchor));
        f.cache.publish(f.program, owner, anchors.back());
    }
    const auto replay   = f.program.add({1, 2}, {}, Role::InputReplay);
    const auto endpoint = f.program.add({1, 2, 3, 4}, {}, Role::Continuation);
    const auto shared   = f.program.add({1, 2});
    f.cache.publish(f.program, owner, replay);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.publish(f.program, owner, shared);
    f.cache.finish(f.program, owner, base, 1);
    const auto carried    = f.cache.points(owner);
    const auto next_owner = f.begin(base, endpoint, carried);
    const auto next       = f.program.add({1, 2, 3, 4, 5}, {}, Role::LongAnchor);
    f.cache.publish(f.program, next_owner, next);
    require(!f.program.valid_checkpoint(anchors[0]) && f.program.valid_checkpoint(next) &&
                f.program.valid_checkpoint(replay) && f.program.valid_checkpoint(shared),
            "fifth cross-request anchor failed to replace only the oldest explicit anchor");
    const auto updated = f.program.add({1, 2, 3}, {}, Role::LongAnchor);
    f.cache.publish(f.program, next_owner, updated);
    require(!f.program.valid_checkpoint(anchors[2]) && f.program.valid_checkpoint(anchors[1]) &&
                f.program.valid_checkpoint(updated),
            "same-frontier anchor update retired a different explicit position");
    f.program.contents[anchors[1].index].evictable = false;
    const auto blocked = f.program.add({1, 2, 3, 4, 5, 6}, {}, Role::LongAnchor);
    f.cache.publish(f.program, next_owner, blocked);
    require(!f.program.valid_checkpoint(blocked) && f.program.valid_checkpoint(anchors[1]) &&
                f.program.valid_checkpoint(anchors[3]) && f.program.valid_checkpoint(next),
            "leased oldest anchor caused a request failure or a search for a different victim");
}

// #397: a long dialogue may hold most of the Device KV pool by itself. A short request that reuses the
// shared system prompt makes that prompt the newest protected entry; the dialogue must stay protected,
// because the soft target applies to Host bytes only.
void test_device_pools_do_not_unprotect_a_long_dialogue() {
    Fixture f(1024);
    f.program.main_capacity = 100;
    const auto system = f.program.add({1, 2}, {f.program.host_block(8)});
    f.program.contents[system.index].main_pages = 4;
    f.publish(system);
    const auto dialogue = f.program.add({1, 2, 3}, {f.program.host_block(16)}, Role::Continuation);
    f.program.contents[dialogue.index].main_pages = 86;
    const auto owner = f.publish(dialogue);
    const Base next{.tokens = {1, 2, 3, 4}};
    require(f.begin(next, dialogue) == owner, "dialogue continuation unexpectedly forked its owner");
    const auto turn = f.program.add(next.tokens, {f.program.host_block(16)}, Role::Continuation);
    f.program.contents[turn.index].main_pages = 88;
    f.cache.publish(f.program, owner, turn);
    f.cache.finish(f.program, owner, next, f.next_order);
    require(f.cache.retention(owner).reused, "a continued dialogue was not protected");
    f.use_shared(system);
    require(f.cache.retention(owner).reused,
            "a request reusing the shared system prompt unprotected a dialogue for its Device KV pages");
}

// #397: two Device state slots give a 3/4 target of one slot, so two dialogues could never both stay
// protected. Device state is the working set, not retained work: both stay protected.
void test_two_dialogues_on_a_two_slot_device_both_stay_protected() {
    Fixture f(1024);
    const auto continued = [&](Key tokens) {
        const auto first = f.program.add(tokens, {f.program.host_block(16)}, Role::Continuation);
        const auto owner = f.publish(first);
        Base next{.tokens = tokens};
        next.tokens.push_back(99);
        require(f.begin(next, first) == owner, "dialogue continuation unexpectedly forked its owner");
        const auto turn = f.program.add(next.tokens, {f.program.host_block(16)}, Role::Continuation);
        f.cache.publish(f.program, owner, turn);
        f.cache.finish(f.program, owner, next, f.next_order);
        return owner;
    };
    f.program.state_capacity = 2;
    const auto a = continued({1, 2, 3});
    const auto b = continued({5, 6, 7});
    require(f.cache.retention(a).reused && f.cache.retention(b).reused,
            "two dialogues on a two-slot device could not both stay protected");
}

void test_forked_hot_records_do_not_bypass_the_soft_capacity_target() {
    Fixture f(64);
    const auto parent = f.program.add({1, 2}, {f.program.host_block(28)}, Role::Continuation);
    f.publish(parent, 42);
    const Base branch{.tokens = {1, 2, 3},
                      .advice = {.update_session_index = false, .session_key = 42}};
    const auto owner = f.begin(branch, parent);
    const auto child = f.program.add({1, 2, 3}, {f.program.host_block(28)}, Role::Continuation);
    f.cache.publish(f.program, owner, child);
    f.cache.finish(f.program, owner, branch, 2);
    const auto entrant = f.program.add({9, 8, 7});
    f.publish(entrant);
    const auto victims = f.cache.host_victims(f.program, 16, entrant);
    require(victims && *victims == std::vector<Handle>{parent},
            "equal-adoption parent and child bypassed the Host protection soft target");
}

void test_large_hotspot_is_preserved_per_resource_pool() {
    Fixture f(64);
    f.program.main_capacity = 100;
    (void)f.program.host_block(32, true);
    const auto main                             = f.program.add({1}, {f.program.host_block(16)});
    f.program.contents[main.index].main_pages   = 80;
    f.program.contents[main.index].device_state = false;
    const auto host                             = f.program.add({2}, {f.program.host_block(16)});
    f.program.contents[host.index].main_pages   = 0;
    f.program.contents[host.index].device_state = false;
    const auto entrant                          = f.program.add({3});
    f.publish(main);
    f.publish(host);
    f.publish(entrant);
    f.use_shared(main);
    f.use_shared(host);
    require(!f.cache.host_victims(f.program, 16, entrant),
            "a newer Host-only hit demoted the sole Main KV hotspot");
}

void test_one_off_fanout_competes_with_repeated_continuation() {
    Fixture f(64);
    const auto shared_prefix   = f.program.host_block(16);
    const auto dialogue_prefix = f.program.host_block(16);
    const auto parent          = f.program.add({1, 2}, {shared_prefix}, Role::Continuation);
    const auto dialogue        = f.program.add({9, 8}, {dialogue_prefix}, Role::Continuation);
    f.publish(parent, 42);
    const auto dialogue_owner = f.publish(dialogue);
    const Base branch{.tokens = {1, 2, 3},
                      .advice = {.update_session_index = false, .session_key = 42}};
    const auto warm = f.begin(branch, parent);
    f.cache.abandon(f.program, warm);

    // The slow fanout branch adopts first, but publishes after both dialogue continuations.
    const auto slow_owner        = f.begin(branch, parent);
    const auto slow_order        = f.next_order;
    const auto slow_used         = f.cache.retention(slow_owner).last_demand;
    const auto continue_dialogue = [&](Handle previous, Key tokens) {
        const Base next{.tokens = std::move(tokens)};
        const auto owner = f.begin(next, previous);
        require(owner == dialogue_owner, "dialogue continuation unexpectedly forked its owner");
        const auto endpoint = f.program.add(next.tokens, {dialogue_prefix}, Role::Continuation);
        f.cache.publish(f.program, owner, endpoint);
        f.cache.finish(f.program, owner, next, f.next_order);
        return endpoint;
    };
    const auto first_dialogue = continue_dialogue(dialogue, {9, 8, 1});
    const auto fast_owner     = f.begin(branch, parent);
    const auto fast =
        f.program.add({1, 2, 3, 4}, {shared_prefix, f.program.host_block(16)}, Role::Continuation);
    f.cache.publish(f.program, fast_owner, fast);
    f.cache.finish(f.program, fast_owner, branch, f.next_order);
    const auto recent_dialogue = continue_dialogue(first_dialogue, {9, 8, 1, 2});
    const auto recent_used     = f.cache.retention(dialogue_owner).last_demand;
    const auto slow =
        f.program.add({1, 2, 3, 5}, {shared_prefix, f.program.host_block(16)}, Role::Continuation);
    f.cache.publish(f.program, slow_owner, slow);
    f.cache.finish(f.program, slow_owner, branch, slow_order);

    const std::array<Handle, 4> all{parent, fast, recent_dialogue, slow};
    require(f.program.checkpoint_footprint(all).host_bytes == 64 &&
                f.program.physical_usage().occupied.host_bytes == 64,
            "fanout counted its shared prefix once per logical branch");
    require(slow_used < recent_used && f.cache.retention(slow_owner).last_demand == slow_used &&
                !f.cache.retention(slow_owner).reused && f.cache.retention(dialogue_owner).reused,
            "late fanout completion displaced the recently adopted dialogue's soft protection");
    auto cursor                = f.cache.begin_reclaim(f.program);
    const auto released_before = f.program.released.size();
    require(
        f.cache.reclaim(f.program, {.host_bytes = 16}, {}, cursor) ==
                ninfer::runtime::ReclaimProgress::Changed &&
            f.program.released.size() == released_before + 1 && f.program.released.back() == slow &&
            f.program.physical_usage().occupied.host_bytes == 48 &&
            f.program.valid_checkpoint(parent) && f.program.valid_checkpoint(fast) &&
            f.program.valid_checkpoint(recent_dialogue) &&
            f.cache.retention(dialogue_owner).last_demand == recent_used,
        "fixed pressure evicted recent dialogue or its shared data before older adopted fanout");
}

void test_reclaim_cursor_keeps_order_across_hits_and_transfers() {
    Fixture f(0);
    const auto first  = f.program.add({1});
    const auto second = f.program.add({2});
    f.publish(first);
    f.publish(second);
    auto cursor                    = f.cache.begin_reclaim(f.program);
    f.program.transfer_in_progress = true;
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Transferring &&
                f.program.released.empty(),
            "an in-flight transfer restarted or consumed the fixed reclaim decision");
    f.program.transfer_in_progress = false;
    f.use_shared(first);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.released == std::vector<Handle>{first} &&
                f.program.valid_checkpoint(second),
            "a hit during the decision reordered its fixed victim list");
}

void test_reclaim_cursor_reconsiders_a_previously_excluded_source() {
    Fixture f(0);
    const auto source = f.program.add({1});
    const auto other  = f.program.add({2});
    f.publish(source);
    f.publish(other);
    auto cursor = f.cache.begin_reclaim(f.program);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {&source, 1}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.released == std::vector<Handle>{other},
            "reclaim deleted its current source");
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.released == std::vector<Handle>({other, source}),
            "root fallback could not reclaim the preceding candidate's excluded source");
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                ninfer::runtime::ReclaimProgress::Blocked,
            "completed physical reclamation manufactured further progress");
}

void test_reclaim_cursor_filters_retired_handles_and_defers_new_history() {
    Fixture f(0);
    const auto retired  = f.program.add({1});
    const auto retained = f.program.add({2});
    f.publish(retired);
    f.publish(retained);
    auto cursor = f.cache.begin_reclaim(f.program);
    require(f.program.release_checkpoint(retired), "fixture could not retire its native handle");
    const auto later = f.program.add({3});
    f.publish(later);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.released == std::vector<Handle>({retired, retained}),
            "fixed reclaim decision dereferenced a retired native handle");
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Blocked &&
                f.program.valid_checkpoint(later),
            "fixed reclaim decision silently expanded to newly published history");
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(later),
            "a new necessary-execution decision omitted newly available history");
}

void test_reclaim_cursor_can_demote_remaining_pages_of_the_same_history() {
    Fixture f(128);
    const auto history     = f.program.add({1});
    auto& content          = f.program.contents[history.index];
    content.device_state   = false;
    content.main_pages     = 5;
    content.demotion_bytes = 4;
    f.publish(history);
    auto cursor = f.cache.begin_reclaim(f.program);
    require(f.cache.reclaim(f.program, {.main_kv_pages = 2}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                content.main_pages == 3,
            "first finite demotion did not release only its required pages");
    require(f.cache.reclaim(f.program, {.main_kv_pages = 3}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                content.main_pages == 0 && f.program.physical_usage().occupied.host_bytes == 20,
            "later shortage could not demote the remaining pages of the same history");
    require(f.cache.reclaim(f.program, {.main_kv_pages = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Blocked &&
                content.alive && f.program.demoted.size() == 2,
            "already migrated physical content was copied or deleted again");
}

void test_reclaim_cursor_keeps_host_writeback_permissions() {
    Fixture f(64);
    (void)f.program.host_block(32, true);
    const auto incoming                               = f.program.add({1, 9});
    f.program.contents[incoming.index].demotion_bytes = 16;
    const auto donor                             = f.program.add({2}, {f.program.host_block(16)});
    const auto protected_host                    = f.program.add({3}, {f.program.host_block(16)});
    f.program.contents[donor.index].device_state = false;
    f.program.contents[protected_host.index].device_state = false;
    f.publish(incoming);
    f.publish(donor);
    f.publish(protected_host);
    f.use_shared(protected_host);
    auto cursor = f.cache.begin_reclaim(f.program);
    f.use_shared(donor);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demoted == std::vector<Handle>{incoming} &&
                f.program.released == std::vector<Handle>{donor} &&
                f.program.valid_checkpoint(protected_host),
            "Host preflight discarded the decision's fixed victim permissions after a hit");

    Fixture cold(64);
    (void)cold.program.host_block(32, true);
    const auto source                                  = cold.program.add({1});
    cold.program.contents[source.index].demotion_bytes = 16;
    const auto hot = cold.program.add({2}, {cold.program.host_block(32)});
    cold.publish(source);
    cold.publish(hot);
    cold.use_shared(hot);
    auto cold_cursor = cold.cache.begin_reclaim(cold.program);
    cold.use_shared(source);
    require(cold.cache.reclaim(cold.program, {.state_slots = 1}, {}, cold_cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                cold.program.demoted.empty() &&
                cold.program.released == std::vector<Handle>{source} &&
                cold.program.valid_checkpoint(hot),
            "mid-decision promotion expanded a cold writeback's Host eviction permission");
}

void test_failed_demotion_keeps_scanning_independent_history() {
    Fixture f(64);
    const auto blocked                               = f.program.add({1});
    const auto next                                  = f.program.add({2});
    f.program.contents[blocked.index].demotion_bytes = 8;
    f.program.contents[next.index].demotion_bytes    = 8;
    f.publish(blocked);
    f.publish(next);
    f.program.contents[blocked.index].release_blocked  = true;
    f.program.contents[blocked.index].demotion_blocked = true;
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demoted == std::vector<Handle>{next} &&
                f.program.contents[blocked.index].alive && f.program.released.empty(),
            "one blocked demotion prevented independent writeback or discarded its history");
}

void test_failed_demotion_reports_prior_host_release() {
    Fixture f(16);
    const auto victim                             = f.program.add({1}, {f.program.host_block(16)});
    f.program.contents[victim.index].device_state = false;
    f.program.contents[victim.index].main_pages   = 0;
    const auto incoming                           = f.program.add({2, 3});
    f.program.contents[incoming.index].demotion_bytes = 8;
    f.publish(victim);
    f.publish(incoming);
    f.program.contents[incoming.index].release_blocked  = true;
    f.program.contents[incoming.index].demotion_blocked = true;
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.released == std::vector<Handle>{victim} &&
                f.program.contents[incoming.index].alive && f.program.demoted.empty(),
            "failed destination allocation hid a completed Host capacity release");
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                ninfer::runtime::ReclaimProgress::Blocked,
            "unchanged failed demotion manufactured another capacity event");
}

Key tokens(std::uint32_t count, std::uint32_t first = 1) {
    Key result;
    for (std::uint32_t i = 0; i < count; ++i) { result.push_back(first + i); }
    return result;
}

void test_necessary_execution_preserves_long_recovery_across_one_off_requests() {
    Fixture f(0);
    const Base original{.tokens = tokens(100)};
    const auto owner    = f.begin(original);
    const auto input    = f.program.add(tokens(100), {}, Role::InputReplay);
    const auto endpoint = f.program.add(tokens(101), {}, Role::Continuation);
    f.cache.publish(f.program, owner, input);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, original, 1);
    auto short_history = f.program.add(tokens(3, 1000));
    f.publish(short_history);
    require(
        f.cache.reclaim(f.program, {.state_slots = 1}) ==
                ninfer::runtime::ReclaimProgress::Changed &&
            !f.program.valid_checkpoint(endpoint) && f.program.valid_checkpoint(input),
        "necessary execution discarded the long input instead of its one-token endpoint extension");
    for (std::uint32_t request = 0; request < 4; ++request) {
        require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                        ninfer::runtime::ReclaimProgress::Changed &&
                    !f.program.valid_checkpoint(short_history) && f.program.valid_checkpoint(input),
                "one-off short requests displaced the last long recovery point");
        short_history = f.program.add(tokens(3, 2000 + 10 * request));
        f.publish(short_history);
    }
    require(f.cache.erase(f.program, short_history), "could not retire final interference history");
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(input),
            "ordinary recovery value became a pin against necessary execution");
}

void test_fallback_requires_surviving_compatible_earlier_history() {
    Fixture f(64);
    const auto shared_storage = f.program.host_block(32);
    (void)f.program.host_block(32, true);
    const auto input    = f.program.add(tokens(100), {shared_storage}, Role::InputReplay);
    const auto endpoint = f.program.add(tokens(101), {shared_storage}, Role::Continuation);
    f.publish(input);
    f.publish(endpoint);
    const Base smaller{.tokens = tokens(50, 1000)};
    auto admission = f.cache.capture_admission(f.program, 0, smaller, 50);
    auto decision  = f.cache.begin_reclaim(f.program, admission);
    require(!f.cache.host_victims(f.program, 32, {}, {}, {}, admission, &decision),
            "joint E/R deletion counted the two removed records as each other's fallback");
    const auto survivor = f.program.add(tokens(100));
    f.publish(survivor);
    const auto accepted = f.cache.host_victims(f.program, 32, {}, {}, {}, admission, &decision);
    require(accepted && accepted->size() == 2 &&
                std::find(accepted->begin(), accepted->end(), input) != accepted->end() &&
                std::find(accepted->begin(), accepted->end(), endpoint) != accepted->end(),
            "real independent surviving recovery was not used for marginal-loss admission");
    require(f.cache.erase(f.program, survivor) &&
                !f.cache.host_victims(f.program, 32, {}, {}, {}, admission, &decision),
            "a fixed decision reused recovery value after its fallback was released");
}

void test_optional_capture_does_not_inherit_required_eviction_rights() {
    Fixture f(64);
    const auto long_history = f.program.add(tokens(100), {f.program.host_block(64)});
    f.publish(long_history);
    const Base shorter{.tokens = tokens(3, 1000)};
    const auto admission = f.cache.capture_admission(f.program, 0, shorter, 3);
    auto cursor          = f.cache.begin_reclaim(f.program, admission);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Blocked &&
                !f.cache.host_victims(f.program, 64, {}, {}, {}, admission) &&
                f.program.valid_checkpoint(long_history),
            "optional short capture erased more recovery work than it added");
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                ninfer::runtime::ReclaimProgress::Changed,
            "necessary execution accidentally inherited optional admission restrictions");
}

void test_physical_host_alias_uses_all_holders_priority() {
    Fixture f(64);
    const auto block = f.program.host_block(64);
    const auto cold  = f.program.add({1}, {block});
    const auto hot   = f.program.add({2}, {block});
    f.publish(cold);
    f.publish(hot);
    f.use_shared(hot);
    const Base incoming{.tokens = tokens(100, 1000)};
    const auto admission = f.cache.capture_admission(f.program, 0, incoming, 100);
    require(!f.cache.host_victims(f.program, 64, {}, {}, {}, admission) &&
                f.program.released.empty(),
            "cold Host alias granted permission to remove its hot physical co-owner");
}

void test_committed_repeated_demand_admits_a_new_short_working_set() {
    Fixture f(0);
    const auto old = f.program.add(tokens(100));
    f.publish(old);
    f.use_shared(old);
    const Base incoming{.tokens = tokens(3, 1000), .captures = {2}};
    const auto permission = [&] {
        return f.cache.capture_admission(f.program, 0, incoming, 2, false);
    };
    f.cache.observe_committed(incoming, 7, 0, 1);
    require(!permission().priority.reused, "work before a finite candidate created demand");
    f.cache.observe_committed(incoming, 7, 1, 3);
    f.cache.observe_committed(incoming, 7, 0, 3);
    require(!permission().priority.reused, "same-request repeated observation created reuse");
    f.cache.observe_committed(incoming, 8, 0, 3);
    const auto admission = permission();
    require(admission.priority.reused, "two completed requests failed to qualify new demand");
    auto cursor = f.cache.begin_reclaim(f.program, admission);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(old),
            "old long history permanently excluded the repeated short working set");
    const Base old_input{.tokens = tokens(100)};
    require(f.cache.capture_admission(f.program, 0, old_input, 100, false).priority.reused,
            "retiring physical history discarded the bounded record of its actual adoption");
    const auto new_point = f.program.add(tokens(2, 1000));
    f.publish(new_point);
    const Base unrelated{.tokens = {9999}};
    auto cold =
        f.cache.begin_reclaim(f.program, f.cache.capture_admission(f.program, 0, unrelated, 1));
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, cold) ==
                ninfer::runtime::ReclaimProgress::Blocked,
            "publishing the newly learned Shared point lost its actual demand evidence");
}

void test_optional_capture_budget_spans_host_and_device_actions() {
    Fixture f(64);
    const auto host = f.program.add(tokens(60, 1000), {f.program.host_block(64)});
    f.program.contents[host.index].device_state = false;
    const auto device                           = f.program.add(tokens(60, 2000));
    f.publish(host);
    f.publish(device);
    const Base incoming{.tokens = tokens(100)};
    const auto admission    = f.cache.capture_admission(f.program, 0, incoming, 100);
    auto decision           = f.cache.begin_reclaim(f.program, admission);
    const auto host_victims = f.cache.host_victims(f.program, 64, {}, {}, {}, admission, &decision);
    require(host_victims && *host_victims == std::vector<Handle>{host},
            "first Host action did not fit optional capture's recovery budget");
    f.cache.commit_host_victims(f.program, *host_victims, decision);
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, decision) ==
                    ninfer::runtime::ReclaimProgress::Blocked &&
                f.program.valid_checkpoint(device),
            "optional capture spent its full recovery benefit again on a second resource pool");
}

void test_snapshot_revocation_follows_ordinary_history_and_engine_order() {
    Fixture f(96);
    const auto ordinary = f.program.add(tokens(20), {f.program.host_block(32)});
    const auto first    = f.program.add(tokens(100, 1000), {f.program.host_block(32)});
    const auto second   = f.program.add({2000}, {f.program.host_block(32)});
    f.publish(ordinary);
    f.use_shared(ordinary);
    const std::array snapshots{first, second};
    const auto one = f.cache.host_victims(f.program, 32, {}, snapshots);
    require(one && *one == std::vector<Handle>{ordinary},
            "a paused Snapshot was revoked while ordinary Host history could satisfy the request");
    const auto two = f.cache.host_victims(f.program, 64, {}, snapshots);
    require(two && *two == std::vector<Handle>({ordinary, first}),
            "Snapshot size or descriptor order overrode the Engine's explicit revocation order");
}

void test_deeper_survivor_cannot_replace_an_earlier_recovery_point() {
    Fixture f(64);
    const auto storage  = f.program.host_block(64);
    const auto earlier  = f.program.add(tokens(50), {storage});
    const auto endpoint = f.program.add(tokens(100), {storage});
    const auto survivor = f.program.add(tokens(99));
    f.publish(earlier);
    f.publish(endpoint);
    f.publish(survivor);
    const Base incoming{.tokens = tokens(20, 1000)};
    require(!f.cache.host_victims(f.program, 64, {}, {}, {},
                                  f.cache.capture_admission(f.program, 0, incoming, 20)),
            "a later recurrent state was incorrectly used to recover an earlier input frontier");
}

void test_inherited_owner_heat_cannot_spend_a_full_other_continuation() {
    Fixture f(64);
    const auto old_input = f.program.add(tokens(2039), {}, Role::InputReplay);
    const auto owner     = f.publish(old_input);
    const auto shared    = f.program.add(tokens(2039));
    f.publish(shared);
    const auto other =
        f.program.add(tokens(2079, 10000), {f.program.host_block(64)}, Role::Continuation);
    f.publish(other);
    const Base next{.tokens = tokens(2091)};
    const auto continuing = f.begin(next, old_input);
    require(continuing == owner && f.cache.retention(owner).reused,
            "fixture did not inherit actual private adoption evidence");
    const auto admission = f.cache.capture_admission(f.program, owner, next, 2091);
    auto decision        = f.cache.begin_reclaim(f.program, admission);
    require(!f.cache.host_victims(f.program, 64, {}, {}, {}, admission, &decision) &&
                f.program.valid_checkpoint(other),
            "a new 52-token refinement borrowed owner heat to erase another complete dialogue");
}

void test_exact_repeated_candidate_can_replace_a_long_hotspot_with_common_fallback() {
    Fixture f(64);
    const auto system = f.program.add(tokens(32));
    const auto old    = f.program.add(tokens(55000, 10000), {f.program.host_block(64)});
    f.publish(system);
    f.publish(old);
    f.use_shared(old);
    const Base incoming{.tokens = tokens(1000), .captures = {1000}};
    f.cache.observe_committed(incoming, 100, 32, 1000);
    f.cache.observe_committed(incoming, 101, 32, 1000);
    const auto admission = f.cache.capture_admission(f.program, 0, incoming, 1000, false);
    auto decision        = f.cache.begin_reclaim(f.program, admission);
    const auto replaced  = f.cache.host_victims(f.program, 64, {}, {}, {}, admission, &decision);
    require(
        replaced && *replaced == std::vector<Handle>{old},
        "a generic system fallback permanently excluded a repeatedly demanded shorter candidate");
}

void test_old_candidate_demand_cannot_borrow_a_new_owner_epoch() {
    Fixture f(64);
    const auto candidate = f.program.add(tokens(100));
    f.publish(candidate);
    f.use_shared(candidate);
    require(f.cache.erase(f.program, candidate), "could not retire candidate contents");
    const auto incumbent = f.program.add(tokens(500, 1000), {f.program.host_block(64)});
    f.publish(incumbent);
    f.use_shared(incumbent);
    const auto source = f.program.add(tokens(10), {}, Role::InputReplay);
    const auto owner  = f.publish(source);
    const Base request{.tokens = tokens(100)};
    require(f.begin(request, source) == owner, "fixture did not establish newer owner adoption");
    const auto admission = f.cache.capture_admission(f.program, owner, request, 100);
    auto decision        = f.cache.begin_reclaim(f.program, admission);
    require(!f.cache.host_victims(f.program, 64, {}, {}, {}, admission, &decision),
            "an older exact candidate borrowed newer owner heat to displace a more recent demand");
}

void test_demotion_competes_with_its_actual_host_recovery_loss() {
    Fixture f(32);
    const auto movable                               = f.program.add(tokens(2000));
    f.program.contents[movable.index].demotion_bytes = 32;
    const auto device                                = f.program.add(tokens(500, 10000));
    const auto host = f.program.add(tokens(1000, 20000), {f.program.host_block(32)});
    f.program.contents[host.index].device_state = false;
    f.publish(movable);
    f.publish(device);
    f.publish(host);
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(device) && f.program.valid_checkpoint(host) &&
                f.program.valid_checkpoint(movable) && f.program.demoted.empty(),
            "zero-loss Device quote hid a more expensive Host history deletion");
}

void test_adjacent_kv_demotions_share_one_submission() {
    Fixture f(64);
    const auto first                                = f.program.add(tokens(100));
    const auto second                               = f.program.add(tokens(200, 1000));
    f.program.contents[first.index].main_pages      = 2;
    f.program.contents[second.index].main_pages     = 3;
    f.program.contents[first.index].demotion_bytes  = 4;
    f.program.contents[second.index].demotion_bytes = 4;
    f.publish(first);
    f.publish(second);
    require(f.cache.reclaim(f.program, {.main_kv_pages = 4}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demotion_submissions ==
                    std::vector<std::vector<Handle>>{{first, second}} &&
                f.program.contents[first.index].main_pages == 0 &&
                f.program.contents[second.index].main_pages == 1 &&
                f.program.physical_usage().occupied.host_bytes == 16 && f.program.released.empty(),
            "adjacent admitted KV transfers did not satisfy the page shortage in one submission");
}

void test_kv_demotion_batch_stops_at_an_intervening_delete() {
    Fixture f(64);
    const auto first                               = f.program.add(tokens(100));
    const auto removable                           = f.program.add(tokens(50, 1000));
    const auto later                               = f.program.add(tokens(100, 2000));
    const auto survivor                            = f.program.add(tokens(50, 1000));
    f.program.contents[first.index].demotion_bytes = 4;
    f.program.contents[later.index].demotion_bytes = 4;
    f.program.contents[survivor.index].leased      = true;
    f.publish(first);
    f.publish(removable);
    f.publish(later);
    f.publish(survivor);
    require(f.cache.reclaim(f.program, {.main_kv_pages = 3}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demotion_submissions == std::vector<std::vector<Handle>>{{first}} &&
                f.program.contents[later.index].main_pages == 1 && f.program.released.empty(),
            "KV transfer batching skipped an intervening lower-ranked delete");
}

void test_redundant_delete_does_not_split_a_kv_batch_and_remains_a_fallback() {
    for (const bool reject_transfer : {false, true}) {
        Fixture f(64);
        const auto first                                 = f.program.add(tokens(100));
        const auto second                                = f.program.add(tokens(100, 1000));
        const auto survivor                              = f.program.add(tokens(100));
        f.program.contents[first.index].demotion_bytes   = 4;
        f.program.contents[second.index].demotion_bytes  = 4;
        f.program.contents[first.index].demotion_blocked = reject_transfer;
        f.program.contents[survivor.index].leased        = true;
        f.publish(first);
        f.publish(second);
        f.publish(survivor);
        require(f.cache.reclaim(f.program, {.main_kv_pages = 2}) ==
                    ninfer::runtime::ReclaimProgress::Changed,
                "redundant-delete fixture failed to make legitimate reclamation progress");
        if (!reject_transfer) {
            require(f.program.demotion_submissions ==
                            std::vector<std::vector<Handle>>{{first, second}} &&
                        f.program.valid_checkpoint(first) && f.program.valid_checkpoint(second) &&
                        f.program.valid_checkpoint(survivor) && f.program.released.empty(),
                    "a covered delete split the transfer or erased retained checkpoint metadata");
        } else {
            require(f.program.demotion_submissions.empty() &&
                        f.program.released == std::vector<Handle>{first} &&
                        f.program.valid_checkpoint(survivor) &&
                        f.program.contents[second.index].main_pages == 1,
                    "failed migration lost its original delete alternative or skipped to a later "
                    "action");
        }
    }
}

void test_partially_covered_delete_still_stops_a_kv_batch() {
    Fixture f(64);
    const auto first                                    = f.program.add(tokens(100));
    const auto second                                   = f.program.add(tokens(100, 1000));
    const auto survivor                                 = f.program.add(tokens(100));
    f.program.contents[first.index].main_pages          = 2;
    f.program.contents[first.index].demotion_page_limit = 1;
    f.program.contents[first.index].demotion_bytes      = 4;
    f.program.contents[second.index].demotion_bytes     = 4;
    f.program.contents[survivor.index].leased           = true;
    f.publish(first);
    f.publish(second);
    f.publish(survivor);
    require(f.cache.reclaim(f.program, {.main_kv_pages = 3}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demotion_submissions == std::vector<std::vector<Handle>>{{first}} &&
                f.program.contents[first.index].main_pages == 1 &&
                f.program.contents[second.index].main_pages == 1 && f.program.released.empty(),
            "partial page coverage hid a delete that could release another required page");
}

void test_kv_demotion_batch_preserves_host_and_outer_permission_limits() {
    Fixture bounded(12);
    const auto first  = bounded.program.add(tokens(100));
    const auto second = bounded.program.add(tokens(100, 1000));
    for (const auto handle : {first, second}) {
        bounded.program.contents[handle.index].main_pages     = 2;
        bounded.program.contents[handle.index].demotion_bytes = 4;
        bounded.publish(handle);
    }
    require(bounded.cache.reclaim(bounded.program, {.main_kv_pages = 4}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                bounded.program.demotion_submissions ==
                    std::vector<std::vector<Handle>>{{first, second}} &&
                bounded.program.contents[first.index].main_pages == 0 &&
                bounded.program.contents[second.index].main_pages == 1 &&
                bounded.program.physical_usage().occupied.host_bytes == 12 &&
                bounded.program.released.empty(),
            "combined KV transfer exceeded available Host space or deleted unquoted history");

    Fixture protected_owner(64);
    const auto replay = protected_owner.program.add(tokens(100), {}, Role::InputReplay);
    const auto owner  = protected_owner.publish(replay);
    const Base continued{.tokens = tokens(200)};
    require(protected_owner.begin(continued, replay, {&replay, 1}) == owner,
            "fixture failed to establish adopted private progress");
    const auto anchor = protected_owner.program.add(tokens(100), {}, Role::LongAnchor);
    protected_owner.cache.publish(protected_owner.program, owner, anchor);
    protected_owner.cache.finish(protected_owner.program, owner, continued,
                                 protected_owner.next_order);
    for (const auto handle : {replay, anchor}) {
        protected_owner.program.contents[handle.index].demotion_bytes = 4;
        // Native offers migration but no deletion in this fixture. Each independent
        // migration leaves an exact fallback; the union removes both Device sources.
        protected_owner.program.contents[handle.index].release_blocked = true;
    }
    const Base incoming{.tokens = tokens(1000, 10000)};
    const auto admission =
        protected_owner.cache.capture_admission(protected_owner.program, 0, incoming, 1000, false);
    auto cursor = protected_owner.cache.begin_reclaim(protected_owner.program, admission);
    require(protected_owner.cache.reclaim(protected_owner.program, {.main_kv_pages = 2}, {},
                                          cursor) == ninfer::runtime::ReclaimProgress::Changed &&
                protected_owner.program.demotion_submissions.size() == 1 &&
                protected_owner.program.demotion_submissions.front().size() == 1 &&
                protected_owner.program.contents[replay.index].main_pages +
                        protected_owner.program.contents[anchor.index].main_pages ==
                    1 &&
                protected_owner.program.released.empty(),
            "individually admitted migrations lent the outer capture combined hot protection");
}

void test_failed_kv_demotion_batch_falls_back_without_host_deletion() {
    Fixture f(64);
    const auto first  = f.program.add(tokens(100));
    const auto second = f.program.add(tokens(200, 1000));
    const auto host   = f.program.add(tokens(10, 2000), {f.program.host_block(32)});
    f.program.contents[host.index].device_state     = false;
    f.program.contents[host.index].main_pages       = 0;
    f.program.contents[first.index].demotion_bytes  = 4;
    f.program.contents[second.index].demotion_bytes = 4;
    f.program.combined_demotion_blocked             = true;
    f.publish(first);
    f.publish(second);
    f.publish(host);
    require(f.cache.reclaim(f.program, {.main_kv_pages = 2}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demotion_submissions == std::vector<std::vector<Handle>>{{first}} &&
                f.program.contents[second.index].main_pages == 1 &&
                f.program.valid_checkpoint(host) && f.program.released.empty() &&
                f.program.physical_usage().occupied.host_bytes == 36,
            "a rejected combined transfer lost the first action or deleted unrelated Host history");
}

void test_optional_capture_cannot_borrow_a_demotion_sources_heat() {
    Fixture f(64);
    f.program.main_capacity = 64;
    const auto host         = f.program.add(tokens(100, 10000), {f.program.host_block(64)});
    f.program.contents[host.index].device_state     = false;
    f.program.contents[host.index].main_pages       = 0;
    const auto source                               = f.program.add(tokens(2000));
    f.program.contents[source.index].main_pages     = 48;
    f.program.contents[source.index].demotion_bytes = 64;
    const auto newer                                = f.program.add(tokens(10, 20000));
    f.publish(host);
    f.publish(source);
    f.publish(newer);
    f.use_shared(host);
    f.use_shared(source);
    // The newer Main KV demand moves source out of the hot segment. Its exact demand
    // remains recorded, while the independent Host-only history remains hot.
    f.use_shared(newer);

    const Base incoming{.tokens = tokens(1000, 30000)};
    const auto admission = f.cache.capture_admission(f.program, 0, incoming, 1000, false);
    auto decision        = f.cache.begin_reclaim(f.program, admission);
    require(!f.cache.host_victims(f.program, 64, {}, {}, {}, admission, &decision),
            "cold optional capture could directly evict the hot Host history");
    // Deleting source costs 2000 tokens and exceeds this capture's gain. Moving source
    // would cost only the Host victim's 100 tokens, but must not borrow its hotter demand.
    require(f.cache.reclaim(f.program, {.state_slots = 1}, {}, decision) ==
                    ninfer::runtime::ReclaimProgress::Blocked &&
                f.program.valid_checkpoint(host) && f.program.valid_checkpoint(source) &&
                f.program.valid_checkpoint(newer) && f.program.released.empty() &&
                f.program.demoted.empty(),
            "cold optional capture borrowed a demotion source's demand to erase hot Host history");
}

void test_unproven_suffix_can_retreat_without_losing_a_new_dialogue() {
    Fixture f(0);
    const auto predecessor = f.program.add(tokens(2079), {}, Role::Continuation);
    const auto owner       = f.publish(predecessor);
    const Base next{.tokens = tokens(2131)};
    require(f.begin(next, predecessor) == owner, "fixture did not continue its owner");
    const auto replay   = f.program.add(tokens(2091), {}, Role::InputReplay);
    const auto endpoint = f.program.add(tokens(2131), {}, Role::Continuation);
    f.cache.publish(f.program, owner, replay);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, next, f.next_order);
    const auto newcomer = f.program.add(tokens(2079, 10000), {}, Role::Continuation);
    f.publish(newcomer);
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(endpoint) && f.program.valid_checkpoint(replay) &&
                f.program.valid_checkpoint(newcomer),
            "an unproven suffix inherited absolute protection over another complete dialogue");
}

void test_free_host_preserves_an_unproven_suffix_instead_of_deleting_it() {
    Fixture f(32);
    const auto predecessor = f.program.add(tokens(100), {}, Role::Continuation);
    const auto owner       = f.publish(predecessor);
    const Base next{.tokens = tokens(150)};
    require(f.begin(next, predecessor) == owner, "fixture did not continue its owner");
    const auto replay   = f.program.add(tokens(110), {}, Role::InputReplay);
    const auto endpoint = f.program.add(tokens(150), {}, Role::Continuation);
    f.program.contents[endpoint.index].demotion_bytes = 32;
    f.cache.publish(f.program, owner, replay);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, next, f.next_order);
    const auto newcomer = f.program.add(tokens(1000, 10000), {}, Role::Continuation);
    f.publish(newcomer);
    const auto released_before = f.program.released.size();
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demoted == std::vector<Handle>{endpoint} &&
                f.program.released.size() == released_before &&
                f.program.valid_checkpoint(newcomer),
            "demotion and deletion assigned different protection to the same unproven suffix");
}

void test_proven_deep_progress_survives_a_shallow_fallback_and_fork() {
    Fixture f(0);
    const Base original{.tokens = tokens(4000), .advice = {.session_key = 42}};
    const auto owner       = f.begin(original);
    const auto replay      = f.program.add(tokens(32), {}, Role::InputReplay);
    const auto predecessor = f.program.add(tokens(4000), {}, Role::Continuation);
    f.cache.publish(f.program, owner, replay);
    f.cache.publish(f.program, owner, predecessor);
    f.cache.finish(f.program, owner, original, f.next_order);
    const Base next{.tokens = tokens(4100), .advice = {.session_key = 42}};
    require(f.begin(next, predecessor, {&replay, 1}) == owner,
            "fixture did not continue deep progress");
    const auto endpoint = f.program.add(tokens(4100), {}, Role::Continuation);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, next, f.next_order);
    const auto cold = f.program.add(tokens(55000, 10000));
    f.publish(cold);
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(cold) && f.program.valid_checkpoint(endpoint),
            "a shallow R32 was treated as coverage of actually adopted E4000 progress");
    const Base fork{.tokens = tokens(64),
                    .advice = {.update_session_index = false, .session_key = 42}};
    const auto donor_demand = f.cache.retention(owner).last_demand;
    const auto child        = f.begin(fork, replay);
    require(child != owner && f.cache.retention(owner).last_demand == donor_demand &&
                f.cache.retention(child).last_demand > donor_demand,
            "a shallow Fork refreshed its donor's deep proof instead of only its child");
    const auto another = f.program.add(tokens(55000, 70000));
    f.publish(another);
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(another) && f.program.valid_checkpoint(endpoint),
            "a shallow Fork reset its unchanged donor's proven deep progress");
    const Base deep_fork{.tokens = tokens(4200),
                         .advice = {.update_session_index = false, .session_key = 42}};
    const auto deep_child = f.begin(deep_fork, endpoint);
    require(deep_child != owner && f.cache.retention(owner).last_demand > donor_demand &&
                f.cache.retention(deep_child).last_demand == f.cache.retention(owner).last_demand,
            "actual deeper adoption failed to refresh the donor and child with the same evidence");
}

void test_consuming_rewind_resets_proven_progress_to_the_adopted_prefix() {
    Fixture f(0);
    const Base original{.tokens = tokens(4000)};
    const auto owner       = f.begin(original);
    const auto replay      = f.program.add(tokens(32), {}, Role::InputReplay);
    const auto predecessor = f.program.add(tokens(4000), {}, Role::Continuation);
    f.cache.publish(f.program, owner, replay);
    f.cache.publish(f.program, owner, predecessor);
    f.cache.finish(f.program, owner, original, f.next_order);
    const Base deep{.tokens = tokens(4100)};
    require(f.begin(deep, predecessor, {&replay, 1}) == owner,
            "fixture failed to prove deep adoption");
    const auto deep_endpoint = f.program.add(tokens(4100), {}, Role::Continuation);
    f.cache.publish(f.program, owner, deep_endpoint);
    f.cache.finish(f.program, owner, deep, f.next_order);
    const Base rewind{.tokens = tokens(64)};
    require(f.begin(rewind, replay) == owner, "rewind did not consume its existing owner");
    const auto new_replay = f.program.add(tokens(48), {}, Role::InputReplay);
    const auto endpoint   = f.program.add(tokens(64), {}, Role::Continuation);
    f.cache.publish(f.program, owner, new_replay);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, rewind, f.next_order);
    const auto other = f.program.add(tokens(1000, 10000));
    f.publish(other);
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(endpoint) && f.program.valid_checkpoint(other),
            "an abandoned deep branch remained the proof after a consuming rewind");
}

Key concat(Key head, const Key& tail) {
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

void test_rewritten_dialogue_outlives_its_abandoned_branch() {
    // Host: the abandoned endpoint, the live endpoint and an external 16-byte resident.
    Fixture f(48);
    (void)f.program.host_block(16, true);
    const auto shared = f.program.add(tokens(16));
    f.publish(shared);
    const Base first{.tokens = tokens(400)};
    const auto owner = f.begin(first, shared);
    const auto early = f.program.add(tokens(400), {}, Role::Continuation);
    f.cache.publish(f.program, owner, early);
    f.cache.finish(f.program, owner, first, f.next_order);
    const Base append{.tokens = tokens(800)};
    require(f.begin(append, early) == owner && f.cache.retention(owner).reused,
            "fixture append did not prove the original dialogue");
    const auto abandoned =
        f.program.add(tokens(800), {f.program.host_block(16)}, Role::Continuation);
    f.cache.publish(f.program, owner, abandoned);
    f.cache.finish(f.program, owner, append, f.next_order);
    const auto proof = f.cache.retention(owner);

    // A sibling sharing only the marked prefix is independent work, not a rewrite.
    const Base sibling{.tokens = concat(tokens(16), tokens(300, 5000))};
    const auto sibling_owner = f.begin(sibling, shared);
    require(!f.cache.retention(sibling_owner).reused && f.cache.retention(owner).reused &&
                f.cache.retention(owner).last_demand == proof.last_demand,
            "a sibling of the marked prefix demoted an unrelated dialogue");
    f.cache.abandon(f.program, sibling_owner);

    // An edit below every point of the dialogue starts a new owner from the shared prefix.
    const Base edit{.tokens = concat(tokens(600), tokens(50, 9000))};
    const auto live = f.begin(edit, shared);
    require(live != owner && f.cache.retention(live).reused &&
                f.cache.retention(live).last_demand > proof.last_demand &&
                !f.cache.retention(owner).reused,
            "the live continuation of a rewritten dialogue did not take its proven retention");
    const auto endpoint =
        f.program.add(edit.tokens, {f.program.host_block(16)}, Role::Continuation);
    f.cache.publish(f.program, live, endpoint);
    f.cache.finish(f.program, live, edit, f.next_order);

    // The live branch's next optional capture may displace the abandoned history.
    const Base next{.tokens = concat(edit.tokens, tokens(50, 20000))};
    const auto admission = f.cache.capture_admission(
        f.program, live, next, static_cast<std::uint32_t>(next.tokens.size()));
    const auto victims = f.cache.host_victims(f.program, 16, std::nullopt, {}, {}, admission);
    require(victims && *victims == std::vector<Handle>{abandoned},
            "the live branch could not save its next point over the abandoned branch");

    // Host pressure evicts the abandoned branch, never the live continuation.
    require(f.cache.reclaim(f.program, {.host_bytes = 16}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(abandoned) && f.program.valid_checkpoint(endpoint),
            "Host pressure evicted the live branch before the abandoned one");
}

// Volta builds only: extended_demand is the volta-revival port's (resource_manager.h).
#if defined(NINFER_SM70)
// Questions after a document whose checkpoint was refused: each question's capture sits at its
// own prompt's end, a position nobody asked for before, but its prompt extends the document's,
// which an earlier request processed. That is demand: a tier full of older, longer one-offs must
// not refuse it as one more one-off, or every question re-reads the document.
void test_question_after_an_unkept_document_displaces_stale_one_offs() {
    Fixture f(3 * 64);
    std::vector<Handle> one_offs;
    for (std::uint32_t i = 0; i < 3; ++i) {
        one_offs.push_back(f.program.add(tokens(4000, 100'000 * (i + 1)), {f.program.host_block(64)},
                                         Role::Continuation));
        f.publish(one_offs.back());
    }
    const auto capture = [&](const Base& base, std::uint64_t request) {
        const auto frontier = static_cast<std::uint32_t>(base.tokens.size());
        const auto owner    = f.begin(base);
        f.cache.observe_committed(base, request, 0, frontier);
        const auto admission = f.cache.capture_admission(f.program, owner, base, frontier);
        auto decision        = f.cache.begin_reclaim(f.program, admission);
        auto victims = f.cache.host_victims(f.program, 64, std::nullopt, {}, {}, admission, &decision);
        f.cache.abandon(f.program, owner);
        return victims;
    };
    Base document{.tokens = tokens(2000, 900'000)};
    document.captures = {2000};
    require(!capture(document, 1), "fixture: a shorter one-off displaced a longer fresh one");

    Base question{.tokens = concat(document.tokens, tokens(50, 950'000))};
    question.captures = {2050};
    const auto victims = capture(question, 2);
    require(victims && victims->size() == 1 &&
                std::find(one_offs.begin(), one_offs.end(), victims->front()) != one_offs.end(),
            "a question extending an earlier request's document was refused as a one-off");

    // A second, different question branches off the document: its capture would serve no later
    // request, so it is priced as a one-off again.
    Base sibling{.tokens = concat(document.tokens, tokens(50, 960'000))};
    sibling.captures = {2050};
    require(!capture(sibling, 3), "a sibling question was credited as the document's dialogue");

    // A refinement of what a request resumed from is not new demand (see
    // test_inherited_owner_heat_cannot_spend_a_full_other_continuation), nor is a short prompt.
    Base short_doc{.tokens = tokens(600, 700'000)};
    short_doc.captures = {600};
    (void)capture(short_doc, 4);
    Base short_question{.tokens = concat(short_doc.tokens, tokens(50, 750'000))};
    short_question.captures = {650};
    require(!capture(short_question, 5), "a 600-token prompt's continuation counted as demand");
}
#endif

// A pause snapshot may also use the reserve, so its target (the snapshot's bytes less the free
// reserve) can exceed the budget when later paused snapshots fill the reserve; releasing them is
// part of reaching it (#398). Budget 100 full of history, reserve 40 full of one later snapshot.
void test_pause_victims_reach_into_the_snapshot_reserve() {
    Fixture f(100);
    f.program.host_reserve_bytes = 40;
    const auto older             = f.program.add(tokens(10, 5000), {f.program.host_block(60)});
    const auto newer             = f.program.add(tokens(10, 6000), {f.program.host_block(40)});
    const auto snapshot          = f.program.add(tokens(10, 7000), {f.program.host_block(40)});
    for (const auto handle : {older, newer, snapshot}) {
        f.program.contents[handle.index].device_state = false;
        f.program.contents[handle.index].main_pages   = 0;
    }
    f.publish(older);
    f.publish(newer);
    const std::array<Handle, 1> later{snapshot};
    const auto usage = f.program.physical_usage();
    require(usage.occupied.host_bytes == usage.capacity.host_bytes,
            "fixture budget must be full with the snapshot in the reserve");

    // Without the reserve the target is refused, as every other caller still expects.
    require(!f.cache.host_victims(f.program, 110, std::nullopt, later),
            "a target above the budget was accepted without a reserve");
    const auto victims =
        f.cache.host_victims(f.program, 110, std::nullopt, later, {}, std::nullopt, nullptr, {}, 40);
    require(victims && victims->size() == 3 &&
                std::find(victims->begin(), victims->end(), snapshot) != victims->end() &&
                victims->back() == snapshot,
            "the later snapshot in the reserve was not offered after ordinary history");
    // Beyond the budget and the reserve together nothing can reach it.
    require(!f.cache.host_victims(f.program, 141, std::nullopt, later, {}, std::nullopt, nullptr,
                                  {}, 40),
            "a target above the whole backing was accepted");
}

// Placeable bytes are not additive with the bytes freed from arbitrary Host allocations (#406).
// Host (400 bytes, one page = 100): evictable history at [0,50), [200,250) and [300,350), pinned
// residents between them, and a free hole at [350,400). Releasing the first two frees the 100 bytes
// the quote is short of but leaves every run under one page; only the third joins the hole.
struct FragmentedHost {
    Fixture f{400};
    Handle incoming{};
    std::array<Handle, 3> history{};

    explicit FragmentedHost(bool last_evictable,
                            std::array<std::uint32_t, 3> lengths = {10, 10, 10}) {
        f.program.run_unit = 100;
        (void)f.program.host_block(150, true); // [50,200)
        (void)f.program.host_block(50, true);  // [250,300)
        f.program.base_free_runs = {{350, 50}};
        const std::array<std::size_t, 3> offsets{0, 200, 300};
        for (std::size_t i = 0; i < history.size(); ++i) {
            history[i] = f.program.add(tokens(lengths[i], 5000 + 100 * static_cast<std::uint32_t>(i)),
                                       {f.program.host_block_at(offsets[i], 50)});
            f.program.contents[history[i].index].device_state = false;
            f.program.contents[history[i].index].main_pages   = 0;
            f.publish(history[i]);
        }
        f.program.contents[history[2].index].evictable = last_evictable;
        incoming                                       = f.program.add(tokens(1000));
        f.program.contents[incoming.index].demotion_bytes = 100;
        f.publish(incoming);
    }
};

void test_host_placement_arithmetic() {
    using ninfer::runtime::HostFreeRuns;
    using ninfer::runtime::HostRun;
    // Touching ranges merge; ranges with a gap or in another order do not or sort first.
    const HostFreeRuns free{.runs = {{350, 50}}, .general_capacity = 400, .occupied = 350};
    const std::array<HostRun, 2> apart{HostRun{200, 50}, HostRun{0, 50}};
    const auto scattered = ninfer::runtime::host_runs_after_release(free, apart);
    require(scattered.runs == std::vector<HostRun>{{0, 50}, {200, 50}, {350, 50}} &&
                scattered.occupied == 250 &&
                !ninfer::runtime::host_places(scattered, 100, 100, false),
            "scattered bytes were counted as a run");
    const std::array<HostRun, 1> adjacent{HostRun{300, 50}};
    const auto joined = ninfer::runtime::host_runs_after_release(free, adjacent);
    require(joined.runs == std::vector<HostRun>{{300, 100}} &&
                ninfer::runtime::host_places(joined, 100, 100, false) &&
                ninfer::runtime::host_places(joined, 100, 100, true) &&
                !ninfer::runtime::host_places(joined, 200, 100, false),
            "adjacent bytes did not join the free run");
    // Pages need whole units per run; an image needs one run; the budget caps both.
    const HostFreeRuns pages{.runs = {{0, 150}, {300, 150}}, .general_capacity = 400, .occupied = 100};
    require(ninfer::runtime::host_placeable_bytes(pages.runs, 100) == 200 &&
                ninfer::runtime::host_places(pages, 200, 100, false) &&
                !ninfer::runtime::host_places(pages, 200, 100, true) &&
                !ninfer::runtime::host_places(pages, 300, 100, false),
            "page and image placement differ from the runs");
    const HostFreeRuns reserve{.runs = {{0, 400}}, .general_capacity = 300, .occupied = 250};
    require(reserve.budget_free() == 50 && !ninfer::runtime::host_places(reserve, 100, 100, false),
            "the snapshot reserve was offered to the cache");
}

void test_demotion_victims_account_for_post_release_extents() {
    FragmentedHost fragmented(true);
    auto& program = fragmented.f.program;
    const auto usage = program.physical_usage();
    require(usage.capacity.host_bytes - usage.occupied.host_bytes == 50 &&
                program.host_placeable() == 0,
            "fixture must have free bytes but no run for one page");
    require(fragmented.f.cache.reclaim(program, {.main_kv_pages = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                program.demoted == std::vector<Handle>{fragmented.incoming} &&
                program.placement_failures == 0 &&
                std::find(program.released.begin(), program.released.end(),
                          fragmented.history[2]) != program.released.end(),
            "victims that free enough bytes but no run were chosen for a page demotion");

    // The only history that joins the hole is pinned: raw bytes still reach the shortage, but no
    // victim set leaves a run. The demotion is reported unplaceable, pass after pass, without
    // displacing anything (the bytes the other two free are not worth evicting).
    FragmentedHost stuck(false);
    stuck.f.program.contents[stuck.incoming.index].release_blocked = true;
    for (int pass = 0; pass < 3; ++pass) {
        require(stuck.f.cache.reclaim(stuck.f.program, {.main_kv_pages = 1}) ==
                    ninfer::runtime::ReclaimProgress::Blocked,
                "an unplaceable demotion reported progress");
    }
    require(stuck.f.program.released.empty() && stuck.f.program.placement_failures == 0 &&
                stuck.f.program.demoted.empty(),
            "an unplaceable demotion displaced Host history it could not use");
}

// The cheapest history ranks first but frees an extent that joins no run. Taking the joining history
// on top of it would cost more than the demotion may sacrifice, yet the joining history alone is
// affordable and places the page: the search must not give up after its first pick.
void test_placement_search_recovers_from_an_unaffordable_union() {
    FragmentedHost fragmented(true, {{400, 400, 600}});
    auto& program = fragmented.f.program;
    require(fragmented.f.cache.reclaim(program, {.main_kv_pages = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                program.demoted == std::vector<Handle>{fragmented.incoming} &&
                program.placement_failures == 0 &&
                program.released == std::vector<Handle>{fragmented.history[2]},
            "a legal victim set was missed after the first pick could not join a run");
}

// A demotion no victim set can place runs the greedy search and then the capped retries. With N
// history entries a search simulates at most N release sets, so the total stays near
// (1 + kMaxOpeningRetries) * N instead of growing with N * N.
void test_blocked_placement_search_work_is_bounded() {
    constexpr std::size_t history = 40;
    Fixture f(history * 50 + 50);
    auto& program    = f.program;
    program.run_unit = 100;
    for (std::size_t i = 0; i < history; ++i) {
        // 50-byte extents 100 bytes apart: releasing any number of them never forms a 100-byte run.
        const auto handle = program.add(tokens(10, 5000 + 100 * static_cast<std::uint32_t>(i)),
                                        {program.host_block_at(100 * i, 50)});
        program.contents[handle.index].device_state = false;
        program.contents[handle.index].main_pages   = 0;
        f.publish(handle);
    }
    const auto incoming = program.add(tokens(1000));
    program.contents[incoming.index].demotion_bytes = 100;
    f.publish(incoming);
    program.run_simulations = 0;
    (void)f.cache.reclaim(program, {.main_kv_pages = 1});
    require(program.demoted.empty() && program.placement_failures == 0,
            "an unplaceable demotion was attempted");
    require(program.run_simulations > 0 && program.run_simulations <= 6 * (history + 1),
            "a blocked placement search did unbounded extent simulations");
}

// The retried openings are ranked by what each action does for the destination alone (#432): the
// one entry that joins the free hole into a page is the dearest, so the greedy order and the first
// openings in list order all dead-end before it (every cheaper opening's union with the joiner is
// refused by admission), yet it is tried first and the page is placed, however many decoys there are.
void test_placement_search_tries_the_joiner_first() {
    const auto run = [](std::size_t decoys) {
        Fixture f(100 * decoys + 100);
        auto& program    = f.program;
        program.run_unit = 100;
        std::vector<Handle> history;
        for (std::size_t i = 0; i < decoys; ++i) {
            // 50-byte extents with no free neighbour: releasing them never joins a run.
            history.push_back(program.add(tokens(400, 5000 + 100 * static_cast<std::uint32_t>(i)),
                                          {program.host_block_at(100 * i, 50)}));
        }
        const std::size_t joiner_at = 100 * decoys;
        program.base_free_runs      = {{joiner_at + 50, 50}};
        history.push_back(program.add(tokens(600, 9000), {program.host_block_at(joiner_at, 50)}));
        for (const auto handle : history) {
            program.contents[handle.index].device_state = false;
            program.contents[handle.index].main_pages   = 0;
            f.publish(handle);
        }
        const auto incoming = program.add(tokens(1000));
        program.contents[incoming.index].demotion_bytes  = 100;
        f.publish(incoming);
        program.contents[incoming.index].release_blocked = true;
        const auto progress = f.cache.reclaim(program, {.main_kv_pages = 1});
        return std::tuple{progress, program.demoted, program.placement_failures};
    };
    for (const std::size_t decoys : {3U, 6U, 12U}) {
        const auto [progress, demoted, failures] = run(decoys);
        require(progress == ninfer::runtime::ReclaimProgress::Changed && failures == 0 && !demoted.empty(),
                ("the joiner was not tried first among " + std::to_string(decoys) + " decoys").c_str());
    }
}

// The search still trades completeness for bounded cost, and this is the known miss: a page that
// only two adjacent entries open together, neither doing more alone than any decoy, each dearer
// than a decoy, so every search either opens with a decoy (whose union with both of the pair
// admission refuses) or opens with one of the pair and goes on with the cheaper decoy. The demotion is then reported blocked, which is
// safe: nothing is released or demoted, and the caller releases the incoming checkpoint instead.
void test_placement_search_cap_misses_safely() {
    const auto run = [](std::size_t decoys) {
        struct Result {
            ninfer::runtime::ReclaimProgress progress;
            std::vector<Handle> demoted;
            std::vector<Handle> released;
            std::size_t placement_failures;
        };
        Fixture f(100 * decoys + 100);
        auto& program    = f.program;
        program.run_unit = 100;
        std::vector<Handle> history;
        for (std::size_t i = 0; i < decoys; ++i) {
            history.push_back(program.add(tokens(400, 5000 + 100 * static_cast<std::uint32_t>(i)),
                                          {program.host_block_at(100 * i, 50)}));
        }
        const std::size_t pair_at = 100 * decoys;
        history.push_back(program.add(tokens(410, 9000), {program.host_block_at(pair_at, 50)}));
        history.push_back(program.add(tokens(410, 9500), {program.host_block_at(pair_at + 50, 50)}));
        for (const auto handle : history) {
            program.contents[handle.index].device_state = false;
            program.contents[handle.index].main_pages   = 0;
            f.publish(handle);
        }
        const auto incoming = program.add(tokens(1000));
        program.contents[incoming.index].demotion_bytes  = 100;
        f.publish(incoming);
        program.contents[incoming.index].release_blocked = true;
        const auto progress = f.cache.reclaim(program, {.main_kv_pages = 1});
        return Result{progress, program.demoted, program.released, program.placement_failures};
    };
    // Alone, the pair is found and the page is placed.
    const auto alone = run(0);
    require(alone.progress == ninfer::runtime::ReclaimProgress::Changed &&
                alone.placement_failures == 0 && !alone.demoted.empty(),
            "the pair alone did not place the page");
    // Beside cheaper decoys the placement is missed (an opening with one of the pair goes on with a
    // decoy), and reported blocked without side effects.
    const auto past = run(6);
    require(past.progress == ninfer::runtime::ReclaimProgress::Blocked && past.demoted.empty() &&
                past.released.empty() && past.placement_failures == 0,
            "a placement past the retry cap was not reported blocked safely");
}

void test_demotion_quotes_only_placeable_host_bytes() {
    // 32 bytes are free, but 16 of them are stranded in runs too short for the destination.
    Fixture f(64);
    (void)f.program.host_block(16, true);
    const auto incoming                               = f.program.add(tokens(1000));
    f.program.contents[incoming.index].demotion_bytes = 32;
    const auto donor = f.program.add(tokens(10, 5000), {f.program.host_block(16)});
    f.program.contents[donor.index].device_state = false;
    f.publish(incoming);
    f.publish(donor);
    f.program.host_fragment_bytes = 16;
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demoted == std::vector<Handle>{incoming} &&
                f.program.released == std::vector<Handle>{donor} &&
                f.program.placement_failures == 0,
            "a demotion counted free bytes it could not place instead of displacing Host history");

    // 48 bytes free, 32 of them stranded, and no Host history to displace: the demotion is not
    // attempted, pass after pass (#402).
    Fixture stuck(64);
    (void)stuck.program.host_block(16, true);
    const auto source = stuck.program.add(tokens(1000));
    stuck.program.contents[source.index].demotion_bytes = 32;
    stuck.publish(source);
    stuck.program.contents[source.index].release_blocked = true;
    stuck.program.host_fragment_bytes                    = 32;
    for (int pass = 0; pass < 3; ++pass) {
        require(stuck.cache.reclaim(stuck.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Blocked,
                "an unplaceable demotion reported progress");
    }
    require(stuck.program.placement_failures == 0 && stuck.program.contents[source.index].alive,
            "an unplaceable demotion was attempted on every reclaim pass");
}

// A Host state image takes one contiguous run (#304). Free Host bytes can all sit in runs shorter
// than an image while the quote's placeable bytes are 0, so the demotion must displace Host
// history. Releasing scattered KV pages frees enough bytes but no run, and the image still fails
// to place; only a whole released image leaves a run another image fits, even when KV history
// ranks first.
void test_state_demotion_releases_a_whole_image_when_no_run_fits() {
    Fixture f(64);
    f.program.image_bytes = 16;
    const auto kv =
        f.program.add(tokens(4, 6000), {f.program.host_block(8), f.program.host_block(8)});
    const auto image = f.program.add(tokens(8, 7000), {f.program.host_block(16, false, true)});
    for (const auto handle : {kv, image}) {
        f.program.contents[handle.index].device_state = false;
        f.program.contents[handle.index].main_pages   = 0;
        f.publish(handle);
    }
    const auto live                               = f.program.add(tokens(1000));
    f.program.contents[live.index].demotion_bytes = 16;
    f.publish(live);
    const auto usage = f.program.physical_usage();
    require(usage.capacity.host_bytes - usage.occupied.host_bytes >= 16 &&
                f.program.free_image_runs() == 0,
            "fixture must have free bytes but no run for an image");
    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                f.program.demoted == std::vector<Handle>{live} &&
                f.program.released == std::vector<Handle>{image} &&
                f.program.contents[kv.index].alive && f.program.placement_failures == 0,
            "a state demotion released scattered KV bytes that leave no run for its image");

    // With a free image run the demotion displaces nothing, as before.
    Fixture fits(64);
    fits.program.image_bytes = 16;
    fits.program.image_runs  = 1;
    const auto resident =
        fits.program.add(tokens(8, 7000), {fits.program.host_block(16, false, true)});
    fits.program.contents[resident.index].device_state = false;
    fits.program.contents[resident.index].main_pages   = 0;
    fits.publish(resident);
    const auto incoming                                  = fits.program.add(tokens(1000));
    fits.program.contents[incoming.index].demotion_bytes = 16;
    fits.publish(incoming);
    require(fits.cache.reclaim(fits.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                fits.program.demoted == std::vector<Handle>{incoming} &&
                fits.program.released.empty() && fits.program.placement_failures == 0,
            "a state demotion with a free image run displaced Host history");
}

// #731: a capture whose Device state pool is full places its state image on the Host tier. Free
// bytes there cover the image but no run fits it (scattered KV pages), so the victim search must
// judge by the runs a release leaves, not by free bytes. Counting bytes returned no victims, and
// every later capture of the conversation was skipped.
void test_capture_image_displaces_history_when_no_run_fits() {
    const auto places = [](const Program& program, std::span<const Handle> victims) {
        return ninfer::runtime::host_places(program.host_free_runs_after_release(victims), 16, 16, true);
    };
    // Host (64 bytes): [0,8) KV, [8,16) free, [16,24) KV, [24,32) free, [32,48) a state image,
    // [48,64) an external resident. 16 bytes are free, in two runs of 8.
    Fixture f(64);
    f.program.run_unit       = 16;
    f.program.base_free_runs = {{8, 8}, {24, 8}};
    (void)f.program.host_block(16, true);
    const auto kv = f.program.add(tokens(4, 6000),
                                  {f.program.host_block_at(0, 8), f.program.host_block_at(16, 8)});
    const auto image = f.program.add(tokens(8, 7000), {f.program.host_block_at(32, 16)});
    for (const auto handle : {kv, image}) {
        f.program.contents[handle.index].device_state = false;
        f.program.contents[handle.index].main_pages   = 0;
        f.publish(handle);
    }
    const auto usage = f.program.physical_usage();
    require(usage.capacity.host_bytes - usage.occupied.host_bytes == 16 &&
                !places(f.program, {}) && f.program.host_placeable() == 0,
            "fixture must have free bytes but no run for an image");
    const Base base{.tokens = tokens(1000)};
    const auto admission = f.cache.capture_admission(f.program, 0, base, 1000);
    auto cursor          = f.cache.begin_reclaim(f.program, admission);
    // What prepare_semantic_capture asked before: the free bytes cover the image, so no victims.
    const auto by_bytes = f.cache.host_victims(f.program, 16, std::nullopt, {}, {}, admission, &cursor);
    require(by_bytes && by_bytes->empty(), "fixture no longer shows the byte-count search's miss");
    const auto victims = f.cache.capture_host_victims(f.program, 16, 0, cursor);
    require(victims && !victims->empty() && places(f.program, *victims),
            "a capture's image search left no run for its image");

    // With a free run that holds the image the capture displaces nothing.
    Fixture fits(64);
    fits.program.run_unit       = 16;
    fits.program.base_free_runs = {{48, 16}};
    (void)fits.program.host_block(16, true);
    const auto resident = fits.program.add(tokens(8, 7000), {fits.program.host_block_at(0, 32)});
    fits.program.contents[resident.index].device_state = false;
    fits.program.contents[resident.index].main_pages   = 0;
    fits.publish(resident);
    const auto fits_admission = fits.cache.capture_admission(fits.program, 0, base, 1000);
    auto fits_cursor          = fits.cache.begin_reclaim(fits.program, fits_admission);
    const auto none = fits.cache.capture_host_victims(fits.program, 16, 16, fits_cursor);
    require(none && none->empty(), "a capture with a free image run displaced Host history");
}

void test_failed_demotion_releases_superseded_history_before_the_live_branch() {
    // Host: the abandoned endpoint and two external 16-byte residents; 16 bytes stay free.
    Fixture f(64);
    (void)f.program.host_block(16, true);
    (void)f.program.host_block(16, true);
    const auto shared                             = f.program.add(tokens(16));
    f.program.contents[shared.index].device_state = false;
    f.publish(shared);
    const Base first{.tokens = tokens(400)};
    const auto owner = f.begin(first, shared);
    const auto early = f.program.add(tokens(400), {}, Role::Continuation);
    f.cache.publish(f.program, owner, early);
    f.cache.finish(f.program, owner, first, f.next_order);
    const Base append{.tokens = tokens(800)};
    require(f.begin(append, early) == owner, "fixture append did not continue the dialogue");
    // Superseded history with no Host bytes precedes the Host-resident endpoint in reclaim order.
    const auto replay = f.program.add(tokens(300), {}, Role::InputReplay);
    f.program.contents[replay.index].device_state = false;
    f.cache.publish(f.program, owner, replay);
    const auto abandoned =
        f.program.add(tokens(800), {f.program.host_block(16)}, Role::Continuation);
    f.program.contents[abandoned.index].device_state = false;
    f.cache.publish(f.program, owner, abandoned);
    f.cache.finish(f.program, owner, append, f.next_order);

    const Base edit{.tokens = concat(tokens(600), tokens(50, 9000))};
    const auto live = f.begin(edit, shared);
    // The live endpoint is Device-only; its Host destination fails although the bytes fit.
    const auto endpoint = f.program.add(edit.tokens, {}, Role::Continuation);
    f.program.contents[endpoint.index].demotion_bytes   = 16;
    f.program.contents[endpoint.index].demotion_blocked = true;
    f.cache.publish(f.program, live, endpoint);
    f.cache.finish(f.program, live, edit, f.next_order);

    require(f.cache.reclaim(f.program, {.state_slots = 1}) ==
                    ninfer::runtime::ReclaimProgress::Changed &&
                !f.program.valid_checkpoint(abandoned) && f.program.valid_checkpoint(endpoint),
            "a failed demotion deleted the live branch while superseded Host history remained");
    require(f.program.valid_checkpoint(replay),
            "the failed-demotion fallback erased superseded history with no Host bytes");
}

void test_delayed_older_rewrite_does_not_supersede_a_newer_owner() {
    Fixture f(48);
    const auto shared = f.program.add(tokens(16));
    f.publish(shared);
    const Base first{.tokens = tokens(800)};
    const auto owner = f.begin(first, shared);
    const auto point = f.program.add(tokens(800), {}, Role::Continuation);
    f.cache.publish(f.program, owner, point);
    f.cache.finish(f.program, owner, first, f.next_order + 10);
    require(f.begin(Base{.tokens = tokens(900)}, point) == owner && f.cache.retention(owner).reused,
            "fixture append did not prove the dialogue");
    const auto deeper = f.program.add(tokens(900), {}, Role::Continuation);
    f.cache.publish(f.program, owner, deeper);
    f.cache.finish(f.program, owner, Base{.tokens = tokens(900)}, f.next_order + 10);

    // A request that began before the owner's publication rewrites the same dialogue.
    const Base edit{.tokens = concat(tokens(600), tokens(50, 9000))};
    const auto older = f.cache.adopt(f.program, f.source(edit, shared), edit, 1);
    require(older != owner && f.cache.retention(owner).reused,
            "an older request superseded a newer published owner");
}

// A full Host tier of `residents` checkpoints, each holding one block, and `demotable` Device-only
// checkpoints that a state-slot shortage would demote into it. Every demotion plan then needs Host
// victims, which is what the saturated hosted workload does on every reclaim.
struct ScaleOutcome {
    ninfer::runtime::ReclaimProgress progress;
    std::vector<Handle> released;
    std::vector<Handle> demoted;
    std::uint64_t host_bytes_released_calls = 0;
    std::uint64_t recovery_loss_calls       = 0;
    double seconds                          = 0.0;
};

ScaleOutcome run_scale(std::size_t residents, std::size_t demotable, bool memoize) {
    constexpr std::size_t block = 16;
    Fixture f(residents * block + 8);
    f.cache.set_candidate_memo(memoize);
    f.cache.set_reclaim_pricing_work_cap(UINT64_MAX / 8); // price every plan: this measures the memo
    std::uint32_t next_token = 1;
    for (std::size_t i = 0; i < residents; ++i) {
        const auto key = tokens(6 + static_cast<std::uint32_t>(i % 5), next_token);
        next_token += 40;
        f.publish(f.program.add(key, {f.program.host_block(block)}));
    }
    for (std::size_t j = 0; j < demotable; ++j) {
        const auto key = tokens(6 + static_cast<std::uint32_t>(j % 5), next_token);
        next_token += 40;
        const auto handle = f.program.add(key);
        f.program.contents[handle.index].demotion_bytes = block;
        f.publish(handle);
    }
    f.program.host_bytes_released_calls = 0;
    f.program.recovery_loss_calls       = 0;
    const auto begin    = std::chrono::steady_clock::now();
    const auto progress = f.cache.reclaim(f.program, {.state_slots = 1});
    const auto end      = std::chrono::steady_clock::now();
    return {progress,
            f.program.released,
            f.program.demoted,
            f.program.host_bytes_released_calls,
            f.program.recovery_loss_calls,
            std::chrono::duration<double>(end - begin).count()};
}

// Victim selection used to redo every candidate's work for every demotion plan, so a reclaim cost
// about plans x candidates Program calls (1.4 s at 160 checkpoints and 32 plans here, and seconds on
// the real engine with a full Host tier). The memo must make the same decisions with fewer calls.
void test_candidate_memo_cuts_victim_selection_work() {
    for (const auto [residents, demotable] : {std::pair{40, 8}, std::pair{80, 16}, std::pair{160, 32}}) {
        const auto plain = run_scale(residents, demotable, false);
        const auto memo  = run_scale(residents, demotable, true);
        require(plain.progress == memo.progress && plain.released == memo.released &&
                    plain.demoted == memo.demoted,
                "the candidate memo changed the outcome of a full-Host reclaim");
        require(memo.host_bytes_released_calls < plain.host_bytes_released_calls &&
                    memo.recovery_loss_calls < plain.recovery_loss_calls,
                "the candidate memo saved no Program calls");
        if (residents == 160) {
            // Measured 16,544 -> 11,584 and 10,457 -> 5,497. The rest is the per-plan Program
            // inventory (plan_releases), which this change leaves alone.
            require(memo.host_bytes_released_calls * 4 <= plain.host_bytes_released_calls * 3,
                    "the memo no longer cuts Host-release queries by a quarter at 160 checkpoints");
            require(memo.recovery_loss_calls * 5 <= plain.recovery_loss_calls * 3,
                    "the memo no longer cuts recovery-loss queries by two fifths at 160 checkpoints");
        }
    }
}

// A saturated, fragmented Host tier at the size of the hosted workload: `residents` cached entries
// each hold one small block, 100 bytes apart with a free hole between neighbours, and `demotable`
// device checkpoints each need a destination run of 250 bytes. No single release frees such a run,
// so the placement search keeps adding victims and the greedy loop runs for most of the entries.
// This is the shape that pegged the Engine thread at one core with the GPU idle (a reclaim that
// took seconds, repeated for every request): the work one reclaim does must stay linear-ish in the
// number of entries, not grow with entries x plans x search rounds.
struct SaturatedOutcome {
    ninfer::runtime::ReclaimProgress progress;
    std::uint64_t run_simulations;
    std::uint64_t host_bytes_released_calls;
    std::uint64_t recovery_loss_calls;
    double seconds;
    std::uint64_t host_release_plans;
};

SaturatedOutcome run_saturated_fragmented(std::size_t residents, std::size_t demotable) {
    Fixture f(residents * 100 + 100);
    auto& program    = f.program;
    program.run_unit = 250;
    std::uint32_t next_token = 1;
    for (std::size_t i = 0; i < residents; ++i) {
        // Distinct keys of varied length so the entries rank differently from their position.
        const auto key = tokens(6 + static_cast<std::uint32_t>((i * 7) % 11), next_token);
        next_token += 40;
        const auto handle = program.add(key, {program.host_block_at(100 * i + 25, 50)});
        program.contents[handle.index].device_state = false;
        program.contents[handle.index].main_pages   = 0;
        f.publish(handle);
    }
    for (std::size_t j = 0; j < demotable; ++j) {
        const auto key = tokens(6 + static_cast<std::uint32_t>(j % 5), next_token);
        next_token += 40;
        const auto handle = program.add(key);
        program.contents[handle.index].demotion_bytes = 250;
        f.publish(handle);
    }
    program.run_simulations             = 0;
    program.host_bytes_released_calls   = 0;
    program.recovery_loss_calls         = 0;
    program.host_release_plans          = 0;
    const auto begin    = std::chrono::steady_clock::now();
    const auto progress = f.cache.reclaim(program, {.state_slots = 1});
    const auto end      = std::chrono::steady_clock::now();
    return {progress, program.run_simulations, program.host_bytes_released_calls,
            program.recovery_loss_calls, std::chrono::duration<double>(end - begin).count(),
            program.host_release_plans};
}

void test_saturated_host_reclaim_work_stays_bounded() {
    SaturatedOutcome previous{};
    for (const auto [residents, demotable] : {std::pair{65, 8}, std::pair{130, 16}, std::pair{260, 32}}) {
        const auto out = run_saturated_fragmented(residents, demotable);
        std::cout << "saturated reclaim " << residents << " entries / " << demotable
                  << " plans: sims=" << out.run_simulations
                  << " host_bytes_released=" << out.host_bytes_released_calls
                  << " recovery_loss=" << out.recovery_loss_calls
                  << " host_release_plans=" << out.host_release_plans << " seconds=" << out.seconds
                  << std::endl;
        require(out.progress != ninfer::runtime::ReclaimProgress::Blocked,
                "a saturated reclaim made no progress");
        // Every demotion's Host victim search used to ask the Program for its own release plan
        // over the whole cursor (about 0.7 ms each at 150 entries on the real engine, five or so
        // per step). One plan now serves the whole step.
        require(out.host_release_plans == 1,
                "a reclaim step asked the Program for more than one Host release plan");
        if (residents == 260) {
            // Measured 18,701 and 23,761 before the pricing cap (kMaxReclaimPricingWork): one step
            // then took seconds on the real engine and held every lane still.
            require(out.host_bytes_released_calls <= 8000 && out.recovery_loss_calls <= 8000,
                    "a saturated reclaim step priced more than its work cap allows");
            // Doubling the cache must not more than double (let alone square) the work of one
            // step. With one release plan per step the remaining work is linear in the entries
            // (1,621 calls at 260 against 809 at 130), so allow a linear term's rounding.
            require(out.host_bytes_released_calls * 20 <= 41 * previous.host_bytes_released_calls &&
                        out.recovery_loss_calls * 20 <= 41 * previous.recovery_loss_calls,
                    "a reclaim step's work grows with the cache instead of staying capped");
        }
        previous = out;
    }
}

// The same saturated tier holding whole dialogues, as a hosted server's does: each published its
// input point and the public entry at the end of its prompt (#769). Every priced union asks which of
// those entries a later input point has passed. Working that out per union read 52,875 checkpoint
// keys in one step at 96 dialogues (v0.26.0; 304 before it), four times as many for twice the
// dialogues, none of it counted by the pricing cap.
std::uint64_t saturated_dialogue_key_reads(std::size_t dialogues) {
    Fixture f(std::size_t{1} << 30U);
    auto& program          = f.program;
    program.run_unit       = 250;
    program.state_capacity = 4096;
    std::uint32_t next_token = 1;
    std::size_t placed       = 0;
    const auto on_host = [&](Key key, std::size_t block, Role role) {
        const auto handle = program.add(std::move(key), {block}, role);
        program.contents[handle.index].device_state = false;
        program.contents[handle.index].main_pages   = 0;
        return handle;
    };
    const auto block = [&] { return program.host_block_at(100 * placed++ + 25, 50); };
    for (std::size_t d = 0; d < dialogues; ++d) {
        const auto prompt = tokens(6 + static_cast<std::uint32_t>((d * 7) % 11), next_token);
        const auto turn   = concat(prompt, tokens(1, next_token + 30));
        next_token += 40;
        const Base base{.tokens = turn, .advice = {.session_key = d + 1}};
        const auto owner = f.begin(base);
        const auto state = block();
        f.cache.publish(program, owner, on_host(prompt, state, Role::InputReplay));
        f.cache.publish(program, owner, on_host(prompt, state, Role::SharedPrefix));
        f.cache.publish(program, owner, on_host(turn, block(), Role::Continuation));
        f.cache.finish(program, owner, base, f.next_order);
    }
    for (std::uint32_t j = 0; j < 16; ++j) {
        const auto handle = program.add(tokens(6 + j % 5, next_token));
        next_token += 40;
        program.contents[handle.index].demotion_bytes = 250;
        f.publish(handle);
    }
    program.host_capacity        = 100 * placed + 100;
    program.checkpoint_key_calls = 0;
    require(f.cache.reclaim(program, {.state_slots = 1}) != ninfer::runtime::ReclaimProgress::Blocked,
            "a reclaim over a tier of dialogues made no progress");
    return program.checkpoint_key_calls;
}

void test_prompt_entries_are_looked_up_once_a_step() {
    for (const std::size_t dialogues : {24, 48, 96}) {
        const auto reads = saturated_dialogue_key_reads(dialogues);
        std::cout << "saturated dialogues " << dialogues << ": checkpoint keys read=" << reads << std::endl;
        // One pass over the entries and input points (half of the pairs can match), and the rest of
        // the step's own reads.
        require(reads <= dialogues * dialogues, "a reclaim step looked its prompt entries up for every priced union");
    }
}

// A Host tier full of `residents` tiny, nearly worthless entries (one or two tokens of history
// each, ten bytes) and `demotable` long device checkpoints (about 2,000 tokens) that need `bytes`
// of Host each: preserving one is worth evicting bytes / 10 of the tiny entries. The greedy victim
// search adds one victim per round and every round prices each remaining entry; at 260 entries
// and 1,500 bytes a single demotion's search prices about 28,000 unions on its own, before any
// other plan is looked at. `cheap_first` makes the first plan priced a long checkpoint that needs
// only one entry's worth of Host bytes.
struct DeepSearchOutcome {
    ninfer::runtime::ReclaimProgress progress;
    std::uint64_t host_bytes_released_calls;
    std::vector<Handle> demoted;
    std::vector<Handle> released;
    std::optional<Handle> cheap;
};

DeepSearchOutcome run_deep_host_search(std::size_t residents, std::size_t demotable,
                                       std::size_t bytes, bool cheap_first,
                                       bool releases_blocked, bool proven = false,
                                       std::uint64_t token_ns = 1) {
    Fixture f(residents * 10, token_ns);
    auto& program            = f.program;
    std::uint32_t next_token = 1;
    for (std::size_t i = 0; i < residents; ++i) {
        const auto key = tokens(1 + static_cast<std::uint32_t>(i % 2), next_token);
        next_token += 40;
        const auto handle = program.add(key, {program.host_block(10)});
        program.contents[handle.index].device_state = false;
        program.contents[handle.index].main_pages   = 0;
        f.publish(handle);
    }
    std::optional<Handle> cheap;
    for (std::size_t j = 0; j < demotable; ++j) {
        const auto key = tokens(2000 + static_cast<std::uint32_t>(j), next_token);
        next_token += 4000;
        const auto handle = program.add(key, {}, proven ? Role::Continuation : Role::SharedPrefix);
        const bool is_cheap = cheap_first && j == 0; // plans are priced in publication order
        program.contents[handle.index].demotion_bytes  = is_cheap ? 10 : bytes;
        program.contents[handle.index].release_blocked = releases_blocked;
        if (is_cheap) { cheap = handle; }
        f.publish(handle);
        if (proven) {
            // A later turn resumes from the checkpoint: the session has proven its reuse.
            const Base base{.tokens = program.contents[handle.index].tokens};
            const auto token = f.begin(base, handle, {&handle, 1});
            f.cache.finish(program, token, base, f.next_order);
            require(f.cache.retention(token).reused, "fixture checkpoint did not prove its reuse");
        }
    }
    program.host_bytes_released_calls = 0;
    const auto progress = f.cache.reclaim(program, {.state_slots = 1});
    return {progress, program.host_bytes_released_calls, program.demoted, program.released, cheap};
}

// The pricing cap holds inside one Host victim search, not only between plans: once a step has an
// action, a plan whose search would run long is left for the next step part way through.
void test_reclaim_pricing_cap_stops_a_long_search_once_an_action_is_found() {
    const auto out = run_deep_host_search(260, 8, 1500, true, false);
    std::cout << "deep search after an action: host_bytes_released="
              << out.host_bytes_released_calls << std::endl;
    require(out.progress != ninfer::runtime::ReclaimProgress::Blocked,
            "a reclaim with a cheap demotion in hand made no progress");
    require(out.demoted.size() == 1 && out.demoted.front() == *out.cheap,
            "the cheap demotion found before the cap was not the one taken");
    // Measured 2,613. The cap checked only between plans let the next plan's search run to its end
    // (about 28,000 unions, 193,642 calls with every plan priced).
    require(out.host_bytes_released_calls <= 4000,
            "a Host victim search ran past the pricing cap with an action already in hand");
}

// With no action yet a search runs to four times the cap and then stops; the step falls back on
// releasing a checkpoint rather than holding the Engine thread for the whole search.
void test_reclaim_pricing_cap_bounds_the_first_search() {
    const auto out = run_deep_host_search(260, 8, 1500, false, false);
    std::cout << "deep first search: host_bytes_released=" << out.host_bytes_released_calls
              << std::endl;
    require(out.progress == ninfer::runtime::ReclaimProgress::Changed,
            "a capped reclaim with releases available made no progress");
    require(out.demoted.empty() && out.released.size() == 1,
            "a reclaim whose demotion searches ran past the cap did not fall back on a release");
    // Measured 4,891; 55,948 when the first plan's search (and its revalidation) ran to its end.
    require(out.host_bytes_released_calls <= 6500,
            "the first Host victim search of a reclaim step ran past four times the pricing cap");
}

// #648: the same capped first search, but the long checkpoints are proven sessions (a later turn
// resumed from each). Releasing one deletes history a session switch will recompute (60-85 s at
// 108K-127K tokens on an RTX 3090), so before releasing it the step prices that checkpoint's own
// demotion again, with a budget scaled to the prefill the release would cost
// (kRepricingPrefillNsPerUnion). At 400 us a token (Qwen3.8-27B prefill on the RTX 3090) a
// checkpoint of about 2,000 tokens is worth 0.8 s, about 6,700 more priced unions. At 200 bytes its
// demotion needs 20 of the tiny entries, a search past the step's budget but within that one, so
// the session stays on Host. History as cheap to recompute as 1 ns a token buys no repricing, and a
// demotion that needs 150 victims (about 28,000 unions) gives way to the release within the bound.
void test_reclaim_pricing_cap_reprices_before_releasing_proven_history() {
    constexpr std::uint64_t kQwen27bTokenNs = 400'000;
    const auto unproven = run_deep_host_search(260, 8, 200, false, false, false, kQwen27bTokenNs);
    require(unproven.demoted.empty() && unproven.released.size() == 1,
            "fixture: the capped step should release unproven history at 200 bytes");
    const auto kept = run_deep_host_search(260, 8, 200, false, false, true, kQwen27bTokenNs);
    std::cout << "deep first search, proven sessions, 20 victims: host_bytes_released="
              << kept.host_bytes_released_calls << std::endl;
    require(kept.progress != ninfer::runtime::ReclaimProgress::Blocked,
            "a reclaim of proven sessions made no progress");
    require(kept.demoted.size() == 1,
            "the pricing cap released a proven session instead of pricing the demotion that keeps it");
    const auto cheap = run_deep_host_search(260, 8, 200, false, false, true, 1);
    std::cout << "deep first search, proven but cheap history: host_bytes_released="
              << cheap.host_bytes_released_calls << std::endl;
    // test_reclaim_pricing_cap_bounds_the_first_search's bound: the step's own pricing only.
    require(cheap.demoted.empty() && cheap.released.size() == 1 &&
                cheap.host_bytes_released_calls <= 6500,
            "history too cheap to recompute was repriced before its release");
    const auto large = run_deep_host_search(260, 8, 1500, false, false, true, kQwen27bTokenNs);
    std::cout << "deep first search, proven sessions, 150 victims: host_bytes_released="
              << large.host_bytes_released_calls << std::endl;
    require(large.progress == ninfer::runtime::ReclaimProgress::Changed && large.demoted.empty() &&
                large.released.size() == 1,
            "a demotion past the repricing budget did not give way to the release");
    // The step's own pricing plus one repricing of at most about 6,700 unions.
    require(large.host_bytes_released_calls <= 6500 + 7000,
            "repricing a proven release ran past its budget");
}

// The cap never turns progress into Blocked: when the bounded pricing finds nothing to do (here no
// checkpoint may be released, and the only demotion's search, about 5,000 unions, is cut at four
// times the cap), the step prices again in full and takes the demotion the uncapped search finds.
void test_reclaim_pricing_cap_never_costs_progress() {
    const auto out = run_deep_host_search(100, 1, 900, false, true);
    require(out.progress != ninfer::runtime::ReclaimProgress::Blocked,
            "the pricing cap reported Blocked although a full search finds a demotion");
    require(out.demoted.size() == 1, "the full pricing pass did not take the demotion it found");
    require(out.released.size() == 90,
            "the full pricing pass did not evict the victims its demotion needs");
}

// What a randomized scenario decided: every reclaim's outcome and the Host victims it would pick.
struct Decisions {
    std::vector<int> progress;
    std::vector<Handle> released;
    std::vector<Handle> demoted;
    std::vector<std::vector<Handle>> submissions;
    std::vector<std::optional<std::vector<Handle>>> victims;
    friend bool operator==(const Decisions&, const Decisions&) = default;
};

// A reproducible random cache: contents that share prefixes and Host blocks (aliases), some not
// evictable, some Device-only and demotable, some hot from reuse. `seed` fixes everything. With
// `images`, a third of the blocks are 16-byte Host state images that take one run each, so state
// demotions are priced by whole images (the candidate memo's `state_bytes`).
Decisions decide(std::uint32_t seed, bool memoize, bool images = false) {
    std::mt19937 rng(seed);
    const auto pick = [&](std::uint32_t low, std::uint32_t high) {
        return std::uniform_int_distribution<std::uint32_t>(low, high)(rng);
    };
    struct Spec {
        Key key;
        Role role;
        std::optional<std::size_t> block; // an index into the shared block list
        bool device_state;
        std::optional<std::size_t> demotion_bytes;
        bool evictable;
        bool hot;
    };
    const std::size_t count = pick(6, 36);
    std::vector<std::size_t> block_bytes;
    std::vector<Spec> specs;
    constexpr std::array roles{Role::InputReplay, Role::LongAnchor, Role::SharedPrefix,
                               Role::Continuation};
    for (std::size_t i = 0; i < count; ++i) {
        Spec spec{.key          = tokens(pick(3, 20), 1 + pick(0, 4) * 100),
                  .role         = roles[pick(0, 3)],
                  .device_state = pick(0, 2) != 0,
                  .evictable    = pick(0, 19) != 0,
                  .hot          = pick(0, 4) == 0};
        if (pick(0, 9) < 7) {
            if (!block_bytes.empty() && pick(0, 4) == 0) {
                spec.block = pick(0, static_cast<std::uint32_t>(block_bytes.size() - 1)); // alias
            } else {
                block_bytes.push_back(images && pick(0, 2) == 0 ? 16 : pick(8, 40));
                spec.block = block_bytes.size() - 1;
            }
        }
        if (pick(0, 9) < 4) { spec.demotion_bytes = images ? 16 : pick(8, 40); }
        specs.push_back(std::move(spec));
    }
    std::size_t total = 0;
    for (const auto bytes : block_bytes) { total += bytes; }
    const std::size_t slack = pick(0, 24);
    Fixture f(total + slack);
    f.cache.set_candidate_memo(memoize);
    if (images) {
        f.program.image_bytes = 16;
        f.program.image_runs  = pick(0, 1);
    }
    std::vector<std::size_t> block_ids;
    for (const auto bytes : block_bytes) {
        block_ids.push_back(f.program.host_block(bytes, false, images && bytes == 16));
    }
    std::vector<Handle> handles;
    for (const auto& spec : specs) {
        std::vector<std::size_t> blocks;
        if (spec.block) { blocks.push_back(block_ids[*spec.block]); }
        const auto handle = f.program.add(spec.key, blocks, spec.role);
        auto& content = f.program.contents[handle.index];
        content.device_state    = spec.device_state;
        content.evictable       = spec.evictable;
        content.demotion_bytes  = spec.demotion_bytes;
        handles.push_back(handle);
        f.publish(handle);
    }
    for (std::size_t i = 0; i < handles.size(); ++i) {
        if (!specs[i].hot || specs[i].role != Role::SharedPrefix) { continue; }
        try {
            f.use_shared(handles[i]);
        } catch (const std::exception&) { // the fixture refused this reuse; both modes see the same
        }
    }

    Decisions out;
    const auto record = [&](Usage shortage) {
        try {
            out.progress.push_back(static_cast<int>(f.cache.reclaim(f.program, shortage)));
        } catch (const std::exception&) {
            out.progress.push_back(-1); // an invalid scenario is an outcome too: both modes must agree
        }
    };
    record({.state_slots = 1});
    record({.main_kv_pages = pick(1, 4)});
    record({.host_bytes = total / 3 + 1});
    record({.state_slots = 1});
    out.released    = f.program.released;
    out.demoted     = f.program.demoted;
    out.submissions = f.program.demotion_submissions;
    for (const std::size_t bytes : {std::size_t{1}, total / 4 + 1, total / 2 + 1, total + slack}) {
        std::optional<Handle> incoming;
        for (const auto handle : handles) {
            if (f.program.valid_checkpoint(handle)) {
                incoming = handle;
                break;
            }
        }
        out.victims.push_back(f.cache.host_victims(f.program, bytes, incoming));
    }
    // Optional captures: a new request on one of the cached lines asks for room for its own
    // checkpoint, priced against the gain it would bring (base_recovery_gain).
    for (const std::size_t bytes : {std::size_t{1}, total / 4 + 1, total / 2 + 1}) {
        const Base base{.tokens = tokens(pick(3, 25), 1 + pick(0, 4) * 100)};
        try {
            const auto owner     = f.begin(base);
            const auto admission = f.cache.capture_admission(
                f.program, owner, base, static_cast<std::uint32_t>(base.tokens.size()));
            auto cursor = f.cache.begin_reclaim(f.program, admission);
            out.victims.push_back(f.cache.host_victims(f.program, bytes, std::nullopt, {}, {},
                                                       admission, &cursor));
            f.cache.abandon(f.program, owner);
        } catch (const std::exception&) {
            out.victims.push_back(std::vector<Handle>{Handle{UINT32_MAX}});
        }
    }
    return out;
}

void test_candidate_memo_changes_no_decision() {
    std::size_t reclaimed = 0, demoted = 0, with_victims = 0, image_victims = 0,
                capture_victims = 0;
    for (std::uint32_t seed = 1; seed <= 900; ++seed) {
        const bool images = seed > 600; // the last 300 price state demotions by whole images
        const auto plain  = decide(seed, false, images);
        const auto memo   = decide(seed, true, images);
        if (!(plain == memo)) {
            std::cerr << "decisions differ for seed " << seed << '\n';
            throw std::runtime_error("the candidate memo changed a cache decision");
        }
        reclaimed += plain.released.size();
        demoted += plain.demoted.size();
        for (std::size_t i = 0; i < plain.victims.size(); ++i) {
            const auto& victims = plain.victims[i];
            with_victims += victims && !victims->empty();
            image_victims += images && victims && !victims->empty();
            capture_victims += i >= 4 && victims && !victims->empty() &&
                               (*victims)[0].index != UINT32_MAX;
        }
    }
    // The comparison is only worth anything if the scenarios actually exercise the code.
    std::cout << "memo equivalence: 900 seeds, " << reclaimed << " releases, " << demoted
              << " demotions, " << with_victims << " non-empty victim sets (" << capture_victims
              << " for captures)\n";
    require(reclaimed > 200 && demoted > 100 && with_victims > 100 && image_victims > 20 &&
                capture_victims > 50,
            "randomized scenarios did not exercise release, demotion and Host victims");
}

} // namespace

Key run(std::uint32_t first, std::uint32_t count) {
    Key key(count);
    for (std::uint32_t i = 0; i < count; ++i) { key[i] = first + i; }
    return key;
}

// A continuation the durable store holds costs its read back, not its recomputation: with equal
// recovery tokens it is evicted before one the store does not hold, even when that one is older.
void test_stored_continuation_is_priced_as_a_disk_restore() {
    // 1 ms per prefill token: 100 tokens cost 100 ms against a ~5 ms read of a small image.
    const auto evicts_newer = [](bool newer_stored) {
        Fixture f(48, 1'000'000);
        const auto older =
            f.program.add(run(1, 100), {f.program.host_block(16)}, Role::Continuation);
        const auto newer =
            f.program.add(run(201, 100), {f.program.host_block(16)}, Role::Continuation);
        f.publish(older);
        const auto newer_owner = f.publish(newer);
        if (newer_stored) {
            f.cache.set_durability(
                {.stored_bytes = [=](Fixture::Token token) -> std::optional<std::uint64_t> {
                    if (token == newer_owner) { return 16; }
                    return std::nullopt;
                }});
        }
        const auto victims = f.cache.host_victims(f.program, 32, std::nullopt);
        require(victims && victims->size() == 1, "one 16-byte victim frees the shortage");
        return victims->front() == newer;
    };
    require(!evicts_newer(false), "without a store the older continuation is evicted first");
    require(evicts_newer(true), "a stored continuation was priced as a full recomputation");
}

// An agent loop on a Program that copies its endpoint into the Host tier (Flash-Next): the loop
// resumes from its own checkpoint at the loop's start, and the endpoint past it needs more Host
// than any one cached conversation frees. Conversations restored from the store fill the tier.
// The endpoint's write (Engine::make_endpoint_room) evicts restored ones for it, keeps the loop's
// own checkpoint, and an endpoint that recovers little still cannot displace them.
void test_agent_loop_endpoint_evicts_stored_history() {
    struct Outcome {
        std::optional<std::vector<Handle>> victims;
        std::vector<Handle> restored;
        Handle anchor;
    };
    const auto endpoint_victims = [](std::uint32_t endpoint_tokens, bool stored) {
        Fixture f(100, 1'000'000); // 1 ms per prefill token
        Outcome out;
        std::vector<Fixture::Token> restored_owners;
        for (std::uint32_t i = 0; i < 3; ++i) {
            const auto handle = f.program.add(run(10'000 + i * 1'000, 900),
                                              {f.program.host_block(30)}, Role::Continuation);
            out.restored.push_back(handle);
            restored_owners.push_back(f.cache.adopt_restored(f.program, {&handle, 1}, std::nullopt));
        }
        if (stored) {
            f.cache.set_durability(
                {.stored_bytes = [=](Fixture::Token token) -> std::optional<std::uint64_t> {
                    if (std::find(restored_owners.begin(), restored_owners.end(), token) !=
                        restored_owners.end()) {
                        return 30;
                    }
                    return std::nullopt;
                }});
        }
        // The loop's recovery point: its first turn published it at 120 tokens.
        out.anchor = f.program.add(run(1, 120), {f.program.host_block(10)}, Role::InputReplay);
        const auto owner = f.publish(out.anchor);
        // The next turn resumes from it, so the dialogue has proven its reuse.
        const Base turn{.tokens = run(1, 1'100)};
        require(f.begin(turn, out.anchor) == owner && f.cache.retention(owner).reused,
                "fixture: the loop's turn did not adopt its own checkpoint");
        const auto admission = f.cache.capture_admission(f.program, owner, turn, endpoint_tokens);
        auto decision        = f.cache.begin_reclaim(f.program, admission);
        out.victims = f.cache.host_victims(f.program, 60, std::nullopt, {}, {}, admission, &decision);
        return out;
    };
    const auto loop = endpoint_victims(1'150, true);
    require(loop.victims && loop.victims->size() == 2 &&
                std::all_of(loop.victims->begin(), loop.victims->end(),
                            [&](Handle h) {
                                return std::find(loop.restored.begin(), loop.restored.end(), h) !=
                                       loop.restored.end();
                            }),
            "an agent loop's endpoint could not evict stored, restored conversations for its room");
    require(!std::any_of(loop.victims->begin(), loop.victims->end(),
                         [&](Handle h) { return h == loop.anchor; }),
            "the endpoint's room evicted the loop's own recovery point");
    const auto unstored = endpoint_victims(1'150, false);
    require(!unstored.victims || unstored.victims->empty(),
            "an endpoint recovering 1,030 tokens erased 1,800 tokens the store could not restore");
}

// A store read slower than the prefill it replaces is no discount: the loss stays the recompute.
void test_slow_store_read_is_not_a_discount() {
    Fixture f(48, 1); // 1 ns per token: 100 tokens prefill far faster than a 5 ms read
    const auto older = f.program.add(run(1, 100), {f.program.host_block(16)}, Role::Continuation);
    const auto newer =
        f.program.add(run(201, 100), {f.program.host_block(16)}, Role::Continuation);
    f.publish(older);
    const auto newer_owner = f.publish(newer);
    f.cache.set_durability(
        {.stored_bytes = [=](Fixture::Token token) -> std::optional<std::uint64_t> {
            if (token == newer_owner) { return 16; }
            return std::nullopt;
        }});
    const auto victims = f.cache.host_victims(f.program, 32, std::nullopt);
    require(victims && *victims == std::vector<Handle>{older},
            "a store slower than recomputation changed the eviction order");
}

// A stored image is read whole, but only the checkpoint a request resumes from is copied to the
// device (issue #288): the upload is priced on that checkpoint's transfers, with their copy count,
// exactly as admission prices a cache source's, not on the whole image as one copy.
void test_store_restore_uploads_only_the_selected_checkpoint() {
    using ninfer::runtime::ContextResourceClass;
    using ninfer::runtime::ContextTransferDirection;
    using ninfer::runtime::ContextTransferRequirement;
    using ninfer::runtime::kContextCostQ32One;
    constexpr std::uint64_t GiB = 1ULL << 30U;
    ninfer::runtime::ContextMachineCostModel costs;
    costs.prefill.token_ns_q32 = 300'000 * kContextCostQ32One;                  // 0.3 ms per token
    costs.store_read = {.batch_ns = 5'000'000, .ns_per_byte_q32 = kContextCostQ32One / 4}; // 4 GB/s
    costs.transfer[1] = {.batch_ns = 10'000, .operation_ns = 10'000,
                         .ns_per_byte_q32 = kContextCostQ32One};                // 1 GB/s
    const Fixture::Cache cache(true, costs);

    // A 4 GiB image of one conversation holds three checkpoints; the request's prompt (12,000
    // tokens) matches the one at 10,000, whose State and KV are 1 GiB in two Host runs.
    const std::uint64_t image = 4 * GiB;
    const auto checkpoint     = [](std::uint32_t kv_copies) {
        return std::vector<ContextTransferRequirement>{
            {.resource  = ContextResourceClass::State,
             .direction = ContextTransferDirection::HostToDevice,
             .units     = 1,
             .work      = {.payload_bytes = GiB / 8, .copy_operations = 1}},
            {.resource   = ContextResourceClass::MainKV,
             .direction  = ContextTransferDirection::HostToDevice,
             .units      = GiB - GiB / 8,
             .page_count = 1'000,
             .work       = {.payload_bytes = GiB - GiB / 8, .copy_operations = kv_copies}}};
    };
    const auto contiguous = checkpoint(2);
    const auto read       = costs.store_read_ns(image);
    const auto restore    = cache.store_restore_ns(image, contiguous);
    require(restore == read + costs.transfer_ns(ContextTransferDirection::HostToDevice,
                                                {.payload_bytes = GiB, .copy_operations = 3}),
            "the restore was not the whole image's read plus the checkpoint's upload");
    // The upload is what admission charges for the same transfers once the image is imported.
    Source imported{.transfers = contiguous};
    require(restore - read == cache.source_cost_ns(imported),
            "the hydration upload and admission priced the same transfers differently");
    const auto whole = cache.store_restore_ns(image);
    require(whole == read + costs.transfer_ns(ContextTransferDirection::HostToDevice,
                                              {.payload_bytes = image, .copy_operations = 1}),
            "a restore without the checkpoint's transfers is no longer the whole image as one copy");

    // The choice it changes: restoring and prefilling the last 2,000 tokens against prefilling all
    // 12,000. Priced on the whole image the restore loses; priced on the checkpoint it wins.
    const auto prefill = [&](std::uint32_t tokens) {
        return costs.prefill_ns(ninfer::runtime::make_prefill_work(0, tokens, 0, 0, 0));
    };
    require(whole + prefill(2'000) >= prefill(12'000),
            "fixture: the whole-image price already favoured the restore");
    require(restore + prefill(2'000) < prefill(12'000),
            "the selected checkpoint's restore was priced above recomputing it");

    // A checkpoint whose pages are split into many runs costs its copies: 200,000 copies at 10 us
    // are 2 s, past the 1 GiB's 1.07 s at 1 GB/s.
    const auto fragmented = cache.store_restore_ns(image, checkpoint(200'000));
    require(fragmented == read + 10'000 + 200'001ULL * 10'000,
            "a fragmented checkpoint's upload did not cost its copy operations");
    require(fragmented > restore, "a fragmented checkpoint was priced like a contiguous one");
}

// Write-on-evict: before a committed release takes a point, the store is shown every inactive,
// live continuation that loses it, with all of its points still valid.
void test_release_offers_live_continuations_before_their_points_go() {
    Fixture f(32);
    const auto cold       = f.program.add({1, 2}, {f.program.host_block(16)}, Role::Continuation);
    const auto warm       = f.program.add({3, 4}, {f.program.host_block(16)}, Role::Continuation);
    const auto cold_owner = f.publish(cold);
    f.publish(warm);
    std::vector<Fixture::Token> offered;
    bool valid_when_offered = true;
    f.cache.set_durability(
        {.releasing = [&](std::span<const Fixture::Cache::RetainedOwner> owners) {
            for (const auto& owner : owners) {
                offered.push_back(owner.token);
                for (const auto point : owner.points) {
                    valid_when_offered = valid_when_offered && f.program.valid_checkpoint(point);
                }
            }
        }});
    auto cursor = f.cache.begin_reclaim(f.program);
    require(f.cache.reclaim(f.program, {.host_bytes = 16}, {}, cursor) ==
                ninfer::runtime::ReclaimProgress::Changed,
            "fixture reclaim did not release history");
    require(offered == std::vector<Fixture::Token>{cold_owner} && valid_when_offered &&
                !f.program.valid_checkpoint(cold),
            "the evicted continuation was not offered to the store before its release");
}

// Losing only a shallower point (an anchor or input point) leaves the conversation's resume point
// in the cache: nothing is offered for writing.
void test_release_of_a_shallower_point_is_not_offered() {
    Fixture f(48);
    const auto shallow = f.program.add({1, 2}, {f.program.host_block(16)}, Role::LongAnchor);
    const auto deep = f.program.add({1, 2, 3, 4}, {f.program.host_block(16)}, Role::Continuation);
    const Base base{.tokens = {1, 2, 3, 4}};
    const auto owner = f.begin(base);
    f.cache.publish(f.program, owner, shallow);
    f.cache.publish(f.program, owner, deep);
    f.cache.finish(f.program, owner, base, f.next_order);
    std::vector<Fixture::Token> offered;
    f.cache.set_durability(
        {.releasing = [&](std::span<const Fixture::Cache::RetainedOwner> owners) {
            for (const auto& entry : owners) { offered.push_back(entry.token); }
        }});
    auto cursor = f.cache.begin_reclaim(f.program);
    f.cache.commit_host_victims(f.program, std::vector<Handle>{shallow}, cursor);
    require(offered.empty() && !f.program.valid_checkpoint(shallow),
            "losing a shallower point offered the whole conversation");
    f.cache.commit_host_victims(f.program, std::vector<Handle>{deep}, cursor);
    require(offered == std::vector<Fixture::Token>{owner},
            "losing the resume point did not offer the conversation");
}

// A pause that frees Host by releasing a victim directly (not through a committed reclaim) still
// shows the store the continuation that loses its resume point, with every point still valid.
void test_direct_victim_release_offers_the_continuation_first() {
    Fixture f(32);
    const auto cold       = f.program.add({1, 2}, {f.program.host_block(16)}, Role::Continuation);
    const auto stray      = f.program.add({7, 8}, {f.program.host_block(16)}, Role::Continuation);
    const auto cold_owner = f.publish(cold);
    std::vector<Fixture::Token> offered;
    bool valid_when_offered = true;
    f.cache.set_durability(
        {.releasing = [&](std::span<const Fixture::Cache::RetainedOwner> owners) {
            for (const auto& owner : owners) {
                offered.push_back(owner.token);
                for (const auto point : owner.points) {
                    valid_when_offered = valid_when_offered && f.program.valid_checkpoint(point);
                }
            }
        }});
    require(!f.cache.release_victim(f.program, stray) && offered.empty(),
            "an uncatalogued handle was released or offered");
    require(f.cache.release_victim(f.program, cold), "the direct victim release did not happen");
    require(offered == std::vector<Fixture::Token>{cold_owner} && valid_when_offered &&
                !f.program.valid_checkpoint(cold),
            "the directly released continuation was not offered before its release");
}

// The same workload as a stream: every request shares one hot prefix, adds a unique item, and
// asks to keep its own end-of-prompt state in a Host tier that holds `residents` images.
struct OneShotStream {
    static constexpr std::size_t kImage = 64;
    Fixture f;
    Key prefix = tokens(400, 1);
    Handle shared;
    std::uint32_t next = 1'000'000;
    std::vector<Handle> saved; // in save order

    explicit OneShotStream(std::size_t residents, std::size_t extra_bytes = 0)
        : f((residents + 1) * kImage + extra_bytes) {
        shared = f.program.add(prefix, {f.program.host_block(kImage)});
        f.publish(shared);
    }

    Base base_for(std::uint32_t item_tokens) {
        Base base{.tokens = prefix};
        const auto item = tokens(item_tokens, next);
        next += 10'000;
        base.tokens.insert(base.tokens.end(), item.begin(), item.end());
        return base;
    }

    // One request: reuse the shared prefix, then try to keep the end of the prompt. Returns
    // whether the state was kept.
    bool request(std::uint32_t item_tokens, std::size_t bytes = kImage) {
        auto& p              = f.program;
        const auto base      = base_for(item_tokens);
        const auto frontier  = static_cast<std::uint32_t>(base.tokens.size());
        const auto owner     = f.begin(base, shared);
        const auto admission = f.cache.capture_admission(p, owner, base, frontier);
        auto cursor          = f.cache.begin_reclaim(p, admission);
        const auto victims =
            f.cache.host_victims(p, bytes, std::nullopt, {}, {}, admission, &cursor);
        if (!victims) {
            f.cache.abandon(p, owner);
            return false;
        }
        f.cache.commit_host_victims(p, *victims, cursor);
        const auto handle = p.add(base.tokens, {p.host_block(bytes)}, Role::Continuation);
        f.cache.publish(p, owner, handle);
        f.cache.finish(p, owner, base, ++f.next_order);
        saved.push_back(handle);
        return true;
    }

    [[nodiscard]] bool cached(Handle handle) const { return f.program.valid_checkpoint(handle); }

    // The Engine's decision for one capture, as prepare_semantic_capture makes it: a victim
    // query, then a reclaim of the shortage when the query finds nothing. Nothing is kept.
    bool capture_once(std::uint32_t item_tokens) {
        auto& p              = f.program;
        const auto base      = base_for(item_tokens);
        const auto frontier  = static_cast<std::uint32_t>(base.tokens.size());
        const auto owner     = f.begin(base, shared);
        const auto admission = f.cache.capture_admission(p, owner, base, frontier);
        auto cursor          = f.cache.begin_reclaim(p, admission);
        const auto victims =
            f.cache.host_victims(p, kImage, std::nullopt, {}, {}, admission, &cursor);
        // An empty answer means the image fits in free space already.
        bool saved = victims.has_value();
        if (!saved) {
            saved = f.cache.reclaim(p, {.host_bytes = kImage}, {}, cursor) ==
                    ninfer::runtime::ReclaimProgress::Changed;
        }
        f.cache.abandon(p, owner);
        return saved;
    }
};

// The labelling workload measured on the V100 router (2026-11-26): every request shares one hot
// instruction prefix, adds a short unique item, and asks to keep its own end-of-prompt state.
// The Host tier is full of earlier requests' one-off states (items of 200-259 tokens), so a new
// request's capture is kept only when its item outweighs one of theirs. Either way the decision
// must stay cheap.
struct OneShotOutcome {
    bool saved;
    std::uint64_t recovery_loss_calls, recovery_loss_survivors, recovery_frontier_calls,
        host_bytes_released_calls;
    double seconds;
};

OneShotOutcome run_one_shot_capture(std::size_t residents, std::uint32_t item_tokens) {
    OneShotStream stream(residents);
    for (std::size_t i = 0; i < residents; ++i) {
        require(stream.request(200 + static_cast<std::uint32_t>(i % 60)), "no room");
    }
    auto& p = stream.f.program;
    p.recovery_loss_calls = p.recovery_loss_survivors = p.recovery_frontier_calls = 0;
    p.host_bytes_released_calls = 0;
    const auto begin = std::chrono::steady_clock::now();
    const auto saved = stream.capture_once(item_tokens);
    const auto end   = std::chrono::steady_clock::now();
    return {saved, p.recovery_loss_calls, p.recovery_loss_survivors, p.recovery_frontier_calls,
            p.host_bytes_released_calls, std::chrono::duration<double>(end - begin).count()};
}

void test_one_shot_capture_into_a_full_host_tier() {
    for (const auto residents : {65, 130, 260}) {
        for (const auto item : {150U, 230U, 300U}) {
            const auto out = run_one_shot_capture(residents, item);
            std::cout << "one-shot capture " << residents << " entries, item " << item
                      << ": saved=" << out.saved << " recovery_loss=" << out.recovery_loss_calls
                      << " survivors_scanned=" << out.recovery_loss_survivors
                      << " recovery_frontier=" << out.recovery_frontier_calls
                      << " host_bytes_released=" << out.host_bytes_released_calls
                      << " seconds=" << out.seconds << std::endl;
            // Before the per-evaluation tables this was about 2N^2 recovery-frontier calls and a
            // survivor sort per candidate. Now each retained checkpoint is asked once per
            // evaluation: the cursor's gain limit, the query and, after a refusal, the reclaim.
            require(out.recovery_frontier_calls <= 3 * (residents + 1) + 2,
                    "a capture's gain is priced per candidate again, not once per evaluation");
            require(out.recovery_loss_calls == 0,
                    "a capture's victim search rebuilt the survivor set for a candidate");
        }
    }
}

// A tier filled by long one-off prompts used to refuse every shorter one-off forever: none of
// them could outweigh what an old entry would cost to recompute, so nothing old ever left and
// nothing new was kept. An unproven entry's claim now fades with the unproven writes it sits
// through, so the oldest one-off is eventually replaced, and it goes first.
void test_unproven_one_off_history_ages_out() {
    constexpr std::size_t residents = 16;
    OneShotStream stream(residents);
    for (std::size_t i = 0; i < residents; ++i) {
        require(stream.request(300), "a one-off was refused while the Host tier had room");
    }
    const auto oldest = stream.saved.front();
    std::size_t attempts = 0;
    bool kept            = false;
    while (!kept && attempts < 80 * residents) {
        kept = stream.request(230);
        ++attempts;
    }
    std::cout << "unproven ageing: first shorter one-off kept after " << attempts << " attempts\n";
    require(kept, "a tier of old one-off history never let a newer one-off in");
    require(!stream.cached(oldest), "ageing replaced a newer one-off before the oldest");
    require(stream.cached(stream.shared), "an unproven write evicted the reused shared prefix");
}

// Freshly kept one-offs are not churned: a request of the same worth right after the tier
// fills is refused, so a stream of one-off prompts does not pay a Host write per request.
void test_fresh_unproven_history_is_not_churned() {
    constexpr std::size_t residents = 16;
    OneShotStream stream(residents);
    for (std::size_t i = 0; i < residents; ++i) { require(stream.request(230), "no room"); }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < residents; ++i) { kept += stream.request(230); }
    require(kept == 0, "a full tier of fresh one-offs replaced one with an equal one-off");
}

// Over a long one-off stream (three halvings of an unproven claim), writes stay a small share of
// requests and the reused prefix stays.
void test_unproven_write_rate_is_bounded() {
    constexpr std::size_t residents = 16;
    OneShotStream stream(residents);
    for (std::size_t i = 0; i < residents; ++i) { require(stream.request(230), "no room"); }
    std::size_t kept = 0;
    constexpr std::size_t requests = 120 * residents;
    for (std::size_t i = 0; i < requests; ++i) { kept += stream.request(200 + (i * 37) % 60); }
    std::cout << "unproven write rate: " << kept << " of " << requests << " one-offs kept\n";
    // Measured 9.2% with no ageing (the tier keeps the longest one-offs and refuses the rest):
    // ageing may add a few points of writes, not turn the stream into a write per request.
    require(kept * 100 <= requests * 15, "over 15% of a one-off stream wrote to the Host tier");
    require(kept > 0, "a long one-off stream never refreshed the tier");
    require(stream.cached(stream.shared), "a one-off stream evicted the reused shared prefix");
}

// The ageing period is a number of turnovers of the unproven pool, so proven entries in the tier
// must not stretch it: one stale one-off among 30 reused prefixes ages as a pool of one.
void test_unproven_ageing_ignores_proven_history() {
    constexpr std::size_t proven = 30;
    OneShotStream stream(1, proven);
    for (std::uint32_t i = 0; i < proven; ++i) {
        const auto handle =
            stream.f.program.add(tokens(8, 500'000 + 100 * i), {stream.f.program.host_block(1)});
        stream.f.publish(handle);
        stream.f.use_shared(handle);
    }
    require(stream.request(300), "the one-off was refused while the Host tier had room");
    const auto stale = stream.saved.front();
    std::size_t attempts = 0;
    bool kept            = false;
    while (!kept && attempts < 200) {
        kept = stream.request(230);
        ++attempts;
    }
    std::cout << "unproven ageing beside proven history: kept after " << attempts << " attempts\n";
    require(kept && !stream.cached(stale),
            "proven history stretched the ageing period of the unproven pool");
}

// Carrying a point into a new owner (a resumed or taken-over conversation) is not a use: the
// point keeps its age, so repeated handoffs cannot keep a stale one-off young.
void test_carried_point_keeps_its_age() {
    OneShotStream stream(4);
    auto& f          = stream.f;
    const auto base  = stream.base_for(230);
    const auto point = f.program.add(base.tokens, {f.program.host_block(OneShotStream::kImage)},
                                     Role::Continuation);
    const auto owner = f.begin(base, stream.shared);
    f.cache.publish(f.program, owner, point);
    f.cache.finish(f.program, owner, base, ++f.next_order);
    for (int i = 0; i < 50; ++i) { (void)stream.capture_once(230); }
    const auto before = f.cache.unproven_age(point);
    require(before && *before > 0, "a cached one-off did not age with unproven writes");
    auto longer = base;
    longer.tokens.push_back(7);
    const auto resumed = f.begin(longer, point, {&point, 1});
    const auto after   = f.cache.unproven_age(point);
    require(after && *after == *before, "carrying a point into a new owner reset its age");
    f.cache.abandon(f.program, resumed);
}

// The ageing clock counts turnovers of the unproven pool as it was at each write: two writes
// into a pool of two are one turnover, eight into a pool of eight another. Dividing lifetime
// writes by today's pool size would misread both a growing and a shrinking pool.
void test_unproven_age_follows_the_pool_size() {
    OneShotStream stream(16);
    using Cache       = decltype(stream.f.cache);
    const auto unit   = static_cast<double>(Cache::kTurnoverUnit);
    require(stream.request(200) && stream.request(200), "one-offs were refused with free room");
    const auto first = stream.saved.front();
    for (int i = 0; i < 4; ++i) { (void)stream.capture_once(200); } // 4 writes, pool 2
    for (int i = 0; i < 6; ++i) {                                     // pool 2 -> 8
        require(stream.request(200), "a one-off was refused with free room");
    }
    for (int i = 0; i < 8; ++i) { (void)stream.capture_once(200); } // 8 writes, pool 8
    // The second save was one write at pool 1; the six saves were writes at pools 2..7.
    const double expected = 2.0 + (1.0 / 2 + 1.0 / 3 + 1.0 / 4 + 1.0 / 5 + 1.0 / 6 + 1.0 / 7) +
                            1.0 + 1.0;
    const auto age = stream.f.cache.unproven_age(first);
    require(age.has_value(), "the first one-off left the cache");
    const double turnovers = static_cast<double>(*age) / unit;
    std::cout << "unproven age across pool growth: " << turnovers << " turnovers (expected "
              << expected << ")\n";
    require(turnovers > expected - 0.01 && turnovers < expected + 0.01,
            "the ageing clock did not follow the pool size at each write");
}

// When only proven history frees enough on its own, the one-action rule has no answer, and
// the combination search must still decide: two short stale one-offs can make room together
// for a long write that outweighs both.
void test_unproven_write_falls_back_when_only_proven_history_suffices() {
    using S = OneShotStream;
    S stream(2, 2 * S::kImage);
    auto& f            = stream.f;
    const auto proven  = f.program.add(tokens(8, 700'000), {f.program.host_block(2 * S::kImage)});
    f.publish(proven);
    f.use_shared(proven);
    require(stream.request(20) && stream.request(20), "short one-offs were refused with room");
    const auto small = stream.saved;
    require(stream.request(400, 2 * S::kImage),
            "a long write was refused although two short one-offs could make room together");
    require(stream.cached(proven), "the long write took proven history");
    require(!stream.cached(small[0]) && !stream.cached(small[1]),
            "the long write did not take the two short one-offs");
}

// A continuation that was reused is protected up to where it was adopted; a newer point past
// that is unproven and in the pool like any one-off, so it ages at the pool's pace: with two
// unproven checkpoints, four writes are two turnovers, not four.
void test_fresh_point_on_a_reused_owner_ages_with_the_pool() {
    OneShotStream stream(8);
    auto& f            = stream.f;
    using Cache        = decltype(f.cache);
    const auto unit    = static_cast<double>(Cache::kTurnoverUnit);
    const Base first{.tokens = tokens(300, 5'000'000)};
    const auto predecessor =
        f.program.add(first.tokens, {f.program.host_block(OneShotStream::kImage)},
                      Role::Continuation);
    const auto owner = f.publish(predecessor);
    const Base next{.tokens = tokens(340, 5'000'000)};
    require(f.begin(next, predecessor) == owner, "fixture did not continue its owner");
    require(f.cache.retention(owner).reused, "a continued owner was not reused");
    const auto endpoint =
        f.program.add(next.tokens, {f.program.host_block(OneShotStream::kImage)},
                      Role::Continuation);
    f.cache.publish(f.program, owner, endpoint);
    f.cache.finish(f.program, owner, next, ++f.next_order);
    require(stream.request(200), "a one-off was refused with free room");
    const auto before = f.cache.unproven_age(endpoint);
    for (int i = 0; i < 4; ++i) { (void)stream.capture_once(200); }
    const auto after = f.cache.unproven_age(endpoint);
    require(before && after, "the fresh point left the cache");
    const double turnovers = static_cast<double>(*after - *before) / unit;
    std::cout << "fresh point on a reused owner: " << turnovers << " turnovers in 4 writes\n";
    require(turnovers > 1.99 && turnovers < 2.01,
            "a fresh point on a reused owner was left out of the unproven pool");
}

// Pinned prefixes (installed grafts) are never released, so they are not in the pool: beside
// 30 of them, a lone one-off ages one turnover per write.
void test_pinned_prefixes_are_not_in_the_ageing_pool() {
    OneShotStream stream(4, 30 * OneShotStream::kImage);
    auto& f         = stream.f;
    using Cache     = decltype(f.cache);
    const auto unit = static_cast<double>(Cache::kTurnoverUnit);
    for (std::uint32_t i = 0; i < 30; ++i) {
        const auto pinned = f.program.add(tokens(8, 800'000 + 100 * i),
                                          {f.program.host_block(OneShotStream::kImage)});
        f.cache.pin_shared(f.program, pinned);
    }
    require(stream.request(200), "a one-off was refused with free room");
    const auto one_off = stream.saved.front();
    const auto before  = f.cache.unproven_age(one_off);
    for (int i = 0; i < 3; ++i) { (void)stream.capture_once(200); }
    const auto after = f.cache.unproven_age(one_off);
    require(before && after, "the one-off left the cache");
    const double turnovers = static_cast<double>(*after - *before) / unit;
    std::cout << "one-off beside 30 pinned prefixes: " << turnovers << " turnovers in 3 writes\n";
    require(turnovers > 2.99 && turnovers < 3.01, "pinned prefixes slowed the ageing clock");
}

int main() {
    try {
        test_direct_victim_release_offers_the_continuation_first();
        test_device_pools_do_not_unprotect_a_long_dialogue();
        test_two_dialogues_on_a_two_slot_device_both_stay_protected();
        test_progress_anchor_retirement_keeps_whatever_was_used();
        test_held_progress_anchor_is_retired_when_the_hold_ends();
        test_candidate_memo_cuts_victim_selection_work();
        test_saturated_host_reclaim_work_stays_bounded();
        test_prompt_entries_are_looked_up_once_a_step();
        test_one_shot_capture_into_a_full_host_tier();
        test_unproven_one_off_history_ages_out();
        test_fresh_unproven_history_is_not_churned();
        test_unproven_write_rate_is_bounded();
        test_unproven_ageing_ignores_proven_history();
        test_carried_point_keeps_its_age();
        test_unproven_age_follows_the_pool_size();
        test_unproven_write_falls_back_when_only_proven_history_suffices();
        test_fresh_point_on_a_reused_owner_ages_with_the_pool();
        test_pinned_prefixes_are_not_in_the_ageing_pool();
        test_reclaim_pricing_cap_stops_a_long_search_once_an_action_is_found();
        test_reclaim_pricing_cap_bounds_the_first_search();
        test_reclaim_pricing_cap_reprices_before_releasing_proven_history();
        test_reclaim_pricing_cap_never_costs_progress();
        test_candidate_memo_changes_no_decision();
        test_pinned_shared_prefix_survives_reclaim_and_cache_clear();
        test_demotion_competes_with_its_actual_host_recovery_loss();
        test_adjacent_kv_demotions_share_one_submission();
        test_kv_demotion_batch_stops_at_an_intervening_delete();
        test_redundant_delete_does_not_split_a_kv_batch_and_remains_a_fallback();
        test_partially_covered_delete_still_stops_a_kv_batch();
        test_kv_demotion_batch_preserves_host_and_outer_permission_limits();
        test_failed_kv_demotion_batch_falls_back_without_host_deletion();
        test_optional_capture_cannot_borrow_a_demotion_sources_heat();
        test_unproven_suffix_can_retreat_without_losing_a_new_dialogue();
        test_free_host_preserves_an_unproven_suffix_instead_of_deleting_it();
        test_proven_deep_progress_survives_a_shallow_fallback_and_fork();
        test_consuming_rewind_resets_proven_progress_to_the_adopted_prefix();
        test_rewritten_dialogue_outlives_its_abandoned_branch();
#if defined(NINFER_SM70)
        test_question_after_an_unkept_document_displaces_stale_one_offs();
#endif
        test_delayed_older_rewrite_does_not_supersede_a_newer_owner();
        test_failed_demotion_releases_superseded_history_before_the_live_branch();
        test_demotion_quotes_only_placeable_host_bytes();
        test_pause_victims_reach_into_the_snapshot_reserve();
        test_host_placement_arithmetic();
        test_demotion_victims_account_for_post_release_extents();
        test_placement_search_recovers_from_an_unaffordable_union();
        test_blocked_placement_search_work_is_bounded();
        test_placement_search_tries_the_joiner_first();
        test_placement_search_cap_misses_safely();
        test_state_demotion_releases_a_whole_image_when_no_run_fits();
        test_capture_image_displaces_history_when_no_run_fits();
        test_inherited_owner_heat_cannot_spend_a_full_other_continuation();
        test_exact_repeated_candidate_can_replace_a_long_hotspot_with_common_fallback();
        test_old_candidate_demand_cannot_borrow_a_new_owner_epoch();
        test_optional_capture_budget_spans_host_and_device_actions();
        test_snapshot_revocation_follows_ordinary_history_and_engine_order();
        test_deeper_survivor_cannot_replace_an_earlier_recovery_point();
        test_necessary_execution_preserves_long_recovery_across_one_off_requests();
        test_fallback_requires_surviving_compatible_earlier_history();
        test_optional_capture_does_not_inherit_required_eviction_rights();
        test_physical_host_alias_uses_all_holders_priority();
        test_committed_repeated_demand_admits_a_new_short_working_set();
        test_cold_writeback_protects_reused_history();
        test_host_preflight_counts_aliases_and_has_no_partial_deletion();
        test_candidates_keep_all_frontiers_and_independent_contents();
        test_private_continuation_advances_with_adoption_heat();
        test_branch_adoption_time_is_independent_of_finish_order();
        test_shared_source_does_not_inherit_private_heat();
        test_private_role_wins_same_position_without_erasing_shared();
        test_resume_preserves_owner_and_does_not_create_a_hit();
        test_rewind_evaluation_preserves_sources_until_binding();
        test_dialogue_resumed_from_its_own_prompt_entry_keeps_its_new_prompt();
        test_a_passed_prompt_entry_goes_before_the_turn_above_it();
        test_a_second_use_of_a_prompt_entry_shares_it();
        test_another_dialogue_using_a_prompt_entry_is_not_its_continuation();
        test_prompt_entry_first_use_transitions();
        test_waiting_source_survives_catalog_replacement_and_transfers_ownership();
        test_waiting_sources_preserve_other_readers_and_obey_revocation_order();
        test_waiting_retention_allows_demotion_but_not_optional_deletion();
        test_shared_host_release_checks_every_waiting_owner();
        test_waiting_only_source_is_not_a_public_capture_fallback();
        test_waiting_owner_cannot_take_over_an_advanced_session();
        test_older_waiter_does_not_take_over_a_newer_catalog_version();
        test_session_submission_order_controls_only_the_named_hint();
        test_reclaim_respects_native_lease_and_stops_host_eviction_at_capacity();
        test_explicit_anchor_updates_remain_bounded_across_requests();
        test_forked_hot_records_do_not_bypass_the_soft_capacity_target();
        test_large_hotspot_is_preserved_per_resource_pool();
        test_one_off_fanout_competes_with_repeated_continuation();
        test_reclaim_cursor_keeps_order_across_hits_and_transfers();
        test_reclaim_cursor_reconsiders_a_previously_excluded_source();
        test_reclaim_cursor_filters_retired_handles_and_defers_new_history();
        test_reclaim_cursor_can_demote_remaining_pages_of_the_same_history();
        test_reclaim_cursor_keeps_host_writeback_permissions();
        test_failed_demotion_keeps_scanning_independent_history();
        test_failed_demotion_reports_prior_host_release();
        test_stored_continuation_is_priced_as_a_disk_restore();
        test_agent_loop_endpoint_evicts_stored_history();
        test_slow_store_read_is_not_a_discount();
        test_store_restore_uploads_only_the_selected_checkpoint();
        test_release_offers_live_continuations_before_their_points_go();
        test_release_of_a_shallower_point_is_not_offered();
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
