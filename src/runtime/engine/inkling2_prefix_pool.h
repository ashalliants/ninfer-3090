#pragma once

// Written for NInfer-3090.
//
// Inkling-2's prefix-reuse pool (issue #666): the cached prompts many requests resume from, in host memory.
//
// A prompt resumes from position p (a multiple of the prefill chunk) when two things are at hand for its first p
// positions: the state a forward from p needs besides the global caches (TextProgram::Snapshot: the sliding visits'
// last window and every convolution history, plus the drafter's, about 163 MiB with or without its prompt's length),
// and the 8 global visits' K/V rows [0, p), which the attention reads by position. Before this pool the engine kept
// one snapshot per slot and left the global rows on the device, so any other request in that slot (a frontend's
// title request, another user) overwrote them and every later turn prefilled from 0.
//
// Here the global rows are kept in host pages of one chunk each, keyed by the chain hash of every key before the
// page's end (and the adapters): pages are shared by every entry whose prompt starts the same way, so a conversation's
// next turn adds only its new pages, and a system prompt many users share is held once. An entry is a resumable
// position: its snapshot and the pages below it. A page the budget cannot hold stays "device only": usable while the
// slot that computed it still holds it, as every page was before.
//
// Eviction (one budget for entries and pages): first entries that a longer one resumed from and nothing else has
// resumed from since (a conversation's earlier turns; "superseded"), oldest first; then the least recently used.
// A position where a prompt leaves pages other prompts already hold (a shared prefix) gets an entry of its own
// (branch_point): the next prompt that shares the prefix resumes there however it continues.
//
// Pure bookkeeping, no CUDA: the caller copies the bytes (Inkling2Core) and provides the memory through the two
// allocators, so the policy is tested on the host (tests/runtime/test_inkling2_prefix_pool.cpp).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime::inkling2 {

// hashes[j] covers keys [0, (j + 1) * chunk) under the adapter key, for each whole page of keys (at most `pages`).
[[nodiscard]] inline std::vector<std::uint64_t> prefix_page_hashes(std::span<const std::uint64_t> keys, std::uint64_t adapter,
                                                                   std::int32_t chunk, std::size_t pages = SIZE_MAX) {
    std::vector<std::uint64_t> out;
    if (chunk <= 0) { return out; }
    std::uint64_t h = 0x6A09E667F3BCC909ULL ^ (adapter * 0x9E3779B97F4A7C15ULL);
    const std::size_t whole = std::min(keys.size() / static_cast<std::size_t>(chunk), pages);
    out.reserve(whole);
    for (std::size_t i = 0; i < whole * static_cast<std::size_t>(chunk); ++i) {
        h ^= keys[i] + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31U;
        if ((i + 1) % static_cast<std::size_t>(chunk) == 0) { out.push_back(h); }
    }
    return out;
}

template <class EntryState, class Page>
class PrefixPool {
public:
    struct Config {
        std::size_t capacity_bytes = 0; // entries and host pages together
        std::size_t entry_bytes    = 0; // one EntryState
        std::size_t page_bytes     = 0; // one Page: a chunk of every global visit's K and V rows
        std::int32_t chunk         = 0; // positions per page; entries sit on multiples of it
        std::int32_t slots         = 1; // device slots whose rows device-only pages may live in
    };
    using EntryAllocator = std::function<EntryState()>;
    using PageAllocator  = std::function<Page()>;

    struct Stats {
        std::size_t entries = 0, host_pages = 0, allocated_bytes = 0, capacity_bytes = 0;
        std::uint64_t evicted_entries = 0, superseded_evictions = 0, branch_points = 0, unsaved_pages = 0;
    };

    // A position to resume from. `uploads` lists the pages (index j: positions [j * chunk, (j + 1) * chunk)) that the
    // slot does not hold and must load from the host before the snapshot is restored.
    struct Hit {
        std::uint64_t entry = 0;
        std::int32_t position = 0;
        const EntryState* state = nullptr;
        bool has_draft = false;
        std::vector<std::pair<std::int32_t, const Page*>> uploads;
    };
    // An entry being saved: the caller copies the snapshot into `state` and each page's rows into its `fills`.
    struct Inserted {
        std::uint64_t entry = 0;
        EntryState* state = nullptr;
        std::vector<std::pair<std::int32_t, Page*>> fills;
    };

    PrefixPool(Config config, EntryAllocator entry_allocator, PageAllocator page_allocator)
        : config_(config), entry_allocator_(std::move(entry_allocator)), page_allocator_(std::move(page_allocator)),
          resident_(static_cast<std::size_t>(std::max(1, config.slots))) {
        if (config_.chunk <= 0 || config_.entry_bytes == 0 || config_.page_bytes == 0) {
            throw std::invalid_argument("inkling2 prefix pool: chunk, entry and page sizes must be positive");
        }
    }

    // Allocates n entries' memory up front (a server that starts can always keep one snapshot per slot); throws
    // what the allocator throws, or std::invalid_argument when n entries exceed the budget.
    void reserve_entries(std::size_t n) {
        if (allocated_ + n * config_.entry_bytes > config_.capacity_bytes) {
            throw std::invalid_argument("inkling2 prefix pool: the budget holds fewer entries than reserved");
        }
        for (std::size_t i = 0; i < n; ++i) {
            free_entries_.push_back(entry_allocator_());
            allocated_ += config_.entry_bytes;
        }
    }

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] Stats stats() const {
        Stats s = stats_;
        s.entries         = entries_.size();
        s.host_pages      = pages_.size();
        s.allocated_bytes = allocated_;
        s.capacity_bytes  = config_.capacity_bytes;
        return s;
    }

    // The longest entry `slot` can resume a prompt of these keys from: below the prompt's last position, the same
    // adapters, the drafter's state when `need_draft`, and every page either in host memory or still in the slot.
    // `hashes`: prefix_page_hashes of the keys.
    [[nodiscard]] std::optional<Hit> find(std::span<const std::uint64_t> keys, std::span<const std::uint64_t> hashes, std::uint64_t adapter,
                                          bool need_draft, std::int32_t slot) const {
        const std::size_t n = keys.size();
        for (std::size_t j = hashes.size(); j-- > 0;) {
            const std::size_t position = (j + 1) * static_cast<std::size_t>(config_.chunk);
            if (position >= n) { continue; } // a position must remain to compute the first token from
            const auto it = by_hash_.find(hashes[j]);
            if (it == by_hash_.end()) { continue; }
            const Entry& e = *entries_.at(it->second);
            if (e.adapter != adapter || (need_draft && !e.has_draft) || e.keys.size() != position ||
                !std::equal(e.keys.begin(), e.keys.end(), keys.begin()) || !usable(e, slot)) {
                continue;
            }
            Hit hit{.entry = e.id, .position = static_cast<std::int32_t>(position), .state = &e.state, .has_draft = e.has_draft};
            const auto& held = resident_.at(static_cast<std::size_t>(slot));
            for (std::size_t p = 0; p < e.pages.size(); ++p) {
                if (p < held.size() && held[p] == e.hashes[p]) { continue; }
                hit.uploads.emplace_back(static_cast<std::int32_t>(p), e.pages[p]->page.get());
            }
            return hit;
        }
        return std::nullopt;
    }

    // The longest run of leading pages the host already holds for these hashes (a prefix another prompt shared).
    [[nodiscard]] std::size_t shared_pages(std::span<const std::uint64_t> hashes) const {
        std::size_t j = 0;
        while (j < hashes.size() && pages_.contains(hashes[j])) { ++j; }
        return j;
    }

    // Marks the entry resumed from (recency, and a second resumer makes it a branch point that is kept).
    void touch(std::uint64_t entry) {
        const auto it = entries_.find(entry);
        if (it == entries_.end()) { return; }
        Entry& e    = *it->second;
        e.last_use  = ++tick_;
        e.superseded = false;
        ++e.resumes;
    }

    // Saves the position keys.size() (a multiple of the chunk): its snapshot, and the pages below it the host does not
    // hold yet (each one a fill for the caller; a page the budget cannot hold stays device only, in `slot`).
    // `parent`: the entry this prompt resumed from, superseded by this one unless something else resumed from it too.
    // Empty when there is nothing to save (the position is already an entry) or no room for the snapshot.
    std::optional<Inserted> insert(std::span<const std::uint64_t> keys, std::span<const std::uint64_t> hashes, std::uint64_t adapter, bool has_draft,
                                   std::int32_t slot, std::optional<std::uint64_t> parent, bool branch_point = false) {
        const std::size_t pages = keys.size() / static_cast<std::size_t>(config_.chunk);
        if (pages == 0 || keys.size() % static_cast<std::size_t>(config_.chunk) != 0 || hashes.size() < pages) {
            throw std::invalid_argument("inkling2 prefix pool: an entry sits on a whole number of chunks");
        }
        if (const auto it = by_hash_.find(hashes[pages - 1]); it != by_hash_.end()) {
            Entry& e = *entries_.at(it->second);
            if (e.adapter == adapter && e.keys.size() == keys.size() && std::equal(e.keys.begin(), e.keys.end(), keys.begin()) &&
                (e.has_draft || !has_draft) && usable(e, slot)) {
                e.last_use = ++tick_;
                return std::nullopt;
            }
            erase(it->second); // a stale entry at the same hash (other keys, or no longer usable): replaced
        }
        auto entry      = std::make_unique<Entry>();
        Entry& e        = *entry;
        e.id            = ++next_id_;
        e.adapter       = adapter;
        e.has_draft     = has_draft;
        e.slot          = slot;
        e.last_use      = ++tick_;
        e.keys.assign(keys.begin(), keys.end());
        e.hashes.assign(hashes.begin(), hashes.begin() + static_cast<std::ptrdiff_t>(pages));
        // The pages it shares first, so that making room for the rest never evicts them (they are referenced).
        e.pages.assign(pages, nullptr);
        for (std::size_t j = 0; j < pages; ++j) {
            if (const auto p = pages_.find(e.hashes[j]); p != pages_.end()) {
                e.pages[j] = p->second.get();
                ++e.pages[j]->refs;
            }
        }
        protected_ = &e;
        std::optional<EntryState> state = obtain_entry();
        if (!state) {
            release_pages(e);
            protected_ = nullptr;
            return std::nullopt;
        }
        e.state = std::move(*state);
        Inserted out{.entry = e.id, .state = &e.state};
        for (std::size_t j = 0; j < pages; ++j) {
            if (e.pages[j] != nullptr) { continue; }
            std::optional<Page> page = obtain_page();
            if (!page) {
                ++stats_.unsaved_pages;
                continue; // device only
            }
            auto held   = std::make_unique<HostPage>();
            held->page  = std::make_unique<Page>(std::move(*page));
            held->refs  = 1;
            e.pages[j]  = held.get();
            out.fills.emplace_back(static_cast<std::int32_t>(j), held->page.get());
            pages_.emplace(e.hashes[j], std::move(held));
        }
        protected_ = nullptr;
        if (parent) {
            if (const auto it = entries_.find(*parent); it != entries_.end() && it->second->resumes <= 1 && !it->second->branch) {
                it->second->superseded = true;
            }
        }
        e.branch = branch_point;
        if (branch_point) { ++stats_.branch_points; }
        by_hash_[e.hashes.back()] = e.id;
        entries_.emplace(e.id, std::move(entry));
        return out;
    }

    // What `slot` now holds on the device: the hashes of its leading whole pages. Device-only entries of the slot that
    // no longer match are dropped (the forwards since overwrote their rows).
    void set_resident(std::int32_t slot, std::span<const std::uint64_t> hashes) {
        auto& held = resident_.at(static_cast<std::size_t>(slot));
        held.assign(hashes.begin(), hashes.end());
        std::vector<std::uint64_t> stale;
        for (const auto& [id, e] : entries_) {
            if (e->slot == slot && !usable(*e, slot)) { stale.push_back(id); }
        }
        for (const std::uint64_t id : stale) { erase(id); }
    }
    [[nodiscard]] std::span<const std::uint64_t> resident(std::int32_t slot) const { return resident_.at(static_cast<std::size_t>(slot)); }

    // Drops an entry whose save failed (its copies never ran).
    void discard(std::uint64_t entry) {
        if (entries_.contains(entry)) { erase(entry); }
    }

private:
    struct HostPage {
        std::unique_ptr<Page> page;
        std::uint32_t refs = 0;
    };
    struct Entry {
        std::uint64_t id = 0, adapter = 0, last_use = 0;
        std::uint32_t resumes = 0;
        std::int32_t slot = 0;                // where its device-only pages live
        bool has_draft = false, superseded = false, branch = false;
        std::vector<std::uint64_t> keys, hashes;
        std::vector<HostPage*> pages;         // null: device only
        EntryState state;
    };

    [[nodiscard]] bool usable(const Entry& e, std::int32_t slot) const {
        const auto& held = resident_.at(static_cast<std::size_t>(slot));
        for (std::size_t j = 0; j < e.pages.size(); ++j) {
            if (e.pages[j] == nullptr && (e.slot != slot || j >= held.size() || held[j] != e.hashes[j])) { return false; }
        }
        return true;
    }

    void release_pages(Entry& e) {
        for (std::size_t j = 0; j < e.pages.size(); ++j) {
            HostPage* p = e.pages[j];
            if (p == nullptr || --p->refs > 0) { continue; }
            const auto it = pages_.find(e.hashes[j]);
            free_pages_.push_back(std::move(*it->second->page));
            pages_.erase(it);
        }
        e.pages.clear();
    }

    void erase(std::uint64_t id) {
        const auto it = entries_.find(id);
        Entry& e      = *it->second;
        if (const auto h = by_hash_.find(e.hashes.back()); h != by_hash_.end() && h->second == id) { by_hash_.erase(h); }
        release_pages(e);
        free_entries_.push_back(std::move(e.state));
        entries_.erase(it);
    }

    // The entry to evict: superseded ones first, then the least recently used. Never the one being inserted.
    bool evict_one() {
        const Entry* victim = nullptr;
        for (const auto& [id, e] : entries_) {
            if (e.get() == protected_) { continue; }
            if (victim == nullptr || (e->superseded != victim->superseded ? e->superseded : e->last_use < victim->last_use)) { victim = e.get(); }
        }
        if (victim == nullptr) { return false; }
        ++stats_.evicted_entries;
        if (victim->superseded) { ++stats_.superseded_evictions; }
        erase(victim->id);
        return true;
    }

    // Memory for one more object of a kind: a recycled one, a new one within the budget, or room made by freeing the
    // other kind's spares, then by evicting. A refused allocation lowers the budget to what is allocated.
    template <class T>
    std::optional<T> obtain(std::vector<T>& free, std::size_t bytes, const std::function<T()>& allocate, auto&& drop_other) {
        for (;;) {
            if (!free.empty()) {
                T t = std::move(free.back());
                free.pop_back();
                return t;
            }
            if (allocated_ + bytes <= config_.capacity_bytes) {
                try {
                    T t = allocate();
                    allocated_ += bytes;
                    return t;
                } catch (const std::exception&) {
                    config_.capacity_bytes = allocated_;
                }
            }
            if (drop_other()) { continue; }
            if (!evict_one()) { return std::nullopt; }
        }
    }
    std::optional<EntryState> obtain_entry() {
        return obtain<EntryState>(free_entries_, config_.entry_bytes, entry_allocator_, [&] {
            if (free_pages_.empty()) { return false; }
            free_pages_.pop_back();
            allocated_ -= config_.page_bytes;
            return true;
        });
    }
    std::optional<Page> obtain_page() {
        return obtain<Page>(free_pages_, config_.page_bytes, page_allocator_, [&] {
            if (free_entries_.empty()) { return false; }
            free_entries_.pop_back();
            allocated_ -= config_.entry_bytes;
            return true;
        });
    }

    Config config_;
    EntryAllocator entry_allocator_;
    PageAllocator page_allocator_;
    std::unordered_map<std::uint64_t, std::unique_ptr<Entry>> entries_;
    std::unordered_map<std::uint64_t, std::uint64_t> by_hash_;            // the hash of an entry's last page -> entry id
    std::unordered_map<std::uint64_t, std::unique_ptr<HostPage>> pages_;  // page hash -> its host copy
    std::vector<EntryState> free_entries_;
    std::vector<Page> free_pages_;
    std::vector<std::vector<std::uint64_t>> resident_; // per slot: hashes of the leading pages it holds
    const Entry* protected_ = nullptr;
    std::size_t allocated_  = 0;
    std::uint64_t tick_ = 0, next_id_ = 0;
    Stats stats_;
};

} // namespace ninfer::runtime::inkling2
