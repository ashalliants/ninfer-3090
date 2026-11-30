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
// Here the global rows are kept in host pages of one chunk each, found by the chain hash of every key before the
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
// Identity is exact, never a hash alone: an entry keeps its prompt keys and compares them on every hit; a host page
// keeps its own chunk of keys, its adapters and the page before it (the chain), and is shared only when all of them
// match; a slot's residency is the keys it computed. The hashes only find candidates.
//
// Memory: evicting an entry recycles its buffers (a spare of each kind is reused before anything new is pinned), and
// the caller orders every copy into a recycled buffer after the copies that used it before (Inkling2Core: one stream,
// or the copy stream waiting on it). Memory is freed only when spares of one kind make room for the other, or when
// the pool goes; `before_free` runs first, and the caller waits there for every copy in flight.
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
    using BeforeFree     = std::function<void()>;

    struct Stats {
        std::size_t entries = 0, host_pages = 0, allocated_bytes = 0, capacity_bytes = 0;
        std::uint64_t evicted_entries = 0, superseded_evictions = 0, branch_points = 0, unsaved_pages = 0, freed_spares = 0;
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

    PrefixPool(Config config, EntryAllocator entry_allocator, PageAllocator page_allocator, BeforeFree before_free = {})
        : config_(config), entry_allocator_(std::move(entry_allocator)), page_allocator_(std::move(page_allocator)),
          before_free_(std::move(before_free)), resident_(static_cast<std::size_t>(std::max(1, config.slots))) {
        if (config_.chunk <= 0 || config_.entry_bytes == 0 || config_.page_bytes == 0) {
            throw std::invalid_argument("inkling2 prefix pool: chunk, entry and page sizes must be positive");
        }
    }
    ~PrefixPool() {
        if (before_free_ && allocated_ > 0) { before_free_(); }
    }
    PrefixPool(const PrefixPool&)            = delete;
    PrefixPool& operator=(const PrefixPool&) = delete;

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
        Stats s           = stats_;
        s.entries         = entries_.size();
        s.host_pages      = owned_.size();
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
            const auto [lo, hi] = by_hash_.equal_range(hashes[j]);
            for (auto it = lo; it != hi; ++it) {
                const Entry& e = *entries_.at(it->second);
                if (e.adapter != adapter || (need_draft && !e.has_draft) || e.keys.size() != position ||
                    !std::equal(e.keys.begin(), e.keys.end(), keys.begin()) || !usable(e, slot)) {
                    continue;
                }
                Hit hit{.entry = e.id, .position = static_cast<std::int32_t>(position), .state = &e.state, .has_draft = e.has_draft};
                for (std::size_t p = resident_pages(e, slot); p < e.pages.size(); ++p) {
                    hit.uploads.emplace_back(static_cast<std::int32_t>(p), e.pages[p]->page.get());
                }
                return hit;
            }
        }
        return std::nullopt;
    }

    // The longest run of leading pages of these keys the host already holds (a prefix another prompt shared).
    [[nodiscard]] std::size_t shared_pages(std::span<const std::uint64_t> keys, std::span<const std::uint64_t> hashes,
                                           std::uint64_t adapter) const {
        const HostPage* prev = nullptr;
        std::size_t j        = 0;
        for (; j < hashes.size() && (j + 1) * static_cast<std::size_t>(config_.chunk) <= keys.size(); ++j) {
            prev = indexed_page(keys, hashes[j], adapter, j, prev);
            if (prev == nullptr) { break; }
        }
        return j;
    }

    // Marks the entry resumed from (recency, and a second resumer makes it a branch point that is kept).
    void touch(std::uint64_t entry) {
        const auto it = entries_.find(entry);
        if (it == entries_.end()) { return; }
        Entry& e     = *it->second;
        e.last_use   = ++tick_;
        e.superseded = false;
        ++e.resumes;
    }

    // Saves the position keys.size() (a multiple of the chunk): its snapshot, and the pages below it the host does not
    // hold yet (each one a fill for the caller; a page the budget cannot hold stays device only, in `slot`).
    // `parent`: the entry this prompt resumed from, superseded by this one unless something else resumed from it too.
    // Empty when there is nothing to save (the position is already an entry `slot` can use) or no room for the snapshot.
    std::optional<Inserted> insert(std::span<const std::uint64_t> keys, std::span<const std::uint64_t> hashes, std::uint64_t adapter,
                                   bool has_draft, std::int32_t slot, std::optional<std::uint64_t> parent, bool branch_point = false) {
        const std::size_t pages = keys.size() / static_cast<std::size_t>(config_.chunk);
        if (pages == 0 || keys.size() % static_cast<std::size_t>(config_.chunk) != 0 || hashes.size() < pages) {
            throw std::invalid_argument("inkling2 prefix pool: an entry sits on a whole number of chunks");
        }
        const auto [lo, hi] = by_hash_.equal_range(hashes[pages - 1]);
        for (auto it = lo; it != hi; ++it) {
            Entry& e = *entries_.at(it->second);
            if (e.adapter == adapter && e.keys.size() == keys.size() && std::equal(e.keys.begin(), e.keys.end(), keys.begin()) &&
                (e.has_draft || !has_draft) && usable(e, slot)) {
                e.last_use = ++tick_;
                return std::nullopt;
            }
        }
        // Another slot's device-only entry for the same keys (or a hash collision) stays: this one is added beside it.
        auto entry  = std::make_unique<Entry>();
        Entry& e    = *entry;
        e.id        = ++next_id_;
        e.adapter   = adapter;
        e.has_draft = has_draft;
        e.slot      = slot;
        e.last_use  = ++tick_;
        e.keys.assign(keys.begin(), keys.end());
        e.hashes.assign(hashes.begin(), hashes.begin() + static_cast<std::ptrdiff_t>(pages));
        // The pages it shares first, so that making room for the rest never evicts them (they are referenced).
        e.pages.assign(pages, nullptr);
        held_by_insert_ = 0;
        for (std::size_t j = 0; j < pages; ++j) {
            HostPage* p = indexed_page(keys, e.hashes[j], adapter, j, j == 0 ? nullptr : e.pages[j - 1]);
            if (p == nullptr) { break; }
            e.pages[j] = p;
            ++p->refs;
            held_by_insert_ += config_.page_bytes;
        }
        protected_ = &e;
        std::optional<EntryState> state = obtain_entry();
        if (!state) {
            release_pages(e);
            protected_      = nullptr;
            held_by_insert_ = 0;
            return std::nullopt;
        }
        e.state = std::move(*state);
        held_by_insert_ += config_.entry_bytes;
        Inserted out{.entry = e.id, .state = &e.state};
        const auto chunk = static_cast<std::size_t>(config_.chunk);
        for (std::size_t j = 0; j < pages; ++j) {
            if (e.pages[j] != nullptr) { continue; }
            std::optional<Page> page = obtain_page();
            if (!page) {
                ++stats_.unsaved_pages;
                continue; // device only
            }
            auto held   = std::make_unique<HostPage>();
            HostPage& h = *held;
            h.page      = std::make_unique<Page>(std::move(*page));
            h.refs      = 1;
            h.hash      = e.hashes[j];
            h.adapter   = adapter;
            h.parent    = j == 0 ? nullptr : e.pages[j - 1];
            h.keys.assign(keys.begin() + static_cast<std::ptrdiff_t>(j * chunk), keys.begin() + static_cast<std::ptrdiff_t>((j + 1) * chunk));
            // Shared only when its whole chain is in host memory: a page after a device-only one has no chain to check
            // its prefix by.
            h.indexed = j == 0 || h.parent != nullptr;
            if (h.indexed) { page_index_.emplace(h.hash, &h); }
            e.pages[j] = &h;
            held_by_insert_ += config_.page_bytes;
            out.fills.emplace_back(static_cast<std::int32_t>(j), h.page.get());
            owned_.emplace(&h, std::move(held));
        }
        protected_      = nullptr;
        held_by_insert_ = 0;
        if (parent) {
            if (const auto it = entries_.find(*parent); it != entries_.end() && it->second->resumes <= 1 && !it->second->branch) {
                it->second->superseded = true;
            }
        }
        e.branch = branch_point;
        if (branch_point) { ++stats_.branch_points; }
        by_hash_.emplace(e.hashes.back(), e.id);
        entries_.emplace(e.id, std::move(entry));
        return out;
    }

    // What `slot` now holds on the device: the keys of its leading whole pages, computed with these adapters (a partial
    // last page is ignored). Device-only entries of the slot that no longer match are dropped: the forwards since
    // overwrote their rows.
    void set_resident(std::int32_t slot, std::span<const std::uint64_t> keys, std::uint64_t adapter) {
        auto& held        = resident_.at(static_cast<std::size_t>(slot));
        const auto chunk  = static_cast<std::size_t>(config_.chunk);
        held.adapter      = adapter;
        held.keys.assign(keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(keys.size() / chunk * chunk));
        std::vector<std::uint64_t> stale;
        for (const auto& [id, e] : entries_) {
            if (e->slot == slot && !usable(*e, slot)) { stale.push_back(id); }
        }
        for (const std::uint64_t id : stale) { erase(id); }
    }
    [[nodiscard]] std::span<const std::uint64_t> resident(std::int32_t slot) const { return resident_.at(static_cast<std::size_t>(slot)).keys; }

    // Drops an entry whose save failed (its copies never ran).
    void discard(std::uint64_t entry) {
        if (entries_.contains(entry)) { erase(entry); }
    }

private:
    struct HostPage {
        std::unique_ptr<Page> page;
        std::uint32_t refs = 0;
        std::uint64_t hash = 0, adapter = 0;
        const HostPage* parent = nullptr; // page j - 1 (null for page 0)
        std::vector<std::uint64_t> keys;  // this page's chunk of prompt keys
        bool indexed = false;             // in page_index_ (its chain is all in host memory)
    };
    struct Entry {
        std::uint64_t id = 0, adapter = 0, last_use = 0;
        std::uint32_t resumes = 0;
        std::int32_t slot = 0;            // where its device-only pages live
        bool has_draft = false, superseded = false, branch = false;
        std::vector<std::uint64_t> keys, hashes;
        std::vector<HostPage*> pages;     // null: device only
        EntryState state;
    };
    struct Resident {
        std::uint64_t adapter = 0;
        std::vector<std::uint64_t> keys;  // the keys of the slot's leading whole pages
    };

    // The indexed host page j of these keys after `prev` (page j - 1, null for j == 0): same hash, adapters, chain and
    // keys, compared in full.
    [[nodiscard]] HostPage* indexed_page(std::span<const std::uint64_t> keys, std::uint64_t hash, std::uint64_t adapter, std::size_t j,
                                         const HostPage* prev) const {
        if (j > 0 && prev == nullptr) { return nullptr; }
        const auto chunk    = static_cast<std::size_t>(config_.chunk);
        const auto [lo, hi] = page_index_.equal_range(hash);
        for (auto it = lo; it != hi; ++it) {
            HostPage* p = it->second;
            if (p->adapter == adapter && p->parent == prev &&
                std::equal(p->keys.begin(), p->keys.end(), keys.begin() + static_cast<std::ptrdiff_t>(j * chunk))) {
                return p;
            }
        }
        return nullptr;
    }

    // How many of the entry's leading pages the slot holds: the keys they were computed from, compared in full.
    [[nodiscard]] std::size_t resident_pages(const Entry& e, std::int32_t slot) const {
        const Resident& held = resident_.at(static_cast<std::size_t>(slot));
        if (held.adapter != e.adapter) { return 0; }
        const std::size_t n = std::min(held.keys.size(), e.keys.size());
        const auto diff     = std::mismatch(held.keys.begin(), held.keys.begin() + static_cast<std::ptrdiff_t>(n), e.keys.begin()).first;
        return std::min(e.pages.size(), static_cast<std::size_t>(diff - held.keys.begin()) / static_cast<std::size_t>(config_.chunk));
    }

    // Every device-only page is in its slot, and this is that slot.
    [[nodiscard]] bool usable(const Entry& e, std::int32_t slot) const {
        std::size_t end = 0; // one past the last device-only page
        for (std::size_t j = 0; j < e.pages.size(); ++j) {
            if (e.pages[j] == nullptr) { end = j + 1; }
        }
        return end == 0 || (e.slot == slot && end <= resident_pages(e, slot));
    }

    void release_pages(Entry& e) {
        for (std::size_t j = e.pages.size(); j-- > 0;) { // later pages before the pages they chain to
            HostPage* p = e.pages[j];
            if (p == nullptr || --p->refs > 0) { continue; }
            if (p->indexed) {
                const auto [lo, hi] = page_index_.equal_range(p->hash);
                for (auto it = lo; it != hi; ++it) {
                    if (it->second == p) {
                        page_index_.erase(it);
                        break;
                    }
                }
            }
            free_pages_.push_back(std::move(*p->page));
            owned_.erase(p);
        }
        e.pages.clear();
    }

    void erase(std::uint64_t id) {
        const auto it       = entries_.find(id);
        Entry& e            = *it->second;
        const auto [lo, hi] = by_hash_.equal_range(e.hashes.back());
        for (auto h = lo; h != hi; ++h) {
            if (h->second == id) {
                by_hash_.erase(h);
                break;
            }
        }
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

    // Frees one spare: no entry uses it, but a copy issued before its entry was evicted may still, so before_free first.
    template <class T> void free_spare(std::vector<T>& spares, std::size_t bytes) {
        if (before_free_) { before_free_(); }
        spares.pop_back();
        allocated_ -= bytes;
        ++stats_.freed_spares;
    }

    // Memory for one more object of a kind: a recycled one, a new one within the budget, or room made by freeing the
    // other kind's spares, then by evicting. A refused allocation lowers the budget to what is allocated. Nothing is
    // evicted for an object that could not fit even then (beside what the entry being inserted already holds).
    template <class T, class Other>
    std::optional<T> obtain(std::vector<T>& free, std::size_t bytes, const std::function<T()>& allocate, std::vector<Other>& other,
                            std::size_t other_bytes) {
        for (;;) {
            if (!free.empty()) {
                T t = std::move(free.back());
                free.pop_back();
                return t;
            }
            if (held_by_insert_ + bytes > config_.capacity_bytes) { return std::nullopt; }
            if (allocated_ + bytes <= config_.capacity_bytes) {
                try {
                    T t = allocate();
                    allocated_ += bytes;
                    return t;
                } catch (const std::exception&) {
                    config_.capacity_bytes = allocated_;
                }
            }
            if (!other.empty()) {
                free_spare(other, other_bytes);
                continue;
            }
            if (!evict_one()) { return std::nullopt; }
        }
    }
    std::optional<EntryState> obtain_entry() {
        return obtain(free_entries_, config_.entry_bytes, entry_allocator_, free_pages_, config_.page_bytes);
    }
    std::optional<Page> obtain_page() { return obtain(free_pages_, config_.page_bytes, page_allocator_, free_entries_, config_.entry_bytes); }

    Config config_;
    EntryAllocator entry_allocator_;
    PageAllocator page_allocator_;
    BeforeFree before_free_;
    std::unordered_map<std::uint64_t, std::unique_ptr<Entry>> entries_;
    std::unordered_multimap<std::uint64_t, std::uint64_t> by_hash_;        // hash of an entry's last page -> entry ids
    std::unordered_map<const HostPage*, std::unique_ptr<HostPage>> owned_; // every host page
    std::unordered_multimap<std::uint64_t, HostPage*> page_index_;         // page hash -> shareable host pages
    std::vector<EntryState> free_entries_;
    std::vector<Page> free_pages_;
    std::vector<Resident> resident_; // per slot
    const Entry* protected_ = nullptr;
    std::size_t held_by_insert_ = 0; // bytes the entry being inserted holds (its state and pages): never evicted for it
    std::size_t allocated_  = 0;
    std::uint64_t tick_ = 0, next_id_ = 0;
    Stats stats_;
};

} // namespace ninfer::runtime::inkling2
