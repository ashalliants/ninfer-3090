// Written for NInfer-3090.
//
// Inkling-2's prefix-reuse pool (issue #666): what a host serving many users needs from it. A conversation keeps its
// cache when other requests run in between; a conversation's next turn adds only its new pages; a system prompt many
// users share is kept once and resumed from by each; a conversation's earlier turns go before anyone else's history;
// a budget too small for the rows still keeps what the device holds, as before the pool.

#include "runtime/engine/inkling2_prefix_pool.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <span>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::runtime::inkling2::prefix_page_hashes;

struct State {
    int serial = 0;
};
struct Page {
    int serial = 0;
};
using Pool = ninfer::runtime::inkling2::PrefixPool<State, Page>;

constexpr std::int32_t kChunk = 4;
constexpr std::size_t kEntry = 10, kPage = 4;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::vector<std::uint64_t> keys(std::uint64_t first, std::size_t n) {
    std::vector<std::uint64_t> k(n);
    std::iota(k.begin(), k.end(), first);
    return k;
}
std::vector<std::uint64_t> join(std::vector<std::uint64_t> a, const std::vector<std::uint64_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Fixture {
    int allocations = 0, before_free = 0;
    bool refuse     = false;
    bool collide    = false; // every page hash the same: identity must come from the keys
    Pool pool;
    explicit Fixture(std::size_t capacity, std::int32_t slots = 1, std::size_t page = kPage)
        : pool(Pool::Config{.capacity_bytes = capacity, .entry_bytes = kEntry, .page_bytes = page, .chunk = kChunk, .slots = slots},
               [this] {
                   if (refuse) { throw std::runtime_error("refused"); }
                   return State{++allocations};
               },
               [this] {
                   if (refuse) { throw std::runtime_error("refused"); }
                   return Page{++allocations};
               },
               [this] { ++before_free; }) {}

    // What Inkling2Core does for one prompt in `slot`: resume from the pool, run, keep an entry at the branch point and
    // at the last whole chunk, then the slot holds the prompt's pages. Returns the resumed position.
    struct Ran {
        std::int32_t resumed = 0;
        std::size_t uploads = 0, fills = 0;
        bool branched = false;
    };
    Ran run(const std::vector<std::uint64_t>& k, std::int32_t slot = 0, std::uint64_t adapter = 0) {
        Ran r;
        auto h = prefix_page_hashes(k, adapter, kChunk);
        if (collide) { std::fill(h.begin(), h.end(), 42U); }
        const auto hit = pool.find(k, h, adapter, false, slot);
        std::optional<std::uint64_t> parent;
        if (hit) {
            pool.touch(hit->entry);
            r.resumed = hit->position, r.uploads = hit->uploads.size(), parent = hit->entry;
        }
        pool.set_resident(slot, std::span(k).first(static_cast<std::size_t>(r.resumed)), adapter);
        const auto n       = static_cast<std::int32_t>(k.size());
        const auto keep_at = (n - 1) / kChunk * kChunk;
        const auto shared  = static_cast<std::int32_t>(pool.shared_pages(k, std::span(h).first(static_cast<std::size_t>(keep_at / kChunk)), adapter)) * kChunk;
        const auto branch  = shared > r.resumed && shared < keep_at ? shared : 0;
        for (const std::int32_t at : {branch, keep_at}) {
            if (at <= r.resumed) { continue; }
            pool.set_resident(slot, std::span(k).first(static_cast<std::size_t>(at)), adapter);
            const auto saved = pool.insert(std::span(k).first(static_cast<std::size_t>(at)), h, adapter, false, slot,
                                           at == keep_at ? parent : std::nullopt, at == branch);
            if (saved) { r.fills += saved->fills.size(); }
            r.branched = r.branched || (at == branch && saved.has_value());
        }
        pool.set_resident(slot, k, adapter);
        return r;
    }
};

} // namespace

int main() {
    // The issue's case: a chat turn, an unrelated request (a frontend's title task) in the same slot, the next turn.
    // The next turn resumes, loading the rows the unrelated request overwrote from the host.
    {
        Fixture f(1000);
        const auto chat = keys(1, 13);
        const auto first = f.run(chat);
        check(first.resumed == 0 && first.fills == 3, "a cold prompt keeps its 3 whole pages below position 12");
        f.run(keys(500, 9)); // the title request: overwrites the slot's rows from 0
        const auto next = f.run(join(chat, keys(100, 6)));
        check(next.resumed == 12, "the next turn resumes at 12 after an unrelated request: " + std::to_string(next.resumed));
        check(next.uploads == 3, "its 3 pages come back from the host: " + std::to_string(next.uploads));
        check(next.fills == 1, "it adds only its one new page: " + std::to_string(next.fills));
    }
    // Back to back in the same slot: nothing to load.
    {
        Fixture f(1000);
        const auto chat = keys(1, 13);
        f.run(chat);
        const auto next = f.run(join(chat, keys(100, 6)));
        check(next.resumed == 12 && next.uploads == 0, "back to back: resumes with every page still in the slot");
    }
    // Many users with one system prompt: the second user's prompt leaves an entry where it leaves the first's pages,
    // and every later user resumes there.
    {
        Fixture f(1000);
        const auto system = keys(1, 16);
        f.run(join(system, keys(1000, 9)));
        const auto second = f.run(join(system, keys(2000, 9)));
        check(second.resumed == 0 && second.branched, "the second user keeps an entry at the shared prefix's end");
        check(second.fills == 2, "and adds only its own pages: " + std::to_string(second.fills));
        const auto third = f.run(join(system, keys(3000, 9)));
        check(third.resumed == 16, "a third user resumes at the shared prefix: " + std::to_string(third.resumed));
        const auto fourth = f.run(join(system, keys(4000, 3)));
        check(fourth.resumed == 16, "and so does a fourth: " + std::to_string(fourth.resumed));
    }
    // A conversation's earlier turns go first: with the budget full, a new prompt evicts the superseded turn rather than
    // another user's only entry, although that one was used longer ago.
    {
        // Room for 3 entries and their pages: 3 * 10 + 6 pages * 4.
        Fixture f(3 * kEntry + 6 * kPage);
        const auto other = keys(9000, 5); // one page, entry at 4
        f.run(other);
        const auto chat = keys(1, 5);
        f.run(chat);                                   // entry at 4
        const auto turn2 = join(chat, keys(100, 4));   // entry at 8, supersedes the one at 4
        f.run(turn2);
        f.run(join(turn2, keys(200, 4)));              // entry at 12: the budget is full, someone goes
        const auto s = f.pool.stats();
        check(s.evicted_entries >= 1 && s.superseded_evictions == s.evicted_entries,
              "only superseded turns were evicted: " + std::to_string(s.evicted_entries) + " evicted, " +
                  std::to_string(s.superseded_evictions) + " superseded");
        f.run(keys(70000, 3)); // short: no entry, but it takes the slot
        check(f.run(join(other, keys(9100, 2))).resumed == 4, "the other user's entry is still there");
    }
    // An entry two continuations resumed from is a branch point: never superseded.
    {
        Fixture f(1000);
        const auto base = keys(1, 9); // entry at 8
        f.run(base);
        f.run(join(base, keys(100, 8)));
        f.run(join(base, keys(200, 8)));
        check(f.run(join(base, keys(300, 8))).resumed >= 8, "a third branch still resumes from the shared entry");
        check(f.pool.stats().superseded_evictions == 0, "nothing superseded was evicted");
    }
    // A budget with room for the snapshot but not the rows: the entry stays usable in its slot while the slot holds
    // them (the behaviour before the pool), and is dropped once another prompt overwrites them.
    {
        Fixture f(kEntry + kPage); // one entry, one page
        const auto chat = keys(1, 13); // 3 pages: only one fits
        const auto first = f.run(chat);
        check(first.fills == 1 && f.pool.stats().unsaved_pages == 2, "two pages stay device only");
        check(f.run(join(chat, keys(100, 2))).resumed == 12, "back to back the device-only pages are used");
        f.run(keys(500, 3)); // short and unrelated: overwrites the slot
        check(f.run(join(chat, keys(100, 2))).resumed == 0, "after another prompt the device-only entry is gone");
    }
    // Device-only pages are one slot's: another slot cannot use them; host pages serve any slot.
    {
        Fixture f(1000, 2);
        const auto chat = keys(1, 13);
        f.run(chat, 0);
        check(f.run(join(chat, keys(100, 3)), 1).resumed == 12, "a host entry resumes in another slot");
    }
    // Adapters key the cache; a prompt needs a position left to compute from.
    {
        Fixture f(1000);
        const auto chat = keys(1, 13);
        f.run(chat, 0, 7);
        check(f.run(chat, 0, 8).resumed == 0, "other adapters reuse nothing");
        check(f.run(keys(1, 12), 0, 7).resumed == 0, "a 12-token prompt does not resume at its own end (12)");
        check(f.run(chat, 0, 7).resumed == 12, "the 13-token prompt still does");
    }
    // A refused allocation lowers the budget to what is allocated instead of failing the request.
    {
        Fixture f(1000);
        f.run(keys(1, 9));
        f.refuse = true;
        const auto s0 = f.pool.stats();
        f.run(keys(500, 13));
        const auto s1 = f.pool.stats();
        check(s1.capacity_bytes == s0.allocated_bytes, "the budget fell to what was allocated: " + std::to_string(s1.capacity_bytes));
        check(s1.entries >= 1, "and the pool still holds an entry");
    }
    // Hash collisions never share rows or resume the wrong prompt: with every page hash equal, two prompts keep their
    // own pages and entries, and each resumes its own; a shared prefix is still found by its keys.
    {
        Fixture f(1000);
        f.collide        = true;
        const auto a     = keys(1, 13);
        const auto b     = keys(500, 13);
        const auto first = f.run(a);
        const auto other = f.run(b);
        check(first.fills == 3 && other.resumed == 0 && other.fills == 3, "a colliding prompt shares no page and resumes nothing");
        check(f.run(join(a, keys(100, 3))).resumed == 12, "the first prompt still resumes its own entry");
        check(f.run(join(b, keys(200, 3))).resumed == 12, "and so does the second");
        const auto shared = f.run(join(std::vector<std::uint64_t>(a.begin(), a.begin() + 8), keys(900, 9)));
        check(shared.branched && shared.fills == 2, "a prefix shared by keys is still found and branched under colliding hashes");
    }
    // Device-only entries are per slot: the same prompt in another slot adds its own entry beside the first slot's,
    // which that slot still resumes from.
    {
        Fixture f(2 * kEntry, 2, 1000); // snapshots only: no page ever fits, every page stays device only
        const auto chat = keys(1, 13);
        f.run(chat, 0);
        const auto in_one = f.run(join(chat, keys(100, 2)), 1);
        check(in_one.resumed == 0, "slot 1 cannot resume slot 0's device-only entry");
        check(f.run(join(chat, keys(100, 2)), 0).resumed == 12, "slot 0 still resumes its own entry after slot 1 ran the prompt");
        check(f.run(join(chat, keys(100, 2)), 1).resumed == 12, "and slot 1 resumes the entry it added");
    }
    // Memory is freed only after before_free (the caller waits for copies in flight there); recycling needs no wait.
    {
        Fixture f(kEntry + 3 * kPage);
        f.run(keys(1, 13));    // one entry and three pages: the budget is full
        f.run(keys(500, 5));   // evicts the first, reuses its entry and one page: two spare pages
        f.run(keys(900, 9));   // needs a second entry: the spare pages are freed to make room
        const auto s = f.pool.stats();
        check(s.freed_spares > 0 && f.before_free >= static_cast<int>(s.freed_spares),
              "spares were freed (" + std::to_string(s.freed_spares) + ") only after before_free (" + std::to_string(f.before_free) + ")");
    }
    // reserve_entries: refused past the budget.
    {
        Fixture f(2 * kEntry);
        bool refused = false;
        try {
            f.pool.reserve_entries(3);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "three entries do not fit a budget of two");
        f.pool.reserve_entries(2);
        check(f.pool.stats().allocated_bytes == 2 * kEntry, "two entries are pinned up front");
    }
    if (failures != 0) {
        std::fprintf(stderr, "FAIL: %d checks\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
