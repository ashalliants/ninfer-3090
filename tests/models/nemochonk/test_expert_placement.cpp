// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// Resident expert mode's placement (models/nemochonk/execution/expert_placement.h), host only. A small fake device
// stands for the frames and slots: each holds the key whose bytes it has (or nothing), and the table is each key's
// current place. Checked:
//   * the initial placement: frames spread evenly over the banks, every other record in a slot, the spares free;
//   * every record is always in exactly one place, which holds its bytes (the table never names a place being written);
//   * a move's destination is free (no table entry names it) and is written only by that move;
//   * repeated routes of a hot set bring it into the frames, at most moves_per_call moves of each kind per boundary;
//   * random routes with copies that complete late (several boundaries later) keep every invariant, and once the
//     routes stop and the copies drain, the frames hold exactly the policy's wanted set;
//   * every record in a frame: nothing moves, every use is a hit; a placement that could not move is refused;
//   * partial residency (fewer slots than records outside the frames): the slots spread over the banks and the rest
//     stay in the file; random routes fault records in while copies are in flight, and a fault never takes a place
//     a copy reads or writes, nor a record the same call routes in that bank; unwanted records drop to the file
//     when no slot is free; every routed record is in a frame or a slot before the call reads it.

#include "models/nemochonk/execution/expert_placement.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc = ninfer::models::nemochonk;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::int32_t kEmpty = -1;

// The fake device: what each frame and slot holds, and the moves in flight.
struct Fake {
    nc::ExpertPlacement& p;
    std::vector<std::int32_t> frame_holds, slot_holds;
    std::vector<std::vector<nc::ExpertPlacement::Move>> in_flight; // batches, oldest first
    std::uint64_t max_promotions = 0, max_demotions = 0;

    explicit Fake(nc::ExpertPlacement& placement) : p(placement) {
        frame_holds.assign(p.frames(), kEmpty);
        slot_holds.assign(p.slots(), kEmpty);
        for (std::uint32_t k = 0; k < p.keys(); ++k) {
            if (p.in_frame(k)) {
                frame_holds[p.frame(k)] = static_cast<std::int32_t>(k);
            } else if (p.in_slot(k)) {
                slot_holds[p.slot(k)] = static_cast<std::int32_t>(k);
            }
        }
    }

    // Every key is in at most one place (exactly one unless the placement is partial), and that place holds its
    // bytes; no two keys share a place.
    void invariants(const std::string& when) {
        std::set<std::uint32_t> frames, slots;
        bool ok = true;
        for (std::uint32_t k = 0; k < p.keys(); ++k) {
            ok = ok && !(p.in_frame(k) && p.in_slot(k));
            if (p.in_frame(k)) {
                ok = ok && frames.insert(p.frame(k)).second && frame_holds[p.frame(k)] == static_cast<std::int32_t>(k);
            } else if (p.in_slot(k)) {
                ok = ok && slots.insert(p.slot(k)).second && slot_holds[p.slot(k)] == static_cast<std::int32_t>(k);
            } else {
                ok = ok && p.partial() && !p.moving(k);
            }
        }
        check(ok, when + ": every record in at most one place, holding its bytes (only a partial placement leaves some in the file)");
        check(frames.size() + p.free_frames() + moving_into(nc::ExpertPlacement::Kind::Promote) == p.frames(),
              when + ": frames are named, free or being filled");
        check(slots.size() + p.free_slots() + moving_into(nc::ExpertPlacement::Kind::Demote) == p.slots(),
              when + ": slots are named, free or being filled");
        if (p.partial()) {
            const std::size_t held = moving_into(nc::ExpertPlacement::Kind::Promote) + moving_into(nc::ExpertPlacement::Kind::Demote) +
                                     unsettled_count();
            check(p.held_slots() == held, when + ": the slots the moves hold are counted (in transit, freed and not settled)");
            check(held <= p.options().spare_slots + nc::ExpertPlacement::kHeldMoves * p.options().moves_per_call,
                  when + ": the moves hold no more slots than min_partial_slots allows for");
        }
    }
    // Whether a copy in flight reads or writes slot `slot` (a promotion's source, a demotion's destination).
    bool slot_in_flight(std::uint32_t slot) const {
        for (const auto& b : in_flight) {
            for (const auto& m : b) {
                if ((m.kind == nc::ExpertPlacement::Kind::Promote && m.from == slot) || (m.kind == nc::ExpertPlacement::Kind::Demote && m.to == slot)) {
                    return true;
                }
            }
        }
        return false;
    }
    // One bank's call: faults in its routed records that are in the file (the fault server's part), checking each
    // fault's choice; then every routed record must be readable.
    void call(std::uint32_t bank, const std::vector<std::int32_t>& ids, const std::string& when) {
        const std::uint32_t experts = p.keys() / static_cast<std::uint32_t>(banks);
        std::vector<std::uint64_t> routed((experts + 63) / 64, 0);
        for (const std::int32_t e : ids) {
            if (e >= 0 && static_cast<std::uint32_t>(e) < experts) { routed[static_cast<std::size_t>(e) / 64] |= 1ULL << (e % 64); }
        }
        for (const std::int32_t e : ids) {
            if (e < 0 || static_cast<std::uint32_t>(e) >= experts) { continue; }
            const std::uint32_t key = bank * experts + static_cast<std::uint32_t>(e);
            if (!p.absent(key)) { continue; }
            const auto f = p.fault(key, routed);
            check(!slot_in_flight(f.slot), when + ": a fault never takes a slot a copy reads or writes");
            check(p.in_slot(key) && p.slot(key) == f.slot, when + ": the faulted record is in its slot");
            if (f.evicted == nc::ExpertPlacement::kNoEviction) {
                check(slot_holds[f.slot] == kEmpty, when + ": a fault without an eviction takes a free slot");
                check(!unsettled.count(f.slot), when + ": a fault never takes a slot a call may still read (not settled)");
                ++free_faults;
            } else {
                const std::uint32_t victim_expert = f.evicted % experts;
                check(slot_holds[f.slot] == static_cast<std::int32_t>(f.evicted), when + ": a fault takes the slot of the record it evicts");
                check(f.evicted / experts != bank || ((routed[victim_expert / 64] >> (victim_expert % 64)) & 1U) == 0,
                      when + ": a fault never evicts a record its own call routes");
                check(p.absent(f.evicted), when + ": the evicted record is in the file");
            }
            slot_holds[f.slot] = static_cast<std::int32_t>(key); // read from the file
            ++faults;
        }
        for (const std::int32_t e : ids) {
            if (e >= 0 && static_cast<std::uint32_t>(e) < experts) {
                check(!p.absent(bank * experts + static_cast<std::uint32_t>(e)), when + ": every routed record is readable when the experts run");
            }
        }
    }
    std::uint32_t banks = 1;
    std::uint64_t faults = 0, free_faults = 0;
    // Slots completed promotions freed: released at the boundary after the next one (the calls that could read them
    // have finished by then), and until then not for a fault.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> freed, settling;
    std::map<std::uint32_t, std::uint32_t> unsettled; // slot -> its latest release
    // Freed slots not settled and still free (a demotion's destination is counted as in transit instead).
    std::size_t unsettled_count() const {
        std::size_t n = 0;
        for (const auto& [slot, release] : unsettled) { n += slot_holds[slot] == kEmpty ? 1 : 0; }
        return n;
    }
    std::size_t moving_into(nc::ExpertPlacement::Kind kind) const {
        std::size_t n = 0;
        for (const auto& b : in_flight) {
            for (const auto& m : b) { n += m.kind == kind ? 1 : 0; }
        }
        return n;
    }

    // A boundary: plan; the planned copies "run" (their destinations must not be named by any key, and get the bytes).
    void boundary(const std::string& when) {
        for (const auto& [slot, release] : settling) {
            p.settle(slot, release);
            const auto it = unsettled.find(slot);
            if (it != unsettled.end() && it->second == release) { unsettled.erase(it); }
        }
        settling = std::move(freed);
        freed.clear();
        std::vector<nc::ExpertPlacement::Move> moves;
        p.plan(moves);
        std::uint64_t promotions = 0, demotions = 0;
        for (const auto& m : moves) {
            bool named = false;
            for (std::uint32_t k = 0; k < p.keys() && m.kind != nc::ExpertPlacement::Kind::Drop; ++k) {
                named = named || (m.kind == nc::ExpertPlacement::Kind::Promote ? p.in_frame(k) && p.frame(k) == m.to
                                                                              : p.in_slot(k) && p.slot(k) == m.to);
            }
            check(!named, when + ": a move writes a place no table entry names");
            check(p.moving(m.key), when + ": a planned record is in transit");
            if (m.kind == nc::ExpertPlacement::Kind::Promote) {
                ++promotions;
                check(slot_holds[m.from] == static_cast<std::int32_t>(m.key), when + ": a promotion reads its record's slot");
                frame_holds[m.to] = static_cast<std::int32_t>(m.key);
            } else {
                ++demotions;
                check(p.partial() || m.kind == nc::ExpertPlacement::Kind::Demote, when + ": only a partial placement drops records");
                check(frame_holds[m.from] == static_cast<std::int32_t>(m.key), when + ": a demotion or drop reads its record's frame");
                if (m.kind == nc::ExpertPlacement::Kind::Demote) { slot_holds[m.to] = static_cast<std::int32_t>(m.key); }
            }
        }
        max_promotions = std::max(max_promotions, promotions);
        max_demotions  = std::max(max_demotions, demotions);
        in_flight.push_back(std::move(moves));
    }
    // The oldest batch's copies complete (published at a boundary).
    void complete_oldest() {
        if (in_flight.empty()) { return; }
        for (const auto& m : in_flight.front()) {
            p.complete(m);
            // The old place is free now: forget its bytes, so a stale read would be caught by invariants().
            if (m.kind == nc::ExpertPlacement::Kind::Promote) {
                slot_holds[m.from] = kEmpty;
                if (p.partial()) {
                    freed.emplace_back(m.from, p.release_serial(m.from));
                    unsettled[m.from] = p.release_serial(m.from);
                }
            } else {
                frame_holds[m.from] = kEmpty; // a demotion's or a drop's frame
            }
        }
        in_flight.erase(in_flight.begin());
    }
    void complete_all() {
        while (!in_flight.empty()) { complete_oldest(); }
    }
};

// A route log of `count` ids per bank (stride = count), bank b's ids from `per_bank[b]`.
std::vector<std::int32_t> log_of(const std::vector<std::vector<std::int32_t>>& per_bank, std::size_t count) {
    std::vector<std::int32_t> out(per_bank.size() * count, -1);
    for (std::size_t b = 0; b < per_bank.size(); ++b) {
        for (std::size_t i = 0; i < per_bank[b].size() && i < count; ++i) { out[b * count + i] = per_bank[b][i]; }
    }
    return out;
}

void initial() {
    nc::ExpertPlacement p({.banks = 4, .experts = 8, .frames = 10, .spare_slots = 3});
    check(p.keys() == 32 && p.frames() == 10 && p.slots() == 25, "4 x 8 records, 10 frames: 22 slots and 3 spare");
    check(nc::ExpertPlacement::slots_needed(32, 10, 3) == 25 && nc::ExpertPlacement::slots_needed(32, 32, 3) == 0 &&
              nc::ExpertPlacement::slots_needed(32, 40, 3) == 0,
          "slots_needed: every record outside a frame plus the spares; none when the frames hold every record");
    const std::uint32_t per_bank[4] = {3, 3, 2, 2};
    bool spread = true;
    for (std::uint32_t b = 0; b < 4; ++b) {
        for (std::uint32_t e = 0; e < 8; ++e) { spread = spread && p.in_frame(b * 8 + e) == (e < per_bank[b]); }
    }
    check(spread, "the frames go to each bank's lowest ids, spread evenly (3, 3, 2, 2)");
    check(p.free_frames() == 0 && p.free_slots() == 3, "every frame is used and the spare slots are free");
    for (std::uint32_t k = 0; k < p.keys(); ++k) { check(p.wanted(k) == p.in_frame(k), "the policy starts wanting what the frames hold"); }
    Fake fake(p);
    fake.invariants("initial");

    bool refused = false;
    try {
        nc::ExpertPlacement none({.banks = 2, .experts = 4, .frames = 3, .spare_slots = 0});
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "a placement with frames to swap but no spare slot is refused (it could never move)");
}

void hot_set() {
    nc::ExpertPlacement p({.banks = 2, .experts = 16, .frames = 8, .spare_slots = 2, .moves_per_call = 2, .admissions_per_call = 4});
    Fake fake(p);
    // Experts 10..13 of each bank are hot (all start in slots).
    const std::vector<std::vector<std::int32_t>> hot = {{10, 11, 12, 13}, {13, 12, 11, 10}};
    const std::vector<std::int32_t> log = log_of(hot, 4);
    for (int round = 0; round < 40; ++round) {
        fake.complete_oldest(); // copies land one boundary later
        p.observe(log, 4, 4);
        fake.boundary("hot set round " + std::to_string(round));
        fake.invariants("hot set round " + std::to_string(round));
    }
    fake.complete_all();
    bool all = true;
    for (std::uint32_t b = 0; b < 2; ++b) {
        for (std::uint32_t e = 10; e < 14; ++e) { all = all && p.in_frame(b * 16 + e); }
    }
    check(all, "a hot set routed every call ends up in the frames");
    check(fake.max_promotions <= 2 && fake.max_demotions <= 2, "at most moves_per_call moves of each kind per boundary");
    check(p.stats().promotions >= 8 && p.stats().demotions >= 8, "the hot records were promoted and others demoted for them");
    check(p.stats().hits > 0 && p.stats().routed == 40ULL * 8, "uses and hits are counted per distinct (bank, expert)");
}

void random_rounds() {
    nc::ExpertPlacement p({.banks = 3, .experts = 24, .frames = 20, .spare_slots = 4, .moves_per_call = 3, .admissions_per_call = 6});
    Fake fake(p);
    std::mt19937 rng(1234);
    // Skewed routes: low ids are hotter, so the wanted set keeps changing a little.
    std::uniform_real_distribution<double> unit(0, 1);
    for (int round = 0; round < 600; ++round) {
        std::vector<std::vector<std::int32_t>> ids(3);
        for (auto& bank : ids) {
            for (int i = 0; i < 5; ++i) { bank.push_back(static_cast<std::int32_t>(24 * unit(rng) * unit(rng))); }
            if (round % 7 == 0) { bank.push_back(-1); } // ignored
            if (round % 11 == 0) { bank.push_back(99); } // ignored
        }
        // Copies land 0 to 3 boundaries late.
        const int lands = static_cast<int>(rng() % 3);
        for (int i = 0; i < lands; ++i) { fake.complete_oldest(); }
        if (fake.in_flight.size() > 3) { fake.complete_oldest(); }
        if (round % 5 != 3) { p.observe(log_of(ids, 7), 7, 7); } // some boundaries see no log (skipped downloads)
        fake.boundary("random round " + std::to_string(round));
        fake.invariants("random round " + std::to_string(round));
        if (failures != 0) { return; }
    }
    // The routes stop: boundaries without logs until nothing moves; then the frames hold the wanted set.
    for (int i = 0; i < 200; ++i) {
        fake.complete_all();
        fake.boundary("drain");
        fake.invariants("drain");
        if (fake.in_flight.back().empty()) { break; }
    }
    fake.complete_all();
    std::uint32_t wanted = 0, matched = 0;
    for (std::uint32_t k = 0; k < p.keys(); ++k) {
        wanted += p.wanted(k) ? 1 : 0;
        matched += p.wanted(k) == p.in_frame(k) ? 1 : 0;
    }
    check(wanted == p.frames(), "the policy wants as many records as there are frames");
    check(matched == p.keys(), "after the routes stop, the frames hold exactly the wanted set");
    check(p.stats().promotions == p.stats().demotions, "with full frames every promotion took a demotion's frame");
}

void everything_resident() {
    nc::ExpertPlacement p({.banks = 2, .experts = 4, .frames = 100, .spare_slots = 4});
    check(p.frames() == 8 && p.slots() == 0, "frames beyond the records are clamped; no slots are needed");
    Fake fake(p);
    const std::vector<std::int32_t> log = log_of({{0, 1, 2}, {3, 2}}, 3);
    for (int round = 0; round < 5; ++round) {
        p.observe(log, 3, 3);
        fake.boundary("all resident");
    }
    check(fake.moving_into(nc::ExpertPlacement::Kind::Promote) == 0 && fake.moving_into(nc::ExpertPlacement::Kind::Demote) == 0,
          "nothing moves when every record is in a frame");
    check(p.stats().hits == p.stats().routed && p.stats().routed == 25, "every use is a hit");
}

void partial() {
    // 4 banks x 24 experts, 12 frames: 84 records outside them; 52 slots (2 spare) leave 34 in the file.
    const nc::ExpertPlacementOptions options{.banks = 4, .experts = 24, .frames = 12, .spare_slots = 2, .moves_per_call = 2,
                                             .admissions_per_call = 4, .slots = 52};
    check(nc::ExpertPlacement::min_partial_slots(24, 2, 2) == 35, "min_partial_slots: a bank's experts, the moves' held slots, spares and one");
    nc::ExpertPlacement p(options);
    check(p.partial() && p.slots() == 52 && p.free_slots() == 2, "a partial placement keeps its slot count and spare slots");
    std::uint32_t in_slots[4] = {0, 0, 0, 0}, absent = 0;
    for (std::uint32_t k = 0; k < p.keys(); ++k) {
        in_slots[k / 24] += p.in_slot(k) ? 1 : 0;
        absent += p.absent(k) ? 1 : 0;
    }
    check(in_slots[0] == 13 && in_slots[1] == 13 && in_slots[2] == 12 && in_slots[3] == 12 && absent == 34,
          "the filled slots spread evenly over the banks (13, 13, 12, 12), the other 34 records stay in the file");
    check(p.in_frame(2) && p.in_slot(3) && p.in_slot(15) && p.absent(16) && p.in_slot(24 + 15) && p.absent(48 + 15),
          "each bank: frames take the lowest ids (3 each), slots the next ones (13, 13, 12, 12), the rest stay in the file");
    bool refused = false;
    try {
        nc::ExpertPlacementOptions small = options;
        small.slots                      = 34;
        nc::ExpertPlacement none(small);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "a partial placement below min_partial_slots is refused");
    bool not_absent = false;
    try {
        (void)p.fault(0, std::vector<std::uint64_t>(1, 0));
    } catch (const std::logic_error&) { not_absent = true; }
    check(not_absent, "faulting a record that is not in the file is refused");

    // Random rounds: `lag` batches may be in flight before the oldest lands (copies slower than a round).
    // Rounds that end with one of the hottest records (each bank's three lowest ids) in the file.
    std::uint32_t hot_absent_rounds = 0;
    const auto hot_absent = [](const nc::ExpertPlacement& p) {
        bool any = false;
        for (std::uint32_t b = 0; b < 4; ++b) {
            for (std::uint32_t e = 0; e < 3; ++e) { any = any || p.absent(b * 24 + e); }
        }
        return any;
    };
    const auto simulate = [&](nc::ExpertPlacement& p, Fake& fake, std::size_t lag, unsigned seed, const std::string& label) {
    hot_absent_rounds = 0;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit(0, 1);
    for (int round = 0; round < 800; ++round) {
        const std::string when = label + " round " + std::to_string(round);
        std::vector<std::vector<std::int32_t>> ids(4);
        // Skewed routes, and every 50th round a wide call (a prefill chunk: most of a bank).
        const int width = round % 50 == 0 ? 20 : 5;
        for (std::uint32_t b = 0; b < 4; ++b) {
            for (int i = 0; i < width; ++i) { ids[b].push_back(static_cast<std::int32_t>(24 * unit(rng) * unit(rng))); }
            fake.call(b, ids[b], when);
        }
        fake.invariants(when);
        const int lands = static_cast<int>(rng() % 3);
        for (int i = 0; i < lands; ++i) { fake.complete_oldest(); }
        if (fake.in_flight.size() > lag) { fake.complete_oldest(); }
        p.observe(log_of(ids, 20), 20, 20);
        fake.boundary(when);
        fake.invariants(when);
        if (failures != 0) { return; }
        hot_absent_rounds += round >= 100 && hot_absent(p) ? 1 : 0;
    }
    fake.complete_all();
    fake.invariants(label + " drained");
    };
    Fake fake(p);
    fake.banks = 4;
    simulate(p, fake, 3, 77, "partial");
    if (failures != 0) { return; }
    check(fake.faults == p.stats().faults && p.stats().faults > 100, "records were faulted in, and counted");
    check(p.stats().promotions > 0 && p.stats().drops + p.stats().demotions > 0, "records moved into and out of the frames");
    // Twelve frames for twelve hot records leave no room to spare, so some are in the file now and then. Measured on
    // this seed: 165 rounds of 700; 208 with the policy before faults reused free slots and the moves were bounded,
    // 224 when faults took free slots before the demotions could, 286 when they never did unless forced.
    check(hot_absent_rounds <= 175, "after 100 warm rounds the hottest records are in the file in at most 175 of 700 rounds (" +
                                        std::to_string(hot_absent_rounds) + ")");

    // At exactly min_partial_slots, with copies lagging up to ten boundaries: the moves must never hold so many slots
    // that a fault finds nothing to evict (fault() throws then, which a real call turns into a trap).
    nc::ExpertPlacementOptions tight = options;
    tight.slots                      = nc::ExpertPlacement::min_partial_slots(24, 2, 2);
    nc::ExpertPlacement q(tight);
    Fake tight_fake(q);
    tight_fake.banks = 4;
    bool threw       = false;
    try {
        simulate(q, tight_fake, 10, 91, "tight");
    } catch (const std::runtime_error& e) {
        threw = true;
        std::fprintf(stderr, "tight: %s\n", e.what());
    }
    check(!threw && q.stats().faults > 100 && q.stats().promotions > 0,
          "at min_partial_slots with lagging copies every fault finds a victim, and records still move");
    check(tight_fake.free_faults > 0, "faults reuse free slots once they have settled");
}

} // namespace

int main() {
    initial();
    hot_set();
    random_rounds();
    everything_resident();
    partial();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nemochonk expert placement: all checks passed\n");
    return 0;
}
