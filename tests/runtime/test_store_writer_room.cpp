// The rule for what the context store's writer may hold (store_writer_room.h): the question asked
// before the Engine worker copies an image out and the queue's own answer must agree.
#include "runtime/engine/context_store/store_memory.h"
#include "runtime/engine/context_store/store_writer_room.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::runtime;
constexpr std::uint64_t MiB = std::uint64_t{1} << 20U;
constexpr std::uint64_t GiB = std::uint64_t{1} << 30U;
constexpr std::array kKinds{StoreWrite::Idle, StoreWrite::Eviction, StoreWrite::SharedPrefix};

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// What the writer may have done by the time the copy is queued: nothing, or finished the image it
// was writing and kept its buffer as the spare, or let that buffer go.
std::array<StoreWriterLoad, 3> loads_at_the_queue(StoreWriterLoad before) {
    before.spare_bytes = 0; // the export took it
    auto kept          = before;
    kept.spare_bytes   = before.active_bytes;
    kept.active_bytes  = 0;
    auto freed         = kept;
    freed.spare_bytes  = 0;
    return {before, kept, freed};
}

// v0.26.0 stalled hosted boxes because this did not hold: an image let through was refused once
// copied, and copied again a few seconds later.
void test_an_image_let_through_is_always_taken() {
    const std::array<std::uint64_t, 7> sizes{0, 300 * MiB, 1100 * MiB, 1536 * MiB, 2 * GiB, 3 * GiB, 5 * GiB};
    const std::array<std::optional<std::uint64_t>, 4> budgets{std::nullopt, 512 * MiB, 2 * GiB, 8 * GiB};
    std::size_t let_through = 0;
    for (const auto& budget : budgets) {
        for (const auto kind : kKinds) {
            for (std::size_t images = 0; images <= 3; ++images) {
                for (const auto queued : sizes) {
                    if ((images == 0) != (queued == 0)) { continue; }
                    for (const auto active : sizes) {
                        for (const auto spare : sizes) {
                            for (const auto size : sizes) {
                                const StoreWriterLoad load{images, queued, active, spare};
                                if (!store_writer_has_room(load, kind, size, budget, 64 * GiB)) { continue; }
                                ++let_through;
                                const auto capacity = std::max(size, spare);
                                for (const auto& later : loads_at_the_queue(load)) {
                                    require(store_writer_takes(later, kind, capacity, budget),
                                            "an image let through before the copy was refused after it: size " +
                                                std::to_string(size / MiB) + " MiB, spare " +
                                                std::to_string(spare / MiB) + " MiB");
                                    require(!budget || later.held() + capacity <= *budget,
                                            "the writer went past its budget");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    require(let_through > 100, "the grid let too little through to mean anything");
}

// A model that cannot stream has no other way to store a deep session.
void test_without_a_budget_one_image_may_be_any_size() {
    for (const auto kind : kKinds) {
        require(store_writer_has_room({}, kind, 12 * GiB, std::nullopt, 0), "a deep session was kept out of the store");
        require(!store_writer_has_room({}, kind, 12 * GiB, 2 * GiB, 0), "a configured budget was not applied");
    }
}

void test_the_queue_limits_hold_without_a_budget() {
    const StoreWriterLoad two{.queued_images = 2, .queued_bytes = 2 * GiB};
    require(!store_writer_has_room(two, StoreWrite::Idle, MiB, std::nullopt, 0) &&
                !store_writer_has_room(two, StoreWrite::SharedPrefix, MiB, std::nullopt, 0),
            "a third idle image was queued");
    require(store_writer_has_room(two, StoreWrite::Eviction, 2 * GiB, std::nullopt, 0) &&
                !store_writer_has_room(two, StoreWrite::Eviction, 2 * GiB + 1, std::nullopt, 0),
            "the eviction queue's byte limit moved");
}

// Production, four 100K-150K sessions evicted within seconds: the last was dropped at a fixed 4 GiB
// and prefilled again for a minute and a half.
void test_a_burst_of_evictions_queues_while_memory_allows() {
    const StoreWriterLoad burst{.queued_images = 3, .queued_bytes = 6 * GiB, .active_bytes = 3 * GiB};
    require(store_writer_has_room(burst, StoreWrite::Eviction, 2 * GiB, std::nullopt, 10 * GiB),
            "an evicted session was dropped with memory to spare");
    require(!store_writer_has_room(burst, StoreWrite::Eviction, 2 * GiB, std::nullopt, 10 * GiB - 1),
            "the queue grew into the memory kept free");
    require(!store_writer_has_room(burst, StoreWrite::Eviction, 11 * GiB, std::nullopt, 900 * GiB),
            "the queue has no upper limit");
    require(!store_writer_has_room(burst, StoreWrite::Eviction, 2 * GiB, 8 * GiB, 900 * GiB),
            "a configured budget was passed");
    require(!store_writer_has_room(burst, StoreWrite::Idle, MiB, std::nullopt, 900 * GiB),
            "an idle write, which has a later chance, took an eviction's room");
}

void test_an_idle_refusal_does_not_cost_an_eviction() {
    const StoreWriterLoad full{.queued_images = 2, .queued_bytes = 2 * GiB};
    require(!store_writer_has_room(full, StoreWrite::Idle, GiB, std::nullopt, 0) &&
                store_writer_has_room(full, StoreWrite::Eviction, GiB, std::nullopt, 0),
            "the fixture does not separate the two kinds");
    require(!store_refusal_applies(StoreWrite::Idle, StoreWrite::Eviction),
            "a session refused while idle was not offered when evicted, its last chance");
    require(store_refusal_applies(StoreWrite::Eviction, StoreWrite::Eviction) &&
                store_refusal_applies(StoreWrite::Eviction, StoreWrite::Idle) &&
                store_refusal_applies(StoreWrite::Idle, StoreWrite::Idle),
            "a refused session was offered again during its back-off");
}

// One limit over saving and loading, whoever asks first and from whichever thread.
void test_the_store_never_holds_more_than_its_limit() {
    StoreMemory memory(8 * GiB);
    std::atomic<bool> passed{false};
    std::atomic<std::size_t> charged{0};
    std::vector<std::thread> threads;
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        threads.emplace_back([&, seed] {
            std::vector<StoreMemory::Charge> mine;
            std::uint64_t random = seed;
            for (int step = 0; step < 20'000; ++step) {
                random = random * 6364136223846793005ULL + 1442695040888963407ULL;
                if (auto charge = memory.charge((1 + (random >> 40U) % 4500) * MiB)) {
                    if ((random >> 35U) % 2 == 0) { charge->arrived(); }
                    mine.push_back(std::move(*charge));
                    ++charged;
                }
                if (memory.held() > 8 * GiB) { passed = true; }
                if (!mine.empty() && (random >> 33U) % 2 == 0) {
                    std::swap(mine.front(), mine.back()); // charges change hands with their buffers
                    mine.pop_back();
                }
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }
    require(!passed && charged > 1000, "the store went past its limit, or was never let hold anything");
    require(memory.held() == 0, "memory given back is still counted");
    require(!memory.admits(8 * GiB + 1) && memory.admits(8 * GiB), "admits() disagrees with the limit");
}

// The first copy is asked about too, and one approved but not written yet is not counted as free.
void test_every_copy_leaves_the_machine_its_reserve() {
    std::optional<std::uint64_t> available = 4 * GiB;
    StoreMemory memory(16 * GiB, [&] { return available; });
    require(!memory.charge(3 * GiB + 1), "a copy was allowed to use up the machine's memory");
    auto first = memory.charge(2 * GiB);
    require(first && !memory.charge(2 * GiB), "memory already promised was promised again");
    available = 2 * GiB; // the machine shows the first one now
    first->arrived();
    require(memory.charge(GiB).has_value(), "a written buffer was counted twice");
    available = 0;
    require(!memory.charge(MiB), "a machine with nothing left was asked for more");
    require(memory.charge(MiB, true).has_value(), "memory the start-up plan keeps was refused");
    require(!memory.charge(16 * GiB, true), "planned memory went past the limit");
    available.reset();
    require(memory.charge(3 * GiB).has_value(), "an unknown amount of memory stopped the store");
}

// The writer's idle release once emptied the spare buffer without freeing it, with its charge
// already given back: a server held a session's worth of RAM nobody counted until its next write.
void test_a_buffer_let_go_is_freed() {
    StoreMemory memory(8 * MiB);
    ExportMemory exports;
    exports.approve(std::move(*memory.charge(MiB)));
    ChargedBytes image;
    image.bytes = exports.take_buffer();
    require(image.capacity() == 0, "a new image was handed a buffer nobody approved");
    image.bytes.resize(MiB);
    image.charge = exports.take_charge();
    exports.keep(image.bytes, image.charge);
    require(exports.spare_bytes() >= MiB && image.capacity() == 0, "the written buffer was not kept");

    ChargedBytes released;
    released = exports.release_spare();
    require(memory.held() == MiB, "memory was given back before it was freed");
    released = {};
    require(released.capacity() == 0, "a released buffer kept its memory");
    require(memory.held() == 0 && exports.spare_bytes() == 0, "a freed buffer is still counted");
}

// A read waiting for memory may be let in the moment an image's charge is given back.
void test_a_queued_image_is_freed_before_its_charge() {
    StoreMemory memory(MiB);
    std::uint64_t held_when_freed = 0;
    struct Image {
        std::unique_ptr<int, std::function<void(int*)>> payload;
    };
    {
        auto queued = std::make_shared<ChargedImage<Image>>(Image{{new int, [&](int* bytes) {
                                                                       held_when_freed = memory.held();
                                                                       delete bytes;
                                                                   }}});
        queued->charge = std::move(*memory.charge(MiB));
    }
    require(held_when_freed == MiB, "a queued image's memory was given back before it was freed");
    require(memory.held() == 0, "a freed image is still counted");

    auto whole = memory.charge(MiB);
    auto part  = whole->split(MiB / 4);
    whole.reset();
    require(memory.held() == MiB / 4 && part.bytes() == MiB / 4, "a split charge does not add up");
}

// Whatever order approvals, copies, writes and releases come in, each buffer has its charge.
void test_every_export_buffer_is_paid_for() {
    StoreMemory memory(64 * MiB);
    ExportMemory exports;
    std::vector<ChargedBytes> images;
    std::uint64_t random = 7;
    std::size_t reused   = 0;
    for (int step = 0; step < 20'000; ++step) {
        random           = random * 6364136223846793005ULL + 1442695040888963407ULL;
        const auto bytes = (1 + (random >> 40U) % 32) * (MiB / 4);
        switch ((random >> 33U) % 4) {
        case 0:   // approve and copy; a spare may come back in between, and a copy may fail
        case 1: {
            (void)exports.withdraw();
            const bool reuse = exports.approve_reuse(bytes);
            reused += reuse ? 1 : 0;
            if (!reuse) {
                (void)exports.release_spare();
                auto charge = memory.charge(bytes);
                if (!charge) { break; }
                exports.approve(std::move(*charge));
            }
            if ((random >> 36U) % 8 == 0) { break; }
            if (!images.empty() && images.front().capacity() > exports.spare_bytes()) {
                exports.keep(images.front().bytes, images.front().charge);
                images.erase(images.begin());
            }
            ChargedBytes image;
            image.bytes = exports.take_buffer();
            image.bytes.clear();
            image.bytes.reserve(bytes);
            image.charge = exports.take_charge();
            images.push_back(std::move(image));
            break;
        }
        case 2:
            if (!images.empty()) {
                if (images.back().capacity() > exports.spare_bytes()) {
                    exports.keep(images.back().bytes, images.back().charge);
                }
                images.pop_back();
            }
            break;
        default: (void)exports.release_spare(); break;
        }
        std::uint64_t allocated = exports.spare_bytes();
        for (const auto& image : images) {
            require(image.charge.bytes() >= image.capacity(), "an image is larger than its charge");
            allocated += image.capacity();
        }
        require(allocated <= memory.held() && memory.held() <= 64 * MiB, "a buffer is not counted");
    }
    require(reused > 100, "the spare buffer was hardly ever used");
    images.clear();
    (void)exports.release_spare();
    (void)exports.withdraw();
    require(memory.held() == 0, "memory given back is still counted");
}

} // namespace

int main() {
    int failures   = 0;
    const auto run = [&](const char* name, void (*test)()) {
        try {
            test();
            std::cout << "ok   " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cout << "FAIL " << name << ": " << error.what() << '\n';
        }
    };
    run("an image let through is always taken", test_an_image_let_through_is_always_taken);
    run("without a budget one image may be any size", test_without_a_budget_one_image_may_be_any_size);
    run("the queue limits hold without a budget", test_the_queue_limits_hold_without_a_budget);
    run("a burst of evictions queues while memory allows", test_a_burst_of_evictions_queues_while_memory_allows);
    run("an idle refusal does not cost an eviction", test_an_idle_refusal_does_not_cost_an_eviction);
    run("the store never holds more than its limit", test_the_store_never_holds_more_than_its_limit);
    run("every copy leaves the machine its reserve", test_every_copy_leaves_the_machine_its_reserve);
    run("a buffer let go is freed", test_a_buffer_let_go_is_freed);
    run("a queued image is freed before its charge", test_a_queued_image_is_freed_before_its_charge);
    run("every export buffer is paid for", test_every_export_buffer_is_paid_for);
    return failures == 0 ? 0 : 1;
}
