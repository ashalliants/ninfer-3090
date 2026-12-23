// HostWorkerPool and run_indexed (core/host_worker_pool.h): every index runs once whatever the
// pool, the caller works beside at most count - 1 helpers, an error stops the jobs not yet started
// and is thrown only once every helper has finished, and the pool serves the next run and shuts
// down with work queued.

#include "core/host_worker_pool.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <future>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using ninfer::HostWorkerPool;
using ninfer::run_indexed;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// Lets `expected` jobs meet: arrive() returns true once all have arrived, false after 10 s without
// them.
class Meeting {
public:
    explicit Meeting(std::size_t expected) : expected_(expected) {}

    bool arrive() {
        std::unique_lock lock(mutex_);
        ++arrived_;
        all_here_.notify_all();
        return all_here_.wait_for(lock, std::chrono::seconds(10),
                                  [&] { return arrived_ >= expected_; });
    }

private:
    std::size_t expected_, arrived_ = 0;
    std::mutex mutex_;
    std::condition_variable all_here_;
};

bool each_runs_once(HostWorkerPool* pool, std::size_t count) {
    std::vector<std::atomic<int>> runs(count);
    run_indexed(pool, count, [&](std::size_t i) { ++runs.at(i); });
    for (const auto& r : runs) {
        if (r != 1) { return false; }
    }
    return true;
}

void test_every_index_once() {
    HostWorkerPool pool(3, 3);
    for (const std::size_t count : {0, 1, 2, 3, 4, 5, 1000}) {
        check(each_runs_once(nullptr, count), "without a pool every index runs once");
        check(each_runs_once(&pool, count), "with a pool every index runs once");
    }
    bool same         = true;
    const auto caller = std::this_thread::get_id();
    run_indexed(nullptr, 8, [&](std::size_t) { same &= std::this_thread::get_id() == caller; });
    run_indexed(&pool, 1, [&](std::size_t) { same &= std::this_thread::get_id() == caller; });
    check(same, "without a pool, or with one job, the caller runs everything");
}

// Jobs that wait for each other finish only if they run at once.
void test_caller_and_helpers_work_together() {
    HostWorkerPool pool(3, 3);
    const auto threads_of = [&](std::size_t count) {
        Meeting meeting(count);
        std::mutex mutex;
        std::set<std::thread::id> threads;
        std::atomic<bool> met{true};
        run_indexed(&pool, count, [&](std::size_t) {
            {
                std::lock_guard lock(mutex);
                threads.insert(std::this_thread::get_id());
            }
            if (!meeting.arrive()) { met = false; }
        });
        check(met && threads.size() == count, "the jobs run at once, one a thread");
        check(threads.count(std::this_thread::get_id()) == 1, "the caller takes part");
    };
    threads_of(4); // the caller and the pool's three
    threads_of(2); // fewer jobs than threads
}

void test_only_needed_helpers_are_queued() {
    HostWorkerPool pool(1, 8);
    std::promise<void> release;
    std::promise<void> started;
    auto blocker = pool.submit([&] {
        started.set_value();
        release.get_future().wait();
    });
    started.get_future().wait();
    std::size_t queued = 0;
    std::atomic<int> runs{0};
    // The only thread is busy, so the caller runs both jobs while its one helper waits in the
    // queue.
    run_indexed(&pool, 2, [&](std::size_t i) {
        ++runs;
        if (i == 1) {
            queued = pool.snapshot().queued;
            release.set_value();
        }
    });
    blocker.get();
    check(queued == 1 && runs == 2, "one helper is queued for a one-thread pool");

    HostWorkerPool wide(8, 8);
    std::vector<std::promise<void>> busy(8);
    std::promise<void> go;
    const std::shared_future<void> gate = go.get_future().share();
    std::vector<std::future<void>> held;
    for (auto& b : busy) {
        held.push_back(wide.submit([&b, gate] {
            b.set_value();
            gate.wait();
        }));
    }
    for (auto& b : busy) { b.get_future().wait(); }
    run_indexed(&wide, 3, [&](std::size_t i) {
        if (i == 2) {
            queued = wide.snapshot().queued;
            go.set_value();
        }
    });
    for (auto& h : held) { h.get(); }
    check(queued == 2, "three jobs queue two helpers, not the pool's eight");
}

void test_errors() {
    HostWorkerPool pool(3, 3);
    // Four jobs run at once and one throws; the others are still running then, and must have
    // finished before the error leaves run_indexed. The jobs not yet claimed never start.
    for (HostWorkerPool* p : {&pool, static_cast<HostWorkerPool*>(nullptr)}) {
        const std::size_t together = p != nullptr ? 4 : 1;
        Meeting meeting(together);
        std::atomic<std::size_t> begun{0}, finished{0};
        std::string message;
        try {
            run_indexed(p, 100, [&](std::size_t i) {
                ++begun;
                (void)meeting.arrive();
                if (i == 0) { throw std::runtime_error("job 0 failed"); }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                ++finished;
            });
        } catch (const std::runtime_error& error) { message = error.what(); }
        check(message == "job 0 failed", "the job's own error is rethrown");
        check(begun < 100, "the error stops the jobs not yet started");
        check(finished == begun - 1, "every running job has finished when the error is thrown");
    }
    // Every job of the first round of claims fails: one error comes out, and the pool still works.
    int thrown = 0;
    try {
        run_indexed(&pool, 50, [](std::size_t) { throw std::runtime_error("all fail"); });
    } catch (const std::runtime_error&) { ++thrown; }
    check(thrown == 1, "several failing jobs throw one error");
    check(each_runs_once(&pool, 100), "the pool runs the next batch after an error");
}

void test_shutdown() {
    std::atomic<int> ran{0};
    {
        HostWorkerPool pool(2, 16);
        for (int i = 0; i < 16; ++i) {
            (void)pool.submit([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                ++ran;
            });
        }
    }
    check(ran == 16, "destroying the pool runs what was queued and joins its threads");
    { HostWorkerPool idle(4, 4); } // never used: its threads must still be woken and joined
}

} // namespace

int main() {
    test_every_index_once();
    test_caller_and_helpers_work_together();
    test_only_needed_helpers_are_queued();
    test_errors();
    test_shutdown();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all host worker pool checks passed\n");
    return 0;
}
