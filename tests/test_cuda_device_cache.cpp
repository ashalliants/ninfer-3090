// The per-device cache behind configure_cuda_device_once and cuda_device_value_once
// (core/device.h; CPU only, the device is passed in explicitly): each device computes its value
// once, a second device is not served the first device's value, concurrent first calls compute
// once, and a throwing computation leaves nothing cached. A process-wide `static` in its place left
// kernels unconfigured on every GPU but the first a launcher ran on.
#include "core/device.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <latch>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

void devices_are_isolated() {
    int runs           = 0;
    const auto compute = [&runs] {
        ++runs;
        return runs;
    };
    const int& first = ninfer::cuda_device_value_once_on(0, compute);
    const int& other = ninfer::cuda_device_value_once_on(1, compute);
    const int& again = ninfer::cuda_device_value_once_on(0, compute);
    check(runs == 2, "device 0, then 1, then 0 again computes once per device");
    check(first == 1 && other == 2, "each device keeps the value computed for it");
    check(&again == &first && again == 1, "returning to device 0 serves device 0's cached value");
}

void cached_path_does_not_recompute() {
    int runs           = 0;
    const auto compute = [&runs] {
        ++runs;
        return 42;
    };
    const int* first = &ninfer::cuda_device_value_once_on(3, compute);
    for (int i = 0; i < 100; ++i) {
        if (&ninfer::cuda_device_value_once_on(3, compute) != first) {
            check(false, "the cached path returns the same stored value");
            break;
        }
    }
    // An rvalue copy of the same lambda is the same callable type, so it reaches the same cache.
    auto copy = compute;
    check(&ninfer::cuda_device_value_once_on(3, std::move(copy)) == first,
          "lvalue and rvalue calls with one lambda type share a cache");
    check(runs == 1 && *first == 42, "the cached path never reruns the computation");
}

void call_sites_are_isolated() {
    const auto site_a = [] { return 1; };
    const auto site_b = [] { return 2; };
    check(ninfer::cuda_device_value_once_on(0, site_a) == 1 &&
              ninfer::cuda_device_value_once_on(0, site_b) == 2,
          "two call sites on one device keep separate values");
}

void concurrent_first_use_computes_once() {
    constexpr int kThreads = 16;
    std::atomic<int> runs{0};
    const auto compute = [&runs] {
        runs.fetch_add(1);
        // Widen the window in which a second thread could start its own computation.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        return 7;
    };
    std::latch start(kThreads);
    std::vector<const int*> seen(kThreads, nullptr);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&, i] {
            start.arrive_and_wait();
            seen[i] = &ninfer::cuda_device_value_once_on(5, compute);
        });
    }
    for (auto& thread : threads) { thread.join(); }
    check(runs.load() == 1, "concurrent first calls on one device compute once");
    bool same = true;
    for (const int* value : seen) { same = same && value == seen[0] && *value == 7; }
    check(same, "every concurrent caller sees the one computed value");
}

void a_throw_is_not_cached() {
    int runs           = 0;
    const auto compute = [&runs] {
        if (++runs == 1) { throw std::runtime_error("first attempt fails"); }
        return runs;
    };
    bool threw = false;
    try {
        (void)ninfer::cuda_device_value_once_on(0, compute);
    } catch (const std::runtime_error&) { threw = true; }
    check(threw, "a throwing computation reaches the caller");
    check(ninfer::cuda_device_value_once_on(0, compute) == 2 && runs == 2,
          "after a throw the next call computes again");
    check(ninfer::cuda_device_value_once_on(0, compute) == 2 && runs == 2,
          "the retried value is then cached");
}

} // namespace

int main() {
    devices_are_isolated();
    cached_path_does_not_recompute();
    call_sites_are_isolated();
    concurrent_first_use_computes_once();
    a_throw_is_not_cached();
    if (failures != 0) { return 1; }
    std::puts("ninfer_cuda_device_cache_test: ok");
    return 0;
}
