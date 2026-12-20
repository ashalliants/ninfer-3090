// The sampler's sorted-run merges (src/ops/kernel/sampling_device.cuh) against std::sort, on inputs chosen to break
// a wrong network: two runs merged by sampling_warp_merge_top64 (one wholly above the other, interleaved, equal
// halves, empty slots, random), and sampling_merge_runs_top64 over the fallback's 33 runs and a tile's 8, with the
// best keys placed only in the last run, only in the first, or spread at random. Exact: every key is distinct, so
// the best 64 in descending order are one answer.

#include "core/device.h"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace ninfer::ops;

namespace {

using Key = unsigned long long;

__global__ void merge_pair_kernel(Key* a, const Key* b) {
    __shared__ Key sa[64];
    __shared__ Key sb[64];
    for (int i = threadIdx.x; i < 64; i += 32) {
        sa[i] = a[i];
        sb[i] = b[i];
    }
    __syncwarp();
    sampling_warp_merge_top64(sa, sb);
    for (int i = threadIdx.x; i < 64; i += 32) { a[i] = sa[i]; }
}

__global__ void merge_runs_kernel(Key* runs, int lists) {
    extern __shared__ Key shared_runs[];
    for (int i = threadIdx.x; i < lists * 64; i += blockDim.x) { shared_runs[i] = runs[i]; }
    sampling_merge_runs_top64(shared_runs, lists); // begins and ends with __syncthreads
    for (int i = threadIdx.x; i < 64; i += blockDim.x) { runs[i] = shared_runs[i]; }
}

std::vector<Key> best64(std::vector<Key> keys) {
    std::sort(keys.begin(), keys.end(), std::greater<>());
    keys.resize(64, 0ull);
    return keys;
}

bool check(const std::string& label, const std::vector<Key>& actual, const std::vector<Key>& expected, bool quiet) {
    for (int i = 0; i < 64; ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "FAIL %s: slot %d holds %llu, expected %llu\n", label.c_str(), i, actual[i], expected[i]);
            return false;
        }
    }
    if (!quiet) { std::printf("ok %s\n", label.c_str()); }
    return true;
}

// Each run sorted descending, as the merges require.
void sort_runs(std::vector<Key>& runs) {
    for (std::size_t r = 0; r * 64 < runs.size(); ++r) {
        std::sort(runs.begin() + static_cast<std::ptrdiff_t>(r * 64),
                  runs.begin() + static_cast<std::ptrdiff_t>((r + 1) * 64), std::greater<>());
    }
}

bool pair_case(const std::string& label, std::vector<Key> a, std::vector<Key> b, bool quiet = false) {
    std::vector<Key> runs(a);
    runs.insert(runs.end(), b.begin(), b.end());
    sort_runs(runs);
    const std::vector<Key> expected = best64(runs);
    Key* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, 128 * sizeof(Key)));
    CUDA_CHECK(cudaMemcpy(device, runs.data(), 128 * sizeof(Key), cudaMemcpyHostToDevice));
    merge_pair_kernel<<<1, 32>>>(device, device + 64);
    CUDA_CHECK(cudaGetLastError());
    std::vector<Key> actual(64);
    CUDA_CHECK(cudaMemcpy(actual.data(), device, 64 * sizeof(Key), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device));
    return check("pair " + label, actual, expected, quiet);
}

bool runs_case(const std::string& label, std::vector<Key> runs, int lists, bool quiet = false) {
    sort_runs(runs);
    const std::vector<Key> expected = best64(runs);
    Key* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, runs.size() * sizeof(Key)));
    CUDA_CHECK(cudaMemcpy(device, runs.data(), runs.size() * sizeof(Key), cudaMemcpyHostToDevice));
    merge_runs_kernel<<<1, 256, runs.size() * sizeof(Key)>>>(device, lists);
    CUDA_CHECK(cudaGetLastError());
    std::vector<Key> actual(64);
    CUDA_CHECK(cudaMemcpy(actual.data(), device, 64 * sizeof(Key), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device));
    return check(std::to_string(lists) + " runs " + label, actual, expected, quiet);
}

std::vector<Key> distinct(std::size_t count, std::mt19937_64& rng) {
    std::vector<Key> keys(count);
    for (std::size_t i = 0; i < count; ++i) { keys[i] = ((rng() >> 8) << 8) | (i & 0xff) | 1ull; }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::shuffle(keys.begin(), keys.end(), rng);
    return keys;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    std::mt19937_64 rng(7);
    bool ok = true;
    std::vector<Key> low(64), high(64), odd(64), even(64);
    for (int i = 0; i < 64; ++i) {
        low[i]  = 1000 + i;
        high[i] = 5000 + i;
        even[i] = 2000 + 2 * i;
        odd[i]  = 2001 + 2 * i;
    }
    ok &= pair_case("b wholly above a", low, high);
    ok &= pair_case("a wholly above b", high, low);
    ok &= pair_case("interleaved", even, odd);
    std::vector<Key> halves_a(64), halves_b(64);
    for (int i = 0; i < 64; ++i) {
        halves_a[i] = i < 32 ? 9000 + i : 100 + i; // a's top half above all of b, its bottom below
        halves_b[i] = 4000 + i;
    }
    ok &= pair_case("straddling", halves_a, halves_b);
    std::vector<Key> sparse(64, 0ull);
    for (int i = 0; i < 20; ++i) { sparse[i] = 7000 + i; }
    ok &= pair_case("empty slots", sparse, low);
    for (int trial = 0; trial < 200 && ok; ++trial) {
        const auto keys = distinct(128, rng);
        ok &= pair_case("random " + std::to_string(trial), {keys.begin(), keys.begin() + 64},
                        {keys.begin() + 64, keys.end()}, true);
    }
    if (ok) { std::printf("ok pair random x200\n"); }

    for (const int lists : {33, 8, 2, 3, 17}) {
        std::vector<Key> last(static_cast<std::size_t>(lists) * 64), first(last.size());
        for (std::size_t i = 0; i < last.size(); ++i) {
            const bool in_last  = i >= static_cast<std::size_t>(lists - 1) * 64;
            const bool in_first = i < 64;
            last[i]             = (in_last ? 1000000 : 1000) + i;
            first[i]            = (in_first ? 1000000 : 1000) + i;
        }
        ok &= runs_case("best only in the last run", last, lists);
        ok &= runs_case("best only in the first run", first, lists);
        for (int trial = 0; trial < 50 && ok; ++trial) {
            auto keys = distinct(last.size() + 64, rng);
            keys.resize(last.size());
            ok &= runs_case("random " + std::to_string(trial), keys, lists, true);
        }
        if (ok) { std::printf("ok %d runs random x50\n", lists); }
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
