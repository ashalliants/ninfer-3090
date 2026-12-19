#pragma once

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

struct Bf16KvLivePartition {
    int splits;
    int keys_per_split;
};

// The keys one batch row's partition covers: [begin, begin + length).
struct Bf16KvKeyRange {
    int begin;
    int length;
};

// Capture fixes capacity; producer and merge derive the same partition from
// the live row length, including ragged batches and Graph replay.
struct Bf16KvPartition {
    int capacity      = 1;
    int normal_target = 1;
    int long_target   = 1;
    int key_rows      = 32;
    // 0: global causal attention. Otherwise a query at position p sees keys
    // [max(0, p - sliding_window + 1), p], and a row's partition starts at its first live
    // query's window start rounded down to a key tile, so no split reads a key no query sees.
    int sliding_window = 0;

    __host__ __device__ static int ceil_div(int n, int d) { return (n + d - 1) / d; }

    // The partitioned key range of a row whose live positions run first..last (sequential).
    __host__ __device__ Bf16KvKeyRange row_range(int first, int last) const {
        if (sliding_window <= 0) return {0, last + 1};
        int lower = first - sliding_window + 1;
        lower     = lower < 0 ? 0 : lower - lower % key_rows;
        return {lower, last + 1 - lower};
    }

    // Upper bound on row_range().length for every row of at most `width` live columns whose last
    // position + 1 is at most `visible` (the envelope's maximum).
    int max_range(int visible, int width) const {
        if (sliding_window <= 0) return visible;
        const long long bound = static_cast<long long>(width) + sliding_window + key_rows - 2;
        return bound < visible ? static_cast<int>(bound) : visible;
    }

    __host__ __device__ Bf16KvLivePartition live(int visible) const {
        const int target  = visible >= 32768 ? long_target : normal_target;
        const int rounded = ceil_div(ceil_div(visible, target), key_rows) * key_rows;
        const int keys    = rounded < 64 ? 64 : rounded;
        return {ceil_div(visible, keys), keys};
    }

    // Between key-tile rounding points, the split count grows with length. A
    // complete target*chunk boundary reaches target; otherwise high is maximal.
    int interval_capacity(int low, int high, int target) const {
        if (low > high) return 0;
        const int boundary = high / (target * key_rows) * (target * key_rows);
        if (boundary >= low && boundary >= target * 64) return target;
        return live(high).splits;
    }
};

} // namespace ninfer::ops::detail
