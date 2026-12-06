// route_column (one column's MoE routing by one warp, src/ops/offloaded_sparse_moe/cuda/route_column.cuh): on sm_80
// and newer its picks come from route_column_redux (warp reductions over an order-preserving key), elsewhere from
// route_column_shuffle (the butterfly form it replaced). Both forms run here on the same columns and every output is
// compared bit for bit: the ids, the weights and the shared gate. The columns: random logits, all equal, a tie across
// the selection boundary, signed zeros, -inf and NaN entries, an all-NaN column, and huge and tiny magnitudes, at
// E = 256 and 512 (the two lane widths) and E = 200 (a partly filled lane), top-k 1, 8, 10 and 16.
// On a card older than sm_80 both calls run the shuffle form, so the comparison is trivially exact there.

#include "ops/offloaded_sparse_moe/cuda/route_column.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace mr = ninfer::ops::moe_routing;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Warp w routes column w; `shuffle` selects the form.
__global__ void route_kernel(const float* logits, int experts, int top_k, bool shuffle, std::int32_t* ids,
                             float* weights, float* gate) {
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int column = static_cast<int>(blockIdx.x) * (blockDim.x / 32) + warp;
    if (shuffle) {
        mr::route_column_shuffle(logits, experts, top_k, column, lane, ids, weights, gate);
    } else {
        mr::route_column(logits, experts, top_k, column, lane, ids, weights, gate);
    }
}

std::vector<float> make_columns(int experts, int columns, std::mt19937& rng) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    std::normal_distribution<float> n(0.0F, 2.0F);
    std::uniform_int_distribution<int> pick(0, experts - 1);
    std::vector<float> v(static_cast<std::size_t>(columns) * (experts + 1));
    for (int c = 0; c < columns; ++c) {
        float* col = v.data() + static_cast<std::size_t>(c) * (experts + 1);
        for (int e = 0; e <= experts; ++e) { col[e] = n(rng); }
        switch (c % 12) {
        case 0: break;                                                       // random
        case 1: for (int e = 0; e < experts; ++e) { col[e] = 0.5F; } break;  // all equal
        case 2:                                                              // ties across the boundary
            for (int e = 0; e < experts; ++e) { col[e] = static_cast<float>(e % 7); }
            break;
        case 3:                                                              // signed zeros on top
            for (int e = 0; e < experts; ++e) { col[e] = e % 2 == 0 ? -0.0F : 0.0F; }
            col[pick(rng)] = -1.0F;
            break;
        case 4:                                                              // -inf entries
            for (int e = 0; e < experts; ++e) { col[e] = e % 3 == 0 ? -inf : col[e]; }
            break;
        case 5:                                                              // NaN entries
            for (int e = 0; e < experts; ++e) { col[e] = e % 5 == 0 ? nan : col[e]; }
            break;
        case 6: for (int e = 0; e < experts; ++e) { col[e] = nan; } break;   // all NaN
        case 7:                                                              // all -inf
            for (int e = 0; e < experts; ++e) { col[e] = -inf; }
            break;
        case 8:                                                              // few finite, rest -inf
            for (int e = 0; e < experts; ++e) { col[e] = -inf; }
            for (int i = 0; i < 3; ++i) { col[pick(rng)] = n(rng); }
            break;
        case 9:                                                              // huge and tiny magnitudes
            for (int e = 0; e < experts; ++e) { col[e] = col[e] * (e % 2 == 0 ? 1e30F : 1e-30F); }
            break;
        case 10:                                                             // +inf entries
            col[pick(rng)] = inf;
            col[pick(rng)] = inf;
            break;
        default:                                                             // a few values repeated
            for (int e = 0; e < experts; ++e) { col[e] = static_cast<float>(pick(rng) % 4) - 2.0F; }
            break;
        }
    }
    return v;
}

void run(int experts, int top_k, std::mt19937& rng) {
    constexpr int kColumns = 96, kWarps = 4;
    const std::vector<float> logits = make_columns(experts, kColumns, rng);
    float* d_logits                 = nullptr;
    std::int32_t* d_ids[2]          = {};
    float* d_weights[2]             = {};
    float* d_gate[2]                = {};
    cuda_ok(cudaMalloc(&d_logits, logits.size() * 4), "logits");
    cuda_ok(cudaMemcpy(d_logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice), "upload");
    const std::size_t entries = static_cast<std::size_t>(kColumns) * top_k;
    for (int f = 0; f < 2; ++f) {
        cuda_ok(cudaMalloc(&d_ids[f], entries * 4), "ids");
        cuda_ok(cudaMalloc(&d_weights[f], entries * 4), "weights");
        cuda_ok(cudaMalloc(&d_gate[f], kColumns * 4), "gate");
        cuda_ok(cudaMemset(d_ids[f], 0xA5, entries * 4), "poison");
        cuda_ok(cudaMemset(d_weights[f], 0xA5, entries * 4), "poison");
        cuda_ok(cudaMemset(d_gate[f], 0xA5, kColumns * 4), "poison");
        route_kernel<<<kColumns / kWarps, kWarps * 32>>>(d_logits, experts, top_k, f == 1, d_ids[f], d_weights[f],
                                                         d_gate[f]);
        cuda_ok(cudaGetLastError(), "launch");
    }
    cuda_ok(cudaDeviceSynchronize(), "sync");
    std::vector<std::int32_t> ids[2];
    std::vector<float> weights[2], gate[2];
    for (int f = 0; f < 2; ++f) {
        ids[f].resize(entries);
        weights[f].resize(entries);
        gate[f].resize(kColumns);
        cuda_ok(cudaMemcpy(ids[f].data(), d_ids[f], entries * 4, cudaMemcpyDeviceToHost), "ids");
        cuda_ok(cudaMemcpy(weights[f].data(), d_weights[f], entries * 4, cudaMemcpyDeviceToHost), "weights");
        cuda_ok(cudaMemcpy(gate[f].data(), d_gate[f], kColumns * 4, cudaMemcpyDeviceToHost), "gate");
        cudaFree(d_ids[f]);
        cudaFree(d_weights[f]);
        cudaFree(d_gate[f]);
    }
    cudaFree(d_logits);
    const std::string at = "E=" + std::to_string(experts) + " k=" + std::to_string(top_k);
    for (int c = 0; c < kColumns; ++c) {
        const std::size_t o = static_cast<std::size_t>(c) * top_k;
        check(std::memcmp(ids[0].data() + o, ids[1].data() + o, top_k * 4) == 0,
              at + " column " + std::to_string(c) + " (kind " + std::to_string(c % 12) + "): ids differ");
        check(std::memcmp(weights[0].data() + o, weights[1].data() + o, top_k * 4) == 0,
              at + " column " + std::to_string(c) + " (kind " + std::to_string(c % 12) + "): weights differ");
        check(std::memcmp(&gate[0][c], &gate[1][c], 4) == 0, at + " column " + std::to_string(c) + ": gate differs");
    }
    std::printf("%s: %d columns bit for bit\n", at.c_str(), kColumns);
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(20261206U);
    for (const int experts : {256, 512, 200}) {
        for (const int top_k : {1, 8, 10, 16}) { run(experts, top_k, rng); }
    }
    std::printf(failures == 0 ? "route_column checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
