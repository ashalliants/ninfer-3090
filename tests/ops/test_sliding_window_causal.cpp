// sliding_window_attention with a causal query block and the 8192 window (Tencent DSpine draft
// head) against the naive FP64 oracle. tests/ops/test_sliding_window_attention.cpp covers the
// symmetric block at windows 2048 and 4096.

#include "ninfer/ops/sliding_window_attention.h"

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kD       = 128;
constexpr int kQHeads  = 32;
constexpr int kKVHeads = 8;
constexpr float kScale = 0.08838834764831844055f;
constexpr ops::AttentionHeadGeometry kGeometry{kD, kQHeads, kKVHeads};

constexpr ReductionCriterion kCriterion{
    .relative_l2                     = 3.95e-3,
    .gross_absolute                  = 3e-4,
    .gross_relative_to_max_reference = kBf16GrossRelativeFloor,
};

int run_case(int window, int tokens, int context_length, bool causal) {
    const std::size_t q_count   = static_cast<std::size_t>(kD) * kQHeads * tokens;
    const std::size_t qkv_count = static_cast<std::size_t>(kD) * kKVHeads * tokens;
    const std::size_t ctx_count = static_cast<std::size_t>(kD) * window * kKVHeads;
    std::vector<float> q(q_count), qk(qkv_count), qv(qkv_count), ck(ctx_count), cv(ctx_count);
    const auto seed = static_cast<unsigned>(window + tokens * 131 + context_length * 17);
    fill_uniform(q, 101u + seed, -0.35f, 0.35f);
    fill_uniform(qk, 211u + seed, -0.4f, 0.4f);
    fill_uniform(qv, 307u + seed, -0.8f, 0.8f);
    fill_uniform(ck, 401u + seed, -0.4f, 0.4f);
    fill_uniform(cv, 503u + seed, -0.8f, 0.8f);
    for (auto* v : {&q, &qk, &qv, &ck, &cv}) round_to_bf16(*v);

    const auto q_at   = [&](int d, int h, int t) { return q[d + kD * (h + kQHeads * t)]; };
    const auto kv_at  = [&](int d, int h, int t) { return d + kD * (h + kKVHeads * t); };
    const auto ctx_at = [&](int d, int h, int slot) { return d + kD * (slot + window * h); };

    std::vector<double> reference(q_count, 0.0);
    for (int token = 0; token < tokens; ++token) {
        const int position      = context_length + token;
        const int context_begin = std::max(0, position - (window - 1));
        const int context_keys  = context_length - context_begin;
        const int key_count     = context_keys + tokens;
        naive_dense_softmax_attention(
            kGeometry, 1, key_count, static_cast<double>(kScale),
            [&](int d, int h, int) { return static_cast<double>(q_at(d, h, token)); },
            [&](int d, int h, int key) {
                return key < context_keys
                           ? static_cast<double>(ck[ctx_at(d, h, (context_begin + key) % window)])
                           : static_cast<double>(qk[kv_at(d, h, key - context_keys)]);
            },
            [&](int d, int h, int key) {
                return key < context_keys
                           ? static_cast<double>(cv[ctx_at(d, h, (context_begin + key) % window)])
                           : static_cast<double>(qv[kv_at(d, h, key - context_keys)]);
            },
            [&](int, int key) { return !causal || key < context_keys || key - context_keys <= token; },
            [&](int d, int h, int, double value) { reference[d + kD * (h + kQHeads * token)] = value; });
    }

    std::vector<int> positions(tokens);
    for (int t = 0; t < tokens; ++t) positions[t] = context_length + t;
    DeviceBuffer d_q = to_device_bf16(q), d_qk = to_device_bf16(qk), d_qv = to_device_bf16(qv),
                 d_ck = to_device_bf16(ck), d_cv = to_device_bf16(cv),
                 d_pos = to_device_i32(positions), d_valid = to_device(std::vector<int>{tokens}),
                 d_lane = to_device(std::vector<int>{0});
    GuardedDeviceBuffer d_out(q_count * 2);
    d_out.fill(0x7f);
    Tensor tq(d_q.p, DType::BF16, {kD, kQHeads, tokens, 1}),
        tqk(d_qk.p, DType::BF16, {kD, kKVHeads, tokens, 1}),
        tqv(d_qv.p, DType::BF16, {kD, kKVHeads, tokens, 1}),
        tpos(d_pos.p, DType::I32, {tokens, 1}), tvalid(d_valid.p, DType::I32, {1}),
        tlane(d_lane.p, DType::I32, {1}), tout(d_out.data(), DType::BF16, {kD, kQHeads, tokens, 1});
    CyclicKVCacheLayerView context{
        .k               = Tensor(d_ck.p, DType::BF16, {kD, window, kKVHeads, 1}),
        .v               = Tensor(d_cv.p, DType::BF16, {kD, window, kKVHeads, 1}),
        .capacity        = static_cast<std::uint32_t>(window),
        .padded_capacity = static_cast<std::uint32_t>(window),
        .num_kv_heads    = kKVHeads,
        .head_dim        = kD,
        .lane_capacity   = 1,
    };
    const ops::SlidingWindowAttentionExecutionEnvelope envelope{
        0, static_cast<std::uint32_t>(context_length)};
    const auto bytes = ops::sliding_window_attention_workspace_capacity_bytes(
        kGeometry, static_cast<std::uint32_t>(window), envelope, tokens, tokens, 1);
    DeviceArena workspace(std::max<std::size_t>(bytes, 1));
    ops::sliding_window_attention(tq, tqk, tqv, tpos, tvalid, tlane, kGeometry,
                                  static_cast<std::uint32_t>(window), kScale, context, envelope,
                                  workspace, tout, nullptr, causal);
    cuda_synchronize();
    const std::string label = std::string("sliding_window ") + (causal ? "causal" : "symmetric") +
                              " W=" + std::to_string(window) + " T=" + std::to_string(tokens) +
                              " L=" + std::to_string(context_length);
    return verify_reduction(label, from_device_bf16(d_out.data(), q_count), reference,
                            kCriterion) +
           d_out.verify_guards((label + " guards").c_str());
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        int failures = 0;
        // The DSpine shapes: a 16-wide causal block over short, full and wrapped rings.
        for (const int tokens : {1, 8, 16})
            for (const int length : {5, 300, 8191, 8192, 9000}) {
                failures += run_case(8192, tokens, length, true);
            }
        // The symmetric rule at the new window, and causal at an old one (the flag is orthogonal).
        failures += run_case(8192, 16, 9000, false);
        failures += run_case(2048, 16, 3000, true);
        failures += run_case(4096, 7, 100, true);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " sliding_window_causal\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "sliding_window_causal test: " << error.what() << '\n';
        return 1;
    }
}
