// hyper_connection_mix at Qwen3.8-Flash-Next's geometry (S = 4 streams of H = 2560, rank 320,
// BF16 weights), or with --shape qwen4 Qwen4-35B-A3B's (H = 2048, rank 256): a block mixer with its 4 injection rows and the final mixer without.
//
// Two timings per point, both from graph replays after an L2 flush:
//   single  one call per graph, so the time includes the graph's launch latency;
//   chained `--chain N` calls per graph (default 8), each on its own copy of the weights so no
//           call finds the previous call's weights in L2: the per-call cost inside a decode graph,
//           which is how the model issues the mixers (residual, norm and x stay L2-resident, as
//           they do there).
// GB/s counts the unique bytes of one call: both weights, the residual and x.
// --fused-read (with the int8 copies): the MoE block's read, hc_fused_read, against the Ops it fuses
// (hyper_connection_inject, the int8 mixer, projection_fp32 over the router and shared-gate rows and
// moe_route_dispatch), chained per layer as above, with E experts (512 at Flash-Next's shape, 256 at
// qwen4's) and top-k 10 or 8.
//   ninfer_benches ninfer_hyper_connection_bench [--tokens T[,T...]] [--chain N] [--shape qwen4] [--int8]
//                                                [--fused-read]
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/projection_fp32.h"
#include "ninfer_bench_common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

constexpr int kS = 4;
int kH = 2560, kRank = 320, kW = kS * kH; // --shape qwen4: H = 2048, rank 256
bool kInt8 = false;                        // --int8: the int8 copies (hc_int8_quantize) and their route
constexpr std::size_t kFlushBytes = 64ULL << 20;

Weight bf16_weight(const DeviceBuffer& data, int n, int k) {
    Weight w;
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.ndim   = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.qdata = w.payload = data.p;
    w.payload_bytes     = static_cast<std::uint64_t>(n) * k * 2;
    return w;
}

void report(const char* mode, bool inject, int tokens, const ColdTiming& timing, double bytes) {
    const double gbs = bytes / timing.median_us / 1.0e3;
    std::printf("hyper_connection_mix %-9s %-7s T=%-3d median=%8.2f us  min=%8.2f us  p95=%8.2f us  "
                "%7.1f GB/s  (%.1f%% of %.0f GB/s)\n",
                inject ? "inject" : "no-inject", mode, tokens, timing.median_us, timing.min_us,
                timing.p95_us, gbs, gbs / device_specs().dram_spec_gbs * 100.0,
                device_specs().dram_spec_gbs);
}

void run(bool inject, int tokens, int chain, L2FlushBuffer& flush, cudaStream_t stream) {
    const int down_rows = kRank + (inject ? kS : 0);
    // Weights of the model's scale, so the gates stay out of saturation.
    std::vector<std::unique_ptr<DeviceBuffer>> downs, ups;
    std::vector<Weight> dws, uws;
    for (int i = 0; i < chain; ++i) {
        downs.push_back(std::make_unique<DeviceBuffer>(
            make_bf16(static_cast<std::size_t>(down_rows) * kW, 11U + i, -0.05F, 0.05F)));
        ups.push_back(std::make_unique<DeviceBuffer>(
            make_bf16(static_cast<std::size_t>(kW) * kRank, 13U + i, -0.2F, 0.2F)));
        dws.push_back(bf16_weight(*downs.back(), down_rows, kW));
        uws.push_back(bf16_weight(*ups.back(), kW, kRank));
    }
    DeviceBuffer norm = make_f32(kW, 17U, 0.75F, 1.25F);
    DeviceBuffer r    = make_bf16(static_cast<std::size_t>(kW) * tokens, 19U, -2.0F, 2.0F);
    DeviceBuffer x    = make_zeros(static_cast<std::size_t>(kH) * tokens * 2);
    DeviceBuffer inj  = make_zeros(static_cast<std::size_t>(kS) * tokens * 4);
    WorkspaceArena ws(ops::hyper_connection_mix_workspace_capacity_bytes(
        dws[0], uws[0], ops::LinearPolicy::A16Only, kS, kRank, tokens));
    const Tensor R(r.p, DType::BF16, {kW, tokens}), w(norm.p, DType::FP32, {kW});
    Tensor X(x.p, DType::BF16, {kH, tokens}), I(inj.p, DType::FP32, {kS, tokens});
    // --int8: each weight's int8 copy (codes, then binary16 scales a 32-value group).
    std::vector<std::unique_ptr<DeviceBuffer>> copies;
    std::vector<ops::HcInt8Weights> dq, uq;
    DeviceBuffer status = make_zeros(256);
    const auto quantize = [&](const Weight& wt) {
        const std::size_t cb = ops::hc_int8_code_bytes(wt.n, wt.k), sb = ops::hc_int8_scale_bytes(wt.n, wt.k);
        copies.push_back(std::make_unique<DeviceBuffer>(make_zeros(cb)));
        auto* codes = copies.back()->p;
        copies.push_back(std::make_unique<DeviceBuffer>(make_zeros(sb)));
        auto* scales = copies.back()->p;
        ops::hc_int8_quantize(wt, {codes, cb}, {scales, sb}, {status.p, 256}, stream);
        return ops::HcInt8Weights{static_cast<const std::int8_t*>(codes), static_cast<const std::uint16_t*>(scales),
                                  static_cast<std::int32_t>(wt.n), static_cast<std::int32_t>(wt.k)};
    };
    if (kInt8) {
        for (int i = 0; i < chain; ++i) {
            dq.push_back(quantize(dws[i]));
            uq.push_back(quantize(uws[i]));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    WorkspaceArena wsq(kInt8 ? ops::hyper_connection_mix_workspace_capacity_bytes(dq[0], uq[0], kS, kRank, tokens) : 256);
    const auto call = [&](int i, cudaStream_t s) {
        if (kInt8) {
            ops::hyper_connection_mix(R, w, dq[i], uq[i], kS, kRank, 1e-6F, X, inject ? &I : nullptr, wsq, s);
            return;
        }
        ops::hyper_connection_mix(R, w, dws[i], uws[i], ops::LinearPolicy::A16Only, kS, kRank, 1e-6F,
                                  X, inject ? &I : nullptr, ws, s);
    };
    const double wb    = kInt8 ? 1.0 + 2.0 / 32 : 2.0;
    const double bytes = static_cast<double>(down_rows) * kW * wb + static_cast<double>(kW) * kRank * wb +
                         static_cast<double>(kW) * tokens * 2 + static_cast<double>(kH) * tokens * 2;
    TimedGraph single;
    single.capture(stream, [&](cudaStream_t s) { call(0, s); });
    report("single", inject, tokens, measure_cold_graph(single, flush, stream, 10, 50), bytes);
    TimedGraph chained;
    chained.capture(stream, [&](cudaStream_t s) {
        for (int i = 0; i < chain; ++i) { call(i, s); }
    });
    ColdTiming timing = measure_cold_graph(chained, flush, stream, 5, 30);
    timing.median_us /= chain;
    timing.min_us /= chain;
    timing.p95_us /= chain;
    report("chained", inject, tokens, timing, bytes);
}

// --fused-read: see the file comment.
void run_fused_read(int tokens, int chain, L2FlushBuffer& flush, cudaStream_t stream) {
    const int E = kH == 2048 ? 256 : 512, K = kH == 2048 ? 8 : 10, down_rows = kRank + kS;
    std::vector<std::unique_ptr<DeviceBuffer>> keep;
    std::vector<ops::HcInt8Weights> dq, uq;
    std::vector<Tensor> routers, shareds;
    DeviceBuffer status = make_zeros(256);
    const auto quantize = [&](const Weight& wt) {
        const std::size_t cb = ops::hc_int8_code_bytes(wt.n, wt.k), sb = ops::hc_int8_scale_bytes(wt.n, wt.k);
        keep.push_back(std::make_unique<DeviceBuffer>(make_zeros(cb)));
        auto* codes = keep.back()->p;
        keep.push_back(std::make_unique<DeviceBuffer>(make_zeros(sb)));
        auto* scales = keep.back()->p;
        ops::hc_int8_quantize(wt, {codes, cb}, {scales, sb}, {status.p, 256}, stream);
        return ops::HcInt8Weights{static_cast<const std::int8_t*>(codes), static_cast<const std::uint16_t*>(scales),
                                  static_cast<std::int32_t>(wt.n), static_cast<std::int32_t>(wt.k)};
    };
    for (int i = 0; i < chain; ++i) {
        DeviceBuffer down = make_bf16(static_cast<std::size_t>(down_rows) * kW, 11U + i, -0.05F, 0.05F);
        DeviceBuffer up   = make_bf16(static_cast<std::size_t>(kW) * kRank, 13U + i, -0.2F, 0.2F);
        dq.push_back(quantize(bf16_weight(down, down_rows, kW)));
        uq.push_back(quantize(bf16_weight(up, kW, kRank)));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        keep.push_back(std::make_unique<DeviceBuffer>(
            make_bf16(static_cast<std::size_t>(kH) * E, 23U + i, -0.05F, 0.05F)));
        routers.push_back(Tensor(keep.back()->p, DType::BF16, {kH, E}));
        keep.push_back(std::make_unique<DeviceBuffer>(make_bf16(kH, 29U + i, -0.05F, 0.05F)));
        shareds.push_back(Tensor(keep.back()->p, DType::BF16, {kH, 1}));
    }
    DeviceBuffer norm = make_f32(kW, 17U, 0.75F, 1.25F);
    DeviceBuffer r    = make_bf16(static_cast<std::size_t>(kW) * tokens, 19U, -2.0F, 2.0F);
    DeviceBuffer yb   = make_bf16(static_cast<std::size_t>(kH) * tokens, 31U, -0.5F, 0.5F);
    DeviceBuffer pinj = make_f32(static_cast<std::size_t>(kS) * tokens, 37U, -0.5F, 0.5F);
    DeviceBuffer x    = make_zeros(static_cast<std::size_t>(kH) * tokens * 2);
    DeviceBuffer inj  = make_zeros(static_cast<std::size_t>(kS) * tokens * 4);
    DeviceBuffer lg   = make_zeros(static_cast<std::size_t>(E + 1) * tokens * 4);
    DeviceBuffer ids  = make_zeros(static_cast<std::size_t>(K) * tokens * 4);
    DeviceBuffer wts  = make_zeros(static_cast<std::size_t>(K) * tokens * 4);
    DeviceBuffer sg   = make_zeros(static_cast<std::size_t>(tokens) * 4);
    DeviceBuffer disp = make_zeros(ops::moe_dispatch_bytes(E, K * tokens));
    DeviceBuffer log  = make_zeros(static_cast<std::size_t>(K) * tokens * 4);
    DeviceBuffer a8c  = make_zeros(ops::hc_fused_read_a8_code_bytes(kH, tokens));
    DeviceBuffer a8s  = make_zeros(ops::hc_fused_read_a8_scale_bytes(kH, tokens));
    Tensor R(r.p, DType::BF16, {kW, tokens});
    const Tensor w(norm.p, DType::FP32, {kW}), Y(yb.p, DType::BF16, {kH, tokens}),
        P(pinj.p, DType::FP32, {kS, tokens});
    Tensor X(x.p, DType::BF16, {kH, tokens}), I(inj.p, DType::FP32, {kS, tokens}),
        L(lg.p, DType::FP32, {E + 1, tokens});
    ops::MoeRouting routing{Tensor(ids.p, DType::I32, {K, tokens}), Tensor(wts.p, DType::FP32, {K, tokens}),
                            Tensor(sg.p, DType::FP32, {tokens})};
    ops::MoeDispatch dispatch = ops::carve_moe_dispatch(disp.p, E, K * tokens);
    WorkspaceArena ws(ops::hc_fused_read_workspace_capacity_bytes(dq[0], uq[0], kS, kRank, tokens));
    const auto composed = [&](int i, cudaStream_t s) {
        ops::hyper_connection_inject(Y, P, R, s);
        ops::hyper_connection_mix(R, w, dq[i], uq[i], kS, kRank, 1e-6F, X, &I, ws, s);
        const Tensor* rows[] = {&routers[i], &shareds[i]};
        ops::projection_fp32(X, rows, L, s);
        ops::moe_route_dispatch(L, K, routing, dispatch, static_cast<std::int32_t*>(log.p), s);
    };
    const auto fused = [&](int i, cudaStream_t s) {
        const Tensor* rows[] = {&routers[i], &shareds[i]};
        ops::HcFusedReadOutputs out{.x = X, .inject = I, .logits = L, .routing = routing, .dispatch = dispatch,
                                    .route_log = static_cast<std::int32_t*>(log.p),
                                    .a8_codes  = {a8c.p, ops::hc_fused_read_a8_code_bytes(kH, tokens)},
                                    .a8_scales = {a8s.p, ops::hc_fused_read_a8_scale_bytes(kH, tokens)}};
        ops::hc_fused_read(R, Y, P, w, dq[i], uq[i], kS, kRank, 1e-6F, rows, K, out, ws, s);
    };
    // Each composed Op alone, chained the same way.
    const char* names[] = {"inject", "mix", "projection", "route+dispatch"};
    for (int op = 0; op < 4; ++op) {
        TimedGraph g;
        g.capture(stream, [&](cudaStream_t s) {
            for (int i = 0; i < chain; ++i) {
                const Tensor* rows[] = {&routers[i], &shareds[i]};
                if (op == 0) { ops::hyper_connection_inject(Y, P, R, s); }
                if (op == 1) { ops::hyper_connection_mix(R, w, dq[i], uq[i], kS, kRank, 1e-6F, X, &I, ws, s); }
                if (op == 2) { ops::projection_fp32(X, rows, L, s); }
                if (op == 3) { ops::moe_route_dispatch(L, K, routing, dispatch, static_cast<std::int32_t*>(log.p), s); }
            }
        });
        ColdTiming t = measure_cold_graph(g, flush, stream, 5, 30);
        std::printf("  op %-15s T=%-3d median=%8.2f us\n", names[op], tokens, t.median_us / chain);
    }
    for (const bool use_fused : {false, true}) {
        TimedGraph chained;
        chained.capture(stream, [&](cudaStream_t s) {
            for (int i = 0; i < chain; ++i) { use_fused ? fused(i, s) : composed(i, s); }
        });
        ColdTiming t = measure_cold_graph(chained, flush, stream, 5, 30);
        std::printf("moe read %-8s T=%-3d E=%d K=%d  per layer median=%8.2f us  min=%8.2f us\n",
                    use_fused ? "fused" : "composed", tokens, E, K, t.median_us / chain, t.min_us / chain);
    }
}

std::vector<int> parse_tokens(const char* raw) {
    std::vector<int> result;
    const std::string text(raw);
    std::size_t begin = 0;
    while (begin < text.size()) {
        const std::size_t end = text.find(',', begin);
        result.push_back(std::stoi(text.substr(begin, end == std::string::npos ? end : end - begin)));
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    std::vector<int> tokens = {1, 2, 4, 8, 16, 17, 64};
    int chain               = 8;
    bool fused_read         = false;
    bool tokens_given       = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) {
            tokens       = parse_tokens(argv[++i]);
            tokens_given = true;
        } else if (!std::strcmp(argv[i], "--chain") && i + 1 < argc) {
            chain = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--shape") && i + 1 < argc && !std::strcmp(argv[i + 1], "qwen4")) {
            ++i;
            kH = 2048, kRank = 256, kW = kS * kH;
        } else if (!std::strcmp(argv[i], "--int8")) {
            kInt8 = true;
        } else if (!std::strcmp(argv[i], "--fused-read")) {
            fused_read = true;
        } else {
            std::fprintf(stderr, "usage: %s [--tokens T[,T...]] [--chain N] [--shape qwen4] [--int8] [--fused-read]\n",
                         argv[0]);
            return 2;
        }
    }
    if (chain < 1 || chain > 64) {
        std::fprintf(stderr, "--chain must be in [1, 64]\n");
        return 2;
    }
    if (kInt8 || fused_read) {
        // The int8 mixer and the fused read take at most kHcInt8MaxColumns columns (wider calls run on the BF16
        // weights): the default list drops its wider widths, and an explicit one is refused.
        const auto wide = [](int t) { return t > ops::kHcInt8MaxColumns; };
        if (tokens_given && std::any_of(tokens.begin(), tokens.end(), wide)) {
            std::fprintf(stderr, "--int8 and --fused-read take --tokens of at most %d\n", ops::kHcInt8MaxColumns);
            return 2;
        }
        tokens.erase(std::remove_if(tokens.begin(), tokens.end(), wide), tokens.end());
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    L2FlushBuffer flush(kFlushBytes);
    if (fused_read) {
        for (const int t : tokens) { run_fused_read(t, chain, flush, stream); }
    } else {
        for (const bool inject : {true, false}) {
            for (const int t : tokens) { run(inject, t, chain, flush, stream); }
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
