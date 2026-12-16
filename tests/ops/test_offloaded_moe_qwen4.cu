// The routed experts at Qwen4-35B-A3B's expert shape [E, 2048, 512] (offloaded_moe::kQwen4A3bShape), top-8 of 256:
// moe_experts hands a call whose x is 2048 wide to the narrow route of that shape (moe_experts_narrow). Every Qwen
// record format (the Flash-Next packs' pairs, the MTP drafter's Q2_0 + Q2_0, and Unsloth's Qwen4-35B-A3B pairs) against an FP64 oracle over
// independently decoded records, and bit for bit between placements (resident, zero-copy, staged, mixed with the
// precast input) and between the two entries; widths 1, 3, 8, then 9, 64, 1024 and 4608 (jobs of more than 8 columns, several
// passes over the staged slice: no wide route is built at this shape). Routing and the combine at E = 256, k = 8.
// CPU-served misses (the miss service at this shape) bit for bit against the GPU, in one call beside staged misses and
// with a separate wait. A caller's A8 cast of x (hc_fused_read's planes: canon::a8_quantize_f32 on the host here) in
// place of the precast planes, bit for bit against the placements, at widths up to 16. Plus the refusals: an
// incomplete CPU channel, the register gate/up variant, a caller's A8 input missing a plane, K-quant downs.
//
// --small: four formats and widths 1 and 9 (seconds), plus mixed Q8 prefill when enabled.
// --only NAME: just the formats whose name contains NAME (for example q4_k+q5_k), for a profiler run.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "offloaded_moe_fixtures.h"
#include "ops/common/canonical_ggml.h"
#include "ops/offloaded_sparse_moe/cpu_share.h"
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;
namespace ops = ninfer::ops;

constexpr om::MoeShape kShape = om::kQwen4A3bShape;
constexpr int kH = kShape.hidden, kI = kShape.intermediate;
constexpr int kExperts = 256, kTopK = 8;

bool g_small = false;

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Pinned {
    std::uint8_t* host   = nullptr;
    std::uint8_t* device = nullptr;
    explicit Pinned(std::size_t bytes) {
        cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&host), bytes, cudaHostAllocMapped | cudaHostAllocPortable),
                "cudaHostAlloc");
        cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0), "cudaHostGetDevicePointer");
    }
    ~Pinned() { cudaFreeHost(host); }
    Pinned(const Pinned&)            = delete;
    Pinned& operator=(const Pinned&) = delete;
};

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
    std::vector<T> out(count);
    cuda_ok(cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return out;
}

// Every Qwen record format, the MTP drafter's Q2_0 + Q2_0, then Qwen4-35B-A3B's Q8_0 + Q8_0 (this shape only).
const std::vector<QType> kFormats = [] {
    std::vector<QType> out(std::begin(kRecordFormats), std::end(kRecordFormats));
    out.push_back(QType::GGML_REC_Q2_0_Q2_0);
    out.push_back(QType::GGML_REC_Q8_0_Q8_0);
    // Unsloth's UD-Q4_K_XL: the four K-quant pairs its layers use (and the drafter's Q5_K + Q5_K).
    out.push_back(QType::GGML_REC_Q4_K_Q5_K);
    out.push_back(QType::GGML_REC_Q5_K_Q6_K);
    out.push_back(QType::GGML_REC_Q4_K_Q6_K);
    out.push_back(QType::GGML_REC_Q5_K_Q5_K);
    // Unsloth's other mixes (UD-IQ2_S to UD-Q6_K_XL): IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K and Q6_K downs, and the
    // NextN drafters' Q4_K + Q4_K and Q6_K + Q6_K.
    for (const QType f : {QType::GGML_REC_IQ2_S_IQ3_XXS, QType::GGML_REC_IQ2_S_IQ3_S, QType::GGML_REC_IQ3_XXS_IQ3_S,
                          QType::GGML_REC_IQ3_XXS_IQ4_XS, QType::GGML_REC_IQ3_S_IQ4_XS, QType::GGML_REC_IQ3_S_Q4_K,
                          QType::GGML_REC_IQ4_XS_Q4_K, QType::GGML_REC_Q4_K_Q4_K, QType::GGML_REC_IQ4_XS_Q5_K,
                          QType::GGML_REC_Q6_K_Q6_K}) {
        out.push_back(f);
    }
    return out;
}();

std::vector<std::uint8_t> random_shape_record(QType format, std::mt19937& rng) {
    const auto g = om::record_geometry(format, kShape);
    std::vector<std::uint8_t> r(g.bytes, 0);
    const auto gu = ggml_block(g.gate_up), dn = ggml_block(g.down);
    const std::size_t gu_blocks = static_cast<std::size_t>(kI) * kH / gu.values;
    const std::size_t dn_blocks = static_cast<std::size_t>(kH) * kI / dn.values;
    fill_blocks(g.gate_up, r.data(), gu_blocks, block_scale(g.gate_up), rng);
    fill_blocks(g.gate_up, r.data() + g.up_offset, gu_blocks, block_scale(g.gate_up), rng);
    fill_blocks(g.down, r.data() + g.down_offset, dn_blocks, block_scale(g.down), rng);
    return r;
}

std::vector<std::uint16_t> random_shape_x(int columns, std::mt19937& rng) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(columns) * kH);
    for (auto& v : x) { v = bf16_bits(n(rng)); }
    std::uniform_int_distribution<int> at(0, kH - 1);
    for (int c = 0; c < columns; ++c) {
        for (int i = 0; i < 4; ++i) { x[static_cast<std::size_t>(c) * kH + at(rng)] = bf16_bits(12.0F * n(rng)); }
    }
    return x;
}

// FP64 oracle of one expert on one BF16 column at [2048, 512]: offloaded_sparse_moe.h's formula (A8 cast of x, the
// gate/up rowdots, the plain SwiGLU rounded to binary32, A8 cast of h, the down rowdot). a8 false: no casts, the
// expert's exact value (what sm_70's FP16 tensor-core route approximates, expert_hmma_sm70.h).
std::vector<double> oracle(QType format, const std::uint8_t* record, const std::uint16_t* x, bool a8 = true) {
    const auto g       = om::record_geometry(format, kShape);
    const auto span_of = [&](std::uint64_t offset, std::uint64_t bytes) {
        return std::span<const std::byte>(reinterpret_cast<const std::byte*>(record) + offset, bytes);
    };
    const auto gate = ninfer::test::ggml::decode_blocks(g.gate_up, span_of(0, g.gate_up_row_bytes * kI));
    const auto up   = ninfer::test::ggml::decode_blocks(g.gate_up, span_of(g.up_offset, g.gate_up_row_bytes * kI));
    const auto down = ninfer::test::ggml::decode_blocks(g.down, span_of(g.down_offset, g.down_row_bytes * kH));
    std::vector<float> xf(kH);
    for (int i = 0; i < kH; ++i) { xf[i] = bf16_value(x[i]); }
    std::vector<double> xa(kH);
    for (int s = 0; s < kH / 32; ++s) {
        std::int8_t q[32];
        const double d = a8_cast(xf.data() + 32 * s, 32, q);
        for (int j = 0; j < 32; ++j) { xa[32 * s + j] = a8 ? d * q[j] : xf[32 * s + j]; }
    }
    std::vector<float> h(kI);
    for (int r = 0; r < kI; ++r) {
        double gv = 0.0, uv = 0.0;
        for (int k = 0; k < kH; ++k) {
            gv += static_cast<double>(gate[static_cast<std::size_t>(r) * kH + k]) * xa[k];
            uv += static_cast<double>(up[static_cast<std::size_t>(r) * kH + k]) * xa[k];
        }
        h[r] = static_cast<float>(silu(gv) * uv);
    }
    std::vector<double> ha(kI);
    for (int s = 0; s < kI / 32; ++s) {
        std::int8_t q[32];
        const double d = a8_cast(h.data() + 32 * s, 32, q);
        for (int j = 0; j < 32; ++j) { ha[32 * s + j] = a8 ? d * q[j] : h[32 * s + j]; }
    }
    std::vector<double> y(kH);
    for (int r = 0; r < kH; ++r) {
        double sum = 0.0;
        for (int k = 0; k < kI; ++k) { sum += static_cast<double>(down[static_cast<std::size_t>(r) * kI + k]) * ha[k]; }
        y[r] = sum;
    }
    return y;
}

struct Routed {
    DeviceBuffer logits, ids, weights, shared_gate, dispatch;
    ops::MoeRouting routing;
    ops::MoeDispatch view;
    std::vector<float> host_logits;      // [E + 1][T]
    std::vector<std::int32_t> host_ids;  // [k * T]
    std::vector<float> host_weights;     // [k * T]

    Routed(int t, std::mt19937& rng)
        : logits(static_cast<std::size_t>(kExperts + 1) * t * 4), ids(static_cast<std::size_t>(kTopK) * t * 4),
          weights(static_cast<std::size_t>(kTopK) * t * 4), shared_gate(static_cast<std::size_t>(t) * 4),
          dispatch(ops::moe_dispatch_bytes(kExperts, kTopK * t)) {
        routing.ids         = Tensor(ids.p, DType::I32, {kTopK, t});
        routing.weights     = Tensor(weights.p, DType::FP32, {kTopK, t});
        routing.shared_gate = Tensor(shared_gate.p, DType::FP32, {t});
        view                = ops::carve_moe_dispatch(dispatch.p, kExperts, kTopK * t);
        std::normal_distribution<float> n(0.0F, 2.0F);
        host_logits.resize(static_cast<std::size_t>(kExperts + 1) * t);
        for (auto& v : host_logits) { v = n(rng); }
        logits.copy_from_host(host_logits.data(), host_logits.size() * 4);
        const Tensor lt(logits.p, DType::FP32, {kExperts + 1, t});
        ops::moe_route_dispatch(lt, kTopK, routing, view, nullptr, nullptr);
        cuda_ok(cudaDeviceSynchronize(), "route/dispatch");
        host_ids     = download<std::int32_t>(ids.p, static_cast<std::size_t>(kTopK) * t);
        host_weights = download<float>(weights.p, static_cast<std::size_t>(kTopK) * t);
    }
};

// The route at E = 256, k = 8: each column's ids are its 8 largest logits (ties to the lower id), in descending
// order, and the weights their softmax renormalized over the 8 (checked to FP32 accuracy).
void check_routing(const Routed& r, int columns) {
    for (int t = 0; t < columns; ++t) {
        std::vector<int> order(kExperts);
        for (int e = 0; e < kExperts; ++e) { order[e] = e; }
        const auto logit = [&](int e) { return r.host_logits[static_cast<std::size_t>(t) * (kExperts + 1) + e]; };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logit(a) > logit(b); });
        double total = 0.0;
        for (int s = 0; s < kTopK; ++s) { total += std::exp(static_cast<double>(logit(order[s]) - logit(order[0]))); }
        for (int s = 0; s < kTopK; ++s) {
            const std::size_t at = static_cast<std::size_t>(t) * kTopK + s;
            check(r.host_ids[at] == order[s], "route: column " + std::to_string(t) + " slot " + std::to_string(s) +
                                                  " is not the expected top-8 expert");
            const double want = std::exp(static_cast<double>(logit(order[s]) - logit(order[0]))) / total;
            check(std::fabs(r.host_weights[at] - want) <= 1e-5 * std::max(1.0, want),
                  "route: column " + std::to_string(t) + " slot " + std::to_string(s) + " weight differs");
        }
    }
}

struct Placement {
    const char* name;
    int resident_every; // 0: none resident, 1: all, n: every n-th
    int staging_slots;
    int zero_copy_misses;
    bool precast;
};

constexpr Placement kPlacements[] = {
    {"device", 1, 0, 0, false},
    {"zero-copy", 0, 0, 0, false},
    {"staged-4", 0, 4, 0, false},
    {"staged-8-zero-copy-2", 0, 8, 2, false},
    {"mixed-staged-3-precast", 3, 3, 0, true},
};

struct Bank {
    QType format;
    std::uint64_t stride;
    std::vector<std::vector<std::uint8_t>> records;
    std::unique_ptr<Pinned> pinned;
    std::unique_ptr<DeviceBuffer> frames;
};

Bank make_bank(QType format, std::mt19937& rng) {
    Bank b{format, 0, {}, nullptr, nullptr};
    for (int e = 0; e < kExperts; ++e) { b.records.push_back(random_shape_record(format, rng)); }
    b.stride = (om::record_geometry(format, kShape).bytes + 255) / 256 * 256;
    std::vector<std::uint8_t> flat(static_cast<std::size_t>(kExperts) * b.stride, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(flat.data() + static_cast<std::size_t>(e) * b.stride, b.records[e].data(), b.records[e].size());
    }
    b.pinned = std::make_unique<Pinned>(flat.size());
    std::memcpy(b.pinned->host, flat.data(), flat.size());
    b.frames = std::make_unique<DeviceBuffer>(flat.size());
    b.frames->copy_from_host(flat.data(), flat.size());
    return b;
}

// One call in a placement, through moe_experts (`narrow` false: the model's entry, with its workspace size) or
// moe_experts_narrow: BF16 outputs [k * T][H].
std::vector<std::uint16_t> run(const Bank& bank, const Placement& p, const Routed& r, const DeviceBuffer& x_dev,
                               int columns, bool narrow, const ops::MoeCpuChannel* cpu = nullptr,
                               bool separate_wait = false, bool caller_cast = false, bool registers = false) {
    const int max_jobs = std::min(kExperts, kTopK * columns);
    std::vector<std::int32_t> frames(kExperts, -1);
    for (int e = 0; e < kExperts; ++e) {
        if (p.resident_every > 0 && e % p.resident_every == 0) { frames[e] = e; }
    }
    DeviceBuffer d_frames(frames.size() * 4);
    d_frames.copy_from_host(frames.data(), frames.size() * 4);
    std::unique_ptr<DeviceBuffer> staging;
    if (p.staging_slots > 0) { staging = std::make_unique<DeviceBuffer>(bank.stride * p.staging_slots); }
    // registers: the register gate/up kernel, which reads the precast planes (or the caller's cast).
    const bool precast = registers ? !caller_cast : p.precast;
    const std::size_t bytes =
        narrow ? ops::moe_experts_narrow_workspace_bytes(kShape, max_jobs, kTopK * columns, columns, precast)
               : ops::moe_experts_workspace_bytes(max_jobs, kTopK * columns, columns, precast);
    DeviceBuffer workspace(bytes);
    cuda_ok(cudaMemset(workspace.p, 0xA5, workspace.bytes), "poison the workspace");
    DeviceBuffer outputs(static_cast<std::size_t>(kTopK) * columns * kH * 2);
    cuda_ok(cudaMemset(outputs.p, 0xFF, outputs.bytes), "poison the outputs");
    ops::MoeExpertSource source;
    source.format           = bank.format;
    source.frame_base       = static_cast<const std::uint8_t*>(bank.frames->p);
    source.frames           = static_cast<const std::int32_t*>(d_frames.p);
    source.host_records     = bank.pinned->device;
    source.record_stride    = bank.stride;
    source.staging_base     = staging ? static_cast<std::uint8_t*>(staging->p) : nullptr;
    source.staging_slots    = p.staging_slots;
    source.zero_copy_misses = p.zero_copy_misses;
    source.precast_input    = precast;
    if (registers) { source.gate_up_variant = ops::GateUpVariant::Registers; }
    if (cpu != nullptr) { source.cpu = *cpu; }
    // caller_cast: x's A8 cast made here, as hc_fused_read writes it beside x (codes [T][H], FP32 scales [T][H / 32]).
    std::unique_ptr<DeviceBuffer> codes, scales;
    ops::MoeA8Input input;
    if (caller_cast) {
        const std::size_t groups = static_cast<std::size_t>(columns) * kH / ops::canon::kA8Values;
        std::vector<std::uint16_t> xs(static_cast<std::size_t>(columns) * kH);
        cuda_ok(cudaMemcpy(xs.data(), x_dev.p, xs.size() * 2, cudaMemcpyDeviceToHost), "download x");
        std::vector<std::int8_t> q(groups * ops::canon::kA8Values);
        std::vector<float> d(groups);
        float v[ops::canon::kA8Values];
        for (std::size_t g = 0; g < groups; ++g) {
            for (int j = 0; j < ops::canon::kA8Values; ++j) { v[j] = bf16_value(xs[g * ops::canon::kA8Values + j]); }
            d[g] = ops::canon::a8_quantize_f32(v, q.data() + g * ops::canon::kA8Values);
        }
        codes  = std::make_unique<DeviceBuffer>(q.size());
        scales = std::make_unique<DeviceBuffer>(d.size() * 4);
        codes->copy_from_host(q.data(), q.size());
        scales->copy_from_host(d.data(), d.size() * 4);
        input = {static_cast<const std::int8_t*>(codes->p), static_cast<const float*>(scales->p)};
    }
    const Tensor x(x_dev.p, DType::BF16, {kH, columns});
    Tensor out(outputs.p, DType::BF16, {kH, kTopK * columns});
    if (narrow) {
        ops::moe_experts_narrow(kShape, x, r.view, source, kTopK, max_jobs, workspace.p, out, nullptr, !separate_wait);
    } else {
        ops::moe_experts(x, r.view, source, kTopK, max_jobs, workspace.p, out, nullptr, !separate_wait, input);
    }
    if (separate_wait) { ops::moe_experts_cpu_wait(x, r.view, source, max_jobs, workspace.p, out, nullptr); }
    cuda_ok(cudaDeviceSynchronize(), p.name);
    return download<std::uint16_t>(outputs.p, static_cast<std::size_t>(kTopK) * columns * kH);
}

// The combine at k = 8 over these outputs: y = sum of weight * output (FP32) + shared_gate * shared, against FP64.
void check_combine(const Routed& r, const std::vector<std::uint16_t>& outputs, int columns, std::mt19937& rng) {
    std::vector<std::uint16_t> shared(static_cast<std::size_t>(kH) * columns);
    std::normal_distribution<float> n(0.0F, 0.1F);
    for (auto& v : shared) { v = bf16_bits(n(rng)); }
    std::vector<float> gates(static_cast<std::size_t>(columns));
    for (auto& v : gates) { v = std::fabs(n(rng)); }
    DeviceBuffer d_out(outputs.size() * 2), d_shared(shared.size() * 2), d_y(shared.size() * 2);
    d_out.copy_from_host(outputs.data(), outputs.size() * 2);
    d_shared.copy_from_host(shared.data(), shared.size() * 2);
    cuda_ok(cudaMemcpy(r.shared_gate.p, gates.data(), gates.size() * 4, cudaMemcpyHostToDevice), "gates");
    const Tensor o(d_out.p, DType::BF16, {kH, kTopK * columns});
    const Tensor sh(d_shared.p, DType::BF16, {kH, columns});
    Tensor y(d_y.p, DType::BF16, {kH, columns});
    ops::moe_combine(o, r.routing, sh, y, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "combine");
    const auto got = download<std::uint16_t>(d_y.p, shared.size());
    for (int t = 0; t < columns; ++t) {
        std::vector<double> want(kH);
        for (int i = 0; i < kH; ++i) {
            double v = static_cast<double>(gates[t]) * bf16_value(shared[static_cast<std::size_t>(t) * kH + i]);
            for (int s = 0; s < kTopK; ++s) {
                v += static_cast<double>(r.host_weights[static_cast<std::size_t>(t) * kTopK + s]) *
                     bf16_value(outputs[(static_cast<std::size_t>(t) * kTopK + s) * kH + i]);
            }
            want[i] = v;
        }
        const auto c = measure(std::span<const std::uint16_t>(got).subspan(static_cast<std::size_t>(t) * kH, kH), want);
        check(accept(c), "combine at k = 8: column " + std::to_string(t) + " differs from FP64");
    }
}

void test_hybrid_prefill(const Bank& bank, std::mt19937& rng) {
    constexpr int columns = 128;
    constexpr int max_jobs = 64;
    constexpr int max_job_columns = 16;
    const Placement& placement = kPlacements[4];
    const Routed routing(columns, rng);
    const auto x = random_shape_x(columns, rng);
    DeviceBuffer x_dev(x.size() * sizeof(x[0]));
    x_dev.copy_from_host(x.data(), x.size() * sizeof(x[0]));

    om::CpuMissService::Options options;
    options.workers = 4;
    options.max_jobs = max_jobs;
    options.max_columns = columns;
    options.max_job_columns = max_job_columns;
    options.shape = kShape;
    om::CpuMissService service({{bank.pinned->host, bank.stride, bank.format}}, options);
    auto channel = service.channel(0);
    channel.share_num = 3;
    channel.share_den = 5;

    const auto gpu = run(bank, placement, routing, x_dev, columns, true);
    const auto hybrid = run(bank, placement, routing, x_dev, columns, true, &channel, true);
    check(service.failure().empty(), "hybrid prefill: " + service.failure());
    std::vector<std::int32_t> widths(kExperts, 0), jobs, rows;
    std::vector<std::uint8_t> resident(kExperts), cpu(kExperts);
    for (const int expert : routing.host_ids) { ++widths[expert]; }
    for (int expert = 0; expert < kExperts; ++expert) {
        resident[expert] = expert % placement.resident_every == 0;
        if (widths[expert] == 0) { continue; }
        jobs.push_back(expert);
        rows.push_back(widths[expert]);
    }
    const auto chosen = om::select_prefill_cpu_jobs(jobs, rows, resident, 3, 5, max_job_columns, max_jobs);
    check(!chosen.empty() && chosen.size() < jobs.size(), "hybrid prefill needs both CPU and GPU jobs");
    std::uint64_t cpu_slots = 0;
    for (const int job : chosen) {
        cpu[jobs[job]] = 1;
        cpu_slots += (rows[job] + om::kMaxColumns - 1) / om::kMaxColumns;
    }
    check(service.served_experts() == cpu_slots, "hybrid prefill CPU service missed its job count");
    int gpu_entries = 0, cpu_entries = 0;
    for (std::size_t entry = 0; entry < routing.host_ids.size(); ++entry) {
        const int expert = routing.host_ids[entry];
        const std::size_t offset = entry * kH;
        const auto actual = std::span<const std::uint16_t>(hybrid).subspan(offset, kH);
        if (cpu[expert]) {
            const auto* xc = x.data() + (entry / kTopK) * kH;
            const auto want = oracle(bank.format, bank.records[expert].data(), xc);
            check(accept(measure(actual, want)), "hybrid prefill CPU entry differs from its A8 oracle");
            ++cpu_entries;
        } else {
            check(std::equal(actual.begin(), actual.end(), gpu.begin() + offset),
                  "hybrid prefill GPU entry differs from its tensor-core run");
            ++gpu_entries;
        }
    }
    std::printf("Q8 hybrid prefill T=%d: %d CPU entries vs FP64 A8, %d GPU entries bit-identical\n",
                columns, cpu_entries, gpu_entries);
}

void test_format(QType format, std::mt19937& rng) {
    const Bank bank = make_bank(format, rng);
    // CPU-served misses (Qwen4-35B-A3B's --cpu-verify-misses): the miss service over this bank, every miss offered
    // to the CPU (no PCIe share) up to 4 jobs a call, the rest staged on the GPU in the same call.
    om::CpuMissService::Options cpu_options;
    cpu_options.workers      = 4;
    cpu_options.max_jobs     = 4;
    cpu_options.max_columns  = 64;
    cpu_options.pcie_divisor = 0;
    cpu_options.shape        = kShape;
    om::CpuMissService service({{bank.pinned->host, bank.stride, format}}, cpu_options);
    const ops::MoeCpuChannel channel = service.channel(0);
    const std::uint64_t served_before = service.served_experts();
    const std::vector<int> widths = g_small ? std::vector<int>{1, 9} : std::vector<int>{1, 3, 8, 9, 64, 1024, 4608};
    for (const int columns : widths) {
        const Routed r(columns, rng);
        check_routing(r, columns);
        const auto x = random_shape_x(columns, rng);
        DeviceBuffer x_dev(x.size() * 2);
        x_dev.copy_from_host(x.data(), x.size() * 2);
        std::vector<std::vector<std::uint16_t>> results;
        std::vector<std::string> names;
        for (const Placement& p : kPlacements) {
            results.push_back(run(bank, p, r, x_dev, columns, false));
            names.emplace_back(p.name);
        }
        results.push_back(run(bank, kPlacements[2], r, x_dev, columns, true));
        names.emplace_back("moe_experts_narrow staged-4");
        results.push_back(run(bank, kPlacements[2], r, x_dev, columns, false, &channel));
        names.emplace_back("staged-4 + CPU misses");
        results.push_back(run(bank, kPlacements[1], r, x_dev, columns, true, &channel, /*separate_wait=*/true));
        names.emplace_back("zero-copy + CPU misses, separate wait");
        const std::size_t cpu_end = results.size(); // the CPU-served runs end here
        // The caller's cast (the fused read's widths: at most 16 columns), staged with zero-copy misses.
        const bool cast_run = columns <= 16;
        if (cast_run) {
            results.push_back(run(bank, kPlacements[3], r, x_dev, columns, false, nullptr, false, /*caller_cast=*/true));
            names.emplace_back("staged-8-zero-copy-2 with the caller's A8 cast");
        }
        // The register gate/up kernel: through moe_experts and the narrow route on the precast planes, and on the
        // caller's cast.
        results.push_back(run(bank, kPlacements[4], r, x_dev, columns, false, nullptr, false, false, /*registers=*/true));
        names.emplace_back("registers, mixed-staged-3-precast");
        results.push_back(run(bank, kPlacements[2], r, x_dev, columns, true, nullptr, false, false, /*registers=*/true));
        names.emplace_back("moe_experts_narrow registers, staged-4 precast");
        if (cast_run) {
            results.push_back(run(bank, kPlacements[3], r, x_dev, columns, false, nullptr, false, true, /*registers=*/true));
            names.emplace_back("registers with the caller's A8 cast");
        }
        check(service.failure().empty(), "the CPU miss service failed: " + service.failure());
        // On sm_70 a call this wide runs the FP16 tensor-core kernels unless the CPU serves misses: the placements
        // agree bit for bit among themselves, the CPU-served runs among themselves (canonical, as narrower calls).
        const auto parts      = om::record_geometry(format, kShape);
        const bool tensor     = om::hmma::enabled() && columns >= om::hmma::kMinColumns &&
                                om::hmma::serves(parts.gate_up, parts.down);
        const std::size_t cpu = std::size(kPlacements) + 1; // the first CPU-served run
        // The CPU serves calls of at most max_columns: a wider call's "CPU-served" runs are tensor-core runs too, and
        // no run is canonical.
        const bool cpu_canonical = columns <= static_cast<int>(cpu_options.max_columns);
        const bool split         = tensor && cpu_canonical;
        for (std::size_t i = 1; i < results.size(); ++i) {
            const std::size_t ref  = split && i >= cpu && i < cpu_end ? cpu : 0;
            if (i == ref) { continue; }
            const std::string& name = names[i];
            check(results[i] == results[ref], std::string(format_name(format)) + ": " + name + " differs from " +
                                                  (ref == 0 ? kPlacements[0].name : "staged-4 + CPU misses") +
                                                  " at T=" + std::to_string(columns));
        }
        // FP64 on the first column's slots and the last column's first.
        std::map<int, int> sample;
        for (int slot = 0; slot < kTopK; ++slot) { sample[slot] = 1; }
        sample[(columns - 1) * kTopK] = 1;
        double worst_norm = 0.0, worst_elem = 0.0, worst_tc_norm = 0.0;
        for (const auto& [entry, unused] : sample) {
            (void)unused;
            const int expert = r.host_ids[entry], column = entry / kTopK;
            const std::uint16_t* xc = x.data() + static_cast<std::size_t>(column) * kH;
            const auto got = [&](std::size_t run) {
                return std::span<const std::uint16_t>(results[run]).subspan(static_cast<std::size_t>(entry) * kH, kH);
            };
            // The canonical route against the A8 formula; the tensor-core route against the exact value, within
            // FP16's rounding of x, the weights and h (and the BF16 output), well inside the A8 cast's error.
            // The canonical run (the CPU-served one at a tensor-core width) against the A8 formula; with no canonical
            // run, the tensor-core run against the exact value. The tensor-core route replaces the A8 one, so it may
            // be no further from the exact value than the A8 formula itself is, plus twice the BF16 output's rounding
            // floor (~1.7e-3 normwise, which every route measures): FP16's rounding of x, the weights and h, but not a
            // wrong column. (A cancelling entry magnifies both: one at T = 4608 measures 6.2e-3, its A8 formula more.)
            const auto exact = oracle(format, bank.records[expert].data(), xc, false);
            double a8_gap = 0.0;
            if (tensor) {
                const auto a8 = oracle(format, bank.records[expert].data(), xc, true);
                double diff = 0.0, norm = 0.0;
                for (std::size_t i = 0; i < exact.size(); ++i) {
                    diff += (a8[i] - exact[i]) * (a8[i] - exact[i]);
                    norm += exact[i] * exact[i];
                }
                a8_gap = norm > 0.0 ? std::sqrt(diff / norm) : 0.0;
            }
            const double tc_bound = a8_gap + 0x1p-8;
            const bool canonical = !tensor || split;
            const auto c = measure(got(split ? cpu : 0), canonical ? oracle(format, bank.records[expert].data(), xc) : exact);
            check(canonical ? accept(c) : c.finite && c.normwise <= tc_bound,
                  std::string(format_name(format)) + ": entry " + std::to_string(entry) + " T=" +
                                 std::to_string(columns) + " is outside its criterion against FP64 (normwise " +
                                 std::to_string(c.normwise) + ", worst " + std::to_string(c.worst) + ")");
            if (tensor) {
                const auto t = measure(got(0), exact);
                check(t.finite && t.normwise <= tc_bound,
                      std::string(format_name(format)) + ": entry " + std::to_string(entry) + " T=" +
                          std::to_string(columns) + ": the tensor-core route is outside FP16's criterion against FP64 "
                          "(normwise " + std::to_string(t.normwise) + ", worst " + std::to_string(t.worst) + ")");
                worst_tc_norm = std::max(worst_tc_norm, t.normwise);
            }
            worst_norm = std::max(worst_norm, c.normwise);
            worst_elem = std::max(worst_elem, c.worst);
        }
        check_combine(r, results[0], columns, rng);
        std::printf("%-16s T=%-2d %zu runs bit-identical; %zu entries vs FP64: normwise %.2e, worst %.2e; combine ok\n",
                    format_name(format), columns, results.size(), sample.size(), worst_norm, worst_elem);
        if (tensor) { std::printf("%-16s T=%-2d tensor cores vs exact FP64: normwise %.2e\n", format_name(format), columns, worst_tc_norm); }
    }
    // The CPU really served some (a run that silently kept every miss on the GPU would pass the comparison).
    check(service.served_experts() > served_before, std::string(format_name(format)) + ": the CPU served no expert");
    std::printf("%-16s CPU-served misses: %llu experts, bit-identical to the GPU\n", format_name(format),
                static_cast<unsigned long long>(service.served_experts() - served_before));
    if (format == QType::GGML_REC_Q8_0_Q8_0 && om::hmma::enabled(true)) { test_hybrid_prefill(bank, rng); }
}

template <class F>
bool refuses(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

void test_refusals(std::mt19937& rng) {
    const Bank bank = make_bank(QType::GGML_REC_IQ2_XXS_Q2_0, rng);
    const Routed r(1, rng);
    const auto x = random_shape_x(1, rng);
    DeviceBuffer x_dev(x.size() * 2);
    x_dev.copy_from_host(x.data(), x.size() * 2);
    std::vector<std::int32_t> frames(kExperts);
    for (int e = 0; e < kExperts; ++e) { frames[e] = e; }
    DeviceBuffer d_frames(frames.size() * 4);
    d_frames.copy_from_host(frames.data(), frames.size() * 4);
    DeviceBuffer workspace(ops::moe_experts_workspace_bytes(kTopK, kTopK, 1, true));
    DeviceBuffer outputs(static_cast<std::size_t>(kTopK) * kH * 2);
    ops::MoeExpertSource source;
    source.format        = bank.format;
    source.frame_base    = static_cast<const std::uint8_t*>(bank.frames->p);
    source.frames        = static_cast<const std::int32_t*>(d_frames.p);
    source.host_records  = bank.pinned->device;
    source.record_stride = bank.stride;
    const Tensor xt(x_dev.p, DType::BF16, {kH, 1});
    Tensor out(outputs.p, DType::BF16, {kH, kTopK});
    const auto call = [&](const ops::MoeExpertSource& s, ops::MoeA8Input input = {}) {
        ops::moe_experts(xt, r.view, s, kTopK, kTopK, workspace.p, out, nullptr, true, input);
    };
    call(source); // the baseline call works
    cuda_ok(cudaDeviceSynchronize(), "baseline");
    cuda_ok(cudaMemset(workspace.p, 0xA5, workspace.bytes), "poison the workspace");
    cuda_ok(cudaMemset(outputs.p, 0xA5, outputs.bytes), "poison the outputs");
    cuda_ok(cudaDeviceSynchronize(), "poison");

    ops::MoeExpertSource registers = source;
    registers.gate_up_variant      = ops::GateUpVariant::Registers;
    check(refuses([&] { call(registers); }), "the register gate/up variant is refused without the precast input");
    ops::MoeExpertSource cpu = source;
    om::MissRequest request{};
    alignas(16) std::uint16_t cpu_x[8]{};
    cpu.cpu.request     = &request;
    cpu.cpu.x           = cpu_x;
    cpu.cpu.max_jobs    = 1;
    cpu.cpu.max_columns = 8;
    check(refuses([&] { call(cpu); }), "an incomplete CPU channel is refused at [2048, 512]");
    DeviceBuffer planes(static_cast<std::size_t>(kH) + 4 * (kH / 32) + 256);
    ops::MoeA8Input input;
    input.codes  = static_cast<const std::int8_t*>(planes.p);
    input.scales = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(planes.p) + ((kH + 255) / 256 * 256));
    input.scales = nullptr;
    check(refuses([&] { call(source, input); }), "a caller's A8 input without its scales is refused");
    ops::MoeExpertSource k_quant = source;
    k_quant.format               = QType::GGML_REC_IQ2_XXS_IQ2_XXS;
    check(refuses([&] { call(k_quant); }), "a K-quant down is refused at [2048, 512]");
    cuda_ok(cudaDeviceSynchronize(), "after the refusals");
    for (const auto word : download<std::uint8_t>(workspace.p, workspace.bytes)) { check(word == 0xA5, "a refused call wrote the workspace"); }
    for (const auto word : download<std::uint8_t>(outputs.p, outputs.bytes)) { check(word == 0xA5, "a refused call wrote the outputs"); }
    // Other hidden sizes are still refused by moe_experts.
    const Tensor odd_x(x_dev.p, DType::BF16, {1024, 1});
    Tensor odd_out(outputs.p, DType::BF16, {1024, kTopK});
    check(refuses([&] { ops::moe_experts(odd_x, r.view, source, kTopK, kTopK, workspace.p, odd_out, nullptr); }),
          "an x of an unbuilt hidden size is refused");
    std::printf("refusals: ok\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--small") { g_small = true; }
        if (std::string(argv[i]) == "--only" && i + 1 < argc) { only = argv[++i]; }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    std::mt19937 rng(2048);
    test_refusals(rng);
    const std::vector<QType> formats =
        g_small ? std::vector<QType>{QType::GGML_REC_IQ2_S_Q2_0, QType::GGML_REC_IQ3_S_IQ4_NL, QType::GGML_REC_Q2_0_Q2_0,
                                     QType::GGML_REC_Q8_0_Q8_0}
                : kFormats;
    int tested = 0;
    for (const QType format : formats) {
        if (only.empty() || std::string(format_name(format)).find(only) != std::string::npos) {
            test_format(format, rng);
            ++tested;
        }
    }
    if (tested == 0) {
        // A typo or a stale --only name would otherwise test nothing and still print ok.
        std::fprintf(stderr, "FAIL: --only %s matches none of the formats\n", only.c_str());
        return 1;
    }
    std::printf("offloaded_moe at [256, 2048, 512] top-8: ok\n");
    return 0;
}
