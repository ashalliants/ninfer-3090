// The GGML block-format parents of attn_input_proj and linear_swiglu
// (detail::kGgmlAttentionInputShapes, detail::kGgmlSwigluShapes: Muse Glimmer 1.5's ggml_q4_k
// query/key/gate/value [8704,6656] and gate/up [39936,6656] parents), from the prepared weights the
// Qwen3.5 model code binds them through.
//
// Both forms are defined as a GGML Linear of the whole parent (whose arithmetic
// ninfer_linear_ggml_test qualifies against the FP64 oracle at these registered problems) followed
// by an exact split or a SwiGLU:
//
// - attn_input_proj: q, k, gate and v equal the parent Linear's rows [0,4096), [4096,4352),
//   [4352,8448) and [8448,8704) bit for bit;
// - linear_swiglu: out equals SiLU(gate) * up over that Linear's two halves, against the FP64 value
// of the
//   BF16 halves within one BF16 rounding.
//
// Each runs at decode (T = 1, 3, 8), verify (9, 16, 128) and prefill (300) widths in exactly the
// workspace its capacity query reports, and the admission is closed: an A16Only policy, an
// unregistered format at the shape and a missing workspace are refused. attn_input_proj at two
// columns, captured in a CUDA graph, also updates in place to a capture with other buffers (as a
// decode graph installs its next profile at a batch width above one) and then writes the split
// there. The split itself also runs past grid y's 65,535 columns (a prefill chunk may be wider).

#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/weight_input.h"

#include "core/arena.h"
#include "core/weight.h"
#include "ops/attn_input_proj/ggml/ggml_attn_input_split.h"
#include "core/weight_view.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr std::int32_t kHidden = 6656, kQRows = 4096, kKvRows = 256, kParentRows = 8704;
constexpr std::int32_t kGateUpRows = 39936, kIntermediate = kGateUpRows / 2;
constexpr std::int32_t kTokens[]   = {1, 3, 8, 9, 16, 128, 300, 767, 768, 901, 2100};

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++g_failures;
    }
}

std::uint16_t fp16_bits(bool negative, int exponent, int mantissa) {
    return static_cast<std::uint16_t>((negative ? 0x8000 : 0) | ((exponent + 15) << 10) | mantissa);
}

// Random Q4_K blocks (every code and 6-bit scale/min byte pattern is valid) with finite binary16 d and
// dmin of either sign, small enough that 6656-long sums stay well inside BF16.
std::vector<std::uint8_t> make_q4k_blocks(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    const GgmlBlock block    = ggml_block(QType::GGML_Q4_K);
    const std::size_t blocks = static_cast<std::size_t>(n) * (k / block.values);
    std::vector<std::uint8_t> bytes(blocks * block.bytes);
    std::mt19937 rng(seed);
    for (auto& b : bytes) b = static_cast<std::uint8_t>(rng());
    for (std::size_t i = 0; i < blocks; ++i) {
        for (int field = 0; field < 2; ++field) {
            const auto h = fp16_bits(rng() & 1, -14 + static_cast<int>(rng() % 4), static_cast<int>(rng() & 0x3FF));
            std::memcpy(&bytes[i * block.bytes + 2 * field], &h, 2);
        }
    }
    return bytes;
}

std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    for (auto& v : x) v = f32_to_bf16(unit(rng));
    return x;
}

Weight ggml_weight(QType format, std::int32_t n, std::int32_t k, void* data) {
    const GgmlBlock block = ggml_block(format);
    Weight w;
    w.payload       = data;
    w.payload_bytes = static_cast<std::uint64_t>(n) * (k / block.values) * block.bytes;
    w.qtype         = format;
    w.layout        = QuantLayout::GgmlBlocks;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.qdata          = data;
    w.group          = static_cast<std::int32_t>(block.values);
    w.group_size     = block.values;
    return w;
}

WeightParent physical_parent(const Weight& weight) {
    const std::array shape{static_cast<std::uint64_t>(weight.n), static_cast<std::uint64_t>(weight.k)};
    return {weight_geometry(weight.qtype, weight.layout, shape), static_cast<const std::byte*>(weight.payload),
            weight.weight_scale_divisor};
}

WeightView rows(const WeightParent& parent, std::uint64_t begin, std::uint64_t count) {
    const auto k = parent.geometry.shape[1];
    return {{count, k}, {{&parent, begin * k, (begin + count) * k}}};
}

bool throws(const std::function<void()>& body) {
    try {
        body();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// The parent Linear's BF16 output [n, t] (the forms' definition), in its own workspace.
std::vector<std::uint16_t> parent_linear(const Tensor& x, const Weight& weight, std::int32_t t) {
    const std::size_t capacity =
        ops::linear_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, ops::LinearPolicy::AllowA8, t, t);
    DeviceArena workspace(std::max<std::size_t>(capacity, 256));
    DeviceBuffer out(static_cast<std::size_t>(weight.n) * t * 2);
    Tensor plane(out.p, DType::BF16, {weight.n, t});
    ops::linear(x, weight, plane, ops::LinearPolicy::AllowA8, workspace, nullptr);
    cuda_synchronize();
    return from_device<std::uint16_t>(out, static_cast<std::size_t>(weight.n) * t);
}

// A decode graph family captures each profile of a batch width and installs it in one executable by
// cudaGraphExecUpdate. The split once ran as strided two-dimensional copies, which a graph cannot
// update in place, so a second profile at two or more columns failed to install.
void attention_input_graph_update(const Weight& weight) {
    constexpr std::int32_t t = 2;
    const auto policy        = ops::LinearPolicy::AllowA8;
    const auto x_bits        = make_activation(kHidden, t, 0x77u);
    DeviceBuffer d_x         = to_device(x_bits);
    Tensor x(d_x.p, DType::BF16, {kHidden, t});
    const auto expected        = parent_linear(x, weight, t);
    const std::size_t capacity = ops::attn_input_proj_workspace_capacity_bytes(
        weight.qtype, weight.n, weight.k, policy, t, t);

    struct Outputs {
        DeviceBuffer q, gate, k, v;
        DeviceArena workspace;

        explicit Outputs(std::size_t capacity)
            : q(static_cast<std::size_t>(kQRows) * t * 2),
              gate(static_cast<std::size_t>(kQRows) * t * 2),
              k(static_cast<std::size_t>(kKvRows) * t * 2),
              v(static_cast<std::size_t>(kKvRows) * t * 2), workspace(capacity) {
            for (DeviceBuffer* b : {&q, &gate, &k, &v}) b->fill(0xFF);
        }
    };

    Outputs first(capacity), second(capacity);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
          "graph update: stream");
    const auto capture = [&](Outputs& o) {
        Tensor q(o.q.p, DType::BF16, {kQRows, t}), gate(o.gate.p, DType::BF16, {kQRows, t}),
            k(o.k.p, DType::BF16, {kKvRows, t}), v(o.v.p, DType::BF16, {kKvRows, t});
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
              "graph update: begin capture");
        ops::attn_input_proj(x, weight, q, gate, k, v, policy, o.workspace, stream);
        check(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "graph update: end capture");
        return graph;
    };
    {
        // Warm the one-time per-device setup outside the captures.
        Tensor q(first.q.p, DType::BF16, {kQRows, t}), gate(first.gate.p, DType::BF16, {kQRows, t}),
            k(first.k.p, DType::BF16, {kKvRows, t}), v(first.v.p, DType::BF16, {kKvRows, t});
        ops::attn_input_proj(x, weight, q, gate, k, v, policy, first.workspace, stream);
        check(cudaStreamSynchronize(stream) == cudaSuccess, "graph update: warm-up");
        for (DeviceBuffer* b : {&first.q, &first.gate, &first.k, &first.v}) b->fill(0xFF);
    }
    cudaGraph_t installed = capture(first), next = capture(second);
    cudaGraphExec_t exec = nullptr;
    check(cudaGraphInstantiate(&exec, installed, 0) == cudaSuccess, "graph update: instantiate");
    cudaGraphExecUpdateResultInfo info{};
    const cudaError_t updated = cudaGraphExecUpdate(exec, next, &info);
    check(updated == cudaSuccess && info.result == cudaGraphExecUpdateSuccess,
          "attn_input_proj ggml_q4_k T=2: a captured graph updates in place to another capture "
          "(result " +
              std::to_string(static_cast<int>(info.result)) + ")");
    if (updated == cudaSuccess) {
        check(cudaGraphLaunch(exec, stream) == cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess,
              "graph update: launch");
        std::int32_t offset = 0;
        const std::array<std::pair<const DeviceBuffer*, std::int32_t>, 4> parts{
            {{&second.q, kQRows},
             {&second.k, kKvRows},
             {&second.gate, kQRows},
             {&second.v, kKvRows}}};
        std::size_t differ = 0;
        for (const auto& [buffer, part_rows] : parts) {
            const auto got =
                from_device<std::uint16_t>(*buffer, static_cast<std::size_t>(part_rows) * t);
            for (std::int32_t col = 0; col < t; ++col)
                for (std::int32_t r = 0; r < part_rows; ++r)
                    differ += got[static_cast<std::size_t>(col) * part_rows + r] !=
                              expected[static_cast<std::size_t>(col) * kParentRows + offset + r];
            offset += part_rows;
        }
        check(differ == 0,
              "attn_input_proj ggml_q4_k T=2: the updated graph's split differs from the parent "
              "Linear in " +
                  std::to_string(differ) + " outputs");
    }
    cudaGetLastError(); // a refused update leaves its error code behind; the checks above reported
                        // it
    if (exec != nullptr) cudaGraphExecDestroy(exec);
    cudaGraphDestroy(installed);
    cudaGraphDestroy(next);
    cudaStreamDestroy(stream);
}

// The split at more columns than grid y holds (65,535), with small segments so the plane stays
// small: every column's segments land bit for bit.
void attention_input_split_wide() {
    constexpr std::int32_t query = 16, kv = 8, rows = 2 * (query + kv), cols = 65600;
    std::vector<std::uint16_t> plane(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < plane.size(); ++i) plane[i] = static_cast<std::uint16_t>(i * 2654435761u >> 16);
    DeviceBuffer d_plane = to_device(plane);
    DeviceBuffer q(static_cast<std::size_t>(query) * cols * 2), k(static_cast<std::size_t>(kv) * cols * 2),
        gate(static_cast<std::size_t>(query) * cols * 2), v(static_cast<std::size_t>(kv) * cols * 2);
    for (DeviceBuffer* b : {&q, &k, &gate, &v}) b->fill(0xFF);
    ops::detail::ggml_attn_input_split(static_cast<const __nv_bfloat16*>(d_plane.p), query, kv, cols,
                                       static_cast<__nv_bfloat16*>(q.p), static_cast<__nv_bfloat16*>(k.p),
                                       static_cast<__nv_bfloat16*>(gate.p), static_cast<__nv_bfloat16*>(v.p),
                                       nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "wide split: launch");
    std::size_t differ = 0;
    std::int32_t offset = 0;
    for (const auto& [buffer, part_rows] : std::array<std::pair<const DeviceBuffer*, std::int32_t>, 4>{
             {{&q, query}, {&k, kv}, {&gate, query}, {&v, kv}}}) {
        const auto got = from_device<std::uint16_t>(*buffer, static_cast<std::size_t>(part_rows) * cols);
        for (std::int32_t col = 0; col < cols; ++col)
            for (std::int32_t r = 0; r < part_rows; ++r)
                differ += got[static_cast<std::size_t>(col) * part_rows + r] !=
                          plane[static_cast<std::size_t>(col) * rows + offset + r];
        offset += part_rows;
    }
    check(differ == 0, "ggml attention-input split at 65,600 columns differs in " + std::to_string(differ) +
                           " values");
}

void attention_input() {
    const auto blocks = make_q4k_blocks(kParentRows, kHidden, 0x6a11u);
    DeviceBuffer d_w(blocks.size());
    d_w.copy_from_host(blocks.data(), blocks.size());
    const Weight stored = ggml_weight(QType::GGML_Q4_K, kParentRows, kHidden, d_w.p);
    const auto parent   = physical_parent(stored);
    const auto q_view = rows(parent, 0, kQRows), k_view = rows(parent, kQRows, kKvRows);
    const auto g_view = rows(parent, kQRows + kKvRows, kQRows), v_view = rows(parent, 2 * kQRows + kKvRows, kKvRows);
    const auto policy   = ops::LinearPolicy::AllowA8;
    const auto prepared = ops::prepare_attn_input_proj_weights({q_view, policy}, {k_view, policy},
                                                               {g_view, policy}, {v_view, policy});
    const auto* single = std::get_if<ops::SingleProjectionWeight>(&prepared);
    check(single != nullptr && single->weight.qtype == QType::GGML_Q4_K && single->weight.n == kParentRows &&
              single->weight.k == kHidden && single->policy == policy,
          "attn_input_proj: the Glimmer parent prepares as one GGML single parent under AllowA8");
    if (single == nullptr) { return; }
    const Weight& weight = single->weight;

    for (const std::int32_t t : kTokens) {
        const auto x_bits = make_activation(kHidden, t, 0x51u + static_cast<std::uint32_t>(t));
        DeviceBuffer d_x  = to_device(x_bits);
        Tensor x(d_x.p, DType::BF16, {kHidden, t});
        const auto expected = parent_linear(x, weight, t);

        DeviceBuffer d_q(static_cast<std::size_t>(kQRows) * t * 2), d_g(static_cast<std::size_t>(kQRows) * t * 2),
            d_k(static_cast<std::size_t>(kKvRows) * t * 2), d_v(static_cast<std::size_t>(kKvRows) * t * 2);
        for (DeviceBuffer* b : {&d_q, &d_g, &d_k, &d_v}) b->fill(0xFF);
        Tensor q(d_q.p, DType::BF16, {kQRows, t}), gate(d_g.p, DType::BF16, {kQRows, t}),
            k(d_k.p, DType::BF16, {kKvRows, t}), v(d_v.p, DType::BF16, {kKvRows, t});
        const std::size_t capacity =
            ops::attn_input_proj_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, policy, t, t);
        DeviceArena workspace(capacity);
        ops::attn_input_proj(x, weight, q, gate, k, v, policy, workspace, nullptr);
        cuda_synchronize();

        const std::string label = "attn_input_proj ggml_q4_k [8704,6656] T=" + std::to_string(t);
        std::int32_t offset     = 0;
        const std::array<std::pair<const DeviceBuffer*, std::int32_t>, 4> parts{
            {{&d_q, kQRows}, {&d_k, kKvRows}, {&d_g, kQRows}, {&d_v, kKvRows}}};
        const char* names[] = {"q", "k", "gate", "v"};
        for (std::size_t p = 0; p < parts.size(); ++p) {
            const auto [buffer, part_rows] = parts[p];
            const auto got = from_device<std::uint16_t>(*buffer, static_cast<std::size_t>(part_rows) * t);
            std::size_t differ = 0;
            for (std::int32_t col = 0; col < t; ++col) {
                for (std::int32_t r = 0; r < part_rows; ++r) {
                    differ += got[static_cast<std::size_t>(col) * part_rows + r] !=
                              expected[static_cast<std::size_t>(col) * kParentRows + offset + r];
                }
            }
            check(differ == 0, label + ": " + names[p] + " differs from the parent Linear in " +
                                   std::to_string(differ) + " outputs");
            offset += part_rows;
        }
    }

    attention_input_graph_update(weight);
    attention_input_split_wide();

    // Closed admission.
    DeviceBuffer d_x(static_cast<std::size_t>(kHidden) * 2), d_out(static_cast<std::size_t>(kQRows) * 2 * 2 +
                                                                    static_cast<std::size_t>(kKvRows) * 2 * 2);
    d_x.fill(0);
    auto* out = static_cast<std::uint16_t*>(d_out.p);
    Tensor x(d_x.p, DType::BF16, {kHidden, 1}), q(out, DType::BF16, {kQRows, 1}),
        gate(out + kQRows, DType::BF16, {kQRows, 1}), k(out + 2 * kQRows, DType::BF16, {kKvRows, 1}),
        v(out + 2 * kQRows + kKvRows, DType::BF16, {kKvRows, 1});
    DeviceArena workspace(std::size_t{1} << 20);
    check(throws([&] {
              ops::attn_input_proj(x, weight, q, gate, k, v, ops::LinearPolicy::A16Only, workspace, nullptr);
          }),
          "attn_input_proj: a GGML parent under A16Only is refused");
    check(throws([&] { ops::attn_input_proj(x, weight, q, gate, k, v, nullptr); }),
          "attn_input_proj: a GGML parent without workspace is refused");
    Weight q5 = ggml_weight(QType::GGML_Q5_K, kParentRows, kHidden, d_w.p);
    check(throws([&] { ops::attn_input_proj(x, q5, q, gate, k, v, policy, workspace, nullptr); }),
          "attn_input_proj: an unregistered GGML format at the Glimmer shape is refused");
    check(throws([&] {
              (void)ops::attn_input_proj_workspace_capacity_bytes(QType::GGML_Q4_K, 4352, kHidden, policy, 1, 1);
          }),
          "attn_input_proj workspace: an unregistered GGML parent is refused");
}

void swiglu() {
    const auto blocks = make_q4k_blocks(kGateUpRows, kHidden, 0x5e1fu);
    DeviceBuffer d_w(blocks.size());
    d_w.copy_from_host(blocks.data(), blocks.size());
    const Weight stored = ggml_weight(QType::GGML_Q4_K, kGateUpRows, kHidden, d_w.p);
    const auto parent   = physical_parent(stored);
    const auto policy   = ops::LinearPolicy::AllowA8;
    const auto gate_view = rows(parent, 0, kIntermediate), up_view = rows(parent, kIntermediate, kIntermediate);
    const auto prepared  = ops::prepare_linear_swiglu_weight({gate_view, policy}, {up_view, policy});
    const Weight& weight = prepared.weight;
    check(weight.qtype == QType::GGML_Q4_K && weight.n == kGateUpRows && prepared.policy == policy,
          "linear_swiglu: the Glimmer gate/up parent prepares as one GGML parent under AllowA8");

    for (const std::int32_t t : kTokens) {
        const auto x_bits = make_activation(kHidden, t, 0x77u + static_cast<std::uint32_t>(t));
        DeviceBuffer d_x  = to_device(x_bits);
        Tensor x(d_x.p, DType::BF16, {kHidden, t});
        const auto plane = parent_linear(x, weight, t);

        DeviceBuffer d_out(static_cast<std::size_t>(kIntermediate) * t * 2);
        d_out.fill(0xFF);
        Tensor out(d_out.p, DType::BF16, {kIntermediate, t});
        const std::size_t capacity =
            ops::linear_swiglu_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, policy, t, t);
        DeviceArena workspace(capacity);
        ops::linear_swiglu(x, weight, out, policy, workspace, nullptr);
        cuda_synchronize();
        const auto got = from_device<std::uint16_t>(d_out, static_cast<std::size_t>(kIntermediate) * t);

        std::size_t bad = 0;
        double worst    = 0.0;
        for (std::int32_t col = 0; col < t; ++col) {
            for (std::int32_t r = 0; r < kIntermediate; ++r) {
                const std::size_t base = static_cast<std::size_t>(col) * kGateUpRows;
                const double g         = bf16_to_f32(plane[base + r]);
                const double u         = bf16_to_f32(plane[base + kIntermediate + r]);
                const double ideal     = g / (1.0 + std::exp(-g)) * u;
                const double value     = bf16_to_f32(got[static_cast<std::size_t>(col) * kIntermediate + r]);
                const double error     = std::abs(value - ideal);
                // One BF16 rounding of the FP32 SwiGLU (half an ulp, 2^-9 relative), with slack for its
                // FP32 arithmetic.
                const double limit = std::ldexp(std::abs(ideal), -8) + 1e-30;
                bad += !(error <= limit);
                if (ideal != 0.0) worst = std::max(worst, error / std::abs(ideal));
            }
        }
        // The cuBLAS prefill route fuses the SwiGLU: exactly silu_mul over the plane the Linear writes.
        {
            DeviceBuffer d_plane = to_device(plane), d_split(got.size() * 2);
            Tensor gate_up(d_plane.p, DType::BF16, {kGateUpRows, t}), split(d_split.p, DType::BF16, {kIntermediate, t});
            ops::silu_mul(gate_up.slice(0, 0, kIntermediate), gate_up.slice(0, kIntermediate, kIntermediate), split,
                          nullptr);
            cuda_synchronize();
            check(from_device<std::uint16_t>(d_split, got.size()) == got,
                  "linear_swiglu ggml_q4_k T=" + std::to_string(t) + ": differs from the Linear followed by silu_mul");
        }
        check(bad == 0, "linear_swiglu ggml_q4_k [39936,6656] T=" + std::to_string(t) + ": " + std::to_string(bad) +
                            " outputs beyond one BF16 rounding of SwiGLU over the parent Linear (worst relative " +
                            std::to_string(worst) + ")");
    }

    DeviceBuffer d_x(static_cast<std::size_t>(kHidden) * 2), d_out(static_cast<std::size_t>(kIntermediate) * 2);
    d_x.fill(0);
    Tensor x(d_x.p, DType::BF16, {kHidden, 1}), out(d_out.p, DType::BF16, {kIntermediate, 1});
    DeviceArena workspace(std::size_t{1} << 20);
    check(throws([&] { ops::linear_swiglu(x, weight, out, ops::LinearPolicy::A16Only, workspace, nullptr); }),
          "linear_swiglu: a GGML parent under A16Only is refused");
    Weight q6 = ggml_weight(QType::GGML_Q6_K, kGateUpRows, kHidden, d_w.p);
    check(throws([&] { ops::linear_swiglu(x, q6, out, policy, workspace, nullptr); }),
          "linear_swiglu: an unregistered GGML format at the Glimmer shape is refused");
    check(throws([&] {
              (void)ops::linear_swiglu_workspace_capacity_bytes(QType::GGML_Q4_K, 2 * 14336, 5120, policy, 1, 1);
          }),
          "linear_swiglu workspace: an unregistered GGML parent is refused");
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        attention_input();
        swiglu();
    } catch (const std::exception& error) {
        std::cerr << "GGML fused parents: " << error.what() << '\n';
        return 1;
    }
    std::cout << (g_failures == 0 ? "OK" : "FAIL") << " GGML attn_input_proj / linear_swiglu parents\n";
    return g_failures == 0 ? 0 : 1;
}
