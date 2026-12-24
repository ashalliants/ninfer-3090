#include "core/weight.h"
#include "ninfer/ops/sparse_moe.h"

#include "core/nvtx.h"
#include "core/layout.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHidden       = 2048;
constexpr std::int32_t kExpertRows   = 1024;
constexpr std::int32_t kIntermediate = 512;
constexpr std::int32_t kSharedGateRows = 2 * kIntermediate;

struct AddressRange {
    std::uintptr_t begin = 0;
    std::uintptr_t end   = 0;
    // Always a string literal at every call site, so a view into static
    // storage: building a range never allocates.
    std::string_view name;
};

// Fixed-capacity stack list replacing the per-call std::vector<AddressRange>.
// At most 14 ranges are possible by construction (x, destination, workspace,
// router_bias, router, and code/high/scales for the four quantized weights,
// where only a Q5/Q6 routed_down contributes a high plane), so 20 leaves
// headroom and overflow is unreachable; the throw is defensive. Ranges live
// only for the duration of one sparse_moe call, and validation still runs in
// full on every call -- unlike a weights-keyed cache, there is no descriptor
// snapshot to keep in sync, and no static state, so concurrent calls with
// distinct tensors/workspace stay safe exactly as before.
struct RangeList {
    static constexpr std::size_t kCapacity = 20;
    std::array<AddressRange, kCapacity> items{};
    std::size_t count = 0;

    void push_back(AddressRange range) {
        if (count >= kCapacity) {
            throw std::length_error("sparse_moe: too many address ranges");
        }
        items[count++] = range;
    }
};

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

AddressRange address_range(const void* pointer, std::size_t bytes, std::string_view name) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument("sparse_moe: " + std::string(name) +
                                    " storage must be non-empty");
    }
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("sparse_moe: " + std::string(name) +
                                  " address range overflows");
    }
    return {begin, begin + bytes, name};
}

void require_disjoint(const RangeList& ranges) {
    for (std::size_t i = 0; i < ranges.count; ++i) {
        for (std::size_t j = i + 1; j < ranges.count; ++j) {
            if (ranges.items[i].begin < ranges.items[j].end &&
                ranges.items[j].begin < ranges.items[i].end) {
                throw std::invalid_argument("sparse_moe: " + std::string(ranges.items[i].name) +
                                            " overlaps " + std::string(ranges.items[j].name));
            }
        }
    }
}

std::int32_t require_tensor(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != kHidden || tensor.ne[1] < 1 ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        tensor.data == nullptr || !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid ") + name);
    }
    return tensor.ne[1];
}

void require_matrix_metadata(const Weight& weight, std::int32_t n, std::int32_t k,
                             const char* name) {
    if (weight.ndim != 2 || weight.n != n || weight.k != k || weight.shape[0] != n ||
        weight.shape[1] != k || weight.shape[2] != 1 || weight.shape[3] != 1 ||
        weight.padded_shape[0] != n || weight.padded_shape[1] != k || weight.padded_shape[2] != 1 ||
        weight.padded_shape[3] != 1) {
        throw std::invalid_argument(std::string("sparse_moe: invalid shape for ") + name);
    }
}

void require_router(const Weight& weight, std::int32_t router_rows, RangeList& ranges) {
    require_matrix_metadata(weight, router_rows, kHidden, "router_shared_gate");
    const std::size_t bytes = static_cast<std::size_t>(router_rows) * kHidden * 2;
    if (weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.payload_bytes < bytes || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(
            "sparse_moe: router_shared_gate must be aligned contiguous BF16");
    }
    ranges.push_back(address_range(weight.qdata, bytes, "router_shared_gate"));
}

struct QuantGeometry {
    std::int32_t group_size;
    std::size_t code_bytes_per_group;
    std::size_t high_bytes_per_group;
};

QuantGeometry quant_geometry(QType qtype) {
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return {64, 32, 0};
    case QType::Q5_G64_FP16:
        return {64, 32, 8};
    case QType::Q6_G64_FP16:
        return {64, 32, 16};
    case QType::Q8_G32_FP16:
        return {32, 32, 0};
    default:
        throw std::invalid_argument("sparse_moe: unsupported quantized weight format");
    }
}

void require_quantized(const Weight& weight, std::int32_t n, std::int32_t k, const char* name,
                       const char* code_name, const char* high_name, const char* scales_name,
                       RangeList& ranges) {
    require_matrix_metadata(weight, n, k, name);
    const QuantGeometry geometry       = quant_geometry(weight.qtype);
    const std::size_t groups           = static_cast<std::size_t>(n) * k / geometry.group_size;
    const std::size_t code_bytes       = groups * geometry.code_bytes_per_group;
    const std::size_t high_bytes       = groups * geometry.high_bytes_per_group;
    const std::size_t scale_bytes      = groups * 2;
    const std::size_t required_payload = code_bytes + high_bytes + scale_bytes;
    if (weight.layout != QuantLayout::RowSplit || weight.scale_dtype != DType::FP16 ||
        weight.group_size != static_cast<std::uint32_t>(geometry.group_size) ||
        weight.group != geometry.group_size || weight.qdata == nullptr ||
        weight.scales == nullptr || weight.payload_bytes < required_payload ||
        weight.high_plane_bytes < high_bytes || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string("sparse_moe: invalid row-split ") + name);
    }
    if ((high_bytes == 0 && weight.qhigh != nullptr) ||
        (high_bytes != 0 && (weight.qhigh == nullptr || !aligned_to(weight.qhigh, 16)))) {
        throw std::invalid_argument(std::string("sparse_moe: invalid high plane for ") + name);
    }
    ranges.push_back(address_range(weight.qdata, code_bytes, code_name));
    if (high_bytes != 0) {
        ranges.push_back(address_range(weight.qhigh, high_bytes, high_name));
    }
    ranges.push_back(address_range(weight.scales, scale_bytes, scales_name));
}

void validate_weights(const SparseMoeWeights& weights, RangeList& ranges) {
    if (weights.experts < 1 || weights.experts > 256 ||
        (weights.top_k != 8 && weights.top_k != 16) || weights.top_k > weights.experts) {
        throw std::invalid_argument("sparse_moe: invalid routing descriptor");
    }
    if (weights.sigmoid_routing) {
        if (!(weights.routed_scale > 0.0f) || !std::isfinite(weights.routed_scale) ||
            weights.router_bias.dtype != DType::FP32 || weights.router_bias.ne[0] != weights.experts ||
            weights.router_bias.ne[1] != 1 || weights.router_bias.ne[2] != 1 ||
            weights.router_bias.ne[3] != 1 || !weights.router_bias.is_contiguous() ||
            weights.router_bias.data == nullptr || !aligned_to(weights.router_bias.data, 16)) {
            throw std::invalid_argument("sparse_moe: invalid sigmoid-routing bias");
        }
        ranges.push_back(address_range(weights.router_bias.data, weights.router_bias.bytes(),
                                       "router_bias"));
    } else if (weights.router_bias.data != nullptr) {
        throw std::invalid_argument("sparse_moe: router bias requires sigmoid routing");
    }
    require_router(weights.router_shared_gate,
                   weights.experts + (weights.shared_gated ? 1 : 0), ranges);
    if (weights.routed_gate_up.qtype != QType::Q4_G64_FP16 &&
        weights.routed_gate_up.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: routed_gate_up must be Q4 or Q8");
    }
    if (weights.routed_down.qtype != QType::Q5_G64_FP16 &&
        weights.routed_down.qtype != QType::Q6_G64_FP16 &&
        weights.routed_down.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: routed_down must be Q5, Q6, or Q8");
    }
    if (weights.shared_gate_up.qtype != QType::Q8_G32_FP16 ||
        weights.shared_down.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("sparse_moe: shared weights must be Q8");
    }
    require_quantized(weights.routed_gate_up, weights.experts * kExpertRows, kHidden,
                      "routed_gate_up", "routed_gate_up code", "routed_gate_up high",
                      "routed_gate_up scales", ranges);
    require_quantized(weights.routed_down, weights.experts * kHidden, kIntermediate,
                      "routed_down", "routed_down code", "routed_down high", "routed_down scales",
                      ranges);
    require_quantized(weights.shared_gate_up, kSharedGateRows, kHidden, "shared_gate_up",
                      "shared_gate_up code", "shared_gate_up high", "shared_gate_up scales",
                      ranges);
    require_quantized(weights.shared_down, kHidden, kIntermediate, "shared_down",
                      "shared_down code", "shared_down high", "shared_down scales", ranges);
}

} // namespace

std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up, QType routed_down,
                                                std::int32_t top_k, std::int32_t experts,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("sparse_moe workspace: invalid token interval");
    }
    if (experts < top_k || experts > 256) {
        throw std::invalid_argument("sparse_moe workspace: invalid expert count");
    }
    (void)detail::resolve_sparse_moe_decode_plan(routed_gate_up, routed_down, top_k);

    const bool q8_profile =
        routed_gate_up == QType::Q8_G32_FP16 && routed_down == QType::Q8_G32_FP16;
    const std::int32_t prefill_first =
        q8_profile ? detail::kSparseMoePrefillQ8Q8Min
                   : (routed_down == QType::Q5_G64_FP16 ? detail::kSparseMoePrefillQ4Q5Min
                                                        : detail::kSparseMoePrefillQ4Q6Min);

    std::size_t required = 0;
    if (min_tokens == 1) { required = detail::sparse_moe_decode_workspace_bytes(top_k); }

    const std::int32_t small_first = std::max(min_tokens, detail::kSparseMoeSmallTMin);
    const std::int32_t small_last =
        std::min({max_tokens, detail::kSparseMoeSmallTMax, prefill_first - 1});
    if (small_first <= small_last) {
        required = std::max(required, detail::sparse_moe_small_t_workspace_bytes(small_last, top_k));
    }

    const std::int32_t prefill_interval_first = std::max(min_tokens, prefill_first);
    if (prefill_interval_first <= max_tokens) {
        required = std::max(required,
                                detail::sparse_moe_prefill_workspace_bytes(max_tokens, top_k, experts));
    }
    return required;
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, DeviceExecutionView execution) {
    sparse_moe(x, weights, epilogue, destination, SparseMoeHints{}, workspace, execution);
}

namespace {
bool parallel_columns(const SparseMoeWeights& weights, int columns,
                      const detail::SparseMoeDecodePlan& plan) {
#if defined(NINFER_SM70)
    return columns > 1 && weights.top_k == 16 && weights.experts == 160 &&
           weights.sigmoid_routing && weights.routed_gate_up.qtype == QType::Q4_G64_FP16 &&
           weights.routed_down.qtype == QType::Q6_G64_FP16 && plan.dp4a_d3 && !plan.dp4a_d4;
#else
    return false;
#endif
}

std::size_t decode_bytes(const SparseMoeWeights& weights, int columns,
                         const detail::SparseMoeDecodePlan& plan) {
    if (!parallel_columns(weights, columns, plan)) { return plan.workspace_bytes; }
    WorkspaceLayoutBuilder layout;
    (void)detail::allocate_sparse_moe_decode_workspace(layout, weights.top_k, columns);
    return layout.peak_bytes(1);
}
} // namespace

std::size_t sparse_moe_decode_columns_workspace_bytes(const SparseMoeWeights& weights,
                                                      std::int32_t columns) {
    if (columns < 1 || columns > 8) {
        throw std::invalid_argument("sparse_moe_decode_columns: expected 1..8 columns");
    }
    return decode_bytes(weights, columns,
                        detail::resolve_sparse_moe_decode_plan(weights.routed_gate_up.qtype,
                                                               weights.routed_down.qtype,
                                                               weights.top_k));
}

static void sparse_moe_impl(const Tensor& x, const SparseMoeWeights& weights,
                            SparseMoeEpilogue epilogue, Tensor& destination,
                            const SparseMoeHints& hints, WorkspaceArena& workspace,
                            DeviceExecutionView execution, bool decode_columns) {
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("sparse_moe: physical SM count must be positive");
    }
    const cudaStream_t stream = execution.stream;
    if (epilogue != SparseMoeEpilogue::AddResidual) {
        throw std::invalid_argument("sparse_moe: unsupported epilogue");
    }
    const std::int32_t tokens = require_tensor(x, "x");
    if (require_tensor(destination, "destination") != tokens) {
        throw std::invalid_argument("sparse_moe: x and destination token counts must match");
    }

    RangeList ranges;
    ranges.push_back(address_range(x.data, x.bytes(), "x"));
    ranges.push_back(address_range(destination.data, destination.bytes(), "destination"));
    validate_weights(weights, ranges);

    if (decode_columns && tokens > 8) {
        throw std::invalid_argument("sparse_moe_decode_columns: width exceeds eight");
    }
    bool parallel_decode   = false;
    const bool use_small_t = !decode_columns && detail::sparse_moe_uses_small_t(tokens);
    const bool use_prefill =
        !decode_columns && detail::sparse_moe_uses_prefill(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype);
    nvtx::ScopedRange moe_range(use_prefill   ? nvtx::Name::SparseMoePrefill
                                : use_small_t ? nvtx::Name::SparseMoeSmallT
                                              : nvtx::Name::SparseMoeDecode,
                                nvtx::Category::Moe, static_cast<std::uint64_t>(tokens));
    std::size_t required = 0;
    // The decode plan is resolved once here (with the call's hints, which do
    // not affect workspace_bytes) and reused for the launch below, instead
    // of resolving twice per eager call.
    std::optional<detail::SparseMoeDecodePlan> decode_plan;
    if (use_prefill) {
        required = detail::resolve_sparse_moe_prefill_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype, weights.top_k,
                                                           weights.experts)
                       .workspace_bytes;
    } else if (use_small_t) {
        required = detail::resolve_sparse_moe_small_t_plan(tokens, weights.routed_gate_up.qtype,
                                                           weights.routed_down.qtype, weights.top_k)
                       .workspace_bytes;
    } else {
        decode_plan = detail::resolve_sparse_moe_decode_plan(weights.routed_gate_up.qtype,
                                                             weights.routed_down.qtype, weights.top_k,
                                                             hints);
        parallel_decode = decode_columns && parallel_columns(weights, tokens, *decode_plan);
        required        = decode_bytes(weights, parallel_decode ? tokens : 1, *decode_plan);
    }
    if (workspace.base() == nullptr || workspace.capacity() < required ||
        workspace.used() > workspace.capacity() - required) {
        throw std::invalid_argument("sparse_moe: insufficient workspace capacity");
    }
    ranges.push_back(address_range(workspace.base(), workspace.capacity(), "workspace"));
    require_disjoint(ranges);

    auto scope = workspace.scope();
    if (use_prefill) {
        const detail::SparseMoePrefillPlan plan = detail::resolve_sparse_moe_prefill_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype, weights.top_k,
            weights.experts);
        const detail::SparseMoePrefillWorkspace views = detail::allocate_sparse_moe_prefill_workspace(
            workspace, plan.slice_tokens, weights.top_k, weights.experts);
        detail::sparse_moe_prefill_launch(x, weights, destination, plan, views, execution);
        return;
    }
    if (use_small_t) {
        const detail::SparseMoeSmallTPlan plan = detail::resolve_sparse_moe_small_t_plan(
            tokens, weights.routed_gate_up.qtype, weights.routed_down.qtype, weights.top_k);
        const detail::SparseMoeSmallTWorkspace views =
            detail::allocate_sparse_moe_small_t_workspace(workspace, tokens, weights.top_k);
        detail::sparse_moe_small_t_launch(x, weights, destination, plan, views, stream);
        return;
    }

    const detail::SparseMoeDecodePlan& plan = *decode_plan;
    const detail::SparseMoeDecodeWorkspace views = detail::allocate_sparse_moe_decode_workspace(
        workspace, weights.top_k, parallel_decode ? tokens : 1);
    if (parallel_decode) {
        detail::sparse_moe_decode_launch(x, weights, destination, plan, views, stream);
        return;
    }
    for (std::int32_t token = 0; token < tokens; ++token) {
        const Tensor x_column     = x.slice(1, token, 1);
        Tensor destination_column = destination.slice(1, token, 1);
        detail::sparse_moe_decode_launch(x_column, weights, destination_column, plan, views,
                                         stream);
    }
}

void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, const SparseMoeHints& hints, WorkspaceArena& workspace,
                DeviceExecutionView execution) {
    sparse_moe_impl(x, weights, epilogue, destination, hints, workspace, execution, false);
}

void sparse_moe_decode_columns(const Tensor& x, const SparseMoeWeights& weights,
                               Tensor& destination, const SparseMoeHints& hints,
                               WorkspaceArena& workspace, DeviceExecutionView execution) {
    sparse_moe_impl(x, weights, SparseMoeEpilogue::AddResidual, destination, hints, workspace,
                    execution, true);
}

} // namespace ninfer::ops
