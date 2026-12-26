// projection_fp32 with a GGML weight (the GGUF LM head: IQ4_XS, Q6_K or Q5_K, K = 2560 or Q5_K at 5120, ggml_shapes.h
// kGgmlHeadFormats): the GGML linears' decode route (ops/linear/ggml/ggml_mmvq.cuh: the Q8_1 cast
// in shared memory, then a dp4a GEMV) with an FP32 store instead of BF16. New for NInfer-3090;
// Infernix's heads are BF16 or q8_g32_fp16.
//
// The decode kernel serves up to eight columns, computing each column independently in a fixed
// order, so wider calls run it on consecutive groups of eight columns and a column's bits do not
// depend on T. Each group re-reads the weight: a call of T columns reads it ceil(T / 8) times.

#include "ninfer/ops/projection_fp32.h"

#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_mmvq.cuh"
#include "ops/linear/ggml/ggml_shapes.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {


void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("projection_fp32: ") + message); }
}

// The decode route reads IQ4_XS codes as 8-byte words; Q4_K's and Q5_K's as 16-byte words; Q6_K
// and Q8_0 read two-byte words.
std::uintptr_t head_alignment(QType format) {
    return format == QType::GGML_IQ4_XS ? 8
         : (format == QType::GGML_Q4_K || format == QType::GGML_Q5_K) ? 16
         : 2;
}

template <QType F, int K>
void run(const std::uint8_t* codes, const __nv_bfloat16* x, float* logits, std::int32_t rows, std::int32_t columns,
         cudaStream_t stream) {
    static_assert(detail::ggml_k_registered(F, K), "the decode route compiles this head format at this K");
    if constexpr (F == QType::GGML_Q8_0) {
        if (detail::ggml_q8_hmma_covers(K)) {
            for (std::int32_t first = 0; first < columns;) {
                const std::int32_t width = std::min(detail::kGgmlQ8HmmaMaxTokens, columns - first);
                if (detail::ggml_q8_hmma_fp32_launch(codes, x + static_cast<std::size_t>(first) * K,
                                                     logits + static_cast<std::size_t>(first) * rows, rows, K, width,
                                                     stream)) {
                    first += width;
                    continue;
                }
                const std::int32_t dp4a_width = std::min(detail::kGgmlDecodeMaxTokens, columns - first);
                ggml::launch_mmvq_k<F, K, false, float>(codes, x + static_cast<std::size_t>(first) * K,
                                                        logits + static_cast<std::size_t>(first) * rows, rows,
                                                        dp4a_width, stream);
                first += dp4a_width;
            }
            return;
        }
    }
    for (std::int32_t first = 0; first < columns; first += detail::kGgmlDecodeMaxTokens) {
        const std::int32_t width = std::min(detail::kGgmlDecodeMaxTokens, columns - first);
        ggml::launch_mmvq_k<F, K, false, float>(codes, x + static_cast<std::size_t>(first) * K,
                                                     logits + static_cast<std::size_t>(first) * rows, rows, width,
                                                     stream);
    }
}

} // namespace

namespace {

struct HeadOperands {
    const std::uint8_t* codes;
    const __nv_bfloat16* x;
    float* logits;
    std::int32_t rows;
    std::int32_t k;
    std::int32_t columns;
};

HeadOperands validate_head(const Tensor& x, const Weight& weight, Tensor& out) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 &&
                x.ne[3] == 1,
            "x must be contiguous BF16 [K, T]");
    // The Q8_1 cast reads each 32-value group of x with uint4 loads.
    require(reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0, "x must be 16-byte aligned");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous() &&
                out.ne[2] == 1 && out.ne[3] == 1,
            "out must be contiguous FP32 [N, T]");
    const GgmlBlock block = ggml_block(weight.qtype);
    require(detail::ggml_head_registered(weight.qtype) && weight.layout == QuantLayout::GgmlBlocks &&
                weight.qdata != nullptr && weight.scales == nullptr && weight.qhigh == nullptr &&
                weight.group == static_cast<std::int32_t>(block.values) &&
                weight.padded_shape[0] == weight.n && weight.padded_shape[1] == weight.k &&
                reinterpret_cast<std::uintptr_t>(weight.qdata) % head_alignment(weight.qtype) == 0,
            "the weight must be a ggml_blocks_v1 IQ4_XS (8-byte aligned), Q4_K or Q5_K (16-byte aligned), "
            "Q6_K or Q8_0 (2-byte aligned) matrix");
    const std::int32_t k = x.ne[0], columns = x.ne[1], rows = weight.n;
    require(detail::ggml_head_k_registered(weight.k) && k == weight.k && rows > 0 && columns > 0,
            "the GGML head form serves K = 2048, 2560, 5120 and 6656 (the models' hidden sizes)");
    require(out.ne[0] == rows && out.ne[1] == columns, "out must be FP32 [N, T]");
    return {static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(x.data), static_cast<float*>(out.data), rows, k,
            columns};
}

void projection_fp32_impl(const Tensor& x, const Weight& weight, Tensor& out,
                          WorkspaceArena* workspace, cudaStream_t stream) {
    const HeadOperands head = validate_head(x, weight, out);
    const auto* codes       = head.codes;
    const auto* xb          = head.x;
    auto* logits            = head.logits;
    const std::int32_t rows = head.rows, k = head.k, columns = head.columns;
    if (workspace != nullptr && weight.qtype == QType::GGML_Q4_K && columns >= 2 &&
        detail::ggml_q4k_small_t_supported(
            rows, k, std::min(columns, detail::kGgmlQ4kSmallTMaxTokens))) {
        for (std::int32_t first = 0; first < columns;) {
            const std::int32_t width =
                std::min(detail::kGgmlQ4kSmallTMaxTokens, columns - first);
            if (width == 1) {
                ggml::launch_mmvq_k<QType::GGML_Q4_K, 6656, false, float>(
                    codes, xb + static_cast<std::size_t>(first) * k,
                    logits + static_cast<std::size_t>(first) * rows, rows, 1, stream);
                first += 1;
            } else {
                detail::ggml_q4k_small_t_launch_fp32(
                    codes, xb + static_cast<std::size_t>(first) * k,
                    logits + static_cast<std::size_t>(first) * rows, rows, k, width, *workspace,
                    stream);
                first += width;
            }
        }
        return;
    }
    const auto at_k = [&]<QType F>() {
        // The decode kernel gives a warp whole groups of rows: every vocabulary is a whole number of them.
        const auto launch = [&]<int K>() {
            // Q8_0 is compiled at the hidden sizes of the models that ship a Q8_0 head (Qwen4-35B-A3B: 2048).
            if constexpr (detail::ggml_k_registered(F, K)) {
                constexpr int kRowsPerWarp = 32 / ggml::mmvq_lanes_per_row(K / ggml::kSubValues);
                require(rows % kRowsPerWarp == 0, "the GGML head form needs N a multiple of the rows per warp");
                run<F, K>(codes, xb, logits, rows, columns, stream);
            } else {
                require(false, "the decode route does not compile this head format at this K");
            }
        };
        switch (weight.k) {
        case 2048: return launch.template operator()<2048>();
        case 2560: return launch.template operator()<2560>();
        case 5120: return launch.template operator()<5120>();
        case 6656: return launch.template operator()<6656>();
        default: require(false, "unregistered head K");
        }
    };
    switch (weight.qtype) {
    case QType::GGML_IQ4_XS: return at_k.template operator()<QType::GGML_IQ4_XS>();
    case QType::GGML_Q6_K: return at_k.template operator()<QType::GGML_Q6_K>();
    case QType::GGML_Q5_K: return at_k.template operator()<QType::GGML_Q5_K>();
    case QType::GGML_Q8_0: return at_k.template operator()<QType::GGML_Q8_0>();
    case QType::GGML_Q4_K: return at_k.template operator()<QType::GGML_Q4_K>();
    default: break;
    }
    require(false, "unregistered head format");
}

} // namespace

void projection_fp32(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    projection_fp32_impl(x, weight, out, nullptr, stream);
}

void projection_fp32(const Tensor& x, const Weight& weight, Tensor& out, WorkspaceArena& workspace,
                     cudaStream_t stream) {
    projection_fp32_impl(x, weight, out, &workspace, stream);
}

std::size_t projection_fp32_workspace_capacity_bytes(const Weight& weight, std::int32_t columns) {
    if (weight.qtype != QType::GGML_Q4_K || columns < 2 || weight.n <= 0 || weight.k <= 0 ||
        !detail::ggml_head_registered(weight.qtype) ||
        weight.layout != QuantLayout::GgmlBlocks ||
        !detail::ggml_q4k_small_t_supported(
            weight.n, weight.k, std::min(columns, detail::kGgmlQ4kSmallTMaxTokens))) {
        return 0;
    }
    return detail::ggml_q4k_small_t_workspace_bytes(
        weight.n, weight.k, std::min(columns, detail::kGgmlQ4kSmallTMaxTokens));
}

} // namespace ninfer::ops
