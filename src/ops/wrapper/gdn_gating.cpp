// ninfer::ops - gdn_gating wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/gdn_gating.h"

#include "ops/launcher/gdn_gating.h" // detail::gdn_gating_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("gdn_gating: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("gdn_gating: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

// The value-head counts of the GDN models served: Flash-Next and Qwen4 27B (48), Qwen4 35B-A3B (32).
bool supported_heads(std::int64_t heads) { return heads == 48 || heads == 32; }

void require_gate_shape(const Tensor& t, const char* label) {
    if (!supported_heads(t.ne[0]) || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string("gdn_gating: ") + label +
                                    " must have shape [H,T], H 48 or 32");
    }
}

void require_vector_shape(const Tensor& t, std::int64_t heads, const char* label) {
    if (t.ne[0] != heads || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string("gdn_gating: ") + label + " must have shape [H]");
    }
}

void require_same_gate_shape(const Tensor& ref, const Tensor& t, const char* label) {
    for (int d = 0; d < 4; ++d) {
        if (ref.ne[d] != t.ne[d]) {
            throw std::invalid_argument(std::string("gdn_gating: ") + label +
                                        " shape must match a");
        }
    }
}

void gdn_gating_impl(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                     bool decay, Tensor& g, Tensor& beta, cudaStream_t stream) {
    if (a.dtype != DType::BF16 || b.dtype != DType::BF16) {
        throw std::invalid_argument("gdn_gating: a/b must be BF16");
    }
    if (A_log.dtype != DType::FP32 || dt_bias.dtype != DType::FP32) {
        throw std::invalid_argument("gdn_gating: A_log/dt_bias must be FP32");
    }
    if (g.dtype != DType::FP32 || beta.dtype != DType::FP32) {
        throw std::invalid_argument("gdn_gating: g/beta must be FP32");
    }

    const std::int64_t n = numel_allow_zero(a, "a");
    (void)numel_allow_zero(b, "b");
    (void)numel_allow_zero(A_log, "A_log");
    (void)numel_allow_zero(dt_bias, "dt_bias");
    (void)numel_allow_zero(g, "g");
    (void)numel_allow_zero(beta, "beta");

    require_gate_shape(a, "a");
    require_gate_shape(b, "b");
    require_gate_shape(g, "g");
    require_gate_shape(beta, "beta");
    require_vector_shape(A_log, a.ne[0], "A_log");
    require_vector_shape(dt_bias, a.ne[0], "dt_bias");
    require_same_gate_shape(a, b, "b");
    require_same_gate_shape(a, g, "g");
    require_same_gate_shape(a, beta, "beta");
    if (n == 0) { return; }

    if (!a.is_contiguous() || !b.is_contiguous() || !A_log.is_contiguous() ||
        !dt_bias.is_contiguous() || !g.is_contiguous() || !beta.is_contiguous()) {
        throw std::invalid_argument("gdn_gating: all tensors must be contiguous");
    }
    if (a.data == nullptr || b.data == nullptr || A_log.data == nullptr ||
        dt_bias.data == nullptr || g.data == nullptr || beta.data == nullptr) {
        throw std::invalid_argument("gdn_gating: all tensor data pointers must be non-null");
    }

    detail::gdn_gating_launch(a, b, A_log, dt_bias, decay, g, beta, stream);
}

} // namespace

void gdn_gating(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                Tensor& g, Tensor& beta, cudaStream_t stream) {
    gdn_gating_impl(a, b, A_log, dt_bias, false, g, beta, stream);
}

void gdn_gating_decay(const Tensor& a, const Tensor& b, const Tensor& decay, const Tensor& dt_bias,
                      Tensor& g, Tensor& beta, cudaStream_t stream) {
    gdn_gating_impl(a, b, decay, dt_bias, true, g, beta, stream);
}

namespace detail {

GdnGateJob packed_gate_job(const Tensor& ab, const Tensor& decay, const Tensor& dt_bias, Tensor& g, Tensor& beta) {
    if (ab.dtype != DType::BF16 || !supported_heads(ab.ne[0] / 2) || ab.ne[0] % 2 != 0 || ab.ne[2] != 1 ||
        ab.ne[3] != 1 || !ab.is_contiguous() || ab.data == nullptr) {
        throw std::invalid_argument("gdn_gating: ab must be contiguous BF16 [2H,T], H 48 or 32");
    }
    const std::int64_t heads = ab.ne[0] / 2;
    if (decay.dtype != DType::FP32 || dt_bias.dtype != DType::FP32 || g.dtype != DType::FP32 ||
        beta.dtype != DType::FP32) {
        throw std::invalid_argument("gdn_gating: decay/dt_bias/g/beta must be FP32");
    }
    require_gate_shape(g, "g");
    require_gate_shape(beta, "beta");
    require_vector_shape(decay, heads, "decay");
    require_vector_shape(dt_bias, heads, "dt_bias");
    require_same_gate_shape(g, beta, "beta");
    if (g.ne[0] != heads) { throw std::invalid_argument("gdn_gating: g must have H rows, half of ab's"); }
    if (g.ne[1] != ab.ne[1]) { throw std::invalid_argument("gdn_gating: ab and g column counts differ"); }
    if (g.numel() == 0) { return {}; }
    if (!decay.is_contiguous() || !dt_bias.is_contiguous() || !g.is_contiguous() || !beta.is_contiguous() ||
        decay.data == nullptr || dt_bias.data == nullptr || g.data == nullptr || beta.data == nullptr) {
        throw std::invalid_argument("gdn_gating: all tensors must be contiguous and non-null");
    }
    const auto* a = static_cast<const __nv_bfloat16*>(ab.data);
    return GdnGateJob{.a         = a,
                      .b         = a + heads,
                      .decay     = static_cast<const float*>(decay.data),
                      .dt_bias   = static_cast<const float*>(dt_bias.data),
                      .g         = static_cast<float*>(g.data),
                      .beta      = static_cast<float*>(beta.data),
                      .n         = g.numel(),
                      .ab_stride = static_cast<int>(2 * heads),
                      .heads     = static_cast<int>(heads)};
}

} // namespace detail

void gdn_gating_decay_packed(const Tensor& ab, const Tensor& decay, const Tensor& dt_bias, Tensor& g,
                             Tensor& beta, cudaStream_t stream) {
    detail::gdn_gate_job_launch(detail::packed_gate_job(ab, decay, dt_bias, g, beta), stream);
}

} // namespace ninfer::ops
