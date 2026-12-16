// The sm_70 tensor-core route of the Q8_0 linears, pairs, and FP32 heads at verify widths (ggml_q8_hmma.cuh).
#include "ninfer/ops/linear.h"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"

#if defined(NINFER_SM70)
#include "ops/linear/ggml/ggml_q8_hmma.cuh"
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ninfer::ops::detail {

namespace {

#if defined(NINFER_SM70)
// NINFER_GGML_Q8_HMMA=0 keeps the dp4a GEMV (the same bits; for A/B runs). Read once.
bool q8_hmma_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_GGML_Q8_HMMA");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

template <int K>
void launch_k(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, __nv_bfloat16* out1,
              __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2, std::int32_t t, bool residual,
              cudaStream_t stream) {
    if (t <= 8) {
        if (residual) {
            ggml::launch_q8_hmma_instance<K, 8, true>(w1, w2, x, out1, out2, n1, n2, t, stream);
        } else {
            ggml::launch_q8_hmma_instance<K, 8, false>(w1, w2, x, out1, out2, n1, n2, t, stream);
        }
    } else if (residual) {
        ggml::launch_q8_hmma_instance<K, 16, true>(w1, w2, x, out1, out2, n1, n2, t, stream);
    } else {
        ggml::launch_q8_hmma_instance<K, 16, false>(w1, w2, x, out1, out2, n1, n2, t, stream);
    }
}

template <int K>
void launch_fp32_k(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n, std::int32_t t,
                   cudaStream_t stream) {
    if (t <= 8) {
        ggml::launch_q8_hmma_instance<K, 8, false, float>(w, nullptr, x, out, nullptr, n, 0, t, stream);
    } else {
        ggml::launch_q8_hmma_instance<K, 16, false, float>(w, nullptr, x, out, nullptr, n, 0, t, stream);
    }
}

bool take_shape(std::int32_t k, std::int32_t t, std::int32_t total_n, bool fp32_out) {
    if (!q8_hmma_enabled() || !(k == 2048 || k == 4096) || t > kGgmlQ8HmmaMaxTokens) { return false; }
    // For FP32 248K LM head (K = 2048, large N), ggml_q8_hmma<2048, 8, float> (622.7 us) beats
    // dp4a mmvq (673.3 / 677.1 us) starting at T = 3 (T = 2 stays on 620.3 us mmvq).
    // For large BF16 K = 2048 pairs (total_n >= 8192: qkv+z 12,288 and q+kv 9,216), ggml_q8_hmma<2048, 8>
    // (~42.3 us) beats ggml_mmvq_pair at T = 4 (44.8 us), while T = 2/3 (37.5 / 40.6 us) and smaller
    // matrices stay on mmvq/mmvq_pair through T = 4.
    // For K = 4096, staged Q8_1 GEMV + stage stays faster than 29.9 us HMMA through T = 8; switch at T = 9.
    std::int32_t min_t = ggml_q8_hmma_min_tokens(k);
    if (fp32_out && k == 2048 && total_n >= 2048) { min_t = 3; }
    if (!fp32_out && k == 2048 && total_n >= 8192) { min_t = 4; }
    return t >= min_t;
}

bool launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, __nv_bfloat16* out1,
            __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2, std::int32_t k, std::int32_t t, bool residual,
            cudaStream_t stream) {
    if (n1 % ggml::kQ8HmmaTileRows != 0 || n2 % ggml::kQ8HmmaTileRows != 0 || !aligned16(w1) ||
        (w2 != nullptr && !aligned16(w2)) || !aligned16(x)) {
        return false;
    }
    if (k == 2048) {
        launch_k<2048>(w1, w2, x, out1, out2, n1, n2, t, residual, stream);
    } else {
        launch_k<4096>(w1, w2, x, out1, out2, n1, n2, t, residual, stream);
    }
    return true;
}
#endif

} // namespace

bool ggml_q8_hmma_covers(std::int32_t k) {
#if defined(NINFER_SM70)
    return q8_hmma_enabled() && (k == 2048 || k == 4096);
#else
    (void)k;
    return false;
#endif
}

std::int32_t ggml_q8_hmma_min_tokens(std::int32_t k) {
    // At K = 4096, staged Q8_1 GEMV + stage stays faster than ggml_q8_hmma<4096, 8> (29.9 us) through T = 8.
    // At K = 2048, small matrices (N < 2048) switch at T = 5; large matrices (N >= 2048) switch at T = 2 (T = 3 FP32).
    return k == 4096 ? 9 : 5;
}

bool ggml_q8_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                         std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!take_shape(k, t, n, false)) { return false; }
    return launch(w, nullptr, x, out, nullptr, n, 0, k, t, residual, stream);
#else
    (void)w, (void)x, (void)out, (void)n, (void)k, (void)t, (void)residual, (void)stream;
    return false;
#endif
}

bool ggml_q8_hmma_pair_launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x,
                              __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2,
                              std::int32_t k, std::int32_t t, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!take_shape(k, t, n1 + n2, false)) { return false; }
    return launch(w1, w2, x, out1, out2, n1, n2, k, t, false, stream);
#else
    (void)w1, (void)w2, (void)x, (void)out1, (void)out2, (void)n1, (void)n2, (void)k, (void)t, (void)stream;
    return false;
#endif
}

bool ggml_q8_hmma_fp32_launch(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n,
                              std::int32_t k, std::int32_t t, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!take_shape(k, t, n, true) || !aligned16(w) || !aligned16(x)) { return false; }
    if (k == 2048) {
        launch_fp32_k<2048>(w, x, out, n, t, stream);
    } else {
        launch_fp32_k<4096>(w, x, out, n, t, stream);
    }
    return true;
#else
    (void)w, (void)x, (void)out, (void)n, (void)k, (void)t, (void)stream;
    return false;
#endif
}

} // namespace ninfer::ops::detail

namespace ninfer::ops {

bool linear_swiglu_q8_k512(const Tensor& gate, const Tensor& up, const Weight& w, Tensor& out,
                           cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (w.qtype != QType::GGML_Q8_0 || w.k != 512 || w.qdata == nullptr ||
        gate.dtype != DType::BF16 || up.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        !gate.is_contiguous() || !up.is_contiguous() || !out.is_contiguous() ||
        gate.ne[0] != 512 || up.ne[0] != 512 || out.ne[0] != w.n ||
        gate.ne[1] != up.ne[1] || gate.ne[1] != out.ne[1] || gate.ne[1] < 1 || gate.ne[1] > 16 ||
        (reinterpret_cast<std::uintptr_t>(gate.data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(up.data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(out.data) & 15U) != 0) {
        return false;
    }
    const auto* wp = static_cast<const std::uint8_t*>(w.qdata);
    const auto* gp = static_cast<const __nv_bfloat16*>(gate.data);
    const auto* up_p = static_cast<const __nv_bfloat16*>(up.data);
    auto* op = static_cast<__nv_bfloat16*>(out.data);
    const int n = w.n;
    const auto launch_chunk = [&](int col0, int tc) {
        const auto* gc = gp + static_cast<std::size_t>(col0) * 512;
        const auto* uc = up_p + static_cast<std::size_t>(col0) * 512;
        auto* oc       = op + static_cast<std::size_t>(col0) * n;
        switch (tc) {
        case 1: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 1>(wp, gc, uc, oc, n, stream); break;
        case 2: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 2>(wp, gc, uc, oc, n, stream); break;
        case 3: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 3>(wp, gc, uc, oc, n, stream); break;
        case 4: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 4>(wp, gc, uc, oc, n, stream); break;
        case 5: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 5>(wp, gc, uc, oc, n, stream); break;
        case 6: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 6>(wp, gc, uc, oc, n, stream); break;
        case 7: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 7>(wp, gc, uc, oc, n, stream); break;
        default: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 8>(wp, gc, uc, oc, n, stream); break;
        }
        ggml::mmvq_check(cudaGetLastError(), "swiglu q8 k512 launch");
    };
    const int t = gate.ne[1];
    if (t <= 8) {
        launch_chunk(0, t);
    } else {
        launch_chunk(0, 8);
        launch_chunk(8, t - 8);
    }
    return true;
#else
    (void)gate, (void)up, (void)w, (void)out, (void)stream;
    return false;
#endif
}

} // namespace ninfer::ops
