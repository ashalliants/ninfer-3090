// The sm_70 tensor-core route of the Q8_0 linears and pairs at verify widths (ggml_q8_hmma.cuh).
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

bool take(std::int32_t k, std::int32_t t) {
    return q8_hmma_enabled() && (k == 2048 || k == 4096) && t >= ggml_q8_hmma_min_tokens(k) && t <= kGgmlQ8HmmaMaxTokens;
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
    // Where it overtakes the dp4a GEMV on the V100 (200 W, L2-cold weights): at K = 2048 from 5
    // columns (8192 x 2048: 35.2 against 38.0 us), at K = 4096 from 7 (the staged GEMV holds out longer).
    return k == 4096 ? 7 : 5;
}

bool ggml_q8_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                         std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!take(k, t)) { return false; }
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
    if (!take(k, t)) { return false; }
    return launch(w1, w2, x, out1, out2, n1, n2, k, t, false, stream);
#else
    (void)w1, (void)w2, (void)x, (void)out1, (void)out2, (void)n1, (void)n2, (void)k, (void)t, (void)stream;
    return false;
#endif
}

} // namespace ninfer::ops::detail
