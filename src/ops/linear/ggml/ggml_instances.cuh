#pragma once

// Launcher bodies, explicitly instantiated once per format by ggml_<format>.cu so the formats
// compile as separate translation units. The K values each format instantiates come from the shape
// registry, so a registered problem always has its kernels and nothing else is compiled.

#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_mmq.cuh"
#include "ops/linear/ggml/ggml_mmvq.cuh"
#include "ops/linear/ggml/ggml_shapes.h"

#include <stdexcept>

namespace ninfer::ops::detail {

template <QType F, int K>
bool ggml_mmvq_try_k(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                     std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                     cudaStream_t stream) {
    if constexpr (ggml_k_registered(F, K)) {
        if (k != K) { return false; }
        if (residual) {
            ggml::launch_mmvq_k<F, K, true>(w, x, out, n, t, stream);
        } else {
            ggml::launch_mmvq_k<F, K, false>(w, x, out, n, t, stream);
        }
        return true;
    } else {
        return false;
    }
}

template <QType F>
void ggml_mmvq_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                      std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                      cudaStream_t stream) {
    const bool launched = ggml_mmvq_try_k<F, 512>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 640>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 1280>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 2048>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 2304>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 2560>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 3072>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 4096>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 5120>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 6144>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 6656>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 8192>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 10752>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 14336>(w, x, out, n, k, t, residual, stream) ||
                          ggml_mmvq_try_k<F, 19968>(w, x, out, n, k, t, residual, stream);
    if (!launched) { throw std::invalid_argument("ggml mmvq: K has no compiled instance"); }
}

// The staged route compiles in sm_70 builds only, for the K of the Flash-Next output (6144) and
// input (2560) projections and Qwen4-35B-A3B's output projections (4096; its K = 2048 inputs measured no
// faster staged), every format but the affine K-quants. K = 640 (the shared expert's down
// projection) measured slower staged, so it keeps the plain route.
template <QType F>
bool ggml_mmvq_staged_launch(const std::uint8_t* w, const __nv_bfloat16* x, unsigned char* staged,
                             __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                             cudaStream_t stream) {
#if defined(NINFER_SM70)
    if constexpr (!ggml::kAffine<F>) {
        if (t < 2 || t > kGgmlDecodeMaxTokens) { return false; }
        const auto run = [&]<int K>() {
            if (residual) {
                ggml::launch_mmvq_staged_k<F, K, true>(w, x, staged, out, n, t, stream);
            } else {
                ggml::launch_mmvq_staged_k<F, K, false>(w, x, staged, out, n, t, stream);
            }
            return true;
        };
        if constexpr (ggml_k_registered(F, 6144)) {
            if (k == 6144) { return run.template operator()<6144>(); }
        }
        if constexpr (ggml_k_registered(F, 2560)) {
            if (k == 2560) { return run.template operator()<2560>(); }
        }
        if constexpr (ggml_k_registered(F, 4096)) {
            if (k == 4096) { return run.template operator()<4096>(); }
        }
    }
#else
    (void)w, (void)x, (void)staged, (void)out, (void)n, (void)k, (void)t, (void)residual, (void)stream;
#endif
    return false;
}

template <QType F>
void ggml_mmq_launch(const std::uint8_t* w, const std::int8_t* xq, const float* xd,
                     __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t,
                     bool residual, cudaStream_t stream) {
    // N in whole 16-row units (the epilogue stores eight rows at a time; a last partial 128-row tile
    // computes and drops the rows past N), K in whole 128-value tiles.
    if (n % 16 != 0 || k % ggml::kMmqK != 0) {
        throw std::invalid_argument("ggml mmq: N must be a multiple of 16 and K of 128");
    }
    if (residual) {
        ggml::launch_mmq_instance<F, true>(w, xq, xd, out, n, k, t, stream);
    } else {
        ggml::launch_mmq_instance<F, false>(w, xq, xd, out, n, k, t, stream);
    }
}

} // namespace ninfer::ops::detail

#define NINFER_GGML_LINEAR_INSTANCES(F)                                                         \
    template void ninfer::ops::detail::ggml_mmvq_launch<F>(                                     \
        const std::uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, std::int32_t, std::int32_t,  \
        std::int32_t, bool, cudaStream_t);                                                      \
    template bool ninfer::ops::detail::ggml_mmvq_staged_launch<F>(                              \
        const std::uint8_t*, const __nv_bfloat16*, unsigned char*, __nv_bfloat16*, std::int32_t, \
        std::int32_t, std::int32_t, bool, cudaStream_t);                                        \
    template void ninfer::ops::detail::ggml_mmq_launch<F>(                                      \
        const std::uint8_t*, const std::int8_t*, const float*, __nv_bfloat16*, std::int32_t,    \
        std::int32_t, std::int32_t, bool, cudaStream_t)
