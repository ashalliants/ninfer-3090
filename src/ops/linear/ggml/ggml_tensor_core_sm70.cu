// sm_70 opt-in: GGML linears on the FP16 tensor cores (ops/linear/common/sm70_tensor_core.h). Each
// block value (code x sub-block scale, minus the offset for the affine K-quants) is rounded once to
// FP16 under its row's power of two; the activations stay exact (no Q8_1 cast).
#include "ops/linear/ggml/ggml_tensor_core_sm70.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/linear/common/sm70_tensor_core.h"
#include "ops/linear/ggml/ggml_blocks.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using namespace ninfer::ops::ggml;

constexpr int kThreads = 256;

// The 32 values of sub-block s of a row, as floats.
template <QType F>
__device__ __forceinline__ void sub_values(const std::uint8_t* row, int s, const Tables& tables, float (&v)[32]) {
    SubBlockOf<F> sb;
    Format<F>::decode(row, s, tables, sb);
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int code = static_cast<int>(static_cast<std::int8_t>((sb.v[l >> 2] >> (8 * (l & 3))) & 0xFF));
        float value    = (l < 16 ? sb.scale[0] : sb.scale[1]) * static_cast<float>(code);
        if constexpr (kAffine<F>) { value -= sb.offset; }
        v[l] = value;
    }
}

// Exact IEEE-754 bit-math power-of-two scaling (avoids frexpf + 2x ldexpf on normal magnitudes).
__device__ __forceinline__ void fast_pow2_scale(float m, int& e, float& scale, float& inv_scale, bool& fast_scale) {
    e          = 0;
    fast_scale = true;
    scale      = 1.0F;
    inv_scale  = 1.0F;
    if (m > 0.0F && isfinite(m)) {
        const unsigned bits = __float_as_uint(m);
        const int exp_raw   = static_cast<int>((bits >> 23) & 0xFFU);
        if (exp_raw >= 1 && exp_raw <= 254) {
            e = 141 - exp_raw;
            if (e >= -126 && e <= 126) {
                scale     = __uint_as_float(static_cast<unsigned>(e + 127) << 23);
                inv_scale = __uint_as_float(static_cast<unsigned>(-e + 127) << 23);
                return;
            }
        }
        int x = 0;
        (void)frexpf(m, &x);
        e          = 15 - x;
        fast_scale = (e >= -126 && e <= 126);
        scale      = fast_scale ? ldexpf(1.0F, e) : 0.0F;
        inv_scale  = ldexpf(1.0F, -e);
    }
}

__device__ __forceinline__ float scale_or_ldexp(float v, int e, float scale, bool fast_scale) {
    return fast_scale ? (v * scale) : ldexpf(v, e);
}

// FP16(w 2^e) for every weight row, absmax(w) 2^e in [2^14, 2^15); inverse = 2^-e. A row is taken by a group of
// G = kThreads / R threads (R rows a block, chosen so a row's sub-blocks fill its group: 64 sub-blocks of a K = 2048 row
// on 64 threads, four rows a block). A thread holding at most one sub-block keeps its values in registers between the
// absmax and the write; wider rows decode their sub-blocks again. The scale 2^e is exact, so every value is the same
// FP16 as ldexpf gives.
template <QType F, int R>
__global__ void __launch_bounds__(kThreads)
    ggml_rows_to_f16(const std::uint8_t* __restrict__ codes, int n, int k, __half* __restrict__ dst,
                     float* __restrict__ inverse) {
    constexpr int G     = kThreads / R;   // threads a row
    constexpr int Warps = (G + 31) / 32;  // warps a row (G is 32 .. 256, or 16 .. 8 within one warp)
    __shared__ std::uint32_t grid[kNeedsIq3sGrid<F> ? 512 : 1];
    __shared__ float red[R][Warps];
    Tables tables;
    load_tables<F>(tables, grid);
    if constexpr (kNeedsIq3sGrid<F>) { __syncthreads(); }
    const int lane_row = static_cast<int>(threadIdx.x) / G, t = static_cast<int>(threadIdx.x) % G;
    const int row_index = static_cast<int>(blockIdx.x) * R + lane_row;
    const bool live     = row_index < n;
    const int row_bytes    = k / Format<F>::kBlockValues * Format<F>::kBlockBytes;
    const std::uint8_t* row = codes + static_cast<std::size_t>(live ? row_index : 0) * row_bytes;
    __half* out            = dst + static_cast<std::size_t>(live ? row_index : 0) * k;
    const int subs         = k / kSubValues;
    const bool one         = subs <= G; // at most one sub-block a thread: kept in v
    float v[32];
    float m = 0.0F;
    if (live) {
        for (int s = t; s < subs; s += G) {
            sub_values<F>(row, s, tables, v);
#pragma unroll
            for (int l = 0; l < 32; ++l) { m = fmaxf(m, fabsf(v[l])); }
        }
    }
#pragma unroll
    for (int o = (G < 32 ? G : 32) / 2; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o)); }
    if constexpr (Warps > 1) {
        if ((t & 31) == 0) { red[lane_row][t >> 5] = m; }
        __syncthreads();
        m = 0.0F;
#pragma unroll
        for (int i = 0; i < Warps; ++i) { m = fmaxf(m, red[lane_row][i]); }
    }
    if (!live) { return; }
    int e;
    float scale, inv_scale;
    bool fast_scale;
    fast_pow2_scale(m, e, scale, inv_scale, fast_scale);
    for (int s = t; s < subs; s += G) {
        if (!one) { sub_values<F>(row, s, tables, v); }
        __half2 h[16];
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            h[l] = __floats2half2_rn(scale_or_ldexp(v[2 * l], e, scale, fast_scale),
                                     scale_or_ldexp(v[2 * l + 1], e, scale, fast_scale));
        }
        auto* o4 = reinterpret_cast<uint4*>(out + kSubValues * s);
#pragma unroll
        for (int q = 0; q < 4; ++q) { o4[q] = *reinterpret_cast<const uint4*>(&h[4 * q]); }
    }
    if (t == 0) { inverse[row_index] = inv_scale; }
}

template <QType F, int R>
void launch_rows(const Weight& w, __half* dst, float* inv, cudaStream_t stream) {
    ggml_rows_to_f16<F, R><<<(w.n + R - 1) / R, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(w.qdata), w.n,
                                                                         w.k, dst, inv);
    CUDA_CHECK(cudaGetLastError());
}

// Rows a block: as many as leave each row's group at least its sub-blocks (one row a block from K = 8192).
template <QType F>
void run(const Weight& w, __half* dst, float* inv, cudaStream_t stream) {
    const int subs = w.k / kSubValues;
    if (subs <= 16) {
        launch_rows<F, 16>(w, dst, inv, stream);
    } else if (subs <= 32) {
        launch_rows<F, 8>(w, dst, inv, stream);
    } else if (subs <= 64) {
        launch_rows<F, 4>(w, dst, inv, stream);
    } else if (subs <= 128) {
        launch_rows<F, 2>(w, dst, inv, stream);
    } else {
        launch_rows<F, 1>(w, dst, inv, stream);
    }
}

bool dequant_weight(const Weight& w, __half* dst, float* inv, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::GGML_IQ4_XS: run<QType::GGML_IQ4_XS>(w, dst, inv, stream); return true;
    case QType::GGML_IQ3_S: run<QType::GGML_IQ3_S>(w, dst, inv, stream); return true;
    case QType::GGML_Q6_K: run<QType::GGML_Q6_K>(w, dst, inv, stream); return true;
    case QType::GGML_Q5_K: run<QType::GGML_Q5_K>(w, dst, inv, stream); return true;
    case QType::GGML_Q4_K: run<QType::GGML_Q4_K>(w, dst, inv, stream); return true;
    case QType::GGML_IQ4_NL: run<QType::GGML_IQ4_NL>(w, dst, inv, stream); return true;
    case QType::GGML_Q8_0: run<QType::GGML_Q8_0>(w, dst, inv, stream); return true;
    case QType::GGML_Q2_0: run<QType::GGML_Q2_0>(w, dst, inv, stream); return true;
    default: return false;
    }
}

} // namespace

bool ggml_tensor_core_linear(const Tensor& x, const Weight& w, Tensor& out, bool residual, WorkspaceArena* workspace,
                             cudaStream_t stream) {
    if (!sm70_tensor_core_admits(w.n, w.k, x.ne[1])) { return false; }
    Sm70Staging st{};
    if (workspace == nullptr) { return sm70_staging(nullptr, w.n, w.k, x.ne[1], st); } // false, reported
    const auto scope = workspace->scope();
    if (!sm70_staging(workspace, w.n, w.k, x.ne[1], st)) { return false; }
    if (!dequant_weight(w, st.weight, st.weight_inverse, stream)) { return false; }
    sm70_tensor_core_gemm(st, w.n, w.k, x.data, x.ne[1], out.data, residual, stream);
    return true;
}

bool ggml_tensor_core_linear_pair(const Tensor& x, const Weight& a, const Weight& b, Tensor& out_a, Tensor& out_b,
                                  WorkspaceArena* workspace, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (workspace == nullptr || a.k != b.k || !sm70_tensor_core_admits(a.n, a.k, tokens) ||
        !sm70_tensor_core_admits(b.n, b.k, tokens)) {
        return false;
    }
    const int k = a.k;
    // Small pair (e.g. shared_gate+shared_up [512+512, 2048], key+value [512+512, 2048]):
    // stack both weights into a single [a.n + b.n, k] FP16 matrix -> one wider GEMM + split epilogue!
    if (a.n + b.n <= 2048 && (a.n % 8 == 0) && (b.n % 8 == 0) && sm70_tensor_core_admits(a.n + b.n, k, tokens)) {
        const auto scope = workspace->scope();
        Sm70Staging st{};
        if (sm70_staging(workspace, a.n + b.n, k, tokens, st) && st.accum_f16) {
            if (!dequant_weight(a, st.weight, st.weight_inverse, stream) ||
                !dequant_weight(b, st.weight + static_cast<std::size_t>(a.n) * k, st.weight_inverse + a.n, stream)) {
                return false;
            }
            sm70_tensor_core_gemm_split(st, a.n, b.n, k, x.data, tokens, out_a.data, out_b.data, stream);
            return true;
        }
    }
    // Larger pair (e.g. qkv [8192, 2048] + z [4096, 2048]): cast x to FP16 once and reuse across both GEMMs.
    if (tokens <= kSm70TensorCoreMaxSliceTokens) {
        const auto aligned        = [](std::size_t n) { return (n + 255) / 256 * 256; };
        const std::size_t x_bytes = aligned(static_cast<std::size_t>(tokens) * k * 2) +
                                    aligned(static_cast<std::size_t>(tokens) * 4) + 2 * 256;
        const std::size_t max_w_need = std::max(sm70_tensor_core_workspace_bytes(a.n, k, tokens),
                                                sm70_tensor_core_workspace_bytes(b.n, k, tokens));
        if (workspace->capacity() - workspace->used() >= x_bytes + max_w_need) {
            const auto outer    = workspace->scope();
            auto* pre_acts      = static_cast<__half*>(workspace->alloc_bytes(static_cast<std::size_t>(tokens) * k * 2).data);
            auto* pre_inv       = static_cast<float*>(workspace->alloc_bytes(static_cast<std::size_t>(tokens) * 4).data);
            sm70_tensor_core_cast_x(x.data, k, tokens, pre_acts, pre_inv, stream);
            {
                const auto sa = workspace->scope();
                Sm70Staging st{};
                if (!sm70_staging_precast(workspace, a.n, k, tokens, st) ||
                    !dequant_weight(a, st.weight, st.weight_inverse, stream)) {
                    return false;
                }
                sm70_tensor_core_gemm_precast(st, a.n, k, pre_acts, pre_inv, tokens, out_a.data, false, stream);
            }
            {
                const auto sb = workspace->scope();
                Sm70Staging st{};
                if (!sm70_staging_precast(workspace, b.n, k, tokens, st) ||
                    !dequant_weight(b, st.weight, st.weight_inverse, stream)) {
                    return false;
                }
                sm70_tensor_core_gemm_precast(st, b.n, k, pre_acts, pre_inv, tokens, out_b.data, false, stream);
            }
            return true;
        }
    }
    return false;
}

} // namespace ninfer::ops::detail
