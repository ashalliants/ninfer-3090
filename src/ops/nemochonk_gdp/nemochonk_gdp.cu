// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Implements: include/ninfer/ops/nemochonk_gdp.h
#include "ninfer/ops/nemochonk_gdp.h"

#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads     = 256;
constexpr int kWarps       = kThreads / 32;
constexpr int kRowsPerWarp = 2;
constexpr int kRows        = kWarps * kRowsPerWarp; // rows of S_h per block
constexpr int kMaxKeyDim   = 256;
constexpr int kMaxCols     = kMaxKeyDim / 32; // key columns per lane
constexpr int kMaxSteps    = 4;               // Householder steps n
constexpr int kMaxKernel   = 8;               // conv taps K
constexpr int kMaxValueDim = 1024;
constexpr float kL2Eps     = 1e-6f;

struct GdpArgs {
    const bf16* q;
    const bf16* k;
    const bf16* v;
    std::int64_t q_stride, k_stride, v_stride; // elements between tokens
    const bf16* wq;
    const bf16* wk;
    const bf16* wv;
    const bf16* decay;
    const bf16* beta;
    std::int64_t decay_stride, beta_stride;
    const bf16* a_log;
    const bf16* dt_bias;
    bf16* conv_state; // [K-1][C]
    float* state;     // [H][dv][dk]
    void* out;        // [T][H*dv]
    int heads, dk, dv, n, kernel, tokens;
    std::int64_t channels, cq, ck; // C, H*dk, H*n*dk
    float decay_floor, scale;
};

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, offset); }
    return v;
}

// silu(causal depthwise conv) of one channel at token t. `src` is the channel's input row (token stride
// `stride`), `w` its K taps, `channel` its index in the conv state. Taps before token 0 come from the state.
__device__ __forceinline__ float conv_silu(const GdpArgs& a, const bf16* src, std::int64_t stride, const bf16* w,
                                           std::int64_t channel, int t) {
    float acc = 0.0f;
    for (int j = 0; j < a.kernel; ++j) {
        const int tau = t - (a.kernel - 1) + j;
        const float x = tau >= 0 ? __bfloat162float(src[static_cast<std::int64_t>(tau) * stride])
                                 : __bfloat162float(a.conv_state[static_cast<std::int64_t>(a.kernel - 1 + tau) *
                                                                     a.channels + channel]);
        acc = fmaf(__bfloat162float(w[j]), x, acc);
    }
    return siluf(acc);
}

__device__ __forceinline__ void store_out(float* out, std::int64_t i, float v) { out[i] = v; }
__device__ __forceinline__ void store_out(bf16* out, std::int64_t i, float v) { out[i] = __float2bfloat16_rn(v); }

// Block (h, rb) owns rows [rb*kRows, rb*kRows + kRows) of S_h: warp w the rows rb*kRows + w*kRowsPerWarp + {0, 1},
// lane l the columns l + 32*c. The state rows stay in registers for all T tokens.
template <class OutT>
__global__ void __launch_bounds__(kThreads) gdp_recurrent_kernel(GdpArgs a) {
    __shared__ float qk[(1 + kMaxSteps) * kMaxKeyDim]; // q | k_0 | ... | k_{n-1}, after silu, before l2norm
    __shared__ float vv[kMaxSteps * kRows];
    __shared__ float inv[1 + kMaxSteps];
    __shared__ float beta[kMaxSteps];
    __shared__ float alpha;

    const int row_blocks = (a.dv + kRows - 1) / kRows;
    const int h          = blockIdx.x / row_blocks;
    const int rb         = blockIdx.x - h * row_blocks;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cols = a.dk / 32;
    const int nqk  = (1 + a.n) * a.dk;

    float s[kRowsPerWarp][kMaxCols];
    float* state_h = a.state + static_cast<std::int64_t>(h) * a.dv * a.dk;
#pragma unroll
    for (int w = 0; w < kRowsPerWarp; ++w) {
        const int r = rb * kRows + warp * kRowsPerWarp + w;
#pragma unroll
        for (int c = 0; c < kMaxCols; ++c) {
            s[w][c] = (r < a.dv && c < cols) ? state_h[static_cast<std::int64_t>(r) * a.dk + lane + 32 * c] : 0.0f;
        }
    }

    for (int t = 0; t < a.tokens; ++t) {
        // 1. The head's q and k channels and this block's v rows: conv + silu.
        for (int c = threadIdx.x; c < nqk; c += kThreads) {
            float u;
            if (c < a.dk) {
                const std::int64_t row = static_cast<std::int64_t>(h) * a.dk + c;
                u = conv_silu(a, a.q + row, a.q_stride, a.wq + row * a.kernel, row, t);
            } else {
                const std::int64_t row = static_cast<std::int64_t>(h) * a.n * a.dk + (c - a.dk);
                u = conv_silu(a, a.k + row, a.k_stride, a.wk + row * a.kernel, a.cq + row, t);
            }
            qk[c] = u;
        }
        for (int idx = threadIdx.x; idx < a.n * kRows; idx += kThreads) {
            const int i = idx / kRows, rr = idx - i * kRows, r = rb * kRows + rr;
            float u     = 0.0f;
            if (r < a.dv) {
                const std::int64_t row = (static_cast<std::int64_t>(h) * a.n + i) * a.dv + r;
                u = conv_silu(a, a.v + row, a.v_stride, a.wv + row * a.kernel, a.cq + a.ck + row, t);
            }
            vv[idx] = u;
        }
        if (threadIdx.x < a.n) {
            const std::int64_t row = static_cast<std::int64_t>(h) * a.n + threadIdx.x;
            beta[threadIdx.x]      = sigmoidf(__bfloat162float(a.beta[row + static_cast<std::int64_t>(t) * a.beta_stride]));
        } else if (threadIdx.x == 32) {
            const float x = __bfloat162float(a.decay[h + static_cast<std::int64_t>(t) * a.decay_stride]) +
                            __bfloat162float(a.dt_bias[h]);
            const float g = fmaxf(-expf(__bfloat162float(a.a_log[h])) * softplusf(x), a.decay_floor);
            alpha         = expf(g);
        }
        __syncthreads();

        // 2. l2norm scales of q and every k_i: warp w reduces vector w.
        if (warp <= a.n) {
            float sum = 0.0f;
            for (int j = lane; j < a.dk; j += 32) {
                const float x = qk[warp * a.dk + j];
                sum           = fmaf(x, x, sum);
            }
            sum = warp_sum(sum);
            if (lane == 0) { inv[warp] = rsqrtf(sum + kL2Eps); }
        }
        __syncthreads();

        // 3. Decay, the n delta-rule updates and the readout, row by row (rows are independent).
        float qv[kMaxCols];
#pragma unroll
        for (int c = 0; c < kMaxCols; ++c) { qv[c] = c < cols ? qk[lane + 32 * c] * inv[0] : 0.0f; }
        const float decay = alpha;
#pragma unroll
        for (int w = 0; w < kRowsPerWarp; ++w) {
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) { s[w][c] *= decay; }
        }
        for (int i = 0; i < a.n; ++i) {
            float kv[kMaxCols];
            const float ki_scale = inv[1 + i];
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) {
                kv[c] = c < cols ? qk[(1 + i) * a.dk + lane + 32 * c] * ki_scale : 0.0f;
            }
            const float b = beta[i];
#pragma unroll
            for (int w = 0; w < kRowsPerWarp; ++w) {
                float dot = 0.0f;
#pragma unroll
                for (int c = 0; c < kMaxCols; ++c) { dot = fmaf(s[w][c], kv[c], dot); }
                dot = warp_sum(dot);
                const float coef = b * (vv[i * kRows + warp * kRowsPerWarp + w] - dot);
#pragma unroll
                for (int c = 0; c < kMaxCols; ++c) { s[w][c] = fmaf(coef, kv[c], s[w][c]); }
            }
        }
        OutT* out = static_cast<OutT*>(a.out) + static_cast<std::int64_t>(t) * a.heads * a.dv +
                    static_cast<std::int64_t>(h) * a.dv;
#pragma unroll
        for (int w = 0; w < kRowsPerWarp; ++w) {
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kMaxCols; ++c) { dot = fmaf(s[w][c], qv[c], dot); }
            dot         = warp_sum(dot);
            const int r = rb * kRows + warp * kRowsPerWarp + w;
            if (lane == 0 && r < a.dv) { store_out(out, r, dot * a.scale); }
        }
        __syncthreads(); // the next token overwrites qk, vv, inv, beta and alpha
    }

#pragma unroll
    for (int w = 0; w < kRowsPerWarp; ++w) {
        const int r = rb * kRows + warp * kRowsPerWarp + w;
        if (r >= a.dv) { continue; }
#pragma unroll
        for (int c = 0; c < kMaxCols; ++c) {
            if (c < cols) { state_h[static_cast<std::int64_t>(r) * a.dk + lane + 32 * c] = s[w][c]; }
        }
    }
}

// Advances the conv state past the call's T tokens: row j becomes the input at token T-(K-1)+j, from the call's
// inputs when that token is in the call, else from the old state (row T+j). One thread per channel reads all its
// new values before writing, so the update is in place.
__global__ void gdp_conv_state_kernel(GdpArgs a) {
    const std::int64_t ch = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (ch >= a.channels) { return; }
    const bf16* src;
    std::int64_t stride;
    if (ch < a.cq) {
        src = a.q + ch, stride = a.q_stride;
    } else if (ch < a.cq + a.ck) {
        src = a.k + (ch - a.cq), stride = a.k_stride;
    } else {
        src = a.v + (ch - a.cq - a.ck), stride = a.v_stride;
    }
    const int keep = a.kernel - 1;
    bf16 values[kMaxKernel - 1];
#pragma unroll
    for (int j = 0; j < kMaxKernel - 1; ++j) {
        if (j < keep) {
            const int tau = a.tokens - keep + j;
            values[j]     = tau >= 0 ? src[static_cast<std::int64_t>(tau) * stride]
                                     : a.conv_state[static_cast<std::int64_t>(a.tokens + j) * a.channels + ch];
        }
    }
#pragma unroll
    for (int j = 0; j < kMaxKernel - 1; ++j) {
        if (j < keep) { a.conv_state[static_cast<std::int64_t>(j) * a.channels + ch] = values[j]; }
    }
}

template <class OutT>
__global__ void __launch_bounds__(kThreads) gated_norm_kernel(const OutT* o, const bf16* __restrict__ gate,
                                                              std::int64_t gate_stride, const bf16* __restrict__ weight,
                                                              bf16* out, int heads, int dv, std::int64_t tokens,
                                                              float eps) {
    const std::int64_t item = blockIdx.x * static_cast<std::int64_t>(kWarps) + (threadIdx.x >> 5);
    if (item >= heads * tokens) { return; }
    const int lane       = threadIdx.x & 31;
    const std::int64_t t = item / heads;
    const int h          = static_cast<int>(item - t * heads);
    const std::int64_t base = t * heads * static_cast<std::int64_t>(dv) + static_cast<std::int64_t>(h) * dv;
    const bf16* g           = gate + t * gate_stride + static_cast<std::int64_t>(h) * dv;
    auto load_o = [&](int r) -> float {
        if constexpr (sizeof(OutT) == 4) {
            return o[base + r];
        } else {
            return __bfloat162float(o[base + r]);
        }
    };
    float sum = 0.0f;
    for (int r = lane; r < dv; r += 32) {
        const float y = load_o(r) * siluf(__bfloat162float(g[r]));
        sum           = fmaf(y, y, sum);
    }
    const float scale = rsqrtf(warp_sum(sum) / static_cast<float>(dv) + eps);
    for (int r = lane; r < dv; r += 32) {
        const float y = load_o(r) * siluf(__bfloat162float(g[r]));
        out[base + r] = __float2bfloat16_rn(y * scale * __bfloat162float(weight[static_cast<std::int64_t>(h) * dv + r]));
    }
}

void require(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

// [first, last) bytes a tensor's elements can touch (strided views included).
struct Span {
    std::uintptr_t first, last;
};
Span span_of(const Tensor& t) {
    std::int64_t extent = static_cast<std::int64_t>(dtype_size(t.dtype));
    for (int i = 0; i < 4; ++i) { extent += static_cast<std::int64_t>(t.ne[i] - 1) * t.nb[i]; }
    const auto first = reinterpret_cast<std::uintptr_t>(t.data);
    return {first, first + static_cast<std::uintptr_t>(extent)};
}
bool overlaps(const Tensor& a, const Tensor& b) {
    const Span x = span_of(a), y = span_of(b);
    return x.first < y.last && y.first < x.last;
}

// A BF16 [rows, T] activation: contiguous rows of `rows` values, tokens nb[1] apart.
void check_rows(const Tensor& t, std::int64_t rows, int tokens, const char* op, const char* name) {
    const std::string n(name);
    require(t.dtype == DType::BF16, op, n + " must be BF16");
    require(t.ne[0] == rows && t.ne[1] == tokens && t.ne[2] == 1 && t.ne[3] == 1, op,
            n + " must be [" + std::to_string(rows) + ", T]");
    require(t.data != nullptr, op, n + " data must be non-null");
    require(t.nb[0] == 2 && t.nb[1] % 2 == 0 && t.nb[1] >= rows * 2, op,
            n + " rows must be contiguous with a row stride of at least the row");
}

void check_vector(const Tensor& t, std::int64_t count, DType dtype, const char* op, const char* name) {
    require(t.dtype == dtype && t.numel() == count && t.is_contiguous() && t.data != nullptr, op,
            std::string(name) + " must be contiguous " + (dtype == DType::BF16 ? "BF16" : "FP32") + " with " +
                std::to_string(count) + " values");
}

void check_dims(const NemochonkGdpDims& d, const char* op) {
    require(d.heads >= 1, op, "heads must be positive");
    require(d.key_dim >= 32 && d.key_dim <= kMaxKeyDim && d.key_dim % 32 == 0, op,
            "key_dim must be a multiple of 32 in [32, 256]");
    require(d.value_dim >= 1 && d.value_dim <= kMaxValueDim, op, "value_dim must be in [1, 1024]");
    require(d.householder >= 1 && d.householder <= kMaxSteps, op, "householder must be in [1, 4]");
    require(d.conv_kernel >= 2 && d.conv_kernel <= kMaxKernel, op, "conv_kernel must be in [2, 8]");
    require(!std::isnan(d.decay_lower_bound) && d.decay_lower_bound <= 0.0f, op,
            "decay_lower_bound must be -inf or a finite non-positive value");
}

} // namespace

long long nemochonk_gdp_conv_channels(const NemochonkGdpDims& d) {
    const long long h = d.heads, n = d.householder;
    return h * d.key_dim + h * n * d.key_dim + h * n * d.value_dim;
}

void nemochonk_gdp(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in, const Tensor& q_conv,
                   const Tensor& k_conv, const Tensor& v_conv, const Tensor& decay_in, const Tensor& beta_in,
                   const Tensor& A_log, const Tensor& dt_bias, const NemochonkGdpDims& dims, Tensor& conv_state,
                   Tensor& state, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_gdp";
    check_dims(dims, op);
    const std::int64_t H = dims.heads, dk = dims.key_dim, dv = dims.value_dim, n = dims.householder,
                       K = dims.conv_kernel;
    const std::int64_t cq = H * dk, ck = H * n * dk, cv = H * n * dv, channels = cq + ck + cv;
    require(q_in.ne[1] >= 1 && q_in.ne[1] <= 0x7fffffff, op, "T must be positive");
    const int tokens = q_in.ne[1];

    check_rows(q_in, cq, tokens, op, "q_in");
    check_rows(k_in, ck, tokens, op, "k_in");
    check_rows(v_in, cv, tokens, op, "v_in");
    check_rows(decay_in, H, tokens, op, "decay_in");
    check_rows(beta_in, H * n, tokens, op, "beta_in");
    struct ConvWeight {
        const Tensor* w;
        std::int64_t rows;
        const char* name;
    };
    for (const ConvWeight& c : {ConvWeight{&q_conv, cq, "q_conv"}, ConvWeight{&k_conv, ck, "k_conv"},
                                ConvWeight{&v_conv, cv, "v_conv"}}) {
        require(c.w->ne[0] == K && c.w->ne[1] == c.rows && c.w->ne[2] == 1 && c.w->ne[3] == 1, op,
                std::string(c.name) + " must be [K, " + std::to_string(c.rows) + "] (the checkpoint's [rows, K])");
        check_vector(*c.w, K * c.rows, DType::BF16, op, c.name);
    }
    check_vector(A_log, H, DType::BF16, op, "A_log");
    check_vector(dt_bias, H, DType::BF16, op, "dt_bias");
    require(conv_state.ne[0] == channels && conv_state.ne[1] == K - 1 && conv_state.ne[2] == 1 &&
                conv_state.ne[3] == 1,
            op, "conv_state must be [C, K-1] with C = " + std::to_string(channels));
    check_vector(conv_state, channels * (K - 1), DType::BF16, op, "conv_state");
    require(state.ne[0] == dk && state.ne[1] == dv && state.ne[2] == H && state.ne[3] == 1, op,
            "state must be [dk, dv, H]");
    check_vector(state, dk * dv * H, DType::FP32, op, "state");
    require(out.dtype == DType::BF16 || out.dtype == DType::FP32, op, "out must be BF16 or FP32");
    require(out.ne[0] == H * dv && out.ne[1] == tokens && out.ne[2] == 1 && out.ne[3] == 1 && out.is_contiguous() &&
                out.data != nullptr,
            op, "out must be contiguous [H*dv, T]");
    const Tensor* inputs[] = {&q_in, &k_in, &v_in, &q_conv, &k_conv, &v_conv, &decay_in, &beta_in, &A_log, &dt_bias};
    for (const Tensor* written : {&conv_state, &state, &out}) {
        for (const Tensor* other : inputs) { require(!overlaps(*written, *other), op, "a state or out overlaps an input"); }
    }
    require(!overlaps(conv_state, state) && !overlaps(conv_state, out) && !overlaps(state, out), op,
            "conv_state, state and out must not overlap");

    GdpArgs a{};
    a.q = static_cast<const bf16*>(q_in.data), a.q_stride = q_in.nb[1] / 2;
    a.k = static_cast<const bf16*>(k_in.data), a.k_stride = k_in.nb[1] / 2;
    a.v = static_cast<const bf16*>(v_in.data), a.v_stride = v_in.nb[1] / 2;
    a.wq = static_cast<const bf16*>(q_conv.data);
    a.wk = static_cast<const bf16*>(k_conv.data);
    a.wv = static_cast<const bf16*>(v_conv.data);
    a.decay = static_cast<const bf16*>(decay_in.data), a.decay_stride = decay_in.nb[1] / 2;
    a.beta = static_cast<const bf16*>(beta_in.data), a.beta_stride = beta_in.nb[1] / 2;
    a.a_log      = static_cast<const bf16*>(A_log.data);
    a.dt_bias    = static_cast<const bf16*>(dt_bias.data);
    a.conv_state = static_cast<bf16*>(conv_state.data);
    a.state      = static_cast<float*>(state.data);
    a.out        = out.data;
    a.heads = dims.heads, a.dk = dims.key_dim, a.dv = dims.value_dim, a.n = dims.householder;
    a.kernel = dims.conv_kernel, a.tokens = tokens;
    a.channels = channels, a.cq = cq, a.ck = ck;
    a.decay_floor = dims.decay_lower_bound;
    a.scale       = 1.0f / std::sqrt(static_cast<float>(dk));

    const std::int64_t blocks = H * ((dv + kRows - 1) / kRows);
    require(blocks <= 0x7fffffff, op, "too many heads");
    if (out.dtype == DType::FP32) {
        gdp_recurrent_kernel<float><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(a);
    } else {
        gdp_recurrent_kernel<bf16><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    gdp_conv_state_kernel<<<static_cast<unsigned>((channels + kThreads - 1) / kThreads), kThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_gdp_gated_norm(const Tensor& o, const Tensor& gate, const Tensor& weight, int heads, float eps,
                              Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_gdp_gated_norm";
    require(heads >= 1, op, "heads must be positive");
    require(o.ne[0] % heads == 0, op, "o rows must be a multiple of heads");
    const std::int64_t width = o.ne[0], dv = width / heads;
    require(dv >= 1 && dv <= kMaxValueDim, op, "the head width dv must be in [1, 1024]");
    require(o.ne[1] >= 1 && o.ne[2] == 1 && o.ne[3] == 1, op, "o must be [H*dv, T]");
    const int tokens = o.ne[1];
    require((o.dtype == DType::BF16 || o.dtype == DType::FP32) && o.is_contiguous() && o.data != nullptr, op,
            "o must be contiguous BF16 or FP32");
    check_rows(gate, width, tokens, op, "gate");
    check_vector(weight, width, DType::BF16, op, "weight");
    require(out.dtype == DType::BF16 && out.is_contiguous() && out.data != nullptr && out.ne[0] == width &&
                out.ne[1] == tokens && out.ne[2] == 1 && out.ne[3] == 1,
            op, "out must be contiguous BF16 [H*dv, T]");
    require(std::isfinite(eps) && eps > 0.0f, op, "eps must be positive and finite");
    require(!overlaps(out, gate) && !overlaps(out, weight), op, "out must not overlap gate or weight");
    require(out.data == o.data ? o.dtype == DType::BF16 : !overlaps(out, o), op,
            "out may be o itself (BF16 o) but must not partially overlap it");
    const std::int64_t items = static_cast<std::int64_t>(heads) * tokens;
    const auto grid          = static_cast<unsigned>((items + kWarps - 1) / kWarps);
    const auto* g            = static_cast<const bf16*>(gate.data);
    const auto* w            = static_cast<const bf16*>(weight.data);
    auto* y                  = static_cast<bf16*>(out.data);
    if (o.dtype == DType::FP32) {
        gated_norm_kernel<float><<<grid, kThreads, 0, stream>>>(static_cast<const float*>(o.data), g, gate.nb[1] / 2, w,
                                                                y, heads, static_cast<int>(dv), tokens, eps);
    } else {
        gated_norm_kernel<bf16><<<grid, kThreads, 0, stream>>>(static_cast<const bf16*>(o.data), g, gate.nb[1] / 2, w,
                                                               y, heads, static_cast<int>(dv), tokens, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_gdp_zero_state(Tensor& conv_state, Tensor& state, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_gdp_zero_state";
    require(conv_state.dtype == DType::BF16 && conv_state.is_contiguous() && conv_state.data != nullptr, op,
            "conv_state must be contiguous BF16");
    require(state.dtype == DType::FP32 && state.is_contiguous() && state.data != nullptr, op,
            "state must be contiguous FP32");
    CUDA_CHECK(cudaMemsetAsync(conv_state.data, 0, conv_state.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(state.data, 0, state.bytes(), stream));
}

} // namespace ninfer::ops
