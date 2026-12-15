#include "ninfer/ops/dspine_bridge.h"

#include "core/device.h"
#include "ops/common/warp.cuh"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kH = 5120, kC = 1024, kR = 512, kCandidates = 16;
constexpr float kFloatTiny = 1.1754943508222875e-38F; // torch.finfo(float32).tiny

[[noreturn]] void bad(const char* op, const char* what) {
    throw std::invalid_argument(std::string("dspine_") + op + ": " + what);
}

void require_bf16(const Tensor& t, std::int32_t rows, std::int64_t columns, const char* op,
                  const char* label) {
    if (t.dtype != DType::BF16 || t.ne[0] != rows || t.ne[1] != columns || t.ne[2] != 1 ||
        t.ne[3] != 1 || !t.is_contiguous() || t.data == nullptr) {
        throw std::invalid_argument(std::string("dspine_") + op + ": invalid " + label);
    }
}

void require_f32(const Tensor& t, std::int64_t columns, const char* op, const char* label) {
    if (t.dtype != DType::FP32 || t.ne[0] != columns || t.ne[1] != 1 || t.ne[2] != 1 ||
        t.ne[3] != 1 || !t.is_contiguous() || t.data == nullptr) {
        throw std::invalid_argument(std::string("dspine_") + op + ": invalid " + label);
    }
}

__device__ __forceinline__ float bf(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float round_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// ---- skinny GEMM -------------------------------------------------------------------------------

constexpr int kGemmRows = 8;   // output rows per block, one per warp
constexpr int kGemmKChunk = 256; // K staged per step: 32 lanes x 8 values

template <int Tile>
__global__ __launch_bounds__(256) void skinny_gemm_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const __nv_bfloat16* __restrict__ w,
                                                          __nv_bfloat16* __restrict__ out, int N,
                                                          int K, int T) {
    __shared__ __align__(16) __nv_bfloat16 xs[Tile][kGemmKChunk];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * kGemmRows + warp;
    const int t0  = blockIdx.y * Tile;
    float acc[Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) acc[t] = 0.0f;

    for (int kc = 0; kc < K; kc += kGemmKChunk) {
        for (int unit = tid; unit < Tile * (kGemmKChunk / 8); unit += 256) {
            const int t = unit / (kGemmKChunk / 8), kk = (unit % (kGemmKChunk / 8)) * 8;
            uint4 value = make_uint4(0, 0, 0, 0);
            if (t0 + t < T)
                value = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + t) * K +
                                                        kc + kk);
            *reinterpret_cast<uint4*>(&xs[t][kk]) = value;
        }
        __syncthreads();
        const uint4 wv = *reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * K +
                                                         kc + lane * 8);
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] = bf(wp[i]);
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&xs[t][lane * 8]);
            const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = fmaf(wf[i], bf(xp[i]), s);
            acc[t] += s;
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        const float total = warp_sum(acc[t]);
        if (lane == 0 && t0 + t < T)
            out[static_cast<std::int64_t>(t0 + t) * N + row] = __float2bfloat16(total);
    }
}

// ---- row kernels -------------------------------------------------------------------------------

constexpr int kRowThreads = 256;

__global__ __launch_bounds__(kRowThreads) void read_normalize_kernel(
    const __nv_bfloat16* __restrict__ raw, float eps, __nv_bfloat16* __restrict__ normalized,
    float* __restrict__ rms_out) {
    __shared__ float sums[kRowThreads / 32];
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * kH;
    float sum               = 0.0f;
    for (int i = threadIdx.x; i < kH; i += kRowThreads) {
        const float f = bf(raw[base + i]);
        sum += f * f;
    }
    sum = block_reduce_sum<kRowThreads>(sum, sums);
    __shared__ float shared_rms;
    if (threadIdx.x == 0) {
        shared_rms = sqrtf(fmaxf(sum / kH, kFloatTiny));
        rms_out[blockIdx.x] = shared_rms;
    }
    __syncthreads();
    const float rms = shared_rms;
    for (int i = threadIdx.x; i < kH; i += kRowThreads)
        normalized[base + i] = __float2bfloat16(bf(raw[base + i]) / (rms + eps));
}

__global__ __launch_bounds__(kRowThreads) void code_kernel(
    const __nv_bfloat16* __restrict__ projected, const std::int32_t* __restrict__ anchors,
    const __nv_bfloat16* __restrict__ codebook, int width, float eps,
    __nv_bfloat16* __restrict__ codes) {
    __shared__ float sums[kRowThreads / 32];
    const int column        = blockIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(column) * kC;
    const float sqrt_c      = sqrtf(static_cast<float>(kC));
    if (column % width == 0) {
        const std::int64_t row = static_cast<std::int64_t>(anchors[column / width]) * kC;
        for (int i = threadIdx.x; i < kC; i += kRowThreads)
            codes[base + i] = __float2bfloat16(sqrt_c * bf(codebook[row + i]));
        return;
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < kC; i += kRowThreads) {
        const float p = bf(projected[base + i]);
        sum += p * p;
    }
    sum = block_reduce_sum<kRowThreads>(sum, sums);
    __shared__ float norm;
    if (threadIdx.x == 0) norm = sqrtf(sum);
    __syncthreads();
    for (int i = threadIdx.x; i < kC; i += kRowThreads)
        codes[base + i] = __float2bfloat16(sqrt_c * bf(projected[base + i]) / (norm + eps));
}

__global__ __launch_bounds__(kR) void message_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ s,
    const __nv_bfloat16* __restrict__ v, const __nv_bfloat16* __restrict__ bias, int width,
    __nv_bfloat16* __restrict__ message) {
    const int column = blockIdx.x, i = threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(column) * kR;
    if (column % width == 0) {
        message[base + i] = __float2bfloat16(0.0f);
        return;
    }
    const float gate = 1.0f / (1.0f + __expf(-(bf(q[base + i]) + bf(s[base - kR + i]) + bf(bias[i]))));
    message[base + i] = __float2bfloat16(gate * bf(v[base - kR + i]));
}

__global__ __launch_bounds__(kRowThreads) void write_kernel(
    const __nv_bfloat16* __restrict__ raw, const float* __restrict__ rms,
    const __nv_bfloat16* __restrict__ delta, const __nv_bfloat16* __restrict__ next_norm,
    int width, float eps, bool pack_tail, __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ normed, float* __restrict__ soft_scale) {
    __shared__ float x[kH];
    __shared__ float sums[kRowThreads / 32];
    const int column        = blockIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(column) * kH;
    const bool anchor       = column % width == 0;
    const float row_rms     = rms[column];
    float sum               = 0.0f;
    for (int i = threadIdx.x; i < kH; i += kRowThreads) {
        float value = bf(raw[base + i]);
        if (!anchor) value = round_bf16(value + row_rms * bf(delta[base + i]));
        x[i] = value;
        sum += value * value;
    }
    sum = block_reduce_sum<kRowThreads>(sum, sums);
    __shared__ float inv;
    if (threadIdx.x == 0) {
        const float mean = sum / kH;
        inv              = rsqrtf(mean + eps);
        if (soft_scale != nullptr) soft_scale[column] = sqrtf(mean + eps);
    }
    __syncthreads();
    const float scale = inv;
    const int batch   = column / width;
    // pack_tail drops position 0 of every batch row from normed.
    const std::int64_t normed_base =
        pack_tail ? (anchor ? -1 : static_cast<std::int64_t>(column - batch - 1) * kH)
                  : base;
    for (int i = threadIdx.x; i < kH; i += kRowThreads) {
        out[base + i] = __float2bfloat16(x[i]);
        if (normed_base >= 0) {
            const float y = round_bf16(x[i] * scale);
            normed[normed_base + i] = __float2bfloat16(y * bf(next_norm[i]));
        }
    }
}

// ---- selector ----------------------------------------------------------------------------------

struct SelectorArgs {
    const std::int32_t* ids;
    const float* unary;
    const __nv_bfloat16* q;
    const __nv_bfloat16* message_soft;
    const float* rms;
    const float* soft_scale;
    const std::int32_t* anchors;
    const __nv_bfloat16* tg;
    const __nv_bfloat16* tsv;
    const __nv_bfloat16* bias;
    const std::int32_t* positions;
    const SamplingConfig* configs;
    std::int32_t* drafts;
    float* proposal_q;
    int steps;
};

__device__ int draw_rank(float edge, float temperature, unsigned long long seed, int position,
                         float* q) {
    const int lane      = threadIdx.x & 31;
    const float maximum = warp_max(edge);
    if (temperature <= 0.0F) {
        const unsigned winners =
            __ballot_sync(kFullWarpMask, lane < kCandidates && edge == maximum);
        const int selected = winners == 0 ? 0 : __ffs(winners) - 1;
        if (lane < kCandidates) q[lane] = lane == selected ? 1.0F : 0.0F;
        return selected;
    }
    const float weight      = lane < kCandidates ? __expf((edge - maximum) / temperature) : 0.0F;
    const float probability = weight / warp_sum(weight);
    if (lane < kCandidates) q[lane] = probability;
    float uniform =
        lane == 0 ? sampling_uniform(seed, position, kSamplePurposeDFlash2Proposal, 0U) : 0.0F;
    uniform          = __shfl_sync(kFullWarpMask, uniform, 0);
    float cumulative = probability;
#pragma unroll
    for (int offset = 1; offset < kCandidates; offset *= 2) {
        const float previous = __shfl_up_sync(kFullWarpMask, cumulative, offset);
        if (lane >= offset) cumulative += previous;
    }
    const unsigned hits = __ballot_sync(kFullWarpMask, lane < kCandidates && uniform < cumulative);
    return hits ? __ffs(hits) - 1 : kCandidates - 1;
}

__global__ __launch_bounds__(512, 1) void selector_kernel(SelectorArgs a) {
    __shared__ float diff[kR];
    __shared__ float edge[kCandidates];
    __shared__ int sender;
    __shared__ float temperature;
    __shared__ unsigned long long seed;
    __shared__ int base_position;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, batch = blockIdx.x;
    const int width = a.steps + 1;
    if (tid == 0) {
        sender        = a.anchors[batch];
        temperature   = a.configs[batch].temperature;
        seed          = a.configs[batch].seed;
        base_position = a.positions[batch];
    }
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const int selection = batch * a.steps + step;      // [K,B] candidate/draft index
        const int column    = batch * width + step + 1;    // block column of mask position step+1
        const std::int64_t token_row = static_cast<std::int64_t>(sender) * (2 * kR);
        const std::int64_t col_base  = static_cast<std::int64_t>(column) * kR;
        {
            // tid indexes one of the R message lanes.
            const float s_j  = bf(a.tsv[token_row + tid]);
            const float v_j  = bf(a.tsv[token_row + kR + tid]);
            const float gate =
                1.0f / (1.0f + __expf(-(bf(a.q[col_base + tid]) + s_j + bf(a.bias[tid]))));
            const float m = round_bf16(gate * v_j);
            diff[tid]     = m - bf(a.message_soft[col_base + tid]);
        }
        __syncthreads();
        {
            // warp w scores candidate rank w.
            const int token = a.ids[static_cast<std::int64_t>(selection) * kCandidates + warp];
            const __nv_bfloat16* row = a.tg + static_cast<std::int64_t>(token) * kR;
            float sum                = 0.0f;
#pragma unroll
            for (int r = lane; r < kR; r += 32) sum = fmaf(bf(row[r]), diff[r], sum);
            sum = warp_sum(sum);
            if (lane == 0) {
                const float scale = a.rms[column] / a.soft_scale[column];
                edge[warp] = a.unary[static_cast<std::int64_t>(selection) * kCandidates + warp] +
                             scale * sum;
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float e      = lane < kCandidates ? edge[lane] : -CUDART_INF_F;
            const int selected = draw_rank(e, temperature, seed, base_position + step,
                                           a.proposal_q + static_cast<std::int64_t>(selection) *
                                                              kCandidates);
            if (lane == 0) {
                sender = a.ids[static_cast<std::int64_t>(selection) * kCandidates + selected];
                a.drafts[selection] = sender;
            }
        }
        __syncthreads();
    }
}

} // namespace

void dspine_linear(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t K = x.ne[0], T = x.ne[1], N = w.ne[1];
    if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        w.ne[0] != K || w.ne[2] != 1 || w.ne[3] != 1 || x.ne[2] != 1 || x.ne[3] != 1 ||
        out.ne[0] != N || out.ne[1] != T || out.ne[2] != 1 || out.ne[3] != 1 ||
        !x.is_contiguous() || !w.is_contiguous() || !out.is_contiguous() || x.data == nullptr ||
        w.data == nullptr || out.data == nullptr)
        bad("linear", "x, w and out must be contiguous BF16 [K,T], [K,N] and [N,T]");
    if (K % kGemmKChunk != 0 || N % kGemmRows != 0 || T < 1 || T > 128)
        bad("linear", "K must be a multiple of 256, N of 8, and T in [1,128]");
    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    const auto* wp = static_cast<const __nv_bfloat16*>(w.data);
    auto* op       = static_cast<__nv_bfloat16*>(out.data);
    if (T <= 16) {
        skinny_gemm_kernel<16><<<dim3(N / kGemmRows, 1), 256, 0, stream>>>(xp, wp, op, N, K, T);
    } else {
        skinny_gemm_kernel<32>
            <<<dim3(N / kGemmRows, (T + 31) / 32), 256, 0, stream>>>(xp, wp, op, N, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dspine_read_normalize(const Tensor& raw, float eps, Tensor& normalized, Tensor& rms,
                           cudaStream_t stream) {
    const std::int64_t n = raw.ne[1];
    require_bf16(raw, kH, n, "read_normalize", "raw");
    require_bf16(normalized, kH, n, "read_normalize", "normalized");
    require_f32(rms, n, "read_normalize", "rms");
    read_normalize_kernel<<<static_cast<unsigned>(n), kRowThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(raw.data), eps,
        static_cast<__nv_bfloat16*>(normalized.data), static_cast<float*>(rms.data));
    CUDA_CHECK(cudaGetLastError());
}

void dspine_code(const Tensor& projected, const Tensor& anchors, const Tensor& codebook,
                 std::int32_t width, float eps, Tensor& codes, cudaStream_t stream) {
    const std::int64_t n = projected.ne[1];
    require_bf16(projected, kC, n, "code", "projected");
    require_bf16(codes, kC, n, "code", "codes");
    if (width < 1 || n % width != 0 || anchors.dtype != DType::I32 ||
        anchors.ne[0] != n / width || codebook.dtype != DType::BF16 || codebook.ne[0] != kC ||
        !codebook.is_contiguous())
        bad("code", "invalid anchors, codebook or width");
    code_kernel<<<static_cast<unsigned>(n), kRowThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projected.data),
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const __nv_bfloat16*>(codebook.data), width, eps,
        static_cast<__nv_bfloat16*>(codes.data));
    CUDA_CHECK(cudaGetLastError());
}

void dspine_message(const Tensor& q, const Tensor& s, const Tensor& v, const Tensor& gate_bias,
                    std::int32_t width, Tensor& message, cudaStream_t stream) {
    const std::int64_t n = q.ne[1];
    require_bf16(q, kR, n, "message", "q");
    require_bf16(s, kR, n, "message", "s");
    require_bf16(v, kR, n, "message", "v");
    require_bf16(message, kR, n, "message", "message");
    if (width < 1 || n % width != 0 || gate_bias.dtype != DType::BF16 || gate_bias.ne[0] != kR)
        bad("message", "invalid gate bias or width");
    message_kernel<<<static_cast<unsigned>(n), kR, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(s.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const __nv_bfloat16*>(gate_bias.data), width,
        static_cast<__nv_bfloat16*>(message.data));
    CUDA_CHECK(cudaGetLastError());
}

void dspine_write(const Tensor& raw, const Tensor& rms, const Tensor& delta,
                  const Tensor& next_norm, std::int32_t width, float eps, bool pack_tail,
                  Tensor& out, Tensor& normed, Tensor* soft_scale, cudaStream_t stream) {
    const std::int64_t n = raw.ne[1];
    require_bf16(raw, kH, n, "write", "raw");
    require_bf16(delta, kH, n, "write", "delta");
    require_bf16(out, kH, n, "write", "out");
    require_f32(rms, n, "write", "rms");
    if (width < 1 || n % width != 0 || next_norm.dtype != DType::BF16 || next_norm.ne[0] != kH)
        bad("write", "invalid next norm or width");
    require_bf16(normed, kH, pack_tail ? n - n / width : n, "write", "normed");
    if (soft_scale != nullptr) require_f32(*soft_scale, n, "write", "soft_scale");
    write_kernel<<<static_cast<unsigned>(n), kRowThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(raw.data), static_cast<const float*>(rms.data),
        static_cast<const __nv_bfloat16*>(delta.data),
        static_cast<const __nv_bfloat16*>(next_norm.data), width, eps, pack_tail,
        static_cast<__nv_bfloat16*>(out.data), static_cast<__nv_bfloat16*>(normed.data),
        soft_scale == nullptr ? nullptr : static_cast<float*>(soft_scale->data));
    CUDA_CHECK(cudaGetLastError());
}

void dspine_selector(const Tensor& candidate_ids, const Tensor& unary_scores, const Tensor& q,
                     const Tensor& message_soft, const Tensor& rms, const Tensor& soft_scale,
                     const Tensor& anchors, const Tensor& tg, const Tensor& tsv,
                     const Tensor& gate_bias, const Tensor& base_positions,
                     const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                     cudaStream_t stream) {
    const std::int32_t steps = candidate_ids.ne[1], batch = candidate_ids.ne[2];
    if (candidate_ids.dtype != DType::I32 || candidate_ids.ne[0] != kCandidates || steps < 1 ||
        steps > 15 || batch < 1 || batch > 8 || !candidate_ids.is_contiguous())
        bad("selector", "candidate_ids must be contiguous I32 [16,K,B], K<=15, B<=8");
    if (unary_scores.dtype != DType::FP32 || unary_scores.ne[0] != kCandidates ||
        unary_scores.ne[1] != steps || unary_scores.ne[2] != batch ||
        !unary_scores.is_contiguous())
        bad("selector", "unary_scores must be contiguous FP32 [16,K,B]");
    const std::int64_t columns = static_cast<std::int64_t>(steps + 1) * batch;
    require_bf16(q, kR, columns, "selector", "q");
    require_bf16(message_soft, kR, columns, "selector", "message_soft");
    require_f32(rms, columns, "selector", "rms");
    require_f32(soft_scale, columns, "selector", "soft_scale");
    if (anchors.dtype != DType::I32 || anchors.ne[0] != batch || base_positions.dtype != DType::I32 ||
        base_positions.ne[0] != batch || tg.dtype != DType::BF16 || tg.ne[0] != kR ||
        tsv.dtype != DType::BF16 || tsv.ne[0] != 2 * kR || tsv.ne[1] != tg.ne[1] ||
        !tg.is_contiguous() || !tsv.is_contiguous() || gate_bias.dtype != DType::BF16 ||
        gate_bias.ne[0] != kR)
        bad("selector", "invalid anchors, positions, tables or gate bias");
    if (drafts.dtype != DType::I32 || drafts.ne[0] != steps || drafts.ne[1] != batch ||
        !drafts.is_contiguous() || proposal_q.dtype != DType::FP32 ||
        proposal_q.ne[0] != kCandidates || proposal_q.ne[1] != steps || proposal_q.ne[2] != batch ||
        !proposal_q.is_contiguous())
        bad("selector", "invalid drafts or proposal_q");
    const SelectorArgs args{static_cast<const std::int32_t*>(candidate_ids.data),
                            static_cast<const float*>(unary_scores.data),
                            static_cast<const __nv_bfloat16*>(q.data),
                            static_cast<const __nv_bfloat16*>(message_soft.data),
                            static_cast<const float*>(rms.data),
                            static_cast<const float*>(soft_scale.data),
                            static_cast<const std::int32_t*>(anchors.data),
                            static_cast<const __nv_bfloat16*>(tg.data),
                            static_cast<const __nv_bfloat16*>(tsv.data),
                            static_cast<const __nv_bfloat16*>(gate_bias.data),
                            static_cast<const std::int32_t*>(base_positions.data),
                            configs,
                            static_cast<std::int32_t*>(drafts.data),
                            static_cast<float*>(proposal_q.data),
                            steps};
    selector_kernel<<<batch, 512, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
