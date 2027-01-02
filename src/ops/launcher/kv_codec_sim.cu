#include "ninfer/ops/kv_codec_sim.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kMax = 256;

__global__ void kv_codec_sim_kernel(const KvCodecSimLevels* levels, const KvCodecSimHead* heads,
                                    __nv_bfloat16* x, int kv_heads, int kDim) {
    __shared__ float in[kMax];
    __shared__ float z[kMax];
    __shared__ float code[kMax];
    const KvCodecSimHead& h = heads[blockIdx.x % kv_heads];
    if (h.active == 0) { return; }
    x += static_cast<long long>(blockIdx.x) * kDim;
    const int d = threadIdx.x;
    in[d]       = __bfloat162float(x[d]) - h.mean[d];
    __syncthreads();
    float sum = 0.0f;
    for (int i = 0; i < kDim; ++i) { sum += h.enc[d * kMax + i] * in[i]; }
    const int bits    = h.bits[d];
    const int group   = h.group[d];
    const float sigma = h.sigma[d];
    z[d]              = bits > 0 ? sum / sigma : 0.0f;
    __syncthreads();
    float square = 0.0f, absmax = 0.0f;
    int count = 0;
    for (int i = 0; i < kDim; ++i) {
        if (h.group[i] != group || h.bits[i] == 0) { continue; }
        square += z[i] * z[i];
        absmax = fmaxf(absmax, fabsf(z[i]));
        ++count;
    }
    const float rms = count > 0 ? sqrtf(square / count) : 0.0f;
    float c         = 0.0f;
    if (bits > 0 && rms > 0.0f) {
        if (h.mode[group] == 0) {
            const float a   = fabsf(z[d]) / rms;
            const int n     = 1 << (bits - 1);
            const float* l  = levels->level[bits];
            int m           = 0;
            while (m + 1 < n && a >= 0.5f * (l[m] + l[m + 1])) { ++m; }
            c = copysignf(l[m], z[d]);
        } else {
            const float top = static_cast<float>((1 << (bits - 1)) - 1);
            const float s   = __half2float(__float2half_rn(absmax / top));
            c = s > 0.0f ? fminf(top, fmaxf(-top, rintf(z[d] / s))) : 0.0f;
        }
    }
    code[d] = c;
    __syncthreads();
    float scale = 0.0f;
    if (bits > 0 && rms > 0.0f) {
        if (h.mode[group] == 0) {
            float xc = 0.0f, cc = 0.0f;
            for (int i = 0; i < kDim; ++i) {
                if (h.group[i] != group || h.bits[i] == 0) { continue; }
                // Least squares in the transformed basis, where sigma carries the weight.
                const float w = h.sigma[i] * h.sigma[i];
                xc += w * z[i] * code[i];
                cc += w * code[i] * code[i];
            }
            scale = cc > 0.0f ? xc / cc : 0.0f;
        } else {
            scale = absmax / static_cast<float>((1 << (bits - 1)) - 1);
        }
        scale = __half2float(__float2half_rn(scale));
    }
    __syncthreads();
    z[d] = scale * code[d] * sigma;
    __syncthreads();
    float out = h.mean[d];
    for (int i = 0; i < kDim; ++i) { out += h.dec[d * kMax + i] * z[i]; }
    x[d] = __float2bfloat16(out);
}

} // namespace

void kv_codec_sim(const KvCodecSimLevels* levels, const KvCodecSimHead* heads, Tensor& x,
                  cudaStream_t stream) {
    if (x.dtype != DType::BF16 || x.ne[0] > kMax || !x.is_contiguous()) {
        throw std::invalid_argument("kv_codec_sim: x must be contiguous BF16 [256, heads, T]");
    }
    const auto rows = static_cast<unsigned>(x.numel() / x.ne[0]);
    if (rows == 0) { return; }
    kv_codec_sim_kernel<<<rows, x.ne[0], 0, stream>>>(levels, heads,
                                                   static_cast<__nv_bfloat16*>(x.data), x.ne[1], x.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
