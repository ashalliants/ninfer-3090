// ninfer::ops - GGML Q8_0 rows requantized to IQ4_XS on the device (a draft head's smaller copy).
// The search follows ggml's quantize_row_iq4_nl_impl without importance weights: per 32-value
// sub-block the scale that best fits the IQ4_NL grid over 15 candidates, then the superblock's
// 6-bit sub-scales against d = -max_scale / 32 and the codes refit to the stored scale.

#include "ninfer/ops/requantize.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

__constant__ float kGrid[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

constexpr int kQ8Bytes = 34, kQ8Values = 32, kIq4Bytes = 136, kIq4Values = 256;

__device__ __forceinline__ int nearest(float v) {
    int best = 0;
    float error = fabsf(v - kGrid[0]);
#pragma unroll
    for (int i = 1; i < 16; ++i) {
        const float e = fabsf(v - kGrid[i]);
        if (e < error) {
            error = e;
            best  = i;
        }
    }
    return best;
}

// One thread per 256-value superblock.
__global__ void requantize_kernel(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst,
                                  std::int64_t superblocks, int per_row, std::int64_t src_row_bytes,
                                  std::int64_t dst_row_bytes) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= superblocks) { return; }
    const std::int64_t row = b / per_row;
    const int in_row       = static_cast<int>(b % per_row);
    const std::uint8_t* q8 = src + row * src_row_bytes + static_cast<std::int64_t>(in_row) * 8 * kQ8Bytes;
    std::uint8_t* out      = dst + row * dst_row_bytes + static_cast<std::int64_t>(in_row) * kIq4Bytes;
    float scales[8];
    float max_scale = 0.0F, amax_scale = 0.0F;
    for (int ib = 0; ib < 8; ++ib) {
        const std::uint8_t* blk = q8 + ib * kQ8Bytes;
        const float d8          = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        float x[kQ8Values];
        float amax = 0.0F, max = 0.0F;
        for (int j = 0; j < kQ8Values; ++j) {
            x[j] = d8 * static_cast<float>(static_cast<std::int8_t>(blk[2 + j]));
            if (fabsf(x[j]) > amax) {
                amax = fabsf(x[j]);
                max  = x[j];
            }
        }
        float d = 0.0F;
        if (amax > 0.0F) {
            float best = -1.0F;
            for (int t = -7; t <= 7; ++t) {
                const float id = (static_cast<float>(t) + kGrid[0]) / max;
                float sumqx = 0.0F, sumq2 = 0.0F;
                for (int j = 0; j < kQ8Values; ++j) {
                    const float q = kGrid[nearest(id * x[j])];
                    sumqx += q * x[j];
                    sumq2 += q * q;
                }
                if (sumq2 > 0.0F && sumqx * sumqx > best * sumq2) {
                    best = sumqx * sumqx / sumq2;
                    d    = sumqx / sumq2;
                }
            }
        }
        scales[ib] = d;
        if (fabsf(d) > amax_scale) {
            amax_scale = fabsf(d);
            max_scale  = d;
        }
    }
    const float d   = -max_scale / 32.0F;
    const __half dh = __float2half_rn(d);
    const float df  = __half2float(dh);
    const float id  = df != 0.0F ? 1.0F / df : 0.0F;
    std::uint16_t scales_h = 0;
    std::uint8_t scales_l[4] = {0, 0, 0, 0};
    for (int ib = 0; ib < 8; ++ib) {
        int l = __float2int_rn(id * scales[ib]);
        l     = max(-32, min(31, l));
        const float dl = df * static_cast<float>(l);
        const float il = dl != 0.0F ? 1.0F / dl : 0.0F;
        const int ls   = l + 32;
        scales_l[ib / 2] |= static_cast<std::uint8_t>((ls & 0xF) << (4 * (ib % 2)));
        scales_h |= static_cast<std::uint16_t>((ls >> 4) << (2 * ib));
        const std::uint8_t* blk = q8 + ib * kQ8Bytes;
        const float d8          = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        std::uint8_t* qs        = out + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            const float lo = d8 * static_cast<float>(static_cast<std::int8_t>(blk[2 + j]));
            const float hi = d8 * static_cast<float>(static_cast<std::int8_t>(blk[2 + j + 16]));
            qs[j]          = static_cast<std::uint8_t>(nearest(lo * il) | (nearest(hi * il) << 4));
        }
    }
    const unsigned short bits = __half_as_ushort(dh);
    out[0] = static_cast<std::uint8_t>(bits & 0xFF);
    out[1] = static_cast<std::uint8_t>(bits >> 8);
    out[2] = static_cast<std::uint8_t>(scales_h & 0xFF);
    out[3] = static_cast<std::uint8_t>(scales_h >> 8);
    for (int i = 0; i < 4; ++i) { out[4 + i] = scales_l[i]; }
}

} // namespace

void requantize_q8_0_to_iq4_xs(const void* src, void* dst, std::int32_t rows, std::int32_t k, cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || rows <= 0 || k <= 0 || k % kIq4Values != 0) {
        throw std::invalid_argument("requantize_q8_0_to_iq4_xs: rows > 0 and K a multiple of 256");
    }
    const int per_row              = k / kIq4Values;
    const std::int64_t superblocks = static_cast<std::int64_t>(rows) * per_row;
    constexpr int kThreads         = 128;
    requantize_kernel<<<static_cast<unsigned>((superblocks + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(src), static_cast<std::uint8_t*>(dst), superblocks, per_row,
        static_cast<std::int64_t>(k / kQ8Values) * kQ8Bytes, static_cast<std::int64_t>(per_row) * kIq4Bytes);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("requantize_q8_0_to_iq4_xs: ") + cudaGetErrorString(error));
    }
}

} // namespace ninfer::ops
