#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"

#include "core/device.h"
#include "core/weight_view.h"
#include "ops/common/math.cuh"
#include "ops/linear/fp8/fp8_a16_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kGroup   = 64;

// Volta (sm_70) has FP16 tensor cores and no integer ones, so there the route materialises the
// weight as FP16 rather than int8 and runs an FP16 GEMM with FP32 accumulation. That changes what
// the route costs, not just how fast it is: FP16 holds a Q4/Q5 code times its group scale with one
// rounding (relative 2^-12), so the weight keeps its exact per-64-column scales -- the per-row
// scale the int8 form needs is gone -- and the activations are carried as FP16 under a per-token
// power-of-two scale, which is exact, instead of being quantised to int8. Channel equalisation
// exists only to make that int8 quantisation affordable, so the FP16 route skips it. The epilogues
// are shared: they read the GEMM's FP32 output where the int8 route reads int32, and the row scale
// is 1.
#if defined(NINFER_SM70)
constexpr bool kFp16Route = true;
#else
constexpr bool kFp16Route = false;
#endif
using GemmAccumulator = std::conditional_t<kFp16Route, float, int>;
// How much of the channel-magnitude spread moves from the activations into the weights. 0.5 is the
// usual choice: it equalises the two sides rather than fully flattening either. 0 disables it and
// makes every kernel below compute exactly what it computed before this existed.
constexpr float kChannelEqualisationAlpha = 0.5F;
constexpr int kThreads = 256;

void check_blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS failure in ") + what + ": " +
                                 std::to_string(static_cast<int>(status)));
    }
}

// One handle per device, created on first use and never destroyed: cuBLAS handles are not cheap to
// build, the op is called once per linear per chunk, and the process owns the device for its
// lifetime. The stream is set per call because the handle is shared.
cublasHandle_t handle_for_current_device() {
    static constexpr int kMaxDevices = 8;
    static cublasHandle_t handles[kMaxDevices]{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("cuBLAS prefill: device index out of range");
    }
    if (!handles[device]) { check_blas(cublasCreate(&handles[device]), "cublasCreate"); }
    return handles[device];
}

// One block per weight row. Two things keep this off the critical path, which the first cut was
// squarely on -- a scalar two-pass decode cost more than the GEMM it was feeding for the narrow
// shapes.
//
// First, the row scale is derived from the group scales alone rather than from a pass over the
// values: a Q4 code is in [-8, 7] and a Q5 code in [-16, 15], so `max_g(scale[g]) * half` bounds the
// row's absmax without reading a single code. The bound is nearly tight, because the group scale
// was itself chosen from the group's absmax -- it can only be loose when a group's largest
// magnitude is below its own limit, which costs a fraction of a bit.
//
// Second, the decode is vectorised: one thread takes the eight codes packed in a uint32 and writes
// them as eight bytes, so the pass is a straight stream rather than per-nibble addressing.
template <bool kHasHigh>
__global__ void dequantise_row_to_int8(const std::uint8_t* __restrict__ codes,
                                       const std::uint8_t* __restrict__ high,
                                       const __half* __restrict__ scales, int groups,
                                       const float* __restrict__ channel_scale,
                                       const float* __restrict__ group_peak,
                                       std::int8_t* __restrict__ out,
                                       float* __restrict__ row_scale) {
    const int row             = blockIdx.x;
    const int k               = groups * kGroup;
    const auto* c_row         = reinterpret_cast<const std::uint32_t*>(
        codes + static_cast<std::size_t>(row) * (k / 2));
    const std::uint8_t* h_row =
        kHasHigh ? high + static_cast<std::size_t>(row) * groups * 8 : nullptr;
    const __half* s_row = scales + static_cast<std::size_t>(row) * groups;
    std::int8_t* o_row  = out + static_cast<std::size_t>(row) * k;

    __shared__ float s_max[kThreads / 32];
    float local = 0.0F;
    for (int g = threadIdx.x; g < groups; g += kThreads) {
        local = fmaxf(local, fabsf(__half2float(s_row[g])) * group_peak[g]);
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    }
    if ((threadIdx.x & 31) == 0) { s_max[threadIdx.x >> 5] = local; }
    __syncthreads();
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float peak = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) { peak = fmaxf(peak, s_max[w]); }
        const float bound = peak * (kHasHigh ? 16.0F : 8.0F);
        s_scale           = bound > 0.0F ? bound / 127.0F : 1.0F;
        row_scale[row]    = s_scale;
    }
    __syncthreads();
    const float inv = 1.0F / s_scale;

    // Eight codes per iteration: one uint32 of nibbles, one byte of high bits when present.
    const int words = k / 8;
    for (int w = threadIdx.x; w < words; w += kThreads) {
        const std::uint32_t packed = c_row[w];
        const int base             = w * 8;
        const float group          = __half2float(s_row[base / kGroup]) * inv;
        const std::uint32_t hbits  = kHasHigh ? h_row[(base / kGroup) * 8 + (base % kGroup) / 8] : 0u;
        std::int8_t bytes[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const std::uint32_t nibble = (packed >> (j * 4)) & 0xfu;
            int code                   = static_cast<int>(nibble);
            if (kHasHigh) { code |= static_cast<int>((hbits >> j) & 1u) << 4; }
            const int half = kHasHigh ? 16 : 8;
            bytes[j]       = static_cast<std::int8_t>(
                fminf(fmaxf(rintf(static_cast<float>((code ^ half) - half) * group *
                                  channel_scale[base + j]),
                            -127.0F),
                      127.0F));
        }
        reinterpret_cast<std::uint32_t*>(o_row + base)[0] =
            *reinterpret_cast<const std::uint32_t*>(bytes);
        reinterpret_cast<std::uint32_t*>(o_row + base)[1] =
            *reinterpret_cast<const std::uint32_t*>(bytes + 4);
    }
}

// A fixed sign for each of a block's 256 positions, bit i of word i / 32 set for -1 (an arbitrary
// seeded pattern). Without it a block whose values share an offset, as a Q4_K block's d * sc * q -
// dmin * m do, would put that offset into one transform coefficient, sixteen times its size, and
// that coefficient would set the row's int8 scale.
__constant__ std::uint32_t kRotationSigns[8] = {0x59bf832bU, 0xd2bdb308U, 0x6525a969U, 0xa2fdd3fcU,
                                                0xdedfdf38U, 0xffb8d123U, 0x3dee1c54U, 0x6b38fbd8U};

// The randomised orthonormal Walsh-Hadamard transform, H D / 16 with D the signs above, of 256
// values held eight per lane by a full warp, value 8 lane + e: bits 0-2 within the lane, bits 3-7
// across lanes. Applied to both sides of a product it leaves the product unchanged.
__device__ __forceinline__ void fwht256_warp(float (&v)[8]) {
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const unsigned signs = (kRotationSigns[lane >> 2] >> (8 * (lane & 3))) & 0xFFU;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if ((signs >> e) & 1U) v[e] = -v[e];
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if ((e & h) == 0) {
                const float a = v[e], b = v[e + h];
                v[e]     = a + b;
                v[e + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e]              = (lane & m) ? other - v[e] : v[e] + other;
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= 0.0625F;
}

// Threads per block of the rotated kernels, and the 8-value words each holds at most: a row or
// token of up to 1024 * 8 * kRotatedWords values stays in registers between the absmax and the
// rounding.
constexpr int kRotatedThreads = 1024;
constexpr int kRotatedWords   = 3;
constexpr int kRotatedMaxK    = kRotatedThreads * 8 * kRotatedWords;

// The absmax of every thread's `local` across a Threads-thread block, returned to all of them.
template <int Threads>
__device__ __forceinline__ float rotated_block_absmax(float local) {
    __shared__ float s_max[Threads / 32];
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, offset));
    }
    if ((threadIdx.x & 31) == 0) { s_max[threadIdx.x >> 5] = local; }
    __syncthreads();
    float peak = 0.0F;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) { peak = fmaxf(peak, s_max[w]); }
    return peak;
}

// GGML Q4_K (ggml's block_q4_K, 144 bytes per 256 values): eight consecutive values of a row, the
// eight starting at value 8 w. Value v of a block is sub-block j = v / 32,
// code byte 32 (j / 2) + v % 32 of its 128, low nibble for even j and high for odd; the value is
// d * sc_j * q - dmin * m_j with ggml's 6-bit scales and mins.
__device__ __forceinline__ void q4k_values8(const std::uint8_t* __restrict__ row, int w,
                                            float (&v)[8]) {
    const int block = w / 32, base = (w % 32) * 8, j = base / 32, i = base % 32;
    const std::uint8_t* b  = row + static_cast<std::size_t>(block) * 144;
    const float d          = __half2float(*reinterpret_cast<const __half*>(b));
    const float dmin       = __half2float(*reinterpret_cast<const __half*>(b + 2));
    const std::uint8_t* sc = b + 4;
    const int q            = j & 3;
    const int scale        = j < 4 ? (sc[q] & 63) : ((sc[q + 8] & 0x0F) | ((sc[q] >> 6) << 4));
    const int min     = j < 4 ? (sc[q + 4] & 63) : ((sc[q + 8] >> 4) | ((sc[q + 4] >> 6) << 4));
    const uint2 codes = *reinterpret_cast<const uint2*>(b + 16 + 32 * (j / 2) + i);
    const float ds = d * static_cast<float>(scale), dm = dmin * static_cast<float>(min);
    const int shift = 4 * (j & 1);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned word = e < 4 ? codes.x : codes.y;
        const int code      = static_cast<int>((word >> (8 * (e % 4) + shift)) & 0xFU);
        v[e]                = ds * static_cast<float>(code) - dm;
    }
}

// One block per row: the row's values rotated block by block (fwht256_warp, a warp per Q4_K block),
// their exact absmax (a Q4_K block's affine offsets leave no cheap bound from its scales), then the
// int8 codes under absmax / 127. The rotated values stay in registers between the two. Threads and
// Words are sized per input width so narrower rows use a smaller block (higher blocks/SM) instead
// of one 1024-thread block with most warps idle.
template <int Threads, int Words, int MinBlocks = 1>
__global__ void __launch_bounds__(Threads, MinBlocks) dequantise_q4k_row_to_int8(
    const std::uint8_t* __restrict__ blocks, int k, std::int8_t* __restrict__ out,
    float* __restrict__ row_scale) {
    const int row         = blockIdx.x;
    const std::uint8_t* r = blocks + static_cast<std::size_t>(row) * (k / 256) * 144;
    std::int8_t* o_row    = out + static_cast<std::size_t>(row) * k;
    const int words       = k / 8; // a multiple of 32, so a word's warp is whole
    float v[Words][8];
    float local = 0.0F;
#pragma unroll
    for (int i = 0; i < Words; ++i) {
        const int w = static_cast<int>(threadIdx.x) + Threads * i;
        if (w < words) {
            q4k_values8(r, w, v[i]);
            fwht256_warp(v[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) local = fmaxf(local, fabsf(v[i][e]));
        }
    }
    const float peak  = rotated_block_absmax<Threads>(local);
    const float scale = peak > 0.0F ? peak / 127.0F : 1.0F;
    if (threadIdx.x == 0) { row_scale[row] = scale; }
    const float inv = 1.0F / scale;
#pragma unroll
    for (int i = 0; i < Words; ++i) {
        const int w = static_cast<int>(threadIdx.x) + Threads * i;
        if (w < words) {
            std::int8_t bytes[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                bytes[e] =
                    static_cast<std::int8_t>(fminf(fmaxf(rintf(v[i][e] * inv), -127.0F), 127.0F));
            }
            *reinterpret_cast<uint2*>(o_row + static_cast<std::size_t>(w) * 8) =
                *reinterpret_cast<const uint2*>(bytes);
        }
    }
}

// The FP16 route's weight: one block per row, each thread turning eight packed codes (and their high
// bits) into eight FP16 values code * group_scale, written as one 16-byte store. The row scale the
// shared epilogues apply is 1.
template <bool kHasHigh>
__global__ void dequantise_row_to_fp16(const std::uint8_t* __restrict__ codes,
                                       const std::uint8_t* __restrict__ high,
                                       const __half* __restrict__ scales, int groups,
                                       __half* __restrict__ out, float* __restrict__ row_scale) {
    const int row     = blockIdx.x;
    const int k       = groups * kGroup;
    const auto* c_row = reinterpret_cast<const std::uint32_t*>(
        codes + static_cast<std::size_t>(row) * (k / 2));
    const std::uint8_t* h_row =
        kHasHigh ? high + static_cast<std::size_t>(row) * groups * 8 : nullptr;
    const __half* s_row = scales + static_cast<std::size_t>(row) * groups;
    __half* o_row       = out + static_cast<std::size_t>(row) * k;
    if (threadIdx.x == 0) { row_scale[row] = 1.0F; }

    const int words = k / 8;
    for (int w = threadIdx.x; w < words; w += kThreads) {
        const std::uint32_t packed = c_row[w];
        const int base             = w * 8;
        const float group          = __half2float(s_row[base / kGroup]);
        const std::uint32_t hbits  = kHasHigh ? h_row[(base / kGroup) * 8 + (base % kGroup) / 8] : 0u;
        __align__(16) __half values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int code = static_cast<int>((packed >> (j * 4)) & 0xfu);
            if (kHasHigh) { code |= static_cast<int>((hbits >> j) & 1u) << 4; }
            const int half = kHasHigh ? 16 : 8;
            values[j]      = __float2half_rn(static_cast<float>((code ^ half) - half) * group);
        }
        *reinterpret_cast<uint4*>(o_row + base) = *reinterpret_cast<const uint4*>(values);
    }
}

// The FP16 route's NVFP4 weight (sm_70 only): one block per row, each thread turning one 16-value
// group (eight code bytes and its E4M3 scale, M128-swizzled) into sixteen FP16 values code * scale.
// Exact: E2M1 times E4M3 has at most six significant bits and lies inside FP16's normal range
// (2^-10 .. 2688). The tensor's global multiplier (1 / weight_scale_divisor) is the row scale the
// epilogues apply in FP32.
__global__ void dequantise_nvfp4_row_to_fp16(const std::uint8_t* __restrict__ codes,
                                             const std::uint8_t* __restrict__ scales, int k,
                                             float alpha, __half* __restrict__ out,
                                             float* __restrict__ row_scale) {
    const int row     = blockIdx.x;
    const auto* c_row = reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * (k / 2));
    __half* o_row     = out + static_cast<std::size_t>(row) * k;
    if (threadIdx.x == 0) { row_scale[row] = alpha; }
    const int groups = k / 16;
    for (int g = threadIdx.x; g < groups; g += kThreads) {
        const uint2 packed      = c_row[g];
        const std::uint8_t sc   = scales[nvfp4_scale_byte_offset(row, g, k)];
        const std::uint32_t w[2] = {packed.x, packed.y};
        __align__(16) __half2 values[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const auto byte = static_cast<std::uint8_t>((w[b / 4] >> ((b % 4) * 8)) & 0xffu);
            const unsigned bf16 = nvfp4_scaled_pair_bf16(byte, sc); // exact, so the FP16 is too
            values[b] = __floats2half2_rn(__uint_as_float(bf16 << 16),
                                          __uint_as_float(bf16 & 0xffff0000u));
        }
        *reinterpret_cast<uint4*>(o_row + g * 16)     = *reinterpret_cast<const uint4*>(values);
        *reinterpret_cast<uint4*>(o_row + g * 16 + 8) = *reinterpret_cast<const uint4*>(values + 4);
    }
}

// The FP16 route's FP8_E4M3FN_ROW_BF16 weight (sm_70 only): eight codes per thread to eight FP16
// values, exactly (an E4M3 value has four significant bits and lies inside FP16's range); the BF16
// row scale is the epilogues' row scale.
__global__ void dequantise_fp8_row_to_fp16(const std::uint8_t* __restrict__ codes,
                                           const __nv_bfloat16* __restrict__ scales, int k,
                                           __half* __restrict__ out, float* __restrict__ row_scale) {
    const int row     = blockIdx.x;
    const auto* c_row = reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * k);
    __half* o_row     = out + static_cast<std::size_t>(row) * k;
    if (threadIdx.x == 0) { row_scale[row] = __bfloat162float(scales[row]); }
    const int words = k / 8;
    for (int w = threadIdx.x; w < words; w += kThreads) {
        const uint2 packed       = c_row[w];
        const std::uint32_t q[2] = {packed.x, packed.y};
        __align__(16) __half2 values[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 v = fp8_e4m3x2_to_float2_exact((q[p / 2] >> ((p % 2) * 16)) & 0xffffu);
            values[p]      = __floats2half2_rn(v.x, v.y);
        }
        *reinterpret_cast<uint4*>(o_row + w * 8) = *reinterpret_cast<const uint4*>(values);
    }
}

// The FP16 route's Q8_G32_FP16 weight (sm_70 only; the int8 route has no Q8 form): one block per
// row, each thread turning eight int8 codes of one 32-value group into eight FP16 values
// code * group_scale with one rounding (a code has 8 bits, FP16 11, so the product of an FP16 scale
// and a code rounds once, relative 2^-12), written as one 16-byte store.
constexpr int kQ8Group = 32;
__global__ void dequantise_q8_row_to_fp16(const std::int8_t* __restrict__ codes,
                                          const __half* __restrict__ scales, int k,
                                          __half* __restrict__ out, float* __restrict__ row_scale) {
    const int row        = blockIdx.x;
    const auto* c_row    = reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * k);
    const __half* s_row  = scales + static_cast<std::size_t>(row) * (k / kQ8Group);
    __half* o_row        = out + static_cast<std::size_t>(row) * k;
    if (threadIdx.x == 0) { row_scale[row] = 1.0F; }
    const int words = k / 8;
    for (int w = threadIdx.x; w < words; w += kThreads) {
        const uint2 packed = c_row[w];
        const float group  = __half2float(s_row[(w * 8) / kQ8Group]);
        const std::uint32_t lanes[2] = {packed.x, packed.y};
        __align__(16) __half values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int code = static_cast<std::int8_t>((lanes[j / 4] >> ((j % 4) * 8)) & 0xffu);
            values[j]      = __float2half_rn(static_cast<float>(code) * group);
        }
        *reinterpret_cast<uint4*>(o_row + w * 8) = *reinterpret_cast<const uint4*>(values);
    }
}

// The FP16 route's T2_G128_FP16 (ternary) weight (sm_70 only): one block per row, each thread turning
// one 32-bit word of sixteen 2-bit codes (00 = 0, 01 = +1, 11 = -1; t2_rowsplit_storage.cuh) of a
// 128-value group into sixteen FP16 values code * group_scale, written as two 16-byte stores. Exact:
// the product is +-scale or zero, and the scale is already binary16. The row scale is 1.
constexpr int kT2Group = 128;
__global__ void dequantise_t2_row_to_fp16(const std::uint32_t* __restrict__ codes,
                                          const __half* __restrict__ scales, int k,
                                          __half* __restrict__ out, float* __restrict__ row_scale) {
    const int row        = blockIdx.x;
    const auto* c_row    = codes + static_cast<std::size_t>(row) * (k / 16);
    const __half* s_row  = scales + static_cast<std::size_t>(row) * (k / kT2Group);
    __half* o_row        = out + static_cast<std::size_t>(row) * k;
    if (threadIdx.x == 0) { row_scale[row] = 1.0F; }
    const int words = k / 16;
    for (int w = threadIdx.x; w < words; w += kThreads) {
        const std::uint32_t packed = c_row[w];
        const __half scale         = s_row[(w * 16) / kT2Group];
        const __half zero          = __ushort_as_half(0);
        const __half neg           = __hneg(scale);
        __align__(16) __half values[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const std::uint32_t field = (packed >> (2 * j)) & 0x3u;
            values[j] = (field & 0x1u) ? ((field & 0x2u) ? neg : scale) : zero;
        }
        *reinterpret_cast<uint4*>(o_row + w * 16)     = *reinterpret_cast<const uint4*>(values);
        *reinterpret_cast<uint4*>(o_row + w * 16 + 8) = *reinterpret_cast<const uint4*>(values + 8);
    }
}

// The FP16 route's activations: one block per token, scaled by a power of two chosen so the token's
// absmax lands in [2^13, 2^14) -- far inside FP16's range, so nothing overflows, and exact, so BF16's
// eight mantissa bits survive whole in FP16's eleven. token_scale holds the inverse factor for the
// epilogue.
__global__ void convert_tokens_to_fp16(const __nv_bfloat16* __restrict__ x, int k,
                                       __half* __restrict__ out, float* __restrict__ token_scale) {
    const int token            = blockIdx.x;
    const __nv_bfloat16* x_col = x + static_cast<std::size_t>(token) * k;
    __half* o_col              = out + static_cast<std::size_t>(token) * k;

    __shared__ float s_absmax[kThreads / 32];
    float local = 0.0F;
    for (int i = threadIdx.x; i < k; i += kThreads) {
        local = fmaxf(local, fabsf(__bfloat162float(x_col[i])));
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    }
    if ((threadIdx.x & 31) == 0) { s_absmax[threadIdx.x >> 5] = local; }
    __syncthreads();
    __shared__ float s_factor;
    if (threadIdx.x == 0) {
        float absmax = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) { absmax = fmaxf(absmax, s_absmax[w]); }
        int exponent = 0;
        if (absmax > 0.0F) { (void)frexpf(absmax, &exponent); } // absmax in [2^(e-1), 2^e)
        const int shift    = 14 - exponent;                       // absmax * 2^shift < 2^14
        s_factor           = ldexpf(1.0F, shift);
        token_scale[token] = ldexpf(1.0F, -shift);
    }
    __syncthreads();
    const float factor = s_factor;
    for (int i = threadIdx.x; i < k; i += kThreads) {
        o_col[i] = __float2half_rn(__bfloat162float(x_col[i]) * factor);
    }
}

// --- activation channel equalisation --------------------------------------------------------
//
// One scale per token is what cuBLAS forces, and it is the expensive half of this route's quality
// cost: activation outliers concentrate in a few input channels, so a token's absmax is set by
// those channels and every other channel is quantised against a step far larger than it needs.
// Measured at 1.2e-2 typically but 1.29e-1 on outlier-heavy inputs.
//
// The fix is exact rather than approximate. For a per-channel s, X[j,t]/s[j] paired with
// W[i,j]*s[j] leaves X@W unchanged, so choosing s to flatten the channel magnitudes costs nothing
// in the product while making the per-token quantisation of X far more accurate. The weight side is
// free here because this route already rewrites every weight byte on its way to int8; it is only
// affordable at all because of that.
//
// s[j] = (a[j] / geomean(a))^alpha with a[j] the channel's absmax over the chunk, so s is centred
// on 1 and alpha picks how much of the spread moves. alpha = 0 disables it exactly.
__global__ void fill_ones(float* __restrict__ out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { out[i] = 1.0F; }
}

// One thread per channel walking every token leaves k/256 blocks -- twenty of them for this model,
// on an eighty-two SM card -- so the grid is two-dimensional and the token axis is split across
// blocks that combine with an atomic. For non-negative floats the IEEE bit pattern is monotonic, so
// an integer atomicMax is an atomicMax on the value.
__global__ void channel_absmax(const __nv_bfloat16* __restrict__ x, int k, int tokens,
                               float* __restrict__ absmax) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) { return; }
    float peak = 0.0F;
    for (int t = blockIdx.y; t < tokens; t += gridDim.y) {
        peak = fmaxf(peak, fabsf(__bfloat162float(x[static_cast<std::size_t>(t) * k + j])));
    }
    atomicMax(reinterpret_cast<unsigned*>(absmax) + j, __float_as_uint(peak));
}

// A sum of logs rather than a product: k is thousands of terms and the product underflows.
//
// One block, and a tree rather than an atomic, because this has to be reproducible. Float atomicAdd
// commits in whatever order the blocks finish, so the geometric mean below -- and through it every
// channel scale, and through those every rounding decision in the quantiser -- came out slightly
// different on each run. That moved perplexity by ~0.04% between identical runs, which is a third
// of what the whole route costs, and made greedy output non-reproducible.
__global__ void channel_log_sum(const float* __restrict__ absmax, int k,
                                float* __restrict__ log_sum) {
    __shared__ float partial[kThreads];
    float sum = 0.0F;
    for (int j = static_cast<int>(threadIdx.x); j < k; j += kThreads) {
        sum += logf(fmaxf(absmax[j], 1e-20F));
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { *log_sum = partial[0]; }
}

__global__ void channel_scales(const float* __restrict__ absmax, const float* __restrict__ log_sum,
                               int k, float alpha, float* __restrict__ scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) { return; }
    const float geo = __expf(*log_sum / static_cast<float>(k));
    const float a   = fmaxf(absmax[j], 1e-20F);
    scale[j]        = __powf(a / fmaxf(geo, 1e-20F), alpha);
}

// The weight's row bound has to see the channel scales, since W is multiplied by them: the tight
// bound per group is its own fp16 scale times the largest channel scale inside it.
__global__ void group_scale_peaks(const float* __restrict__ channel_scale, int groups,
                                  float* __restrict__ peak) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) { return; }
    float best = 0.0F;
    for (int j = 0; j < kGroup; ++j) { best = fmaxf(best, channel_scale[g * kGroup + j]); }
    peak[g] = best;
}

// One block per token. x is [k, t] with k contiguous, so a token is one contiguous column.
__global__ void quantise_tokens_to_int8(const __nv_bfloat16* __restrict__ x, int k,
                                        const float* __restrict__ channel_scale,
                                        std::int8_t* __restrict__ out,
                                        float* __restrict__ token_scale) {
    const int token             = blockIdx.x;
    const __nv_bfloat16* x_col  = x + static_cast<std::size_t>(token) * k;
    std::int8_t* o_col          = out + static_cast<std::size_t>(token) * k;

    __shared__ float s_absmax[kThreads / 32];
    float local = 0.0F;
    for (int i = threadIdx.x; i < k; i += kThreads) {
        local = fmaxf(local, fabsf(__bfloat162float(x_col[i]) / channel_scale[i]));
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    }
    if ((threadIdx.x & 31) == 0) { s_absmax[threadIdx.x >> 5] = local; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float absmax = 0.0F;
        for (int w = 0; w < kThreads / 32; ++w) { absmax = fmaxf(absmax, s_absmax[w]); }
        s_absmax[0]        = absmax;
        token_scale[token] = absmax > 0.0F ? absmax / 127.0F : 1.0F;
    }
    __syncthreads();
    const float inv = s_absmax[0] > 0.0F ? 127.0F / s_absmax[0] : 0.0F;
    for (int i = threadIdx.x; i < k; i += kThreads) {
        o_col[i] = static_cast<std::int8_t>(fminf(
            fmaxf(rintf(__bfloat162float(x_col[i]) / channel_scale[i] * inv), -127.0F), 127.0F));
    }
}

// The rotated route's activations: one block per token, each 256-value block rotated as the
// weight's are (so the product is unchanged), then int8 under the token's absmax / 127. No channel
// equalisation: the rotation spreads the outliers it exists for, and measured better without it.
template <int Threads, int Words, int MinBlocks = 1>
__global__ void __launch_bounds__(Threads, MinBlocks) quantise_tokens_to_int8_rotated(
    const __nv_bfloat16* __restrict__ x, int k, std::int8_t* __restrict__ out,
    float* __restrict__ token_scale) {
    const int token            = blockIdx.x;
    const __nv_bfloat16* x_col = x + static_cast<std::size_t>(token) * k;
    std::int8_t* o_col         = out + static_cast<std::size_t>(token) * k;
    const int words            = k / 8;
    float v[Words][8];
    float local = 0.0F;
#pragma unroll
    for (int i = 0; i < Words; ++i) {
        const int w = static_cast<int>(threadIdx.x) + Threads * i;
        if (w < words) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x_col + 8 * w);
            const auto* h   = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f  = __bfloat1622float2(h[e]);
                v[i][2 * e]     = f.x;
                v[i][2 * e + 1] = f.y;
            }
            fwht256_warp(v[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) local = fmaxf(local, fabsf(v[i][e]));
        }
    }
    const float peak = rotated_block_absmax<Threads>(local);
    if (threadIdx.x == 0) { token_scale[token] = peak > 0.0F ? peak / 127.0F : 1.0F; }
    const float inv = peak > 0.0F ? 127.0F / peak : 0.0F;
#pragma unroll
    for (int i = 0; i < Words; ++i) {
        const int w = static_cast<int>(threadIdx.x) + Threads * i;
        if (w < words) {
            std::int8_t bytes[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                bytes[e] =
                    static_cast<std::int8_t>(fminf(fmaxf(rintf(v[i][e] * inv), -127.0F), 127.0F));
            }
            *reinterpret_cast<uint2*>(o_col + 8 * w) = *reinterpret_cast<const uint2*>(bytes);
        }
    }
}

template <int Threads, int Words, int MinBlocks = 1>
void launch_quantise_tokens_rotated(const __nv_bfloat16* x, int k, std::int8_t* out,
                                    float* token_scale, int tokens, cudaStream_t stream) {
    quantise_tokens_to_int8_rotated<Threads, Words, MinBlocks>
        <<<tokens, Threads, 0, stream>>>(x, k, out, token_scale);
}

void dispatch_quantise_tokens_rotated(const __nv_bfloat16* x, int k, std::int8_t* out,
                                      float* token_scale, int tokens, cudaStream_t stream) {
    if (k <= 2048) {
        launch_quantise_tokens_rotated<256, 1>(x, k, out, token_scale, tokens, stream);
    } else if (k <= 4096) {
        launch_quantise_tokens_rotated<512, 1>(x, k, out, token_scale, tokens, stream);
    } else if (k <= 8192) {
        launch_quantise_tokens_rotated<512, 2>(x, k, out, token_scale, tokens, stream);
    } else if (k <= 16384) {
        launch_quantise_tokens_rotated<1024, 2>(x, k, out, token_scale, tokens, stream);
    } else {
        launch_quantise_tokens_rotated<512, 5, 2>(x, k, out, token_scale, tokens, stream);
    }
}

__device__ __forceinline__ float silu(float v) { return v / (1.0F + __expf(-v)); }

// C is [n, t] column-major with ld = n (int32 from the int8 route, FP32 from the FP16 one); gate row
// i pairs with up row i + out_rows. Grid is (row groups, tokens): each thread handles four
// consecutive gate rows, loading accumulators and scales as vectors when aligned.
template <class Accumulator>
__global__ void swiglu_epilogue(const Accumulator* __restrict__ c, const float* __restrict__ row_scale,
                                const float* __restrict__ token_scale, int n, int out_rows,
                                int tokens, int token_base, __nv_bfloat16* __restrict__ out,
                                int out_ld) {
    const int row0 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x)) *
                     4;
    if (row0 >= out_rows) { return; }
    for (int token = static_cast<int>(blockIdx.y); token < tokens;
         token += static_cast<int>(gridDim.y)) {
        const int count    = min(4, out_rows - row0);
        const float ts     = token_scale[token_base + token];
        const Accumulator* gate_row = c + static_cast<std::size_t>(token) * n + row0;
        const Accumulator* up_row   = gate_row + out_rows;
        const float* gate_rs        = row_scale + row0;
        const float* up_rs          = gate_rs + out_rows;
        __nv_bfloat16* out_row =
            out + static_cast<std::size_t>(token_base + token) * out_ld + row0;
        const bool aligned = count == 4 && (out_rows & 3) == 0 && (n & 3) == 0 &&
                             (out_ld & 3) == 0 && (row0 & 3) == 0;
        if (aligned) {
            const float4 gr = *reinterpret_cast<const float4*>(gate_rs);
            const float4 ur = *reinterpret_cast<const float4*>(up_rs);
            const uint2 packed = [&] {
                if constexpr (std::is_same_v<Accumulator, int>) {
                    const int4 gv = *reinterpret_cast<const int4*>(gate_row);
                    const int4 uv = *reinterpret_cast<const int4*>(up_row);
                    const float g0 = static_cast<float>(gv.x) * gr.x * ts;
                    const float g1 = static_cast<float>(gv.y) * gr.y * ts;
                    const float g2 = static_cast<float>(gv.z) * gr.z * ts;
                    const float g3 = static_cast<float>(gv.w) * gr.w * ts;
                    const float u0 = static_cast<float>(uv.x) * ur.x * ts;
                    const float u1 = static_cast<float>(uv.y) * ur.y * ts;
                    const float u2 = static_cast<float>(uv.z) * ur.z * ts;
                    const float u3 = static_cast<float>(uv.w) * ur.w * ts;
                    return make_uint2(pack_bf16x2(silu(g0) * u0, silu(g1) * u1),
                                      pack_bf16x2(silu(g2) * u2, silu(g3) * u3));
                } else {
                    const float4 gv = *reinterpret_cast<const float4*>(gate_row);
                    const float4 uv = *reinterpret_cast<const float4*>(up_row);
                    const float g0 = gv.x * gr.x * ts;
                    const float g1 = gv.y * gr.y * ts;
                    const float g2 = gv.z * gr.z * ts;
                    const float g3 = gv.w * gr.w * ts;
                    const float u0 = uv.x * ur.x * ts;
                    const float u1 = uv.y * ur.y * ts;
                    const float u2 = uv.z * ur.z * ts;
                    const float u3 = uv.w * ur.w * ts;
                    return make_uint2(pack_bf16x2(silu(g0) * u0, silu(g1) * u1),
                                      pack_bf16x2(silu(g2) * u2, silu(g3) * u3));
                }
            }();
            *reinterpret_cast<uint2*>(out_row) = packed;
            continue;
        }
        for (int i = 0; i < count; ++i) {
            const float gate = static_cast<float>(gate_row[i]) * gate_rs[i] * ts;
            const float up   = static_cast<float>(up_row[i]) * up_rs[i] * ts;
            out_row[i]       = __float2bfloat16(silu(gate) * up);
        }
    }
}

// dst[r, t] = C[row_begin + r, t] rescaled. One destination of a split parent.
// Grid is (row groups, tokens): each thread handles four consecutive rows, avoiding the per-element
// integer div/mod of the flat layout and loading the int32/FP32 accumulators and row scales as
// vectors when aligned.
template <class Accumulator>
__global__ void store_epilogue(const Accumulator* __restrict__ c, const float* __restrict__ row_scale,
                               const float* __restrict__ token_scale, int n, int row_begin,
                               int rows, int tokens, int token_base, int leading, int dst_begin,
                               __nv_bfloat16* __restrict__ out) {
    const int row0 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x)) *
                     4;
    if (row0 >= rows) { return; }
    for (int token = static_cast<int>(blockIdx.y); token < tokens;
         token += static_cast<int>(gridDim.y)) {
        const int base      = row_begin + row0;
        const int count     = min(4, rows - row0);
        const float ts      = token_scale[token_base + token];
        const Accumulator* c_row = c + static_cast<std::size_t>(token) * n + base;
        const float* rs          = row_scale + base;
        __nv_bfloat16* out_row =
            out + static_cast<std::size_t>(token_base + token) * leading + dst_begin + row0;
        const bool aligned = count == 4 && (base & 3) == 0 && (n & 3) == 0 &&
                             ((dst_begin + row0) & 3) == 0 && (leading & 3) == 0;
        if (aligned) {
            const float4 rv = *reinterpret_cast<const float4*>(rs);
            if constexpr (std::is_same_v<Accumulator, int>) {
                const int4 cv = *reinterpret_cast<const int4*>(c_row);
                const uint2 packed =
                    make_uint2(pack_bf16x2(static_cast<float>(cv.x) * rv.x * ts,
                                           static_cast<float>(cv.y) * rv.y * ts),
                               pack_bf16x2(static_cast<float>(cv.z) * rv.z * ts,
                                           static_cast<float>(cv.w) * rv.w * ts));
                *reinterpret_cast<uint2*>(out_row) = packed;
            } else {
                const float4 cv = *reinterpret_cast<const float4*>(c_row);
                const uint2 packed =
                    make_uint2(pack_bf16x2(cv.x * rv.x * ts, cv.y * rv.y * ts),
                               pack_bf16x2(cv.z * rv.z * ts, cv.w * rv.w * ts));
                *reinterpret_cast<uint2*>(out_row) = packed;
            }
            continue;
        }
        for (int i = 0; i < count; ++i) {
            out_row[i] = __float2bfloat16(static_cast<float>(c_row[i]) * rs[i] * ts);
        }
    }
}

template <class Accumulator>
__global__ void add_epilogue(const Accumulator* __restrict__ c, const float* __restrict__ row_scale,
                             const float* __restrict__ token_scale, int n, int tokens,
                             int token_base, __nv_bfloat16* __restrict__ residual, int out_ld) {
    const int row0 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x)) *
                     4;
    if (row0 >= n) { return; }
    for (int token = static_cast<int>(blockIdx.y); token < tokens;
         token += static_cast<int>(gridDim.y)) {
        const int count     = min(4, n - row0);
        const float ts      = token_scale[token_base + token];
        const Accumulator* c_row = c + static_cast<std::size_t>(token) * n + row0;
        const float* rs          = row_scale + row0;
        __nv_bfloat16* slot =
            residual + static_cast<std::size_t>(token_base + token) * out_ld + row0;
        const bool aligned = count == 4 && (n & 3) == 0 && (out_ld & 3) == 0 && (row0 & 3) == 0;
        if (aligned) {
            const float4 rv = *reinterpret_cast<const float4*>(rs);
            const __nv_bfloat162* slot2 = reinterpret_cast<const __nv_bfloat162*>(slot);
            const float2 r01            = __bfloat1622float2(slot2[0]);
            const float2 r23            = __bfloat1622float2(slot2[1]);
            const uint2 packed          = [&] {
                if constexpr (std::is_same_v<Accumulator, int>) {
                    const int4 cv = *reinterpret_cast<const int4*>(c_row);
                    return make_uint2(pack_bf16x2(r01.x + static_cast<float>(cv.x) * rv.x * ts,
                                                  r01.y + static_cast<float>(cv.y) * rv.y * ts),
                                      pack_bf16x2(r23.x + static_cast<float>(cv.z) * rv.z * ts,
                                                  r23.y + static_cast<float>(cv.w) * rv.w * ts));
                } else {
                    const float4 cv = *reinterpret_cast<const float4*>(c_row);
                    return make_uint2(
                        pack_bf16x2(r01.x + cv.x * rv.x * ts, r01.y + cv.y * rv.y * ts),
                        pack_bf16x2(r23.x + cv.z * rv.z * ts, r23.y + cv.w * rv.w * ts));
                }
            }();
            *reinterpret_cast<uint2*>(slot) = packed;
            continue;
        }
        for (int i = 0; i < count; ++i) {
            const float value = static_cast<float>(c_row[i]) * rs[i] * ts;
            slot[i] = __float2bfloat16(__bfloat162float(slot[i]) + value);
        }
    }
}

} // namespace

std::int32_t cublas_token_tile(std::int32_t rows, std::int32_t tokens) {
    const auto per_token = static_cast<std::size_t>(rows) * sizeof(int);
    auto tile            = static_cast<std::int32_t>(kCublasTileBudgetBytes / per_token);
    tile                 = (tile / 128) * 128;              // keep tiles a whole number of warps' work
    tile                 = std::max(tile, 128);
    return std::min(tile, tokens);
}

namespace {

// Bytes per materialised weight or activation element: int8, or FP16 on the FP16 route.
constexpr std::size_t kElementBytes = kFp16Route ? sizeof(__half) : sizeof(std::int8_t);

struct Scratch {
    void* w              = nullptr; // [n, k], int8 or FP16
    float* row_scale     = nullptr;
    void* x              = nullptr; // [t, k], int8 or FP16
    float* token_scale   = nullptr;
    GemmAccumulator* c32 = nullptr;
    float* channel_scale = nullptr;
    float* group_peak    = nullptr;
    float* reduction     = nullptr; // one float: the log-sum behind the geometric mean
};

std::size_t aligned_256(std::size_t bytes) { return ((bytes + 255) / 256) * 256; }

Scratch take_scratch(WorkspaceArena& ws, std::int32_t n, std::int32_t k, std::int32_t tokens) {
    const auto tile = static_cast<std::size_t>(cublas_token_tile(n, tokens));
    Scratch s;
    s.w = ws.alloc_bytes(aligned_256(static_cast<std::size_t>(n) * k * kElementBytes)).data;
    s.row_scale = static_cast<float*>(
        ws.alloc_bytes(aligned_256(static_cast<std::size_t>(n) * sizeof(float))).data);
    s.x = ws.alloc_bytes(aligned_256(static_cast<std::size_t>(k) * tokens * kElementBytes)).data;
    s.token_scale = static_cast<float*>(
        ws.alloc_bytes(aligned_256(static_cast<std::size_t>(tokens) * sizeof(float))).data);
    s.c32 = static_cast<GemmAccumulator*>(
        ws.alloc_bytes(aligned_256(static_cast<std::size_t>(n) * tile * sizeof(GemmAccumulator)))
            .data);
    s.channel_scale = static_cast<float*>(
        ws.alloc_bytes(aligned_256(static_cast<std::size_t>(k) * 2 * sizeof(float))).data);
    s.group_peak = s.channel_scale + k; // the absmax pass borrows this before the peaks need it
    s.reduction  = static_cast<float*>(ws.alloc_bytes(aligned_256(sizeof(float))).data);
    return s;
}

// A GGML Q4_K weight takes the rotated form of the route (fwht256_warp on both sides of the
// product, no channel equalisation).
bool rotated_format(QType qtype) { return qtype == QType::GGML_Q4_K; }

// Materialise the weight once, quantise the activations once, then walk the tokens in tiles.
// The activation half: channel equalisation (or the rotation) and the per-token quantisation.
// Depends only on x, k and whether the weights are rotated, so parents sharing an input share this.
void prepare_activations(const Tensor& x, std::int32_t tokens, std::int32_t k, bool rotated,
                         const Scratch& s, cudaStream_t stream) {
    if constexpr (kFp16Route) {
        convert_tokens_to_fp16<<<tokens, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), k, static_cast<__half*>(s.x),
            s.token_scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (rotated) {
        dispatch_quantise_tokens_rotated(static_cast<const __nv_bfloat16*>(x.data), k,
                                         static_cast<std::int8_t*>(s.x), s.token_scale, tokens,
                                         stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int groups = k / kGroup;
    // Channel equalisation first: the weight dequantise and the token quantise both consume it.
    const float alpha = kChannelEqualisationAlpha;
    const int chan_blocks = (k + 255) / 256;
    if (alpha > 0.0F) {
        CUDA_CHECK(cudaMemsetAsync(s.group_peak, 0, static_cast<std::size_t>(k) * sizeof(float),
                                   stream));
        // Enough token slices to fill the card, but never more than there are tokens.
        const int token_slices = std::min(tokens, 64);
        const dim3 absmax_grid(static_cast<unsigned>(chan_blocks),
                               static_cast<unsigned>(token_slices));
        channel_absmax<<<absmax_grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), k, tokens, s.group_peak);
        channel_log_sum<<<1, kThreads, 0, stream>>>(s.group_peak, k, s.reduction);
        channel_scales<<<chan_blocks, 256, 0, stream>>>(s.group_peak, s.reduction, k, alpha,
                                                        s.channel_scale);
    } else {
        // A scale of one everywhere is the identity, so the kernels below need no second form.
        fill_ones<<<chan_blocks, 256, 0, stream>>>(s.channel_scale, k);
    }
    group_scale_peaks<<<(groups + 255) / 256, 256, 0, stream>>>(s.channel_scale, groups,
                                                                s.group_peak);
    CUDA_CHECK(cudaGetLastError());

    quantise_tokens_to_int8<<<tokens, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), k, s.channel_scale,
        static_cast<std::int8_t*>(s.x), s.token_scale);
    CUDA_CHECK(cudaGetLastError());
}

// The weight half. Separate because a split parent is materialised once and read by several
// destinations, and because parents sharing an input share prepare_activations above.
void materialise_weight(const Weight& weight, const Scratch& s, cudaStream_t stream) {
    const auto n     = weight.n;
    const auto k     = weight.k;
    const int groups = k / kGroup;
    auto* codes      = static_cast<const std::uint8_t*>(weight.qdata);
    auto* high       = static_cast<const std::uint8_t*>(weight.qhigh);
    auto* scales     = static_cast<const __half*>(weight.scales);
    if constexpr (kFp16Route) {
        auto* w16 = static_cast<__half*>(s.w);
        if (weight.qtype == QType::NVFP4) {
            dequantise_nvfp4_row_to_fp16<<<n, kThreads, 0, stream>>>(
                codes, static_cast<const std::uint8_t*>(weight.scales), k,
                1.0F / weight.weight_scale_divisor, w16, s.row_scale);
        } else if (weight.qtype == QType::FP8_E4M3FN_ROW_BF16) {
            dequantise_fp8_row_to_fp16<<<n, kThreads, 0, stream>>>(
                codes, static_cast<const __nv_bfloat16*>(weight.scales), k, w16, s.row_scale);
        } else if (weight.qtype == QType::T2_G128_FP16) {
            dequantise_t2_row_to_fp16<<<n, kThreads, 0, stream>>>(
                static_cast<const std::uint32_t*>(weight.qdata), scales, k, w16, s.row_scale);
        } else if (weight.qtype == QType::Q8_G32_FP16) {
            dequantise_q8_row_to_fp16<<<n, kThreads, 0, stream>>>(
                static_cast<const std::int8_t*>(weight.qdata), scales, k, w16, s.row_scale);
        } else if (weight.qtype == QType::Q5_G64_FP16) {
            dequantise_row_to_fp16<true><<<n, kThreads, 0, stream>>>(codes, high, scales, groups,
                                                                     w16, s.row_scale);
        } else {
            dequantise_row_to_fp16<false><<<n, kThreads, 0, stream>>>(codes, nullptr, scales,
                                                                      groups, w16, s.row_scale);
        }
    } else {
        auto* w8 = static_cast<std::int8_t*>(s.w);
        if (weight.qtype == QType::GGML_Q4_K) {
            const auto launch_q4k = [&]<int Threads, int Words, int MinBlocks = 1>() {
                dequantise_q4k_row_to_int8<Threads, Words, MinBlocks>
                    <<<n, Threads, 0, stream>>>(codes, k, w8, s.row_scale);
            };
            if (k <= 2048) {
                launch_q4k.template operator()<256, 1>();
            } else if (k <= 4096) {
                launch_q4k.template operator()<512, 1>();
            } else if (k <= 8192) {
                launch_q4k.template operator()<512, 2>();
            } else if (k <= 16384) {
                launch_q4k.template operator()<1024, 2>();
            } else {
                launch_q4k.template operator()<512, 5, 2>();
            }
        } else if (weight.qtype == QType::Q5_G64_FP16) {
            dequantise_row_to_int8<true><<<n, kThreads, 0, stream>>>(
                codes, high, scales, groups, s.channel_scale, s.group_peak, w8, s.row_scale);
        } else {
            dequantise_row_to_int8<false><<<n, kThreads, 0, stream>>>(
                codes, nullptr, scales, groups, s.channel_scale, s.group_peak, w8, s.row_scale);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void prepare(const Weight& weight, const Tensor& x, std::int32_t tokens, const Scratch& s,
             cudaStream_t stream) {
    prepare_activations(x, tokens, weight.k, rotated_format(weight.qtype), s, stream);
    materialise_weight(weight, s, stream);
}

void gemm_tile(cublasHandle_t blas, const Scratch& s, std::int32_t n, std::int32_t k,
               std::int32_t token_base, std::int32_t tile) {
    if constexpr (kFp16Route) {
        const float alpha = 1.0F;
        const float beta  = 0.0F;
        check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tile, k, &alpha, s.w,
                                CUDA_R_16F, k,
                                static_cast<const __half*>(s.x) +
                                    static_cast<std::size_t>(token_base) * k,
                                CUDA_R_16F, k, &beta, s.c32, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                   "cublasGemmEx");
    } else {
        const int alpha = 1;
        const int beta  = 0;
        check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tile, k, &alpha, s.w, CUDA_R_8I,
                                k,
                                static_cast<const std::int8_t*>(s.x) +
                                    static_cast<std::size_t>(token_base) * k,
                                CUDA_R_8I, k, &beta, s.c32, CUDA_R_32I, n, CUBLAS_COMPUTE_32I,
                                CUBLAS_GEMM_DEFAULT),
                   "cublasGemmEx");
    }
}

} // namespace

bool w4_cublas_prefill_supported(const Weight& weight, std::int32_t tokens) {
    // NVFP4 and FP8 take the FP16 route only (cublas_prefill_admits_fp), where both materialise
    // exactly; the validators of their own formats have already fixed the planes' geometry.
    if (weight.qtype == QType::NVFP4) {
        return kFp16Route && tokens > 0 && weight.qdata != nullptr && weight.scales != nullptr &&
               weight.layout == QuantLayout::BlockScaleK16M128x4 && weight.n % 128 == 0 &&
               weight.k % 64 == 0 && weight.padded_shape[1] == weight.k &&
               weight.weight_scale_divisor > 0.0F;
    }
    if (weight.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        return kFp16Route && tokens > 0 && weight.qdata != nullptr && weight.scales != nullptr &&
               weight.layout == QuantLayout::RowScale && weight.scale_dtype == DType::BF16 &&
               weight.k % 8 == 0 && weight.padded_shape[1] == weight.k;
    }
    if (weight.qtype == QType::GGML_Q4_K) {
        // The int8 route only: Q4_K's affine sub-blocks take one rounding to int8 under a row
        // scale.
        return !kFp16Route && tokens > 0 && weight.qdata != nullptr &&
               weight.layout == QuantLayout::GgmlBlocks && weight.k % 256 == 0 &&
               weight.k <= kRotatedMaxK;
    }
    if (tokens <= 0 || !is_row_split(weight.layout) || weight.qdata == nullptr ||
        weight.scales == nullptr || weight.scale_dtype != DType::FP16) {
        return false;
    }
    if (weight.qtype == QType::T2_G128_FP16) {
        // The FP16 route only (cublas_prefill_admits_t2); unpadded rows of whole 16-code words.
        return cublas_prefill_admits_t2() && weight.group == kT2Group &&
               weight.k % kT2Group == 0 && weight.padded_shape[1] == weight.k &&
               weight.qhigh == nullptr;
    }
    if (weight.qtype == QType::Q8_G32_FP16) {
        // The FP16 route only (cublas_prefill_admits_q8); unpadded rows of whole 8-code words.
        return kFp16Route && weight.group == kQ8Group && weight.k % kQ8Group == 0 &&
               weight.padded_shape[1] == weight.k;
    }
    return weight.group == kGroup && weight.k % kGroup == 0 &&
           (weight.qtype == QType::Q4_G64_FP16 ||
            (weight.qtype == QType::Q5_G64_FP16 && weight.qhigh != nullptr));
}

bool cublas_prefill_admits_q8() noexcept { return kFp16Route; }
bool cublas_prefill_admits_fp() noexcept { return kFp16Route; }
bool cublas_prefill_admits_t2() noexcept {
    // NINFER_SM70_T2_PREFILL_CUBLAS=0 keeps T2 prefill on its own kernels (same-binary A/B).
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_T2_PREFILL_CUBLAS");
        return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
    }();
    return kFp16Route && enabled;
}

// The FP formats share the Q4 / Q5 gates: below the narrow gate (65) NVFP4 and FP8 run 2..64 tokens
// on the streaming tensor-core tiles (nvfp4_stream_format.cuh, fp8_stream_format.cuh), which beat
// the route's FP16 expansion there. V100, nvidia/Qwen3.8-27B-NVFP4-QAD, whole-prompt prefill tok/s:
//   prompt tokens            11     18     28     47     93
//   FP8 from 17 (no tiles) 185.1  155.9  224.0  248.0  282.7
//   FP8 tiles to 64        182.9  236.4  322.5  304.6  284.0

std::size_t w4_cublas_prefill_workspace_capacity_bytes(std::int32_t rows, std::int32_t cols,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens) {
    if (rows <= 0 || cols <= 0 || min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("cuBLAS prefill workspace: invalid interval");
    }
    const auto n    = static_cast<std::size_t>(rows);
    const auto k    = static_cast<std::size_t>(cols);
    const auto t    = static_cast<std::size_t>(max_tokens);
    const auto tile = static_cast<std::size_t>(cublas_token_tile(rows, max_tokens));
    return aligned_256(n * k * kElementBytes) + aligned_256(n * sizeof(float)) +
           aligned_256(k * t * kElementBytes) + aligned_256(t * sizeof(float)) +
           aligned_256(n * tile * sizeof(GemmAccumulator)) +
           aligned_256(k * 2 * sizeof(float)) + aligned_256(sizeof(float));
}

bool w4_cublas_prefill_fits(const WorkspaceArena& workspace, std::int32_t rows, std::int32_t cols,
                            std::int32_t tokens) {
    if (rows <= 0 || cols <= 0 || tokens <= 0) { return false; }
    const std::size_t free = workspace.capacity() - workspace.used();
    return w4_cublas_prefill_workspace_capacity_bytes(rows, cols, tokens, tokens) <= free;
}

void w4_cublas_swiglu_launch(const Tensor& x, const Weight& gate_up, Tensor& out,
                             WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    const std::int32_t n      = gate_up.n;
    const std::int32_t k      = gate_up.k;
    const std::int32_t out_rows = out.ne[0];
    if (!w4_cublas_prefill_supported(gate_up, tokens) || out_rows * 2 != n) {
        throw std::invalid_argument("cuBLAS prefill swiglu: unsupported shape");
    }
    const auto scope = workspace.scope();
    const Scratch s  = take_scratch(workspace, n, k, tokens);
    prepare(gate_up, x, tokens, s, stream);

    cublasHandle_t blas = handle_for_current_device();
    check_blas(cublasSetStream(blas, stream), "cublasSetStream");
    const std::int32_t step = cublas_token_tile(n, tokens);
    for (std::int32_t base = 0; base < tokens; base += step) {
        const std::int32_t tile = std::min(step, tokens - base);
        gemm_tile(blas, s, n, k, base, tile);
        const dim3 grid((out_rows + 1023) / 1024, std::min(tile, 65535));
        swiglu_epilogue<<<grid, 256, 0, stream>>>(
            s.c32, s.row_scale, s.token_scale, n, out_rows, tile, base,
            static_cast<__nv_bfloat16*>(out.data), out_rows);
        CUDA_CHECK(cudaGetLastError());
    }
}

void w4_cublas_add_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    const std::int32_t n      = weight.n;
    const std::int32_t k      = weight.k;
    if (!w4_cublas_prefill_supported(weight, tokens) || residual.ne[0] != n) {
        throw std::invalid_argument("cuBLAS prefill add: unsupported shape");
    }
    const auto scope = workspace.scope();
    const Scratch s  = take_scratch(workspace, n, k, tokens);
    prepare(weight, x, tokens, s, stream);

    cublasHandle_t blas = handle_for_current_device();
    check_blas(cublasSetStream(blas, stream), "cublasSetStream");
    const std::int32_t step = cublas_token_tile(n, tokens);
    for (std::int32_t base = 0; base < tokens; base += step) {
        const std::int32_t tile = std::min(step, tokens - base);
        gemm_tile(blas, s, n, k, base, tile);
        const dim3 grid((n + 1023) / 1024, std::min(tile, 65535));
        add_epilogue<<<grid, 256, 0, stream>>>(s.c32, s.row_scale, s.token_scale, n, tile, base,
                                               static_cast<__nv_bfloat16*>(residual.data), n);
        CUDA_CHECK(cudaGetLastError());
    }
}

bool w4_cublas_projection_supported(const CublasProjection* parents, int parent_count,
                                   std::int32_t tokens) {
    if (parents == nullptr || parent_count <= 0) { return false; }
    const std::int32_t k = parents[0].weight != nullptr ? parents[0].weight->k : 0;
    for (int p = 0; p < parent_count; ++p) {
        const auto& parent = parents[p];
        if (parent.weight == nullptr || parent.destination_count <= 0 ||
            parent.destinations == nullptr) {
            return false;
        }
        // One activation quantisation serves every parent, so they must share an input width and
        // whether it is rotated.
        if (parent.weight->k != k ||
            rotated_format(parent.weight->qtype) != rotated_format(parents[0].weight->qtype)) {
            return false;
        }
        if (!w4_cublas_prefill_supported(*parent.weight, tokens)) { return false; }
        for (int d = 0; d < parent.destination_count; ++d) {
            const auto& dst = parent.destinations[d];
            if (dst.data == nullptr || dst.rows <= 0 || dst.row_begin < 0 ||
                dst.row_begin + dst.rows > parent.weight->n || dst.begin < 0 ||
                dst.begin + dst.rows > dst.leading) {
                return false;
            }
        }
    }
    return true;
}

std::size_t w4_cublas_projection_workspace_capacity_bytes(std::int32_t max_rows, std::int32_t cols,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens) {
    return w4_cublas_prefill_workspace_capacity_bytes(max_rows, cols, min_tokens, max_tokens);
}

bool w4_cublas_projection_fits(const WorkspaceArena& workspace, const CublasProjection* parents,
                               int parent_count, std::int32_t tokens) {
    if (parents == nullptr || parent_count <= 0 || parents[0].weight == nullptr) { return false; }
    std::int32_t max_rows = 0;
    for (int p = 0; p < parent_count; ++p) {
        if (parents[p].weight == nullptr) { return false; }
        max_rows = std::max(max_rows, parents[p].weight->n);
    }
    return w4_cublas_prefill_fits(workspace, max_rows, parents[0].weight->k, tokens);
}

void w4_cublas_projection_launch(const Tensor& x, const CublasProjection* parents, int parent_count,
                                 WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (!w4_cublas_projection_supported(parents, parent_count, tokens)) {
        throw std::invalid_argument("cuBLAS projection: unsupported profile");
    }
    const std::int32_t k = parents[0].weight->k;
    std::int32_t max_rows = 0;
    for (int p = 0; p < parent_count; ++p) {
        max_rows = std::max(max_rows, parents[p].weight->n);
    }

    const auto scope = workspace.scope();
    const Scratch s  = take_scratch(workspace, max_rows, k, tokens);
    prepare_activations(x, tokens, k, rotated_format(parents[0].weight->qtype), s, stream);

    cublasHandle_t blas = handle_for_current_device();
    check_blas(cublasSetStream(blas, stream), "cublasSetStream");
    // One tile width for every parent, taken from the widest: the int32 output buffer is shared, and
    // a narrower parent would otherwise be handed a larger tile than that buffer was sized for.
    const std::int32_t step = cublas_token_tile(max_rows, tokens);

    for (int p = 0; p < parent_count; ++p) {
        const auto& parent      = parents[p];
        const std::int32_t n    = parent.weight->n;
        materialise_weight(*parent.weight, s, stream);
        for (std::int32_t base = 0; base < tokens; base += step) {
            const std::int32_t tile = std::min(step, tokens - base);
            gemm_tile(blas, s, n, k, base, tile);
            for (int d = 0; d < parent.destination_count; ++d) {
                const auto& dst = parent.destinations[d];
                const dim3 grid((dst.rows + 1023) / 1024, std::min(tile, 65535));
                store_epilogue<<<grid, 256, 0, stream>>>(
                    s.c32, s.row_scale, s.token_scale, n, dst.row_begin, dst.rows, tile, base,
                    dst.leading, dst.begin, static_cast<__nv_bfloat16*>(dst.data));
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace ninfer::ops::detail
