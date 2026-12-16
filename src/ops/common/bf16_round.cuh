#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

// FP32 -> BF16, round to nearest even, with the bits of __float2bfloat16_rn for every binary32.
// On targets without cvt.rn.bf16.f32 (sm_70) cuda_bf16.hpp rounds in software: three compares, two selects and an
// increment a value. Here it is an add of 0x7FFF plus the kept part's low bit, a shift and the NaN select, about
// half the instructions; the elementwise kernels of a Volta prefill (the hyper-connection's stats and collapse,
// the MoE combine, the Linear finishers) round two to five values an element. Checked on all 2^32 inputs
// (tools/volta-lab/probes/bf16_check.cu). Other targets keep the instruction.
__device__ __forceinline__ std::uint32_t bf16_bits_rn(float x) {
#if defined(NINFER_SM70)
    const std::uint32_t u = __float_as_uint(x);
    const std::uint32_t r = (u + 0x7FFFU + ((u >> 16) & 1U)) >> 16;
    return (u & 0x7FFFFFFFU) > 0x7F800000U ? 0x7FFFU : r;
#else
    const __nv_bfloat16 b = __float2bfloat16_rn(x);
    return *reinterpret_cast<const unsigned short*>(&b);
#endif
}

// As __float2bfloat16_rn.
__device__ __forceinline__ __nv_bfloat16 bf16_rn(float x) {
#if defined(NINFER_SM70)
    __nv_bfloat16 b;
    *reinterpret_cast<unsigned short*>(&b) = static_cast<unsigned short>(bf16_bits_rn(x));
    return b;
#else
    return __float2bfloat16_rn(x);
#endif
}

// As __floats2bfloat162_rn.
__device__ __forceinline__ __nv_bfloat162 bf16x2_rn(float lo, float hi) {
#if defined(NINFER_SM70)
    __nv_bfloat162 b;
    *reinterpret_cast<std::uint32_t*>(&b) = bf16_bits_rn(lo) | (bf16_bits_rn(hi) << 16);
    return b;
#else
    return __floats2bfloat162_rn(lo, hi);
#endif
}

// As __bfloat162float(__float2bfloat16_rn(x)): the rounded value.
__device__ __forceinline__ float bf16_value_rn(float x) {
#if defined(NINFER_SM70)
    return __uint_as_float(bf16_bits_rn(x) << 16);
#else
    return __bfloat162float(__float2bfloat16_rn(x));
#endif
}

} // namespace ninfer::ops
