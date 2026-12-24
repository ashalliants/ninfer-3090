#include "core/weight.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "ops/linear/q5/q5_rowsplit_storage.cuh"
#include "ops/linear/q6/q6_rowsplit_storage.cuh"
#include "ops/linear/q8/q8_rowsplit_storage.cuh"
#include "ops/sparse_moe/sparse_moe_route.cuh"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kHidden           = 2048;
constexpr int kIntermediate     = 512;

// The kernel-side routing descriptor for one launch (uniform across every warp).
inline SparseMoeRouteParams route_params(const SparseMoeWeights& weights) {
    return {weights.experts,
            weights.sigmoid_routing
                ? static_cast<const float*>(weights.router_bias.data)
                : nullptr,
            weights.routed_scale, weights.sigmoid_routing, weights.shared_gated};
}

// Router-plane rows the D1 grid and the score lifetime cover: one row per expert, plus the
// shared-expert gate row when the shared expert is gated.
inline int router_rows(const SparseMoeWeights& weights) {
    return weights.experts + (weights.shared_gated ? 1 : 0);
}
constexpr int kD1Warps          = 8;
constexpr int kAdaptiveD3Blocks = 5 * kIntermediate;
constexpr int kAdaptiveD4Blocks = 5 * (kHidden / 4);

__device__ __forceinline__ float dot_bf16_eight(const __nv_bfloat16* a, const __nv_bfloat16* b) {
    const uint4 av  = load_vec<uint4>(a);
    const uint4 bv  = load_vec<uint4>(b);
    const float2 a0 = bf16x2_bits_to_float2(av.x);
    const float2 a1 = bf16x2_bits_to_float2(av.y);
    const float2 a2 = bf16x2_bits_to_float2(av.z);
    const float2 a3 = bf16x2_bits_to_float2(av.w);
    const float2 b0 = bf16x2_bits_to_float2(bv.x);
    const float2 b1 = bf16x2_bits_to_float2(bv.y);
    const float2 b2 = bf16x2_bits_to_float2(bv.z);
    const float2 b3 = bf16x2_bits_to_float2(bv.w);
    float sum       = 0.0f;
    sum             = fmaf(a0.x, b0.x, sum);
    sum             = fmaf(a0.y, b0.y, sum);
    sum             = fmaf(a1.x, b1.x, sum);
    sum             = fmaf(a1.y, b1.y, sum);
    sum             = fmaf(a2.x, b2.x, sum);
    sum             = fmaf(a2.y, b2.y, sum);
    sum             = fmaf(a3.x, b3.x, sum);
    sum             = fmaf(a3.y, b3.y, sum);
    return sum;
}

__device__ __forceinline__ float router_row_dot(const __nv_bfloat16* x, const __nv_bfloat16* row) {
    constexpr int kSlice = kHidden / kD1Warps;
    constexpr int kVecs  = kSlice / (32 * 8);
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    float sum            = 0.0f;
#pragma unroll
    for (int vector = 0; vector < kVecs; ++vector) {
        const int k = warp * kSlice + vector * 32 * 8 + lane * 8;
        sum += dot_bf16_eight(row + k, x + k);
    }
    return warp_reduce_sum(sum);
}

struct alignas(16) PackedInput {
    unsigned even;
    unsigned odd;
    int correction;
    float scale;
};

static_assert(sizeof(PackedInput) == 16 && kHidden == 8 * kD1Warps * 32);
__device__ __forceinline__ void pack_input(const __nv_bfloat16* x, PackedInput* out);

template <bool Pack>
__global__ void
sparse_moe_d1_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ router,
                     float* __restrict__ scores, const char* __restrict__ shared_down_codes,
                     unsigned long long shared_down_bytes, PackedInput* packed) {
    if constexpr (Pack) {
        x += blockIdx.y * kHidden;
        packed += blockIdx.y * (kHidden / 8);
        scores += blockIdx.y * (gridDim.x - 1);
        if (blockIdx.x == gridDim.x - 1) {
            pack_input(x, packed);
            return;
        }
    }
    __shared__ float partial[kD1Warps];
    const int row   = static_cast<int>(blockIdx.x);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const float dot = router_row_dot(x, router + static_cast<std::int64_t>(row) * kHidden);
    if (lane == 0) { partial[warp] = dot; }
    __syncthreads();
    if (warp == 0) {
        float value = lane < kD1Warps ? partial[lane] : 0.0f;
        value       = warp_reduce_sum<kD1Warps>(value);
        if (lane == 0) { scores[row] = value; }
    }
    if (shared_down_codes != nullptr) {
        // Warm L2 for the shared-expert down codes that D4's shared warp
        // (the block's long pole) will stream at t~14.3us. Pure cache hint.
        const unsigned long long offset =
            (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 128ull;
        if (offset < shared_down_bytes) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(shared_down_codes + offset));
        }
    }
}

template <int TopK>
__global__ void sparse_moe_d2_warp_kernel(const float* __restrict__ scores,
                                          const SparseMoeRouteParams route, int* __restrict__ ids,
                                          float* __restrict__ alpha,
                                          float* __restrict__ shared_scale) {
    __shared__ float selected_logits[TopK];
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    sparse_moe_select_topk_warp<TopK>(scores, route, ids, alpha, shared_scale, selected_logits);
}

#if defined(NINFER_SM70)
__global__ void sparse_moe_d2_sigmoid_kernel(const float* scores, SparseMoeRouteParams route,
                                             int* ids, float* alpha, float* shared_scale) {
    scores += blockIdx.x * (160 + int(route.shared_gated));
    ids += blockIdx.x * 16;
    alpha += blockIdx.x * 16;
    shared_scale += blockIdx.x;
    select_sigmoid_top16_160(scores, route.bias, route.scale, ids, alpha);
    if (threadIdx.x == 0) *shared_scale = route.shared_gated ? sigmoid(scores[160]) : 1.0f;
}
#endif

struct Q4Codec {
    static constexpr int kGroupK         = 64;
    static constexpr bool kD3PackedWord8 = true;
};

struct Q5Codec {
    static constexpr int kGroupK       = 64;
    static constexpr bool kPackedWord8 = true;

    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* high, const std::uint8_t* scales,
               std::int64_t group_index, int lane_in_group, float (&weights)[8]) {
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
            codes + group_index * Q5RowSplitStorage::kCodeBytesPerGroup + lane_in_group * 4);
        const std::uint8_t high_bits =
            high[group_index * Q5RowSplitStorage::kHighBytesPerGroup + lane_in_group];
        const auto scale_bits = *reinterpret_cast<const std::uint16_t*>(
            scales + group_index * Q5RowSplitStorage::kScaleBytesPerGroup);
        Q5SimtDecodeAtom::decode_eight(packed, high_bits, scale_bits, weights);
    }
};

struct Q6Codec {
    static constexpr int kGroupK       = 64;
    static constexpr bool kPackedWord8 = true;

    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* high, const std::uint8_t* scales,
               std::int64_t group_index, int lane_in_group, float (&weights)[8]) {
        const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
            codes + group_index * Q6RowSplitStorage::kCodeBytesPerGroup + lane_in_group * 4);
        const std::uint16_t high_bits = *reinterpret_cast<const std::uint16_t*>(
            high + group_index * Q6RowSplitStorage::kHighBytesPerGroup + lane_in_group * 2);
        const auto scale_bits = *reinterpret_cast<const std::uint16_t*>(
            scales + group_index * Q6RowSplitStorage::kScaleBytesPerGroup);
        Q6SimtDecodeAtom::decode_eight(packed, high_bits, scale_bits, weights);
    }
};

#if defined(NINFER_SM70)
// Same half2 words as Q6SimtDecodeAtom::decode_eight, built with
// the high fields and nibbles spread across byte lanes in parallel instead of
// eight dependent shift/AND extractions. Even fields f0,f2,f4,f6 sit at bits
// 0,4,8,12 of the XORed high word (odd fields two bits up); q6_spread_fields4
// deposits each field at bits 4-5 of its own byte, so pair p reads fields
// p and p+4 with one mask (plus one shift for pairs 2/3). The nibble words
// need no spread: masking already leaves n0,n2,n4,n6 (resp. n1,n3,n5,n7) one
// per byte.
// The scale multiply and the caller's FMA order are unchanged.
__device__ __forceinline__ std::uint32_t q6_spread_fields4(std::uint32_t x) {
    x = (x | (x << 8)) & 0x00330033u;
    x = (x | (x << 4)) & 0x03030303u;
    return x << 4;
}

__device__ __forceinline__ void q6_decode_eight_fast(std::uint32_t packed,
                                                      std::uint16_t high_bits, float scale,
                                                      float (&weights)[8]) {
    const std::uint32_t high = static_cast<std::uint32_t>(high_bits) ^ 0xaaaau;
    const std::uint32_t eh   = q6_spread_fields4(high & 0x3333u);
    const std::uint32_t oh   = q6_spread_fields4((high >> 2) & 0x3333u);
    const std::uint32_t ev   = packed & 0x0f0f0f0fu;
    const std::uint32_t ov   = (packed >> 4) & 0x0f0f0f0fu;
    const __half2 bias       = __half2half2(__ushort_as_half(0x6420)); // 1056.0
    std::uint32_t bits[4];
    bits[0] = (eh & 0x00300030u) | (ev & 0x000f000fu) | 0x64006400u;
    bits[1] = (oh & 0x00300030u) | (ov & 0x000f000fu) | 0x64006400u;
    bits[2] = ((eh >> 8) & 0x00300030u) | ((ev >> 8) & 0x000f000fu) | 0x64006400u;
    bits[3] = ((oh >> 8) & 0x00300030u) | ((ov >> 8) & 0x000f000fu) | 0x64006400u;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float2 values = __half22float2(__hsub2(half2_from_bits(bits[pair]), bias));
        weights[pair]       = values.x * scale;
        weights[pair + 4]   = values.y * scale;
    }
}

#endif

struct Q8Codec {
    static constexpr int kGroupK         = 32;
    // Was kD3SingleValuePerLane, which is no longer what the branch does -- it selects the Q8
    // shared plane in d3, and that plane now takes eight values per lane like everything else.
    static constexpr bool kD3Q8Plane     = true;
    static constexpr bool kD3PackedWord8 = false;
    // The shared expert takes the same eight-per-lane consume loop as the routed ones. It used to
    // take `load_pair`, and in d4 that is not merely slower in isolation -- d4 reduces nine warps
    // through one `__syncthreads()`, so warp 8 running a 4x narrower loop on half a warp
    // (`lane < kGroupK / 2` is 16 of 32 lanes at kGroupK=32) made it the straggler the other eight
    // waited for. See the d4 stall table in TODO section 2c.
    static constexpr bool kPackedWord8          = true;

    // Eight contiguous int8 codes and the group's single FP16 scale. The codes are plain and
    // contiguous (kCodeBytesPerGroup == kGroupK), so the eight bytes are one 64-bit load rather
    // than the four two-byte loads `load_pair` issued for the same span.
    __device__ static __forceinline__ void
    load_eight(const std::uint8_t* codes, const std::uint8_t* /*high*/, const std::uint8_t* scales,
               std::int64_t group_index, int lane_in_group, float (&weights)[8]) {
        const float scale = __half2float(
            __ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scales + group_index * 2)));
        const std::uint8_t* packed = codes +
                                     group_index * Q8RowSplitStorage::kCodeBytesPerGroup +
                                     static_cast<std::int64_t>(lane_in_group) * 8;
        // kCodeBytesPerGroup is 32 and lane_in_group * 8 is a multiple of 8, so this is 8-byte
        // aligned whenever the plane is, which the loader guarantees. One LDG.64 for eight codes.
        const uint2 raw = *reinterpret_cast<const uint2*>(packed);
        const std::uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
        for (int item = 0; item < 8; ++item) {
            const std::int8_t code =
                static_cast<std::int8_t>((words[item >> 2] >> ((item & 3) * 8)) & 0xFFu);
            weights[item] = static_cast<float>(code) * scale;
        }
    }
};

// ---- W4A8 DP4A helpers for the nine-warp decode kernels ----
// Activations quantize to int8 per 32-value slice (absmax/127, the q8_1 scheme
// stream_dp4a uses for dense linears); weight codes unpack to signed bytes so
// __dp4a (signed x signed) needs no bias correction. A lane's 8 values lie in
// one slice, so each integer partial sum flushes per weight group, scaled by
// slice_scale * group_scale, before the warp reduction.
constexpr int kDp4aSliceK = 32;

__device__ __forceinline__ std::uint32_t dp4a_pack4(int q0, int q1, int q2, int q3) {
    return __byte_perm(__byte_perm(q0, q1, 0x0040), __byte_perm(q2, q3, 0x0040), 0x5410);
}

__device__ __forceinline__ float dp4a_slice_absmax(float m) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    return m;
}

__device__ __forceinline__ uint2 dp4a_quant8(const float (&values)[8], float absmax) {
    const float inv = absmax > 0.0f ? 127.0f / absmax : 0.0f;
    int q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = min(127, max(-127, __float2int_rn(values[i] * inv)));
    }
    return {dp4a_pack4(q[0], q[1], q[2], q[3]), dp4a_pack4(q[4], q[5], q[6], q[7])};
}

// Q4 biased bytes b_i = n_i ^ 8 in [0,15] (q_i = b_i - 8), expanded with two
// byte_perm shuffles: lo holds even nibbles in each byte's low half, hi the odd
// ones. The dot over b needs the correction -8 * sum(qx over the lane's 8),
// supplied from the staging chunk sums.
__device__ __forceinline__ uint2 dp4a_q4_biased8(std::uint32_t packed) {
    const std::uint32_t w  = packed ^ 0x88888888u;
    const std::uint32_t lo = w & 0x0F0F0F0Fu;
    const std::uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    return {__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362)};
}

__device__ __forceinline__ uint2 dp4a_quant8_sum(const float (&values)[8], float absmax,
                                                 int& sum) {
    const float inv = absmax > 0.0f ? 127.0f / absmax : 0.0f;
    int q[8];
    sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = min(127, max(-127, __float2int_rn(values[i] * inv)));
        sum += q[i];
    }
    return {dp4a_pack4(q[0], q[1], q[2], q[3]), dp4a_pack4(q[4], q[5], q[6], q[7])};
}

// Store even and odd activations separately so the Q4 inner loop needs
// only masks and shifts to expand the biased nibbles. Each signed dot
// starts with -8 times the sum of the eight activation codes.
__device__ __forceinline__ void pack_input(const __nv_bfloat16* x, PackedInput* out) {
    const int tid    = threadIdx.x;
    const uint4 raw  = load_vec<uint4>(x + tid * 8);
    const float2 a   = bf16x2_bits_to_float2(raw.x);
    const float2 b   = bf16x2_bits_to_float2(raw.y);
    const float2 c   = bf16x2_bits_to_float2(raw.z);
    const float2 d   = bf16x2_bits_to_float2(raw.w);
    const float v[8] = {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
    m = dp4a_slice_absmax(m);
    int sum;
    const auto q = dp4a_quant8_sum(v, m, sum);
    out[tid] = {__byte_perm(q.x, q.y, 0x6420), __byte_perm(q.x, q.y, 0x7531),
                -8 * sum, m * (1.0f / 127.0f)};
}

// Q5 value code5 - 16 where code5 = nibble | (high_bit << 4); the high byte is
// XORed with 0xFF first, as in Q5SimtDecodeAtom. Offsets pair p and p + 4.
__device__ __forceinline__ uint2 dp4a_q5_signed8(std::uint32_t packed, std::uint8_t high_bits) {
    const std::uint32_t high = static_cast<std::uint32_t>(high_bits) ^ 0xFFu;
    int q[8];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int nx = static_cast<int>((packed >> (4 * pair)) & 0xFu);
        const int ny = static_cast<int>((packed >> (4 * pair + 16)) & 0xFu);
        q[pair]      = (nx | (static_cast<int>((high >> pair) & 1u) << 4)) - 16;
        q[pair + 4]  = (ny | (static_cast<int>((high >> (pair + 4)) & 1u) << 4)) - 16;
    }
    return {dp4a_pack4(q[0], q[1], q[2], q[3]), dp4a_pack4(q[4], q[5], q[6], q[7])};
}

// Q6 value code6 - 32 where code6 = nibble | (high2 << 4), high word XORed with
// 0xAAAA first, as in Q6SimtDecodeAtom. Offsets pair p and p + 4.
__device__ __forceinline__ uint2 dp4a_q6_signed8(std::uint32_t packed, std::uint16_t high_bits) {
    const std::uint32_t high = static_cast<std::uint32_t>(high_bits) ^ 0xAAAAu;
    int q[8];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int nx = static_cast<int>((packed >> (4 * pair)) & 0xFu);
        const int ny = static_cast<int>((packed >> (4 * pair + 16)) & 0xFu);
        q[pair]      = (nx | (static_cast<int>((high >> (2 * pair)) & 3u) << 4)) - 32;
        q[pair + 4]  = (ny | (static_cast<int>((high >> (2 * pair + 8)) & 3u) << 4)) - 32;
    }
    return {dp4a_pack4(q[0], q[1], q[2], q[3]), dp4a_pack4(q[4], q[5], q[6], q[7])};
}

__device__ __forceinline__ float dp4a_group_scale(const std::uint8_t* scales,
                                                  std::int64_t group_index) {
    return __half2float(
        __ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scales + group_index * 2)));
}

template <class Codec, int K>
__device__ __forceinline__ void dot_two_rows(const std::uint8_t* codes, const std::uint8_t* high,
                                             const std::uint8_t* scales, int row0, int row1,
                                             const __nv_bfloat16* x, int k_begin, int k_end,
                                             float& result0, float& result1) {
    constexpr int kGroups = K / Codec::kGroupK;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    float acc0            = 0.0f;
    float acc1            = 0.0f;
    const int first_group = k_begin / Codec::kGroupK;
    const int last_group  = k_end / Codec::kGroupK;
    if constexpr (Codec::kD3PackedWord8) {
        // Four adjacent Q4 groups form one 128-byte warp transaction. Each lane owns eight
        // consecutive K values, so one mantissa decode feeds eight FP32 FMAs instead of issuing
        // four scalar code-pair/decode iterations.
        const int lane_group    = lane >> 3;
        const int lane_in_group = lane & 7;
        for (int group_base = first_group; group_base < last_group; group_base += 4) {
            const int group           = group_base + lane_group;
            const std::int64_t index0 = static_cast<std::int64_t>(row0) * kGroups + group;
            const std::int64_t index1 = static_cast<std::int64_t>(row1) * kGroups + group;
            const std::uint32_t packed0 =
                *reinterpret_cast<const std::uint32_t*>(codes + index0 * 32 + lane_in_group * 4);
            const std::uint32_t packed1 =
                *reinterpret_cast<const std::uint32_t*>(codes + index1 * 32 + lane_in_group * 4);
            const auto scale0 = *reinterpret_cast<const std::uint16_t*>(scales + index0 * 2);
            const auto scale1 = *reinterpret_cast<const std::uint16_t*>(scales + index1 * 2);
            float weights0[8];
            float weights1[8];
            Q4SimtDecodeAtom::decode_eight(packed0, scale0, weights0);
            Q4SimtDecodeAtom::decode_eight(packed1, scale1, weights1);
            const uint4 input     = load_vec<uint4>(x + group * Codec::kGroupK + lane_in_group * 8);
            const float2 x0       = bf16x2_bits_to_float2(input.x);
            const float2 x1       = bf16x2_bits_to_float2(input.y);
            const float2 x2       = bf16x2_bits_to_float2(input.z);
            const float2 x3       = bf16x2_bits_to_float2(input.w);
            const float values[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                acc0 = fmaf(weights0[item], values[item], acc0);
                acc1 = fmaf(weights1[item], values[item], acc1);
            }
        }
    } else if constexpr (Codec::kD3Q8Plane) {
        // The shared expert's Q8 plane, on the same eight-per-lane ownership as the Q4 branch
        // above. It used to take one value per lane per group: identical arithmetic in 8x the
        // loop trips, each carrying its own dependent load. d3's dominant stall is exactly that
        // latency (long_scoreboard 7.54 of a ~9.3 budget), and eight values per lane is the same
        // fix that was worth +3.90% on the 27B's q5 GEMV.
        constexpr int kLanesPerGroup = Codec::kGroupK / 8;
        constexpr int kGroupsPerIter = 32 / kLanesPerGroup;
        static_assert(kGroups % kGroupsPerIter == 0, "the consume loop must not leave a tail");
        const int lane_group    = lane / kLanesPerGroup;
        const int lane_in_group = lane % kLanesPerGroup;
        for (int group_base = first_group; group_base < last_group;
             group_base += kGroupsPerIter) {
            const int group           = group_base + lane_group;
            const std::int64_t index0 = static_cast<std::int64_t>(row0) * kGroups + group;
            const std::int64_t index1 = static_cast<std::int64_t>(row1) * kGroups + group;
            float weights0[8];
            float weights1[8];
            Codec::load_eight(codes, nullptr, scales, index0, lane_in_group, weights0);
            Codec::load_eight(codes, nullptr, scales, index1, lane_in_group, weights1);
            const uint4 input     = load_vec<uint4>(x + group * Codec::kGroupK + lane_in_group * 8);
            const float2 x0       = bf16x2_bits_to_float2(input.x);
            const float2 x1       = bf16x2_bits_to_float2(input.y);
            const float2 x2       = bf16x2_bits_to_float2(input.z);
            const float2 x3       = bf16x2_bits_to_float2(input.w);
            const float values[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                acc0 = fmaf(weights0[item], values[item], acc0);
                acc1 = fmaf(weights1[item], values[item], acc1);
            }
        }
    } else if (lane < Codec::kGroupK / 2) {
        for (int group = first_group; group < last_group; ++group) {
            float w00, w01, w10, w11;
            Codec::load_pair(codes, high, scales, static_cast<std::int64_t>(row0) * kGroups + group,
                             lane, w00, w01);
            Codec::load_pair(codes, high, scales, static_cast<std::int64_t>(row1) * kGroups + group,
                             lane, w10, w11);
            const int k     = group * Codec::kGroupK + lane * 2;
            const float2 xv = __bfloat1622float2(load_vec<__nv_bfloat162>(x + k));
            acc0            = fmaf(w00, xv.x, acc0);
            acc0            = fmaf(w01, xv.y, acc0);
            acc1            = fmaf(w10, xv.x, acc1);
            acc1            = fmaf(w11, xv.y, acc1);
        }
    }
    result0 = warp_reduce_sum(acc0);
    result1 = warp_reduce_sum(acc1);
}

// DP4A form of dot_two_rows over the int8-staged activation (see the helpers
// above). Same lane ownership as the float branches: Q4Codec packs a 64-group
// per lane-8 (4 groups per pass), Q8Codec a 32-group (8 groups per pass).
template <class Codec, int K>
__device__ __forceinline__ void dot_two_rows_dp4a(const std::uint8_t* codes,
                                                  const std::uint8_t* scales, int row0, int row1,
                                                  const std::uint8_t* __restrict__ xq,
                                                  const float* __restrict__ xscale,
                                                  const std::int16_t* __restrict__ xqsum,
                                                  float& result0, float& result1) {
    constexpr int kGroups = K / Codec::kGroupK;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    float acc0            = 0.0f;
    float acc1            = 0.0f;
    if constexpr (Codec::kGroupK == 64) {
        const int lane_group    = lane >> 3;
        const int lane_in_group = lane & 7;
        for (int group_base = 0; group_base < kGroups; group_base += 4) {
            const int group  = group_base + lane_group;
            const auto gi0   = static_cast<std::int64_t>(row0) * kGroups + group;
            const auto gi1   = static_cast<std::int64_t>(row1) * kGroups + group;
            const std::uint32_t packed0 =
                *reinterpret_cast<const std::uint32_t*>(codes + gi0 * 32 + lane_in_group * 4);
            const std::uint32_t packed1 =
                *reinterpret_cast<const std::uint32_t*>(codes + gi1 * 32 + lane_in_group * 4);
            const uint2 qw0 = dp4a_q4_biased8(packed0);
            const uint2 qw1 = dp4a_q4_biased8(packed1);
            const uint2 xw =
                *reinterpret_cast<const uint2*>(xq + group * 64 + lane_in_group * 8);
            const float xs = xscale[group * 2 + (lane_in_group >> 2)];
            const float corr =
                8.0f * static_cast<float>(xqsum[group * 8 + lane_in_group]);
            std::int32_t a0 = __dp4a(static_cast<int>(xw.x), static_cast<int>(qw0.x), 0);
            a0              = __dp4a(static_cast<int>(xw.y), static_cast<int>(qw0.y), a0);
            std::int32_t a1 = __dp4a(static_cast<int>(xw.x), static_cast<int>(qw1.x), 0);
            a1              = __dp4a(static_cast<int>(xw.y), static_cast<int>(qw1.y), a1);
            acc0 += (static_cast<float>(a0) - corr) * xs * dp4a_group_scale(scales, gi0);
            acc1 += (static_cast<float>(a1) - corr) * xs * dp4a_group_scale(scales, gi1);
        }
    } else {
        static_assert(Codec::kGroupK == 32, "dot_two_rows_dp4a: Q8Codec group expected");
        const int lane_group    = lane / 4;
        const int lane_in_group = lane & 3;
        for (int group_base = 0; group_base < kGroups; group_base += 8) {
            const int group = group_base + lane_group;
            const auto gi0  = static_cast<std::int64_t>(row0) * kGroups + group;
            const auto gi1  = static_cast<std::int64_t>(row1) * kGroups + group;
            const uint2 qw0 =
                *reinterpret_cast<const uint2*>(codes + gi0 * 32 + lane_in_group * 8);
            const uint2 qw1 =
                *reinterpret_cast<const uint2*>(codes + gi1 * 32 + lane_in_group * 8);
            const uint2 xw =
                *reinterpret_cast<const uint2*>(xq + group * 32 + lane_in_group * 8);
            const float xs = xscale[group];
            std::int32_t a0 = __dp4a(static_cast<int>(xw.x), static_cast<int>(qw0.x), 0);
            a0              = __dp4a(static_cast<int>(xw.y), static_cast<int>(qw0.y), a0);
            std::int32_t a1 = __dp4a(static_cast<int>(xw.x), static_cast<int>(qw1.x), 0);
            a1              = __dp4a(static_cast<int>(xw.y), static_cast<int>(qw1.y), a1);
            acc0 += static_cast<float>(a0) * xs * dp4a_group_scale(scales, gi0);
            acc1 += static_cast<float>(a1) * xs * dp4a_group_scale(scales, gi1);
        }
    }
    result0 = warp_reduce_sum(acc0);
    result1 = warp_reduce_sum(acc1);
}

#if defined(NINFER_SM70)
// One warp computes a gate/up pair. Keep the shared expert in the same
// launch to avoid a short, underfilled tail kernel.
template <bool Routed, int Rows, bool Interleave>
__device__ __forceinline__ void packed_gate_up(const PackedInput* __restrict__ x, const int* ids,
                                               const std::uint8_t* codes,
                                               const std::uint8_t* scales, float* act) {
    const int lane       = threadIdx.x & 31;
    const int j          = (Interleave ? blockIdx.z : blockIdx.x) * Rows + threadIdx.x / 32;
    const int path       = Interleave ? blockIdx.x : blockIdx.y;
    const int row        = Routed ? ids[path] * 1024 + j : j;
    constexpr int groups = Routed ? 32 : 64;
    float gate = 0, up = 0;
#    pragma unroll
    for (int i = lane; i < 256; i += 32) {
        const auto q = x[i];
        const int g  = row * groups + i / (Routed ? 8 : 4);
        const int u  = g + kIntermediate * groups;
        int ga, ua;
        if constexpr (Routed) {
            const auto* w    = reinterpret_cast<const unsigned*>(codes) + row * 256 + i;
            const unsigned a = w[0] ^ 0x88888888u;
            const unsigned b = w[kIntermediate * 256] ^ 0x88888888u;
            ga               = __dp4a(int(q.even), int(a & 0x0f0f0f0f), q.correction);
            ga               = __dp4a(int(q.odd), int((a >> 4) & 0x0f0f0f0f), ga);
            ua               = __dp4a(int(q.even), int(b & 0x0f0f0f0f), q.correction);
            ua               = __dp4a(int(q.odd), int((b >> 4) & 0x0f0f0f0f), ua);
        } else {
            const auto* w = reinterpret_cast<const uint2*>(codes) + row * 256 + i;
            const auto a = w[0], b = w[kIntermediate * 256];
            const int lo = __byte_perm(q.even, q.odd, 0x5140);
            const int hi = __byte_perm(q.even, q.odd, 0x7362);
            ga           = __dp4a(hi, int(a.y), __dp4a(lo, int(a.x), 0));
            ua           = __dp4a(hi, int(b.y), __dp4a(lo, int(b.x), 0));
        }
        gate += float(ga) * q.scale * dp4a_group_scale(scales, g);
        up += float(ua) * q.scale * dp4a_group_scale(scales, u);
    }
    gate = warp_reduce_sum(gate);
    up   = warp_reduce_sum(up);
    if (lane == 0) act[path * kIntermediate + j] = silu(gate) * up;
}

template <int Rows, bool Interleave>
__global__ void sparse_moe_d3_packed_kernel(const PackedInput* x, const int* ids,
                                            const std::uint8_t* codes, const std::uint8_t* scales,
                                            const std::uint8_t* shared_codes,
                                            const std::uint8_t* shared_scales, float* act) {
    // Visit the same row stripe across all draft tokens while overlapping
    // experts still have their codes and scales resident in L2.
    const int token = Interleave ? blockIdx.y : blockIdx.z;
    x += token * (kHidden / 8);
    ids += token * 16;
    act += token * 17 * kIntermediate;
    if ((Interleave ? blockIdx.x : blockIdx.y) == 16) {
        packed_gate_up<false, Rows, Interleave>(x, ids, shared_codes, shared_scales, act);
    } else {
        packed_gate_up<true, Rows, Interleave>(x, ids, codes, scales, act);
    }
}

#endif

// Nine warps: 0..7 take one routed expert each through RoutedCodec, warp 8 takes the shared expert
// through Q8Codec -- TopK + 1, so eight warps would have nowhere to put the shared path.
//
// The block cannot retire until all nine warps finish, and the shared Q8 path is heavier than a
// routed Q4 one, so eight completed routed warps hold warp slots while warp 8 drains. ncu sees that
// as no warp eligible to issue on 43-48% of cycles, and sparse_moe_d3_path_tiled_kernel below
// exists to spread the same nine paths over three-warp blocks for exactly this reason.
//
// SPLITTING THE BLOCK WAS TRIED AT ONE TOKEN AND IT IS WORSE. Measured 2026-09-09, 35B / int8 /
// decode, clocks locked at 1,500 MHz, ncu kernel replay, medians of 3 launches. The path-tiled
// kernel at tokens == 1 writes an identical activation layout, so this was a pure geometry A/B:
//
//                            nine_warp (512x1, 288 thr)   paths3 (512x3, 96 thr)
//   duration                          29.63 us                  30.75 us
//   block limit registers / warps        5 / 5                    16 / 16
//   theoretical warps per SM                45                        48
//   theoretical occupancy                93.75%                      100%
//   ACHIEVED occupancy                   67.65%                    52.60%
//   no eligible warp                      43.2%                     53.4%
//
// So the split delivers the higher *theoretical* occupancy it was designed for and a materially
// lower *achieved* one, and the scheduler stall it was meant to remove gets worse. The cause is the
// wave tail: three-warp blocks need 1,536 blocks against a 16-per-SM capacity of 1,312, so two
// waves at 58.5% efficiency, against 512 blocks over 410 slots at 62.4%. Removing a serialisation
// inside the block does not pay for spreading a kernel that is only ~1.17 machine-fulls of work
// over more waves. Do not retry this without first making the kernel bigger than the machine.
//
// One measurement note worth keeping: d4 was captured alongside as an unchanged control and moved
// 6.1% between the two arms (DRAM 46.9% -> 52.4%), which is larger than the d3 effect. A downstream
// kernel in the same fused pipeline is NOT a clean control -- d3's different access pattern leaves
// different L2 state behind for d4. The occupancy counters above are what carry this result.

// EIGHT WARPS WAS ALSO TRIED, IN THE OPPOSITE DIRECTION, AND IT WINS THE KERNEL AND LOSES THE
// MODEL. Measured 2026-09-13. The split above failed by making *more, smaller* blocks and paying a
// worse wave tail, so this went the other way: fold the shared expert's K range across the eight
// routed warps (kHidden/8 = 256 each, one trip of the widened Q8 loop) and reduce it once, so the
// block is 8 warps instead of 9. That is a strictly better launch on every counter --
//
//                          nine_warp          eight_warp
//   warps per SM             45 of 48          48 of 48
//   blocks per SM                   5                 6   (410 -> 492 slots)
//   waves per SM                 1.25              1.04
//   ACHIEVED occupancy         77.13%            87.08%
//   eligible warps               1.58              1.85
//   duration                  23.87 us          21.82 us   (-8.6%)
//
// -- and it is worth **nothing** end to end: -0.03% at C1 (paired median of 6, 3/6 positive) and
// +0.11% with MTP3 (4/6), both crossing zero. Under ncu replay the four MoE kernels total 57.05 ->
// 54.97 us, so the kernel time is genuinely there; it just does not convert. These kernels run in
// a PDL pipeline and overlap, so d3 finishing 0.8 us earlier does not let d4 start 0.8 us earlier.
//
// The lesson is the sharper version of the one above: **a faster kernel in isolation is not a
// faster model, and ncu replay cannot tell you which you have.** Only the end-to-end paired A/B
// can. Reverted -- it also reordered the shared expert's FP32 accumulation, which is a real
// numerical change to carry for zero gain. The occupancy lever on d3 is now spent: it works
// exactly as designed and the design does not matter.
//
// What was left on this Op was not d3 but `sparse_moe_d2_warp_kernel`, on <<<1, 32>>> with d3 unable
// to start until it has the ids. This comment used to call it "a parallel-selection problem, not a
// memory one". Half right: not memory, but not parallelism either. It was branch resolution on a
// single warp -- the merge's bitonic restores and the comparator were branches -- and making them
// selects took d2 from 11.04 to 5.73 us for +2.39% end to end, with no extra warps. See the d2
// entry in TODO and `sparse_moe_merge_ranked_runs` in sparse_moe_route.cuh.
template <class RoutedCodec, int TopK, bool Dp4a, int RowsPerBlock, bool Interleave = false>
__global__ void sparse_moe_d3_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales, const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales, float* __restrict__ act) {
    const int tid  = static_cast<int>(threadIdx.x);
    static_assert(!Dp4a || RowsPerBlock == 1);
    // On narrow Volta verification grids, visit all (token, path) pairs for
    // four rows before moving on. Repeated expert rows can then hit in L2.
    static_assert(!Interleave || RowsPerBlock > 1);
    const int token = Interleave ? blockIdx.x / (TopK + 1) : blockIdx.z;
    if constexpr (RowsPerBlock > 1) {
        x += token * kHidden;
        ids += token * TopK;
        act += token * (TopK + 1) * kIntermediate;
    }
    // Volta maps consecutive rows of one expert to adjacent warps. The
    // original layout maps each warp to one path of the same output row.
    const int path = Interleave ? static_cast<int>(blockIdx.x % (TopK + 1))
                                : (RowsPerBlock == 1 ? tid >> 5 : static_cast<int>(blockIdx.y));
    const int lane = tid & 31;
    if (tid == 0) { pdl::trigger_dependents(); }
    const int j = static_cast<int>(Interleave ? blockIdx.y : blockIdx.x) * RowsPerBlock +
                  (RowsPerBlock == 1 ? 0 : tid >> 5);
    float gate  = 0.0f;
    float up    = 0.0f;
    if constexpr (Dp4a) {
        __shared__ __align__(16) std::uint8_t xq[kHidden];
        __shared__ float xscale[kHidden / kDp4aSliceK];
        __shared__ std::int16_t xqsum[kHidden / 8];
        if (tid < 256) {
            const uint4 raw = load_vec<uint4>(x + tid * 8);
            const float2 v0 = bf16x2_bits_to_float2(raw.x);
            const float2 v1 = bf16x2_bits_to_float2(raw.y);
            const float2 v2 = bf16x2_bits_to_float2(raw.z);
            const float2 v3 = bf16x2_bits_to_float2(raw.w);
            const float values[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
            float m               = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { m = fmaxf(m, fabsf(values[i])); }
            m = dp4a_slice_absmax(m);
            if ((tid & 3) == 0) { xscale[tid >> 2] = m * (1.0f / 127.0f); }
            int chunk_sum = 0;
            *reinterpret_cast<uint2*>(xq + tid * 8) = dp4a_quant8_sum(values, m, chunk_sum);
            xqsum[tid] = static_cast<std::int16_t>(chunk_sum);
        }
        __syncthreads();
        if (path < TopK) {
            pdl::wait_for_dependencies();
            const int expert   = ids[path];
            const int row_base = expert * 1024;
            dot_two_rows_dp4a<RoutedCodec, kHidden>(routed_codes, routed_scales, row_base + j,
                                                    row_base + kIntermediate + j, xq, xscale,
                                                    xqsum, gate, up);
        } else {
            dot_two_rows_dp4a<Q8Codec, kHidden>(shared_codes, shared_scales, j,
                                                kIntermediate + j, xq, xscale, xqsum, gate, up);
        }
    } else {
        const __nv_bfloat16* input = x;
        if constexpr (RowsPerBlock == 1) {
            __shared__ __align__(16) __nv_bfloat16 x_shared[kHidden];
            if (tid < 256) { store_vec(x_shared + tid * 8, load_vec<uint4>(x + tid * 8)); }
            __syncthreads();
            input = x_shared;
        }
        if (path < TopK) {
            pdl::wait_for_dependencies();
            const int expert   = ids[path];
            const int row_base = expert * 1024;
            dot_two_rows<RoutedCodec, kHidden>(routed_codes, routed_high, routed_scales,
                                               row_base + j, row_base + kIntermediate + j,
                                               input, 0, kHidden, gate, up);
        } else {
            dot_two_rows<Q8Codec, kHidden>(shared_codes, nullptr, shared_scales, j,
                                           kIntermediate + j, input, 0, kHidden, gate, up);
        }
    }
    if (lane == 0) { act[static_cast<std::int64_t>(path) * kIntermediate + j] = silu(gate) * up; }
}

template <class RoutedCodec, int TopK, int PathsPerBlock, bool Adaptive>
__global__ void sparse_moe_d3_path_tiled_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ token_ids,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales, const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales, float* __restrict__ token_activations,
    int tokens, int router_rows_in, const int* __restrict__ adaptive_route_jobs) {
    // Three path CTAs per token/output row expose enough blocks for the 170-SM target and keep the
    // heavier shared Q8 path from holding eight completed routed warps resident.
    static_assert(PathsPerBlock > 0 && (TopK + 1) % PathsPerBlock == 0);
    constexpr int kPathBlocks = (TopK + 1) / PathsPerBlock;
    __shared__ __align__(16) __nv_bfloat16 x_shared[kHidden];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Adaptive) {
        if (*adaptive_route_jobs >= 0) { return; }
    }
    const int total_work = tokens * kPathBlocks * kIntermediate;
    const int first_work =
        Adaptive ? static_cast<int>(blockIdx.x)
                 : static_cast<int>(blockIdx.y) * kIntermediate + static_cast<int>(blockIdx.x);
    const int work_stride = Adaptive ? static_cast<int>(gridDim.x) : total_work;
    for (int work = first_work; work < total_work; work += work_stride) {
        const int token_path = work / kIntermediate;
        const int j          = work - token_path * kIntermediate;
        const int token      = token_path / kPathBlocks;
        const int path_block = token_path - token * kPathBlocks;
        const int path       = path_block * PathsPerBlock + warp;
        const auto* input    = x + static_cast<std::int64_t>(token) * kHidden;
        for (int vector = tid; vector < kHidden / 8; vector += static_cast<int>(blockDim.x)) {
            store_vec(x_shared + vector * 8, load_vec<uint4>(input + vector * 8));
        }
        __syncthreads();

        constexpr int kRouterPartitions = 4;
        const int activation_begin      = (token * (TopK + 1) + path) * kIntermediate;
        // Routed paths need S2's ids. A shared path is independent only when its output lies
        // beyond the partial-score prefix that S2 may still read from the lifetime-unioned scratch.
        const bool must_wait_for_s2 =
            path < TopK || activation_begin < tokens * router_rows_in * kRouterPartitions;
        if constexpr (!Adaptive) {
            if (must_wait_for_s2) { pdl::wait_for_dependencies(); }
        }
        float gate = 0.0f;
        float up   = 0.0f;
        if (path < TopK) {
            const int expert   = token_ids[token * TopK + path];
            const int row_base = expert * (2 * kIntermediate);
            dot_two_rows<RoutedCodec, kHidden>(routed_codes, routed_high, routed_scales,
                                               row_base + j, row_base + kIntermediate + j, x_shared,
                                               0, kHidden, gate, up);
        } else {
            dot_two_rows<Q8Codec, kHidden>(shared_codes, nullptr, shared_scales, j,
                                           kIntermediate + j, x_shared, 0, kHidden, gate, up);
        }
        if (lane == 0) {
            token_activations[(static_cast<std::int64_t>(token) * (TopK + 1) + path) *
                                  kIntermediate +
                              j] = silu(gate) * up;
        }
        if constexpr (Adaptive) { __syncthreads(); }
    }
}

template <class Codec, int Rows, bool StageQ6 = false>
__device__ __forceinline__ void dot_fp32_rows(const std::uint8_t* codes, const std::uint8_t* high,
                                              const std::uint8_t* scales, int row_base,
                                              const float* x, int first_group, int last_group,
                                              float (&result)[Rows]) {
    constexpr int kGroups = kIntermediate / Codec::kGroupK;
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    float acc[Rows];
#pragma unroll
    for (int row = 0; row < Rows; ++row) { acc[row] = 0.0f; }
#if defined(NINFER_SM70)
    if constexpr (StageQ6 && std::is_same_v<Codec, Q6Codec>) {
        // Issue all four rows' loads before unpacking to overlap memory latency
        // with the first row's FMAs. Preserve per-row accumulation order.
        constexpr int kLanesPerGroup = Codec::kGroupK / 8;
        constexpr int kGroupsPerIter = 32 / kLanesPerGroup;
        static_assert(Codec::kGroupK % 8 == 0, "eight values per lane needs kGroupK % 8 == 0");
        static_assert(kGroups % kGroupsPerIter == 0, "the consume loop must not leave a tail");
        const int lane_group    = lane / kLanesPerGroup;
        const int lane_in_group = lane % kLanesPerGroup;
        for (int group_base = first_group; group_base < last_group;
             group_base += kGroupsPerIter) {
            const int group = group_base + lane_group;
            const float4 x0 = load_vec<float4>(x + group * Codec::kGroupK + lane_in_group * 8);
            const float4 x1 = load_vec<float4>(x + group * Codec::kGroupK + lane_in_group * 8 + 4);
            const float values[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            std::uint32_t packed[Rows];
            std::uint16_t high_bits[Rows];
            std::uint16_t scale_bits[Rows];
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(row_base + row) * kGroups + group;
                packed[row]    = *reinterpret_cast<const std::uint32_t*>(
                    codes + group_index * Q6RowSplitStorage::kCodeBytesPerGroup +
                    lane_in_group * 4);
                high_bits[row] = *reinterpret_cast<const std::uint16_t*>(
                    high + group_index * Q6RowSplitStorage::kHighBytesPerGroup +
                    lane_in_group * 2);
                scale_bits[row] = *reinterpret_cast<const std::uint16_t*>(
                    scales + group_index * Q6RowSplitStorage::kScaleBytesPerGroup);
            }
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                float weights[8];
                const float scale = __half2float(__ushort_as_half(scale_bits[row]));
                q6_decode_eight_fast(packed[row], high_bits[row], scale, weights);
#pragma unroll
                for (int item = 0; item < 8; ++item) {
                    acc[row] = fmaf(weights[item], values[item], acc[row]);
                }
            }
        }
    } else
#endif
    if constexpr (Codec::kPackedWord8) {
        // Q5/Q6 use the same eight-value lane ownership as D3. The high plane and FP16 scale are
        // decoded exactly from their registered row-split codec before FP32 accumulation.
        //
        // Eight values per lane fixes the lane-to-group mapping: a group of kGroupK values needs
        // kGroupK/8 lanes, so a 32-lane warp covers 32/(kGroupK/8) groups per iteration. Q5/Q6 at
        // kGroupK=64 give 8 lanes per group and 4 groups per pass, which is what this loop was
        // written as literally; Q8 at kGroupK=32 gives 4 and 8. Both divide kGroups exactly at
        // kIntermediate 512, and the static_assert says so rather than leaving a silent tail.
        constexpr int kLanesPerGroup = Codec::kGroupK / 8;
        constexpr int kGroupsPerIter = 32 / kLanesPerGroup;
        static_assert(Codec::kGroupK % 8 == 0, "eight values per lane needs kGroupK % 8 == 0");
        static_assert(kGroups % kGroupsPerIter == 0, "the consume loop must not leave a tail");
        const int lane_group    = lane / kLanesPerGroup;
        const int lane_in_group = lane % kLanesPerGroup;
        for (int group_base = first_group; group_base < last_group;
             group_base += kGroupsPerIter) {
            const int group = group_base + lane_group;
            const float4 x0 = load_vec<float4>(x + group * Codec::kGroupK + lane_in_group * 8);
            const float4 x1 = load_vec<float4>(x + group * Codec::kGroupK + lane_in_group * 8 + 4);
            const float values[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(row_base + row) * kGroups + group;
                float weights[8];
                Codec::load_eight(codes, high, scales, group_index, lane_in_group, weights);
#pragma unroll
                for (int item = 0; item < 8; ++item) {
                    acc[row] = fmaf(weights[item], values[item], acc[row]);
                }
            }
        }
    } else if (lane < Codec::kGroupK / 2) {
        for (int group = first_group; group < last_group; ++group) {
            const int k     = group * Codec::kGroupK + lane * 2;
            const float2 xv = load_vec<float2>(x + k);
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                float w0, w1;
                Codec::load_pair(codes, high, scales,
                                 static_cast<std::int64_t>(row_base + row) * kGroups + group, lane,
                                 w0, w1);
                acc[row] = fmaf(w0, xv.x, acc[row]);
                acc[row] = fmaf(w1, xv.y, acc[row]);
            }
        }
    }
#pragma unroll
    for (int row = 0; row < Rows; ++row) { result[row] = warp_reduce_sum(acc[row]); }
}

// DP4A form of dot_fp32_rows for Rows == 1: the warp stages its own 16
// activation values (2 passes x 8) as int8 words, then streams one row's
// codes through __dp4a, flushing per group with slice_scale * group_scale.
template <class Codec>
__device__ __forceinline__ void dot_row_dp4a(const std::uint8_t* codes,
                                             const std::uint8_t* high,
                                             const std::uint8_t* scales, int row_base,
                                             const float* __restrict__ act, float& result) {
    constexpr int kGroups         = kIntermediate / Codec::kGroupK;
    constexpr int kLanesPerGroup  = Codec::kGroupK / 8;
    constexpr int kGroupsPerIter  = 32 / kLanesPerGroup;
    constexpr int kPasses         = kGroups / kGroupsPerIter;
    static_assert(kGroups % kGroupsPerIter == 0 && kPasses == 2,
                  "dot_row_dp4a staging assumes 2 passes at kIntermediate 512");
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int lane_group        = lane / kLanesPerGroup;
    const int lane_in_group     = lane % kLanesPerGroup;
    uint2 qwords[kPasses];
    float slice_scale[kPasses];
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int group = pass * kGroupsPerIter + lane_group;
        const float4 v0 = load_vec<float4>(act + group * Codec::kGroupK + lane_in_group * 8);
        const float4 v1 = load_vec<float4>(act + group * Codec::kGroupK + lane_in_group * 8 + 4);
        const float values[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float m               = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { m = fmaxf(m, fabsf(values[i])); }
        m                    = dp4a_slice_absmax(m);
        slice_scale[pass]    = m * (1.0f / 127.0f);
        qwords[pass]         = dp4a_quant8(values, m);
    }
    float acc = 0.0f;
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int group         = pass * kGroupsPerIter + lane_group;
        const auto group_index  = static_cast<std::int64_t>(row_base) * kGroups + group;
        uint2 qw;
        if constexpr (Codec::kGroupK == 32) {
            qw = *reinterpret_cast<const uint2*>(codes + group_index * 32 + lane_in_group * 8);
        } else if constexpr (std::is_same_v<Codec, Q5Codec>) {
            const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
                codes + group_index * Q5RowSplitStorage::kCodeBytesPerGroup + lane_in_group * 4);
            const std::uint8_t high_bits =
                high[group_index * Q5RowSplitStorage::kHighBytesPerGroup + lane_in_group];
            qw = dp4a_q5_signed8(packed, high_bits);
        } else {
            static_assert(std::is_same_v<Codec, Q6Codec>, "dot_row_dp4a: Q6Codec expected");
            const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
                codes + group_index * Q6RowSplitStorage::kCodeBytesPerGroup + lane_in_group * 4);
            const std::uint16_t high_bits = *reinterpret_cast<const std::uint16_t*>(
                high + group_index * Q6RowSplitStorage::kHighBytesPerGroup + lane_in_group * 2);
            qw = dp4a_q6_signed8(packed, high_bits);
        }
        std::int32_t a = __dp4a(static_cast<int>(qwords[pass].x), static_cast<int>(qw.x), 0);
        a              = __dp4a(static_cast<int>(qwords[pass].y), static_cast<int>(qw.y), a);
        acc += static_cast<float>(a) * slice_scale[pass] * dp4a_group_scale(scales, group_index);
    }
    result = warp_reduce_sum(acc);
}

template <class RoutedCodec, int TopK, int Rows, bool Dp4a, bool Interleave>
__global__ void sparse_moe_d4_nine_warp_kernel(
    const int* __restrict__ ids, const float* __restrict__ alpha,
    const float* __restrict__ shared_scale, const float* __restrict__ act,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales, const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales, __nv_bfloat16* __restrict__ destination,
    const char* __restrict__ prefetch_data, unsigned long long prefetch_bytes) {
    if constexpr (TopK == 16 && Rows == 4) {
        // Adjacent CTAs read the same output rows across draft tokens.
        const int token = Interleave ? blockIdx.x : blockIdx.y;
        ids += token * TopK;
        alpha += token * TopK;
        shared_scale += token;
        act += token * (TopK + 1) * kIntermediate;
        destination += token * kHidden;
    }
    __shared__ float paths[TopK + 1][Rows];
    pdl::wait_for_dependencies();
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int row_base = static_cast<int>(Interleave ? blockIdx.y : blockIdx.x) * Rows;
    if (warp < TopK) {
        const int expert = ids[warp];
        float dot[Rows];
        if constexpr (Dp4a && Rows == 1) {
            dot_row_dp4a<RoutedCodec>(routed_codes, routed_high, routed_scales,
                                      expert * kHidden + row_base,
                                      act + static_cast<std::int64_t>(warp) * kIntermediate,
                                      dot[0]);
        } else {
            dot_fp32_rows<RoutedCodec, Rows, TopK == 16 && Rows == 4 && !Interleave>(
                routed_codes, routed_high, routed_scales, expert * kHidden + row_base,
                act + static_cast<std::int64_t>(warp) * kIntermediate, 0,
                kIntermediate / RoutedCodec::kGroupK, dot);
        }
        if (lane == 0) {
#pragma unroll
            for (int row = 0; row < Rows; ++row) { paths[warp][row] = alpha[warp] * dot[row]; }
        }
    } else {
        float dot[Rows];
        if constexpr (Dp4a && Rows == 1) {
            dot_row_dp4a<Q8Codec>(shared_codes, nullptr, shared_scales, row_base,
                                  act + static_cast<std::int64_t>(TopK) * kIntermediate, dot[0]);
        } else {
            dot_fp32_rows<Q8Codec, Rows>(shared_codes, nullptr, shared_scales, row_base,
                                         act + static_cast<std::int64_t>(TopK) * kIntermediate, 0,
                                         kIntermediate / Q8Codec::kGroupK, dot);
        }
        if (lane == 0) {
#pragma unroll
            for (int row = 0; row < Rows; ++row) { paths[TopK][row] = *shared_scale * dot[row]; }
        }
    }
    if (prefetch_data != nullptr) {
        // Fire-and-forget L2 warmup of the next consumer's weight codes,
        // issued BEFORE the block barrier so it hides behind the slowest warp instead
        // of extending the grid tail. Pure cache hint; no values, no addition order.
        const auto block = static_cast<unsigned long long>(blockIdx.x) +
                           (Interleave ? blockIdx.y * gridDim.x : 0U);
        const unsigned long long offset = (block * blockDim.x + threadIdx.x) * 128ull;
        if (offset < prefetch_bytes) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(prefetch_data + offset));
        }
    }
    __syncthreads();
    if (warp == 0 && lane < Rows) {
        float value = __bfloat162float(destination[row_base + lane]);
#pragma unroll
        for (int path = 0; path < TopK + 1; ++path) { value += paths[path][lane]; }
        destination[row_base + lane] = __float2bfloat16_rn(value);
    }
}

template <class RoutedCodec, int TopK, int Rows, bool Adaptive, bool Interleave = false>
__global__ void sparse_moe_d4_token_kernel(
    const int* __restrict__ token_ids, const float* __restrict__ token_alpha,
    const float* __restrict__ shared_scale, const float* __restrict__ token_activations,
    const std::uint8_t* __restrict__ routed_codes, const std::uint8_t* __restrict__ routed_high,
    const std::uint8_t* __restrict__ routed_scales, const std::uint8_t* __restrict__ shared_codes,
    const std::uint8_t* __restrict__ shared_scales, __nv_bfloat16* __restrict__ destination,
    int tokens, const int* __restrict__ adaptive_route_jobs) {
    // Token is a grid dimension rather than an in-CTA serial loop. Rows lets one routed-weight
    // stream serve adjacent outputs while retaining the deterministic rank-order FP32 epilogue.
    __shared__ float paths[TopK + 1][Rows];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if constexpr (Adaptive) {
        if (*adaptive_route_jobs >= 0) { return; }
    }
    constexpr int kRowBlocks = kHidden / Rows;
    const int total_work     = tokens * kRowBlocks;
    // Keep the token dimension contiguous on the matching Volta down projection.
    const int first_work = Adaptive ? static_cast<int>(blockIdx.x)
                                    : static_cast<int>(Interleave ? blockIdx.x : blockIdx.y) * kRowBlocks +
                                          static_cast<int>(Interleave ? blockIdx.y : blockIdx.x);
    const int work_stride = Adaptive ? static_cast<int>(gridDim.x) : total_work;
    for (int work = first_work; work < total_work; work += work_stride) {
        const int token     = work / kRowBlocks;
        const int row_block = work - token * kRowBlocks;
        const int row_base  = row_block * Rows;
        const float* act =
            token_activations + static_cast<std::int64_t>(token) * (TopK + 1) * kIntermediate;
        if (warp < TopK) {
            const int expert = token_ids[token * TopK + warp];
            float dot[Rows];
            dot_fp32_rows<RoutedCodec, Rows>(routed_codes, routed_high, routed_scales,
                                             expert * kHidden + row_base,
                                             act + static_cast<std::int64_t>(warp) * kIntermediate,
                                             0, kIntermediate / RoutedCodec::kGroupK, dot);
            if (lane == 0) {
#pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    paths[warp][row] = token_alpha[token * TopK + warp] * dot[row];
                }
            }
        } else {
            float dot[Rows];
            dot_fp32_rows<Q8Codec, Rows>(shared_codes, nullptr, shared_scales, row_base,
                                         act + static_cast<std::int64_t>(TopK) * kIntermediate, 0,
                                         kIntermediate / Q8Codec::kGroupK, dot);
            if (lane == 0) {
#pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    paths[TopK][row] = shared_scale[token] * dot[row];
                }
            }
        }
        __syncthreads();
        if (warp == 0 && lane < Rows) {
            __nv_bfloat16* output =
                destination + static_cast<std::int64_t>(token) * kHidden + row_base + lane;
            float value = __bfloat162float(*output);
#pragma unroll
            for (int path = 0; path < TopK + 1; ++path) { value += paths[path][lane]; }
            *output = __float2bfloat16_rn(value);
        }
        if constexpr (Adaptive) { __syncthreads(); }
    }
}

void launch_d1(const Tensor& x, const SparseMoeWeights& weights,
               const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream, bool pack) {
    auto kernel = pack ? sparse_moe_d1_kernel<true> : sparse_moe_d1_kernel<false>;
    kernel<<<dim3(router_rows(weights) + pack, x.ne[1]), kD1Warps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weights.router_shared_gate.qdata),
        static_cast<float*>(workspace.scratch.data),
        static_cast<const char*>(weights.shared_down.qdata),
        static_cast<unsigned long long>(kHidden) * kIntermediate,
        static_cast<PackedInput*>(workspace.packed_input.data));
    CUDA_CHECK(cudaGetLastError());
}

template <class Codec, int TopK, bool Dp4a>
void launch_d3_dependent_codec(const Tensor& x, const SparseMoeWeights& weights,
                               const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream) {
    const auto* input         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ids           = static_cast<const int*>(workspace.ids.data);
    auto* act                 = static_cast<float*>(workspace.scratch.data);
    const auto* routed_codes  = static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata);
    const auto* routed_high   = static_cast<const std::uint8_t*>(weights.routed_gate_up.qhigh);
    const auto* routed_scales = static_cast<const std::uint8_t*>(weights.routed_gate_up.scales);
    const auto* shared_codes  = static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata);
    const auto* shared_scales = static_cast<const std::uint8_t*>(weights.shared_gate_up.scales);
#if defined(NINFER_SM70)
    constexpr int rows = TopK == 16 && !Dp4a && std::is_same_v<Codec, Q4Codec> ? 4 : 1;
#else
    constexpr int rows = 1;
#endif
#if defined(NINFER_SM70)
    if constexpr (TopK == 16 && Dp4a && std::is_same_v<Codec, Q4Codec>) {
        constexpr int packed_rows = 4;
        const auto launch = [&]<bool Interleave>() {
            const dim3 grid = Interleave ? dim3(TopK + 1, x.ne[1], kIntermediate / packed_rows)
                                         : dim3(kIntermediate / packed_rows, TopK + 1);
            sparse_moe_d3_packed_kernel<packed_rows, Interleave>
                <<<grid, packed_rows * 32, 0, stream>>>(
                    static_cast<const PackedInput*>(workspace.packed_input.data), ids, routed_codes,
                    routed_scales, shared_codes, shared_scales, act);
        };
        if (x.ne[1] > 1) launch.template operator()<true>();
        else launch.template operator()<false>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    static_assert(kIntermediate % rows == 0);
    constexpr int warps = rows == 1 ? TopK + 1 : rows;
    const dim3 grid(kIntermediate / rows, rows == 1 ? 1 : TopK + 1);
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(warps * 32), 0, stream},
        sparse_moe_d3_decode_kernel<Codec, TopK, Dp4a, rows>, input, ids, routed_codes,
        routed_high, routed_scales, shared_codes, shared_scales, act));
}

template <int TopK>
void launch_d2_d3_t(const Tensor& x, const SparseMoeWeights& weights,
                    const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream, bool dp4a) {
    const auto* scores = static_cast<const float*>(workspace.scratch.data);
    auto* ids          = static_cast<int*>(workspace.ids.data);
    auto* alpha        = static_cast<float*>(workspace.alpha.data);
    auto* shared_scale = static_cast<float*>(workspace.shared_scale.data);
#if defined(NINFER_SM70)
    if (TopK == 16 && weights.experts == 160 && weights.sigmoid_routing) {
        sparse_moe_d2_sigmoid_kernel<<<x.ne[1], 160, 0, stream>>>(scores, route_params(weights),
                                                                  ids, alpha, shared_scale);
    } else
#endif
    {
        sparse_moe_d2_warp_kernel<TopK><<<1, 32, 0, stream>>>(
            scores, route_params(weights), ids, alpha, shared_scale);
    }
    CUDA_CHECK(cudaGetLastError());

    switch (weights.routed_gate_up.qtype) {
    case QType::Q4_G64_FP16:
        if (dp4a) {
            launch_d3_dependent_codec<Q4Codec, TopK, true>(x, weights, workspace, stream);
        } else {
            launch_d3_dependent_codec<Q4Codec, TopK, false>(x, weights, workspace, stream);
        }
        return;
    case QType::Q8_G32_FP16:
        if (dp4a) {
            launch_d3_dependent_codec<Q8Codec, TopK, true>(x, weights, workspace, stream);
        } else {
            launch_d3_dependent_codec<Q8Codec, TopK, false>(x, weights, workspace, stream);
        }
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported D3 codec");
    }
}

void launch_d2_d3(const Tensor& x, const SparseMoeWeights& weights,
                  const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream, bool dp4a) {
    switch (weights.top_k) {
    case 8:
        launch_d2_d3_t<8>(x, weights, workspace, stream, dp4a);
        return;
    case 16:
        launch_d2_d3_t<16>(x, weights, workspace, stream, dp4a);
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported top_k");
    }
}

template <class Codec, int TopK, bool Dp4a>
void launch_d4_dependent_codec(const SparseMoeWeights& weights, Tensor& destination,
                               const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                               const void* prefetch_data, std::size_t prefetch_bytes) {
    const auto* ids           = static_cast<const int*>(workspace.ids.data);
    const auto* alpha         = static_cast<const float*>(workspace.alpha.data);
    const auto* shared_scale  = static_cast<const float*>(workspace.shared_scale.data);
    const auto* act           = static_cast<const float*>(workspace.scratch.data);
    const auto* routed_codes  = static_cast<const std::uint8_t*>(weights.routed_down.qdata);
    const auto* routed_high   = static_cast<const std::uint8_t*>(weights.routed_down.qhigh);
    const auto* routed_scales = static_cast<const std::uint8_t*>(weights.routed_down.scales);
    const auto* shared_codes  = static_cast<const std::uint8_t*>(weights.shared_down.qdata);
    const auto* shared_scales = static_cast<const std::uint8_t*>(weights.shared_down.scales);
    auto* output              = static_cast<__nv_bfloat16*>(destination.data);
    // Reuse each FP32 activation load across four consecutive output rows.
    // DP4A has a separate single-row accumulation path.
#if defined(NINFER_SM70)
    constexpr int rows = TopK == 16 && !Dp4a && std::is_same_v<Codec, Q6Codec> ? 4 : 1;
#else
    constexpr int rows = 1;
#endif
    static_assert(kHidden % rows == 0);
    const auto launch = [&]<bool Interleave>() {
        const dim3 grid = Interleave ? dim3(destination.ne[1], kHidden / rows)
                                     : dim3(kHidden / rows, destination.ne[1]);
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3((TopK + 1) * 32), 0, stream},
            sparse_moe_d4_nine_warp_kernel<Codec, TopK, rows, Dp4a, Interleave>, ids, alpha,
            shared_scale, act, routed_codes, routed_high, routed_scales, shared_codes,
            shared_scales, output, static_cast<const char*>(prefetch_data),
            static_cast<unsigned long long>(prefetch_bytes)));
    };
    if constexpr (TopK == 16 && rows == 4) {
        if (destination.ne[1] > 1) {
            launch.template operator()<true>();
            return;
        }
    }
    launch.template operator()<false>();
}

template <int TopK>
void launch_d4_dependent_t(const SparseMoeWeights& weights, Tensor& destination,
                           const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                           const void* prefetch_data, std::size_t prefetch_bytes, bool dp4a) {
    switch (weights.routed_down.qtype) {
    case QType::Q5_G64_FP16:
        if (dp4a) {
            launch_d4_dependent_codec<Q5Codec, TopK, true>(weights, destination, workspace, stream,
                                                           prefetch_data, prefetch_bytes);
        } else {
            launch_d4_dependent_codec<Q5Codec, TopK, false>(weights, destination, workspace,
                                                            stream, prefetch_data,
                                                            prefetch_bytes);
        }
        return;
    case QType::Q6_G64_FP16:
        if (dp4a) {
            launch_d4_dependent_codec<Q6Codec, TopK, true>(weights, destination, workspace, stream,
                                                           prefetch_data, prefetch_bytes);
        } else {
            launch_d4_dependent_codec<Q6Codec, TopK, false>(weights, destination, workspace,
                                                            stream, prefetch_data,
                                                            prefetch_bytes);
        }
        return;
    case QType::Q8_G32_FP16:
        if (dp4a) {
            launch_d4_dependent_codec<Q8Codec, TopK, true>(weights, destination, workspace, stream,
                                                           prefetch_data, prefetch_bytes);
        } else {
            launch_d4_dependent_codec<Q8Codec, TopK, false>(weights, destination, workspace,
                                                            stream, prefetch_data,
                                                            prefetch_bytes);
        }
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported D4 codec");
    }
}

void launch_d4_dependent(const SparseMoeWeights& weights, Tensor& destination,
                         const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream,
                         const void* prefetch_data, std::size_t prefetch_bytes, bool dp4a) {
    switch (weights.top_k) {
    case 8:
        launch_d4_dependent_t<8>(weights, destination, workspace, stream, prefetch_data,
                                 prefetch_bytes, dp4a);
        return;
    case 16:
        launch_d4_dependent_t<16>(weights, destination, workspace, stream, prefetch_data,
                                  prefetch_bytes, dp4a);
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported top_k");
    }
}

template <class Codec, int TopK, int PathsPerBlock, bool Adaptive>
void launch_d3_small_t_paths(const Tensor& x, const SparseMoeWeights& weights, const int* token_ids,
                             float* token_activations, std::int32_t tokens, cudaStream_t stream,
                             const int* adaptive_route_jobs) {
    constexpr int kPathBlocks = (TopK + 1) / PathsPerBlock;
    const auto* input         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* routed_codes  = static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata);
    const auto* routed_high   = static_cast<const std::uint8_t*>(weights.routed_gate_up.qhigh);
    const auto* routed_scales = static_cast<const std::uint8_t*>(weights.routed_gate_up.scales);
    const auto* shared_codes  = static_cast<const std::uint8_t*>(weights.shared_gate_up.qdata);
    const auto* shared_scales = static_cast<const std::uint8_t*>(weights.shared_gate_up.scales);
#if defined(NINFER_SM70)
    if constexpr (!Adaptive && TopK == 16 && PathsPerBlock == 1 && std::is_same_v<Codec, Q4Codec>) {
        if (tokens <= 4) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3((TopK + 1) * tokens, kIntermediate / 4), dim3(128), 0, stream},
                sparse_moe_d3_decode_kernel<Codec, TopK, false, 4, true>, input, token_ids,
                routed_codes, routed_high, routed_scales, shared_codes, shared_scales,
                token_activations));
            return;
        }
        if (tokens <= 5) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(kIntermediate / 4, TopK + 1, tokens), dim3(128), 0, stream},
                sparse_moe_d3_decode_kernel<Codec, TopK, false, 4>, input, token_ids,
                routed_codes, routed_high, routed_scales, shared_codes, shared_scales,
                token_activations));
            return;
        }
    }
#endif
    if constexpr (Adaptive) {
        sparse_moe_d3_path_tiled_kernel<Codec, TopK, PathsPerBlock, true>
            <<<kAdaptiveD3Blocks, PathsPerBlock * 32, 0, stream>>>(
                input, token_ids, routed_codes, routed_high, routed_scales, shared_codes,
                shared_scales, token_activations, tokens, router_rows(weights),
                adaptive_route_jobs);
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(kIntermediate, tokens * kPathBlocks), dim3(PathsPerBlock * 32), 0, stream},
            sparse_moe_d3_path_tiled_kernel<Codec, TopK, PathsPerBlock, false>, input, token_ids,
            routed_codes, routed_high, routed_scales, shared_codes, shared_scales,
            token_activations, tokens, router_rows(weights), nullptr));
    }
}

template <class Codec, int TopK, bool Adaptive>
void launch_d3_small_t_codec(const Tensor& x, const SparseMoeWeights& weights, const int* token_ids,
                             float* token_activations, std::int32_t tokens,
                             SparseMoeSmallTD3Schedule schedule, cudaStream_t stream,
                             const int* adaptive_route_jobs) {
    switch (schedule) {
    case SparseMoeSmallTD3Schedule::Paths1:
        launch_d3_small_t_paths<Codec, TopK, 1, Adaptive>(x, weights, token_ids,
                                                          token_activations, tokens, stream,
                                                          adaptive_route_jobs);
        return;
    case SparseMoeSmallTD3Schedule::Paths3:
        if constexpr ((TopK + 1) % 3 == 0) {
            launch_d3_small_t_paths<Codec, TopK, 3, Adaptive>(x, weights, token_ids,
                                                              token_activations, tokens, stream,
                                                              adaptive_route_jobs);
        } else {
            launch_d3_small_t_paths<Codec, TopK, 1, Adaptive>(x, weights, token_ids,
                                                              token_activations, tokens, stream,
                                                              adaptive_route_jobs);
        }
        return;
    case SparseMoeSmallTD3Schedule::Paths9:
        if constexpr (TopK == 8) {
            launch_d3_small_t_paths<Codec, TopK, 9, Adaptive>(x, weights, token_ids,
                                                              token_activations, tokens, stream,
                                                              adaptive_route_jobs);
        } else {
            launch_d3_small_t_paths<Codec, TopK, TopK + 1, Adaptive>(
                x, weights, token_ids, token_activations, tokens, stream, adaptive_route_jobs);
        }
        return;
    }
    throw std::logic_error("sparse_moe: unknown small-T D3 schedule");
}

template <class Codec, int TopK, int Rows, bool Adaptive>
void launch_d4_small_t_rows(const SparseMoeWeights& weights, Tensor& destination,
                            const int* token_ids, const float* token_alpha,
                            const float* shared_scale, const float* token_activations,
                            std::int32_t tokens, cudaStream_t stream,
                            const int* adaptive_route_jobs) {
    const auto launch = [&]<bool Interleave>(dim3 grid) {
        sparse_moe_d4_token_kernel<Codec, TopK, Rows, Adaptive, Interleave>
            <<<grid, (TopK + 1) * 32, 0, stream>>>(
            token_ids, token_alpha, shared_scale, token_activations,
            static_cast<const std::uint8_t*>(weights.routed_down.qdata),
            static_cast<const std::uint8_t*>(weights.routed_down.qhigh),
            static_cast<const std::uint8_t*>(weights.routed_down.scales),
            static_cast<const std::uint8_t*>(weights.shared_down.qdata),
            static_cast<const std::uint8_t*>(weights.shared_down.scales),
            static_cast<__nv_bfloat16*>(destination.data), tokens, adaptive_route_jobs);
        CUDA_CHECK(cudaGetLastError());
    };
#if defined(NINFER_SM70)
    if constexpr (!Adaptive && TopK == 16 && Rows == 4 && std::is_same_v<Codec, Q6Codec>) {
        if (tokens <= 4) {
            launch.template operator()<true>(dim3(tokens, kHidden / Rows));
            return;
        }
    }
#endif
    launch.template operator()<false>(Adaptive ? dim3(kAdaptiveD4Blocks) : dim3(kHidden / Rows, tokens));
}

template <class Codec, int TopK, bool Adaptive>
void launch_d4_small_t_codec(const SparseMoeWeights& weights, Tensor& destination,
                             const int* token_ids, const float* token_alpha,
                             const float* shared_scale, const float* token_activations,
                             std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                             cudaStream_t stream, const int* adaptive_route_jobs) {
    switch (schedule) {
    case SparseMoeSmallTD4Schedule::Rows1:
        launch_d4_small_t_rows<Codec, TopK, 1, Adaptive>(weights, destination, token_ids,
                                                        token_alpha, shared_scale,
                                                        token_activations, tokens, stream,
                                                        adaptive_route_jobs);
        return;
    case SparseMoeSmallTD4Schedule::Rows2:
        launch_d4_small_t_rows<Codec, TopK, 2, Adaptive>(weights, destination, token_ids,
                                                        token_alpha, shared_scale,
                                                        token_activations, tokens, stream,
                                                        adaptive_route_jobs);
        return;
    case SparseMoeSmallTD4Schedule::Rows4:
        launch_d4_small_t_rows<Codec, TopK, 4, Adaptive>(weights, destination, token_ids,
                                                        token_alpha, shared_scale,
                                                        token_activations, tokens, stream,
                                                        adaptive_route_jobs);
        return;
    }
    throw std::logic_error("sparse_moe: unknown small-T D4 schedule");
}

template <int TopK, bool Adaptive>
void launch_d3_small_t_t(const Tensor& x, const SparseMoeWeights& weights, const int* token_ids,
                         float* token_activations, std::int32_t tokens,
                         SparseMoeSmallTD3Schedule schedule, cudaStream_t stream,
                         const int* adaptive_route_jobs) {
    switch (weights.routed_gate_up.qtype) {
    case QType::Q4_G64_FP16:
        launch_d3_small_t_codec<Q4Codec, TopK, Adaptive>(x, weights, token_ids, token_activations,
                                                         tokens, schedule, stream,
                                                         adaptive_route_jobs);
        return;
    case QType::Q8_G32_FP16:
        launch_d3_small_t_codec<Q8Codec, TopK, Adaptive>(x, weights, token_ids, token_activations,
                                                         tokens, schedule, stream,
                                                         adaptive_route_jobs);
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported small-T D3 codec");
    }
}

template <int TopK, bool Adaptive>
void launch_d4_small_t_t(const SparseMoeWeights& weights, Tensor& destination,
                         const int* token_ids, const float* token_alpha,
                         const float* shared_scale, const float* token_activations,
                         std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                         cudaStream_t stream, const int* adaptive_route_jobs) {
    switch (weights.routed_down.qtype) {
    case QType::Q5_G64_FP16:
        launch_d4_small_t_codec<Q5Codec, TopK, Adaptive>(weights, destination, token_ids,
                                                         token_alpha, shared_scale,
                                                         token_activations, tokens, schedule,
                                                         stream, adaptive_route_jobs);
        return;
    case QType::Q6_G64_FP16:
        launch_d4_small_t_codec<Q6Codec, TopK, Adaptive>(weights, destination, token_ids,
                                                         token_alpha, shared_scale,
                                                         token_activations, tokens, schedule,
                                                         stream, adaptive_route_jobs);
        return;
    case QType::Q8_G32_FP16:
        launch_d4_small_t_codec<Q8Codec, TopK, Adaptive>(weights, destination, token_ids,
                                                         token_alpha, shared_scale,
                                                         token_activations, tokens, schedule,
                                                         stream, adaptive_route_jobs);
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported small-T D4 codec");
    }
}

} // namespace

void sparse_moe_decode_launch_d3_small_t(const Tensor& x, const SparseMoeWeights& weights,
                                         const int* token_ids, float* token_activations,
                                         std::int32_t tokens, SparseMoeSmallTD3Schedule schedule,
                                         cudaStream_t stream, const int* adaptive_route_jobs) {
    const bool adaptive = adaptive_route_jobs != nullptr;
    switch (weights.top_k) {
    case 8:
        if (adaptive) {
            launch_d3_small_t_t<8, true>(x, weights, token_ids, token_activations, tokens,
                                         schedule, stream, adaptive_route_jobs);
        } else {
            launch_d3_small_t_t<8, false>(x, weights, token_ids, token_activations, tokens,
                                          schedule, stream, nullptr);
        }
        return;
    case 16:
        if (adaptive) {
            launch_d3_small_t_t<16, true>(x, weights, token_ids, token_activations, tokens,
                                          schedule, stream, adaptive_route_jobs);
        } else {
            launch_d3_small_t_t<16, false>(x, weights, token_ids, token_activations, tokens,
                                           schedule, stream, nullptr);
        }
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported top_k");
    }
}

void sparse_moe_decode_launch_d4_small_t(const SparseMoeWeights& weights, Tensor& destination,
                                         const int* token_ids, const float* token_alpha,
                                         const float* shared_scale, const float* token_activations,
                                         std::int32_t tokens, SparseMoeSmallTD4Schedule schedule,
                                         cudaStream_t stream, const int* adaptive_route_jobs) {
    const bool adaptive = adaptive_route_jobs != nullptr;
    switch (weights.top_k) {
    case 8:
        if (adaptive) {
            launch_d4_small_t_t<8, true>(weights, destination, token_ids, token_alpha,
                                         shared_scale, token_activations, tokens, schedule, stream,
                                         adaptive_route_jobs);
        } else {
            launch_d4_small_t_t<8, false>(weights, destination, token_ids, token_alpha,
                                          shared_scale, token_activations, tokens, schedule,
                                          stream, nullptr);
        }
        return;
    case 16:
        if (adaptive) {
            launch_d4_small_t_t<16, true>(weights, destination, token_ids, token_alpha,
                                          shared_scale, token_activations, tokens, schedule,
                                          stream, adaptive_route_jobs);
        } else {
            launch_d4_small_t_t<16, false>(weights, destination, token_ids, token_alpha,
                                           shared_scale, token_activations, tokens, schedule,
                                           stream, nullptr);
        }
        return;
    default:
        throw std::invalid_argument("sparse_moe: unsupported top_k");
    }
}

void sparse_moe_decode_launch(const Tensor& x, const SparseMoeWeights& weights, Tensor& destination,
                              const SparseMoeDecodePlan& plan,
                              const SparseMoeDecodeWorkspace& workspace, cudaStream_t stream) {
    const bool pack = plan.dp4a_d3 && workspace.packed_input.data != nullptr &&
                      weights.routed_gate_up.qtype == QType::Q4_G64_FP16;
    launch_d1(x, weights, workspace, stream, pack);
    launch_d2_d3(x, weights, workspace, stream, plan.dp4a_d3);
    launch_d4_dependent(weights, destination, workspace, stream, plan.next_weight_prefetch,
                        plan.next_weight_prefetch_bytes, plan.dp4a_d4);
}

} // namespace ninfer::ops::detail
