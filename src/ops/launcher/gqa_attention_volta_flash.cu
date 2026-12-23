// Adapted from geoffwatts/ninfer-v100 (https://github.com/geoffwatts/ninfer-v100,
// src/ops/launcher/gqa_attention_volta_flash.cu, Apache-2.0, the same license as this
// repository); modified for this tree. The kernel it drives is llama.cpp's (MIT), vendored
// under third_party/llama_cpp_fattn with its license and provenance.
//
// ninfer::ops::detail - Volta (sm_70) flash-attention prefill route.
//
// Drives the vendored llama.cpp MMA flash-attention kernel
// (third_party/llama_cpp_fattn, pinned at 62bf73d25) from a ninfer-native
// launcher. The implementation and qualification rationale are documented in
// docs/maintainer/volta-port.md ("Prompt attention").
//
// This is the only translation unit that sees the vendored headers, which is
// why the vendored include directory is scoped to this file in CMake: the
// vendored tree contains `common.cuh` and `mma.cuh`, names that also exist
// under src/ops.
//
// The vendored kernel reads K/V as plain strided FP16 and Q as strided FP32,
// while ninfer stores BF16 Q/out and a paged BF16 KV cache. Rather than inject
// page lookups into the kernel's hot loop, this file stages: append the whole
// width into the paged cache, gather the visible key range into a contiguous
// FP16 buffer once per layer, convert Q per Q-block, run the kernel, convert the
// FP32 result back to BF16.

#include "fattn-mma-f16.cuh" // vendored; must precede ninfer headers (defines WARP_SIZE)

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ops/softmax_attention/common/causal_geometry.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/kv_cache/hadamard_d128.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/softmax_attention/dense/causal_cache/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The INT8-family staging kernels below are D256-only (the normalized Hadamard has no
// D128 form); the BF16/k8i4 staging kernels take the head dimension as a template
// parameter instead. Spelled out rather than taken from gqa_attention_decode.cuh's
// kGqaHeadDim: including that header would pull in ops/common/mma.cuh and
// ops/common/warp.cuh, whose WARP_SIZE collides with the vendored common.cuh.
constexpr int kHeadDimD256 = 256;

// The kernel picks ncols2 from the GQA ratio, and this table mirrors that choice
// per registered geometry:
//   24q/4kv -> ratio 6: 6 % 8 != 0, 6 % 4 != 0, then DKQ <= 256 and 6 % 2 == 0
//                       -> ncols2 = 2
//   16q/2kv -> ratio 8: 8 % 8 == 0                              -> ncols2 = 8
//   32q/2kv -> ratio 16: 16 % 8 == 0                            -> ncols2 = 8
// ncols1 is then chosen so ncols1*ncols2 == 32, the smallest tile Volta compiles.
// A causal mask tensor is mandatory in every case: mask == nullptr is only legal
// at ncols2 == 1.
template <typename Geometry>
struct VoltaFlashTiling;

template <>
struct VoltaFlashTiling<CausalD256H24Kv4> {
    static constexpr int ncols2 = 2;
    static constexpr int ncols1 = 16;
};

template <>
struct VoltaFlashTiling<CausalD256H16Kv2> {
    static constexpr int ncols2 = 8;
    static constexpr int ncols1 = 4;
};

template <>
struct VoltaFlashTiling<CausalD128H32Kv2> {
    static constexpr int ncols2 = 8;
    static constexpr int ncols1 = 4;
};

template <typename Geometry>
struct VoltaFlashParams {
    static constexpr int kHeadDim = Geometry::kHeadDim;
    static constexpr int kDKQ     = kHeadDim;
    static constexpr int kDV      = kHeadDim;
    static constexpr int kQHeads  = Geometry::QHeads;
    static constexpr int kKVHeads = Geometry::KVHeads;
    static constexpr int kGroup   = Geometry::GroupSize;
    static constexpr int kNcols2  = VoltaFlashTiling<Geometry>::ncols2;
    static constexpr int kNcols1  = VoltaFlashTiling<Geometry>::ncols1;
    static constexpr int kNcols   = kNcols1 * kNcols2;

    static_assert(kQHeads / kKVHeads == kGroup, "gqa ratio mismatch");
    static_assert(kGroup % kNcols2 == 0, "ncols2 must divide the GQA group");
    static_assert(kNcols >= 32, "Volta compiles no tile smaller than 32 columns");
};

// The key extent handed to the kernel is padded to FATTN_KQ_STRIDE. Upstream
// always satisfies this (llama.cpp pads its KV cache to 256 whenever FA is on), so
// the kernel's last key tile is free to read a whole tile past the true key count.
// Without the padding those reads would run off the end of a mask row and into the
// next one, which a multiple-of-32 key count happens to hide.
constexpr int kKeyPad = FATTN_KQ_STRIDE;

constexpr int round_up_keys(int n) { return ((n + kKeyPad - 1) / kKeyPad) * kKeyPad; }

// ---------------------------------------------------------------------------
// Staging kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ const std::int32_t* select_block_table(
        const std::int32_t* block_tables, const std::int32_t* table_rows, int logical_pages) {
    // A null row list is the single-sequence (cached) form: the view holds one table row.
    const std::int32_t row = table_rows != nullptr ? table_rows[0] : 0;
    return block_tables + static_cast<std::int64_t>(row) * logical_pages;
}

// Append the whole width's K/V into the paged BF16 cache in one launch. The chunked
// route does this per 5-token chunk; a flash tiling needs the full range resident
// before the first Q-block runs, and the causal mask is what keeps a query from
// seeing a key it must not. One thread per head dimension (blockDim.x == kDim).
template <int kKVHeads, int kDim>
__global__ void volta_flash_append_kv_kernel(
        const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
        __nv_bfloat16* __restrict__ k_pages, __nv_bfloat16* __restrict__ v_pages,
        const std::int32_t* __restrict__ block_tables, int logical_pages, int width,
        const std::int32_t* __restrict__ valid_columns) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= width || (valid_columns != nullptr && t >= valid_columns[0])) { return; }

    const std::int32_t* block_table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int32_t position     = positions[t];
    const std::int64_t dst =
        paged_kv_element_offset<kDim, kKVHeads>(block_table, h, position, d);
    const std::int64_t src =
        static_cast<std::int64_t>(d) + kDim * (h + static_cast<std::int64_t>(kKVHeads) * t);

    k_pages[dst] = k[src];
    v_pages[dst] = v[src];
}

__device__ __forceinline__ float volta_flash_warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// BF16 input -> paged INT8-G64 cache. One warp owns a complete D256 K/V row so
// K crosses the exact normalized-Hadamard boundary before its four independent
// G64 encoders. V is encoded without rotation.
template <int kKVHeads>
__launch_bounds__(256) __global__ void volta_flash_append_kv_i8_kernel(
        const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
        std::int8_t* __restrict__ k_pages, std::int8_t* __restrict__ v_pages,
        half* __restrict__ k_scales, half* __restrict__ v_scales,
        const std::int32_t* __restrict__ block_tables, int logical_pages, int width,
        const std::int32_t* __restrict__ valid_columns) {
    constexpr int kWarps = 8;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int unit       = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int units      = width * kKVHeads;
    if (unit >= units) { return; }

    const int h     = unit % kKVHeads;
    const int token = unit / kKVHeads;
    if (valid_columns != nullptr && token >= valid_columns[0]) { return; }
    const std::int64_t src_base =
        kHeadDimD256 * (h + static_cast<std::int64_t>(kKVHeads) * token);
    float k_values[8];
    float v_values[8];
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int d  = lane + 32 * item;
        k_values[item] = __bfloat162float(k[src_base + d]);
        v_values[item] = __bfloat162float(v[src_base + d]);
    }
    normalized_hadamard_d256_inplace(k_values, lane);

    const std::int32_t* block_table = select_block_table(block_tables, table_rows, logical_pages);
    const int position               = positions[token];
    int physical_page = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page     = __shfl_sync(0xffffffffu, physical_page, 0);
    const int page_offset = position & kPagedKVPageMask;
    #pragma unroll
    for (int group = 0; group < kKVCacheInt8Groups; ++group) {
        const float k0 = k_values[2 * group];
        const float k1 = k_values[2 * group + 1];
        const float v0 = v_values[2 * group];
        const float v1 = v_values[2 * group + 1];
        const auto kp  = kv_cache_int8_quant_params(
            volta_flash_warp_max(fmaxf(fabsf(k0), fabsf(k1))));
        const auto vp  = kv_cache_int8_quant_params(
            volta_flash_warp_max(fmaxf(fabsf(v0), fabsf(v1))));
        const std::int64_t code_base = paged_kv_element_offset<kHeadDimD256, kKVHeads>(
            physical_page, h, page_offset, group * kKVCacheInt8Group);
        k_pages[code_base + lane] = kv_cache_int8_quant_code(k0, kp.inverse_scale);
        k_pages[code_base + lane + 32] = kv_cache_int8_quant_code(k1, kp.inverse_scale);
        v_pages[code_base + lane] = kv_cache_int8_quant_code(v0, vp.inverse_scale);
        v_pages[code_base + lane + 32] = kv_cache_int8_quant_code(v1, vp.inverse_scale);
        if (lane == 0) {
            const std::int64_t scale_offset =
                paged_kv_element_offset<kKVCacheInt8Groups, kKVHeads>(
                    physical_page, h, page_offset, group);
            k_scales[scale_offset] = kp.scale;
            v_scales[scale_offset] = vp.scale;
        }
    }
}

// Paged BF16 K/V -> contiguous FP16, one launch per layer over the whole visible key
// range. ~50 MB of traffic per layer at 12K against the seconds the chunked route
// spends re-walking the key range; see the cost note in the plan. One thread per
// head dimension (blockDim.x == kDim).
template <int kKVHeads, int kDim>
__global__ void volta_flash_gather_kv_kernel(
        const __nv_bfloat16* __restrict__ k_pages, const __nv_bfloat16* __restrict__ v_pages,
        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ table_rows,
        int logical_pages, half* __restrict__ k_out, half* __restrict__ v_out, int n_kv,
        int n_kv_padded) {
    const int key = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    if (key >= n_kv_padded) { return; }

    const std::int64_t dst =
        static_cast<std::int64_t>(d) + kDim * (h + static_cast<std::int64_t>(kKVHeads) * key);

    // Padding rows are written as zero rather than left uninitialised: the mask
    // gives them weight zero, and 0 * NaN would still be NaN.
    if (key >= n_kv) {
        k_out[dst] = __float2half(0.0f);
        v_out[dst] = __float2half(0.0f);
        return;
    }

    const std::int32_t* block_table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int64_t src = paged_kv_element_offset<kDim, kKVHeads>(block_table, h, key, d);

    k_out[dst] = __float2half(__bfloat162float(k_pages[src]));
    v_out[dst] = __float2half(__bfloat162float(v_pages[src]));
}

// Paged k8i4 (D128 only: unrotated INT8 keys over group-64 scales, packed signed INT4
// normalized-Hadamard values over group-32 scales) -> contiguous FP16, values still rotated
// (volta_flash_convert_out_kernel undoes it). The dequantization mirrors the
// BF16 route's on-stage loaders (bf16/tile_io.cuh) exactly, landing in FP16 instead of
// BF16 smem; the shared append (the packed branch's) writes these planes.
template <int kKVHeads, int kDim>
__global__ void volta_flash_gather_kv_k8i4_kernel(
        const std::int8_t* __restrict__ k_pages, const std::uint8_t* __restrict__ v_pages,
        const half* __restrict__ k_scales, const half* __restrict__ v_scales,
        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ table_rows,
        int logical_pages, half* __restrict__ k_out, half* __restrict__ v_out, int n_kv,
        int n_kv_padded) {
    static_assert(kDim == 128, "k8i4 is the D128 coding");
    const int key = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    if (key >= n_kv_padded) { return; }

    const std::int64_t dst =
        static_cast<std::int64_t>(d) + kDim * (h + static_cast<std::int64_t>(kKVHeads) * key);
    if (key >= n_kv) {
        k_out[dst] = __float2half(0.0f);
        v_out[dst] = __float2half(0.0f);
        return;
    }

    const std::int32_t* block_table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int64_t k_code = paged_kv_element_offset<kDim, kKVHeads>(block_table, h, key, d);
    const std::int64_t k_scale =
        paged_kv_element_offset<kDim / kKVCacheInt8Group, kKVHeads>(block_table, h, key,
                                                                    d / kKVCacheInt8Group);
    const std::int64_t packed =
        paged_kv_element_offset<kDim / 2, kKVHeads>(block_table, h, key, d / 2);
    const std::int64_t v_scale = paged_kv_element_offset<kDim / kKVCacheInt4ValueGroup, kKVHeads>(
        block_table, h, key, d / kKVCacheInt4ValueGroup);
    k_out[dst] = __float2half(static_cast<float>(k_pages[k_code]) * __half2float(k_scales[k_scale]));
    v_out[dst] = __float2half(static_cast<float>(kv_cache_int4_unpack(v_pages[packed], d & 1)) *
                              __half2float(v_scales[v_scale]));
}

// Paged INT8-G64 -> contiguous FP16. Dequantizing once here preserves the
// flash kernel as the already-qualified arithmetic boundary and avoids the
// ChunkedSmallT path re-reading the full prefix for every five query tokens.
template <int kKVHeads>
__global__ void volta_flash_gather_kv_i8_kernel(
        const std::int8_t* __restrict__ k_pages, const std::int8_t* __restrict__ v_pages,
        const half* __restrict__ k_scales, const half* __restrict__ v_scales,
        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ table_rows,
        int logical_pages, half* __restrict__ k_out, half* __restrict__ v_out, int n_kv,
        int n_kv_padded) {
    const int key = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    if (key >= n_kv_padded) { return; }

    const std::int64_t dst = static_cast<std::int64_t>(d) +
                             kHeadDimD256 * (h + static_cast<std::int64_t>(kKVHeads) * key);
    if (key >= n_kv) {
        k_out[dst] = __float2half(0.0f);
        v_out[dst] = __float2half(0.0f);
        return;
    }

    const std::int32_t* block_table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int64_t code =
        paged_kv_element_offset<kHeadDimD256, kKVHeads>(block_table, h, key, d);
    const int group         = d / kKVCacheInt8Group;
    const std::int64_t scale =
        paged_kv_element_offset<kKVCacheInt8Groups, kKVHeads>(block_table, h, key, group);
    k_out[dst] = __float2half(static_cast<float>(k_pages[code]) * __half2float(k_scales[scale]));
    v_out[dst] = __float2half(static_cast<float>(v_pages[code]) * __half2float(v_scales[scale]));
}

// Paged rk8v4 / rk4v4 -> contiguous FP16. Keys are rotated INT8 codes (rk4v4: 4-bit Lloyd-Max
// indices, expanded to the same INT8 codes every INT8-family kernel uses) times their G64 scale;
// values are packed signed int4 (low nibble = even dimension) times their G32 scale.
template <int kKVHeads, bool PackedKeys>
__global__ void volta_flash_gather_kv_packed_kernel(
        const std::uint8_t* __restrict__ k_pages, const std::uint8_t* __restrict__ v_pages,
        const half* __restrict__ k_scales, const half* __restrict__ v_scales,
        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ table_rows,
        int logical_pages, half* __restrict__ k_out, half* __restrict__ v_out, int n_kv,
        int n_kv_padded) {
    const int key = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = threadIdx.x;
    if (key >= n_kv_padded) { return; }

    const std::int64_t dst = static_cast<std::int64_t>(d) +
                             kHeadDimD256 * (h + static_cast<std::int64_t>(kKVHeads) * key);
    if (key >= n_kv) {
        k_out[dst] = __float2half(0.0f);
        v_out[dst] = __float2half(0.0f);
        return;
    }

    const std::int32_t* block_table = select_block_table(block_tables, table_rows, logical_pages);
    const std::int64_t packed =
        paged_kv_element_offset<kHeadDimD256 / 2, kKVHeads>(block_table, h, key, d / 2);
    int k_code;
    if constexpr (PackedKeys) {
        const unsigned byte = k_pages[packed];
        k_code = kv_cache_lloyd4_code(static_cast<int>((d & 1) != 0 ? byte >> 4 : byte & 0x0fu));
    } else {
        k_code = reinterpret_cast<const std::int8_t*>(
            k_pages)[paged_kv_element_offset<kHeadDimD256, kKVHeads>(block_table, h, key, d)];
    }
    const std::int64_t k_scale = paged_kv_element_offset<kKVCacheInt8Groups, kKVHeads>(
        block_table, h, key, d / kKVCacheInt8Group);
    const std::int64_t v_scale = paged_kv_element_offset<kKVCacheInt4ValueGroups, kKVHeads>(
        block_table, h, key, d / kKVCacheInt4ValueGroup);
    k_out[dst] = __float2half(static_cast<float>(k_code) * __half2float(k_scales[k_scale]));
    v_out[dst] = __float2half(static_cast<float>(kv_cache_int4_unpack(v_pages[packed], d & 1)) *
                              __half2float(v_scales[v_scale]));
}

// BF16 [256, QHeads, T] -> FP32, same element order (the kernel's Q and ninfer's q
// agree on layout; only the element type differs).
__global__ void volta_flash_convert_q_kernel(const __nv_bfloat16* __restrict__ q,
                                             float* __restrict__ out, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    out[i] = __bfloat162float(q[i]);
}

// INT8 K is stored in the rotated basis, so Q must cross the same transform
// before the FP16 flash kernel evaluates QK.
__launch_bounds__(256) __global__ void volta_flash_convert_q_i8_kernel(
        const __nv_bfloat16* __restrict__ q, float* __restrict__ out, int rows) {
    constexpr int kWarps = 8;
    const int row = static_cast<int>(blockIdx.x) * kWarps +
                    (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows) { return; }
    float values[8];
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int d = lane + 32 * item;
        values[item] = __bfloat162float(q[static_cast<std::int64_t>(row) * kHeadDimD256 + d]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int d = lane + 32 * item;
        out[static_cast<std::int64_t>(row) * kHeadDimD256 + d] = values[item];
    }
}

// FP32 -> BF16 on the way back out, same element order.
// A masked call (valid_columns) writes zeros to the columns past the valid count, as every other
// route does; `column_elements` is one token's output, `first_column` the block's first token.
// RotatedValues (k8i4): each 128-wide output row is rotated back out of the values' Hadamard basis.
template <bool RotatedValues>
__global__ void volta_flash_convert_out_kernel(const float* __restrict__ in,
                                               __nv_bfloat16* __restrict__ out,
                                               std::int64_t count,
                                               const std::int32_t* __restrict__ valid_columns,
                                               int first_column, int column_elements) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const bool live = valid_columns == nullptr ||
                      first_column + static_cast<int>(i / column_elements) < valid_columns[0];
    float value = live ? in[i] : 0.0f;
    if constexpr (RotatedValues) {
        // One block is two whole rows, and count is a multiple of it (32 query heads per token).
        __shared__ float shared[256];
        value = normalized_hadamard_d128_threads(value, shared);
    }
    out[i] = __float2bfloat16(value);
}

// Causal mask for one Q-block, built from the device-side positions rather than
// inferred from the envelope, so a non-sequential position layout cannot silently
// produce a wrong mask. Padding rows are fully masked; their outputs are discarded.
__global__ void volta_flash_build_mask_kernel(const std::int32_t* __restrict__ positions,
                                              int token_begin, int rows_valid,
                                              half* __restrict__ mask, int n_kv, int mask_stride) {
    const int row = blockIdx.x;
    const std::int32_t last_visible = row < rows_valid ? positions[token_begin + row] : -1;

    half* mask_row = mask + static_cast<std::int64_t>(row) * mask_stride;
    for (int key = threadIdx.x; key < n_kv; key += blockDim.x) {
        mask_row[key] = key <= last_visible ? __float2half(0.0f) : __float2half(-INFINITY);
    }
}

// ---------------------------------------------------------------------------
// Kernel launch: launch_fattn's stream-K decomposition, without the ggml types.
// ---------------------------------------------------------------------------

struct FlashLaunchConfig {
    int    nthreads       = 0;
    int    nwarps         = 0;
    int    nbatch_fa      = 0;
    size_t nbytes_shared  = 0;
    int    blocks_per_sm  = 0;
    int    nsm            = 0;
    // The most blocks per SM the device could ever run of this kernel (its thread, shared-memory
    // and block limits; registers can only lower it): blocks_per_sm <= this, on any sm_70 plan.
    int    blocks_per_sm_bound = 0;
};

// The shared-memory and occupancy figures for one geometry: they depend only on the tiling and
// the device. on_device = false is a host-only planning query (no CUDA calls; one block per SM).
template <typename Geometry>
FlashLaunchConfig make_flash_launch_config(const cudaDeviceProp& prop, bool on_device) {
    using P = VoltaFlashParams<Geometry>;

    FlashLaunchConfig c;
    c.nsm = prop.multiProcessorCount;

    const int cc = prop.major * 100 + prop.minor * 10;

    const int  nbatch_K2      = ggml_cuda_fattn_mma_get_nbatch_K2     (P::kDKQ, P::kDV, P::kNcols, cc);
    const int  nbatch_V2      = ggml_cuda_fattn_mma_get_nbatch_V2     (P::kDKQ, P::kDV, P::kNcols, cc);
    const int  nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(P::kDKQ, P::kDV, P::kNcols, cc);
    const bool Q_in_reg       = ggml_cuda_fattn_mma_get_Q_in_reg      (P::kDKQ, P::kDV, P::kNcols, cc);
    const int  nstages        = ggml_cuda_fattn_mma_get_nstages       (P::kDKQ, P::kDV, P::kNcols1, P::kNcols2, cc);

    c.nthreads  = ggml_cuda_fattn_mma_get_nthreads (P::kDKQ, P::kDV, P::kNcols, cc);
    c.nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(P::kDKQ, P::kDV, P::kNcols, cc);
    c.nwarps    = c.nthreads / WARP_SIZE;

    const int cols_per_warp = std::min(P::kNcols, get_cols_per_warp(cc));

    const size_t shared_KV_1stage = size_t(c.nbatch_fa) * std::max(nbatch_K2 + 4, nbatch_V2 + 4) * sizeof(half2);
    const size_t shared_KV_2stage = size_t(c.nbatch_fa) *         (nbatch_K2 + 4 + nbatch_V2 + 4) * sizeof(half2);
    const size_t shared_Q         = size_t(P::kNcols)      * (P::kDKQ/2 + 4)                         * sizeof(half2);
    const size_t shared_mask      = size_t(P::kNcols1)     * (c.nbatch_fa/2 + 4)                     * sizeof(half2);
    const size_t shared_combine   = size_t(c.nwarps)*cols_per_warp * (nbatch_combine + 4)         * sizeof(half2);
    const size_t shared_KV        = nstages <= 1 ? shared_KV_1stage : shared_KV_2stage;

    c.nbytes_shared = std::max(shared_combine, Q_in_reg
        ? std::max(shared_Q, shared_KV + shared_mask)
        :          shared_Q + shared_KV + shared_mask);

    const int smem_per_sm = static_cast<int>(prop.sharedMemPerMultiprocessor);
    c.blocks_per_sm_bound = std::max(1, std::min({prop.maxBlocksPerMultiProcessor,
                                                  prop.maxThreadsPerMultiProcessor / c.nthreads,
                                                  smem_per_sm / static_cast<int>(c.nbytes_shared)}));

    c.blocks_per_sm = 1;
    if (on_device) {
        auto kernel = flash_attn_ext_f16<P::kDKQ, P::kDV, P::kNcols1, P::kNcols2, false, false>;
        cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, c.nbytes_shared);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &c.blocks_per_sm, reinterpret_cast<const void *>(kernel), c.nthreads, c.nbytes_shared);
        if (c.blocks_per_sm <= 0) {
            (void)cudaGetLastError();
            c.blocks_per_sm = 1;
        }
        c.blocks_per_sm = std::min(c.blocks_per_sm, c.blocks_per_sm_bound);
    }
    return c;
}

// One config per geometry and device, cached once the device answers. Without one (a host-only
// planning query: the CPU-labelled graph-profile tests sweep widths that reach this route) a V100
// plan is returned from a separate cache, and the device query is retried on the next call, so a
// process that plans before it has a device still sets the kernel's shared-memory limit and
// occupancy on the device.
template <typename Geometry>
const FlashLaunchConfig& flash_launch_config() {
    struct NoDevice {};
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
        try {
            // Throwing leaves nothing cached for the device, so the next call asks again.
            return cuda_device_value_once_on(device, [device] {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) throw NoDevice{};
                return make_flash_launch_config<Geometry>(prop, true);
            });
        } catch (const NoDevice&) {}
    }
    (void)cudaGetLastError();
    // This TU is built for sm_70 only; plan for a V100.
    static const FlashLaunchConfig host_plan = [] {
        cudaDeviceProp v100{};
        v100.major                       = 7;
        v100.minor                       = 0;
        v100.multiProcessorCount         = 80;
        v100.maxBlocksPerMultiProcessor  = 32;
        v100.maxThreadsPerMultiProcessor = 2048;
        v100.sharedMemPerMultiprocessor  = 96 * 1024;
        return make_flash_launch_config<Geometry>(v100, false);
    }();
    return host_plan;
}

// One Q-block through the vendored kernel plus its stream-K fixup.
// The stream-k grid the kernel runs for one Q block, and whether that grid needs a fixup pass.
int flash_block_count(const FlashLaunchConfig& c, int ntiles_dst, int ntiles_KV) {
    const int max_blocks = c.blocks_per_sm * c.nsm;
    const int raw        = std::min(max_blocks, ntiles_KV * ntiles_dst);
    const int rounded    = (raw / ntiles_dst) * ntiles_dst;
    const int loss       = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
    return loss <= 5 ? rounded : raw;
}

bool flash_block_needs_fixup(int nblocks, int ntiles_dst) {
    return (nblocks % ntiles_dst == 0 && nblocks > ntiles_dst) || ntiles_dst % nblocks != 0;
}

template <typename Geometry>
void launch_flash_block(const float* q_f32, const half* k_f16, const half* v_f16, const half* mask,
                        float* dst, float2* dst_meta, int tokens, int n_kv, int mask_stride,
                        float scale, cudaStream_t stream) {
    using P                    = VoltaFlashParams<Geometry>;
    constexpr int kQHeads      = P::kQHeads;
    constexpr int kKVHeads     = P::kKVHeads;
    constexpr int kGroup       = P::kGroup;
    constexpr int kNcols1      = P::kNcols1;
    constexpr int kNcols2      = P::kNcols2;

    const FlashLaunchConfig& c = flash_launch_config<Geometry>();

    const int ntiles_x     = (tokens + kNcols1 - 1) / kNcols1;
    const int ntiles_z_gqa = (kGroup + kNcols2 - 1) / kNcols2;
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * kKVHeads;
    const int ntiles_KV    = (n_kv + c.nbatch_fa - 1) / c.nbatch_fa;

    const int nblocks = flash_block_count(c, ntiles_dst, ntiles_KV);

    const dim3 block_dim(WARP_SIZE, c.nwarps, 1);
    const dim3 blocks_num(nblocks, 1, 1);

    const std::int32_t nb01 = P::kDKQ * kQHeads  * sizeof(float);
    const std::int32_t nb02 = P::kDKQ            * sizeof(float);
    const std::int32_t nb11 = P::kDKQ * kKVHeads * sizeof(half);
    const std::int32_t nb12 = P::kDKQ            * sizeof(half);
    const std::int32_t nb31 = mask_stride     * sizeof(half);

    const uint3 ne01_fd = init_fastdiv_values(tokens);

    flash_attn_ext_f16<P::kDKQ, P::kDV, kNcols1, kNcols2, false, false>
        <<<blocks_num, block_dim, c.nbytes_shared, stream>>>(
            reinterpret_cast<const char *>(q_f32),
            reinterpret_cast<const char *>(k_f16),
            reinterpret_cast<const char *>(v_f16),
            reinterpret_cast<const char *>(mask),
            nullptr, nullptr, dst, dst_meta,
            scale, 0.0f, 1.0f, 1.0f, /*n_head_log2=*/16u, 0.0f,
            P::kDKQ, ne01_fd, kQHeads, 1, nb01, nb02, 0,
            P::kDKQ, n_kv, kKVHeads, 1, nb11, nb12, 0,
            nb11, nb12, 0,
            tokens, 1, 1,
            nb31, 0, 0);

    if (nblocks % ntiles_dst == 0 && nblocks > ntiles_dst) {
        const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * kKVHeads);
        const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
        const uint3 fd2 = init_fastdiv_values(ntiles_x);

        flash_attn_stream_k_fixup_uniform<P::kDV, kNcols1, kNcols2>
            <<<dim3((unsigned) ntiles_dst, kNcols1, kNcols2), dim3(P::kDV, 1, 1), 0, stream>>>(
                dst, dst_meta, tokens, kQHeads, kKVHeads, nblocks, kGroup,
                nblocks / ntiles_dst, fd0, fd1, fd2);
    } else if (ntiles_dst % nblocks != 0) {
        const int total_work = ntiles_KV * ntiles_dst;

        const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * kKVHeads);
        const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
        const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
        const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

        flash_attn_stream_k_fixup_general<P::kDV, kNcols1, kNcols2>
            <<<dim3((unsigned) nblocks, kNcols1, kNcols2), dim3(P::kDV, 1, 1), 0, stream>>>(
                dst, dst_meta, tokens, kQHeads, kGroup, total_work,
                fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
    }
}

// ---------------------------------------------------------------------------

// Kernels one call enqueues, in launch order: the append (a cached call has none), the gather,
// then per Q block the Q conversion, mask, output clear, flash kernel, an optional stream-k fixup,
// and the output conversion.
template <typename Geometry>
std::uint32_t kernel_nodes_impl(bool append, std::int32_t width, std::int32_t visible_keys,
                                std::int32_t q_block_tokens) {
    using P                    = VoltaFlashParams<Geometry>;
    const FlashLaunchConfig& c = flash_launch_config<Geometry>();
    std::uint32_t nodes        = append ? 2U : 1U;
    const std::int32_t base    = visible_keys - width;
    for (std::int32_t begin = 0; begin < width; begin += q_block_tokens) {
        const std::int32_t tokens = std::min(q_block_tokens, width - begin);
        const int n_kv            = round_up_keys(base + begin + tokens);
        const int ntiles_x        = (tokens + P::kNcols1 - 1) / P::kNcols1;
        const int ntiles_dst =
            ntiles_x * ((P::kGroup + P::kNcols2 - 1) / P::kNcols2) * P::kKVHeads;
        const int ntiles_KV = (n_kv + c.nbatch_fa - 1) / c.nbatch_fa;
        const int nblocks   = flash_block_count(c, ntiles_dst, ntiles_KV);
        nodes += flash_block_needs_fixup(nblocks, ntiles_dst) ? 6U : 5U;
    }
    return nodes;
}

template <typename Geometry>
std::size_t meta_elements_impl(std::int32_t tokens) {
    using P                    = VoltaFlashParams<Geometry>;
    const FlashLaunchConfig& c = flash_launch_config<Geometry>();
    const int ntiles_x         = (tokens + P::kNcols1 - 1) / P::kNcols1;
    const int ntiles_dst = ntiles_x * ((P::kGroup + P::kNcols2 - 1) / P::kNcols2) * P::kKVHeads;
    // Upper bound: the launch never uses more blocks than this. Sized by the occupancy bound, not
    // the queried occupancy, so a workspace planned before the process has a device (the V100
    // plan, one block per SM) still holds the metadata of any launch on one (sm_70: 80 SMs).
    const int max_blocks = c.blocks_per_sm_bound * std::max(c.nsm, 80);
    const int nblocks = std::max(max_blocks, ntiles_dst);
    return static_cast<std::size_t>(nblocks) * P::kNcols * (2 + P::kDV / 2);
}

template <typename Geometry>
void volta_flash_launch_impl(const Tensor& q, const Tensor& k, const Tensor& v,
                             const Tensor& positions, const Tensor& valid_columns,
                             const Tensor& table_rows, float scale,
                             PagedKVBatchLayerView cache, CausalAttentionExecutionEnvelope envelope,
                             std::int32_t q_block_tokens, Tensor& k_gathered, Tensor& v_gathered,
                             Tensor& mask, Tensor& q_f32, Tensor& out_f32, Tensor& dst_meta,
                             Tensor& out, cudaStream_t stream) {
    using P                          = VoltaFlashParams<Geometry>;
    constexpr int kQHeads            = P::kQHeads;
    constexpr int kKVHeads           = P::kKVHeads;
    constexpr int kDim               = P::kHeadDim;
    const std::int32_t width         = q.ne[2];
    const std::int32_t n_kv_total    = static_cast<std::int32_t>(envelope.max_visible_keys);
    const std::int32_t logical_pages = cache.block_tables.ne[0];

    auto* block_tables = static_cast<const std::int32_t*>(cache.block_tables.data);
    auto* rows         = static_cast<const std::int32_t*>(table_rows.data);
    auto* position_ptr = static_cast<const std::int32_t*>(positions.data);
    auto* valid_ptr    = static_cast<const std::int32_t*>(valid_columns.data);

    // Rotated keys (the D256 INT8 family) live in the normalized-Hadamard basis, so Q
    // crosses it too (section 3). k8i4 keys are unrotated, as in the BF16 route.
    const bool rotated_keys = cache.storage == KvCacheStorage::Int8Group64 ||
                              cache.storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
                              cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;

    // 1. Append this call's K/V for the whole width. The cached form (null K) attends over keys
    //    already in the cache.
    const auto append_bf16 = [&] {
        volta_flash_append_kv_kernel<kKVHeads, kDim><<<dim3(width, kKVHeads), kDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            position_ptr, rows, static_cast<__nv_bfloat16*>(cache.k_pages.data),
            static_cast<__nv_bfloat16*>(cache.v_pages.data), block_tables, logical_pages, width,
            valid_ptr);
    };
    if (k.data == nullptr) {
    } else if (cache.storage == KvCacheStorage::Int8KeyInt4Value ||
               cache.storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
               cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value) {
        // The shared append (one kernel), as the prompt and BF16 routes append: the
        // packed D256 codings and k8i4 alike.
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
    } else if constexpr (kDim == kHeadDimD256) {
        if (cache.storage == KvCacheStorage::Int8Group64) {
            constexpr int kWarpsPerBlock = 8;
            const int units              = width * kKVHeads;
            const int blocks             = (units + kWarpsPerBlock - 1) / kWarpsPerBlock;
            volta_flash_append_kv_i8_kernel<kKVHeads><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data), position_ptr, rows,
                static_cast<std::int8_t*>(cache.k_pages.data),
                static_cast<std::int8_t*>(cache.v_pages.data),
                static_cast<half*>(cache.k_scale_pages.data),
                static_cast<half*>(cache.v_scale_pages.data), block_tables, logical_pages, width,
                valid_ptr);
        } else {
            append_bf16();
        }
    } else {
        append_bf16();
    }
    if (k.data != nullptr) { CUDA_CHECK(cudaGetLastError()); }

    // 2. Gather the visible key range paged -> contiguous FP16, once for every
    //    Q-block of this layer.
    const std::int32_t n_kv_alloc = round_up_keys(n_kv_total);
    const auto gather_bf16 = [&] {
        volta_flash_gather_kv_kernel<kKVHeads, kDim>
            <<<dim3(n_kv_alloc, kKVHeads), kDim, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(cache.k_pages.data),
                static_cast<const __nv_bfloat16*>(cache.v_pages.data), block_tables, rows,
                logical_pages, static_cast<half*>(k_gathered.data),
                static_cast<half*>(v_gathered.data), n_kv_total, n_kv_alloc);
    };
    if constexpr (kDim == kHeadDimD256) {
        if (cache.storage == KvCacheStorage::Int8Group64) {
            volta_flash_gather_kv_i8_kernel<kKVHeads>
                <<<dim3(n_kv_alloc, kKVHeads), kDim, 0, stream>>>(
                    static_cast<const std::int8_t*>(cache.k_pages.data),
                    static_cast<const std::int8_t*>(cache.v_pages.data),
                    static_cast<const half*>(cache.k_scale_pages.data),
                    static_cast<const half*>(cache.v_scale_pages.data), block_tables, rows,
                    logical_pages, static_cast<half*>(k_gathered.data),
                    static_cast<half*>(v_gathered.data), n_kv_total, n_kv_alloc);
        } else if (rotated_keys) {
            const auto gather = [&]<bool PackedKeys>() {
                volta_flash_gather_kv_packed_kernel<kKVHeads, PackedKeys>
                    <<<dim3(n_kv_alloc, kKVHeads), kDim, 0, stream>>>(
                        static_cast<const std::uint8_t*>(cache.k_pages.data),
                        static_cast<const std::uint8_t*>(cache.v_pages.data),
                        static_cast<const half*>(cache.k_scale_pages.data),
                        static_cast<const half*>(cache.v_scale_pages.data), block_tables, rows,
                        logical_pages, static_cast<half*>(k_gathered.data),
                        static_cast<half*>(v_gathered.data), n_kv_total, n_kv_alloc);
            };
            if (cache.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value) {
                gather.template operator()<true>();
            } else {
                gather.template operator()<false>();
            }
        } else {
            gather_bf16();
        }
    } else {
        if (cache.storage == KvCacheStorage::Int8KeyInt4Value) {
            volta_flash_gather_kv_k8i4_kernel<kKVHeads, kDim>
                <<<dim3(n_kv_alloc, kKVHeads), kDim, 0, stream>>>(
                    static_cast<const std::int8_t*>(cache.k_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_pages.data),
                    static_cast<const half*>(cache.k_scale_pages.data),
                    static_cast<const half*>(cache.v_scale_pages.data), block_tables, rows,
                    logical_pages, static_cast<half*>(k_gathered.data),
                    static_cast<half*>(v_gathered.data), n_kv_total, n_kv_alloc);
        } else {
            gather_bf16();
        }
    }
    CUDA_CHECK(cudaGetLastError());

    // 3. Q-blocks. Bounding the block bounds mask memory, and lets earlier blocks
    //    attend over a shorter key range than later ones. That bound assumes the last column
    //    sees n_kv_total keys, which holds for an unmasked call (the validator requires
    //    max_visible_keys >= width of one). A masked call's valid columns end earlier, so they can
    //    see more keys than their block's bound, and with max_visible_keys < width the bound goes
    //    negative: every block of a masked call attends over the whole gathered range instead
    //    (n_kv_alloc, what the gather and mask buffers are sized for), and the position mask
    //    limits each row as before. The same workspace either way. kernel_nodes_impl counts an
    //    unmasked call: graph profiles record only verify and draft widths (at most 16 columns),
    //    below kVoltaFlashMinimumWidth.
    const std::int32_t base = n_kv_total - width;
    const bool masked       = valid_ptr != nullptr;
    for (std::int32_t begin = 0; begin < width; begin += q_block_tokens) {
        const std::int32_t tokens = std::min(q_block_tokens, width - begin);
        const std::int32_t n_kv   = masked ? n_kv_alloc : round_up_keys(base + begin + tokens);
        const std::int32_t rows_padded =
            ((tokens + kVoltaFlashMaskRowPad - 1) / kVoltaFlashMaskRowPad) * kVoltaFlashMaskRowPad;

        const std::int64_t q_count = static_cast<std::int64_t>(tokens) * kQHeads * kDim;

        constexpr int kConvertThreads = 256;
        const int convert_blocks =
            static_cast<int>((q_count + kConvertThreads - 1) / kConvertThreads);

        const auto* q_begin = static_cast<const __nv_bfloat16*>(q.data) +
                              static_cast<std::int64_t>(begin) * kQHeads * kDim;
        if (rotated_keys) {
            const int rows = tokens * kQHeads;
            volta_flash_convert_q_i8_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(
                q_begin, static_cast<float*>(q_f32.data), rows);
        } else {
            volta_flash_convert_q_kernel<<<convert_blocks, kConvertThreads, 0, stream>>>(
                q_begin, static_cast<float*>(q_f32.data), q_count);
        }

        // The mask extent is the padded key count, so every key the kernel can touch
        // has a defined mask entry; keys past a row's causal limit -- padding included
        // -- get -inf from the same comparison.
        volta_flash_build_mask_kernel<<<rows_padded, 256, 0, stream>>>(
            position_ptr, begin, tokens, static_cast<half*>(mask.data), n_kv, n_kv);

        cudaMemsetAsync(out_f32.data, 0, static_cast<std::size_t>(q_count) * sizeof(float), stream);

        launch_flash_block<Geometry>(static_cast<const float*>(q_f32.data),
                           static_cast<const half*>(k_gathered.data),
                           static_cast<const half*>(v_gathered.data),
                           static_cast<const half*>(mask.data),
                           static_cast<float*>(out_f32.data),
                           static_cast<float2*>(dst_meta.data), tokens, n_kv, n_kv, scale, stream);

        const auto convert_out = [&]<bool RotatedValues>() {
            volta_flash_convert_out_kernel<RotatedValues>
                <<<convert_blocks, kConvertThreads, 0, stream>>>(
                    static_cast<const float*>(out_f32.data),
                    static_cast<__nv_bfloat16*>(out.data) +
                        static_cast<std::int64_t>(begin) * kQHeads * kDim,
                    q_count, valid_ptr, begin, kQHeads * kDim);
        };
        if (cache.storage == KvCacheStorage::Int8KeyInt4Value) {
            convert_out.template operator()<true>();
        } else {
            convert_out.template operator()<false>();
        }
    }
}

} // namespace

// The registered geometries differ in tiling (and, for D128, head dimension); all are
// instantiated so the route can serve 27B (24q/4kv), 35B-A3B (16q/2kv) and the
// [128,32,2] profile from one launcher. Query-head count identifies the geometry:
// the causal validator admits no other geometry with these counts.
std::size_t causal_attention_volta_flash_meta_elements(std::int32_t q_heads, std::int32_t tokens) {
    if (q_heads == CausalD256H24Kv4::QHeads) { return meta_elements_impl<CausalD256H24Kv4>(tokens); }
    if (q_heads == CausalD256H16Kv2::QHeads) { return meta_elements_impl<CausalD256H16Kv2>(tokens); }
    if (q_heads == CausalD128H32Kv2::QHeads) { return meta_elements_impl<CausalD128H32Kv2>(tokens); }
    throw std::invalid_argument("gqa_attention volta flash: unsupported Q head geometry");
}

std::uint32_t causal_attention_volta_flash_kernel_nodes(std::int32_t q_heads, bool append,
                                                       std::int32_t width,
                                                       std::int32_t visible_keys) {
    if (q_heads == CausalD256H24Kv4::QHeads) {
        return kernel_nodes_impl<CausalD256H24Kv4>(append, width, visible_keys,
                                                   kVoltaFlashQBlockTokens);
    }
    if (q_heads == CausalD256H16Kv2::QHeads) {
        return kernel_nodes_impl<CausalD256H16Kv2>(append, width, visible_keys,
                                                   kVoltaFlashQBlockTokens);
    }
    if (q_heads == CausalD128H32Kv2::QHeads) {
        return kernel_nodes_impl<CausalD128H32Kv2>(append, width, visible_keys,
                                                   kVoltaFlashQBlockTokens);
    }
    throw std::invalid_argument("gqa_attention volta flash: unsupported Q head geometry");
}

void causal_attention_volta_flash_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                      const Tensor& positions, const Tensor& valid_columns,
                                      const Tensor& table_rows,
                                      float scale, PagedKVBatchLayerView cache,
                                      CausalAttentionExecutionEnvelope envelope, std::int32_t q_block_tokens,
                                      Tensor& k_gathered, Tensor& v_gathered, Tensor& mask,
                                      Tensor& q_f32, Tensor& out_f32, Tensor& dst_meta, Tensor& out,
                                      cudaStream_t stream) {
    if (q.ne[1] == CausalD256H24Kv4::QHeads) {
        volta_flash_launch_impl<CausalD256H24Kv4>(q, k, v, positions, valid_columns, table_rows, scale, cache,
                                               envelope, q_block_tokens, k_gathered, v_gathered,
                                               mask, q_f32, out_f32, dst_meta, out, stream);
        return;
    }
    if (q.ne[1] == CausalD256H16Kv2::QHeads) {
        volta_flash_launch_impl<CausalD256H16Kv2>(q, k, v, positions, valid_columns, table_rows, scale, cache,
                                               envelope, q_block_tokens, k_gathered, v_gathered,
                                               mask, q_f32, out_f32, dst_meta, out, stream);
        return;
    }
    if (q.ne[0] == CausalD128H32Kv2::kHeadDim && q.ne[1] == CausalD128H32Kv2::QHeads) {
        volta_flash_launch_impl<CausalD128H32Kv2>(q, k, v, positions, valid_columns, table_rows, scale, cache,
                                               envelope, q_block_tokens, k_gathered, v_gathered,
                                               mask, q_f32, out_f32, dst_meta, out, stream);
        return;
    }
    throw std::invalid_argument("gqa_attention volta flash: unsupported Q head geometry");
}

} // namespace ninfer::ops::detail
