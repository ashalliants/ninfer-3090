#pragma once

// ninfer::ops::detail - private launch prototypes for causal_softmax_attention policies.

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/softmax_attention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

// Bf16 is never dispatched through the switch below in production -- causal_softmax_attention
// special-cases KvCacheStorage::BFloat16 before ever calling causal_attention_resolve_route, and
// routes it through Bf16KvCausalPlan (bf16/plan.h) instead. It exists as a route value (rather
// than the resolver throwing for that storage) purely so callers that enumerate every
// KvCacheStorage to classify routes -- e.g. the MTP graph-profile topology-class test -- get a
// real, distinct answer instead of an exception.
enum class CausalAttentionRoute { SmallT, ChunkedSmallT, Prompt, Bf16 };

struct CausalSmallTInvocation {
    const Tensor* valid_columns = nullptr;
    const Tensor* table_rows    = nullptr;
    const Tensor* ancestor_masks = nullptr; // a draft tree's (causal_tree_small_t)
    std::int32_t full_width     = 0;
    std::int32_t column_begin   = 0;
    std::int32_t width          = 0;
    std::int32_t batch_size     = 1;
    // The executing device's SM count: the multi-row INT8-family split policy sizes its grid to
    // the device's waves (causal_attention_split_capacity).
    std::int32_t multiprocessor_count = 0;
};

std::int32_t causal_attention_split_capacity(std::int32_t q_heads, std::int32_t tokens,
                                             KvCacheStorage cache_storage,
                                             CausalAttentionExecutionEnvelope envelope,
                                             std::int32_t batch_size,
                                             std::int32_t multiprocessor_count);

// sm_70 small-T attention on the FP16 tensor cores (small_t_i8_hmma.cuh): a 27B-geometry (24
// query heads) call of 1..8 columns over the INT8 G64 cache runs as one launch of that kernel
// instead of the CUDA-core path (two-token chunks past two columns). The kernel has a higher fixed
// cost per CTA, so the narrow widths take it only from the key counts where it measured faster
// on a V100 (op bench, cold L2, 2026-11-24, tensor cores vs CUDA cores in us): T=1 from 20,480
// keys (16K: 142 vs 141; 24K: 216 vs 251; 64K: 486 vs 782; 160K: 1,146 vs 1,909; the CUDA-core
// kernel's split tiers happen to fit 40,960 keys, 325 vs 313 there), T=2 from 6,144 (4K: 80 vs
// 77; 6K: 89 vs 92; 160K: 1,146 vs 2,720), and T=3..4 (two CUDA-core chunks) from 1,024. In the
// served model a T=4 call at a few hundred keys took 74 us against the two chunks' 60 (nsys,
// 300-token code reply; the op bench has them within 3 us there), and at 1K the op bench has 53
// vs 69. T=5..8 (three or four chunks) take it at every key count (256 keys, T=8: 55 vs 102). On
// by default in sm_70 builds; NINFER_SM70_VERIFY_ATTN_HMMA=0 restores the previous routes (read
// once). Always false in other builds. `keys` is the envelope's maximum visible keys.
inline constexpr std::int32_t kVoltaVerifyHmmaOneTokenKeys = 20480;
inline constexpr std::int32_t kVoltaVerifyHmmaTwoTokenKeys = 6144;
inline constexpr std::int32_t kVoltaVerifyHmmaTwoChunkKeys = 1024;
// Its split capacity per KV head: one wave of one CTA per SM on an 80-SM V100 (4 KV heads).
inline constexpr std::int32_t kVoltaVerifyHmmaSplits = 20;
// KV heads of CausalD256H24Kv4, the geometry the wave caps below are sized for.
inline constexpr std::int32_t kVoltaWaveCapKvHeads = 4;
// One wave of one CTA per SM on a card with `sms` SMs (17 on a 68-SM CMP 100-210, 20 on an
// 80-SM V100). Falls back to kVoltaVerifyHmmaSplits when the SM count is unknown.
inline std::int32_t sm70_hmma_splits_for_sm_count(std::int32_t sms) noexcept {
    return sms >= kVoltaWaveCapKvHeads ? sms / kVoltaWaveCapKvHeads : kVoltaVerifyHmmaSplits;
}
// One wave of two CTAs per SM (34 on 68 SMs, 40 on 80), the one-sequence CUDA-core cap.
inline std::int32_t sm70_one_sequence_wave_splits(std::int32_t sms) noexcept {
    return sms > 0 ? std::max(4, (2 * sms) / kVoltaWaveCapKvHeads) : 2 * kVoltaVerifyHmmaSplits;
}
bool causal_sm70_verify_hmma_enabled() noexcept;
bool causal_sm70_verify_hmma(std::int32_t q_heads, std::int32_t width, KvCacheStorage storage,
                             std::uint32_t keys) noexcept;

// Whether a small-T call runs the rk4v4 long-window partial kernel (small_t_rk4.cuh): the 27B
// geometry over an rk4v4 cache, for envelopes reaching past kCausalRk4LongWindowKeys keys.
inline constexpr std::uint32_t kCausalRk4LongWindowKeys = 2054;
bool causal_rk4_long_window(std::int32_t q_heads, KvCacheStorage storage,
                            std::uint32_t keys) noexcept;

// Whether the small-T route has draft-tree masks for this call: the 27B's rk4v4 cache at 4 to 8
// columns. An envelope with `tree` set always takes that route.
bool causal_tree_small_t(std::int32_t q_heads, std::int32_t width, KvCacheStorage storage) noexcept;

CausalAttentionRoute causal_attention_resolve_route(std::int32_t q_heads, std::int32_t width,
                                                    std::int32_t batch_size, KvCacheStorage storage,
                                                    CausalAttentionExecutionEnvelope envelope);

const char* causal_attention_route_name(CausalAttentionRoute route);

void causal_attention_small_t_launch(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
    const Tensor& valid_columns, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    CausalAttentionExecutionEnvelope envelope, std::int32_t column_begin, std::int32_t width,
    std::int32_t multiprocessor_count, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream, const Tensor& ancestor_masks = {});

void causal_attention_cached_small_t_launch(const Tensor& q, const Tensor& positions, float scale,
                                            const PagedKVLayerView& cache,
                                            CausalAttentionExecutionEnvelope envelope,
                                            std::int32_t multiprocessor_count,
                                            Tensor& partial_acc, Tensor& partial_m,
                                            Tensor& partial_l, Tensor& out, cudaStream_t stream);

// Resident CTAs per SM of the multi-row 27B fp8 small-T partial kernel for `tokens` columns,
// queried once per device: the multi-row split policy fills whole waves of them.
std::int32_t causal_attention_small_t_fp8_ctas_per_sm(std::int32_t tokens);

void causal_attention_small_t_fp8_launch(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
    const Tensor& valid_columns, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    CausalAttentionExecutionEnvelope envelope, std::int32_t column_begin, std::int32_t width,
    std::int32_t multiprocessor_count, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream);

void causal_attention_cached_small_t_fp8_launch(const Tensor& q, const Tensor& positions,
                                                float scale, const PagedKVLayerView& cache,
                                                CausalAttentionExecutionEnvelope envelope,
                                                Tensor& partial_acc, Tensor& partial_m,
                                                Tensor& partial_l, Tensor& out,
                                                cudaStream_t stream);

// Resident CTAs per SM of the multi-row 27B nvfp4 small-T partial kernel for `tokens` columns,
// queried once per device: the multi-row split policy fills whole waves of them.
std::int32_t causal_attention_small_t_nvfp4_ctas_per_sm(std::int32_t tokens);

void causal_attention_small_t_nvfp4_launch(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
    const Tensor& valid_columns, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    CausalAttentionExecutionEnvelope envelope, std::int32_t column_begin, std::int32_t width,
    std::int32_t multiprocessor_count, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream);

void causal_attention_cached_small_t_nvfp4_launch(const Tensor& q, const Tensor& positions,
                                                  float scale, const PagedKVLayerView& cache,
                                                  CausalAttentionExecutionEnvelope envelope,
                                                  Tensor& partial_acc, Tensor& partial_m,
                                                  Tensor& partial_l, Tensor& out,
                                                  cudaStream_t stream);

// Resident CTAs per SM of the multi-row 27B k8v4 small-T partial kernel for `tokens` columns,
// queried once per device: the multi-row split policy fills whole waves of them.
std::int32_t causal_attention_small_t_k8v4_ctas_per_sm(std::int32_t tokens);

void causal_attention_small_t_k8v4_launch(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
    const Tensor& valid_columns, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    CausalAttentionExecutionEnvelope envelope, std::int32_t column_begin, std::int32_t width,
    std::int32_t multiprocessor_count, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream);

void causal_attention_cached_small_t_k8v4_launch(const Tensor& q, const Tensor& positions,
                                                 float scale, const PagedKVLayerView& cache,
                                                 CausalAttentionExecutionEnvelope envelope,
                                                 Tensor& partial_acc, Tensor& partial_m,
                                                 Tensor& partial_l, Tensor& out,
                                                 cudaStream_t stream);

// The INT8 cache family (INT8-G64, rk8v4, rk4v4) runs the FA2-style kernel (prompt_i8_fa2.cuh),
// whose launch plan reads the envelope and SM count and whose key splits suballocate their
// partials from `workspace`; every other launch ignores those three arguments.
void causal_attention_prompt_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const Tensor& positions, const Tensor& valid_columns,
                                    const Tensor& table_rows, float scale,
                                    PagedKVBatchLayerView cache,
                                    CausalAttentionExecutionEnvelope envelope,
                                    WorkspaceArena& workspace, std::int32_t multiprocessor_count,
                                    Tensor& out, cudaStream_t stream);

void causal_attention_prompt_attention_launch(const Tensor& q, const Tensor& positions, float scale,
                                              const PagedKVLayerView& cache,
                                              CausalAttentionExecutionEnvelope envelope,
                                              WorkspaceArena& workspace,
                                              std::int32_t multiprocessor_count, Tensor& out,
                                              cudaStream_t stream);

void causal_attention_prompt_i8_fa2_attention_launch(const Tensor& q, const Tensor& positions,
                                                     float scale, const PagedKVLayerView& cache,
                                                     CausalAttentionExecutionEnvelope envelope,
                                                     WorkspaceArena& workspace,
                                                     std::int32_t multiprocessor_count, Tensor& out,
                                                     cudaStream_t stream);

void causal_attention_prompt_i8_fa2_batch_attention_launch(
    const Tensor& q, const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
    float scale, const PagedKVBatchLayerView& cache, CausalAttentionExecutionEnvelope envelope,
    WorkspaceArena& workspace, std::int32_t multiprocessor_count, Tensor& out, cudaStream_t stream);

// D128 k8i4 ([128,32,2], Muse Glimmer 1.5) wide-prompt (W > 256) FA2 prompt route: one unsplit
// 128-row CTA per query head, in-kernel inverse Hadamard on the output, no split workspace.
void causal_attention_prompt_k8i4_d128_attention_launch(
    const Tensor& q, const Tensor& positions, float scale, const PagedKVLayerView& cache,
    std::int32_t sliding_window, Tensor& out, cudaStream_t stream);

void causal_attention_prompt_k8i4_d128_batch_attention_launch(
    const Tensor& q, const Tensor& positions, const Tensor& valid_columns, const Tensor& table_rows,
    float scale, const PagedKVBatchLayerView& cache, std::int32_t sliding_window, Tensor& out,
    cudaStream_t stream);

void causal_attention_prompt_fp8_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                        const Tensor& positions, const Tensor& valid_columns,
                                        const Tensor& table_rows, float scale,
                                        PagedKVBatchLayerView cache, Tensor& out,
                                        cudaStream_t stream);

void causal_attention_prompt_fp8_attention_launch(const Tensor& q, const Tensor& positions,
                                                  float scale, const PagedKVLayerView& cache,
                                                  Tensor& out, cudaStream_t stream);

void causal_attention_prompt_nvfp4_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                          const Tensor& positions, const Tensor& valid_columns,
                                          const Tensor& table_rows, float scale,
                                          PagedKVBatchLayerView cache, Tensor& out,
                                          cudaStream_t stream);

void causal_attention_prompt_nvfp4_attention_launch(const Tensor& q, const Tensor& positions,
                                                    float scale, const PagedKVLayerView& cache,
                                                    Tensor& out, cudaStream_t stream);

void causal_attention_prompt_k8v4_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                         const Tensor& positions, const Tensor& valid_columns,
                                         const Tensor& table_rows, float scale,
                                         PagedKVBatchLayerView cache, Tensor& out,
                                         cudaStream_t stream);

void causal_attention_prompt_k8v4_attention_launch(const Tensor& q, const Tensor& positions,
                                                   float scale, const PagedKVLayerView& cache,
                                                   Tensor& out, cudaStream_t stream);

// The Volta prompt route (card_profile.h, causal_attention_fp16_flash; defined in sm_70 builds only): the vendored llama.cpp FP16 MMA flash-attention kernel
// (third_party/llama_cpp_fattn) over K/V gathered from the paged cache into contiguous FP16 once per
// layer, Q in blocks of kVoltaFlashQBlockTokens (ops/launcher/gqa_attention_volta_flash.cu,
// adapted from geoffwatts/ninfer-v100).
//
// It takes every single-sequence call wider than the verify widths (16): below 64 columns the INT8
// prompt kernel launches no key split, so one CTA per row tile walks every key on emulated mma.
// Qwen3.8-27B geometry on a V100, us (INT8 kernel at W = 17..63 / flash at W = 64):
//   keys      0      256    1K     4K      16K      37K
//   INT8    203-220  711-729 2.05-2.25K 7.5K 29.5K  66.3-66.7K
//   flash   110      132    166    338     990      2105
// so there is no crossover to keep: a 40-token follow-up over 37K keys spent 68 ms per layer there.
inline constexpr std::int32_t kVoltaFlashQBlockTokens = 1024;
inline constexpr std::int32_t kVoltaFlashMinimumWidth = 17;
inline constexpr std::int32_t kVoltaFlashMaskRowPad   = 64;
inline constexpr std::int32_t kVoltaFlashKeyPad       = 256;

std::size_t causal_attention_volta_flash_meta_elements(std::int32_t q_heads, std::int32_t tokens);

// Kernels one flash call enqueues (append: the growing-cache form, which appends K/V first).
std::uint32_t causal_attention_volta_flash_kernel_nodes(std::int32_t q_heads, bool append,
                                                       std::int32_t width,
                                                       std::int32_t visible_keys);

void causal_attention_volta_flash_launch(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
    const Tensor& valid_columns, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    CausalAttentionExecutionEnvelope envelope, std::int32_t q_block_tokens, Tensor& k_gathered,
    Tensor& v_gathered, Tensor& mask, Tensor& q_f32, Tensor& out_f32, Tensor& dst_meta, Tensor& out,
    cudaStream_t stream);

} // namespace ninfer::ops::detail
