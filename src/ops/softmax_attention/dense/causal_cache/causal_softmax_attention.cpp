// ninfer::ops - causal cached Softmax Attention validation and finite route dispatch.
#include "ninfer/ops/softmax_attention.h"

#include "core/layout.h"
#include "core/paged_kv_storage.h"
#include "ninfer/card_profile.h"
#include "ninfer/kv_format.h"
#include "ops/softmax_attention/common/causal_key_domain.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/launch.h"
#include "ops/kv_cache/append/launch.h"
#if defined(NINFER_SM8X_COMPAT)
// sm_80/86/89: every quantized storage (the INT8 family -- INT8-G64, rk8v4, rk4v4 -- plus FP8,
// NVFP4 and K8V4) runs this fork's small-T / chunked small-T / prompt routes, which were swept on
// the RTX 3090. Upstream's per-format fp8/, int8/, nvfp4/ and k8v4/ directories target sm_120a
// (block-scaled FP8/FP4 MMA, TMA, mbarrier) and do not know the rk8v4/rk4v4 codings, so they are
// kept in the tree but neither compiled nor routed to on these architectures.
#include "ops/softmax_attention/dense/causal_cache/launch.h"
#include "ops/softmax_attention/dense/causal_cache/prompt_i8_fa2_plan.h"
#else
#include "ops/softmax_attention/dense/causal_cache/fp8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/launch.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/launch.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/plan.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/launch.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHeadDim             = 256;
constexpr float kExpectedScale              = 0.0625f;
constexpr std::int32_t kMaximumVerifyTokens = 16;
constexpr std::int32_t kMaximumBatchSize    = 8;
// One-column plain decode takes up to kMaximumConcurrency rows: each row is its own grid.z slice and
// split-K partials scale with B, so the bound is a domain, not a tile.
constexpr std::int32_t kMaximumPlainBatchSize = 16;

constexpr std::int32_t maximum_batch(std::int32_t max_width) {
    return max_width == 1 ? kMaximumPlainBatchSize : kMaximumBatchSize;
}

// [128,32,2] (Muse Glimmer 1.5): BFloat16 or k8i4 cache, caller-supplied scale, optional sliding
// window. The D256 profiles keep scale = 1/sqrt(256) and global attention.
constexpr std::int32_t kD128HeadDim = 128;

bool d128_profile(AttentionHeadGeometry geometry) {
    return geometry.head_dim == kD128HeadDim && geometry.query_heads == 32 &&
           geometry.kv_heads == 2;
}

#if defined(NINFER_SM8X_COMPAT)
// Whether a call runs the k8i4 prompt kernel: the append entry, the cached entry and the launch shape all ask here.
// Not on a card whose prompt kernels avoid mma.sync (the V100, flash route enabled or not): it is emulated there.
bool takes_k8i4_prompt(AttentionHeadGeometry geometry, KvCacheStorage storage, std::int32_t width,
                       std::int32_t batch_size) {
    return !kCardProfile.causal_attention_fp16_flash && d128_profile(geometry) &&
           storage == KvCacheStorage::Int8KeyInt4Value && width > 256 && batch_size == 1;
}
#endif

void require_causal_geometry(AttentionHeadGeometry geometry, const char* op) {
    const bool d256 =
        geometry.head_dim == kHeadDim && ((geometry.query_heads == 24 && geometry.kv_heads == 4) ||
                                          (geometry.query_heads == 16 && geometry.kv_heads == 2));
    if (!valid_attention_head_geometry(geometry) || !(d256 || d128_profile(geometry))) {
        throw std::invalid_argument(std::string(op) + ": unsupported head geometry");
    }
}

void require_profile_storage(AttentionHeadGeometry geometry, KvCacheStorage storage,
                             const char* op) {
    if (d128_profile(geometry) && storage != KvCacheStorage::BFloat16 &&
        storage != KvCacheStorage::Int8KeyInt4Value) {
        throw std::invalid_argument(std::string(op) +
                                    ": the [128,32,2] profile supports only the BFloat16 and k8i4 KV caches");
    }
}

void require_scale(AttentionHeadGeometry geometry, float scale, const char* op) {
    if (d128_profile(geometry)) {
        if (!std::isfinite(scale) || !(scale > 0.0f)) {
            throw std::invalid_argument(std::string(op) + ": scale must be finite and positive");
        }
        return;
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
}

void require_window(AttentionHeadGeometry geometry, CausalAttentionWindow window, const char* op) {
    if (window.keys == 0) return;
    if (!d128_profile(geometry)) {
        throw std::invalid_argument(std::string(op) +
                                    ": a sliding window is registered only for [128,32,2]");
    }
    if (window.keys > detail::causal_attention_key_domain(kD128HeadDim)) {
        throw std::invalid_argument(std::string(op) + ": sliding window exceeds the key domain");
    }
}

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

std::uint32_t validate_cache(const PagedKVLayerView& cache, std::int32_t head_dim,
                             std::int32_t kv_heads, const char* op) {
    PagedKVStorageLayout layout{};
    try {
        layout = paged_kv_storage_layout(cache.storage, head_dim);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }
    if (cache.num_kv_heads != kv_heads || cache.head_dim != head_dim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_table.ne[0];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    if (cache.k_pages.dtype != layout.key.data_dtype ||
        cache.v_pages.dtype != layout.value.data_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache data dtype");
    }
    require_shape(cache.k_pages, layout.key.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k pages");
    require_shape(cache.v_pages, layout.value.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_table.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block table must be I32");
    }
    require_shape(cache.block_table, logical_pages, 1, 1, 1, op, "block table");
    require_contiguous_nonnull(cache.block_table, op, "block table");

    const auto validate_scale = [&](const Tensor& tensor, const PagedKVVectorLayout& vector,
                                    const char* name) {
        if (!vector.has_scale()) {
            if (tensor.data != nullptr) {
                throw std::invalid_argument(std::string(op) +
                                            ": unscaled KV cache must not have scales");
            }
            return;
        }
        if (tensor.dtype != vector.scale_dtype) {
            throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
        }
        require_shape(tensor, vector.scale_leading_extent, kPagedKVPageSize, kv_heads,
                      physical_pages, op, name);
        require_contiguous_nonnull(tensor, op, name);
    };
    validate_scale(cache.k_scale_pages, layout.key, "cache k scale pages");
    validate_scale(cache.v_scale_pages, layout.value, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

std::uint32_t validate_batch_cache(const PagedKVBatchLayerView& cache, std::int32_t head_dim,
                                   std::int32_t kv_heads, const char* op) {
    PagedKVStorageLayout layout{};
    try {
        layout = paged_kv_storage_layout(cache.storage, head_dim);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }
    if (cache.num_kv_heads != kv_heads || cache.head_dim != head_dim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_tables.ne[0];
    const std::int32_t table_rows     = cache.block_tables.ne[1];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 || table_rows <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    if (cache.k_pages.dtype != layout.key.data_dtype ||
        cache.v_pages.dtype != layout.value.data_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache data dtype");
    }
    require_shape(cache.k_pages, layout.key.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k pages");
    require_shape(cache.v_pages, layout.value.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_tables.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block tables must be I32");
    }
    require_shape(cache.block_tables, logical_pages, table_rows, 1, 1, op, "block tables");
    require_contiguous_nonnull(cache.block_tables, op, "block tables");

    const auto validate_scale = [&](const Tensor& tensor, const PagedKVVectorLayout& vector,
                                    const char* name) {
        if (!vector.has_scale()) {
            if (tensor.data != nullptr) {
                throw std::invalid_argument(std::string(op) +
                                            ": unscaled KV cache must not have scales");
            }
            return;
        }
        if (tensor.dtype != vector.scale_dtype) {
            throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
        }
        require_shape(tensor, vector.scale_leading_extent, kPagedKVPageSize, kv_heads,
                      physical_pages, op, name);
        require_contiguous_nonnull(tensor, op, name);
    };
    validate_scale(cache.k_scale_pages, layout.key, "cache k scale pages");
    validate_scale(cache.v_scale_pages, layout.value, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

bool supported_cache_storage(AttentionHeadGeometry geometry, KvCacheStorage storage) {
    if (d128_profile(geometry))
        return storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Int8KeyInt4Value;
    try {
        (void)paged_kv_storage_layout(storage, kHeadDim);
    } catch (const std::invalid_argument&) { return false; }
    return true;
}

void validate_envelope(CausalAttentionExecutionEnvelope envelope, const PagedKVLayerView& cache,
                       std::int32_t head_dim, std::int32_t tokens, const char* op) {
    const std::uint32_t capacity = validate_cache(cache, head_dim, cache.num_kv_heads, op);
    if (envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > detail::causal_attention_key_domain(head_dim) ||
        envelope.max_visible_keys > capacity) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope");
    }
    if (envelope.max_visible_keys < static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument(std::string(op) + ": execution envelope is shorter than T");
    }
}

void validate_attention_tensors(const Tensor& q, const Tensor& positions, const Tensor& out,
                                AttentionHeadGeometry geometry, const PagedKVLayerView& cache,
                                CausalAttentionExecutionEnvelope envelope, float scale,
                                CausalAttentionWindow window, const char* op) {
    require_causal_geometry(geometry, op);
    require_profile_storage(geometry, cache.storage, op);
    require_window(geometry, window, op);
    require_scale(geometry, scale, op);
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": positions must be I32");
    }
    const std::int32_t head_dim = geometry.head_dim;
    const std::int32_t q_heads  = geometry.query_heads;
    const std::int32_t kv_heads = geometry.kv_heads;
    const std::int32_t tokens   = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_shape(q, head_dim, q_heads, tokens, 1, op, "q");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_shape(out, head_dim, q_heads, tokens, 1, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    validate_envelope(envelope, cache, head_dim, tokens, op);
}

void validate_batched_attention_tensors(const Tensor& q, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& kv_table_rows,
                                        const Tensor& out, const PagedKVBatchLayerView& cache,
                                        AttentionHeadGeometry geometry,
                                        CausalAttentionExecutionEnvelope envelope, float scale,
                                        CausalAttentionWindow window, const char* op) {
    require_causal_geometry(geometry, op);
    require_profile_storage(geometry, cache.storage, op);
    require_window(geometry, window, op);
    require_scale(geometry, scale, op);
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || kv_table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument(std::string(op) + ": batch metadata must be I32");
    }
    const std::int32_t head_dim = geometry.head_dim;
    const std::int32_t q_heads  = geometry.query_heads;
    const std::int32_t kv_heads = geometry.kv_heads;
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    if (width <= 0 || batch <= 0 || batch > maximum_batch(width) ||
        (batch > 1 && width > kMaximumVerifyTokens)) {
        throw std::invalid_argument(std::string(op) + ": unsupported B/W domain");
    }
    require_shape(q, head_dim, q_heads, width, batch, op, "q");
    require_shape(positions, width, batch, 1, 1, op, "positions");
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns"); }
    require_shape(kv_table_rows, batch, 1, 1, 1, op, "KV table rows");
    require_shape(out, head_dim, q_heads, width, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    if (masked) { require_contiguous_nonnull(valid_columns, op, "valid columns"); }
    require_contiguous_nonnull(kv_table_rows, op, "KV table rows");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    const std::uint32_t capacity = validate_batch_cache(cache, head_dim, kv_heads, op);
    if (cache.block_tables.ne[1] < batch || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > detail::causal_attention_key_domain(head_dim) ||
        envelope.max_visible_keys > capacity ||
        (!masked && envelope.max_visible_keys < static_cast<std::uint32_t>(width))) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope or table");
    }
}

#if defined(NINFER_SM8X_COMPAT)
// The FP8, NVFP4 and K8V4 prompt kernels keep their H16 verify cutoffs.
constexpr std::uint32_t kTwoChunkPromptVisibleKeys   = 512;
constexpr std::uint32_t kThreeChunkPromptVisibleKeys = 1024;

// A single-row INT8-family verify-width launch (W 6-16) takes the FA2 prompt kernel while its
// visible-key maximum is at most this, and small-T above it. Indexed by W - 6; rk4v4 has its own
// row, INT8-G64 and rk8v4 share one. Measured on the RTX 3090 (2026-10-10, ninfer_causal_softmax_
// attention_bench, eager, cold, fragmented, three passes, cell pass-to-pass median 1.3 %) by
// forcing the prompt route, small-T and every chunk width at W 6-32 over 0-4K cached keys, both
// geometries and all three codings: each limit is the last key count from which the prompt kernel
// stays at least as fast as the fastest small-T alternative. rk4v4's Lloyd-Max key expansion makes
// its prompt launch dearer, so it hands over sooner. On the 35B, 13-16 columns win on the prompt
// kernel again over about 1.4K-2K keys, where small-T's six-column launches need two waves; the
// limit stays at the first crossover so the route changes once. Widths of 17 and more prompt at
// these key counts (fastest in every swept cell; rk4v4 chunks them on long contexts, see
// rk4v4_chunked_prompt_width); widths of at most 5 never do.
constexpr std::array<std::uint32_t, 11> kH24PromptKeysRk4v4{0,   128, 128, 288, 320, 448,
                                                            448, 512, 576, 704, 704};
constexpr std::array<std::uint32_t, 11> kH24PromptKeysInt8{96,  160, 160, 512, 512, 576,
                                                           576, 704, 768, 832, 832};
constexpr std::array<std::uint32_t, 11> kH16PromptKeysRk4v4{0,   288, 288, 352, 416,  512,
                                                            576, 832, 832, 1024, 1024};
constexpr std::array<std::uint32_t, 11> kH16PromptKeysInt8{128, 512,  512,  512,  512, 640,
                                                           704, 1056, 1056, 1056, 1056};

// Whether a verify-width launch may take the FA2 prompt kernel at the key counts above. On Volta that kernel's
// mma.sync is emulated, so the 16-head geometry (Qwen3.6-35B-A3B) keeps the small-T routes below at
// every key count (the limits above are the 3090's): DFlash K7 (W = 8) at ~340 keys spent 3.67 ms
// a round in the prompt kernel, and the rounds of W = 7-8 got 8-10% shorter without it. The 24-head
// geometry (Qwen3.8-27B) measured neutral either way and keeps its limits.
// NINFER_SM70_VERIFY_PROMPT_ATTN=1 restores the prompt route there.
bool verify_prompt_attention(std::int32_t q_heads) {
    if constexpr (kCardProfile.h16_verify_prompt_attention) {
        return true;
    } else {
        static const bool restored = [] {
            const char* value = std::getenv("NINFER_SM70_VERIFY_PROMPT_ATTN");
            return value != nullptr && std::strcmp(value, "1") == 0;
        }();
        return q_heads != 16 || restored;
    }
}

std::uint32_t int8_family_prompt_keys(std::int32_t q_heads, std::int32_t width,
                                      KvCacheStorage storage) {
    if (width < 6 || width > kMaximumVerifyTokens || !verify_prompt_attention(q_heads)) {
        return 0;
    }
    const bool rk4v4 = storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
    const auto& limits =
        q_heads == 24 ? (rk4v4 ? kH24PromptKeysRk4v4 : kH24PromptKeysInt8)
                      : (rk4v4 ? kH16PromptKeysRk4v4 : kH16PromptKeysInt8);
    return limits[static_cast<std::size_t>(width - 6)];
}

// The widest single-row rk4v4 launch that runs as eight-column small-T chunks rather than one
// prompt launch, by visible keys; kMaximumVerifyTokens where none past the verify widths does. A
// prompt launch of 17-64 columns costs what its keys do, and the long-window partial kernel
// (small_t_rk4.cuh) reads them four to nine times as fast, so a follow-up turn of a few dozen
// tokens is cheaper in chunks. ninfer_causal_softmax_attention_bench, RTX 3090, 2027-01-01, 24
// query heads, cold, median of 15 (us):
//
//   keys                    8K    16K    24K    41K    82K   123K
//   one 8-column chunk      57     78     92    125    205    284
//   prompt, 17 columns     184    339    496    810   1608   2442
//   prompt, 48 columns     194    353    512    851   1651   2587
struct Rk4v4ChunkedWidth {
    std::uint32_t above_keys;
    std::int32_t width;
};

constexpr std::array<Rk4v4ChunkedWidth, 5> kRk4v4ChunkedWidths{{
    {81920, 56},
    {40960, 48},
    {24576, 40},
    {16384, 32},
    {8198, 24},
}};
constexpr std::int32_t kMaximumChunkedWidth = kRk4v4ChunkedWidths.front().width;
constexpr std::int32_t kRk4v4ChunkTokens    = 8;

std::int32_t rk4v4_chunked_prompt_width(std::int32_t q_heads, std::int32_t batch_size,
                                        KvCacheStorage storage, std::uint32_t keys) {
    if (!kVoltaBuild && q_heads == 24 && batch_size == 1 &&
        storage == KvCacheStorage::RotatedLloyd4KeyInt4Value) {
        for (const Rk4v4ChunkedWidth& tier : kRk4v4ChunkedWidths) {
            if (keys > tier.above_keys) { return tier.width; }
        }
    }
    return kMaximumVerifyTokens;
}

// Key tiers of single-row INT8-family chunked small-T launches. Small-T sizes its grid at one split
// per 64 / SmallTSplitScale keys up to 4096 keys, so past the first tier a one-CTA-per-SM small-T
// launch (6-8 columns on the 27B and 5-6 on the 35B, up to 8198 keys; see small_t.cu) needs a second
// wave on the 3090's 82 SMs, while its two-CTA-per-SM launches of fewer columns still fit one. The
// 35B's five-column launch runs one CTA per SM up to 4096 keys, and its six-column launch fits one
// wave again over (5000, 5248] (small_t.cu's T >= 6 grid above 5000 keys; the 5248 edge was measured
// between 5208 and 5258). The tier index only grows with the key count, and the launch shape
// carries it, so a graph planner that bisects on launch shapes cannot step over a chunk-width change
// whose neighbouring tiers happen to agree.
constexpr std::array<std::uint32_t, 2> kH24ChunkTierKeys{82 / 4 * 64, 8198};                 // 1280
constexpr std::array<std::uint32_t, 5> kH16ChunkTierKeys{82 / 2 * 64 / 2, 4096, 5000, 5248, // 1312
                                                         8198};

std::uint32_t int8_family_chunk_tier(std::int32_t q_heads, std::uint32_t keys) {
    const auto count = [keys](const auto& edges) {
        return static_cast<std::uint32_t>(
            std::count_if(edges.begin(), edges.end(), [keys](std::uint32_t edge) {
                return keys > edge;
            }));
    };
    return q_heads == 16 ? count(kH16ChunkTierKeys) : count(kH24ChunkTierKeys);
}

// Chunk widths by key tier and W (27B: W 9-16; 35B: W 7-16), from the route sweep above plus
// 1.1K-1.8K, 4.2K-8.1K and 6K-128K keys: per width and tier the fastest chunk width that keeps the
// old chunk count (two on the 27B; two up to 12 columns and three above on the 35B), kept at the
// old width where the difference was under about 3 % or changed sign between codings. A width's
// chunk count is its graph node count, so holding it keeps every MTP and DFlash topology class (and
// its reserved graph memory) as it was. Splits into more chunks measured another 10-35 % in the
// middle tiers; they are not taken because they would add a topology class.
constexpr std::array<std::array<std::int8_t, 8>, 3> kH24ChunkTokens{{
    {8, 8, 6, 6, 8, 8, 8, 8}, // <= 1280 keys
    {5, 5, 6, 7, 8, 8, 8, 8}, // (1280, 8198]
    {8, 8, 6, 7, 8, 8, 8, 8}, // > 8198 (INT8-G64 keeps 5 at W 9-10, below)
}};
constexpr std::array<std::array<std::int8_t, 10>, 6> kH16ChunkTokens{{
    {5, 6, 5, 5, 6, 6, 6, 6, 6, 6}, // <= 1312 keys
    {4, 4, 5, 6, 6, 6, 5, 5, 6, 6}, // (1312, 4096]
    {5, 4, 5, 5, 6, 6, 5, 5, 5, 6}, // (4096, 5000]
    {6, 6, 6, 6, 6, 6, 6, 6, 6, 6}, // (5000, 5248]
    {5, 4, 5, 5, 6, 6, 5, 5, 5, 6}, // (5248, 8198]
    {6, 6, 6, 6, 6, 6, 6, 6, 6, 6}, // > 8198
}};

std::int32_t causal_attention_chunk_tokens(std::int32_t q_heads, std::int32_t width,
                                           std::int32_t batch_size, KvCacheStorage storage,
                                           CausalAttentionExecutionEnvelope envelope) {
    if constexpr (kCardProfile.int8_verify_chunk_tokens != 0) {
        // Volta: two tokens keep a chunk on one row tile (12 rows on the 27B, 16 on the 35B), the row-tile
        // count the partial kernel's dp4a / CUDA-core path serves (small_t_i8.cuh, SimtDecode); wider
        // chunks run its QK and PV on the shuffle emulation of mma (resolve_route below). Batched
        // verify rows (several lanes) chunk the same way.
        if (is_int8_family_kv_format(storage)) { return kCardProfile.int8_verify_chunk_tokens; }
    }
    if (batch_size != 1 || !is_int8_family_kv_format(storage)) { return q_heads == 16 ? 6 : 8; }
    if (width > kMaximumVerifyTokens) { return kRk4v4ChunkTokens; }
    const std::uint32_t tier = int8_family_chunk_tier(q_heads, envelope.max_visible_keys);
    if (q_heads == 16) { return kH16ChunkTokens[tier][static_cast<std::size_t>(width - 7)]; }
    // INT8-G64 keeps 5 + 4/5 at W 9-10 above 8198 keys too, as it did; there rk8v4 measured 2-3 %
    // slower at 128K and rk4v4 within 1 %, so both keep 8.
    if (tier == 2 && storage == KvCacheStorage::Int8Group64 && width <= 10) { return 5; }
    return kH24ChunkTokens[tier][static_cast<std::size_t>(width - 9)];
}

struct SmallTWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

// The prompt route on Volta (launch.h, kVoltaFlash*): FP16 tensor-core flash attention where the
// INT8-family prompt kernel would run emulated mma. One sequence, the two shipped geometries, INT8
// G64, rk8v4 or rk4v4 KV, every width past the verify widths (graph profiles, which count kernel
// nodes per route, never reach it). The packed codings (rk8v4, rk4v4) take it unless
// NINFER_SM70_FLASH_PACKED_KV=0, which keeps the emulated FA2 prompt kernel for them.
static_assert(detail::kVoltaFlashMinimumWidth == kMaximumVerifyTokens + 1);
bool volta_flash_packed_kv_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_FLASH_PACKED_KV");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// The FP16 tensor-core route changes rounding and requires explicit opt-in.
bool volta_flash_d128_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_FLASH_D128");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// BF16 tree verification uses masks for blocks of up to 64 columns. The launch
// shape and workspace APIs do not take masks, so preserve that route for every
// BF16 block in this interval.
constexpr std::int32_t d128_flash_minimum_width(KvCacheStorage storage) {
    return storage == KvCacheStorage::BFloat16 ? 65 : detail::kVoltaFlashMinimumWidth;
}

// Whether a call takes the flash kernel (card_profile.h, causal_attention_fp16_flash). It is ahead of every
// other route: the INT8 family's own route at these widths is always Prompt, whose kernel this replaces, and the
// D128 profile's is the BF16 one.
bool takes_volta_flash(std::int32_t q_heads, CausalAttentionWindow window, std::int32_t width,
                       std::int32_t batch_size, KvCacheStorage cache_storage) {
    if (!kCardProfile.causal_attention_fp16_flash || window.keys != 0) { return false; }
    // The geometries the launcher instantiates (causal_geometry.h: CausalD256H24Kv4,
    // CausalD256H16Kv2, CausalD128H32Kv2), by query heads. The public entry points have
    // already validated the geometry, so 32 heads is the D128 profile.
    const bool d256_geometry = q_heads == 24 || q_heads == 16;
    const bool d128_geometry = q_heads == 32;
    const bool packed = cache_storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
                        cache_storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
    const bool supported_storage =
        (d256_geometry && (cache_storage == KvCacheStorage::Int8Group64 ||
                           (packed && volta_flash_packed_kv_enabled()))) ||
        (d128_geometry && volta_flash_d128_enabled() &&
         (cache_storage == KvCacheStorage::BFloat16 ||
          cache_storage == KvCacheStorage::Int8KeyInt4Value));
    return (d256_geometry || d128_geometry) && batch_size == 1 && supported_storage &&
           width >= (d128_geometry ? d128_flash_minimum_width(cache_storage)
                                   : detail::kVoltaFlashMinimumWidth);
}

struct VoltaFlashWorkspace {
    Tensor k_gathered;
    Tensor v_gathered;
    Tensor mask;
    Tensor q_f32;
    Tensor out_f32;
    Tensor dst_meta;
};

template <class Allocator>
VoltaFlashWorkspace allocate_volta_flash_workspace(Allocator& workspace, std::int32_t q_heads,
                                                   std::int32_t kv_heads, std::int32_t head_dim,
                                                   std::int32_t width,
                                                   CausalAttentionExecutionEnvelope envelope) {
    const auto visible = static_cast<std::int32_t>(envelope.max_visible_keys);
    const std::int32_t n_kv =
        ((visible + detail::kVoltaFlashKeyPad - 1) / detail::kVoltaFlashKeyPad) *
        detail::kVoltaFlashKeyPad;
    const std::int32_t tokens = std::min(width, detail::kVoltaFlashQBlockTokens);
    return {
        workspace.alloc(DType::FP16, {head_dim, kv_heads, n_kv, 1}),
        workspace.alloc(DType::FP16, {head_dim, kv_heads, n_kv, 1}),
        workspace.alloc(DType::FP16, {n_kv, tokens + detail::kVoltaFlashMaskRowPad, 1, 1}),
        workspace.alloc(DType::FP32, {head_dim, q_heads, tokens, 1}),
        workspace.alloc(DType::FP32, {head_dim, q_heads, tokens, 1}),
        workspace.alloc(DType::FP32,
                        {2,
                         static_cast<std::int32_t>(
                             detail::causal_attention_volta_flash_meta_elements(q_heads, tokens)),
                         1, 1}),
    };
}

std::size_t volta_flash_workspace_bytes(AttentionHeadGeometry geometry, std::int32_t width,
                                        CausalAttentionExecutionEnvelope envelope) {
    if constexpr (kCardProfile.causal_attention_fp16_flash) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_volta_flash_workspace(layout, geometry.query_heads, geometry.kv_heads,
                                             geometry.head_dim, width, envelope);
        return layout.peak_bytes(1);
    } else {
        throw std::logic_error("causal attention: this card has no FP16 flash route");
    }
}

std::uint32_t volta_flash_kernel_nodes(AttentionHeadGeometry geometry, std::int32_t width,
                                       CausalAttentionExecutionEnvelope envelope) {
    if constexpr (kCardProfile.causal_attention_fp16_flash) {
        return detail::causal_attention_volta_flash_kernel_nodes(
            geometry.query_heads, true, width, static_cast<std::int32_t>(envelope.max_visible_keys));
    } else {
        throw std::logic_error("causal attention: this card has no FP16 flash route");
    }
}

// Only for a call takes_volta_flash accepts. The cached form passes null k, v, valid_columns and table_rows.
void launch_volta_flash(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                        const Tensor& valid_columns, const Tensor& table_rows,
                        AttentionHeadGeometry geometry, float scale, PagedKVBatchLayerView cache,
                        CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                        Tensor& out, cudaStream_t stream) {
    if constexpr (kCardProfile.causal_attention_fp16_flash) {
        auto scope                  = workspace.scope();
        VoltaFlashWorkspace staging = allocate_volta_flash_workspace(
            workspace, geometry.query_heads, geometry.kv_heads, geometry.head_dim, q.ne[2], envelope);
        detail::causal_attention_volta_flash_launch(
            q, k, v, positions, valid_columns, table_rows, scale, cache, envelope,
            detail::kVoltaFlashQBlockTokens, staging.k_gathered, staging.v_gathered, staging.mask,
            staging.q_f32, staging.out_f32, staging.dst_meta, out, stream);
    } else {
        throw std::logic_error("causal attention: this card has no FP16 flash route");
    }
}

template <class Allocator>
SmallTWorkspace allocate_small_t_workspace(Allocator& workspace, std::int32_t q_heads,
                                           std::int32_t tokens, std::int32_t splits,
                                           std::int32_t batch_size) {
    return {
        workspace.alloc(DType::FP32, {kHeadDim, q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
    };
}

template <typename Launch>
void for_each_small_t_chunk(const Tensor& q, const Tensor& positions, WorkspaceArena& workspace,
                            KvCacheStorage cache_storage, CausalAttentionExecutionEnvelope envelope,
                            std::int32_t multiprocessor_count, Tensor& out, Launch&& launch) {
    for (std::int32_t begin = 0; begin < q.ne[2];
         begin +=
         causal_attention_chunk_tokens(q.ne[1], q.ne[2], 1, cache_storage, envelope)) {
        const std::int32_t count = std::min(
            causal_attention_chunk_tokens(q.ne[1], q.ne[2], 1, cache_storage, envelope),
            q.ne[2] - begin);
        auto chunk_scope = workspace.scope();
        const std::int32_t splits =
            detail::causal_attention_split_capacity(q.ne[1], count, cache_storage, envelope,
                                                     1, multiprocessor_count);
        SmallTWorkspace partial = allocate_small_t_workspace(workspace, q.ne[1], count, splits, 1);
        Tensor q_chunk          = q.slice(2, begin, count);
        Tensor position_chunk   = positions.slice(0, begin, count);
        Tensor out_chunk        = out.slice(2, begin, count);
        launch(begin, count, q_chunk, position_chunk, partial, out_chunk);
    }
}

void launch_chunked_small_t(const Tensor& q, const Tensor& k, const Tensor& v,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                            CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                            Tensor& out, DeviceExecutionView execution) {
    for (std::int32_t begin = 0; begin < q.ne[2];
         begin += causal_attention_chunk_tokens(q.ne[1], q.ne[2], q.ne[3], cache.storage,
                                                        envelope)) {
        const std::int32_t count  = std::min(causal_attention_chunk_tokens(
                                                q.ne[1], q.ne[2], q.ne[3], cache.storage, envelope),
                                             q.ne[2] - begin);
        auto chunk_scope          = workspace.scope();
        const std::int32_t splits = detail::causal_attention_split_capacity(
            q.ne[1], count, cache.storage, envelope, q.ne[3], execution.multiprocessor_count);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], count, splits, q.ne[3]);
        detail::causal_attention_small_t_launch(q, k, v, positions, valid_columns, table_rows,
                                                scale, cache, envelope, begin, count,
                                                execution.multiprocessor_count, partial.acc,
                                                partial.m, partial.l, out, execution.stream);
    }
}

void launch_cached_chunked_small_t(const Tensor& q, const Tensor& positions, float scale,
                                   const PagedKVLayerView& cache,
                                   CausalAttentionExecutionEnvelope envelope,
                                   WorkspaceArena& workspace, Tensor& out, DeviceExecutionView execution) {
    for_each_small_t_chunk(
        q, positions, workspace, cache.storage, envelope, execution.multiprocessor_count, out,
        [&](std::int32_t, std::int32_t, const Tensor& q_chunk, const Tensor& position_chunk,
            SmallTWorkspace& partial, Tensor& out_chunk) {
            detail::causal_attention_cached_small_t_launch(q_chunk, position_chunk, scale, cache,
                                                           envelope, execution.multiprocessor_count,
                                                           partial.acc, partial.m, partial.l,
                                                           out_chunk, execution.stream);
        });
}
#endif

} // namespace

#if defined(NINFER_SM8X_COMPAT)
namespace detail {

bool causal_tree_small_t(std::int32_t q_heads, std::int32_t width,
                         KvCacheStorage storage) noexcept {
    // Volta runs a verify as chunks or on its own tensor-core kernel, neither with masks.
    return kCardProfile.int8_verify_chunk_tokens == 0 && q_heads == 24 && width >= 4 && width <= 8 &&
           storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
}

CausalAttentionRoute causal_attention_resolve_route(std::int32_t q_heads, std::int32_t width,
                                                    std::int32_t batch_size, KvCacheStorage storage,
                                                    CausalAttentionExecutionEnvelope envelope) {
    if (storage == KvCacheStorage::BFloat16) return CausalAttentionRoute::Bf16;
    if (envelope.tree) {
        if (!causal_tree_small_t(q_heads, width, storage)) {
            throw std::invalid_argument(
                "causal_softmax_attention: no tree route for this width and KV cache");
        }
        return CausalAttentionRoute::SmallT;
    }
    const bool int8_family = is_int8_family_kv_format(storage);
    if (int8_family && batch_size == 1 &&
        envelope.max_visible_keys <= int8_family_prompt_keys(q_heads, width, storage)) {
        return CausalAttentionRoute::Prompt;
    }
    if constexpr (kCardProfile.int8_verify_chunk_tokens != 0) {
        // Volta: a single-sequence INT8-family verify of three or more columns runs as two-token
        // chunks on the CUDA-core small-T path rather than one launch on emulated mma. Qwen3.8-27B,
        // ~2.1K keys, an MTP5 verify (T=6): 328 us -> three chunks of 54 us (nsys; see
        // causal_attention_chunk_tokens). A batch of verify rows (two lanes of MTP3: B=2, T=4) does
        // the same per row.
        //
        // Unless the FP16 tensor-core verify kernel takes the width (small_t_i8_hmma.cuh): then it is
        // one small-T launch that reads the cache once.
        if (int8_family && width > kCardProfile.int8_verify_chunk_tokens && width <= kMaximumVerifyTokens) {
            if (causal_sm70_verify_hmma(q_heads, width, storage, envelope.max_visible_keys)) {
                return CausalAttentionRoute::SmallT;
            }
            return CausalAttentionRoute::ChunkedSmallT;
        }
    }
    if (q_heads == 24 && width <= kMaximumVerifyTokens) {
        if (batch_size == 1 && !int8_family) {
            std::uint32_t prompt_limit = 0;
            switch (storage) {
            case KvCacheStorage::BFloat16:
                throw std::logic_error("BF16 attention dispatch is owned by its plan");
            case KvCacheStorage::Int8Group64:
            case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
            case KvCacheStorage::RotatedLloyd4KeyInt4Value:
                throw std::logic_error("INT8-family verify widths are routed above");
            case KvCacheStorage::Fp8E4M3Row256:
                prompt_limit = width <= 4 ? 0 : width <= 8 ? 128 : 320;
                break;
            case KvCacheStorage::Nvfp4Group16:
                prompt_limit = width <= 8 ? 0 : 256;
                break;
            case KvCacheStorage::Fp8KeyNvfp4Value:
                prompt_limit = width <= 4 ? 0 : width <= 8 ? 128 : 320;
                break;
            }
            if (envelope.max_visible_keys <= prompt_limit) return CausalAttentionRoute::Prompt;
        }
        return width <= 8 ? CausalAttentionRoute::SmallT : CausalAttentionRoute::ChunkedSmallT;
    }
    if (width > kMaximumVerifyTokens &&
        width <=
            rk4v4_chunked_prompt_width(q_heads, batch_size, storage, envelope.max_visible_keys)) {
        return CausalAttentionRoute::ChunkedSmallT;
    }
    if (width <= 6) return CausalAttentionRoute::SmallT;
    if (batch_size > 1) return CausalAttentionRoute::ChunkedSmallT;
    if (int8_family && q_heads == 16 && width <= kMaximumVerifyTokens)
        return CausalAttentionRoute::ChunkedSmallT;
    const std::uint32_t prompt_visible_keys =
        width <= 12 ? kTwoChunkPromptVisibleKeys : kThreeChunkPromptVisibleKeys;
    if (q_heads == 16 && width <= kMaximumVerifyTokens &&
        envelope.max_visible_keys > prompt_visible_keys)
        return CausalAttentionRoute::ChunkedSmallT;
    return CausalAttentionRoute::Prompt;
}

const char* causal_attention_route_name(CausalAttentionRoute route) {
    switch (route) {
    case CausalAttentionRoute::SmallT:
        return "small_t";
    case CausalAttentionRoute::ChunkedSmallT:
        return "chunked_small_t";
    case CausalAttentionRoute::Prompt:
        return "prompt";
    case CausalAttentionRoute::Bf16:
        return "bf16";
    }
    return "unknown";
}

} // namespace detail
#endif

std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width, DeviceExecutionView execution) {
    return causal_softmax_attention_workspace_capacity_bytes(
        geometry, cache_storage, CausalAttentionWindow{}, envelope, batch_size, min_width,
        max_width, execution);
}

std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage, CausalAttentionWindow window,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width, DeviceExecutionView execution) {
    constexpr const char* op = "causal_softmax_attention workspace";
    require_causal_geometry(geometry, op);
    require_profile_storage(geometry, cache_storage, op);
    require_window(geometry, window, op);
    const std::int32_t q_heads = geometry.query_heads;
    if (execution.multiprocessor_count <= 0 || !supported_cache_storage(geometry, cache_storage) ||
        batch_size <= 0 || batch_size > maximum_batch(max_width) || min_width <= 0 ||
        max_width < min_width || (batch_size > 1 && max_width > kMaximumVerifyTokens) ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > detail::causal_attention_key_domain(geometry.head_dim)) {
        throw std::invalid_argument(
            "causal_softmax_attention workspace: invalid profile or interval");
    }

#if defined(NINFER_SM8X_COMPAT)
    const std::int32_t flash_min = d128_flash_minimum_width(cache_storage);
    if (d128_profile(geometry) && takes_volta_flash(q_heads, window, flash_min, batch_size, cache_storage)) {
        std::size_t bytes = 0;
        if (min_width < flash_min) {
            bytes = detail::bf16_kv_workspace_bytes(q_heads, batch_size, min_width,
                                                    std::min(max_width, flash_min - 1), envelope,
                                                    execution.multiprocessor_count, 0);
        }
        if (max_width >= flash_min) {
            bytes = std::max(bytes, volta_flash_workspace_bytes(geometry, max_width, envelope));
        }
        return bytes;
    }
#endif
    if (cache_storage == KvCacheStorage::BFloat16 ||
        (d128_profile(geometry) && cache_storage == KvCacheStorage::Int8KeyInt4Value))
        return detail::bf16_kv_workspace_bytes(q_heads, batch_size, min_width, max_width, envelope,
                                               execution.multiprocessor_count,
                                               static_cast<int>(window.keys));

#if defined(NINFER_SM8X_COMPAT)
    // The sm_86 small-T routes size their split grid from fixed per-geometry caps measured on the
    // RTX 3090 (see geometry.cuh); the INT8-family prompt route plans its key splits from the
    // device SM count at the envelope's maximum, which bounds every launch inside the envelope
    // (prompt_i8_fa2_plan.h).
    const bool int8_family     = is_int8_family_kv_format(cache_storage);
    const auto prompt_capacity = [&](std::int32_t width) {
        // The flash route replaces the INT8 prompt kernel wherever it applies (the dispatch in
        // causal_softmax_attention), so it is that call's whole workspace.
        if (takes_volta_flash(q_heads, window, width, batch_size, cache_storage)) {
            return volta_flash_workspace_bytes(geometry, width, envelope);
        }
        if (!int8_family) { return std::size_t{0}; }
        const detail::CausalPromptFa2Plan plan = detail::causal_prompt_fa2_plan(
            q_heads, width, envelope.max_visible_keys, execution.multiprocessor_count,
            detail::causal_prompt_fa2_eight_warps_fit(cache_storage != KvCacheStorage::Int8Group64));
        return detail::causal_prompt_fa2_split_bytes(q_heads, width, plan.splits);
    };
    const auto chunk_capacity = [&](std::int32_t width) {
        const std::int32_t splits = detail::causal_attention_split_capacity(
            q_heads, width, cache_storage, envelope, batch_size, execution.multiprocessor_count);
        WorkspaceLayoutBuilder layout;
        (void)allocate_small_t_workspace(layout, q_heads, width, splits, batch_size);
        return layout.peak_bytes(1);
    };
    const auto exact_capacity = [&](std::int32_t width) {
        const detail::CausalAttentionRoute route = detail::causal_attention_resolve_route(
            q_heads, width, batch_size, cache_storage, envelope);
        if (route == detail::CausalAttentionRoute::Prompt) { return prompt_capacity(width); }
        if (route == detail::CausalAttentionRoute::SmallT) { return chunk_capacity(width); }
        std::size_t maximum = 0;
        for (std::int32_t begin = 0; begin < width;
             begin += causal_attention_chunk_tokens(q_heads, width, batch_size,
                                                            cache_storage, envelope)) {
            maximum = std::max(
                maximum,
                chunk_capacity(std::min(causal_attention_chunk_tokens(
                                            q_heads, width, batch_size, cache_storage, envelope),
                                        width - begin)));
        }
        return maximum;
    };

    std::size_t maximum = 0;
    if (min_width <= kMaximumChunkedWidth) {
        const std::int32_t last =
            std::min(max_width, rk4v4_chunked_prompt_width(q_heads, batch_size, cache_storage,
                                                           envelope.max_visible_keys));
        for (std::int32_t width = min_width; width <= last; ++width) {
            maximum = std::max(maximum, exact_capacity(width));
        }
    }
    // Wider calls are single-row prompt launches, at the smaller key counts inside the envelope if
    // not at its maximum; only an INT8-family split needs scratch, and a split needs at least two
    // runs of kCausalPromptFa2MinPagesPerSplit pages. The flash route's staging needs scratch at
    // every key count.
    if (max_width > kMaximumVerifyTokens && int8_family &&
        (kCardProfile.causal_attention_fp16_flash ||
         detail::causal_prompt_fa2_pages(envelope.max_visible_keys) >=
             2 * detail::kCausalPromptFa2MinPagesPerSplit)) {
        for (std::int32_t width = std::max(min_width, kMaximumVerifyTokens + 1);
             width <= max_width; ++width) {
            maximum = std::max(maximum, prompt_capacity(width));
        }
    }
    return maximum;
#else
    if (cache_storage == KvCacheStorage::Fp8E4M3Row256)
        return detail::fp8_kv_workspace_bytes(q_heads, batch_size, min_width, max_width, envelope,
                                              execution.multiprocessor_count);

    if (cache_storage == KvCacheStorage::Int8Group64)
        return detail::int8_kv_workspace_bytes(q_heads, batch_size, min_width, max_width, envelope,
                                               execution.multiprocessor_count);

    if (cache_storage == KvCacheStorage::Nvfp4Group16)
        return detail::nvfp4_kv_workspace_bytes(q_heads, batch_size, min_width, max_width, envelope,
                                                execution.multiprocessor_count);

    if (cache_storage == KvCacheStorage::Fp8KeyNvfp4Value)
        return detail::k8v4_kv_workspace_bytes(q_heads, batch_size, min_width, max_width, envelope,
                                               execution.multiprocessor_count);

    throw std::invalid_argument("causal_softmax_attention workspace: storage has no route here");
#endif
}

bool causal_softmax_attention_tree_supported(AttentionHeadGeometry geometry,
                                             KvCacheStorage cache_storage,
                                             std::int32_t width) noexcept {
#if defined(NINFER_SM8X_COMPAT)
    return geometry.head_dim == 256 && geometry.kv_heads == 4 &&
           detail::causal_tree_small_t(geometry.query_heads, width, cache_storage);
#else
    (void)geometry;
    (void)cache_storage;
    (void)width;
    return false;
#endif
}

CausalAttentionLaunchShape causal_softmax_attention_launch_shape(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t tokens,
    DeviceExecutionView execution) {
    return causal_softmax_attention_launch_shape(geometry, cache_storage, CausalAttentionWindow{},
                                                 envelope, batch_size, tokens, execution);
}

CausalAttentionLaunchShape causal_softmax_attention_launch_shape(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage, CausalAttentionWindow window,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t tokens,
    DeviceExecutionView execution) {
    constexpr const char* op = "causal_softmax_attention launch shape";
    require_causal_geometry(geometry, op);
    require_profile_storage(geometry, cache_storage, op);
    // The BFloat16 routes run the same kernel sequence with or without a window: a windowed call
    // is a different instantiation of the same nodes, so it does not change the shape.
    require_window(geometry, window, op);
    if (execution.multiprocessor_count <= 0 || !supported_cache_storage(geometry, cache_storage) ||
        batch_size <= 0 || batch_size > maximum_batch(tokens) || tokens <= 0 ||
        (batch_size > 1 && tokens > kMaximumVerifyTokens) || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > detail::causal_attention_key_domain(geometry.head_dim)) {
        throw std::invalid_argument("causal_softmax_attention launch shape: invalid profile");
    }
#if defined(NINFER_SM8X_COMPAT)
    // The flash route: the route it replaces with the flash bit set (bit 18) plus, for k8i4, the
    // quantized bit (bit 21).
    if (takes_volta_flash(geometry.query_heads, window, tokens, batch_size, cache_storage)) {
        std::uint32_t route = static_cast<std::uint32_t>(d128_profile(geometry)
                                                             ? detail::CausalAttentionRoute::Bf16
                                                             : detail::CausalAttentionRoute::Prompt) |
                              (1U << 18U);
        if (cache_storage == KvCacheStorage::Int8KeyInt4Value) { route |= 1U << 21U; }
        return {.route = route, .kernel_nodes = volta_flash_kernel_nodes(geometry, tokens, envelope)};
    }
#endif
    // k8i4 on [128,32,2]: W > 256 runs the D128 k8i4 FA2 prompt kernel (append + prompt = 2
    // nodes; the inverse Hadamard is in-kernel and unsplit); narrower calls keep the BF16
    // routes' grouped/append + grouped + inverse-rotation/merge (3 nodes).
    if (d128_profile(geometry) && cache_storage == KvCacheStorage::Int8KeyInt4Value) {
#if defined(NINFER_SM8X_COMPAT)
        constexpr std::uint32_t bf16_route =
            static_cast<std::uint32_t>(detail::CausalAttentionRoute::Bf16);
        constexpr std::uint32_t prompt_route =
            static_cast<std::uint32_t>(detail::CausalAttentionRoute::Prompt);
        if (takes_k8i4_prompt(geometry, cache_storage, tokens, batch_size)) {
            return {.route = prompt_route | (1U << 21U), .kernel_nodes = 2U};
        }
#else
        constexpr std::uint32_t bf16_route = 3U; // Bf16 (launch.h is SM8X-only)
        (void)batch_size;
        (void)tokens;
#endif
        return {.route = bf16_route | (1U << 21U), .kernel_nodes = 3U};
    }
#if defined(NINFER_SM8X_COMPAT)
    const detail::CausalAttentionRoute route = detail::causal_attention_resolve_route(
        geometry.query_heads, tokens, batch_size, cache_storage, envelope);
    // The prompt route appends the new K/V and then attends; a small-T launch appends inside its
    // partial kernel and then reduces. Both are two kernels, and the chunked route repeats the
    // small-T pair once per chunk. BF16 is either grouped + merge or append + tiled: two kernels.
    // An INT8-family prompt launch's CTA shape and split choice are distinct kernel instantiations
    // and part of the route, and a launch that splits its keys adds the merge kernel.
    CausalAttentionLaunchShape shape{.route = static_cast<std::uint32_t>(route), .kernel_nodes = 2U};
    if (route == detail::CausalAttentionRoute::SmallT &&
        detail::causal_sm70_verify_hmma(geometry.query_heads, tokens, cache_storage,
                                        envelope.max_visible_keys)) {
        shape.route |= 1U << 19U; // the tensor-core verify kernel (its own split capacity)
    }
    if (route == detail::CausalAttentionRoute::Prompt && is_int8_family_kv_format(cache_storage)) {
        const detail::CausalPromptFa2Plan plan = detail::causal_prompt_fa2_plan(
            geometry.query_heads, tokens, envelope.max_visible_keys,
            execution.multiprocessor_count,
            detail::causal_prompt_fa2_eight_warps_fit(cache_storage != KvCacheStorage::Int8Group64));
        shape.route |= (plan.warps == 4 ? 1U : 0U) << 16U;
        if (plan.splits > 1) {
            shape.route |= 1U << 17U;
            shape.kernel_nodes = 3U;
        }
    }
    if (route == detail::CausalAttentionRoute::ChunkedSmallT) {
        const auto chunk = static_cast<std::uint32_t>(causal_attention_chunk_tokens(
            geometry.query_heads, tokens, batch_size, cache_storage, envelope));
        shape.route |= chunk << 8U;
        shape.kernel_nodes = 2U * ((static_cast<std::uint32_t>(tokens) + chunk - 1U) / chunk);
        // The chunk width is not monotone in the key count; its key tier is.
        if (batch_size == 1 && is_int8_family_kv_format(cache_storage)) {
            shape.route |= int8_family_chunk_tier(geometry.query_heads,
                                                  envelope.max_visible_keys)
                           << 20U;
        }
    }
    return shape;
#else
    // Upstream's per-format plans keep W<=16 update-compatible across envelopes.
    (void)envelope;
    (void)execution;
    return {.route = static_cast<std::uint32_t>(cache_storage), .kernel_nodes = 2U};
#endif
}

void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution) {
    causal_softmax_attention(q, k, v, positions, valid_columns, kv_table_rows, geometry, scale,
                             CausalAttentionWindow{}, cache, envelope, workspace, out, execution);
}

static void validate_append(const Tensor& q, const Tensor& k, const Tensor& v,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                            float scale, CausalAttentionWindow window,
                            const PagedKVBatchLayerView& cache, CausalAttentionExecutionEnvelope envelope,
                            const Tensor& out, DeviceExecutionView execution, const char* op) {
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument(std::string(op) + ": SM count must be positive");
    }
    validate_batched_attention_tensors(q, positions, valid_columns, kv_table_rows, out, cache,
                                       geometry, envelope, scale, window, op);
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": k/v must be BF16");
    }
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    const std::int32_t kv_heads = geometry.kv_heads;
    require_shape(k, geometry.head_dim, kv_heads, width, batch, op, "k");
    require_shape(v, geometry.head_dim, kv_heads, width, batch, op, "v");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
}

void gated_attention_decode(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& kv_table_rows, float scale, PagedKVBatchLayerView cache,
                            CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                            Tensor& out, DeviceExecutionView execution) {
    constexpr const char* op = "gated_attention_decode";
    validate_append(q, k, v, positions, valid_columns, kv_table_rows, {128, 32, 2}, scale, {},
                    cache, envelope, out, execution, op);
    if (q.ne[2] != 1 || q.ne[3] != 1 || cache.storage != KvCacheStorage::Int8KeyInt4Value ||
        envelope.max_visible_keys > 8192 || gate.dtype != DType::BF16) {
        throw std::invalid_argument("gated_attention_decode: unsupported operands");
    }
    require_shape(gate, 128, 32, 1, 1, op, "gate");
    require_contiguous_nonnull(gate, op, "gate");
    const auto g = reinterpret_cast<std::uintptr_t>(gate.data);
    const auto o = reinterpret_cast<std::uintptr_t>(out.data);
    if ((g > o ? g - o : o - g) < gate.bytes()) {
        throw std::invalid_argument("gated_attention_decode: gate overlaps output");
    }
    if constexpr (kCardProfile.gated_attention_decode) {
        detail::bf16_kv_gated_decode(q, k, v, gate, positions, valid_columns, kv_table_rows, scale,
                                     cache, envelope, workspace, out, execution);
    } else {
        throw std::logic_error("gated_attention_decode: this card has no kernel for it");
    }
}

void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, CausalAttentionWindow window,
                              PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution) {
    causal_softmax_attention(q, k, v, positions, valid_columns, kv_table_rows, geometry, scale, window,
                             CausalAttentionTree{}, cache, envelope, workspace, out, execution);
}

void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, CausalAttentionWindow window, CausalAttentionTree tree,
                              PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution) {
    constexpr const char* op = "causal_softmax_attention";
    validate_append(q, k, v, positions, valid_columns, kv_table_rows, geometry, scale, window,
                    cache, envelope, out, execution, op);
    const std::int32_t width = q.ne[2], batch = q.ne[3];

    const Tensor& masks = tree.ancestor_masks;
    if (masks.data != nullptr) {
        const bool d128_tree = geometry.head_dim == 128 && width <= 64 &&
                               (cache.storage == KvCacheStorage::BFloat16 ||
                                cache.storage == KvCacheStorage::Int8KeyInt4Value);
        const bool d256_tree = causal_softmax_attention_tree_supported(geometry, cache.storage, width) &&
                               envelope.tree && valid_columns.data != nullptr;
        if ((!d128_tree && !d256_tree) || masks.dtype != DType::I64 || !masks.is_contiguous() ||
            masks.ne[0] != width || masks.ne[1] != batch || masks.ne[2] != 1 || masks.ne[3] != 1) {
            throw std::invalid_argument(
                "causal_softmax_attention: tree masks are I64 [W,B] and need a BF16 or k8i4 [128,32,2] "
                "cache with W <= 64, or an rk4v4 [256,24,4] cache with W in [4,8], valid columns and "
                "a tree envelope");
        }
        // The flash kernel has no tree masks. BF16 keeps clear of it up to 64 columns, k8i4 only up to 16.
        if (takes_volta_flash(q.ne[1], window, width, batch, cache.storage)) {
            throw std::invalid_argument(
                "causal_softmax_attention: k8i4 tree masks need W <= 16 on the flash route");
        }
    }
#if defined(NINFER_SM8X_COMPAT)
    if (takes_volta_flash(q.ne[1], window, width, batch, cache.storage)) {
        launch_volta_flash(q, k, v, positions, valid_columns, kv_table_rows, geometry, scale, cache, envelope,
                           workspace, out, execution.stream);
        return;
    }
#endif
    if (cache.storage == KvCacheStorage::BFloat16 ||
        (d128_profile(geometry) && cache.storage == KvCacheStorage::Int8KeyInt4Value)) {
#if defined(NINFER_SM8X_COMPAT)
        if (takes_k8i4_prompt(geometry, cache.storage, width, batch)) {
            detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, kv_table_rows,
                                                 cache, execution.stream);
            detail::causal_attention_prompt_k8i4_d128_batch_attention_launch(
                q, positions, valid_columns, kv_table_rows, scale, cache, window.keys, out,
                execution.stream);
            return;
        }
#endif
        detail::bf16_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                         window.keys, cache, envelope, workspace, out, execution,
                                         static_cast<const unsigned long long*>(masks.data));
        return;
    }

#if defined(NINFER_SM8X_COMPAT)
    const cudaStream_t stream = execution.stream;
    auto scope                = workspace.scope();
    const detail::CausalAttentionRoute route =
        detail::causal_attention_resolve_route(q.ne[1], width, batch, cache.storage, envelope);
    if (route == detail::CausalAttentionRoute::ChunkedSmallT) {
        launch_chunked_small_t(q, k, v, positions, valid_columns, kv_table_rows, scale, cache,
                               envelope, workspace, out, execution);
        return;
    }
    if (route == detail::CausalAttentionRoute::SmallT) {
        const std::int32_t splits = detail::causal_attention_split_capacity(
            q.ne[1], width, cache.storage, envelope, batch, execution.multiprocessor_count);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], width, splits, batch);
        detail::causal_attention_small_t_launch(
            q, k, v, positions, valid_columns, kv_table_rows, scale, cache, envelope, 0, width,
            execution.multiprocessor_count, partial.acc, partial.m, partial.l, out, stream, masks);
        return;
    }
    detail::causal_attention_prompt_launch(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                           cache, envelope, workspace,
                                           execution.multiprocessor_count, out, stream);
#else
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        detail::fp8_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                        cache, envelope, workspace, out, execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Int8Group64) {
        detail::int8_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                         cache, envelope, workspace, out, execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        detail::nvfp4_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                          cache, envelope, workspace, out, execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        detail::k8v4_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                         cache, envelope, workspace, out, execution);
        return;
    }

    throw std::invalid_argument(std::string(op) + ": KV cache storage has no route here");
#endif
}

void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out,
                                     DeviceExecutionView execution) {
    causal_softmax_attention_cached(q, positions, geometry, scale, CausalAttentionWindow{}, cache,
                                    envelope, workspace, out, execution);
}

void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     CausalAttentionWindow window, const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out,
                                     DeviceExecutionView execution) {
    constexpr const char* op = "causal_softmax_attention_cached";
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument(std::string(op) + ": SM count must be positive");
    }
    validate_attention_tensors(q, positions, out, geometry, cache, envelope, scale, window, op);

#if defined(NINFER_SM8X_COMPAT)
    if (takes_volta_flash(q.ne[1], window, q.ne[2], 1, cache.storage)) {
        launch_volta_flash(q, Tensor{}, Tensor{}, positions, Tensor{}, Tensor{}, geometry, scale,
                           single_row_paged_kv_batch_view(cache), envelope, workspace, out, execution.stream);
        return;
    }
#endif
    if (cache.storage == KvCacheStorage::BFloat16 ||
        (d128_profile(geometry) && cache.storage == KvCacheStorage::Int8KeyInt4Value)) {
#if defined(NINFER_SM8X_COMPAT)
        if (takes_k8i4_prompt(geometry, cache.storage, q.ne[2], 1)) {
            detail::causal_attention_prompt_k8i4_d128_attention_launch(
                q, positions, scale, cache, window.keys, out, execution.stream);
            return;
        }
#endif
        detail::bf16_kv_cached_attention(q, positions, scale, window.keys, cache, envelope,
                                         workspace, out, execution);
        return;
    }

#if defined(NINFER_SM8X_COMPAT)
    const cudaStream_t stream = execution.stream;
    auto scope                = workspace.scope();
    const detail::CausalAttentionRoute route =
        detail::causal_attention_resolve_route(q.ne[1], q.ne[2], 1, cache.storage, envelope);
    if (route == detail::CausalAttentionRoute::ChunkedSmallT) {
        launch_cached_chunked_small_t(q, positions, scale, cache, envelope, workspace, out, execution);
        return;
    }
    if (route == detail::CausalAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::causal_attention_split_capacity(q.ne[1], q.ne[2], cache.storage, envelope,
                                                     1, execution.multiprocessor_count);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], q.ne[2], splits, 1);
        detail::causal_attention_cached_small_t_launch(
            q, positions, scale, cache, envelope, execution.multiprocessor_count, partial.acc,
            partial.m, partial.l, out, stream);
        return;
    }
    detail::causal_attention_prompt_attention_launch(q, positions, scale, cache, envelope, workspace,
                                                     execution.multiprocessor_count, out, stream);
#else
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        detail::fp8_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                        execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Int8Group64) {
        detail::int8_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                         execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        detail::nvfp4_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                          execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        detail::k8v4_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                         execution);
        return;
    }

    throw std::invalid_argument(std::string(op) + ": KV cache storage has no route here");
#endif
}

} // namespace ninfer::ops
