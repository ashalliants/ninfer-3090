// ninfer::ops - split-KV causal small-T route policy, reducer launch and unified route
// dispatcher. The INT8-family partial kernels are instantiated by the small_t_i8_g*_t*.cu slice
// translation units; this file only selects a slice.
#include "ops/softmax_attention/dense/causal_cache/launch.h"

#include "core/paged_kv_storage.h"
#include "ops/common/math.h"
#include "ops/softmax_attention/dense/causal_cache/small_t.cuh"
#include "ops/softmax_attention/dense/causal_cache/small_t_i8_slices.h"
#include "core/device.h" // CUDA_CHECK
#include "ninfer/card_profile.h"
#include "ninfer/kv_format.h"
#include "ninfer/ops/softmax_attention.h"

#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

// Supplies an upper bound for the device-side active-split policy over one explicit execution
// envelope. Eager calls normally pass an exact window; graph calls pass their target-private
// replay interval. The dtype-aware wrapper below adds the measured INT8 specializations.
template <typename Geometry>
std::int32_t causal_small_t_split_upper_bound(std::int32_t window) {
    if (window <= 0) { return Geometry::SmallTMaximumSplits; }

    constexpr std::int32_t kMinSplits = 4 * Geometry::SmallTSplitScale;
    std::int32_t splits               = kMinSplits;

    const auto include_tier = [&](std::int32_t window_limit, std::int32_t target_keys_per_split) {
        const std::int32_t tier_window = (window < window_limit) ? window : window_limit;
        if (tier_window > 0) {
            const std::int32_t tier_splits = div_up(tier_window, target_keys_per_split);
            splits                         = (splits > tier_splits) ? splits : tier_splits;
        }
    };

    using Tiers = CausalSmallTSplitTiers;
    include_tier(4096, Tiers::kKeysUpTo4096 / Geometry::SmallTSplitScale);
    if (window > 4096) { include_tier(8198, Tiers::kKeysUpTo8198 / Geometry::SmallTSplitScale); }
    if (window > 8198) { include_tier(16390, Tiers::kKeysUpTo16390 / Geometry::SmallTSplitScale); }
    if (window > 16390) { include_tier(window, Tiers::kKeysBeyond / Geometry::SmallTSplitScale); }

    // The page-table bound of causal_small_t_default_splits (small_t.cuh).
    return causal_small_t_page_floor(
        (splits < Geometry::SmallTMaximumSplits) ? splits : Geometry::SmallTMaximumSplits, window);
}

template <typename Geometry>
std::int32_t causal_small_t_split_count(std::int32_t window, std::int32_t tokens,
                                        KvCacheStorage storage) {
    // There used to be a SmallTMaximumSplits bump here for Fp8E4M3Row256 at tokens==1 and
    // window>8198, and the device asked for that bump for *every* quantized storage while only
    // fp8 was granted it. TODO.md section 2c read the asymmetry as the host shortchanging nvfp4
    // and k8v4 -- 69 splits where their kernels asked for 85 -- and proposed extending the grant.
    //
    // Measured on this 3090, and it is the other way round: more splits at depth is worse.
    // Extending the grant to nvfp4 and k8v4 cost them 2.3-3.1% on the 35B at every depth, against
    // an fp8 control that moved 0.3%. Removing it from fp8 as well gained 0.4/0.5/1.2% at
    // 4,096/16,384/32,768 over two samples per variant, with within-variant spread well under the
    // difference at the two deeper points.
    //
    // So the bump is gone from both sides -- here, and from
    // causal_small_t_quantized_active_splits -- and every quantized storage now takes the same
    // default tier. That also retires the invariant section 2c flagged as held by coincidence:
    // the partial kernel and the reducer no longer depend on two call sites happening to agree
    // about a special case, because there is no special case.
    //
    // The 27B was not conclusive either way (its fp8 control moved +-3% between identical runs,
    // which is worth knowing before trusting any single-sample result on that model).

    // A 64-key default split just above a 32-key boundary makes the partial kernel execute a
    // nearly empty second tile. T=5 uses one 32-key tile per split; the short T>=6 profile keeps
    // all newly appended rows in one tail split while retaining a useful B=8 grid.
    const bool i8_family = is_int8_family_kv_format(storage);
    if (i8_family && tokens == 5 && window > 128 && window <= 512) {
        return div_up(window, 32 / Geometry::SmallTSplitScale);
    }
    if (i8_family && tokens >= 6 && window > 128 && window <= 160) {
        constexpr std::int32_t kKeysPerSplit = Geometry::SmallTSplitScale == 2 ? 17 : 24;
        return div_up(window, kKeysPerSplit);
    }
    // Bc=64 is one CTA/SM on these model shapes. Keep the 8K grid at or below
    // one 170-SM wave after accounting for the geometry's KV-head count.
    //
    // The 42 is an RTX 5090 number, and was re-measured on the 3090 (82 SMs) rather than rescaled:
    // one 82-SM wave (20 splits, mirrored in causal_small_t_active_splits) makes the exact-window
    // Bc=64 kernel 23-33% faster in the op bench at 5.5K-8.1K keys, T=8, rk4v4, but DFlash2
    // captures its verify graphs over [2048, 8191]-frontier envelopes whose upper end (8199)
    // selects the Bc=32, two-CTA/SM route instead. There 37-42 splits already fit one 164-CTA wave,
    // and the 20-split cap measured -0.2 to -1.2% end to end (27B, 5.5K/7K/8K + 128, three
    // interleaved rounds). Only eager T>=6 verification would gain, so the cap stays.
    if (i8_family && tokens >= 6 && window > 5000 && window <= 8198) {
        const std::int32_t splits   = div_up(window, 192 / Geometry::SmallTSplitScale);
        constexpr std::int32_t kMin = 4 * Geometry::SmallTSplitScale;
        constexpr std::int32_t kMax = 42 * Geometry::SmallTSplitScale;
        const std::int32_t clamped  = (splits > kMin) ? splits : kMin;
        return (clamped < kMax) ? clamped : kMax;
    }
    return causal_small_t_split_upper_bound<Geometry>(window);
}

template <typename Geometry>
std::int32_t causal_small_t_launch_capacity(CausalAttentionExecutionEnvelope envelope,
                                            std::int32_t tokens, KvCacheStorage storage) {
    std::int32_t capacity = 0;
    const auto include    = [&](std::uint32_t window) {
        if (window < envelope.min_visible_keys || window > envelope.max_visible_keys) { return; }
        const auto splits = causal_small_t_split_count<Geometry>(static_cast<std::int32_t>(window),
                                                                    tokens, storage);
        capacity          = capacity > splits ? capacity : splits;
    };
    include(envelope.min_visible_keys);
    include(envelope.max_visible_keys);
    // The policy is monotonic inside these finite segments and may drop when crossing a boundary.
    // Evaluating every segment end plus both interval ends gives the exact interval maximum.
    constexpr std::uint32_t ends[] = {128, 160, 512, 4096, 5000, 8198, 16390};
    for (const std::uint32_t end : ends) { include(end); }
    // The page-table bound grows the split count with the window; the reducer merges one split
    // per thread of its 256 (causal_merge_split_statistics): about 1M keys for the 27B.
    if (capacity > 256) {
        throw std::invalid_argument("causal_softmax_attention split capacity: " +
                                    std::to_string(envelope.max_visible_keys) +
                                    " visible keys need more than 256 small-T splits");
    }
    return capacity;
}

// The split count in [lower, upper] whose grid of `row_ctas` CTAs per split runs the most splits
// per wave of `slots` resident CTAs, taking the smallest within 3% of the best (fewer partials to
// merge, and less fixed work per CTA). A grid whose last wave holds only a few CTAs costs a whole
// wave: on the 3090 (82 SMs, two CTAs each) a 4-row 27B grid of 21 splits is 336 CTAs, two full
// waves of 164 and 8 CTAs in a third, and ran 22% slower per call than 20 splits.
std::int32_t causal_small_t_wave_filled_splits(std::int32_t lower, std::int32_t upper,
                                               std::int32_t row_ctas, std::int32_t slots) {
    const auto per_wave = [&](std::int32_t splits) {
        const std::int64_t ctas  = static_cast<std::int64_t>(row_ctas) * splits;
        const std::int64_t waves = (ctas + slots - 1) / slots;
        return static_cast<double>(splits) / static_cast<double>(waves);
    };
    double best = 0.0;
    for (std::int32_t splits = lower; splits <= upper; ++splits) {
        best = std::max(best, per_wave(splits));
    }
    for (std::int32_t splits = lower; splits <= upper; ++splits) {
        if (per_wave(splits) >= 0.97 * best) { return splits; }
    }
    return upper;
}

} // namespace

namespace {
// NINFER_SM70_ATTN_WAVE_CAP=0 keeps the 3090-sized 41-split cap (same-binary A/B).
bool sm70_attn_wave_cap() {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_SM70_ATTN_WAVE_CAP");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}
// The grid has one CTA per (KV head, split, batch row). A single row fits 20 splits on
// 80 SMs and 17 on 68. Divide that budget across rows before applying the per-call tier.
// Forced and legacy counts are per row and remain independent of the batch size.
int sm70_hmma_splits(int sms, int batch_size) {
    static const int forced = [] {
        if (const char* v = std::getenv("NINFER_SM70_HMMA_SPLITS")) {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 64) { return n; }
        }
        return 0;
    }();
    if (forced > 0) { return forced; }
    if (!sm70_attn_wave_cap()) { return static_cast<int>(kVoltaVerifyHmmaSplits); }
    return std::max(1, sm70_hmma_splits_for_sm_count(sms) / std::max(1, batch_size));
}
} // namespace

bool causal_sm70_verify_hmma_enabled() noexcept {
    if constexpr (kCardProfile.int8_verify_fp16_tensor_cores) {
        static const bool enabled = [] {
            const char* v = std::getenv("NINFER_SM70_VERIFY_ATTN_HMMA");
            return !(v != nullptr && v[0] == '0');
        }();
        return enabled;
    } else {
        return false;
    }
}

bool causal_sm70_verify_hmma(std::int32_t q_heads, std::int32_t width, KvCacheStorage storage,
                             std::uint32_t keys) noexcept {
    if (q_heads != CausalD256H24Kv4::QHeads || storage != KvCacheStorage::Int8Group64 ||
        width < 1 || width > 8 || !causal_sm70_verify_hmma_enabled()) {
        return false;
    }
    if (width == 1) { return keys >= static_cast<std::uint32_t>(kVoltaVerifyHmmaOneTokenKeys); }
    if (width == 2) { return keys >= static_cast<std::uint32_t>(kVoltaVerifyHmmaTwoTokenKeys); }
    if (width <= 4) { // two two-token chunks on the CUDA-core route
        return keys >= static_cast<std::uint32_t>(kVoltaVerifyHmmaTwoChunkKeys);
    }
    return true;
}

bool causal_rk4_long_window(std::int32_t q_heads, KvCacheStorage storage,
                            std::uint32_t keys) noexcept {
#if defined(NINFER_SM70)
    (void)q_heads, (void)storage, (void)keys;
    return false;
#else
    return q_heads == CausalD256H24Kv4::QHeads && storage == KvCacheStorage::RotatedLloyd4KeyInt4Value &&
           keys > kCausalRk4LongWindowKeys;
#endif
}

namespace {
// The rk4v4 long-window grid: as many splits as fill whole waves of the device, one wave unless the
// page table of a split (kCausalSmallTSplitKeys) needs more.
std::int32_t causal_rk4_split_count(std::int32_t window, std::int32_t tokens, std::int32_t batch_size,
                                    std::int32_t multiprocessor_count) {
    constexpr std::int32_t kFallbackSms = 80;
    const std::int32_t sms   = multiprocessor_count > 0 ? multiprocessor_count : kFallbackSms;
    const std::int32_t slots = causal_rk4_ctas_per_sm(tokens) * sms;
    const std::int32_t rows  = CausalD256H24Kv4::KVHeads * batch_size;
    const std::int32_t pages = div_up(window, kCausalSmallTSplitKeys);
    std::int32_t waves       = 1;
    while (waves * slots / rows < pages) { ++waves; }
    const std::int32_t splits = waves * slots / rows;
    if (pages > 256) {
        throw std::invalid_argument("causal_softmax_attention split capacity: " +
                                    std::to_string(window) +
                                    " visible keys need more than 256 small-T splits");
    }
    return std::min(splits, 256);
}
} // namespace

std::int32_t causal_attention_split_capacity(std::int32_t q_heads, std::int32_t tokens,
                                             KvCacheStorage cache_storage,
                                             CausalAttentionExecutionEnvelope envelope,
                                             std::int32_t batch_size,
                                             std::int32_t multiprocessor_count) {
    if (tokens < 1 || tokens > (q_heads == 24 ? 8 : 6) || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys) {
        throw std::invalid_argument("causal_softmax_attention split capacity: invalid profile");
    }
    (void)paged_kv_storage_layout(cache_storage, kCausalHeadDim);

    if (causal_rk4_long_window(q_heads, cache_storage, envelope.max_visible_keys)) {
        return causal_rk4_split_count(static_cast<std::int32_t>(envelope.max_visible_keys), tokens,
                                      batch_size, multiprocessor_count);
    }
    if (q_heads == CausalD256H24Kv4::QHeads) {
        const int capacity =
            causal_small_t_launch_capacity<CausalD256H24Kv4>(envelope, tokens, cache_storage);
        if (causal_sm70_verify_hmma(q_heads, tokens, cache_storage, envelope.max_visible_keys)) {
            return std::min(capacity, sm70_hmma_splits(multiprocessor_count, batch_size));
        }
#if defined(NINFER_SM70)
        if (batch_size == 1 && cache_storage == KvCacheStorage::Int8Group64 && sm70_attn_wave_cap()) {
            // The 41-split cap is one two-CTA/SM wave on the 3090's 82 SMs (geometry.cuh). The sm_70
            // INT8 partial kernels also run two CTAs per SM (128 registers x 256 threads), so on an
            // 80-SM V100 the 164 CTAs are 1.03 waves and on a 68-SM CMP 100-210 1.21: a second wave
            // of 4 / 28 CTAs that costs a whole CTA duration. Cap the splits at one wave of this
            // device, but never below the page-table bound (no split above kCausalSmallTSplitKeys
            // keys). The device policy takes min(its tier, this), as the reducer does.
            const int sms = multiprocessor_count;
            if (sms > 0) {
                const int wave  = sm70_one_sequence_wave_splits(sms);
                const int pages = div_up(static_cast<int>(envelope.max_visible_keys),
                                         kCausalSmallTSplitKeys);
                return std::min(capacity, std::max(wave, pages));
            }
        }
#endif
        if (batch_size > 1) {
            // Keep splits within 62 pages of keys while the capacity allows; the capacity itself
            // keeps them within kCausalSmallTSplitKeys (small_t.cuh) past the split cap.
            const int page_limit = div_up(static_cast<int>(envelope.max_visible_keys), 3968);
#if defined(NINFER_SM70)
            // sm_70: the INT8 partial kernels run two CTAs per SM at every width (128 registers x
            // 256 threads); fill this device's waves (68 or 80 SMs) instead of the 160/320-CTA
            // targets below, which leave a 68-SM card's last wave part-empty (320 CTAs = 2.35 waves).
            // Past 8198 keys only, as on the 3090 route below: below that the residency is not
            // known (Bc = 64 runs one CTA per SM), and plain multi-lane decode on an 80-SM V100
            // must keep its existing split counts and output bits.
            if (cache_storage == KvCacheStorage::Int8Group64 && sm70_attn_wave_cap() &&
                envelope.max_visible_keys > 8198) {
                const int sms = multiprocessor_count;
                if (sms > 0) {
                    const int lower = std::min(capacity, std::max(4, page_limit));
                    return causal_small_t_wave_filled_splits(
                        lower, capacity, CausalD256H24Kv4::KVHeads * batch_size, 2 * sms);
                }
            }
#endif
            // Past 8198 keys the grid's waves are known, so fill them. Every INT8-family partial
            // route runs two CTAs per SM there (launch_tc_partial_i8); the fp8, nvfp4 and k8v4
            // kernels report their own residency. The CTA targets below date from a 170-SM card
            // and left the 3090's waves part-empty (e.g. 21 splits x 4 heads x 4 rows past
            // 79,360 keys: 2.05 waves).
            if (kCardProfile.small_t_batch_fills_waves && envelope.max_visible_keys > 8198) {
                std::int32_t ctas_per_sm = 0;
                if (is_int8_family_kv_format(cache_storage)) {
                    ctas_per_sm = 2;
                } else if (cache_storage == KvCacheStorage::Fp8E4M3Row256) {
                    ctas_per_sm = causal_attention_small_t_fp8_ctas_per_sm(tokens);
                } else if (cache_storage == KvCacheStorage::Nvfp4Group16) {
                    ctas_per_sm = causal_attention_small_t_nvfp4_ctas_per_sm(tokens);
                } else if (cache_storage == KvCacheStorage::Fp8KeyNvfp4Value) {
                    ctas_per_sm = causal_attention_small_t_k8v4_ctas_per_sm(tokens);
                }
                if (ctas_per_sm > 0) {
                    if (multiprocessor_count <= 0) {
                        throw std::invalid_argument(
                            "causal_softmax_attention split capacity: a multi-row launch past "
                            "8198 keys needs the device SM count");
                    }
                    const int lower = std::min(capacity, std::max(4, page_limit));
                    return causal_small_t_wave_filled_splits(lower, capacity,
                                                             CausalD256H24Kv4::KVHeads * batch_size,
                                                             ctas_per_sm * multiprocessor_count);
                }
            }
            // Keep complete grids within one or two 170-SM waves. Rounding from 160 CTAs
            // leaves room for the indivisible 4*B group, including B=3/5/6/7.
            const bool narrow = tokens <= 5;
            int target_ctas   = 160;
            if (cache_storage == KvCacheStorage::Int8Group64)
                target_ctas = narrow || envelope.max_visible_keys > 4096 ? 320 : 160;
            else if (cache_storage == KvCacheStorage::Nvfp4Group16)
                target_ctas = narrow ? 320 : 160;
            const int grid_limit = div_up(target_ctas, 4 * batch_size);
            return std::min(capacity, std::max({4, grid_limit, page_limit}));
        }
        return capacity;
    }
    if (q_heads == CausalD256H16Kv2::QHeads) {
        return causal_small_t_launch_capacity<CausalD256H16Kv2>(envelope, tokens, cache_storage);
    }
    throw std::invalid_argument(
        "causal_softmax_attention split capacity: unsupported head geometry");
}

template <typename Geometry>
void causal_attention_small_t_launch_for(const Tensor& q, bool append_input, const void* append_k,
                                         const void* append_v, const Tensor& pos, float scale,
                                         PagedKVBatchLayerView cache,
                                         const CausalSmallTInvocation& invocation,
                                         CausalAttentionExecutionEnvelope envelope,
                                         Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                         Tensor& out, cudaStream_t stream) {
    const auto logical_capacity      = static_cast<std::int32_t>(envelope.max_visible_keys);
    const auto implementation_window = static_cast<std::int32_t>(envelope.max_visible_keys);
    const auto splits =
        causal_attention_split_capacity(Geometry::QHeads, invocation.width, cache.storage, envelope,
                                        invocation.batch_size, invocation.multiprocessor_count);

    // BF16 small-T attention now lives entirely in bf16/launch.cu (bf16_kv_append_attention /
    // bf16_kv_cached_attention), reached before route resolution; only the int8 family reaches
    // this launcher.
    static constexpr SmallTI8SliceFn kG24Slices[] = {
        causal_small_t_i8_g24_t1, causal_small_t_i8_g24_t2, causal_small_t_i8_g24_t3,
        causal_small_t_i8_g24_t4, causal_small_t_i8_g24_t5, causal_small_t_i8_g24_t6,
        causal_small_t_i8_g24_t7, causal_small_t_i8_g24_t8};
    static constexpr SmallTI8SliceFn kG16Slices[] = {
        causal_small_t_i8_g16_t1, causal_small_t_i8_g16_t2, causal_small_t_i8_g16_t3,
        causal_small_t_i8_g16_t4, causal_small_t_i8_g16_t5, causal_small_t_i8_g16_t6};
    constexpr int kMaxTokens = Geometry::QHeads == 24 ? 8 : 6;
    const SmallTI8SliceFn* slices;
    if constexpr (Geometry::QHeads == 24) {
        slices = kG24Slices;
    } else {
        slices = kG16Slices;
    }
    if (invocation.width < 1 || invocation.width > 8) {
        throw std::invalid_argument("causal_attention_small_t_launch: unsupported T");
    }
    if (invocation.width > kMaxTokens) {
        throw std::invalid_argument("unsupported query-row tile");
    }
    SmallTI8SliceFn slice = slices[invocation.width - 1];
    if (invocation.ancestor_masks != nullptr) {
        if (!append_input || invocation.valid_columns == nullptr || invocation.column_begin != 0 ||
            invocation.width != invocation.full_width ||
            !causal_tree_small_t(Geometry::QHeads, invocation.width, cache.storage)) {
            throw std::invalid_argument("causal_attention_small_t_launch: unsupported tree call");
        }
        static constexpr SmallTI8SliceFn kG24TreeSlices[] = {
            causal_small_t_i8_g24_tree_t4, causal_small_t_i8_g24_tree_t5,
            causal_small_t_i8_g24_tree_t6, causal_small_t_i8_g24_tree_t7,
            causal_small_t_i8_g24_tree_t8};
        slice = kG24TreeSlices[invocation.width - 4];
    }
    slice(SmallTI8SliceArgs{
        .q                     = q,
        .append_input          = append_input,
        .append_k              = append_k,
        .append_v              = append_v,
        .pos                   = pos,
        .scale                 = scale,
        .cache                 = cache,
        .invocation            = invocation,
        .logical_capacity      = logical_capacity,
        .implementation_window = implementation_window,
        .splits                = splits,
        .partial_acc           = partial_acc,
        .partial_m             = partial_m,
        .partial_l             = partial_l,
        .stream                = stream,
    });

    constexpr int kReduceBlock = 256;
    constexpr int kDChunk      = Geometry::QHeads == 24 ? 256 : 64;
    const bool rk4_splits = causal_rk4_long_window(Geometry::QHeads, cache.storage,
                                                   envelope.max_visible_keys);
    const auto launch_reduce   = [&]<bool Int8, bool MultiBatch, bool Masked, bool Offset>() {
        const dim3 grid(Geometry::QHeads, div_up(kCausalHeadDim, kDChunk),
                          invocation.width * invocation.batch_size);
        causal_attention_small_t_reduce_output_kernel<Geometry, kDChunk, Int8, MultiBatch, Masked,
                                                        Offset><<<grid, kReduceBlock, 0, stream>>>(
            static_cast<const float*>(partial_acc.data), static_cast<const float*>(partial_m.data),
            static_cast<const float*>(partial_l.data), static_cast<const std::int32_t*>(pos.data),
            invocation.valid_columns
                  ? static_cast<const std::int32_t*>(invocation.valid_columns->data)
                  : nullptr,
            invocation.width, invocation.full_width, invocation.column_begin, invocation.batch_size,
            splits, rk4_splits, static_cast<__nv_bfloat16*>(out.data));
    };
    const auto launch_profile = [&]<bool Int8, bool MultiBatch, bool Masked>() {
        if (invocation.column_begin == 0)
            launch_reduce.template operator()<Int8, MultiBatch, Masked, false>();
        else
            launch_reduce.template operator()<Int8, MultiBatch, Masked, true>();
    };
    const auto launch_for_storage = [&]<bool Int8>() {
        if (invocation.batch_size == 1) {
            if (invocation.valid_columns)
                launch_profile.template operator()<Int8, false, true>();
            else
                launch_profile.template operator()<Int8, false, false>();
        } else if (invocation.valid_columns)
            launch_profile.template operator()<Int8, true, true>();
        else
            launch_profile.template operator()<Int8, true, false>();
    };
    // Only the int8 family (int8-g64, rk8v4, rk4v4) reaches this launcher now.
    launch_for_storage.template operator()<true>();
    CUDA_CHECK(cudaGetLastError());
}

void causal_attention_small_t_launch(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& pos,
    const Tensor& valid_columns, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    CausalAttentionExecutionEnvelope envelope, std::int32_t column_begin, std::int32_t width,
    std::int32_t multiprocessor_count, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream, const Tensor& ancestor_masks) {
    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        causal_attention_small_t_k8v4_launch(q, k, v, pos, valid_columns, table_rows, scale, cache,
                                             envelope, column_begin, width, multiprocessor_count,
                                             partial_acc, partial_m, partial_l, out, stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        causal_attention_small_t_fp8_launch(q, k, v, pos, valid_columns, table_rows, scale, cache,
                                            envelope, column_begin, width, multiprocessor_count,
                                            partial_acc, partial_m, partial_l, out, stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        causal_attention_small_t_nvfp4_launch(q, k, v, pos, valid_columns, table_rows, scale, cache,
                                              envelope, column_begin, width, multiprocessor_count,
                                              partial_acc, partial_m, partial_l, out, stream);
        return;
    }
    const CausalSmallTInvocation invocation{
        .valid_columns        = valid_columns.data == nullptr ? nullptr : &valid_columns,
        .table_rows           = &table_rows,
        .ancestor_masks       = ancestor_masks.data == nullptr ? nullptr : &ancestor_masks,
        .full_width           = q.ne[2],
        .column_begin         = column_begin,
        .width                = width,
        .batch_size           = q.ne[3],
        .multiprocessor_count = multiprocessor_count,
    };
    if (q.ne[1] == CausalD256H24Kv4::QHeads) {
        causal_attention_small_t_launch_for<CausalD256H24Kv4>(
            q, true, k.data, v.data, pos, scale, cache, invocation, envelope, partial_acc,
            partial_m, partial_l, out, stream);
        return;
    }
    causal_attention_small_t_launch_for<CausalD256H16Kv2>(q, true, k.data, v.data, pos, scale,
                                                          cache, invocation, envelope, partial_acc,
                                                          partial_m, partial_l, out, stream);
}

void causal_attention_cached_small_t_launch(const Tensor& q, const Tensor& pos, float scale,
                                            const PagedKVLayerView& cache,
                                            CausalAttentionExecutionEnvelope envelope,
                                            std::int32_t multiprocessor_count,
                                            Tensor& partial_acc, Tensor& partial_m,
                                            Tensor& partial_l, Tensor& out, cudaStream_t stream) {
    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        causal_attention_cached_small_t_k8v4_launch(q, pos, scale, cache, envelope, partial_acc,
                                                    partial_m, partial_l, out, stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        causal_attention_cached_small_t_fp8_launch(q, pos, scale, cache, envelope, partial_acc,
                                                   partial_m, partial_l, out, stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        causal_attention_cached_small_t_nvfp4_launch(q, pos, scale, cache, envelope, partial_acc,
                                                     partial_m, partial_l, out, stream);
        return;
    }
    const CausalSmallTInvocation invocation{
        .valid_columns = nullptr,
        .table_rows    = nullptr,
        .full_width    = q.ne[2],
        .column_begin  = 0,
        .width         = q.ne[2],
        .batch_size    = 1,
        .multiprocessor_count = multiprocessor_count,
    };
    const PagedKVBatchLayerView batch_cache = single_row_paged_kv_batch_view(cache);
    if (q.ne[1] == CausalD256H24Kv4::QHeads) {
        causal_attention_small_t_launch_for<CausalD256H24Kv4>(
            q, false, nullptr, nullptr, pos, scale, batch_cache, invocation, envelope,
            partial_acc, partial_m, partial_l, out, stream);
        return;
    }
    causal_attention_small_t_launch_for<CausalD256H16Kv2>(
        q, false, nullptr, nullptr, pos, scale, batch_cache, invocation, envelope, partial_acc,
        partial_m, partial_l, out, stream);
}

} // namespace ninfer::ops::detail
