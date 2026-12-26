#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/operands.h"
#include "ops/softmax_attention/common/causal_partition.h"
#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr int kGroupedPrefillMaxWidth = 256;
} // namespace

Bf16KvCausalPlan make_bf16_kv_causal_plan(int heads, int width, int batch,
                                          CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count, int sliding_window) {
    if (multiprocessor_count <= 0 || bf16_kv_head_dim(heads) == 0 || width < 1 || batch < 1 ||
        batch > 8 || (batch > 1 && width > 16) || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys || sliding_window < 0 ||
        static_cast<std::uint32_t>(sliding_window) > kCausalAttentionMaximumVisibleKeys)
        throw std::invalid_argument("BF16 attention: invalid plan inputs");
    const int kv_heads = bf16_kv_kv_heads(heads), group = heads / kv_heads;
    const auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const int visible   = envelope.max_visible_keys;
    if (width > kGroupedPrefillMaxWidth) {
        // Tiled128 was measured for the [256,16,2] geometry only.
        const auto instance =
            heads == 16 && width >= 1024 && width % 128 == 0 && visible - width >= 8192
                ? Bf16KvInstance::Tiled128
                : Bf16KvInstance::Tiled64;
        Bf16KvPartition partition{};
        partition.sliding_window = sliding_window;
        return {instance, partition, heads, width, batch, envelope};
    }
    const int rows                  = width * group;
    const bool wide_d128 = heads == 32 && kv_heads == 2 && bf16_kv_head_dim(heads) == 128;
    const auto instance =
        width == 1   ? Bf16KvInstance::GroupedDecode
        : rows <= 32 ? Bf16KvInstance::Grouped32
        : wide_d128 && rows == 80  ? Bf16KvInstance::Grouped80
        : wide_d128 && rows == 96  ? Bf16KvInstance::Grouped96
        : wide_d128 && rows == 112 ? Bf16KvInstance::Grouped112
        : wide_d128 && rows <= 256 ? Bf16KvInstance::Grouped128
                                   : Bf16KvInstance::Grouped64;
    const auto description          = bf16_kv_instance_description(instance);
    const int tiles                 = ceil_div(rows, description.query_rows);
    const int independent_tiles     = batch * kv_heads * tiles;
    const bool many_memory_tiles    = description.query_rows == 32 && independent_tiles >= 16;
    const bool multiple_query_tiles = tiles > 1;
    const std::int64_t sms          = multiprocessor_count;
    // Small queries permit up to six CTAs per SM, with a half-SM-count split budget per
    // independent query tile. Wider prefill targets two CTAs per SM to limit partial traffic.
    // The wider D128 tiles run one CTA per SM (register-bound), so two CTAs per SM is two
    // full waves rather than one co-resident wave; one SM's worth of splits avoids doubling
    // the per-CTA Q staging, partial epilogue and merge traffic.
    const int split_budget = description.query_rows >= 80 ? static_cast<int>(sms) : 2 * sms;
    const auto long_ctas = width <= 128 / group && (many_memory_tiles || multiple_query_tiles)
                               ? std::clamp((sms / 2) * independent_tiles, 2 * sms, 6 * sms)
                               : split_budget;
    Bf16KvPartition partition{1, causal_partition_target(split_budget, independent_tiles),
                              causal_partition_target(long_ctas, independent_tiles),
                              description.key_rows, sliding_window};
    // The envelope bounds the largest live row. Other batch rows may be shorter. A sliding
    // window bounds the partitioned key range instead (Bf16KvPartition::max_range): at most
    // width + window + one key tile, so at long contexts the split capacity, and the workspace,
    // follow the window rather than the context. A row's range is at least min(p + 1, window).
    int low = batch == 1 ? static_cast<int>(envelope.min_visible_keys) : 1;
    if (sliding_window > 0) low = std::min(low, sliding_window);
    const int high = partition.max_range(visible, width);
    partition.capacity =
        std::max(partition.interval_capacity(low, std::min(high, 32767), partition.normal_target),
                 partition.interval_capacity(std::max(low, 32768), high, partition.long_target));
    return {instance, partition, heads, width, batch, envelope};
}

std::size_t bf16_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope,
                                    int multiprocessor_count, int sliding_window) {
    std::size_t maximum = 0;
    // Tiled append and cached launches write directly to the output. Only grouped
    // launches allocate split partials, including in intervals spanning both routes.
    const int last_grouped = std::min(max_width, kGroupedPrefillMaxWidth);
    for (int width = min_width; width <= last_grouped; ++width) {
        const auto plan = make_bf16_kv_causal_plan(heads, width, batch, envelope,
                                                   multiprocessor_count, sliding_window);
        WorkspaceLayoutBuilder layout;
        (void)allocate_causal_partials(layout, heads, width, plan.partition.capacity, batch,
                                       bf16_kv_head_dim(heads));
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

} // namespace ninfer::ops::detail
