#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/rotation.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/lora.h"
#include "ninfer/ops/lora.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/frontend/graft.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/context_rows.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/lossy/scout_plan.h"
#include "models/qwen3_5/lossy_options.h"
#include "ninfer/ops/attention_key_mass.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/execution/workspace.h"
#include "core/device.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/draft_tree.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/speculative_round.h"
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::models::qwen3_5::detail {
namespace {

using execution::dimension;

// Only the K8I4 cache has been qualified for lookup, before its values were stored rotated.
template <typename Storage>
bool lookup_cache(Storage storage) {
#if defined(NINFER_SM70)
    if constexpr (requires { Storage::Int8KeyInt4Value; }) {
        return storage == Storage::Int8KeyInt4Value;
    }
#endif
    return false;
}

// Whether every layer of a Qwen3.5-family target verifies `drafts` drafts as a tree: its attention
// has a tree route at that width and cache, and its recurrent layers record a tree.
bool target_verifies_tree(const execution::Parameters& parameters, KvCacheStorage storage,
                          std::uint32_t drafts) {
    const TextConfig& text = parameters.model.config().text;
    if (!text.attention ||
        !ops::causal_softmax_attention_tree_supported({dimension(text.attention->head_dim),
                                                       dimension(text.attention->num_attention_heads),
                                                       dimension(text.attention->num_key_value_heads)},
                                                      storage, static_cast<std::int32_t>(drafts) + 1)) {
        return false;
    }
    return std::ranges::all_of(parameters.text.layers, [](const execution::BlockParameters& block) {
        const auto* gdn = std::get_if<execution::GdnParameters>(&block.mixer);
        return gdn == nullptr || execution::gdn_projection_takes_tree(*gdn);
    });
}

// DFlash2 tree verification (ninfer/ops/draft_tree.h, SpeculativeOptions::draft_tree): Muse Glimmer
// with a BF16 or k8i4 cache at any width, and Qwen3.8-27B with an rk4v4 cache at 3 to 7 drafts, on one
// device (the cache compaction's).
bool draft_tree_enabled(const EngineOptions& options, const execution::Parameters& parameters) {
    using Mode       = SpeculativeOptions::DraftTree;
    const Mode mode  = options.speculative.draft_tree;
    if (mode == Mode::Off) { return false; }
    const std::uint32_t adaptive = options.speculative.adaptive_draft_tokens;
    const bool target_supported =
        parameters.model.config().text.glimmer
            ? options.kv_cache == KvCacheStorage::BFloat16 ||
                  options.kv_cache == KvCacheStorage::Int8KeyInt4Value
            : target_verifies_tree(parameters, options.kv_cache, options.speculative.draft_tokens) &&
                  (adaptive == 0 || target_verifies_tree(parameters, options.kv_cache, adaptive));
    const bool supported = options.speculative.backend == SpeculativeBackend::DFlash2 &&
                           options.devices.size() <= 1 && options.kv_layers.empty() && target_supported;
    if (mode == Mode::On && !supported) {
        throw std::invalid_argument(
            "--draft-tree on needs --spec dflash2 on one device, and either Muse Glimmer with the bf16 "
            "or k8i4 KV cache or Qwen3.8-27B with the rk4v4 KV cache and 3 to 7 draft tokens");
    }
    return supported;
}

namespace workspace = execution::workspace;

constexpr std::size_t kMiB        = 1024ULL * 1024ULL;
constexpr std::size_t kArenaAlign = 256ULL;

enum class GdnWorkspacePath : std::uint8_t {
    Prefill,
    Snapshot,
    ReplayRecord,
};

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

template <class ProfileAllowance>
std::size_t graph_topology_allowance(const std::vector<GraphExecutionProfile>& profiles,
                                     ProfileAllowance&& profile_allowance, const char* label) {
    std::vector<std::pair<std::uint32_t, std::size_t>> classes;
    for (const GraphExecutionProfile profile : profiles) {
        const std::size_t allowance = profile_allowance(profile);
        const auto existing = std::find_if(classes.begin(), classes.end(), [&](const auto& entry) {
            return entry.first == profile.topology_class;
        });
        if (existing == classes.end()) {
            classes.emplace_back(profile.topology_class, allowance);
        } else {
            existing->second = std::max(existing->second, allowance);
        }
    }

    std::size_t total = 0;
    for (const auto& [topology_class, allowance] : classes) {
        (void)topology_class;
        total = checked_add(total, allowance, label);
    }
    return total;
}

TensorLayout add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

// The scout scratch exists only where the scout can run: lossy prefill on with the select
// strategy (the summary strategy rewrites the prompt before the Program sees it), one device, a
// generating (not scoring) Program.
bool scout_planned(const SequencePlanImpl& plan) {
    return plan.lossy_prefill.enabled() && plan.lossy_prefill.strategy == LossyStrategy::Select &&
           !plan.parameters->text.split_execution() && !plan.causal_scoring;
}

// The layers whose KV a sliding ring holds (state/sliding_kv_ring.h), as indices into the attention layers: the
// sliding-window layers of a model that has them (Muse Glimmer), on one device, once the rings of every state
// slot take fewer pages than one full context would. Below that the paged cache is the smaller one.
struct SlidingRingPlan {
    std::vector<bool> layers;
    std::optional<qwen3_5::SlidingKVRingSpec> spec;
};

SlidingRingPlan plan_sliding_ring(const SequencePlanImpl& plan, std::int32_t state_slots) {
    const auto& config = plan.parameters->model.config().text;
    SlidingRingPlan out;
    if (!config.glimmer || plan.parameters->text.split_execution() || !plan.kv_layers.empty()) {
        return out;
    }
    const std::vector<bool>& sliding = config.glimmer->sliding;
    const auto ringed = static_cast<std::uint32_t>(std::count(sliding.begin(), sliding.end(), true));
    // Every Glimmer layer is an attention layer, so the text layer is the attention index.
    if (ringed == 0 || ringed == sliding.size() || sliding.size() != config.full_attention_layers) {
        return out;
    }
    const std::uint32_t widest_round = std::max(
        {max_verify_drafts(plan.round_shapes) + 1U, plan.ngram_draft_tokens + 1U,
         plan.scoring_decode_window});
    const qwen3_5::SlidingKVRingSpec spec{
        .layers   = ringed,
        .window   = config.glimmer->sliding_window,
        .pass     = std::max(std::min(plan.prefill_chunk, plan.capacity), widest_round),
        .capacity = plan.capacity,
        .slots    = state_slots,
        .kv_heads = dimension(config.attention->num_key_value_heads),
        .head_dim = dimension(config.attention->head_dim),
        .storage  = plan.kv_storage,
    };
    if (static_cast<std::uint64_t>(spec.pages_per_slot()) * static_cast<std::uint64_t>(state_slots) >=
        page_count(plan.capacity)) {
        return out;
    }
    out.layers = sliding;
    out.spec   = spec;
    return out;
}

PersistentLayout persistent_layout(const SequencePlanImpl& plan) {
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;

    if (!plan.context_cache.device_state_slots) {
        throw std::logic_error("Qwen3.5 context cache options are not normalized");
    }
    const std::int32_t state_image_slots = checked_i32(
        static_cast<std::uint64_t>(plan.max_concurrency) + *plan.context_cache.device_state_slots,
        "Qwen3.5 StateImage slot count exceeds int32");
    const auto effective_prefill_chunk =
        static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity));
    const std::uint32_t logical_pages  = page_count(plan.capacity);
    const std::uint32_t physical_pages = plan.main_page_groups;
    const std::uint64_t mtp_extra_pages =
        plan.features.mtp()
            ? static_cast<std::uint64_t>(plan.max_concurrency) *
                  ((static_cast<std::uint64_t>(plan.draft_window - 1U) + kPagedKVPageSize - 1U) /
                   static_cast<std::uint32_t>(kPagedKVPageSize))
            : 0ULL;
    const std::uint32_t mtp_physical_pages = static_cast<std::uint32_t>(
        checked_i32(static_cast<std::uint64_t>(physical_pages) + mtp_extra_pages,
                    "MTP Paged KV physical pages exceed int32"));
    // One layout per device. A stage's layers keep their KV planes and recurrent state on the
    // stage's device; everything else -- round state, prefill buffers, the head's inputs, MTP and
    // DFlash state -- is rank 0's, so builder 0 carries all of it.
    const std::size_t ranks = parameters.text.rank_count;
    std::vector<LayoutBuilder> builders(ranks);
    std::vector<LayoutBuilder*> builder_pointers;
    for (LayoutBuilder& each : builders) { builder_pointers.push_back(&each); }
    LayoutBuilder& builder = builders.front();

    std::vector<std::size_t> attention_layer_rank;
    std::vector<qwen3_5::StateImageShard> state_shards;
    if (ranks == 1) {
        // A model without Linear Attention layers (Muse Glimmer) has no shard.
        if (config.linear_attention_layers != 0) {
            state_shards.push_back({.rank = 0, .first_layer = 0, .layers = config.linear_attention_layers});
        }
    } else {
        std::uint32_t gdn_index = 0;
        for (std::size_t layer = 0; layer < parameters.text.layers.size(); ++layer) {
            const std::size_t rank = parameters.text.layers[layer].rank;
            if (config.layer_types[layer] == MixerKind::FullAttention) {
                attention_layer_rank.push_back(rank);
                continue;
            }
            if (!state_shards.empty() && state_shards.back().rank == rank) {
                ++state_shards.back().layers;
            } else {
                state_shards.push_back({.rank = rank, .first_layer = gdn_index, .layers = 1});
            }
            ++gdn_index;
        }
    }

    const SlidingRingPlan ring = plan_sliding_ring(plan, state_image_slots);
    PersistentLayout out;
    out.decoder = qwen3_5::plan_decoder_state(
        builder_pointers,
        qwen3_5::DecoderStateSpec{
            .full_attention_layers     = config.full_attention_layers,
            .mtp_layers                = 1,
            .capacity                  = plan.capacity,
            .kv_heads                  = dimension(config.attention->num_key_value_heads),
            .attention_head_dim        = dimension(config.attention->head_dim),
            .kv_storage                = plan.kv_storage,
            .text_layer_storage        = plan.kv_layers,
            .enable_mtp                = plan.features.mtp(),
            .kv_table_rows             = static_cast<std::int32_t>(plan.max_concurrency),
            .text_physical_page_groups = physical_pages,
            .mtp_physical_page_groups  = mtp_physical_pages,
            .text_layer_rank           = std::move(attention_layer_rank),
            .text_ring_layers          = ring.layers,
        });
    qwen3_5::StateImageSpec state_image_spec{
        .linear =
            {
                .layers        = config.linear_attention_layers,
                .conv_channels = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                .conv_width  = (config.gdn ? dimension(config.gdn->linear_conv_kernel_dim - 1) : 0),
                .value_heads = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                .value_head_dim = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
                .key_head_dim   = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                .slot_count     = state_image_slots,
                .conv_dtype     = DType::BF16,
                .recurrent_dtype = plan.features.gdn_state_fp16 ? DType::FP16 : DType::FP32,
            },
        .hidden       = dimension(config.hidden_size),
        .sliding_ring = ring.spec,
    };
    {
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            state_image_spec.dflash_local = qwen3_5::DFlashLocalStateSpec{
                .layers   = draft->local_layer_count(),
                .capacity = draft->sliding_window.value_or(0),
                .kv_heads = dimension(draft->attention.num_key_value_heads),
                .head_dim = dimension(draft->attention.head_dim),
            };
        }
    }
    out.state_images =
        qwen3_5::plan_state_image_device_pool(builder_pointers, state_shards, state_image_spec);
    // Every per-round buffer below holds the widest round family; a round views it at its own
    // width.
    const std::uint32_t verify_drafts = max_verify_drafts(plan.round_shapes);
    // Replay records hold Linear Attention state; a model without such layers (Muse Glimmer)
    // verifies with nothing to record or fold.
    const std::uint32_t record_width =
        config.linear_attention_layers == 0
            ? 0U
            : replay_record_width(plan.speculative_backend, verify_drafts, plan.causal_scoring,
                                  plan.scoring_decode_window);
    if (record_width != 0) {
        // A stage records only the GDN layers it holds, in its own device's memory.
        for (std::size_t shard = 0; shard < state_shards.size(); ++shard) {
            GdnReplayRecordLayout records = plan_gdn_replay_records(
                *builder_pointers[state_shards[shard].rank],
                GdnReplayRecordSpec{
                    .layers          = static_cast<std::int32_t>(state_shards[shard].layers),
                    // Only drafting rounds record, and they take at most kMaximumDraftingConcurrency
                    // lanes (resolved_mtp_batch_window refuses drafting widths above it).
                    .record_capacity = static_cast<std::int32_t>(
                        std::min(plan.max_concurrency, kMaximumDraftingConcurrency)),
                    .width           = static_cast<std::int32_t>(record_width),
                    .conv_channels   = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                    .qk_heads = (config.gdn ? dimension(config.gdn->linear_num_key_heads) : 0),
                    .value_heads =
                        (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                    .key_dim   = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                    .value_dim = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
                });
            if (shard == 0) {
                out.replay_records = std::move(records);
            } else {
                out.extra_replay_records.push_back(std::move(records));
            }
        }
    }
    {
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            DFlashPersistentLayout& dflash = out.dflash.emplace();
            if (draft->full_layer_count() != 0) {
                const PagedKVStorageLayout full_storage = paged_kv_storage_layout(
                    KvCacheStorage::BFloat16, dimension(draft->attention.head_dim));
                KVPageGeometry full_geometry{
                    .page_tokens        = kPagedKVPageSize,
                    .device_plane_order = PagedKVPlaneOrder::HeadMajor,
                    .planes =
                        {
                            {full_storage.key.data_dtype, full_storage.key.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                            {full_storage.value.data_dtype, full_storage.value.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                        },
                };
                const auto planes = full_geometry.planes;
                for (std::uint32_t layer = 1; layer < draft->full_layer_count(); ++layer) {
                    full_geometry.planes.insert(full_geometry.planes.end(), planes.begin(),
                                                planes.end());
                }
                dflash.full = qwen3_5::PagedKVCacheLayout{
                    .pages = plan_device_kv_page_pool(
                        builder, DeviceKVPagePoolSpec{.page_group_count = physical_pages,
                                                      .geometry = std::move(full_geometry)}),
                    .execution_tables = {plan_kv_execution_tables(
                        builder,
                        KVExecutionTableSpec{
                            .logical_page_capacity = logical_pages,
                            .table_rows = static_cast<std::int32_t>(plan.max_concurrency),
                        })},
                    .layers      = draft->full_layer_count(),
                    .max_context = plan.capacity,
                    .kv_heads    = dimension(draft->attention.num_key_value_heads),
                    .head_dim    = dimension(draft->attention.head_dim),
                    .storage     = KvCacheStorage::BFloat16,
                };
            }
            dflash.prefill_features = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                 effective_prefill_chunk},
                "DFlash prefill target features");
            dflash.prefill_positions = add_tensor(builder, DType::I32, {effective_prefill_chunk},
                                                  "DFlash prefill target positions");
            dflash.pending_features  = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                  static_cast<std::int32_t>(verify_drafts + 1U),
                  static_cast<std::int32_t>(plan.max_concurrency)},
                "DFlash pending target features");
        }
    }

    out.round = qwen3_5::begin_round_state_layout(
        builder, qwen3_5::RoundStateSpec{.hidden             = dimension(config.hidden_size),
                                         .output_rows        = dimension(config.vocab_size),
                                         .batch_capacity     = plan.max_concurrency,
                                         .draft_window       = verify_drafts,
                                         .backend            = plan.speculative_backend,
                                         .causal_scoring     = plan.causal_scoring,
                                         .score_decode_width = plan.scoring_decode_window,
                                         .draft_context_rows = plan.draft_context_rows,
                                         .mtp_plain_rounds   = mtp_plain_rounds(plan),
                                         .draft_tree         = plan.draft_tree,
                                         .lookup_width       = standalone_lookup_width(plan)});
    out.prefill_hidden =
        add_tensor(builder, DType::BF16, {dimension(config.hidden_size), effective_prefill_chunk},
                   "step prefill hidden");
    if (plan.causal_scoring) {
        out.score_hidden =
            add_tensor(builder, DType::BF16,
                       {dimension(config.hidden_size), static_cast<std::int32_t>(kCausalScoreTile)},
                       "causal score hidden staging");
    }
    qwen3_5::complete_round_state_layout(builder, out.round);
    if (!plan.causal_scoring) {
        out.grammar_masks =
            add_tensor(builder, DType::I32,
                       {dimension((parameters.model.resources().public_token_count + 31) / 32),
                        static_cast<std::int32_t>(verify_drafts + 1U),
                        static_cast<std::int32_t>(plan.max_concurrency)},
                       "grammar token masks");
        out.token_counts        = add_tensor(builder, DType::I32,
                                             {dimension(parameters.model.resources().public_token_count),
                                              static_cast<std::int32_t>(plan.max_concurrency)},
                                             "sampling token counts");
        const auto config_words = static_cast<std::int32_t>(
            (sizeof(ops::SamplingConfig) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t));
        out.sampling_config = add_tensor(
            builder, DType::I32, {config_words, static_cast<std::int32_t>(plan.max_concurrency)},
            "sampling config");
    }
    if (scout_planned(plan)) {
        // Keys and scores for every token the Program can hold: an uncached span is at most the
        // whole context (2 KB/token of keys at 27B, so 256 MiB at 128K).
        ScoutLayout& scout = out.scout.emplace();
        scout.filter_layer = plan.lossy_prefill.filter_layer;
        scout.gdn_layers   = scout_gdn_layers(config.layer_types, scout.filter_layer);
        const auto capacity = checked_i32(plan.capacity, "scout key capacity exceeds int32");
        scout.filter_keys   = add_tensor(builder, DType::BF16,
                                         {dimension(config.attention->head_dim),
                                          dimension(config.attention->num_key_value_heads), capacity},
                                         "lossy scout filter-layer keys");
        scout.last_queries  = add_tensor(
            builder, DType::BF16,
            {dimension(config.attention->head_dim),
             dimension(config.attention->num_attention_heads),
             checked_i32(plan.lossy_prefill.query_rows, "scout query rows exceed int32")},
            "lossy scout query rows");
        scout.scores = add_tensor(builder, DType::FP32, {capacity}, "lossy scout key scores");
        if (scout.gdn_layers != 0) {
            LinearAttentionStatePoolSpec saved = state_image_spec.linear;
            saved.layers                       = scout.gdn_layers;
            saved.slot_count                   = 1;
            scout.gdn_state = plan_linear_attention_state_pool(builder, saved);
        }
    }
    out.bytes = builder.finish(kArenaAlign, "persistent layout");
    for (std::size_t rank = 1; rank < ranks; ++rank) {
        out.extra_rank_bytes.push_back(builders[rank].finish(
            kArenaAlign, ("persistent layout, device " + std::to_string(rank)).c_str()));
    }
    out.kv_payload_bytes =
        out.decoder.kv_payload_bytes() + (out.dflash ? out.dflash->kv_payload_bytes() : 0) +
        (out.state_images.sliding_ring ? out.state_images.sliding_ring->payload_bytes() : 0);
    // Only Main KV pages fund an overlay Vision window, and only on page-major planes, where a page
    // run is one contiguous block per plane.
    if (out.decoder.text_kv.pages.spec.geometry.device_plane_order == PagedKVPlaneOrder::PageMajor) {
        for (const DeviceKVPlaneLayout& plane : out.decoder.text_kv.pages.planes) {
            if (plane.rank != 0) { continue; }
            out.lendable_kv_end_bytes = std::max(
                out.lendable_kv_end_bytes, plane.storage.region.offset + plane.storage.region.bytes);
        }
    }
    return out;
}

WorkspacePlan build_workspace_plan(const SequencePlanImpl& plan) {
    const DeviceExecutionView device_execution{nullptr, plan.multiprocessor_count};
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;

    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        plan.draft_window >= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk  = static_cast<std::int32_t>(chunk_u32);
    const auto drafts = static_cast<std::int32_t>(plan.draft_window);
    const auto verify = drafts + 1;
    const ops::CausalAttentionExecutionEnvelope text_envelope{1, plan.capacity};

    const auto matrix  = [](WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                           std::int32_t tokens) { (void)layout.alloc(dtype, {rows, tokens}); };
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };

    const auto text_common_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        // Vision takes three RoPE axes. Text prefill takes one whenever its positions are explicit
        // or offset by rope_delta (TextContext::prefill_impl): a compacted lossy prompt, a
        // replayed or imported gapped prompt, or a caller's explicit positions. Its 4 bytes a column
        // are planned for every text prefill, so the plan covers every prompt the chunk accepts.
        const std::int32_t rope_axes = plan.features.vision ? 3 : 1;
        (void)workspace::text_prefill_roots(layout, config, tokens, rope_axes,
                                            plan.features.vision ? tokens : 0,
                                            plan.features.overlay_vision());
    };
    const auto linear_scratch = [&](WorkspaceLayoutBuilder& layout,
                                    const execution::LinearParameters& p, int first, int last) {
        scratch(layout, execution::rotated_workspace_bytes(
                            p.hadamard_signs, p.weight.k, last,
                            ops::linear_workspace_capacity_bytes(
                                p.weight.qtype, p.weight.n, p.weight.k, p.policy, first, last)));
    };
    // A mixer's output projection (execution::linear_add): `prefill` sizes it for the prefill-phase
    // policy the call runs with (ops::prefill_phase_policy, whose cuBLAS gate is
    // kCublasPrefillNarrowMinTokens), decode and verify for the weight's own.
    const auto add_scratch = [&](WorkspaceLayoutBuilder& layout,
                                 const execution::LinearParameters& p, int first, int last,
                                 bool prefill) {
        const ops::LinearPolicy policy = prefill ? ops::prefill_phase_policy(p.policy) : p.policy;
        scratch(layout, execution::rotated_workspace_bytes(
                            p.hadamard_signs, p.weight.k, last,
                            ops::linear_add_workspace_capacity_bytes(
                                p.weight.qtype, p.weight.n, p.weight.k, policy, first, last)));
    };
    // LoRA adapters (Parameters::lora): each site's Op scratch, taken while its projection's
    // outputs are alive and after the projection's own workspace is released.
    const execution::LoraParameters* lora = parameters.lora.get();
    const auto lora_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t sections,
                                  std::uint64_t k, std::int32_t last) {
        if (lora == nullptr) { return; }
        scratch(layout, ops::lora_workspace_bytes(sections * lora->rank, dimension(k), last));
    };
    // `layers` is the model's own parameters everywhere but the int4 scout (scout_a4_layers).
    const auto target_layers = [&](WorkspaceLayoutBuilder& layout,
                                   std::span<const execution::BlockParameters> layers,
                                   std::int32_t first, std::int32_t last, TextPhase phase,
                                   GdnWorkspacePath path, std::int32_t batch_size,
                                   std::int32_t min_width, std::int32_t max_width,
                                   ops::CausalAttentionExecutionEnvelope envelope) {
        // Prefill-phase calls open the cuBLAS route from kCublasPrefillNarrowMinTokens (65 on
        // sm_70): size their projections for the policy they run with, or a chunk of 65-128
        // columns would plan no route scratch and every such call would fall back.
        const bool prefill = phase == TextPhase::Prefill;
        {
            auto loop = layout.scope();
            (void)workspace::glimmer_layer_hidden(layout, config, last);
            for (const auto& block : layers) {
                {
                    auto stage = layout.scope();
                    if (const auto* attention =
                            std::get_if<execution::AttentionParameters>(&block.mixer)) {
                        (void)workspace::text_attention_projection(layout, config, last);
                        scratch(layout, execution::attention_projection_workspace_bytes(
                                            *attention, first, last, prefill));
                        lora_scratch(layout, 3, config.hidden_size, last);
                        (void)workspace::text_attention_results(layout, config, last);
                        // A per-layer cache plans the largest of its text layers' workspaces; the
                        // MTP layer's attention (base storage) is sized with the MTP rounds below.
                        const std::vector<KvCacheStorage> text_storages =
                            plan.kv_layers.empty() ? std::vector<KvCacheStorage>{plan.kv_storage}
                                                   : target_kv_storages(plan.kv_layers);
                        std::size_t attention_bytes = 0;
                        for (const KvCacheStorage storage : text_storages) {
                            attention_bytes = std::max(
                                attention_bytes,
                                ops::causal_softmax_attention_workspace_capacity_bytes(
                                    {dimension(config.attention->head_dim),
                                     dimension(config.attention->num_attention_heads),
                                     dimension(config.attention->num_key_value_heads)},
                                    storage, envelope, batch_size, min_width, max_width,
                                    device_execution));
                        }
                        scratch(layout, attention_bytes);
                        add_scratch(layout, attention->output, first, last, prefill);
                        lora_scratch(layout, 1, config.attention->query_width(), last);
                    } else {
                        const auto& gdn = std::get<execution::GdnParameters>(block.mixer);
                        (void)workspace::gdn_control(layout, config, last);
                        scratch(layout, ops::gdn_norm_gating_proj_workspace_capacity_bytes(
                                            dimension(config.gdn->linear_num_value_heads),
                                            dimension(config.hidden_size), first, last));
                        (void)workspace::gdn_projection(layout, config, last);
                        if (path == GdnWorkspacePath::Snapshot) {
                            scratch(layout, execution::gdn_snapshot_workspace_bytes(
                                                gdn, *config.gdn, batch_size, min_width, max_width));
                        } else if (path == GdnWorkspacePath::ReplayRecord) {
                            scratch(layout, execution::gdn_record_workspace_bytes(
                                                gdn, *config.gdn, batch_size, min_width, max_width));
                        } else {
                            (void)workspace::gdn_prefill_conv(layout, config, last);
                            scratch(layout, execution::gdn_projection_workspace_bytes(gdn, first, last,
                                                                                      prefill));
                        }
                        (void)workspace::gdn_recurrent_output(layout, config, last);
                        if (path == GdnWorkspacePath::Prefill) {
                            scratch(layout,
                                    ops::gated_delta_net_workspace_capacity_bytes(
                                        dimension(config.gdn->linear_num_key_heads),
                                        dimension(config.gdn->linear_num_value_heads), first, last));
                        }
                        (void)workspace::gdn_normalized_output(layout, config, last);
                        add_scratch(layout, gdn.output, first, last, prefill);
                        lora_scratch(layout, 1, config.gdn->value_width(), last);
                    }
                }
                auto stage = layout.scope();
                (void)workspace::post_mixer_hidden(layout, config, last);
                (void)workspace::glimmer_ffn_output(layout, config, last);
                scratch(layout, execution::ffn_workspace_bytes(block.ffn, first, last, false,
                                                               phase == TextPhase::Verify, prefill));
                if (lora != nullptr) {
                    const auto* dense = std::get_if<execution::DenseParameters>(&block.ffn);
                    if (dense != nullptr && config.glimmer) {
                        // glimmer_mlp_tail keeps the fused SwiGLU: the down site's scratch is taken
                        // beside the activation it reads.
                        auto adapted            = layout.scope();
                        const std::int32_t width = dense->gate_up.weight.n / 2;
                        (void)layout.alloc(DType::BF16, {width, last});
                        lora_scratch(layout, 1, static_cast<std::uint64_t>(width), last);
                    } else if (dense != nullptr) {
                        scratch(layout, execution::lora_ffn_workspace_bytes(*dense, *lora, first, last, prefill));
                    } else {
                        scratch(layout, execution::moe_shared_lora_workspace_bytes(
                                            std::get<ops::SparseMoeWeights>(block.ffn), *lora, first, last));
                    }
                }
            }
        }
        if (!plan.causal_scoring) {
            linear_scratch(layout, parameters.text.output_head, first, last);
        }
    };
    const auto target_body = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                 std::int32_t last, TextPhase phase, GdnWorkspacePath path,
                                 std::int32_t batch_size, std::int32_t min_width,
                                 std::int32_t max_width,
                                 ops::CausalAttentionExecutionEnvelope envelope) {
        target_layers(layout, parameters.text.layers, first, last, phase, path, batch_size,
                      min_width, max_width, envelope);
    };
    const auto mtp_post_mixer = [&](WorkspaceLayoutBuilder& layout, int first, int last) {
        linear_scratch(layout, parameters.mtp->output, first, last);
        scratch(layout, execution::ffn_workspace_bytes(parameters.mtp->ffn, first, last, true));
    };
    // --draft-context-rows: the rows' FP32 scores and the hidden rotated for the Text output head,
    // released before the draft continues.
    const auto context_rows_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        if (plan.draft_context_rows == 0) { return; }
        auto rows = layout.scope();
        matrix(layout, DType::FP32, static_cast<std::int32_t>(plan.draft_context_rows), columns);
        const auto& head = parameters.text.output_head;
        scratch(layout,
                execution::rotated_workspace_bytes(head.hadamard_signs, head.weight.k, columns, 0));
    };
    const auto proposal_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        if (plan.proposal_head == ProposalHead::Optimized) {
            matrix(layout, DType::BF16, dimension(parameters.proposal->rows), columns);
            linear_scratch(layout, parameters.proposal->head, columns, columns);
            context_rows_scratch(layout, columns);
        } else {
            linear_scratch(layout, parameters.mtp->output_head, columns, columns);
        }
    };
    const auto mtp_stem = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                              bool preembedded) {
        (void)workspace::mtp_stem(layout, config, tokens, !preembedded);
        linear_scratch(layout, parameters.mtp->input_projection, 1, tokens);
    };
    const auto mtp_full_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope) {
        auto core = layout.scope();
        mtp_stem(layout, tokens, false);
        (void)workspace::mtp_attention_projection(layout, config, tokens);
        scratch(layout, execution::mtp_projection_workspace_bytes(parameters.mtp->projection,
                                                                  tokens, tokens));
        (void)workspace::mtp_attention_results(layout, config, tokens);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, envelope, 1, tokens, tokens, device_execution));
        (void)workspace::mtp_post_attention(layout, config, tokens);
        mtp_post_mixer(layout, tokens, tokens);
    };
    const auto mtp_full_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   bool build_proposal) {
        auto call = layout.scope();
        matrix(layout, DType::I32, 1, tokens);
        mtp_full_core(layout, tokens, envelope);
        if (build_proposal) {
            auto proposal = layout.scope();
            proposal_scratch(layout, 1);
        }
    };
    const auto mtp_prefill_chunk = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                       std::int32_t last, bool preembedded) {
        auto call = layout.scope();
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        {
            auto bulk = layout.scope();
            mtp_stem(layout, last, preembedded);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            scratch(layout, execution::mtp_kv_workspace_bytes(parameters.mtp->projection,
                                                              *config.attention, first, last));
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
        }
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, execution::mtp_query_gate_workspace_bytes(parameters.mtp->projection,
                                                                  *config.attention, 1, 1));
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::I32, 3, 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, text_envelope, 1, 1, 1, device_execution));
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        mtp_post_mixer(layout, 1, 1);
        proposal_scratch(layout, 1);
    };

    WorkspacePlan out;
    WorkspaceLayoutBuilder text_prefill;
    text_common_root(text_prefill, chunk);
    target_body(text_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                1, chunk, text_envelope);
    if (!plan.causal_scoring) {
        scratch(text_prefill,
                ops::sampling_workspace_capacity_bytes(
                    dimension(parameters.model.resources().public_token_count), 1, 1));
    }
    out.text_prefill = finish(text_prefill);

    if (plan.causal_scoring) {
        WorkspaceLayoutBuilder causal_score;
        matrix(causal_score, DType::BF16, dimension(config.vocab_size),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::I32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        linear_scratch(causal_score, parameters.text.output_head, 1, kCausalScoreTile);
        out.causal_score = finish(causal_score);

        // Each decode scoring width a call may use: T=1 runs the ordinary step (GDN snapshot),
        // wider windows the verify forward (GDN replay records). Both project the head in place.
        for (std::int32_t width = 1; width <= static_cast<std::int32_t>(plan.scoring_decode_window);
             ++width) {
            WorkspaceLayoutBuilder decode;
            matrix(decode, DType::BF16, dimension(config.hidden_size), width);
            target_body(decode, width, width, qwen3_5::TextPhase::Verify,
                        width == 1 ? GdnWorkspacePath::Snapshot : GdnWorkspacePath::ReplayRecord,
                        1, width, width, text_envelope);
            linear_scratch(decode, parameters.text.output_head, width, width);
            out.score_decode = std::max(out.score_decode, finish(decode));
        }
    }

    if (!plan.causal_scoring) {
        if (const auto lookup_columns = standalone_lookup_width(plan)) {
            const auto width = static_cast<std::int32_t>(lookup_columns);
            WorkspaceLayoutBuilder lookup;
            matrix(lookup, DType::BF16, dimension(config.hidden_size), width);
            target_body(lookup, 1, width, qwen3_5::TextPhase::Verify, GdnWorkspacePath::Snapshot, 1,
                        1, width, text_envelope);
            linear_scratch(lookup, parameters.text.output_head, 1, 1);
            out.ordinary_round = finish(lookup);
        }
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            WorkspaceLayoutBuilder ordinary;
            matrix(ordinary, DType::BF16, dimension(config.hidden_size), batch);
            target_body(ordinary, batch, batch, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::Snapshot, batch, 1, 1, text_envelope);
            scratch(ordinary,
                    ops::sampling_workspace_capacity_bytes(
                        dimension(parameters.model.resources().public_token_count), batch, batch));
            out.ordinary_round = std::max(out.ordinary_round, finish(ordinary));
        }
    }

    if (plan.features.mtp()) {
        WorkspaceLayoutBuilder mtp_prefill;
        text_common_root(mtp_prefill, chunk);
        target_body(mtp_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill,
                    1, 1, chunk, text_envelope);
        matrix(mtp_prefill, DType::I32, 1, chunk);
        if (plan.features.vision) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), chunk);
            (void)workspace::visual_scatter_indices(mtp_prefill, chunk);
        }
        mtp_prefill_chunk(mtp_prefill, 1, chunk, plan.features.vision);
        for (std::int32_t i = 1; i < drafts; ++i) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), 1);
            mtp_full_call(mtp_prefill, 1, text_envelope, true);
        }
        out.mtp_prefill = finish(mtp_prefill);

        // An n-gram copy round (mixed speculation, one lane) verifies the copy window's columns.
        const std::int32_t wide_drafts =
            std::max(drafts, static_cast<std::int32_t>(max_verify_drafts(plan.round_shapes)));
        const std::int32_t wide = wide_drafts + 1;
        WorkspaceLayoutBuilder mtp_batch;
        mtp_full_call(mtp_batch, wide, text_envelope, false);
        WorkspaceLayoutBuilder mtp_ar;
        mtp_full_call(mtp_ar, 1, text_envelope, true);
        WorkspaceLayoutBuilder mtp_align;
        mtp_full_call(mtp_align, 1, text_envelope, false);
        WorkspaceLayoutBuilder mtp_proposal;
        proposal_scratch(mtp_proposal, 1);
        const std::size_t accept = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            dimension(parameters.model.resources().public_token_count), drafts, wide_drafts, 1, 1);
        out.mtp_round = std::max({accept, finish(mtp_batch), finish(mtp_ar), finish(mtp_proposal)});
        out.ordinary_round = std::max(out.ordinary_round, finish(mtp_align));
        if (mtp_plain_rounds(plan)) {
            // A plain round of B rows advances the MTP head over its B tokens after the target
            // step, from the round's reset workspace.
            WorkspaceLayoutBuilder mtp_plain_align;
            mtp_full_call(mtp_plain_align, static_cast<std::int32_t>(plan.max_concurrency),
                          text_envelope, false);
            out.ordinary_round = std::max(out.ordinary_round, finish(mtp_plain_align));
        }

        // Only batches of at most kMaximumDraftingConcurrency lanes draft (resolved_mtp_batch_window);
        // wider ones run the plain round planned beside the ordinary step above.
        const auto drafting_batches = static_cast<std::int32_t>(
            std::min(plan.max_concurrency, kMaximumDraftingConcurrency));
        for (std::int32_t batch = 1; batch <= drafting_batches; ++batch) {
            const std::int32_t round_verify = batch == 1 ? wide : verify;
            const std::int32_t round_drafts = batch == 1 ? wide_drafts : drafts;
            const std::int32_t aggregate    = batch * round_verify;
            WorkspaceLayoutBuilder target;
            matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
            target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::ReplayRecord, batch, round_verify, round_verify,
                        text_envelope);

            const auto mtp_decode_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t width) {
                const std::int32_t tokens = batch * width;
                auto core                 = layout.scope();
                mtp_stem(layout, tokens, false);
                (void)workspace::mtp_attention_projection(layout, config, tokens);
                scratch(layout, execution::mtp_projection_workspace_bytes(
                                    parameters.mtp->projection, tokens, tokens));
                (void)workspace::mtp_attention_results(layout, config, tokens);
                scratch(layout,
                        ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, text_envelope, batch, width, width, device_execution));
                (void)workspace::mtp_post_attention(layout, config, tokens);
                mtp_post_mixer(layout, tokens, tokens);
            };

            WorkspaceLayoutBuilder alignment;
            mtp_decode_core(alignment, round_verify);
            WorkspaceLayoutBuilder ar;
            mtp_decode_core(ar, 1);
            WorkspaceLayoutBuilder proposal;
            proposal_scratch(proposal, batch);
            const std::size_t batch_accept =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                    dimension(parameters.model.resources().public_token_count), drafts,
                    round_drafts, batch, batch);
            out.mtp_round = std::max({out.mtp_round, finish(target), finish(alignment), finish(ar),
                                      finish(proposal), batch_accept});
        }
    }

    if (plan.features.masked_draft()) {
        {
            const auto* draft                  = &*parameters.model.config().draft;
            const auto dflash_context_capacity = [&](std::int32_t width, std::int32_t batch,
                                                     bool compact_input) {
                const auto tokens = width * batch;
                WorkspaceLayoutBuilder layout;
                if (compact_input) {
                    matrix(layout, DType::BF16,
                           dimension(config.hidden_size *
                                     std::uint64_t(draft->target_layer_ids.size())),
                           tokens);
                }
                if (draft->dflash2.has_value()) {
                    const auto local_width =
                        std::min(width, dimension(draft->sliding_window.value_or(0)));
                    (void)workspace::dflash_context(layout, config, *draft, local_width * batch);
                    linear_scratch(layout, parameters.draft->feature_projection,
                                   local_width * batch, local_width * batch);
                    scratch(layout, ops::context_kv_materialize_workspace_capacity_bytes(
                                        batch, local_width, local_width));
                    return finish(layout);
                }
                (void)workspace::dflash_context(layout, config, *draft, tokens);
                linear_scratch(layout, parameters.draft->feature_projection, tokens, tokens);
                {
                    auto layer = layout.scope();
                    (void)workspace::dflash_context_layer(layout, config, *draft, tokens);
                }
                return finish(layout);
            };
            const auto dflash_proposal_capacity = [&](std::int32_t width, std::int32_t batch) {
                WorkspaceLayoutBuilder layout;
                const std::int32_t tokens = width * batch;
                matrix(layout, DType::BF16, dimension(config.hidden_size), tokens);
                if (draft->dflash2.has_value()) {
                    const auto prepare = [&] {
                        (void)workspace::dflash2_branch(layout, config, *draft, width, batch);
                        scratch(layout,
                                ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                                    width, width, batch, batch, dimension(config.hidden_size)));
                    };
                    {
                        auto attention = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        scratch(layout, ops::sliding_window_attention_workspace_capacity_bytes(
                                            {dimension(draft->attention.head_dim),
                                             dimension(draft->attention.num_attention_heads),
                                             dimension(draft->attention.num_key_value_heads)},
                                            dimension(draft->sliding_window.value_or(0)),
                                            {0, plan.capacity}, width, width, batch));
                        for (const auto& block : parameters.draft->layers) {
                            scratch(layout,
                                    ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                        block.output.weight.qtype, block.output.policy,
                                        dimension(draft->attention.query_width()), width, width,
                                        batch, batch, dimension(config.hidden_size)));
                        }
                    }
                    {
                        auto mlp = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->intermediate_size), tokens);
                        for (const auto& block : parameters.draft->layers) {
                            const auto& p = block.mlp.gate_up;
                            scratch(layout, execution::rotated_workspace_bytes(
                                                p.hadamard_signs, p.weight.k, tokens,
                                                ops::linear_swiglu_workspace_capacity_bytes(
                                                    p.weight.qtype, p.weight.n, p.weight.k,
                                                    p.policy, tokens, tokens)));
                        }
                        for (const auto& block : parameters.draft->layers) {
                            scratch(layout,
                                    ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                        block.mlp.down.weight.qtype, block.mlp.down.policy,
                                        dimension(draft->intermediate_size), width, width, batch,
                                        batch, dimension(config.hidden_size)));
                        }
                    }
                    const auto mask_columns = drafts * batch;
                    matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    const auto& head = plan.proposal_head == ProposalHead::Optimized
                                           ? parameters.proposal->head
                                           : parameters.draft->output_head;
                    if (execution::rotated(head.hadamard_signs)) {
                        matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                    }
                    scratch(layout, ops::linear_topk_workspace_capacity_bytes(
                                        head.weight.qtype, head.weight.n, head.weight.k,
                                        mask_columns, mask_columns));
                    context_rows_scratch(layout, mask_columns);
                    matrix(layout, DType::BF16, dimension(draft->dflash2->selector_rank),
                           mask_columns);
                    linear_scratch(layout, parameters.draft->selector->hidden_projection,
                                   mask_columns, mask_columns);
                    scratch(layout,
                            std::max(ops::candidate_selector_path_workspace_capacity_bytes(
                                         drafts, drafts, batch, batch),
                                     plan.draft_tree ? ops::candidate_selector_tree_workspace_bytes(
                                                           drafts, batch)
                                                     : std::size_t{0}));
                    return finish(layout);
                }
                {
                    auto attention = layout.scope();
                    (void)workspace::dflash_attention(layout, config, *draft, tokens);
                    scratch(layout,
                            std::max(ops::sliding_window_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         dimension(draft->sliding_window.value_or(0)),
                                         {0, plan.capacity}, width, width, batch),
                                     ops::context_softmax_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         {0, plan.capacity}, width, width, batch)));
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.output, tokens, tokens, /*prefill=*/false);
                    }
                }
                {
                    auto mlp = layout.scope();
                    (void)workspace::dflash_mlp(layout, config, *draft, tokens);
                    for (const auto& block : parameters.draft->layers) {
                        const auto& p = block.mlp.gate_up;
                        scratch(layout, execution::rotated_workspace_bytes(
                                            p.hadamard_signs, p.weight.k, tokens,
                                            ops::linear_swiglu_workspace_capacity_bytes(
                                                p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                tokens, tokens)));
                    }
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.mlp.down, tokens, tokens, /*prefill=*/false);
                    }
                }
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    matrix(layout, DType::BF16, dimension(parameters.proposal->rows),
                           drafts * batch);
                } else {
                    matrix(layout, DType::BF16, dimension(config.vocab_size), drafts * batch);
                }
                const auto& head = plan.proposal_head == ProposalHead::Optimized
                                       ? parameters.proposal->head
                                       : parameters.draft->output_head;
                linear_scratch(layout, head, drafts * batch, drafts * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    context_rows_scratch(layout, drafts * batch);
                }
                return finish(layout);
            };

            out.dflash_context = dflash_context_capacity(chunk, 1, false);
            // The drafter proposes at its own width and the context catch-up appends at the
            // widest family's; each family verifies and accepts at its own.
            const auto append_width =
                static_cast<std::int32_t>(max_verify_drafts(plan.round_shapes)) + 1;
            for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
                 ++batch) {
                const std::size_t proposal = dflash_proposal_capacity(verify, batch);
                const std::size_t append   = dflash_context_capacity(append_width, batch, true);
                out.dflash_round           = std::max({out.dflash_round, proposal, append});
                for (const SpeculativeRoundShape& shape : plan.round_shapes) {
                    const auto round_drafts      = static_cast<std::int32_t>(shape.verify_drafts);
                    const std::int32_t columns   = round_drafts + 1;
                    const std::int32_t aggregate = columns * batch;
                    auto envelope = text_envelope;
                    envelope.tree = plan.draft_tree && shape.kind == SpeculativeRoundKind::Neural;
                    WorkspaceLayoutBuilder target;
                    matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
                    target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                                GdnWorkspacePath::ReplayRecord, batch, columns, columns, envelope);
                    const std::size_t accept =
                        draft->dflash2.has_value()
                            ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                                  dimension(parameters.model.resources().public_token_count),
                                  {false}, round_drafts, round_drafts, batch, batch)
                            : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                                  dimension(parameters.model.resources().public_token_count),
                                  round_drafts, round_drafts, batch, batch);
                    out.dflash_round = std::max({out.dflash_round, finish(target), accept});
                }
            }
        }
    }

    if (scout_planned(plan)) {
        // A scout chunk: the prefill roots, the layers below the filter layer, then the filter
        // layer's attention input and the key-mass reduction over every key the Program can hold.
        // The int4 scout (--lossy-prefill-scout-a4) runs its own copies of layers
        // [0, filter_layer], whose Q4 projections stage int4 activations (and gate_up its whole
        // gate/up plane for the separate SwiGLU); they are planned only when it is on.
        const std::vector<execution::BlockParameters> a4_layers =
            plan.lossy_prefill.scout_a4
                ? execution::scout_a4_layers(parameters.text, plan.lossy_prefill.filter_layer)
                : std::vector<execution::BlockParameters>{};
        const auto scout_body = [&](std::span<const execution::BlockParameters> layers) {
            const auto& filter_block = layers[plan.lossy_prefill.filter_layer];
            const auto& filter_attention =
                std::get<execution::AttentionParameters>(filter_block.mixer);
            WorkspaceLayoutBuilder scout;
            text_common_root(scout, chunk);
            target_layers(scout, layers, 1, chunk, qwen3_5::TextPhase::Prefill,
                          GdnWorkspacePath::Prefill, 1, 1, chunk, text_envelope);
            {
                auto filter = scout.scope();
                (void)workspace::text_attention_projection(scout, config, chunk);
                scratch(scout,
                        execution::attention_projection_workspace_bytes(filter_attention, 1, chunk));
                lora_scratch(scout, 3, config.hidden_size, chunk);
                (void)workspace::text_attention_results(scout, config, chunk);
                scratch(scout, ops::attention_key_mass_workspace_capacity_bytes(
                                   dimension(config.attention->num_attention_heads),
                                   static_cast<std::int32_t>(plan.lossy_prefill.query_rows),
                                   static_cast<std::int32_t>(plan.capacity)));
            }
            return finish(scout);
        };
        out.scout_prefill = scout_body(parameters.text.layers);
        if (!a4_layers.empty()) {
            out.scout_prefill = std::max(out.scout_prefill, scout_body(a4_layers));
        }
    }

    out.general_capacity =
        std::max({out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                  out.dflash_context, out.dflash_round, out.causal_score, out.scout_prefill,
                  out.score_decode});
    if (parameters.text.split_execution()) {
        // Around its layers a stage holds the residual it received and its copy of the control
        // block (rank 0 holds the packed block instead, which is smaller), alive for the whole pass
        // and so on top of the layers' own peak. A masked draft adds the block of feature layers a
        // stage collects, and rank 0 the block it receives them into, both at most the widest
        // stage's. Alignment slack for every allocation.
        const std::uint64_t columns = stage_boundary_columns(plan);
        const std::size_t residual =
            static_cast<std::size_t>(columns) * static_cast<std::size_t>(config.hidden_size) * 2U;
        const std::size_t control = (6U * static_cast<std::size_t>(columns) + 16U) * 4U;
        std::size_t widest_features = 0;
        for (std::size_t stage = 1; stage < parameters.text.rank_count; ++stage) {
            widest_features = std::max(widest_features, stage_feature_layer_count(plan, stage));
        }
        const std::size_t features =
            checked_mul(widest_features, residual, "stage feature block workspace");
        out.general_capacity = checked_add(
            out.general_capacity,
            checked_add(checked_add(residual, control, "stage boundary"), features,
                        "stage boundary") +
                2048U,
            "stage boundary workspace");
    }
    out.capacity = out.general_capacity;
    if (plan.features.vision) {
        const std::uint32_t merged = vision_item_token_bound(
            plan.capacity, *parameters.model.config().vision, plan.features);
        if (plan.features.overlay_vision()) {
            // The encode workspace lives inside each borrowed window; this workspace only stages the
            // one visual column a multimodal MTP bridge composes outside a prefill chunk.
            out.vision_resident      = false;
            out.vision               = execution::plan_vision_window_workspace(parameters, merged);
            out.vision_bridge_offset = checked_add(out.general_capacity, 255, "bridge offset") &
                                       ~std::size_t{255};
            out.vision_bridge_bytes =
                checked_mul(static_cast<std::size_t>(out.vision->output_hidden), 2, "bridge column");
            out.capacity = std::max(out.capacity, checked_add(out.vision_bridge_offset,
                                                              out.vision_bridge_bytes,
                                                              "bridge column extent"));
        } else {
            out.vision = execution::VisionContext::plan_workspace(
                *parameters.model.config().vision, *parameters.vision, merged,
                out.general_capacity);
            out.capacity = std::max(out.capacity, out.vision->capacity_bytes);
        }
    }
    return out;
}

void validate_target_options(const execution::Parameters& parameters, DeviceContext& device,
                             const EngineOptions& options) {
    if (!parameters.model.config().text.attention ||
        parameters.model.config().text.full_attention_layers == 0) {
        throw std::invalid_argument("Qwen3.5 Program requires at least one full-attention layer");
    }
    if (parameters.model.options() != models::load_options(options)) {
        throw std::invalid_argument(
            "loaded components do not match the requested execution options");
    }
    if (options.lossy_prefill.enabled()) {
        // Dense, single-device Qwen3.5 only (docs/maintainer/lossy-long-prefill.md, "Non-goals"):
        // refused here, before any scout scratch is planned.
        if (std::holds_alternative<MoeConfig>(parameters.model.config().text.ffn)) {
            throw std::invalid_argument("lossy prefill supports only the dense Qwen3.5 models");
        }
        // Muse Glimmer is dense but not a Qwen3.5 model: its scout would need the per-layer
        // attention inputs (sliding RoPE, the folded query scale) the select path does not pass.
        if (parameters.model.config().text.architecture == Architecture::Glimmer) {
            throw std::invalid_argument("lossy prefill does not support Muse Glimmer");
        }
        if (parameters.text.split_execution()) {
            throw std::invalid_argument("lossy prefill does not support a pipeline-split model");
        }
        // Throws unless the filter layer is one of the model's full-attention layers.
        (void)scout_gdn_layers(parameters.model.config().text.layer_types,
                               options.lossy_prefill.filter_layer);
        // The model-independent contract, also checked by the CLI and Engine normalization; here
        // too so a bad option fails at startup rather than at the end of a request's scout.
        models::qwen3_5::validate_lossy_prefill_options(options.lossy_prefill);
        // The int4 scout replaces the integer-A8 prefill route of the Q4 matrices; with none on
        // that route (no --prefill-a8, or a build without the sm86 integer routes) it would
        // silently be the int8 scout.
        if (options.lossy_prefill.scout_a4) {
            if (!execution::scout_a4_promotes(parameters.text, options.lossy_prefill.filter_layer)) {
                throw std::invalid_argument(
                    "--lossy-prefill-scout-a4 needs Q4 projections on the integer-A8 prefill "
                    "route (--prefill-a8 on an sm86 build)");
            }
        }
    }
    if (parameters.draft &&
        options.max_context > parameters.model.config().draft->max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the selected draft position capacity");
    }
    if (options.max_context == 0 ||
        options.max_context > parameters.model.config().text.max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the configured position capacity");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("prefill_chunk must be a nonzero multiple of 128");
    }
    if (options.progress_anchor_tokens % options.prefill_chunk != 0) {
        throw std::invalid_argument("progress_anchor_tokens must be 0 or a multiple of prefill_chunk");
    }
    if (options.progress_anchor_tokens != 0 && !options.context_cache.enabled) {
        throw std::invalid_argument(
            "progress_anchor_tokens needs the context cache: enable it or set 0");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("max_concurrency must be in [1,16]");
    }
    // Decode and verify rounds run the target's projections with the same Linear policies as
    // prefill, one call over every lane's verify columns. The cuBLAS prefill route has to stay out
    // of them -- it would put a weight-sized scratch into every round workspace and change decode
    // numerics -- so the widest round must sit below its width gate. Every speculative backend caps
    // its window at 15, and rounds above kMaximumDraftingConcurrency lanes draft nothing
    // (resolved_mtp_batch_window), one column a lane.
    static_assert(kMaximumDraftingConcurrency * (kMtpDecodeMaximumDrafts + 1) <
                      static_cast<std::uint32_t>(ops::kCublasPrefillMinTokens),
                  "the widest decode/verify round must stay below the cuBLAS prefill width gate");
    static_assert(kMaximumConcurrency < static_cast<std::uint32_t>(ops::kCublasPrefillMinTokens),
                  "the widest plain decode round must stay below the cuBLAS prefill width gate");
    if (parameters.text.rank_count != device.size() ||
        parameters.text.rank_count != std::max<std::size_t>(options.devices.size(), 1)) {
        throw std::invalid_argument("the model is split into " +
                                    std::to_string(parameters.text.rank_count) +
                                    " pipeline stages but " + std::to_string(device.size()) +
                                    " devices are attached");
    }
    for (std::size_t rank = 1; rank < device.size(); ++rank) {
        // Workspace and launch capacities are derived from one SM count, taken from rank 0.
        if (device.rank(rank).multiprocessor_count() != device.rank(0).multiprocessor_count()) {
            throw std::invalid_argument(
                "pipeline stages must run on devices with the same streaming-multiprocessor count");
        }
    }
    const std::uint32_t logical_pages = page_count(options.max_context);
    const std::uint32_t minimum_pages = std::max(logical_pages, options.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(options.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit: {
        if (options.kv_capacity.explicit_tokens < options.max_context) {
            throw std::invalid_argument("kv_capacity must be at least max_context");
        }
        const std::uint32_t requested_pages = page_count(options.kv_capacity.explicit_tokens);
        if (requested_pages < minimum_pages || requested_pages > maximum_pages64) {
            throw std::invalid_argument(
                "kv_capacity is outside the usable range for max_context and max_concurrency");
        }
        break;
    }
    case KvCapacityMode::Automatic:
        break;
    default:
        throw std::invalid_argument("unknown kv_capacity policy");
    }
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        if (options.speculative.draft_tokens != 0 ||
            options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMtpDecodeMaximumDrafts) {
            throw std::invalid_argument("MTP draft window must be in [1,15]");
        }
        break;
    case SpeculativeBackend::DSpark:
        throw std::invalid_argument("--spec dspark is Inkling-2's DSpark drafter");
    case SpeculativeBackend::DFlash:
    case SpeculativeBackend::DFlash2:
        if (!parameters.draft || (options.speculative.backend == SpeculativeBackend::DFlash2) !=
                                     parameters.model.config().draft->dflash2.has_value()) {
            throw std::invalid_argument(
                "selected masked draft backend is not supported by this target");
        }
        if (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 15) {
            throw std::invalid_argument("masked draft window must be in [1,15]");
        }
        break;
    }
    if (options.speculative.ngram_min_match < 4 || options.speculative.ngram_min_match > 64) {
        throw std::invalid_argument("n-gram minimum match must be in [4,64]");
    }
    if (options.speculative.ngram_draft_tokens != 0) {
        // A copy round verifies a copy beside DFlash2's sparse verifier, or beside MTP's (mixed
        // speculation: the round verifies the copy at the copy window and proposes the MTP window
        // for the next round). Its window is bounded by the 16-column verification domain and may
        // equal the drafter's own window (a copy family of its own, keyed by kind; batched rounds
        // then propose straight into the frame).
        if (options.speculative.backend == SpeculativeBackend::None) {
            if (architecture_name(parameters.model.config().text.architecture) !=
                    "MiniCPM5MoEForCausalLM" || options.max_concurrency != 1 ||
                options.purpose != EnginePurpose::Generation ||
                options.speculative.ngram_draft_tokens < 2 ||
                options.speculative.ngram_draft_tokens > 7 ||
                options.max_context <= options.speculative.ngram_draft_tokens ||
                !lookup_cache(options.kv_cache) ||
                !options.kv_layers.empty() || options.max_context > 8192) {
                throw std::invalid_argument("standalone lookup requires a Tesla V100 build, MiniCPM5 generation, one "
                                            "lane, K8I4, max context <=8192 and 2..7 drafts");
            }
        } else if (options.speculative.backend != SpeculativeBackend::DFlash2 &&
                   options.speculative.backend != SpeculativeBackend::Mtp) {
            throw std::invalid_argument("n-gram copy drafting requires standalone MiniCPM5 or the DFlash2 or MTP backend");
        }
        if (options.speculative.ngram_draft_tokens > kDFlashDecodeMaximumDrafts ||
            options.speculative.ngram_draft_tokens < options.speculative.draft_tokens) {
            throw std::invalid_argument("n-gram copy window must be in [draft_tokens,15]");
        }
    }
    if (options.speculative.adaptive_draft_tokens != 0) {
        // The narrow family is a second neural round, which only the masked draft backends run
        // with a window of their own; its window must sit below the configured one.
        if (options.speculative.backend != SpeculativeBackend::DFlash2) {
            throw std::invalid_argument("adaptive draft window requires the DFlash2 backend");
        }
        if (options.speculative.adaptive_draft_tokens >= options.speculative.draft_tokens) {
            throw std::invalid_argument("adaptive draft window must be below draft_tokens");
        }
    }
    if (options.draft_context_rows != 0) {
        // The rows are read from the Text output head beside the reduced proposal head's subset.
        const auto& head    = parameters.text.output_head.weight;
        const std::string why = draft_context_rows_refusal(
            head.qtype, head.layout, head.k,
            parameters.proposal.has_value() && parameters.proposal->token_ids.has_value());
        if (!why.empty()) { throw std::invalid_argument(why); }
        // The row set is one union across every lane (context_rows.h: "one fixed-capacity set
        // shared by every lane"), so a lane's drafts can be widened by another lane's own text.
        // Drafts only, verification decides every token -- but ninfer_qwen3_5_context_rows_real_test
        // found that a second concurrent request still changes the first's greedy output (RTX 3090,
        // Vast, 2026-11-10): one request at a time stayed bit for bit identical, two at once did not.
        // The real mechanism is not yet understood; refuse the one combination where it is live
        // rather than ship a broken identity promise. TODO.md tracks reopening this once the shared
        // table either becomes per-lane or the actual cause of the divergence is found.
        if (options.max_concurrency > 1) {
            throw std::invalid_argument(
                "--draft-context-rows is not identity-preserving above one lane yet "
                "(ninfer_qwen3_5_context_rows_real_test, 2026-11-10): use --max-concurrency 1");
        }
    }
    if (device.compute_capability() != 70 && device.compute_capability() != 80 &&
        device.compute_capability() != 86 && device.compute_capability() != 89) {
        throw std::invalid_argument(
            "Qwen3.5 family runtime requires compute capability 7.0, 8.0, 8.6 or 8.9");
    }
}

// The measured table is for a mixture-of-experts target on sm_70, where a wide batch's verify
// columns read most of the expert bank; pipeline stages verify every round at one width.
std::array<std::uint32_t, kMaximumConcurrency>
resolved_mtp_batch_window(const EngineOptions& options, const execution::Parameters& parameters,
                          const DeviceContext& device) {
    const SpeculativeOptions& spec = options.speculative;
    const bool wide                = options.max_concurrency > kMaximumDraftingConcurrency;
    // The wide plain round's Ops are the mixture-of-experts models' (Qwen3.6-35B-A3B); a dense model's
    // GDN and convolution Ops take eight rows.
    if (wide && !std::holds_alternative<MoeConfig>(parameters.model.config().text.ffn)) {
        throw std::invalid_argument("--max-concurrency above 8 is for mixture-of-experts models such as "
                                    "Qwen3.6-35B-A3B; this model takes up to 8");
    }
    // The BF16 attention planner and launch take at most eight lanes; the wide plain round's batches of
    // 9-16 are admitted only by the quantised-cache attention paths.
    if (wide) {
        const auto is_bf16 = [](KvCacheStorage storage) { return storage == KvCacheStorage::BFloat16; };
        if (options.kv_layers.empty() ? is_bf16(options.kv_cache)
                                      : std::any_of(options.kv_layers.begin(), options.kv_layers.end(), is_bf16)) {
            throw std::invalid_argument("--max-concurrency above 8 needs a quantised KV cache "
                                        "(--kv-dtype int8, for example); the BF16 cache takes up to 8");
        }
    }
    if (spec.backend != SpeculativeBackend::Mtp) {
        if (mtp_batch_drafts_requested(spec)) {
            throw std::invalid_argument("--mtp-batch-drafts requires --spec mtp");
        }
        if (wide && spec.backend != SpeculativeBackend::None) {
            throw std::invalid_argument("--max-concurrency above 8 takes --spec mtp (its rounds above eight "
                                        "requests draft nothing) or no --spec");
        }
        return {};
    }
    const bool split = parameters.text.split_execution();
    if (split && mtp_batch_drafts_requested(spec)) {
        throw std::invalid_argument("--mtp-batch-drafts needs a single device: pipeline stages verify every round "
                                    "at one width");
    }
    const bool measured = device.compute_capability() == 70 &&
                          std::holds_alternative<MoeConfig>(parameters.model.config().text.ffn);
    const auto windows = mtp_batch_windows(spec.mtp_batch_drafts, spec.mtp_batch_drafts_off || split, measured,
                                           spec.draft_tokens);
    // Above kMaximumDraftingConcurrency lanes a round verifies one column a lane: wider drafting rounds
    // would reach the cuBLAS prefill width gate and the speculative Ops' batch limit.
    for (std::uint32_t lanes = kMaximumDraftingConcurrency + 1; lanes <= options.max_concurrency; ++lanes) {
        if (windows[lanes - 1] != 0) {
            throw std::invalid_argument("--max-concurrency above 8 with --spec mtp needs every width above eight "
                                        "requests to draft nothing: give --mtp-batch-drafts a list ending in 0 "
                                        "(the default does on a Tesla V100 for mixture-of-experts models)");
        }
    }
    return windows;
}

std::unique_ptr<SequencePlanImpl> build_sequence_candidate(const SequencePlanningInputs& inputs,
                                                           std::uint32_t main_page_groups) {
    if (main_page_groups == 0) {
        throw std::invalid_argument("Main KV physical page count must be positive");
    }
    auto impl                  = std::make_unique<SequencePlanImpl>();
    impl->parameters           = inputs.parameters;
    impl->capacity             = inputs.capacity;
    impl->main_page_groups     = main_page_groups;
    impl->kv_capacity          = static_cast<std::uint32_t>(checked_i32(
        static_cast<std::uint64_t>(main_page_groups) * static_cast<std::uint32_t>(kPagedKVPageSize),
        "resolved Paged KV capacity exceeds int32"));
    impl->max_concurrency      = inputs.max_concurrency;
    impl->prefill_chunk        = inputs.prefill_chunk;
    impl->prefill_tail_floor   = inputs.prefill_tail_floor;
    impl->progress_anchor_tokens = inputs.progress_anchor_tokens;
    impl->progress_anchors_shared = inputs.progress_anchors_shared;
    impl->draft_window         = inputs.draft_window;
    impl->ngram_draft_tokens   = inputs.ngram_draft_tokens;
    impl->ngram_min_match      = inputs.ngram_min_match;
    impl->speculative_backend  = inputs.speculative_backend;
    impl->relaxed_drafting     = inputs.relaxed_drafting;
    impl->draft_context_rows   = inputs.draft_context_rows;
    impl->proposal_head        = inputs.proposal_head;
    impl->features             = inputs.features;
    impl->numeric_tripwire     = inputs.numeric_tripwire;
    impl->use_cuda_graph       = inputs.use_cuda_graph;
    impl->causal_scoring       = inputs.causal_scoring;
    impl->scoring_decode_window = inputs.scoring_decode_window;
    impl->device               = inputs.device;
    impl->multiprocessor_count = inputs.multiprocessor_count;
    impl->context_cache        = inputs.context_cache;
    impl->kv_storage           = inputs.kv_storage;
    impl->kv_layers            = inputs.kv_layers;
    impl->adaptive_draft_tokens = inputs.adaptive_draft_tokens;
    impl->draft_tree            = inputs.draft_tree;
    impl->mtp_batch_window      = inputs.mtp_batch_window;
    impl->lossy_prefill        = inputs.lossy_prefill;
    impl->round_shapes = speculative_round_shapes(inputs.speculative_backend, inputs.draft_window,
                                                  inputs.ngram_draft_tokens,
                                                  inputs.adaptive_draft_tokens,
                                                  std::span<const std::uint32_t>(
                                                      inputs.mtp_batch_window.data(),
                                                      std::min<std::size_t>(inputs.max_concurrency,
                                                                            kMaximumConcurrency)));
    impl->persistent   = persistent_layout(*impl);
    if (!impl->context_cache.host_capacity_bytes) {
        // Default Host capacity covers 8 GiB of KV bytes plus eight complete StateImages.
        impl->context_cache.host_capacity_bytes =
            checked_add(8ULL * 1024 * 1024 * 1024,
                        checked_mul(8, impl->persistent.state_images.host.image_bytes,
                                    "Host context state default overflow"),
                        "Host context default overflow");
    }
    impl->workspace = build_workspace_plan(*impl);
    if (impl->use_cuda_graph) {
        // Definitions remain per execution profile, but only one executable is instantiated for
        // each reachable node-topology class. These bounds cover the largest profile installed in
        // each class and the driver/module state materialized while qualifying all definitions.
        // Speculative classes break on the target's attention routes.
        const auto& attention = *impl->parameters->model.config().text.attention;
        const MtpGraphAttention target_attention{
            .geometry             = {dimension(attention.head_dim),
                                     dimension(attention.num_attention_heads),
                                     dimension(attention.num_key_value_heads)},
            .storage              = impl->kv_storage,
            .target_storages      = target_kv_storages(impl->kv_layers),
            .multiprocessor_count = impl->multiprocessor_count};
        // LoRA adapters capture every target-running family twice (prepare_graphs: the base
        // graphs and the adapted ones). The base graphs come first and pay for the driver storage
        // the base allowances cover, so an adapted class costs its own executable. Measured on
        // sm_86 with every supported module of the 27B adapted, and with Glimmer's o_proj/down_proj
        // (docs/maintainer/qwen3_5-model.md, LoRA adapters): at most 11 MiB a class. No MoE model
        // has been measured, so those still charge the adapted graphs like the base ones.
        const bool lora       = impl->parameters->lora != nullptr;
        const bool lora_dense =
            lora && !std::holds_alternative<MoeConfig>(impl->parameters->model.config().text.ffn);
        const auto with_adapted = [&](std::size_t base, std::size_t classes) {
            if (!lora) { return base; }
            const std::size_t adapted =
                lora_dense ? checked_mul(16ULL * kMiB, classes, "adapted graph allowance") : base;
            return checked_add(base, adapted, "adapted graph allowance");
        };
        const auto topology_classes = [](const std::vector<GraphExecutionProfile>& profiles) {
            std::set<std::uint32_t> classes;
            for (const GraphExecutionProfile& profile : profiles) { classes.insert(profile.topology_class); }
            return classes.size();
        };
        if (impl->speculative_backend == SpeculativeBackend::None) {
            impl->graph_allowance_bytes =
                checked_mul(with_adapted((12ULL + 12ULL * impl->ngram_draft_tokens) * kMiB, 1), impl->max_concurrency,
                            "ordinary exact-b graph allowance");
        } else if (impl->speculative_backend == SpeculativeBackend::Mtp) {
            const auto profiles =
                mtp_graph_profiles(impl->capacity, impl->draft_window, target_attention);
            const std::size_t per_batch_allowance = graph_topology_allowance(
                profiles,
                [&](GraphExecutionProfile profile) {
                    const std::uint64_t final_visible = std::min<std::uint64_t>(
                        impl->capacity,
                        static_cast<std::uint64_t>(profile.max) + 2ULL * impl->draft_window);
#ifdef NINFER_SM8X_COMPAT
                    if (final_visible <= 4096) {
                        // The reduced-startup graph set still consumes 35.8 MiB at C1/K3 and
                        // 43.1 MiB at C1/K4 on SM86. K2 retains the smaller qualified allowance;
                        // reserve one 64 MiB class for K3 and deeper captures.
                        return (impl->draft_window >= 3 ? 64ULL : 16ULL) * kMiB;
                    }
                    return 86ULL * kMiB;
#else
                    return (final_visible <= 4096 ? 12ULL : 82ULL) * kMiB;
#endif
                },
                "MTP graph allowance");
            impl->graph_allowance_bytes =
                checked_mul(with_adapted(per_batch_allowance, topology_classes(profiles)),
                            impl->max_concurrency,
                            "MTP exact-b graph allowance");
            // The n-gram copy family (mixed speculation) captures one lane's rounds at the copy
            // window; charged like a wide neural class, which errs toward refusing.
            for (const SpeculativeRoundShape& shape : impl->round_shapes) {
                if (shape.kind != SpeculativeRoundKind::Copy) { continue; }
                const auto copy_profiles = mtp_graph_profiles(
                    impl->capacity, shape.verify_drafts, impl->draft_window, target_attention);
                const std::size_t copy_allowance = graph_topology_allowance(
                    copy_profiles,
                    [&](GraphExecutionProfile profile) {
                        const std::uint64_t final_visible = std::min<std::uint64_t>(
                            impl->capacity, static_cast<std::uint64_t>(profile.max) +
                                                shape.verify_drafts + impl->draft_window);
                        return (final_visible <= 4096 ? 16ULL : 90ULL) * kMiB;
                    },
                    "MTP copy graph allowance");
                impl->graph_allowance_bytes =
                    checked_add(impl->graph_allowance_bytes,
                                with_adapted(copy_allowance, topology_classes(copy_profiles)),
                                "MTP copy graph allowance");
            }
        } else {
            std::size_t class_count    = 0;
            const auto class_allowance = [&](const SpeculativeRoundShape& shape,
                                             std::uint32_t batch_size) {
                const std::uint32_t verify_drafts = shape.verify_drafts;
                const auto profiles =
                    dflash_graph_profiles(impl->speculative_backend, impl->capacity,
                                          verify_drafts, batch_size, target_attention);
                const std::size_t base = graph_topology_allowance(
                    profiles,
                    [&](GraphExecutionProfile profile) {
                        const std::uint64_t final_visible = std::min<std::uint64_t>(
                            impl->capacity,
                            static_cast<std::uint64_t>(profile.max) + verify_drafts + 1ULL);
                        if (shape.kind == SpeculativeRoundKind::Copy) {
                            // The copy family's executables are captured after the neural
                            // family's, which already materialized the shared driver execution
                            // storage the neural classes reserve for. Measured on sm_86 (27B,
                            // B=1): the whole copy family adds 24 MiB of device memory at 8K
                            // context and 79 MiB at 172K (six classes), and the neural family
                            // grows by 24 MiB beside it.
                            return (final_visible <= 4096 ? 16ULL : 32ULL) * kMiB;
                        }
                        // Long profiles also materialize driver execution storage; that shared
                        // cost does not shrink with the number of graph executables. The adaptive
                        // narrow family is charged like the wide one: it likely shares driver
                        // storage with it as the copy family does, but that has not been measured,
                        // so the ledger errs toward refusing rather than failing during capture.
                        return (final_visible <= 4096 ? 64ULL : 192ULL) * kMiB;
                    },
                    "DFlash graph allowance");
                class_count += topology_classes(profiles);
                return with_adapted(base, topology_classes(profiles));
            };
            // Each round family captures its own executables. Forward retains the draft's
            // topology classes; finish has one small executable per exact B, independently of
            // context length.
            for (const SpeculativeRoundShape& shape : impl->round_shapes) {
                const std::uint32_t batch_limit =
                    round_family_batch_limit(shape, impl->max_concurrency, impl->draft_window);
                for (std::uint32_t batch_size = 1; batch_size <= batch_limit; ++batch_size) {
                    impl->graph_allowance_bytes =
                        checked_add(impl->graph_allowance_bytes,
                                    class_allowance(shape, batch_size) + 8ULL * kMiB,
                                    "DFlash exact-b graph allowance");
                }
            }
            impl->graph_allowance_bytes = measured_dflash_graph_allowance(
                impl->speculative_backend,
                std::holds_alternative<MoeConfig>(impl->parameters->model.config().text.ffn),
                impl->graph_allowance_bytes, class_count, lora);
        }
    }

    impl->device_reservation_bytes = checked_add(
        checked_add(impl->persistent.bytes, impl->workspace.capacity, "sequence memory plan"),
        impl->graph_allowance_bytes, "sequence graph allowance");
    // A further device runs its stage in a workspace of the same general size and holds its own
    // persistent state. Its graph allowance is the primary device's scaled by the share of layers
    // it runs; the primary keeps the whole figure, which only over-reserves it a little.
    const auto& text = impl->parameters->text;
    if (impl->persistent.extra_rank_bytes.size() + 1 != text.rank_count) {
        throw std::logic_error("Qwen3.5 sequence plan does not cover every pipeline stage");
    }
    for (std::size_t rank = 1; rank < text.rank_count; ++rank) {
        const std::uint64_t layers_here = text.stage_end(rank) - text.stage_begin[rank];
        const std::size_t graph_share   = static_cast<std::size_t>(
            (static_cast<std::uint64_t>(impl->graph_allowance_bytes) * layers_here) /
            std::max<std::size_t>(text.layers.size(), 1));
        impl->extra_rank_reservation_bytes.push_back(checked_add(
            checked_add(impl->persistent.extra_rank_bytes[rank - 1],
                        impl->workspace.general_capacity, "further device memory plan"),
            graph_share, "further device graph allowance"));
    }
    return impl;
}

} // namespace

bool mtp_plain_rounds(const SequencePlanImpl& plan) noexcept {
    if (plan.speculative_backend != SpeculativeBackend::Mtp) { return false; }
    const std::size_t widths = std::min<std::size_t>(plan.max_concurrency, kMaximumConcurrency);
    for (std::size_t i = 0; i < widths; ++i) {
        if (plan.mtp_batch_window[i] == 0) { return true; }
    }
    return false;
}

std::size_t stage_feature_layer_count(const SequencePlanImpl& plan, std::size_t stage) {
    if (stage == 0 || !plan.features.masked_draft()) { return 0; }
    const auto& text = plan.parameters->text;
    if (stage >= text.rank_count) { throw std::out_of_range("pipeline stage is out of range"); }
    const auto& draft = plan.parameters->model.config().draft;
    if (!draft) { throw std::logic_error("masked draft Program has no draft configuration"); }
    const std::uint32_t begin = text.stage_begin[stage];
    const std::uint32_t end   = text.stage_end(stage);
    return static_cast<std::size_t>(
        std::count_if(draft->target_layer_ids.begin(), draft->target_layer_ids.end(),
                      [&](std::uint32_t layer) { return layer >= begin && layer < end; }));
}

std::uint32_t vision_item_token_bound(std::uint32_t capacity, const VisionConfig& vision,
                                      const models::LoadOptions& features) {
    // Zero means "no caller-imposed bound", the same meaning FrontendOptions gives it (its
    // bound_merged_tokens helper returns without clamping). Treating it as one token instead sized
    // the Vision workspace for a single merged token, after which request planning rejected every
    // ordinary image.
    const std::uint64_t requested = features.vision_max_merged_tokens == 0
                                        ? kMaximumVisionItemTokens
                                        : features.vision_max_merged_tokens;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(
            {capacity, kMaximumVisionItemTokens, vision.max_item_tokens, requested}));
}

std::unique_ptr<qwen3_5::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::Parameters& parameters, DeviceContext& device,
                           const EngineOptions& options) {
    validate_target_options(parameters, device, options);
    SequencePlanningInputs inputs{
        .parameters           = &parameters,
        .capacity             = options.max_context,
        .max_concurrency      = options.max_concurrency,
        .prefill_chunk        = std::min(options.prefill_chunk, options.max_context),
        // The route is reached only through the integer policies (parameters.cpp), so it is on
        // exactly when both options are. Prefill calls admit it from the prefill-phase gate
        // (ops::prefill_phase_policy: 65 on sm_70, the wide 129 elsewhere), so a tail is reshaped
        // only when it is narrower than that.
        .prefill_tail_floor   = options.prefill_a8 && options.prefill_cublas
                                    ? static_cast<std::uint32_t>(ops::kCublasPrefillNarrowMinTokens)
                                    : 0U,
        .progress_anchor_tokens = options.progress_anchor_tokens,
        .progress_anchors_shared = options.progress_anchors_shared,
        .draft_window         = options.speculative.draft_tokens,
        .ngram_draft_tokens   = options.speculative.ngram_draft_tokens,
        .ngram_min_match      = options.speculative.ngram_min_match,
        .adaptive_draft_tokens = options.speculative.adaptive_draft_tokens,
        .draft_tree           = draft_tree_enabled(options, parameters),
        .mtp_batch_window     = resolved_mtp_batch_window(options, parameters, device),
        .speculative_backend  = options.speculative.backend,
        .relaxed_drafting     = options.relaxed_drafting.has_value(),
        .draft_context_rows   = options.draft_context_rows,
        .kv_storage           = options.kv_cache,
        .kv_layers            = options.kv_layers,
        // The head the load bound: a model without a reduced proposal head (Muse Glimmer) drafts
        // with the full head whatever the options asked for.
        .proposal_head        = parameters.proposal ? options.speculative.proposal_head
                                                    : ProposalHead::Full,
        .features             = models::load_options(options),
        .numeric_tripwire     = options.numeric_tripwire,
        .use_cuda_graph       = options.use_cuda_graph,
        .causal_scoring       = options.purpose == EnginePurpose::CausalScoring,
        .scoring_decode_window =
            options.purpose == EnginePurpose::CausalScoring ? options.scoring_decode_window : 0U,
        .device               = options.device,
        .multiprocessor_count = device.multiprocessor_count(),
        .context_cache        = options.context_cache,
        .lossy_prefill        = options.lossy_prefill,
    };
    // Installed direct grafts keep their Main KV pages for the Engine's life. They are added on
    // top of the request range, so every request can still use the capacity it was planned for.
    std::uint64_t pinned_pages64 = 0;
    for (const std::uint32_t slots : direct_graft_slots(options.grafts)) {
        pinned_pages64 += page_count(slots);
    }
    const std::uint32_t logical_pages = page_count(inputs.capacity);
    const std::uint64_t minimum_pages64 =
        std::max<std::uint64_t>(logical_pages, inputs.max_concurrency) + pinned_pages64;
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(inputs.max_concurrency) * logical_pages + pinned_pages64;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    const auto minimum_pages = static_cast<std::uint32_t>(minimum_pages64);
    const auto maximum_pages = static_cast<std::uint32_t>(maximum_pages64);

    auto planner     = std::make_unique<qwen3_5::detail::SequencePlannerImpl>();
    planner->inputs  = inputs;
    planner->minimum = build_sequence_candidate(inputs, minimum_pages);
    planner->curve   = runtime::SequenceCapacityCurve{
          .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
          .minimum_main_page_groups             = minimum_pages,
          .maximum_main_page_groups             = maximum_pages,
          .pinned_main_page_groups              = static_cast<std::uint32_t>(pinned_pages64),
          .minimum_device_reservation_bytes     = planner->minimum->device_reservation_bytes,
          .bytes_per_additional_main_page_group = 0,
    };
    for (const std::size_t bytes : planner->minimum->extra_rank_reservation_bytes) {
        planner->curve.extra_ranks.push_back({.minimum_device_reservation_bytes = bytes});
    }
    if (minimum_pages < maximum_pages) {
        auto adjacent = build_sequence_candidate(inputs, minimum_pages + 1U);
        if (adjacent->device_reservation_bytes <= planner->minimum->device_reservation_bytes) {
            throw std::logic_error("Qwen3.5 sequence layout has a nonpositive KV capacity stride");
        }
        planner->curve.bytes_per_additional_main_page_group =
            adjacent->device_reservation_bytes - planner->minimum->device_reservation_bytes;
        // A further device's stride may legitimately be zero: a stage with no attention layers
        // holds no KV.
        for (std::size_t rank = 0; rank < planner->curve.extra_ranks.size(); ++rank) {
            if (adjacent->extra_rank_reservation_bytes[rank] <
                planner->minimum->extra_rank_reservation_bytes[rank]) {
                throw std::logic_error("Qwen3.5 sequence layout shrinks a device as KV grows");
            }
            planner->curve.extra_ranks[rank].bytes_per_additional_main_page_group =
                adjacent->extra_rank_reservation_bytes[rank] -
                planner->minimum->extra_rank_reservation_bytes[rank];
        }
    }
    return planner;
}

std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_5::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups) {
    if (planner == nullptr || planner->minimum == nullptr) {
        throw std::invalid_argument("Qwen3.5 sequence planner is empty");
    }
    const std::size_t expected = planner->curve.reservation_bytes(main_page_groups);
    std::unique_ptr<SequencePlanImpl> plan;
    if (main_page_groups == planner->curve.minimum_main_page_groups) {
        plan = std::move(planner->minimum);
    } else {
        plan = build_sequence_candidate(planner->inputs, main_page_groups);
    }
    if (plan->device_reservation_bytes != expected) {
        throw std::logic_error(
            "Qwen3.5 physical sequence layout is not affine in Main KV page capacity");
    }
    for (std::size_t rank = 0; rank < plan->extra_rank_reservation_bytes.size(); ++rank) {
        if (plan->extra_rank_reservation_bytes[rank] !=
            planner->curve.extra_rank_reservation_bytes(rank, main_page_groups)) {
            throw std::logic_error(
                "Qwen3.5 physical sequence layout is not affine in Main KV page capacity on a "
                "further device");
        }
    }
    return plan;
}

} // namespace ninfer::models::qwen3_5::detail
