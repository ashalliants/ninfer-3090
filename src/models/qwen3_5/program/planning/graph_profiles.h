#pragma once
#include <array>
#include "models/qwen3_5/program/program.h"
#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/softmax_attention.h"

#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
struct MtpCausalAttentionEnvelopes;
struct DFlashEnvelopes;
} // namespace ninfer::models::qwen3_5::execution

namespace ninfer::models::qwen3_5::detail {

// How a speculative round proposes the drafts it verifies. A neural round verifies the draft
// model's (MTP or DFlash) own proposal; a copy round verifies an n-gram copy from the request's own
// text for the rows that have one and, at batch one, does not run the draft model.
enum class SpeculativeRoundKind : std::uint8_t { Neural, Copy };

// One speculative round family: its proposal kind and the drafts it verifies (verify_drafts + 1
// target columns). Each family captures its own Forward/Finish graphs for every exact batch size.
struct SpeculativeRoundShape {
    SpeculativeRoundKind kind   = SpeculativeRoundKind::Neural;
    std::uint32_t verify_drafts = 0;

    friend bool operator==(const SpeculativeRoundShape&, const SpeculativeRoundShape&) = default;
};

// The round families a Program runs: none without a speculative backend, otherwise one neural
// family at the configured draft window, with the adaptive draft window a second neural family at
// the narrow `adaptive_draft_tokens` (the policy picks between the two per round), and with n-gram
// copy drafting one copy family at its window.
// MTP adds a narrower neural family for each other nonzero window of `mtp_batch_window` (each
// batch width's drafts), so a wide batch verifies fewer columns.
[[nodiscard]] std::vector<SpeculativeRoundShape>
speculative_round_shapes(SpeculativeBackend backend, std::uint32_t draft_window,
                         std::uint32_t ngram_draft_tokens, std::uint32_t adaptive_draft_tokens,
                         std::span<const std::uint32_t> mtp_batch_window = {});

// Each batch width's MTP drafts (entry B - 1 for B requests), for widths 1..max_concurrency;
// later entries repeat the last. `requested` is SpeculativeOptions::mtp_batch_drafts (empty: the
// measured table when `measured` holds, else draft_window everywhere); `off` forces draft_window.
// Every entry is at most draft_window. Throws on a requested entry above draft_window.
[[nodiscard]] std::array<std::uint32_t, kMaximumConcurrency>
mtp_batch_windows(std::span<const std::uint32_t> requested, bool off, bool measured,
                  std::uint32_t draft_window);
// The measured MTP drafts by batch width: Qwen3.6-35B-A3B on a Tesla V100 at 200 W, 2026-11-29,
// N different greedy chats of 256 tokens at once, total tok/s at 3 / 2 / 1 / 0 drafts (two runs):
// B=1 250-259 / 230-233 / 201-207 / 149-154, B=2 318-335 / 314-322 / 309-325 / 234-237,
// B=3 295-303 / 294-302 / 372-380 / 307-313, B=4 316-330 / 333-335 / 402-412 / 355-360,
// B=5 325-348 / 339-346 / 339-343 / 385-393, B=6 347-352 / 348-354 / 356-362 / 409-416,
// B=7 336-347 / 359-364 / 367-369 / 426-432, B=8 337-348 / 362 / 382-384 / 446-449.
inline constexpr std::array<std::uint32_t, kMaximumConcurrency> kMeasuredMtpBatchDrafts{
    3, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
// The widest family's verify_drafts, zero without families. Round frames, ReplaySSM records,
// grammar-mask staging and DFlash pending features are allocated at this width and viewed at each
// round's own.
[[nodiscard]] std::uint32_t
max_verify_drafts(std::span<const SpeculativeRoundShape> shapes) noexcept;

// A copy round verifies every row of its batch at the copy width, so one copying row widens all of
// them. Measured on the RTX 3090 (27B, DFlash2 K=7, 16-column copy rounds against 8-column neural
// rounds, docs/performance.md): a batch-one copy round costs 1.22-1.26x a neural round, a batch-two
// round in which one row copies 1.44-1.49x, and a batch-four one 2.36x, more than four rows of
// whole copies return. Copy rounds therefore run at batch one and two only, and their families
// capture no larger batch.
inline constexpr std::uint32_t kMaximumCopyRoundBatch = 2;
// The draft window the two-lane copy round was measured and calibrated at: the 8-column neural
// round, r = 1.44-1.49 against it, the 12-draft minimum and the partner balance's constants all
// come from DFlash2 K = 7 with 16-column copy rounds. Another window changes the neural round's
// cost and what a copy saves, and nothing here was measured for it, so a two-lane batch does not
// copy there (it runs the neural round, as it does with copies off). Batch one is unaffected.
inline constexpr std::uint32_t kMeasuredCopyPartnerDraftWindow = 7;
// The largest batch whose rounds may be copy rounds at `draft_window`: one and two lanes at the
// measured window, one lane elsewhere.
[[nodiscard]] std::uint32_t copy_round_batch_limit(std::uint32_t draft_window) noexcept;
// The largest batch a family captures and runs.
[[nodiscard]] std::uint32_t round_family_batch_limit(const SpeculativeRoundShape& shape,
                                                     std::uint32_t max_concurrency,
                                                     std::uint32_t draft_window) noexcept;
// The longest copy a batch of `batch` rows needs before its round becomes a copy round: any copy
// the proposer offers at batch one; at batch two one that, accepted, pays for the wider round
// beside a neural partner (which must also afford the widening, NgramPartnerBalance); none above
// that.
[[nodiscard]] std::uint32_t copy_round_minimum_drafts(std::uint32_t batch) noexcept;

[[nodiscard]] std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity);
// The target's full-attention geometry and KV storage, which select the attention routes an MTP or
// DFlash round records and therefore where its graph topology classes break.
struct MtpGraphAttention {
    ops::AttentionHeadGeometry geometry;
    // The MTP layer's cache storage, and the text layers' when target_storages is empty.
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    // A per-layer text cache (EngineOptions::kv_layers): each distinct storage its full-attention
    // layers hold. The target verify runs every one of them, so a frontier breaks wherever any of
    // their routes changes. Empty: every text layer stores `storage`.
    std::vector<KvCacheStorage> target_storages;
    // The executing device's SM count, which the INT8-family prompt route plans its launch from.
    std::int32_t multiprocessor_count = 0;
};

// MtpGraphAttention::target_storages of a per-layer text cache: each distinct storage of
// `kv_layers`, in first-seen order; empty when kv_layers is (every layer stores the MTP storage).
[[nodiscard]] std::vector<KvCacheStorage> target_kv_storages(std::span<const KvCacheStorage> kv_layers);

[[nodiscard]] std::vector<GraphExecutionProfile> mtp_graph_profiles(
    std::uint32_t capacity, std::uint32_t draft_window, const MtpGraphAttention& attention);
// A round that verifies `draft_window` drafts and proposes `proposal_window` for the next round
// (an n-gram copy round verifies more than the neural window it proposes).
[[nodiscard]] std::vector<GraphExecutionProfile>
mtp_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window,
                   std::uint32_t proposal_window, const MtpGraphAttention& attention);
[[nodiscard]] std::vector<GraphExecutionProfile>
dflash_graph_profiles(SpeculativeBackend backend, std::uint32_t capacity,
                      std::uint32_t draft_window, std::uint32_t batch_size,
                      const MtpGraphAttention& attention);

// Whether this build's cards take the measured DFlash2 charge below: the RTX 30 and 40 series. The V100
// and sm_80 (GA100) have not been measured.
// NINFER_SM8X_COMPAT alone covers both of those as well.
#if defined(NINFER_SM8X_COMPAT) && !defined(NINFER_SM70) && !defined(NINFER_SM80)
inline constexpr bool kMeasuredDflash2Graphs = true;
#else
inline constexpr bool kMeasuredDflash2Graphs = false;
#endif
// The device memory a DFlash program reserves for its CUDA graphs: `per_class_bytes`, the older sum
// that charges every topology class for the driver storage they share, or less where the graphs have
// been measured, which is DFlash2 on a dense model. Measured on the RTX 3090 (2026-12-30,
// docs/performance/measurement-log.md) as the process's own device memory around every capture: a
// class costs 6 to 10 MiB with its share of the finish graphs, whatever its context, width, batch or
// KV format, and the shared storage about 2 MiB a family. Each class is charged about twice its cost
// (again for its `adapted` LoRA twin), and 512 MiB once covers the shared storage and what Windows
// takes back near a full card: its budget for the process fell by 463 MiB during some captures, and
// one lane decoded 3-5% slower with under about 450 MiB of the card free.
[[nodiscard]] std::size_t measured_dflash_graph_allowance(SpeculativeBackend backend, bool moe,
                                                          std::size_t per_class_bytes,
                                                          std::size_t classes,
                                                          bool adapted) noexcept;

[[nodiscard]] execution::MtpCausalAttentionEnvelopes
mtp_causal_attention_envelopes(std::uint32_t max_frontier, std::uint32_t k, std::uint32_t capacity);
[[nodiscard]] execution::MtpCausalAttentionEnvelopes
mtp_causal_attention_envelopes(std::uint32_t max_frontier, std::uint32_t k,
                               std::uint32_t proposal_k, std::uint32_t capacity);
// Teacher-forced decode scoring runs eagerly, but with the attention envelopes served graph decode
// captures at batch one, so it selects the same attention routes: a window of `width` columns is
// the ordinary step (width 1, ordinary_graph_profiles) or the target verify of an MTP round with
// width - 1 drafts (mtp_graph_profiles). `capacity` is the scoring Engine's context, so these are
// a served Engine's envelopes at that context.
[[nodiscard]] std::vector<GraphExecutionProfile>
served_decode_profiles(std::uint32_t capacity, std::uint32_t width,
                       const MtpGraphAttention& attention);
// The envelope the served profile holding `frontier` captures: {min+1, max+1} for the ordinary
// step, the MTP target verify's (mtp_causal_attention_envelopes at the profile's maximum)
// otherwise. Throws std::logic_error when no profile holds the frontier.
[[nodiscard]] ops::CausalAttentionExecutionEnvelope
served_decode_envelope(std::span<const GraphExecutionProfile> profiles, std::uint32_t capacity,
                       std::uint32_t width, std::uint32_t frontier);

// `append_drafts` is the round family's own: its context catch-up appends at most that many plus
// one columns, and a wider previous round is caught up before a narrower one starts.
[[nodiscard]] execution::DFlashEnvelopes dflash_envelopes(std::uint32_t max_frontier,
                                                          std::uint32_t append_drafts);

} // namespace ninfer::models::qwen3_5::detail
