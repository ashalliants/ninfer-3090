#pragma once

#include "ninfer/ops/attention_geometry.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::uint32_t kCausalAttentionMaximumVisibleKeys = 262144;

struct CausalAttentionExecutionEnvelope {
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
    // The call carries CausalAttentionTree masks. A [256,24,4] profile's route depends on it, so its
    // workspace and launch-shape queries need it too; the [128,32,2] profile ignores it.
    bool tree = false;
};

/**
 * Optional sliding window of a causal attention layer. keys == 0 is global causal attention.
 * Otherwise a query at absolute position p attends keys [max(0, p - keys + 1), p]: itself and
 * the keys - 1 positions before it. Registered only for the [128,32,2] profile (see
 * causal_softmax_attention); every entry without this parameter is global.
 */
struct CausalAttentionWindow {
    std::uint32_t keys = 0;
};

/**
 * Optional tree verification topology of a causal attention call. An empty ancestor_masks is the
 * ordinary sequential block. Otherwise ancestor_masks is contiguous device I64 [W,B] (W <= 64) and
 * bit i of ancestor_masks[j,b] says whether live column j sees column i of its own block: its
 * ancestors and itself, so bit j is set and every set bit is at most j. Column j's cache slot stays
 * positions[j,b] (the K/V append is unchanged), but it attends only the history before
 * positions[0,b] plus its marked block columns, and a sliding window is measured from its tree
 * position positions[0,b] + popcount(mask) - 1. Registered for the BF16 and k8i4 caches of
 * the [128,32,2] profile at grouped widths (W <= 64, and W <= 16 for k8i4 where the V100's flash
 * kernel is on), and for the pairings causal_softmax_attention_tree_supported names, whose envelope
 * sets `tree` and whose rows have valid_columns; every other pairing throws.
 */
struct CausalAttentionTree {
    Tensor ancestor_masks;
};

struct ContextAttentionExecutionEnvelope {
    std::uint32_t min_context = 0;
    std::uint32_t max_context = 0;
};

/**
 * Shared numerical contract.
 *
 * Every entry computes stable scaled dot-product Softmax Attention. Query head h reads KV head
 * floor(h / (Hq/Hkv)). Public BF16 inputs and persistent cache rows are interpreted after their
 * storage boundary. In the BFloat16 cache profile, K and V are both stored as BF16.
 * For a declared visible key set J, the independent mathematical oracle is
 *
 *   score[j]       = scale * dot(FP64(q[:,h,i]), FP64(k[:,kvh,j]))
 *   probability[j] = exp(score[j] - max(score)) / sum_x exp(score[x] - max(score))
 *   ideal[:,h,i]   = sum_j probability[j] * FP64(v[:,kvh,j]).
 *
 * Dot products, stable Softmax, and the value reduction are evaluated naively in FP64. The BF16
 * Op output is promoted to FP64 for comparison; storage rounding belongs to the Op criterion and
 * is not reproduced by the oracle.
 *
 * A causal INT8-G64 V row is interpreted by decoding each signed code c with its stored FP16 scale
 * bits: FP32(c) * FP32(scale_bits). A causal rk8v4 (packed INT4) V row stores two signed 4-bit
 * codes per byte - the even dimension d in the low nibble, the odd dimension d+1 in the high
 * nibble - plus one stored FP16 scale per 32-value group, and each code c is decoded as
 * FP32(c) * FP32(scale_bits). An rk4v4 V row is the rk8v4 one; its K row stores 4-bit Lloyd-Max
 * indices (kv_cache_append.h) that each attention route expands to their fixed INT8 codes before
 * the INT8-G64 QK path. A causal FP8-E4M3FN V row has one stored FP16 scale for D256;
 * each finite code e is decoded as FP32(e) * FP32(scale_bits). Quantized K uses the paired physical
 * representation written by kv_cache_append; its original-coordinate logical row is consumed
 * through the matching private Q/K profile. The fixed orthogonal preparation and transient Q
 * quantization are implementation details, not intermediate values in the ideal oracle above.
 *
 * NVFP4 and K8V4 profiles store R*V for the normalized Hadamard R=H256/16 and apply R^T after the
 * complete attention reduction (both K and, for these two profiles, V are stored pre-rotated; a
 * plain FP8 V plane is not rotated, so its reduction has no inverse-rotation step).
 *
 * The qualified BFloat16 compute profile keeps Q/K and persistent K at BF16 and uses native BF16
 * QK plus FP16 P/V MMA. The INT8 family (INT8-G64, rk8v4, rk4v4) uses native signed-INT8 Q/K MMA;
 * its prompt route uses FP16 P/V MMA and its small-T route uses BF16 P/V MMA. On sm_80/86/89 the
 * INT8-family prompt route accumulates P/V in FP16 over each 64-key tile and promotes that tile
 * partial to FP32 once; a tile whose largest represented V scale exceeds 8 (INT8 codes) or 127
 * (packed INT4 codes) decodes V with its scales divided by an exact power of two (and multiplies
 * the promoted partial back) so the partial, bounded by 64 * 127 * scale or 64 * 8 * scale,
 * stays finite in FP16. sm_70 has no INT8 MMA: there the INT8-G64 small-T route of the [256,24,4]
 * profile runs on FP16 MMA (mma.m8n8k4, FP32 accumulation) for the widths and key counts
 * causal_sm70_verify_hmma selects. The rotated query is rounded to FP16 with a power-of-two row
 * scale, key codes widen exactly to FP16, and each 64-group dot is scaled by its key scale in FP32;
 * P/V multiplies FP16(p * V scale * 2^u) by the exactly widened V codes, where u is a power-of-two
 * exponent per split that keeps the product a normal FP16 below 2^15 and is removed in FP32 at
 * the merge. Other sm_70 small-T calls (and NINFER_SM70_VERIFY_ATTN_HMMA=0) take INT8 dp4a QK and
 * FP32 FMA P/V on the CUDA cores. sm_100a/sm_120a use native E4M3FN QK MMA for FP8
 * and K8V4's key plane; this fork's sm_86/sm_89 build has no FP8 tensor-core path at all (unlike
 * INT8), so FP8, K8V4, and NVFP4 instead dequantize both K and V to BF16/FP16 up front and run QK
 * on native BF16 MMA, exactly as the BFloat16 profile does. NVFP4 and K8V4 never quantize Q to
 * FP4 or FP8 on any target. INT8 QK accumulates each group in INT32 and combines represented group
 * products in FP32; the other QK profiles accumulate in FP32. Every other profile retains FP32
 * accumulation for PV, and every profile keeps split state, merge, normalization, and applicable
 * Hadamard reductions in FP32. P is
 * never quantized to FP8/FP4, and only the final public output is stored as BF16. These arithmetic
 * paths are implementation profiles rather than extra public tensor boundaries. Every cache route
 * has one named numerical criterion and is checked directly against its independent oracle;
 * route-to-route parity is only supplementary evidence.
 * Newly appended rows cross their specified persistent codec boundary before attention
 * observes them.
 * Those criteria apply to the registered geometries, tested extents, conformance matrix, and
 * target-representative activation range; they are not universal error bounds for arbitrary
 * adversarial BF16 tensors.
 */

/**
 * Dense, non-causal single-segment attention.
 *
 * The registered profiles are D=72 and D=96 with Hq=Hkv=16 and scale=1/sqrt(D). q/k/v are BF16
 * [D,16,T] with contiguous feature and head dimensions; their token stride may be padded. out is
 * contiguous BF16 [D,16,T]. Every query attends all T keys. q/k/v/out are mutually non-overlapping, inputs
 * are unchanged, out is completely overwritten, and the Op has no persistent state side effect.
 * The single segment needs no transient workspace.
 */
void softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                       AttentionHeadGeometry geometry, float scale, WorkspaceArena& workspace,
                       Tensor& out, cudaStream_t stream);

/**
 * Packed block-diagonal dense attention for the same D72/H16 and D96/H16 profiles.
 *
 * cu_seqlens is contiguous device I32 [S+1], starts at 0, ends at T, and is strictly increasing.
 * Each range [cu_seqlens[s],cu_seqlens[s+1]) is an independent non-causal segment; no score crosses
 * a segment boundary. q/k/v/out have the dtype, layout, alias, numerical, mutation, and state
 * contract of softmax_attention. Opaque tile descriptors are allocated from workspace for the
 * duration of the call; a single segment consumes no capacity.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale, const Tensor& cu_seqlens,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Equal-length form of packed_softmax_attention. T is divisible by segment_length and consecutive
 * ranges [s*segment_length,(s+1)*segment_length) are the independent segments. Segment descriptors
 * are derived directly, so this form needs no workspace or descriptor-setup launch.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out, cudaStream_t stream);

/**
 * Equal-length form with a workspace. Same contract as the form above; on sm_70 it runs an FP16
 * flash-attention route whose staging comes from workspace (at most
 * packed_softmax_attention_uniform_workspace_capacity_bytes(geometry, T) bytes); elsewhere it uses
 * no workspace.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, WorkspaceArena& workspace, Tensor& out,
                              cudaStream_t stream);

/** Workspace the equal-length workspace form needs for any T in [1, max_tokens]. */
[[nodiscard]] std::size_t packed_softmax_attention_uniform_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::int32_t max_tokens);

/**
 * Return caller-owned transient capacity for every legal (T,S) pair in the inclusive envelope.
 * A pair is legal when 1 <= S <= T. An envelope with no legal pair throws; a legal single-segment
 * envelope may return zero.
 */
[[nodiscard]] std::size_t packed_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments);

/**
 * Append K/V for B independent rows and compute causal grouped-query attention.
 *
 * The registered profiles are [D,Hq,Hkv]=[256,24,4] (group 6) and [256,16,2] (group 8), with
 * scale=1/sqrt(256) and a BF16, INT8-G64, row-scaled FP8-E4M3FN, NVFP4-G16, or K8V4 cache; and
 * [128,32,2] (group 16, Muse Glimmer 1.5) with any finite positive caller-supplied scale, an
 * optional sliding window (CausalAttentionWindow) and the BF16 cache only. Every other
 * geometry/storage pairing, a window on a D256 profile, and a D256 scale other than 1/sqrt(256)
 * throw. q/out are contiguous BF16 [D,Hq,W,B], k/v are contiguous BF16
 * [D,Hkv,W,B], positions are contiguous device I32 [W,B], kv_table_rows is contiguous device I32
 * [B], and the cache planes are [D,64,Hkv,Npages] in the storage's codes. valid_columns is
 * either contiguous device I32 [B] or an empty Tensor meaning every row has W live columns. This
 * dense/masked topology is chosen by the caller and never inferred by copying device metadata to
 * the host. B=1 accepts every positive W in the current prompt/decode domain; B=2..8 accepts
 * W=1..16.
 *
 * Let Vb be W for dense input or valid_columns[b] otherwise. For live column j<Vb with absolute
 * position p=positions[j,b], query head h attends cache rows [0,p] through table row
 * kv_table_rows[b]. The current k/v row is appended before it is observed, so the formula is the
 * shared oracle above over J=[0,p], or J=[max(0,p-window+1),p] under a sliding window. A windowed
 * call reads no cache row outside the union of its live queries' windows (whole key tiles before
 * a window are skipped, not masked), so block-table entries are needed only for pages that
 * intersect [max(0,p-window+1),p] for some live p. Each masked row has a live prefix [0,Vb); its
 * live positions are sequential and address populated histories. A nonempty row repeats its last
 * live position through the inert tail; an empty row uses zero positions. Other tail values are
 * safe dummies. Tail columns do not mutate cache and produce exact BF16 zero.
 *
 * Attention consumes the paged cache directly. Caller-owned transient storage is bounded by the
 * capacity query below; implementations that need no partial state return zero capacity.
 *
 * The caller guarantees that the maximum p+1 over live rows lies within envelope. The envelope is
 * a host launch/workspace resource promise over that batch maximum, not a mask and not persistent
 * state. A masked physical width may exceed max_visible_keys when its live prefix is shorter.
 * With fixed tensor views and geometry, BF16 calls with W<=16 remain CUDA Graph update-compatible
 * across valid envelopes. Live row lengths determine the KV work partition within each capture.
 * On sm_80/86/89 the quantized storages select their route from the envelope, so their graph
 * compatibility across envelopes is described by causal_softmax_attention_launch_shape below.
 * Inputs, output, every cache plane/table, and live workspace suballocations are pairwise
 * non-overlapping. The Op overwrites every addressed cache row but owns no cache allocation,
 * frontier, request identity, or commit authority. `execution` supplies the stream and positive
 * physical SM count used for launch and workspace planning; capacity queries must use the same
 * count as execution.
 */
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution);

/**
 * The same Op with an explicit sliding window (window.keys == 0 is the form above). The envelope
 * keeps its meaning, the largest live p+1; the window only narrows the key set, and the launch
 * and workspace planning derive the windowed key range from it, so the capacity query must be
 * given the same window.
 */
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, CausalAttentionWindow window,
                              PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution);

/** The windowed Op over a draft tree's block (CausalAttentionTree); an empty tree is the form above. */
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, CausalAttentionWindow window, CausalAttentionTree tree,
                              PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution);

/**
 * Single-token global [128,32,2] K8I4 append and attention with a sigmoid gate.
 * The gate is a separate contiguous BF16 tensor shaped like q, disjoint from out.
 * Round attention to BF16 before multiplying by sigmoid(gate), then store BF16.
 * One sequence, up to 8192 visible keys. Masked output is zero. Same workspace,
 * cache writes and launch count as the corresponding ungated append.
 * Only on cards whose CardProfile::gated_attention_decode is set; it throws elsewhere.
 */
void gated_attention_decode(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& kv_table_rows, float scale, PagedKVBatchLayerView cache,
                            CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                            Tensor& out, DeviceExecutionView execution);

/**
 * Read-only single-sequence causal attention over an already populated cache.
 *
 * q/out are contiguous BF16 [D,Hq,T] of a registered profile, positions is contiguous sequential
 * device I32 [T], and cache geometry, visible rows (including the sliding window of the second
 * form), scale, numerical oracle, envelope, alias, and workspace rules
 * are the same as causal_softmax_attention. The Op accepts no new K/V and leaves every cache byte
 * unchanged; out is completely overwritten.
 */
void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out,
                                     DeviceExecutionView execution);
void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     CausalAttentionWindow window, const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out,
                                     DeviceExecutionView execution);

/**
 * Return transient capacity for every W in the inclusive interval at one exact batch size. The
 * head geometry, cache dtype, execution envelope and device SM count are fixed
 * implementation-profile inputs.
 * Invalid profiles or intervals throw. The returned capacity may be zero.
 */
[[nodiscard]] std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens, DeviceExecutionView execution);
/** The capacity of windowed calls; a sliding window bounds it by the window, not the context. */
[[nodiscard]] std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage, CausalAttentionWindow window,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens, DeviceExecutionView execution);

/**
 * Whether the quantized-cache routes take CausalAttentionTree masks at W columns: the rk4v4 cache of
 * the [256,24,4] profile at W in [4,8], on the cards whose small-T kernels run INT8 tensor cores.
 */
[[nodiscard]] bool causal_softmax_attention_tree_supported(AttentionHeadGeometry geometry,
                                                           KvCacheStorage cache_storage,
                                                           std::int32_t width) noexcept;

/**
 * How one causal_softmax_attention call executes at an exact W, B, head geometry, cache dtype,
 * envelope and device SM count (the count the call executes with). `route` identifies the selected implementation; a frontier range whose envelopes share
 * it runs the same kernels. `kernel_nodes` is the number of kernels the call enqueues, in a fixed
 * order: CUDA Graphs recorded under two envelopes with equal counts can be updated in place from
 * one to the other (only launch parameters and kernel instantiations differ), and graphs with
 * different counts cannot. Both values are opaque and only compared for equality. Invalid profiles
 * throw.
 */
struct CausalAttentionLaunchShape {
    std::uint32_t route        = 0;
    std::uint32_t kernel_nodes = 0;

    friend bool operator==(const CausalAttentionLaunchShape&,
                           const CausalAttentionLaunchShape&) = default;
};

// Launch shapes change monotonically in the visible-key count above this many keys, so a planner
// may find their changes there by bisecting on the shapes at an interval's ends. At or below it they
// need not be: a multi-row INT8-family chunked small-T launch's chunk width follows key tiers (the
// last edge is 8198 keys) that its shape does not carry, and neighbouring tiers can agree. A planner
// that must not step over a change scans every key count up to here.
inline constexpr std::uint32_t kCausalAttentionNonMonotoneShapeKeys = 8198;

[[nodiscard]] CausalAttentionLaunchShape causal_softmax_attention_launch_shape(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t tokens,
    DeviceExecutionView execution);
/** The shape of a windowed call. A window does not change the BF16 kernel sequence or its count. */
[[nodiscard]] CausalAttentionLaunchShape causal_softmax_attention_launch_shape(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage, CausalAttentionWindow window,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t tokens,
    DeviceExecutionView execution);

/**
 * Causal grouped-query attention for the fixed profile [D,Hq,Hkv]=[128,48,8], with
 * scale=1/sqrt(128). q/out are contiguous BF16 [128,48,W,B], k/v are contiguous BF16 [128,8,W,B],
 * positions is contiguous device I32 [W,B], kv_table_rows is contiguous device I32 [B], and the
 * cache is BF16. valid_columns is either contiguous device I32 [B] or an empty Tensor meaning every
 * row has W live columns. B=1 accepts every positive W; B=2..8 accepts W=1..16. The current k/v row
 * is appended before it is observed, so the formula is the shared causal GQA oracle over J=[0,p].
 * Each row's live positions are sequential, positions[j,b]=positions[0,b]+j: the wide (W>256) append
 * and attention kernels read only the first one. The caller guarantees this; positions are device
 * data, so the Op does not check it. Attention consumes the paged cache directly. Caller-owned transient storage is bounded by the
 * capacity query below. The caller guarantees the maximum p+1 over live rows lies within envelope.
 * Inputs, output, every cache plane/table, and live workspace suballocations are pairwise
 * non-overlapping. The Op overwrites every addressed cache row but owns no cache allocation,
 * frontier, request identity, or commit authority. `execution` supplies the stream and positive
 * physical SM count used for launch and workspace planning; capacity queries must use the same
 * count as execution.
 */
void causal_gqa_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                          const Tensor& positions, const Tensor& valid_columns,
                          const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                          float scale, PagedKVBatchLayerView cache,
                          CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                          Tensor& out, DeviceExecutionView execution);

/**
 * Read-only single-sequence causal grouped-query attention over an already populated cache for the
 * same [128,48,8] profile. q/out are contiguous BF16 [128,48,T], positions is contiguous sequential
 * device I32 [T], and cache geometry, visible rows, scale, numerical oracle, envelope, alias, and
 * workspace rules are the same as causal_gqa_attention. The Op accepts no new K/V and leaves every
 * cache byte unchanged; out is completely overwritten.
 */
void causal_gqa_attention_cached(const Tensor& q, const Tensor& positions,
                                 AttentionHeadGeometry geometry, float scale,
                                 const PagedKVLayerView& cache,
                                 CausalAttentionExecutionEnvelope envelope,
                                 WorkspaceArena& workspace, Tensor& out,
                                 DeviceExecutionView execution);

/**
 * Return transient capacity for every W in the inclusive interval at one exact batch size for the
 * [128,48,8] BF16 profile. Invalid profiles or intervals throw. The returned capacity may be zero.
 */
[[nodiscard]] std::size_t causal_gqa_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens, DeviceExecutionView execution);

/**
 * Non-causal grouped-query attention over persistent context plus one live query block.
 *
 * Profiles use D=128 and Hq=32. Hkv=8 takes scale=1/sqrt(128) and T=1..16.
 * Hkv=2 takes a finite positive scale and T=1..7. Both support
 * B=1..8. q/out are contiguous BF16 [128,32,T,B], query_k/query_v are contiguous BF16
 * [128,Hkv,T,B], and context_lengths, valid_columns, and table_rows are contiguous device I32 [B].
 * The read-only paged BFloat16 context uses head-major BF16 K and V planes
 * [128,64,Nphysical,Hkv].
 *
 * For row b, let L=context_lengths[b] and V=valid_columns[b]. Every live query i<V attends the
 * complete logical set consisting of context rows [0,L) followed by every temporary query K/V row
 * [0,V). There is no causal triangle. Columns i>=V are inert and produce exact BF16 zero. The
 * context and temporary query K/V remain separate physical segments; every input and cache byte is
 * unchanged, and out is the only observable mutation and is completely overwritten.
 *
 * The caller guarantees envelope.min_context <= L <= envelope.max_context and materialized block
 * table entries for every logical page intersecting [0,L). The envelope may affect finite launch
 * selection and workspace capacity, never the admitted key set or numerical result. Inputs,
 * context, output, and live workspace allocations are pairwise non-overlapping.
 */
void context_softmax_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                               const Tensor& context_lengths, const Tensor& valid_columns,
                               const Tensor& table_rows, AttentionHeadGeometry geometry,
                               float scale, const PagedKVBatchLayerView& context,
                               ContextAttentionExecutionEnvelope envelope,
                               WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Return transient capacity for every T in the inclusive optimized interval at the exact batch
 * size. The execution envelope is fixed; invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t context_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, ContextAttentionExecutionEnvelope envelope,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t batch_size);

} // namespace ninfer::ops
