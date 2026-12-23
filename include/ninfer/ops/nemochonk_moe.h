// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// Mistral 5 NemoChonk's shortcut latent MoE (tools/nemochonk/reference.py: MoE, clamped_relu2,
// mxfp8_fake_quant, dequant_mxfp4) and the small elementwise ops its FFNs share.
//
//   s   = sigmoid(router logits)                       nemochonk_moe_route
//   ids = top_k of s + bias;  p = routed_scale * s[ids] / sum s[ids]
//   r   = sum_j p_j W2_e(j) q(relu(c tanh(W1_e(j) q(z) / c))^2)     nemochonk_mxfp4_experts
//
// The routed experts are a `mxfp4` bank in the `mxfp4_up_down_record_v1` layout
// (docs/maintainer/tensor-formats.md Section 3.7, storage-layouts.md Section 8): one record per expert holding
// the up matrix W1 [I, L] (K = L) and the down matrix W2 [L, I] (K = I), each as E2M1 code bytes (element 2j in
// the low nibble of byte j) and one E8M0 scale byte per 32 K elements. At NemoChonk's [512, 768, 4096] a record
// is 3,342,336 bytes. q is the trained MXFP8 activation coding (nemochonk_mxfp8_fake_quant).
//
// Layout: activations are [features, T] with the features of a token contiguous (ne[0] fastest); T tokens of one
// sequence. Routing is [top_k, T] (a token's top_k slots contiguous).

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight_view.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/** Limits of the NemoChonk MoE ops. */
inline constexpr int kNemochonkMoeMaxExperts = 4096;
inline constexpr int kNemochonkMoeMaxTopK    = 64;
inline constexpr int kNemochonkMoeMaxDim     = 16384; // L and I

/**
 * The sigmoid router with a selection-only bias (renorm_strategy NORMALIZED_SIGMOID, router_bias_space score).
 * For each token t, over the E experts:
 *
 *   s[e]          = sigmoid(logits[e, t])                         = 1 / (1 + expf(-logit)), FP32
 *   key[e]        = s[e] + bias[e]                                FP32 add
 *   ids[:, t]     = the top_k experts by key, in descending key order; an exact tie of keys goes to the lower
 *                   expert id (+0 and -0 tie)
 *   weights[j, t] = s[ids[j, t]] / sum_j' s[ids[j', t]] * routed_scale   (sum in j order, FP32)
 *
 * When a selected s is below FLT_MIN (its logit below about -87: 0 or subnormal in FP32), the same ratio is
 * computed from log s = logit - log1p(e^logit) instead, as exp(log s_j - max_j' log s_j') normalised, so the
 * weights keep FP32 precision and finite logits never give NaN.
 *
 * The bias only picks experts; the weights use the unbiased s. torch.topk (the reference) leaves the order of
 * exact ties unspecified and on CPU picked higher ids in a test (tests/ops/nemochonk_moe_reference_test.cpp), so
 * the two agree whenever the k-th and (k+1)-th keys differ, which is every practical case for FP32 sums.
 *
 * logits is contiguous FP32 [E, T] (the router linear's output x W_gate^T), bias contiguous FP32 [E]; ids is
 * contiguous I32 [top_k, T] and weights contiguous FP32 [top_k, T]. 1 <= top_k <= min(E, 64), E <= 4096,
 * routed_scale finite. Non-finite logits or bias give unspecified ids. No workspace or state.
 */
void nemochonk_moe_route(const Tensor& logits, const Tensor& bias, int top_k, float routed_scale, Tensor& ids,
                         Tensor& weights, cudaStream_t stream);

/**
 * Where one expert's four parts sit inside its `mxfp4_up_down_record_v1` record (byte offsets from the record's
 * first byte), and the bank's latent size L (= the layout's H) and intermediate size I.
 */
struct NemochonkMxfp4RecordGeometry {
    std::int32_t latent       = 0; // L: W1's K and W2's rows
    std::int32_t intermediate = 0; // I: W1's rows and W2's K
    std::uint64_t up_code_offset    = 0; // W1 codes  [I, L/2]
    std::uint64_t up_scale_offset   = 0; // W1 scales [I, L/32]
    std::uint64_t down_code_offset  = 0; // W2 codes  [L, I/2]
    std::uint64_t down_scale_offset = 0; // W2 scales [L, I/32]
};

/**
 * The record geometry of an `mxfp4` bank in the `mxfp4_up_down_record_v1` layout (shape [E, L, I]), derived from
 * mxfp4_record_part. Throws std::invalid_argument for any other format or layout, or a shape the experts op
 * does not accept (L, I multiples of 32 in [32, 16384]).
 */
[[nodiscard]] NemochonkMxfp4RecordGeometry nemochonk_mxfp4_record_geometry(const WeightGeometry& bank);

/**
 * Workspace bytes nemochonk_mxfp4_experts takes from `work` for L, I, top_k and T (256-byte aligned parts):
 * g (BF16 [I, top_k T]) and the weighted pair outputs (FP32 [L, top_k T]); for T >= 2 also the coded activations
 * (BF16 [L, T]), the pairs sorted by expert and the tile list. Non-decreasing in T.
 */
[[nodiscard]] std::size_t nemochonk_mxfp4_experts_workspace_bytes(int latent, int intermediate, int top_k,
                                                                  int tokens);

/**
 * The routed experts of the latent MoE, weighted and summed per token:
 *
 *   for each token t and slot j, e = ids[j, t]:
 *     x        = q(z[:, t])                                            (L values)
 *     y[n]     = sum_k W1_e[n, k] x[k]                                 n in [0, I)
 *     h[n]     = relu(clamp * tanhf(y[n] / clamp))^2
 *     g        = q(h)                                                  (I values)
 *     out[m,t] = sum_j weights[j, t] * sum_k W2_e[m, k] g[k]           m in [0, L)
 *
 * q is nemochonk_mxfp8_fake_quant's MXFP8 coding (one power-of-two scale per 32 consecutive values) when
 * act_mxfp8 is set (the trained numerics, vLLM's SM100 path), else the identity. W1_e and W2_e are expert e's
 * MXFP4 matrices, W = e2m1(code) * 2^(scale - 127), exact.
 *
 * Inputs: z contiguous BF16 [L, T] (the latent W_down x_shortcut); ids contiguous I32 [top_k, T] and weights
 * contiguous FP32 [top_k, T] as nemochonk_moe_route writes them (a token's experts may repeat across tokens;
 * a repeat within one token is summed twice). record_ptrs is contiguous I64 [E]: entry e is the address of
 * expert e's record, readable by the device: device memory, or pinned host memory mapped into the device's
 * address space (cudaHostAlloc with cudaHostAllocMapped, or registered with cudaHostRegisterMapped; with
 * unified addressing the host pointer is the device pointer). geometry gives the parts' offsets inside a record.
 * out is contiguous FP32 [L, T].
 *
 * The caller guarantees residency: every record a slot names is valid and stays readable until the call's work
 * finishes on `stream`. The device cannot report a bad slot to the host, so an id outside [0, E), a null
 * record address or one not 16-byte aligned traps the kernel (the context then fails with a launch error) rather
 * than producing silent garbage. Scale words must be <= 252 (the format's rule; the loader checks it).
 *
 * Numerics: the products are exact; each output of W1 and W2 accumulates in FP32 (BF16 tensor-core MMA with
 * FP32 accumulation, K order unspecified), so h and out differ from an FP64 evaluation by FP32 rounding of the
 * sums, and with act_mxfp8 a value of h within that rounding of an E4M3 rounding boundary may code one E4M3 step
 * differently. The activations enter the MMA as BF16: x and g with act_mxfp8 are E4M3 values times a power of two
 * and so exact in BF16 (except values below 2^-133 in a group whose amax is below about 2^-115, which flush);
 * without act_mxfp8, z is already BF16 and h is rounded to BF16 (as vLLM's BF16 expert backends do; the CPU
 * reference keeps h in FP32). The slots are summed in j order, deterministically. Every (token, slot) pair is
 * computed with the same per-row K order on both paths below, so a token's output is bit-identical whatever T is,
 * which other tokens share the call, and whether its records sit in device or mapped host memory.
 *
 * Cost, by T (chosen on the host):
 *   T = 1   reads each slot's record once (top_k record reads; memory-bound, three launches).
 *   T >= 2  groups the pairs by expert on the device (four launches): each distinct expert's record is read once
 *           per 32 of its pairs, and every K step of it multiplies all those pairs on the tensor cores. B decode
 *           lanes sharing experts read each shared record once instead of once per lane; prefill at T = 2048,
 *           top 10, E = 512 reads at most 832 records instead of 20,480 (an expert's tiles are adjacent in the
 *           grid, so its repeat reads can hit L2; not measured yet). This matters most for records in mapped
 *           host memory, where every read that misses L2 crosses PCIe.
 * The grid and workspace depend only on T, top_k and E (the tile list is sized for the worst case and unused
 * entries exit at once), so one captured graph serves every routing.
 *
 * Limits: L and I multiples of 32 in [32, 16384], 1 <= top_k <= 64, 1 <= E <= 4096, top_k * T < 2^30; offsets
 * 16-byte aligned and the parts inside the record (checked against nothing: the geometry is trusted).
 *
 * Workspace: nemochonk_mxfp4_experts_workspace_bytes(L, I, top_k, T) bytes from `work` (released on return,
 * stream ordered). out must not overlap any input. No allocation or host synchronization: graph capturable.
 */
void nemochonk_mxfp4_experts(const Tensor& z, const Tensor& ids, const Tensor& weights, const Tensor& record_ptrs,
                             const NemochonkMxfp4RecordGeometry& geometry, float clamp, bool act_mxfp8, Tensor& out,
                             WorkspaceArena& work, cudaStream_t stream);

/**
 * Elementwise clamped ReLU^2 (the dense and expert FFN activation):
 *
 *   out = relu(clamp * tanhf(x / clamp))^2         (FP32 maths; the reference's order of operations)
 *
 * so outputs lie in [0, clamp^2). x and out are contiguous, same element count, each BF16 or FP32 (a BF16 output
 * is rounded to nearest even); out may be x itself (same dtype). clamp positive and finite. No workspace.
 */
void nemochonk_relu2_clamp(const Tensor& x, float clamp, Tensor& out, cudaStream_t stream);

/**
 * The trained MXFP8 activation coding, one power-of-two scale per 32 consecutive values along ne[0]:
 *
 *   s      = 2^ceil(log2(amax / 448)), exponent clamped to [-127, 127]; amax = 0 gives 2^-127
 *   out[i] = e4m3(x[i] / s) * s                  e4m3: round to nearest even, saturating at +-448
 *
 * amax / 448 is evaluated in FP64 so the ceiling is exact (an exact power of two keeps its exponent).
 * x and out are contiguous with the same shape, each BF16 or FP32, ne[0] % 32 == 0; out may be x itself (same
 * dtype). Exact: the coded value is representable in FP32, and in BF16 when x is BF16 (signed zeros kept).
 * Non-finite inputs give unspecified results. No workspace.
 */
void nemochonk_mxfp8_fake_quant(const Tensor& x, Tensor& out, cudaStream_t stream);

/**
 * The mailbox between nemochonk_expert_faults and the host thread that serves it, in mapped pinned host memory
 * (cudaHostAllocMapped): one request at a time, since the calls it serves run on one stream.
 *
 *   the kernel writes bank, count, experts[0 .. count) and routed, then request = the next sequence number
 *   the host reads them, writes updates entries of (update_keys, update_records) and failed, then reply = request
 */
struct NemochonkExpertFaultMailbox {
    std::uint32_t request = 0;  // kernel: the sequence number of the posted request (1, 2, ...)
    std::uint32_t reply   = 0;  // host: the sequence number of the request answered
    std::uint32_t bank    = 0;  // kernel: the bank whose call faulted
    std::uint32_t count   = 0;  // kernel: entries in experts
    std::uint32_t updates = 0;  // host: entries in update_keys and update_records
    std::uint32_t failed  = 0;  // host: nonzero when the request could not be served (the kernel traps)
    std::uint64_t routed[kNemochonkMoeMaxExperts / 64] = {};          // kernel: the bank's routed experts, one bit each
    std::uint32_t experts[kNemochonkMoeMaxExperts]     = {};          // kernel: routed experts with a null table entry
    std::uint32_t update_keys[2 * kNemochonkMoeMaxExperts]    = {};   // host: table index (bank * E + expert)
    std::uint64_t update_records[2 * kNemochonkMoeMaxExperts] = {};   // host: the record's device address, or 0
};

/**
 * Faults in the routed records a partial resident expert table lacks (models/nemochonk/execution/resident_experts.h).
 * Over the call's routed ids of bank `bank` (contiguous I32 [top_k, T]; entries outside [0, E) ignored), finds every
 * expert e whose entry table[bank * E + e] is null. None: returns at once (one small kernel, nothing else). Otherwise
 * posts them to `mailbox` (its device address) with the next value of the device counter `*sequence`, waits for the
 * host's reply, and writes each update (key -> address, 0 for a record that left for the file) into `table`
 * (contiguous I64 [banks * E], the whole table). A reply with failed set, or none within 30 s, traps (a sticky
 * context error: the forward cannot read a record that is not there). E <= 4096. One block; graph capturable (the
 * counter lives on the device); the stream waits while the host serves the request.
 */
void nemochonk_expert_faults(const Tensor& ids, int bank, int experts, Tensor& table, NemochonkExpertFaultMailbox* mailbox,
                             std::uint32_t* sequence, cudaStream_t stream);

/**
 * Where nemochonk_stage_misses copies the records it stages, and how it tells RAM addresses from VRAM ones.
 * `records`: `capacity` device slots of `record_bytes` each (a multiple of 16); `sources` (device, `capacity` entries)
 * and `staged` (device, one) are its scratch. `host_ranges`: `host_range_count` device pairs [begin, end) of the
 * mapped RAM the table may name (the RAM slot chunks); any other address is VRAM.
 */
struct NemochonkStaging {
    std::uint8_t* records          = nullptr;
    int capacity                   = 0;
    std::uint64_t record_bytes     = 0;
    std::uint64_t* sources         = nullptr;
    std::uint32_t* staged          = nullptr;
    const std::uint64_t* host_ranges = nullptr;
    int host_range_count           = 0;
};

/**
 * Stages the routed records a resident expert table names in mapped RAM into VRAM before the experts read them
 * (models/nemochonk/execution/resident_experts.h). Over the call's routed ids (contiguous I32 [top_k, T]; entries
 * outside [0, E) ignored), `out_table` (contiguous I64 [E]) becomes `table` (one bank's I64 [E]) with each routed
 * entry inside a host range replaced by a staging slot, up to `capacity` of them (the rest keep their RAM address
 * and are read in place), and the records are copied there by `copy_blocks` blocks of wide loads: many more bytes in
 * flight over PCIe than the experts kernel's own reads of a record in place. The bytes read are the same, so the
 * experts give the same result. Two launches of fixed grids; graph capturable. E <= 4096.
 */
void nemochonk_stage_misses(const Tensor& ids, const Tensor& table, const NemochonkStaging& staging, Tensor& out_table, int copy_blocks,
                            cudaStream_t stream);

/** The most frames and experts a bank nemochonk_cache_experts takes (its one block scores the frames in shared memory). */
inline constexpr int kNemochonkCacheMaxFrames = 8192;

/**
 * The device state of an inclusive expert cache: a record has a home in mapped RAM, a copy in a device frame, or both.
 * One without a home (home 0) is always in a frame. Keys are bank * E + expert. All pointers are device memory; the
 * caller initialises table = home and frame_key = -1, except for the records without a home (table = their frame,
 * frame_key = their key), and the rest 0. At most frame_count - E records may lack a home.
 */
struct NemochonkExpertCache {
    std::uint64_t* table            = nullptr; // [banks * E] where to read each record: its frame, else its home
    std::uint64_t* home             = nullptr; // [banks * E] each record's mapped RAM address (16-byte aligned), 0: none
    const std::uint64_t* frames     = nullptr; // [frame_count] each frame's address (16-byte aligned)
    std::int32_t* frame_key         = nullptr; // [frame_count] the record each frame holds, -1: none
    float* count                    = nullptr; // [banks * E] uses, decayed to the record's last use
    std::uint32_t* used             = nullptr; // [banks * E] the step of its last use
    std::uint32_t* clock            = nullptr; // [1] steps (calls of this Op)
    std::uint64_t* copies           = nullptr; // [3 * E] scratch: the step's sources, its destinations, where what those hold goes first (0: nowhere)
    std::uint32_t* copy_count       = nullptr; // [1] scratch
    std::uint64_t* stats            = nullptr; // [4] distinct records routed, of those the ones already in a frame, homes swapped, records copied on a guess
    int frame_count                 = 0;       // E <= frame_count <= kNemochonkCacheMaxFrames
    std::uint64_t record_bytes      = 0;       // a multiple of 16
    float half_life                 = 0;       // of a count, in steps; positive
};

/**
 * Brings the routed records of bank `bank` into device frames (models/nemochonk/execution/resident_experts.h). Over
 * the call's routed ids (contiguous I32 [top_k, T]; entries outside [0, E) ignored), one step:
 *
 *   every distinct routed record:  count = count * 2^(-(step - used) / half_life) + 1, used = step
 *   every one without a frame takes the frame of the lowest score among those not holding a routed record of this
 *   call (free frames first, ties to the lower key), score = count * 2^(-age / half_life) / age, age = step - used;
 *   the record that leaves is read from its home again (nothing to copy back), the new one is copied home -> frame
 *   when the one that leaves has no home, it takes the home of the most-used (count * 2^(-age / half_life), ties to the
 *   higher key) record that was in a frame before the call and still is, and its bytes are copied there; that record is
 *   the one without a home from then on, so the homes gather under the records that do leave
 *
 * so afterwards every routed entry of `table` names a frame holding the record's bytes. The victims do not depend on
 * thread timing; which of a step's missing records lands in which of them may. A record is copied once a miss. Two
 * launches of fixed grids (`copy_blocks` blocks copy); graph capturable. E <= 4096, banks * E <= 2^19.
 */
void nemochonk_cache_experts(const Tensor& ids, int bank, int banks, int experts, const NemochonkExpertCache& cache, int copy_blocks,
                             cudaStream_t stream);

/**
 * Copies the records of bank `bank` that `ids` (contiguous I32 [k, T], entries outside [0, E) ignored) guesses its next
 * step will route into frames ahead of that step, so it finds them there. Runs after the last nemochonk_cache_experts
 * and may run beside the experts reading that step's records: none of those leaves its frame, and neither does a guessed
 * record nor one without a home. The victims are otherwise that Op's. Uses, counts and the clock stay as they are, so a
 * wrong guess is among the first to leave. Stops early when no frame may be taken. A guess only moves records: what a
 * routed entry of `table` reads is the record's bytes either way. Graph capturable.
 */
void nemochonk_cache_guess(const Tensor& ids, int bank, int banks, int experts, const NemochonkExpertCache& cache, int copy_blocks,
                           cudaStream_t stream);

} // namespace ninfer::ops
