// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// Mistral 5 NemoChonk's Gated DeltaProduct (GDP) linear-attention mixer (tools/nemochonk/reference.py, class GDP):
// the stateful per-sequence core (causal depthwise conv + SiLU, l2-normed q and keys, one decay and n Householder
// delta-rule updates per token, the readout) and the gated RMSNorm in front of Wo. The projections (Wq, Wk, Wv,
// Wo_gate, W_decay, W_beta, Wo) are ordinary linears run by the caller.
//
// Dimensions (the model's in brackets): H heads [24], key dim dk [128], value dim dv [64], n Householder steps per
// token [3], conv kernel K [4]. Channel groups of the conv, in this order (the checkpoint's q | k | v):
//   Cq = H*dk          q channels, head-major: channel h*dk + j
//   Ck = H*n*dk        k channels, ordered [H, n, dk]: channel (h*n + i)*dk + j
//   Cv = H*n*dv        v channels, ordered [H, n, dv]: channel (h*n + i)*dv + r
//   C  = Cq + Ck + Cv  [3072 + 9216 + 4608 = 16896]

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/** The GDP geometry. Validated against every tensor by the ops below. */
struct NemochonkGdpDims {
    int heads       = 24;  ///< H >= 1
    int key_dim     = 128; ///< dk: a multiple of 32 in [32, 256]
    int value_dim   = 64;  ///< dv in [1, 1024]
    int householder = 3;   ///< n in [1, 4]
    int conv_kernel = 4;   ///< K in [2, 8]
    /** clamp_min of the log decay g (params.json gdp.decay.lower_bound); -inf means none, as in this checkpoint. */
    float decay_lower_bound = -INFINITY;
};

/** The conv channel count C = H*dk + H*n*dk + H*n*dv. */
long long nemochonk_gdp_conv_channels(const NemochonkGdpDims& dims);

/**
 * The GDP core over a batch of rows. A call processes T columns (tokens) grouped into B rows; row r is the
 * contiguous columns row_begin[r] .. row_begin[r+1]-1 of one sequence, held in lane slot row_slot[r], at the
 * positions that follow whatever that slot has already processed. Each row continues its slot's state (conv window
 * and recurrent state) and leaves it advanced past its columns, so splitting a sequence into rows across calls in
 * any way gives the same result as one call over all of it. For each token t of a row, in order (c_t is the
 * token's conv input, the concatenation q_in | k_in | v_in):
 *
 *   u_t        = silu( sum_{j=0..K-1} w_conv[c, j] * c_{t-K+1+j}[c] )      per channel c; c before the row from
 *                                                                          the slot's conv state
 *   q          = l2norm(u_q[h])                                           [dk]
 *   k_i        = l2norm(u_k[h, i]),  v_i = u_v[h, i]                      i = 0..n-1, [dk] / [dv]
 *   g          = max(-exp(A_log[h]) * softplus(decay_in[h, t] + dt_bias[h]), decay_lower_bound)
 *   b_i        = sigmoid(beta_in[h*n + i, t])
 *   S_h       <- exp(g) * S_h                                             decay once per token
 *   S_h       <- S_h + b_i * (v_i - S_h k_i) k_i^T     for i = 0..n-1      S_h is [dv, dk]
 *   out[h*dv + r, t] = (S_h q)[r] / sqrt(dk)                              after the last update
 *
 * with l2norm(x) = x / sqrt(sum x^2 + 1e-6), silu(x) = x / (1 + exp(-x)) and softplus(x) = log1p(exp(x)) (x for
 * x > 20, as torch's threshold). All arithmetic is FP32.
 *
 * Inputs, exactly as `x @ W^T` produces them (columns are tokens; a row stride nb[1] larger than the row is
 * allowed for every [rows, T] input, so q/k/v may be slices of one fused projection output):
 *   q_in     BF16 [H*dk, T]       k_in BF16 [H*n*dk, T]       v_in BF16 [H*n*dv, T]
 *   q_conv   BF16 [K, H*dk]       k_conv BF16 [K, H*n*dk]     v_conv BF16 [K, H*n*dv]
 *            (the checkpoint's *_conv1d.weight [rows, K] row-major: ne[0] = K, contiguous)
 *   decay_in BF16 [H, T] (= W_decay x),  beta_in BF16 [H*n, T] (= W_beta x)
 *   A_log, dt_bias  contiguous BF16 [H]
 *
 * Batch metadata (device, contiguous I32; read on the device only, so a CUDA graph can capture the call):
 *   row_begin [B+1]  column offsets: 0 = row_begin[0] <= row_begin[1] <= ... <= row_begin[B] = T (empty rows allowed)
 *   row_slot  [B]    the slot of each row, in [0, slots); no slot may appear twice in one call
 *   max_len          a host upper bound of every row's length (1 for decode). Grid and workspace sizes depend only
 *                    on T, B and max_len, never on the metadata's contents. A row longer than max_len traps the
 *                    kernel (the launch count is planned from it, so such a row could not be run whole).
 *
 * State, per slot (updated in place; zero a new sequence's slot first with nemochonk_gdp_zero_slot):
 *   conv_states contiguous BF16 [C, K-1, slots] (ne[0] = C: channel fastest; row j of a slot is the (j+1)-th oldest
 *               of its last K-1 conv inputs, row K-2 the newest). BF16 is lossless: the conv inputs are the BF16
 *               projection outputs themselves.
 *   states      contiguous FP32 [dk, dv, H, slots] (ne[0] = dk fastest), i.e. S_h[r][j] of slot s at
 *               j + dk*(r + dv*(h + H*s)).
 *
 * out is contiguous BF16 or FP32 [H*dv, T] (BF16 rounds to nearest once). workspace is U8 with at least
 * nemochonk_gdp_workspace_bytes(dims, T, B, max_len) bytes (it may be an empty tensor when that is 0). No argument
 * may overlap another.
 *
 * Execution. Rows shorter than nemochonk_gdp_chunk_threshold() (decode, MTP verify, short tails) run the recurrent
 * kernel: one block per (head, 64 rows of S_h, row), the head's state slice in registers, the row's tokens walked
 * serially with conv, silu, l2norm, decay, the n updates and the readout fused; the slot's state is read and written
 * once per call. Longer rows (prefill) run the chunkwise form: DeltaProduct over T tokens is a gated DeltaNet over
 * n*T virtual tokens (the decay on each token's first virtual step, an output after its last), solved per chunk
 * of 16 tokens with the WY / UT transform (chunk-parallel), then a short serial scan over chunks carries the FP32
 * state. The conv states are advanced at the end of the call.
 */
struct NemochonkGdpSnapshots;
void nemochonk_gdp(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in, const Tensor& q_conv,
                   const Tensor& k_conv, const Tensor& v_conv, const Tensor& decay_in, const Tensor& beta_in,
                   const Tensor& A_log, const Tensor& dt_bias, const NemochonkGdpDims& dims, const Tensor& row_begin,
                   const Tensor& row_slot, std::int32_t max_len, Tensor& conv_states, Tensor& states, Tensor& out,
                   Tensor& workspace, cudaStream_t stream, const NemochonkGdpSnapshots* snapshots = nullptr);

/**
 * Per-column states of short rows, so a speculative verify row can be cut back (MTP: the drafts after the first
 * rejected one are dropped). With `snapshots`, nemochonk_gdp also writes, for each row and each of its columns t
 * before its last (t < columns), the conv window and recurrent state its slot would hold had the row ended after
 * column t, at index (slot * columns + t). The states it leaves and its out are unchanged. Every row must take the
 * recurrent route: max_len <= columns + 1 (and columns in [1, 30]).
 *   conv    contiguous BF16 [C, K-1, columns, slots]   (a column is one slot's conv window)
 *   states  contiguous FP32 [dk*dv, H, columns, slots] (a column is one slot's recurrent state)
 * None may overlap an input, a state, out or each other.
 */
struct NemochonkGdpSnapshots {
    Tensor conv;
    Tensor states;
};

/** Copies snapshot `column` of `slot` back into the slot's conv window and recurrent state (two device copies). */
void nemochonk_gdp_restore_column(const NemochonkGdpSnapshots& snapshots, std::int32_t column, std::int32_t slot,
                                  Tensor& conv_states, Tensor& states, cudaStream_t stream);

/** The workspace nemochonk_gdp needs for a call of T columns in B rows, no row longer than max_len (bytes; may be 0). */
std::size_t nemochonk_gdp_workspace_bytes(const NemochonkGdpDims& dims, std::int32_t T, std::int32_t B,
                                          std::int32_t max_len);

/** Rows of at least this many columns take the chunkwise (prefill) route; shorter ones the recurrent kernel. */
std::int32_t nemochonk_gdp_chunk_threshold();

/**
 * The gated RMSNorm in front of Wo, per head h and token t, over the head's dv values:
 *
 *   y[r]                 = o[h*dv + r, t] * silu(gate[h*dv + r, t])
 *   out[h*dv + r, t]     = BF16( y[r] * rsqrt((1/dv) * sum_r y[r]^2 + eps) * weight[h*dv + r] ).
 *
 * FP32 arithmetic. o is contiguous BF16 or FP32 [H*dv, T]; gate BF16 [H*dv, T] (= Wo_gate x; a row stride nb[1]
 * is allowed); weight contiguous BF16 [H*dv] (the checkpoint's o_norm.weight, one weight per channel); out
 * contiguous BF16 [H*dv, T], may be o itself when o is BF16 (in place) but must not overlap gate. dv in
 * [1, 1024], eps positive and finite. One warp per (head, token).
 */
void nemochonk_gdp_gated_norm(const Tensor& o, const Tensor& gate, const Tensor& weight, int heads, float eps,
                              Tensor& out, cudaStream_t stream);

/**
 * Zeroes one slot's GDP state (its conv window in conv_states and its recurrent state in states, as nemochonk_gdp
 * takes them) on `stream`: two cudaMemsetAsync calls. All-zero bits are the start state (zeros before t = 0, S = 0).
 * slot is a host value in [0, slots).
 */
void nemochonk_gdp_zero_slot(Tensor& conv_states, Tensor& states, std::int32_t slot, cudaStream_t stream);

/** Zeroes every slot's GDP state (both tensors whole) on `stream`. */
void nemochonk_gdp_zero_state(Tensor& conv_state, Tensor& state, cudaStream_t stream);

} // namespace ninfer::ops
