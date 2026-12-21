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
 * The GDP core over one sequence's T tokens, in order, continuing its state. For each token t (the state is
 * updated token by token; c_t is the token's conv input, the concatenation q_in | k_in | v_in):
 *
 *   u_t        = silu( sum_{j=0..K-1} w_conv[c, j] * c_{t-K+1+j}[c] )      per channel c; c_{<0} from conv_state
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
 * State (one sequence; updated in place; zero both for a new sequence, see nemochonk_gdp_zero_state):
 *   conv_state  contiguous BF16 [C, K-1] (ne[0] = C: channel fastest; row j is the (j+1)-th oldest of the last
 *               K-1 conv inputs, row K-2 the newest). BF16 is lossless: the conv inputs are the BF16 projection
 *               outputs themselves, so storing them wider would only double the traffic.
 *   state       contiguous FP32 [dk, dv, H] (ne[0] = dk fastest), i.e. S_h[r][j] at j + dk*(r + dv*h).
 *
 * out is contiguous BF16 or FP32 [H*dv, T] (BF16 rounds to nearest once). No argument may overlap another.
 *
 * Execution: one block per (head, 16 rows of S_h); grid H * ceil(dv/16) (96 blocks at the model's shape). The
 * rows of S_h evolve independently given q, k_i, v_i, so each block owns its rows in registers for the whole
 * call and walks the T tokens serially inside the kernel, recomputing the head's conv / l2norm for every token
 * (the q and k channels are recomputed by each of the head's row blocks). This is the decode route and the
 * correctness-first prefill route: prefill cost grows linearly in T with a serial per-token step. A chunked
 * (WY / UT-transform) prefill is future work. The conv state is advanced by a second small kernel after the
 * recurrence, on the same stream.
 */
void nemochonk_gdp(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in, const Tensor& q_conv,
                   const Tensor& k_conv, const Tensor& v_conv, const Tensor& decay_in, const Tensor& beta_in,
                   const Tensor& A_log, const Tensor& dt_bias, const NemochonkGdpDims& dims, Tensor& conv_state,
                   Tensor& state, Tensor& out, cudaStream_t stream);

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
 * Zeroes one sequence's GDP state (conv_state and state, as nemochonk_gdp takes them) on `stream`: two
 * cudaMemsetAsync calls. All-zero bits are the start state (zeros before t = 0, S = 0) in both dtypes.
 */
void nemochonk_gdp_zero_state(Tensor& conv_state, Tensor& state, cudaStream_t stream);

} // namespace ninfer::ops
