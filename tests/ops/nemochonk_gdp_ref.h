// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// FP64 oracles of Mistral 5 NemoChonk's wide residual and Gated DeltaProduct mixer, restating
// tools/nemochonk/reference.py (wide_read, wide_write, Model.hidden's stream init and readout, class GDP) in the
// layouts of include/ninfer/ops/nemochonk_residual.h and nemochonk_gdp.h. Host-only: no CUDA. Checked against the
// Python reference's golden vectors by ninfer_nemochonk_gdp_reference_test; the GPU test
// (ninfer_nemochonk_gdp_test) compares the kernels with these.
//
// Every array is a flat std::vector<double> in the tensors' order (ne[0] fastest):
//   streams      [T][S][D]          value d of stream s of token t at d + D*(s + S*t)
//   activations  [T][rows]          q [T][H*dk], k [T][H*n*dk], v [T][H*n*dv], decay_in [T][H], beta_in [T][H*n]
//   conv weights [rows][K]          the checkpoint's *_conv1d.weight
//   conv state   [K-1][C]           row j = the (j+1)-th oldest of the last K-1 conv inputs, channels q | k | v
//   state        [H][dv][dk]        S_h[r][j]
// A batched call's per-slot state (conv_states [C, K-1, slots], states [dk, dv, H, slots]) is one State per slot,
// slot-major: slot s's State is exactly the s-th [K-1][C] / [H][dv][dk] block of those tensors.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::test::nemochonk_gdp_ref {

using Vec = std::vector<double>;

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) { return x / (1.0 + std::exp(-x)); }
// torch.nn.functional.softplus (beta 1, threshold 20).
inline double softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

// ------------------------------------------------------------------------------------------- wide residual

/** Model.hidden's start: every stream is the token's embedding. embedding [T][D] -> streams [T][S][D]. */
inline Vec wide_init(const Vec& embedding, std::int64_t d, std::int64_t s, std::int64_t t) {
    Vec out(static_cast<std::size_t>(d * s * t));
    for (std::int64_t ti = 0; ti < t; ++ti)
        for (std::int64_t si = 0; si < s; ++si)
            for (std::int64_t di = 0; di < d; ++di) out[(ti * s + si) * d + di] = embedding[ti * d + di];
    return out;
}

/** wide_read: RMSNorm(sum_s sigmoid(logit_s) stream_s) * norm. streams [T][S][D] -> [T][D]. */
inline Vec wide_read(const Vec& streams, const Vec& logit, const Vec& norm, double eps, std::int64_t d,
                     std::int64_t s, std::int64_t t) {
    Vec out(static_cast<std::size_t>(d * t));
    for (std::int64_t ti = 0; ti < t; ++ti) {
        double sum = 0.0;
        Vec mix(static_cast<std::size_t>(d), 0.0);
        for (std::int64_t di = 0; di < d; ++di) {
            for (std::int64_t si = 0; si < s; ++si) mix[di] += sigmoid(logit[si]) * streams[(ti * s + si) * d + di];
            sum += mix[di] * mix[di];
        }
        const double inv = 1.0 / std::sqrt(sum / static_cast<double>(d) + eps);
        for (std::int64_t di = 0; di < d; ++di) out[ti * d + di] = mix[di] * inv * norm[di];
    }
    return out;
}

/** wide_write, in place: stream_s = (1 - max_forget sigmoid(-ret_s)) stream_s + 2 sigmoid(write_s) update. */
inline void wide_write(Vec& streams, const Vec& update, const Vec& write_logit, const Vec& retention_logit,
                       double max_forget, std::int64_t d, std::int64_t s, std::int64_t t) {
    for (std::int64_t si = 0; si < s; ++si) {
        const double write     = 2.0 * sigmoid(write_logit[si]);
        const double retention = 1.0 - max_forget * sigmoid(-retention_logit[si]);
        for (std::int64_t ti = 0; ti < t; ++ti)
            for (std::int64_t di = 0; di < d; ++di) {
                double& x = streams[(ti * s + si) * d + di];
                x         = retention * x + write * update[ti * d + di];
            }
    }
}

// ------------------------------------------------------------------------------------------- GDP

struct Dims {
    std::int64_t heads, dk, dv, n, kernel;
    double decay_lower_bound = -std::numeric_limits<double>::infinity();

    std::int64_t cq() const { return heads * dk; }
    std::int64_t ck() const { return heads * n * dk; }
    std::int64_t cv() const { return heads * n * dv; }
    std::int64_t channels() const { return cq() + ck() + cv(); }
};

struct State {
    Vec conv; // [K-1][C]
    Vec s;    // [H][dv][dk]
};

inline State zero_state(const Dims& g) {
    return {Vec(static_cast<std::size_t>((g.kernel - 1) * g.channels()), 0.0),
            Vec(static_cast<std::size_t>(g.heads * g.dv * g.dk), 0.0)};
}

/** FLA's l2norm: x / sqrt(sum x^2 + 1e-6), in place over n values. */
inline void l2norm(double* x, std::int64_t n) {
    double sum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) sum += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(sum + 1e-6);
    for (std::int64_t i = 0; i < n; ++i) x[i] *= inv;
}

/**
 * The GDP core over T tokens continuing `st` (updated): returns o [T][H*dv] = S_h q / sqrt(dk) after each token's
 * decay and n Householder updates (GDP.__call__ before the gated norm).
 */
inline Vec gdp(const Vec& q, const Vec& k, const Vec& v, const Vec& wq, const Vec& wk, const Vec& wv,
               const Vec& decay_in, const Vec& beta_in, const Vec& a_log, const Vec& dt_bias, const Dims& g,
               State& st, std::int64_t t) {
    const std::int64_t H = g.heads, dk = g.dk, dv = g.dv, n = g.n, K = g.kernel, C = g.channels();
    const std::int64_t cq = g.cq(), ck = g.ck(), cv = g.cv();
    if (static_cast<std::int64_t>(st.conv.size()) != (K - 1) * C || static_cast<std::int64_t>(st.s.size()) != H * dv * dk)
        throw std::invalid_argument("nemochonk_gdp_ref::gdp: state sizes do not match the dims");
    Vec out(static_cast<std::size_t>(t * H * dv));
    Vec u(static_cast<std::size_t>(C));
    for (std::int64_t ti = 0; ti < t; ++ti) {
        // Causal depthwise conv over the window [state rows..., this token] and silu; then shift the window.
        for (std::int64_t c = 0; c < C; ++c) {
            double x_now;
            const double* w;
            if (c < cq) {
                x_now = q[ti * cq + c], w = &wq[c * K];
            } else if (c < cq + ck) {
                x_now = k[ti * ck + (c - cq)], w = &wk[(c - cq) * K];
            } else {
                x_now = v[ti * cv + (c - cq - ck)], w = &wv[(c - cq - ck) * K];
            }
            double acc = 0.0;
            for (std::int64_t j = 0; j < K - 1; ++j) acc += w[j] * st.conv[j * C + c];
            acc += w[K - 1] * x_now;
            u[c] = silu(acc);
            for (std::int64_t j = 0; j + 1 < K - 1; ++j) st.conv[j * C + c] = st.conv[(j + 1) * C + c];
            st.conv[(K - 2) * C + c] = x_now;
        }
        for (std::int64_t h = 0; h < H; ++h) {
            Vec qh(&u[h * dk], &u[h * dk] + dk);
            l2norm(qh.data(), dk);
            double lg = -std::exp(a_log[h]) * softplus(decay_in[ti * H + h] + dt_bias[h]);
            if (lg < g.decay_lower_bound) lg = g.decay_lower_bound;
            const double alpha = std::exp(lg);
            double* S          = &st.s[h * dv * dk];
            for (std::int64_t i = 0; i < dv * dk; ++i) S[i] *= alpha;
            for (std::int64_t i = 0; i < n; ++i) {
                Vec ki(&u[cq + (h * n + i) * dk], &u[cq + (h * n + i) * dk] + dk);
                l2norm(ki.data(), dk);
                const double* vi = &u[cq + ck + (h * n + i) * dv];
                const double b   = sigmoid(beta_in[ti * H * n + h * n + i]);
                for (std::int64_t r = 0; r < dv; ++r) {
                    double dot = 0.0;
                    for (std::int64_t j = 0; j < dk; ++j) dot += S[r * dk + j] * ki[j];
                    const double coef = b * (vi[r] - dot);
                    for (std::int64_t j = 0; j < dk; ++j) S[r * dk + j] += coef * ki[j];
                }
            }
            for (std::int64_t r = 0; r < dv; ++r) {
                double dot = 0.0;
                for (std::int64_t j = 0; j < dk; ++j) dot += S[r * dk + j] * qh[j];
                out[ti * H * dv + h * dv + r] = dot / std::sqrt(static_cast<double>(dk));
            }
        }
    }
    return out;
}

/** One row of a batched call: columns [begin, end) of the call, continuing slot `slot`. */
struct Row {
    std::int64_t begin, end, slot;
};

/**
 * The batched GDP of include/ninfer/ops/nemochonk_gdp.h: each row runs gdp() over its columns, continuing
 * slots[row.slot] (updated). Inputs are the call's [T][rows] arrays; returns o [T][H*dv]. Rows must cover
 * disjoint columns and name distinct slots; columns no row covers are left 0.
 */
inline Vec gdp_rows(const Vec& q, const Vec& k, const Vec& v, const Vec& wq, const Vec& wk, const Vec& wv,
                    const Vec& decay_in, const Vec& beta_in, const Vec& a_log, const Vec& dt_bias, const Dims& g,
                    std::vector<State>& slots, const std::vector<Row>& rows, std::int64_t t) {
    const std::int64_t H = g.heads, dv = g.dv, n = g.n;
    Vec out(static_cast<std::size_t>(t * H * dv), 0.0);
    auto slice = [](const Vec& x, std::int64_t width, std::int64_t t0, std::int64_t count) {
        return Vec(x.begin() + t0 * width, x.begin() + (t0 + count) * width);
    };
    for (const Row& r : rows) {
        if (r.begin < 0 || r.end < r.begin || r.end > t || r.slot < 0 || r.slot >= static_cast<std::int64_t>(slots.size()))
            throw std::invalid_argument("nemochonk_gdp_ref::gdp_rows: bad row");
        const std::int64_t len = r.end - r.begin;
        if (len == 0) continue;
        const Vec o = gdp(slice(q, g.cq(), r.begin, len), slice(k, g.ck(), r.begin, len), slice(v, g.cv(), r.begin, len),
                          wq, wk, wv, slice(decay_in, H, r.begin, len), slice(beta_in, H * n, r.begin, len), a_log,
                          dt_bias, g, slots[static_cast<std::size_t>(r.slot)], len);
        std::copy(o.begin(), o.end(), out.begin() + r.begin * H * dv);
    }
    return out;
}

/** The gated norm before Wo: per head of dv, RMSNorm(o * silu(gate)) * weight. o, gate [T][H*dv]. */
inline Vec gated_norm(const Vec& o, const Vec& gate, const Vec& weight, std::int64_t heads, std::int64_t dv,
                      double eps, std::int64_t t) {
    Vec out(o.size());
    for (std::int64_t ti = 0; ti < t; ++ti)
        for (std::int64_t h = 0; h < heads; ++h) {
            const std::int64_t base = (ti * heads + h) * dv;
            double sum              = 0.0;
            for (std::int64_t r = 0; r < dv; ++r) {
                const double y = o[base + r] * silu(gate[base + r]);
                sum += y * y;
            }
            const double inv = 1.0 / std::sqrt(sum / static_cast<double>(dv) + eps);
            for (std::int64_t r = 0; r < dv; ++r)
                out[base + r] = o[base + r] * silu(gate[base + r]) * inv * weight[h * dv + r];
        }
    return out;
}

} // namespace ninfer::test::nemochonk_gdp_ref
