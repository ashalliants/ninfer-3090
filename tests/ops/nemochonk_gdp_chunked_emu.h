// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// A host replica of nemochonk_gdp's chunkwise (prefill) route (src/ops/nemochonk_gdp/nemochonk_gdp.cu: the
// gdp_chunk_prep_kernel and gdp_chunk_scan_kernel pair), written to mirror the kernels' blocking, the quantities
// they pass through the workspace and their accumulation order, in a chosen arithmetic (float = the kernels'
// FP32, double = the algorithm alone). ninfer_nemochonk_gdp_reference_test checks it against the FP64 oracle
// (nemochonk_gdp_ref.h), so the decomposition is verified on the host; the GPU test checks the kernels themselves.
//
// The algorithm. DeltaProduct with n Householder steps per token is a gated DeltaNet over n*T virtual tokens: the
// virtual step m = tau*n + i has key k_{tau,i}, value v_{tau,i}, strength b_{tau,i}, the token's decay on i = 0
// only, and token tau's output is read after its last step. Writing the state as M = S^T [dk, dv], one virtual
// step is M <- a_m (I - b_m k_m k_m^T) M + b_m k_m v_m^T. Over a chunk of C = n*Tc virtual steps starting from M0,
// with gamma_m the chunk-local cumulative log decay and G_m = exp(gamma_m):
//
//   u_m  = b_m (v_m - G_m M0^T k_m - sum_{l<m} exp(gamma_m - gamma_l) (k_l . k_m) u_l)       (the deltas)
//   so  (I + L) U = diag(b) V - diag(b G) K M0,   L_ml = b_m exp(gamma_m - gamma_l) (k_m . k_l)  (l < m)
//   U    = Ut - That (K M0),   T = (I + L)^-1,   Ut = T diag(b) V,   That = T diag(b G)
//   o_tau = scale (G_j q_tau M0 + sum_{m <= j} exp(gamma_j - gamma_m) (q_tau . k_m) u_m),   j = tau*n + n-1
//   M_C  = G_last M0 + sum_m exp(gamma_last - gamma_m) k_m u_m^T
//
// Everything that does not involve M0 (the conv, l2norms, gates, L, T, That, Ut, P = the masked scaled q.k matrix,
// Qhat = scale G_j q) is computed per chunk in parallel ("prep"); a serial scan over the chunks then carries M0.
// All exponents are differences gamma_m - gamma_l <= 0 (l <= m) or gamma <= 0, so nothing overflows; the log
// decay is clamped at -64 per token so the cumulative sums stay finite (exp(-64) ~ 1.6e-28 is zero to FP32 next
// to the state's other terms, so the clamp changes no FP32 result).

#include "nemochonk_gdp_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ninfer::test::nemochonk_gdp_emu {

namespace ref = ninfer::test::nemochonk_gdp_ref;

constexpr int kChunkTokens  = 16;     // Tc: tokens per chunk (C = n*Tc virtual steps)
constexpr double kMinLogDecay = -64.0; // per-token clamp of g in the chunked route

/** One chunk's prep output (the kernel's workspace record), in Real. */
template <class Real>
struct ChunkRecord {
    std::vector<Real> k;    // [C][dk]  l2-normed keys, virtual order
    std::vector<Real> qhat; // [Tc][dk] scale * G_j * q
    std::vector<Real> that; // [C][C]   T diag(b G), lower incl. diagonal
    std::vector<Real> p;    // [Tc][C]  scale * exp(gamma_j - gamma_m) (q . k_m), m <= j, else 0
    std::vector<Real> ut;   // [C][dv]  T diag(b) V
    std::vector<Real> e;    // [C]      exp(gamma_last - gamma_m)
    Real glast{};           //          exp(gamma_last)
    int valid = 0;          // real tokens in the chunk
};

template <class Real>
Real fma_(Real a, Real b, Real c) {
    return std::fma(a, b, c);
}

/**
 * The prep of chunk `chunk` of a row of `len` tokens (inputs [len][rows], row-relative), continuing conv state
 * `conv` (the slot's window before the row). Mirrors gdp_chunk_prep_kernel for head h.
 */
template <class Real>
ChunkRecord<Real> prep(const ref::Vec& q, const ref::Vec& k, const ref::Vec& v, const ref::Vec& wq, const ref::Vec& wk,
                       const ref::Vec& wv, const ref::Vec& decay_in, const ref::Vec& beta_in, const ref::Vec& a_log,
                       const ref::Vec& dt_bias, const ref::Dims& g, const ref::Vec& conv, std::int64_t len,
                       std::int64_t chunk, std::int64_t h) {
    const std::int64_t H = g.heads, dk = g.dk, dv = g.dv, n = g.n, K = g.kernel, Cch = g.channels();
    const std::int64_t cq = g.cq(), ck = g.ck(), cv = g.cv();
    const int Tc = kChunkTokens, C = static_cast<int>(n) * Tc;
    const std::int64_t t0 = chunk * Tc;
    ChunkRecord<Real> rec;
    rec.valid = static_cast<int>(std::min<std::int64_t>(Tc, len - t0));
    const Real scale = Real(1) / std::sqrt(Real(dk));

    // conv + silu of one channel at row-relative token t (taps before the row from the conv state).
    auto conv_silu = [&](const ref::Vec& x, std::int64_t width, std::int64_t row, const ref::Vec& w,
                         std::int64_t channel, std::int64_t t) -> Real {
        Real acc = 0;
        for (std::int64_t j = 0; j < K; ++j) {
            const std::int64_t tau = t - (K - 1) + j;
            const Real xv = tau >= 0 ? Real(x[tau * width + row]) : Real(conv[(K - 1 + tau) * Cch + channel]);
            acc = fma_(Real(w[row * K + j]), xv, acc);
        }
        return acc / (Real(1) + std::exp(-acc));
    };

    std::vector<Real> qs(static_cast<std::size_t>(Tc * dk), 0), ks(static_cast<std::size_t>(C * dk), 0),
        vs(static_cast<std::size_t>(C * dv), 0);
    for (int tau = 0; tau < rec.valid; ++tau) {
        const std::int64_t t = t0 + tau;
        for (std::int64_t j = 0; j < dk; ++j) qs[tau * dk + j] = conv_silu(q, cq, h * dk + j, wq, h * dk + j, t);
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t j = 0; j < dk; ++j) {
                const std::int64_t row = (h * n + i) * dk + j;
                ks[(tau * n + i) * dk + j] = conv_silu(k, ck, row, wk, cq + row, t);
            }
            for (std::int64_t r = 0; r < dv; ++r) {
                const std::int64_t row = (h * n + i) * dv + r;
                vs[(tau * n + i) * dv + r] = conv_silu(v, cv, row, wv, cq + ck + row, t);
            }
        }
    }
    auto l2 = [&](Real* x) {
        Real sum = 0;
        for (std::int64_t j = 0; j < dk; ++j) sum = fma_(x[j], x[j], sum);
        const Real inv = Real(1) / std::sqrt(sum + Real(1e-6));
        for (std::int64_t j = 0; j < dk; ++j) x[j] *= inv;
    };
    for (int tau = 0; tau < Tc; ++tau) l2(&qs[tau * dk]);
    for (int m = 0; m < C; ++m) l2(&ks[m * dk]);

    // Gates. Padding tokens get g = 0 and b = 0: identity steps that emit nothing.
    std::vector<Real> gam(static_cast<std::size_t>(Tc)), b(static_cast<std::size_t>(C), 0);
    Real run = 0;
    for (int tau = 0; tau < Tc; ++tau) {
        Real gt = 0;
        if (tau < rec.valid) {
            const Real x  = Real(decay_in[(t0 + tau) * H + h]) + Real(dt_bias[h]);
            const Real sp = x > Real(20) ? x : std::log1p(std::exp(x));
            gt            = std::max<Real>(-std::exp(Real(a_log[h])) * sp, Real(g.decay_lower_bound));
            gt            = std::max<Real>(gt, Real(kMinLogDecay));
            for (std::int64_t i = 0; i < n; ++i) {
                const Real be = Real(beta_in[(t0 + tau) * H * n + h * n + i]);
                b[tau * n + i] = Real(1) / (Real(1) + std::exp(-be));
            }
        }
        run += gt;
        gam[tau] = run;
    }
    auto gm = [&](int m) { return gam[m / n]; };
    const Real glast = gam[Tc - 1];

    auto dot = [&](const Real* x, const Real* y) {
        Real acc = 0;
        for (std::int64_t j = 0; j < dk; ++j) acc = fma_(x[j], y[j], acc);
        return acc;
    };
    std::vector<Real> L(static_cast<std::size_t>(C * C), 0);
    for (int m = 0; m < C; ++m)
        for (int l = 0; l < m; ++l) L[m * C + l] = b[m] * std::exp(gm(m) - gm(l)) * dot(&ks[m * dk], &ks[l * dk]);
    rec.p.assign(static_cast<std::size_t>(Tc * C), 0);
    for (int tau = 0; tau < Tc; ++tau)
        for (int m = 0; m < C; ++m)
            if (m <= tau * n + n - 1)
                rec.p[tau * C + m] = scale * std::exp(gam[tau] - gm(m)) * dot(&qs[tau * dk], &ks[m * dk]);

    // T = (I + L)^-1 by columns: thread l solves (I + L) x = e_l by forward substitution.
    std::vector<Real> T(static_cast<std::size_t>(C * C), 0);
    for (int l = 0; l < C; ++l) {
        T[l * C + l] = 1;
        for (int m = l + 1; m < C; ++m) {
            Real acc = 0;
            for (int p = l; p < m; ++p) acc = fma_(L[m * C + p], T[p * C + l], acc);
            T[m * C + l] = -acc;
        }
    }
    rec.that.assign(static_cast<std::size_t>(C * C), 0);
    for (int m = 0; m < C; ++m)
        for (int l = 0; l <= m; ++l) rec.that[m * C + l] = T[m * C + l] * (b[l] * std::exp(gm(l)));
    rec.ut.assign(static_cast<std::size_t>(C * dv), 0);
    for (int m = 0; m < C; ++m)
        for (std::int64_t r = 0; r < dv; ++r) {
            Real acc = 0;
            for (int l = 0; l <= m; ++l) acc = fma_(T[m * C + l], b[l] * vs[l * dv + r], acc);
            rec.ut[m * dv + r] = acc;
        }
    rec.qhat.assign(static_cast<std::size_t>(Tc * dk), 0);
    for (int tau = 0; tau < Tc; ++tau) {
        const Real f = scale * std::exp(gam[tau]);
        for (std::int64_t j = 0; j < dk; ++j) rec.qhat[tau * dk + j] = f * qs[tau * dk + j];
    }
    rec.e.resize(static_cast<std::size_t>(C));
    for (int m = 0; m < C; ++m) rec.e[m] = std::exp(glast - gm(m));
    rec.glast = std::exp(glast);
    rec.k     = std::move(ks);
    return rec;
}

/**
 * The chunked route over one row of `len` tokens continuing `st` (updated), as the kernels run it: per superchunk
 * of `superchunk` chunks, the preps, then the scan over those chunks with the state M0 in Real. Returns o
 * [len][H*dv]. The conv state is advanced at the end, as gdp_conv_advance_kernel does.
 */
template <class Real>
ref::Vec gdp_chunked(const ref::Vec& q, const ref::Vec& k, const ref::Vec& v, const ref::Vec& wq, const ref::Vec& wk,
                     const ref::Vec& wv, const ref::Vec& decay_in, const ref::Vec& beta_in, const ref::Vec& a_log,
                     const ref::Vec& dt_bias, const ref::Dims& g, ref::State& st, std::int64_t len,
                     int superchunk = 16) {
    const std::int64_t H = g.heads, dk = g.dk, dv = g.dv, n = g.n, K = g.kernel, Cch = g.channels();
    const int Tc = kChunkTokens, C = static_cast<int>(n) * Tc;
    const std::int64_t chunks = (len + Tc - 1) / Tc;
    ref::Vec out(static_cast<std::size_t>(len * H * dv), 0.0);
    // The recurrent states in Real, [H][dk][dv] as M = S^T.
    std::vector<Real> M(static_cast<std::size_t>(H * dk * dv));
    for (std::int64_t h = 0; h < H; ++h)
        for (std::int64_t r = 0; r < dv; ++r)
            for (std::int64_t j = 0; j < dk; ++j) M[(h * dk + j) * dv + r] = Real(st.s[(h * dv + r) * dk + j]);

    for (std::int64_t s0 = 0; s0 < chunks; s0 += superchunk) {
        const std::int64_t s1 = std::min<std::int64_t>(chunks, s0 + superchunk);
        for (std::int64_t h = 0; h < H; ++h) {
            std::vector<ChunkRecord<Real>> recs;
            for (std::int64_t c = s0; c < s1; ++c)
                recs.push_back(prep<Real>(q, k, v, wq, wk, wv, decay_in, beta_in, a_log, dt_bias, g, st.conv, len, c, h));
            Real* M0 = &M[h * dk * dv];
            std::vector<Real> X(static_cast<std::size_t>(C * dv)), Y(static_cast<std::size_t>(Tc * dv)),
                U(static_cast<std::size_t>(C * dv));
            for (std::int64_t c = s0; c < s1; ++c) {
                const ChunkRecord<Real>& rc = recs[static_cast<std::size_t>(c - s0)];
                for (int m = 0; m < C; ++m)
                    for (std::int64_t r = 0; r < dv; ++r) {
                        Real acc = 0;
                        for (std::int64_t j = 0; j < dk; ++j) acc = fma_(rc.k[m * dk + j], M0[j * dv + r], acc);
                        X[m * dv + r] = acc;
                    }
                for (int tau = 0; tau < Tc; ++tau)
                    for (std::int64_t r = 0; r < dv; ++r) {
                        Real acc = 0;
                        for (std::int64_t j = 0; j < dk; ++j) acc = fma_(rc.qhat[tau * dk + j], M0[j * dv + r], acc);
                        Y[tau * dv + r] = acc;
                    }
                for (int m = 0; m < C; ++m)
                    for (std::int64_t r = 0; r < dv; ++r) {
                        Real acc = rc.ut[m * dv + r];
                        for (int l = 0; l <= m; ++l) acc = fma_(-rc.that[m * C + l], X[l * dv + r], acc);
                        U[m * dv + r] = acc;
                    }
                for (int tau = 0; tau < rc.valid; ++tau)
                    for (std::int64_t r = 0; r < dv; ++r) {
                        Real acc = Y[tau * dv + r];
                        for (int m = 0; m <= tau * n + n - 1; ++m) acc = fma_(rc.p[tau * C + m], U[m * dv + r], acc);
                        out[(c * Tc + tau) * H * dv + h * dv + r] = static_cast<double>(acc);
                    }
                for (std::int64_t j = 0; j < dk; ++j)
                    for (std::int64_t r = 0; r < dv; ++r) {
                        Real acc = rc.glast * M0[j * dv + r];
                        for (int m = 0; m < C; ++m) acc = fma_(rc.k[m * dk + j], rc.e[m] * U[m * dv + r], acc);
                        M0[j * dv + r] = acc;
                    }
            }
        }
    }
    for (std::int64_t h = 0; h < H; ++h)
        for (std::int64_t r = 0; r < dv; ++r)
            for (std::int64_t j = 0; j < dk; ++j) st.s[(h * dv + r) * dk + j] = static_cast<double>(M[(h * dk + j) * dv + r]);

    // Conv advance: window row j = input at token len-(K-1)+j, from the row or the old window.
    ref::Vec conv = st.conv;
    const std::int64_t cq = g.cq(), ck = g.ck(), cv = g.cv();
    for (std::int64_t ch = 0; ch < Cch; ++ch)
        for (std::int64_t j = 0; j < K - 1; ++j) {
            const std::int64_t tau = len - (K - 1) + j;
            double x;
            if (tau < 0) {
                x = st.conv[(len + j) * Cch + ch];
            } else if (ch < cq) {
                x = q[tau * cq + ch];
            } else if (ch < cq + ck) {
                x = k[tau * ck + ch - cq];
            } else {
                x = v[tau * cv + ch - cq - ck];
            }
            conv[j * Cch + ch] = x;
        }
    st.conv = std::move(conv);
    return out;
}

} // namespace ninfer::test::nemochonk_gdp_emu
