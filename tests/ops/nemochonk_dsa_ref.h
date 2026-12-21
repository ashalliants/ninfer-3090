// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
#pragma once

// FP64 oracles for NemoChonk's DSA sparse attention and lightning indexer (include/ninfer/ops/nemochonk_dsa.h),
// restating class DSA and block_fake_quant / pow2_scale_ceil / to_e4m3 / layer_norm of tools/nemochonk/reference.py.
// Host-only (no CUDA). Everything is FP64 except the FP8 coding, which reproduces the reference's rounding exactly
// and is written independently of the kernels' codec (src/ops/nemochonk_dsa/nemochonk_dsa_codec.h): the exponent by
// search, the E4M3 code by a nearest-value search over the whole code table. Checked against the reference's golden
// vectors by tests/ops/nemochonk_dsa_reference_test.cpp.
//
// Layouts follow the reference (token-major): a [T][D] array holds token t's D values at t * D.
//
// State / store / forward are one sequence appended in order (the reference's DSA.__call__); SlotCache /
// store_columns / forward_columns are the batched ops' semantics (per-column lane slot and position), which the
// reference test checks against the former for any split of the sequences into calls.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ninfer::test::nemochonk_dsa_ref {

using Vec = std::vector<double>;

inline constexpr double kE4m3Max = 448.0;
// The reference clamps amax with the Python float 1e-10 on an FP32 tensor, so the floor is FP32(1e-10).
inline const double kIndexerAmaxFloor = static_cast<double>(1e-10f);

// The value of an e4m3fn code; NaN for 0x7f / 0xff.
inline double e4m3_value(std::uint8_t code) {
    const int e = (code >> 3) & 0xf, m = code & 0x7;
    if (e == 0xf && m == 0x7) { return std::numeric_limits<double>::quiet_NaN(); }
    const double mag = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    return (code & 0x80) ? -mag : mag;
}

// torch's float -> float8_e4m3fn after the reference's clamp to +-448: the nearest of the finite codes, ties to
// the even code (codes are monotone in magnitude, so the even code is the one with an even mantissa). Signed zero
// is kept.
inline std::uint8_t e4m3_encode(double x) {
    const double a = std::min(std::abs(x), kE4m3Max);
    int best       = 0;
    double best_d  = std::numeric_limits<double>::infinity();
    for (int c = 0; c <= 0x7e; ++c) {
        const double d = std::abs(e4m3_value(static_cast<std::uint8_t>(c)) - a);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best   = c;
            best_d = d;
        }
    }
    return static_cast<std::uint8_t>(best | (std::signbit(x) ? 0x80 : 0));
}

// pow2_scale_ceil's exponent: the smallest e with amax / 2^e <= 448, clamped to [-127, 127]; amax = 0 -> -127.
inline int pow2_exponent(double amax) {
    if (!(amax > 0.0)) { return -127; }
    int e = -127;
    while (e < 127 && std::ldexp(kE4m3Max, e) < amax) { ++e; }
    return e;
}

// block_fake_quant's coding of x (length a multiple of block): codes and one exponent per block.
struct Coded {
    std::vector<std::uint8_t> codes;
    std::vector<int> exponents;
};

inline Coded code_blocks(const Vec& x, std::size_t block, double amax_floor) {
    if (block == 0 || x.size() % block != 0) { throw std::invalid_argument("code_blocks: bad block"); }
    Coded out;
    out.codes.resize(x.size());
    for (std::size_t b = 0; b < x.size() / block; ++b) {
        double amax = 0.0;
        for (std::size_t i = 0; i < block; ++i) { amax = std::max(amax, std::abs(x[b * block + i])); }
        const int e = pow2_exponent(std::max(amax, amax_floor));
        out.exponents.push_back(e);
        for (std::size_t i = 0; i < block; ++i) {
            out.codes[b * block + i] = e4m3_encode(std::ldexp(x[b * block + i], -e));
        }
    }
    return out;
}

inline Vec dequantize(const Coded& c, std::size_t block) {
    Vec out(c.codes.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = std::ldexp(e4m3_value(c.codes[i]), c.exponents[i / block]);
    }
    return out;
}

// block_fake_quant(x, block, amax_floor): e4m3(x / s) * s per block.
inline Vec fake_quant(const Vec& x, std::size_t block, double amax_floor) {
    return dequantize(code_blocks(x, block, amax_floor), block);
}

// layer_norm over rows of d: (x - mean) / sqrt(var + eps) * w + b, biased variance.
inline Vec layer_norm(const Vec& x, const Vec& w, const Vec& b, std::size_t d, double eps) {
    Vec out(x.size());
    for (std::size_t r = 0; r < x.size() / d; ++r) {
        const double* row = x.data() + r * d;
        double mean       = 0.0;
        for (std::size_t i = 0; i < d; ++i) { mean += row[i]; }
        mean /= static_cast<double>(d);
        double var = 0.0;
        for (std::size_t i = 0; i < d; ++i) { var += (row[i] - mean) * (row[i] - mean); }
        var /= static_cast<double>(d);
        const double inv = 1.0 / std::sqrt(var + eps);
        for (std::size_t i = 0; i < d; ++i) { out[r * d + i] = (row[i] - mean) * inv * w[i] + b[i]; }
    }
    return out;
}

struct Dims {
    int head_dim    = 256;  // K = V = q head (one KV head)
    int n_heads     = 16;   // query heads
    int index_dim   = 128;  // indexer head (and its FP8 block)
    int index_heads = 4;
    int top_k       = 2048;
    int kv_block    = 128;  // KV FP8 block
};

// Indexer scores of one query against keys 0..n-1:
//   I[s] = sum_h wi[h] / sqrt(index_dim * index_heads) * relu(qi[h] . ki[s])
// qi [index_heads][index_dim] and keys [n][index_dim] as attention reads them (already fake-quantized when FP8);
// wi [index_heads] raw (weights_proj x).
inline Vec index_scores(const double* qi, const double* wi, const Vec& keys, int n, const Dims& d) {
    const double inv = 1.0 / std::sqrt(static_cast<double>(d.index_dim) * d.index_heads);
    Vec out(static_cast<std::size_t>(n), 0.0);
    for (int s = 0; s < n; ++s) {
        double sum = 0.0;
        for (int h = 0; h < d.index_heads; ++h) {
            double dot = 0.0;
            for (int i = 0; i < d.index_dim; ++i) {
                dot += qi[h * d.index_dim + i] * keys[static_cast<std::size_t>(s) * d.index_dim + i];
            }
            sum += wi[h] * inv * std::max(dot, 0.0);
        }
        out[static_cast<std::size_t>(s)] = sum;
    }
    return out;
}

// Indexer scores with every term's magnitude, sum_h |wi[h] / sqrt(.)| * sum_i |qi[h,i] ki[s,i]|: a scale for the
// rounding error of an FP32 evaluation of the same score.
inline Vec index_score_magnitudes(const double* qi, const double* wi, const Vec& keys, int n, const Dims& d) {
    const double inv = 1.0 / std::sqrt(static_cast<double>(d.index_dim) * d.index_heads);
    Vec out(static_cast<std::size_t>(n), 0.0);
    for (int s = 0; s < n; ++s) {
        double sum = 0.0;
        for (int h = 0; h < d.index_heads; ++h) {
            double dot = 0.0;
            for (int i = 0; i < d.index_dim; ++i) {
                dot += std::abs(qi[h * d.index_dim + i] * keys[static_cast<std::size_t>(s) * d.index_dim + i]);
            }
            sum += std::abs(wi[h] * inv) * dot;
        }
        out[static_cast<std::size_t>(s)] = sum;
    }
    return out;
}

// The top_k of scores[0..n) (all of them when n <= top_k), ties to the lower position, returned in ascending
// position order (the order the GPU op writes). torch.topk may break exact ties differently.
inline std::vector<std::int32_t> select_top_k(const Vec& scores, int n, int top_k) {
    std::vector<std::int32_t> pos(static_cast<std::size_t>(n));
    std::iota(pos.begin(), pos.end(), 0);
    if (n > top_k) {
        std::stable_sort(pos.begin(), pos.end(), [&](std::int32_t a, std::int32_t b) {
            return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
        });
        pos.resize(static_cast<std::size_t>(top_k));
        std::sort(pos.begin(), pos.end());
    }
    return pos;
}

// Sparse MQA of one query: o_h = sum_{s in sel} softmax_s(q_h . k_s / sqrt(head_dim)) v_s for every head.
// q [n_heads][head_dim], K and V [keys][head_dim]. Returns [n_heads][head_dim].
inline Vec attend(const double* q, const Vec& K, const Vec& V, const std::vector<std::int32_t>& sel, const Dims& d) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(d.head_dim));
    Vec out(static_cast<std::size_t>(d.n_heads) * d.head_dim, 0.0);
    Vec logits(sel.size());
    for (int h = 0; h < d.n_heads; ++h) {
        double mx = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < sel.size(); ++j) {
            double dot = 0.0;
            for (int i = 0; i < d.head_dim; ++i) {
                dot += q[h * d.head_dim + i] * K[static_cast<std::size_t>(sel[j]) * d.head_dim + i];
            }
            logits[j] = dot * scale;
            mx        = std::max(mx, logits[j]);
        }
        double den = 0.0;
        for (double& l : logits) {
            l = std::exp(l - mx);
            den += l;
        }
        for (std::size_t j = 0; j < sel.size(); ++j) {
            const double p = logits[j] / den;
            for (int i = 0; i < d.head_dim; ++i) {
                out[static_cast<std::size_t>(h) * d.head_dim + i] +=
                    p * V[static_cast<std::size_t>(sel[j]) * d.head_dim + i];
            }
        }
    }
    return out;
}

// The KV and indexer stores as attention and the indexer read them (dequantized), plus the codes.
struct State {
    Vec k, v, index_k;    // [n][head_dim], [n][head_dim], [n][index_dim]
    Coded k_coded, v_coded, index_coded; // per token appended (FP8 stores only)
    int n = 0;
};

// Appends T tokens: k, v [T][head_dim], index_k [T][index_dim] (the LayerNormed indexer keys), coding them as the
// reference does when the store is FP8.
inline void store(State& st, const Vec& k, const Vec& v, const Vec& index_k, int T, bool kv_fp8, bool indexer_fp8,
                  const Dims& d) {
    auto append = [](Vec& dst, const Vec& src) { dst.insert(dst.end(), src.begin(), src.end()); };
    auto append_coded = [](Coded& dst, const Coded& src) {
        dst.codes.insert(dst.codes.end(), src.codes.begin(), src.codes.end());
        dst.exponents.insert(dst.exponents.end(), src.exponents.begin(), src.exponents.end());
    };
    if (kv_fp8) {
        const Coded ck = code_blocks(k, static_cast<std::size_t>(d.kv_block), 0.0);
        const Coded cv = code_blocks(v, static_cast<std::size_t>(d.kv_block), 0.0);
        append(st.k, dequantize(ck, static_cast<std::size_t>(d.kv_block)));
        append(st.v, dequantize(cv, static_cast<std::size_t>(d.kv_block)));
        append_coded(st.k_coded, ck);
        append_coded(st.v_coded, cv);
    } else {
        append(st.k, k);
        append(st.v, v);
    }
    if (indexer_fp8) {
        const Coded ci = code_blocks(index_k, static_cast<std::size_t>(d.index_dim), kIndexerAmaxFloor);
        append(st.index_k, dequantize(ci, static_cast<std::size_t>(d.index_dim)));
        append_coded(st.index_coded, ci);
    } else {
        append(st.index_k, index_k);
    }
    st.n += T;
}

// The indexer queries as the scores read them: qi [T][index_heads][index_dim] coded per head when FP8.
inline Vec index_queries(const Vec& qi, bool indexer_fp8, const Dims& d) {
    return indexer_fp8 ? fake_quant(qi, static_cast<std::size_t>(d.index_dim), kIndexerAmaxFloor) : qi;
}

// DSA.__call__ from the projections on: the T tokens' k, v, index_k are appended (store) and query t, which sees
// keys 0..start+t, selects and attends. q [T][n_heads][head_dim], qi [T][index_heads][index_dim], wi
// [T][index_heads]. Returns [T][n_heads * head_dim]; `selected` gets each query's selection (ascending).
inline Vec forward(State& st, const Vec& q, const Vec& k, const Vec& v, const Vec& qi, const Vec& wi,
                   const Vec& index_k, int T, bool kv_fp8, bool indexer_fp8, const Dims& d,
                   std::vector<std::vector<std::int32_t>>* selected = nullptr) {
    const int start = st.n;
    store(st, k, v, index_k, T, kv_fp8, indexer_fp8, d);
    const Vec qc = index_queries(qi, indexer_fp8, d);
    const std::size_t width = static_cast<std::size_t>(d.n_heads) * d.head_dim;
    Vec out(static_cast<std::size_t>(T) * width);
    for (int t = 0; t < T; ++t) {
        const int n = start + t + 1;
        const Vec scores = index_scores(qc.data() + static_cast<std::size_t>(t) * d.index_heads * d.index_dim,
                                        wi.data() + static_cast<std::size_t>(t) * d.index_heads, st.index_k, n, d);
        const std::vector<std::int32_t> sel = select_top_k(scores, n, d.top_k);
        const Vec o = attend(q.data() + static_cast<std::size_t>(t) * width, st.k, st.v, sel, d);
        std::copy(o.begin(), o.end(), out.begin() + static_cast<std::ptrdiff_t>(t * width));
        if (selected != nullptr) { selected->push_back(sel); }
    }
    return out;
}

// ------------------------------------------------------------------------------------------- batched (per column)

// The batched ops' stores (include/ninfer/ops/nemochonk_dsa.h): `slots` lanes of `capacity` positions each, as
// attention and the indexer read them (dequantized). A column writes position col_pos of slot col_slot; positions
// are overwritten in place (a new sequence in a slot simply starts again at 0).
struct SlotCache {
    int capacity = 0;
    std::vector<Vec> k, v, index_k;              // per slot: [capacity][head_dim], ..., [capacity][index_dim]
    std::vector<std::vector<char>> written;      // per slot and position
};

inline SlotCache make_slot_cache(int slots, int capacity, const Dims& d) {
    SlotCache c;
    c.capacity = capacity;
    for (int l = 0; l < slots; ++l) {
        c.k.emplace_back(static_cast<std::size_t>(capacity) * d.head_dim, 0.0);
        c.v.emplace_back(static_cast<std::size_t>(capacity) * d.head_dim, 0.0);
        c.index_k.emplace_back(static_cast<std::size_t>(capacity) * d.index_dim, 0.0);
        c.written.emplace_back(static_cast<std::size_t>(capacity), 0);
    }
    return c;
}

// Stores T columns: k, v [T][head_dim], index_k [T][index_dim], coded as the reference does when FP8. A column
// whose (slot, position) lies outside the cache is skipped, as dsa_store does.
inline void store_columns(SlotCache& c, const Vec& k, const Vec& v, const Vec& index_k,
                          const std::vector<std::int32_t>& col_slot, const std::vector<std::int32_t>& col_pos,
                          bool kv_fp8, bool indexer_fp8, const Dims& d) {
    const auto hd = static_cast<std::size_t>(d.head_dim), id = static_cast<std::size_t>(d.index_dim);
    for (std::size_t t = 0; t < col_slot.size(); ++t) {
        const int l = col_slot[t], p = col_pos[t];
        if (l < 0 || l >= static_cast<int>(c.k.size()) || p < 0 || p >= c.capacity) { continue; }
        const Vec kt(k.begin() + static_cast<std::ptrdiff_t>(t * hd), k.begin() + static_cast<std::ptrdiff_t>((t + 1) * hd));
        const Vec vt(v.begin() + static_cast<std::ptrdiff_t>(t * hd), v.begin() + static_cast<std::ptrdiff_t>((t + 1) * hd));
        const Vec it(index_k.begin() + static_cast<std::ptrdiff_t>(t * id),
                     index_k.begin() + static_cast<std::ptrdiff_t>((t + 1) * id));
        const Vec ks = kv_fp8 ? fake_quant(kt, static_cast<std::size_t>(d.kv_block), 0.0) : kt;
        const Vec vs = kv_fp8 ? fake_quant(vt, static_cast<std::size_t>(d.kv_block), 0.0) : vt;
        const Vec is = indexer_fp8 ? fake_quant(it, id, kIndexerAmaxFloor) : it;
        const auto at = static_cast<std::size_t>(p);
        std::copy(ks.begin(), ks.end(), c.k[static_cast<std::size_t>(l)].begin() + static_cast<std::ptrdiff_t>(at * hd));
        std::copy(vs.begin(), vs.end(), c.v[static_cast<std::size_t>(l)].begin() + static_cast<std::ptrdiff_t>(at * hd));
        std::copy(is.begin(), is.end(),
                  c.index_k[static_cast<std::size_t>(l)].begin() + static_cast<std::ptrdiff_t>(at * id));
        c.written[static_cast<std::size_t>(l)][at] = 1;
    }
}

// One batched DSA call: the T columns are stored, then column t (slot col_slot[t], position col_pos[t]) selects
// among keys 0..col_pos[t] of its slot and attends. Layouts as forward(). A column outside the cache selects
// nothing (count 0, zero output).
inline Vec forward_columns(SlotCache& c, const Vec& q, const Vec& k, const Vec& v, const Vec& qi, const Vec& wi,
                           const Vec& index_k, const std::vector<std::int32_t>& col_slot,
                           const std::vector<std::int32_t>& col_pos, bool kv_fp8, bool indexer_fp8, const Dims& d,
                           std::vector<std::vector<std::int32_t>>* selected = nullptr) {
    store_columns(c, k, v, index_k, col_slot, col_pos, kv_fp8, indexer_fp8, d);
    const Vec qc            = index_queries(qi, indexer_fp8, d);
    const std::size_t width = static_cast<std::size_t>(d.n_heads) * d.head_dim;
    const std::size_t T     = col_slot.size();
    Vec out(T * width, 0.0);
    for (std::size_t t = 0; t < T; ++t) {
        const int l = col_slot[t], p = col_pos[t];
        std::vector<std::int32_t> sel;
        if (l >= 0 && l < static_cast<int>(c.k.size()) && p >= 0 && p < c.capacity) {
            const auto ls = static_cast<std::size_t>(l);
            const int n   = p + 1;
            const Vec scores = index_scores(qc.data() + t * d.index_heads * d.index_dim,
                                            wi.data() + t * d.index_heads, c.index_k[ls], n, d);
            sel          = select_top_k(scores, n, d.top_k);
            const Vec o  = attend(q.data() + t * width, c.k[ls], c.v[ls], sel, d);
            std::copy(o.begin(), o.end(), out.begin() + static_cast<std::ptrdiff_t>(t * width));
        }
        if (selected != nullptr) { selected->push_back(sel); }
    }
    return out;
}

} // namespace ninfer::test::nemochonk_dsa_ref
