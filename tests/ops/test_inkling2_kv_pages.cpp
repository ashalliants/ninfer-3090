// Written for NInfer-3090.
//
// Paged global KV for Inkling-2's attention (ops::KvPages, include/ninfer/ops/relative_bias_attention.h): a shared pool
// [rows, pool_pages * 64] addressed through per-sequence tables. Only the address changes, so every result is compared
// bit for bit (memcmp) with the same call over a ring holding the same values:
//   - head_norms_fp32's append (FP16, FP16 with fake quant, low-bit k4v4 / k8v8 / k4v8 / k8v4), chunks of 1..64 columns
//     that straddle page boundaries, host and device starts, single sequences and batched columns: the pool, gathered
//     through the table, equals the ring;
//   - relative_bias_sink_attention, T 1..8 at positions straddling pages (63/64/65) and kTile (1023/1024/1025), single
//     block and split (more than kSplitMinKeys keys), host and device starts, FP32 and gated BF16 out;
//   - the wide prefill routes (T 33 and 100 from a nonzero start): FP16 flash (d_rel 16) and tiled (d_rel 32), low-bit
//     flash;
//   - batched ColumnSequences (columns on both sides of the split threshold, slots out of order), FP16 and low-bit:
//     paged equals ring, and each column equals its own one-column call (low-bit batched columns are new); a host
//     key_bound (a shorter split grid) changes no bits;
//   - the host refusals (FP32 pool, sliding window, no table, k_new).
// The page tables are shuffled permutations of the pool's pages, so no sequence's pages are contiguous or in order.

#include "ninfer/ops/relative_bias_attention.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace t   = ninfer::test;
namespace ops = ninfer::ops;
using ninfer::DType;
using ninfer::Tensor;

// Bytes per position and KV head of a low-bit row (keys and values in 4 and 8 bits).
static_assert(ops::lowbit_key_bytes(4) == 68 && ops::lowbit_key_bytes(8) == 132);
static_assert(ops::lowbit_value_bytes(4) == 72 && ops::lowbit_value_bytes(8) == 132);

int failures = 0;
int compared = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t seed_state = 0x9a6edU;
std::uint32_t next_random() {
    seed_state = seed_state * 1664525U + 1013904223U;
    return seed_state >> 8;
}
float uniform(float lo = -1.0F, float hi = 1.0F) { return lo + (hi - lo) * static_cast<float>(next_random()) / static_cast<float>(1 << 24); }
std::vector<float> randoms(std::size_t n, float lo = -1.0F, float hi = 1.0F) {
    std::vector<float> v(n);
    for (auto& x : v) { x = uniform(lo, hi); }
    return v;
}

void sync(const std::string& what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { throw std::runtime_error(what + ": " + cudaGetErrorString(e)); }
}

std::vector<unsigned char> bytes_of(const void* device, std::size_t n) {
    std::vector<unsigned char> h(n);
    if (cudaMemcpy(h.data(), device, n, cudaMemcpyDeviceToHost) != cudaSuccess) { throw std::runtime_error("download"); }
    return h;
}

void same(const void* a, const void* b, std::size_t n, const std::string& what) {
    ++compared;
    const auto ha = bytes_of(a, n), hb = bytes_of(b, n);
    check(std::memcmp(ha.data(), hb.data(), n) == 0, what + ": paged and ring bits differ");
    // Not vacuous: the result was written (an all-zero buffer would match an unlaunched kernel's).
    check(std::any_of(ha.begin(), ha.end(), [](unsigned char c) { return c != 0; }), what + ": all zero");
}

constexpr int kHeads = 24, kKvHeads = 8, kD = 128, kQw = kHeads * kD, kKvw = kKvHeads * kD, kExtent = 1024, kRelMax = 32;
constexpr int kSlots = 4;  // sequences (table rows, ring slots)
constexpr int kN = 1400;   // positions each sequence holds
constexpr int kPagesPerSeq = (kN + ninfer::kPagedKVPageSize - 1) / ninfer::kPagedKVPageSize;
constexpr int kTableStride = kPagesPerSeq + 3;                // spare entries, never read
constexpr int kPoolPages = kSlots * kPagesPerSeq + 7;           // spare pages, never written
constexpr int kPoolCols = kPoolPages * ninfer::kPagedKVPageSize;
constexpr int kMaxT = 100;

// A cache format: FP16 (quant: KvAppend::quant's fake quant, 0 none) or low-bit (kb, vb bits).
struct Format {
    bool lowbit = false;
    int kb = 0, vb = 0, quant = 0;
    std::string name;
    [[nodiscard]] std::int64_t krow() const { return lowbit ? kKvHeads * ops::lowbit_key_bytes(kb) : 2LL * kKvw; }   // bytes
    [[nodiscard]] std::int64_t vrow() const { return lowbit ? kKvHeads * ops::lowbit_value_bytes(vb) : 2LL * kKvw; }
    [[nodiscard]] DType dtype() const { return lowbit ? DType::U8 : DType::FP16; }
    [[nodiscard]] std::int32_t kne0() const { return lowbit ? static_cast<std::int32_t>(krow()) : kKvw; }
    [[nodiscard]] std::int32_t vne0() const { return lowbit ? static_cast<std::int32_t>(vrow()) : kKvw; }
};

// One format's state: rings (slot s's K ring at s * stride, its V ring after it) and the pools, filled identically.
struct Fixture {
    Format f;
    std::int64_t ring_stride = 0;
    ninfer::DeviceBuffer rings, kpool, vpool, tables, doff{8}, dslots{kSlots * 4}, dpos{kSlots * 8};
    std::vector<std::int32_t> host_tables;
    ninfer::DeviceBuffer q, r, sink, table, gate; // attention inputs (q random: it is not normalized here)
    ninfer::DeviceBuffer ws, counters;
    ninfer::DeviceBuffer out_ring, out_paged, out_extra;

    explicit Fixture(Format fmt)
        : f(std::move(fmt)), ring_stride((f.krow() + f.vrow()) * kN), rings(static_cast<std::size_t>(ring_stride) * kSlots),
          kpool(static_cast<std::size_t>(f.krow()) * kPoolCols), vpool(static_cast<std::size_t>(f.vrow()) * kPoolCols),
          tables(std::size_t(kSlots) * kTableStride * 4), q(t::to_device(randoms(std::size_t(kQw) * kMaxT, -0.3F, 0.3F))),
          r(t::to_device(randoms(std::size_t(kHeads) * kRelMax * kMaxT))), sink(t::to_device(randoms(std::size_t(kHeads) * kMaxT, -2, 2))),
          table(t::to_device(randoms(std::size_t(kRelMax) * kExtent, -0.5F, 0.5F))), gate(t::to_device(randoms(std::size_t(kQw) * kMaxT, -3, 3))),
          ws(std::max(ops::relative_bias_attention_split_bytes({kHeads, kKvHeads, kD, kRelMax, 0}, ops::kSplitMaxColumns, kN),
                      ops::relative_bias_attention_split_bytes({kHeads, kKvHeads, kD, kRelMax, 0}, ops::kSplitMaxColumns,
                                                               std::int64_t(kTableStride) * ninfer::kPagedKVPageSize))),
          counters(std::size_t(ops::kSplitMaxColumns) * kHeads * 4), out_ring(std::size_t(kQw) * kMaxT * 4),
          out_paged(std::size_t(kQw) * kMaxT * 4), out_extra(std::size_t(kQw) * kMaxT * 4) {
        check(ring_stride % 16 == 0, "ring stride alignment");
        rings.fill(0), kpool.fill(0), vpool.fill(0), counters.fill(0);
        // Every sequence's pages: a shuffled permutation of the pool's (spare table entries -1: never read).
        std::vector<std::int32_t> perm(kPoolPages);
        for (int i = 0; i < kPoolPages; ++i) { perm[i] = i; }
        for (int i = kPoolPages - 1; i > 0; --i) { std::swap(perm[i], perm[next_random() % static_cast<std::uint32_t>(i + 1)]); }
        host_tables.assign(std::size_t(kSlots) * kTableStride, -1);
        for (int s = 0; s < kSlots; ++s) {
            for (int p = 0; p < kPagesPerSeq; ++p) { host_tables[std::size_t(s) * kTableStride + p] = perm[s * kPagesPerSeq + p]; }
        }
        tables.copy_from_host(host_tables.data(), tables.bytes);
    }
    Tensor ring_k(int slot) { return Tensor(static_cast<char*>(rings.p) + slot * ring_stride, f.dtype(), {f.kne0(), kN}); }
    Tensor ring_v(int slot) { return Tensor(static_cast<char*>(rings.p) + slot * ring_stride + f.krow() * kN, f.dtype(), {f.vne0(), kN}); }
    Tensor pool_k() { return Tensor(kpool.p, f.dtype(), {f.kne0(), kPoolCols}); }
    Tensor pool_v() { return Tensor(vpool.p, f.dtype(), {f.vne0(), kPoolCols}); }
    ops::KvPages pages(int row) const { return {static_cast<const std::int32_t*>(tables.p), kTableStride, row}; }
    const std::int64_t* device_start(std::int64_t start) {
        doff.copy_from_host(&start, 8);
        return static_cast<const std::int64_t*>(doff.p);
    }
    [[nodiscard]] int column_of(int slot, int pos) const {
        return host_tables[std::size_t(slot) * kTableStride + pos / ninfer::kPagedKVPageSize] * ninfer::kPagedKVPageSize + pos % ninfer::kPagedKVPageSize;
    }

    // head_norms_fp32 over keys k and values v ([kKvw, T] each, normalized in place) with appends to the ring of `slot`
    // (paged false) or the pool through table row `slot` (paged true), at start (on the device when device_start) or,
    // with columns, at each column's position.
    void append(bool paged, int slot, Tensor& k, Tensor& v, std::int64_t start, bool on_device, const ops::ColumnSequences* columns) {
        Tensor kr = paged ? pool_k() : ring_k(slot), vr = paged ? pool_v() : ring_v(slot);
        const std::int64_t* off = on_device ? device_start(start) : nullptr;
        const ops::KvPages pg = pages(slot);
        ops::KvAppend ka{&kr, on_device ? 0 : start, off}, va{&vr, on_device ? 0 : start, off};
        if (f.lowbit) {
            ka.quant = f.kb == 4 ? ops::kLowbitKeys4 : ops::kLowbitKeys8, va.quant = f.vb == 4 ? ops::kLowbitValues4 : ops::kLowbitValues8;
        } else {
            ka.quant = f.quant, va.quant = f.quant;
        }
        if (paged) { ka.pages = &pg, va.pages = &pg; }
        ops::HeadNormJob jobs[2];
        jobs[0].x = &k, jobs[0].head_dim = kD, jobs[0].threshold = 16.0F * std::sqrt(2.0F), jobs[0].append = &ka;
        jobs[1].x = &v, jobs[1].head_dim = kD, jobs[1].unit_rms = true, jobs[1].eps = 1e-6F, jobs[1].append = &va;
        ops::head_norms_fp32(jobs, nullptr, columns);
    }

    // Every position of the slot's ring equals its pool column (pos < upto).
    void compare_state(int slot, int upto, const std::string& what) {
        const auto rk = bytes_of(ring_k(slot).data, static_cast<std::size_t>(f.krow()) * kN), rv = bytes_of(ring_v(slot).data, static_cast<std::size_t>(f.vrow()) * kN);
        const auto pk = bytes_of(kpool.p, kpool.bytes), pv = bytes_of(vpool.p, vpool.bytes);
        bool ok = true;
        for (int p = 0; p < upto && ok; ++p) {
            const std::size_t c = static_cast<std::size_t>(column_of(slot, p));
            ok = std::memcmp(rk.data() + p * f.krow(), pk.data() + c * f.krow(), f.krow()) == 0 &&
                 std::memcmp(rv.data() + p * f.vrow(), pv.data() + c * f.vrow(), f.vrow()) == 0;
            if (!ok) { std::fprintf(stderr, "  %s: slot %d position %d (pool column %zu) differs\n", f.name.c_str(), slot, p, c); }
        }
        ++compared;
        check(ok, f.name + ": " + what + ": the pool through the table differs from the ring");
    }

    // Each slot's sequence: positions 0..kN-1 appended in chunks of 1..64 (some on the device start), ring and pool alike.
    void fill() {
        static constexpr int kChunks[] = {1, 3, 8, 5, 64, 2, 7, 63, 1, 1, 33, 4, 6, 8};
        for (int slot = 0; slot < kSlots; ++slot) {
            const auto k = randoms(std::size_t(kKvw) * kN, -2.5F, 2.5F), v = randoms(std::size_t(kKvw) * kN);
            ninfer::DeviceBuffer kr = t::to_device(k), vr = t::to_device(v), kp = t::to_device(k), vp = t::to_device(v);
            int i = 0;
            for (int s = 0; s < kN; ++i) {
                const int len = std::min(kChunks[i % std::size(kChunks)], kN - s);
                const bool on_device = i % 5 == 3;
                for (const bool paged : {false, true}) {
                    Tensor tk = Tensor(paged ? kp.p : kr.p, DType::FP32, {kKvw, kN}).slice(1, s, len);
                    Tensor tv = Tensor(paged ? vp.p : vr.p, DType::FP32, {kKvw, kN}).slice(1, s, len);
                    append(paged, slot, tk, tv, s, on_device, nullptr);
                }
                s += len;
            }
            sync(f.name + " fill");
            same(kr.p, kp.p, kr.bytes, f.name + " fill: normalized keys");
            same(vr.p, vp.p, vr.bytes, f.name + " fill: normalized values");
            compare_state(slot, kN, "fill, slot " + std::to_string(slot));
        }
    }

    // One relative_bias_sink_attention over the ring of `slot` or the pool (table row `slot`): T columns from start
    // (inputs from column `in`), FP32 out or, with gate, BF16; split with the workspace; tiled; or batched columns.
    void attend(bool paged, int slot, std::int64_t start, int cols, int in, bool on_device, bool split, bool tiled, int rel, bool gated,
                const ops::ColumnSequences* columns, ninfer::DeviceBuffer& out) {
        const ops::RelativeBiasAttentionShape shape{kHeads, kKvHeads, kD, rel, 0};
        const Tensor tq = Tensor(q.p, DType::FP32, {kQw, kMaxT}).slice(1, in, cols);
        const Tensor tr = Tensor(r.p, DType::FP32, {kHeads * rel, kMaxT}).slice(1, in, cols);
        const Tensor ts = Tensor(sink.p, DType::FP32, {kHeads, kMaxT}).slice(1, in, cols);
        const Tensor tt(table.p, DType::FP32, {rel, kExtent});
        const Tensor tg = Tensor(gate.p, DType::FP32, {kQw, kMaxT}).slice(1, in, cols);
        Tensor to(out.p, gated ? DType::BF16 : DType::FP32, {kQw, cols});
        Tensor kc = paged ? pool_k() : ring_k(columns != nullptr ? 0 : slot), vc = paged ? pool_v() : ring_v(columns != nullptr ? 0 : slot);
        const Tensor tws(ws.p, DType::FP32, {static_cast<std::int32_t>(ws.bytes / 4)});
        const ops::KvPages pg = pages(slot);
        const std::int64_t* off = on_device ? device_start(start) : nullptr;
        ops::relative_bias_sink_attention(shape, tq, tr, ts, nullptr, nullptr, tt, kc, vc, on_device ? 0 : start, off, gated ? &tg : nullptr, to,
                                          nullptr, split ? &tws : nullptr, split ? static_cast<std::int32_t*>(counters.p) : nullptr, tiled,
                                          columns, paged ? &pg : nullptr);
    }

    void compare_call(int slot, std::int64_t start, int cols, bool on_device, bool split, bool tiled, int rel, bool gated, const std::string& what) {
        out_ring.fill(0x00), out_paged.fill(0xff); // a column not written differs
        attend(false, slot, start, cols, 0, on_device, split, tiled, rel, gated, nullptr, out_ring);
        attend(true, slot, start, cols, 0, on_device, split, tiled, rel, gated, nullptr, out_paged);
        sync(f.name + " " + what);
        same(out_ring.p, out_paged.p, std::size_t(kQw) * cols * (gated ? 2 : 4), f.name + " " + what);
    }

    void single_sequence() {
        // T 1..8 at positions straddling pages and the 1024-key tile, with and without the split workspace.
        for (const int start : {0, 57, 60, 62, 63, 64, 120, 500, 506, 1016, 1020, 1023, 1024, 1300, kN - 8}) {
            for (int cols = 1; cols <= 8; ++cols) {
                for (const bool split : {false, true}) {
                    compare_call(start % 4, start, cols, false, split, false, 16, false,
                                 "T " + std::to_string(cols) + " at " + std::to_string(start) + (split ? " split" : " single block"));
                }
            }
        }
        for (const int start : {63, 64, 1023, 1024, 1025, 1399}) {
            compare_call(1, start, 1, true, true, false, 16, false, "decode at " + std::to_string(start) + ", device start, split");
            compare_call(2, start, 1, true, false, false, 16, true, "decode at " + std::to_string(start) + ", device start, gated BF16");
        }
        compare_call(3, 1017, 8, false, true, false, 16, true, "T 8 at 1017 split, gated BF16");
        // The wide routes: flash (FP16 or low-bit, d_rel 16), the tiled kernel (FP16, d_rel 32).
        for (const auto [start, cols] : {std::pair{37, 33}, std::pair{1000, 100}, std::pair{1, 100}, std::pair{1290, 100}}) {
            compare_call(0, start, cols, false, false, true, 16, false, "flash T " + std::to_string(cols) + " at " + std::to_string(start));
            if (!f.lowbit) {
                compare_call(1, start, cols, false, false, true, 32, false, "tiled T " + std::to_string(cols) + " at " + std::to_string(start));
            }
        }
        compare_call(2, 900, 40, false, false, true, 16, true, "flash T 40 at 900, gated BF16");
    }

    // Batched decode: columns at their own positions over their own slots (out of order), on both sides of the split
    // threshold and the page boundaries. The append with columns (pool vs ring), then the attention batched (paged vs
    // ring) and each column against its own one-column paged call.
    void batched() {
        struct Batch {
            std::vector<std::int32_t> slots;
            std::vector<std::int64_t> positions;
        };
        const Batch batches[] = {{{2, 0, 3, 1}, {63, 1024, 64, 1300}}, {{1, 3, 0}, {511, 512, 1025}}, {{3, 2, 1, 0}, {65, 1023, 0, 700}}};
        for (const Batch& b : batches) {
            const int cols = static_cast<int>(b.slots.size());
            dslots.copy_from_host(b.slots.data(), cols * 4);
            dpos.copy_from_host(b.positions.data(), cols * 8);
            const ops::ColumnSequences ring_cs{static_cast<const std::int64_t*>(dpos.p), static_cast<const std::int32_t*>(dslots.p), ring_stride};
            const ops::ColumnSequences pool_cs{static_cast<const std::int64_t*>(dpos.p), static_cast<const std::int32_t*>(dslots.p), 0};
            std::string label = "batched {";
            for (int i = 0; i < cols; ++i) { label += (i ? ", " : "") + std::to_string(b.positions[i]) + "@" + std::to_string(b.slots[i]); }
            label += "}";
            {
                const auto k = randoms(std::size_t(kKvw) * cols, -2.5F, 2.5F), v = randoms(std::size_t(kKvw) * cols);
                ninfer::DeviceBuffer kr = t::to_device(k), vr = t::to_device(v), kp = t::to_device(k), vp = t::to_device(v);
                Tensor tkr(kr.p, DType::FP32, {kKvw, cols}), tvr(vr.p, DType::FP32, {kKvw, cols}), tkp(kp.p, DType::FP32, {kKvw, cols}),
                    tvp(vp.p, DType::FP32, {kKvw, cols});
                append(false, 0, tkr, tvr, 0, false, &ring_cs);
                append(true, 0, tkp, tvp, 0, false, &pool_cs);
                sync(f.name + " " + label + " append");
                same(kr.p, kp.p, kr.bytes, f.name + " " + label + " append: normalized keys");
                for (int s = 0; s < kSlots; ++s) { compare_state(s, kN, label + " append, slot " + std::to_string(s)); }
            }
            for (const bool split : {false, true}) {
                for (const bool gated : {false, true}) {
                    const std::string what = label + (split ? " split" : " single block") + (gated ? ", gated BF16" : "");
                    const std::size_t bytes = std::size_t(kQw) * cols * (gated ? 2 : 4);
                    out_ring.fill(0x00), out_paged.fill(0xff);
                    attend(false, 0, 0, cols, 0, false, split, false, 16, gated, &ring_cs, out_ring);
                    attend(true, 0, 0, cols, 0, false, split, false, 16, gated, &pool_cs, out_paged);
                    sync(f.name + " " + what);
                    same(out_ring.p, out_paged.p, bytes, f.name + " " + what);
                    // A host key_bound (the most keys a column sees) shortens the split grid; the bits stay the same, paged
                    // and ring.
                    if (split) {
                        const std::int64_t bound = *std::max_element(b.positions.begin(), b.positions.end()) + 1;
                        ops::ColumnSequences ring_bound = ring_cs, pool_bound = pool_cs;
                        ring_bound.key_bound = pool_bound.key_bound = bound;
                        ninfer::DeviceBuffer bounded(out_paged.bytes);
                        bounded.fill(0x3c);
                        attend(true, 0, 0, cols, 0, false, split, false, 16, gated, &pool_bound, bounded);
                        sync(f.name + " " + what + " key_bound");
                        same(out_paged.p, bounded.p, bytes, f.name + " " + what + ", key_bound " + std::to_string(bound) + " (paged)");
                        bounded.fill(0xc3);
                        attend(false, 0, 0, cols, 0, false, split, false, 16, gated, &ring_bound, bounded);
                        sync(f.name + " " + what + " key_bound ring");
                        same(out_ring.p, bounded.p, bytes, f.name + " " + what + ", key_bound " + std::to_string(bound) + " (ring)");
                    }
                    // Each column's one-column call (paged): the same bits.
                    for (int i = 0; i < cols; ++i) {
                        ninfer::DeviceBuffer one(std::size_t(kQw) * (gated ? 2 : 4));
                        one.fill(0x5a);
                        attend(true, b.slots[i], b.positions[i], 1, i, false, split, false, 16, gated, nullptr, one);
                        sync(f.name + " " + what + " one column");
                        same(static_cast<const char*>(out_paged.p) + std::size_t(kQw) * i * (gated ? 2 : 4), one.p, one.bytes,
                             f.name + " " + what + ", column " + std::to_string(i) + " vs its one-column call");
                        ninfer::DeviceBuffer one_ring(one.bytes);
                        one_ring.fill(0xa5);
                        attend(false, b.slots[i], b.positions[i], 1, i, false, split, false, 16, gated, nullptr, one_ring);
                        sync(f.name + " " + what + " one column ring");
                        same(static_cast<const char*>(out_ring.p) + std::size_t(kQw) * i * (gated ? 2 : 4), one_ring.p, one_ring.bytes,
                             f.name + " " + what + ", ring column " + std::to_string(i) + " vs its one-column call");
                    }
                }
            }
        }
        std::vector<std::int32_t> left(std::size_t(ops::kSplitMaxColumns) * kHeads);
        counters.copy_to_host(left.data(), left.size() * 4);
        check(std::all_of(left.begin(), left.end(), [](std::int32_t c) { return c == 0; }), f.name + ": the split counters are not left zero");
    }

    void refusals() {
        const ops::KvPages pg = pages(0);
        const auto refused = [&](const std::string& what, auto&& call) {
            bool threw = false;
            try {
                call();
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, f.name + ": paged attention accepted " + what);
        };
        const Tensor tq = Tensor(q.p, DType::FP32, {kQw, kMaxT}).slice(1, 0, 1), tr = Tensor(r.p, DType::FP32, {kHeads * 16, kMaxT}).slice(1, 0, 1);
        const Tensor ts = Tensor(sink.p, DType::FP32, {kHeads, kMaxT}).slice(1, 0, 1), tt(table.p, DType::FP32, {16, kExtent});
        Tensor to(out_extra.p, DType::FP32, {kQw, 1});
        Tensor kc = pool_k(), vc = pool_v();
        refused("a sliding window", [&] {
            ops::relative_bias_sink_attention({kHeads, kKvHeads, kD, 16, 1024}, tq, tr, ts, nullptr, nullptr, tt, kc, vc, 5, nullptr, nullptr, to,
                                              nullptr, nullptr, nullptr, false, nullptr, &pg);
        });
        const ops::KvPages no_table{nullptr, kTableStride, 0}, no_stride{pg.tables, 0, 0};
        for (const ops::KvPages* bad : {&no_table, &no_stride}) {
            refused("a null table or zero stride", [&] {
                ops::relative_bias_sink_attention({kHeads, kKvHeads, kD, 16, 0}, tq, tr, ts, nullptr, nullptr, tt, kc, vc, 5, nullptr, nullptr, to,
                                                  nullptr, nullptr, nullptr, false, nullptr, bad);
            });
        }
        if (!f.lowbit) {
            // An FP32 pool, and k_new / v_new (the legacy append kernel) into a pool.
            ninfer::DeviceBuffer fp32(std::size_t(kKvw) * 4 * 128), knew(std::size_t(kKvw) * 4);
            Tensor k32(fp32.p, DType::FP32, {kKvw, 64}), v32(static_cast<char*>(fp32.p) + std::size_t(kKvw) * 4 * 64, DType::FP32, {kKvw, 64});
            const Tensor tn(knew.p, DType::FP32, {kKvw, 1});
            refused("an FP32 pool", [&] {
                ops::relative_bias_sink_attention({kHeads, kKvHeads, kD, 16, 0}, tq, tr, ts, nullptr, nullptr, tt, k32, v32, 5, nullptr, nullptr, to,
                                                  nullptr, nullptr, nullptr, false, nullptr, &pg);
            });
            refused("k_new and v_new", [&] {
                ops::relative_bias_sink_attention({kHeads, kKvHeads, kD, 16, 0}, tq, tr, ts, &tn, &tn, tt, k32, v32, 5, nullptr, nullptr, to,
                                                  nullptr, nullptr, nullptr, false, nullptr, &pg);
            });
            bool threw = false;
            try {
                Tensor x(knew.p, DType::FP32, {kKvw, 1});
                const ops::KvAppend ap{&k32, 0, nullptr, 0, &pg};
                ops::HeadNormJob job;
                job.x = &x, job.head_dim = kD, job.threshold = 1.0F, job.append = &ap;
                ops::head_norms_fp32(std::span<const ops::HeadNormJob>(&job, 1), nullptr);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, f.name + ": head_norms_fp32 accepted a paged append into an FP32 pool");
        }
    }
};

void run(const Format& f) {
    const int before = compared, failed = failures;
    Fixture fx(f);
    fx.fill();
    fx.single_sequence();
    fx.batched();
    fx.refusals();
    std::printf("%-12s %4d paged/ring comparisons, %s\n", f.name.c_str(), compared - before, failures == failed ? "all bit-identical" : "FAILURES");
}

} // namespace

int main() {
    if (t::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        run({false, 0, 0, 0, "FP16"});
        run({false, 0, 0, 0x11, "FP16 fake q"});
        run({true, 4, 4, 0, "lowbit k4v4"});
        run({true, 8, 8, 0, "lowbit k8v8"});
        run({true, 4, 8, 0, "lowbit k4v8"});
        run({true, 8, 4, 0, "lowbit k8v4"});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
