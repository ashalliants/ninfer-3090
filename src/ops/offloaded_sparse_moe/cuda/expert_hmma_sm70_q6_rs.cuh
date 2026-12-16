// Role-split fused Q6_K expert kernels for sm_70 (included inside expert_hmma_sm70.cu's anonymous namespace).
//
// A CTA multiplies a 128-row x 128-column tile of one expert (gate/up: 64 gate rows and their 64 up rows; down: 128
// rows). Its eight warps have two roles:
//   - warps 0..3 (one per SM sub-core, which is enough to saturate the Volta tensor cores) only read the two FP16
//     operand tiles from shared memory and issue HMMA; they hold the 64 x 64 FP32 accumulators and never touch global
//     memory, so nothing in the K loop stalls them;
//   - warps 4..7 stage one K step (32 values) ahead: they load the activations (coalesced by column and K slice,
//     read straight from the token rows, no packed copy), pull the Q6_K super-blocks through a shared raw area to the
//     thread that owns each weight row, decode from registers and store both operand tiles.
// One barrier per two K steps hands two of four operand buffers from staging to HMMA (a barrier costs the CTA some
// 300 cycles against the 1,400 of a K step's products, and its eight warps all stop for it).
//
// What the layout is built on (measured on a Tesla V100-PCIe-32GB with standalone probes):
//   - an SM's time is the sum of its warps' work: staging does not overlap HMMA, so staging is kept short rather than
//     hidden (arithmetic is cheap, memory instructions are not);
//   - a warp-wide global load costs by the cache lines it touches: loads are laid out so one instruction reads eight
//     consecutive 64-byte runs (activations) or consecutive 16-byte chunks (raw records);
//   - shared memory moves 128 bytes a cycle: every 16-byte warp access here is 4-way (its minimum), no access is
//     worse, and the result tile's stride (136 floats) leaves the accumulator dump 2-way.
// The columns of a tile beyond the job's count cost no HMMA: only the 16-column groups in use are multiplied.

constexpr int kRsRows    = 128;
constexpr int kRsCols    = 128;
constexpr int kRsThreads = 256;
constexpr int kRsMmaWarps = 4;
constexpr int kRsALd     = kRsRows + 2;      // uint4s a K slice of the weight tile
constexpr int kRsBLd     = kRsCols + 2;      // uint4s a K slice of the activation tile
constexpr int kRsABuf    = 4 * kRsALd;       // uint4s a buffer (four K slices of eight values)
constexpr int kRsBBuf    = 4 * kRsBLd;
constexpr int kRsRawLd   = 15;               // uint4s a row of the shared raw area (14 used; odd: 4-way access)
constexpr int kRsCLd     = 136;              // floats a column of the result tile
constexpr int kRsBufs    = 4;                // operand buffers: two K steps staged while two are multiplied
constexpr int kRsSmemK   = (kRsBufs * (kRsABuf + kRsBBuf) + kRsRows * kRsRawLd) * 16; // 97,280 B
constexpr int kRsSmemC   = kRsCols * kRsCLd * 4;                                 // 69,632 B
// After the K area (and so clear of the result tile): the down kernel's output column of each tile column.
constexpr int kRsSmem    = (kRsSmemK > kRsSmemC ? kRsSmemK : kRsSmemC) + kRsCols * 4;      // 97,792 B
static_assert(kRsSmem <= 96 * 1024, "one CTA's shared memory on sm_70");
constexpr int kRsMaxGrid = 8;                // column passes of a job running side by side

// Swaps bits 2 and 3 of a tile row: with it neither the 16-byte stores of a staging warp nor the fragment loads of an
// HMMA warp put more than four threads on a bank group.
__device__ __forceinline__ int rs_perm(int r) { return (r & ~12) | ((r & 4) << 1) | ((r & 8) >> 1); }

// canon::swiglu_f32 on eight (g, u) pairs at once, without its data-dependent branches and written a stage at a time
// (a warp issues dependent instructions only every several cycles: eight interleaved chains cost about what one
// does, and a warp whose lanes disagree on the sign of g no longer runs both sides of a branch). Same operations,
// same bits:
//   - silu_c takes exp_c(-g) for g >= 0 and exp_c(g) for g < 0: both are exp_c(-|g|) (for g = -0.0 the argument is
//     -0.0 instead of +0.0, and exp_c returns exactly 1.0 for either);
//   - exp_c's overflow test cannot fire on a non-positive argument, its underflow test becomes a select, and a NaN
//     argument propagates through the polynomial to the same canonical NaN that silu_c's own r != r test returns.
// Checked against canon::silu_c on every binary32 (tools/volta-lab/probes/swiglu_check.cu).
__device__ __forceinline__ void rs_silu8(const float* g, float* out) {
    float x[8], n[8], r[8], p[8], e[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = -fabsf(g[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { n[i] = canon::rint_rn(canon::mul_rn(x[i], 1.44269502162933349609375F)); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { r[i] = canon::fma_rn(-n[i], 0.693145751953125F, x[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { r[i] = canon::fma_rn(-n[i], 1.428606765330187045e-06F, r[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(1.0F / 5040.0F, r[i], 1.0F / 720.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F / 120.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F / 24.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F / 6.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 0.5F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k    = static_cast<int>(n[i]);
        const int k1   = k / 2;
        const int k2   = k - k1;
        const float s1 = canon::f32_from_bits(static_cast<std::uint32_t>(k1 + 127) << 23);
        const float s2 = canon::f32_from_bits(static_cast<std::uint32_t>(k2 + 127) << 23);
        e[i]           = canon::mul_rn(canon::mul_rn(p[i], s1), s2);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { e[i] = x[i] < -103.97208404541015625F ? 0.0F : e[i]; }
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = g[i] >= 0.0F ? g[i] : canon::mul_rn(g[i], e[i]); } // the numerator
#pragma unroll
    for (int i = 0; i < 8; ++i) { e[i] = canon::add_rn(1.0F, e[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = canon::div_rn(x[i], e[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = x[i] != x[i] ? canon::f32_from_bits(canon::kCanonicalNan) : x[i]; }
}

template <bool GateUp>
__global__ void __launch_bounds__(kRsThreads, 1)
    q6_rs_kernel(const __half* __restrict__ x_f16, MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                 const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags, int base,
                 int top_k, float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q6_K>;
    constexpr int kK      = GateUp ? kHidden : kIntermediate;
    constexpr int kSteps  = kK / 32;
    constexpr int kSupers = kK / 256;
    constexpr int kRowB   = kSb * kSupers;
    const int job         = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const int pass0 = static_cast<int>(blockIdx.y) * kRsCols;
    if (pass0 >= count) { return; }

    // Row r of the tile starts at rows0 + r * kRowB, plus up_delta for the gate/up tile's up half (r >= 64).
    const int m0                = static_cast<int>(blockIdx.x) * (GateUp ? kRsRows / 2 : kRsRows);
    const std::uint8_t* record  = record_of(source, job_records, expert, job);
    const std::uint8_t* rows0   = record + (GateUp ? 0U : g.down_offset) + static_cast<std::size_t>(m0) * kRowB;
    const long up_delta         = GateUp ? static_cast<long>(g.up_offset) - static_cast<long>(kRsRows / 2) * kRowB : 0L;

    extern __shared__ __align__(16) unsigned char smem[];
    uint4* As   = reinterpret_cast<uint4*>(smem);
    uint4* Bs   = As + kRsBufs * kRsABuf;
    uint4* raw4 = Bs + kRsBufs * kRsBBuf;
    float* Cs   = reinterpret_cast<float*>(smem);
    // Down: where each tile column's result goes (dispatch.entries), read by the staging warps at the start of the
    // pass so that the epilogue's stores do not each wait for a global load.
    std::int32_t* out_col = reinterpret_cast<std::int32_t*>(smem + kRsSmemK);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    for (int pass = pass0; pass < count; pass += static_cast<int>(gridDim.y) * kRsCols) {
        const int n = min(kRsCols, count - pass);
        if (warp < kRsMmaWarps) {
            // ---------------- HMMA role ----------------
            const int wm = warp & 1, wn = warp >> 1; // 64-row half, 64-column half
            const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
            const int qm = qp & 1, qn = qp >> 1;
            const uint4* a0 = As + rs_perm(wm * 64 + qm * 8 + pos);
            const uint4* b0 = Bs + rs_perm(wn * 64 + qn * 8 + pos);
            const int nin   = min(4, max(0, (n - wn * 64 + 15) >> 4)); // 16-column groups of this warp in use
            float acc[4][4][8];
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0F; }
            __syncthreads(); // the raw area holds super-block 0
            __syncthreads(); // buffers 0 and 1 hold K steps 0 and 1
            if (nin == 4) {
#pragma unroll 1
                for (int s = 0; s < kSteps; ++s) {
                    const uint4* a = a0 + (s & 3) * kRsABuf;
                    const uint4* b = b0 + (s & 3) * kRsBBuf;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 fa[4], fb[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[i] = a[c * kRsALd + i * 16];
                            fb[i] = b[c * kRsBLd + i * 16];
                        }
#pragma unroll
                        for (int in = 0; in < 4; ++in)
#pragma unroll
                            for (int im = 0; im < 4; ++im) {
                                mma_m8n8k4_row_col(acc[im][in], fa[im].x, fa[im].y, fb[in].x, fb[in].y);
                                mma_m8n8k4_row_col(acc[im][in], fa[im].z, fa[im].w, fb[in].z, fb[in].w);
                            }
                    }
                    if (s & 1) { __syncthreads(); }
                }
            } else if (nin > 0) {
#pragma unroll 1
                for (int s = 0; s < kSteps; ++s) {
                    const uint4* a = a0 + (s & 3) * kRsABuf;
                    const uint4* b = b0 + (s & 3) * kRsBBuf;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 fa[4], fb[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[i] = a[c * kRsALd + i * 16];
                            fb[i] = b[c * kRsBLd + i * 16];
                        }
#pragma unroll
                        for (int in = 0; in < 3; ++in) { // fewer than four groups here: group 3 is never in use
                            if (in < nin) {
#pragma unroll
                                for (int im = 0; im < 4; ++im) {
                                    mma_m8n8k4_row_col(acc[im][in], fa[im].x, fa[im].y, fb[in].x, fb[in].y);
                                    mma_m8n8k4_row_col(acc[im][in], fa[im].z, fa[im].w, fb[in].z, fb[in].w);
                                }
                            }
                        }
                    }
                    if (s & 1) { __syncthreads(); }
                }
            } else {
#pragma unroll 1
                for (int s = 0; s < kSteps; s += 2) { __syncthreads(); }
            }
            // The FP32 result tile, column-major with a 136-float stride (two threads a bank).
            const int row_a = (lane & 1) | (4 * hi), col_a = 2 * ((lane >> 1) & 1);
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                if (in < nin) {
#pragma unroll
                    for (int im = 0; im < 4; ++im)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int r = wm * 64 + im * 16 + qm * 8 + row_a + (e & 2);
                            const int c = wn * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                            Cs[c * kRsCLd + r] = acc[im][in][e];
                        }
                }
            }
        } else {
            // ---------------- staging role ----------------
            const int ts = tid - kRsMmaWarps * 32; // decodes weight row ts
            const int lc = ts & 3, cg = ts >> 2;   // K slice and column group of this thread's activation loads
            const uint4* xq[4];
            bool live[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = cg + 32 * j;
                live[j]       = col < n;
                const int e   = first + pass + (live[j] ? col : 0);
                if constexpr (GateUp) {
                    const int token = dispatch.entries[e] / top_k;
                    xq[j] = reinterpret_cast<const uint4*>(x_f16 + static_cast<std::size_t>(token) * kHidden) + lc;
                } else {
                    xq[j] = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(
                                h_rows + static_cast<std::size_t>(e) * kIntermediate)) + lc;
                }
            }
            if constexpr (!GateUp) {
                // Column ts of the tile: in flight with the first loads below, stored before the first barrier.
                out_col[ts] = ts < n ? __ldg(&dispatch.entries[first + pass + ts]) : 0;
            }
            uint4* a_dst0 = As + rs_perm(ts);
            uint4* b_dst0 = Bs + lc * kRsBLd + rs_perm(cg);
            // Raw staging, 16 chunk slots a row (14 real): in slot i (of 16) this thread carries chunk `part` of row
            // rrow0 + 2 i, so a warp instruction reads two rows' consecutive chunks. Lanes of slots 14, 15 idle.
            // Rows two apart are 2 kRowB bytes apart, a multiple of 8: the 16-byte floors of a super-block's even
            // slots share one base and its odd slots another, and every load is that base plus a constant.
            static_assert(kRowB % 4 == 0, "raw staging: rows two apart must be a multiple of 8 bytes apart");
            const int part  = ts & 15;
            const int rrow0 = (ts & ~31) + ((ts >> 4) & 1);
            const std::uint8_t* rbase = rows0 + static_cast<std::size_t>(rrow0) * kRowB + (rrow0 >= 64 ? up_delta : 0L);
            uint4* rdst = raw4 + rrow0 * kRsRawLd + part;
            const uint4* rsrc[2]; // [slot parity] for the super-block being loaded
            const auto raw_bases = [&](int sb) {
                const std::uint8_t* p = rbase + sb * kSb;
                rsrc[0] = reinterpret_cast<const uint4*>(reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{15}) + part;
                rsrc[1] = reinterpret_cast<const uint4*>(
                    (reinterpret_cast<std::uintptr_t>(p + 2 * kRowB) & ~std::uintptr_t{15}) - 2 * kRowB) + part;
            };
            const auto raw_ldg = [&](int i) -> uint4 {
                return __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const std::uint8_t*>(rsrc[i & 1]) + 2 * i * kRowB));
            };
            const auto raw_sts = [&](int i, uint4 v) { rdst[2 * i * kRsRawLd] = v; };
            uint4 xb[4];
            const auto x_load = [&]() {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xb[j] = live[j] ? __ldg(xq[j]) : make_uint4(0, 0, 0, 0);
                    xq[j] += 4;
                }
            };
            // The current super-block of row ts as 53 words: ql 0..31, qh 32..47, scales 48..51, d 52. The row's 14
            // chunks start at the 16-byte floor of the block: its skew (0..14, even) is shifted out in registers.
            std::uint32_t bk[53];
            const auto take_row = [&](int sb) {
                const std::uint8_t* p = rows0 + static_cast<std::size_t>(ts) * kRowB + (ts >= 64 ? up_delta : 0L) + sb * kSb;
                const int skew = static_cast<int>(reinterpret_cast<std::uintptr_t>(p)) & 15;
                const int sh   = (skew & 2) * 8;
                const bool o1 = (skew & 4) != 0, o2 = (skew & 8) != 0;
                // Word j of the block is the funnel of words j + w0 and j + w0 + 1 of the window (w0 = skew / 4). The
                // window streams through four live words, so the row's 53 words are the only long-lived registers.
                std::uint32_t l_prev = 0; // the word-aligned candidate L[j - 1]
                std::uint32_t wa = 0, wb = 0, wc = 0; // window words 4 i - 3 .. 4 i - 1
#pragma unroll
                for (int i = 0; i < 15; ++i) {
                    const uint4 ch = i < 14 ? raw4[ts * kRsRawLd + i] : make_uint4(0, 0, 0, 0);
                    const std::uint32_t w[7] = {wa, wb, wc, ch.x, ch.y, ch.z, ch.w}; // window words 4 i - 3 .. 4 i + 3
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = 4 * i - 3 + q; // L[j] = window word j + w0, from w[q .. q + 3]
                        if (j >= 0 && j <= 53) {
                            const std::uint32_t l0 = o1 ? w[q + 1] : w[q];
                            const std::uint32_t l1 = o1 ? w[q + 3] : w[q + 2];
                            const std::uint32_t l  = o2 ? l1 : l0;
                            if (j >= 1) { bk[j - 1] = __funnelshift_r(l_prev, l, sh); }
                            l_prev = l;
                        }
                    }
                    wa = ch.y; wb = ch.z; wc = ch.w;
                }
            };
            const __half2 bias = __float2half2_rn(1056.0F), soff = __float2half2_rn(1152.0F);
            uint4 rp[4];
            raw_bases(0);
            x_load();
            if (part < 14) {
                uint4 r0[16]; // all in flight before the first store
#pragma unroll
                for (int i = 0; i < 16; ++i) { r0[i] = raw_ldg(i); }
#pragma unroll
                for (int i = 0; i < 16; ++i) { raw_sts(i, r0[i]); }
            }
            __syncthreads();
#pragma unroll 1
            for (int sb = 0; sb < kSupers; ++sb) {
                take_row(sb);
                const std::uint32_t dd = __byte_perm(bk[52], bk[52], 0x1010);
                const __half2 d2       = *reinterpret_cast<const __half2*>(&dd);
#pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    const int buf = sub & 3;
                    const int h = sub >> 2, qd = sub & 3, ls = 4 * (qd >> 1), hs = 2 * qd;
                    const std::uint32_t* ql = bk + 16 * h + 8 * (qd & 1);
                    const std::uint32_t* qh = bk + 32 + 8 * h;
                    // The two group scales of this step: int8 -> FP16 exactly (0x64 exponent byte, minus 1152), times d.
                    const std::uint32_t sbits = bk[48 + (sub >> 1)] ^ 0x80808080U;
                    const std::uint32_t ssel  = __byte_perm(sbits, 0x64646464U, (sub & 1) ? 0x7362U : 0x5140U);
                    const __half2 cpair       = __hmul2(d2, __hsub2(*reinterpret_cast<const __half2*>(&ssel), soff));
                    const std::uint32_t cp    = *reinterpret_cast<const std::uint32_t*>(&cpair);
                    const std::uint32_t c0u = __byte_perm(cp, cp, 0x1010), c1u = __byte_perm(cp, cp, 0x3232);
                    const __half2 c0 = *reinterpret_cast<const __half2*>(&c0u), c1 = *reinterpret_cast<const __half2*>(&c1u);
                    uint4* a_dst = a_dst0 + buf * kRsABuf;
#pragma unroll
                    for (int half = 0; half < 2; ++half) { // the step's two 16-weight groups, each with its scale
                        const __half2 c = half == 0 ? c0 : c1;
                        std::uint32_t codes[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const std::uint32_t lowv  = (ql[4 * half + q] >> ls) & 0x0F0F0F0FU;
                            const std::uint32_t highv = hs <= 4 ? (qh[4 * half + q] << (4 - hs)) : (qh[4 * half + q] >> (hs - 4));
                            codes[q]                  = (highv & 0x30303030U) | lowv;
                        }
                        __half2 dl[4], dh[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) { // the same two exact FP16 steps as the block kernels: (code - 32) c
                            const std::uint32_t lo  = __byte_perm(codes[q], 0x64646464U, 0x5140U);
                            const std::uint32_t hi8 = __byte_perm(codes[q], 0x64646464U, 0x7362U);
                            dl[q] = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&lo), bias));
                            dh[q] = __hmul2(c, __hsub2(*reinterpret_cast<const __half2*>(&hi8), bias));
                        }
#pragma unroll
                        for (int v = 0; v < 2; ++v) {
                            uint4 o;
                            auto* o2 = reinterpret_cast<__half2*>(&o);
                            o2[0] = dl[2 * v]; o2[1] = dh[2 * v]; o2[2] = dl[2 * v + 1]; o2[3] = dh[2 * v + 1];
                            a_dst[(2 * half + v) * kRsALd] = o;
                        }
                    }
                    uint4* b_dst = b_dst0 + buf * kRsBBuf;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { b_dst[32 * j] = xb[j]; }
                    if (sb * 8 + sub + 1 < kSteps) { x_load(); }
                    // The next super-block's raw: loaded in sub-steps 1..6 (four slots twice, then two a step), each
                    // stored one sub-step later. The owners took this block's rows before sub-step 1's barrier (the
                    // first after they read) and read the next after sub-step 7's.
                    if (sb + 1 < kSupers && part < 14) {
                        if (sub == 2 || sub == 3) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) { raw_sts(4 * (sub - 2) + q, rp[q]); }
                        } else if (sub >= 4) {
                            raw_sts(2 * sub, rp[0]);
                            raw_sts(2 * sub + 1, rp[1]);
                        }
                        if (sub == 1) {
                            raw_bases(sb + 1);
#pragma unroll
                            for (int q = 0; q < 4; ++q) { rp[q] = raw_ldg(q); }
                        } else if (sub == 2) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) { rp[q] = raw_ldg(4 + q); }
                        } else if (sub >= 3 && sub <= 6) {
                            rp[0] = raw_ldg(2 * sub + 2);
                            rp[1] = raw_ldg(2 * sub + 3);
                        }
                    }
                    // One barrier every two K steps: with four buffers the staging warps fill two steps while the
                    // HMMA warps multiply the two before.
                    if (sub & 1) { __syncthreads(); }
                }
            }
            __syncthreads(); // the HMMA warps' last step
        }
        __syncthreads(); // the result tile is whole
        if constexpr (GateUp) {
            // SwiGLU of each gate row with its up row, eight rows a store.
            const int u0 = m0;
            for (int idx = tid; idx < kRsCols * 8; idx += kRsThreads) {
                const int c = idx >> 3, k8 = (idx & 7) * 8;
                if (c < n) {
                    const float* col = Cs + c * kRsCLd + k8;
                    const float4 g0 = *reinterpret_cast<const float4*>(col), g1 = *reinterpret_cast<const float4*>(col + 4);
                    const float4 v0 = *reinterpret_cast<const float4*>(col + 64), v1 = *reinterpret_cast<const float4*>(col + 68);
                    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                    const float uv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    float hv[8];
                    rs_silu8(gv, hv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { hv[i] = saturate_f16(canon::mul_rn(hv[i], uv[i])); }
                    uint4 packed;
                    auto* h2 = reinterpret_cast<__half2*>(&packed);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { h2[i] = __floats2half2_rn(hv[2 * i], hv[2 * i + 1]); }
                    const std::size_t entry = static_cast<std::size_t>(first + pass + c);
                    auto* dst_h = reinterpret_cast<__half*>(h_rows + entry * kIntermediate) + u0 + k8;
                    *reinterpret_cast<uint4*>(dst_h) = packed;
                }
            }
        } else {
            for (int idx = tid; idx < kRsCols * 16; idx += kRsThreads) {
                const int c = idx >> 4, v = idx & 15;
                if (c < n) {
                    const float* col = Cs + c * kRsCLd + 8 * v;
                    const float4 f0 = *reinterpret_cast<const float4*>(col), f1 = *reinterpret_cast<const float4*>(col + 4);
                    uint4 packed;
                    auto* o = reinterpret_cast<std::uint16_t*>(&packed);
                    o[0] = canon::f32_to_bf16_rn(f0.x); o[1] = canon::f32_to_bf16_rn(f0.y);
                    o[2] = canon::f32_to_bf16_rn(f0.z); o[3] = canon::f32_to_bf16_rn(f0.w);
                    o[4] = canon::f32_to_bf16_rn(f1.x); o[5] = canon::f32_to_bf16_rn(f1.y);
                    o[6] = canon::f32_to_bf16_rn(f1.z); o[7] = canon::f32_to_bf16_rn(f1.w);
                    const int column = out_col[c];
                    reinterpret_cast<uint4*>(outputs + static_cast<std::size_t>(column) * kHidden + m0)[v] = packed;
                }
            }
        }
        __syncthreads(); // the next pass reuses the tile
    }
}
