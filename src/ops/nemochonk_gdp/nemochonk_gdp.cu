// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
// Implements: include/ninfer/ops/nemochonk_gdp.h
//
// Two routes, chosen per row on the device (a row's length is device data; the host only knows max_len):
//
//  * Recurrent (rows shorter than kChunkThreshold: decode, MTP verify): gdp_recurrent_kernel. One block per
//    (head, 64 or 16 rows of S_h, row); the rows of S_h evolve independently given q, k_i, v_i, so each block keeps
//    its rows in registers for the whole row, walks the row's tokens serially and fuses conv + silu + l2norm +
//    decay + n updates + readout. The slot's state is read and written once per call. Two shapes: 16 warps x 64
//    rows (a whole head per block at dv = 64; the block then also advances the head's conv window in place, so a
//    decode step is ONE launch) when there are enough (head, row) pairs to fill the GPU, else 4 warps x 16 rows
//    (4x the blocks at B = 1..3, so all SMs pull state) plus the small conv-advance kernel.
//
//  * Chunkwise (rows of at least kChunkThreshold tokens: prefill). Gated DeltaProduct over T tokens is a gated
//    DeltaNet over n*T virtual tokens (tests/ops/nemochonk_gdp_chunked_emu.h derives the form used here and
//    replicates these kernels on the host). Per chunk of 16 tokens (C = 16 n virtual steps) gdp_chunk_prep_kernel
//    computes, independently of the state, the conv/l2norm'd keys, the UT transform T = (I + L)^-1 and the products
//    the scan needs, into a workspace record; gdp_chunk_scan_kernel then walks the chunks of a row in order per
//    (head, 32 value columns) carrying the FP32 state: X = K M0, U = Ut - That X, O = Qhat M0 + P U,
//    M0 <- G M0 + K^T diag(e) U. The workspace holds one superchunk (kSuperChunk chunks = 256 tokens, ~22 MB at
//    the model's shape) whatever B is: the long rows' superchunks are numbered in order and each prep + scan
//    launch pair takes one (the launch count is a host bound, ceil(max_len / 256) for a single prefill row).
//    Chunk size: 16 tokens keeps the serial UT solve (C = 48 steps at n = 3) and the prep block's shared memory
//    (~43 KB: two blocks per SM on sm_86) small, while the scan's serial step count is T/16 and its per-step work
//    (~0.5 M FMA per head) is large enough to amortise the step's barriers. All of it is FP32 SIMT: the l2-normed
//    keys feed a triangular solve, and BF16 rounding of them would cost ~1e-3 relative accuracy (vs ~1e-7 now)
//    for a part (the prep's Gram matrices) that is not the critical path; see the report in the PR.
//
// Conv windows are advanced after every row has read them (gdp_conv_advance_kernel), except when the fused
// recurrent shape did it in place.

#include "ninfer/ops/nemochonk_gdp.h"

#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads       = 256;
constexpr int kWarps         = kThreads / 32;
constexpr int kRowsPerWarp   = 4;
constexpr int kMaxKeyDim     = 256;
constexpr int kMaxSteps      = 4; // Householder steps n
constexpr int kMaxKernel     = 8; // conv taps K
constexpr int kMaxValueDim   = 1024;
constexpr float kL2Eps       = 1e-6f;
constexpr int kChunkTokens   = 16;  // Tc
constexpr int kChunkThreshold = 32; // rows of at least this many tokens take the chunked route
constexpr int kSuperChunk    = 16;  // chunks per long row held in the workspace at once (256 tokens)
constexpr int kScanCols      = 32;  // value columns per scan block
constexpr int kScanPrefetch  = 12;  // float4s of a chunk record each scan thread prefetches into registers
constexpr float kMinLogDecay = -64.0f;
constexpr int kMaxDynamicSmem = 96 * 1024; // the sm_70 opt-in limit; sm_8x allow more

struct GdpArgs {
    const bf16* q;
    const bf16* k;
    const bf16* v;
    std::int64_t q_stride, k_stride, v_stride; // elements between tokens
    const bf16* wq;
    const bf16* wk;
    const bf16* wv;
    const bf16* decay;
    const bf16* beta;
    std::int64_t decay_stride, beta_stride;
    const bf16* a_log;
    const bf16* dt_bias;
    const std::int32_t* row_begin; // [B+1]
    const std::int32_t* row_slot;  // [B]
    bf16* conv_state;              // [slots][K-1][C]
    float* state;                  // [slots][H][dv][dk]
    void* out;                     // [T][H*dv]
    float* work;                   // chunk records
    int heads, dk, dv, n, kernel, tokens, rows, slots;
    int threshold;       // rows with len >= threshold are chunked (INT_MAX: none)
    int max_len;         // the caller's bound on every row's length; the launch count is planned from it
    int super_chunks;    // chunk records in the workspace (one superchunk of one long row)
    std::int64_t channels, cq, ck; // C, H*dk, H*n*dk
    float decay_floor, scale;
    // Per-column snapshots (nemochonk_gdp's `snapshots`; null: none): after column t < snap_columns of a row that
    // has a later column, its slot's conv window [K-1][C] and recurrent state [H][dv][dk], at
    // (slot * snap_columns + t).
    bf16* snap_conv;
    float* snap_state;
    int snap_columns;
};

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, offset); }
    return v;
}

// The log decay g of head h at column col.
__device__ __forceinline__ float log_decay(const GdpArgs& a, int h, std::int64_t col) {
    const float x = __bfloat162float(a.decay[h + col * a.decay_stride]) + __bfloat162float(a.dt_bias[h]);
    return fmaxf(-expf(__bfloat162float(a.a_log[h])) * softplusf(x), a.decay_floor);
}

// A row of the call: its first column, length and slot; false when it is empty or malformed (then skipped).
struct RowInfo {
    int begin, len, slot;
};
__device__ __forceinline__ bool load_row(const GdpArgs& a, int r, RowInfo& info) {
    const int begin = a.row_begin[r], end = a.row_begin[r + 1], slot = a.row_slot[r];
    info = {begin, end - begin, slot};
    const bool valid = begin >= 0 && end > begin && end <= a.tokens && slot >= 0 && slot < a.slots;
    // A row longer than max_len would leave its later superchunks unlaunched (output unwritten, state half
    // advanced), and the host cannot see row lengths: a caller that breaks the contract stops the kernel instead.
    if (valid && end - begin > a.max_len) { __trap(); }
    return valid;
}

// Conv channel ch's input row (token stride) in the call.
__device__ __forceinline__ const bf16* channel_src(const GdpArgs& a, std::int64_t ch, std::int64_t& stride) {
    if (ch < a.cq) {
        stride = a.q_stride;
        return a.q + ch;
    }
    if (ch < a.cq + a.ck) {
        stride = a.k_stride;
        return a.k + (ch - a.cq);
    }
    stride = a.v_stride;
    return a.v + (ch - a.cq - a.ck);
}
__device__ __forceinline__ const bf16* channel_weight(const GdpArgs& a, std::int64_t ch) {
    if (ch < a.cq) { return a.wq + ch * a.kernel; }
    if (ch < a.cq + a.ck) { return a.wk + (ch - a.cq) * a.kernel; }
    return a.wv + (ch - a.cq - a.ck) * a.kernel;
}

// silu(causal depthwise conv) of channel ch at row-relative token t of a row starting at column `begin`; taps
// before the row come from the slot's conv window `conv` ([K-1][C]).
__device__ __forceinline__ float conv_silu(const GdpArgs& a, const bf16* conv, std::int64_t ch, int begin, int t) {
    std::int64_t stride;
    const bf16* src = channel_src(a, ch, stride);
    const bf16* w   = channel_weight(a, ch);
    float acc       = 0.0f;
    for (int j = 0; j < a.kernel; ++j) {
        const int tau = t - (a.kernel - 1) + j;
        const float x = tau >= 0 ? __bfloat162float(src[static_cast<std::int64_t>(begin + tau) * stride])
                                 : __bfloat162float(conv[static_cast<std::int64_t>(a.kernel - 1 + tau) * a.channels + ch]);
        acc = fmaf(__bfloat162float(w[j]), x, acc);
    }
    return siluf(acc);
}

// Advances channel ch of a slot's conv window past a row of `len` tokens: window row j becomes the input at
// row-relative token len-(K-1)+j, from the row when that token is in it, else from the old window (row len+j).
// Reads every new value before writing, so it is in place.
__device__ __forceinline__ void advance_channel(const GdpArgs& a, bf16* conv, std::int64_t ch, int begin, int len) {
    std::int64_t stride;
    const bf16* src = channel_src(a, ch, stride);
    const int keep  = a.kernel - 1;
    bf16 values[kMaxKernel - 1];
#pragma unroll
    for (int j = 0; j < kMaxKernel - 1; ++j) {
        if (j < keep) {
            const int tau = len - keep + j;
            values[j]     = tau >= 0 ? src[static_cast<std::int64_t>(begin + tau) * stride]
                                     : conv[static_cast<std::int64_t>(len + j) * a.channels + ch];
        }
    }
#pragma unroll
    for (int j = 0; j < kMaxKernel - 1; ++j) {
        if (j < keep) { conv[static_cast<std::int64_t>(j) * a.channels + ch] = values[j]; }
    }
}

// Writes channel ch of the window a row's slot would hold after its first `len` tokens into `dst` ([K-1][C]),
// reading the old window `conv` (not yet advanced) and the row's inputs.
__device__ __forceinline__ void snapshot_channel(const GdpArgs& a, const bf16* conv, bf16* dst, std::int64_t ch, int begin,
                                                 int len) {
    std::int64_t stride;
    const bf16* src = channel_src(a, ch, stride);
    const int keep  = a.kernel - 1;
    for (int j = 0; j < keep; ++j) {
        const int tau = len - keep + j;
        dst[static_cast<std::int64_t>(j) * a.channels + ch] =
            tau >= 0 ? src[static_cast<std::int64_t>(begin + tau) * stride] : conv[static_cast<std::int64_t>(len + j) * a.channels + ch];
    }
}

// The columns of a row that get a snapshot: every one before its last, up to snap_columns.
__device__ __forceinline__ int snapshot_count(const GdpArgs& a, const RowInfo& row) {
    return a.snap_state == nullptr ? 0 : min(row.len - 1, a.snap_columns);
}

// Channel ch's snapshots of a row, before its window is advanced.
__device__ __forceinline__ void snapshot_windows(const GdpArgs& a, const bf16* conv, std::int64_t ch, const RowInfo& row) {
    const int count = snapshot_count(a, row);
    for (int t = 0; t < count; ++t) {
        bf16* dst = a.snap_conv + (static_cast<std::int64_t>(row.slot) * a.snap_columns + t) * (a.kernel - 1) * a.channels;
        snapshot_channel(a, conv, dst, ch, row.begin, t + 1);
    }
}

__device__ __forceinline__ void store_out(float* out, std::int64_t i, float v) { out[i] = v; }
__device__ __forceinline__ void store_out(bf16* out, std::int64_t i, float v) { out[i] = __float2bfloat16_rn(v); }

// ------------------------------------------------------------------------------------------- recurrent route

// Block (h, rb, row) owns rows [rb*ROWS, rb*ROWS + ROWS) of S_h for the row's slot: warp w the rows
// rb*ROWS + w*kRowsPerWarp + {0..3}, lane l the key columns l + 32 c (c < COLS = dk/32). FUSE_CONV (only when
// one block covers all dv rows of the head) advances the head's conv channels at the end, in place: no other
// block reads them.
template <int COLS, int WARPS, bool FUSE_CONV, class OutT>
__global__ void __launch_bounds__(WARPS * 32, 1) gdp_recurrent_kernel(GdpArgs a) {
    constexpr int kBlockThreads = WARPS * 32;
    constexpr int ROWS          = WARPS * kRowsPerWarp;
    __shared__ float qk[(1 + kMaxSteps) * COLS * 32]; // q | k_0 | ... | k_{n-1}, after silu, before l2norm
    __shared__ float vv[kMaxSteps * ROWS];
    __shared__ float inv[1 + kMaxSteps];
    __shared__ float beta[kMaxSteps];
    __shared__ float alpha;

    RowInfo row;
    if (!load_row(a, blockIdx.y, row) || row.len >= a.threshold) { return; }
    const int row_blocks = (a.dv + ROWS - 1) / ROWS;
    const int h          = blockIdx.x / row_blocks;
    const int rb         = blockIdx.x - h * row_blocks;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nqk  = (1 + a.n) * a.dk;
    bf16* conv     = a.conv_state + static_cast<std::int64_t>(row.slot) * (a.kernel - 1) * a.channels;

    float s[kRowsPerWarp][COLS];
    float* state_h = a.state + (static_cast<std::int64_t>(row.slot) * a.heads + h) * a.dv * a.dk;
#pragma unroll
    for (int w = 0; w < kRowsPerWarp; ++w) {
        const int r = rb * ROWS + warp * kRowsPerWarp + w;
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            s[w][c] = (r < a.dv && c * 32 < a.dk) ? state_h[static_cast<std::int64_t>(r) * a.dk + lane + 32 * c] : 0.0f;
        }
    }

    for (int t = 0; t < row.len; ++t) {
        const std::int64_t col = row.begin + t;
        // 1. The head's q and k channels and this block's v rows: conv + silu.
        for (int c = threadIdx.x; c < nqk; c += kBlockThreads) {
            const std::int64_t ch = c < a.dk ? static_cast<std::int64_t>(h) * a.dk + c
                                             : a.cq + static_cast<std::int64_t>(h) * a.n * a.dk + (c - a.dk);
            qk[c] = conv_silu(a, conv, ch, row.begin, t);
        }
        for (int idx = threadIdx.x; idx < a.n * ROWS; idx += kBlockThreads) {
            const int i = idx / ROWS, rr = idx - i * ROWS, r = rb * ROWS + rr;
            float u     = 0.0f;
            if (r < a.dv) {
                const std::int64_t ch = a.cq + a.ck + (static_cast<std::int64_t>(h) * a.n + i) * a.dv + r;
                u = conv_silu(a, conv, ch, row.begin, t);
            }
            vv[idx] = u;
        }
        if (threadIdx.x < a.n) {
            const std::int64_t r = static_cast<std::int64_t>(h) * a.n + threadIdx.x;
            beta[threadIdx.x]    = sigmoidf(__bfloat162float(a.beta[r + col * a.beta_stride]));
        } else if (threadIdx.x == 32) {
            alpha = expf(log_decay(a, h, col));
        }
        __syncthreads();

        // 2. l2norm scales of q and every k_i: warp w reduces vectors w, w + WARPS, ...
        for (int vec = warp; vec <= a.n; vec += WARPS) {
            float sum = 0.0f;
            for (int j = lane; j < a.dk; j += 32) {
                const float x = qk[vec * a.dk + j];
                sum           = fmaf(x, x, sum);
            }
            sum = warp_sum(sum);
            if (lane == 0) { inv[vec] = rsqrtf(sum + kL2Eps); }
        }
        __syncthreads();

        // 3. Decay, the n delta-rule updates and the readout, row by row (rows are independent).
        float qv[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) { qv[c] = c * 32 < a.dk ? qk[lane + 32 * c] * inv[0] : 0.0f; }
        const float decay = alpha;
#pragma unroll
        for (int w = 0; w < kRowsPerWarp; ++w) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) { s[w][c] *= decay; }
        }
        for (int i = 0; i < a.n; ++i) {
            float kv[COLS];
            const float ki_scale = inv[1 + i];
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                kv[c] = c * 32 < a.dk ? qk[(1 + i) * a.dk + lane + 32 * c] * ki_scale : 0.0f;
            }
            const float b = beta[i];
            float dot[kRowsPerWarp];
#pragma unroll
            for (int w = 0; w < kRowsPerWarp; ++w) {
                dot[w] = 0.0f;
#pragma unroll
                for (int c = 0; c < COLS; ++c) { dot[w] = fmaf(s[w][c], kv[c], dot[w]); }
            }
#pragma unroll
            for (int w = 0; w < kRowsPerWarp; ++w) { dot[w] = warp_sum(dot[w]); } // independent: interleaved
#pragma unroll
            for (int w = 0; w < kRowsPerWarp; ++w) {
                const float coef = b * (vv[i * ROWS + warp * kRowsPerWarp + w] - dot[w]);
#pragma unroll
                for (int c = 0; c < COLS; ++c) { s[w][c] = fmaf(coef, kv[c], s[w][c]); }
            }
        }
        OutT* out = static_cast<OutT*>(a.out) + col * a.heads * a.dv + static_cast<std::int64_t>(h) * a.dv;
        float dot[kRowsPerWarp];
#pragma unroll
        for (int w = 0; w < kRowsPerWarp; ++w) {
            dot[w] = 0.0f;
#pragma unroll
            for (int c = 0; c < COLS; ++c) { dot[w] = fmaf(s[w][c], qv[c], dot[w]); }
        }
#pragma unroll
        for (int w = 0; w < kRowsPerWarp; ++w) {
            const float d = warp_sum(dot[w]);
            const int r   = rb * ROWS + warp * kRowsPerWarp + w;
            if (lane == 0 && r < a.dv) { store_out(out, r, d * a.scale); }
        }
        if (t < snapshot_count(a, row)) {
            float* snap = a.snap_state + ((static_cast<std::int64_t>(row.slot) * a.snap_columns + t) * a.heads + h) * a.dv * a.dk;
#pragma unroll
            for (int w = 0; w < kRowsPerWarp; ++w) {
                const int r = rb * ROWS + warp * kRowsPerWarp + w;
                if (r >= a.dv) { continue; }
#pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    if (c * 32 < a.dk) { snap[static_cast<std::int64_t>(r) * a.dk + lane + 32 * c] = s[w][c]; }
                }
            }
        }
        __syncthreads(); // the next token overwrites qk, vv, inv, beta and alpha
    }

#pragma unroll
    for (int w = 0; w < kRowsPerWarp; ++w) {
        const int r = rb * ROWS + warp * kRowsPerWarp + w;
        if (r >= a.dv) { continue; }
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            if (c * 32 < a.dk) { state_h[static_cast<std::int64_t>(r) * a.dk + lane + 32 * c] = s[w][c]; }
        }
    }
    if constexpr (FUSE_CONV) {
        // Every read of the head's window happened before the last token's barrier.
        const int nv = a.n * a.dv;
        for (int c = threadIdx.x; c < nqk + nv; c += kBlockThreads) {
            std::int64_t ch;
            if (c < a.dk) {
                ch = static_cast<std::int64_t>(h) * a.dk + c;
            } else if (c < nqk) {
                ch = a.cq + static_cast<std::int64_t>(h) * a.n * a.dk + (c - a.dk);
            } else {
                ch = a.cq + a.ck + static_cast<std::int64_t>(h) * nv + (c - nqk);
            }
            snapshot_windows(a, conv, ch, row);
            advance_channel(a, conv, ch, row.begin, row.len);
        }
    }
}

// Advances the conv windows of the call's rows (grid: channel blocks x rows). skip_short: rows shorter than the
// threshold were advanced by the fused recurrent kernel.
__global__ void gdp_conv_advance_kernel(GdpArgs a, int skip_short) {
    const std::int64_t ch = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    RowInfo row;
    if (ch >= a.channels || !load_row(a, blockIdx.y, row) || (skip_short && row.len < a.threshold)) { return; }
    bf16* conv = a.conv_state + static_cast<std::int64_t>(row.slot) * (a.kernel - 1) * a.channels;
    snapshot_windows(a, conv, ch, row);
    advance_channel(a, conv, ch, row.begin, row.len);
}

// ------------------------------------------------------------------------------------------- chunked route

// Work item `item` of the chunked route: the long rows' superchunks in order (row by row, each row's superchunks in
// sequence), one item per prep + scan launch pair. Returns false when the call has fewer items.
__device__ __forceinline__ bool chunk_item(const GdpArgs& a, int item, RowInfo& info, int& superchunk) {
    const int span = a.super_chunks * kChunkTokens;
    for (int r = 0; r < a.rows; ++r) {
        if (load_row(a, r, info) && info.len >= a.threshold) {
            const int items = (info.len + span - 1) / span;
            if (item < items) {
                superchunk = item;
                return true;
            }
            item -= items;
        }
    }
    return false;
}

// A chunk record's layout (floats, offsets from the record start); every part starts 16-byte aligned.
struct RecordLayout {
    std::int64_t k, qhat, that, p, ut, e, glast, size;
};
__host__ __device__ inline RecordLayout record_layout(int dk, int dv, int n) {
    const std::int64_t C = static_cast<std::int64_t>(n) * kChunkTokens, Tc = kChunkTokens;
    auto up4             = [](std::int64_t x) { return (x + 3) / 4 * 4; };
    RecordLayout l{};
    l.k     = 0;
    l.qhat  = l.k + C * dk;
    l.that  = l.qhat + Tc * dk;
    l.p     = l.that + C * C;
    l.ut    = l.p + Tc * C;
    l.e     = l.ut + up4(C * dv);
    l.glast = l.e + up4(C);
    l.size  = up4(l.glast + 1);
    return l;
}

// Shared-memory floats of the prep kernel: region A (q | k rows, later T | b*v), region B (L), gates.
inline std::int64_t prep_smem_floats(int dk, int dv, int n) {
    const std::int64_t C = static_cast<std::int64_t>(n) * kChunkTokens, Tc = kChunkTokens, ldk = dk + 1, ldc = C + 1;
    const std::int64_t region_a = std::max((Tc + C) * ldk, C * ldc + C * dv);
    return region_a + C * ldc + 2 * Tc + C;
}

// Shared-memory floats of the scan kernel.
inline std::int64_t scan_smem_floats(int dk, int n) {
    const std::int64_t C = static_cast<std::int64_t>(n) * kChunkTokens, Tc = kChunkTokens, D = kScanCols;
    const std::int64_t staged = C * dk + Tc * dk + C * C + Tc * C; // k | qhat | that | p, as in the record
    return staged + C * D /*ut*/ + C /*e*/ + 4 /*glast*/ + dk * (D + 1) /*M0*/ + 2 * C * D /*X, U*/ + Tc * D /*Y*/;
}

// Block (chunk c of the item's superchunk, head h): the state-independent part of one chunk (see the file
// comment and tests/ops/nemochonk_gdp_chunked_emu.h, which this mirrors step for step).
__global__ void __launch_bounds__(kThreads) gdp_chunk_prep_kernel(GdpArgs a, int item) {
    extern __shared__ __align__(16) float smem[];
    RowInfo row;
    int superchunk;
    if (!chunk_item(a, item, row, superchunk)) { return; }
    const int chunk = superchunk * a.super_chunks + blockIdx.x;
    const int t0    = chunk * kChunkTokens;
    if (t0 >= row.len) { return; }
    const int h = blockIdx.y, dk = a.dk, dv = a.dv, n = a.n;
    const int Tc = kChunkTokens, C = n * Tc, ldk = dk + 1, ldc = C + 1;
    const int valid = min(Tc, row.len - t0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bf16* conv = a.conv_state + static_cast<std::int64_t>(row.slot) * (a.kernel - 1) * a.channels;

    float* qs  = smem;                // [Tc][ldk]
    float* ks  = qs + Tc * ldk;       // [C][ldk]
    float* Tm  = smem;                // [C][ldc]   (after the Gram: over qs/ks)
    float* bv  = smem + C * ldc;      // [C][dv]    b * v
    const int region_a = max((Tc + C) * ldk, C * ldc + C * dv);
    float* Lm  = smem + region_a;     // [C][ldc]
    float* gt  = Lm + C * ldc;        // [Tc] log decays
    float* gam = gt + Tc;             // [Tc] chunk-local cumulative log decay
    float* bs  = gam + Tc;            // [C]  b

    const RecordLayout lay = record_layout(dk, dv, n);
    float* rec = a.work + (static_cast<std::int64_t>(blockIdx.x) * a.heads + h) * lay.size;

    // 1. conv + silu of the chunk's q and k channels; padding tokens are 0.
    const int per_token = (1 + n) * dk;
    for (int e = threadIdx.x; e < Tc * per_token; e += kThreads) {
        const int tau = e / per_token, w = e - tau * per_token;
        float u = 0.0f;
        std::int64_t ch;
        if (w < dk) {
            ch = static_cast<std::int64_t>(h) * dk + w;
        } else {
            ch = a.cq + static_cast<std::int64_t>(h) * n * dk + (w - dk);
        }
        if (tau < valid) { u = conv_silu(a, conv, ch, row.begin, t0 + tau); }
        if (w < dk) {
            qs[tau * ldk + w] = u;
        } else {
            const int i = (w - dk) / dk, j = (w - dk) - i * dk;
            ks[(tau * n + i) * ldk + j] = u;
        }
    }
    // Gates. Padding tokens: g = 0, b = 0 (identity steps that emit nothing).
    if (threadIdx.x < Tc) {
        const int tau = threadIdx.x;
        gt[tau] = tau < valid ? fmaxf(log_decay(a, h, row.begin + t0 + tau), kMinLogDecay) : 0.0f;
    }
    if (threadIdx.x < C) {
        const int m = threadIdx.x, tau = m / n, i = m - tau * n;
        bs[m] = tau < valid ? sigmoidf(__bfloat162float(
                                  a.beta[static_cast<std::int64_t>(h) * n + i +
                                         static_cast<std::int64_t>(row.begin + t0 + tau) * a.beta_stride]))
                            : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float run = 0.0f;
        for (int tau = 0; tau < Tc; ++tau) {
            run += gt[tau];
            gam[tau] = run;
        }
    }

    // 2. l2norm of the Tc q rows and C k rows (warp per row); the normed keys go to the record.
    for (int r = warp; r < Tc + C; r += kWarps) {
        float* x  = r < Tc ? qs + r * ldk : ks + (r - Tc) * ldk;
        float sum = 0.0f;
        for (int j = lane; j < dk; j += 32) { sum = fmaf(x[j], x[j], sum); }
        const float s = rsqrtf(warp_sum(sum) + kL2Eps);
        for (int j = lane; j < dk; j += 32) {
            x[j] *= s;
            if (r >= Tc) { rec[lay.k + static_cast<std::int64_t>(r - Tc) * dk + j] = x[j]; }
        }
    }
    __syncthreads();

    // 3. L (strictly lower), P (masked, scaled), Qhat, e and glast.
    for (int o = threadIdx.x; o < C * C; o += kThreads) {
        const int m = o / C, l = o - m * C;
        if (l < m) {
            const float* x = ks + m * ldk;
            const float* y = ks + l * ldk;
            float acc      = 0.0f;
            for (int j = 0; j < dk; ++j) { acc = fmaf(x[j], y[j], acc); }
            Lm[m * ldc + l] = bs[m] * expf(gam[m / n] - gam[l / n]) * acc;
        }
    }
    for (int o = threadIdx.x; o < Tc * C; o += kThreads) {
        const int tau = o / C, m = o - tau * C;
        float v = 0.0f;
        if (m <= tau * n + n - 1) {
            const float* x = qs + tau * ldk;
            const float* y = ks + m * ldk;
            float acc      = 0.0f;
            for (int j = 0; j < dk; ++j) { acc = fmaf(x[j], y[j], acc); }
            v = a.scale * expf(gam[tau] - gam[m / n]) * acc;
        }
        rec[lay.p + o] = v;
    }
    for (int o = threadIdx.x; o < Tc * dk; o += kThreads) {
        const int tau = o / dk, j = o - tau * dk;
        rec[lay.qhat + o] = a.scale * expf(gam[tau]) * qs[tau * ldk + j];
    }
    const float glast = gam[Tc - 1];
    for (int m = threadIdx.x; m < C; m += kThreads) { rec[lay.e + m] = expf(glast - gam[m / n]); }
    if (threadIdx.x == 0) { rec[lay.glast] = expf(glast); }
    __syncthreads(); // qs and ks are dead: region A becomes T | b*v

    // 4. b * (conv + silu of the chunk's v channels), and T = (I + L)^-1 by columns (thread l solves
    //    (I + L) x = e_l by forward substitution; it reads only L and the entries of its own column).
    const int nv = n * dv;
    for (int e = threadIdx.x; e < Tc * nv; e += kThreads) {
        const int tau = e / nv, w = e - tau * nv, i = w / dv, r = w - i * dv;
        float u = 0.0f;
        if (tau < valid) {
            u = bs[tau * n + i] * conv_silu(a, conv, a.cq + a.ck + static_cast<std::int64_t>(h) * nv + w, row.begin,
                                            t0 + tau);
        }
        bv[(tau * n + i) * dv + r] = u;
    }
    for (int l = threadIdx.x; l < C; l += kThreads) {
        Tm[l * ldc + l] = 1.0f;
        for (int m = l + 1; m < C; ++m) {
            float acc = 0.0f;
            for (int p = l; p < m; ++p) { acc = fmaf(Lm[m * ldc + p], Tm[p * ldc + l], acc); }
            Tm[m * ldc + l] = -acc;
        }
    }
    __syncthreads();

    // 5. That = T diag(b G) and Ut = T (b*v).
    for (int o = threadIdx.x; o < C * C; o += kThreads) {
        const int m = o / C, l = o - m * C;
        rec[lay.that + o] = l <= m ? Tm[m * ldc + l] * (bs[l] * expf(gam[l / n])) : 0.0f;
    }
    for (int o = threadIdx.x; o < C * dv; o += kThreads) {
        const int m = o / dv, r = o - m * dv;
        float acc = 0.0f;
        for (int l = 0; l <= m; ++l) { acc = fmaf(Tm[m * ldc + l], bv[l * dv + r], acc); }
        rec[lay.ut + o] = acc;
    }
}

// Block (value-column block cb, head h): walks the item's chunks (one superchunk of one long row) in order, carrying
// columns [cb*32, cb*32 + 32) of M0 = S_h^T (FP32, in shared memory), and writes their outputs. The next chunk's
// record is prefetched into registers while the current one is computed.
template <class OutT>
__global__ void __launch_bounds__(kThreads) gdp_chunk_scan_kernel(GdpArgs a, int item) {
    extern __shared__ __align__(16) float smem[];
    RowInfo row;
    int superchunk;
    if (!chunk_item(a, item, row, superchunk)) { return; }
    const int first  = superchunk * a.super_chunks;
    const int chunks = min(a.super_chunks, (row.len + kChunkTokens - 1) / kChunkTokens - first);
    if (chunks <= 0) { return; }
    const int h = blockIdx.y, dk = a.dk, dv = a.dv, n = a.n;
    const int Tc = kChunkTokens, C = n * Tc, D = kScanCols, ldm = D + 1;
    const int c0 = blockIdx.x * D;
    const int cl = threadIdx.x & (D - 1);   // this thread's value column
    const int rg = threadIdx.x / D;         // its row group (kThreads / D = 8 groups)
    constexpr int kGroups = kThreads / kScanCols;

    const RecordLayout lay = record_layout(dk, dv, n);
    const std::int64_t staged = lay.ut; // k | qhat | that | p are contiguous at the record start
    float* Ks  = smem;                  // [C][dk]
    float* Qh  = Ks + C * dk;           // [Tc][dk]
    float* Th  = Qh + Tc * dk;          // [C][C]
    float* Pm  = Th + C * C;            // [Tc][C]
    float* Ut  = smem + staged;         // [C][D]
    float* Ev  = Ut + C * D;            // [C]
    float* Gl  = Ev + C;                // [1] (+3 pad)
    float* M0  = Gl + 4;                // [dk][ldm]
    float* X   = M0 + dk * ldm;         // [C][D]
    float* U   = X + C * D;             // [C][D]
    float* Y   = U + C * D;             // [Tc][D]

    const float* recs = a.work + static_cast<std::int64_t>(h) * lay.size;
    const std::int64_t rec_stride = static_cast<std::int64_t>(a.heads) * lay.size; // next chunk, same head
    const int staged4 = static_cast<int>(staged / 4);

    float4 pf[kScanPrefetch];
    float pf_ut[(64 * kScanCols + kThreads - 1) / kThreads]; // C*D / threads, C <= 64
    float pf_e = 0.0f, pf_g = 0.0f;
    auto prefetch = [&](int c) {
        const float* rec   = recs + c * rec_stride;
        const float4* rec4 = reinterpret_cast<const float4*>(rec);
#pragma unroll
        for (int i = 0; i < kScanPrefetch; ++i) {
            const int idx = threadIdx.x + i * kThreads;
            if (idx < staged4) { pf[i] = rec4[idx]; }
        }
#pragma unroll
        for (int i = 0; i < (64 * kScanCols + kThreads - 1) / kThreads; ++i) {
            const int idx = threadIdx.x + i * kThreads;
            if (idx < C * D) {
                const int m = idx / D, col = c0 + idx - m * D;
                pf_ut[i]    = col < dv ? rec[lay.ut + static_cast<std::int64_t>(m) * dv + col] : 0.0f;
            }
        }
        if (threadIdx.x < C) { pf_e = rec[lay.e + threadIdx.x]; }
        if (threadIdx.x == 0) { pf_g = rec[lay.glast]; }
    };
    auto commit = [&](int c) {
        float4* s4 = reinterpret_cast<float4*>(smem);
#pragma unroll
        for (int i = 0; i < kScanPrefetch; ++i) {
            const int idx = threadIdx.x + i * kThreads;
            if (idx < staged4) { s4[idx] = pf[i]; }
        }
        // Records larger than the prefetch: the rest straight from global.
        const float4* rec4 = reinterpret_cast<const float4*>(recs + c * rec_stride);
        for (int idx = threadIdx.x + kScanPrefetch * kThreads; idx < staged4; idx += kThreads) { s4[idx] = rec4[idx]; }
#pragma unroll
        for (int i = 0; i < (64 * kScanCols + kThreads - 1) / kThreads; ++i) {
            const int idx = threadIdx.x + i * kThreads;
            if (idx < C * D) { Ut[idx] = pf_ut[i]; }
        }
        if (threadIdx.x < C) { Ev[threadIdx.x] = pf_e; }
        if (threadIdx.x == 0) { Gl[0] = pf_g; }
    };

    prefetch(0);
    float* state_h = a.state + (static_cast<std::int64_t>(row.slot) * a.heads + h) * dv * dk;
    for (int idx = threadIdx.x; idx < D * dk; idx += kThreads) {
        const int c = idx / dk, j = idx - c * dk;
        M0[j * ldm + c] = c0 + c < dv ? state_h[static_cast<std::int64_t>(c0 + c) * dk + j] : 0.0f;
    }

    OutT* out = static_cast<OutT*>(a.out);
    for (int c = 0; c < chunks; ++c) {
        __syncthreads(); // the previous chunk is done with the staged record, X, U and Y
        commit(c);
        __syncthreads();
        if (c + 1 < chunks) { prefetch(c + 1); }

        // X = K M0 [C][D], Y = Qhat M0 [Tc][D].
        for (int m = rg; m < C; m += kGroups) {
            const float* kr = Ks + m * dk;
            float acc       = 0.0f;
            for (int j = 0; j < dk; ++j) { acc = fmaf(kr[j], M0[j * ldm + cl], acc); }
            X[m * D + cl] = acc;
        }
        for (int tau = rg; tau < Tc; tau += kGroups) {
            const float* qr = Qh + tau * dk;
            float acc       = 0.0f;
            for (int j = 0; j < dk; ++j) { acc = fmaf(qr[j], M0[j * ldm + cl], acc); }
            Y[tau * D + cl] = acc;
        }
        __syncthreads();
        // U = Ut - That X.
        for (int m = rg; m < C; m += kGroups) {
            float acc = Ut[m * D + cl];
            for (int l = 0; l <= m; ++l) { acc = fmaf(-Th[m * C + l], X[l * D + cl], acc); }
            U[m * D + cl] = acc;
        }
        __syncthreads();
        // O = Y + P U for the chunk's real tokens; M0 <- glast M0 + K^T diag(e) U (each thread its own entries).
        const int t0    = (first + c) * Tc;
        const int valid = min(Tc, row.len - t0);
        for (int tau = rg; tau < valid; tau += kGroups) {
            float acc   = Y[tau * D + cl];
            const int j = tau * n + n - 1;
            for (int m = 0; m <= j; ++m) { acc = fmaf(Pm[tau * C + m], U[m * D + cl], acc); }
            if (c0 + cl < dv) {
                store_out(out, static_cast<std::int64_t>(row.begin + t0 + tau) * a.heads * dv +
                                   static_cast<std::int64_t>(h) * dv + c0 + cl,
                          acc);
            }
        }
        const float g = Gl[0];
        for (int j = rg; j < dk; j += kGroups) {
            float acc = g * M0[j * ldm + cl];
            for (int m = 0; m < C; ++m) { acc = fmaf(Ks[m * dk + j], Ev[m] * U[m * D + cl], acc); }
            M0[j * ldm + cl] = acc;
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < D * dk; idx += kThreads) {
        const int c = idx / dk, j = idx - c * dk;
        if (c0 + c < dv) { state_h[static_cast<std::int64_t>(c0 + c) * dk + j] = M0[j * ldm + c]; }
    }
}

template <class OutT>
__global__ void __launch_bounds__(kThreads) gated_norm_kernel(const OutT* o, const bf16* __restrict__ gate,
                                                              std::int64_t gate_stride, const bf16* __restrict__ weight,
                                                              bf16* out, int heads, int dv, std::int64_t tokens,
                                                              float eps) {
    const std::int64_t item = blockIdx.x * static_cast<std::int64_t>(kWarps) + (threadIdx.x >> 5);
    if (item >= heads * tokens) { return; }
    const int lane       = threadIdx.x & 31;
    const std::int64_t t = item / heads;
    const int h          = static_cast<int>(item - t * heads);
    const std::int64_t base = t * heads * static_cast<std::int64_t>(dv) + static_cast<std::int64_t>(h) * dv;
    const bf16* g           = gate + t * gate_stride + static_cast<std::int64_t>(h) * dv;
    auto load_o = [&](int r) -> float {
        if constexpr (sizeof(OutT) == 4) {
            return o[base + r];
        } else {
            return __bfloat162float(o[base + r]);
        }
    };
    float sum = 0.0f;
    for (int r = lane; r < dv; r += 32) {
        const float y = load_o(r) * siluf(__bfloat162float(g[r]));
        sum           = fmaf(y, y, sum);
    }
    const float scale = rsqrtf(warp_sum(sum) / static_cast<float>(dv) + eps);
    for (int r = lane; r < dv; r += 32) {
        const float y = load_o(r) * siluf(__bfloat162float(g[r]));
        out[base + r] = __float2bfloat16_rn(y * scale * __bfloat162float(weight[static_cast<std::int64_t>(h) * dv + r]));
    }
}

void require(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

// [first, last) bytes a tensor's elements can touch (strided views included).
struct Span {
    std::uintptr_t first, last;
};
Span span_of(const Tensor& t) {
    std::int64_t extent = static_cast<std::int64_t>(dtype_size(t.dtype));
    for (int i = 0; i < 4; ++i) { extent += static_cast<std::int64_t>(t.ne[i] - 1) * t.nb[i]; }
    const auto first = reinterpret_cast<std::uintptr_t>(t.data);
    return {first, first + static_cast<std::uintptr_t>(extent)};
}
bool overlaps(const Tensor& a, const Tensor& b) {
    const Span x = span_of(a), y = span_of(b);
    return x.first < y.last && y.first < x.last;
}

// A BF16 [rows, T] activation: contiguous rows of `rows` values, tokens nb[1] apart.
void check_rows(const Tensor& t, std::int64_t rows, int tokens, const char* op, const char* name) {
    const std::string n(name);
    require(t.dtype == DType::BF16, op, n + " must be BF16");
    require(t.ne[0] == rows && t.ne[1] == tokens && t.ne[2] == 1 && t.ne[3] == 1, op,
            n + " must be [" + std::to_string(rows) + ", T]");
    require(t.data != nullptr, op, n + " data must be non-null");
    require(t.nb[0] == 2 && t.nb[1] % 2 == 0 && t.nb[1] >= rows * 2, op,
            n + " rows must be contiguous with a row stride of at least the row");
}

void check_vector(const Tensor& t, std::int64_t count, DType dtype, const char* op, const char* name) {
    require(t.dtype == dtype && t.numel() == count && t.is_contiguous() && t.data != nullptr, op,
            std::string(name) + " must be contiguous " +
                (dtype == DType::BF16 ? "BF16" : dtype == DType::FP32 ? "FP32" : "I32") + " with " +
                std::to_string(count) + " values");
}

void check_dims(const NemochonkGdpDims& d, const char* op) {
    require(d.heads >= 1, op, "heads must be positive");
    require(d.key_dim >= 32 && d.key_dim <= kMaxKeyDim && d.key_dim % 32 == 0, op,
            "key_dim must be a multiple of 32 in [32, 256]");
    require(d.value_dim >= 1 && d.value_dim <= kMaxValueDim, op, "value_dim must be in [1, 1024]");
    require(d.householder >= 1 && d.householder <= kMaxSteps, op, "householder must be in [1, 4]");
    require(d.conv_kernel >= 2 && d.conv_kernel <= kMaxKernel, op, "conv_kernel must be in [2, 8]");
    require(!std::isnan(d.decay_lower_bound) && d.decay_lower_bound <= 0.0f, op,
            "decay_lower_bound must be -inf or a finite non-positive value");
}


// ------------------------------------------------------------------------------------------- host

int sm_count() {
    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    static int cached[64] = {};
    if (device >= 0 && device < 64 && cached[device] > 0) { return cached[device]; }
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    if (device >= 0 && device < 64) { cached[device] = sms; }
    return sms;
}

bool chunk_supported(const NemochonkGdpDims& d) {
    return prep_smem_floats(d.key_dim, d.value_dim, d.householder) * 4 <= kMaxDynamicSmem &&
           scan_smem_floats(d.key_dim, d.householder) * 4 <= kMaxDynamicSmem;
}

// The chunked route's launch plan for a call; a pure function of host values (graph-safe).
struct ChunkPlan {
    bool on           = false;
    int super_chunks  = 0; // chunk records in the workspace (per head)
    int launches      = 0; // prep + scan pairs: an upper bound of the call's (long row, superchunk) items
    std::size_t bytes = 0;
};
ChunkPlan chunk_plan(const NemochonkGdpDims& d, std::int64_t T, std::int64_t B, std::int64_t max_len) {
    ChunkPlan p;
    if (!chunk_supported(d) || max_len < kChunkThreshold || T < kChunkThreshold) { return p; }
    const std::int64_t chunks = (max_len + kChunkTokens - 1) / kChunkTokens;
    p.on           = true;
    p.super_chunks = static_cast<int>(std::min<std::int64_t>(kSuperChunk, chunks));
    // Items: sum over long rows of ceil(len / span), with every len in [threshold, max_len] and their sum <= T.
    const std::int64_t span      = static_cast<std::int64_t>(p.super_chunks) * kChunkTokens;
    const std::int64_t long_rows = std::min<std::int64_t>(B, T / kChunkThreshold);
    const std::int64_t per_row   = (max_len + span - 1) / span;
    p.launches = static_cast<int>(std::min<std::int64_t>(long_rows * per_row, T / span + long_rows));
    const RecordLayout lay = record_layout(d.key_dim, d.value_dim, d.householder);
    p.bytes = static_cast<std::size_t>(p.super_chunks) * d.heads * lay.size * sizeof(float);
    return p;
}

template <class OutT>
void launch_recurrent(const GdpArgs& a, int cols, bool big, bool fuse, unsigned blocks_per_row_big,
                      unsigned blocks_per_row_small, cudaStream_t stream) {
    const dim3 grid_big(blocks_per_row_big, static_cast<unsigned>(a.rows));
    const dim3 grid_small(blocks_per_row_small, static_cast<unsigned>(a.rows));
#define NINFER_GDP_REC(COLS)                                                                                     \
    if (big) {                                                                                                   \
        if (fuse) {                                                                                              \
            gdp_recurrent_kernel<COLS, 16, true, OutT><<<grid_big, 16 * 32, 0, stream>>>(a);                     \
        } else {                                                                                                 \
            gdp_recurrent_kernel<COLS, 16, false, OutT><<<grid_big, 16 * 32, 0, stream>>>(a);                    \
        }                                                                                                        \
    } else {                                                                                                     \
        if (fuse) {                                                                                              \
            gdp_recurrent_kernel<COLS, 4, true, OutT><<<grid_small, 4 * 32, 0, stream>>>(a);                     \
        } else {                                                                                                 \
            gdp_recurrent_kernel<COLS, 4, false, OutT><<<grid_small, 4 * 32, 0, stream>>>(a);                    \
        }                                                                                                        \
    }
    if (cols <= 4) {
        NINFER_GDP_REC(4)
    } else {
        NINFER_GDP_REC(8)
    }
#undef NINFER_GDP_REC
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

long long nemochonk_gdp_conv_channels(const NemochonkGdpDims& d) {
    const long long h = d.heads, n = d.householder;
    return h * d.key_dim + h * n * d.key_dim + h * n * d.value_dim;
}

std::int32_t nemochonk_gdp_chunk_threshold() { return kChunkThreshold; }

std::size_t nemochonk_gdp_workspace_bytes(const NemochonkGdpDims& dims, std::int32_t T, std::int32_t B,
                                          std::int32_t max_len) {
    check_dims(dims, "nemochonk_gdp_workspace_bytes");
    return chunk_plan(dims, T, B, max_len).bytes;
}

void nemochonk_gdp(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in, const Tensor& q_conv,
                   const Tensor& k_conv, const Tensor& v_conv, const Tensor& decay_in, const Tensor& beta_in,
                   const Tensor& A_log, const Tensor& dt_bias, const NemochonkGdpDims& dims, const Tensor& row_begin,
                   const Tensor& row_slot, std::int32_t max_len, Tensor& conv_states, Tensor& states, Tensor& out,
                   Tensor& workspace, cudaStream_t stream, const NemochonkGdpSnapshots* snapshots) {
    constexpr const char* op = "nemochonk_gdp";
    check_dims(dims, op);
    const std::int64_t H = dims.heads, dk = dims.key_dim, dv = dims.value_dim, n = dims.householder,
                       K = dims.conv_kernel;
    const std::int64_t cq = H * dk, ck = H * n * dk, cv = H * n * dv, channels = cq + ck + cv;
    require(q_in.ne[1] >= 1, op, "T must be positive");
    const int tokens = q_in.ne[1];

    check_rows(q_in, cq, tokens, op, "q_in");
    check_rows(k_in, ck, tokens, op, "k_in");
    check_rows(v_in, cv, tokens, op, "v_in");
    check_rows(decay_in, H, tokens, op, "decay_in");
    check_rows(beta_in, H * n, tokens, op, "beta_in");
    struct ConvWeight {
        const Tensor* w;
        std::int64_t rows;
        const char* name;
    };
    for (const ConvWeight& c : {ConvWeight{&q_conv, cq, "q_conv"}, ConvWeight{&k_conv, ck, "k_conv"},
                                ConvWeight{&v_conv, cv, "v_conv"}}) {
        require(c.w->ne[0] == K && c.w->ne[1] == c.rows && c.w->ne[2] == 1 && c.w->ne[3] == 1, op,
                std::string(c.name) + " must be [K, " + std::to_string(c.rows) + "] (the checkpoint's [rows, K])");
        check_vector(*c.w, K * c.rows, DType::BF16, op, c.name);
    }
    check_vector(A_log, H, DType::BF16, op, "A_log");
    check_vector(dt_bias, H, DType::BF16, op, "dt_bias");

    require(row_slot.ne[0] >= 1 && row_slot.ne[1] == 1 && row_slot.ne[2] == 1 && row_slot.ne[3] == 1, op,
            "row_slot must be [B] with B >= 1");
    const std::int64_t B = row_slot.ne[0];
    require(B <= 65535, op, "B must be at most 65535");
    check_vector(row_slot, B, DType::I32, op, "row_slot");
    require(row_begin.ne[0] == B + 1, op, "row_begin must be [B+1]");
    check_vector(row_begin, B + 1, DType::I32, op, "row_begin");
    require(max_len >= 1 && max_len <= tokens, op, "max_len must be in [1, T]");

    require(conv_states.ne[0] == channels && conv_states.ne[1] == K - 1 && conv_states.ne[2] >= 1 &&
                conv_states.ne[3] == 1,
            op, "conv_states must be [C, K-1, slots] with C = " + std::to_string(channels));
    const std::int64_t slots = conv_states.ne[2];
    check_vector(conv_states, channels * (K - 1) * slots, DType::BF16, op, "conv_states");
    require(states.ne[0] == dk && states.ne[1] == dv && states.ne[2] == H && states.ne[3] == slots, op,
            "states must be [dk, dv, H, slots] with the slots of conv_states");
    check_vector(states, dk * dv * H * slots, DType::FP32, op, "states");
    require(out.dtype == DType::BF16 || out.dtype == DType::FP32, op, "out must be BF16 or FP32");
    require(out.ne[0] == H * dv && out.ne[1] == tokens && out.ne[2] == 1 && out.ne[3] == 1 && out.is_contiguous() &&
                out.data != nullptr,
            op, "out must be contiguous [H*dv, T]");

    const ChunkPlan plan = chunk_plan(dims, tokens, B, max_len);
    if (plan.bytes > 0) {
        require(workspace.data != nullptr && workspace.is_contiguous() && workspace.bytes() >= plan.bytes, op,
                "workspace must be contiguous with at least nemochonk_gdp_workspace_bytes() bytes");
        require(reinterpret_cast<std::uintptr_t>(workspace.data) % 16 == 0, op, "workspace must be 16-byte aligned");
    }
    const Tensor* inputs[] = {&q_in,   &k_in,    &v_in,      &q_conv,    &k_conv,  &v_conv,
                              &decay_in, &beta_in, &A_log, &dt_bias, &row_begin, &row_slot};
    for (const Tensor* written : {&conv_states, &states, &out}) {
        for (const Tensor* other : inputs) { require(!overlaps(*written, *other), op, "a state or out overlaps an input"); }
    }
    require(!overlaps(conv_states, states) && !overlaps(conv_states, out) && !overlaps(states, out), op,
            "conv_states, states and out must not overlap");
    if (plan.bytes > 0) {
        for (const Tensor* other : inputs) { require(!overlaps(workspace, *other), op, "workspace overlaps an input"); }
        for (const Tensor* other : {&conv_states, &states, &out}) {
            require(!overlaps(workspace, *other), op, "workspace overlaps a state or out");
        }
    }

    if (snapshots != nullptr) {
        const Tensor& sc = snapshots->conv;
        const Tensor& ss = snapshots->states;
        const std::int64_t columns = sc.ne[2];
        require(columns >= 1 && columns < kChunkThreshold - 1, op, "snapshots must have 1 to 30 columns");
        require(sc.ne[0] == channels && sc.ne[1] == K - 1 && sc.ne[3] == slots, op,
                "snapshots.conv must be [C, K-1, columns, slots] with the slots of conv_states");
        check_vector(sc, channels * (K - 1) * columns * slots, DType::BF16, op, "snapshots.conv");
        require(ss.ne[0] == dk * dv && ss.ne[1] == H && ss.ne[2] == columns && ss.ne[3] == slots, op,
                "snapshots.states must be [dk*dv, H, columns, slots] with the columns of snapshots.conv");
        check_vector(ss, dk * dv * H * columns * slots, DType::FP32, op, "snapshots.states");
        // Only the recurrent route writes snapshots: every row must take it.
        require(max_len <= columns + 1, op, "with snapshots no row may be longer than their columns + 1");
        for (const Tensor* other : std::initializer_list<const Tensor*>{&conv_states, &states, &out, &sc}) {
            require(!overlaps(ss, *other), op, "snapshots overlap");
        }
        for (const Tensor* other : std::initializer_list<const Tensor*>{&conv_states, &states, &out}) {
            require(!overlaps(sc, *other), op, "snapshots overlap");
        }
        for (const Tensor* other : std::initializer_list<const Tensor*>{&q_in, &k_in, &v_in, &q_conv, &k_conv, &v_conv, &decay_in, &beta_in, &A_log, &dt_bias,
                                    &row_begin, &row_slot}) {
            require(!overlaps(sc, *other) && !overlaps(ss, *other), op, "snapshots overlap an input");
        }
    }

    GdpArgs a{};
    if (snapshots != nullptr) {
        a.snap_conv    = static_cast<bf16*>(snapshots->conv.data);
        a.snap_state   = static_cast<float*>(snapshots->states.data);
        a.snap_columns = snapshots->conv.ne[2];
    }
    a.q = static_cast<const bf16*>(q_in.data), a.q_stride = q_in.nb[1] / 2;
    a.k = static_cast<const bf16*>(k_in.data), a.k_stride = k_in.nb[1] / 2;
    a.v = static_cast<const bf16*>(v_in.data), a.v_stride = v_in.nb[1] / 2;
    a.wq = static_cast<const bf16*>(q_conv.data);
    a.wk = static_cast<const bf16*>(k_conv.data);
    a.wv = static_cast<const bf16*>(v_conv.data);
    a.decay = static_cast<const bf16*>(decay_in.data), a.decay_stride = decay_in.nb[1] / 2;
    a.beta = static_cast<const bf16*>(beta_in.data), a.beta_stride = beta_in.nb[1] / 2;
    a.a_log      = static_cast<const bf16*>(A_log.data);
    a.dt_bias    = static_cast<const bf16*>(dt_bias.data);
    a.row_begin  = static_cast<const std::int32_t*>(row_begin.data);
    a.row_slot   = static_cast<const std::int32_t*>(row_slot.data);
    a.conv_state = static_cast<bf16*>(conv_states.data);
    a.state      = static_cast<float*>(states.data);
    a.out        = out.data;
    a.work       = plan.bytes > 0 ? static_cast<float*>(workspace.data) : nullptr;
    a.heads = dims.heads, a.dk = dims.key_dim, a.dv = dims.value_dim, a.n = dims.householder;
    a.kernel = dims.conv_kernel, a.tokens = tokens, a.rows = static_cast<int>(B), a.slots = static_cast<int>(slots);
    a.threshold    = plan.on ? kChunkThreshold : INT_MAX;
    a.max_len      = max_len;
    a.super_chunks = plan.super_chunks;
    a.channels = channels, a.cq = cq, a.ck = ck;
    a.decay_floor = dims.decay_lower_bound;
    a.scale       = 1.0f / std::sqrt(static_cast<float>(dk));

    // Recurrent rows. The whole-head shape (16 warps, 64 rows) when the call has enough (head, row) blocks to
    // fill the GPU; else 4 warps x 16 rows, 4x the blocks. One block per head fuses the conv advance.
    const std::int64_t big_blocks   = H * ((dv + 63) / 64);
    const std::int64_t small_blocks = H * ((dv + 15) / 16);
    require(small_blocks <= 0x7fffffff, op, "too many heads");
    const bool big  = big_blocks * B >= sm_count();
    const bool fuse = big ? dv <= 64 : dv <= 16;
    if (out.dtype == DType::FP32) {
        launch_recurrent<float>(a, dims.key_dim / 32, big, fuse, static_cast<unsigned>(big_blocks),
                                static_cast<unsigned>(small_blocks), stream);
    } else {
        launch_recurrent<bf16>(a, dims.key_dim / 32, big, fuse, static_cast<unsigned>(big_blocks),
                               static_cast<unsigned>(small_blocks), stream);
    }

    // Chunked rows.
    if (plan.on) {
        const auto prep_bytes = static_cast<int>(prep_smem_floats(a.dk, a.dv, a.n) * 4);
        const auto scan_bytes = static_cast<int>(scan_smem_floats(a.dk, a.n) * 4);
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(gdp_chunk_prep_kernel),
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, prep_bytes));
        const void* scan = out.dtype == DType::FP32 ? reinterpret_cast<const void*>(gdp_chunk_scan_kernel<float>)
                                                    : reinterpret_cast<const void*>(gdp_chunk_scan_kernel<bf16>);
        CUDA_CHECK(cudaFuncSetAttribute(scan, cudaFuncAttributeMaxDynamicSharedMemorySize, scan_bytes));
        const dim3 prep_grid(static_cast<unsigned>(plan.super_chunks), static_cast<unsigned>(H));
        const dim3 scan_grid(static_cast<unsigned>((dv + kScanCols - 1) / kScanCols), static_cast<unsigned>(H));
        for (int s = 0; s < plan.launches; ++s) {
            gdp_chunk_prep_kernel<<<prep_grid, kThreads, prep_bytes, stream>>>(a, s);
            CUDA_CHECK(cudaGetLastError());
            if (out.dtype == DType::FP32) {
                gdp_chunk_scan_kernel<float><<<scan_grid, kThreads, scan_bytes, stream>>>(a, s);
            } else {
                gdp_chunk_scan_kernel<bf16><<<scan_grid, kThreads, scan_bytes, stream>>>(a, s);
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }

    // Conv windows of the rows the recurrent kernel did not advance (all reads of them are done).
    if (!fuse || plan.on) {
        const dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads), static_cast<unsigned>(B));
        gdp_conv_advance_kernel<<<grid, kThreads, 0, stream>>>(a, fuse ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
    }
}

void nemochonk_gdp_gated_norm(const Tensor& o, const Tensor& gate, const Tensor& weight, int heads, float eps,
                              Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_gdp_gated_norm";
    require(heads >= 1, op, "heads must be positive");
    require(o.ne[0] % heads == 0, op, "o rows must be a multiple of heads");
    const std::int64_t width = o.ne[0], dv = width / heads;
    require(dv >= 1 && dv <= kMaxValueDim, op, "the head width dv must be in [1, 1024]");
    require(o.ne[1] >= 1 && o.ne[2] == 1 && o.ne[3] == 1, op, "o must be [H*dv, T]");
    const int tokens = o.ne[1];
    require((o.dtype == DType::BF16 || o.dtype == DType::FP32) && o.is_contiguous() && o.data != nullptr, op,
            "o must be contiguous BF16 or FP32");
    check_rows(gate, width, tokens, op, "gate");
    check_vector(weight, width, DType::BF16, op, "weight");
    require(out.dtype == DType::BF16 && out.is_contiguous() && out.data != nullptr && out.ne[0] == width &&
                out.ne[1] == tokens && out.ne[2] == 1 && out.ne[3] == 1,
            op, "out must be contiguous BF16 [H*dv, T]");
    require(std::isfinite(eps) && eps > 0.0f, op, "eps must be positive and finite");
    require(!overlaps(out, gate) && !overlaps(out, weight), op, "out must not overlap gate or weight");
    require(out.data == o.data ? o.dtype == DType::BF16 : !overlaps(out, o), op,
            "out may be o itself (BF16 o) but must not partially overlap it");
    const std::int64_t items = static_cast<std::int64_t>(heads) * tokens;
    const auto grid          = static_cast<unsigned>((items + kWarps - 1) / kWarps);
    const auto* g            = static_cast<const bf16*>(gate.data);
    const auto* w            = static_cast<const bf16*>(weight.data);
    auto* y                  = static_cast<bf16*>(out.data);
    if (o.dtype == DType::FP32) {
        gated_norm_kernel<float><<<grid, kThreads, 0, stream>>>(static_cast<const float*>(o.data), g, gate.nb[1] / 2, w,
                                                                y, heads, static_cast<int>(dv), tokens, eps);
    } else {
        gated_norm_kernel<bf16><<<grid, kThreads, 0, stream>>>(static_cast<const bf16*>(o.data), g, gate.nb[1] / 2, w,
                                                               y, heads, static_cast<int>(dv), tokens, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void nemochonk_gdp_zero_slot(Tensor& conv_states, Tensor& states, std::int32_t slot, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_gdp_zero_slot";
    require(conv_states.dtype == DType::BF16 && conv_states.is_contiguous() && conv_states.data != nullptr &&
                conv_states.ne[3] == 1,
            op, "conv_states must be contiguous BF16 [C, K-1, slots]");
    require(states.dtype == DType::FP32 && states.is_contiguous() && states.data != nullptr, op,
            "states must be contiguous FP32 [dk, dv, H, slots]");
    require(states.ne[3] == conv_states.ne[2], op, "conv_states and states must have the same slots");
    require(slot >= 0 && slot < conv_states.ne[2], op, "slot out of range");
    const std::size_t conv_slot  = static_cast<std::size_t>(conv_states.nb[2]);
    const std::size_t state_slot = static_cast<std::size_t>(states.nb[3]);
    CUDA_CHECK(cudaMemsetAsync(static_cast<char*>(conv_states.data) + conv_slot * slot, 0, conv_slot, stream));
    CUDA_CHECK(cudaMemsetAsync(static_cast<char*>(states.data) + state_slot * slot, 0, state_slot, stream));
}

void nemochonk_gdp_restore_column(const NemochonkGdpSnapshots& snapshots, std::int32_t column, std::int32_t slot,
                                  Tensor& conv_states, Tensor& states, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_gdp_restore_column";
    const Tensor& sc = snapshots.conv;
    const Tensor& ss = snapshots.states;
    require(sc.dtype == DType::BF16 && ss.dtype == DType::FP32 && sc.is_contiguous() && ss.is_contiguous(), op,
            "snapshots must be contiguous BF16 conv and FP32 states");
    require(column >= 0 && column < sc.ne[2] && column < ss.ne[2], op, "column out of range");
    require(slot >= 0 && slot < sc.ne[3] && slot < ss.ne[3] && slot < conv_states.ne[2] && slot < states.ne[3], op, "slot out of range");
    const std::size_t conv_slot  = static_cast<std::size_t>(conv_states.nb[2]);
    const std::size_t state_slot = static_cast<std::size_t>(states.nb[3]);
    require(static_cast<std::size_t>(sc.nb[2]) == conv_slot && static_cast<std::size_t>(ss.nb[2]) == state_slot, op,
            "a snapshot column must be one slot's conv window and state");
    const std::size_t at = static_cast<std::size_t>(slot) * sc.ne[2] + column;
    CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(conv_states.data) + conv_slot * slot, static_cast<const char*>(sc.data) + conv_slot * at,
                               conv_slot, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(states.data) + state_slot * slot, static_cast<const char*>(ss.data) + state_slot * at,
                               state_slot, cudaMemcpyDeviceToDevice, stream));
}

void nemochonk_gdp_zero_state(Tensor& conv_state, Tensor& state, cudaStream_t stream) {
    constexpr const char* op = "nemochonk_gdp_zero_state";
    require(conv_state.dtype == DType::BF16 && conv_state.is_contiguous() && conv_state.data != nullptr, op,
            "conv_state must be contiguous BF16");
    require(state.dtype == DType::FP32 && state.is_contiguous() && state.data != nullptr, op,
            "state must be contiguous FP32");
    CUDA_CHECK(cudaMemsetAsync(conv_state.data, 0, conv_state.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(state.data, 0, state.bytes(), stream));
}

} // namespace ninfer::ops
