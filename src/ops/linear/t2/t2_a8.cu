// T2G128 row-split weights with int8 activations. Three registered input widths (the hidden 5120,
// the attention/GDN mixer output 6144 and the MLP intermediate 17408) and any row count that is a
// whole number of 128-row blocks (64 with NINFER_T2_A8_TILE=off). Inside the small-T band (T <= 192
// by default, in launches of at most 32 columns) the ternary small-T kernel of t2_small_t_i8.cuh,
// where the A16 kernels are tensor-rate bound at every width; from t2_a8_min_tokens() up the tile
// GEMM of t2_prefill_i8.cuh, with T padded to a multiple of 64 and its own activation contract (one
// binary16 scale per token and 128-wide group). NINFER_T2_A8_TILE=off puts the shared prefill GEMM
// of rowsplit_a8_mma.cuh back on that route for A/B, with T padded to its cheapest column tile.

#include "ops/linear/t2/t2_a8.h"

#include "core/device.h"
#include "ops/common/rowsplit_a8_mma.cuh"
#include "ops/linear/t2/t2_prefill_i8.cuh"
#include "ops/linear/t2/t2_small_t_i8.cuh"
#include "ops/linear/t2/t2_small_t_dp4a.cuh"
#include "ops/linear/t2/t2_small_t_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

namespace a8 = rowsplit_a8;

using Rows = a8::ContiguousRows<1>;

// The padded width a ragged T runs at. Every column tile streams the whole weight, and a wider
// tile costs less per column: on the RTX 3090 one 128-, 256- and 512-column tile of the text layers
// take 1 : 1.4 : 2.2 (ninfer_linear_bench, 2026-09-22), so 300 tokens run as one 512-column tile
// (2.2) rather than three of 128 (3.0), and 600 as three of 256 rather than five of 128.
std::int32_t padded_tokens(std::int32_t tokens) {
    struct Tile {
        std::int32_t columns;
        std::int32_t cost; // tenths of a 128-column tile
    };

    constexpr Tile kTiles[] = {{128, 10}, {256, 14}, {512, 22}};
    std::int32_t best       = 0;
    std::int32_t best_cost  = 0;
    for (const Tile& tile : kTiles) {
        const std::int32_t count = (tokens + tile.columns - 1) / tile.columns;
        const std::int32_t cost  = count * tile.cost;
        if (best == 0 || cost < best_cost) {
            best      = count * tile.columns;
            best_cost = cost;
        }
    }
    return best;
}

// NINFER_T2_A8_TILE=off keeps the shared rowsplit_a8_mma.cuh GEMM on the prefill route.
bool prefill_tile() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_T2_A8_TILE");
        return value == nullptr || std::string(value) != "off";
    }();
    return enabled;
}

std::int32_t tile_columns(std::int32_t tokens) {
    constexpr std::int32_t kColumns = T2PrefillI8::kColumns;
    return (tokens + kColumns - 1) / kColumns * kColumns;
}

std::int32_t prefill_rows_per_block() {
    return prefill_tile() ? T2PrefillI8::kRows : Rows::kRowsPerBlock;
}

struct SmallBand {
    std::int32_t lo;
    std::int32_t hi;
};

// NINFER_T2_I8_SMALL=off|lo,hi overrides the widths the small-T kernel takes (benchmark A/B).
SmallBand small_band() {
    static const SmallBand band = [] {
        const char* value = std::getenv("NINFER_T2_I8_SMALL");
        if (value == nullptr) { return SmallBand{kT2I8SmallMinTokens, kT2I8SmallMaxTokens}; }
        const std::string text(value);
        if (text == "off") { return SmallBand{1, 0}; }
        const std::size_t comma = text.find(',');
        if (comma == std::string::npos) {
            throw std::invalid_argument("NINFER_T2_I8_SMALL must be off or lo,hi");
        }
        const std::int32_t lo = std::max(1, std::atoi(text.substr(0, comma).c_str()));
        const std::int32_t hi =
            std::min(kT2I8MaxColumns, std::atoi(text.substr(comma + 1).c_str()));
        return SmallBand{lo, hi};
    }();
    return band;
}

// Widest call that quantises the FP16 plane of the sm_70 verify kernel.
inline constexpr std::int32_t kT2HmmaMaxTokens = 16;

enum class Route : std::uint8_t { None, SmallT, Prefill };

Route route(std::int32_t tokens) {
    const SmallBand band = small_band();
    if (tokens >= band.lo && tokens <= band.hi) { return Route::SmallT; }
    if (tokens >= t2_a8_min_tokens()) { return Route::Prefill; }
    return Route::None;
}

// Columns [col0, col0 + cols) of the activations, cols <= kT2I8LaunchColumns.
struct SmallColumns {
    std::int32_t col0;
    std::int32_t cols;
};

template <class Epilogue>
struct SmallParent {
    const Weight* weight;
    Epilogue epilogue;
};

#if defined(NINFER_SM70)
// sm_70: the dp4a form of the small-T kernel (t2_small_t_dp4a.cuh) unless
// NINFER_SM70_T2_DP4A=0 keeps the emulated m16n8k32 one (same-binary A/B).
bool sm70_dp4a() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_T2_DP4A");
        return value == nullptr || std::string(value) != "0";
    }();
    return enabled;
}

// Rows per warp (NINFER_SM70_T2_DP4A_ROWS=1|2|4|8, default 4): more rows reuse each column's
// activation bytes more, fewer give the narrow parents more CTAs. Any other value (including
// "4x" or "08") is an error rather than a silent default: ops code has no logger to warn through,
// and an A/B run on the wrong row count would be mislabelled.
int sm70_dp4a_rows() {
    static const int rows = [] {
        const char* value = std::getenv("NINFER_SM70_T2_DP4A_ROWS");
        if (value == nullptr) { return 4; }
        const std::string v(value);
        if (v == "1" || v == "2" || v == "4" || v == "8") { return std::stoi(v); }
        throw std::invalid_argument("NINFER_SM70_T2_DP4A_ROWS=" + v + " is not 1, 2, 4 or 8");
    }();
    return rows;
}

// The tensor-core verify kernel (t2_small_t_hmma.cuh) for 8-column tiles of calls up to
// kT2HmmaMaxTokens wide: NINFER_SM70_T2_HMMA=0 keeps every width on dp4a (same-binary A/B).
bool sm70_hmma() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_SM70_T2_HMMA");
        return value == nullptr || std::string(value) != "0";
    }();
    return enabled;
}

// NINFER_SM70_T2_HMMA_MIN=n overrides the narrowest tile that takes it (benchmark A/B).
int sm70_hmma_min_override() {
    static const int value = [] {
        const char* text = std::getenv("NINFER_SM70_T2_HMMA_MIN");
        return text != nullptr ? std::max(1, std::atoi(text)) : 0;
    }();
    return value;
}

// The narrowest tile where the tensor cores beat dp4a (GB/s of the weight stream, CMP 100-210): dp4a costs one dp4a per four weights and column, the MMA kernel is flat in T at
// ~250-400 GB/s. The long-K and short-row shapes (5120 x 6144 / 17408) win from two columns, the
// text-layer row counts (7168..34816 x 5120) from three, the vocabulary head from six.
int hmma_min_cols(const Weight& w) {
    if (const int forced = sm70_hmma_min_override(); forced > 0) { return forced; }
    if (w.k >= 6144) { return 2; }
    if (w.n > 65536) { return 6; }
    return 3;
}

template <class Schedule, class Epilogue>
void hmma_gemm(const T2A8Activations& x, SmallColumns tile, const SmallParent<Epilogue>& first,
               const SmallParent<Epilogue>* second, cudaStream_t stream) {
    const auto blocks = [&](const Weight& w) { return w.n / Schedule::kRows; };
    const auto& other = second != nullptr ? *second : first;
    const T2I8Parents<Epilogue> parents{{static_cast<const std::uint8_t*>(first.weight->qdata),
                                         static_cast<const std::uint8_t*>(other.weight->qdata)},
                                        {static_cast<const std::uint8_t*>(first.weight->scales),
                                         static_cast<const std::uint8_t*>(other.weight->scales)},
                                        {first.epilogue, other.epilogue},
                                        blocks(*first.weight)};
    const std::int32_t total =
        parents.first_blocks + (second != nullptr ? blocks(*second->weight) : 0);
    const __half* plane =
        x.plane + static_cast<std::int64_t>(tile.col0 / kT2HmmaColumns) *
                      t2_hmma_plane_tile_halves(x.input_rows);
    t2_small_t_hmma_kernel<Schedule, Epilogue>
        <<<static_cast<unsigned>(total), Schedule::kThreads, 0, stream>>>(
            plane, x.scales, parents, x.input_rows, tile.col0, tile.cols);
    CUDA_CHECK(cudaGetLastError());
}

// Whether the tile runs on the tensor cores, and with which split: four warps over each 32-row
// tile's K (the best or within 5% of it on every text-layer shape), two tiles per CTA on the head.
template <class Epilogue>
bool hmma_tile(const T2A8Activations& x, SmallColumns tile, const SmallParent<Epilogue>& first,
               const SmallParent<Epilogue>* second, cudaStream_t stream) {
    if (x.plane == nullptr || (tile.col0 % kT2HmmaColumns) != 0 ||
        tile.cols < hmma_min_cols(*first.weight)) {
        return false;
    }
    const bool wide = first.weight->n > 65536;
    const std::int32_t rows = wide ? 64 : 32;
    if ((first.weight->n % rows) != 0 || (second != nullptr && (second->weight->n % rows) != 0) ||
        (x.input_rows % kT2HmmaStepK) != 0) {
        return false;
    }
    if (wide) {
        hmma_gemm<T2HmmaSchedule<2, 4>>(x, tile, first, second, stream);
    } else {
        hmma_gemm<T2HmmaSchedule<1, 4>>(x, tile, first, second, stream);
    }
    return true;
}

template <int Rows, int Columns, class Epilogue>
void dp4a_gemm(const T2A8Activations& x, SmallColumns span, const SmallParent<Epilogue>& first,
               const SmallParent<Epilogue>* second, cudaStream_t stream) {
    constexpr int kRowsPerBlock = kT2Dp4aWarps * Rows;
    const auto blocks           = [&](const Weight& w) {
        if ((w.n % kRowsPerBlock) != 0 || (x.input_rows % (32 * kT2Dp4aChunkK)) != 0) {
            throw std::invalid_argument("t2 small-T dp4a: unsupported shape");
        }
        return w.n / kRowsPerBlock;
    };
    const auto& other = second != nullptr ? *second : first;
    const T2I8Parents<Epilogue> parents{{static_cast<const std::uint8_t*>(first.weight->qdata),
                                         static_cast<const std::uint8_t*>(other.weight->qdata)},
                                        {static_cast<const std::uint8_t*>(first.weight->scales),
                                         static_cast<const std::uint8_t*>(other.weight->scales)},
                                        {first.epilogue, other.epilogue},
                                        blocks(*first.weight)};
    const std::int32_t total =
        parents.first_blocks + (second != nullptr ? blocks(*second->weight) : 0);
    t2_small_t_dp4a_kernel<Rows, Columns, Epilogue>
        <<<static_cast<unsigned>(total), kT2Dp4aThreads, 0, stream>>>(
            x.codes, x.scales, parents, x.input_rows, span.col0, span.cols);
    CUDA_CHECK(cudaGetLastError());
}

template <int Rows, class Epilogue>
void dp4a_columns(const T2A8Activations& x, SmallColumns span, const SmallParent<Epilogue>& first,
                  const SmallParent<Epilogue>* second, cudaStream_t stream) {
    for (std::int32_t c0 = span.col0; c0 < span.col0 + span.cols; c0 += 8) {
        const SmallColumns tile{c0, std::min<std::int32_t>(8, span.col0 + span.cols - c0)};
        if (hmma_tile(x, tile, first, second, stream)) { continue; }
        if (tile.cols == 1) {
            dp4a_gemm<Rows, 1>(x, tile, first, second, stream);
        } else if (tile.cols == 2) {
            dp4a_gemm<Rows, 2>(x, tile, first, second, stream);
        } else if (tile.cols <= 4) {
            dp4a_gemm<Rows, 4>(x, tile, first, second, stream);
        } else {
            dp4a_gemm<Rows, 8>(x, tile, first, second, stream);
        }
    }
}

// The dp4a kernel's own shape contract (dp4a_gemm): every parent's rows fill whole blocks of
// kT2Dp4aWarps x rows and K is whole warp chunks. A shape outside it stays on the emulated kernel
// rather than making the launch throw.
template <class Epilogue>
bool dp4a_admits(const T2A8Activations& x, const SmallParent<Epilogue>& first,
                 const SmallParent<Epilogue>* second) {
    const std::int32_t block = kT2Dp4aWarps * sm70_dp4a_rows();
    return (x.input_rows % (32 * kT2Dp4aChunkK)) == 0 && (first.weight->n % block) == 0 &&
           (second == nullptr || (second->weight->n % block) == 0);
}

template <class Epilogue>
void dp4a_route(const T2A8Activations& x, SmallColumns span, const SmallParent<Epilogue>& first,
                const SmallParent<Epilogue>* second, cudaStream_t stream) {
    switch (sm70_dp4a_rows()) {
    case 1: dp4a_columns<1>(x, span, first, second, stream); return;
    case 2: dp4a_columns<2>(x, span, first, second, stream); return;
    case 8: dp4a_columns<8>(x, span, first, second, stream); return;
    default: dp4a_columns<4>(x, span, first, second, stream); return;
    }
}
#endif

template <class Schedule, class Epilogue>
void small_gemm(const T2A8Activations& x, SmallColumns span, const SmallParent<Epilogue>& first,
                const SmallParent<Epilogue>* second, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (sm70_dp4a() && dp4a_admits(x, first, second)) {
        return dp4a_route(x, span, first, second, stream);
    }
#endif
    const auto blocks = [&](const Weight& w) {
        if ((w.n % Schedule::kRows) != 0 || (x.input_rows % Schedule::kSlabK) != 0 ||
            span.cols > Schedule::kColumns) {
            throw std::invalid_argument("t2 small-T i8: unsupported shape");
        }
        return w.n / Schedule::kRows;
    };
    const auto& other = second != nullptr ? *second : first;
    const T2I8Parents<Epilogue> parents{{static_cast<const std::uint8_t*>(first.weight->qdata),
                                         static_cast<const std::uint8_t*>(other.weight->qdata)},
                                        {static_cast<const std::uint8_t*>(first.weight->scales),
                                         static_cast<const std::uint8_t*>(other.weight->scales)},
                                        {first.epilogue, other.epilogue},
                                        blocks(*first.weight)};
    const std::int32_t total =
        parents.first_blocks + (second != nullptr ? blocks(*second->weight) : 0);
    t2_small_t_i8_kernel<Schedule, Epilogue>
        <<<static_cast<unsigned>(total), Schedule::kThreads, 0, stream>>>(
            x.codes, x.scales, parents, x.input_rows, span.col0, span.cols);
    CUDA_CHECK(cudaGetLastError());
}

// Measured on the RTX 3090 (ninfer_linear_bench, cold L2, 350 W): two code words per lane (256
// contiguous code bytes per row and slab) beat one by 3-15% on the wide shapes at every width, and
// a deeper cp.async ring or 64/128-row CTAs lose. Sixteen rows per CTA over 1024-k slabs win every
// width up to 16 columns (the q/k + value/z pair's 12288 rows are within 5% of 32-row CTAs
// at 9..16); four column tiles take 32 rows over 512-k slabs.
using SmallSchedule8  = T2SmallTI8Schedule<8, 1, 1, 2, 4, 2>;
using SmallSchedule16 = T2SmallTI8Schedule<8, 1, 2, 2, 4, 2>;
using SmallSchedule32 = T2SmallTI8Schedule<4, 1, 4, 2, 3, 2>;

// Launches of at most 32 columns each: from 33 columns the weights stream once per launch, and six
// launches (192 columns) still beat the A16 route and the prefill GEMM's 256-column tile on the
// text-layer shapes (the padded GEMM reloads its activation columns in every 64-row CTA).
template <class Epilogue>
void small_route(const T2A8Activations& x, const SmallParent<Epilogue>& first,
                 const SmallParent<Epilogue>* second, cudaStream_t stream) {
    for (std::int32_t col0 = 0; col0 < x.tokens; col0 += kT2I8LaunchColumns) {
        const SmallColumns span{col0, std::min(kT2I8LaunchColumns, x.tokens - col0)};
        if (span.cols <= 8) {
            small_gemm<SmallSchedule8>(x, span, first, second, stream);
        } else if (span.cols <= 16) {
            small_gemm<SmallSchedule16>(x, span, first, second, stream);
        } else {
            small_gemm<SmallSchedule32>(x, span, first, second, stream);
        }
    }
}

// Rows [0, split) land in `first` and the rest in `second`, each at its own row offset inside a
// destination of its own height, so one pass over a parent feeds the planes its row ranges belong
// to.
struct SplitStoreEpilogue {
    static constexpr bool kPaired = false;
    __nv_bfloat16* first;
    std::int32_t first_rows;
    std::int32_t first_offset;
    __nv_bfloat16* second;
    std::int32_t second_rows;
    std::int32_t second_offset;
    std::int32_t split;

    __device__ void operator()(std::int32_t row, std::int32_t token, float value) const {
        if (row < split) {
            first[static_cast<std::size_t>(token) * first_rows + row + first_offset] =
                __float2bfloat16(value);
        } else {
            second[static_cast<std::size_t>(token) * second_rows + (row - split) + second_offset] =
                __float2bfloat16(value);
        }
    }
};

template <std::int32_t kCols, int NT>
void quantize(const Tensor& x, std::int32_t tokens, std::int8_t* codes, __half* scales,
              cudaStream_t stream) {
    constexpr int BN = a8::kWarpsN * NT * 8;
    a8::quantize_activations<kCols, BN><<<tokens, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data), tokens, codes, scales);
    CUDA_CHECK(cudaGetLastError());
}

template <std::int32_t kCols, int NT, class Epilogue>
void gemm(const Weight& w, Epilogue epilogue, std::int32_t tokens, const std::int8_t* codes,
          const __half* scales, cudaStream_t stream) {
    constexpr int BN       = a8::kWarpsN * NT * 8;
    const std::size_t smem = a8::shared_bytes<a8::T2Codec, 1, NT, Rows>(kCols);
    const dim3 grid(w.n / Rows::kRowsPerBlock, padded_tokens(tokens) / BN);
    auto* kernel = a8::a8_mma_kernel<a8::T2Codec, kCols, 1, NT, Rows, Epilogue>;
    if (smem > 48 * 1024) {
        configure_cuda_device_once([&] {
            return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem));
        });
    }
    kernel<<<grid, a8::kThreads, smem, stream>>>(static_cast<const std::uint8_t*>(w.qdata), nullptr,
                                                 static_cast<const __half*>(w.scales), codes,
                                                 scales, tokens, Rows{0}, epilogue, 0);
    CUDA_CHECK(cudaGetLastError());
}

// The activation layout depends on the token tile, so the quantiser and every GEMM that reads its
// planes resolve the same (width, tile) pair here.
template <class F>
void dispatch(std::int32_t input_rows, std::int32_t tokens, F&& f) {
    const auto by_tile = [&]<std::int32_t kCols>() {
        switch (a8::token_tile(padded_tokens(tokens), 512)) {
        case 512:
            f.template operator()<kCols, 16>();
            return;
        case 256:
            f.template operator()<kCols, 8>();
            return;
        default:
            f.template operator()<kCols, 4>();
            return;
        }
    };
    switch (input_rows) {
    case 5120:
        by_tile.template operator()<5120>();
        return;
    case 6144:
        by_tile.template operator()<6144>();
        return;
    case 17408:
        by_tile.template operator()<17408>();
        return;
    default:
        break;
    }
    throw std::invalid_argument("t2 a8: unregistered input width");
}

template <class F>
void by_width(std::int32_t input_rows, F&& f) {
    switch (input_rows) {
    case 5120:
        f.template operator()<5120>();
        return;
    case 6144:
        f.template operator()<6144>();
        return;
    case 17408:
        f.template operator()<17408>();
        return;
    default:
        break;
    }
    throw std::invalid_argument("t2 a8: unregistered input width");
}

// NINFER_T2_A8_RASTER=rows|cols forces the tile GEMM's block order (benchmark A/B).
bool tile_rows_fast(std::int32_t output_rows, std::int32_t columns) {
    static const int forced = [] {
        const char* value = std::getenv("NINFER_T2_A8_RASTER");
        if (value == nullptr) { return 0; }
        const std::string text(value);
        return text == "rows" ? 1 : text == "cols" ? -1 : 0;
    }();
    (void)output_rows;
    (void)columns;
    return forced > 0;
}

template <std::int32_t kCols, class Epilogue>
void tile_gemm(const T2A8Activations& x, const Weight& w, Epilogue epilogue, cudaStream_t stream) {
    using C                    = T2PrefillI8;
    const std::int32_t columns = tile_columns(x.tokens);
    const bool rows_fast       = tile_rows_fast(w.n, columns);
    const unsigned column_blocks = static_cast<unsigned>(columns / C::kColumns);
    const unsigned row_blocks    = static_cast<unsigned>(w.n / C::kRows);
    const dim3 grid = rows_fast ? dim3(row_blocks, column_blocks) : dim3(column_blocks, row_blocks);
    t2_prefill_i8_kernel<kCols, Epilogue><<<grid, C::kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const __half*>(w.scales), x.codes,
        x.scales, columns, x.tokens, rows_fast, epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <class Epilogue>
void project(const T2A8Activations& x, const Weight& w, Epilogue epilogue, cudaStream_t stream) {
    if (w.k != x.input_rows || !t2_a8_supported(w, x.tokens)) {
        throw std::invalid_argument("t2 a8: unsupported profile");
    }
    if (route(x.tokens) == Route::SmallT) {
        return small_route<Epilogue>(x, {&w, epilogue}, nullptr, stream);
    }
    if (prefill_tile()) {
        by_width(w.k, [&]<std::int32_t kCols>() { tile_gemm<kCols>(x, w, epilogue, stream); });
        return;
    }
    dispatch(w.k, x.tokens, [&]<std::int32_t kCols, int NT>() {
        gemm<kCols, NT>(w, epilogue, x.tokens, x.codes, x.scales, stream);
    });
}

template <class Epilogue>
void run(const Tensor& x, const Weight& w, Epilogue epilogue, WorkspaceArena& workspace,
         cudaStream_t stream) {
    auto scope = workspace.scope();
    project(t2_a8_quantize(x, workspace, stream), w, epilogue, stream);
}

void require_plane(const Tensor& plane, std::int32_t tokens, const char* label) {
    if (plane.dtype != DType::BF16 || plane.data == nullptr || plane.ne[1] != tokens ||
        plane.ne[2] != 1 || plane.ne[3] != 1) {
        throw std::invalid_argument(std::string("t2 a8 split: ") + label +
                                    " must be a BF16 [rows, T] plane");
    }
}

SplitStoreEpilogue split_epilogue(const T2A8Activations& x, const T2A8Split& target) {
    require_plane(target.first, x.tokens, "first");
    require_plane(target.second, x.tokens, "second");
    const Weight& w = target.weight;
    if (target.split <= 0 || target.split > w.n || target.first_offset < 0 ||
        target.first_offset + target.split > target.first.ne[0] || target.second_offset < 0 ||
        target.second_offset + (w.n - target.split) > target.second.ne[0]) {
        throw std::invalid_argument("t2 a8 split: row ranges exceed their destinations");
    }
    return SplitStoreEpilogue{reinterpret_cast<__nv_bfloat16*>(target.first.data),
                              target.first.ne[0],
                              target.first_offset,
                              reinterpret_cast<__nv_bfloat16*>(target.second.data),
                              target.second.ne[0],
                              target.second_offset,
                              target.split};
}

} // namespace

std::int32_t t2_a8_min_tokens() {
    static const std::int32_t minimum = [] {
        const char* value = std::getenv("NINFER_T2_A8_MIN");
        return value != nullptr ? std::max(1, std::atoi(value)) : kT2A8MinTokens;
    }();
    return minimum;
}

bool t2_a8_small_t_dp4a() {
#if defined(NINFER_SM70)
    return sm70_dp4a();
#else
    return false;
#endif
}

bool t2_a8_small_t_hmma(std::int32_t tokens) {
#if defined(NINFER_SM70)
    const SmallBand band = small_band();
    return sm70_dp4a() && sm70_hmma() && tokens >= 2 && tokens <= kT2HmmaMaxTokens &&
           tokens >= band.lo && tokens <= band.hi;
#else
    (void)tokens;
    return false;
#endif
}

bool t2_a8_admits(LinearPolicy policy) {
    return policy == LinearPolicy::AllowA8Int || policy == LinearPolicy::AllowA8IntDecode ||
           policy == LinearPolicy::AllowPrefillCublas ||
           policy == LinearPolicy::AllowPrefillCublasNarrow;
}

bool t2_a8_shape_supported(std::int32_t output_rows, std::int32_t input_rows) {
    return output_rows > 0 && output_rows % prefill_rows_per_block() == 0 &&
           (input_rows == 5120 || input_rows == 6144 || input_rows == 17408);
}

bool t2_a8_supported(const Weight& w, std::int32_t tokens) {
    return w.qtype == QType::T2_G128_FP16 && w.layout == QuantLayout::RowSplit &&
           w.qdata != nullptr && w.scales != nullptr && t2_a8_shape_supported(w.n, w.k) &&
           route(tokens) != Route::None;
}

std::size_t t2_a8_activation_bytes(std::int32_t input_rows, std::int32_t max_tokens) {
    const auto round  = [](std::size_t value) { return (value + 255) / 256 * 256; };
    std::size_t bytes = 0;
    if (max_tokens >= t2_a8_min_tokens() && prefill_tile()) {
        const std::size_t columns = static_cast<std::size_t>(tile_columns(max_tokens));
        bytes = round(columns * static_cast<std::size_t>(input_rows)) +
                round(columns * static_cast<std::size_t>(input_rows / T2PrefillI8::kGroupK) *
                      sizeof(__half));
    } else if (max_tokens >= t2_a8_min_tokens()) {
        // padded_tokens never exceeds the next multiple of 512, whatever T in [1, max_tokens].
        bytes = a8::activation_workspace_bytes(input_rows, (max_tokens + 511) / 512 * 512);
    }
    const SmallBand band = small_band();
    if (band.lo <= band.hi && max_tokens >= band.lo) {
        const std::size_t tokens = static_cast<std::size_t>(std::min(max_tokens, band.hi));
        std::size_t small = round(tokens * static_cast<std::size_t>(input_rows)) +
                            round(static_cast<std::size_t>(kT2I8MaxColumns) *
                                  static_cast<std::size_t>(input_rows / a8::kGroup) * sizeof(__half));
        // The FP16 plane is written by any hmma-routed call in the band, so reserve it when the
        // widest routed width (band.lo clamped into 2..kT2HmmaMaxTokens, at most `tokens`) exists —
        // asking about width 2 alone under-reserves when NINFER_T2_I8_SMALL sets lo above 2.
        const std::int32_t routed_lo = std::max(band.lo, 2);
        const std::int32_t routed_hi =
            std::min({band.hi, kT2HmmaMaxTokens, static_cast<std::int32_t>(tokens)});
        if (routed_lo <= routed_hi && t2_a8_small_t_hmma(routed_lo)) {
            const std::size_t widest = static_cast<std::size_t>(routed_hi);
            small += round((widest + 7) / 8 * 8 * static_cast<std::size_t>(input_rows) *
                           sizeof(__half));
        }
        bytes = std::max(bytes, small);
    }
    return bytes;
}

std::size_t t2_a8_workspace_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                  LinearPolicy policy, std::int32_t max_tokens) {
    if (!t2_a8_admits(policy) || !t2_a8_shape_supported(output_rows, input_rows)) { return 0; }
    return t2_a8_activation_bytes(input_rows, max_tokens);
}

bool t2_a8_layout_activations(WorkspaceLayoutBuilder& layout, std::int32_t input_rows,
                              std::int32_t tokens) {
    const Route taken = route(tokens);
    if (taken == Route::None) { return false; }
    const bool tile          = taken == Route::Prefill && prefill_tile();
    const std::size_t groups = static_cast<std::size_t>(input_rows) /
                               (tile ? T2PrefillI8::kGroupK : a8::kGroup);
    const std::size_t columns = static_cast<std::size_t>(
        taken == Route::SmallT ? tokens : tile ? tile_columns(tokens) : padded_tokens(tokens));
    const std::size_t scale_columns =
        taken == Route::SmallT ? static_cast<std::size_t>(kT2I8MaxColumns) : columns;
    (void)layout.alloc_bytes(columns * static_cast<std::size_t>(input_rows));
    (void)layout.alloc_bytes(scale_columns * groups * sizeof(__half));
    if (taken == Route::SmallT && t2_a8_small_t_hmma(tokens)) {
        (void)layout.alloc_bytes((columns + 7) / 8 * 8 * static_cast<std::size_t>(input_rows) *
                                 sizeof(__half));
    }
    return true;
}

// t2_small_t_i8_quantize_kernel plus the FP16 plane of t2_small_t_hmma_kernel: the same codes and
// scales bit for bit, and each code also as a binary16 at its plane position (columns from `tokens`
// up to the next multiple of 8 written as zeros; the grid covers them).
__global__ void t2_small_t_hmma_quantize_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t k,
                                                std::int32_t tokens, std::int8_t* __restrict__ codes,
                                                __half* __restrict__ scales,
                                                __half* __restrict__ plane) {
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int group  = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                       (static_cast<int>(threadIdx.x) >> 5);
    const int token  = static_cast<int>(blockIdx.y);
    const int groups = k / kT2I8ActivationK;
    if (group >= groups) { return; }
    __half* tile = plane + static_cast<std::int64_t>(token / kT2HmmaColumns) *
                               t2_hmma_plane_tile_halves(k);
    const int kk = group * kT2I8ActivationK + 2 * lane;
    const int c  = token % kT2HmmaColumns;
    __half* scale = scales + group * kT2I8MaxColumns + token;
    if (token >= tokens) {
        if (lane == 0) { *scale = __float2half(0.0F); }
        tile[t2_hmma_plane_index(c, kk)]     = __float2half(0.0F);
        tile[t2_hmma_plane_index(c, kk + 1)] = __float2half(0.0F);
        return;
    }
    const std::int64_t offset = static_cast<std::int64_t>(token) * k + kk;
    const float2 value = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + offset));
    float amax         = fmaxf(fabsf(value.x), fabsf(value.y));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    amax            = fmaxf(amax, 1.0e-20F);
    const float inv = 127.0F / amax;
    const int low   = max(-127, min(127, __float2int_rn(value.x * inv)));
    const int high  = max(-127, min(127, __float2int_rn(value.y * inv)));
    *reinterpret_cast<std::uint16_t*>(codes + offset) =
        static_cast<std::uint16_t>((low & 0xFF) | ((high & 0xFF) << 8));
    tile[t2_hmma_plane_index(c, kk)]     = __int2half_rn(low);
    tile[t2_hmma_plane_index(c, kk + 1)] = __int2half_rn(high);
    if (lane == 0) { *scale = __float2half(amax / 127.0F); }
}


T2A8Activations t2_a8_quantize(const Tensor& x, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t input_rows = x.ne[0];
    const std::int32_t tokens     = x.ne[1];
    if (x.dtype != DType::BF16 || x.data == nullptr || !x.is_contiguous() || x.ne[2] != 1 ||
        x.ne[3] != 1 || route(tokens) == Route::None || !t2_a8_shape_supported(T2PrefillI8::kRows, input_rows)) {
        throw std::invalid_argument("t2 a8: x must be a contiguous BF16 [K, T] of a registered K");
    }
    if (route(tokens) == Route::SmallT) {
        const DeviceSpan codes  = workspace.alloc_bytes(static_cast<std::size_t>(tokens) *
                                                        static_cast<std::size_t>(input_rows));
        const DeviceSpan scales = workspace.alloc_bytes(
            static_cast<std::size_t>(kT2I8MaxColumns) *
            (static_cast<std::size_t>(input_rows) / kT2I8ActivationK) * sizeof(__half));
        auto* code_data      = reinterpret_cast<std::int8_t*>(codes.data);
        auto* scale_data     = reinterpret_cast<__half*>(scales.data);
        constexpr int kWarps = 8;
        const int groups     = input_rows / kT2I8ActivationK;
        const dim3 grid(static_cast<unsigned>((groups + kWarps - 1) / kWarps),
                        static_cast<unsigned>((tokens + 7) / 8 * 8));
        if (t2_a8_small_t_hmma(tokens)) {
            const DeviceSpan plane = workspace.alloc_bytes(
                static_cast<std::size_t>((tokens + 7) / 8 * 8) *
                static_cast<std::size_t>(input_rows) * sizeof(__half));
            auto* plane_data = reinterpret_cast<__half*>(plane.data);
            t2_small_t_hmma_quantize_kernel<<<grid, kWarps * 32, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data), input_rows, tokens, code_data,
                scale_data, plane_data);
            CUDA_CHECK(cudaGetLastError());
            return {code_data, scale_data, tokens, input_rows, plane_data};
        }
        t2_small_t_i8_quantize_kernel<<<grid, kWarps * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data), input_rows, tokens, code_data,
            scale_data);
        CUDA_CHECK(cudaGetLastError());
        return {code_data, scale_data, tokens, input_rows};
    }
    if (prefill_tile()) {
        using C                    = T2PrefillI8;
        const std::int32_t columns = tile_columns(tokens);
        const std::size_t count    = static_cast<std::size_t>(columns);
        const DeviceSpan codes = workspace.alloc_bytes(count * static_cast<std::size_t>(input_rows));
        const DeviceSpan scales = workspace.alloc_bytes(
            count * static_cast<std::size_t>(input_rows / C::kGroupK) * sizeof(__half));
        auto* code_data  = reinterpret_cast<std::int8_t*>(codes.data);
        auto* scale_data = reinterpret_cast<__half*>(scales.data);
        by_width(input_rows, [&]<std::int32_t kCols>() {
            t2_prefill_i8_quantize_kernel<kCols>
                <<<static_cast<unsigned>(columns), C::kQuantThreads, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x.data), tokens, columns, code_data,
                    scale_data);
            CUDA_CHECK(cudaGetLastError());
        });
        return {code_data, scale_data, tokens, input_rows};
    }
    const std::size_t columns = static_cast<std::size_t>(padded_tokens(tokens));
    const DeviceSpan codes  = workspace.alloc_bytes(columns * static_cast<std::size_t>(input_rows));
    const DeviceSpan scales = workspace.alloc_bytes(
        columns * (static_cast<std::size_t>(input_rows) / a8::kGroup) * sizeof(__half));
    auto* code_data  = reinterpret_cast<std::int8_t*>(codes.data);
    auto* scale_data = reinterpret_cast<__half*>(scales.data);
    dispatch(input_rows, tokens, [&]<std::int32_t kCols, int NT>() {
        quantize<kCols, NT>(x, tokens, code_data, scale_data, stream);
    });
    return {code_data, scale_data, tokens, input_rows};
}

void t2_a8_project_split(const T2A8Activations& x, const Weight& w, Tensor& first,
                         std::int32_t first_offset, std::int32_t split, Tensor& second,
                         std::int32_t second_offset, cudaStream_t stream) {
    project(x, w, split_epilogue(x, {w, first, first_offset, split, second, second_offset}),
            stream);
}

void t2_a8_project_split_pair(const T2A8Activations& x, const T2A8Split& a, const T2A8Split& b,
                              cudaStream_t stream) {
    const SplitStoreEpilogue first  = split_epilogue(x, a);
    const SplitStoreEpilogue second = split_epilogue(x, b);
    if (route(x.tokens) != Route::SmallT) {
        project(x, a.weight, first, stream);
        project(x, b.weight, second, stream);
        return;
    }
    for (const Weight* w : {&a.weight, &b.weight}) {
        if (w->k != x.input_rows || !t2_a8_supported(*w, x.tokens)) {
            throw std::invalid_argument("t2 a8: unsupported profile");
        }
    }
    const SmallParent<SplitStoreEpilogue> other{&b.weight, second};
    small_route<SplitStoreEpilogue>(x, {&a.weight, first}, &other, stream);
}

void t2_a8_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    run(x, w, a8::StoreEpilogue{reinterpret_cast<__nv_bfloat16*>(out.data), w.n, 0}, workspace,
        stream);
}

void t2_a8_linear_add(const Tensor& x, const Weight& w, Tensor& residual, WorkspaceArena& workspace,
                      cudaStream_t stream) {
    run(x, w, a8::ResidualAddEpilogue{reinterpret_cast<__nv_bfloat16*>(residual.data), w.n},
        workspace, stream);
}

} // namespace ninfer::ops::detail
