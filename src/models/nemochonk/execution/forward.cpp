// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). See forward.h.

#include "models/nemochonk/execution/forward.h"

#include "core/pinned_upload.h"
#include "core/weight_view.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/fp32_rows.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/nemochonk_dsa.h"
#include "ninfer/ops/nemochonk_gdp.h"
#include "ninfer/ops/nemochonk_linear.h"
#include "ninfer/ops/nemochonk_moe.h"
#include "ninfer/ops/nemochonk_residual.h"
#include "ninfer/ops/projection_fp32.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/tensor_core_fp32.h"

#include <algorithm>
#include <map>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::nemochonk {
namespace dsa = ops::nemochonk;
namespace {

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string("nemochonk forward: ") + what + ": " + cudaGetErrorString(error)); }
}

constexpr std::uint64_t kAlign = 256;
// The widest K projection_fp32 takes; wider ones run on the tensor cores at every width.
constexpr std::int32_t kProjectionMaxK = 8192;
// dsa_select scores its columns in groups as wide as its workspace (rows x max_keys x 4 bytes); every group re-reads
// the slot's whole indexer-key store, so a prefill chunk wants as few groups as fit. The workspace takes every column
// of the call when that fits in this budget, else the widest multiple of 16 that does (at least 16).
constexpr std::uint64_t kSelectBudgetBytes = 256ULL << 20;

std::uint64_t aligned(std::uint64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

// The columns one dsa_select group scores for a call of T columns over a store of `capacity` keys a slot. Sized by the
// capacity (not the call's own bound), so the workspace forward_bytes counts covers every call.
std::int32_t select_rows(std::int32_t T, std::uint64_t capacity) {
    const std::uint64_t fit = kSelectBudgetBytes / (std::max<std::uint64_t>(capacity, 1) * 4);
    if (fit >= static_cast<std::uint64_t>(T)) { return T; }
    return std::min<std::int32_t>(T, static_cast<std::int32_t>(std::max<std::uint64_t>(16, fit / 16 * 16)));
}

std::int32_t i32(std::uint64_t v) {
    if (v > 0x7FFFFFFFULL) { throw std::invalid_argument("nemochonk forward: a dimension exceeds 2^31 - 1"); }
    return static_cast<std::int32_t>(v);
}

// A running byte count of 256-aligned allocations (the workspace plan mirrors the calls' allocations).
struct Bytes {
    std::uint64_t total = 0;
    void add(std::uint64_t elements, std::uint64_t width) { total += aligned(elements * width); }
};

std::uint64_t tc_bytes(std::uint64_t k, std::uint64_t rows, std::uint64_t cols) {
    return aligned(ops::projection_tc_workspace_bytes(i32(k), i32(rows), i32(cols)));
}

// Is a projection of K inputs over `cols` columns run on the tensor cores?
bool tensor_cores(std::int32_t k, std::int32_t cols) { return cols >= kTensorCoreColumns || k > kProjectionMaxK; }

// The tensor-core workspace the widest projection of each K needs (0 when none takes that route).
std::uint64_t projection_workspace(const TextConfig& c, std::uint64_t T) {
    const std::uint64_t D = c.hidden_size;
    std::uint64_t out     = 0;
    const auto need       = [&](std::uint64_t k, std::uint64_t rows) {
        if (tensor_cores(i32(k), i32(T))) { out = std::max(out, tc_bytes(k, rows, T)); }
    };
    // Only the FP32 projections of x take this route at wide calls (the BF16 linears run through ops::linear, which
    // needs no workspace): the router, the GDP decay and beta controls, the indexer's key and head weights.
    need(D, std::max<std::uint64_t>({c.moe_blocks() != 0 ? c.moe.experts : 0,
                                     std::uint64_t(c.gdp.heads) * (1 + c.gdp.householder),
                                     std::uint64_t(c.indexer.head_dim) + c.indexer.heads}));
    return out;
}

ops::NemochonkGdpDims gdp_dims_of(const TextConfig& c) {
    ops::NemochonkGdpDims dims;
    dims.heads       = i32(c.gdp.heads);
    dims.key_dim     = i32(c.gdp.key_dim);
    dims.value_dim   = i32(c.gdp.value_dim);
    dims.householder = i32(c.gdp.householder);
    dims.conv_kernel = i32(c.gdp.conv_kernel);
    return dims;
}

// One slot's GDP state in one block: its conv window (BF16 [C, K-1]) and its recurrent state (FP32 [dk, dv, H]).
std::uint64_t gdp_conv_slot_bytes(const TextConfig& c) { return c.gdp.conv_channels() * (c.gdp.conv_kernel - 1) * 2; }
std::uint64_t gdp_state_slot_bytes(const TextConfig& c) { return std::uint64_t(c.gdp.key_dim) * c.gdp.value_dim * c.gdp.heads * 4; }

// The GDP workspace of the widest call: a whole prefill row, or a decode round of one-token rows.
std::uint64_t gdp_workspace(const TextConfig& c, ForwardLimits limits) {
    if (c.gdp_blocks() == 0) { return 0; }
    const ops::NemochonkGdpDims dims = gdp_dims_of(c);
    const std::int32_t T = i32(limits.columns()), B = i32(limits.slots), chunk = i32(limits.max_chunk);
    std::uint64_t out = 0;
    for (const auto& [t, b, len] : {std::array<std::int32_t, 3>{chunk, 1, chunk}, std::array<std::int32_t, 3>{T, B, T},
                                    std::array<std::int32_t, 3>{T, 1, T}, std::array<std::int32_t, 3>{B, B, 1}}) {
        out = std::max<std::uint64_t>(out, ops::nemochonk_gdp_workspace_bytes(dims, t, b, len));
    }
    return out;
}

// The call metadata, I32: tokens, col_slot, col_pos [columns]; row_begin [slots + 1]; row_slot [slots]. With MTP
// also the MTP pass's: tokens, slot, pos, src [columns]; keep_src, keep_dst [slots]; the draft positions
// [kMaxDrafts][slots].
std::uint64_t metadata_ints(ForwardLimits limits) {
    const std::uint64_t base = 3ULL * limits.columns() + 2ULL * limits.slots + 1;
    return limits.drafts == 0 ? base : base + 4ULL * limits.columns() + 2ULL * limits.slots + std::uint64_t(kMaxDrafts) * limits.slots;
}

// One DSA store of `N` positions (all slots): FP8 K and V with a scale per 128, FP8 indexer keys with a scale per
// position.
std::uint64_t dsa_store_bytes(const TextConfig& c, std::uint64_t N) {
    const std::uint64_t d = c.attention.head_dim, scales = (d + dsa::kDsaQuantBlock - 1) / dsa::kDsaQuantBlock;
    return 2 * aligned(d * N) + 2 * aligned(scales * N * 4) + aligned(std::uint64_t(c.indexer.head_dim) * N) + aligned(N * 4);
}

} // namespace

void check_kernel_support(const TextConfig& c) {
    const auto refuse = [](const std::string& why) { throw std::invalid_argument("NemoChonk: " + why); };
    if (c.dsa_blocks() != 0) {
        if (c.attention.heads != dsa::kDsaHeads || c.attention.head_dim != dsa::kDsaHeadDim) {
            refuse("the DSA kernels take 16 query heads of 256, not " + std::to_string(c.attention.heads) + " of " +
                   std::to_string(c.attention.head_dim));
        }
        if (c.indexer.heads != dsa::kDsaIndexHeads || c.indexer.head_dim != dsa::kDsaIndexDim) {
            refuse("the DSA indexer kernels take 4 heads of 128");
        }
        if (c.indexer.top_k > static_cast<std::uint32_t>(dsa::kDsaMaxTopK)) { refuse("indexer top_k above 4096"); }
    }
    if (c.hidden_size % 32 != 0 || c.ffn_intermediate % 32 != 0 || c.shared_intermediate % 32 != 0) {
        refuse("the MXFP8 activation coding needs the hidden and FFN widths to be multiples of 32");
    }
    if (c.gdp.key_dim % 32 != 0 || c.gdp.key_dim > 256 || c.gdp.value_dim > 1024 || c.gdp.householder > 4 ||
        c.gdp.conv_kernel > 8) {
        refuse("the GDP kernel takes key_dim a multiple of 32 up to 256, value_dim up to 1024, householder up to 4, conv up to 8");
    }
    if (c.moe_blocks() != 0 && (c.moe.top_k > static_cast<std::uint32_t>(ops::kNemochonkMoeMaxTopK) ||
                                c.moe.experts > static_cast<std::uint32_t>(ops::kNemochonkMoeMaxExperts))) {
        refuse("the MoE kernels take at most 4096 experts and top 64");
    }
    for (const std::uint64_t k : {std::uint64_t(c.hidden_size), c.gdp.output_rows(), c.attention.query_rows(),
                                  std::uint64_t(c.moe.latent), std::uint64_t(c.shared_intermediate), std::uint64_t(c.ffn_intermediate)}) {
        if (k % 8 != 0) { refuse("every linear's input width must be a multiple of 8"); }
    }
    if (c.streams > static_cast<std::uint32_t>(ops::kNemochonkResidualMaxStreams) ||
        c.hidden_size > static_cast<std::uint32_t>(ops::kNemochonkResidualMaxDim)) {
        refuse("the wide residual takes at most 16 streams of 16384");
    }
}

ForwardBytes forward_bytes(const TextConfig& c, ForwardLimits limits) {
    const std::uint64_t D = c.hidden_size, S = c.streams, T = limits.columns(), N = limits.max_context, L = limits.slots;
    ForwardBytes out;
    // State, for every slot: per GDP block the conv window (BF16) and the recurrent state (FP32); per DSA block the
    // FP8 K and V with a scale per 128, the FP8 indexer keys with a scale per token.
    Bytes state;
    for (std::uint32_t i = 0; i < c.gdp_blocks(); ++i) {
        state.add(gdp_conv_slot_bytes(c) * L, 1);
        state.add(gdp_state_slot_bytes(c) * L, 1);
    }
    state.total += dsa_store_bytes(c, N * L) * c.dsa_blocks();
    const bool mtp = limits.drafts != 0;
    if (mtp) {
        // The MTP layer's store, and every GDP block's snapshots of each slot's verify columns but the last.
        state.total += dsa_store_bytes(c, N * L);
        state.total += std::uint64_t(c.gdp_blocks()) * (aligned(gdp_conv_slot_bytes(c) * limits.drafts * L) + aligned(gdp_state_slot_bytes(c) * limits.drafts * L));
    }
    out.state      = state.total;
    out.checkpoint = std::uint64_t(c.gdp_blocks()) * (gdp_conv_slot_bytes(c) + gdp_state_slot_bytes(c)) + (mtp ? D * 2 : 0);

    // Workspace: the block's reads, then the largest of its mixer's and FFN's scratch (mirrors run()).
    Bytes block;
    block.add(D * T, 2); // xm
    block.add(D * T, 2); // xs
    block.add(D * T, 2); // xf
    const std::uint64_t proj = projection_workspace(c, T);
    Bytes gdp;
    const std::uint64_t ng = c.gdp.query_rows() + c.gdp.key_rows() + c.gdp.value_rows() + c.gdp.output_rows() + c.gdp.heads +
                             std::uint64_t(c.gdp.heads) * c.gdp.householder;
    gdp.add(ng * T, 4);
    gdp.add(ng * T, 2);
    gdp.add(c.gdp.output_rows() * T, 4);
    gdp.add(c.gdp.output_rows() * T, 2);
    gdp.add(D * T, 4);
    gdp.total += aligned(gdp_workspace(c, limits));
    Bytes attention;
    if (c.dsa_blocks() != 0) {
        const std::uint64_t q = c.attention.query_rows(), d = c.attention.head_dim, iq = std::uint64_t(c.indexer.heads) * c.indexer.head_dim;
        attention.add(D * T, 2);         // MXFP8 x
        attention.add(q * T, 4);         // q
        attention.add(q * T, 2);
        attention.add(2 * d * T, 4);     // k | v
        attention.add(2 * d * T, 2);
        attention.add(c.indexer.head_dim * T, 4); // indexer key
        attention.add(c.indexer.head_dim * T, 2);
        attention.add(c.indexer.head_dim * T, 2);
        attention.add(c.indexer.heads * T, 4);    // indexer weights
        attention.add(c.indexer.heads * T, 2);
        attention.add(D * T, 2);         // indexer query input norm and its MXFP8 coding
        attention.add(D * T, 2);
        attention.add(iq * T, 4);        // indexer query
        attention.add(iq * T, 2);
        attention.add(std::uint64_t(c.indexer.top_k) * T, 4);
        attention.add(T, 4);
        attention.total += aligned(dsa::dsa_select_workspace_bytes(select_rows(i32(T), N), i32(N)));
        // A prefill call at any width, or a decode or verify call, which sums in column order.
        const std::uint64_t step = std::max(limits.slots, limits.verify_columns());
        attention.total += aligned(std::max(dsa::dsa_attention_workspace_bytes(i32(T), i32(c.indexer.top_k)),
                                            dsa::dsa_attention_workspace_bytes(i32(step), i32(c.indexer.top_k), true)));
        attention.add(q * T, 2);         // context and its MXFP8 coding
        attention.add(q * T, 2);
        attention.add(D * T, 4);
    }
    Bytes dense;
    if (c.ffn_intermediate != 0) {
        dense.add(D * T, 2);
        dense.add(std::uint64_t(c.ffn_intermediate) * T, 4);
        dense.add(std::uint64_t(c.ffn_intermediate) * T, 2);
        dense.add(D * T, 4);
    }
    Bytes moe;
    if (c.moe_blocks() != 0) {
        const std::uint64_t E = c.moe.experts, K = c.moe.top_k, L = c.moe.latent, Sh = c.shared_intermediate;
        block.add(K * T, 4); // the route (ids, weights), chosen before the mixer and read after it
        block.add(K * T, 4);
        moe.add(E * T, 4); // the router's own scope, before the mixer: smaller than what follows
        moe.add(L * T, 4);
        moe.add(L * T, 2);
        moe.add(D * T, 2); // shared: MXFP8 x, its up and coded activation, its down
        moe.add(Sh * T, 4);
        moe.add(Sh * T, 2);
        moe.add(D * T, 4);
        moe.add(L * T, 4); // routed sum, its norm, the latent up
        moe.add(L * T, 2);
        moe.add(D * T, 4);
        moe.total += aligned(ops::nemochonk_mxfp4_experts_workspace_bytes(i32(L), i32(c.moe.expert_intermediate), i32(K), i32(T)));
    }
    const std::uint64_t coded = limits.columns() > static_cast<std::uint32_t>(ops::kNemochonkCodedColumns) ? aligned(c.coded_scratch_bytes) : 0;
    const std::uint64_t mixer = std::max(gdp.total, attention.total), ffn = std::max(dense.total, moe.total);
    std::uint64_t peak = block.total + std::max(mixer, ffn);
    if (mtp) {
        // The MTP layer over every column: its inputs (the gathered hidden, the embedding, two norms, their
        // concatenation and its coding, x, the attention norm, r, the FFN reads, the output: at most 12 [D, T]
        // BF16 and two [2D, T]) and the larger of its attention's and its MoE's scratch.
        Bytes inputs;
        for (int i = 0; i < 12; ++i) { inputs.add(D * T, 2); }
        inputs.add(2 * D * T, 2);
        inputs.add(2 * D * T, 2);
        peak = std::max(peak, inputs.total + std::max(attention.total, moe.total));
    }
    // The final read of each row's last position and the latent norm weights' FP32 copies live beside it; 8 MiB of
    // slack covers the alignment of what this count rounds differently.
    out.workspace = peak + coded + proj + aligned(D * L * 2) + (8ULL << 20);
    // The streams, the rows' last columns gathered for the readout, the logits, the call metadata (and its pinned
    // host twin, not device memory), the latent norms' FP32 copies.
    const std::uint64_t logit_columns = std::max<std::uint64_t>(L, limits.verify_columns());
    out.other = aligned(D * S * T * 4) + aligned(D * S * L * 4) + aligned(std::uint64_t(c.vocab_size) * logit_columns * 4) +
                aligned(metadata_ints(limits) * 4) + aligned(std::uint64_t(c.moe_blocks() + (mtp ? 1 : 0)) * c.moe.latent * 4);
    if (mtp) {
        // Every column's final hidden, each slot's last one and its verify row's, the drafts' logits (FP32 and their
        // BF16 copy for the argmax) and draft ids.
        out.other += aligned(D * T * 2) + aligned(D * L * 2) + aligned(D * limits.verify_columns() * 2) +
                     aligned(std::uint64_t(c.vocab_size) * L * 4) + aligned(std::uint64_t(c.vocab_size) * L * 2) +
                     aligned(std::uint64_t(kMaxDrafts) * L * 4);
    }
    return out;
}

namespace {

struct ReaderViews {
    Tensor logit, norm;
};
struct WriterViews {
    Tensor write, retention;
};
// A dense matrix as linear() takes it: BF16 through ops::linear, or coded (data set).
struct Matrix {
    Weight bf16;
    ops::NemochonkCodedMatrix coded;
};
struct GdpBlock {
    Tensor decay, beta; // [K, N] views
    Matrix query, key, value, gate, output;
    Tensor query_conv, key_conv, value_conv, a_log, dt_bias, output_norm;
    Tensor conv_states, states; // every slot's: BF16 [C, K-1, slots], FP32 [dk, dv, H, slots]
    ops::NemochonkGdpSnapshots snapshots; // MTP: each slot's verify columns but the last (empty without MTP)
};
struct DsaBlock {
    Tensor index_key, index_weights;
    Matrix query, key, value, output, index_query;
    Tensor index_query_norm, index_query_norm_bias, index_key_norm, index_key_norm_bias;
    dsa::DsaCache cache;
};
struct DenseBlock {
    Matrix up, down;
};
struct MoeBlock {
    ReaderViews shortcut;
    Tensor router, router_bias;
    Matrix latent_down, latent_up, shared_up, shared_down;
    Tensor latent_norm; // FP32 copy (rmsnorm_fp32 takes an FP32 gain)
    std::uint32_t bank = 0;
};
struct Block {
    ReaderViews attention_read;
    WriterViews attention_write;
    std::optional<GdpBlock> gdp;
    std::optional<DsaBlock> dsa;
    std::optional<ReaderViews> ffn_read;
    std::optional<WriterViews> ffn_write;
    std::optional<DenseBlock> dense;
    std::optional<MoeBlock> moe;
};

// The MTP draft layer's device views (forward.h, "MTP").
struct MtpLayer {
    Tensor embed_norm, hidden_norm, attention_norm, ffn_norm, final_norm;
    Matrix projection;
    DsaBlock dsa;
    MoeBlock moe;
};

// A checkpoint: one slot's GDP states at a position (every block's conv windows, then every block's recurrent
// states, each packed densely) and, with MTP, the slot's last final hidden.
struct NemochonkCheckpoint final : dsv4::ForwardCheckpoint::State {
    DeviceBuffer gdp;
    DeviceBuffer hidden;
    std::int32_t slot = 0;
    [[nodiscard]] std::size_t device_bytes() const noexcept override { return gdp.bytes + hidden.bytes; }
};

// The device views of one call's metadata (fixed addresses: views into the metadata block).
struct CallMetadata {
    Tensor tokens, col_slot, col_pos; // I32 [T]
    Tensor row_begin;                 // I32 [B + 1]
    Tensor row_slot;                  // I32 [B]
};

// The MTP pass's metadata: its T' columns (tokens = each position's next token, src = where its hidden comes from:
// a column of the call's hiddens, or -1 - slot for the slot's kept one) and, per row, the column whose hidden the
// slot keeps.
struct MtpMetadata {
    CallMetadata columns; // tokens, col_slot, col_pos [T']
    Tensor src;           // I32 [T']
    Tensor keep_src, keep_dst; // I32 [B]
};

} // namespace

struct Forward::Impl {
    const Model& model;
    dsv4::FileExpertSource* file = nullptr; // file-backed mode
    ResidentExperts* resident    = nullptr; // resident mode
    ForwardLimits limits;
    cudaStream_t stream;
    const TextConfig& config;
    ops::NemochonkGdpDims gdp_dims;
    ops::NemochonkMxfp4RecordGeometry record_geometry;

    std::vector<Block> blocks;
    Weight embedding;
    Tensor head; // BF16 [D, vocab], unless coded
    ops::NemochonkCodedMatrix coded_head;
    ReaderViews readout;
    // Every GDP block's conv windows and recurrent states, block after block (each block's conv windows of every
    // slot, then its recurrent states of every slot, `gdp_block_stride` bytes a block).
    DeviceBuffer gdp_state;
    std::uint64_t gdp_conv_slot = 0, gdp_state_slot = 0, gdp_conv_all = 0, gdp_block_stride = 0;
    DeviceBuffer dsa_state;   // every DSA block's stores
    DeviceBuffer latent_norms; // FP32 copies of the MoE blocks' latent norms
    DeviceBuffer streams_buffer, gather_buffer, logits_buffer;
    // The call metadata: filled on the host in `staging` (pinned), uploaded whole into `metadata` (one copy, fixed
    // addresses on both sides); `uploaded` marks the copy so the next call does not refill the staging under it.
    DeviceBuffer metadata;
    PinnedHostBuffer staging;
    cudaEvent_t uploaded = nullptr;
    std::int32_t* host_tokens = nullptr;
    std::int32_t *host_col_slot = nullptr, *host_col_pos = nullptr, *host_row_begin = nullptr, *host_row_slot = nullptr;
    DeviceArena workspace;
    Tensor logits;
    std::vector<std::int32_t> positions; // each slot's next position (-1: not valid after a failed call)
    CallShape shape;

    // MTP (limits.drafts > 0).
    std::optional<MtpLayer> mtp;
    DeviceBuffer mtp_state;                 // the MTP layer's DSA store
    DeviceBuffer hidden_all;                // BF16 [D, columns]: every column's final hidden of the last call
    DeviceBuffer hidden_kept;               // BF16 [D, slots]: each slot's hidden at its last position
    DeviceBuffer hidden_rows;               // BF16 [D, drafts + 1, slots]: each slot's verify row's hiddens
    DeviceBuffer gdp_snapshots;             // per GDP block: conv [C, K-1, drafts, slots] then states
    std::uint64_t snapshot_conv_bytes = 0, snapshot_block_stride = 0;
    DeviceBuffer draft_logits, draft_logits_bf16;
    DeviceBuffer draft_ids; // I32 [slots, kMaxDrafts], then each draft's probability, FP32 [slots, kMaxDrafts]
    std::int32_t *host_mtp_tokens = nullptr, *host_mtp_slot = nullptr, *host_mtp_pos = nullptr, *host_mtp_src = nullptr;
    std::int32_t *host_keep_src = nullptr, *host_keep_dst = nullptr, *host_draft_pos = nullptr;
    struct VerifyRow {
        std::int32_t start = -1, length = 0; // the slot's row in the last verify call (start -1: none)
    };
    std::vector<VerifyRow> verify_rows;
    bool verifying = false; // the call being run is a verify call (GDP snapshots on)

    bool profile = [] {
        const char* v = std::getenv("NINFER_NEMOCHONK_PROFILE");
        return v != nullptr && v[0] != '\0' && std::string(v) != "0";
    }();
    bool recording = false;
    // NINFER_NEMOCHONK_DUMP_STREAMS=<file>: the first single-row prefill call writes its wide residual streams after
    // the embedding and after every sublayer, for tools/nemochonk/check_streams.py (each sublayer against the
    // reference fed the same streams). Eager only; it synchronises after every sublayer.
    std::string dump_streams = [] {
        const char* v = std::getenv("NINFER_NEMOCHONK_DUMP_STREAMS");
        return std::string(v != nullptr ? v : "");
    }();
    // Call graphs (resident mode): one per shape, captured on the shape's second call and replayed after. Decode and
    // verify calls by rows, columns and longest row (a decode call: columns = rows), draft calls by rows and depth. How
    // the columns fall on the rows is device metadata. Beyond kMaxVerifyGraphs a new verify shape runs eagerly.
    bool graphs = false;
    struct CallGraph {
        bool warmed          = false; // an eager call of this shape has run
        cudaGraphExec_t exec = nullptr;
    };
    static constexpr std::size_t kMaxVerifyGraphs = 24;
    std::array<CallGraph, kMaxSlots> decode_graphs{};
    std::map<std::array<std::int32_t, 3>, CallGraph> verify_graphs;
    std::array<std::array<CallGraph, kMaxDrafts>, kMaxSlots> draft_graphs{};
    cudaStream_t capture_stream = nullptr;
    std::uint64_t warmup_calls = 0;
    bool graphed = false; // the last call ran as a graph
    static constexpr int kStages = 6;
    double stage_seconds[kStages] = {};
    std::int64_t stage_calls       = 0;
    std::chrono::steady_clock::time_point mark;
    void begin() {
        if (!recording) { return; }
        cudaStreamSynchronize(stream);
        mark = std::chrono::steady_clock::now();
    }
    void end(int stage) {
        if (!recording) { return; }
        cudaStreamSynchronize(stream);
        stage_seconds[stage] += std::chrono::duration<double>(std::chrono::steady_clock::now() - mark).count();
    }

    Tensor view(WeightId id, std::initializer_list<std::int32_t> shape) const { return weight_tensor(model.weight(id).view, shape); }

    // A DSA block's views of its weights, its store at `p` (dsa_store_bytes of max_context x slots positions).
    DsaBlock dsa_block(const DsaWeights& a, std::byte* p) const {
        const TextConfig& c = config;
        const std::uint64_t N = limits.max_context * std::uint64_t(limits.slots), d = c.attention.head_dim,
                            scales = (d + dsa::kDsaQuantBlock - 1) / dsa::kDsaQuantBlock;
        const std::int32_t L = i32(limits.slots), cap = i32(limits.max_context);
        DsaBlock out;
        out.query                 = linear_weight(a.query);
        out.key                   = linear_weight(a.key);
        out.value                 = linear_weight(a.value);
        out.output                = linear_weight(a.output);
        out.index_query           = linear_weight(a.index_query);
        out.index_key             = matrix(a.index_key);
        out.index_weights         = matrix(a.index_weights);
        out.index_query_norm      = vector(a.index_query_norm);
        out.index_query_norm_bias = vector(a.index_query_norm_bias);
        out.index_key_norm        = vector(a.index_key_norm);
        out.index_key_norm_bias   = vector(a.index_key_norm_bias);
        out.cache.k       = Tensor(p, DType::FP8_E4M3FN, {i32(d), cap, L});
        p += aligned(d * N);
        out.cache.v       = Tensor(p, DType::FP8_E4M3FN, {i32(d), cap, L});
        p += aligned(d * N);
        out.cache.k_scale = Tensor(p, DType::FP32, {i32(scales), cap, L});
        p += aligned(scales * N * 4);
        out.cache.v_scale = Tensor(p, DType::FP32, {i32(scales), cap, L});
        p += aligned(scales * N * 4);
        out.cache.index_k = Tensor(p, DType::FP8_E4M3FN, {i32(c.indexer.head_dim), cap, L});
        p += aligned(std::uint64_t(c.indexer.head_dim) * N);
        out.cache.index_scale = Tensor(p, DType::FP32, {cap, L});
        return out;
    }

    // A MoE block's views; its latent norm's FP32 copy at `latent_norm` (queued on the stream).
    MoeBlock moe_block(const MoeWeights& mw, std::byte* latent_norm, std::uint32_t bank) const {
        MoeBlock out;
        if (mw.shortcut.logit.valid()) { out.shortcut = reader(mw.shortcut); } else { out.shortcut.norm = vector(mw.shortcut.norm); }
        out.router      = matrix(mw.router);
        out.router_bias = vector(mw.router_bias);
        out.latent_down = linear_weight(mw.latent_down);
        out.latent_up   = linear_weight(mw.latent_up);
        out.shared_up   = linear_weight(mw.shared_up);
        out.shared_down = linear_weight(mw.shared_down);
        out.latent_norm = Tensor(latent_norm, DType::FP32, {i32(config.moe.latent)});
        ops::cast_bf16_to_fp32(vector(mw.latent_norm), out.latent_norm, stream);
        out.bank = bank;
        return out;
    }
    // A weight [rows, K] as the projections take it: BF16 [K, rows].
    Tensor matrix(WeightId id) const {
        const auto& shape = model.weight(id).view.shape;
        return weight_tensor(model.weight(id).view, {i32(shape.at(1)), i32(shape.at(0))});
    }
    // A dense matrix [rows, K] as linear() takes it: coded, or BF16 (ops::linear's registered NemoChonk shapes, else its generic route).
    Matrix linear_weight(WeightId id) const {
        const auto* coded = model.coded(id);
        return coded != nullptr ? Matrix{.coded = *coded} : Matrix{.bf16 = native_weight(model.weight(id).view)};
    }
    Tensor vector(WeightId id) const { return weight_tensor(model.weight(id).view, {i32(model.weight(id).view.shape.at(0))}); }
    ReaderViews reader(const ReaderWeights& w) const { return {vector(w.logit), vector(w.norm)}; }
    WriterViews writer(const WriterWeights& w) const { return {vector(w.write_logit), vector(w.retention_logit)}; }

    Impl(const Model& m, dsv4::FileExpertSource* f, ResidentExperts* r, ForwardLimits l, cudaStream_t s)
        : model(m), file(f), resident(r), limits(l), stream(s), config(m.config()), workspace(forward_bytes(m.config(), l).workspace) {
        const TextConfig& c = config;
        check_kernel_support(c);
        if (limits.max_chunk < 1 || limits.max_chunk > kMaxChunk || limits.max_context < 1 || limits.slots < 1 || limits.slots > kMaxSlots) {
            throw std::invalid_argument("nemochonk forward: max_chunk must be in [1, 2048], max_context positive and slots in [1, 8]");
        }
        if (std::uint64_t(limits.max_context) * limits.slots > 0x7FFFFFFFULL) {
            throw std::invalid_argument("nemochonk forward: max_context times slots must stay below 2^31");
        }
        gdp_dims = gdp_dims_of(c);
        positions.assign(limits.slots, 0);
        const bool with_mtp = limits.drafts != 0;
        if (with_mtp) {
            if (limits.drafts > kMaxDrafts) { throw std::invalid_argument("nemochonk forward: at most 4 drafts a verify row"); }
            if (resident == nullptr) { throw std::invalid_argument("nemochonk forward: MTP needs resident experts"); }
            if (!model.weights().mtp) { throw std::invalid_argument("nemochonk forward: MTP needs the model loaded with its MTP layer"); }
        }
        if (c.moe_blocks() != 0) {
            const std::uint64_t shape[3] = {c.moe.experts, c.moe.latent, c.moe.expert_intermediate};
            record_geometry = ops::nemochonk_mxfp4_record_geometry(weight_geometry(QType::MXFP4, QuantLayout::Mxfp4UpDownRecord, shape));
            if (model.expert_banks().size() != c.moe_blocks() + (model.weights().mtp ? 1 : 0)) {
                throw std::invalid_argument("nemochonk forward: one expert bank per MoE block (and the MTP layer's) is required");
            }
            for (const auto& bank : model.expert_banks()) {
                if (bank.record_stride == 0 || bank.experts != c.moe.experts) { throw std::invalid_argument("nemochonk forward: an expert bank does not match the config"); }
            }
        }

        // State: one block for the GDP states (a slot's slices are two strided copies), one for the DSA stores.
        const std::int32_t C = i32(c.gdp.conv_channels()), Kc = i32(c.gdp.conv_kernel - 1), L = i32(limits.slots);
        gdp_conv_slot    = gdp_conv_slot_bytes(c);
        gdp_state_slot   = gdp_state_slot_bytes(c);
        gdp_conv_all     = aligned(gdp_conv_slot * limits.slots);
        gdp_block_stride = gdp_conv_all + aligned(gdp_state_slot * limits.slots);
        if (c.gdp_blocks() != 0) {
            gdp_state = DeviceBuffer(gdp_block_stride * c.gdp_blocks());
            cuda_ok(cudaMemsetAsync(gdp_state.p, 0, gdp_state.bytes, stream), "GDP state zero");
        }
        const std::uint64_t dsa_bytes = dsa_store_bytes(c, limits.max_context * std::uint64_t(limits.slots));
        if (c.dsa_blocks() != 0) { dsa_state = DeviceBuffer(dsa_bytes * c.dsa_blocks()); }
        const std::uint64_t latent_stride = aligned(std::uint64_t(c.moe.latent) * 4);
        if (c.moe_blocks() != 0) { latent_norms = DeviceBuffer(latent_stride * (c.moe_blocks() + (with_mtp ? 1 : 0))); }
        if (with_mtp && c.gdp_blocks() != 0) {
            snapshot_conv_bytes   = aligned(gdp_conv_slot * limits.drafts * limits.slots);
            snapshot_block_stride = snapshot_conv_bytes + aligned(gdp_state_slot * limits.drafts * limits.slots);
            gdp_snapshots         = DeviceBuffer(snapshot_block_stride * c.gdp_blocks());
        }

        const TextWeights& w = model.weights();
        for (std::size_t b = 0; b < c.blocks.size(); ++b) {
            const BlockPlan& plan  = c.blocks[b];
            const BlockWeights& bw = w.blocks[b];
            Block block;
            block.attention_read  = reader(bw.attention_read);
            block.attention_write = writer(bw.attention_write);
            if (bw.gdp) {
                const GdpWeights& g = *bw.gdp;
                GdpBlock out;
                out.decay       = matrix(g.decay);
                out.beta        = matrix(g.beta);
                out.query       = linear_weight(g.query);
                out.key         = linear_weight(g.key);
                out.value       = linear_weight(g.value);
                out.gate        = linear_weight(g.gate);
                out.output      = linear_weight(g.output);
                out.query_conv  = matrix(g.query_conv); // [rows, K] stored: [K, rows] as the kernel reads it
                out.key_conv    = matrix(g.key_conv);
                out.value_conv  = matrix(g.value_conv);
                out.a_log       = vector(g.a_log);
                out.dt_bias     = vector(g.dt_bias);
                out.output_norm = vector(g.output_norm);
                auto* base      = static_cast<std::byte*>(gdp_state.p) + plan.mixer_index * gdp_block_stride;
                out.conv_states = Tensor(base, DType::BF16, {C, Kc, L});
                out.states      = Tensor(base + gdp_conv_all, DType::FP32, {i32(c.gdp.key_dim), i32(c.gdp.value_dim), i32(c.gdp.heads), L});
                if (with_mtp) {
                    auto* snap = static_cast<std::byte*>(gdp_snapshots.p) + plan.mixer_index * snapshot_block_stride;
                    const std::int32_t cols = i32(limits.drafts);
                    out.snapshots.conv   = Tensor(snap, DType::BF16, {C, Kc, cols, L});
                    out.snapshots.states = Tensor(snap + snapshot_conv_bytes, DType::FP32,
                                                  {i32(std::uint64_t(c.gdp.key_dim) * c.gdp.value_dim), i32(c.gdp.heads), cols, L});
                }
                block.gdp      = out;
            }
            if (bw.dsa) { block.dsa = dsa_block(*bw.dsa, static_cast<std::byte*>(dsa_state.p) + plan.mixer_index * dsa_bytes); }
            if (bw.ffn_read) { block.ffn_read = reader(*bw.ffn_read); }
            if (bw.ffn_write) { block.ffn_write = writer(*bw.ffn_write); }
            if (bw.dense) { block.dense = DenseBlock{linear_weight(bw.dense->up), linear_weight(bw.dense->down)}; }
            if (bw.moe) { block.moe = moe_block(*bw.moe, static_cast<std::byte*>(latent_norms.p) + plan.moe_index * latent_stride, plan.moe_index); }
            blocks.push_back(std::move(block));
        }
        embedding = native_weight(model.weight(w.token_embedding).view);
        if (const auto* coded = model.coded(w.output_head)) {
            coded_head = *coded;
        } else {
            head = matrix(w.output_head);
        }
        readout   = reader(w.readout);

        const std::int32_t D = i32(c.hidden_size), S = i32(c.streams), T = i32(limits.columns());
        if (with_mtp) {
            const MtpWeights& mw = *w.mtp;
            MtpLayer layer;
            layer.embed_norm     = vector(mw.embed_norm);
            layer.hidden_norm    = vector(mw.hidden_norm);
            layer.attention_norm = vector(mw.attention_norm);
            layer.ffn_norm       = vector(mw.ffn_norm);
            layer.final_norm     = vector(mw.final_norm);
            layer.projection     = linear_weight(mw.projection);
            mtp_state            = DeviceBuffer(dsa_bytes);
            layer.dsa            = dsa_block(mw.dsa, static_cast<std::byte*>(mtp_state.p));
            layer.moe            = moe_block(mw.moe, static_cast<std::byte*>(latent_norms.p) + c.moe_blocks() * latent_stride, c.moe_blocks());
            mtp                  = layer;
            hidden_all           = DeviceBuffer(std::size_t(D) * T * 2);
            hidden_kept          = DeviceBuffer(std::size_t(D) * L * 2);
            hidden_rows          = DeviceBuffer(std::size_t(D) * limits.verify_columns() * 2);
            draft_logits         = DeviceBuffer(std::size_t(c.vocab_size) * L * 4);
            draft_logits_bf16    = DeviceBuffer(std::size_t(c.vocab_size) * L * 2);
            draft_ids            = DeviceBuffer(std::size_t(kMaxDrafts) * L * 4 * 2);
            cuda_ok(cudaMemsetAsync(hidden_kept.p, 0, hidden_kept.bytes, stream), "MTP hidden zero");
        }
        verify_rows.assign(limits.slots, {});
        streams_buffer = DeviceBuffer(std::size_t(D) * S * T * 4);
        gather_buffer  = DeviceBuffer(std::size_t(D) * S * L * 4);
        logits_buffer  = DeviceBuffer(std::size_t(c.vocab_size) * std::max<std::uint32_t>(limits.slots, limits.verify_columns()) * 4);
        logits         = Tensor(logits_buffer.p, DType::FP32, {i32(c.vocab_size), 1});
        const std::size_t ints = metadata_ints(limits);
        metadata       = DeviceBuffer(ints * 4);
        staging        = PinnedHostBuffer(ints * 4);
        host_tokens    = static_cast<std::int32_t*>(staging.data());
        host_col_slot  = host_tokens + T;
        host_col_pos   = host_col_slot + T;
        host_row_begin = host_col_pos + T;
        host_row_slot  = host_row_begin + L + 1;
        if (with_mtp) {
            host_mtp_tokens = host_row_slot + L;
            host_mtp_slot   = host_mtp_tokens + T;
            host_mtp_pos    = host_mtp_slot + T;
            host_mtp_src    = host_mtp_pos + T;
            host_keep_src   = host_mtp_src + T;
            host_keep_dst   = host_keep_src + L;
            host_draft_pos  = host_keep_dst + L;
        }
        std::fill(host_tokens, host_tokens + ints, 0);
        cuda_ok(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming), "metadata event");
        if (resident != nullptr) {
            const char* v = std::getenv("NINFER_NEMOCHONK_GRAPHS");
            graphs        = !profile && (v == nullptr || std::string(v) != "0");
            if (graphs) { cuda_ok(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking), "capture stream"); }
        }
        cuda_ok(cudaStreamSynchronize(stream), "latent norm copies");
    }

    ~Impl() {
        each_graph([](CallGraph& g) {
            if (g.exec != nullptr) { (void)cudaGraphExecDestroy(g.exec); }
        });
        if (capture_stream != nullptr) { (void)cudaStreamDestroy(capture_stream); }
        if (uploaded != nullptr) { (void)cudaEventDestroy(uploaded); }
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    template <class Visit> void each_graph(const Visit& visit) {
        for (CallGraph& g : decode_graphs) { visit(g); }
        for (auto& [shape_key, g] : verify_graphs) { visit(g); }
        for (auto& depths : draft_graphs) {
            for (CallGraph& g : depths) { visit(g); }
        }
    }
    // The graph of a decode or verify call of this shape (null: it runs eagerly).
    CallGraph* step_graph(const CallShape& call, bool verify) {
        if (!verify) { return &decode_graphs[std::size_t(call.rows - 1)]; }
        const std::array<std::int32_t, 3> key{call.rows, call.columns, call.max_len};
        const auto found = verify_graphs.find(key);
        if (found != verify_graphs.end()) { return &found->second; }
        return verify_graphs.size() < kMaxVerifyGraphs ? &verify_graphs[key] : nullptr;
    }

    // Runs `body`, which enqueues a call's device work on this->stream: as its shape's graph, or eagerly without one and
    // for the shape's first call.
    template <class Body> void launch(CallGraph* graph, const Body& body) {
        if (graph == nullptr || !graph->warmed) {
            body();
            if (graph != nullptr) {
                graph->warmed = true;
                ++warmup_calls;
            }
            return;
        }
        cudaStream_t work = stream;
        if (graph->exec == nullptr) {
            // Captured on the capture stream (the work stream may be the legacy default stream, which cannot be
            // captured); the methods enqueue on `stream`, swapped for the capture.
            ++warmup_calls;
            cudaGraph_t captured = nullptr;
            cuda_ok(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeRelaxed), "graph capture begin");
            stream = capture_stream;
            try {
                body();
            } catch (...) {
                stream = work;
                resident->settle_prefetch(capture_stream); // the capture cannot end with its copy stream forked
                cudaGraph_t partial = nullptr;
                (void)cudaStreamEndCapture(capture_stream, &partial);
                if (partial != nullptr) { (void)cudaGraphDestroy(partial); }
                (void)cudaGetLastError();
                throw;
            }
            stream             = work;
            cudaError_t status = cudaStreamEndCapture(capture_stream, &captured);
            if (status == cudaSuccess) { status = cudaGraphInstantiate(&graph->exec, captured, cudaGraphInstantiateFlagUseNodePriority); }
            if (captured != nullptr) { (void)cudaGraphDestroy(captured); }
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
                graph->exec = nullptr;
                throw std::runtime_error(std::string("nemochonk forward: CUDA graph capture failed: ") + cudaGetErrorString(status) +
                                         " (NINFER_NEMOCHONK_GRAPHS=0 decodes without graphs)");
            }
        }
        cuda_ok(cudaGraphLaunch(graph->exec, work), "graph launch");
        graphed = true;
    }

    // The device views of a call of T columns in B rows (the same addresses every call).
    CallMetadata views(std::int32_t T, std::int32_t B) const {
        auto* base = static_cast<std::int32_t*>(metadata.p);
        const std::int32_t cols = i32(limits.columns()), L = i32(limits.slots);
        return {Tensor(base, DType::I32, {T}), Tensor(base + cols, DType::I32, {T}), Tensor(base + 2 * cols, DType::I32, {T}),
                Tensor(base + 3 * cols, DType::I32, {B + 1}), Tensor(base + 3 * cols + L + 1, DType::I32, {B})};
    }

    // The device views of the MTP pass's metadata: T' columns, B rows (the same addresses every call).
    MtpMetadata mtp_views(std::int32_t Tm, std::int32_t B) const {
        auto* base = static_cast<std::int32_t*>(metadata.p) + (host_mtp_tokens - host_tokens);
        const std::int32_t cols = i32(limits.columns()), L = i32(limits.slots);
        MtpMetadata out;
        out.columns.tokens   = Tensor(base, DType::I32, {Tm});
        out.columns.col_slot = Tensor(base + cols, DType::I32, {Tm});
        out.columns.col_pos  = Tensor(base + 2 * cols, DType::I32, {Tm});
        out.src              = Tensor(base + 3 * cols, DType::I32, {Tm});
        out.keep_src         = Tensor(base + 4 * cols, DType::I32, {B});
        out.keep_dst         = Tensor(base + 4 * cols + L, DType::I32, {B});
        return out;
    }
    // Draft step k's positions [B] (device).
    Tensor draft_positions(std::int32_t k, std::int32_t B) const {
        auto* base = static_cast<std::int32_t*>(metadata.p) + (host_draft_pos - host_tokens);
        return Tensor(base + k * i32(limits.slots), DType::I32, {B});
    }

    // out FP32 [sum rows, T] = the weights (BF16 [K, rows_i], concatenated) by x BF16 [K, T].
    void project(const Tensor& x, std::initializer_list<const Tensor*> weights, Tensor& out) {
        const std::span<const Tensor* const> w(weights.begin(), weights.size());
        if (tensor_cores(x.ne[0], x.ne[1])) {
            const Tensor* inputs[] = {&x};
            ops::projection_tc_fp32(inputs, w, out, workspace, stream);
        } else {
            ops::projection_fp32(x, w, out, stream);
        }
    }

    // out FP32 [vocab, T] = the head of BF16 h [D, T]. The coded head takes up to 16 columns a launch (a verify call of
    // eight lanes has 40).
    void head_logits(const Tensor& h, Tensor& out) {
        if (coded_head.data == nullptr) {
            project(h, {&head}, out);
            return;
        }
        for (std::int32_t at = 0; at < h.ne[1]; at += ops::kNemochonkCodedColumns) {
            const std::int32_t n = std::min(ops::kNemochonkCodedColumns, h.ne[1] - at);
            Tensor part          = out.slice(1, at, n);
            ops::nemochonk_coded_head(h.slice(1, at, n), coded_head, part, stream);
        }
    }

    // A projection whose consumer takes BF16: the FP32 result rounded once.
    Tensor project_bf16(const Tensor& x, std::initializer_list<const Tensor*> weights) {
        std::int32_t rows = 0;
        for (const Tensor* t : weights) { rows += t->ne[1]; }
        Tensor wide = workspace.alloc(DType::FP32, {rows, x.ne[1]});
        project(x, weights, wide);
        Tensor out = workspace.alloc(DType::BF16, {rows, x.ne[1]});
        ops::cast_fp32_to_bf16(wide, out, stream);
        return out;
    }

    // out BF16 [N, T] = W x through the BF16 linear registry: one weight read for every column at decode widths,
    // tensor-core tiles for prefill, BF16 outputs as vLLM serves them.
    // A coded matrix gives the same bits: its kernel up to 16 columns, else decoded into the workspace first.
    Tensor linear(const Tensor& x, const Matrix& w) {
        const ops::NemochonkCodedMatrix& m = w.coded;
        Tensor out = workspace.alloc(DType::BF16, {m.data != nullptr ? m.n : w.bf16.n, x.ne[1]});
        if (m.data == nullptr) {
            ops::linear(x, w.bf16, out, stream);
        } else if (x.ne[1] <= ops::kNemochonkCodedColumns) {
            ops::nemochonk_coded_linear(x, m, out, stream);
        } else {
            auto scope    = workspace.scope();
            Tensor matrix = workspace.alloc(DType::BF16, {m.k, m.n});
            ops::nemochonk_decode(m, matrix, stream);
            const std::uint64_t shape[2] = {std::uint64_t(m.n), std::uint64_t(m.k)};
            const WeightParent parent{.geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape), .data = static_cast<const std::byte*>(matrix.data)};
            ops::linear(x, native_weight(WeightView{{shape[0], shape[1]}, {{&parent, 0, parent.geometry.elements}}}), out, stream);
        }
        return out;
    }

    // The trained MXFP8 coding of an activation (BF16 or FP32 in), as BF16 (exact).
    Tensor mxfp8(const Tensor& x) {
        Tensor out = workspace.alloc(DType::BF16, {x.ne[0], x.ne[1]});
        ops::nemochonk_mxfp8_fake_quant(x, out, stream);
        return out;
    }

    // Rows [begin, begin + n) of a [rows, T] tensor, keeping its column stride.
    static Tensor rows(const Tensor& t, std::int32_t begin, std::int32_t n) { return t.slice(0, begin, n); }

    Tensor gdp(GdpBlock& g, const Tensor& x, const CallMetadata& meta) {
        const TextConfig& c = config;
        const std::int32_t T = x.ne[1];
        const std::int32_t go = i32(c.gdp.output_rows()), h = i32(c.gdp.heads), hb = i32(std::uint64_t(c.gdp.heads) * c.gdp.householder);
        // The GDP inputs (BF16 linears of x, unquantized): the four wide ones through the registry, the decay and beta
        // controls (24 + 72 rows) as one exact FP32 projection rounded to BF16.
        const Tensor q_in = linear(x, g.query), k_in = linear(x, g.key), v_in = linear(x, g.value), gate = linear(x, g.gate);
        Tensor controls = project_bf16(x, {&g.decay, &g.beta});
        const Tensor decay = rows(controls, 0, h), beta = rows(controls, h, hb);
        Tensor o = workspace.alloc(DType::FP32, {go, T});
        {
            const std::size_t bytes = ops::nemochonk_gdp_workspace_bytes(gdp_dims, T, shape.rows, shape.max_len);
            auto scope              = workspace.scope();
            Tensor scratch          = bytes != 0 ? workspace.alloc(DType::U8, {i32(bytes)}) : Tensor{};
            ops::nemochonk_gdp(q_in, k_in, v_in, g.query_conv, g.key_conv, g.value_conv, decay, beta, g.a_log, g.dt_bias, gdp_dims,
                               meta.row_begin, meta.row_slot, shape.max_len, g.conv_states, g.states, o, scratch, stream,
                               verifying ? &g.snapshots : nullptr);
        }
        Tensor gated = workspace.alloc(DType::BF16, {go, T});
        ops::nemochonk_gdp_gated_norm(o, gate, g.output_norm, h, c.rms_norm_eps, gated, stream);
        return linear(gated, g.output);
    }

    // A DSA block's stores of its columns: K and V (the MXFP8 linears of x coded MXFP8) and the indexer keys.
    void attention_store(DsaBlock& a, const Tensor& x, const Tensor& xq, const CallMetadata& meta) {
        const TextConfig& c = config;
        const std::int32_t T = x.ne[1];
        auto scope = workspace.scope();
        const Tensor k = linear(xq, a.key), v = linear(xq, a.value);
        // The indexer's key (128 rows of x): an exact FP32 projection rounded to BF16, contiguous for its LayerNorm.
        const Tensor ik = project_bf16(x, {&a.index_key});
        Tensor ki       = workspace.alloc(DType::BF16, {i32(c.indexer.head_dim), T});
        ops::layer_norm(ik, a.index_key_norm, a.index_key_norm_bias, c.indexer.norm_eps, ki, stream);
        dsa::dsa_store(k, v, ki, meta.col_slot, meta.col_pos, a.cache, stream);
    }

    Tensor attention(DsaBlock& a, const Tensor& x, const CallMetadata& meta) {
        const TextConfig& c = config;
        const std::int32_t T = x.ne[1], D = i32(c.hidden_size), d = i32(c.attention.head_dim), H = i32(c.attention.heads);
        const float eps = c.indexer.norm_eps;
        // The MXFP8 linears read x coded MXFP8; the indexer's BF16 key and head-weights projections read x itself.
        const Tensor xq = mxfp8(x);
        Tensor q        = linear(xq, a.query);
        attention_store(a, x, xq, meta);
        const Tensor wi = project_bf16(x, {&a.index_weights});
        // The indexer query: Wq_b (MXFP8) of LayerNorm(x; q_input_norm).
        Tensor qn = workspace.alloc(DType::BF16, {D, T});
        ops::layer_norm(x, a.index_query_norm, a.index_query_norm_bias, eps, qn, stream);
        Tensor qi_flat = linear(mxfp8(qn), a.index_query);
        const Tensor qi = Tensor(qi_flat.data, DType::BF16, {i32(c.indexer.head_dim), i32(c.indexer.heads), T});
        Tensor indices  = workspace.alloc(DType::I32, {i32(c.indexer.top_k), T});
        Tensor counts   = workspace.alloc(DType::I32, {T});
        {
            // max_keys: the call's own bound, or the capacity for a decode graph (run() sets shape.max_keys).
            const std::size_t bytes = dsa::dsa_select_workspace_bytes(select_rows(T, limits.max_context), shape.max_keys);
            auto scope              = workspace.scope();
            Tensor scratch          = workspace.alloc(DType::U8, {i32(bytes)});
            dsa::dsa_select(qi, wi, a.cache, meta.col_slot, meta.col_pos, i32(c.indexer.top_k), shape.max_keys, scratch, indices, counts,
                            stream, shape.column_order);
        }
        Tensor context = workspace.alloc(DType::BF16, {d * H, T});
        {
            const std::size_t bytes = std::max<std::size_t>(dsa::dsa_attention_workspace_bytes(T, i32(c.indexer.top_k), shape.column_order), 1);
            auto scope              = workspace.scope();
            Tensor scratch          = workspace.alloc(DType::U8, {i32(bytes)});
            const Tensor qh         = Tensor(q.data, DType::BF16, {d, H, T});
            dsa::dsa_attention(qh, a.cache, meta.col_slot, indices, counts, scratch, context, stream, shape.column_order);
        }
        return linear(mxfp8(context), a.output);
    }

    // relu(c tanh(W_up q(x) / c))^2, coded MXFP8, through W_down: the dense FFN and the shared expert.
    Tensor relu2_ffn(const Tensor& x, const Matrix& up, const Matrix& down) {
        Tensor h = linear(mxfp8(x), up);
        ops::nemochonk_relu2_clamp(h, config.relu2_clamp, h, stream);
        return linear(mxfp8(h), down);
    }

    struct Route {
        Tensor ids, weights; // [K, T]
    };
    // The router of a MoE block, which reads the pre-mixer shortcut stream: run before the block's mixer, so that the
    // records it chose can start their way into VRAM while the mixer runs (resident experts, inclusive placement).
    Route route(MoeBlock& m, const Tensor& xs) {
        const TextConfig& c = config;
        const std::int32_t T = xs.ne[1], E = i32(c.moe.experts), K = i32(c.moe.top_k);
        // Resident mode: the ids land in the route log (fixed addresses, downloaded after the call for the placement
        // policy) and the experts read the bank's always-complete table: nothing goes to the host.
        Tensor ids     = resident != nullptr ? resident->route_ids(m.bank, T) : workspace.alloc(DType::I32, {K, T});
        Tensor weights = workspace.alloc(DType::FP32, {K, T});
        {
            auto scope    = workspace.scope();
            Tensor router = workspace.alloc(DType::FP32, {E, T});
            project(xs, {&m.router}, router);
            ops::nemochonk_moe_route(router, m.router_bias, K, c.moe.routed_scale, ids, weights, stream);
        }
        if (resident != nullptr) { resident->prefetch(m.bank, ids, stream); }
        return {ids, weights};
    }

    // Guesses the next block's route a block early, from the streams as they are before this block writes them, and
    // starts its copies (ResidentExperts::guess). The next block's router still decides what is read.
    void guess(MoeBlock& next, const Tensor& streams) {
        auto scope           = workspace.scope();
        const std::int32_t T = streams.ne[2];
        const Tensor xs      = read(streams, next.shortcut);
        Tensor ids           = resident->guess_ids(next.bank, T);
        Tensor weights       = workspace.alloc(DType::FP32, {ids.ne[0], T});
        Tensor router        = workspace.alloc(DType::FP32, {i32(config.moe.experts), T});
        project(xs, {&next.router}, router);
        ops::nemochonk_moe_route(router, next.router_bias, ids.ne[0], config.moe.routed_scale, ids, weights, stream);
        resident->guess(next.bank, ids, stream);
    }

    Tensor moe(MoeBlock& m, const Tensor& xf, const Tensor& xs, const Route& chosen) {
        const TextConfig& c = config;
        const std::int32_t T = xf.ne[1], E = i32(c.moe.experts), K = i32(c.moe.top_k);
        const Tensor &ids = chosen.ids, &weights = chosen.weights;
        if (resident != nullptr) {
            resident->fault_in(m.bank, ids, stream); // partial residency: routed records still in the file
            Tensor z      = linear(xs, m.latent_down);
            Tensor shared = relu2_ffn(xf, m.shared_up, m.shared_down);
            return routed(m, z, ids, weights, resident->stage(m.bank, ids, stream), shared);
        }
        auto& experts       = *file;
        const auto* id_data = static_cast<const std::int32_t*>(ids.data);
        // The ids start their way to the host; the shared expert and the latent projection are queued before the
        // expert source waits for them, so they run while it reads records from the file.
        experts.begin(m.bank, id_data, K * T, stream);
        Tensor z = linear(xs, m.latent_down);
        Tensor shared = relu2_ffn(xf, m.shared_up, m.shared_down);
        // Profiled apart from the FFN stage it interrupts (stage 3 resumes after it).
        end(3);
        begin();
        const std::uint8_t* const* records = experts.prepare_pointers(m.bank, id_data, K * T, stream);
        end(4);
        begin();
        return routed(m, z, ids, weights, Tensor(const_cast<std::uint8_t**>(records), DType::I64, {E}), shared);
    }

    // The routed experts of the latent z through `record_ptrs` (I64 [E]), normed, projected up, plus the shared expert.
    Tensor routed(MoeBlock& m, const Tensor& z, const Tensor& ids, const Tensor& weights, const Tensor& record_ptrs, const Tensor& shared) {
        const TextConfig& c = config;
        const std::int32_t T = z.ne[1], L = i32(c.moe.latent);
        Tensor r = workspace.alloc(DType::FP32, {L, T});
        ops::nemochonk_mxfp4_experts(z, ids, weights, record_ptrs, record_geometry, c.relu2_clamp, true, r, workspace, stream);
        Tensor rn = workspace.alloc(DType::BF16, {L, T});
        ops::rmsnorm_fp32(r, &m.latent_norm, c.rms_norm_eps, rn, stream);
        Tensor y = linear(rn, m.latent_up);
        ops::residual_add(shared, y, stream);
        return y;
    }

    Tensor norm(const Tensor& x, const Tensor& weight) {
        Tensor out = workspace.alloc(DType::BF16, {x.ne[0], x.ne[1]});
        ops::rmsnorm(x, weight, config.rms_norm_eps, false, out, stream);
        return out;
    }

    // The MTP layer's input x = W [norm(embed(tokens)); norm(hidden)] (BF16 [D, T']).
    Tensor mtp_input(const Tensor& hidden, const Tensor& tokens) {
        const std::int32_t D = i32(config.hidden_size), T = hidden.ne[1];
        Tensor emb = workspace.alloc(DType::BF16, {D, T});
        ops::embedding(tokens, embedding, emb, stream);
        const Tensor ne = norm(emb, mtp->embed_norm), nh = norm(hidden, mtp->hidden_norm);
        Tensor cat      = workspace.alloc(DType::BF16, {2 * D, T});
        const std::size_t half = std::size_t(D) * 2;
        cuda_ok(cudaMemcpy2DAsync(cat.data, 2 * half, ne.data, half, half, std::size_t(T), cudaMemcpyDeviceToDevice, stream), "MTP input");
        cuda_ok(cudaMemcpy2DAsync(static_cast<std::byte*>(cat.data) + half, 2 * half, nh.data, half, half, std::size_t(T),
                                  cudaMemcpyDeviceToDevice, stream),
                "MTP input");
        return linear(mxfp8(cat), mtp->projection);
    }

    // The MTP pass of a call: the MTP layer's K/V and indexer keys at its T' positions (forward.h, "MTP").
    void mtp_store(const MtpMetadata& m) {
        auto scope = workspace.scope();
        const std::int32_t D = i32(config.hidden_size), Tm = m.src.ne[0];
        Tensor hidden = workspace.alloc(DType::BF16, {D, Tm});
        const Tensor all(hidden_all.p, DType::BF16, {D, i32(limits.columns())}), kept(hidden_kept.p, DType::BF16, {D, i32(limits.slots)});
        ops::nemochonk_copy_columns(all, kept, m.src, nullptr, hidden, stream);
        const Tensor x  = mtp_input(hidden, m.columns.tokens);
        const Tensor xa = norm(x, mtp->attention_norm);
        attention_store(mtp->dsa, xa, mxfp8(xa), m.columns);
    }

    // The whole MTP layer over T' columns (a draft step): its final hidden h' (BF16 [D, T']).
    Tensor mtp_layer(const Tensor& hidden, const Tensor& tokens, const CallMetadata& meta) {
        Tensor x  = mtp_input(hidden, tokens);
        // The router reads the layer's input, so its records can start their way into VRAM while the attention runs.
        const Tensor xs    = norm(x, mtp->moe.shortcut.norm);
        const Route chosen = route(mtp->moe, xs);
        Tensor r  = workspace.alloc(DType::BF16, {x.ne[0], x.ne[1]});
        cuda_ok(cudaMemcpyAsync(r.data, x.data, x.bytes(), cudaMemcpyDeviceToDevice, stream), "MTP residual");
        {
            auto scope     = workspace.scope();
            const Tensor a = attention(mtp->dsa, norm(x, mtp->attention_norm), meta);
            ops::residual_add(a, r, stream);
        }
        Tensor f;
        {
            const Tensor xf = norm(r, mtp->ffn_norm);
            f = moe(mtp->moe, xf, xs, chosen);
        }
        ops::residual_add(r, f, stream);
        return norm(f, mtp->final_norm);
    }

    Tensor read(const Tensor& streams, const ReaderViews& r) {
        Tensor out = workspace.alloc(DType::BF16, {streams.ne[0], streams.ne[2]});
        ops::nemochonk_wide_read(streams, r.logit, r.norm, config.rms_norm_eps, out, stream);
        return out;
    }
};

Forward::Forward(const Model& model, dsv4::FileExpertSource& experts, ForwardLimits limits, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(model, &experts, nullptr, limits, stream)) {}

Forward::Forward(const Model& model, ResidentExperts& experts, ForwardLimits limits, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(model, nullptr, &experts, limits, stream)) {}

bool Forward::graphs_enabled() const noexcept { return impl_->graphs; }
bool Forward::last_call_graphed() const noexcept { return impl_->graphed; }
std::int32_t Forward::graphs_captured() const noexcept {
    std::int32_t n = 0;
    impl_->each_graph([&n](const Impl::CallGraph& g) { n += g.exec != nullptr ? 1 : 0; });
    return n;
}

Forward::~Forward() = default;

std::int32_t Forward::slots() const noexcept { return static_cast<std::int32_t>(impl_->limits.slots); }

std::int32_t Forward::position(std::int32_t slot) const noexcept {
    return slot >= 0 && slot < slots() ? impl_->positions[static_cast<std::size_t>(slot)] : -1;
}

CallShape Forward::last_shape() const noexcept { return impl_->shape; }

std::size_t Forward::device_bytes() const noexcept {
    const Impl& i = *impl_;
    return i.gdp_state.bytes + i.dsa_state.bytes + i.latent_norms.bytes + i.streams_buffer.bytes + i.gather_buffer.bytes +
           i.logits_buffer.bytes + i.metadata.bytes + i.workspace.capacity() + i.mtp_state.bytes + i.hidden_all.bytes +
           i.hidden_kept.bytes + i.hidden_rows.bytes + i.gdp_snapshots.bytes + i.draft_logits.bytes + i.draft_logits_bf16.bytes +
           i.draft_ids.bytes;
}

std::size_t Forward::checkpoint_bytes() const noexcept {
    const Impl& i = *impl_;
    return std::size_t(i.config.gdp_blocks()) * (i.gdp_conv_slot + i.gdp_state_slot) + (i.mtp ? std::size_t(i.config.hidden_size) * 2 : 0);
}

void Forward::synchronize() { cuda_ok(cudaStreamSynchronize(impl_->stream), "forward"); }

void Forward::read_logits(std::size_t columns, std::uint32_t domain, float* host) {
    Impl& s = *impl_;
    if (columns < 1 || columns > static_cast<std::size_t>(s.logits.ne[1]) || domain < 1 || domain > s.config.vocab_size) {
        throw std::invalid_argument("nemochonk forward: logits read outside the last call's [vocab, rows]");
    }
    const std::size_t pitch = std::size_t(s.config.vocab_size) * sizeof(float);
    cuda_ok(cudaMemcpy2DAsync(host, std::size_t{domain} * sizeof(float), s.logits.data, pitch, std::size_t{domain} * sizeof(float), columns,
                              cudaMemcpyDeviceToHost, s.stream),
            "logits download");
    cuda_ok(cudaStreamSynchronize(s.stream), "logits sync");
}

// A slot's GDP slices: the conv windows (one per block, `gdp_block_stride` apart) and the recurrent states, each copied
// as one 2D copy between the strided state block and the checkpoint's dense halves.
void Forward::capture(std::int32_t slot, dsv4::ForwardCheckpoint& into) {
    Impl& s = *impl_;
    if (slot < 0 || slot >= slots() || s.positions[std::size_t(slot)] < 0) { throw std::invalid_argument("nemochonk forward: capture of a slot with no valid state"); }
    auto* c = into.state_as<NemochonkCheckpoint>();
    if (c == nullptr) {
        auto fresh = std::make_unique<NemochonkCheckpoint>();
        c          = fresh.get();
        into.reset(std::move(fresh));
    }
    const std::size_t hidden = s.mtp ? std::size_t(s.config.hidden_size) * 2 : 0;
    const std::size_t bytes  = checkpoint_bytes() - hidden;
    if (c->gdp.bytes != bytes) { c->gdp = DeviceBuffer(bytes); }
    if (c->hidden.bytes != hidden) { c->hidden = hidden != 0 ? DeviceBuffer(hidden) : DeviceBuffer(); }
    if (hidden != 0) {
        // The MTP pass of the next call takes the slot's hidden at the checkpoint's last position.
        cuda_ok(cudaMemcpyAsync(c->hidden.p, static_cast<const std::byte*>(s.hidden_kept.p) + std::size_t(slot) * hidden, hidden,
                                cudaMemcpyDeviceToDevice, s.stream),
                "checkpoint capture");
    }
    const std::size_t blocks = s.config.gdp_blocks();
    if (blocks != 0) {
        auto* base = static_cast<std::byte*>(s.gdp_state.p);
        auto* out  = static_cast<std::byte*>(c->gdp.p);
        cuda_ok(cudaMemcpy2DAsync(out, s.gdp_conv_slot, base + std::size_t(slot) * s.gdp_conv_slot, s.gdp_block_stride, s.gdp_conv_slot, blocks,
                                  cudaMemcpyDeviceToDevice, s.stream),
                "checkpoint capture");
        cuda_ok(cudaMemcpy2DAsync(out + blocks * s.gdp_conv_slot, s.gdp_state_slot, base + s.gdp_conv_all + std::size_t(slot) * s.gdp_state_slot,
                                  s.gdp_block_stride, s.gdp_state_slot, blocks, cudaMemcpyDeviceToDevice, s.stream),
                "checkpoint capture");
    }
    c->position = s.positions[std::size_t(slot)];
    c->slot     = slot;
    c->owner    = &s;
}

void Forward::restore(std::int32_t slot, const dsv4::ForwardCheckpoint& from) {
    Impl& s       = *impl_;
    const auto* c = from.state_as<NemochonkCheckpoint>();
    if (slot < 0 || slot >= slots() || c == nullptr || c->gdp.bytes + c->hidden.bytes != checkpoint_bytes() || c->owner != &s || c->slot != slot ||
        c->position < 1 || c->position > s.positions[std::size_t(slot)]) {
        throw std::invalid_argument("nemochonk forward: restore of an empty, foreign, other slot's or later checkpoint");
    }
    const std::size_t blocks = s.config.gdp_blocks();
    if (blocks != 0) {
        auto* base      = static_cast<std::byte*>(s.gdp_state.p);
        const auto* src = static_cast<const std::byte*>(c->gdp.p);
        cuda_ok(cudaMemcpy2DAsync(base + std::size_t(slot) * s.gdp_conv_slot, s.gdp_block_stride, src, s.gdp_conv_slot, s.gdp_conv_slot, blocks,
                                  cudaMemcpyDeviceToDevice, s.stream),
                "checkpoint restore");
        cuda_ok(cudaMemcpy2DAsync(base + s.gdp_conv_all + std::size_t(slot) * s.gdp_state_slot, s.gdp_block_stride, src + blocks * s.gdp_conv_slot,
                                  s.gdp_state_slot, s.gdp_state_slot, blocks, cudaMemcpyDeviceToDevice, s.stream),
                "checkpoint restore");
    }
    if (c->hidden.bytes != 0) {
        cuda_ok(cudaMemcpyAsync(static_cast<std::byte*>(s.hidden_kept.p) + std::size_t(slot) * c->hidden.bytes, c->hidden.p, c->hidden.bytes,
                                cudaMemcpyDeviceToDevice, s.stream),
                "checkpoint restore");
    }
    s.positions[std::size_t(slot)] = c->position;
    s.verify_rows[std::size_t(slot)] = {};
}

std::string Forward::profile_report() const {
    const Impl& s = *impl_;
    std::string out;
    if (!s.profile || s.stage_calls == 0) { return out; }
    static const char* names[Impl::kStages] = {"embedding", "GDP mixers", "DSA mixers", "FFNs (dense and MoE, GPU)",
                                               "expert ids wait + record reads (host)", "readout and head"};
    for (int i = 0; i < Impl::kStages; ++i) {
        char line[160];
        std::snprintf(line, sizeof line, "nemochonk profile: %-40s %9.3f ms per call\n", names[i],
                      1000.0 * s.stage_seconds[i] / double(s.stage_calls));
        out += line;
    }
    return out;
}

void Forward::reset_profile() noexcept {
    Impl& s = *impl_;
    std::fill(std::begin(s.stage_seconds), std::end(s.stage_seconds), 0.0);
    s.stage_calls = 0;
}

const Tensor& Forward::run(std::span<const ForwardRow> rows) { return call(rows, false); }

std::uint32_t Forward::max_drafts() const noexcept { return impl_->limits.drafts; }
std::uint64_t Forward::warmup_calls() const noexcept { return impl_->warmup_calls; }

void Forward::read_draft_logits(std::size_t rows, float* host) {
    Impl& s = *impl_;
    if (!s.mtp || rows < 1 || rows > s.limits.slots) { throw std::invalid_argument("nemochonk forward: draft logits outside [vocab, slots]"); }
    cuda_ok(cudaMemcpyAsync(host, s.draft_logits.p, rows * s.config.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, s.stream), "draft logits");
    cuda_ok(cudaStreamSynchronize(s.stream), "draft logits");
}

const Tensor& Forward::verify(std::span<const ForwardRow> rows) {
    Impl& s = *impl_;
    if (!s.mtp) { throw std::logic_error("nemochonk forward: verify() without MTP"); }
    std::size_t longest = 0;
    for (const ForwardRow& row : rows) {
        if (row.start < 1 || row.tokens.size() > std::size_t(s.limits.drafts) + 1) {
            throw std::invalid_argument("nemochonk forward: a verify row continues its slot with at most drafts + 1 tokens");
        }
        longest = std::max(longest, row.tokens.size());
    }
    // Rows of one token need no snapshots and give the same logits as a decode call (and may run as its graph).
    return call(rows, longest > 1);
}

void Forward::keep(std::int32_t slot, std::int32_t kept) {
    Impl& s = *impl_;
    if (slot < 0 || slot >= slots() || !s.mtp) { throw std::invalid_argument("nemochonk forward: keep() of no MTP slot"); }
    Impl::VerifyRow& v = s.verify_rows[std::size_t(slot)];
    if (v.start < 0 || kept < 1 || kept > v.length || s.positions[std::size_t(slot)] != v.start + v.length) {
        throw std::invalid_argument("nemochonk forward: keep() of columns the slot's last verify row does not have");
    }
    if (kept < v.length) {
        // The slot's GDP states after column kept - 1 (every block's snapshot, two strided copies) and its hidden there.
        const std::size_t blocks = s.config.gdp_blocks();
        const std::size_t at     = std::size_t(slot) * s.limits.drafts + std::size_t(kept - 1);
        if (blocks != 0) {
            auto* base       = static_cast<std::byte*>(s.gdp_state.p);
            const auto* snap = static_cast<const std::byte*>(s.gdp_snapshots.p);
            cuda_ok(cudaMemcpy2DAsync(base + std::size_t(slot) * s.gdp_conv_slot, s.gdp_block_stride, snap + at * s.gdp_conv_slot,
                                      s.snapshot_block_stride, s.gdp_conv_slot, blocks, cudaMemcpyDeviceToDevice, s.stream),
                    "verify rollback");
            cuda_ok(cudaMemcpy2DAsync(base + s.gdp_conv_all + std::size_t(slot) * s.gdp_state_slot, s.gdp_block_stride,
                                      snap + s.snapshot_conv_bytes + at * s.gdp_state_slot, s.snapshot_block_stride, s.gdp_state_slot, blocks,
                                      cudaMemcpyDeviceToDevice, s.stream),
                    "verify rollback");
        }
        const std::size_t D = s.config.hidden_size;
        cuda_ok(cudaMemcpyAsync(static_cast<std::byte*>(s.hidden_kept.p) + std::size_t(slot) * D * 2,
                                static_cast<const std::byte*>(s.hidden_rows.p) + (std::size_t(slot) * (s.limits.drafts + 1) + std::size_t(kept - 1)) * D * 2,
                                D * 2, cudaMemcpyDeviceToDevice, s.stream),
                "verify rollback");
        s.positions[std::size_t(slot)] = v.start + kept;
    }
    v = {};
}

void Forward::draft(std::span<const std::int32_t> slots_, std::span<const std::int32_t> next, std::int32_t depth, std::int32_t* out,
                    float* probability) {
    Impl& s             = *impl_;
    const TextConfig& c = s.config;
    if (!s.mtp) { throw std::logic_error("nemochonk forward: draft() without MTP"); }
    const std::int32_t B = static_cast<std::int32_t>(slots_.size()), L = slots(), D = i32(c.hidden_size);
    if (B < 1 || B > L || next.size() != slots_.size() || depth < 1 || depth > std::int32_t(s.limits.drafts)) {
        throw std::invalid_argument("nemochonk forward: draft() takes 1 to slots rows, a next token each, depth 1 to drafts");
    }
    std::uint32_t seen = 0;
    std::int32_t max_keys = 0;
    for (std::int32_t r = 0; r < B; ++r) {
        const std::int32_t slot = slots_[std::size_t(r)];
        if (slot < 0 || slot >= L || (seen & (1U << slot)) != 0 || s.positions[std::size_t(slot)] < 1) {
            throw std::invalid_argument("nemochonk forward: draft() rows must name distinct slots holding a sequence");
        }
        seen |= 1U << slot;
        if (next[std::size_t(r)] < 0 || std::uint32_t(next[std::size_t(r)]) >= c.vocab_size) { throw std::invalid_argument("nemochonk forward: token id outside the vocabulary"); }
        // Step k writes the MTP layer's position positions - 1 + k.
        const std::int32_t last = s.positions[std::size_t(slot)] - 1 + depth - 1;
        if (last >= std::int32_t(s.limits.max_context)) { throw std::invalid_argument("nemochonk forward: drafts beyond max_context"); }
        max_keys = std::max(max_keys, last + 1);
    }
    if (s.graphs) { max_keys = std::int32_t(s.limits.max_context); } // one graph serves every position
    CallShape shape{.columns = B, .rows = B, .max_len = 1, .max_keys = max_keys, .column_order = true};
    s.shape     = shape;
    s.graphed   = false;
    s.recording = false;
    s.workspace.reset();
    cudaStream_t stream = s.stream;
    s.resident->before_call(stream);
    struct CallEnd {
        ResidentExperts* resident;
        cudaStream_t stream;
        bool ended = false;
        ~CallEnd() {
            if (!ended) { resident->abandon_call(stream); }
        }
    } call_end{s.resident, stream};
    cuda_ok(cudaEventSynchronize(s.uploaded), "metadata staging");
    for (std::int32_t r = 0; r < B; ++r) {
        const std::int32_t slot = slots_[std::size_t(r)];
        s.host_mtp_tokens[r] = next[std::size_t(r)];
        s.host_mtp_slot[r]   = slot;
        s.host_mtp_src[r]    = -1 - slot;
        for (std::int32_t k = 0; k < depth; ++k) { s.host_draft_pos[k * L + r] = s.positions[std::size_t(slot)] - 1 + k; }
    }
    upload_pinned(s.metadata.p, s.staging.data(), s.metadata.bytes, stream);
    cuda_ok(cudaEventRecord(s.uploaded, stream), "metadata event");
    const auto body = [&] {
        cudaStream_t st = s.stream;
        // Only the MTP layer's experts are routed: the other banks' logs say nothing for this call.
        for (std::uint32_t bank = 0; bank < c.moe_blocks(); ++bank) {
            const Tensor ids = s.resident->route_ids(bank, B);
            cuda_ok(cudaMemsetAsync(ids.data, 0xFF, ids.bytes(), st), "route log");
        }
        const MtpMetadata m = s.mtp_views(B, B);
        const Tensor kept(s.hidden_kept.p, DType::BF16, {D, L});
        Tensor hidden = s.workspace.alloc(DType::BF16, {D, B});
        ops::nemochonk_copy_columns(kept, kept, m.src, nullptr, hidden, st);
        Tensor tokens = m.columns.tokens;
        for (std::int32_t k = 0; k < depth; ++k) {
            CallMetadata meta = m.columns;
            meta.col_pos      = s.draft_positions(k, B);
            hidden            = s.mtp_layer(hidden, tokens, meta);
            Tensor logits(s.draft_logits.p, DType::FP32, {i32(c.vocab_size), B});
            s.head_logits(hidden, logits);
            Tensor narrow(s.draft_logits_bf16.p, DType::BF16, {i32(c.vocab_size), B});
            ops::cast_fp32_to_bf16(logits, narrow, st);
            Tensor ids(static_cast<std::int32_t*>(s.draft_ids.p) + k * L, DType::I32, {B});
            ops::argmax(narrow, ids, i32(c.vocab_size), st);
            Tensor probability(static_cast<float*>(s.draft_ids.p) + (kMaxDrafts + k) * L, DType::FP32, {B});
            ops::nemochonk_pick_probability(logits, ids, probability, st);
            tokens = ids;
        }
    };
    s.launch(s.graphs ? &s.draft_graphs[std::size_t(B - 1)][std::size_t(depth - 1)] : nullptr, body);
    s.resident->after_call(B, stream);
    call_end.ended = true;
    std::vector<std::int32_t> ids(std::size_t(kMaxDrafts) * L * 2);
    cuda_ok(cudaMemcpyAsync(ids.data(), s.draft_ids.p, ids.size() * 4, cudaMemcpyDeviceToHost, stream), "draft download");
    cuda_ok(cudaStreamSynchronize(stream), "draft sync");
    for (std::int32_t r = 0; r < B; ++r) {
        for (std::int32_t k = 0; k < depth; ++k) {
            out[r * depth + k] = ids[std::size_t(k) * L + r];
            if (probability != nullptr) { probability[r * depth + k] = std::bit_cast<float>(ids[std::size_t(std::int32_t(kMaxDrafts) + k) * L + r]); }
        }
    }
}

const Tensor& Forward::call(std::span<const ForwardRow> rows, bool verify) {
    Impl& s             = *impl_;
    const TextConfig& c = s.config;
    const std::int32_t D = i32(c.hidden_size), S = i32(c.streams), L = slots();
    const std::int32_t B = static_cast<std::int32_t>(rows.size());
    if (B < 1 || B > L) { throw std::invalid_argument("nemochonk forward: a call has 1 to slots rows"); }
    // Check every row before anything changes.
    CallShape shape;
    shape.rows = B;
    std::uint32_t seen = 0;
    for (const ForwardRow& row : rows) {
        const auto len = static_cast<std::int64_t>(row.tokens.size());
        if (row.slot < 0 || row.slot >= L || (seen & (1U << row.slot)) != 0) { throw std::invalid_argument("nemochonk forward: rows must name distinct slots"); }
        seen |= 1U << row.slot;
        if (len < 1) { throw std::invalid_argument("nemochonk forward: a row has no tokens"); }
        if (row.start != 0 && row.start != s.positions[std::size_t(row.slot)]) { throw std::invalid_argument("nemochonk forward: start is not the slot's next position"); }
        if (std::int64_t(row.start) + len > std::int64_t(s.limits.max_context)) { throw std::invalid_argument("nemochonk forward: context exceeds max_context"); }
        if (std::int64_t(shape.columns) + len > std::int64_t(s.limits.columns())) { throw std::invalid_argument("nemochonk forward: the rows exceed one call's columns"); }
        for (const std::int32_t id : row.tokens) {
            if (id < 0 || static_cast<std::uint32_t>(id) >= c.vocab_size) { throw std::invalid_argument("nemochonk forward: token id outside the vocabulary"); }
        }
        shape.columns += static_cast<std::int32_t>(len);
        shape.max_len  = std::max(shape.max_len, static_cast<std::int32_t>(len));
        shape.max_keys = std::max(shape.max_keys, static_cast<std::int32_t>(row.start + len));
    }
    const std::int32_t T = shape.columns;
    bool decode          = shape.decode() && !verify;
    for (const ForwardRow& row : rows) { decode = decode && row.start >= 1; }
    // A decode or verify call runs in resident mode as its shape's graph (eagerly the first
    // time): its DSA selection takes the capacity as its key bound so the same graph serves every position.
    // Decode and verify calls give each column the bits it has alone, so drafting and the lanes beside it change nothing.
    shape.column_order     = decode || verify;
    const bool graph_shape = s.graphs && shape.column_order;
    if (graph_shape) { shape.max_keys = static_cast<std::int32_t>(s.limits.max_context); }
    s.shape     = shape;
    s.graphed   = false;
    // Profiled: decode and verify calls (at most kMaxDrafts + 1 tokens a row), not prefill steps.
    s.recording = s.profile && T <= B * std::int32_t(kMaxDrafts + 1);
    s.verifying = verify;
    s.workspace.reset();
    // A failed call leaves the rows' states partly advanced: each row's slot must start a new sequence.
    for (const ForwardRow& row : rows) { s.positions[std::size_t(row.slot)] = -1; }
    cudaStream_t stream = s.stream;
    // Resident mode: the boundary between calls (the previous routes, finished moves, the table, new moves).
    if (s.resident != nullptr) { s.resident->before_call(stream); }
    // A call that throws from here ends its fault window (resident mode) without after_call.
    struct CallEnd {
        ResidentExperts* resident;
        cudaStream_t stream;
        bool ended = false;
        ~CallEnd() {
            if (resident != nullptr && !ended) { resident->abandon_call(stream); }
        }
    } call_end{s.resident, stream};

    s.begin();
    // The metadata, built on the host in the pinned staging block (after the previous call's upload has read it)
    // and uploaded whole in one copy (resident mode: by the SMs, so it never queues behind expert copies).
    cuda_ok(cudaEventSynchronize(s.uploaded), "metadata staging");
    {
        std::int32_t t = 0;
        for (std::int32_t r = 0; r < B; ++r) {
            const ForwardRow& row = rows[std::size_t(r)];
            s.host_row_begin[r]   = t;
            s.host_row_slot[r]    = row.slot;
            for (std::size_t i = 0; i < row.tokens.size(); ++i, ++t) {
                s.host_tokens[t]   = row.tokens[i];
                s.host_col_slot[t] = row.slot;
                s.host_col_pos[t]  = row.start + static_cast<std::int32_t>(i);
            }
        }
        s.host_row_begin[B] = t;
    }
    // The MTP pass: position start + i - 1 of each row takes token i and the hidden before it (forward.h, "MTP").
    std::int32_t mtp_columns = 0;
    if (s.mtp) {
        for (std::int32_t r = 0; r < B; ++r) {
            const ForwardRow& row = rows[std::size_t(r)];
            const std::int32_t first = s.host_row_begin[r], len = static_cast<std::int32_t>(row.tokens.size());
            for (std::int32_t i = row.start == 0 ? 1 : 0; i < len; ++i, ++mtp_columns) {
                s.host_mtp_tokens[mtp_columns] = row.tokens[std::size_t(i)];
                s.host_mtp_slot[mtp_columns]   = row.slot;
                s.host_mtp_pos[mtp_columns]    = row.start + i - 1;
                s.host_mtp_src[mtp_columns]    = i == 0 ? -1 - row.slot : first + i - 1;
            }
            s.host_keep_src[r] = first + len - 1;
            s.host_keep_dst[r] = row.slot;
        }
    }
    if (s.resident != nullptr) {
        upload_pinned(s.metadata.p, s.staging.data(), s.metadata.bytes, stream);
    } else {
        cuda_ok(cudaMemcpyAsync(s.metadata.p, s.staging.data(), s.metadata.bytes, cudaMemcpyHostToDevice, stream), "metadata upload");
    }
    cuda_ok(cudaEventRecord(s.uploaded, stream), "metadata event");
    const CallMetadata meta = s.views(T, B);
    // A new sequence's slot starts from zero GDP state.
    for (const ForwardRow& row : rows) {
        if (row.start != 0) { continue; }
        for (Block& b : s.blocks) {
            if (b.gdp) { ops::nemochonk_gdp_zero_slot(b.gdp->conv_states, b.gdp->states, row.slot, stream); }
        }
    }
    s.end(0);

    // Everything from the embedding to the logits, on s.stream (the capture stream while a graph is captured).
    const auto body = [&] {
        cudaStream_t st = s.stream;
        Tensor streams(s.streams_buffer.p, DType::FP32, {D, S, T});
        // The streams dump (see Impl::dump_streams): header D, S, T, then each snapshot [T][S][D] as FP32.
        std::unique_ptr<std::FILE, int (*)(std::FILE*)> dump(nullptr, &std::fclose);
        if (!s.dump_streams.empty() && !shape.column_order && B == 1 && T > 1) {
            dump.reset(std::fopen(s.dump_streams.c_str(), "wb"));
            if (dump == nullptr) { throw std::runtime_error("NINFER_NEMOCHONK_DUMP_STREAMS: cannot write " + s.dump_streams); }
            s.dump_streams.clear(); // once
            const std::int32_t header[3] = {D, S, T};
            std::fwrite(header, sizeof(header), 1, dump.get());
        }
        std::vector<float> snapshot;
        const auto write_streams = [&] {
            if (dump == nullptr) { return; }
            snapshot.resize(std::size_t(D) * S * T);
            cuda_ok(cudaMemcpyAsync(snapshot.data(), streams.data, snapshot.size() * sizeof(float), cudaMemcpyDeviceToHost, st),
                    "streams dump");
            cuda_ok(cudaStreamSynchronize(st), "streams dump");
            std::fwrite(snapshot.data(), sizeof(float), snapshot.size(), dump.get());
        };
        {
            auto scope = s.workspace.scope();
            Tensor emb = s.workspace.alloc(DType::BF16, {D, T});
            ops::embedding(meta.tokens, s.embedding, emb, st);
            ops::nemochonk_wide_init(emb, streams, st);
        }
        write_streams();
        // One lane misses about one record a block: its guesses save what their router costs.
        const bool guesses = shape.column_order && T >= 2 && s.resident != nullptr && s.resident->guesses();
        for (std::size_t i = 0; i < s.blocks.size(); ++i) {
            Block& b           = s.blocks[i];
            auto scope         = s.workspace.scope();
            const Tensor xm    = s.read(streams, b.attention_read);
            std::optional<Tensor> xs;
            std::optional<Impl::Route> route;
            if (b.moe) { // the router and experts read the pre-mixer streams
                xs = s.read(streams, b.moe->shortcut);
                route.emplace(s.route(*b.moe, *xs));
            }
            if (guesses && i + 1 < s.blocks.size() && s.blocks[i + 1].moe) { s.guess(*s.blocks[i + 1].moe, streams); }
            s.begin();
            {
                auto mixer_scope = s.workspace.scope();
                const Tensor u   = b.gdp ? s.gdp(*b.gdp, xm, meta) : s.attention(*b.dsa, xm, meta);
                ops::nemochonk_wide_write(streams, u, b.attention_write.write, b.attention_write.retention, c.max_forget, st);
            }
            s.end(b.gdp ? 1 : 2);
            write_streams();
            if (!b.ffn_read) { continue; }
            s.begin();
            const Tensor xf = s.read(streams, *b.ffn_read);
            {
                auto ffn_scope = s.workspace.scope();
                const Tensor y = b.dense ? s.relu2_ffn(xf, b.dense->up, b.dense->down) : s.moe(*b.moe, xf, *xs, *route);
                ops::nemochonk_wide_write(streams, y, b.ffn_write->write, b.ffn_write->retention, c.max_forget, st);
            }
            s.end(3);
            write_streams();
        }

        s.begin();
        if (s.mtp) {
            // Every column's final hidden; the MTP pass; each row's last hidden kept for its slot; the head over the
            // rows' last columns (a verify call: over every column). The readout is per column, so these logits are
            // the bits the path below gives.
            Tensor all(s.hidden_all.p, DType::BF16, {D, T});
            ops::nemochonk_wide_read(streams, s.readout.logit, s.readout.norm, c.rms_norm_eps, all, st);
            const MtpMetadata m = s.mtp_views(std::max(mtp_columns, 1), B);
            const Tensor mtp_ids = s.resident->route_ids(c.moe_blocks(), T); // the pass routes no expert
            cuda_ok(cudaMemsetAsync(mtp_ids.data, 0xFF, mtp_ids.bytes(), st), "route log");
            if (mtp_columns > 0) { s.mtp_store(m); }
            Tensor kept(s.hidden_kept.p, DType::BF16, {D, L});
            ops::nemochonk_copy_columns(all, all, m.keep_src, &m.keep_dst, kept, st);
            auto scope = s.workspace.scope();
            if (verify) {
                s.logits = Tensor(s.logits_buffer.p, DType::FP32, {i32(c.vocab_size), T});
                s.head_logits(all, s.logits);
            } else {
                Tensor last = s.workspace.alloc(DType::BF16, {D, B});
                ops::nemochonk_copy_columns(all, all, m.keep_src, nullptr, last, st);
                s.logits = Tensor(s.logits_buffer.p, DType::FP32, {i32(c.vocab_size), B});
                s.head_logits(last, s.logits);
            }
        } else {
            // The readout of each row's last position only, then the head (FP32 logits, one column per row). A call
            // of one-token rows reads the streams as they are; otherwise the rows' last columns are gathered first
            // (one copy per row: the count depends only on B).
            auto scope = s.workspace.scope();
            const std::size_t column_bytes = std::size_t(D) * S * 4;
            Tensor last(s.streams_buffer.p, DType::FP32, {D, S, B});
            if (T != B) {
                last = Tensor(s.gather_buffer.p, DType::FP32, {D, S, B});
                std::int32_t end = 0;
                for (std::int32_t r = 0; r < B; ++r) {
                    end += static_cast<std::int32_t>(rows[std::size_t(r)].tokens.size());
                    cuda_ok(cudaMemcpyAsync(static_cast<std::byte*>(s.gather_buffer.p) + std::size_t(r) * column_bytes,
                                            static_cast<const std::byte*>(s.streams_buffer.p) + std::size_t(end - 1) * column_bytes, column_bytes,
                                            cudaMemcpyDeviceToDevice, st),
                            "readout gather");
                }
            }
            const Tensor h = s.read(last, s.readout);
            s.logits       = Tensor(s.logits_buffer.p, DType::FP32, {i32(c.vocab_size), B});
            s.head_logits(h, s.logits);
        }
        s.end(5);
    };

    s.launch(graph_shape ? s.step_graph(shape, verify) : nullptr, body);
    s.logits = Tensor(s.logits_buffer.p, DType::FP32, {i32(c.vocab_size), verify ? T : B});
    // Resident mode: this call's routes go to the host behind it, for the next boundary.
    if (s.resident != nullptr) { s.resident->after_call(T, stream); }
    call_end.ended = true;
    if (s.recording) { ++s.stage_calls; }
    for (const ForwardRow& row : rows) {
        const std::int32_t len = static_cast<std::int32_t>(row.tokens.size());
        s.positions[std::size_t(row.slot)] = row.start + len;
        if (!s.mtp) { continue; }
        // A verify row's hiddens, for keep(); any other call ends the slot's verify row.
        Impl::VerifyRow& v = s.verify_rows[std::size_t(row.slot)];
        v                  = {};
        if (verify || (decode && s.limits.drafts != 0)) {
            const std::size_t Dz = std::size_t(D) * 2;
            std::int32_t first   = 0;
            for (const ForwardRow& other : rows) {
                if (&other == &row) { break; }
                first += static_cast<std::int32_t>(other.tokens.size());
            }
            cuda_ok(cudaMemcpyAsync(static_cast<std::byte*>(s.hidden_rows.p) + std::size_t(row.slot) * (s.limits.drafts + 1) * Dz,
                                    static_cast<const std::byte*>(s.hidden_all.p) + std::size_t(first) * Dz, std::size_t(len) * Dz,
                                    cudaMemcpyDeviceToDevice, stream),
                    "verify hiddens");
            v = {row.start, len};
        }
    }
    return s.logits;
}

} // namespace ninfer::models::nemochonk
