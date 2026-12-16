// Adapted from Infernix a3edb450 src/models/qwen4_exp/execution/forward.cpp (Apache-2.0).
// Modified for NInfer-3090: see forward.h. Per block the composition is Infernix's: PLE injection
// (its layer), attention-side mixer, GDN or QSA, injection, MLP-side mixer, MoE, injection. The
// GGUF's layouts change three steps: the attention query and gate rows interleave per head, the
// GDN value heads are in tiled order (value head h reads key head h % key_heads), and the indexer
// projections are BF16 rows projected in FP32.

#include "ops/linear/common/sm70_tensor_core.h"
#include "ops/linear/ggml/ggml_tensor_core_sm70.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "models/qwen4_exp/execution/forward.h"

#include "core/side_stream_delay.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/argmax_probability.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/direction_project.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/projection_fp32.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/rows.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>
#include <limits>
#include <cstdlib>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen4_exp::execution {
namespace {

std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }

// Layers with routed experts: every layer of a routed model, none of a dense one.
std::size_t routed_layers(const TextConfig& c) { return c.moe ? c.num_hidden_layers : 0; }

// ForwardOptions::moe_gate_up_registers as the routed experts' gate/up kernel.
ops::GateUpVariant gate_up_variant(bool registers) {
    return registers ? ops::GateUpVariant::Registers : ops::GateUpVariant::Staged;
}

// The policy a projection runs under: its own, or under ForwardOptions::ggml_decode_mma, for a GGML
// weight whose policy admits A8, the int8 tensor-core decode route's.
ops::LinearPolicy linear_policy(const LinearParameters& p, bool ggml_decode_mma) {
    return ggml_decode_mma && p.weight.layout == QuantLayout::GgmlBlocks && ops::allows_a8(p.policy)
               ? ops::LinearPolicy::AllowA8GgmlDecodeMma
               : p.policy;
}

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& work, cudaStream_t s,
             bool ggml_decode_mma) {
    ops::linear(x, p.weight, out, linear_policy(p, ggml_decode_mma), work, s);
}

// Two projections of one input: one linear_pair launch for decode- and verify-width calls over GGML weights
// (up to linear_pair_ggml_max_tokens: 8, or 16 for Q8_0 pairs on sm_70)
// (the same outputs as two linears, bit for bit) when the pair's shape and formats are registered
// (Qwen3.8-Flash-Next's, and Qwen4-35B-A3B's Q8_0 pairs) and both policies admit A8 (the only GGML profile;
// linear() rejects A16Only for them, so the pair must not bypass that), else two linears. Under
// ForwardOptions::ggml_decode_mma always two linears: linear_pair is the dp4a route's.
void project_pair(const Tensor& x, const LinearParameters& a, const LinearParameters& b, Tensor& out_a, Tensor& out_b,
                  WorkspaceArena& work, cudaStream_t s, bool ggml_decode_mma) {
    if (!ggml_decode_mma && x.ne[1] <= ops::linear_pair_ggml_max_tokens(a.weight, b.weight) &&
        ops::allows_a8(a.policy) && ops::allows_a8(b.policy)) {
        ops::linear_pair(x, a.weight, b.weight, out_a, out_b, s);
        return;
    }
    if (!ggml_decode_mma && a.weight.layout == QuantLayout::GgmlBlocks && b.weight.layout == QuantLayout::GgmlBlocks &&
        ops::allows_a8(a.policy) && ops::allows_a8(b.policy) &&
        ops::detail::ggml_tensor_core_linear_pair(x, a.weight, b.weight, out_a, out_b, &work, s)) {
        return;
    }
    project(x, a, out_a, work, s, ggml_decode_mma);
    project(x, b, out_b, work, s, ggml_decode_mma);
}

// The shared expert's LoRA site for one call (ForwardOptions::lora).
struct SharedLora {
    const qwen3_5::execution::LoraSite* site = nullptr;
    const LoraCall* call                     = nullptr;
    WorkspaceArena* workspace                = nullptr;
};

// A SwiGLU (a MoE block's shared expert, or a dense block's feed-forward): gate/up, SiLU-mul, down on
// `s`. Its tensors come from `tensors`, its Linears' scratch from `scratch` (the same arena, or the
// side stream's carve of it). `lora` (null: none) adapts its down projection: the selected
// sequences' LoRA (ForwardOptions::lora).
Tensor swiglu(const LinearParameters& gate, const LinearParameters& up, const LinearParameters& down, const Tensor& x,
              std::int32_t I, std::int32_t H, WorkspaceArena& tensors, WorkspaceArena& scratch, cudaStream_t s,
              bool ggml_decode_mma, const SharedLora* lora = nullptr) {
    const std::int32_t T = x.ne[1];
    Tensor g = tensors.alloc(DType::BF16, {I, T});
    Tensor u = tensors.alloc(DType::BF16, {I, T});
    project_pair(x, gate, up, g, u, scratch, s, ggml_decode_mma);
#if defined(NINFER_SM70)
    // Volta (volta-revival port): the fused SwiGLU + Q8_0 down projection (linear_swiglu_q8_k512 serves sm_70 only).
    if (lora == nullptr && !ggml_decode_mma && down.weight.qtype == QType::GGML_Q8_0 && I == 512 &&
        ops::allows_a8(down.policy) && T >= 1 && T <= 16) {
        Tensor out = tensors.alloc(DType::BF16, {H, T});
        if (ops::linear_swiglu_q8_k512(g, u, down.weight, out, s)) { return out; }
    }
#endif
    Tensor product = tensors.alloc(DType::BF16, {I, T});
    ops::silu_mul(g, u, product, s);
    Tensor out = tensors.alloc(DType::BF16, {H, T});
    project(product, down, out, scratch, s, ggml_decode_mma);
    if (lora != nullptr) {
        auto scope = lora->workspace->scope();
        apply_lora(*lora->site, product, out, *lora->call, *lora->workspace, s);
    }
    return out;
}

Tensor shared_expert(const MoeParameters& p, const Tensor& x, std::int32_t I, std::int32_t H, WorkspaceArena& tensors,
                     WorkspaceArena& scratch, cudaStream_t s, bool ggml_decode_mma, const SharedLora* lora = nullptr) {
    return swiglu(p.shared_gate, p.shared_up, p.shared_down, x, I, H, tensors, scratch, s, ggml_decode_mma, lora);
}

void copy_tap(std::vector<Tensor>* targets, std::uint32_t layer, const Tensor& source, cudaStream_t s) {
    if (targets == nullptr) { return; }
    if (cudaMemcpyAsync(targets->at(layer).data, source.data, source.bytes(), cudaMemcpyDeviceToDevice, s) !=
        cudaSuccess) {
        throw std::runtime_error("Qwen4Exp forward: block tap copy failed");
    }
}

// q/k [D, Hk, T] -> [D, Hv, T] with out head h = in head h % Hk: the GGUF's tiled pairing expressed
// as the recurrence's own one-to-one pairing (the normalization is per head row, so it commutes).
void tile_heads(const Tensor& in, Tensor& out, cudaStream_t s) {
    const std::size_t row  = static_cast<std::size_t>(in.ne[0]) * sizeof(std::uint16_t);
    const std::size_t from = row * in.ne[1], to = row * out.ne[1];
    for (std::int32_t r = 0; r < out.ne[1] / in.ne[1]; ++r) {
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(out.data) + r * from, to, in.data, from, from, in.ne[2],
                                     cudaMemcpyDeviceToDevice, s));
    }
}

// The recurrence's q/k [D, H, T(, B)] and their head map: the convolution's Hk key heads read in place
// through the tiled map (ForwardOptions::gdn_head_map), or copies tiled to one head per value head
// (tile_heads) under the blocked map, which is then the identity.
struct GdnQk {
    Tensor q, k;
    ops::GdnHeadMap map = ops::GdnHeadMap::Blocked;
};

GdnQk gdn_qk(const Tensor& q, const Tensor& k, std::int32_t D, std::int32_t Hk, std::int32_t Hv, std::int32_t T,
             bool head_map, WorkspaceArena& work, cudaStream_t s) {
    if (head_map) { return {q.view({D, Hk, T}), k.view({D, Hk, T}), ops::GdnHeadMap::Tiled}; }
    GdnQk out{work.alloc(DType::BF16, {D, Hv, T}), work.alloc(DType::BF16, {D, Hv, T})};
    tile_heads(q.view({D, Hk, T}), out.q, s);
    tile_heads(k.view({D, Hk, T}), out.k, s);
    return out;
}

// ForwardExperts::cpu and prefill_cpu: each none, or one channel per layer with the error word their
// waits report to.
void require_cpu_channels(const ForwardExperts& experts, std::uint32_t layers) {
    for (const auto* channels : {&experts.cpu, &experts.prefill_cpu}) {
        if (!channels->empty() && (channels->size() != layers || experts.error == nullptr)) {
            throw std::invalid_argument("Qwen4Exp forward: CPU miss channels need one per layer and an error word");
        }
    }
}

// ForwardOptions::hc_int8: none, or copies of every mixer the forward runs (the drafter's with it);
// ForwardOptions::hc_fused_read reads them.
void require_hc_int8(const Parameters& parameters, const HcInt8Copies* copies, bool fused_read) {
    if (fused_read && copies == nullptr) {
        throw std::invalid_argument("Qwen4Exp forward: --hc-fused-read reads the int8 copies of --hc-int8");
    }
    if (copies == nullptr) { return; }
    const MtpParameters* drafter = parameters.mtp ? &*parameters.mtp : nullptr;
    for (const auto* mixer : HcInt8Copies::mixers(parameters.layers, parameters.final_mixer, drafter)) {
        if (!copies->covers(*mixer)) {
            throw std::invalid_argument("Qwen4Exp forward: --hc-int8 needs an int8 copy of every hyper-connection mixer");
        }
    }
}

// ForwardOptions::lora: the table must match the model's blocks and hidden size and come with its
// workspace; returns the workspace's arena (null without a table).
std::unique_ptr<WorkspaceArena> require_lora(const Parameters& parameters, const LoraTable* table,
                                             DeviceSpan workspace) {
    if (table == nullptr) { return nullptr; }
    const TextConfig& c = parameters.model.config();
    if (table->layers.size() != c.num_hidden_layers || table->hidden != static_cast<std::int32_t>(c.hidden_size)) {
        throw std::invalid_argument("Qwen4Exp forward: the LoRA table does not match the model's layers and hidden size");
    }
    if (table->rank > 0 && workspace.data == nullptr) {
        throw std::invalid_argument("Qwen4Exp forward: LoRA adapters need ForwardOptions::lora_workspace");
    }
    return std::make_unique<WorkspaceArena>(workspace);
}

// ForwardOptions::steering: the table must match the model's blocks and hidden size.
void require_steering(const Parameters& parameters, const SteeringTable* table) {
    if (table == nullptr) { return; }
    const TextConfig& c = parameters.model.config();
    if (table->directions == nullptr || table->sets < 1 || table->layers != static_cast<std::int32_t>(c.num_hidden_layers) ||
        table->hidden != static_cast<std::int32_t>(c.hidden_size) ||
        table->active.size() != static_cast<std::size_t>(table->layers)) {
        throw std::invalid_argument("Qwen4Exp forward: the steering table does not match the model's layers and hidden size");
    }
}

// ForwardOptions::ggml_decode_mma: every projection the forward runs must suit the int8 tensor-core
// decode route (Forward::ggml_decode_mma_aligned), checked once here rather than at a decode call.
void require_ggml_decode_mma(const Parameters& parameters, bool on) {
    if (!on) { return; }
    const auto require = [](const LinearParameters& p, const char* what) {
        if (!Forward::ggml_decode_mma_aligned(p)) {
            throw std::invalid_argument(std::string("Qwen4Exp forward: --ggml-decode-mma needs every GGML projection "
                                                    "16-byte aligned, and a ") +
                                        what + " weight is not: start without --ggml-decode-mma");
        }
    };
    const auto mixer = [&](const HyperConnectionParameters& hc) {
        require(hc.down, "hyper-connection");
        require(hc.up, "hyper-connection");
    };
    mixer(parameters.final_mixer);
    for (const auto& block : parameters.layers) {
        mixer(block.attn_hc);
        mixer(block.mlp_hc);
        if (const auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            for (const auto* p : {&attention->query_gate, &attention->key, &attention->value, &attention->output}) {
                require(*p, "attention");
            }
        } else {
            const auto& gdn = std::get<GdnParameters>(block.mixer);
            for (const auto* p : {&gdn.qkv, &gdn.z, &gdn.control, &gdn.output}) { require(*p, "GDN"); }
        }
        if (block.moe) {
            for (const auto* p : {&block.moe->shared_gate, &block.moe->shared_up, &block.moe->shared_down}) {
                require(*p, "shared expert");
            }
        } else {
            for (const auto* p : {&block.dense->gate, &block.dense->up, &block.dense->down}) { require(*p, "FFN"); }
        }
        if (block.ple) { require(block.ple->projection, "PLE"); }
    }
    if (parameters.mtp) {
        const MtpParameters& m = *parameters.mtp;
        mixer(m.attn_hc);
        mixer(m.mlp_hc);
        mixer(m.final_mixer);
        for (const auto* p : {&m.embedding_projection, &m.hidden_projection, &m.output}) { require(*p, "drafter"); }
    }
}

} // namespace

bool Forward::ggml_decode_mma_aligned(const LinearParameters& p) noexcept {
    return linear_policy(p, true) != ops::LinearPolicy::AllowA8GgmlDecodeMma ||
           reinterpret_cast<std::uintptr_t>(p.weight.qdata) % 16 == 0;
}

ops::QsaIndexerGeometry qsa_geometry(const TextConfig& c) {
    return {.index_heads      = dim(c.qsa.index_heads),
            .index_head_dim   = dim(c.qsa.index_head_dim),
            .rotary_dim       = dim(c.rope.rotary_dim),
            .block_tokens     = dim(c.qsa.compress_ratio),
            .budget_tokens    = dim(c.qsa.budget),
            .theta            = c.rope.theta,
            .eps              = c.rms_norm_eps,
            .unit_offset_norm = true};
}

Forward::SideStream::SideStream() {
    try {
        // The greatest priority: the side kernels' blocks are scheduled ahead of the routed experts'.
        int least = 0, greatest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest));
        CUDA_CHECK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    } catch (...) {
        release();
        throw;
    }
}

Forward::SideStream::~SideStream() { release(); }

void Forward::SideStream::release() noexcept {
    if (join != nullptr) { (void)cudaEventDestroy(join); }
    if (fork != nullptr) { (void)cudaEventDestroy(fork); }
    if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
}

Weight gather_head_rows(const Weight& head, const std::int32_t* ids, std::int32_t rows, void* dst, cudaStream_t stream) {
    const GgmlBlock block = ggml_block(head.qtype);
    if (head.layout != QuantLayout::GgmlBlocks || block.values == 0 || head.k % block.values != 0 || rows < 1) {
        throw std::invalid_argument("qwen4_exp: the draft head needs a GGML-blocked output head");
    }
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(head.k) / block.values * block.bytes;
    if (row_bytes % 2 != 0) { throw std::invalid_argument("qwen4_exp: the draft head's rows are an odd number of bytes"); }
    // A row is copied as BF16 words: any 2-byte element moves the bytes unchanged.
    const auto words = static_cast<std::int32_t>(row_bytes / 2);
    const Tensor source(const_cast<void*>(head.qdata), DType::BF16, {words, head.n});
    const Tensor columns(const_cast<std::int32_t*>(ids), DType::I32, {rows});
    Tensor gathered(dst, DType::BF16, {words, rows});
    ops::gather_columns(source, columns, gathered, stream);
    Weight out           = head;
    out.payload          = dst;
    out.qdata            = dst;
    out.payload_bytes    = static_cast<std::uint64_t>(rows) * row_bytes;
    out.shape[0]         = rows;
    out.padded_shape[0]  = rows;
    out.n                = rows;
    return out;
}

Forward::Forward(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work, ForwardState state,
                 ForwardKV kv, ForwardExperts experts, std::optional<ForwardMtp> mtp, ForwardOptions options)
    : parameters_(parameters), config_(parameters.model.config()), device_(device), work_(&work),
      state_(std::move(state)), kv_(std::move(kv)), experts_(std::move(experts)), mtp_(std::move(mtp)),
      side_(options.shared_expert_stream ? std::make_unique<SideStream>() : nullptr),
      hot_embedding_rows_(options.hot_embedding_rows), hot_embedding_(options.hot_embedding),
      cold_embedding_(options.cold_embedding), gdn_head_map_(options.gdn_head_map),
      moe_precast_input_(options.moe_precast_input), moe_gate_up_registers_(options.moe_gate_up_registers),
      moe_fused_route_(options.moe_fused_route), hc_int8_(options.hc_int8), hc_fused_read_(options.hc_fused_read),
      ggml_decode_mma_(options.ggml_decode_mma), steering_(options.steering), lora_(options.lora),
      draft_head_(options.draft_head), draft_head_ids_(options.draft_head_ids) {
    require_hc_int8(parameters_, hc_int8_, hc_fused_read_);
    require_ggml_decode_mma(parameters_, ggml_decode_mma_);
    require_steering(parameters_, steering_);
    lora_work_ = require_lora(parameters_, lora_, options.lora_workspace);
    if (state_.gdn_conv.size() != config_.gdn_layers || state_.gdn_recurrent.size() != config_.gdn_layers ||
        (config_.ple && (state_.ple_slot.dtype != DType::I32 || state_.ple_slot.numel() != 1)) ||
        state_.qsa_tails.size() != config_.attention_layers || kv_.layers.size() != config_.attention_layers ||
        kv_.pooled.size() != config_.attention_layers || experts_.frames.size() != routed_layers(config_)) {
        throw std::invalid_argument("Qwen4Exp forward: state, KV or expert residency is incomplete");
    }
    require_cpu_channels(experts_, routed_layers(config_));
    if (mtp_.has_value() != parameters_.mtp.has_value()) {
        throw std::invalid_argument("Qwen4Exp forward: the MTP drafter's parameters and state go together");
    }
    if (mtp_ && config_.moe) {
        // Every drafter expert is resident: expert e's record is frame e of its device bank.
        const auto E = static_cast<std::int32_t>(config_.moe->experts);
        std::vector<std::int32_t> identity(static_cast<std::size_t>(E));
        for (std::int32_t e = 0; e < E; ++e) { identity[static_cast<std::size_t>(e)] = e; }
        mtp_frames_backing_ = DeviceBuffer(identity.size() * sizeof(std::int32_t));
        mtp_frames_backing_.copy_from_host(identity.data(), mtp_frames_backing_.bytes);
        mtp_frames_ = Tensor(mtp_frames_backing_.p, DType::I32, {E});
    }
}

Forward::Forward(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work, ForwardRowsState state,
                 ForwardRowsKV kv, ForwardExperts experts, std::optional<ForwardRowsMtp> mtp, ForwardOptions options)
    : parameters_(parameters), config_(parameters.model.config()), device_(device), work_(&work),
      experts_(std::move(experts)), side_(options.shared_expert_stream ? std::make_unique<SideStream>() : nullptr),
      hot_embedding_rows_(options.hot_embedding_rows), hot_embedding_(options.hot_embedding),
      cold_embedding_(options.cold_embedding), gdn_head_map_(options.gdn_head_map),
      moe_precast_input_(options.moe_precast_input), moe_gate_up_registers_(options.moe_gate_up_registers),
      moe_fused_route_(options.moe_fused_route), hc_int8_(options.hc_int8), hc_fused_read_(options.hc_fused_read),
      ggml_decode_mma_(options.ggml_decode_mma), steering_(options.steering), lora_(options.lora),
      draft_head_(options.draft_head), draft_head_ids_(options.draft_head_ids) {
    require_hc_int8(parameters_, hc_int8_, hc_fused_read_);
    require_ggml_decode_mma(parameters_, ggml_decode_mma_);
    require_steering(parameters_, steering_);
    lora_work_ = require_lora(parameters_, lora_, options.lora_workspace);
    if (mtp.has_value() != parameters_.mtp.has_value()) {
        throw std::invalid_argument("Qwen4Exp forward: the MTP drafter's parameters and state go together");
    }
    const auto& c        = config_;
    const auto slots     = static_cast<std::int32_t>(state.slot_ids.numel());
    const std::int32_t C = dim(c.gdn.conv_channels()), K = dim(c.gdn.conv_kernel - 1);
    const std::int32_t Dk = dim(c.gdn.key_head_dim), Dv = dim(c.gdn.value_head_dim), Hv = dim(c.gdn.value_heads);
    const std::int32_t Di = dim(c.qsa.index_head_dim), R = dim(c.qsa.compress_ratio);
    const auto shaped = [](const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape) {
        if (t.data == nullptr || t.dtype != dtype || !t.is_contiguous()) { return false; }
        int axis = 0;
        for (const std::int32_t n : shape) {
            if (t.ne[axis++] != n) { return false; }
        }
        return true;
    };
    bool valid = slots >= 1 && shaped(state.slot_ids, DType::I32, {slots}) &&
                 state.gdn_conv.size() == c.gdn_layers && state.gdn_recurrent.size() == c.gdn_layers &&
                 state.qsa_tails.size() == c.attention_layers && kv.layers.size() == c.attention_layers &&
                 kv.pooled.size() == c.attention_layers && kv.block_tables.dtype == DType::I32 &&
                 kv.block_tables.is_contiguous() && kv.block_tables.ne[1] == slots && kv.block_tables.ne[2] == 1 &&
                 experts_.frames.size() == routed_layers(c) &&
                 (!c.ple || shaped(state.ple_conv, DType::BF16, {dim(c.residual_width()), dim(c.ple->conv_span()), slots}));
    for (std::uint32_t l = 0; valid && l < c.gdn_layers; ++l) {
        valid = shaped(state.gdn_conv[l], DType::BF16, {C, K, slots}) &&
                shaped(state.gdn_recurrent[l], DType::FP32, {Dk, Dv, Hv, slots});
    }
    for (std::uint32_t l = 0; valid && l < c.attention_layers; ++l) {
        valid = shaped(state.qsa_tails[l], DType::BF16, {Di, R - 1, slots});
    }
    if (!valid) { throw std::invalid_argument("Qwen4Exp forward: the slotted state, KV or expert residency is incomplete"); }
    require_cpu_channels(experts_, routed_layers(c));
    Rows rows{std::move(state), std::move(kv), {}, {}};
    const std::int32_t pages = rows.kv.block_tables.ne[0];
    for (std::int32_t s = 0; s < slots; ++s) {
        ForwardState view;
        for (std::uint32_t l = 0; l < c.gdn_layers; ++l) {
            view.gdn_conv.push_back(rows.state.gdn_conv[l].slice(2, s, 1).view({C, K}));
            view.gdn_recurrent.push_back(rows.state.gdn_recurrent[l].slice(3, s, 1).view({Dk, Dv, Hv}));
        }
        view.ple_conv = rows.state.ple_conv;
        view.ple_slot = rows.state.slot_ids.slice(0, s, 1);
        for (std::uint32_t l = 0; l < c.attention_layers; ++l) {
            view.qsa_tails.push_back(rows.state.qsa_tails[l].slice(2, s, 1).view({Di, R - 1}));
        }
        ForwardKV table;
        table.block_table      = rows.kv.block_tables.slice(1, s, 1).view({pages});
        table.pooled           = rows.kv.pooled;
        table.max_visible_keys = rows.kv.max_visible_keys;
        for (PagedKVLayerView layer : rows.kv.layers) {
            layer.block_table = table.block_table;
            table.layers.push_back(layer);
        }
        if (mtp) {
            if (mtp->tails.data == nullptr || !shaped(mtp->tails, DType::BF16, {Di, R - 1, slots}) ||
                mtp->pooled.data == nullptr || mtp->ones.data == nullptr) {
                throw std::invalid_argument("Qwen4Exp forward: the slotted drafter state is incomplete");
            }
            ForwardMtp drafter;
            drafter.kv             = mtp->kv;
            drafter.kv.block_table = table.block_table;
            drafter.pooled         = mtp->pooled;
            drafter.tail           = mtp->tails.slice(2, s, 1).view({Di, R - 1});
            drafter.ones           = mtp->ones;
            rows.slot_mtp.push_back(std::move(drafter));
        }
        rows.slot_state.push_back(std::move(view));
        rows.slot_kv.push_back(std::move(table));
    }
    if (mtp && config_.moe) {
        // Every drafter expert is resident: expert e's record is frame e of its device bank.
        const auto E = static_cast<std::int32_t>(config_.moe->experts);
        std::vector<std::int32_t> identity(static_cast<std::size_t>(E));
        for (std::int32_t e = 0; e < E; ++e) { identity[static_cast<std::size_t>(e)] = e; }
        mtp_frames_backing_ = DeviceBuffer(identity.size() * sizeof(std::int32_t));
        mtp_frames_backing_.copy_from_host(identity.data(), mtp_frames_backing_.bytes);
        mtp_frames_ = Tensor(mtp_frames_backing_.p, DType::I32, {E});
    }
    rows_ = std::move(rows);
    select_row(0);
}

void Forward::select_row(std::int32_t slot) {
    if (!rows_ || slot < 0 || slot >= static_cast<std::int32_t>(rows_->slot_state.size())) {
        throw std::invalid_argument("Qwen4Exp forward: no such state slot");
    }
    state_ = rows_->slot_state[static_cast<std::size_t>(slot)];
    kv_    = rows_->slot_kv[static_cast<std::size_t>(slot)];
    if (!rows_->slot_mtp.empty()) { mtp_ = rows_->slot_mtp[static_cast<std::size_t>(slot)]; }
}

std::size_t Forward::moe_workspace_bytes(const TextConfig& c, std::int32_t columns, bool moe_precast_input) {
    const std::size_t t = static_cast<std::size_t>(columns), bf = 2, f = 4;
    const std::size_t h = c.hidden_size;
    if (!c.moe) { return std::size_t(c.dense->intermediate) * t * bf * 3 + h * t * bf * 2; } // the dense SwiGLU
    const std::size_t k = c.moe->top_k;
    const std::int32_t entries = dim(k * t), max_jobs = std::min(dim(c.moe->experts), entries);
    return (c.moe->experts + 1) * t * f + k * t * (f * 2) + t * f +
           ops::moe_dispatch_bytes(dim(c.moe->experts), entries) + h * k * t * bf +
           ops::moe_experts_workspace_bytes(max_jobs, entries, columns, moe_precast_input) +
           std::size_t(c.moe->shared_intermediate) * t * bf * 3 + h * t * bf * 2;
}

std::size_t Forward::workspace_bytes(const TextConfig& c, std::int32_t columns, std::uint32_t max_visible_keys,
                                     DeviceExecutionView execution, bool moe_precast_input) {
    const std::size_t t = static_cast<std::size_t>(columns), bf = 2, f = 4;
    const std::size_t h = c.hidden_size, w = c.residual_width();
    std::size_t bytes = w * t * bf;                                               // residual
    bytes += h * t * bf * 2 + c.hc.streams * t * f;                               // mixer x, inject
    bytes += (c.hc.rank + c.hc.streams) * t * (bf + f) * 2 + w * t * f * 2;       // mixer scratch bound
    const std::size_t gdn = c.gdn.conv_channels() * t * bf * 2 + c.gdn.value_width() * t * bf * 4 +
                            2 * std::size_t(c.gdn.value_heads) * c.gdn.key_head_dim * t * bf +
                            std::size_t(c.gdn.value_heads) * t * (bf * 4 + f * 2) +
                            ops::gated_delta_net_workspace_capacity_bytes(dim(c.gdn.value_heads),
                                                                          dim(c.gdn.value_heads), 1, columns);
    const auto geometry = qsa_geometry(c);
    const std::size_t index_rows = std::size_t(c.qsa.index_heads + 1) * c.qsa.index_head_dim;
    const std::size_t attention =
        2 * std::size_t(c.attention.query_width()) * t * bf * 3 + 2 * std::size_t(c.attention.key_width()) * t * bf * 2 +
        index_rows * t * (bf + f) + std::size_t(c.qsa.budget / c.qsa.compress_ratio + 1) * t * f +
        ops::qsa_select_blocks_workspace_capacity_bytes(geometry, {max_visible_keys}, 1, columns, execution) +
        ops::qsa_attention_workspace_capacity_bytes({dim(c.attention.head_dim), dim(c.attention.heads),
                                                     dim(c.attention.kv_heads)},
                                                    geometry, KvCacheStorage::Int8Group64, 1, columns, execution);
    const std::size_t ple = c.ple ? std::size_t(c.ple->embed_dim) * t * bf + (w + h) * t * bf * 2 + w * t * bf * 2 : 0;
    const std::size_t moe = moe_workspace_bytes(c, columns, moe_precast_input);
    bytes += std::max({gdn, attention, ple, moe});
    // Linear's activation casts and the composed mixer route, plus alignment slack per allocation.
    bytes += w * t * (bf + f) * 2 + (256ULL << 20);
    return bytes;
}

std::size_t Forward::hc_fused_read_workspace_bytes(const TextConfig& c, std::int32_t columns) {
    const auto aligned  = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::int32_t t = std::min(columns, ops::kHcInt8MaxColumns);
    const auto h         = dim(c.hidden_size);
    return aligned(std::size_t(c.hc.streams) * static_cast<std::size_t>(t) * sizeof(float)) +
           aligned(ops::hc_fused_read_a8_code_bytes(h, t)) + aligned(ops::hc_fused_read_a8_scale_bytes(h, t)) +
           aligned(ops::hc_fused_read_workspace_capacity_bytes(dim(c.hc.streams), dim(c.hc.rank), t));
}

std::size_t Forward::shared_expert_workspace_bytes(const TextConfig& c, std::int32_t columns) {
    // The Q8_1 rows of the widest input (codes, then one FP32 scale per 32 values, each 256-byte
    // aligned as the GGML Linear allocates them); gate/up and down take their scratch in turn.
    const auto aligned = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::size_t t = static_cast<std::size_t>(columns);
    const std::uint32_t intermediate = c.moe ? c.moe->shared_intermediate : c.dense->intermediate;
    const std::size_t k = std::max(c.hidden_size, intermediate);
    // The sm_70 tensor-core route's staging instead, when it is on (ops/linear/common/sm70_tensor_core.h), and at
    // decode widths the sm_70 staged GGML route's (its input cast once, plus the arena's alignment slack; zero
    // elsewhere). Q8_0 stands for every format that route takes; the affine Q4_K and Q5_K take none.
    std::size_t tc_wide = 0;
    if (ops::detail::sm70_tensor_cores_enabled() && columns >= 1024) {
        const std::size_t slice = static_cast<std::size_t>(std::min<std::int32_t>(columns, 4096));
        const std::size_t gu_r  = static_cast<std::size_t>(2) * intermediate;
        const std::size_t h     = static_cast<std::size_t>(c.hidden_size);
        const std::size_t i     = static_cast<std::size_t>(intermediate);
        const std::size_t gu_b  = aligned(gu_r * h * 2) + aligned(gu_r * 4) + aligned(slice * h * 2) +
                                  aligned(slice * gu_r * 2) + aligned(slice * 4) +
                                  ops::detail::kSm70CublasWorkspaceBytes + 6 * 256;
        const std::size_t dn_b  = aligned(h * i * 2) + aligned(h * 4) + aligned(slice * i * 2) +
                                  aligned(slice * h * 2) + aligned(slice * 4) +
                                  ops::detail::kSm70CublasWorkspaceBytes + 6 * 256;
        tc_wide = std::max(gu_b, dn_b);
    }
    return std::max({aligned(k * t) + aligned(k / 32 * t * sizeof(float)),
                     ops::detail::sm70_tensor_core_workspace_bound(static_cast<int>(k), columns), tc_wide,
                     ops::detail::ggml_decode_staging_bytes(QType::GGML_Q8_0, static_cast<std::int32_t>(c.hidden_size), columns),
                     ops::detail::ggml_decode_staging_bytes(QType::GGML_Q8_0, static_cast<std::int32_t>(intermediate),
                                                            columns)});
}

std::size_t Forward::tensor_core_workspace_bytes(const TextConfig& c, std::int32_t columns) {
    // The widest prefill linears: the PLE parent [S*H + H, H], the attention's query and gate rows,
    // the GDN input projection, the hyper-connection [*, S*H] (the MTP drafter's are [H, H]).
    const std::uint32_t widest = std::max({c.residual_width() + c.hidden_size, 2 * c.attention.query_width(),
                                           c.gdn.conv_channels(), c.gdn.value_width()});
    return ops::detail::sm70_tensor_core_workspace_bound(static_cast<int>(widest), columns);
}

std::size_t Forward::shared_expert_scratch_bytes(const MoeParameters& p, std::int32_t first, std::int32_t last) {
    std::size_t bytes = 256;
    for (const LinearParameters* linear : {&p.shared_gate, &p.shared_up, &p.shared_down}) {
        bytes = std::max(bytes, ops::linear_workspace_capacity_bytes(linear->weight.qtype, linear->weight.n,
                                                                     linear->weight.k, linear->policy, first, last));
    }
    // On sm_70 prefill, allow the side stream's shared expert to widen its tensor-core slice up to 4096 tokens
    // (and fuse shared_gate + shared_up into one GEMM) instead of slicing 8192-token calls into 16x512-token GEMMs.
    if (ops::detail::sm70_tensor_cores_enabled() && last >= 1024) {
        const auto aligned      = [](std::size_t n) { return (n + 255) / 256 * 256; };
        const std::size_t slice = static_cast<std::size_t>(std::min<std::int32_t>(last, 4096));
        const std::size_t gu_r  = static_cast<std::size_t>(p.shared_gate.weight.n + p.shared_up.weight.n);
        const std::size_t gu_k  = static_cast<std::size_t>(p.shared_gate.weight.k);
        const std::size_t dn_r  = static_cast<std::size_t>(p.shared_down.weight.n);
        const std::size_t dn_k  = static_cast<std::size_t>(p.shared_down.weight.k);
        const std::size_t gu_b  = aligned(gu_r * gu_k * 2) + aligned(gu_r * 4) + aligned(slice * gu_k * 2) +
                                  aligned(slice * gu_r * 2) + aligned(slice * 4) +
                                  ops::detail::kSm70CublasWorkspaceBytes + 6 * 256;
        const std::size_t dn_b  = aligned(dn_r * dn_k * 2) + aligned(dn_r * 4) + aligned(slice * dn_k * 2) +
                                  aligned(slice * dn_r * 2) + aligned(slice * 4) +
                                  ops::detail::kSm70CublasWorkspaceBytes + 6 * 256;
        bytes = std::max({bytes, gu_b, dn_b});
    }
    return bytes;
}

bool Forward::residual_outside(const WorkspaceArena* arena, std::int32_t columns) const noexcept {
    return arena != nullptr && columns > 0 &&
           static_cast<std::size_t>(config_.residual_width()) * static_cast<std::size_t>(columns) * 2 <= arena->capacity();
}

std::int32_t Forward::gdn_slice_columns(std::int32_t columns) const noexcept {
    const bool fp32_state = !state_.gdn_recurrent.empty() && state_.gdn_recurrent.front().dtype == DType::FP32;
    static const std::int32_t slice = [] {
        const char* value = std::getenv("NINFER_GDN_SLICE_COLUMNS");
        const int parsed  = value != nullptr && *value != '\0' ? std::atoi(value) : kGdnSliceColumns;
        return parsed <= 0 ? std::numeric_limits<std::int32_t>::max() : std::max(64, parsed / 64 * 64);
    }();
    return fp32_state && columns > slice ? slice : columns;
}

std::size_t Forward::call_workspace_bytes(std::int32_t columns, std::uint32_t max_visible_keys,
                                          DeviceExecutionView execution, bool residual_outside) const {
    const TextConfig& c = config_;
    const std::size_t bound =
        workspace_bytes(c, columns, max_visible_keys, execution, moe_precast_input_) +
        (side_ ? max_shared_expert_scratch_bytes(columns) : 0) + tensor_core_workspace_bytes(c, columns);
    if (columns <= ops::kHcInt8MaxColumns) { return bound; }
    // DeviceArena's bump allocation: each block 256-aligned from the arena's (aligned) base.
    struct Replay {
        std::size_t off = 0, peak = 0;
        static std::size_t up(std::size_t n) { return (n + 255) / 256 * 256; }
        void alloc(std::size_t bytes) {
            off  = up(off) + bytes;
            peak = std::max(peak, off);
        }
        void scratch(std::size_t bytes) { peak = std::max(peak, up(off) + bytes); } // an Op's, released
    } r;
    const std::size_t T = static_cast<std::size_t>(columns), bf = 2, f = 4;
    const std::size_t H = c.hidden_size, W = c.residual_width(), S = c.hc.streams;
    const auto linear = [&](const LinearParameters& p, std::int32_t t = 0) {
        return ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                    linear_policy(p, ggml_decode_mma_), 1, t > 0 ? t : columns);
    };
    const auto mix = [&](const HyperConnectionParameters& p, std::int32_t t = 0) {
        t = t > 0 ? t : columns;
        r.alloc(H * static_cast<std::size_t>(t) * bf);
        r.scratch(ops::hyper_connection_mix_workspace_capacity_bytes(p.down.weight, p.up.weight, p.down.policy,
                                                                     dim(c.hc.streams), dim(c.hc.rank), t));
    };
    // run_front: the residual (unless another arena holds it), then the embedding's scope.
    if (!residual_outside) { r.alloc(W * T * bf); }
    const std::size_t residual_end = r.off;
    r.scratch(H * T * bf);
    const auto& g = c.gdn;
    const std::size_t C = g.conv_channels(), KW = g.key_width(), VW = g.value_width(), NV = g.value_heads;
    const std::size_t DK = g.key_head_dim, DV = g.value_head_dim;
    const auto& a = c.attention;
    const std::size_t D = a.head_dim, NH = a.heads, KVH = a.kv_heads, QW = a.query_width();
    const std::size_t IH = c.qsa.index_heads, ID = c.qsa.index_head_dim;
    const auto geometry = qsa_geometry(c);
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        const auto& block = parameters_.layers[l];
        r.off = residual_end; // the layer's scope
        if (block.ple) {      // ple_inject's own scope
            r.alloc(std::size_t(c.ple->embed_dim) * T * bf);
            r.alloc((W + H) * T * bf);
            r.scratch(linear(block.ple->projection));
            r.alloc(W * T * bf);
            r.alloc(H * T * bf);
            r.alloc(W * T * bf);
            r.alloc(W * T * bf);
            r.off = residual_end;
        }
        r.alloc(S * T * f); // inject
        r.alloc(H * T * bf); // layer(): the mixer's output, below the mixer's own scope
        const std::size_t mixer_end = r.off;
        mix(block.attn_hc);
        if (c.layer_types[l] == MixerKind::Gdn) {
            const auto& p = std::get<GdnParameters>(block.mixer);
            r.alloc(VW * T * bf);
            r.alloc(NV * T * f);
            r.alloc(NV * T * f);
            r.alloc(KW * T * bf);
            r.alloc(KW * T * bf);
            r.alloc(VW * T * bf);
            const std::size_t conv_end = r.off; // gdn(): the convolution's scope
            r.alloc(C * T * bf);
            r.scratch(std::max(linear(p.qkv), linear(p.z)));
            r.alloc(2 * NV * T * bf);
            r.scratch(linear(p.control));
            if (NV != 48 && NV != 32) { // gdn(): the gates split out when they are not packed
                r.alloc(NV * T * bf);
                r.alloc(NV * T * bf);
            }
            r.off = conv_end;
            if (!gdn_head_map_) {
                r.alloc(DK * NV * T * bf);
                r.alloc(DK * NV * T * bf);
            }
            r.alloc(DV * NV * T * bf);
            const auto qk_heads = dim(gdn_head_map_ ? g.key_heads : g.value_heads);
            r.scratch(ops::gated_delta_net_workspace_capacity_bytes(qk_heads, dim(g.value_heads), 1,
                                                                    gdn_slice_columns(columns)));
            r.alloc(DV * NV * T * bf);
            r.scratch(linear(p.output));
        } else {
            const auto& p = std::get<AttentionParameters>(block.mixer);
            r.alloc(2 * QW * T * bf);
            r.scratch(linear(p.query_gate));
            r.alloc(D * NH * T * bf);
            r.alloc(D * NH * T * bf);
            r.alloc(D * KVH * T * bf);
            r.alloc(D * KVH * T * bf);
            r.scratch(std::max(linear(p.key), linear(p.value)));
            r.alloc(ID * IH * T * bf);
            r.alloc(ID * T * bf);
            if (!ops::projection_bf16_split_supported(columns, c.hidden_size)) {
                r.alloc((IH * ID + ID) * T * f);
                r.alloc((IH * ID + ID) * T * bf);
            }
            r.alloc(D * NH * T * bf);
            r.alloc(D * KVH * T * bf);
            r.alloc(std::size_t(c.qsa.budget / c.qsa.compress_ratio) * T * f);
            r.alloc(T * f);
            r.scratch(ops::qsa_select_blocks_workspace_capacity_bytes(geometry, {max_visible_keys}, 1, columns, execution));
            r.alloc(D * NH * T * bf);
            r.scratch(ops::qsa_attention_workspace_capacity_bytes({dim(a.head_dim), dim(a.heads), dim(a.kv_heads)},
                                                                  geometry, KvCacheStorage::Int8Group64, 1, columns,
                                                                  execution));
            r.scratch(linear(p.output));
        }
        r.off = mixer_end; // layer(): the mixer's input and temporaries are released
        // The feed-forward (above kHcInt8MaxColumns there is no fused read): its input mix, then
        // moe() or dense_ffn().
        mix(block.mlp_hc);
        if (block.dense) {
            const auto& p       = *block.dense;
            const std::size_t I = c.dense->intermediate;
            r.alloc(I * T * bf);
            r.alloc(I * T * bf);
            r.scratch(std::max(linear(p.gate), linear(p.up)));
            r.alloc(I * T * bf);
            r.alloc(H * T * bf);
            r.scratch(linear(p.down));
            continue;
        }
        const auto& m = *c.moe;
        const std::size_t E = m.experts, K = m.top_k, I = m.shared_intermediate;
        const auto shared_tensors = [&](bool own_scratch) {
            const auto& p = *block.moe;
            r.alloc(I * T * bf);
            r.alloc(I * T * bf);
            if (own_scratch) { r.scratch(std::max(linear(p.shared_gate), linear(p.shared_up))); }
            r.alloc(I * T * bf);
            r.alloc(H * T * bf);
            if (own_scratch) { r.scratch(linear(p.shared_down)); }
        };
        if (side_) {
            r.alloc(shared_expert_scratch_bytes(*block.moe, columns, columns)); // the side stream's carve
            shared_tensors(false);
        }
        r.alloc((E + 1) * T * f);
        r.alloc(K * T * f);
        r.alloc(K * T * f);
        r.alloc(T * f);
        r.alloc(ops::moe_dispatch_bytes(dim(E), dim(K * T)));
        r.alloc(H * K * T * bf);
        const std::int32_t max_jobs = std::min(dim(E), dim(K * T));
        r.alloc(experts_workspace_bytes(dim(H), max_jobs, dim(K * T), columns, moe_precast_input_));
        if (!side_) { shared_tensors(true); }
        // moe()'s result is written over the mixer's output (feed_forward).
    }
    // run_back: the drafter's cells (mtp_cells: sub-chunks of at most mtp_chunk_columns(columns) of the call's
    // columns and a prepended cell; mtp_block with kv_only returns after mtp_attention's KV append),
    // then the final mix and the gathered logit columns.
    r.off = residual_end;
    if (parameters_.mtp) {
        const auto& p         = *parameters_.mtp;
        const std::int32_t n  = std::min(columns + 1, mtp_chunk_columns(columns));
        const std::size_t N   = static_cast<std::size_t>(n);
        const auto rows       = [&](std::size_t width) { // project_rows: FP32 rows, then their BF16 cast
            r.alloc(width * N * f);
            r.alloc(width * N * bf);
        };
        r.alloc(W * N * bf); // the cells' residual rows
        r.alloc(H * N * bf); // x0
        r.alloc(H * N * bf); // e
        r.alloc(H * N * bf); // ep
        r.scratch(linear(p.embedding_projection, n));
        r.alloc(W * N * bf); // hn
        r.alloc(W * N * bf); // the fused residual
        r.scratch(linear(p.hidden_projection, dim(S) * n));
        r.alloc(S * N * f); // inject
        mix(p.attn_hc, n);
        rows(2 * D * KVH);
        r.alloc(D * KVH * N * bf);
        r.alloc(D * KVH * N * bf);
        rows(IH * ID + ID);
        r.alloc(ID * IH * N * bf);
        r.alloc(ID * N * bf);
        r.alloc(D * KVH * N * bf);
        r.off = residual_end;
    }
    mix(parameters_.final_mixer);
    r.alloc(H * T * bf);
    return std::min(bound, r.peak);
}

std::size_t Forward::max_shared_expert_scratch_bytes(std::int32_t columns) const {
    std::size_t bytes = 0;
    for (const auto& block : parameters_.layers) {
        if (block.moe) { bytes = std::max(bytes, shared_expert_scratch_bytes(*block.moe, 1, columns)); }
    }
    return bytes;
}

Forward::SideFork::SideFork(const SideStream& side, cudaStream_t main, bool recorded) : side_(side), main_(main) {
    if (!recorded) { CUDA_CHECK(cudaEventRecord(side_.fork, main_)); }
    CUDA_CHECK(cudaStreamWaitEvent(side_.stream, side_.fork, 0));
    delay_side_stream(side_.stream); // test-only (core/side_stream_delay.h); nothing by default
}

Forward::SideFork::~SideFork() {
    if (joined_) { return; }
    // An exception left the block: rejoin so the device stream (and a capture) is not left with an
    // open branch; the error that is propagating is the one to report.
    if (cudaEventRecord(side_.join, side_.stream) == cudaSuccess) { (void)cudaStreamWaitEvent(main_, side_.join, 0); }
}

void Forward::SideFork::join() {
    joined_ = true;
    CUDA_CHECK(cudaEventRecord(side_.join, side_.stream));
    CUDA_CHECK(cudaStreamWaitEvent(main_, side_.join, 0));
}

void Forward::run(const ForwardBatch& batch, Tensor& logits, const ForwardTap* tap) {
    if (logits.dtype != DType::FP32 || logits.ne[0] != dim(config_.vocab_size) ||
        logits.ne[1] != batch.logit_columns.ne[0]) {
        throw std::invalid_argument("Qwen4Exp forward: batch geometry is invalid");
    }
    run_front(batch, 0, tap);
    run_back(batch, 0, logits, tap);
}

void Forward::embed(const Tensor& ids, Tensor& x0, cudaStream_t s) const {
    if (hot_embedding_rows_ == 0) {
        ops::embedding(ids, parameters_.token_embedding, x0, s);
    } else {
        ops::embedding_split(ids, hot_embedding_, cold_embedding_, hot_embedding_rows_, x0, s);
    }
}

void Forward::head_logits(const Tensor& x, Tensor& logits) const {
    ops::projection_fp32(x, parameters_.output_head, logits, device_.stream);
}

void Forward::head_draft_logits(const Tensor& x, Tensor& logits) const {
    ops::projection_fp32(x, draft_head_.qdata != nullptr ? draft_head_ : parameters_.output_head, logits, device_.stream);
}

std::uint32_t Forward::rows_layer() const noexcept {
    for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        if (parameters_.layers[l].ple) { return l; }
    }
    return config_.num_hidden_layers;
}

void Forward::run_front(const ForwardBatch& batch, std::uint32_t end, const ForwardTap* tap) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = batch.ids.ne[0], H = dim(config_.hidden_size), W = dim(config_.residual_width());
    if (T <= 0 || batch.positions.ne[0] != T || batch.rope_positions.ne[0] != T || batch.rope_positions.ne[1] != 3 ||
        batch.block_start_rope.ne[0] != 3 || end > rows_layer()) {
        throw std::invalid_argument("Qwen4Exp forward: batch geometry is invalid");
    }
    work_->reset();
    if (residual_outside(residual_work_, T)) {
        residual_work_->reset();
        residual_ = residual_work_->alloc(DType::BF16, {W, T});
    } else {
        residual_ = work_->alloc(DType::BF16, {W, T});
    }
    segment_rope_.clear();
    if (!batch.segments.empty()) {
        if (!rows_ || batch.verify != nullptr || batch.vision != nullptr || drafter_taps_ != nullptr ||
            batch.mtp_chunk != nullptr || batch.segments.size() > rows_->slot_state.size()) {
            throw std::invalid_argument("Qwen4Exp forward: a segmented call needs the slotted state, and no verify, "
                                        "vision, drafter taps or call-wide drafter cells");
        }
        std::int32_t at = 0;
        for (const ForwardSegment& segment : batch.segments) {
            if (segment.column != at || segment.width <= 0 || segment.slot < 0 ||
                segment.slot >= static_cast<std::int32_t>(rows_->slot_state.size()) || segment.block_start_rope.ne[0] != 3) {
                throw std::invalid_argument("Qwen4Exp forward: the segments do not tile the call");
            }
            at += segment.width;
            Tensor rope = work_->alloc(DType::I32, {segment.width, 3});
            CUDA_CHECK(cudaMemcpy2DAsync(rope.data, 4ULL * segment.width,
                                         static_cast<const std::int32_t*>(batch.rope_positions.data) + segment.column,
                                         4ULL * T, 4ULL * segment.width, 3, cudaMemcpyDeviceToDevice, s));
            segment_rope_.push_back(rope);
        }
        if (at != T) { throw std::invalid_argument("Qwen4Exp forward: the segments do not tile the call"); }
    }
    {
        auto scope = work_->scope();
        Tensor x0  = work_->alloc(DType::BF16, {H, T});
        embed(batch.ids, x0, s);
        if (batch.vision != nullptr && batch.vision->columns.data != nullptr) {
            ops::scatter(batch.vision->embeddings, batch.vision->columns, x0, s);
        }
        ops::hyper_connection_expand(x0, dim(config_.hc.streams), residual_, s);
    }
    layers(0, end, batch, tap);
}

void Forward::layers(std::uint32_t begin, std::uint32_t end, const ForwardBatch& batch, const ForwardTap* tap) {
    for (std::uint32_t l = begin; l < end; ++l) {
        try {
            layer(l, batch, residual_, tap);
        } catch (const std::exception& error) {
            throw std::runtime_error("qwen4_exp/layers/" + std::to_string(l) + ": " + error.what());
        }
    }
}

void Forward::run_back(const ForwardBatch& batch, std::uint32_t begin, Tensor& logits, const ForwardTap* tap) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = batch.ids.ne[0], H = dim(config_.hidden_size);
    if (residual_.data == nullptr || residual_.ne[1] != T || logits.dtype != DType::FP32 ||
        logits.ne[0] != dim(config_.vocab_size) || logits.ne[1] != batch.logit_columns.ne[0]) {
        throw std::invalid_argument("Qwen4Exp forward: the back part needs its front's batch and FP32 logits");
    }
    layers(begin, config_.num_hidden_layers, batch, tap);
    Tensor& residual = residual_;
    if (batch.residual_out.data != nullptr) {
        if (batch.residual_out.bytes() != residual.bytes()) {
            throw std::invalid_argument("Qwen4Exp forward: residual_out must be BF16 [S*H, T]");
        }
        CUDA_CHECK(cudaMemcpyAsync(batch.residual_out.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s));
    }
    if (batch.mtp_chunk != nullptr) { mtp_cells(*batch.mtp_chunk, residual); }
    for (const ForwardSegment& segment : batch.segments) {
        if (segment.mtp_chunk == nullptr) { continue; }
        select_row(segment.slot);
        mtp_cells(*segment.mtp_chunk, residual.slice(1, segment.column, segment.width));
    }
    auto scope       = work_->scope();
    Tensor final_x   = mix(parameters_.final_mixer, residual, nullptr);
    Tensor last    = work_->alloc(DType::BF16, {H, batch.logit_columns.ne[0]});
    ops::gather_columns(final_x, batch.logit_columns, last, s);
    ops::projection_fp32(last, parameters_.output_head, logits, s);
    adapt_head(last, logits, batch.lora, batch.logit_columns.ne[0]);
}

void Forward::layer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, const ForwardTap* tap) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = batch.ids.ne[0];
    const auto& block    = parameters_.layers[layer];
    auto scope           = work_->scope();
    const LoraLayerScope lora(*this, layer, batch.lora, T);
    if (block.ple) { ple(*block.ple, residual, batch); }
    Tensor inject = work_->alloc(DType::FP32, {dim(config_.hc.streams), T});
    // The mixer's output is allocated before its input and its temporaries, so that those are released before the
    // feed-forward allocates: at prefill widths they were 60 KiB a token of the 161 a wide call's workspace peaked
    // at (in the MoE), and a call's width is what the free VRAM holds of it.
    Tensor y = work_->alloc(DType::BF16, {dim(config_.hidden_size), T});
    {
        auto mixer = work_->scope();
        Tensor xa  = mix(block.attn_hc, residual, &inject);
        drafter_tap(layer, xa);
        const std::uint32_t compact = config_.compact_layer_indices[layer];
        if (config_.layer_types[layer] == MixerKind::Gdn) {
            gdn(std::get<GdnParameters>(block.mixer), xa, compact, batch, y);
        } else {
            attention(std::get<AttentionParameters>(block.mixer), xa, compact, batch, y);
        }
        if (tap != nullptr) {
            copy_tap(tap->mixer_inputs, layer, xa, s);
            copy_tap(tap->mixer_outputs, layer, y, s);
        }
    }
    Tensor* route_tap = tap != nullptr && tap->routes != nullptr && block.moe ? &tap->routes->at(layer) : nullptr;
    const auto [xm, ym] = feed_forward(block, layer, y, inject, residual, route_tap, cpu_channels(batch));
    steer(layer, residual, batch.steer);
    if (tap != nullptr) {
        copy_tap(tap->moe_inputs, layer, xm, s);
        copy_tap(tap->moe_outputs, layer, ym, s);
        copy_tap(tap->residuals, layer, residual, s);
    }
}

Forward::LoraLayerScope::LoraLayerScope(Forward& forward, std::uint32_t layer, const Tensor& select,
                                        std::int32_t width)
    : forward_(forward) {
    if (forward.lora_ == nullptr || select.data == nullptr) { return; }
    forward.lora_call_  = lora_call(select, width);
    forward.lora_block_ = &forward.lora_->layers.at(layer);
}

Forward::LoraLayerScope::~LoraLayerScope() {
    forward_.lora_call_  = {};
    forward_.lora_block_ = nullptr;
}

void Forward::adapt_mixer_output(const Tensor& x, Tensor& y) {
    if (lora_block_ == nullptr || !lora_call_.any()) { return; }
    auto scope = lora_work_->scope();
    apply_lora(lora_block_->mixer_output, x, y, lora_call_, *lora_work_, device_.stream);
}

void Forward::adapt_head(const Tensor& x, Tensor& logits, const Tensor& select, std::int32_t width) {
    if (lora_ == nullptr || select.data == nullptr) { return; }
    const LoraCall call = lora_call(select, width);
    if (call.columns.rows * width != logits.ne[1]) {
        throw std::logic_error("Qwen4Exp forward: the LoRA selection does not cover the logits' columns");
    }
    auto scope = lora_work_->scope();
    apply_lora(lora_->head, x, logits, call, *lora_work_, device_.stream);
}

void Forward::drafter_tap(std::uint32_t layer, const Tensor& xa) {
    if (drafter_taps_ == nullptr) { return; }
    const auto& layers = drafter_taps_->layers;
    const auto it      = std::find(layers.begin(), layers.end(), layer);
    if (it == layers.end()) { return; }
    const Tensor& out   = drafter_taps_->out[static_cast<std::size_t>(it - layers.begin())];
    const std::int32_t T = xa.ne[1], k = std::min<std::int32_t>(T, out.ne[1]);
    Tensor to            = out.slice(1, 0, k);
    ops::cast_bf16_to_fp32(xa.slice(1, T - k, k), to, device_.stream);
}

void Forward::steer(std::uint32_t layer, Tensor& residual, const Tensor& select) {
    if (steering_ == nullptr || select.data == nullptr || layer >= steering_->active.size() ||
        steering_->active[layer] == 0) {
        return;
    }
    const std::int64_t set_stride = static_cast<std::int64_t>(steering_->layers) * steering_->hidden;
    ops::direction_project(residual, dim(config_.hc.streams),
                           steering_->directions + static_cast<std::int64_t>(layer) * steering_->hidden, set_stride,
                           /*coefficients=*/nullptr, 0, static_cast<const std::int32_t*>(select.data),
                           /*row_columns=*/1, device_.stream);
}

Tensor Forward::mix(const HyperConnectionParameters& p, const Tensor& residual, Tensor* inject, const Tensor* inject_y) {
    const std::int32_t T = residual.ne[1], H = dim(config_.hidden_size);
    Tensor x = work_->alloc(DType::BF16, {H, T});
    if (inject_y != nullptr) {
        // hyper_connection_inject(*inject_y, *inject, residual) first; the BF16 form does it where it reads.
        Tensor target = residual;
        if (hc_int8_ != nullptr && T <= ops::kHcInt8MaxColumns) {
            ops::hyper_connection_inject(*inject_y, *inject, target, device_.stream);
        } else {
            ops::hyper_connection_inject_mix(*inject_y, *inject, target, p.norm, p.down.weight, p.up.weight,
                                             p.down.policy, dim(config_.hc.streams), dim(config_.hc.rank),
                                             config_.rms_norm_eps, x, p.combine ? inject : nullptr, *work_,
                                             device_.stream);
            return x;
        }
    }
    if (hc_int8_ != nullptr && T <= ops::kHcInt8MaxColumns) {
        // --hc-int8: decode-width calls read the int8 copies; wider ones keep the BF16 weights.
        const HcInt8Mixer& copies = hc_int8_->at(p);
        ops::hyper_connection_mix(residual, p.norm, copies.down, copies.up, dim(config_.hc.streams),
                                  dim(config_.hc.rank), config_.rms_norm_eps, x, p.combine ? inject : nullptr, *work_,
                                  device_.stream);
        return x;
    }
    ops::hyper_connection_mix(residual, p.norm, p.down.weight, p.up.weight, p.down.policy, dim(config_.hc.streams),
                              dim(config_.hc.rank), config_.rms_norm_eps, x, p.combine ? inject : nullptr, *work_,
                              device_.stream);
    return x;
}

bool Forward::fused_read(const HyperConnectionParameters& mixer, std::int32_t T) const noexcept {
    return hc_fused_read_ && hc_int8_ != nullptr && mixer.combine && T <= ops::kHcInt8MaxColumns;
}

Forward::MoeRead Forward::read_moe(const HyperConnectionParameters& mixer, const Tensor& router,
                                   const Tensor& shared_score, Tensor& residual, const Tensor& y, const Tensor& inject,
                                   std::int32_t* route_log) {
    const std::int32_t T = residual.ne[1], H = dim(config_.hidden_size), S = dim(config_.hc.streams);
    const std::int32_t E = dim(config_.moe->experts), K = dim(config_.moe->top_k);
    MoeRead read;
    read.x       = work_->alloc(DType::BF16, {H, T});
    read.inject  = work_->alloc(DType::FP32, {S, T});
    read.routing = {work_->alloc(DType::I32, {K, T}), work_->alloc(DType::FP32, {K, T}), work_->alloc(DType::FP32, {T})};
    const DeviceSpan dispatch_bytes = work_->alloc_bytes(ops::moe_dispatch_bytes(E, K * T));
    read.dispatch                   = ops::carve_moe_dispatch(dispatch_bytes.data, E, K * T);
    const DeviceSpan codes  = work_->alloc_bytes(ops::hc_fused_read_a8_code_bytes(H, T));
    const DeviceSpan scales = work_->alloc_bytes(ops::hc_fused_read_a8_scale_bytes(H, T));
    read.cast   = {static_cast<const std::int8_t*>(codes.data), static_cast<const float*>(scales.data)};
    read.forked = side_ != nullptr;
    ops::HcFusedReadOutputs out{.x         = read.x,
                                .inject    = read.inject,
                                .logits    = work_->alloc(DType::FP32, {E + 1, T}),
                                .routing   = read.routing,
                                .dispatch  = read.dispatch,
                                .route_log = route_log,
                                .a8_codes  = codes,
                                .a8_scales = scales};
    const HcInt8Mixer& copies = hc_int8_->at(mixer);
    const Tensor* rows[]      = {&router, &shared_score};
    // The Op's own workspace stays in use until its routing kernel ends, after the fork event it
    // records: a carve held for the layer (past the side stream's join), never a released scope the
    // shared expert's allocations could reuse.
    const std::int32_t rank = dim(config_.hc.rank);
    WorkspaceArena held(work_->alloc_bytes(ops::hc_fused_read_workspace_capacity_bytes(S, rank, T)));
    ops::hc_fused_read(residual, y, inject, mixer.norm, copies.down, copies.up, S, rank, config_.rms_norm_eps, rows,
                       K, out, held, device_.stream, side_ != nullptr ? side_->fork : nullptr);
    return read;
}

std::int32_t* Forward::route_log(std::uint32_t layer, std::size_t entries) const {
    if (experts_.route_log == nullptr) { return nullptr; }
    if (entries > experts_.route_stride) { throw std::logic_error("Qwen4Exp forward: the call exceeds the route log"); }
    return experts_.route_log + static_cast<std::size_t>(layer) * experts_.route_stride;
}

void Forward::ple(const PleParameters& p, Tensor& residual, const ForwardBatch& batch) {
    // A verification call records the convolution inputs for its commit and leaves the history.
    // Otherwise the one sequence's slot is updated in place. The slot index is state (no per-call
    // memset: a memset node splits the decode graph's kernel chain).
    const bool verify = batch.verify != nullptr;
    if (!batch.segments.empty()) {
        // Each segment's columns continue its own slot's convolution history.
        for (const ForwardSegment& segment : batch.segments) {
            ForwardState& slot = rows_->slot_state[static_cast<std::size_t>(segment.slot)];
            Tensor columns     = residual.slice(1, segment.column, segment.width);
            ple_inject(p, columns, batch.ngram_rows.slice(2, segment.column, segment.width), false, nullptr, slot.ple_conv,
                       slot.ple_slot, slot.ple_slot);
        }
        return;
    }
    ple_inject(p, residual, batch.ngram_rows, verify, verify ? &batch.verify->ple_inputs : nullptr, state_.ple_conv,
               state_.ple_slot, verify ? Tensor{} : state_.ple_slot);
}

void Forward::ple_inject(const PleParameters& p, Tensor& residual, const Tensor& ngram_rows, bool columnwise,
                         const Tensor* normalized_out, Tensor& states, const Tensor& source, const Tensor& destination) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual.ne[1], W = residual.ne[0], H = dim(config_.hidden_size);
    auto scope = work_->scope();
    Tensor e   = work_->alloc(DType::BF16, {dim(config_.ple->embed_dim), T});
    ops::ple_embed(ngram_rows, config_.ple->table.format, e, s);
    Tensor kv = work_->alloc(DType::BF16, {W + H, T});
    project_verify(e, p.projection, kv, columnwise);
    Tensor key   = work_->alloc(DType::BF16, {W, T});
    Tensor value = work_->alloc(DType::BF16, {H, T});
    {
        Tensor* parts[] = {&key, &value};
        ops::split_rows(kv, parts, s);
    }
    Tensor gated      = work_->alloc(DType::BF16, {W, T});
    Tensor normalized = normalized_out != nullptr ? *normalized_out : work_->alloc(DType::BF16, {W, T});
    ops::ple_gate(key, value, residual, p.key_norm, p.query_norm, p.conv_norm, dim(config_.hc.streams),
                  config_.rms_norm_eps, gated, normalized, s);
    ops::ple_conv_inject(gated, normalized, p.convolution, dim(config_.ple->conv_dilation), states, source, destination,
                         residual, s);
}

void Forward::project_verify(const Tensor& x, const LinearParameters& p, Tensor& out, bool columnwise) {
    const cudaStream_t s = device_.stream;
    if (!columnwise || x.ne[1] == 1) {
        project(x, p, out, *work_, s, ggml_decode_mma_);
        return;
    }
    if (ops::linear_columnwise_supported(p.weight)) {
        // The per-column calls below in one launch (the same bits).
        ops::linear_columnwise(x, p.weight, out, linear_policy(p, ggml_decode_mma_), s);
        return;
    }
    for (std::int32_t t = 0; t < x.ne[1]; ++t) {
        Tensor column = out.slice(1, t, 1);
        project(x.slice(1, t, 1), p, column, *work_, s, ggml_decode_mma_);
    }
}

Tensor Forward::gdn(const GdnParameters& p, const Tensor& x, std::uint32_t index, const ForwardBatch& batch, Tensor y) {
    const cudaStream_t s = device_.stream;
    const auto& g        = config_.gdn;
    const std::int32_t T = x.ne[1];
    const std::int32_t C = dim(g.conv_channels()), KW = dim(g.key_width()), VW = dim(g.value_width());
    const std::int32_t NV = dim(g.value_heads), NK = dim(g.key_heads), DK = dim(g.key_head_dim),
                       DV = dim(g.value_head_dim);
    // A verification call projects its convolution inputs straight into the replay records.
    GdnReplayRecordLayer records;
    if (batch.verify != nullptr) { records = batch.verify->gdn.layer(static_cast<std::int32_t>(index), 1); }
    // What the recurrence and the output read first, then (in a scope of their own, released before the recurrence
    // takes its scratch) the convolution's input and the control rows.
    Tensor z    = work_->alloc(DType::BF16, {VW, T});
    Tensor gate = work_->alloc(DType::FP32, {NV, T});
    Tensor beta = work_->alloc(DType::FP32, {NV, T});
    Tensor q    = work_->alloc(DType::BF16, {KW, T});
    Tensor k    = work_->alloc(DType::BF16, {KW, T});
    Tensor v    = work_->alloc(DType::BF16, {VW, T});
    {
    auto conv_scope = work_->scope();
    Tensor qkv = batch.verify != nullptr ? records.conv.view({C, T}) : work_->alloc(DType::BF16, {C, T});
    project_pair(x, p.qkv, p.z, qkv, z, *work_, s, ggml_decode_mma_);
    Tensor ab = work_->alloc(DType::BF16, {2 * NV, T});
    project_verify(x, p.control, ab, batch.verify != nullptr);
    // a and b straight from the control projection's halves (no split); the gates are computed in
    // the convolution's launch below.
    const bool packed_gates = NV == 48 || NV == 32; // the gate job's head counts (gdn_gate_job.h)
    if (!packed_gates) {
        Tensor a = work_->alloc(DType::BF16, {NV, T});
        Tensor b = work_->alloc(DType::BF16, {NV, T});
        Tensor* parts[] = {&a, &b};
        ops::split_rows(ab, parts, s);
        ops::gdn_gating_decay(a, b, p.decay, p.dt_bias, gate, beta, s);
    }

    if (!batch.segments.empty()) {
        // Each segment's convolution and recurrence continue its own slot's state.
        for (const ForwardSegment& segment : batch.segments) {
            ForwardState& slot = rows_->slot_state[static_cast<std::size_t>(segment.slot)];
            Tensor& state      = slot.gdn_conv.at(index);
            const std::int32_t c0 = segment.column, w = segment.width;
            Tensor qs = q.slice(1, c0, w), ks = k.slice(1, c0, w), vs = v.slice(1, c0, w);
            Tensor gs = gate.slice(1, c0, w), bs = beta.slice(1, c0, w);
            if (packed_gates) {
                ops::causal_conv1d_silu_split_gated(qkv.slice(1, c0, w), p.convolution, state, state, qs, ks, vs,
                                                    ab.slice(1, c0, w), p.decay, p.dt_bias, gs, bs, s);
            } else {
                ops::causal_conv1d_silu_split(qkv.slice(1, c0, w), p.convolution, state, state, qs, ks, vs, s);
            }
        }
    } else {
    Tensor& conv_state = state_.gdn_conv.at(index);
    // Verification reads the live convolution window and discards the advanced one.
    Tensor conv_out = batch.verify != nullptr ? batch.verify->conv_scratch : conv_state;
    if (packed_gates) {
        ops::causal_conv1d_silu_split_gated(qkv, p.convolution, conv_state, conv_out, q, k, v, ab, p.decay, p.dt_bias,
                                            gate, beta, s);
    } else {
        ops::causal_conv1d_silu_split(qkv, p.convolution, conv_state, conv_out, q, k, v, s);
    }
    }
    } // conv_scope
    const GdnQk qk     = gdn_qk(q, k, DK, NK, NV, T, gdn_head_map_, *work_, s);
    const std::int32_t NQ = qk.q.ne[1];
    Tensor o = work_->alloc(DType::BF16, {DV, NV, T});
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(DK)));
    if (batch.verify != nullptr) {
        // The recurrence from the live state, which it leaves unchanged; the q/k (one key head per
        // value head, or the key heads under the tiled map), v and {g, beta} go to the records the
        // commit folds.
        Tensor& recurrent = state_.gdn_recurrent.at(index);
        const Tensor states = recurrent.view({DK, DV, NV, 1});
        Tensor out          = o.view({DV, NV, T, 1});
        ops::gated_delta_net_replay_record(qk.q.view({DK, NQ, T, 1}), qk.k.view({DK, NQ, T, 1}), v.view({DV, NV, T, 1}),
                                           gate.view({NV, T, 1}), beta.view({NV, T, 1}), scale, states, Tensor{},
                                           batch.verify->initial_slot, records.key, records.value, records.gate,
                                           out, s, qk.map);
    } else if (!batch.segments.empty()) {
        const Tensor v3 = v.view({DV, NV, T});
        for (const ForwardSegment& segment : batch.segments) {
            const std::int32_t c0 = segment.column, w = segment.width;
            Tensor os = o.slice(2, c0, w);
            ops::gated_delta_net(qk.q.slice(2, c0, w), qk.k.slice(2, c0, w), v3.slice(2, c0, w), gate.slice(1, c0, w),
                                 beta.slice(1, c0, w), scale, /*normalize_qk=*/true, *work_,
                                 rows_->slot_state[static_cast<std::size_t>(segment.slot)].gdn_recurrent.at(index), os,
                                 device_.execution_view(), qk.map);
        }
    } else {
        // gdn_slice_columns: a wide call's recurrence in slices of whole chunks, one launch's bits.
        const std::int32_t slice = gdn_slice_columns(T);
        const Tensor v3          = v.view({DV, NV, T});
        for (std::int32_t c0 = 0; c0 < T; c0 += slice) {
            const std::int32_t w = std::min(slice, T - c0);
            Tensor os            = o.slice(2, c0, w);
            ops::gated_delta_net(qk.q.slice(2, c0, w), qk.k.slice(2, c0, w), v3.slice(2, c0, w), gate.slice(1, c0, w),
                                 beta.slice(1, c0, w), scale, /*normalize_qk=*/true, *work_,
                                 state_.gdn_recurrent.at(index), os, device_.execution_view(), qk.map);
        }
    }
    Tensor normed = work_->alloc(DType::BF16, {DV, NV * T});
    ops::gated_rmsnorm(o.view({DV, NV * T}), p.norm, z.view({DV, NV * T}),
                       g.output_gate == GateActivation::Sigmoid ? ops::RmsGate::Sigmoid : ops::RmsGate::Silu,
                       config_.rms_norm_eps, normed, device_.execution_view());
    project(normed.view({VW, T}), p.output, y, *work_, s, ggml_decode_mma_);
    adapt_mixer_output(normed.view({VW, T}), y);
    return y;
}

Tensor Forward::attention(const AttentionParameters& p, const Tensor& x, std::uint32_t index,
                          const ForwardBatch& batch, Tensor y) {
    const cudaStream_t s = device_.stream;
    const auto& a        = config_.attention;
    const std::int32_t T = x.ne[1];
    const std::int32_t D = dim(a.head_dim), NH = dim(a.heads), KVH = dim(a.kv_heads), QW = dim(a.query_width());
    const std::int32_t IH = dim(config_.qsa.index_heads), ID = dim(config_.qsa.index_head_dim);
    // Query and gate rows interleave per head: [D query rows, D gate rows] for each of NH heads.
    Tensor qg = work_->alloc(DType::BF16, {2 * QW, T});
    project(x, p.query_gate, qg, *work_, s, ggml_decode_mma_);
    Tensor q    = work_->alloc(DType::BF16, {D, NH, T});
    Tensor gate = work_->alloc(DType::BF16, {D, NH, T});
    {
        Tensor qf = q.view({D, NH * T}), gf = gate.view({D, NH * T});
        Tensor* parts[] = {&qf, &gf};
        ops::split_rows(qg.view({2 * D, NH * T}), parts, s);
    }
    Tensor k = work_->alloc(DType::BF16, {D, KVH, T});
    Tensor v = work_->alloc(DType::BF16, {D, KVH, T});
    {
        Tensor kf = k.view({D * KVH, T}), vf = v.view({D * KVH, T});
        project_pair(x, p.key, p.value, kf, vf, *work_, s, ggml_decode_mma_);
    }
    // The indexer's BF16 rows in FP32, then rounded once to BF16 (Linear's BF16 output boundary).
    Tensor iq = work_->alloc(DType::BF16, {ID, IH, T});
    // A verification call records the raw index keys for the tail commit.
    Tensor ik = batch.verify != nullptr
                    ? batch.verify->qsa_keys.slice(2, static_cast<std::int32_t>(index), 1).view({ID, T})
                    : work_->alloc(DType::BF16, {ID, T});
    {
        const Tensor* rows[] = {&p.index_query, &p.index_key};
        Tensor iqf           = iq.view({IH * ID, T});
        if (ops::projection_bf16_split_supported(T, x.ne[0])) {
            // Rounded and split in the projection's launch (the same bits).
            ops::projection_bf16_split(x, rows, iqf, ik, s);
        } else {
            Tensor indexed = work_->alloc(DType::FP32, {IH * ID + ID, T});
            ops::projection_fp32(x, rows, indexed, s);
            Tensor index_rows = work_->alloc(DType::BF16, {IH * ID + ID, T});
            ops::cast_fp32_to_bf16(indexed, index_rows, s);
            Tensor* parts[] = {&iqf, &ik};
            ops::split_rows(index_rows, parts, s);
        }
    }
    Tensor qn = work_->alloc(DType::BF16, {D, NH, T});
    Tensor kn = work_->alloc(DType::BF16, {D, KVH, T});
    // The q/k norms, then interleaved MRoPE over the three-axis RoPE positions (an image's tokens
    // take the frontend's grid positions, later tokens their index plus the prompt's rope delta; a
    // text token's equal axes give the 1-D rotation bit for bit, as the kernel computes
    // position[axis] * frequency), in one launch where the shapes allow.
    ops::rmsnorm_pair_rope(q, p.query_norm, qn, k, p.key_norm, kn, config_.rms_norm_eps, batch.rope_positions,
                           dim(config_.rope.rotary_dim), config_.rope.theta, device_.execution_view());

    const auto geometry = qsa_geometry(config_);
    if (!batch.segments.empty()) {
        // Each segment appends to, pools from, selects over and attends to its own slot's KV and tail.
        ops::qsa_index_query(batch.rope_positions, p.index_query_norm, geometry, iq, s);
        const std::int32_t top = dim(config_.qsa.budget / config_.qsa.compress_ratio);
        Tensor selected = work_->alloc(DType::I32, {top, T});
        Tensor counts   = work_->alloc(DType::I32, {T});
        Tensor out      = work_->alloc(DType::BF16, {D, NH, T});
        for (std::size_t i = 0; i < batch.segments.size(); ++i) {
            const ForwardSegment& segment = batch.segments[i];
            const std::int32_t c0 = segment.column, w = segment.width;
            ForwardKV& kv         = rows_->slot_kv[static_cast<std::size_t>(segment.slot)];
            ForwardState& slot    = rows_->slot_state[static_cast<std::size_t>(segment.slot)];
            const PagedKVLayerView& cache = kv.layers.at(index);
            const Tensor positions = batch.positions.slice(0, c0, w);
            ops::kv_cache_append(kn.slice(2, c0, w), v.slice(2, c0, w), positions, cache, s);
            ops::qsa_pool_keys(ik.slice(1, c0, w), positions, segment_rope_[i], segment.block_start_rope,
                               p.index_key_norm, geometry, kv.block_table, slot.qsa_tails.at(index), kv.pooled.at(index), s);
            Tensor sel = selected.slice(1, c0, w), cnt = counts.slice(0, c0, w);
            ops::qsa_select_blocks(iq.slice(2, c0, w), positions, kv.block_table, kv.pooled.at(index), geometry,
                                   {kv.max_visible_keys}, *work_, sel, cnt, device_.execution_view());
            Tensor os = out.slice(2, c0, w);
            ops::qsa_attention(qn.slice(2, c0, w), positions, sel, cnt, {D, NH, KVH}, geometry,
                               static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))), cache, *work_, os,
                               device_.execution_view());
        }
        ops::sigmoid_mul(gate, out, s);
        project(out.view({QW, T}), p.output, y, *work_, s, ggml_decode_mma_);
        adapt_mixer_output(out.view({QW, T}), y);
        return y;
    }
    const PagedKVLayerView& cache = kv_.layers.at(index);
    ops::kv_cache_append(kn, v, batch.positions, cache, s);
    // Verification pools from a copy of the live tail (and advances the copy).
    Tensor tail = batch.verify != nullptr ? batch.verify->qsa_tails.at(index) : state_.qsa_tails.at(index);
    ops::qsa_pool_keys(ik, batch.positions, batch.rope_positions, batch.block_start_rope, p.index_key_norm, geometry,
                       kv_.block_table, tail, kv_.pooled.at(index), s);
    ops::qsa_index_query(batch.rope_positions, p.index_query_norm, geometry, iq, s);
    const std::int32_t top = dim(config_.qsa.budget / config_.qsa.compress_ratio);
    Tensor selected = work_->alloc(DType::I32, {top, T});
    Tensor counts   = work_->alloc(DType::I32, {T});
    ops::qsa_select_blocks(iq, batch.positions, kv_.block_table, kv_.pooled.at(index), geometry,
                           {kv_.max_visible_keys}, *work_, selected, counts, device_.execution_view(),
                           std::min(batch.positions_end, kv_.max_visible_keys));
    Tensor out = work_->alloc(DType::BF16, {D, NH, T});
    ops::qsa_attention(qn, batch.positions, selected, counts, {D, NH, KVH}, geometry,
                       static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))), cache, *work_, out,
                       device_.execution_view());
    // Output gate: out * sigmoid(gate), then o_proj.
    ops::sigmoid_mul(gate, out, s);
    project(out.view({QW, T}), p.output, y, *work_, s, ggml_decode_mma_);
    adapt_mixer_output(out.view({QW, T}), y);
    return y;
}

const std::vector<ops::MoeCpuChannel>* Forward::cpu_channels(const ForwardBatch& batch) const noexcept {
    if (batch.verify != nullptr) { return &experts_.cpu; }
    // A streamed call too: its misses are the experts the stream left out (beyond the ring, or the
    // cold set ExpertStream::Share left out).
    return batch.cpu_share ? &experts_.prefill_cpu : nullptr;
}

std::pair<Tensor, Tensor> Forward::feed_forward(const BlockParameters& block, std::uint32_t layer, const Tensor& y,
                                                Tensor& inject, Tensor& residual, Tensor* route_tap,
                                                const std::vector<ops::MoeCpuChannel>* cpu) {
    const std::int32_t T = residual.ne[1];
    if (block.moe && fused_read(block.mlp_hc, T)) {
        const MoeRead read = read_moe(block.mlp_hc, block.moe->router, block.moe->shared_score, residual, y, inject,
                                      route_log(layer, static_cast<std::size_t>(config_.moe->top_k) * T));
        Tensor ym = moe(*block.moe, read.x, layer, route_tap, cpu, &read, &read.inject, &residual);
        return {read.x, ym};
    }
    // The inject of the mixer's output and the feed-forward's mix, one Op: at prefill widths it reads the residual
    // once for both.
    Tensor xm = mix(block.mlp_hc, residual, &inject, &y);
    // The mixer's output is in the residual now: the MoE's result takes its place.
    Tensor ym = block.moe ? moe(*block.moe, xm, layer, route_tap, cpu, nullptr, &inject, &residual, &y)
                          : dense_ffn(*block.dense, xm, inject, residual);
    return {xm, ym};
}

Tensor Forward::dense_ffn(const DenseFfnParameters& p, const Tensor& x, const Tensor& inject, Tensor& residual) {
    const cudaStream_t s = device_.stream;
    std::optional<SharedLora> lora;
    if (lora_block_ != nullptr && lora_call_.any()) { lora = SharedLora{&lora_block_->ffn_down, &lora_call_, lora_work_.get()}; }
    Tensor y = swiglu(p.gate, p.up, p.down, x, dim(config_.dense->intermediate), dim(config_.hidden_size), *work_,
                      *work_, s, ggml_decode_mma_, lora ? &*lora : nullptr);
    ops::hyper_connection_inject(y, inject, residual, s);
    return y;
}

std::size_t Forward::experts_workspace_bytes(std::int32_t hidden, std::int32_t max_jobs, std::int32_t entries,
                                             std::int32_t columns, bool precast) {
    if (hidden == ops::offloaded_moe::kQwen4A3bShape.hidden) {
        return ops::moe_experts_narrow_workspace_bytes(ops::offloaded_moe::kQwen4A3bShape, max_jobs, entries, columns,
                                                       precast);
    }
    return ops::moe_experts_workspace_bytes(max_jobs, entries, columns, precast);
}

Tensor Forward::moe(const MoeParameters& p, const Tensor& x, std::uint32_t layer, Tensor* route_tap,
                    const std::vector<ops::MoeCpuChannel>* cpu_leg, const MoeRead* read, const Tensor* inject,
                    Tensor* residual, const Tensor* y_out) {
    const cudaStream_t s = device_.stream;
    const auto& m        = *config_.moe;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size), E = dim(m.experts), K = dim(m.top_k);
    const std::int32_t I = dim(m.shared_intermediate);
    // The selected sequences' LoRA on the shared expert's down projection (none in the drafter,
    // which calls shared_expert itself).
    std::optional<SharedLora> shared_lora_value;
    if (lora_block_ != nullptr && lora_call_.any()) {
        shared_lora_value = SharedLora{&lora_block_->ffn_down, &lora_call_, lora_work_.get()};
    }
    const SharedLora* shared_lora = shared_lora_value ? &*shared_lora_value : nullptr;
    // With the side stream the shared expert is enqueued first, beside everything below: its tensors
    // and the carve its Linears take scratch from are allocated before the routed experts' and stay
    // live until the join, so neither stream reuses memory the other may still be reading.
    Tensor shared;
    std::optional<SideFork> fork;
    if (side_) {
        // After the fused read the side stream waits for x alone (the fork event the read recorded).
        fork.emplace(*side_, s, read != nullptr && read->forked);
        WorkspaceArena scratch(work_->alloc_bytes(shared_expert_scratch_bytes(p, T, T)));
        shared = shared_expert(p, x, I, H, *work_, scratch, side_->stream, ggml_decode_mma_, shared_lora);
    }
    ops::MoeRouting routing;
    ops::MoeDispatch dispatch;
    const auto copy_route_tap = [&] {
        if (route_tap != nullptr &&
            cudaMemcpyAsync(route_tap->data, routing.ids.data, routing.ids.bytes(), cudaMemcpyDeviceToDevice, s) !=
                cudaSuccess) {
            throw std::runtime_error("Qwen4Exp forward: route tap copy failed");
        }
    };
    ops::MoeA8Input fused_precast{};
    if (read != nullptr) {
        // ForwardOptions::hc_fused_read: routed and dispatched (and logged) by the read.
        routing  = read->routing;
        dispatch = read->dispatch;
        copy_route_tap();
    } else {
        Tensor logits = work_->alloc(DType::FP32, {E + 1, T});
        {
            const Tensor* rows[] = {&p.router, &p.shared_score};
            ops::projection_fp32(x, rows, logits, s);
        }
        routing = {work_->alloc(DType::I32, {K, T}), work_->alloc(DType::FP32, {K, T}), work_->alloc(DType::FP32, {T})};
        if (!moe_fused_route_) {
            ops::moe_route(logits, K, routing, s);
            copy_route_tap();
        }
        // The dispatch writes the raw ids to the route log (same layout as routing.ids).
        std::int32_t* const log         = route_log(layer, static_cast<std::size_t>(K) * T);
        const DeviceSpan dispatch_bytes = work_->alloc_bytes(ops::moe_dispatch_bytes(E, K * T));
        dispatch                        = ops::carve_moe_dispatch(dispatch_bytes.data, E, K * T);
        if (moe_fused_route_) {
            // ForwardOptions::moe_fused_route: one launch for a call of at most 16 columns, the two Ops
            // otherwise; the tap then copies the same ids. When staging is bypassed (full VRAM cache)
            // and precast is active on Qwen4 decode/verify, piggyback precast onto the idle SMs of
            // route_dispatch_256_kernel so precast_kernel takes 0 ms!
            // Volta only (volta-revival port): moe_route_dispatch_precast's fused route is sm_70's.
#if defined(NINFER_SM70)
            constexpr bool kFusedPrecast = true;
#else
            constexpr bool kFusedPrecast = false;
#endif
            if (kFusedPrecast && moe_precast_input_ && experts_.staging_slots == 0 &&
                H == ops::offloaded_moe::kQwen4A3bShape.hidden && T <= ops::kMoeRouteDispatchColumns &&
                E <= 256 && K * T <= 128) {
                const DeviceSpan q_span = work_->alloc_bytes(static_cast<std::size_t>(T) * H);
                const DeviceSpan d_span = work_->alloc_bytes(static_cast<std::size_t>(T) * (H / 32) * sizeof(float));
                auto* q_ptr             = static_cast<std::int8_t*>(q_span.data);
                auto* d_ptr             = static_cast<float*>(d_span.data);
                if (ops::moe_route_dispatch_precast(logits, K, routing, dispatch, log, x, q_ptr, d_ptr, s)) {
                    fused_precast = ops::MoeA8Input{q_ptr, d_ptr};
                }
            } else {
                ops::moe_route_dispatch(logits, K, routing, dispatch, log, s);
            }
            copy_route_tap();
        } else {
            ops::moe_dispatch(routing, E, dispatch, log, s);
        }
    }
    ops::MoeExpertSource source{.format        = p.bank->format,
                                .frame_base    = experts_.frame_base,
                                .frames        = experts_.frames.at(layer),
                                .host_records  = p.bank->device_records,
                                .record_stride = p.bank->record_stride,
                                .frame_stride  = experts_.frame_stride,
                                .error         = experts_.error,
                                .staging_base  = experts_.staging_base,
                                .staging_slots = experts_.staging_slots,
                                .zero_copy_misses = experts_.zero_copy_misses};
    source.precast_input   = moe_precast_input_;
    source.gate_up_variant = gate_up_variant(moe_gate_up_registers_);
    if (!experts_.host_slots.empty()) { ops::set_host_slots(source, experts_.host_slots.at(layer)); }
    // A verification call's misses (ForwardExperts::cpu) or a prefill call's CPU share (prefill_cpu)
    // may go to the CPU miss service: the experts return before placing the CPU's outputs, and the
    // wait below places them once the shared expert is enqueued, so the host computes them beside the
    // GPU's experts (and their staging) and the shared expert.
    const bool cpu = cpu_leg != nullptr && !cpu_leg->empty();
    if (cpu) { source.cpu = (*cpu_leg)[layer]; }
    if (cpu && cpu_leg == &experts_.prefill_cpu && prefill_cpu_all_) { // set_prefill_cpu_all
        source.cpu.share_num = 1;
        source.cpu.share_den = 1;
        // Every miss of a short call goes to the CPU: at most 8 columns each, or the CPU would take
        // the wide ones too and become the call's bottleneck (308-token prompts: +10%).
        source.cpu.max_job_columns = std::min(source.cpu.max_job_columns, ops::offloaded_moe::kMaxColumns);
    }
    ExpertStream* stream = experts_.stream != nullptr && experts_.stream->active() ? experts_.stream : nullptr;
    if (stream != nullptr) {
        source.frames = stream->table(layer);
        // A streamed call's misses are the cold set its stream left out (which already encodes the
        // prefill share) and any experts beyond the ring: the CPU takes every one of at most the
        // channel's max_job_columns (--prefill-cpu-max-columns), slots permitting. When the stream
        // covers every miss (no cold set left out), keep the configured share_num/share_den so the
        // CPU can still assist on RAM-backed small-column experts without stage_kernel fallback.
        // (Volta only, volta-revival port: other cards take every miss as before.)
#if defined(NINFER_SM70)
        const bool keep_share = stream->covers_all();
#else
        const bool keep_share = false;
#endif
        if (cpu && cpu_leg == &experts_.prefill_cpu && !keep_share) {
            source.cpu.share_num = 1;
            source.cpu.share_den = 1;
        }
        // Every non-resident expert streamed: no staging pass (one pass over every job).
        // When a lent prefill does not cover every miss, restore staging if full-cache mode cleared it.
        if (stream->covers_all()) {
            source.staging_slots = 0;
            if (!cpu && source.host_slots) {
                source.host_slots   = 0;
                source.host_records = source.frame_base;
            }
        } else if (source.staging_slots == 0 && source.staging_base != nullptr) {
            source.staging_slots = 64;
        }
        stream->before_experts(layer, s);
    }
    Tensor outputs              = work_->alloc(DType::BF16, {H, K * T});
    const std::int32_t max_jobs = std::min(E, K * T);
    const ops::MoeA8Input a8_in = read != nullptr ? read->cast : fused_precast;
    const bool ws_precast       = moe_precast_input_ && a8_in.codes == nullptr;
    const DeviceSpan expert_ws = work_->alloc_bytes(experts_workspace_bytes(H, max_jobs, K * T, T, ws_precast));
    ops::moe_experts(x, dispatch, source, K, max_jobs, expert_ws.data, outputs, s, /*wait_for_cpu=*/!cpu, a8_in);
    if (stream != nullptr) { stream->after_experts(layer, s); }

    if (fork) {
        fork->join();
    } else {
        shared = shared_expert(p, x, I, H, *work_, *work_, s, ggml_decode_mma_, shared_lora);
    }
    // The CPU's outputs, before the combine reads them (the experts' workspace is still reserved: it
    // was allocated before the shared expert's tensors and the scope ends with the layer).
    if (cpu) { ops::moe_experts_cpu_wait(x, dispatch, source, max_jobs, expert_ws.data, outputs, s); }
    // ForwardOptions::lora: the selected sequences' routed ablation on every routed expert's output.
    if (lora_ != nullptr && lora_call_.any()) { apply_routed_ablation(*lora_, layer, outputs, K, lora_call_, s); }
    Tensor y = y_out != nullptr ? *y_out : work_->alloc(DType::BF16, {H, T});
    if (inject != nullptr && residual != nullptr) {
        ops::moe_combine_inject(outputs, routing, shared, y, *inject, *residual, s);
    } else {
        ops::moe_combine(outputs, routing, shared, y, s);
    }
    return y;
}

// ------------------------------------------------------------------------- several sequences
// Column b of a rows call is one decode step of slot slots[b]. The per-column Ops (embedding, the
// mixers, GGML Linears, norms, RoPE, the index query, MoE and the head) take the B columns as one
// call; the two BF16 Linears run one column at a time; the convolution windows, recurrent states and
// PLE histories are updated in each row's slot by the slotted Ops; the QSA Ops that read or write
// a row's KV, pooled keys and index-key tail run once per row through its own block table.

void Forward::run_rows(const ForwardRowsBatch& batch, Tensor& logits) {
    run_rows_front(batch);
    run_rows_back(batch, logits);
}

void Forward::run_rows_front(const ForwardRowsBatch& batch) {
    if (!rows_) { throw std::logic_error("Qwen4Exp forward: run_rows needs the slotted state"); }
    const auto B     = static_cast<std::int32_t>(batch.slots.size());
    const auto slots = static_cast<std::int32_t>(rows_->slot_state.size());
    bool distinct    = B >= 1 && B <= kMaxForwardRows;
    for (std::int32_t b = 0; distinct && b < B; ++b) {
        const std::int32_t slot = batch.slots[static_cast<std::size_t>(b)];
        distinct = slot >= 0 && slot < slots &&
                   std::find(batch.slots.begin(), batch.slots.begin() + b, slot) == batch.slots.begin() + b;
    }
    if (!distinct || batch.slot_ids.numel() != B || batch.ids.ne[0] != B || batch.positions.ne[0] != B ||
        batch.rope_positions.ne[0] != B || batch.rope_positions.ne[1] != 3 || batch.row_rope.ne[0] != 3 ||
        batch.row_rope.ne[1] != B || batch.block_start_rope.ne[0] != 3 || batch.block_start_rope.ne[1] != B ||
        (config_.ple && batch.ngram_rows.ne[2] != B)) { // no n-gram rows without a PLE layer
        throw std::invalid_argument("Qwen4Exp forward: rows batch geometry is invalid");
    }
    const cudaStream_t s = device_.stream;
    const std::int32_t H = dim(config_.hidden_size), W = dim(config_.residual_width());
    work_->reset();
    residual_ = work_->alloc(DType::BF16, {W, B});
    {
        auto scope = work_->scope();
        Tensor x0  = work_->alloc(DType::BF16, {H, B});
        embed(batch.ids, x0, s);
        ops::hyper_connection_expand(x0, dim(config_.hc.streams), residual_, s);
    }
    const std::uint32_t split = rows_layer();
    for (std::uint32_t l = 0; l < split; ++l) {
        try {
            layer_rows(l, batch);
        } catch (const std::exception& error) {
            throw std::runtime_error("qwen4_exp/rows/layers/" + std::to_string(l) + ": " + error.what());
        }
    }
}

void Forward::run_rows_back(const ForwardRowsBatch& batch, Tensor& logits) {
    const auto B = static_cast<std::int32_t>(batch.slots.size());
    if (residual_.data == nullptr || residual_.ne[1] != B || logits.dtype != DType::FP32 ||
        logits.ne[0] != dim(config_.vocab_size) || logits.ne[1] != B) {
        throw std::invalid_argument("Qwen4Exp forward: the rows back part needs its front's batch and FP32 logits");
    }
    const cudaStream_t s = device_.stream;
    for (std::uint32_t l = rows_layer(); l < config_.num_hidden_layers; ++l) {
        try {
            layer_rows(l, batch);
        } catch (const std::exception& error) {
            throw std::runtime_error("qwen4_exp/rows/layers/" + std::to_string(l) + ": " + error.what());
        }
    }
    if (batch.residual_out.data != nullptr) {
        if (batch.residual_out.bytes() != residual_.bytes()) {
            throw std::invalid_argument("Qwen4Exp forward: residual_out must be BF16 [S*H, B]");
        }
        CUDA_CHECK(cudaMemcpyAsync(batch.residual_out.data, residual_.data, residual_.bytes(),
                                   cudaMemcpyDeviceToDevice, s));
    }
    {
        auto scope     = work_->scope();
        Tensor final_x = mix(parameters_.final_mixer, residual_, nullptr);
        ops::projection_fp32(final_x, parameters_.output_head, logits, s);
        adapt_head(final_x, logits, batch.lora, 1);
    }
    residual_ = Tensor{};
}

void Forward::layer_rows(std::uint32_t layer, const ForwardRowsBatch& batch) {
    const cudaStream_t s = device_.stream;
    const std::int32_t B = residual_.ne[1];
    const auto& block    = parameters_.layers[layer];
    auto scope           = work_->scope();
    const LoraLayerScope lora(*this, layer, batch.lora, 1);
    if (block.ple) {
        ple_inject(*block.ple, residual_, batch.ngram_rows, /*columnwise=*/true, nullptr, rows_->state.ple_conv,
                   batch.slot_ids, batch.slot_ids);
    }
    Tensor inject = work_->alloc(DType::FP32, {dim(config_.hc.streams), B});
    Tensor xa     = mix(block.attn_hc, residual_, &inject);
    drafter_tap(layer, xa);
    const std::uint32_t compact = config_.compact_layer_indices[layer];
    Tensor y = config_.layer_types[layer] == MixerKind::Gdn
                   ? gdn_rows(std::get<GdnParameters>(block.mixer), xa, compact, batch)
                   : attention_rows(std::get<AttentionParameters>(block.mixer), xa, compact, batch);
    feed_forward(block, layer, y, inject, residual_, nullptr, /*cpu=*/nullptr);
    steer(layer, residual_, batch.steer);
}

Tensor Forward::gdn_rows(const GdnParameters& p, const Tensor& x, std::uint32_t index, const ForwardRowsBatch& batch) {
    const cudaStream_t s = device_.stream;
    const auto& g        = config_.gdn;
    const std::int32_t B = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t C = dim(g.conv_channels()), KW = dim(g.key_width()), VW = dim(g.value_width());
    const std::int32_t NV = dim(g.value_heads), NK = dim(g.key_heads), DK = dim(g.key_head_dim),
                       DV = dim(g.value_head_dim);
    Tensor qkv = work_->alloc(DType::BF16, {C, B});
    Tensor z   = work_->alloc(DType::BF16, {VW, B});
    project_pair(x, p.qkv, p.z, qkv, z, *work_, s, ggml_decode_mma_);
    Tensor ab = work_->alloc(DType::BF16, {2 * NV, B});
    project_verify(x, p.control, ab, /*columnwise=*/true);
    Tensor gate = work_->alloc(DType::FP32, {NV, B});
    Tensor beta = work_->alloc(DType::FP32, {NV, B});
    // a and b straight from the control projection's halves (no split), at the gate job's head counts.
    if (NV == 48 || NV == 32) {
        ops::gdn_gating_decay_packed(ab, p.decay, p.dt_bias, gate, beta, s);
    } else {
        Tensor a = work_->alloc(DType::BF16, {NV, B});
        Tensor b = work_->alloc(DType::BF16, {NV, B});
        Tensor* parts[] = {&a, &b};
        ops::split_rows(ab, parts, s);
        ops::gdn_gating_decay(a, b, p.decay, p.dt_bias, gate, beta, s);
    }

    // Each row's convolution window, read and replaced in its slot (the snapshot form at one column
    // per row: the same arithmetic as the single-sequence split form).
    Tensor conv     = work_->alloc(DType::BF16, {C, B});
    Tensor conv_out = conv.view({C, 1, B});
    ops::causal_conv1d_silu_snapshot(qkv.view({C, 1, B}), p.convolution, rows_->state.gdn_conv.at(index), Tensor{},
                                     batch.slot_ids, batch.slot_ids, conv_out, s);
    Tensor q = work_->alloc(DType::BF16, {KW, B});
    Tensor k = work_->alloc(DType::BF16, {KW, B});
    Tensor v = work_->alloc(DType::BF16, {VW, B});
    {
        Tensor* parts[] = {&q, &k, &v};
        ops::split_rows(conv, parts, s);
    }
    const GdnQk qk     = gdn_qk(q, k, DK, NK, NV, B, gdn_head_map_, *work_, s);
    const std::int32_t NQ = qk.q.ne[1];
    // Each row's recurrence from its slot, in place (the one-token kernel of a T = 1 call).
    Tensor o           = work_->alloc(DType::BF16, {DV, NV, B});
    Tensor o_rows      = o.view({DV, NV, 1, B});
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(DK)));
    ops::gated_delta_net_batch_update(qk.q.view({DK, NQ, 1, B}), qk.k.view({DK, NQ, 1, B}), v.view({DV, NV, 1, B}),
                                      gate.view({NV, 1, B}), beta.view({NV, 1, B}), scale, /*normalize_qk=*/true,
                                      rows_->state.gdn_recurrent.at(index), batch.slot_ids, batch.slot_ids, o_rows, s,
                                      qk.map);
    Tensor normed = work_->alloc(DType::BF16, {DV, NV * B});
    ops::gated_rmsnorm(o.view({DV, NV * B}), p.norm, z.view({DV, NV * B}),
                       g.output_gate == GateActivation::Sigmoid ? ops::RmsGate::Sigmoid : ops::RmsGate::Silu,
                       config_.rms_norm_eps, normed, device_.execution_view());
    Tensor y = work_->alloc(DType::BF16, {H, B});
    project(normed.view({VW, B}), p.output, y, *work_, s, ggml_decode_mma_);
    adapt_mixer_output(normed.view({VW, B}), y);
    return y;
}

Tensor Forward::attention_rows(const AttentionParameters& p, const Tensor& x, std::uint32_t index,
                               const ForwardRowsBatch& batch) {
    const cudaStream_t s = device_.stream;
    const auto& a        = config_.attention;
    const std::int32_t B = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t D = dim(a.head_dim), NH = dim(a.heads), KVH = dim(a.kv_heads), QW = dim(a.query_width());
    const std::int32_t IH = dim(config_.qsa.index_heads), ID = dim(config_.qsa.index_head_dim);
    Tensor qg = work_->alloc(DType::BF16, {2 * QW, B});
    project(x, p.query_gate, qg, *work_, s, ggml_decode_mma_);
    Tensor q    = work_->alloc(DType::BF16, {D, NH, B});
    Tensor gate = work_->alloc(DType::BF16, {D, NH, B});
    {
        Tensor qf = q.view({D, NH * B}), gf = gate.view({D, NH * B});
        Tensor* parts[] = {&qf, &gf};
        ops::split_rows(qg.view({2 * D, NH * B}), parts, s);
    }
    Tensor k = work_->alloc(DType::BF16, {D, KVH, B});
    Tensor v = work_->alloc(DType::BF16, {D, KVH, B});
    {
        Tensor kf = k.view({D * KVH, B}), vf = v.view({D * KVH, B});
        project_pair(x, p.key, p.value, kf, vf, *work_, s, ggml_decode_mma_);
    }
    Tensor indexed = work_->alloc(DType::FP32, {IH * ID + ID, B});
    {
        const Tensor* rows[] = {&p.index_query, &p.index_key};
        ops::projection_fp32(x, rows, indexed, s);
    }
    Tensor index_rows = work_->alloc(DType::BF16, {IH * ID + ID, B});
    ops::cast_fp32_to_bf16(indexed, index_rows, s);
    Tensor iq = work_->alloc(DType::BF16, {ID, IH, B});
    Tensor ik = work_->alloc(DType::BF16, {ID, B});
    {
        Tensor iqf      = iq.view({IH * ID, B});
        Tensor* parts[] = {&iqf, &ik};
        ops::split_rows(index_rows, parts, s);
    }
    Tensor qn = work_->alloc(DType::BF16, {D, NH, B});
    Tensor kn = work_->alloc(DType::BF16, {D, KVH, B});
    {
        Tensor qn_rows = qn.view({D, NH * B}), kn_rows = kn.view({D, KVH * B});
        ops::rmsnorm_pair(q.view({D, NH * B}), p.query_norm, qn_rows, k.view({D, KVH * B}), p.key_norm,
                          kn_rows, config_.rms_norm_eps, true, s);
    }
    ops::rope(batch.rope_positions, dim(config_.rope.rotary_dim), config_.rope.theta, qn, kn, device_.execution_view());
    const auto geometry = qsa_geometry(config_);
    ops::qsa_index_query(batch.rope_positions, p.index_query_norm, geometry, iq, s);
    const std::int32_t top = dim(config_.qsa.budget / config_.qsa.compress_ratio);
    Tensor selected = work_->alloc(DType::I32, {top, B});
    Tensor counts   = work_->alloc(DType::I32, {B});
    Tensor out      = work_->alloc(DType::BF16, {D, NH, B});
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    for (std::int32_t b = 0; b < B; ++b) {
        const auto slot               = static_cast<std::size_t>(batch.slots[static_cast<std::size_t>(b)]);
        const ForwardKV& kv           = rows_->slot_kv[slot];
        const PagedKVLayerView& cache = kv.layers.at(index);
        const Tensor position         = batch.positions.slice(0, b, 1);
        const Tensor rope             = batch.row_rope.slice(1, b, 1).view({1, 3});
        ops::kv_cache_append(kn.slice(2, b, 1), v.slice(2, b, 1), position, cache, s);
        Tensor tail   = rows_->slot_state[slot].qsa_tails.at(index);
        Tensor pooled = kv.pooled.at(index);
        ops::qsa_pool_keys(ik.slice(1, b, 1), position, rope, batch.block_start_rope.slice(1, b, 1).view({3}),
                           p.index_key_norm, geometry, kv.block_table, tail, pooled, s);
        Tensor row_selected = selected.slice(1, b, 1);
        Tensor row_count    = counts.slice(0, b, 1);
        ops::qsa_select_blocks(iq.slice(2, b, 1), position, kv.block_table, pooled, geometry, {kv.max_visible_keys},
                               *work_, row_selected, row_count, device_.execution_view());
        Tensor row_out = out.slice(2, b, 1);
        ops::qsa_attention(qn.slice(2, b, 1), position, row_selected, row_count, {D, NH, KVH}, geometry, scale, cache,
                           *work_, row_out, device_.execution_view());
    }
    ops::sigmoid_mul(gate, out, s);
    Tensor y = work_->alloc(DType::BF16, {H, B});
    project(out.view({QW, B}), p.output, y, *work_, s, ggml_decode_mma_);
    adapt_mixer_output(out.view({QW, B}), y);
    return y;
}

// --------------------------------------------------------------------- a speculative round over several lanes
// Several rows' MTP verification at once (docs/maintainer/mtp-multi-row-lanes-design.md): row b's W
// columns batch into the dense Ops and the GDN recurrence (gated_delta_net_replay_record already
// takes a row dimension), and loop per row for QSA (no batched block-selection kernel exists; this
// reuses the exact single-sequence verify Ops ForwardVerify already uses for one row at W columns).

void Forward::run_rows_verify(const ForwardRowsVerifyBatch& batch, Tensor& logits) {
    run_rows_verify_front(batch);
    run_rows_verify_back(batch, logits);
}

void Forward::run_rows_verify_front(const ForwardRowsVerifyBatch& batch) {
    if (!rows_) { throw std::logic_error("Qwen4Exp forward: run_rows_verify needs the slotted state"); }
    if (batch.verify == nullptr) { throw std::invalid_argument("Qwen4Exp forward: run_rows_verify needs its verify scratch"); }
    const auto B     = static_cast<std::int32_t>(batch.slots.size());
    const auto W     = batch.width;
    const auto slots = static_cast<std::int32_t>(rows_->slot_state.size());
    bool distinct     = B >= 1 && W >= 1 && B <= kMaxForwardRows / std::max(W, 1);
    for (std::int32_t b = 0; distinct && b < B; ++b) {
        const std::int32_t slot = batch.slots[static_cast<std::size_t>(b)];
        distinct = slot >= 0 && slot < slots &&
                   std::find(batch.slots.begin(), batch.slots.begin() + b, slot) == batch.slots.begin() + b;
    }
    const std::int32_t T = B * W;
    if (!distinct || batch.slot_ids.numel() != B || batch.ids.ne[0] != T || batch.positions.ne[0] != T ||
        batch.rope_positions.ne[0] != T || batch.rope_positions.ne[1] != 3 || batch.block_start_rope.ne[0] != 3 ||
        batch.block_start_rope.ne[1] != B || (config_.ple && batch.ngram_rows.ne[2] != T)) {
        throw std::invalid_argument("Qwen4Exp forward: rows verify batch geometry is invalid");
    }
    const cudaStream_t s = device_.stream;
    const std::int32_t H = dim(config_.hidden_size), W32 = dim(config_.residual_width());
    work_->reset();
    residual_ = work_->alloc(DType::BF16, {W32, T});
    {
        auto scope = work_->scope();
        Tensor x0  = work_->alloc(DType::BF16, {H, T});
        embed(batch.ids, x0, s);
        ops::hyper_connection_expand(x0, dim(config_.hc.streams), residual_, s);
    }
    const std::uint32_t split = rows_layer();
    for (std::uint32_t l = 0; l < split; ++l) {
        try {
            layer_rows_verify(l, batch);
        } catch (const std::exception& error) {
            throw std::runtime_error("qwen4_exp/rows_verify/layers/" + std::to_string(l) + ": " + error.what());
        }
    }
}

void Forward::run_rows_verify_back(const ForwardRowsVerifyBatch& batch, Tensor& logits) {
    const auto B = static_cast<std::int32_t>(batch.slots.size()), W = batch.width, T = B * W;
    if (residual_.data == nullptr || residual_.ne[1] != T || logits.dtype != DType::FP32 ||
        logits.ne[0] != dim(config_.vocab_size) || logits.ne[1] != T) {
        throw std::invalid_argument("Qwen4Exp forward: the rows verify back part needs its front's batch and FP32 logits");
    }
    const cudaStream_t s = device_.stream;
    for (std::uint32_t l = rows_layer(); l < config_.num_hidden_layers; ++l) {
        try {
            layer_rows_verify(l, batch);
        } catch (const std::exception& error) {
            throw std::runtime_error("qwen4_exp/rows_verify/layers/" + std::to_string(l) + ": " + error.what());
        }
    }
    if (batch.residual_out.data != nullptr) {
        if (batch.residual_out.bytes() != residual_.bytes()) {
            throw std::invalid_argument("Qwen4Exp forward: residual_out must be BF16 [S*H, B*W]");
        }
        CUDA_CHECK(cudaMemcpyAsync(batch.residual_out.data, residual_.data, residual_.bytes(),
                                   cudaMemcpyDeviceToDevice, s));
    }
    {
        auto scope     = work_->scope();
        Tensor final_x = mix(parameters_.final_mixer, residual_, nullptr);
        ops::projection_fp32(final_x, parameters_.output_head, logits, s);
        adapt_head(final_x, logits, batch.lora, W);
    }
    residual_ = Tensor{};
}

void Forward::layer_rows_verify(std::uint32_t layer, const ForwardRowsVerifyBatch& batch) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual_.ne[1];
    const auto& block    = parameters_.layers[layer];
    auto scope           = work_->scope();
    const LoraLayerScope lora(*this, layer, batch.lora,
                              batch.lora.data != nullptr ? T / static_cast<std::int32_t>(batch.lora.numel()) : 1);
    if (block.ple) {
        // The round's inputs are recorded for the commit fold (per row, [C, W, B] -- matching what
        // ple_conv_commit wants later); the forward call here needs the same storage flattened to
        // [C, T], since ple_gate/ple_conv_inject process every row's columns in one dense call. The
        // live PLE history is read but left unchanged (an empty destination), as the single-row
        // verify path does; source_slots is correctly one entry per row (ple_conv_inject takes
        // I32[sequences], not one per column). The records hold every lane ([C, W, lanes]); a round of
        // B < lanes rows uses the first B, so only those are flattened.
        const Tensor& records = batch.verify->ple_inputs;
        const auto rows       = static_cast<std::int32_t>(batch.slots.size());
        Tensor flat           = records.slice(2, 0, rows).view({records.ne[0], T});
        ple_inject(*block.ple, residual_, batch.ngram_rows, /*columnwise=*/true, &flat, rows_->state.ple_conv,
                  batch.slot_ids, Tensor{});
    }
    Tensor inject = work_->alloc(DType::FP32, {dim(config_.hc.streams), T});
    Tensor xa     = mix(block.attn_hc, residual_, &inject);
    drafter_tap(layer, xa);
    const std::uint32_t compact = config_.compact_layer_indices[layer];
    Tensor y = config_.layer_types[layer] == MixerKind::Gdn
                   ? gdn_rows_verify(std::get<GdnParameters>(block.mixer), xa, compact, batch)
                   : attention_rows_verify(std::get<AttentionParameters>(block.mixer), xa, compact, batch);
    // A rows-verify call always has batch.verify set (rows_verify_batch always supplies it, unlike
    // the single-row path's ForwardBatch), so the CPU-miss channel cpu_channels() would select for
    // it is unconditionally experts_.cpu -- passing nullptr here (as the original version did)
    // silently dropped every CPU-miss expert's contribution to a rows-verify round's logits instead
    // of routing it through the configured fallback (codepulse, PR #451).
    feed_forward(block, layer, y, inject, residual_, nullptr, &experts_.cpu);
    steer(layer, residual_, batch.steer);
}

Tensor Forward::gdn_rows_verify(const GdnParameters& p, const Tensor& x, std::uint32_t index,
                                const ForwardRowsVerifyBatch& batch) {
    const cudaStream_t s = device_.stream;
    const auto& g        = config_.gdn;
    const std::int32_t B = static_cast<std::int32_t>(batch.slots.size()), W = batch.width;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t C = dim(g.conv_channels()), KW = dim(g.key_width()), VW = dim(g.value_width());
    const std::int32_t NV = dim(g.value_heads), NK = dim(g.key_heads), DK = dim(g.key_head_dim), DV = dim(g.value_head_dim);
    GdnReplayRecordLayer records = batch.verify->gdn.layer(static_cast<std::int32_t>(index), B);
    // The round's inputs are projected straight into the replay records (recorded, per row), as the
    // single-row verify path does.
    Tensor qkv = records.conv.view({C, T});
    Tensor z   = work_->alloc(DType::BF16, {VW, T});
    project_pair(x, p.qkv, p.z, qkv, z, *work_, s, ggml_decode_mma_);
    Tensor ab = work_->alloc(DType::BF16, {2 * NV, T});
    project_verify(x, p.control, ab, /*columnwise=*/true);
    Tensor gate = work_->alloc(DType::FP32, {NV, T});
    Tensor beta = work_->alloc(DType::FP32, {NV, T});
    // a and b straight from the control projection's halves (no split), at the gate job's head counts.
    if (NV == 48 || NV == 32) {
        ops::gdn_gating_decay_packed(ab, p.decay, p.dt_bias, gate, beta, s);
    } else {
        Tensor a = work_->alloc(DType::BF16, {NV, T});
        Tensor b = work_->alloc(DType::BF16, {NV, T});
        Tensor* parts[] = {&a, &b};
        ops::split_rows(ab, parts, s);
        ops::gdn_gating_decay(a, b, p.decay, p.dt_bias, gate, beta, s);
    }

    Tensor q = work_->alloc(DType::BF16, {KW, T});
    Tensor k = work_->alloc(DType::BF16, {KW, T});
    Tensor v = work_->alloc(DType::BF16, {VW, T});
    // The convolution replays each row's W columns from its own live window directly (the
    // "distinct state" form takes any disjoint input/output, with no shared slot-indexing scheme),
    // discarding the advanced window -- never touching the live state, like the single-row path.
    {
        Tensor discard = work_->alloc(DType::BF16, {C, 3});
        for (std::int32_t row = 0; row < B; ++row) {
            const std::int32_t slot = batch.slots[static_cast<std::size_t>(row)];
            Tensor live  = rows_->state.gdn_conv.at(index).slice(2, slot, 1).view({C, 3});
            Tensor x_row = qkv.slice(1, row * W, W);
            Tensor q_row = q.slice(1, row * W, W), k_row = k.slice(1, row * W, W), v_row = v.slice(1, row * W, W);
            ops::causal_conv1d_silu_split(x_row, p.convolution, live, discard, q_row, k_row, v_row, s);
        }
    }
    const GdnQk qk         = gdn_qk(q, k, DK, NK, NV, T, gdn_head_map_, *work_, s);
    const std::int32_t NQ  = qk.q.ne[1];
    Tensor o = work_->alloc(DType::BF16, {DV, NV, T});
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(DK)));
    // The recurrence replays from the real, shared per-lane state (left unchanged) in one call over
    // every active row; what the commit of an accepted prefix needs is recorded instead.
    Tensor states = rows_->state.gdn_recurrent.at(index);
    Tensor out    = o.view({DV, NV, W, B});
    ops::gated_delta_net_replay_record(qk.q.view({DK, NQ, W, B}), qk.k.view({DK, NQ, W, B}), v.view({DV, NV, W, B}),
                                       gate.view({NV, W, B}), beta.view({NV, W, B}), scale, states, Tensor{},
                                       batch.slot_ids, records.key, records.value, records.gate, out, s, qk.map);
    Tensor normed = work_->alloc(DType::BF16, {DV, NV * T});
    ops::gated_rmsnorm(o.view({DV, NV * T}), p.norm, z.view({DV, NV * T}),
                       g.output_gate == GateActivation::Sigmoid ? ops::RmsGate::Sigmoid : ops::RmsGate::Silu,
                       config_.rms_norm_eps, normed, device_.execution_view());
    Tensor y = work_->alloc(DType::BF16, {H, T});
    project(normed.view({VW, T}), p.output, y, *work_, s, ggml_decode_mma_);
    adapt_mixer_output(normed.view({VW, T}), y);
    return y;
}

Tensor Forward::attention_rows_verify(const AttentionParameters& p, const Tensor& x, std::uint32_t index,
                                      const ForwardRowsVerifyBatch& batch) {
    const cudaStream_t s = device_.stream;
    const auto& a        = config_.attention;
    const std::int32_t B = static_cast<std::int32_t>(batch.slots.size()), W = batch.width;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t D = dim(a.head_dim), NH = dim(a.heads), KVH = dim(a.kv_heads), QW = dim(a.query_width());
    const std::int32_t IH = dim(config_.qsa.index_heads), ID = dim(config_.qsa.index_head_dim);
    Tensor qg = work_->alloc(DType::BF16, {2 * QW, T});
    project(x, p.query_gate, qg, *work_, s, ggml_decode_mma_);
    Tensor q    = work_->alloc(DType::BF16, {D, NH, T});
    Tensor gate = work_->alloc(DType::BF16, {D, NH, T});
    {
        Tensor qf = q.view({D, NH * T}), gf = gate.view({D, NH * T});
        Tensor* parts[] = {&qf, &gf};
        ops::split_rows(qg.view({2 * D, NH * T}), parts, s);
    }
    Tensor k = work_->alloc(DType::BF16, {D, KVH, T});
    Tensor v = work_->alloc(DType::BF16, {D, KVH, T});
    {
        Tensor kf = k.view({D * KVH, T}), vf = v.view({D * KVH, T});
        project_pair(x, p.key, p.value, kf, vf, *work_, s, ggml_decode_mma_);
    }
    Tensor indexed = work_->alloc(DType::FP32, {IH * ID + ID, T});
    {
        const Tensor* rows[] = {&p.index_query, &p.index_key};
        ops::projection_fp32(x, rows, indexed, s);
    }
    Tensor index_rows = work_->alloc(DType::BF16, {IH * ID + ID, T});
    ops::cast_fp32_to_bf16(indexed, index_rows, s);
    Tensor iq = work_->alloc(DType::BF16, {ID, IH, T});
    Tensor qn = work_->alloc(DType::BF16, {D, NH, T});
    Tensor kn = work_->alloc(DType::BF16, {D, KVH, T});
    {
        Tensor qn_rows = qn.view({D, NH * T}), kn_rows = kn.view({D, KVH * T});
        ops::rmsnorm_pair(q.view({D, NH * T}), p.query_norm, qn_rows, k.view({D, KVH * T}), p.key_norm,
                          kn_rows, config_.rms_norm_eps, true, s);
    }
    ops::rope(batch.rope_positions, dim(config_.rope.rotary_dim), config_.rope.theta, qn, kn, device_.execution_view());
    const auto geometry = qsa_geometry(config_);
    const std::int32_t top = dim(config_.qsa.budget / config_.qsa.compress_ratio);
    Tensor out = work_->alloc(DType::BF16, {D, NH, T});
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    for (std::int32_t row = 0; row < B; ++row) {
        const auto slot                = static_cast<std::size_t>(batch.slots[static_cast<std::size_t>(row)]);
        const ForwardKV& kv            = rows_->slot_kv[slot];
        const PagedKVLayerView& cache  = kv.layers.at(index);
        Tensor pooled          = kv.pooled.at(index);
        Tensor position        = batch.positions.slice(0, row * W, W);
        // batch.rope_positions is axis-major (3 planes of T consecutive words each, T = B*W): row
        // b's W-wide sub-range of each plane is itself contiguous, but the 3 planes are T-strided,
        // not W-strided, so a plain slice of the fast axis is not a contiguous [W, 3] tensor (qsa's
        // Ops require one). Gather it into a small per-row scratch tensor instead.
        Tensor rope = work_->alloc(DType::I32, {W, 3});
        CUDA_CHECK(cudaMemcpy2DAsync(rope.data, static_cast<std::size_t>(W) * 4,
                                     static_cast<const std::byte*>(batch.rope_positions.data) + 4ULL * row * W,
                                     static_cast<std::size_t>(T) * 4, static_cast<std::size_t>(W) * 4, 3,
                                     cudaMemcpyDeviceToDevice, s));
        Tensor block_start       = batch.block_start_rope.slice(1, row, 1).view({3});
        Tensor kn_row = kn.slice(2, row * W, W), v_row = v.slice(2, row * W, W);
        Tensor index_rows_row = index_rows.slice(1, row * W, W);
        Tensor iq_row         = iq.slice(2, row * W, W);
        Tensor ik_row         = batch.verify->qsa_keys[static_cast<std::size_t>(row)]; // [Di, W, layers]
        Tensor ik_layer       = ik_row.slice(2, static_cast<std::int32_t>(index), 1).view({ID, W});
        {
            Tensor iqf       = iq_row.view({IH * ID, W});
            Tensor* parts[]  = {&iqf, &ik_layer};
            ops::split_rows(index_rows_row, parts, s);
        }
        ops::kv_cache_append(kn_row, v_row, position, cache, s);
        // A non-destructive pool: the tail scratch (staged from the live tail before this round
        // started, like the single-row verify path's own tail copy), never the live tail itself.
        Tensor tail   = batch.verify->qsa_tails.at(index).slice(2, row, 1).view({ID, dim(config_.qsa.compress_ratio) - 1});
        ops::qsa_pool_keys(ik_layer, position, rope, block_start, p.index_key_norm, geometry, kv.block_table, tail,
                           pooled, s);
        ops::qsa_index_query(rope, p.index_query_norm, geometry, iq_row, s);
        Tensor selected = work_->alloc(DType::I32, {top, W});
        Tensor counts   = work_->alloc(DType::I32, {W});
        ops::qsa_select_blocks(iq_row, position, kv.block_table, pooled, geometry, {kv.max_visible_keys},
                               *work_, selected, counts, device_.execution_view());
        Tensor row_out = out.slice(2, row * W, W);
        ops::qsa_attention(qn.slice(2, row * W, W), position, selected, counts, {D, NH, KVH}, geometry, scale, cache,
                           *work_, row_out, device_.execution_view());
    }
    ops::sigmoid_mul(gate, out, s);
    Tensor y = work_->alloc(DType::BF16, {H, T});
    project(out.view({QW, T}), p.output, y, *work_, s, ggml_decode_mma_);
    adapt_mixer_output(out.view({QW, T}), y);
    return y;
}

// ------------------------------------------------------------------------------- MTP drafter
// Adapted from Infernix a3edb450 src/models/qwen4_exp/execution/forward.cpp:666-785 (run_mtp,
// mtp_block). Modified for NInfer-3090: one sequence; BF16 projections in FP32 rows
// (projection_fp32) where K <= 3072, BF16 Linears for the fusion and attention-output
// projections; the routed experts are Q2_0 records served by offloaded_sparse_moe's narrow route
// from the device bank (every expert resident) instead of resident_moe; the draft head is the
// text model's GGML head over the public tokens (no proposal head, no draft log-probability).

namespace {

// FP32 rows of a BF16 projection, then one BF16 rounding (the drafter's projections).
Tensor project_rows(const Tensor& x, std::initializer_list<const Tensor*> rows, std::int32_t n, WorkspaceArena& work,
                    cudaStream_t s) {
    Tensor wide = work.alloc(DType::FP32, {n, x.ne[1]});
    ops::projection_fp32(x, std::span<const Tensor* const>(rows.begin(), rows.size()), wide, s);
    Tensor out = work.alloc(DType::BF16, {n, x.ne[1]});
    ops::cast_fp32_to_bf16(wide, out, s);
    return out;
}

} // namespace

Tensor Forward::mtp_attention(const MtpParameters& p, const Tensor& x, const MtpCall& call) {
    const cudaStream_t s = device_.stream;
    const auto& a        = config_.attention;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t D = dim(a.head_dim), NH = dim(a.heads), KVH = dim(a.kv_heads), QW = dim(a.query_width());
    const std::int32_t IH = dim(config_.qsa.index_heads), ID = dim(config_.qsa.index_head_dim);
    ForwardMtp& m         = *mtp_;
    Tensor kv = project_rows(x, {&p.key, &p.value}, 2 * D * KVH, *work_, s);
    Tensor k  = work_->alloc(DType::BF16, {D, KVH, T});
    Tensor v  = work_->alloc(DType::BF16, {D, KVH, T});
    {
        Tensor kf = k.view({D * KVH, T}), vf = v.view({D * KVH, T});
        Tensor* parts[] = {&kf, &vf};
        ops::split_rows(kv, parts, s);
    }
    Tensor index_rows = project_rows(x, {&p.index_query, &p.index_key}, IH * ID + ID, *work_, s);
    Tensor iq         = work_->alloc(DType::BF16, {ID, IH, T});
    Tensor ik         = call.key_records.data != nullptr ? call.key_records.view({ID, T}) : work_->alloc(DType::BF16, {ID, T});
    {
        Tensor iqf      = iq.view({IH * ID, T});
        Tensor* parts[] = {&iqf, &ik};
        ops::split_rows(index_rows, parts, s);
    }
    Tensor kn = work_->alloc(DType::BF16, {D, KVH, T});
    {
        Tensor kn_rows = kn.view({D, KVH * T});
        ops::rmsnorm(k.view({D, KVH * T}), p.key_norm, config_.rms_norm_eps, true, kn_rows, s);
    }
    const auto geometry = qsa_geometry(config_);
    Tensor tail         = call.tail;
    if (call.kv_only) {
        ops::rope(call.rope_positions, dim(config_.rope.rotary_dim), config_.rope.theta, kn, device_.execution_view());
        ops::kv_cache_append(kn, v, call.positions, m.kv, s);
        ops::qsa_pool_keys(ik, call.positions, call.rope_positions, call.block_start_rope, p.index_key_norm, geometry,
                           kv_.block_table, tail, m.pooled, s);
        return Tensor{};
    }
    Tensor qg   = project_rows(x, {&p.query_gate}, 2 * QW, *work_, s);
    Tensor q    = work_->alloc(DType::BF16, {D, NH, T});
    Tensor gate = work_->alloc(DType::BF16, {D, NH, T});
    {
        Tensor qf = q.view({D, NH * T}), gf = gate.view({D, NH * T});
        Tensor* parts[] = {&qf, &gf};
        ops::split_rows(qg.view({2 * D, NH * T}), parts, s);
    }
    Tensor qn = work_->alloc(DType::BF16, {D, NH, T});
    {
        Tensor qn_rows = qn.view({D, NH * T});
        ops::rmsnorm(q.view({D, NH * T}), p.query_norm, config_.rms_norm_eps, true, qn_rows, s);
    }
    ops::rope(call.rope_positions, dim(config_.rope.rotary_dim), config_.rope.theta, qn, kn, device_.execution_view());
    ops::kv_cache_append(kn, v, call.positions, m.kv, s);
    ops::qsa_pool_keys(ik, call.positions, call.rope_positions, call.block_start_rope, p.index_key_norm, geometry,
                       kv_.block_table, tail, m.pooled, s);
    ops::qsa_index_query(call.rope_positions, p.index_query_norm, geometry, iq, s);
    const std::int32_t top = dim(config_.qsa.budget / config_.qsa.compress_ratio);
    Tensor selected = work_->alloc(DType::I32, {top, T});
    Tensor counts   = work_->alloc(DType::I32, {T});
    ops::qsa_select_blocks(iq, call.positions, kv_.block_table, m.pooled, geometry, {kv_.max_visible_keys}, *work_,
                           selected, counts, device_.execution_view());
    Tensor out = work_->alloc(DType::BF16, {D, NH, T});
    ops::qsa_attention(qn, call.positions, selected, counts, {D, NH, KVH}, geometry,
                       static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))), m.kv, *work_, out,
                       device_.execution_view());
    ops::sigmoid_mul(gate, out, s);
    Tensor y = work_->alloc(DType::BF16, {H, T});
    project(out.view({QW, T}), p.output, y, *work_, s, ggml_decode_mma_);
    return y;
}

void Forward::run_mtp(const MtpCall& call) {
    work_->reset();
    mtp_block(call);
}

void Forward::mtp_cells(const MtpChunk& chunk, const Tensor& residual) {
    if (!mtp_) { throw std::logic_error("Qwen4Exp forward: MTP cells without the drafter"); }
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual.ne[1], W = dim(config_.residual_width());
    const std::int32_t cells = (chunk.prepend ? 1 : 0) + chunk.columns;
    const std::size_t column = static_cast<std::size_t>(W) * 2;
    const std::int32_t sub = chunk.subchunk;
    if (sub <= 0 || sub > mtp_->ones.ne[1] || sub > mtp_chunk_columns(T) ||
        chunk.columns < 0 || chunk.columns > T || chunk.saved.bytes() != column ||
        (cells > 0 && (chunk.ids.ne[0] != cells || chunk.positions.ne[0] != cells || chunk.rope_positions == nullptr ||
                       chunk.block_start_rope == nullptr))) {
        throw std::invalid_argument("Qwen4Exp forward: MTP chunk does not match the call");
    }
    // Cell v is `saved` (v = 0 when prepending) or call column v - prepend.
    const std::int32_t first_column = chunk.prepend ? -1 : 0;
    for (std::int32_t begin = 0; begin < cells; begin += sub) {
        const std::int32_t n = std::min(sub, cells - begin);
        auto scope  = work_->scope();
        Tensor rows = work_->alloc(DType::BF16, {W, n});
        auto* out   = static_cast<std::byte*>(rows.data);
        std::int32_t from = first_column + begin;
        if (from < 0) {
            CUDA_CHECK(cudaMemcpyAsync(out, chunk.saved.data, column, cudaMemcpyDeviceToDevice, s));
            out += column;
            from = 0;
        }
        const std::int32_t rest = first_column + begin + n - from;
        if (rest > 0) {
            CUDA_CHECK(cudaMemcpyAsync(out, static_cast<const std::byte*>(residual.data) + column * from, column * rest,
                                       cudaMemcpyDeviceToDevice, s));
        }
        const std::int32_t k = begin / sub;
        MtpCall call{.residuals        = rows,
                     .ids              = chunk.ids.slice(0, begin, n),
                     .positions        = chunk.positions.slice(0, begin, n),
                     .rope_positions   = Tensor(chunk.rope_positions + 3 * static_cast<std::size_t>(begin), DType::I32, {n, 3}),
                     .block_start_rope = Tensor(chunk.block_start_rope + 3 * static_cast<std::size_t>(k), DType::I32, {3}),
                     .tail             = mtp_->tail,
                     .kv_only          = true,
                     .vision           = chunk.vision != nullptr ? &chunk.vision[k] : nullptr};
        mtp_block(call);
    }
    CUDA_CHECK(cudaMemcpyAsync(chunk.saved.data, static_cast<const std::byte*>(residual.data) + column * (T - 1), column,
                               cudaMemcpyDeviceToDevice, s));
}

void Forward::mtp_block(const MtpCall& call) {
    if (!mtp_ || !parameters_.mtp) { throw std::logic_error("Qwen4Exp forward: the MTP drafter is not loaded"); }
    const cudaStream_t s = device_.stream;
    const auto& p        = *parameters_.mtp;
    const std::int32_t T = call.ids.ne[0], H = dim(config_.hidden_size), W = dim(config_.residual_width());
    const std::int32_t S = dim(config_.hc.streams);
    if (T <= 0 || call.residuals.ne[0] != W || call.residuals.ne[1] != T || call.positions.ne[0] != T ||
        call.rope_positions.ne[0] != T || call.rope_positions.ne[1] != 3 || call.block_start_rope.ne[0] != 3 ||
        call.tail.data == nullptr || (!call.kv_only && (T != 1 || call.residual_out.data == nullptr ||
                                                        call.drafts.data == nullptr)) ||
        (call.probs.data != nullptr && (call.kv_only || call.probs.ne[0] != 1)) ||
        T > mtp_->ones.ne[1]) {
        throw std::invalid_argument("Qwen4Exp forward: MTP call geometry is invalid");
    }
    auto scope = work_->scope();
    try {
        // Input fusion: R = fc_hidden(each stream of RMSNorm_{S*H}(rows)) + fc_embedding(RMSNorm_H(embed(id))).
        Tensor x0 = work_->alloc(DType::BF16, {H, T});
        embed(call.ids, x0, s);
        if (call.vision != nullptr && call.vision->columns.data != nullptr) {
            ops::scatter(call.vision->embeddings, call.vision->columns, x0, s);
        }
        Tensor e = work_->alloc(DType::BF16, {H, T});
        ops::rmsnorm(x0, p.embedding_norm, config_.rms_norm_eps, true, e, s);
        Tensor ep = work_->alloc(DType::BF16, {H, T});
        project(e, p.embedding_projection, ep, *work_, s, ggml_decode_mma_);
        Tensor hn = work_->alloc(DType::BF16, {W, T});
        ops::rmsnorm(call.residuals, p.hidden_norm, config_.rms_norm_eps, true, hn, s);
        Tensor residual = work_->alloc(DType::BF16, {W, T});
        {
            Tensor per_stream = residual.view({H, S * T});
            project(hn.view({H, S * T}), p.hidden_projection, per_stream, *work_, s, ggml_decode_mma_);
        }
        ops::hyper_connection_inject(ep, mtp_->ones.slice(1, 0, T), residual, s);
        const auto tap = [&](const Tensor& target, const Tensor& source) {
            if (call.tap == nullptr || target.data == nullptr) { return; }
            if (target.bytes() != source.bytes()) { throw std::invalid_argument("Qwen4Exp forward: MTP tap shape"); }
            CUDA_CHECK(cudaMemcpyAsync(target.data, source.data, source.bytes(), cudaMemcpyDeviceToDevice, s));
        };
        if (call.tap != nullptr) { tap(call.tap->fused, residual); }

        Tensor inject = work_->alloc(DType::FP32, {S, T});
        Tensor xa     = mix(p.attn_hc, residual, &inject);
        Tensor y      = mtp_attention(p, xa, call);
        if (call.kv_only) { return; }
        if (call.tap != nullptr) {
            tap(call.tap->mixer_in, xa);
            tap(call.tap->attention, y);
        }
        // MoE over the device-resident Q2_0 experts, with the shared expert. ForwardOptions::hc_fused_read
        // reads the block's input, routing and dispatch (no route log) in one Op.
        std::optional<MoeRead> read;
        Tensor xm, mlp_inject = inject;
        Tensor ym;
        if (p.dense) {
            // The dense drafter: its BF16 SwiGLU (Linears) on the block's mixed input.
            ops::hyper_connection_inject(y, inject, residual, s);
            xm = mix(p.mlp_hc, residual, &inject);
            ym = swiglu(p.dense->gate, p.dense->up, p.dense->down, xm, dim(config_.dense->intermediate), H, *work_,
                        *work_, s, /*ggml_decode_mma=*/false);
            if (call.tap != nullptr) {
                tap(call.tap->moe_in, xm);
                tap(call.tap->moe_out, ym);
            }
        } else {
            if (fused_read(p.mlp_hc, T)) {
                read       = read_moe(p.mlp_hc, p.router, p.shared_score, residual, y, inject, nullptr);
                xm         = read->x;
                mlp_inject = read->inject;
            } else {
                ops::hyper_connection_inject(y, inject, residual, s);
                xm = mix(p.mlp_hc, residual, &inject);
            }
            const auto& mc       = *config_.moe;
            const std::int32_t E = dim(mc.experts), K = dim(mc.top_k), SI = dim(mc.shared_intermediate);
            // The shared expert (BF16 rows projected in FP32: no Linear scratch), on the side stream
            // beside the routed experts or after them on `s`; its tensors are allocated where it is
            // enqueued and stay live until the combine.
            const auto shared_expert_rows = [&](cudaStream_t stream) {
                Tensor gu = project_rows(xm, {&p.shared_gate, &p.shared_up}, 2 * SI, *work_, stream);
                Tensor g  = work_->alloc(DType::BF16, {SI, T});
                Tensor u  = work_->alloc(DType::BF16, {SI, T});
                {
                    Tensor* parts[] = {&g, &u};
                    ops::split_rows(gu, parts, stream);
                }
                Tensor product = work_->alloc(DType::BF16, {SI, T});
                ops::silu_mul(g, u, product, stream);
                return project_rows(product, {&p.shared_down}, H, *work_, stream);
            };
            Tensor shared;
            std::optional<SideFork> fork;
            if (side_) {
                fork.emplace(*side_, s, read.has_value() && read->forked);
                shared = shared_expert_rows(side_->stream);
            }
            ops::MoeRouting routing;
            ops::MoeDispatch dispatch;
            if (read) {
                routing  = read->routing;
                dispatch = read->dispatch;
            } else {
                Tensor logits = work_->alloc(DType::FP32, {E + 1, T});
                {
                    const Tensor* rows[] = {&p.router, &p.shared_score};
                    ops::projection_fp32(xm, rows, logits, s);
                }
                routing = {work_->alloc(DType::I32, {K, T}), work_->alloc(DType::FP32, {K, T}),
                           work_->alloc(DType::FP32, {T})};
                if (!moe_fused_route_) { ops::moe_route(logits, K, routing, s); }
                const DeviceSpan dispatch_bytes = work_->alloc_bytes(ops::moe_dispatch_bytes(E, K * T));
                dispatch                        = ops::carve_moe_dispatch(dispatch_bytes.data, E, K * T);
                if (moe_fused_route_) {
                    ops::moe_route_dispatch(logits, K, routing, dispatch, nullptr, s);
                } else {
                    ops::moe_dispatch(routing, E, dispatch, nullptr, s);
                }
            }
            const ops::MoeExpertSource source{.format        = p.bank->format,
                                              .precast_input = moe_precast_input_,
                                              .gate_up_variant = gate_up_variant(moe_gate_up_registers_),
                                              .frame_base    = p.bank->device_records,
                                              .frames        = static_cast<const std::int32_t*>(mtp_frames_.data),
                                              .host_records  = p.bank->device_records,
                                              .record_stride = p.bank->record_stride,
                                              .frame_stride  = p.bank->record_stride};
            Tensor outputs              = work_->alloc(DType::BF16, {H, K * T});
            const std::int32_t max_jobs = std::min(E, K * T);
            const DeviceSpan expert_ws  =
                work_->alloc_bytes(ops::moe_experts_workspace_bytes(max_jobs, K * T, T, moe_precast_input_));
            ops::moe_experts(xm, dispatch, source, K, max_jobs, expert_ws.data, outputs, s, /*wait_for_cpu=*/true,
                             read ? read->cast : ops::MoeA8Input{});
            if (fork) {
                fork->join();
            } else {
                shared = shared_expert_rows(s);
            }
            ym = work_->alloc(DType::BF16, {H, T});
            ops::moe_combine(outputs, routing, shared, ym, s);
            if (call.tap != nullptr) {
                tap(call.tap->moe_in, xm);
                tap(call.tap->routes, routing.ids);
                tap(call.tap->moe_out, ym);
            }
        }
        ops::hyper_connection_inject(ym, mlp_inject, residual, s);
        CUDA_CHECK(cudaMemcpyAsync(call.residual_out.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s));

        // The draft: argmax of the text head over the public tokens, from BF16 logits. With a
        // reduced draft head (--mtp-draft-vocab) the argmax runs over its rows only, each the head
        // row of a listed public token, and maps back to that token id. Verification decides what
        // is emitted, so a draft the reduced head cannot propose only costs acceptance.
        const bool reduced       = draft_head_ids_ != nullptr && call.tap == nullptr;
        const Weight& head_w     = reduced ? draft_head_ : parameters_.output_head;
        Tensor final_x           = mix(p.final_mixer, residual, nullptr);
        Tensor head              = work_->alloc(DType::FP32, {head_w.n, T});
        ops::projection_fp32(final_x, head_w, head, s);
        if (call.tap != nullptr) {
            tap(call.tap->final_x, final_x);
            tap(call.tap->logits, head);
        }
        Tensor drafts            = call.drafts;
        const std::int32_t valid = reduced ? head_w.n : dim(parameters_.model.resources().public_token_count);
        if (call.probs.data != nullptr) {
            // The same ids (its argmax keys are the BF16 roundings) and the draft's probability.
            Tensor probs = call.probs;
            ops::argmax_probability(head, drafts, probs, valid, *work_, s);
        } else {
            Tensor narrow = work_->alloc(DType::BF16, {head_w.n, T});
            ops::cast_fp32_to_bf16(head, narrow, s);
            ops::argmax(narrow, drafts, valid, s);
        }
        if (reduced) { ops::proposal_remap_token_ids(drafts, draft_head_ids_, head_w.n, s); }
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("qwen4_exp/mtp: ") + error.what());
    }
}

std::size_t Forward::mtp_workspace_bytes(const TextConfig& c, std::int32_t columns, std::uint32_t max_visible_keys,
                                         DeviceExecutionView execution, bool moe_precast_input) {
    const std::size_t t = static_cast<std::size_t>(columns), bf = 2, f = 4;
    const std::size_t h = c.hidden_size, w = c.residual_width(), v = c.vocab_size;
    // A block at `columns` columns (as the text forward sizes one), the fusion's tensors, the
    // FP32 projection rows and the head's logits of one column, then their BF16 cast or the
    // probability Op's scratch in its place.
    const std::size_t draft = std::max<std::size_t>(
        v * bf, ops::argmax_probability_workspace_capacity_bytes(static_cast<std::int32_t>(v), 1, 1));
    return workspace_bytes(c, columns, max_visible_keys, execution, moe_precast_input) + (h * 4 + w * 2) * t * bf +
           (2 * std::size_t(c.attention.query_width()) + 2 * std::size_t(c.attention.key_width()) + 1024) * t * f +
           v * f + draft + (8ULL << 20);
}

} // namespace ninfer::models::qwen4_exp::execution
