#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/lora.h"
#include "models/qwen3_5/execution/steering.h"
#include "models/qwen3_5/execution/value_centring.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/numeric_tripwire.h"
#include "models/qwen3_5/execution/numeric_tripwire_report.h"
#include "models/qwen3_5/execution/workspace.h"
#include "models/qwen3_5/program/lossy/scout_plan.h"

#include "core/nvtx.h"
#include "models/qwen3_5/execution/overlay_staging.h"
#include "models/qwen3_5/execution/visual_scatter.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_control.h"
#include "ninfer/card_profile.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/attention_key_mass.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/hadamard_transform.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/top_logprobs.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_rows.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/mtp_pack.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/glimmer.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sparse_moe.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/softmax_attention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {
// Preserve one-token projection and FFN arithmetic when verifying a copied passage.
bool decode_columns(bool lookup, int batch, int width) {
    return lookup && batch == 1 && width > 1;
}

void copy_i32(const std::int32_t* source, Tensor& destination, cudaStream_t stream) {
    if (source == nullptr || destination.dtype != DType::I32 || !destination.is_contiguous() ||
        destination.data == nullptr) {
        throw std::invalid_argument("copy_i32: invalid host source or I32 destination");
    }
    CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(),
                               cudaMemcpyHostToDevice, stream));
}

void require_tensor_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                          const char* label) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    int i = 0;
    for (const std::int32_t dim : shape) {
        if (t.ne[i] != dim) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
        ++i;
    }
    for (; i < 4; ++i) {
        if (t.ne[i] != 1) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

void require_tensor_window(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                           const char* label) {
    if (cols <= 0) { throw std::invalid_argument(std::string(label) + " cols must be positive"); }
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    if (t.ne[0] != rows || t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

Tensor matrix_window(Tensor& t, std::int32_t cols) {
    if (cols <= 0) { throw std::invalid_argument("matrix_window cols must be positive"); }
    if (t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("matrix_window shape mismatch");
    }
    return t.slice(1, 0, cols);
}

class ScopedPositions {
public:
    ScopedPositions(const Tensor*& slot, const Tensor& positions) : slot_(slot) {
        slot_ = &positions;
    }

    ScopedPositions(const ScopedPositions&)            = delete;
    ScopedPositions& operator=(const ScopedPositions&) = delete;

    ~ScopedPositions() { slot_ = nullptr; }

private:
    const Tensor*& slot_;
};

class ScopedEnvelope {
public:
    ScopedEnvelope(const ops::CausalAttentionExecutionEnvelope*& slot,
                   const ops::CausalAttentionExecutionEnvelope& envelope)
        : slot_(slot) {
        slot_ = &envelope;
    }

    ScopedEnvelope(const ScopedEnvelope&)            = delete;
    ScopedEnvelope& operator=(const ScopedEnvelope&) = delete;

    ~ScopedEnvelope() { slot_ = nullptr; }

private:
    const ops::CausalAttentionExecutionEnvelope*& slot_;
};

template <class T>
class ScopedValue {
public:
    ScopedValue(T& slot, T value) : slot_(slot), previous_(slot) { slot_ = value; }

    ScopedValue(const ScopedValue&)            = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

    ~ScopedValue() { slot_ = previous_; }

private:
    T& slot_;
    T previous_;
};

} // namespace

void DFlashFeatureSink::begin(const Tensor& value) {
    const bool prefill = features.data != nullptr && positions.data != nullptr &&
                         batch_features == nullptr;
    const bool batch   = batch_features != nullptr && batch_lanes != nullptr &&
                       batch_valid_columns != nullptr && batch_width > 0 && batch_size > 0;
    if ((!prefill && !batch) || layers.empty()) {
        throw std::logic_error("DFlash feature sink is incomplete");
    }
    captured_mask = 0;
    active_tokens = batch ? batch_width * batch_size : value.ne[1];
    if (value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash batch feature source has an invalid width");
    }
}

void DFlashFeatureSink::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    const auto it = std::find(layers.begin(), layers.end(), layer);
    if (it == layers.end()) { return; }
    const std::size_t index = static_cast<std::size_t>(it - layers.begin());
    Tensor* destination     = batch_features != nullptr ? batch_features : &features;
    if (layers.size() > 32 || active_tokens <= 0 || value.dtype != DType::BF16 ||
        destination == nullptr ||
        value.ne[0] * static_cast<std::int32_t>(layers.size()) != destination->ne[0] ||
        value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash feature capture shape is invalid");
    }
    if (batch_features != nullptr) {
        Tensor source = value.view({value.ne[0], batch_width, batch_size});
        // Pending features hold the widest round family's columns per lane; a narrower round
        // writes its leading columns.
        Tensor target =
            batch_features->slice(0, static_cast<std::int32_t>(index) * value.ne[0], value.ne[0])
                .slice(1, 0, batch_width);
        ops::scatter_bf16_batch(source, *batch_lanes, *batch_valid_columns, target, stream);
        captured_mask |= 1U << index;
        return;
    }
    if (active_tokens > features.ne[1]) {
        throw std::logic_error("DFlash prefill feature capture exceeds its buffer");
    }
    const std::size_t element_bytes = dtype_size(DType::BF16);
    const std::size_t width_bytes   = static_cast<std::size_t>(value.ne[0]) * element_bytes;
    const std::size_t source_pitch  = static_cast<std::size_t>(value.nb[1]);
    const std::size_t target_pitch  = static_cast<std::size_t>(features.nb[1]);
    auto* target                    = static_cast<std::byte*>(features.data) + index * width_bytes;
    CUDA_CHECK(cudaMemcpy2DAsync(target, target_pitch, value.data, source_pitch, width_bytes,
                                 static_cast<std::size_t>(active_tokens), cudaMemcpyDeviceToDevice,
                                 stream));
    captured_mask |= 1U << index;
}

void DFlashFeatureSink::verify_captured() const {
    const std::uint32_t complete_mask = layers.size() == 32 ? ~0U : ((1U << layers.size()) - 1U);
    if (captured_mask != complete_mask) {
        throw std::logic_error("DFlash target call did not publish every feature layer");
    }
}

void DFlashFeatureSink::capture_positions(const Tensor& source, cudaStream_t stream) {
    verify_captured();
    if (batch_features != nullptr) {
        if (source.dtype != DType::I32 || source.ne[0] != batch_width ||
            source.ne[1] != batch_size) {
            throw std::logic_error("DFlash batch feature positions are invalid");
        }
        return;
    }
    stage_positions(source, stream);
}

void DFlashFeatureSink::stage_positions(const Tensor& source, cudaStream_t stream) {
    if (batch_features != nullptr) {
        throw std::logic_error("DFlash batch feature positions cannot be staged");
    }
    if (active_tokens <= 0 || source.dtype != DType::I32 || source.ne[0] != active_tokens ||
        positions.data == nullptr || active_tokens > positions.ne[0]) {
        throw std::logic_error("DFlash feature positions are invalid");
    }
    CUDA_CHECK(cudaMemcpyAsync(positions.data, source.data,
                               static_cast<std::size_t>(active_tokens) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));
}

void DFlashFeatureSink::consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint) {
    if (!consume_prefill || tokens != active_tokens) {
        throw std::logic_error("DFlash prefill feature consumer is unavailable");
    }
    Tensor feature_window  = features.slice(1, 0, tokens);
    Tensor position_window = positions.slice(0, 0, tokens);
    consume_prefill(feature_window, position_window, rewrite_checkpoint);
}

TextContext::TextContext(DeviceContext& ctx, const execution::Parameters& weights,
                         WorkspaceArena& work, qwen3_5::PagedKVCacheView kv,
                         LinearAttentionStatePool* state, qwen3_5::RoundState& io,
                         Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                         std::uint32_t text_kv_base, qwen3_5::PagedKVCacheView mtp_kv,
                         const qwen3_5::PagedKVCache* batch_text_kv,
                         const qwen3_5::PagedKVCache* batch_mtp_kv)
    : ctx_(ctx), parameters_(weights), config_(weights.model.config().text), work_(work), kv_(kv),
      mtp_kv_(mtp_kv), state_(state), io_(io), prefill_hidden_(prefill_hidden),
      prefill_chunk_(prefill_chunk), text_kv_base_(text_kv_base), batch_text_kv_(batch_text_kv),
      batch_mtp_kv_(batch_mtp_kv) {
    if (prefill_chunk_ == 0 ||
        prefill_chunk_ > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("TextContext effective prefill chunk must fit positive int32");
    }
    if (mtp_enabled() && !io_.mtp_decode && !io_.mtp) {
        throw std::invalid_argument("MTP TextContext requires MTP round state");
    }
    set_linear_state_slots(0, 0);
    embed_      = &parameters_.text.token_embedding;
    final_norm_ = &parameters_.text.final_norm;
    lm_head_    = &parameters_.text.output_head;
    mtp_        = parameters_.mtp ? &*parameters_.mtp : nullptr;
    if (mtp_enabled() && mtp_ == nullptr) {
        throw std::invalid_argument("MTP state requires selected MTP parameters");
    }
    if (parameters_.proposal) {
        const auto& p = *parameters_.proposal;
        set_proposal_head(
            &p.head, p.token_ids ? static_cast<const std::int32_t*>(p.token_ids->data) : nullptr,
            dimension(p.rows));
    }
}

TextContext::~TextContext() = default;

void TextContext::set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot) {
    const std::int32_t slots = state_ != nullptr ? state_->slot_count() : std::numeric_limits<std::int32_t>::max();
    if (source_slot < 0 || source_slot >= slots || destination_slot < 0 || destination_slot >= slots) {
        throw std::invalid_argument("TextContext Linear Attention slots are invalid");
    }
    linear_state_source_slot_      = source_slot;
    linear_state_destination_slot_ = destination_slot;
}

void TextContext::set_gdn_state_action(GdnStateAction action,
                                       const GdnReplayRecords* replay_records) {
    if ((action == GdnStateAction::RecordForReplay) != (replay_records != nullptr)) {
        throw std::invalid_argument("TextContext GDN state action has inconsistent records");
    }
    gdn_state_action_ = action;
    replay_records_   = replay_records;
}

void TextContext::mtp_forward_stem(const Tensor& ids, const Tensor& hidden,
                                   const Tensor* input_embeddings, Tensor& x, Tensor& ah) {
    cudaStream_t s     = ctx_.stream;
    const int T        = ids.ne[0] * ids.ne[1];
    Tensor flat_ids    = ids.view({T});
    Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), T});

    auto roots = workspace::mtp_stem(work_, config_, T, input_embeddings == nullptr);
    Tensor emb;
    if (input_embeddings != nullptr) {
        if (input_embeddings->dtype != DType::BF16 ||
            input_embeddings->ne[0] != dimension(config_.hidden_size) ||
            input_embeddings->numel() !=
                static_cast<std::int64_t>(dimension(config_.hidden_size)) * T ||
            !input_embeddings->is_contiguous() || input_embeddings->data == nullptr) {
            throw std::invalid_argument("MTP input embeddings shape mismatch");
        }
        emb = input_embeddings->view({dimension(config_.hidden_size), T});
    } else {
        emb = roots.embedding;
        embed_tokens(flat_ids, *embed_, emb, s);
    }

    Tensor e = roots.normalized_embedding;
    Tensor h = roots.normalized_hidden;
    ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, true, e, s);
    ops::rmsnorm(flat_hidden, mtp_->hidden_norm, config_.rms_norm_eps, true, h, s);

    Tensor fc_in = roots.packed_input;
    ops::mtp_pack_fc_input(e, h, fc_in, s);

    x = roots.residual;
    project(fc_in, mtp_->input_projection, x, work_, s);

    ah = roots.attention_hidden;
    ops::rmsnorm(x, mtp_->input_norm, config_.rms_norm_eps, true, ah, s);
}

void TextContext::mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto projection = workspace::mtp_attention_projection(work_, config_, T);
    Tensor q              = projection.query.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_attention_heads), T});
    Tensor k              = projection.key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads), T});
    Tensor gate           = projection.gate.view({dimension(config_.attention->head_dim),
                                                  dimension(config_.attention->num_attention_heads), T});
    Tensor v              = projection.value.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat         = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat      = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat         = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat         = v.view({dimension(config_.attention->key_width()), T});
    mtp_projection(ah, mtp_->projection, *config_.attention, q_flat, gate_flat, k_flat, v_flat,
                   work_, s);

    const auto results = workspace::mtp_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});
    ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
    ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_rope(rope_for_op, *config_.rope_parameters, qn, kn, ctx_.execution_view());

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T ||
            active_backend_kv_table_rows_ == nullptr || active_valid_columns_ == nullptr) {
            throw std::logic_error("MTP sequence batch binding is incomplete");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = positions.view({width, active_sequence_batch_});
        ops::causal_softmax_attention(
            q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
            *active_backend_kv_table_rows_,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_batch, ctx_.execution_view());
    } else {
        ops::causal_softmax_attention(
            qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_mtp_kv_->batch_layer_view(0), envelope, work_, a, ctx_.execution_view());
    }
    ops::sigmoid_mul(gate, a, s);

    const auto post = workspace::mtp_post_attention(work_, config_, T);
    Tensor o        = post.output;
    project(a.view({dimension(config_.attention->query_width()), T}), mtp_->output, o, work_, s);
    ops::residual_add(o, x, s);

    Tensor mh = post.post_mixer_hidden;
    ops::rmsnorm(x, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);

    {
        auto post_mixer_scope = work_.scope();
        ffn(mh, mtp_->ffn, x, {}, work_, ctx_.execution_view(), true);
    }

    Tensor flat_mtp_hidden = mtp_hidden.view({dimension(config_.hidden_size), T});
    ops::rmsnorm(x, mtp_->final_norm, config_.rms_norm_eps, true, flat_mtp_hidden, s);
}

void TextContext::mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden, const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    nvtx::ScopedRange forward_range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                                    static_cast<std::uint64_t>(ids.numel()));
    auto scratch_scope = work_.scope();
    Tensor x;
    Tensor ah;
    mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
    mtp_forward_tail(x, ah, positions, rope_positions, envelope, mtp_hidden);
}

void TextContext::mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden,
                                    const Tensor* input_embeddings, const Tensor& positions,
                                    const Tensor& rope_positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    bool final_chunk, Tensor* final_hidden, Tensor* logits,
                                    Tensor* draft_token) {
    if (!mtp_kv_.valid()) { throw std::runtime_error("MTP prefill is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP prefill chunk T must be in [1,prefill_chunk]");
    }
    nvtx::ScopedRange mtp_prefill_range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                                        static_cast<std::uint64_t>(T));
    require_tensor_shape(ids, DType::I32, {T}, "MTP prefill ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "MTP prefill hidden");
    require_tensor_shape(positions, DType::I32, {T}, "MTP prefill positions");
    if (rope_positions.dtype != DType::I32 || rope_positions.ne[0] != T ||
        (rope_positions.ne[1] != 1 && rope_positions.ne[1] != 3) || rope_positions.ne[2] != 1 ||
        rope_positions.ne[3] != 1 || !rope_positions.is_contiguous() ||
        rope_positions.data == nullptr) {
        throw std::invalid_argument("MTP prefill rope positions must be [T] or [T,3]");
    }
    if (final_chunk) {
        if (final_hidden == nullptr || logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP final prefill outputs are required");
        }
        require_tensor_shape(*final_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                             "MTP final prefill hidden");
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP final prefill logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP final prefill draft token");
    }

    cudaStream_t s     = ctx_.stream;
    auto scratch_scope = work_.scope();
    Tensor x_last;
    Tensor ah_last;
    if (final_chunk) {
        x_last  = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        ah_last = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
    }

    {
        auto bulk_scope = work_.scope();
        Tensor x;
        Tensor ah;
        mtp_forward_stem(ids, hidden, input_embeddings, x, ah);

        Tensor k_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        Tensor v_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        mtp_kv_projection(ah, mtp_->projection, *config_.attention, k_flat, v_flat, work_, s);
        Tensor k = k_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor v = v_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor kn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_key_value_heads), T});
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
        text_rope(rope_positions, *config_.rope_parameters, kn, ctx_.execution_view());
        ops::kv_cache_append(kn, v, positions, mtp_kv_.layer_view(0), s);

        if (final_chunk) {
            const std::size_t column_bytes =
                static_cast<std::size_t>(dimension(config_.hidden_size)) * dtype_size(DType::BF16);
            const auto* x_src = static_cast<const unsigned char*>(x.data) +
                                static_cast<std::size_t>(T - 1) * column_bytes;
            const auto* ah_src = static_cast<const unsigned char*>(ah.data) +
                                 static_cast<std::size_t>(T - 1) * column_bytes;
            CUDA_CHECK(
                cudaMemcpyAsync(x_last.data, x_src, column_bytes, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(
                cudaMemcpyAsync(ah_last.data, ah_src, column_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }

    if (final_chunk) {
        Tensor q_flat = work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        Tensor gate_flat =
            work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        mtp_query_gate_projection(ah_last, mtp_->projection, *config_.attention, q_flat, gate_flat,
                                  work_, s);
        Tensor q    = q_flat.view({dimension(config_.attention->head_dim),
                                   dimension(config_.attention->num_attention_heads), 1});
        Tensor gate = gate_flat.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        Tensor qn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
        Tensor last_position = positions.slice(0, T - 1, 1);
        Tensor last_rope_position;
        if (rope_positions.ne[1] == 1) {
            last_rope_position = rope_positions.slice(0, T - 1, 1);
        } else {
            last_rope_position = work_.alloc(DType::I32, {1, 3});
            for (int axis = 0; axis < 3; ++axis) {
                const auto* src = static_cast<const std::int32_t*>(rope_positions.data) +
                                  static_cast<std::size_t>(axis) * T + (T - 1);
                auto* dst = static_cast<std::int32_t*>(last_rope_position.data) + axis;
                CUDA_CHECK(
                    cudaMemcpyAsync(dst, src, sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
            }
        }
        text_rope(last_rope_position, *config_.rope_parameters, qn, ctx_.execution_view());

        Tensor a = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), 1});
        ops::causal_softmax_attention_cached(
            qn, last_position,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            mtp_kv_.layer_view(0), envelope, work_, a, ctx_.execution_view());
        ops::sigmoid_mul(gate, a, s);

        Tensor o = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        project(a.view({dimension(config_.attention->query_width()), 1}), mtp_->output, o, work_,
                s);
        ops::residual_add(o, x_last, s);

        Tensor mh = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        ops::rmsnorm(x_last, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);
        {
            auto post_mixer_scope = work_.scope();
            ffn(mh, mtp_->ffn, x_last, {}, work_, ctx_.execution_view(), true);
        }
        ops::rmsnorm(x_last, mtp_->final_norm, config_.rms_norm_eps, true, *final_hidden, s);
        proposal_argmax(*final_hidden, *logits, *draft_token);
    }
}

void TextContext::proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens) {
    auto proposal_scope = work_.scope();
    const int T         = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "proposal hidden");
    require_tensor_shape(proposal_tokens, DType::I32, {T}, "proposal tokens");
    require_tensor_window(logits, DType::BF16, dimension(config_.vocab_size), T, "proposal logits");
    nvtx::ScopedRange proposal_range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                                     static_cast<std::uint64_t>(T));
    if (proposal_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {proposal_head_n_, T});
        project(hidden, *proposal_head_, proposal_logits, work_, ctx_.stream);
        ops::argmax(proposal_logits, proposal_tokens,
                    proposal_head_ids_
                        ? proposal_head_n_
                        : dimension(parameters_.model.resources().public_token_count),
                    ctx_.stream);
        if (io_.draft_context_rows.data != nullptr) {
            // --draft-context-rows: the ids the requests' own text holds and the subset lacks,
            // scored from the full Text head, compete with the subset's argmax.
            auto rows_scope       = work_.scope();
            const Tensor& row_ids = io_.draft_context_rows;
            Tensor row_scores     = work_.alloc(DType::FP32, {row_ids.ne[0], T});
            const Tensor head_input =
                rotated_input(hidden, lm_head_->hadamard_signs, work_, ctx_.stream);
            ops::linear_rows(head_input, lm_head_->weight, row_ids, row_scores, ctx_.stream);
            const Tensor id_map(const_cast<std::int32_t*>(proposal_head_ids_), DType::I32,
                                {proposal_head_n_});
            ops::merge_row_argmax(proposal_logits, proposal_head_ids_ ? &id_map : nullptr,
                                  row_scores, row_ids, proposal_tokens, ctx_.stream);
        } else if (proposal_head_ids_ != nullptr) {
            ops::proposal_remap_token_ids(proposal_tokens, proposal_head_ids_, proposal_head_n_,
                                          ctx_.stream);
        }
    } else {
        Tensor output_logits = matrix_window(logits, T);
        project(hidden, mtp_->output_head, output_logits, work_, ctx_.stream);
        ops::argmax(output_logits, proposal_tokens,
                    dimension(parameters_.model.resources().public_token_count), ctx_.stream);
    }
}

void TextContext::mtp_forward_batch(const Tensor& ids, const Tensor& hidden,
                                    const Tensor& positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    Tensor& mtp_hidden, int logits_column, Tensor* logits,
                                    Tensor* draft_token, const Tensor* explicit_rope_positions,
                                    const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP batch T must be in [1,prefill_chunk]");
    }
    require_tensor_shape(ids, DType::I32, {T}, "MTP ids");
    require_tensor_shape(positions, DType::I32, {T}, "MTP positions");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T}, "MTP hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "MTP output hidden");
    if (logits_column >= T) { throw std::invalid_argument("MTP logits column out of range"); }
    if (logits_column >= 0) {
        if (logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP logits and draft_token outputs are required");
        }
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP draft token");
    }

    auto position_scope = work_.scope();
    Tensor generated_rope_positions;
    const Tensor* rope_positions = explicit_rope_positions;
    if (rope_positions == nullptr) {
        generated_rope_positions = work_.alloc(DType::I32, {T});
        ops::offset_i32_positions(positions, io_.rope_delta, generated_rope_positions, ctx_.stream);
        rope_positions = &generated_rope_positions;
    } else if (rope_positions->dtype != DType::I32 || rope_positions->ne[0] != T ||
               (rope_positions->ne[1] != 1 && rope_positions->ne[1] != 3) ||
               rope_positions->ne[2] != 1 || rope_positions->ne[3] != 1 ||
               !rope_positions->is_contiguous() || rope_positions->data == nullptr) {
        throw std::invalid_argument("MTP explicit rope positions must be [T] or [T,3]");
    }
    mtp_forward_core(ids, hidden, positions, *rope_positions, envelope, mtp_hidden,
                     input_embeddings);

    if (logits_column >= 0) {
        auto logits_scope = work_.scope();
        Tensor col        = mtp_hidden.slice(1, logits_column, 1);
        proposal_argmax(col, *logits, *draft_token);
    }
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                                      const Tensor& position,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    require_tensor_shape(token, DType::I32, {1}, "MTP AR token");
    require_tensor_shape(position, DType::I32, {1}, "MTP AR position");
    require_tensor_shape(previous_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                         "MTP AR previous hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                         "MTP AR output hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), 1}, "MTP AR logits");
    require_tensor_shape(draft_token, DType::I32, {1}, "MTP AR draft token");

    auto position_scope  = work_.scope();
    Tensor rope_position = work_.alloc(DType::I32, {1});
    ops::offset_i32_positions(position, io_.rope_delta, rope_position, ctx_.stream);
    mtp_forward_core(token, previous_hidden, position, rope_position, envelope, mtp_hidden,
                     nullptr);
    auto logits_scope = work_.scope();
    proposal_argmax(mtp_hidden, logits, draft_token);
}

void TextContext::ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                                        const Tensor& rope_positions, const Tensor& kv_table_rows,
                                        const Tensor& linear_state_source_slots,
                                        const Tensor& linear_state_destination_slots,
                                        ops::CausalAttentionExecutionEnvelope envelope,
                                        Tensor& hidden, Tensor& logits) {
    const std::int32_t batch = ids.ne[0];
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("ordinary decode batch size must be in [1,8]");
    }
    require_tensor_shape(ids, DType::I32, {batch}, "ordinary decode ids");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "ordinary decode cache positions");
    require_tensor_shape(rope_positions, DType::I32, {batch}, "ordinary decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "ordinary decode KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention source slots");
    require_tensor_shape(linear_state_destination_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention destination slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "ordinary decode hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "ordinary decode logits");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> source_binding(active_linear_state_source_slots_,
                                                  &linear_state_source_slots);
        ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                       &linear_state_destination_slots);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
        embed_tokens(ids, *embed_, x, stream);
        glimmer_embedding_norm(x, stream);
        NullTap tap;
        run_layers(x, Phase::Verify, tap);
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, !config_.glimmer && !config_.minicpm5, hidden, stream);
        project_logits(hidden, *lm_head_, config_, logits, work_, stream);
        if (tripwire_ != nullptr) {
            tripwire_->probe(hidden, tripwire_site(TripwireProbe::FinalHidden), stream);
            tripwire_->probe(logits, tripwire_site(TripwireProbe::FinalLogits), stream);
        }
    }
    work_.reset();
}

template <class Tap>
void TextContext::target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           const Tensor& linear_state_source_slots,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                           Tap& tap) {
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kDFlashDecodeMaximumWidth) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("target verify batch shape is outside the supported domain");
    }
    const std::int32_t columns = width * batch;
    require_tensor_shape(ids, DType::I32, {width, batch}, "target verify batch ids");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "target verify batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "target verify batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "target verify batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "target verify batch KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "target verify batch Linear Attention slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "target verify batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), width, batch},
                         "target verify batch logits");
    require_tensor_shape(target_tokens, DType::I32, {width, batch}, "target verify batch tokens");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_source_slots_,
                                                 &linear_state_source_slots);
        ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);

        Tensor x        = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
        Tensor flat_ids = ids.view({columns});
        embed_tokens(flat_ids, *embed_, x, stream);
        glimmer_embedding_norm(x, stream);
        if constexpr (Tap::enabled) { tap.begin(x); }
        run_layers(x, Phase::Verify, tap);
        if constexpr (requires { tap.capture_positions(cache_positions, stream); }) {
            tap.capture_positions(cache_positions, stream);
        }
        Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), columns});
        Tensor flat_logits = logits.view({dimension(config_.vocab_size), columns});
        Tensor flat_tokens = target_tokens.view({columns});
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, !config_.glimmer && !config_.minicpm5, flat_hidden, stream);
        if (decode_columns(lookup_verification_, batch, width)) {
            for (int j = 0; j < width; ++j) {
                Tensor output = flat_logits.slice(1, j, 1);
                project_logits(flat_hidden.slice(1, j, 1), *lm_head_, config_, output, work_,
                               stream);
            }
        } else {
            project_logits(flat_hidden, *lm_head_, config_, flat_logits, work_, stream);
        }
        if (tripwire_ != nullptr) {
            tripwire_->probe(flat_hidden, tripwire_site(TripwireProbe::FinalHidden), stream);
            tripwire_->probe(flat_logits, tripwire_site(TripwireProbe::FinalLogits), stream);
        }
        ops::argmax(flat_logits, flat_tokens,
                    dimension(parameters_.model.resources().public_token_count), stream);
    }
    work_.reset();
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens) {
    NullTap tap;
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, envelope, hidden, logits, target_tokens,
                             tap);
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                      DFlashFeatureSink& sink) {
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, envelope, hidden, logits, target_tokens,
                             sink);
}

void TextContext::mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                           const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& mtp_hidden) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kMtpDecodeMaximumDrafts + 1) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("MTP decode batch shape is outside the supported domain");
    }
    require_tensor_shape(ids, DType::I32, {width, batch}, "MTP decode batch ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "MTP decode batch target hidden");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "MTP decode batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "MTP decode batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "MTP decode batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "MTP decode batch KV rows");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "MTP decode batch hidden");

    ScopedValue<const Tensor*> backend_binding(active_backend_kv_table_rows_, &kv_table_rows);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    mtp_forward_core(ids, hidden, cache_positions, rope_positions, envelope, mtp_hidden, nullptr);
}

void TextContext::mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens) {
    const std::int32_t batch = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "MTP proposal batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "MTP proposal batch logits");
    require_tensor_shape(draft_tokens, DType::I32, {batch}, "MTP proposal batch tokens");
    proposal_argmax(hidden, logits, draft_tokens);
}

const LoraBlock* TextContext::lora_block() const {
    // The scout's int4 layers rank prompt tokens for lossy prefill only; they run unadapted.
    // A device selection (a decode round's ingress) is not visible here: any() is then true and
    // each site applies when some loaded adapter adapts it (LoraSite::applies).
    if (parameters_.lora == nullptr || !lora_.any() || !scout_layers_.empty()) { return nullptr; }
    return &parameters_.lora->layers.at(lora_layer_);
}

ops::LoraColumns TextContext::lora_columns(std::int32_t columns) const {
    ops::LoraColumns out = lora_;
    if (out.rows <= 0 || columns % out.rows != 0) {
        throw std::logic_error("the LoRA selection does not match the pass's columns");
    }
    out.width = columns / out.rows;
    return out;
}

TextContext::AttentionInputs TextContext::attention_inputs(const BlockParameters& w, Tensor& x,
                                                          bool prefill, int layer) {
    const auto& p  = std::get<AttentionParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto projection        = workspace::text_attention_projection(work_, config_, T);
    if (config_.glimmer && glimmer_hidden_.data == nullptr) {
        throw std::logic_error("Glimmer attention inputs run inside a layer loop (GlimmerLoop)");
    }
    Tensor h                     = config_.glimmer ? glimmer_hidden_.view({x.ne[0], T}) : projection.hidden;
    const Tensor& input_signs    = projection_signs(p.projection);
    const InputBasis input_basis = rotated(input_signs) ? InputBasis::Rotated : InputBasis::Primal;
    if (config_.glimmer && glimmer_hidden_normed_) {
        glimmer_hidden_normed_ = false; // the previous FFN's post-norm wrote this layer's input norm
    } else if (input_basis == InputBasis::Rotated) {
        ops::rmsnorm_hadamard(x, w.input_norm, config_.rms_norm_eps, !config_.minicpm5, input_signs, h, s);
    } else {
        ops::rmsnorm(x, w.input_norm, config_.rms_norm_eps, !config_.minicpm5, h, s);
    }

    Tensor q         = projection.query.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads), T});
    Tensor gate      = projection.gate.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), T});
    Tensor k         = projection.key.view({dimension(config_.attention->head_dim),
                                            dimension(config_.attention->num_key_value_heads), T});
    Tensor v         = projection.value.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat    = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat    = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat    = v.view({dimension(config_.attention->key_width()), T});
    attention_projection(h, p, q_flat, gate_flat, k_flat, v_flat, work_, s, input_basis, prefill);
    if (const LoraBlock* lora = lora_block()) {
        std::array<Tensor, 4> outputs{q_flat, gate_flat, k_flat, v_flat};
        apply_lora_site(lora->attention_input, h, outputs, lora_columns(T), work_, s);
    }

    const auto results = workspace::text_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    if (config_.minicpm5) {
        // MiniCPM5 has no QK norm: rotate the raw projections in place (HF applies RoPE to q/k
        // directly); the gated-attention epilogue runs in attention_output as for Qwen3.5.
        text_rope(rope_for_op, *config_.rope_parameters, q, k, ctx_.execution_view());
        return {.gate = gate, .value = v, .query = q, .key = k, .attention = results.attention};
    }
    if (config_.glimmer) {
        // Weightless query/key norms; the query's 3.87 is in attention_scale(). Only sliding layers rotate,
        // the whole head, at the text positions (one plane of T, media tokens included).
        if (layer < 0) { throw std::logic_error("Glimmer attention inputs need their layer"); }
        const Tensor positions = rope_for_op.view({T});
        const bool rotate      = config_.glimmer->sliding.at(static_cast<std::size_t>(layer));
        ops::qk_rms_normalize_rope(q, k, rotate ? &positions : nullptr, config_.glimmer->rope_theta,
                                   config_.rms_norm_eps, qn, kn, s);
        return {.gate = gate, .value = v, .query = qn, .key = kn, .attention = results.attention,
                .output = results.output};
    }
    ops::rmsnorm(q, p.query_norm, config_.rms_norm_eps, true, qn, s);
    ops::rmsnorm(k, p.key_norm, config_.rms_norm_eps, true, kn, s);
    text_rope(rope_for_op, *config_.rope_parameters, qn, kn, ctx_.execution_view());
    return {.gate = gate, .value = v, .query = qn, .key = kn, .attention = results.attention};
}

void TextContext::attn_mix(const BlockParameters& w, Tensor& x, int fidx, Phase ph) {
    const int T                  = x.ne[1];
    const AttentionInputs inputs = attention_inputs(w, x, ph == Phase::Prefill, fidx);
    Tensor a = inputs.attention.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), T});
    const auto& projection = std::get<AttentionParameters>(w.mixer).output;
    const Tensor* gate = rotated(projection.hadamard_signs) ? nullptr : &inputs.gate;
    const bool gated = attention_core(fidx, inputs.query, inputs.key, inputs.value, a, gate);
    attention_output(w, gated ? Tensor{} : inputs.gate, a, x, ph, inputs.output);
}

bool TextContext::attention_core(int fidx, Tensor qn, Tensor kn, Tensor v, Tensor a,
                                 const Tensor* gate) {
    const int T = qn.ne[2];
    if (active_causal_attention_envelope_ == nullptr) {
        throw std::logic_error("Text GQA execution envelope is not set");
    }
    const auto layer = static_cast<std::uint32_t>(fidx);
    if (parameters_.value_mean_capture != nullptr) {
        parameters_.value_mean_capture->add(layer, v, ctx_.stream);
    }
    // KV value centring (execution/value_centring.h): the cache stores H (v - mu), and the
    // output is mapped back by H and + mu. Every attention route reads the new tokens' values from
    // what it stored, so its output is the attention of the stored values.
    const ValueCentring* centring = parameters_.value_centring.get();
    const bool centred            = centring != nullptr && centring->centres(layer);
    if (centred) { centre_values(*centring, layer, v, ctx_.stream); }
    // Centring must be undone before gating.
    const bool gated = attention_core_cached(fidx, qn, kn, v, a, T, centred ? nullptr : gate);
    if (centred) { restore_output(*centring, layer, a, ctx_.stream); }
    return gated;
}

bool TextContext::attention_core_cached(int fidx, Tensor qn, Tensor kn, Tensor v, Tensor a,
                                        int T, const Tensor* gate) {
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("Text sequence batch binding does not match aggregate columns");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = cache_positions.view({width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        const ops::CausalAttentionTree tree{active_tree_masks_ != nullptr ? *active_tree_masks_
                                                                          : Tensor{}};
        const auto cache = batch_text_kv_->batch_layer_view(fidx);
#if defined(NINFER_SM70)
        if (lookup_verification_ && width > 4) {
            // Above 64 query rows the grouped plan splits the CTA budget over
            // multiple tiles and changes the KV partition. Full lookup windows
            // have no padding, so process at most four consecutive queries at once.
            for (int j = 0; j < width; j += 4) {
                const int n   = std::min(4, width - j);
                auto out      = a.slice(2, j, n);
                auto envelope = *active_causal_attention_envelope_;
                if (envelope.max_visible_keys - envelope.min_visible_keys + 1 ==
                    static_cast<unsigned>(width)) {
                    envelope.min_visible_keys += j;
                    envelope.max_visible_keys = envelope.min_visible_keys + n - 1;
                }
                ops::causal_softmax_attention(
                    qn.slice(2, j, n), kn.slice(2, j, n), v.slice(2, j, n),
                    position_batch.slice(0, j, n).view({n}), Tensor{}, kv_table_rows,
                    {dimension(config_.attention->head_dim),
                     dimension(config_.attention->num_attention_heads),
                     dimension(config_.attention->num_key_value_heads)},
                    attention_scale(), ops::CausalAttentionWindow{attention_window(fidx)}, cache,
                    envelope, work_, out, ctx_.execution_view());
            }
            return false;
        }
#endif
        if (kCardProfile.gated_attention_decode && gate && T == 1 &&
            active_tree_masks_ == nullptr && attention_window(fidx) == 0 &&
            q_batch.ne[0] == 128 && q_batch.ne[1] == 32 && k_batch.ne[1] == 2 &&
            cache.storage == KvCacheStorage::Int8KeyInt4Value &&
            active_causal_attention_envelope_->max_visible_keys <= 8192) {
            ops::gated_attention_decode(q_batch, k_batch, v_batch, *gate, position_batch, valid,
                                        kv_table_rows, attention_scale(), cache,
                                        *active_causal_attention_envelope_, work_, a_batch,
                                        ctx_.execution_view());
            return true;
        }
        ops::causal_softmax_attention(
            q_batch, k_batch, v_batch, position_batch, valid, kv_table_rows,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            attention_scale(), ops::CausalAttentionWindow{attention_window(fidx)}, tree,
            cache, *active_causal_attention_envelope_, work_,
            a_batch, ctx_.execution_view());
    } else {
        if (active_tree_masks_ != nullptr) {
            throw std::logic_error("tree verification needs a sequence batch binding");
        }
        ops::causal_softmax_attention(
            qn, kn, v, cache_positions, Tensor{}, kv_table_rows,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            attention_scale(), ops::CausalAttentionWindow{attention_window(fidx)},
            batch_text_kv_->batch_layer_view(fidx), *active_causal_attention_envelope_, work_, a,
            ctx_.execution_view());
    }
    return false;
}

void TextContext::attention_output(const BlockParameters& w, Tensor gate, Tensor a, Tensor& x,
                                   Phase ph, Tensor output) {
    const auto& p  = std::get<AttentionParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    Tensor gated   = a.view({dimension(config_.attention->query_width()), T});
    if (config_.glimmer) {
        // Gate, project, then the attention-output norm joins the residual (no rotation).
        if (output.data == nullptr || output.ne[0] != x.ne[0] || output.ne[1] != T) {
            throw std::logic_error("Glimmer attention output needs its projection root");
        }
        if (gate.data) { ops::sigmoid_mul(gate, a, s); }
        {
            auto scope = work_.scope();
            ops::linear(gated, p.output.weight, output,
                        ph == Phase::Prefill ? ops::prefill_phase_policy(p.output.policy) : p.output.policy,
                        work_, s);
        }
        // An adapter updates the projection, so it goes in before the post-norm.
        if (const LoraBlock* lora = lora_block()) {
            std::array<Tensor, 1> projected{output};
            apply_lora_site(lora->mixer_output, gated, projected, lora_columns(T), work_, s);
        }
        // The post-norm joins the residual and writes the FFN's pre-norm in the same pass.
        Tensor h = glimmer_hidden_.view({x.ne[0], T});
        ops::rmsnorm_residual_add_rmsnorm(output, w.attention_output_norm, config_.glimmer->post_norm_eps, x,
                                          w.post_attention_norm, config_.rms_norm_eps, h, s);
        return;
    }
    if (rotated(p.output.hadamard_signs)) {
        ops::sigmoid_mul_hadamard(gate, a, p.output.hadamard_signs, gated, s);
        project_add(gated, p.output, x, work_, s, InputBasis::Rotated, ph == Phase::Prefill);
    } else {
        if (gate.data) { ops::sigmoid_mul(gate, a, s); }
        project_add(gated, p.output, x, work_, s, InputBasis::Primal, ph == Phase::Prefill);
    }
    if (const LoraBlock* lora = lora_block()) {
        std::array<Tensor, 1> residual{x};
        apply_lora_site(lora->mixer_output, gated, residual, lora_columns(T), work_, s);
    }
}

void TextContext::gdn_mix(const BlockParameters& w, Tensor& x, int gidx, Phase ph) {
    if (ph != Phase::Verify) {
        GdnColumns columns = gdn_columns(w, x, ph);
        gdn_sequence(std::get<GdnParameters>(w.mixer), gidx, columns);
        gdn_output(w, columns.output, columns.gate, x, gidx, ph);
        return;
    }
    const auto& p  = std::get<GdnParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto control = workspace::gdn_control(work_, config_, T);
    Tensor h           = control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    const InputBasis projection_basis = gdn_norm_control(x, w.input_norm, config_.rms_norm_eps, p,
                                                         h, g, beta, work_, ctx_.execution_view());

    const auto projection = workspace::gdn_projection(work_, config_, T);
    Tensor z  = projection.output_gate.view({dimension(config_.gdn->linear_value_head_dim),
                                             dimension(config_.gdn->linear_num_value_heads), T});
    Tensor qc = projection.query;
    Tensor kc = projection.key;
    Tensor vc = projection.value;
    if (active_sequence_batch_ == 0 || active_linear_state_source_slots_ == nullptr) {
        throw std::logic_error(
            "Verify GDN requires an explicit sequence batch and state slots");
    }
    const std::int32_t width = active_sequence_width_;
    if (width <= 0 || width * active_sequence_batch_ != T) {
        throw std::logic_error("GDN sequence batch binding does not match aggregate columns");
    }
    if (gdn_state_action_ == GdnStateAction::UpdateInPlace && width != 1) {
        throw std::logic_error("In-place batched GDN update requires width one");
    }
    Tensor projection_input =
        h.view({dimension(config_.hidden_size), width, active_sequence_batch_});
    Tensor query_output =
        qc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
    Tensor key_output =
        kc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
    Tensor value_output =
        vc.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
    Tensor gate_output =
        z.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
    const GdnStateRef gdn_pool = gdn_state(static_cast<std::uint32_t>(gidx));
    Tensor conv_states         = gdn_pool.pool->layer_view(gdn_pool.local).conv;
    const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
    if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
        if (replay_records_ == nullptr) {
            throw std::logic_error("Replay-record GDN has no record storage");
        }
        GdnReplayRecordLayer records = replay_layer(static_cast<std::uint32_t>(gidx), active_sequence_batch_);
        gdn_projection_record(projection_input, p, *config_.gdn, conv_states, valid,
                              *active_linear_state_source_slots_, records.conv, query_output,
                              key_output, value_output, gate_output, work_, s,
                              projection_basis);
    } else {
        gdn_projection_snapshot(
            projection_input, p, *config_.gdn, conv_states, valid,
            *active_linear_state_source_slots_, *active_linear_state_destination_slots_,
            query_output, key_output, value_output, gate_output, work_, s, projection_basis);
    }
    Tensor q_recurrent = qc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});
    Tensor k_recurrent = kc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});

    Tensor vv = vc.view({dimension(config_.gdn->linear_value_head_dim),
                         dimension(config_.gdn->linear_num_value_heads), T});
    Tensor o  = workspace::gdn_recurrent_output(work_, config_, T)
                   .view({dimension(config_.gdn->linear_value_head_dim),
                          dimension(config_.gdn->linear_num_value_heads), T});
    const GdnStateRef recurrent_pool = gdn_state(static_cast<std::uint32_t>(gidx));
    Tensor recurrent_states  = recurrent_pool.pool->layer_view(recurrent_pool.local).recurrent;
    Tensor q_batch           = q_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                 dimension(config_.gdn->linear_num_key_heads), width,
                                                 active_sequence_batch_});
    Tensor k_batch           = k_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                 dimension(config_.gdn->linear_num_key_heads), width,
                                                 active_sequence_batch_});
    Tensor v_batch           = vv.view({dimension(config_.gdn->linear_value_head_dim),
                                        dimension(config_.gdn->linear_num_value_heads), width,
                                        active_sequence_batch_});
    Tensor g_batch =
        g.view({dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
    Tensor beta_batch = beta.view(
        {dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
    Tensor out_batch =
        o.view({dimension(config_.gdn->linear_value_head_dim),
                dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
    if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
        GdnReplayRecordLayer records = replay_layer(static_cast<std::uint32_t>(gidx), active_sequence_batch_);
        ops::gated_delta_net_replay_record(
            q_batch, k_batch, v_batch, g_batch, beta_batch,
            static_cast<float>(
                1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
            recurrent_states, valid, *active_linear_state_source_slots_, records.key,
            records.value, records.gate, out_batch, s);
    } else {
        ops::gated_delta_net_batch_update(
            q_batch, k_batch, v_batch, g_batch, beta_batch,
            static_cast<float>(
                1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
            /*normalize_qk=*/true, recurrent_states, *active_linear_state_source_slots_,
            *active_linear_state_destination_slots_, out_batch, s);
    }
    gdn_output(w, o, z, x, gidx, ph);
}

TextContext::GdnColumns TextContext::gdn_columns(const BlockParameters& w, const Tensor& x,
                                                  Phase ph) {
    const auto& p  = std::get<GdnParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto control = workspace::gdn_control(work_, config_, T);
    Tensor h           = control.hidden;
    GdnColumns out;
    out.g    = control.g;
    out.beta = control.beta;
    const InputBasis projection_basis = gdn_norm_control(
        x, w.input_norm, config_.rms_norm_eps, p, h, out.g, out.beta, work_, ctx_.execution_view());

    const auto projection = workspace::gdn_projection(work_, config_, T);
    out.gate  = projection.output_gate.view({dimension(config_.gdn->linear_value_head_dim),
                                             dimension(config_.gdn->linear_num_value_heads), T});
    out.query = projection.query;
    out.key   = projection.key;
    out.value = projection.value;
    out.qkv   = workspace::gdn_prefill_conv(work_, config_, T);
    Tensor z_flat = out.gate.view({dimension(config_.gdn->value_width()), T});
    gdn_projection(h, p, out.qkv, z_flat, work_, s, projection_basis, ph == Phase::Prefill);
    out.output = workspace::gdn_recurrent_output(work_, config_, T)
                     .view({dimension(config_.gdn->linear_value_head_dim),
                            dimension(config_.gdn->linear_num_value_heads), T});
    return out;
}

TextContext::GdnColumns TextContext::GdnColumns::slice(std::int32_t first,
                                                       std::int32_t count) const {
    return {.g      = g.slice(1, first, count),
            .beta   = beta.slice(1, first, count),
            .qkv    = qkv.slice(1, first, count),
            .query  = query.slice(1, first, count),
            .key    = key.slice(1, first, count),
            .value  = value.slice(1, first, count),
            .gate   = gate.slice(2, first, count),
            .output = output.slice(2, first, count)};
}

void TextContext::gdn_sequence(const GdnParameters& p, int gidx, GdnColumns& columns) {
    cudaStream_t s = ctx_.stream;
    const int T    = columns.qkv.ne[1];
    Tensor& qkv    = columns.qkv;
    Tensor& qc     = columns.query;
    Tensor& kc     = columns.key;
    Tensor& vc     = columns.value;
    Tensor& g      = columns.g;
    Tensor& beta   = columns.beta;
    Tensor& o      = columns.output;
    const GdnStateRef gdn_pool = gdn_state(static_cast<std::uint32_t>(gidx));
    Tensor conv_state_in       = gdn_pool.pool->conv_slot(gdn_pool.local, linear_state_source_slot_);
    Tensor conv_state_out =
        gdn_pool.pool->conv_slot(gdn_pool.local, linear_state_destination_slot_);
    if (active_state_cut_count_ > 0) {
        // A checkpoint inside the chunk (set_prefill_state_split): the columns run in pieces
        // at every cut, the piece ending at the checkpoint into its slot and the others into
        // the destination, each starting from the state the previous one left.
        Tensor conv_state_at =
            gdn_pool.pool->conv_slot(gdn_pool.local, prefill_state_split_slot_);
        for_each_state_piece(T, [&](std::int32_t first, std::int32_t count, bool from_split,
                                    bool into_split, bool from_source) {
            const Tensor& in = from_source ? conv_state_in
                               : from_split ? conv_state_at
                                            : conv_state_out;
            Tensor& out      = into_split ? conv_state_at : conv_state_out;
            Tensor x_part = qkv.slice(1, first, count), q_part = qc.slice(1, first, count),
                   k_part = kc.slice(1, first, count), v_part = vc.slice(1, first, count);
            ops::causal_conv1d_silu_split(x_part, p.convolution, in, out, q_part, k_part,
                                          v_part, s);
        });
    } else {
        ops::causal_conv1d_silu_split(qkv, p.convolution, conv_state_in, conv_state_out, qc,
                                      kc, vc, s);
    }

    Tensor q_recurrent = qc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});
    Tensor k_recurrent = kc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});
    Tensor vv = vc.view({dimension(config_.gdn->linear_value_head_dim),
                         dimension(config_.gdn->linear_num_value_heads), T});
    const GdnStateRef recurrent_pool = gdn_state(static_cast<std::uint32_t>(gidx));
    Tensor recurrent_state_in =
        recurrent_pool.pool->recurrent_slot(recurrent_pool.local, linear_state_source_slot_);
    Tensor recurrent_state_out = recurrent_pool.pool->recurrent_slot(
        recurrent_pool.local, linear_state_destination_slot_);
    const float scale = static_cast<float>(
        1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim)));
    if (active_state_cut_count_ > 0) {
        // In the convolution's pieces (above).
        Tensor recurrent_state_at =
            recurrent_pool.pool->recurrent_slot(recurrent_pool.local, prefill_state_split_slot_);
        for_each_state_piece(T, [&](std::int32_t first, std::int32_t count, bool from_split,
                                    bool into_split, bool from_source) {
            const Tensor& in = from_source ? recurrent_state_in
                               : from_split ? recurrent_state_at
                                            : recurrent_state_out;
            Tensor& out      = into_split ? recurrent_state_at : recurrent_state_out;
            Tensor out_part  = o.slice(2, first, count);
            ops::gated_delta_net(q_recurrent.slice(2, first, count),
                                 k_recurrent.slice(2, first, count), vv.slice(2, first, count),
                                 g.slice(1, first, count), beta.slice(1, first, count), scale,
                                 /*normalize_qk=*/true, work_, in, out, out_part,
                                 ctx_.execution_view());
        });
    } else {
        ops::gated_delta_net(q_recurrent, k_recurrent, vv, g, beta, scale,
                             /*normalize_qk=*/true, work_, recurrent_state_in,
                             recurrent_state_out, o, ctx_.execution_view());
    }
}

void TextContext::gdn_output(const BlockParameters& w, Tensor o, Tensor z, Tensor& x, int gidx,
                             Phase ph) {
    const auto& p  = std::get<GdnParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    // The new state is not read here, so the layer's output (computed from it) stands in for it:
    // a NaN or an FP16 overflow in the state reaches `o` in the same step.
    if (tripwire_ != nullptr && tripwire_probes_gdn_layer(static_cast<std::uint32_t>(gidx))) {
        tripwire_->probe(o, tripwire_site(TripwireProbe::GdnOutput, static_cast<std::uint32_t>(gidx)),
                         s);
    }

    Tensor on = workspace::gdn_normalized_output(work_, config_, T)
                    .view({dimension(config_.gdn->linear_value_head_dim),
                           dimension(config_.gdn->linear_num_value_heads), T});
    Tensor normalized = on.view({dimension(config_.gdn->value_width()), T});
    if (rotated(p.output.hadamard_signs)) {
        ops::gated_rmsnorm_hadamard(o, p.norm, z, config_.rms_norm_eps, p.output.hadamard_signs,
                                    normalized, s);
        project_add(normalized, p.output, x, work_, s, InputBasis::Rotated, ph == Phase::Prefill);
    } else {
        ops::gated_rmsnorm(o, p.norm, z, config_.rms_norm_eps, on, ctx_.execution_view());
        project_add(normalized, p.output, x, work_, s, InputBasis::Primal, ph == Phase::Prefill);
    }
    if (const LoraBlock* lora = lora_block()) {
        std::array<Tensor, 1> residual{x};
        apply_lora_site(lora->mixer_output, normalized, residual, lora_columns(T), work_, s);
    }
}

ops::SparseMoeHints TextContext::next_projection_hints(int layer) const {
    const auto next = static_cast<std::size_t>(layer) + 1;
    return next < parameters_.text.layers.size() ? parameters_.text.layers[next].projection_prefetch
                                                 : ops::SparseMoeHints{};
}

void TextContext::glimmer_embedding_norm(Tensor& x, cudaStream_t stream) const {
    if (config_.glimmer) { ops::rms_normalize(x, config_.rms_norm_eps, x, stream); }
}

float TextContext::attention_scale() const {
    const double scale = 1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim));
    return static_cast<float>(config_.glimmer ? scale * config_.glimmer->qk_scale_factor : scale);
}

// `layer` is the compact attention index; every Glimmer layer is an attention layer, so it is the text layer.
std::uint32_t TextContext::attention_window(int layer) const {
    return config_.glimmer && config_.glimmer->sliding.at(static_cast<std::size_t>(layer))
               ? config_.glimmer->sliding_window
               : 0;
}

void TextContext::glimmer_mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                                   const Tensor* next_input_norm) {
    const auto& p        = std::get<DenseParameters>(weights.ffn);
    cudaStream_t s       = ctx_.stream;
    const int T          = x.ne[1];
    // attention_output's post-norm wrote this FFN's pre-norm into the loop's hidden.
    Tensor h             = glimmer_hidden_.view({x.ne[0], T});
    Tensor output        = workspace::glimmer_ffn_output(work_, config_, T);
    const bool prefill   = phase == Phase::Prefill;
    const auto& gu       = p.gate_up.weight;
    {
        auto scope        = work_.scope();
        Tensor activation = work_.alloc(DType::BF16, {gu.n / 2, T});
        {
            auto call = work_.scope();
            const ops::LinearPolicy gate_up_policy = phase == Phase::Verify ? p.verify_gate_up_policy
                                                     : prefill ? ops::prefill_phase_policy(p.gate_up.policy)
                                                               : p.gate_up.policy;
            ops::linear_swiglu(h, gu, activation, gate_up_policy, work_, s);
        }
        {
            auto call = work_.scope();
            ops::linear(activation, p.down.weight, output,
                        prefill ? ops::prefill_phase_policy(p.down.policy) : p.down.policy, work_, s);
        }
        // As in attention_output: the adapter's update goes in before the post-norm. Gate/up adapters
        // are refused at load (load_lora_adapter), so the fused SwiGLU above always runs.
        if (const LoraBlock* lora = lora_block()) {
            std::array<Tensor, 1> projected{output};
            apply_lora_site(lora->ffn_output, activation, projected, lora_columns(T), work_, s);
        }
    }
    if (next_input_norm != nullptr) {
        ops::rmsnorm_residual_add_rmsnorm(output, weights.ffn_output_norm, config_.glimmer->post_norm_eps, x,
                                          *next_input_norm, config_.rms_norm_eps, h, s);
        glimmer_hidden_normed_ = true;
    } else {
        ops::rmsnorm_residual_add(output, weights.ffn_output_norm, config_.glimmer->post_norm_eps, x, s);
    }
}

TextContext::GlimmerLoop::GlimmerLoop(TextContext& text, WorkspaceArena& work, std::int32_t tokens)
    : text_(text), scope_(work.scope()) {
    text_.glimmer_hidden_        = workspace::glimmer_layer_hidden(work, text_.config_, tokens);
    text_.glimmer_hidden_normed_ = false;
}

TextContext::GlimmerLoop::~GlimmerLoop() {
    text_.glimmer_hidden_        = Tensor{};
    text_.glimmer_hidden_normed_ = false;
}

const Tensor* TextContext::glimmer_next_input_norm(std::uint32_t layer, std::uint32_t run_end) const {
    if (!config_.glimmer || layer + 1 >= run_end || parameters_.steering != nullptr) { return nullptr; }
    return &parameters_.text.layers[layer + 1].input_norm;
}

void TextContext::mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                           const ops::SparseMoeHints& hints, const Tensor* glimmer_next_input_norm) {
    if (config_.glimmer) {
        glimmer_mlp_tail(weights, x, phase, glimmer_next_input_norm);
        return;
    }
    if (phase == Phase::Verify && std::holds_alternative<DenseParameters>(weights.ffn) &&
        decode_columns(lookup_verification_, active_sequence_batch_, x.ne[1])) {
        for (int j = 0; j < x.ne[1]; ++j) {
            auto scope    = work_.scope();
            Tensor column = x.slice(1, j, 1);
            mlp_tail(weights, column, phase, hints);
        }
        return;
    }
    Tensor h = workspace::post_mixer_hidden(work_, config_, x.ne[1]);
    // A short single-sequence verification window must follow decode arithmetic.
    if (phase == Phase::Verify && config_.minicpm5 && active_sequence_batch_ == 1 &&
        x.ne[1] > 1 && x.ne[1] <= 8 && !lora_block()) {
        if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&weights.ffn)) {
            ops::rmsnorm(x, weights.post_attention_norm, config_.rms_norm_eps, false, h, ctx_.stream);
            WorkspaceArena scratch(
                work_.alloc_bytes(ops::sparse_moe_decode_columns_workspace_bytes(*moe, x.ne[1])));
            ops::sparse_moe_decode_columns(h, *moe, x, hints, scratch, ctx_.execution_view());
            return;
        }
    }
    if (const LoraBlock* lora = lora_block()) {
        const ops::LoraColumns columns = lora_columns(x.ne[1]);
        if (lora->ffn_input.applies(columns) || lora->ffn_output.applies(columns)) {
            const auto& dense = std::get<DenseParameters>(weights.ffn);
            InputBasis basis  = InputBasis::Primal;
            if (const Tensor* signs = ffn_input_signs(weights.ffn)) {
                ops::rmsnorm_hadamard(x, weights.post_attention_norm, config_.rms_norm_eps,
                                      !config_.minicpm5, *signs, h, ctx_.stream);
                basis = InputBasis::Rotated;
            } else {
                ops::rmsnorm(x, weights.post_attention_norm, config_.rms_norm_eps, !config_.minicpm5, h,
                             ctx_.stream);
            }
            lora_ffn(h, dense, *lora, columns, x, work_, ctx_.stream, basis, phase == Phase::Verify,
                     phase == Phase::Prefill);
            return;
        }
    }
    if (const Tensor* signs = ffn_input_signs(weights.ffn)) {
        ops::rmsnorm_hadamard(x, weights.post_attention_norm, config_.rms_norm_eps, !config_.minicpm5,
                              *signs, h, ctx_.stream);
        ffn(h, weights.ffn, x, hints, work_, ctx_.execution_view(), false, phase == Phase::Verify,
            InputBasis::Rotated, phase == Phase::Prefill);
        return;
    }
    ops::rmsnorm(x, weights.post_attention_norm, config_.rms_norm_eps, !config_.minicpm5, h, ctx_.stream);
    ffn(h, weights.ffn, x, hints, work_, ctx_.execution_view(), false, phase == Phase::Verify,
        InputBasis::Primal, phase == Phase::Prefill);
    if (const LoraBlock* lora = lora_block()) {
        if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&weights.ffn)) {
            moe_shared_lora(h, *moe, lora->shared_down, lora_columns(x.ne[1]), x, work_, ctx_.stream);
        }
    }
}

TextContext::GdnShard TextContext::gdn_shard(std::uint32_t layer) const {
    if (stage_runtime_ == nullptr) { return {0, layer}; }
    // The shard holding a layer is the last one that starts at or before it.
    for (std::size_t shard = stage_runtime_->state.size(); shard-- > 0;) {
        if (stage_runtime_->state_first_layer[shard] <= layer) {
            return {shard, layer - stage_runtime_->state_first_layer[shard]};
        }
    }
    throw std::logic_error("Linear Attention layer has no state shard");
}

TextContext::GdnStateRef TextContext::gdn_state(std::uint32_t layer) const {
    if (stage_runtime_ == nullptr) {
        if (state_ == nullptr) { throw std::logic_error("TextContext has no Linear Attention state"); }
        return {state_, layer};
    }
    const GdnShard located = gdn_shard(layer);
    return {stage_runtime_->state[located.shard], located.local};
}

GdnReplayRecordLayer TextContext::replay_layer(std::uint32_t layer, std::int32_t batch) const {
    if (stage_runtime_ == nullptr || stage_runtime_->replay.empty()) {
        return replay_records_->layer(static_cast<std::int32_t>(layer), batch);
    }
    const GdnShard located = gdn_shard(layer);
    return stage_runtime_->replay[located.shard]->layer(static_cast<std::int32_t>(located.local),
                                                        batch);
}

// The layers of one stage, in order. On one device this is the whole model.
template <class Tap>
void TextContext::run_stage_layers(std::size_t stage, Tensor& x, Phase ph, Tap& tap,
                                   std::uint32_t first, std::uint32_t last) {
    const bool prefill      = ph == Phase::Prefill;
    const std::uint32_t end = parameters_.text.stage_end(stage);
    const std::uint32_t run_begin = first == UINT32_MAX ? parameters_.text.stage_begin[stage] : first;
    const std::uint32_t run_end   = last == UINT32_MAX ? end : last;
    // The scout's int4 layers (ScoutScratch::a4_layers) exist for its prefill pass only.
    if (!scout_layers_.empty() && (ph != Phase::Prefill || run_end > scout_layers_.size())) {
        throw std::logic_error("the scout's int4 layer parameters reached a non-scout pass");
    }
    const GlimmerLoop glimmer_loop(*this, work_, x.ne[1]);
    for (std::uint32_t layer = run_begin; layer < run_end; ++layer) {
        const auto& block  = scout_layers_.empty() ? parameters_.text.layers[layer]
                                                   : scout_layers_[layer];
        const bool full    = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact = dimension(config_.compact_layer_indices[layer]);
        lora_layer_        = layer;
        nvtx::ScopedRange layer_range(
            full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                 : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
            full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            if (full && compact < static_cast<std::int32_t>(layer_ready_.size())) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream,
                                               layer_ready_[static_cast<std::size_t>(compact)], 0));
            }
            {
                nvtx::ScopedRange mixer_range(
                    full ? (prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
                         : (prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
                    full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                auto scope = work_.scope();
                if (full) {
                    attn_mix(block, x, compact, ph);
                } else {
                    gdn_mix(block, x, compact, ph);
                }
            }
            {
                nvtx::ScopedRange range(prefill ? nvtx::Name::PrefillPostMixer
                                                : nvtx::Name::VerifyPostMixer,
                                        nvtx::Category::PostMixer, layer);
                auto scope = work_.scope();
                // The prefetch hint names pointers into the *next* layer's projection weights. It
                // only helps when that layer runs next on this device, so it is dropped at the last
                // layer of a stage exactly as it is at the last layer of the model.
                mlp_tail(block, x, ph,
                         layer + 1 < end ? next_projection_hints(static_cast<int>(layer))
                                         : ops::SparseMoeHints{},
                         glimmer_next_input_norm(layer, run_end));
            }
            // Control vectors act on the post-layer residual stream (the block's attention and
            // MLP writes both added). The scout's int4 ranking pass runs unsteered.
            if (parameters_.steering != nullptr && scout_layers_.empty()) {
                if (stage_runtime_ != nullptr && steering_rows_.data != nullptr) {
                    throw std::logic_error("control vectors run on one device");
                }
                steer_residual(*parameters_.steering, layer, x, steering_rows_, ctx_.stream);
            }
            if constexpr (Tap::enabled) {
                tap.capture_layer(static_cast<int>(layer), x, ctx_.stream);
            }
        } catch (const std::exception& error) {
            throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                     (prefill ? " prefill" : " verify") +
                                     " columns=" + std::to_string(x.ne[1]) + ": " + error.what());
        }
    }
}

namespace {

// The device tensors layer kernels read that live in rank 0's memory.
constexpr std::size_t kControlTensors = 7;

// Points a TextContext's active control tensors at stage-local copies for one stage, and puts the
// originals back after it.
class ScopedControl {
public:
    ScopedControl(std::array<const Tensor*, kControlTensors> current,
                  std::array<const Tensor*, kControlTensors> replacement,
                  std::array<const Tensor**, kControlTensors> slots)
        : current_(current), slots_(slots) {
        for (std::size_t i = 0; i < kControlTensors; ++i) { *slots_[i] = replacement[i]; }
    }
    ScopedControl(const ScopedControl&)            = delete;
    ScopedControl& operator=(const ScopedControl&) = delete;
    ~ScopedControl() {
        for (std::size_t i = 0; i < kControlTensors; ++i) { *slots_[i] = current_[i]; }
    }

private:
    std::array<const Tensor*, kControlTensors> current_;
    std::array<const Tensor**, kControlTensors> slots_;
};

// The DFlash feature layers one later stage owns. Their hidden states are collected into one
// stage-local block, column range `i * tokens` for the i-th of them, and sent to rank 0 in one
// transfer, where the real feature sink reads them.
struct StageFeatureCollector {
    static constexpr bool enabled = true;

    std::array<std::uint32_t, 32> layers{};
    std::size_t count = 0;
    Tensor block;

    [[nodiscard]] std::size_t index_of(std::uint32_t layer) const noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            if (layers[i] == layer) { return i; }
        }
        return count;
    }

    void capture_layer(int layer, const Tensor& value, cudaStream_t stream) const {
        const std::size_t index = index_of(static_cast<std::uint32_t>(layer));
        if (index == count) { return; }
        const auto tokens = value.ne[1];
        if (!value.is_contiguous() || value.dtype != block.dtype || value.ne[0] != block.ne[0] ||
            static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(count) != block.ne[1]) {
            throw std::logic_error("a pipeline stage feature capture has an invalid shape");
        }
        Tensor target = block.slice(1, static_cast<std::int32_t>(index) * tokens, tokens);
        CUDA_CHECK(cudaMemcpyAsync(target.data, value.data, value.bytes(), cudaMemcpyDeviceToDevice,
                                   stream));
    }
};

// The feature layers `layers` names that stage `stage` owns, in the order `layers` gives them.
StageFeatureCollector stage_features(const TextParameters& text, std::size_t stage,
                                     std::span<const std::uint32_t> layers) {
    StageFeatureCollector out;
    const std::uint32_t begin = text.stage_begin[stage];
    const std::uint32_t end   = text.stage_end(stage);
    for (const std::uint32_t layer : layers) {
        if (layer < begin || layer >= end) { continue; }
        if (out.count == out.layers.size()) {
            throw std::logic_error("too many DFlash feature layers in one pipeline stage");
        }
        out.layers[out.count++] = layer;
    }
    return out;
}

} // namespace

// Runs the layers across pipeline stages. Stage 0 is rank 0, where the caller's residual already
// lives; each later stage receives the residual and the control tensors its layers read, runs, and
// passes the residual on; the last stage returns it to rank 0 for the head.
//
// A DFlash feature tap needs the hidden state after each of its layers in rank 0's buffers. Stage
// 0's layers capture directly; a later stage collects its feature layers into one block that crosses
// back to rank 0 after the residual, where the tap reads each layer's columns as if captured there.
template <class Tap>
void TextContext::run_staged(Tensor& x, Phase ph, Tap& tap, bool defer_tail,
                             bool return_residual, std::uint32_t* slot_out) {
    StageRuntime& runtime    = *stage_runtime_;
    const std::size_t stages = parameters_.text.rank_count;
    if (runtime.forward.size() + 1 != stages || runtime.control.size() + 1 != stages ||
        !runtime.back.has_value() || ctx_.active_rank() != 0) {
        throw std::logic_error("stage runtime does not match the model's stages");
    }
    const std::uint32_t slot = runtime.next_slot;
    runtime.next_slot        = (slot + 1U) % static_cast<std::uint32_t>(runtime.forward.front().slots());
    if (slot_out != nullptr) { *slot_out = slot; }

    std::array<StageFeatureCollector, kMaxRanks> features{};
    if constexpr (Tap::enabled) {
        for (std::size_t stage = 1; stage < stages; ++stage) {
            features[stage] = stage_features(parameters_.text, stage, tap.layers);
            if (features[stage].count == 0) { continue; }
            if (runtime.features.size() + 1 != stages || !runtime.features[stage - 1]) {
                throw std::logic_error("a pipeline stage holding DFlash feature layers has no link");
            }
        }
    }

    // Control tensors, packed in this order. Ones that are absent this pass (verify-only columns
    // and slots, say) are skipped.
    const std::array<const Tensor**, kControlTensors> slots = {
        &active_cache_positions_,        &active_rope_positions_,
        &active_kv_table_rows_,          &active_valid_columns_,
        &active_linear_state_source_slots_, &active_linear_state_destination_slots_,
        &active_tree_masks_};
    const std::array<const Tensor*, kControlTensors> fallback = {
        &io_.pos, &io_.rope_pos, &io_.text_kv_table_row, nullptr, nullptr, nullptr, nullptr};
    std::array<const Tensor*, kControlTensors> current{};
    std::array<std::int64_t, kControlTensors> offset{};
    std::int64_t total = 0;
    for (std::size_t i = 0; i < kControlTensors; ++i) {
        const Tensor* source = *slots[i] != nullptr ? *slots[i] : fallback[i];
        current[i]           = *slots[i];
        if (source == nullptr || source->data == nullptr) {
            offset[i] = -1;
            continue;
        }
        if ((source->dtype != DType::I32 && source->dtype != DType::I64) ||
            !source->is_contiguous() || source->bytes() % sizeof(std::int32_t) != 0) {
            throw std::logic_error(
                "a pipeline stage control tensor is not a contiguous int32 or int64 tensor");
        }
        // An int64 tensor (the verify tree masks) starts on an even int32 index, keeping its
        // accesses 8-byte aligned inside the int32 control block.
        if (source->dtype == DType::I64) { total = (total + 1) & ~std::int64_t{1}; }
        offset[i] = total;
        total += static_cast<std::int64_t>(source->bytes() / sizeof(std::int32_t));
    }
    total                          = std::max<std::int64_t>((total + 3) & ~std::int64_t{3}, 4);
    const std::size_t control_bytes = static_cast<std::size_t>(total) * sizeof(std::int32_t);
    if (control_bytes > runtime.control.front().slot_bytes()) {
        throw std::runtime_error("pipeline stage control block exceeds its link");
    }

    const cudaStream_t entry_stream = ctx_.stream_for_rank(0);
    auto entry_scope                = work_.scope();
    Tensor pack                     = work_.alloc(DType::I32, {static_cast<std::int32_t>(total)});
    std::array<const Tensor*, kControlTensors> sources{};
    for (std::size_t i = 0; i < kControlTensors; ++i) {
        if (offset[i] < 0) { continue; }
        sources[i] = *slots[i] != nullptr ? *slots[i] : fallback[i];
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(pack.data) + offset[i],
                                   sources[i]->data, sources[i]->bytes(), cudaMemcpyDeviceToDevice,
                                   entry_stream));
    }
    // Every stage's control block leaves rank 0 up front, so it is on its way while stage 0 computes.
    for (std::size_t stage = 1; stage < stages; ++stage) {
        runtime.control[stage - 1].send(pack.data, control_bytes, slot, entry_stream);
    }

    run_stage_layers(0, x, ph, tap);
    runtime.forward[0].send(x.data, x.bytes(), slot, entry_stream);

    for (std::size_t stage = 1; stage < stages; ++stage) {
        // Rebinds the context's device, stream and workspace to this stage, and back afterwards.
        ScopedDeviceRank rank_guard(ctx_, stage);
        ScopedArenaRank arena_guard(work_, stage);
        auto scope = work_.scope();
        Tensor stage_x = work_.alloc(x.dtype, {x.ne[0], x.ne[1]});
        runtime.forward[stage - 1].recv(stage_x.data, stage_x.bytes(), slot, ctx_.stream);

        Tensor control = work_.alloc(DType::I32, {static_cast<std::int32_t>(total)});
        runtime.control[stage - 1].recv(control.data, control_bytes, slot, ctx_.stream);
        std::array<Tensor, kControlTensors> local{};
        std::array<const Tensor*, kControlTensors> replacement{};
        for (std::size_t i = 0; i < kControlTensors; ++i) {
            if (offset[i] < 0) { continue; }
            local[i]      = *sources[i];
            local[i].data = static_cast<std::int32_t*>(control.data) + offset[i];
            replacement[i] = &local[i];
        }
        ScopedControl bound(current, replacement, slots);

        StageFeatureCollector& collected = features[stage];
        if (collected.count == 0) {
            NullTap none;
            run_stage_layers(stage, stage_x, ph, none);
        } else {
            collected.block = work_.alloc(
                x.dtype, {x.ne[0], x.ne[1] * static_cast<std::int32_t>(collected.count)});
            run_stage_layers(stage, stage_x, ph, collected);
            runtime.features[stage - 1]->send(collected.block.data, collected.block.bytes(), slot,
                                              ctx_.stream);
        }
        if (stage + 1 < stages) {
            runtime.forward[stage].send(stage_x.data, stage_x.bytes(), slot, ctx_.stream);
        } else if (return_residual) {
            runtime.back->send(stage_x.data, stage_x.bytes(), slot, ctx_.stream);
        }
    }
    if (!defer_tail) { finish_staged_tail(&x, tap, slot, true); }
}

template <class Tap>
void TextContext::finish_staged_tail(Tensor* residual, Tap& tap, std::uint32_t slot,
                                     bool return_residual) {
    StageRuntime& runtime    = *stage_runtime_;
    const std::size_t stages = parameters_.text.rank_count;
    if (runtime.forward.size() + 1 != stages || runtime.control.size() + 1 != stages ||
        !runtime.back.has_value()) {
        throw std::logic_error("stage runtime does not match the model's stages");
    }
    ScopedDeviceRank rank_guard(ctx_, 0);
    ScopedArenaRank arena_guard(work_, 0);
    auto scope                      = work_.scope();
    const cudaStream_t entry_stream = ctx_.stream_for_rank(0);
    if (return_residual) {
        if (residual == nullptr || residual->data == nullptr) {
            throw std::logic_error("a pipeline tail returning the residual has no buffer");
        }
        runtime.back->recv(residual->data, residual->bytes(), slot, entry_stream);
    }
    if constexpr (Tap::enabled) {
        if (tap.active_tokens <= 0) {
            throw std::logic_error("a pipelined feature tap has no active tokens");
        }
        const std::int32_t tokens = tap.active_tokens;
        std::array<StageFeatureCollector, kMaxRanks> features{};
        std::size_t widest_features = 0;
        for (std::size_t stage = 1; stage < stages; ++stage) {
            features[stage] = stage_features(parameters_.text, stage, tap.layers);
            if (features[stage].count == 0) { continue; }
            if (runtime.features.size() + 1 != stages || !runtime.features[stage - 1]) {
                throw std::logic_error("a pipeline stage holding DFlash feature layers has no link");
            }
            widest_features = std::max(widest_features, features[stage].count);
        }
        if (widest_features != 0) {
            const std::int32_t hidden = dimension(config_.hidden_size);
            // One rank-0 block holds each later stage's features in turn; the stream orders every
            // capture out of it before the next stage's block overwrites it.
            Tensor relay = work_.alloc(DType::BF16,
                                       {hidden, tokens * static_cast<std::int32_t>(widest_features)});
            for (std::size_t stage = 1; stage < stages; ++stage) {
                const StageFeatureCollector& collected = features[stage];
                if (collected.count == 0) { continue; }
                Tensor block = relay.slice(1, 0, tokens * static_cast<std::int32_t>(collected.count));
                runtime.features[stage - 1]->recv(block.data, block.bytes(), slot, entry_stream);
                for (std::size_t i = 0; i < collected.count; ++i) {
                    tap.capture_layer(static_cast<int>(collected.layers[i]),
                                      block.slice(1, static_cast<std::int32_t>(i) * tokens, tokens),
                                      entry_stream);
                }
            }
        }
    }
}

template <class Tap>
void TextContext::run_layers(Tensor& x, Phase ph, Tap& tap) {
    if (!parameters_.text.split_execution()) {
        run_stage_layers(0, x, ph, tap);
        // Later passes are stream-ordered behind this one's restore waits.
        layer_ready_ = {};
        return;
    }
    // Restore events are recorded on rank 0's transfer stream; the Program lands a restore whole
    // before a split model runs.
    if (!layer_ready_.empty()) { throw std::logic_error("a split model cannot wait per layer"); }
    if (stage_runtime_ == nullptr) { throw std::logic_error("a split model needs its stage runtime"); }
    run_staged(x, ph, tap);
}

void TextContext::run_layers(Tensor& x, Phase ph) {
    NullTap tap;
    run_layers(x, ph, tap);
}

template <class Tap>
PrefillChunkResult
TextContext::prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                          const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end,
                          PrefillPipelineRecord* pipeline) {
    runtime::ExecutionTimingRecorder timing;
    if (ids.empty()) { throw std::invalid_argument("TextContext::prefill requires tokens"); }
    if (pipeline != nullptr &&
        (multimodal != nullptr || text_prefill == nullptr || prefill_slice_ != nullptr)) {
        throw std::logic_error("pipelined prefill is text-only and cannot slice");
    }
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill token count exceeds int32");
    }
    cudaStream_t s           = ctx_.stream;
    const int T              = static_cast<int>(ids.size());
    const int chunk          = static_cast<int>(prefill_chunk_);
    const std::uint32_t base = text_kv_base_;

    const bool explicit_text_positions =
        text_prefill != nullptr && !text_prefill->rope_positions.empty();
    if (text_prefill != nullptr) {
        if (multimodal != nullptr || base != text_prefill->begin ||
            text_prefill->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("text prefill chunk does not match its full prompt");
        }
        if (explicit_text_positions &&
            text_prefill->rope_positions.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("text prefill RoPE positions do not cover the chunk");
        }
    }
    if (multimodal != nullptr) {
        if (base != multimodal->begin ||
            multimodal->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("multimodal prefill suffix does not match its cache base");
        }
        if (multimodal->positions.size() != 3 * multimodal->token_ids.size()) {
            throw std::invalid_argument("multimodal positions must have shape [3,T]");
        }
        if (multimodal->vision == nullptr) {
            throw std::invalid_argument("multimodal prefill requires a Vision session");
        }
        rope_delta_ = multimodal->rope_delta;
    } else if (text_kv_base_ == 0 && text_prefill == nullptr) {
        rope_delta_ = 0;
    }
    // A text prompt keeps the rope_delta its card was given (set_rope_delta, the sequence's) from
    // the first chunk on: a compacted lossy prompt's delta is its dropped count, and the token
    // after the prompt sits at prompt length + delta.
    ops::set_i32_scalar(io_.rope_delta, rope_delta_, s);

    // Prefix-append prefill continues an existing cache: positions are absolute (start at the
    // resident length) and KV/GDN state is not reset. For a reset prefill base == 0.
    if (static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(T) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill absolute position exceeds int32");
    }
    const int base_i = static_cast<int>(base);

    const std::int64_t base64    = static_cast<std::int64_t>(base);
    const std::int64_t split_abs = prefill_split_frontier_;
    const bool has_split = split_abs > base64 && split_abs <= base64 + static_cast<std::int64_t>(T);
    const int split_rel  = has_split ? static_cast<int>(split_abs - base64) : -1;
    const bool prepare_mtp_prompt = mtp_enabled() && io_.mtp.has_value();
    if (prepare_mtp_prompt &&
        mtp_proposal_extent_ > static_cast<std::uint32_t>(io_.mtp->draft_tokens.ne[0])) {
        throw std::logic_error("MTP proposal extent exceeds the configured draft window");
    }
    // Sliced execution (PrefillSliceState): text-only, single-device chunks with a parking buffer.
    // A DFlash feature tap keeps per-chunk state across layers that a slice boundary would have to
    // carry, so a chunk with one runs whole.
    const bool sliced = prefill_slice_ != nullptr && prefill_slice_->count > 1 &&
                        multimodal == nullptr && !Tap::enabled && prefill_hidden_.data != nullptr &&
                        !parameters_.text.split_execution();
    const bool slice_first = !sliced || prefill_slice_->index == 0;
    const bool slice_last  = !sliced || prefill_slice_->index + 1 >= prefill_slice_->count;
    int t0 = 0;
    for (; t0 < T;) {
        int len = std::min(chunk, T - t0);
        if (split_rel > 0 && t0 < split_rel && t0 + len > split_rel) { len = split_rel - t0; }
        bind_state_split(base64 + t0, len);
        work_.reset();

        VisionChunk vision_chunk;
        const std::uint32_t prompt_t0 = base + static_cast<std::uint32_t>(t0);
        if (multimodal != nullptr) {
            if (multimodal->vision == nullptr) {
                throw std::logic_error("multimodal prefill has no Vision session");
            }
            vision_chunk =
                multimodal->vision->prepare_chunk(prompt_t0, static_cast<std::uint32_t>(len));
            len = vision_chunk.length;
        }
        // Vision has its own interval. The Program-owned pair measures this text chunk,
        // including MTP alignment or the draft feature consumer submitted below.
        if (prefill_gpu_timer_) { prefill_gpu_timer_->start(); }
        const bool is_last = finalize_at_end && (t0 + len == T);
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(len));

        {
            std::vector<std::int32_t> local_scatter_indices;
            std::int32_t visual_begin = 0;
            if (vision_chunk.control != nullptr) {
                const auto scatter =
                    std::span<const std::int32_t>(vision_chunk.control->scatter_indices);
                const auto prompt_t0_i32 = static_cast<std::int32_t>(prompt_t0);
                const auto begin = std::lower_bound(scatter.begin(), scatter.end(), prompt_t0_i32);
                const auto end = std::lower_bound(begin, scatter.end(), prompt_t0_i32 + len);
                const auto count = static_cast<std::int32_t>(end - begin);
                visual_begin     = static_cast<std::int32_t>(begin - scatter.begin());
                local_scatter_indices.resize(static_cast<std::size_t>(count));
                for (std::int32_t i = 0; i < count; ++i) {
                    local_scatter_indices[static_cast<std::size_t>(i)] = begin[i] - prompt_t0_i32;
                }
            }

            const std::int32_t rope_axes =
                multimodal != nullptr ? (config_.glimmer ? 1 : 3)
                                      : (explicit_text_positions || rope_delta_ != 0 ? 1 : 0);
            const bool overlay_staging   = !vision_chunk.host_embeddings.empty();
            const auto roots             = workspace::text_prefill_roots(
                work_, config_, len, rope_axes,
                static_cast<std::int32_t>(local_scatter_indices.size()), overlay_staging);
            Tensor ids_device = roots.ids;
            if (slice_first) { copy_i32(ids.data() + t0, ids_device, s); }

            Tensor positions = roots.positions;
            ops::fill_i32_positions(positions, base_i + t0, s);

            Tensor rope_positions = positions;
            std::vector<std::int32_t> rope_positions_host;
            if (multimodal != nullptr) {
                rope_positions = roots.rope_positions;
                rope_positions_host.resize(static_cast<std::size_t>(rope_axes) * len);
                const std::size_t prompt_tokens = multimodal->token_ids.size();
                for (int axis = 0; axis < rope_axes; ++axis) {
                    const auto* src = multimodal->positions.data() +
                                      static_cast<std::size_t>(axis) * prompt_tokens + prompt_t0;
                    std::copy_n(src, len,
                                rope_positions_host.data() + static_cast<std::size_t>(axis) * len);
                }
                copy_i32(rope_positions_host.data(), rope_positions, s);
            } else if (explicit_text_positions) {
                // One axis: text positions are equal on all three. The span outlives the copy.
                rope_positions = roots.rope_positions;
                copy_i32(text_prefill->rope_positions.data() + prompt_t0, rope_positions, s);
            } else if (rope_delta_ != 0) {
                rope_positions = roots.rope_positions;
                ops::offset_i32_positions(positions, io_.rope_delta, rope_positions, s);
            }
            ScopedPositions scoped_cache(active_cache_positions_, positions);
            ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
            const auto visible = static_cast<std::uint32_t>(base_i + t0 + len);
            const ops::CausalAttentionExecutionEnvelope chunk_envelope{visible, visible};
            ScopedEnvelope scoped_envelope(active_causal_attention_envelope_, chunk_envelope);

            Tensor x = roots.residual;
            if (slice_first) {
                embed_tokens(ids_device, *embed_, x, s);
                glimmer_embedding_norm(x, s);
            } else {
                // The residual stream was parked in prefill_hidden when the last slice ended.
                Tensor parked = matrix_window(prefill_hidden_, len);
                if (!x.is_contiguous() || !parked.is_contiguous() || parked.bytes() != x.bytes()) {
                    throw std::logic_error("a parked prefill residual does not match its chunk");
                }
                CUDA_CHECK(cudaMemcpyAsync(x.data, parked.data, x.bytes(), cudaMemcpyDeviceToDevice, s));
            }
            const auto visual_count = static_cast<std::int32_t>(local_scatter_indices.size());
            if (overlay_staging) {
                // Overlay residency keeps the item embeddings pinned; only this chunk's columns
                // travel, plus the next one, which the shifted MTP input of the chunk's last token
                // names. A chunk that ends right before an item holds no visual token yet still
                // needs that column, so this runs whenever the chunk has an item.
                const std::size_t column_bytes =
                    static_cast<std::size_t>(roots.visual_embeddings.ne[0]) * sizeof(std::uint16_t);
                const auto merged = static_cast<std::int32_t>(vision_chunk.control->merged_count);
                const std::int32_t staged_columns =
                    qwen3_5::detail::overlay_staged_columns(visual_count, visual_begin, merged);
                const std::size_t offset = static_cast<std::size_t>(visual_begin) * column_bytes;
                const std::size_t bytes  = static_cast<std::size_t>(staged_columns) * column_bytes;
                if (offset + bytes > vision_chunk.host_embeddings.size()) {
                    throw std::logic_error("Vision chunk columns exceed the item embeddings");
                }
                if (bytes != 0) {
                    CUDA_CHECK(cudaMemcpyAsync(roots.visual_embeddings.data,
                                               vision_chunk.host_embeddings.data() + offset, bytes,
                                               cudaMemcpyHostToDevice, s));
                }
            }
            if (!local_scatter_indices.empty()) {
                Tensor indices_device = roots.scatter_indices;
                copy_i32(local_scatter_indices.data(), indices_device, s);
                const Tensor embeddings =
                    overlay_staging ? roots.visual_embeddings.slice(1, 0, visual_count)
                                    : vision_chunk.embeddings.slice(1, visual_begin, visual_count);
                ops::scatter(embeddings, indices_device, x, s);
            }
            if constexpr (Tap::enabled) { tap.begin(x); }
            if (sliced) {
                const std::uint32_t stage_first = parameters_.text.stage_begin[0];
                const std::uint32_t layers      = parameters_.text.stage_end(0) - stage_first;
                const std::uint32_t index       = prefill_slice_->index;
                const std::uint32_t count       = prefill_slice_->count;
                if (slice_first) {
                    // A Host restore still landing is waited for here, whole, rather than layer by
                    // layer: the Program hands the events to the first call only.
                    for (const cudaEvent_t event : layer_ready_) {
                        CUDA_CHECK(cudaStreamWaitEvent(s, event, 0));
                    }
                    layer_ready_ = {};
                }
                run_stage_layers(0, x, Phase::Prefill, tap, stage_first + layers * index / count,
                                 stage_first + layers * (index + 1) / count);
                if (!slice_last) {
                    Tensor parked = matrix_window(prefill_hidden_, len);
                    if (!x.is_contiguous() || !parked.is_contiguous() || parked.bytes() != x.bytes()) {
                        throw std::logic_error("a prefill residual cannot be parked");
                    }
                    CUDA_CHECK(cudaMemcpyAsync(parked.data, x.data, x.bytes(),
                                               cudaMemcpyDeviceToDevice, s));
                    ++prefill_slice_->index;
                    prefill_split_frontier_         = -1;
                    prefill_state_split_frontier_   = -1;
                    prefill_state_split_boundaries_ = {};
                    active_state_split_column_      = -1;
                    active_state_cut_count_         = 0;
                    if (prefill_gpu_timer_) { prefill_gpu_timer_->record_stop(); }
                    timing.begin_wait();
                    ctx_.synchronize();
                    timing.end_wait();
                    if (prefill_gpu_timer_) {
                        prefill_slice_->gpu_ns += static_cast<std::uint64_t>(
                            static_cast<double>(prefill_gpu_timer_->elapsed_ms()) * 1.0e6 + 0.5);
                    }
                    return PrefillChunkResult{.partial = true, .timing = timing.finish()};
                }
            } else if (pipeline != nullptr) {
                run_staged(x, Phase::Prefill, tap, /*defer_tail=*/true, pipeline->returns_residual,
                           &pipeline->slot);
                if constexpr (requires { tap.active_tokens; }) {
                    pipeline->captured_mask = tap.captured_mask;
                    pipeline->dflash         = true;
                }
                if constexpr (requires { tap.stage_positions(positions, s); }) {
                    tap.stage_positions(positions, s);
                }
                pipeline->tokens    = static_cast<std::uint32_t>(len);
                pipeline->text_base = base + static_cast<std::uint32_t>(t0);
            } else {
                run_layers(x, Phase::Prefill, tap);
            }
            if (pipeline == nullptr) {
            if constexpr (requires { tap.capture_positions(positions, s); }) {
                tap.capture_positions(positions, s);
            }

            Tensor xf = prefill_hidden_.data != nullptr
                            ? matrix_window(prefill_hidden_, len)
                            : work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
            ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, !config_.glimmer && !config_.minicpm5, xf, s);

            if (is_last) { sample_prompt_end(xf.slice(1, len - 1, 1), base_i + T); }

            if (prepare_mtp_prompt) {
                const std::uint32_t alignment_tokens =
                    multimodal != nullptr ? static_cast<std::uint32_t>(multimodal->token_ids.size())
                    : text_prefill != nullptr
                        ? static_cast<std::uint32_t>(text_prefill->token_ids.size())
                        : static_cast<std::uint32_t>(T);
                const std::uint32_t alignment_begin =
                    multimodal != nullptr || text_prefill != nullptr
                        ? prompt_t0
                        : static_cast<std::uint32_t>(t0);
                const qwen3_5::MtpAlignmentWindow mtp_window = qwen3_5::plan_mtp_alignment_window(
                    alignment_tokens, alignment_begin, static_cast<std::uint32_t>(len));
                const std::span<const int> alignment_ids =
                    multimodal != nullptr     ? multimodal->token_ids
                    : text_prefill != nullptr ? text_prefill->token_ids
                                              : ids;
                const int prompt_columns =
                    len - static_cast<int>(mtp_window.final_column_uses_generated_token);
                Tensor mtp_ids = work_.alloc(DType::I32, {len});
                if (prompt_columns != 0) {
                    Tensor prompt_mtp_ids = mtp_ids.slice(0, 0, prompt_columns);
                    copy_i32(alignment_ids.data() + mtp_window.shifted_embedding_begin,
                             prompt_mtp_ids, s);
                }
                if (mtp_window.final_column_uses_generated_token) {
                    Tensor generated_mtp_id = mtp_ids.slice(0, len - 1, 1);
                    CUDA_CHECK(cudaMemcpyAsync(generated_mtp_id.data, io_.token.data,
                                               sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
                }

                Tensor mtp_input_embeddings;
                const Tensor* mtp_input_embeddings_ptr = nullptr;
                if (multimodal != nullptr) {
                    mtp_input_embeddings =
                        work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
                    embed_tokens(mtp_ids, *embed_, mtp_input_embeddings, s);
                    if (vision_chunk.control != nullptr) {
                        const qwen3_5::MtpVisualOverlap overlap = qwen3_5::shifted_visual_overlap(
                            vision_chunk.control->scatter_indices, alignment_tokens, mtp_window);
                        if (!overlap.empty()) {
                            Tensor shifted_indices = workspace::visual_scatter_indices(
                                work_, static_cast<std::int32_t>(overlap.size()));
                            if (overlay_staging) {
                                qwen3_5::detail::scatter_shifted_visual_embeddings(
                                    mtp_input_embeddings, roots.visual_embeddings, overlap,
                                    shifted_indices, s, static_cast<std::size_t>(visual_begin));
                            } else {
                                qwen3_5::detail::scatter_shifted_visual_embeddings(
                                    mtp_input_embeddings, vision_chunk.embeddings, overlap,
                                    shifted_indices, s);
                            }
                        }
                    }
                    mtp_input_embeddings_ptr = &mtp_input_embeddings;
                }
                mtp_prompt_tail(mtp_ids, xf, mtp_input_embeddings_ptr, positions, rope_positions,
                                chunk_envelope, is_last, base_i + T);
            }

            if (active_state_split_column_ > 0 && rewrite_checkpoint_hidden_output_ != nullptr) {
                require_tensor_shape(*rewrite_checkpoint_hidden_output_, DType::BF16,
                                     {dimension(config_.hidden_size), 1},
                                     "rewrite checkpoint hidden output");
                const Tensor checkpoint_hidden = xf.slice(1, active_state_split_column_ - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(rewrite_checkpoint_hidden_output_->data,
                                           checkpoint_hidden.data, checkpoint_hidden.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
            if (split_rel > 0 && t0 + len == split_rel &&
                rewrite_checkpoint_hidden_output_ != nullptr) {
                require_tensor_shape(*rewrite_checkpoint_hidden_output_, DType::BF16,
                                     {dimension(config_.hidden_size), 1},
                                     "rewrite checkpoint hidden output");
                const Tensor checkpoint_hidden = xf.slice(1, len - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(rewrite_checkpoint_hidden_output_->data,
                                           checkpoint_hidden.data, checkpoint_hidden.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
            }
        }

        if (pipeline == nullptr) {
            if constexpr (requires { tap.consume_prefill_chunk(len, false); }) {
                work_.reset();
                tap.consume_prefill_chunk(len, split_rel > 0 && t0 + len == split_rel);
            }
        }

        t0 += len;
        break;
    }

    prefill_split_frontier_         = -1;
    prefill_state_split_frontier_   = -1;
    prefill_state_split_boundaries_ = {};
    active_state_split_column_      = -1;
    active_state_cut_count_         = 0;

    if (pipeline != nullptr) {
        work_.reset();
        return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(t0),
                                  .finalized        = false,
                                  .timing           = timing.finish()};
    }

    if (prefill_gpu_timer_) { prefill_gpu_timer_->record_stop(); }
    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    if (prefill_gpu_timer_) {
        const std::uint64_t earlier = sliced ? prefill_slice_->gpu_ns : 0;
        timing.include({.gpu_elapsed_ns =
                            earlier + static_cast<std::uint64_t>(
                                          static_cast<double>(prefill_gpu_timer_->elapsed_ms()) * 1.0e6 + 0.5)});
    }
    work_.reset();
    if (sliced) { *prefill_slice_ = PrefillSliceState{.count = prefill_slice_->count}; }
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(t0),
                              .finalized        = finalize_at_end && t0 == T,
                              .timing           = timing.finish()};
}

void TextContext::bind_state_split(std::int64_t chunk_begin, std::int32_t length) {
    const std::int64_t state_split = prefill_state_split_frontier_ - chunk_begin;
    active_state_split_column_ =
        state_split > 0 && state_split < length ? static_cast<std::int32_t>(state_split) : -1;
    active_state_cut_count_ = 0;
    if (active_state_split_column_ > 0) {
        // Every boundary inside the chunk is a cut, however many there are (#656).
        prefill_state_cuts(active_state_split_column_, prefill_state_split_boundaries_, chunk_begin,
                           length, active_state_cuts_);
        active_state_cut_count_ = static_cast<std::int32_t>(active_state_cuts_.size());
    }
}

void TextContext::sample_prompt_end(const Tensor& last_hidden, std::int32_t position) {
    cudaStream_t s = ctx_.stream;
    Tensor logits  = matrix_window(io_.logits, 1);
    project_logits(last_hidden, *lm_head_, config_, logits, work_, s);
    // Set io_.pos to the bonus token's absolute position (base + T) before picking so the sampler
    // RNG is keyed by it (prefill purpose keeps it distinct from the first decode step, which
    // reuses the same io_.pos).
    ops::set_i32_scalar(io_.pos, position, s);
    ops::set_i32_scalar(io_.rope_pos, position + rope_delta_, s);
    if (sampling_config_ != nullptr) {
        ops::sample(logits, io_.token, dimension(parameters_.model.resources().public_token_count),
                    sampling_config_, io_.pos, ops::kSamplePurposePrefill, work_, s);
    } else {
        ops::argmax(logits, io_.token, dimension(parameters_.model.resources().public_token_count),
                    s);
    }
    if (logprobs_ != nullptr) {
        Tensor chosen       = logprobs_->chosen;
        Tensor top_ids      = logprobs_->top_ids;
        Tensor top_logprobs = logprobs_->top_logprobs;
        ops::top_logprobs(logits, io_.token,
                          dimension(parameters_.model.resources().public_token_count), logprobs_->k,
                          chosen, top_ids, top_logprobs, s);
    }
}

void TextContext::mtp_prompt_tail(const Tensor& mtp_ids, const Tensor& hidden,
                                  const Tensor* input_embeddings, const Tensor& positions,
                                  const Tensor& rope_positions,
                                  ops::CausalAttentionExecutionEnvelope envelope, bool is_last,
                                  std::int32_t end_position) {
    if (!is_last || mtp_proposal_extent_ == 0) {
        mtp_prefill_chunk(mtp_ids, hidden, input_embeddings, positions, rope_positions, envelope,
                          false, nullptr, nullptr, nullptr);
        return;
    }
    cudaStream_t s = ctx_.stream;
    Tensor logits  = matrix_window(io_.logits, 1);
    Tensor draft0  = io_.mtp->draft_tokens.slice(0, 0, 1);
    mtp_prefill_chunk(mtp_ids, hidden, input_embeddings, positions, rope_positions, envelope, true,
                      &io_.mtp->ar_hidden, &logits, &draft0);

    Tensor ar_position = io_.mtp->position.slice(0, 0, 1);
    ops::set_i32_scalar(ar_position, end_position, s);
    for (int i = 1; i < static_cast<int>(mtp_proposal_extent_); ++i) {
        Tensor prev_token  = io_.mtp->draft_tokens.slice(0, i - 1, 1);
        Tensor next_token  = io_.mtp->draft_tokens.slice(0, i, 1);
        Tensor next_hidden = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        const auto ar_visible = static_cast<std::uint32_t>(end_position + i);
        const ops::CausalAttentionExecutionEnvelope ar_envelope{ar_visible, ar_visible};
        mtp_forward_ar_step(prev_token, io_.mtp->ar_hidden, ar_position, ar_envelope, next_hidden,
                            logits, next_token);
        CUDA_CHECK(cudaMemcpyAsync(io_.mtp->ar_hidden.data, next_hidden.data,
                                   io_.mtp->ar_hidden.bytes(), cudaMemcpyDeviceToDevice, s));
        ops::increment_i32_scalar(ar_position, s);
    }
}

namespace {

// The per-sequence control tensors of one batched prefill member, which its card's active
// pointers name while the call runs.
struct PrefillBatchBinding {
    Tensor positions;
    Tensor rope_positions;
    Tensor kv_table_row;
    ops::CausalAttentionExecutionEnvelope envelope{};
    Tensor x;
    std::int32_t offset = 0;
};

} // namespace

runtime::ExecutionTiming
TextContext::prefill_batch(std::span<const PrefillBatchMember> members) {
    runtime::ExecutionTimingRecorder timing;
    if (members.empty() || members.size() > kMaximumConcurrency) {
        throw std::invalid_argument("batched prefill needs one to eight members");
    }
    if (members.front().card == nullptr) {
        throw std::invalid_argument("batched prefill member has no card");
    }
    TextContext& lead = *members.front().card;
    std::int64_t total = 0;
    bool any_rope_delta = false;
    for (const PrefillBatchMember& member : members) {
        if (member.card == nullptr) {
            throw std::invalid_argument("batched prefill member has no card");
        }
        const TextContext& card = *member.card;
        if (&card.ctx_ != &lead.ctx_ || &card.work_ != &lead.work_ ||
            &card.parameters_ != &lead.parameters_ || &card.io_ != &lead.io_) {
            throw std::logic_error("batched prefill members do not share one device context");
        }
        const std::uint64_t end = static_cast<std::uint64_t>(card.text_kv_base_) + member.length;
        if (member.length == 0 || member.length > card.prefill_chunk_ ||
            end > member.prompt_ids.size() ||
            end > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("batched prefill member is outside its prompt");
        }
        if (member.finalize_at_end != (end == member.prompt_ids.size())) {
            throw std::invalid_argument("batched prefill finalizes exactly at the prompt's end");
        }
        if ((card.prefill_slice_ != nullptr && card.prefill_slice_->count > 1) ||
            card.stage_runtime_ != nullptr || card.parameters_.text.split_execution() ||
            card.steering_rows_.data != nullptr || card.lora_.any() || card.logprobs_ != nullptr ||
            card.prefill_gpu_timer_ != nullptr) {
            throw std::logic_error("batched prefill member uses a solo-only feature");
        }
        const std::int64_t split = card.prefill_split_frontier_;
        if (split > static_cast<std::int64_t>(card.text_kv_base_) &&
            split < static_cast<std::int64_t>(end)) {
            throw std::logic_error("batched prefill member runs past its split frontier");
        }
        if (card.prefill_hidden_.data == nullptr || card.prefill_hidden_.ne[1] <
                                                         static_cast<std::int32_t>(member.length)) {
            throw std::logic_error("batched prefill member's hidden window is too narrow");
        }
        const bool mtp = card.mtp_enabled() && card.io_.mtp.has_value();
        if (member.finalize_at_end &&
            (member.host_token == nullptr ||
             (mtp && card.mtp_proposal_extent_ != 0 && member.host_drafts == nullptr))) {
            throw std::invalid_argument("batched prefill member has no host destination");
        }
        if (mtp && card.mtp_proposal_extent_ >
                       static_cast<std::uint32_t>(card.io_.mtp->draft_tokens.ne[0])) {
            throw std::logic_error("MTP proposal extent exceeds the configured draft window");
        }
        total += member.length;
        any_rope_delta = any_rope_delta || card.rope_delta_ != 0;
    }
    if (total > static_cast<std::int64_t>(lead.prefill_chunk_)) {
        throw std::invalid_argument("batched prefill exceeds one prefill chunk");
    }

    cudaStream_t s       = lead.ctx_.stream;
    WorkspaceArena& work = lead.work_;
    const auto columns   = static_cast<std::int32_t>(total);
    std::vector<PrefillBatchBinding> bindings(members.size());

    // Every card's bindings and split state go back to idle however the call ends.
    struct Restore {
        std::span<const PrefillBatchMember> members;
        ~Restore() {
            for (const PrefillBatchMember& member : members) {
                TextContext& card                       = *member.card;
                card.active_cache_positions_            = nullptr;
                card.active_rope_positions_             = nullptr;
                card.active_kv_table_rows_              = nullptr;
                card.active_causal_attention_envelope_  = nullptr;
                card.layer_ready_                       = {};
                card.prefill_split_frontier_            = -1;
                card.prefill_state_split_frontier_      = -1;
                card.prefill_state_split_boundaries_    = {};
                card.active_state_split_column_         = -1;
                card.active_state_cut_count_            = 0;
            }
        }
    } restore{members};

    try {
        work.reset();
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(columns));
        const auto roots = workspace::text_prefill_roots(work, lead.config_, columns,
                                                         any_rope_delta ? 1 : 0, 0, false);
        std::vector<std::int32_t> ids;
        std::vector<std::int32_t> kv_rows;
        ids.reserve(static_cast<std::size_t>(columns));
        kv_rows.reserve(members.size());
        std::int32_t offset = 0;
        for (std::size_t i = 0; i < members.size(); ++i) {
            const PrefillBatchMember& member = members[i];
            const auto begin = member.prompt_ids.begin() + member.card->text_kv_base_;
            ids.insert(ids.end(), begin, begin + member.length);
            kv_rows.push_back(member.kv_table_row);
            bindings[i].offset = offset;
            offset += static_cast<std::int32_t>(member.length);
        }
        Tensor ids_device = roots.ids;
        copy_i32(ids.data(), ids_device, s);
        Tensor kv_rows_device =
            work.alloc(DType::I32, {static_cast<std::int32_t>(members.size())});
        copy_i32(kv_rows.data(), kv_rows_device, s);

        Tensor x = roots.residual;
        embed_tokens(ids_device, *lead.embed_, x, s);
        lead.glimmer_embedding_norm(x, s);

        for (std::size_t i = 0; i < members.size(); ++i) {
            const PrefillBatchMember& member = members[i];
            TextContext& card                = *member.card;
            PrefillBatchBinding& binding     = bindings[i];
            const auto length = static_cast<std::int32_t>(member.length);
            const auto base   = static_cast<std::int32_t>(card.text_kv_base_);
            binding.positions = roots.positions.slice(0, binding.offset, length);
            ops::fill_i32_positions(binding.positions, base, s);
            binding.rope_positions = binding.positions;
            if (any_rope_delta) {
                // The batch's RoPE runs once over roots.rope_positions, so every member fills its
                // share, an offset of zero included. io_.rope_delta is shared: each member's
                // offset runs before the next one sets it.
                ops::set_i32_scalar(card.io_.rope_delta, card.rope_delta_, s);
                binding.rope_positions = roots.rope_positions.slice(0, binding.offset, length);
                ops::offset_i32_positions(binding.positions, card.io_.rope_delta,
                                          binding.rope_positions, s);
            }
            binding.kv_table_row = kv_rows_device.slice(0, static_cast<std::int32_t>(i), 1);
            const auto visible   = static_cast<std::uint32_t>(base + length);
            binding.envelope     = {visible, visible};
            binding.x            = x.slice(1, binding.offset, length);
            card.active_cache_positions_           = &binding.positions;
            card.active_rope_positions_            = &binding.rope_positions;
            card.active_kv_table_rows_             = &binding.kv_table_row;
            card.active_causal_attention_envelope_ = &binding.envelope;
            card.bind_state_split(base, length);
        }

        // Every member's RoPE positions, in batch order (the joint attention input's RoPE).
        const Tensor batch_rope_positions = any_rope_delta ? roots.rope_positions : roots.positions;
        const TextParameters& text  = lead.parameters_.text;
        const std::uint32_t first   = text.stage_begin[0];
        const std::uint32_t end     = text.stage_end(0);
        const GlimmerLoop glimmer_loop(lead, work, x.ne[1]);
        for (std::uint32_t layer = first; layer < end; ++layer) {
            const auto& block  = text.layers[layer];
            const bool full    = lead.config_.layer_types[layer] == MixerKind::FullAttention;
            const auto compact = dimension(lead.config_.compact_layer_indices[layer]);
            nvtx::ScopedRange layer_range(full ? nvtx::Name::PrefillLayerFull
                                               : nvtx::Name::PrefillLayerGdn,
                                          full ? nvtx::Category::Attention : nvtx::Category::Gdn,
                                          layer);
            try {
                // The mixer's projections run once over every member's columns (one read of the
                // weights); only the attention and the GDN convolution and recurrence, which
                // carry each sequence's own state, run per member.
                auto mixer_scope = work.scope();
                for (std::size_t i = 0; i < members.size(); ++i) {
                    TextContext& card = *members[i].card;
                    card.lora_layer_  = layer;
                    if (full && compact < static_cast<std::int32_t>(card.layer_ready_.size())) {
                        CUDA_CHECK(cudaStreamWaitEvent(
                            s, card.layer_ready_[static_cast<std::size_t>(compact)], 0));
                    }
                }
                if (full) {
                    AttentionInputs inputs;
                    {
                        ScopedValue<const Tensor*> rope(lead.active_rope_positions_,
                                                        &batch_rope_positions);
                        inputs = lead.attention_inputs(block, x, true, static_cast<int>(layer));
                    }
                    Tensor a = inputs.attention.view(
                        {dimension(lead.config_.attention->head_dim),
                         dimension(lead.config_.attention->num_attention_heads), columns});
                    for (std::size_t i = 0; i < members.size(); ++i) {
                        const auto first = bindings[i].offset;
                        const auto count = static_cast<std::int32_t>(members[i].length);
                        auto scope       = work.scope();
                        members[i].card->attention_core(compact, inputs.query.slice(2, first, count),
                                                        inputs.key.slice(2, first, count),
                                                        inputs.value.slice(2, first, count),
                                                        a.slice(2, first, count));
                    }
                    lead.attention_output(block, inputs.gate, a, x, Phase::Prefill, inputs.output);
                } else {
                    const auto& gdn = std::get<GdnParameters>(block.mixer);
                    const GdnColumns all = lead.gdn_columns(block, x, Phase::Prefill);
                    for (std::size_t i = 0; i < members.size(); ++i) {
                        GdnColumns own = all.slice(bindings[i].offset,
                                                   static_cast<std::int32_t>(members[i].length));
                        auto scope = work.scope();
                        members[i].card->gdn_sequence(gdn, compact, own);
                    }
                    lead.gdn_output(block, all.output, all.gate, x, compact, Phase::Prefill);
                }
            } catch (const std::exception& error) {
                throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                         " batched prefill columns=" + std::to_string(columns) +
                                         ": " + error.what());
            }
            try {
                nvtx::ScopedRange range(nvtx::Name::PrefillPostMixer, nvtx::Category::PostMixer,
                                        layer);
                auto scope       = work.scope();
                lead.lora_layer_ = layer;
                lead.mlp_tail(block, x, Phase::Prefill,
                              layer + 1 < end ? lead.next_projection_hints(static_cast<int>(layer))
                                              : ops::SparseMoeHints{},
                              lead.glimmer_next_input_norm(layer, end));
            } catch (const std::exception& error) {
                throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                         " batched prefill columns=" + std::to_string(columns) +
                                         ": " + error.what());
            }
        }

        for (std::size_t i = 0; i < members.size(); ++i) {
            const PrefillBatchMember& member = members[i];
            TextContext& card                = *member.card;
            const PrefillBatchBinding& binding = bindings[i];
            const auto length = static_cast<std::int32_t>(member.length);
            const auto base   = static_cast<std::int32_t>(card.text_kv_base_);
            auto tail_scope   = work.scope();
            // The MTP draft steps offset their positions by io_.rope_delta: this member's own.
            ops::set_i32_scalar(card.io_.rope_delta, card.rope_delta_, s);
            Tensor xf         = matrix_window(card.prefill_hidden_, length);
            ops::rmsnorm(binding.x, *card.final_norm_, card.config_.rms_norm_eps, !card.config_.glimmer && !card.config_.minicpm5, xf, s);
            if (member.finalize_at_end) { card.sample_prompt_end(xf.slice(1, length - 1, 1), base + length); }
            const bool mtp = card.mtp_enabled() && card.io_.mtp.has_value();
            if (mtp) {
                // The MTP attention reads and writes the row in io_.backend_kv_table_row, which
                // the round's cards share: set it to this member's own, as its solo step does.
                if (member.backend_kv_table_row < 0) {
                    throw std::logic_error("batched prefill member with MTP has no MTP KV row");
                }
                ops::set_i32_scalar(card.io_.backend_kv_table_row, member.backend_kv_table_row, s);
                const qwen3_5::MtpAlignmentWindow window = qwen3_5::plan_mtp_alignment_window(
                    static_cast<std::uint32_t>(member.prompt_ids.size()), card.text_kv_base_,
                    member.length);
                const int prompt_columns =
                    length - static_cast<int>(window.final_column_uses_generated_token);
                Tensor mtp_ids = work.alloc(DType::I32, {length});
                if (prompt_columns != 0) {
                    Tensor prompt_mtp_ids = mtp_ids.slice(0, 0, prompt_columns);
                    copy_i32(member.prompt_ids.data() + window.shifted_embedding_begin,
                             prompt_mtp_ids, s);
                }
                if (window.final_column_uses_generated_token) {
                    Tensor generated = mtp_ids.slice(0, length - 1, 1);
                    CUDA_CHECK(cudaMemcpyAsync(generated.data, card.io_.token.data,
                                               sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
                }
                card.mtp_prompt_tail(mtp_ids, xf, nullptr, binding.positions,
                                     binding.rope_positions, binding.envelope,
                                     member.finalize_at_end, base + length);
            }
            if (Tensor* checkpoint = card.rewrite_checkpoint_hidden_output_) {
                const std::int64_t split = card.prefill_split_frontier_ - base;
                std::int32_t column      = -1;
                if (card.active_state_split_column_ > 0) {
                    column = card.active_state_split_column_ - 1;
                } else if (split == length) {
                    column = length - 1;
                }
                if (column >= 0) {
                    require_tensor_shape(*checkpoint, DType::BF16,
                                         {dimension(card.config_.hidden_size), 1},
                                         "rewrite checkpoint hidden output");
                    const Tensor hidden = xf.slice(1, column, 1);
                    CUDA_CHECK(cudaMemcpyAsync(checkpoint->data, hidden.data, hidden.bytes(),
                                               cudaMemcpyDeviceToDevice, s));
                }
            }
            if (member.finalize_at_end) {
                // io_.token and the draft window are shared: copy them out before the next member.
                CUDA_CHECK(cudaMemcpyAsync(member.host_token, card.io_.token.data,
                                           sizeof(std::int32_t), cudaMemcpyDeviceToHost, s));
                if (mtp && card.mtp_proposal_extent_ != 0) {
                    CUDA_CHECK(cudaMemcpyAsync(member.host_drafts, card.io_.mtp->draft_tokens.data,
                                               card.mtp_proposal_extent_ * sizeof(std::int32_t),
                                               cudaMemcpyDeviceToHost, s));
                }
            }
        }
    } catch (...) {
        work.reset();
        throw;
    }
    timing.begin_wait();
    lead.ctx_.synchronize();
    timing.end_wait();
    work.reset();
    return timing.finish();
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              std::span<const std::int32_t> rope_positions) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin, rope_positions};
    NullTap tap;
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              DFlashFeatureSink& sink,
                                              std::span<const std::int32_t> rope_positions) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin, rope_positions};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    NullTap tap;
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk_pipelined(std::span<const int> full_ids,
                                                        std::uint32_t begin,
                                                        std::uint32_t nominal_length,
                                                        PrefillPipelineRecord& record,
                                                        std::span<const std::int32_t> rope_positions) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("pipelined text prefill chunk is outside the prompt");
    }
    record.tokens        = 0;
    record.text_base     = 0;
    record.captured_mask = 0;
    record.dflash        = false;
    const TextPrefill text_prefill{full_ids, begin, rope_positions};
    NullTap tap;
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, tap, false,
                        &record);
}

PrefillChunkResult TextContext::prefill_chunk_pipelined(std::span<const int> full_ids,
                                                        std::uint32_t begin,
                                                        std::uint32_t nominal_length,
                                                        DFlashFeatureSink& sink,
                                                        PrefillPipelineRecord& record,
                                                        std::span<const std::int32_t> rope_positions) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("pipelined text prefill chunk is outside the prompt");
    }
    record.tokens        = 0;
    record.text_base     = 0;
    record.captured_mask = 0;
    const TextPrefill text_prefill{full_ids, begin, rope_positions};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        false, &record);
}

template <class Tap>
PrefillChunkResult TextContext::finish_prefill_pipeline_impl(Tap& tap, PrefillPipelineRecord& record,
                                                             bool finalize_at_end) {
    if (stage_runtime_ == nullptr) {
        throw std::logic_error("pipelined prefill finish needs a stage runtime");
    }
    if (record.tokens == 0 || record.tokens > prefill_chunk_) {
        throw std::logic_error("pipelined prefill finish has an invalid chunk width");
    }
    if (prefill_split_frontier_ >= 0 || prefill_state_split_frontier_ >= 0 ||
        rewrite_checkpoint_hidden_output_ != nullptr) {
        throw std::logic_error("pipelined prefill finish does not carry checkpoints");
    }
    const int T              = static_cast<int>(record.tokens);
    const std::uint32_t base = record.text_base;
    runtime::ExecutionTimingRecorder timing;
    work_.reset();
    if (prefill_gpu_timer_ && finalize_at_end) { prefill_gpu_timer_->start(); }
    {
        ScopedDeviceRank rank_guard(ctx_, 0);
        ScopedArenaRank arena_guard(work_, 0);
        cudaStream_t s = ctx_.stream_for_rank(0);
        Tensor x;
        if (finalize_at_end) {
            x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), T});
        }
        finish_staged_tail(finalize_at_end ? &x : nullptr, tap, record.slot, finalize_at_end);
        if constexpr (requires { tap.verify_captured(); }) { tap.verify_captured(); }
        if (finalize_at_end) {
            const int base_i = static_cast<int>(base);
            Tensor xf = prefill_hidden_.data != nullptr
                            ? matrix_window(prefill_hidden_, T)
                            : work_.alloc(DType::BF16, {dimension(config_.hidden_size), T});
            ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps,
                         !config_.glimmer && !config_.minicpm5, xf, s);
            sample_prompt_end(xf.slice(1, T - 1, 1), base_i + T);
            if (mtp_enabled() && io_.mtp.has_value()) {
                throw std::logic_error("pipelined prefill does not carry MTP");
            }
        }
        if constexpr (requires { tap.consume_prefill_chunk(std::int32_t{}, false); }) {
            work_.reset();
            tap.consume_prefill_chunk(T, false);
        }
    }
    if (finalize_at_end) {
        if (prefill_gpu_timer_) { prefill_gpu_timer_->record_stop(); }
        timing.begin_wait();
        ctx_.synchronize();
        timing.end_wait();
        if (prefill_gpu_timer_) {
            timing.include({.gpu_elapsed_ns = static_cast<std::uint64_t>(
                                static_cast<double>(prefill_gpu_timer_->elapsed_ms()) * 1.0e6 +
                                0.5)});
        }
        work_.reset();
    }
    return PrefillChunkResult{.processed_tokens = record.tokens,
                              .finalized        = finalize_at_end,
                              .timing           = timing.finish()};
}

PrefillChunkResult TextContext::finish_prefill_pipeline(PrefillPipelineRecord& record,
                                                        bool finalize_at_end) {
    NullTap tap;
    return finish_prefill_pipeline_impl(tap, record, finalize_at_end);
}

PrefillChunkResult TextContext::finish_prefill_pipeline(DFlashFeatureSink& sink,
                                                        PrefillPipelineRecord& record,
                                                        bool finalize_at_end) {
    return finish_prefill_pipeline_impl(sink, record, finalize_at_end);
}

PrefillChunkResult TextContext::scout_chunk(const TextPrefill& prompt, std::uint32_t u_begin,
                                            std::uint32_t begin, std::uint32_t len,
                                            std::uint32_t filter_layer, ScoutScratch& scratch) {
    runtime::ExecutionTimingRecorder timing;
    if (prompt.token_ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("scout prompt token count exceeds int32");
    }
    const auto prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (len == 0 || begin < u_begin || begin >= prompt_tokens || len > prompt_tokens - begin) {
        throw std::invalid_argument("scout chunk is outside the uncached span");
    }
    if (begin != text_kv_base_) {
        throw std::invalid_argument("scout chunk does not start at its KV base");
    }
    const bool explicit_positions = !prompt.rope_positions.empty();
    if (explicit_positions && prompt.rope_positions.size() < prompt.token_ids.size()) {
        throw std::invalid_argument("scout RoPE positions do not cover the prompt");
    }
    if (parameters_.text.split_execution()) {
        throw std::logic_error("the scout runs on a single device only");
    }
    if (filter_layer >= parameters_.text.layers.size() ||
        config_.layer_types[filter_layer] != MixerKind::FullAttention) {
        throw std::invalid_argument("scout filter layer is not a full-attention layer");
    }
    const std::uint32_t span     = prompt_tokens - u_begin;
    const std::int32_t head_dim  = dimension(config_.attention->head_dim);
    const std::int32_t q_heads   = dimension(config_.attention->num_attention_heads);
    const std::int32_t kv_heads  = dimension(config_.attention->num_key_value_heads);
    const Tensor& keys_root      = scratch.filter_keys;
    const Tensor& queries_root   = scratch.last_queries;
    const Tensor& scores_root    = scratch.scores;
    if (keys_root.dtype != DType::BF16 || keys_root.ne[0] != head_dim ||
        keys_root.ne[1] != kv_heads || keys_root.ne[2] < 0 ||
        static_cast<std::uint32_t>(keys_root.ne[2]) < span || keys_root.ne[3] != 1 ||
        !keys_root.is_contiguous() || keys_root.data == nullptr) {
        throw std::invalid_argument("scout filter keys do not hold the uncached span");
    }
    if (scores_root.dtype != DType::FP32 || scores_root.ne[0] < 0 ||
        static_cast<std::uint32_t>(scores_root.ne[0]) < span || scores_root.ne[1] != 1 ||
        !scores_root.is_contiguous() || scores_root.data == nullptr) {
        throw std::invalid_argument("scout scores do not hold the uncached span");
    }
    if (queries_root.dtype != DType::BF16 || queries_root.ne[0] != head_dim ||
        queries_root.ne[1] != q_heads || queries_root.ne[2] <= 0 || queries_root.ne[3] != 1 ||
        !queries_root.is_contiguous() || queries_root.data == nullptr) {
        throw std::invalid_argument("scout query rows are invalid");
    }
    const auto query_rows = static_cast<std::uint32_t>(queries_root.ne[2]);
    // The int4 scout (--lossy-prefill-scout-a4) runs its own copies of layers [0, filter_layer],
    // which carry ops::LinearPolicy::ScoutA4Int; the int8 scout runs the model's own.
    if (!scratch.a4_layers.empty() && scratch.a4_layers.size() != filter_layer + 1) {
        throw std::invalid_argument("scout int4 layers do not end at the filter layer");
    }
    struct ScopedScoutLayers {
        std::span<const BlockParameters>& slot;
        ~ScopedScoutLayers() { slot = {}; }
    } scoped_scout_layers{scout_layers_};
    scout_layers_ = scratch.a4_layers;
    const BlockParameters& filter_block =
        scratch.a4_layers.empty() ? parameters_.text.layers[filter_layer]
                                  : scratch.a4_layers[filter_layer];

    cudaStream_t s           = ctx_.stream;
    const int T              = static_cast<int>(std::min(len, prefill_chunk_));
    const auto begin_i       = static_cast<std::int32_t>(begin);
    const bool ends_prompt   = begin + static_cast<std::uint32_t>(T) == prompt_tokens;
    work_.reset();
    if (prefill_gpu_timer_) { prefill_gpu_timer_->start(); }
    {
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(T));
        ops::set_i32_scalar(io_.rope_delta, rope_delta_, s);
        const std::int32_t rope_axes = explicit_positions || rope_delta_ != 0 ? 1 : 0;
        const auto roots = workspace::text_prefill_roots(work_, config_, T, rope_axes, 0, false);
        Tensor ids_device = roots.ids;
        copy_i32(prompt.token_ids.data() + begin, ids_device, s);
        Tensor positions = roots.positions;
        ops::fill_i32_positions(positions, begin_i, s);
        Tensor rope_positions = positions;
        if (explicit_positions) {
            rope_positions = roots.rope_positions;
            copy_i32(prompt.rope_positions.data() + begin, rope_positions, s);
        } else if (rope_delta_ != 0) {
            rope_positions = roots.rope_positions;
            ops::offset_i32_positions(positions, io_.rope_delta, rope_positions, s);
        }
        ScopedPositions scoped_cache(active_cache_positions_, positions);
        ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
        const auto visible = static_cast<std::uint32_t>(begin_i + T);
        const ops::CausalAttentionExecutionEnvelope chunk_envelope{visible, visible};
        ScopedEnvelope scoped_envelope(active_causal_attention_envelope_, chunk_envelope);

        Tensor x = roots.residual;
        embed_tokens(ids_device, *embed_, x, s);
        glimmer_embedding_norm(x, s);
        for (const cudaEvent_t event : layer_ready_) { CUDA_CHECK(cudaStreamWaitEvent(s, event, 0)); }
        layer_ready_ = {};
        NullTap tap;
        run_stage_layers(0, x, Phase::Prefill, tap, 0, filter_layer);

        nvtx::ScopedRange filter_range(nvtx::Name::PrefillAttention, nvtx::Category::Attention,
                                       filter_layer);
        try {
            auto scope                   = work_.scope();
            lora_layer_                  = filter_layer;
            const AttentionInputs inputs = attention_inputs(filter_block, x);
            Tensor keys = keys_root.slice(2, static_cast<std::int32_t>(begin - u_begin), T);
            if (!inputs.key.is_contiguous() || inputs.key.bytes() != keys.bytes()) {
                throw std::logic_error("scout keys do not match their scratch rows");
            }
            CUDA_CHECK(cudaMemcpyAsync(keys.data, inputs.key.data, keys.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
            const qwen3_5::detail::ScoutQueryRows rows = qwen3_5::detail::scout_query_rows(
                u_begin, prompt_tokens, query_rows, begin, static_cast<std::uint32_t>(T));
            if (rows.count != 0) {
                Tensor target = queries_root.slice(2, static_cast<std::int32_t>(rows.row),
                                                   static_cast<std::int32_t>(rows.count));
                const Tensor source =
                    inputs.query.slice(2, static_cast<std::int32_t>(rows.chunk_offset),
                                       static_cast<std::int32_t>(rows.count));
                if (!source.is_contiguous() || source.bytes() != target.bytes()) {
                    throw std::logic_error("scout queries do not match their scratch rows");
                }
                CUDA_CHECK(cudaMemcpyAsync(target.data, source.data, target.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
            if (ends_prompt) {
                const auto count =
                    qwen3_5::detail::scout_query_row_count(u_begin, prompt_tokens, query_rows);
                const Tensor q = queries_root.slice(2, 0, static_cast<std::int32_t>(count));
                const Tensor k = keys_root.slice(2, 0, static_cast<std::int32_t>(span));
                Tensor out     = scores_root.slice(0, 0, static_cast<std::int32_t>(span));
                // The model's attention scale, as attn_mix applies it.
                ops::attention_key_mass(
                    q, k,
                    static_cast<float>(1.0 /
                                       std::sqrt(static_cast<double>(config_.attention->head_dim))),
                    out, work_, s);
            }
        } catch (const std::exception& error) {
            throw std::runtime_error("text/layers/" + std::to_string(filter_layer) +
                                     " scout filter columns=" + std::to_string(T) + ": " +
                                     error.what());
        }
    }
    if (prefill_gpu_timer_) { prefill_gpu_timer_->record_stop(); }
    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    if (prefill_gpu_timer_) {
        timing.include({.gpu_elapsed_ns = static_cast<std::uint64_t>(
                            static_cast<double>(prefill_gpu_timer_->elapsed_ms()) * 1.0e6 + 0.5)});
    }
    work_.reset();
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(T),
                              .finalized        = ends_prompt,
                              .timing           = timing.finish()};
}

} // namespace ninfer::models::qwen3_5::execution
