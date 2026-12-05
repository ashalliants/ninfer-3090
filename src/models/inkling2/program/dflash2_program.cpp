// Written for NInfer-3090. See dflash2_program.h.

#include "models/inkling2/program/dflash2_program.h"

#include "ninfer/ops/cast.h"
#include "ninfer/ops/fp32_rows.h"
#include "ninfer/ops/projection_fp32.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

constexpr std::size_t kAlign = 256;

std::size_t padded(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

std::int32_t i32(std::uint64_t v) { return static_cast<std::int32_t>(v); }

dflash2::Target target_of(const TextConfig& text) { return {text.hidden_size, text.vocab_size, text.unpadded_vocab_size}; }

} // namespace

std::unique_ptr<DFlash2Release> load_dflash2_release(const std::filesystem::path& directory, const TextConfig& text) {
    auto release           = DFlash2Release::load(directory, target_of(text));
    const DFlash2Config& c = release->config();
    // As DSpark's (config.cpp): the last tap is the final normed state, which the drafter's fusion expects.
    if (c.target_visits.back() != text.num_layer_visits) {
        throw std::invalid_argument("--draft-model: the last tap must be the final state (target_layer_ids ending in " +
                                    std::to_string(text.num_layer_visits) + ")");
    }
    if (c.final_logit_softcap <= 0) { throw std::invalid_argument("--draft-model: Inkling-2's drafter caps its selector (final_logit_softcapping)"); }
    return release;
}

std::size_t DFlash2Program::workspace_bytes(const Model& model, const DFlash2Config& config, std::int32_t max_chunk) {
    return dflash2::Program::workspace_bytes(config, target_of(model.config()), max_chunk);
}

DFlash2Program::DFlash2Program(const Model& model, const DFlash2Release& release, std::int32_t max_context, std::int32_t max_chunk,
                               cudaStream_t stream, const ops::Q8Weight* head_q8, bool kv_fp16, bool head_copy, DeviceSpan workspace)
    : model_(model) {
    if (max_chunk > max_context) { throw std::invalid_argument("inkling2 dflash2: max_chunk must be at most max_context"); }
    const TextConfig& text = model.config();
    const std::int32_t h = i32(text.hidden_size), v = i32(text.vocab_size);
    // The head the base logits read (as DSparkProgram's).
    const Tensor head = model.tensor(model.weights().head, {h, v});
    if (head_q8 != nullptr) {
        head_q8_ = *head_q8;
    } else if (!head_copy) {
        head_bf16_ = ops::DenseMatrix{head.data, QType::BF16, v, h};
    } else {
        const std::size_t codes = padded(std::size_t(v) * h / 2);
        head_memory_ = DeviceBuffer(codes + std::size_t(v) * (h / 32) * 2);
        head_q4_     = ops::Q4Matrix{head_memory_.p, static_cast<std::byte*>(head_memory_.p) + codes, v, h};
        ops::quantize_q4_rows(head, head_memory_.p, static_cast<std::byte*>(head_memory_.p) + codes, stream);
    }
    dflash2::TargetHooks hooks;
    // The block's embeddings: the target's, normed by its embedding norm.
    hooks.embed = [this](const Tensor& ids, Tensor& out, DeviceArena&, cudaStream_t s) {
        const TextConfig& c     = model_.config();
        const Tensor table      = model_.tensor(model_.weights().embedding, {i32(c.hidden_size), i32(c.vocab_size)});
        const Tensor embed_norm = model_.tensor(model_.weights().embedding_norm, {i32(c.hidden_size)});
        ops::embedding_bf16_fp32(ids, table, out, s);
        ops::rmsnorm_fp32(out, &embed_norm, c.rms_norm_eps, out, s);
    };
    hooks.head = [this](const Tensor& x, Tensor& logits, DeviceArena& work, cudaStream_t s) {
        if (head_q4_.codes != nullptr) {
            const std::size_t bytes = ops::a8_columns_bytes(i32(x.ne[0]), i32(x.ne[1]));
            Tensor storage          = work.alloc(DType::U8, {i32(bytes)});
            ops::dense_projection_a8q4_fp32(ops::a8_quantize_fp32(x, storage.data, bytes, s), head_q4_, logits, s);
        } else if (head_q8_.values != nullptr) {
            Tensor xb = work.alloc(DType::BF16, {i32(x.ne[0]), i32(x.ne[1])});
            ops::cast_fp32_to_bf16(x, xb, s);
            ops::projection_q8_fp32(xb, std::span<const ops::Q8Weight>(&head_q8_, 1), logits, s);
        } else {
            ops::dense_projection_fp32(x, head_bf16_, nullptr, logits, s);
        }
    };
    program_ = std::make_unique<dflash2::Program>(release, target_of(text), std::move(hooks), max_chunk, stream, kv_fp16, workspace);
}

void DFlash2Program::save(Snapshot& snapshot) {
    program_->save(snapshot.memory);
    snapshot.position = program_->position();
}

void DFlash2Program::save_async(Snapshot& snapshot, cudaStream_t copy) {
    program_->save_async(snapshot.memory, copy);
    snapshot.position = program_->position();
}

void DFlash2Program::restore(const Snapshot& snapshot) {
    if (snapshot.position < 0) { throw std::invalid_argument("dflash2: an empty snapshot"); }
    program_->restore(snapshot.memory, {snapshot.position, 0});
}

} // namespace ninfer::models::inkling2
