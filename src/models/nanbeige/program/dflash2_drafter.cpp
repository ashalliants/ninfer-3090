// Written for NInfer-3090. See dflash2_drafter.h.

#include "models/nanbeige/program/dflash2_drafter.h"

#include "core/weight_view.h"
#include "models/nanbeige/program/dflash2_history.h"

#include "ninfer/ops/cast.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/projection_fp32.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::nanbeige {
namespace {

std::int32_t i32(std::uint64_t v) { return static_cast<std::int32_t>(v); }


// The FP32 projection op (ninfer::ops::projection_fp32 takes the same operands).
inline void project_fp32(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream) {
    const Tensor* weights[] = {&w};
    ops::projection_fp32(x, std::span<const Tensor* const>(weights, 1), out, stream);
}

dflash2::Target target_of(const TextConfig& c, std::int32_t token_domain) {
    return {c.hidden_size, c.vocab_size, static_cast<std::uint32_t>(token_domain)};
}

// The most positions one extend takes: the taps arrive in pieces of this many (the program's
// workspace scales with it).
constexpr std::int32_t kExtendChunk = 512;

bool kv_fp16_env() {
    const char* env = std::getenv("NINFER_DFLASH2_KV_FP16");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

} // namespace

void DFlash2Drafter::check(const dflash2::Config& release, const TextConfig& config) {
    if (release.hidden_size != config.hidden_size) {
        throw std::invalid_argument("--draft-model: hidden_size differs from the model's");
    }
    for (const std::uint32_t id : release.target_visits) {
        if (id >= config.num_layer_visits) {
            throw std::invalid_argument("--draft-model: target_layer_ids must be below " +
                                        std::to_string(config.num_layer_visits) +
                                        " (this model's layer visits)");
        }
    }
}

std::size_t DFlash2Drafter::device_bytes(const dflash2::Config& release,
                                         const TextConfig& config, std::int32_t token_domain) {
    return dflash2::Program::device_bytes(release, target_of(config, token_domain), kExtendChunk,
                                          kv_fp16_env(), false);
}

DFlash2Drafter::DFlash2Drafter(const dflash2::Release& release, const TextConfig& config,
                               std::int32_t token_domain, Forward& forward, const Model& model,
                               cudaStream_t stream, bool use_cuda_graph, std::uint32_t slot)
    : forward_(forward),
      slot_(slot),
      model_(model),
      hidden_(i32(config.hidden_size)),
      window_(i32(release.config().sliding_window)) {
    const dflash2::Config& c = release.config();
    check(c, config);
    if (forward_.drafter_taps_slot(slot_).size() != c.target_visits.size()) {
        throw std::invalid_argument(
            "--draft-model: the forward's taps do not match the release's target_layer_ids");
    }
    dflash2::TargetHooks hooks;
    // The block's embeddings: the model's own token embedding (no norm applied by the release).
    hooks.embed = [this](const Tensor& ids, Tensor& out, DeviceArena& work, cudaStream_t s) {
        Tensor bf16 = work.alloc(DType::BF16, {hidden_, ids.ne[0]});
        ops::embedding(ids,
                       native_weight(model_.weight(model_.weights().token_embedding).view), bf16, s);
        ops::cast_bf16_to_fp32(bf16, out, s);
    };
    // The head: the model's full output head. Encoded artifacts (NB-018) store it as GGML blocks:
    // route through ops::linear + cast, since weight_tensor throws on encoded tensors.
    hooks.head = [this](const Tensor& x, Tensor& logits, DeviceArena& work, cudaStream_t s) {
        Tensor xb = work.alloc(DType::BF16, {i32(x.ne[0]), i32(x.ne[1])});
        ops::cast_fp32_to_bf16(x, xb, s);
        const TextConfig& mc = model_.config();
        const Weight head = native_weight(model_.weight(model_.weights().output_head).view);
        if (head.layout == QuantLayout::GgmlBlocks) {
            Tensor lb = work.alloc(DType::BF16, {i32(mc.vocab_size), i32(x.ne[1])});
            ops::linear(xb, head, lb, ops::LinearPolicy::AllowA8, work, s);
            ops::cast_bf16_to_fp32(lb, logits, s);
        } else {
            project_fp32(
                xb,
                weight_tensor(model_.weight(model_.weights().output_head).view,
                              {i32(mc.hidden_size), i32(mc.vocab_size)}),
                logits, s);
        }
    };
    program_ = std::make_unique<dflash2::Program>(release, target_of(config, token_domain),
                                                  std::move(hooks), kExtendChunk, stream,
                                                  kv_fp16_env(), DeviceSpan{}, use_cuda_graph);
}

DFlash2Drafter::~DFlash2Drafter() = default;

void DFlash2Drafter::commit(std::span<const std::int32_t> history, std::int64_t begin,
                            std::int32_t width, std::int32_t count) {
    if (count < 1 || count > width || begin + count > static_cast<std::int64_t>(history.size())) {
        throw std::logic_error("nanbeige dflash2: a commit outside its call");
    }
    const std::int32_t kept    = std::min(width, window_);
    const std::int64_t first_tapped = begin + width - kept;
    const dflash2::Program::State& state = program_->state();
    if (dflash2_history::can_rewind(tokens_, history, state.first, state.position, begin, window_)) {
        program_->rewind(begin);
    } else {
        program_->restart(begin);
    }
    tokens_.resize(static_cast<std::size_t>(begin));
    std::vector<Tensor> taps(forward_.drafter_taps_slot(slot_).begin(), forward_.drafter_taps_slot(slot_).end());
    const std::int64_t from    = std::max(begin, first_tapped);
    const auto offset          = static_cast<std::int32_t>(from - first_tapped);
    const auto n               = static_cast<std::int32_t>(begin + count - from);
    if (n < 1) { throw std::logic_error("nanbeige dflash2: the taps do not hold the committed positions"); }
    for (Tensor& t : taps) { t = t.slice(1, offset, n); }
    program_->extend_last(taps, count);
    tokens_.insert(tokens_.end(), history.begin() + begin,
                   history.begin() + begin + count);
}

void DFlash2Drafter::resume(std::span<const std::int32_t> history) {
    const std::int64_t anchor = static_cast<std::int64_t>(history.size()) - 1;
    const dflash2::Program::State& state = program_->state();
    if (anchor < 1 || state.position == anchor) { return; }
    if (dflash2_history::can_rewind(tokens_, history, state.first, state.position, anchor, window_)) {
        program_->rewind(anchor);
        tokens_.resize(static_cast<std::size_t>(anchor));
    }
}

bool DFlash2Drafter::ready(std::span<const std::int32_t> history) const {
    const dflash2::Program::State& state = program_->state();
    return dflash2_history::ready(tokens_, history, state.first, state.position, window_);
}

std::vector<std::int32_t> DFlash2Drafter::draft(std::span<const std::int32_t> history,
                                                std::int32_t n, std::vector<float>* probs) {
    if (!ready(history)) {
        throw std::logic_error("nanbeige dflash2: drafting past the drafter's history");
    }
    // The draft CUDA graph (NINFER_DFLASH2_GRAPH=1) only captures with a probs sink; lend a
    // scratch buffer when the caller does not want the probabilities.
    std::vector<float> scratch;
    if (probs == nullptr) {
        scratch.assign(static_cast<std::size_t>(n), 0.0F);
        probs = &scratch;
    }
    return program_->draft(history.back(), n, nullptr, {}, probs);
}

} // namespace ninfer::models::nanbeige
