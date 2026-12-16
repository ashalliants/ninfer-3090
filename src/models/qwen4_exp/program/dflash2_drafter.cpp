// Written for NInfer-3090. See dflash2_drafter.h.

#include "models/qwen4_exp/program/dflash2_drafter.h"

#include "models/qwen4_exp/program/dflash2_history.h"

#include "ninfer/ops/cast.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4_exp {
namespace {

std::int32_t i32(std::uint64_t v) { return static_cast<std::int32_t>(v); }

dflash2::Target target_of(const TextConfig& c, std::int32_t token_domain) {
    return {c.hidden_size, c.vocab_size, static_cast<std::uint32_t>(token_domain)};
}

// The most positions one extend takes: the taps arrive in pieces of this many (the program's workspace scales with
// it; a 1,024-column prefill chunk is two pieces).
constexpr std::int32_t kExtendChunk = 512;

} // namespace

void DFlash2Drafter::check(const dflash2::Config& release, const TextConfig& config) {
    if (release.hidden_size != config.hidden_size) { throw std::invalid_argument("--draft-model: hidden_size differs from the model's"); }
    for (const std::uint32_t id : release.target_visits) {
        // Tap id is read as layer id + 1's mixed attention input, so id + 1 must be a layer.
        if (id + 1 >= config.num_hidden_layers) {
            throw std::invalid_argument("--draft-model: target_layer_ids must be below " + std::to_string(config.num_hidden_layers - 1) +
                                        " (this model's layers)");
        }
    }
}

std::size_t DFlash2Drafter::device_bytes(const dflash2::Config& release, const TextConfig& config, std::int32_t token_domain) {
    const std::size_t taps = release.target_visits.size() * std::size_t(config.hidden_size) * release.sliding_window * 4;
    const char* kv16_env   = std::getenv("NINFER_DFLASH2_KV_FP16");
    const bool kv_fp16     = kv16_env != nullptr && std::strcmp(kv16_env, "1") == 0;
    return taps + dflash2::Program::device_bytes(release, target_of(config, token_domain), kExtendChunk, kv_fp16, false);
}

DFlash2Drafter::DFlash2Drafter(const dflash2::Release& release, const TextConfig& config, std::int32_t token_domain,
                               execution::Forward& forward, cudaStream_t stream, bool use_cuda_graph)
    : forward_(forward), hidden_(i32(config.hidden_size)), window_(i32(release.config().sliding_window)) {
    const dflash2::Config& c = release.config();
    check(c, config);
    // The taps: one FP32 [H, window] per release tap, the layer after it.
    const std::size_t tap_bytes = std::size_t(hidden_) * window_ * 4;
    tap_memory_                 = DeviceBuffer(tap_bytes * c.target_visits.size());
    for (std::size_t i = 0; i < c.target_visits.size(); ++i) {
        taps_.layers.push_back(c.target_visits[i] + 1);
        taps_.out.emplace_back(static_cast<std::byte*>(tap_memory_.p) + i * tap_bytes, DType::FP32,
                               std::initializer_list<std::int32_t>{hidden_, window_});
    }
    dflash2::TargetHooks hooks;
    // The block's embeddings: the model's own (Qwen4's release applies no norm to them).
    hooks.embed = [this](const Tensor& ids, Tensor& out, DeviceArena& work, cudaStream_t s) {
        Tensor bf16 = work.alloc(DType::BF16, {hidden_, ids.ne[0]});
        forward_.embed_tokens(ids, bf16);
        ops::cast_bf16_to_fp32(bf16, out, s);
    };
    // The head: the model's full Q8_0 head by default, or the exact 90K Q8_0 draft-vocab head when
    // NINFER_DFLASH2_DRAFT_HEAD_Q8=1 (avoids IQ4_XS quantization error while reading ~2.75x fewer bytes).
    const char* q8_draft_env = std::getenv("NINFER_DFLASH2_DRAFT_HEAD_Q8");
    const bool use_draft_head = q8_draft_env != nullptr && std::strcmp(q8_draft_env, "1") == 0 &&
                                forward_.draft_head_vocab_size() > 0 && forward_.draft_head_id_map() != nullptr;
    if (use_draft_head) {
        hooks.head_vocab_size = forward_.draft_head_vocab_size();
        hooks.head_id_map     = forward_.draft_head_id_map();
        hooks.head            = [this](const Tensor& x, Tensor& logits, DeviceArena& work, cudaStream_t s) {
            Tensor xb = work.alloc(DType::BF16, {i32(x.ne[0]), i32(x.ne[1])});
            ops::cast_fp32_to_bf16(x, xb, s);
            forward_.head_draft_logits(xb, logits);
        };
    } else {
        hooks.head = [this](const Tensor& x, Tensor& logits, DeviceArena& work, cudaStream_t s) {
            Tensor xb = work.alloc(DType::BF16, {i32(x.ne[0]), i32(x.ne[1])});
            ops::cast_fp32_to_bf16(x, xb, s);
            forward_.head_logits(xb, logits);
        };
    }
    const char* kv16_env = std::getenv("NINFER_DFLASH2_KV_FP16");
    const bool kv_fp16   = kv16_env != nullptr && std::strcmp(kv16_env, "1") == 0;
    program_ = std::make_unique<dflash2::Program>(release, target_of(config, token_domain), std::move(hooks),
                                                 kExtendChunk, stream, kv_fp16, DeviceSpan{}, use_cuda_graph);
    forward_.set_drafter_taps(&taps_);
}

DFlash2Drafter::~DFlash2Drafter() { forward_.set_drafter_taps(nullptr); }

void DFlash2Drafter::commit(std::span<const std::int32_t> history, std::int64_t begin, std::int32_t width, std::int32_t count) {
    if (count < 1 || count > width || begin + count > static_cast<std::int64_t>(history.size())) {
        throw std::logic_error("qwen4 dflash2: a commit outside its call");
    }
    const std::int32_t kept = std::min(width, window_); // the call's last `kept` columns are in the taps
    const std::int64_t first_tapped = begin + width - kept;
    // Continue from `begin`: on the drafter's own history (rewinding over what it shares), or from nothing.
    const dflash2::Program::State& state = program_->state();
    if (dflash2_history::can_rewind(tokens_, history, state.first, state.position, begin, window_)) {
        program_->rewind(begin);
    } else {
        program_->restart(begin);
    }
    tokens_.resize(static_cast<std::size_t>(begin));
    // The positions before the taps' first: never read once these are committed (only with a call wider than the
    // window, whose taps then still cover the window).
    std::vector<Tensor> taps(taps_.out.begin(), taps_.out.end());
    const std::int64_t from = std::max(begin, first_tapped);
    const auto offset       = static_cast<std::int32_t>(from - first_tapped);
    const auto n            = static_cast<std::int32_t>(begin + count - from);
    if (n < 1) { throw std::logic_error("qwen4 dflash2: the taps do not hold the committed positions"); }
    for (Tensor& t : taps) { t = t.slice(1, offset, n); }
    program_->extend_last(taps, count);
    tokens_.insert(tokens_.end(), history.begin() + begin, history.begin() + begin + count);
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

std::vector<std::int32_t> DFlash2Drafter::draft(std::span<const std::int32_t> history, std::int32_t n, std::vector<float>* probs) {
    if (!ready(history)) { throw std::logic_error("qwen4 dflash2: drafting past the drafter's history"); }
    return program_->draft(history.back(), n, nullptr, {}, probs);
}

} // namespace ninfer::models::qwen4_exp
