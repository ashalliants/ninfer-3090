// Adapted from Infernix a3edb450 src/models/qwen4_exp/execution/parameters.cpp (Apache-2.0).
// Modified for NInfer-3090: see parameters.h.

#include "models/qwen4_exp/execution/parameters.h"

#include "core/weight_view.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4_exp::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    explicit Prepare(const Model& model) : model_(model) {}

    // One projection over consecutive parameters of one parent that share an input (the converter
    // packs such groups, rows in this order).
    LinearParameters linear(std::initializer_list<WeightId> ids) const {
        const auto& first = model_.weight(*ids.begin());
        return with_context(first.name, [&] {
            WeightView view;
            std::uint64_t rows = 0;
            for (const auto id : ids) {
                const auto& bound = model_.weight(id);
                if (bound.view.shape.size() != 2 || bound.view.shape[1] != first.view.shape[1] ||
                    bound.policy != first.policy) {
                    throw std::invalid_argument("joined projections need one K and one activation policy");
                }
                rows += bound.view.shape[0];
                for (const auto& part : bound.view.parts) { view.parts.push_back(part); }
            }
            view.shape = {rows, first.view.shape[1]};
            return LinearParameters{native_weight(view), first.policy};
        });
    }

    // A direct parameter as a Tensor of its reversed logical shape (the fastest axis first).
    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) { throw std::invalid_argument("direct parameter exceeds Tensor rank"); }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                const auto extent = view.shape[view.shape.size() - 1 - i];
                if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                    throw std::invalid_argument("direct parameter exceeds Tensor extent");
                }
                axes[i] = static_cast<std::int32_t>(extent);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    HyperConnectionParameters hc(const HyperConnectionWeights& w) const {
        HyperConnectionParameters out;
        out.norm    = tensor(w.norm);
        out.combine = w.inject.valid();
        out.down    = out.combine ? linear({w.down, w.inject}) : linear({w.down});
        out.up      = linear({w.up});
        return out;
    }

    // ---- the vision tower: Qwen3.5's preparation (qwen3_5/execution/parameters.cpp vision())

    ops::WeightInput input(WeightId id) const {
        const auto& bound = model_.weight(id);
        return {bound.view, bound.policy};
    }

    ops::SingleProjectionWeight projection(WeightId id) const {
        return with_context(model_.weight(id).name, [&] { return ops::prepare_linear_weight(input(id)); });
    }

    qwen3_5::execution::NormParameters norm(const VisionNormWeights& w) const {
        return {tensor(w.weight), tensor(w.bias)};
    }

    // The Q/K/V biases as one [3h] Tensor: the converter packs them into one parent.
    Tensor joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& part_view = model_.weight(id).view;
            count += weight_element_count(part_view.shape);
            for (const auto& part : part_view.parts) {
                if (!view.parts.empty() &&
                    (view.parts.back().parent != part.parent || view.parts.back().end != part.begin)) {
                    throw std::invalid_argument("Vision QKV bias: this fixed call requires a contiguous bias bank");
                }
                view.parts.push_back(part);
            }
        }
        if (count > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Vision bias exceeds Tensor extent");
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    }

    qwen3_5::execution::VisionParameters vision(const VisionWeights& w) const {
        qwen3_5::execution::VisionParameters out;
        out.patch_embedding      = projection(w.patch_embedding);
        out.patch_embedding_bias = tensor(w.patch_embedding_bias);
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{input(layer.query), input(layer.key), input(layer.value)};
                return qwen3_5::execution::VisionBlockParameters{
                    norm(layer.norm1),
                    norm(layer.norm2),
                    ops::prepare_linear_weight(qkv),
                    joined_bias({layer.query_bias, layer.key_bias, layer.value_bias}),
                    projection(layer.output),
                    projection(layer.fc1),
                    projection(layer.fc2),
                    tensor(layer.output_bias),
                    tensor(layer.fc1_bias),
                    tensor(layer.fc2_bias)};
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = projection(w.merger_fc1);
        out.merger_fc2      = projection(w.merger_fc2);
        out.merger_fc1_bias = tensor(w.merger_fc1_bias);
        out.merger_fc2_bias = tensor(w.merger_fc2_bias);
        return out;
    }

private:
    const Model& model_;
};

} // namespace

Parameters::Parameters(const Model& source) : model(source) {
    const Prepare prepare(source);
    const auto& w   = source.weights();
    token_embedding = prepare.linear({w.token_embedding}).weight;
    output_head     = prepare.linear({w.output_head}).weight;
    final_mixer     = prepare.hc(w.final_mixer);
    const auto banks = source.expert_banks();
    const std::size_t routed = source.config().moe ? w.layers.size() : 0;
    if (banks.size() != routed) { throw std::logic_error("Qwen4Exp: one expert bank per routed layer"); }
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const auto& layer = w.layers[i];
        BlockParameters out;
        out.attn_hc = prepare.hc(layer.attn_hc);
        out.mlp_hc  = prepare.hc(layer.mlp_hc);
        if (const auto* a = std::get_if<AttentionWeights>(&layer.mixer)) {
            out.mixer = AttentionParameters{prepare.linear({a->query_gate}),
                                            prepare.linear({a->key}),
                                            prepare.linear({a->value}),
                                            prepare.linear({a->output}),
                                            prepare.tensor(a->query_norm),
                                            prepare.tensor(a->key_norm),
                                            prepare.tensor(a->index_query),
                                            prepare.tensor(a->index_key),
                                            prepare.tensor(a->index_query_norm),
                                            prepare.tensor(a->index_key_norm)};
        } else {
            const auto& g = std::get<GdnWeights>(layer.mixer);
            out.mixer     = GdnParameters{prepare.linear({g.qkv}),
                                          prepare.linear({g.z}),
                                          prepare.linear({g.a_projection, g.b_projection}),
                                          prepare.linear({g.output}),
                                          prepare.tensor(g.decay),
                                          prepare.tensor(g.dt_bias),
                                          prepare.tensor(g.convolution),
                                          prepare.tensor(g.norm)};
        }
        if (layer.moe) {
            const auto& m = *layer.moe;
            out.moe = MoeParameters{prepare.tensor(m.router), prepare.tensor(m.shared_score),
                                    prepare.linear({m.shared_gate}), prepare.linear({m.shared_up}),
                                    prepare.linear({m.shared_down}), &banks[i]};
        } else {
            const auto& d = *layer.dense;
            out.dense     = DenseFfnParameters{prepare.linear({d.gate}), prepare.linear({d.up}),
                                               prepare.linear({d.down})};
        }
        if (layer.ple) {
            const auto& p = *layer.ple;
            out.ple       = PleParameters{prepare.linear({p.key_projection, p.value_projection}),
                                          prepare.tensor(p.key_norm), prepare.tensor(p.query_norm),
                                          prepare.tensor(p.conv_norm), prepare.tensor(p.convolution)};
        }
        layers.push_back(std::move(out));
    }
    if (const auto& m = source.mtp()) {
        MtpParameters p;
        p.embedding_norm       = prepare.tensor(m->embedding_norm);
        p.hidden_norm          = prepare.tensor(m->hidden_norm);
        p.embedding_projection = prepare.linear({m->embedding_projection});
        p.hidden_projection    = prepare.linear({m->hidden_projection});
        p.attn_hc              = prepare.hc(m->attn_hc);
        p.mlp_hc               = prepare.hc(m->mlp_hc);
        p.final_mixer          = prepare.hc(m->final_mixer);
        const auto& a          = m->attention;
        p.query_gate           = prepare.tensor(a.query_gate);
        p.key                  = prepare.tensor(a.key);
        p.value                = prepare.tensor(a.value);
        p.output               = prepare.linear({a.output});
        p.query_norm           = prepare.tensor(a.query_norm);
        p.key_norm             = prepare.tensor(a.key_norm);
        p.index_query          = prepare.tensor(a.index_query);
        p.index_key            = prepare.tensor(a.index_key);
        p.index_query_norm     = prepare.tensor(a.index_query_norm);
        p.index_key_norm       = prepare.tensor(a.index_key_norm);
        if (m->moe) {
            p.router       = prepare.tensor(m->moe->router);
            p.shared_score = prepare.tensor(m->moe->shared_score);
            p.shared_gate  = prepare.tensor(m->moe->shared_gate);
            p.shared_up    = prepare.tensor(m->moe->shared_up);
            p.shared_down  = prepare.tensor(m->moe->shared_down);
            p.bank         = source.mtp_bank();
            if (p.bank == nullptr) { throw std::logic_error("Qwen4Exp: the MTP drafter has no expert bank"); }
        } else {
            p.dense = DenseFfnParameters{prepare.linear({m->dense->gate}), prepare.linear({m->dense->up}),
                                         prepare.linear({m->dense->down})};
        }
        mtp = std::move(p);
    }
    if (const auto& v = source.vision()) {
        vision = with_context("vision", [&] { return prepare.vision(*v); });
    }
}

} // namespace ninfer::models::qwen4_exp::execution
