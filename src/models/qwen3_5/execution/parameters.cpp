#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"
#include "models/qwen3_5/execution/lora.h"
#include "models/qwen3_5/execution/steering.h"
#include "models/qwen3_5/execution/value_centring.h"

#include "core/weight_view.h"
#include "ninfer/card_profile.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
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

    // The integer-activation route is an sm_86 addition: it feeds groupwise-int weights to the s8
    // tensor cores, which Ampere has and which no A16 route uses. It is registered per exact shape
    // rather than per format, because a registered route exists only for the profiles a kernel was
    // written for; any other projection keeps what its Use permits.
    void integer_route(LinearParameters& p, std::initializer_list<QType> formats, std::int32_t n,
                       std::int32_t k) const {
#if defined(NINFER_SM8X_COMPAT)
        if (!model_.options().prefill_a8) { return; }
        const bool format = std::find(formats.begin(), formats.end(), p.weight.qtype) !=
                            formats.end();
        if (p.policy == ops::LinearPolicy::A16Only && format && p.weight.n == n &&
            p.weight.k == k) {
            // The cuBLAS route is a superset: it admits everything AllowA8Int does and adds the
            // materialise-and-call-cuBLAS path above its width gate, so the resolver still picks
            // the integer mainloop for narrow calls.
            p.policy = model_.options().prefill_cublas ? ops::LinearPolicy::AllowPrefillCublas
                                                       : ops::LinearPolicy::AllowA8Int;
        }
#else
        (void)p; (void)formats; (void)n; (void)k;
#endif
    }

    // Split parents reach their Op as a pair rather than a SingleProjectionWeight, so the pair
    // carries the decision. Keyed on both parents' exact shapes, for the same reason.
    void integer_route_pair(ops::ProjectionWeights& projection, QType first_format,
                            std::int32_t first_rows, QType second_format, std::int32_t second_rows,
                            std::int32_t input_rows) const {
#if defined(NINFER_SM8X_COMPAT)
        if (!model_.options().prefill_a8) { return; }
        auto* pair = std::get_if<ops::PairedProjectionWeights>(&projection);
        if (pair == nullptr || pair->policy != ops::LinearPolicy::A16Only) { return; }
        if (pair->first.qtype == first_format && pair->first.n == first_rows &&
            pair->first.k == input_rows && pair->second.qtype == second_format &&
            pair->second.n == second_rows && pair->second.k == input_rows) {
            // The split projections are the separable half of the trade, so they take the cuBLAS
            // policy only when both settings ask for it.
            pair->policy = model_.options().prefill_cublas &&
                                   model_.options().prefill_cublas_projections
                               ? ops::LinearPolicy::AllowPrefillCublas
                               : ops::LinearPolicy::AllowA8Int;
        }
#else
        (void)projection; (void)first_format; (void)first_rows; (void)second_format;
        (void)second_rows; (void)input_rows;
#endif
    }

    // sm_70: the Qwen3.6-35B-A3B's Q8 mixer projections (the GDN and attention input parents and
    // the 2,048 x 4,096 output projections) take the cuBLAS prefill route, which on Volta is FP16:
    // the weight dequantised to FP16 (one rounding of code x group scale) and an FP16 tensor-core
    // GEMM with FP32 accumulation, where their own prefill kernels run Ampere mma.sync under
    // emulation (13-38 ms a call at 4,096 tokens against 1-2.6 ms). Decode and verify keep their
    // kernels: the route opens only from the prefill gate (ops::cublas_prefill_min_tokens).
    // NINFER_SM70_Q8_PREFILL_CUBLAS=0 keeps the projections on their own kernels.
    void q8_prefill_route(LinearParameters& p, std::int32_t n, std::int32_t k) const {
        static const bool enabled = kCardProfile.projection_prefill_cublas && [] {
            const char* value = std::getenv("NINFER_SM70_Q8_PREFILL_CUBLAS");
            return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
        }();
        if (!enabled || !model_.options().prefill_a8 || !model_.options().prefill_cublas) { return; }
        if (p.policy == ops::LinearPolicy::A16Only && p.weight.qtype == QType::Q8_G32_FP16 &&
            p.weight.n == n && p.weight.k == k) {
            p.policy = ops::LinearPolicy::AllowPrefillCublas;
        }
    }

    // The input projections are the separable half of the trade, as for the split parents: they
    // also honour --no-prefill-cublas-projections. The output projections follow --prefill-cublas.
    void q8_prefill_route(ops::ProjectionWeights& projection, std::int32_t n,
                          std::int32_t k) const {
        if (!model_.options().prefill_cublas_projections) { return; }
        if (auto* single = std::get_if<LinearParameters>(&projection)) {
            q8_prefill_route(*single, n, k);
        }
    }

    // sm_70: NVFP4 and FP8 weights (NVIDIA's Qwen3.8-27B-NVFP4-QAD) take the cuBLAS prefill route,
    // which on Volta materialises them exactly as FP16 and runs an FP16 tensor-core GEMM with FP32
    // accumulation; their own prefill kernels run Ampere mma.sync under emulation there. Decode and
    // verify keep their kernels: the route opens only from the prefill gate. Covers the MLP and the
    // output projections; NINFER_SM70_FP_PREFILL_CUBLAS=0 keeps them on their own kernels.
    void fp_prefill_route(LinearParameters& p) const {
        static const bool enabled = kCardProfile.projection_prefill_cublas && [] {
            const char* value = std::getenv("NINFER_SM70_FP_PREFILL_CUBLAS");
            return value == nullptr || *value == '\0' || std::strcmp(value, "0") != 0;
        }();
        if (!enabled || !model_.options().prefill_a8 || !model_.options().prefill_cublas) { return; }
        if (p.policy == ops::LinearPolicy::A16Only &&
            (p.weight.qtype == QType::NVFP4 || p.weight.qtype == QType::FP8_E4M3FN_ROW_BF16)) {
            p.policy = ops::LinearPolicy::AllowPrefillCublas;
        }
    }

    // The attention and GDN input parents, which also honour --no-prefill-cublas-projections.
    void fp_prefill_route(ops::ProjectionWeights& projection) const {
        if (!model_.options().prefill_cublas_projections) { return; }
        if (auto* single = std::get_if<LinearParameters>(&projection)) { fp_prefill_route(*single); }
    }

    LinearParameters linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    LinearParameters linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    // A ternary output or proposal head takes the integer route at decode, verify and draft widths
    // like the text projections (any row count of whole 64-row blocks at the hidden width).
    LinearParameters head(WeightUseId id) const {
        LinearParameters out = rotated_linear(id);
        integer_route(out, {QType::T2_G128_FP16}, out.weight.n, 5120);
        return out;
    }

    LinearParameters head(WeightId id) const {
        LinearParameters out = rotated_linear(id);
        integer_route(out, {QType::T2_G128_FP16}, out.weight.n, 5120);
        return out;
    }

    // Sites whose execution rotates the activation of a Hadamard-rotated matrix.
    LinearParameters rotated_linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.rotated_input(id)); });
    }

    LinearParameters rotated_linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.rotated_input(id)); });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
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

    DenseParameters dense(const DenseWeights& w) const {
        DenseParameters out{with_context(model_.weight(w.gate).name,
                                         [&] {
                                             return ops::prepare_linear_swiglu_weight(
                                                 model_.rotated_input(w.gate),
                                                 model_.rotated_input(w.up));
                                         }),
                            rotated_linear(w.down)};
        integer_route(out.gate_up, {QType::Q4_G64_FP16, QType::T2_G128_FP16}, 34816, 5120);
        integer_route(out.down, {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::T2_G128_FP16}, 5120, 17408);
        fp_prefill_route(out.gate_up);
        fp_prefill_route(out.down);
        // --mlp-a8-decode is a separate verify-phase trade from --prefill-a8: it must admit the
        // decode route by this profile's own format/shape, not by whether prefill promotion
        // already ran, so the two flags stay orthogonal as documented.
        out.verify_gate_up_policy = out.gate_up.policy;
#if defined(NINFER_SM8X_COMPAT)
        if (model_.options().mlp_a8_decode && out.gate_up.weight.qtype == QType::Q4_G64_FP16 &&
            out.gate_up.weight.n == 34816 && out.gate_up.weight.k == 5120) {
            out.verify_gate_up_policy = ops::LinearPolicy::AllowA8IntDecode;
        }
#endif
        return out;
    }

    FfnParameters ffn(const BlockWeights& w) const {
        if (const auto* d = std::get_if<DenseWeights>(&w.ffn)) { return dense(*d); }
        const auto& moe     = std::get<MoeWeights>(w.ffn);
        const auto& text    = model_.config().text;
        const auto& moe_cfg = std::get<MoeConfig>(text.ffn);
        const bool minicpm  = text.architecture == Architecture::MiniCPM5;
        if (!minicpm && moe_cfg.num_experts_per_tok != 8) {
            throw std::invalid_argument("SparseMoe implements top-8 routing");
        }
        if (minicpm && moe_cfg.num_experts_per_tok != 16) {
            throw std::invalid_argument("MiniCPM5 SparseMoe implements top-16 routing");
        }
        std::vector<ops::WeightInput> gate_up, down;
        gate_up.reserve(2 * moe.experts.size());
        down.reserve(moe.experts.size());
        for (const auto& expert : moe.experts) {
            gate_up.push_back(model_.input(expert.gate));
            gate_up.push_back(model_.input(expert.up));
            down.push_back(model_.input(expert.down));
        }
        return with_context(model_.weight(moe.router).name, [&] {
            if (minicpm) {
                // Sigmoid+bias routing (selection by sigmoid+bias, weights normalized and scaled)
                // with an ungated shared expert: no shared-score row is consumed.
                static const WeightView empty_view{};
                const ops::SparseMoeRouting routing{static_cast<std::int32_t>(moe_cfg.num_experts),
                                                    static_cast<std::int32_t>(moe_cfg.num_experts_per_tok),
                                                    text.minicpm5->routed_scaling_factor, true, false};
                return ops::prepare_sparse_moe_weights(
                    model_.input(moe.router), ops::WeightInput{empty_view}, gate_up, down,
                    model_.input(moe.shared.gate), model_.input(moe.shared.up),
                    model_.input(moe.shared.down), tensor(moe.router_bias), routing);
            }
            return ops::prepare_sparse_moe_weights(
                model_.input(moe.router), model_.input(moe.shared_score), gate_up, down,
                model_.input(moe.shared.gate), model_.input(moe.shared.up),
                model_.input(moe.shared.down));
        });
    }

    BlockParameters block(const BlockWeights& w) const {
        BlockParameters out;
        out.input_norm          = tensor(w.input_norm);
        out.post_attention_norm = tensor(w.post_attention_norm);
        if (w.attention_output_norm != WeightId{}) { out.attention_output_norm = tensor(w.attention_output_norm); }
        if (w.ffn_output_norm != WeightId{}) { out.ffn_output_norm = tensor(w.ffn_output_norm); }
        out.ffn                 = ffn(w);
        if (const auto* a = std::get_if<AttentionWeights>(&w.mixer)) {
            LinearParameters attention_output = rotated_linear(a->output);
            integer_route(attention_output, {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::T2_G128_FP16}, 5120, 6144);
            ops::ProjectionWeights attention_projection = ops::prepare_attn_input_proj_weights(
                model_.rotated_input(a->query), model_.rotated_input(a->key),
                model_.rotated_input(a->gate), model_.rotated_input(a->value));
            integer_route_pair(attention_projection, QType::Q4_G64_FP16, 7168, QType::Q5_G64_FP16,
                               7168, 5120);
            integer_route_pair(attention_projection, QType::T2_G128_FP16, 7168, QType::T2_G128_FP16,
                               7168, 5120);
            q8_prefill_route(attention_output, 2048, 4096);
            fp_prefill_route(attention_output);
            fp_prefill_route(attention_projection);
            q8_prefill_route(attention_projection, 9216, 2048);
            // Glimmer's weightless query/key norms leave both tensors empty.
            const auto optional = [&](WeightId id) { return id == WeightId{} ? Tensor{} : tensor(id); };
            out.mixer = AttentionParameters{std::move(attention_projection), optional(a->query_norm),
                                            optional(a->key_norm), std::move(attention_output)};
            out.projection_prefetch =
                prefetch(std::get<AttentionParameters>(out.mixer).projection, a->query);
        } else {
            const auto& g              = std::get<GdnWeights>(w.mixer);
            LinearParameters gdn_output = rotated_linear(g.output);
            integer_route(gdn_output, {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::T2_G128_FP16}, 5120, 6144);
            ops::ProjectionWeights gdn_projection = ops::prepare_gdn_input_proj_weights(
                model_.rotated_input(g.query), model_.rotated_input(g.key),
                model_.rotated_input(g.value), model_.rotated_input(g.z));
            integer_route_pair(gdn_projection, QType::Q4_G64_FP16, 4096, QType::Q5_G64_FP16, 12288,
                               5120);
            integer_route_pair(gdn_projection, QType::T2_G128_FP16, 4096, QType::T2_G128_FP16,
                               12288, 5120);
            q8_prefill_route(gdn_output, 2048, 4096);
            fp_prefill_route(gdn_output);
            fp_prefill_route(gdn_projection);
            q8_prefill_route(gdn_projection, 12288, 2048);
            out.mixer = GdnParameters{
                std::move(gdn_projection),
                ops::prepare_gdn_gating_proj_weights(model_.input(g.a_projection),
                                                         model_.input(g.b_projection)),
                tensor(g.a_log),
                tensor(g.dt_bias),
                tensor(g.convolution),
                tensor(g.norm),
                std::move(gdn_output)};
            out.projection_prefetch =
                prefetch(std::get<GdnParameters>(out.mixer).projection, g.query);
        }
        return out;
    }

    ops::SparseMoeHints prefetch(const ops::ProjectionWeights& projection, WeightId query) const {
        const auto* single = std::get_if<LinearParameters>(&projection);
        const auto& weight =
            single ? single->weight : std::get<ops::PairedProjectionWeights>(projection).first;
        const auto& geometry = model_.weight(query).view.parts.front().parent->geometry;
        const auto row_bytes = geometry.layout == QuantLayout::Contiguous
                                   ? std::uint64_t(weight.k) * dtype_size(DType::BF16)
                                   : geometry.code_bytes_per_row;
        return {weight.qdata, static_cast<std::size_t>(row_bytes * weight.n)};
    }

    MtpParameters mtp(const MtpWeights& w) const {
        const auto& a = std::get<AttentionWeights>(w.layer.mixer);
        const std::array inputs{model_.input(a.query), model_.input(a.key), model_.input(a.gate),
                                model_.input(a.value)};
        MtpParameters out;
        out.input_projection    = linear(w.input_projection);
        out.embedding_norm      = tensor(w.embedding_norm);
        out.hidden_norm         = tensor(w.hidden_norm);
        out.input_norm          = tensor(w.layer.input_norm);
        out.post_attention_norm = tensor(w.layer.post_attention_norm);
        out.final_norm          = tensor(w.final_norm);
        out.projection.packed   = ops::prepare_linear_weight(inputs);
        if (model_.config().text.architecture == Architecture::Qwen3_5) {
            out.projection.rows = {linear(a.query), linear(a.key), linear(a.gate), linear(a.value)};
        }
        out.query_norm  = tensor(a.query_norm);
        out.key_norm    = tensor(a.key_norm);
        out.output      = linear(a.output);
        out.ffn         = ffn(w.layer);
        out.output_head = head(w.output_head_use);
        return out;
    }

    NormParameters norm(const NormWeights& w) const { return {tensor(w.weight), tensor(w.bias)}; }

    std::optional<Tensor> joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& input = model_.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    return std::nullopt;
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

    VisionParameters vision(const VisionWeights& w) const {
        VisionParameters out;
        out.patch_embedding      = linear(w.patch_embedding);
        if (w.patch_embedding_bias) { out.patch_embedding_bias = tensor(*w.patch_embedding_bias); }
        if (w.pre_norm) { out.pre_norm = norm(*w.pre_norm); }
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{model_.input(layer.query), model_.input(layer.key),
                                     model_.input(layer.value)};
                const std::array ids{layer.query_bias, layer.key_bias, layer.value_bias};
                const auto bias = joined_bias(ids);
                if (!bias) {
                    throw std::invalid_argument(
                        "Vision QKV bias: this fixed call requires a contiguous bias bank");
                }
                return VisionBlockParameters{norm(layer.norm1),
                                             norm(layer.norm2),
                                             ops::prepare_linear_weight(qkv),
                                             *bias,
                                             linear(layer.output),
                                             linear(layer.fc1),
                                             linear(layer.fc2),
                                             tensor(layer.output_bias),
                                             tensor(layer.fc1_bias),
                                             tensor(layer.fc2_bias)};
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = linear(w.merger_fc1);
        out.merger_fc2      = linear(w.merger_fc2);
        if (w.merger_fc1_bias) { out.merger_fc1_bias = tensor(*w.merger_fc1_bias); }
        if (w.merger_fc2_bias) { out.merger_fc2_bias = tensor(*w.merger_fc2_bias); }
        if (w.projection) { out.projection = linear(*w.projection); }
        return out;
    }

    DynamicConvParameters convolution(const DynamicConvWeights& w) const {
        return {tensor(w.base_kernel), linear(w.kernel_projection)};
    }

    DraftParameters draft(const DraftWeights& w) const {
        DraftParameters out;
        out.feature_projection = linear(w.feature_projection);
        out.context_norm       = tensor(w.context_norm);
        out.final_norm         = tensor(w.final_norm);
        out.output_head        = head(w.output_head_use);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context(
                std::string(model_.options().speculative_component()) + "/layers/" +
                    std::to_string(i),
                [&] {
                    const auto& layer = w.layers[i];
                    const auto& a     = layer.attention;
                    DraftBlockParameters result;
                    result.input_norm          = tensor(layer.input_norm);
                    result.post_attention_norm = tensor(layer.post_attention_norm);
                    result.query_key_value     = ops::prepare_attn_input_proj_weights(
                        model_.input(a.query), model_.input(a.key), model_.input(a.value));
                    result.context_key   = linear(a.context_key);
                    result.context_value = linear(a.context_value);
                    result.query_norm    = tensor(a.query_norm);
                    result.key_norm      = tensor(a.key_norm);
                    result.output        = linear(a.output);
                    result.mlp           = dense(layer.mlp);
                    if (layer.attention_conv) {
                        result.attention_conv = convolution(*layer.attention_conv);
                    }
                    if (layer.mlp_conv) { result.mlp_conv = convolution(*layer.mlp_conv); }
                    return result;
                }));
        }
        if (w.selector) {
            out.selector = SelectorParameters{linear(w.selector->hidden_projection),
                                              tensor(w.selector->predecessor_codebook),
                                              tensor(w.selector->successor_codebook)};
        }
        return out;
    }

private:
    const Model& model_;
};

} // namespace

Parameters::Parameters(const Model& source) : model(source) {
    const Prepare prepare(model);
    const auto& w        = model.weights();
    text.token_embedding.table = native_weight(model.weight(w.text.token_embedding).view);
    text.output_head           = prepare.head(w.text.output_head_use);
    if (text.token_embedding.table.qtype == QType::T2_G128_FP16) {
        // A ternary checkpoint stores its token table rotated by the same hidden-width signs as
        // every 5120-wide input, the output head's among them; the table has no Use of its own.
        if (!rotated(text.output_head.hadamard_signs) ||
            text.output_head.hadamard_signs.ne[0] != text.token_embedding.table.k) {
            throw std::invalid_argument(
                "a T2 token embedding needs a rotated output head carrying the hidden-width signs");
        }
        text.token_embedding.signs = text.output_head.hadamard_signs;
    }
    if (const HotEmbedding* hot = model.hot_embedding()) {
        // Load accepted only an unrotated Q4_G64_FP16 table (loading::bind_text).
        if (rotated(text.token_embedding.signs)) {
            throw std::logic_error("--hot-embedding-rows needs an unrotated token embedding");
        }
        text.token_embedding.table    = hot->cold;
        text.token_embedding.hot      = hot->hot;
        text.token_embedding.hot_rows = hot->rows;
    }
    text.final_norm      = prepare.tensor(w.text.final_norm);
    text.rank_count = w.text.stages.stages();
    text.stage_begin.clear();
    for (std::size_t stage = 0; stage < w.text.stages.stages(); ++stage) {
        text.stage_begin.push_back(w.text.stages.stage_begin(stage));
    }
    text.layers.reserve(w.text.layers.size());
    for (std::size_t i = 0; i < w.text.layers.size(); ++i) {
        text.layers.push_back(with_context("text/layers/" + std::to_string(i),
                                           [&] { return prepare.block(w.text.layers[i]); }));
        text.layers.back().rank = w.text.stages.placement(static_cast<std::uint32_t>(i)).stage;
    }
    if (w.mtp) {
        mtp = with_context("mtp", [&] { return prepare.mtp(*w.mtp); });
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
    }
    if (w.draft) {
        draft = with_context(std::string(model.options().speculative_component()),
                             [&] { return prepare.draft(*w.draft); });
    }
    if (w.proposal) {
        proposal =
            ProposalParameters{prepare.head(w.proposal->head), std::nullopt, w.proposal->rows};
        if (w.proposal->token_ids) { proposal->token_ids = prepare.tensor(*w.proposal->token_ids); }
    }
    // The scout's int4 policy exists only in scout_a4_layers' copies; the model's own parameters,
    // which the main pass, decode and verify read, must never hold it.
    for (const auto& layer : text.layers) {
        if (holds_scout_policy(layer)) {
            throw std::logic_error("the model's own layer parameters hold the scout's int4 policy");
        }
    }
}

Parameters::Parameters(const Model& source, const std::vector<LoraSource>& loras,
                       const std::vector<GraftSource>& control_vectors,
                       const ValueCentringRequest& value_centring_request)
    : Parameters(source) {
    lora = load_lora_parameters(loras, *this);
    ValueCentringSetup centring = setup_value_centring(
        value_centring_request, source.info().name, source.config().text);
    value_centring     = std::move(centring.centring);
    kv_transform       = std::move(centring.transform);
    value_mean_capture = std::move(centring.capture);
    if (control_vectors.empty()) { return; }
    const TextConfig& config = source.config().text;
    const ControlVectorTarget target{.architecture = config.architecture,
                                     .hidden       = dimension(config.hidden_size),
                                     .layers       = dimension(config.num_hidden_layers)};
    std::vector<ControlVector> vectors;
    vectors.reserve(control_vectors.size());
    for (const GraftSource& graft : control_vectors) {
        vectors.push_back(load_control_vector(graft, target));
    }
    steering = make_steering_parameters(vectors);
}

namespace {

constexpr bool scout_policy(ops::LinearPolicy policy) noexcept {
    return policy == ops::LinearPolicy::ScoutA4Int;
}

bool scout_policy(const ops::ProjectionWeights& projection) noexcept {
    if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&projection)) {
        return scout_policy(pair->policy);
    }
    return scout_policy(std::get<LinearParameters>(projection).policy);
}

// A Q4 matrix that already takes the integer-A8 prefill route takes the int4 one in the scout.
void promote(LinearParameters& p) {
    if (p.weight.qtype == QType::Q4_G64_FP16 && ops::allows_a8_int(p.policy)) {
        p.policy = ops::LinearPolicy::ScoutA4Int;
    }
}

// The split Q4/Q5 input projections: the Q4 half goes int4, the Q5 half keeps its integer-A8
// route (the Ops split the pair that way under ScoutA4Int).
void promote(ops::ProjectionWeights& projection) {
    auto* pair = std::get_if<ops::PairedProjectionWeights>(&projection);
    if (pair != nullptr && pair->first.qtype == QType::Q4_G64_FP16 &&
        pair->second.qtype == QType::Q5_G64_FP16 && ops::allows_a8_int(pair->policy)) {
        pair->policy = ops::LinearPolicy::ScoutA4Int;
    }
}

} // namespace

bool holds_scout_policy(const BlockParameters& block) noexcept {
    if (const auto* dense = std::get_if<DenseParameters>(&block.ffn)) {
        if (scout_policy(dense->gate_up.policy) || scout_policy(dense->down.policy) ||
            scout_policy(dense->verify_gate_up_policy)) {
            return true;
        }
    }
    if (const auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
        return scout_policy(attention->projection) || scout_policy(attention->output.policy);
    }
    const auto& gdn = std::get<GdnParameters>(block.mixer);
    return scout_policy(gdn.projection) || scout_policy(gdn.control) ||
           scout_policy(gdn.output.policy);
}

bool scout_a4_promotes(const TextParameters& text, std::uint32_t filter_layer) {
    const auto layers = scout_a4_layers(text, filter_layer);
    return std::any_of(layers.begin(), layers.end(), holds_scout_policy);
}

std::vector<BlockParameters> scout_a4_layers(const TextParameters& text,
                                             std::uint32_t filter_layer) {
    if (filter_layer >= text.layers.size()) {
        throw std::invalid_argument("scout a4 layers: the filter layer is outside the model");
    }
    std::vector<BlockParameters> out(text.layers.begin(),
                                     text.layers.begin() + filter_layer + 1);
    for (auto& block : out) {
        // A Hadamard-rotated FFN projects gate/up through Linear (ffn.cpp), which has no int4
        // route, so it stays as it is.
        if (auto* dense = std::get_if<DenseParameters>(&block.ffn);
            dense != nullptr && !rotated(dense->gate_up.hadamard_signs) &&
            !rotated(dense->down.hadamard_signs)) {
            promote(dense->gate_up);
            promote(dense->down);
        }
        if (auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            promote(attention->projection);
            promote(attention->output);
        } else {
            auto& gdn = std::get<GdnParameters>(block.mixer);
            promote(gdn.projection);
            promote(gdn.output);
        }
    }
    return out;
}

} // namespace ninfer::models::qwen3_5::execution
