// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/load.cpp: the
// parameters are the converter's (tools/convert/nemochonk.py), each bound in the format the artifact stores it in
// (checked exactly), every linear's Use checked against the input the converter declared; the expert banks are
// left in the artifact.

#include "models/nemochonk/model.h"

#include "artifact/binder.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "models/qwen3_5/config.h"

#include <map>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::nemochonk {
namespace {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

// Logical demands of the model; each parameter is declared exactly once, in its stored format.
class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder_(binder) {}

    WeightId parameter(std::string name, Shape shape, QType format = QType::BF16, std::string_view input = {},
                       Residency residency = Residency::Device) {
        if (ids_.contains(name)) { throw ArtifactError(name + ": duplicate parameter declaration"); }
        auto reference = binder_.parameter(name, std::move(shape), residency, format);
        if (!input.empty()) {
            // The converter declares every linear's input; a missing Use means another model's names.
            const auto& use = binder_.use(name, input);
            if (!use.auxiliaries.empty()) { throw ArtifactError(name + ": NemoChonk weights carry no Use auxiliaries"); }
        }
        const WeightId id{references.size()};
        ids_.emplace(std::move(name), id);
        formats.push_back(format);
        references.push_back(std::move(reference));
        return id;
    }

    // The rows of a parameter as the artifact stores it (for widths the config does not carry).
    std::uint64_t rows(std::string_view name) const {
        const auto& bindings = binder_.reader().directory().bindings;
        const auto found     = bindings.find(name);
        if (found == bindings.end()) { throw ArtifactError("missing logical parameter " + std::string(name)); }
        const auto& binding = found->second;
        if (binding.parts.empty() || !binding.whole_object) { throw ArtifactError(std::string(name) + ": not one whole object"); }
        const auto& shape = binder_.reader().directory().tensor(binding.parts.front().object).shape;
        if (shape.empty()) { throw ArtifactError(std::string(name) + ": scalar parameter"); }
        return shape.front();
    }

    std::vector<artifact::ParameterReference> references;
    std::vector<QType> formats;

private:
    artifact::Binder& binder_;
    std::map<std::string, WeightId, std::less<>> ids_;
};

ReaderWeights bind_reader(Bindings& b, const TextConfig& c, const std::string& logit, const std::string& norm) {
    return {b.parameter(logit, {c.streams}), b.parameter(norm, {c.hidden_size})};
}

WriterWeights bind_writer(Bindings& b, const TextConfig& c, const std::string& p, const char* kind) {
    return {b.parameter(p + kind + "_write_logit", {c.streams}), b.parameter(p + kind + "_retention_logit", {c.streams})};
}

GdpWeights bind_gdp(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t h = c.hidden_size, heads = c.gdp.heads, k = c.gdp.conv_kernel;
    const std::string p = prefix + "gdp/", x = prefix + "mixer_input";
    GdpWeights out;
    out.query       = b.parameter(p + "query", {c.gdp.query_rows(), h}, QType::BF16, x);
    out.key         = b.parameter(p + "key", {c.gdp.key_rows(), h}, QType::BF16, x);
    out.value       = b.parameter(p + "value", {c.gdp.value_rows(), h}, QType::BF16, x);
    out.gate        = b.parameter(p + "gate", {c.gdp.output_rows(), h}, QType::BF16, x);
    out.decay       = b.parameter(p + "decay", {heads, h}, QType::BF16, x);
    out.beta        = b.parameter(p + "beta", {heads * c.gdp.householder, h}, QType::BF16, x);
    out.output      = b.parameter(p + "output", {h, c.gdp.output_rows()}, QType::BF16, p + "gated_output");
    out.query_conv  = b.parameter(p + "query_conv", {c.gdp.query_rows(), k});
    out.key_conv    = b.parameter(p + "key_conv", {c.gdp.key_rows(), k});
    out.value_conv  = b.parameter(p + "value_conv", {c.gdp.value_rows(), k});
    out.a_log       = b.parameter(p + "a_log", {heads});
    out.dt_bias     = b.parameter(p + "dt_bias", {heads});
    out.output_norm = b.parameter(p + "output_norm", {c.gdp.output_rows()});
    return out;
}

DsaWeights bind_dsa(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t h = c.hidden_size, q = c.attention.query_rows(), d = c.attention.head_dim;
    const std::uint64_t ih = c.indexer.heads, id = c.indexer.head_dim;
    const std::string p = prefix + "dsa/", i = prefix + "indexer/", x = prefix + "mixer_input";
    DsaWeights out;
    out.query                 = b.parameter(p + "query", {q, h}, QType::BF16, x);
    out.key                   = b.parameter(p + "key", {d, h}, QType::BF16, x);
    out.value                 = b.parameter(p + "value", {d, h}, QType::BF16, x);
    out.output                = b.parameter(p + "output", {h, q}, QType::BF16, p + "context");
    out.index_query           = b.parameter(i + "query", {ih * id, h}, QType::BF16, i + "query_input");
    out.index_key             = b.parameter(i + "key", {id, h}, QType::BF16, x);
    out.index_weights         = b.parameter(i + "weights", {ih, h}, QType::BF16, x);
    out.index_query_norm      = b.parameter(i + "query_norm", {h});
    out.index_query_norm_bias = b.parameter(i + "query_norm_bias", {h});
    out.index_key_norm        = b.parameter(i + "key_norm", {id});
    out.index_key_norm_bias   = b.parameter(i + "key_norm_bias", {id});
    return out;
}

DenseFfnWeights bind_dense(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t h = c.hidden_size, f = c.ffn_intermediate;
    return {b.parameter(prefix + "ffn/up", {f, h}, QType::BF16, prefix + "ffn_input"),
            b.parameter(prefix + "ffn/down", {h, f}, QType::BF16, prefix + "ffn/activation")};
}

// `wide`: the shortcut reads the wide residual (a block's MoE); else it is a plain RMSNorm (the MTP layer's).
MoeWeights bind_moe(Bindings& b, const TextConfig& c, const std::string& prefix, bool wide = true) {
    const std::uint64_t h = c.hidden_size, e = c.moe.experts, latent = c.moe.latent;
    const std::string p = prefix + "moe/", xs = prefix + "moe_input", xf = prefix + "ffn_input";
    MoeWeights out;
    if (wide) {
        out.shortcut = bind_reader(b, c, p + "shortcut_read_logit", p + "shortcut_norm");
    } else {
        out.shortcut.norm = b.parameter(p + "shortcut_norm", {h});
    }
    out.router      = b.parameter(p + "router", {e, h}, QType::BF16, xs);
    out.router_bias = b.parameter(p + "router_bias", {e}, QType::FP32);
    out.latent_down = b.parameter(p + "latent_down", {latent, h}, QType::BF16, xs);
    out.latent_norm = b.parameter(p + "latent_norm", {latent});
    out.latent_up   = b.parameter(p + "latent_up", {h, latent}, QType::BF16, p + "latent_output");
    const std::uint64_t shared = c.shared_intermediate;
    out.shared_up   = b.parameter(p + "shared_up", {shared, h}, QType::BF16, xf);
    out.shared_down = b.parameter(p + "shared_down", {h, shared}, QType::BF16, p + "shared_activation");
    out.experts     = b.parameter(p + "experts", {e, latent, c.moe.expert_intermediate}, QType::MXFP4, p + "latent",
                                  Residency::File);
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& c) {
    TextWeights out;
    out.token_embedding = b.parameter("text/token_embedding", {c.vocab_size, c.hidden_size});
    out.output_head     = b.parameter("text/output_head", {c.vocab_size, c.hidden_size}, QType::BF16, "text/final_hidden");
    out.readout         = bind_reader(b, c, "text/readout_logit", "text/final_norm");
    for (std::size_t i = 0; i < c.blocks.size(); ++i) {
        const BlockPlan& plan    = c.blocks[i];
        const std::string prefix = "text/blocks/" + std::to_string(i) + "/";
        BlockWeights block;
        block.attention_read  = bind_reader(b, c, prefix + "attention_read_logit", prefix + "attention_norm");
        block.attention_write = bind_writer(b, c, prefix, "attention");
        if (plan.mixer == Mixer::Gdp) {
            block.gdp = bind_gdp(b, c, prefix);
        } else {
            block.dsa = bind_dsa(b, c, prefix);
        }
        if (plan.ffn != Ffn::None) {
            block.ffn_read  = bind_reader(b, c, prefix + "ffn_read_logit", prefix + "ffn_norm");
            block.ffn_write = bind_writer(b, c, prefix, "ffn");
        }
        if (plan.ffn == Ffn::Dense) { block.dense = bind_dense(b, c, prefix); }
        if (plan.ffn == Ffn::Moe) { block.moe = bind_moe(b, c, prefix); }
        out.blocks.push_back(std::move(block));
    }
    return out;
}

MtpWeights bind_mtp(Bindings& b, const TextConfig& c) {
    const std::uint64_t h = c.hidden_size;
    MtpWeights out;
    out.embed_norm     = b.parameter("mtp/embed_norm", {h});
    out.hidden_norm    = b.parameter("mtp/hidden_norm", {h});
    out.projection     = b.parameter("mtp/projection", {h, 2 * h}, QType::BF16, "mtp/input");
    out.attention_norm = b.parameter("mtp/attention_norm", {h});
    out.dsa            = bind_dsa(b, c, "mtp/");
    out.ffn_norm       = b.parameter("mtp/ffn_norm", {h});
    out.moe            = bind_moe(b, c, "mtp/", false);
    out.final_norm     = b.parameter("mtp/final_norm", {h});
    return out;
}

ExpertBank file_bank(const artifact::Reader& reader, const artifact::ParameterReference& reference, const TextConfig& c) {
    const auto& parts = reference.binding.parts;
    if (parts.size() != 1 || !reference.binding.whole_object) {
        throw ArtifactError(reference.name + ": an expert bank must be one complete parent");
    }
    const auto& g = reader.geometry(parts.front().object);
    if (g.layout != QuantLayout::Mxfp4UpDownRecord || g.format != QType::MXFP4 || g.shape.size() != 3 ||
        g.shape[0] != c.moe.experts || g.shape[1] != c.moe.latent || g.shape[2] != c.moe.expert_intermediate ||
        g.record_stride == 0) {
        throw ArtifactError(reference.name + ": expert bank is not mxfp4_up_down_record_v1 of the text config's geometry");
    }
    ExpertBank bank;
    bank.format          = g.format;
    bank.experts         = c.moe.experts;
    bank.record_stride   = g.record_stride;
    bank.artifact_offset = artifact::object_offset(reader.directory().object(parts.front().object));
    return bank;
}

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    qwen3_5::Config domain;
    domain.text.vocab_size = config.vocab_size;
    qwen3_5::parse_resources(out, domain);
    return out;
}

} // namespace

struct LoadPlan::Impl {
    TextConfig config;
    TextWeights weights;
    std::vector<artifact::ParameterReference> references;
    std::vector<QType> formats;
    artifact::MaterializationPlan materialization;
    FrontendResources resources;
    InstanceInfo info;
    std::vector<ExpertBank> file_banks;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
LoadPlan::~LoadPlan()                              = default;

const TextConfig& LoadPlan::config() const { return impl_->config; }
const TextWeights& LoadPlan::weights() const { return impl_->weights; }
const FrontendResources& LoadPlan::resources() const { return impl_->resources; }
std::uint64_t LoadPlan::device_bytes() const { return impl_->materialization.device_capacity(0); }
const std::vector<ExpertBank>& LoadPlan::file_banks() const { return impl_->file_banks; }

std::vector<LoadPlan::Parameter> LoadPlan::parameters() const {
    std::vector<Parameter> out;
    out.reserve(impl_->references.size());
    for (std::size_t i = 0; i < impl_->references.size(); ++i) {
        const auto& r = impl_->references[i];
        out.push_back({r.name, r.shape, impl_->formats[i], r.residency == Residency::File});
    }
    return out;
}

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound, std::vector<ExpertBank> banks,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)), bound_(std::move(bound)),
      banks_(std::move(banks)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

bool is_nemochonk(const artifact::Reader& reader) { return is_nemochonk_config(reader.directory()); }

bool has_mtp(const artifact::Reader& reader) {
    return reader.directory().components.contains("mtp") && reader.directory().bindings.contains("mtp/projection");
}

LoadPlan plan_load(const artifact::Reader& reader, bool mtp) {
    auto out    = std::make_unique<LoadPlan::Impl>();
    out->config = parse_config(reader.directory());
    artifact::Binder binder(reader);
    out->resources = bind_resources(binder, out->config);
    Bindings bindings(binder);
    for (std::size_t i = 0; i < out->config.blocks.size(); ++i) {
        if (out->config.blocks[i].ffn != Ffn::Moe) { continue; }
        const std::uint64_t rows = bindings.rows("text/blocks/" + std::to_string(i) + "/moe/shared_up");
        if (rows == 0 || rows > 0xFFFFFFFFULL || (out->config.shared_intermediate != 0 && rows != out->config.shared_intermediate)) {
            throw ArtifactError("text/blocks/" + std::to_string(i) + "/moe/shared_up: every MoE block's shared expert must have one width");
        }
        out->config.shared_intermediate = static_cast<std::uint32_t>(rows);
    }
    out->weights    = bind_text(bindings, out->config);
    if (mtp) {
        if (!has_mtp(reader) || out->config.mtp.layers != 1) { throw ArtifactError("this NemoChonk artifact has no MTP layer"); }
        out->weights.mtp = bind_mtp(bindings, out->config);
    }
    out->references = std::move(bindings.references);
    out->formats    = std::move(bindings.formats);
    for (const auto& block : out->weights.blocks) {
        if (block.moe) { out->file_banks.push_back(file_bank(reader, out->references.at(block.moe->experts.index), out->config)); }
    }
    if (out->weights.mtp) {
        out->file_banks.push_back(file_bank(reader, out->references.at(out->weights.mtp->moe.experts.index), out->config));
    }
    out->materialization  = std::move(binder).finish();
    out->info.name        = reader.directory().metadata.value("name", std::string("NemoChonk-Nano-95B-A7B"));
    out->info.artifact_id = reader.artifact_id();
    return LoadPlan(std::move(out));
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device, const StartupObserver* observer) {
    auto& p      = *plan.impl_;
    auto backing = artifact::materialize(*p.materialization.source, std::move(p.materialization), device, observer);
    std::vector<BoundWeight> bound;
    bound.reserve(p.references.size());
    for (auto& reference : p.references) {
        // A bank left in the file has no view: the expert cache reads it.
        bound.push_back({reference.name, reference.residency == Residency::File ? WeightView{} : artifact::bind_view(reference, backing)});
    }
    return std::unique_ptr<Model>(new Model(std::move(p.config), std::move(p.weights), std::move(bound), std::move(p.file_banks),
                                            std::move(p.resources), std::move(p.info), std::move(backing)));
}

} // namespace ninfer::models::nemochonk
