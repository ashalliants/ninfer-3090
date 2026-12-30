// Written for NInfer-3090. The pattern follows src/models/dsv4/load.cpp: the parameters are the
// converter's (tools/convert/nanbeige.py name_map), each bound in the format it was stored in. Nanbeige
// is dense (no expert banks), so this is the dsv4 loader minus the banks.

#include "models/nanbeige/model.h"

#include "artifact/binder.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/views.h"

#include <cuda_runtime.h>

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::nanbeige {
namespace {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

struct PendingWeight {
    artifact::ParameterReference reference;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

// Logical demands of the model; each parameter is declared exactly once, in the format it was stored in.
class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder_(binder) {}

    WeightId parameter(std::string name, Shape shape, std::optional<QType> format = std::nullopt) {
        if (ids_.contains(name)) { throw ArtifactError(name + ": duplicate parameter declaration"); }
        PendingWeight pending;
        pending.reference = binder_.parameter(name, std::move(shape), Residency::Device, format);
        const WeightId id{weights.size()};
        ids_.emplace(std::move(name), id);
        weights.push_back(std::move(pending));
        return id;
    }

    std::vector<PendingWeight> weights;

private:
    artifact::Binder& binder_;
    std::map<std::string, WeightId, std::less<>> ids_;
};

LayerWeights bind_layer(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const std::uint64_t h = c.hidden_size;
    const std::uint64_t q = std::uint64_t(c.heads) * c.head_dim;
    const std::uint64_t kv = std::uint64_t(c.kv_heads) * c.head_dim;
    const std::uint64_t intermediate = c.intermediate_size;
    LayerWeights out;
    // Stored [output, input] (the converter's layout); the forward declares each {K, N}, and reads the words of
    // every projection as BF16.
    const auto projection = [&](const char* name, Shape shape) {
        return b.parameter(prefix + name, std::move(shape), QType::BF16);
    };
    out.attention.input_norm      = b.parameter(prefix + "input_norm", {h});
    out.attention.query           = projection("attention/query", {q, h});
    out.attention.key             = projection("attention/key", {kv, h});
    out.attention.value           = projection("attention/value", {kv, h});
    out.attention.output          = projection("attention/output", {h, q});
    out.attention.post_attention_norm = b.parameter(prefix + "post_attention_norm", {h});
    out.mlp.gate                  = projection("mlp/gate", {intermediate, h});
    out.mlp.up                    = projection("mlp/up", {intermediate, h});
    out.mlp.down                  = projection("mlp/down", {h, intermediate});
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& c) {
    TextWeights out;
    out.token_embedding = b.parameter("text/token_embedding", {c.vocab_size, c.hidden_size});
    out.output_head     = b.parameter("text/output_head", {c.vocab_size, c.hidden_size}, QType::BF16);
    out.final_norm      = b.parameter("text/final_norm", {c.hidden_size});
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        const std::string prefix = "text/layers/" + std::to_string(i) + "/";
        out.layers.push_back(bind_layer(b, c, prefix));
    }
    return out;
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
    std::vector<PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    FrontendResources resources;
    InstanceInfo info;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
LoadPlan::~LoadPlan()                              = default;

const TextConfig& LoadPlan::config() const { return impl_->config; }
const FrontendResources& LoadPlan::resources() const { return impl_->resources; }
std::uint64_t LoadPlan::device_bytes() const { return impl_->materialization.device_capacity(0); }
std::uint64_t LoadPlan::pinned_bytes() const { return impl_->materialization.pinned_capacity_bytes; }

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound, FrontendResources resources,
             InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

bool is_nanbeige(const artifact::Reader& reader) { return is_nanbeige_config(reader.directory()); }

LoadPlan plan_load(const artifact::Reader& reader, bool in_file) {
    auto out    = std::make_unique<LoadPlan::Impl>();
    out->config = parse_config(reader.directory());
    artifact::Binder binder(reader);
    out->resources = bind_resources(binder, out->config);
    Bindings bindings(binder);
    out->weights = bind_text(bindings, out->config);
    out->pending = std::move(bindings.weights);
    out->materialization = std::move(binder).finish();
    out->info.name        = reader.directory().metadata.value("name", std::string("Nanbeige"));
    out->info.artifact_id = reader.artifact_id();
    (void)in_file;
    return LoadPlan(std::move(out));
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device, const StartupObserver* observer) {
    auto& p      = *plan.impl_;
    auto backing = artifact::materialize(*p.materialization.source, std::move(p.materialization), device, observer);
    std::vector<BoundWeight> bound;
    bound.reserve(p.pending.size());
    for (auto& item : p.pending) {
        bound.push_back({item.reference.name,
                         artifact::bind_view(item.reference, backing),
                         item.policy});
    }
    return std::unique_ptr<Model>(new Model(std::move(p.config), std::move(p.weights), std::move(bound),
                                            std::move(p.resources), std::move(p.info), std::move(backing)));
}

} // namespace ninfer::models::nanbeige
