// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/load.cpp: the
// parameters are the converter's (tools/convert/nemochonk.py), each bound in the format the artifact stores it in
// (checked exactly), every linear's Use checked against the input the converter declared; the expert banks are
// left in the artifact.

#include "models/nemochonk/model.h"

#include "artifact/binder.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "core/arena.h"
#include "models/qwen3_5/config.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <map>
#include <span>
#include <stdexcept>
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
    Bindings(artifact::Binder& binder, bool coded) : coded_(coded), binder_(binder) {}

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

    // A BF16 matrix, coded at load where the op gives the BF16 kernel's bits for its shape.
    WeightId matrix(std::string name, Shape shape, ops::NemochonkCode code, std::string_view input, bool head = false) {
        const std::uint64_t rows = shape.at(0), width = shape.at(1);
        const bool small = rows <= 0x7FFFFFFFULL && width <= 0x7FFFFFFFULL;
        const auto n = static_cast<std::int32_t>(small ? rows : 0), k = static_cast<std::int32_t>(small ? width : 0);
        const bool codes  = coded_ && (head ? ops::nemochonk_coded_head_supports(n, k) : ops::nemochonk_coded_linear_supports(n, k));
        const WeightId id = parameter(std::move(name), std::move(shape), QType::BF16, input, codes ? Residency::File : Residency::Device);
        if (codes) { coded.push_back({.id = id, .matrix = {.code = code, .n = n, .k = k}}); }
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
    std::vector<CodedWeight> coded;

private:
    bool coded_;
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
    out.query       = b.matrix(p + "query", {c.gdp.query_rows(), h}, ops::NemochonkCode::Bf16c, x);
    out.key         = b.matrix(p + "key", {c.gdp.key_rows(), h}, ops::NemochonkCode::Bf16c, x);
    out.value       = b.matrix(p + "value", {c.gdp.value_rows(), h}, ops::NemochonkCode::Bf16c, x);
    // The gate stays BF16: at 1,536 rows the coded linear is slower.
    out.gate        = b.parameter(p + "gate", {c.gdp.output_rows(), h}, QType::BF16, x);
    out.decay       = b.parameter(p + "decay", {heads, h}, QType::BF16, x);
    out.beta        = b.parameter(p + "beta", {heads * c.gdp.householder, h}, QType::BF16, x);
    out.output      = b.matrix(p + "output", {h, c.gdp.output_rows()}, ops::NemochonkCode::Bf16c, p + "gated_output");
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
    out.query                 = b.matrix(p + "query", {q, h}, ops::NemochonkCode::Mxfp8, x);
    out.key                   = b.parameter(p + "key", {d, h}, QType::BF16, x);
    out.value                 = b.parameter(p + "value", {d, h}, QType::BF16, x);
    out.output                = b.matrix(p + "output", {h, q}, ops::NemochonkCode::Mxfp8, p + "context");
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
    return {b.matrix(prefix + "ffn/up", {f, h}, ops::NemochonkCode::Mxfp8, prefix + "ffn_input"),
            b.matrix(prefix + "ffn/down", {h, f}, ops::NemochonkCode::Mxfp8, prefix + "ffn/activation")};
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
    out.shared_up   = b.matrix(p + "shared_up", {shared, h}, ops::NemochonkCode::Mxfp8, xf);
    out.shared_down = b.matrix(p + "shared_down", {h, shared}, ops::NemochonkCode::Mxfp8, p + "shared_activation");
    out.experts     = b.parameter(p + "experts", {e, latent, c.moe.expert_intermediate}, QType::MXFP4, p + "latent",
                                  Residency::File);
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& c) {
    TextWeights out;
    // The token embedding (1.5 GiB) lives in pinned, mapped RAM: a call reads one 6 KiB row a token over PCIe, and
    // the VRAM goes to the routed experts' frames instead (about 480 more records).
    out.token_embedding = b.parameter("text/token_embedding", {c.vocab_size, c.hidden_size}, QType::BF16, {}, Residency::Pinned);
    out.output_head     = b.matrix("text/output_head", {c.vocab_size, c.hidden_size}, ops::NemochonkCode::Bf16c, "text/final_hidden", true);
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
    out.projection     = b.matrix("mtp/projection", {h, 2 * h}, ops::NemochonkCode::Mxfp8, "mtp/input");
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

// Where a coded matrix's BF16 rows start in the artifact.
std::uint64_t matrix_offset(const artifact::Reader& reader, const artifact::ParameterReference& reference, const ops::NemochonkCodedMatrix& m) {
    const auto& parts = reference.binding.parts;
    if (parts.size() != 1 || !reference.binding.whole_object) { throw ArtifactError(reference.name + ": not one whole object"); }
    const auto& g = reader.geometry(parts.front().object);
    if (g.format != QType::BF16 || g.layout != QuantLayout::Contiguous || g.elements != static_cast<std::uint64_t>(m.n) * m.k) {
        throw ArtifactError(reference.name + ": not a contiguous BF16 matrix");
    }
    return artifact::object_offset(reader.directory().object(parts.front().object));
}

std::uint64_t coded_stride(const ops::NemochonkCodedMatrix& m) { return (ops::nemochonk_coded_bytes(m.code, m.n, m.k) + 255) / 256 * 256; }

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string("nemochonk load: ") + what + ": " + cudaGetErrorString(error)); }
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
    std::vector<CodedWeight> coded;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
LoadPlan::~LoadPlan()                              = default;

const TextConfig& LoadPlan::config() const { return impl_->config; }
const TextWeights& LoadPlan::weights() const { return impl_->weights; }
const FrontendResources& LoadPlan::resources() const { return impl_->resources; }
std::uint64_t LoadPlan::device_bytes() const {
    std::uint64_t bytes = impl_->materialization.device_capacity(0);
    for (const auto& c : impl_->coded) { bytes += coded_stride(c.matrix); }
    return bytes;
}
std::uint64_t LoadPlan::pinned_bytes() const { return impl_->materialization.pinned_capacity_bytes; }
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

bool LoadOptions::coded_weights_by_default() {
    const char* v = std::getenv("NINFER_NEMOCHONK_CODED");
    return v == nullptr || std::string_view(v) != "0";
}

LoadPlan plan_load(const artifact::Reader& reader, const LoadOptions& options) {
    auto out    = std::make_unique<LoadPlan::Impl>();
    out->config = parse_config(reader.directory());
    artifact::Binder binder(reader);
    out->resources = bind_resources(binder, out->config);
    Bindings bindings(binder, options.coded_weights);
    for (std::size_t i = 0; i < out->config.blocks.size(); ++i) {
        if (out->config.blocks[i].ffn != Ffn::Moe) { continue; }
        const std::uint64_t rows = bindings.rows("text/blocks/" + std::to_string(i) + "/moe/shared_up");
        if (rows == 0 || rows > 0xFFFFFFFFULL || (out->config.shared_intermediate != 0 && rows != out->config.shared_intermediate)) {
            throw ArtifactError("text/blocks/" + std::to_string(i) + "/moe/shared_up: every MoE block's shared expert must have one width");
        }
        out->config.shared_intermediate = static_cast<std::uint32_t>(rows);
    }
    out->weights    = bind_text(bindings, out->config);
    if (options.mtp) {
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
    out->coded = std::move(bindings.coded);
    for (auto& coded : out->coded) {
        coded.artifact_offset = matrix_offset(reader, out->references.at(coded.id.index), coded.matrix);
        // The head takes a column a row of the call, never a whole chunk.
        if (coded.id.index != out->weights.output_head.index) {
            out->config.coded_scratch_bytes =
                std::max(out->config.coded_scratch_bytes, static_cast<std::uint64_t>(coded.matrix.n) * coded.matrix.k * 2);
        }
    }
    out->materialization  = std::move(binder).finish();
    out->info.name        = reader.directory().metadata.value("name", std::string("NemoChonk-Nano-95B-A7B"));
    out->info.artifact_id = reader.artifact_id();
    return LoadPlan(std::move(out));
}

const ops::NemochonkCodedMatrix* Model::coded(WeightId id) const noexcept {
    for (const auto& c : coded_) {
        if (c.id.index == id.index) { return &c.matrix; }
    }
    return nullptr;
}

void Model::load_coded(const artifact::Reader& reader, std::vector<CodedWeight> coded, const StartupObserver* observer,
                       const FallbackCheck& check) {
    const auto started = std::chrono::steady_clock::now();
    // 32 MiB of rows at a time through two slots: the next read overlaps this one's copy and encode.
    constexpr std::uint64_t kSlotBytes = 32ULL << 20;
    std::uint64_t memory = 0, total = 0;
    for (const auto& c : coded) {
        memory += coded_stride(c.matrix);
        total += static_cast<std::uint64_t>(c.matrix.n) * c.matrix.k * 2;
    }
    const StartupObserver none{};
    StartupPhaseScope phase(observer != nullptr ? *observer : none, StartupPhase::WeightsReencode, StartupProgressUnit::Bytes, total);
    coded_memory_ = DeviceBuffer(memory);
    std::array<PinnedHostBuffer, 2> host{PinnedHostBuffer(kSlotBytes), PinnedHostBuffer(kSlotBytes)};
    std::array<DeviceBuffer, 2> staging{DeviceBuffer(kSlotBytes), DeviceBuffer(kSlotBytes)};
    DeviceBuffer counters(coded.size() * sizeof(unsigned long long)); // the values each matrix's code does not hold
    cudaStream_t stream = nullptr;
    std::array<cudaEvent_t, 2> done{};
    struct Release { // the stream drains before the staging above goes, whatever throws
        cudaStream_t& stream;
        std::array<cudaEvent_t, 2>& done;
        ~Release() {
            if (stream != nullptr) { (void)cudaStreamSynchronize(stream), (void)cudaStreamDestroy(stream); }
            for (auto& event : done) {
                if (event != nullptr) { (void)cudaEventDestroy(event); }
            }
        }
    } release{stream, done};
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    for (auto& event : done) { cuda_ok(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event"); }
    cuda_ok(cudaMemsetAsync(counters.p, 0, counters.bytes, stream), "counters");

    std::uint64_t read = 0;
    int slot           = 0;
    // The matrix's BF16 rows on the device a slot at a time: use(rows, first, count).
    const auto stream_rows = [&](const CodedWeight& c, const auto& use) {
        const std::uint64_t row_bytes = static_cast<std::uint64_t>(c.matrix.k) * 2;
        const auto step               = static_cast<std::int32_t>(kSlotBytes / row_bytes);
        for (std::int32_t first = 0; first < c.matrix.n; first += step) {
            const std::int32_t count  = std::min(step, c.matrix.n - first);
            const std::uint64_t bytes = static_cast<std::uint64_t>(count) * row_bytes;
            const auto at             = static_cast<std::size_t>(slot);
            cuda_ok(cudaEventSynchronize(done[at]), "staging"); // this slot's previous copy has finished
            auto* out = static_cast<std::byte*>(host[at].data());
            reader.read_into(c.artifact_offset + static_cast<std::uint64_t>(first) * row_bytes, std::span<std::byte>(out, bytes));
            cuda_ok(cudaMemcpyAsync(staging[at].p, out, bytes, cudaMemcpyHostToDevice, stream), "upload");
            use(staging[at].p, first, count);
            cuda_ok(cudaEventRecord(done[at], stream), "record");
            slot ^= 1;
            read += bytes;
            phase.progress(std::min(read, total), total);
        }
    };
    auto* base = static_cast<std::uint8_t*>(coded_memory_.p);
    for (std::size_t i = 0; i < coded.size(); ++i) {
        CodedWeight& c = coded[i];
        c.matrix.data  = base;
        stream_rows(c, [&](const void* rows, std::int32_t first, std::int32_t count) {
            ops::nemochonk_encode(rows, first, count, c.matrix, base, static_cast<unsigned long long*>(counters.p) + i, stream);
        });
        base += coded_stride(c.matrix);
    }
    std::vector<unsigned long long> inexact(coded.size());
    cuda_ok(cudaMemcpyAsync(inexact.data(), counters.p, counters.bytes, cudaMemcpyDeviceToHost, stream), "counters");
    cuda_ok(cudaStreamSynchronize(stream), "encode");
    std::uint64_t fallback = 0;
    for (std::size_t i = 0; i < coded.size(); ++i) {
        if (inexact[i] != 0) { fallback += static_cast<std::uint64_t>(coded[i].matrix.n) * coded[i].matrix.k * 2; }
    }
    if (fallback != 0 && check) { check(fallback); }
    for (std::size_t i = 0; i < coded.size(); ++i) {
        const CodedWeight& c = coded[i];
        if (inexact[i] == 0) {
            coded_.push_back(c);
            continue;
        }
        // A matrix with a value outside its code stays BF16 (its coded bytes are left unused).
        const std::uint64_t shape[2] = {static_cast<std::uint64_t>(c.matrix.n), static_cast<std::uint64_t>(c.matrix.k)};
        kept_memory_.emplace_back(static_cast<std::size_t>(shape[0] * shape[1] * 2));
        auto* to = static_cast<std::byte*>(kept_memory_.back().p);
        stream_rows(c, [&](const void* rows, std::int32_t first, std::int32_t count) {
            const std::size_t row_bytes = static_cast<std::size_t>(shape[1]) * 2;
            cuda_ok(cudaMemcpyAsync(to + static_cast<std::size_t>(first) * row_bytes, rows, static_cast<std::size_t>(count) * row_bytes,
                                    cudaMemcpyDeviceToDevice, stream), "copy");
        });
        auto parent      = std::make_unique<WeightParent>();
        parent->geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
        parent->data     = to;
        bound_.at(c.id.index).view = WeightView{{shape[0], shape[1]}, {{parent.get(), 0, parent->geometry.elements}}};
        kept_parents_.push_back(std::move(parent));
    }
    cuda_ok(cudaStreamSynchronize(stream), "load");
    coded_load_ = {.read_bytes    = read,
                   .staging_bytes = 2 * kSlotBytes,
                   .seconds       = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                   .coded         = static_cast<std::uint32_t>(coded_.size()),
                   .kept_bf16     = static_cast<std::uint32_t>(kept_parents_.size())};
    phase.complete(total, total);
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device, const StartupObserver* observer, const FallbackCheck& check) {
    auto& p      = *plan.impl_;
    const artifact::Reader& reader = *p.materialization.source;
    auto backing = artifact::materialize(*p.materialization.source, std::move(p.materialization), device, observer);
    std::vector<BoundWeight> bound;
    bound.reserve(p.references.size());
    for (auto& reference : p.references) {
        // A bank left in the file has no view: the expert cache reads it.
        bound.push_back({reference.name, reference.residency == Residency::File ? WeightView{} : artifact::bind_view(reference, backing)});
    }
    auto model = std::unique_ptr<Model>(new Model(std::move(p.config), std::move(p.weights), std::move(bound), std::move(p.file_banks),
                                            std::move(p.resources), std::move(p.info), std::move(backing)));
    if (!p.coded.empty()) { model->load_coded(reader, std::move(p.coded), observer, check); }
    return model;
}

} // namespace ninfer::models::nemochonk
