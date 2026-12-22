// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// NemoChonk: the text config the converter writes (tools/convert/nemochonk.py) parses into the per-block plan the
// forward follows, and refusals name what is wrong. With NINFER_NEMOCHONK_FIXTURE set (a directory holding the
// tiny.ninfer of tools/nemochonk/make_runtime_fixture.py; CTest generates it first when a Python with torch is
// configured) the whole parameter set binds against the converted artifact: every parameter's name, shape and
// format per block kind, the expert banks left in the file, and the kernel-size checks. No device is touched.

#include "artifact/reader.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/execution/forward.h"
#include "models/nemochonk/model.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using ninfer::artifact::Json;
namespace nc = ninfer::models::nemochonk;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

// The converter's text config for tests/convert/nemochonk_fixture.py (pattern M-*EMEM).
Json tiny_config() {
    return Json::parse(R"({
      "architectures": ["NemoChonkForCausalLM"], "model_type": "nemochonk_text", "hidden_size": 64, "vocab_size": 1272,
      "max_position_embeddings": 4096, "rms_norm_eps": 1e-05,
      "blocks": [{"mixer": "gdp", "ffn": "dense"}, {"mixer": "dsa", "ffn": "moe"}, {"mixer": "gdp", "ffn": "moe"},
                 {"mixer": "gdp", "ffn": "none"}],
      "wide_residual": {"streams": 3, "max_forget": 0.1},
      "gdp": {"heads": 2, "key_dim": 16, "value_dim": 8, "conv_kernel": 4, "householder": 3},
      "attention": {"heads": 2, "head_dim": 32, "kv_fp8": true},
      "indexer": {"heads": 2, "head_dim": 16, "top_k": 8, "norm_eps": 1e-06, "fp8": true},
      "ffn": {"intermediate_size": 96, "relu2_clamp": 16.0},
      "moe": {"experts": 4, "top_k": 2, "routed_scale": 3.16, "expert_intermediate": 64, "latent": 32},
      "mtp": {"layers": 1, "depth": 3, "kv_fp8": false, "indexer_fp8": true}, "unembedding_fp32": true})");
}

void config_parse() {
    const nc::TextConfig c = nc::parse_config(tiny_config());
    check(c.hidden_size == 64 && c.vocab_size == 1272 && c.streams == 3, "the trunk sizes");
    check(c.blocks.size() == 4, "four blocks");
    check(c.gdp_blocks() == 3 && c.dsa_blocks() == 1 && c.moe_blocks() == 2, "three GDP, one DSA, two MoE blocks");
    check(c.blocks[0].mixer == nc::Mixer::Gdp && c.blocks[0].ffn == nc::Ffn::Dense && c.blocks[0].mixer_index == 0, "block 0: GDP 0 + dense");
    check(c.blocks[1].mixer == nc::Mixer::Dsa && c.blocks[1].ffn == nc::Ffn::Moe && c.blocks[1].mixer_index == 0 && c.blocks[1].moe_index == 0,
          "block 1: DSA 0 + MoE 0");
    check(c.blocks[2].mixer == nc::Mixer::Gdp && c.blocks[2].mixer_index == 1 && c.blocks[2].moe_index == 1, "block 2: GDP 1 + MoE 1");
    check(c.blocks[3].ffn == nc::Ffn::None && c.blocks[3].mixer_index == 2, "block 3: GDP 2 alone");
    check(c.gdp.key_rows() == 2 * 3 * 16 && c.gdp.value_rows() == 2 * 3 * 8 && c.gdp.conv_channels() == 32 + 96 + 48,
          "GDP rows count the Householder keys and values");
    check(c.moe.top_k == 2 && c.moe.latent == 32 && c.indexer.top_k == 8, "MoE and indexer sizes");
    check(c.shared_intermediate == 0, "the shared expert's width comes from the artifact, not the config");
    // The DSA kernels take 16 x 256 heads: the tiny converter fixture's 2 x 32 are refused, by name.
    check(refusal([&] { nc::check_kernel_support(c); }).find("16 query heads") != std::string::npos, "kernel sizes are checked");

    const auto refused = [&](const char* what, auto&& edit) {
        Json j = tiny_config();
        edit(j);
        const std::string message = refusal([&] { (void)nc::parse_config(j); });
        check(message.find("NemoChonk") != std::string::npos, std::string("refused: ") + what + " (" + message + ")");
    };
    refused("another architecture", [](Json& j) { j["architectures"] = Json::array({"MistralForCausalLM"}); });
    refused("BF16 K/V", [](Json& j) { j["attention"]["kv_fp8"] = false; });
    refused("a BF16 indexer", [](Json& j) { j["indexer"]["fp8"] = false; });
    refused("BF16 logits", [](Json& j) { j["unembedding_fp32"] = false; });
    refused("top-k above the experts", [](Json& j) { j["moe"]["top_k"] = 5; });
    refused("an unknown mixer", [](Json& j) { j["blocks"][0]["mixer"] = "mamba"; });
    refused("an unknown FFN", [](Json& j) { j["blocks"][0]["ffn"] = "swiglu"; });
    refused("max_forget above 1", [](Json& j) { j["wide_residual"]["max_forget"] = 1.5; });
}

// Every parameter of the converted fixture, as the forward reads it.
void artifact_plan(const std::filesystem::path& path) {
    ninfer::artifact::Reader reader(path);
    check(nc::is_nemochonk(reader), "the fixture is recognised as NemoChonk");
    const nc::LoadPlan plan = nc::plan_load(reader);
    const nc::TextConfig& c = plan.config();
    check(c.attention.heads == 16 && c.attention.head_dim == 256 && c.indexer.heads == 4 && c.indexer.head_dim == 128 && c.gdp.key_dim == 32,
          "the fixture has the kernels' sizes");
    check(c.shared_intermediate == 64, "the shared expert's width is read from moe/shared_up");
    check(refusal([&] { nc::check_kernel_support(c); }).empty(), "the fixture passes the kernel-size checks");

    std::map<std::string, nc::LoadPlan::Parameter> by_name;
    for (const auto& p : plan.parameters()) { by_name[p.name] = p; }
    const auto expect = [&](const std::string& name, std::vector<std::uint64_t> shape, ninfer::QType format, bool in_file = false) {
        const auto it = by_name.find(name);
        if (it == by_name.end()) {
            check(false, "bound: " + name);
            return;
        }
        check(it->second.shape == shape, "shape of " + name);
        check(it->second.format == format, "format of " + name);
        check(it->second.in_file == in_file, "residency of " + name);
    };
    using ninfer::QType;
    const std::uint64_t D = c.hidden_size, V = c.vocab_size, S = c.streams;
    expect("text/token_embedding", {V, D}, QType::BF16);
    expect("text/output_head", {V, D}, QType::BF16);
    expect("text/readout_logit", {S}, QType::BF16);
    expect("text/final_norm", {D}, QType::BF16);
    // Block 0: GDP + dense FFN.
    const std::string b0 = "text/blocks/0/";
    expect(b0 + "gdp/query", {c.gdp.query_rows(), D}, QType::BF16);
    expect(b0 + "gdp/key", {c.gdp.key_rows(), D}, QType::BF16);
    expect(b0 + "gdp/value", {c.gdp.value_rows(), D}, QType::BF16);
    expect(b0 + "gdp/output", {D, c.gdp.output_rows()}, QType::BF16);
    expect(b0 + "gdp/a_log", {c.gdp.heads}, QType::BF16);
    expect(b0 + "ffn/up", {c.ffn_intermediate, D}, QType::BF16);
    expect(b0 + "ffn/down", {D, c.ffn_intermediate}, QType::BF16);
    // Block 1: DSA + MoE.
    const std::string b1 = "text/blocks/1/";
    expect(b1 + "dsa/query", {c.attention.query_rows(), D}, QType::BF16);
    expect(b1 + "dsa/key", {c.attention.head_dim, D}, QType::BF16);
    expect(b1 + "dsa/output", {D, c.attention.query_rows()}, QType::BF16);
    expect(b1 + "indexer/query", {std::uint64_t(c.indexer.heads) * c.indexer.head_dim, D}, QType::BF16);
    expect(b1 + "moe/router", {c.moe.experts, D}, QType::BF16);
    expect(b1 + "moe/router_bias", {c.moe.experts}, QType::FP32);
    expect(b1 + "moe/latent_down", {c.moe.latent, D}, QType::BF16);
    expect(b1 + "moe/shared_up", {c.shared_intermediate, D}, QType::BF16);
    expect(b1 + "moe/experts", {c.moe.experts, c.moe.latent, c.moe.expert_intermediate}, QType::MXFP4, true);
    expect("text/blocks/2/moe/experts", {c.moe.experts, c.moe.latent, c.moe.expert_intermediate}, QType::MXFP4, true);
    // Block 3: GDP alone, no FFN weights.
    check(by_name.count("text/blocks/3/gdp/query") == 1, "block 3's GDP is bound");
    check(by_name.count("text/blocks/3/ffn/up") == 0 && by_name.count("text/blocks/3/moe/router") == 0, "block 3 has no FFN");
    check(by_name.count("text/blocks/0/moe/router") == 0 && by_name.count("text/blocks/1/gdp/query") == 0, "no parameter of another kind");
    bool no_mtp = true;
    for (const auto& [name, p] : by_name) { no_mtp = no_mtp && name.rfind("mtp/", 0) != 0; }
    check(no_mtp, "a plain load binds no MTP parameter");

    const auto& banks = plan.file_banks();
    check(banks.size() == 2, "one file bank per MoE block");
    for (const auto& bank : banks) {
        check(bank.format == QType::MXFP4 && bank.experts == c.moe.experts && bank.record_stride != 0 && bank.artifact_offset != 0,
              "a bank's records are in the file");
    }
    check(plan.device_bytes() > 0, "the dense weights have a size");
    const std::uint64_t table_bytes = std::uint64_t(c.vocab_size) * c.hidden_size * 2;
    check(plan.pinned_bytes() >= table_bytes && plan.pinned_bytes() < table_bytes + (1U << 20), "the token embedding is the pinned part");

    // With the MTP layer: its parameters, its bank after the MoE blocks', more device bytes.
    check(nc::has_mtp(reader), "the fixture carries the MTP layer");
    check(c.mtp.layers == 1 && c.mtp.depth == 3 && !c.mtp.kv_fp8 && c.mtp.indexer_fp8, "the MTP config is parsed");
    const nc::LoadPlan with = nc::plan_load(reader, {.mtp = true});
    std::map<std::string, nc::LoadPlan::Parameter> mtp_names;
    for (const auto& p : with.parameters()) { mtp_names[p.name] = p; }
    const auto has = [&](const std::string& name, std::vector<std::uint64_t> shape, ninfer::QType format, bool in_file = false) {
        const auto it = mtp_names.find(name);
        check(it != mtp_names.end() && it->second.shape == shape && it->second.format == format && it->second.in_file == in_file,
              "MTP parameter " + name);
    };
    has("mtp/projection", {D, 2 * D}, QType::BF16);
    has("mtp/embed_norm", {D}, QType::BF16);
    has("mtp/final_norm", {D}, QType::BF16);
    has("mtp/dsa/query", {c.attention.query_rows(), D}, QType::BF16);
    has("mtp/indexer/key", {c.indexer.head_dim, D}, QType::BF16);
    has("mtp/moe/shortcut_norm", {D}, QType::BF16);
    has("mtp/moe/router", {c.moe.experts, D}, QType::BF16);
    has("mtp/moe/experts", {c.moe.experts, c.moe.latent, c.moe.expert_intermediate}, QType::MXFP4, true);
    check(mtp_names.count("mtp/moe/shortcut_read_logit") == 0, "the MTP layer has no wide-residual read");
    check(with.weights().mtp.has_value() && !with.weights().mtp->moe.shortcut.logit.valid(), "the MTP weights are bound");
    check(with.file_banks().size() == 3 && with.file_banks()[2].artifact_offset != banks[0].artifact_offset &&
              with.file_banks()[2].artifact_offset != banks[1].artifact_offset,
          "the MTP bank follows the MoE blocks' banks");
    check(with.device_bytes() > plan.device_bytes(), "the MTP layer's dense weights take device memory");

    // The forward's memory plan: the DSA stores grow with the context, the workspace with the chunk.
    const auto small = nc::forward_bytes(c, {.max_context = 64, .max_chunk = 8});
    const auto big   = nc::forward_bytes(c, {.max_context = 4096, .max_chunk = 8});
    const auto wide  = nc::forward_bytes(c, {.max_context = 64, .max_chunk = 512});
    check(big.state > small.state && big.workspace >= small.workspace, "the state grows with the context");
    check(wide.workspace > small.workspace && wide.state == small.state, "the workspace grows with the chunk");
}

} // namespace

int main() {
    config_parse();
    const char* dir = std::getenv("NINFER_NEMOCHONK_FIXTURE");
    if (dir != nullptr && dir[0] != '\0') {
        artifact_plan(std::filesystem::path(dir) / "tiny.ninfer");
    } else {
        std::printf("NINFER_NEMOCHONK_FIXTURE is not set: the artifact half did not run\n");
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("nemochonk load: all checks passed\n");
    return 0;
}
