// Adapted from Infernix a3edb450 src/models/qwen4_exp/config.cpp (Apache-2.0).
// Modified for NInfer-3090: the n-gram table format is a GGML block format (ggml_iq4_nl rows); no
// load options (vision, MTP, proposal head, YaRN, W4A16 banks); the architecture is recognised by
// its config names rather than the engine registry (Engine integration is a later milestone).

#include "models/qwen4_exp/config.h"

#include "artifact/formats.h"
#include "artifact/schema.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

// The registry's names of Architecture::Qwen4Exp (models/registry.cpp).
constexpr const char* kArchitecture = "Qwen4ExpForCausalLM";
constexpr const char* kModelType    = "qwen4_exp_text";

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) { return integer(config.at(name), name); }

std::uint64_t wide(const Json& config, const char* name) { return artifact::require_u64(config.at(name), name, true); }

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) { throw ArtifactError(std::string(name) + " must be positive finite FP32"); }
    return result;
}

RopeConfig rope(const Json& value, std::uint32_t head_dim) {
    require_members(value, {"rope_theta", "partial_rotary_factor"}, {"mrope_section", "rope_type"}, "text RoPE");
    RopeConfig out;
    out.theta          = positive_float(value, "rope_theta");
    const float factor = positive_float(value, "partial_rotary_factor");
    out.rotary_dim     = static_cast<std::uint32_t>(double(head_dim) * factor);
    if (factor > 1 || !out.rotary_dim || out.rotary_dim % 2) {
        throw ArtifactError("rotary dimension must be positive, even and within the head");
    }
    if (value.contains("rope_type") && value.at("rope_type") != "default") {
        throw ArtifactError("rope_type must be default (no RoPE scaling is implemented)");
    }
    if (!value.contains("mrope_section")) {
        // A text-only config: plain RoPE, which is MRoPE with every pair on the text axis (a text
        // prompt's three axes carry the same position).
        out.mrope_section = {out.rotary_dim / 2, 0, 0};
        return out;
    }
    const auto& sections = value.at("mrope_section");
    if (!sections.is_array() || sections.size() != 3) { throw ArtifactError("MRoPE requires three sections"); }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] = integer(sections[i], "MRoPE section", false);
        sum += out.mrope_section[i];
    }
    if (sum != out.rotary_dim / 2) { throw ArtifactError("MRoPE sections differ from the rotary width"); }
    // Interleaved MRoPE assigns pair i to axis i % 3 while that axis has pairs left; the sections
    // must be exactly those counts (11, 11, 10 for 32 pairs).
    std::array<std::uint32_t, 3> counts{};
    for (std::uint32_t pair = 0; pair < out.rotary_dim / 2; ++pair) {
        const std::uint32_t axis = pair % 3 == 1 && pair < 3U * out.mrope_section[1]   ? 1
                                   : pair % 3 == 2 && pair < 3U * out.mrope_section[2] ? 2
                                                                                        : 0;
        ++counts[axis];
    }
    if (counts != out.mrope_section) { throw ArtifactError("MRoPE sections exceed interleaved axis ranges"); }
    return out;
}

NgramTableConfig ngram_table(const Json& value, std::uint64_t hash_rows, std::uint32_t head_width);

} // namespace

std::uint32_t ngram_row_bytes(QType format, std::uint32_t head_width) noexcept {
    if (head_width == 0) { return 0; }
    if (format == QType::BF16) { return 2 * head_width; }
    if (format != QType::GGML_IQ4_NL && format != QType::GGML_Q8_0) { return 0; }
    const auto block = ggml_block(format);
    return head_width % block.values == 0 ? head_width / block.values * block.bytes : 0;
}

NgramTableConfig ngram_table_from_header(std::span<const std::byte> header, const NgramTableConfig& bound,
                                         std::uint32_t head_width) {
    // tools/artifact/ngram_volume.py: magic, version 2, header bytes, rows, row bytes, rows per block,
    // block bytes, blocks, volume id (16 bytes at 44), row format (32 NUL-padded bytes at 60).
    constexpr char kMagic[8] = {'N', 'I', 'N', 'F', 'E', 'R', 'N', 'G'};
    if (header.size() < 92) { throw std::invalid_argument("short n-gram volume header"); }
    const auto u32 = [&](std::size_t at) {
        std::uint32_t v = 0;
        std::memcpy(&v, header.data() + at, sizeof(v));
        return v;
    };
    const auto u64 = [&](std::size_t at) {
        std::uint64_t v = 0;
        std::memcpy(&v, header.data() + at, sizeof(v));
        return v;
    };
    if (std::memcmp(header.data(), kMagic, 8) != 0 || u32(8) != 2) {
        throw std::invalid_argument("not a version 2 n-gram volume");
    }
    const auto* name = reinterpret_cast<const char*>(header.data() + 60);
    const std::string format(name, strnlen(name, 32));
    // As the Python reader: the name is NUL-padded and the rest of the header is zero.
    const auto zero = [](std::span<const std::byte> bytes) {
        return std::all_of(bytes.begin(), bytes.end(), [](std::byte b) { return b == std::byte{0}; });
    };
    if (!zero(header.subspan(60 + format.size(), 32 - format.size())) || !zero(header.subspan(92))) {
        throw std::invalid_argument("n-gram volume header has bytes past its fields");
    }
    NgramTableConfig out = bound;
    try {
        out.format = artifact::parse_format(format);
    } catch (const std::exception&) {
        throw std::invalid_argument("n-gram volume row format '" + format + "' is unknown");
    }
    out.header_bytes   = u32(12);
    out.rows           = u64(16);
    out.row_bytes      = u32(24);
    out.rows_per_block = u32(28);
    out.block_bytes    = u32(32);
    out.blocks         = u64(36);
    std::memcpy(out.volume_id.data(), header.data() + 44, 16);
    if (out.rows != bound.rows || out.volume_id != bound.volume_id) {
        throw std::invalid_argument("n-gram volume does not hold this artifact's table (row count or volume id differ)");
    }
    const std::uint32_t row_bytes = ngram_row_bytes(out.format, head_width);
    if (row_bytes == 0) {
        throw std::invalid_argument("n-gram volume rows are " + format + ", the engine decodes ggml_iq4_nl, ggml_q8_0 or bf16");
    }
    if (out.row_bytes != row_bytes || out.header_bytes != 4096 || out.block_bytes != 4096 ||
        out.rows_per_block != out.block_bytes / out.row_bytes ||
        out.blocks != (out.rows + out.rows_per_block - 1) / out.rows_per_block) {
        throw std::invalid_argument("n-gram volume geometry is inconsistent with its row format");
    }
    out.file_bytes = std::uint64_t(out.header_bytes) + out.blocks * out.block_bytes;
    return out;
}

namespace {

NgramTableConfig ngram_table(const Json& value, std::uint64_t hash_rows, std::uint32_t head_width) {
    require_members(value,
                    {"format", "rows", "row_bytes", "rows_per_block", "block_bytes", "header_bytes", "blocks",
                     "file_bytes", "volume_id"},
                    {}, "n-gram table");
    NgramTableConfig out;
    out.format = artifact::parse_format(artifact::require_id(value.at("format"), "n-gram table format"));
    if (out.format != QType::GGML_IQ4_NL && out.format != QType::GGML_Q8_0 && out.format != QType::BF16) {
        throw ArtifactError("n-gram table rows must be ggml_iq4_nl, ggml_q8_0 or bf16");
    }
    out.rows           = wide(value, "rows");
    out.row_bytes      = dimension(value, "row_bytes");
    out.rows_per_block = dimension(value, "rows_per_block");
    out.block_bytes    = dimension(value, "block_bytes");
    out.header_bytes   = dimension(value, "header_bytes");
    out.blocks         = wide(value, "blocks");
    out.file_bytes     = wide(value, "file_bytes");
    if (out.rows != hash_rows) { throw ArtifactError("n-gram table rows differ from the hash domain"); }
    const std::uint32_t row_bytes = ngram_row_bytes(out.format, head_width);
    if (row_bytes == 0 || out.row_bytes != row_bytes ||
        out.block_bytes != 4096 || out.header_bytes != 4096 || out.rows_per_block != out.block_bytes / out.row_bytes ||
        out.blocks != (out.rows + out.rows_per_block - 1) / out.rows_per_block ||
        out.file_bytes != std::uint64_t(out.header_bytes) + out.blocks * out.block_bytes) {
        throw ArtifactError("n-gram table geometry is inconsistent");
    }
    const auto& id = value.at("volume_id");
    if (!id.is_string() || id.get<std::string>().size() != 32) {
        throw ArtifactError("n-gram volume_id must be 32 hex digits (bind a volume when converting)");
    }
    const std::string hex = id.get<std::string>();
    for (std::size_t i = 0; i < 16; ++i) {
        out.volume_id[i] = static_cast<std::uint8_t>(std::stoul(hex.substr(2 * i, 2), nullptr, 16));
    }
    return out;
}

// Keys of the routed-expert feed-forward, the dense one and the PLE injection. A config holds the
// keys of its own feed-forward kind and, with a PLE layer, the PLE keys.
constexpr std::string_view kMoeKeys[] = {"num_experts", "num_experts_per_tok", "moe_intermediate_size",
                                         "shared_expert_intermediate_size", "norm_topk_prob"};
constexpr std::string_view kPleKeys[] = {"ple_embed_dim",        "ple_conv_kernel_size",
                                         "ngram_size",           "heads_per_ngram",
                                         "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by",
                                         "seed",                 "split_ngram_parts",
                                         "ngram_table"};

void require_keys(const Json& value, std::span<const std::string_view> keys, bool present, std::string_view what) {
    for (const auto key : keys) {
        if (value.contains(key) != present) {
            throw ArtifactError(std::string(what) + (present ? " requires " : " must not hold ") + std::string(key));
        }
    }
}

MixerKind mixer_kind(const Json& layer) {
    // transformers names the QSA layer indexed_attention; the checkpoints' configs full_attention.
    if (layer == "full_attention" || layer == "indexed_attention") { return MixerKind::Attention; }
    if (layer == "linear_attention") { return MixerKind::Gdn; }
    throw ArtifactError("unknown text layer_type");
}

std::optional<PleConfig> ple(const Json& value, const TextConfig& out) {
    const auto& ids = value.at("ple_layer_ids");
    if (!ids.is_array() || ids.size() > 1) { throw ArtifactError("Qwen4Exp implements at most one PLE layer"); }
    if (ids.empty()) {
        require_keys(value, kPleKeys, false, "a config without PLE layers");
        return std::nullopt;
    }
    require_keys(value, kPleKeys, true, "a PLE layer");
    // ple_layer_ids is one-based: id i injects before decoder layer i - 1.
    const auto id = integer(ids[0], "PLE layer id");
    if (id > out.num_hidden_layers || out.layer_types[id - 1] != MixerKind::Gdn) {
        throw ArtifactError("the PLE layer must be a linear-attention layer");
    }
    if (out.eos_token_id < 0) { throw ArtifactError("a PLE layer requires eos_token_id (the n-gram EOS)"); }
    PleConfig p;
    p.layer       = id - 1;
    p.embed_dim   = dimension(value, "ple_embed_dim");
    p.conv_kernel = dimension(value, "ple_conv_kernel_size");
    if (dimension(value, "split_ngram_parts") != 1) { throw ArtifactError("the n-gram table must be one part"); }
    p.ngram = NgramConfig{.vocab_size                         = out.vocab_size,
                          .eos_token_id                       = out.eos_token_id,
                          .ngram_size                         = dimension(value, "ngram_size"),
                          .heads_per_ngram                    = dimension(value, "heads_per_ngram"),
                          .ngram_vocab_size_base              = wide(value, "ngram_vocab_size_base"),
                          .make_ngram_vocab_size_divisible_by = wide(value, "make_ngram_vocab_size_divisible_by"),
                          .seed                               = artifact::require_u64(value.at("seed"), "seed", false)};
    p.conv_dilation = p.ngram.ngram_size;
    // In 64 bits, so heads() below cannot have wrapped.
    if (p.ngram.ngram_size < 2 || p.embed_dim % (std::uint64_t(p.ngram.ngram_size - 1) * p.ngram.heads_per_ngram)) { throw ArtifactError("invalid PLE n-gram geometry"); }
    const NgramHash hash(p.ngram, 0);
    p.table = ngram_table(value.at("ngram_table"), hash.table_rows(), p.head_width());
    return p;
}

TextConfig text(const Json& value) {
    std::vector<std::string_view> optional{"eos_token_id", "intermediate_size"};
    optional.insert(optional.end(), std::begin(kMoeKeys), std::end(kMoeKeys));
    optional.insert(optional.end(), std::begin(kPleKeys), std::end(kPleKeys));
    static constexpr std::string_view required[] = {
        "architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings",
        "tie_word_embeddings", "rms_norm_eps", "layer_types", "num_attention_heads", "num_key_value_heads",
        "head_dim", "rope_parameters", "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
        "linear_value_head_dim", "linear_conv_kernel_dim", "output_gate_type", "hc_count", "hc_lowrank",
        "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
        "ple_layer_ids"};
    if (!value.is_object()) { throw ArtifactError("text config must be an object"); }
    for (const auto key : required) {
        if (!value.contains(key)) { throw ArtifactError("text config: missing " + std::string(key)); }
    }
    for (const auto& [key, unused] : value.items()) {
        if (std::find(std::begin(required), std::end(required), key) == std::end(required) &&
            std::find(optional.begin(), optional.end(), key) == optional.end()) {
            throw ArtifactError("text config: unknown member " + key);
        }
    }
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1 || names[0] != kArchitecture || value.at("model_type") != kModelType) {
        throw ArtifactError("text component is not Qwen4Exp");
    }
    if (value.at("tie_word_embeddings") != false) { throw ArtifactError("Qwen4Exp requires untied embeddings"); }
    TextConfig out;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (value.contains("eos_token_id")) {
        out.eos_token_id = static_cast<std::int32_t>(integer(value.at("eos_token_id"), "eos", false));
        if (static_cast<std::uint32_t>(out.eos_token_id) >= out.vocab_size) {
            throw ArtifactError("eos_token_id exceeds the vocabulary");
        }
    }
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        const MixerKind kind = mixer_kind(layer);
        out.layer_types.push_back(kind);
        out.compact_layer_indices.push_back(kind == MixerKind::Attention ? out.attention_layers++ : out.gdn_layers++);
    }
    out.attention = {dimension(value, "num_attention_heads"), dimension(value, "num_key_value_heads"),
                     dimension(value, "head_dim")};
    if (out.attention.heads % out.attention.kv_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    out.rope = rope(value.at("rope_parameters"), out.attention.head_dim);
    out.gdn  = {dimension(value, "linear_num_key_heads"), dimension(value, "linear_key_head_dim"),
                dimension(value, "linear_num_value_heads"), dimension(value, "linear_value_head_dim"),
                dimension(value, "linear_conv_kernel_dim")};
    if (out.gdn.value_heads % out.gdn.key_heads) { throw ArtifactError("GDN value heads must be divisible by key heads"); }
    const auto& gate = value.at("output_gate_type");
    if (gate == "sigmoid") {
        out.gdn.output_gate = GateActivation::Sigmoid;
    } else if (gate == "silu") {
        out.gdn.output_gate = GateActivation::Silu;
    } else {
        throw ArtifactError("output_gate_type must be sigmoid or silu");
    }
    // The feed-forward kind: routed experts when the config names experts, else one dense SwiGLU.
    const bool routed = value.contains("num_experts") && artifact::require_u64(value.at("num_experts"), "num_experts", false) > 0;
    if (routed) {
        require_keys(value, kMoeKeys, true, "a routed-expert config");
        if (value.at("norm_topk_prob") != true) { throw ArtifactError("Qwen4Exp requires normalized top-k weights"); }
        out.moe = MoeConfig{dimension(value, "num_experts"), dimension(value, "num_experts_per_tok"),
                            dimension(value, "moe_intermediate_size"),
                            dimension(value, "shared_expert_intermediate_size")};
        if (out.moe->top_k > out.moe->experts) { throw ArtifactError("selected experts exceed expert count"); }
        // The expert tier numbers every (layer, expert) pair in 32 bits.
        if (std::uint64_t(out.num_hidden_layers) * out.moe->experts > std::numeric_limits<std::int32_t>::max()) {
            throw ArtifactError("too many experts");
        }
    } else {
        for (const auto key : kMoeKeys) {
            if (key != "num_experts" && value.contains(key)) {
                throw ArtifactError("a dense config must not hold " + std::string(key));
            }
        }
        if (!value.contains("intermediate_size")) { throw ArtifactError("a dense config requires intermediate_size"); }
        out.dense = DenseFfnConfig{dimension(value, "intermediate_size")};
    }
    out.hc = {dimension(value, "hc_count"), dimension(value, "hc_lowrank")};
    if (out.hc.streams < 2) { throw ArtifactError("hc_count must exceed one"); }
    out.qsa = {dimension(value, "indexer_n_heads"), dimension(value, "indexer_head_dim"),
               dimension(value, "indexer_budget"), dimension(value, "indexer_compress_ratio")};
    if (dimension(value, "indexer_kv_heads") != 1 || out.qsa.budget % out.qsa.compress_ratio ||
        out.rope.rotary_dim > out.qsa.index_head_dim) {
        throw ArtifactError("invalid QSA indexer geometry");
    }
    out.ple = ple(value, out);
    return out;
}

} // namespace

bool is_qwen4_exp_config(const artifact::Directory& directory) {
    if (!directory.components.contains("text")) { return false; }
    const auto& config = directory.component("text").config;
    if (!config.contains("architectures") || !config.contains("model_type")) { return false; }
    const auto& names = config.at("architectures");
    return names.is_array() && names.size() == 1 && names[0] == kArchitecture && config.at("model_type") == kModelType;
}

TextConfig parse_config(const artifact::Directory& directory) {
    try {
        return text(directory.component("text").config);
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Qwen4Exp config: ") + error.what());
    }
}

std::string model_label(const TextConfig& c) {
    if (c.moe && c.hidden_size == 2560) { return "Qwen3.8-Flash-Next"; }
    return c.moe ? "Qwen4-35B-A3B" : "Qwen4-27B";
}

std::string log_tag(const TextConfig& c) {
    std::string tag = model_label(c);
    for (char& ch : tag) { ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch))); }
    return tag;
}

} // namespace ninfer::models::qwen4_exp
