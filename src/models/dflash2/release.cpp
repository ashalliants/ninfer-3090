// Written for NInfer-3090. See dflash2.h.

#include "models/dflash2/release.h"

#include "ninfer/ops/dspark_fp32.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace ninfer::models::dflash2 {
namespace {

using Json = nlohmann::json;

// A release is about 1 GB; a file far past that is not a DFlash2 drafter.
constexpr std::uint64_t kMaxFileBytes = 4ULL << 30;

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument("--draft-model: " + message); }
void require(bool condition, const std::string& message) {
    if (!condition) { fail(message); }
}

std::uint32_t dimension(const Json& v, const char* key) {
    require(v.contains(key) && v.at(key).is_number_unsigned() && v.at(key).get<std::uint64_t>() > 0 && v.at(key).get<std::uint64_t>() < (1ULL << 31),
            std::string("config.json: ") + key + " must be a positive integer");
    return v.at(key).get<std::uint32_t>();
}
// An optional true/false: absent or null is false.
bool flag(const Json& v, const char* key) {
    if (!v.contains(key) || v.at(key).is_null()) { return false; }
    require(v.at(key).is_boolean(), std::string("config.json: ") + key + " must be true, false or null");
    return v.at(key).get<bool>();
}
float real(const Json& v, const char* key) {
    require(v.contains(key) && v.at(key).is_number(), std::string("config.json: ") + key + " must be a number");
    return v.at(key).get<float>();
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::error_code error;
    const std::uint64_t size = std::filesystem::file_size(path, error);
    require(!error, "cannot read " + path.string() + (error ? ": " + error.message() : std::string()));
    require(size <= kMaxFileBytes, path.filename().string() + " is " + std::to_string(size) + " bytes, far more than a DFlash2 drafter");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    std::ifstream in(path, std::ios::binary);
    require(in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())).good() || bytes.empty(),
            "cannot read " + path.string());
    return bytes;
}

} // namespace

// Draft-context cap for full-attention releases (sliding_window: null): the drafter's rings are
// sized by the window, and draft quality past it barely matters (verification stays exact).
constexpr std::uint32_t kFullAttentionWindowCap = 8192;

Config parse_config(const std::string& config_json, const Target& target) {
    Json v;
    try {
        v = Json::parse(config_json);
    } catch (const Json::exception& error) {
        fail(std::string("config.json is not JSON: ") + error.what());
    }
    require(v.is_object() && v.contains("architectures") && v.at("architectures") == Json::array({"DFlash2DraftModel"}),
            "config.json is not a DFlash2DraftModel's");
    require(v.contains("dflash_config") && v.at("dflash_config").is_object(), "config.json has no dflash_config");
    const Json& d = v.at("dflash_config");
    Config c;
    c.layers            = dimension(v, "num_hidden_layers");
    c.hidden_size       = dimension(v, "hidden_size");
    c.intermediate_size = dimension(v, "intermediate_size");
    c.heads             = dimension(v, "num_attention_heads");
    c.kv_heads          = dimension(v, "num_key_value_heads");
    c.head_dim          = dimension(v, "head_dim");
    c.rms_norm_eps      = real(v, "rms_norm_eps");
    require(v.contains("rope_parameters") && v.at("rope_parameters").is_object(), "config.json has no rope_parameters");
    require(v.at("rope_parameters").value("rope_type", std::string("default")) == "default", "only default RoPE");
    c.rope_theta          = real(v.at("rope_parameters"), "rope_theta");
    // Full-attention releases (Nanbeige's) carry sliding_window: null and use_sliding_window:
    // false. The kernels attend a window of positions; a full-attention drafter runs with the
    // window capped (draft context only — verification is exact regardless), sized to the
    // target's positions at most.
    const bool full_attention = !flag(v, "use_sliding_window");
    if (full_attention && v.contains("sliding_window") && v.at("sliding_window").is_null()) {
        c.sliding_window = std::min<std::uint32_t>(
            dimension(v, "max_position_embeddings"), kFullAttentionWindowCap);
    } else {
        c.sliding_window = dimension(v, "sliding_window");
    }
    // block_size lives in dflash_config for Qwen4/Inkling-2 releases, at the top level for
    // Nanbeige's.
    c.block_size = d.contains("block_size") ? dimension(d, "block_size") : dimension(v, "block_size");
    c.conv_group          = dimension(d, "conv_group_size");
    // null (Qwen4's): no softcap; a number (Inkling-2's 30): the selector's tanh cap.
    if (d.contains("final_logit_softcapping") && !d.at("final_logit_softcapping").is_null()) {
        c.final_logit_softcap = real(d, "final_logit_softcapping");
        require(c.final_logit_softcap > 0, "final_logit_softcapping must be positive or null");
    }
    c.causal = flag(v, "is_causal");
    require(d.contains("mask_token_id") && d.at("mask_token_id").is_number_unsigned(), "config.json: mask_token_id");
    c.mask_token_id = d.at("mask_token_id").get<std::uint32_t>();
    require(d.contains("target_layer_ids") && d.at("target_layer_ids").is_array(), "config.json: target_layer_ids");
    for (const Json& id : d.at("target_layer_ids")) {
        require(id.is_number_unsigned(), "config.json: target_layer_ids are indices");
        c.target_visits.push_back(id.get<std::uint32_t>());
    }
    require(v.contains("layer_types") && v.at("layer_types").is_array() && v.at("layer_types").size() == c.layers, "config.json: layer_types");
    for (const Json& t : v.at("layer_types")) {
        require(t == "sliding_attention" || (full_attention && t == "full_attention"),
                "every layer must be sliding attention (or, with use_sliding_window false, full attention)");
    }
    require(d.value("selector_softcap_mode", std::string("after_correction")) == "after_correction", "selector_softcap_mode must be after_correction");
    // Variants of the release format these kernels do not run (absent, or their neutral values).
    require(!d.contains("attention_mode") || d.at("attention_mode") == "gqa", "attention_mode must be gqa");
    require(!d.contains("output_multiplier") || d.at("output_multiplier").is_null() ||
                (d.at("output_multiplier").is_number() && d.at("output_multiplier").get<double>() == 1.0),
            "output_multiplier must be 1");
    for (const char* key : {"projector_type", "attention_value_scale"}) {
        require(!d.contains(key) || d.at(key).is_null(), std::string("config.json: ") + key + " must be null");
    }
    require(!flag(d, "attention_sink_bias") && !flag(v, "attention_sink_bias"), "attention sinks are not supported");
    require(!flag(v, "use_gemma_norm"), "Gemma-style norms are not supported");
    // The kernels' geometry (include/ninfer/ops/dspark_fp32.h).
    require(c.head_dim == 128 && c.heads % c.kv_heads == 0, "the drafter's attention takes heads of 128 in whole groups");
    require(dimension(d, "conv_kernel_size") == 2 && c.hidden_size % c.conv_group == 0, "a two-tap convolution in whole groups");
    require(dimension(d, "selector_top_k") == ops::kDFlash2TopK && dimension(d, "selector_rank") == ops::kDFlash2Rank,
            "a top-16 selector of rank 256");
    require(c.block_size == 8, "a block of 8");
    // The target it drafts for.
    require(c.hidden_size == target.hidden_size, "hidden_size differs from the target model's");
    require(dimension(v, "vocab_size") == target.vocab_size, "vocab_size differs from the target model's");
    require(c.mask_token_id < target.vocab_size, "mask_token_id is past the embedding table");
    require(!c.target_visits.empty() && c.target_visits.size() <= 8, "one to eight taps (target_layer_ids)");
    for (std::size_t i = 1; i < c.target_visits.size(); ++i) { require(c.target_visits[i] > c.target_visits[i - 1], "the taps must increase"); }
    return c;
}


// ---- GGUF draft ingestion (NB-024): the official DFlash2 GGUFs (Q4_K_M recommended) ----
// Host-side GGUF reader + dequantizer to BF16 words, mapped onto the safetensors tensor names the
// Program reads. GGUF stores dim0 fastest; the safetensors shapes are the reversed GGUF dims, and
// the byte layout matches (row of the last safetensors dim contiguous). Tap ids in GGUF metadata
// are llama layer inputs (output of visit id-1); HF target_layer_ids are post-visit visits, hence -1.

struct GgufReader {
    const std::uint8_t* p = nullptr;
    std::size_t n = 0, pos = 0;
    void need(std::size_t k) const { require(pos + k <= n, "GGUF draft is truncated"); }
    std::uint32_t u32() { need(4); std::uint32_t v; std::memcpy(&v, p + pos, 4); pos += 4; return v; }
    std::uint64_t u64() { need(8); std::uint64_t v; std::memcpy(&v, p + pos, 8); pos += 8; return v; }
    std::string str() { const std::uint64_t len = u64(); need(static_cast<std::size_t>(len)); std::string v(reinterpret_cast<const char*>(p + pos), static_cast<std::size_t>(len)); pos += static_cast<std::size_t>(len); return v; }
};

float fp16_bits_to_float(std::uint16_t h) {
    // Straightforward value form (correct for subnormals, which Q4_K/Q6_K block scales hit often).
    const std::uint32_t exp = (h >> 10) & 0x1FU, frac = h & 0x3FFU;
    float value = 0.0F;
    if (exp == 31) { value = frac ? NAN : INFINITY; }
    else if (exp == 0) { value = static_cast<float>(frac) * 5.960464477539063e-08F; } // frac * 2^-24
    else { value = (1.0F + static_cast<float>(frac) * 0.0009765625F) * std::ldexp(1.0F, static_cast<int>(exp) - 15); }
    return (h & 0x8000U) ? -value : value;
}
std::uint16_t fp16_bits_at(const std::uint8_t* p) { std::uint16_t v; std::memcpy(&v, p, 2); return v; }
std::uint16_t float_to_bf16_rn(float f) {
    std::uint32_t bits; std::memcpy(&bits, &f, 4);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

void dequantize_gguf_tensor(std::uint32_t type, const std::uint8_t* src, std::size_t count,
                            std::vector<std::uint16_t>& out) {
    out.assign(count, 0);
    std::uint16_t* dst = out.data();
    switch (type) {
        case 0: { // F32
            for (std::size_t i = 0; i < count; ++i) { float f; std::memcpy(&f, src + 4 * i, 4); dst[i] = float_to_bf16_rn(f); }
            return;
        }
        case 1: // F16 -> BF16 exact (same exponent range; subnormals flushed by the shift below is wrong, so go via float)
            for (std::size_t i = 0; i < count; ++i) { dst[i] = float_to_bf16_rn(fp16_bits_to_float(fp16_bits_at(src + 2 * i))); }
            return;
        case 30: // BF16
            std::memcpy(dst, src, count * 2); return;
        case 8: { // Q8_0: 34-byte blocks, fp16 scale + 32 int8
            const std::size_t nb = count / 32;
            for (std::size_t b = 0; b < nb; ++b) {
                const float d = fp16_bits_to_float(fp16_bits_at(src + b * 34));
                for (int j = 0; j < 32; ++j) { dst[b * 32 + j] = float_to_bf16_rn(d * static_cast<float>(static_cast<std::int8_t>(src[b * 34 + 2 + j]))); }
            }
            return;
        }
        case 12: { // Q4_K: 144-byte blocks of 256 (ggml dequantize_row_q4_K semantics)
            const std::size_t nb = count / 256;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* blk = src + b * 144;
                const float d = fp16_bits_to_float(fp16_bits_at(blk)), mn = fp16_bits_to_float(fp16_bits_at(blk + 2));
                const std::uint8_t* scales = blk + 4;
                const std::uint8_t* qs = blk + 16;
                const auto scale_min = [&](int j, std::uint8_t& sc, std::uint8_t& m) {
                    if (j < 4) { sc = scales[j] & 63; m = scales[j + 4] & 63; }
                    else { sc = static_cast<std::uint8_t>((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)); m = static_cast<std::uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)); }
                };
                std::uint16_t* row = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    std::uint8_t sc, m;
                    scale_min(is, sc, m); const float d1 = d * sc, m1 = mn * m;
                    scale_min(is + 1, sc, m); const float d2 = d * sc, m2 = mn * m;
                    for (int l = 0; l < 32; ++l) { row[j + l] = float_to_bf16_rn(d1 * (qs[l] & 0xF) - m1); }
                    for (int l = 0; l < 32; ++l) { row[j + 32 + l] = float_to_bf16_rn(d2 * (qs[l] >> 4) - m2); }
                    qs += 32; is += 2;
                }
            }
            return;
        }
        case 14: { // Q6_K: 210-byte blocks of 256 (ggml dequantize_row_q6_K semantics)
            const std::size_t nb = count / 256;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* blk = src + b * 210;
                // block_q6_K layout: ql[128], qh[64], scales[16], d last (ggml-common.h).
                const float d = fp16_bits_to_float(fp16_bits_at(blk + 208));
                const std::uint8_t* ql = blk;
                const std::uint8_t* qh = blk + 128;
                const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
                std::uint16_t* row = dst + b * 256;
                for (int chunk = 0; chunk < 256; chunk += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const std::int8_t q1 = static_cast<std::int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const std::int8_t q2 = static_cast<std::int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const std::int8_t q3 = static_cast<std::int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const std::int8_t q4 = static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        row[chunk + l] = float_to_bf16_rn(d * sc[is] * q1);
                        row[chunk + l + 32] = float_to_bf16_rn(d * sc[is + 2] * q2);
                        row[chunk + l + 64] = float_to_bf16_rn(d * sc[is + 4] * q3);
                        row[chunk + l + 96] = float_to_bf16_rn(d * sc[is + 6] * q4);
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        default:
            fail("GGUF draft tensor type " + std::to_string(type) + " is not supported (F32/F16/BF16/Q8_0/Q4_K/Q6_K)");
    }
}

std::string gguf_draft_name(const std::string& name) {
    if (name == "fc.weight") { return name; }
    if (name == "enc.output_norm.weight") { return "hidden_norm.weight"; }
    if (name == "output_norm.weight") { return "norm.weight"; }
    if (name == "selector_hidden.weight") { return "candidate_selector.hidden_projection.weight"; }
    if (name == "selector_predecessor.weight") { return "candidate_selector.predecessor_codebook"; }
    if (name == "selector_successor.weight") { return "candidate_selector.successor_codebook"; }
    if (name.rfind("blk.", 0) == 0) {
        std::string out = "layers." + name.substr(4);
        const std::pair<const char*, const char*> renames[] = {
            {".attn_norm.weight", ".input_layernorm.weight"},
            {".ffn_norm.weight", ".post_attention_layernorm.weight"},
            {".attn_q.weight", ".self_attn.q_proj.weight"},
            {".attn_k.weight", ".self_attn.k_proj.weight"},
            {".attn_v.weight", ".self_attn.v_proj.weight"},
            {".attn_output.weight", ".self_attn.o_proj.weight"},
            {".attn_q_norm.weight", ".self_attn.q_norm.weight"},
            {".attn_k_norm.weight", ".self_attn.k_norm.weight"},
            {".ffn_gate.weight", ".mlp.gate_proj.weight"},
            {".ffn_up.weight", ".mlp.up_proj.weight"},
            {".ffn_down.weight", ".mlp.down_proj.weight"},
            {".attn_conv_base", ".attention_conv.base_kernel"},
            {".attn_conv_proj.weight", ".attention_conv.kernel_projection.weight"},
            {".ffn_conv_base", ".mlp_conv.base_kernel"},
            {".ffn_conv_proj.weight", ".mlp_conv.kernel_projection.weight"},
        };
        for (const auto& [from, to] : renames) {
            const std::size_t at = out.rfind(from);
            if (at != std::string::npos && at + std::string(from).size() == out.size()) { out.replace(at, std::string(from).size(), to); return out; }
        }
    }
    return {};
}

std::unique_ptr<Release> Release::load_gguf_release(const std::filesystem::path& path, const Target& target) {
    auto out = std::unique_ptr<Release>(new Release());
    out->file_ = read_file(path);
    const std::uint8_t* data = out->file_.data();
    GgufReader r{data, out->file_.size(), 0};
    require(out->file_.size() >= 24 && std::memcmp(data, "GGUF", 4) == 0, "GGUF draft has bad magic");
    r.pos = 8;
    const std::uint64_t tensor_count = r.u64(), kv_count = r.u64();
    std::map<std::string, std::uint64_t> meta_u;
    std::map<std::string, double> meta_f;
    std::map<std::string, std::vector<std::uint64_t>> meta_arr;
    std::uint64_t alignment = 32;
    // GGUFValueType: UINT8=0 INT8=1 UINT16=2 INT16=3 UINT32=4 INT32=5 FLOAT32=6 BOOL=7 STRING=8 ARRAY=9 UINT64=10 INT64=11 FLOAT64=12
    const auto skip_value = [&](std::uint32_t type, auto&& self_ref) -> void {
        switch (type) {
            case 0: case 1: case 7: r.pos += 1; break;                  // UINT8, INT8, BOOL
            case 2: case 3: r.pos += 2; break;                          // UINT16, INT16
            case 4: case 5: case 6: r.u32(); break;                     // UINT32, INT32, FLOAT32
            case 10: case 11: case 12: r.u64(); break;                  // UINT64, INT64, FLOAT64
            case 8: (void)r.str(); break;                               // STRING
            case 9: { const std::uint32_t et = r.u32(); const std::uint64_t len = r.u64(); for (std::uint64_t i = 0; i < len; ++i) { self_ref(et, self_ref); } break; }
            default: fail("GGUF draft metadata type " + std::to_string(type) + " is not understood");
        }
    };
    for (std::uint64_t i = 0; i < kv_count; ++i) {
        const std::string key = r.str();
        const std::uint32_t type = r.u32();
        if (type == 9) {
            const std::uint32_t et = r.u32(); const std::uint64_t len = r.u64();
            if (key == "dflash.target_layers") {
                for (std::uint64_t j = 0; j < len; ++j) { meta_arr[key].push_back(r.u32()); }
                continue;
            }
            for (std::uint64_t j = 0; j < len; ++j) { skip_value(et, skip_value); }
            continue;
        }
        switch (type) {
            case 4: meta_u[key] = r.u32(); break;
            case 5: meta_u[key] = static_cast<std::uint64_t>(static_cast<std::int64_t>(r.u32())); break;
            case 10: meta_u[key] = r.u64(); break;
            case 11: meta_u[key] = r.u64(); break;
            case 6: { const std::uint32_t bits = r.u32(); float f; std::memcpy(&f, &bits, 4); meta_f[key] = f; break; }
            case 12: { const std::uint64_t bits = r.u64(); double dv; std::memcpy(&dv, &bits, 8); meta_f[key] = dv; break; }
            case 8: (void)r.str(); break;
            case 0: case 1: case 2: case 3: case 7: skip_value(type, skip_value); break;
            default: fail("GGUF draft metadata type " + std::to_string(type) + " is not understood");
        }
        if (key == "general.alignment") { alignment = meta_u[key] == 0 ? 32 : meta_u[key]; }
    }
    struct TensorInfo { std::string name; std::vector<std::uint64_t> dims; std::uint32_t type = 0; std::uint64_t offset = 0; };
    std::vector<TensorInfo> infos;
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        TensorInfo info;
        info.name = r.str();
        const std::uint32_t nd = r.u32();
        for (std::uint32_t j = 0; j < nd; ++j) { info.dims.push_back(r.u64()); }
        info.type = r.u32();
        info.offset = r.u64();
        infos.push_back(std::move(info));
    }
    const std::size_t data_begin = (r.pos + alignment - 1) / alignment * alignment;
    require(data_begin <= out->file_.size(), "GGUF draft header runs past the file");
    const auto meta = [&](const char* key) -> std::uint64_t {
        const auto it = meta_u.find(key);
        require(it != meta_u.end(), std::string("GGUF draft has no metadata ") + key);
        return it->second;
    };
    const auto meta_real = [&](const char* key) -> double {
        const auto it = meta_f.find(key);
        require(it != meta_f.end(), std::string("GGUF draft has no metadata ") + key);
        return it->second;
    };
    Config& c = out->config_;
    c.layers = static_cast<std::uint32_t>(meta("dflash.block_count"));
    c.hidden_size = static_cast<std::uint32_t>(meta("dflash.embedding_length"));
    c.intermediate_size = static_cast<std::uint32_t>(meta("dflash.feed_forward_length"));
    c.heads = static_cast<std::uint32_t>(meta("dflash.attention.head_count"));
    c.kv_heads = static_cast<std::uint32_t>(meta("dflash.attention.head_count_kv"));
    c.head_dim = static_cast<std::uint32_t>(meta("dflash.attention.key_length"));
    c.rms_norm_eps = static_cast<float>(meta_real("dflash.attention.layer_norm_rms_epsilon"));
    c.rope_theta = static_cast<float>(meta_real("dflash.rope.freq_base"));
    c.sliding_window = static_cast<std::uint32_t>(std::min<std::uint64_t>(meta("dflash.context_length"), kFullAttentionWindowCap));
    c.block_size = static_cast<std::uint32_t>(meta("dflash.block_size"));
    c.conv_group = static_cast<std::uint32_t>(meta("dflash.conv_group_size"));
    c.mask_token_id = static_cast<std::uint32_t>(meta("tokenizer.ggml.mask_token_id"));
    c.causal = false;
    require(meta("dflash.conv_kernel_size") == 2 && meta("dflash.selector_rank") == ops::kDFlash2Rank &&
                meta("dflash.selector_top_k") == ops::kDFlash2TopK && c.block_size == 8 &&
                c.head_dim == 128 && c.heads % c.kv_heads == 0 && c.hidden_size % c.conv_group == 0,
            "GGUF draft geometry is not one the kernels run");
    require(c.hidden_size == target.hidden_size, "hidden_size differs from the target model's");
    const auto& taps = meta_arr.at("dflash.target_layers");
    require(!taps.empty() && taps.size() <= 8, "GGUF draft carries no usable target_layers");
    for (const std::uint64_t id : taps) {
        require(id >= 1, "GGUF target_layers are llama layer inputs (1-based); 0 has no post-visit tap");
        c.target_visits.push_back(static_cast<std::uint32_t>(id - 1));
    }
    for (const TensorInfo& info : infos) {
        const std::string name = gguf_draft_name(info.name);
        require(!name.empty(), "GGUF draft tensor '" + info.name + "' has no safetensors counterpart");
        std::size_t count = 1;
        for (const std::uint64_t dim : info.dims) { count *= static_cast<std::size_t>(dim); }
        const std::size_t begin = data_begin + static_cast<std::size_t>(info.offset);
        const std::size_t bytes = [&] {
            switch (info.type) {
                case 0: return count * 4; case 1: return count * 2; case 30: return count * 2;
                case 8: return (count / 32) * 34; case 12: return (count / 256) * 144; case 14: return (count / 256) * 210;
                default: fail("GGUF draft tensor '" + info.name + "' type " + std::to_string(info.type) + " is not supported");
            }
        }();
        require(begin + bytes <= out->file_.size(), "GGUF draft tensor '" + info.name + "' runs past the file");
        Entry entry;
        entry.shape.assign(info.dims.rbegin(), info.dims.rend());
        entry.count = count;
        dequantize_gguf_tensor(info.type, data + begin, count, entry.owned);
        require(out->tensors_.emplace(name, std::move(entry)).second, "GGUF draft tensor '" + name + "' is duplicated");
    }
    out->source_ = path.string() + " (GGUF, " + std::to_string(out->file_.size() >> 20) + " MiB)";
    return out;
}

std::unique_ptr<Release> Release::load(const std::filesystem::path& directory, const Target& target) {
    if (std::filesystem::is_regular_file(directory) && directory.extension() == ".gguf") {
        std::unique_ptr<Release> gguf = load_gguf_release(directory, target);
        // Name/shape checking shared with the safetensors path happens in load() below via want;
        // factor: run the same want check here by falling through is complex, so check inline.
        const Config& c = gguf->config_;
        const std::uint64_t h = c.hidden_size, f = c.intermediate_size, v = target.vocab_size, rr = ops::kDFlash2Rank;
        const std::uint64_t q = std::uint64_t(c.heads) * c.head_dim, kv = std::uint64_t(c.kv_heads) * c.head_dim;
        const std::uint64_t conv = 4 * (h / c.conv_group);
        std::map<std::string, std::vector<std::uint64_t>> want = {
            {"fc.weight", {h, h * c.target_visits.size()}},
            {"hidden_norm.weight", {h}},
            {"norm.weight", {h}},
            {"candidate_selector.hidden_projection.weight", {rr, h}},
            {"candidate_selector.predecessor_codebook", {v, rr}},
            {"candidate_selector.successor_codebook", {v, rr}},
        };
        for (std::uint32_t i = 0; i < c.layers; ++i) {
            const std::string p = "layers." + std::to_string(i) + ".";
            for (const auto& [name, shape] : std::map<std::string, std::vector<std::uint64_t>>{
                     {"input_layernorm.weight", {h}},
                     {"post_attention_layernorm.weight", {h}},
                     {"self_attn.q_proj.weight", {q, h}},
                     {"self_attn.k_proj.weight", {kv, h}},
                     {"self_attn.v_proj.weight", {kv, h}},
                     {"self_attn.o_proj.weight", {h, q}},
                     {"self_attn.q_norm.weight", {c.head_dim}},
                     {"self_attn.k_norm.weight", {c.head_dim}},
                     {"mlp.gate_proj.weight", {f, h}},
                     {"mlp.up_proj.weight", {f, h}},
                     {"mlp.down_proj.weight", {h, f}},
                     {"attention_conv.base_kernel", {2, 2, h}},
                     {"attention_conv.kernel_projection.weight", {conv, h}},
                     {"mlp_conv.base_kernel", {2, 2, h}},
                     {"mlp_conv.kernel_projection.weight", {conv, h}},
                 }) {
                want.emplace(p + name, shape);
            }
        }
        for (const auto& [name, shape] : want) {
            const auto it = gguf->tensors_.find(name);
            require(it != gguf->tensors_.end(), "GGUF draft has no '" + name + "'");
            require(it->second.shape == shape, "GGUF draft: '" + name + "' is not the shape the metadata gives");
        }
        require(gguf->tensors_.size() == want.size(), "GGUF draft holds tensors a DFlash2 drafter does not");
        return gguf;
    }
    require(std::filesystem::is_directory(directory),
            "'" + directory.string() + "' is not a directory (the DFlash2 release: config.json and model.safetensors)");
    auto out = std::unique_ptr<Release>(new Release());
    {
        const std::vector<std::uint8_t> config = read_file(directory / "config.json");
        out->config_ = parse_config(std::string(config.begin(), config.end()), target);
    }
    out->file_                  = read_file(directory / "model.safetensors");
    const std::vector<std::uint8_t>& file = out->file_;
    require(file.size() >= 8, "model.safetensors is shorter than its header");
    std::uint64_t header_bytes = 0;
    for (int byte = 7; byte >= 0; --byte) { header_bytes = (header_bytes << 8U) | file[static_cast<std::size_t>(byte)]; }
    require(header_bytes >= 2 && header_bytes <= file.size() - 8 && header_bytes <= (16ULL << 20), "model.safetensors: its header runs past the file");
    Json header;
    try {
        header = Json::parse(std::string_view(reinterpret_cast<const char*>(file.data() + 8), static_cast<std::size_t>(header_bytes)));
    } catch (const Json::exception& error) {
        fail(std::string("model.safetensors: the header is not JSON: ") + error.what());
    }
    require(header.is_object(), "model.safetensors: the header is not an object");
    const std::uint64_t payload_offset = 8 + header_bytes, payload = file.size() - payload_offset;
    for (const auto& [name, value] : header.items()) {
        if (name == "__metadata__") { continue; }
        require(value.is_object() && value.contains("dtype") && value.contains("shape") && value.contains("data_offsets") &&
                    value.at("shape").is_array() && value.at("data_offsets").is_array() && value.at("data_offsets").size() == 2,
                "model.safetensors: tensor '" + name + "' has an incomplete entry");
        require(value.at("dtype") == "BF16", "model.safetensors: tensor '" + name + "' is not BF16");
        Entry entry;
        std::uint64_t count = 1;
        for (const Json& d : value.at("shape")) {
            require(d.is_number_unsigned() && d.get<std::uint64_t>() <= (1ULL << 31), "model.safetensors: '" + name + "' has an invalid shape");
            entry.shape.push_back(d.get<std::uint64_t>());
            count *= entry.shape.back();
            require(count <= (1ULL << 32), "model.safetensors: '" + name + "' is too large");
        }
        const Json& offsets = value.at("data_offsets");
        require(offsets[0].is_number_unsigned() && offsets[1].is_number_unsigned(), "model.safetensors: '" + name + "' has invalid offsets");
        const std::uint64_t begin = offsets[0].get<std::uint64_t>(), end = offsets[1].get<std::uint64_t>();
        require(begin <= end && end <= payload && end - begin == count * 2 && (payload_offset + begin) % 2 == 0,
                "model.safetensors: '" + name + "' offsets do not match its shape");
        entry.offset = static_cast<std::size_t>(payload_offset + begin);
        entry.count  = static_cast<std::size_t>(count);
        out->tensors_.emplace(name, std::move(entry));
    }
    // Every tensor the program reads, at its shape; nothing else.
    const Config& c          = out->config_;
    const std::uint64_t h    = c.hidden_size, f = c.intermediate_size, v = target.vocab_size, r = ops::kDFlash2Rank;
    const std::uint64_t q    = std::uint64_t(c.heads) * c.head_dim, kv = std::uint64_t(c.kv_heads) * c.head_dim;
    const std::uint64_t conv = 4 * (h / c.conv_group);
    std::map<std::string, std::vector<std::uint64_t>> want = {
        {"fc.weight", {h, h * c.target_visits.size()}},
        {"hidden_norm.weight", {h}},
        {"norm.weight", {h}},
        {"candidate_selector.hidden_projection.weight", {r, h}},
        {"candidate_selector.predecessor_codebook", {v, r}},
        {"candidate_selector.successor_codebook", {v, r}},
    };
    for (std::uint32_t i = 0; i < c.layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        for (const auto& [name, shape] : std::map<std::string, std::vector<std::uint64_t>>{
                 {"input_layernorm.weight", {h}},
                 {"post_attention_layernorm.weight", {h}},
                 {"self_attn.q_proj.weight", {q, h}},
                 {"self_attn.k_proj.weight", {kv, h}},
                 {"self_attn.v_proj.weight", {kv, h}},
                 {"self_attn.o_proj.weight", {h, q}},
                 {"self_attn.q_norm.weight", {c.head_dim}},
                 {"self_attn.k_norm.weight", {c.head_dim}},
                 {"mlp.gate_proj.weight", {f, h}},
                 {"mlp.up_proj.weight", {f, h}},
                 {"mlp.down_proj.weight", {h, f}},
                 {"attention_conv.base_kernel", {2, 2, h}},
                 {"attention_conv.kernel_projection.weight", {conv, h}},
                 {"mlp_conv.base_kernel", {2, 2, h}},
                 {"mlp_conv.kernel_projection.weight", {conv, h}},
             }) {
            want.emplace(p + name, shape);
        }
    }
    for (const auto& [name, shape] : want) {
        const auto it = out->tensors_.find(name);
        require(it != out->tensors_.end(), "model.safetensors has no '" + name + "'");
        require(it->second.shape == shape, "model.safetensors: '" + name + "' is not the shape config.json gives");
    }
    require(out->tensors_.size() == want.size(), "model.safetensors holds tensors a DFlash2 drafter does not");
    out->source_ = (directory / "model.safetensors").string() + " (" + std::to_string(file.size() >> 20) + " MiB)";
    return out;
}

std::span<const std::uint16_t> Release::words(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) { throw std::out_of_range("dflash2: no tensor " + name); }
    if (!it->second.owned.empty()) { return it->second.owned; }
    return {reinterpret_cast<const std::uint16_t*>(file_.data() + it->second.offset), it->second.count};
}

const std::vector<std::uint64_t>& Release::shape(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) { throw std::out_of_range("dflash2: no tensor " + name); }
    return it->second.shape;
}

} // namespace ninfer::models::dflash2
