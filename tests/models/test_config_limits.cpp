// Text configs whose numbers a file may choose without holding a tensor for them: each parser accepts the valid
// config and refuses the one that would size memory, or wrap 32-bit arithmetic, from such a number.

#include "models/dsv4/config.h"
#include "models/inkling2/config.h"
#include "models/nanbeige/config.h"
#include "models/qwen4_exp/config.h"

#include <cstdio>
#include <exception>
#include <string>

namespace {

using ninfer::artifact::Json;
namespace models = ninfer::models;

int failures = 0;

Json nanbeige() {
    return {{"model_type", "nanbeige_text"}, {"hidden_size", 1024}, {"num_hidden_layers", 4}, {"num_loops", 2},
            {"num_layer_visits", 8}, {"vocab_size", 1000}, {"unpadded_vocab_size", 990}, {"max_position_embeddings", 4096},
            {"rms_norm_eps", 1e-5}, {"rope_parameters", {{"rope_theta", 10000.0}}}, {"num_attention_heads", 8},
            {"num_key_value_heads", 2}, {"head_dim", 128}, {"intermediate_size", 2048}, {"skip_loop_final_norm", true}};
}

Json inkling2() {
    return {{"architecture", "inkling2"}, {"model_type", "inkling2_text"}, {"hidden_size", 1024}, {"num_hidden_layers", 6},
            {"num_layer_visits", 10}, {"loop_core_start", 1}, {"loop_core_end", 5}, {"loop_num_passes", 2},
            {"loop_gate_rank", 8}, {"vocab_size", 1000}, {"unpadded_vocab_size", 990}, {"max_position_embeddings", 4096},
            {"rms_norm_eps", 1e-5}, {"num_attention_heads", 8}, {"num_key_value_heads", 2}, {"head_dim", 128},
            {"sliding_window", 512}, {"d_rel", 16}, {"rel_extent", 64}, {"qk_clip", 1.0}, {"rel_clip", 1.0},
            {"log_scaling_n_floor", 1}, {"log_scaling_alpha", 0.0}, {"conv_kernel_size", 4}, {"attn_res_block_size", 2},
            {"num_experts", 8}, {"num_experts_per_tok", 2}, {"moe_intermediate_size", 256}, {"route_scale", 1.0},
            {"mlp_gate_softcap", 1.0}, {"mlp_up_softcap", 1.0}, {"final_logit_softcapping", 30.0},
            {"local_layers", {0, 2}}};
}

Json dsv4() {
    return {{"architecture", "deepseek41"}, {"model_type", "deepseek41_text"}, {"hidden_size", 256},
            {"num_hidden_layers", 3}, {"vocab_size", 1000}, {"max_position_embeddings", 4096}, {"rms_norm_eps", 1e-20},
            {"num_attention_heads", 4}, {"num_key_value_heads", 1}, {"head_dim", 64}, {"value_head_dim", 64},
            {"rope_dim", 16}, {"q_lora_rank", 32}, {"o_groups", 2}, {"o_lora_rank", 32}, {"sliding_window", 128},
            {"rope_theta", 10000.0}, {"compress_rope_theta", 160000.0},
            {"rope_scaling", {{"type", "yarn"}, {"factor", 16.0}, {"original_max_position_embeddings", 1024},
                              {"beta_fast", 32.0}, {"beta_slow", 1.0}}},
            {"compress_ratios", {0, 2, 2}}, {"kv_source_layers", {1}}, {"indexer_source_layers", {1}},
            {"indexer_heads", 2}, {"indexer_head_dim", 16}, {"indexer_top_k", 8}, {"num_experts", 4},
            {"num_experts_per_tok", 2}, {"moe_intermediate_size", 128}, {"num_shared_experts", 1},
            {"expert_gating_func", 4}, {"routed_scaling_factor", 1.5}, {"norm_topk_prob", true},
            {"swiglu_clamp_experts", {10.0, 10.0, 10.0}}, {"swiglu_clamp_shared", {10.0, 10.0, 10.0}}, {"hc_count", 4},
            {"hc_sinkhorn_iterations", 20}, {"hc_epsilon", 1e-6}, {"engram_layers", Json::array()},
            {"engram_ngram_size", 4}, {"engram_heads_per_ngram", 8}, {"engram_row_width", 256},
            {"engram_head_vocab_sizes", Json::array()}, {"engram_pad_token_id", 2}};
}

Json qwen4_exp() {
    return {{"architectures", {"Qwen4ExpForCausalLM"}}, {"model_type", "qwen4_exp_text"}, {"hidden_size", 256},
            {"vocab_size", 1000}, {"num_hidden_layers", 4}, {"max_position_embeddings", 4096},
            {"tie_word_embeddings", false}, {"rms_norm_eps", 1e-6}, {"eos_token_id", 10},
            {"layer_types", {"linear_attention", "linear_attention", "linear_attention", "full_attention"}},
            {"num_attention_heads", 2}, {"num_key_value_heads", 1}, {"head_dim", 32},
            {"rope_parameters", {{"rope_theta", 1e7}, {"partial_rotary_factor", 0.25}}}, {"linear_num_key_heads", 2},
            {"linear_key_head_dim", 16}, {"linear_num_value_heads", 4}, {"linear_value_head_dim", 16},
            {"linear_conv_kernel_dim", 4}, {"output_gate_type", "sigmoid"}, {"hc_count", 2}, {"hc_lowrank", 8},
            {"indexer_n_heads", 2}, {"indexer_kv_heads", 1}, {"indexer_head_dim", 16}, {"indexer_budget", 8},
            {"indexer_compress_ratio", 4}, {"ple_layer_ids", Json::array()}, {"num_experts", 4},
            {"num_experts_per_tok", 2}, {"moe_intermediate_size", 128}, {"shared_expert_intermediate_size", 128},
            {"norm_topk_prob", true}};
}

// 2^16 n-grams of 2^16 heads each: 2^32 heads, which 32 bits hold as none.
Json with_ple(Json config, std::uint32_t ngram_size, std::uint32_t heads) {
    config["ple_layer_ids"]                      = {1};
    config["ple_embed_dim"]                      = 32;
    config["ple_conv_kernel_size"]               = 4;
    config["split_ngram_parts"]                  = 1;
    config["ngram_size"]                         = ngram_size;
    config["heads_per_ngram"]                    = heads;
    config["ngram_vocab_size_base"]              = 101;
    config["make_ngram_vocab_size_divisible_by"] = 128;
    config["seed"]                               = 1234;
    config["ngram_table"]                        = Json::object();
    return config;
}

template <class Parse>
std::string refusal(Parse parse, const Json& config) {
    try {
        (void)parse(config);
        return {};
    } catch (const std::exception& error) { return error.what(); }
}

template <class Parse>
void accepts(Parse parse, const Json& config, const char* what) {
    if (const std::string message = refusal(parse, config); !message.empty()) {
        std::fprintf(stderr, "FAIL: %s was refused: %s\n", what, message.c_str());
        ++failures;
    }
}

template <class Parse>
void refuses(Parse parse, const Json& config, const std::string& reason, const char* what) {
    if (const std::string message = refusal(parse, config); message.find(reason) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s: expected '%s', got '%s'\n", what, reason.c_str(), message.c_str());
        ++failures;
    }
}

Json with(Json config, const Json& changes) {
    config.update(changes);
    return config;
}

} // namespace

int main() {
    const auto nb = [](const Json& c) { return models::nanbeige::parse_config(c); };
    accepts(nb, nanbeige(), "Nanbeige");
    refuses(nb, with(nanbeige(), {{"num_loops", 1000000}, {"num_layer_visits", 4000000}}), "exceeds 1024", "a million loops");
    refuses(nb, with(nanbeige(), {{"num_loops", 0x40000001}, {"num_layer_visits", 4}}), "differs", "wrapped Nanbeige visits");

    const auto ink = [](const Json& c) { return models::inkling2::parse_config(c); };
    accepts(ink, inkling2(), "Inkling-2");
    refuses(ink, with(inkling2(), {{"loop_num_passes", 1000001}, {"num_layer_visits", 4000006}}), "exceeds 1024",
            "a million passes");
    refuses(ink, with(inkling2(), {{"loop_num_passes", 0x40000001}, {"num_layer_visits", 6}}), "differs",
            "wrapped Inkling-2 visits");

    const auto ds = [](const Json& c) { return models::dsv4::parse_config(c); };
    accepts(ds, dsv4(), "DeepSeek-V4");
    refuses(ds, with(dsv4(), {{"compress_ratios", {0, 4096, 4096}}}), "exceeds 1024", "a huge compress ratio");
    refuses(ds, with(dsv4(), {{"indexer_source_layers", {2}}}), "precedes every index source",
            "a compressing layer that reads a selection nothing made");
    refuses(ds, with(dsv4(), {{"kv_source_layers", {1, 2}}}), "precedes every index source",
            "a kv source whose readers have only another group's selection");

    const auto q4 = [](const Json& c) {
        ninfer::artifact::Directory directory;
        directory.components["text"].config = c;
        return models::qwen4_exp::parse_config(directory);
    };
    accepts(q4, qwen4_exp(), "Qwen4Exp");
    refuses(q4, with(qwen4_exp(), {{"num_experts", 0x40000001}}), "too many experts", "wrapped expert keys");
    refuses(q4, with_ple(qwen4_exp(), 65537, 65536), "invalid PLE n-gram geometry", "wrapped PLE heads");

    if (failures == 0) { std::puts("PASS"); }
    return failures == 0 ? 0 : 1;
}
