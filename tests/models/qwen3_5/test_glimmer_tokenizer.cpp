// Written for NInfer-3090 (Muse Glimmer 1.5 bring-up).
//
// Muse Glimmer's tokenizer is Inkling-2's pipeline (one o200k-style Split, byte level, no normalizer, BPE with
// ignore_merges) plus a TemplateProcessing post-processor that puts its BOS before a sequence. A tokenizer.json of
// that shape loads (the post-processor is not run: the chat template writes the BOS); any other post-processor is
// refused. With the real files (NINFER_GLIMMER_TOKENIZER_DIR: the checkpoint's tokenizer.json, tokenizer_config.json
// and generation_config.json), encode equals the Hugging Face tokenizers library on tests/fixtures/glimmer's corpus
// (code, CJK, emoji, numbers, whitespace runs, chat markup, every special token), the rendered chat goldens tokenize
// to transformers' apply_chat_template ids, and the control and stop tokens are the ones the frontend relies on.

#include "models/qwen3_5/frontend/glimmer_output.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fi = ninfer::models::qwen3_5::frontend;
using Json   = nlohmann::json;

int g_failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++g_failures;
    }
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::stringstream raw;
    raw << in.rdbuf();
    return raw.str();
}

Json read_json(const std::string& path) { return Json::parse(read_text(path)); }

// ByteLevel's alphabet (GPT-2's bytes_to_unicode).
std::array<std::string, 256> byte_alphabet() {
    std::array<std::string, 256> out;
    std::uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const std::uint32_t cp = visible ? static_cast<std::uint32_t>(b) : next++;
        std::string s;
        if (cp < 0x80) {
            s += static_cast<char>(cp);
        } else {
            s += static_cast<char>(0xc0 | (cp >> 6));
            s += static_cast<char>(0x80 | (cp & 0x3f));
        }
        out[static_cast<std::size_t>(b)] = s;
    }
    return out;
}

const char* const kSpecials[] = {"<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>"};

// A small tokenizer of the real one's shape: 256 byte tokens, "ab" and "abc", the Glimmer control tokens after
// them, and `post_processor`. `decoder_in_config`: tokenizer_config.json repeats the added tokens as
// added_tokens_decoder (transformers 4); the real Glimmer config does not (transformers 5).
fi::Tokenizer make(const Json& post_processor, bool decoder_in_config = true) {
    const Json golden = read_json(NINFER_SOURCE_DIR "/tests/fixtures/inkling2/pretokenizer_golden.json");
    const auto alphabet = byte_alphabet();
    Json vocab = Json::object();
    for (int b = 0; b < 256; ++b) { vocab[alphabet[static_cast<std::size_t>(b)]] = b; }
    vocab["ab"]  = 256;
    vocab["abc"] = 257;
    Json added   = Json::array();
    Json decoder = Json::object();
    int id       = 258;
    for (const char* special : kSpecials) {
        const Json token = {{"id", id}, {"content", special}, {"single_word", false}, {"lstrip", false},
                            {"rstrip", false}, {"normalized", false}, {"special", true}};
        added.push_back(token);
        decoder[std::to_string(id)] = token;
        ++id;
    }
    const Json pre = {{"type", "Sequence"},
                      {"pretokenizers",
                       Json::array({Json{{"type", "Split"}, {"pattern", {{"Regex", golden.at("stages").at(0)}}},
                                         {"behavior", "Isolated"}, {"invert", false}},
                                    Json{{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true},
                                         {"use_regex", false}}})}};
    const Json root = {{"version", "1.0"}, {"added_tokens", added}, {"normalizer", nullptr}, {"pre_tokenizer", pre},
                       {"post_processor", post_processor},
                       {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true},
                                    {"use_regex", true}}},
                       {"model", {{"type", "BPE"}, {"dropout", nullptr}, {"ignore_merges", true},
                                  {"byte_fallback", false}, {"vocab", vocab}, {"merges", Json::array({"a b"})}}}};
    const std::string tokenizer_json = root.dump();
    const std::string config_json =
        decoder_in_config ? Json{{"added_tokens_decoder", decoder}}.dump() : Json{{"bos_token", "<|begin_of_text|>"}}.dump();
    const std::string generation     = Json{{"eos_token_id", Json::array({259, 261})}}.dump();
    return fi::Tokenizer(fi::TokenizerResources{tokenizer_json, config_json, generation});
}

Json bos_template() {
    return Json::parse(R"({"type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                 {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {"<|begin_of_text|>": {"id": "<|begin_of_text|>", "ids": [258], "tokens": ["<|begin_of_text|>"]}}})");
}

bool refuses(const Json& post_processor) {
    try {
        (void)make(post_processor);
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

void the_glimmer_shape_loads() {
    const fi::Tokenizer tokenizer = make(bos_template());
    expect(tokenizer.pipeline() == fi::Pipeline::Inkling2, "the pipeline is Inkling-2's");
    expect(tokenizer.encode("abc") == std::vector<int>{257}, "ignore_merges: \"abc\" is its vocabulary token");
    expect(tokenizer.encode("x") == std::vector<int>{'x'}, "no BOS is added: the post-processor is not run");
    expect(tokenizer.encode("<|start|>assistant<|message|>") ==
               std::vector<int>({262, 'a', 's', 's', 'i', 's', 't', 'a', 'n', 't', 263}),
           "control tokens are matched as added tokens");
    const fi::GlimmerControlTokens control = fi::GlimmerControlTokens::find(tokenizer);
    expect(control.start == 262 && control.message == 263 && control.end_message == 260 && control.end_turn == 261 &&
               control.end_of_text == 259,
           "the control tokens are found by their text");
    const fi::Tokenizer bare = make(bos_template(), false);
    expect(bare.encode("<|eot|>x") == std::vector<int>({261, 'x'}) && bare.is_special_token(261),
           "without added_tokens_decoder in tokenizer_config.json, tokenizer.json's added tokens are the set");
}

void other_post_processors_are_refused() {
    Json pair_only = bos_template();
    pair_only["single"] = Json::array({Json{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}});
    expect(refuses(pair_only), "a template that is not one special token then the sequence is refused");
    Json suffix = bos_template();
    std::swap(suffix["single"][0], suffix["single"][1]);
    expect(refuses(suffix), "a template that appends its special token is refused");
    expect(refuses(Json{{"type", "BertProcessing"}}), "another post-processor type is refused");
}

void real_tokenizer_matches_hugging_face() {
    const char* dir = std::getenv("NINFER_GLIMMER_TOKENIZER_DIR");
    if (dir == nullptr || *dir == '\0') {
        std::cout << "glimmer_tokenizer: NINFER_GLIMMER_TOKENIZER_DIR not set; the real-tokenizer comparison is skipped\n";
        return;
    }
    const std::string root = dir;
    const fi::Tokenizer tokenizer(fi::TokenizerResources{read_text(root + "/tokenizer.json"),
                                                         read_text(root + "/tokenizer_config.json"),
                                                         read_text(root + "/generation_config.json")});
    expect(tokenizer.pipeline() == fi::Pipeline::Inkling2, "the real tokenizer.json loads as the Inkling-2 pipeline");
    expect(tokenizer.vocab_size() == 202048 && tokenizer.has_exact_token_domain(202048),
           "200,000 BPE and 2,048 special tokens, contiguous");
    expect(tokenizer.default_stop_token_ids() == std::vector<int>({200001, 200008}),
           "generation_config stops at <|end_of_text|> (200001) and <|eot|> (200008)");
    const fi::GlimmerControlTokens control = fi::GlimmerControlTokens::find(tokenizer);
    expect(control.start == 200022 && control.message == 200023 && control.end_message == 200007 &&
               control.end_turn == 200008 && control.end_of_text == 200001,
           "<|start|> 200022, <|message|> 200023, <|eom|> 200007, <|eot|> 200008, <|end_of_text|> 200001");
    for (int id = 200000; id < 202048; ++id) {
        if (!tokenizer.is_special_token(id)) {
            expect(false, "token " + std::to_string(id) + " is special");
            break;
        }
    }

    const Json encode = read_json(NINFER_SOURCE_DIR "/tests/fixtures/glimmer/tokenizer_encode_golden.json");
    std::size_t checked = 0;
    for (const Json& item : encode.at("cases")) {
        const std::string text = item.at(0).get<std::string>();
        const auto want        = item.at(1).get<std::vector<int>>();
        const auto got         = tokenizer.encode(text);
        expect(got == want, "encode differs from Hugging Face on \"" + text.substr(0, 60) + "\" (" +
                                std::to_string(got.size()) + " ids vs " + std::to_string(want.size()) + ")");
        expect(tokenizer.decode(got, fi::DecodeOptions{.skip_special_tokens = false}) == text,
               "decode does not give back \"" + text.substr(0, 60) + "\"");
        ++checked;
    }
    expect(checked == encode.at("count").get<std::size_t>() && checked > 300, "every encode case ran");

    const Json chats = read_json(NINFER_SOURCE_DIR "/tests/fixtures/glimmer/chat_template_golden.json");
    for (const Json& item : chats.at("cases")) {
        const auto got = tokenizer.encode(item.at("expected").get<std::string>());
        expect(got == item.at("ids").get<std::vector<int>>(),
               "chat '" + item.at("name").get<std::string>() + "' tokenizes unlike apply_chat_template");
    }
}

} // namespace

int main() {
    try {
        the_glimmer_shape_loads();
        other_post_processors_are_refused();
        real_tokenizer_matches_hugging_face();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures == 0) { std::cout << "glimmer_tokenizer: passed\n"; }
    return g_failures == 0 ? 0 : 1;
}
