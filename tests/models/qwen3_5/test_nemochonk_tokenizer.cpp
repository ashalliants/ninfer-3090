// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// NemoChonk's tokenizer is Mistral's Tekken (tekken.json, v15), which the converter writes as a tokenizer.json
// (tools/convert/tekken.py): one Split with the Tekken word regex, byte level, no normalizer, BPE with
// ignore_merges, and the 1,000 specials as added tokens that are also vocabulary entries. Such a tokenizer.json
// loads as Pipeline::Tekken, whose word splitter differs from Inkling-2's in two places: no English contraction
// suffixes, and a run of digits splits into threes from the right. With the converted files
// (NINFER_NEMOCHONK_TOKENIZER_DIR: tokenizer.json, tokenizer_config.json and generation_config.json from
// tekken.write), encode equals mistral_common's Tekkenizer on tests/fixtures/nemochonk's corpus (code, CJK, emoji,
// digits in several scripts, whitespace runs), decode gives the text back, and the specials have Mistral's ids.

#include "models/qwen3_5/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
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

// The v15 word pattern, as tools/convert/tekken.py writes it.
const char* const kPattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// A toy of the real shape: specials 0-2 (in the vocabulary and added), 256 byte tokens from id 3, then tokens a
// merge across a word boundary would form, so the ids show where the splitter cut.
fi::Tokenizer make_toy() {
    const auto alphabet = byte_alphabet();
    Json vocab          = Json::object();
    vocab["<unk>"]      = 0;
    vocab["<s>"]        = 1;
    vocab["</s>"]       = 2;
    for (int b = 0; b < 256; ++b) { vocab[alphabet[static_cast<std::size_t>(b)]] = 3 + b; }
    int next = 259;
    for (const char* token : {"12", "23", "34", "45", "123", "345", "dont", "'t", "n't"}) { vocab[token] = next++; }
    const Json merges = Json::array({Json::array({"1", "2"}), Json::array({"2", "3"}), Json::array({"3", "4"}),
                                     Json::array({"4", "5"}), Json::array({"12", "3"}), Json::array({"34", "5"}),
                                     Json::array({"3", "45"}), Json::array({"'", "t"}), Json::array({"n", "'t"})});
    Json added = Json::array();
    for (int id = 0; id < 3; ++id) {
        added.push_back({{"id", id}, {"content", id == 0 ? "<unk>" : id == 1 ? "<s>" : "</s>"}, {"single_word", false},
                         {"lstrip", false}, {"rstrip", false}, {"normalized", false}, {"special", true}});
    }
    const Json pre = {{"type", "Sequence"},
                      {"pretokenizers", Json::array({Json{{"type", "Split"}, {"pattern", {{"Regex", kPattern}}},
                                                          {"behavior", "Isolated"}, {"invert", false}},
                                                     Json{{"type", "ByteLevel"}, {"add_prefix_space", false},
                                                          {"trim_offsets", true}, {"use_regex", false}}})}};
    const Json root = {{"version", "1.0"}, {"added_tokens", added}, {"normalizer", nullptr}, {"pre_tokenizer", pre},
                       {"post_processor", nullptr},
                       {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true},
                                    {"use_regex", true}}},
                       {"model", {{"type", "BPE"}, {"dropout", nullptr}, {"ignore_merges", true},
                                  {"byte_fallback", false}, {"vocab", vocab}, {"merges", merges}}}};
    const std::string config     = Json{{"bos_token", "<s>"}, {"eos_token", "</s>"}}.dump();
    const std::string generation = Json{{"eos_token_id", Json::array({2})}}.dump();
    return fi::Tokenizer(fi::TokenizerResources{root.dump(), config, generation});
}

int id_of(const fi::Tokenizer& t, const std::string& word) {
    const auto ids = t.encode(word);
    if (ids.size() != 1) { throw std::runtime_error("toy token " + word + " is not one id"); }
    return ids[0];
}

void the_tekken_shape_loads_and_splits() {
    const fi::Tokenizer t = make_toy();
    expect(t.pipeline() == fi::Pipeline::Tekken, "the pipeline is Tekken's");
    const int d1 = 3 + '1', d4 = 3 + '4', d6 = 3 + '6';
    const int t12 = id_of(t, "12"), t23 = id_of(t, "23"), t123 = id_of(t, "123"), t345 = id_of(t, "345");
    const int t45 = id_of(t, "45");
    // Digits split into threes from the right; inside a piece, the lowest-ranked merge goes first.
    expect(t.encode("1") == std::vector<int>{d1}, "one digit");
    expect(t.encode("12") == std::vector<int>{t12}, "two digits are one piece");
    expect(t.encode("123") == std::vector<int>{t123}, "three digits are one piece");
    expect(t.encode("1234") == std::vector<int>({d1, t23, d4}), "four digits split 1|234 (and 234 merges 23 first)");
    expect(t.encode("12345") == std::vector<int>({t12, t345}), "five digits split 12|345");
    expect(t.encode("123456") == std::vector<int>({t123, t45, d6}), "six digits split 123|456");
    // Each run is counted afresh, however many come before it, and a long run takes time in line with its length.
    expect(t.encode("1234x12345") == std::vector<int>({d1, t23, d4, id_of(t, "x"), t12, t345}),
           "a second run splits by its own length");
    const std::string long_run(400000, '1');
    const auto started = std::chrono::steady_clock::now();
    expect(t.encode(long_run).size() >= long_run.size() / 3, "a long run of digits is encoded");
    expect(std::chrono::steady_clock::now() - started < std::chrono::seconds(20),
           "a long run of digits does not take quadratic time");
    const auto led = t.encode("x12345");
    expect(led.size() == 3 && led[1] == t12 && led[2] == t345, "a letter ends before the digit run");
    // No contraction suffix: "don't" is "don" + "'t" (the apostrophe starts a new word), unlike Inkling-2.
    const auto dont = t.encode("don't");
    expect(dont.size() == 4 && dont.back() == id_of(t, "'t"), "an apostrophe suffix is its own word");
    expect(t.encode("</s>") == std::vector<int>{2}, "a special that is also a vocabulary entry is matched by id");
}

void real_tokenizer_matches_mistral_common() {
    const char* dir = std::getenv("NINFER_NEMOCHONK_TOKENIZER_DIR");
    if (dir == nullptr || *dir == '\0') {
        std::cout << "nemochonk_tokenizer: NINFER_NEMOCHONK_TOKENIZER_DIR not set; the real-tokenizer comparison is "
                     "skipped\n";
        return;
    }
    const std::string root = dir;
    const fi::Tokenizer tokenizer(fi::TokenizerResources{read_text(root + "/tokenizer.json"),
                                                         read_text(root + "/tokenizer_config.json"),
                                                         read_text(root + "/generation_config.json")});
    expect(tokenizer.pipeline() == fi::Pipeline::Tekken, "the converted tokenizer.json loads as the Tekken pipeline");
    expect(tokenizer.vocab_size() == 262144 && tokenizer.has_exact_token_domain(262144),
           "1,000 specials and 261,144 BPE tokens, contiguous");
    expect(tokenizer.default_stop_token_ids() == std::vector<int>({2}), "generation stops at </s> (2)");
    expect(tokenizer.encode("[INST]") == std::vector<int>{3} && tokenizer.encode("[/INST]") == std::vector<int>{4} &&
               tokenizer.encode("[THINK]") == std::vector<int>{34} && tokenizer.encode("[/THINK]") == std::vector<int>{35} &&
               tokenizer.encode("[MODEL_SETTINGS]") == std::vector<int>{36},
           "the chat specials have Mistral's ids");
    expect(tokenizer.is_special_token(3) && !tokenizer.is_special_token(34),
           "control specials are special; [THINK] is not (it is shown in the text)");

    const Json encode = read_json(NINFER_SOURCE_DIR "/tests/fixtures/nemochonk/tokenizer_encode_golden.json");
    std::size_t checked = 0;
    for (const Json& item : encode.at("cases")) {
        const std::string text = item.at(0).get<std::string>();
        const auto want        = item.at(1).get<std::vector<int>>();
        const auto got         = tokenizer.encode(text);
        expect(got == want, "encode differs from mistral_common on \"" + text.substr(0, 60) + "\" (" +
                                std::to_string(got.size()) + " ids vs " + std::to_string(want.size()) + ")");
        expect(tokenizer.decode(got, fi::DecodeOptions{.skip_special_tokens = false}) == text,
               "decode does not give back \"" + text.substr(0, 60) + "\"");
        ++checked;
    }
    expect(checked == encode.at("count").get<std::size_t>() && checked >= 150, "every encode case ran");

    const Json chats = read_json(NINFER_SOURCE_DIR "/tests/fixtures/nemochonk/chat_template_golden.json");
    for (const Json& item : chats.at("cases")) {
        // Message text is literal, as the Frontend encodes it (the renderer's literal spans): a "[INST]" typed by
        // the user stays text, as in mistral_common.
        const std::string text = item.at("expected").get<std::string>();
        std::vector<ninfer::text::ByteSpan> literal;
        std::size_t from = 0;
        for (const Json& message : item.at("messages")) {
            if (!message.contains("content")) continue;
            const std::string content = message.at("content").get<std::string>();
            const std::size_t at      = text.find(content, from);
            if (content.empty() || at == std::string::npos) continue;
            literal.push_back({at, at + content.size()});
            from = at + content.size();
        }
        const auto got = tokenizer.encode_with_boundaries(text, {}, {}, literal).input_ids;
        expect(got == item.at("ids").get<std::vector<int>>(),
               "chat '" + item.at("name").get<std::string>() + "' tokenizes unlike mistral_common");
    }
}

} // namespace

int main() {
    try {
        the_tekken_shape_loads_and_splits();
        real_tokenizer_matches_mistral_common();
    } catch (const std::exception& e) {
        std::cerr << "FAILED: exception: " << e.what() << '\n';
        return 1;
    }
    if (g_failures != 0) { return 1; }
    std::cout << "nemochonk_tokenizer: PASS\n";
    return 0;
}
