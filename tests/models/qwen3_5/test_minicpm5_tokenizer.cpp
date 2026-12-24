// Check split boundaries with a small vocabulary on every run. Optionally compare the
// official tokenizer files against reference IDs from Hugging Face tokenizers.
#include "models/qwen3_5/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninfer::models::qwen3_5::frontend::Tokenizer;
using ninfer::models::qwen3_5::frontend::TokenizerResources;

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string read_optional(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { return {}; }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void test_split_boundaries() {
    using Json = nlohmann::json;
    // GPT-2 byte alphabet, with each byte's value as its token id.
    Json vocab = Json::object();
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const int cp = visible ? b : next++;
        std::string key;
        if (cp >= 128) { key += static_cast<char>(0xc0 | (cp >> 6)); }
        key += static_cast<char>(cp < 128 ? cp : 0x80 | (cp & 63));
        vocab[key] = b;
    }
    vocab["12"] = 256;
    vocab["123"] = 257;
    vocab["1234"] = 258;
    vocab["<s>"] = 259;
    // Merges that would cross the long-s contraction and NEXT LINE boundaries.
    vocab["¿t"] = 260;
    vocab["!Â"] = 261;
    const auto pre = Json::parse(R"pre({
  "type": "Sequence",
  "pretokenizers": [
    {
      "type": "Split",
      "pattern": {
        "Regex": "\\p{N}{1,3}"
      },
      "behavior": "Isolated",
      "invert": false
    },
    {
      "type": "Split",
      "pattern": {
        "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
      },
      "behavior": "Isolated",
      "invert": false
    },
    {
      "type": "ByteLevel",
      "add_prefix_space": false,
      "trim_offsets": true,
      "use_regex": false
    }
  ]
})pre");
    const Json model = {{"type", "BPE"}, {"vocab", vocab},
                        {"merges", Json::array({"1 2", "12 3", "123 4", "¿ t", "! Â"})}};
    const Json bos = {{"id", 259}, {"content", "<s>"}, {"special", true}, {"normalized", false},
                      {"single_word", false}, {"lstrip", false}, {"rstrip", false}};
    Json root = {{"model", model}, {"pre_tokenizer", pre}, {"added_tokens", Json::array({bos})}};
    const auto load = [&] { return Tokenizer(TokenizerResources{root.dump(), "{}", R"({"eos_token_id":259})"}); };
    const auto tokenizer = load();
    // The fourth digit cannot merge even though the vocabulary and merge rules permit it.
    const std::vector<int> expected{259, 257, '4', 256, '3'};
    if (tokenizer.encode("<s>1234123") != expected || tokenizer.decode(expected) != "<s>1234123") {
        throw std::runtime_error("MiniCPM5 digit split or overlapping BOS failed");
    }
    if (tokenizer.encode("'ſtop") != std::vector<int>{39, 197, 191, 't', 'o', 'p'} ||
        tokenizer.encode("!\u0085!") != std::vector<int>{'!', 194, 133, '!'}) {
        throw std::runtime_error("MiniCPM5 Unicode contraction or whitespace boundary failed");
    }
    root["pre_tokenizer"]["pretokenizers"][2]["use_regex"] = true;
    try {
        (void)load();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted incompatible ByteLevel stage");
}

struct Case {
    std::string text;
    std::vector<int> ids;  // reference ids without the post-processor BOS (the template writes it)
};

} // namespace

int main() {
    test_split_boundaries();
    const char* dir_env = std::getenv("NINFER_MINICPM5_TOKENIZER_DIR");
    if (dir_env == nullptr) {
        std::cout << "OK synthetic MiniCPM5, skipping real files (NINFER_MINICPM5_TOKENIZER_DIR unset)\n";
        return 0;
    }
    const std::string dir = dir_env;
    const Tokenizer tokenizer(TokenizerResources{read_file(dir + "/tokenizer.json"),
                                                 read_file(dir + "/tokenizer_config.json"),
                                                 read_optional(dir + "/generation_config.json")});
    const std::vector<Case> cases = {
        {"Explain why the sky is blue in two sentences.",
         {77524, 3212, 285, 9467, 357, 5863, 310, 947, 15046, 35}},
        {"The capital of France is Paris in 2024. Room 7391 costs 12345 dollars.",
         {608, 4894, 304, 6918, 357, 8181, 310, 242, 1734, 41, 35, 24283, 242, 18040, 38, 5816, 242,
          5645, 1266, 12179, 35}},
        {"123456789", {5645, 12740, 17371}},  // digits split in threes before the word regex
        {"Order 66: pay 1000000 in 3.14159 days!",
         {26060, 242, 1525, 47, 3266, 242, 1387, 791, 37, 310, 242, 40, 35, 6876, 2526, 3036, 22}},
        {"<s>hello</s>", {0, 59800, 1}},
        {"   1234", {394, 5645, 41}},
        {"a   1234567", {86, 394, 5645, 12740, 44}},
        {"foo\n   123", {53038, 220, 394, 5645}},
        {"Hi!你好 １２３４５", {19301, 22, 75828, 242, 76511, 96553, 325, 263, 325, 264, 325, 265}},
        {"", {}},
        {"   ", {394}},
        {"caf\xc3\xa9 42", {88, 51755, 242, 2189}},
    };
    int failures = 0;
    for (const Case& c : cases) {
        const std::vector<int> ids = tokenizer.encode(c.text);
        if (ids != c.ids) {
            std::cerr << "FAIL encode <" << c.text << ">: got";
            for (const int id : ids) { std::cerr << ' ' << id; }
            std::cerr << " want";
            for (const int id : c.ids) { std::cerr << ' ' << id; }
            std::cerr << '\n';
            ++failures;
            continue;
        }
        if (tokenizer.decode(ids) != c.text) {
            std::cerr << "FAIL roundtrip <" << c.text << ">\n";
            ++failures;
        }
    }
    if (failures != 0) { return 1; }
    std::cout << "OK minicpm5 tokenizer\n";
    return 0;
}
