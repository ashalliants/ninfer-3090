// The Nanbeige tokenizer pipeline: a Metaspace pre-tokenizer (spaces become U+2581, prepended
// to the first character), no normalizer, BPE with byte_fallback over the whole text as one word,
// and a TemplateProcessing post-processor the loader accepts and ignores. A tokenizer.json that
// describes it loads; anything else is refused.

#include "models/qwen3_5/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::models::qwen3_5::frontend::Pipeline;
using ninfer::models::qwen3_5::frontend::Tokenizer;
using ninfer::models::qwen3_5::frontend::TokenizerResources;
using Json = nlohmann::json;

int g_failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++g_failures;
    }
}

Json read_json(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    return Json::parse(in);
}

std::string byte_token_name(int byte) {
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string name("<0x00>");
    name[3] = kHex[(byte >> 4) & 0xf];
    name[4] = kHex[byte & 0xf];
    return name;
}

Json nanbeige_pre_tokenizer() {
    return {{"type", "Metaspace"},
            {"replacement", "▁"},
            {"prepend_scheme", "first"},
            {"split", false}};
}

Json nanbeige_decoder() {
    const Json replace = Json{{"type", "Replace"},
                              {"pattern", Json{{"String", "▁"}}},
                              {"content", " "}};
    const Json byte_fallback = Json{{"type", "ByteFallback"}};
    const Json fuse = Json{{"type", "Fuse"}};
    const Json strip = Json{{"type", "Strip"}, {"content", " "}, {"start", 1}, {"stop", 0}};
    return Json{{"type", "Sequence"},
                {"decoders", Json::array({replace, byte_fallback, fuse, strip})}};
}

Json nanbeige_post_processor() {
    return {{"type", "TemplateProcessing"},
            {"single", Json::array()},
            {"pair", Json::array()},
            {"special_tokens", Json::object()}};
}

struct Built {
    std::string tokenizer_json, config_json, generation_json;
};

// A tiny Metaspace vocabulary: <unk>/<s>/</s> also listed in the vocabulary (as the real file
// does), all 256 byte tokens, one marker, single letters, and the merges to assemble them.
Built build(const Json& pre_tokenizer, const Json& decoder, const Json& post_processor,
            bool with_normalizer_key) {
    Json vocab = Json::object();
    vocab["<unk>"] = 0;
    vocab["<s>"] = 1;
    vocab["</s>"] = 2;
    for (int b = 0; b < 256; ++b) { vocab[byte_token_name(b)] = 3 + b; }
    vocab["▁"] = 259;
    vocab["a"] = 260;
    vocab["b"] = 261;
    vocab["▁a"] = 262;
    vocab["▁b"] = 263;
    vocab["▁▁"] = 264;
    vocab["▁ab"] = 265;
    vocab["ab"] = 266;
    const auto added = [](int id, const char* content, bool special, bool normalized) {
        return Json{{"id", id}, {"content", content}, {"single_word", false}, {"lstrip", false},
                    {"rstrip", false}, {"normalized", normalized}, {"special", special}};
    };
    Json added_tokens =
        Json::array({added(0, "<unk>", true, true), added(1, "<s>", true, true),
                     added(2, "</s>", true, true), added(267, "<tool>", false, true),
                     added(268, "<end>", true, false)});
    Json merges = Json::array(
        {Json::array({"a", "b"}), Json::array({"▁", "a"}), Json::array({"▁", "b"}),
         Json::array({"▁", "ab"}), Json::array({"▁", "▁"})});
    Json root = {{"version", "1.0"},
                 {"added_tokens", added_tokens},
                 {"pre_tokenizer", pre_tokenizer},
                 {"post_processor", post_processor},
                 {"decoder", decoder},
                 {"model",
                  {{"type", "BPE"},
                   {"dropout", nullptr},
                   {"unk_token", "<unk>"},
                   {"continuing_subword_prefix", nullptr},
                   {"end_of_word_suffix", nullptr},
                   {"fuse_unk", true},
                   {"byte_fallback", true},
                   {"ignore_merges", false},
                   {"vocab", vocab},
                   {"merges", merges}}}};
    if (with_normalizer_key) { root["normalizer"] = nullptr; }
    Json decoder_map = Json::object();
    for (const Json& a : added_tokens) {
        decoder_map[std::to_string(a.at("id").get<int>())] = Json{
            {"content", a.at("content")}, {"single_word", false}, {"lstrip", false},
            {"rstrip", false}, {"normalized", a.at("normalized")}, {"special", a.at("special")}};
    }
    Json config = {{"added_tokens_decoder", decoder_map}};
    Json generation = {{"eos_token_id", 268}};
    return {root.dump(), config.dump(), generation.dump()};
}

Tokenizer make(const Built& b) {
    return Tokenizer(TokenizerResources{b.tokenizer_json, b.config_json, b.generation_json});
}

bool refuses(const Built& b) {
    try {
        (void)make(b);
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int byte_id(int byte) { return 3 + byte; }

void a_nanbeige_tokenizer_loads_and_encodes_metaspace() {
    for (const bool with_normalizer_key : {false, true}) {
        const Tokenizer tokenizer =
            make(build(nanbeige_pre_tokenizer(), nanbeige_decoder(), nanbeige_post_processor(),
                       with_normalizer_key));
        expect(tokenizer.pipeline() == Pipeline::Nanbeige, "the pipeline is recognised as Nanbeige's");
        expect(tokenizer.vocab_size() == 269 && tokenizer.has_exact_token_domain(269),
               "269 tokens, contiguous");
        // Metaspace with split=false is one piece; the empty text is none.
        expect(ninfer::models::qwen3_5::frontend::pre_tokenize_ends(Pipeline::Nanbeige, "a b").size() == 1,
               "one pre-tokenizer piece");
        expect(ninfer::models::qwen3_5::frontend::pre_tokenize_ends(Pipeline::Nanbeige, "").empty(),
               "no piece for the empty text");
        // The first character always gets the marker; one leading space is consumed by it.
        expect(tokenizer.encode("a") == std::vector<int>{262}, "'a' is one token");
        expect(tokenizer.encode(" a") == std::vector<int>{262}, "one leading space is dropped");
        expect(tokenizer.encode("") == std::vector<int>{}, "empty encodes to no tokens");
        expect(tokenizer.encode(" ") == std::vector<int>{259}, "a lone space is the bare marker");
        // Every other space becomes the marker; merges cross the old word boundary.
        expect(tokenizer.encode("a b") == (std::vector<int>{262, 263}), "one internal space");
        // The (marker, letter) merges outrank (marker, marker) here, so the run splits around
        // the second space; the real vocabulary ranks them the other way round.
        expect(tokenizer.encode("a  b") == (std::vector<int>{262, 259, 263}),
               "two spaces encode without losing a marker");
        expect(tokenizer.encode("a b ") == (std::vector<int>{262, 263, 259}),
               "a trailing space is kept");
        // BPE still merges: the marker plus 'ab' (itself merged from 'a' and 'b').
        expect(tokenizer.encode("ab") == std::vector<int>{265}, "merges assemble the word");
        // An unseen codepoint falls back to its UTF-8 bytes, each a fixed byte token (U+2603).
        expect(tokenizer.encode("a☃b") ==
                   (std::vector<int>{262, byte_id(0xe2), byte_id(0x98), byte_id(0x83), 261}),
               "byte fallback in natural byte order");
        // Decode is the marker as a space, byte tokens reassembled, one leading space stripped.
        expect(tokenizer.decode(std::vector<int>{262, 263}) == "a b", "decode joins words");
        expect(tokenizer.decode(std::vector<int>{259}) == "", "the bare marker strips away");
        expect(tokenizer.decode(std::vector<int>{264}) == " ", "two markers strip to one space");
        expect(tokenizer.decode(std::vector<int>{byte_id(0xe2), byte_id(0x98), byte_id(0x83)}) ==
                   "☃",
               "byte tokens reassemble");
        expect(tokenizer.decode(tokenizer.encode("a  b")) == "a  b", "internal spaces round-trip");
        expect(tokenizer.decode(tokenizer.encode("a ")) == "a ", "a trailing space round-trips");
        expect(tokenizer.decode(tokenizer.encode(" a")) == "a", "a leading space does not round-trip");
        // The control tokens live in the vocabulary too, and the mixed normalized flags are moot
        // without a normalizer; special flags come from the added tokens.
        expect(tokenizer.encode("a<tool>") == (std::vector<int>{262, 267}), "added tokens match");
        // Only the start of the input gets the extra marker (prepend_scheme first): text after an
        // added token does not, and keeps the marker its own space becomes.
        expect(tokenizer.encode("<tool>a") == (std::vector<int>{267, 260}), "no marker after an added token");
        expect(tokenizer.encode("<tool> a") == (std::vector<int>{267, 262}), "a space after an added token");
        expect(tokenizer.encode("a<end>b<tool>ab") == (std::vector<int>{262, 268, 261, 267, 266}),
               "no marker after any added token");
        // A literal marker at the start already is the marker.
        expect(tokenizer.encode("▁a") == std::vector<int>{262}, "a literal marker is not doubled");
        expect(tokenizer.encode("▁") == std::vector<int>{259}, "a lone literal marker");
        expect(tokenizer.encode(" ▁a") == (std::vector<int>{259, 262}), "a space, then a literal marker");
        expect(tokenizer.is_special_token(0) && tokenizer.is_special_token(268) &&
                   !tokenizer.is_special_token(267) && !tokenizer.is_special_token(262),
               "special flags are kept");
        expect(tokenizer.decode(std::vector<int>{262, 267}) == "a<tool>", "added tokens decode");
        expect(tokenizer.default_stop_token_ids() == std::vector<int>{268}, "stop at <end>");
    }
}

// Byte boundaries inside a run (message, cache and rewrite boundaries) map to exact token frontiers
// where a token ends there, and only to the run's start where a token spans them.
void internal_boundaries_map_to_token_frontiers() {
    const Tokenizer tokenizer = make(
        build(nanbeige_pre_tokenizer(), nanbeige_decoder(), nanbeige_post_processor(), false));
    const auto frontiers = [&](std::string_view text, std::vector<std::size_t> at) {
        std::vector<int> out; // -1: no exact frontier
        for (const auto& boundary : tokenizer.encode_with_boundaries(text, at).boundaries) {
            out.push_back(boundary.exact_frontier ? static_cast<int>(*boundary.exact_frontier) : -1);
        }
        return out;
    };
    // [marker a][marker b]: the byte after "a", and inside the second token.
    expect(frontiers("a b", {0, 1, 2, 3}) == (std::vector<int>{0, 1, -1, 2}), "the start of the input");
    // [tool][a][marker b][end][b]: a run after an added token has no leading marker.
    expect(frontiers("<tool>a b<end>b", {0, 6, 7, 8, 9, 14, 15}) ==
               (std::vector<int>{0, 1, 2, -1, 3, 4, 5}),
           "runs after added tokens");
}

// The cache of long runs is keyed by text alone, so a run that starts the input (extra marker) and
// the same text after an added token must not share an entry, in either order.
void long_runs_keep_their_own_ids() {
    std::string run;
    while (run.size() < 64U * 1024U) { run += "ab b"; }
    for (const bool start_first : {false, true}) {
        const Tokenizer tokenizer = make(
            build(nanbeige_pre_tokenizer(), nanbeige_decoder(), nanbeige_post_processor(), false));
        for (int round = 0; round < 2; ++round) {
            if (start_first) { expect(tokenizer.encode(run).front() == 265, "a long run at the start"); }
            expect(tokenizer.encode("<tool>" + run).at(1) == 266, "the same run after an added token");
            if (!start_first) { expect(tokenizer.encode(run).front() == 265, "a long run at the start"); }
        }
    }
}

void other_descriptions_are_refused() {
    const Json qwen_split = Json{{"type", "Sequence"},
                                 {"pretokenizers",
                                  Json::array({{{"type", "Split"},
                                                {"pattern", {{"Regex", "x"}}},
                                                {"behavior", "Isolated"},
                                                {"invert", false}},
                                               {{"type", "ByteLevel"},
                                                {"add_prefix_space", false},
                                                {"trim_offsets", true},
                                                {"use_regex", false}}})}};
    expect(refuses(build(qwen_split, nanbeige_decoder(), nanbeige_post_processor(), false)),
           "a Qwen pre-tokenizer is refused");
    Json split_true = nanbeige_pre_tokenizer();
    split_true["split"] = true;
    expect(refuses(build(split_true, nanbeige_decoder(), nanbeige_post_processor(), false)),
           "Metaspace with split=true is refused");
    Json other_marker = nanbeige_pre_tokenizer();
    other_marker["replacement"] = " ";
    expect(refuses(build(other_marker, nanbeige_decoder(), nanbeige_post_processor(), false)),
           "another replacement character is refused");
    Json stripped = nanbeige_decoder();
    stripped["decoders"].erase(3);
    expect(refuses(build(nanbeige_pre_tokenizer(), stripped, nanbeige_post_processor(), false)),
           "a decoder without Strip is refused");
    expect(refuses(build(nanbeige_pre_tokenizer(), Json{{"type", "ByteLevel"}},
                         nanbeige_post_processor(), false)),
           "a ByteLevel decoder is refused");
    expect(refuses(build(nanbeige_pre_tokenizer(), nanbeige_decoder(), Json{{"type", "ByteLevel"}},
                         false)),
           "a ByteLevel post-processor is refused");
    expect(refuses(build(nanbeige_pre_tokenizer(), nanbeige_decoder(), nanbeige_post_processor(),
                         true)) == false,
           "an explicit null normalizer still loads");
    // The common gates still apply: a normalizer, no byte fallback, ignored merges.
    Built nfc = build(nanbeige_pre_tokenizer(), nanbeige_decoder(), nanbeige_post_processor(), false);
    {
        Json root = Json::parse(nfc.tokenizer_json);
        root["normalizer"] = Json{{"type", "NFC"}};
        nfc.tokenizer_json = root.dump();
    }
    expect(refuses(nfc), "a normalizer with the Metaspace pre-tokenizer is refused");
    Built no_fallback =
        build(nanbeige_pre_tokenizer(), nanbeige_decoder(), nanbeige_post_processor(), false);
    {
        Json root = Json::parse(no_fallback.tokenizer_json);
        root["model"]["byte_fallback"] = false;
        no_fallback.tokenizer_json = root.dump();
    }
    expect(refuses(no_fallback), "byte_fallback=false is refused");
}

// The whole encoder against the reference library, on the real tokenizer.json (18 MB, not in the
// repository): set NINFER_NANBEIGE_TOKENIZER_JSON to a copy of the checkpoint's file to run it.
// The expected ids are the Hugging Face tokenizers library's
// (tests/fixtures/nanbeige/tokenizer_encode_golden.json); decoding must give the recorded text back.
void real_tokenizer_encodes_like_hugging_face() {
    const char* path = std::getenv("NINFER_NANBEIGE_TOKENIZER_JSON");
    if (path == nullptr || *path == '\0') {
        std::cout << "nanbeige_tokenizer: NINFER_NANBEIGE_TOKENIZER_JSON not set; the real-tokenizer "
                     "comparison is skipped\n";
        return;
    }
    std::ifstream in(path, std::ios::binary);
    std::stringstream raw;
    raw << in.rdbuf();
    const Json root = Json::parse(raw.str());
    Json decoder = Json::object();
    for (const Json& a : root.at("added_tokens")) {
        decoder[std::to_string(a.at("id").get<int>())] = Json{{"content", a.at("content")},
                                                              {"single_word", false},
                                                              {"lstrip", false},
                                                              {"rstrip", false},
                                                              {"normalized", a.at("normalized")},
                                                              {"special", a.at("special")}};
    }
    const std::string config = Json{{"added_tokens_decoder", decoder}}.dump();
    const std::string generation = Json{{"eos_token_id", 166101}}.dump();
    const std::string tokenizer_json = raw.str();
    const Tokenizer tokenizer(TokenizerResources{tokenizer_json, config, generation});
    expect(tokenizer.pipeline() == Pipeline::Nanbeige, "the real tokenizer.json is the Nanbeige pipeline");
    expect(tokenizer.vocab_size() == 166107 && tokenizer.has_exact_token_domain(166107),
           "166,107 tokens, contiguous");
    const Json golden =
        read_json(NINFER_SOURCE_DIR "/tests/fixtures/nanbeige/tokenizer_encode_golden.json");
    std::size_t checked = 0;
    for (const Json& item : golden.at("encode_cases")) {
        const std::string text = item.at("text").get<std::string>();
        const auto want = item.at("ids").get<std::vector<int>>();
        const auto got = tokenizer.encode(text);
        if (got != want) {
            expect(false, "encode differs from Hugging Face on \"" + item.at("name").get<std::string>() +
                              "\" (" + std::to_string(got.size()) + " ids vs " +
                              std::to_string(want.size()) + ")");
        }
        const auto decoded = item.at("decoded").get<std::string>();
        expect(tokenizer.decode(got) == decoded, "decode does not give back \"" +
                                                     item.at("name").get<std::string>() + "\"");
        ++checked;
    }
    expect(checked == golden.at("count").get<std::size_t>(), "every golden case ran");
    for (const Json& item : golden.at("decode_cases")) {
        const auto ids = item.at("ids").get<std::vector<int>>();
        expect(tokenizer.decode(ids) == item.at("decoded").get<std::string>(),
               "decode-only case \"" + item.at("name").get<std::string>() + "\"");
    }
    expect(tokenizer.default_stop_token_ids() == std::vector<int>{166101}, "stop at <|im_end|>");
    expect(tokenizer.is_special_token(166100) && !tokenizer.is_special_token(166103) &&
               !tokenizer.is_special_token(32349),
           "special flags come from tokenizer.json");
}

} // namespace

int main() {
    try {
        a_nanbeige_tokenizer_loads_and_encodes_metaspace();
        internal_boundaries_map_to_token_frontiers();
        long_runs_keep_their_own_ids();
        other_descriptions_are_refused();
        real_tokenizer_encodes_like_hugging_face();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++g_failures;
    }
    if (g_failures == 0) { std::cout << "nanbeige_tokenizer: passed\n"; }
    return g_failures == 0 ? 0 : 1;
}
