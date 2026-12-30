#include "models/qwen3_5/frontend/tokenizer.h"
#include "ops/common/relaxed_accept.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

// The DeepSeek-V4 pre-tokenizer, as tokenizer.json spells it (Hugging Face Split patterns, Oniguruma syntax).
constexpr std::string_view kDsv4DigitsPattern = "\\p{N}{1,3}";
constexpr std::string_view kDsv4CjkPattern    = "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+";
constexpr std::string_view kDsv4WordPattern =
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| "
    "?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

// MiniCPM5's pre-tokenizer: a digits-in-threes Split, then the GPT-2 word regex, then byte level.
constexpr std::string_view kMiniCpmDigitsPattern = "\\p{N}{1,3}";
constexpr std::string_view kMiniCpmSplitPattern =
    R"mini((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)mini";

// Inkling-2's word regex, as its tokenizer.json spells it.
constexpr std::string_view kInkling2SplitPattern =
    R"ink([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)ink"
    R"ink(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)ink"
    R"ink(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)ink";

// Mistral's Tekken word regex (NemoChonk's tekken.json "pattern"), as the converter's tokenizer.json spells it.
constexpr std::string_view kTekkenSplitPattern =
    R"tek([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)tek";

Pipeline validate_pipeline(const Json& root, const Json& model) {
    const auto require = [](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                        " is not supported by the Qwen tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    const auto is_split = [&](const Json& split, std::string_view pattern) {
        return type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
               split["pattern"].value("Regex", std::string{}) == pattern &&
               split.value("behavior", std::string{}) == "Isolated" &&
               split.value("invert", Json(false)) == false;
    };
    const auto is_plain_byte_level = [&](const Json& bytes) {
        return type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
               bytes.value("use_regex", Json(true)) == false;
    };
    // Omitted pipeline descriptions use the architecture's fixed tokenizer semantics.
    // An explicit description must agree with the implemented transformations.
    Pipeline pipeline = Pipeline::Qwen;
    const bool no_normalizer =
        !root.contains("normalizer") || root["normalizer"].is_null() ||
        (type(root["normalizer"], "Sequence") && root["normalizer"].contains("normalizers") &&
         root["normalizer"]["normalizers"].is_array() && root["normalizer"]["normalizers"].empty());
    // Nanbeige's SentencePiece-style pre-tokenizer (tokenizer.json spells the replacement inline).
    const auto is_metaspace = [&](const Json& pre) {
        return pre.is_object() && type(pre, "Metaspace") &&
               pre.value("replacement", std::string{}) == "▁" &&
               pre.value("prepend_scheme", std::string{}) == "first" &&
               pre.value("split", Json(true)) == false;
    };
    const auto split_pattern = [](const Json& pre) {
        if (!pre.is_object() || !pre.contains("pretokenizers") || !pre["pretokenizers"].is_array() ||
            pre["pretokenizers"].size() != 2 || !pre["pretokenizers"][0].is_object() ||
            !pre["pretokenizers"][0].contains("pattern") || !pre["pretokenizers"][0]["pattern"].is_object()) {
            return std::string{};
        }
        return pre["pretokenizers"][0]["pattern"].value("Regex", std::string{});
    };
    const auto is_minicpm5 = [&](const Json& pre) {
        if (!type(pre, "Sequence") || !pre.contains("pretokenizers")) { return false; }
        const auto& stages = pre["pretokenizers"];
        return stages.is_array() && stages.size() == 3 &&
               is_split(stages[0], kMiniCpmDigitsPattern) &&
               is_split(stages[1], kMiniCpmSplitPattern) && is_plain_byte_level(stages[2]);
    };
    if (root.contains("pre_tokenizer") && is_minicpm5(root["pre_tokenizer"])) {
        require(no_normalizer, "normalizer");
        pipeline = Pipeline::MiniCPM5;
    } else if (root.contains("pre_tokenizer") && is_metaspace(root["pre_tokenizer"])) {
        require(is_metaspace(root["pre_tokenizer"]), "pre_tokenizer");
        require(no_normalizer, "normalizer");
        require(model.value("byte_fallback", Json(false)) == true, "model.byte_fallback");
        require(model.value("ignore_merges", Json(true)) == false, "model.ignore_merges");
        if (root.contains("decoder")) {
            const auto& dec = root["decoder"];
            require(type(dec, "Sequence") && dec.contains("decoders") &&
                        dec["decoders"].is_array() && dec["decoders"].size() == 4,
                    "decoder");
            const auto& stages = dec["decoders"];
            require(type(stages[0], "Replace") && stages[0].contains("pattern") &&
                        stages[0]["pattern"].is_object() &&
                        stages[0]["pattern"].value("String", std::string{}) == "▁" &&
                        stages[0].value("content", std::string{}) == " ",
                    "decoder.Replace");
            require(type(stages[1], "ByteFallback"), "decoder.ByteFallback");
            require(type(stages[2], "Fuse"), "decoder.Fuse");
            require(type(stages[3], "Strip") && stages[3].value("content", std::string{}) == " " &&
                        stages[3].value("start", -1) == 1 && stages[3].value("stop", -1) == 0,
                    "decoder.Strip");
        }
        // The TemplateProcessing post-processor only prepends the role marker the chat template
        // already emits; the encoder never applies it.
        if (root.contains("post_processor") && !root["post_processor"].is_null()) {
            require(type(root["post_processor"], "TemplateProcessing"), "post_processor");
        }
        pipeline = Pipeline::Nanbeige;
    } else if (root.contains("pre_tokenizer") &&
               split_pattern(root["pre_tokenizer"]) == kInkling2SplitPattern) {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && is_split(pre["pretokenizers"][0], kInkling2SplitPattern),
                "pre_tokenizer.Split");
        require(is_plain_byte_level(pre["pretokenizers"][1]), "pre_tokenizer.ByteLevel");
        require(no_normalizer, "normalizer");
        pipeline = Pipeline::Inkling2;
    } else if (root.contains("pre_tokenizer") && split_pattern(root["pre_tokenizer"]) == kTekkenSplitPattern) {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && is_split(pre["pretokenizers"][0], kTekkenSplitPattern),
                "pre_tokenizer.Split");
        require(is_plain_byte_level(pre["pretokenizers"][1]), "pre_tokenizer.ByteLevel");
        require(no_normalizer, "normalizer");
        pipeline = Pipeline::Tekken;
    } else if (root.contains("pre_tokenizer") && root["pre_tokenizer"].is_object() &&
        root["pre_tokenizer"].contains("pretokenizers") &&
        root["pre_tokenizer"]["pretokenizers"].is_array() &&
        root["pre_tokenizer"]["pretokenizers"].size() == 4) {
        const auto& stages = root["pre_tokenizer"]["pretokenizers"];
        require(type(root["pre_tokenizer"], "Sequence") && is_split(stages[0], kDsv4DigitsPattern) &&
                    is_split(stages[1], kDsv4CjkPattern) && is_split(stages[2], kDsv4WordPattern) &&
                    is_plain_byte_level(stages[3]),
                "pre_tokenizer");
        // No normalizer: text reaches the pre-tokenizer unchanged (an empty Sequence or null is the same).
        require(no_normalizer, "normalizer");
        pipeline = Pipeline::Dsv4;
    } else {
        // Qwen4 has no normalizer and looks whole words up before merging (ignore_merges); Qwen3.5 applies NFC
        // and always merges. The split regex and byte level are the same.
        if (no_normalizer && model.value("ignore_merges", Json(false)) == true) {
            pipeline = Pipeline::Qwen4;
        } else if (root.contains("normalizer")) {
            require(type(root["normalizer"], "NFC"), "normalizer");
        }
        if (root.contains("pre_tokenizer")) {
            const auto& pre = root["pre_tokenizer"];
            require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                        pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == 2,
                    "pre_tokenizer");
            require(is_split(pre["pretokenizers"][0], kQwenSplitPattern), "pre_tokenizer.Split");
            require(is_plain_byte_level(pre["pretokenizers"][1]), "pre_tokenizer.ByteLevel");
        }
    }
    // Nanbeige's Sequence decoder and TemplateProcessing post-processor were validated above.
    if (pipeline != Pipeline::Nanbeige) {
        if (root.contains("decoder")) { require(type(root["decoder"], "ByteLevel"), "decoder"); }
        // Muse Glimmer 1.5 (Inkling-2's pipeline) describes a TemplateProcessing post-processor that puts one special
        // token (its BOS) before a single sequence, for callers that ask for special tokens. Its chat template writes
        // the BOS itself, and this tokenizer never runs a post-processor, so only that shape is accepted and ignored.
        const auto special_token_then_sequence = [&](const Json& post) {
            if (!type(post, "TemplateProcessing") || !post.contains("single") || !post["single"].is_array() ||
                post["single"].size() != 2) {
                return false;
            }
            const Json& first  = post["single"][0];
            const Json& second = post["single"][1];
            return first.is_object() && first.contains("SpecialToken") && second.is_object() &&
                   second.contains("Sequence") && second["Sequence"].is_object() &&
                   second["Sequence"].value("id", std::string{}) == "A";
        };
        if (root.contains("post_processor") && !root["post_processor"].is_null()) {
            const Json& post = root["post_processor"];
            require(type(post, "ByteLevel") ||
                        ((pipeline == Pipeline::Inkling2 || pipeline == Pipeline::MiniCPM5) &&
                         special_token_then_sequence(post)),
                    "post_processor");
        }
    }
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    // Inkling-2's, Qwen4's and Tekken's BPE look a whole word up in the vocabulary before merging (tiktoken's rule);
    // the others always merge.
    const bool whole_words = whole_word_lookup(pipeline);
    require(model.value("ignore_merges", Json(false)) == whole_words, "model.ignore_merges");
    require(!whole_words || model.value("byte_fallback", Json(false)) == false,
            "model.byte_fallback");
    return pipeline;
}

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

// Qwen4's tokenizer marks the reasoning and tool-call markers special; Qwen3.5's does not. The serving
// frontend finds reasoning and tool calls in the presented text, as for Qwen3.5, so under the Qwen4 pipeline
// these markers are presented (not skipped). Ids, encoding and the chat template are unchanged.
void present_qwen4_markup(AddedToken& token, Pipeline pipeline) {
    if (pipeline != Pipeline::Qwen4) { return; }
    for (const std::string_view marker :
         {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}) {
        if (token.content == marker) { token.special = false; }
    }
}

// `normalized` asks for the normalizer to run over the token before matching; a pipeline without one (Dsv4,
// Inkling2) makes it irrelevant, so it is accepted there.
void validate_supported_added_token(const AddedToken& token, std::string_view label, Pipeline pipeline) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip ||
        (token.normalized && pipeline == Pipeline::Qwen)) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens, Pipeline pipeline) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label, pipeline);
        present_qwen4_markup(token, pipeline);
        const auto index = static_cast<std::size_t>(token.id);
        // DeepSeek-V4's tokenizer.json lists its first control tokens (BOS, EOS, pad) in the vocabulary too, a
        // Tekken one all of its specials and Nanbeige's <unk>, <s> and </s>, with the same id and content: that is
        // the same token twice, not a clash.
        const auto in_vocab = occupied_vocab_tokens.find(token.content);
        const bool same_as_vocab_entry =
            (pipeline == Pipeline::Dsv4 || pipeline == Pipeline::Tekken || pipeline == Pipeline::Nanbeige ||
             pipeline == Pipeline::MiniCPM5) &&
            in_vocab != occupied_vocab_tokens.end() && in_vocab->second == token.id;
        if (occupied_vocab_ids.contains(token.id) && !same_as_vocab_entry) {
            throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if ((occupied_vocab_tokens.contains(token.content) && !same_as_vocab_entry) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens, Pipeline pipeline) {
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label, pipeline);
        present_qwen4_markup(token, pipeline);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (occupied_vocab_ids.contains(id)) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            occupied_vocab_tokens.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(const Json& model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id) {
    const Json& merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = build_byte_level_decoder();
    std::string bytes;
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(token, "Tokenizer::decode token id " + std::to_string(id));
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_letter_or_mark(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_non_space_non_letter_mark_number(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_mark(codepoint) && !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset, std::string_view suffix) {
    if (offset + suffix.size() > text.size()) { return false; }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
        const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) { return false; }
    }
    return true;
}

uni::CodepointSpan qwen_codepoint_at(std::string_view text, std::size_t offset) {
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

std::size_t qwen_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = qwen_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    if (cp == '\'') {
        constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (std::string_view suffix : suffixes) {
            if (ascii_ci_matches(text, after_first, suffix)) { return after_first + suffix.size(); }
        }
    }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? qwen_codepoint_at(text, after_first).value : 0;
    if (is_letter_or_mark(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_letter_or_mark(next))) {
        std::size_t end = is_letter_or_mark(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_letter_or_mark(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) { return after_first; }

    if ((cp == ' ' && has_next && is_non_space_non_letter_mark_number(next)) ||
        is_non_space_non_letter_mark_number(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_non_space_non_letter_mark_number(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

std::size_t regex_contraction_end(std::string_view text, std::size_t at) {
    if (at >= text.size() || text[at] != '\'') { return at; }
    for (std::string_view suffix : {"s", "t", "re", "ve", "m", "ll", "d"}) {
        if (ascii_ci_matches(text, at + 1, suffix)) { return at + 1 + suffix.size(); }
    }
    // (?i) folds by Unicode: U+017F LATIN SMALL LETTER LONG S matches s too (no other code point folds to one of these).
    if (text.substr(at + 1, 2) == "\xc5\xbf") { return at + 3; }
    return at;
}

bool regex_space(std::int32_t cp) noexcept { return uni::is_whitespace(cp) || cp == 0x85; }

bool is_non_space_non_letter_non_number_cp(std::int32_t codepoint) noexcept {
    return !regex_space(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_number(codepoint);
}

// MiniCPM5's word end: the digits Split isolates runs of up to three numbers first, then the GPT-2
// regex runs inside what remains. Letters only (combining marks are punctuation-class here, unlike
// Qwen's regex).
std::size_t minicpm_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = qwen_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    const auto contraction = regex_contraction_end(text, begin);
    if (contraction != begin) { return contraction; }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? qwen_codepoint_at(text, after_first).value : 0;
    if (uni::is_letter(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && uni::is_letter(next))) {
        std::size_t end = uni::is_letter(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!uni::is_letter(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        for (int count = 1; count < 3 && end < text.size(); ++count) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!uni::is_number(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if ((cp == ' ' && has_next && is_non_space_non_letter_non_number_cp(next)) ||
        is_non_space_non_letter_non_number_cp(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_non_space_non_letter_non_number_cp(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (regex_space(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!regex_space(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        // The first Split ends this piece immediately before a number. The
        // whitespace lookahead therefore sees end-of-input at that boundary.
        if (end == text.size() || uni::is_number(qwen_codepoint_at(text, end).value)) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

// ---------------------------------------------------------------- DeepSeek-V4 pre-tokenizer
//
// tokenizer.json's three Splits (behaviour Isolated: every match and every gap between matches is a piece),
// applied one after another to the pieces the previous one made:
//   1. \p{N}{1,3}                       digits, in runs of up to three;
//   2. [一-龥぀-ゟ゠-ヿ]+   runs of CJK ideographs and kana;
//   3. the word regex, once per piece the first two leave (its end-of-text is the end of that piece).
// `dsv4_word_end` returns where the piece starting at `begin` (always a piece start) ends.

bool dsv4_is_cjk(std::int32_t cp) noexcept {
    return (cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x309f) || (cp >= 0x30a0 && cp <= 0x30ff);
}

// Oniguruma's \s over UTF-8: Unicode White_Space.
bool dsv4_is_space(std::int32_t cp) noexcept { return uni::is_whitespace(cp) || cp == 0x85; }

bool dsv4_is_ascii_punct(std::int32_t cp) noexcept {
    constexpr std::string_view set = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    return cp > 0 && cp < 0x80 && set.find(static_cast<char>(cp)) != std::string_view::npos;
}

bool dsv4_is_ascii_letter(std::int32_t cp) noexcept { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); }

bool dsv4_is_punct_or_symbol(std::int32_t cp) noexcept { return uni::is_punctuation(cp) || uni::is_symbol(cp); }

// [^\r\n\p{L}\p{P}\p{S}]
bool dsv4_is_prefix_char(std::int32_t cp) noexcept {
    return !is_newline(cp) && !uni::is_letter(cp) && !dsv4_is_punct_or_symbol(cp);
}

// The word regex's alternatives tried at `at` in order, over text[0, limit): the end of the first that matches,
// or npos when none does (the position then belongs to a gap).
std::size_t dsv4_match_at(std::string_view text, std::size_t at, std::size_t limit) {
    const auto codepoint = [&](std::size_t offset) { return qwen_codepoint_at(text, offset); };
    const uni::CodepointSpan first = codepoint(at);
    const std::size_t after_first  = at + first.length;
    const bool has_next            = after_first < limit;
    const std::int32_t next        = has_next ? codepoint(after_first).value : 0;
    const std::int32_t cp          = first.value;
    const auto run_end = [&](std::size_t from, auto&& in_class) {
        std::size_t end = from;
        while (end < limit) {
            const uni::CodepointSpan value = codepoint(end);
            if (!in_class(value.value)) { break; }
            end += value.length;
        }
        return end;
    };

    // 1. [ASCII punctuation][A-Za-z]+
    if (dsv4_is_ascii_punct(cp) && has_next && dsv4_is_ascii_letter(next)) {
        return run_end(after_first, dsv4_is_ascii_letter);
    }
    // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if (dsv4_is_prefix_char(cp) && has_next && is_letter_or_mark(next)) {
        return run_end(after_first, is_letter_or_mark);
    }
    if (is_letter_or_mark(cp)) { return run_end(at, is_letter_or_mark); }
    // 3.  ?[\p{P}\p{S}]+[\r\n]*
    {
        std::size_t from = at;
        if (cp == ' ' && has_next && dsv4_is_punct_or_symbol(next)) {
            from = after_first;
        } else if (!dsv4_is_punct_or_symbol(cp)) {
            from = std::string_view::npos;
        }
        if (from != std::string_view::npos) {
            return run_end(run_end(from, dsv4_is_punct_or_symbol), is_newline);
        }
    }
    if (!dsv4_is_space(cp)) { return std::string_view::npos; }
    // 4-6. whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
    std::size_t end              = at;
    std::size_t last_begin       = at;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count            = 0;
    while (end < limit) {
        const uni::CodepointSpan value = codepoint(end);
        if (!dsv4_is_space(value.value)) { break; }
        last_begin = end;
        end += value.length;
        ++count;
        if (is_newline(value.value)) { last_newline_end = end; }
    }
    if (last_newline_end != std::string_view::npos) { return last_newline_end; }
    if (end == limit) { return end; }
    return count >= 2 ? last_begin : end;
}

// `limit` is the end of the stage 1/2 piece the previous call was inside (0 at the start): a word that ends before
// it starts inside the same piece, so the piece's end is found once per piece, not once per word (a long run of
// ordinary text would otherwise be rescanned to its end for every word: quadratic in the prompt).
std::size_t dsv4_word_end(std::string_view text, std::size_t begin, std::size_t& limit) {
    if (begin >= limit) {
        const uni::CodepointSpan first = qwen_codepoint_at(text, begin);
        const std::int32_t cp          = first.value;
        if (uni::is_number(cp)) {  // stage 1: up to three digits, and nothing else matches a digit piece
            std::size_t end = begin;
            for (int count = 0; count < 3 && end < text.size(); ++count) {
                const uni::CodepointSpan value = qwen_codepoint_at(text, end);
                if (!uni::is_number(value.value)) { break; }
                end += value.length;
            }
            limit = end;
            return end;
        }
        // The piece stages 1 and 2 leave from `begin`: a CJK run, or the text up to the next digit or CJK char.
        const bool cjk = dsv4_is_cjk(cp);
        limit          = begin;
        while (limit < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, limit);
            if (cjk ? !dsv4_is_cjk(value.value) : (uni::is_number(value.value) || dsv4_is_cjk(value.value))) { break; }
            limit += value.length;
        }
    }
    // Stage 3 within [begin, limit): a match starting here is the word; otherwise the gap up to the next match.
    std::size_t at = begin;
    while (at < limit) {
        const std::size_t matched = dsv4_match_at(text, at, limit);
        if (matched != std::string_view::npos) { return at == begin ? matched : at; }
        at += qwen_codepoint_at(text, at).length;
    }
    return limit;
}

// ---------------------------------------------------------------- Inkling-2 pre-tokenizer
//
// One Split (Isolated) with the word regex kInkling2SplitPattern; its alternatives, in order, at a piece start:
//   1. P? U* L+ C?   2. P? U+ L* C?   3. \p{N}{1,3}   4. ' '? O+ [\r\n/]*   5. \s*[\r\n]+   6. \s+(?!\S)   7. \s+
// with P one code point that is not CR, LF, a letter or a number; U = [Lu Lt Lm Lo M]; L = [Ll Lm Lo M]; C a
// contraction ('s 't 're 've 'm 'll 'd, case-insensitive); O = not whitespace, letter or number. Every code
// point starts some alternative, so there are no gaps. `inkling2_word_end` returns where the piece starting at
// `begin` ends, as a backtracking regex engine would: the first alternative that matches, greedy within it.

bool inkling2_is_upper(std::int32_t cp) noexcept {
    return uni::is_mark(cp) || (uni::is_letter(cp) && !uni::is_lower_letter(cp));
}
bool inkling2_is_lower(std::int32_t cp) noexcept {
    return uni::is_mark(cp) || (uni::is_letter(cp) && !uni::is_upper_or_title_letter(cp));
}
bool inkling2_is_other(std::int32_t cp) noexcept {
    return !regex_space(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
}

template <class Predicate>
std::size_t inkling2_run_end(std::string_view text, std::size_t at, Predicate&& in_class) {
    while (at < text.size()) {
        const uni::CodepointSpan value = qwen_codepoint_at(text, at);
        if (!in_class(value.value)) { break; }
        at += value.length;
    }
    return at;
}

// Alternative 1 from `at` (after the optional prefix): U* L+ C?, or npos.
std::size_t inkling2_lower_word(std::string_view text, std::size_t at) {
    const std::size_t upper_end = inkling2_run_end(text, at, inkling2_is_upper);
    if (upper_end < text.size() && inkling2_is_lower(qwen_codepoint_at(text, upper_end).value)) {
        return regex_contraction_end(text, inkling2_run_end(text, upper_end, inkling2_is_lower));
    }
    // U* gives back code points until L+ can start: the last code point of the run that is also in L.
    std::size_t last_lower = std::string_view::npos;
    for (std::size_t p = at; p < upper_end;) {
        const uni::CodepointSpan value = qwen_codepoint_at(text, p);
        if (inkling2_is_lower(value.value)) { last_lower = p + value.length; }
        p += value.length;
    }
    return last_lower == std::string_view::npos ? last_lower : regex_contraction_end(text, last_lower);
}

// Alternative 2 from `at`: U+ L* C?, or npos.
std::size_t inkling2_upper_word(std::string_view text, std::size_t at) {
    const std::size_t upper_end = inkling2_run_end(text, at, inkling2_is_upper);
    if (upper_end == at) { return std::string_view::npos; }
    return regex_contraction_end(text, inkling2_run_end(text, upper_end, inkling2_is_lower));
}

std::size_t inkling2_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = qwen_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    const bool prefix = !is_newline(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
    for (const auto word : {inkling2_lower_word, inkling2_upper_word}) {
        if (prefix && after_first < text.size()) {
            const std::size_t end = word(text, after_first);
            if (end != std::string_view::npos) { return end; }
        }
        const std::size_t end = word(text, begin);
        if (end != std::string_view::npos) { return end; }
    }
    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        for (int count = 1; count < 3 && end < text.size(); ++count) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!uni::is_number(value.value)) { break; }
            end += value.length;
        }
        return end;
    }
    const bool space_led = cp == ' ' && after_first < text.size() &&
                           inkling2_is_other(qwen_codepoint_at(text, after_first).value);
    if (space_led || inkling2_is_other(cp)) {
        const std::size_t end = inkling2_run_end(text, space_led ? after_first : begin, inkling2_is_other);
        return inkling2_run_end(text, end, [](std::int32_t c) { return is_newline(c) || c == '/'; });
    }
    // Whitespace (alternatives 5 to 7): through the last newline of the run; else the run, less its last code
    // point when a non-space follows and the run is longer than one.
    std::size_t end              = begin;
    std::size_t last_begin       = begin;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count            = 0;
    while (end < text.size()) {
        const uni::CodepointSpan value = qwen_codepoint_at(text, end);
        if (!regex_space(value.value)) { break; }
        last_begin = end;
        end += value.length;
        ++count;
        if (is_newline(value.value)) { last_newline_end = end; }
    }
    if (count == 0) { return after_first; }
    if (last_newline_end != std::string_view::npos) { return last_newline_end; }
    if (end == text.size()) { return end; }
    return count >= 2 ? last_begin : end;
}

// ---------------------------------------------------------------- Tekken pre-tokenizer
//
// kTekkenSplitPattern is Inkling-2's word regex without the contraction suffixes, with another digit rule:
//   1. P? U* L+   2. P? U+ L*   3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))   4. \p{N}{1,2}
//   5. ' '? O+ [\r\n/]*   6. \s*[\r\n]+   7. \s+(?!\S)   8. \s+
// A run of r numbers from a piece start splits from the right in threes: alternative 3 takes the longest k <= 3
// that leaves a multiple of three after it, k = r mod 3 or 3 (some k always exists, so 4 never applies).

// Alternative 1 from `at`: U* L+, or npos.
std::size_t tekken_lower_word(std::string_view text, std::size_t at) {
    const std::size_t upper_end = inkling2_run_end(text, at, inkling2_is_upper);
    if (upper_end < text.size() && inkling2_is_lower(qwen_codepoint_at(text, upper_end).value)) {
        return inkling2_run_end(text, upper_end, inkling2_is_lower);
    }
    // U* gives back code points until L+ can start: the last code point of the run that is also in L.
    std::size_t last_lower = std::string_view::npos;
    for (std::size_t p = at; p < upper_end;) {
        const uni::CodepointSpan value = qwen_codepoint_at(text, p);
        if (inkling2_is_lower(value.value)) { last_lower = p + value.length; }
        p += value.length;
    }
    return last_lower;
}

// Alternative 2 from `at`: U+ L*, or npos.
std::size_t tekken_upper_word(std::string_view text, std::size_t at) {
    const std::size_t upper_end = inkling2_run_end(text, at, inkling2_is_upper);
    if (upper_end == at) { return std::string_view::npos; }
    return inkling2_run_end(text, upper_end, inkling2_is_lower);
}

// `numbers_left`: how many numbers of the run `begin` is in are still to be split, 0 outside a run. Counted once a
// run, since every piece depends on where the run ends.
std::size_t tekken_word_end(std::string_view text, std::size_t begin, std::size_t& numbers_left) {
    const uni::CodepointSpan first = qwen_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    const bool prefix = !is_newline(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
    for (const auto word : {tekken_lower_word, tekken_upper_word}) {
        if (prefix && after_first < text.size()) {
            const std::size_t end = word(text, after_first);
            if (end != std::string_view::npos) { return end; }
        }
        const std::size_t end = word(text, begin);
        if (end != std::string_view::npos) { return end; }
    }
    if (uni::is_number(cp)) {
        if (numbers_left == 0) {
            for (std::size_t end = begin; end < text.size(); ++numbers_left) {
                const uni::CodepointSpan value = qwen_codepoint_at(text, end);
                if (!uni::is_number(value.value)) { break; }
                end += value.length;
            }
        }
        const std::size_t take = numbers_left % 3 == 0 ? 3 : numbers_left % 3;
        numbers_left -= take;
        std::size_t end = begin;
        for (std::size_t i = 0; i < take; ++i) { end += qwen_codepoint_at(text, end).length; }
        return end;
    }
    // Alternatives 5 to 8 are Inkling-2's 4 to 7.
    return inkling2_word_end(text, begin);
}

// Walks a text word by word. Stateful for DeepSeek-V4 (the stage 1/2 piece end, see dsv4_word_end) and Tekken (the
// numbers left in a run); Qwen's splitter looks at one word at a time.
class WordCursor {
public:
    WordCursor(Pipeline pipeline, std::string_view text) : pipeline_(pipeline), text_(text) {}
    // The end of the word starting at `begin`; words must be asked for in order, each starting where the last ended.
    std::size_t next(std::size_t begin) {
        switch (pipeline_) {
        case Pipeline::Dsv4:
            return dsv4_word_end(text_, begin, limit_);
        case Pipeline::Inkling2:
            return inkling2_word_end(text_, begin);
        case Pipeline::Nanbeige:
            // Metaspace with split=false: the whole text is one BPE word.
            return text_.size();
        case Pipeline::Tekken:
            return tekken_word_end(text_, begin, limit_);
        case Pipeline::MiniCPM5:
            return minicpm_word_end(text_, begin);
        case Pipeline::Qwen:
        case Pipeline::Qwen4:
            break;
        }
        return qwen_word_end(text_, begin);
    }

private:
    Pipeline pipeline_;
    std::string_view text_;
    std::size_t limit_ = 0; // DeepSeek-V4's piece end, or Tekken's numbers left
};

// NFC for Qwen; DeepSeek-V4 and Inkling-2 have no normalizer, so their text passes through unchanged.
std::string normalize_text(Pipeline pipeline, std::string_view text) {
    return pipeline == Pipeline::Qwen ? uni::normalize_nfc(text) : std::string(text);
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

// One encode call owns this scratch; words and ordinary-text segments reuse its capacity.
struct BpeScratch {
    std::vector<BpeNode> nodes;
    std::vector<BpeCandidate> candidates;
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

// Runs the BPE merge heap over scratch.nodes (filled by the caller: one entry per initial symbol,
// `end` is the symbol's end byte offset within the piece) and appends the surviving symbols to ids.
// end_base shifts the recorded token ends into the caller's coordinates. Returns false when
// max_tokens is reached.
bool merge_bpe_nodes(const BpeMergeTable& merge_rules, std::size_t end_base, std::vector<int>& ids,
                     std::size_t max_tokens, BpeScratch& scratch,
                     std::vector<std::size_t>* token_ends) {
    auto& nodes = scratch.nodes;
    auto& queue = scratch.candidates;
    queue.clear();
    const auto push_candidate = [&](int left, bool heap_ready) {
        if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
        const int right = nodes[static_cast<std::size_t>(left)].next;
        if (right < 0) { return; }
        const BpeMergeEntry* rule =
            merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                            nodes[static_cast<std::size_t>(right)].symbol));
        if (rule == nullptr) { return; }
        queue.push_back(BpeCandidate{
            .rank             = rule->rank,
            .left             = left,
            .right            = right,
            .result           = rule->result,
            .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
            .right_generation = nodes[static_cast<std::size_t>(right)].generation,
        });
        if (heap_ready) { std::push_heap(queue.begin(), queue.end(), LaterBpeCandidate{}); }
    };
    for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
        push_candidate(static_cast<int>(index), false);
    }
    std::make_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
    while (!queue.empty()) {
        std::pop_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
        const BpeCandidate candidate = queue.back();
        queue.pop_back();
        BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
        BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
        if (!left.live || !right.live || left.next != candidate.right ||
            left.generation != candidate.left_generation ||
            right.generation != candidate.right_generation) {
            continue;
        }
        left.symbol = candidate.result;
        left.end    = right.end;
        ++left.generation;
        left.next  = right.next;
        right.live = false;
        ++right.generation;
        if (left.next >= 0) {
            nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
        }
        push_candidate(left.previous, true);
        push_candidate(candidate.left, true);
    }
    for (int node = nodes.empty() ? -1 : 0; node >= 0;
         node     = nodes[static_cast<std::size_t>(node)].next) {
        ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
        if (token_ends != nullptr) {
            token_ends->push_back(end_base + nodes[static_cast<std::size_t>(node)].end);
        }
        if (ids.size() == max_tokens) { return false; }
    }
    return true;
}

bool append_normalized_bpe_ids(Pipeline pipeline, std::vector<int>& ids, std::string_view normalized,
                               const BpeMergeTable& merge_rules,
                               const std::array<int, 256>& byte_token_ids, std::size_t max_tokens,
                               BpeScratch& scratch, std::vector<std::size_t>* token_ends = nullptr,
                               std::vector<BpeWordEnd>* word_ends = nullptr,
                               const std::unordered_map<std::string, int>* whole_words = nullptr) {
    if (normalized.empty()) { return true; }
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::string mapped;
    if (ids.size() == max_tokens) { return false; }

    WordCursor words(pipeline, normalized);
    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = words.next(begin);
        const std::string_view word(normalized.data() + begin, end - begin);
        // ignore_merges: a word that is itself a vocabulary token is that one token, whatever the merges would make.
        if (whole_words != nullptr) {
            mapped.clear();
            for (const char byte : word) { mapped += byte_encoder[static_cast<unsigned char>(byte)]; }
            const auto found = whole_words->find(mapped);
            if (found != whole_words->end()) {
                ids.push_back(found->second);
                if (token_ends != nullptr) { token_ends->push_back(end); }
                if (ids.size() == max_tokens) { return false; }
                if (word_ends != nullptr) {
                    word_ends->push_back(BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
                }
                begin = end;
                continue;
            }
        }
        auto& nodes = scratch.nodes;
        nodes.clear();
        nodes.reserve(word.size());
        for (std::size_t index = 0; index < word.size(); ++index) {
            const unsigned char byte = static_cast<unsigned char>(word[index]);
            const int symbol         = byte_token_ids[byte];
            if (symbol < 0) {
                throw std::invalid_argument(
                    "Tokenizer::encode produced byte symbol outside vocabulary");
            }
            nodes.push_back(
                BpeNode{.symbol   = symbol,
                        .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                        .next     = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                        .end      = index + 1});
        }

        if (!merge_bpe_nodes(merge_rules, begin, ids, max_tokens, scratch, token_ends)) {
            return false;
        }
        if (word_ends != nullptr) {
            word_ends->push_back(
                BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
        }
        begin = end;
    }
    return true;
}

// ------------------------------------------------- Nanbeige (Metaspace + byte fallback)
//
// The pre-tokenizer replaces spaces with U+2581 and puts one before the start of the input; BPE then
// runs over each run between added tokens as one word, from codepoint-granular initial symbols. A
// codepoint absent from the vocabulary falls back to its UTF-8 bytes, each a fixed <0xXX> entry that
// never merges (no merge rule mentions a byte token).

constexpr std::string_view kNanbeigeMetaspace = "▁";

// Names a byte token (<0x00>..<0xFF>) into `out`, which must hold at least 6 chars.
void format_nanbeige_byte_token(unsigned char byte, char* out) {
    constexpr char kHex[] = "0123456789ABCDEF";
    out[0] = '<';
    out[1] = '0';
    out[2] = 'x';
    out[3] = kHex[(byte >> 4) & 0xf];
    out[4] = kHex[byte & 0xf];
    out[5] = '>';
}

bool parse_nanbeige_byte_token(std::string_view token, unsigned char* byte) {
    if (token.size() != 6 || token[0] != '<' || token[1] != '0' ||
        (token[2] != 'x' && token[2] != 'X') || token[5] != '>') {
        return false;
    }
    unsigned value = 0;
    for (std::size_t i = 3; i < 5; ++i) {
        const char c = token[i];
        value <<= 4;
        if (c >= '0' && c <= '9') {
            value |= static_cast<unsigned>(c - '0');
        } else if (c >= 'A' && c <= 'F') {
            value |= static_cast<unsigned>(c - 'A' + 10);
        } else if (c >= 'a' && c <= 'f') {
            value |= static_cast<unsigned>(c - 'a' + 10);
        } else {
            return false;
        }
    }
    *byte = static_cast<unsigned char>(value);
    return true;
}

std::array<int, 256> load_nanbeige_byte_token_ids(
    const std::unordered_map<std::string, int>& token_to_id) {
    std::array<int, 256> ids;
    ids.fill(-1);
    char name[7] = {'<', '0', 'x', 0, 0, '>', '\0'};
    for (int byte = 0; byte < 256; ++byte) {
        format_nanbeige_byte_token(static_cast<unsigned char>(byte), name);
        const auto token = token_to_id.find(std::string(name, 6));
        if (token != token_to_id.end()) { ids[static_cast<std::size_t>(byte)] = token->second; }
    }
    return ids;
}

// Decodes one vocabulary token to the bytes Tokenizer::decode concatenates: byte tokens become
// their single byte, every other token keeps its text with the word-boundary marker as a space.
std::string nanbeige_decoded_token(std::string_view token) {
    unsigned char byte = 0;
    if (parse_nanbeige_byte_token(token, &byte)) { return std::string(1, static_cast<char>(byte)); }
    std::string bytes(token);
    for (std::size_t at = bytes.find(kNanbeigeMetaspace); at != std::string::npos;
         at = bytes.find(kNanbeigeMetaspace, at + 1)) {
        bytes.replace(at, kNanbeigeMetaspace.size(), " ");
    }
    return bytes;
}

// Metaspace with prepend_scheme first and split false, as the reference library applies it: every
// space becomes the marker, then the piece that starts the whole input gets one in front unless it
// already begins with one (from a space or a literal U+2581). A piece after an added token does not
// start the input, so it gets none: "<|im_start|>user" is the token "user", not the marker and
// "user".
std::string nanbeige_transform(std::string_view text, bool starts_input) {
    std::string transformed;
    transformed.reserve(text.size() + kNanbeigeMetaspace.size());
    if (starts_input && !text.empty() && text.front() != ' ' &&
        !text.starts_with(kNanbeigeMetaspace)) {
        transformed.append(kNanbeigeMetaspace);
    }
    for (const char c : text) {
        if (c == ' ') {
            transformed.append(kNanbeigeMetaspace);
        } else {
            transformed.push_back(c);
        }
    }
    return transformed;
}

// ByteFallback renders undecodable bytes as one replacement character each; the concatenative
// byte assembly in decode can leave invalid sequences behind, so repair them the same way.
std::string replace_invalid_utf8(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t offset = 0; offset < text.size();) {
        if (static_cast<unsigned char>(text[offset]) < 0x80U) {
            out.push_back(text[offset]);
            ++offset;
            continue;
        }
        try {
            const uni::CodepointSpan codepoint =
                uni::utf8_codepoint_at(text, offset, "Tokenizer::decode");
            out.append(text.data() + offset, codepoint.length);
            offset += codepoint.length;
        } catch (const std::invalid_argument&) {
            out.append("�");
            ++offset;
        }
    }
    return out;
}

bool append_nanbeige_bpe_ids(std::vector<int>& ids, std::string_view transformed,
                             const BpeMergeTable& merge_rules,
                             const std::array<int, 256>& byte_token_ids,
                             const std::unordered_map<std::string, int>& token_to_id,
                             std::size_t max_tokens, BpeScratch& scratch,
                             std::vector<std::size_t>* token_ends,
                             std::vector<BpeWordEnd>* word_ends) {
    if (transformed.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }
    auto& nodes = scratch.nodes;
    nodes.clear();
    nodes.reserve(transformed.size());
    for (std::size_t offset = 0; offset < transformed.size();) {
        const uni::CodepointSpan codepoint =
            uni::utf8_codepoint_at(transformed, offset, "Tokenizer::encode input");
        const std::string key(transformed.data() + offset, codepoint.length);
        const auto found = token_to_id.find(key);
        if (found != token_to_id.end()) {
            nodes.push_back(BpeNode{.symbol = found->second,
                                    .previous = nodes.empty() ? -1
                                                              : static_cast<int>(nodes.size() - 1),
                                    .next = -1,
                                    .end = offset + codepoint.length});
        } else {
            for (std::size_t i = 0; i < codepoint.length; ++i) {
                const unsigned char byte = static_cast<unsigned char>(transformed[offset + i]);
                const int symbol = byte_token_ids[byte];
                if (symbol < 0) {
                    throw std::invalid_argument(
                        "Tokenizer::encode produced byte symbol outside vocabulary");
                }
                nodes.push_back(BpeNode{
                    .symbol = symbol,
                    .previous = nodes.empty() ? -1 : static_cast<int>(nodes.size() - 1),
                    .next = -1,
                    .end = offset + i + 1});
            }
        }
        offset += codepoint.length;
    }
    for (std::size_t index = 1; index < nodes.size(); ++index) {
        nodes[index - 1].next = static_cast<int>(index);
    }
    if (!merge_bpe_nodes(merge_rules, 0, ids, max_tokens, scratch, token_ends)) { return false; }
    if (word_ends != nullptr) {
        word_ends->push_back(
            BpeWordEnd{.normalized_offset = transformed.size(), .token_frontier = ids.size()});
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

using WordMap = std::unordered_map<std::string, int>;

bool append_ordinary_text(Pipeline pipeline, BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          const BpeMergeTable& merge_rules,
                          const std::array<int, 256>& byte_token_ids, std::size_t max_tokens,
                          BpeScratch& scratch, const WordMap* whole_words, OrdinaryRunCache* run_cache,
                          const WordMap* vocab_token_to_id = nullptr) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    const auto set_edge_boundaries = [&] {
        const std::size_t token_end = encoded.input_ids.size();
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
    };
    // The text BPE runs over, for the part of this run that starts at byte `begin` of it. Applied to
    // consecutive parts it concatenates to the whole run's, which the boundary mapping below needs.
    const auto to_bpe_text = [&](std::size_t begin, std::size_t count) {
        const std::string_view part = text.substr(begin, count);
        return pipeline == Pipeline::Nanbeige ? nanbeige_transform(part, text_offset + begin == 0)
                                              : normalize_text(pipeline, part);
    };
    // Nanbeige's ids for a run depend on whether it starts the input, which the cache's key (the
    // text) does not say; chat prompts start with a control token, so only that rare run is left out.
    const bool position_dependent = pipeline == Pipeline::Nanbeige && text_offset == 0;
    // A long run with no marker inside: its ids are the cached ones, cut where the encoder would
    // stop (it returns false once the ids reach max_tokens, even on the run's last id).
    const bool cacheable = run_cache != nullptr && !has_internal_boundary && !position_dependent &&
                           text.size() >= OrdinaryRunCache::kMinimumBytes;
    if (cacheable) {
        if (const auto cached = run_cache->find(text)) {
            auto& ids = encoded.input_ids;
            if (ids.size() == max_tokens) { return false; }
            const std::size_t take = std::min(cached->size(), max_tokens - ids.size());
            ids.insert(ids.end(), cached->begin(), cached->begin() + static_cast<std::ptrdiff_t>(take));
            if (ids.size() == max_tokens) { return false; }
            set_edge_boundaries();
            return true;
        }
    }

    const std::string normalized = to_bpe_text(0, text.size());
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
    if (has_internal_boundary) { token_ends.reserve(normalized.size()); }
    if (pipeline == Pipeline::Nanbeige) {
        if (vocab_token_to_id == nullptr) {
            throw std::invalid_argument("Tokenizer::encode needs the vocabulary for Nanbeige");
        }
        if (!append_nanbeige_bpe_ids(encoded.input_ids, normalized, merge_rules, byte_token_ids,
                                     *vocab_token_to_id, max_tokens, scratch,
                                     has_internal_boundary ? &token_ends : nullptr,
                                     has_internal_boundary ? &word_ends : nullptr)) {
            return false;
        }
    } else if (!append_normalized_bpe_ids(pipeline, encoded.input_ids, normalized, merge_rules,
                                          byte_token_ids, max_tokens, scratch,
                                          has_internal_boundary ? &token_ends : nullptr,
                                          has_internal_boundary ? &word_ends : nullptr,
                                          whole_words)) {
        return false;
    }
    const std::size_t token_end = encoded.input_ids.size();
    if (!has_internal_boundary) {
        if (cacheable) {
            run_cache->insert(text, std::span<const int>(encoded.input_ids).subspan(token_base));
        }
        set_edge_boundaries();
        return true;
    }

    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    std::string independently_normalized;
    independently_normalized.reserve(normalized.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t raw_end = boundaries[request].offset - text_offset;
        if (raw_end != raw_begin) {
            independently_normalized += to_bpe_text(raw_begin, raw_end - raw_begin);
            raw_begin = raw_end;
        }
        normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
        independently_normalized += to_bpe_text(raw_begin, text.size() - raw_begin);
    }

    if (independently_normalized != normalized) {
        // A requested marker splits a canonical-composition sequence. The full token stream stays
        // authoritative; conservatively retain only the preceding added-token/ordinary boundary.
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t local = boundary.offset - text_offset;
            if (local == 0 || local == text.size()) {
                const std::size_t frontier = local == 0 ? token_base : token_end;
                encoded.boundaries[boundary.index] =
                    TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
            } else {
                encoded.boundaries[boundary.index] = TokenBoundaryResult{
                    .exact_frontier = std::nullopt, .stable_frontier = token_base};
            }
        }
        return true;
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return true;
}

} // namespace

struct OrdinaryRunCache::Impl {
    struct Entry {
        std::string text;
        std::shared_ptr<const std::vector<int>> ids;
        std::size_t bytes = 0;
    };
    std::size_t capacity_bytes = 0;
    mutable std::mutex mutex;
    // Most recently used first; the index's views point into the entries' own text.
    std::list<Entry> entries;
    std::unordered_map<std::string_view, std::list<Entry>::iterator> index;
    Stats stats;
};

OrdinaryRunCache::OrdinaryRunCache(std::size_t capacity_bytes) : impl_(std::make_unique<Impl>()) {
    impl_->capacity_bytes       = capacity_bytes;
    impl_->stats.capacity_bytes = capacity_bytes;
}

OrdinaryRunCache::~OrdinaryRunCache() = default;

std::shared_ptr<const std::vector<int>> OrdinaryRunCache::find(std::string_view text) {
    const std::lock_guard lock(impl_->mutex);
    const auto found = impl_->index.find(text);
    if (found == impl_->index.end()) {
        ++impl_->stats.misses;
        return nullptr;
    }
    ++impl_->stats.hits;
    impl_->entries.splice(impl_->entries.begin(), impl_->entries, found->second);
    return found->second->ids;
}

void OrdinaryRunCache::insert(std::string_view text, std::span<const int> ids) {
    // The text, the ids and the bookkeeping (list node, index slot, control block).
    const std::size_t bytes = text.size() + ids.size() * sizeof(int) + 128;
    if (bytes > impl_->capacity_bytes) { return; }
    auto built = std::make_shared<const std::vector<int>>(ids.begin(), ids.end());
    const std::lock_guard lock(impl_->mutex);
    if (impl_->index.contains(text)) { return; } // another thread encoded it too
    while (!impl_->entries.empty() && impl_->stats.bytes + bytes > impl_->capacity_bytes) {
        const Impl::Entry& last = impl_->entries.back();
        impl_->stats.bytes -= last.bytes;
        impl_->index.erase(std::string_view(last.text));
        impl_->entries.pop_back();
        ++impl_->stats.evictions;
    }
    impl_->entries.push_front(Impl::Entry{.text = std::string(text), .ids = std::move(built), .bytes = bytes});
    impl_->index.emplace(std::string_view(impl_->entries.front().text), impl_->entries.begin());
    impl_->stats.bytes += bytes;
}

OrdinaryRunCache::Stats OrdinaryRunCache::stats() const {
    const std::lock_guard lock(impl_->mutex);
    Stats out   = impl_->stats;
    out.entries = impl_->entries.size();
    return out;
}

std::vector<std::size_t> pre_tokenize_ends(Pipeline pipeline, std::string_view text) {
    std::vector<std::size_t> ends;
    WordCursor words(pipeline, text);
    for (std::size_t begin = 0; begin < text.size();) {
        begin = words.next(begin);
        ends.push_back(begin);
    }
    return ends;
}

Tokenizer::Tokenizer(TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model = require_object_field(root, "model", tokenizer_label);
    pipeline_ = validate_pipeline(root, model);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    decoded_token_bytes_         = std::move(vocab_metadata.id_to_token);
    vocab_token_to_id_           = std::move(vocab_metadata.token_to_id);
    valid_token_ids_.resize(decoded_token_bytes_.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, decoded_token_bytes_,
                                      vocab_metadata.occupied_ids, vocab_token_to_id_, pipeline_);
    // transformers 5 writes the added tokens to tokenizer.json alone (Muse Glimmer's tokenizer_config.json has no
    // added_tokens_decoder); then tokenizer.json's list is the whole set.
    if (tokenizer_config.contains("added_tokens_decoder") || added_tokens_.empty()) {
        merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, decoded_token_bytes_,
                                   vocab_metadata.occupied_ids, vocab_token_to_id_, added_tokens_, pipeline_);
    }
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const std::string& content = added_tokens_[index].content;
        if (!content.empty()) {
            added_token_candidates_[static_cast<unsigned char>(content.front())].push_back(index);
        }
    }
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    std::vector<bool> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        valid_token_ids_.at(index)   = true;
        added_token_ids.at(index)    = true;
        special_token_ids_.at(index) = token.special;
    }
    if (pipeline_ == Pipeline::Nanbeige) {
        // Metaspace tokens decode to their text with the word-boundary marker as a space; byte
        // tokens decode to their single byte. Added tokens keep their content.
        for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
            if (valid_token_ids_[index] && !added_token_ids[index]) {
                decoded_token_bytes_[index] = nanbeige_decoded_token(decoded_token_bytes_[index]);
            }
        }
        byte_token_ids_ = load_nanbeige_byte_token_ids(vocab_token_to_id_);
    } else {
        for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
            if (valid_token_ids_[index] && !added_token_ids[index]) {
                decoded_token_bytes_[index] =
                    decode_byte_level_token(decoded_token_bytes_[index], static_cast<int>(index));
            }
        }
        byte_token_ids_ = load_byte_token_ids(vocab_token_to_id_);
    }
    bpe_merge_rules_        = load_bpe_merge_rules(model, tokenizer_label, vocab_token_to_id_);
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    BoundaryEncodedText encoded = encode_with_boundaries(text, {}, options);
    return std::move(encoded.input_ids);
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans) const {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        previous_end = span.end;
    }
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    if (options.max_tokens == 0) { return encoded; }

    BpeScratch scratch;
    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const bool complete =
            append_ordinary_text(pipeline_, encoded, text.substr(begin, end - begin), begin,
                                 std::span<const IndexedByteBoundary>(boundaries)
                                     .subspan(boundary_cursor, request_end - boundary_cursor),
                                 bpe_merge_rules_, byte_token_ids_, options.max_tokens, scratch,
                                 whole_word_lookup(pipeline_)
                                     ? &vocab_token_to_id_
                                     : nullptr,
                                 run_cache_.get(),
                                 pipeline_ == Pipeline::Nanbeige ? &vocab_token_to_id_ : nullptr);
        boundary_cursor = request_end;
        return complete;
    };

    if (!options.parse_added_tokens) {
        (void)append_ordinary(0, text.size());
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match_token = nullptr;
        const auto& candidates = added_token_candidates_[static_cast<unsigned char>(text[pos])];
        for (const std::size_t index : candidates) {
            const AddedToken& token = added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }

        const std::size_t token_end       = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        pos            = token_end;
        ordinary_begin = pos;
    }
    (void)append_ordinary(ordinary_begin, text.size());
    return encoded;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    if (pipeline_ == Pipeline::Nanbeige) {
        // The decoder's Strip step removes exactly one leading space and no trailing spaces.
        text = replace_invalid_utf8(text);
        if (!text.empty() && text.front() == ' ') { text.erase(0, 1); }
        return text;
    }
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
        !valid_token_ids_.at(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
               valid_token_ids_.end();
}

std::vector<int> Tokenizer::added_token_ids() const {
    std::vector<int> ids;
    ids.reserve(added_tokens_.size());
    for (const AddedToken& token : added_tokens_) { ids.push_back(token.id); }
    return ids;
}

RelaxedDraftingTokens relaxed_drafting_tokens(const Tokenizer& tokenizer) {
    const std::vector<int> added = tokenizer.added_token_ids();
    const std::vector<std::int32_t> ids(added.begin(), added.end());
    RelaxedDraftingTokens out;
    out.added_token_floor = ops::added_token_floor(ids);
    const auto tag        = [&](std::string_view text) {
        std::vector<int> encoded;
        try {
            encoded = tokenizer.encode(text);
        } catch (const std::exception&) { encoded.clear(); }
        if (encoded.size() != 1 || encoded.front() < out.added_token_floor) {
            throw std::invalid_argument("--relaxed-drafting needs " + std::string(text) +
                                        " to be a single added token of the tokenizer");
        }
        return static_cast<std::int32_t>(encoded.front());
    };
    out.tool_call_open  = tag("<tool_call>");
    out.tool_call_close = tag("</tool_call>");
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
