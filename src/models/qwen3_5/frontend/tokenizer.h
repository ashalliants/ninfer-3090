#pragma once

#include "text/byte_span.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

struct EncodeOptions {
    bool parse_added_tokens = true;
    std::size_t max_tokens  = std::numeric_limits<std::size_t>::max();
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
};

struct BpeMergeRule {
    int rank   = 0;
    int result = -1;
};

struct BpeMergeEntry {
    std::uint64_t key = 0;
    int rank          = 0;
    int result        = -1;
};

// Merge table of the BPE encoder, open addressed with linear probing.
//
// Every adjacent symbol pair of every word is looked up here, and the lookup dominates
// Tokenizer::encode, so the table is stored flat: one power-of-two array of 16-byte entries
// instead of a bucket array plus one heap node per rule. A hit reads a single cache line
// rather than following a pointer chase, and the whole structure is smaller than the
// equivalent std::unordered_map even at a load factor below one half.
//
// The invariant that makes an empty slot recognisable is result < 0. Token ids come from
// parse_token_id, which rejects anything negative, so a stored rule always has result >= 0.
class BpeMergeTable {
public:
    // Sizes the table for rule_count rules. Capacity is the smallest power of two above
    // twice that count, so at least half of the slots stay empty and every probe chain ends.
    void reset(std::size_t rule_count) {
        std::size_t capacity = 1;
        while (capacity < rule_count * 2U) { capacity <<= 1U; }
        slots_.assign(capacity, BpeMergeEntry{});
        mask_ = capacity - 1U;
    }

    // Returns false when the key is already present, which is how the loader detects a
    // duplicate pair in model.merges.
    bool insert(std::uint64_t key, BpeMergeRule rule) {
        std::uint64_t index = mix(key) & mask_;
        while (slots_[index].result >= 0) {
            if (slots_[index].key == key) { return false; }
            index = (index + 1U) & mask_;
        }
        slots_[index] = BpeMergeEntry{.key = key, .rank = rule.rank, .result = rule.result};
        return true;
    }

    [[nodiscard]] const BpeMergeEntry* find(std::uint64_t key) const noexcept {
        std::uint64_t index = mix(key) & mask_;
        while (true) {
            const BpeMergeEntry& entry = slots_[index];
            if (entry.result < 0) { return nullptr; }
            if (entry.key == key) { return &entry; }
            index = (index + 1U) & mask_;
        }
    }

private:
    // splitmix64 finalizer. A key is two token ids packed into one word, so its low bits
    // alone would cluster badly across a power-of-two slot count.
    static std::uint64_t mix(std::uint64_t key) noexcept {
        key += 0x9e3779b97f4a7c15ULL;
        key = (key ^ (key >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27U)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31U);
    }

    // One empty slot by default, so find() on a default-constructed table terminates.
    std::vector<BpeMergeEntry> slots_ = std::vector<BpeMergeEntry>(1);
    std::uint64_t mask_               = 0;
};

struct TokenBoundaryResult {
    // exact_frontier is present when the byte marker is also a boundary in the complete token
    // stream. stable_frontier retains only a normalization- and pre-tokenization-complete prefix.
    std::optional<std::size_t> exact_frontier;
    std::size_t stable_frontier = 0;
};

struct BoundaryEncodedText {
    std::vector<int> input_ids;
    std::vector<TokenBoundaryResult> boundaries;
};

// The text pipeline a tokenizer.json describes. Qwen: NFC, then one Split with the Qwen regex, then byte
// level. Dsv4 (DeepSeek-V4): no normalizer, then three Splits (runs of up to three digits, runs of CJK and
// kana, a word regex) and byte level. Inkling2 (Inkling-2): no normalizer, then one Split with an o200k-style word
// regex (case runs, contractions, digits in threes) and byte level, and BPE with ignore_merges (a word that is a
// vocabulary token is that token); Muse Glimmer 1.5's tokenizer is the same pipeline (plus a BOS post-processor
// its chat template makes redundant), so it loads as Inkling2 too. Qwen4 (Qwen4's tiktoken-derived tokenizer): Qwen's split regex and byte level
// with no normalizer (no NFC), and BPE with ignore_merges, like Inkling2. Tekken (Mistral 5 NemoChonk, from its
// tekken.json): Inkling2's pipeline with Tekken's word regex (no contractions, digits in threes from the right).
// Nanbeige: no normalizer, then a Metaspace pre-tokenizer (spaces become U+2581, plus one at the start of the input)
// and BPE with byte_fallback over the whole text as one word; the TemplateProcessing post-processor is accepted and
// ignored (the chat template owns the role markers). Anything else is refused when the tokenizer is loaded.
// MiniCPM5 isolates numbers in groups of up to three before byte-level BPE.
enum class Pipeline : std::uint8_t { Qwen, Dsv4, Inkling2, Qwen4, Tekken, Nanbeige, MiniCPM5 };

// Whether the BPE looks a whole word up in the vocabulary before merging (tokenizer.json ignore_merges).
[[nodiscard]] constexpr bool whole_word_lookup(Pipeline pipeline) noexcept {
    return pipeline == Pipeline::Inkling2 || pipeline == Pipeline::Qwen4 || pipeline == Pipeline::Tekken;
}

// Where the pipeline's pre-tokenizer ends each piece of `text` (byte offsets, increasing, the last is
// text.size()); the encoder runs BPE inside each piece. NFC is NOT applied first. Public for tests.
[[nodiscard]] std::vector<std::size_t> pre_tokenize_ends(Pipeline pipeline, std::string_view text);

// Token ids of long ordinary-text runs (the text between two added tokens), by their exact bytes,
// least recently used first out. A multi-turn chat re-sends every earlier message, and a request
// with media tokenizes its prompt twice (the vision budget's count, then the final encode), so
// nearly every run of a long agentic prompt was already encoded. The ids are a pure function of the
// bytes for one tokenizer, so a hit is the encoder's output exactly. Thread-safe; bounded by
// `capacity_bytes` of text plus ids.
class OrdinaryRunCache {
public:
    // Runs shorter than this are encoded every time: cheap to encode, and many distinct ones.
    static constexpr std::size_t kMinimumBytes = 256;

    struct Stats {
        std::uint64_t hits        = 0;
        std::uint64_t misses      = 0;
        std::uint64_t evictions   = 0;
        std::size_t entries       = 0;
        std::size_t bytes         = 0;
        std::size_t capacity_bytes = 0;
    };

    explicit OrdinaryRunCache(std::size_t capacity_bytes);
    ~OrdinaryRunCache();
    OrdinaryRunCache(const OrdinaryRunCache&)            = delete;
    OrdinaryRunCache& operator=(const OrdinaryRunCache&) = delete;

    // The run's ids, or null (counted as a miss) when it is not cached.
    [[nodiscard]] std::shared_ptr<const std::vector<int>> find(std::string_view text);
    // A run larger than the whole capacity is not kept.
    void insert(std::string_view text, std::span<const int> ids);
    [[nodiscard]] Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);

    std::vector<int> encode(std::string_view text, EncodeOptions options = {}) const;
    // Literal spans suppress added-token recognition without splitting ordinary NFC/BPE runs.
    BoundaryEncodedText
    encode_with_boundaries(std::string_view text, std::span<const std::size_t> byte_boundaries,
                           EncodeOptions options                         = {},
                           std::span<const text::ByteSpan> literal_spans = {}) const;
    std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(int id) const;
    [[nodiscard]] std::string_view decode_token_bytes(int id,
                                                      bool skip_special_tokens = false) const;

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept {
        return default_stop_token_ids_;
    }

    [[nodiscard]] std::size_t vocab_size() const noexcept { return decoded_token_bytes_.size(); }

    [[nodiscard]] bool is_special_token(int id) const noexcept;
    // Every added token (tokenizer.json added_tokens and added_tokens_decoder), special or not:
    // role markers, tool-call delimiters, thinking tags.
    [[nodiscard]] std::span<const AddedToken> added_tokens() const noexcept { return added_tokens_; }
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    // Every added token's id (special or not: control tokens, think and tool tags), unordered.
    [[nodiscard]] std::vector<int> added_token_ids() const;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;
    [[nodiscard]] Pipeline pipeline() const noexcept { return pipeline_; }
    // The ordinary-run cache every encode consults (shared by copies of this tokenizer).
    [[nodiscard]] OrdinaryRunCache::Stats run_cache_stats() const { return run_cache_->stats(); }

    // The run cache's default bound: about ten 1M-token prompts' worth of distinct text.
    static constexpr std::size_t kDefaultRunCacheBytes = 64ULL << 20;

private:
    std::shared_ptr<OrdinaryRunCache> run_cache_ =
        std::make_shared<OrdinaryRunCache>(kDefaultRunCacheBytes);
    std::vector<std::string> decoded_token_bytes_;
    std::vector<bool> valid_token_ids_;
    std::vector<bool> special_token_ids_;
    std::unordered_map<std::string, int> vocab_token_to_id_;
    BpeMergeTable bpe_merge_rules_;
    std::array<int, 256> byte_token_ids_{};
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<std::size_t>, 256> added_token_candidates_;
    std::vector<int> default_stop_token_ids_;
    Pipeline pipeline_ = Pipeline::Qwen;
};

// The token facts relaxed drafting (--relaxed-drafting) reads, found once at startup: the lowest
// added-token id (every drafted id from it on never relaxes, nor any later draft of the round) and
// the single added tokens that open and close a tool call (a request inside one never relaxes).
// Refuses a tokenizer whose added ids are not one contiguous run or whose tool tags are not single
// added tokens, naming the option.
struct RelaxedDraftingTokens {
    std::int32_t added_token_floor = 0;
    std::int32_t tool_call_open    = -1;
    std::int32_t tool_call_close   = -1;
};

[[nodiscard]] RelaxedDraftingTokens relaxed_drafting_tokens(const Tokenizer& tokenizer);

} // namespace ninfer::models::qwen3_5::frontend
