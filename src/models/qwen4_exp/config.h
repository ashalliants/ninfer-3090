#pragma once

// Adapted from Infernix a3edb450 src/models/qwen4_exp/config.h (Apache-2.0).
// Modified for NInfer-3090: the n-gram table holds GGML IQ4_NL rows (volume version 2) instead of
// FP8; the routed experts' arithmetic is the record format of each layer's bank (no W4A4/W4A16
// flag); no vision, MTP, proposal head or YaRN (later milestones); NInfer's namespace.
//
// Qwen4Exp instance configuration as recorded by the converter (tools/convert/qwen4_exp.py, keys
// of Infernix's parse_config and transformers' Qwen4ExpConfig). The mathematics is fixed by this
// implementation; the config supplies dimensions, the feed-forward kind (routed experts as in
// Qwen3.8-Flash-Next, or one dense SwiGLU per block as in the dense Qwen4 instances), whether a PLE
// injection exists, and the n-gram hash and table geometry when it does.

#include "core/weight.h"
#include "models/qwen4_exp/frontend/ngram_hash.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::qwen4_exp {

enum class MixerKind : std::uint8_t { Attention, Gdn };
enum class GateActivation : std::uint8_t { Sigmoid, Silu };

struct AttentionConfig {
    std::uint32_t heads    = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return heads * head_dim; }
    [[nodiscard]] std::uint32_t key_width() const noexcept { return kv_heads * head_dim; }
};

// Interleaved MRoPE on the first rotary_dim dimensions of a head (half-split rotation).
struct RopeConfig {
    float theta              = 0;
    std::uint32_t rotary_dim = 0;
    std::array<std::uint32_t, 3> mrope_section{};
};

struct GdnConfig {
    std::uint32_t key_heads      = 0;
    std::uint32_t key_head_dim   = 0;
    std::uint32_t value_heads    = 0;
    std::uint32_t value_head_dim = 0;
    std::uint32_t conv_kernel    = 0;
    GateActivation output_gate   = GateActivation::Sigmoid;

    [[nodiscard]] std::uint32_t key_width() const noexcept { return key_heads * key_head_dim; }
    [[nodiscard]] std::uint32_t value_width() const noexcept { return value_heads * value_head_dim; }
    [[nodiscard]] std::uint32_t conv_channels() const noexcept { return 2 * key_width() + value_width(); }
};

struct MoeConfig {
    std::uint32_t experts             = 0;
    std::uint32_t top_k               = 0;
    std::uint32_t intermediate        = 0;
    std::uint32_t shared_intermediate = 0;
};

// One dense SwiGLU per block: down(SiLU(gate x) * up x).
struct DenseFfnConfig {
    std::uint32_t intermediate = 0;
};

struct HyperConnectionConfig {
    std::uint32_t streams = 0; // hc_count
    std::uint32_t rank    = 0; // hc_lowrank
};

struct QsaConfig {
    std::uint32_t index_heads    = 0;
    std::uint32_t index_head_dim = 0;
    std::uint32_t budget         = 0; // tokens of complete blocks a query selects at most
    std::uint32_t compress_ratio = 0; // tokens pooled into one index block
};

// The n-gram table volume written beside the artifact (tools/artifact/ngram_volume.py).
struct NgramTableConfig {
    QType format                 = QType::GGML_IQ4_NL;
    std::uint64_t rows           = 0;
    std::uint32_t row_bytes      = 0;
    std::uint32_t rows_per_block = 0;
    std::uint32_t block_bytes    = 0;
    std::uint32_t header_bytes   = 0;
    std::uint64_t blocks         = 0;
    std::uint64_t file_bytes     = 0;
    std::array<std::uint8_t, 16> volume_id{};
};

// Bytes of one n-gram row of `head_width` values stored as `format`: whole GGML IQ4_NL or Q8_0
// blocks, or BF16 words. 0 for any other format, or a width that is not whole blocks.
[[nodiscard]] std::uint32_t ngram_row_bytes(QType format, std::uint32_t head_width) noexcept;

// The table a version 2 volume header (its first 4 KiB) describes, when the volume holds the rows of
// `bound` (the artifact's table: same row count, same volume id) in a row format the engine decodes,
// which may differ from the artifact's own: a BF16 volume written from the unquantized PLE table
// (tools/convert/ngram_reencode.py) serves an artifact converted with Q8_0 rows. Throws
// std::invalid_argument when the header is not such a volume.
[[nodiscard]] NgramTableConfig ngram_table_from_header(std::span<const std::byte> header,
                                                       const NgramTableConfig& bound, std::uint32_t head_width);

struct PleConfig {
    std::uint32_t layer         = 0; // zero-based decoder layer the injection precedes
    std::uint32_t embed_dim     = 0;
    std::uint32_t conv_kernel   = 0;
    std::uint32_t conv_dilation = 0; // ngram_size
    NgramConfig ngram;
    NgramTableConfig table;

    [[nodiscard]] std::uint32_t heads() const noexcept { return (ngram.ngram_size - 1) * ngram.heads_per_ngram; }
    [[nodiscard]] std::uint32_t head_width() const noexcept { return embed_dim / heads(); }
    // Past positions the dilated convolution reads: (kernel - 1) * dilation.
    [[nodiscard]] std::uint32_t conv_span() const noexcept { return (conv_kernel - 1) * conv_dilation; }
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    std::int32_t eos_token_id             = -1; // the PLE n-gram EOS (-1 when the config has none)
    std::vector<MixerKind> layer_types;
    // Index of each layer among the layers of its kind.
    std::vector<std::uint32_t> compact_layer_indices;
    std::uint32_t attention_layers = 0;
    std::uint32_t gdn_layers       = 0;
    AttentionConfig attention;
    RopeConfig rope;
    GdnConfig gdn;
    // Exactly one of moe and dense is set: every block's feed-forward is of that kind.
    std::optional<MoeConfig> moe;
    std::optional<DenseFfnConfig> dense;
    HyperConnectionConfig hc;
    QsaConfig qsa;
    std::optional<PleConfig> ple; // zero or one PLE injection

    [[nodiscard]] std::uint32_t residual_width() const noexcept { return hc.streams * hidden_size; }
    // The rows of a block's feed-forward input projections (the routed experts' or the dense FFN's).
    [[nodiscard]] std::uint32_t ffn_intermediate() const noexcept {
        return moe ? moe->intermediate : dense->intermediate;
    }
};

// True when a text config names Qwen4Exp (architectures [Qwen4ExpForCausalLM], qwen4_exp_text).
[[nodiscard]] bool is_qwen4_exp_config(const artifact::Directory& directory);

[[nodiscard]] TextConfig parse_config(const artifact::Directory& directory);

// The model's name in messages, and its served name when the artifact states none: Qwen3.8-Flash-Next
// (hidden 2560, routed), otherwise the Qwen4 instance its geometry is (Qwen4-35B-A3B routed,
// Qwen4-27B dense).
[[nodiscard]] std::string model_label(const TextConfig& c);
// The tag on the runtime's log lines: the label in lower case ("qwen3.8-flash-next" for Flash-Next).
[[nodiscard]] std::string log_tag(const TextConfig& c);

} // namespace ninfer::models::qwen4_exp
