#pragma once

// Written for NInfer-3090. A DFlash2 drafter (SGLang's DFlash2DraftModel) read from its Hugging Face release
// directory (config.json and model.safetensors): Inkling-2-Mini's (incoai/Inkling-2-Mini-DFlash2,
// docs/maintainer/inkling2-model.md) and Qwen4-35B-A3B's (RadixArk/Qwen4-35B-A3B-Dflash2,
// docs/maintainer/qwen4-exp-model.md). The files are data only: the header is parsed as JSON and the tensors' BF16
// words copied out by their offsets. The drafter borrows the target's embedding and head; dflash2::Program builds its
// device forms from this host copy, which the engine drops once the programs are built.

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::dflash2 {

// What the release is checked against: the target model it drafts for.
struct Target {
    // vocab_size: the embedding and head rows; unpadded_vocab_size: the tokens a draft may be (the rest are padding,
    // though a mask token may sit there: Qwen4's 248077).
    std::uint32_t hidden_size = 0, vocab_size = 0, unpadded_vocab_size = 0;
};

struct Config {
    std::uint32_t layers = 0, hidden_size = 0, intermediate_size = 0, heads = 0, kv_heads = 0, head_dim = 0;
    float rms_norm_eps = 0, rope_theta = 0;
    float final_logit_softcap = 0; // 0: none (the release's null)
    bool causal               = false; // is_causal: block position t attends to block positions 0 .. t only
    std::uint32_t sliding_window = 0, block_size = 0, mask_token_id = 0, conv_group = 0;
    // The release's target_layer_ids, in order. What a tap is depends on the target: Inkling-2's are its text Program's
    // tap_visits (k < visits: the input of visit k; k == visits: the final normed state); Qwen4's are layer outputs,
    // read as the next layer's mixed attention input (docs/maintainer/qwen4-exp-model.md).
    std::vector<std::uint32_t> target_visits;
};

// Checked against the target, and the geometry the kernels take (heads of 128, a two-tap convolution, the selector's
// top 16 of rank 256, a block of 8).
[[nodiscard]] Config parse_config(const std::string& config_json, const Target& target);

class Release {
public:
    // Reads a DFlash2 release: `directory`'s config.json + model.safetensors (every tensor BF16), or a
    // GGUF draft file (`directory` is the .gguf file itself, or a directory holding exactly one .gguf),
    // dequantized host-side to BF16 (NB-024: the official Q4_K_M draft).
    [[nodiscard]] static std::unique_ptr<Release> load(const std::filesystem::path& directory, const Target& target);

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    // The release tensor `name`'s BF16 words (row-major, the shape load() checked).
    [[nodiscard]] std::span<const std::uint16_t> words(const std::string& name) const;
    [[nodiscard]] const std::vector<std::uint64_t>& shape(const std::string& name) const;
    // A short digest of the weights (the safetensors header and size), for the startup log.
    [[nodiscard]] const std::string& source() const noexcept { return source_; }

private:
    [[nodiscard]] static std::unique_ptr<Release> load_gguf_release(const std::filesystem::path& path, const Target& target);
    struct Entry {
        std::vector<std::uint64_t> shape;
        std::size_t offset = 0, count = 0; // safetensors path: byte offset into file_
        std::vector<std::uint16_t> owned;  // GGUF path: dequantized BF16 words (NB-024)
    };
    Config config_;
    std::vector<std::uint8_t> file_;
    std::map<std::string, Entry> tensors_;
    std::string source_;
};

} // namespace ninfer::models::dflash2
