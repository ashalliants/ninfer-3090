#pragma once

// Which model implementation serves an artifact, and what the shared startup code must know about it.
//
// The Engine identifies the artifact once and passes the answer on. A new implementation is one
// ModelProgram value, one row in model_program.cpp and one case in Engine::Impl's constructor.
// Options only one implementation reads are checked against its ModelProgram where they are used, or in its
// own plan; a trait is for an answer several implementations share.

#include "ninfer/types.h"

#include <cstdint>
#include <filesystem>
#include <span>

namespace ninfer::runtime {

enum class ModelProgram : std::uint8_t {
    Qwen3_5, // the Qwen3.5 to 3.8 models and Muse Glimmer
    Qwen4Exp, // Qwen3.8-Flash-Next and the Qwen4 models
    Inkling2,
    Dsv4, // DeepSeek-V4.1-Flash
    NemoChonk,
    Nanbeige,
};

struct ModelTraits {
    // The most requests the shared checks let through; an implementation may refuse fewer with its own reason.
    std::uint32_t max_concurrency;
    // Lanes a front end asks for when its user names none.
    std::uint32_t default_concurrency;
    bool takes_video;
    bool draft_model;      // --draft-model names its DFlash2 drafter
    bool kv_value_means;   // reads a --kv-value-means file
    bool graft_checkpoints; // a direct --graft holds a pinned context-cache checkpoint
    bool suspends;          // --model-suspend
    // The --kv-dtype formats its KV cache can store (check_kv_format). Qwen3.5-family models take them all here; which
    // of them the artifact's head width has is known, and checked, once its config is read.
    std::span<const KvCacheStorage> kv_formats;
};

// Qwen3_5 when the artifact is none of the others or cannot be read: that construction reports why.
[[nodiscard]] ModelProgram identify_model_program(const std::filesystem::path& artifact) noexcept;

[[nodiscard]] const ModelTraits& model_traits(ModelProgram program) noexcept;

// Throws std::invalid_argument, naming the formats to use, when the program cannot store the KV format options ask for.
void check_kv_format(const EngineOptions& options, ModelProgram program);

} // namespace ninfer::runtime
