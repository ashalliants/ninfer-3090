#include "runtime/engine/model_program.h"

#include "artifact/reader.h"
#include "models/dsv4/model.h"
#include "models/inkling2/model.h"
#include "models/nanbeige/model.h"
#include "models/nemochonk/model.h"
#include "models/qwen4_exp/model.h"
#include "ninfer/kv_format.h"
#include "ninfer/types.h"
#include "runtime/engine/nemochonk_plan.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ninfer::runtime {
namespace {

constexpr auto kEveryKvFormat = [] {
    std::array<KvCacheStorage, kKvFormats.size()> out{};
    for (std::size_t i = 0; i < out.size(); ++i) { out[i] = kKvFormats[i].storage; }
    return out;
}();
constexpr std::array kBf16Kv{KvCacheStorage::BFloat16};
// What its attention reads (ops::qsa_attention_reads): Volta's tensor-core routes take INT8 rows only.
#if defined(NINFER_SM70)
constexpr std::array kQwen4Kv{KvCacheStorage::Int8Group64};
#else
constexpr std::array kQwen4Kv{KvCacheStorage::Int8Group64, KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
                              KvCacheStorage::RotatedLloyd4KeyInt4Value};
#endif
// Lossy codings of its global rings, beside the rings' own FP16 and FP32 forms (KvRings).
constexpr std::array kInkling2Kv{KvCacheStorage::Int8Group64, KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
                                 KvCacheStorage::RotatedLloyd4KeyInt4Value};

// Qwen3.5-family startup refines its limit (rounds above eight lanes must draft nothing).
constexpr ModelTraits kQwen3_5{
    .max_concurrency     = kMaximumConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = true,
    .graft_checkpoints   = true,
    .suspends            = true,
    .kv_formats          = kEveryKvFormat,
};
// Its plan caps the lanes at eight. A graft is a refusal-steering vector: no KV to install.
constexpr ModelTraits kQwen4Exp{
    .max_concurrency     = kMaximumConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = true,
    .kv_value_means      = false,
    .graft_checkpoints   = false,
    .suspends            = false,
    .kv_formats          = kQwen4Kv,
};
// A graft is a per-visit ablation (models/inkling2/program/adapters.h): no KV to install.
constexpr ModelTraits kInkling2{
    .max_concurrency     = kMaximumInkling2Concurrency,
    .default_concurrency = 1,
    .takes_video         = false,
    .draft_model         = true,
    .kv_value_means      = true,
    .graft_checkpoints   = false,
    .suspends            = false,
    .kv_formats          = kInkling2Kv,
};
constexpr ModelTraits kDsv4{
    .max_concurrency     = kMaximumDraftingConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = false,
    .graft_checkpoints   = true,
    .suspends            = false,
    .kv_formats          = kBf16Kv,
};
constexpr ModelTraits kNemoChonk{
    .max_concurrency     = kMaximumDraftingConcurrency,
    .default_concurrency = kNemochonkDefaultLanes,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = false,
    .graft_checkpoints   = true,
    .suspends            = false,
    .kv_formats          = kBf16Kv,
};
// Its plan refuses more than one lane.
constexpr ModelTraits kNanbeige{
    .max_concurrency     = kMaximumConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = false,
    .graft_checkpoints   = true,
    .suspends            = false,
    .kv_formats          = kBf16Kv,
};

} // namespace

ModelProgram identify_model_program(const std::filesystem::path& artifact) noexcept {
    try {
        const artifact::Reader reader(artifact);
        if (models::qwen4_exp::is_qwen4_exp(reader)) { return ModelProgram::Qwen4Exp; }
        if (models::inkling2::is_inkling2(reader)) { return ModelProgram::Inkling2; }
        if (models::dsv4::is_dsv4(reader)) { return ModelProgram::Dsv4; }
        if (models::nemochonk::is_nemochonk(reader)) { return ModelProgram::NemoChonk; }
        if (models::nanbeige::is_nanbeige(reader)) { return ModelProgram::Nanbeige; }
    } catch (...) {}
    return ModelProgram::Qwen3_5;
}

const ModelTraits& model_traits(ModelProgram program) noexcept {
    switch (program) {
    case ModelProgram::Qwen4Exp: return kQwen4Exp;
    case ModelProgram::Inkling2: return kInkling2;
    case ModelProgram::Dsv4: return kDsv4;
    case ModelProgram::NemoChonk: return kNemoChonk;
    case ModelProgram::Nanbeige: return kNanbeige;
    case ModelProgram::Qwen3_5: break;
    }
    return kQwen3_5;
}

void check_kv_format(const EngineOptions& options, ModelProgram program) {
    // The models that cannot score say so themselves, which is the more useful answer.
    if (options.purpose == EnginePurpose::CausalScoring && program != ModelProgram::Qwen3_5) { return; }
    const std::span<const KvCacheStorage> formats = model_traits(program).kv_formats;
    const bool stored = std::find(formats.begin(), formats.end(), options.kv_cache) != formats.end();
    // Inkling-2's rings are FP16 or FP32 unless a format was named: only then does kv_cache say anything.
    const bool has_rings = program == ModelProgram::Inkling2;
    const bool rings     = has_rings && options.kv_cache == KvCacheStorage::BFloat16 && !options.kv_cache_explicit;
    if (rings || (stored && (options.kv_rings == KvRings::Default || (has_rings && options.kv_rings == KvRings::FP16)))) { return; }
    std::string asked = kv_format_name(options.kv_cache);
    if (has_rings && options.kv_rings == KvRings::FP32) {
        asked += " with fp32 rings";
    } else if (!has_rings && options.kv_rings != KvRings::Default) {
        asked = options.kv_rings == KvRings::FP32 ? "fp32" : "fp16";
    }
    throw std::invalid_argument(options.artifact_path.filename().string() + ": its KV cache cannot be " + asked + ": use --kv-dtype " +
                                (has_rings ? "fp16 (the default), fp32, or the lossy " : "") + kv_format_names(formats));
}

} // namespace ninfer::runtime
