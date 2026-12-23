#include "runtime/engine/model_program.h"

#include "artifact/reader.h"
#include "models/dsv4/model.h"
#include "models/inkling2/model.h"
#include "models/nanbeige/model.h"
#include "models/nemochonk/model.h"
#include "models/qwen4_exp/model.h"
#include "ninfer/types.h"
#include "runtime/engine/nemochonk_plan.h"

namespace ninfer::runtime {
namespace {

// Qwen3.5-family startup refines its limit (rounds above eight lanes must draft nothing).
constexpr ModelTraits kQwen3_5{
    .max_concurrency     = kMaximumConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = true,
    .graft_checkpoints   = true,
};
// Its plan caps the lanes at eight. A graft is a refusal-steering vector: no KV to install.
constexpr ModelTraits kQwen4Exp{
    .max_concurrency     = kMaximumConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = true,
    .kv_value_means      = false,
    .graft_checkpoints   = false,
};
// A graft is a per-visit ablation (models/inkling2/program/adapters.h): no KV to install.
constexpr ModelTraits kInkling2{
    .max_concurrency     = kMaximumInkling2Concurrency,
    .default_concurrency = 1,
    .takes_video         = false,
    .draft_model         = true,
    .kv_value_means      = true,
    .graft_checkpoints   = false,
};
constexpr ModelTraits kDsv4{
    .max_concurrency     = kMaximumDraftingConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = false,
    .graft_checkpoints   = true,
};
constexpr ModelTraits kNemoChonk{
    .max_concurrency     = kMaximumDraftingConcurrency,
    .default_concurrency = kNemochonkDefaultLanes,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = false,
    .graft_checkpoints   = true,
};
// Its plan refuses more than one lane.
constexpr ModelTraits kNanbeige{
    .max_concurrency     = kMaximumConcurrency,
    .default_concurrency = 1,
    .takes_video         = true,
    .draft_model         = false,
    .kv_value_means      = false,
    .graft_checkpoints   = true,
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

} // namespace ninfer::runtime
