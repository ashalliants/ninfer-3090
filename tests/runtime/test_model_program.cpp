// Which implementation serves an artifact (runtime/engine/model_program.h), and the shared option checks that read
// its traits. Recognising a real model needs its artifact; here only files that are none of them.

#include "runtime/engine/model_program.h"

#include "ninfer/types.h"
#include "runtime/engine/model_instance.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::runtime;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

// The refusal normalize_engine_options gives, or "" when it accepts the options.
std::string refusal(EngineOptions options, ModelProgram program) {
    options.artifact_path = "model.ninfer";
    try {
        (void)normalize_engine_options(std::move(options), program);
    } catch (const std::invalid_argument& error) { return error.what(); }
    return {};
}

void unreadable_artifacts_fall_to_qwen3_5() {
    check(identify_model_program("/does/not/exist/model.ninfer") == ModelProgram::Qwen3_5, "a missing path");
    const std::filesystem::path text = std::filesystem::temp_directory_path() / "ninfer_model_program_test.txt";
    {
        std::ofstream file(text);
        file << "not an artifact\n";
    }
    check(identify_model_program(text) == ModelProgram::Qwen3_5, "a file that is not an artifact");
    std::error_code ec;
    std::filesystem::remove(text, ec);
}

void options_follow_the_program() {
    struct Row {
        ModelProgram program;
        const char* name;
        std::uint32_t lanes;
        bool means, capture;
    };
    for (const Row& row : {Row{ModelProgram::Qwen3_5, "Qwen3.5", kMaximumConcurrency, true, true},
                           Row{ModelProgram::Qwen4Exp, "Qwen4Exp", kMaximumConcurrency, false, false},
                           Row{ModelProgram::Inkling2, "Inkling-2", kMaximumInkling2Concurrency, true, false},
                           Row{ModelProgram::Dsv4, "DeepSeek-V4.1", kMaximumDraftingConcurrency, false, false},
                           Row{ModelProgram::NemoChonk, "NemoChonk", kMaximumDraftingConcurrency, false, false},
                           Row{ModelProgram::Nanbeige, "Nanbeige", kMaximumConcurrency, false, false}}) {
        const std::string name = row.name;
        EngineOptions lanes;
        lanes.max_concurrency = row.lanes;
        check(refusal(lanes, row.program).empty(), name + " refused its widest concurrency");
        lanes.max_concurrency = row.lanes + 1;
        check(refusal(lanes, row.program).find("max_concurrency") != std::string::npos, name + " took one lane too many");

        EngineOptions means;
        means.kv_value_means = "means.json";
        check(refusal(means, row.program).empty() == row.means, name + ": --kv-value-means FILE");

        EngineOptions capture;
        capture.purpose                = EnginePurpose::CausalScoring;
        capture.kv_value_means_capture = "out.json";
        check(refusal(capture, row.program).empty() == row.capture, name + ": --write-kv-value-means");

        const ModelTraits& traits = model_traits(row.program);
        check(traits.default_concurrency >= 1 && traits.default_concurrency <= traits.max_concurrency,
              name + ": default lanes out of range");
    }
}

} // namespace

int main() {
    unreadable_artifacts_fall_to_qwen3_5();
    options_follow_the_program();
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
