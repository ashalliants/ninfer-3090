#include "product/speculative_options.h"
#include "options.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

ninfer::cli::Options parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return ninfer::cli::parse_options(static_cast<int>(argv.size()), argv.data());
}

bool rejects(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures      = 0;
    const auto choice = parse({"ninfer", "model.ninfer", "--prompt", "hello", "--choice", "",
                               "--choice", "a|b", "--choice", "你好"});
    {
        const auto off = parse({"ninfer", "model.ninfer", "--prompt", "hello"});
        failures += check(!off.numeric_tripwire, "numeric tripwire must be off by default");
        const auto on = parse({"ninfer", "model.ninfer", "--prompt", "hello", "--numeric-tripwire"});
        failures += check(on.numeric_tripwire && on.numeric_tripwire_limit == 65504.0F,
                          "--numeric-tripwire must enable it with the FP16 maximum as limit");
        const auto limited = parse({"ninfer", "model.ninfer", "--prompt", "hello",
                                    "--numeric-tripwire-limit", "300.5"});
        failures += check(limited.numeric_tripwire && limited.numeric_tripwire_limit == 300.5F,
                          "--numeric-tripwire-limit must set the limit and enable the tripwire");
        const auto infinite = parse({"ninfer", "model.ninfer", "--prompt", "hello",
                                     "--numeric-tripwire-limit", "inf"});
        failures += check(infinite.numeric_tripwire && std::isinf(infinite.numeric_tripwire_limit),
                          "--numeric-tripwire-limit inf must report only NaN and infinity");
        for (const char* bad : {"0", "-1", "nan", "abc", ""}) {
            failures += check(rejects([&] {
                                  (void)parse({"ninfer", "model.ninfer", "--prompt", "hello",
                                               "--numeric-tripwire-limit", bad});
                              }),
                              "a non-positive or non-numeric tripwire limit was accepted");
        }
    }
    failures += check(choice.choices == std::vector<std::string>{"", "a|b", "你好"},
                      "choice flags changed literal text or order");
    failures +=
        check(parse({"ninfer", "model.ninfer", "--prompt", "hello", "--regex", ""}).regex == "",
              "empty regex must be distinct from no regex");
    failures += check(rejects([] {
                          (void)parse({"ninfer", "model.ninfer", "--prompt", "hello", "--regex", "",
                                       "--choice", "yes"});
                      }),
                      "regex and choice were accepted together");
    failures += check(rejects([] {
                          (void)parse({"ninfer", "model.ninfer", "--prompt", "hello", "--regex",
                                       "a", "--json-object"});
                      }),
                      "regex and JSON were accepted together");
    failures += check(
        parse({"ninfer", "model.ninfer", "--prompt", "hello", "--grammar-file", "answer.gbnf"})
                .grammar_path == "answer.gbnf",
        "grammar file argument was lost");
    failures +=
        check(parse({"ninfer", "model.ninfer", "--prompt", "hello", "--json-object"}).json_object,
              "JSON object CLI option lost");
    failures += check(
        parse({"ninfer", "model.ninfer", "--prompt", "hello", "--json-schema-file", "answer.json"})
                .json_schema_path == "answer.json",
        "schema file CLI option lost");
    failures += check(rejects([] {
                          (void)parse({"ninfer", "model.ninfer", "--prompt", "hello",
                                       "--json-object", "--grammar-file", "a.gbnf"});
                      }),
                      "conflicting CLI constraints accepted");
    const ninfer::cli::Options configured =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--thinking-budget", "37"});
    failures += check(configured.thinking_budget == 37,
                      "--thinking-budget did not preserve its positive value");
    failures +=
        check(ninfer::cli::usage_text("ninfer-cli").find("--thinking-budget") != std::string::npos,
              "CLI help omits --thinking-budget");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--thinking-budget", "0"});
                      }),
                      "zero --thinking-budget was accepted");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--thinking-budget", "8", "--no-thinking"});
                      }),
                      "--thinking-budget was accepted with --no-thinking");
    const ninfer::cli::Options with_effort =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--thinking-budget", "8",
               "--reasoning-effort", "medium"});
    failures += check(with_effort.thinking_budget == 8 && with_effort.reasoning_effort,
                      "thinking budget did not coexist with reasoning effort");
    failures += check(configured.reasoning_loop == ninfer::ReasoningLoopAction::Off &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                 "--reasoning-loop", "conclude"})
                                  .reasoning_loop == ninfer::ReasoningLoopAction::Conclude &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                 "--reasoning-loop", "stop"})
                                  .reasoning_loop == ninfer::ReasoningLoopAction::Stop,
                      "--reasoning-loop did not select its action (or was not off by default)");
    failures +=
        check(ninfer::cli::usage_text("ninfer-cli").find("--reasoning-loop") != std::string::npos,
              "CLI help omits --reasoning-loop");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--reasoning-loop", "on"});
                      }),
                      "--reasoning-loop on was accepted");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--reasoning-loop", "stop", "--no-thinking"});
                      }),
                      "--reasoning-loop was accepted with --no-thinking");
    const ninfer::cli::Options dflash_vision =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--vision", "--spec", "dflash",
               "--draft-tokens", "7"});
    failures += check(dflash_vision.enable_vision &&
                          dflash_vision.speculative.backend == ninfer::SpeculativeBackend::DFlash &&
                          dflash_vision.speculative.draft_tokens == 7,
                      "CLI did not preserve the combined DFlash and Vision startup features");
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "none"}).speculative.backend ==
                          ninfer::SpeculativeBackend::None,
                      "CLI --spec none did not parse as no speculation");
    failures += check(ninfer::cli::usage_text("ninfer-cli").find("--spec none") != std::string::npos,
                      "CLI help does not list --spec none");
    for (const char* backend : {"mtp", "dflash", "dflash2"}) {
        const auto implied = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                    backend, "--draft-tokens", "3"});
        failures += check(implied.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                          "CLI --spec did not imply the optimized proposal head");
    }
    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto dflash2 = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                    "dflash2", "--draft-tokens", std::to_string(k)});
        failures += check(dflash2.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                              dflash2.speculative.draft_tokens == k,
                          "CLI did not preserve the DFlash2 draft count");
    }
    for (const auto k : {0U, 16U}) {
        failures +=
            check(rejects([&] {
                      (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                   "dflash2", "--draft-tokens", std::to_string(k)});
                  }),
                  "CLI accepted an unsupported DFlash2 draft count");
    }
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--dense-q8", "all"}).dense_q8 == ninfer::DenseQ8::All &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--dense-q8", "head"}).dense_q8 == ninfer::DenseQ8::Head,
                      "CLI --dense-q8 was not parsed");
    failures += check(!parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--no-split-attention"}).split_attention &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"}).split_attention,
                      "CLI --no-split-attention was not parsed");
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "fp16"}).kv_rings == ninfer::KvRings::FP16 &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "fp32"}).kv_rings == ninfer::KvRings::FP32 &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"}).kv_rings == ninfer::KvRings::Default,
                      "CLI --kv-dtype fp16|fp32 was not parsed");
    {
        // The last --kv-dtype wins, and an explicit bf16 is marked as such (Inkling-2 refuses it).
        const auto bf16    = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "bf16"});
        const auto to_int8 = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "fp32", "--kv-dtype", "int8"});
        const auto to_fp16 = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "int8", "--kv-dtype", "fp16"});
        failures += check(bf16.kv_cache_explicit && bf16.kv_rings == ninfer::KvRings::Default &&
                              !parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"}).kv_cache_explicit &&
                              to_int8.kv_rings == ninfer::KvRings::Default && to_int8.kv_cache == ninfer::KvCacheStorage::Int8Group64 &&
                              to_int8.kv_cache_explicit && to_fp16.kv_rings == ninfer::KvRings::FP16 &&
                              to_fp16.kv_cache == ninfer::KvCacheStorage::BFloat16 && !to_fp16.kv_cache_explicit,
                          "CLI --kv-dtype: the last form does not win, or an explicit bf16 is not marked");
        const auto mixed = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "rk8v4x12,int8x4"});
        std::vector<ninfer::KvCacheStorage> expected(12, ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64);
        expected.insert(expected.end(), 4, ninfer::KvCacheStorage::Int8Group64);
        const auto reset = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "rk8v4x12,int8x4", "--kv-dtype", "int8"});
        failures += check(mixed.kv_cache == ninfer::KvCacheStorage::Int8Group64 && mixed.kv_layers == expected &&
                              mixed.kv_cache_explicit && reset.kv_layers.empty(),
                          "CLI --kv-dtype rk8v4x12,int8x4 did not select the per-layer cache, or a later form kept it");
    }
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--prefill-math", "fp32"}).prefill_math == ninfer::PrefillMath::FP32 &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--prefill-math", "tc"}).prefill_math ==
                              ninfer::PrefillMath::TensorCores &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"}).prefill_math == ninfer::PrefillMath::Default &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--prefill-chunk", "512"}).prefill_chunk_explicit &&
                          !parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"}).prefill_chunk_explicit,
                      "CLI --prefill-math or --prefill-chunk was not parsed");
    failures += check(rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--prefill-math", "fp16"}); }),
                      "CLI accepted an unknown --prefill-math form");
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"}).speculative.dspark_window ==
                              ninfer::SpeculativeOptions::kDSparkWindowAuto &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark", "--dspark-window", "auto"}).speculative.dspark_window ==
                              ninfer::SpeculativeOptions::kDSparkWindowAuto &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark", "--dspark-window", "0"}).speculative.dspark_window == 0 &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark", "--dspark-window", "16384"}).speculative.dspark_window == 16384,
                      "CLI --dspark-window was not parsed");
    failures += check(rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--dspark-window", "x"}); }),
                      "CLI accepted a malformed --dspark-window");
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark", "--dspark-window", "auto"})
                              .speculative.dspark_window_explicit &&
                          !parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark"}).speculative.dspark_window_explicit &&
                          rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--dspark-window", "0"}); }) &&
                          rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--dspark-window", "auto"}); }),
                      "CLI --dspark-window without --spec dspark was accepted, or its presence not marked");
    failures += check(rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--dense-q8", "q4"}); }),
                      "CLI accepted an unknown --dense-q8 form");
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--mxfp8-experts", "on"}).experts_mxfp8 == ninfer::ExpertsMxfp8::On &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--mxfp8-experts", "off"}).experts_mxfp8 == ninfer::ExpertsMxfp8::Off &&
                          parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"}).experts_mxfp8 == ninfer::ExpertsMxfp8::Auto &&
                          rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--mxfp8-experts", "yes"}); }),
                      "CLI --mxfp8-experts was not parsed, or an unknown form accepted");
    // --spec dspark: an omitted --draft-tokens takes the build's default (7 on sm_70, else 3); an explicit one is kept
    // and must be in [1,7].
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark"}).speculative.draft_tokens ==
                          ninfer::product::kDSparkDefaultDraftTokens,
                      "CLI --spec dspark did not take the default draft count");
    {
        const auto d = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark"}).speculative;
        const auto f = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark", "--draft-min-p", "0.2",
                              "--dspark-adaptive", "off"}).speculative;
        failures += check(d.draft_min_p == 0.5F && d.dspark_adaptive && f.draft_min_p == 0.2F && !f.dspark_adaptive,
                          "CLI --draft-min-p and --dspark-adaptive defaults or values");
        failures += check(rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--draft-min-p", "0.2"}); }),
                          "CLI accepted --draft-min-p without --spec dspark");
        // The disabling forms too: given without --spec dspark they are refused, not ignored.
        failures += check(rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--draft-min-p", "0"}); }) &&
                              rejects([&] { (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--dspark-adaptive", "off"}); }),
                          "CLI accepted --draft-min-p 0 or --dspark-adaptive off without --spec dspark");
    }
    for (const auto k : {0U, 8U}) {
        failures += check(rejects([&] {
                              (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dspark",
                                           "--draft-tokens", std::to_string(k)});
                          }),
                          "CLI accepted an unsupported DSpark draft count");
    }
    const ninfer::cli::Options nvfp4 =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == ninfer::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ninfer::cli::Options k8v4 =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == ninfer::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    const ninfer::cli::Options k8i4 =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--kv-dtype", "k8i4"});
    failures += check(k8i4.kv_cache == ninfer::KvCacheStorage::Int8KeyInt4Value,
                      "--kv-dtype k8i4 did not select asymmetric K8I4 KV");
    const std::string help = ninfer::cli::usage_text("ninfer-cli");
    failures +=
        check(help.find("nvfp4") != std::string::npos && help.find("k8v4") != std::string::npos,
              "CLI help omits a production KV storage mode");
    const ninfer::cli::Options route_defaults =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello"});
    failures += check(route_defaults.prefill_cublas == ninfer::kPrefillCublasDefault &&
                          route_defaults.prefill_cublas_projections,
                      "the cuBLAS prefill route does not start at the build's default");
    const ninfer::cli::Options route_off =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--no-prefill-cublas"});
    failures += check(!route_off.prefill_cublas, "--no-prefill-cublas did not turn the route off");
    const ninfer::cli::Options route =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "mtp", "--draft-tokens",
               "3", "--prefill-cublas", "--no-prefill-cublas-projections"});
    failures += check(route.prefill_cublas && !route.prefill_cublas_projections &&
                          route.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
                          route.speculative.draft_tokens == 3,
                      "CLI did not parse the cuBLAS prefill and drafting controls");
    for (const char* flag :
         {"--prefill-cublas", "--no-prefill-cublas", "--no-prefill-cublas-projections"}) {
        failures += check(help.find(flag) != std::string::npos,
                          "CLI help omits an accepted prefill control");
    }
    // The MTP-only context lookup was removed with no alias; n-gram copy drafting replaces it.
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--lookup-ngram", "5"});
                      }) && help.find("--lookup-ngram") == std::string::npos,
                      "CLI still accepts or advertises the removed --lookup-ngram");
    for (const char* window : {"2", "7"}) {
        const auto lookup = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                   "--ngram-draft-tokens", window});
        failures += check(lookup.speculative.backend == ninfer::SpeculativeBackend::None &&
                              lookup.speculative.ngram_draft_tokens == std::stoul(window),
                          "standalone lookup must not select a neural drafter");
    }
    for (const char* window : {"1", "8"}) {
        failures += check(rejects([window] {
                              (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                           "--ngram-draft-tokens", window});
                          }),
                          "invalid standalone lookup width");
    }
    failures += check(route_defaults.speculative.ngram_draft_tokens == 0 &&
                          route_defaults.speculative.ngram_min_match == 12,
                      "n-gram copy drafting is on by default or its minimum match moved");
    const ninfer::cli::Options ngram =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dflash2",
               "--draft-tokens", "7", "--ngram-draft-tokens", "15", "--ngram-min-match", "8"});
    failures += check(ngram.speculative.ngram_draft_tokens == 15 &&
                          ngram.speculative.ngram_min_match == 8,
                      "CLI did not parse the n-gram copy controls");
    for (const char* window : {"7", "16", "31", "63"}) {
        failures += check(rejects([window] {
                              (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                           "--spec", "dflash2", "--draft-tokens", "7",
                                           "--ngram-draft-tokens", window});
                          }),
                          "CLI accepted an n-gram copy window other than 0 or 15");
    }
    // Copies run beside MTP too (Qwen4-35B-A3B; the Qwen3.5 Program refuses them without DFlash2 itself).
    failures += check(!rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                       "mtp", "--draft-tokens", "3", "--ngram-draft-tokens",
                                       "15"});
                      }),
                      "CLI refused n-gram copy drafting beside MTP");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--ngram-draft-tokens", "15"});
                      }),
                      "CLI accepted n-gram copy drafting without a drafter");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--ngram-min-match", "3"});
                      }),
                      "CLI accepted an n-gram minimum match below 4");
    failures += check(help.find("--ngram-draft-tokens") != std::string::npos &&
                          help.find("--ngram-min-match") != std::string::npos,
                      "CLI help omits the n-gram copy controls");
    // Tree verification: auto by default; auto, on and off parse, anything else is refused.
    failures += check(route_defaults.speculative.draft_tree == ninfer::SpeculativeOptions::DraftTree::Auto,
                      "CLI --draft-tree is not auto by default");
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dflash2", "--draft-tokens",
                             "15", "--draft-tree", "off"})
                              .speculative.draft_tree == ninfer::SpeculativeOptions::DraftTree::Off,
                      "CLI did not parse --draft-tree off");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--draft-tree", "1"});
                      }),
                      "CLI accepted a --draft-tree form other than auto, on or off");
    failures += check(help.find("--draft-tree") != std::string::npos, "CLI help omits --draft-tree");
    // Adaptive draft window: off by default, 3 is the only narrow window, and it rides DFlash2 above it.
    failures += check(route_defaults.speculative.adaptive_draft_tokens == 0,
                      "adaptive drafting is on by default");
    const ninfer::cli::Options adaptive =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dflash2",
               "--draft-tokens", "7", "--adaptive-draft-tokens", "3"});
    failures += check(adaptive.speculative.adaptive_draft_tokens == 3,
                      "CLI did not parse the adaptive draft window");
    failures += check(parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec", "dflash2",
                             "--draft-tokens", "15", "--adaptive-draft-tokens", "7"})
                              .speculative.adaptive_draft_tokens == 7,
                      "CLI refused a narrow window of 7 beside --draft-tokens 15");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                       "dflash2", "--draft-tokens", "7", "--adaptive-draft-tokens",
                                       "8"});
                      }) && rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                       "mtp", "--draft-tokens", "3", "--adaptive-draft-tokens",
                                       "3"});
                      }) && rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--spec",
                                       "dflash2", "--draft-tokens", "3", "--adaptive-draft-tokens",
                                       "3"});
                      }) && rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--adaptive-draft-tokens", "3"});
                      }),
                      "CLI accepted adaptive drafting outside DFlash2 above the narrow window");
    failures += check(help.find("--adaptive-draft-tokens") != std::string::npos,
                      "CLI help omits the adaptive draft control");
    const ninfer::cli::Options logging =
        parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--log-level", "debug"});
    failures += check(logging.log_level == ninfer::product::LogLevel::Debug,
                      "CLI log level was not parsed");
    failures += check(help.find("--log-level") != std::string::npos,
                      "CLI help omits the log-level control");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--log-level", "verbose"});
                      }),
                      "CLI accepted an unknown log level");
    failures +=
        check(rejects([] {
                  (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--top-k", "65"});
              }),
              "CLI accepted top_k beyond the executable candidate domain");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--device",
                                       "1", "--devices", "0,1"});
                      }),
                      "--device and --devices were accepted together");
    failures +=
        check(rejects([] {
                  (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello", "--devices",
                               "4294967296"});
              }),
              "--devices silently narrowed an out-of-range id instead of rejecting it");
    const ninfer::cli::Options same_card = parse(
        {"ninfer-cli", "model.ninfer", "--prompt", "hello", "--devices", "0,0"});
    failures += check(same_card.devices.size() == 2 && same_card.devices[0] == 0 &&
                           same_card.devices[1] == 0,
                      "--devices 0,0 was not accepted for single-card split coverage");
    const ninfer::cli::Options three = parse(
        {"ninfer-cli", "model.ninfer", "--prompt", "hello", "--devices", "0,1,2"});
    failures += check(three.devices.size() == 3, "--devices did not accept more than two stages");
    const ninfer::cli::Options staged = parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                               "--devices", "0,0", "--stage-layers", "20,44"});
    failures += check(staged.stage_layers == std::vector<std::uint32_t>({20, 44}),
                      "--stage-layers did not reach the options");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--stage-layers", "20,44"});
                      }),
                      "--stage-layers without a multi-device split was accepted");
    failures += check(rejects([] {
                          (void)parse({"ninfer-cli", "model.ninfer", "--prompt", "hello",
                                       "--devices", "0,0", "--stage-layers", "0,64"});
                      }),
                      "a stage with no layers was accepted");
    return failures == 0 ? 0 : 1;
}
