#include "ninfer/engine.h"
#include "ninfer/object_store.h"
#include "product/object_store/s3_object_store.h"
#include "runtime/engine/worker_fault.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif

// The durable context store on the real artifact: a retained conversation survives an Engine
// restart and a crash, and a session evicted from the cache is read back for its next turn, each
// producing exactly the greedy output of a control Engine whose session never left the device.
//
//   restart    shutdown writes the session; a fresh Engine restores it at start-up
//   crash      the idle write lands while the Engine runs; the process then dies without shutdown
//   hydration  two deeper unrelated sessions evict the first from Device and Host; its next turn
//              reads it back from the store instead of prefilling
//   stages     a session written by a two-stage Engine restores on one device, and the reverse
//   recovery   after a worker failure clears the cache, the next turn reads the session back
//   damaged    a store whose chunk was damaged is not trusted
//   foreign    a store written under another speculative configuration is not restored
//
// NINFER_STORE_REAL_SPEC selects the speculative configuration every Engine here runs:
//   mtp (default)  MTP K=3 with the draft head, BF16 KV
//   dflash2        the launchers' DFlash2 profile: K=7 with the draft head, rk4v4 KV, FP16 GDN state
//   dflash2-ngram  the same with n-gram copy drafting (15)
//   dflash         DFlash K=7 with the draft head, for a 35B-A3B artifact (not registered with ctest,
//                  whose NINFER_TEST_ARTIFACT is the 27B)
// Under DFlash2 the stored StateImages carry the draft's local K/V rings. Greedy output alone cannot
// show they came back intact, since verification licenses every token whatever the draft proposed;
// so each continuation must also reproduce the control's speculative rounds and accepted drafts
// exactly, over a longer continuation.
namespace {

namespace fs = std::filesystem;
using Clock  = std::chrono::steady_clock;

constexpr std::string_view kCrashChild = "--crash-child";

enum class Spec { Mtp, DFlash2, DFlash2Ngram, DFlash };

Spec selected_spec() {
    const char* value = std::getenv("NINFER_STORE_REAL_SPEC");
    const std::string_view name = value ? value : "mtp";
    if (name == "mtp") { return Spec::Mtp; }
    if (name == "dflash2") { return Spec::DFlash2; }
    if (name == "dflash2-ngram") { return Spec::DFlash2Ngram; }
    if (name == "dflash") { return Spec::DFlash; }
    throw std::invalid_argument(
        "NINFER_STORE_REAL_SPEC must be mtp, dflash2, dflash2-ngram or dflash");
}

const Spec kSpec = selected_spec();

bool draft_model_spec() { return kSpec != Spec::Mtp; }

ninfer::EngineOptions store_engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path             = artifact;
    options.max_context               = 16384;
    options.kv_capacity               = ninfer::KvCapacityPolicy::explicit_capacity(16384);
    options.prefill_chunk             = 1024;
    options.speculative.backend       = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens  = 3;
    options.speculative.proposal_head = ninfer::ProposalHead::Optimized;
    options.max_concurrency           = 1;
    options.max_pending_requests      = 2;
    options.context_cache.device_state_slots = 2;
    // Room for one deep session (its KV and two StateImages, about 0.85 GB) and not two: later
    // sessions must push the first one out of the Host tier as well.
    options.context_cache.host_capacity_bytes = std::size_t{1280} << 20U;
    if (kSpec == Spec::DFlash) {
        options.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
        options.speculative.draft_tokens = 7;
    } else if (draft_model_spec()) {
        options.speculative.backend      = ninfer::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
        options.kv_cache                 = ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value;
        options.gdn_state_fp16           = true;
        if (kSpec == Spec::DFlash2Ngram) { options.speculative.ngram_draft_tokens = 15; }
        // rk4v4 KV is about a quarter of BF16 and the FP16 GDN state half, while each StateImage
        // gains the draft rings: one deep session is about 0.5 GB here.
        options.context_cache.host_capacity_bytes = std::size_t{768} << 20U;
    }
    return options;
}

// Continuations under a draft model run long enough to compare acceptance.
std::uint32_t continuation_tokens() { return draft_model_spec() ? 512U : 12U; }

ninfer::EngineOptions with_store(ninfer::EngineOptions options, const fs::path& directory,
                                 std::chrono::seconds idle) {
    options.context_store.directory      = directory;
    options.context_store.idle_persist   = idle;
    options.context_store.restore_budget = std::chrono::seconds(120);
    options.context_store.flush_budget   = std::chrono::seconds(120);
    return options;
}

ninfer::PromptInput conversation(const std::vector<std::string>& turns) {
    ninfer::PromptInput input;
    for (std::size_t index = 0; index < turns.size(); ++index) {
        ninfer::ChatMessage message;
        message.role = index % 2 == 0 ? ninfer::ChatRole::User : ninfer::ChatRole::Assistant;
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = turns[index], .media = {}});
        input.messages.push_back(std::move(message));
    }
    input.options.enable_thinking = false;
    // Only the conversation's own recovery points: a public structural prefix would survive the
    // eviction below and serve the continuation in place of the stored session.
    input.context_cache.allow_engine_automatic_shared_prefixes = false;
    return input;
}

ninfer::RequestOptions greedy(std::uint32_t tokens = 12) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = true;
    options.stop.include_model_defaults       = false;
    return options;
}

std::string pump_log(int lines, int variant) {
    std::string log = "Read the following maintenance log and answer the question at the end.";
    for (int line = 0; line < lines; ++line) {
        log += " Entry " + std::to_string(line) + ": the pump on line " +
               std::to_string((line + variant) % 17) + " reported " +
               std::to_string((line * 37 + variant * 11) % 1013) +
               " kPa and the operator noted nothing unusual.";
    }
    return log;
}

const std::vector<std::string> kShortFirst{
    "List three uses for a lathe in a small workshop, one line each."};
constexpr std::string_view kShortQuestion = "Which of those needs the most care with tool speed?";
constexpr std::string_view kDeepQuestion  = "Which line reported the highest pressure?";

std::vector<std::string> next_turn(std::vector<std::string> turns, const std::string& reply,
                                   std::string_view question) {
    turns.push_back(reply);
    turns.emplace_back(question);
    return turns;
}

bool wait_for(const std::function<bool()>& condition, std::chrono::seconds limit) {
    const auto deadline = Clock::now() + limit;
    while (Clock::now() < deadline) {
        if (condition()) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return condition();
}

struct Control {
    std::string reply;
    std::vector<ninfer::TokenId> tokens;
    std::uint32_t reused = 0;
    double first_token_seconds = 0.0;
    ninfer::SpeculativeStats speculative;
};

// A conversation whose session never leaves the device.
Control control_turns(ninfer::Engine& engine, const std::vector<std::string>& first,
                      std::string_view question) {
    Control control;
    control.reply = engine.generate(engine.prepare(conversation(first)), greedy()).content;
    const auto next =
        engine.generate(engine.prepare(conversation(next_turn(first, control.reply, question))),
                        greedy(continuation_tokens()));
    control.tokens              = next.generated_token_ids;
    control.reused              = next.reused_prompt_tokens;
    control.first_token_seconds = next.timings.first_token_seconds;
    control.speculative         = next.speculative;
    return control;
}

int check_continuation(const ninfer::GenerationResult& next, const Control& control,
                       std::string_view label) {
    if (next.reused_prompt_tokens != control.reused || next.reused_prompt_tokens == 0) {
        std::cerr << label << ": the continuation reused " << next.reused_prompt_tokens
                  << " tokens against " << control.reused << " for the warm control\n";
        return 1;
    }
    if (next.generated_token_ids != control.tokens) {
        std::cerr << label << ": output differs from the warm control\n";
        return 1;
    }
    // The draft proposes from the restored rings: the same rounds and accepted drafts as the warm
    // control show they came back exactly (output identity alone would not).
    const auto& got  = next.speculative;
    const auto& want = control.speculative;
    if (got.rounds != want.rounds || got.drafted_tokens != want.drafted_tokens ||
        got.accepted_tokens != want.accepted_tokens ||
        got.ngram_rounds != want.ngram_rounds ||
        got.ngram_drafted_tokens != want.ngram_drafted_tokens ||
        got.ngram_accepted_tokens != want.ngram_accepted_tokens) {
        std::cerr << label << ": speculation differs from the warm control: rounds " << got.rounds
                  << " vs " << want.rounds << ", accepted " << got.accepted_tokens << '/'
                  << got.drafted_tokens << " vs " << want.accepted_tokens << '/'
                  << want.drafted_tokens << ", copy rounds " << got.ngram_rounds << " vs "
                  << want.ngram_rounds << ", copies accepted " << got.ngram_accepted_tokens << '/'
                  << got.ngram_drafted_tokens << " vs " << want.ngram_accepted_tokens << '/'
                  << want.ngram_drafted_tokens << '\n';
        return 1;
    }
    if (draft_model_spec()) {
        std::cout << label << ": " << next.generated_token_ids.size() << " tokens in "
                  << got.rounds << " rounds, accepted " << got.accepted_tokens << '/'
                  << got.drafted_tokens << " (copy rounds " << got.ngram_rounds
                  << ", copies accepted " << got.ngram_accepted_tokens << '/'
                  << got.ngram_drafted_tokens << "), identical to the warm control\n";
    }
    return 0;
}

std::string self_command(const char* program) {
#if defined(_WIN32)
    char path[MAX_PATH * 4] = {};
    const DWORD length      = GetModuleFileNameA(nullptr, path, sizeof(path));
    const std::string executable(path, length);
#else
    char path[4096]    = {};
    const auto length  = readlink("/proc/self/exe", path, sizeof(path) - 1);
    const std::string executable(path, length > 0 ? static_cast<std::size_t>(length) : 0U);
#endif
    std::string command = "\"" + executable + "\"";
    // In a bundle the program name is the first argument; standalone it is the executable.
    if (fs::path(executable).stem() != fs::path(program).stem()) {
        command += std::string(" ") + program;
    }
    return command;
}

// The crash child: one turn, wait for the idle write, then die without shutting down.
int crash_child(const char* artifact, const fs::path& directory) {
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), directory, std::chrono::seconds(1)));
    (void)engine.generate(engine.prepare(conversation(kShortFirst)), greedy());
    if (!wait_for([&] { return engine.runtime_stats().context_store_writes >= 1; },
                  std::chrono::seconds(60))) {
        std::cerr << "crash child: the idle session was not written in the background\n";
        std::_Exit(2);
    }
    std::cout.flush();
    std::_Exit(0);
}

int exercise_restart(const char* artifact, const fs::path& root, const Control& control) {
    const fs::path directory = root / "restart";
    {
        ninfer::Engine engine(
            with_store(store_engine_options(artifact), directory, std::chrono::seconds(0)));
        const auto reply = engine.generate(engine.prepare(conversation(kShortFirst)), greedy());
        if (reply.content != control.reply) {
            std::cerr << "restart: the first turn differs from the control\n";
            return 1;
        }
        const auto stats = engine.runtime_stats();
        if (stats.context_store_writes != 0 || stats.context_store_restored != 0) {
            std::cerr << "restart: the store was written before shutdown with idle writes off\n";
            return 1;
        }
    }
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), directory, std::chrono::seconds(0)));
    const auto stats = engine.runtime_stats();
    if (stats.context_store_restored != 1 || stats.context_store_images != 1) {
        std::cerr << "restart: shutdown did not persist the session or start-up did not restore "
                     "it: restored="
                  << stats.context_store_restored << " images=" << stats.context_store_images
                  << '\n';
        return 1;
    }
    const auto next = engine.generate(
        engine.prepare(conversation(next_turn(kShortFirst, control.reply, kShortQuestion))),
        greedy(continuation_tokens()));
    if (check_continuation(next, control, "restart") != 0) { return 1; }
    std::cout << "restart: restored " << stats.context_store_restored_bytes << " bytes in "
              << stats.context_store_restore_seconds << " s; continuation reused "
              << next.reused_prompt_tokens << " tokens, first token "
              << next.timings.first_token_seconds << " s (warm control "
              << control.first_token_seconds << " s)\n";
    return 0;
}

// The same restart with a deep session: an image of many chunks, restored at start-up and resumed.
int exercise_deep_restart(const char* artifact, const fs::path& root, const Control& control,
                          const std::vector<std::string>& first) {
    const fs::path directory = root / "deep-restart";
    {
        ninfer::Engine engine(
            with_store(store_engine_options(artifact), directory, std::chrono::seconds(0)));
        (void)engine.generate(engine.prepare(conversation(first)), greedy());
    }
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), directory, std::chrono::seconds(0)));
    const auto stats = engine.runtime_stats();
    if (stats.context_store_restored != 1) {
        std::cerr << "deep restart: the session was not restored: restored="
                  << stats.context_store_restored << '\n';
        return 1;
    }
    const auto next = engine.generate(
        engine.prepare(conversation(next_turn(first, control.reply, kDeepQuestion))),
        greedy(continuation_tokens()));
    if (check_continuation(next, control, "deep restart") != 0) { return 1; }
    std::cout << "deep restart: restored " << stats.context_store_restored_bytes << " bytes ("
              << stats.context_store_used_bytes << " on disk) in "
              << stats.context_store_restore_seconds << " s; continuation reused "
              << next.reused_prompt_tokens << " tokens, first token "
              << next.timings.first_token_seconds << " s\n";
    return 0;
}

int exercise_crash(const char* artifact, const char* program, const fs::path& root,
                   const Control& control) {
    const fs::path directory = root / "crash";
    const std::string command =
        self_command(program) + " " + std::string(kCrashChild) + " \"" + directory.string() + "\"";
#if defined(_WIN32)
    const int status = std::system(("\"" + command + "\"").c_str());
#else
    const int status = std::system(command.c_str());
#endif
    if (status != 0) {
        std::cerr << "crash: the child Engine failed (status " << status << ")\n";
        return 1;
    }
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), directory, std::chrono::seconds(0)));
    const auto stats = engine.runtime_stats();
    if (stats.context_store_restored != 1) {
        std::cerr << "crash: the idle write did not survive the crash: restored="
                  << stats.context_store_restored << " images=" << stats.context_store_images
                  << '\n';
        return 1;
    }
    const auto next = engine.generate(
        engine.prepare(conversation(next_turn(kShortFirst, control.reply, kShortQuestion))),
        greedy(continuation_tokens()));
    if (check_continuation(next, control, "crash") != 0) { return 1; }
    std::cout << "crash: restored " << stats.context_store_restored_bytes << " bytes in "
              << stats.context_store_restore_seconds << " s\n";
    return 0;
}

int exercise_hydration(const char* artifact, const fs::path& root, const Control& control,
                       const std::vector<std::string>& first) {
    const fs::path directory = root / "hydration";
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), directory, std::chrono::seconds(1)));
    const auto reply = engine.generate(engine.prepare(conversation(first)), greedy());
    if (reply.content != control.reply) {
        std::cerr << "hydration: the first turn differs from the control\n";
        return 1;
    }
    if (!wait_for([&] { return engine.runtime_stats().context_store_writes >= 1; },
                  std::chrono::seconds(60))) {
        std::cerr << "hydration: the idle session was not written\n";
        return 1;
    }
    // Unrelated sessions as deep as the first, twice what Device and Host hold together, push the
    // oldest (the first) out of both.
    for (int variant = 1; variant <= 4; ++variant) {
        const std::vector<std::string> other{pump_log(300, variant)};
        (void)engine.generate(engine.prepare(conversation(other)), greedy(4));
    }
    const auto before = engine.runtime_stats();
    std::cout << "hydration: store holds " << before.context_store_images << " images, "
              << before.context_store_used_bytes << " bytes; Host "
              << before.host_context_occupied_bytes << " bytes occupied\n";
    const auto next =
        engine.generate(engine.prepare(conversation(next_turn(first, reply.content, kDeepQuestion))),
                        greedy(continuation_tokens()));
    const auto stats = engine.runtime_stats();
    const auto hydrations = stats.context_store_hydrations - before.context_store_hydrations;
    const auto tokens = stats.context_store_hydrated_tokens - before.context_store_hydrated_tokens;
    if (hydrations != 1 || tokens < 4096 || stats.context_store_hydration_failures != 0) {
        std::cerr << "hydration: the continuation did not read the stored session back: "
                     "hydrations="
                  << hydrations << " tokens=" << tokens
                  << " failures=" << stats.context_store_hydration_failures
                  << " reused=" << next.reused_prompt_tokens << '\n';
        return 1;
    }
    if (check_continuation(next, control, "hydration") != 0) { return 1; }
    std::cout << "hydration: read back " << tokens << " tokens in "
              << stats.context_store_hydration_seconds - before.context_store_hydration_seconds
              << " s; first token " << next.timings.first_token_seconds
              << " s (warm control " << control.first_token_seconds << " s, prompt "
              << next.prompt.prompt_tokens << " tokens)\n";
    return 0;
}

// An image does not depend on how the model is split into pipeline stages: a session written by a
// two-stage Engine (both stages on device 0) is restored by a single-device one, and the reverse,
// and each continues exactly as the single-device control. Uncentred, with a control of its own: KV
// value centring runs on one GPU only, and sessions stored with and without it never match. Without
// draft trees too: they also run on one device only, and a chain can part from them at a near-tie.
int exercise_stages(const char* artifact, const fs::path& root) {
    if (kSpec == Spec::DFlash2Ngram) {
        // Copy rounds widen a round past the drafter's width, which pipeline stages do not run.
        std::cout << "stages: skipped (n-gram copy drafting does not run in pipeline stages)\n";
        return 0;
    }
    auto single           = store_engine_options(artifact);
    single.kv_value_means = "off";
    single.speculative.draft_tree = ninfer::SpeculativeOptions::DraftTree::Off;
    auto split            = single;
    split.devices         = {0, 0};
    Control control;
    {
        ninfer::Engine engine(single);
        control = control_turns(engine, kShortFirst, kShortQuestion);
    }
    const struct {
        const char* label;
        const ninfer::EngineOptions* writer;
        const ninfer::EngineOptions* reader;
    } legs[] = {{"stages, split to single", &split, &single},
                {"stages, single to split", &single, &split}};
    int leg_index = 0;
    for (const auto& leg : legs) {
        const fs::path directory = root / ("stages-" + std::to_string(leg_index++));
        {
            ninfer::Engine engine(with_store(*leg.writer, directory, std::chrono::seconds(0)));
            const auto reply =
                engine.generate(engine.prepare(conversation(kShortFirst)), greedy());
            if (reply.content != control.reply) {
                std::cerr << leg.label << ": the first turn differs from the control\n";
                return 1;
            }
        }
        ninfer::Engine engine(with_store(*leg.reader, directory, std::chrono::seconds(0)));
        const auto stats = engine.runtime_stats();
        if (stats.context_store_restored != 1) {
            std::cerr << leg.label << ": the session was not restored: restored="
                      << stats.context_store_restored << '\n';
            return 1;
        }
        const auto next = engine.generate(
            engine.prepare(conversation(next_turn(kShortFirst, control.reply, kShortQuestion))),
            greedy(continuation_tokens()));
        if (check_continuation(next, control, leg.label) != 0) { return 1; }
        std::cout << leg.label << ": restored and continued, reused " << next.reused_prompt_tokens
                  << " tokens\n";
    }
    return 0;
}

// A worker failure clears the cache; the store keeps the session the idle writer persisted, and
// the next turn reads it back and continues exactly as the warm control.
int exercise_recovery(const char* artifact, const fs::path& root, const Control& control,
                      const std::vector<std::string>& first) {
    const fs::path directory = root / "recovery";
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), directory, std::chrono::seconds(1)));
    const auto reply = engine.generate(engine.prepare(conversation(first)), greedy());
    if (reply.content != control.reply) {
        std::cerr << "recovery: the first turn differs from the control\n";
        return 1;
    }
    if (!wait_for([&] { return engine.runtime_stats().context_store_writes >= 1; },
                  std::chrono::seconds(60))) {
        std::cerr << "recovery: the idle session was not written\n";
        return 1;
    }
    ninfer::runtime::arm_worker_failures(1);
    bool failed = false;
    try {
        (void)engine.generate(engine.prepare(conversation({"Say hello."})), greedy(1));
    } catch (const std::exception&) { failed = true; }
    ninfer::runtime::arm_worker_failures(0);
    if (!failed || !wait_for([&] { return engine.runtime_stats().engine_recoveries >= 1; },
                             std::chrono::seconds(30)) ||
        !engine.is_available()) {
        std::cerr << "recovery: the injected failure did not fail its request and recover\n";
        return 1;
    }
    const auto before = engine.runtime_stats();
    const auto next =
        engine.generate(engine.prepare(conversation(next_turn(first, reply.content, kDeepQuestion))),
                        greedy(continuation_tokens()));
    const auto stats      = engine.runtime_stats();
    const auto hydrations = stats.context_store_hydrations - before.context_store_hydrations;
    if (hydrations != 1 || stats.context_store_hydration_failures != 0 ||
        stats.context_store_write_failures != 0) {
        std::cerr << "recovery: the continuation did not read the stored session back: hydrations="
                  << hydrations << " failures=" << stats.context_store_hydration_failures
                  << " write failures=" << stats.context_store_write_failures << '\n';
        return 1;
    }
    if (check_continuation(next, control, "recovery") != 0) { return 1; }
    std::cout << "recovery: recovered, then read the session back ("
              << stats.context_store_hydrated_tokens - before.context_store_hydrated_tokens
              << " tokens) and continued identically\n";
    return 0;
}

// With an S3-compatible bucket (NINFER_TEST_S3_ENDPOINT, NINFER_TEST_S3_BUCKET; credentials from
// AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY): a second Engine with an empty directory downloads
// nothing at start-up, then fetches the session the first uploaded at shutdown when the next turn
// asks for it, and continues exactly as the warm control.
int exercise_bucket(const char* artifact, const fs::path& root, const Control& control) {
    const char* endpoint = std::getenv("NINFER_TEST_S3_ENDPOINT");
    const char* bucket   = std::getenv("NINFER_TEST_S3_BUCKET");
    if (endpoint == nullptr || bucket == nullptr) {
        std::cout << "bucket: skipped (NINFER_TEST_S3_ENDPOINT / NINFER_TEST_S3_BUCKET not set)\n";
        return 0;
    }
    const auto remote = [&] {
        ninfer::product::S3Config config;
        config.endpoint   = endpoint;
        config.bucket     = bucket;
        config.access_key = std::getenv("AWS_ACCESS_KEY_ID") ? std::getenv("AWS_ACCESS_KEY_ID") : "";
        config.secret_key =
            std::getenv("AWS_SECRET_ACCESS_KEY") ? std::getenv("AWS_SECRET_ACCESS_KEY") : "";
        return ninfer::product::make_s3_object_store(std::move(config));
    };
    const std::string prefix =
        "ninfer-real-" +
        std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + "/";
    const auto options = [&](const fs::path& directory) {
        auto out = with_store(store_engine_options(artifact), directory, std::chrono::seconds(0));
        out.context_store.remote        = remote();
        out.context_store.remote_prefix = prefix;
        return out;
    };
    std::uint64_t uploaded = 0;
    {
        ninfer::Engine engine(options(root / "bucket-writer"));
        (void)engine.generate(engine.prepare(conversation(kShortFirst)), greedy());
        uploaded = engine.runtime_stats().context_store_remote_uploads;
    }
    ninfer::Engine engine(options(root / "bucket-reader"));
    const auto started = engine.runtime_stats();
    if (started.context_store_restored != 0 || started.context_store_remote_downloads != 0) {
        std::cerr << "bucket: start-up downloaded from the bucket: restored="
                  << started.context_store_restored
                  << " downloads=" << started.context_store_remote_downloads << '\n';
        return 1;
    }
    // The start-up listing registers the session (a short turn does not wait for a listing).
    if (!wait_for([&] { return engine.runtime_stats().context_store_remote_images >= 1; },
                  std::chrono::seconds(60))) {
        std::cerr << "bucket: the start-up listing did not register the uploaded session\n";
        return 1;
    }
    const auto next = engine.generate(
        engine.prepare(conversation(next_turn(kShortFirst, control.reply, kShortQuestion))),
        greedy(continuation_tokens()));
    const auto stats = engine.runtime_stats();
    if (stats.context_store_hydrations != 1 || stats.context_store_hydration_failures != 0 ||
        stats.context_store_remote_download_bytes == 0) {
        std::cerr << "bucket: the next turn did not fetch the session: hydrations="
                  << stats.context_store_hydrations
                  << " failures=" << stats.context_store_hydration_failures
                  << " downloaded=" << stats.context_store_remote_download_bytes
                  << " download failures=" << stats.context_store_remote_download_failures << '\n';
        return 1;
    }
    if (check_continuation(next, control, "bucket") != 0) { return 1; }
    std::cout << "bucket: fetched " << stats.context_store_remote_download_bytes
              << " bytes for the next turn; writer uploads before shutdown " << uploaded << '\n';
    return 0;
}

// A bucket that holds nothing and takes `delay` to list it, as a slow link does; every other call
// is instant.
class SlowListingBucket final : public ninfer::ObjectStore {
public:
    explicit SlowListingBucket(std::chrono::milliseconds delay) : delay_(delay) {}
    void put(const std::string&, std::span<const std::uint8_t>) override {}
    std::optional<std::vector<std::uint8_t>> get(const std::string&) override { return std::nullopt; }
    bool exists(const std::string&) override { return false; }
    std::vector<ninfer::ObjectInfo> list(const std::string&) override {
        ++lists;
        std::this_thread::sleep_for(delay_);
        return {};
    }
    bool touch(const std::string&) override { return false; }
    void remove(const std::string&) override {}
    std::atomic<int> lists{0};

private:
    std::chrono::milliseconds delay_;
};

// The start-up restore budget is one absolute deadline, fixed before the bucket is listed and shared
// with the restore (#431, anchored in Engine's open_context_store). A listing that takes the whole
// budget therefore leaves the restore none, and a session on local disk stays in the store instead
// of delaying start-up by a second full budget. The control, same store and budget with a prompt
// listing, restores it, so the budget alone is not what stops the restore.
int exercise_startup_deadline(const char* artifact, const fs::path& root, const Control& control) {
    const fs::path directory = root / "startup-deadline";
    {
        ninfer::Engine engine(
            with_store(store_engine_options(artifact), directory, std::chrono::seconds(0)));
        const auto reply = engine.generate(engine.prepare(conversation(kShortFirst)), greedy());
        if (reply.content != control.reply) {
            std::cerr << "startup-deadline: the first turn differs from the control\n";
            return 1;
        }
    }
    constexpr auto kBudget = std::chrono::seconds(3);
    const auto start = [&](std::chrono::milliseconds listing, int& lists,
                           ninfer::RuntimeStats& stats) {
        auto bucket  = std::make_shared<SlowListingBucket>(listing);
        auto options = with_store(store_engine_options(artifact), directory, std::chrono::seconds(0));
        options.context_store.remote        = bucket;
        options.context_store.restore_budget = kBudget;
        const auto begun = std::chrono::steady_clock::now();
        ninfer::Engine engine(std::move(options));
        const auto took = std::chrono::steady_clock::now() - begun;
        stats = engine.runtime_stats();
        lists = bucket->lists.load();
        return took;
    };
    int prompt_lists = 0, slow_lists = 0;
    ninfer::RuntimeStats prompt, slow;
    const auto prompt_start = start(std::chrono::milliseconds(0), prompt_lists, prompt);
    if (prompt.context_store_restored != 1 || prompt_lists < 1) {
        std::cerr << "startup-deadline: with a prompt listing the session was not restored: restored="
                  << prompt.context_store_restored << " listings=" << prompt_lists << '\n';
        return 1;
    }
    // A listing that outlasts the whole budget.
    const auto slow_start = start(kBudget + std::chrono::seconds(1), slow_lists, slow);
    if (slow_lists < 1) {
        std::cerr << "startup-deadline: the bucket was never listed\n";
        return 1;
    }
    if (slow.context_store_restored != 0) {
        std::cerr << "startup-deadline: the restore ran after the listing had used the budget "
                     "(restored=" << slow.context_store_restored
                  << "): refresh and restore are not sharing one deadline\n";
        return 1;
    }
    if (slow.context_store_images != 1) {
        std::cerr << "startup-deadline: the skipped session left the store: images="
                  << slow.context_store_images << '\n';
        return 1;
    }
    // The stalled start-up costs the listing, not a second budget on top of it.
    const auto extra = std::chrono::duration<double>(slow_start - prompt_start).count();
    if (extra > static_cast<double>(kBudget.count()) + 1.0 + 3.0) {
        std::cerr << "startup-deadline: the slow listing delayed start-up by " << extra
                  << " s, more than the listing plus a margin\n";
        return 1;
    }
    std::cout << "startup-deadline: a listing that used the " << kBudget.count()
              << " s budget left the restore none (start-up " << extra
              << " s slower than a prompt listing); the prompt control restored the session\n";
    return 0;
}

// The restart store, opened by an Engine of the other speculative family (MTP for a DFlash2 store
// and the reverse): its sessions hold another draft's state, so none is restored, and start-up
// reports them as written under another configuration.
int exercise_foreign(const char* artifact, const fs::path& root) {
    auto options = store_engine_options(artifact);
    if (draft_model_spec()) {
        options.speculative.backend            = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens       = 3;
        options.speculative.ngram_draft_tokens = 0;
    } else {
        options.speculative.backend      = ninfer::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
    }
    ninfer::Engine engine(with_store(options, root / "restart", std::chrono::seconds(0)));
    const auto stats = engine.runtime_stats();
    if (stats.context_store_restored != 0 || stats.context_store_foreign == 0 ||
        stats.context_store_foreign != stats.context_store_images) {
        std::cerr << "foreign: a store of another speculative configuration was not set aside: "
                     "restored="
                  << stats.context_store_restored << " foreign=" << stats.context_store_foreign
                  << " images=" << stats.context_store_images << '\n';
        return 1;
    }
    std::cout << "foreign: " << stats.context_store_foreign
              << " sessions of the other speculative configuration set aside\n";
    return 0;
}

int exercise_damaged(const char* artifact, const fs::path& root) {
    const fs::path directory = root / "restart";
    // Every chunk: the images of both turns share their prefix chunks, and neither may restore.
    std::size_t damaged = 0;
    for (const auto& item : fs::recursive_directory_iterator(directory / "chunks")) {
        if (!item.is_regular_file()) { continue; }
        std::fstream file(item.path(), std::ios::in | std::ios::out | std::ios::binary);
        char byte = 0;
        file.read(&byte, 1);
        file.seekp(0);
        byte ^= 0x5a;
        file.write(&byte, 1);
        ++damaged;
    }
    if (damaged == 0) {
        std::cerr << "damaged: the store holds no chunks to damage\n";
        return 1;
    }
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), directory, std::chrono::seconds(0)));
    const auto stats = engine.runtime_stats();
    if (stats.context_store_restored != 0 || stats.context_store_corrupt == 0) {
        std::cerr << "damaged: a damaged store was trusted: restored="
                  << stats.context_store_restored << " corrupt=" << stats.context_store_corrupt
                  << '\n';
        return 1;
    }
    return 0;
}

// A conversation is written once per state, whatever the store does to other images:
//   superseding  a second turn of B, whose image replaces B's first, rewrites nothing else
//   space        in a store with room for one session, B evicts A, and A is not written back
//                (which would evict B, and so on)
// Before this held, any removal had every idle conversation written again, one a second, so a
// busy store wrote the same sessions over and over.
int exercise_rewrite(const char* artifact, const fs::path& root) {
    const std::vector<std::string> first_a{"List three uses for a lathe in a small workshop, one line each."};
    const std::vector<std::string> first_b{"List three uses for a drill press in a small workshop, one line each."};
    // Waits for `writes` idle writes, then for six more idle scans, and checks none followed.
    const auto settle = [](ninfer::Engine& engine, std::uint64_t writes,
                           std::string_view label) -> int {
        if (!wait_for([&] { return engine.runtime_stats().context_store_idle_writes >= writes; },
                      std::chrono::seconds(60))) {
            std::cerr << "rewrite " << label << ": " << writes << " idle writes did not happen: "
                      << engine.runtime_stats().context_store_idle_writes << '\n';
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::seconds(6));
        const auto stats = engine.runtime_stats();
        if (stats.context_store_idle_writes != writes) {
            std::cerr << "rewrite " << label << ": " << stats.context_store_idle_writes
                      << " idle writes where " << writes << " were due: an unchanged session was "
                      << "written again\n";
            return 1;
        }
        return 0;
    };
    std::uint64_t session_bytes = 0;
    {
        ninfer::Engine engine(
            with_store(store_engine_options(artifact), root / "rewrite", std::chrono::seconds(1)));
        (void)engine.generate(engine.prepare(conversation(first_a)), greedy());
        if (settle(engine, 1, "superseding") != 0) { return 1; }
        session_bytes = engine.runtime_stats().context_store_used_bytes;
        const auto reply = engine.generate(engine.prepare(conversation(first_b)), greedy());
        if (settle(engine, 2, "superseding") != 0) { return 1; }
        (void)engine.generate(
            engine.prepare(conversation(next_turn(first_b, reply.content, kShortQuestion))),
            greedy());
        if (settle(engine, 3, "superseding") != 0) { return 1; }
        const auto stats = engine.runtime_stats();
        std::cout << "rewrite superseding: 3 idle writes in "
                  << stats.context_store_idle_export_seconds << " s of export, none repeated; "
                  << stats.context_store_images << " images held, " << stats.context_store_evicted
                  << " superseded\n";
        if (stats.context_store_evicted == 0) {
            std::cerr << "rewrite superseding: B's second turn did not supersede its first, so the "
                         "removal this case is about never happened\n";
            return 1;
        }
    }
    {
        auto options = with_store(store_engine_options(artifact), root / "rewrite-space",
                                  std::chrono::seconds(1));
        // Room for one of the two sessions, which are about the same size.
        options.context_store.max_bytes = session_bytes + session_bytes / 2;
        ninfer::Engine engine(std::move(options));
        (void)engine.generate(engine.prepare(conversation(first_a)), greedy());
        if (settle(engine, 1, "space") != 0) { return 1; }
        (void)engine.generate(engine.prepare(conversation(first_b)), greedy());
        if (settle(engine, 2, "space") != 0) { return 1; }
        const auto stats = engine.runtime_stats();
        if (stats.context_store_images != 1 || stats.context_store_evicted == 0) {
            std::cerr << "rewrite space: the store did not keep one session and evict the other: "
                      << "images=" << stats.context_store_images
                      << " evicted=" << stats.context_store_evicted << '\n';
            return 1;
        }
        std::cout << "rewrite space: B evicted A (" << session_bytes << "-byte sessions, "
                  << stats.context_store_used_bytes << " bytes held); A was not written back\n";
    }
    return 0;
}

// A flush (Engine::flush_context_store) writes a conversation idle writes would not, while the
// Engine keeps serving: with idle writes off, a finished turn is unsaved until the flush.
int exercise_flush(const char* artifact, const fs::path& root) {
    ninfer::Engine engine(
        with_store(store_engine_options(artifact), root / "flush", std::chrono::seconds(0)));
    (void)engine.generate(engine.prepare(conversation(kShortFirst)), greedy());
    std::this_thread::sleep_for(std::chrono::seconds(2));
    if (engine.runtime_stats().context_store_writes != 0) {
        std::cerr << "flush: the session was written with idle writes off\n";
        return 1;
    }
    const auto report = engine.flush_context_store(std::chrono::seconds(60));
    const auto stats  = engine.runtime_stats();
    if (report.written != 1 || report.unsaved != 0 || !report.uploaded ||
        stats.context_store_images != 1) {
        std::cerr << "flush: written=" << report.written << " unsaved=" << report.unsaved
                  << " uploaded=" << report.uploaded << " images=" << stats.context_store_images
                  << '\n';
        return 1;
    }
    std::cout << "flush: wrote 1 session in " << report.seconds << " s\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        if (argc == 3 && argv[1] == kCrashChild) { return crash_child(artifact, argv[2]); }
        const fs::path root = fs::temp_directory_path() / "ninfer-context-store-real";
        fs::remove_all(root);
        fs::create_directories(root);
        struct Cleanup {
            fs::path path;
            ~Cleanup() {
                std::error_code ignored;
                fs::remove_all(path, ignored);
            }
        } const cleanup{root};

        const std::vector<std::string> deep_first{pump_log(300, 0)};
        Control short_control, deep_control;
        {
            ninfer::Engine control(store_engine_options(artifact));
            short_control = control_turns(control, kShortFirst, kShortQuestion);
            deep_control  = control_turns(control, deep_first, kDeepQuestion);
            const auto cold = control.generate(
                control.prepare(conversation(next_turn(deep_first, deep_control.reply,
                                                       kDeepQuestion))),
                [] {
                    auto options                         = greedy();
                    options.execution.allow_prefix_reuse = false;
                    return options;
                }());
            std::cout << "control: deep continuation first token " << deep_control.first_token_seconds
                      << " s warm, " << cold.timings.first_token_seconds << " s cold ("
                      << cold.prompt.prompt_tokens << " tokens)\n";
            if (deep_control.reused < 4096) {
                std::cerr << "the deep prompt is too short to exercise a hydration: reused "
                          << deep_control.reused << '\n';
                return 1;
            }
        }
        // NINFER_STORE_REAL_SCENARIO=hydration runs only that scenario (after the controls).
        const char* selected       = std::getenv("NINFER_STORE_REAL_SCENARIO");
        const std::string scenario = selected ? selected : "all";
        if (scenario == "all") {
            if (exercise_restart(artifact, root, short_control) != 0) { return 1; }
            if (exercise_crash(artifact, argv[0], root, short_control) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "deep-restart") {
            if (exercise_deep_restart(artifact, root, deep_control, deep_first) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "hydration") {
            if (exercise_hydration(artifact, root, deep_control, deep_first) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "stages") {
            if (exercise_stages(artifact, root) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "recovery") {
            if (exercise_recovery(artifact, root, deep_control, deep_first) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "bucket") {
            if (exercise_bucket(artifact, root, short_control) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "startup-deadline") {
            if (exercise_startup_deadline(artifact, root, short_control) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "flush") {
            if (exercise_flush(artifact, root) != 0) { return 1; }
        }
        if (scenario == "all" || scenario == "rewrite") {
            if (exercise_rewrite(artifact, root) != 0) { return 1; }
        }
        if (scenario == "all" && exercise_foreign(artifact, root) != 0) { return 1; }
        if (scenario == "all" && exercise_damaged(artifact, root) != 0) { return 1; }
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "context store real test failed: " << error.what() << '\n';
        return 1;
    }
}
