// Written for NInfer-3090.
//
// Batched decode through the public Engine (Inkling2Core::worker_batched, max_concurrency > 1) on the real artifact:
// - requests submitted together (staggered, more than the slots, so some wait) give each the output it gives alone
//   on a one-request Engine: greedy ones token for token, a seeded sampled one too, a thinking budget's close, a
//   stop string and a reasoning-loop guard included;
// - streaming gives the aggregate's text; cancellation ends one request and the others finish;
// - prefix reuse: a repeated long prompt resumes and decodes what it did cold, also after every slot ran other prompts;
// - the runtime stats report the slots as lanes, and the counters add up;
// - sixteen slots (Inkling-2's limit, past the other models' 8) give every request its solo output; seventeen are refused;
// - with max_concurrency 8 at a context that cannot fit 8 times, the Engine fits a smaller context per slot and
//   reports it (options().max_context and the load note);
// - the shared KV pool (--kv-capacity past --max-context): with room for every request, each gives its solo output
//   (the pool's attention is bit-identical to the rings'), prefix reuse resumes from it, and the capacity, pages and
//   gauges are reported; in a pool too small for the requests' growth, the youngest are preempted and recomputed, every
//   request finishes, and those never preempted give their solo output;
// - the reasoning-loop guard fires on a prompt whose reasoning repeats a checklist (greedy, deterministic): conclude
//   injects the 3-token close at a 512-token check and the model answers; stop ends there; a limit that fits the close
//   and one answer token exactly concludes, one token less stops; each, batched at 4 slots, gives its solo tokens,
//   finish reason and loop report.
// Skips without NINFER_TEST_INKLING2_ARTIFACT. NINFER_INKLING2_BATCH_FIT=0 skips the fitting case (a slow startup).

#include "models/inkling2/frontend/tokens.h"
#include "ninfer/engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what.c_str());
        ++g_failures;
    }
}

ninfer::PromptInput user_turn(const std::string& text) {
    ninfer::PromptInput input;
    input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.kind = ninfer::MessagePartKind::Text, .text = text}}});
    return input;
}

ninfer::RequestOptions greedy(std::uint32_t tokens) {
    ninfer::RequestOptions options;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.requested_output_tokens = tokens;
    return options;
}

struct Case {
    std::string prompt;
    ninfer::RequestOptions options;
};

class Collect final : public ninfer::OutputSink {
public:
    void start(ninfer::GenerationStart) override {}
    void progress(ninfer::PromptProgress) override {}
    void timing(ninfer::GenerationTimingObservation) override {}
    void publish(ninfer::OutputDelta d) override { (d.channel == ninfer::OutputChannel::Content ? content : reasoning) += d.text; }
    std::string content, reasoning;
};

std::vector<Case> cases() {
    std::vector<Case> out;
    const char* questions[] = {"Name three primary colours.", "What is 17 times 23? Answer briefly.",
                               "Write a haiku about the sea.", "List the planets of the solar system.",
                               "Explain what a hash map is in two sentences.", "Translate 'good morning' into French and German."};
    for (std::size_t i = 0; i < std::size(questions); ++i) { out.push_back({questions[i], greedy(static_cast<std::uint32_t>(40 + 12 * i))}); }
    // A long prompt (prefix reuse: past one prefill chunk, as reuse is chunk-grained), a seeded sample, a thinking
    // budget and a stop string.
    std::string facts = "Here is a list of facts.";
    for (int i = 0; i < 110; ++i) { facts += " Fact " + std::to_string(i) + ": the number " + std::to_string(i * 7) + " is noted."; }
    out.push_back({facts + " What is fact 3?", greedy(32)});
    auto sampled                           = greedy(48);
    sampled.execution.sampling.temperature = 1.0F;
    sampled.execution.sampling.seed        = 1234;
    out.push_back({"Tell me a short story about a robot.", sampled});
    auto budget                      = greedy(40);
    budget.execution.thinking.budget = 6;
    out.push_back({"Why is the sky blue?", budget});
    auto stop = greedy(64);
    stop.stop.strings.push_back({.text = "colour", .channel = ninfer::OutputChannel::Reasoning});
    out.push_back({"Name three primary colours.", stop});
    // A reasoning-loop guard that never fires: the batched path carries it and gives the solo tokens.
    auto guarded                     = greedy(56);
    guarded.execution.thinking.loop  = ninfer::ReasoningLoopAction::Conclude;
    out.push_back({"Describe a lighthouse at sunset.", guarded});
    return out;
}

ninfer::EngineOptions base_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.max_context   = 4096;
    return options;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_INKLING2_ARTIFACT");
    if (artifact == nullptr) {
        std::printf("SKIP: set NINFER_TEST_INKLING2_ARTIFACT\n");
        return 77;
    }
    try {
        const auto all = cases();
        // Each alone, one request at a time.
        std::vector<ninfer::GenerationResult> alone;
        {
            ninfer::Engine engine(base_options(artifact));
            for (const Case& c : all) {
                auto o                         = c.options;
                o.execution.allow_prefix_reuse = false;
                alone.push_back(engine.generate(engine.prepare(user_turn(c.prompt)), o));
            }
        }
        std::printf("solo runs done\n");
        {
            // Adapters are one Program-wide, per-request selection that batched decode cannot apply per column: a LoRA or
            // a graft with --max-concurrency > 1 is refused before anything loads, naming both options.
            const auto refused = [&](const ninfer::EngineOptions& o) {
                try {
                    ninfer::Engine engine(o);
                } catch (const std::invalid_argument& e) {
                    const std::string what = e.what();
                    return what.find("--lora") != std::string::npos && what.find("--graft") != std::string::npos &&
                           what.find("--max-concurrency 1") != std::string::npos;
                }
                return false;
            };
            auto with_lora = base_options(artifact), with_graft = base_options(artifact);
            with_lora.max_concurrency = with_graft.max_concurrency = 2;
            with_lora.loras.push_back({"l", "missing-adapter"});
            with_graft.grafts.push_back({"g", "missing.safetensors"});
            check(refused(with_lora) && refused(with_graft), "a LoRA or a graft with --max-concurrency 2 is refused");
        }
        {
            auto options            = base_options(artifact);
            options.max_concurrency = 4;
            ninfer::Engine engine(options);
            check(engine.options().max_concurrency == 4 && engine.options().max_context == 4096 &&
                      engine.options().context_cache.device_state_slots == 4U,
                  "four slots of 4096 positions, one snapshot each");
            check(engine.options().kv_capacity.explicit_tokens == 4U * 4096U &&
                      engine.memory_summary().kv_capacity == engine.options().kv_capacity.explicit_tokens,
                  "the shared KV capacity is four rings of 4096");
            // All of them at once (a few milliseconds apart), more than the slots: the rest wait.
            std::vector<ninfer::GenerationHandle> handles;
            const auto t0 = Clock::now();
            for (const Case& c : all) {
                auto o                         = c.options;
                o.execution.allow_prefix_reuse = false;
                handles.push_back(engine.submit(engine.prepare(user_turn(c.prompt)), o, ninfer::OutputConsumerMode::Aggregate, {}));
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            std::size_t tokens = 0;
            for (std::size_t i = 0; i < handles.size(); ++i) {
                const auto r = handles[i].wait(nullptr);
                tokens += r.generated_token_ids.size();
                check(r.generated_token_ids == alone[i].generated_token_ids && r.content == alone[i].content &&
                          r.reasoning == alone[i].reasoning && r.finish_reason == alone[i].finish_reason,
                      "request " + std::to_string(i) + " batched gives its solo output (" + std::to_string(r.generated_token_ids.size()) +
                          " against " + std::to_string(alone[i].generated_token_ids.size()) + " tokens)");
            }
            const double s = std::chrono::duration<double>(Clock::now() - t0).count();
            std::printf("%zu requests at 4 slots: %zu tokens in %.2f s (%.1f tok/s with prefill)\n", all.size(), tokens, s, tokens / s);
            const auto stats = engine.runtime_stats();
            check(stats.lane_count == 4 && stats.running_requests == 0 && stats.decode_row_rounds > stats.decode_rounds,
                  "four lanes, idle after, and decode rounds of several rows");

            // Streaming beside an aggregate request, and one cancelled while the others run.
            Collect sink;
            auto streamed  = engine.submit(engine.prepare(user_turn(all[0].prompt)), all[0].options, ninfer::OutputConsumerMode::Streaming, {});
            auto other     = engine.submit(engine.prepare(user_turn(all[1].prompt)), all[1].options, ninfer::OutputConsumerMode::Aggregate, {});
            std::atomic<bool> cancel{false};
            auto cancelled = std::async(std::launch::async, [&] {
                auto h = engine.submit(engine.prepare(user_turn(all[2].prompt)), greedy(2000), ninfer::OutputConsumerMode::Aggregate, {});
                return h.wait(nullptr, ninfer::CancellationView([&] { return cancel.load(); }));
            });
            const auto rs = streamed.wait(&sink);
            const auto ro = other.wait(nullptr);
            cancel        = true;
            const auto rc = cancelled.get();
            check(rs.generated_token_ids == alone[0].generated_token_ids && sink.content == rs.content && sink.reasoning == rs.reasoning,
                  "streaming batched gives the aggregate's tokens and text");
            check(ro.generated_token_ids == alone[1].generated_token_ids, "a request beside a stream gives its solo output");
            check(rc.finish_reason == ninfer::FinishReason::Cancelled && rc.generated_token_ids.size() < 2000, "cancellation in a batch");

            // Prefix reuse: the long prompt leaves a snapshot in its slot and resumes from it.
            const Case& longest = all[6];
            const auto cold     = engine.generate(engine.prepare(user_turn(longest.prompt)), longest.options);
            const auto again    = engine.generate(engine.prepare(user_turn(longest.prompt)), longest.options);
            check(again.reused_prompt_tokens > 0 && again.reused_prompt_tokens % 256 == 0 && again.generated_token_ids == alone[6].generated_token_ids &&
                      cold.generated_token_ids == alone[6].generated_token_ids,
                  "a repeated prompt resumes from its slot's snapshot (" + std::to_string(again.reused_prompt_tokens) + " reused) and decodes the same");
            // Issue #666: every slot runs other prompts meanwhile (overwriting the rows), and the prompt still resumes,
            // in whichever slot it gets, from the host pool, decoding the same.
            std::vector<ninfer::GenerationHandle> between;
            for (std::size_t i = 0; i < 4; ++i) {
                auto o                         = all[i].options;
                o.execution.allow_prefix_reuse = false;
                between.push_back(engine.submit(engine.prepare(user_turn(all[i].prompt)), o, ninfer::OutputConsumerMode::Aggregate, {}));
            }
            for (auto& h : between) { (void)h.wait(nullptr); }
            const auto after = engine.generate(engine.prepare(user_turn(longest.prompt)), longest.options);
            check(after.reused_prompt_tokens == again.reused_prompt_tokens && after.generated_token_ids == alone[6].generated_token_ids,
                  "after every slot ran other prompts the prompt still resumes (" + std::to_string(after.reused_prompt_tokens) +
                      " reused) and decodes the same");
        }
        {
            // The shared KV pool with room for every request: 192 pages of 64 positions, under four rings of 4096.
            auto options            = base_options(artifact);
            options.max_concurrency = 4;
            options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(3U * 4096U);
            ninfer::Engine engine(options);
            const auto memory = engine.memory_summary();
            check(engine.options().max_context == 4096 && engine.options().kv_capacity.explicit_tokens == 3U * 4096U &&
                      memory.kv_capacity == 3U * 4096U && memory.kv_capacity_page_groups == 192U,
                  "the pool holds 12,288 positions in 192 pages, and each request may still take 4096");
            std::vector<ninfer::GenerationHandle> handles;
            for (const Case& c : all) {
                auto o                         = c.options;
                o.execution.allow_prefix_reuse = false;
                handles.push_back(engine.submit(engine.prepare(user_turn(c.prompt)), o, ninfer::OutputConsumerMode::Aggregate, {}));
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            for (std::size_t i = 0; i < handles.size(); ++i) {
                const auto r = handles[i].wait(nullptr);
                check(r.generated_token_ids == alone[i].generated_token_ids && r.content == alone[i].content &&
                          r.reasoning == alone[i].reasoning && r.finish_reason == alone[i].finish_reason,
                      "pool: request " + std::to_string(i) + " gives its solo output");
            }
            const Case& longest = all[6];
            const auto cold     = engine.generate(engine.prepare(user_turn(longest.prompt)), longest.options);
            const auto again    = engine.generate(engine.prepare(user_turn(longest.prompt)), longest.options);
            check(again.reused_prompt_tokens > 0 && again.generated_token_ids == alone[6].generated_token_ids &&
                      cold.generated_token_ids == alone[6].generated_token_ids,
                  "pool: a repeated prompt resumes (" + std::to_string(again.reused_prompt_tokens) + " reused) and decodes the same");
            std::vector<ninfer::GenerationHandle> between;
            for (std::size_t i = 0; i < 4; ++i) {
                auto o                         = all[i].options;
                o.execution.allow_prefix_reuse = false;
                between.push_back(engine.submit(engine.prepare(user_turn(all[i].prompt)), o, ninfer::OutputConsumerMode::Aggregate, {}));
            }
            for (auto& h : between) { (void)h.wait(nullptr); }
            const auto after = engine.generate(engine.prepare(user_turn(longest.prompt)), longest.options);
            check(after.reused_prompt_tokens == again.reused_prompt_tokens && after.generated_token_ids == alone[6].generated_token_ids,
                  "pool: after the slots ran other prompts the prompt still resumes and decodes the same");
            const auto stats = engine.runtime_stats();
            check(stats.preemptions == 0 && stats.running_requests == 0 && stats.device_main_kv_occupied_pages > 0 &&
                      stats.device_main_kv_occupied_pages <= 192U,
                  "pool: no preemption, and the finished requests' pages are kept as their slots' caches (" +
                      std::to_string(stats.device_main_kv_occupied_pages) + " pages)");
        }
        {
            // A pool too small for the requests' growth: four prompts of about 400 positions that each write 320 tokens
            // (about 12 pages a request at the end, 48 in all) in 33 pages. All four are admitted (their prompts fit), so
            // the youngest are preempted as they grow and come back to prefill their prompt and output again.
            std::string facts = "Some facts.";
            for (int i = 0; i < 25; ++i) { facts += " Fact " + std::to_string(i) + ": the number " + std::to_string(i * 7) + " is noted."; }
            std::vector<Case> long_cases;
            for (const char* ask : {"Count from 1 to 400, one number per line.", "List the numbers from 500 to 900, one per line.",
                                    "Write the alphabet forwards and backwards twenty times.", "Count down from 300 to 1, one number per line."}) {
                long_cases.push_back({facts + " " + ask, greedy(320)});
            }
            std::vector<ninfer::GenerationResult> solo;
            {
                ninfer::Engine engine(base_options(artifact));
                for (const Case& c : long_cases) {
                    auto o                         = c.options;
                    o.execution.allow_prefix_reuse = false;
                    solo.push_back(engine.generate(engine.prepare(user_turn(c.prompt)), o));
                }
            }
            auto options            = base_options(artifact);
            options.max_context     = 2048;
            options.max_concurrency = 4;
            options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(33U * 64U);
            ninfer::Engine engine(options);
            std::vector<ninfer::GenerationHandle> handles;
            for (const Case& c : long_cases) {
                auto o                         = c.options;
                o.execution.allow_prefix_reuse = false;
                handles.push_back(engine.submit(engine.prepare(user_turn(c.prompt)), o, ninfer::OutputConsumerMode::Aggregate, {}));
            }
            std::size_t preempted = 0, preempted_same = 0;
            for (std::size_t i = 0; i < handles.size(); ++i) {
                const auto r = handles[i].wait(nullptr);
                check(!r.generated_token_ids.empty() && (r.finish_reason == ninfer::FinishReason::OutputLimit || r.finish_reason == ninfer::FinishReason::StopToken),
                      "pressure: request " + std::to_string(i) + " finishes");
                if (r.scheduling.preemptions == 0) {
                    check(r.generated_token_ids == solo[i].generated_token_ids, "pressure: request " + std::to_string(i) + ", never preempted, gives its solo output");
                } else {
                    ++preempted;
                    check(r.scheduling.replay_restores == r.scheduling.preemptions, "pressure: every preemption of request " + std::to_string(i) + " was restored");
                    // The replayed output's KV comes from the prefill route this time, so its later tokens may differ.
                    preempted_same += r.generated_token_ids == solo[i].generated_token_ids ? 1 : 0;
                }
            }
            const auto stats = engine.runtime_stats();
            check(stats.preemptions > 0 && preempted > 0 && stats.replay_restores == stats.preemptions && stats.replayed_tokens > 0 &&
                      stats.running_requests == 0,
                  "pressure: the pool preempted and restored requests (" + std::to_string(stats.preemptions) + " preemptions)");
            std::printf("pool pressure: %llu preemptions, %llu tokens recomputed, %zu of %zu preempted requests gave their solo output\n",
                        static_cast<unsigned long long>(stats.preemptions), static_cast<unsigned long long>(stats.replayed_tokens), preempted_same,
                        preempted);
        }
        {
            // The widest batch Inkling-2 takes (ninfer::kMaximumInkling2Concurrency, past the 8 of the other models'
            // routes): every case at once, twice over, each with its solo output, and the stats report every lane.
            auto options            = base_options(artifact);
            options.max_concurrency = ninfer::kMaximumInkling2Concurrency;
            ninfer::Engine engine(options);
            check(engine.options().max_concurrency == ninfer::kMaximumInkling2Concurrency, "sixteen slots");
            std::vector<ninfer::GenerationHandle> handles;
            for (int round = 0; round < 2; ++round) {
                for (const Case& c : all) {
                    auto o                         = c.options;
                    o.execution.allow_prefix_reuse = false;
                    handles.push_back(engine.submit(engine.prepare(user_turn(c.prompt)), o, ninfer::OutputConsumerMode::Aggregate, {}));
                }
            }
            for (std::size_t i = 0; i < handles.size(); ++i) {
                const auto r     = handles[i].wait(nullptr);
                const auto& want = alone[i % all.size()];
                check(r.generated_token_ids == want.generated_token_ids && r.content == want.content && r.finish_reason == want.finish_reason,
                      "request " + std::to_string(i) + " at 16 slots gives its solo output");
            }
            const auto stats = engine.runtime_stats();
            check(stats.lane_count == ninfer::kMaximumInkling2Concurrency && stats.running_requests == 0, "sixteen lanes reported, idle after");
            auto past            = base_options(artifact);
            past.max_concurrency = ninfer::kMaximumInkling2Concurrency + 1;
            bool refused         = false;
            try {
                ninfer::Engine too_wide(past);
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "seventeen slots are refused");
            // A step of 16 columns needs a prefill chunk of 16: a context or --prefill-chunk under that is refused.
            for (const bool by_chunk : {false, true}) {
                auto small            = base_options(artifact);
                small.max_concurrency = ninfer::kMaximumInkling2Concurrency;
                if (by_chunk) {
                    small.prefill_chunk_auto = false;
                    small.prefill_chunk      = 8;
                } else {
                    small.max_context = 12;
                }
                bool small_refused = false;
                try {
                    ninfer::Engine too_small(small);
                } catch (const std::invalid_argument& e) { small_refused = std::string(e.what()).find("--max-concurrency 16") != std::string::npos; }
                check(small_refused, by_chunk ? "16 slots with --prefill-chunk 8 are refused" : "16 slots at a context of 12 are refused");
            }
            std::printf("16 slots: %zu requests each gave its solo output\n", handles.size());
        }
        if (std::getenv("NINFER_INKLING2_BATCH_FIT") == nullptr || std::string(std::getenv("NINFER_INKLING2_BATCH_FIT")) != "0") {
            // A context floor under which the fit refuses to start: one step under 262144 does not fit 8 times.
            {
                auto options              = base_options(artifact);
                options.max_context       = 262144;
                options.kv_capacity       = ninfer::KvCapacityPolicy::explicit_capacity(262144);
                options.max_concurrency   = 8;
                options.fit_context_floor = 262144 - 256;
                bool refused              = false;
                try {
                    ninfer::Engine engine(options);
                } catch (const std::exception& e) { refused = std::string(e.what()).find("floor") != std::string::npos; }
                check(refused, "8 slots refuse a context floor that does not fit");
            }
            auto options              = base_options(artifact);
            options.max_context       = 262144;
            options.kv_capacity       = ninfer::KvCapacityPolicy::explicit_capacity(262144);
            options.max_concurrency   = 8;
            options.fit_context_floor = 4096;
            ninfer::Engine engine(options);
            const auto fitted = engine.options().max_context;
            std::string notes;
            for (const auto& n : engine.load_summary().notes) { notes += n + "\n"; }
            std::printf("8 slots asked 262144: %u positions each\n%s", fitted, notes.c_str());
            check(fitted < 262144 && fitted >= 4096 && fitted % 256 == 0 && notes.find("fitted") != std::string::npos,
                  "8 slots fit a smaller context each and report it");
            check(engine.options().kv_capacity.explicit_tokens == 8U * fitted && engine.memory_summary().kv_capacity == 8U * fitted,
                  "the fitted shared KV capacity is eight rings of the fitted context");
            const auto r = engine.generate(engine.prepare(user_turn(all[0].prompt)), all[0].options);
            check(r.generated_token_ids == alone[0].generated_token_ids, "the fitted Engine decodes the solo output");
        }
        if (std::getenv("NINFER_INKLING2_BATCH_FIT") == nullptr || std::string(std::getenv("NINFER_INKLING2_BATCH_FIT")) != "0") {
            // One slot with --fit-context, DSpark (its whole-context window), the vision tower resident and BF16 experts
            // (--mxfp8-experts off): the full 262,144 does not fit on a 24 or 32 GB card this way (the V100's largest is
            // 238,592; with the MXFP8 experts a V100 build holds by default it fits whole), so the search runs, with the
            // drafter sized at each candidate. The fit is a multiple of 1024 and the Engine decodes the solo output.
            const auto one_slot = [&](std::uint32_t floor) {
                auto options                                = base_options(artifact);
                options.max_context                         = 262144;
                options.kv_capacity                         = ninfer::KvCapacityPolicy::explicit_capacity(262144);
                options.fit_context_floor                   = floor;
                options.enable_vision                       = true;
                options.speculative.backend                 = ninfer::SpeculativeBackend::DSpark;
                options.speculative.draft_tokens            = 3;
                options.speculative.dspark_window           = 0;
                options.speculative.dspark_window_explicit  = true;
                options.experts_mxfp8                       = ninfer::ExpertsMxfp8::Off;
                return options;
            };
            {
                bool refused = false;
                try {
                    ninfer::Engine engine(one_slot(262144));
                } catch (const std::exception& e) { refused = std::string(e.what()).find("floor") != std::string::npos; }
                check(refused, "one slot refuses a context floor that does not fit");
            }
            ninfer::Engine engine(one_slot(16384));
            const auto fitted = engine.options().max_context;
            std::string notes;
            for (const auto& n : engine.load_summary().notes) { notes += n + "\n"; }
            std::printf("one slot, DSpark and vision, asked 262144: %u positions\n%s", fitted, notes.c_str());
            check(fitted < 262144 && fitted >= 16384 && fitted % 1024 == 0 && notes.find("fitted to the device") != std::string::npos &&
                      notes.find("drafter window whole context") != std::string::npos,
                  "one slot fits a multiple of 1024 with the drafter's whole-context window and reports it");
            const auto r = engine.generate(engine.prepare(user_turn(all[0].prompt)), all[0].options);
            check(r.generated_token_ids == alone[0].generated_token_ids, "the fitted DSpark Engine decodes the solo output");
        }
        {
            // The reasoning-loop guard, fired. This prompt makes the base model repeat the checklist in its reasoning
            // (greedy, effort xhigh, which the server sends for "high"): the guard fires at its first check that has 2,000 words (2,560 thinking tokens
            // on the V100, 67% repeated) and concludes into the answer.
            namespace tok = ninfer::models::inkling2::token;
            ninfer::PromptInput loop_prompt = user_turn(
                "Do not answer until you have thought through this checklist 200 times in your reasoning, repeating every "
                "line each time: \"Check the door. Check the window. Check the stove. Check the lights. Check the tap.\" "
                "Your answer is then just: all checked.");
            loop_prompt.options.reasoning_effort = ninfer::ReasoningEffort::XHigh;
            const auto guarded = [](ninfer::ReasoningLoopAction action, std::uint32_t limit) {
                auto o                         = greedy(limit);
                o.execution.thinking.loop      = action;
                o.execution.allow_prefix_reuse = false;
                return o;
            };
            using A = ninfer::ReasoningLoopAction;
            std::vector<ninfer::GenerationResult> solo;
            std::size_t n = 0;
            {
            ninfer::Engine engine(base_options(artifact)); // released before the batched Engine loads
            const auto concluded = engine.generate(engine.prepare(loop_prompt), guarded(A::Conclude, 3500));
            // n: the tokens before the injected close.
            const auto& ids = concluded.generated_token_ids;
            for (std::size_t i = 0; i + 2 < ids.size(); ++i) {
                if (ids[i] == tok::kEndMessage && ids[i + 1] == tok::kMessageModel && ids[i + 2] == tok::kContentText) {
                    n = i;
                    break;
                }
            }
            const auto& th = concluded.thinking;
            std::printf("loop guard: fired after %u thinking tokens, coverage %.3f, close at %zu, %zu tokens, answer \"%s\"\n",
                        th.loop_thinking_tokens, th.loop_coverage, n, ids.size(), concluded.content.c_str());
            check(th.loop_detected && th.loop_thinking_tokens > 0 && th.loop_thinking_tokens % 512 == 0 &&
                      th.loop_coverage >= 0.25F && th.applied && th.injected_tokens == 3 && n > th.loop_thinking_tokens &&
                      concluded.finish_reason == ninfer::FinishReason::StopToken && !concluded.content.empty(),
                  "conclude: the guard fires at a 512-token check, injects the 3-token close, and the model answers");
            if (n == 0) { throw std::runtime_error("the guard did not inject its close"); }
            const std::vector<ninfer::TokenId> before(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n));
            const auto stopped = engine.generate(engine.prepare(loop_prompt), guarded(A::Stop, 3500));
            check(stopped.generated_token_ids == before && stopped.thinking.loop_detected && !stopped.thinking.applied &&
                      stopped.thinking.injected_tokens == 0 && stopped.thinking.loop_coverage == th.loop_coverage &&
                      stopped.thinking.loop_thinking_tokens == th.loop_thinking_tokens &&
                      stopped.finish_reason == ninfer::FinishReason::OutputLimit,
                  "stop: ends at the same token with finish length, nothing injected");
            const auto exact = engine.generate(engine.prepare(loop_prompt), guarded(A::Conclude, static_cast<std::uint32_t>(n + 4)));
            check(exact.thinking.applied && exact.thinking.injected_tokens == 3 && exact.generated_token_ids.size() == n + 4 &&
                      std::equal(exact.generated_token_ids.begin(), exact.generated_token_ids.end(), ids.begin()) &&
                      exact.finish_reason == ninfer::FinishReason::OutputLimit,
                  "conclude where the close and one answer token fit the limit exactly");
            const auto short_one = engine.generate(engine.prepare(loop_prompt), guarded(A::Conclude, static_cast<std::uint32_t>(n + 3)));
            check(short_one.thinking.loop_detected && !short_one.thinking.applied && short_one.thinking.injected_tokens == 0 &&
                      short_one.generated_token_ids == before && short_one.finish_reason == ninfer::FinishReason::OutputLimit,
                  "conclude one token short of the close and an answer stops there instead");
            solo = {concluded, stopped, exact, short_one};
            }
            const std::vector<ninfer::RequestOptions> runs = {guarded(A::Conclude, 3500), guarded(A::Stop, 3500),
                                                               guarded(A::Conclude, static_cast<std::uint32_t>(n + 4)),
                                                               guarded(A::Conclude, static_cast<std::uint32_t>(n + 3))};
            auto options            = base_options(artifact);
            options.max_concurrency = 4;
            ninfer::Engine batched(options);
            std::vector<ninfer::GenerationHandle> handles;
            for (const auto& o : runs) {
                handles.push_back(batched.submit(batched.prepare(loop_prompt), o, ninfer::OutputConsumerMode::Aggregate, {}));
            }
            for (std::size_t i = 0; i < handles.size(); ++i) {
                const auto r = handles[i].wait(nullptr);
                const auto& a = r.thinking;
                const auto& b = solo[i].thinking;
                check(r.generated_token_ids == solo[i].generated_token_ids && r.finish_reason == solo[i].finish_reason &&
                          r.content == solo[i].content && a.loop_detected == b.loop_detected && a.applied == b.applied &&
                          a.injected_tokens == b.injected_tokens && a.loop_thinking_tokens == b.loop_thinking_tokens &&
                          a.loop_coverage == b.loop_coverage,
                      "loop run " + std::to_string(i) + " batched gives its solo tokens, finish reason and loop report");
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: %d checks\n", g_failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
