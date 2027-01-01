// Batched prefill (PrefillScheduleOptions::batch_tokens) on a real model (GPU).
// NINFER_TEST_ARTIFACT is a Qwen3.5/3.6 artifact (the 35B-A3B MoE is the model it is for); skipped
// (77) without it.
//
// Eight chat prompts go to an Engine with batching on and to one with it off, ordinary and under
// MTP, as three turns (see run()). Batching must actually happen, cold and past cached context. The
// MTP comparison runs twice: with spare Device state slots for the checkpoints a batched step
// writes on its way, and with none, so those checkpoints go straight to Host memory and turn 3
// resumes from them.
//
// What it may not be is bit-identical. A batched step runs each layer's projections and FFN once
// over every member's columns, and the sm_70 GEMM, MoE and shared-expert kernels pick their routes
// by the call's width, so a member's hidden state rounds as it would in a solo step of that width.
// Solo prefill already varies the same way whenever its step widths change, for instance between a
// cold request and one that reuses a cached prefix. So the test measures that spread itself: a
// third Engine runs every turn solo with prefix reuse off, and each prompt's turn-3 log-probability
// may move under batching by at most twice its own reuse-on/off spread plus kLogprobMargin. On the
// 35B-A3B (V100, 2026-12-01) one prompt whose first token sits at log-probability -1.31 moved 0.43
// solo between reuse on and off, and 0.25-0.50 batched; the rest stay within hundredths both ways.
// The test also asks that every burst request's first token, and turn 3's, match solo exactly. A
// batched step that read or wrote the wrong columns, positions, KV rows or recurrent state moves
// these by whole units, not tenths.
#include "ninfer/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// Added to twice a prompt's solo reuse-on/off spread (see above).
constexpr float kLogprobMargin = 0.1F;

enum class Mode { Ordinary, Mtp, MtpHostCheckpoints };

ninfer::EngineOptions options(const char* artifact, std::uint32_t batch_tokens, Mode mode) {
    ninfer::EngineOptions o;
    o.artifact_path                    = artifact;
    o.max_context                      = 4096;
    o.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(4096 * 8);
    o.prefill_chunk                    = 2048;
    o.enable_vision                    = false;
    o.max_concurrency                  = 8;
    o.max_pending_requests             = 16;
    o.context_cache.device_state_slots = mode == Mode::MtpHostCheckpoints ? 0 : 16;
    o.prefill_schedule.batch_tokens    = batch_tokens;
    if (mode != Mode::Ordinary) {
        o.speculative.backend       = ninfer::SpeculativeBackend::Mtp;
        o.speculative.draft_tokens  = 3;
        o.speculative.proposal_head = ninfer::ProposalHead::Optimized;
    }
    return o;
}

const std::string kSystem =
    "You are a careful assistant for a hotel operations team. Answer briefly and concretely, "
    "and when a question is ambiguous, say what you assumed.";

const std::vector<std::string> kQuestions = {
    "What is the capital of Australia?",
    "Write a haiku about a quiet hotel lobby at 3am.",
    "Explain in two sentences why the sky looks blue during the day but red at sunset.",
    "List three ways to keep a guest informed when their room is not ready at check-in time, "
    "and say which one you would try first.",
    "A guest reports that the shower in room 412 is lukewarm. Draft a short reply that apologises, "
    "says what will happen next, and offers something reasonable while they wait.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.",
    "Summarise the plot of Romeo and Juliet in one paragraph for someone who has never read it, "
    "keeping it under eighty words and without quoting the play.",
    "What does the acronym HVAC stand for, and what is the most common cause of a noisy unit?",
};

ninfer::PromptInput chat(const std::vector<std::pair<ninfer::ChatRole, std::string>>& turns) {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    for (const auto& [role, text] : turns) {
        ninfer::ChatMessage message;
        message.role = role;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
        input.messages.push_back(std::move(message));
    }
    return input;
}

ninfer::RequestOptions greedy(std::uint32_t tokens, bool reuse = true) {
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = reuse;
    request.stop.include_model_defaults       = false;
    return request;
}

// Turn `depth` (1-3) of prompt i: each turn extends the one before, so it reuses its cached prefix.
std::vector<std::pair<ninfer::ChatRole, std::string>> conversation(std::size_t i, int depth) {
    std::vector<std::pair<ninfer::ChatRole, std::string>> turns = {
        {ninfer::ChatRole::System, kSystem}, {ninfer::ChatRole::User, kQuestions[i]}};
    if (depth >= 2) {
        turns.emplace_back(ninfer::ChatRole::Assistant, "Understood.");
        turns.emplace_back(ninfer::ChatRole::User, "Go ahead and answer it now.");
    }
    if (depth >= 3) {
        turns.emplace_back(ninfer::ChatRole::Assistant, "Sure.");
        turns.emplace_back(ninfer::ChatRole::User, "Answer it in full, in plain words.");
    }
    return turns;
}

struct Outcome {
    std::vector<ninfer::TokenId> first_cold;   // turn 1, every prompt at once
    std::vector<ninfer::TokenId> first_reused; // turn 2, every prompt at once, past cached turn 1
    std::vector<ninfer::TokenLogprobEntry> third; // turn 3, one at a time: its first token
    std::uint64_t cold_steps   = 0;
    std::uint64_t reused_steps = 0;
};

ninfer::TokenId first_token(const ninfer::GenerationResult& result) {
    if (result.generated_token_ids.empty()) { throw std::runtime_error("a request generated nothing"); }
    return result.generated_token_ids.front();
}

// Turns 1 and 2 are submitted as bursts, so their prefills are resident together and (with batching
// on) run as batched steps; each generates one token, which comes from its prefill alone. Turn 3
// runs one request at a time: it reuses the KV and recurrent state the batched steps wrote, and it
// asks for logprobs (which a batched step does not take), so its own prefill is solo in both Engines.
Outcome run(const char* artifact, std::uint32_t batch_tokens, Mode mode, bool reuse = true) {
    ninfer::Engine engine(options(artifact, batch_tokens, mode));
    Outcome out;
    for (int depth = 1; depth <= 2; ++depth) {
        std::vector<ninfer::GenerationHandle> handles;
        for (std::size_t i = 0; i < kQuestions.size(); ++i) {
            handles.push_back(
                engine.submit(engine.prepare(chat(conversation(i, depth))), greedy(1, reuse)));
        }
        auto& firsts = depth == 1 ? out.first_cold : out.first_reused;
        for (auto& handle : handles) { firsts.push_back(first_token(handle.wait())); }
        (depth == 1 ? out.cold_steps : out.reused_steps) =
            engine.runtime_stats().batched_prefill_steps;
    }
    for (std::size_t i = 0; i < kQuestions.size(); ++i) {
        auto request                      = greedy(1, reuse);
        request.execution.logprobs_top_k = 0;
        const auto result =
            engine.submit(engine.prepare(chat(conversation(i, 3))), request).wait();
        if (result.token_logprobs.empty()) { throw std::runtime_error("turn 3 returned no logprobs"); }
        out.third.push_back(result.token_logprobs.front().sampled);
    }
    return out;
}

int compare(const char* artifact, Mode checkpoint_mode) {
    const char* mode   = checkpoint_mode == Mode::Ordinary ? "ordinary"
                         : checkpoint_mode == Mode::Mtp    ? "mtp"
                                                           : "mtp, Host checkpoints";
    const auto solo    = run(artifact, 0, checkpoint_mode);
    const auto batched = run(artifact, 2048, checkpoint_mode);
    const auto cold = run(artifact, 0, checkpoint_mode, false); // the solo spread: prefix reuse off
    int failures       = 0;
    const auto fail    = [&](const std::string& message) {
        std::cerr << "FAIL: " << mode << ": " << message << '\n';
        ++failures;
    };
    if (solo.reused_steps != 0) { fail("batching ran with batch_tokens 0"); }
    if (batched.cold_steps == 0) { fail("the cold burst ran no batched step"); }
    if (batched.reused_steps <= batched.cold_steps) { fail("the reused burst ran no batched step"); }
    float worst        = 0.0F;
    float worst_spread = 0.0F;
    for (std::size_t i = 0; i < kQuestions.size(); ++i) {
        const std::string prompt = "prompt " + std::to_string(i);
        if (solo.first_cold[i] != batched.first_cold[i]) {
            fail(prompt + ": the cold first token differs from solo prefill");
        }
        if (solo.first_reused[i] != batched.first_reused[i]) {
            fail(prompt + ": the reused first token differs from solo prefill");
        }
        if (solo.third[i].token != batched.third[i].token) {
            fail(prompt + ": turn 3 starts with another token than solo");
            continue;
        }
        if (solo.third[i].token != cold.third[i].token) {
            fail(prompt + ": turn 3 starts differently with prefix reuse off");
            continue;
        }
        const float spread = std::abs(solo.third[i].logprob - cold.third[i].logprob);
        const float delta  = std::abs(solo.third[i].logprob - batched.third[i].logprob);
        const float limit  = 2.0F * spread + kLogprobMargin;
        worst              = std::max(worst, delta);
        worst_spread       = std::max(worst_spread, spread);
        if (delta > limit) {
            fail(prompt + ": turn 3's first-token logprob moved by " + std::to_string(delta) +
                 " batched, against " + std::to_string(spread) + " solo with prefix reuse off");
        }
    }
    std::cout << mode << ": batched steps " << batched.cold_steps << " cold, "
              << batched.reused_steps - batched.cold_steps
              << " past cached context; worst turn-3 logprob change " << worst
              << " batched, " << worst_spread << " solo with prefix reuse off\n";
    return failures;
}

// One lane, one request at a time: with batching on, each prompt's last call runs past its
// checkpoint and writes it on the way. Where it is written may not change a bit of it, so turns 2
// and 3, which resume from it, must report the same log-probabilities from Host memory as from a
// Device slot.
int compare_checkpoint_memory(const char* artifact) {
    const auto logprobs = [&](std::uint32_t device_slots) {
        auto one_lane            = options(artifact, 2048, Mode::Mtp);
        one_lane.max_concurrency = 1;
        one_lane.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(4096);
        one_lane.context_cache.device_state_slots = device_slots;
        ninfer::Engine engine(one_lane);
        std::vector<float> out;
        for (std::size_t i = 0; i < kQuestions.size(); ++i) {
            for (int depth = 1; depth <= 3; ++depth) {
                auto request                     = greedy(1);
                request.execution.logprobs_top_k = 0;
                const auto result =
                    engine.submit(engine.prepare(chat(conversation(i, depth))), request).wait();
                if (result.token_logprobs.empty() ||
                    (depth > 1 && result.reused_prompt_tokens == 0)) {
                    throw std::runtime_error("a resumed turn reused nothing or has no logprobs");
                }
                out.push_back(result.token_logprobs.front().sampled.logprob);
            }
        }
        return out;
    };
    if (logprobs(8) != logprobs(0)) {
        std::cerr << "FAIL: a checkpoint written to Host memory differs from a Device one\n";
        return 1;
    }
    std::cout << "checkpoints written to Host memory and to the Device resume identically\n";
    return 0;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        const int failures = compare(artifact, Mode::Ordinary) + compare(artifact, Mode::Mtp) +
                             compare(artifact, Mode::MtpHostCheckpoints) +
                             compare_checkpoint_memory(artifact);
        if (failures != 0) { return 1; }
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
