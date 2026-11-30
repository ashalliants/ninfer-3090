#include "ninfer/engine.h"
#include "kv_cache_storage.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Sixteen lanes through the Engine (--max-concurrency 16), on CUDA Graph replay: rounds above eight
// requests decode plain, so MTP batch drafts that end in 0 are taken and ones that draft there are
// refused. Sixteen counting requests at once each follow their
// own prompt and agree with the same request alone for their first tokens, which fails at once if
// a row above eight read another row's data. Needs the real artifact (NINFER_TEST_ARTIFACT), a
// mixture-of-experts Qwen3.5-family model such as Qwen3.6-35B-A3B (dense models are refused above eight).
namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

ninfer::RequestOptions greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.stop.include_model_defaults       = false;
    return options;
}

// Refused for more than eight lanes, not for some other reason.
bool refused(ninfer::EngineOptions options) {
    try {
        ninfer::Engine engine(options);
    } catch (const std::invalid_argument& error) {
        return std::string(error.what()).find("above 8") != std::string::npos;
    }
    return false;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        constexpr std::uint32_t kLanes   = 16;
        constexpr std::uint32_t kOutputs = 48;
        constexpr std::size_t kAgree     = 16;
        ninfer::EngineOptions options;
        options.artifact_path                    = artifact;
        options.max_context                      = 1024;
        options.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(1024 * kLanes);
        options.prefill_chunk                    = 1024;
        options.max_concurrency                  = kLanes;
        options.use_cuda_graph                   = true;
        options.kv_cache                         = ninfer::test::parse_kv_cache_storage("int8");
        options.context_cache.device_state_slots = 1;
        options.speculative.backend              = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens         = 3;
        options.speculative.proposal_head        = ninfer::ProposalHead::Optimized;
        options.speculative.mtp_batch_drafts     = {3, 3, 1, 1, 0};

        // A width above eight that drafts is refused. (DFlash2 above eight is refused beside it in
        // resolved_mtp_batch_window; this artifact has no DFlash2 drafter to reach that check.)
        ninfer::EngineOptions drafting        = options;
        drafting.speculative.mtp_batch_drafts = {3, 3, 1, 1, 0, 0, 0, 0, 1};
        require(refused(drafting), "a drafting width above eight requests was accepted");

        ninfer::Engine engine(options);
        std::vector<std::vector<ninfer::TokenId>> prompts;
        for (std::uint32_t lane = 0; lane < kLanes; ++lane) {
            const std::uint32_t first = 100 * (lane + 1);
            prompts.push_back(engine.tokenize_text("Count upwards in digits from " + std::to_string(first) +
                                                   ": " + std::to_string(first) + ", " +
                                                   std::to_string(first + 1) + ", " +
                                                   std::to_string(first + 2) + ","));
        }
        std::vector<ninfer::GenerationResult> alone;
        for (const auto& prompt : prompts) {
            alone.push_back(engine.generate(engine.prepare_tokens(prompt), greedy(kOutputs)));
        }
        std::vector<ninfer::GenerationHandle> handles;
        for (const auto& prompt : prompts) {
            handles.push_back(engine.submit(engine.prepare_tokens(prompt), greedy(kOutputs)));
        }
        std::size_t shortest = kOutputs;
        for (std::uint32_t lane = 0; lane < kLanes; ++lane) {
            const auto batched = handles[lane].wait();
            require(batched.generated_token_ids.size() == kOutputs &&
                        batched.finish_reason == ninfer::FinishReason::OutputLimit,
                    "lane " + std::to_string(lane) + " did not honor the output budget");
            std::size_t agree = 0;
            while (agree < kOutputs &&
                   batched.generated_token_ids[agree] == alone[lane].generated_token_ids[agree]) {
                ++agree;
            }
            require(agree >= kAgree, "lane " + std::to_string(lane) + " left its solo output after " +
                                         std::to_string(agree) + " tokens");
            shortest = std::min(shortest, agree);
        }
        std::cout << "ok lanes=" << kLanes << " shortest_agreement=" << shortest << "/" << kOutputs << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
