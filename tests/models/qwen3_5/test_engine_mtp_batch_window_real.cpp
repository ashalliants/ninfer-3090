#include "ninfer/engine.h"
#include "kv_cache_storage.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// MTP drafts by batch width (--mtp-batch-drafts 3,1,0) through the Engine, on CUDA Graph replay or
// eagerly (argv[1]): one lane drafts three, two lanes one each, three lanes run plain rounds that
// still advance the MTP head. A lane that decodes in plain rounds and then alone must draft as well
// as it does alone from the start, which fails if the plain rounds left holes in the head's cache.
// Needs the real artifact (NINFER_TEST_ARTIFACT).
namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

ninfer::RequestOptions greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.stop.include_model_defaults       = false;
    return options;
}

void valid(const ninfer::GenerationResult& result, std::size_t outputs) {
    require(result.generated_token_ids.size() == outputs &&
                result.finish_reason == ninfer::FinishReason::OutputLimit,
            "the MTP batch window did not honor the requested output budget");
    require(result.speculative.backend == ninfer::SpeculativeBackend::Mtp,
            "generation bypassed MTP");
}

double acceptance(const ninfer::GenerationResult& result) {
    const auto& stats = result.speculative;
    return stats.drafted_tokens == 0
               ? 0.0
               : static_cast<double>(stats.accepted_tokens) / static_cast<double>(stats.drafted_tokens);
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        const bool graph = argc > 1 ? std::stoi(argv[1]) != 0 : true;
        ninfer::EngineOptions options;
        options.artifact_path                    = artifact;
        options.max_context                      = 2304;
        options.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(2304 * 3);
        options.prefill_chunk                    = 2304;
        options.max_concurrency                  = 3;
        options.use_cuda_graph                   = graph;
        options.kv_cache                         = ninfer::test::parse_kv_cache_storage("int8");
        options.context_cache.device_state_slots = 1;
        options.speculative.backend              = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens         = 3;
        options.speculative.proposal_head        = ninfer::ProposalHead::Optimized;
        options.speculative.mtp_batch_drafts     = {3, 1, 0};
        {
            // Any explicit setting, auto included, is refused without MTP.
            ninfer::EngineOptions plain                  = options;
            plain.speculative                            = {};
            plain.speculative.mtp_batch_drafts_given     = true;
            bool refused                                 = false;
            try {
                ninfer::Engine refused_engine(plain);
            } catch (const std::invalid_argument&) { refused = true; }
            require(refused, "--mtp-batch-drafts auto was accepted without --spec mtp");
            // Nor on a scoring Engine, whose speculative options are otherwise cleared unread.
            ninfer::EngineOptions scoring = options;
            scoring.purpose               = ninfer::EnginePurpose::CausalScoring;
            scoring.speculative.mtp_batch_drafts_given = true;
            refused                       = false;
            try {
                ninfer::Engine refused_engine(scoring);
            } catch (const std::invalid_argument&) { refused = true; }
            require(refused, "--mtp-batch-drafts was accepted on a scoring Engine");
        }
        ninfer::Engine engine(options);
        const auto prompt = engine.tokenize_text("Count from one to two hundred: one, two, three,");
        const auto other  = engine.tokenize_text("Name three rivers.");

        // One lane drafts three a round.
        const auto alone = engine.generate(engine.prepare_tokens(prompt), greedy(384));
        valid(alone, 384);
        require(alone.speculative.rounds != 0 && alone.speculative.fallback_steps <= 1,
                "a lone lane did not draft");

        // Three lanes: plain rounds while all three decode, then the long lane drafts alone. Its
        // drafts are accepted about as often as the lone run's.
        std::vector<ninfer::GenerationHandle> handles;
        handles.push_back(engine.submit(engine.prepare_tokens(prompt), greedy(384)));
        handles.push_back(engine.submit(engine.prepare_tokens(other), greedy(48)));
        handles.push_back(engine.submit(engine.prepare_tokens(other), greedy(48)));
        const auto mixed = handles[0].wait();
        valid(mixed, 384);
        for (std::size_t i = 1; i < handles.size(); ++i) { valid(handles[i].wait(), 48); }
        require(mixed.speculative.fallback_steps != 0, "three lanes never ran a plain round");
        require(mixed.speculative.rounds != 0, "the long lane never drafted after the batch narrowed");
        require(acceptance(mixed) >= 0.8 * acceptance(alone),
                "drafts after plain rounds were accepted far less often: the MTP head lost history");

        // Two lanes draft one each, in a frame narrowed to two columns a row: the same prompt in
        // both rows gives the same text, which fails if a row read another row's columns.
        handles.clear();
        handles.push_back(engine.submit(engine.prepare_tokens(prompt), greedy(96)));
        handles.push_back(engine.submit(engine.prepare_tokens(prompt), greedy(96)));
        std::vector<ninfer::GenerationResult> pair;
        for (auto& handle : handles) {
            pair.push_back(handle.wait());
            valid(pair.back(), 96);
            require(pair.back().speculative.rounds != 0, "two lanes did not draft");
        }
        require(pair[0].generated_token_ids == pair[1].generated_token_ids,
                "two rows of one narrowed round decoded the same prompt differently");
        require(acceptance(pair[0]) >= 0.8 * acceptance(alone) &&
                    acceptance(pair[1]) >= 0.8 * acceptance(alone),
                "a narrowed two-row round accepted far fewer drafts");

        std::cout << "ok graph=" << graph << " alone=" << acceptance(alone)
                  << " after_plain=" << acceptance(mixed)
                  << " plain_rounds=" << mixed.speculative.fallback_steps
                  << " pair=" << acceptance(pair[0]) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
