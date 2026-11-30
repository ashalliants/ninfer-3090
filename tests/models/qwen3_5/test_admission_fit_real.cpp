// The admission fit check (--admission-fit-check) on a real Program (#347): what
// ProgramImpl::prompt_fits_beside_residents feeds runtime::prompt_fits_beside_residents from real
// KV stores. The arithmetic is unit-tested on the CPU (tests/runtime/test_scheduler.cpp), and
// ninfer_qwen3_5_native_transactions_test covers empty pools, residents part-way through their
// prompt and aligned/unaligned reused prefixes. This adds the other inputs the Program reads:
// live reservations, pages lent away from the pool, optional capture tails, and the answer for
// each source candidate of one request (the Engine tries them in turn and binds the first that
// fits).
//
// Every case is set on a 14-page Main pool (64 tokens a page) at a boundary: a newcomer that fits
// exactly, and one page more that does not, so a page counted wrongly either way fails the test.

#include "core/device.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/program.h"
#include "models/qwen3_5/program/program_impl.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace qwen = models::qwen3_5;
using qwen::detail::ProgramImpl;

constexpr std::uint32_t kContext   = 512;
constexpr std::uint32_t kChunk     = 128;
constexpr std::uint32_t kPage      = static_cast<std::uint32_t>(kPagedKVPageSize);
constexpr std::uint32_t kPoolPages = 14;

void require(bool condition, std::string_view message) {
    if (!condition) { throw std::runtime_error(std::string(message)); }
}

std::vector<TokenId> make_ids(std::uint32_t count, std::uint32_t salt) {
    std::vector<TokenId> ids(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        ids[i] = 100 + static_cast<TokenId>((i * 37 + salt) % 900);
    }
    return ids;
}

class AdmissionFit {
public:
    AdmissionFit(DeviceContext& device, const qwen::execution::Parameters& parameters,
                 qwen::Frontend& frontend, EngineOptions options)
        : device_(device), frontend_(frontend) {
        options.max_context                       = kContext;
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(kPoolPages * kPage);
        options.prefill_chunk                     = kChunk;
        options.max_concurrency                   = 2;
        options.context_cache.enabled             = true;
        options.context_cache.device_state_slots  = 2;
        options.context_cache.host_capacity_bytes = 0;
        auto planner = qwen::detail::make_sequence_planner_impl(parameters, device, options);
        require(kPoolPages >= planner->curve.minimum_main_page_groups &&
                    kPoolPages <= planner->curve.maximum_main_page_groups,
                "the fit test's pool is outside the capacity curve");
        plan_    = qwen::detail::finalize_sequence_plan_impl(std::move(planner), kPoolPages);
        program_ = std::make_unique<ProgramImpl>(parameters, *plan_, device, StartupObserver{});
        require(pool().usable_pages() == kPoolPages, "fixture: the Main pool is not 14 pages");
        empty_ = program_->physical_usage().occupied;
    }

    ProgramImpl& program() { return *program_; }
    DeviceKVPagePool& pool() { return program_->text_kv_pages->physical_pool(); }

    qwen::RequestBasePlan plan(const std::vector<TokenId>& ids, bool history = false) {
        runtime::ResolvedExecutionOptions request;
        request.requested_output_tokens = 8;
        request.allow_prefix_reuse      = history;
        return program_->plan_request(
            qwen::PreparedPromptAccess::take(frontend_.prepare_tokens(ids, true)), request);
    }

    qwen::ContextProgress settle() {
        std::atomic<bool> flag{false};
        for (unsigned step = 0; step < 8; ++step) {
            device_.synchronize();
            CUDA_CHECK(cudaStreamSynchronize(device_.transfer_stream));
            auto progress = program_->poll_context({&flag});
            if (progress.complete) { return progress; }
        }
        throw std::runtime_error("admission fit transaction did not settle");
    }

    qwen::SequenceHandle bind(const qwen::RequestBasePlan& base, std::uint32_t lane,
                              std::optional<qwen::CheckpointHandle> source = std::nullopt) {
        const auto candidate = program_->inspect_source(base, source);
        require(candidate.has_value(), std::string("request has no usable ") +
                                           (source ? "source checkpoint" : "root source"));
        require(static_cast<bool>(program_->start_binding(
                    base, {lane}, *candidate, nullptr, qwen::ExecutionUnitKind::Prefill, 0)),
                "request could not bind");
        const auto bound = settle();
        require(bound.sequence.has_value(), "binding did not publish");
        return *bound.sequence;
    }

    void reserve(qwen::SequenceHandle sequence, qwen::ExecutionUnitKind kind,
                 std::uint32_t tokens = 0) {
        const std::array<qwen::ExecutionUnit, 1> units{{{sequence, kind, tokens}}};
        require(static_cast<bool>(program_->reserve_units(units)), "unit was not reserved");
    }

    // Prefills to the prompt end and commits Begin (terminal: finish() can then retain it).
    void finish_prefill(qwen::SequenceHandle sequence, bool terminal = false) {
        for (unsigned call = 0; call < 16; ++call) {
            reserve(sequence, qwen::ExecutionUnitKind::Prefill);
            auto step = program_->advance_prefill(sequence, nullptr, nullptr, 0);
            if (step.capture_ready) { program_->skip_capture(sequence); }
            if (!step.pending) { continue; }
            const std::array<runtime::CommitDecision, 1> accepted{
                {{.accepted_tokens = 1, .terminal = terminal}}};
            const auto committed = program_->commit(std::move(*step.pending), accepted, {}, nullptr);
            if (committed.capture_ready[0]) { program_->skip_capture(sequence); }
            return;
        }
        throw std::runtime_error("prefill did not finish");
    }

    // A resident holding `ids` to its prompt end, Begin committed.
    qwen::SequenceHandle resident(const std::vector<TokenId>& ids, std::uint32_t lane,
                                  std::optional<qwen::CheckpointHandle> source = std::nullopt) {
        // Reading a source needs prefix reuse allowed.
        auto base           = plan(ids, source.has_value());
        const auto sequence = bind(base, lane, source);
        finish_prefill(sequence);
        return sequence;
    }

    // A retained checkpoint of `ids`, prefilled from the root (no reuse).
    qwen::CheckpointHandle source(const std::vector<TokenId>& ids, std::uint32_t lane) {
        auto base           = plan(ids, true);
        const auto sequence = bind(base, lane);
        finish_prefill(sequence, true);
        const auto finished = program_->finish(sequence);
        require(finished.checkpoint.has_value(), "the source request retained no checkpoint");
        return *finished.checkpoint;
    }

    bool fits(const std::vector<TokenId>& ids,
              std::optional<qwen::CheckpointHandle> source = std::nullopt) {
        auto base            = plan(ids, source.has_value());
        const auto candidate = program_->inspect_source(base, source);
        require(candidate.has_value(), "candidate has no usable source");
        return program_->prompt_fits_beside_residents(base, *candidate);
    }

    // A fresh prompt that needs exactly `pages` Main pages (8, the most a 512-token context
    // allows with room for output, as 500 tokens).
    static std::vector<TokenId> newcomer(std::uint32_t pages, std::uint32_t salt = 11) {
        return make_ids(pages == 8 ? 500 : pages * kPage, salt);
    }

    // `pages` fits beside the residents and `pages + 1` does not.
    void boundary(std::uint32_t pages, std::string_view label) {
        require(pages >= 1 && pages + 1 <= 8, "fixture: boundary outside the context");
        require(fits(newcomer(pages)),
                std::string(label) + ": a prompt that fits exactly was deferred (" +
                    std::to_string(pages) + " pages)");
        require(!fits(newcomer(pages + 1)),
                std::string(label) + ": a prompt one page too long was admitted (" +
                    std::to_string(pages + 1) + " pages)");
    }

    void abort(qwen::SequenceHandle sequence) {
        require(program_->abort(sequence).status == runtime::ConsumeStatus::Consumed,
                "a resident kept its resources");
    }

    void expect_empty(std::string_view label) {
        require(!program_->has_context_transaction() && program_->physical_usage().occupied == empty_ &&
                    pool().reserved_pages() == 0 && pool().lent_pages() == 0,
                label);
    }

    // A chat prompt of about `words` tokens with a shared-prefix marker a few tokens in, so its
    // first capture frontier is short of a page (an unaligned shared prefix copies its tail page).
    qwen::RequestBasePlan marked(std::uint32_t words) {
        PromptInput input;
        ChatMessage system;
        system.role = ChatRole::System;
        std::string instructions;
        for (unsigned word = 0; word < 20; ++word) { instructions += "a "; }
        system.parts.push_back({.kind = MessagePartKind::Text, .text = instructions});
        input.messages.push_back(std::move(system));
        ChatMessage user;
        user.role = ChatRole::User;
        std::string content;
        for (unsigned word = 0; word < words; ++word) { content += "b "; }
        user.parts.push_back({.kind = MessagePartKind::Text, .text = content});
        input.messages.push_back(std::move(user));
        input.context_cache.allow_engine_automatic_shared_prefixes = false;
        input.context_cache.markers.push_back(
            {.kind                      = PromptCacheMarkerKind::SharedStablePrefix,
             .evidence                  = SharedCandidateEvidence::ExplicitBoundary,
             .location                  = PromptCacheMarkerLocation::LeadingInstructionBoundary,
             .leading_instruction_bytes = 13U});
        runtime::ResolvedExecutionOptions request;
        request.requested_output_tokens = 8;
        request.allow_prefix_reuse      = true;
        return program_->plan_request(
            qwen::PreparedPromptAccess::take(frontend_.prepare(std::move(input))), request);
    }

private:
    DeviceContext& device_;
    qwen::Frontend& frontend_;
    std::unique_ptr<qwen::detail::SequencePlanImpl> plan_;
    std::unique_ptr<ProgramImpl> program_;
    runtime::ContextResourceUsage empty_;
};

// 1. Live reservations: a decoding resident at a page boundary that has reserved its next round
//    holds a page it has not mapped yet. The pool's reservation counts, so the newcomer that fit
//    beside the resident's mapped pages no longer does; releasing the round gives the page back.
void live_reservations(AdmissionFit& rig) {
    auto& program       = rig.program();
    const auto resident = rig.resident(make_ids(7 * kPage, 5), 0); // 7 pages, E on a page boundary
    rig.boundary(kPoolPages - 7, "a resident with no reservation");
    rig.reserve(resident, qwen::ExecutionUnitKind::Decode, 8);
    const auto reserved = rig.pool().reserved_pages();
    require(reserved == 1, "fixture: the decode round did not reserve exactly its next page (" +
                               std::to_string(reserved) + ")");
    rig.boundary(kPoolPages - 7 - reserved, "a resident with a reserved round");
    const std::array<qwen::SequenceHandle, 1> members{resident};
    program.release_units(members);
    require(rig.pool().reserved_pages() == 0, "fixture: the round's reservation was not released");
    rig.boundary(kPoolPages - 7, "a resident whose reservation was released");
    rig.abort(resident);
    rig.expect_empty("the live-reservation fixture leaked resources");
}

// 2. Pages lent away (the Vision KV tier lends whole free runs of the Main pool and returns them)
//    are gone from the pool: the capacity the check compares with shrinks by them.
void page_loans(AdmissionFit& rig) {
    const auto resident = rig.resident(make_ids(7 * kPage, 5), 0);
    rig.boundary(kPoolPages - 7, "a resident with nothing lent");
    auto& pool       = rig.pool();
    const auto runs  = pool.free_runs();
    require(!runs.empty() && runs.back().count >= 2, "fixture: no free run to lend");
    const auto begin = runs.back().begin + static_cast<std::int32_t>(runs.back().count) - 2;
    pool.lend_pages(begin, 2);
    require(pool.usable_pages() == kPoolPages - 2, "fixture: the loan did not shrink the pool");
    bool ok = true;
    std::string failure;
    try {
        rig.boundary(kPoolPages - 7 - 2, "a pool with two pages lent");
    } catch (const std::exception& error) {
        ok      = false;
        failure = error.what();
    }
    pool.return_pages(begin, 2); // before anything can throw past the loan
    require(ok, failure);
    rig.boundary(kPoolPages - 7, "a pool whose loan came back");
    rig.abort(resident);
    rig.expect_empty("the loan fixture leaked resources");
}

// 3. An optional capture tail: a resident about to prefill up to an unaligned shared-prefix
//    frontier has reserved that capture's copy of its tail page. Binding reclaims such a
//    reservation before it would refuse, so it is not a reason to defer: the resident counts with
//    its whole prompt and its unit's pages, and not with the tail.
void optional_capture_tail(AdmissionFit& rig) {
    auto& program = rig.program();
    auto base     = rig.marked(400);
    const auto prompt_pages = qwen::detail::kv_pages_for_frontier(base.summary().prompt_tokens);
    require(prompt_pages >= 7 && base.summary().prompt_tokens <= kContext,
            "fixture: the marked prompt must hold 7 or 8 pages (" +
                std::to_string(base.summary().prompt_tokens) + " tokens)");
    const auto resident = rig.bind(base, 0);
    rig.reserve(resident, qwen::ExecutionUnitKind::Prefill);
    const auto unit_pages = rig.pool().reserved_pages();
    const auto prepared   = program.prepare_capture(resident);
    const auto lane       = qwen::detail::ContractAccess::lane(resident).value;
    const auto& request   = program.requests[lane];
    require(prepared && prepared->reserved && prepared->frontier % kPage != 0 &&
                request.capture_reservation && !request.capture_prefilled &&
                request.capture_reservation->main_tail &&
                request.capture_reservation->main_tail->pages() == 1 &&
                rig.pool().reserved_pages() == unit_pages + 1,
            "fixture: no optional capture tail was reserved at an unaligned shared prefix");
    rig.boundary(kPoolPages - prompt_pages, "a resident holding an optional capture tail");
    program.skip_capture(resident);
    require(rig.pool().reserved_pages() == unit_pages, "fixture: the capture tail was not released");
    rig.boundary(kPoolPages - prompt_pages, "the same resident without the tail");
    rig.abort(resident);
    rig.expect_empty("the capture-tail fixture leaked resources");
}

// 4. One request, several sources. A resident was bound from a 256-token prefix S and holds its
//    pages; another checkpoint L holds a longer 320-token prefix of the same prompt in pages of
//    its own (cached, so reclaimable and not counted). Through L the newcomer still needs all 8 of
//    its pages (8 + 8 > 14), through S only the 4 past the resident's shared pages, and from the
//    root all 8: the Engine, which tries the sources in turn, binds through S.
void source_candidates(AdmissionFit& rig) {
    auto& program       = rig.program();
    const auto prompt   = make_ids(500, 21);
    const std::vector<TokenId> short_prefix(prompt.begin(), prompt.begin() + 4 * kPage);
    const std::vector<TokenId> long_prefix(prompt.begin(), prompt.begin() + 5 * kPage);
    const auto shared   = rig.source(short_prefix, 0);
    const auto longer   = rig.source(long_prefix, 0);
    const auto resident = rig.resident(prompt, 0, shared);
    require(!rig.fits(prompt), "fixture: the newcomer fits from the root, so sources do not matter");
    require(!rig.fits(prompt, longer),
            "a source whose pages no resident holds was counted as shared with the resident");
    require(rig.fits(prompt, shared),
            "the source whose pages the resident holds did not make the newcomer fit");
    rig.abort(resident);
    require(program.release_checkpoint(shared) && program.release_checkpoint(longer),
            "a source checkpoint did not release");
    rig.expect_empty("the source-candidate fixture leaked resources");
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "SKIP: set NINFER_TEST_ARTIFACT to an explicit .ninfer artifact\n";
        return 77;
    }
    try {
        const auto started = std::chrono::steady_clock::now();
        DeviceContext device;
        auto model = qwen::load_model(artifact, {}, device);
        qwen::execution::Parameters parameters(*model);
        auto frontend = qwen::make_frontend(model->resources(),
                                            {.vision_enabled = false, .max_context = kContext});
        EngineOptions options;
        options.kv_cache       = KvCacheStorage::Fp8E4M3Row256;
        options.use_cuda_graph = false;
        AdmissionFit rig(device, parameters, frontend, options);
        std::cout << "case live_reservations" << std::endl;
        live_reservations(rig);
        std::cout << "case page_loans" << std::endl;
        page_loans(rig);
        std::cout << "case optional_capture_tail" << std::endl;
        optional_capture_tail(rig);
        std::cout << "case source_candidates" << std::endl;
        source_candidates(rig);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started);
        std::cout << "OK admission fit on real pools (" << seconds.count() << " s)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL admission fit: " << error.what() << '\n';
        return 1;
    }
}
