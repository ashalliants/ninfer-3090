// The pause path's Host accounting on a real Program with two KV pools of different page strides
// (#427): ProgramImpl::pause_host_bytes (the need, per pool), pause_snapshot_fits (the placement it
// replays on a copy of the Host arena's free runs) and the pause itself must agree. The arithmetic
// (HostArenaModel, pause_snapshot_places, the reserve helpers) is unit-tested on the CPU; this
// drives the production wiring with a speculative backend whose draft KV is a second pool with its
// own Host page stride: MTP (the default; the Qwen3.8-27B artifact carries it) or DFlash (argument
// `dflash`, an artifact with a DFlash drafter such as Qwen3.6-35B-A3B), whose masked draft also
// appends features before a snapshot is taken. DFlash2 keeps no draft KV pool, so it has no
// second stride and nothing for normalization to append to the Host need.
//
// The oracle for "fits" is the real pause: start_pause with save_snapshot and without
// require_snapshot does not consult pause_snapshot_fits, it places the backup on the real arena and
// drops the snapshot when that fails. Host arena layouts are shaped by holding raw arena
// allocations around the free runs a case needs, which is what other cached Host history does.

#include "core/device.h"
#include "core/host_arena_model.h"
#include "core/host_context_arena.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/program.h"
#include "models/qwen3_5/program/program_impl.h"
#include "runtime/engine/pause_policy.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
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

constexpr std::uint32_t kContext = 512;
constexpr std::uint32_t kChunk   = 128;
constexpr std::uint32_t kPrompt  = 2 * kChunk; // paused one chunk in
constexpr std::size_t kUnit      = HostContextArena::alignment;

void require(bool condition, std::string_view message) {
    if (!condition) { throw std::runtime_error(std::string(message)); }
}

std::size_t round_up(std::size_t bytes) { return (bytes + kUnit - 1) / kUnit * kUnit; }

std::vector<TokenId> make_ids(std::uint32_t count, std::uint32_t salt) {
    std::vector<TokenId> ids(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        ids[i] = 100 + static_cast<TokenId>((i * 37 + salt) % 900);
    }
    return ids;
}

struct FreeRun {
    std::size_t offset = 0;
    std::size_t bytes  = 0;
    bool operator==(const FreeRun&) const = default;
};

std::vector<FreeRun> free_runs(const HostContextArena& arena) {
    std::vector<FreeRun> runs;
    for (const auto& extent : arena.free_extents()) { runs.push_back({extent.offset, extent.bytes}); }
    return runs;
}

// Holds every byte of an empty arena except the free runs a case asks for. Segments are laid out
// from offset 0 in order; `fragment` segments are held but leave `fragment_bytes` free at their end
// (a run shorter than the arena's minimum allocation, which no page fits). The rest of the arena
// after the last segment is held. Destroying the layout frees everything it held.
class ArenaLayout {
public:
    enum class Kind { Held, Free, Fragment };
    struct Segment {
        std::size_t bytes = 0;
        Kind kind         = Kind::Held;
        std::size_t fragment_bytes = 0;
    };

    ArenaLayout(HostContextArena& arena, const std::vector<Segment>& segments) : arena_(arena) {
        require(arena.occupied_bytes() == 0 && arena.free_extent_count() == 1,
                "layout fixture needs an empty Host arena");
        std::vector<std::pair<HostContextAllocation, Segment>> all;
        std::size_t offset = 0;
        for (const auto& segment : segments) {
            auto allocation = arena.allocate(segment.bytes);
            require(allocation && arena.offset_of(allocation->data()) == offset,
                    "layout fixture could not lay its segments out in order");
            offset += allocation->bytes();
            all.emplace_back(std::move(*allocation), segment);
        }
        const auto rest = arena.capacity_bytes() - offset;
        if (rest) {
            auto tail = arena.allocate(rest);
            require(tail.has_value(), "layout fixture could not hold the rest of the arena");
            held_.push_back(std::move(*tail));
        }
        // Fragments first, lowest offset first: with nothing else free, the run a released
        // fragment segment leaves is the first fit for its re-allocation, which keeps its tail free.
        for (auto& [allocation, segment] : all) {
            if (segment.kind != Kind::Fragment) { continue; }
            const auto at = arena.offset_of(allocation.data());
            allocation.release();
            auto kept = arena.allocate(segment.bytes - segment.fragment_bytes);
            require(kept && arena.offset_of(kept->data()) == at,
                    "layout fixture could not carve its fragment");
            held_.push_back(std::move(*kept));
        }
        for (auto& [allocation, segment] : all) {
            if (segment.kind == Kind::Held) { held_.push_back(std::move(allocation)); }
            // Free segments are released when `all` goes.
        }
        for (auto& allocation : held_) { allocation.publish(); }
    }

private:
    HostContextArena& arena_;
    std::vector<HostContextAllocation> held_;
};

struct ProgramRig {
    std::unique_ptr<qwen::detail::SequencePlanImpl> plan;
    std::unique_ptr<ProgramImpl> program;
};

ProgramRig make_program(DeviceContext& device, const qwen::execution::Parameters& parameters,
                        EngineOptions options, std::size_t host_bytes, std::size_t reserve_bytes) {
    options.context_cache.host_capacity_bytes      = host_bytes;
    options.context_cache.host_pause_reserve_bytes = reserve_bytes;
    auto planner = qwen::detail::make_sequence_planner_impl(parameters, device, options);
    ProgramRig rig;
    rig.plan    = qwen::detail::finalize_sequence_plan_impl(std::move(planner), 16);
    rig.program = std::make_unique<ProgramImpl>(parameters, *rig.plan, device,
                                                StartupObserver{});
    return rig;
}

class PauseFit {
public:
    PauseFit(DeviceContext& device, ProgramImpl& program, qwen::Frontend& frontend)
        : device_(device), program_(program), frontend_(frontend),
          arena_(*program.host_context_arena), empty_(program.physical_usage()) {
        require(program_.host_context_arena != nullptr, "the Program has no Host arena");
        text_stride_    = program_.text_host_kv_page_stride;
        backend_stride_ = program_.backend_host_kv_page_stride;
        image_bytes_    = program_.state_images->host_layout().image_bytes;
        require(program_.backend_kv_cache() != nullptr && backend_stride_ != 0 &&
                    backend_stride_ != text_stride_,
                "fixture: the backend needs a second KV pool with its own Host page stride");
        require(image_bytes_ % kUnit == 0 && text_stride_ % kUnit == 0 &&
                    backend_stride_ % kUnit == 0,
                "fixture: Host allocations are not whole arena units");
        std::cout << "state image " << image_bytes_ << " B, text page " << text_stride_
                  << " B, backend page " << backend_stride_ << " B, arena "
                  << arena_.capacity_bytes() << " B (reserve " << arena_.snapshot_reserve_bytes()
                  << " B)\n";
    }

    [[nodiscard]] std::size_t image_bytes() const noexcept { return image_bytes_; }

    qwen::RequestBasePlan request(const std::vector<TokenId>& ids, bool history = false) {
        runtime::ResolvedExecutionOptions options;
        options.requested_output_tokens = 16;
        options.allow_prefix_reuse      = history;
        return program_.plan_request(
            qwen::PreparedPromptAccess::take(frontend_.prepare_tokens(ids, true)), options);
    }

    qwen::ContextProgress settle() {
        std::atomic<bool> flag{false};
        for (unsigned step = 0; step < 8; ++step) {
            device_.synchronize();
            CUDA_CHECK(cudaStreamSynchronize(device_.transfer_stream));
            auto progress = program_.poll_context({&flag});
            if (progress.complete) {
                require(!program_.has_context_transaction(), "completed transaction remains");
                return progress;
            }
        }
        throw std::runtime_error("bounded context transaction did not complete");
    }

    qwen::SequenceHandle bind(const qwen::RequestBasePlan& base, std::uint32_t lane,
                              std::optional<qwen::CheckpointHandle> source = std::nullopt,
                              qwen::ResumeState* resume           = nullptr,
                              qwen::ExecutionUnitKind resume_kind = qwen::ExecutionUnitKind::Prefill) {
        const auto candidate = program_.inspect_source(base, source);
        require(candidate.has_value(), "request has no usable source");
        require(static_cast<bool>(program_.start_binding(
                    base, {lane}, *candidate, resume, resume_kind,
                    resume_kind == qwen::ExecutionUnitKind::Prefill ? 0U : 1U)),
                "request could not bind");
        auto progress = settle();
        require(progress.published && progress.sequence.has_value(), "binding did not publish");
        return *progress.sequence;
    }

    void reserve(qwen::SequenceHandle sequence, qwen::ExecutionUnitKind kind,
                 std::uint32_t tokens = 0) {
        const std::array<qwen::ExecutionUnit, 1> units{{{sequence, kind, tokens}}};
        require(static_cast<bool>(program_.reserve_units(units)), "unit was not reserved");
    }

    // Prefills `tokens` more prompt tokens without reaching the prompt end.
    void prefill(qwen::SequenceHandle sequence, std::uint32_t tokens) {
        std::uint32_t processed = 0;
        while (processed < tokens) {
            reserve(sequence, qwen::ExecutionUnitKind::Prefill);
            auto step = program_.advance_prefill(sequence, nullptr, nullptr);
            require(!step.complete && !step.pending && step.processed_prompt_tokens != 0,
                    "partial prefill did not stop before the prompt end");
            processed += step.processed_prompt_tokens;
            if (step.capture_ready) { program_.skip_capture(sequence); }
        }
        require(processed == tokens, "partial prefill crossed its frontier");
    }

    // Prefills to the prompt end and commits Begin; returns the sampled token (greedy). A terminal
    // Begin leaves the request finishable, so finish() can retain its history.
    TokenId finish_prefill(qwen::SequenceHandle sequence, bool terminal = false) {
        for (unsigned call = 0; call < 16; ++call) {
            reserve(sequence, qwen::ExecutionUnitKind::Prefill);
            auto step = program_.advance_prefill(sequence, nullptr, nullptr);
            if (step.capture_ready) { program_.skip_capture(sequence); }
            if (!step.complete) { continue; }
            require(step.pending && step.pending->row_count() == 1,
                    "completed prefill did not return one row");
            const TokenId token = step.pending->tokens().front();
            const std::array<runtime::CommitDecision, 1> accepted{
                {{.accepted_tokens = 1, .terminal = terminal}}};
            const auto committed = program_.commit(std::move(*step.pending), accepted,
                                                   runtime::CommitObservation::AllRows, nullptr);
            require(committed.rows[0].disposition == (terminal
                                                          ? runtime::CommitDisposition::Finishable
                                                          : runtime::CommitDisposition::Active),
                    "Begin did not commit");
            if (committed.capture_ready[0]) { program_.skip_capture(sequence); }
            return token;
        }
        throw std::runtime_error("prefill did not finish");
    }

    // One decode round with `budget` tokens of output left; commits every token it produced (a
    // non-terminal round commits its whole verified span) and returns them.
    std::vector<TokenId> decode(qwen::SequenceHandle sequence, std::uint32_t budget = 8) {
        reserve(sequence, qwen::ExecutionUnitKind::Decode, budget);
        const std::array<qwen::SequenceHandle, 1> members{sequence};
        const std::array<runtime::RoundBudget, 1> budgets{{{.generated_tokens_remaining = budget}}};
        auto pending = program_.decode(members, budgets, nullptr, nullptr);
        require(pending.row_count() == 1 && pending.row_counts()[0] >= 1, "decode produced no row");
        const auto produced = static_cast<std::uint32_t>(pending.row_counts()[0]);
        std::vector<TokenId> tokens(pending.tokens().begin(), pending.tokens().begin() + produced);
        const std::array<runtime::CommitDecision, 1> decision{{{.accepted_tokens = produced}}};
        const auto committed = program_.commit(std::move(pending), decision,
                                               runtime::CommitObservation::AllRows, nullptr);
        require(committed.rows[0].disposition == runtime::CommitDisposition::Active,
                "decode round did not commit");
        if (committed.capture_ready[0]) { program_.skip_capture(sequence); }
        return tokens;
    }

    void abort(qwen::SequenceHandle sequence) {
        require(program_.abort(sequence).status == runtime::ConsumeStatus::Consumed,
                "a request kept its resources");
    }

    void expect_empty(std::string_view label) {
        require(!program_.has_context_transaction(), "a context operation is still pending");
        const auto usage = program_.physical_usage();
        require(usage.occupied == empty_.occupied &&
                    usage.host_reserved_bytes == empty_.host_reserved_bytes &&
                    usage.host_state_slots == empty_.host_state_slots &&
                    usage.host_kv_bytes == empty_.host_kv_bytes &&
                    arena_.occupied_bytes() == 0,
                label);
    }

    PauseHostNeed need_of(qwen::SequenceHandle sequence, std::size_t* bytes = nullptr) {
        PauseHostNeed need;
        const auto total = program_.pause_host_bytes(sequence, &need);
        require(total.has_value(), "pause_host_bytes refused a pausable lane");
        require(*total == need.image_bytes + need.text.pages * need.text.stride +
                              need.backend.pages * need.backend.stride,
                "pause_host_bytes disagrees with the need it reports per allocation");
        require(need.text.stride == text_stride_ && need.backend.stride == backend_stride_,
                "the need does not carry each pool's own Host page stride");
        if (bytes) { *bytes = *total; }
        return need;
    }

    static std::size_t kv_bytes(const PauseHostNeed& need) {
        return need.text.pages * need.text.stride + need.backend.pages * need.backend.stride;
    }

    // Pauses with a snapshot, letting the pause place the backup on the real arena (it does not
    // ask pause_snapshot_fits). Returns the paused request; `kept` says whether the backup placed.
    qwen::ResumeState pause(qwen::SequenceHandle sequence, bool& kept) {
        require(program_.start_pause(sequence, true, nullptr, false), "a pause was refused");
        auto paused = settle();
        require(paused.paused.has_value(), "the pause returned no request");
        kept = paused.paused->has_snapshot();
        return std::move(*paused.paused);
    }

    // The pause keeps its snapshot and takes exactly the Host bytes pause_host_bytes promised, the
    // KV part of them as Host KV.
    qwen::ResumeState pause_takes_exactly(qwen::SequenceHandle sequence, const PauseHostNeed& need,
                                          std::string_view label) {
        const auto before = program_.physical_usage();
        const auto arena_before = arena_.occupied_bytes();
        bool kept   = false;
        auto paused = pause(sequence, kept);
        require(kept, std::string(label) + ": the backup did not place on the real arena");
        const auto after = program_.physical_usage();
        const auto total = need.image_bytes + kv_bytes(need);
        require(arena_.occupied_bytes() - arena_before == total,
                std::string(label) + ": the pause took a different number of Host bytes than "
                                     "pause_host_bytes reported");
        require(after.host_kv_bytes - before.host_kv_bytes == kv_bytes(need),
                std::string(label) + ": the pause took different Host KV bytes than the per-pool "
                                     "need");
        return paused;
    }

    // What the arena looks like, to show a refusal touched nothing.
    struct ArenaState {
        std::vector<FreeRun> runs;
        std::size_t occupied = 0;
        std::size_t reserved = 0;
        bool operator==(const ArenaState&) const = default;
    };
    ArenaState arena_state() const {
        return {free_runs(arena_), arena_.occupied_bytes(), arena_.reserved_bytes()};
    }

    // A refused snapshot pause (require_snapshot) changes nothing, Host or Device.
    void refused_untouched(qwen::SequenceHandle sequence, std::string_view label) {
        const auto usage = program_.physical_usage();
        const auto state = arena_state();
        require(!program_.start_pause(sequence, true, nullptr, true) &&
                    !program_.has_context_transaction(),
                std::string(label) + ": a snapshot pause with no room for its snapshot started");
        const auto now = program_.physical_usage();
        require(now.occupied == usage.occupied && now.host_reserved_bytes == usage.host_reserved_bytes &&
                    now.host_kv_bytes == usage.host_kv_bytes &&
                    now.host_state_slots == usage.host_state_slots && arena_state() == state,
                std::string(label) + ": a refused pause changed the arena or the pools");
    }

    // ------------------------------------------------------------------------------------------

    // The greedy Begin token of `ids` with no pause, the oracle for every restore round trip.
    TokenId reference_begin(const std::vector<TokenId>& ids) {
        auto base           = request(ids);
        const auto sequence = bind(base, 0);
        const auto token    = finish_prefill(sequence);
        abort(sequence);
        expect_empty("the reference run leaked resources");
        return token;
    }

    // Restores `paused` (its snapshot) on `lane`, finishes the prompt and requires the Begin token
    // the request has without a pause: the snapshot round-tripped the KV and the State.
    void restore_matches(const std::vector<TokenId>& ids, qwen::ResumeState& paused,
                         std::uint32_t lane, TokenId expected, std::string_view label,
                         bool history = false) {
        require(paused.has_snapshot(), std::string(label) + ": nothing to restore");
        auto base           = request(ids, history);
        const auto resumed  = bind(base, lane, std::nullopt, &paused);
        const auto token    = finish_prefill(resumed);
        require(token == expected,
                std::string(label) + ": the restored request sampled a different Begin token");
        abort(resumed);
    }

    // 1. A lone request one chunk into its prompt: the need lists the State image and each pool's
    //    pages at that pool's stride, and the pause takes exactly that.
    void per_pool_need(TokenId reference) {
        const auto ids      = make_ids(kPrompt, 1);
        auto base           = request(ids);
        const auto sequence = bind(base, 0);
        prefill(sequence, kChunk);
        std::size_t bytes = 0;
        const auto need   = need_of(sequence, &bytes);
        const auto pages  = qwen::detail::kv_pages_for_frontier(kChunk);
        require(need.image_bytes == image_bytes_, "the need left out the State image");
        require(need.text.pages == pages && need.backend.pages == pages,
                "the need did not count each pool's pages up to the frontier");
        require(program_.pause_snapshot_fits(sequence), "a pause into an empty arena did not fit");
        auto paused = pause_takes_exactly(sequence, need, "a lone request");
        restore_matches(ids, paused, 1, reference, "a lone request");
        expect_empty("the lone-request round trip leaked resources");
    }

    // 2. Mixed strides: free runs of exactly the State image, the larger-stride pool's pages and the
    //    smaller-stride pool's pages. A bound in units of the larger stride loses the last run (and
    //    any remainder of the image run), so it refuses; the placement fits, and so does the pause,
    //    taking every free byte. The snapshot then restores.
    void mixed_strides(TokenId reference) {
        const auto ids      = make_ids(kPrompt, 1);
        auto base           = request(ids);
        const auto sequence = bind(base, 0);
        prefill(sequence, kChunk);
        std::size_t bytes = 0;
        const auto need   = need_of(sequence, &bytes);
        const bool text_big = text_stride_ > backend_stride_;
        const auto& big     = text_big ? need.text : need.backend;
        const auto& small   = text_big ? need.backend : need.text;
        const auto spacer   = std::min(text_stride_, backend_stride_);
        using Kind          = ArenaLayout::Kind;
        // The smaller pool's run first: it is too short for the image and for the larger pool's
        // pages, so first fit sends each allocation to its own run whichever pool goes first.
        require(small.pages * small.stride < image_bytes_ &&
                    small.pages * small.stride < big.pages * big.stride,
                "fixture: the smaller pool's run must be shorter than the other runs");
        ArenaLayout layout(arena_, {{small.pages * small.stride, Kind::Free},
                                    {spacer, Kind::Held},
                                    {image_bytes_, Kind::Free},
                                    {spacer, Kind::Held},
                                    {big.pages * big.stride, Kind::Free},
                                    {spacer, Kind::Held}});
        require(arena_.free_bytes() == bytes, "fixture: the free runs do not add up to the need");
        require(arena_.placeable_bytes(std::max(text_stride_, backend_stride_)) < bytes,
                "fixture: a bound in units of the larger stride must refuse this layout");
        require(program_.pause_snapshot_fits(sequence),
                "a snapshot that fits in runs of each pool's own stride was reported as not fitting");
        auto paused = pause_takes_exactly(sequence, need, "mixed strides");
        require(arena_.free_bytes() == 0, "mixed strides: the pause did not fill the free runs");
        restore_matches(ids, paused, 1, reference, "mixed strides");
        // The restored request finished without history: its Host copy goes with it.
        require(arena_.free_bytes() == bytes, "mixed strides: the snapshot's Host copy stayed");
    }

    // 3. The State image and the pages contend for one run (`image + pages` bytes), the only one
    //    long enough for the image; elsewhere only fragments shorter than any page are free. With
    //    the run exactly as long as both they share it; one arena unit shorter, the free bytes
    //    still cover the need, the image alone and the pages alone would each place, but not both:
    //    the Program says so, the refused pause leaves the arena as it was, and the real pause
    //    cannot place its backup either.
    void image_and_pages_contend(TokenId reference) {
        const auto ids = make_ids(kPrompt, 1);
        using Kind     = ArenaLayout::Kind;
        const auto minimum = std::min(text_stride_, backend_stride_);
        for (const bool short_by_one_unit : {false, true}) {
            const auto label = short_by_one_unit ? "an image run one unit short" : "an exact run";
            auto base           = request(ids);
            const auto sequence = bind(base, 0);
            prefill(sequence, kChunk);
            std::size_t bytes = 0;
            const auto need   = need_of(sequence, &bytes);
            const auto run    = bytes - (short_by_one_unit ? kUnit : 0);
            // Two fragments of (minimum - 1 unit): together more than the unit the run is short of.
            const auto fragment = minimum - kUnit;
            {
                // Held runs keep the fragments apart: adjacent ones would merge.
                ArenaLayout layout(arena_, {{minimum + fragment, Kind::Fragment, fragment},
                                            {minimum, Kind::Held},
                                            {minimum + fragment, Kind::Fragment, fragment},
                                            {minimum, Kind::Held},
                                            {run, Kind::Free},
                                            {minimum, Kind::Held}});
                require(arena_.free_bytes() >= bytes, "fixture: the free bytes must cover the need");
                require(program_.pause_state_image_unplaced(sequence) == 0,
                        "fixture: the State image alone must place");
                PauseHostNeed pages_only = need;
                pages_only.image_bytes   = 0;
                require(pause_snapshot_places(HostArenaModel(arena_), pages_only),
                        "fixture: the pages alone must place");
                const bool fits = program_.pause_snapshot_fits(sequence);
                require(fits == !short_by_one_unit,
                        std::string(label) + ": pause_snapshot_fits gave the wrong answer");
                if (!short_by_one_unit) {
                    auto paused = pause_takes_exactly(sequence, need, label);
                    // Both went into the one run: only the fragments are left free.
                    require(arena_.free_bytes() == 2 * fragment,
                            "the image and the pages did not share their run");
                    restore_matches(ids, paused, 1, reference, label);
                } else {
                    refused_untouched(sequence, label);
                    bool kept         = true;
                    const auto before = arena_state();
                    auto paused       = pause(sequence, kept);
                    require(!kept, "the real pause placed a snapshot the Program said does not fit");
                    require(arena_state() == before,
                            "a pause whose backup could not place kept Host bytes");
                }
            }
            expect_empty(std::string(label) + ": the contention fixture leaked resources");
        }
    }

    // 4. Pages another active reader of the same prefix keeps on the Device need no Host copy:
    //    with the sibling active only the pages past the shared prefix count, in both pools (a
    //    pool's shared pages are the whole pages below its own frontier of the source: MTP's draft
    //    KV stops one token short, so its partial tail page is a private copy); once the sibling is
    //    gone the whole prefix counts again. Each is checked against a real pause, and the
    //    snapshot (whose Host copy leaves the shared pages on the Device) is restored and must
    //    sample the Begin token of a reader of the same source that was never paused; with the
    //    sibling active, the sibling must sample it too after the pause.
    void shared_pages_not_missing() {
        const auto prompt  = make_ids(3 * kChunk, 7);
        const std::vector<TokenId> prefix(prompt.begin(), prompt.begin() + kChunk);
        const auto seed_source = [&] {
            auto seed_base      = request(prefix, true);
            const auto seed     = bind(seed_base, 0);
            (void)finish_prefill(seed, true);
            const auto finished = program_.finish(seed);
            require(finished.checkpoint.has_value(), "the shared prefix was not retained");
            return *finished.checkpoint;
        };
        // The oracle: an unpaused reader of the same source, through the same reuse route.
        TokenId reference = 0;
        {
            const auto source = seed_source();
            auto extension    = request(prompt, true);
            const auto reader = bind(extension, 0, source);
            reference         = finish_prefill(reader);
            abort(reader);
            require(program_.release_checkpoint(source), "the reference prefix did not release");
            expect_empty("the shared-prefix reference leaked resources");
        }
        for (const bool sibling_leaves : {false, true}) {
            const auto label = sibling_leaves ? "the reader alone" : "a reader with a sibling";
            const auto source = seed_source();
            const auto& record = program_.checkpoint(source);
            require(record.frontier == kChunk, "fixture: the shared prefix is not one chunk");
            const std::size_t text_shared = record.frontier / static_cast<std::uint32_t>(kPagedKVPageSize);
            // A reader of an MTP source rewrites the draft KV of the prefix's last token (the MTP
            // layer reads the next token), so it starts its draft KV one token short.
            const std::uint32_t backend_start =
                program_.speculative_backend == SpeculativeBackend::Mtp ? record.frontier - 1U
                                                                        : record.backend_frontier;
            const std::size_t backend_shared =
                backend_start / static_cast<std::uint32_t>(kPagedKVPageSize);
            auto extension    = request(prompt, true);
            const auto first  = bind(extension, 0, source);
            const auto second = bind(extension, 1, source);
            prefill(first, kChunk);
            prefill(second, kChunk);
            if (sibling_leaves) { abort(first); }
            const auto need = need_of(second);
            // Both readers stand at 2 chunks, where each pool's frontier is the prompt's.
            const std::size_t mapped = qwen::detail::kv_pages_for_frontier(2 * kChunk);
            require(need.text.pages == (sibling_leaves ? mapped : mapped - text_shared),
                    std::string(label) + ": shared Main pages were counted wrongly (" +
                        std::to_string(need.text.pages) + ")");
            require(need.backend.pages == (sibling_leaves ? mapped : mapped - backend_shared),
                    std::string(label) + ": shared draft KV pages were counted wrongly (" +
                        std::to_string(need.backend.pages) + ")");
            require(program_.pause_snapshot_fits(second),
                    std::string(label) + ": the pause did not fit an empty arena");
            auto paused = pause_takes_exactly(second, need, label);
            if (!sibling_leaves) {
                // The pause left the shared pages to the sibling; it must still read them intact.
                require(finish_prefill(first) == reference,
                        std::string(label) + ": the sibling sampled a different Begin token after "
                                             "the pause");
            }
            restore_matches(prompt, paused, 1, reference, label, true);
            if (!sibling_leaves) { abort(first); }
            require(program_.release_checkpoint(source), "the shared prefix could not be released");
            expect_empty(std::string(label) + ": the shared-prefix fixture leaked resources");
        }
    }

    // 5. Masked-draft normalization: after a speculative round the draft context trails the
    //    committed frontier, and the frontier has crossed into a page the draft context has not
    //    mapped. The pause appends those features before it takes the snapshot, so the need
    //    counts the unmapped page; the pause takes exactly that. The snapshot then resumes into the
    //    same next token as a request that was never paused.
    void masked_draft_normalization() {
        // A one-page prompt: Begin stands at E = 64 and the first verified token crosses the page.
        const auto ids = make_ids(static_cast<std::uint32_t>(kPagedKVPageSize), 3);
        TokenId expected_next = 0;
        {
            auto base           = request(ids);
            const auto sequence = bind(base, 0);
            (void)finish_prefill(sequence);
            (void)decode(sequence);
            expected_next = decode(sequence, 1).front();
            abort(sequence);
            expect_empty("the normalization reference leaked resources");
        }
        auto base           = request(ids);
        const auto sequence = bind(base, 0);
        (void)finish_prefill(sequence);
        (void)decode(sequence);
        const auto lane   = qwen::detail::ContractAccess::lane(sequence).value;
        const auto& state = program_.sequences[lane];
        const auto mapped = program_.backend_kv_addresses->mapped_pages(*state.kv->backend);
        const auto required = qwen::detail::kv_pages_for_frontier(state.execution_frontier);
        require(state.dflash_context_frontier < state.execution_frontier && required > mapped,
                "fixture: the draft context must trail the frontier across a page boundary (context " +
                    std::to_string(state.dflash_context_frontier) + ", frontier " +
                    std::to_string(state.execution_frontier) + ", mapped " +
                    std::to_string(mapped) + ")");
        const auto need = need_of(sequence);
        require(need.backend.pages == required,
                "the pages normalization appends before the snapshot were left out of the need");
        require(need.text.pages ==
                    qwen::detail::kv_pages_for_frontier(state.text_kv_valid),
                "the Main pages of the need do not cover the committed frontier");
        require(program_.pause_snapshot_fits(sequence), "the normalizing pause did not fit");
        auto paused = pause_takes_exactly(sequence, need, "masked-draft normalization");
        const auto resumed = bind(base, 1, std::nullopt, &paused, qwen::ExecutionUnitKind::Decode);
        require(decode(resumed, 1).front() == expected_next,
                "the normalized snapshot resumed into a different next token");
        abort(resumed);
        expect_empty("the normalization fixture leaked resources");
    }

    // 5b. Normalization with no Device page for it (#358). The draft KV pool is held full, so the
    //     Normalize unit the pause needs cannot be reserved. A snapshot-required pause is refused
    //     with nothing changed and the lane decodes on as if it had never been asked (it used to
    //     start and drop its snapshot). The same pool, full, but with the lane holding a Decode
    //     permit whose growth covers the page: the pause settles that permit before it reserves,
    //     so the pause is made, keeps its snapshot and resumes into the unpaused next token.
    void masked_draft_normalization_without_pages() {
        const auto ids = make_ids(static_cast<std::uint32_t>(kPagedKVPageSize), 3);
        TokenId expected_next = 0;
        {
            auto base           = request(ids);
            const auto sequence = bind(base, 0);
            (void)finish_prefill(sequence);
            (void)decode(sequence);
            expected_next = decode(sequence, 1).front();
            abort(sequence);
            expect_empty("the normalization reference leaked resources");
        }
        auto& pool = program_.backend_kv_pages->physical_pool();
        const auto trailing = [&](qwen::SequenceHandle sequence) {
            const auto& state = program_.sequences[qwen::detail::ContractAccess::lane(sequence).value];
            return state.dflash_context_frontier < state.execution_frontier &&
                   qwen::detail::kv_pages_for_frontier(state.execution_frontier) >
                       program_.backend_kv_addresses->mapped_pages(*state.kv->backend);
        };
        {
            auto base           = request(ids);
            const auto sequence = bind(base, 0);
            (void)finish_prefill(sequence);
            (void)decode(sequence);
            require(trailing(sequence),
                    "fixture: the draft context must trail the frontier across a page boundary");
            auto hold = pool.reserve(pool.available_pages());
            require(hold.has_value() && pool.available_pages() == 0,
                    "fixture: the draft KV pool could not be held full");
            const auto lane = qwen::detail::ContractAccess::lane(sequence).value;
            require(!program_.requests[lane].permit, "fixture: the lane still holds a permit");
            require(program_.pause_snapshot_fits(sequence),
                    "fixture: the snapshot's Host copy must fit, so only the Device page is short");
            require(!program_.pause_normalization_fits(lane),
                    "a Normalize unit with no free draft page was reported as fitting");
            refused_untouched(sequence, "normalization with a full draft pool");
            hold.reset();
            require(decode(sequence, 1).front() == expected_next,
                    "the lane decoded differently after its refused pause");
            abort(sequence);
            expect_empty("the refused-normalization fixture leaked resources");
        }
        {
            auto base           = request(ids);
            const auto sequence = bind(base, 0);
            (void)finish_prefill(sequence);
            (void)decode(sequence);
            require(trailing(sequence),
                    "fixture: the draft context must trail the frontier across a page boundary");
            reserve(sequence, qwen::ExecutionUnitKind::Decode, 8);
            auto hold = pool.reserve(pool.available_pages());
            require(hold.has_value() && pool.available_pages() == 0,
                    "fixture: the draft KV pool could not be held full");
            const auto lane = qwen::detail::ContractAccess::lane(sequence).value;
            require(program_.pause_normalization_fits(lane),
                    "the pages the lane's permit gives back were not counted for normalization");
            require(program_.start_pause(sequence, true, nullptr, true),
                    "a pause whose permit covers its normalization was refused");
            auto paused = settle();
            require(paused.paused && paused.paused->has_snapshot(),
                    "the pause dropped its snapshot");
            hold.reset();
            const auto resumed = bind(base, 1, std::nullopt, &*paused.paused,
                                      qwen::ExecutionUnitKind::Decode);
            require(decode(resumed, 1).front() == expected_next,
                    "the snapshot resumed into a different next token");
            abort(resumed);
            paused.paused.reset();
            expect_empty("the settled-permit normalization fixture leaked resources");
        }
    }

private:
    DeviceContext& device_;
    ProgramImpl& program_;
    qwen::Frontend& frontend_;
    HostContextArena& arena_;
    qwen::PhysicalUsageSnapshot empty_;
    std::size_t text_stride_    = 0;
    std::size_t backend_stride_ = 0;
    std::size_t image_bytes_    = 0;
};

// 6. The snapshot reserve. The general budget is full, so a snapshot fits only inside the reserve,
//    which holds one and not two. The first pause lands there; a second does not fit and its
//    refusal changes nothing. The pause policy's arithmetic on the real counters says the
//    eviction target is beyond the free budget and that releasing the snapshot sitting in the
//    reserve reaches it; after that release the second fits, lands in the reserve and round-trips.
void snapshot_reserve(DeviceContext& device, const qwen::execution::Parameters& parameters,
                      qwen::Frontend& frontend, const EngineOptions& options,
                      std::size_t snapshot_bytes, std::size_t image_bytes) {
    // One snapshot and a half: room for one, never two.
    const auto reserve = round_up(snapshot_bytes + snapshot_bytes / 2);
    const auto budget  = round_up(image_bytes);
    auto rig = make_program(device, parameters, options, budget + reserve, reserve);
    auto& program = *rig.program;
    auto& arena   = *program.host_context_arena;
    PauseFit fit(device, program, frontend);
    require(arena.snapshot_reserve_bytes() == reserve && arena.general_capacity_bytes() == budget,
            "fixture: the Program did not set the reserve it was given");
    const auto ids       = make_ids(kPrompt, 1);
    const auto reference = fit.reference_begin(ids);

    // Fill the general budget, as cached history would.
    auto filler = arena.allocate(budget);
    require(filler.has_value(), "fixture: the general budget could not be filled");
    filler->publish();
    const auto usage_full = program.physical_usage();
    require(usage_full.capacity.host_bytes == budget && usage_full.occupied.host_bytes == budget &&
                usage_full.host_pause_reserve_bytes == reserve &&
                usage_full.host_pause_reserve_occupied_bytes == 0,
            "fixture: the budget is not full with the reserve free");
    require(program.host_placeable_bytes(kUnit) == 0, "fixture: the general budget has room");

    // The first request's snapshot fits only inside the reserve and lands there.
    auto first_base = fit.request(ids);
    const auto first = fit.bind(first_base, 0);
    fit.prefill(first, kChunk);
    std::size_t first_bytes = 0;
    const auto first_need   = fit.need_of(first, &first_bytes);
    require(first_bytes == snapshot_bytes, "fixture: the snapshot is not the size measured before");
    require(program.pause_snapshot_fits(first),
            "a snapshot that fits the free reserve was reported as not fitting");
    require(program.start_pause(first, true, nullptr, true), "a snapshot pause into the reserve was refused");
    auto first_paused = fit.settle();
    require(first_paused.paused && first_paused.paused->has_snapshot(),
            "the reserve pause kept no snapshot");
    std::optional<qwen::ResumeState> first_resume(std::move(*first_paused.paused));
    const auto after_first = program.physical_usage();
    require(after_first.host_pause_reserve_occupied_bytes == first_bytes &&
                after_first.occupied.host_bytes == budget,
            "the snapshot did not land in the reserve");
    (void)first_need;

    // A second request's snapshot does not fit beside it; the refusal changes nothing.
    auto second_base   = fit.request(ids);
    const auto second  = fit.bind(second_base, 0);
    fit.prefill(second, kChunk);
    std::size_t second_bytes = 0;
    const auto second_need   = fit.need_of(second, &second_bytes);
    require(!program.pause_snapshot_fits(second),
            "a second snapshot was reported as fitting a reserve that holds one");
    fit.refused_untouched(second, "a full reserve");

    // The policy's arithmetic on these counters (EngineCore::pause_resident).
    const auto reserve_free_in = [](const qwen::PhysicalUsageSnapshot& seen) {
        return runtime::pause_reserve_free(seen.host_pause_reserve_bytes,
                                           seen.host_pause_reserve_occupied_bytes);
    };
    const auto usage        = program.physical_usage();
    const auto reserve_free = reserve_free_in(usage);
    require(reserve_free == reserve - first_bytes, "the reserve's free bytes are miscounted");
    const auto target = runtime::pause_eviction_target(second_bytes, reserve_free);
    const auto free_budget = usage.capacity.host_bytes - usage.occupied.host_bytes;
    require(target > free_budget,
            "the policy did not ask for eviction of a snapshot that fits only with it");
    require(!runtime::pause_target_reached(free_budget, reserve_free, reserve_free, target),
            "the policy counted the target reached with nothing released");

    // Release the victim in the reserve (the earlier paused request's snapshot).
    require(program.revoke_snapshot(*first_resume), "the reserve snapshot could not be revoked");
    const auto released = program.physical_usage();
    require(released.host_pause_reserve_occupied_bytes == 0 &&
                released.occupied.host_bytes == budget,
            "revoking the reserve snapshot did not free the reserve");
    require(runtime::pause_target_reached(released.capacity.host_bytes - released.occupied.host_bytes,
                                          reserve_free, reserve_free_in(released), target),
            "the policy did not see the target reached after the reserve was freed");
    require(program.pause_snapshot_fits(second),
            "the snapshot did not fit once the reserve was freed");
    require(program.start_pause(second, true, nullptr, true), "the second snapshot pause was refused");
    auto second_paused = fit.settle();
    require(second_paused.paused && second_paused.paused->has_snapshot() &&
                program.physical_usage().host_pause_reserve_occupied_bytes ==
                    PauseFit::kv_bytes(second_need) + second_need.image_bytes,
            "the second snapshot did not land in the reserve");
    fit.restore_matches(ids, *second_paused.paused, 1, reference, "a snapshot from the reserve");
    second_paused.paused.reset();
    first_resume.reset();
    filler.reset();
    fit.expect_empty("the reserve fixture leaked resources");
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (!artifact || !*artifact) {
        std::cout << "SKIP: set NINFER_TEST_ARTIFACT to an explicit .ninfer artifact\n";
        return 77;
    }
    try {
        const std::string_view name = argc >= 2 ? argv[1] : "mtp";
        require(argc <= 2 && (name == "mtp" || name == "dflash"),
                "usage: ninfer_qwen3_5_pause_fit_real_test [mtp|dflash]");
        const bool dflash  = name == "dflash";
        const auto backend = dflash ? SpeculativeBackend::DFlash : SpeculativeBackend::Mtp;
        const auto started = std::chrono::steady_clock::now();
        DeviceContext device;
        models::LoadOptions selected;
        selected.speculative = backend;
        // The masked draft proposes through the optimized head, as the launchers run it.
        if (dflash) { selected.proposal_head = ProposalHead::Optimized; }
        auto model = qwen::load_model(artifact, selected, device);
        qwen::execution::Parameters parameters(*model);
        auto frontend = qwen::make_frontend(model->resources(),
                                            {.vision_enabled = false, .max_context = kContext});
        EngineOptions options;
        options.max_context                      = kContext;
        options.kv_capacity                      = KvCapacityPolicy::explicit_capacity(2 * kContext);
        options.prefill_chunk                    = kChunk;
        options.max_concurrency                  = 2;
        options.kv_cache                         = KvCacheStorage::Fp8E4M3Row256;
        options.use_cuda_graph                   = false;
        options.speculative.backend              = backend;
        options.speculative.draft_tokens         = 3;
        if (dflash) { options.speculative.proposal_head = ProposalHead::Optimized; }
        options.context_cache.enabled            = true;
        options.context_cache.device_state_slots = 2;

        std::size_t snapshot_bytes = 0;
        std::size_t image_bytes    = 0;
        {
            auto rig = make_program(device, parameters, options, 1024ULL << 20, 0);
            PauseFit fit(device, *rig.program, frontend);
            image_bytes          = fit.image_bytes();
            const auto reference = fit.reference_begin(make_ids(kPrompt, 1));
            fit.per_pool_need(reference);
            fit.mixed_strides(reference);
            fit.image_and_pages_contend(reference);
            fit.shared_pages_not_missing();
            if (dflash) {
                fit.masked_draft_normalization();
                fit.masked_draft_normalization_without_pages();
            } else {
                std::cout << "masked-draft normalization needs DFlash: run with `dflash` on an "
                             "artifact that has its drafter\n";
            }
            // The size of the snapshot the reserve case pauses, measured on this Program.
            auto base           = fit.request(make_ids(kPrompt, 1));
            const auto sequence = fit.bind(base, 0);
            fit.prefill(sequence, kChunk);
            (void)fit.need_of(sequence, &snapshot_bytes);
            fit.abort(sequence);
            fit.expect_empty("the measuring request leaked resources");
        }
        snapshot_reserve(device, parameters, frontend, options, snapshot_bytes, image_bytes);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started);
        std::cout << "OK pause fit on real pools (" << seconds.count() << " s)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL pause fit: " << error.what() << '\n';
        return 1;
    }
}
