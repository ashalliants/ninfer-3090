// Written for NInfer-3090 (Mistral 5 NemoChonk concurrency).
//
// The lane logic of the Program NemoChonk, DeepSeek-V4 and Nanbeige share (models/lane_program/program.h), over a fake
// BatchedForward on the host: no GPU, no artifact. The fake's "model" picks each sequence's next token from the
// tokens that sequence has run (a pure function per slot), so a lane decoded beside others must produce exactly the
// tokens it produces alone. Checks:
//   * a decode round of several lanes is one forward call of one-token rows, each row sampled from its own column;
//   * admission binds to the free slot that skips the most prompt tokens (the slot whose held sequence the prompt
//     extends, or one with a checkpoint where the prompts part), else an empty slot, else the one released longest
//     ago; inspect_source and start_binding agree, and a stale price is refused as an invalid source;
//   * a request that opts out of reuse leaves its slot empty; an aborted lane keeps its held sequence;
//   * a cancelled row of a round releases only its lane; a failed forward call releases every row's lane and
//     forgets their held sequences;
//   * prefill steps honour the Engine's step cap, run one lane's chunks while other lanes decode between them, and
//     stop one token short of the prompt's end to leave a checkpoint;
//   * the usage and memory reports count every lane;
//   * with one slot (DeepSeek-V4) the single-lane messages are unchanged;
//   * speculation (a fake draft layer that is wrong every third draft): each lane decodes exactly the tokens it
//     decodes alone, a round is one draft and one verify call, a row licenses its accepted drafts and the sample
//     after them, the forward keeps what the Engine commits (less than licensed included), the budget bounds the
//     drafts, a cancelled or discarded speculative row leaves the slot consistent, and the statistics count it;
//   * n-gram copies (Nanbeige): a round whose last tokens occurred before is one verify call of the copy, any other
//     round a plain run() call, with the same guarantees, and the counters are running totals.

#include "models/lane_program/program.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5 {
// The frontend's test door (declared a friend of PreparedPrompt): a prompt from token ids.
class FrontendTestAccess {
public:
    static PreparedPrompt make(std::vector<TokenId> tokens, bool reusable) {
        auto data               = std::make_unique<PreparedPromptData>();
        data->token_ids         = std::move(tokens);
        data->identity.reusable = reusable;
        return PreparedPrompt(std::move(data));
    }
};
} // namespace ninfer::models::qwen3_5

namespace {

using namespace ninfer;
namespace lp = ninfer::models::lane_program;
using lp::Program;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

bool has(const std::string& message, const char* part) { return message.find(part) != std::string::npos; }

constexpr std::uint32_t kDomain = 64;

// The fake model's next token after `sequence`.
TokenId next_token(const std::vector<TokenId>& sequence) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const TokenId t : sequence) { h = (h ^ static_cast<std::uint64_t>(t)) * 1099511628211ULL; }
    return static_cast<TokenId>(h % kDomain);
}

struct FakeState final : lp::ForwardCheckpoint::State {
    std::vector<TokenId> sequence;
    std::int32_t slot = 0;
    [[nodiscard]] std::size_t device_bytes() const noexcept override { return 1000; }
};

class FakeForward final : public lp::BatchedForward {
public:
    struct Call {
        std::vector<lp::ForwardRow> rows;
        std::vector<std::vector<TokenId>> tokens;
        bool verify = false;
    };

    explicit FakeForward(std::int32_t slots, std::uint32_t drafts = 0)
        : drafts_(drafts), sequences_(static_cast<std::size_t>(slots)), valid_(static_cast<std::size_t>(slots), true) {}

    [[nodiscard]] std::int32_t slots() const noexcept override { return static_cast<std::int32_t>(sequences_.size()); }

    const Tensor& run(std::span<const lp::ForwardRow> rows) override {
        if (rows.empty() || rows.size() > sequences_.size()) { throw std::invalid_argument("fake: row count"); }
        Call call;
        for (const auto& row : rows) {
            auto& sequence = sequences_.at(static_cast<std::size_t>(row.slot));
            if (row.start != 0 && (!valid_[std::size_t(row.slot)] || row.start != static_cast<std::int32_t>(sequence.size()))) {
                throw std::invalid_argument("fake: start is not the slot's position");
            }
            call.rows.push_back(row);
            call.tokens.emplace_back(row.tokens.begin(), row.tokens.end());
        }
        calls.push_back(call);
        if (fail_next) {
            fail_next = false;
            for (const auto& row : rows) { valid_[std::size_t(row.slot)] = false; }
            throw std::runtime_error("fake: device fault");
        }
        logits_.assign(std::size_t(kDomain) * rows.size(), -1.0F);
        for (std::size_t r = 0; r < rows.size(); ++r) {
            auto& sequence = sequences_[std::size_t(rows[r].slot)];
            if (rows[r].start == 0) { sequence.clear(); }
            sequence.insert(sequence.end(), rows[r].tokens.begin(), rows[r].tokens.end());
            valid_[std::size_t(rows[r].slot)] = true;
            logits_[r * kDomain + std::size_t(rule(sequence))] = 1.0F;
        }
        tensor_ = Tensor(logits_.data(), DType::FP32, {static_cast<std::int32_t>(kDomain), static_cast<std::int32_t>(rows.size())});
        return tensor_;
    }

    void read_logits(std::size_t columns, std::uint32_t domain, float* host) override {
        if (domain != kDomain || columns * kDomain > logits_.size()) { throw std::invalid_argument("fake: logits read"); }
        std::copy(logits_.begin(), logits_.begin() + static_cast<std::ptrdiff_t>(columns * kDomain), host);
    }

    void synchronize() override {}

    [[nodiscard]] std::int32_t position(std::int32_t slot) const noexcept override {
        return valid_[std::size_t(slot)] ? static_cast<std::int32_t>(sequences_[std::size_t(slot)].size()) : -1;
    }

    void capture(std::int32_t slot, lp::ForwardCheckpoint& into) override {
        auto state      = std::make_unique<FakeState>();
        state->sequence = sequences_.at(std::size_t(slot));
        state->slot     = slot;
        state->position = static_cast<std::int32_t>(state->sequence.size());
        state->owner    = this;
        into.reset(std::move(state));
        ++captures;
    }

    void restore(std::int32_t slot, const lp::ForwardCheckpoint& from) override {
        const auto* state = from.state_as<FakeState>();
        if (state == nullptr || state->slot != slot) { throw std::invalid_argument("fake: restore of another slot's checkpoint"); }
        sequences_.at(std::size_t(slot)) = state->sequence;
        ++restores;
    }

    [[nodiscard]] std::size_t device_bytes() const noexcept override { return 123; }

    // The fake draft layer: the model's own next tokens, except every third draft it makes, which is off by one.
    [[nodiscard]] std::uint32_t max_drafts() const noexcept override { return drafts_; }

    void draft(std::span<const std::int32_t> slots, std::span<const std::int32_t> next, std::int32_t depth, std::int32_t* out, float* probability) override {
        ++draft_calls;
        draft_depths.push_back(depth);
        for (const std::int32_t slot : slots) { // as the real forward: step k writes the draft layer's position - 1 + k
            if (depth < 1 || position(slot) - 1 + depth - 1 >= max_context) { throw std::invalid_argument("fake: drafts beyond max_context"); }
        }
        for (std::size_t i = 0; i < slots.size(); ++i) {
            std::vector<TokenId> sequence = sequences_.at(std::size_t(slots[i]));
            sequence.push_back(next[i]);
            for (std::int32_t k = 0; k < depth; ++k) {
                TokenId token = next_token(sequence);
                if (++drafted % 3 == 0) { token = (token + 1) % static_cast<TokenId>(kDomain); }
                out[i * std::size_t(depth) + std::size_t(k)] = token;
                if (probability != nullptr) { probability[i * std::size_t(depth) + std::size_t(k)] = draft_probability(k); }
                sequence.push_back(token);
            }
        }
    }

    const Tensor& verify(std::span<const lp::ForwardRow> rows) override {
        Call call;
        std::size_t columns = 0;
        for (const auto& row : rows) {
            if (row.tokens.empty() || row.tokens.size() > drafts_ + 1U || row.start != position(row.slot)) { throw std::invalid_argument("fake: verify row"); }
            call.rows.push_back(row);
            call.tokens.emplace_back(row.tokens.begin(), row.tokens.end());
            columns += row.tokens.size();
        }
        call.verify = true;
        calls.push_back(call);
        logits_.assign(std::size_t(kDomain) * columns, -1.0F);
        std::size_t column = 0;
        for (const auto& row : rows) {
            auto& sequence = sequences_[std::size_t(row.slot)];
            verified_[row.slot] = static_cast<std::int32_t>(row.tokens.size());
            for (const TokenId token : row.tokens) {
                sequence.push_back(token);
                logits_[column++ * kDomain + std::size_t(rule(sequence))] = 1.0F;
            }
        }
        tensor_ = Tensor(logits_.data(), DType::FP32, {static_cast<std::int32_t>(kDomain), static_cast<std::int32_t>(columns)});
        return tensor_;
    }

    void keep(std::int32_t slot, std::int32_t kept) override {
        const auto row = verified_.find(slot);
        if (row == verified_.end() || kept < 1 || kept > row->second) { throw std::invalid_argument("fake: keep"); }
        auto& sequence = sequences_[std::size_t(slot)];
        sequence.resize(sequence.size() - std::size_t(row->second - kept));
        verified_.erase(row);
        kept_columns.push_back(kept);
    }

    std::vector<Call> calls;
    int draft_calls       = 0;
    std::vector<std::int32_t> draft_depths;
    std::int32_t max_context = 1 << 30;
    std::function<float(std::int32_t)> draft_probability = [](std::int32_t) { return 1.0F; }; // of draft k
    std::uint64_t drafted = 0;
    std::function<TokenId(const std::vector<TokenId>&)> rule = next_token; // the text run() and verify() continue with
    std::vector<std::int32_t> kept_columns;
    bool fail_next   = false;
    int captures     = 0;
    int restores     = 0;

private:
    std::uint32_t drafts_ = 0;
    std::map<std::int32_t, std::int32_t> verified_; // slot -> its last verify row's length, until keep()
    std::vector<std::vector<TokenId>> sequences_;
    std::vector<bool> valid_;
    std::vector<float> logits_;
    Tensor tensor_;
};

lp::ProgramOptions options(std::uint32_t chunk = 4, std::string name = "NemoChonk", std::uint32_t drafts = 0) {
    lp::ProgramOptions out;
    out.draft_tokens         = drafts;
    out.adaptive_drafting    = false; // speculation(): every round drafts; draft_policy() covers the choice
    out.max_context          = 256;
    out.prefill_chunk        = chunk;
    out.token_domain         = kDomain;
    out.model_name           = std::move(name);
    out.checkpoints_per_lane = 2;
    return out;
}

runtime::ResolvedExecutionOptions execution(std::uint32_t output = 32, bool reuse = true) {
    runtime::ResolvedExecutionOptions out;
    out.requested_output_tokens = output;
    out.allow_prefix_reuse      = reuse;
    out.sampling.temperature    = 0.0F; // greedy: the fake's peak
    return out;
}

// The Engine's side of one request, reduced to what the Program sees.
struct Driver {
    Program& program;
    FakeForward& forward;

    struct Admitted {
        lp::SequenceHandle sequence;
        std::uint32_t reused = 0;
        std::vector<TokenId> history; // the prompt, then every committed token
    };

    std::optional<Admitted> admit(const std::vector<TokenId>& prompt, std::uint32_t lane, bool reuse = true, const ResolvedSamplingParameters* sampling = nullptr) {
        auto wanted = execution(32, reuse);
        if (sampling != nullptr) { wanted.sampling = *sampling; }
        auto base   = program.plan_request(models::qwen3_5::FrontendTestAccess::make(prompt, true), wanted);
        auto source = program.inspect_source(base, std::nullopt);
        if (!source) { return std::nullopt; }
        auto bound = program.start_binding(base, runtime::LaneId{lane}, *source);
        if (!bound) { return std::nullopt; }
        auto progress = program.poll_context({});
        if (!progress.published || !progress.sequence) { return std::nullopt; }
        return Admitted{*progress.sequence, source->reused_tokens, prompt};
    }

    // Runs the prompt to its first token (committed) and returns it. `cap`: the Engine's step cap.
    TokenId prefill(Admitted& a, std::uint32_t cap = 0, std::vector<std::uint32_t>* widths = nullptr) {
        for (;;) {
            auto progress = program.advance_prefill(a.sequence, nullptr, nullptr, cap);
            if (widths != nullptr) { widths->push_back(progress.processed_prompt_tokens); }
            if (!progress.complete) { continue; }
            const TokenId token = progress.pending->tokens()[0];
            const runtime::CommitDecision decision{.accepted_tokens = 1};
            auto result = program.commit(std::move(*progress.pending), std::span(&decision, 1));
            check(result.rows[0].disposition == runtime::CommitDisposition::Active, "the first token commits");
            a.history.push_back(token);
            return token;
        }
    }

    // One decode round over `lanes`; `decisions` default to one accepted, non-terminal token each.
    std::vector<TokenId> round(std::vector<Admitted*> lanes, std::vector<runtime::CommitDecision> decisions = {}) {
        std::vector<lp::SequenceHandle> sequences;
        std::vector<runtime::RoundBudget> budgets;
        for (auto* a : lanes) {
            sequences.push_back(a->sequence);
            budgets.push_back({.generated_tokens_remaining = 100});
        }
        auto pending = program.decode(sequences, budgets);
        std::vector<TokenId> tokens(pending.tokens().begin(), pending.tokens().end());
        if (decisions.empty()) { decisions.assign(lanes.size(), runtime::CommitDecision{.accepted_tokens = 1}); }
        (void)program.commit(std::move(pending), decisions);
        for (std::size_t r = 0; r < lanes.size(); ++r) {
            if (decisions[r].accepted_tokens == 1) { lanes[r]->history.push_back(tokens[r]); }
        }
        return tokens;
    }

    // The last token committed, then finished.
    void finish(Admitted& a) {
        std::vector<lp::SequenceHandle> sequences{a.sequence};
        std::vector<runtime::RoundBudget> budgets{{.generated_tokens_remaining = 1}};
        auto pending = program.decode(sequences, budgets);
        a.history.push_back(pending.tokens()[0]);
        const runtime::CommitDecision decision{.accepted_tokens = 1, .terminal = true};
        auto result = program.commit(std::move(pending), std::span(&decision, 1));
        check(result.rows[0].disposition == runtime::CommitDisposition::Finishable, "a terminal token makes the row finishable");
        check(program.finish(a.sequence).status == runtime::ConsumeStatus::Consumed, "finish releases the lane");
    }

    // The slot a call's single row ran on.
    std::int32_t last_slot() const { return forward.calls.back().rows.front().slot; }
};

std::vector<TokenId> sequence(TokenId first, std::size_t n) {
    std::vector<TokenId> out;
    for (std::size_t i = 0; i < n; ++i) { out.push_back(static_cast<TokenId>((first + 7 * i) % kDomain)); }
    return out;
}

// The tokens a sequence produces alone: the fake's rule applied to its own history.
std::vector<TokenId> alone(std::vector<TokenId> history, std::size_t n) {
    std::vector<TokenId> out;
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back(next_token(history));
        history.push_back(out.back());
    }
    return out;
}

void batched_decode() {
    FakeForward forward(4);
    Program program(forward, options());
    Driver d{program, forward};
    check(program.lanes() == 4, "one lane per forward slot");
    auto a = *d.admit(sequence(1, 9), 0);
    auto b = *d.admit(sequence(2, 5), 1);
    auto c = *d.admit(sequence(3, 13), 2);
    const auto expect_a = alone(a.history, 6), expect_b = alone(b.history, 6), expect_c = alone(c.history, 6);
    std::vector<TokenId> got_a{d.prefill(a)}, got_b{d.prefill(b)}, got_c{d.prefill(c)};
    for (int i = 0; i < 5; ++i) {
        const std::size_t before = forward.calls.size();
        const auto tokens        = d.round({&a, &b, &c});
        check(forward.calls.size() == before + 1, "a decode round is one forward call");
        const auto& call = forward.calls.back();
        check(call.rows.size() == 3 && std::all_of(call.rows.begin(), call.rows.end(), [](const auto& row) { return row.tokens.size() == 1; }),
              "a decode round has one one-token row per lane");
        got_a.push_back(tokens[0]);
        got_b.push_back(tokens[1]);
        got_c.push_back(tokens[2]);
    }
    check(got_a == expect_a && got_b == expect_b && got_c == expect_c, "each lane decodes beside the others exactly as alone");
    // A round of a subset, in another order.
    const auto tokens = d.round({&c, &a});
    check(tokens[0] == next_token(std::vector<TokenId>(c.history.begin(), c.history.end() - 1)) &&
              tokens[1] == next_token(std::vector<TokenId>(a.history.begin(), a.history.end() - 1)),
          "rows map to their own columns in any order");
    const auto usage = program.physical_usage();
    check(usage.capacity.state_slots == 4 && usage.occupied.state_slots == 3, "usage counts every lane and the occupied ones");
    check(program.memory_summary().kv_capacity == 4 * 256, "the memory summary counts every lane's context");
    check(has(refusal([&] {
              std::vector<lp::SequenceHandle> twice{a.sequence, a.sequence};
              std::vector<runtime::RoundBudget> budgets(2, {.generated_tokens_remaining = 1});
              (void)program.decode(twice, budgets);
          }),
              "twice"),
          "a round naming a lane twice is refused");
}

void admission_prefers_reuse() {
    FakeForward forward(3);
    Program program(forward, options(8));
    Driver d{program, forward};
    // Three sessions, each on its own slot, then all finish (their sequences stay held).
    std::vector<Driver::Admitted> sessions;
    std::map<int, std::int32_t> slot_of;
    for (int i = 0; i < 3; ++i) {
        sessions.push_back(*d.admit(sequence(TokenId(10 + i), 20), std::uint32_t(i)));
        d.prefill(sessions.back());
        slot_of[i] = d.last_slot();
        d.round({&sessions.back()});
        d.finish(sessions.back());
    }
    check(slot_of[0] != slot_of[1] && slot_of[1] != slot_of[2] && slot_of[0] != slot_of[2], "three sessions take three slots");

    // Session 1's follow-up turn: its whole conversation so far and a new message. Admitted on Engine lane 0, it
    // binds to session 1's slot and skips everything that slot holds (the history less the last sampled token, which
    // the forward never ran).
    std::vector<TokenId> follow = sessions[1].history;
    for (TokenId t : sequence(40, 6)) { follow.push_back(t); }
    auto f = *d.admit(follow, 0);
    const std::uint32_t held = static_cast<std::uint32_t>(sessions[1].history.size() - 1);
    check(f.reused == held, "the follow-up reuses its session's held sequence");
    const std::size_t before = forward.calls.size();
    d.prefill(f);
    check(forward.calls.at(before).rows.front().slot == slot_of[1] && forward.calls.at(before).rows.front().start == static_cast<std::int32_t>(held),
          "it runs on that slot from the held position");
    check(alone(std::vector<TokenId>(f.history.begin(), f.history.end() - 1), 1).front() == f.history.back(),
          "the reused state gives the first token the whole prompt would");
    d.finish(f);

    // Session 0 retried with a different last message: the prompts agree up to the checkpoint at the old prompt's
    // end less its last token, which is restored.
    std::vector<TokenId> retry(sessions[0].history.begin(), sessions[0].history.begin() + 19);
    retry.push_back(63);
    retry.push_back(62);
    const int restores = forward.restores;
    auto r = *d.admit(retry, 2);
    check(r.reused == 19 && forward.restores == restores + 1, "a prompt that parts at the last prompt's end restores the checkpoint there");
    d.prefill(r);
    check(d.last_slot() == slot_of[0], "on session 0's slot");
    d.finish(r);

    // A prompt matching nothing takes the slot released longest ago (session 2's), keeping the others.
    auto n = *d.admit(sequence(50, 10), 1);
    check(n.reused == 0, "a new conversation reuses nothing");
    d.prefill(n);
    check(d.last_slot() == slot_of[2], "it replaces the slot released longest ago");
    d.finish(n);

    // A stale price: the Engine priced a source with reuse, then a slot changed; binding refuses the source.
    auto base   = program.plan_request(models::qwen3_5::FrontendTestAccess::make(follow, true), execution());
    auto source = program.inspect_source(base, std::nullopt);
    check(source && source->reused_tokens > 0, "the follow-up prices reuse");
    source->reused_tokens += 1;
    const auto bound = program.start_binding(base, runtime::LaneId{0}, *source);
    check(!bound && !bound.source_valid, "a source priced on other held sequences is refused, not bound");
    check(!program.has_context_transaction(), "and nothing is left binding");
}

void empty_slot_first_and_opt_out() {
    FakeForward forward(3);
    Program program(forward, options(16));
    Driver d{program, forward};
    auto a = *d.admit(sequence(1, 6), 0);
    d.prefill(a);
    const std::int32_t slot_a = d.last_slot();
    d.finish(a);
    // With two empty slots and one held, a new conversation takes an empty one.
    auto b = *d.admit(sequence(30, 6), 0);
    d.prefill(b);
    check(d.last_slot() != slot_a, "an empty slot goes before a held one");
    d.finish(b);
    // An opt-out request (allow_prefix_reuse off) reuses nothing, even of a slot that holds its prompt, and leaves its
    // slot empty: the same conversation sent again (reuse on) finds nothing held.
    auto c = *d.admit(a.history, 0, false);
    check(c.reused == 0, "an opt-out request reuses nothing");
    d.prefill(c);
    check(d.last_slot() != slot_a, "nor does it take the slot that holds its prompt (the empty one goes first)");
    d.finish(c);
    auto again = *d.admit(c.history, 1);
    check(again.reused == a.history.size() - 1, "slot a still holds its sequence; the opt-out request's slot holds nothing");
    d.prefill(again);
    check(d.last_slot() == slot_a, "so the resend binds to slot a");
    d.finish(again);
}

void cancellation_and_failure() {
    FakeForward forward(3);
    Program program(forward, options(16));
    Driver d{program, forward};
    auto a = *d.admit(sequence(1, 6), 0);
    auto b = *d.admit(sequence(2, 6), 1);
    auto c = *d.admit(sequence(3, 6), 2);
    d.prefill(a);
    d.prefill(b);
    d.prefill(c);
    // Row 1 cancelled in a round: only its lane is released.
    (void)d.round({&a, &b, &c}, {{.accepted_tokens = 1}, {.terminal = true, .cancelled = true}, {.accepted_tokens = 1}});
    check(program.physical_usage().occupied.state_slots == 2, "a cancelled row releases its lane only");
    check(has(refusal([&] { (void)program.advance_prefill(b.sequence); }), "unknown or released"), "the cancelled sequence is stale");
    d.round({&a, &c});

    // An abort keeps the lane's held sequence: the same conversation comes back and reuses it.
    check(program.abort(a.sequence).status == runtime::ConsumeStatus::Consumed, "abort releases a decoding lane");
    std::vector<TokenId> resend = a.history;
    resend.push_back(5);
    auto a2 = *d.admit(resend, 0);
    check(a2.reused == a.history.size() - 1, "an aborted lane's sequence is reused");
    d.prefill(a2);

    // A forward fault in a round releases every row's lane and forgets what they held.
    forward.fail_next = true;
    std::vector<lp::SequenceHandle> rows{a2.sequence, c.sequence};
    std::vector<runtime::RoundBudget> budgets(2, {.generated_tokens_remaining = 4});
    check(has(refusal([&] { (void)program.decode(rows, budgets); }), "device fault"), "the fault reaches the Engine");
    check(program.physical_usage().occupied.state_slots == 0, "every row's lane is released");
    auto after = *d.admit(resend, 0);
    check(after.reused == 0, "nothing of a faulted slot is reused");
    d.prefill(after);
    program.fail_all_cleanup();
    check(program.physical_usage().occupied.state_slots == 0, "cleanup releases everything");
}

void prefill_steps() {
    FakeForward forward(2);
    Program program(forward, options(8));
    Driver d{program, forward};
    auto a = *d.admit(sequence(1, 6), 0);
    d.prefill(a);
    // Lane 1's 21-token prompt in steps while lane 0 decodes between them (the Engine's interleaving): each step is
    // one single-row call, the cap cuts a step and says so, and the last step stops one token short of the end.
    auto b = *d.admit(sequence(9, 21), 1);
    std::vector<std::uint32_t> widths;
    bool capped = false;
    const int captures = forward.captures;
    for (;;) {
        auto progress = program.advance_prefill(b.sequence, nullptr, nullptr, widths.empty() ? 3U : 0U);
        widths.push_back(progress.processed_prompt_tokens);
        if (widths.size() == 1) { capped = progress.cap_applied; }
        check(forward.calls.back().rows.size() == 1 && forward.calls.back().rows.front().tokens.size() == progress.processed_prompt_tokens,
              "a prefill step is one single-row call");
        if (progress.complete) {
            const runtime::CommitDecision decision{.accepted_tokens = 1};
            b.history.push_back(progress.pending->tokens()[0]);
            (void)program.commit(std::move(*progress.pending), std::span(&decision, 1));
            break;
        }
        d.round({&a}); // the decoding lane keeps going between the steps
    }
    check(widths.front() == 3 && capped, "the Engine's cap cuts a step and is reported");
    check(widths == std::vector<std::uint32_t>({3, 8, 8, 1, 1}), "chunks of 8, the last stopping one short of the end");
    check(forward.captures == captures + 1, "the state one short of the end is saved");
    check(b.history.back() == alone(sequence(9, 21), 1).front(), "the prompt's first token is the whole prompt's");
    check(a.history.size() == 7 + 4, "lane 0 decoded a token between each step");
}

void single_lane_messages() {
    FakeForward forward(1);
    Program program(forward, options(16, "DeepSeek-V4.1-Flash"));
    Driver d{program, forward};
    auto a = *d.admit(sequence(1, 6), 0);
    auto base   = program.plan_request(models::qwen3_5::FrontendTestAccess::make(sequence(2, 4), true), execution());
    auto source = program.inspect_source(base, std::nullopt);
    check(source && source->reused_tokens == 0, "a waiting request still prices a root source");
    check(refusal([&] { (void)program.start_binding(base, runtime::LaneId{0}, *source); }) ==
              "DeepSeek-V4.1-Flash: binding on a busy lane (it serves one request at a time)",
          "the single-lane binding message is unchanged");
    d.prefill(a);
    std::vector<lp::SequenceHandle> two{a.sequence, a.sequence};
    std::vector<runtime::RoundBudget> budgets(2, {.generated_tokens_remaining = 1});
    check(refusal([&] { (void)program.decode(two, budgets); }) == "DeepSeek-V4.1-Flash: a decode round has one row (one lane)",
          "the single-lane decode message is unchanged");
    check(program.physical_usage().capacity.state_slots == 1 && program.memory_summary().kv_capacity == 256, "one lane's capacity");

    FakeForward pair(2);
    Program two_lanes(pair, options(16));
    Driver p{two_lanes, pair};
    (void)*p.admit(sequence(1, 4), 0);
    (void)*p.admit(sequence(2, 4), 1);
    auto third_base = two_lanes.plan_request(models::qwen3_5::FrontendTestAccess::make(sequence(3, 4), true), execution());
    auto third      = two_lanes.inspect_source(third_base, std::nullopt);
    check(has(refusal([&] { (void)two_lanes.start_binding(third_base, runtime::LaneId{0}, *third); }), "every lane busy"),
          "binding with every lane busy is refused");
}

// One speculative round over `lanes`, each committing all its licensed tokens unless `accept` says fewer.
std::vector<std::vector<TokenId>> spec_round(Driver& d, std::vector<Driver::Admitted*> lanes, std::vector<std::uint32_t> accept = {},
                                             std::uint32_t budget = 100) {
    std::vector<lp::SequenceHandle> sequences;
    std::vector<runtime::RoundBudget> budgets;
    for (auto* a : lanes) {
        sequences.push_back(a->sequence);
        budgets.push_back({.generated_tokens_remaining = budget});
    }
    auto pending = d.program.decode(sequences, budgets);
    std::vector<std::vector<TokenId>> licensed;
    std::vector<runtime::CommitDecision> decisions;
    for (std::size_t r = 0; r < lanes.size(); ++r) {
        const std::int32_t count = pending.row_counts().empty() ? 1 : pending.row_counts()[r];
        const auto row           = pending.tokens().subspan(r * pending.row_stride(), std::size_t(count));
        licensed.emplace_back(row.begin(), row.end());
        const std::uint32_t take = accept.empty() ? std::uint32_t(count) : std::min(accept[r], std::uint32_t(count));
        decisions.push_back({.accepted_tokens = take});
        lanes[r]->history.insert(lanes[r]->history.end(), row.begin(), row.begin() + take);
    }
    (void)d.program.commit(std::move(pending), decisions);
    return licensed;
}

void speculation() {
    FakeForward forward(3, 3);
    check(has(refusal([&] { Program too_many(forward, options(8, "NemoChonk", 4)); }), "takes 3"), "more drafts than the forward takes are refused");
    Program program(forward, options(8, "NemoChonk", 3));
    Driver d{program, forward};
    auto a = *d.admit(sequence(1, 9), 0);
    auto b = *d.admit(sequence(2, 5), 1);
    const auto expect_a = alone(a.history, 40), expect_b = alone(b.history, 40);
    d.prefill(a);
    d.prefill(b);
    std::size_t licensed_total = 0, rounds = 0, short_rows = 0;
    while (a.history.size() < 9 + 30 && b.history.size() < 5 + 30) {
        const std::size_t calls = forward.calls.size();
        const int drafts        = forward.draft_calls;
        const auto licensed     = spec_round(d, {&a, &b});
        check(forward.calls.size() == calls + 1 && forward.calls.back().verify && forward.draft_calls == drafts + 1,
              "a speculative round is one draft call and one verify call");
        check(forward.calls.back().tokens[0].size() == 4 && forward.calls.back().tokens[1].size() == 4, "each row carries three drafts");
        for (const auto& row : licensed) {
            licensed_total += row.size();
            short_rows += row.size() < 4 ? 1 : 0;
        }
        ++rounds;
    }
    const auto prefix = [](const std::vector<TokenId>& history, std::size_t prompt) { return std::vector<TokenId>(history.begin() + std::ptrdiff_t(prompt), history.end()); };
    const auto got_a = prefix(a.history, 9), got_b = prefix(b.history, 5);
    check(std::equal(got_a.begin(), got_a.end(), expect_a.begin()) && std::equal(got_b.begin(), got_b.end(), expect_b.begin()),
          "each lane decodes exactly what it decodes alone");
    check(licensed_total > 2 * rounds && short_rows > 0, "rows license several tokens, and a wrong draft ends a row early");
    check(forward.position(d.last_slot()) >= 0, "the slots stay valid");

    // The Engine commits fewer than licensed (a stop string): the forward keeps that many columns.
    forward.kept_columns.clear();
    (void)spec_round(d, {&a}, {1});
    check(forward.kept_columns == std::vector<std::int32_t>{1}, "one committed token keeps one column");
    const auto next = spec_round(d, {&a});
    check(next.front().front() == alone(std::vector<TokenId>(a.history.begin(), a.history.end() - std::ptrdiff_t(next.front().size())), 1).front(),
          "and the next round continues from the committed token");

    // The budget bounds the drafts: two tokens left, one draft.
    (void)spec_round(d, {&b}, {}, 2);
    check(forward.calls.back().tokens[0].size() == 2, "a row drafts at most the budget less one");
    (void)spec_round(d, {&b}, {}, 1);
    check(forward.calls.back().tokens[0].size() == 1, "one token of budget: no drafts");

    // Unsure drafts are not verified: the row ends before the first whose joint probability falls below 0.4.
    forward.draft_probability = [](std::int32_t k) { return k == 0 ? 0.9F : 0.5F; }; // joint 0.9, 0.45, 0.225
    (void)spec_round(d, {&b});
    check(forward.calls.back().tokens[0].size() == 3, "drafts end where their joint probability falls below the limit");
    forward.draft_probability = [](std::int32_t) { return 0.39F; };
    const auto unsure = spec_round(d, {&b});
    check(forward.calls.back().tokens[0].size() == 1 && unsure.front().size() == 1, "an unsure first draft leaves a plain row");
    check(b.history == [&] {
        std::vector<TokenId> all(b.history.begin(), b.history.begin() + 5);
        const auto rest = alone(all, b.history.size() - 5);
        all.insert(all.end(), rest.begin(), rest.end());
        return all;
    }(), "and the text stays what the lane decodes alone");
    forward.draft_probability = [](std::int32_t) { return 1.0F; };

    // A cancelled speculative row keeps its first column, so its held sequence is reused by a follow-up.
    std::vector<lp::SequenceHandle> one{b.sequence};
    std::vector<runtime::RoundBudget> budget{{.generated_tokens_remaining = 100}};
    auto pending = program.decode(one, budget);
    const runtime::CommitDecision cancel{.terminal = true, .cancelled = true};
    (void)program.commit(std::move(pending), std::span(&cancel, 1));
    std::vector<TokenId> follow = b.history;
    follow.push_back(5);
    auto f = *d.admit(follow, 1);
    check(f.reused == b.history.size(), "a cancelled speculative row's slot holds its sequence up to the committed tokens");
    d.prefill(f);
    check(f.history.back() == alone(follow, 1).front(), "and the reused state is right");

    // A discarded speculative round (abort_pending) forgets the slot's sequence: its state ran past it.
    auto discarded = program.decode(std::vector<lp::SequenceHandle>{f.sequence}, budget);
    check(program.abort_pending(std::move(discarded)).status == runtime::ConsumeStatus::Consumed, "a pending speculative round discards");
    follow = f.history;
    follow.push_back(6);
    auto g = *d.admit(follow, 1);
    check(g.reused == 0, "nothing of a discarded speculative row's slot is reused");

    // The statistics: finish reports the request's rounds, drafts and acceptances.
    d.prefill(g);
    (void)spec_round(d, {&g});
    std::vector<lp::SequenceHandle> last{g.sequence};
    auto final_round = program.decode(last, budget);
    const runtime::CommitDecision terminal{.accepted_tokens = 1, .terminal = true};
    const auto committed = program.commit(std::move(final_round), std::span(&terminal, 1));
    check(committed.rows[0].speculative_counters.rounds == 2 && committed.rows[0].speculative_counters.drafted_tokens == 6,
          "the commit counts the request's speculative rounds and drafts");
    const auto finished = program.finish(g.sequence);
    check(finished.speculative.enabled && finished.speculative.backend == SpeculativeBackend::Mtp && finished.speculative.draft_window == 3 &&
              finished.speculative.rounds == 2 && finished.speculative.accepted_per_position.size() == 3,
          "finish reports the request's speculation");
}

// Four drafts up to the last position of the context, alone and beside a row with room left: every draft call stays inside
// the context (the forward refuses one that does not), and each lane's text is what it decodes alone.
void drafts_at_the_context_limit() {
    for (const bool beside : {false, true}) {
        FakeForward forward(2, 4);
        forward.max_context = 24;
        auto limited        = options(8, "NemoChonk", 4);
        limited.max_context = 24;
        Program program(forward, limited);
        Driver d{program, forward};
        auto a = *d.admit(sequence(1, 13), 0);
        auto b = *d.admit(sequence(2, 3), 1);
        const auto expect_a = alone(a.history, 24), expect_b = alone(b.history, 24);
        d.prefill(a);
        d.prefill(b);
        while (a.history.size() <= 24) { // the state holds one token less than the history
            (void)spec_round(d, beside ? std::vector<Driver::Admitted*>{&a, &b} : std::vector<Driver::Admitted*>{&a}, beside ? std::vector<std::uint32_t>{1, 1} : std::vector<std::uint32_t>{1});
        }
        check(a.history.size() == 25 && std::equal(a.history.begin() + 13, a.history.end(), expect_a.begin()), "a lane decodes to its last position");
        check(std::equal(b.history.begin() + 3, b.history.end(), expect_b.begin()), "and the lane beside it decodes its own text");
        check(forward.draft_depths.front() == 4 && std::ranges::min(forward.draft_depths) == 1 && forward.draft_depths.back() == (beside ? 4 : 1),
              "the draft calls shrink to what the context leaves, until the full lane drafts no more");
    }
    // The budget shrinks the call too: no step is run that no row can use.
    FakeForward forward(1, 4);
    Program program(forward, options(8, "NemoChonk", 4));
    Driver d{program, forward};
    auto a = *d.admit(sequence(1, 9), 0);
    d.prefill(a);
    (void)spec_round(d, {&a}, {}, 3);
    check(forward.draft_depths.back() == 2, "three tokens of budget: two draft steps");
}

// With the adaptive choice only a lone row drafts: two rows decode plainly, and the row left over drafts again.
void drafting_rows() {
    FakeForward forward(2, 2);
    auto adaptive              = options(8, "NemoChonk", 2);
    adaptive.adaptive_drafting = true;
    Program program(forward, adaptive);
    Driver d{program, forward};
    auto a = *d.admit(sequence(1, 9), 0);
    auto b = *d.admit(sequence(2, 5), 1);
    d.prefill(a);
    d.prefill(b);
    (void)spec_round(d, {&a, &b});
    check(forward.draft_calls == 0, "two rows do not draft");
    (void)spec_round(d, {&a});
    check(forward.draft_calls == 1, "one row does");
}

// Text of period 20 but for one odd token at position 65: copies of an earlier period are right everywhere else.
TokenId periodic(std::size_t position) { return position == 65 ? 63 : static_cast<TokenId>(1 + position % 20); }

std::vector<TokenId> periodic_text(std::size_t n) {
    std::vector<TokenId> out;
    for (std::size_t p = 0; p < n; ++p) { out.push_back(periodic(p)); }
    return out;
}

// N-gram copies on one lane: a hit is one verify call, a miss one run() call (the forward's CUDA graph), the forward keeps
// what is committed, and the counters are the request's running totals (the Engine subtracts what it saw before).
void ngram_copies() {
    auto copying               = options(32, "Nanbeige");
    copying.ngram_draft_tokens = 15;
    copying.max_context        = 128;
    FakeForward forward(1, 63);
    forward.rule = [](const std::vector<TokenId>& sequence) { return periodic(sequence.size()); };
    Program program(forward, copying);
    Driver d{program, forward};
    lp::CommitRowResult row;
    std::uint64_t copies = 0, drafted = 0, accepted = 0; // what the verify calls so far amount to
    // One round: its licensed tokens, of which `take` are committed.
    const auto round = [&](Driver::Admitted& a, std::uint32_t take = 100, std::uint32_t budget = 100) {
        const std::vector<lp::SequenceHandle> one{a.sequence};
        const std::vector<runtime::RoundBudget> budgets{{.generated_tokens_remaining = budget}};
        auto pending     = program.decode(one, budgets);
        const auto count = pending.row_counts().empty() ? 1 : pending.row_counts()[0];
        const std::vector<TokenId> licensed(pending.tokens().begin(), pending.tokens().begin() + count);
        if (forward.calls.back().verify) {
            ++copies;
            drafted += forward.calls.back().tokens[0].size() - 1;
            accepted += licensed.size() - 1;
        }
        take = std::min(take, static_cast<std::uint32_t>(count));
        const runtime::CommitDecision decision{.accepted_tokens = take};
        row = program.commit(std::move(pending), std::span(&decision, 1)).rows[0];
        a.history.insert(a.history.end(), licensed.begin(), licensed.begin() + take);
        return licensed;
    };
    const auto last_width = [&] { return forward.calls.back().tokens[0].size(); };

    auto a = *d.admit(periodic_text(60), 0);
    d.prefill(a);
    // The copy's fifth draft is wrong: four are accepted, and the target's own token ends the row.
    check(round(a) == std::vector<TokenId>{2, 3, 4, 5, 63} && forward.calls.back().verify && last_width() == 16, "a repeated text verifies a copy of 15 drafts");
    check(forward.kept_columns == std::vector<std::int32_t>{5}, "and keeps the accepted drafts' columns");
    check(row.speculative_counters.ngram_rounds == 1 && row.speculative_counters.ngram_drafted_tokens == 15 && row.speculative_counters.ngram_accepted_tokens == 4,
          "the copy round is counted");
    int plain = 0;
    while (a.history.size() < 100) { // the twelve tokens after the odd one, then the first match
        const auto licensed = round(a);
        if (forward.calls.back().verify) { break; }
        check(licensed.size() == 1 && last_width() == 1, "a round without a match is a plain one-token run");
        ++plain;
    }
    check(plain == 12 && forward.calls.back().verify, "copies wait for twelve matching tokens");
    const auto totals = row.speculative_counters;
    check(copies == 2 && totals.rounds == 2 && totals.drafted_tokens == drafted && totals.accepted_tokens == accepted && totals.ngram_rounds == 2 &&
              totals.ngram_drafted_tokens == drafted && totals.ngram_accepted_tokens == accepted,
          "the counters are running totals over the request");

    // The Engine commits three of the licensed tokens.
    forward.kept_columns.clear();
    check(round(a, 3).size() == 16 && forward.kept_columns == std::vector<std::int32_t>{3}, "a partial commit keeps its columns only");
    (void)round(a, 100, 3);
    check(last_width() == 3, "a copy drafts at most the budget less one");
    (void)round(a, 100, 1);
    check(!forward.calls.back().verify, "one token of budget: a plain round");
    check(a.history == periodic_text(a.history.size()), "the text is the one plain decoding gives");

    // A cancelled copy round leaves the slot at the committed tokens, so a follow-up reuses them.
    auto pending = program.decode(std::vector<lp::SequenceHandle>{a.sequence}, std::vector<runtime::RoundBudget>{{.generated_tokens_remaining = 100}});
    check(forward.calls.back().verify, "the cancelled round is a copy");
    const runtime::CommitDecision cancel{.terminal = true, .cancelled = true};
    const auto cancelled = program.commit(std::move(pending), std::span(&cancel, 1));
    check(cancelled.rows[0].speculative.ngram_rounds == 5, "its statistics are the request's");
    std::vector<TokenId> follow = periodic_text(a.history.size() + 1);
    auto b                      = *d.admit(follow, 0);
    check(b.reused == a.history.size(), "a follow-up reuses everything committed");
    d.prefill(b);

    // Up to the last position of the context.
    while (b.history.size() <= 128) { (void)round(b); }
    for (const auto& call : forward.calls) { check(call.rows[0].start + call.tokens[0].size() <= 128, "no call passes the context's end"); }
    check(b.history == periodic_text(129), "a lane decodes to its last position");
    check(program.abort(b.sequence).speculative.ngram_draft_tokens == 15, "the statistics name the window");
    check(forward.draft_calls == 0, "copies need no draft layer");

    // Sampled and penalised requests decode one token at a time.
    ResolvedSamplingParameters sampled = execution().sampling, penalised = execution().sampling;
    sampled.temperature                = 0.7F;
    sampled.seed                       = 1;
    penalised.presence_penalty         = 0.5F;
    for (const auto& sampling : {sampled, penalised}) {
        auto e = *d.admit(periodic_text(60), 0, false, &sampling);
        d.prefill(e);
        (void)round(e);
        check(!forward.calls.back().verify, "only greedy requests without penalties copy");
        (void)program.abort(e.sequence);
    }

    // The statistics finish() returns.
    auto f = *d.admit(periodic_text(60), 0, false);
    d.prefill(f);
    (void)round(f);
    auto last = program.decode(std::vector<lp::SequenceHandle>{f.sequence}, std::vector<runtime::RoundBudget>{{.generated_tokens_remaining = 1}});
    const runtime::CommitDecision terminal{.accepted_tokens = 1, .terminal = true};
    (void)program.commit(std::move(last), std::span(&terminal, 1));
    const auto stats = program.finish(f.sequence).speculative;
    check(stats.enabled && stats.backend == SpeculativeBackend::None && stats.rounds == 1 && stats.ngram_rounds == 1 && stats.ngram_drafted_tokens == 15 &&
              stats.ngram_accepted_tokens == 4 && stats.accepted_per_position.empty(),
          "finish reports the request's copies");
}

void ngram_refusals() {
    const auto refused = [](std::int32_t slots, std::uint32_t forward_drafts, std::uint32_t copies, std::uint32_t drafts) {
        FakeForward forward(slots, forward_drafts);
        auto wanted               = options(8, "Nanbeige", drafts);
        wanted.ngram_draft_tokens = copies;
        return has(refusal([&] { Program program(forward, wanted); }), "n-gram copies need");
    };
    check(!refused(1, 63, 15, 0), "fifteen copies on one lane are served");
    check(refused(2, 63, 15, 0), "not on two lanes");
    check(refused(1, 0, 15, 0), "nor over a forward that does not verify");
    check(refused(1, 63, 16, 0), "nor sixteen");
    check(refused(1, 63, 15, 2), "nor beside a draft layer");
}

// The adaptive choice over synthetic timings: the kind that measures faster runs, but for a burst of the other now and
// then, rarer while it keeps losing; a change of content flips the choice; a burst's first rounds are not counted.
void draft_policy() {
    lp::DraftPolicy policy;
    const auto run = [&](int rounds, double spec_ms, double spec_tokens, double plain_ms, double cold_ms = 0) {
        int drafted = 0, in_a_row = 0;
        for (int i = 0; i < rounds; ++i) {
            const bool d = policy.draft(1);
            in_a_row     = d ? in_a_row + 1 : 0;
            policy.observe(1, d, d ? spec_ms + (in_a_row <= 3 ? cold_ms : 0) : plain_ms, d ? spec_tokens : 1.0);
            drafted += d ? 1 : 0;
        }
        return drafted;
    };
    check(policy.draft(1), "the first round drafts");
    const int fast = run(480, 35, 2.5, 19);
    check(fast >= 400 && fast < 480, "drafting that measures faster runs, with a plain burst now and then");
    check(policy.speculative_rate(1) > policy.plain_rate(1), "and its estimate leads");
    (void)run(600, 52, 1.6, 27); // the switch
    const int slow = run(960, 52, 1.6, 27);
    check(slow <= 5 * 14, "drafting that measures slower runs in ever rarer bursts only"); // at most five bursts: waits 48, 96, 192, 192, 192
    check(policy.speculative_rate(1) < policy.plain_rate(1), "and its estimate falls behind");
    policy.content_changed();
    const int back = run(480, 35, 2.5, 19);
    check(back >= 300, "new content that makes drafting pay brings it back soon");
    check(policy.draft(3), "each row count has its own estimates (three lanes start by drafting)");

    // Bursts that start slow (the draft layer's experts left VRAM meanwhile) still win on their later rounds.
    policy = {};
    const int cold = run(480, 25, 2.0, 15, 40);
    check(cold >= 400, "the first rounds of a burst are not held against drafting");
}

} // namespace

int main() {
    batched_decode();
    admission_prefers_reuse();
    empty_slot_first_and_opt_out();
    cancellation_and_failure();
    prefill_steps();
    single_lane_messages();
    speculation();
    drafts_at_the_context_limit();
    drafting_rows();
    draft_policy();
    ngram_copies();
    ngram_refusals();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "nemochonk program: all checks passed\n";
    return 0;
}
