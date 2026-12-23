#pragma once

// Written for NInfer-3090.
//
// Which queued Inkling-2 requests are over before they ran: past their deadline, or cancelled. Behind a long request
// they would otherwise keep their places, and a full queue refuses new ones (Overloaded). Templated on the job so a
// test runs it alone.

#include <chrono>
#include <deque>
#include <memory>
#include <vector>

namespace ninfer::runtime::inkling2 {

using QueueClock = std::chrono::steady_clock;

// Admission asks the same, so a request ends the same way whoever finds it.
[[nodiscard]] constexpr bool past_deadline(QueueClock::time_point deadline, QueueClock::time_point now) noexcept {
    return deadline != QueueClock::time_point{} && now > deadline;
}

template <class Job> struct DeadRequest {
    std::shared_ptr<Job> job;
    bool expired = false; // else cancelled; a request that is both has expired, as admission checks the deadline first
};

// Takes the dead requests out of `queue`, oldest first; the others keep their order. The queue is unchanged when an
// allocation throws.
template <class Job> [[nodiscard]] std::vector<DeadRequest<Job>> take_dead_requests(std::deque<std::shared_ptr<Job>>& queue, QueueClock::time_point now) {
    std::vector<DeadRequest<Job>> dead;
    for (const auto& job : queue) {
        const bool expired = past_deadline(job->deadline, now);
        if (expired || job->cancelled) { dead.push_back({.job = job, .expired = expired}); }
    }
    // By identity, not by asking again: a request cancelled since the scan waits for the next sweep.
    auto taken = dead.begin();
    std::erase_if(queue, [&](const auto& job) {
        if (taken == dead.end() || taken->job != job) { return false; }
        ++taken;
        return true;
    });
    return dead;
}

} // namespace ninfer::runtime::inkling2
