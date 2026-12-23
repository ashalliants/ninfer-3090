// Written for NInfer-3090.
//
// The sweep of Inkling-2's queue (runtime/engine/inkling2_queue.h): expired and cancelled requests leave it wherever
// they stand, the live ones keep their order, and a request at its deadline is still alive.

#include "runtime/engine/inkling2_queue.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace {

using ninfer::runtime::inkling2::QueueClock;
using ninfer::runtime::inkling2::take_dead_requests;
using std::chrono::milliseconds;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Job {
    int id = 0;
    QueueClock::time_point deadline;
    std::atomic<bool> cancelled{false};
};
using Queue = std::deque<std::shared_ptr<Job>>;

const QueueClock::time_point kNow = QueueClock::time_point{} + milliseconds(1000);

void add(Queue& queue, int id, int deadline_ms, bool cancelled = false) {
    auto job       = std::make_shared<Job>();
    job->id        = id;
    job->deadline  = QueueClock::time_point{} + milliseconds(deadline_ms);
    job->cancelled = cancelled;
    queue.push_back(std::move(job));
}

std::vector<int> ids(const Queue& queue) {
    std::vector<int> out;
    for (const auto& job : queue) { out.push_back(job->id); }
    return out;
}

} // namespace

int main() {
    {
        Queue queue;
        check(take_dead_requests(queue, kNow).empty(), "an empty queue");
        add(queue, 1, 2000);
        add(queue, 2, 1000); // at its deadline
        add(queue, 3, 0);    // none
        check(take_dead_requests(queue, kNow).empty() && ids(queue) == std::vector<int>{1, 2, 3}, "live requests stay");
    }
    {
        // Dead ones at the front, in a run, in the middle and at the back.
        Queue queue;
        add(queue, 1, 999);
        add(queue, 2, 2000, true);
        add(queue, 3, 2000);
        add(queue, 4, 999, true);
        add(queue, 5, 2000);
        add(queue, 6, 0, true);
        const auto dead = take_dead_requests(queue, kNow);
        check(ids(queue) == std::vector<int>{3, 5}, "the live requests keep their order");
        check(dead.size() == 4 && dead[0].job->id == 1 && dead[1].job->id == 2 && dead[2].job->id == 4 && dead[3].job->id == 6, "every dead one, oldest first");
        check(dead.size() == 4 && dead[0].expired && !dead[1].expired && dead[2].expired && !dead[3].expired, "expired before cancelled, and why");
        check(take_dead_requests(queue, kNow).empty(), "a second sweep finds nothing");
    }
    {
        Queue queue;
        add(queue, 1, 1, false);
        add(queue, 2, 2000, true);
        check(take_dead_requests(queue, kNow).size() == 2 && queue.empty(), "a queue of dead requests empties");
    }
    if (failures != 0) {
        std::fprintf(stderr, "FAIL: %d checks\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
