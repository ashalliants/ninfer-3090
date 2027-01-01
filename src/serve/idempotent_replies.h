#pragma once

// Requests that carry an Idempotency-Key run once, however often they arrive. The handler runs on a
// thread of its own and its response is recorded in memory, so a reply outlives the connection that
// asked for it: the same request sent again, or GET /v1/replies, gets the recording from the start
// and then the rest as it is written. Nothing is written to disk. A request without the header goes
// straight to its handler.

#include <httplib.h>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::serve {

inline constexpr std::string_view kIdempotencyKeyHeader = "Idempotency-Key";

class IdempotentReplies {
public:
    using Clock   = std::chrono::steady_clock;
    using Handler = std::function<void(const httplib::Request&, httplib::Response&)>;
    // Writes an error in the shape the request's endpoint speaks.
    using Refuse  = std::function<void(const httplib::Request&, httplib::Response&, int status,
                                      const std::string& code, const std::string& message)>;

    struct Limits {
        // Finished replies held together, records and headers included, the oldest dropped first; 0 turns the feature off and the
        // header is ignored. Replies still being written are not counted: each is as large as its
        // text, and the server admits a fixed number of requests.
        std::size_t max_bytes = 0;
        // How long a finished reply can be collected.
        Clock::duration keep_finished = std::chrono::minutes(10);
        // How long a reply is written for nobody before it is cancelled.
        Clock::duration keep_unattended = std::chrono::minutes(2);
    };

    IdempotentReplies(Limits limits, Refuse refuse);
    ~IdempotentReplies();

    IdempotentReplies(const IdempotentReplies&)            = delete;
    IdempotentReplies& operator=(const IdempotentReplies&) = delete;

    // `handler` must turn its own failures into a response, and must not keep `request.matches`.
    void answer(const httplib::Request& request, httplib::Response& response,
                const Handler& handler);
    // GET /v1/replies: the reply of the key in the header, 404 when there is none.
    void replay(const httplib::Request& request, httplib::Response& response);
    // POST /v1/replies/cancel: stops that reply if it is still being written, and forgets it.
    void cancel(const httplib::Request& request, httplib::Response& response);

    // Cancels what is still being written and waits for it, so nothing a handler uses is touched
    // afterwards. Idempotent; later keyed requests are refused.
    void stop();

private:
    class Reply;
    using ReplyPtr = std::shared_ptr<Reply>;

    [[nodiscard]] bool read_key(const httplib::Request& request, httplib::Response& response,
                                std::string& key) const;
    [[nodiscard]] ReplyPtr join_existing(const std::string& key);
    static void send(const httplib::Request& request, httplib::Response& response,
                     const ReplyPtr& reply);
    void run(const ReplyPtr& reply, const Handler& handler, httplib::Request request,
             httplib::Headers headers);
    void settle(const ReplyPtr& reply, bool complete);
    void drop_old();
    void tidy();

    Limits limits_;
    Refuse refuse_;
    std::uint64_t seed_[2];
    std::mutex mutex_;
    std::condition_variable changed_;
    std::unordered_map<std::string, ReplyPtr> replies_;
    std::unordered_set<ReplyPtr> running_;
    std::deque<ReplyPtr> finished_; // those in replies_ that have ended, oldest first
    std::size_t finished_bytes_ = 0;
    std::vector<ReplyPtr> ended_; // their threads are waiting to be joined
    std::thread tidier_;
    bool stopping_ = false;
};

} // namespace ninfer::serve
