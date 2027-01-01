#include "serve/idempotent_replies.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <optional>
#include <random>
#include <utility>

namespace ninfer::serve {
namespace {

constexpr std::size_t kMaxKeyBytes   = 255;
constexpr std::size_t kMaxPieceBytes = 64U << 10;
// What a kept reply takes besides its text, key and headers: the record, its map and queue entries
// and the allocator's rounding.
constexpr std::size_t kRecordBytes = 1024;
// How often a connection with nothing to send checks that its client is still there.
constexpr std::chrono::milliseconds kClientCheckInterval{250};

// SipHash-2-4. Seeded per process, so nobody can craft a body that matches another client's.
std::uint64_t keyed_hash(const std::uint64_t (&seed)[2], std::string_view data) {
    std::uint64_t a = seed[0] ^ 0x736f6d6570736575ULL, b = seed[1] ^ 0x646f72616e646f6dULL;
    std::uint64_t c = seed[0] ^ 0x6c7967656e657261ULL, d = seed[1] ^ 0x7465646279746573ULL;
    const auto round = [&] {
        a += b; b = std::rotl(b, 13) ^ a; a = std::rotl(a, 32);
        c += d; d = std::rotl(d, 16) ^ c;
        a += d; d = std::rotl(d, 21) ^ a;
        c += b; b = std::rotl(b, 17) ^ c; c = std::rotl(c, 32);
    };
    const auto mix = [&](std::uint64_t word) { d ^= word; round(); round(); a ^= word; };
    const auto load = [](std::string_view bytes) {
        std::uint64_t word = 0;
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            word |= std::uint64_t{static_cast<unsigned char>(bytes[i])} << (8 * i);
        }
        return word;
    };
    std::size_t at = 0;
    for (; at + 8 <= data.size(); at += 8) { mix(load(data.substr(at, 8))); }
    mix(load(data.substr(at)) | (std::uint64_t{data.size()} << 56));
    c ^= 0xff;
    for (int i = 0; i < 4; ++i) { round(); }
    return a ^ b ^ c ^ d;
}

} // namespace

// One recorded response and the connections listening to it.
class IdempotentReplies::Reply {
public:
    enum class Read : std::uint8_t { Data, Waiting, Complete, Broken };

    Reply(std::string name, std::uint64_t request_hash, Clock::duration unattended)
        : key(std::move(name)), fingerprint(request_hash), keep_unattended_(unattended) {}

    const std::string key;
    const std::uint64_t fingerprint;
    // Both guarded by the store's mutex.
    std::thread worker;
    std::optional<Clock::time_point> finished_at;

    // False once the reply has been given up: it will never be completed.
    [[nodiscard]] bool join() {
        std::lock_guard lock(mutex_);
        if (cancelled_) { return false; }
        ++listeners_;
        return true;
    }
    void leave() {
        std::lock_guard lock(mutex_);
        --listeners_;
        left_at_ = Clock::now();
    }
    void cancel() {
        std::lock_guard lock(mutex_);
        cancelled_ = true;
    }
    // Asked by the handler, as it would ask whether its client is still connected.
    [[nodiscard]] bool given_up() {
        std::lock_guard lock(mutex_);
        if (listeners_ == 0 && Clock::now() - left_at_ >= keep_unattended_) { cancelled_ = true; }
        return cancelled_;
    }

    // Once: a later call changes nothing.
    void open(int status, httplib::Headers headers, bool streamed) {
        {
            std::lock_guard lock(mutex_);
            if (opened_) { return; }
            status_   = status;
            headers_  = std::move(headers);
            streamed_ = streamed;
            opened_   = true;
        }
        changed_.notify_all();
    }
    void append(std::string_view data) {
        {
            std::lock_guard lock(mutex_);
            body_.append(data);
        }
        changed_.notify_all();
    }
    void finish(bool complete) {
        {
            std::lock_guard lock(mutex_);
            finished_ = true;
            complete_ = complete;
            body_.shrink_to_fit();
        }
        changed_.notify_all();
    }

    [[nodiscard]] std::size_t size() const {
        std::lock_guard lock(mutex_);
        return body_.size();
    }
    // The memory a finished reply holds. Constant once it has finished.
    [[nodiscard]] std::size_t footprint() const {
        std::lock_guard lock(mutex_);
        std::size_t bytes = kRecordBytes + 2 * key.size() + body_.size(); // the map has the key too
        for (const auto& [name, value] : headers_) { bytes += name.size() + value.size(); }
        return bytes;
    }
    [[nodiscard]] bool succeeded() const {
        std::lock_guard lock(mutex_);
        return status_ / 100 == 2 && !cancelled_;
    }

    // Waits for the status line, and for the whole body unless it is streamed. False when
    // `client_gone` says so first.
    template <class Gone>
    [[nodiscard]] bool wait_until_ready(const Gone& client_gone) const {
        std::unique_lock lock(mutex_);
        while (!(opened_ && (streamed_ || finished_))) {
            changed_.wait_for(lock, kClientCheckInterval);
            if (client_gone()) { return false; }
        }
        return true;
    }
    struct Head {
        std::string content_type;
        bool streamed = false;
    };
    // After wait_until_ready.
    [[nodiscard]] Head copy_head(httplib::Response& response) const {
        std::lock_guard lock(mutex_);
        response.status = status_;
        Head head{.streamed = streamed_};
        for (const auto& [name, value] : headers_) {
            if (httplib::detail::case_ignore::equal(name, "Content-Type")) {
                head.content_type = value;
            } else if (!response.has_header(name)) {
                // This connection has its own request id and the headers every response gets.
                response.set_header(name, value);
            }
        }
        return head;
    }
    [[nodiscard]] std::string whole_body() const {
        std::lock_guard lock(mutex_);
        return body_;
    }
    [[nodiscard]] Read read(std::size_t offset, std::string& piece) const {
        std::unique_lock lock(mutex_);
        changed_.wait_for(lock, kClientCheckInterval,
                          [&] { return finished_ || body_.size() > offset; });
        if (body_.size() > offset) {
            piece = body_.substr(offset, kMaxPieceBytes);
            return Read::Data;
        }
        if (!finished_) { return Read::Waiting; }
        return complete_ ? Read::Complete : Read::Broken;
    }

private:
    const Clock::duration keep_unattended_;
    mutable std::mutex mutex_;
    mutable std::condition_variable changed_;
    httplib::Headers headers_;
    std::string body_;
    Clock::time_point left_at_;
    int status_     = 0;
    int listeners_  = 1; // the connection that asked
    bool streamed_  = false;
    bool opened_    = false;
    bool finished_  = false;
    bool complete_  = false;
    bool cancelled_ = false;
};

IdempotentReplies::IdempotentReplies(Limits limits, Refuse refuse)
    : limits_(limits), refuse_(std::move(refuse)) {
    std::random_device random;
    for (std::uint64_t& word : seed_) {
        word = (std::uint64_t{random()} << 32) | std::uint64_t{random()};
    }
}

IdempotentReplies::~IdempotentReplies() { stop(); }

bool IdempotentReplies::read_key(const httplib::Request& request, httplib::Response& response,
                                 std::string& key) const {
    const std::string value = request.get_header_value(std::string(kIdempotencyKeyHeader));
    const bool valid        = !value.empty() && value.size() <= kMaxKeyBytes &&
                       std::ranges::all_of(value, [](char c) { return c >= 0x20 && c < 0x7f; });
    if (!valid) {
        refuse_(request, response, 400, "invalid_idempotency_key",
                "the Idempotency-Key header must be 1 to 255 printable ASCII characters");
        return false;
    }
    // One caller's key never reaches a reply made under other credentials.
    key = request.get_header_value("Authorization") + '\n' + request.get_header_value("x-api-key") +
          '\n' + value;
    return true;
}

// Under the store's mutex. A reply that was given up is as good as gone.
IdempotentReplies::ReplyPtr IdempotentReplies::join_existing(const std::string& key) {
    const auto found = replies_.find(key);
    if (found == replies_.end()) { return nullptr; }
    if (found->second->join()) { return found->second; }
    replies_.erase(found);
    return nullptr;
}

void IdempotentReplies::answer(const httplib::Request& request, httplib::Response& response,
                               const Handler& handler) {
    if (limits_.max_bytes == 0 || !request.has_header(std::string(kIdempotencyKeyHeader))) {
        handler(request, response);
        return;
    }
    std::string key;
    if (!read_key(request, response, key)) { return; }
    const std::uint64_t fingerprint = keyed_hash(seed_, request.target + '\n' + request.body);

    ReplyPtr reply;
    {
        std::unique_lock lock(mutex_);
        if (stopping_) {
            lock.unlock();
            refuse_(request, response, 503, "server_stopping", "the server is shutting down");
            return;
        }
        drop_old();
        reply = join_existing(key);
        if (reply && reply->fingerprint != fingerprint) {
            lock.unlock();
            reply->leave();
            refuse_(request, response, 422, "idempotency_key_reused",
                    "this Idempotency-Key was already used for a different request; send a new "
                    "key with each new request");
            return;
        }
        if (reply) {
            response.set_header("Idempotent-Replayed", "true");
        } else {
            // What a handler reads of a request; the connection it came on may be gone by then.
            httplib::Request copy;
            copy.method      = request.method;
            copy.path        = request.path;
            copy.target      = request.target;
            copy.version     = request.version;
            copy.params      = request.params;
            copy.headers     = request.headers;
            copy.body        = request.body;
            copy.remote_addr = request.remote_addr;
            copy.remote_port = request.remote_port;
            copy.local_addr  = request.local_addr;
            copy.local_port  = request.local_port;
            reply = std::make_shared<Reply>(key, fingerprint, limits_.keep_unattended);
            if (!tidier_.joinable()) { tidier_ = std::thread([this] { tidy(); }); }
            running_.insert(reply);
            try {
                replies_[key] = reply;
                // It takes the store's mutex before it ends, so `worker` is set by then.
                reply->worker = std::thread([this, reply, handler, copy = std::move(copy),
                                             headers = response.headers]() mutable {
                    run(reply, handler, std::move(copy), std::move(headers));
                });
            } catch (...) {
                replies_.erase(key);
                running_.erase(reply);
                throw;
            }
        }
    }
    send(request, response, reply);
}

void IdempotentReplies::replay(const httplib::Request& request, httplib::Response& response) {
    // The URL is the same for every key, so no cache on the way may keep an answer, a miss included.
    response.set_header("Cache-Control", "no-store");
    std::string key;
    if (!read_key(request, response, key)) { return; }
    ReplyPtr reply;
    {
        std::lock_guard lock(mutex_);
        drop_old();
        reply = join_existing(key);
    }
    if (!reply) {
        refuse_(request, response, 404, "reply_not_found",
                "no reply is kept for this Idempotency-Key");
        return;
    }
    response.set_header("Idempotent-Replayed", "true");
    send(request, response, reply);
}

void IdempotentReplies::cancel(const httplib::Request& request, httplib::Response& response) {
    std::string key;
    if (!read_key(request, response, key)) { return; }
    bool was_running = false;
    {
        std::lock_guard lock(mutex_);
        const auto found = replies_.find(key);
        if (found != replies_.end()) {
            was_running = !found->second->finished_at;
            if (!was_running) {
                finished_bytes_ -= found->second->footprint();
                std::erase(finished_, found->second);
            }
            found->second->cancel();
            replies_.erase(found);
        }
    }
    response.set_content(was_running ? R"({"cancelled":true})" : R"({"cancelled":false})",
                         "application/json");
}

// Sends a reply this connection has joined, and leaves it when the connection ends.
void IdempotentReplies::send(const httplib::Request& request, httplib::Response& response,
                             const ReplyPtr& reply) {
    if (!reply->wait_until_ready([&] { return request.is_connection_closed(); })) {
        reply->leave();
        response.status = 499;
        return;
    }
    const Reply::Head head = reply->copy_head(response);
    if (!head.streamed) {
        response.set_content(reply->whole_body(), head.content_type);
        reply->leave();
        return;
    }
    response.set_chunked_content_provider(
        head.content_type,
        [reply, offset = std::size_t{0}](std::size_t, httplib::DataSink& sink) mutable {
            std::string piece;
            switch (reply->read(offset, piece)) {
            case Reply::Read::Data:
                offset += piece.size();
                return sink.write(piece.data(), piece.size());
            case Reply::Read::Waiting:
                return sink.is_writable();
            case Reply::Read::Complete:
                sink.done();
                return true;
            case Reply::Read::Broken:
                break;
            }
            // The status is out, so an unfinished reply can only be shown by cutting it off.
            return false;
        },
        [reply](bool) { reply->leave(); });
}

// The reply's own thread: what the HTTP library does with a handler, writing to the recording.
void IdempotentReplies::run(const ReplyPtr& reply, const Handler& handler,
                            httplib::Request request, httplib::Headers headers) {
    bool complete = false;
    try {
        request.is_connection_closed = [reply] { return reply->given_up(); };
        httplib::Response response;
        response.headers = std::move(headers);
        handler(request, response);
        request.body = {};
        reply->open(response.status == -1 ? 200 : response.status, response.headers,
                    static_cast<bool>(response.content_provider_));
        if (!response.content_provider_) {
            reply->append(response.body);
            complete = true;
        } else {
            bool done = false, ok = true;
            httplib::DataSink sink;
            sink.write = [&](const char* data, std::size_t size) {
                if (reply->given_up()) { return false; }
                reply->append({data, size});
                return true;
            };
            sink.is_writable = [&] { return !reply->given_up(); };
            sink.done        = [&] { done = true; };
            while (ok && !done) {
                ok = response.content_provider_(reply->size(), 0, sink) && !reply->given_up();
            }
            complete                           = ok && done;
            response.content_provider_success_ = complete;
        }
    } catch (...) {
        // A handler answers for its own failures, so this is memory running out or the like. A
        // client that has had nothing yet gets the status; one that has is cut off.
        complete = false;
        reply->open(500, {}, false);
    }
    settle(reply, complete);
}

// Keeps a good reply to be collected, and forgets any other so the request can be tried again.
void IdempotentReplies::settle(const ReplyPtr& reply, bool complete) {
    const bool keep = complete && reply->succeeded();
    {
        std::lock_guard lock(mutex_);
        const auto found = replies_.find(reply->key);
        const bool held  = found != replies_.end() && found->second == reply;
        if (held && keep) {
            reply->finished_at = Clock::now();
            finished_.push_back(reply);
            finished_bytes_ += reply->footprint();
        } else if (held) {
            replies_.erase(found);
        }
        drop_old();
        // Before the thread is offered for joining, and after the reply is forgotten: a client that
        // sees an error and tries again at once gets a new attempt.
        reply->finish(complete);
        running_.erase(reply);
        ended_.push_back(reply);
    }
    changed_.notify_all();
}

// Under the store's mutex. `finished_` is in the order the replies ended.
void IdempotentReplies::drop_old() {
    const auto expired = Clock::now() - limits_.keep_finished;
    while (!finished_.empty() && (finished_bytes_ > limits_.max_bytes ||
                                  *finished_.front()->finished_at <= expired)) {
        finished_bytes_ -= finished_.front()->footprint();
        replies_.erase(finished_.front()->key);
        finished_.pop_front();
    }
}

// Joins ended threads and drops replies as they expire, so text does not linger on an idle server.
void IdempotentReplies::tidy() {
    std::unique_lock lock(mutex_);
    while (!(stopping_ && running_.empty() && ended_.empty())) {
        drop_old();
        std::vector<ReplyPtr> ended = std::exchange(ended_, {});
        if (!ended.empty()) {
            lock.unlock();
            for (const ReplyPtr& reply : ended) { reply->worker.join(); }
            ended.clear();
            lock.lock();
            continue;
        }
        if (!finished_.empty()) {
            changed_.wait_until(lock, *finished_.front()->finished_at + limits_.keep_finished);
        } else {
            changed_.wait(lock);
        }
    }
}

void IdempotentReplies::stop() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        for (const ReplyPtr& reply : running_) { reply->cancel(); }
        replies_.clear();
        finished_.clear();
        finished_bytes_ = 0;
    }
    changed_.notify_all();
    if (tidier_.joinable()) { tidier_.join(); }
}

} // namespace ninfer::serve
