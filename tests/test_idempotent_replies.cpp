// Keyed requests over a real loopback server: one run however often a request arrives, and a reply
// that outlives the connection that asked for it. The handlers here stand in for a model.

#include "serve/idempotent_replies.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <iostream>
#include <string>
#include <thread>

namespace {

using ninfer::serve::IdempotentReplies;
using namespace std::chrono_literals;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << message << '\n';
    ++failures;
}

bool eventually(const std::function<bool()>& met) {
    for (const auto until = std::chrono::steady_clock::now() + 10s;
         std::chrono::steady_clock::now() < until; std::this_thread::sleep_for(5ms)) {
        if (met()) { return true; }
    }
    return false;
}

// A server whose /stream writes "one ", waits for `go`, then writes "two"; /plain answers at once;
// /fail answers 500.
struct Rig {
    explicit Rig(IdempotentReplies::Limits limits)
        : replies(limits, [](const httplib::Request&, httplib::Response& res, int status,
                             const std::string& code, const std::string&) {
              res.status = status;
              res.set_content(code, "text/plain");
          }) {
        const auto keyed = [this](const char* path, IdempotentReplies::Handler handler) {
            server.Post(path, [this, handler](const httplib::Request& req, httplib::Response& res) {
                replies.answer(req, res, handler);
            });
        };
        keyed("/stream", [this](const httplib::Request& req, httplib::Response& res) {
            ++runs;
            res.set_header("Cache-Control", "no-cache"); // as the SSE endpoints do
            res.set_header("X-Run", std::to_string(runs.load()));
            res.set_chunked_content_provider(
                "text/event-stream",
                [this, body = req.body](std::size_t, httplib::DataSink& sink) {
                    const std::string first = body + " one ";
                    if (!sink.write(first.data(), first.size())) { return false; }
                    while (!go) {
                        if (!sink.is_writable()) {
                            ++cancelled;
                            return false;
                        }
                        std::this_thread::sleep_for(2ms);
                    }
                    if (!sink.write("two", 3)) { return false; }
                    sink.done();
                    return true;
                },
                [this](bool complete) { completed += complete ? 1 : 0; });
        });
        keyed("/plain", [this](const httplib::Request& req, httplib::Response& res) {
            ++runs;
            while (!go && !req.is_connection_closed()) { std::this_thread::sleep_for(2ms); }
            res.set_content("plain " + req.body, "application/json");
        });
        keyed("/fail", [this](const httplib::Request&, httplib::Response& res) {
            ++runs;
            res.status = 500;
            res.set_content("broken", "text/plain");
        });
        server.Get("/v1/replies", [this](const httplib::Request& req, httplib::Response& res) {
            replies.replay(req, res);
        });
        server.Post("/v1/replies/cancel",
                    [this](const httplib::Request& req, httplib::Response& res) {
                        replies.cancel(req, res);
                    });
        port     = server.bind_to_any_port("127.0.0.1");
        listener = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }
    ~Rig() {
        go = true;
        server.stop();
        listener.join();
        replies.stop();
    }

    httplib::Result post(const std::string& path, const std::string& key, const std::string& body,
                         httplib::Headers more = {}) const {
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(20, 0);
        if (!key.empty()) { more.emplace("Idempotency-Key", key); }
        return client.Post(path, more, body, "application/json");
    }
    httplib::Result collect(const std::string& key) const {
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(20, 0);
        return client.Get("/v1/replies", httplib::Headers{{"Idempotency-Key", key}});
    }
    // Asks, reads the first piece, and hangs up as a phone that lost its network would.
    void ask_and_drop(const std::string& key, const std::string& body) const {
        httplib::Client client("127.0.0.1", port);
        httplib::Request request;
        request.method = "POST";
        request.path   = "/stream";
        request.body   = body;
        request.headers.emplace("Idempotency-Key", key);
        request.content_receiver = [](const char*, std::size_t, std::size_t, std::size_t) {
            return false;
        };
        httplib::Response response;
        httplib::Error error;
        (void)client.send(request, response, error);
    }

    IdempotentReplies replies;
    httplib::Server server;
    std::thread listener;
    int port = 0;
    std::atomic<bool> go{false};
    std::atomic<int> runs{0}, cancelled{0}, completed{0};
};

IdempotentReplies::Limits limits(std::size_t bytes = 1 << 20) { return {.max_bytes = bytes}; }

bool is(const httplib::Result& result, int status, const std::string& body) {
    return result && result->status == status && result->body == body;
}

void sent_twice_runs_once() {
    Rig rig(limits());
    httplib::Result first, second;
    std::thread a([&] { first = rig.post("/stream", "k", "hi"); });
    check(eventually([&] { return rig.runs == 1; }), "the keyed request never ran");
    std::thread b([&] { second = rig.post("/stream", "k", "hi"); });
    std::this_thread::sleep_for(50ms);
    rig.go = true;
    a.join();
    b.join();
    check(is(first, 200, "hi one two") && is(second, 200, "hi one two"),
          "two connections did not get the same whole reply");
    check(second && second->get_header_value("X-Run") == "1" &&
              second->get_header_value("Content-Type") == "text/event-stream" &&
              second->get_header_value("Idempotent-Replayed") == "true" &&
              !first->has_header("Idempotent-Replayed"),
          "the second connection did not get the first one's headers");
    check(is(rig.post("/stream", "k", "hi"), 200, "hi one two") && rig.runs == 1,
          "a finished reply was written again");
    check(is(rig.post("/plain", "p", "x"), 200, "plain x") &&
              is(rig.post("/plain", "p", "x"), 200, "plain x") && rig.runs == 2,
          "a plain reply was not replayed");
    check(eventually([&] { return rig.completed == 1; }), "the handler was not told it finished");
    (void)rig.post("/plain", "", "x");
    (void)rig.post("/plain", "", "x");
    check(rig.runs == 4, "requests without a key must each run");
}

void a_dropped_reply_can_be_collected() {
    Rig rig(limits());
    rig.ask_and_drop("k", "hi");
    std::thread later([&] {
        std::this_thread::sleep_for(600ms); // past several checks for a client that has gone
        rig.go = true;
    });
    check(is(rig.collect("k"), 200, "hi one two"), "the reply was not picked up where it was");
    later.join();
    check(rig.runs == 1 && rig.cancelled == 0, "a dropped connection stopped the reply");
    check(is(rig.collect("other"), 404, "reply_not_found"), "an unknown key found a reply");
    for (const char* key : {"k", "other"}) {
        const auto result = rig.collect(key);
        check(result && result->get_header_value_count("Cache-Control") == 1 &&
                  result->get_header_value("Cache-Control") == "no-store",
              "a cache could hand this answer to another key");
    }
}

void keys_do_not_mix() {
    Rig rig(limits());
    rig.go = true;
    check(is(rig.post("/plain", "k", "a"), 200, "plain a"), "the first request failed");
    check(is(rig.post("/plain", "k", "b"), 422, "idempotency_key_reused") &&
              is(rig.post("/fail", "k", "a"), 422, "idempotency_key_reused"),
          "a key was accepted for a different request");
    check(is(rig.post("/plain", "k", "b", {{"Authorization", "Bearer 2"}}), 200, "plain b"),
          "another caller's key collided");
    check(is(rig.post("/plain", std::string(256, 'k'), "a"), 400, "invalid_idempotency_key"),
          "an oversized key was accepted");
}

void cancel_stops_the_reply() {
    Rig rig(limits());
    rig.ask_and_drop("k", "hi");
    const auto said = rig.post("/v1/replies/cancel", "k", "");
    check(is(said, 200, R"({"cancelled":true})"), "the cancel was not confirmed");
    check(eventually([&] { return rig.cancelled == 1; }), "cancel did not stop the handler");
    check(is(rig.collect("k"), 404, "reply_not_found"), "a cancelled reply was kept");
    check(is(rig.post("/v1/replies/cancel", "k", ""), 200, R"({"cancelled":false})"),
          "a second cancel found something");
    rig.go = true;
    check(is(rig.post("/stream", "k", "hi"), 200, "hi one two") && rig.runs == 2,
          "a cancelled request could not be tried again");
}

void nobody_listening_stops_it_in_time() {
    Rig rig({.max_bytes = 1 << 20, .keep_unattended = 100ms});
    rig.ask_and_drop("k", "hi");
    check(eventually([&] { return rig.cancelled == 1; }), "an abandoned reply was never stopped");
    check(eventually([&] { return is(rig.collect("k"), 404, "reply_not_found"); }),
          "an abandoned reply was kept");
}

void failures_and_old_replies_are_not_kept() {
    {
        Rig rig(limits());
        check(is(rig.post("/fail", "k", "a"), 500, "broken") &&
                  is(rig.post("/fail", "k", "a"), 500, "broken") && rig.runs == 2,
              "a failed request was not tried again");
    }
    {
        Rig rig(limits(2000)); // one fits: even a tiny reply counts the memory its record takes
        rig.go = true;
        (void)rig.post("/plain", "1", "aaaaaa");
        (void)rig.post("/plain", "2", "bbbbbb");
        check(is(rig.collect("1"), 404, "reply_not_found") &&
                  is(rig.collect("2"), 200, "plain bbbbbb"),
              "the oldest reply was not the one dropped");
        (void)rig.post("/v1/replies/cancel", "2", "");
        (void)rig.post("/plain", "3", "c");
        check(is(rig.collect("3"), 200, "plain c"), "a forgotten reply still took up room");
    }
    {
        Rig rig({.max_bytes = 1 << 20, .keep_finished = 50ms});
        rig.go = true;
        (void)rig.post("/plain", "k", "a");
        std::this_thread::sleep_for(100ms);
        check(is(rig.collect("k"), 404, "reply_not_found"), "an expired reply was kept");
    }
    Rig off(limits(0));
    off.go = true;
    (void)off.post("/plain", "k", "a");
    (void)off.post("/plain", "k", "a");
    check(off.runs == 2, "the header was honoured while the feature is off");
}

void stop_ends_what_is_running() {
    Rig rig(limits());
    rig.ask_and_drop("k", "hi");
    const auto started = std::chrono::steady_clock::now();
    rig.replies.stop();
    check(rig.cancelled == 1 && std::chrono::steady_clock::now() - started < 5s,
          "stop left a handler running");
    check(is(rig.post("/plain", "k", "a"), 503, "server_stopping"), "a stopped store took work");
}

} // namespace

int main() {
    sent_twice_runs_once();
    a_dropped_reply_can_be_collected();
    keys_do_not_mix();
    cancel_stops_the_reply();
    nobody_listening_stops_it_in_time();
    failures_and_old_replies_are_not_kept();
    stop_ends_what_is_running();
    return failures == 0 ? 0 : 1;
}
