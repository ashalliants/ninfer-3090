// The history routes and the recorder behind them, without an Engine:
//   - off: every route answers 404 history_disabled and says which option turns it on;
//   - routes: the recorded requests and totals come back over HTTP, bad parameters are 400, and
//     clear empties the store;
//   - recorder: outcomes, speeds and error codes of finished, failed, refused and abandoned
//     requests, and running totals taken as differences (a restarted counter and idle time
//     included).
#include "serve/history_http.h"
#include "serve/history_recorder.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <thread>

namespace {

namespace fs = std::filesystem;
using namespace ninfer::serve;
using Json = nlohmann::json;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

struct TempDir {
    fs::path path = fs::temp_directory_path() /
                    ("ninfer-history-routes-" + std::to_string(std::random_device{}()));

    TempDir() { fs::create_directories(path); }

    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Rig {
    httplib::Server server;
    int port = 0;
    std::thread listener;

    explicit Rig(std::shared_ptr<HistoryStore> store) {
        register_history_routes(server, std::move(store));
        port     = server.bind_to_any_port("127.0.0.1");
        listener = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }

    ~Rig() {
        server.stop();
        listener.join();
    }

    std::pair<int, Json> send(const std::string& path, bool post = false) {
        httplib::Client client("127.0.0.1", port);
        const auto reply = post ? client.Post(path) : client.Get(path);
        if (!reply) { return {0, {}}; }
        return {reply->status, Json::parse(reply->body, nullptr, false)};
    }
};

std::shared_ptr<HistoryStore> open(const TempDir& dir, const char* name) {
    return std::make_shared<HistoryStore>(
        (dir.path / name).string(), kDefaultHistoryMaxBytes,
        [](const std::string& message) { check(false, message); });
}

void off() {
    Rig rig(nullptr);
    for (const char* path : {"/v1/history", "/v1/history/timeline", "/v1/history/requests"}) {
        const auto [status, body] = rig.send(path);
        check(status == 404 && body["error"]["code"] == "history_disabled" &&
                  body["error"]["message"].get<std::string>().find("--history") !=
                      std::string::npos,
              std::string("off: ") + path);
    }
    check(rig.send("/v1/history/clear", true).first == 404, "off: clear");
}

void routes(const TempDir& dir) {
    auto store = open(dir, "routes.db");
    HistoryRequest request;
    request.finished_ms   = 1'700'000'000'000;
    request.model         = "alpha";
    request.outcome       = "stop";
    request.output_tokens = 12;
    for (int i = 0; i < 3; ++i) { store->add(request); }
    store->flush();
    Rig rig(store);
    check(rig.send("/v1/history?tz=60").second["totals"]["requests"] == 3, "routes: summary");
    const Json page = rig.send("/v1/history/requests?limit=2&sort=slowest&model=alpha").second;
    check(page["total"] == 3 && page["requests"].size() == 2, "routes: a page of requests");
    check(rig.send("/v1/history?tz=60,1774746000000:120").first == 200, "routes: a clock change");
    check(rig.send("/v1/history/timeline?from=1699999000000&to=1700001000000")
                  .second["rows"]
                  .size() == 1,
          "routes: timeline");
    for (const char* bad :
         {"/v1/history?tz=x", "/v1/history?tz=99999", "/v1/history?tz=60,", "/v1/history?tz=60,5",
          "/v1/history?tz=60,5:900", "/v1/history?tz=60,5:0,5:60", "/v1/history/requests?limit=0",
          "/v1/history/requests?sort=best", "/v1/history/requests?offset=-1",
          "/v1/history/timeline", "/v1/history/timeline?from=5&to=5",
          "/v1/history/timeline?from=1&to=99999999999999999999"}) {
        check(rig.send(bad).first == 400, std::string("routes: 400 for ") + bad);
    }
    check(rig.send("/v1/history/clear").first == 404, "routes: clear is not a GET");
    check(rig.send("/v1/history/clear", true).first == 200 &&
              rig.send("/v1/history").second["totals"]["requests"] == 0,
          "routes: clear empties it");
}

void recorder(const TempDir& dir) {
    auto store = open(dir, "recorder.db");
    ninfer::RuntimeStats stats;
    stats.generated_tokens = 1000; // before this server attached: never counted
    ninfer::GpuSample gpu;
    gpu.energy_joules = 5000.0;
    {
        HistoryRecorder out(store, "alpha", 0, [&] { return stats; }, [&] { return gpu; });
        RequestLogContext context;
        context.protocol   = "openai_chat_completions";
        context.tool_count = 2;
        GenerationOutcome outcome;
        outcome.prompt_tokens                   = 300;
        outcome.completion_tokens               = 101;
        outcome.finish_reason                   = ninfer::FinishReason::StopToken;
        outcome.metrics.prefix_cache_hit_tokens = 200;
        outcome.metrics.generation_wall_seconds = 2.0;
        out.done(context, outcome);
        outcome.finish_reason = ninfer::FinishReason::Cancelled;
        out.done(context, outcome);
        RequestFailure failure;
        failure.error_code = "queue_timeout";
        out.failed(context, failure);
        failure.classification = RequestFailureClass::ClientDisconnected;
        out.failed(context, failure);
        RequestRejectionLogContext refused;
        refused.error.code = "context_length_exceeded";
        out.rejected(refused);

        stats.generated_tokens        = 1500;
        stats.committed_decode_tokens = 499;
        stats.decode_seconds_total    = 4.0;
        gpu.energy_joules             = 5600.0;
        out.start(std::chrono::hours(1));
        out.stop(); // the part interval
    }
    store->flush();
    const Json page =
        Json::parse(store->requests({0, 7'000'000'000'000, ""}, HistorySort::Newest, 9, 0));
    std::string outcomes;
    for (auto at = page["requests"].rbegin(); at != page["requests"].rend(); ++at) {
        outcomes +=
            (*at)["outcome"].get<std::string>() + ":" + (*at)["error"].get<std::string>() + " ";
    }
    check(outcomes == "stop: cancelled: failed:queue_timeout cancelled: "
                      "rejected:context_length_exceeded ",
          "recorder: outcomes are " + outcomes);
    const Json first = page["requests"][4];
    check(first["speed"] == 50.0 && first["cached"] == 200 && first["tools"] == 2 &&
              first["model"] == "alpha",
          "recorder: a finished request's figures: " + first.dump());
    Json totals = Json::parse(store->summary(0))["totals"];
    check(totals["output"] == 500 && totals["decode"] == 499 && totals["energy"] == 600.0,
          "recorder: totals are what changed since the server attached: " + totals.dump());

    {
        HistoryRecorder out(store, "alpha", 0, [&] { return stats; }, [&] { return gpu; });
        gpu.energy_joules = 9000.0; // the card was busy with something else
        out.start(std::chrono::hours(1));
        out.stop();
    }
    {
        HistoryRecorder out(store, "alpha", 0, [&] { return stats; }, [&] { return gpu; });
        stats.generated_tokens = 20; // the Engine restarted
        out.start(std::chrono::hours(1));
        out.stop();
    }
    store->flush();
    totals = Json::parse(store->summary(0))["totals"];
    check(totals["output"] == 520 && totals["energy"] == 600.0,
          "recorder: idle time and a restarted counter: " + totals.dump());

    // Two models at work on one card share its energy; one on another card has its own.
    {
        const auto statistics = [&] { return stats; };
        const auto reading    = [&] { return gpu; };
        HistoryRecorder first(store, "alpha", 0, statistics, reading);
        HistoryRecorder second(store, "beta", 0, statistics, reading);
        HistoryRecorder other(store, "gamma", 1, statistics, reading);
        stats.generated_tokens += 10;
        gpu.energy_joules = 9400.0;
        for (HistoryRecorder* each : {&first, &second, &other}) {
            each->start(std::chrono::hours(1));
            each->stop();
        }
    }
    store->flush();
    totals = Json::parse(store->summary(0))["totals"];
    check(totals["output"] == 550 && totals["energy"] == 1400.0,
          "recorder: one card's energy is counted once: " + totals.dump());

    // A request that has not moved a counter yet still uses energy, which goes with its first
    // count.
    {
        HistoryRecorder out(store, "alpha", 0, [&] { return stats; }, [&] { return gpu; });
        stats.running_requests = 1;
        gpu.energy_joules      = 9500.0;
        out.start(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        out.stop();
        stats.running_requests = 0;
    }
    store->flush();
    check(Json::parse(store->summary(0))["totals"]["energy"] == 1400.0,
          "recorder: no row without work to show");

    // The counter starts over between requests: what follows still counts.
    {
        HistoryRecorder out(store, "alpha", 0, [&] { return stats; }, [&] { return gpu; });
        gpu.energy_joules = 100.0;
        out.start(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        out.stop();
    }
    {
        HistoryRecorder out(store, "alpha", 0, [&] { return stats; }, [&] { return gpu; });
        stats.generated_tokens += 10;
        gpu.energy_joules = 150.0;
        out.start(std::chrono::hours(1));
        out.stop();
    }
    store->flush();
    check(Json::parse(store->summary(0))["totals"]["energy"] == 1450.0,
          "recorder: energy after the counter started over");
}

} // namespace

int main() {
    const TempDir dir;
    try {
        off();
        routes(dir);
        recorder(dir);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) { return 1; }
    std::puts("history route checks passed");
    return 0;
}
