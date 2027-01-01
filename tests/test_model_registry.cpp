// The router's model lifecycle and catalog, without an Engine: a fake service records what the
// registry asks of it. Covered: resolving ids and aliases, autoload, making room under models_max
// by putting the least recently used idle model to sleep (or unloading it when it cannot sleep),
// waking a sleeping model, leases holding a model in place, idle sleep, explicit load/unload/sleep,
// the event stream, the preset/models-directory catalog with its option precedence, the options a
// routed model runs with, and the router's Host, Origin and Sec-Fetch-Site checks over HTTP.

#include "serve/model_catalog.h"
#include "serve/model_registry.h"
#include "serve/routed_model.h"
#include "serve/router_server.h"

#include <httplib.h>
#include <spdlog/logger.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::serve;

int failures = 0;

void expect(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

struct Journal {
    std::vector<std::string> calls;
    std::map<std::string, int> alive;
    // Read by the registry's idle thread: entries exist before a service is loaded.
    std::map<std::string, std::atomic<bool>> failing;
    // save_before_unload calls, with how many services of that model were alive at the time.
    std::vector<std::pair<std::string, int>> saves;
    // How long an unload takes (the registry's lock is released meanwhile).
    std::chrono::milliseconds unload_delay{0};
};

class FakeService final : public ModelService {
public:
    FakeService(std::string id, bool suspendable, Journal& journal)
        : id_(std::move(id)), suspendable_(suspendable), journal_(journal) {
        journal_.calls.push_back("load " + id_);
        ++journal_.alive[id_];
        // A new Engine carries no failure latch; a woken one keeps it.
        if (const auto found = journal_.failing.find(id_); found != journal_.failing.end()) {
            found->second = false;
        }
    }

    ~FakeService() override {
        journal_.calls.push_back("unload " + id_);
        --journal_.alive[id_];
    }

    GenerationService& service() override { throw std::logic_error("fake service"); }

    bool suspendable() const override { return suspendable_; }

    void suspend() override { journal_.calls.push_back("sleep " + id_); }

    void resume() override { journal_.calls.push_back("wake " + id_); }

    bool failed() const override {
        const auto found = journal_.failing.find(id_);
        return found != journal_.failing.end() && found->second.load();
    }

    UnloadStoreSave save_before_unload() noexcept override {
        journal_.saves.emplace_back(id_, journal_.alive[id_]);
        std::this_thread::sleep_for(journal_.unload_delay);
        UnloadStoreSave out;
        out.attempted = true;
        out.written   = 2;
        out.seconds   = 0.25;
        return out;
    }

private:
    std::string id_;
    bool suspendable_;
    Journal& journal_;
};

ModelDefinition model(std::string id, std::vector<std::string> aliases = {}) {
    ModelDefinition out;
    out.id      = std::move(id);
    out.aliases = std::move(aliases);
    return out;
}

ModelServiceFactory factory(Journal& journal, std::vector<std::string> non_suspendable = {}) {
    return [&journal, non_suspendable](const ModelDefinition& definition) {
        const bool can_sleep = std::find(non_suspendable.begin(), non_suspendable.end(),
                                         definition.id) == non_suspendable.end();
        return std::make_unique<FakeService>(definition.id, can_sleep, journal);
    };
}

ModelState state_of(const ModelRegistry& registry, const std::string& id) {
    return registry.status(id)->state;
}

void lifecycle_under_one_slot() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    ModelRegistry registry({model("a", {"alpha"}), model("b"), model("c")}, policy,
                           factory(journal, {"c"}), true);
    expect(state_of(registry, "a") == ModelState::Unloaded, "nothing loads before it is asked");
    {
        auto lease = registry.acquire("alpha");
        expect(lease.model() == "a", "an alias resolves to its model");
        expect(state_of(registry, "a") == ModelState::Loaded, "acquire loads");
    }
    {
        auto lease = registry.acquire("b");
        expect(state_of(registry, "a") == ModelState::Sleeping, "the idle model sleeps for room");
        expect(state_of(registry, "b") == ModelState::Loaded, "the new model loads");
    }
    {
        auto lease = registry.acquire("a");
        expect(state_of(registry, "a") == ModelState::Loaded, "a sleeping model wakes");
        expect(state_of(registry, "b") == ModelState::Sleeping, "the other one sleeps");
    }
    {
        auto lease = registry.acquire("c");
        expect(state_of(registry, "a") == ModelState::Sleeping, "room again by sleep");
    }
    {
        auto lease = registry.acquire("b");
        expect(state_of(registry, "c") == ModelState::Unloaded,
               "a model that cannot sleep is unloaded for room");
        expect(journal.alive["c"] == 0, "its service is gone");
    }
    const std::vector<std::string> expected{"load a",  "sleep a", "load b",   "sleep b", "wake a",
                                            "sleep a", "load c",  "unload c", "wake b"};
    expect(journal.calls == expected, "the registry asked for exactly these transitions");
    bool unknown = false;
    try {
        (void)registry.acquire("nope");
    } catch (const ModelUnknown&) { unknown = true; }
    expect(unknown, "an unknown model is refused");
    bool not_loaded = false;
    try {
        (void)registry.acquire("c", false);
    } catch (const ModelNotLoaded&) { not_loaded = true; }
    expect(not_loaded, "autoload off refuses a model that is not loaded");
}

void leases_hold_models() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(5);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    auto held = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
    std::atomic<bool> loaded_b{false};
    std::thread other([&] {
        auto lease = registry.acquire("b");
        loaded_b   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    expect(!loaded_b, "a leased model is not displaced");
    held.reset();
    other.join();
    expect(loaded_b && state_of(registry, "a") == ModelState::Sleeping,
           "the waiting request proceeds once the lease ends");
}

void idle_sleep_and_events() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 2;
    policy.sleep_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    std::vector<ModelEvent> events;
    std::uint64_t cursor = registry.events(0, std::chrono::milliseconds(0), events);
    { auto lease = registry.acquire("a"); }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Sleeping &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    expect(state_of(registry, "a") == ModelState::Sleeping, "an idle model goes to sleep");
    cursor = registry.events(cursor, std::chrono::milliseconds(0), events);
    std::vector<std::string> states;
    for (const ModelEvent& event : events) { states.push_back(model_state_name(event.state)); }
    const std::vector<std::string> expected{"loading", "loaded", "unloading", "sleeping"};
    expect(states == expected, "the event stream reports every transition in order");
    registry.unload("a");
    expect(state_of(registry, "a") == ModelState::Unloaded && journal.alive["a"] == 0,
           "unload destroys a sleeping model");
    registry.load("b");
    registry.sleep("b");
    expect(state_of(registry, "b") == ModelState::Sleeping, "an explicit sleep");
    registry.load("b");
    expect(state_of(registry, "b") == ModelState::Loaded, "an explicit load wakes it");
}

void observing_is_not_use() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    policy.sleep_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("a")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    // A monitor polling the model (GET /props, /metrics) must not keep it awake.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Sleeping &&
           std::chrono::steady_clock::now() < deadline) {
        { auto observed = registry.observe("a"); }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    expect(state_of(registry, "a") == ModelState::Sleeping,
           "an observed but otherwise idle model goes to sleep");
}

void failed_model_reloads() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max    = 1;
    journal.failing["a"] = false;
    ModelRegistry registry({model("a")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    journal.failing["a"] = true;
    const auto deadline  = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Unloaded &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto status = registry.status("a");
    expect(status->state == ModelState::Unloaded && status->failed && journal.alive["a"] == 0,
           "a router unloads a model whose Engine failed and reports the failure");
    journal.failing["a"] = false;
    { auto lease = registry.acquire("a"); }
    expect(state_of(registry, "a") == ModelState::Loaded && !registry.status("a")->failed,
           "the next request loads the failed model again");
}

void acquire_does_not_route_to_a_failed_engine() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max    = 1;
    journal.failing["a"] = false;
    ModelRegistry registry({model("a")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    journal.failing["a"] = true;
    // At once, without waiting for the idle thread's pass.
    { auto lease = registry.acquire("a"); }
    const auto loads = std::count(journal.calls.begin(), journal.calls.end(), "load a");
    expect(loads >= 2,"a request that finds a failed Engine gets a fresh one");
    journal.failing["a"] = false;
}

void a_hold_outlives_the_first_load() {
    Journal journal;
    ModelRegistry registry({model("a")}, RegistryPolicy{}, factory(journal), true);
    registry.sleep("a", true, false);
    bool refused = false;
    try {
        (void)registry.acquire("a");
    } catch (const ModelNotLoaded&) { refused = true; }
    expect(refused && journal.alive["a"] == 0, "a held model that never loaded does not autoload");
    registry.load("a");
    { auto lease = registry.acquire("a"); }
    expect(state_of(registry, "a") == ModelState::Loaded, "an explicit load clears the hold");
}

void observing_with_nothing_loaded() {
    Journal journal;
    ModelRegistry registry({model("a"), model("b")}, RegistryPolicy{}, factory(journal), true);
    expect(!registry.observe("").has_value(), "no selector and nothing loaded observes nothing");
    bool unknown = false;
    try {
        (void)registry.observe("nope");
    } catch (const ModelUnknown&) { unknown = true; }
    expect(unknown, "an unknown explicit id is still refused");
}

void store_names_never_collide() {
    const std::vector<std::string> ids{"a/b", "a_b", "a%2Fb", "a.b", "a b", "A", "a", "..", "%",
                                       "%25", "-", "_", "a:b", "a\\b", "\xC3\xA9", "model-1.5"};
    for (const bool capitals : {true, false}) {
        std::set<std::string> seen;
        for (const std::string& id : ids) {
            const std::string name = store_directory_name(id, capitals);
            expect(name.find_first_of("/\\.: ") == std::string::npos, "a store name is one safe segment");
            expect(seen.insert(name).second, "distinct ids give distinct store names: " + id);
        }
    }
    // Case variants stay distinct on the local form (volumes may ignore case) and, being plain, on
    // the S3 form.
    expect(store_directory_name("A", true) != store_directory_name("a", true), "local case variants");
    expect(store_directory_name("A", false) != store_directory_name("a", false), "S3 case variants");
    expect(store_directory_name("Qwen", true) == "%51wen", "capitals are escaped locally");
    expect(store_directory_name("Qwen", false) == "Qwen", "and kept as they are for S3");
}

ModelDefinition with_artifact(std::string id, std::string artifact) {
    ModelDefinition out = model(std::move(id));
    out.options.artifact_path = std::move(artifact);
    return out;
}

void shared_state_files_are_refused() {
    const auto refused = [](const std::vector<ModelDefinition>& models) {
        try {
            check_model_state_paths(models);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    expect(!refused({with_artifact("a", "/m/a.ninfer"), with_artifact("b", "/m/b.ninfer")}),
           "distinct artifacts have distinct default state files");
    expect(refused({with_artifact("a", "/m/a.ninfer"), with_artifact("b", "/m/a.ninfer")}),
           "two models on one artifact would share its default state files");
    auto a = with_artifact("a", "/m/a.ninfer");
    auto b = with_artifact("b", "/m/b.ninfer");
    b.options.flash_next.expert_state_path = "/m/a.ninfer.expert-state";
    expect(refused({a, b}), "an explicit path equal to another model's default is refused");
    b.options.flash_next.expert_state_path.clear();
    b.options.flash_next.ngram_volume_path = "/m/shared.ngram";
    a.options.flash_next.ngram_volume_path = "/m/shared.ngram";
    expect(refused({a, b}), "one explicit n-gram volume for two models is refused");
    a.options.flash_next.ngram_volume_path.clear();
    b.options.flash_next.ngram_volume_path.clear();
    a.options.flash_next.save_expert_state = true;
    a.options.flash_next.expert_state_path = "/m/a.ninfer";
    expect(refused({a, b}), "a model's expert state may not land on its own artifact");
    a.options.flash_next.expert_state_path = "/m/x";
    a.options.flash_next.ngram_volume_path = "/m/x";
    expect(refused({a, b}), "a model's n-gram volume and expert state may not share a file");
    a.options.flash_next.expert_state_path.clear();
    a.options.flash_next.ngram_volume_path.clear();
    expect(!refused({a, b}), "a model's default n-gram volume and expert state are distinct files");
    a.options.flash_next.ngram_volume_path = "/m/a.ninfer";
    expect(refused({a, b}), "a model's n-gram volume may not land on its own artifact");
    a.options.flash_next.ngram_volume_path.clear();
    a.options.flash_next.default_expert_state_path = "/m/b.ninfer";
    expect(refused({a, b}), "a model's default expert state may not land on another model's artifact");
    a.options.flash_next.default_expert_state_path.clear();
    a.options.flash_next.save_expert_state = false;
    a.options.flash_next.expert_state_path.clear();
    a.options.request_log_jsonl = "/m/b.ninfer";
    expect(refused({a, b}), "the request log may not land on a model's artifact");
    a.options.request_log_jsonl = "/m/requests.jsonl";
    expect(!refused({a, b}), "a shared request log of its own is fine");
    b.options.request_log_jsonl = "/m/a.ninfer";
    expect(refused({a, b}), "a later model's own request log may not land on another model's artifact");
    b.options.request_log_jsonl = "/m/b-requests.jsonl";
    expect(!refused({a, b}), "each model may have a request log of its own");
    a.options.history_path = b.options.history_path = "/m/history.db";
    expect(!refused({a, b}), "models share one history");
    b.options.request_log_jsonl = "/m/x/../history.db";
    expect(refused({a, b}), "a model's request log may not be the history under another spelling");
    b.options.request_log_jsonl = "/m/history.db-wal";
    expect(refused({b}), "nor one of SQLite's own files beside it");
    b.options.request_log_jsonl = "/m/b-requests.jsonl";
    b.options.history_path      = "/m/./b.ninfer";
    expect(refused({b}), "the history may not land on a single model's artifact");
    a.options.history_path.clear();
    b.options.history_path.clear();
    // Same artifact basename in two folders, one shared NVMe directory: one scratch file.
    auto c = with_artifact("c", "/m/one/model.ninfer");
    auto d = with_artifact("d", "/m/two/model.ninfer");
    expect(!refused({c, d}), "same basenames in different folders are fine without an NVMe tier");
    for (auto* m : {&c, &d}) {
        m->options.context_cache.enabled          = true;
        m->options.flash_next.context_nvme_bytes  = 1ULL << 30;
        m->options.flash_next.context_nvme_dir    = "/scratch";
    }
    expect(refused({c, d}), "a shared NVMe directory would give same-named artifacts one scratch file");
    d.options.flash_next.context_nvme_dir = "/SCRATCH";
#if defined(_WIN32) || defined(__APPLE__)
    expect(refused({c, d}), "directories differing only in case are one on a case-insensitive volume");
#else
    expect(!refused({c, d}), "directories differing only in case are two on a case-sensitive volume");
#endif
    d.options.flash_next.context_nvme_dir = "/scratch2";
    expect(!refused({c, d}), "separate NVMe directories keep the scratch files apart");
}

void empty_selector_survives_unloading() {
    Journal journal;
    ModelRegistry registry({model("a"), model("b")}, RegistryPolicy{}, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    { auto lease = registry.acquire("b"); }
    registry.unload("a");
    registry.unload("b");
    auto lease = registry.acquire("");
    expect(lease.model() == "b", "an empty selector reaches the model that last served, though unloaded");
}

void empty_selector_follows_requests_not_loads() {
    Journal journal;
    ModelRegistry registry({model("a"), model("b")}, RegistryPolicy{}, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    registry.load("b"); // an administrative load is not a request
    auto lease = registry.acquire("");
    expect(lease.model() == "a", "an empty selector goes to the model that last served a request");
}

void empty_selector_prefers_last_served_over_other_residents() {
    Journal journal;
    ModelRegistry registry({model("a"), model("b")}, RegistryPolicy{}, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    registry.unload("a");
    registry.load("b");
    expect(!registry.observe("").has_value(), "status for the unloaded default observes nothing");
    auto lease = registry.acquire("");
    expect(lease.model() == "a", "an empty selector keeps the last-served model though another is resident");
}

void router_takes_the_largest_model_limit() {
    Journal journal;
    auto small                      = model("small");
    auto large                      = model("large");
    small.options.max_request_bytes = 8ULL << 20;
    large.options.max_request_bytes = 16ULL << 20;
    ModelRegistry registry({small, large}, RegistryPolicy{}, factory(journal), true);
    expect(registry.max_request_bytes() == (16ULL << 20),
           "the router's limit is the largest model's, even below the 384 MiB default");
}

void a_resumed_failed_service_is_rebuilt() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max    = 1;
    journal.failing["a"] = false;
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    journal.failing["a"] = true; // the latch survives suspend and resume
    { auto lease = registry.acquire("b"); } // a is idle and failed: it leaves for room
    auto lease = registry.acquire("a");
    expect(lease.model() == "a" && !journal.failing["a"].load(),
           "a request is leased a fresh service, not the failed one that was woken");
    expect(std::find(journal.calls.begin(), journal.calls.end(), "unload a") != journal.calls.end(),
           "the failed service was unloaded and built afresh first");
}

void a_waiting_request_can_be_cancelled() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(30);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    auto busy = registry.acquire("a"); // its lease leaves no room for b
    std::atomic<bool> gone{false};
    std::thread hang_up([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        gone = true;
    });
    const auto started = std::chrono::steady_clock::now();
    bool cancelled     = false;
    try {
        (void)registry.acquire("b", std::nullopt, [&] { return gone.load(); });
    } catch (const RequestCancelled&) { cancelled = true; }
    hang_up.join();
    expect(cancelled, "a request whose client left stops waiting for room");
    expect(std::chrono::steady_clock::now() - started < std::chrono::seconds(5),
           "it does not wait out the room timeout");
    expect(state_of(registry, "b") == ModelState::Unloaded, "the cancelled request loaded nothing");
    expect(journal.alive["b"] == 0, "and left no service behind");
}

void a_burst_for_a_cold_model_shares_its_load() {
    // Two requests for b while a holds the only slot: the first evicts a (slowly) and loads b. The
    // second was already waiting for room; once b is loading or loaded it must use b rather than
    // wait for room that b itself now occupies (it used to wait out the whole room timeout).
    Journal journal;
    journal.unload_delay = std::chrono::milliseconds(300);
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(10);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal, {"a"}), true);
    { auto warm = registry.acquire("a"); }
    std::string second_model, second_error;
    std::thread second([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100)); // a is unloading by now
        try {
            auto lease   = registry.acquire("b");
            second_model = lease.model();
        } catch (const std::exception& error) { second_error = error.what(); }
    });
    const auto started = std::chrono::steady_clock::now();
    {
        auto first = registry.acquire("b");
        expect(first.model() == "b", "the first request of the burst loads b");
    }
    second.join();
    expect(second_error.empty(), "the second request of the burst is served: " + second_error);
    expect(second_model == "b", "the second request uses the b the first one loaded");
    expect(std::chrono::steady_clock::now() - started < std::chrono::seconds(5),
           "and does not wait out the room timeout");
    expect(journal.alive["b"] == 1, "b loads once");
}

void selector_rewrite_changes_only_the_selector() {
    const auto rewrite = [](const std::string& body) {
        return with_model_selector(body, "big").value_or("<none>");
    };
    expect(rewrite(R"({"model":"alias","n":1})") == R"({"model":"big","n":1})",
           "a named selector is replaced in place");
    expect(rewrite(R"({ "a" : 1.10 , "model" : "x" , "b" : 1e400 })") ==
               R"({ "a" : 1.10 , "model" : "big" , "b" : 1e400 })",
           "numbers keep the text the client wrote");
    expect(rewrite(R"({"a":0.1000000000000000055511151231257827})") ==
               R"({"model":"big","a":0.1000000000000000055511151231257827})",
           "a missing selector is added without re-serialising the rest");
    expect(rewrite("{}") == R"({"model":"big"})", "an empty object gets just the selector");
    expect(rewrite(R"({"model":null})") == R"({"model":"big"})", "a non-string selector is replaced");
    expect(rewrite(R"({"x":{"model":"inner"},"model":"m"})") == R"({"x":{"model":"inner"},"model":"big"})",
           "a nested model member is left alone");
    expect(rewrite(R"({"model":"a","k":[1,{"model":2}]})") == R"({"model":"big","k":[1,{"model":2}]})",
           "an escaped key is matched by its decoded name");
    expect(rewrite(R"({"model":"a","model":"b"})") == R"({"model":"a","model":"big"})",
           "the last duplicate is the one a parser would use");
    expect(rewrite("[1]") == "<none>" && rewrite(R"({"model":"a")") == "<none>",
           "a body that is not an object is not rewritten");
    expect(is_json_content_type("Application/JSON; charset=utf-8") &&
               is_json_content_type("application/vnd.api+json") && !is_json_content_type("text/plain"),
           "the media type is matched without regard to case");
}

void single_model_mode() {
    Journal journal;
    ModelRegistry registry({model("only")}, RegistryPolicy{}, factory(journal), false);
    registry.load_startup_models();
    expect(state_of(registry, "only") == ModelState::Loaded, "single mode loads its model");
    auto lease = registry.acquire("");
    expect(lease.model() == "only", "a request naming no model gets the one model");
}

// A routed model runs keyless on loopback; the public address's access settings stay with the
// router, so --cors passed on to every model must not reach the model's own server.
void routed_models_leave_access_to_the_router() {
    ServeOptions started;
    started.host        = "0.0.0.0";
    started.port        = 9000;
    started.api_key     = "secret";
    started.admin_key   = "boss";
    started.enable_cors = true;
    started.allowed_hosts.push_back("gpubox.lan");
    started.max_context      = 4096;
    const ServeOptions inner = routed_model_options(started, "small");
    expect(inner.host == "127.0.0.1" && inner.port == 0 && inner.api_key.empty() &&
               inner.admin_key.empty() &&
               !inner.enable_cors && inner.allowed_hosts.empty() &&
               inner.model_id_override == std::optional<std::string>("small") &&
               inner.max_context == 4096,
           "a routed model keeps its own options but none of the router's access settings");
}

// A stand-in for a routed model's server: the same pre-routing check a real one runs, with the
// options routed_model_options() gives it, then 200 with the request headers it received.
struct FakeModelServer {
    httplib::Server server;
    std::thread listener;
    int port = 0;

    FakeModelServer() {
        port = server.bind_to_any_port("127.0.0.1");
        const ServeOptions inner = routed_model_options(ServeOptions{}, "a");
        const HostPolicy policy  = make_host_policy(inner.host, port, inner.allowed_hosts, "");
        server.set_pre_routing_handler([inner, policy](const httplib::Request& req,
                                                       httplib::Response& res) {
            return reject_untrusted_request(policy, inner, req, res)
                       ? httplib::Server::HandlerResponse::Handled
                       : httplib::Server::HandlerResponse::Unhandled;
        });
        server.Get(R"(.*)", [](const httplib::Request& req, httplib::Response& res) {
            std::string names;
            for (const auto& [name, value] : req.headers) {
                std::string lower = name;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                names += lower + "\n";
            }
            res.set_content(names, "text/plain");
        });
        listener = std::thread([this] { (void)server.listen_after_bind(); });
    }

    ~FakeModelServer() {
        server.stop();
        if (listener.joinable()) { listener.join(); }
    }
};

// The router's pre-routing handler runs the Host (keyless only), Origin and Sec-Fetch-Site checks
// on its public address, ahead of the key, over real HTTP; what a key or --cors lets in also gets
// through the keyless, CORS-less model behind it (the relay drops Host, Origin and Sec-Fetch-*).
void router_checks_host_and_origin() {
    enum class Access { Open, Keyed, Cors };
    for (const Access access : {Access::Open, Access::Keyed, Access::Cors}) {
        Journal journal;
        ModelRegistry registry({model("a")}, RegistryPolicy{}, factory(journal), true);
        FakeModelServer model_server;
        expect(model_server.port > 0, "the fake model could not bind a loopback port");
        auto ports = std::make_shared<RoutedPorts>();
        ports->set("a", model_server.port);
        ServeOptions options;
        options.host        = "127.0.0.1";
        options.enable_cors = access == Access::Cors;
        if (access == Access::Keyed) { options.api_key = "secret"; }
        auto logger = std::make_shared<spdlog::logger>("router-test");
        std::unique_ptr<RouterServer> router;
        for (int port = 18480; port < 18580 && !router; ++port) {
            options.port   = port;
            auto candidate = std::make_unique<RouterServer>(options, registry, ports, logger);
            if (candidate->bind()) { router = std::move(candidate); }
        }
        if (!router) {
            expect(false, "the router test could not bind a loopback port");
            return;
        }
        std::thread listener([&] { (void)router->listen(); });
        httplib::Client client("127.0.0.1", options.port);
        client.set_connection_timeout(5, 0);
        client.set_read_timeout(5, 0);
        const auto get = [&](const std::string& path, httplib::Headers headers) {
            if (access == Access::Keyed) { headers.emplace("Authorization", "Bearer secret"); }
            const auto result = client.Get(path, headers);
            if (!result) { return std::pair<int, std::string>{-1, ""}; }
            return std::pair<int, std::string>{result->status, result->body};
        };
        const std::string with = access == Access::Open    ? " (no key, no --cors)"
                                 : access == Access::Keyed ? " (with a key)"
                                                           : " (with --cors)";
        expect(get("/health", {}).first == 200, "a plain request reaches the router" + with);
        // A keyed router skips the Host check (a rebound page cannot send the key).
        const auto rebound = get("/health", {{"Host", "evil.example:8080"}});
        expect(access == Access::Keyed
                   ? rebound.first == 200
                   : rebound.first == 403 &&
                         rebound.second.find("host_not_allowed") != std::string::npos,
               "a rebinding Host gets 403 from a keyless router, 200 from a keyed one" + with);
        expect(get("/health", {{"Host", "192.168.1.5:8080"}}).first == 200,
               "an address Host passes the router" + with);
        // The router serves the dashboard page itself, without the key, behind the Host check.
        const auto page = client.Get("/dashboard");
        expect(page && page->status == 200 &&
                   page->get_header_value("Content-Type") == "text/html; charset=utf-8" &&
                   page->get_header_value("Content-Security-Policy").find("default-src 'none'") !=
                       std::string::npos &&
                   page->get_header_value("X-Content-Type-Options") == "nosniff" &&
                   page->body.rfind("<!doctype html>", 0) == 0,
               "the router did not serve the dashboard without a key" + with);
        const auto rebound_page =
            client.Get("/dashboard", httplib::Headers{{"Host", "evil.example:8080"}});
        expect(rebound_page && rebound_page->status == (access == Access::Keyed ? 200 : 403),
               "the dashboard and the router's Host check disagree" + with);
        if (access == Access::Keyed) {
            const auto keyless_status = client.Get("/metrics");
            const auto keyless_post   = client.Post("/dashboard", "", "text/plain");
            expect(keyless_status && keyless_status->status == 401 && keyless_post &&
                       keyless_post->status == 401,
                   "only GET /dashboard skips the router's key");
            // Any name reaches a keyed router, and the relay (which sends its own Host) gets the
            // request past the loopback model's Host check.
            expect(get("/v1/echo?model=a", {{"Host", "gpubox.tailnet.example:8080"}}).first == 200,
                   "a keyed router did not relay a request under another Host name");
        }
        const auto foreign = get("/v1/models", {{"Origin", "http://evil.example"}});
        // A link on another site to one of the pages, and a game in Chat's preview reloading
        // itself.
        for (const char* path : {"/dashboard", "/dashboard/history", "/chat", "/chat/preview"}) {
            expect(get(path, {{"Sec-Fetch-Site", "cross-site"}}).first == 200,
                   std::string(path) + " could not be opened from another site" + with);
        }
        const auto cross   = get("/v1/models", {{"Sec-Fetch-Site", "cross-site"}});
        // A browser request from another site, relayed to the model.
        const auto relayed = get("/v1/echo?model=a", {{"Origin", "http://evil.example"},
                                                      {"Sec-Fetch-Site", "cross-site"},
                                                      {"Sec-Fetch-Mode", "cors"}});
        if (access == Access::Open) {
            expect(foreign.first == 403 &&
                       foreign.second.find("origin_not_allowed") != std::string::npos,
                   "a foreign Origin gets 403 from a keyless router");
            expect(cross.first == 403 &&
                       cross.second.find("cross_site_request") != std::string::npos,
                   "a cross-site request gets 403 from a keyless router");
            expect(relayed.first == 403, "a keyless router relays no cross-site request");
            expect(get("/v1/models", {{"Origin", "http://localhost:" +
                                                     std::to_string(options.port)}})
                           .first == 200,
                   "the router's own origin passes");
        } else {
            expect(foreign.first == 200 && cross.first == 200,
                   "a key or --cors decides browser access on its own" + with);
            expect(relayed.first == 200, "the model refused a request the router let in" + with);
            expect(relayed.second.find("origin\n") == std::string::npos &&
                       relayed.second.find("sec-fetch-") == std::string::npos &&
                       relayed.second.find("authorization\n") == std::string::npos,
                   "the relay passed Origin, Sec-Fetch-* or credentials to the model" + with);
        }
        router->stop();
        listener.join();
    }
}

void catalog() {
    const auto preset = parse_preset_file(R"(
version = 1
; shared by every model
[*]
max-context = 8192
model-suspend = true

[small]
model = /models/small.ninfer
alias = s, tiny
kv-capacity = 4096
load-on-startup = true

[big]
artifact = "/models/big.ninfer"
model-suspend = false
)");
    const auto models = build_catalog(std::nullopt, preset, {"--kv-capacity", "16384"});
    expect(models.size() == 2, "two models from the preset");
    const CatalogModel& small = models[0].id == "small" ? models[0] : models[1];
    const CatalogModel& big   = models[0].id == "small" ? models[1] : models[0];
    expect(small.artifact == "/models/small.ninfer" && small.load_on_startup,
           "path and startup flag");
    expect(small.aliases == std::vector<std::string>({"s", "tiny"}), "aliases");
    const std::vector<std::string> small_arguments{"--max-context", "8192", "--model-suspend",
                                                   "--kv-capacity", "4096", "--kv-capacity",
                                                   "16384"};
    expect(small.arguments == small_arguments,
           "global, then model, then command line, so the command line wins");
    expect(big.artifact == "/models/big.ninfer", "quoted path");
    const std::vector<std::string> big_arguments{"--max-context", "8192", "--kv-capacity",
                                                 "16384"};
    expect(big.arguments == big_arguments, "a model's false boolean undoes the global true");
    {
        const auto valued = build_catalog(
            std::nullopt,
            parse_preset_file("[*]\nmxfp8-experts = on\ndspark-adaptive = off\n[a]\nmodel=/x.ninfer\n"
                              "mxfp8-experts = Off\n"),
            {});
        const std::vector<std::string> valued_arguments{"--dspark-adaptive", "off", "--mxfp8-experts", "off"};
        expect(valued.size() == 1 && valued[0].arguments == valued_arguments,
               "on/off values of value-taking options are passed through, not read as booleans");
    }
    {
        // alias-lora / alias-graft add the alias and say what it stands for.
        const auto with_alias = build_catalog(
            std::nullopt,
            parse_preset_file("[a]\nmodel=/x.ninfer\nalias = plain\nlora = heretic=/l\n"
                              "graft = uncensored=/v.gguf\ngraft = persona=/p\n"
                              "alias-lora = a-heretic=heretic\nalias-lora = a-both=heretic\n"
                              "alias-graft = a-both=persona+uncensored\n"),
            {});
        const CatalogModel& a = with_alias[0];
        expect(a.aliases == std::vector<std::string>({"plain", "a-heretic", "a-both"}),
               "alias-lora / alias-graft add their alias once");
        expect(a.alias_fields.size() == 2 && a.alias_fields.at("a-heretic").lora == "heretic" &&
                   !a.alias_fields.at("a-heretic").graft &&
                   a.alias_fields.at("a-both").graft == "persona+uncensored",
               "each alias records its fields");
        const auto refused = [](const std::string& text, const std::string& needle) {
            try {
                (void)build_catalog(std::nullopt, parse_preset_file(text), {});
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find(needle) != std::string::npos;
            }
            return false;
        };
        expect(refused("[a]\nmodel=/x.ninfer\nalias-lora = h=heretic\n", "does not load"),
               "an alias-lora naming a LoRA the model does not load is refused");
        expect(refused("[a]\nmodel=/x.ninfer\ngraft = u=/v\nalias-graft = h=u+missing\n",
                       "does not load"),
               "every part of a combined alias-graft must be loaded");
        for (const char* selection : {"u+", "+u", "u++u"}) {
            expect(refused(std::string("[a]\nmodel=/x.ninfer\ngraft = u=/v\nalias-graft = h=") +
                               selection + "\n",
                           "empty part"),
                   std::string("an alias-graft with an empty part is refused: ") + selection);
        }
        expect(refused("[a]\nmodel=/x.ninfer\nalias-lora = heretic\n", "ALIAS=NAME"),
               "alias-lora needs ALIAS=NAME");
        expect(refused("[*]\nalias-lora = h=x\n[a]\nmodel=/x.ninfer\n", "own section"),
               "alias-lora is per model");
        expect(refused("[a]\nmodel=/x.ninfer\nlora = x=/l\nalias-lora = h=x\n"
                       "[b]\nmodel=/y.ninfer\nalias = h\n",
                       "used twice"),
               "an alias-lora alias cannot also name another model");
    }
    bool router_key = false;
    try {
        (void)build_catalog(std::nullopt,
                            parse_preset_file("[a]\nmodel=/x.ninfer\nunload-idle-seconds=5\n"), {});
    } catch (const std::invalid_argument&) { router_key = true; }
    expect(router_key, "a preset may not set a router option per model");
    // The router answers on the public address, so its Host check is the one that counts.
    bool allowed_host_key = false;
    try {
        (void)build_catalog(std::nullopt,
                            parse_preset_file("[a]\nmodel=/x.ninfer\nallowed-host=gpubox\n"), {});
    } catch (const std::invalid_argument& error) {
        allowed_host_key = std::string(error.what()).find("owned by the router") != std::string::npos;
    }
    expect(allowed_host_key, "a preset may not set allowed-host per model");
    bool empty_name = false;
    try {
        (void)parse_preset_file("[ ]\nmodel=/x.ninfer\n");
    } catch (const std::invalid_argument&) { empty_name = true; }
    expect(empty_name, "a preset section needs a name");
    bool duplicate = false;
    try {
        (void)build_catalog(
            std::nullopt,
            parse_preset_file("[a]\nmodel=/x.ninfer\nalias=b\n[b]\nmodel=/y.ninfer\n"), {});
    } catch (const std::invalid_argument&) { duplicate = true; }
    expect(duplicate, "an alias may not repeat another model's id");

    const auto directory = std::filesystem::temp_directory_path() / "ninfer_catalog_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory / "nested");
    std::ofstream(directory / "flat.ninfer") << "x";
    std::ofstream(directory / "nested" / "weights.ninfer") << "x";
    std::ofstream(directory / "readme.txt") << "x";
    const auto found = discover_models(directory);
    expect(found.size() == 2 && found[0].id == "flat" && found[1].id == "nested",
           "a models directory yields its artifacts and single-artifact subdirectories");
    std::filesystem::remove_all(directory);
}

} // namespace

// An unload saves the model's context store while its service is alive, then frees it and gives the
// heap back, and the router hears of it once; a failed load is reported too.
void unload_saves_then_releases() {
    Journal journal;
    std::vector<ModelReleaseEvent> released;
    ModelRegistry registry(
        {model("a"), model("broken")}, RegistryPolicy{}, [&](const ModelDefinition& definition)
            -> std::unique_ptr<ModelService> {
            if (definition.id == "broken") { throw std::runtime_error("does not fit"); }
            return std::make_unique<FakeService>(definition.id, false, journal);
        },
        true, [&](const ModelReleaseEvent& event) { released.push_back(event); });
    { auto lease = registry.acquire("a"); }
    registry.unload("a");
    expect(journal.saves.size() == 1 && journal.saves[0].first == "a",
           "the unload asked the model to save its context store once");
    expect(!journal.saves.empty() && journal.saves[0].second == 1,
           "the save ran before the service was destroyed");
    expect(journal.alive["a"] == 0, "the service is gone after the unload");
    expect(released.size() == 1 && released[0].model == "a" && !released[0].failed_load &&
               released[0].save.written == 2,
           "the release event carries the save");
#if defined(__GLIBC__) && defined(__linux__)
    expect(!released.empty() && released[0].heap.trimmed && released[0].heap.resident_before != 0,
           "the heap was released and measured");
#endif
    bool threw = false;
    try {
        (void)registry.acquire("broken");
    } catch (const ModelLoadFailed&) { threw = true; }
    expect(threw, "the failed load still fails the request");
    expect(released.size() == 2 && released[1].model == "broken" && released[1].failed_load &&
               !released[1].save.attempted,
           "a failed load releases the heap and says so, with no save");
    expect(journal.saves.size() == 1, "a failed load saves nothing");
}

void unload_description() {
    UnloadStoreSave save;
    HeapRelease heap;
    heap.resident_before = 7ULL << 30;
    heap.resident_after  = 1ULL << 30;
    expect(describe_unload(save, heap) == "RAM 7.00 -> 1.00 GiB (6.00 GiB returned to the system)",
           "no store: only the RAM");
    HeapRelease held = heap;
    held.heap_in_use = 3ULL << 30;
    expect(describe_unload(save, held) ==
               "RAM 7.00 -> 1.00 GiB (6.00 GiB returned to the system); 3.00 GiB of heap still in use",
           "heap the allocator still counts as allocated is named");
    save.attempted = true;
    save.written   = 3;
    save.unsaved   = 1;
    save.seconds   = 20.04;
    expect(describe_unload(save, {}) == "context store: 3 saved in 20.0 s, 1 not saved (out of time)",
           "a save that ran out of time says so");
    save.error = "disk full";
    expect(describe_unload(save, {}).find("save failed after 20.0 s (disk full), unloading anyway") !=
               std::string::npos,
           "a failed save says the unload went ahead");
    UnloadStoreSave skipped;
    skipped.skipped = "the model is asleep";
    expect(describe_unload(skipped, {}) == "context store: not saved (the model is asleep)",
           "a skipped save says why");
}

// The production save path (save_context_before_unload) through a fake target: what it asks of
// the model on each path, and what it reports.
struct FakeTarget final : UnloadStoreTarget {
    bool enabled = true, is_failed = false, is_asleep = false, throw_on_flush = false,
         throw_on_enabled = false;
    std::uint32_t seconds = 60;
    ninfer::ContextStoreFlushReport report{.written = 3, .unsaved = 0};
    std::vector<std::string> calls;
    std::chrono::milliseconds budget{0};
    bool store_enabled() const override {
        if (throw_on_enabled) { throw std::runtime_error("options gone"); }
        return enabled;
    }
    bool failed() const override { return is_failed; }
    bool asleep() const override { return is_asleep; }
    void hold_asleep() override { calls.push_back("hold asleep"); }
    std::uint32_t flush_seconds() const override { return seconds; }
    ninfer::ContextStoreFlushReport flush(std::chrono::milliseconds b) override {
        calls.push_back("flush");
        budget = b;
        if (throw_on_flush) { throw std::runtime_error("disk full"); }
        return report;
    }
};

void save_before_unload_paths() {
    {
        FakeTarget t;
        t.enabled = false;
        const auto s = save_context_before_unload(t);
        expect(!s.attempted && s.skipped.empty() && s.error.empty() && t.calls.empty(),
               "no store: nothing asked, nothing reported");
    }
    {
        FakeTarget t;
        const auto s = save_context_before_unload(t);
        expect(s.attempted && s.written == 3 && s.unsaved == 0 && s.error.empty(),
               "enabled: the flush's counts are reported");
        expect(t.calls == std::vector<std::string>{"flush"}, "enabled: one flush, no hold");
        expect(t.budget == std::chrono::milliseconds(kUnloadStoreSaveBudget),
               "the switch budget caps a longer --context-store-flush-seconds");
    }
    {
        FakeTarget t;
        t.seconds = 5;
        t.report  = {.written = 1, .unsaved = 2};
        const auto s = save_context_before_unload(t);
        expect(t.budget == std::chrono::seconds(5), "a shorter flush budget is kept");
        expect(s.attempted && s.unsaved == 2 && s.error.empty(),
               "a flush that ran out of time reports what it left unsaved");
    }
    {
        FakeTarget t;
        t.is_failed = true;
        const auto s = save_context_before_unload(t);
        expect(!s.attempted && s.skipped == "the model failed" && t.calls.empty(),
               "failed: skipped without touching the model");
    }
    {
        FakeTarget t;
        t.is_asleep = true;
        const auto s = save_context_before_unload(t);
        expect(!s.attempted && s.skipped == "the model is asleep",
               "asleep: skipped");
        expect(t.calls == std::vector<std::string>{"hold asleep"},
               "asleep: held asleep for teardown, never flushed (which would wake it)");
    }
    {
        FakeTarget t;
        t.throw_on_flush = true;
        const auto s = save_context_before_unload(t);
        expect(s.attempted && s.error == "disk full", "a throwing flush is reported, not thrown");
    }
    {
        FakeTarget t;
        t.throw_on_enabled = true;
        const auto s = save_context_before_unload(t);
        expect(!s.attempted && s.error == "options gone" && t.calls.empty(),
               "an exception before the flush is reported, not thrown");
    }
}

#if defined(__GLIBC__) && defined(__linux__)
// The mechanism behind the router's retained RAM: blocks freed into per-thread arenas stay
// resident while a live block sits above them, until the allocator is trimmed.
void freed_arena_memory_goes_back() {
    constexpr std::size_t kBlock   = 64 * 1024; // below glibc's mmap threshold: arena memory
    constexpr std::size_t kPerThread = 1024;    // 64 MiB per thread
    constexpr int kThreads         = 4;
    std::vector<std::vector<void*>> kept(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::vector<void*> blocks;
            for (std::size_t i = 0; i < kPerThread; ++i) {
                void* block = std::malloc(kBlock);
                std::memset(block, 0x5a, kBlock);
                blocks.push_back(block);
            }
            // Free all but every 32nd block: the survivors pin each heap's top, so free() alone
            // cannot shrink it.
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                if (i % 32 == 31) {
                    kept[t].push_back(blocks[i]);
                } else {
                    std::free(blocks[i]);
                }
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }
    const HeapRelease heap = release_freed_heap();
    const std::uint64_t returned =
        heap.resident_before > heap.resident_after ? heap.resident_before - heap.resident_after : 0;
    expect(heap.trimmed, "glibc trims");
    expect(returned >= (128ULL << 20),
           "most of the 248 MiB freed into arenas went back to the system (returned " +
               std::to_string(returned >> 20) + " MiB)");
    for (auto& blocks : kept) {
        for (void* block : blocks) { std::free(block); }
    }
}
#endif

int main() {
    try {
        unload_saves_then_releases();
        unload_description();
        save_before_unload_paths();
#if defined(__GLIBC__) && defined(__linux__)
        freed_arena_memory_goes_back();
#endif
        lifecycle_under_one_slot();
        leases_hold_models();
        idle_sleep_and_events();
        observing_is_not_use();
        failed_model_reloads();
        acquire_does_not_route_to_a_failed_engine();
        a_hold_outlives_the_first_load();
        observing_with_nothing_loaded();
        store_names_never_collide();
        shared_state_files_are_refused();
        a_waiting_request_can_be_cancelled();
        a_burst_for_a_cold_model_shares_its_load();
        empty_selector_survives_unloading();
        empty_selector_follows_requests_not_loads();
        empty_selector_prefers_last_served_over_other_residents();
        router_takes_the_largest_model_limit();
        a_resumed_failed_service_is_rebuilt();
        selector_rewrite_changes_only_the_selector();
        single_model_mode();
        routed_models_leave_access_to_the_router();
        router_checks_host_and_origin();
        catalog();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "model registry: ok\n";
    return 0;
}
