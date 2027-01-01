// The long-term history store (serve/history_store.h), host only, on real files:
//   - totals: samples and requests add up, per model, at every level of detail, and survive a
//   reopen;
//   - timeline: bucket widths follow the range, and days follow the reader's clock;
//   - requests: paging, sorting, range and model filters;
//   - limit: the file stays under its limit and gives up the oldest requests, not the totals;
//   - files: another program's database, a newer version's and a text file are refused untouched;
//   - sharing: two stores on one file lose nothing; clear() empties it.
#include "serve/history_store.h"

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>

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

// A write that fails is reported, never thrown: every store here treats a report as a failure.
void no_warning(const std::string& message) { check(false, "unexpected warning: " + message); }

struct TempDir {
    fs::path path = fs::temp_directory_path() /
                    ("ninfer-history-test-" + std::to_string(std::random_device{}()));

    TempDir() { fs::create_directories(path); }

    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }

    [[nodiscard]] std::string file(const char* name) const { return (path / name).string(); }
};

std::int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

constexpr std::int64_t kDay = 86'400'000;

HistoryRequest request(std::int64_t at, const char* model, std::uint64_t prompt,
                       std::uint64_t output, double seconds) {
    HistoryRequest r;
    r.finished_ms         = at;
    r.model               = model;
    r.protocol            = "openai";
    r.outcome             = "stop";
    r.prompt_tokens       = prompt;
    r.cached_tokens       = prompt / 4;
    r.output_tokens       = output;
    r.total_seconds       = seconds;
    r.first_token_seconds = seconds / 10;
    r.tokens_per_second   = double(output) / seconds;
    return r;
}

HistorySample sample(std::int64_t at, const char* model, std::uint64_t output) {
    HistorySample s;
    s.at_ms               = at;
    s.model               = model;
    s.seconds             = 10;
    s.prefill_tokens      = 600;
    s.output_tokens       = output;
    s.decode_tokens       = output;
    s.decode_seconds      = 5;
    s.energy_joules       = 3000;
    s.temperature_celsius = 60;
    return s;
}

std::int64_t column(const Json& table, std::size_t row, const char* name) {
    for (std::size_t i = 0; i < table.at("columns").size(); ++i) {
        if (table["columns"][i] == name) {
            return table.at("rows").at(row).at(i).get<std::int64_t>();
        }
    }
    throw std::runtime_error(std::string("no column ") + name);
}

void totals(const TempDir& dir) {
    const std::int64_t now = now_ms();
    {
        HistoryStore store(dir.file("totals.db"), kDefaultHistoryMaxBytes, no_warning);
        for (int i = 0; i < 3; ++i) { store.add(sample(now - i * 10'000, "alpha", 500)); }
        store.add(sample(now - 40 * kDay, "beta", 700));
        store.add(request(now, "alpha", 1000, 500, 10));
        auto refused    = request(now, "alpha", 0, 0, 0);
        refused.outcome = "rejected";
        refused.error   = "context_length_exceeded";
        store.add(refused);
    }
    HistoryStore store(dir.file("totals.db"), kDefaultHistoryMaxBytes, no_warning);
    const Json all = Json::parse(store.summary(0));
    check(all["totals"]["output"] == 2200 && all["totals"]["prefill"] == 2400 &&
              all["totals"]["prompt"] == 1000 && all["totals"]["cached"] == 250 &&
              all["totals"]["requests"] == 2 && all["totals"]["failed"] == 1,
          "totals: everything recorded adds up after a reopen: " + all["totals"].dump());
    check(all["totals"]["energy"] == 12000.0 && all["totals"]["temperature"] == 60.0,
          "totals: energy adds up and temperature is a peak");
    check(all["models"]["rows"].size() == 2 && all["models"]["rows"][0][0] == "alpha",
          "totals: one row per model, busiest first");
    check(all["records"]["top_speed"]["value"] == 140.0 &&
              all["records"]["top_speed"]["model"] == "beta" &&
              all["records"]["longest_prompt"]["value"] == 1000.0 &&
              all["records"]["fastest_reply"]["value"] == 50.0,
          "totals: records keep the best and who set it: " + all["records"].dump());
    const Json beta = Json::parse(store.timeline({now - 60 * kDay, now + 1000, "beta"}, 100, 0));
    check(beta["rows"].size() == 1 && column(beta, 0, "output") == 700,
          "totals: a model filter keeps the others out");
    check(Json::parse(store.timeline({now - kDay, now + 1000, "nobody"}, 100, 0))["rows"].empty(),
          "totals: an unknown model has no rows");
}

void timeline(const TempDir& dir) {
    HistoryStore store(dir.file("timeline.db"), kDefaultHistoryMaxBytes, no_warning);
    const std::int64_t now = now_ms();
    store.add(sample(now - 30'000, "alpha", 10));
    store.flush();
    const auto bucket = [&](std::int64_t back, int points) {
        const Json out = Json::parse(store.timeline({now - back, now, ""}, points, 0));
        check(out["rows"].size() == 1 && column(out, 0, "output") == 10,
              "timeline: every range sees the sample");
        return out["bucket_s"].get<int>();
    };
    check(bucket(3'600'000, 360) == 10 && bucket(3'600'000, 120) == 30,
          "timeline: an hour is 10 s or 30 s buckets");
    check(bucket(kDay, 300) == 300, "timeline: a day is 5 min buckets");
    check(bucket(30 * kDay, 30) == 86400, "timeline: 30 days in 30 points is days");
    check(bucket(5 * kDay, 100000) == 300, "timeline: past 3 days there is no finer detail");
    check(bucket(365 * kDay, 100000) == 1800, "timeline: past 90 days half hours are left");

    // 23:30 UTC belongs to the next day for a reader an hour ahead.
    const std::int64_t late = (now / kDay - 2) * kDay + 23 * 3'600'000 + 1'800'000;
    store.add(sample(late, "alpha", 77));
    store.flush();
    const auto day_of = [&](int offset) {
        const Json days = Json::parse(store.summary(offset))["days"];
        return days["rows"][0][0].get<std::int64_t>();
    };
    check(day_of(0) == late / kDay && day_of(60) == late / kDay + 1,
          "timeline: days follow the reader's clock");
}

void clock_changes(const TempDir& dir) {
    HistoryStore store(dir.file("clocks.db"), kDefaultHistoryMaxBytes, no_warning);
    // An hour ahead of UTC until 01:00 UTC on a day some weeks ago, two hours from then on.
    constexpr std::int64_t kHour = 3'600'000;
    const std::int64_t midnight  = (now_ms() / kDay - 20) * kDay;
    const HistoryZone zone(60, {{midnight + kHour, 120}});
    store.add(sample(midnight - 90 * 60'000, "alpha", 1)); // 23:30, the day before
    store.add(sample(midnight - 30 * 60'000, "alpha", 2)); // 00:30, the day itself
    store.add(sample(midnight + 21 * kHour, "alpha", 4));  // 23:00, still that day
    store.add(sample(midnight + 22 * kHour, "alpha", 8));  // 00:00, the day after
    store.flush();
    const Json days = Json::parse(store.summary(zone))["days"];
    check(days["rows"].size() == 3 && column(days, 1, "output") == 6,
          "clocks: the day they change is 23 hours");
    const Json line =
        Json::parse(store.timeline({midnight - kHour, midnight + 2 * kDay, ""}, 3, zone));
    check(line["bucket_s"] == 86400 && line["rows"].size() == 2 &&
              line["rows"][0][0] == midnight - kHour && column(line, 0, "output") == 6 &&
              line["rows"][1][0] == midnight + 22 * kHour && column(line, 1, "output") == 8,
          "clocks: columns are local days and say when they start: " + line.dump());
    // Back an hour instead: 01:30 comes twice, and hours stay apart.
    const HistoryZone back(120, {{midnight, 60}});
    store.clear();
    store.add(sample(midnight - 30 * 60'000, "alpha", 1));
    store.add(sample(midnight + 30 * 60'000, "alpha", 2));
    store.flush();
    check(Json::parse(store.timeline({midnight - kHour, midnight + kHour, ""}, 2, back))["rows"]
                  .size() == 2,
          "clocks: an hour shown twice is two columns");
}

void requests(const TempDir& dir) {
    HistoryStore store(dir.file("requests.db"), kDefaultHistoryMaxBytes, no_warning);
    const std::int64_t now = now_ms();
    for (int i = 0; i < 25; ++i) {
        store.add(request(now - i * 1000, i % 2 ? "alpha" : "beta", 100 + i, 50, 1 + (i * 7) % 25));
    }
    store.flush();
    const HistoryRange all{now - kDay, now + 1, ""};
    const Json first = Json::parse(store.requests(all, HistorySort::Newest, 10, 0));
    const Json last  = Json::parse(store.requests(all, HistorySort::Newest, 10, 20));
    check(first["total"] == 25 && first["requests"].size() == 10 &&
              first["requests"][0]["at"] == now,
          "requests: the newest page first");
    check(last["requests"].size() == 5 && last["requests"][4]["prompt"] == 124,
          "requests: the last page holds the oldest");
    const Json slow = Json::parse(store.requests(all, HistorySort::Slowest, 1, 0));
    check(slow["requests"][0]["total_s"] == 25.0, "requests: slowest first when asked");
    const Json alpha =
        Json::parse(store.requests({now - 5000, now + 1, "alpha"}, HistorySort::Newest, 100, 0));
    check(alpha["total"] == 3, "requests: range and model filters combine");
}

void limit(const TempDir& dir) {
    const std::string path = dir.file("limit.db");
    HistoryStore store(path, kMinimumHistoryMaxBytes, no_warning);
    const std::int64_t now = now_ms();
    constexpr int kAdded   = 80'000; // well past what 8 MiB holds
    for (int i = 0; i < kAdded; ++i) {
        auto long_row  = request(now - kAdded + i, "alpha", 1, 1, 1);
        long_row.error = std::string(100, 'x');
        store.add(long_row);
        if (i % 4000 == 3999) { store.flush(); }
    }
    store.flush();
    check(fs::file_size(path) <= kMinimumHistoryMaxBytes,
          "limit: the file is " + std::to_string(fs::file_size(path)) + " bytes");
    const Json all    = Json::parse(store.summary(0));
    const auto kept   = all["file"]["requests"].get<int>();
    const Json newest = Json::parse(store.requests({0, now + 1, ""}, HistorySort::Newest, 1, 0));
    check(kept > 20'000 && kept < kAdded, "limit: " + std::to_string(kept) + " requests kept");
    check(newest["requests"][0]["at"] == now - 1, "limit: the newest request is kept");
    check(all["totals"]["requests"] == kAdded, "limit: the totals still count every request");
}

void run(const std::string& path, const char* sql) {
    sqlite3* db = nullptr;
    sqlite3_open(path.c_str(), &db);
    check(sqlite3_exec(db, sql, nullptr, nullptr, nullptr) == SQLITE_OK, "test setup");
    sqlite3_close(db);
}

void lower_limit(const TempDir& dir) {
    const std::string path = dir.file("lower.db");
    { HistoryStore store(path, 128ULL << 20, no_warning); }
    run(path,
        "INSERT INTO models VALUES(1,'alpha');"
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<700000) "
        "INSERT INTO requests(at,model,protocol,outcome,error,prompt,cached,output,thinking,"
        "queue_s,first_s,total_s,speed,drafted,accepted,media,tools) SELECT i,1,'p','stop',"
        "'a longer piece of text that stands in for an error',1,1,1,1,1,1,1,1,1,1,1,1 FROM n");
    const auto before = fs::file_size(path);
    HistoryStore store(path, kMinimumHistoryMaxBytes, no_warning);
    check(before > 64ULL << 20 && fs::file_size(path) <= kMinimumHistoryMaxBytes,
          "lower limit: " + std::to_string(before) + " bytes became " +
              std::to_string(fs::file_size(path)) + " on opening");
    const Json left = Json::parse(store.requests({0, 1 << 30, ""}, HistorySort::Newest, 1, 0));
    check(left["total"] > 1000 && left["requests"][0]["at"] == 700000,
          "lower limit: the newest requests are kept");
}

void files(const TempDir& dir) {
    const auto refused = [](const std::string& path) {
        try {
            HistoryStore store(path, kDefaultHistoryMaxBytes, no_warning);
        } catch (const std::runtime_error&) { return true; }
        return false;
    };
    const std::string text = dir.file("notes.txt");
    const std::string body = "not a database, and long enough not to look like an empty one";
    std::ofstream(text, std::ios::binary) << body;
    check(refused(text), "files: a text file is refused");
    std::ifstream in(text, std::ios::binary);
    check(std::string(std::istreambuf_iterator<char>(in), {}) == body, "files: and left alone");

    run(dir.file("other.db"), "CREATE TABLE theirs(x)");
    check(refused(dir.file("other.db")), "files: another program's database is refused");
    { HistoryStore store(dir.file("newer.db"), kDefaultHistoryMaxBytes, no_warning); }
    run(dir.file("newer.db"), "PRAGMA user_version=99");
    check(refused(dir.file("newer.db")), "files: a newer version's file is refused");
    check(refused(dir.file("no/such/folder/x.db")), "files: a missing folder is refused");
}

void sharing(const TempDir& dir) {
    const std::string path = dir.file("shared.db");
    const std::int64_t now = now_ms();
    HistoryStore one(path, kDefaultHistoryMaxBytes, no_warning);
    HistoryStore two(path, kDefaultHistoryMaxBytes, no_warning);
    for (int i = 0; i < 500; ++i) {
        one.add(request(now, "alpha", 1, 1, 1));
        two.add(request(now, "beta", 1, 1, 1));
        if (i % 50 == 0) { one.flush(); }
    }
    one.flush();
    two.flush();
    check(Json::parse(one.summary(0))["totals"]["requests"] == 1000,
          "sharing: two servers on one file lose nothing");
    // A backup tool, say, still reading the file does not make clearing fail.
    sqlite3* reader = nullptr;
    sqlite3_open(path.c_str(), &reader);
    sqlite3_exec(reader, "BEGIN; SELECT count(*) FROM requests", nullptr, nullptr, nullptr);
    one.clear();
    sqlite3_close(reader);
    const Json empty = Json::parse(two.summary(0));
    check(empty["totals"]["requests"] == 0 && empty["file"]["requests"] == 0 &&
              empty["since_ms"].is_null() && empty["records"].empty(),
          "sharing: clear empties the file for both");
    one.add(request(now, "alpha", 1, 1, 1));
    one.flush();
    check(Json::parse(one.summary(0))["totals"]["requests"] == 1,
          "sharing: it records after a clear");
}

} // namespace

int main() {
    const TempDir dir;
    try {
        totals(dir);
        timeline(dir);
        clock_changes(dir);
        requests(dir);
        limit(dir);
        lower_limit(dir);
        files(dir);
        sharing(dir);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) { return 1; }
    std::puts("history store checks passed");
    return 0;
}
