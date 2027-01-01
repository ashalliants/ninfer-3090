#include "serve/history_store.h"

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer::serve {
namespace {

using Json = nlohmann::json;

constexpr int kSchemaVersion = 1;
// 'NInH': marks the file as this store's, so another program's database is refused, not written to.
constexpr std::int64_t kApplicationId = 0x4E496E48;
// How long a write waits for another process that is using the file.
constexpr int kBusyMs = 5000;

// The detail totals are kept at, in seconds, and for how long (0: for good).
struct Detail {
    std::int64_t span;
    std::int64_t keep;
};

constexpr std::array<Detail, 3> kDetails{{{10, 3 * 86400}, {300, 90 * 86400}, {1800, 0}}};

// Records waiting for the writer. A disk that stalls for hours must not grow the process.
constexpr std::size_t kMaximumQueued = 8192;
constexpr int kPageBytes             = 4096;

class Statement {
public:
    Statement(sqlite3* db, const char* sql) : db_(db) {
        if (sqlite3_prepare_v2(db, sql, -1, &handle_, nullptr) != SQLITE_OK) { fail(); }
    }

    ~Statement() { sqlite3_finalize(handle_); }

    Statement(const Statement&)            = delete;
    Statement& operator=(const Statement&) = delete;

    template <typename... Values>
    Statement& bind(const Values&... values) {
        sqlite3_reset(handle_);
        int at = 0;
        (bind_one(++at, values), ...);
        return *this;
    }

    // True while there is a row to read.
    bool step() {
        const int rc = sqlite3_step(handle_);
        if (rc == SQLITE_ROW) { return true; }
        if (rc != SQLITE_DONE) { fail(); }
        return false;
    }

    void run() {
        while (step()) {}
        sqlite3_reset(handle_);
    }

    [[nodiscard]] std::int64_t integer(int column) const {
        return sqlite3_column_int64(handle_, column);
    }

    [[nodiscard]] double real(int column) const { return sqlite3_column_double(handle_, column); }

    [[nodiscard]] std::string text(int column) const {
        const auto* value = reinterpret_cast<const char*>(sqlite3_column_text(handle_, column));
        return value == nullptr
                   ? std::string()
                   : std::string(value,
                                 static_cast<std::size_t>(sqlite3_column_bytes(handle_, column)));
    }

    [[nodiscard]] Json json(int column) const {
        switch (sqlite3_column_type(handle_, column)) {
        case SQLITE_INTEGER:
            return integer(column);
        case SQLITE_FLOAT:
            return real(column);
        case SQLITE_TEXT:
            return text(column);
        default:
            return nullptr;
        }
    }

    // The current row, one element per column.
    [[nodiscard]] Json row() const {
        Json out = Json::array();
        for (int i = 0; i < sqlite3_column_count(handle_); ++i) { out.push_back(json(i)); }
        return out;
    }

private:
    [[noreturn]] void fail() const { throw std::runtime_error(sqlite3_errmsg(db_)); }

    template <typename Value>
    void bind_one(int at, const Value& value) {
        int rc = SQLITE_OK;
        if constexpr (std::is_floating_point_v<Value>) {
            // SQLite stores NaN as NULL, which would fail the row and the batch it is in.
            rc = sqlite3_bind_double(handle_, at, std::isfinite(value) ? value : 0.0);
        } else if constexpr (std::is_integral_v<Value>) {
            rc = sqlite3_bind_int64(handle_, at, static_cast<sqlite3_int64>(value));
        } else if constexpr (std::is_convertible_v<Value, std::string_view>) {
            const std::string_view text(value);
            rc = sqlite3_bind_text64(handle_, at, text.data(), text.size(), SQLITE_TRANSIENT,
                                     SQLITE_UTF8);
        } else { // std::optional
            if (value) {
                bind_one(at, *value);
            } else {
                rc = sqlite3_bind_null(handle_, at);
            }
        }
        if (rc != SQLITE_OK) { fail(); }
    }

    sqlite3* db_;
    sqlite3_stmt* handle_ = nullptr;
};

class Connection {
public:
    Connection(const std::string& path, int flags) {
        const int rc = sqlite3_open_v2(path.c_str(), &db_, flags | SQLITE_OPEN_NOMUTEX, nullptr);
        if (rc != SQLITE_OK) {
            const std::string message = db_ != nullptr ? sqlite3_errmsg(db_) : sqlite3_errstr(rc);
            sqlite3_close(db_);
            throw std::runtime_error(message);
        }
        sqlite3_busy_timeout(db_, kBusyMs);
    }

    ~Connection() { sqlite3_close(db_); }

    Connection(const Connection&)            = delete;
    Connection& operator=(const Connection&) = delete;

    void exec(const char* sql) {
        if (sqlite3_exec(db_, sql, nullptr, nullptr, nullptr) != SQLITE_OK) {
            throw std::runtime_error(sqlite3_errmsg(db_));
        }
    }

    [[nodiscard]] std::int64_t number(const char* sql) {
        Statement statement(db_, sql);
        return statement.step() ? statement.integer(0) : 0;
    }

    [[nodiscard]] sqlite3* get() const noexcept { return db_; }

    [[nodiscard]] int changes() const noexcept { return sqlite3_changes(db_); }

private:
    sqlite3* db_ = nullptr;
};

class Transaction {
public:
    explicit Transaction(Connection& db) : db_(db) { db_.exec("BEGIN IMMEDIATE"); }

    ~Transaction() {
        if (!done_) { sqlite3_exec(db_.get(), "ROLLBACK", nullptr, nullptr, nullptr); }
    }

    Transaction(const Transaction&)            = delete;
    Transaction& operator=(const Transaction&) = delete;

    void commit() {
        db_.exec("COMMIT");
        done_ = true;
    }

private:
    Connection& db_;
    bool done_ = false;
};

constexpr const char* kCreate = R"sql(
CREATE TABLE models(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE totals(
  span INTEGER NOT NULL, at INTEGER NOT NULL, model INTEGER NOT NULL,
  seconds REAL NOT NULL DEFAULT 0, requests INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0,
  prompt INTEGER NOT NULL DEFAULT 0, cached INTEGER NOT NULL DEFAULT 0,
  prefill INTEGER NOT NULL DEFAULT 0, prefill_s REAL NOT NULL DEFAULT 0,
  output INTEGER NOT NULL DEFAULT 0, decode INTEGER NOT NULL DEFAULT 0, decode_s REAL NOT NULL DEFAULT 0,
  drafted INTEGER NOT NULL DEFAULT 0, accepted INTEGER NOT NULL DEFAULT 0,
  rounds INTEGER NOT NULL DEFAULT 0, row_rounds INTEGER NOT NULL DEFAULT 0,
  energy REAL NOT NULL DEFAULT 0, energy_s REAL NOT NULL DEFAULT 0, temperature REAL, memory INTEGER,
  PRIMARY KEY(span, at, model)) WITHOUT ROWID;
CREATE TABLE requests(
  id INTEGER PRIMARY KEY AUTOINCREMENT, at INTEGER NOT NULL, model INTEGER NOT NULL,
  protocol TEXT NOT NULL, outcome TEXT NOT NULL, error TEXT NOT NULL,
  prompt INTEGER NOT NULL, cached INTEGER NOT NULL, output INTEGER NOT NULL, thinking INTEGER NOT NULL,
  queue_s REAL NOT NULL, first_s REAL NOT NULL, total_s REAL NOT NULL, speed REAL NOT NULL,
  drafted INTEGER NOT NULL, accepted INTEGER NOT NULL, media INTEGER NOT NULL, tools INTEGER NOT NULL);
CREATE INDEX requests_at ON requests(at);
CREATE TABLE records(name TEXT PRIMARY KEY, value REAL NOT NULL, at INTEGER NOT NULL, model INTEGER NOT NULL) WITHOUT ROWID;
)sql";

// Adds one interval's figures to the bucket they fall in.
constexpr const char* kAddTotals = R"sql(
INSERT INTO totals(span, at, model, seconds, requests, failed, prompt, cached, prefill, prefill_s, output,
                   decode, decode_s, drafted, accepted, rounds, row_rounds, energy, energy_s, temperature, memory)
VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21)
ON CONFLICT(span, at, model) DO UPDATE SET
  seconds=seconds+excluded.seconds, requests=requests+excluded.requests, failed=failed+excluded.failed,
  prompt=prompt+excluded.prompt, cached=cached+excluded.cached,
  prefill=prefill+excluded.prefill, prefill_s=prefill_s+excluded.prefill_s,
  output=output+excluded.output, decode=decode+excluded.decode, decode_s=decode_s+excluded.decode_s,
  drafted=drafted+excluded.drafted, accepted=accepted+excluded.accepted,
  rounds=rounds+excluded.rounds, row_rounds=row_rounds+excluded.row_rounds,
  energy=energy+excluded.energy, energy_s=energy_s+excluded.energy_s,
  temperature=max(coalesce(temperature, excluded.temperature), coalesce(excluded.temperature, temperature)),
  memory=max(coalesce(memory, excluded.memory), coalesce(excluded.memory, memory))
)sql";

// The totals columns a timeline row and the summary's rows carry, after their key.
constexpr std::array<std::string_view, 18> kColumns{
    "seconds",   "requests",   "failed", "prompt",   "cached",      "prefill",
    "prefill_s", "output",     "decode", "decode_s", "drafted",     "accepted",
    "rounds",    "row_rounds", "energy", "energy_s", "temperature", "memory"};

std::string column_sums() {
    std::string out;
    for (const std::string_view column : kColumns) {
        const bool peak = column == "temperature" || column == "memory";
        out.append(out.empty() ? "" : ", ")
            .append(peak ? "max(" : "sum(")
            .append(column)
            .append(")");
    }
    return out;
}

Json column_names(std::string_view key) {
    Json out = Json::array({key});
    for (const std::string_view column : kColumns) { out.push_back(column); }
    return out;
}

std::int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::int64_t floor_to(std::int64_t value, std::int64_t step) {
    const std::int64_t rest = value % step;
    return value - (rest < 0 ? rest + step : rest);
}

// The offset in seconds at a moment in seconds.
std::int64_t shift_at(const HistoryZone& zone, std::int64_t at) {
    int minutes = zone.offset_minutes;
    for (const HistoryZone::Change& change : zone.changes) {
        if (at >= change.at_ms / 1000) { minutes = change.offset_minutes; }
    }
    return std::int64_t{minutes} * 60;
}

// The same for the column `at`, as SQL.
std::string local_at(const HistoryZone& zone) {
    std::string out = std::to_string(zone.offset_minutes * 60);
    for (const HistoryZone::Change& change : zone.changes) {
        out = "iif(at>=" + std::to_string(change.at_ms / 1000) + "," +
              std::to_string(change.offset_minutes * 60) + "," + out + ")";
    }
    return "(at+" + out + ")";
}

// The first moment at which the reader's clock shows `local` or later.
std::int64_t moment_of(const HistoryZone& zone, std::int64_t local) {
    std::int64_t since = std::numeric_limits<std::int64_t>::min();
    int minutes        = zone.offset_minutes;
    for (const HistoryZone::Change& change : zone.changes) {
        const std::int64_t moment = std::max(since, local - std::int64_t{minutes} * 60);
        if (moment < change.at_ms / 1000) { return moment; }
        since   = change.at_ms / 1000;
        minutes = change.offset_minutes;
    }
    return std::max(since, local - std::int64_t{minutes} * 60);
}

std::string dump(const Json& value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

std::string utf8_path(const std::string& path) {
    const std::u8string text = std::filesystem::path(path).u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

} // namespace

struct HistoryStore::Impl {
    Impl(const std::string& file, std::uint64_t limit, Warn warn_to)
        : path(utf8_path(file)), max_bytes(std::max(limit, kMinimumHistoryMaxBytes)),
          warn(std::move(warn_to)), writer(open(path)), reader(path, SQLITE_OPEN_READWRITE) {
        // A file kept under a higher limit shrinks now, not at the next request.
        try {
            prune();
            writer->exec("PRAGMA wal_checkpoint(TRUNCATE)");
        } catch (const std::exception& error) {
            if (warn) { warn("history: could not tidy " + path + " yet: " + error.what()); }
        }
        set_limit();
        thread = std::thread([this] { run(); });
    }

    ~Impl() {
        {
            std::lock_guard lock(queue_mutex);
            stopping = true;
        }
        queue_changed.notify_all();
        thread.join();
    }

    static std::unique_ptr<Connection> open(const std::string& path) {
        auto db = std::make_unique<Connection>(path, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE);
        const bool empty = db->number("SELECT count(*) FROM sqlite_schema") == 0;
        if (!empty && db->number("PRAGMA application_id") != kApplicationId) {
            throw std::runtime_error("the file is another program's database");
        }
        if (empty) {
            // Both only take effect before the first table.
            db->exec(("PRAGMA page_size=" + std::to_string(kPageBytes)).c_str());
            db->exec("PRAGMA auto_vacuum=INCREMENTAL");
        }
        db->exec("PRAGMA journal_mode=WAL");
        // A power cut can lose the last seconds of history, never corrupt it.
        db->exec("PRAGMA synchronous=NORMAL");
        db->exec("PRAGMA journal_size_limit=1048576");
        {
            // Another server may be creating the same file: look again under the write lock.
            Transaction transaction(*db);
            const std::int64_t version = db->number("PRAGMA user_version");
            if (version > kSchemaVersion) {
                throw std::runtime_error("the file was written by a newer version of the server");
            }
            if (version == 0) {
                db->exec(kCreate);
                db->exec(("PRAGMA application_id=" + std::to_string(kApplicationId)).c_str());
                db->exec(("PRAGMA user_version=" + std::to_string(kSchemaVersion)).c_str());
            }
            transaction.commit();
        }
        return db;
    }

    // SQLite refuses a write that would take the file past the limit, whatever prune() managed.
    void set_limit() {
        const std::int64_t page = writer->number("PRAGMA page_size");
        writer->exec(
            ("PRAGMA max_page_count=" + std::to_string(max_bytes / std::uint64_t(page))).c_str());
    }

    using Item = std::variant<HistoryRequest, HistorySample>;

    void push(Item item) {
        {
            std::lock_guard lock(queue_mutex);
            if (queue.size() >= kMaximumQueued) { queue.pop_front(); }
            queue.push_back(std::move(item));
        }
        queue_changed.notify_all();
    }

    void run() {
        std::unique_lock lock(queue_mutex);
        for (;;) {
            queue_changed.wait(lock, [this] { return stopping || !queue.empty(); });
            if (queue.empty()) { return; }
            // Let a burst gather, so it is written in one transaction.
            if (!stopping && waiting_flushes == 0) {
                queue_changed.wait_for(lock, std::chrono::milliseconds(500),
                                       [this] { return stopping || waiting_flushes != 0; });
            }
            std::deque<Item> batch = std::exchange(queue, {});
            writing                = true;
            lock.unlock();
            write(batch);
            lock.lock();
            writing = false;
            written.notify_all();
        }
    }

    void write(const std::deque<Item>& batch) {
        std::lock_guard lock(writer_mutex);
        try {
            // In pieces small enough to fit the room prune() leaves, even at the smallest limit.
            for (std::size_t at = 0; at < batch.size();) {
                const std::size_t end = std::min(batch.size(), at + 500);
                prune();
                Transaction transaction(*writer);
                for (; at < end; ++at) {
                    std::visit([this](const auto& value) { store(value); }, batch[at]);
                }
                transaction.commit();
            }
            warned = false;
        } catch (const std::exception& error) {
            if (!warned && warn) {
                warn("history: some records could not be saved to " + path + ": " + error.what());
            }
            warned = true;
        }
    }

    std::int64_t model_id(const std::string& name) {
        Statement find(writer->get(), "SELECT id FROM models WHERE name=?1");
        find.bind(name);
        if (find.step()) { return find.integer(0); }
        Statement(writer->get(), "INSERT INTO models(name) VALUES(?1)").bind(name).run();
        return sqlite3_last_insert_rowid(writer->get());
    }

    void record(const char* name, double value, std::int64_t at_ms, std::int64_t model) {
        if (!(value > 0.0)) { return; }
        Statement(writer->get(),
                  "INSERT INTO records VALUES(?1,?2,?3,?4) ON CONFLICT(name) DO UPDATE SET "
                  "value=excluded.value, at=excluded.at, model=excluded.model "
                  "WHERE excluded.value > value")
            .bind(name, value, at_ms, model)
            .run();
    }

    void store(const HistoryRequest& r) {
        const std::int64_t model = model_id(r.model);
        Statement(
            writer->get(),
            "INSERT INTO requests(at, model, protocol, outcome, error, prompt, cached, output, "
            "thinking, queue_s, first_s, total_s, speed, drafted, accepted, media, tools) "
            "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)")
            .bind(r.finished_ms, model, r.protocol, r.outcome, r.error, r.prompt_tokens,
                  r.cached_tokens, r.output_tokens, r.thinking_tokens, r.queue_seconds,
                  r.first_token_seconds, r.total_seconds, r.tokens_per_second, r.drafted_tokens,
                  r.accepted_tokens, r.media_items, r.tools)
            .run();
        const bool failed = r.outcome == "failed" || r.outcome == "rejected";
        add_totals(r.finished_ms, model, HistorySample{}, &r, failed);
        record("longest_prompt", double(r.prompt_tokens), r.finished_ms, model);
        record("longest_reply", double(r.output_tokens), r.finished_ms, model);
        // A short reply's speed is mostly timer noise.
        if (r.output_tokens >= 100) {
            record("fastest_reply", r.tokens_per_second, r.finished_ms, model);
        }
    }

    void store(const HistorySample& s) {
        const std::int64_t model = model_id(s.model);
        add_totals(s.at_ms, model, s, nullptr, false);
        // All requests together. Shorter stretches of decoding read high.
        if (s.decode_seconds >= 3.0) {
            record("top_speed", double(s.decode_tokens) / s.decode_seconds, s.at_ms, model);
        }
    }

    void add_totals(std::int64_t at_ms, std::int64_t model, const HistorySample& s,
                    const HistoryRequest* request, bool failed) {
        Statement add(writer->get(), kAddTotals);
        for (const Detail& detail : kDetails) {
            add.bind(detail.span, floor_to(at_ms / 1000, detail.span), model, s.seconds,
                     request != nullptr, failed, request != nullptr ? request->prompt_tokens : 0,
                     request != nullptr ? request->cached_tokens : 0, s.prefill_tokens,
                     s.prefill_seconds, s.output_tokens, s.decode_tokens, s.decode_seconds,
                     s.drafted_tokens, s.accepted_tokens, s.rounds, s.row_rounds,
                     s.energy_joules.value_or(0.0), s.energy_joules ? s.seconds : 0.0,
                     s.temperature_celsius, s.memory_used_bytes)
                .run();
        }
    }

    [[nodiscard]] std::uint64_t used_bytes(Connection& db) const {
        return std::uint64_t(db.number("PRAGMA page_count") - db.number("PRAGMA freelist_count")) *
               std::uint64_t(db.number("PRAGMA page_size"));
    }

    // Drops detail past its age, then, near the size limit, the oldest requests, and the oldest
    // totals only once no request is left.
    void prune() {
        const std::int64_t now = now_ms() / 1000;
        if (now - pruned_at >= 600) {
            for (const Detail& detail : kDetails) {
                if (detail.keep == 0) { continue; }
                Statement(writer->get(), "DELETE FROM totals WHERE span=?1 AND at<?2")
                    .bind(detail.span, now - detail.keep)
                    .run();
            }
            pruned_at = now;
        }
        if (used_bytes(*writer) <= max_bytes / 20 * 19) { return; }
        // Every pass deletes something or ends the loop.
        while (used_bytes(*writer) > max_bytes / 10 * 9) {
            writer->exec("DELETE FROM requests WHERE id <= (SELECT min(id) + "
                         "max(1000, (max(id) - min(id)) / 20) FROM requests)");
            if (writer->changes() != 0) { continue; }
            writer->exec("DELETE FROM totals WHERE at <= (SELECT min(at) + "
                         "max(86400, (max(at) - min(at)) / 20) FROM totals)");
            if (writer->changes() == 0) { break; }
        }
        writer->exec("PRAGMA incremental_vacuum");
    }

    std::string path;
    std::uint64_t max_bytes;
    Warn warn;

    std::mutex writer_mutex; // the writer connection, warned and pruned_at
    std::unique_ptr<Connection> writer;
    bool warned            = false;
    std::int64_t pruned_at = 0;

    std::mutex reader_mutex;
    Connection reader;

    std::mutex energy_mutex;
    std::map<int, double> energy_claimed; // device -> the last reading given out
    std::mutex queue_mutex;
    std::condition_variable queue_changed;
    std::condition_variable written;
    std::deque<Item> queue;
    int waiting_flushes = 0;
    bool writing        = false;
    bool stopping       = false;
    std::thread thread;
};

HistoryStore::HistoryStore(const std::string& path, std::uint64_t max_bytes, Warn warn)
    : impl_(std::make_unique<Impl>(path, max_bytes, std::move(warn))) {}

HistoryStore::~HistoryStore() = default;

void HistoryStore::add(HistoryRequest request) { impl_->push(std::move(request)); }

void HistoryStore::add(HistorySample sample) { impl_->push(std::move(sample)); }

double HistoryStore::claim_energy(int device, double from, double to) {
    std::lock_guard lock(impl_->energy_mutex);
    double& claimed = impl_->energy_claimed[device];
    // A counter that went back was reset (a driver restart): nothing before it compares.
    if (to < from) {
        claimed = std::min(claimed, to);
        return 0.0;
    }
    if (to < claimed) { return 0.0; }
    const double start = std::max(from, claimed);
    claimed            = to;
    return to - start;
}

void HistoryStore::flush() {
    std::unique_lock lock(impl_->queue_mutex);
    ++impl_->waiting_flushes;
    impl_->queue_changed.notify_all();
    impl_->written.wait(lock, [this] { return impl_->queue.empty() && !impl_->writing; });
    --impl_->waiting_flushes;
}

void HistoryStore::clear() {
    flush();
    std::scoped_lock lock(impl_->writer_mutex, impl_->reader_mutex);
    Transaction transaction(*impl_->writer);
    impl_->writer->exec("DELETE FROM requests; DELETE FROM totals; DELETE FROM records; "
                        "DELETE FROM models;");
    transaction.commit();
    // Everything is deleted by now. Giving the disk space back can wait for a later write when
    // another process is reading the file.
    sqlite3_busy_timeout(impl_->writer->get(), 0);
    try {
        impl_->writer->exec("PRAGMA incremental_vacuum");
        impl_->writer->exec("PRAGMA wal_checkpoint(TRUNCATE)");
    } catch (const std::exception&) {}
    sqlite3_busy_timeout(impl_->writer->get(), kBusyMs);
}

std::string HistoryStore::timeline(const HistoryRange& range, int points, const HistoryZone& zone) {
    const std::int64_t from  = range.from_ms / 1000;
    const std::int64_t to    = std::max(range.to_ms / 1000, from + 1);
    const std::int64_t want =
        (to - from + std::max(points, 1) - 1) / std::max(points, 1); // seconds a bucket must cover
    // The coarsest detail still fine enough for the bucket, among those reaching back to the start
    // of the range; the finest of those when the reader asks for more than is kept.
    const std::int64_t age = now_ms() / 1000 - from;
    const Detail* detail   = nullptr;
    for (const Detail& kept : kDetails) {
        if (kept.keep != 0 && age > kept.keep) { continue; }
        if (detail == nullptr || kept.span <= want) { detail = &kept; }
    }
    std::int64_t bucket = detail->span;
    for (const std::int64_t step : {10, 30, 60, 300, 600, 1800, 3600, 7200, 14400, 21600, 43200,
                                    86400, 7 * 86400, 30 * 86400}) {
        if (step >= bucket && step % detail->span == 0) {
            bucket = step;
            if (bucket >= want) { break; }
        }
    }

    // Days follow the clock through its changes. Shorter buckets keep one length and the offset the
    // range starts with: a clock put back shows an hour twice, and the two are not added together.
    const HistoryZone counted =
        bucket >= 86400 ? zone : HistoryZone(static_cast<int>(shift_at(zone, from) / 60));
    const std::int64_t first = moment_of(counted, floor_to(from + shift_at(counted, from), bucket));

    std::lock_guard lock(impl_->reader_mutex);
    const std::string sql = "SELECT " + local_at(counted) + " / ?1 * ?1 AS bucket, " +
                            column_sums() +
                            " FROM totals WHERE span=?2 AND at>=?3 AND at<?4"
                            " AND (?5='' OR model=(SELECT id FROM models WHERE name=?5)) GROUP BY "
                            "bucket ORDER BY bucket";
    Statement read(impl_->reader.get(), sql.c_str());
    read.bind(bucket, detail->span, first, to, range.model);
    Json rows = Json::array();
    while (read.step()) {
        Json row = read.row();
        row[0]   = moment_of(counted, row[0].get<std::int64_t>()) * 1000;
        rows.push_back(std::move(row));
    }
    return dump({{"bucket_s", bucket}, {"columns", column_names("at")}, {"rows", std::move(rows)}});
}

std::string HistoryStore::requests(const HistoryRange& range, HistorySort sort, int limit,
                                   int offset) {
    const char* order       = sort == HistorySort::Slowest         ? "total_s DESC, at DESC"
                              : sort == HistorySort::SlowestStart  ? "first_s DESC, at DESC"
                              : sort == HistorySort::LongestPrompt ? "prompt DESC, at DESC"
                              : sort == HistorySort::LongestReply  ? "output DESC, at DESC"
                                                                   : "at DESC, id DESC";
    const std::string where = " FROM requests WHERE at>=?1 AND at<?2"
                              " AND (?3='' OR model=(SELECT id FROM models WHERE name=?3))";
    std::lock_guard lock(impl_->reader_mutex);
    Statement count(impl_->reader.get(), ("SELECT count(*)" + where).c_str());
    count.bind(range.from_ms, range.to_ms, range.model);
    count.step();
    Statement read(
        impl_->reader.get(),
        ("SELECT id, at, (SELECT name FROM models WHERE models.id=requests.model), protocol, "
         "outcome, "
         "error, prompt, cached, output, thinking, queue_s, first_s, total_s, speed, drafted, "
         "accepted, media, tools" +
         where + " ORDER BY " + order + " LIMIT ?4 OFFSET ?5")
            .c_str());
    read.bind(range.from_ms, range.to_ms, range.model, limit, offset);
    constexpr std::array<const char*, 18> names{
        "id",      "at",     "model",   "protocol", "outcome", "error",
        "prompt",  "cached", "output",  "thinking", "queue_s", "first_s",
        "total_s", "speed",  "drafted", "accepted", "media",   "tools"};
    Json list = Json::array();
    while (read.step()) {
        Json item;
        for (std::size_t i = 0; i < names.size(); ++i) { item[names[i]] = read.json(int(i)); }
        list.push_back(std::move(item));
    }
    return dump({{"total", count.integer(0)}, {"requests", std::move(list)}});
}

std::string HistoryStore::summary(const HistoryZone& zone) {
    std::lock_guard lock(impl_->reader_mutex);
    Connection& db = impl_->reader;
    Json out;

    Statement first(db.get(), "SELECT min(at) FROM totals WHERE span=1800");
    first.step();
    out["since_ms"] = first.json(0).is_null() ? Json(nullptr) : Json(first.integer(0) * 1000);

    const std::string sums = column_sums();
    const auto grouped = [&](const char* key, const std::string& expression, const char* order) {
        Statement read(db.get(), ("SELECT " + expression + " AS k, " + sums +
                                  " FROM totals WHERE span=1800 GROUP BY k ORDER BY " + order)
                                     .c_str());
        Json rows = Json::array();
        while (read.step()) { rows.push_back(read.row()); }
        return Json{{"columns", column_names(key)}, {"rows", std::move(rows)}};
    };
    const std::string local = local_at(zone);
    // Days since 1970 and hours since Monday 00:00 (1 January 1970 was a Thursday), both local.
    out["days"] = grouped("day", local + " / 86400", "k");
    out["week"] = grouped("hour", "(" + local + " / 3600 + 72) % 168", "k");
    out["models"] =
        grouped("model", "(SELECT name FROM models WHERE id=model)", "sum(output) DESC");

    Statement totals(db.get(), ("SELECT 0, " + sums + " FROM totals WHERE span=1800").c_str());
    totals.step();
    Json total = Json::object();
    for (std::size_t i = 0; i < kColumns.size(); ++i) {
        const Json value                = totals.json(int(i) + 1);
        total[std::string(kColumns[i])] = value.is_null() ? Json(0) : value;
    }
    out["totals"] = std::move(total);

    Json records = Json::object();
    Statement best(
        db.get(),
        "SELECT name, value, at, (SELECT models.name FROM models WHERE id=model) FROM records");
    while (best.step()) {
        records[best.text(0)] = {
            {"value", best.real(1)}, {"at", best.integer(2)}, {"model", best.text(3)}};
    }
    out["records"] = std::move(records);
    out["file"] = {{"bytes", impl_->used_bytes(db)},
                   {"max_bytes", impl_->max_bytes},
                   {"requests", db.number("SELECT count(*) FROM requests")},
                   {"oldest_request_ms", db.number("SELECT coalesce(min(at), 0) FROM requests")}};
    return dump(out);
}

} // namespace ninfer::serve
