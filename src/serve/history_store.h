#pragma once

// The server's long-term history (--history FILE): token, speed and GPU totals over time, and one
// row per finished request, in a SQLite database that outlives the process. It holds numbers, model
// names and outcomes only: never a prompt, a reply, a key or an address.
//
// The file never grows past its limit. Finished requests are kept until they would, then the oldest
// go first; totals are kept at 10-second detail for 3 days, 5-minute detail for 90 days and
// half-hour detail for good (about 2 MiB a year), so the long view survives the pruning.
//
// add() only queues, so recording never delays a request. One writer thread owns every write; reads
// use a connection of their own. Several servers may share one file.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {

inline constexpr std::uint64_t kDefaultHistoryMaxBytes = 256ULL << 20;
inline constexpr std::uint64_t kMinimumHistoryMaxBytes = 8ULL << 20;
// How often a server adds a HistorySample.
inline constexpr int kHistorySampleSeconds = 10;

struct HistoryRequest {
    std::int64_t finished_ms = 0; // Unix time
    std::string model;
    std::string protocol;
    // "stop", "length", "cancelled", "failed" or "rejected"; `error` is the code of the last two.
    std::string outcome;
    std::string error;
    std::uint64_t prompt_tokens   = 0;
    std::uint64_t cached_tokens   = 0;
    std::uint64_t output_tokens   = 0;
    std::uint64_t thinking_tokens = 0;
    double queue_seconds          = 0.0;
    double first_token_seconds    = 0.0;
    double total_seconds          = 0.0;
    double tokens_per_second      = 0.0; // after the first token; 0 when it had no second one
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t media_items     = 0;
    std::uint64_t tools           = 0;
};

// What one model did over the last `seconds`.
struct HistorySample {
    std::int64_t at_ms = 0; // Unix time at the end of the interval
    std::string model;
    double seconds                = 0.0;
    std::uint64_t prefill_tokens  = 0; // prompt tokens computed, reused ones excluded
    double prefill_seconds        = 0.0;
    std::uint64_t output_tokens   = 0;
    std::uint64_t decode_tokens   = 0;
    double decode_seconds         = 0.0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t row_rounds      = 0;
    std::optional<double> energy_joules;
    std::optional<double> temperature_celsius;
    std::optional<std::uint64_t> memory_used_bytes;
};

struct HistoryRange {
    std::int64_t from_ms = 0;
    std::int64_t to_ms   = 0;
    std::string model; // empty: all of them
};

enum class HistorySort : std::uint8_t {
    Newest,
    Slowest,
    SlowestStart,
    LongestPrompt,
    LongestReply
};

// A reader's clock: its offset from UTC and, where clocks go forward and back, each change to it.
struct HistoryZone {
    struct Change {
        std::int64_t at_ms;
        int offset_minutes;
    };

    HistoryZone(int minutes = 0, std::vector<Change> later = {})
        : offset_minutes(minutes), changes(std::move(later)) {}

    int offset_minutes;          // before the first change
    std::vector<Change> changes; // oldest first
};

class HistoryStore {
public:
    using Warn = std::function<void(const std::string&)>;

    // Opens or creates `path`. Throws std::runtime_error when it cannot be used as a history file.
    // `warn` hears of a write that fails later, once until one succeeds again.
    HistoryStore(const std::string& path, std::uint64_t max_bytes, Warn warn = {});
    ~HistoryStore(); // writes what is queued

    HistoryStore(const HistoryStore&)            = delete;
    HistoryStore& operator=(const HistoryStore&) = delete;

    void add(HistoryRequest request);
    void add(HistorySample sample);
    // The joules of [from, to], two readings of one card's energy counter, that no earlier call was
    // given. The counter covers the whole card, so the models of a router, which all watch it, share
    // it out here instead of each recording all of it.
    [[nodiscard]] double claim_energy(int device, double from, double to);
    // Returns once everything added before the call has been written or dropped.
    void flush();
    // Deletes everything recorded.
    void clear();

    // The reads return JSON objects. Days and hours are counted on the clock of `zone`.
    //
    // Totals over time in at most `points` equal buckets: {"bucket_s", "columns", "rows"}. Buckets
    // of a day or more are whole local days, an hour shorter or longer when the clocks change.
    [[nodiscard]] std::string timeline(const HistoryRange& range, int points,
                                       const HistoryZone& zone);
    // {"total", "requests"}: one page of finished requests.
    [[nodiscard]] std::string requests(const HistoryRange& range, HistorySort sort, int limit,
                                       int offset);
    // {"since_ms", "totals", "models", "days", "week", "records", "file"}.
    [[nodiscard]] std::string summary(const HistoryZone& zone);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::serve
