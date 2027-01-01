#include "serve/history_http.h"

#include "serve/http_server.h"

#include <array>
#include <charconv>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {
namespace {

void fail(httplib::Response& response, int status, std::string code, std::string message) {
    ApiError error;
    error.status  = status;
    error.type    = "invalid_request_error";
    error.code    = std::move(code);
    error.message = std::move(message);
    write_openai_error(response, error);
}

std::int64_t whole_number(const httplib::Request& request, const char* name, std::int64_t fallback,
                          std::int64_t low, std::int64_t high) {
    if (!request.has_param(name)) { return fallback; }
    const std::string text  = request.get_param_value(name);
    std::int64_t value      = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size() || value < low || value > high) {
        throw std::invalid_argument(std::string(name) + " must be a whole number from " +
                                    std::to_string(low) + " to " + std::to_string(high));
    }
    return value;
}

// Year 2200: far enough for any range, and no arithmetic on it can overflow.
constexpr std::int64_t kLatestMs = 7'258'118'400'000;

HistoryRange range_of(const httplib::Request& request) {
    HistoryRange range;
    range.from_ms = whole_number(request, "from", 0, 0, kLatestMs);
    range.to_ms   = whole_number(request, "to", kLatestMs, 0, kLatestMs);
    range.model   = request.get_param_value("model");
    return range;
}

// tz=60 or, with the moments the clocks changed, tz=60,1774746000000:120,1792890000000:60
HistoryZone zone_of(const httplib::Request& request) {
    constexpr std::size_t kMostChanges = 100;
    HistoryZone zone;
    if (!request.has_param("tz")) { return zone; }
    const std::string text = request.get_param_value("tz");
    const char* at         = text.data();
    const char* const end  = at + text.size();
    const auto read        = [&](auto& value, std::int64_t low, std::int64_t high) {
        const auto [next, error] = std::from_chars(at, end, value);
        at                       = next;
        return error == std::errc() && value >= low && value <= high;
    };
    bool good = read(zone.offset_minutes, -14 * 60, 14 * 60);
    while (good && at != end) {
        HistoryZone::Change change{};
        good = *at++ == ',' && read(change.at_ms, 0, kLatestMs) && at != end && *at++ == ':' &&
               read(change.offset_minutes, -14 * 60, 14 * 60) &&
               (zone.changes.empty() || change.at_ms > zone.changes.back().at_ms) &&
               zone.changes.size() < kMostChanges;
        zone.changes.push_back(change);
    }
    if (!good) {
        throw std::invalid_argument(
            "tz must be minutes from UTC (-840 to 840), then at most 100 changes as "
            ",<Unix milliseconds>:<minutes>, oldest first");
    }
    return zone;
}

HistorySort sort_of(const httplib::Request& request) {
    constexpr std::array<std::pair<const char*, HistorySort>, 5> names{
        {{"newest", HistorySort::Newest},
         {"slowest", HistorySort::Slowest},
         {"slowest_start", HistorySort::SlowestStart},
         {"longest_prompt", HistorySort::LongestPrompt},
         {"longest_reply", HistorySort::LongestReply}}};
    if (!request.has_param("sort")) { return HistorySort::Newest; }
    const std::string wanted = request.get_param_value("sort");
    for (const auto& [name, sort] : names) {
        if (wanted == name) { return sort; }
    }
    throw std::invalid_argument(
        "sort must be newest, slowest, slowest_start, longest_prompt or longest_reply");
}

} // namespace

std::shared_ptr<HistoryStore> open_history(const ServeOptions& options,
                                           std::shared_ptr<spdlog::logger> logger) {
    if (options.history_path.empty()) { return nullptr; }
    try {
        auto store = std::make_shared<HistoryStore>(
            options.history_path, options.history_max_bytes,
            [logger](const std::string& message) { logger->warn("{}", message); });
        logger->info("history: saved in {} (at most {} MiB)", options.history_path,
                     options.history_max_bytes >> 20);
        return store;
    } catch (const std::exception& error) {
        throw std::runtime_error("--history " + options.history_path + ": " + error.what());
    }
}

void register_history_routes(httplib::Server& server, std::shared_ptr<HistoryStore> store) {
    const auto route = [store](auto answer) {
        return [store, answer](const httplib::Request& request, httplib::Response& response) {
            response.set_header("Cache-Control", "no-store");
            if (!store) {
                fail(response, 404, "history_disabled",
                     "this server keeps no history; start it with --history FILE to save one");
                return;
            }
            try {
                response.set_content(answer(*store, request), "application/json");
            } catch (const std::invalid_argument& error) {
                fail(response, 400, "invalid_request", error.what());
            }
        };
    };
    server.Get("/v1/history", route([](HistoryStore& history, const httplib::Request& request) {
                   return history.summary(zone_of(request));
               }));
    server.Get(
        "/v1/history/timeline", route([](HistoryStore& history, const httplib::Request& request) {
            const int points = static_cast<int>(whole_number(request, "points", 300, 1, 2000));
            const HistoryRange range = range_of(request);
            if (!request.has_param("from") || !request.has_param("to") ||
                range.to_ms <= range.from_ms) {
                throw std::invalid_argument(
                    "from and to (Unix milliseconds) are required, and to must be later");
            }
            return history.timeline(range, points, zone_of(request));
        }));
    server.Get("/v1/history/requests",
               route([](HistoryStore& history, const httplib::Request& request) {
                   return history.requests(
                       range_of(request), sort_of(request),
                       static_cast<int>(whole_number(request, "limit", 50, 1, 500)),
                       static_cast<int>(whole_number(request, "offset", 0, 0, 1'000'000'000)));
               }));
    server.Post("/v1/history/clear", route([](HistoryStore& history, const httplib::Request&) {
                    history.clear();
                    return std::string(R"({"cleared":true})");
                }));
}

} // namespace ninfer::serve
