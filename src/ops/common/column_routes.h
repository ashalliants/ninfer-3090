#pragma once

// A route table over a call's column count: one row per band, each naming the schedule that serves it.
// Tables are constexpr, so an Op static_asserts column_routes_are_closed() on every card's table.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ninfer::ops::detail {

inline constexpr std::int32_t kAnyColumns = std::numeric_limits<std::int32_t>::max();

template <class ScheduleId>
struct ColumnRoute {
    std::int32_t first; // inclusive
    std::int32_t last;  // inclusive
    ScheduleId schedule;
};

// Every column count from 1 up has exactly one row.
template <class ScheduleId>
constexpr bool column_routes_are_closed(std::span<const ColumnRoute<ScheduleId>> routes) noexcept {
    std::int64_t expected = 1;
    for (const ColumnRoute<ScheduleId>& route : routes) {
        if (route.first != expected || route.last < route.first) { return false; }
        expected = static_cast<std::int64_t>(route.last) + 1;
    }
    return expected == static_cast<std::int64_t>(kAnyColumns) + 1;
}

// The schedule of a call of `columns` >= 1 columns in a closed table.
template <class ScheduleId>
constexpr ScheduleId column_route(std::span<const ColumnRoute<ScheduleId>> routes, std::int32_t columns) noexcept {
    std::size_t row = 0;
    while (columns > routes[row].last) { ++row; }
    return routes[row].schedule;
}

} // namespace ninfer::ops::detail
