#pragma once

// The history routes, on a single-model server and on a router alike (a router answers them itself,
// so they work with no model loaded):
//   GET  /v1/history           totals, records, days and hours over everything kept
//   GET  /v1/history/timeline  totals over time
//   GET  /v1/history/requests  finished requests, a page at a time
//   POST /v1/history/clear     deletes it all

#include "serve/history_store.h"
#include "serve/serve_options.h"

#include <httplib.h>
#include <spdlog/logger.h>

#include <memory>

namespace ninfer::serve {

// The store --history names, or nullptr without it. Throws std::runtime_error naming the file when
// it cannot be used.
[[nodiscard]] std::shared_ptr<HistoryStore> open_history(const ServeOptions& options,
                                                         std::shared_ptr<spdlog::logger> logger);

// `store` may be null: the routes then answer 404 `history_disabled`, saying how to turn it on.
void register_history_routes(httplib::Server& server, std::shared_ptr<HistoryStore> store);

} // namespace ninfer::serve
