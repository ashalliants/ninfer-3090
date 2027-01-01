#include "serve/http_server.h"

#include "product/version/version.h"
#include "serve/anthropic_messages.h"
#include "serve/dashboard_page.h"
#include "serve/history_http.h"
#include "serve/http_transport.h"
#include "serve/openai_common.h"
#include "serve/props.h"
#include "serve/request_log.h"
#include "serve/slots_report.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::serve {
namespace {

void write_exception(httplib::Response& res, const std::exception& ex) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = ex.what();
    write_openai_error(res, error);
}

bool is_anthropic_path(std::string_view path) { return path.starts_with("/v1/messages"); }

bool is_openai_path(std::string_view path) {
    return path.starts_with("/v1/") && !is_anthropic_path(path);
}

ThroughputReport make_throughput_report(const ninfer::RuntimeStats& previous,
                                        const ninfer::RuntimeStats& current,
                                        double interval_seconds) {
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds     = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds = current.decode_row_rounds - previous.decode_row_rounds,
        .previous          = previous,
        .current           = current,
    };
}


const char* endpoint_name(std::string_view path) noexcept {
    if (path == "/v1/chat/completions") { return "openai_chat_completions"; }
    if (path == "/v1/responses") { return "openai_responses"; }
    if (path == "/v1/responses/input_tokens") { return "openai_responses_input_tokens"; }
    if (path == "/v1/messages") { return "anthropic_messages"; }
    if (path == "/v1/messages/count_tokens") { return "anthropic_count_tokens"; }
    if (path == "/v1/load") { return "load"; }
    if (path == "/slots") { return "slots"; }
    return "http_route";
}

std::string response_request_id(const httplib::Response& response) {
    if (response.has_header("x-request-id")) { return response.get_header_value("x-request-id"); }
    if (response.has_header("request-id")) { return response.get_header_value("request-id"); }
    return {};
}

} // namespace

void ensure_http_request_id(const httplib::Request& request, httplib::Response& response) {
    if (is_anthropic_path(request.path) && !response.has_header("request-id")) {
        response.set_header("request-id", new_anthropic_request_id());
    } else if (is_openai_path(request.path) && !response.has_header("x-request-id")) {
        response.set_header("x-request-id", new_openai_request_id());
    }
}

void write_openai_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    response.set_content(make_error_body(error), "application/json");
}

void write_anthropic_error(httplib::Response& response, const ApiError& api_error,
                           const std::string& request_id) {
    const ApiError error = normalize_anthropic_error(api_error);
    response.status      = error.status;
    response.headers.erase("request-id");
    response.set_header("request-id", request_id);
    response.set_content(make_anthropic_error_body(error, request_id), "application/json");
}

// Stamped on every response, including the loading 503, auth failures and malformed requests that
// never reach the pre-routing handler, so a caller can tell which build answered.
void set_version_header(httplib::Response& response) {
    // Replace, not add: the pre-routing handler has usually stamped it already, and a response may
    // pass through here again (an error status with an empty body), which must not repeat it.
    response.headers.erase("X-NInfer-Version");
    response.set_header("X-NInfer-Version", std::string(ninfer::product::build_version()));
}

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    ensure_http_request_id(request, response);
    set_version_header(response);
    if (!response.body.empty()) { return httplib::Server::HandlerResponse::Unhandled; }

    ApiError error;
    if (response.status == 413) {
        error.status  = 413;
        error.type    = "invalid_request_error";
        error.code    = "request_too_large";
        error.message = "request body exceeds the configured payload limit of " +
                        std::to_string(options.max_request_bytes) + " bytes";
    } else if (response.status == 404 && request.path.rfind("/v1/messages", 0) == 0) {
        error.status  = 404;
        error.code    = "not_found";
        error.message = "requested Anthropic resource was not found";
    } else {
        return httplib::Server::HandlerResponse::Unhandled;
    }
    if (request.path.rfind("/v1/messages", 0) == 0) {
        write_anthropic_error(response, error, response.get_header_value("request-id"));
    } else {
        write_openai_error(response, error);
    }
    return httplib::Server::HandlerResponse::Handled;
}

void register_dashboard_routes(httplib::Server& server) {
    const auto serve = [&server](DashboardPage page, std::string_view policy) {
        server.Get(std::string(page.path), [page, policy](const httplib::Request&,
                                                          httplib::Response& response) {
            response.set_header("Content-Security-Policy", std::string(policy));
            response.set_header("X-DNS-Prefetch-Control", "off");
            response.set_header("X-Content-Type-Options", "nosniff");
            response.set_header("Referrer-Policy", "no-referrer");
            // Revalidate, so the page an upgraded server serves is the one its endpoints match.
            response.set_header("Cache-Control", "no-cache");
            response.set_content(page.html.data(), page.html.size(), "text/html; charset=utf-8");
        });
    };
    for (const DashboardPage& page : dashboard_pages()) {
        serve(page, dashboard_content_security_policy());
    }
    serve(preview_page(), preview_content_security_policy());
}

bool matches_bearer_credential(std::string_view authorization, std::string_view api_key) noexcept {
    if (api_key.empty()) { return false; }
    const auto is_whitespace = [](char value) { return value == ' ' || value == '\t'; };
    const auto ascii_equal   = [](char lhs, char rhs) {
        if (lhs >= 'A' && lhs <= 'Z') { lhs = static_cast<char>(lhs - 'A' + 'a'); }
        if (rhs >= 'A' && rhs <= 'Z') { rhs = static_cast<char>(rhs - 'A' + 'a'); }
        return lhs == rhs;
    };

    std::size_t position = 0;
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    constexpr std::string_view scheme = "Bearer";
    if (authorization.size() - position < scheme.size()) { return false; }
    for (std::size_t index = 0; index < scheme.size(); ++index) {
        if (!ascii_equal(authorization[position + index], scheme[index])) { return false; }
    }
    position += scheme.size();
    if (position == authorization.size() || !is_whitespace(authorization[position])) {
        return false;
    }
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    std::size_t end = authorization.size();
    while (end > position && is_whitespace(authorization[end - 1])) { --end; }
    return constant_time_equal(authorization.substr(position, end - position), api_key);
}

bool is_admin_request(std::string_view method, std::string_view path) noexcept {
    if (method != "POST") { return false; }
    // By prefix and suffix, so no spelling of the model id in between can miss the check.
    return path == "/v1/context-store/flush" || path == "/v1/history/clear" ||
           path == "/models/load" || path == "/models/unload" || path == "/models/sleep" ||
           (path.starts_with("/v1/models/") &&
            (path.ends_with("/suspend") || path.ends_with("/resume")));
}

std::optional<ApiError> refuse_credentials(const ServeOptions& options,
                                           const httplib::Request& request) {
    // The dashboard page holds no data; the requests its script makes carry the key.
    if (request.path == "/health" || request.method == "OPTIONS" ||
        is_dashboard_request(request.method, request.path)) {
        return std::nullopt;
    }
    // Accept both the OpenAI-style bearer token and the Anthropic-style x-api-key header so
    // OpenAI clients and Claude Code (ANTHROPIC_API_KEY -> x-api-key, ANTHROPIC_AUTH_TOKEN ->
    // Authorization: Bearer) both work.
    const auto carries = [&request](const std::string& key) {
        if (key.empty()) { return false; }
        const bool bearer_ok =
            matches_bearer_credential(request.get_header_value("Authorization"), key);
        const bool x_api_key_ok = constant_time_equal(request.get_header_value("x-api-key"), key);
        return bearer_ok || x_api_key_ok;
    };
    if (carries(options.admin_key)) { return std::nullopt; }
    ApiError error;
    error.type = "invalid_request_error";
    if (!options.api_key.empty() && !carries(options.api_key)) {
        error.status  = 401;
        error.code    = "invalid_api_key";
        error.message = "missing or invalid API key";
        return error;
    }
    if (!options.admin_key.empty() && is_admin_request(request.method, request.path)) {
        error.status  = 403;
        error.code    = "admin_key_required";
        error.message = "this endpoint changes the server for everyone, so it needs the admin key "
                        "(the server's --admin-key value)";
        return error;
    }
    return std::nullopt;
}

bool reject_untrusted_request(const HostPolicy& policy, const ServeOptions& options,
                              const httplib::Request& request, httplib::Response& response) {
    // A refused header may hold any bytes; the JSON error body takes printable ASCII only.
    const auto quoted = [](std::string_view value) {
        constexpr std::size_t kMaxQuoted = 200;
        std::string out;
        for (const char c : value.substr(0, kMaxQuoted)) {
            out.push_back(c >= 0x20 && c < 0x7f ? c : '?');
        }
        return "'" + out + (value.size() > kMaxQuoted ? "...'" : "'");
    };
    const std::string host   = request.get_header_value("Host");
    const std::string origin = request.get_header_value("Origin");
    ApiError error;
    error.status = 403;
    error.type   = "invalid_request_error";
    const bool has_key = !options.api_key.empty();
    if (!has_key && !host_allowed(policy, host)) {
        // A name this server was not told about: DNS rebinding, or a name to add. With a key the
        // check is skipped: a rebound page cannot send the key, and any name a client uses works.
        error.code    = "host_not_allowed";
        error.message = "Host " + quoted(host) +
                        " is not a name this server answers to; start it with --allowed-host "
                        "NAME to accept another name (a server with --api-key accepts any)";
    } else if (!origin_allowed(policy, origin, host, has_key, options.enable_cors)) {
        // A browser page from another site, and nothing else (a key, --cors) to decide access.
        error.code    = "origin_not_allowed";
        error.message = "Origin " + quoted(origin) +
                        " is another site; a server without --api-key accepts browser requests "
                        "only from its own origin (set --api-key or --cors to allow others)";
    } else if (!is_dashboard_request(request.method, request.path) &&
               !fetch_site_allowed(request.get_header_value("Sec-Fetch-Site"), has_key,
                                   options.enable_cors)) {
        // A link, image or no-cors fetch from another site, which may carry no Origin. The browser
        // pages hold no data and may be linked to from anywhere. A preview counts as another site
        // too, so this is also how it may load its own empty page again and nothing else.
        error.code    = "cross_site_request";
        error.message = "a request another site started is refused by a server without --api-key "
                        "(set --api-key or --cors to allow it)";
    } else {
        return false;
    }
    ensure_http_request_id(request, response);
    if (is_anthropic_path(request.path)) {
        write_anthropic_error(response, error, response.get_header_value("request-id"));
    } else {
        write_openai_error(response, error);
    }
    return true;
}

void refuse_reply(const httplib::Request& request, httplib::Response& response, int status,
                  const std::string& code, const std::string& message) {
    ApiError error;
    error.status  = status;
    error.type    = status >= 500 ? "server_error" : "invalid_request_error";
    error.code    = code;
    error.message = message;
    ensure_http_request_id(request, response);
    if (is_anthropic_path(request.path)) {
        write_anthropic_error(response, error, response.get_header_value("request-id"));
    } else {
        write_openai_error(response, error);
    }
}

void register_reply_routes(httplib::Server& server, IdempotentReplies& replies) {
    server.Get("/v1/replies", [&replies](const httplib::Request& req, httplib::Response& res) {
        replies.replay(req, res);
    });
    server.Post("/v1/replies/cancel",
                [&replies](const httplib::Request& req, httplib::Response& res) {
                    replies.cancel(req, res);
                });
}

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger,
                       std::shared_ptr<OpenAIResponsesStore> responses_store,
                       std::shared_ptr<AnthropicReasoningStore> reasoning_store,
                       std::shared_ptr<HistoryStore> history)
    : options_(std::move(options)),
      host_policy_(make_server_host_policy(options_.host, options_.port, options_.allowed_hosts)),
      responses_store_(responses_store ? std::move(responses_store)
                                       : std::make_shared<OpenAIResponsesStore>(
                                             options_.response_store_max_records,
                                             options_.response_store_max_bytes)),
      openai_responses_store_(*responses_store_),
      anthropic_reasoning_store_(reasoning_store ? std::move(reasoning_store)
                                                 : std::make_shared<AnthropicReasoningStore>(
                                                       options_.response_store_max_records,
                                                       reasoning_store_max_bytes(
                                                           options_.response_store_max_bytes))),
      operational_log_(logger),
      request_jsonl_(options_.request_log_jsonl, options_.artifact_path, std::move(logger),
                     options_.request_log_lossy_detail),
      history_(std::move(history)),
      replies_({.max_bytes = options_.reply_replay_bytes}, refuse_reply) {
    // cpp-httplib is thread-per-connection: a worker is held for a connection's whole
    // life, including the idle keep-alive window between requests. Sizing the pool to the
    // request-lifetime capacity alone lets idle pooled connections occupy every worker, at
    // which point a C8 server accepts and runs requests strictly one at a time. Base
    // workers cover the admissible request capacity; the headroom is grown on demand for
    // connections that are merely open, and those dynamic workers retire once idle.
    constexpr std::size_t kKeepAliveWorkerHeadroom = 64;
    const std::size_t request_workers =
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests + 1;
    const std::size_t worker_limit = request_workers + kKeepAliveWorkerHeadroom;
    server_.new_task_queue         = [request_workers, worker_limit] {
        return new httplib::ThreadPool(request_workers, worker_limit, worker_limit);
    };
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, RequestLogContext context)
    : owner_(&owner), context_(std::move(context)) {
    owner_->record_request_start(context_);
}

bool HttpServer::RequestLifecycle::claim(State terminal) noexcept {
    State expected = State::Pending;
    return state_.compare_exchange_strong(expected, terminal, std::memory_order_acq_rel);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (claim(State::Done)) { owner_->record_request_done(context_, outcome); }
}

void HttpServer::RequestLifecycle::failure(const RequestFailure& failure) {
    if (claim(State::Error)) { owner_->record_request_failure(context_, failure); }
}

void HttpServer::RequestLifecycle::response_failure(const RequestFailure& failure) {
    owner_->record_response_failure(context_.id, failure);
}

std::shared_ptr<HttpServer::RequestLifecycle> HttpServer::begin_request(RequestLogContext context) {
    return std::make_shared<RequestLifecycle>(*this, std::move(context));
}

void HttpServer::record_request_start(const RequestLogContext& context) {
    request_jsonl_.write_request_start(context);
    operational_log_.request_start(context);
}

void HttpServer::record_request_rejected(const RequestRejectionLogContext& context) {
    metrics_.rejected();
    request_jsonl_.write_request_rejected(context);
    if (history_recorder_) { history_recorder_->rejected(context); }
    operational_log_.request_rejected(context);
}

ninfer::GenerationFirstTokenObserver HttpServer::first_token_observer() {
    return [this](const ninfer::GenerationFirstTokenObservation& observation) {
        metrics_.first_token(observation);
    };
}

ninfer::GenerationSchedulingObserver HttpServer::scheduling_observer(std::uint64_t request_id,
                                                                     std::string http_request_id) {
    if (!request_jsonl_.enabled()) { return {}; }
    return [this, request_id, http_request_id = std::move(http_request_id)](
               const ninfer::GenerationSchedulingObservation& observation) {
        request_jsonl_.write_request_scheduling(request_id, http_request_id, observation);
    };
}

void HttpServer::record_request_done(const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    metrics_.done(outcome);
    request_jsonl_.write_request_done(context, outcome);
    if (history_recorder_) { history_recorder_->done(context, outcome); }
    operational_log_.request_done(context, outcome);
}

void HttpServer::record_request_failure(const RequestLogContext& context,
                                        const RequestFailure& failure) {
    metrics_.failed(failure.classification == RequestFailureClass::ClientDisconnected);
    request_jsonl_.write_request_error(context, failure.machine_message);
    if (history_recorder_) { history_recorder_->failed(context, failure); }
    operational_log_.request_failure(context, failure);
}

void HttpServer::record_response_failure(std::uint64_t request_id, const RequestFailure& failure) {
    metrics_.response_failed();
    operational_log_.response_failure(request_id, failure);
}

void HttpServer::record_throughput(const ThroughputReport& report) {
    request_jsonl_.write_throughput(report);
    operational_log_.throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock                     = std::chrono::steady_clock;
    ninfer::RuntimeStats previous   = service_->runtime_stats();
    Clock::time_point previous_time = Clock::now();
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);
    Clock::time_point next_deadline = previous_time + interval;

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_until(lock, next_deadline, [this] { return stats_stopping_; })) {
                break;
            }
        }

        const ninfer::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        const ThroughputReport report      = make_throughput_report(
            previous, current, std::chrono::duration<double>(now - previous_time).count());
        if (throughput_report_has_activity(report)) { record_throughput(report); }
        previous      = current;
        previous_time = now;
        next_deadline += interval;
        const Clock::time_point after_write = Clock::now();
        if (next_deadline <= after_write) { next_deadline = after_write + interval; }
    }

    const ninfer::RuntimeStats current = service_->runtime_stats();
    const Clock::time_point now        = Clock::now();
    ThroughputReport tail              = make_throughput_report(
        previous, current, std::chrono::duration<double>(now - previous_time).count());
    // The exact partial interval remains useful to measurement consumers. Pretty throughput is a
    // fixed-cadence operational record and deliberately has no irregular shutdown tail.
    tail.final_interval = true;
    request_jsonl_.write_throughput(tail);
}

void HttpServer::stop_stats_reporter() {
    if (history_recorder_) { history_recorder_->stop(); }
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id, request-id, Idempotent-Replayed"},
             {"Access-Control-Allow-Headers",
              "Authorization, Content-Type, X-API-Key, anthropic-version, anthropic-beta, "
              "anthropic-user-profile-id, Idempotency-Key"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_http_request_id(req, res);
        set_version_header(res);
        // Before readiness and the key: a refused name or origin learns nothing, not even that
        // the model is loading.
        if (reject_untrusted_request(host_policy_, options_, req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        const bool dashboard = is_dashboard_request(req.method, req.path);
        if (!ready_.load(std::memory_order_acquire) && !dashboard) {
            // Runs for every route, including /health and OPTIONS, so a caller cannot tell "not
            // ready" apart from "unauthenticated" -- and skips the API-key check below, since a
            // loading-status response carries nothing worth protecting. The dashboard page is
            // static and served anyway: it then shows this 503 from its own polls.
            ApiError error;
            error.status  = 503;
            error.type    = "service_unavailable";
            error.code    = "model_loading";
            error.message = "The model is still loading. Retry shortly.";
            // Weight load plus warmup measured ~10s on the 27B and longer on the 35B. Two seconds
            // is a polite poll interval rather than a promise about when readiness arrives.
            res.set_header("Retry-After", "2");
            if (req.path.rfind("/v1/messages", 0) == 0) {
                write_anthropic_error(res, error, res.get_header_value("request-id"));
            } else {
                write_openai_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        if (const auto refused = refuse_credentials(options_, req)) {
            // Render the refusal in the shape the target endpoint speaks.
            if (req.path.rfind("/v1/messages", 0) == 0) {
                write_anthropic_error(res, *refused, res.get_header_value("request-id"));
            } else {
                write_openai_error(res, *refused);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    const auto write_failure =
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_http_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    operational_log_.http_failure(
                        endpoint_name(req.path),
                        make_request_failure(RequestFailurePhase::Http, e.error()),
                        response_request_id(res));
                }
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    write_anthropic_error(res, e.error(), res.get_header_value("request-id"));
                } else {
                    write_openai_error(res, e.error());
                }
            } catch (const std::exception& e) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, e.what()),
                    response_request_id(res));
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    ApiError error;
                    error.status  = 500;
                    error.message = e.what();
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else {
                    write_exception(res, e);
                }
            } catch (...) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, "unknown error"),
                    response_request_id(res));
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else {
                    write_openai_error(res, error);
                }
            }
        };
    server_.set_exception_handler(write_failure);

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool available = service_ != nullptr && service_->is_available();
        res.status           = available ? 200 : 503;
        res.set_content(nlohmann::json{{"status", available ? "ok" : "unavailable"},
                                       {"version", ninfer::product::build_version()}}
                            .dump(),
                        "application/json");
    });
    register_dashboard_routes(server_);
    register_history_routes(server_, history_);
    server_.Get("/v1/load", [this](const httplib::Request& req, httplib::Response& res) {
        handle_load(req, res);
    });
    server_.Get("/props", [this](const httplib::Request& req, httplib::Response& res) {
        handle_props(req, res);
    });
    server_.Get("/slots", [this](const httplib::Request&, httplib::Response& res) {
        // The Engine's last published lanes: never waits on the executor.
        res.set_header("Cache-Control", "no-store");
        res.set_content(render_slots_json(service_->runtime_stats(), options_.max_context),
                        "application/json");
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        // Pre-routing answers 503 until attach(), so service_ is published here.
        const auto stats = service_->runtime_stats();
        res.set_header("Cache-Control", "no-store");
        res.set_content(
            metrics_.render(stats, service_->is_available(), service_->admitted_requests()),
            "text/plain; version=0.0.4; charset=utf-8");
    });
    server_.Get(R"(/v1/models/([^/]+)/residency)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_model_residency(req, res);
                });
    server_.Post(R"(/v1/models/([^/]+)/suspend)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_model_suspend(req, res);
                 });
    server_.Post("/v1/context-store/flush", [this](const httplib::Request& req, httplib::Response& res) {
        handle_context_store_flush(req, res);
    });
    server_.Post(R"(/v1/models/([^/]+)/resume)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_model_resume(req, res);
                 });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    // The requests that write a reply: with an Idempotency-Key each runs once (replies_).
    const auto post_reply = [this, write_failure](
                                const char* path,
                                void (HttpServer::*handle)(const httplib::Request&,
                                                           httplib::Response&)) {
        server_.Post(path, [this, write_failure, handle](const httplib::Request& req,
                                                         httplib::Response& res) {
            replies_.answer(req, res,
                            [this, write_failure, handle](const httplib::Request& request,
                                                          httplib::Response& response) {
                                try {
                                    (this->*handle)(request, response);
                                } catch (...) {
                                    write_failure(request, response, std::current_exception());
                                }
                            });
        });
    };
    post_reply("/v1/chat/completions", &HttpServer::handle_chat_completions);
    post_reply("/v1/responses", &HttpServer::handle_responses);
    post_reply("/v1/messages", &HttpServer::handle_messages);
    register_reply_routes(server_, replies_);
    server_.Post("/v1/responses/input_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post("/v1/responses/compact",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(R"(/v1/responses/([^/]+)/cancel)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post("/v1/messages/count_tokens",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
}

void HttpServer::handle_load(const httplib::Request&, httplib::Response& res) const {
    LoadSample sample;
    sample.uptime_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - attached_at_).count();
    sample.admitted_requests = service_->admitted_requests();
    sample.stats             = service_->runtime_stats();
    sample.last_generation   = metrics_.last_generation_pace();
    res.set_header("Cache-Control", "no-store");
    res.set_content(make_load_report(load_capacity_, sample), "application/json");
}

void HttpServer::handle_props(const httplib::Request&, httplib::Response& res) const {
    // llama.cpp's /props reports a sleeping server the same way.
    auto props = nlohmann::json::parse(
        make_props(options_, model_description(), service_->sampling_defaults()));
    props["is_sleeping"] =
        service_->residency().state == ninfer::ModelResidency::Suspended;
    res.set_content(props.dump(), "application/json");
}

ModelDescription HttpServer::model_description() const {
    ModelDescription out{.id            = public_model_id_,
                         .max_model_len = options_.max_context,
                         .vision        = service_->engine_options().enable_vision,
                         .video         = service_->load_summary().takes_video,
                         .default_lora  = options_.default_lora,
                         .default_graft = options_.default_graft};
    for (const auto& lora : options_.loras) { out.loras.push_back(lora.name); }
    for (const auto& graft : options_.grafts) { out.grafts.push_back(graft.name); }
    return out;
}

namespace {

nlohmann::json residency_transition_json(const ninfer::ResidencyTransition& transition) {
    return nlohmann::json{{"ms", transition.seconds * 1000.0},
                          {"state_bytes", transition.state_bytes},
                          {"state_ms", transition.state_seconds * 1000.0},
                          {"weight_bytes", transition.weight_bytes},
                          {"weight_ms", transition.weight_seconds * 1000.0},
                          {"artifact_read_bytes", transition.artifact_read_bytes}};
}

// Adapted from NInfer-all 0dcb1da9 src/serve/http_server.cpp (Apache-2.0).
nlohmann::json residency_json(const std::string& model, const ninfer::ResidencyStatus& status) {
    return nlohmann::json{
        {"object", "model.residency"},
        {"model", model},
        {"enabled", status.enabled},
        {"state", status.state == ninfer::ModelResidency::Suspended ? "suspended" : "resident"},
        {"auto_resume", status.auto_resume},
        {"releasable_device_bytes", status.releasable_device_bytes},
        {"host_snapshot_bytes", status.host_snapshot_bytes},
        {"host_reserved_bytes", status.host_reserved_bytes},
        {"suspend_count", status.suspend_count},
        {"resume_count", status.resume_count},
        {"last_suspend", status.last_suspend ? residency_transition_json(*status.last_suspend)
                                             : nlohmann::json(nullptr)},
        {"last_resume", status.last_resume ? residency_transition_json(*status.last_resume)
                                           : nlohmann::json(nullptr)},
        {"last_error", status.last_error.empty() ? nlohmann::json(nullptr)
                                                 : nlohmann::json(status.last_error)}};
}

void fail_residency(httplib::Response& res, int status, std::string code, std::string message) {
    ApiError error;
    error.status  = status;
    error.type    = status >= 500 ? "server_error" : "invalid_request_error";
    error.code    = std::move(code);
    error.message = std::move(message);
    write_openai_error(res, error);
}

} // namespace

std::optional<std::chrono::seconds> parse_context_store_flush_body(std::string_view body) {
    constexpr std::int64_t kDefaultBudgetSeconds = 600;
    constexpr std::int64_t kMaximumBudgetSeconds = 3600;
    std::int64_t budget = kDefaultBudgetSeconds;
    try {
        const nlohmann::json parsed =
            body.empty() ? nlohmann::json::object() : nlohmann::json::parse(body);
        if (!parsed.is_object()) { return std::nullopt; }
        for (const auto& [key, value] : parsed.items()) {
            if (key != "budget_seconds" || !value.is_number_integer()) { return std::nullopt; }
            budget = value.get<std::int64_t>();
        }
    } catch (const std::exception&) { return std::nullopt; }
    if (budget < 1 || budget > kMaximumBudgetSeconds) { return std::nullopt; }
    return std::chrono::seconds(budget);
}

std::string context_store_flush_json(const ninfer::ContextStoreFlushReport& report) {
    return nlohmann::json{{"written", report.written},
                          {"unsaved", report.unsaved},
                          {"uploaded", report.uploaded},
                          {"seconds", report.seconds}}
        .dump();
}

// Writes every unsaved conversation to the context store and uploads what waits for the bucket,
// while serving carries on (Engine::flush_context_store), for a gateway draining the box or moving
// conversations elsewhere. Body: optional {"budget_seconds": 1-3600} (default 600). Answers once
// it is done or the budget is spent; "unsaved" > 0 or "uploaded": false says what was left.
void HttpServer::handle_context_store_flush(const httplib::Request& req, httplib::Response& res) {
    const auto budget = parse_context_store_flush_body(req.body);
    if (!budget) {
        fail_residency(res, 400, "invalid_request",
                       "request body must be a JSON object with at most an integer budget_seconds "
                       "from 1 to 3600");
        return;
    }
    try {
        res.set_content(context_store_flush_json(service_->flush_context_store(*budget)),
                        "application/json");
    } catch (const std::invalid_argument& error) {
        fail_residency(res, 409, "context_store_off", error.what());
    } catch (const std::exception& error) {
        fail_residency(res, 503, "context_store_unavailable", error.what());
    }
}

void HttpServer::handle_model_residency(const httplib::Request& req,
                                        httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        fail_residency(res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    res.set_content(residency_json(id, service_->residency()).dump(), "application/json");
}

void HttpServer::handle_model_suspend(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        fail_residency(res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    std::optional<bool> auto_resume;
    try {
        const nlohmann::json body =
            req.body.empty() ? nlohmann::json::object() : nlohmann::json::parse(req.body);
        if (!body.is_object()) { throw std::invalid_argument("body is not an object"); }
        for (const auto& [key, value] : body.items()) {
            if (key != "auto_resume" || !value.is_boolean()) {
                throw std::invalid_argument("unexpected field");
            }
            auto_resume = value.get<bool>();
        }
    } catch (const std::exception&) {
        fail_residency(res, 400, "invalid_request",
                       "request body must be a JSON object with at most a boolean auto_resume");
        return;
    }
    try {
        res.set_content(residency_json(id, service_->suspend(auto_resume)).dump(),
                        "application/json");
    } catch (const ninfer::RequestError& error) {
        if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
            fail_residency(res, 409, "model_busy", error.what());
        } else {
            fail_residency(res, 503, "model_unavailable", error.what());
        }
    } catch (const std::invalid_argument& error) {
        fail_residency(res, 400, "model_suspend_disabled", error.what());
    } catch (const std::exception& error) {
        fail_residency(res, 500, "model_residency_error", error.what());
    }
}

void HttpServer::handle_model_resume(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        fail_residency(res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    if (!req.body.empty()) {
        try {
            const nlohmann::json body = nlohmann::json::parse(req.body);
            if (!body.is_object() || !body.empty()) {
                throw std::invalid_argument("unexpected body");
            }
        } catch (const std::exception&) {
            fail_residency(res, 400, "invalid_request", "request body must be empty or {}");
            return;
        }
    }
    try {
        res.set_content(residency_json(id, service_->resume()).dump(), "application/json");
    } catch (const std::invalid_argument& error) {
        fail_residency(res, 400, "model_suspend_disabled", error.what());
    } catch (const std::exception& error) {
        fail_residency(res, 500, "model_residency_error", error.what());
    }
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(model_description(), unix_time_now()), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    res.set_content(make_model_object(model_description(), unix_time_now()), "application/json");
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

int HttpServer::bind_any_port() {
    const int port = server_.bind_to_any_port(options_.host);
    if (port <= 0) { return 0; }
    // Origins name the port, so the policy follows the one the system chose.
    host_policy_ = make_server_host_policy(options_.host, port, options_.allowed_hosts);
    return port;
}

void HttpServer::start_serving_during_startup() {
    if (startup_listener_.joinable()) {
        throw std::logic_error("HTTP startup listener is already running");
    }

    // The readiness gate lives in register_routes()'s single pre-routing handler, ahead of the
    // API-key check -- not here, so starting this listener never replaces (and thereby drops) the
    // auth/request-ID middleware for the remainder of the process's life.
    startup_listener_ = std::thread([this] {
        // listen_after_bind() blocks here for the whole life of the server, spanning the switch
        // from 503 to serving. stop() is what ends it. It can also throw before ever reaching
        // that loop -- the task queue's thread pool spawns its worker threads here, and
        // std::thread's constructor throws std::system_error under resource exhaustion. An
        // exception escaping a thread function is std::terminate, so it is caught and folded into
        // the same false result a synchronous listen() failure already produces.
        bool result = false;
        try {
            result = server_.listen_after_bind();
        } catch (const std::exception&) {
        }
        startup_listener_result_.store(result, std::memory_order_release);
    });
}

bool HttpServer::await_startup_listener() {
    if (startup_listener_.joinable()) { startup_listener_.join(); }
    return startup_listener_result_.load(std::memory_order_acquire);
}

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    // A context fit may have lowered the context at startup; the protocol limits follow it.
    options_.max_context           = service.options().max_context;
    options_.kv_capacity           = service.options().kv_capacity;
    const ninfer::LoadSummary load = service.load_summary();
    // MiniCPM5 generates named <function> and <param> tokens. The basic grammar
    // expects Qwen's <tool_call> syntax and filters out those native markers.
    if (load.architecture == "MiniCPM5MoEForCausalLM") {
        chat_tool_default_ = ToolConstraintMode::Automatic;
    }
    // memory_summary() waits for the completed worker boundary, including warmup publication, and
    // takes the Engine execution lock; read it once here, never per /v1/load poll.
    const ninfer::MemorySummary memory  = service.memory_summary();
    const ninfer::RuntimeStats baseline = service.runtime_stats();
    public_model_id_                    = resolve_public_model_id(options_, load.model_name);
    service_                            = &service;
    metrics_.configure(public_model_id_, service.engine_options(), memory, baseline);
    request_jsonl_.write_server_start(options_, service.engine_options(),
                                      service.sampling_defaults(), public_model_id_, load, memory);
    load_capacity_ = make_load_capacity(public_model_id_, service.engine_options(), memory);
    attached_at_   = std::chrono::steady_clock::now();
    if (history_) {
        history_recorder_ = std::make_unique<HistoryRecorder>(
            history_, public_model_id_,
            options_.devices.empty() ? options_.device : options_.devices.front(),
            [&service] { return service.runtime_stats(); },
            [this] { return metrics_.gpu_sample(); });
    }
    // Release: everything above must be visible to a handler that observes ready_ as true. This is
    // the only write, and handlers acquire it in the pre-routing guard before touching service_.
    ready_.store(true, std::memory_order_release);
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    if (public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    try {
        if (options_.log_stats_interval_ms != 0) {
            stats_stopping_ = false;
            stats_thread_   = std::thread([this] { run_stats_reporter(); });
        }
        if (history_recorder_) { history_recorder_->start(); }
        // When the startup listener is running, the accept loop is already live on its thread and
        // has been since bind(); calling listen_after_bind() again would try to accept on the same
        // socket from two threads. Wait for that loop instead.
        const bool result =
            startup_listener_.joinable() ? await_startup_listener() : server_.listen_after_bind();
        replies_.stop(); // before the caller destroys the service these requests run on
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        // Stop and join the startup listener before this exception unwinds past us. attach() has
        // already run by the time listen() can be called, so that thread is live against
        // service_; the caller (main.cpp) destroys the attached GenerationService, constructed
        // after this HttpServer, before this object -- leaving that thread dereferencing a
        // dangling pointer for however long stack unwinding takes if it is still running then.
        if (startup_listener_.joinable()) {
            server_.stop();
            startup_listener_.join();
        }
        replies_.stop();
        throw;
    }
}

void HttpServer::stop() { server_.stop(); }

HttpServer::~HttpServer() {
    if (startup_listener_.joinable()) {
        server_.stop();
        startup_listener_.join();
    }
    stop_stats_reporter();
}

} // namespace ninfer::serve
