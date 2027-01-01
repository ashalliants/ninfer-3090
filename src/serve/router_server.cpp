#include "serve/router_server.h"

#include "serve/dashboard_page.h"
#include "serve/history_http.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "product/version/version.h"
#include "serve/openai_common.h"
#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

using Json = nlohmann::json;

bool anthropic_path(const std::string& path) { return path.rfind("/v1/messages", 0) == 0; }

void write_error(const httplib::Request& req, httplib::Response& res, int status, std::string code,
                 std::string message) {
    ApiError error;
    error.status  = status;
    error.type    = status >= 500 ? "server_error" : "invalid_request_error";
    error.code    = std::move(code);
    error.message = std::move(message);
    // Each API family's id, before either envelope: an empty one would be kept by the later error
    // handler, which fills only an absent header.
    ensure_http_request_id(req, res);
    if (anthropic_path(req.path)) {
        write_anthropic_error(res, error, res.get_header_value("request-id"));
    } else {
        write_openai_error(res, error);
    }
}

// Maps the registry's failures onto HTTP.
void write_registry_error(const httplib::Request& req, httplib::Response& res,
                          std::exception_ptr failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const ModelUnknown& error) {
        write_error(req, res, 404, "model_not_found", error.what());
    } catch (const ModelBusy& error) {
        write_error(req, res, 409, "model_busy", error.what());
    } catch (const ModelNotLoaded& error) {
        write_error(req, res, 503, "model_not_loaded", error.what());
    } catch (const ModelLoadFailed& error) {
        write_error(req, res, 503, "model_load_failed", error.what());
    } catch (const std::exception& error) {
        write_error(req, res, 500, "router_error", error.what());
    }
}

// Discovery is reachable with the public key (or none), so a credential the model was started with
// must not appear in it: `--api-key VALUE` and `--api-key=VALUE` (and `--admin-key`), from the command
// line or a preset.
std::vector<std::string> redact_credentials(const std::vector<std::string>& arguments) {
    std::vector<std::string> out;
    out.reserve(arguments.size());
    bool redact_next = false;
    for (const std::string& argument : arguments) {
        if (redact_next) {
            out.emplace_back("<redacted>");
            redact_next = false;
        } else if (argument == "--api-key" || argument == "--admin-key") {
            out.push_back(argument);
            redact_next = true;
        } else if (argument.rfind("--api-key=", 0) == 0) {
            out.emplace_back("--api-key=<redacted>");
        } else if (argument.rfind("--admin-key=", 0) == 0) {
            out.emplace_back("--admin-key=<redacted>");
        } else {
            out.push_back(argument);
        }
    }
    return out;
}

Json model_entry(const ModelStatusSnapshot& status) {
    Json state{{"value", model_state_name(status.state)},
               {"args", redact_credentials(status.arguments)}};
    if (status.failed) {
        state["failed"] = true;
        if (!status.last_error.empty()) { state["last_error"] = status.last_error; }
    }
    // The same schema a single-model server advertises, so a client reads one shape either way.
    Json entry = Json::parse(make_model_object(
        ModelDescription{.id = status.id, .max_model_len = status.max_context, .vision = status.vision, .video = status.video},
        unix_time_now()));
    entry["aliases"] = status.aliases;
    // What each alias given alias-lora / alias-graft adds to a request that names it.
    if (!status.alias_fields.empty()) {
        Json fields = Json::object();
        for (const auto& [alias, wanted] : status.alias_fields) {
            Json one = Json::object();
            if (wanted.lora) { one["lora"] = *wanted.lora; }
            if (wanted.graft) { one["graft"] = *wanted.graft; }
            fields[alias] = std::move(one);
        }
        entry["alias_fields"] = std::move(fields);
    }
    entry["status"]  = std::move(state);
    return entry;
}

Json event_json(const ModelEvent& event) {
    Json out{{"model", event.model}, {"status", model_state_name(event.state)}};
    if (event.failed) {
        out["failed"] = true;
        out["error"]  = event.error;
    }
    return out;
}

// A `model` that is present but empty: an invalid selector, not an omitted one.
struct EmptySelector : std::invalid_argument {
    EmptySelector()
        : std::invalid_argument("\"model\" must not be empty; omit it to use the last model") {}
    explicit EmptySelector(const char* message) : std::invalid_argument(message) {}
};

// The model a request names: a JSON body's "model" on any method (GET and DELETE follow-ups may carry one), else a `model` query parameter, else
// empty when omitted (the most recently used loaded model). A present but empty one throws.
std::string requested_model(const httplib::Request& req, std::optional<Json>& body) {
    // Whatever Content-Type the client sent: the model parses its JSON body without looking at the
    // header (parse_json_body), so a body it would accept is also read here, for the selector, the
    // rewrite and the Responses routing alike.
    // One nested too deeply is refused here: no model accepts it, and it cannot be read for the selector.
    if (text::json_too_deep(req.body)) { throw EmptySelector("request body is nested too deeply"); }
    if (!req.body.empty()) {
        try {
            Json parsed = Json::parse(req.body);
            if (parsed.is_object()) {
                const auto found = parsed.find("model");
                if (found != parsed.end() && found->is_string()) {
                    std::string name = found->get<std::string>();
                    if (name.empty()) { throw EmptySelector(); }
                    body = std::move(parsed);
                    return name;
                }
                // Every model requires a string here, so a present one of another type is a client
                // error, not an omitted selector to be filled in with the default.
                if (found != parsed.end()) {
                    throw EmptySelector("\"model\" must be a non-empty string");
                }
                // The selector may be in the query; the body is still the one to rewrite.
                body = std::move(parsed);
            }
        } catch (const EmptySelector&) {
            throw;
        } catch (const std::exception&) {
            // The model answers a malformed body in its own words.
        }
    }
    if (req.has_param("model")) {
        std::string name = req.get_param_value("model");
        if (name.empty()) { throw EmptySelector(); }
        return name;
    }
    return {};
}

// The target without its `model` query parameter: the router consumed it, and the model's own
// endpoints reject query keys they do not know.
std::string without_model_param(const std::string& target) {
    const auto question = target.find('?');
    if (question == std::string::npos) { return target; }
    std::string kept;
    std::size_t start = question + 1;
    while (start <= target.size()) {
        std::size_t end = target.find('&', start);
        if (end == std::string::npos) { end = target.size(); }
        const std::string piece = target.substr(start, end - start);
        const std::string key   = httplib::decode_query_component(piece.substr(0, piece.find('=')));
        if (!piece.empty() && key != "model") { kept += (kept.empty() ? "" : "&") + piece; }
        start = end + 1;
    }
    return target.substr(0, question) + (kept.empty() ? "" : "?" + kept);
}

std::string lower_ascii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// A model id as an HTTP header value. Ids from a models directory are file names and may hold
// control characters, spaces at the ends or non-ASCII bytes, which a header cannot carry (the
// server drops such a header whole). Everything outside printable ASCII, and '%' itself, is
// written as %XX; catalog validation rejects a literal '%' in an id, so decoding is unambiguous.
std::string header_safe_id(const std::string& id) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    for (const unsigned char c : id) {
        if (c > 0x20 && c < 0x7F && c != '%') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

bool hop_by_hop(const std::string& name) {
    const std::string lower = lower_ascii(name);
    return lower == "connection" || lower == "keep-alive" || lower == "transfer-encoding" ||
           lower == "content-length" || lower == "content-type" || lower == "host" ||
           lower == "upgrade" || lower == "te" || lower == "trailer" ||
           lower == "proxy-connection" || lower == "content-encoding" ||
           lower.rfind("access-control-", 0) == 0;
}

// Chunks one relay may hold ahead of its client (each is at most one upstream read, about 16 KiB).
constexpr std::size_t kMaxQueuedChunks = 64;

// One relayed response: an upstream request on a thread of its own feeding the bytes the client's
// connection takes as they come, and the means to close the upstream connection early.
struct Relay {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::string> chunks;
    bool headers_ready = false;
    bool done          = false;
    bool failed        = false;
    int status         = 502;
    httplib::Headers headers;
    std::string error;
    std::shared_ptr<httplib::Client> client;
    std::thread worker;
};

} // namespace

std::optional<std::string> with_model_selector(std::string_view body, std::string_view model) {
    return with_string_member(body, "model", model);
}

std::optional<std::string> with_string_member(std::string_view body, std::string_view key,
                                              std::string_view value) {
    const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    std::size_t open = 0;
    while (open < body.size() && blank(body[open])) { ++open; }
    if (open >= body.size() || body[open] != '{') { return std::nullopt; }
    std::size_t after_open = open + 1;
    while (after_open < body.size() && blank(body[after_open])) { ++after_open; }
    const bool empty_object = after_open < body.size() && body[after_open] == '}';

    // One pass over the text, tracking nesting, to find the top-level `key` member's value.
    // Strings are skipped escape-aware; a key with an escape is decoded to compare exactly.
    std::size_t depth       = 0;
    char previous           = 0; // the last significant character, to tell keys from values
    bool member_key          = false;
    std::size_t value_begin = std::string_view::npos;
    std::size_t value_end   = std::string_view::npos;
    std::size_t last_end    = open;
    for (std::size_t i = open; i < body.size(); ++i) {
        const char c = body[i];
        if (blank(c)) { continue; }
        // A value begins. Only the last `key` member counts, as with a parsed object.
        if (depth == 1 && previous == ':' && member_key) {
            value_begin = i;
            value_end   = std::string_view::npos;
        }
        if (c == '"') {
            std::size_t end = i + 1;
            while (end < body.size() && body[end] != '"') { end += body[end] == '\\' ? 2 : 1; }
            if (end >= body.size()) { return std::nullopt; }
            if (depth == 1 && (previous == '{' || previous == ',')) {
                const std::string_view raw = body.substr(i, end - i + 1);
                try {
                    member_key = raw.find('\\') == std::string_view::npos
                                    ? raw.substr(1, raw.size() - 2) == key
                                    : Json::parse(raw).get<std::string>() == key;
                } catch (const std::exception&) { return std::nullopt; }
            }
            i        = end;
            previous = '"';
            last_end = end + 1;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            if (depth == 0) { return std::nullopt; }
            if (depth == 1 && member_key && value_begin != std::string_view::npos &&
                value_end == std::string_view::npos) {
                value_end = last_end;
            }
            --depth;
            if (depth == 0) { break; }
        } else if (c == ',' && depth == 1) {
            if (member_key && value_begin != std::string_view::npos &&
                value_end == std::string_view::npos) {
                value_end = last_end;
            }
            member_key = false;
        }
        previous = c;
        last_end = i + 1;
    }
    if (depth != 0) { return std::nullopt; }

    const std::string quoted = Json(std::string(value)).dump();
    std::string out;
    out.reserve(body.size() + quoted.size() + 12);
    if (value_begin != std::string_view::npos && value_end != std::string_view::npos) {
        out.append(body.substr(0, value_begin)).append(quoted).append(body.substr(value_end));
    } else {
        out.append(body.substr(0, open + 1)).append(Json(std::string(key)).dump()).append(":").append(quoted);
        if (!empty_object) { out.push_back(','); }
        out.append(body.substr(open + 1));
    }
    return out;
}

bool is_json_content_type(std::string_view content_type) {
    return lower_ascii(std::string(content_type)).find("json") != std::string::npos;
}

namespace {
// Whether a Responses create asks to be stored, from the body route() already parsed (whatever the
// Content-Type, as the model reads it). A body that is not a JSON object is refused by the model,
// which keeps nothing, so it counts as storing nothing.
bool create_stores(const std::optional<Json>& body) {
    if (!body) { return false; }
    const auto found = body->find("store");
    return found != body->end() && found->is_boolean() ? found->get<bool>() : true;
}
} // namespace

void ResponseOwners::record(const std::string& id, const std::string& model) {
    std::lock_guard lock(mutex_);
    if (const auto found = index_.find(id); found != index_.end()) {
        // Made again (by this or another model): it moves to the front of its new owner's list.
        recent_[found->second.model].erase(found->second.position);
        index_.erase(found);
    }
    Recent& mine = recent_[model];
    mine.push_front(id);
    index_[id]              = Entry{model, mine.begin()};
    const std::size_t limit = std::max<std::size_t>(limit_of_(model), 1);
    while (mine.size() > limit) {
        index_.erase(mine.back());
        mine.pop_back();
    }
}

std::optional<std::string> ResponseOwners::owner(const std::string& id) {
    std::lock_guard lock(mutex_);
    const auto found = index_.find(id);
    if (found == index_.end()) { return std::nullopt; }
    Recent& mine = recent_[found->second.model];
    mine.splice(mine.begin(), mine, found->second.position);
    return found->second.model;
}

void ResponseOwners::forget(const std::string& id) {
    std::lock_guard lock(mutex_);
    const auto found = index_.find(id);
    if (found == index_.end()) { return; }
    recent_[found->second.model].erase(found->second.position);
    index_.erase(found);
}

std::size_t ResponseOwners::size() const {
    std::lock_guard lock(mutex_);
    return index_.size();
}

void ResponseIdScanner::feed(std::string_view data) {
    // The id is among the first keys of the response object (the server writes them sorted), so a
    // bounded prefix is enough; a reply that gives none in it is left unrecorded.
    constexpr std::size_t kScanBytes = 64 * 1024;
    constexpr std::string_view key   = "\"id\":\"resp_";
    note_failure(data);
    if (id_ || seen_.size() >= kScanBytes) { return; }
    seen_.append(data.substr(0, kScanBytes - seen_.size()));
    const std::size_t at = seen_.find(key, resume_);
    if (at == std::string::npos) {
        // The key may begin in these bytes and end in the next piece.
        resume_ = seen_.size() < key.size() ? 0 : seen_.size() - key.size() + 1;
        return;
    }
    const std::size_t begin = at + key.size() - 5; // the id starts at "resp_"
    std::size_t end         = begin;
    while (end < seen_.size() && seen_[end] != '"') { ++end; }
    if (end == seen_.size()) {
        resume_ = at; // the id is cut off; the next piece completes it
        return;
    }
    id_ = seen_.substr(begin, end - begin);
}

void ResponseIdScanner::note_failure(std::string_view data) {
    // An SSE stream that ends in a failure event was not stored, whatever id it announced first.
    // At the start of a line: in a JSON body, newlines inside strings are escaped, so quoted text
    // cannot pass for the event.
    constexpr std::string_view event = "\nevent: response.failed";
    if (failed_) { return; }
    tail_.append(data);
    failed_ = tail_.find(event) != std::string::npos;
    if (tail_.size() >= event.size()) { tail_.erase(0, tail_.size() - (event.size() - 1)); }
}

std::optional<std::string> response_id_from_path(std::string_view path) {
    constexpr std::string_view prefix = "/v1/responses/";
    if (path.substr(0, prefix.size()) != prefix) { return std::nullopt; }
    std::string_view rest = path.substr(prefix.size());
    const std::size_t slash = rest.find('/');
    const std::string_view id = rest.substr(0, slash);
    const std::string_view tail = slash == std::string_view::npos ? std::string_view()
                                                                  : rest.substr(slash);
    if (id.empty() || id == "input_tokens" || id == "compact") { return std::nullopt; }
    if (!tail.empty() && tail != "/input_items" && tail != "/cancel") { return std::nullopt; }
    return std::string(id);
}

RouterServer::RouterServer(ServeOptions options, ModelRegistry& registry,
                           std::shared_ptr<RoutedPorts> ports,
                           std::shared_ptr<spdlog::logger> logger,
                           std::shared_ptr<HistoryStore> history)
    : options_(std::move(options)),
      host_policy_(make_server_host_policy(options_.host, options_.port, options_.allowed_hosts)),
      registry_(registry), ports_(std::move(ports)), logger_(std::move(logger)),
      history_(std::move(history)), response_owners_([this](const std::string& model) {
          // A model the registry does not know cannot come from a lease; the router-wide option is
          // the safe answer.
          return registry_.response_store_records(model)
              .value_or(options_.response_store_max_records);
      }),
      replies_({.max_bytes = options_.reply_replay_bytes}, refuse_reply) {
    // cpp-httplib is thread-per-connection, and a relayed request holds a router worker for as long
    // as its model holds the matching worker of its own server.
    constexpr std::size_t kBaseWorkers = 32;
    constexpr std::size_t kMaxWorkers  = 320;
    server_.new_task_queue             = [] {
        return new httplib::ThreadPool(kBaseWorkers, kMaxWorkers, kMaxWorkers);
    };
    server_.set_socket_options(configure_http_server_socket);
    // A model's preset section may raise or lower its own --max-request-mib; the router takes the
    // largest of the models' limits (not the top-level default, which could be larger than every
    // model's), and the model's own server then enforces its limit with its own error.
    options_.max_request_bytes = registry_.max_request_bytes();
    server_.set_payload_max_length(options_.max_request_bytes);
    // An oversized body is refused before any route runs; give it the JSON error the models give.
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_, request, response);
    });
    register_routes();
}

RouterServer::~RouterServer() = default;

bool RouterServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

bool RouterServer::listen() {
    // Runs on a background thread: an escaping exception would terminate the process instead of
    // reaching the caller's listen-failure path.
    bool listened = false;
    try {
        listened = server_.listen_after_bind();
    } catch (...) {}
    replies_.stop();
    return listened;
}

void RouterServer::stop() {
    registry_.stop();
    server_.stop();
}

void RouterServer::register_routes() {
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id, request-id, Idempotent-Replayed"},
             {"Access-Control-Allow-Headers",
              "Authorization, Content-Type, X-API-Key, anthropic-version, anthropic-beta, "
              "anthropic-user-profile-id, Idempotency-Key"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }
    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        // On every response, errors included, as on a single-model server.
        res.set_header("X-NInfer-Version", std::string(ninfer::product::build_version()));
        if (reject_untrusted_request(host_policy_, options_, req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        // Here, not in the models: they run keyless on loopback, so a relayed admin route (the
        // context-store flush) is checked before it is forwarded.
        if (const auto refused = refuse_credentials(options_, req)) {
            write_error(req, res, refused->status, refused->code, refused->message);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    server_.set_exception_handler(
        [](const httplib::Request& req, httplib::Response& res, std::exception_ptr failure) {
            write_registry_error(req, res, std::move(failure));
        });

    server_.Get("/health", [this](const httplib::Request& req, httplib::Response& res) {
        handle_health(req, res);
    });
    server_.Get("/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Post("/models/load", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models_load(req, res);
    });
    server_.Post("/models/unload", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models_unload(req, res);
    });
    server_.Post("/models/sleep", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models_sleep(req, res);
    });
    server_.Get("/models/sse", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models_sse(req, res);
    });
    server_.Get(R"(/v1/models/([^/]+)/residency)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_residency(req, res);
                });
    server_.Post(R"(/v1/models/([^/]+)/suspend)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_suspend(req, res);
                 });
    server_.Post(R"(/v1/models/([^/]+)/resume)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_resume(req, res);
                 });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    // The router serves the pages itself; the endpoints the live one polls are the status endpoints
    // below, which answer for the model that last served.
    register_dashboard_routes(server_);
    register_history_routes(server_, history_);
    // Status endpoints read the model that last served without waking a sleeping one.
    for (const char* path : {"/props", "/metrics", "/v1/load", "/slots"}) {
        server_.Get(path, [this](const httplib::Request& req, httplib::Response& res) {
            route_status(req, res);
        });
    }
    register_reply_routes(server_, replies_);
    // Here rather than in the models, so a model stays awake for a reply nobody is reading.
    for (const char* path : {"/v1/chat/completions", "/v1/responses", "/v1/messages"}) {
        server_.Post(path, [this](const httplib::Request& req, httplib::Response& res) {
            replies_.answer(req, res,
                            [this](const httplib::Request& request, httplib::Response& response) {
                                try {
                                    route(request, response);
                                } catch (...) {
                                    write_registry_error(request, response,
                                                         std::current_exception());
                                }
                            });
        });
    }
    server_.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
        route(req, res);
    });
    server_.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
        route(req, res);
    });
    server_.Delete(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
        route(req, res);
    });
}

void RouterServer::handle_health(const httplib::Request&, httplib::Response& res) const {
    std::size_t loaded = 0;
    std::size_t total  = 0;
    for (const ModelStatusSnapshot& status : registry_.status()) {
        ++total;
        if (status.state == ModelState::Loaded) { ++loaded; }
    }
    res.set_header("Cache-Control", "no-store");
    res.set_content(Json{{"status", "ok"},
                         {"version", std::string(ninfer::product::build_version())},
                         {"models", total},
                         {"loaded", loaded}}.dump(),
                    "application/json");
}

void RouterServer::handle_models(const httplib::Request& req, httplib::Response& res) const {
    ensure_http_request_id(req, res);
    Json data = Json::array();
    for (const ModelStatusSnapshot& status : registry_.status()) {
        data.push_back(model_entry(status));
    }
    res.set_content(Json{{"object", "list"}, {"data", std::move(data)}}.dump(),
                    "application/json");
}

void RouterServer::handle_model(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto status    = registry_.status(id);
    if (!status) {
        write_error(req, res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    ensure_http_request_id(req, res);
    res.set_content(model_entry(*status).dump(), "application/json");
}

namespace {

// The "model" of a /models/* request body.
std::string body_model(const httplib::Request& req) {
    try {
        const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
        if (body.is_object()) {
            const auto found = body.find("model");
            if (found != body.end() && found->is_string()) {
                std::string name = found->get<std::string>();
                if (name.empty()) { throw EmptySelector(); }
                return name;
            }
        }
    } catch (const EmptySelector&) {
        throw;
    } catch (const std::exception&) {}
    throw std::invalid_argument("the request body must be a JSON object with a \"model\" string");
}

void write_ok(httplib::Response& res) {
    res.set_content(Json{{"success", true}}.dump(), "application/json");
}

} // namespace

void RouterServer::handle_models_load(const httplib::Request& req, httplib::Response& res) {
    try {
        registry_.load(body_model(req));
        write_ok(res);
    } catch (const std::invalid_argument& error) {
        if (dynamic_cast<const ModelUnknown*>(&error) != nullptr) {
            write_registry_error(req, res, std::current_exception());
        } else {
            write_error(req, res, 400, "invalid_request", error.what());
        }
    } catch (...) {
        write_registry_error(req, res, std::current_exception());
    }
}

void RouterServer::handle_models_unload(const httplib::Request& req, httplib::Response& res) {
    try {
        registry_.unload(body_model(req));
        write_ok(res);
    } catch (const std::invalid_argument& error) {
        if (dynamic_cast<const ModelUnknown*>(&error) != nullptr) {
            write_registry_error(req, res, std::current_exception());
        } else {
            write_error(req, res, 400, "invalid_request", error.what());
        }
    } catch (...) {
        write_registry_error(req, res, std::current_exception());
    }
}

void RouterServer::handle_models_sleep(const httplib::Request& req, httplib::Response& res) {
    try {
        const std::string model = body_model(req);
        bool hold               = false;
        bool wait               = true;
        const Json body         = Json::parse(req.body);
        for (const auto& [key, flag] : {std::pair<const char*, bool*>{"hold", &hold},
                                        std::pair<const char*, bool*>{"wait", &wait}}) {
            const auto found = body.find(key);
            if (found == body.end()) { continue; }
            if (!found->is_boolean()) {
                throw std::invalid_argument(std::string("\"") + key + "\" must be a boolean");
            }
            *flag = found->get<bool>();
        }
        registry_.sleep(model, hold, wait);
        write_ok(res);
    } catch (const std::invalid_argument& error) {
        if (dynamic_cast<const ModelUnknown*>(&error) != nullptr) {
            write_registry_error(req, res, std::current_exception());
        } else {
            write_error(req, res, 400, "invalid_request", error.what());
        }
    } catch (...) {
        write_registry_error(req, res, std::current_exception());
    }
}

void RouterServer::handle_models_sse(const httplib::Request&, httplib::Response& res) {
    // Start after what is already kept: a subscriber wants changes, and GET /models has the state.
    std::vector<ModelEvent> skipped;
    auto cursor = std::make_shared<std::uint64_t>(
        registry_.events(0, std::chrono::milliseconds(0), skipped));
    prepare_sse_response(res);
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, cursor](size_t, httplib::DataSink& sink) {
            std::vector<ModelEvent> events;
            *cursor = registry_.events(*cursor, std::chrono::milliseconds(15000), events);
            if (!sink.is_writable()) { return false; }
            std::string text;
            for (const ModelEvent& event : events) {
                text += "data: " + event_json(event).dump() + "\n\n";
            }
            if (text.empty()) { text = ": keep-alive\n\n"; }
            return sink.write(text.data(), text.size());
        });
}

void RouterServer::handle_residency(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto resolved  = registry_.resolve(id);
    if (!resolved) {
        write_error(req, res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    // A loaded or sleeping model answers for itself without being woken.
    if (auto lease = registry_.observe(*resolved)) {
        relay(req, res, std::move(*lease), "GET", "/v1/models/" + *resolved + "/residency", {});
        return;
    }
    // Nothing to relay to: report the registry's own state, which is loading or unloading while
    // the model is in transition.
    const auto status        = registry_.status(*resolved);
    const std::string state  = status ? model_state_name(status->state) : "unloaded";
    ensure_http_request_id(req, res);
    res.set_content(Json{{"object", "model.residency"},
                         {"model", *resolved},
                         {"status", state},
                         {"state", state}}
                        .dump(),
                    "application/json");
}

void RouterServer::handle_suspend(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto resolved  = registry_.resolve(id);
    if (!resolved) {
        write_error(req, res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    bool hold = false;
    try {
        const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
        if (!body.is_object()) { throw std::invalid_argument("body is not an object"); }
        for (const auto& [key, value] : body.items()) {
            if (key != "auto_resume" || !value.is_boolean()) {
                throw std::invalid_argument("unexpected field");
            }
            hold = !value.get<bool>();
        }
    } catch (const std::exception&) {
        write_error(req, res, 400, "invalid_request",
                    "request body must be a JSON object with at most a boolean auto_resume");
        return;
    }
    try {
        registry_.sleep(*resolved, hold, /*wait=*/false);
    } catch (const ModelNotLoaded& error) {
        write_error(req, res, 400, "model_suspend_unavailable", error.what());
        return;
    } catch (...) {
        write_registry_error(req, res, std::current_exception());
        return;
    }
    handle_residency(req, res);
}

void RouterServer::handle_resume(const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    const auto resolved  = registry_.resolve(id);
    if (!resolved) {
        write_error(req, res, 404, "model_not_found", "model '" + id + "' not found");
        return;
    }
    try {
        registry_.load(*resolved);
    } catch (...) {
        write_registry_error(req, res, std::current_exception());
        return;
    }
    handle_residency(req, res);
}

void RouterServer::route(const httplib::Request& req, httplib::Response& res) {
    std::optional<Json> body;
    std::string name;
    try {
        name = requested_model(req, body);
    } catch (const EmptySelector& error) {
        write_error(req, res, 400, "invalid_request", error.what());
        return;
    }
    // Responses live in the store of the model that made them: a follow-up that names no model goes
    // to that one, not to whichever served last. A model the client names is the client's choice.
    const std::optional<std::string> response_id = response_id_from_path(req.path);
    if (name.empty()) {
        std::optional<std::string> owner;
        if (response_id) {
            owner = response_owners_.owner(*response_id);
        } else if (body && req.method == "POST" &&
                   (req.path == "/v1/responses" || req.path == "/v1/responses/input_tokens")) {
            const auto previous = body->find("previous_response_id");
            if (previous != body->end() && previous->is_string()) {
                owner = response_owners_.owner(previous->get<std::string>());
            }
        }
        if (owner) { name = std::move(*owner); }
    }
    // A client that hangs up while the model loads or waits for room stops the wait; the model
    // being loaded for it is not abandoned half-built (see ModelRegistry::acquire).
    std::optional<ModelRegistry::Lease> acquired;
    try {
        acquired.emplace(
            registry_.acquire(name, std::nullopt, [&req] { return client_disconnected(req); }));
    } catch (const RequestCancelled&) {
        res.status = 499;
        return;
    }
    ModelRegistry::Lease lease = std::move(*acquired);
    std::string payload        = req.body;
    // The model knows itself by its id, not by an alias the client used.
    // A selector given in the query is carried into the body, which the models require.
    if (body) {
        const auto found = body->find("model");
        const bool named = found != body->end() && found->is_string();
        // A body without a selector gets one too when the request was default-routed: the model
        // requires the field.
        if ((named && found->get<std::string>() != lease.model()) || !named) {
            // Only the selector's text changes, so the model reads every number as sent.
            if (auto rewritten = with_model_selector(req.body, lease.model())) {
                payload = std::move(*rewritten);
            }
        }
    }
    // An alias given alias-lora / alias-graft stands for that LoRA or graft: a request naming it
    // gets the field unless it sets the field itself (any value, "" included, is the client's
    // choice). Clients that cannot send extra fields pick a variant by model name alone.
    if (body && body->is_object() && !name.empty()) {
        if (const auto wanted = registry_.alias_fields(name)) {
            for (const auto& [field, value] :
                 {std::pair{"lora", wanted->lora}, std::pair{"graft", wanted->graft}}) {
                if (!value || body->contains(field)) { continue; }
                if (auto added = with_string_member(payload, field, *value)) {
                    payload = std::move(*added);
                }
            }
        }
    }
    // A create's reply tells which model made the response; the follow-ups need it.
    // A create with "store": false is kept nowhere, so it has no owner to remember.
    Tap tap;
    Done done;
    const bool is_create = req.method == "POST" && req.path == "/v1/responses";
    if (is_create && create_stores(body)) {
        auto scanner = std::make_shared<ResponseIdScanner>();
        tap          = [this, model = lease.model(), scanner](std::string_view data) {
            const bool known = scanner->id().has_value();
            scanner->feed(data);
            if (!known && scanner->id()) { response_owners_.record(*scanner->id(), model); }
        };
        // The router cannot see the moment the model commits a response, so an interrupted reply
        // keeps its owner. A non-streamed reply is written after the commit. A stream commits just
        // before its last event, so only one cut off earlier was not stored; keeping that owner
        // costs a map slot and a not-found from the owner, which is what an unknown id gets anyway,
        // while forgetting a stored one would misroute its follow-ups. The one positive sign that
        // nothing was stored is a response.failed event, and that forgets the id.
        done = [this, scanner] {
            if (scanner->id() && scanner->failed()) { response_owners_.forget(*scanner->id()); }
        };
    }
    relay(req, res, std::move(lease), req.method, without_model_param(req.target),
          std::move(payload), std::move(tap), std::move(done));
    // Gone from the model's store, so no longer anyone's.
    if (response_id && req.method == "DELETE" && res.status / 100 == 2) {
        response_owners_.forget(*response_id);
    }
}

void RouterServer::route_status(const httplib::Request& req, httplib::Response& res) {
    auto lease = registry_.observe("");
    if (!lease) {
        write_error(req, res, 503, "model_not_loaded", "no model is loaded");
        return;
    }
    // Each status request is resolved on its own against the model that last served, so two
    // requests a client sends together can be answered by different models. Name the one that
    // answered, so a client (the dashboard) can tell when its readings do not belong together.
    res.set_header("X-Ninfer-Model", header_safe_id(lease->model()));
    relay(req, res, std::move(*lease), req.method, without_model_param(req.target), {});
}

void RouterServer::relay(const httplib::Request& req, httplib::Response& res,
                         ModelRegistry::Lease lease, const std::string& method,
                         const std::string& target, std::string body, Tap tap, Done done) {
    const auto port = ports_->get(lease.model());
    if (!port) {
        write_error(req, res, 503, "model_not_loaded",
                    "model '" + lease.model() + "' is not serving");
        return;
    }
    auto relayed    = std::make_shared<Relay>();
    relayed->client = std::make_shared<httplib::Client>("127.0.0.1", *port);
    relayed->client->set_connection_timeout(10, 0);
    // A response may wait on a long prefill; the model's own limits decide when it gives up.
    relayed->client->set_read_timeout(24 * 3600, 0);
    relayed->client->set_write_timeout(600, 0);
    relayed->client->set_keep_alive(false);

    httplib::Request upstream;
    upstream.method = method;
    upstream.path   = target;
    upstream.body   = std::move(body);
    for (const auto& [name, value] : req.headers) {
        const std::string lower = lower_ascii(name);
        // The model needs no credentials (it listens on loopback for the router alone) and no
        // Origin or Sec-Fetch-* (the router has checked them, and the keyless model would refuse
        // what the router's key or --cors let in), and
        // compression is the router's business with its client, not the model's.
        if (hop_by_hop(name) || dropped_when_relaying(name) || lower == "accept-encoding") {
            continue;
        }
        upstream.headers.emplace(name, value);
    }
    if (!upstream.body.empty()) {
        upstream.set_header("Content-Type", req.get_header_value("Content-Type", "application/json"));
    }
    upstream.response_handler = [relayed](const httplib::Response& response) {
        std::lock_guard lock(relayed->mutex);
        relayed->status        = response.status;
        relayed->headers       = response.headers;
        relayed->headers_ready = true;
        relayed->changed.notify_all();
        return true;
    };
    upstream.content_receiver = [relayed, tap = std::move(tap)](const char* data, size_t length,
                                                                size_t, size_t) {
        std::unique_lock lock(relayed->mutex);
        // Backpressure: a client that reads slowly makes the upstream read wait here, so the
        // router holds a bounded backlog rather than the whole response. Closing the relay (the
        // client went away) sets done and ends the wait.
        relayed->changed.wait(lock, [&] {
            return relayed->done || relayed->chunks.size() < kMaxQueuedChunks;
        });
        if (relayed->done) { return false; }
        // Before the client can see the bytes, so a follow-up it sends at once finds the owner.
        if (tap && relayed->status / 100 == 2) { tap(std::string_view(data, length)); }
        relayed->chunks.emplace_back(data, length);
        relayed->changed.notify_all();
        return true;
    };
    relayed->worker = std::thread([relayed, done = std::move(done),
                                   request = std::move(upstream)]() mutable {
        httplib::Response response;
        httplib::Error error = httplib::Error::Success;
        const bool ok        = relayed->client->send(request, response, error);
        if (done) { done(); }
        std::lock_guard lock(relayed->mutex);
        // The client calls response_handler only while processing a body, so a HEAD response (and
        // any other without one) reaches here with its status and headers still unrecorded.
        if (ok && !relayed->headers_ready) {
            relayed->status        = response.status;
            relayed->headers       = response.headers;
            relayed->headers_ready = true;
        }
        // A request that fails while the relay is still open is an upstream failure, before or
        // after the headers; one that fails because the relay was closed is the client leaving.
        if (!ok && !relayed->done) {
            relayed->failed = true;
            relayed->error  = httplib::to_string(error);
        }
        relayed->done = true;
        relayed->changed.notify_all();
    });

    // Closes the upstream connection and waits for its thread: the model sees the disconnect and
    // stops generating for a client that is gone.
    const auto finish = [relayed](bool) {
        {
            std::lock_guard lock(relayed->mutex);
            relayed->done = true;
        }
        relayed->changed.notify_all();
        relayed->client->stop();
        if (relayed->worker.joinable()) { relayed->worker.join(); }
    };

    std::unique_lock lock(relayed->mutex);
    // The model may still be loading a prompt or generating before it sends headers; wake now and
    // then to notice a client that has gone, and stop the upstream request for it.
    while (!relayed->headers_ready && !relayed->done) {
        relayed->changed.wait_for(lock, std::chrono::milliseconds(500));
        if (!relayed->headers_ready && !relayed->done && client_disconnected(req)) {
            lock.unlock();
            finish(false);
            return;
        }
    }
    if (!relayed->headers_ready) {
        lock.unlock();
        finish(false);
        write_error(req, res, 502, "model_unreachable",
                    "model '" + lease.model() + "' did not answer" +
                        (relayed->error.empty() ? std::string() : ": " + relayed->error));
        return;
    }
    res.status = relayed->status;
    std::string content_type = "application/json";
    for (const auto& [name, value] : relayed->headers) {
        if (lower_ascii(name) == "content-type") {
            content_type = value;
        } else if (!hop_by_hop(name) && lower_ascii(name) != "x-ninfer-version") {
            // The router stamped its own on the way in; one copy per response.
            res.set_header(name, value);
        }
    }
    lock.unlock();

    // The lease goes with the response: the model stays awake until the last byte is delivered.
    auto held = std::make_shared<ModelRegistry::Lease>(std::move(lease));
    res.set_chunked_content_provider(
        content_type,
        [relayed](size_t, httplib::DataSink& sink) {
            std::unique_lock lock(relayed->mutex);
            for (;;) {
                if (!relayed->chunks.empty()) {
                    std::string chunk = std::move(relayed->chunks.front());
                    relayed->chunks.pop_front();
                    lock.unlock();
                    relayed->changed.notify_all();
                    return sink.write(chunk.data(), chunk.size());
                }
                if (relayed->done) {
                    // Headers are out, so the status cannot change: drop the connection rather than
                    // end the body as though the model had finished.
                    if (relayed->failed) { return false; }
                    sink.done();
                    return true;
                }
                // Wake now and then to notice a client that has gone while the model is busy.
                relayed->changed.wait_for(lock, std::chrono::milliseconds(500));
                if (!sink.is_writable()) { return false; }
            }
        },
        [finish, held](bool success) { finish(success); });
}

} // namespace ninfer::serve
