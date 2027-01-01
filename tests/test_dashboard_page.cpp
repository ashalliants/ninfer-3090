// The browser pages ninfer-serve holds (serve/dashboard_page.h), host only:
//   - page_embedded: the live page is in the binary and polls /slots, /metrics and /v1/load;
//   - every_page_stands_alone: each page is a whole HTML document with the shared style and script
//     inside, links to the others and names no external URL (it must work offline);
//   - page_writes_no_markup: no script ever turns a string into markup or code (no innerHTML,
//     outerHTML, insertAdjacentHTML, document.write, srcdoc, DOMParser, setHTML, eval, Function,
//     javascript: URLs, on* attributes or string timers), which is what makes the inline script
//     safe under the page's Content-Security-Policy;
//   - content_policy: the policy denies everything by default, lets a page fetch from its own
//     origin only, and forbids framing;
//   - preview_is_shut_in: the page that runs a model's HTML gets an origin of its own and no
//   network,
//     and the other pages may frame only the server's own;
//   - keyless_route: GET and HEAD of a page are served without the key; other methods, other
//     paths and look-alike paths are not.
#include "serve/dashboard_page.h"

#include <cstdio>
#include <string_view>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

bool contains(std::string_view text, std::string_view needle) {
    return text.find(needle) != std::string_view::npos;
}

void page_embedded() {
    const std::string_view page = ninfer::serve::dashboard_pages().front().html;
    check(!page.empty(), "page_embedded: the page is not empty");
    check(page.substr(0, 15) == "<!doctype html>", "page_embedded: starts with <!doctype html>");
    check(contains(page, "</html>"), "page_embedded: the whole file is embedded");
    check(contains(page, "'/slots'"), "page_embedded: polls /slots");
    check(contains(page, "'/metrics'"), "page_embedded: polls /metrics");
    check(contains(page, "'/v1/load'"), "page_embedded: polls /v1/load");
    check(contains(page, "'/v1/models'"), "page_embedded: lists the models from /v1/models");
    check(contains(page, "'/v1/chat/completions'"), "page_embedded: the test message posts to /v1/chat/completions");
    for (const char* route : {"'/models/load'", "'/models/unload'", "'/models/sleep'"}) {
        if (!contains(page, route)) {
            std::fprintf(stderr, "FAIL: page_embedded: the router actions use %s\n", route);
            ++failures;
        }
    }
}

void page_writes_no_markup(std::string_view page) {
    // Every way a script turns a string into markup or code (document.write covers writeln).
    for (const char* sink : {"innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
                             "srcdoc", "DOMParser", "parseFromString", "createContextualFragment",
                             "setHTML", "eval(", "Function(", "javascript:", "setAttribute('on",
                             "setAttribute(\"on"}) {
        if (contains(page, sink)) {
            std::fprintf(stderr, "FAIL: page_writes_no_markup: the script uses %s\n", sink);
            ++failures;
        }
    }
    // A timer given a string runs it as code; the page passes functions only.
    check(!contains(page, "setTimeout('") && !contains(page, "setTimeout(\"") &&
              !contains(page, "setInterval('") && !contains(page, "setInterval(\""),
          "page_writes_no_markup: a timer given a string of code");
}

void every_page_stands_alone() {
    for (const auto& [path, page] : ninfer::serve::dashboard_pages()) {
        std::printf("%.*s: %zu bytes\n", int(path.size()), path.data(), page.size());
        check(page.substr(0, 15) == "<!doctype html>" && contains(page, "</html>"),
              "every_page_stands_alone: a whole HTML document");
        // The shared style and script are inside, and no marker for them is left.
        check(contains(page, "--accent:") && contains(page, "function takeKey(") &&
                  !contains(page, "@include"),
              "every_page_stands_alone: ui.css and ui.js are put in");
        check(!contains(page, "http://"), "every_page_stands_alone: no http:// URL");
        check(!contains(page, "https://"), "every_page_stands_alone: no https:// URL");
        check(!contains(page, "//cdn"), "every_page_stands_alone: no protocol-relative CDN URL");
        for (const auto& other : ninfer::serve::dashboard_pages()) {
            check(contains(page, other.path), "every_page_stands_alone: links to every page");
        }
        page_writes_no_markup(page);
    }
}
void content_policy() {
    const std::string_view policy = ninfer::serve::dashboard_content_security_policy();
    check(contains(policy, "default-src 'none'"), "content_policy: default-src 'none'");
    check(contains(policy, "connect-src 'self'"), "content_policy: connect-src 'self'");
    check(contains(policy, "frame-ancestors 'none'"), "content_policy: frame-ancestors 'none'");
    check(contains(policy, "form-action 'none'"), "content_policy: form-action 'none'");
    check(!contains(policy, "http"), "content_policy: names no other origin");
    check(!contains(policy, "*"), "content_policy: no wildcard source");
}

void preview_is_shut_in() {
    const std::string_view page   = ninfer::serve::preview_page().html;
    const std::string_view policy = ninfer::serve::preview_content_security_policy();
    check(contains(page, "document.write(") && contains(page, "e.source !== chat"),
          "preview_is_shut_in: runs code from the page around it only");
    check(policy.starts_with("sandbox allow-scripts allow-forms;"),
          "preview_is_shut_in: sandboxed, with scripts and form events only");
    check(!contains(policy, "allow-same-origin"), "preview_is_shut_in: an origin of its own");
    check(contains(policy, "default-src 'none'"), "preview_is_shut_in: default-src 'none'");
    check(contains(policy, "form-action 'none'"), "preview_is_shut_in: form-action 'none'");
    check(contains(policy, "frame-ancestors 'self'"), "preview_is_shut_in: framed by Chat only");
    check(policy.find("'self'") == policy.rfind("'self'"),
          "preview_is_shut_in: nothing else may use the server");
    check(!contains(policy, "http") && !contains(policy, "*"),
          "preview_is_shut_in: names no address");
    check(contains(ninfer::serve::dashboard_content_security_policy(), "frame-src 'self';"),
          "preview_is_shut_in: a frame cannot leave for another address");
    for (const auto& other : ninfer::serve::dashboard_pages()) {
        check(other.path != ninfer::serve::preview_page().path,
              "preview_is_shut_in: not served with the other pages' policy");
    }
}

void keyless_route() {
    using ninfer::serve::is_dashboard_request;
    check(is_dashboard_request("GET", "/dashboard"), "keyless_route: GET /dashboard");
    check(is_dashboard_request("HEAD", "/dashboard"), "keyless_route: HEAD /dashboard");
    check(is_dashboard_request("GET", "/dashboard/history"),
          "keyless_route: GET /dashboard/history");
    check(is_dashboard_request("GET", "/chat"), "keyless_route: GET /chat");
    check(is_dashboard_request("GET", "/chat/preview"), "keyless_route: GET /chat/preview");
    check(!is_dashboard_request("GET", "/v1/history"), "keyless_route: not the history itself");
    check(!is_dashboard_request("POST", "/dashboard"), "keyless_route: not POST /dashboard");
    check(!is_dashboard_request("DELETE", "/dashboard"), "keyless_route: not DELETE /dashboard");
    check(!is_dashboard_request("get", "/dashboard"), "keyless_route: methods are case-sensitive");
    check(!is_dashboard_request("GET", "/dashboard/"), "keyless_route: not /dashboard/");
    check(!is_dashboard_request("GET", "/dashboardx"), "keyless_route: not /dashboardx");
    check(!is_dashboard_request("GET", "/dashboard/../metrics"),
          "keyless_route: not a path below it");
    check(!is_dashboard_request("GET", "/Dashboard"), "keyless_route: paths are case-sensitive");
    check(!is_dashboard_request("GET", "/metrics"), "keyless_route: not /metrics");
    check(!is_dashboard_request("GET", "/slots"), "keyless_route: not /slots");
    check(!is_dashboard_request("GET", ""), "keyless_route: not an empty path");
}

} // namespace

int main() {
    page_embedded();
    every_page_stands_alone();
    content_policy();
    preview_is_shut_in();
    keyless_route();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("dashboard page checks passed");
    return 0;
}
