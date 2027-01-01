#pragma once

// The browser pages the server holds: GET /dashboard (live), GET /chat and GET /dashboard/history.
// Each is one HTML file from src/serve/dashboard/ with the shared ui.css and ui.js put inside it at
// build time (inline script and style, nothing fetched from elsewhere). They read the server's own
// endpoints and draw what they say.

#include <span>
#include <string_view>

namespace ninfer::serve {

struct DashboardPage {
    std::string_view path;
    std::string_view html;
};

[[nodiscard]] std::span<const DashboardPage> dashboard_pages() noexcept;

// The Content-Security-Policy the pages are served with. Everything is denied but the page's own
// inline script and style, fetches to and frames of its own origin, and data: images (the favicon).
[[nodiscard]] std::string_view dashboard_content_security_policy() noexcept;

// The empty page in which Chat runs HTML a model wrote, and the policy that shuts it in: an origin
// of its own and no network. It must only ever be served with that policy.
[[nodiscard]] DashboardPage preview_page() noexcept;
[[nodiscard]] std::string_view preview_content_security_policy() noexcept;

// GET or HEAD of one of the pages, the preview included. They hold no data, so they are served
// without the API key (and while the model loads); their scripts send the key the user types with
// every request they make. The request checks still apply as to every route (on a keyless server,
// Host and Origin).
[[nodiscard]] bool is_dashboard_request(std::string_view method, std::string_view path) noexcept;

} // namespace ninfer::serve
