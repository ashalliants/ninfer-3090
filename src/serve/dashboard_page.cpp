#include "serve/dashboard_page.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace ninfer::embedded {
// Generated from dashboard/*.html by cmake/EmbedFile.cmake.
extern const unsigned char dashboard_html[];
extern const std::size_t dashboard_html_size;
extern const unsigned char chat_html[];
extern const std::size_t chat_html_size;
extern const unsigned char history_html[];
extern const std::size_t history_html_size;
} // namespace ninfer::embedded

namespace ninfer::serve {

std::span<const DashboardPage> dashboard_pages() noexcept {
    const auto text = [](const unsigned char* bytes, std::size_t size) {
        return std::string_view(reinterpret_cast<const char*>(bytes), size);
    };
    namespace html = ninfer::embedded;
    static const std::array<DashboardPage, 3> pages{
        {{"/dashboard", text(html::dashboard_html, html::dashboard_html_size)},
         {"/chat", text(html::chat_html, html::chat_html_size)},
         {"/dashboard/history", text(html::history_html, html::history_html_size)}}};
    return pages;
}

std::string_view dashboard_content_security_policy() noexcept {
    // 'unsafe-inline' rather than hashes or nonces: the pages are fixed at build time and
    // their scripts never turn server data into markup (they write text nodes and draw, and
    // test_dashboard_page checks that they use no HTML sink), so there is nothing injected for a
    // hash to keep out, while a hash would have to be recomputed by hand on every edit of the
    // page. Everything a hash would still guard against (loading script or style from elsewhere,
    // sending data elsewhere, framing) is denied below.
    return "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
           "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
           "frame-ancestors 'none'";
}

bool is_dashboard_request(std::string_view method, std::string_view path) noexcept {
    return (method == "GET" || method == "HEAD") &&
           std::ranges::any_of(dashboard_pages(),
                               [path](const DashboardPage& page) { return page.path == path; });
}

} // namespace ninfer::serve
