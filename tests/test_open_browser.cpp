// The address --open-chat opens.

#include "serve/open_browser.h"

#include <iostream>
#include <string>
#include <string_view>

int main() {
    using ninfer::serve::local_chat_url;
    int failures     = 0;
    const auto check = [&](std::string_view host, std::string_view expected) {
        const std::string url = local_chat_url(host, 8080);
        if (url == expected) { return; }
        std::cerr << "host '" << host << "': got " << url << ", expected " << expected << '\n';
        ++failures;
    };
    check("127.0.0.1", "http://127.0.0.1:8080/chat");
    check("localhost", "http://localhost:8080/chat");
    check("192.168.1.20", "http://192.168.1.20:8080/chat");
    // Every address: reached on loopback.
    check("0.0.0.0", "http://127.0.0.1:8080/chat");
    check("::", "http://127.0.0.1:8080/chat");
    check("[::]", "http://127.0.0.1:8080/chat");
    check("", "http://127.0.0.1:8080/chat");
    // IPv6 needs brackets in a URL.
    check("::1", "http://[::1]:8080/chat");
    check("[::1]", "http://[::1]:8080/chat");
    if (failures == 0) { std::cout << "open_browser: ok\n"; }
    return failures == 0 ? 0 : 1;
}
