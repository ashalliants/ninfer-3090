#pragma once

#include <string>
#include <string_view>

namespace ninfer::serve {

// The chat page's address as a browser on this machine reaches it: a server bound to every address
// (0.0.0.0, ::) is reached on loopback.
[[nodiscard]] std::string local_chat_url(std::string_view host, int port);

// True when a person started this process from a terminal on a machine whose screen they are at: not
// a service, a container, a pipe or an SSH session.
[[nodiscard]] bool started_at_a_screen();

// Hands `url` to the user's default browser and returns without waiting for it. False when it could
// not be started. The URL can be seen by other users of the machine, so it must not carry a key.
bool open_in_browser(const std::string& url);

} // namespace ninfer::serve
