#include "serve/open_browser.h"

#include <cstdlib>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// After windows.h, which it needs.
#include <shellapi.h>
#else
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>

extern char** environ;
#endif

namespace ninfer::serve {
namespace {

bool environment_has(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0';
}

bool over_ssh() { return environment_has("SSH_CONNECTION") || environment_has("SSH_TTY"); }

} // namespace

std::string local_chat_url(std::string_view host, int port) {
    std::string name(host);
    if (name.size() > 2 && name.front() == '[' && name.back() == ']') {
        name = name.substr(1, name.size() - 2);
    }
    if (name.empty() || name == "0.0.0.0" || name == "::") { name = "127.0.0.1"; }
    if (name.find(':') != std::string::npos) { name = "[" + name + "]"; }
    return "http://" + name + ":" + std::to_string(port) + "/chat";
}

#ifdef _WIN32

bool started_at_a_screen() {
    DWORD mode    = 0;
    DWORD session = 0;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode) != 0 &&
           ProcessIdToSessionId(GetCurrentProcessId(), &session) != 0 &&
           session != 0 && // services and SSH logins
           !over_ssh();
}

bool open_in_browser(const std::string& url) {
    // Above 32 is how ShellExecute reports success.
    return reinterpret_cast<INT_PTR>(
               ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL)) > 32;
}

#else

bool started_at_a_screen() {
    return ::isatty(STDIN_FILENO) == 1 &&
           (environment_has("DISPLAY") || environment_has("WAYLAND_DISPLAY")) && !over_ssh();
}

bool open_in_browser(const std::string& url) {
    // The browser may live as long as this child does, so it gets a session of its own (Ctrl+C here
    // must not close it), no terminal, and none of the server's sockets.
    posix_spawn_file_actions_t files;
    posix_spawnattr_t attributes;
    if (::posix_spawn_file_actions_init(&files) != 0) { return false; }
    if (::posix_spawnattr_init(&attributes) != 0) {
        ::posix_spawn_file_actions_destroy(&files);
        return false;
    }
    sigset_t defaults;
    ::sigemptyset(&defaults);
    for (const int signal : {SIGINT, SIGTERM, SIGPIPE}) { ::sigaddset(&defaults, signal); }
    const bool prepared =
        ::posix_spawn_file_actions_addopen(&files, STDIN_FILENO, "/dev/null", O_RDONLY, 0) == 0 &&
        ::posix_spawn_file_actions_addopen(&files, STDOUT_FILENO, "/dev/null", O_WRONLY, 0) == 0 &&
        ::posix_spawn_file_actions_addopen(&files, STDERR_FILENO, "/dev/null", O_WRONLY, 0) == 0 &&
#if defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 34)
        ::posix_spawn_file_actions_addclosefrom_np(&files, STDERR_FILENO + 1) == 0 &&
#endif
#endif
        ::posix_spawnattr_setsigdefault(&attributes, &defaults) == 0 &&
        ::posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGDEF) == 0;
    std::string command = "xdg-open";
    std::string address = url;
    char* const words[] = {command.data(), address.data(), nullptr};
    pid_t child         = 0;
    const bool started =
        prepared && ::posix_spawnp(&child, command.c_str(), &files, &attributes, words, environ) == 0;
    ::posix_spawnattr_destroy(&attributes);
    ::posix_spawn_file_actions_destroy(&files);
    if (started) {
        // Collect it whenever it ends, so it does not stay behind as a zombie.
        try {
            std::thread([child] { ::waitpid(child, nullptr, 0); }).detach();
        } catch (const std::system_error&) {}
    }
    return started;
}

#endif

} // namespace ninfer::serve
