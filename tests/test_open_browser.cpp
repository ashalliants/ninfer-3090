// --open-chat: the address it opens, when it opens one, and on Linux what the browser is started with
// (a stand-in xdg-open). The Windows launch itself is not run: it would open a real browser.

#include "serve/open_browser.h"

#include <iostream>
#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unistd.h>
#endif

namespace {

int failures = 0;

void check(bool ok, std::string_view what) {
    if (ok) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

void address_cases() {
    const auto expect = [](std::string_view host, std::string_view expected) {
        const std::string url = ninfer::serve::local_chat_url(host, 8080);
        check(url == expected, "host '" + std::string(host) + "' gave " + url);
    };
    expect("127.0.0.1", "http://127.0.0.1:8080/chat");
    expect("localhost", "http://localhost:8080/chat");
    expect("192.168.1.20", "http://192.168.1.20:8080/chat");
    // Every address: reached on loopback.
    expect("0.0.0.0", "http://127.0.0.1:8080/chat");
    expect("::", "http://127.0.0.1:8080/chat");
    expect("[::]", "http://127.0.0.1:8080/chat");
    expect("", "http://127.0.0.1:8080/chat");
    // IPv6 needs brackets in a URL.
    expect("::1", "http://[::1]:8080/chat");
    expect("[::1]", "http://[::1]:8080/chat");
}

#ifdef _WIN32

void platform_cases() {
    // Input from a file, as under a service or a pipe, whatever started this test.
    const HANDLE before = GetStdHandle(STD_INPUT_HANDLE);
    const HANDLE nothing =
        CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    SetStdHandle(STD_INPUT_HANDLE, nothing);
    check(!ninfer::serve::started_at_a_screen(), "input that is not a console counted as a person");
    SetStdHandle(STD_INPUT_HANDLE, before);
    CloseHandle(nothing);
}

#else

void screen_cases() {
    using ninfer::serve::started_at_a_screen;
    for (const char* name : {"DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY"}) {
        ::unsetenv(name);
    }
    const int nothing = ::open("/dev/null", O_RDONLY);
    ::dup2(nothing, STDIN_FILENO);
    ::close(nothing);
    ::setenv("DISPLAY", ":0", 1);
    check(!started_at_a_screen(), "a display without a terminal (a service) counted as a person");

    const int terminal = ::posix_openpt(O_RDWR | O_NOCTTY);
    check(terminal >= 0 && ::grantpt(terminal) == 0 && ::unlockpt(terminal) == 0,
          "no pseudo-terminal to test with");
    const int user_side = ::open(::ptsname(terminal), O_RDWR | O_NOCTTY);
    ::dup2(user_side, STDIN_FILENO);
    check(started_at_a_screen(), "a terminal and an X display were refused");
    ::setenv("SSH_CONNECTION", "10.0.0.2 50000 10.0.0.1 22", 1);
    check(!started_at_a_screen(), "SSH with a forwarded display counted as at the screen");
    ::unsetenv("SSH_CONNECTION");
    ::unsetenv("DISPLAY");
    check(!started_at_a_screen(), "a terminal without a display counted as at a screen");
    ::setenv("WAYLAND_DISPLAY", "wayland-0", 1);
    check(started_at_a_screen(), "a terminal and a Wayland display were refused");
    ::close(user_side);
    ::close(terminal);
}

void browser_cases() {
    namespace fs        = std::filesystem;
    std::string folder = (fs::temp_directory_path() / "ninfer-open-browser-XXXXXX").string();
    if (::mkdtemp(folder.data()) == nullptr) {
        check(false, "no temporary folder");
        return;
    }
    const fs::path dir(folder);
    const fs::path script = dir / "xdg-open";
    const fs::path result = dir / "result";
    const char* before    = std::getenv("PATH");
    const std::string path = before == nullptr ? "/usr/bin:/bin" : before;

    ::setenv("PATH", folder.c_str(), 1);
    check(!ninfer::serve::open_in_browser("http://127.0.0.1:8080/chat"),
          "a missing xdg-open was not reported");

    // Writes its arguments, whether it can see descriptor 50, and its session; renamed once complete.
    std::ofstream(script) << "#!/bin/sh\n{ echo \"$# $1\"\n"
                             "if [ -e /proc/$$/fd/50 ]; then echo leaked; else echo clean; fi\n"
                             "cut -d ' ' -f 6 /proc/$$/stat; } > '"
                          << folder << "/part'\nmv '" << folder << "/part' '" << folder
                          << "/result'\n";
    fs::permissions(script, fs::perms::owner_all);
    ::setenv("PATH", (folder + ":" + path).c_str(), 1);
    ::dup2(STDERR_FILENO, 50); // stands for the server's socket
    check(ninfer::serve::open_in_browser("http://127.0.0.1:8080/chat"), "xdg-open was not started");
    for (int i = 0; i < 1000 && !fs::exists(result); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::ifstream file(result);
    std::string arguments;
    std::string descriptor;
    std::string session;
    std::getline(file, arguments);
    std::getline(file, descriptor);
    std::getline(file, session);
    check(arguments == "1 http://127.0.0.1:8080/chat", "xdg-open was given: " + arguments);
#if defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 34)
    check(descriptor == "clean", "the browser can see the server's descriptors: " + descriptor);
#endif
#endif
    check(!session.empty() && session != std::to_string(::getsid(0)),
          "the browser shares the server's session, so Ctrl+C would close it");
    ::close(50);
    file.close();
    fs::remove_all(dir);
}

void platform_cases() {
    screen_cases();
    browser_cases();
}

#endif

} // namespace

int main() {
    address_cases();
    platform_cases();
    if (failures == 0) { std::cout << "open_browser: ok\n"; }
    return failures == 0 ? 0 : 1;
}
