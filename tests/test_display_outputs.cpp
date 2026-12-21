// Counting a display adapter's outputs (core/display_outputs.h; CPU only, header only): the count
// ends at DXGI's end-of-list code, and at any other failure with the outputs unknown. Session 0
// fails every index the same way, which once kept startup in the loop forever (issue #803).
#include "core/display_outputs.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::int32_t kOk                    = 0;
constexpr std::int32_t kNotFound              = static_cast<std::int32_t>(0x887A0002U);
constexpr std::int32_t kNotCurrentlyAvailable = static_cast<std::int32_t>(0x887A0022U);
constexpr std::int32_t kDeviceRemoved         = static_cast<std::int32_t>(0x887A0005U);

int failures = 0;

// Enumerates `statuses`, repeating the last one for every later index as DXGI does. An enumeration
// that keeps asking would never return, so it is stopped and reported instead.
void check(const std::vector<std::int32_t>& statuses, int expected, const char* message) {
    std::uint32_t calls = 0;
    try {
        const int outputs = ninfer::count_display_outputs([&](std::uint32_t i) {
            if (++calls > 100) { throw std::runtime_error("the enumeration does not end"); }
            return i < statuses.size() ? statuses[i] : statuses.back();
        });
        if (outputs == expected) { return; }
        std::fprintf(stderr, "FAIL: %s: %d outputs, expected %d\n", message, outputs, expected);
    } catch (const std::runtime_error& error) {
        std::fprintf(stderr, "FAIL: %s: %s\n", message, error.what());
    }
    ++failures;
}

} // namespace

int main() {
    check({kNotFound}, 0, "no output attached");
    check({kOk, kNotFound}, 1, "one output");
    check({kOk, kOk, kOk, kNotFound}, 3, "three outputs");
    check({kNotCurrentlyAvailable}, -1, "Session 0: every index unavailable");
    check({kOk, kDeviceRemoved}, -1, "a failure part way leaves the count unknown");
    if (failures == 0) { std::printf("display outputs: ok\n"); }
    return failures == 0 ? 0 : 1;
}
