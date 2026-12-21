#pragma once

// Counts a display adapter's outputs from DXGI's one-index-at-a-time enumeration. It includes no
// Windows header, so the loop is tested on every platform; core/vram_budget.cpp supplies the calls.

#include <cstdint>

namespace ninfer {

// DXGI_ERROR_NOT_FOUND: the index is past the last output. core/vram_budget.cpp checks the value.
inline constexpr std::int32_t kDxgiNotFound = static_cast<std::int32_t>(0x887A0002U);

// `enum_output(i)` asks for output `i` and returns the call's HRESULT. The number of outputs, or -1
// (unknown) when the enumeration fails: in Session 0 (a service, OpenSSH, a scheduled task that
// runs while logged off) every index returns DXGI_ERROR_NOT_CURRENTLY_AVAILABLE, never NOT_FOUND,
// and that says nothing about whether a display is attached.
template <typename EnumOutput>
[[nodiscard]] int count_display_outputs(EnumOutput&& enum_output) {
    int outputs = 0;
    for (std::uint32_t i = 0;; ++i) {
        const std::int32_t status = enum_output(i);
        if (status == kDxgiNotFound) { return outputs; }
        if (status < 0) { return -1; }
        ++outputs;
    }
}

} // namespace ninfer
