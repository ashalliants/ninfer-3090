#pragma once

// Written for NInfer-3090. The pattern follows dsv4_instance.h.
//
// The Nanbeige model instance behind the public Engine. The artifact check is wired here now; the
// instance, forward and Program (the later steps of the nanbeige port) are added as the nanbeige
// Program exists.

#include <filesystem>

namespace ninfer::runtime {

// True when the artifact's text component is Nanbeige. False for anything unreadable
// (the other constructions then report it).
[[nodiscard]] bool artifact_is_nanbeige(const std::filesystem::path& artifact) noexcept;

} // namespace ninfer::runtime
