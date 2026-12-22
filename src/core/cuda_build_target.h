#pragma once
// Which cards a build's kernels can run on, as plain host code so both answers are testable without a GPU.
//
// A build compiles its kernels for one compute capability (CMAKE_CUDA_ARCHITECTURES). Started on a card that
// cannot run them, the first kernel launch would fail inside CUDA ("no kernel image is available") after the
// weights have loaded, so DeviceContext asks here first and fails with what to install instead.

#include <optional>
#include <string>
#include <string_view>

namespace ninfer {

// A compute capability as CUDA reports it: major * 10 + minor (Tesla V100 70, RTX 3090 86).
struct CudaBuildTarget {
    int compute_capability = 0;
    bool ptx               = false; // PTX is embedded, which the driver compiles for a newer card
};

// Whether kernels built for `build` run on a card of `device_capability`: its machine code on the same major
// version at the same or a later minor one, its PTX on anything newer.
[[nodiscard]] constexpr bool cuda_build_runs_on(CudaBuildTarget build, int device_capability) noexcept {
    const bool newer_or_same = device_capability >= build.compute_capability;
    return newer_or_same && (build.ptx || device_capability / 10 == build.compute_capability / 10);
}

// The startup error for a card this build cannot run on, or nullopt when it can.
[[nodiscard]] std::optional<std::string> cuda_build_mismatch(CudaBuildTarget build, int device,
                                                             std::string_view device_name,
                                                             int device_capability);

} // namespace ninfer
