#include "core/cuda_build_target.h"

namespace ninfer {
namespace {

std::string capability_text(int capability) {
    return std::to_string(capability / 10) + "." + std::to_string(capability % 10);
}

// How to get a build for `capability`. The supported targets are CMakeLists.txt's.
std::string remedy(int capability) {
    switch (capability) {
    case 70:
        return "Use the Tesla V100 build (ninfer-v100-linux-x64), or build from source with scripts/v100_build.sh.";
    case 86:
    case 89:
        return "Use the RTX 3090 build, or build from source with -DCMAKE_CUDA_ARCHITECTURES=" +
               std::to_string(capability) + ".";
    case 80: return "Build from source with -DCMAKE_CUDA_ARCHITECTURES=80.";
    default:
        return "NInfer has no build for this card: it supports compute capability 7.0, 8.0, 8.6 and 8.9. "
               "Choose another GPU with --device.";
    }
}

} // namespace

std::optional<std::string> cuda_build_mismatch(CudaBuildTarget build, int device,
                                               std::string_view device_name, int device_capability) {
    if (cuda_build_runs_on(build, device_capability)) { return std::nullopt; }
    return "this NInfer build does not run on CUDA device " + std::to_string(device) + " (" +
           std::string(device_name) + "): it is built for compute capability " +
           capability_text(build.compute_capability) + " and this card is " +
           capability_text(device_capability) + ". " + remedy(device_capability);
}

} // namespace ninfer
