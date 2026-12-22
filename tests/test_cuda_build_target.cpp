// Which cards each build runs on, and what the startup error tells the user (core/cuda_build_target.h).
// CPU only: every build and card pair is passed in.
#include "core/cuda_build_target.h"

#include <iostream>
#include <string>
#include <string_view>

namespace {

int failures = 0;

void check(bool ok, std::string_view what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr ninfer::CudaBuildTarget kV100{70, false}; // V100 builds embed no PTX
constexpr ninfer::CudaBuildTarget k3090{86, true};

bool names(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

} // namespace

int main() {
    check(!ninfer::cuda_build_mismatch(kV100, 0, "Tesla V100-PCIE-32GB", 70), "V100 build on a V100");
    check(!ninfer::cuda_build_mismatch(k3090, 0, "NVIDIA GeForce RTX 3090", 86), "3090 build on a 3090");
    check(!ninfer::cuda_build_mismatch(k3090, 0, "NVIDIA GeForce RTX 4090", 89), "3090 build on a 4090");
    check(!ninfer::cuda_build_mismatch({80, false}, 0, "NVIDIA GeForce RTX 3090", 86),
          "machine code runs on a later minor version");
    check(!ninfer::cuda_build_mismatch(k3090, 0, "newer card", 120), "PTX covers a newer major version");
    check(ninfer::cuda_build_mismatch({86, false}, 0, "newer card", 120).has_value(),
          "machine code alone does not cover a newer major version");
    check(ninfer::cuda_build_mismatch(k3090, 0, "A100", 80).has_value(), "nothing runs on an older minor version");

    const auto on_v100 = ninfer::cuda_build_mismatch(k3090, 1, "Tesla V100-PCIE-32GB", 70);
    check(on_v100 && names(*on_v100, "CUDA device 1 (Tesla V100-PCIE-32GB)") && names(*on_v100, "8.6") &&
              names(*on_v100, "7.0") && names(*on_v100, "Tesla V100 build"),
          "3090 build on a V100 names the card and the V100 build");
    const auto on_3090 = ninfer::cuda_build_mismatch(kV100, 0, "NVIDIA GeForce RTX 3090", 86);
    check(on_3090 && names(*on_3090, "RTX 3090 build"), "V100 build on a 3090 names the 3090 build");
    const auto unsupported = ninfer::cuda_build_mismatch(k3090, 0, "GeForce GTX 1080", 61);
    check(unsupported && names(*unsupported, "no build for this card"), "a card with no build says so");

    if (failures != 0) { return 1; }
    std::cout << "cuda build target: OK\n";
    return 0;
}
