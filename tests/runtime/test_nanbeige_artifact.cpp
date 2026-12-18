// Written for NInfer-3090.
//
// The Nanbeige artifact check (runtime/engine/nanbeige_instance.cpp): the route returns false for
// anything that is not a Nanbeige artifact — unreadable paths and non-Nanbeige files alike. The
// positive case needs a real Nanbeige artifact fixture (none exists yet), so only the negative
// paths are tested here.

#include "runtime/engine/nanbeige_instance.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

using namespace ninfer::runtime;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

void artifact_check() {
    // A path that does not exist: the Reader throws, the route returns false.
    check(!artifact_is_nanbeige(std::filesystem::path("/does/not/exist/model.ninfer")), "an unreadable path is not Nanbeige");
    check(!artifact_is_nanbeige(std::filesystem::path("no-such-model.ninfer")), "a relative path that does not exist is not Nanbeige");
    // A plain file that is not an artifact: the route returns false.
    const std::filesystem::path text = std::filesystem::temp_directory_path() / "nanbeige_artifact_test.txt";
    {
        std::ofstream file(text);
        file << "not a nanbeige artifact\n";
    }
    check(!artifact_is_nanbeige(text), "a non-artifact file is not Nanbeige");
    std::error_code ec;
    std::filesystem::remove(text, ec);
}

} // namespace

int main() {
    artifact_check();
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
