// KV value means files and their resolution (execution/value_centring.h), CPU only: the file
// round trip, every refusal of a malformed file, the bundled means' geometry, and which requests
// resolve to no centring without touching the device.
#include "models/qwen3_5/execution/value_centring.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs        = std::filesystem;
namespace execution = ninfer::models::qwen3_5::execution;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

template <class Call>
bool refuses(Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

struct TempDir {
    fs::path path;
    TempDir()
        : path(fs::temp_directory_path() /
               ("ninfer_value_means_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    TempDir(const TempDir&)            = delete;
    TempDir& operator=(const TempDir&) = delete;
};

execution::ValueMeans sample() {
    execution::ValueMeans means;
    means.layers   = 2;
    means.kv_heads = 2;
    means.head_dim = 4;
    means.tokens   = 12345;
    for (int i = 0; i < 16; ++i) { means.values.push_back(0.25F * static_cast<float>(i) - 1.0F); }
    return means;
}

std::vector<unsigned char> bytes_of(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

ninfer::models::qwen3_5::TextConfig text_config() {
    ninfer::models::qwen3_5::TextConfig text;
    text.full_attention_layers = 16;
    text.attention             = ninfer::models::qwen3_5::AttentionConfig{
                    .num_attention_heads = 24, .num_key_value_heads = 4, .head_dim = 256};
    return text;
}

int file_round_trip(const TempDir& dir) {
    int failures             = 0;
    const fs::path path      = dir.path / "sample.kvmeans";
    const auto written       = sample();
    execution::write_value_means(path, written);
    failures += check(!fs::exists(dir.path / "sample.kvmeans.tmp"), "a temporary file remained");
    const auto read = execution::read_value_means(path);
    failures += check(read.layers == 2 && read.kv_heads == 2 && read.head_dim == 4 &&
                          read.tokens == 12345 && read.values == written.values,
                      "the means file did not round-trip");
    failures += check(read.source == path.string(), "the means source is not the path");
    failures += check(read.digest() == written.digest(), "equal means gave different digests");
    // The capture rewrites its file after every window: a write over an existing file replaces it whole.
    auto second      = written;
    second.tokens    = 99;
    second.values[0] = 42.0F;
    execution::write_value_means(path, second);
    const auto replaced = execution::read_value_means(path);
    failures += check(replaced.tokens == 99 && replaced.values == second.values,
                      "a second write did not replace the existing means file");
    failures += check(!fs::exists(dir.path / "sample.kvmeans.tmp"),
                      "a temporary file remained after a replace");
    auto moved = written;
    moved.values[3] += 1.0F;
    failures += check(moved.digest() != written.digest(), "different means shared a digest");
    return failures;
}

int malformed_files(const TempDir& dir) {
    int failures = 0;
    const fs::path path = dir.path / "good.kvmeans";
    execution::write_value_means(path, sample());
    const std::vector<unsigned char> good = bytes_of(path);
    const auto refused = [&](std::vector<unsigned char> bytes, const char* what) {
        failures += check(refuses([&] { (void)execution::parse_value_means(bytes, "test"); }),
                          std::string("accepted ") + what);
    };
    {
        auto bytes = good;
        bytes[0]   = 'X';
        refused(bytes, "a bad magic");
    }
    {
        auto bytes = good;
        bytes.pop_back();
        refused(bytes, "a truncated file");
    }
    {
        auto bytes = good;
        bytes.push_back(0);
        refused(bytes, "trailing bytes");
    }
    {
        auto bytes = good;
        bytes[20]  = 1;
        refused(bytes, "unknown header flags");
    }
    {
        auto bytes = good;
        bytes[8]   = 0;
        refused(bytes, "zero layers");
    }
    {
        auto bytes        = good;
        const float bad   = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(bytes.data() + 32, &bad, sizeof(bad));
        refused(bytes, "a NaN mean");
    }
    failures += check(refuses([&] { (void)execution::read_value_means(dir.path / "missing"); }),
                      "a missing file was accepted");
    return failures;
}

int bundled() {
    int failures     = 0;
    const auto means = execution::bundled_value_means("qwen3.8-27b");
    failures += check(means.has_value(), "no bundled means for qwen3.8-27b");
    if (means) {
        failures += check(means->layers == 16 && means->kv_heads == 4 && means->head_dim == 256,
                          "the bundled qwen3.8-27b means have the wrong geometry");
        failures += check(means->tokens > 0, "the bundled means count no tokens");
        failures += check(means->source == "bundled qwen3.8-27b", "the bundled source is unnamed");
    }
    const auto moe = execution::bundled_value_means("qwen3.6-35b-a3b");
    failures += check(moe && moe->layers == 10 && moe->kv_heads == 2 && moe->head_dim == 256,
                      "the bundled qwen3.6-35b-a3b means are missing or of the wrong geometry");
    failures += check(!execution::bundled_value_means("qwen3.6-27b").has_value(),
                      "a model without calibrated means found some");
    return failures;
}

int resolution(const TempDir& dir) {
    int failures = 0;
    const auto text = text_config();
    execution::ValueCentringRequest request;
    request.layer_storage.assign(16, ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value);

    request.means = "off";
    auto setup    = execution::setup_value_centring(request, "qwen3.8-27b", text);
    failures += check(!setup.centring && !setup.capture, "off resolved to something");

    request.means = "auto";
    setup         = execution::setup_value_centring(request, "unknown-model", text);
    failures += check(!setup.centring, "auto centred a model without bundled means");

    request.several_devices = true;
    setup = execution::setup_value_centring(request, "qwen3.8-27b", text);
    failures += check(!setup.centring, "auto centred a model on several devices");
    request.means = (dir.path / "any.kvmeans").string();
    failures += check(refuses([&] {
                          (void)execution::setup_value_centring(request, "qwen3.8-27b", text);
                      }),
                      "an explicit means file was accepted on several devices");
    request.several_devices = false;

    request.capture = (dir.path / "capture.kvmeans").string();
    failures += check(refuses([&] {
                          (void)execution::setup_value_centring(request, "qwen3.8-27b", text);
                      }),
                      "a capture beside a means file was accepted");
    request.means = "auto";
    setup         = execution::setup_value_centring(request, "qwen3.8-27b", text);
    failures += check(setup.capture && !setup.centring, "a capture did not resolve uncentred");

    failures += check(execution::centres_values(ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value) &&
                          execution::centres_values(
                              ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64) &&
                          !execution::centres_values(ninfer::KvCacheStorage::Int8Group64) &&
                          !execution::centres_values(ninfer::KvCacheStorage::BFloat16) &&
                          !execution::centres_values(ninfer::KvCacheStorage::Nvfp4Group16),
                      "the centred storages are not exactly rk8v4 and rk4v4");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    try {
        const TempDir dir;
        failures += file_round_trip(dir);
        failures += malformed_files(dir);
        failures += bundled();
        failures += resolution(dir);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "value centring: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
