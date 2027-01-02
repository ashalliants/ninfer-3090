// KV transform files and their resolution (execution/kv_transform.h), CPU only.
#include "models/qwen3_5/execution/kv_transform.h"
#include "models/qwen3_5/execution/value_centring.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs        = std::filesystem;
namespace execution = ninfer::models::qwen3_5::execution;
using ninfer::KvCacheStorage;

constexpr std::size_t kMatrixBytes = 1 * 4 * 2 * 256 * 256 * 2;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// The message of the std::invalid_argument `call` throws, or empty.
std::string refusal(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::invalid_argument& error) { return error.what(); }
    return {};
}

// One layer of two KV heads; the first matrix value is 1 and the last offset 2.
std::vector<unsigned char> sample() {
    std::vector<unsigned char> bytes(32 + kMatrixBytes + 1 * 4 * 2 * 256 * 4);
    std::memcpy(bytes.data(), "NKVBASE1", 8);
    const std::uint32_t shape[4] = {1, 2, 256, 0};
    const std::uint64_t tokens   = 77;
    const std::uint16_t one      = 0x3f80;
    const float two              = 2.0F;
    std::memcpy(bytes.data() + 8, shape, sizeof(shape));
    std::memcpy(bytes.data() + 24, &tokens, sizeof(tokens));
    std::memcpy(bytes.data() + 32, &one, sizeof(one));
    std::memcpy(bytes.data() + bytes.size() - 4, &two, sizeof(two));
    return bytes;
}

int files() {
    int failures    = 0;
    const auto good = sample();
    const auto file = execution::parse_kv_transform(good, "sample");
    failures += check(file.layers == 1 && file.kv_heads == 2 && file.tokens == 77 && file.source == "sample" &&
                          file.matrices.front() == 0x3f80 && file.offsets.back() == 2.0F,
                      "the file was not read as written");
    auto changed = good;
    changed[32]  = 1;
    failures += check(execution::parse_kv_transform(changed, "b").digest != file.digest, "two files share a digest");
    const auto refused = [&](const char* what, const std::function<void(std::vector<unsigned char>&)>& edit) {
        auto bytes = good;
        edit(bytes);
        failures += check(!refusal([&] { (void)execution::parse_kv_transform(bytes, "bad"); }).empty(),
                          std::string("accepted ") + what);
    };
    refused("a bad magic", [](auto& b) { b[0] = 'X'; });
    refused("a truncated file", [](auto& b) { b.pop_back(); });
    refused("trailing bytes", [](auto& b) { b.push_back(0); });
    refused("a header alone", [](auto& b) { b.resize(16); });
    refused("zero layers", [](auto& b) { b[8] = 0; });
    refused("more layers than the file holds", [](auto& b) { b[9] = 2; });
    refused("another head width", [](auto& b) { b[16] = 128; });
    refused("unknown flags", [](auto& b) { b[20] = 1; });
    refused("an infinite matrix value", [](auto& b) { b[32] = 0x80, b[33] = 0x7f; });
    refused("a NaN offset", [](auto& b) {
        const float bad = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(b.data() + 32 + kMatrixBytes, &bad, sizeof(bad));
    });
    return failures;
}

// Every refusal below comes before the device is touched.
int resolution() {
    int failures = 0;
    const fs::path path =
        fs::temp_directory_path() /
        ("ninfer_kv_transform_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto bytes = sample();
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    failures += check(execution::is_kv_transform_file(path), "the file is not recognised");
    failures += check(!execution::is_kv_transform_file(path.string() + ".missing"), "a missing file is recognised");

    ninfer::models::qwen3_5::TextConfig text;
    text.full_attention_layers = 1;
    text.attention = ninfer::models::qwen3_5::AttentionConfig{
        .num_attention_heads = 4, .num_key_value_heads = 2, .head_dim = 256};
    execution::ValueCentringRequest request;
    request.means      = path.string();
    const auto resolve = [&](KvCacheStorage storage, std::uint32_t layers, bool several) {
        request.layer_storage.assign(layers, storage);
        request.several_devices    = several;
        text.full_attention_layers = layers;
        return refusal([&] { (void)execution::setup_value_centring(request, "any", text); });
    };
    constexpr auto kRk4v4 = KvCacheStorage::RotatedLloyd4KeyInt4Value;
    failures += check(resolve(KvCacheStorage::Int8Group64, 1, false).find("--kv-dtype rk4v4") != std::string::npos,
                      "an int8 cache did not say which format the file needs");
    failures += check(resolve(KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, 1, false).find("--kv-dtype rk4v4") !=
                          std::string::npos,
                      "an rk8v4 cache was accepted");
    failures += check(resolve(kRk4v4, 2, false).find("is for 1 attention layers") != std::string::npos,
                      "a file of another geometry was accepted");
    failures += check(!resolve(kRk4v4, 1, true).empty(), "a transform was accepted on several devices");
    std::error_code ignored;
    fs::remove(path, ignored);
    return failures;
}

} // namespace

int main() {
    const int failures = files() + resolution();
    if (failures == 0) { std::cout << "KV transform: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
