#pragma once

// Reading a PEFT LoRA checkpoint (adapter_config.json + adapter_model.safetensors) as data: the
// plain-LoRA settings and the safetensors tensor table, with every tensor's values read on demand
// and folded into the adapter's digest. The models' own loaders (models/qwen3_5/load/lora.h,
// models/qwen4_exp/lora.h) decide which tensor names and shapes they accept.

#include <ninfer/types.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::peft {

// Throws std::invalid_argument("LoRA adapter 'NAME': ...").
class AdapterError {
public:
    explicit AdapterError(std::string name) : name_(std::move(name)) {}
    [[noreturn]] void fail(const std::string& message) const;
    void require(bool condition, const std::string& message) const {
        if (!condition) { fail(message); }
    }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }

private:
    std::string name_;
};

// FNV-1a over the bytes that define an adapter.
struct Digest {
    std::uint64_t value = 1469598103934665603ULL;
    void bytes(const void* data, std::size_t count) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < count; ++i) {
            value ^= p[i];
            value *= 1099511628211ULL;
        }
    }
    template <class T>
    void pod(const T& v) {
        bytes(&v, sizeof(T));
    }
    void text(std::string_view s) {
        pod(static_cast<std::uint64_t>(s.size()));
        bytes(s.data(), s.size());
    }
    // Never zero (zero means "no adapter" to the callers).
    [[nodiscard]] std::uint64_t nonzero() const noexcept { return value == 0 ? 1 : value; }
};

struct Settings {
    std::int32_t rank = 0;
    float alpha       = 0;
    float scale       = 0; // lora_alpha / r, or lora_alpha / sqrt(r) under use_rslora
};

struct TensorEntry {
    std::string dtype; // F32, BF16 or F16
    std::vector<std::uint64_t> shape;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

// The directory `path` names (the directory itself, or either of its two files).
[[nodiscard]] std::filesystem::path adapter_directory(const std::filesystem::path& path, const AdapterError& error);

// One safetensors file opened for reading: its tensor table (F32, BF16 and F16 only) and values.
class SafetensorsFile {
public:
    // `what` names the file in errors ("adapter_model.safetensors").
    SafetensorsFile(const std::filesystem::path& path, std::string what, const AdapterError& error);

    [[nodiscard]] const std::map<std::string, TensorEntry>& tensors() const noexcept { return tensors_; }
    // The values of `name` as FP32, each checked finite; its name, dtype, shape and raw bytes go
    // into `digest`.
    [[nodiscard]] std::vector<float> read(const std::string& name, Digest& digest) const;

private:
    const AdapterError& error_;
    std::string what_;
    mutable std::ifstream in_;
    std::uint64_t payload_offset_ = 0;
    std::map<std::string, TensorEntry> tensors_;
};

// A PEFT LoRA directory: its plain-LoRA settings (anything that changes the formula is refused) and
// its adapter_model.safetensors.
struct AdapterFiles {
    std::filesystem::path directory;
    Settings settings;
    SafetensorsFile weights;
};

// Reads `source`'s directory, adapter_config.json and the safetensors header. Throws naming the
// adapter: not a PEFT directory, not plain LoRA, unreadable or malformed files, no tensors.
// `allowed_target_parameters`: adapter_config.json may set target_parameters (PEFT's targets on
// raw parameters, such as a MoE's stacked experts) only when the caller has a route for them;
// otherwise it is refused like any other formula change.
[[nodiscard]] AdapterFiles open_adapter(const LoraSource& source, const AdapterError& error,
                                        bool allowed_target_parameters = false);

} // namespace ninfer::models::peft
