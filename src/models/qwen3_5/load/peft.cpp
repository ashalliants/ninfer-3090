#include "models/qwen3_5/load/peft.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::peft {
namespace {

using Json = nlohmann::json;

std::uint64_t element_bytes(const std::string& dtype) {
    if (dtype == "F32") { return 4; }
    if (dtype == "BF16" || dtype == "F16") { return 2; }
    return 0;
}

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    std::uint32_t exponent   = (h >> 10U) & 0x1fU;
    std::uint32_t mantissa   = h & 0x3ffU;
    std::uint32_t bits       = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x400U) == 0) {
                mantissa <<= 1U;
                --exponent;
            }
            bits = sign | (exponent << 23U) | ((mantissa & 0x3ffU) << 13U);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        bits = sign | ((exponent + 127 - 15) << 23U) | (mantissa << 13U);
    }
    return std::bit_cast<float>(bits);
}

Json read_json(const std::filesystem::path& path, const AdapterError& error) {
    std::ifstream in(path, std::ios::binary);
    error.require(static_cast<bool>(in), "cannot read " + path.string());
    try {
        return Json::parse(in);
    } catch (const Json::exception& parse_error) {
        error.fail(path.filename().string() + " is not JSON: " + parse_error.what());
    }
}

// A setting PEFT records that changes the adapter's formula is refused unless it holds its plain
// LoRA value.
void refuse_set(const Json& config, const char* key, const AdapterError& error, const char* why) {
    if (!config.contains(key)) { return; }
    const Json& value = config.at(key);
    const bool unset  = value.is_null() || (value.is_boolean() && !value.get<bool>()) ||
                       (value.is_object() && value.empty()) || (value.is_array() && value.empty()) ||
                       (value.is_string() && (value.get<std::string>().empty() ||
                                              value.get<std::string>() == "none"));
    error.require(unset, std::string("adapter_config.json sets ") + key + " (" + why +
                             "), which has no native route; only plain LoRA is supported");
}

Settings read_settings(const Json& config, const AdapterError& error, bool allowed_target_parameters) {
    error.require(config.is_object(), "adapter_config.json is not an object");
    error.require(config.contains("peft_type") && config.at("peft_type").is_string() &&
                      config.at("peft_type").get<std::string>() == "LORA",
                  "adapter_config.json peft_type is not LORA");
    if (config.contains("task_type") && config.at("task_type").is_string()) {
        error.require(config.at("task_type").get<std::string>() == "CAUSAL_LM",
                      "adapter_config.json task_type is not CAUSAL_LM");
    }
    refuse_set(config, "use_dora", error, "DoRA magnitude vectors");
    refuse_set(config, "rank_pattern", error, "per-module ranks");
    refuse_set(config, "alpha_pattern", error, "per-module alphas");
    refuse_set(config, "lora_bias", error, "a bias on lora_B");
    refuse_set(config, "bias", error, "trained base biases");
    refuse_set(config, "modules_to_save", error, "fully trained modules");
    refuse_set(config, "fan_in_fan_out", error, "transposed weights");
    refuse_set(config, "layer_replication", error, "replicated layers");
    refuse_set(config, "alora_invocation_tokens", error, "activated LoRA");
    refuse_set(config, "trainable_token_indices", error, "trained token embeddings");
    if (!allowed_target_parameters) { refuse_set(config, "target_parameters", error, "parameter targets"); }
    refuse_set(config, "use_qalora", error, "QA-LoRA pooling");
    refuse_set(config, "use_bdlora", error, "block-diagonal LoRA");
    error.require(config.contains("r") && config.at("r").is_number_integer(),
                  "adapter_config.json has no integer r");
    error.require(config.contains("lora_alpha") && config.at("lora_alpha").is_number(),
                  "adapter_config.json has no numeric lora_alpha");
    Settings out;
    const auto rank = config.at("r").get<std::int64_t>();
    error.require(rank >= 1 && rank <= 256, "r must be in [1, 256]");
    out.rank  = static_cast<std::int32_t>(rank);
    out.alpha = config.at("lora_alpha").get<float>();
    error.require(std::isfinite(out.alpha) && out.alpha != 0.0f, "lora_alpha must be finite and nonzero");
    const bool rslora = config.contains("use_rslora") && config.at("use_rslora").is_boolean() &&
                        config.at("use_rslora").get<bool>();
    out.scale = rslora ? static_cast<float>(out.alpha / std::sqrt(static_cast<double>(out.rank)))
                       : static_cast<float>(static_cast<double>(out.alpha) / out.rank);
    return out;
}

} // namespace

void AdapterError::fail(const std::string& message) const {
    throw std::invalid_argument("LoRA adapter '" + name_ + "': " + message);
}

std::filesystem::path adapter_directory(const std::filesystem::path& path, const AdapterError& error) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) { return path; }
    const auto file = path.filename();
    if (file == "adapter_config.json" || file == "adapter_model.safetensors") {
        return path.parent_path().empty() ? std::filesystem::path(".") : path.parent_path();
    }
    error.fail("'" + path.string() +
               "' is not a PEFT adapter directory (one holding adapter_config.json and "
               "adapter_model.safetensors)");
}

SafetensorsFile::SafetensorsFile(const std::filesystem::path& path, std::string what, const AdapterError& error)
    : error_(error), what_(std::move(what)) {
    std::error_code ec;
    const auto file_bytes = std::filesystem::file_size(path, ec);
    error.require(!ec, "cannot read " + path.string() +
                           (std::filesystem::exists(path.parent_path() / "adapter_model.bin")
                                ? " (a pickled adapter_model.bin is not supported; save it as safetensors)"
                                : ""));
    in_.open(path, std::ios::binary);
    error.require(static_cast<bool>(in_), "cannot read " + path.string());
    error.require(file_bytes >= 8, what_ + " is shorter than its header");
    std::uint8_t prefix[8];
    in_.read(reinterpret_cast<char*>(prefix), 8);
    std::uint64_t header_bytes = 0;
    for (int byte = 7; byte >= 0; --byte) { header_bytes = (header_bytes << 8U) | prefix[byte]; }
    error.require(header_bytes <= file_bytes - 8 && header_bytes <= (64ULL << 20U),
                  what_ + " header runs past the file");
    std::string text(static_cast<std::size_t>(header_bytes), '\0');
    in_.read(text.data(), static_cast<std::streamsize>(header_bytes));
    error.require(static_cast<bool>(in_), "cannot read the " + what_ + " header");
    payload_offset_             = 8 + header_bytes;
    const std::uint64_t payload = file_bytes - payload_offset_;
    Json header;
    try {
        header = Json::parse(text);
    } catch (const Json::exception& parse_error) {
        error.fail(what_ + " header is not JSON: " + parse_error.what());
    }
    error.require(header.is_object(), what_ + " header is not an object");
    for (const auto& [name, value] : header.items()) {
        if (name == "__metadata__") { continue; }
        error.require(value.is_object() && value.contains("dtype") && value.contains("shape") &&
                          value.contains("data_offsets") && value.at("dtype").is_string() &&
                          value.at("shape").is_array() && value.at("data_offsets").is_array(),
                      "tensor '" + name + "' has an incomplete safetensors entry");
        TensorEntry entry;
        entry.dtype         = value.at("dtype").get<std::string>();
        std::uint64_t bytes = element_bytes(entry.dtype);
        error.require(bytes != 0, "tensor '" + name + "' is " + entry.dtype + ", not F32, BF16 or F16");
        for (const Json& d : value.at("shape")) {
            error.require(d.is_number_unsigned() || (d.is_number_integer() && d.get<std::int64_t>() >= 0),
                          "tensor '" + name + "' has an invalid shape");
            const auto dim = d.get<std::uint64_t>();
            error.require(dim <= (1ULL << 31U), "tensor '" + name + "' is too large");
            entry.shape.push_back(dim);
            bytes *= dim;
        }
        const Json& offsets = value.at("data_offsets");
        error.require(offsets.size() == 2 && offsets[0].is_number_unsigned() && offsets[1].is_number_unsigned(),
                      "tensor '" + name + "' has invalid data_offsets");
        entry.begin = offsets[0].get<std::uint64_t>();
        entry.end   = offsets[1].get<std::uint64_t>();
        error.require(entry.begin <= entry.end && entry.end <= payload && entry.end - entry.begin == bytes,
                      "tensor '" + name + "' data_offsets do not match its dtype and shape");
        tensors_.emplace(name, std::move(entry));
    }
}

std::vector<float> SafetensorsFile::read(const std::string& name, Digest& digest) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) { error_.fail(what_ + " has no tensor '" + name + "'"); }
    const TensorEntry& entry = found->second;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(entry.end - entry.begin));
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(payload_offset_ + entry.begin));
    in_.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    error_.require(static_cast<bool>(in_), "cannot read tensor '" + name + "'");
    const std::size_t count = raw.size() / element_bytes(entry.dtype);
    std::vector<float> values(count);
    if (entry.dtype == "F32") {
        std::memcpy(values.data(), raw.data(), raw.size());
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            std::uint16_t h;
            std::memcpy(&h, raw.data() + 2 * i, 2);
            values[i] = entry.dtype == "BF16" ? std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U)
                                              : half_to_float(h);
        }
    }
    for (const float v : values) { error_.require(std::isfinite(v), "tensor '" + name + "' holds a non-finite value"); }
    digest.text(name);
    digest.text(entry.dtype);
    for (const auto d : entry.shape) { digest.pod(d); }
    digest.bytes(raw.data(), raw.size());
    return values;
}

AdapterFiles open_adapter(const LoraSource& source, const AdapterError& error, bool allowed_target_parameters) {
    error.require(!source.name.empty(), "an adapter needs a name");
    const std::filesystem::path directory = adapter_directory(source.path, error);
    const Settings settings =
        read_settings(read_json(directory / "adapter_config.json", error), error, allowed_target_parameters);
    SafetensorsFile weights(directory / "adapter_model.safetensors", "adapter_model.safetensors", error);
    error.require(!weights.tensors().empty(), "adapter_model.safetensors holds no tensors");
    return AdapterFiles{.directory = directory, .settings = settings, .weights = std::move(weights)};
}

} // namespace ninfer::models::peft
