#pragma once

// The names of the KV-cache formats: what --kv-dtype takes and what every log, report and error message prints.
// A new format is one KvCacheStorage value and one row here; the programs, the benchmarks and their usage texts
// read this table.

#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

struct KvFormat {
    KvCacheStorage storage;
    const char* name;
    // Served by the INT8-family kernels: keys reach the QK product as rotated INT8 codes with one FP16 scale per 64
    // dimensions (stored so, or expanded from 4-bit indices on load), values are INT8 or packed int4. These formats
    // share one plane set, so they, and only they, may mix in one per-layer cache.
    bool int8_family = false;
};

inline constexpr std::array kKvFormats{
    KvFormat{KvCacheStorage::BFloat16, "bf16"},
    KvFormat{KvCacheStorage::Int8Group64, "int8", true},
    KvFormat{KvCacheStorage::Fp8E4M3Row256, "fp8"},
    KvFormat{KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, "rk8v4", true},
    KvFormat{KvCacheStorage::RotatedLloyd4KeyInt4Value, "rk4v4", true},
    KvFormat{KvCacheStorage::Nvfp4Group16, "nvfp4"},
    KvFormat{KvCacheStorage::Fp8KeyNvfp4Value, "k8v4"},
    KvFormat{KvCacheStorage::Int8KeyInt4Value, "k8i4"},
};

[[nodiscard]] constexpr const char* kv_format_name(KvCacheStorage storage) noexcept {
    for (const KvFormat& format : kKvFormats) {
        if (format.storage == storage) { return format.name; }
    }
    return "unknown";
}

// "bf16|int8|...": the names a usage text or an error message lists.
[[nodiscard]] inline std::string kv_format_names(std::string_view separator = "|", bool int8_family_only = false) {
    std::string out;
    for (const KvFormat& format : kKvFormats) {
        if (int8_family_only && !format.int8_family) { continue; }
        if (!out.empty()) { out += separator; }
        out += format.name;
    }
    return out;
}

[[nodiscard]] inline std::string kv_format_names(std::span<const KvCacheStorage> formats, std::string_view separator = "|") {
    std::string out;
    for (const KvCacheStorage storage : formats) {
        if (!out.empty()) { out += separator; }
        out += kv_format_name(storage);
    }
    return out;
}

[[nodiscard]] constexpr std::optional<KvCacheStorage> find_kv_format(std::string_view name) noexcept {
    for (const KvFormat& format : kKvFormats) {
        if (std::string_view(format.name) == name) { return format.storage; }
    }
    return std::nullopt;
}

// Throws std::invalid_argument, naming the choices, on anything that is not a format's name.
[[nodiscard]] inline KvCacheStorage parse_kv_format(std::string_view name) {
    if (const auto storage = find_kv_format(name)) { return *storage; }
    throw std::invalid_argument("invalid --kv-dtype '" + std::string(name) + "': expected " + kv_format_names());
}

// A per-layer KV cache (--kv-dtype rk4v4x8,int8x8): the storage of each full-attention layer of the
// text model, in model order, as runs of FORMATxCOUNT. The MTP layer's cache stays int8.
// A spec whose layers all agree is that plain format (parse_kv_layer_spec returns one entry).
// Opt-in and lossy like its members; see docs/serving.md.
inline constexpr std::size_t kMaximumKvLayerSpecLayers = 1024;

[[nodiscard]] constexpr bool is_int8_family_kv_format(KvCacheStorage storage) noexcept {
    for (const KvFormat& format : kKvFormats) {
        if (format.storage == storage) { return format.int8_family; }
    }
    return false;
}

// True when text is a per-layer spec (it names a count), so callers can tell it from a plain dtype.
[[nodiscard]] inline bool is_kv_layer_spec(std::string_view text) {
    return text.find('x') != std::string_view::npos;
}

// The layers a per-layer spec names, one storage each, or a single entry when every layer agrees.
// Throws std::invalid_argument on anything else.
[[nodiscard]] inline std::vector<KvCacheStorage> parse_kv_layer_spec(std::string_view text) {
    const auto bad = [&](const char* why) {
        return std::invalid_argument("invalid per-layer --kv-dtype '" + std::string(text) + "': " + why +
                                     " (expected runs FORMATxCOUNT of " + kv_format_names("|", true) +
                                     ", e.g. rk4v4x8,int8x8)");
    };
    std::vector<KvCacheStorage> layers;
    std::string_view rest = text;
    while (true) {
        const std::size_t comma = rest.find(',');
        const std::string_view run = rest.substr(0, comma);
        const std::size_t x = run.rfind('x');
        if (x == std::string_view::npos || x == 0 || x + 1 == run.size()) { throw bad("a run is not FORMATxCOUNT"); }
        const std::string_view name = run.substr(0, x), count_text = run.substr(x + 1);
        const std::optional<KvCacheStorage> storage = find_kv_format(name);
        if (!storage || !is_int8_family_kv_format(*storage)) { throw bad("a run's format does not mix"); }
        std::size_t count = 0;
        for (const char c : count_text) {
            if (c < '0' || c > '9') { throw bad("a count is not a number"); }
            count = count * 10U + static_cast<std::size_t>(c - '0');
            if (count > kMaximumKvLayerSpecLayers) { throw bad("too many layers"); }
        }
        if (count == 0) { throw bad("a count is zero"); }
        if (layers.size() + count > kMaximumKvLayerSpecLayers) { throw bad("too many layers"); }
        layers.insert(layers.end(), count, *storage);
        if (comma == std::string_view::npos) { break; }
        rest = rest.substr(comma + 1);
    }
    for (const KvCacheStorage storage : layers) {
        if (storage != layers.front()) { return layers; }
    }
    return {layers.front()};
}

// The canonical spec of a per-layer list: maximal runs, e.g. "rk4v4x8,int8x8".
[[nodiscard]] inline std::string format_kv_layer_spec(const std::vector<KvCacheStorage>& layers) {
    std::string out;
    for (std::size_t i = 0; i < layers.size();) {
        std::size_t j = i;
        while (j < layers.size() && layers[j] == layers[i]) { ++j; }
        if (!out.empty()) { out += ','; }
        out += kv_format_name(layers[i]);
        out += 'x';
        out += std::to_string(j - i);
        i = j;
    }
    return out;
}

} // namespace ninfer
