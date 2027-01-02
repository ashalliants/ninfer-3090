#pragma once

// Value centring for the 4-bit KV value planes (rk4v4, rk8v4; docs/maintainer/kv-value-centring.md).
//
// Each full-attention layer's values carry a large mean: on Qwen3.8-27B it is 33-77% of the value
// energy in the last two layers. The int4 value coding spends its 15 levels per group on that
// offset. Subtracting a fixed per-layer, per-KV-head mean mu before the values are stored and adding
// it back to the attention output is exact, since the softmax weights of each query row sum to one:
//
//   sum_j p_j (v_j - mu) + mu = sum_j p_j v_j.
//
// The residual is stored in the normalized Hadamard basis H, which spreads a row's outliers over its
// int4 groups, and H is applied again to the output before mu is added back. H is linear and its own
// inverse, so that is exact too. Attention itself is unchanged: it sees ordinary values.
//
// Only the rounding changes: the cache stores the smaller, flatter residual. mu is calibrated offline
// (ninfer-perplexity --write-kv-value-means) and shipped per model; nothing depends on the request.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/qwen3_5/config.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

// Per-layer value means in host memory: FP32 [layers][kv_heads][head_dim], over the text model's
// full-attention layers in model order.
struct ValueMeans {
    std::uint32_t layers   = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
    // Tokens the means were averaged over; informational.
    std::uint64_t tokens = 0;
    std::vector<float> values;
    // Where the means came from ("bundled qwen3.8-27b" or a path), for logs and the startup summary.
    std::string source;

    // FNV-1a over the geometry and the FP32 bytes: two means files with equal digests centre the
    // cache identically. Part of the context-store binding, so stored images never mix centrings.
    [[nodiscard]] std::uint64_t digest() const noexcept;
};

// The means file: an 32-byte header -- "NKVMEAN1", then little-endian u32 layers, kv_heads,
// head_dim and a zero u32, then u64 tokens -- followed by the FP32 values. Throws
// std::invalid_argument naming the file for a malformed or non-finite file.
[[nodiscard]] ValueMeans parse_value_means(std::span<const unsigned char> bytes, std::string source);
[[nodiscard]] ValueMeans read_value_means(const std::filesystem::path& path);
// Writes atomically (a temporary file renamed over `path`).
void write_value_means(const std::filesystem::path& path, const ValueMeans& means);

// The means shipped for the model the artifact names (InstanceInfo::name), or nullopt.
[[nodiscard]] std::optional<ValueMeans> bundled_value_means(std::string_view model_name);

// Whether a cache storage stores its values as int4 and so is centred: rk8v4 and rk4v4.
[[nodiscard]] constexpr bool centres_values(KvCacheStorage storage) noexcept {
    return storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
           storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
}

// The device form: per centred layer, BF16 -mu [kv_heads * head_dim] for the values and BF16 +mu
// [heads * head_dim] for the attention output (query head h reads KV head h / (heads / kv_heads)).
// Layers whose storage is not centred hold empty tensors and launch nothing.
struct ValueCentring {
    std::vector<Tensor> subtract;
    std::vector<Tensor> restore;
    DeviceBuffer storage;
    std::uint64_t digest = 0;
    std::string source;
    std::uint32_t centred_layers = 0;

    [[nodiscard]] bool centres(std::uint32_t layer) const noexcept {
        return layer < subtract.size() && subtract[layer].data != nullptr;
    }
};

// Checks `means` against the model geometry and uploads the layers `layer_storage` centres
// (one storage per full-attention layer). Returns null when no layer is centred. Throws
// std::invalid_argument when the geometry does not match.
[[nodiscard]] std::shared_ptr<const ValueCentring>
make_value_centring(const ValueMeans& means, std::uint32_t layers, std::uint32_t heads,
                    std::uint32_t kv_heads, std::uint32_t head_dim,
                    std::span<const KvCacheStorage> layer_storage);

// v = H (v - mu) on BF16 [head_dim, kv_heads, T] values, before they reach the cache.
void centre_values(const ValueCentring& centring, std::uint32_t layer, Tensor values,
                   cudaStream_t stream);
// a = H a + mu on the BF16 [head_dim, heads, T] attention output.
void restore_output(const ValueCentring& centring, std::uint32_t layer, Tensor output,
                    cudaStream_t stream);

// Calibration (EngineOptions::kv_value_means_capture): sums every full-attention layer's values
// over all tokens it sees, in FP64 on the host, and writes their mean after each scored window.
// Copies each layer's values to the host synchronously: a scoring tool, never a serving path.
class ValueMeanCapture {
public:
    ValueMeanCapture(std::filesystem::path path, std::uint32_t layers, std::uint32_t kv_heads,
                     std::uint32_t head_dim);

    void add(std::uint32_t layer, const Tensor& values, cudaStream_t stream);
    // Writes the means over everything seen so far; a no-op before any token.
    void write() const;

private:
    std::filesystem::path path_;
    std::uint32_t layers_   = 0;
    std::uint32_t kv_heads_ = 0;
    std::uint32_t head_dim_ = 0;
    std::vector<double> sums_;
    std::vector<std::uint64_t> tokens_;
    std::vector<std::uint16_t> staging_;
};

class KvTransform; // execution/kv_transform.h

// What the Engine asked for (EngineOptions::kv_value_means and kv_value_means_capture) and what
// the cache stores.
struct ValueCentringRequest {
    // "auto", "off", a means file or a KV transform file (kv_transform.h).
    std::string means = "off";
    // A capture file, or empty.
    std::string capture;
    // One storage per full-attention layer, in model order.
    std::vector<KvCacheStorage> layer_storage;
    // The model runs on more than one device. The device vectors live on the first one, so
    // centring is off there: "auto" quietly, an explicit file with an error.
    bool several_devices = false;
};

struct ValueCentringSetup {
    std::shared_ptr<const ValueCentring> centring;
    std::shared_ptr<const KvTransform> transform; // instead of centring
    std::shared_ptr<ValueMeanCapture> capture;
};

// Resolves `request` for the model `model_name` (InstanceInfo::name) of text geometry `text`.
// Throws std::invalid_argument for an unreadable or mismatched means file, for a capture with
// centring asked for by file, or for an explicit file on several devices.
[[nodiscard]] ValueCentringSetup setup_value_centring(const ValueCentringRequest& request,
                                                      std::string_view model_name,
                                                      const TextConfig& text);

} // namespace ninfer::models::qwen3_5::execution
