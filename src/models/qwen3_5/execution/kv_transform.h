#pragma once

// A learned basis for the rk4v4 KV cache (docs/maintainer/kv-transform.md). Per layer and KV head:
//
//   k' = K (k - mu_k)    v' = V (v - mu_v)    q' = K^-T q    a = V^-1 a' + mu_v
//
// Attention is unchanged: q'.k' = q.k - q.mu_k, and the last term is the same for every key of a query, so
// the softmax drops it. Only the cache's rounding error changes: K and V are fitted so that it lands where
// the layer's output is least sensitive. The cache format and the attention kernels stay as they are.
//
// It takes the place of value centring (value_centring.h), which is the special case K = I, V = H.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

inline constexpr std::uint32_t kKvTransformDim = 256;

// The file: "NKVBASE1", little-endian u32 layers, kv_heads, head_dim and a zero u32, u64 tokens it was
// fitted on; then BF16 matrices [layers][query, key, value, output][kv_heads][256][256] (row-major) and FP32
// offsets [layers][4][kv_heads][256]. Each kind maps x to matrix x + offset.
struct KvTransformFile {
    std::uint32_t layers   = 0;
    std::uint32_t kv_heads = 0;
    std::uint64_t tokens   = 0;
    std::vector<std::uint16_t> matrices;
    std::vector<float> offsets;
    std::string source;
    std::uint64_t digest = 0; // FNV-1a over the file
};

// Whether `path` starts like a transform file. False for anything unreadable.
[[nodiscard]] bool is_kv_transform_file(const std::filesystem::path& path);
// Both throw std::invalid_argument naming the source for a malformed or non-finite file.
[[nodiscard]] KvTransformFile parse_kv_transform(std::span<const unsigned char> bytes, std::string source);
[[nodiscard]] KvTransformFile read_kv_transform(const std::filesystem::path& path);

class KvTransform {
public:
    // Throws std::invalid_argument unless the file fits the model and every layer is rk4v4.
    KvTransform(const KvTransformFile& file, std::uint32_t layers, std::uint32_t heads, std::uint32_t kv_heads,
                std::uint32_t head_dim, std::span<const KvCacheStorage> layer_storage);

    // In place on BF16 [256, heads, T]. `query` is null where rows are only stored.
    void prepare(std::uint32_t layer, Tensor* query, Tensor& key, Tensor& value, cudaStream_t stream) const;
    void restore_output(std::uint32_t layer, Tensor& output, cudaStream_t stream) const;

    [[nodiscard]] std::uint64_t digest() const noexcept { return digest_; }
    [[nodiscard]] const std::string& source() const noexcept { return source_; }
    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

private:
    DeviceBuffer matrices_;
    DeviceBuffer offsets_;
    std::uint32_t layers_   = 0;
    std::uint32_t kv_heads_ = 0;
    std::uint64_t digest_   = 0;
    std::string source_;
};

} // namespace ninfer::models::qwen3_5::execution
