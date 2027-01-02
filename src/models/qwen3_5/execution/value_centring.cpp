#include "models/qwen3_5/execution/value_centring.h"

#include "models/qwen3_5/execution/kv_transform.h"

#include "core/device.h"
#include "ninfer/ops/value_rotation.h"

#include <cuda_bf16.h>

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace ninfer::embedded {
extern const unsigned char qwen3_8_27b_kv_value_means[];
extern const std::size_t qwen3_8_27b_kv_value_means_size;
extern const unsigned char qwen3_6_35b_a3b_kv_value_means[];
extern const std::size_t qwen3_6_35b_a3b_kv_value_means_size;
extern const unsigned char inkling2_mini_kv_value_means[];
extern const std::size_t inkling2_mini_kv_value_means_size;
} // namespace ninfer::embedded

namespace ninfer::models::qwen3_5::execution {
namespace {

constexpr std::array<char, 8> kMagic{'N', 'K', 'V', 'M', 'E', 'A', 'N', '1'};
constexpr std::size_t kHeaderBytes = 32;

std::uint32_t read_u32(const unsigned char* p) {
    return static_cast<std::uint32_t>(p[0]) | static_cast<std::uint32_t>(p[1]) << 8 |
           static_cast<std::uint32_t>(p[2]) << 16 | static_cast<std::uint32_t>(p[3]) << 24;
}

std::uint64_t read_u64(const unsigned char* p) {
    return static_cast<std::uint64_t>(read_u32(p)) |
           static_cast<std::uint64_t>(read_u32(p + 4)) << 32;
}

void put_u32(std::vector<unsigned char>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) { out.push_back(static_cast<unsigned char>(value >> (8 * i))); }
}

void put_u64(std::vector<unsigned char>& out, std::uint64_t value) {
    put_u32(out, static_cast<std::uint32_t>(value));
    put_u32(out, static_cast<std::uint32_t>(value >> 32));
}

std::vector<unsigned char> encode(const ValueMeans& means) {
    std::vector<unsigned char> out(kMagic.begin(), kMagic.end());
    put_u32(out, means.layers);
    put_u32(out, means.kv_heads);
    put_u32(out, means.head_dim);
    put_u32(out, 0);
    put_u64(out, means.tokens);
    const auto* bytes = reinterpret_cast<const unsigned char*>(means.values.data());
    out.insert(out.end(), bytes, bytes + means.values.size() * sizeof(float));
    return out;
}

// Each layer's -mu, then each layer's +mu expanded over the query heads, as BF16.
std::vector<__nv_bfloat16> device_image(const ValueMeans& means, std::uint32_t heads,
                                        std::span<const std::uint32_t> layers) {
    const std::size_t width     = static_cast<std::size_t>(means.kv_heads) * means.head_dim;
    const std::size_t out_width = static_cast<std::size_t>(heads) * means.head_dim;
    const std::uint32_t group   = heads / means.kv_heads;
    std::vector<__nv_bfloat16> image;
    image.reserve(layers.size() * (width + out_width));
    for (const std::uint32_t layer : layers) {
        const float* mu = means.values.data() + layer * width;
        for (std::size_t i = 0; i < width; ++i) { image.push_back(__float2bfloat16(-mu[i])); }
        for (std::uint32_t h = 0; h < heads; ++h) {
            const float* head = mu + static_cast<std::size_t>(h / group) * means.head_dim;
            for (std::uint32_t d = 0; d < means.head_dim; ++d) {
                image.push_back(__float2bfloat16(head[d]));
            }
        }
    }
    return image;
}

} // namespace

std::uint64_t ValueMeans::digest() const noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix     = [&](const void* data, std::size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            hash ^= p[i];
            hash *= 1099511628211ULL;
        }
    };
    mix(&layers, sizeof(layers));
    mix(&kv_heads, sizeof(kv_heads));
    mix(&head_dim, sizeof(head_dim));
    mix(values.data(), values.size() * sizeof(float));
    return hash;
}

ValueMeans parse_value_means(std::span<const unsigned char> bytes, std::string source) {
    const auto fail = [&](const std::string& why) -> std::invalid_argument {
        return std::invalid_argument("KV value means '" + source + "': " + why);
    };
    if (bytes.size() < kHeaderBytes ||
        std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
        throw fail("not a means file (expected the NKVMEAN1 header)");
    }
    ValueMeans means;
    means.layers   = read_u32(bytes.data() + 8);
    means.kv_heads = read_u32(bytes.data() + 12);
    means.head_dim = read_u32(bytes.data() + 16);
    means.tokens   = read_u64(bytes.data() + 24);
    if (read_u32(bytes.data() + 20) != 0) { throw fail("unknown header flags"); }
    if (means.layers == 0 || means.kv_heads == 0 || means.head_dim == 0 || means.layers > 1024 ||
        means.kv_heads > 1024 || means.head_dim > 1024) {
        throw fail("implausible geometry");
    }
    const std::size_t count =
        static_cast<std::size_t>(means.layers) * means.kv_heads * means.head_dim;
    if (bytes.size() != kHeaderBytes + count * sizeof(float)) {
        throw fail("size does not match its geometry");
    }
    means.values.resize(count);
    std::memcpy(means.values.data(), bytes.data() + kHeaderBytes, count * sizeof(float));
    for (const float value : means.values) {
        if (!std::isfinite(value)) { throw fail("holds a non-finite mean"); }
    }
    means.source = std::move(source);
    return means;
}

ValueMeans read_value_means(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::invalid_argument("KV value means '" + path.string() + "': cannot be opened");
    }
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)),
                                           std::istreambuf_iterator<char>());
    return parse_value_means(bytes, path.string());
}

void write_value_means(const std::filesystem::path& path, const ValueMeans& means) {
    const std::vector<unsigned char> bytes = encode(means);
    std::filesystem::path temporary        = path;
    temporary += ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out) {
            throw std::runtime_error("cannot write KV value means to " + temporary.string());
        }
    }
    // std::filesystem::rename replaces an existing file (POSIX rename; MoveFileExW with
    // MOVEFILE_REPLACE_EXISTING in MSVC's library), so the capture's rewrite after every window replaces the
    // last one whole. test_value_centring writes over an existing file to keep that true.
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        throw std::runtime_error("cannot replace " + path.string() + ": " + error.message());
    }
}

std::optional<ValueMeans> bundled_value_means(std::string_view model_name) {
    struct Entry {
        std::string_view name;
        const unsigned char* data;
        std::size_t size;
    };
    const std::array<Entry, 3> entries{{
        {"qwen3.8-27b", embedded::qwen3_8_27b_kv_value_means,
         embedded::qwen3_8_27b_kv_value_means_size},
        {"qwen3.6-35b-a3b", embedded::qwen3_6_35b_a3b_kv_value_means,
         embedded::qwen3_6_35b_a3b_kv_value_means_size},
        // Not a Qwen3.5 name: Inkling-2 asks for it by this key (its low-bit global visits).
        {"inkling2-mini", embedded::inkling2_mini_kv_value_means,
         embedded::inkling2_mini_kv_value_means_size},
    }};
    for (const Entry& entry : entries) {
        if (entry.name == model_name) {
            return parse_value_means({entry.data, entry.size},
                                     "bundled " + std::string(entry.name));
        }
    }
    return std::nullopt;
}

std::shared_ptr<const ValueCentring>
make_value_centring(const ValueMeans& means, std::uint32_t layers, std::uint32_t heads,
                    std::uint32_t kv_heads, std::uint32_t head_dim,
                    std::span<const KvCacheStorage> layer_storage) {
    if (means.layers != layers || means.kv_heads != kv_heads || means.head_dim != head_dim) {
        throw std::invalid_argument(
            "KV value means '" + means.source + "' are for " + std::to_string(means.layers) +
            " attention layers of " + std::to_string(means.kv_heads) + "x" +
            std::to_string(means.head_dim) + " values, but the model has " +
            std::to_string(layers) + " of " + std::to_string(kv_heads) + "x" +
            std::to_string(head_dim));
    }
    if (kv_heads == 0 || heads % kv_heads != 0) {
        throw std::invalid_argument("KV value centring needs query heads in whole KV-head groups");
    }
    if (layer_storage.size() != layers) {
        throw std::logic_error("KV value centring needs one cache storage per attention layer");
    }
    std::vector<std::uint32_t> centred;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        if (centres_values(layer_storage[layer])) { centred.push_back(layer); }
    }
    if (centred.empty()) { return nullptr; }

    auto out            = std::make_shared<ValueCentring>();
    out->digest         = means.digest();
    out->source         = means.source;
    out->centred_layers = static_cast<std::uint32_t>(centred.size());
    out->subtract.resize(layers);
    out->restore.resize(layers);
    const std::vector<__nv_bfloat16> image = device_image(means, heads, centred);
    out->storage = DeviceBuffer(image.size() * sizeof(__nv_bfloat16));
    out->storage.copy_from_host(image.data(), out->storage.bytes);
    auto* cursor            = static_cast<__nv_bfloat16*>(out->storage.p);
    const auto width        = static_cast<std::int32_t>(kv_heads * head_dim);
    const auto output_width = static_cast<std::int32_t>(heads * head_dim);
    for (const std::uint32_t layer : centred) {
        out->subtract[layer] = Tensor(cursor, DType::BF16, {width});
        cursor += width;
        out->restore[layer] = Tensor(cursor, DType::BF16, {output_width});
        cursor += output_width;
    }
    return out;
}

void centre_values(const ValueCentring& centring, std::uint32_t layer, Tensor values,
                   cudaStream_t stream) {
    ops::rotate_values(centring.subtract.at(layer), values, stream);
}

void restore_output(const ValueCentring& centring, std::uint32_t layer, Tensor output,
                    cudaStream_t stream) {
    ops::unrotate_output(centring.restore.at(layer), output, stream);
}

ValueCentringSetup setup_value_centring(const ValueCentringRequest& request,
                                        std::string_view model_name, const TextConfig& text) {
    ValueCentringSetup out;
    if (!text.attention || text.full_attention_layers == 0) { return out; }
    const AttentionConfig& attention = *text.attention;
    if (!request.capture.empty()) {
        if (request.means != "auto" && request.means != "off") {
            throw std::invalid_argument(
                "a KV value mean capture runs uncentred; drop the KV value means file");
        }
        out.capture = std::make_shared<ValueMeanCapture>(
            request.capture, text.full_attention_layers, attention.num_key_value_heads,
            attention.head_dim);
        return out;
    }
    if (request.means == "off") { return out; }
    const bool automatic = request.means == "auto";
    if (request.several_devices) {
        if (automatic) { return out; }
        throw std::invalid_argument(
            "KV value centring runs on one GPU: drop the pipeline device list or the means file");
    }
    if (!automatic && is_kv_transform_file(request.means)) {
        out.transform = std::make_shared<KvTransform>(
            read_kv_transform(request.means), text.full_attention_layers, attention.num_attention_heads,
            attention.num_key_value_heads, attention.head_dim, request.layer_storage);
        return out;
    }
    std::optional<ValueMeans> means;
    if (automatic) {
        means = bundled_value_means(model_name);
        if (!means) { return out; }
    } else {
        means = read_value_means(request.means);
    }
    out.centring = make_value_centring(*means, text.full_attention_layers,
                                       attention.num_attention_heads,
                                       attention.num_key_value_heads, attention.head_dim,
                                       request.layer_storage);
    return out;
}

ValueMeanCapture::ValueMeanCapture(std::filesystem::path path, std::uint32_t layers,
                                   std::uint32_t kv_heads, std::uint32_t head_dim)
    : path_(std::move(path)), layers_(layers), kv_heads_(kv_heads), head_dim_(head_dim),
      sums_(static_cast<std::size_t>(layers) * kv_heads * head_dim, 0.0), tokens_(layers, 0) {}

void ValueMeanCapture::add(std::uint32_t layer, const Tensor& values, cudaStream_t stream) {
    const std::size_t width = static_cast<std::size_t>(kv_heads_) * head_dim_;
    if (layer >= layers_ || values.dtype != DType::BF16 || !values.is_contiguous() ||
        static_cast<std::size_t>(values.ne[0]) * values.ne[1] != width) {
        throw std::logic_error("KV value mean capture got values of an unexpected shape");
    }
    const auto tokens = static_cast<std::size_t>(values.ne[2]);
    staging_.resize(tokens * width);
    CUDA_CHECK(cudaMemcpyAsync(staging_.data(), values.data, staging_.size() * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double* sums = sums_.data() + layer * width;
    for (std::size_t t = 0; t < tokens; ++t) {
        const std::uint16_t* row = staging_.data() + t * width;
        for (std::size_t i = 0; i < width; ++i) {
            const std::uint32_t bits = static_cast<std::uint32_t>(row[i]) << 16;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            sums[i] += value;
        }
    }
    tokens_[layer] += tokens;
}

void ValueMeanCapture::write() const {
    if (tokens_.empty() || tokens_.front() == 0) { return; }
    ValueMeans means;
    means.layers   = layers_;
    means.kv_heads = kv_heads_;
    means.head_dim = head_dim_;
    means.tokens   = tokens_.front();
    means.values.resize(sums_.size());
    const std::size_t width = static_cast<std::size_t>(kv_heads_) * head_dim_;
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        if (tokens_[layer] != tokens_.front()) {
            throw std::logic_error("KV value mean capture saw layers over different tokens");
        }
        for (std::size_t i = 0; i < width; ++i) {
            means.values[layer * width + i] = static_cast<float>(
                sums_[layer * width + i] / static_cast<double>(tokens_[layer]));
        }
    }
    write_value_means(path_, means);
}

} // namespace ninfer::models::qwen3_5::execution
