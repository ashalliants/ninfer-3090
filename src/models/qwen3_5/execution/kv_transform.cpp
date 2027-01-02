#include "models/qwen3_5/execution/kv_transform.h"

#include "ninfer/ops/head_basis.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
namespace {

static_assert(std::endian::native == std::endian::little, "the transform file is little-endian");

constexpr std::string_view kMagic  = "NKVBASE1";
constexpr std::size_t kHeaderBytes = 32;
constexpr std::size_t kMatrix      = std::size_t{kKvTransformDim} * kKvTransformDim;
constexpr std::size_t kKinds       = 4;
enum Kind : std::size_t { kQuery, kKey, kValue, kOutput };

ops::HeadBasisJob job(const DeviceBuffer& matrices, const DeviceBuffer& offsets, std::uint32_t kv_heads,
                      std::uint32_t layer, Kind kind, const Tensor& x) {
    if (x.dtype != DType::BF16 || x.ne[0] != static_cast<std::int32_t>(kKvTransformDim) || !x.is_contiguous()) {
        throw std::invalid_argument("a KV transform needs contiguous BF16 [256, heads, tokens] rows");
    }
    const std::size_t head = (layer * kKinds + kind) * kv_heads;
    return {static_cast<const std::uint16_t*>(matrices.p) + head * kMatrix,
            static_cast<const float*>(offsets.p) + head * kKvTransformDim, x.data, x.ne[1], x.ne[2]};
}

} // namespace

bool is_kv_transform_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::array<char, kMagic.size()> start{};
    return in.read(start.data(), start.size()) && std::string_view(start.data(), start.size()) == kMagic;
}

KvTransformFile parse_kv_transform(std::span<const unsigned char> bytes, std::string source) {
    const auto fail = [&](const std::string& what) {
        throw std::invalid_argument("KV transform '" + source + "' " + what);
    };
    if (bytes.size() < kHeaderBytes || std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
        fail("is not a transform file");
    }
    std::array<std::uint32_t, 4> shape{};
    KvTransformFile out;
    std::memcpy(shape.data(), bytes.data() + 8, sizeof(shape));
    std::memcpy(&out.tokens, bytes.data() + 24, sizeof(out.tokens));
    out.layers   = shape[0];
    out.kv_heads = shape[1];
    if (out.layers == 0 || out.layers > 1024 || out.kv_heads == 0 || out.kv_heads > 256 ||
        shape[2] != kKvTransformDim || shape[3] != 0) {
        fail("has an unsupported shape");
    }
    const std::size_t heads = std::size_t{out.layers} * kKinds * out.kv_heads;
    const std::size_t matrix_bytes = heads * kMatrix * sizeof(std::uint16_t);
    const std::size_t offset_bytes = heads * kKvTransformDim * sizeof(float);
    // Before allocating: a damaged header can ask for far more than the file holds.
    if (bytes.size() != kHeaderBytes + matrix_bytes + offset_bytes) { fail("is truncated or has trailing bytes"); }
    out.matrices.resize(heads * kMatrix);
    out.offsets.resize(heads * kKvTransformDim);
    std::memcpy(out.matrices.data(), bytes.data() + kHeaderBytes, matrix_bytes);
    std::memcpy(out.offsets.data(), bytes.data() + kHeaderBytes + matrix_bytes, offset_bytes);
    for (const std::uint16_t value : out.matrices) {
        if ((value & 0x7f80U) == 0x7f80U) { fail("holds a value that is not finite"); }
    }
    for (const float value : out.offsets) {
        if (!std::isfinite(value)) { fail("holds a value that is not finite"); }
    }
    out.digest = 0xcbf29ce484222325ULL;
    for (const unsigned char byte : bytes) { out.digest = (out.digest ^ byte) * 0x100000001b3ULL; }
    out.source = std::move(source);
    return out;
}

KvTransformFile read_kv_transform(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::invalid_argument("cannot read KV transform " + path.string()); }
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse_kv_transform({reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size()}, path.string());
}

KvTransform::KvTransform(const KvTransformFile& file, std::uint32_t layers, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t head_dim,
                         std::span<const KvCacheStorage> layer_storage)
    : layers_(layers), kv_heads_(kv_heads), digest_(file.digest), source_(file.source) {
    if (file.layers != layers || file.kv_heads != kv_heads || head_dim != kKvTransformDim || kv_heads == 0 ||
        heads % kv_heads != 0) {
        throw std::invalid_argument("KV transform '" + file.source + "' is for " + std::to_string(file.layers) +
                                    " attention layers of " + std::to_string(file.kv_heads) +
                                    "x256, but the model has " + std::to_string(layers) + " of " +
                                    std::to_string(kv_heads) + "x" + std::to_string(head_dim));
    }
    for (const KvCacheStorage storage : layer_storage) {
        if (storage != KvCacheStorage::RotatedLloyd4KeyInt4Value) {
            throw std::invalid_argument("KV transform '" + file.source +
                                        "' is fitted for the rk4v4 cache: add --kv-dtype rk4v4 or drop the file");
        }
    }
    std::vector<std::uint16_t> image(file.matrices.size());
    for (std::size_t head = 0; head < image.size(); head += kMatrix) {
        for (int row = 0; row < static_cast<int>(kKvTransformDim); ++row) {
            for (int column = 0; column < static_cast<int>(kKvTransformDim); ++column) {
                image[head + ops::head_basis_fragment_index(row, column)] =
                    file.matrices[head + static_cast<std::size_t>(row) * kKvTransformDim + column];
            }
        }
    }
    matrices_ = DeviceBuffer(image.size() * sizeof(std::uint16_t));
    matrices_.copy_from_host(image.data(), matrices_.bytes);
    offsets_ = DeviceBuffer(file.offsets.size() * sizeof(float));
    offsets_.copy_from_host(file.offsets.data(), offsets_.bytes);
}

void KvTransform::prepare(std::uint32_t layer, Tensor* query, Tensor& key, Tensor& value,
                          cudaStream_t stream) const {
    if (layer >= layers_) { throw std::out_of_range("KV transform layer"); }
    std::array<ops::HeadBasisJob, 3> jobs{job(matrices_, offsets_, kv_heads_, layer, kKey, key),
                                          job(matrices_, offsets_, kv_heads_, layer, kValue, value), {}};
    int count = 2;
    if (query != nullptr) { jobs[count++] = job(matrices_, offsets_, kv_heads_, layer, kQuery, *query); }
    ops::apply_head_basis(jobs.data(), count, static_cast<int>(kv_heads_), stream);
}

void KvTransform::restore_output(std::uint32_t layer, Tensor& output, cudaStream_t stream) const {
    if (layer >= layers_) { throw std::out_of_range("KV transform layer"); }
    const ops::HeadBasisJob one = job(matrices_, offsets_, kv_heads_, layer, kOutput, output);
    ops::apply_head_basis(&one, 1, static_cast<int>(kv_heads_), stream);
}

} // namespace ninfer::models::qwen3_5::execution
