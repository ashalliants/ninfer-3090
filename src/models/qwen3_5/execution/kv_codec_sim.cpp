#include "models/qwen3_5/execution/kv_codec_sim.h"

#include "core/device.h"
#include "core/arena.h"
#include "ninfer/ops/head_basis.h"
#include "ninfer/ops/kv_codec_sim.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

struct Experiment {
    std::string dump;
    int layers = 0;
    int heads  = 0;
    DeviceBuffer storage;

    Experiment() {
        if (const char* dir = std::getenv("NINFER_KV_DUMP")) { dump = dir; }
        const char* path = std::getenv("NINFER_KV_SIM");
        if (path == nullptr || *path == '\0') { return; }
        std::ifstream in(path, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::int32_t header[2] = {};
        if (bytes.size() > sizeof(header)) { std::memcpy(header, bytes.data(), sizeof(header)); }
        layers = header[0];
        heads  = header[1];
        const std::size_t expected = sizeof(header) + sizeof(ops::KvCodecSimLevels) +
                                     sizeof(ops::KvCodecSimHead) * 2U * layers * heads;
        if (layers < 1 || heads < 1 || bytes.size() != expected) {
            throw std::invalid_argument(std::string("NINFER_KV_SIM: unreadable codec ") + path);
        }
        storage = DeviceBuffer(bytes.size() - sizeof(header));
        storage.copy_from_host(bytes.data() + sizeof(header), storage.bytes);
    }

    void apply(int layer, bool value, Tensor& x, cudaStream_t stream) const {
        if (layer >= layers || x.ne[1] != heads) {
            throw std::invalid_argument("NINFER_KV_SIM: codec geometry does not match the model");
        }
        const auto* levels = static_cast<const ops::KvCodecSimLevels*>(storage.p);
        const auto* codec  = reinterpret_cast<const ops::KvCodecSimHead*>(levels + 1);
        ops::kv_codec_sim(levels, codec + (2 * layer + (value ? 1 : 0)) * heads, x, stream);
    }

    void write(int layer, const char* name, const Tensor& x, cudaStream_t stream, int every = 1) const {
        std::vector<std::uint16_t> host(static_cast<std::size_t>(x.numel()));
        CUDA_CHECK(cudaMemcpyAsync(host.data(), x.data, host.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::ofstream out(dump + "/" + name + std::to_string(layer) + ".bf16",
                          std::ios::binary | std::ios::app);
        const std::size_t row = host.size() / x.ne[2];
        for (int t = 0; t < x.ne[2]; t += every) {
            if (every == 1) { t = x.ne[2]; }
            out.write(reinterpret_cast<const char*>(host.data() + (every == 1 ? 0 : t * row)),
                      static_cast<std::streamsize>((every == 1 ? host.size() : row) * 2));
        }
        if (!out) { throw std::runtime_error("NINFER_KV_DUMP: write failed"); }
    }
};

// File: int32 layers, kv heads; then per layer, per kind (q, k, v, output), per head: FP32 matrix, FP32 offset.
struct Basis {
    int layers = 0, heads = 0;
    DeviceBuffer matrices, offsets;
    Basis() {
        const char* path = std::getenv("NINFER_KV_BASIS");
        if (path == nullptr || *path == '\0') { return; }
        std::ifstream in(path, std::ios::binary);
        std::int32_t header[2] = {};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        constexpr std::size_t N = 256;
        const std::size_t count = 4ULL * header[0] * header[1];
        std::vector<__nv_bfloat16> m(count * N * N);
        std::vector<float> c(count * N), row(N * N);
        for (std::size_t i = 0; i < count; ++i) {
            in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(N * N * 4));
            in.read(reinterpret_cast<char*>(c.data() + i * N), static_cast<std::streamsize>(N * 4));
            for (int r = 0; r < 256; ++r) {
                for (int k = 0; k < 256; ++k) {
                    m[i * N * N + ops::head_basis_fragment_index(r, k)] = __float2bfloat16(row[r * N + k]);
                }
            }
        }
        if (!in || count == 0) { throw std::invalid_argument("NINFER_KV_BASIS: unreadable file"); }
        matrices = DeviceBuffer(m.size() * 2);
        matrices.copy_from_host(m.data(), matrices.bytes);
        offsets = DeviceBuffer(c.size() * 4);
        offsets.copy_from_host(c.data(), offsets.bytes);
        layers = header[0];
        heads  = header[1];
    }
    ops::HeadBasisJob job(int layer, int kind, const Tensor& x) const {
        const std::size_t i = static_cast<std::size_t>(layer * 4 + kind) * heads;
        return {static_cast<const char*>(matrices.p) + i * 256 * 256 * 2,
                static_cast<const float*>(offsets.p) + i * 256, x.data, x.ne[1], x.ne[2]};
    }
};

const Basis& basis() {
    static const Basis value;
    return value;
}

} // namespace

bool kv_basis_inputs(int layer, Tensor& q, Tensor& k, Tensor& v, cudaStream_t stream) {
    if (basis().layers == 0) { return false; }
    const ops::HeadBasisJob jobs[3] = {basis().job(layer, 0, q), basis().job(layer, 1, k), basis().job(layer, 2, v)};
    ops::apply_head_basis(jobs, 3, basis().heads, stream);
    return true;
}

void kv_basis_output(int layer, Tensor& a, cudaStream_t stream) {
    const auto job = basis().job(layer, 3, a);
    ops::apply_head_basis(&job, 1, basis().heads, stream);
}

void kv_codec_experiment(int layer, const Tensor& q, Tensor& k, Tensor& v, const Tensor* gate,
                         cudaStream_t stream) {
    static const Experiment experiment;
    if (!experiment.dump.empty()) {
        if (gate != nullptr) { experiment.write(layer, "g", *gate, stream, 16); }
        experiment.write(layer, "q", q, stream, 16);
        experiment.write(layer, "k", k, stream);
        experiment.write(layer, "v", v, stream);
    }
    if (experiment.layers > 0) {
        experiment.apply(layer, false, k, stream);
        experiment.apply(layer, true, v, stream);
    }
}

} // namespace ninfer::models::qwen3_5::execution
