// Written for NInfer-3090. See program.h.
//
// The Program's device side for a single-sequence forward (DeepSeek-V4.1-Flash): a one-slot BatchedForward over a
// SequenceForward, which runs on the DeviceContext's stream. program.cpp itself has no CUDA.

#include "models/lane_program/program.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace ninfer::models::lane_program {
namespace {

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string("program: ") + what + ": " + cudaGetErrorString(error)); }
}

// One slot: rows must name slot 0, one row per call.
class SingleSequenceForward final : public BatchedForward {
public:
    SingleSequenceForward(SequenceForward& forward, cudaStream_t stream) : forward_(forward), stream_(stream) {}

    [[nodiscard]] std::int32_t slots() const noexcept override { return 1; }

    const Tensor& run(std::span<const ForwardRow> rows) override {
        if (rows.size() != 1 || rows[0].slot != 0) { throw std::invalid_argument("program: a single-sequence forward runs one row of slot 0"); }
        logits_ = &forward_.run(rows[0].tokens, rows[0].start);
        return *logits_;
    }

    void read_logits(std::size_t columns, std::uint32_t domain, float* host) override {
        // The forward's logits are the last call's (run() returns the same device tensor every time).
        if (logits_ == nullptr) { throw std::logic_error("program: sampling before any forward call"); }
        if (columns != 1) { throw std::invalid_argument("program: a single-sequence forward has one logit column"); }
        cuda_ok(cudaMemcpyAsync(host, logits_->data, std::size_t{domain} * sizeof(float), cudaMemcpyDeviceToHost, stream_), "logits download");
        cuda_ok(cudaStreamSynchronize(stream_), "logits sync");
    }

    void synchronize() override { cuda_ok(cudaStreamSynchronize(stream_), "forward"); }

    [[nodiscard]] std::int32_t position(std::int32_t slot) const noexcept override { return slot == 0 ? forward_.position() : -1; }

    void capture(std::int32_t slot, ForwardCheckpoint& into) override {
        if (slot != 0) { throw std::invalid_argument("program: a single-sequence forward has slot 0 only"); }
        forward_.capture(into);
    }

    void restore(std::int32_t slot, const ForwardCheckpoint& from) override {
        if (slot != 0) { throw std::invalid_argument("program: a single-sequence forward has slot 0 only"); }
        forward_.restore(from);
    }

    [[nodiscard]] std::size_t device_bytes() const noexcept override { return forward_.device_bytes(); }

private:
    SequenceForward& forward_;
    cudaStream_t stream_;
    const Tensor* logits_ = nullptr;
};

std::unique_ptr<BatchedForward> single_sequence(SequenceForward& forward, DeviceContext& device) {
    return std::make_unique<SingleSequenceForward>(forward, device.stream);
}

ProgramOptions on_device(ProgramOptions options, const DeviceContext& device) {
    options.device = device.device;
    return options;
}

} // namespace

Program::Program(SequenceForward& forward, DeviceContext& device, ProgramOptions options)
    : Program(single_sequence(forward, device), nullptr, on_device(std::move(options), device)) {}

} // namespace ninfer::models::lane_program
