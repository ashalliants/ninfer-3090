#include "runtime/contract/sampling.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::runtime {
namespace {

void validate(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.temperature < 0.0F || sampling.temperature > 2.0F) {
        throw std::invalid_argument("temperature must be in [0,2]");
    }
    if (sampling.top_k < 1 || sampling.top_k > kMaximumTopK) {
        throw std::invalid_argument("resolved top_k must be in [1," + std::to_string(kMaximumTopK) + "]");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw std::invalid_argument("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw std::invalid_argument("min_p must be in [0,1]");
    }
    if (sampling.presence_penalty < -2.0F || sampling.presence_penalty > 2.0F) {
        throw std::invalid_argument("presence_penalty must be in [-2,2]");
    }
    if (sampling.frequency_penalty < -2.0F || sampling.frequency_penalty > 2.0F) {
        throw std::invalid_argument("frequency_penalty must be in [-2,2]");
    }
    if (!std::isfinite(sampling.relaxed_drafting) || sampling.relaxed_drafting < 0.0F ||
        sampling.relaxed_drafting > 1.0F) {
        throw std::invalid_argument("relaxed_drafting must be in [0,1]");
    }
}

} // namespace

ResolvedSamplingParameters resolve_sampling(const ModelSamplingDefaults& defaults,
                                            SamplingMode mode, const SamplingOverrides& overrides,
                                            std::optional<float> relaxed_drafting) {
    const SamplingPreset& preset = defaults.for_mode(mode);
    ResolvedSamplingParameters resolved{
        .temperature       = overrides.temperature.value_or(preset.temperature),
        .top_k             = overrides.top_k.value_or(preset.top_k),
        .top_p             = overrides.top_p.value_or(preset.top_p),
        .min_p             = overrides.min_p.value_or(preset.min_p),
        .presence_penalty  = overrides.presence_penalty.value_or(preset.presence_penalty),
        .frequency_penalty = overrides.frequency_penalty.value_or(preset.frequency_penalty),
        .seed              = overrides.seed.value_or(0),
        .relaxed_drafting  = overrides.relaxed_drafting.value_or(relaxed_drafting.value_or(0.0F)),
    };
    // The registered sampling pipeline has an exact top-kMaximumTopK candidate domain. Zero keeps
    // its public meaning (no explicit limit: the whole domain), and runtimes see only concrete
    // values.
    if (resolved.top_k == 0) { resolved.top_k = kMaximumTopK; }
    validate(resolved);
    // The exact acceptance kernels are the only ones an Engine without the option prepares.
    if (!relaxed_drafting && resolved.relaxed_drafting > 0.0F) {
        throw std::invalid_argument("relaxed_drafting needs an Engine started with relaxed "
                                    "drafting (--relaxed-drafting)");
    }
    return resolved;
}

} // namespace ninfer::runtime
