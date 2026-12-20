#pragma once

#include <cstdint>
#include <optional>

namespace ninfer::ops {

/**
 * The registered DFlash drafter norm/RoPE profiles of the fused D128 drafter Ops (rmsnorm_rope,
 * context_kv_materialize): the per-head RMSNorm epsilon and the full-head split-half RoPE theta.
 * Qwen3.5's drafters use eps 1e-6 and theta 1e7; Muse Glimmer's uses eps 1e-5 and theta 5e5.
 */
enum class DraftRopeProfile : std::uint8_t { Qwen3_5 = 0, Glimmer = 1 };

struct DraftRopeConstants {
    float epsilon;
    float theta;
};

[[nodiscard]] constexpr DraftRopeConstants draft_rope_constants(DraftRopeProfile profile) noexcept {
    return profile == DraftRopeProfile::Glimmer ? DraftRopeConstants{1.0e-5F, 5.0e5F}
                                                : DraftRopeConstants{1.0e-6F, 1.0e7F};
}

/// The registered profile a drafter's (epsilon, theta) pair names, or none.
[[nodiscard]] constexpr std::optional<DraftRopeProfile> draft_rope_profile(float epsilon,
                                                                          float theta) noexcept {
    for (const auto profile : {DraftRopeProfile::Qwen3_5, DraftRopeProfile::Glimmer}) {
        const auto constants = draft_rope_constants(profile);
        if (constants.epsilon == epsilon && constants.theta == theta) { return profile; }
    }
    return std::nullopt;
}

} // namespace ninfer::ops
