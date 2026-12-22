#pragma once

#include <string_view>

namespace ninfer::models {

// Qwen4Exp is Qwen3.8-Flash-Next (models/qwen4_exp): its own model, Program and Engine core. Dsv4 is
// DeepSeek-V4.1-Flash (models/dsv4), likewise; it has no resolve_architecture entry because its
// artifact is recognised by models::dsv4::is_dsv4, not by the Qwen3.5 config reader. Glimmer is Meta's Muse
// Glimmer 1.5 (docs/maintainer/glimmer-model.md): a dense decoder run by the Qwen3.5 Program, sliding-window
// attention layers in place of GDN. Nanbeige is Nanbeige4.3-3B (models/nanbeige), its own model, Program and
// Engine core.
enum class Architecture { Qwen3_5, Qwen3_5Moe, Qwen4Exp, Dsv4, Glimmer, NemoChonk, Nanbeige, MiniCPM5 };

[[nodiscard]] Architecture resolve_architecture(std::string_view architecture,
                                                std::string_view model_type);
[[nodiscard]] std::string_view architecture_name(Architecture architecture) noexcept;

} // namespace ninfer::models
