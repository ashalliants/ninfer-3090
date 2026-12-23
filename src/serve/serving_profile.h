#pragma once

// The measured settings a model is served with when its user names none (ninfer-serve --profile):
// lanes, context, KV format, speculation, vision, host cache and sampling guard, by what the model
// file holds, the card and the platform. docs/maintainer/launcher-profiles.md has the measurements
// behind each value.
//
// The settings are ordinary options placed before every other source, so anything a --config file
// or the command line names wins, and the option parser checks them like any other.

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::serve {

enum class ServedModel : std::uint8_t {
    Qwen27B,      // Qwen3.8-27B and Qwen3.6-27B
    Qwen27BNvfp4, // Qwen3.8-27B from NVIDIA's NVFP4 QAD weights
    Qwen35BMoe,   // Qwen3.6-35B-A3B
    FlashNext,    // Qwen3.8-Flash-Next
    Qwen4_35B,    // Qwen4-35B-A3B
    Glimmer,      // Muse Glimmer 1.5
    NemoChonk,
};

// What the settings depend on in a model file and beside it.
struct ArtifactFacts {
    ServedModel model = ServedModel::Qwen27B;
    std::string name; // for messages
    bool mtp        = false;
    bool dflash2    = false;
    bool vision     = false;
    bool draft_head = false; // a reduced head for drafting (--lm-head-draft)
    // The bigger of the model's builds: Flash-Next's 3-bit ones, whose experts do not all fit in
    // RAM beside the OS on a 64 GB machine, and Qwen4-35B-A3B's Q8_0, whose experts no 24 GB card
    // holds.
    bool large_experts = false;
    bool iq4_experts   = false; // Qwen4-35B-A3B's UD-IQ4_XS build
    std::filesystem::path
        draft_model; // the DFlash2 release beside the model (Qwen4-35B-A3B); empty: none
    std::filesystem::path
        ngram_volume; // a volume beside the model that is not <model>.ngram; empty: none
};

// Empty for a model without measured settings.
[[nodiscard]] std::optional<ArtifactFacts> describe_artifact(const artifact::Directory& directory);
// The same with what lies beside the file. Throws for a file that cannot be read.
[[nodiscard]] std::optional<ArtifactFacts> describe_artifact(const std::filesystem::path& path);

// Whether the model file, or the DFlash2 release beside it, holds the drafter --spec `method` needs. True for a method
// that needs none, or that the option parser refuses. Throws for a file that cannot be read.
[[nodiscard]] bool has_drafter(const std::filesystem::path& path, std::string_view method);

struct ServingHost {
    bool volta           = false; // the sm_70 build
    bool windows         = false; // the desktop holds VRAM
    unsigned cpu_threads = 0;
};

// This build and machine.
[[nodiscard]] ServingHost this_host();

// The options a user gave, named without dashes: the last value of each, empty for a switch.
struct GivenOptions {
    std::map<std::string, std::string, std::less<>> values;
    std::set<std::string, std::less<>> dropped; // --no-<option>: keep the server's own default

    [[nodiscard]] bool has(std::string_view option) const {
        return values.find(option) != values.end();
    }

    [[nodiscard]] std::string value_or(std::string_view option, std::string fallback) const;
};

// What ServeOptions::setting_sources names them by.
inline constexpr const char* kTunedSettingsSource = "tuned settings";

// --profile: Auto uses the tuned settings unless an option given shapes the engine
// (keeps_tuned_settings).
enum class ProfileMode : std::uint8_t { Auto, Tuned, None };

struct ProfileSetting {
    std::string option; // without dashes
    std::string value;  // empty for a switch
    friend bool operator==(const ProfileSetting&, const ProfileSetting&) = default;
};

// Whether the settings were measured with this build of the model on this card. --profile auto
// leaves the others alone; --profile tuned uses the nearest there are.
[[nodiscard]] bool measured_on(const ArtifactFacts& artifact, const ServingHost& host);

// The settings for `artifact` that `given` neither names nor drops, fitted to what it does name.
[[nodiscard]] std::vector<ProfileSetting>
tuned_settings(const ArtifactFacts& artifact, const ServingHost& host, const GivenOptions& given);

// Whether --no-<option> drops a tuned setting.
[[nodiscard]] bool droppable_setting(std::string_view option);

// Whether `option` leaves the engine's shape alone (address, keys, logs, request defaults, files to
// load), so naming it does not turn the tuned settings off under --profile auto.
[[nodiscard]] bool keeps_tuned_settings(std::string_view option);

} // namespace ninfer::serve
