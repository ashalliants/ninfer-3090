#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::media::decode {

enum class ErrorKind {
    BudgetExceeded,
    InvalidInput,
};

class Error final : public std::runtime_error {
public:
    Error(ErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] ErrorKind kind() const noexcept { return kind_; }

private:
    ErrorKind kind_;
};

struct Policy {
    std::size_t max_bytes                  = 256ULL << 20;
    std::uint64_t max_decoded_pixels       = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t max_decoded_video_pixels = 128ULL * 1024ULL * 1024ULL;
    int max_video_source_frames            = 100'000;
    double max_video_duration_seconds      = 600.0;
    std::function<void()> checkpoint;
};

struct Image {
    int width  = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;
};

struct ImageInfo {
    int width  = 0;
    int height = 0;
};

struct Video {
    int width        = 0;
    int height       = 0;
    int total_frames = 0;
    double fps       = 0.0;
    double duration  = 0.0;
    std::vector<int> indices;
    std::vector<Image> frames;
};

struct VideoInfo {
    int width          = 0;
    int height         = 0;
    int total_frames   = 0;
    int sampled_frames = 0;
    double fps         = 0.0;
    double duration    = 0.0;
    std::vector<int> indices;
};

// Exact display geometry without RGB conversion. Image probing reads the size from the file
// header for still PNG, JPEG, WebP, GIF and binary PGM/PPM it can account for completely
// (inspect_image_header), and otherwise decodes the first displayed frame, so codec crop and
// orientation match decode_image() either way. Video probing walks the selected frame
// sequence so frame-count, truncation, pixel-budget, crop, and sampling semantics match
// decode_video(), but it does not materialize RGB frames.
ImageInfo inspect_image(std::span<const std::uint8_t> bytes, const Policy& policy);
// The header-only half of inspect_image(): its result for files it can read without decoding,
// nullopt for the rest. Throws what inspect_image() throws for the same file (byte limit, pixel
// budget).
std::optional<ImageInfo> inspect_image_header(std::span<const std::uint8_t> bytes,
                                              const Policy& policy);
// The decoding half of inspect_image(): always opens the file with FFmpeg. The reference the
// header reader is tested against.
ImageInfo inspect_image_decoded(std::span<const std::uint8_t> bytes, const Policy& policy);
VideoInfo inspect_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                        double target_fps, int min_frames, int max_frames);

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy);
Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames);

} // namespace ninfer::media::decode
