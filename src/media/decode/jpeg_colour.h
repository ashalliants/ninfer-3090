#pragma once

#include <cstdint>

struct AVFrame;

namespace ninfer::media::decode {

// Converts a decoded JPEG frame to tightly packed RGB24 the way libjpeg does: triangle-filtered
// ("fancy") chroma upsampling and its fixed-point YCbCr conversion. Pillow, which the models' own
// image processors decode with, gives the same pixels up to the inverse DCT's rounding (within 3
// levels, on a few samples in a hundred). Returns false, writing nothing, for a layout
// it does not cover (CMYK, RGB or 4:1:1 JPEG), which the caller converts with swscale.
[[nodiscard]] bool jpeg_to_rgb(const AVFrame& frame, std::uint8_t* rgb);

} // namespace ninfer::media::decode
