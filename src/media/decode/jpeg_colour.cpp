#include "media/decode/jpeg_colour.h"

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace ninfer::media::decode {
namespace {

// libjpeg's YCbCr to RGB conversion (jdcolor.c): 16-bit fixed point, rounded.
constexpr int kScaleBits     = 16;
constexpr std::int32_t kHalf = 1 << (kScaleBits - 1);

constexpr std::int32_t fix(double x) { return static_cast<std::int32_t>(x * 65536.0 + 0.5); }

std::uint8_t clamp_sample(int value) {
    return static_cast<std::uint8_t>(std::clamp(value, 0, 255));
}

void convert_row(const std::uint8_t* luma, const std::uint8_t* cb, const std::uint8_t* cr,
                 int width, std::uint8_t* rgb) {
    for (int x = 0; x < width; ++x) {
        const int y = luma[x];
        const int b = cb[x] - 128;
        const int r = cr[x] - 128;
        rgb[3 * x]  = clamp_sample(y + ((fix(1.40200) * r + kHalf) >> kScaleBits));
        rgb[3 * x + 1] =
            clamp_sample(y + ((-fix(0.34414) * b + kHalf - fix(0.71414) * r) >> kScaleBits));
        rgb[3 * x + 2] = clamp_sample(y + ((fix(1.77200) * b + kHalf) >> kScaleBits));
    }
}

// Doubles a row of `count` samples, each output weighting its nearer input 3 to 1 over the next.
// `shift` undoes that weight and any the inputs already carry; `left` and `right` are libjpeg's
// alternating rounding terms (jdsample.c, h2v1_fancy_upsample and h2v2_fancy_upsample).
void double_width(const int* in, int count, int shift, int left, int right, std::uint8_t* out) {
    const auto put = [&](int at, int value) {
        out[at] = static_cast<std::uint8_t>(value >> shift);
    };
    put(0, in[0] * 4 + left);
    put(1, in[0] * 3 + in[1] + right);
    for (int x = 1; x < count - 1; ++x) {
        put(2 * x, in[x] * 3 + in[x - 1] + left);
        put(2 * x + 1, in[x] * 3 + in[x + 1] + right);
    }
    put(2 * count - 2, in[count - 1] * 3 + in[count - 2] + left);
    put(2 * count - 1, in[count - 1] * 4 + right);
}

// One chroma plane, read a full-resolution row at a time.
class ChromaRows {
public:
    ChromaRows(const std::uint8_t* plane, int stride, int width, int height, bool halved_x,
               bool halved_y)
        : plane_(plane), stride_(stride), width_(halved_x ? (width + 1) / 2 : width),
          height_(halved_y ? (height + 1) / 2 : height), halved_x_(halved_x), halved_y_(halved_y),
          // libjpeg repeats samples instead of filtering when a halved row is this narrow.
          filter_(!halved_x || width_ > 2), sums_(static_cast<std::size_t>(width_)),
          out_(static_cast<std::size_t>(width_) * 2U) {}

    const std::uint8_t* row(int y) {
        if (!halved_x_ && !halved_y_) { return source(y); }
        const std::uint8_t* near_row = source(halved_y_ ? y / 2 : y);
        if (!filter_) {
            for (int x = 0; x < width_; ++x) { out_[2 * x] = out_[2 * x + 1] = near_row[x]; }
            return out_.data();
        }
        if (!halved_y_) {
            for (int x = 0; x < width_; ++x) { sums_[x] = near_row[x]; }
            double_width(sums_.data(), width_, 2, 1, 2, out_.data());
            return out_.data();
        }
        // The nearer chroma row counts three times, the next nearest (above for an even row, below
        // for an odd one) once; the first and last rows stand in for the missing neighbours.
        const bool upper            = y % 2 == 0;
        const std::uint8_t* far_row = source(std::clamp(y / 2 + (upper ? -1 : 1), 0, height_ - 1));
        if (!halved_x_) {
            const int round = upper ? 1 : 2;
            for (int x = 0; x < width_; ++x) {
                out_[x] = static_cast<std::uint8_t>((near_row[x] * 3 + far_row[x] + round) >> 2);
            }
            return out_.data();
        }
        for (int x = 0; x < width_; ++x) { sums_[x] = near_row[x] * 3 + far_row[x]; }
        double_width(sums_.data(), width_, 4, 8, 7, out_.data());
        return out_.data();
    }

private:
    const std::uint8_t* source(int y) const {
        return plane_ + static_cast<std::ptrdiff_t>(y) * stride_;
    }

    const std::uint8_t* plane_;
    int stride_;
    int width_;
    int height_;
    bool halved_x_;
    bool halved_y_;
    bool filter_;
    std::vector<int> sums_;
    std::vector<std::uint8_t> out_;
};

} // namespace

bool jpeg_to_rgb(const AVFrame& frame, std::uint8_t* rgb) {
    const int width             = frame.width;
    const int height            = frame.height;
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 3U;
    const auto luma             = [&](int y) {
        return frame.data[0] + static_cast<std::ptrdiff_t>(y) * frame.linesize[0];
    };
    bool halved_x = false;
    bool halved_y = false;
    switch (frame.format) {
    case AV_PIX_FMT_GRAY8:
        for (int y = 0; y < height; ++y, rgb += row_bytes) {
            const std::uint8_t* source = luma(y);
            for (int x = 0; x < width; ++x) { std::memset(rgb + 3 * x, source[x], 3); }
        }
        return true;
    case AV_PIX_FMT_YUVJ444P:
        break;
    case AV_PIX_FMT_YUVJ422P:
        halved_x = true;
        break;
    case AV_PIX_FMT_YUVJ440P:
        halved_y = true;
        break;
    case AV_PIX_FMT_YUVJ420P:
        halved_x = halved_y = true;
        break;
    default:
        return false;
    }
    ChromaRows cb(frame.data[1], frame.linesize[1], width, height, halved_x, halved_y);
    ChromaRows cr(frame.data[2], frame.linesize[2], width, height, halved_x, halved_y);
    for (int y = 0; y < height; ++y, rgb += row_bytes) {
        convert_row(luma(y), cb.row(y), cr.row(y), width, rgb);
    }
    return true;
}

} // namespace ninfer::media::decode
