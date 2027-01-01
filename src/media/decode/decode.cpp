#include "media/decode/decode.h"
#include "media/decode/jpeg_colour.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::media::decode {
namespace {

std::string av_error(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(code, text.data(), text.size());
    return text.data();
}

[[noreturn]] void throw_invalid_media(std::string message) {
    throw Error(ErrorKind::InvalidInput, std::move(message));
}

void validate_input(std::span<const std::uint8_t> bytes, const Policy& policy) {
    if (policy.max_bytes == 0) { throw std::invalid_argument("media byte limit must be positive"); }
    if (bytes.empty()) { throw_invalid_media("media bytes are empty"); }
    if (bytes.size() > policy.max_bytes) {
        throw Error(ErrorKind::BudgetExceeded, "media bytes exceed byte limit");
    }
}

// The JPEG EXIF orientation tag, or nullopt when the file has none this parser can read (not a
// JPEG, no Exif APP1 in the first MiB, or a malformed one). An out-of-range value reads as 1.
std::optional<int> exif_orientation_tag(std::span<const std::uint8_t> bytes) {
    constexpr std::size_t limit = 1ULL << 20;
    bytes                       = bytes.first(std::min(limit, bytes.size()));
    if (bytes.size() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8) { return std::nullopt; }
    auto be16 = [&](std::size_t offset) {
        return static_cast<std::uint16_t>((bytes[offset] << 8U) | bytes[offset + 1]);
    };
    std::size_t marker = 2;
    while (marker + 4 <= bytes.size()) {
        if (bytes[marker] != 0xff) { break; }
        const std::uint8_t kind = bytes[marker + 1];
        if (kind == 0xda || kind == 0xd9) { break; }
        const std::uint16_t length = be16(marker + 2);
        if (length < 2 || marker + 2 + length > bytes.size()) { break; }
        const std::size_t payload      = marker + 4;
        const std::size_t payload_size = length - 2;
        if (kind == 0xe1 && payload_size >= 14 &&
            std::memcmp(bytes.data() + payload, "Exif\0\0", 6) == 0) {
            const std::size_t tiff = payload + 6;
            const bool little      = bytes[tiff] == 'I' && bytes[tiff + 1] == 'I';
            const bool big         = bytes[tiff] == 'M' && bytes[tiff + 1] == 'M';
            if (!little && !big) { return std::nullopt; }
            auto u16 = [&](std::size_t offset) -> std::uint16_t {
                if (offset + 2 > bytes.size()) { return 0; }
                return little ? static_cast<std::uint16_t>(bytes[offset] | bytes[offset + 1] << 8U)
                              : static_cast<std::uint16_t>(bytes[offset] << 8U | bytes[offset + 1]);
            };
            auto u32 = [&](std::size_t offset) -> std::uint32_t {
                if (offset + 4 > bytes.size()) { return 0; }
                if (little) {
                    return static_cast<std::uint32_t>(bytes[offset]) |
                           static_cast<std::uint32_t>(bytes[offset + 1]) << 8U |
                           static_cast<std::uint32_t>(bytes[offset + 2]) << 16U |
                           static_cast<std::uint32_t>(bytes[offset + 3]) << 24U;
                }
                return static_cast<std::uint32_t>(bytes[offset]) << 24U |
                       static_cast<std::uint32_t>(bytes[offset + 1]) << 16U |
                       static_cast<std::uint32_t>(bytes[offset + 2]) << 8U |
                       static_cast<std::uint32_t>(bytes[offset + 3]);
            };
            if (u16(tiff + 2) != 42) { return std::nullopt; }
            const std::size_t ifd = tiff + u32(tiff + 4);
            if (ifd + 2 > bytes.size()) { return std::nullopt; }
            const std::uint16_t count = u16(ifd);
            for (std::uint16_t i = 0; i < count; ++i) {
                const std::size_t entry = ifd + 2 + static_cast<std::size_t>(i) * 12;
                if (entry + 12 > bytes.size()) { return std::nullopt; }
                if (u16(entry) == 0x0112 && u16(entry + 2) == 3 && u32(entry + 4) == 1) {
                    const int orientation = u16(entry + 8);
                    return orientation >= 1 && orientation <= 8 ? orientation : 1;
                }
            }
            return std::nullopt;
        }
        marker += 2 + length;
    }
    return std::nullopt;
}

int exif_orientation(std::span<const std::uint8_t> bytes) {
    return exif_orientation_tag(bytes).value_or(1);
}

struct BufferCursor {
    const std::uint8_t* data = nullptr;
    std::size_t size         = 0;
    std::size_t offset       = 0;
};

int read_packet(void* opaque, std::uint8_t* output, int size) {
    auto& cursor = *static_cast<BufferCursor*>(opaque);
    if (cursor.offset == cursor.size) { return AVERROR_EOF; }
    const std::size_t amount =
        std::min<std::size_t>(static_cast<std::size_t>(size), cursor.size - cursor.offset);
    std::memcpy(output, cursor.data + cursor.offset, amount);
    cursor.offset += amount;
    return static_cast<int>(amount);
}

class AvImageBuffer {
public:
    AvImageBuffer(int width, int height, AVPixelFormat format) {
        constexpr int alignment = 64;
        const int rc =
            av_image_alloc(data_.data(), linesize_.data(), width, height, format, alignment);
        if (rc == AVERROR(ENOMEM)) { throw std::bad_alloc(); }
        if (rc < 0) {
            throw std::runtime_error("failed to allocate media conversion buffer: " + av_error(rc));
        }
    }

    ~AvImageBuffer() { av_freep(data_.data()); }

    AvImageBuffer(const AvImageBuffer&)            = delete;
    AvImageBuffer& operator=(const AvImageBuffer&) = delete;

    [[nodiscard]] std::uint8_t* const* data() const noexcept { return data_.data(); }

    [[nodiscard]] const int* linesize() const noexcept { return linesize_.data(); }

private:
    std::array<std::uint8_t*, 4> data_{};
    std::array<int, 4> linesize_{};
};

std::int64_t seek_packet(void* opaque, std::int64_t offset, int whence) {
    auto& cursor = *static_cast<BufferCursor*>(opaque);
    if (whence == AVSEEK_SIZE) { return static_cast<std::int64_t>(cursor.size); }
    const int base_kind = whence & ~AVSEEK_FORCE;
    std::int64_t base   = 0;
    if (base_kind == SEEK_CUR) {
        base = static_cast<std::int64_t>(cursor.offset);
    } else if (base_kind == SEEK_END) {
        base = static_cast<std::int64_t>(cursor.size);
    } else if (base_kind != SEEK_SET) {
        return AVERROR(EINVAL);
    }
    if (offset < -base || base + offset < 0 ||
        static_cast<std::uint64_t>(base + offset) > cursor.size) {
        return AVERROR(EINVAL);
    }
    cursor.offset = static_cast<std::size_t>(base + offset);
    return static_cast<std::int64_t>(cursor.offset);
}

// What FFmpeg itself refuses to allocate a frame for. A codec pads its frames to whole blocks, so this leaves room
// above the limit; the frame's own size is checked against the limit exactly.
std::int64_t codec_pixel_limit(std::uint64_t max_decoded_pixels) {
    constexpr std::uint64_t kMaximum = std::numeric_limits<int>::max(); // FFmpeg's default
    constexpr std::uint64_t kPadding = 1ULL << 20U;
    if (max_decoded_pixels > kMaximum / 2) { return kMaximum; }
    return static_cast<std::int64_t>(std::min(kMaximum, max_decoded_pixels + max_decoded_pixels / 4 + kPadding));
}

// One option dictionary for each stream, as avformat_find_stream_info takes them.
class StreamOptions {
public:
    StreamOptions(unsigned int streams, std::int64_t max_pixels) : options_(streams) {
        for (AVDictionary*& option : options_) { av_dict_set_int(&option, "max_pixels", max_pixels, 0); }
    }
    ~StreamOptions() {
        for (AVDictionary*& option : options_) { av_dict_free(&option); }
    }
    StreamOptions(const StreamOptions&)            = delete;
    StreamOptions& operator=(const StreamOptions&) = delete;

    [[nodiscard]] AVDictionary** data() noexcept { return options_.empty() ? nullptr : options_.data(); }

private:
    std::vector<AVDictionary*> options_;
};

class Decoder {
public:
    Decoder(std::span<const std::uint8_t> input, std::uint64_t max_decoded_pixels)
        : max_decoded_pixels_(max_decoded_pixels) {
        try {
            format_ = avformat_alloc_context();
            if (format_ == nullptr) { throw std::bad_alloc(); }
            cursor_              = BufferCursor{input.data(), input.size(), 0};
            std::uint8_t* buffer = static_cast<std::uint8_t*>(av_malloc(32'768));
            if (buffer == nullptr) { throw std::bad_alloc(); }
            io_ =
                avio_alloc_context(buffer, 32'768, 0, &cursor_, read_packet, nullptr, seek_packet);
            if (io_ == nullptr) {
                av_free(buffer);
                throw std::bad_alloc();
            }
            format_->pb = io_;
            format_->flags |= AVFMT_FLAG_CUSTOM_IO;
            AVFormatContext* raw = format_;
            int rc               = avformat_open_input(&raw, nullptr, nullptr, nullptr);
            format_              = raw;
            if (rc < 0) { throw_invalid_media("failed to open media: " + av_error(rc)); }
            // Inspecting a stream may decode a frame of it, so the limit goes to that decoder too.
            StreamOptions options(format_->nb_streams, codec_pixel_limit(max_decoded_pixels));
            if ((rc = avformat_find_stream_info(format_, options.data())) < 0) {
                throw_invalid_media("failed to inspect media: " + av_error(rc));
            }
            stream_index_ = av_find_best_stream(format_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
            if (stream_index_ < 0) { throw_invalid_media("media has no decodable video stream"); }
            stream_              = format_->streams[stream_index_];
            if (stream_->codecpar->width > 0 && stream_->codecpar->height > 0 &&
                static_cast<std::uint64_t>(stream_->codecpar->width) *
                        static_cast<std::uint64_t>(stream_->codecpar->height) >
                    max_decoded_pixels) {
                throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
            }
            const AVCodec* codec = avcodec_find_decoder(stream_->codecpar->codec_id);
            if (codec == nullptr) { throw_invalid_media("media codec is not supported"); }
            codec_ = avcodec_alloc_context3(codec);
            if (codec_ == nullptr) { throw std::bad_alloc(); }
            if ((codec->capabilities & AV_CODEC_CAP_DR1) != 0) {
                // This codec asks for each frame's buffer, so the refusal can say why.
                codec_->opaque      = this;
                codec_->get_buffer2 = limited_buffer;
            } else {
                codec_->max_pixels = codec_pixel_limit(max_decoded_pixels);
            }
            if ((rc = avcodec_parameters_to_context(codec_, stream_->codecpar)) < 0 ||
                (rc = avcodec_open2(codec_, codec, nullptr)) < 0) {
                throw_invalid_media("failed to open media codec: " + av_error(rc));
            }
            packet_ = av_packet_alloc();
            frame_  = av_frame_alloc();
            if (packet_ == nullptr || frame_ == nullptr) { throw std::bad_alloc(); }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Decoder() { cleanup(); }

    Decoder(const Decoder&)            = delete;
    Decoder& operator=(const Decoder&) = delete;

    [[nodiscard]] AVStream* stream() const noexcept { return stream_; }

    [[nodiscard]] double duration_seconds() const noexcept {
        if (stream_->duration > 0) {
            return static_cast<double>(stream_->duration) * av_q2d(stream_->time_base);
        }
        if (format_->duration > 0) { return static_cast<double>(format_->duration) / AV_TIME_BASE; }
        return 0.0;
    }

    template <typename Callback>
    void frames(Callback&& callback) {
        int index    = 0;
        auto receive = [&] {
            while (true) {
                const int rc = avcodec_receive_frame(codec_, frame_);
                check_budget();
                if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) { return true; }
                if (rc < 0) {
                    throw_invalid_media("failed to decode media frame: " + av_error(rc));
                }
                if (frame_->crop_top != 0 || frame_->crop_bottom != 0 || frame_->crop_left != 0 ||
                    frame_->crop_right != 0) {
                    const int crop = av_frame_apply_cropping(frame_, 0);
                    if (crop < 0) {
                        throw_invalid_media("failed to apply media display crop: " +
                                            av_error(crop));
                    }
                }
                const bool keep_decoding = callback(index++, frame_);
                av_frame_unref(frame_);
                if (!keep_decoding) { return false; }
            }
        };
        while (true) {
            const int rc = av_read_frame(format_, packet_);
            if (rc == AVERROR_EOF) { break; }
            if (rc < 0) { throw_invalid_media("failed while reading media: " + av_error(rc)); }
            if (packet_->stream_index == stream_index_) {
                const int send = avcodec_send_packet(codec_, packet_);
                check_budget();
                if (send < 0 && send != AVERROR(EAGAIN)) {
                    av_packet_unref(packet_);
                    throw_invalid_media("failed to submit media packet: " + av_error(send));
                }
                if (!receive()) {
                    av_packet_unref(packet_);
                    return;
                }
            }
            av_packet_unref(packet_);
        }
        const int flush = avcodec_send_packet(codec_, nullptr);
        check_budget();
        if (flush < 0 && flush != AVERROR_EOF) {
            throw_invalid_media("failed to flush media decoder: " + av_error(flush));
        }
        (void)receive();
    }

    Image rgb(const AVFrame* frame, int orientation, bool composite_alpha = false) {
        const int width  = frame->width;
        const int height = frame->height;
        if (width <= 0 || height <= 0) {
            throw_invalid_media("decoded media dimensions are invalid");
        }
        if (static_cast<std::uint64_t>(width) * height > max_decoded_pixels_) {
            throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
        }
        Image out;
        out.width  = width;
        out.height = height;
        if (codec_->codec_id == AV_CODEC_ID_MJPEG) {
            out.rgb.resize(static_cast<std::size_t>(width) * height * 3);
            if (jpeg_to_rgb(*frame, out.rgb.data())) {
                return oriented(std::move(out), orientation);
            }
        }
        const AVPixFmtDescriptor* descriptor =
            av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        const bool alpha = composite_alpha && descriptor != nullptr &&
                           (descriptor->flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
        const AVPixelFormat destination_format = alpha ? AV_PIX_FMT_RGBA : AV_PIX_FMT_RGB24;
        AvImageBuffer converted(width, height, destination_format);
        sws_ = sws_getCachedContext(sws_, width, height, static_cast<AVPixelFormat>(frame->format),
                                    width, height, destination_format, SWS_POINT, nullptr, nullptr,
                                    nullptr);
        if (sws_ == nullptr) { throw std::runtime_error("failed to create media color converter"); }
        const int rows = sws_scale(sws_, frame->data, frame->linesize, 0, height, converted.data(),
                                   converted.linesize());
        if (rows != height) { throw std::runtime_error("failed to convert media frame to RGB"); }
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        out.rgb.resize(pixels * 3);
        if (!alpha) {
            const std::size_t row_bytes = static_cast<std::size_t>(width) * 3;
            for (int y = 0; y < height; ++y) {
                std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * row_bytes,
                            converted.data()[0] +
                                static_cast<std::size_t>(y) * converted.linesize()[0],
                            row_bytes);
            }
        } else {
            for (int y = 0; y < height; ++y) {
                const std::uint8_t* source =
                    converted.data()[0] + static_cast<std::size_t>(y) * converted.linesize()[0];
                std::uint8_t* destination =
                    out.rgb.data() + static_cast<std::size_t>(y) * width * 3;
                for (int x = 0; x < width; ++x) {
                    const int a = source[4 * x + 3];
                    for (int c = 0; c < 3; ++c) {
                        destination[3 * x + c] = static_cast<std::uint8_t>(
                            ((255 - a) * 255 + a * source[4 * x + c] + 127) / 255);
                    }
                }
            }
        }
        return oriented(std::move(out), orientation);
    }

private:
    static Image oriented(Image out, int orientation) {
        if (orientation == 1) { return out; }
        const int width  = out.width;
        const int height = out.height;
        Image rotated;
        const bool swap = orientation >= 5;
        rotated.width   = swap ? height : width;
        rotated.height  = swap ? width : height;
        rotated.rgb.resize(out.rgb.size());
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int rx = 0;
                int ry = 0;
                if (orientation == 2) {
                    rx = width - 1 - x;
                    ry = y;
                } else if (orientation == 3) {
                    rx = width - 1 - x;
                    ry = height - 1 - y;
                } else if (orientation == 4) {
                    rx = x;
                    ry = height - 1 - y;
                } else if (orientation == 5) {
                    rx = y;
                    ry = x;
                } else if (orientation == 6) {
                    rx = height - 1 - y;
                    ry = x;
                } else if (orientation == 7) {
                    rx = height - 1 - y;
                    ry = width - 1 - x;
                } else { // orientation 8
                    rx = y;
                    ry = width - 1 - x;
                }
                const std::size_t src = (static_cast<std::size_t>(y) * width + x) * 3;
                const std::size_t dst_index =
                    (static_cast<std::size_t>(ry) * rotated.width + rx) * 3;
                std::copy_n(out.rgb.data() + src, 3, rotated.rgb.data() + dst_index);
            }
        }
        return rotated;
    }

private:
    static int limited_buffer(AVCodecContext* codec, AVFrame* frame, int flags) {
        auto& decoder = *static_cast<Decoder*>(codec->opaque);
        if (static_cast<std::int64_t>(frame->width) * frame->height >
            codec_pixel_limit(decoder.max_decoded_pixels_)) {
            decoder.over_budget_ = true;
            return AVERROR(EINVAL);
        }
        return avcodec_default_get_buffer2(codec, frame, flags);
    }

    void check_budget() const {
        if (over_budget_) {
            throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
        }
    }

    void cleanup() noexcept {
        sws_freeContext(sws_);
        sws_ = nullptr;
        av_frame_free(&frame_);
        av_packet_free(&packet_);
        avcodec_free_context(&codec_);
        if (format_ != nullptr) { avformat_close_input(&format_); }
        if (io_ != nullptr) {
            // The context does not own its buffer, which FFmpeg may have replaced since.
            av_freep(&io_->buffer);
            avio_context_free(&io_);
        }
    }

    AVFormatContext* format_ = nullptr;
    AVIOContext* io_         = nullptr;
    AVCodecContext* codec_   = nullptr;
    AVPacket* packet_        = nullptr;
    AVFrame* frame_          = nullptr;
    AVStream* stream_        = nullptr;
    SwsContext* sws_         = nullptr;
    BufferCursor cursor_;
    int stream_index_                 = -1;
    std::uint64_t max_decoded_pixels_ = 0;
    bool over_budget_                 = false; // a frame above the limit was refused its buffer
};

// Whole degrees within a turn; a file may give any number, or none.
int whole_degrees(double value) {
    return std::isfinite(value) ? static_cast<int>(std::nearbyint(std::fmod(value, 360.0))) : 0;
}

int rotation_of(const AVStream* stream) {
    int rotation                 = 0;
    const AVDictionaryEntry* tag = av_dict_get(stream->metadata, "rotate", nullptr, 0);
    if (tag != nullptr) {
        rotation = whole_degrees(std::strtod(tag->value, nullptr));
    }
    const AVPacketSideData* side =
        av_packet_side_data_get(stream->codecpar->coded_side_data,
                                stream->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
    if (side != nullptr && side->size >= 9 * sizeof(std::int32_t)) {
        rotation = whole_degrees(
            -av_display_rotation_get(reinterpret_cast<const std::int32_t*>(side->data)));
    }
    rotation %= 360;
    if (rotation < 0) { rotation += 360; }
    if (rotation == 89 || rotation == 91) { rotation = 90; }
    if (rotation == 179 || rotation == 181) { rotation = 180; }
    if (rotation == 269 || rotation == 271) { rotation = 270; }
    return rotation == 90 || rotation == 180 || rotation == 270 ? rotation : 0;
}

int orientation_from_rotation(int rotation) {
    if (rotation == 90) { return 6; }
    if (rotation == 180) { return 3; }
    if (rotation == 270) { return 8; }
    return 1;
}

ImageInfo frame_info(const AVFrame* frame, int orientation, std::uint64_t max_decoded_pixels) {
    const int width  = frame->width;
    const int height = frame->height;
    if (width <= 0 || height <= 0) { throw_invalid_media("decoded media dimensions are invalid"); }
    if (static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) >
        max_decoded_pixels) {
        throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
    }
    const bool swap = orientation >= 5;
    return ImageInfo{.width = swap ? height : width, .height = swap ? width : height};
}

double fps_of(const AVStream* stream) {
    double fps = av_q2d(stream->avg_frame_rate);
    if (!(fps > 0.0) || !std::isfinite(fps)) { fps = av_q2d(stream->r_frame_rate); }
    return fps > 0.0 && std::isfinite(fps) ? fps : 24.0;
}

int count_frames(std::span<const std::uint8_t> input, const Policy& policy) {
    Decoder decoder(input, policy.max_decoded_pixels);
    int count = 0;
    decoder.frames([&](int index, const AVFrame*) {
        if (policy.checkpoint) { policy.checkpoint(); }
        count = index + 1;
        if (count > policy.max_video_source_frames) {
            throw Error(ErrorKind::BudgetExceeded,
                        "video source frame count exceeds processor limit");
        }
        return true;
    });
    return count;
}

std::vector<int> sample_indices(int total, double source_fps, double target_fps, int min_frames,
                                int max_frames) {
    if (total <= 0 || source_fps <= 0.0 || target_fps <= 0.0 || min_frames <= 0 ||
        max_frames < min_frames) {
        throw std::invalid_argument("invalid video sampling configuration");
    }
    // Bounded before the conversion: a source rate near zero gives a number no int holds.
    int count = static_cast<int>(std::min(static_cast<double>(total) / source_fps * target_fps,
                                          static_cast<double>(max_frames)));
    count     = std::min({std::max(count, min_frames), max_frames, total});
    std::vector<int> indices(static_cast<std::size_t>(count));
    if (count == 1) {
        indices[0] = 0;
        return indices;
    }
    for (int i = 0; i < count; ++i) {
        const double value                   = static_cast<double>(i) * (total - 1) / (count - 1);
        indices[static_cast<std::size_t>(i)] = static_cast<int>(std::nearbyint(value));
    }
    return indices;
}

struct VideoPlan {
    int total_frames   = 0;
    int minimum_frames = 0;
    double fps         = 0.0;
    double duration    = 0.0;
    int orientation    = 1;
    std::vector<int> indices;
};

VideoPlan make_video_plan(std::span<const std::uint8_t> bytes, const Policy& policy,
                          double target_fps, int min_frames, int max_frames) {
    Decoder probe(bytes, policy.max_decoded_pixels);
    VideoPlan plan;
    plan.fps          = fps_of(probe.stream());
    plan.total_frames = probe.stream()->nb_frames > 0 &&
                                probe.stream()->nb_frames <= std::numeric_limits<int>::max()
                            ? static_cast<int>(probe.stream()->nb_frames)
                            : 0;
    plan.duration     = probe.duration_seconds();
    if (plan.duration > policy.max_video_duration_seconds) {
        throw Error(ErrorKind::BudgetExceeded, "video duration exceeds processor limit");
    }
    if (plan.total_frames == 0 && plan.duration > 0.0) {
        const double frames = std::nearbyint(plan.duration * plan.fps);
        if (frames > policy.max_video_source_frames) {
            throw Error(ErrorKind::BudgetExceeded, "video source frame count exceeds processor limit");
        }
        plan.total_frames = static_cast<int>(frames);
    }
    if (plan.total_frames == 0) { plan.total_frames = count_frames(bytes, policy); }
    if (plan.total_frames == 0) { throw_invalid_media("video contains no decoded frame"); }
    if (plan.total_frames > policy.max_video_source_frames) {
        throw Error(ErrorKind::BudgetExceeded, "video source frame count exceeds processor limit");
    }
    plan.indices = sample_indices(plan.total_frames, plan.fps, target_fps, min_frames, max_frames);
    const std::uint64_t coded_pixels =
        static_cast<std::uint64_t>(std::max(probe.stream()->codecpar->width, 0)) *
        static_cast<std::uint64_t>(std::max(probe.stream()->codecpar->height, 0));
    if (coded_pixels != 0 && plan.indices.size() > policy.max_decoded_video_pixels / coded_pixels) {
        throw Error(ErrorKind::BudgetExceeded,
                    "sampled source video pixels exceed processor limit");
    }
    plan.minimum_frames = std::min(min_frames, plan.total_frames);
    plan.orientation    = orientation_from_rotation(rotation_of(probe.stream()));
    return plan;
}

struct VideoScan {
    ImageInfo first_frame;
    int sampled_frames = 0;
};

template <typename Retain>
VideoScan scan_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                     const VideoPlan& plan, Retain&& retain) {
    Decoder decoder(bytes, policy.max_decoded_pixels);
    VideoScan scan;
    std::size_t wanted            = 0;
    int decoded                   = 0;
    std::uint64_t retained_pixels = 0;
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        decoded = index + 1;
        if (wanted < plan.indices.size() && index == plan.indices[wanted]) {
            const ImageInfo info = frame_info(frame, plan.orientation, policy.max_decoded_pixels);
            const std::uint64_t pixels = static_cast<std::uint64_t>(frame->width) *
                                         static_cast<std::uint64_t>(frame->height);
            if (retained_pixels > policy.max_decoded_video_pixels ||
                pixels > policy.max_decoded_video_pixels - retained_pixels) {
                throw Error(ErrorKind::BudgetExceeded,
                            "sampled source video pixels exceed processor limit");
            }
            retained_pixels += pixels;
            if (wanted == 0) { scan.first_frame = info; }
            retain(decoder, frame, plan.orientation);
            ++wanted;
        }
        return wanted != plan.indices.size();
    });
    if (wanted < static_cast<std::size_t>(plan.minimum_frames)) {
        throw_invalid_media("video decoder produced fewer than the minimum sampled frames");
    }
    for (std::size_t index = wanted; index < plan.indices.size(); ++index) {
        if (plan.indices[index] < decoded) {
            throw_invalid_media("video decoder skipped a requested internal frame");
        }
    }
    scan.sampled_frames = static_cast<int>(wanted);
    return scan;
}

// Header-only image geometry (issue #759). Each reader returns the coded size of the first frame
// FFmpeg would output, read from the container and bitstream headers without decompressing
// anything, or nullopt whenever the file is outside the narrow shape it is sure about: an unknown
// format, an animated or metadata-carrying variant whose geometry or orientation FFmpeg derives in
// ways the reader does not model, an odd codec mode, or a structurally truncated file. nullopt
// sends the caller to the FFmpeg probe, so a file is either measured exactly as FFmpeg measures it
// or measured by FFmpeg. A file whose structure is complete but whose compressed payload is
// corrupt is measured here and refused later by decode_image(); that is the one difference.
struct HeaderExtent {
    std::uint64_t width  = 0;
    std::uint64_t height = 0;
    int orientation      = 1;
};

std::uint32_t read_be32(std::span<const std::uint8_t> b, std::size_t at) {
    return static_cast<std::uint32_t>(b[at]) << 24U | static_cast<std::uint32_t>(b[at + 1]) << 16U |
           static_cast<std::uint32_t>(b[at + 2]) << 8U | static_cast<std::uint32_t>(b[at + 3]);
}

std::uint32_t read_le32(std::span<const std::uint8_t> b, std::size_t at) {
    return static_cast<std::uint32_t>(b[at]) | static_cast<std::uint32_t>(b[at + 1]) << 8U |
           static_cast<std::uint32_t>(b[at + 2]) << 16U |
           static_cast<std::uint32_t>(b[at + 3]) << 24U;
}

std::uint32_t read_le16(std::span<const std::uint8_t> b, std::size_t at) {
    return static_cast<std::uint32_t>(b[at]) | static_cast<std::uint32_t>(b[at + 1]) << 8U;
}

std::uint32_t read_be16(std::span<const std::uint8_t> b, std::size_t at) {
    return static_cast<std::uint32_t>(b[at]) << 8U | static_cast<std::uint32_t>(b[at + 1]);
}

bool has_prefix(std::span<const std::uint8_t> b, std::size_t at, const char* text, std::size_t n) {
    return at <= b.size() && n <= b.size() - at && std::memcmp(b.data() + at, text, n) == 0;
}

// PNG: IHDR, then every chunk header up to IEND. APNG (acTL/fcTL) and eXIf chunks go to FFmpeg:
// the first is animated, and FFmpeg 8 reads EXIF orientation in the second.
std::optional<HeaderExtent> png_extent(std::span<const std::uint8_t> b) {
    if (!has_prefix(b, 0, "\x89PNG\r\n\x1a\n", 8)) { return std::nullopt; }
    if (b.size() < 33 || read_be32(b, 8) != 13 || !has_prefix(b, 12, "IHDR", 4)) {
        return std::nullopt;
    }
    const std::uint32_t width  = read_be32(b, 16);
    const std::uint32_t height = read_be32(b, 20);
    const std::uint8_t depth   = b[24];
    const std::uint8_t color   = b[25];
    const bool depth_ok =
        (color == 0 && (depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) ||
        (color == 3 && (depth == 1 || depth == 2 || depth == 4 || depth == 8)) ||
        ((color == 2 || color == 4 || color == 6) && (depth == 8 || depth == 16));
    if (!depth_ok || b[26] != 0 || b[27] != 0 || b[28] > 1) { return std::nullopt; }
    std::size_t at = 33;
    bool idat      = false;
    while (true) {
        if (b.size() - at < 12) { return std::nullopt; }
        const std::uint32_t length = read_be32(b, at);
        if (length > 0x7fffffffU || length > b.size() - at - 12) { return std::nullopt; }
        const std::span<const std::uint8_t> type = b.subspan(at + 4, 4);
        auto is = [&](const char* name) { return std::memcmp(type.data(), name, 4) == 0; };
        if (is("IEND")) { break; }
        if (is("IHDR") || is("acTL") || is("fcTL") || is("fdAT") || is("eXIf")) {
            return std::nullopt;
        }
        if (is("IDAT")) { idat = true; }
        at += 12 + static_cast<std::size_t>(length);
    }
    if (!idat) { return std::nullopt; }
    return HeaderExtent{width, height, 1};
}

// JPEG: the first SOF of a baseline, extended or progressive Huffman 8-bit image with common
// sampling, and the EOI that shows the scan data is all there. Orientation is the EXIF tag the
// FFmpeg path also reads; an Exif segment whose tag that parser cannot find goes to FFmpeg.
std::optional<HeaderExtent> jpeg_extent(std::span<const std::uint8_t> b) {
    if (b.size() < 4 || b[0] != 0xff || b[1] != 0xd8) { return std::nullopt; }
    std::size_t at = 2;
    bool exif      = false;
    std::optional<HeaderExtent> frame;
    while (true) {
        if (b.size() - at < 4 || b[at] != 0xff) { return std::nullopt; }
        const std::uint8_t kind = b[at + 1];
        const bool app          = kind >= 0xe0 && kind <= 0xef;
        const bool sof          = kind == 0xc0 || kind == 0xc1 || kind == 0xc2;
        const bool table        = kind == 0xc4 || kind == 0xdb || kind == 0xdd || kind == 0xfe;
        if (!app && !sof && !table && kind != 0xda) { return std::nullopt; }
        const std::size_t length = read_be16(b, at + 2);
        if (length < 2 || length > b.size() - at - 2) { return std::nullopt; }
        const std::span<const std::uint8_t> payload = b.subspan(at + 4, length - 2);
        if (kind == 0xda) {
            if (!frame) { return std::nullopt; }
            at += 2 + length;
            break;
        }
        if (kind == 0xe1 && has_prefix(payload, 0, "Exif\0\0", 6)) { exif = true; }
        // FFmpeg's AVI1 marker selects field-interleaved (doubled-height) MJPEG.
        if (kind == 0xe0 && has_prefix(payload, 0, "AVI1", 4)) { return std::nullopt; }
        if (sof) {
            if (frame || payload.size() < 6) { return std::nullopt; }
            const std::uint32_t height    = read_be16(payload, 1);
            const std::uint32_t width     = read_be16(payload, 3);
            const std::uint8_t components = payload[5];
            if (payload[0] != 8 || height == 0 || width == 0) { return std::nullopt; }
            if ((components != 1 && components != 3) ||
                payload.size() != 6 + 3 * static_cast<std::size_t>(components)) {
                return std::nullopt;
            }
            const std::uint8_t luma = payload[7];
            const int h             = luma >> 4U;
            const int v             = luma & 0x0fU;
            if (components == 1 ? luma != 0x11
                                : (h < 1 || h > 2 || v < 1 || v > 2 || payload[10] != 0x11 ||
                                   payload[13] != 0x11)) {
                return std::nullopt;
            }
            frame = HeaderExtent{width, height, 1};
        }
        at += 2 + length;
    }
    // Entropy-coded data stuffs every 0xff as ff 00 and only uses ff d0..d7 as markers, so the
    // first ff d9 after the scan header is the image's EOI. A file without one is truncated.
    bool eoi = false;
    for (std::size_t i = at; i + 1 < b.size(); ++i) {
        const void* found = std::memchr(b.data() + i, 0xff, b.size() - i - 1);
        if (found == nullptr) { break; }
        i = static_cast<std::size_t>(static_cast<const std::uint8_t*>(found) - b.data());
        if (b[i + 1] == 0xd9) {
            eoi = true;
            break;
        }
    }
    if (!eoi) { return std::nullopt; }
    const std::optional<int> tag = exif_orientation_tag(b);
    if (exif && !tag) { return std::nullopt; }
    frame->orientation = tag.value_or(1);
    return frame;
}

// WebP: a still VP8 or VP8L image, either simple or inside VP8X. Animation and EXIF go to FFmpeg,
// and so does a VP8X canvas that disagrees with its bitstream (FFmpeg outputs the bitstream size).
std::optional<HeaderExtent> webp_extent(std::span<const std::uint8_t> b) {
    if (b.size() < 20 || !has_prefix(b, 0, "RIFF", 4) || !has_prefix(b, 8, "WEBP", 4)) {
        return std::nullopt;
    }
    const std::uint64_t riff_end = static_cast<std::uint64_t>(read_le32(b, 4)) + 8;
    if (riff_end > b.size() || riff_end < 20) { return std::nullopt; }
    b = b.first(static_cast<std::size_t>(riff_end));
    std::optional<HeaderExtent> canvas;
    std::optional<HeaderExtent> image;
    std::size_t at = 12;
    bool first     = true;
    // FFmpeg reads every chunk of the file, so walk them all: an EXIF chunk after the image data
    // counts even when the VP8X flag does not announce it.
    while (b.size() - at >= 8) {
        const std::span<const std::uint8_t> type = b.subspan(at, 4);
        auto is = [&](const char* name) { return std::memcmp(type.data(), name, 4) == 0; };
        const std::size_t size = read_le32(b, at + 4);
        if (size > b.size() - at - 8) { return std::nullopt; }
        const std::span<const std::uint8_t> chunk = b.subspan(at + 8, size);
        if (is("VP8X")) {
            if (!first || chunk.size() < 10) { return std::nullopt; }
            // Flags (libwebp and FFmpeg): ICC 0x20, alpha 0x10, EXIF 0x08, XMP 0x04, animation
            // 0x02. Only EXIF and animation change what FFmpeg outputs.
            if ((chunk[0] & 0x0aU) != 0) { return std::nullopt; }
            const std::uint64_t width  = (read_le32(chunk, 3) >> 8U) + 1;
            const std::uint64_t height = (read_le32(chunk, 6) >> 8U) + 1;
            canvas                     = HeaderExtent{width, height, 1};
        } else if (is("VP8 ")) {
            if (image || chunk.size() < 10 || (!first && !canvas)) { return std::nullopt; }
            const std::uint32_t tag = chunk[0] | chunk[1] << 8U | chunk[2] << 16U;
            if ((tag & 1U) != 0 || chunk[3] != 0x9d || chunk[4] != 0x01 || chunk[5] != 0x2a) {
                return std::nullopt; // not a keyframe
            }
            image = HeaderExtent{read_le16(chunk, 6) & 0x3fffU, read_le16(chunk, 8) & 0x3fffU, 1};
        } else if (is("VP8L")) {
            if (image || chunk.size() < 5 || (!first && !canvas)) { return std::nullopt; }
            if (chunk[0] != 0x2f || (chunk[4] >> 5U) != 0) {
                return std::nullopt; // bad signature or version
            }
            const std::uint32_t bits = read_le32(chunk, 1);
            image = HeaderExtent{(bits & 0x3fffU) + 1, ((bits >> 14U) & 0x3fffU) + 1, 1};
        } else if (!canvas || !(is("ALPH") || is("ICCP") || is("XMP "))) {
            return std::nullopt;
        }
        first = false;
        at    = std::min(at + 8 + size + (size & 1U), b.size());
    }
    if (!image || image->width == 0 || image->height == 0) { return std::nullopt; }
    if (canvas && (canvas->width != image->width || canvas->height != image->height)) {
        return std::nullopt;
    }
    return image;
}

// GIF: FFmpeg composites every frame onto the logical screen, so the screen is the frame size.
// The block walk checks that a first image lies inside the screen and that the file is complete.
std::optional<HeaderExtent> gif_extent(std::span<const std::uint8_t> b) {
    if (b.size() < 13 || !(has_prefix(b, 0, "GIF87a", 6) || has_prefix(b, 0, "GIF89a", 6))) {
        return std::nullopt;
    }
    const std::uint32_t width  = read_le16(b, 6);
    const std::uint32_t height = read_le16(b, 8);
    if (width == 0 || height == 0) { return std::nullopt; }
    std::size_t at = 13;
    if ((b[10] & 0x80U) != 0) { at += 3 * (std::size_t{2} << (b[10] & 0x07U)); }
    auto skip_sub_blocks = [&]() {
        while (at < b.size()) {
            const std::size_t length = b[at];
            if (length == 0) {
                ++at;
                return true;
            }
            if (length >= b.size() - at) { return false; }
            at += 1 + length;
        }
        return false;
    };
    bool image = false;
    while (true) {
        if (at >= b.size()) { return std::nullopt; }
        const std::uint8_t block = b[at];
        if (block == 0x3b) { break; }
        if (block == 0x21) {
            if (b.size() - at < 2) { return std::nullopt; }
            at += 2;
            if (!skip_sub_blocks()) { return std::nullopt; }
        } else if (block == 0x2c) {
            if (b.size() - at < 11) { return std::nullopt; }
            const std::uint32_t left = read_le16(b, at + 1);
            const std::uint32_t top  = read_le16(b, at + 3);
            const std::uint32_t w    = read_le16(b, at + 5);
            const std::uint32_t h    = read_le16(b, at + 7);
            if (!image && (w == 0 || h == 0 || left + w > width || top + h > height)) {
                return std::nullopt;
            }
            const std::uint8_t flags = b[at + 9];
            at += 10;
            if ((flags & 0x80U) != 0) { at += 3 * (std::size_t{2} << (flags & 0x07U)); }
            if (at >= b.size()) { return std::nullopt; }
            const std::uint8_t lzw_min = b[at++];
            if (lzw_min < 2 || lzw_min > 8) { return std::nullopt; }
            if (!skip_sub_blocks()) { return std::nullopt; }
            image = true;
        } else {
            return std::nullopt;
        }
    }
    if (!image) { return std::nullopt; }
    return HeaderExtent{width, height, 1};
}

// Binary PGM (P5) and PPM (P6), tokenised the way FFmpeg's pnm header parser does it, with the
// sample data present in full (FFmpeg refuses a short one).
std::optional<HeaderExtent> pnm_extent(std::span<const std::uint8_t> b) {
    if (b.size() < 3 || b[0] != 'P' || (b[1] != '5' && b[1] != '6')) { return std::nullopt; }
    auto space = [](std::uint8_t c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
    if (!space(b[2])) { return std::nullopt; }
    std::size_t at = 3;
    auto number    = [&]() -> std::optional<std::uint64_t> {
        std::uint8_t c = 0;
        while (true) {
            if (at >= b.size()) { return std::nullopt; }
            c = b[at++];
            if (c == '#') {
                while (c != '\n') {
                    if (at >= b.size()) { return std::nullopt; }
                    c = b[at++];
                }
            } else if (!space(c)) {
                break;
            }
        }
        std::uint64_t value = 0;
        int digits          = 0;
        while (!space(c)) {
            if (c < '0' || c > '9' || ++digits > 9) { return std::nullopt; }
            value = value * 10 + (c - '0');
            if (at >= b.size()) { return std::nullopt; }
            c = b[at++];
        }
        return value;
    };
    const auto width  = number();
    const auto height = number();
    const auto maxval = number();
    if (!width || !height || !maxval || *width == 0 || *height == 0 || *maxval == 0 ||
        *maxval > 65535) {
        return std::nullopt;
    }
    const std::uint64_t sample = *maxval > 255 ? 2 : 1;
    const std::uint64_t needed = *width * *height * (b[1] == '6' ? 3 : 1) * sample;
    if (needed > b.size() - at) { return std::nullopt; }
    return HeaderExtent{*width, *height, 1};
}

std::optional<HeaderExtent> header_extent(std::span<const std::uint8_t> bytes) {
    std::optional<HeaderExtent> found;
    if (!found) { found = png_extent(bytes); }
    if (!found) { found = jpeg_extent(bytes); }
    if (!found) { found = webp_extent(bytes); }
    if (!found) { found = gif_extent(bytes); }
    if (!found) { found = pnm_extent(bytes); }
    if (!found || found->width == 0 || found->height == 0) { return std::nullopt; }
    // av_image_check_size() refuses a side over INT_MAX and (w + 128) * (h + 128) >= INT_MAX / 8 as
    // invalid input; leave those to FFmpeg rather than reporting them as over the pixel budget.
    // Checking the sides first keeps the product within 64 bits (a PNG side can be 2^32 - 1).
    constexpr auto int_max = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (found->width > int_max || found->height > int_max ||
        (found->width + 128) * (found->height + 128) >= int_max / 8) {
        return std::nullopt;
    }
    return found;
}

ImageInfo header_info(const HeaderExtent& extent, std::uint64_t max_decoded_pixels) {
    if (extent.width * extent.height > max_decoded_pixels) {
        throw Error(ErrorKind::BudgetExceeded, "decoded media pixels exceed processor limit");
    }
    const int width  = static_cast<int>(extent.width);
    const int height = static_cast<int>(extent.height);
    const bool swap  = extent.orientation >= 5;
    return ImageInfo{.width = swap ? height : width, .height = swap ? width : height};
}

ImageInfo inspect_image_with_ffmpeg(std::span<const std::uint8_t> bytes, const Policy& policy) {
    Decoder decoder(bytes, policy.max_decoded_pixels);
    int orientation = exif_orientation(bytes);
    if (orientation == 1) {
        orientation = orientation_from_rotation(rotation_of(decoder.stream()));
    }
    ImageInfo result;
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (index == 0) {
            result = frame_info(frame, orientation, policy.max_decoded_pixels);
            return false;
        }
        return true;
    });
    if (result.width == 0 || result.height == 0) {
        throw_invalid_media("image contains no decoded frame");
    }
    return result;
}

} // namespace

ImageInfo inspect_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    if (const std::optional<HeaderExtent> extent = header_extent(bytes)) {
        return header_info(*extent, policy.max_decoded_pixels);
    }
    return inspect_image_with_ffmpeg(bytes, policy);
}

std::optional<ImageInfo> inspect_image_header(std::span<const std::uint8_t> bytes,
                                              const Policy& policy) {
    validate_input(bytes, policy);
    const std::optional<HeaderExtent> extent = header_extent(bytes);
    if (!extent) { return std::nullopt; }
    return header_info(*extent, policy.max_decoded_pixels);
}

ImageInfo inspect_image_decoded(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    return inspect_image_with_ffmpeg(bytes, policy);
}

VideoInfo inspect_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                        double target_fps, int min_frames, int max_frames) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    VideoPlan plan       = make_video_plan(bytes, policy, target_fps, min_frames, max_frames);
    const VideoScan scan = scan_video(bytes, policy, plan, [](Decoder&, const AVFrame*, int) {});
    VideoInfo out;
    out.width          = scan.first_frame.width;
    out.height         = scan.first_frame.height;
    out.total_frames   = plan.total_frames;
    out.sampled_frames = scan.sampled_frames;
    out.fps            = plan.fps;
    out.duration =
        plan.duration > 0.0 ? plan.duration : static_cast<double>(plan.total_frames) / plan.fps;
    out.indices = std::move(plan.indices);
    return out;
}

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    Decoder decoder(bytes, policy.max_decoded_pixels);
    int orientation = exif_orientation(bytes);
    if (orientation == 1) {
        orientation = orientation_from_rotation(rotation_of(decoder.stream()));
    }
    Image result;
    decoder.frames([&](int index, const AVFrame* frame) {
        if (policy.checkpoint) { policy.checkpoint(); }
        if (index == 0) {
            result = decoder.rgb(frame, orientation);
            return false;
        }
        return true;
    });
    if (result.rgb.empty()) { throw_invalid_media("image contains no decoded frame"); }
    return result;
}

Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames) {
    validate_input(bytes, policy);
    if (policy.checkpoint) { policy.checkpoint(); }
    VideoPlan plan = make_video_plan(bytes, policy, target_fps, min_frames, max_frames);
    Video out;
    out.total_frames = plan.total_frames;
    out.fps          = plan.fps;
    out.duration =
        plan.duration > 0.0 ? plan.duration : static_cast<double>(plan.total_frames) / plan.fps;
    out.frames.reserve(plan.indices.size());
    const VideoScan scan = scan_video(
        bytes, policy, plan, [&](Decoder& decoder, const AVFrame* frame, int orientation) {
            out.frames.push_back(decoder.rgb(frame, orientation, true));
        });
    out.width   = scan.first_frame.width;
    out.height  = scan.first_frame.height;
    out.indices = std::move(plan.indices);
    return out;
}

} // namespace ninfer::media::decode
