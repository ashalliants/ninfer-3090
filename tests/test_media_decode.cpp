#include "media/decode/decode.h"
#include "media_decode_fixtures.h"
#include "media_jpeg_references.h"

#include <array>
#include <cctype>
#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

// Neroued/ninfer#20: this 300x200 yuvj420p JPEG selected an swscale SIMD path that overwrote a
// width-tight RGB24 destination. Keep the exact public reproducer so the test does not depend on
// an encoder or external files.
constexpr std::string_view issue_20_jpeg_base64 = R"jpeg(
/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAx
NDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy
MjIyMjIyMjL/wAARCADIASwDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF
BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW
V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi
4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC
AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm
Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq
8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDFooor7E+RCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA7TQtC0290W3uLi23yvu3NvYZwxHY+1aP/AAjGj/8APn/5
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
z/nP/IyxH+Of/pTP0rAf7rS/wx/JBRRRXmnWFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABXDeM/+QxD/
ANe6/wDoTV3NcN4z/wCQxD/17r/6E1fXcE/8jZf4ZHicQf7k/VHOUUUV+yHwoUUUUAFFFFABRRRQAUUUUAFFFFAHeeHdQsoNBto5
ry3jcbsq8oBHzHsTWr/aunf8/wDa/wDf5f8AGvLqK+HxfA+HxOIqV3Vac23surufQUeIatKlGmoLRJfceo/2rp3/AD/2v/f5f8aP
7V07/n/tf+/y/wCNeXUVz/8AEP8ADf8AP6X3I1/1lq/8+197PUf7V07/AJ/7X/v8v+NH9q6d/wA/9r/3+X/GvLqKP+If4b/n9L7k
H+stX/n2vvZ6j/aunf8AP/a/9/l/xo/tXTv+f+1/7/L/AI15dRR/xD/Df8/pfcg/1lq/8+197PUf7V07/n/tf+/y/wCNH9q6d/z/
ANr/AN/l/wAa8uoo/wCIf4b/AJ/S+5B/rLV/59r72eo/2rp3/P8A2v8A3+X/ABo/tXTv+f8Atf8Av8v+NeXUUf8AEP8ADf8AP6X3
IP8AWWr/AM+197PUf7V07/n/ALX/AL/L/jR/aunf8/8Aa/8Af5f8a8uoo/4h/hv+f0vuQf6y1f8An2vvZ6j/AGrp3/P/AGv/AH+X
/Gj+1dO/5/7X/v8AL/jXl1FH/EP8N/z+l9yD/WWr/wA+197PUf7V07/n/tf+/wAv+NH9q6d/z/2v/f5f8a8uoo/4h/hv+f0vuQf6
y1f+fa+9nqP9q6d/z/2v/f5f8aP7V07/AJ/7X/v8v+NeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1dO/wCf+1/7/L/jR/aunf8AP/a/
9/l/xry6ij/iH+G/5/S+5B/rLV/59r72eo/2rp3/AD/2v/f5f8aP7V07/n/tf+/y/wCNeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1d
O/5/7X/v8v8AjXGeLbiG51WJ4Jo5VEABaNgwzubjisGivUyfhOjlmJWJhUcnZqzS6nHjs6qYuj7KUUgooor6w8YKKKKACiiigAoo
ooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gD//2Q==
)jpeg";

std::vector<std::uint8_t> decode_base64(std::string_view encoded) {
    std::array<int, 256> values;
    values.fill(-1);
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        values[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
    }

    std::vector<std::uint8_t> out;
    out.reserve(encoded.size() * 3 / 4);
    unsigned accumulator = 0;
    int bits             = 0;
    for (const unsigned char byte : encoded) {
        if (std::isspace(byte)) { continue; }
        if (byte == '=') { break; }
        const int value = values[byte];
        if (value < 0) { throw std::runtime_error("invalid base64 fixture"); }
        accumulator = (accumulator << 6U) | static_cast<unsigned>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>(accumulator >> bits));
            accumulator &= (1U << bits) - 1U;
        }
    }
    return out;
}

void expect_pixel(const ninfer::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected, int tolerance) {
    const std::size_t offset = (static_cast<std::size_t>(y) * image.width + x) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        const int actual = image.rgb[offset + static_cast<std::size_t>(channel)];
        if (actual < expected[static_cast<std::size_t>(channel)] - tolerance ||
            actual > expected[static_cast<std::size_t>(channel)] + tolerance) {
            throw std::runtime_error("decoded JPEG pixel mismatch");
        }
    }
}

void test_issue_20_unaligned_jpeg() {
    const std::vector<std::uint8_t> encoded     = decode_base64(issue_20_jpeg_base64);
    const ninfer::media::decode::ImageInfo info = ninfer::media::decode::inspect_image(encoded, {});
    const ninfer::media::decode::Image image    = ninfer::media::decode::decode_image(encoded, {});
    if (info.width != image.width || info.height != image.height || image.width != 300 ||
        image.height != 200 || image.rgb.size() != 300U * 200U * 3U) {
        throw std::runtime_error("decoded JPEG dimensions mismatch");
    }

    constexpr std::array<int, 3> blue   = {29, 120, 199};
    constexpr std::array<int, 3> yellow = {255, 200, 1};
    expect_pixel(image, 0, 0, blue, 3);
    expect_pixel(image, 299, 0, blue, 3);
    expect_pixel(image, 0, 199, blue, 3);
    expect_pixel(image, 299, 199, blue, 3);
    expect_pixel(image, 150, 100, yellow, 4);

    const ninfer::media::decode::VideoInfo video_info =
        ninfer::media::decode::inspect_video(encoded, {}, 2.0, 4, 16);
    const ninfer::media::decode::Video video =
        ninfer::media::decode::decode_video(encoded, {}, 2.0, 4, 16);
    if (video_info.width != video.width || video_info.height != video.height ||
        video_info.sampled_frames != static_cast<int>(video.frames.size()) ||
        video_info.indices != video.indices) {
        throw std::runtime_error("inspected video geometry differs from decoded video");
    }
}


// --- Header-only extents (issue #759) -------------------------------------------------------
// inspect_image() reads the size from the file header when it can account for the whole file and
// decodes with FFmpeg otherwise. Every case below checks the combined result (size, or error kind
// and message) against the FFmpeg-only reference, and whether the header reader handled it.

namespace decode = ninfer::media::decode;
using Bytes      = std::vector<std::uint8_t>;

struct Outcome {
    bool ok                = false;
    int width              = 0;
    int height             = 0;
    decode::ErrorKind kind = decode::ErrorKind::InvalidInput;
    std::string message;

    bool operator==(const Outcome&) const = default;
};

Outcome outcome_of(const std::function<decode::ImageInfo()>& probe) {
    try {
        const decode::ImageInfo info = probe();
        return Outcome{.ok = true, .width = info.width, .height = info.height};
    } catch (const decode::Error& error) {
        return Outcome{.ok = false, .kind = error.kind(), .message = error.what()};
    }
}

std::string describe(const Outcome& outcome) {
    if (outcome.ok) { return std::to_string(outcome.width) + "x" + std::to_string(outcome.height); }
    return std::string(outcome.kind == decode::ErrorKind::BudgetExceeded ? "budget" : "invalid") +
           " error '" + outcome.message + "'";
}

enum class Route { Header, Ffmpeg, Either };

// Returns the shared outcome after checking the combined probe against the FFmpeg reference.
Outcome expect_parity(const std::string& name, const Bytes& bytes, Route route,
                      const decode::Policy& policy = {}) {
    const Outcome reference =
        outcome_of([&] { return decode::inspect_image_decoded(bytes, policy); });
    const Outcome combined = outcome_of([&] { return decode::inspect_image(bytes, policy); });
    if (combined != reference) {
        throw std::runtime_error(name + ": inspect_image gave " + describe(combined) +
                                 ", FFmpeg gave " + describe(reference));
    }
    bool header_handled = false;
    try {
        const std::optional<decode::ImageInfo> header = decode::inspect_image_header(bytes, policy);
        header_handled                                = header.has_value();
    } catch (const decode::Error&) {
        header_handled = true; // the header reader refused it, with the outcome checked above
    }
    if (route == Route::Header && !header_handled) {
        throw std::runtime_error(name + ": expected the header reader to measure it");
    }
    if (route == Route::Ffmpeg && header_handled) {
        throw std::runtime_error(name + ": expected the header reader to leave it to FFmpeg");
    }
    return reference;
}

Bytes fixture(std::string_view base64) { return decode_base64(base64); }

void expect_extent(const std::string& name, const Outcome& outcome, int width, int height) {
    if (!outcome.ok || outcome.width != width || outcome.height != height) {
        throw std::runtime_error(name + ": expected " + std::to_string(width) + "x" +
                                 std::to_string(height) + ", got " + describe(outcome));
    }
}

struct NamedFixture {
    const char* name;
    std::string_view base64;
};

// Still images the header reader measures by itself.
constexpr std::array header_fixtures = {
    NamedFixture{"png_rgb", media_fixtures::png_rgb},
    NamedFixture{"png_palette", media_fixtures::png_palette},
    NamedFixture{"png_gray16", media_fixtures::png_gray16},
    NamedFixture{"png_interlaced", media_fixtures::png_interlaced},
    NamedFixture{"jpeg_420", media_fixtures::jpeg_420},
    NamedFixture{"jpeg_422", media_fixtures::jpeg_422},
    NamedFixture{"jpeg_444", media_fixtures::jpeg_444},
    NamedFixture{"jpeg_progressive", media_fixtures::jpeg_progressive},
    NamedFixture{"jpeg_gray", media_fixtures::jpeg_gray},
    NamedFixture{"webp_lossy", media_fixtures::webp_lossy},
    NamedFixture{"webp_lossless", media_fixtures::webp_lossless},
    NamedFixture{"webp_alpha_vp8x", media_fixtures::webp_alpha},
    NamedFixture{"webp_icc_vp8x", media_fixtures::webp_icc},
    NamedFixture{"gif", media_fixtures::gif},
    NamedFixture{"gif_animated", media_fixtures::gif_animated},
    NamedFixture{"pgm", media_fixtures::pgm},
    NamedFixture{"ppm", media_fixtures::ppm},
    NamedFixture{"ppm16", media_fixtures::ppm16},
};

// Variants whose geometry or orientation FFmpeg derives in ways the reader leaves to it.
constexpr std::array ffmpeg_fixtures = {
    NamedFixture{"png_animated", media_fixtures::png_animated},
    NamedFixture{"png_exif", media_fixtures::png_exif},
    NamedFixture{"webp_animated", media_fixtures::webp_animated},
    NamedFixture{"webp_exif", media_fixtures::webp_exif},
    NamedFixture{"jpeg_exif_no_orientation", media_fixtures::jpeg_exif_no_orientation},
};

void test_header_extents_match_ffmpeg() {
    for (const NamedFixture& item : header_fixtures) {
        const Bytes bytes     = fixture(item.base64);
        const Outcome outcome = expect_parity(item.name, bytes, Route::Header);
        expect_extent(item.name, outcome, 13, 7);
        const decode::Image image = decode::decode_image(bytes, {});
        if (image.width != 13 || image.height != 7) {
            throw std::runtime_error(std::string(item.name) + ": decode_image size differs");
        }
    }
    for (const NamedFixture& item : ffmpeg_fixtures) {
        (void)expect_parity(item.name, fixture(item.base64), Route::Ffmpeg);
    }
}

// An APP1 Exif segment holding one IFD0 entry, Orientation (SHORT, count 1) = value.
Bytes exif_segment(int orientation, bool little) {
    auto u16 = [&](Bytes& out, unsigned value) {
        if (little) {
            out.push_back(static_cast<std::uint8_t>(value));
            out.push_back(static_cast<std::uint8_t>(value >> 8U));
        } else {
            out.push_back(static_cast<std::uint8_t>(value >> 8U));
            out.push_back(static_cast<std::uint8_t>(value));
        }
    };
    auto u32 = [&](Bytes& out, unsigned value) {
        if (little) {
            u16(out, value & 0xffffU);
            u16(out, value >> 16U);
        } else {
            u16(out, value >> 16U);
            u16(out, value & 0xffffU);
        }
    };
    Bytes tiff;
    tiff.push_back(little ? 'I' : 'M');
    tiff.push_back(little ? 'I' : 'M');
    u16(tiff, 42);
    u32(tiff, 8);
    u16(tiff, 1);
    u16(tiff, 0x0112);
    u16(tiff, 3);
    u32(tiff, 1);
    u16(tiff, static_cast<unsigned>(orientation));
    u16(tiff, 0);
    u32(tiff, 0);
    Bytes segment            = {0xff, 0xe1};
    const std::size_t length = 2 + 6 + tiff.size();
    segment.push_back(static_cast<std::uint8_t>(length >> 8U));
    segment.push_back(static_cast<std::uint8_t>(length));
    for (const char c : std::string_view("Exif\0\0", 6)) {
        segment.push_back(static_cast<std::uint8_t>(c));
    }
    segment.insert(segment.end(), tiff.begin(), tiff.end());
    return segment;
}

Bytes with_segment_after_soi(Bytes jpeg, const Bytes& segment) {
    jpeg.insert(jpeg.begin() + 2, segment.begin(), segment.end());
    return jpeg;
}

void test_header_jpeg_orientations() {
    const Bytes base = fixture(media_fixtures::jpeg_420);
    for (const bool little : {true, false}) {
        for (int orientation = 1; orientation <= 9; ++orientation) {
            const std::string name =
                "jpeg orientation " + std::to_string(orientation) + (little ? " II" : " MM");
            const Bytes jpeg      = with_segment_after_soi(base, exif_segment(orientation, little));
            const Outcome outcome = expect_parity(name, jpeg, Route::Header);
            // 5-8 transpose; 9 is out of range and reads as 1.
            const bool swap = orientation >= 5 && orientation <= 8;
            expect_extent(name, outcome, swap ? 7 : 13, swap ? 13 : 7);
            const decode::Image image = decode::decode_image(jpeg, {});
            if (image.width != outcome.width || image.height != outcome.height) {
                throw std::runtime_error(name + ": decode_image orientation differs");
            }
        }
    }
    // The decoded probe reads only the first Exif segment, and so does the header path.
    const Bytes two = with_segment_after_soi(with_segment_after_soi(base, exif_segment(1, true)),
                                             exif_segment(6, true));
    expect_extent("jpeg two exif segments",
                  expect_parity("jpeg two exif segments", two, Route::Header), 7, 13);
}

// Every prefix of every fixture: the header reader must leave a truncated file to FFmpeg, so the
// result (often an error) is the decoder's own.
void test_header_truncated_files() {
    for (const NamedFixture& item : header_fixtures) {
        const Bytes bytes = fixture(item.base64);
        for (std::size_t cut = 1; cut < bytes.size(); ++cut) {
            const Bytes prefix(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(cut));
            const std::string name = std::string(item.name) + " cut at " + std::to_string(cut);
            // Binary PNM's sample data is checked by size alone, so a cut file is always
            // refused by the reader; other formats' last bytes are structure too.
            (void)expect_parity(name, prefix, Route::Ffmpeg);
        }
    }
}

void test_header_pixel_budget_and_byte_limit() {
    for (const NamedFixture& item : header_fixtures) {
        const Bytes bytes = fixture(item.base64);
        const std::string name(item.name);
        decode::Policy tight;
        tight.max_decoded_pixels = 13 * 7 - 1;
        const Outcome refused =
            expect_parity(name + " over pixel budget", bytes, Route::Header, tight);
        if (refused.ok || refused.kind != decode::ErrorKind::BudgetExceeded) {
            throw std::runtime_error(name + ": expected the pixel budget to refuse it");
        }
        decode::Policy exact;
        exact.max_decoded_pixels = 13 * 7;
        expect_extent(name + " at pixel budget",
                      expect_parity(name + " at pixel budget", bytes, Route::Header, exact), 13, 7);
        decode::Policy small_bytes;
        small_bytes.max_bytes = bytes.size() - 1;
        (void)expect_parity(name + " over byte limit", bytes, Route::Either, small_bytes);
    }
}

// A file whose header claims far more pixels than the limit is refused as over budget by the decoder itself, before
// a frame that size is allocated. A GIF's size comes with the stream; a PNG's is known only once decoding starts.
void test_decoder_refuses_claimed_size() {
    Bytes gif = fixture(media_fixtures::gif);
    gif[6] = gif[8] = 0x80; // the screen's width and height, little endian: 16000
    gif[7] = gif[9] = 0x3e;
    Bytes png       = fixture(media_fixtures::png_rgb);
    png[18] = png[22] = 0x3e; // IHDR's width and height, big endian
    png[19] = png[23] = 0x80;
    for (const Bytes& bytes : {gif, png}) {
        try {
            (void)decode::decode_image(bytes, {});
        } catch (const decode::Error& error) {
            if (error.kind() == decode::ErrorKind::BudgetExceeded) { continue; }
            throw std::runtime_error(std::string("claimed size: expected the pixel budget, got: ") + error.what());
        }
        throw std::runtime_error("claimed size: expected a refusal");
    }
}

void test_header_edge_variants() {
    // A GIF image smaller than its logical screen: FFmpeg outputs the whole screen.
    Bytes gif = fixture(media_fixtures::gif);
    gif[6]    = 20;
    gif[8]    = 10;
    expect_extent("gif larger screen", expect_parity("gif larger screen", gif, Route::Header), 20,
                  10);
    // An image that overhangs its screen is left to FFmpeg.
    gif[6] = 10;
    gif[8] = 5;
    (void)expect_parity("gif overhanging image", gif, Route::Ffmpeg);

    // A VP8X canvas that disagrees with the bitstream is left to FFmpeg.
    Bytes webp = fixture(media_fixtures::webp_alpha);
    webp[24]   = 20; // canvas width - 1, low byte
    (void)expect_parity("webp canvas mismatch", webp, Route::Ffmpeg);

    // FFmpeg does not check PNG chunk CRCs by default, so a bad one changes nothing.
    Bytes png = fixture(media_fixtures::png_rgb);
    png[29] ^= 0xffU; // IHDR CRC
    expect_extent("png bad crc", expect_parity("png bad crc", png, Route::Header), 13, 7);
    // Sizes av_image_check_size() refuses are FFmpeg's to reject, not the pixel budget's.
    png     = fixture(media_fixtures::png_rgb);
    png[17] = 0x01; // width 65536 + 13
    png[21] = 0x01; // height 65536 + 7
    (void)expect_parity("png oversized header", png, Route::Ffmpeg);
    // Sides of 2^32 - 128: (w + 128) * (h + 128) is 2^64, which wraps a 64-bit product to 0.
    png = fixture(media_fixtures::png_rgb);
    for (const std::size_t at : {std::size_t{16}, std::size_t{20}}) {
        png[at]     = 0xff;
        png[at + 1] = 0xff;
        png[at + 2] = 0xff;
        png[at + 3] = 0x80;
    }
    (void)expect_parity("png wrapping header", png, Route::Ffmpeg);
    // Sides just over INT_MAX.
    png = fixture(media_fixtures::png_rgb);
    for (const std::size_t at : {std::size_t{16}, std::size_t{20}}) {
        png[at]     = 0x80;
        png[at + 1] = 0x00;
        png[at + 2] = 0x00;
        png[at + 3] = 0x00;
    }
    (void)expect_parity("png side over INT_MAX", png, Route::Ffmpeg);

    // A PGM header with comments, tokenised as FFmpeg does.
    const Bytes pgm                         = fixture(media_fixtures::pgm);
    const std::string_view commented_header = "P5\n# made by hand\n13 # width\n7\n255\n";
    Bytes commented(commented_header.begin(), commented_header.end());
    commented.insert(commented.end(), pgm.end() - 13 * 7, pgm.end());
    expect_extent("pgm comments", expect_parity("pgm comments", commented, Route::Header), 13, 7);

    // Fill bytes before a JPEG marker are legal but outside the reader's walk.
    Bytes jpeg = fixture(media_fixtures::jpeg_420);
    jpeg.insert(jpeg.begin() + 2, 0xff);
    (void)expect_parity("jpeg fill byte", jpeg, Route::Ffmpeg);

    // Trailing bytes after a complete image do not change the first frame.
    for (const NamedFixture& item : header_fixtures) {
        Bytes padded = fixture(item.base64);
        padded.insert(padded.end(), 16, 0x00);
        expect_extent(
            std::string(item.name) + " trailing bytes",
            expect_parity(std::string(item.name) + " trailing bytes", padded, Route::Either), 13,
            7);
    }
}

// The one place the header path differs: a structurally complete file whose compressed payload is
// corrupt is measured from its header, and decode_image() refuses it when the request is prepared.
void test_header_corrupt_payload_is_refused_by_decode() {
    Bytes png = fixture(media_fixtures::png_rgb);
    // Overwrite the zlib stream inside IDAT (first IDAT chunk follows IHDR at offset 33).
    for (std::size_t i = 33 + 8; i < 33 + 8 + 8 && i < png.size() - 12; ++i) { png[i] = 0xff; }
    const std::optional<decode::ImageInfo> header = decode::inspect_image_header(png, {});
    if (!header || header->width != 13 || header->height != 7) {
        throw std::runtime_error("corrupt png payload: expected the header size");
    }
    try {
        (void)decode::decode_image(png, {});
    } catch (const decode::Error& error) {
        if (error.kind() == decode::ErrorKind::InvalidInput) { return; }
    }
    throw std::runtime_error("corrupt png payload: decode_image did not refuse it");
}

} // namespace

// JPEG colours follow Pillow's. The inverse DCT may round a sample differently, never by more than 3
// levels; nearest-neighbour chroma, which this replaced, was out by over 50 at these colour edges.
void test_jpeg_matches_pillow() {
    for (const JpegReference& item : jpeg_references) {
        const auto encoded  = decode_base64(item.jpeg);
        const auto expected = decode_base64(item.rgb);
        const auto image    = ninfer::media::decode::decode_image(encoded, {});
        const std::string name(item.name);
        if (image.width != item.width || image.height != item.height ||
            image.rgb.size() != expected.size()) {
            throw std::runtime_error("JPEG " + name + ": wrong size");
        }
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const int difference = int(image.rgb[i]) - int(expected[i]);
            if (difference > 3 || difference < -3) {
                throw std::runtime_error("JPEG " + name + ": byte " + std::to_string(i) + " is " +
                                         std::to_string(image.rgb[i]) + ", Pillow gives " +
                                         std::to_string(expected[i]));
            }
        }
    }
}

int main() {
    try {
        test_issue_20_unaligned_jpeg();
        test_jpeg_matches_pillow();
        test_header_extents_match_ffmpeg();
        test_header_jpeg_orientations();
        test_header_truncated_files();
        test_header_pixel_budget_and_byte_limit();
        test_header_edge_variants();
        test_decoder_refuses_claimed_size();
        test_header_corrupt_payload_is_refused_by_decode();
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
