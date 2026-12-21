// Written for NInfer-3090. Shared pieces of the token-framed output decoders; framed_output.h describes them.

#include "models/qwen3_5/frontend/framed_output.h"

namespace ninfer::models::qwen3_5::frontend {

std::string take_complete_utf8(std::string& pending) {
    constexpr std::string_view kReplacement = "\xef\xbf\xbd";
    std::string out;
    out.reserve(pending.size());
    std::size_t i = 0;
    while (i < pending.size()) {
        const auto lead    = static_cast<unsigned char>(pending[i]);
        std::size_t length = 0;
        if (lead < 0x80) {
            out.push_back(pending[i++]);
            continue;
        }
        if (lead >= 0xc2 && lead <= 0xdf) {
            length = 2;
        } else if (lead >= 0xe0 && lead <= 0xef) {
            length = 3;
        } else if (lead >= 0xf0 && lead <= 0xf4) {
            length = 4;
        } else {
            out.append(kReplacement);
            ++i;
            continue;
        }
        bool malformed = false;
        for (std::size_t k = 1; k < length; ++k) {
            if (i + k >= pending.size()) {
                pending.erase(0, i);
                return out;
            }
            const auto byte = static_cast<unsigned char>(pending[i + k]);
            unsigned lo = 0x80, hi = 0xbf;
            if (k == 1) {
                if (lead == 0xe0) lo = 0xa0;
                else if (lead == 0xed) hi = 0x9f;
                else if (lead == 0xf0) lo = 0x90;
                else if (lead == 0xf4) hi = 0x8f;
            }
            if (byte < lo || byte > hi) {
                // The byte that cannot continue this sequence starts the next one.
                out.append(kReplacement);
                i += k;
                malformed = true;
                break;
            }
        }
        if (malformed) continue;
        out.append(pending, i, length);
        i += length;
    }
    pending.clear();
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
