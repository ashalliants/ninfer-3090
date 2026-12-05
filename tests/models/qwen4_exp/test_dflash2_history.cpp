// The Qwen4 DFlash2 drafter's history checks (CPU only, header only): when its rings continue a call's history, and
// when they are ready to draft after an anchor (models/qwen4_exp/program/dflash2_history.h).
#include "models/qwen4_exp/program/dflash2_history.h"

#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer::models::qwen4_exp::dflash2_history;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::vector<std::int32_t> range(std::int32_t n, std::int32_t base = 0) {
    std::vector<std::int32_t> v(static_cast<std::size_t>(n));
    for (std::int32_t i = 0; i < n; ++i) { v[static_cast<std::size_t>(i)] = base + i; }
    return v;
}

} // namespace

int main() {
    try {
        constexpr std::int64_t window = 8;
        // The drafter followed 20 positions: its rings hold [12, 20).
        const std::vector<std::int32_t> kept = range(20);
        std::vector<std::int32_t> same       = range(25);

        // shares: equal ranges, an empty one, a reversed one (the review's case: no iterator range is formed), past an end.
        require(shares(kept, same, 12, 20), "an identical window did not match");
        require(shares(kept, same, 5, 5), "an empty range did not match");
        require(!shares(kept, same, 12, 4), "a reversed range matched");
        require(!shares(kept, same, -1, 4), "a negative start matched");
        require(!shares(kept, same, 12, 21), "a range past the drafter's tokens matched");
        require(!shares(kept, range(10), 2, 12), "a range past the history matched");

        // can_rewind: the same history continues anywhere the rings still hold the window before begin.
        require(can_rewind(kept, same, 12, 20, 20, window), "the next call did not continue");
        require(can_rewind(kept, same, 12, 20, 16, window), "a verification's rejected tail did not rewind");
        // begin before the rings' first position: the window before it is gone (first > begin - window and
        // first > begin; the reversed range above), so the drafter restarts.
        require(!can_rewind(kept, same, 12, 20, 3, window), "a call before the rings' window rewound");
        require(!can_rewind(kept, same, 12, 20, 21, window), "a call past the drafter's position rewound");
        // A different history in the window before begin (another request's prefix) restarts.
        std::vector<std::int32_t> other = same;
        other[14]                       = 999;
        require(!can_rewind(kept, other, 12, 20, 18, window), "a different history rewound");
        // A difference before the window does not matter: attention never reads it.
        other     = same;
        other[2]  = 999;
        require(can_rewind(kept, other, 12, 20, 18, window), "a difference outside the window blocked a rewind");

        // An exact cache hit on the prompt the drafter just followed (resume): it followed the prompt [0, 6) and a
        // reply to position 20; the hit's history is the prompt and its first token, so it rewinds to the anchor (6).
        std::vector<std::int32_t> hit = range(7);
        require(can_rewind(kept, hit, 12, 20, 6, window) == false, "a hit before the rings' window rewound");
        require(can_rewind(kept, hit, 0, 20, 6, window), "a hit on the followed prompt did not rewind");
        hit[3] = 999;
        require(!can_rewind(kept, hit, 0, 20, 6, window), "a hit on another prompt rewound");

        // ready: the rings hold the history up to the anchor (its last token).
        require(ready(kept, range(21), 12, 20, window), "the drafter was not ready at its own anchor");
        require(!ready(kept, range(22), 12, 20, window), "the drafter was ready one position behind");
        require(!ready(kept, range(20), 12, 20, window), "the drafter was ready past the anchor");
        other     = range(21);
        other[19] = 999;
        require(!ready(kept, other, 12, 20, window), "the drafter was ready on another history");
        require(!ready({}, range(1), 0, 0, window), "the drafter was ready with no context");
        std::printf("qwen4_exp dflash2 history checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
