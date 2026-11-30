// The columns a Qwen3.5-family prefill chunk's GDN layers are cut at (prefill_state_cuts). Host
// only. #656: more than eight boundaries in one chunk failed the request with "prefill state split
// has too many boundaries"; every one of them is a cut now.
#include "models/qwen3_5/execution/state_cuts.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using ninfer::models::qwen3_5::execution::prefill_state_cuts;

namespace {

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

using Cuts = std::vector<std::int32_t>;

void only_the_checkpoint() {
    Cuts cuts{99, 98}; // a previous chunk's cuts are replaced
    prefill_state_cuts(700, {}, 4096, 2048, cuts);
    require(cuts == Cuts{700}, "a chunk without boundaries is cut at its checkpoint only");
}

void boundaries_inside_the_chunk_only() {
    // The chunk is [4096, 6144). Boundaries at its edges or outside it are not cuts.
    const std::vector<std::uint32_t> boundaries{100, 4096, 4300, 5000, 6144, 9000};
    Cuts cuts;
    prefill_state_cuts(1200, boundaries, 4096, 2048, cuts);
    require(cuts == Cuts{204, 904, 1200}, "cuts are the in-chunk boundaries and the checkpoint, ascending");
}

void repeats_are_dropped() {
    const std::vector<std::uint32_t> boundaries{4600, 4300, 4600, 4300};
    Cuts cuts;
    prefill_state_cuts(504, boundaries, 4096, 2048, cuts);
    require(cuts == Cuts{204, 504}, "a boundary repeated, or at the checkpoint's column, is cut once");
}

void more_than_eight_boundaries() {
    // A 70-110K conversation extended turn by turn: 32 boundaries inside one 2,048-token chunk,
    // with the checkpoint's column between two of them.
    std::vector<std::uint32_t> boundaries;
    for (std::uint32_t i = 1; i <= 32; ++i) { boundaries.push_back(81920 + 60 * i); }
    Cuts cuts;
    prefill_state_cuts(1000, boundaries, 81920, 2048, cuts);
    require(cuts.size() == 33, "a chunk with 32 boundaries and a checkpoint was not cut 33 times");
    for (std::size_t i = 1; i < cuts.size(); ++i) {
        require(cuts[i - 1] < cuts[i], "cuts are not strictly ascending");
    }
    require(cuts.front() == 60 && cuts.back() == 1920, "the first or last boundary was lost");
}

} // namespace

int main() {
    try {
        only_the_checkpoint();
        boundaries_inside_the_chunk_only();
        repeats_are_dropped();
        more_than_eight_boundaries();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("prefill state cut checks passed\n");
    return 0;
}
