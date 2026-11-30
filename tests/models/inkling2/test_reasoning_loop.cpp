// Inkling-2's reasoning-loop guard (models/inkling2/frontend/reasoning_loop.h), fed the way the core feeds it: the
// decoder's whole reasoning text after each model-origin thinking token, a few bytes more each time.
//  1. A reasoning that keeps repeating a handful of lines (the 3D Coder's "Need ..." loops) fires at a check
//     (a multiple of 512 thinking tokens), once, with coverage at or above 25 %.
//  2. Varied reasoning of the same length never fires; neither does an Off guard on the looping text.
//  3. Nothing is checked between two checks: a loop that starts after the check at 512 fires at a later multiple.
#include "models/inkling2/frontend/reasoning_loop.h"

#include <cstdio>
#include <string>

namespace {

namespace ink = ninfer::models::inkling2;
using ninfer::ReasoningLoopAction;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) { ++failures; }
}

// One "token" is 4 bytes of the text; returns the thinking-token count at the first firing (0: never), and how many
// times it fired.
struct Run {
    std::uint32_t fired_at = 0;
    int firings            = 0;
    double coverage        = 0.0;
};
Run feed(ink::LoopWatch& watch, const std::string& text) {
    Run r;
    std::string reasoning;
    std::uint32_t tokens = 0;
    for (std::size_t at = 0; at < text.size(); at += 4) {
        reasoning += text.substr(at, 4);
        ++tokens;
        if (watch.fired(reasoning, tokens)) {
            if (r.firings++ == 0) { r.fired_at = tokens, r.coverage = watch.coverage(); }
        }
    }
    return r;
}

std::string looping(int lines) {
    static const char* const kLines[] = {"Need the beam to rotate around the lighthouse top.\n",
                                         "Need orbit controls written by hand, no addons.\n",
                                         "Need the sky gradient from orange to purple.\n",
                                         "Need voxels as instanced boxes for speed.\n"};
    std::string s;
    for (int i = 0; i < lines; ++i) { s += kLines[i % 4]; }
    return s;
}

std::string varied(int sentences) {
    static const char* const kSubject[] = {"the beam", "a voxel", "the camera", "our shader", "the fog", "each wave",
                                           "the lamp", "that rock", "the moon", "a gull", "the tower"};
    static const char* const kVerb[] = {"tilts", "glows", "fades", "drifts", "spins", "casts", "bends", "rises",
                                        "sinks", "warms", "cools", "flickers", "shifts"};
    static const char* const kObject[] = {"over the bay", "past the cliff", "into the dusk", "near the dock",
                                          "under the clouds", "across the water", "behind the hill"};
    std::string s;
    for (int i = 0; i < sentences; ++i) {
        s += std::string(kSubject[i % 11]) + " " + kVerb[(i * 7 + i / 11) % 13] + " " + kObject[(i * 3 + i / 13) % 7] +
             " at step " + std::to_string(i) + ".\n";
    }
    return s;
}

} // namespace

int main() {
    namespace loop = ninfer::models::qwen3_5;
    {
        ink::LoopWatch watch(ReasoningLoopAction::Conclude);
        const Run r = feed(watch, looping(400)); // about 20K bytes, 5K tokens
        check(r.firings == 1 && r.fired_at > 0 && r.fired_at % loop::kLoopCheckTokens == 0 &&
                  r.coverage >= loop::kLoopCoverage && watch.action() == ReasoningLoopAction::Conclude,
              "a reasoning repeating four lines fires once, at a check, at coverage >= 25 %");
        std::printf("      fired at %u thinking tokens, coverage %.3f\n", r.fired_at, r.coverage);
    }
    {
        ink::LoopWatch off(ReasoningLoopAction::Off);
        check(feed(off, looping(400)).firings == 0, "an Off guard never fires");
        ink::LoopWatch watch(ReasoningLoopAction::Stop);
        check(feed(watch, varied(500)).firings == 0, "varied reasoning of the same length never fires");
    }
    {
        // 600 tokens of varied text, then the loop: the check at 512 sees no loop, a later one does.
        ink::LoopWatch watch(ReasoningLoopAction::Stop);
        std::string text = varied(200);
        text.resize(600 * 4, ' ');
        text += looping(400);
        const Run r = feed(watch, text);
        check(r.firings == 1 && r.fired_at > loop::kLoopCheckTokens && r.fired_at % loop::kLoopCheckTokens == 0,
              "a loop that starts after a check fires at a later check");
    }
    std::printf(failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
