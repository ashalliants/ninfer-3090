// The expert record formats the loader accepts for an MTP drafter bank (drafter_formats.h), named as
// the converter writes them (tools/artifact/formats.py): a format the converter can give the drafter
// but the loader refuses would make conversion succeed and loading fail.
#include "artifact/formats.h"
#include "models/qwen4_exp/drafter_formats.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace ninfer;
using ninfer::artifact::parse_format;
using ninfer::models::qwen4_exp::drafter_expert_format_supported;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

} // namespace

int main() {
    try {
        // Strata's Q2_0 drafter at any width.
        for (const std::uint64_t hidden : {2048ULL, 2560ULL}) {
            require(drafter_expert_format_supported(parse_format("ggml_rec_q2_0_q2_0"), hidden),
                    "Q2_0 drafter refused at hidden " + std::to_string(hidden));
        }
        // Qwen4-35B-A3B's NextN drafter: the GGUF's Q8_0, or Unsloth's one K-quant throughout.
        for (const std::string_view name :
             {"ggml_rec_q8_0_q8_0", "ggml_rec_q4_k_q4_k", "ggml_rec_q5_k_q5_k", "ggml_rec_q6_k_q6_k"}) {
            require(drafter_expert_format_supported(parse_format(name), 2048),
                    std::string(name) + " drafter refused at hidden 2048");
            require(!drafter_expert_format_supported(parse_format(name), 2560),
                    std::string(name) + " drafter accepted at hidden 2560, which has no route for it");
        }
        // Mixed pairs are for the text layers only; a drafter bank holding one is refused.
        for (const std::string_view name :
             {"ggml_rec_q4_k_q5_k", "ggml_rec_iq4_xs_q4_k", "ggml_rec_iq2_s_q2_0", "ggml_rec_iq3_s_iq4_nl"}) {
            require(!drafter_expert_format_supported(parse_format(name), 2048),
                    std::string(name) + " drafter accepted");
        }
        require(!drafter_expert_format_supported(QType::BF16, 2048), "a BF16 drafter bank accepted");
        std::puts("qwen4_exp drafter formats test passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "qwen4_exp drafter formats test failed: %s\n", error.what());
        return 1;
    }
}
