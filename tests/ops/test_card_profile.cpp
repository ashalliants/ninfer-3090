// Both cards' choices (ninfer/card_profile.h and the column-route tables), checked whichever card the
// build serves: a V100 table is held to its card's limits on a machine that has no V100. Pure host.
#include "ninfer/card_profile.h"
#include "ninfer/ops/linear.h"
#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_routes.h"
#include "ops/common/column_routes.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_routes.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>

namespace {

using namespace ninfer::ops::detail;
using ninfer::CardProfile;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// The limits the consumers of each choice are built for.
void check_profile(const CardProfile& card, const std::string& name) {
    expect(card.dspark_draft_tokens >= 1 && card.dspark_draft_tokens <= 7, name + ": --spec dspark takes 1..7 drafts");
    expect(card.max_copy_drafts >= 1 && card.max_copy_drafts <= 15, name + ": a round verifies at most 16 columns");
    expect(card.ternary_simt_tokens >= 0 && card.ternary_simt_tokens <= 8, name + ": the SIMT route's widest tile is 8");
    // A narrow gate at or below the widest decode batch would send decode rounds to the prefill route.
    expect(card.cublas_prefill_narrow_min_tokens == 0 ||
               (card.cublas_prefill_narrow_min_tokens > 64 &&
                card.cublas_prefill_narrow_min_tokens <= ninfer::ops::kCublasPrefillMinTokens),
           name + ": the narrow cuBLAS gate lies between the small-T widths and the wide gate");
    // A CPU job takes request slots of eight columns, and MoeCpuChannel's callers size buffers to it.
    expect(card.cpu_split_columns >= 8 && card.cpu_split_columns % 8 == 0, name + ": CPU jobs are whole 8-column slots");
    expect(card.moe_route_dispatch_columns >= 1 && card.moe_route_dispatch_columns <= 16,
           name + ": the one-launch dispatch has at most 16 columns");
    // One small-T launch serves at most 6 tokens of the 16-head geometry.
    expect(card.int8_verify_chunk_tokens >= 0 && card.int8_verify_chunk_tokens <= 6,
           name + ": a verify chunk fits one small-T launch of either geometry");
    expect(card.small_t_split_divisor == 1 || card.small_t_split_divisor == 2,
           name + ": the shortest small-T split keeps at least 32 keys");
    // rope_generic_kernel's grid gives a token one block, or one per four heads.
    expect(card.rope_head_split_tokens >= 0, name + ": the rope head split has a width");
    expect(card.qsa_sliced_select_columns <= 16, name + ": a sliced selection call is one 16-column score tile");
    // Slices must be whole 64-token chunks to give the bits of one launch.
    expect(card.gdn_slice_columns >= 0 && card.gdn_slice_columns % 64 == 0, name + ": GDN slices are whole chunks");
    expect(card.wide_chunk_multiple >= 1, name + ": a wide call has columns");
    // The staged GEMV and the Q4_K tensor-core route serve the same widths.
    expect(card.ggml_staged_gemv != card.ggml_q4k_tensor_cores, name + ": one route serves GGML verify widths");
}

enum class Id { A, B };
using Route = ColumnRoute<Id>;

template <std::size_t N>
constexpr bool closed(const std::array<Route, N>& routes) {
    return column_routes_are_closed<Id>(routes);
}

void check_column_routes() {
    constexpr std::array<Route, 2> good{{{1, 8, Id::A}, {9, kAnyColumns, Id::B}}};
    static_assert(closed(good));
    static_assert(!closed(std::array<Route, 0>{}));
    static_assert(!closed(std::array<Route, 1>{{{2, kAnyColumns, Id::A}}}));                          // starts late
    static_assert(!closed(std::array<Route, 1>{{{1, 4096, Id::A}}}));                                 // ends early
    static_assert(!closed(std::array<Route, 2>{{{1, 8, Id::A}, {10, kAnyColumns, Id::B}}}));          // gap
    static_assert(!closed(std::array<Route, 2>{{{1, 8, Id::A}, {8, kAnyColumns, Id::B}}}));           // overlap
    const std::span<const Route> table(good);
    expect(column_route(table, 1) == Id::A && column_route(table, 8) == Id::A, "a band holds both its ends");
    expect(column_route(table, 9) == Id::B && column_route(table, kAnyColumns) == Id::B, "the last band is unbounded");
}

// The V100 emulates mma.sync, so decode and verify widths must stay off the small-T tensor-core kernels.
void check_volta_small_calls() {
    for (std::int32_t columns = 1; columns <= 64; ++columns) {
        expect(column_route<Q4Q5GdnInputScheduleId>(kQ4Q5GdnInputVoltaRoutes, columns) ==
                   Q4Q5GdnInputScheduleId::IndependentDirectFixed,
               "V100 GDN input streams " + std::to_string(columns) + " columns");
        expect(column_route<Q4Q5AttnInputScheduleId>(kQ4Q5AttnInputVoltaRoutes, columns) ==
                   Q4Q5AttnInputScheduleId::ParentSplitFixed,
               "V100 attention input streams " + std::to_string(columns) + " columns");
    }
}

// Which card takes which causal attention route. A build reads only its own card's row, so a value swapped
// between the rows would show up only on the other card.
void check_causal_attention() {
    const CardProfile& ampere = ninfer::kAmpereProfile;
    const CardProfile& volta  = ninfer::kVoltaProfile;
    // mma.sync runs on the RTX 3090 and is emulated on the V100, whose own kernels avoid it.
    expect(!ampere.causal_attention_fp16_flash && volta.causal_attention_fp16_flash,
           "only the V100 takes the FP16 flash prompt kernel");
    expect(ampere.h16_verify_prompt_attention && !volta.h16_verify_prompt_attention,
           "only the RTX 3090 verifies the 16-head geometry on the prompt kernel");
    expect(!ampere.int8_verify_fp16_tensor_cores && volta.int8_verify_fp16_tensor_cores,
           "only the V100 verifies INT8-G64 on its FP16 tensor-core kernel");
    // Two tokens are one row tile, the count the V100's CUDA-core path serves.
    expect(ampere.int8_verify_chunk_tokens == 0 && volta.int8_verify_chunk_tokens == 2,
           "the RTX 3090 keeps its swept chunk widths and the V100 chunks by two tokens");
    expect(ampere.small_t_split_divisor == 1 && volta.small_t_split_divisor == 2,
           "only the V100 halves the small-T splits");
    expect(ampere.small_t_batch_fills_waves && !volta.small_t_batch_fills_waves,
           "only the RTX 3090 fills its waves");
    // Kernels built for sm_70 alone: the other card's build does not define them.
    expect(!ampere.gated_attention_decode && volta.gated_attention_decode, "only the V100 has the gated decode");
    expect(ampere.rope_head_split_tokens == 0 && volta.rope_head_split_tokens == 4,
           "only the V100 splits short rope windows by heads");
}

} // namespace

int main() {
    check_profile(ninfer::kAmpereProfile, "RTX 3090");
    check_profile(ninfer::kVoltaProfile, "V100");
    check_column_routes();
    check_volta_small_calls();
    check_causal_attention();
    if (failures != 0) { return 1; }
    std::cout << "card profile: OK\n";
    return 0;
}
