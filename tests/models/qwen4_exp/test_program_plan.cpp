// The Qwen3.8-Flash-Next Program's planned device terms that are computed from the options and the
// configuration alone, and their startup checks against the loaded weights, host only.
// --shared-expert-stream: the shared expert's side-stream workspace is a named term of
// ProgramDevicePlan::fixed_bytes(), zero when the option is off, sized for the static workspace's
// widest call (a prefill chunk, a round over every lane or an MTP verification). It must cover what
// the Linear Op itself asks for (ops::linear_workspace_capacity_bytes) for the GGUF's registered
// shared-expert formats, and weights needing more are refused at startup naming the flag.
// --mtp-constrained: a verification's per-position grammar masks (one per draft and the bonus) are
// a named term too, zero when the option or MTP is off. So are --mtp-joint-acceptance's draft
// probabilities, and --hot-embedding-rows's device copy of the embedding's first rows.
// --gdn-head-map: MTP's GDN replay records (part of the speculation term) hold the 16 key heads.
// --moe-precast-input: each routed-expert call's workspace, part of the forward's workspace term,
// holds the call's A8-cast input (codes and scales, T * (2560 + 320) bytes).
// --cpu-verify-misses: the CPU miss service's device counter is a named term (its mapped channel a
// pinned one), zero when off or without MTP; MTP off and worker counts outside [1, 64] are refused.
// --gdn-async-commit: no device memory; only a verification commit the row continues from folds on
// the side stream; MTP off is refused.
// --hc-int8: the int8 copies are a named term, the size of the copies of the mixers the Program
// binds (97, or 100 with the drafter), zero when off.
// --ngram-flag-wait: the round graphs' wait counter is a named term (the flag and error word a
// pinned one), zero when off; ngram_rows_in_graph's rule.
// --partial-ram-residency: the residency term grows by the host slot table (8 bytes per expert),
// zero when off; a KV base is refused naming the flag; --vision adds the image buffer
// (kPartialVisionArenaBytes) as a fixed term instead of borrowing expert frames (#764).
// --mtp-draft-vocab: the gathered draft head is a named term (rows, then an I32 id each), zero
// without a vocabulary or MTP; load_draft_vocab filters, sorts, dedupes and pads the ids.

#include "models/qwen4_exp/execution/forward.h"
#include "models/qwen4_exp/program/expert_residency.h"
#include "models/qwen4_exp/program/program.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/offloaded_sparse_moe.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4 = ninfer::models::qwen4_exp;
namespace ex = ninfer::models::qwen4_exp::execution;
namespace ops = ninfer::ops;
using ninfer::KvCacheStorage;
using ninfer::QType;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The model's shapes: hidden 2560, shared intermediate 640 (the registered GGML problems).
constexpr std::int32_t kHidden = 2560, kShared = 640;

q4::TextConfig config() {
    q4::TextConfig c;
    c.hidden_size = kHidden;
    c.moe.emplace();
    c.moe->shared_intermediate = kShared;
    return c;
}

ex::LinearParameters linear(QType format, std::int32_t n, std::int32_t k) {
    ex::LinearParameters p;
    p.weight.qtype = format;
    p.weight.n     = n;
    p.weight.k     = k;
    p.policy       = ops::LinearPolicy::AllowA8;
    return p;
}

ex::MoeParameters shared_expert(QType gate_up, QType down) {
    ex::MoeParameters p;
    p.shared_gate = linear(gate_up, kShared, kHidden);
    p.shared_up   = linear(gate_up, kShared, kHidden);
    p.shared_down = linear(down, kHidden, kShared);
    return p;
}

// What the Linear Op asks for over calls of 1 to `columns` columns, the largest over the GGUF's
// registered shared-expert formats (gate/up IQ4_XS, IQ3_S, Q6_K; down IQ4_NL, Q8_0, Q2_0).
std::uint64_t op_capacity(std::int32_t columns) {
    std::uint64_t bytes = 0;
    for (const QType f : {QType::GGML_IQ4_XS, QType::GGML_IQ3_S, QType::GGML_Q6_K}) {
        bytes = std::max<std::uint64_t>(bytes,
                                        ops::linear_workspace_capacity_bytes(f, kShared, kHidden, ops::LinearPolicy::AllowA8, 1, columns));
    }
    for (const QType f : {QType::GGML_IQ4_NL, QType::GGML_Q8_0, QType::GGML_Q2_0}) {
        bytes = std::max<std::uint64_t>(bytes,
                                        ops::linear_workspace_capacity_bytes(f, kHidden, kShared, ops::LinearPolicy::AllowA8, 1, columns));
    }
    return bytes;
}

bool refused(std::uint64_t need, std::uint64_t planned) {
    try {
        q4::require_shared_expert_workspace(need, planned, 1024);
    } catch (const std::invalid_argument& error) {
        return std::string(error.what()).find("--shared-expert-stream") != std::string::npos;
    }
    return false;
}

// Qwen4 dense (27B-like: no routed experts, no PLE layer) and Qwen4-35B-A3B-like (routed experts
// and one PLE layer) plans. The host checks run before the plan reads the device, so the refusals
// are checked here without a GPU; a full plan needs one (its multiprocessor count).
// Everything but the feed-forward and PLE: the shared Qwen4 shape (QSA heads of 256, rotary 64,
// GDN heads of 128, indexer 4 x 128, ratio 4, budget 2048, 4 streams), three GDN layers per QSA layer.
void fill_geometry(q4::TextConfig& c, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t value_heads,
                   std::uint32_t rank) {
    c.rms_norm_eps = 1e-6F;
    c.layer_types.clear();
    c.compact_layer_indices.clear();
    c.attention_layers = c.gdn_layers = 0;
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        const auto kind = (l + 1) % 4 == 0 ? q4::MixerKind::Attention : q4::MixerKind::Gdn;
        c.layer_types.push_back(kind);
        c.compact_layer_indices.push_back(kind == q4::MixerKind::Attention ? c.attention_layers++ : c.gdn_layers++);
    }
    c.attention      = {heads, kv_heads, 256};
    c.rope.theta     = 1e7F;
    c.rope.rotary_dim = 64;
    c.rope.mrope_section = {32, 0, 0};
    c.gdn.key_heads      = 16;
    c.gdn.key_head_dim   = 128;
    c.gdn.value_heads    = value_heads;
    c.gdn.value_head_dim = 128;
    c.gdn.conv_kernel    = 4;
    c.qsa            = {4, 128, 2048, 4};
    c.hc             = {4, rank};
}

q4::TextConfig dense_config() {
    q4::TextConfig c;
    c.hidden_size             = 5120;
    c.num_hidden_layers       = 64;
    c.gdn_layers              = 48;
    c.attention_layers        = 16;
    c.vocab_size              = 248320;
    c.max_position_embeddings = 262144;
    fill_geometry(c, 24, 4, 48, 640);
    c.dense.emplace();
    c.dense->intermediate = 14336;
    return c;
}

q4::TextConfig routed_ple_config() {
    q4::TextConfig c;
    c.hidden_size             = 2048;
    c.num_hidden_layers       = 40;
    c.gdn_layers              = 30;
    c.attention_layers        = 10;
    c.vocab_size              = 248320;
    c.max_position_embeddings = 262144;
    fill_geometry(c, 16, 2, 32, 256);
    c.moe.emplace();
    c.moe->experts             = 256;
    c.moe->top_k               = 8;
    c.moe->intermediate        = 512;
    c.moe->shared_intermediate = 512;
    c.ple.emplace();
    c.ple->layer                 = 1;
    c.ple->embed_dim             = 2048;
    c.ple->conv_kernel           = 4;
    c.ple->conv_dilation         = 3;
    c.ple->ngram.ngram_size      = 3;
    c.ple->ngram.heads_per_ngram = 8;
    c.ple->ngram.vocab_size      = 248320;
    c.ple->ngram.eos_token_id    = 26;
    c.ple->ngram.ngram_vocab_size_base              = 4099;
    c.ple->ngram.make_ngram_vocab_size_divisible_by = 128;
    c.ple->table.row_bytes       = 72; // one IQ4_NL row of 128 values
    c.eos_token_id               = 26;
    return c;
}

// Whether planning refuses `o` with a message that names `flag` (any other outcome is false: a
// plan that goes on to read the device fails differently, or succeeds with a GPU).
bool plan_refuses(const q4::ProgramOptions& o, const q4::TextConfig& c, const std::string& flag,
                  std::span<const std::uint64_t> strides = {}) {
    try {
        (void)q4::Program::plan_device(o, c, 248077, strides);
    } catch (const std::invalid_argument& error) {
        return std::string(error.what()).find(flag) != std::string::npos;
    } catch (const std::exception&) {
    }
    return false;
}

// Whether planning gets past every host check: it either plans (a GPU) or stops only at reading the
// device's multiprocessor count (none).
bool plan_passes_host_checks(const q4::ProgramOptions& o, const q4::TextConfig& c,
                             std::span<const std::uint64_t> strides = {}) {
    try {
        (void)q4::Program::plan_device(o, c, 248077, strides);
        return true;
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "  refused: %s\n", error.what());
        return false;
    } catch (const std::runtime_error& error) {
        return std::string(error.what()).find("multiprocessor") != std::string::npos;
    } catch (const std::exception&) {
        return false;
    }
}

void dense_and_ple_free_plans() {
    const q4::TextConfig dense = dense_config();
    check(q4::ExpertResidency::table_bytes(dense, 4096) == 0 && q4::ExpertResidency::table_bytes(dense, 4096, true) == 0,
          "a dense model plans no expert residency tables");
    check(q4::ExpertResidency::max_frames(dense) == 0, "a dense model has no expert frames");
    // The dense SwiGLU's workspace: gate, up and product [I, T] and the input and output [H, T], BF16.
    check(ex::Forward::moe_workspace_bytes(dense, 4, false) == 14336ULL * 4 * 2 * 3 + 5120ULL * 4 * 2 * 2,
          "the dense FFN's workspace is the SwiGLU's");
    check(ex::Forward::moe_workspace_bytes(dense, 4, true) == ex::Forward::moe_workspace_bytes(dense, 4, false),
          "the precast input changes nothing on a dense model");

    q4::ProgramOptions o;
    o.max_context = 32768;
    check(plan_passes_host_checks(o, dense), "a dense, PLE-free model with default options passes the host checks");
    const std::uint64_t stride = 4096;
    check(plan_refuses(o, dense, "expert strides", std::span<const std::uint64_t>(&stride, 1)),
          "expert strides for a dense model are refused");

    const auto refused = [&](const char* flag, auto set) {
        q4::ProgramOptions bad = o;
        set(bad);
        check(plan_refuses(bad, dense, flag), std::string("a dense model refuses ") + flag);
    };
    refused("--partial-ram-residency", [](q4::ProgramOptions& x) { x.partial_ram_residency = true; });
    refused("--cpu-verify-misses", [](q4::ProgramOptions& x) {
        x.cpu_verify_misses = true;
        x.mtp_draft_tokens  = 1;
    });
    refused("--prefill-cpu-share", [](q4::ProgramOptions& x) {
        x.prefill_cpu_share_num = 1;
        x.prefill_cpu_share_den = 2;
    });
    refused("--shared-expert-stream", [](q4::ProgramOptions& x) { x.shared_expert_stream = true; });
    refused("--moe-precast-input", [](q4::ProgramOptions& x) { x.moe_precast_input = true; });
    refused("--moe-fused-route", [](q4::ProgramOptions& x) { x.moe_fused_route = true; });
    refused("--expert-cache-mib", [](q4::ProgramOptions& x) { x.expert_cache_bytes = 1ULL << 30; });
    refused("--expert-state", [](q4::ProgramOptions& x) { x.expert_state = "state.bin"; });
    refused("--vision", [](q4::ProgramOptions& x) { x.vision = true; });
    refused("kv_base_tokens", [](q4::ProgramOptions& x) { x.kv_base_tokens = 4096; });
    // The KV formats the attention reads, and the one to use instead of any other.
    for (const KvCacheStorage storage : {KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, KvCacheStorage::RotatedLloyd4KeyInt4Value}) {
        q4::ProgramOptions packed = o;
        packed.kv_cache           = storage;
        check(ops::qsa_attention_reads(storage) ? plan_passes_host_checks(packed, dense) : plan_refuses(packed, dense, "--kv-dtype int8"),
              "a packed KV cache is planned where the attention reads it, and refused elsewhere");
    }
    refused("--kv-dtype int8", [](q4::ProgramOptions& x) { x.kv_cache = KvCacheStorage::BFloat16; });
    // No PLE layer: the n-gram volume's options.
    refused("--ngram-volume", [](q4::ProgramOptions& x) { x.ngram_volume = "volume.ngram"; });
    refused("--ngram-ram-mib", [](q4::ProgramOptions& x) { x.ngram_ram_bytes = 1ULL << 30; });
    refused("--ngram-prefetch", [](q4::ProgramOptions& x) { x.ngram_prefetch = true; });
    refused("--ngram-flag-wait", [](q4::ProgramOptions& x) { x.ngram_flag_wait = true; });

    // A routed model with a PLE layer keeps its expert and n-gram options.
    const q4::TextConfig routed = routed_ple_config();
    check(q4::ExpertResidency::max_frames(routed) == 40U * 256 - 1, "a routed model's frame limit is unchanged");
    check(q4::ExpertResidency::table_bytes(routed, 16) == (40ULL * 256 + 8ULL * 16 * 40) * 4,
          "a routed model's residency tables are unchanged");
    const std::vector<std::uint64_t> strides(40, 4096);
    q4::ProgramOptions kept = o;
    kept.ngram_volume       = "volume.ngram";
    kept.ngram_prefetch     = true;
    kept.mtp_draft_tokens   = 1;
    kept.moe_precast_input  = true;
    kept.expert_state       = "state.bin";
    check(plan_passes_host_checks(kept, routed, strides),
          "a routed model with a PLE layer keeps its expert and n-gram options");
    check(plan_refuses(o, routed, "no expert banks"), "a routed model still needs its expert banks");
    // The CPU miss service serves the 35B-A3B's [256, 2048, 512] experts too.
    {
        q4::ProgramOptions cpu = kept;
        cpu.cpu_verify_misses     = true;
        cpu.prefill_cpu_share_num = 1;
        cpu.prefill_cpu_share_den = 2;
        check(plan_passes_host_checks(cpu, routed, strides),
              "the 35B-A3B shape keeps --cpu-verify-misses and --prefill-cpu-share");
    }
    // The register gate/up variant and the int8 / fused-read mixers serve the 35B-A3B's [256, 2048, 512] experts
    // and hidden 2048 too.
    {
        q4::ProgramOptions registers    = kept;
        registers.moe_gate_up_registers = true;
        check(plan_passes_host_checks(registers, routed, strides), "the 35B-A3B shape keeps --moe-gate-up-registers");
        q4::ProgramOptions mixers = kept;
        mixers.hc_int8            = true;
        mixers.hc_fused_read      = true;
        check(plan_passes_host_checks(mixers, routed, strides), "the 35B-A3B shape keeps --hc-int8 --hc-fused-read");
    }
    {
        q4::ProgramOptions bad = o;
        bad.hc_int8            = true;
        check(plan_refuses(bad, dense, "--hc-int8"), "the 27B's hidden 5120 refuses --hc-int8");
    }
    // Routed experts without a PLE layer (the n-gram options alone are refused).
    q4::TextConfig routed_only = routed;
    routed_only.ple.reset();
    q4::ProgramOptions moe_only = o;
    moe_only.moe_precast_input  = true;
    check(plan_passes_host_checks(moe_only, routed_only, strides), "a routed model without PLE keeps its expert options");
    moe_only.ngram_prefetch = true;
    check(plan_refuses(moe_only, routed_only, "--ngram-prefetch", strides),
          "a routed model without PLE refuses --ngram-prefetch");
}

} // namespace

// --hc-int8: ProgramDevicePlan::hc_int8_bytes, from the configuration, is the size of the copies of
// the mixers the Program binds (HcInt8Copies::mixers over the parameters: each layer's attn_hc and
// mlp_hc, the final mixer, and with the drafter its attn_hc, mlp_hc and final_mixer), each matrix
// rows * cols codes and rows * cols / 32 binary16 scales, plus the status word; 0 when off.
void hc_int8_plan_bytes() {
    constexpr std::uint32_t kLayers = 48, kStreams = 4, kRank = 320, kWidth = kStreams * kHidden;
    q4::TextConfig c       = config();
    c.num_hidden_layers    = kLayers;
    c.hc.streams           = kStreams;
    c.hc.rank              = kRank;
    const auto mixer       = [](std::uint32_t down_rows) {
        ex::HyperConnectionParameters p;
        p.down.weight.n = static_cast<std::int32_t>(down_rows);
        p.down.weight.k = static_cast<std::int32_t>(kWidth);
        p.up.weight.n   = static_cast<std::int32_t>(kWidth);
        p.up.weight.k   = static_cast<std::int32_t>(kRank);
        p.combine       = down_rows != kRank;
        return p;
    };
    std::vector<ex::BlockParameters> layers(kLayers);
    for (auto& block : layers) {
        block.attn_hc = mixer(kRank + kStreams);
        block.mlp_hc  = mixer(kRank + kStreams);
    }
    const ex::HyperConnectionParameters final_mixer = mixer(kRank);
    ex::MtpParameters drafter;
    drafter.attn_hc     = mixer(kRank + kStreams);
    drafter.mlp_hc      = mixer(kRank + kStreams);
    drafter.final_mixer = mixer(kRank);
    // rows * cols codes and rows * cols / 32 scales (every plane is a multiple of 256 bytes here).
    const auto copy        = [](std::uint64_t rows, std::uint64_t cols) { return rows * cols + rows * cols / 32 * 2; };
    const std::uint64_t block_mixer = copy(kRank + kStreams, kWidth) + copy(kWidth, kRank);
    const std::uint64_t last_mixer  = copy(kRank, kWidth) + copy(kWidth, kRank);
    for (const bool with_drafter : {false, true}) {
        const std::string tag = with_drafter ? "with MTP" : "without MTP";
        q4::ProgramOptions o;
        o.max_context      = 32768;
        o.mtp_draft_tokens = with_drafter ? 3 : 0;
        check(q4::plan_hc_int8(o, c) == 0, tag + ": --hc-int8 off plans no copies");
        o.hc_int8 = true;
        const auto mixers = ex::HcInt8Copies::mixers(layers, final_mixer, with_drafter ? &drafter : nullptr);
        check(mixers.size() == (with_drafter ? 100U : 97U), tag + ": the Program binds 97 mixers, 100 with the drafter");
        check(mixers.front() == &layers[0].attn_hc && mixers[1] == &layers[0].mlp_hc &&
                  mixers[2 * kLayers] == &final_mixer && (!with_drafter || mixers.back() == &drafter.final_mixer),
              tag + ": the mixers are each layer's two, the final mixer, then the drafter's");
        const std::uint64_t bound   = ex::HcInt8Copies::bytes(mixers);
        const std::uint64_t planned = q4::plan_hc_int8(o, c);
        check(planned == bound, tag + ": the plan (" + std::to_string(planned) + ") equals the bound mixers' copies (" +
                                    std::to_string(bound) + ")");
        const std::uint64_t expected = (2ULL * kLayers + (with_drafter ? 2U : 0U)) * block_mixer +
                                       (with_drafter ? 2U : 1U) * last_mixer + ex::HcInt8Copies::kStatusBytes;
        check(bound == expected, tag + ": the copies are rows * cols + rows * cols / 32 * 2 bytes per matrix");
        q4::ProgramDevicePlan plan;
        plan.hc_int8_bytes = planned;
        check(plan.fixed_bytes() == planned, tag + ": the copies are a term of fixed_bytes()");
        std::printf("--hc-int8 %s: %zu mixers, %.1f MiB of copies\n", tag.c_str(), mixers.size(),
                    static_cast<double>(planned) / (1 << 20));
    }
}

int main() {
    try {
        const q4::TextConfig c = config();

        // Off: no term, whatever the call widths.
        q4::ProgramOptions off;
        off.max_context   = 32768;
        off.prefill_chunk = 1024;
        check(!off.shared_expert_stream, "the shared expert stream is off by default");
        check(q4::plan_shared_expert_workspace(off, c) == 0, "off plans no side-stream workspace");

        // On: the widest static call is the prefill chunk, and the plan is what the Op asks for there.
        q4::ProgramOptions on = off;
        on.shared_expert_stream = true;
        check(q4::shared_expert_columns(on) == 1024, "the prefill chunk is the widest static call");
        check(q4::plan_shared_expert_workspace(on, c) == op_capacity(1024),
              "on plans exactly the Linear Op's capacity at the prefill chunk");
        for (const std::int32_t t : {1, 8, 9, 300, 4096}) {
            check(ex::Forward::shared_expert_workspace_bytes(c, t) >= op_capacity(t),
                  "the configuration's bound covers the Op's capacity at " + std::to_string(t) + " columns");
        }

        // The carve a block takes: the Op's capacity over its three Linears (never empty).
        const ex::MoeParameters block = shared_expert(QType::GGML_IQ3_S, QType::GGML_Q8_0);
        // Decode widths take no Q8_1 rows: only the sm_70 staged GGML route's room (its builds), else nothing.
        const std::size_t staged =
            std::max(ops::linear_workspace_capacity_bytes(QType::GGML_IQ3_S, kShared, kHidden, ops::LinearPolicy::AllowA8, 1, 8),
                     ops::linear_workspace_capacity_bytes(QType::GGML_Q8_0, kHidden, kShared, ops::LinearPolicy::AllowA8, 1, 8));
        check(ex::Forward::shared_expert_scratch_bytes(block, 1, 8) == std::max<std::size_t>(256, staged),
              "decode widths take only the staged route's room (the carve is at least 256 bytes)");
        check(ex::Forward::shared_expert_scratch_bytes(block, 1, 1024) ==
                  ops::linear_workspace_capacity_bytes(QType::GGML_IQ3_S, kShared, kHidden, ops::LinearPolicy::AllowA8, 1, 1024),
              "the carve is the widest input's Q8_1 rows (gate/up), as the Op reports");
        check(ex::Forward::shared_expert_scratch_bytes(block, 1, 1024) <= q4::plan_shared_expert_workspace(on, c),
              "a block's carve fits the plan");

        // The chunk is clamped to the context; a verification or a round over every lane may be wider.
        q4::ProgramOptions narrow = on;
        narrow.max_context = 300;
        check(q4::shared_expert_columns(narrow) == 300, "the chunk is clamped to max_context");
        narrow.prefill_chunk    = 4;
        narrow.mtp_draft_tokens = 7;
        check(q4::shared_expert_columns(narrow) == 8, "an MTP verification of 1 + drafts columns sizes the carve");
        narrow.prefill_chunk    = 1;
        narrow.mtp_draft_tokens = 0;
        narrow.max_concurrency  = 2;
        check(q4::shared_expert_columns(narrow) == 2, "a round over both lanes sizes the carve");
        check(q4::plan_shared_expert_workspace(narrow, c) == ex::Forward::shared_expert_workspace_bytes(c, 2),
              "the plan is the bound at the widest static call");

        // The startup check: a need within the plan starts; one byte more is refused, naming the flag.
        const std::uint64_t planned = q4::plan_shared_expert_workspace(on, c);
        check(!refused(planned, planned), "weights needing the planned scratch start");
        check(refused(planned + 1, planned), "weights needing more scratch than planned are refused naming the flag");

        // The term is part of the fixed allocations the startup VRAM check and the Program use.
        q4::ProgramDevicePlan plan;
        plan.workspace = 1000;
        check(plan.fixed_bytes() == 1000, "a plan without the side stream has no extra term");
        plan.shared_expert_workspace = planned;
        check(plan.fixed_bytes() == 1000 + planned, "fixed_bytes counts the side-stream workspace");

        // --mtp-draft-vocab: the gathered head rows (rounded up to 256 bytes), then an I32 id per row;
        // nothing without a vocabulary or without MTP, and fixed_bytes counts it.
        {
            q4::ProgramOptions dv;
            dv.max_context = 32768;
            check(q4::plan_mtp_draft_head(dv) == 0, "no draft vocabulary plans no draft head");
            dv.mtp_draft_vocab          = std::make_shared<const std::vector<std::int32_t>>(std::vector<std::int32_t>{1, 5, 9, 9});
            dv.mtp_draft_head_row_bytes = 1360; // IQ4_XS at K = 2560
            check(q4::plan_mtp_draft_head(dv) == 0, "a draft vocabulary without MTP plans nothing");
            dv.mtp_draft_tokens = 3;
            check(q4::mtp_draft_head_ids_offset(dv) == 5632, "the ids follow the rows, 256-byte aligned (4 x 1360 -> 5632)");
            check(q4::plan_mtp_draft_head(dv) == 5632 + 16, "the head term is the rows and one I32 id per row");
            q4::ProgramDevicePlan with;
            with.mtp_draft_head = q4::plan_mtp_draft_head(dv);
            check(with.fixed_bytes() == 5648, "fixed_bytes counts the draft head");
        }
        // The vocabulary file: int32 ids, out-of-range ids and repeats dropped, sorted, padded to even.
        {
            const auto path = std::filesystem::temp_directory_path() / "ninfer_draft_vocab_test.bin";
            const auto write = [&](const std::vector<std::int32_t>& v) {
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(4 * v.size()));
            };
            write({7, 3, 3, -1, 100, 5});
            const auto ids = q4::load_draft_vocab(path, 100);
            check((ids == std::vector<std::int32_t>{3, 5, 7, 7}), "ids are filtered, sorted, distinct and padded to even");
            write({4, 2});
            check((q4::load_draft_vocab(path, 100) == std::vector<std::int32_t>{2, 4}), "an even list is kept as is");
            write({100, 200, 1});
            bool threw = false;
            try { (void)q4::load_draft_vocab(path, 100); } catch (const std::exception&) { threw = true; }
            check(threw, "fewer than two usable ids are refused");
            { std::ofstream out(path, std::ios::binary | std::ios::trunc); out.write("abc", 3); }
            threw = false;
            try { (void)q4::load_draft_vocab(path, 100); } catch (const std::exception&) { threw = true; }
            check(threw, "a file that is not whole int32 ids is refused");
            std::filesystem::remove(path);
        }
        // The tokenizer's draft vocabulary: ids below 65,536, CJK-text ids below 120,000, added tokens.
        {
            check(q4::draft_vocab_cjk_bytes("\xe4\xb8\xad"), "a CJK ideograph (U+4E2D) is CJK text");
            check(q4::draft_vocab_cjk_bytes("\xe3\x81"), "a split kana lead byte is CJK text");
            check(q4::draft_vocab_cjk_bytes("\x80\xbf"), "only continuation bytes are CJK text");
            check(q4::draft_vocab_cjk_bytes("\xea\xb0\x80"), "a Hangul syllable (U+AC00) is CJK text");
            check(q4::draft_vocab_cjk_bytes("\xef\xbc\x81"), "a full-width form (U+FF01) is CJK text");
            check(!q4::draft_vocab_cjk_bytes("\xef\xbb\xbf"), "U+FEFF is not");
            check(!q4::draft_vocab_cjk_bytes(" the"), "ASCII is not");
            check(!q4::draft_vocab_cjk_bytes("\xc3\xa9t\xc3\xa9"), "Latin with accents is not");
            check(!q4::draft_vocab_cjk_bytes(""), "an empty token is not");
            const std::int32_t pub = 120010;
            const auto bytes = [](std::int32_t id) -> std::string_view {
                if (id == 70000 || id == 119999) { return "\xe4\xb8\xad"; }
                if (id == 120005) { return "\xe4\xb8\xad"; }
                return "ab";
            };
            const std::vector<int> added{120001, 5, 130000};
            const auto ids = q4::tokenizer_draft_vocab(pub, bytes, added);
            check(ids.size() == 65536 + 2 + 1 + 1, "common ids, two CJK ids, one added id and the even pad");
            check(ids[65535] == 65535 && ids[65536] == 70000 && ids[65537] == 119999 && ids[65538] == 120001 &&
                      ids[65539] == 120001,
                  "sorted, CJK only below 120,000, added ids in range, padded by repeating the last");
        }

        // --mtp-constrained: K + 1 masks of ceil(V / 32) words for a verification of K drafts.
        constexpr std::uint32_t kVocab = 248077; // 7753 words, the last one partial
        q4::ProgramOptions masks;
        masks.max_context      = 32768;
        masks.mtp_draft_tokens = 7;
        check(!masks.mtp_constrained, "MTP for constrained requests is off by default");
        check(q4::plan_mtp_constrained_masks(masks, kVocab) == 0, "off plans no verification masks");
        masks.mtp_constrained = true;
        check(q4::plan_mtp_constrained_masks(masks, kVocab) == 4ULL * 7753 * 8,
              "on plans one mask per draft and the bonus position");
        masks.mtp_draft_tokens = 2;
        check(q4::plan_mtp_constrained_masks(masks, 64) == 4ULL * 2 * 3, "the masks follow --draft-tokens");
        check(q4::plan_mtp_constrained_masks(masks, 65) == 4ULL * 3 * 3, "a partial word is a whole word");
        masks.mtp_draft_tokens = 0;
        check(q4::plan_mtp_constrained_masks(masks, kVocab) == 0, "without MTP there is nothing to mask");
        q4::ProgramDevicePlan with_masks;
        with_masks.io = 500;
        with_masks.mtp_constrained_masks = 4ULL * 7753 * 8;
        check(with_masks.fixed_bytes() == 500 + 4ULL * 7753 * 8, "fixed_bytes counts the verification masks");

        // --mtp-joint-acceptance: one FP32 probability per draft.
        q4::ProgramOptions joint;
        joint.max_context      = 32768;
        joint.mtp_draft_tokens = 7;
        check(!joint.mtp_joint_acceptance, "the joint-acceptance draft length is off by default");
        check(q4::plan_mtp_draft_probs(joint) == 0, "off plans no draft probabilities");
        joint.mtp_joint_acceptance = true;
        check(q4::plan_mtp_draft_probs(joint) == 4ULL * 7, "on plans one FP32 word per draft");
        joint.mtp_draft_tokens = 3;
        check(q4::plan_mtp_draft_probs(joint) == 4ULL * 3, "the probabilities follow --draft-tokens");
        joint.mtp_draft_tokens = 0;
        check(q4::plan_mtp_draft_probs(joint) == 0, "without MTP there is nothing to draft");
        q4::ProgramDevicePlan with_probs;
        with_probs.io              = 500;
        with_probs.mtp_draft_probs = 28;
        check(with_probs.fixed_bytes() == 528, "fixed_bytes counts the draft probabilities");

        // Refusal steering (--graft): the device table is FP32 [vectors][layers][hidden]; nothing
        // is planned without a vector, and fixed_bytes counts it.
        {
            q4::TextConfig steered_config   = config();
            steered_config.num_hidden_layers = 48;
            steered_config.hidden_size       = 2560;
            q4::ProgramOptions steered;
            steered.max_context = 32768;
            check(q4::plan_steering(steered, steered_config) == 0, "without a steering vector nothing is planned");
            for (const std::size_t vectors : {std::size_t{1}, std::size_t{3}}) {
                steered.steering.assign(vectors, std::make_shared<const q4::SteeringVector>());
                const std::uint64_t table = q4::plan_steering(steered, steered_config);
                check(table == vectors * 48ULL * 2560ULL * 4ULL,
                      "the steering table is FP32 [vectors][layers][hidden]");
                q4::ProgramDevicePlan with_steering;
                with_steering.io       = 500;
                with_steering.steering = table;
                check(with_steering.fixed_bytes() == 500 + table, "fixed_bytes counts the steering table");
            }
        }

        // The joint rule chooses each round's count; mtp_fixed_drafts (--mtp-fixed) would always verify
        // --draft-tokens. Startup refuses the pair naming both, before the device is asked anything.
        q4::TextConfig model            = config();
        model.vocab_size                = 248320;
        model.max_position_embeddings   = 262144;
        q4::ProgramOptions both;
        both.max_context          = 32768;
        both.mtp_draft_tokens     = 3;
        both.mtp_joint_acceptance = true;
        both.mtp_fixed_drafts     = true;
        bool refused              = false;
        try {
            (void)q4::Program::plan_device(both, model, 248077, {});
        } catch (const std::invalid_argument& error) {
            const std::string what = error.what();
            refused = what.find("--mtp-joint-acceptance") != std::string::npos &&
                      what.find("--mtp-fixed") != std::string::npos;
        } catch (const std::exception&) {
        }
        check(refused, "--mtp-joint-acceptance with --mtp-fixed is refused naming both");

        // --hot-embedding-rows: the device copy of the first rows is a term of fixed_bytes (the whole
        // table moves to the pinned block: test_memory_plan's hot_embedding_ledgers); above the
        // vocabulary startup refuses naming the flag, before the device is asked anything.
        q4::ProgramOptions hot;
        hot.max_context = 32768;
        check(hot.hot_embedding_rows == 0, "hot embedding rows are off by default");
        check(q4::plan_hot_embedding(model.vocab_size, model.hidden_size, hot.hot_embedding_rows).hot == 0,
              "off plans no hot rows");
        check(q4::plan_hot_embedding(model.vocab_size, model.hidden_size, 8192).hot == 8192ULL * 1360,
              "8192 hot rows plan 8192 rows of 1360 bytes");
        q4::ProgramDevicePlan with_hot;
        with_hot.io            = 500;
        with_hot.hot_embedding = 8192ULL * 1360;
        check(with_hot.fixed_bytes() == 500 + 8192ULL * 1360, "fixed_bytes counts the hot embedding rows");
        hot.hot_embedding_rows = model.vocab_size + 1;
        refused                = false;
        try {
            (void)q4::Program::plan_device(hot, model, 248077, {});
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("--hot-embedding-rows") != std::string::npos;
        } catch (const std::exception&) {
        }
        check(refused, "--hot-embedding-rows above the vocabulary is refused naming the flag");

        // --gdn-head-map: MTP's GDN replay records hold the 16 key heads (the tiled map) instead of one
        // key head per value head (the copy route), so their key plane shrinks by two thirds. The
        // records are the GDN share of ProgramDevicePlan::speculation (SpecLayout::plan takes its GDN
        // bytes from plan_gdn_record_bytes and binds gdn_records_spec), zero without MTP.
        q4::TextConfig flash          = config();
        flash.gdn_layers              = 36;
        flash.gdn.key_heads           = 16;
        flash.gdn.key_head_dim        = 128;
        flash.gdn.value_heads         = 48;
        flash.gdn.value_head_dim      = 128;
        q4::ProgramOptions copies;
        copies.max_context = 32768;
        check(!copies.gdn_head_map, "the GDN head map is off by default");
        const auto copy_spec = q4::gdn_records_spec(flash, 8, false);
        const auto map_spec  = q4::gdn_records_spec(flash, 8, true);
        check(copy_spec.qk_heads == 48 && copy_spec.head_map == ninfer::GdnHeadMap::Blocked,
              "the copy route records one key head per value head under the blocked map");
        check(map_spec.qk_heads == 16 && map_spec.head_map == ninfer::GdnHeadMap::Tiled,
              "the head map records the 16 key heads under the tiled map");
        check(map_spec.value_heads == 48 && map_spec.conv_channels == 10240 && map_spec.layers == 36 &&
                  map_spec.width == 8 && map_spec.record_capacity == 1,
              "the head map leaves the other record extents");
        check(q4::plan_gdn_record_bytes(copies, flash) == 0, "no MTP plans no GDN records");
        copies.mtp_draft_tokens = 7;
        q4::ProgramOptions mapped = copies;
        mapped.gdn_head_map       = true;
        // Planes of 36 layers x 8 columns: conv 10240 BF16, key H x 128 BF16, value 48 x 128 BF16, gate
        // 2 x 48 FP32 (each a multiple of 256 bytes).
        const std::uint64_t cells = 36ULL * 8, conv = cells * 10240 * 2, value = cells * 48 * 128 * 2,
                            gate = cells * 2 * 48 * 4;
        check(q4::plan_gdn_record_bytes(copies, flash) == conv + cells * 48 * 128 * 2 + value + gate,
              "the copy route's records hold 48 key heads");
        check(q4::plan_gdn_record_bytes(mapped, flash) == conv + cells * 16 * 128 * 2 + value + gate,
              "the head map's records hold 16 key heads");
        check(q4::plan_gdn_record_bytes(copies, flash) - q4::plan_gdn_record_bytes(mapped, flash) ==
                  cells * 32 * 128 * 2,
              "the head map saves 32 key heads of records (2.25 MiB at 7 drafts)");

        // --moe-precast-input: the routed experts' workspace grows by the A8 planes of the call's
        // columns (each 256-byte aligned), at every width the forward plans (decode, a verification,
        // a wide call past the narrow route, a prefill chunk), and the forward's MoE term with it.
        check(!q4::ProgramOptions{}.moe_precast_input, "the MoE precast input is off by default");
        q4::TextConfig experts = flash;
        experts.moe->experts   = 512;
        experts.moe->top_k     = 10;
        for (const std::int32_t t : {1, 8, 9, 1024}) {
            const auto plane          = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
            const std::uint64_t cast  = plane(2560ULL * t) + plane(320ULL * t);
            const std::int32_t routed = 10 * t, jobs = std::min(512, routed);
            check(ops::moe_experts_workspace_bytes(jobs, routed, t, true) -
                          ops::moe_experts_workspace_bytes(jobs, routed, t, false) ==
                      cast,
                  "the precast input adds its two planes to the experts' workspace at T = " + std::to_string(t));
            check(ex::Forward::moe_workspace_bytes(experts, t, true) -
                          ex::Forward::moe_workspace_bytes(experts, t, false) ==
                      cast,
                  "the forward's MoE term plans the precast planes at T = " + std::to_string(t));
        }
        // --moe-gate-up-registers allocates nothing: the register kernel reads the precast planes in
        // place and needs no workspace of its own (moe_experts_workspace_bytes does not take it).
        check(!q4::ProgramOptions{}.moe_gate_up_registers, "the register gate/up kernel is off by default");
        // --moe-fused-route allocates nothing either: the one launch writes the same routing and
        // dispatch arrays the two Ops write, in the same carve.
        check(!q4::ProgramOptions{}.moe_fused_route, "the one-launch MoE route and dispatch is off by default");
        // --ggml-decode-mma: the Forward refuses, at construction, a GGML projection the option
        // would move to the int8 tensor-core route unless its weight starts on 16 bytes; a
        // projection the option leaves alone (A16 policy, BF16 weight) is not its concern.
        {
            ex::LinearParameters ggml;
            ggml.weight.layout = ninfer::QuantLayout::GgmlBlocks;
            ggml.policy        = ops::LinearPolicy::AllowA8;
            alignas(16) static const std::uint8_t bytes[32] = {};
            ggml.weight.qdata = bytes;
            check(ex::Forward::ggml_decode_mma_aligned(ggml), "an aligned GGML projection suits the mma route");
            ggml.weight.qdata = bytes + 8;
            check(!ex::Forward::ggml_decode_mma_aligned(ggml), "a GGML projection off 16 bytes is refused");
            ex::LinearParameters a16 = ggml;
            a16.policy               = ops::LinearPolicy::A16Only;
            check(ex::Forward::ggml_decode_mma_aligned(a16), "a projection the option does not move is not checked");
            ex::LinearParameters dense;
            dense.weight.layout = ninfer::QuantLayout::RowSplit;
            dense.policy        = ops::LinearPolicy::AllowA8;
            dense.weight.qdata  = bytes + 8;
            check(ex::Forward::ggml_decode_mma_aligned(dense), "a non-GGML weight is not checked");
        }

        // --cpu-verify-misses: the CPU miss service's device counter is a term of fixed_bytes and its
        // mapped channel (with the calls' error word) is pinned host memory for the RAM ledger, both
        // zero when off or without MTP. The verification channel serves calls of up to a
        // verification's width and its default 4 jobs; without MTP, or with a worker count outside
        // [1, 64], startup refuses naming the flag before the device is asked anything.
        namespace om = ops::offloaded_moe;
        q4::ProgramOptions leg;
        leg.max_context = 32768;
        check(!leg.cpu_verify_misses && leg.cpu_verify_workers == 6,
              "the CPU leg is off by default and its team has 6 threads");
        leg.mtp_draft_tokens = 7;
        check(q4::plan_cpu_misses(leg).device == 0 && q4::plan_cpu_misses(leg).pinned == 0,
              "off plans no CPU channel");
        leg.cpu_verify_misses   = true;
        leg.cpu_verify_workers  = 12;
        const q4::CpuMissPlan served = q4::plan_cpu_misses(leg);
        check(served.device == 4, "on plans the service's 4-byte request counter on the device");
        check(served.pinned == sizeof(om::MissRequest) + 2ULL * 2560 * 8 + 2ULL * 2560 * 16 * 8 + 64 + 64,
              "on pins the request, x for 8 columns, y for 16 jobs (a slow link's) of 8 columns, the done line "
              "and the error word");
        check(served.workers == 12 && served.verify_jobs == 4 && served.verify_jobs_slow_link == 16 &&
                  served.verify_columns == 8 && served.pcie_divisor == 3 && served.max_jobs == 16 &&
                  served.max_columns == 8,
              "the service takes the worker count, 4 jobs (16 on a slow link), the verification's 8 columns and "
              "divisor 3");
        check(served.prefill_jobs == 0 && served.prefill_columns == 0 && served.share_den == 0,
              "--cpu-verify-misses alone plans no prefill channel");
        leg.mtp_draft_tokens = 3;
        check(q4::plan_cpu_misses(leg).max_columns == 4 &&
                  q4::plan_cpu_misses(leg).pinned == served.pinned - 2ULL * 2560 * 4,
              "the column cap and the x buffer follow --draft-tokens");
        leg.mtp_draft_tokens = 0;
        check(q4::plan_cpu_misses(leg).device == 0, "without MTP there is nothing to verify");
        q4::ProgramDevicePlan with_leg;
        with_leg.io         = 500;
        with_leg.cpu_misses = 4;
        check(with_leg.fixed_bytes() == 504, "fixed_bytes counts the CPU service's counter");

        // --prefill-cpu-share: the same service, started for it alone (no MTP needed), its buffers sized
        // for every miss of a prefill call (kMaxCpuJobs jobs; the wider of the chunk and a streamed
        // call's 4,096 columns, at most kMaxCpuCallColumns and the context); with --cpu-verify-misses
        // too, one service holds both channels. The worker team's buffers are pageable demand.
        q4::ProgramOptions share;
        share.max_context   = 32768;
        share.prefill_chunk = 1024;
        check(share.prefill_cpu_share_num == 0 && share.prefill_cpu_share_den == 1, "the prefill CPU share is off by default");
        check(q4::plan_cpu_misses(share).device == 0, "the share off plans no service");
        share.prefill_cpu_share_num = 3;
        share.prefill_cpu_share_den = 5;
        const q4::CpuMissPlan prefill = q4::plan_cpu_misses(share);
        check(prefill.device == 4 && prefill.workers == 6, "the share alone starts the service: its counter, 6 threads");
        check(prefill.prefill_jobs == om::kMaxCpuJobs && prefill.prefill_columns == 8192 && prefill.share_num == 3 &&
                  prefill.share_den == 5 && prefill.verify_jobs == 0 && prefill.max_jobs == om::kMaxCpuJobs &&
                  prefill.max_columns == 8192,
              "the prefill channel takes up to 512 jobs of calls of up to a streamed call's 8192 columns at 3 / 5");
        check(prefill.pinned == sizeof(om::MissRequest) + 2ULL * 2560 * 8192 + 2ULL * 2560 * 512 * 8 + 64 + 64,
              "the share pins x for 8192 columns and y for 512 jobs of 8 columns");
        const std::uint64_t per_job = 8ULL * (2560 + 4 * 80 + 640 + 4 * 20) + sizeof(om::RecordGeometry) + sizeof(om::CpuExpertJob);
        check(prefill.pageable == 512 * per_job && served.pageable == 16 * per_job,
              "the worker team's buffers for 512 (share) or 16 (verification, a slow link's) jobs are pageable "
              "demand");
        check(q4::plan_cpu_misses(q4::ProgramOptions{}).pageable == 0, "off plans no pageable buffers");
        share.prefill_chunk = 16384;
        check(q4::plan_cpu_misses(share).prefill_columns == om::kMaxCpuCallColumns,
              "a chunk above 8192 columns leaves its wider calls on the GPU");
        share.prefill_chunk = 512;
        check(q4::plan_cpu_misses(share).prefill_columns == 8192, "a small chunk still serves streamed calls");
        // Partial RAM residency streams nothing: the channel is sized for the static chunk only.
        share.partial_ram_residency = true;
        check(q4::plan_cpu_misses(share).prefill_columns == 512 &&
                  q4::plan_cpu_misses(share).pinned ==
                      sizeof(om::MissRequest) + 2ULL * 2560 * 512 + 2ULL * 2560 * 512 * 8 + 64 + 64,
              "without an expert stream the prefill channel holds the chunk's 512 columns");
        share.prefill_chunk = 16384;
        check(q4::plan_cpu_misses(share).prefill_columns == om::kMaxCpuCallColumns,
              "partial residency: a chunk above 8192 columns still leaves its calls on the GPU");
        share.partial_ram_residency = false;
        share.prefill_chunk = 1024;
        share.max_context   = 300;
        check(q4::plan_cpu_misses(share).prefill_columns == 300, "the context bounds the chunk");
        share.max_context       = 32768;
        share.cpu_verify_misses = true;
        share.mtp_draft_tokens  = 7;
        const q4::CpuMissPlan both_uses = q4::plan_cpu_misses(share);
        check(both_uses.verify_jobs == 4 && both_uses.verify_columns == 8 && both_uses.prefill_jobs == om::kMaxCpuJobs &&
                  both_uses.max_jobs == om::kMaxCpuJobs && both_uses.max_columns == 8192 && both_uses.pinned == prefill.pinned &&
                  both_uses.device == 4,
              "both options share one service sized for the larger use");
        const auto refuses = [&](const q4::ProgramOptions& o, const char* flag) {
            try {
                (void)q4::Program::plan_device(o, model, 248077, {});
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find(flag) != std::string::npos;
            } catch (const std::exception&) {
            }
            return false;
        };
        check(refuses(leg, "--cpu-verify-misses"), "--cpu-verify-misses without MTP is refused naming the flag");
        leg.mtp_draft_tokens   = 3;
        leg.cpu_verify_workers = 0;
        check(refuses(leg, "--cpu-verify-workers"), "--cpu-verify-workers 0 is refused naming the flag");
        leg.cpu_verify_workers = 65;
        check(refuses(leg, "--cpu-verify-workers"), "--cpu-verify-workers 65 is refused naming the flag");
        q4::ProgramOptions bad_share = leg;
        bad_share.cpu_verify_workers    = 6;
        bad_share.cpu_verify_misses     = false;
        bad_share.prefill_cpu_share_num = 6;
        bad_share.prefill_cpu_share_den = 5;
        check(refuses(bad_share, "--prefill-cpu-share"), "a share above 1 is refused naming the flag");
        bad_share.prefill_cpu_share_num = 0;
        bad_share.prefill_cpu_share_den = 0;
        check(refuses(bad_share, "--prefill-cpu-share"), "a zero denominator is refused naming the flag");
        bad_share.prefill_cpu_share_den = 32768;
        check(refuses(bad_share, "--prefill-cpu-share"), "a denominator above 32767 is refused naming the flag");

        // --gdn-async-commit: a stream and two events, no device memory (no ProgramDevicePlan term).
        // A verification commit folds on the side stream only when the option is on, MTP is on and
        // the row continues; a terminal commit folds on the device stream before the Engine sees the
        // round. Without MTP startup refuses naming the flag, before the device is asked anything.
        q4::ProgramOptions fold;
        fold.max_context = 32768;
        check(!fold.gdn_async_commit, "the GDN commit on a side stream is off by default");
        fold.mtp_draft_tokens = 3;
        check(!q4::gdn_fold_on_side_stream(fold, false) && !q4::gdn_fold_on_side_stream(fold, true),
              "off folds every commit on the device stream");
        fold.gdn_async_commit = true;
        check(q4::gdn_fold_on_side_stream(fold, false), "on, a commit the row continues from folds on the side stream");
        check(!q4::gdn_fold_on_side_stream(fold, true), "on, a terminal commit folds on the device stream");
        fold.mtp_draft_tokens = 0;
        check(!q4::gdn_fold_on_side_stream(fold, false), "without MTP nothing folds on the side stream");
        check(refuses(fold, "--gdn-async-commit") && refuses(fold, "--spec mtp"),
              "--gdn-async-commit without MTP is refused naming the flag and --spec mtp");

        // --hc-fused-read: its share of the static workspace (and the drafter step's) is the read's
        // second inject, the A8 planes of x and the Op's own workspace (the int8 mixer's partials and
        // inverse RMS, then the routing counters; held for the layer) at the widest call it serves
        // (16 columns), each 256-byte aligned; 0 when off. Without --hc-int8 startup refuses naming
        // both.
        check(!q4::ProgramOptions{}.hc_fused_read, "the fused hyper-connection read is off by default");
        {
            q4::TextConfig mixers = flash;
            mixers.hc.streams     = 4;
            mixers.hc.rank        = 320;
            q4::ProgramOptions read;
            read.max_context = 32768;
            read.hc_int8     = true;
            check(q4::plan_hc_fused_read_workspace(read, mixers, 1024) == 0, "off plans no fused-read workspace");
            read.hc_fused_read = true;
            const auto plane   = [](std::uint64_t n) { return (n + 255) / 256 * 256; };
            for (const std::int32_t t : {1, 8, 16, 17, 1024}) {
                const std::uint64_t c    = static_cast<std::uint64_t>(std::min(t, 16));
                const std::uint64_t op   = plane(4ULL * 324 * c * 4) + plane(4ULL * c * 4) + 256;
                const std::uint64_t want = plane(4ULL * c * 4) + plane(2560ULL * c) + plane(320ULL * c) + op;
                check(ops::hc_fused_read_workspace_capacity_bytes(4, 320, static_cast<std::int32_t>(c)) == op,
                      "the Op's workspace is the int8 mixer's plus the counters at T = " + std::to_string(t));
                check(q4::plan_hc_fused_read_workspace(read, mixers, t) == want,
                      "the fused read plans its inject, A8 planes and own workspace at T = " + std::to_string(t));
                check(ex::Forward::hc_fused_read_workspace_bytes(mixers, t) == want,
                      "the forward's fused-read term at T = " + std::to_string(t));
            }
            check(ops::kHcFusedReadExtraWorkspaceBytes == 256, "the Op's counters take 256 bytes");
            read.hc_int8 = false;
            check(refuses(read, "--hc-fused-read") && refuses(read, "--hc-int8"),
                  "--hc-fused-read without --hc-int8 is refused naming both flags");
        }
        {
            // --moe-gate-up-registers without --moe-precast-input: refused by the plan (so by
            // every Program, before any call), naming both flags. (The pair with the precast input
            // plans on a real configuration only; this test's would stop the plan elsewhere.)
            q4::ProgramOptions registers;
            registers.max_context           = 32768;
            registers.moe_gate_up_registers = true;
            check(refuses(registers, "--moe-gate-up-registers") && refuses(registers, "--moe-precast-input"),
                  "--moe-gate-up-registers without --moe-precast-input is refused naming both flags");
        }

        // --ngram-flag-wait: the round graphs' wait counter is a 4-byte term of fixed_bytes and the
        // mapped flag and error word (a 64-byte line each) are pinned host memory for the RAM ledger,
        // both zero when off. A round runs as one graph only with the option and CUDA graphs on, and
        // once its two parts have run eagerly, and not with CUDA_LAUNCH_BLOCKING=1; anything else
        // keeps the two parts. Nothing is refused:
        // two lanes, MTP, vision and --no-cuda-graph all run (the last two parts only).
        {
            q4::ProgramOptions flag;
            flag.max_context = 32768;
            check(!flag.ngram_flag_wait, "the in-graph n-gram flag wait is off by default");
            check(q4::plan_ngram_flag_wait(flag).device == 0 && q4::plan_ngram_flag_wait(flag).pinned == 0,
                  "off plans no flag");
            check(!q4::ngram_rows_in_graph(flag, true), "off keeps the round's two parts");
            flag.ngram_flag_wait = true;
            check(q4::plan_ngram_flag_wait(flag).device == 4, "on plans the waits' 4-byte counter on the device");
            check(q4::plan_ngram_flag_wait(flag).pinned == 128, "on pins the flag and the error word, a line each");
            check(q4::ngram_rows_in_graph(flag, true), "on, a round whose parts ran eagerly runs as one graph");
            check(!q4::ngram_rows_in_graph(flag, false), "on, a round's first (eager) run keeps the two parts");
            check(!q4::ngram_rows_in_graph(flag, true, true),
                  "on, with launches serialized (CUDA_LAUNCH_BLOCKING=1) the round keeps the two parts");
            flag.use_cuda_graph = false;
            check(!q4::ngram_rows_in_graph(flag, true), "without CUDA graphs the round keeps the two parts");
            flag.use_cuda_graph   = true;
            flag.mtp_draft_tokens = 3;
            flag.max_concurrency  = 2;
            check(q4::plan_ngram_flag_wait(flag).device == 4 && q4::ngram_rows_in_graph(flag, true),
                  "MTP and two lanes change neither the plan nor the rule");
            q4::ProgramDevicePlan with_flag;
            with_flag.io              = 500;
            with_flag.ngram_flag_wait = 4;
            check(with_flag.fixed_bytes() == 504, "fixed_bytes counts the flag waits' counter");
        }

        {
            q4::TextConfig moe = config();
            moe.num_hidden_layers = 48;
            moe.moe->experts      = 512;
            moe.moe->top_k        = 10;
            const std::uint64_t off_bytes = q4::ExpertResidency::table_bytes(moe, 4096);
            check(q4::ExpertResidency::table_bytes(moe, 4096, true) - off_bytes == 48ULL * 512 * 8,
                  "partial RAM residency's host slot table is 8 bytes per expert in the residency term");
            check(off_bytes == (48ULL * 512 + 10ULL * 4096 * 48) * 4, "off, the residency term is unchanged");
            q4::TextConfig shapes          = config();
            shapes.vocab_size              = 248320;
            shapes.max_position_embeddings = 262144;
            q4::ProgramOptions partial;
            partial.max_context           = 32768;
            partial.partial_ram_residency = true;
            const auto refuses = [&](const q4::ProgramOptions& o, const char* flag) {
                try {
                    (void)q4::Program::plan_device(o, shapes, 248077, {});
                } catch (const std::invalid_argument& error) {
                    return std::string(error.what()).find(flag) != std::string::npos;
                } catch (const std::exception&) {
                }
                return false;
            };
            q4::ProgramOptions images = partial;
            images.vision             = true;
            // Accepted now (#764): on a well-formed routed model, planning goes past every host check
            // (it stops only at reading the device).
            const q4::TextConfig routed = routed_ple_config();
            const std::vector<std::uint64_t> banks(routed.num_hidden_layers, 1ULL << 20);
            check(plan_passes_host_checks(images, routed, banks), "--partial-ram-residency with --vision is accepted");
            q4::ProgramOptions full    = images;
            full.partial_ram_residency = false;
            check(q4::plan_vision_arena(images) == q4::kPartialVisionArenaBytes && q4::plan_vision_arena(partial) == 0 &&
                      q4::plan_vision_arena(full) == 0,
                  "--partial-ram-residency with --vision plans the image buffer; text only or full residency, none");
            q4::ProgramDevicePlan arena;
            arena.io           = 500;
            arena.vision_arena = 12;
            check(arena.fixed_bytes() == 512, "fixed_bytes counts the image buffer");
            q4::ProgramOptions base = partial;
            base.kv_base_tokens     = 4096;
            check(refuses(base, "--partial-ram-residency"), "--partial-ram-residency with a KV base is refused");
        }

        hc_int8_plan_bytes();
        dense_and_ple_free_plans();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) { return 1; }
    std::printf("program plan checks passed\n");
    return 0;
}
