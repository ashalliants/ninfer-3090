// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// The pure parts of starting NemoChonk (runtime/engine/nemochonk_plan.h): the options it serves and the ones it
// refuses, by flag and by the model's name, the chunk bound, the lane count (--max-concurrency, 1 to 8) and the
// pacing options it serves only with several lanes, and the device memory arithmetic and refusals that say what to
// lower (every lane's state and checkpoints). Header only: no device, no artifact.

#include "runtime/engine/nemochonk_plan.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::runtime;
using ninfer::models::nemochonk::ExpertPlacement;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

bool has(const std::string& message, const char* part) { return message.find(part) != std::string::npos; }

EngineOptions valid() {
    EngineOptions options;
    options.artifact_path                    = "nemochonk.ninfer";
    options.max_context                      = 8192;
    options.kv_capacity                      = KvCapacityPolicy::explicit_capacity(8192);
    options.context_cache.device_state_slots = 1;
    return options;
}

void options() {
    const NemochonkPlan plan = plan_nemochonk_options(valid());
    check(plan.lanes == 1, "one lane by default (the Engine's --max-concurrency)");
    check(plan.max_context == 8192, "the context is the option's");
    check(plan.expert_cache_bytes == kNemochonkDefaultExpertCacheBytes, "the expert cache defaults to 8 GiB");
    check(plan.prefill_chunk >= 1 && plan.prefill_chunk <= kSingleLaneMaxPrefillChunk, "the default chunk is inside the forward's bound");
    EngineOptions large = valid();
    large.prefill_chunk = 100000;
    check(plan_nemochonk_options(large).prefill_chunk == kSingleLaneMaxPrefillChunk, "a chunk is bounded by the forward's widest call");
    EngineOptions sized = valid();
    sized.flash_next.expert_cache_bytes = 3ULL << 30;
    check(plan_nemochonk_options(sized).expert_cache_bytes == (3ULL << 30), "--expert-cache-mib sets the cache");

    for (std::uint32_t n = 1; n <= kNemochonkMaxLanes; ++n) {
        EngineOptions lanes   = valid();
        lanes.max_concurrency = n;
        check(plan_nemochonk_options(lanes).lanes == n, "1 to 8 lanes are served");
    }
    EngineOptions nine   = valid();
    nine.max_concurrency = kNemochonkMaxLanes + 1;
    const std::string many = refusal([&] { (void)plan_nemochonk_options(nine); });
    check(has(many, "--max-concurrency") && has(many, "NemoChonk") && has(many, "8"), "nine lanes are refused, naming the model, the flag and the bound");
    check(!has(many, "DeepSeek"), "the refusal does not name DeepSeek-V4");

    // Pacing between lanes: served with several lanes, refused (it would do nothing) with one.
    EngineOptions paced                          = valid();
    paced.prefill_schedule.stall_budget_ms      = 400;
    paced.prefill_schedule.decode_share_percent = 30;
    check(has(refusal([&] { (void)plan_nemochonk_options(paced); }), "--prefill-stall-budget-ms"), "pacing with one lane is refused");
    paced.max_concurrency = 4;
    check(refusal([&] { (void)plan_nemochonk_options(paced); }).empty(), "pacing with four lanes is served");
    EngineOptions yield                        = valid();
    yield.max_concurrency                      = 4;
    yield.prefill_schedule.yield_remaining_ms = 5000;
    check(has(refusal([&] { (void)plan_nemochonk_options(yield); }), "--prefill-yield-remaining-ms"), "yielding a prefill (a pause) is refused");
    // --spec mtp: its own MTP layer, 1 to 4 drafts with --draft-tokens, with any number of lanes.
    EngineOptions spec4       = valid();
    spec4.max_concurrency     = 4;
    spec4.speculative.backend = SpeculativeBackend::Mtp;
    check(has(refusal([&] { (void)plan_nemochonk_options(spec4); }), "--draft-tokens 1 to 4"), "--spec mtp needs --draft-tokens, as the parsers do");
    spec4.speculative.draft_tokens = 2;
    check(plan_nemochonk_options(spec4).drafts == 2 && plan_nemochonk_options(spec4).lanes == 4, "--spec mtp drafts with four lanes too");
    EngineOptions ngram                  = spec4;
    ngram.speculative.ngram_draft_tokens = 15;
    check(has(refusal([&] { (void)plan_nemochonk_options(ngram); }), "--ngram-draft-tokens"), "n-gram drafting is refused, not ignored");
    ngram.speculative = {.ngram_draft_tokens = 15};
    check(has(refusal([&] { (void)plan_nemochonk_options(ngram); }), "--ngram-draft-tokens"), "nor without --spec mtp");
    for (int form = 0; form < 3; ++form) { // auto, off, a table
        EngineOptions batch                       = spec4;
        batch.speculative.mtp_batch_drafts_given = true;
        batch.speculative.mtp_batch_drafts_off   = form == 1;
        if (form == 2) { batch.speculative.mtp_batch_drafts = {2, 1}; }
        check(has(refusal([&] { (void)plan_nemochonk_options(batch); }), "--mtp-batch-drafts"), "--mtp-batch-drafts is refused, not ignored");
    }
    check(plan_nemochonk_options(valid()).drafts == 0, "no --spec: no drafts");
    // What a server asks for without --spec: drafts for one request at a time only, marked as nobody's request.
    check(nemochonk_default_drafts(1) == 2 && nemochonk_default_drafts(2) == 0 && nemochonk_default_drafts(4) == 0, "only one lane drafts by default");
    check(!plan_nemochonk_options(spec4).drafts_by_default, "--spec mtp is not a default");
    EngineOptions implied                  = valid();
    implied.speculative.backend            = SpeculativeBackend::Mtp;
    implied.speculative.backend_by_default = true;
    implied.speculative.draft_tokens       = nemochonk_default_drafts(1);
    check(plan_nemochonk_options(implied).drafts == 2 && plan_nemochonk_options(implied).drafts_by_default, "default drafts are marked");
    {
        const NemochonkDeviceNeed need{.dense = 6ULL << 30};
        const NemochonkExpertChoice inclusive{.resident = true, .inclusive = true};
        check(nemochonk_keep_default_drafts(inclusive, need, need.total()) && nemochonk_keep_default_drafts(inclusive, need, 0),
              "default drafts stay when everything fits");
        check(!nemochonk_keep_default_drafts(inclusive, need, need.total() - 1), "default drafts go when the VRAM does not hold the layer");
        check(!nemochonk_keep_default_drafts({.resident = true}, need, need.total()), "default drafts go when records lose their home in RAM");
        check(!nemochonk_keep_default_drafts({}, need, need.total()), "default drafts go with file-backed experts");
    }
    {
        // A start that fails while default drafts are loaded runs once more without them; any other failure is final.
        int starts = 0;
        std::string why;
        const auto failing = [&](bool kept, int failures) {
            starts = 0;
            why.clear();
            return [&, kept, failures](const NemochonkPlan& plan, bool& default_drafting, const std::string& dropped) {
                ++starts;
                why              = dropped;
                default_drafting = kept && plan.drafts != 0;
                if (starts <= failures) { throw std::runtime_error("no memory " + std::to_string(starts)); }
                return plan.drafts;
            };
        };
        const NemochonkPlan plan = plan_nemochonk_options(implied);
        check(start_nemochonk(plan, failing(true, 0)) == 2 && starts == 1 && why.empty(), "a start that works keeps the default drafts");
        check(start_nemochonk(plan, failing(true, 1)) == 0 && starts == 2 && has(why, "no memory 1"), "a failed start runs again without default drafts");
        check(has(refusal([&] { (void)start_nemochonk(plan, failing(true, 2)); }), "no memory 2") && starts == 2, "the second failure is reported");
        check(has(refusal([&] { (void)start_nemochonk(plan, failing(false, 1)); }), "no memory 1") && starts == 1, "without default drafts the first failure is final");
    }
    EngineOptions spec            = valid();
    spec.speculative.backend      = SpeculativeBackend::Mtp;
    spec.speculative.draft_tokens = 3;
    check(plan_nemochonk_options(spec).drafts == 3, "--draft-tokens sets the drafts");
    spec.speculative.draft_tokens = 5;
    check(has(refusal([&] { (void)plan_nemochonk_options(spec); }), "--draft-tokens 1 to 4"), "more than four drafts are refused");
    EngineOptions other       = valid();
    other.speculative.backend = SpeculativeBackend::DFlash2;
    check(has(refusal([&] { (void)plan_nemochonk_options(other); }), "--spec mtp"), "other drafters are refused");
    EngineOptions bare                  = valid();
    bare.speculative.draft_tokens       = 2;
    check(has(refusal([&] { (void)plan_nemochonk_options(bare); }), "needs --spec mtp"), "--draft-tokens without --spec is refused");
    EngineOptions vision = valid();
    vision.enable_vision = true;
    check(has(refusal([&] { (void)plan_nemochonk_options(vision); }), "--vision"), "vision is refused");
    EngineOptions engram = valid();
    engram.flash_next.engram_dir = "engram";
    check(has(refusal([&] { (void)plan_nemochonk_options(engram); }), "--engram-dir"), "--engram-dir is refused");
    EngineOptions host = valid();
    host.context_cache.host_capacity_bytes = 1ULL << 30;
    check(has(refusal([&] { (void)plan_nemochonk_options(host); }), "--host-context-mib"), "a host context cache is refused");
}

void device_fit() {
    NemochonkDeviceNeed need;
    need.dense     = 10ULL << 30;
    need.state     = 2ULL << 30;
    need.workspace = 1ULL << 30;
    check(refusal([&] { check_nemochonk_device_fit(need, 24ULL << 30); }).empty(), "14 GiB fits a 24 GiB card");
    const std::string context = refusal([&] { check_nemochonk_device_fit(need, 13ULL << 30); });
    check(has(context, "--max-context") && has(context, "NemoChonk"), "state larger than the workspace: lower the context");
    NemochonkDeviceNeed wide = need;
    wide.state     = 1ULL << 29;
    wide.workspace = 3ULL << 30;
    check(has(refusal([&] { check_nemochonk_device_fit(wide, 13ULL << 30); }), "--prefill-chunk"), "workspace larger than the state: lower the chunk");
    check(has(refusal([&] { check_nemochonk_device_fit(need, 10ULL << 30); }), "dense weights alone"), "dense weights that do not fit are named");
    // Matrices that stay BF16 count on top of the plan's dense weights.
    check(refusal([&] { check_nemochonk_fallback_fit(need, 10ULL << 30, 24ULL << 30); }).empty(), "14 GiB and 10 more of BF16 fit 24 GiB");
    check(has(refusal([&] { check_nemochonk_fallback_fit(need, 11ULL << 30, 24ULL << 30); }), "does not fit in device memory: the dense weights take 21.0 GiB"),
          "a BF16 fallback past the free memory is refused with the weights' real size");

    // Four lanes: their states and checkpoints count, and the refusal names --max-concurrency beside --max-context.
    NemochonkDeviceNeed lanes = need;
    lanes.lanes       = 4;
    lanes.state       = 6ULL << 30;
    lanes.checkpoints = 1ULL << 28;
    check(lanes.total() == need.dense + lanes.state + lanes.checkpoints + need.workspace + kDsv4DeviceReserveBytes, "the total counts every lane's checkpoints");
    check(refusal([&] { check_nemochonk_device_fit(lanes, 24ULL << 30); }).empty(), "four lanes' 6.25 GiB fits beside 10 GiB of weights on 24 GiB");
    const std::string four = refusal([&] { check_nemochonk_device_fit(lanes, 16ULL << 30); });
    check(has(four, "--max-concurrency") && has(four, "--max-context") && has(four, "4 lanes"), "lanes' state that does not fit: lower the context or the lanes");
}

// The lanes' arithmetic the instance does with forward_bytes(): every lane keeps kNemochonkCheckpointsPerLane
// checkpoints of its GDP states. At the model's shape one lane's state is 28 MB of GDP states and 660 bytes a
// position a DSA block (8 blocks): the user's four lanes at the default 8,192 positions take about 0.5 GB with their
// checkpoints, at 262,144 positions about 5.9 GB (docs/maintainer/nemochonk-model.md, "Runtime").
void lane_arithmetic() {
    constexpr std::uint64_t kGdp = 28ULL << 20, kDsaPerPosition = 660 * 8;
    const auto need = [&](std::uint32_t lanes, std::uint64_t context) {
        return nemochonk_device_need(10ULL << 30, lanes * (kGdp + kDsaPerPosition * context), kGdp, 1ULL << 30, lanes);
    };
    check(need(4, 8192).checkpoints == 4 * kNemochonkCheckpointsPerLane * kGdp, "each lane's checkpoints are counted");
    check(need(4, 8192).state + need(4, 8192).checkpoints < (600ULL << 20), "four lanes at 8,192 positions: under 600 MiB");
    check(refusal([&] { check_nemochonk_device_fit(need(4, 262144), 20ULL << 30); }).empty(),
          "four lanes at 262,144 positions fit beside the weights on a 24 GiB card");
    const std::string eight = refusal([&] { check_nemochonk_device_fit(need(8, 262144), 20ULL << 30); });
    check(has(eight, "--max-concurrency") && has(eight, "8 lanes"), "eight lanes at 262,144 positions do not, naming --max-concurrency");
}

// Resident expert mode: its RAM arithmetic, the automatic choice, the forced modes and their refusals, the env
// variable's parse, and --ram-headroom-mib as its headroom. At the model's shape: 28 banks of 512 records of 3.34 MB
// (47.9 GB, 44.6 GiB).
void expert_mode() {
    constexpr std::uint32_t kKeys   = 28 * 512;
    constexpr std::uint64_t kRecord = 3342336; // 3.19 MiB
    const std::uint64_t all         = std::uint64_t(kKeys) * kRecord;
    check(parse_nemochonk_expert_mode(nullptr) == NemochonkExpertMode::Auto && parse_nemochonk_expert_mode("") == NemochonkExpertMode::Auto &&
              parse_nemochonk_expert_mode("auto") == NemochonkExpertMode::Auto,
          "unset, empty and auto are automatic");
    check(parse_nemochonk_expert_mode("resident") == NemochonkExpertMode::Resident && parse_nemochonk_expert_mode("file") == NemochonkExpertMode::File,
          "resident and file force a mode");
    check(has(refusal([] { (void)parse_nemochonk_expert_mode("vram"); }), "NINFER_NEMOCHONK_EXPERTS"), "any other value is refused, naming the variable");

    // A 64 GB Windows host with about 56 GiB available and 10 GiB of frames: 3,212 records in VRAM, the rest pinned.
    const NemochonkResidentFit host64 = nemochonk_resident_fit(kKeys, kRecord, 10ULL << 30, 56ULL << 30, kNemochonkResidentHeadroomBytes);
    check(host64.records_bytes == all && host64.frames == (10ULL << 30) / kRecord, "the frames are whole records of the VRAM budget");
    check(host64.slots == kKeys - host64.frames + kNemochonkSpareSlots && host64.pinned_bytes == std::uint64_t(host64.slots) * kRecord,
          "the slots are every other record plus the spares");
    check(host64.frame_bytes + host64.pinned_bytes == all + kNemochonkSpareSlots * kRecord, "nothing is held twice");
    check(host64.fits(), "34.7 GiB pinned and 4 GiB headroom fit in 56 GiB");
    const NemochonkExpertChoice chosen = choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, host64);
    check(chosen.resident && has(chosen.reason, "resident") && has(chosen.reason, "GiB"), "auto picks resident when it fits and says why");
    check(!choose_nemochonk_expert_mode(NemochonkExpertMode::File, host64).resident, "file forces the file-backed mode even when resident fits");

    // WSL's 30 GB: resident does not fit; auto falls back, forced resident is refused with the numbers and the options.
    const NemochonkResidentFit wsl = nemochonk_resident_fit(kKeys, kRecord, 10ULL << 30, 27ULL << 30, kNemochonkResidentHeadroomBytes);
    check(!wsl.fits(), "34.7 GiB pinned does not fit in 27 GiB");
    const NemochonkExpertChoice fallback = choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, wsl);
    check(!fallback.resident && has(fallback.reason, "file-backed") && has(fallback.reason, "27.0 GiB"), "auto falls back to file-backed, saying why");
    const std::string forced = refusal([&] { (void)choose_nemochonk_expert_mode(NemochonkExpertMode::Resident, wsl); });
    check(has(forced, "NINFER_NEMOCHONK_EXPERTS=resident") && has(forced, "--ram-headroom-mib") && has(forced, "27.0 GiB") &&
              has(forced, "of pinned RAM") && has(forced, "NemoChonk"),
          "forced resident that does not fit is refused, naming the variable, the headroom option and the numbers");

    // The same 27 GiB when partial placements are allowed (the instance passes ExpertPlacement::min_partial_slots):
    // auto and forced resident pin what fits less the headroom, the rest stays in the file.
    const std::uint32_t min_partial = 512 + 4 * 128 + kNemochonkSpareSlots + 1;
    const NemochonkResidentFit wsl_partial =
        nemochonk_resident_fit(kKeys, kRecord, 10ULL << 30, 27ULL << 30, kNemochonkResidentHeadroomBytes, min_partial);
    check(!wsl_partial.fits() && wsl_partial.fits_partial() && wsl_partial.partial_slots == (23ULL << 30) / kRecord,
          "27 GiB less 4 GiB headroom: 23 GiB of slots");
    const NemochonkExpertChoice partial = choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, wsl_partial);
    check(partial.resident && partial.max_slots == wsl_partial.partial_slots && has(partial.reason, "partial") && has(partial.reason, "artifact file"),
          "auto picks a partial resident placement and says so");
    const NemochonkExpertChoice forced_partial = choose_nemochonk_expert_mode(NemochonkExpertMode::Resident, wsl_partial);
    check(forced_partial.resident && forced_partial.max_slots == wsl_partial.partial_slots && has(forced_partial.reason, "forced"),
          "forced resident accepts a partial placement");
    check(!choose_nemochonk_expert_mode(NemochonkExpertMode::File, wsl_partial).resident, "file still forces the file-backed mode");
    // Below the minimum: file-backed under auto, refused when forced. A full fit is never partial.
    const NemochonkResidentFit scarce = nemochonk_resident_fit(kKeys, kRecord, 10ULL << 30, (4ULL << 30) + std::uint64_t(min_partial - 1) * kRecord,
                                                               4ULL << 30, min_partial);
    check(!scarce.fits_partial() && scarce.partial_slots == 0 && !choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, scarce).resident,
          "one slot short of the minimum: file-backed");
    check(has(refusal([&] { (void)choose_nemochonk_expert_mode(NemochonkExpertMode::Resident, scarce); }), "NINFER_NEMOCHONK_EXPERTS=resident"),
          "forced resident below the minimum is refused");
    const NemochonkResidentFit roomy = nemochonk_resident_fit(kKeys, kRecord, 10ULL << 30, 56ULL << 30, kNemochonkResidentHeadroomBytes, min_partial);
    check(roomy.fits() && !roomy.fits_partial() && choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, roomy).max_slots == 0,
          "when every record fits, the placement is full");

    // A home in RAM for every record when that fits beside the headroom: preferred. With less RAM up to max_homeless records
    // go without; beyond that it is the placement above.
    const std::uint64_t inclusive_room = all + kNemochonkResidentHeadroomBytes;
    const auto with_homes = [&](std::uint64_t available, std::uint64_t frame_bytes) {
        return nemochonk_resident_fit(kKeys, kRecord, frame_bytes, available, kNemochonkResidentHeadroomBytes, min_partial, 512);
    };
    const NemochonkExpertChoice homes = choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, with_homes(inclusive_room, 10ULL << 30));
    check(homes.resident && homes.inclusive && homes.max_slots == kKeys && has(homes.reason, "every record in pinned RAM"), "every record pinned when it fits");
    const NemochonkExpertChoice short_of = choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, with_homes(inclusive_room - 1, 10ULL << 30));
    check(short_of.resident && short_of.inclusive && short_of.max_slots == kKeys - 1 && has(short_of.reason, (std::to_string(kKeys - 1) + " records in pinned RAM").c_str()),
          "a byte short: one record without a home");
    const std::uint64_t homeless = ExpertPlacement::max_homeless(static_cast<std::uint32_t>((10ULL << 30) / kRecord), 512);
    const NemochonkExpertChoice fewest = choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, with_homes(inclusive_room - homeless * kRecord, 10ULL << 30));
    check(fewest.inclusive && fewest.max_slots == kKeys - homeless, "the most records without a home");
    const NemochonkExpertChoice exclusive = choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, with_homes(inclusive_room - homeless * kRecord - 1, 10ULL << 30));
    check(exclusive.resident && !exclusive.inclusive, "a byte less: each record in one place");
    check(ExpertPlacement::max_homeless(512, 512) == 0 && ExpertPlacement::max_homeless(600, 512) == 88 &&
              ExpertPlacement::max_homeless(3638, 512) == 1819,
          "a block's experts always fit beside the records without a home");
    check(!choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, with_homes(64ULL << 30, 511 * kRecord)).inclusive &&
              choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, with_homes(64ULL << 30, 512 * kRecord)).inclusive,
          "the cache holds at least one block's experts");
    check(!choose_nemochonk_expert_mode(NemochonkExpertMode::Auto, with_homes(64ULL << 30, 64ULL << 30)).inclusive, "VRAM for every record: no homes needed");
    check(!choose_nemochonk_expert_mode(NemochonkExpertMode::File, with_homes(64ULL << 30, 10ULL << 30)).resident, "file still wins over the homes");

    // The headroom decides at the margin; no VRAM means every record pinned; VRAM for every record pins nothing.
    const std::uint64_t pinned = host64.pinned_bytes;
    check(nemochonk_resident_fit(kKeys, kRecord, 10ULL << 30, pinned + (4ULL << 30), 4ULL << 30).fits() &&
              !nemochonk_resident_fit(kKeys, kRecord, 10ULL << 30, pinned + (4ULL << 30) - 1, 4ULL << 30).fits(),
          "the pinned slots and the headroom must both fit");
    check(nemochonk_resident_fit(kKeys, kRecord, 0, 64ULL << 30, 0).pinned_bytes == all + kNemochonkSpareSlots * kRecord, "no frames: every record pinned");
    const NemochonkResidentFit vram_all = nemochonk_resident_fit(kKeys, kRecord, 64ULL << 30, 0, 0);
    check(vram_all.frames == kKeys && vram_all.slots == 0 && vram_all.pinned_bytes == 0 && vram_all.fits(), "frames for every record: nothing pinned");

    // The frames' estimate: the free VRAM less everything else, less the tier's headroom, capped.
    check(nemochonk_expert_vram_estimate(24ULL << 30, 10ULL << 30, 1ULL << 30, 0, 1ULL << 30, 0) == (21ULL << 29),
          "24 GiB free less 12 GiB of weights, state and workspace, less 1.5 GiB headroom: 10.5 GiB of frames");
    check(nemochonk_expert_vram_estimate(12ULL << 30, 10ULL << 30, 1ULL << 30, 0, 1ULL << 30, 0) == 0, "nothing left: no frames");

    // --ram-headroom-mib is resident mode's headroom (and no longer refused as a Flash-Next option).
    check(plan_nemochonk_options(valid()).ram_headroom_bytes == kNemochonkResidentHeadroomBytes, "the headroom defaults to 4 GiB");
    EngineOptions headroom                       = valid();
    headroom.flash_next.ram_headroom_bytes       = 6ULL << 30;
    headroom.flash_next.ram_headroom_bytes_set   = true;
    check(plan_nemochonk_options(headroom).ram_headroom_bytes == (6ULL << 30), "--ram-headroom-mib sets it");
    EngineOptions other                    = valid();
    other.flash_next.partial_ram_residency = true;
    check(has(refusal([&] { (void)plan_nemochonk_options(other); }), "--partial-ram-residency"), "Flash-Next's other residency options stay refused");
}

} // namespace

int main() {
    options();
    device_fit();
    lane_arithmetic();
    expert_mode();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "nemochonk plan: all checks passed\n";
    return 0;
}
