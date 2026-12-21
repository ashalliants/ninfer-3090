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
    check(plan.prefill_chunk >= 1 && plan.prefill_chunk <= kNemochonkMaxPrefillChunk, "the default chunk is inside the forward's bound");
    EngineOptions large = valid();
    large.prefill_chunk = 100000;
    check(plan_nemochonk_options(large).prefill_chunk == kNemochonkMaxPrefillChunk, "a chunk is bounded by the forward's widest call");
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
    EngineOptions spec4           = valid();
    spec4.max_concurrency         = 4;
    spec4.speculative.backend     = SpeculativeBackend::Mtp;
    check(has(refusal([&] { (void)plan_nemochonk_options(spec4); }), "--spec"), "the single-lane route's other rules still hold with four lanes");
    EngineOptions spec = valid();
    spec.speculative.backend = SpeculativeBackend::Mtp;
    check(has(refusal([&] { (void)plan_nemochonk_options(spec); }), "--spec"), "speculation (MTP comes later) is refused");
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

} // namespace

int main() {
    options();
    device_fit();
    lane_arithmetic();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "nemochonk plan: all checks passed\n";
    return 0;
}
