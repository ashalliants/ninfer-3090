// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
//
// The pure parts of starting NemoChonk (runtime/engine/nemochonk_plan.h): the options version one serves and the
// ones it refuses, by flag and by the model's name, the chunk bound, and the device memory refusals that say what
// to lower. Header only: no device, no artifact.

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
    const Dsv4Plan plan = plan_nemochonk_options(valid());
    check(plan.max_context == 8192, "the context is the option's");
    check(plan.expert_cache_bytes == kNemochonkDefaultExpertCacheBytes, "the expert cache defaults to 8 GiB");
    check(plan.prefill_chunk >= 1 && plan.prefill_chunk <= kNemochonkMaxPrefillChunk, "the default chunk is inside the forward's bound");
    EngineOptions large = valid();
    large.prefill_chunk = 100000;
    check(plan_nemochonk_options(large).prefill_chunk == kNemochonkMaxPrefillChunk, "a chunk is bounded by the forward's widest call");
    EngineOptions sized = valid();
    sized.flash_next.expert_cache_bytes = 3ULL << 30;
    check(plan_nemochonk_options(sized).expert_cache_bytes == (3ULL << 30), "--expert-cache-mib sets the cache");

    EngineOptions lanes = valid();
    lanes.max_concurrency = 2;
    const std::string two = refusal([&] { (void)plan_nemochonk_options(lanes); });
    check(has(two, "--max-concurrency 1") && has(two, "NemoChonk"), "two lanes are refused, naming the model and the flag");
    check(!has(two, "DeepSeek"), "the refusal does not name DeepSeek-V4");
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
}

} // namespace

int main() {
    options();
    device_fit();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "nemochonk plan: all checks passed\n";
    return 0;
}
