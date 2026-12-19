// Written for NInfer-3090.
//
// The pure part of starting Nanbeige: the options it accepts and refuses, and the prefill chunk cap
// (runtime/engine/nanbeige_plan.h). Nanbeige is dense, so there is no expert cache, and none of the
// expert-cache or host and device fit arithmetic from dsv4_plan.h is part of the plan.

#include "runtime/engine/nanbeige_plan.h"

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

EngineOptions valid() {
    EngineOptions options;
    options.artifact_path = "model.ninfer";
    options.max_context   = 8192;
    options.kv_capacity   = KvCapacityPolicy::explicit_capacity(8192);
    // The Engine normalizes the options before this route sees them: it fills in the device state slots.
    options.context_cache.device_state_slots = 1;
    return options;
}

void options_defaults() {
    const NanbeigePlan plan = plan_nanbeige_options(valid());
    check(plan.max_context == 8192, "the context is the option's");
    check(plan.prefill_chunk == 1024, "the default chunk");
    EngineOptions small = valid();
    small.max_context   = 100;
    small.kv_capacity   = KvCapacityPolicy::explicit_capacity(100);
    check(plan_nanbeige_options(small).prefill_chunk == 100, "a chunk never exceeds the context");
    EngineOptions large = valid();
    large.prefill_chunk = 100000;
    check(plan_nanbeige_options(large).prefill_chunk == kNanbeigeMaxPrefillChunk, "a chunk is bounded by the forward's widest call");
}

void options_refusals() {
    const auto names = [](const std::string& message, const char* flag) { return message.find(flag) != std::string::npos; };
    EngineOptions lanes = valid();
    lanes.max_concurrency = 2;
    check(refusal([&] { (void)plan_nanbeige_options(lanes); }).empty(), "two lanes are accepted (NB-026)");
    EngineOptions too_many = valid();
    too_many.max_concurrency = 99;
    check(names(refusal([&] { (void)plan_nanbeige_options(too_many); }), "--max-concurrency"), "lanes above the cap are refused");
    EngineOptions spec = valid();
    spec.speculative.backend = SpeculativeBackend::Mtp;
    check(names(refusal([&] { (void)plan_nanbeige_options(spec); }), "--spec"), "speculation is refused");
    EngineOptions vision = valid();
    vision.enable_vision = true;
    check(names(refusal([&] { (void)plan_nanbeige_options(vision); }), "--vision"), "vision is refused");
    EngineOptions scoring = valid();
    scoring.purpose = EnginePurpose::CausalScoring;
    check(!refusal([&] { (void)plan_nanbeige_options(scoring); }).empty(), "scoring is refused");
    EngineOptions fit = valid();
    fit.fit_context_floor = 1024;
    check(names(refusal([&] { (void)plan_nanbeige_options(fit); }), "--fit-context"), "a context fit is refused");
    // Options the route would silently ignore are refused, by the flag.
    EngineOptions dtype = valid();
    dtype.kv_cache = KvCacheStorage::Int8Group64;
    check(plan_nanbeige_options(dtype).kv_storage == KvCacheStorage::Int8Group64,
          "the int8 KV dtype is carried into the plan (NB-016)");
    EngineOptions host = valid();
    host.context_cache.host_capacity_bytes = 1ULL << 30;
    check(names(refusal([&] { (void)plan_nanbeige_options(host); }), "--host-context-mib"), "a host context cache is refused");
    EngineOptions host_zero = valid();
    host_zero.context_cache.host_capacity_bytes = 0;
    check(refusal([&] { (void)plan_nanbeige_options(host_zero); }).empty(),
          "an explicit zero host capacity (the CLI's one-request shape, NB-024) is accepted");
    EngineOptions slices = valid();
    slices.prefill_schedule.layer_slices = 4;
    check(names(refusal([&] { (void)plan_nanbeige_options(slices); }), "--prefill-layer-slices"), "layer slices are refused");
    EngineOptions graphs = valid();
    graphs.use_cuda_graph = false;
    check(names(refusal([&] { (void)plan_nanbeige_options(graphs); }), "--no-cuda-graph"), "--no-cuda-graph is refused");
    EngineOptions pipeline = valid();
    pipeline.devices = {0, 1};
    check(names(refusal([&] { (void)plan_nanbeige_options(pipeline); }), "--devices"), "a device pipeline is refused");
    EngineOptions stall = valid();
    stall.prefill_schedule.stall_budget_ms = 50;
    check(names(refusal([&] { (void)plan_nanbeige_options(stall); }), "--prefill-stall-budget-ms"), "prefill stall options are refused");
    EngineOptions trades = valid();
    trades.lm_head_q4 = true;
    check(names(refusal([&] { (void)plan_nanbeige_options(trades); }), "--lm-head-q4"), "weight trades are refused");
    EngineOptions reserve = valid();
    reserve.context_cache.host_pause_reserve_bytes = 1;
    check(names(refusal([&] { (void)plan_nanbeige_options(reserve); }), "host context cache"), "host cache sizing options are refused");
    EngineOptions direct = valid();
    direct.flash_next.cpu_verify_workers = 12;
    direct.flash_next.mtp_width_cost     = 0.5;
    direct.flash_next.prefill_cpu_max_columns = 16;
    direct.flash_next.mtp_fixed_drafts   = true;
    const std::string direct_message = refusal([&] { (void)plan_nanbeige_options(direct); });
    check(names(direct_message, "--mtp-*") && names(direct_message, "CPU-miss"), "values set through the API without the CLI's presence bits are refused");
    EngineOptions flash = valid();
    flash.flash_next.hc_int8 = true;
    flash.flash_next.ngram_keepalive_ms_set = true;
    const std::string both = refusal([&] { (void)plan_nanbeige_options(flash); });
    check(names(both, "--hc-int8") && names(both, "--ngram-keepalive-ms"), "Flash-Next-only options are all named");
    // Nanbeige is dense: the expert cache is not an option here (it is in dsv4).
    EngineOptions cache_only = valid();
    cache_only.flash_next.expert_cache_bytes = 5ULL << 30;
    check(names(refusal([&] { (void)plan_nanbeige_options(cache_only); }), "--expert-cache-mib"), "--expert-cache-mib is refused (dense model)");
    EngineOptions capacity = valid();
    capacity.kv_capacity = KvCapacityPolicy::explicit_capacity(16384);
    check(names(refusal([&] { (void)plan_nanbeige_options(capacity); }), "--kv-capacity"), "a KV capacity beyond the context is refused");
    EngineOptions tiny = valid();
    tiny.max_context   = 1;
    tiny.kv_capacity   = KvCapacityPolicy::explicit_capacity(1);
    check(names(refusal([&] { (void)plan_nanbeige_options(tiny); }), "--max-context"), "a one-token context is refused");
}

void context_limit() {
    check(refusal([&] { check_nanbeige_context(8192, 1048576); }).empty(), "a context inside the artifact's positions is accepted");
    const std::string over = refusal([&] { check_nanbeige_context(2000000, 1048576); });
    check(over.find("--max-context") != std::string::npos, "a context beyond the artifact's positions is refused");
}

} // namespace

int main() {
    options_defaults();
    options_refusals();
    context_limit();
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
