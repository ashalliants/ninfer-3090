// The settings `--profile tuned` serves each model with, whole: as measured
// (docs/maintainer/launcher-profiles.md).
#include "serve/serving_profile.h"

#include "artifact/schema.h"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer::serve;

int failures = 0;

void check(bool condition, std::string_view what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

constexpr ServingHost kLinux{.cpu_threads = 16};
constexpr ServingHost kWindows{.windows = true, .cpu_threads = 16};
constexpr ServingHost kV100{.volta = true, .cpu_threads = 16};

ArtifactFacts facts(ServedModel model) {
    ArtifactFacts out{.model = model, .mtp = true, .vision = true, .draft_head = true};
    switch (model) {
    case ServedModel::Qwen27B:
    case ServedModel::Qwen27BNvfp4:
        out.dflash2 = true;
        break;
    case ServedModel::Qwen35BMoe:
        break;
    case ServedModel::FlashNext:
    case ServedModel::Qwen4_35B:
        out.draft_head = false;
        break;
    case ServedModel::Glimmer:
        out = {.model = model, .dflash2 = true};
        break;
    case ServedModel::NemoChonk:
        out = {.model = model, .mtp = true};
        break;
    }
    return out;
}

// "--spec mtp --no-vision" as the options a user gave.
GivenOptions given(const std::string& words) {
    GivenOptions out;
    std::istringstream in(words);
    std::string option;
    for (std::string word; in >> word;) {
        if (word.starts_with("--no-")) {
            out.dropped.insert(word.substr(5));
        } else if (word.starts_with("--")) {
            option             = word.substr(2);
            out.values[option] = "";
        } else {
            out.values[option] = word;
        }
    }
    return out;
}

std::string render(std::vector<ProfileSetting> settings) {
    std::ranges::sort(settings, {}, &ProfileSetting::option);
    std::string out;
    for (const ProfileSetting& setting : settings) {
        out += (out.empty() ? "--" : " --") + setting.option +
               (setting.value.empty() ? "" : " " + setting.value);
    }
    return out;
}

// The settings must be exactly `expected`, in any order.
void expect(std::string_view what, const ArtifactFacts& artifact, const ServingHost& host,
            const std::string& options, const std::string& expected) {
    std::vector<ProfileSetting> want;
    std::istringstream in(expected);
    for (std::string word; in >> word;) {
        if (word.starts_with("--")) {
            want.push_back({word.substr(2), ""});
        } else {
            want.back().value = word;
        }
    }
    const std::string got = render(tuned_settings(artifact, host, given(options)));
    if (got == render(want)) { return; }
    std::cerr << "FAIL: " << what << "\n  want " << render(want) << "\n  got  " << got << '\n';
    ++failures;
}

// Whether the settings hold `setting` ("--draft-tokens 7"), or no such option for
// "!--draft-tokens".
void expect_part(std::string_view what, const ArtifactFacts& artifact, const ServingHost& host,
                 const std::string& options, std::string setting) {
    const bool absent     = setting.starts_with('!');
    const std::string got = " " + render(tuned_settings(artifact, host, given(options))) + " ";
    const std::string key = " " + setting.substr(absent ? 1 : 0) + " ";
    if ((got.find(key) == std::string::npos) == absent) { return; }
    std::cerr << "FAIL: " << what << ": " << setting << "\n  got " << got << '\n';
    ++failures;
}

const std::string kQueue = " --max-pending-requests 16 --pending-timeout-ms 600000 ";
// What the dense and MoE Qwen3.5 family shares.
const std::string kQwen = kQueue +
                          "--gdn-state-fp16 --prefill-cublas --vision --vision-residency overlay "
                          "--host-context-mib 8192 --min-p 0.03 --presence-penalty 0.5 ";

void qwen27b() {
    const ArtifactFacts model = facts(ServedModel::Qwen27B);
    const std::string dflash2 =
        kQwen + "--kv-dtype rk4v4 --fit-context 32768 --hot-embedding-rows 8192 "
                "--max-concurrency 1 --spec dflash2 --draft-tokens 7 --lm-head-draft "
                "--ngram-draft-tokens 15 --prefill-chunk 4096 ";
    const std::string mtp_pool = kQwen +
                                 "--kv-dtype rk4v4 --hot-embedding-rows 8192 --max-context 131072 "
                                 "--kv-capacity auto --device-state-slots 0 --draft-tokens 3 "
                                 "--prefill-layer-slices 8 --prefill-batch-tokens 2048 "
                                 "--lm-head-draft --prefill-chunk 2048 ";
    expect("27B", model, kLinux, "", dflash2 + "--max-context 262144");
    expect("27B on Windows", model, kWindows, "", dflash2 + "--max-context 188416");
    expect("27B, MTP", model, kLinux, "--spec mtp",
           kQwen +
               "--kv-dtype rk4v4 --fit-context 32768 --hot-embedding-rows 8192 --max-concurrency 2 "
               "--max-context 262144 --draft-tokens 3 --lm-head-draft --prefill-chunk 2048");
    // The whole embedding stays in VRAM: the overlay window borrows it.
    expect("27B, no speculation", model, kLinux, "--spec none",
           kQwen + "--kv-dtype rk4v4 --fit-context 32768 --max-concurrency 2 --max-context 262144 "
                   "--prefill-chunk 2048");
    expect("27B, four MTP lanes share a pool sized to the card", model, kLinux,
           "--spec mtp --max-concurrency 4", mtp_pool);
    expect("27B on Windows, four MTP lanes", model, kWindows, "--spec mtp --max-concurrency 4",
           mtp_pool);
    expect_part("27B, two MTP lanes keep one pool", model, kLinux, "--spec mtp --max-concurrency 2",
                "!--kv-capacity auto");
    expect_part("27B, pacing keeps prompt steps unbatched", model, kLinux,
                "--max-concurrency 4 --prefill-stall-budget-ms 300",
                "!--prefill-batch-tokens 2048");
    expect_part("27B, two lanes read prompts one at a time", model, kLinux, "--max-concurrency 2",
                "!--prefill-batch-tokens 2048");
    // DFlash2 drafts for one or two lanes, MTP from three.
    expect("27B, three lanes", model, kLinux, "--max-concurrency 3", mtp_pool + "--spec mtp");
    expect("27B on Windows, four lanes", model, kWindows, "--max-concurrency 4",
           mtp_pool + "--spec mtp");
    expect_part("27B, two lanes", model, kLinux, "--max-concurrency 2", "--spec dflash2");
    expect_part("27B, copies keep DFlash2", model, kLinux,
                "--max-concurrency 4 --ngram-draft-tokens 15", "--spec dflash2");
    expect_part("27B, an adaptive window keeps DFlash2", model, kLinux,
                "--max-concurrency 4 --adaptive-draft-tokens 3", "--spec dflash2");
    expect_part("27B, four DFlash2 lanes keep one pool", model, kLinux,
                "--spec dflash2 --max-concurrency 4", "!--device-state-slots 0");
    expect_part("27B, two DFlash2 lanes copy", model, kLinux, "--max-concurrency 2",
                "--ngram-draft-tokens 15");
    expect_part("27B, three do not", model, kLinux, "--spec dflash2 --max-concurrency 3",
                "!--ngram-draft-tokens 15");
    expect_part("27B, a context of the user's own is not fitted", model, kLinux,
                "--max-context 65536", "!--fit-context 32768");
    expect_part("27B, nor is a pool", model, kLinux, "--kv-capacity auto", "!--fit-context 32768");
    expect_part("27B, a transcoded embedding", model, kLinux, "--embedding-q4",
                "!--hot-embedding-rows 8192");
    expect_part("27B, two cards", model, kLinux, "--devices 0,1", "!--hot-embedding-rows 8192");
    expect_part("27B, one card named", model, kLinux, "--devices 1", "--hot-embedding-rows 8192");
    expect_part("27B, automatic host cache", model, kLinux, "--auto-host-cache",
                "!--host-context-mib 8192");
    expect_part("27B, text only", model, kLinux, "--no-vision", "!--vision");
    expect_part("27B, text only", model, kLinux, "--no-vision", "!--vision-residency overlay");
    expect_part("27B, its registered min-p", model, kLinux, "--no-min-p", "!--min-p 0.03");

    ArtifactFacts plain = model;
    plain.dflash2       = false;
    expect_part("27B without a DFlash2 drafter", plain, kLinux, "", "--spec mtp");
    plain         = model;
    plain.mtp     = false;
    expect_part("27B without MTP weights, four lanes", plain, kLinux, "--max-concurrency 4",
                "--spec dflash2");
    plain.dflash2 = false;
    expect_part("27B without any drafter", plain, kLinux, "", "!--draft-tokens 3");

    expect("27B on the V100", model, kV100, "",
           kQwen +
               "--kv-dtype int8 --fit-context 32768 --hot-embedding-rows 8192 --max-concurrency 2 "
               "--max-context 262144 --spec mtp --draft-tokens 3 --lm-head-draft --prefill-chunk "
               "2048");

    const ArtifactFacts nvfp4 = facts(ServedModel::Qwen27BNvfp4);
    const std::string shape   = kQwen +
                              "--fit-context 32768 --max-concurrency 2 --max-context 262144 "
                              "--lm-head-draft --prefill-chunk 2048 ";
    expect("27B NVFP4", nvfp4, kLinux, "", shape + "--kv-dtype rk4v4 --spec mtp --draft-tokens 3");
    expect("27B NVFP4 on the V100", nvfp4, kV100, "",
           shape + "--kv-dtype int8 --spec mtp --draft-tokens 3");
    expect("27B NVFP4, DFlash2", nvfp4, kWindows, "--spec dflash2",
           shape + "--kv-dtype rk4v4 --draft-tokens 7 --ngram-draft-tokens 15");
    expect_part("27B NVFP4 without speculative weights to lend", nvfp4, kLinux, "--spec none",
                "--vision-residency resident");
}

void qwen35b() {
    const ArtifactFacts model = facts(ServedModel::Qwen35BMoe);
    const std::string shape   = kQwen +
                              "--kv-dtype rk4v4 --fit-context 32768 --spec mtp --draft-tokens 3 "
                              "--lm-head-draft --mtp-experts-q4 --prefill-chunk 4096 ";
    expect("35B", model, kLinux, "", shape + "--max-concurrency 3 --max-context 262144");
    expect("35B on Windows", model, kWindows, "",
           shape + "--max-concurrency 2 --max-context 212992");
    expect("35B, no speculation", model, kLinux, "--spec none",
           kQwen + "--kv-dtype rk4v4 --fit-context 32768 --max-concurrency 3 --max-context 262144 "
                   "--prefill-chunk 4096");
    expect_part("35B on the V100", model, kV100, "", "--vision-residency resident");
    expect_part("35B on the V100", model, kV100, "", "--max-concurrency 2");
    expect_part("35B on the V100", model, kV100, "", "--kv-dtype rk4v4");
}

const std::string kQwen4 =
    kQueue + "--kv-dtype int8 --prefill-chunk 1024 --shared-expert-stream --gdn-head-map "
             "--moe-precast-input --max-concurrency 1 ";

void flash_next() {
    const std::string mtp = "--spec mtp --mtp-joint-acceptance --gdn-async-commit ";
    ArtifactFacts model   = facts(ServedModel::FlashNext);
    expect("Flash-Next", model, kLinux, "",
           kQwen4 + mtp +
               "--moe-gate-up-registers --prefill-cpu-share 0.4 --max-context 32768 --draft-tokens "
               "3 --vision");
    // The server refuses the MTP options without MTP.
    expect("Flash-Next, no speculation", model, kLinux, "--spec none",
           kQwen4 + "--moe-gate-up-registers --prefill-cpu-share 0.4 --max-context 32768 --vision");
    const std::string v100 =
        "--moe-gate-up-registers --prefill-cpu-share 0.5 --prefill-cpu-all-columns 1024 "
        "--prefill-cpu-max-columns 64 --ngram-ram-mib auto --hot-embedding-rows 8192 "
        "--cpu-verify-workers 10 ";
    expect("Flash-Next on the V100", model, kV100, "",
           kQwen4 + mtp + v100 +
               "--max-context 262144 --draft-tokens 7 --mtp-staged-drafts --cpu-verify-misses "
               "--vision");
    expect("Flash-Next on the V100, no speculation", model, kV100, "--spec none",
           kQwen4 + v100 + "--max-context 262144 --vision");
    expect_part("Flash-Next, few threads", model, {.volta = true, .cpu_threads = 8}, "",
                "--cpu-verify-workers 6");
    expect_part("Flash-Next, 14 threads", model, {.volta = true, .cpu_threads = 14}, "",
                "--cpu-verify-workers 8");
    expect_part("Flash-Next, gate/up registers need the precast", model, kLinux,
                "--no-moe-precast-input", "!--moe-gate-up-registers");

    model.large_experts = true;
    model.ngram_volume  = "/m/shared.ngram";
    expect(
        "Flash-Next at 3 bits", model, kLinux, "",
        kQwen4 + mtp +
            "--moe-gate-up-registers --prefill-cpu-share 0.4 --max-context 32768 --draft-tokens 3 "
            "--partial-ram-residency --ngram-volume /m/shared.ngram");
    expect_part("Flash-Next at 3 bits on the V100", model, kV100, "", "--max-context 32768");
    expect_part("Flash-Next at 3 bits on the V100, every expert pinned", model, kV100,
                "--no-partial-ram-residency", "--max-context 262144");
    expect_part("Flash-Next at 3 bits on the V100, every expert pinned", model, kV100,
                "--no-partial-ram-residency", "--vision");
    expect_part("Flash-Next at 3 bits on the V100", model, kV100, "", "--draft-tokens 3");
}

void qwen4_35b() {
    ArtifactFacts model = facts(ServedModel::Qwen4_35B);
    model.vision        = false;
    // The 4-bit builds: the commands on their model cards.
    const std::string rtx3090 =
        kQueue +
        "--partial-ram-residency --max-concurrency 1 --max-context 32768 --kv-dtype int8 "
        "--prefill-chunk 1024 --shared-expert-stream --gdn-head-map --prefill-cpu-share 0.4 ";
    const std::string rounds = "--mtp-joint-acceptance --gdn-async-commit ";
    expect("Qwen4-35B UD-Q4_K_XL", model, kLinux, "",
           rtx3090 + rounds + "--moe-precast-input --spec mtp --draft-tokens 2");
    expect("Qwen4-35B UD-Q4_K_XL, no speculation", model, kLinux, "--spec none",
           rtx3090 + "--moe-precast-input");
    model.iq4_experts = true;
    expect("Qwen4-35B UD-IQ4_XS", model, kLinux, "",
           rtx3090 + rounds + "--spec mtp --draft-tokens 2");
    model.draft_model = "/m/dflash2";
    expect("Qwen4-35B UD-IQ4_XS with DFlash2", model, kLinux, "",
           rtx3090 + rounds +
               "--spec dflash2 --draft-model /m/dflash2 --draft-tokens 7 --draft-min-p 0.5");
    expect_part("Qwen4-35B 4-bit on the V100", model, kV100, "", "--max-context 262144");

    model               = facts(ServedModel::Qwen4_35B);
    model.large_experts = true;
    const std::string shape =
        kQwen4 + "--max-context 1048576 --vision --reasoning-loop conclude "
                 "--default-thinking-budget 4096 --temperature 1.0 --top-p 0.95 --top-k 20 ";
    const std::string mtp =
        "--mtp-joint-acceptance --gdn-async-commit --mtp-staged-drafts --cpu-verify-misses ";
    expect("Qwen4-35B", model, kV100, "", shape + mtp + "--spec mtp --draft-tokens 3");
    expect("Qwen4-35B, no speculation", model, kV100, "--spec none", shape);
    model.draft_model  = "/m/dflash2";
    model.ngram_volume = "/m/q.ngram";
    expect("Qwen4-35B with DFlash2", model, kV100, "",
           shape + mtp +
               "--spec dflash2 --draft-model /m/dflash2 --draft-tokens 7 --ngram-draft-tokens 15 "
               "--ngram-volume /m/q.ngram");
    expect_part("Qwen4-35B, two lanes take MTP", model, kV100, "--max-concurrency 2", "--spec mtp");
    model.draft_model.clear();
    expect_part("Qwen4-35B, a drafter named", model, kV100, "--draft-model /elsewhere",
                "--spec dflash2");
}

void glimmer() {
    const ArtifactFacts model = facts(ServedModel::Glimmer);
    const std::string shape   = kQueue + "--kv-dtype k8i4 --max-context 1048576 ";
    expect("Glimmer", model, kLinux, "",
           shape + "--max-concurrency 1 --prefill-chunk 4096 --spec dflash2 "
                   "--draft-tokens 15 "
                   "--adaptive-draft-tokens 7 --ngram-draft-tokens 15 --vram-headroom-mib 1024 --fit-context 32768");
    expect("Glimmer, no speculation", model, kLinux, "--spec none",
           shape + "--max-concurrency 1 --prefill-chunk 4096 "
                   "--vram-headroom-mib 1024 "
                   "--fit-context 32768");
    expect("Glimmer, two lanes", model, kLinux, "--max-concurrency 2",
           shape + "--prefill-chunk 4096 --spec dflash2 --draft-tokens 15 "
                   "--adaptive-draft-tokens 7 --vram-headroom-mib 1024 --fit-context 32768");
    expect("Glimmer, four lanes", model, kLinux, "--max-concurrency 4",
           shape + "--prefill-chunk 4096 --spec dflash2 --draft-tokens 7 "
                   "--adaptive-draft-tokens 0 --vram-headroom-mib 1024 --fit-context 32768");
    expect("Glimmer, eight lanes", model, kLinux, "--max-concurrency 8",
           shape + "--prefill-chunk 1024 --spec dflash2 --draft-tokens 7 "
                   "--adaptive-draft-tokens 0 --fit-context 16384");
    ArtifactFacts images = model;
    images.vision        = true;
    expect_part("Glimmer with its vision tower", images, kLinux, "",
                "--vision --vision-residency overlay");
    expect_part("Glimmer, vision off", images, kLinux, "--no-vision", "!--vision-residency");
}

void nemochonk() {
    const ArtifactFacts model = facts(ServedModel::NemoChonk);
    expect("NemoChonk", model, kLinux, "",
           kQueue + "--max-concurrency 4 --max-context 32768 --prefill-chunk 2048");
    expect_part("NemoChonk, MTP", model, kLinux, "--spec mtp", "--draft-tokens 2");
    expect_part("NemoChonk, a draft count asks for drafting", model, kLinux,
                "--max-concurrency 1 --draft-tokens 3", "--spec mtp");
    expect_part("NemoChonk, not beside other lanes", model, kLinux, "--draft-tokens 3",
                "!--spec mtp");
}

// What follows from a dropped setting follows from the server's default for it.
void dropped() {
    const ArtifactFacts dense = facts(ServedModel::Qwen27B);
    expect_part("no context", dense, kLinux, "--no-max-context", "!--fit-context");
    expect_part("no lanes", facts(ServedModel::Qwen35BMoe), kLinux, "--no-max-concurrency",
                "!--max-concurrency");
    for (const char* option :
         {"--spec", "--draft-tokens", "--ngram-draft-tokens", "--lm-head-draft"}) {
        expect_part("no speculation", dense, kLinux, "--no-spec", std::string("!") + option);
    }
    ArtifactFacts qwen4 = facts(ServedModel::Qwen4_35B);
    qwen4.draft_model   = "/m/dflash2";
    expect_part("no drafter", qwen4, kLinux, "--no-draft-model", "--spec mtp");
    expect_part("no drafter", qwen4, kLinux, "--no-draft-model", "!--draft-min-p");
    expect_part("no speculation", qwen4, kLinux, "--no-spec", "!--mtp-joint-acceptance");
}

// --profile auto uses the settings only where they were measured.
void measured() {
    ArtifactFacts qwen4 = facts(ServedModel::Qwen4_35B);
    check(measured_on(qwen4, kLinux) && measured_on(qwen4, kV100), "a 4-bit Qwen4-35B, both cards");
    qwen4.large_experts = true;
    check(!measured_on(qwen4, kLinux) && measured_on(qwen4, kV100),
          "the Q8_0 Qwen4-35B, V100 only");
    for (const ServedModel model : {ServedModel::Glimmer, ServedModel::NemoChonk}) {
        check(measured_on(facts(model), kWindows) && !measured_on(facts(model), kV100),
              "Glimmer and NemoChonk, RTX 3090 only");
    }
    check(!measured_on(facts(ServedModel::Qwen27BNvfp4), kLinux) &&
              measured_on(facts(ServedModel::Qwen27BNvfp4), kV100),
          "the 27B's NVFP4 build, V100 only");
    for (const ServedModel model :
         {ServedModel::Qwen27B, ServedModel::Qwen35BMoe, ServedModel::FlashNext}) {
        check(measured_on(facts(model), kWindows) && measured_on(facts(model), kV100),
              "a model measured on both cards");
    }
}

// Every setting can be given, dropped, and then stays out of the way.
void overrides() {
    for (const ServedModel model :
         {ServedModel::Qwen27B, ServedModel::Qwen27BNvfp4, ServedModel::Qwen35BMoe,
          ServedModel::FlashNext, ServedModel::Qwen4_35B, ServedModel::Glimmer,
          ServedModel::NemoChonk}) {
        for (const ServingHost& host : {kLinux, kWindows, kV100}) {
            // Four lanes too: some settings start at three.
            for (const std::string lanes : {"", " --max-concurrency 4"}) {
                for (const ProfileSetting& setting :
                     tuned_settings(facts(model), host, given(lanes))) {
                    check(droppable_setting(setting.option),
                          "--no-" + setting.option + " is not accepted");
                    for (const std::string& words :
                         {"--no-" + setting.option + lanes, "--" + setting.option + " 1" + lanes}) {
                        const auto left = tuned_settings(facts(model), host, given(words));
                        check(std::ranges::find(left, setting.option, &ProfileSetting::option) ==
                                  left.end(),
                              words + " did not win over the tuned setting");
                    }
                }
            }
        }
    }
    check(!droppable_setting("port") && !droppable_setting("cuda-graph"),
          "--no- was accepted for any option");
    for (const char* option :
         {"port", "api-key", "lora", "min-p", "context-store", "context-store-s3-bucket",
          "context-store-peer", "request-log-lossy-detail"}) {
        check(keeps_tuned_settings(option), std::string(option) + " turned the tuned settings off");
    }
    for (const char* option :
         {"max-concurrency", "max-context", "kv-dtype", "spec", "vision", "config", "devices"}) {
        check(!keeps_tuned_settings(option), std::string(option) + " left the tuned settings on");
    }
}

ninfer::artifact::Directory directory(ninfer::artifact::Json config, const std::string& format,
                                      std::uint64_t bytes,
                                      std::vector<std::string> components = {}) {
    ninfer::artifact::Directory out;
    out.components["text"].config = std::move(config);
    for (const std::string& name : components) { out.components[name]; }
    out.objects.push_back(
        ninfer::artifact::TensorObject{.id = "a", .format = format, .bytes = bytes});
    return out;
}

void identification() {
    using ninfer::artifact::Json;
    const auto model_of = [](const ninfer::artifact::Directory& d) {
        const auto found = describe_artifact(d);
        return found ? static_cast<int>(found->model) : -1;
    };
    const Json dense = Json::parse(R"({"architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text", "hidden_size": 5120, "num_hidden_layers": 64})");
    const Json flash = Json::parse(
        R"({"architectures": ["Qwen4ExpForCausalLM"], "num_experts": 512, "hidden_size": 2560})");
    check(model_of(directory(dense, "q4_g64_fp16", 1)) == static_cast<int>(ServedModel::Qwen27B),
          "27B");
    check(model_of(directory(dense, "nvfp4", 1)) == static_cast<int>(ServedModel::Qwen27BNvfp4),
          "27B NVFP4");
    Json small           = dense;
    small["hidden_size"] = 1024U;
    check(model_of(directory(small, "bf16", 1)) == -1, "a small Qwen3.5 has no measured settings");
    check(model_of(directory({{"model_type", "qwen3_5_moe_text"}}, "bf16", 1)) ==
              static_cast<int>(ServedModel::Qwen35BMoe),
          "35B");
    check(model_of(directory(flash, "bf16", 1)) == static_cast<int>(ServedModel::FlashNext),
          "Flash-Next");
    Json qwen4           = flash;
    qwen4["hidden_size"] = 2048U;
    check(model_of(directory(qwen4, "bf16", 1)) == static_cast<int>(ServedModel::Qwen4_35B),
          "Qwen4-35B");
    constexpr std::uint64_t kGiB = 1ULL << 30;
    check(describe_artifact(directory(qwen4, "ggml_rec_q8_0_q8_0", 32 * kGiB))->large_experts,
          "Qwen4-35B Q8_0");
    const auto iq4 = describe_artifact(directory(qwen4, "ggml_rec_iq4_xs_q4_k", 17 * kGiB));
    check(iq4->iq4_experts && !iq4->large_experts, "Qwen4-35B UD-IQ4_XS");
    qwen4["num_experts"] = 0U;
    check(model_of(directory(qwen4, "bf16", 1)) == -1,
          "the dense Qwen4-27B has no measured settings");
    check(model_of(directory({{"model_type", "muse_glimmer_text"}}, "bf16", 1)) ==
              static_cast<int>(ServedModel::Glimmer),
          "Glimmer");
    check(model_of(directory({{"model_type", "nemochonk_text"}}, "bf16", 1)) ==
              static_cast<int>(ServedModel::NemoChonk),
          "NemoChonk");
    check(model_of(directory({{"model_type", "inkling2_text"}}, "bf16", 1)) == -1,
          "Inkling-2 has no measured settings");
    check(!describe_artifact(ninfer::artifact::Directory{}), "a file without a text model");

    check(!describe_artifact(directory(flash, "ggml_rec_iq2_s_q2_0", 33 * kGiB))->large_experts,
          "33 GiB of experts fit");
    check(describe_artifact(directory(flash, "ggml_rec_iq3_xxs_iq4_nl", 42 * kGiB))->large_experts,
          "42 GiB do not");
    const auto bundle =
        describe_artifact(directory(dense, "bf16", 1, {"vision", "mtp", "dflash2"}));
    check(bundle->vision && bundle->mtp && bundle->dflash2 && !bundle->draft_head,
          "the parts of a bundle");
}

} // namespace

int main() {
    qwen27b();
    qwen35b();
    flash_next();
    qwen4_35b();
    glimmer();
    nemochonk();
    dropped();
    measured();
    overrides();
    identification();
    if (failures == 0) { std::cout << "serving profile: ok\n"; }
    return failures == 0 ? 0 : 1;
}
