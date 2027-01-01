#include "serve/serving_profile.h"

#include "artifact/reader.h"
#include "ninfer/card_profile.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <thread>
#include <utility>

namespace ninfer::serve {
namespace {

using artifact::Directory;
using artifact::Json;

// What a 64 GB machine pins beside the OS: the 33 GiB of the 2-bit build fit, the 42 GiB of
// UD-IQ3_XXS do not.
constexpr std::uint64_t kPinnableExpertBytes = 38ULL << 30;
// Between Qwen4-35B-A3B's Q8_0 experts (32.7 GiB) and those of its smaller builds (22 GiB at most).
constexpr std::uint64_t kQ8ExpertBytes = 28ULL << 30;

std::string text_field(const Json& config, std::string_view key) {
    const auto it = config.find(key);
    return it != config.end() && it->is_string() ? it->get<std::string>() : std::string();
}

std::uint64_t number_field(const Json& config, std::string_view key) {
    const auto it = config.find(key);
    return it != config.end() && it->is_number_unsigned() ? it->get<std::uint64_t>() : 0U;
}

std::string architecture_of(const Json& config) {
    const auto it = config.find("architectures");
    return it != config.end() && it->is_array() && it->size() == 1 && (*it)[0].is_string()
               ? (*it)[0].get<std::string>()
               : std::string();
}

bool holds_format(const Directory& directory, std::string_view part) {
    return std::ranges::any_of(directory.objects, [&](const artifact::Object& object) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        return tensor != nullptr && tensor->format.find(part) != std::string::npos;
    });
}

// The routed experts stored as whole records, in bytes.
std::uint64_t expert_bytes(const Directory& directory) {
    std::uint64_t bytes = 0;
    for (const artifact::Object& object : directory.objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (tensor != nullptr && tensor->format.starts_with("ggml_rec_")) {
            bytes += tensor->bytes;
        }
    }
    return bytes;
}

std::optional<ServedModel> served_model(const Directory& directory) {
    const auto text = directory.components.find("text");
    if (text == directory.components.end()) { return std::nullopt; }
    const Json& config             = text->second.config;
    const std::string architecture = architecture_of(config);
    const std::string type         = text_field(config, "model_type");
    if (type == "nemochonk_text") { return ServedModel::NemoChonk; }
    if (type == "muse_glimmer_text") { return ServedModel::Glimmer; }
    if (architecture == "Qwen4ExpForCausalLM") {
        // The dense Qwen4-27B has no measured settings.
        if (number_field(config, "num_experts") == 0) { return std::nullopt; }
        return number_field(config, "hidden_size") == 2560 ? ServedModel::FlashNext
                                                           : ServedModel::Qwen4_35B;
    }
    if (type == "qwen3_5_moe_text") { return ServedModel::Qwen35BMoe; }
    if (type == "qwen3_5_text" && number_field(config, "hidden_size") == 5120 &&
        number_field(config, "num_hidden_layers") == 64) {
        return holds_format(directory, "nvfp4") ? ServedModel::Qwen27BNvfp4 : ServedModel::Qwen27B;
    }
    return std::nullopt;
}

// Collects the settings `given` leaves open.
class Settings {
public:
    explicit Settings(const GivenOptions& given) : given_(given) {}

    void set(std::string option, std::string value = {}) {
        if (!given_.has(option) && !given_.dropped.contains(option)) {
            out_.push_back({std::move(option), std::move(value)});
        }
    }

    void set(std::string option, std::uint64_t value) {
        set(std::move(option), std::to_string(value));
    }

    // The queue a front end can lean on instead of refusing the seventeenth request.
    void queue() {
        set("max-pending-requests", 16U);
        set("pending-timeout-ms", 600000U);
    }

    // The context is a ceiling: the server starts at the largest that fits the free memory, unless
    // the user chose one. The parser refuses the fit beside any pool that is not the context.
    void fit_context(std::uint32_t floor) {
        if (!given_.has("max-context") && !given_.has("kv-capacity")) { set("fit-context", floor); }
    }

    [[nodiscard]] std::vector<ProfileSetting> take() { return std::move(out_); }

private:
    const GivenOptions& given_;
    std::vector<ProfileSetting> out_;
};

// The lanes in force; 0 for a value the option parser will refuse.
std::uint32_t lanes_or(const GivenOptions& given, std::uint32_t fallback) {
    const std::string text  = given.value_or("max-concurrency", std::to_string(fallback));
    std::uint32_t lanes     = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), lanes);
    return error == std::errc() && end == text.data() + text.size() ? lanes : 0U;
}

// Qwen3.8-27B, its NVFP4 build and Qwen3.6-35B-A3B.
void qwen3_5(Settings& s, const ArtifactFacts& a, const ServingHost& host,
             const GivenOptions& given) {
    const bool moe   = a.model == ServedModel::Qwen35BMoe;
    const bool nvfp4 = a.model == ServedModel::Qwen27BNvfp4;
    // DFlash2 decodes one request fastest on the 3090; MTP on the V100, for the NVFP4 weights on
    // both, and from three lanes, where it is faster in all and leaves room for several times the
    // KV. An option only DFlash2 takes at three lanes keeps it.
    const bool many_lanes     = a.mtp && lanes_or(given, 1U) >= 3 &&
                            !given.has("ngram-draft-tokens") && !given.has("adaptive-draft-tokens");
    const bool prefer_dflash2 = a.dflash2 && !moe && !nvfp4 && !host.volta && !many_lanes;
    const std::string spec    = given.value_or("spec", prefer_dflash2 ? "dflash2"
                                                       : a.mtp        ? "mtp"
                                                                      : "none");
    const bool drafts         = spec != "none";
    const bool dflash2        = spec == "dflash2";

    std::uint32_t default_lanes = dflash2 && !nvfp4 ? 1U : 2U;
    if (moe) { default_lanes = host.windows || host.volta ? 2U : 3U; }
    const std::uint32_t lanes = lanes_or(given, default_lanes);

    // Three or more MTP lanes share a pool sized to the card, each request capped at half the
    // context, so several long sessions run at once instead of queueing behind a pool of one
    // context.
    const bool shared_pool = !moe && !nvfp4 && spec == "mtp" && lanes >= 3;
    std::uint32_t context  = shared_pool ? 131072U : 262144U;
    if (host.windows && !shared_pool) {
        if (moe) { context = 212992U; }
        if (dflash2 && !nvfp4) { context = 188416U; }
    }
    s.set("max-concurrency", default_lanes);
    s.set("max-context", context);
    if (shared_pool) {
        s.set("kv-capacity", "auto");
        s.set("device-state-slots", 0U);
        // The other streams keep moving while one request's long prompt is read, and short prompts
        // (a follow-up turn is a few dozen new tokens) are read in one pass, together when several
        // wait. Pacing has its own way to keep the streams moving, and refuses batched steps.
        s.set("prefill-layer-slices", 8U);
        if (!given.has("prefill-stall-budget-ms") && !given.has("prefill-decode-share")) {
            s.set("prefill-batch-tokens", 2048U);
        }
    }

    const bool int8 = host.volta && !moe; // the 27B cache validated on the V100
    s.set("kv-dtype", int8 ? "int8" : "rk4v4");
    s.set("gdn-state-fp16");
    s.set("prefill-cublas");
    s.set("prefill-chunk", moe || (dflash2 && !nvfp4) ? 4096U : 2048U);
    s.queue();

    if (drafts) {
        s.set("spec", spec);
        if (dflash2 || spec == "mtp") { s.set("draft-tokens", dflash2 ? 7U : 3U); }
        if (a.draft_head) { s.set("lm-head-draft"); }
        if (moe && spec == "mtp") { s.set("mtp-experts-q4"); }
    }
    // Copy drafting rides on DFlash2 and pays at one and two lanes; more never copy.
    if (dflash2 && lanes >= 1 && lanes <= 2) { s.set("ngram-draft-tokens", 15U); }
    // Without speculation the overlay vision window borrows from the whole embedding. The server
    // refuses the split table beside a load-time transcode or a second device.
    const bool split_devices = given.value_or("devices", "").find(',') != std::string::npos;
    if (!moe && !nvfp4 && drafts && !given.has("embedding-q4") && !given.has("embedding-q6") &&
        !split_devices) {
        s.set("hot-embedding-rows", 8192U);
    }

    if (a.vision && !given.dropped.contains("vision")) {
        s.set("vision");
        // The overlay window is borrowed from cold weights: the 35B on a V100 has too few (2,256
        // MiB), and the NVFP4 build only its speculative ones.
        const bool lendable = moe ? !host.volta : !nvfp4 || drafts;
        s.set("vision-residency", lendable ? "overlay" : "resident");
    }
    if (!given.has("auto-host-cache")) { s.set("host-context-mib", 8192U); }
    // A mild guard against loops for the small quants; low, because code repeats itself
    // legitimately.
    s.set("min-p", "0.03");
    s.set("presence-penalty", "0.5");
    if (!shared_pool) { s.fit_context(32768U); }
}

// The options MTP rounds of the Qwen4Exp models take; the server refuses them without MTP.
void mtp_rounds(Settings& s, bool staged, bool cpu_misses) {
    s.set("mtp-joint-acceptance");
    s.set("gdn-async-commit");
    if (staged) { s.set("mtp-staged-drafts"); }
    if (cpu_misses) { s.set("cpu-verify-misses"); }
}

void qwen4_common(Settings& s) {
    s.set("kv-dtype", "int8");
    s.set("prefill-chunk", 1024U);
    s.queue();
    s.set("shared-expert-stream");
    s.set("gdn-head-map");
    s.set("moe-precast-input");
}

void flash_next(Settings& s, const ArtifactFacts& a, const ServingHost& host,
                const GivenOptions& given) {
    // The 3-bit build pins only the experts VRAM does not hold; that mode takes no images and no
    // elastic KV pool.
    const bool partial = a.large_experts && !given.dropped.contains("partial-ram-residency");
    if (partial) { s.set("partial-ram-residency"); }
    s.set("max-concurrency", 1U);
    s.set("max-context", host.volta && !partial ? 262144U : 32768U);
    qwen4_common(s);
    if (!given.dropped.contains("moe-precast-input")) { s.set("moe-gate-up-registers"); }
    s.set("prefill-cpu-share", host.volta ? "0.5" : "0.4");

    const std::string spec = given.value_or("spec", a.mtp ? "mtp" : "none");
    if (spec == "mtp") {
        s.set("spec", "mtp");
        // Seven were measured on the 2-bit build only.
        s.set("draft-tokens", host.volta && !a.large_experts ? 7U : 3U);
        mtp_rounds(s, host.volta, host.volta);
    }
    if (a.vision && !partial) { s.set("vision"); }
    if (!a.ngram_volume.empty()) { s.set("ngram-volume", a.ngram_volume.string()); }
    if (host.volta) {
        s.set("prefill-cpu-all-columns", 1024U);
        s.set("prefill-cpu-max-columns", 64U);
        s.set("ngram-ram-mib", "auto");
        s.set("hot-embedding-rows", 8192U);
        const unsigned threads = host.cpu_threads == 0 ? 12U : host.cpu_threads;
        s.set("cpu-verify-workers", std::clamp(threads, 12U, 16U) - 6U);
    }
}

// The 4-bit builds on an RTX 3090, as their model cards serve them.
void qwen4_35b_3090(Settings& s, const ArtifactFacts& a, const std::string& spec) {
    s.set("max-concurrency", 1U);
    s.set("max-context", 32768U);
    s.set("kv-dtype", "int8");
    s.set("prefill-chunk", 1024U);
    s.queue();
    s.set("partial-ram-residency");
    s.set("shared-expert-stream");
    s.set("gdn-head-map");
    if (!a.iq4_experts) { s.set("moe-precast-input"); }
    s.set("prefill-cpu-share", "0.4");
    if (spec == "dflash2" || spec == "mtp") {
        s.set("spec", spec);
        if (spec == "dflash2" && !a.draft_model.empty()) {
            s.set("draft-model", a.draft_model.string());
        }
        s.set("draft-tokens", spec == "dflash2" ? 7U : 2U);
        if (spec == "dflash2") { s.set("draft-min-p", "0.5"); }
        mtp_rounds(s, false, false);
    }
}

void qwen4_35b(Settings& s, const ArtifactFacts& a, const ServingHost& host,
               const GivenOptions& given) {
    // DFlash2 drafts for one request at a time.
    const std::uint32_t lanes = lanes_or(given, 1U);
    const bool drafter        = !a.draft_model.empty() || given.has("draft-model");
    const std::string spec    = given.value_or("spec", lanes == 1 && drafter ? "dflash2"
                                                       : a.mtp               ? "mtp"
                                                                             : "none");
    if (!host.volta && !a.large_experts) {
        qwen4_35b_3090(s, a, spec);
        return;
    }
    s.set("max-concurrency", 1U);
    // The longest context each build was tested at.
    s.set("max-context", a.large_experts ? 1048576U : 262144U);
    qwen4_common(s);
    if (spec == "dflash2" || spec == "mtp") {
        s.set("spec", spec);
        if (spec == "dflash2" && !a.draft_model.empty()) {
            s.set("draft-model", a.draft_model.string());
        }
        s.set("draft-tokens", spec == "dflash2" ? 7U : 3U);
        mtp_rounds(s, true, true);
        if (spec == "dflash2") { s.set("ngram-draft-tokens", 15U); }
    }
    if (a.vision) { s.set("vision"); }
    if (!a.ngram_volume.empty()) { s.set("ngram-volume", a.ngram_volume.string()); }
    s.set("reasoning-loop", "conclude");
    s.set("default-thinking-budget", 4096U);
    s.set("temperature", "1.0");
    s.set("top-p", "0.95");
    s.set("top-k", 20U);
}

void glimmer(Settings& s, const ArtifactFacts& a, const GivenOptions& given) {
    const std::string spec    = given.value_or("spec", a.dflash2 ? "dflash2" : "none");
    const bool dflash2        = spec == "dflash2";
    const std::uint32_t lanes = lanes_or(given, 1U);
    // Smaller chunks from five lanes date from when the memory plan over-reserved DFlash2's graphs
    // (docs/performance/measurement-log.md, 2026-12-30); wider ones have not been measured since.
    const bool many = dflash2 && lanes >= 5;
    s.set("max-concurrency", 1U);
    // k8i4 takes 0.4 of BF16's bytes a token, for a small loss (docs/maintainer/glimmer-model.md).
    // The context, the model's own limit, is a ceiling: the fit below starts at what the card holds.
    s.set("max-context", 1048576U);
    s.set("kv-dtype", "k8i4");
    s.set("prefill-chunk", many ? 1024U : 4096U);
    s.queue();
    if (dflash2) {
        s.set("spec", "dflash2");
        // Three or more lanes verify eight columns each: cheaper than sixteen at no loss of
        // throughput.
        s.set("draft-tokens", lanes >= 3 ? 7U : 15U);
        s.set("adaptive-draft-tokens", lanes >= 3 ? 0U : 7U);
        if (lanes == 1) { s.set("ngram-draft-tokens", 15U); }
    }
    // The pool would otherwise fill the card and spill into system RAM under WSL and Windows. Five
    // or more drafting lanes keep the default margin beside what their graph reserve leaves.
    if (!many) { s.set("vram-headroom-mib", 1024U); }
    if (a.vision && !given.dropped.contains("vision")) {
        s.set("vision");
        // The 3.6 GiB tower stays in host memory and borrows cold weights for each image.
        s.set("vision-residency", "overlay");
    }
    s.fit_context(many ? 16384U : 32768U);
}

void nemochonk(Settings& s, const GivenOptions& given) {
    s.set("max-concurrency", 4U);
    s.set("max-context", 32768U);
    s.set("prefill-chunk", 2048U);
    s.queue();
    // Unset, the engine drafts for a lone request when the memory allows it
    // (artifact_default_mtp_drafts). A draft count asks for drafting.
    if (given.has("draft-tokens") && lanes_or(given, 4U) == 1) { s.set("spec", "mtp"); }
    if (given.value_or("spec", "") == "mtp") { s.set("draft-tokens", 2U); }
}

// Every option a profile sets.
constexpr std::array<std::string_view, 48> kSettings{"adaptive-draft-tokens",
                                                     "cpu-verify-misses",
                                                     "cpu-verify-workers",
                                                     "default-thinking-budget",
                                                     "device-state-slots",
                                                     "draft-min-p",
                                                     "draft-model",
                                                     "draft-tokens",
                                                     "fit-context",
                                                     "gdn-async-commit",
                                                     "gdn-head-map",
                                                     "gdn-state-fp16",
                                                     "host-context-mib",
                                                     "hot-embedding-rows",
                                                     "kv-capacity",
                                                     "kv-dtype",
                                                     "lm-head-draft",
                                                     "max-concurrency",
                                                     "max-context",
                                                     "max-pending-requests",
                                                     "min-p",
                                                     "moe-gate-up-registers",
                                                     "moe-precast-input",
                                                     "mtp-experts-q4",
                                                     "mtp-joint-acceptance",
                                                     "mtp-staged-drafts",
                                                     "ngram-draft-tokens",
                                                     "ngram-ram-mib",
                                                     "ngram-volume",
                                                     "partial-ram-residency",
                                                     "pending-timeout-ms",
                                                     "prefill-batch-tokens",
                                                     "prefill-chunk",
                                                     "prefill-cpu-all-columns",
                                                     "prefill-cpu-max-columns",
                                                     "prefill-cpu-share",
                                                     "prefill-cublas",
                                                     "prefill-layer-slices",
                                                     "presence-penalty",
                                                     "reasoning-loop",
                                                     "shared-expert-stream",
                                                     "spec",
                                                     "temperature",
                                                     "top-k",
                                                     "top-p",
                                                     "vision",
                                                     "vision-residency",
                                                     "vram-headroom-mib"};
static_assert(std::ranges::is_sorted(kSettings));

// Options about the address, keys, logs, request defaults and files: they say nothing about how the
// engine is laid out.
constexpr std::array<std::string_view, 41> kNeutral{"admin-key",
                                                    "allowed-host",
                                                    "api-key",
                                                    "chat-template",
                                                    "cors",
                                                    "default-graft",
                                                    "default-lora",
                                                    "default-max-tokens",
                                                    "default-thinking-budget",
                                                    "device",
                                                    "frequency-penalty",
                                                    "graft",
                                                    "greedy",
                                                    "history",
                                                    "history-max-mib",
                                                    "host",
                                                    "log-level",
                                                    "log-stats-interval-ms",
                                                    "lora",
                                                    "max-output-tokens",
                                                    "max-request-mib",
                                                    "min-p",
                                                    "model-id",
                                                    "no-exit-on-engine-failure",
                                                    "no-thinking",
                                                    "open-chat",
                                                    "port",
                                                    "presence-penalty",
                                                    "preserve-thinking",
                                                    "reasoning-effort",
                                                    "reasoning-loop",
                                                    "reply-replay-mib",
                                                    "request-log-jsonl",
                                                    "request-log-lossy-detail",
                                                    "response-store-max-mib",
                                                    "response-store-max-records",
                                                    "seed",
                                                    "temperature",
                                                    "tolerant-tool-calls",
                                                    "top-k",
                                                    "top-p"};
static_assert(std::ranges::is_sorted(kNeutral));

} // namespace

std::string GivenOptions::value_or(std::string_view option, std::string fallback) const {
    const auto it = values.find(option);
    return it == values.end() ? std::move(fallback) : it->second;
}

std::optional<ArtifactFacts> describe_artifact(const Directory& directory) {
    const std::optional<ServedModel> model = served_model(directory);
    if (!model) { return std::nullopt; }
    ArtifactFacts out;
    out.model      = *model;
    out.name       = text_field(directory.metadata, "name");
    out.mtp        = directory.components.contains("mtp");
    out.dflash2    = directory.components.contains("dflash2");
    out.vision     = directory.components.contains("vision");
    out.draft_head = directory.component("text").proposal.has_value();
    if (*model == ServedModel::FlashNext) {
        out.large_experts = expert_bytes(directory) > kPinnableExpertBytes;
    } else if (*model == ServedModel::Qwen4_35B) {
        out.large_experts = expert_bytes(directory) > kQ8ExpertBytes;
        out.iq4_experts   = holds_format(directory, "ggml_rec_iq4_xs");
    }
    return out;
}

std::optional<ArtifactFacts> describe_artifact(const std::filesystem::path& path) {
    std::optional<ArtifactFacts> out = describe_artifact(artifact::Reader(path).directory());
    if (!out) { return out; }
    if (out->name.empty()) { out->name = path.stem().string(); }
    const std::filesystem::path folder = path.parent_path();
    const auto beside                  = [&](const char* name) {
        std::filesystem::path candidate = folder / name;
        return std::filesystem::is_regular_file(candidate) ? candidate : std::filesystem::path();
    };
    // Published under names of their own: one volume serves both Flash-Next builds.
    if (out->model == ServedModel::Qwen4_35B) {
        // The Q8_0 build's; the others' are <model>.ngram.
        if (out->large_experts) { out->ngram_volume = beside("qwen4_35b_a3b_q8_0.ngram"); }
        if (!beside("qwen4-35b-a3b-dflash2/model.safetensors").empty()) {
            out->draft_model = folder / "qwen4-35b-a3b-dflash2";
        }
    } else if (out->large_experts) {
        out->ngram_volume = beside("qwen4exp-iq2xs-mtp-vision.ninfer.ngram");
    }
    return out;
}

bool has_drafter(const std::filesystem::path& path, std::string_view method) {
    if (method != "mtp" && method != "dflash" && method != "dflash2" && method != "dspark") { return true; }
    if (artifact::Reader(path).directory().components.contains(std::string(method))) { return true; }
    if (method != "dflash2") { return false; }
    const std::optional<ArtifactFacts> facts = describe_artifact(path);
    return facts && !facts->draft_model.empty();
}

ServingHost this_host() {
    ServingHost host;
    host.volta       = kVoltaBuild;
    host.cpu_threads = std::thread::hardware_concurrency();
#if defined(_WIN32)
    host.windows = true;
#endif
    return host;
}

bool measured_on(const ArtifactFacts& artifact, const ServingHost& host) {
    switch (artifact.model) {
    case ServedModel::Qwen27B:
    case ServedModel::Qwen35BMoe:
    case ServedModel::FlashNext:
        return true;
    case ServedModel::Qwen27BNvfp4:
        return host.volta;
    case ServedModel::Qwen4_35B:
        return host.volta || !artifact.large_experts;
    case ServedModel::Glimmer:
    case ServedModel::NemoChonk:
        return !host.volta;
    }
    return false;
}

namespace {

// A dropped setting takes the server's own default, and the settings that follow from it must fit
// that: written out, it is an option like any other here.
GivenOptions with_dropped_defaults(const GivenOptions& given, ServedModel model) {
    GivenOptions out = given;
    const auto write = [&](const char* option, const char* value) {
        if (given.dropped.contains(option)) { out.values.emplace(option, value); }
    };
    write("spec", "none");
    write("max-concurrency", model == ServedModel::NemoChonk ? "4" : "1");
    write("max-context", "8192");
    return out;
}

} // namespace

std::vector<ProfileSetting> tuned_settings(const ArtifactFacts& measured, const ServingHost& host,
                                           const GivenOptions& asked) {
    const GivenOptions given = with_dropped_defaults(asked, measured.model);
    ArtifactFacts artifact   = measured;
    if (given.dropped.contains("draft-model")) { artifact.draft_model.clear(); }
    Settings settings(given);
    switch (artifact.model) {
    case ServedModel::Qwen27B:
    case ServedModel::Qwen27BNvfp4:
    case ServedModel::Qwen35BMoe:
        qwen3_5(settings, artifact, host, given);
        break;
    case ServedModel::FlashNext:
        flash_next(settings, artifact, host, given);
        break;
    case ServedModel::Qwen4_35B:
        qwen4_35b(settings, artifact, host, given);
        break;
    case ServedModel::Glimmer:
        glimmer(settings, artifact, given);
        break;
    case ServedModel::NemoChonk:
        nemochonk(settings, given);
        break;
    }
    return settings.take();
}

bool droppable_setting(std::string_view option) {
    return std::ranges::binary_search(kSettings, option);
}

bool keeps_tuned_settings(std::string_view option) {
    return option.starts_with("context-store") || std::ranges::binary_search(kNeutral, option);
}

} // namespace ninfer::serve
